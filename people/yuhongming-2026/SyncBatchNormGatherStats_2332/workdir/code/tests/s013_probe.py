#!/usr/bin/env python3
"""Audit missed coverage and run same-input custom/system probes on 910B.

No platform PASS is inferred. CPU arithmetic candidates and library provenance
are reported separately from real device execution and platform truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np
import s007_matrix as old
import s012_probe_matrix as previous
from s013_cases import INPUTS, cases, count_models, inputs_for, model

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[4]
TOPIC = REPO / "tasks/active/SyncBatchNormGatherStats_2332"
SOURCES = (
    "op_host/sync_batch_norm_gather_stats_def.cpp",
    "op_host/sync_batch_norm_gather_stats_infershape.cpp",
    "op_host/sync_batch_norm_gather_stats_tiling.cpp",
    "op_kernel/sync_batch_norm_gather_stats.cpp", "op_kernel/sync_batch_norm_gather_stats.h",
    "op_kernel/sync_batch_norm_gather_stats_tiling_data.h",
    "op_kernel/sync_batch_norm_gather_stats_tiling_key.h",
)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def comparison(actual, expected):
    a, b = np.asarray(actual, np.float32).reshape(-1), np.asarray(expected, np.float32).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"size mismatch {a.shape} vs {b.shape}")
    close = np.isclose(a.astype(np.float64), b.astype(np.float64), rtol=1e-4, atol=1e-4, equal_nan=True)
    exact = (a == b) | (np.isnan(a) & np.isnan(b))
    classes = lambda x: np.select([np.isnan(x), np.isposinf(x), np.isneginf(x)], [1, 2, 3], default=0)
    class_bad = classes(a) != classes(b)
    finite = np.isfinite(a) & np.isfinite(b)
    errors = np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64))
    relative = errors / np.maximum(np.abs(b[finite].astype(np.float64)), 1e-30)
    with np.errstate(all="ignore"):
        ah, bh = a.astype(np.float16), b.astype(np.float16)
    comparable = finite & np.isfinite(ah) & np.isfinite(bh)
    def keys(value):
        bits = value.view(np.uint16).astype(np.int32)
        return np.where(bits & 0x8000, 0x8000 - (bits & 0x7FFF), 0x8000 + bits)
    steps = np.abs(keys(ah)[comparable] - keys(bh)[comparable])
    indexes = np.flatnonzero(~close)
    return dict(mismatched=int(indexes.size), exact_different=int(np.count_nonzero(~exact)), total=int(a.size),
                sample_rule_pass=bool(indexes.size <= a.size * 1e-4),
                nonfinite_class_different=int(np.count_nonzero(class_bad)),
                half_steps_over_one=int(np.count_nonzero(steps > 1)),
                max_half_steps=int(np.max(steps, initial=0)),
                max_abs=float(np.max(errors, initial=0)), max_relative=float(np.max(relative, initial=0)),
                examples=[dict(index=int(i), actual=str(a[i]), expected=str(b[i])) for i in indexes[:8]])


def compare_all(a, b):
    return {name: comparison(x, y) for name, x, y in zip(old.NAMES, a, b)}


def source_manifest():
    paths = [str((ROOT / p).relative_to(REPO)).replace("\\", "/") for p in SOURCES]
    proc = subprocess.run(["git", "ls-tree", "-r", "140dbdf", "--", *paths], cwd=REPO,
                          capture_output=True, text=True, check=True)
    expected = {line.split("\t", 1)[1]: line.split()[2] for line in proc.stdout.splitlines()}
    records = {}
    for rel, path in zip(paths, SOURCES):
        raw = (ROOT / path).read_bytes()
        # Git stores LF in these source files; Windows working copies can be CRLF.
        canonical = raw.replace(b"\r\n", b"\n")
        blob = hashlib.sha1(b"blob " + str(len(canonical)).encode() + b"\0" + canonical).hexdigest()
        records[path] = dict(sha256=hashlib.sha256(raw).hexdigest(), git_blob=blob,
                             baseline_blob=expected.get(rel), matches_s008=blob == expected.get(rel))
    return records


def audit():
    before, after = previous.cases(), cases()
    old_trap = next(c for c in before if c["kind"] == "quant_trap" and c["dtype"] == "f32")
    data = previous.inputs_for(old_trap, 20261126)
    q = old.reference._q16
    n = np.float32(data["sample_count"].reshape(-1)[0])
    old_var = np.float32(q(data["total_square_sum"]).reshape(-1)[0] / n -
                         np.float32(q(data["total_sum"]).reshape(-1)[0] / n) ** 2)
    fixed = next(c for c in after if c["name"] == "Q_zero_after_q_eps1e-08")
    fixed_out = old.golden(fixed, inputs_for(fixed))
    witnesses = {}
    for name in ("R_lane_overflow_w16", "R_lane_overflow_w17", "R_lane_overflow_w32", "S_tail_count_f16"):
        case = next(c for c in after if c["name"] == name)
        values = inputs_for(case)
        witnesses[name] = dict(counts=count_models(values, case["world"]),
                               cpu_all_vs_legacy=compare_all(model(case, values),
                                   model(case, values, "legacy_int32_tree", legacy=True)))
    return dict(status="LOCAL_AUDIT_ONLY", device_executed=False, platform_root_cause="unknown",
                previous_cases=len(before), previous_groups={g: sum(c["name"].startswith(g + "_") for c in before)
                                                            for g in ("A", "B", "C", "D")},
                new_cases=len(after), groups={g: sum(c["name"].startswith(g + "_") for c in after)
                                             for g in ("S", "R", "Q", "E", "L", "T")},
                quant_trap=dict(previous_sum=float(data["total_sum"].reshape(-1)[0]),
                                previous_square_sum=float(data["total_square_sum"].reshape(-1)[0]),
                                previous_quantized_variance=float(old_var),
                                corrected_sum=100, corrected_count=100, corrected_eps=1e-8,
                                corrected_reference_invstd=float(fixed_out[1][0])),
                coverage_gaps=["system count tensor in S010 runner was hardcoded to {1}",
                               "B_ compared custom output with CPU candidates; no independent golden",
                               "S012 quant_trap does not reach zero-after-quantization variance",
                               "count lengths >8, 16-lane reductions and 4096-entry chunks",
                               "finite fp16 exponent range, subnormals and f32 cast overflow thresholds",
                               "strided/transposed views, scalar count and rank >2",
                               "output sentinel/guard checks and multi-world plus multi-tile repeats"],
                source_manifest=source_manifest(), cpu_witnesses=witnesses,
                cautions=["Legacy count model is from the provided installed TIK source, not actual dispatch evidence.",
                          "An observed 1-ulp difference has not been proved or excluded as the platform WA cause.",
                          "Nonfinite inputs, extra count entries and unusual ranks are exploratory API probes."])


def isolated_system_env(home, base, mode="isolated"):
    """Explicit OPP mode; original mode matches the successful S010 search root."""
    source = Path(os.environ.get("ASCEND_OPP_PATH", str(home / "opp"))).resolve()
    if not (source / "built-in").is_dir():
        raise RuntimeError(f"cannot isolate OPP: missing {source / 'built-in'}")
    mirror = base / "system_opp"
    excluded = []
    if mode == "isolated":
        mirror.mkdir()
        for path in source.iterdir():
            if path.name == "vendors":
                excluded.append(path.name)
                continue
            (mirror / path.name).symlink_to(path.resolve(), target_is_directory=path.is_dir())
    elif mode != "original":
        raise ValueError(f"unknown OPP mode: {mode}")
    env = os.environ.copy()
    for name in ("ASCEND_CUSTOM_OPP_PATH", "LD_PRELOAD", "LD_AUDIT"):
        env.pop(name, None)
    env["ASCEND_OPP_PATH"] = str(mirror.resolve() if mode == "isolated" else source)
    kept = [p for p in env.get("LD_LIBRARY_PATH", "").split(os.pathsep)
            if p and "vendors" not in p.lower() and "workdir/code" not in p.replace("\\", "/").lower()]
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(home / "lib64")] + kept)
    vendor_config = source / "vendors/config.ini"
    dump(base / "system-isolation.json", dict(mode=mode, original_opp=str(source),
                                              isolated_opp=str(mirror) if mode == "isolated" else None,
                                              excluded=excluded,
                                              global_vendor_config=(vendor_config.read_text(errors="replace")
                                                                    if vendor_config.is_file() else None),
                                              library_path=env["LD_LIBRARY_PATH"],
                                              dispatch_trace="not collected; API library and OPP search roots recorded"))
    return env


def run_one(case, data, folder, runner, env, *, system=False, fill="a", home=None):
    (folder / "input").mkdir(parents=True)
    (folder / "output").mkdir()
    input_hashes = {}
    for name, value in data.items():
        raw = value.tobytes()
        (folder / "input" / (name + ".bin")).write_bytes(raw)
        input_hashes[name] = hashlib.sha256(raw).hexdigest()
    dump(folder / "input-hashes.json", input_hashes)
    shape_arg = lambda dims: ",".join(map(str, dims)) if dims else "scalar"
    dtype = "f16" if data["total_sum"].dtype == np.float16 else "f32"
    command = [str(runner.resolve()), str(folder.resolve()), env.get("DEVICE_ID", "0"), dtype,
               case["count_type"], str(case["momentum"]), str(case["eps"]),
               shape_arg(case["sum_shape"]), shape_arg(case["count_shape"]),
               shape_arg(case["running_shape"]), case["layout"], fill, "1"]
    dump(folder / "command.json", command)
    try:
        proc = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", timeout=300)
        (folder / "runner.log").write_text(proc.stdout, encoding="utf-8")
        if proc.returncode:
            return dict(status="ERROR", exit_code=proc.returncode, detail=proc.stdout[-1800:]), None
        if not any(marker in proc.stdout for marker in ("ITERATION_OK: 0 GUARDS_OK INPUTS_OK",
                                                        "ITERATION_OK: 0 INPUTS_OK NO_GUARDS",
                                                        "ITERATION_OK: 0 MEMORY_CHECK_CHANGED")):
            raise ValueError("runner did not confirm complete execution and guard checks")
        lib = next((line[len("API_LIBRARY: "):] for line in proc.stdout.splitlines()
                    if line.startswith("API_LIBRARY: ")), "")
        if not lib:
            raise ValueError("missing API library provenance")
        if system and home is not None and not Path(lib).resolve().is_relative_to(home.resolve()):
            raise ValueError(f"system library outside ASCEND_HOME_PATH: {lib}")
        result = []
        for i, name in enumerate(old.NAMES):
            ft = data["total_sum"].dtype if system or i < 2 else np.dtype("float32")
            value = np.fromfile(folder / "output" / (name + ".bin"), dtype=ft)
            if value.size != case["c"]:
                raise ValueError(f"{name}: got {value.size}, expected {case['c']}")
            result.append(value.astype(np.float32))
        if any((folder / "input" / (name + ".bin")).read_bytes() != value.tobytes()
               for name, value in data.items()):
            raise ValueError("host input files changed during execution")
        memory_changes = [line for line in proc.stdout.splitlines() if line.startswith("MEMORY_CHECK_FAILED:")]
        tensor_mode = next((line[len("TENSOR_MODE: "):] for line in proc.stdout.splitlines()
                            if line.startswith("TENSOR_MODE: ")), "unspecified")
        return dict(status="EXECUTED", library=lib, input_hashes=input_hashes,
                    tensor_mode=tensor_mode,
                    guards=("CHANGED" if memory_changes else
                            ("NOT_ALLOCATED" if tensor_mode in ("canonical", "flat") else "OK")),
                    memory_changes=memory_changes), result
    except subprocess.TimeoutExpired as error:
        partial = error.stdout or b""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        (folder / "runner.log").write_text(partial + "\nTIMEOUT\n", encoding="utf-8")
        return dict(status="ERROR", detail="runner timeout; partial output archived"), None
    except (OSError, ValueError) as error:
        log = folder / "runner.log"
        with log.open("a", encoding="utf-8") as handle:
            handle.write("\nPROBE_HARNESS_ERROR: " + str(error) + "\n")
        return dict(status="ERROR", detail=str(error)), None


def run_case(case, base, custom_runner, system_runner, custom_env, system_env, home):
    data = inputs_for(case)
    directory = base / case["name"]
    directory.mkdir()
    dump(directory / "case.json", case)
    entry = dict(exploratory=case["exploratory"], count_models=count_models(data, case["world"]), runs={})
    custom_meta, custom = run_one(case, data, directory / "custom", custom_runner, custom_env)
    entry["runs"]["custom"] = custom_meta
    if custom is not None:
        entry["custom_vs_cpu_model"] = compare_all(custom, model(case, data))
        if case["world"] == 1 and len(case["counts"]) == 1:
            entry["custom_vs_reference"] = compare_all(custom, old.golden(case, data))
    if case["double_fill"]:
        meta, again = run_one(case, data, directory / "custom_fill_b", custom_runner, custom_env, fill="b")
        entry["runs"]["custom_fill_b"] = meta
        if custom is not None and again is not None:
            entry["fill_a_vs_b"] = compare_all(custom, again)
    # Never reinterpret int64 as int32: an installed API rejection stays explicit.
    for mode in (("native", "fp16_input") if case["dtype"] == "f32" else ("native",)):
        with np.errstate(all="ignore"):
            transformed = {name: (value.astype(np.float16) if mode == "fp16_input" and name != "sample_count" else value)
                           for name, value in data.items()}
            meta, system = run_one(case, transformed, directory / ("system_" + mode), system_runner,
                                   system_env, system=True, home=home)
        meta["input_mode"] = "same_input_bytes" if mode == "native" else "float_inputs_converted_to_fp16"
        entry["runs"]["system_" + mode] = meta
        if system is None:
            if case["count_type"] == "i64" and "WORKSPACE ACL error 161002" in meta.get("detail", ""):
                meta["known_limitation"] = "S010 installed API rejected int64; this is not a custom-kernel failure"
            continue
        if custom is not None:
            entry["custom_vs_system_" + mode] = compare_all(custom, system)
            if mode == "native":
                if meta["input_hashes"] != custom_meta["input_hashes"]:
                    raise RuntimeError("native system/custom input byte hashes differ")
                meta["custom_input_bytes_identical"] = True
        entry["system_" + mode + "_vs_candidates"] = {}
        for label, count_mode, world_mode, legacy in (
            ("sum_all", "all_int64", "sum", False),
            ("sum_prefix_world", "prefix_world_int64", "sum", False),
            ("sum_first", "first", "sum", False),
            ("first_first", "first", "first", False),
            ("legacy_source", "legacy_int32_tree", "sum", True),
        ):
            if label == "legacy_source" and case["count_type"] != "i32":
                continue
            candidate = model(case, transformed, count_mode, world_mode,
                              quantize=transformed["total_sum"].dtype == np.float16, legacy=legacy)
            entry["system_" + mode + "_vs_candidates"][label] = compare_all(system, candidate)
    entry["status"] = "COMPARED" if any(k.startswith("custom_vs_system_") for k in entry) else "INCOMPLETE"
    dump(directory / "result.json", entry)
    return entry


def summary(results):
    errors = [f"{name}/{mode}" for name, row in results.items()
              for mode, run in row["runs"].items() if run["status"] == "ERROR"]
    class_forks, wide_forks, init_forks, memory_changes = [], [], [], []
    known_api = []
    for name, row in results.items():
        for mode, run in row["runs"].items():
            if "known_limitation" in run:
                known_api.append(f"{name}/{mode}")
            if run.get("guards") == "CHANGED":
                memory_changes.append(dict(case=name, mode=mode, detail=run["memory_changes"]))
        # f32 native and fp16_input are distinct experiments. Record each.
        for label, values in row.items():
            if not label.startswith("custom_vs_system_"):
                continue
            if any(v["nonfinite_class_different"] for v in values.values()):
                class_forks.append(f"{name}/{label}")
            if any(v["half_steps_over_one"] for v in values.values()):
                wide_forks.append(f"{name}/{label}")
        if "fill_a_vs_b" in row and any(v["exact_different"] for v in row["fill_a_vs_b"].values()):
            init_forks.append(name)
    return dict(status="PROBE_FINISHED", platform_result="UNKNOWN", total_cases=len(results),
                compared=sum(row["status"] == "COMPARED" for row in results.values()),
                execution_errors=errors, known_int64_api_rejections=known_api,
                custom_system_nonfinite_forks=class_forks, custom_system_over_one_half_step=wide_forks,
                output_initialization_dependent=init_forks, memory_changes=memory_changes,
                note="Differences identify investigations; no candidate is automatically adopted as platform golden.")


def self_test():
    matrix = cases()
    assert len({c["name"] for c in matrix}) == len(matrix)
    for case in matrix:
        data = inputs_for(case)
        assert data["total_sum"].size == case["world"] * case["c"]
        assert data["mean"].size == case["c"]
        assert data["sample_count"].size == len(case["counts"]) >= case["world"]
        assert all(model(case, data)[i].size == case["c"] for i in range(4))
    tiny = comparison(np.array([0], np.float32), np.array([2 ** -24], np.float32))
    assert tiny["mismatched"] == 0 and tiny["exact_different"] == 1 and tiny["max_relative"] == 1
    assert comparison([np.inf, np.nan], [-np.inf, 0])["nonfinite_class_different"] == 2
    assert comparison([np.nan, np.inf], [np.nan, np.inf])["exact_different"] == 0
    assert comparison([1.0], [1 + 2 ** -9])["half_steps_over_one"] == 1
    trap = next(c for c in matrix if c["name"] == "Q_zero_after_q_eps1e-08")
    assert np.all(old.golden(trap, inputs_for(trap))[1] == 10000)
    w16, w32 = [next(c for c in matrix if c["name"] == name)
                for name in ("R_lane_overflow_w16", "R_lane_overflow_w32")]
    assert count_models(inputs_for(w16), 16)["legacy_int32_tree"] > 0
    assert count_models(inputs_for(w32), 32)["legacy_int32_tree"] < 0
    values = inputs_for(w32)
    assert comparison(model(w32, values)[1], model(w32, values, "legacy_int32_tree", legacy=True)[1])["nonfinite_class_different"] == 3
    case, data = matrix[0], inputs_for(matrix[0])
    def fake(cmd, **kwargs):
        folder = Path(cmd[1])
        for name, value in zip(old.NAMES, model(case, data)):
            value.astype(np.float16 if name.startswith("batch_") else np.float32).tofile(folder / "output" / (name + ".bin"))
        return subprocess.CompletedProcess(cmd, 0, "API_LIBRARY: /test/custom.so\nITERATION_OK: 0 GUARDS_OK INPUTS_OK\n")
    parent = ROOT / "samples/build"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s013-selftest-", dir=parent) as temp:
        base = Path(temp)
        with mock.patch("subprocess.run", side_effect=fake):
            meta, actual = run_one(case, data, base / "good", Path("fake"), {})
        assert meta["status"] == "EXECUTED" and len(actual) == 4
        def missing(cmd, **kwargs):
            proc = fake(cmd, **kwargs)
            (Path(cmd[1]) / "output/new_mean.bin").unlink()
            return proc
        with mock.patch("subprocess.run", side_effect=missing):
            meta, _ = run_one(case, data, base / "missing", Path("fake"), {})
        assert meta["status"] == "ERROR"
        with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 2, "GUARD_OR_INPUT_CHANGED")):
            meta, _ = run_one(case, data, base / "guard", Path("fake"), {})
        assert meta["status"] == "ERROR"
        with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "")):
            meta, _ = run_one(case, data, base / "no_launch", Path("fake"), {})
        assert meta["status"] == "ERROR"
        def corrupt(cmd, **kwargs):
            folder = Path(cmd[1])
            system = Path(cmd[0]).name == "fake-system"
            values = model(case, data)
            if system:
                values[1] = values[1] + 2
            if cmd[11] == "b":
                values[0] = values[0] + 1
            for i, (name, value) in enumerate(zip(old.NAMES, values)):
                value.astype(np.float16 if system or i < 2 else np.float32).tofile(folder / "output" / (name + ".bin"))
            return subprocess.CompletedProcess(cmd, 0, "API_LIBRARY: /test/system.so\nITERATION_OK: 0 GUARDS_OK INPUTS_OK\n")
        tested = dict(case, double_fill=True)
        with mock.patch("subprocess.run", side_effect=corrupt):
            row = run_case(tested, base, Path("fake-custom"), Path("fake-system"), {}, {}, Path("/test"))
        checked = summary({case["name"]: row})
        assert checked["output_initialization_dependent"] == [case["name"]]
        assert checked["custom_system_over_one_half_step"]
        assert row["runs"]["system_native"]["custom_input_bytes_identical"]
    print(f"SELF-TEST PASS: {len(matrix)} cases; missing outputs/failed launches/guard errors rejected; injected divergence and initialization dependence detected; NO DEVICE EXECUTED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--group", help="Comma-separated groups S,R,Q,E,L,T")
    parser.add_argument("--case")
    parser.add_argument("--output", type=Path, default=ROOT / "samples/build/s013")
    parser.add_argument("--tools", type=Path, default=ROOT / "samples/build/s013-tools")
    parser.add_argument("--system-opp", choices=("isolated", "original"), default="isolated")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.list:
        for case in cases():
            print(case["name"])
        print(f"TOTAL CASES={len(cases())}")
        return 0
    report = audit()
    args.output.mkdir(parents=True, exist_ok=True)
    dump(args.output / "audit.json", report)
    if args.audit:
        print(json.dumps({k: v for k, v in report.items() if k not in ("cpu_witnesses", "source_manifest")}, ensure_ascii=False, indent=2))
        print("CPU witnesses and seven-file baseline hashes saved to audit.json; NO DEVICE EXECUTED")
        return 0
    if not all(v["matches_s008"] for v in report["source_manifest"].values()):
        raise RuntimeError("production sources differ from S008; audit.json records the differences")
    home_text = os.environ.get("ASCEND_HOME_PATH")
    custom_runner, system_runner = args.tools / "custom_runner", args.tools / "system_runner"
    if not home_text or not custom_runner.is_file() or not system_runner.is_file():
        raise RuntimeError("initialize CANN and run tests/s013_cloud.sh")
    home = Path(home_text).resolve()
    system_env = isolated_system_env(home, args.output, args.system_opp)
    system_env["S013_PROBE_TENSOR_MODE"] = "canonical"
    vendor = ROOT / "build/packages/vendors/sync_batch_norm_gather_stats_custom"
    custom_env = os.environ.copy()
    custom_env["S013_PROBE_TENSOR_MODE"] = "guarded"
    custom_env["ASCEND_CUSTOM_OPP_PATH"] = str(vendor)
    custom_env["LD_LIBRARY_PATH"] = os.pathsep.join([str(vendor / "op_api/lib"), str(home / "lib64"),
                                                    custom_env.get("LD_LIBRARY_PATH", "")])
    groups = set(args.group.split(",")) if args.group else None
    selected = [c for c in cases() if (not groups or c["name"].split("_", 1)[0] in groups)
                and (not args.case or c["name"] == args.case)]
    if not selected:
        parser.error("no cases selected")
    results = {}
    for index, case in enumerate(selected, 1):
        with np.errstate(all="ignore"):
            result = run_case(case, args.output, custom_runner, system_runner, custom_env, system_env, home)
        results[case["name"]] = result
        dump(args.output / "results.json", results)
        line = dict(runs={k: v["status"] for k, v in result["runs"].items()})
        for label, comp in result.items():
            if label.startswith("custom_vs_system_"):
                line[label] = {name: dict(bad=v["mismatched"], classes=v["nonfinite_class_different"],
                                          wide=v["half_steps_over_one"]) for name, v in comp.items()}
        print(f"{index}/{len(selected)} {case['name']} " + json.dumps(line), flush=True)
    final = summary(results)
    dump(args.output / "summary.json", final)
    print(json.dumps(final, indent=2), flush=True)
    return int(bool(set(final["execution_errors"]) - set(final["known_int64_api_rejections"]))) * 2


if __name__ == "__main__":
    raise SystemExit(main())
