#!/usr/bin/env python3
"""Controlled f32 input/output quantization experiment; no platform promotion."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest import mock

import numpy as np
import s007_matrix as old
from s013_cases import cases as prior_cases, inputs_for, make_case, model
from s013_probe import ROOT, compare_all, dump, isolated_system_env, run_one, source_manifest
from s015_prepare import VARIANTS, prepare, verify


def cases():
    names = {
        "S_single_f16", "S_equal_f16", "S_unequal_f16", "E_tiny_f16",
        "T_w3_c257_f16", "T_w3_c524289_f16",
        "S_single_f32", "S_equal_f32", "S_unequal_f32", "E_tiny_f32",
        "Q_zero_after_q_eps1e-05", "Q_zero_after_q_eps1e-08", "Q_zero_after_q_eps0",
        "L_strided_f32", "L_transpose_f32", "T_w3_c257_f32", "T_w3_c524289_f32",
    }
    selected = [dict(c) for c in prior_cases() if c["name"] in names]
    if len(selected) != len(names):
        raise ValueError("original S013 cases changed; do not silently change the experiment inputs")
    selected.append(make_case("O_output_axis_f32", dtype="f32", kind="output_axis"))
    selected.append(make_case("O_output_overflow_f32", dtype="f32", world=2, counts=[1, 1],
                              momentum=1.0, kind="output_overflow"))
    selected.append(make_case("I_large_finite_f32", dtype="f32", counts=[1024], kind="large_finite"))
    for dtype in ("f16", "f32"):
        selected.append(make_case(f"X_count_one_{dtype}", dtype=dtype, counts=[1], kind="count_isolation"))
    for eps in (1e-8, 0.0):
        selected.append(make_case(f"Q_half_input_eps{eps:g}", dtype="f16", eps=eps, kind="true_quant_trap"))
    for world in (17, 32):
        selected.append(make_case(f"X_overflow_w{world}_f32", dtype="f32", world=world,
                                  c=3, counts=[2 ** 30] * world, eps=0.0, kind="count_isolation"))
    for case in selected:
        case["diagnostic_only"] = (case["name"].startswith("X_") or case["eps"] == 0.0 or
                                    case["layout"] != "contiguous")
    # A known working W=1/f16/int32 call is always attempted first.
    selected.sort(key=lambda c: (c["name"] != "S_single_f16", c["name"]))
    return selected


def data_for(case):
    data = inputs_for(case)
    if case["kind"] == "output_axis":
        # All inputs are exactly on the half grid: isolates the output switch.
        for name, value in (("total_sum", 100), ("total_square_sum", 200), ("mean", 5), ("variance", 3.25)):
            data[name].fill(value)
    elif case["kind"] == "output_overflow":
        data["total_sum"][0].fill(256)
        data["total_sum"][1].fill(-256)
        data["total_square_sum"].fill(65504)
        data["mean"].fill(0)
        data["variance"].fill(1)
    elif case["kind"] == "large_finite":
        data["total_sum"].fill(2 ** 20)
        data["total_square_sum"].fill(2 ** 31)
        data["mean"].fill(0)
        data["variance"].fill(1)
    return data


def cpu_candidate(case, data, variant):
    qin, qout = VARIANTS[variant]
    if case["dtype"] == "f16":
        qin = qout = True
    working = {name: (old.reference._q16(value) if qin else value.astype(np.float32))
               if name != "sample_count" else value for name, value in data.items()}
    values = model(case, working, quantize=False)
    return [old.reference._q16(value) if qout else value for value in values]


def output_hashes(folder):
    return {name: hashlib.sha256((folder / "output" / (name + ".bin")).read_bytes()).hexdigest()
            for name in old.NAMES}


def read_outputs(folder, case, system=False, mode="native"):
    result = []
    for index, name in enumerate(old.NAMES):
        half = (case["dtype"] == "f16" or mode == "fp16_input") and (system or index < 2)
        value = np.fromfile(folder / "output" / (name + ".bin"), dtype=np.float16 if half else np.float32)
        if value.size != case["c"]:
            raise ValueError("output length mismatch")
        result.append(value.astype(np.float32))
    return result


def example_values(values):
    return {name: [str(x) for x in value[:3]] for name, value in zip(old.NAMES, values)}


def collect_system(base, tools, home):
    env_dir = base / "system-env"
    env_dir.mkdir()
    env = isolated_system_env(home, env_dir, "original")
    env["S013_PROBE_TENSOR_MODE"] = "canonical"
    rows = {}
    selected = cases()
    for index, case in enumerate(selected, 1):
        data = data_for(case)
        dump(base / "cases" / case["name"] / "case.json", case)
        row = dict(case=case, runs={})
        for mode in (("native", "fp16_input") if case["dtype"] == "f32" else ("native",)):
            with np.errstate(all="ignore"):
                transformed = {name: (value.astype(np.float16) if mode == "fp16_input" and name != "sample_count" else value)
                               for name, value in data.items()}
            folder = base / "system" / case["name"] / mode
            meta, values = run_one(case, transformed, folder, tools / "system_runner", env, system=True, home=home)
            if values is not None:
                meta["examples"] = example_values(values)
                meta["output_hashes"] = output_hashes(folder)
            row["runs"][mode] = meta
            rows[case["name"]] = row
            dump(base / "system-results.json", rows)
            print(f"SYSTEM {index}/{len(selected)} {case['name']}/{mode}: {meta['status']}", flush=True)
            if (meta["status"] != "EXECUTED" or meta.get("guards") == "CHANGED") and not case["diagnostic_only"]:
                print("STOP: required system call failed; variant builds must not proceed", flush=True)
                return 2
    return 0


def summarize(rows, system):
    result = dict(status="EXPERIMENT_FINISHED", platform_result="UNKNOWN", production="140dbdf unchanged",
                  cases=len(rows), variants={}, f16_invariance_failures=[], incomplete_f16_checks=[],
                  execution_errors=[], output_initialization_dependent=[], memory_changes=[])
    for variant in VARIANTS:
        report = dict(native_required={}, fp16_system_required={}, diagnostic_cases=[],
                      executed=0, errors=0)
        for name, row in rows.items():
            entry = row["variants"].get(variant, {})
            if entry.get("run", {}).get("status") != "EXECUTED":
                report["errors"] += 1
                result["execution_errors"].append(f"{name}/{variant}")
                continue
            report["executed"] += 1
            for label, run in (("fill_a", entry["run"]), ("fill_b", entry.get("fill_b_run", {}))):
                if run.get("guards") == "CHANGED":
                    result["memory_changes"].append(dict(case=name, variant=variant, fill=label,
                                                          detail=run.get("memory_changes")))
            if entry.get("fill_b_run", {}).get("status", "EXECUTED") != "EXECUTED":
                result["execution_errors"].append(f"{name}/{variant}/fill_b")
            if row["case"]["diagnostic_only"]:
                report["diagnostic_cases"].append(name)
            elif row["case"]["dtype"] == "f32":
                for mode, target in (("native", "native_required"), ("fp16_input", "fp16_system_required")):
                    comp = entry.get("vs_system_" + mode)
                    report[target][name] = (None if comp is None else
                        {output: metrics["mismatched"] for output, metrics in comp.items()})
            if "fill_a_vs_b" in entry and any(x["exact_different"] for x in entry["fill_a_vs_b"].values()):
                result["output_initialization_dependent"].append(f"{name}/{variant}")
            if row["case"]["dtype"] == "f16":
                unchanged = entry.get("f16_bytes_identical_to_A")
                if unchanged is None:
                    result["incomplete_f16_checks"].append(f"{name}/{variant}")
                elif not unchanged:
                    result["f16_invariance_failures"].append(f"{name}/{variant}")
        result["variants"][variant] = report
    result["system_errors"] = [f"{name}/{mode}" for name, row in system.items()
                               for mode, run in row["runs"].items() if run["status"] != "EXECUTED"]
    calibration = {}
    for name, output, pairs in (
        ("Q_zero_after_q_eps1e-08", "batch_invstd", (("A_qin_qout", "B_nativein_qout"),
                                                    ("C_qin_nativeout", "D_nativein_nativeout"))),
        ("O_output_axis_f32", "new_mean", (("A_qin_qout", "C_qin_nativeout"),
                                            ("B_nativein_qout", "D_nativein_nativeout"))),
    ):
        variants = rows.get(name, {}).get("variants", {})
        for left, right in pairs:
            a = variants.get(left, {}).get("output_hashes", {}).get(output)
            b = variants.get(right, {}).get("output_hashes", {}).get(output)
            calibration[f"{name}/{left}_vs_{right}"] = None if a is None or b is None else a != b
    result["axis_calibration"] = calibration
    result["axis_calibration_confirmed"] = all(value is True for value in calibration.values())
    return result


def run_variants(base, tools, home, manifest):
    verify(manifest)
    system = json.loads((base / "system-results.json").read_text(encoding="utf-8"))
    if set(system) != {c["name"] for c in cases()}:
        raise ValueError("system reference collection is incomplete")
    env_dir = base / "variant-env"
    env_dir.mkdir()
    system_env = isolated_system_env(home, env_dir, "original")
    rows = {}
    for position, case in enumerate(cases(), 1):
        data = data_for(case)
        row = dict(case=case, variants={})
        for variant in VARIANTS:
            project = Path(manifest["variants"][variant]["project"]).resolve()
            vendor = project / "build/packages/vendors/sync_batch_norm_gather_stats_custom"
            env = dict(system_env, ASCEND_CUSTOM_OPP_PATH=str(vendor), S013_PROBE_TENSOR_MODE="guarded")
            env["LD_LIBRARY_PATH"] = str(vendor / "op_api/lib") + os.pathsep + system_env["LD_LIBRARY_PATH"]
            folder = base / "variants" / variant / case["name"]
            meta, values = run_one(case, data, folder, tools / (variant + "_runner"), env)
            entry = dict(run=meta)
            if values is not None:
                if not Path(meta["library"]).resolve().is_relative_to(project):
                    raise RuntimeError(f"wrong variant API library: {variant}: {meta['library']}")
                entry["output_hashes"] = output_hashes(folder)
                entry["examples"] = example_values(values)
                with np.errstate(all="ignore"):
                    entry["vs_cpu_candidate"] = compare_all(values, cpu_candidate(case, data, variant))
                    if case["world"] == 1 and len(case["counts"]) == 1:
                        entry["vs_reference"] = compare_all(values, old.golden(case, data))
                for mode, system_meta in system[case["name"]]["runs"].items():
                    other = base / "system" / case["name"] / mode
                    if mode == "native":
                        expected_hashes = json.loads((other / "input-hashes.json").read_text(encoding="utf-8"))
                        if meta["input_hashes"] != expected_hashes:
                            raise RuntimeError("variant and native system input bytes differ")
                    if system_meta["status"] == "EXECUTED":
                        other_values = read_outputs(other, case, system=True, mode=mode)
                        entry["vs_system_" + mode] = compare_all(values, other_values)
                if case["double_fill"]:
                    again_meta, again = run_one(case, data, folder.parent / (case["name"] + "_fill_b"),
                                               tools / (variant + "_runner"), env, fill="b")
                    entry["fill_b_run"] = again_meta
                    if again is not None:
                        entry["fill_a_vs_b"] = compare_all(values, again)
                if case["dtype"] == "f16":
                    baseline = row["variants"].get("A_qin_qout", entry)
                    if baseline.get("run", {}).get("status") == "EXECUTED":
                        entry["f16_bytes_identical_to_A"] = entry["output_hashes"] == baseline["output_hashes"]
            row["variants"][variant] = entry
            rows[case["name"]] = row
            dump(base / "results.json", rows)
            message = {"status": meta["status"]}
            if "vs_system_native" in entry:
                message["vs_native"] = {name: comp["mismatched"] for name, comp in entry["vs_system_native"].items()}
            if case["dtype"] == "f16":
                message["f16_identical_A"] = entry.get("f16_bytes_identical_to_A")
            print(f"CUSTOM {position}/{len(system)} {variant}/{case['name']}: " + json.dumps(message), flush=True)
    verify(manifest)
    final = summarize(rows, system)
    dump(base / "summary.json", final)
    print(json.dumps(final, indent=2), flush=True)
    failed = (final["execution_errors"] or final["f16_invariance_failures"] or
              final["incomplete_f16_checks"] or final["output_initialization_dependent"] or
              final["memory_changes"] or
              not final["axis_calibration_confirmed"])
    return 2 if failed else 0


def self_test():
    selected = cases()
    assert len(selected) == 26 and len({c["name"] for c in selected}) == 26
    for case in selected:
        data = data_for(case)
        with np.errstate(all="ignore"):
            values = {name: cpu_candidate(case, data, name) for name in VARIANTS}
        assert all(x.size == case["c"] for group in values.values() for x in group)
        if case["dtype"] == "f16":
            for group in values.values():
                assert all(np.array_equal(x, y, equal_nan=True) for x, y in zip(group, values["A_qin_qout"]))
    trap = next(c for c in selected if c["name"] == "Q_zero_after_q_eps1e-08")
    values = {name: cpu_candidate(trap, data_for(trap), name)[1][0] for name in VARIANTS}
    assert values["A_qin_qout"] == values["C_qin_nativeout"] == 10000
    assert values["B_nativein_qout"] == 315.75 and 315.8 < values["D_nativein_nativeout"] < 315.9
    output_case = next(c for c in selected if c["name"] == "O_output_axis_f32")
    data = data_for(output_case)
    a, b, c, d = [cpu_candidate(output_case, data, name) for name in VARIANTS]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert all(np.array_equal(x, y) for x, y in zip(c, d))
    assert any(v["mismatched"] for v in compare_all(a, c).values())
    overflow = next(c for c in selected if c["kind"] == "output_overflow")
    with np.errstate(all="ignore"):
        a = cpu_candidate(overflow, data_for(overflow), "A_qin_qout")
        c = cpu_candidate(overflow, data_for(overflow), "C_qin_nativeout")
    assert np.all(np.isposinf(a[3])) and np.all(c[3] == 131008)
    large = next(c for c in selected if c["kind"] == "large_finite")
    assert all(np.all(np.isfinite(v)) for v in cpu_candidate(large, data_for(large), "D_nativein_nativeout"))
    # Gate failures, f16 regressions, and absent outputs must remain visible.
    case = next(c for c in selected if c["name"] == "S_single_f16")
    row = dict(case=case, variants={name: dict(run=dict(status="EXECUTED"),
                    f16_bytes_identical_to_A=True) for name in VARIANTS})
    row["variants"]["D_nativein_nativeout"]["f16_bytes_identical_to_A"] = False
    report = summarize({case["name"]: row}, {})
    assert report["f16_invariance_failures"]
    row["variants"]["B_nativein_qout"]["run"]["status"] = "ERROR"
    assert summarize({case["name"]: row}, {})["execution_errors"]
    parent = ROOT / "samples/build"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="s015-probe-", dir=parent) as temp:
        base = Path(temp)
        # Prove failed initial system controls stop collection immediately.
        print("SELF-TEST: the following ERROR/STOP is an injected failure, not a device call.")
        with mock.patch.object(sys.modules[__name__], "isolated_system_env", return_value={}):
            with mock.patch.object(sys.modules[__name__], "run_one", return_value=({"status": "ERROR"}, None)) as call:
                assert collect_system(base, Path("fake"), Path("fake-home")) == 2
                assert call.call_count == 1
        # Exercise the full comparison/file/dtype/hash path with simulated I/O.
        manifest = prepare(base / "projects")
        records = base / "records"
        records.mkdir()
        small = [case, trap, output_case]
        home = base / "fake-cann"
        def simulated_run(test, values, folder, runner, env, *, system=False, fill="a", home=None):
            (folder / "input").mkdir(parents=True)
            (folder / "output").mkdir()
            hashes = {}
            for name, value in values.items():
                raw = value.tobytes()
                (folder / "input" / (name + ".bin")).write_bytes(raw)
                hashes[name] = hashlib.sha256(raw).hexdigest()
            dump(folder / "input-hashes.json", hashes)
            if system:
                computed = model(test, values, quantize=False)
                library = str(home / "libopapi.so")
            else:
                variant = next(v for v in VARIANTS if runner.name == v + "_runner")
                computed = cpu_candidate(test, values, variant)
                library = str(Path(env["ASCEND_CUSTOM_OPP_PATH"]) / "op_api/lib/libcust_opapi.so")
            for index, (name, value) in enumerate(zip(old.NAMES, computed)):
                dtype = values["total_sum"].dtype if system or index < 2 else np.float32
                value.astype(dtype).tofile(folder / "output" / (name + ".bin"))
            # Return the values after serialization, matching the real runner reader.
            saved = []
            for index, name in enumerate(old.NAMES):
                dtype = values["total_sum"].dtype if system or index < 2 else np.float32
                saved.append(np.fromfile(folder / "output" / (name + ".bin"), dtype=dtype).astype(np.float32))
            return dict(status="EXECUTED", library=library, input_hashes=hashes,
                        guards="NOT_ALLOCATED" if system else "OK"), saved
        print("SELF-TEST: simulated system/custom I/O follows; NO DEVICE CALLS.")
        module = sys.modules[__name__]
        with mock.patch.object(module, "cases", return_value=small), \
             mock.patch.object(module, "isolated_system_env", return_value={"LD_LIBRARY_PATH": ""}), \
             mock.patch.object(module, "run_one", side_effect=simulated_run):
            assert collect_system(records, base / "tools", home) == 0
            assert run_variants(records, base / "tools", home, manifest) == 0
        final = json.loads((records / "summary.json").read_text(encoding="utf-8"))
        assert final["axis_calibration_confirmed"] and not final["f16_invariance_failures"]
        assert final["variants"]["B_nativein_qout"]["native_required"][trap["name"]]["batch_invstd"] == 17
        assert final["variants"]["D_nativein_nativeout"]["native_required"][trap["name"]]["batch_invstd"] == 0
    print("SELF-TEST PASS: 26 cases, four CPU policies, f16 invariance, independent axes and failure gates; NO DEVICE EXECUTED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--collect-system", action="store_true")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--records", type=Path, default=ROOT / "samples/build/s015/records")
    parser.add_argument("--tools", type=Path, default=ROOT / "samples/build/s015/tools")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.manifest or args.collect_system == args.compare:
        parser.error("provide --manifest and exactly one of --collect-system / --compare")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    verify(manifest)
    args.records.mkdir(parents=True, exist_ok=True)
    dump(args.records / "production-source-check.json", source_manifest())
    if not os.environ.get("ASCEND_HOME_PATH"):
        raise RuntimeError("initialize CANN first")
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    if args.collect_system:
        return collect_system(args.records, args.tools, home)
    return run_variants(args.records, args.tools, home, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
