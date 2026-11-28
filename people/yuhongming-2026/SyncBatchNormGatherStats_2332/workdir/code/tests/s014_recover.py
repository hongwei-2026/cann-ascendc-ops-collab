#!/usr/bin/env python3
"""Twenty small independent system-call controls before resuming S013 probes."""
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
from s010_builtin_compare import original_cases
from s013_cases import cases, inputs_for, make_case
from s013_probe import ROOT, compare_all, dump, isolated_system_env, run_one

MODES = ("canonical", "flat", "guarded_logical", "guarded")


def controls():
    _, data15 = next((case, data) for case, data in original_cases()
                     if case["dtype"] == "f16" and case["count_type"] == "i32")
    case15 = make_case("control_S010_c15", c=15)
    case17 = next(c for c in cases() if c["name"] == "S_single_f16")
    return [(case15, data15), (case17, inputs_for(case17))]


def legacy_run(case, data, folder, runner, env, home):
    """Exact S010 executable/argument convention, restricted to W=1/countLen=1."""
    if case["world"] != 1 or len(case["counts"]) != 1:
        raise ValueError("S010 control must not read multiple device counts")
    (folder / "input").mkdir(parents=True)
    (folder / "output").mkdir()
    hashes = {}
    for name, value in data.items():
        raw = value.tobytes()
        (folder / "input" / (name + ".bin")).write_bytes(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    dump(folder / "input-hashes.json", hashes)
    cmd = [str(runner.resolve()), str(folder.resolve()), env.get("DEVICE_ID", "0"), str(case["c"]),
           case["dtype"], case["count_type"], str(case["momentum"]), str(case["eps"]), "1"]
    dump(folder / "command.json", cmd)
    try:
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", timeout=120)
        (folder / "runner.log").write_text(proc.stdout, encoding="utf-8")
        if proc.returncode:
            return dict(status="ERROR", exit_code=proc.returncode, detail=proc.stdout[-1800:]), None
        lib = next((line[len("ACLNN implementation: "):] for line in proc.stdout.splitlines()
                    if line.startswith("ACLNN implementation: ")), "")
        if not lib or not Path(lib).resolve().is_relative_to(home.resolve()):
            raise ValueError(f"S010 control library outside CANN home: {lib}")
        values = [np.fromfile(folder / "output" / (name + ".bin"), dtype=np.float16).astype(np.float32)
                  for name in old.NAMES]
        if any(value.size != case["c"] for value in values):
            raise ValueError("S010 control output length mismatch")
        if any((folder / "input" / (name + ".bin")).read_bytes() != value.tobytes()
               for name, value in data.items()):
            raise ValueError("S010 control host input bytes changed")
        return dict(status="EXECUTED", library=lib, input_hashes=hashes,
                    guards="NOT_ALLOCATED", tensor_mode="exact_s010"), values
    except subprocess.TimeoutExpired as error:
        partial = error.stdout or b""
        if isinstance(partial, bytes):
            partial = partial.decode(errors="replace")
        (folder / "runner.log").write_text(partial + "\nTIMEOUT\n", encoding="utf-8")
        return dict(status="ERROR", detail="S010 control timeout"), None
    except (OSError, ValueError) as error:
        with (folder / "runner.log").open("a", encoding="utf-8") as handle:
            handle.write("\nHARNESS_ERROR: " + str(error) + "\n")
        return dict(status="ERROR", detail=str(error)), None


def prior_custom_findings(previous):
    if previous is None:
        options = [p for p in (ROOT / "samples/build").glob("s013-*") if (p / "results.json").is_file()]
        archived = ROOT.parents[4] / "tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S013"
        options.extend(p for p in archived.glob("*") if (p / "results.json").is_file())
        previous = max(options, key=lambda p: p.stat().st_mtime) if options else None
    if previous is None or not (previous / "results.json").is_file():
        return dict(status="MISSING", note="No prior raw S013 results found; no conclusions inferred")
    results = json.loads((previous / "results.json").read_text(encoding="utf-8"))
    findings = []
    for name, row in results.items():
        entry = dict(case=name, exploratory=row.get("exploratory", False))
        for label in ("custom_vs_reference", "custom_vs_cpu_model", "fill_a_vs_b"):
            if label not in row:
                continue
            comp = row[label]
            selected = {output: metrics for output, metrics in comp.items()
                        if metrics.get("nonfinite_class_different", 0) or metrics.get("half_steps_over_one", 0)
                        or (label == "fill_a_vs_b" and metrics.get("exact_different", 0))}
            if selected:
                entry[label] = selected
        run = row.get("runs", {}).get("custom", {})
        if run.get("guards") == "CHANGED":
            entry["memory_changes"] = run.get("memory_changes")
        if len(entry) > 2:
            findings.append(entry)
    return dict(status="EXTRACTED", source=str(previous / "results.json"), total_cases=len(results),
                findings=findings,
                note="CPU/reference comparisons are not independent system golden; EXECUTED was not precision PASS")


def summarize(rows):
    eligible = []
    diagnosis = []
    for opp in ("original", "isolated"):
        entries = [r for r in rows.values() if r["opp"] == opp]
        reference = [r for r in entries if r["tensor_mode"] == "exact_s010"]
        canonical = [r for r in entries if r["tensor_mode"] == "canonical"]
        if len(reference) == len(canonical) == 2 and all(r["status"] == "EXECUTED" for r in reference + canonical):
            if all(r.get("matches_s010_exactly", False) for r in canonical):
                eligible.append(opp)
        for case in {r["case"] for r in entries}:
            variants = {r["tensor_mode"]: r for r in entries if r["case"] == case}
            ok = lambda mode: variants.get(mode, {}).get("status") == "EXECUTED"
            if ok("exact_s010") and ok("canonical") and not ok("flat") and ok("guarded_logical") and not ok("guarded"):
                diagnosis.append(f"{opp}/{case}: only flat storageShape variants failed; storage descriptor implicated")
            if ok("canonical") and ok("flat") and not ok("guarded_logical") and not ok("guarded"):
                diagnosis.append(f"{opp}/{case}: guarded pointer variants failed; allocation offset implicated")
    for case in {r["case"] for r in rows.values()}:
        original = [r for r in rows.values() if r["case"] == case and r["opp"] == "original" and r["tensor_mode"] == "exact_s010"]
        isolated = [r for r in rows.values() if r["case"] == case and r["opp"] == "isolated" and r["tensor_mode"] == "exact_s010"]
        if original and isolated and original[0]["status"] == "EXECUTED" and isolated[0]["status"] == "ERROR":
            diagnosis.append(f"{case}: exact S010 executes only with original OPP; isolated search root implicated")
    # Prefer vendor-excluded search roots only when both positive controls work.
    selected = "isolated" if "isolated" in eligible else ("original" if "original" in eligible else None)
    return dict(status="READY_FOR_CORE_PROBES" if selected else "SYSTEM_CALL_STILL_BLOCKED",
                runs=len(rows), executed=sum(r["status"] == "EXECUTED" for r in rows.values()),
                eligible_opp_modes=eligible, selected_opp=selected, diagnosis=diagnosis,
                resume_requires="both 15/17-channel S010 and canonical controls executed, with identical outputs",
                platform_result="UNKNOWN")


def run_precheck(base, tools, home):
    rows = {}
    for opp in ("original", "isolated"):
        env_dir = base / "envs" / opp
        env_dir.mkdir(parents=True)
        env = isolated_system_env(home, env_dir, opp)
        env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "1"
        env["ASCEND_GLOBAL_LOG_LEVEL"] = "2"
        for case, data in controls():
            dump(base / "cases" / case["name"] / "case.json", case)
            reference = None
            for mode in ("exact_s010",) + MODES:
                folder = base / "controls" / opp / case["name"] / mode
                current_env = dict(env, S013_PROBE_TENSOR_MODE=mode)
                if mode == "exact_s010":
                    meta, values = legacy_run(case, data, folder, tools / "s010_control", current_env, home)
                    reference = (meta, values)
                else:
                    meta, values = run_one(case, data, folder, tools / "system_runner", current_env,
                                           system=True, home=home)
                    if values is not None and reference[1] is not None:
                        if meta["input_hashes"] != reference[0]["input_hashes"]:
                            raise RuntimeError("precheck inputs differ between modes")
                        comp = compare_all(values, reference[1])
                        meta["vs_s010"] = comp
                        meta["matches_s010_exactly"] = all(v["exact_different"] == 0 for v in comp.values())
                meta.update(case=case["name"], opp=opp, tensor_mode=mode)
                label = f"{opp}/{case['name']}/{mode}"
                rows[label] = meta
                dump(base / "precheck-results.json", rows)
                detail = ""
                if meta["status"] == "ERROR":
                    detail = " " + meta.get("detail", "").replace("\n", " ")[-250:]
                print(label + ": " + meta["status"] + detail, flush=True)
    return rows


def self_test():
    rows = {}
    # A complete controlled signature: original OPP works; flat descriptors fail.
    for opp in ("original", "isolated"):
        for case in ("control_S010_c15", "S_single_f16"):
            for mode in ("exact_s010",) + MODES:
                ok = opp == "original" and mode in ("exact_s010", "canonical", "guarded_logical")
                rows[f"{opp}/{case}/{mode}"] = dict(opp=opp, case=case, tensor_mode=mode,
                    status="EXECUTED" if ok else "ERROR", matches_s010_exactly=ok)
    outcome = summarize(rows)
    assert outcome["selected_opp"] == "original" and len(outcome["diagnosis"]) == 4
    for row in rows.values():
        row["status"] = "ERROR"
    assert summarize(rows)["selected_opp"] is None
    # One working case or mismatching output must not unlock a bulk run.
    for row in rows.values():
        if row["opp"] == "original" and row["tensor_mode"] in ("exact_s010", "canonical"):
            row["status"] = "EXECUTED"
            row["matches_s010_exactly"] = row["case"] != "S_single_f16"
    assert summarize(rows)["selected_opp"] is None
    parent = ROOT / "samples/build"
    parent.mkdir(parents=True, exist_ok=True)
    case, data = controls()[0]
    with tempfile.TemporaryDirectory(prefix="s014-selftest-", dir=parent) as temp:
        base = Path(temp)
        def fake(cmd, **kwargs):
            folder = Path(cmd[1])
            for name in old.NAMES:
                np.zeros(case["c"], np.float16).tofile(folder / "output" / (name + ".bin"))
            return subprocess.CompletedProcess(cmd, 0, "ACLNN implementation: /test/libopapi.so\n")
        with mock.patch("subprocess.run", side_effect=fake):
            result, _ = legacy_run(case, data, base / "good", Path("fake"), {}, Path("/test"))
        assert result["status"] == "EXECUTED"
        def canonical(cmd, **kwargs):
            fake(cmd, **kwargs)
            return subprocess.CompletedProcess(cmd, 0, "API_LIBRARY: /test/libopapi.so\n"
                "TENSOR_MODE: canonical\nITERATION_OK: 0 INPUTS_OK NO_GUARDS\n")
        with mock.patch("subprocess.run", side_effect=canonical):
            result, _ = run_one(case, data, base / "canonical", Path("fake"), {}, system=True, home=Path("/test"))
        assert result["status"] == "EXECUTED" and result["guards"] == "NOT_ALLOCATED"
        with mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 2, "ACL error 361001\n")):
            result, _ = legacy_run(case, data, base / "error", Path("fake"), {}, Path("/test"))
        assert result["status"] == "ERROR"
        missing = prior_custom_findings(base / "absent")
        assert missing["status"] == "MISSING"
        prior = base / "prior"
        dump(prior / "results.json", {
            "custom_bad": dict(custom_vs_cpu_model={"batch_invstd": dict(nonfinite_class_different=1)}, runs={}),
            "init_bad": dict(fill_a_vs_b={"batch_mean": dict(exact_different=1)}, runs={}),
            "clean": dict(custom_vs_reference={"new_mean": dict(nonfinite_class_different=0,
                                                                  half_steps_over_one=0)}, runs={}),
        })
        extracted = prior_custom_findings(prior)
        assert {row["case"] for row in extracted["findings"]} == {"custom_bad", "init_bad"}
    print("SELF-TEST PASS: controlled diagnosis, recovery gate, legacy runner I/O/error handling; NO DEVICE EXECUTED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "samples/build/s014")
    parser.add_argument("--tools", type=Path, default=ROOT / "samples/build/s014-tools")
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--resume-core", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    args.output.mkdir(parents=True, exist_ok=True)
    findings = prior_custom_findings(args.previous)
    dump(args.output / "previous-custom-findings.json", findings)
    print("Prior custom findings: " + str(len(findings.get("findings", []))), flush=True)
    home_text = os.environ.get("ASCEND_HOME_PATH")
    if not home_text:
        raise RuntimeError("initialize CANN first")
    home = Path(home_text).resolve()
    for name in ("s010_control", "system_runner"):
        if not (args.tools / name).is_file():
            raise RuntimeError(f"missing {args.tools / name}")
    rows = run_precheck(args.output, args.tools, home)
    report = summarize(rows)
    dump(args.output / "precheck-summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    if not report["selected_opp"]:
        print("STOP: no eligible canonical system path; core probes were not launched", flush=True)
        return 3
    if not args.resume_core:
        return 0
    if not (args.tools / "custom_runner").is_file():
        raise RuntimeError("core probes require custom_runner")
    command = [sys.executable, "-B", str(ROOT / "tests/s013_probe.py"), "--group", "S,R,Q",
               "--system-opp", report["selected_opp"], "--tools", str(args.tools.resolve()),
               "--output", str((args.output / "core").resolve())]
    dump(args.output / "resume-command.json", command)
    with (args.output / "core.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in proc.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        rc = proc.wait()
    report["core_exit"] = rc
    dump(args.output / "precheck-summary.json", report)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
