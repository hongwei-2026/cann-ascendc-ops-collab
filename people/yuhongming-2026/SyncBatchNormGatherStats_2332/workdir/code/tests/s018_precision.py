#!/usr/bin/env python3
"""S018 isolated IEEE Div/Sqrt diagnostic, with S008 quantization unchanged."""
from __future__ import annotations

import argparse
import difflib
import json
import os
from pathlib import Path
import shutil

import s007_matrix as old
from s010_builtin_compare import original_cases
from s013_cases import make_case
from s013_probe import ROOT, TOPIC, SOURCES, compare_all, dump, isolated_system_env, run_one, source_manifest
from s015_experiment import cases as s015_cases, data_for, read_outputs
from s015_prepare import canonical_bytes, require_destination, sha256
from s017_audit_existing import public_sample, require_input_identity

KERNEL = "op_kernel/sync_batch_norm_gather_stats.h"
HELPER = "op_kernel/s018_ieee.h"
DIV_OLD = """    Div(accSum, accSum, load, calcCount);
    Div(accSq, accSq, load, calcCount);
"""
DIV_NEW = """    // S018: diagnostic, correctly rounded binary32 division via integer arithmetic.
    {
        event_t readReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(readReady);
        WaitFlag<HardEvent::V_S>(readReady);
        for (int32_t i = 0; i < len; ++i) {
            accSum.SetValue(i, S018Ieee::Divide(accSum.GetValue(i), n));
            accSq.SetValue(i, S018Ieee::Divide(accSq.GetValue(i), n));
        }
        event_t writeReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(writeReady);
        WaitFlag<HardEvent::S_V>(writeReady);
    }
"""
INV_OLD = """    Sqrt(tmp, tmp, calcCount);
    Duplicate(load, 1.0f, calcCount);
    Div(tmp, load, tmp, calcCount);
"""
INV_NEW = """    // S018: mirror reference's two rounded steps, sqrtf then 1/sqrtf.
    {
        event_t readReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(readReady);
        WaitFlag<HardEvent::V_S>(readReady);
        for (int32_t i = 0; i < len; ++i) {
            const float root = S018Ieee::Sqrt(tmp.GetValue(i));
            tmp.SetValue(i, S018Ieee::Divide(1.0f, root));
        }
        event_t writeReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(writeReady);
        WaitFlag<HardEvent::S_V>(writeReady);
    }
"""


def render(source):
    include = '#include "kernel_operator.h"\n'
    for anchor in (include, DIV_OLD, INV_OLD):
        if source.count(anchor) != 1:
            raise ValueError("S008 anchor missing or ambiguous")
    source = source.replace(include, include + '#define S018_IEEE_INLINE __aicore__ inline\n'
                            '#include "s018_ieee.h"\n#undef S018_IEEE_INLINE\n')
    return source.replace(DIV_OLD, DIV_NEW).replace(INV_OLD, INV_NEW)


def production_check():
    result = source_manifest()
    if not all(row["matches_s008"] for row in result.values()):
        raise RuntimeError("formal sources no longer match S008")
    return result


def prepare(destination):
    production = production_check()
    target = require_destination(destination)
    ignored = {"build", "build_out", ".git", "__pycache__", ".pytest_cache"}
    for folder, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = [name for name in dirs if name not in ignored]
        if any((Path(folder) / name).is_symlink() for name in dirs + files):
            raise ValueError("source symlinks are not copied")
    shutil.copytree(ROOT, target, ignore=shutil.ignore_patterns(*ignored))
    source = (ROOT / KERNEL).read_text(encoding="utf-8")
    changed = render(source)
    (target / KERNEL).write_text(changed, encoding="utf-8", newline="\n")
    shutil.copy2(ROOT / "tests/s018_ieee.h", target / HELPER)
    patch = "".join(difflib.unified_diff(source.splitlines(keepends=True), changed.splitlines(keepends=True),
                                       fromfile="S008/" + KERNEL, tofile="S018/" + KERNEL))
    (target / "diagnostic.patch").write_text(patch, encoding="utf-8", newline="\n")
    for path in SOURCES:
        if path != KERNEL and canonical_bytes(ROOT / path) != canonical_bytes(target / path):
            raise ValueError("unexpected source difference: " + path)
    manifest = dict(project=str(target), baseline="140dbdf", purpose="Div/Sqrt precision diagnosis only",
        formal_sources=production, files={p: sha256(target / p) for p in (*SOURCES, HELPER)},
        preserved=["input quantization", "output quantization", "EMA order", "dtype/shape", "world/count sum"],
        restrictions="No promotion, platform submission or performance work")
    dump(target / "manifest.json", manifest)
    verify(manifest)
    return manifest


def verify(manifest):
    production_check()
    project = Path(manifest["project"])
    for path, expected in manifest["files"].items():
        if sha256(project / path) != expected:
            raise ValueError("diagnostic source changed: " + path)
    if (project / KERNEL).read_text(encoding="utf-8") != render((ROOT / KERNEL).read_text(encoding="utf-8")):
        raise ValueError("candidate is not the expected exact Div/Sqrt diagnostic")
    if canonical_bytes(project / HELPER) != canonical_bytes(ROOT / "tests/s018_ieee.h"):
        raise ValueError("candidate helper differs from the host-tested helper")


def jobs(output):
    case, data, _ = public_sample(output / "known-sample")
    yield case, data
    for original, data in original_cases():
        yield make_case(f"compact_{original['dtype']}_{original['count_type']}", dtype=original["dtype"],
            count_type=original["count_type"], c=15, counts=original["counts"],
            momentum=original["momentum"], eps=original["eps"]), data
    for case in s015_cases():
        if case["name"] in ("Q_zero_after_q_eps1e-08", "Q_half_input_eps1e-08"):
            yield case, data_for(case)


def run(manifest, runner, output, baseline):
    before = production_check()
    verify(manifest)
    project = Path(manifest["project"]).resolve()
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    vendor = project / "build/packages/vendors/sync_batch_norm_gather_stats_custom"
    env = isolated_system_env(home, output / "environment", "original")
    env["ASCEND_CUSTOM_OPP_PATH"] = str(vendor)
    env["LD_LIBRARY_PATH"] = str(vendor / "op_api/lib") + os.pathsep + env["LD_LIBRARY_PATH"]
    env["S013_PROBE_TENSOR_MODE"] = "guarded"
    results = {}
    for case, data in jobs(output):
        folder = output / "cases" / case["name"]
        meta, values = run_one(case, data, folder, runner, env)
        row = dict(case=case, run=meta)
        if values is not None:
            if not Path(meta["library"]).resolve().is_relative_to(project):
                raise RuntimeError("wrong diagnostic API library: " + meta["library"])
            row["vs_reference"] = compare_all(values, old.golden(case, data))
            previous = baseline / "captures" / case["name"] / "A_qin_qout"
            if case["name"].startswith("compact_") or case["name"] == "known_sample_seed42":
                require_input_identity(previous, data)
                baseline_values = read_outputs(previous, case)
                row["S008_vs_reference"] = compare_all(baseline_values, old.golden(case, data))
                row["vs_S008"] = compare_all(values, baseline_values)
        results[case["name"]] = row
        dump(output / "results.json", results)
        compact = lambda key: {name: v["mismatched"] for name, v in row.get(key, {}).items()}
        print(case["name"] + " " + json.dumps(dict(status=meta["status"],
              candidate=compact("vs_reference"), baseline=compact("S008_vs_reference"))), flush=True)
    verify(manifest)
    if production_check() != before:
        raise RuntimeError("formal sources changed during diagnostic")
    errors = [name for name, row in results.items() if row["run"]["status"] != "EXECUTED" or
              row["run"].get("guards") != "OK"]
    compact_rows = [row for name, row in results.items() if name.startswith("compact_")]
    inv_fixed = len(compact_rows) == 4 and all(row.get("vs_reference", {}).get("batch_invstd", {}).get(
        "mismatched", -1) == 0 for row in compact_rows)
    compact_means_pass = len(compact_rows) == 4 and all(row.get("vs_reference", {}).get(name, {}).get(
        "mismatched", -1) == 0 for row in compact_rows for name in ("batch_mean", "new_mean"))
    sample = results.get("known_sample_seed42", {}).get("vs_reference", {})
    sample_pass = len(sample) == 4 and all(v["mismatched"] == 0 for v in sample.values())
    traps = [row.get("vs_reference", {}) for name, row in results.items() if name.startswith("Q_")]
    traps_pass = len(traps) == 2 and all(len(row) == 4 and all(v["mismatched"] == 0 for v in row.values())
                                      for row in traps)
    summary = dict(status="DIAGNOSTIC_ONLY", platform_WA="UNRESOLVED", formal_baseline="140dbdf",
        captured_cases=len(results), execution_or_guard_errors=errors, known_sample_zero_mismatch=sample_pass,
        quantization_traps_zero_mismatch=traps_pass,
        compact_invstd_zero_mismatch_all_four=inv_fixed,
        compact_mean_outputs_zero_mismatch=compact_means_pass,
        compact_new_variance={name: row.get("vs_reference", {}).get("new_variance", {}).get("mismatched")
                              for name, row in results.items() if name.startswith("compact_")},
        note="Only Div/Sqrt changed. Reference's fp64 variance expression is a separate unresolved mechanism.")
    dump(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if not errors and sample_pass and traps_pass and inv_fixed and compact_means_pass else 2


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path)
    action.add_argument("--run", type=Path, help="candidate manifest.json")
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path, default=TOPIC /
        "explorations/logs/EXP_S017/20261128T055554Z-1177/audit")
    args = parser.parse_args()
    if args.prepare:
        manifest = prepare(args.prepare)
        print(json.dumps(manifest, indent=2))
        return 0
    if args.runner is None or args.output is None:
        parser.error("--run requires --runner and --output")
    output = require_destination(args.output)
    output.mkdir(parents=True)
    manifest = json.loads(args.run.read_text(encoding="utf-8"))
    return run(manifest, args.runner.resolve(), output, args.baseline.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
