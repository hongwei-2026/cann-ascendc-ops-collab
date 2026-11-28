#!/usr/bin/env python3
"""Audit S015 A/C against the quantized reference; never build or promote a kernel."""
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
from s010_builtin_compare import original_cases
from s013_cases import make_case
from s013_probe import ROOT, compare_all, dump, isolated_system_env, run_one, source_manifest
from s015_experiment import cases as s015_cases, cpu_candidate, data_for, read_outputs
from s015_prepare import VARIANTS, verify

A, C = "A_qin_qout", "C_qin_nativeout"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference_raw(case, data):
    """Mirror reference.py before final q16. Only valid for W=1, one count."""
    if case["world"] != 1 or data["sample_count"].size != 1:
        raise ValueError("original reference is not an oracle for multi-world/count")
    q = old.reference._q16
    s, sq, mn, vr = [q(data[k]).reshape(-1) for k in
                     ("total_sum", "total_square_sum", "mean", "variance")]
    n = np.float64(data["sample_count"].reshape(-1)[0])
    m, eps = np.float64(case["momentum"]), np.float64(case["eps"])
    with np.errstate(all="ignore"):
        bm = np.float32(s / np.float32(n))
        var = np.float32(np.float32(sq / np.float32(n)) - np.float32(bm * bm))
        inv = np.float32(np.float32(1) / np.sqrt(np.float32(var + np.float32(eps))))
        unbias = np.float64(np.inf) if n == 1 else n / (n - 1)
        nm = np.float32(np.float32(1 - m) * mn + np.float32(m) * bm)
        nv = np.float32(unbias * m * np.float64(var) + np.float64(1 - m) * vr)
    result = [bm, inv, nm, nv]
    if not all(np.array_equal(q(x), y.astype(np.float32), equal_nan=True)
               for x, y in zip(result, old.golden(case, data))):
        raise ValueError("raw reference mirror no longer matches reference.py")
    return result


def exact_mask(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))


def scalar(value):
    v = np.float32(value)
    return dict(value=str(v), f32_bits=f"0x{int(v.view(np.uint32)):08x}")


def half_cell(value):
    """Record distances to the neighboring half midpoints, in exact f64 arithmetic."""
    with np.errstate(all="ignore"):
        h = np.float16(value)
        if not np.isfinite(h) or not np.isfinite(value):
            return dict(rounded=str(h), special=True)
        lo = np.nextafter(h, np.float16(-np.inf), dtype=np.float16)
        hi = np.nextafter(h, np.float16(np.inf), dtype=np.float16)
        result = dict(rounded=str(h), half_bits=f"0x{int(h.view(np.uint16)):04x}")
        for label, neighbor in (("lower", lo), ("upper", hi)):
            if np.isfinite(neighbor):
                midpoint = (np.float64(h) + np.float64(neighbor)) / 2
                result[label + "_midpoint"] = float(midpoint)
                result["distance_to_" + label] = float(np.float64(value) - midpoint)
        return result


def analyze_pair(case, data, a, raw_c, limit=16):
    """raw_c must come from the float C template, including promoted half inputs."""
    if any(x.size != case["c"] for group in (a, raw_c) for x in group):
        raise ValueError("pair output size mismatch")
    promoted = dict(case, dtype="f32")
    float_data = {k: v if k == "sample_count" else v.astype(np.float32) for k, v in data.items()}
    with np.errstate(all="ignore"):
        qc = [old.reference._q16(v) for v in raw_c]
        fp32 = cpu_candidate(promoted, float_data, C)
        result = dict(A_vs_q16_C=compare_all(a, qc), C_vs_cpu_fp32=compare_all(raw_c, fp32),
                      raw_C_is_float_template=True, examples={})
        valid = case["world"] == 1 and data["sample_count"].size == 1
        gold = list(old.golden(case, data)) if valid else None
        raw_ref = reference_raw(case, data) if valid else None
        if valid:
            result.update(A_vs_reference=compare_all(a, gold), q16_C_vs_reference=compare_all(qc, gold),
                          C_vs_raw_reference=compare_all(raw_c, raw_ref),
                          oracle="reference.py; W=1 and exactly one count")
        else:
            result["oracle"] = "No authoritative reference for W>1/count>1; fp32 model is diagnostic only"
        result["measurement_exact_by_output"] = {
            name: bool(np.all(exact_mask(x, y))) for name, x, y in zip(old.NAMES, a, qc)}
        for j, name in enumerate(old.NAMES):
            bad = ~exact_mask(a[j], qc[j])
            if gold is not None:
                bad |= ~exact_mask(a[j], gold[j]) | ~exact_mask(qc[j], gold[j])
            rows = []
            for i in np.flatnonzero(bad)[:limit]:
                row = dict(index=int(i), A=scalar(a[j][i]), C_raw=scalar(raw_c[j][i]),
                           q16_C=scalar(qc[j][i]), cpu_fp32=scalar(fp32[j][i]),
                           C_half_cell=half_cell(raw_c[j][i]))
                if gold is not None:
                    row.update(golden=scalar(gold[j][i]), reference_raw=scalar(raw_ref[j][i]),
                               reference_half_cell=half_cell(raw_ref[j][i]))
                rows.append(row)
            result["examples"][name] = rows
    result["caution"] = ("A != q16(C) can include template, arithmetic, final Cast or invstd scalar repair differences; "
                         "do not attribute causality to Cast alone. Special values are reported separately.")
    return result


def public_sample(folder):
    # Execute the actual generator, rather than maintaining another random input recipe.
    import sample
    sample.generate(folder)
    case = make_case("known_sample_seed42", dtype="f32", c=6)
    data = {}
    for name in ("total_sum", "total_square_sum", "sample_count", "mean", "variance"):
        value = np.fromfile(folder / "input" / (name + ".bin"),
                            dtype=np.int32 if name == "sample_count" else np.float32)
        shape = case["sum_shape"] if name.startswith("total_") else value.shape
        data[name] = value.reshape(shape)
    gold = [np.fromfile(folder / "golden" / (name + ".bin"), dtype=np.float32) for name in old.NAMES]
    return case, data, gold


def sample_fingerprint(folder):
    case, data, gold = public_sample(folder)
    rows = {variant: compare_all(cpu_candidate(case, data, variant), gold) for variant in VARIANTS}
    return dict(status="CPU_ONLY", device_executed=False, variants=rows,
                input_sha256={name: hashlib.sha256(v.tobytes()).hexdigest() for name, v in data.items()},
                caution="This local C=6 sample is not proved identical to platform point 1; do not map 83.33% onto it.")


def require_input_identity(folder, data):
    for name, value in data.items():
        path = folder / "input" / (name + ".bin")
        if not path.is_file() or path.read_bytes() != value.tobytes():
            raise ValueError(f"saved input differs from regenerated data: {path}")


def audit_existing(run_root, output):
    source = run_root / "records/results.json"
    rows = json.loads(source.read_text(encoding="utf-8"))
    if set(rows) != {case["name"] for case in s015_cases()}:
        raise ValueError("original S015 results incomplete or case definitions changed")
    report = dict(status="AUDIT_OF_EXISTING_DEVICE_FILES", source=str(source), source_sha256=digest(source),
                  new_device_calls=0, rows={})
    for name, row in rows.items():
        case, entries = row["case"], row["variants"]
        entry = dict(case=case, saved_execution_status={v: e.get("run", {}).get("status") for v, e in entries.items()},
                     saved_comparisons={v: {k: e[k] for k in
                     ("vs_reference", "vs_cpu_candidate", "vs_system_native") if k in e}
                     for v, e in entries.items()})
        if all(entries.get(v, {}).get("run", {}).get("status") == "EXECUTED" for v in (A, C)):
            data = data_for(case)
            for variant in (A, C):
                folder = run_root / "records/variants" / variant / name
                require_input_identity(folder, data)
                saved_hashes = entries[variant].get("output_hashes", {})
                if set(saved_hashes) != set(old.NAMES):
                    raise ValueError(f"missing original output hashes: {variant}/{name}")
                for key, expected in saved_hashes.items():
                    if digest(folder / "output" / (key + ".bin")) != expected:
                        raise ValueError(f"output changed since S015: {variant}/{name}/{key}")
            if case["dtype"] == "f32":
                a = read_outputs(run_root / "records/variants" / A / name, case)
                c = read_outputs(run_root / "records/variants" / C / name, case)
                entry["pair"] = analyze_pair(case, data, a, c)
            else:
                entry["raw_C"] = "UNAVAILABLE: S015 C keeps the half template output quantized"
        else:
            entry["pair"] = "UNAVAILABLE: original A/C execution did not complete"
        report["rows"][name] = entry
        counts = {key: {v: x["mismatched"] for v, x in val.items()}
                  for key, val in entry.get("pair", {}).items()
                  if key in ("A_vs_reference", "A_vs_q16_C")} if isinstance(entry.get("pair"), dict) else {}
        print("EXISTING " + name + " " + json.dumps(counts), flush=True)
    dump(output / "existing-audit.json", report)
    return report


def capture_compact(run_root, output):
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    manifest = json.loads((run_root / "projects/manifest.json").read_text(encoding="utf-8"))
    verify(manifest)
    env_base = isolated_system_env(home, output / "environment", "original")
    jobs = []
    case, data, _ = public_sample(output / "capture-sample-input")
    jobs.append((case, data))
    for previous, data in original_cases():
        case = make_case(f"compact_{previous['dtype']}_{previous['count_type']}",
                         dtype=previous["dtype"], count_type=previous["count_type"], c=15,
                         counts=previous["counts"], momentum=previous["momentum"], eps=previous["eps"])
        jobs.append((case, data))
    report = dict(status="DEVICE_CAPTURE", cases={}, runners={})
    envs = {}
    for variant in (A, C):
        project = Path(manifest["variants"][variant]["project"]).resolve()
        vendor = project / "build/packages/vendors/sync_batch_norm_gather_stats_custom"
        runner = run_root / "tools" / (variant + "_runner")
        if not runner.is_file() or not (vendor / "op_api/lib/libcust_opapi.so").is_file():
            raise FileNotFoundError(f"S015 compiled artifacts unavailable: {variant}; no automatic rebuild")
        env = dict(env_base, ASCEND_CUSTOM_OPP_PATH=str(vendor), S013_PROBE_TENSOR_MODE="guarded")
        env["LD_LIBRARY_PATH"] = str(vendor / "op_api/lib") + os.pathsep + env_base["LD_LIBRARY_PATH"]
        envs[variant] = env
        report["runners"][variant] = dict(path=str(runner), sha256=digest(runner),
            api_sha256=digest(vendor / "op_api/lib/libcust_opapi.so"), project=str(project))
    for case, data in jobs:
        row, values = dict(case=case, runs={}), {}
        for variant in (A, C):
            actual_case, actual_data = case, data
            if variant == C:
                actual_case = dict(case, dtype="f32")
                actual_data = {k: v if k == "sample_count" else v.astype(np.float32) for k, v in data.items()}
                if not all(np.array_equal(old.reference._q16(data[k]), old.reference._q16(actual_data[k]), equal_nan=True)
                           for k in data if k != "sample_count"):
                    raise ValueError("promoting half inputs changed quantized input values")
            folder = output / "captures" / case["name"] / variant
            meta, result = run_one(actual_case, actual_data, folder, run_root / "tools" / (variant + "_runner"),
                                   envs[variant])
            if result is not None:
                project = Path(manifest["variants"][variant]["project"]).resolve()
                if not Path(meta["library"]).resolve().is_relative_to(project):
                    raise RuntimeError("wrong variant library: " + meta["library"])
            row["runs"][variant], values[variant] = meta, result
        row["C_input_promotion"] = "half -> exact f32" if case["dtype"] == "f16" else "original f32"
        if all(values[v] is not None for v in (A, C)):
            row["pair"] = analyze_pair(case, data, values[A], values[C])
            # C captures are only 6/15 channels: retain all original raw numbers/bits.
            row["raw_values"] = {v: {name: [scalar(x) for x in array] for name, array in zip(old.NAMES, group)}
                                 for v, group in values.items()}
        report["cases"][case["name"]] = row
        dump(output / "capture-results.json", report)
        print("CAPTURE " + case["name"] + " " + json.dumps({
            "status": {v: m["status"] for v, m in row["runs"].items()},
            "A_vs_reference": {k: x["mismatched"] for k, x in row.get("pair", {}).get("A_vs_reference", {}).items()},
            "measurement_exact": row.get("pair", {}).get("measurement_exact_by_output")}), flush=True)
    verify(manifest)
    return report


def self_test(output):
    fingerprint = sample_fingerprint(output / "known-sample")
    assert all(x["mismatched"] == 0 for x in fingerprint["variants"][A].values())
    assert any(x["mismatched"] for x in fingerprint["variants"]["D_nativein_nativeout"].values())
    case, data, gold = public_sample(output / "selftest-sample")
    raw = reference_raw(case, data)
    result = analyze_pair(case, data, gold, raw)
    assert all(result["measurement_exact_by_output"].values())
    assert all(x["mismatched"] == 0 for x in result["A_vs_reference"].values())
    bad = [x.copy() for x in gold]
    bad[0][0] += 1
    assert analyze_pair(case, data, bad, raw)["A_vs_reference"]["batch_mean"]["mismatched"] == 1
    for case, data in original_cases():
        raw = reference_raw(case, data)
        assert all(x.size == 15 for x in raw)
        mirrored = [old.reference._q16(x) for x in raw]
        assert all(analyze_pair(case, data, mirrored, raw)["measurement_exact_by_output"].values())
    assert half_cell(np.float32(1))["upper_midpoint"] == 1.00048828125
    assert half_cell(np.float32(np.inf))["special"]
    # Exercise serialization, original-input hashes, and changed-output rejection.
    with tempfile.TemporaryDirectory(prefix="simulated-io-", dir=output) as temp:
        base = Path(temp)
        case = next(c for c in s015_cases() if c["name"] == "S_single_f32")
        data = data_for(case)
        entries = {}
        for variant in (A, C):
            folder = base / "records/variants" / variant / case["name"]
            (folder / "input").mkdir(parents=True)
            (folder / "output").mkdir()
            for name, value in data.items():
                value.tofile(folder / "input" / (name + ".bin"))
            values = cpu_candidate(case, data, variant)
            hashes = {}
            for name, value in zip(old.NAMES, values):
                path = folder / "output" / (name + ".bin")
                value.astype(np.float32).tofile(path)
                hashes[name] = digest(path)
            entries[variant] = dict(run=dict(status="EXECUTED"), output_hashes=hashes)
        dump(base / "records/results.json", {case["name"]: dict(case=case, variants=entries)})
        print("SELF-TEST: simulated saved-file audit follows; NO DEVICE CALLS.", flush=True)
        with mock.patch.object(sys.modules[__name__], "s015_cases", return_value=[case]):
            audited = audit_existing(base, base / "report")
            assert audited["rows"][case["name"]]["pair"]["raw_C_is_float_template"]
            (base / "records/variants" / A / case["name"] / "output/batch_mean.bin").write_bytes(b"changed")
            try:
                audit_existing(base, base / "corruption-test")
            except ValueError as error:
                assert "output changed" in str(error)
            else:
                raise AssertionError("modified saved output was silently accepted")
    dump(output / "sample-fingerprint.json", fingerprint)
    print("SELF-TEST PASS: reference mirror, real sample, deliberate mismatch, half midpoints, saved-file tamper rejection; NO DEVICE CALLS", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s015-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-compact", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    target = args.output.resolve()
    allowed = (ROOT / "samples/build").resolve()
    if target == allowed or not target.is_relative_to(allowed):
        parser.error("output must be a new directory below this task's samples/build")
    target.mkdir(parents=True, exist_ok=False)
    before = source_manifest()
    if not all(v["matches_s008"] for v in before.values()):
        raise RuntimeError("production sources do not match S008")
    dump(target / "production-source-check.json", before)
    if args.self_test:
        self_test(target)
        return 0
    if args.s015_root is None:
        parser.error("--s015-root is required for existing-file audits")
    root = args.s015_root.resolve()
    if not root.is_relative_to(allowed) or target.is_relative_to(root) or root.is_relative_to(target):
        parser.error("S015 and output must be separate directories below samples/build")
    fingerprint = sample_fingerprint(target / "known-sample")
    dump(target / "sample-fingerprint.json", fingerprint)
    existing = audit_existing(root, target)
    captures = capture_compact(root, target) if args.capture_compact else None
    if source_manifest() != before:
        raise RuntimeError("production sources changed during diagnostic")
    errors = []
    if captures:
        errors = [name + "/" + v for name, row in captures["cases"].items()
                  for v, meta in row["runs"].items() if meta["status"] != "EXECUTED" or meta.get("guards") != "OK"]
    summary = dict(status="DIAGNOSTIC_ONLY", platform_WA="UNRESOLVED", kernel_builds=0,
        existing_cases=len(existing["rows"]), captured_cases=len(captures["cases"]) if captures else 0,
        existing_pairs_missing=[name for name, row in existing["rows"].items()
                                if isinstance(row.get("pair"), str)],
        capture_errors=errors, production_matches_s008=True,
        public_sample_cpu={v: {k: x["mismatched"] for k, x in comps.items()}
                           for v, comps in fingerprint["variants"].items()},
        cautions=["D platform route was rejected; preserve input/output quantization.",
                  "Numerical discrepancies remain evidence, not a platform verdict.",
                  "Compare A with q16(C) per output before using C to attribute a rounding boundary."])
    dump(target / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 2 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
