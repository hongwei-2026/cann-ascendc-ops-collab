#!/usr/bin/env python3
"""Large hidden-case probe matrix for SyncBatchNormGatherStats (S012).

Reuses examples/build/s007_runner. Cases with world>1 or multi-element count are
PROBE (four semantic candidates). Oracle=True only when W=1 and countLen=1 so
local reference.py is a valid golden.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samples"))
sys.path.insert(0, str(ROOT / "tests"))
import reference  # noqa: E402
from s007_matrix import (  # noqa: E402
    NAMES,
    compare,
    golden,
    probe_golden,
)

CHANNELS_CORE = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65,
    96, 127, 128, 129, 255, 256, 257, 512, 513, 1023, 1024, 1025, 2048, 4095, 4097,
)
CHANNELS_LARGE = (8193, 16385, 32769, 65537, 131073, 262145, 524289)
CHANNELS_EXTRA = (10, 12, 20, 40, 80, 160, 192, 320, 384, 768, 1536, 3072)
WORLDS = (1, 2, 3, 4, 8)
ATTRS = (
    ("default", 0.1, 1e-5),
    ("mom0", 0.0, 1e-5),
    ("mom1", 1.0, 1e-5),
    ("mom03", 0.3, 1e-3),
    ("eps0", 0.1, 0.0),
    ("eps_big", 0.1, 0.1),
)


def cases():
    result = []
    # ---- A. dtype × count_type × C (W=1, single count) ----
    for dtype in ("f32", "f16"):
        for count_type in ("i32", "i64"):
            for c in CHANNELS_CORE + CHANNELS_EXTRA:
                result.append(_case(
                    f"A_normal_{dtype}_{count_type}_c{c}", dtype, count_type, c, 1, [100],
                    0.1, 1e-5, "normal", True))
            for c in (8, 33, 65, 257, 1025):
                for label, mom, eps in ATTRS:
                    result.append(_case(
                        f"A_attr_{label}_{dtype}_{count_type}_c{c}", dtype, count_type, c, 1, [100],
                        mom, eps, "normal", True))
            for kind, count, mom, eps in (
                ("one", 1, 0.1, 1e-5),
                ("zero_var", 100, 0.1, 0.0),
                ("negative_var", 100, 0.1, 1e-5),
                ("quant_trap", 100, 0.1, 1e-5),
                ("rounding", 100, 0.1, 1e-5),
            ):
                result.append(_case(
                    f"A_{kind}_{dtype}_{count_type}", dtype, count_type, 6, 1, [count],
                    mom, eps, kind, True))
            for count in (0, 2, 3, 7, 16, 63, 257, 65535, 16777215, 16777217):
                result.append(_case(
                    f"A_count{count}_{dtype}_{count_type}", dtype, count_type, 33, 1, [count],
                    0.3, 0.001, "normal", True))
            result.append(_case(
                f"A_rank1_{dtype}_{count_type}", dtype, count_type, 17, 1, [100],
                0.1, 1e-5, "normal", True, rank="rank1"))

    # ---- B. world / multi-count PROBE (semantic adjudication) ----
    for dtype in ("f32", "f16"):
        for count_type in ("i32", "i64"):
            for world in WORLDS:
                if world == 1:
                    continue
                for c in (8, 17, 33, 64):
                    result.append(_case(
                        f"B_w{world}_equal_c{c}_{dtype}_{count_type}", dtype, count_type, c, world,
                        [50] * world, 0.1, 1e-5, "normal", False))
                    result.append(_case(
                        f"B_w{world}_globalN_c{c}_{dtype}_{count_type}", dtype, count_type, c, world,
                        [100], 0.1, 1e-5, "normal", False))
                counts = [10 * (i + 1) for i in range(world)]
                result.append(_case(
                    f"B_w{world}_unequal_{dtype}_{count_type}", dtype, count_type, 32, world,
                    counts, 0.1, 1e-5, "normal", False))
            result.append(_case(
                f"B_count_gt_world_{dtype}_{count_type}", dtype, count_type, 16, 2,
                [40, 60, 10], 0.1, 1e-5, "normal", False))
            result.append(_case(
                f"B_count_lt_world_{dtype}_{count_type}", dtype, count_type, 16, 4,
                [25, 25], 0.1, 1e-5, "normal", False))
            result.append(_case(
                f"B_count1_w2_special_{dtype}_{count_type}", dtype, count_type, 16, 2,
                [1, 1], 0.1, 1e-5, "normal", False))

    # ---- C. large-C regression (oracle W=1) ----
    for c in CHANNELS_LARGE:
        result.append(_case(
            f"C_large_f32_i32_c{c}", "f32", "i32", c, 1, [100], 0.1, 1e-5, "normal", True))
        result.append(_case(
            f"C_large_f16_i64_c{c}", "f16", "i64", c, 1, [100], 0.1, 1e-5, "normal", True))

    # ---- D. multi-world + large-ish C PROBE ----
    for world, c in ((2, 257), (2, 1025), (4, 65), (8, 33)):
        result.append(_case(
            f"D_w{world}_c{c}_f32_i32", "f32", "i32", c, world, [40] * world,
            0.1, 1e-5, "normal", False))

    return result


def _case(name, dtype, count_type, c, world, counts, momentum, eps, kind, oracle, rank="rank2"):
    return dict(name=name, dtype=dtype, count_type=count_type, c=c, world=world,
                counts=list(counts), momentum=momentum, eps=eps, kind=kind,
                oracle=oracle, rank=rank)


def inputs_for(case, seed):
    rng = np.random.default_rng(seed)
    c, world = case["c"], case["world"]
    dtype = np.float16 if case["dtype"] == "f16" else np.float32
    count_dtype = np.int64 if case["count_type"] == "i64" else np.int32
    sums = rng.uniform(-80, 80, (world, c)).astype(dtype)
    squares = rng.uniform(1000, 5000, (world, c)).astype(dtype)
    mean = rng.uniform(-5, 5, c).astype(dtype)
    variance = rng.uniform(1, 10, c).astype(dtype)
    kind = case["kind"]
    if kind == "one":
        pattern_s = np.array([1, 1, 0, 2, -1, 0], dtype=dtype)
        pattern_q = np.array([2, 0, 0, 4, 2, 1], dtype=dtype)
        sums[:] = np.resize(pattern_s, c)
        squares[:] = np.resize(pattern_q, c)
    elif kind in ("zero_var", "negative_var"):
        sums.fill(100)
        squares.fill(100 if kind == "zero_var" else 50)
    elif kind == "quant_trap":
        sums.fill(10)
        squares.fill(np.float32(100.001).astype(dtype))
        mean.fill(0.1)
        variance.fill(0.9)
    elif kind == "rounding":
        base = np.array([465.5, 442.5, 411.25, 465, 378, 100], dtype=np.float32)
        sq = np.array([4080, 2088, 2590, 3672, 3806, 100.001], dtype=np.float32)
        sums[:] = base.astype(dtype)
        squares[:] = sq.astype(dtype)
        mean.fill(3)
        variance[:] = np.array([6.375, 4.45703125, 7.65234375, 3.19921875, 4.734375, 1],
                               dtype=dtype)
    return dict(total_sum=sums, total_square_sum=squares,
                sample_count=np.asarray(case["counts"], dtype=count_dtype),
                mean=mean, variance=variance)


def run_case(case, index, base, executable, env):
    directory = base / case["name"]
    for folder in ("input", "output", "golden"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        (directory / "output" / (name + ".bin")).unlink(missing_ok=True)
        (directory / "golden" / (name + ".bin")).unlink(missing_ok=True)
    seed = 20261126 + index
    data = inputs_for(case, seed)
    for name, value in data.items():
        value.tofile(directory / "input" / (name + ".bin"))
    (directory / "case.json").write_text(json.dumps(dict(case, seed=seed), indent=2), encoding="utf-8")
    args = [str(executable), str(directory), env.get("DEVICE_ID", "0"), str(case["c"]),
            str(case["world"]), str(len(case["counts"])), case["dtype"], case["count_type"],
            str(case["momentum"]), str(case["eps"]), case.get("rank", "rank2")]
    try:
        proc = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=300, errors="replace")
        (directory / "runner.log").write_text(proc.stdout, encoding="utf-8")
        if proc.returncode:
            return dict(status="ERROR", detail=f"runner exit {proc.returncode}: {proc.stdout[-1000:]}")
        output = []
        for i, name in enumerate(NAMES):
            dtype = (np.float16 if case["dtype"] == "f16" else np.float32) if i < 2 else np.float32
            value = np.fromfile(directory / "output" / (name + ".bin"), dtype=dtype)
            if value.size != case["c"]:
                raise ValueError(f"{name}: expected {case['c']} values, got {value.size}")
            output.append(value)
        if not case["oracle"]:
            alternatives = {}
            for world_mode in ("first", "sum"):
                for count_mode in ("first", "sum"):
                    label = f"world_{world_mode}_count_{count_mode}"
                    candidate = probe_golden(case, data, world_mode, count_mode)
                    alternatives[label] = {
                        name: compare(value, want) for name, value, want in zip(NAMES, output, candidate)
                    }
            return dict(status="PROBE", detail="semantic candidates; adjudicate vs ACLNN/platform",
                        candidates=alternatives)
        expected = golden(case, data)
        comparisons = {name: compare(value, want) for name, value, want in zip(NAMES, output, expected)}
        for name, value in zip(NAMES, expected):
            value.tofile(directory / "golden" / (name + ".bin"))
        return dict(status="FAIL" if any(x["mismatched"] for x in comparisons.values()) else "PASS",
                    sample_rule_status="PASS" if all(x["sample_rule_pass"] for x in comparisons.values()) else "FAIL",
                    outputs=comparisons)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return dict(status="ERROR", detail=str(error))


def select_cases(matrix, name=None, prefix=None, limit=None):
    selected = []
    for i, case in enumerate(matrix):
        if name and case["name"] != name:
            continue
        if prefix and not case["name"].startswith(prefix):
            continue
        selected.append((i, case))
        if limit is not None and len(selected) >= limit:
            break
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "samples" / "build" / "s012")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--case")
    parser.add_argument("--prefix", help="Run cases whose name starts with prefix (A_/B_/C_/D_)")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    matrix = cases()
    if args.list or args.self_test:
        groups = {g: sum(1 for c in matrix if c["name"].startswith(g)) for g in ("A_", "B_", "C_", "D_")}
        oracle = sum(1 for c in matrix if c["oracle"])
        probe = len(matrix) - oracle
        if args.self_test:
            assert len({c["name"] for c in matrix}) == len(matrix)
            assert len(matrix) >= 450
            # W=1 single count must match reference self-consistency
            for i, case in enumerate(matrix[:5]):
                data = inputs_for(case, 20261126 + i)
                if case["oracle"]:
                    expected = golden(case, data)
                    assert all(compare(x, x)["mismatched"] == 0 for x in expected)
            case = next(c for c in matrix if c["oracle"])
            def fake_runner(cmd, **kwargs):
                folder = Path(cmd[1])
                output = golden(case, inputs_for(case, 20261126 + matrix.index(case)))
                for name, value in zip(NAMES, output):
                    value.tofile(folder / "output" / (name + ".bin"))
                return subprocess.CompletedProcess(cmd, 0, stdout="")
            with tempfile.TemporaryDirectory(prefix="s012-selftest-", dir=ROOT / "tests") as tmp:
                with mock.patch("subprocess.run", side_effect=fake_runner):
                    idx = matrix.index(case)
                    result = run_case(case, idx, Path(tmp), Path("fake"), {})
                assert result["status"] == "PASS"
            print(f"SELF-TEST PASS: {len(matrix)} cases groups={groups} oracle={oracle} probe={probe}")
            return 0
        print(json.dumps(dict(total=len(matrix), groups=groups, oracle=oracle, probe=probe), indent=2))
        return 0

    home = os.environ.get("ASCEND_HOME_PATH")
    executable = ROOT / "examples" / "build" / "s007_runner"
    if not home or not executable.is_file():
        raise RuntimeError("Initialize CANN and run bash build.sh -j8 -e first (needs s007_runner)")
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=True)
    vendor = ROOT / "build" / "packages" / "vendors" / "sync_batch_norm_gather_stats_custom"
    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = str(vendor) + os.pathsep + env.get("ASCEND_CUSTOM_OPP_PATH", "")
    env["LD_LIBRARY_PATH"] = os.pathsep.join((str(vendor / "op_api" / "lib"),
                                               str(Path(home) / "lib64"), env.get("LD_LIBRARY_PATH", "")))
    selected = select_cases(matrix, args.case, args.prefix, args.limit)
    if not selected:
        parser.error("no cases selected")
    results = {}
    for position, (i, case) in enumerate(selected, 1):
        result = run_case(case, i, base, executable, env)
        results[case["name"]] = result
        print(f"{position}/{len(selected)} {case['name']}: {result['status']} "
              + json.dumps(result, ensure_ascii=False)[:500], flush=True)
        (base / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    totals = {key: sum(r["status"] == key for r in results.values())
              for key in ("PASS", "FAIL", "ERROR", "PROBE")}
    print("TOTAL " + json.dumps(totals) + " (PROBE needs ACLNN/platform adjudication)", flush=True)
    return int(totals["FAIL"] > 0 or totals["ERROR"] > 0)


if __name__ == "__main__":
    sys.exit(main())
