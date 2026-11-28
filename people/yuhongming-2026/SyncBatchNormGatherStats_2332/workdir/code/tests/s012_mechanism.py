#!/usr/bin/env python3
"""CPU oracles for SyncBatchNormGatherStats: kernel vs reference vs candidates.

No Ascend device required. Use this to map where hidden-platform WA can come from
before spending 910B cycles.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "samples"))
import reference  # noqa: E402

NAMES = ("batch_mean", "batch_invstd", "new_mean", "new_variance")
q16 = reference._q16


def _unbias(n: float) -> float:
    if n == 1.0:
        return float("inf")
    return n / (n - 1.0)


def _finish(mean_all, inv, new_mean, new_var, in_dtype):
    return (
        q16(mean_all).astype(in_dtype),
        q16(inv).astype(in_dtype),
        q16(new_mean),
        q16(new_var),
    )


def _invstd(batch_var, eps):
    with np.errstate(all="ignore"):
        var_eps = np.float32(batch_var + np.float32(eps))
        inv = np.float32(np.float32(1.0) / np.sqrt(var_eps))
        # Mirror kernel scalar patch after Quant: negative → NaN; 0/0 → +Inf
        neg = var_eps < 0.0
        zero = var_eps == 0.0
        inv = inv.copy()
        inv[neg] = np.nan
        # where sqrt path yielded 0 for zero denom
        mask = zero & (inv == 0.0)
        inv[mask] = np.inf
        return inv


def kernel_model(total_sum, total_square_sum, sample_count, mean, variance, momentum=0.1, eps=1e-5,
                 world_mode="sum", count_mode="sum", var_order="fused"):
    """Approximate formal kernel arithmetic (fp32 mid + fp16 grid)."""
    sums = q16(np.asarray(total_sum, dtype=np.float32))
    squares = q16(np.asarray(total_square_sum, dtype=np.float32))
    if sums.ndim == 1:
        sums = sums.reshape(1, -1)
        squares = squares.reshape(1, -1)
    if world_mode == "first":
        acc_sum = sums[0].copy()
        acc_sq = squares[0].copy()
    else:
        acc_sum = np.zeros(sums.shape[1], dtype=np.float32)
        acc_sq = np.zeros(sums.shape[1], dtype=np.float32)
        for i in range(sums.shape[0]):
            acc_sum = np.float32(acc_sum + sums[i])
            acc_sq = np.float32(acc_sq + squares[i])
    counts = np.asarray(sample_count).reshape(-1)
    n = float(counts[0] if count_mode == "first" else np.sum(counts, dtype=np.int64))
    mn = q16(np.asarray(mean, dtype=np.float32)).reshape(-1)
    vr = q16(np.asarray(variance, dtype=np.float32)).reshape(-1)
    m = float(momentum)
    with np.errstate(all="ignore"):
        mean_all = np.float32(acc_sum / np.float32(n))
        sq_all = np.float32(acc_sq / np.float32(n))
        batch_var = np.float32(sq_all - np.float32(mean_all * mean_all))
        inv = _invstd(batch_var, eps)
        new_mean = np.float32(np.float32(1.0 - m) * mn + np.float32(m) * mean_all)
        factor = _unbias(n)
        if var_order == "fused":
            # formal: unbiasMom = unbias * m; then * batch_var
            load = np.float32(np.float32(factor * m) * batch_var)
        elif var_order == "split":
            # S011 candidate: (batch_var * unbias) * m
            load = np.float32(np.float32(batch_var * np.float32(factor)) * np.float32(m))
        else:  # ref-like fp64 chain
            load = np.float32(factor * m * np.float64(batch_var))
        new_var = np.float32(load + np.float32(1.0 - m) * vr)
    return _finish(mean_all, inv, new_mean, new_var, np.asarray(total_sum).dtype)


def reference_model(total_sum, total_square_sum, sample_count, mean, variance, momentum=0.1, eps=1e-5):
    """W=1 only. For W>1, reference.reshape(-1) is not a SyncBN gather formula."""
    sums = np.asarray(total_sum)
    if sums.ndim == 2 and sums.shape[0] != 1:
        raise ValueError("reference_model requires world==1; use kernel_model candidates for W>1")
    return reference.impl(total_sum, total_square_sum, sample_count, mean, variance, momentum, eps)


def collapsed_ref_first_count(total_sum, total_square_sum, sample_count, mean, variance,
                              momentum=0.1, eps=1e-5):
    """World-sum then reference with count[0] — common wrong/partial golden."""
    sums = q16(np.asarray(total_sum, dtype=np.float32))
    squares = q16(np.asarray(total_square_sum, dtype=np.float32))
    if sums.ndim == 1:
        sums = sums.reshape(1, -1)
        squares = squares.reshape(1, -1)
    acc_sum = sums[0].copy()
    acc_sq = squares[0].copy()
    for i in range(1, sums.shape[0]):
        acc_sum = np.float32(acc_sum + sums[i])
        acc_sq = np.float32(acc_sq + squares[i])
    count0 = np.asarray(sample_count).reshape(-1)[:1]
    return reference.impl(acc_sum, acc_sq, count0, mean, variance, momentum, eps)


def compare(a, b):
    close = np.isclose(a.astype(np.float64), b.astype(np.float64), rtol=1e-4, atol=1e-4, equal_nan=True)
    return int(np.count_nonzero(~close)), int(a.size)


def make_inputs(world, c, counts, dtype, seed, kind="normal"):
    rng = np.random.default_rng(seed)
    dt = np.float16 if dtype == "f16" else np.float32
    sums = rng.uniform(-40, 40, (world, c)).astype(dt)
    squares = rng.uniform(200, 2000, (world, c)).astype(dt)
    mean = rng.uniform(-3, 3, c).astype(dt)
    variance = rng.uniform(0.5, 8, c).astype(dt)
    if kind == "zero_var":
        sums.fill(100)
        squares.fill(100)
    elif kind == "negative_var":
        sums.fill(100)
        squares.fill(40)
    elif kind == "quant_trap":
        # Test_050 style
        sums.fill(10)
        squares.fill(100.001)
        mean.fill(0.1)
        variance.fill(0.9)
    elif kind == "one":
        sums.fill(1)
        squares.fill(2)
    return dict(
        total_sum=sums,
        total_square_sum=squares,
        sample_count=np.asarray(counts, dtype=np.int64),
        mean=mean,
        variance=variance,
    )


def divergence_cases():
    """Catalog of shapes/attrs that stress semantic forks."""
    cases = []
    # A. count semantics
    for counts in ([100], [50, 50], [100, 0], [30, 70], [1, 1], [0], [1]):
        cases.append(dict(tag="count", world=max(1, len(counts)), c=17, counts=counts,
                          dtype="f32", momentum=0.1, eps=1e-5, kind="normal"))
    # B. world
    for world in (1, 2, 3, 4, 8):
        cases.append(dict(tag="world", world=world, c=33, counts=[100] * world,
                          dtype="f32", momentum=0.1, eps=1e-5, kind="normal"))
        cases.append(dict(tag="world_first_count", world=world, c=33, counts=[100],
                          dtype="f32", momentum=0.1, eps=1e-5, kind="normal"))
    # C. mismatched countNum vs W
    cases.append(dict(tag="mismatch", world=2, c=16, counts=[40, 60, 10],
                      dtype="f32", momentum=0.1, eps=1e-5, kind="normal"))
    cases.append(dict(tag="mismatch", world=4, c=16, counts=[200],
                      dtype="f16", momentum=0.1, eps=1e-5, kind="normal"))
    # D. attrs / specials
    for kind, mom, eps, counts in (
        ("one", 0.1, 1e-5, [1]),
        ("zero_var", 0.1, 0.0, [100]),
        ("negative_var", 0.1, 1e-5, [100]),
        ("quant_trap", 0.1, 1e-5, [100]),
        ("normal", 0.0, 1e-5, [100]),
        ("normal", 1.0, 1e-5, [100]),
        ("normal", 0.3, 1e-3, [7]),
        ("normal", 0.1, 1e-5, [0]),
        ("normal", 0.1, 1e-5, [2]),
        ("normal", 0.1, 1e-5, [16777217]),
    ):
        cases.append(dict(tag="attr", world=1, c=8, counts=counts, dtype="f32",
                          momentum=mom, eps=eps, kind=kind))
        cases.append(dict(tag="attr", world=1, c=8, counts=counts, dtype="f16",
                          momentum=mom, eps=eps, kind=kind))
    # E. tiling-ish C
    for c in (1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 255, 256, 257, 1023, 4097):
        cases.append(dict(tag="tile", world=1, c=c, counts=[100], dtype="f32",
                          momentum=0.1, eps=1e-5, kind="normal"))
    return cases


def scan(cases=None):
    cases = cases or divergence_cases()
    modes = list(product(("first", "sum"), ("first", "sum"), ("fused", "split", "ref64")))
    rows = []
    for i, case in enumerate(cases):
        data = make_inputs(case["world"], case["c"], case["counts"], case["dtype"],
                           20261126 + i, case["kind"])
        # pad / trim sum to world
        if data["total_sum"].shape[0] != case["world"]:
            raise RuntimeError("world mismatch in generator")
        formal = kernel_model(**data, momentum=case["momentum"], eps=case["eps"],
                              world_mode="sum", count_mode="sum", var_order="fused")
        if case["world"] == 1:
            ref = reference_model(**data, momentum=case["momentum"], eps=case["eps"])
            vs_ref = {n: compare(a, b)[0] for n, a, b in zip(NAMES, formal, ref)}
            ref_note = "reference_ok_W1"
        else:
            ref = collapsed_ref_first_count(**data, momentum=case["momentum"], eps=case["eps"])
            vs_ref = {n: compare(a, b)[0] for n, a, b in zip(NAMES, formal, ref)}
            ref_note = "collapsed_world_sum_then_reference_count0"
        alts = {}
        for world_mode, count_mode, var_order in modes:
            out = kernel_model(**data, momentum=case["momentum"], eps=case["eps"],
                               world_mode=world_mode, count_mode=count_mode, var_order=var_order)
            label = f"w_{world_mode}_c_{count_mode}_v_{var_order}"
            alts[label] = {n: compare(a, b)[0] for n, a, b in zip(NAMES, out, formal)}
        rows.append(dict(
            index=i,
            tag=case["tag"],
            world=case["world"],
            c=case["c"],
            counts=list(map(int, case["counts"])),
            dtype=case["dtype"],
            momentum=case["momentum"],
            eps=case["eps"],
            kind=case["kind"],
            reference_note=ref_note,
            formal_vs_reference=vs_ref,
            formal_vs_reference_total=sum(vs_ref.values()),
            alternatives_vs_formal={k: sum(v.values()) for k, v in alts.items() if sum(v.values())},
        ))
    return rows


def summarize(rows):
    forks = [r for r in rows if r["formal_vs_reference_total"] > 0]
    by_tag = {}
    for r in forks:
        by_tag.setdefault(r["tag"], []).append(r)
    return dict(
        total_cases=len(rows),
        formal_differs_from_reference=len(forks),
        by_tag={k: len(v) for k, v in by_tag.items()},
        top_forks=sorted(forks, key=lambda r: -r["formal_vs_reference_total"])[:20],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT / "samples" / "build" / "s012_mechanism")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        data = make_inputs(1, 6, [100], "f32", 1)
        a = kernel_model(**data, world_mode="sum", count_mode="first", var_order="ref64")
        b = reference_model(**data)
        assert all(compare(x, y)[0] == 0 for x, y in zip(a, b)), "W=1 count-first ref64 must match reference"
        data2 = make_inputs(2, 8, [50, 50], "f32", 2)
        f = kernel_model(**data2, world_mode="sum", count_mode="sum", var_order="fused")
        r = collapsed_ref_first_count(**data2)  # count[0]=50 vs sum=100
        assert sum(compare(x, y)[0] for x, y in zip(f, r)) > 0
        first = kernel_model(**data2, world_mode="sum", count_mode="first", var_order="fused")
        assert sum(compare(x, y)[0] for x, y in zip(f, first)) > 0
        rows = scan()
        assert len(rows) >= 40
        assert any(r["formal_vs_reference_total"] > 0 for r in rows)
        print(f"SELF-TEST PASS: {len(rows)} divergence cases scanned")
        return 0
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = scan()
    summary = summarize(rows)
    (out / "divergence.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wrote {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
