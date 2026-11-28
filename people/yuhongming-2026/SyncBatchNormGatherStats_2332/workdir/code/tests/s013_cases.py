#!/usr/bin/env python3
"""Bounded S013 probes for gaps in S007/S012; CPU predictions are not golden."""
from __future__ import annotations

import numpy as np
import s007_matrix as old

INPUTS = ("total_sum", "total_square_sum", "sample_count", "mean", "variance")


def make_case(name, *, dtype="f16", count_type="i32", c=17, counts=(100,), world=1,
              kind="normal", momentum=0.1, eps=1e-5, layout="contiguous",
              sum_shape=None, count_shape=None, running_shape=None, exploratory=False,
              double_fill=False):
    return dict(name=name, dtype=dtype, count_type=count_type, c=c, world=world,
                counts=list(counts), kind=kind, momentum=momentum, eps=eps, layout=layout,
                sum_shape=list(sum_shape) if sum_shape is not None else [world, c],
                count_shape=list(count_shape) if count_shape is not None else [len(counts)],
                running_shape=list(running_shape) if running_shape is not None else [c],
                exploratory=exploratory, double_fill=double_fill)


def cases():
    result = []
    # S: independently adjudicate how many count entries the system reads.
    for dtype in ("f16", "f32"):
        for label, world, counts in (
            ("single", 1, [100]), ("equal", 2, [50, 50]),
            ("unequal", 2, [10, 90]), ("unequal3", 3, [10, 20, 70]),
            ("tail_count", 2, [30, 70, 900]), ("tail_count_w1", 1, [100, 900]),
        ):
            result.append(make_case(f"S_{label}_{dtype}", dtype=dtype, world=world,
                                    counts=counts, exploratory="tail_count" in label))
    # R: int32 reduction lanes (legacy groups of 16) and 4096-entry chunks.
    for world in (15, 16, 17, 63, 64, 65, 4095, 4096, 4097):
        result.append(make_case(f"R_length{world}", c=3, world=world,
                                counts=[1 + i % 3 for i in range(world)], kind="count_isolation", eps=0.0))
    for world in (16, 17, 32):
        result.append(make_case(f"R_lane_overflow_w{world}", c=3, world=world,
                                counts=[2 ** 30] * world, kind="count_isolation", eps=0.0))
    for label, n in (("i32_max", 2 ** 31 - 1), ("i64_above32", 2 ** 32 + 1),
                     ("i64_above53", 2 ** 53 + 1), ("i64_nearmax", 2 ** 63 - 1)):
        result.append(make_case(f"R_{label}", c=3, counts=[n], count_type="i64",
                                kind="count_isolation", eps=0.0))
    # Q: actual zero-after-quantization trap (S012's sum=10 does not trigger it).
    for eps in (1e-5, 1e-8, 0.0):
        result.append(make_case(f"Q_zero_after_q_eps{eps:g}", dtype="f32", kind="true_quant_trap", eps=eps))
    # E: exhaust finite fp16 bit patterns as inputs, not random mid-range values.
    for dtype in ("f16", "f32"):
        for operand in ("total_sum", "total_square_sum", "mean", "variance"):
            c = 63488 if operand in ("total_sum", "mean") else 31744
            result.append(make_case(f"E_lattice_{operand}_{dtype}", dtype=dtype, c=c,
                                    counts=[65536], kind="lattice_" + operand))
        result.append(make_case(f"E_tiny_{dtype}", dtype=dtype, c=33, counts=[2], kind="tiny"))
        for eps in (2.0 ** -32, 2.0 ** -126, 2.0 ** -149, 2.0 ** 126):
            result.append(make_case(f"E_eps{eps:g}_{dtype}", dtype=dtype, kind="zero_variance", eps=eps))
        for mom in (0.0, 0.1, 1.0):
            result.append(make_case(f"E_nonfinite_m{mom:g}_{dtype}", dtype=dtype,
                                    kind="nonfinite", momentum=mom, exploratory=True))
    # F32 values around input fp16 midpoints, including finite->inf conversion.
    result.append(make_case("E_f32_cast_thresholds", dtype="f32", c=33,
                            counts=[65536], kind="cast_thresholds", exploratory=True))
    # L: API views. Existing runners always create contiguous rank-1/2 tensors.
    for dtype in ("f16", "f32"):
        for layout in ("strided", "transpose"):
            result.append(make_case(f"L_{layout}_{dtype}", dtype=dtype, world=2, counts=[30, 70],
                                    layout=layout))
        result.append(make_case(f"L_scalar_count_{dtype}", dtype=dtype, count_shape=[]))
        result.append(make_case(f"L_rank3_{dtype}", dtype=dtype, world=6, counts=[20] * 6,
                                sum_shape=[2, 3, 17], count_shape=[2, 3], running_shape=[1, 17],
                                exploratory=True))
        result.append(make_case(f"L_scalar_all_{dtype}", dtype=dtype, c=1, sum_shape=[],
                                count_shape=[], running_shape=[], exploratory=True))
    # T: simultaneous multi-world/multi-tile, tested with two output initializations.
    for dtype in ("f16", "f32"):
        for c in (17, 257, 524289):
            result.append(make_case(f"T_w3_c{c}_{dtype}", dtype=dtype, c=c, world=3,
                                    counts=[10, 30, 60], double_fill=True))
    return result


def finite_half(positive=False):
    bits = np.arange(0x7C00, dtype=np.uint16)
    if not positive:
        bits = np.concatenate([bits, bits | np.uint16(0x8000)])
    return bits.view(np.float16).astype(np.float32)


def inputs_for(case):
    # Seed depends on name, not selection order; --case reproduces --all bytes.
    import hashlib
    seed = int.from_bytes(hashlib.sha256(case["name"].encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    w, c = case["world"], case["c"]
    sums = rng.uniform(-20, 20, (w, c)).astype(np.float32)
    squares = rng.uniform(500, 1500, (w, c)).astype(np.float32)
    mean = rng.uniform(-1, 1, c).astype(np.float32)
    variance = rng.uniform(1, 4, c).astype(np.float32)
    kind = case["kind"]
    if kind == "count_isolation":
        sums.fill(0)
        squares.fill(1)
        mean.fill(0.25)
        variance.fill(1)
    elif kind in ("true_quant_trap", "zero_variance"):
        sums.fill(100)
        squares.fill(100.001 if kind == "true_quant_trap" else 100)
        mean.fill(0)
        variance.fill(1)
    elif kind.startswith("lattice_"):
        operand = kind[len("lattice_"):]
        sums.fill(0)
        squares.fill(65504)
        mean.fill(0)
        variance.fill(1)
        values = finite_half(operand in ("total_square_sum", "variance"))
        {"total_sum": sums, "total_square_sum": squares,
         "mean": mean, "variance": variance}[operand][...] = values
    elif kind == "tiny":
        tiny = np.resize(np.array([0., -0., 2 ** -25, 2 ** -24, 2 ** -23, 2 ** -16, 2 ** -14,
                                   -2 ** -24, -2 ** -16], dtype=np.float32), c)
        sums[:] = tiny
        squares[:] = np.abs(tiny)
        mean[:] = tiny
        variance[:] = np.abs(tiny)
    elif kind == "nonfinite":
        pattern = np.resize(np.array([0, -0., np.inf, -np.inf, np.nan, 65504, -65504,
                                      2 ** -24, -2 ** -24], dtype=np.float32), c)
        sums[:] = pattern
        squares[:] = np.roll(pattern, 2)
        mean[:] = np.roll(pattern, 4)
        variance[:] = np.roll(pattern, 6)
    elif kind == "cast_thresholds":
        x = np.array([65519, 65520, 65521, 65504, 70000, 2 ** -25, 2 ** -24,
                      1 + 2 ** -11, 1 - 2 ** -12, -65520, -2 ** -25], dtype=np.float32)
        sums[:] = np.resize(x, c)
        squares.fill(65504)
        mean[:] = np.resize(x, c)
        variance.fill(1)
    ft = np.float16 if case["dtype"] == "f16" else np.float32
    ct = np.int64 if case["count_type"] == "i64" else np.int32
    with np.errstate(all="ignore"):
        return dict(total_sum=sums.astype(ft).reshape(case["sum_shape"]),
                    total_square_sum=squares.astype(ft).reshape(case["sum_shape"]),
                    sample_count=np.array(case["counts"], dtype=ct).reshape(case["count_shape"]),
                    mean=mean.astype(ft).reshape(case["running_shape"]),
                    variance=variance.astype(ft).reshape(case["running_shape"]))


def count_models(data, world):
    """Transcription of provided legacy TIK compute_count, not device execution.

    Eight int32 halving steps leave 16 lanes per 4096 block, then float32
    conversion and vcadd. Chosen overflow witnesses have exactly representable
    partial sums, so the unknown vcadd reduction association is immaterial.
    """
    counts = data["sample_count"].reshape(-1)
    exact = sum(map(int, counts))
    prefix = sum(map(int, counts[:world]))
    with np.errstate(all="ignore"):
        total = np.float32(0)
        for start in range(0, world, 4096):
            block = np.zeros(4096, dtype=np.int32)
            chunk = counts[start:min(start + 4096, world)]
            # This candidate applies only to int32 counts.
            block[:len(chunk)] = chunk.astype(np.int32)
            size = 4096
            for _ in range(8):
                size //= 2
                block[:size] = block[:size] + block[size:2 * size]
            total = np.float32(total + np.sum(block[:16].astype(np.float32), dtype=np.float32))
    return dict(all_int64=float(np.float32(exact)), prefix_world_int64=float(np.float32(prefix)),
                first=float(np.float32(counts[0])), legacy_int32_tree=float(total))


def model(case, data, count_mode="all_int64", world_mode="sum", quantize=True, legacy=False):
    """CPU arithmetic candidate; does not emulate vector sqrt/div/cast quirks."""
    q = old.reference._q16 if quantize else lambda x: np.asarray(x, dtype=np.float32)
    w, c = case["world"], case["c"]
    sums = q(data["total_sum"]).reshape(w, c)
    squares = q(data["total_square_sum"]).reshape(w, c)
    acc, sq = np.zeros(c, np.float32), np.zeros(c, np.float32)
    with np.errstate(all="ignore"):
        for i in range(w if world_mode == "sum" else 1):
            acc = np.float32(acc + sums[i])
            sq = np.float32(sq + squares[i])
        n = np.float32(count_models(data, w)[count_mode])
        m = np.float32(case["momentum"])
        a = np.float32(np.float32(1) - m)
        if legacy:
            inv_n = np.float32(np.float32(1) / n)
            bm, qs = np.float32(acc * inv_n), np.float32(sq * inv_n)
        else:
            bm, qs = np.float32(acc / n), np.float32(sq / n)
        var = np.float32(qs - np.float32(bm * bm))
        inv = np.float32(np.float32(1) / np.sqrt(np.float32(var + np.float32(case["eps"]))))
        factor = np.float32(np.inf) if n == 1 else np.float32(n / np.float32(n - np.float32(1)))
        nm = np.float32(np.float32(a * q(data["mean"]).reshape(-1)) + np.float32(m * bm))
        contribution = (np.float32(np.float32(var * factor) * m) if legacy
                        else np.float32(var * np.float32(factor * m)))
        nv = np.float32(np.float32(a * q(data["variance"]).reshape(-1)) + contribution)
        finish = old.reference._q16 if quantize else lambda x: np.float32(x)
        return [finish(x).reshape(-1) for x in (bm, inv, nm, nv)]
