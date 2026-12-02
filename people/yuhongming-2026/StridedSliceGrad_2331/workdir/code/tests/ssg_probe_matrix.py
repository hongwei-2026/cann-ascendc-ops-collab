#!/usr/bin/env python3
"""StridedSliceGrad 隐藏点探测矩阵（本地 CPU + 云端扩展）。目标 ≥150。

分组（G03）：
  A_ 公开同类 / dtype / 对齐临界（15/16/17、31/32/33…）
  B_ 负索引 / begin_mask / end_mask
  C_ 负 stride / 大尾轴 / 尾块
  D_ shrink / new_axis / ellipsis
  E_ 空切片 / 大张量 / rank 1–8
  F_ 混合压力（mask×stride×dtype）

用法：
  python3 tests/ssg_probe_matrix.py --self-test
  python3 tests/ssg_probe_matrix.py --list
  python3 tests/ssg_probe_matrix.py --prefix A_
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "samples"))
import reference  # noqa: E402


def _np_dtype(name: str):
    if name == "f32":
        return np.float32
    if name == "f16":
        return np.float16
    if name == "bf16":
        # CPU 无原生 bf16 时用 f32 跑语义（scatter 与位宽无关）；NPU 另测
        return getattr(np, "bfloat16", np.float32)
    raise KeyError(name)


DTYPE_NAMES = ("f32", "f16", "bf16")


def _case(name, shape, begin, end, strides, dy_shape, dtype="f32", begin_mask=0, end_mask=0, ellipsis_mask=0,
          new_axis_mask=0, shrink_axis_mask=0, group="A"):
    return {
        "name": name,
        "group": group,
        "shape": list(shape),
        "begin": list(begin),
        "end": list(end),
        "strides": list(strides),
        "dy_shape": list(dy_shape),
        "dtype": dtype,
        "begin_mask": int(begin_mask),
        "end_mask": int(end_mask),
        "ellipsis_mask": int(ellipsis_mask),
        "new_axis_mask": int(new_axis_mask),
        "shrink_axis_mask": int(shrink_axis_mask),
    }


def cases():
    out = []
    # ---- A: public-like + dtype/rank/align ----
    out.append(_case("A_public_like", [2, 4, 5, 6], [0, 1, 0, 0], [2, 4, 5, 6], [1, 1, 1, 1], [2, 3, 5, 6], "f32"))
    for dtype in DTYPE_NAMES:
        for shape in ([8], [3, 5], [2, 3, 4], [2, 2, 3, 4], [1, 1, 1, 1, 8], [2, 3, 4, 5, 2], [2, 2, 2, 2, 2, 2]):
            begin = [0] * len(shape)
            end = list(shape)
            strides = [1] * len(shape)
            out.append(_case(f"A_full_{dtype}_r{len(shape)}_{'-'.join(map(str, shape))}", shape, begin, end, strides,
                             shape, dtype, group="A"))
        for shape, begin, end, dy in (
            ([16, 32], [0, 8], [16, 24], [16, 16]),
            ([7, 9, 11], [1, 2, 3], [6, 8, 10], [5, 6, 7]),
            ([4, 4, 4, 4], [1, 1, 1, 1], [3, 3, 3, 3], [2, 2, 2, 2]),
            ([1, 128], [0, 0], [1, 128], [1, 128]),
            ([128, 1], [0, 0], [64, 1], [64, 1]),
            ([3, 5, 7, 9], [0, 1, 2, 3], [3, 4, 6, 8], [3, 3, 4, 5]),
        ):
            out.append(_case(f"A_slice_{dtype}_{len(shape)}d_{begin}", shape, begin, end, [1] * len(shape), dy, dtype,
                             group="A"))
        for n in (15, 16, 17, 31, 32, 33, 63, 64, 65):
            out.append(_case(f"A_align1d_{dtype}_{n}", [n], [0], [n], [1], [n], dtype, group="A"))
            if n > 4:
                out.append(_case(f"A_align_tail_{dtype}_{n}", [n], [1], [n - 1], [1], [n - 2], dtype, group="A"))

    # ---- B: negative index + masks ----
    out.append(_case("B_neg_begin", [8, 8], [-4, -8], [8, 4], [1, 1], [4, 4], group="B"))
    out.append(_case("B_neg_end", [8, 8], [0, 0], [-1, -2], [1, 1], [7, 6], group="B"))
    out.append(_case("B_begin_mask", [6, 6], [99, 2], [6, 5], [1, 1], [6, 3], begin_mask=1, group="B"))
    out.append(_case("B_end_mask", [6, 6], [1, 1], [0, 0], [1, 1], [5, 5], end_mask=3, group="B"))
    out.append(_case("B_both_mask", [10, 10, 10], [3, 3, 3], [7, 7, 7], [1, 1, 1], [10, 10, 10], begin_mask=7,
                     end_mask=7, group="B"))
    for dtype in DTYPE_NAMES:
        out.append(_case(f"B_neg_mid_{dtype}", [5, 6, 7], [0, -3, 1], [5, 6, -1], [1, 1, 1], [5, 3, 5], dtype,
                         group="B"))
        out.append(_case(f"B_neg_begin_end_{dtype}", [20], [-10], [-2], [1], [8], dtype, group="B"))
        out.append(_case(f"B_mask_hi_{dtype}", [8, 8, 8], [1, 1, 1], [2, 2, 2], [1, 1, 1], [8, 8, 8], dtype,
                         begin_mask=7, end_mask=7, group="B"))
    out.append(_case("B_neg_3d", [9, 9, 9], [-5, 0, -3], [9, -2, 9], [1, 1, 1], [5, 7, 3], group="B"))
    out.append(_case("B_begin_mask_mid", [5, 6, 7], [9, 0, 9], [5, 4, 7], [1, 1, 1], [5, 4, 7], begin_mask=5,
                     group="B"))
    out.append(_case("B_end_mask_last", [5, 6, 7], [1, 1, 1], [0, 0, 0], [1, 1, 1], [4, 5, 6], end_mask=7, group="B"))

    # ---- C: strides / neg stride / tail ----
    out.append(_case("C_stride2", [8, 8], [0, 0], [8, 8], [2, 2], [4, 4], group="C"))
    out.append(_case("C_stride3", [9, 9, 3], [0, 1, 0], [9, 8, 3], [3, 2, 1], [3, 4, 3], group="C"))
    out.append(_case("C_neg_stride", [8], [7], [-1], [-1], [8], end_mask=1, group="C"))
    out.append(_case("C_neg_stride2d", [6, 6], [5, 0], [-1, 6], [-1, 2], [6, 3], end_mask=1, group="C"))
    out.append(_case("C_mix_stride", [10, 12, 8], [0, 11, 0], [10, -1, 8], [2, -3, 1], [5, 4, 8], end_mask=2,
                     group="C"))
    for n in (15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257):
        out.append(_case(f"C_tail_stride2_{n}", [n], [0], [n], [2], [(n + 1) // 2], group="C"))
    for dtype in ("f32", "f16"):
        out.append(_case(f"C_neg_stride_{dtype}", [16], [15], [-1], [-1], [16], dtype, end_mask=1, group="C"))
        out.append(_case(f"C_stride2_2d_{dtype}", [32, 32], [0, 0], [32, 32], [2, 1], [16, 32], dtype, group="C"))
    out.append(_case("C_neg_stride_3d", [6, 6, 4], [5, 0, 0], [-1, 6, 4], [-1, 1, 1], [6, 6, 4], end_mask=1,
                     group="C"))
    out.append(_case("C_stride4", [20], [0], [20], [4], [5], group="C"))

    # ---- D: shrink / new_axis / ellipsis ----
    out.append(_case("D_shrink0", [4, 5, 6], [2, 0, 0], [3, 5, 6], [1, 1, 1], [5, 6], shrink_axis_mask=1, group="D"))
    out.append(_case("D_shrink1", [4, 5, 6], [0, 3, 0], [4, 4, 6], [1, 1, 1], [4, 6], shrink_axis_mask=2, group="D"))
    out.append(_case("D_shrink_last", [3, 4, 5], [0, 0, 2], [3, 4, 3], [1, 1, 1], [3, 4], shrink_axis_mask=4, group="D"))
    out.append(_case("D_ellipsis", [2, 3, 4, 5], [0], [2], [1], [2, 3, 4, 5], ellipsis_mask=1, group="D"))
    out.append(_case("D_ellipsis_mid", [2, 3, 4, 5], [0, 0, 0], [2, 4, 5], [1, 1, 1], [2, 3, 4, 5], ellipsis_mask=2,
                     group="D"))
    out.append(_case("D_newaxis", [4, 5], [0, 0, 0], [1, 4, 5], [1, 1, 1], [1, 4, 5], new_axis_mask=1, group="D"))
    out.append(_case("D_shrink_neg", [8, 8], [-1, 0], [8, 8], [1, 1], [8], shrink_axis_mask=1, group="D"))
    for dtype in DTYPE_NAMES:
        out.append(_case(f"D_shrink0_{dtype}", [5, 6, 7], [1, 0, 0], [2, 6, 7], [1, 1, 1], [6, 7], dtype,
                         shrink_axis_mask=1, group="D"))
        out.append(_case(f"D_ellipsis_{dtype}", [2, 3, 4], [0], [2], [1], [2, 3, 4], dtype, ellipsis_mask=1,
                         group="D"))
    out.append(_case("D_shrink_multi", [4, 5, 6, 7], [1, 2, 0, 0], [2, 3, 6, 7], [1, 1, 1, 1], [6, 7],
                     shrink_axis_mask=3, group="D"))
    out.append(_case("D_newaxis_mid", [3, 4], [0, 0, 0], [3, 1, 4], [1, 1, 1], [3, 1, 4], new_axis_mask=2, group="D"))
    out.append(_case("D_ellipsis_shrink", [2, 3, 4, 5], [0, 1], [2, 2], [1, 1], [2, 3, 4], ellipsis_mask=1,
                     shrink_axis_mask=2, group="D"))

    # ---- E: empty / large / rank extreme ----
    out.append(_case("E_empty_slice", [8, 8], [3, 3], [3, 5], [1, 1], [0, 2], group="E"))
    out.append(_case("E_empty_dim", [0, 4], [0, 0], [0, 4], [1, 1], [0, 4], group="E"))
    out.append(_case("E_large_2d", [256, 256], [16, 16], [240, 240], [1, 1], [224, 224], group="E"))
    out.append(_case("E_large_1d", [65536], [100], [40100], [1], [40000], group="E"))
    out.append(_case("E_rank8", [2] * 8, [0] * 8, [2] * 8, [1] * 8, [2] * 8, group="E"))
    for dtype in DTYPE_NAMES:
        out.append(_case(f"E_prime_{dtype}", [7, 11, 13], [1, 2, 3], [6, 9, 12], [1, 1, 1], [5, 7, 9], dtype, group="E"))
    for rank in range(1, 9):
        shape = [2] * rank
        out.append(_case(f"E_rank{rank}_full", shape, [0] * rank, list(shape), [1] * rank, shape, group="E"))
        if rank >= 2:
            begin = [0] * rank
            end = list(shape)
            end[-1] = 1
            dy = list(shape)
            dy[-1] = 1
            out.append(_case(f"E_rank{rank}_tail1", shape, begin, end, [1] * rank, dy, group="E"))
    out.append(_case("E_empty_neg_stride", [8], [3], [3], [-1], [0], group="E"))
    out.append(_case("E_large_3d_slice", [64, 64, 8], [0, 0, 0], [64, 32, 8], [1, 1, 1], [64, 32, 8], group="E"))
    out.append(_case("E_rank1_scalarish", [1], [0], [1], [1], [1], group="E"))

    # ---- F: mixed stress ----
    out.append(_case("F_mask_stride", [16, 16], [0, 0], [0, 0], [2, 3], [8, 6], begin_mask=3, end_mask=3, group="F"))
    out.append(_case("F_shrink_stride", [9, 9], [1, 0], [2, 9], [1, 2], [5], shrink_axis_mask=1, group="F"))
    out.append(_case("F_neg_mask", [12, 12, 4], [0, 0, 0], [0, 0, 0], [1, 1, 1], [12, 12, 4], begin_mask=7, end_mask=7,
                     group="F"))
    out.append(_case("F_partial_ellipsis", [2, 3, 4, 5, 6], [0, 1], [2, 4], [1, 1], [2, 3, 4, 5, 3], ellipsis_mask=1,
                     end_mask=0, group="F"))
    for rank in range(1, 6):
        shape = [3 + i for i in range(rank)]
        begin = [0] * rank
        end = list(shape)
        end[-1] = max(1, shape[-1] - 1)
        dy = list(shape)
        dy[-1] = end[-1] - begin[-1]
        out.append(_case(f"F_rank{rank}_trim", shape, begin, end, [1] * rank, dy, group="F"))
    for dtype in DTYPE_NAMES:
        out.append(_case(f"F_neg_stride_mask_{dtype}", [12], [11], [0], [-2], [6], dtype, end_mask=0, group="F"))
        out.append(_case(f"F_shrink_neg_{dtype}", [6, 8], [-2, 0], [6, 8], [1, 2], [4], dtype, shrink_axis_mask=1,
                         group="F"))
        out.append(_case(f"F_ellipsis_stride_{dtype}", [2, 8, 8], [0, 0], [2, 8], [1, 2], [2, 8, 4], dtype,
                         ellipsis_mask=1, group="F"))
    out.append(_case("F_all_masks_lite", [4, 5, 6], [0, 0], [4, 6], [1, 1], [4, 5, 6], begin_mask=0, end_mask=0,
                     ellipsis_mask=2, group="F"))
    out.append(_case("F_public_f16", [2, 4, 5, 6], [0, 1, 0, 0], [2, 4, 5, 6], [1, 1, 1, 1], [2, 3, 5, 6], "f16",
                     group="F"))
    out.append(_case("F_public_bf16", [2, 4, 5, 6], [0, 1, 0, 0], [2, 4, 5, 6], [1, 1, 1, 1], [2, 3, 5, 6], "bf16",
                     group="F"))

    # de-dup by name
    seen = set()
    uniq = []
    for c in out:
        if c["name"] in seen:
            continue
        seen.add(c["name"])
        uniq.append(c)
    return uniq


def run_cpu(case):
    dtype = _np_dtype(case["dtype"])
    rng = np.random.default_rng(abs(hash(case["name"])) % (2**32))
    dy = rng.uniform(-2, 2, case["dy_shape"]).astype(dtype)
    if any(s == 0 for s in case["dy_shape"]):
        dy = np.zeros(case["dy_shape"], dtype=dtype)
    shape = np.asarray(case["shape"], dtype=np.int32)
    begin = np.asarray(case["begin"], dtype=np.int32)
    end = np.asarray(case["end"], dtype=np.int32)
    strides = np.asarray(case["strides"], dtype=np.int32)
    try:
        y = reference.impl(
            shape, begin, end, strides, dy, begin_mask=case["begin_mask"], end_mask=case["end_mask"],
            ellipsis_mask=case["ellipsis_mask"], new_axis_mask=case["new_axis_mask"],
            shrink_axis_mask=case["shrink_axis_mask"])
        return "PASS", list(np.asarray(y).shape), int(np.asarray(y).size)
    except Exception as e:
        return f"ERROR:{type(e).__name__}:{e}", None, None


def self_test():
    all_cases = cases()
    assert len(all_cases) >= 150, f"need >=150 cases, got {len(all_cases)}"
    ok = fail = err = 0
    for c in all_cases:
        status, _, _ = run_cpu(c)
        if status == "PASS":
            ok += 1
        elif status.startswith("ERROR"):
            err += 1
            print(c["name"], status)
        else:
            fail += 1
    print(f"self-test cases={len(all_cases)} PASS={ok} FAIL={fail} ERROR={err}")
    return 0 if err == 0 and fail == 0 else 1


def emit(prefix, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    selected = [c for c in cases() if c["name"].startswith(prefix)]
    manifest = []
    for c in selected:
        status, shape, size = run_cpu(c)
        item = dict(c)
        item["cpu"] = status
        item["out_shape"] = shape
        item["out_size"] = size
        manifest.append(item)
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"emit {len(manifest)} -> {path}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--emit", type=Path, default=None)
    args = ap.parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    if args.list:
        for c in cases():
            if args.prefix and not c["name"].startswith(args.prefix):
                continue
            print(c["name"])
        print("TOTAL", len([c for c in cases() if not args.prefix or c["name"].startswith(args.prefix)]))
        return
    if args.emit is not None:
        raise SystemExit(emit(args.prefix or "", args.emit))
    rows = []
    for c in cases():
        if args.prefix and not c["name"].startswith(args.prefix):
            continue
        status, shape, size = run_cpu(c)
        rows.append((status, c["name"], shape))
        print(f"{status:8} {c['name']} out={shape}")
    n_pass = sum(1 for s, _, _ in rows if s == "PASS")
    print(f"SUMMARY PASS={n_pass}/{len(rows)}")


if __name__ == "__main__":
    main()
