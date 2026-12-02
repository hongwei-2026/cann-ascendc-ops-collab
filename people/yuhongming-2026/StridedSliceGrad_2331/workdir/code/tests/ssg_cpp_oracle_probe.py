#!/usr/bin/env python3
"""Compare production C++ normalization/mapping with raw NumPy indexing.

This is a CPU source-level experiment. It does not execute Ascend instructions,
ACLNN, BF16 conversion, or measure NPU latency. Production sources are read only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "samples"))
import reference
import ssg_probe_matrix

MASKS = ("begin_mask", "end_mask", "ellipsis_mask", "new_axis_mask", "shrink_axis_mask")


def raw_index(case):
    """Use Python slice normalization, never the project's normalize helpers."""
    result = []
    for i, (begin, end, stride) in enumerate(zip(case["begin"], case["end"], case["strides"])):
        bit = 1 << i
        if case["new_axis_mask"] & bit:
            result.append(None)
        elif case["ellipsis_mask"] & bit:
            result.append(Ellipsis)
        elif case["shrink_axis_mask"] & bit:
            # Generated shrinks have an in-range begin, unit stride, no begin/end mask.
            result.append(begin)
        else:
            result.append(slice(None if case["begin_mask"] & bit else begin,
                                None if case["end_mask"] & bit else end, stride))
    return tuple(result)


def make_case(name, shape, begin, end, strides, **masks):
    return dict(name=name, shape=shape, begin=begin, end=end, strides=strides,
                **{key: masks.get(key, 0) for key in MASKS})


def boundary_cases():
    rows = []
    for n in (0, 1, 2, 7, 15, 16, 17, 31, 32, 33):
        for b in sorted({-n - 3, -n - 1, -n, -1, 0, n, n + 2}):
            for e in (-n - 3, -1, 0, n + 3):
                for s in (-3, -1, 1, 2):
                    for bm, em in ((0, 0), (0, 1), (1, 0), (1, 1)):
                        rows.append(make_case(f"boundary_{len(rows)}", [n], [b], [e], [s],
                                              begin_mask=bm, end_mask=em))
    return rows


def random_cases(seed, count):
    rng = random.Random(seed)
    rows = []
    while len(rows) < count:
        rank = rng.randrange(1, 9)
        shape = [rng.choice((0, 1, 2, 3, 4)) for _ in range(rank)]
        b, e, s = [], [], []
        masks = {key: 0 for key in MASKS}
        axis = 0
        used_ellipsis = False
        while axis < rank and len(b) < 8:
            bit = 1 << len(b)
            action = rng.random()
            if action < 0.08 and len(b) + (rank - axis) + 1 <= 8:
                masks["new_axis_mask"] |= bit
                b.append(0); e.append(0); s.append(1)
            elif action < 0.18 and not used_ellipsis:
                masks["ellipsis_mask"] |= bit
                used_ellipsis = True
                min_cover = int(len(b) + (rank - axis) + 1 > 8)
                axis += rng.randrange(min_cover, rank - axis + 1)
                b.append(0); e.append(0); s.append(1)
            else:
                n = shape[axis]
                if n > 0 and action < 0.35:
                    masks["shrink_axis_mask"] |= bit
                    b.append(rng.randrange(-n, n)); e.append(0); s.append(1)
                else:
                    b.append(rng.randrange(-n - 3, n + 4))
                    e.append(rng.randrange(-n - 3, n + 4))
                    s.append(rng.choice((-3, -2, -1, 1, 2, 3)))
                    if rng.random() < 0.25:
                        masks["begin_mask"] |= bit
                    if rng.random() < 0.25:
                        masks["end_mask"] |= bit
                axis += 1
        rows.append(make_case(f"random_{len(rows)}", shape, b, e, s, **masks))
    return rows


def function_body(source, signature):
    start = source.index(signature)
    brace = source.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[brace:end]


def build_harness(output, compiler):
    kernel = (CODE / "op_kernel/strided_slice_grad.h").read_text(encoding="utf-8")
    tiling = (CODE / "op_host/strided_slice_grad_tiling.cpp").read_text(encoding="utf-8")
    map_body = function_body(kernel, "StridedSliceGrad<T>::MapDyToY(int64_t dyIndex) const")
    packing = tiling[tiling.index("    tiling->rank = norm.rank;"):
                    tiling.index("    const auto* dyDesc = context->GetInputDesc(kInDy);")]
    source = r'''
#include <cstdint>
#include <iostream>
#include <vector>
#include "strided_slice_grad_parse.h"
#include "strided_slice_grad_tiling_data.h"
constexpr int64_t kUbElems = 2048;
struct MapState {
    int64_t rank_ = 0;
    int64_t outStride_[8]{}, begin_[8]{}, stride_[8]{}, selStride_[8]{}, isShrink_[8]{};
    int64_t MapDyToY(int64_t dyIndex) const;
};
int64_t MapState::MapDyToY(int64_t dyIndex) const
''' + map_body + r'''
int main() {
    int64_t id, rank, specs, bm, em, ell, na, sh;
    while (std::cin >> id >> rank >> specs >> bm >> em >> ell >> na >> sh) {
        int64_t shape[8]{}, begin[8]{}, end[8]{}, strides[8]{};
        for (int64_t i=0;i<rank;++i) std::cin >> shape[i];
        for (int64_t i=0;i<specs;++i) std::cin >> begin[i];
        for (int64_t i=0;i<specs;++i) std::cin >> end[i];
        for (int64_t i=0;i<specs;++i) std::cin >> strides[i];
        if (!std::cin) return 3;
        ops::SsgNorm norm;
        if (!ops::NormalizeStridedSlice(shape,rank,begin,end,strides,specs,bm,em,ell,na,sh,norm)) {
            std::cout << "CASE " << id << " 0\n";
            continue;
        }
        StridedSliceGradTilingData data;
        auto* tiling = &data;
''' + packing + r'''
        MapState state;
        state.rank_ = data.rank;
        for (int i=0;i<8;++i) {
            state.outStride_[i]=data.outStride[i]; state.begin_[i]=data.begin[i];
            state.stride_[i]=data.stride[i]; state.selStride_[i]=data.selStride[i];
            state.isShrink_[i]=data.isShrink[i];
        }
        std::vector<int64_t> samples;
        if (norm.totalDy <= 4096) {
            for (int64_t i=0;i<norm.totalDy;++i) samples.push_back(i);
        } else {
            for (int64_t i=0;i<65;++i) samples.push_back(i*(norm.totalDy-1)/64);
        }
        std::cout << "CASE " << id << " 1 " << data.rank << ' ' << data.totalY << ' '
                  << data.totalDy << ' ' << samples.size();
        for (auto i:samples) std::cout << ' ' << i << ' ' << state.MapDyToY(i);
        std::cout << '\n';
    }
}
'''
    harness = output / "harness.cpp"
    harness.write_text(source, encoding="utf-8")
    exe = output / ("harness.exe" if sys.platform == "win32" else "harness")
    command = [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", str(harness),
               "-I" + str(CODE / "op_host"), "-I" + str(CODE / "op_kernel"), "-o", str(exe)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (output / "compile.log").write_text(json.dumps(command, ensure_ascii=False) + "\n" + result.stdout
                                       + result.stderr + f"\nreturncode={result.returncode}\n", encoding="utf-8")
    result.check_returncode()
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2331)
    parser.add_argument("--random", type=int, default=10000)
    parser.add_argument("--compiler", default=shutil.which("g++"))
    args = parser.parse_args()
    if not args.compiler:
        parser.error("C++ compiler required")
    args.output.mkdir(parents=True, exist_ok=True)
    sources = [CODE / p for p in ("op_host/strided_slice_grad_parse.h",
                "op_host/strided_slice_grad_tiling.cpp", "op_kernel/strided_slice_grad.h",
                "op_kernel/strided_slice_grad_tiling_data.h", "samples/reference.py", "tests/ssg_probe_matrix.py")]
    provenance = {str(p.relative_to(CODE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (args.output / "source.json").write_text(json.dumps(dict(seed=args.seed, sources=provenance,
        scope="CPU compiled production normalization/map; independent NumPy indexing; no NPU timing"),
        ensure_ascii=False, indent=2), encoding="utf-8")
    exe = build_harness(args.output, args.compiler)
    groups = [("legacy", ssg_probe_matrix.cases()), ("boundary", boundary_cases()),
              ("random", random_cases(args.seed, args.random))]
    rows, request, oracle_errors = [], [], []
    for group, cases in groups:
        for case in cases:
            if not (len(case["begin"]) == len(case["end"]) == len(case["strides"])):
                oracle_errors.append(dict(case=case, group=group, error="unequal spec lengths"))
                continue
            try:
                ids = np.arange(math.prod(case["shape"]), dtype=np.int64).reshape(case["shape"])[raw_index(case)]
            except Exception as error:
                oracle_errors.append(dict(case=case, group=group, error=repr(error)))
                continue
            row = dict(case=case, group=group, oracle_shape=list(np.asarray(ids).shape), oracle_count=int(np.size(ids)))
            rows.append(row)
            fields = [len(rows)-1, len(case["shape"]), len(case["begin"])]
            fields += [case[k] for k in MASKS]
            fields += case["shape"] + case["begin"] + case["end"] + case["strides"]
            request.append(" ".join(map(str, fields)))
    result = subprocess.run([str(exe)], input="\n".join(request)+"\n", capture_output=True, text=True)
    (args.output / "cpp_stdout.log").write_text(result.stdout, encoding="utf-8")
    (args.output / "cpp_stderr.log").write_text(result.stderr + f"\nreturncode={result.returncode}\n", encoding="utf-8")
    result.check_returncode()
    lines = result.stdout.splitlines()
    if len(lines) != len(rows):
        raise RuntimeError(f"C++ response count {len(lines)} != {len(rows)}")
    for row, line in zip(rows, lines):
        case = row["case"]
        parts = line.split()
        if parts[2] != "1":
            row["cpp"] = "REJECTED"
        else:
            rank, total_y, total_dy, count = map(int, parts[3:7])
            row["cpp_metadata"] = dict(rank=rank, totalY=total_y, totalDy=total_dy, samples=count)
            pairs = np.array(list(map(int, parts[7:])), dtype=np.int64).reshape(-1, 2)
            selected = np.asarray(np.arange(math.prod(case["shape"]), dtype=np.int64)
                .reshape(case["shape"])[raw_index(case)]).reshape(-1)
            mismatch = None
            if count and total_dy == selected.size:
                bad = np.flatnonzero(pairs[:, 1] != selected[pairs[:, 0]])
                if bad.size:
                    i = int(bad[0]); mismatch = dict(dyIndex=int(pairs[i, 0]), actual=int(pairs[i, 1]),
                                                   expected=int(selected[pairs[i, 0]]))
            valid = rank == len(case["shape"]) and total_y == math.prod(case["shape"]) and total_dy == selected.size
            row["cpp"] = "PASS" if valid and mismatch is None else "FAIL"
            if mismatch is not None:
                row["first_mismatch"] = mismatch
        dy = np.arange(1, row["oracle_count"]+1, dtype=np.float32).reshape(row["oracle_shape"])
        expected = np.zeros(case["shape"], dtype=np.float32)
        expected[raw_index(case)] = dy
        try:
            actual = reference.impl(np.array(case["shape"], dtype=np.int64), np.array(case["begin"], dtype=np.int64),
                np.array(case["end"], dtype=np.int64), np.array(case["strides"], dtype=np.int64), dy,
                **{k:case[k] for k in MASKS})
            row["reference"] = "PASS" if np.array_equal(actual, expected) else "FAIL"
            if row["reference"] == "FAIL":
                row["reference_mismatches"] = int(np.count_nonzero(np.asarray(actual) != expected))
        except Exception as error:
            row["reference"] = "ERROR"
            row["reference_error"] = repr(error)
    summary = dict(cases=len(rows), seed=args.seed, oracle_errors=len(oracle_errors), groups={})
    for group, _ in groups:
        part = [r for r in rows if r["group"] == group]
        summary["groups"][group] = {kind:{value:sum(r[kind] == value for r in part)
            for value in ("PASS", "FAIL", "ERROR", "REJECTED")} for kind in ("cpp", "reference")}
    (args.output / "results.json").write_text(json.dumps(dict(summary=summary, rows=rows,
        oracle_errors=oracle_errors), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    failures = [r for r in rows if r["cpp"] != "PASS" or r["reference"] != "PASS"]
    for row in failures[:12]:
        print("COUNTEREXAMPLE", json.dumps(row, ensure_ascii=False))
    print(f"SUMMARY cases={len(rows)} cpp_fail={sum(r['cpp'] != 'PASS' for r in rows)} "
          f"reference_fail={sum(r['reference'] != 'PASS' for r in rows)} oracle_errors={len(oracle_errors)}")
    return int(bool(failures or oracle_errors))


if __name__ == "__main__":
    raise SystemExit(main())
