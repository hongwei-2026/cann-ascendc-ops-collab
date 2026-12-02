#!/usr/bin/env python3
"""G002c: real Tensor ACLNN probe; --prepare-only never reports device PASS."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np

CODE = Path(__file__).resolve().parents[1]
MASKS = ("begin_mask", "end_mask", "ellipsis_mask", "new_axis_mask", "shrink_axis_mask")
DTYPES = ("f32", "f16", "bf16")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def encode(values, dtype):
    values = np.asarray(values, dtype=np.float32)
    if dtype == "f32":
        return values.astype("<f4").tobytes()
    if dtype == "f16":
        with np.errstate(over="ignore", invalid="ignore"):
            return values.astype("<f2").tobytes()
    if dtype != "bf16":
        raise ValueError(dtype)
    bits = values.astype("<f4").view("<u4")
    with np.errstate(over="ignore"):
        rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")
    rounded = np.where(np.isnan(values), ((bits >> 16) | 0x40).astype("<u2"), rounded).astype("<u2")
    return rounded.tobytes()


def decode(raw, dtype):
    if dtype == "bf16":
        return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    if dtype not in ("f16", "f32"):
        raise ValueError(dtype)
    return np.frombuffer(raw, dtype="<f2" if dtype == "f16" else "<f4").astype(np.float32)


def raw_index(case):
    result = []
    if not (len(case["begin"]) == len(case["end"]) == len(case["strides"])):
        raise ValueError("unequal spec lengths")
    for i, (b, e, s) in enumerate(zip(case["begin"], case["end"], case["strides"])):
        bit = 1 << i
        if case["new_axis_mask"] & bit:
            result.append(None)
        elif case["ellipsis_mask"] & bit:
            result.append(Ellipsis)
        elif case["shrink_axis_mask"] & bit:
            result.append(b)
        else:
            result.append(slice(None if case["begin_mask"] & bit else b,
                                None if case["end_mask"] & bit else e, s))
    return tuple(result)


def base(name, shape, begin, end, strides, **kwargs):
    result = dict(name=name, shape=list(shape), begin=list(begin), end=list(end), strides=list(strides),
                  **{key: 0 for key in MASKS})
    result.update(kwargs)
    return result


def cross(case):
    for dtype in DTYPES:
        for index_dtype in ("i32", "i64"):
            yield dict(case, name=f"{case['name']}_{dtype}_{index_dtype}", dtype=dtype, index_dtype=index_dtype)


def slice_dy_shape(case):
    return list(np.asarray(np.zeros(case["shape"], dtype=np.float32)[raw_index(case)]).shape)


def dense_cases(count, seed):
    """Positive dimensions and guaranteed nonempty slices stress actual mapping."""
    rng = random.Random(seed)
    for i in range(count):
        shape = [rng.randrange(1, 5) for _ in range(rng.randrange(1, 9))]
        b, e, strides = [], [], []
        masks = {key: 0 for key in MASKS}
        axis, ellipsis = 0, False
        while axis < len(shape):
            bit = 1 << len(b)
            action = rng.random()
            if action < 0.12 and len(b) + len(shape) - axis + 1 <= 8:
                masks["new_axis_mask"] |= bit
                b.append(0); e.append(0); strides.append(1)
                continue
            if action < 0.25 and not ellipsis:
                masks["ellipsis_mask"] |= bit
                ellipsis = True
                axis += rng.randrange(1, len(shape) - axis + 1)
                b.append(0); e.append(0); strides.append(1)
                continue
            n = shape[axis]
            start = rng.randrange(n)
            if action < 0.45:
                masks["shrink_axis_mask"] |= bit
                b.append(start - n if rng.random() < 0.5 else start)
                e.append(0); strides.append(1)
            elif rng.random() < 0.5:
                b.append(start); e.append(rng.randrange(start + 1, n + 1)); strides.append(rng.choice((1, 2, 3)))
            else:
                b.append(start - n if rng.random() < 0.5 else start)
                e.append(0); strides.append(rng.choice((-1, -2, -3)))
                masks["end_mask"] |= bit
            axis += 1
        yield base(f"F_dense_{i:03d}", shape, b, e, strides, **masks,
                   dtype=DTYPES[i % 3], index_dtype=("i32", "i64")[(i // 3) % 2])


def cases(suite, seed=2331):
    rows = list(cross(base("P_public", [2, 4, 5, 6], [0, 1, 0, 0], [2, 4, 5, 6], [1] * 4)))
    directed = [
        base("R_negative_empty", [1], [-2], [-4], [-3]),
        base("R_newaxis_singleton", [4, 1, 2, 2], [0, 0, -1], [0, 0, 0], [1, 1, 1],
             ellipsis_mask=1, new_axis_mask=2, shrink_axis_mask=4),
        base("S_rank0", [], [], [], []),
        base("S_all_shrink", [2, 3], [1, 2], [0, 0], [1, 1], shrink_axis_mask=3),
        base("S_negative_shrink", [17], [-1], [0], [1], shrink_axis_mask=1),
        base("E_zero_middle", [2, 0, 3], [0, 0, 0], [2, 0, 3], [1, 1, 1]),
        base("E_positive_empty", [17], [17], [0], [1]),
        base("N_padded_dy_full", [2, 3, 5], [0, 0, 0], [2, 3, 5], [1, 1, 1], padded_dy=True),
        base("N_padded_dy_reverse", [2, 3, 5], [0, 0, 0], [0, 0, 0], [-1, 1, -2],
             begin_mask=7, end_mask=7, padded_dy=True),
        base("V_special_values", [17], [0], [17], [1], special_values=True),
    ]
    for case in directed:
        rows.extend(cross(case))
    # Values wider than INT32 are different from merely storing small indices as INT64.
    wide = 1 << 40
    wide_cases = [base("I64_positive_clamp", [17], [-wide], [wide], [1]),
                  base("I64_negative_clamp", [17], [wide], [-wide], [-1]),
                  base("I64_large_stride", [17], [0], [17], [wide]),
                  base("I64_large_negative_stride", [17], [16], [0], [-wide])]
    for case in wide_cases:
        for dtype in DTYPES:
            rows.append(dict(case, name=f"{case['name']}_{dtype}_i64", dtype=dtype, index_dtype="i64"))
    lengths = (0, 1, 15, 16, 17, 2047, 2048, 2049) if suite == "smoke" else (
        0, 1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049)
    for n in lengths:
        rows.extend(cross(base(f"T_clear_boundary_{n}", [n], [0], [n], [1])))
    if suite == "full":
        # Import the original case list, but do not use its reference implementation for expected values.
        import ssg_probe_matrix
        for case in ssg_probe_matrix.cases():
            for index_dtype in ("i32", "i64"):
                rows.append(dict(case, name=f"L_{case['name']}_{index_dtype}", index_dtype=index_dtype))
    rows.extend(dense_cases(12 if suite == "smoke" else 96, seed))
    return rows


def contiguous_strides(shape):
    result = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        result[i] = result[i + 1] * shape[i + 1]
    return result


def load_tf_oracle(mode):
    if mode == "numpy":
        return None, "numpy_raw_index", None
    try:
        import tensorflow as tf
    except Exception as error:
        if mode == "tensorflow":
            raise RuntimeError("TensorFlow explicitly required but could not be imported") from error
        return None, "numpy_raw_index", repr(error)

    def oracle(case, dy):
        with tf.Graph().as_default(), tf.device("/CPU:0"):
            idx = tf.int64 if case["index_dtype"] == "i64" else tf.int32
            dtype = {"f32": tf.float32, "f16": tf.float16, "bf16": tf.bfloat16}[case["dtype"]]
            y = tf.raw_ops.StridedSliceGrad(shape=tf.constant(case["shape"], dtype=idx),
                begin=tf.constant(case["begin"], dtype=idx), end=tf.constant(case["end"], dtype=idx),
                strides=tf.constant(case["strides"], dtype=idx), dy=tf.constant(dy, dtype=dtype),
                **{key: case[key] for key in MASKS})
            with tf.compat.v1.Session(config=tf.compat.v1.ConfigProto(device_count={"GPU": 0})) as session:
                return np.asarray(session.run(y), dtype=np.float32)
    return oracle, "tensorflow_and_numpy_raw_index", tf.__version__


def equal_values(a, b):
    return (a == b) | (np.isnan(a) & np.isnan(b))


def prepare_case(case, directory, seed, ordinal, tf_oracle=None):
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("input", "output", "golden"):
        (directory / name).mkdir()
    index = raw_index(case)
    blank = np.zeros(case["shape"], dtype=np.float32)
    dy_shape = list(np.asarray(blank[index]).shape)
    if "dy_shape" in case and case["dy_shape"] != dy_shape:
        raise ValueError("declared dy_shape disagrees with raw slice")
    rng = np.random.default_rng(np.random.SeedSequence([seed, ordinal]))
    values = rng.uniform(-2, 2, math.prod(dy_shape)).astype(np.float32)
    if case.get("special_values"):
        values = np.resize(np.array([0.0, -0.0, 1, -1, np.inf, -np.inf, np.nan, 1.00390625,
                                     1.01171875, -1.00390625, 0.00006103515625], dtype=np.float32), values.size)
    logical = decode(encode(values, case["dtype"]), case["dtype"]).reshape(dy_shape)
    blank[index] = logical
    if tf_oracle is not None:
        tf_result = tf_oracle(case, logical)
        if tf_result.shape != blank.shape or not np.all(equal_values(tf_result, blank)):
            raise ValueError("ORACLE_DIVERGENCE TensorFlow versus raw NumPy indexing")
    storage_shape = list(dy_shape)
    if case.get("padded_dy"):
        if not storage_shape or storage_shape[-1] == 0:
            raise ValueError("padded dy requires a nonempty last axis")
        storage_shape[-1] *= 2
        storage = np.full(storage_shape, 77.25, dtype=np.float32)
        storage[..., ::2] = logical
        dy_strides = contiguous_strides(storage_shape)
        dy_strides[-1] *= 2
    else:
        storage = logical
        dy_strides = contiguous_strides(dy_shape)
    for key, values in (("shape", case["shape"]), ("begin", case["begin"]),
                        ("end", case["end"]), ("strides", case["strides"])):
        (directory / "input" / f"{key}.bin").write_bytes(np.asarray(values,
            dtype="<i8" if case["index_dtype"] == "i64" else "<i4").tobytes())
    (directory / "input/dy.bin").write_bytes(encode(storage, case["dtype"]))
    golden = encode(blank, case["dtype"])
    (directory / "golden/y.bin").write_bytes(golden)
    def vector(values):
        return " ".join(map(str, [len(values)] + values))
    protocol = ["SSG_NPU_V1", f"{case['dtype']} {case['index_dtype']}",
        " ".join(str(case[key]) for key in MASKS), vector(case["shape"]), vector(dy_shape),
        vector(storage_shape), vector(dy_strides), str(len(case["begin"]))]
    (directory / "case.txt").write_bytes(("\n".join(protocol) + "\n").encode("ascii"))
    metadata = dict(case, dy_shape=dy_shape, dy_storage_shape=storage_shape, dy_strides=dy_strides,
        output_bytes=len(golden), expected_sha256=hashlib.sha256(golden).hexdigest(),
        inputs_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (directory / "input").iterdir()})
    write_json(directory / "case.json", metadata)
    return metadata


def verify_output(directory, case):
    path = directory / "output/y.bin"
    if not path.is_file():
        return dict(status="MISSING_OUTPUT")
    actual = path.read_bytes()
    expected = (directory / "golden/y.bin").read_bytes()
    if len(actual) != len(expected):
        return dict(status="WRONG_SIZE", actual_bytes=len(actual), expected_bytes=len(expected))
    a, b = decode(actual, case["dtype"]), decode(expected, case["dtype"])
    bad = np.flatnonzero(~equal_values(a, b))
    result = dict(status="PASS" if bad.size == 0 else "WRONG_ANSWER", mismatches=int(bad.size), elements=int(a.size),
                  bitwise_bytes_differ=actual != expected)
    if bad.size:
        i = int(bad[0])
        result["first_mismatch"] = dict(index=i, actual=repr(float(a[i])), expected=repr(float(b[i])))
    return result


def run_case(runner, directory, case, device, timeout, expected_library):
    start = time.monotonic()
    try:
        completed = subprocess.run([str(runner), str(directory), str(device)], capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=timeout)
        stdout, stderr, rc = completed.stdout, completed.stderr, completed.returncode
    except subprocess.TimeoutExpired as error:
        def string(value):
            return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")
        stdout, stderr, rc = string(error.stdout), string(error.stderr), None
    (directory / "runner_stdout.log").write_text(stdout, encoding="utf-8")
    (directory / "runner_stderr.log").write_text(stderr, encoding="utf-8")
    common = dict(returncode=rc, process_wall_s=time.monotonic()-start)
    if rc is None:
        return dict(common, status="TIMEOUT")
    if rc != 0:
        return dict(common, status="GUARD_FAIL" if rc == 4 else "RUNTIME_ERROR")
    markers = [line[len("SSG_RUNNER_RESULT "):] for line in stdout.splitlines() if line.startswith("SSG_RUNNER_RESULT ")]
    try:
        info = json.loads(markers[-1])
        if info["status"] != "completed" or info["guard"] != "PASS":
            raise ValueError("missing successful guard inspection")
    except (ValueError, KeyError, IndexError):
        return dict(common, status="RUNNER_PROTOCOL_ERROR")
    library = Path(info.get("symbol_library", "unavailable")).resolve()
    if expected_library is not None and expected_library.resolve() not in library.parents:
        return dict(common, status="WRONG_LIBRARY", runner=info)
    return dict(common, runner=info, **verify_output(directory, case))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--suite", choices=("smoke", "full"), default="full")
    parser.add_argument("--oracle", choices=("auto", "numpy", "tensorflow"), default="auto")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--seed", type=int, default=2331)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-failures", type=int, default=10)
    parser.add_argument("--expected-library-root", type=Path,
        default=CODE / "build/packages/vendors/strided_slice_grad_custom/op_api/lib")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and (args.runner is None or not args.runner.is_file()):
        parser.error("a compiled real NPU --runner is required")
    if args.timeout <= 0 or args.max_failures <= 0:
        parser.error("timeout and max-failures must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = cases(args.suite, args.seed)
    if args.prefix:
        selected = [c for c in rows if c["name"].startswith(args.prefix)]
        if not selected:
            parser.error("prefix matched no cases")
        rows = [c for c in rows if c["name"].startswith("P_") or c in selected]
    tf_oracle, oracle_name, oracle_detail = load_tf_oracle(args.oracle)
    write_json(output / "manifest.json", dict(suite=args.suite, seed=args.seed, cases=rows,
        oracle=oracle_name, oracle_detail=oracle_detail, numpy=np.__version__, device=args.device,
        mode="PREPARE_ONLY_NO_DEVICE" if args.prepare_only else "REAL_TENSOR_ACLNN"))
    results, failures, blocked = [], 0, False
    for ordinal, case in enumerate(rows):
        slug = re.sub(r"[^A-Za-z0-9_.-]", "_", case["name"])
        directory = output / "cases" / f"{ordinal:04d}_{slug}"
        if blocked:
            result = dict(status="BLOCKED", reason="ABI gate failed or failure limit reached")
        else:
            try:
                prepared = prepare_case(case, directory, args.seed, ordinal, tf_oracle)
                result = dict(status="PREPARED_NO_DEVICE") if args.prepare_only else run_case(
                    args.runner.resolve(), directory, prepared, args.device, args.timeout, args.expected_library_root)
            except Exception as error:
                result = dict(status="ORACLE_OR_DRIVER_ERROR", error=repr(error))
            if result["status"] not in ("PASS", "PREPARED_NO_DEVICE"):
                failures += 1
        row = dict(name=case["name"], directory=str(directory), **result)
        results.append(row)
        if directory.is_dir():
            write_json(directory / "result.json", row)
        print(f"{result['status']:24} {case['name']}", flush=True)
        if not args.prepare_only and ordinal == 5 and any(r["status"] != "PASS" for r in results[:6]):
            blocked = True
        if failures >= args.max_failures:
            blocked = True
        # Persist partial progress before a user interruption or later driver error.
        write_json(output / "results.json", results)
    counts = Counter(r["status"] for r in results)
    summary = dict(mode="PREPARE_ONLY_NO_DEVICE" if args.prepare_only else "REAL_TENSOR_ACLNN",
        total=len(rows), counts=dict(counts), oracle=oracle_name,
        precision_passed=not args.prepare_only and counts.get("PASS", 0) == len(rows))
    write_json(output / "summary.json", summary)
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("name", "status", "returncode", "directory"))
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in writer.fieldnames} for row in results)
    return int(failures > 0 or counts.get("BLOCKED", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
