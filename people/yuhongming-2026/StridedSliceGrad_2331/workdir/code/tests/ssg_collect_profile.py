#!/usr/bin/env python3
"""Collect explicit-unit kernel durations only after the real NPU matrix passes."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import statistics
import subprocess


def normalized(value):
    return "".join(value.lower().replace("\u03bc", "u").replace("\u00b5", "u").split())


def kernel_rows(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = {normalized(key): key for key in (reader.fieldnames or [])}
        time_key, scale = None, None
        for candidate, multiplier in (("taskduration(us)", 1), ("taskduration(ms)", 1000)):
            if candidate in fields:
                time_key, scale = fields[candidate], multiplier
                break
        if time_key is None:
            return rows
        names = [fields[key] for key in ("opname", "optype", "kernelname") if key in fields]
        for row_number, row in enumerate(reader, 2):
            identity = " ".join(row.get(key, "") or "" for key in names)
            if "stridedslicegrad" not in normalized(identity).replace("_", ""):
                continue
            try:
                duration = float(row[time_key]) * scale
            except (TypeError, ValueError):
                continue
            if not math.isfinite(duration) or duration < 0:
                continue
            rows.append(dict(op=identity, duration_us=duration, source_csv=str(path),
                             row_number=row_number, source_field=time_key))
    return rows


def run_profiler(command, timeout):
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", errors="replace",
                               start_new_session=(os.name == "posix"))
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        stdout, stderr = process.communicate()
        return None, stdout, stderr + "\nPROFILE_TIMEOUT\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    def finish(status, **extra):
        value = dict(status=status, timing_kind="msprof_kernel_task_duration_us",
                     scope="One cold process per case under profiling; no warmup, no baseline speedup claim.", **extra)
        (args.output / "summary.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
        print("PROFILE_SUMMARY " + json.dumps(value), flush=True)
        return 0 if status == "COLLECTED" else 2
    matrix = json.loads((args.matrix / "summary.json").read_text(encoding="utf-8"))
    if not matrix.get("precision_passed") or matrix.get("mode") != "REAL_TENSOR_ACLNN":
        return finish("BLOCKED_BY_PRECISION")
    executable = shutil.which("msprof")
    if not executable:
        return finish("MSPROF_UNAVAILABLE")
    requested = {"P_public_f32_i32", "T_clear_boundary_2049_bf16_i64", "N_padded_dy_reverse_f16_i32"}
    results = json.loads((args.matrix / "results.json").read_text(encoding="utf-8"))
    selected = [row for row in results if row["name"] in requested and row["status"] == "PASS"]
    if len(selected) != len(requested):
        return finish("PROFILE_CASES_MISSING")
    all_rows, profiles = [], []
    for case in selected:
        directory = args.output / case["name"]
        directory.mkdir()
        command = [executable, "--application=" + shlex.join(
            [str(args.runner.resolve()), case["directory"], str(args.device)]),
            "--output=" + str((directory / "profiler").resolve())]
        (directory / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        rc, stdout, stderr = run_profiler(command, args.timeout)
        (directory / "stdout.log").write_text(stdout, encoding="utf-8")
        (directory / "stderr.log").write_text(stderr, encoding="utf-8")
        source_summaries = []
        for path in sorted(directory.rglob("op_summary*.csv")):
            rows = kernel_rows(path)
            if not rows:
                continue
            times = [row["duration_us"] for row in rows]
            # Keep statistics per original CSV, avoiding aggregation of duplicated exports.
            source_summaries.append(dict(source_csv=str(path), count=len(rows),
                minimum_us=min(times), median_us=statistics.median(times), maximum_us=max(times)))
            all_rows.extend(dict(case=case["name"], **row) for row in rows)
        profiles.append(dict(case=case["name"], returncode=rc, sources=source_summaries,
                             status="COLLECTED" if rc == 0 and source_summaries else "PROFILE_ERROR"))
    with (args.output / "kernel_times.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("case", "op", "duration_us", "source_csv", "row_number", "source_field"))
        writer.writeheader(); writer.writerows(all_rows)
    return finish("COLLECTED" if all(p["status"] == "COLLECTED" for p in profiles) else "PROFILE_ERROR",
                  profiles=profiles)


if __name__ == "__main__":
    raise SystemExit(main())
