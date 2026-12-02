#!/usr/bin/env python3
"""G002d: preserve G002c failures and collect Host crash evidence; no op rebuild."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_text(path):
    return path.read_text(encoding="utf-8", errors="replace")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_code(evidence, explicit):
    """Pair the runner with its recorded vendor; never guess by worktree timestamp."""
    cache = evidence / "runner_build/CMakeCache.txt"
    matches = re.findall(r"^OPP_ROOT:(?:PATH|UNINITIALIZED)=(.+)$", read_text(cache), re.M) if cache.is_file() else []
    if len(matches) > 1:
        raise ValueError("ambiguous OPP_ROOT entries in " + str(cache))
    cached_code = None
    if matches:
        vendor = Path(matches[0].strip())
        expected = ("build", "packages", "vendors", "strided_slice_grad_custom")
        if not vendor.is_absolute() or vendor.parts[-4:] != expected:
            raise ValueError("unrecognized runner OPP_ROOT layout: " + str(vendor))
        cached_code = vendor.parents[3].resolve()
    if explicit is not None:
        code = explicit.resolve()
        if cached_code is not None and code != cached_code:
            raise ValueError("--code conflicts with runner CMakeCache; recorded code=" + str(cached_code))
    elif cached_code is not None:
        code = cached_code
    else:
        raise ValueError("runner CMakeCache has no OPP_ROOT; supply --code only after verifying its built vendor")
    return code, dict(source="runner_CMakeCache" if cached_code is not None else "explicit_code_without_cache",
                      cache=str(cache), code=str(code), explicit_code=explicit is not None)


def run_command(label, argv, output, env, timeout):
    """Separate command success from the crashed inferior; kill its group on timeout."""
    record = dict(command=[str(part) for part in argv], timeout_s=timeout)
    print("COLLECT " + label, flush=True)
    started = time.monotonic()
    with (output / (label + ".log")).open("wb") as log:
        try:
            process = subprocess.Popen(record["command"], stdout=log, stderr=subprocess.STDOUT,
                env=env, start_new_session=os.name == "posix", cwd=output)
            try:
                rc = process.wait(timeout=timeout)
                record.update(status="EXITED", returncode=rc)
                if rc < 0:
                    record["signal"] = -rc
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()
                record.update(status="TIMEOUT", returncode=process.returncode)
        except OSError as error:
            log.write((str(error) + "\n").encode("utf-8"))
            record.update(status="UNAVAILABLE", returncode=None, error=str(error))
    record["elapsed_s"] = time.monotonic() - started
    write_json(output / (label + ".json"), record)
    print("COLLECT_RESULT " + label + " " + json.dumps(record, ensure_ascii=False), flush=True)
    return record


def copy_file(source, target, records):
    if not source.is_file():
        records.append(dict(source=str(source), status="MISSING"))
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    records.append(dict(source=str(source), copy=str(target), status="COPIED", sha256=sha256(target)))
    return True


def collect_existing(evidence, output, records):
    for name in ("environment.log", "build_e.log", "runner_configure.log", "runner_build.log",
                 "npu_matrix.log", "pipeline_returncode.log", "generated_aclnn_strided_slice_grad.h",
                 "matrix/manifest.json", "matrix/summary.json", "matrix/results.json",
                 "runner_build/CMakeCache.txt", "runner_build/CMakeFiles/ssg_npu_runner.dir/link.txt"):
        copy_file(evidence / name, output / "original" / name, records)
    results_file = evidence / "matrix/results.json"
    rows = json.loads(read_text(results_file)) if results_file.is_file() else []
    gates = [row for row in rows if row.get("name", "").startswith("P_")][:6]
    observations = []
    for ordinal, row in enumerate(gates):
        # Resolve by local evidence contents, not arbitrary paths stored inside JSON.
        matches = sorted((evidence / "matrix/cases").glob(f"*_{row['name']}"))
        if len(matches) != 1 or matches[0].resolve().parent != (evidence / "matrix/cases").resolve():
            observations.append(dict(name=row["name"], status="CASE_DIRECTORY_MISSING_OR_AMBIGUOUS"))
            continue
        directory = matches[0]
        target = output / "original/gates" / directory.name
        for item in directory.rglob("*"):
            if item.is_file():
                copy_file(item, target / item.relative_to(directory), records)
        stderr_file = directory / "runner_stderr.log"
        stderr = read_text(stderr_file) if stderr_file.is_file() else "<missing runner_stderr.log>"
        stages = [line for line in stderr.splitlines() if line.startswith("[stage]")]
        observation = dict(name=row["name"], status=row.get("status"), returncode=row.get("returncode"),
                           last_stage=stages[-1] if stages else None, case_directory=str(directory))
        observations.append(observation)
        print("ORIGINAL_GATE " + json.dumps(observation, ensure_ascii=False), flush=True)
        print(stderr, end="" if stderr.endswith("\n") else "\n", flush=True)
    write_json(output / "original_gate_observations.json", observations)
    return observations


def clone_case(source, target):
    target.mkdir()
    for name in ("case.txt", "case.json"):
        shutil.copy2(source / name, target / name)
    for name in ("input", "golden"):
        shutil.copytree(source / name, target / name)
    (target / "output").mkdir()


def gdb_commands():
    # Arguments are passed through --args, never interpolated into GDB expressions.
    return """set pagination off
set confirm off
set breakpoint pending on
set print elements 32
set print frame-arguments all
handle SIGSEGV stop print nopass
handle SIGABRT stop print nopass
catch throw
commands
silent
printf "\\nSSG_CXX_THROW_BACKTRACE\\n"
bt 20
continue
end
run
echo \\nSSG_STOP_BACKTRACE\\n
thread apply all bt 24
info sharedlibrary
info proc mappings
frame 0
info args
info locals
info registers
x/12i $pc
"""


def collect(args, output):
    evidence, code = args.evidence.resolve(), args.code.resolve()
    records = []
    inherited = {key: os.environ.get(key) for key in ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH",
        "ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LD_DEBUG", "LD_DEBUG_OUTPUT")}
    vendor = code / "build/packages/vendors/strided_slice_grad_custom"
    runner = evidence / "runner_build/ssg_npu_runner"
    env = os.environ.copy()
    for key, first in (("ASCEND_CUSTOM_OPP_PATH", str(vendor)),
                       ("LD_LIBRARY_PATH", str(vendor / "op_api/lib") + ":" +
                        str(Path(env.get("ASCEND_HOME_PATH", "/missing-cann")) / "lib64"))):
        env[key] = first + (":" + env[key] if env.get(key) else "")
    write_json(output / "environment.json", dict(inherited=inherited,
        reconstructed={key: env.get(key) for key in inherited}, device=args.device,
        note="Current shell plus G002c vendor prepend; original complete environment was not saved.",
        evidence=str(evidence), code=str(code), code_resolution=args.code_resolution,
        python=sys.version, platform=sys.platform))
    observations = collect_existing(evidence, output, records)
    for name in ("op_host", "op_kernel", "tests/npu_runner"):
        source = evidence / "source" / name
        if source.is_dir():
            for item in source.rglob("*"):
                if item.is_file():
                    copy_file(item, output / "source" / name / item.relative_to(source), records)
    for item in sorted((code / "build/autogen").glob("*")):
        if item.is_file() and ("strided_slice_grad" in item.name.lower() or item.name == "op_proto.cc"):
            copy_file(item, output / "autogen" / item.name, records)
    for relative in ("include/aclnnop/aclnn_strided_slice_grad.h", "include/aclnn_strided_slice_grad.h",
                     "opp/built-in/op_api/include/aclnn_strided_slice_grad.h"):
        ascend = Path(env.get("ASCEND_HOME_PATH", "/missing-cann"))
        if (ascend / relative).is_file():
            copy_file(ascend / relative, output / "sdk_headers" / relative, records)
    copy_file(runner, output / "binaries/ssg_npu_runner", records)
    for library in sorted(vendor.rglob("*.so")):
        copy_file(library, output / "binaries/vendor" / library.relative_to(vendor), records)
    copy_file(Path(__file__).resolve(), output / "ssg_diagnose_host.py", records)
    write_json(output / "copied_files.json", records)
    generated = output / "original/generated_aclnn_strided_slice_grad.h"
    if generated.is_file():
        print("GENERATED_TENSOR_API_HEADER\n" + read_text(generated), flush=True)
    steps = {}
    for label, command in (("git_revision", ["git", "-C", str(code), "rev-parse", "HEAD"]),
                           ("runner_ldd", ["ldd", str(runner)]),
                           ("runner_dynamic", ["readelf", "-d", str(runner)])):
        steps[label] = run_command(label, command, output, env, min(15, args.timeout))
    for ordinal, library in enumerate(sorted(vendor.rglob("*.so"))):
        label = "vendor_symbols_" + str(ordinal)
        steps[label] = run_command(label, ["nm", "-a", "-C", str(library)], output, env, min(15, args.timeout))
    valid = [row for row in observations if row.get("case_directory")]
    if not runner.is_file() or not valid or not vendor.is_dir():
        raise RuntimeError("old runner, vendor, or prepared public case missing; see copied_files.json")
    original_case = Path(valid[0]["case_directory"])
    loader_case = output / "loader_case"
    clone_case(original_case, loader_case)
    loader_env = dict(env, LD_DEBUG="libs,bindings", LD_DEBUG_OUTPUT=str(output / "loader_trace"))
    steps["loader_replay"] = run_command("loader_replay", [str(runner), str(loader_case), str(args.device)],
                                          output, loader_env, args.timeout)
    print("REPLAY_STDERR_AND_STDOUT\n" + read_text(output / "loader_replay.log"), flush=True)
    pattern = re.compile(r"StridedSliceGrad|strided_slice_grad|cust_op|opmaster|opsproto", re.I)
    highlights = []
    for path in sorted(output.glob("loader_trace*")):
        if path.is_file():
            highlights.extend(f"{path.name}: {line}" for line in read_text(path).splitlines() if pattern.search(line))
    (output / "loader_binding_highlights.log").write_text("\n".join(highlights) + "\n", encoding="utf-8")
    print("LOADER_BINDINGS\n" + "\n".join(highlights[:120]), flush=True)
    gdb = shutil.which("gdb")
    if gdb:
        gdb_case = output / "gdb_case"
        clone_case(original_case, gdb_case)
        commands = output / "backtrace.gdb"
        commands.write_text(gdb_commands(), encoding="utf-8")
        steps["gdb_backtrace"] = run_command("gdb_backtrace", [gdb, "--batch", "--nx", "--quiet",
            "--return-child-result", "-x", str(commands), "--args", str(runner), str(gdb_case), str(args.device)],
            output, env, args.timeout)
        print("GDB_BACKTRACE\n" + read_text(output / "gdb_backtrace.log"), flush=True)
    else:
        steps["gdb_backtrace"] = dict(status="UNAVAILABLE", reason="gdb not installed; no installation attempted")
        write_json(output / "gdb_backtrace.json", steps["gdb_backtrace"])
        print("GDB_UNAVAILABLE: existing stderr and loader evidence retained; no stack obtained.", flush=True)
    stack = read_text(output / "gdb_backtrace.log") if (output / "gdb_backtrace.log").is_file() else ""
    # This only reports availability of diagnostic evidence, never accuracy or a root cause.
    return dict(mode="HOST_CRASH_DIAGNOSTIC_ONLY", precision_passed=False, kernel_time_us=None,
        original_gates=observations, steps=steps,
        crash_stack_observed=bool(re.search(r"(?:received|terminated with) signal SIG(?:SEGV|ABRT)", stack)
                                   and re.search(r"#0\s", stack)),
        cxx_throw_stack_observed="SSG_CXX_THROW_BACKTRACE\n#0" in stack,
        note="A completed replay or debugger exit code is not an NPU precision pass. No root cause inferred.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True, help="existing G002c evidence directory")
    parser.add_argument("--code", type=Path, help="verified old workdir/code; defaults to runner CMakeCache OPP_ROOT")
    parser.add_argument("--output", type=Path, required=True, help="new diagnostic directory")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=45)
    args = parser.parse_args()
    if not 0 < args.timeout <= 60:
        parser.error("timeout must be >0 and <=60 seconds")
    try:
        args.code, args.code_resolution = resolve_code(args.evidence.resolve(), args.code)
    except ValueError as error:
        parser.error(str(error))
    output = args.output.resolve()
    archive = output.with_name(output.name + ".tar.gz")
    if output.exists() or archive.exists():
        parser.error("refusing to overwrite evidence directory or archive")
    for original in (args.evidence.resolve(), args.code.resolve()):
        if output == original or original in output.parents or output in original.parents:
            parser.error("output must be separate from the old evidence and code")
    print("RESOLVED_CODE " + json.dumps(args.code_resolution, ensure_ascii=False), flush=True)
    output.mkdir(parents=True)
    status = 0
    try:
        result = collect(args, output)
    except Exception as error:
        status = 2
        result = dict(mode="HOST_CRASH_DIAGNOSTIC_ONLY", status="COLLECTION_ERROR", error=repr(error),
                      precision_passed=False, kernel_time_us=None)
    write_json(output / "diagnostic_summary.json", result)
    print("DIAGNOSTIC_SUMMARY " + json.dumps(result, ensure_ascii=False), flush=True)
    try:
        with tarfile.open(archive, "x:gz") as bundle:
            bundle.add(output, arcname=output.name)
        print("DIAGNOSTIC_ARCHIVE=" + str(archive), flush=True)
    except Exception as error:
        print("ARCHIVE_ERROR=" + repr(error) + "; original directory retained: " + str(output), flush=True)
        status = 3
    print("DIAGNOSTIC_RETURNCODE=" + str(status), flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
