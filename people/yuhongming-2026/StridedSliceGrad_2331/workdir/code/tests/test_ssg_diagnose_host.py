"""G002d tool tests use synthetic data/processes; no CANN or NPU validation."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import ssg_diagnose_host as diagnose


class HostDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.evidence = self.root / "old_evidence"
        self.code = self.root / "old_code"
        self.output = self.root / "new_diagnostic"
        runner = self.evidence / "runner_build/ssg_npu_runner"
        runner.parent.mkdir(parents=True)
        runner.write_bytes(b"synthetic runner, never executed")
        vendor = self.code / "build/packages/vendors/strided_slice_grad_custom"
        (vendor / "op_api/lib").mkdir(parents=True)
        (vendor / "op_api/lib/libcust_opapi.so").write_bytes(b"synthetic library")
        (runner.parent / "CMakeCache.txt").write_text("OPP_ROOT:PATH=" + vendor.as_posix() + "\n")
        rows = []
        for ordinal, suffix in enumerate(("f32_i32", "f32_i64", "f16_i32", "f16_i64", "bf16_i32", "bf16_i64")):
            name = "P_public_" + suffix
            case = self.evidence / "matrix/cases" / f"{ordinal:04d}_{name}"
            (case / "input").mkdir(parents=True)
            (case / "golden").mkdir()
            (case / "output").mkdir()
            (case / "input/shape.bin").write_bytes(b"input bytes")
            (case / "golden/y.bin").write_bytes(b"golden bytes")
            (case / "case.txt").write_text("synthetic protocol")
            (case / "case.json").write_text("{}")
            (case / "runner_stderr.log").write_text("[stage] symbol_library=/custom/libcust_opapi.so\n[stage] GetWorkspaceSize Tensor\n")
            row = dict(name=name, status="RUNTIME_ERROR", returncode=-11, directory="/invalid/remote/path")
            (case / "result.json").write_text(json.dumps(row))
            rows.append(row)
        (self.evidence / "matrix/results.json").write_text(json.dumps(rows))
        (self.evidence / "generated_aclnn_strided_slice_grad.h").write_text("Tensor API synthetic header")

    def tearDown(self):
        self.temporary.cleanup()

    def snapshots(self):
        return {str(p): diagnose.sha256(p) for root in (self.evidence, self.code)
                for p in root.rglob("*") if p.is_file()}

    def arguments(self):
        return ["diagnose", "--evidence", str(self.evidence), "--code", str(self.code),
                "--output", str(self.output)]

    def fake_command(self, label, argv, output, env, timeout):
        if label == "loader_replay":
            # Write only the copied case output to check the originals remain intact.
            (Path(argv[1]) / "output/y.bin").write_bytes(b"device would write here")
            (output / "loader_trace.123").write_text("binding StridedSliceGrad to /custom/libcust_opapi.so\n")
            text, rc = "[stage] GetWorkspaceSize Tensor\n", -11
        elif label == "gdb_backtrace":
            text, rc = "Program received signal SIGSEGV, Segmentation fault.\n#0  0x123 in SyntheticHost()\n", 255
        else:
            text, rc = "synthetic tool output\n", 0
        (output / (label + ".log")).write_text(text)
        record = dict(status="EXITED", returncode=rc, command=list(argv))
        diagnose.write_json(output / (label + ".json"), record)
        return record

    def run_main(self, gdb):
        with patch("sys.argv", self.arguments()), patch.object(diagnose, "run_command", side_effect=self.fake_command), \
             patch.object(diagnose.shutil, "which", return_value=gdb), redirect_stdout(io.StringIO()) as stdout:
            rc = diagnose.main()
        return rc, stdout.getvalue()

    def test_crash_stack_archive_and_original_bytes_unchanged(self):
        original = self.snapshots()
        rc, stdout = self.run_main("/synthetic/gdb")
        self.assertEqual(rc, 0)
        self.assertEqual(original, self.snapshots())
        result = json.loads((self.output / "diagnostic_summary.json").read_text())
        self.assertTrue(result["crash_stack_observed"])
        self.assertFalse(result["precision_passed"])
        self.assertIsNone(result["kernel_time_us"])
        self.assertEqual([r["returncode"] for r in result["original_gates"]], [-11] * 6)
        self.assertEqual(stdout.count("ORIGINAL_GATE "), 6)
        self.assertIn("LOADER_BINDINGS", stdout)
        archive = self.output.with_name(self.output.name + ".tar.gz")
        with tarfile.open(archive) as bundle:
            names = bundle.getnames()
        self.assertIn(self.output.name + "/gdb_backtrace.log", names)
        self.assertIn(self.output.name + "/binaries/vendor/op_api/lib/libcust_opapi.so", names)

    def test_missing_gdb_does_not_claim_a_stack_or_precision(self):
        rc, stdout = self.run_main(None)
        self.assertEqual(rc, 0)
        result = json.loads((self.output / "diagnostic_summary.json").read_text())
        self.assertEqual(result["steps"]["gdb_backtrace"]["status"], "UNAVAILABLE")
        self.assertFalse(result["crash_stack_observed"])
        self.assertFalse(result["precision_passed"])
        self.assertIn("GDB_UNAVAILABLE", stdout)

    def test_zero_replay_returncode_still_cannot_be_precision_pass(self):
        def success(label, argv, output, env, timeout):
            result = self.fake_command(label, argv, output, env, timeout)
            if label == "loader_replay":
                result["returncode"] = 0
            return result
        with patch("sys.argv", self.arguments()), patch.object(diagnose, "run_command", side_effect=success), \
             patch.object(diagnose.shutil, "which", return_value=None), redirect_stdout(io.StringIO()):
            self.assertEqual(diagnose.main(), 0)
        result = json.loads((self.output / "diagnostic_summary.json").read_text())
        self.assertFalse(result["precision_passed"])

    def test_missing_original_is_archived_as_collection_error(self):
        (self.evidence / "runner_build/ssg_npu_runner").unlink()
        rc, stdout = self.run_main(None)
        self.assertEqual(rc, 2)
        result = json.loads((self.output / "diagnostic_summary.json").read_text())
        self.assertEqual(result["status"], "COLLECTION_ERROR")
        self.assertIn("DIAGNOSTIC_ARCHIVE=", stdout)
        self.assertFalse(result["precision_passed"])

    def test_refuse_existing_directory_or_archive(self):
        self.output.mkdir()
        with patch("sys.argv", self.arguments()), redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                diagnose.main()
        self.assertEqual(error.exception.code, 2)
        self.output.rmdir()
        archive = self.output.with_name(self.output.name + ".tar.gz")
        archive.write_bytes(b"existing failed run")
        with patch("sys.argv", self.arguments()), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                diagnose.main()
        self.assertEqual(archive.read_bytes(), b"existing failed run")

    def test_refuse_output_inside_original(self):
        argv = self.arguments()
        argv[-1] = str(self.evidence / "nested")
        with patch("sys.argv", argv), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                diagnose.main()
        self.assertFalse((self.evidence / "nested").exists())

    def test_process_failure_and_timeout_keep_logs_and_codes(self):
        self.output.mkdir()
        with redirect_stdout(io.StringIO()):
            failure = diagnose.run_command("failure", [sys.executable, "-c", "print('before failure'); raise SystemExit(7)"],
                                           self.output, os.environ.copy(), 5)
            timeout = diagnose.run_command("timeout", [sys.executable, "-u", "-c", "import time; print('before timeout'); time.sleep(10)"],
                                           self.output, os.environ.copy(), 0.5)
        self.assertEqual(failure["returncode"], 7)
        self.assertEqual(timeout["status"], "TIMEOUT")
        self.assertIn("before failure", (self.output / "failure.log").read_text())
        self.assertIn("before timeout", (self.output / "timeout.log").read_text())

    def test_unavailable_command_is_explicit(self):
        self.output.mkdir()
        with redirect_stdout(io.StringIO()):
            result = diagnose.run_command("missing", [str(self.root / "nonexistent_executable")],
                                          self.output, os.environ.copy(), 1)
        self.assertEqual(result["status"], "UNAVAILABLE")
        self.assertIsNone(result["returncode"])

    def test_automatic_code_resolution_from_runner_cache(self):
        original = self.snapshots()
        argv = self.arguments()
        del argv[3:5]  # No --code: follow the runner build record.
        with patch("sys.argv", argv), patch.object(diagnose, "run_command", side_effect=self.fake_command), \
             patch.object(diagnose.shutil, "which", return_value=None), redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(diagnose.main(), 0)
        self.assertEqual(original, self.snapshots())
        self.assertIn("RESOLVED_CODE", stdout.getvalue())
        environment = json.loads((self.output / "environment.json").read_text())
        self.assertEqual(environment["code"], str(self.code.resolve()))
        self.assertEqual(environment["code_resolution"]["source"], "runner_CMakeCache")
        self.assertFalse(environment["code_resolution"]["explicit_code"])
        self.assertTrue((self.output / "original/runner_build/CMakeCache.txt").is_file())

    def test_explicit_code_must_match_recorded_runner_vendor(self):
        with self.assertRaisesRegex(ValueError, "conflicts with runner CMakeCache"):
            diagnose.resolve_code(self.evidence, self.root / "different_old_worktree")

    def test_missing_cache_requires_verified_explicit_code(self):
        (self.evidence / "runner_build/CMakeCache.txt").unlink()
        with self.assertRaisesRegex(ValueError, "supply --code"):
            diagnose.resolve_code(self.evidence, None)
        code, record = diagnose.resolve_code(self.evidence, self.code)
        self.assertEqual(code, self.code.resolve())
        self.assertEqual(record["source"], "explicit_code_without_cache")

    def test_unknown_vendor_layout_is_rejected_without_replay(self):
        (self.evidence / "runner_build/CMakeCache.txt").write_text("OPP_ROOT:PATH=/unrelated/vendor\n")
        with self.assertRaisesRegex(ValueError, "unrecognized runner OPP_ROOT"):
            diagnose.resolve_code(self.evidence, None)

    def test_gdb_commands_capture_a_real_synthetic_cpp_crash(self):
        compiler, gdb = shutil.which("g++"), shutil.which("gdb")
        if not compiler or not gdb:
            self.skipTest("native compiler/debugger missing; not a CANN or NPU check")
        self.output.mkdir()
        source = self.output / "synthetic.cpp"
        source.write_text("int main() { volatile int* ptr = nullptr; *ptr = 2331; return 0; }\n")
        binary = self.output / ("synthetic.exe" if os.name == "nt" else "synthetic")
        compiled = subprocess.run([compiler, "-g", "-O0", str(source), "-o", str(binary)],
                                  capture_output=True, text=True, timeout=30)
        self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
        commands = self.output / "synthetic.gdb"
        commands.write_text(diagnose.gdb_commands())
        with redirect_stdout(io.StringIO()):
            diagnose.run_command("synthetic_gdb", [gdb, "--batch", "--nx", "--quiet", "--return-child-result",
                "-x", str(commands), "--args", str(binary)], self.output, os.environ.copy(), 20)
        stack = (self.output / "synthetic_gdb.log").read_text(errors="replace")
        self.assertIn("received signal SIGSEGV", stack)
        self.assertRegex(stack, r"#0\s.*main")


if __name__ == "__main__":
    unittest.main()
