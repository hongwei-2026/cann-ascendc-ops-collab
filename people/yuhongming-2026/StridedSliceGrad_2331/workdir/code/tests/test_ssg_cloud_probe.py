"""Local tests of the G002c tools. These tests do not execute an NPU."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import ssg_cloud_probe as probe
import ssg_collect_profile as profile


class CloudToolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def prepared(self, case=None):
        case = case or next(probe.cross(probe.base("unit", [3], [0], [3], [1])))
        directory = self.root / "case"
        metadata = probe.prepare_case(case, directory, 2331, 0)
        return directory, metadata

    def test_bf16_actual_bits_round_to_even_and_special_values(self):
        values = np.array([0, -0.0, 1, -1, np.inf, -np.inf, np.nan, 1.00390625, 1.01171875], np.float32)
        actual = np.frombuffer(probe.encode(values, "bf16"), dtype="<u2")
        self.assertEqual(actual.tolist(), [0, 0x8000, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7FC0, 0x3F80, 0x3F82])
        restored = probe.decode(actual.tobytes(), "bf16")
        self.assertTrue(np.isnan(restored[6]))
        self.assertEqual(restored[8], np.float32(1.015625))

    def test_negative_empty_has_zero_output_and_empty_dy(self):
        case = dict(probe.base("empty", [1], [-2], [-4], [-3]), dtype="bf16", index_dtype="i64")
        directory, metadata = self.prepared(case)
        self.assertEqual(metadata["dy_shape"], [0])
        self.assertEqual((directory / "input/dy.bin").read_bytes(), b"")
        self.assertEqual((directory / "golden/y.bin").read_bytes(), b"\0\0")

    def test_newaxis_preserves_original_singleton_position(self):
        case = dict(probe.base("axis", [4, 1, 2, 2], [0, 0, -1], [0, 0, 0], [1, 1, 1],
            ellipsis_mask=1, new_axis_mask=2, shrink_axis_mask=4), dtype="f32", index_dtype="i32")
        directory, metadata = self.prepared(case)
        self.assertEqual(metadata["dy_shape"], [4, 1, 2, 1])
        logical = probe.decode((directory / "input/dy.bin").read_bytes(), "f32").reshape(4, 1, 2)
        expected = np.zeros((4, 1, 2, 2), np.float32)
        expected[:, :, :, 1] = logical
        np.testing.assert_array_equal(probe.decode((directory / "golden/y.bin").read_bytes(), "f32"), expected.reshape(-1))

    def test_noncontiguous_dy_storage_and_strides(self):
        case = dict(probe.base("padded", [2, 3, 5], [0, 0, 0], [2, 3, 5], [1, 1, 1], padded_dy=True),
                    dtype="f16", index_dtype="i32")
        directory, metadata = self.prepared(case)
        self.assertEqual(metadata["dy_strides"], [30, 10, 2])
        physical = probe.decode((directory / "input/dy.bin").read_bytes(), "f16").reshape(2, 3, 10)
        np.testing.assert_array_equal(physical[..., 1::2], np.full((2, 3, 5), 77.25))
        expected = probe.decode((directory / "golden/y.bin").read_bytes(), "f16").reshape(2, 3, 5)
        np.testing.assert_array_equal(physical[..., ::2], expected)

    def test_verify_rejects_missing_wrong_size_and_wrong_values(self):
        directory, case = self.prepared()
        path = directory / "output/y.bin"
        self.assertEqual(probe.verify_output(directory, case)["status"], "MISSING_OUTPUT")
        path.write_bytes(b"\0")
        self.assertEqual(probe.verify_output(directory, case)["status"], "WRONG_SIZE")
        path.write_bytes(np.array([999, 999, 999], dtype="<f4").tobytes())
        self.assertEqual(probe.verify_output(directory, case)["status"], "WRONG_ANSWER")

    def test_zero_returncode_without_runner_marker_is_not_pass(self):
        directory, case = self.prepared()
        shutil.copyfile(directory / "golden/y.bin", directory / "output/y.bin")
        with patch.object(probe.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")):
            result = probe.run_case(self.root / "unused", directory, case, 0, 1, self.root)
        self.assertEqual(result["status"], "RUNNER_PROTOCOL_ERROR")

    def test_wrong_library_is_not_pass_even_when_output_matches(self):
        directory, case = self.prepared()
        shutil.copyfile(directory / "golden/y.bin", directory / "output/y.bin")
        marker = 'SSG_RUNNER_RESULT ' + json.dumps(dict(status="completed", guard="PASS", symbol_library="/wrong/libcust_opapi.so"))
        with patch.object(probe.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, marker, "")):
            result = probe.run_case(self.root / "unused", directory, case, 0, 1, self.root)
        self.assertEqual(result["status"], "WRONG_LIBRARY")

    def test_timeout_and_signal_are_failures_with_logs(self):
        directory, case = self.prepared()
        with patch.object(probe.subprocess, "run", side_effect=subprocess.TimeoutExpired([], 1, output=b"stage before timeout", stderr=b"detail")):
            result = probe.run_case(self.root / "unused", directory, case, 0, 1, None)
        self.assertEqual(result["status"], "TIMEOUT")
        self.assertIn("stage before timeout", (directory / "runner_stdout.log").read_text())
        with patch.object(probe.subprocess, "run", return_value=subprocess.CompletedProcess([], -11, "", "segfault")):
            result = probe.run_case(self.root / "unused", directory, case, 0, 1, None)
        self.assertEqual(result["returncode"], -11)
        self.assertEqual(result["status"], "RUNTIME_ERROR")

    def test_failed_gate_blocks_following_cases(self):
        runner = self.root / "unused_runner"
        runner.touch()
        output = self.root / "matrix"
        with patch("sys.argv", ["probe", "--output", str(output), "--runner", str(runner), "--suite", "smoke", "--oracle", "numpy"]), \
             patch.object(probe, "run_case", return_value=dict(status="RUNTIME_ERROR", returncode=2)) as mocked, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(probe.main(), 1)
        self.assertEqual(mocked.call_count, 6)
        summary = json.loads((output / "summary.json").read_text())
        self.assertFalse(summary["precision_passed"])
        self.assertEqual(summary["counts"]["RUNTIME_ERROR"], 6)
        self.assertEqual(summary["counts"]["BLOCKED"], 132)

    def test_full_suite_has_true_type_cross_and_nonempty_dense_cases(self):
        rows = probe.cases("full")
        self.assertEqual(len(rows), 670)
        self.assertEqual(len({(c["dtype"], c["index_dtype"]) for c in rows[:6]}), 6)
        # Cloud evidence: F_dense_031 has dy rank 9 via new_axis and passes ACLNN once the
        # runner accepts config vectors beyond 8 (harness bug, not an op failure).
        dense031 = next(c for c in rows if c["name"] == "F_dense_031")
        self.assertEqual(len(probe.slice_dy_shape(dense031)), 9)
        for case in probe.dense_cases(96, 2331):
            self.assertGreater(np.asarray(np.empty(case["shape"])[probe.raw_index(case)]).size, 0)

    def test_int64_probe_keeps_values_wider_than_int32(self):
        case = next(c for c in probe.cases("smoke") if c["name"] == "I64_positive_clamp_f32_i64")
        directory, metadata = self.prepared(case)
        self.assertEqual(np.frombuffer((directory / "input/begin.bin").read_bytes(), dtype="<i8").tolist(), [-(1 << 40)])
        self.assertEqual(metadata["dy_shape"], [17])

    def test_profile_requires_known_units_and_filters_other_operators(self):
        path = self.root / "op_summary.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerows([("Op Name", "Task Duration(us)"), ("StridedSliceGrad", "4.25"), ("DataCopy", "999")])
        self.assertEqual([r["duration_us"] for r in profile.kernel_rows(path)], [4.25])
        path.write_text("Op Name,Task Duration\nStridedSliceGrad,4.25\n")
        self.assertEqual(profile.kernel_rows(path), [])

    def test_cpp_runner_syntax_with_stub_declarations_only(self):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("g++ unavailable; not a CANN/device check")
        include = self.root / "include"
        (include / "acl").mkdir(parents=True)
        (include / "aclnn").mkdir()
        (include / "acl/acl.h").write_text('''#pragma once
#include <cstdint>
#include <cstddef>
using aclrtStream=void*; using aclDataType=int;
struct aclTensor; struct aclOpExecutor;
enum {ACL_FLOAT,ACL_FLOAT16,ACL_BF16,ACL_INT32,ACL_INT64,ACL_FORMAT_ND,ACL_MEM_MALLOC_HUGE_FIRST,ACL_MEMCPY_HOST_TO_DEVICE,ACL_MEMCPY_DEVICE_TO_HOST};
int aclInit(const char*); int aclFinalize(); int aclrtSetDevice(int); int aclrtResetDevice(int);
int aclrtCreateStream(aclrtStream*); int aclrtDestroyStream(aclrtStream); int aclrtSynchronizeStream(aclrtStream);
int aclrtMalloc(void**,size_t,int); int aclrtFree(void*); int aclrtMemcpy(void*,size_t,const void*,size_t,int);
const char* aclGetRecentErrMsg();
aclTensor* aclCreateTensor(const int64_t*,uint64_t,aclDataType,const int64_t*,int64_t,int,const int64_t*,uint64_t,void*);
int aclDestroyTensor(aclTensor*);
''', encoding="utf-8")
        (include / "aclnn/aclnn_base.h").write_text('#pragma once\n#include "acl/acl.h"\n', encoding="utf-8")
        (include / "aclnn_strided_slice_grad.h").write_text('''#pragma once
#include "acl/acl.h"
int aclnnStridedSliceGradGetWorkspaceSize(const aclTensor*,const aclTensor*,const aclTensor*,const aclTensor*,const aclTensor*,int64_t,int64_t,int64_t,int64_t,int64_t,const aclTensor*,uint64_t*,aclOpExecutor**);
int aclnnStridedSliceGrad(void*,uint64_t,aclOpExecutor*,aclrtStream);
''', encoding="utf-8")
        command = [compiler, "-std=c++17", "-Wall", "-Wextra", "-fsyntax-only", "-I"+str(include),
                   str(Path(__file__).parent / "npu_runner/ssg_npu_runner.cpp")]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_shell_logging_preserves_actual_failure_returncode(self):
        git = shutil.which("git")
        git_bash = Path(git).parents[1] / "bin/bash.exe" if git else Path("missing")
        bash = str(git_bash) if git_bash.is_file() else shutil.which("bash")
        if not bash:
            self.skipTest("bash unavailable")
        source = (Path(__file__).parent / "run_ssg_cloud_probe.sh").read_text(encoding="utf-8")
        start = source.index("run_logged() {")
        function = source[start:source.index('\nif [[ -z', start)]
        script = '''set -eo pipefail
SSG_OUT="$1"
''' + function + '''
if run_logged unit_failure bash -c 'echo synthetic_failure; exit 7'; then exit 99; else rc=$?; fi
[[ "$rc" == 7 ]] || exit 98
run_logged unit_success bash -c 'echo synthetic_success; exit 0'
[[ "$(cat "$SSG_OUT/unit_failure.returncode.log")" == 7 ]] || exit 97
'''
        result = subprocess.run([bash, "-c", script, "unit", self.root.as_posix()], capture_output=True,
                                text=True, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
