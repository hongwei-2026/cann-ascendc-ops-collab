"""G001f source and package checks. CPU stubs are not CANN/NPU verification."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
PACK = CODE.parents[1] / "deliverables/G001f_PLATFORM_UPLOAD"
FILES = ("op_host/strided_slice_grad_def.cpp", "op_host/strided_slice_grad_infershape.cpp",
         "op_host/strided_slice_grad_tiling.cpp", "op_kernel/strided_slice_grad.cpp",
         "op_kernel/strided_slice_grad.h", "op_kernel/strided_slice_grad_tiling_data.h",
         "op_kernel/strided_slice_grad_tiling_key.h")


class TensorIndexFixTests(unittest.TestCase):
    def compile_and_run(self, source):
        compiler = shutil.which("g++")
        if not compiler:
            self.skipTest("C++ compiler unavailable; no CANN or NPU check")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            if isinstance(source, Path):
                path = source
            else:
                path = root / "check.cpp"
                path.write_text(source, encoding="utf-8")
            binary = root / ("check.exe" if sys.platform == "win32" else "check")
            command = [compiler, "-std=c++17", "-Wall", "-Wextra", str(path),
                       "-I"+str(CODE/"tests/cpu_stubs"), "-I"+str(CODE/"op_host"),
                       "-I"+str(CODE/"op_kernel"), "-o", str(binary)]
            build = subprocess.run(command, capture_output=True, text=True, timeout=30)
            self.assertEqual(build.returncode, 0, build.stdout+build.stderr)
            run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=15)
            self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
            return run.stdout

    def test_actual_host_compiles_without_any_input_data_api(self):
        stdout = self.compile_and_run(CODE / "tests/ssg_g001f_host_harness.cpp")
        self.assertIn("HOST_METADATA_CHECKS=15 NO_INPUT_DATA_API", stdout)

    def test_invalid_raw_metadata_does_not_write_output(self):
        self.compile_and_run(r'''
#include "kernel_operator.h"
#define __STRIDEDSLICEGRAD_TILING_KEY_H__
#define private public
#include "strided_slice_grad.h"
#undef private
int main() {
    int64_t shape[1]{3}, begin[1]{0}, end[1]{3}, stride[1]{1};
    float dy[3]{1,2,3};
    for (int test=0;test<4;++test) {
        float y[5]{-99,-99,-99,-99,-99};
        StridedSliceGradTilingData meta;
        meta.rank=1;meta.numSpecs=1;meta.totalY=3;meta.totalDy=3;meta.indexBytes=8;meta.outShape[0]=3;
        shape[0]=test==0 ? 2:3;
        if (test==1) meta.totalDy=2;
        if (test==2) meta.indexBytes=2;
        stride[0]=test==3 ? 0:1;
        NsStridedSliceGrad::StridedSliceGrad<float> kernel;
        kernel.Init((GM_ADDR)shape,(GM_ADDR)begin,(GM_ADDR)end,(GM_ADDR)stride,(GM_ADDR)dy,(GM_ADDR)(y+1),&meta);
        kernel.Process();
        if (kernel.valid_ || !std::all_of(y,y+5,[](float value){return value==-99;})) return 1;
    }
}
''')

    def test_inline_normalizer_matches_canonical_source(self):
        parser = (CODE / "op_host/strided_slice_grad_parse.h").read_text(encoding="utf-8")
        kernel = (CODE / "op_kernel/strided_slice_grad.h").read_text(encoding="utf-8")
        self.assertIn(parser, kernel)
        self.assertNotIn('#include "../op_host/', kernel)

    def test_no_host_value_reads_or_value_dependencies(self):
        for relative in FILES[:3]:
            source = (CODE / relative).read_text(encoding="utf-8")
            for forbidden in ("GetInputTensor(", "GetData<", ".ValueDepend(", ".InputsDataDependency(", ".TilingInputsDataDependency("):
                self.assertNotIn(forbidden, source, relative)

    def test_seven_file_package_matches_workdir(self):
        files = sorted(str(p.relative_to(PACK)).replace("\\", "/") for p in PACK.rglob("*") if p.suffix in (".cpp", ".h"))
        self.assertEqual(files, sorted(FILES))
        for relative in FILES:
            source = (CODE / relative).read_text(encoding="utf-8")
            self.assertEqual((PACK / relative).read_text(encoding="utf-8"), source, relative)
            self.assertNotIn("printf(", source)
            self.assertNotIn("snprintf(", source)


if __name__ == "__main__":
    unittest.main()
