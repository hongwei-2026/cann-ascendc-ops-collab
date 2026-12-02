# G001c_R — 平台精度上传冻结包

- 冻结 tip：`workdir/code` @ `efcb5d2` 语义（G001c ValueDepend + 单核 scatter）
- 云证据：`-e` PASS；探测 self-test 197 PASS（见 `tasks/.../explorations/logs/EXP_G001/`）
- **勿改本目录后直接当「又一次实验」**；改核请回 workdir 并新开 deliverables 标签

## 上传文件（8）

平台若只收「host 3 + kernel 4」，**必须把 `strided_slice_grad_parse.h` 一并带上**（tiling 依赖），共 4+4。

### op_host（4）

- `strided_slice_grad_def.cpp`
- `strided_slice_grad_infershape.cpp`
- `strided_slice_grad_tiling.cpp`
- `strided_slice_grad_parse.h`

### op_kernel（4）

- `strided_slice_grad.cpp`
- `strided_slice_grad.h`
- `strided_slice_grad_tiling_data.h`
- `strided_slice_grad_tiling_key.h`

不要上传：README、CMakeLists、examples、tests、`printf` 诊断样例。
