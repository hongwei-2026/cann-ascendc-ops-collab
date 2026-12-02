# G001c_R — 平台精度上传（对齐工程树 7 文件）

`parse.h` 已内联进 `strided_slice_grad_tiling.cpp`（平台无该槽位）。

## 上传这 7 个（替换工程同名文件）

### op_host（3）

- `strided_slice_grad_def.cpp`
- `strided_slice_grad_infershape.cpp`
- `strided_slice_grad_tiling.cpp`

### op_kernel（4）

- `strided_slice_grad.cpp`
- `strided_slice_grad.h`
- `strided_slice_grad_tiling_data.h`
- `strided_slice_grad_tiling_key.h`
