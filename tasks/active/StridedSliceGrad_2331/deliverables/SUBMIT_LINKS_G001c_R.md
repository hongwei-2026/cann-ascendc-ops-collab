# G001e 七文件快照（目录名沿用 G001c_R）

用户已说明重传，平台结果待归档。工作副本：`D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/`。原本地包保留在 `D:/sageAttention2 算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/`。G002b 的 Python golden 修复与探测脚本不在平台七文件中。

## op_host（3）

- [strided_slice_grad_def.cpp](/D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_def.cpp)
- [strided_slice_grad_infershape.cpp](/D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_infershape.cpp)
- [strided_slice_grad_tiling.cpp](/D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_tiling.cpp)

## op_kernel（4）

- [strided_slice_grad.cpp](/D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad.cpp)
- [strided_slice_grad.h](/D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad.h)
- [strided_slice_grad_tiling_data.h](/D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad_tiling_data.h)
- [strided_slice_grad_tiling_key.h](/D:/华为算子比赛/StridedSliceGrad_2331_work/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad_tiling_key.h)

26/26 静态核对与七文件 SHA256 见本题 `explorations/logs/EXP_G002b/upload_preflight.json`。不上传 README、parse.h 或 CMakeLists。静态核对不等于平台精度通过；InferShape 与 16 MiB workspace 的必要性仍待平台数据验证。
