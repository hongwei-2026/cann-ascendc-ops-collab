# G001c_R：平台精度试交（7 文件，对齐工程目录）

本机目录：

`D:\sageAttention2 算子开发任务书\people\yuhongming-2026\StridedSliceGrad_2331\deliverables\G001c_R_PLATFORM_UPLOAD\`

`parse` 已内联进 tiling；**不要**再传 `parse.h` / CMakeLists / README。

## op_host（3）

- [strided_slice_grad_def.cpp](file:///D:/sageAttention2%20算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_def.cpp)
- [strided_slice_grad_infershape.cpp](file:///D:/sageAttention2%20算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_infershape.cpp)
- [strided_slice_grad_tiling.cpp](file:///D:/sageAttention2%20算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_tiling.cpp)

## op_kernel（4）

- [strided_slice_grad.cpp](file:///D:/sageAttention2%20算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad.cpp)
- [strided_slice_grad.h](file:///D:/sageAttention2%20算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad.h)
- [strided_slice_grad_tiling_data.h](file:///D:/sageAttention2%20算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad_tiling_data.h)
- [strided_slice_grad_tiling_key.h](file:///D:/sageAttention2%20算子开发任务书/people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad_tiling_key.h)

回传：总评 + 公开点 1–5。隐藏 `*` 不推断。
