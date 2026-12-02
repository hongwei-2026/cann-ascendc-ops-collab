# G001c_R：平台精度试交清单

2026-12-02。云 `-e` PASS + CPU 探测 197 PASS 后的**精度**上传包。  
**本轮只验精度**；隐藏 `*` 不推断；总评非 WA / 公开点未齐绿前 **不开性能**。

固定目录：

`people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/`

本机绝对路径：

```text
D:\sageAttention2 算子开发任务书\people\yuhongming-2026\StridedSliceGrad_2331\deliverables\G001c_R_PLATFORM_UPLOAD\
```

## 上传（op_host 4 + op_kernel 4）

### op_host

- [strided_slice_grad_def.cpp](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_def.cpp)
- [strided_slice_grad_infershape.cpp](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_infershape.cpp)
- [strided_slice_grad_tiling.cpp](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_tiling.cpp)
- [strided_slice_grad_parse.h](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_host/strided_slice_grad_parse.h) ← **必传**（tiling include）

### op_kernel

- [strided_slice_grad.cpp](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad.cpp)
- [strided_slice_grad.h](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad.h)
- [strided_slice_grad_tiling_data.h](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad_tiling_data.h)
- [strided_slice_grad_tiling_key.h](../../../people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/op_kernel/strided_slice_grad_tiling_key.h)

Issue 仓（若需建帖）：https://gitcode.com/cann/ops-math/issues ，标题含【华为ICT大赛算子赛】。

## 回传口径

贴：**总评** + **公开点 1–5 精度**（Pass/WA/Skip）。隐藏 `*` 只记不可见，不猜失败位置。  
Compile Error → 点「下载工程」把编译 log 贴回本对话（我本地归档 push）。
