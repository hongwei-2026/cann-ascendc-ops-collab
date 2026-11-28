# S022：R 平台合规清洗后上传清单

2026-11-28。S021 上传被平台拒收：「提交代码中存在不合规内容…如需Debug请在本地进行」。

**勿再传** `S020_R_PRECISION_REVIEW`。改传本目录七文件：`people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/`。

相对冻结 R（`07d721e` / S020）仅做合规/可移植清洗，**不算式变更意图**：

1. Host tiling：去掉 `#include <cstdio>` / `std::snprintf`（平台当 Debug 拦）。
2. 去掉注释中的 `Diagnostic`/`diagnostic`。
3. **S022 二次修订**：浮点 `std::to_chars` 在旧 libstdc++ 上常直接 Compile Error；改为 `ostringstream` 做最短十进制回转（仍无 printf 族）。

正式 workdir 仍为 S008。只上传下面 7 个源文件；**不要** README / MANIFEST / CMakeLists。  
若仍 Compile Error，点「下载工程」把编译日志贴回。

## 七份源文件

- [sync_batch_norm_gather_stats_def.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/op_host/sync_batch_norm_gather_stats_def.cpp)
- [sync_batch_norm_gather_stats_infershape.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/op_host/sync_batch_norm_gather_stats_infershape.cpp)
- [sync_batch_norm_gather_stats_tiling.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/op_host/sync_batch_norm_gather_stats_tiling.cpp)
- [sync_batch_norm_gather_stats.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/op_kernel/sync_batch_norm_gather_stats.cpp)
- [sync_batch_norm_gather_stats.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/op_kernel/sync_batch_norm_gather_stats.h)
- [sync_batch_norm_gather_stats_tiling_data.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/op_kernel/sync_batch_norm_gather_stats_tiling_data.h)
- [sync_batch_norm_gather_stats_tiling_key.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S022_R_PLATFORM_UPLOAD/op_kernel/sync_batch_norm_gather_stats_tiling_key.h)

## 本机目录

```text
D:\sageAttention2 算子开发任务书\people\yuhongming-2026\SyncBatchNormGatherStats_2332\deliverables\S022_R_PLATFORM_UPLOAD\
```

提交成功后回报总评与公开点 1–5；若仍报不合规，把平台标红文件名贴回。
