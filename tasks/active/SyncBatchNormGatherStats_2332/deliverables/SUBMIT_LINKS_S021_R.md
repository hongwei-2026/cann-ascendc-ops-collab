# S021：R候选一次平台验证上传清单

2026-11-28。建议现在使用本清单做一次人工平台验证；当前未记录到实际上传或平台结果。

本次使用S020的七文件冻结包。**整套上传下面7份，包括Host tiling源和tiling_data.h。** 七份都来自 `S020_R_PRECISION_REVIEW`，保持同一版本；workdir保留的是S008回退基线。

固定源码提交：`07d721ef9dcd2d586025045e84e6a9bcc1cd07fb`。本机文件、该Git提交对象和七个固定raw下载内容SHA256均一致，七链接HTTP 200。校验见 `../explorations/logs/EXP_S021/prepare/validation.json`。

## 七份源文件

- [op_host/sync_batch_norm_gather_stats_def.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_host/sync_batch_norm_gather_stats_def.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/07d721ef9dcd2d586025045e84e6a9bcc1cd07fb/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_host/sync_batch_norm_gather_stats_def.cpp)
- [op_host/sync_batch_norm_gather_stats_infershape.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_host/sync_batch_norm_gather_stats_infershape.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/07d721ef9dcd2d586025045e84e6a9bcc1cd07fb/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_host/sync_batch_norm_gather_stats_infershape.cpp)
- [op_host/sync_batch_norm_gather_stats_tiling.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_host/sync_batch_norm_gather_stats_tiling.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/07d721ef9dcd2d586025045e84e6a9bcc1cd07fb/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_host/sync_batch_norm_gather_stats_tiling.cpp)
- [op_kernel/sync_batch_norm_gather_stats.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/07d721ef9dcd2d586025045e84e6a9bcc1cd07fb/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats.cpp)
- [op_kernel/sync_batch_norm_gather_stats.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats.h) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/07d721ef9dcd2d586025045e84e6a9bcc1cd07fb/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats.h)
- [op_kernel/sync_batch_norm_gather_stats_tiling_data.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_data.h) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/07d721ef9dcd2d586025045e84e6a9bcc1cd07fb/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_data.h)
- [op_kernel/sync_batch_norm_gather_stats_tiling_key.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_key.h) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/07d721ef9dcd2d586025045e84e6a9bcc1cd07fb/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S020_R_PRECISION_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_key.h)

## 可直接定位的本机目录

```text
D:\sageAttention2 算子开发任务书\people\yuhongming-2026\SyncBatchNormGatherStats_2332\deliverables\S020_R_PRECISION_REVIEW\
```

从op_host选3份、op_kernel选4份。README、MANIFEST、日志和CMakeLists不在七源码清单中。

## 已验证的范围

- S019 R：145 PASS / 0 FAIL / 0 ERROR，另外12条PROBE单列；四组15通道四输出清零，C524289严格PASS。
- S020跑次 `20261128T070815Z-14525`：七文件工程四组CANN模板独立编译成功，`build.sh -j8 -e` 四输出0/6。
- 原15小例和C524289共16次调用，四输出均与原R逐字节一致，无执行/保护区错误，`all_sixteen_byte_identical=true`。
- 七份已测源码保持冻结，正式workdir七文件仍是S008 `140dbdf`。

## 平台验证的边界

这是一份具备云端证据的精度候选，**尚不是平台PASS**。R沿用最短回转十进制momentum解释；原Python值经过API float32后有信息损失，碰撞例仍有已记录的2处差异。不能据145条适用reference通过推断隐藏45点的具体语义，也不能把12个PROBE计为PASS。

按平台当前手动流程上传以上七份，回传总评和5个公开点的精度结果。隐藏“*”只代表不可见；本次先验证WA，不开性能专题，不在平台结果前继续改这个冻结包。
