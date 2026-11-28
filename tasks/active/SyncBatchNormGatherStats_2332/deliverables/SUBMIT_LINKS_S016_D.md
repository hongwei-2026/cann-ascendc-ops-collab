# S016：独立 D 候选的平台验证上传清单

> **2026-11-28 结果：失败，停止使用本清单上传。** 用户反馈公开点1 WA / 83.33%，点2–5 Skipped。恢复入口：`SUBMIT_LINKS_S008.md`；正式 workdir 一直是 S008，只有 kernel header 与 D 不同。下文保留为试验前的历史冻结记录，不代表当前建议。

2026-11-28：用户已确认以 D 副本做一次独立平台验证。正式 workdir 继续保留 S008 `140dbdf`。

固定源码提交：`20cf7d7cffe7659d1406c4048938692cc5e7ec9d`。本次七文件全部取自 `people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW`，不依赖 main 后续变化。

七个本地文件、固定提交对象及远端下载内容均通过 SHA256 校验，HTTP 均为 200。校验记录见 `../explorations/logs/EXP_S016/prepare/validation.json`。

## 七份源文件

- [sync_batch_norm_gather_stats_def.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_host/sync_batch_norm_gather_stats_def.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/20cf7d7cffe7659d1406c4048938692cc5e7ec9d/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_host/sync_batch_norm_gather_stats_def.cpp)
- [sync_batch_norm_gather_stats_infershape.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_host/sync_batch_norm_gather_stats_infershape.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/20cf7d7cffe7659d1406c4048938692cc5e7ec9d/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_host/sync_batch_norm_gather_stats_infershape.cpp)
- [sync_batch_norm_gather_stats_tiling.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_host/sync_batch_norm_gather_stats_tiling.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/20cf7d7cffe7659d1406c4048938692cc5e7ec9d/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_host/sync_batch_norm_gather_stats_tiling.cpp)
- [sync_batch_norm_gather_stats.cpp](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats.cpp) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/20cf7d7cffe7659d1406c4048938692cc5e7ec9d/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats.cpp)
- [sync_batch_norm_gather_stats.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats.h) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/20cf7d7cffe7659d1406c4048938692cc5e7ec9d/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats.h)
- [sync_batch_norm_gather_stats_tiling_data.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_data.h) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/20cf7d7cffe7659d1406c4048938692cc5e7ec9d/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_data.h)
- [sync_batch_norm_gather_stats_tiling_key.h](../../../../people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_key.h) · [固定版本下载](https://raw.githubusercontent.com/hongwei-2026/cann-ascendc-ops-collab/20cf7d7cffe7659d1406c4048938692cc5e7ec9d/people/yuhongming-2026/SyncBatchNormGatherStats_2332/deliverables/S015_D_DIAGNOSTIC_REVIEW/op_kernel/sync_batch_norm_gather_stats_tiling_key.h)

## 本次变更与证据

- 相对 S008 只有 kernel header 两处量化行为变化：f32 输入和四输出保留 f32；f16 路径保持原样。
- D kernel 的 LF 规范化 SHA256：`c7e19f30c336c03aef5b6e921bdb1c4c19d8e71d9e64671c833b87c54fa1cda4`。
- 云 S015：11 个常规 f32/int32 例四输出零超差；f16 四组 9/9 逐字节相同。仍有 f16 eps=0、大 C 余差和极端 count 分叉。
- 仅作为一次平台语义验证；目前没有记录到实际平台提交或结果，不能写平台 PASS。

## 回报结果

提交后回报平台总评与 5 个公开点的精度结果即可，截图或原文均可。共 50 点，另外 45 点隐藏；`*` 不等于 FAIL，也不能据此定位第一个失败点。

若仍 WA，保留本次结果继续与 S008 比较；不在结果回来前增加其他代码改动。
