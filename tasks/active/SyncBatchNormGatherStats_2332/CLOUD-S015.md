# S015 — 四组隔离量化实验

用户已授权诊断副本；正式 Kernel 仍是 S008 `140dbdf`。

在已初始化 CANN 的云端协作仓根运行：

```bash
git pull --ff-only origin main && bash people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests/s015_cloud.sh
```

脚本先用 **original OPP** 确认系统执行，再在 samples/build 下独立构建四组。每组仅控制 f32 输入、输出是否落到 half 网格；f16 行为和原计算顺序保留。需要四次独立构建，属于精度实验，不运行性能测试。

- A：输入量化 / 输出量化（完整 S008 对照）。
- B：输入 f32 / 输出量化。
- C：输入量化 / 输出 f32。
- D：输入 f32 / 输出 f32。

26 例输入用于四组比较；f16 四输出逐字节与 A 比较。包含输入大于 half 范围，以及输入均在 half 网格但输出超过 half 上限的两个分类分叉探测。f32 分别对系统原生、系统-fp16-input 和 reference（仅其适用的 W=1 单 count）报告。eps=0、count=1、极端 count 和视图探查另列。

不会编辑正式 Host/Kernel，不改 samples/reference.py，不自动上传平台。四组候选使用 `build.sh -j8` 构建，不把旧量化 sample 的 `-e` 判定套给原生 f32 实验。

日志自动归档到：

`tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S015/<run_id>/`

跑完优先提供 `summary.json`、`results.json` 和 `status.log`；失败时也保留完整日志。`variants-source/` 存每组实际 kernel、patch 和构建对象 hash，`manifest.json` 记录全部源校验。

`axis_calibration_confirmed` 检查两个开关在实际执行中是否分别生效；`f16_invariance_failures` 必须为空。`EXPERIMENT_FINISHED` 或退出码 0 不是平台 PASS，不会据此自动替换 S008。
