# S014 — 恢复系统对照，一键预检

在已初始化 CANN 的云端协作仓根运行：

```bash
git pull --ff-only origin main && bash people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests/s014_recover.sh
```

本次不重编正式 Kernel。脚本编译 S010 原 runner 与修订后的诊断 runner，先做 **20 次 15/17 通道的小对照**，区分 OPP 根、storageShape、设备指针偏移的影响，并收集实际底层错误。

只有原 S010 和 canonical 两条路径在两组输入上均完成执行、且四输出一致，才会自动续跑 **S/R/Q 共 31 例**；否则停止。默认复用已有 custom 包，若包不存在则只预检。需强制只预检，可在命令前设置 `S014_PRECHECK_ONLY=1`。

每次使用独立目录，既有 S013 输入和日志保留。全文 stdout/stderr、JSON 和系统接口头自动归档至：

`tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S014/<run_id>/`

跑完优先提供：

- `precheck-summary.json`、`precheck-results.json`：哪种组合真正执行成功及输入/输出是否一致。
- `previous-custom-findings.json`：从原 S013 中提取的 custom 数值/写回异常；无需先让系统恢复才能利用已有结果。
- 若续跑产生结果：`core/summary.json`、`core/results.json`。

若预检仍全错，runner.log 中将额外保留 `ACL_RECENT_ERROR` 和 CANN warning/error 输出。不能把执行错误或空对照列表算成精度 PASS。
