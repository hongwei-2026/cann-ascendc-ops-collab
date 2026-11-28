# S013 — 一键补测覆盖缺口

> 2026-11-28：初次云跑系统调用全 ERROR（EXECUTE 361001）。先执行 `CLOUD-S014.md` 的小预检；不要直接重跑本页完整 72 例。修订 runner 的 system 默认使用 canonical 连续张量描述与原分配基址，custom 继续保留保护区。

正式 Host/Kernel 保持 S008 `140dbdf`，本次只运行诊断。

在已初始化 CANN 的 910B 终端，从协作仓根目录执行：

```bash
git pull --ff-only origin main && bash people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests/s013_cloud.sh
```

默认 72 例，依次做 custom/系统 ACLNN 对照。f32 用例另跑“浮点输入先转 f16”的系统调用，两种系统结果分开记录。程序自动生成独立 OPP 搜索目录，不带 vendors；不修改安装目录，不改正式核、不自动提交 Git。

只先跑计数语义、整数归约和真量化陷阱，可追加 `--group S,R,Q`。随后用 `--group E,L,T` 运行其余组；每次生成独立目录，不覆盖先前结果。复现单例可追加如 `--case R_lane_overflow_w32`。

运行开始时显示日志目录：

`tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S013/<run_id>/`

完整构建/执行文本、`audit.json`、`results.json`、`summary.json` 和 `status.log` 自动归档到这里。输入/输出 bin 留在 `samples/build/s013-<run_id>/`，不要把 samples/build 加入 Git。构建失败也归档，失败阶段标在 `status.log`。

结果优先看：

- `S_tail_count*` 的 `sum_prefix_world` 与 `sum_all`：系统是否读取前 W 个 count；额外元素若不合法，接口会明确拒绝。
- `R_lane_overflow_w16/w17/w32`：16 是无整数溢出的对照，17/32 检查提供的旧版 int32 归约机制；系统实际分发未知，必须以运行结果为准。
- `Q_zero_after_q_eps1e-08`：真实量化后零方差，reference invstd=10000。
- `L_*`：非连续输入、高 rank/scalar；不支持的接口调用按 ERROR 保存。
- `custom_system_nonfinite_forks`、`custom_system_over_one_half_step`、`output_initialization_dependent` 和 `memory_changes`：需进一步调查的分叉。

`PROBE_FINISHED` 只表示探测程序结束。系统 int64 的既有 161002 拒绝单列，其他执行失败也保留，不计精度 PASS。细微数值差异、特殊值和接口拒绝都不直接等同于平台 WA 根因。

运行完成后，提供本次日志目录中的 `summary.json`、`results.json` 和 `status.log` 即可继续分析；原始日志已在同目录，无需复制整个 build。若中断、没有 summary，也保留已写出的 results 和 runner.log。
