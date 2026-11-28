# S017：复用已有二进制的一键诊断

D 的平台试交已失败，先停止使用。正式 workdir 仍是 S008 `140dbdf`。本轮保留输入/输出量化，不编译、不安装、不修改正式核、不交平台。

云端仍在同一仓库并已初始化 CANN 时，整段复制：

```bash
cd /mnt/workspace/cann-ascendc-ops-collab &&
git pull --ff-only origin main &&
bash people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests/s017_cloud.sh
```

默认复用 `samples/build/s015-20261128T043923Z-1743`。若它被移动，可把实际S015根目录作为脚本唯一参数；必须包含原 `projects/manifest.json`、`records/results.json`、`records/variants`、`tools/A_qin_qout_runner` 和 `tools/C_qin_nativeout_runner`。缺失会报错，不自动重建。

本轮先读旧结果，再做10次小输入调用（公开样例A/C各1次、15通道四组A/C各1次）。日志、JSON和小bin自动归档到本题 `explorations/logs/EXP_S017/<新跑次>/`，失败全文也保留，不提交旧 `samples/build` 大目录。

回传 `summary.json`、`existing-audit.json`、`capture-results.json`、`status.log`；若有错误，附对应runner日志。文件中的数值超差是诊断证据，不表示平台通过。正式S008隐藏WA依旧未解。
