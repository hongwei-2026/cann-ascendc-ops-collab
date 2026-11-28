# S020：七文件包编译与原始输出等价验证

> **已于跑次 `20261128T070815Z-14525` 通过。** 本文保留作复现；当前下一步是 `deliverables/SUBMIT_LINKS_S021_R.md` 的人工平台验证，下文“暂不上传”属于验证前的历史阶段。

S019 R已完成145PASS/0FAIL/0ERROR/12PROBE。本轮保持算法，只把同一份R整理成平台要求的七份自包含源码。正式S008继续保留，暂不上传候选。

云端已初始化CANN，原S019构建目录仍在时，复制：

```bash
cd /mnt/workspace/cann-ascendc-ops-collab &&
git pull --ff-only origin main &&
bash people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests/s020_cloud.sh
```

只编译一份七文件工程，执行样例，再将15个小例及大C524289的四输出与原S019 R逐字节对照。不会重做算式试验或覆盖workdir源码。

默认基线为 `samples/build/s019-20261128T063708Z-5103`，可用脚本唯一参数指定其移动后的路径。若原始项目/结果缺失会明确停止，不用假基线替代。

回传末尾 `summary.json` 和 `status.log`，成功闸为 `all_sixteen_byte_identical=true`、无执行/保护区错误。完整日志与候选源码自动归档至本题 `explorations/logs/EXP_S020/<跑次>/`；大C的大bin保留在samples/build用于复查，不推整个构建目录。
