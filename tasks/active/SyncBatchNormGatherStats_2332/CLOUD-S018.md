# S018：精确除法/开方隔离实验

S017已定位：15通道的invstd在最终量化之前差1–2个fp32 ULP；new_variance另有reference fp64表达式差异。本轮只验证前者，正式S008不改，不交平台。

云端已初始化CANN、仍保留本次S017日志时，复制：

```bash
cd /mnt/workspace/cann-ascendc-ops-collab &&
git pull --ff-only origin main &&
bash people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests/s018_cloud.sh
```

脚本先核对S017保存的输入/输出，主机差分验证整数IEEE实现，再编译一份独立诊断工程。共7个小输入设备调用：真实样例、15通道四组、两个量化陷阱；输出仍保留half量化。日志和小输入/输出自动完整归档至 `explorations/logs/EXP_S018/<跑次>/`，包括编译失败。

默认S017基线为云端 `tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S017/20261128T055554Z-1177/audit`，若移动可作为脚本唯一参数传入。

回传末尾结果、`summary.json`和`status.log`。若编译失败，回传完整报错段。不要上传这个诊断副本到平台；variance差异还未解决。
