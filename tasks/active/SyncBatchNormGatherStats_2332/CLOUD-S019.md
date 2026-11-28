# S019：混合精度与momentum属性对照

S018已在四组15通道上将invstd超差7→0，variance仍8处。S019按真实NumPy混合精度计算，并对照两种明确的momentum解释。正式S008不改，不交平台。

云端已初始化CANN时，整段执行：

```bash
cd /mnt/workspace/cann-ascendc-ops-collab &&
git pull --ff-only origin main &&
bash people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests/s019_cloud.sh
```

脚本会：先主机差分验证，再编译两份独立副本；各15个小输入核对混合精度、属性解释及碰撞。小例过闸后自动跑原157例，包含C=524289。失败停止并保存完整日志；不做性能测试。

两个策略：F使用真实API float32值提升到double；R使用能回转到同一float32的最短十进制。R是诊断假说，**不等于恢复任意原Python数值**。碰撞例会明确显示同一个API属性可能对应两个不同reference。

回传最后结果及 `status.log`，最好附两份 `probes/*/summary.json` 和 `matrix/summary.json`。归档目录是本题 `explorations/logs/EXP_S019/<跑次>/`；含完整编译/执行日志、小输入bin和源码快照，不拷贝矩阵的大bin或整个samples/build。
