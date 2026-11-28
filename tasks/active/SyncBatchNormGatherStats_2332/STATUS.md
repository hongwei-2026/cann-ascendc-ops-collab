# 状态 — SyncBatchNormGatherStats_2332

| 项 | 内容 |
|----|------|
| 状态 | **`实现中`（S018消除15通道invstd误差；S019混合精度与属性对照待云测）** |
| Owner / 座位 | yuhongming-2026 |
| 更新日期 | 2026-11-28 |
| tip | Kernel **`140dbdf`**（正式提交未改） |
| 云测 | S018：7次设备调用无执行/保护区错误；样例及量化陷阱全0；四组compact从0/7/0/8变为0/0/0/8 |
| 平台 | 用户反馈 D：**公开点1 WA / 83.33%**；点2–5 **Skipped**；45 个隐藏点未知 |
| 提交 | **停用 D**；正式 workdir 七文件仍与 S008 一致，恢复入口 `deliverables/SUBMIT_LINKS_S008.md`；S008 隐藏 WA 尚未修复 |
| 下一闸 | S019：按真实NumPy混合精度重现EMA，对照API float32与最短十进制属性解释；30次小调用过闸后回归157例；不交平台 |
| 交接 | `explorations/EXP_S018.md` 记录云成功；`explorations/EXP_S019.md` / `CLOUD-S019.md` 记录新实验及属性局限 |

## 一句话

S018已在四组15通道上证明精确Div/Sqrt可将invstd的7处误差清零。variance仍8处；新查明reference在NumPy 1.x下是旧项fp32、新项/最终相加fp64，而不是整式double。momentum原Python值在API float32属性中还会丢信息，因此S019只做两种明确属性解释的隔离对照，不将最短十进制策略冒充通用还原，不改正式S008、不宣告平台修复。
