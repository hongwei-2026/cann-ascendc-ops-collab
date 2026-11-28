# 状态 — SyncBatchNormGatherStats_2332

| 项 | 内容 |
|----|------|
| 状态 | **`实现中`（D已停用；S017定位舍入前误差；S018隔离Div/Sqrt）** |
| Owner / 座位 | yuhongming-2026 |
| 更新日期 | 2026-11-28 |
| tip | Kernel **`140dbdf`**（正式提交未改） |
| 云测 | S017：26例审计，10次小输入调用无执行/保护区错误；样例四输出0超差；四组15通道仍0/7/0/8且A=q16(C)逐值一致 |
| 平台 | 用户反馈 D：**公开点1 WA / 83.33%**；点2–5 **Skipped**；45 个隐藏点未知 |
| 提交 | **停用 D**；正式 workdir 七文件仍与 S008 一致，恢复入口 `deliverables/SUBMIT_LINKS_S008.md`；S008 隐藏 WA 尚未修复 |
| 下一闸 | S018独立副本精确Div/Sqrt：先云编译、真实样例、15通道四组及量化陷阱；只裁决invstd，variance的fp64表达式差异另记；不交平台 |
| 交接 | `explorations/EXP_S017.md` 记录位级证据；`CLOUD-S018.md` 为下一轮命令 |

## 一句话

正式源码一直保留S008。S017证实最终量化在本组与NumPy一致，但invstd舍入前1–2个fp32 ULP可跨过half中点；new_variance原始值与fp32算术模型逐位一致，差在reference的fp64表达式。因此继续保留量化，S018只验证精确除法/开方，不把其当作完整平台修复，也不再以系统native改善单独决定提交。
