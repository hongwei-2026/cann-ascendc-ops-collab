# EXP_S017 — 保留量化，复用 A/C 定位舍入边界

2026-11-28，座位 yuhongming-2026。S016 的 D 平台首点退化，停止 D 路线。只在本题两个允许目录内增加诊断和记录，正式七文件仍为 S008 `140dbdf`，不开性能。

## 假设与范围

系统原生 f32 对齐不足以满足平台；仍需在输入和输出量化均保留的 S008 内排查。旧的 15 通道复现已有 invstd / new_variance 相邻 half 差异，不能在没有平台依据时把它们一概排除。

S015 的 C 保留输入量化、仅输出原始 f32，适合与 A 和 reference 联合取证。不改任何正式源码，也不重新编译四套核。

## 方法

- 调用真实 `samples/sample.py::generate()`，记录 seed42/C6 样例的 A/B/C/D CPU 指纹。它不是平台点1的同一输入证据，不把83.33%硬映射为5/6。
- 读取旧 S015 `records/results.json` 中已存在的 `vs_reference` / `vs_cpu_candidate` / `vs_system_native`；之前的控制台摘要只聚合系统 native，不能代替这些数据。
- 核对旧 A/C 输入字节和输出 SHA256；仅 f32 的 C 当作原始 f32 输出。A 对 reference、A 对 q16(C)、q16(C) 对 reference、C 对 reference 原始值和 fp32 算术模型分别记录。
- W>1 / count多元素不套用原 reference。该 reference 使用 reshape(-1) 和 count首元，只在 W1/单count时作为判据；其他例仅记录带标签的 fp32 数学模型。
- 复用 S015 已编译 A/C，运行真实6通道样例及原15通道的四组 dtype/count，合计10次设备调用。half输入送 C 前精确提升为float，核查量化输入值不变；必须逐输出先检查 A 与 q16(C) 的一致性，不能无条件把模板差异归因于 Cast。
- 记录原始值及 f32 位、相邻 half 中点、两侧距离。C 的 invstd 仍包含原有标量特殊值修补，特殊值类差单列；A/C 不同本身不证明最终 Cast 有错。
- 使用 original OPP（S014 已证可执行），每组独立加载对应自定义库并核对来源。旧二进制缺失时明确报错，不自动重建。

工具：`workdir/code/tests/s017_audit_existing.py` / `s017_cloud.sh`。一键入口见 `../CLOUD-S017.md`。

## 本地验证和当前状态

CPU 样例指纹：A四输出超差0/0/0/0；B为2/2/1/0；C为5/0/3/3；D为3/0/4/4。只用于量化回归闸，**不是设备/平台PASS**。

脚本自检覆盖原始reference镜像与原reference最终输出一致、真实样例、故意注入误差、15通道四组、half中点、旧输出文件损坏拒绝。Python和Bash语法检查通过，正式七源码核对一致，证据见 `logs/EXP_S017/local/`。真实云数据审计及10次捕获待用户运行；尚未产生新的修复候选。

## 下一闸

从 `existing-audit.json`、`capture-results.json` 的逐输出结果判断：A与q16(C)若相同且都偏离reference，优先查量化前计算；若不同，先查模板/特殊值修补/写回差异。任何拟议修复须先过已知公开样例与15通道复现，再扩大回归；不再仅凭系统native改善直接建议平台提交。
