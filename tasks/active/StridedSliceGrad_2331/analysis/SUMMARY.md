# SUMMARY — StridedSliceGrad_2331

## 机制（定稿摘要）

1. **功能**：把 `dy` 按 StridedSlice 规则散射回 `shape` 尺寸的零张量（TF 语义）。
2. **dtype（本题模板+样例）**：索引 INT32/INT64；值域 FP16/FP32/BF16。
3. **Host 职责**：读 shape/begin/end/strides 常量 + 五 mask → 每维 `begin/stride/size/isShrink`；InferShape 输出 = shape 张量值。
4. **Kernel 基线（G001）**：单核清零 + 标量 scatter；正确优先，性能后续多核/连续拷。
5. **对标**：ops-math arch35 有 NDDMA/SIMT，**不能**直接用于 910B 赛题包。

## P0 / P1 / P2

| 优先级 | 项 |
|--------|----|
| P0 | 云 `-e` 过公开样例；探测矩阵无 ERROR |
| P0 | 平台精度试交（5 公开 + 隐藏总评） |
| P1 | 多核清零与无冲突 scatter；尾轴连续 DataCopy |
| P2 | 融合轴 / 对齐搬移；对标最优 μs |

## 废弃

- 无。勿在无证据时抄 arch35 SIMT API 到 910B。
