# path-ledger — StridedSliceGrad_2331

| ID | 日期 | 座位 | 类型 | 假设 | 动作 | 时限 | 结果 | 结论 | 备注 |
|----|------|------|------|------|------|------|------|------|------|
| G001 | 2026-12-02 | yuhongming-2026 | 实现 | Host 归一化 mask + 单核清零/scatter 可过样例与多数泛化点 | 落盘 workdir：def/infer/tiling/kernel + 71 例探测矩阵 | 1 会话 | CPU reference 71 PASS；云编译 PASS；样例 segfault | **采纳（基线语义）**；云冒烟未绿 | 见 EXP_G001 |
| G001b | 2026-12-02 | yuhongming-2026 | 修精度/冒烟 | 缺 TilingInputsDataDependency / SetDataSize / MTE3_S → 样例 segfault | 补 tiling 依赖+SetDataSize；kernel 同步；sample 诊断日志 | 0.5 天 | 仍在 GetWorkspaceSize segfault | **部分采纳**；根因未消 | 见 EXP_G001 |
| G001c | 2026-12-02 | yuhongming-2026 | 修精度/冒烟 | shape/begin/end/strides 缺 ValueDepend；aclnn 应以 aclIntArray 传 Host 常量，传 aclTensor 会在 GetWorkspaceSize 崩 | OpDef ValueDepend(OPTIONAL)；sample 改 aclCreateIntArray | 0.5 天 | 待云复跑 | 进行中 | 对标 ops-math def；语义不变 |
| G002 | 待开 | yuhongming-2026 | 探测 | 隐藏失败在 mask/负stride/shrink/大尾轴 | 云跑 ssg_probe_matrix A_/C_/D_ | 1 天 | | 等样例绿 | |

## 废弃清单

（空）
