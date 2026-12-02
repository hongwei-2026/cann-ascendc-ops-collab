# path-ledger — StridedSliceGrad_2331

| ID | 日期 | 座位 | 类型 | 假设 | 动作 | 时限 | 结果 | 结论 | 备注 |
|----|------|------|------|------|------|------|------|------|------|
| G001 | 2026-12-02 | yuhongming-2026 | 实现 | Host 归一化 mask + 单核清零/scatter 可过样例与多数泛化点 | 落盘 workdir：def/infer/tiling/kernel + 探测矩阵 | 1 会话 | CPU 绿；云编译 PASS；初样例 segfault | **采纳（基线语义）** | EXP_G001 |
| G001b | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 TilingInputsDataDependency / SetDataSize / MTE3_S | 补 tiling 依赖+同步+诊断日志 | 0.5 天 | 仍 GetWorkspaceSize segfault | **部分采纳** | 未根治 |
| G001c | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 ValueDepend；aclnn 应收 aclIntArray | OpDef ValueDepend + sample IntArray | 0.5 天 | 云 `-e` **PASS: y.bin** | **采纳** | 对标 ops-math |
| G002 | 2026-12-02 | yuhongming-2026 | 探测 | 隐藏失败在 mask/负stride/shrink/大尾轴/对齐 | 探测扩到 ≥150（现 197）+ 云 A_/D_ | 1 天 | 云 self-test **197/197 PASS**；A_/D_ 绿；log 由本机从粘贴归档并 push | **采纳（CPU 探测）** | 约定：云贴结果→本地 push；下一闸平台精度 |
| G001c_R | 2026-12-02 | yuhongming-2026 | 平台精度 | G001c+ValueDepend 冻结上传 | 七文件上传 | 1 天 | 点1 Runtime Error / std::bad_alloc | **废弃（包）** | ValueDepend 与平台 Tensor 样例冲突；见 EXP_G001d |
| G001d | 2026-12-02 | yuhongming-2026 | 平台精度 | 去 ValueDepend，aclnn 保持 Tensor 契约即可消 bad_alloc | 改 def；样例回 Tensor；刷新上传包 tiling 内联 parse | 0.5 天 | 待重传 | 进行中 | 不恢复 ValueDepend |
| G003 | 待开 | yuhongming-2026 | 性能 | 精度绿后多核清零/连续尾轴拷 | path-ledger+DEC 后再改 | — | | 禁提前开 | 见 02-perf-gate |

## 废弃清单

- **G001c_R 上传包（含 ValueDepend）**：平台 Tensor 样例 → `std::bad_alloc`；勿再传该版 def。
