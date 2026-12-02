# path-ledger — StridedSliceGrad_2331

| ID | 日期 | 座位 | 类型 | 假设 | 动作 | 时限 | 结果 | 结论 | 备注 |
|----|------|------|------|------|------|------|------|------|------|
| G001 | 2026-12-02 | yuhongming-2026 | 实现 | Host 归一化 mask + 单核清零/scatter 可过样例与多数泛化点 | 落盘 workdir：def/infer/tiling/kernel + 探测矩阵 | 1 会话 | CPU 绿；云编译 PASS；初样例 segfault | **采纳（基线语义）** | EXP_G001 |
| G001b | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 TilingInputsDataDependency / SetDataSize / MTE3_S | 补 tiling 依赖+同步+诊断日志 | 0.5 天 | 仍 GetWorkspaceSize segfault | **部分采纳** | 未根治 |
| G001c | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 ValueDepend；aclnn 应收 aclIntArray | OpDef ValueDepend + sample IntArray | 0.5 天 | 云 `-e` **PASS: y.bin** | **采纳** | 对标 ops-math |
| G002 | 2026-12-02 | yuhongming-2026 | 探测 | 隐藏失败在 mask/负stride/shrink/大尾轴/对齐 | 探测扩到 ≥150（现 197）+ 云 A_/D_ | 1 天 | 云 self-test **197/197 PASS**；A_/D_ 绿；log 由本机从粘贴归档并 push | **采纳（CPU 探测）** | 约定：云贴结果→本地 push；下一闸平台精度 |
| G001c_R | 2026-12-02 | yuhongming-2026 | 平台精度 | G001c 语义冻结上传可过公开+隐藏总评 | 冻结 `deliverables/G001c_R_PLATFORM_UPLOAD`（含 parse.h） | 1 天 | 待人上传 | 进行中 | 见 SUBMIT_LINKS_G001c_R；禁性能 |
| G003 | 待开 | yuhongming-2026 | 性能 | 精度绿后多核清零/连续尾轴拷 | path-ledger+DEC 后再改 | — | | 禁提前开 | 见 02-perf-gate |

## 废弃清单

（空）
