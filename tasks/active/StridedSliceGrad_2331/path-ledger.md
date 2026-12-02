# path-ledger — StridedSliceGrad_2331

| ID | 日期 | 座位 | 类型 | 假设 | 动作 | 时限 | 结果 | 结论 | 备注 |
|----|------|------|------|------|------|------|------|------|------|
| G001 | 2026-12-02 | yuhongming-2026 | 实现 | Host 归一化 mask + 单核清零/scatter 可过样例与多数泛化点 | 落盘 workdir：def/infer/tiling/kernel + 探测矩阵 | 1 会话 | CPU 绿；云编译 PASS；初样例 segfault | **采纳（基线语义）** | EXP_G001 |
| G001b | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 TilingInputsDataDependency / SetDataSize / MTE3_S | 补 tiling 依赖+同步+诊断日志 | 0.5 天 | 仍 GetWorkspaceSize segfault | **部分采纳** | 未根治 |
| G001c | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 ValueDepend；aclnn 应收 aclIntArray | OpDef ValueDepend + sample IntArray | 0.5 天 | 云 `-e` **PASS: y.bin** | **采纳** | 对标 ops-math |
| G002 | 2026-12-02 | yuhongming-2026 | 探测 | 隐藏失败在 mask/负stride/shrink/大尾轴/对齐 | 探测扩到 ≥150（现 197）+ 云 A_/D_ | 1 天 | 云 self-test **197/197 PASS**；A_/D_ 绿；log 由本机从粘贴归档并 push | **采纳（CPU 探测）** | 约定：云贴结果→本地 push；下一闸平台精度 |
| G001c_R | 2026-12-02 | yuhongming-2026 | 平台精度 | G001c+ValueDepend 冻结上传 | 七文件上传 | 1 天 | 点1 Runtime Error / std::bad_alloc | **废弃（包）** | ValueDepend 与平台 Tensor 样例冲突；见 EXP_G001d |
| G001d | 2026-12-02 | yuhongming-2026 | 平台精度 | 去 ValueDepend，aclnn 保持 Tensor 契约即可消 bad_alloc | 改 def；样例回 Tensor；刷新上传包 | 0.5 天 | 重传后仍点1 RE | **部分采纳** | 消 ValueDepend 错配；RE 仍在 |
| G001e | 2026-12-02 | yuhongming-2026 | 平台精度 | InferShape 填 -1 致 ACLNN bad_alloc；依赖面过大 | InferShape 禁 -1、仅依赖 shape；workspace 16MB | 0.5 天 | 用户已重传，结果待归档；本地包 26/26 静态核对 | 进行中（根因假设未证实） | EXP_G001e / EXP_G002b |
| G002b | 2026-12-02 | yuhongming-2026 | 独立探测 | 旧 197 例只执行 Python golden，不能证实 C++ Host/Kernel 语义 | 编译现有归一化与实际 MapDyToY 函数体，对比原始 NumPy 索引；修 golden 两个已复现错误 | 本会话 | C++ 14,421 例无差异；golden ERROR 1,784→0；旧 self-test 197/197；NPU μs 未取到 | 采纳（CPU 对拍与 golden 修复）；设备/平台待测 | EXP_G002b_cpp_oracle；修前失败全文保留 |
| G002c | 2026-12-02 | yuhongming-2026 | 云设备探测工具 | CPU 映射对拍未覆盖 Tensor ACLNN、真实 dtype、空/标量、GM 边界与连续性 | 新增真实 ACLNN runner、独立 golden、逐例隔离、guard 与完整日志；精度绿后可选 msprof 采时 | 本会话交付代码/命令 | 670 例 PREPARED_NO_DEVICE；14 项工具测试通过；云设备未测 | 工具就绪待云跑；不改正式 Host/Kernel，不开 G003 | EXP_G002c / CLOUD-G002c |
| G003 | 待开 | yuhongming-2026 | 性能 | 精度绿后多核清零/连续尾轴拷 | path-ledger+DEC 后再改 | — | | 禁提前开 | 见 02-perf-gate |

## 废弃清单

- **G001c_R 上传包（含 ValueDepend）**：平台 Tensor 样例 → `std::bad_alloc`；勿再传该版 def。
