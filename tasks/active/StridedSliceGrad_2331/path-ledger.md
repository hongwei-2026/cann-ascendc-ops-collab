# path-ledger — StridedSliceGrad_2331

| ID | 日期 | 座位 | 类型 | 假设 | 动作 | 时限 | 结果 | 结论 | 备注 |
|----|------|------|------|------|------|------|------|------|------|
| G001 | 2026-12-02 | yuhongming-2026 | 实现 | Host 归一化 mask + 单核清零/scatter 可过样例与多数泛化点 | 落盘 workdir：def/infer/tiling/kernel + 探测矩阵 | 1 会话 | CPU 绿；云编译 PASS；初样例 segfault | **采纳（基线语义）** | EXP_G001 |
| G001b | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 TilingInputsDataDependency / SetDataSize / MTE3_S | 补 tiling 依赖+同步+诊断日志 | 0.5 天 | 仍 GetWorkspaceSize segfault | **部分采纳** | 未根治 |
| G001c | 2026-12-02 | yuhongming-2026 | 修冒烟 | 缺 ValueDepend；aclnn 应收 aclIntArray | OpDef ValueDepend + sample IntArray | 0.5 天 | 云 `-e` **PASS: y.bin** | **采纳** | 对标 ops-math |
| G002 | 2026-12-02 | yuhongming-2026 | 探测 | 隐藏失败在 mask/负stride/shrink/大尾轴/对齐 | 探测扩到 ≥150（现 197）+ 云 A_/D_ | 1 天 | 云 self-test **197/197 PASS**；A_/D_ 绿；log 由本机从粘贴归档并 push | **采纳（CPU 探测）** | 约定：云贴结果→本地 push；下一闸平台精度 |
| G001c_R | 2026-12-02 | yuhongming-2026 | 平台精度 | G001c+ValueDepend 冻结上传 | 七文件上传 | 1 天 | 点1 Runtime Error / std::bad_alloc | **废弃（包）** | ValueDepend 与平台 Tensor 样例冲突；见 EXP_G001d |
| G001d | 2026-12-02 | yuhongming-2026 | 平台精度 | 去 ValueDepend，aclnn 保持 Tensor 契约即可消 bad_alloc | 改 def；样例回 Tensor；刷新上传包 | 0.5 天 | 重传后仍点1 RE | **部分采纳** | 消 ValueDepend 错配；RE 仍在 |
| G001e | 2026-12-02 | yuhongming-2026 | 平台精度 | InferShape 填 -1 致 ACLNN bad_alloc；依赖面过大 | InferShape 禁 -1、仅依赖 shape；workspace 16MB | 0.5 天 | 平台重传结果待归档；本地包 26/26；6aa8678 云 Tensor 样例仍 GetWorkspaceSize SIGSEGV | 当前补丁未消云崩溃；根因假设未证实 | EXP_G001e / EXP_G002b / EXP_G002c_cloud_20261202 |
| G001f | 2026-12-02 | yuhongming-2026 | Tensor Host 修复 | 首例取栈证实 Host ReadInts<int> 对设备输入数据执行 ldr 导致 SIGSEGV | Host仅元数据、设备读索引；保留Tensor ABI与单核scatter | 本会话补丁与本地验证 | c81df42云构建、旧Tensor样例0/240 mismatch；真实670例669 PASS、F_dense_031 RUNTIME_ERROR；profile阻断 | 修复候选仍未全绿；具体runtime根因待失败例case/result/stdout/stderr；性能未开 | EXP_G001f / CLOUD-G001f / CLOUD-G001f-FAILURE-DIAG |
| G001f_p | 2026-12-02 | yuhongming-2026 | 探针纠偏 | F_dense_031 stderr=`invalid config vector rank`：runner `count>8` 误杀 dy rank=9 | runner ReadVector 上限改 25；云单例+全量复测 | 0.5 天 | 全量 **670/670 PASS**；`precision_passed=true` | **采纳（探针）** | 正式 Host/Kernel 未改；归档 EXP_G001f_full_20261202_175817；待合入 tip+平台 |
| G001f_plat | 待开 | yuhongming-2026 | 平台精度 | G001f 七文件在平台 Tensor 样例下可过公开点 | 上传 `G001f_PLATFORM_UPLOAD`；回传总评+log | 1 天 | | 待跑 | 禁 ValueDepend；不开 G003 |
| G002b | 2026-12-02 | yuhongming-2026 | 独立探测 | 旧 197 例只执行 Python golden，不能证实 C++ Host/Kernel 语义 | 编译现有归一化与实际 MapDyToY 函数体，对比原始 NumPy 索引；修 golden 两个已复现错误 | 本会话 | C++ 14,421 例无差异；golden ERROR 1,784→0；旧 self-test 197/197；NPU μs 未取到 | 采纳（CPU 对拍与 golden 修复）；设备/平台待测 | EXP_G002b_cpp_oracle；修前失败全文保留 |
| G002c | 2026-12-02 | yuhongming-2026 | 云设备探测工具 | CPU 映射对拍未覆盖 Tensor ACLNN、真实 dtype、空/标量、GM 边界与连续性 | 新增真实 ACLNN runner、独立 golden、逐例隔离、guard 与完整日志；精度绿后可选 msprof 采时 | 本会话交付代码/命令 | 670 例本地准备、14 工具测试通过；6aa8678 两轮 CANN/runner 编译 PASS；每轮 smoke 6 RUNTIME_ERROR / 132 BLOCKED | 真实 Tensor 入口未通；未取得设备精度或核时间 | EXP_G002c_cloud_20261202；两轮原文分存；云 evidence 路径已复用 |
| G002d | 2026-12-02 | yuhongming-2026 | Host 崩溃取证 | 需用调用栈/绑定证据区分库冲突与 Host 内部错误 | 自动配对；取六例结果、库与 gdb 栈 | 本会话工具交付 | 六例 GetWorkspaceSize / -11；首例自定义 ReadInts<int> 的 ldr 读取设备地址 SIGSEGV；诊断尾部已归档 | 取栈完成，首例故障点已定位；转 G001f | EXP_G002d_cloud_Q6gv9D；完整tar仍在云端 |
| G003 | 待开 | yuhongming-2026 | 性能 | 精度绿后多核清零/连续尾轴拷 | path-ledger+DEC 后再改 | — | | 禁提前开 | 见 02-perf-gate |

## 废弃清单

- **G001c_R 上传包（含 ValueDepend）**：平台 Tensor 样例 → `std::bad_alloc`；勿再传该版 def。
