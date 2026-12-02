# G002c — 云端设备探测工具会话卡片

- 日期：2026-12-02（Asia/Shanghai）。题名 StridedSliceGrad_2331，Implementer / yuhongming-2026。
- 起点：`d6c5a39`；仓库 `D:/华为算子比赛/StridedSliceGrad_2331_work`。
- 唯一目标：把 G002b 尚未覆盖的真实设备规律写成可复现云端测试，交付完整命令。
- 围栏：仅本成员本题目录与本题 tasks；正式 Host/Kernel、G001e 七文件保持原样。
- 时限：本会话完成工具及本地可做的验证，CANN 编译/设备结果待用户云跑。

## 假设 → 证据 → 验证 → 判据 → 回滚

1. Tensor ACLNN 路径可能仍在 GetWorkspaceSize / execute / sync 阶段失败。用公开输入的 3 值类型×2 索引类型做 gate；日志打印阶段、ACL recent error、实际符号所属库和子进程返回码。gate 失败则记录后续 BLOCKED，不写 PASS。
2. BF16、INT64、标量/空切片、UB 清零边界、new_axis 与原有 singleton、非连续 dy 尚无设备验证。独立 NumPy 原始切片坐标生成 golden，可用时另外以 TensorFlow 对拍；逐例运行实际 ACLNN，比较输出值与尺寸。
3. 标量 scatter 或尾块设备访问可能越界。每个实际输出缓冲前后各加 64B guard，空输出全部实际缓冲都作为 guard；runner 完成后逐字节检查。
4. 输出先填非零字节，防止漏清零被默认零内存掩盖。每例独立进程，超时、崩溃、缺输出、错尺寸、guard 破坏均为失败，完整保留数据和日志。
5. 编译后的生成头必须保持 Tensor 形参；直接按强类型调用，禁止转型成 IntArray。归档生成头、源代码 SHA256、库路径、构建全文。
6. 云端精度全绿后才可选 profiler 采时；只提取带明确单位的 StridedSliceGrad 核耗时，Host wall time 单独标注，不冒充 Kernel μs。

本地验证只验证数据编解码、用例构造、失败判定、C++ 语法和脚本控制流；不能记为 CANN 编译/设备 PASS。若测试工具自身 oracle 有分歧，记录 ORACLE_ERROR，不据此改正式算子。
