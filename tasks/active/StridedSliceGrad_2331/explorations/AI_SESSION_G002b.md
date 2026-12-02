# G002b 会话卡片 — 数据验证与历史证据核对

- 日期：2026-12-02（Asia/Shanghai）。
- 题名 / 座位 / 角色：StridedSliceGrad_2331 / yuhongming-2026 / Implementer。
- 仓库：`D:/华为算子比赛/StridedSliceGrad_2331_work`；起点 `716e762`，独立 detached HEAD。
- 当前阶段：实现中，平台 RE 尚未取得新执行日志；用户已说明 G001e 已重传。
- 唯一目标：用历史日志与独立输入预言机验证本题运行规律，找出可复现错误，并提取有原始来源的性能时间。
- 允许：`people/yuhongming-2026/StridedSliceGrad_2331/` 与 `tasks/active/StridedSliceGrad_2331/`。
- 禁止：其他座位/题目、无证据改正式 Host/Kernel、恢复 ValueDepend、提前开 G003 性能优化。
- 本次验证 ID：G002b；G001e 只保留原有补丁并做一致性核对。
- 时限：本会话；没有 NPU 数据时明确记录测量缺口，不用 CPU 时间冒充设备时间。

## 实验约定（先于编码）

1. 假设：原 197 例自测只运行参考实现，未对 C++ 代码做独立比较，可能漏过归一化或散射索引错误。
2. 可观测证据：直接编译现有 `NormalizeStridedSlice` 与 Kernel 中实际 `MapDyToY` 函数体；对比原始 NumPy 切片产生的独立坐标序列，报告首个差异、输入和数量。
3. 实验：新增独立探测脚本，先跑已有 197 例，再跑固定种子边界组合；保留逐例 JSON 与完整 stdout/stderr、源码 SHA256、编译命令和返回码。
4. 判据：所有合法输入的输出元素数和坐标序列一致才记 host/map PASS；原 Python golden 另行比较。BF16、CANN 编译、设备访存、ACLNN、微秒性能不由该实验判定。
5. 回滚/暂停：不因本地差异直接改正式代码；不确定的 TF 语义标记待核实，先隔离最小反例并查官方语义或实机对拍。

## 证据边界

- `ssg_probe_matrix.py:205-220` 调用 `reference.impl`，没有实际/期望比较。
- `--prefix A_/D_` 与 `--self-test` 共用 `run_cpu`；云上运行不等于设备验证。
- G001c 的 `sample_e_tail.log` 是单个 IntArray 样例的设备验证；不能外推 G001d/e 的 Tensor 路径。
- G001e 尚未提交的本地文件位于 `D:/sageAttention2 算子开发任务书`；保留来源，不删除或移动原件。

## 首轮数据与最小补丁实验（先于改参考实现）

- `logs/EXP_G002b/cpu_oracle/results.json`：14,421 例，C++ 全部 PASS；Python golden ERROR=1,784（1,776 例预期空切片、8 例非空 new_axis 组合）；进程返回码 1，失败不删除。
- H1：归一化后的负步长起点 `-1` 代表越过头部，但 Python 再次把它解释成尾元素；用 `-dim-1` 保留越界哨兵。最小例 `shape=[1], begin=[-2], end=[-4], strides=[-3], dy.shape=[0]`。
- H1 验证：先运行原 197 + 4,224 个定向边界（`--random 0`），期望 reference ERROR 从 212 降为 0；C++ 仍全绿。否则回滚该补丁。
- H2：`new_axis_mask` 分支不断 squeeze 首个 singleton，会删掉原有 singleton 轴；改为按已知目标切片形状 reshape，只移除 size=1 的插入效果，不重排线性元素。
- H2 验证：再跑相同种子 10,000 个组合 + 全部已有/边界例，期望 14,421 例双方全绿。任一新回归即回滚该补丁。
- 改动仅限 `samples/reference.py` 的 NumPy fallback；正式 Host/Kernel 与 G001e 七文件不变。本地无 TensorFlow，这些结果注明 NumPy 语义，不宣称已验证 TF/设备。
