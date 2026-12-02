# SUMMARY — StridedSliceGrad_2331

## 最新：G001f 云构建通过；670例中一例 Runtime Error 待取明细

- 六入口的原始返回码均 -11，最后阶段均 GetWorkspaceSize；首例最终栈明确位于自定义 ReadInts<int> 的 `ldr w2,[x0]`，x0=设备输入地址0x12c0c0015040。API/tiling来自对应152154构建，前面的内部JSON throw不能当最终根因。
- G001f 改为 Host 仅形状/属性，设备读取原始 INT32/INT64 Tensor 并执行原 Normalize，保持单核清零/scatter和Tensor契约。原算法函数体哈希逐一核对未变，只有设备注解及参数装载位置变化。
- 实际 kernel 头在 CPU API 桩下对拍15,091例，无映射差异；15,080例全部坐标、11例抽65坐标；15,054例另执行小规模CPU清零/scatter/guard。32项本地工具测试通过，其中5项针对G001f。均不替代 CANN/NPU 精度。
- G001f 首轮云验证已完成；最新 669/670 与唯一失败诊断见下节。新七文件候选与旧G001e分存；无已知输出形状的GE动态推导不在本候选支持范围，平台结果仍待实测。

## 2026-12-02 G001f 云精度结果

- 固定提交 `c81df42c4c1fd41eb023ef220cff57a4336c16e9` 在 CANN 9.1.0 / ascend910b / GCC 9.4.0 云机构建成功；旧 Tensor 样例输出 `mismatched=0/240`。
- 真实 Tensor ACLNN 矩阵已完整执行 670 例，669 PASS、1 RUNTIME_ERROR：`F_dense_031`；独立 oracle 为 `numpy_raw_index`，精度标记 false，profile 被阻断，未获得 kernel μs。
- `RUNTIME_ERROR` 在探测器里表示 runner 返回非零；本次粘贴没有 `result.json` 或 runner stdout/stderr，因此尚不能判定失败阶段或根因。固定源码本地重建该用例为 f16/i32、rank8 输出并含 negative stride、ellipsis、new_axis 的组合；云端原始 case.json 尚待从 EVIDENCE_ARCHIVE 提取。
- 下一步只提取失败 case 的 `case.json`、`result.json`、`runner_stdout.log`、`runner_stderr.log`，再决定最小代码修复或针对性复现。G001f 尚未精度全绿，G003/perf 继续关闭。

## 2026-12-02 真实云结果补充（G002c / G002d）

- 6aa8678：CANN 9.1.0 正式构建和真实 Tensor runner 编译成功；旧样例 GetWorkspaceSize SIGSEGV；6 个公开 dtype/index 入口 RUNTIME_ERROR，132 BLOCKED。后者未执行，不能作语义通过或失败判断。
- G001e 在该云构建未打通 Tensor 路径；平台重传结果仍待归档。六例具体信号/阶段、库绑定和栈尚未回传，不能凭汇总推根因。
- 下一闸 CLOUD-G002d 复用原失败现场取证；不修改正式 Host/Kernel，不恢复 ValueDepend，不开性能。仍无本实现真实核 μs。
- 后续附件是相同 6aa8678 的第二次 G002c 重跑（目录 152154），汇总相同，没有诊断栈。G002d 改从 runner 构建记录自动配对 vendor，避免使用首轮固定目录；本地工具测试扩为 13/13，仍不代表设备通过。

## 2026-12-02 证据补充（G002b）

- 原 197 例与 A_/D_ 都只调用 Python 参考函数，不是 C++ 或设备矩阵；G001c 只有单个 IntArray 样例设备 PASS。
- 新增直接编译正式 C++ Normalize、tiling 打包片段、MapDyToY 的独立对拍：14,421 例无差异（大例抽坐标，细节见 EXP_G002b_cpp_oracle）。
- NumPy golden 两类已复现错误：负步长空切片、new_axis 与原生 singleton 混合；修后相同 14,421 例全绿。
- 平台 Tensor 路径仍待 G001e 新结果；InferShape/workspace 根因未证实。没有本实现的 NPU μs，性能阶段仍关闭。

## 机制（定稿摘要）

1. **功能**：把 `dy` 按 StridedSlice 规则散射回 `shape` 尺寸的零张量（TF 语义）。
2. **dtype（本题模板+样例）**：索引 INT32/INT64；值域 FP16/FP32/BF16。
3. **Host 职责（G001f 候选）**：只读取输入/输出形状元数据、索引位宽和五 mask；InferShape 保留调用者给定的完整已知输出形状。不得解引用设备Tensor值。
4. **Kernel 基线（G001f 候选）**：按位宽读取原始四个索引Tensor，原Normalize与MapDyToY，再单核清零+标量scatter；正确性修复，未开性能。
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
