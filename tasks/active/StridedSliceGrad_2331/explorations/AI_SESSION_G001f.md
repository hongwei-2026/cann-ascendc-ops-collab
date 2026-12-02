# G001f — Tensor 索引在设备读取：修改前登记

- 日期：2026-12-02（Asia/Shanghai）；Implementer / yuhongming-2026；起点 a3daa76。
- 唯一目标：消除已取栈的 Tensor GetWorkspaceSize Host 非法解引用，保持 Tensor API 和单核正确性基线。
- 围栏：仅本成员本题及本题 tasks；不恢复 ValueDepend，不改其他题，不开 G003。

## 假设 → 可观测证据

用户附件 `9ee4d70b-c9f2-4672-b071-aca18b8147cd/Pasted text.txt` 是诊断输出尾部，开头从中间 throw 栈截入。DIAGNOSTIC_SUMMARY 确认六例都是 -11、最后阶段 GetWorkspaceSize Tensor。首例故障栈明确为自定义 ReadInts<int> → ReadIndexTensor → StridedSliceGradTilingFunc → NnopbaseExecutorTilingAndUpdateBinInfo → 自定义 aclnnStridedSliceGradGetWorkspaceSize。pc 为 ReadInts<int>+180 的 `ldr w2,[x0]`，x0=0x12c0c0015040；源代码正是 Host 对 GetData<T>() 执行 data[i]。输入由真实 runner 分配到设备，故不能将非空指针视为 Host 可读常量。

JSON from_json throw 后程序继续至上述最终 SIGSEGV，不把内部 throw 等同根因。只取得首例的具体故障栈，不扩大成其他五例完全相同的具体栈帧，也不扩大为平台结果。

## 动作与最小范围

1. Host tiling 只读输入/输出形状元数据、dtype 和 mask；不再 GetInputTensor/GetData 或解引用输入值。输出容量取调用者给定 y 形状；传递索引位宽、长度和 mask。
2. 四个原始 Tensor 仍作为 kernel GM 输入，设备按真实 INT32/INT64 读取，再执行原 Normalize 和映射；单核清零/scatter 与同步方式不变。这是 Tensor 路径正确性修复，不是性能路线。
3. InferShape 保留调用者提供且 rank 匹配的完整已知 y 形状；未知形状明确失败，不读取设备值、不伪填 -1。不承诺无已知输出形状的 GE 动态推导。
4. 删除不再需要的值依赖登记，保持生成 Tensor 契约。原解析函数只添加设备可编译注解，不改变切片语义。
5. 单独生成 G001f 七文件候选包；parse 内联在 kernel 头内。旧 G001e 包完整保留，G001f 云精度未验证前不标可提交 PASS。

## 验证、判据与回滚

- 本地：编译实际 kernel 初始化/归一化/映射，CPU AscendC 接口桩以两种索引位宽对拍独立 NumPy；Host 静态/桩检查禁止任何输入值读取；七文件可独立包含且与 workdir 同源。CPU/桩通过不作 NPU PASS。
- 云：新独立工作目录构建，真实 Tensor gate6，随后 smoke/full 设备矩阵；SSG_PROFILE=0。成功需要真实 runner 返回0、guard通过、独立输出对拍通过；GetWorkspaceSize 不崩仅是第一闸。
- 任一编译、设备、guard 或语义失败均归档，不叠加推测补丁；按具体日志修正或回退到 G001e 快照。workspace 16 MiB 先保持，避免同时验证另一假设。
- 新边界：shape 与输出形状一致、选取元素数与 dy 元素数一致后才写 y；空/标量/宽 INT64 与 mask 组合走原矩阵。

## 传输失败后的补登记（不改实现）

- 用户执行固定 c81df42 测试命令，在 `git fetch origin main` 收到 GnuTLS -110；set -e 因此在创建新 worktree、编译和测试之前退出。这不是新算子测试结果。
- 动作：冻结 c81df42，生成只含云端已知6aa8678之后提交的离线Git bundle；verify和list-heads核对前置提交及HEAD，提供SHA256与无GitHub访问的导入/测试命令。bundle仅留本地交付，仓库只推清单、日志和说明。
- 判据：离线导入必须得到完整 c81df42 commit ID，源码仍是该版本；随后真实670例才算设备测试。传输包校验不是精度通过。
- 回滚/边界：不修改CANN、生产Host/Kernel、七文件或用户Git全局配置，不关闭TLS校验，不清理旧云证据；云仍可用6aa8678作为bundle前置对象。

## 2026-12-02 云端结果与下一证据闸

- 固定 c81df42 云构建通过；Tensor 样例 0/240 mismatch；完整真实矩阵 669/670 PASS，唯一 `F_dense_031` 为 RUNTIME_ERROR，profile 被阻断。
- console 已原字节归档；没有具体失败 runner 返回码或 stdout/stderr。探测器源码定义 RUNTIME_ERROR 为子进程非零返回，因此目前只能定位到失败用例，不能判定 ACL 阶段或归因切片组合。
- 从固定源码本地重建的该例为 ordinal 605、f16/i32、rank8 输出，含 negative stride、ellipsis、new_axis。保留为定位线索，必须以云端 case.json 和 runner 日志核对。
- 下一动作只从云 tar 提取 `case.json`、`result.json`、`runner_stdout.log`、`runner_stderr.log`；不叠加猜测补丁。完整670重跑不是当前必要动作；无真实 profile，性能仍关闭。
