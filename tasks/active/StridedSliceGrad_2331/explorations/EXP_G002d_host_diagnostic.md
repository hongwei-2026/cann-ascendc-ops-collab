# G002d — Host 崩溃取证工具

修改前假设、观测、判据与回滚登记见 `AI_SESSION_G002d.md`；实际云命令见 `../CLOUD-G002d.md`。

新增 `tests/ssg_diagnose_host.py`，独立标准库脚本。复用 G002c 已成功编译的 runner 和 vendor，逐一展示原六例返回码及 stderr；冻结原 runner/custom 库/生成头/生成源/源快照及 SHA256。首例使用两个独立输入副本，一次记录 loader 的 libs/bindings，一次以 gdb 捕获 throw 栈和最终故障栈。两个重放都只写新目录，每个子进程有界超时。

脚本不修改生产 Host/Kernel，不编译安装算子，不恢复 ValueDepend，不运行性能；所有汇总固定 `precision_passed=false`、`kernel_time_us=null`。诊断返回码与算子状态分别记录。gdb 或其他工具缺失明确写 UNAVAILABLE；没有栈不推测根因。完整 loader 日志保留，控制台绑定摘要仅展示前 120 行。

本地验证 9/9 工具测试通过：六例日志归档及原始字节不变、gdb 缺失、重放返回 0 也不标精度 PASS、原 runner 缺失时保留失败归档、拒绝覆盖目录/归档及嵌入原证据目录、真实子进程 exit7/超时、缺工具，另用本机 g++/gdb 验证同一命令文件确实捕获合成 C++ SIGSEGV 栈。日志见 `logs/EXP_G002d_local/tool_unit_tests.log`。

这些是本地取证工具检查，不是 CANN 或 NPU 验证。云调用栈、实际库绑定和根因仍待执行；下一步只按真实栈帧选择最小修复。

## 第二次云附件后的修订

附件仍是 G002c 重跑，没有提供 G002d 的诊断结果；新 worktree 后缀为 152154，重复使用原 evidence 路径。此前命令固定 150300 不再适合当前 runner。因此 --code 改为可选，默认严格读取 runner CMakeCache 中 OPP_ROOT；显式 --code 与记录冲突时拒绝，记录不足时要求核实后显式指定，不扫描猜选目录。构建记录随归档保留，控制台先打印 RESOLVED_CODE。

当前本地工具测试 13/13，通过新增自动配对、显式冲突、缺记录及未知布局处理；日志为 `logs/EXP_G002d_local_r2/tool_unit_tests.log`。不修改正式实现，仍未得到云调用栈或核 μs。
