# G002d — Tensor GetWorkspaceSize 崩溃取证会话卡片

- 日期：2026-12-02（Asia/Shanghai）；StridedSliceGrad_2331；Implementer / yuhongming-2026。
- 起点：`6aa8678`，本地 detached worktree `D:/华为算子比赛/StridedSliceGrad_2331_work`。
- 唯一目标：归档 G002c 真实云失败，补足定位 Tensor ACLNN Host 崩溃所需的调用栈和库绑定证据。
- 围栏：只改本成员本题目录及本题 tasks；正式 Host/Kernel 与 G001e 七文件冻结；不开 G003。
- 原始输入：用户粘贴附件 `2e3adb9b-863a-4372-ac48-fd8aa0e4f60a/Pasted text.txt`。

## 修改前登记：假设 → 证据 → 验证 → 判据 → 回滚

1. **已知事实**：真实 CANN 9.1.0 构建、六个 binary、安装及新 Tensor runner 编译成功；旧样例在 GetWorkspaceSize 后 SIGSEGV；真实矩阵 6 RUNTIME_ERROR / 132 BLOCKED。粘贴未含六例 stderr/信号和实际符号库路径，不能认定六例同因。
2. **待区分假设**：运行时符号/注册库冲突，或自定义 Host 常量、推导/tiling 路径内部出错。现有汇总不能选定其中任何一项，不据此修正式代码。
3. **动作**：新增标准库 Python 取证脚本，读取原有六例完整结果与 stderr、生成头和生成源；记录 runner / 库 SHA256、ldd/readelf、动态符号；复制首例到新目录后复用原 runner 做一次 loader 日志和一次有界 gdb backtrace。无 gdb 时明确记录不可用，不安装工具、不写 PASS。
4. **验证命令**：见 `CLOUD-G002d.md`。本地用合成失败目录及假 runner 验证信号/超时、日志、归档、原证据不变；本地工具通过不能写成 NPU 通过。
5. **成功判据**：得到具体库绑定与故障栈帧，或明确记录缺失工具/不可复现；`precision_passed` 始终为 false，诊断完成与算子精度分开。若重新运行成功，只说明环境下首例行为改变，仍需完整矩阵。
6. **回滚条件**：不修改生产实现；取证工具异常则保留新输出和原失败，修工具后再取证。拒绝覆盖证据目录、归档和原始 case；每次重放使用独立副本。

时限：本会话交付代码、适当本地工具验证和最短云命令；设备栈待用户实际云跑后归档。

## 修改前补登记：第二次 G002c 重跑后的现场配对

- 新附件 `e632e591-7d90-4ec9-91f6-2868b067ae01/Pasted text.txt` 仍为 HEAD=6aa8678 的 G002c 重跑；实际 worktree 为 `ssg2331_g002c_20261202_152154`。结果仍为 6 RUNTIME_ERROR / 132 BLOCKED，没有 ORIGINAL_GATE/LOADER_BINDINGS/GDB_BACKTRACE/DIAGNOSTIC_ARCHIVE。
- 假设与证据：前条命令固定 150300，而 `/tmp/ssg2331_G002c_live/runner_build` 已由 152154 构建重建。手选旧目录可能使 runner 与 vendor 不配套；不能据此判断算子根因。
- 动作：让 --code 可选，默认读取原 runner 的 CMakeCache 中 OPP_ROOT，严格验证 vendor 目录结构；显式 --code 若与该记录冲突则拒绝执行。输出并归档解析来源和 CMakeCache，命令删除固定时间戳路径。
- 验证与成败：本地测试自动解析、错误格式/缺记录、显式目录冲突及不提供 --code 的完整合成取证；必须保留原证据字节，且不允许误写精度 PASS。云端必须出现 RESOLVED_CODE 并与当前 runner 构建记录一致，才继续重放。
- 回滚：配对记录缺失时明确报错，可用核实后的 --code；不扫描猜选“最新目录”，不修改生产实现或旧失败现场。
