# G002c — 云探测工具交付

2026-12-02，yuhongming-2026。假设、证据和回滚条件已先写入 AI_SESSION_G002c，运行命令及覆盖细节见 `../CLOUD-G002c.md`。

## 本次代码

- `tests/npu_runner/`：独立 CMake 目标和真实 Tensor ACLNN runner，按生成头强类型调用，不使用 IntArray；阶段日志、实际符号库来源、输入未修改和输出 guard 检查。
- `tests/ssg_cloud_probe.py`：670 例独立数据与 oracle，逐例独立进程、超时、错误码、严格输出判定、失败止损和完整日志。
- `tests/ssg_collect_profile.py`：仅本轮设备精度全绿后使用 msprof，保存带明确单位的真实核任务时间，不以 Host wall time 替代。
- `tests/run_ssg_cloud_probe.sh`：构建、样例、runner、矩阵、可选 profiler，一次命令自动打包证据；原云目录有未推提交时使用独立 worktree，不丢历史。
- `tests/test_ssg_cloud_probe.py`：仅本地工具验证，无 NPU 模拟结果混入真实设备报告。

## 本地已得到的数据

- 初版 658 例全部准备成功；随后补入 12 个真正超出 INT32 范围的 INT64 用例，总数 670。
- 最终 670/670 生成成功，全部为 PREPARED_NO_DEVICE，precision_passed=false。
- 14 个工具测试通过；实际 C++ 程序只使用 stub 头做语法检查，没有链接 CANN。
- BF16 编码已用已知位模式测试 RNE、正负零、Inf/NaN；非连续 dy 物理 stride 和 padding 已核对。
- 失败判定测试验证了缺输出、错字节数、错值、返回码 0 但无完成标记、加载错库、超时和信号均不会成为 PASS；gate 失败后停止后续设备尝试。
- 正式 `op_host/`、`op_kernel/` 和 G001e 上传七文件没有本次新增修改。

本地日志位于 `logs/EXP_G002c_local/`，最终证据以 `tool_unit_tests_final.log`、`prepare_full_670.log`、`local_preparation_summary_670.json` 为准；初版结果保留。

## 待云验证与止损

当前尚无本工具的真实 CANN 构建/设备结果，不能记 NPU PASS，也不能给出 μs 数字。按 CLOUD-G002c 的一段命令执行并回传末尾打印的完整 tar.gz。前六例暴露接口故障时，保留全文并据日志定位，不恢复 ValueDepend，不打开 G003。

## 后续真实云反馈（2026-12-02）

已收到 HEAD=6aa8678 的首次实际云输出；原上段是工具交付时状态。真实 CANN 和 runner 构建通过，6 RUNTIME_ERROR / 132 BLOCKED，无核耗时。原文、局限见 `EXP_G002c_cloud_20261202.md`，下一步 `../CLOUD-G002d.md` 取具体栈；尚无精度 PASS。
