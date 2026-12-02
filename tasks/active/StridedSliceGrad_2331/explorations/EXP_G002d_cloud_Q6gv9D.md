# G002d — 首例 ReadInts Host 非法读取已取栈

原文：`logs/EXP_G002d_cloud_Q6gv9D/diagnostic_tail_user_paste.log`；来源与 SHA256 见同目录 SOURCE.json。附件从 throw 栈中间开始，是控制台尾部，不是完整诊断控制台。完整归档仍在云 `/tmp/ssg2331_G002d_Q6gv9D/evidence.tar.gz`，尚未本地下载。

## 已观测事实

- summary 六个公开入口均 returncode=-11，最后阶段均为 GetWorkspaceSize Tensor；loader 首例重放同样 -11。
- 首例 gdb 捕获最终 SIGSEGV，线程1栈：ReadInts<int> → ReadIndexTensor → StridedSliceGradTilingFunc → NnopbaseExecutorTilingAndUpdateBinInfo → NnopbaseExecutorRunForWorkspace → 自定义 aclnnStridedSliceGradGetWorkspaceSize。
- 顶层 API 来自 152154 构建的 `op_api/lib/libcust_opapi.so`；故障 helper 来自同构建的 `libcust_opmaster_rt2.0.so`，与本题源代码对应。
- pc=ReadInts<int>+180，故障指令 `ldr w2,[x0]`；x0=0x12c0c0015040。实际源代码是对 `tensor->GetData<T>()` 的 `data[i]` 解引用。runner 将这些输入分配到设备，非空地址不意味着 CPU 可读。
- gdb 自身 returncode=255，诊断流程0，crash_stack_observed=true；这些均不是设备 PASS。此例没有进入 kernel 执行，无核 μs。

## 解释范围

首例具体故障已定位到 Host 读取设备输入。其余五例只有同阶段/信号证据，不能写成各自都抓到了相同具体栈。前面的多次 JSON from_json throw 之后继续运行到真正 SIGSEGV，不能据这些内部 throw 改 JSON 或 CANN 配置。当前证据也不是平台重传日志。

## 后续

G002d 取栈目标已完成；转 G001f 最小正确性修复：不恢复 ValueDepend，不增加 Host ACL memcpy 或 CMake 链接依赖，设备读取原始索引，Host 只下发元数据；精度待真实云验证。
