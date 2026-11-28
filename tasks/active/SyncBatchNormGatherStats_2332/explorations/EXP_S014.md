# EXP_S014 — 系统执行 361001 的受控恢复

日期：2026-11-28。正式 Host/Kernel 保持 S008 `140dbdf`。

## 已知失败

用户提供 S013 云跑次 `20261128T030357Z-19389` 的片段：audit/selftest/build_e/build_custom/build_system 均 0，probe=2。`S_single_f16`、`S_equal_f16`、`Q_zero_after_q_eps1e-08` 的系统调用均已加载 `/home/developer/Ascend/cann-9.1.0/lib64/libopapi.so`，在 **EXECUTE** 返回 **361001**。原台账报告 custom 72/72 EXECUTED、system 全 ERROR、compared=0。

这证明构建完成但系统执行链未跑通，不能解释为数值不一致、系统无此算子或 custom 精度全绿。完整 S013 原始云日志尚未在本机获取；用户片段按片段标注保存，不冒充全文。

## 与成功 S010 的差别

S010 历史系统 fp16/int32 调用成功，S013 同时改变了三项：

1. OPP：原安装根 → 排除 vendors 的符号链接镜像。
2. storageShape：原 `[W,C]` / `[C]` → 统一一维 `[numel]`，viewShape 仍保持原 rank。
3. 内存：ACL 分配返回的基址 → 基址 + 128 字节保护区。

三者不能通过一次全矩阵失败区分。尤其 storageShape 会进入下游 tiling，不能先假定“有相同元素数即可”。本次补正 S013 缺少小预检的流程。

## 本次工具调整

- S013 诊断 runner 新增 canonical / flat / guarded_logical / guarded 模式。canonical 的连续张量保留逻辑 storageShape，直接使用 ACL 分配基址；guarded 完整保留初版 S013 描述。custom 默认仍 guarded，system 默认 canonical，均可显式指定。
- canonical 不声称检查前后保护区，元数据记 `guards=NOT_ALLOCATED`；输入内容核查和完整输出读取继续执行。
- 记录 WORKSPACE 成功；EXECUTE 等阶段失败时立即提取 `aclGetRecentErrMsg`。不凭错误数字臆断具体下层原因。
- 系统环境允许显式 original/isolated；不静默回退，也不修改安装目录。原 OPP 模式记录全局 vendor config，不能仅凭 system lib 路径声称设备核绝对独立。

新增 `tests/s014_recover.py` 和 `s014_recover.sh`：

- **2 个输入**：S010 原 15 通道 fp16/int32 输入；S013 原 `S_single_f16` 的 17 通道输入。
- **2 个 OPP 根 × 5 个 runner/描述模式 × 2 个输入 = 20 次小调用**。旧 S010 runner 源码不改，仅重新编译为阳性对照；它只跑 W=1/count 长度 1，避免原接口包装的越界读取风险。
- 不同模式输入 SHA256 必须一致。两个输入的 S010 和 canonical 都实际执行完成，且四输出逐元素一致，才允许恢复后续探测。
- 若两个 OPP 都符合，优先使用排除 vendors 的镜像；仅原 OPP 符合则明确记录使用原根。都不符合就停止，不重跑 72 例。
- 预检成功后默认只续跑 S/R/Q **31 例**。无需重编正式 Kernel，复用已有 custom 包，只重新编译诊断程序。
- 同时提取此前 S013 的 custom↔reference/model、非有限分类、超过 1 half 步长、保护区变化和双初值差异。原结果中系统分叉列表为空是“没有可比结果”，不是“没有问题”。

## 当前结果与下一闸

本地 Python 自检包含失败控制不解锁后续运行、输出不一致不解锁、旧 runner 输出/失败处理、既有 custom 异常提取；通过。C++ 只在声明桩下做语法验证，真实 CANN 新构建与设备预检仍需用户云端运行。

命令和产物见 `CLOUD-S014.md`。待返回 precheck-summary、precheck-results、previous-custom-findings 和 core/summary/results，再按受控变量裁决。正式七个源码未改，不能宣布平台 WA 修复。
