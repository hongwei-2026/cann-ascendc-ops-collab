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

本地 Python 自检通过。云端 `20261128T034040Z-25903` 已跑完。

### 预检

- `original`×5 模式×2 输入：**全部 EXECUTED**（含 guarded）。
- `isolated`×全部：**ERROR**（信号/进程退出），与描述模式无关。
- 裁决：S013 的 361001/全 ERROR **主因是 isolated OPP 镜像**；选 `selected_opp=original` 续跑。

### 31 例核心对照（custom vs 系统）

| 观察 | 含义 |
|------|------|
| `S_single/equal/unequal*` **f16**：四输出 bad=0 | W>1、不等 count 时系统≈custom（**sum/sum**） |
| `S_tail_count*`：系统 ERROR | count 长度>W 时系统拒；custom 仍跑（探查例） |
| **f32** `system_native`：new_mean/new_var 多点 bad；`system_fp16_input` **全 0** | custom 强制 fp16 量化；系统原生 f32 路径不同 |
| `R_length*`（含 4096±）：对齐 | 常规 int32 归约长度未爆 |
| `R_lane_overflow_w17` wide；`w32` **nonfinite class** | 极端 2^30×W 才分叉；平台未必覆盖 |
| `R_i64_*`：系统 ERROR | 与 S010 161002 类一致 |
| `Q_zero_after_q`：native 17 通道 invstd 全偏；fp16_input 在 eps>0 对齐；eps=0 双方 nonfinite | 真量化陷阱：系统原生 f32 ≠ custom |

### 对平台 WA

**有突破线索，尚非修核证据：**

1. 若隐藏点是 **f32 且 golden=系统原生（不量化）** → custom 会系统性偏 new_* / invstd。  
2. 若隐藏点是 **f16** → 本批常规 S 例与系统一致，WA 更可能在未跑的 E/L/T 或平台特殊构造。  
3. `tail_count` / 超大 i64 系统直接拒，不像常规隐藏点。

正式核 **仍不改**。下一闸：从 `core/results.json` 抽出 Q_* 与 `S_single_f32` 例值；决定是否开 S015 专攻「f32 是否应对齐系统原生」。

### 例值（用户云端 dump）

| case | 结论 |
|------|------|
| `S_single_f16` / `S_unequal_f16` | custom ≡ 系统 ≡ reference（含 W=2 不等 count） |
| `S_single_f32` vs 系统原生 | 几乎全通道 exact 不同，但 max_half_steps≤1；sample 规则下 new_var 等 FAIL；abs~1e-3 |
| `S_single_f32` vs 系统-fp16-input | **完全一致** |
| `Q_…_eps1e-08` vs 系统原生 | invstd **custom=10000** vs **系统≈315.86**（5107 half steps）——量化后零方差 vs 系统未量化 |
| `Q_…_eps1e-08` vs 系统-fp16-input | **完全一致** |
| `Q_…_eps0` | custom=`inf`；系统原生≈316；系统-fp16=`nan`（非有限类也分叉） |
| `R_lane_overflow_w32` | custom=`32768` vs 系统=`nan`（极端 count，探查） |

**裁决**：真分叉是「**输入是否先 fp16 量化**」，不是 world/count 求和。改核前必须先认定平台 golden 跟哪条。
