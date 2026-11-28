# EXP_S015 — f32 输入/输出量化四组隔离实验

2026-11-28，座位 yuhongming-2026。用户已确认按四组方案执行，授权仅覆盖诊断副本，不含正式核修改或平台提交。

## 起点

S014 的用户回报表明 original OPP 可执行，isolated OPP 全失败；常规 f16 及系统-fp16-input 与 custom 对齐，系统原生 f32 在 Q-trap 上约为 315.86，而 custom 为 10000。平台 golden 是否采用系统原生 f32 仍未知。

S008 不仅量化浮点输入，也把四输出落到 half 网格。因此“仅跳过 f32 输入 Quant”不足以完整验证原生 f32 假说。CPU 模型对 Q-trap（sum=100、sq=100.001、n=100、eps=1e-8）给出：

- A：输入量化、输出量化，invstd=10000。
- B：输入保留 f32、输出量化，invstd=315.75。
- C：输入量化、输出保留 f32，invstd=10000。
- D：输入和输出均保留 f32，invstd≈315.8556。

B 相对 D 的误差约 0.0334%，17 通道均超过现有比较阈值。这是 CPU 定位证据，不能预报设备或平台 PASS。

## 实验围栏

正式七个 Host/Kernel 源码继续与 S008 `140dbdf` 一致。

`tests/s015_prepare.py` 先校验七文件和基线 kernel blob `570c1b4c94278b1b4d9bc01022cdb8c53c7d1170`，仅在 `samples/build/s015-<run_id>/projects/` 新建四个独立项目，完整复制工程源文件并排除所有 build/cache 目录：

- `A_qin_qout`：S008 原样对照，七源码均不变。
- `B_nativein_qout`：只移除 LoadQuantized 的 float 分支中的输入 Quant。
- `C_qin_nativeout`：只对 float 模板跳过四输出 Quant。
- `D_nativein_nativeout`：组合 B/C 两项。

除 A 外只允许 `op_kernel/sync_batch_norm_gather_stats.h` 有 diff；所有变体均生成 patch 和文件 hash 清单。f16 分支的输入、四输出量化保持原执行路径；new_mean/new_variance 的存储 dtype 仍为 float，未改 OpDef。

world/count、Div/Sqrt、EMA 结合顺序、特殊值标量处理、MTE3 同步、tiling、核数等全部保留 S008。没有合入 S011，没有重开 NaN 标量补丁，没有性能专题。

## 对照工具和用例

`tests/s015_experiment.py` 使用 26 例：17 例 f32、9 例 f16。包含常规 W=1/W=2、不等 count、Q-trap 三种 eps、极小值、非连续视图、W=3 且 C=257/524289、count=1，以及极端整数归约。

另有 `O_output_axis_f32`：所有输入均为可精确表示的 half 值，专门检查输出开关。其 CPU new_mean 为 A/B=4.6015625、C/D≈4.6；不会把输入差异混入输出实验。

`O_output_overflow_f32` 的输入均为有限 half 值，W=2、count=[1,1]、momentum=1；CPU new_variance 为 131008，输出量化后溢出，直接区分输出网格造成的分类差异。`I_large_finite_f32` 用合法 f32 的大统计量（sum=2^20、sq=2^31、n=1024），检查输入强转 half 造成的非有限值；原生 f32 的四个 CPU 输出均有限。这两例不依赖微小舍入差来辨识开关。

系统基准先收集一次：原生 dtype；f32 再加浮点输入转 f16 的单独调用。沿用 S014 已恢复的 **original OPP**，清理 custom/preload 环境，记录系统库路径与 vendor config。没有重新使用失败的 isolated 镜像，也没有声称已跟踪设备二进制分发。

随后四组分别启动新进程、加载对应副本的 custom API 和 OPP。必须确认库路径属于本组项目；custom 与系统 native 输入 SHA256 必须一致。四组分别对系统 native、系统-fp16-input、合法范围内的 reference 和 CPU 候选比较。W>1 不直接使用会压平设备维的 reference 当 golden。

f16 的四输出文件必须与 A 组逐字节相同，包括 new_* 的 float 文件。大 C/多设备例再换输出初值重跑，检查漏写、不稳定写回和保护区变化。

eps=0、count=1、极端 count 和 API 视图探查单列为 diagnostic；不会随 f32 量化候选一起宣布解决。S014 已有的 custom=inf / 系统-fp16=nan 等分类分叉继续保留。

## 运行闸

`tests/s015_cloud.sh` 的顺序：

1. 本地工具自检、四副本生成及源校验。
2. 编译系统 runner，收集系统结果；必需系统调用失败则停在四次候选构建之前。
3. 四项目分别独立 `build.sh -j8`，分别编译 custom runner。候选不运行基于旧量化 reference 的 `-e` 并把预期语义差异误报为构建失败。
4. 执行四组对照，核查 f16 字节一致、实际库路径、输入 hash、双初值和保护区。
5. 检查实际设备结果中两个开关各自确实生效；如果组间被误加载成同一版本或受图侧 Cast 屏蔽，校准结果会显示未确认。

日志、完整 JSON、每组实际 kernel 源码、patch、源文件/构建对象 hash 均归档；构建目录和 bin 留在 samples/build，不自动提交 Git。

## 本地验证与当前状态

生成器自检实际创建四副本，核对改动文件集合，拒绝已有目录、越界目录和被修改的副本，确认正式七文件前后不变。

对照工具自检覆盖 26 例模型、9 例 f16 策略不变、输入/输出两轴独立性、初始系统调用失败停止，以及三例模拟完整系统/四变体 I/O（dtype、hash、结果汇总、f16 字节核查和轴校准）。模拟日志明确标为 NO DEVICE CALLS。

准备阶段的本地 Python 和 Bash 检查通过。当时尚未完成四组真实 CANN/910B 执行，后续云测结果见下节。平台测试仍未完成。

即使 D 对齐系统原生 f32，也只建立数值语义候选，不自动证明平台采用该 golden，不修改正式提交基线。

## 云测结案：20261128T043923Z-1743

用户附件从 C 组安装日志中段开始，包含完整 **104 条主 custom 调用**和一个完整的 26 例最终 summary；它不是完整构建/系统调用日志，也没有包含原始 results.json 全部字段。按原字节保存为 `logs/EXP_S015/20261128T043923Z-1743/console-tail.log`，附 SHA256 和来源标注。解析输出使用 `*-from-console.json` 命名，避免冒充原始 JSON。

已逐条核对 4×26 调用均为 EXECUTED，summary 中 11 个常规 f32 例的计数与对应 stdout 一致。实际开关校准四项均 true；没有执行错误、f16 跨组不一致、双初值差异或保护区变化报告。

### 量化两轴的结论

相对系统原生 f32，在 11 个常规 f32 例中四输出均零超差的用例数：

- A（两端量化）：**0/11**。
- B（仅去输入量化）：**0/11**。
- C（仅去输出量化）：**2/11**。
- D（两端原生 f32）：**11/11**。

D 包含 Q-trap、大输入、输出溢出、极小值、W=2 不等 count、W=3/C=257 和 W=3/C=524289，均为四输出零超差。计入诊断例后，D 的 f32 共 **15/17** 个零超差，另外两个为极端整数归约。

结论：若采用已测系统原生 f32 的数值口径，必须同时保留 f32 输入和输出；只改其中一端不足。本次“零超差”采用比较器 rtol=atol=1e-4，不等于 f32 输出逐位相同。

本批 26 例的 count 均为 int32；原生系统不支持的 int64 组合没有被列为系统对拍通过。

### f16 保持不变，但仍有原有分叉

四组的 9 个 f16 例均对 A 逐字节相同（stdout 36 个标记 true，summary 无遗漏）。相对系统原生 f16，D 为 **7/9** 个零超差：

- `Q_half_input_eps0`：batch_invstd **17/17** 超差。S014 曾观察到该类 Inf/NaN 分叉，本次附件只给计数，不重新推断具体值。
- `T_w3_c524289_f16`：batch_invstd **30/524289**、new_variance **24/524289** 超差。按现有样例每输出允许 0.01% 的比例规则，两者低于 52.4289 个的上限；平台规则仍未知，附件不能证明这些差异均为 1 ulp。

另有 D 的 `X_overflow_w17_f32` 和 `X_overflow_w32_f32`，各 **3/3 invstd** 超差；量化开关没有改变 count 归约，此项仍独立开放。

因此 D 在全部 26 例中为 **22 例严格零超差、4 例仍有差异**，不能写“26 例全绿”或“f16 对系统全一致”。

### 决策

采纳 D 作为优先的系统原生 f32 语义候选，**不自动合入正式核，不宣布平台 PASS**。正式七源码继续与 S008 `140dbdf` 一致。

已在座位 `deliverables/S015_D_DIAGNOSTIC_REVIEW/` 导出七文件诊断副本、完整最小 diff 和 SHA256 清单，供用户审核。只有 kernel header 的两处量化行为与 S008 不同。该副本可用于下一次独立平台验证，需遵守用户“仅诊断、不直接交平台”的现有边界。

下一闸：用户决定是否进行 D 独立平台验证。平台若采用量化/reference 口径，D 也可能退化；仅继续扩大同类矩阵无法裁决这件事。f16 eps=0、极端 count 和大 C 余差继续保留。
