# 道路台账 — SyncBatchNormGatherStats_2332

> 规范见 `docs/collaboration/01-path-ledger.md`。开新路前先搜索本表。

| ID | 日期 | 作者 | 阶段 | 假设 | 方法 | 时限 | 结果 | 结论 | 耗时 |
|----|------|------|------|------|------|------|------|------|------|
| S001 | 2026-11-17 | yuhongming-2026 | 开题 | ZIP 基线可编译且已对齐 910B fp16 语义 | 剔 build 导入座位 workdir；建台账；≥3 路分析 + SUMMARY | 1 会话 | 脚手架完成；SUMMARY 定稿 | **采纳（开题）**；深度实现待用户确认 | ~1h |
| S002 | 2026-11-17 | yuhongming-2026 | 功能 | 基线正确性优先：fp16 量化 + 中间 fp32 + count==1→inf | 云 tip `219e221`：`build.sh -j8 -e`；log→`explorations/logs/EXP_S002` | 1 天 | **PASS** 四输出 0/6；编译+样例绿 | **采纳（样例冒烟）**；≠平台 50 点 | ~0.5h |
| S003 | 2026-11-17 | yuhongming-2026 | 精度 | fp16 二次 Cast 吞 NaN/Inf 致隐藏点 WA | 仅改 StoreAsInputDtype：Cast 后标量回写 NaN/±inf；保留 count 求和 | 1–2 天 | 云 `-e` PASS；平台仍 **WA** | **部分采纳**（不够，转入 S004） | |
| S004 | 2026-11-17 | yuhongming-2026 | 精度 | `QuantFp16Vec` 往返吞 `new_variance` NaN/±Inf（`count==1`） | helper 内 half 暂存回写非有限值 + `S_V`/`S_MTE3` | 1 会话 | 云 PASS；平台仍 **WA**；可见点 **~6.05–6.69μs**（劣于 S002） | **废弃**（无 WA 收益 + 性能税） | |
| S005 | 2026-11-19 | yuhongming-2026 | 精度 | 隐藏 WA ≠ 输出 Cast 吞 NaN；疑 count/W>1/dtype | 回退 Quant/Store 至 S002；另路证据（下载工程/构造 case） | 1–2 天 | 回退完成；未取到平台工程证据 | **转 S006**（有限值舍入假说优先） | |
| S006 | 2026-11-19 | yuhongming-2026 | 精度 | `x*(1/n)` vs `x/n` 可越过 fp16 边界致有限值 WA | `accSum`/`accSq` 改向量 `Div`；`tests/s006_rounding.py`；tip `b2271b4` | 1 会话 | 云 `-e`+rounding **PASS** 0/6（EXP_S006）；平台待重交 | **采纳（样例）**；≠平台 50 点 | |
| S007 | 2026-11-19 | yuhongming-2026 | 精度 | 隐藏失败可能涉及 dtype、分块尾部、数值边界、count 或设备维，现有 C=6 冒烟无法覆盖 | 157 例矩阵 + `s007_runner`；单机单 count↔reference；W/count 多义为 PROBE | 1 会话 | 云 **PASS=144 FAIL=1 ERROR=0 PROBE=12**；PROBE 对齐 `world_sum+count_sum`；FAIL=`c524289` batch_mean 大片 0 | **采纳（证据）**；转 S008 修大 C | |
| S008 | 2026-11-19 | yuhongming-2026 | 精度 | 多 tile 时 MTE3 仍在读取输出缓存，下一 tile 的向量操作已复用该缓存；长度和多核也需证据裁决 | 保留 MTE3_MTE2，增加 MTE3_V；原种子重复运行大 C 后回归 157 例 | 1 会话 | 云三次 batch_mean 均从 249859 错降为 0；invstd 仍 7、new_variance 仍 13；完整矩阵严格计数 144 PASS / 1 FAIL / 12 PROBE | **部分采纳**；大面积写零改善，余差转 S009 | |
| S009 | 2026-11-19 | yuhongming-2026 | 精度 | 大 C 余差可能由 fp32/fp64 舍入及设备 sqrt/div 引起；S007 的零超差要求比样例允许比例更严格 | 保留严格结果，附报 samples/sample.py 的每输出超差比例；用原种子复现 fp32 数值模型；待平台或内置裁决 | 1 会话 | 本机模型复现 new_variance 差异 12 处，前 8 个与设备例值一致；设备 invstd 差异未复现 | **进行中**；不擅改核数值语义 | |
| S010 | 2026-11-19 | yuhongming-2026 | 精度 | 大 C 中确定超差的位置若出现在小 C，可能超过样例比例阈值；仍需独立设备证据裁决语义 | 固定原种子抽取 invstd 7 / new_variance 8 个已记录位置；四组 dtype 重复；探测并隔离调用 CANN 系统接口，比较直接输入与 fp16 量化输入 | 1 会话 | 12/12 复现；系统 fp16/int32 对 custom 为 0/2/0/4 超差，对 reference 为 0/5/0/4；系统 int64 调用报 161002；源码运算顺序模型与 reference 有取舍 | **采纳（证据）**；设备实际分发与平台真值未确认；核不变 | |
| S011 | 2026-11-19 | yuhongming-2026 | 精度 | 方差先乘无偏系数再乘 momentum 可能缩小与 910B 系统接口的差异；也可能恶化 reference | 固定 S008 内核生成隔离副本，仅变更该乘法顺序；四组 dtype 重复 15 通道，对照 reference/系统与 S006/S007 矩阵；保留失败日志 | 1 会话 | 截断云结果：compact new_var 8→5，大 C 13→14，invstd 7 不变；**不进正式核** | **部分废弃（进正式核）**；保留为诊断 | |
| S012 | 2026-11-26 | yuhongming-2026 | 精度 | 平台仍 WA；根因更可能是 W>1/count 语义或未覆盖边界，而非 1 ulp | 写 MECHANISM；CPU 多语义分叉扫描；546 例探测矩阵（A 边界/B PROBE/C 大C/D 混合）；910B 先 B_ 再回归 | 1–2 天 | B_=sum/sum；A_=368PASS/4FAIL；C_=4/10；FAIL 例值均为相邻 fp16（如 12.578125 vs 12.5859375） | **采纳（探测）**；结构 OK；ulp≠平台根因充分条件；转系统/平台 golden | |

| S013 | 2026-11-28 | yuhongming-2026 | 精度取证 | 现有 PROBE 只确认自定义核自身 sum/sum，未独立裁决系统在 W/count/高 rank/整数归约边界的行为；用例生成和比较器也可能漏检 | 审计覆盖与判定；新增 72 例同输入 custom/系统 ACLNN、完整 half 范围/stride/保护区/双初值；正式核不变 | 1 会话 | 云首跑：system EXECUTE 361001、compared=0；根因后由 S014 定为 isolated OPP | **部分完成**；转 S014 恢复 | |
| S014 | 2026-11-28 | yuhongming-2026 | 精度取证 | S013 系统 361001 可能来自 OPP 镜像 / flat storage / 保护区偏移；需小预检后再对照 | 20 次 OPP×描述预检；原 OPP 续跑 S/R/Q 31 例；正式核不变 | 1 会话 | `20261128T034040Z-25903`：isolated 全挂、original 全通；f16/W>1 对齐；f32 native 与 custom 分叉、fp16_input 对齐；tail_count 与 i64 系统 ERROR；Q-trap/w17/w32 有 wide/nonfinite | **采纳（取证）**；平台 WA 候选=f32 未量化路径或极端 count；**未改核** | |

| S014（准备记录） | 2026-11-28 | yuhongming-2026 | 系统对照修复 | S013 系统全在 EXECUTE 返回 361001；同时更改 OPP 根、GM 基址和 storageShape，需与成功 S010 调用受控拆分 | S010 原 runner 阳性对照；原始/镜像 OPP × canonical/flat/guarded-logical/guarded；20 次 15/17 通道预检；双输入均成功且输出一致后才续跑 31 例；提取既有 custom 异常 | 1 会话 | 原本地准备记录保留；后续云端 original 全通、isolated 全失败，详见上一 S014 实测行 | **准备阶段已结束**；系统执行已恢复；正式七文件仍 S008 | |

| S015 | 2026-11-28 | yuhongming-2026 | 隔离实验 | 用户已授权：f32 输入与输出量化需分别控制，仅去输入 Quant 仍可能因输出 half 网格偏离系统原生；f16 路径须不变 | S008 四副本输入/输出量化 2×2；26 例同输入对系统 native、系统-fp16 与适用 reference；f16 与 A 逐字节核查；不改正式核/不交平台 | 1 会话 | 云 `20261128T043923Z-1743`：104 主调用全 EXECUTED；常规 f32 A/B/C/D 零超差例数 0/0/2/11（共11）；D 全部 f32=15/17；f16 四组9/9字节一致，但 eps0与大C仍差；极端 count 仍各3差 | **采纳（诊断结论）**；D 审核副本已导出，正式七源码仍 S008；D 22/26 严格零超差，平台待用户决定验证 | |

| S016 | 2026-11-28 | yuhongming-2026 | 平台验证 | 用户已确认以独立 D 候选验证平台是否采用系统原生 f32 语义；不覆盖正式 S008 | 固定 `20cf7d7` 七文件；一次 D 平台验证，记录总评与 5 个公开点；隐藏 45 点不推断 | 一次平台提交 | 用户截图：公开点1 WA / 83.33%；点2–5 Skipped；隐藏点不可见 | **废弃（D 平台路线）**；原生系统 f32 对齐不能替代平台判据；正式 workdir 仍 S008，无需回滚源码 | |

| S017 | 2026-11-28 | yuhongming-2026 | 保量化精度取证 | D 已使公开首点退化；应在 S008 量化语义内定位误差，不能再只以系统 native 为判据 | 公开样例 CPU 指纹；复用 S015 A/C 输出核查量化和算术边界；以既有 15 通道失败输入捕获 A/原始 fp32 中间输出，不编译新核、不改正式核 | 1 会话 | 云 `20261128T055554Z-1177`：26例审计；5组/10次捕获无执行或保护区错误；真实样例0/0/0/0；四组compact均0/7/0/8且A=q16(C)逐值一致；原始inv差1–2 fp32 ULP跨half中点；new_var与fp32模型逐位一致、与reference fp64表达式不同 | **采纳（精度机制证据）**；本组最终Cast一致，不能再排除ULP引起判据失败；平台隐藏根因仍未证明；转S018隔离除法/开方 | |

| S018 | 2026-11-28 | yuhongming-2026 | 隔离精度实验 | S017已定位invstd舍入前1–2 fp32 ULP差异；用整数实现IEEE最近偶数f32除法/开方替代设备近似指令，可裁决其是否造成15通道invstd超差 | 独立S008副本仅替换sum/n、square/n及sqrt/invstd的除法/开方；输入/输出量化、EMA顺序不动；主机随机位型差分验证后，云样例+15通道四组；不合入正式核、不直接交平台 | 1 会话 | 云 `20261128T060950Z-2402`：四组CANN二进制编译成功；7次设备调用无执行/保护区错误；样例/量化陷阱全0；四组compact invstd均7→0，new_var均仍8 | **采纳（invstd机制证实）**；非完整平台修复；正式七文件仍S008；variance转S019 | |

| S019 | 2026-11-28 | yuhongming-2026 | 隔离精度实验 | new_var需忠实复现reference混合精度，另有Python momentum原值与API float32属性的信息损失；直接提升属性或整式double仍可能错 | CPU核对实际NumPy提升与属性碰撞；整数IEEE binary64实现新项/相加、旧项按NumPy标量规则；F/R两种属性解释副本，保留S018精确Div/Sqrt与量化；小例过闸后扩157例 | 1 会话 | 云 `20261128T063708Z-5103`：NumPy1.26.4；两份CANN编译/30次小调用通过各自policy判据；F对原reference的四组compact仍各差2，R四组全0；R矩阵 **145 PASS / 0 FAIL / 0 ERROR / 12 PROBE**，含C524289；属性碰撞反向2差仍明确报告 | **采纳（reference精度证据）**；非平台PASS；最短十进制仍为诊断解释，正式七文件保留S008，转S020七文件等价打包 | |

| S020 | 2026-11-28 | yuhongming-2026 | 候选等价打包 | 已测R可整理成平台所需七文件而不引入外置helper依赖，需证明内联只改打包且输出与S019 R一致 | 冻结R七源码并内联helper；核对已测源SHA；主机预处理文本等价；独立工程云编译、15小例及大C与原R逐字节对照；不覆盖正式核，不自动交平台 | 1 会话 | 云 `20261128T070815Z-14525`：独立七文件工程四组模板编译成功；build -e四输出0/6；16例全部EXECUTED/bytes_equal=true，无执行/保护区错；all_sixteen_byte_identical=true | **采纳（七文件包等价已证）**；固定源码07d721e，建议人工单次平台验证；正式S008仍保留，未宣告平台修复 | |

| S021 | 2026-11-28 | yuhongming-2026 | 平台验证准备 | 已消除已知reference差异且七文件等价通过的R候选，可能修复平台WA，需真实平台裁决 | 固定07d721ef9dcd2d586025045e84e6a9bcc1cd07fb七源码；校验本地/Git/raw；提供明确上传清单，用户人工一次试交后记录总评和公开点 | 一次平台提交 | 用户上传后平台弹窗「不合规内容/Debug请本地」；无精度总评 | **部分失败（合规）**；转 S022 清洗后重传；S020 冻结包保留 | |
| S022 | 2026-11-28 | yuhongming-2026 | 平台合规+验证 | S021 拒收疑因 printf 族与注释 diagnostic | 复制七文件；去 snprintf/diagnostic；to_chars→ostringstream 后重传 | 1 会话 | 平台 **Pass**；点1–5 Pass/0%；用时 12.14–15.30μs vs 最优 ~3.7μs | **采纳（精度）**；转性能 S023；R 语义冻结 | |
| S023 | 2026-11-28 | yuhongming-2026 | 性能 | 精度已 Pass 但公开点约 12–15μs，远慢于最优 ~3.7μs（及历史 S008 ~6μs） | 将 S022 合入座位 workdir 为性能基线；path-ledger 有界优化（减标量环/IEEE helper 热路径成本）；云 profiling + 平台重交；止损见 02-perf-gate | 1–2 天 | 待开工 | **进行中** | |

S003/S004 note: 标量保 NaN 族补丁 **禁止重开**。平台 1–5 始终 Pass/0%；隐藏点根因未解。S011 乘法顺序 **禁止**在无完整归档+回归前并入正式核。
