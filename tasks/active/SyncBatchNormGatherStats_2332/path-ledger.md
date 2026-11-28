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

| S017 | 2026-11-28 | yuhongming-2026 | 保量化精度取证 | D 已使公开首点退化；应在 S008 量化语义内定位误差，不能再只以系统 native 为判据 | 公开样例 CPU 指纹；复用 S015 A/C 输出核查量化和算术边界；以既有 15 通道失败输入捕获 A/原始 fp32 中间输出，不编译新核、不改正式核 | 1 会话 | 本地自检/语法/七源码基线通过；样例CPU A=0/0/0/0，D=3/0/4/4；一键工具就绪，真实云审计与10次捕获待跑 | **进行中**；保留 fp16 输入/输出量化；不重开性能或 D 路线；尚无修复候选 | |

S003/S004 note: 标量保 NaN 族补丁 **禁止重开**。平台 1–5 始终 Pass/0%；隐藏点根因未解。S011 乘法顺序 **禁止**在无完整归档+回归前并入正式核。
