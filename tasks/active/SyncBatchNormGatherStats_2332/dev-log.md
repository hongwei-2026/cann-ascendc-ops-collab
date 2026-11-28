# 开发流水 — SyncBatchNormGatherStats_2332

## 2026-11-17

- 做了：读 AGENTS / 05-ai-work-protocol / CLAIM；启用 cann-spmv-ascendc；从 `D:\华为算子比赛\SyncBatchNormGatherStats_2332.zip` 导入代码到 `people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/`（剔 `build/`、`__pycache__`、stub_reg.log）；建 STATUS / path-ledger / CLOUD-RUN / AI-HANDOFF / TASK / WORKDIR；三路独立分析 AI-1/2/3 + `analysis/SUMMARY.md` 定稿。
- 结果：座位 yuhongming-2026；基线完整；SUMMARY 共识=验证优先勿重写；废弃清单 D-01～D-10；STATUS=`分析定稿`。
- 卡住：本机 `git pull` SSL 失败（未阻塞）；云测未跑；未 commit（等用户下令）。
- 下一步：用户确认「可以编码/云测」→ P0 `build.sh -e` + 边界对拍；公开时 commit + push main。
- 关联道路：S001（结案）· S002（规划中）

## 2026-11-17（S002 开工）

- 做了：STATUS→实现中（P0 云冒烟）；S002 标进行中；CLOUD-RUN 改为 EXP_S002；准备 commit/push 供云端 pull。
- 结果：本机不改 Kernel；等云端 `-e` 全文 log。
- 卡住：无（等云结果）。
- 下一步：云端跑完后把 `/tmp/sbngs2332_s002/build_e.log` 归档到 `explorations/logs/EXP_S002/` 并 push。
- 关联道路：S002

## 2026-11-17（S002 结案）

- 做了：云机 `reset --hard origin/main`→`219e221`；`build.sh -j8 -e`；归档 EXP_S002。
- 结果：**PASS**（batch_mean/invstd/new_mean/new_variance 均为 mismatched=0/6；末行 PASSED）。`ascend-toolkit/set_env.sh` 不存在，构建仍过（镜像已有 CANN）。
- 卡住：无。
- 下一步：全量/平台精度或边界补测；不开性能；勿把样例当 50 点。
- 关联道路：S002

## 2026-11-17（平台 WA → S003）

- 做了：平台提交 S002 七文件；结果 Wrong Answer；写 `HANDOFF-PLATFORM-WA-PROMPT.md` 交其他 AI。
- 结果：测点 1–5 Pass/0%；6 起 `*`；用时 ~5.9–6.2μs（最优 ~3.7，本轮不追）。
- 卡住：隐藏点无明细；高危假说见 SUMMARY（count 求和、W>1、fp16 二次 Cast 吞 NaN 等）。
- 下一步：新对话按 HANDOFF 排障；最小修后重交。
- 关联道路：S003

## 2026-11-17（S003 fp16 特殊值探针）

- 官方任务书将 `sampleCount` 描述为各设备计数；保留现有 count 求和与
  `worldSize` 归约语义。
- 仅修改 `op_kernel/sync_batch_norm_gather_stats.h`：最终 fp16 向量 Cast 后，
  在 DMA 前重新写回源 NaN 与 +/-inf。
- `git diff --check` 通过；reference 负 `var+eps` 探针确认
  `batch_invstd=NaN`。
- 云端构建与平台重交尚未执行，不宣称 PASS。

## 2026-11-17（EXP_S003 云 `-e`）

- 做了：云 pull→`74674f2`；`build.sh --make_clean` + `-j8 -e`；归档 EXP_S003。
- 结果：**PASS**（四输出 0/6）。
- 卡住：无。
- 下一步：按 SUBMIT_LINKS_S003 重交平台；结果回写 S003 结案或开 S004。
- 关联道路：S003
## 2026-11-17 S004

- **事实**：平台反馈仍为 Wrong Answer；截图显示共 50 点，1–5 公开 Pass，6–50 隐藏。
- **假设**：`QuantFp16Vec` 的 fp16 暂存往返可能吞掉 `count==1` 产生的 `new_variance` NaN/±Inf；S003 只覆盖最终 half 写回。
- **改动**：`op_kernel/sync_batch_norm_gather_stats.h` 在通用 `QuantFp16Vec` 的第二次 Cast 前，用 `V_S` 同步并恢复原始非有限值；有限值路径不变。
- **验证**：`git diff --check` 通过；Python reference 边界探针确认 NaN/±Inf 语义。Windows 本机无 WSL/CANN，`bash build.sh -j8 -e` 启动失败，全文记录于 `explorations/logs/EXP_S004/build_e.log`。
- **下一步**：在 910B 环境构建、归档完整云日志，更新 S004 提交清单后重交平台；不做性能优化。

## 2026-11-17（S004 代码审阅）

- 做了：认可假说；`QuantFp16Vec` 标量回写后补 `S_V`，`StoreAsInputDtype` 标量回写后补 `S_MTE3`。
- 结果：未云测；不宣称 PASS。
- 下一步：云 `-e`（EXP_S004）→ SUBMIT_LINKS_S004 重交平台。
- 关联道路：S004

## 2026-11-17（EXP_S004 云 `-e`）

- 做了：云 pull→`fa21ed5`；`build.sh -j8 -e`；归档 EXP_S004。
- 结果：**PASS**（四输出 0/6）。
- 下一步：SUBMIT_LINKS_S004 重交平台。
- 关联道路：S004

## 2026-11-19（S004 平台失败 → 回退 → S005）

- 做了：用户反馈平台仍 WA（错误同前），可见点用时更长；剥掉 S003/S004 标量保 NaN 环，Quant/Store 回 S002；写 `HANDOFF-S005-PLATFORM-WA-PROMPT.md`；台账 S004=废弃、S005=进行中。
- 结果：代码无 Cast 后全 tile GetValue/SetValue；ComputeTile 内 invstd 量化后补丁保留（S002 起已有）。
- 卡住：隐藏点根因仍未知（优先 count 语义 / W>1 / dtype / 下载工程）。
- 下一步：按 S005 HANDOFF 取证；勿重交 S004 包；回退后云 `-e` 再交平台可选。
- 关联道路：S004（废弃）· S005

## 2026-11-19（S006 直接除法边界）

- 假设：乘预先舍入的 fp32 倒数与 reference 的 fp32 除法不同，可能使结果越过 fp16 舍入边界。
- 改动：Kernel 的 `accSum` / `accSq` 两处归一化改用向量 `Div`；不改 count 语义、特殊值处理或切分。
- 验证：CPU 数值模型的固定 6 通道例子中，旧路径 `new_variance` 有 5 个值不同于 reference，直接除法模型均相同；模型并非设备测试。Python 测试脚本语法和 `git diff --check` 通过。
- 审阅（本会话）：同意假说；`load` 复用安全；reference 确为 `float32/float32` 除法；复现 `new_v` fp16 差约 0.004（> 样例 atol 1e-4）。Div 略重于 Muls，但本轮先修 WA。
- 云结果：`build.sh -j8 -e` + `s006_rounding.py` 均 **PASS** 0/6；归档 EXP_S006。
- 下一步：按 SUBMIT_LINKS_S006 重交平台；结果回写 S006 结案或开 S007。

## S007 多维精度测试

- 原 ZIP 仅发现一份首点 case.json；已有样例及 UT 固定 C=6、world=1、fp32/int32。
- 新增 157 个可复现用例，覆盖四组 dtype、通道边界、rank、count、属性及特殊值；count=0 合法性待确认。
- world>1 和多 count 为语义探针，分别列出候选公式，不冒充权威真值。
- 本机只跑测试生成器自检；910B 构建、矩阵和平台结果均待执行。
- 审阅（本会话）：**采纳为排障工具**；未改 Kernel；本机 `--self-test` PASS（157）；CMake 挂 `s007_runner`+`sample_support.h` 合理。注意：`c524289` 可能慢/吃内存；PROBE≠真值；矩阵全绿≠平台过。
- 云结果：PASS=144 / FAIL=1 / ERROR=0 / PROBE=12。PROBE 证实 Kernel=world/count 求和；唯一 FAIL=`large_f32_i32_c524289`（batch_mean 大片 0，new_mean 全对）。
- 下一步：云归档 matrix.log+results.json 并 push；开 S008 修大 C（优先 `SetGlobalBuffer` 带 numel）。

## S008 多 tile 同步排查

- 静态检查：tile 尾部已有 MTE3_MTE2，但后续 ComputeTile 先复用 VECCALC 缓存；
  单独等待 MTE2 不保证 MTE3 完成读取后才启动下一次向量操作。
- 最小改动：保留原 MTE3_MTE2，新增 MTE3_V 后再复用缓存；未改 count、world 或 GM 长度。
- 检测脚本新增按名称筛选，保留原矩阵索引和随机种子；先重复失败大 C 再全矩阵。
- 用户提供的 S007 终端粘贴记录已原样归档；独立日志文件及二进制数据尚未同步。
  未在 910B 验证 S008；SetGlobalBuffer 长度假说仍未证实。
- PROBE 对照的是自定义核与候选模型，不等于独立内置算子或平台裁决。
- 审阅（本会话）：**采纳待云验**。下一 tile `Duplicate(accSum)` 可在 `batch_mean` DMA 未完成时改写 UB，能解释「batch_mean 大片 0 / new_mean 全对」。`--case` 单复现合理。

## 2026-11-19（S008 云结果审阅）

- 认同 Codex：写零已消；余差 7/13 低于样例外推 0.01%，但平台规则未知。
- 同意用 Kernel tip `140dbdf` 按 SUBMIT_LINKS_S008 交平台；勿为抠 ulp 改公式。
- 下一闸：平台结果；仍 WA → 下载工程 / 内置对照（S009）。
- 云结果（d75aa78）：构建与样例 PASS；大 C 连续三次 batch_mean 0 错，invstd 7 错，new_mean 0 错，new_variance 13 错；完整矩阵严格结果 144 PASS / 1 FAIL / 12 PROBE。
- 用户提供的 S008 终端记录已归档；独立云日志文件仍应保留。

## S009 舍入与判定规则分析

- S007 脚本要求零超差；`samples/sample.py` 另允许每个输出不超过 0.0001 的超差比例。
- 大 C 的 7 / 524289、13 / 524289 均低于按样例数值外推的阈值 52.4289；平台规则未核实，不称平台 PASS。
- CPU 原种子 fp32 模型与 reference 的 new_variance 有 12 个超差；日志中的前 8 个设备例值均与模型相同。7 个 invstd 差异未由 CPU 模型复现。
- 矩阵严格状态保留，附加显示样例比例结果；内核数值语义未改。

## S010 compact precision reproduction

- Extract the 7 recorded invstd and 8 recorded new_variance indices from the
  original seeded case, across four dtype combinations and repeated runs.
- Local input/reference self-test passed; 910B and built-in comparison pending.
- The platform engineering package is unavailable. A compact difference is not
  evidence that the platform contains the same input or that the reference is
  independently correct. See EXP_S010 and CLOUD-S010.
- Cloud at 1c1c29b: build/example passed; all 12 compact runs reproduced
  0/7/0/8 mismatches out of 15 against the local reference. Transcript
  archived; separate cloud logs and an independent built-in comparison pending.
- System ACLNN entry and header discovered; it updates mean and variance
  in place. Added a separate system-linked runner and comparison script;
  device execution and dispatched-kernel identification remain pending.
- System API ran for int32 count: fp16 system versus custom has 0/2/0/4
  mismatches and versus reference 0/5/0/4. Three int64 calls returned 161002;
  installed legacy source explicitly limits count to int32. Actual device
  dispatch was not traced. CPU ordering analysis is recorded in EXP_S010;
  no kernel arithmetic changed.

## S011 controlled variance-order experiment

- Prepared a separate S008-based project that changes only multiplication
  order for new_variance; the submit baseline is unchanged.
- Local checks confirmed the exact kernel diff, input/reference checks, 12
  synthetic comparisons and rejection of unexpected unaffected-output changes.
- 910B build, 15-channel comparison, S006 and full S007 matrix pending; see
  CLOUD-S011. Both reference and saved system outputs must be reported.
- 审阅（本会话）：**采纳为诊断工具**；本机 `--self-test` PASS；未改 Kernel。
  注意只抽到打印出的 8 个 new_var 下标（原 13）。平台仍交 S008/`140dbdf`，
  勿因 compact 严格 FAIL 去改算术。
- 云结果审阅（`8a0b52e`）：12 次均稳定复现；diff≈1 ulp（如 0.15942383 vs 0.1595459）。
  证明余差与大 C/多 tile 无关。compact 故意挑硬通道，样例比例也会 FAIL——**不代表**
  全量 C=524289 的 0.0013% 会挂平台。主线仍交 S008；可选跑 built-in-discovery。

## 2026-11-26（S012 机制 + 大规模探测）

- 用户确认平台最新仍 WA；要求大量测点探测隐藏点或打通机制。
- 落盘 `analysis/MECHANISM.md`；`tests/s012_mechanism.py`（CPU 分叉）；
  `tests/s012_probe_matrix.py`（546 例）；`EXP_S012.md` / `CLOUD-S012.md`。
- 本机：mechanism 54 场景中 14 个与折叠 reference 分叉，集中 count/world；
  probe `--self-test` PASS。**未改正式 Kernel**。
- 下一闸：910B 先 `--prefix B_` 用 PROBE 四候选对齐设备语义；有证据再开 S013。

## 2026-11-28（S012 B_ 云结果）

- `build.sh -j8 -e` PASS；`s012_probe_matrix --prefix B_` → PROBE=156。
- 裁决：`world_sum_count_sum` 156/156；多 count 时 `count_first` 不对；`world_first` 全灭。
- 结论：设备=正式核语义；废弃「改 count 取首元」除非系统/平台 golden 证明否则。
- 下一闸：`--prefix A_` / `C_`；可选 ACLNN 对照。

## 2026-11-28（S012 A_/C_）

- A_: 368 PASS / 4 FAIL；均为单点 ~1 ulp（new_var 或 invstd）。
- C_: 4 PASS / 10 FAIL；大 C 上数点 ulp，多数 sample_rule PASS。
- 结论：勿为这些 FAIL 改 Kernel；平台 WA 需系统 ACLNN / 下载工程。

## 2026-11-28（交接报告）

- 重写 `AI-HANDOFF.md`（截至 S012：已做/已否/开放假说/下一闸）。
- 新增 `HANDOFF-S013-PLATFORM-WA-PROMPT.md`（给其他 AI 整段粘贴）。
- 更新 `EXP_S012.md` 云测结案段。

## 2026-11-28（S014 云测裁决）

- 日志：`EXP_S014/20261128T034040Z-25903`。
- isolated OPP 全挂；original 可跑；f16≈系统；f32 native 分叉、fp16_input 对齐。
- 正式核未改；下一闸深挖 Q/f32 例值后再谈是否改量化策略。

## 2026-11-28（S013 漏测审计与独立对照工具）

- 用户要求继续探测，云端保持手动一键执行；本次不依赖平台下载工程。
- 确认 S012 B_ 只验证自定义核自身；旧系统 runner count shape 固定 1，漏 count[:W]、长整数归约及非连续视图。
- 确认旧 quant_trap 的量化后方差约 0.99；新增 sum=100 的真零方差复现，reference invstd=10000。
- 新增 72 例系统/custom 对照工具与一键脚本；CPU 旧源码归约模型出现 32768/28656、有限/NaN 分叉；尚非设备结果。
- Python 工具自检、两种 C++ 接口声明桩语法检查及 Bash 语法检查通过。正式七文件与 S008 一致。
- 下一闸：`CLOUD-S013.md`；实际 CANN 编译与设备执行待云端，日志独立归档 EXP_S013。

## 2026-11-28（S014：S013 系统执行失败后补正预检）

- 用户返回 S013：各构建阶段 0，系统在 EXECUTE 报 361001，未形成独立数值对照；保留失败，不认 PASS。
- 与成功 S010 对照发现 OPP 根、storageShape rank、保护区基址三项同时变化。修订诊断 runner 提供四种描述模式和底层错误记录；正式 Host/Kernel 不动。
- 新增 20 次小预检：2 个输入 × 2 个环境 × 5 种 runner/描述；两组 S010/canonical 都成功且输出一致后才恢复 31 例核心探测。
- 新工具也提取旧 S013 custom 的数值/写回异常，避免因系统不可比而漏掉已有证据。
- 本地工具自检通过；设备恢复结果仍待用户执行 `CLOUD-S014.md`。

## 2026-11-28（S015 四组量化隔离实验）

- 用户确认四组隔离实验；f32 输入/输出量化分别开关，f16 路径保持 S008；不改正式核，不交平台。
- 新增四副本生成器、26 例对照工具与一键脚本；使用 S014 已验证 original OPP，系统必需调用失败先停，再做四次独立构建。
- 本地真实副本生成/源校验、CPU 四策略、模拟 I/O、f16 字节检查与轴校准通过；CPU Q-trap 仅去输入 Quant 仍为 315.75，而全 f32 为约 315.8556。
- 正式七文件仍与 `140dbdf` 一致。S015 真实 CANN 编译、910B 和平台测试均未完成，下一闸 `CLOUD-S015.md`。

## 2026-11-28（S015 云测结案与 D 诊断副本）

- 读取用户 S015 控制台尾段，解析并交叉校验全部 104 条主调用和最终 summary；归档为尾段，未冒充完整云日志或原始 results.json。
- D 常规 f32 11/11 四输出零超差，A/B/C 为 0/0/2；D 全部 f32 15/17，说明只去输入或输出量化均不够。
- f16 四组 9/9 逐字节一致；相对系统仍有 eps=0 invstd17处、大C invstd30/new_var24处差异。D 极端 count 两例各 invstd3处差异仍保留。
- 全部执行成功，量化两轴校准通过，无保护区或输出初值依赖报告；不等于平台 PASS。
- 导出座位 `deliverables/S015_D_DIAGNOSTIC_REVIEW/` 七文件、最小 diff 和清单；正式 workdir 七源码未改。下一闸由用户决定 D 独立平台验证。

## 2026-11-28（S016 独立平台验证获确认）

- 用户已回复确认以 D 副本做一次平台验证；不再重复请求同一授权，正式 workdir 继续保留 S008。
- 校验固定 `20cf7d7` 七文件：本地、Git 对象和远端 raw 下载 SHA256 全部一致，七链接均 HTTP 200。
- 新增 `deliverables/SUBMIT_LINKS_S016_D.md` 固定版本上传清单及 EXP_S016；没有记录到实际平台提交，等待用户手动上传后的反馈。
- 下一闸只看真实总评和 5 个公开点精度；45 个隐藏点的 `*` 不解读为失败位置，不开性能。

## 2026-11-28（S016 上传指引）

- 已核对本机 `S015_D_DIAGNOSTIC_REVIEW` 七文件存在并打开目录；平台网页需用户账号上传。
- 等总评 + 公开点 1–5；结果前不改代码。

## 2026-11-28（S022 合规清洗）

- S021 平台拒收不合规/Debug；新建 `S022_R_PLATFORM_UPLOAD`：去 cstdio/snprintf 与 diagnostic 注释。
- 清单 `SUBMIT_LINKS_S022_R.md`；勿再传 S020 原包。

## 2026-11-28（S022 平台 Pass → 性能）

- 重传后总评 Pass；公开 1–5 Pass/0%；用时 ~12–15μs（最优 ~3.7μs）。
- STATUS→性能中；开 S023 有界优化；精度语义冻结。

## 2026-11-28（S016 平台失败 / S017 取证）

- 用户截图：公开点1 WA / 83.33%，点2–5 Skipped；记录失败，不推断隐藏45点。
- 停用 D 平台候选；正式 workdir 七文件仍与 S008 `140dbdf` 一致。平台恢复只需换回 S008 kernel header，六份其他源码相同。
- 开 S017：保留输入/输出量化，复用 S015 A/C 及旧15通道失败输入，区分原始计算和输出量化差异；不编译新核、不交新候选、不开性能。
- 已提供 `CLOUD-S017.md` 一键命令和无需重编译的诊断工具；本地自检、Python/Bash语法、七源码基线检查通过，云端真实审计和10次捕获待跑。

## 2026-11-28（S017云结果 / S018精确Div-Sqrt）

- S017跑次 `20261128T055554Z-1177` 完整执行：26例审计、10次设备调用无执行/保护区错误，样例0超差；四组15通道均0/7/0/8且A=q16(C)完全一致。
- 用户提取的原始位型已转录并对重建输入/reference核对：7个inv差1–2个fp32 ULP跨half中点，new_variance逐位符合fp32模型但不同于reference的fp64表达式。平台隐藏根因仍未证明。
- 新开S018，仅独立副本替换Div/Sqrt为整数IEEE最近偶数舍入，量化/EMA不变；主机254356组差分零失败。首次主机缺标准头的编译失败也归档。
- 云端仅需编译一份副本，运行样例+15通道四组+两个量化陷阱；不改正式核、不交平台、不开性能。命令见 `CLOUD-S018.md`。

## 2026-11-28（S018 invstd清零 / S019混合精度）

- S018云跑次 `20261128T060950Z-2402`：四组模板编译成功，7次调用无执行/保护区错，样例与量化陷阱全0；四组compact均0/0/0/8，invstd机制已证实，仍非平台修复。
- 进一步查明reference在NumPy 1.x下旧方差项为fp32、新项与相加fp64；整式double仍错3处。API float32属性不可恢复任意Python原值，直接提升仍差2处，碰撞例单列，不假装通用可逆。
- S019新增整数binary64与混合EMA，两份属性策略副本；121046组×6主机运算/转换及18606条实际NumPy期望零失败，首次标量提升边界导致的410条失败也保留日志。
- 本地副本/比较器模拟/签名/源码篡改/语法检查通过，真实CANN及30次小调用待跑；小例过闸后自动回归157例。正式七源码保持S008，不交平台、不开性能。命令见 `CLOUD-S019.md`。

## 2026-11-28（S019矩阵全过 / S020七文件打包）

- S019云 `20261128T063708Z-5103`：两份编译和30小例按policy通过；R四组compact四输出全0，矩阵145PASS/0FAIL/0ERROR/12PROBE，含C524289。属性碰撞反向2差继续单列，非平台PASS。
- 完整用户console已归档，逐条核对30小例、157矩阵及十份R已测源码SHA；正式workdir七源码仍S008。
- S020冻结R为七文件自包含候选，只内联helper；Host/Kernel本机预处理文本完全相同，独立scaffold无外置helper。byte门禁模拟正/负例、源码篡改及语法检查通过，均非设备数据。
- 下一闸只做七文件真实CANN编译+样例、15小例与大C输出对原R逐字节等价；完成前不建议上传，不覆盖正式核、不做性能。入口 `CLOUD-S020.md`。

## 2026-11-28（S020等价通过 / S021平台清单）

- S020云跑次 `20261128T070815Z-14525`：七文件独立CANN四组模板及build-e通过，样例四输出0/6；16例与原R四输出逐字节一致，无执行/保护区错误。完整用户console及解析已落盘。
- 固定七源码07d721e，本机/Git/raw SHA全部一致、七下载链接200；新增 `deliverables/SUBMIT_LINKS_S021_R.md`，建议人工一次平台验证。
- 本轮只更新说明和记录，七源码字节未改；完整七份须配套传，workdir仍是S008回退基线。尚未记录R的实际平台提交或结果，不能宣称WA已修。
- 下一步只收总评与公开5点精度；保持候选冻结，不推断隐藏45点、不做性能。
