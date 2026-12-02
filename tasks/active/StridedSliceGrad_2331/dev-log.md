# dev-log — StridedSliceGrad_2331

## 2026-12-02（开题 G001）

- 从模板 ZIP 建 `people/yuhongming-2026/StridedSliceGrad_2331/workdir/code`
- 修 OpDef：INT32/INT64 × FP16/FP32/BF16；tilingKey 按 **dy** dtype
- Host：`NormalizeStridedSlice` + InferShape InputsDataDependency
- Kernel：单核 Duplicate 清零 + SetValue scatter（无 SyncAll）
- `tests/ssg_probe_matrix.py` 71 例 CPU PASS
- 经验升格：`people/shared-lessons/general/hidden-case-probe-and-perf.md`（G03）
- 下一闸：云 `CLOUD-G001.md`

## 2026-12-02（G001b 云样例 segfault）

- 云：编译 PASS；`sample` Segmentation fault（数据已生成）
- 修：`TilingInputsDataDependency` + `SetDataSize`；kernel MTE3_S；sample 阶段日志
- 台账：`explorations/EXP_G001.md`；path-ledger G001b
- 下一闸：云复跑 `-e`；绿后再探测

## 2026-12-02（G001c ValueDepend）

- G001b 复跑仍崩在 GetWorkspaceSize
- 根因：缺 ValueDepend → 应用 aclIntArray，样例传 Tensor 导致 segfault
- 改 def ValueDepend + sample IntArray；推送后云 make_clean -e

## 2026-12-02（G001c 绿 + G002 扩探测）

- 云 `-e`：**PASS: y.bin**（mismatched=0/240）
- 探测矩阵扩到 **197** 例，本地 `--self-test` 全 PASS（含 f16/f32/bf16 名、负 stride、五 mask、rank1–8）
- 下一闸：云跑探测；平台精度；未绿不开性能

## 2026-12-02（G002 云探测半步）

- 云 `git pull` GnuTLS -110 失败 → tip 仍 71 例
- 旧矩阵：A_ 21/21、D_ 7/7 PASS；`build_e.log` 已 cp 到 logs/EXP_G001
- 下一闸：云重试 pull 拿到 197；日志 commit push main

## 2026-12-02（G002 云 197 绿）

- 云 self-test：`cases=197 PASS=197`
- 云归档 commit `29c902b`（build_e + probe_A/D）；`git push` 鉴权失败
- 下一闸：把该 commit 弄上 origin；平台精度试交

## 2026-12-02（协作约定：云贴结果 / 本地 push）

- 云机无 GitHub 写权限；约定：人贴终端结果 → AI 落盘 `explorations/logs/` → 本机 push main
- 已用粘贴归档 EXP_G001：SOURCE.json + sample_e_tail + probe_A/D + selftest_197
- 云上可：`git fetch origin && git rebase origin/main` 对齐；不必再 push

## 2026-12-02（G001c_R 平台精度包）

- 冻结 `deliverables/G001c_R_PLATFORM_UPLOAD/`（host4+kernel4，含 parse.h）
- 清单：`tasks/.../deliverables/SUBMIT_LINKS_G001c_R.md`
- 等人上传后贴总评+公开 5 点；未绿不开性能

## 2026-12-02（G001d 平台 bad_alloc）

- 平台：Runtime Error，`std::bad_alloc`，点1 挂、2–5 Skip
- 根因：ValueDepend → aclnn 要 IntArray，平台样例仍 Tensor
- 修：去掉 ValueDepend；样例回 Tensor；刷新上传包；EXP_G001d
- 下一闸：重传 7 文件

## 2026-12-02（G001e InferShape）

- 去 ValueDepend 后平台仍 RE
- 修：InferShape 不写 -1、只依赖 shape；tiling workspace 16MB
- 请重传；若仍挂请贴执行 log / 下载工程

## 2026-12-02（G002b 独立对拍与证据纠偏）

- 编译实际 Normalize/tiling 打包/MapDyToY，对比 NumPy 原生坐标：14,421 例无差异；明确不包含设备执行或 BF16 验证。
- 修 NumPy golden：负步长空切片哨兵、new_axis 错删原有 singleton；同集 ERROR 1,784→0，旧 self-test 197/197；修前失败已无损归档。
- G001e 七文件 26/26 静态核对；保留既有补丁，无新增正式 Host/Kernel 修改；用户说明已重传，结果待归档。
- 性能：旧设备样例日志无 μs；交接的 3.45–3.72 μs 为最优范围，未当本实现用时；下一闸取 G001e 原日志，不开 G003。

## 2026-12-02（G002c 云设备探测工具）

- 写真实 Tensor ACLNN runner：三值类型×两索引类型、真实 BF16/宽 INT64、空/标量、非连续 dy、GM guard，逐例隔离保留崩溃现场。
- 完整集 670 例生成成功；14 项本地工具测试通过。C++ 仅 stub 头语法检查，尚未 CANN 编译或运行 NPU。
- 精度全绿后可选 msprof，严格区分真实核耗时与 Host wall time；失败自动打包原始证据。
- 下一闸：CLOUD-G002c 一段云命令，回传 EVIDENCE_ARCHIVE；正式 Host/Kernel 与七文件不变。

## 2026-12-02（G002c 真实云失败 / G002d 取证工具）

- 原样归档用户云终端粘贴与来源 SHA256：6aa8678，CANN/runner 编译成功；旧 Tensor 样例 GetWorkspaceSize SIGSEGV；矩阵 6 RUNTIME_ERROR / 132 BLOCKED，未采时。
- 明确 G001e 在该云构建未解决入口崩溃；六例具体信号/阶段与平台重传结果尚未取得，不推断同因或隐藏点位置。
- 先登记 G002d 假设与判据，再写独立取证脚本；复用原 runner/vendor，打印六例详情，保留库绑定、生成源、SHA256、gdb 栈和完整归档。
- 本地 9/9 工具测试通过，含真实本机合成 C++ SIGSEGV 的 gdb 命令验证；不属于 NPU 精度。正式 Host/Kernel 与七文件无新增修改。
- 下一闸 CLOUD-G002d 云取栈；拿具体帧后再登记最小补丁，继续关闭 G003。

## 2026-12-02（G002c 第二次重跑 / G002d 自动配对）

- 新粘贴仍为 6aa8678 的 G002c 重跑，云目录改为 152154；构建成功，6 RUNTIME_ERROR / 132 BLOCKED，没有取证栈或核时间。原文独立归档，不覆盖首轮。
- 先补登记，再消除旧命令固定 150300 的配对风险：默认从原 runner 的 CMakeCache 解析对应 vendor；显式目录冲突即拒绝，构建记录随归档保留。
- 当前 13/13 本地工具测试通过；正式 Host/Kernel 与七文件未变。
- 下一闸执行修订 CLOUD-G002d，回传 RESOLVED_CODE、六例详细错误、loader 绑定和 gdb 栈；不再重复全量构建获取相同汇总。

## 2026-12-02（G002d 取到真实栈 / G001f 修复候选）

- 诊断尾部原样归档：六入口均 GetWorkspaceSize / -11；首例在自定义 ReadInts<int> 对设备地址0x12c0c0015040执行ldr时SIGSEGV。内部JSON throw后仍继续，不能当最终根因。
- 先登记G001f，再移除Host输入值解引用，设备按真实INT32/INT64读取原始Tensor并运行原归一化；保留Tensor ABI、单核清零/scatter及16MiB workspace。
- 本地实际kernel头+CPU API桩15,091例无差异；32项工具测试通过（G001f针对性5项、Host15断言）。原Normalize/Map/Clear/Scatter函数体未变；原始和逐例压缩证据均保留。
- 新G001f七文件候选同源，旧G001e包不动。InferShape要求调用者给定完整已知输出形状；未做CANN/NPU或平台通过声明，无核μs。
- 下一闸CLOUD-G001f新构建+真实670例，SSG_PROFILE=0；回传完整日志/归档，未绿不开G003。

## 2026-12-02（G001f 云Git TLS中断 / 离线交付）

- 用户命令在git fetch origin main报GnuTLS -110，尚未创建新工作树、构建或测试；不记为算子失败，内联输出转录已归档。
- 冻结c81df42，生成763297字节离线Git bundle，基于云已知6aa8678；verify/list-heads通过，版本及SHA256入manifest。包本机交付，二进制不入仓。
- 原源码及七文件不变。在线命令改为先检查本地提交，离线命令无需GitHub/TLS下载；下一闸仍是670例真实设备精度，不开性能。

## 2026-12-02（G001f 全量 670 PASS）

- 根因：runner `ReadVector` `count>8` 误杀 dy rank9（`F_dense_031`）；改 25 后单例 PASS
- 全量：`/tmp/ssg2331_G001f_full_20261202_175817` → **670/670 PASS**，`precision_passed=true`
- EVIDENCE_ARCHIVE=`/tmp/ssg2331_G001f_full_20261202_175817.tar.gz`
- 下一闸：合入 runner 修补；平台交 `G001f_PLATFORM_UPLOAD`；不开性能

## 2026-12-02（G001f 云端首次完整矩阵：一例 Runtime Error）

- 用户云机实际检出并运行固定 c81df42；CANN/910B 构建成功，旧 Tensor 样例 `mismatched=0/240`。
- 真实 ACLNN 矩阵 670 例：669 PASS，唯一 `RUNTIME_ERROR` 是 `F_dense_031`；profile 按门禁阻断，pipeline returncode=1。
- 将完整粘贴输出原字节归档，SHA256 `c3655b4705b0137f04294ff51c73717bc9c491279195405b3d44b4712ce42097`。控制台没有失败 runner 的 returncode/stdout/stderr；从 c81df42 源码重建参数只标记为线索，不当作根因。
- 下一步从云 EVIDENCE_ARCHIVE 提取该例 case/result/runner stdout/stderr；拿到错误阶段再决定针对性复现或最小补丁。未改 Host/Kernel，精度未全绿，不开性能。
