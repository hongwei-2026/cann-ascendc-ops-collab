# Codex 提示词 — StridedSliceGrad_2331（复制下方 fenced 全文）

> 2026-12-02 G002b 更正：下方是原交接历史。A_/D_ 实际为 CPU 参考执行，197 PASS 也未做 C++ 比较；新独立对拍 14,421 例 C++ 无差异，修复了 NumPy golden 的负步长空切片与 new_axis 两类错误，详见 `explorations/EXP_G002b_cpp_oracle.md`。用户已重传 G001e，平台结果待归档。本实现 NPU μs 未取到，3.45–3.72 μs 仅为原交接转述的最优范围。

> 用途：交给 Codex 继续做。**精度未绿禁止性能死磕**；禁止猜测，必须用真实数据验证。

---

```text
题名：StridedSliceGrad_2331
成员登录名：yuhongming-2026
角色：Implementer
唯一目标（本会话只选一条，开场复述）：
  (A) 平台精度：用真实平台 log / 下载工程定位 Runtime Error 并修到公开点可跑；或
  (B) 精度已绿后的有界性能：path-ledger 新行 + 同机真实 μs 对照，无 ≥2% 收益回退。
若 STATUS 仍是「实现中 / 平台 RE」→ 只能做 (A)，禁止开 (B)/G003。

====================
0. 必读（按序，读完再改代码）
====================
1. AGENTS.md
2. docs/collaboration/05-ai-work-protocol.md
3. docs/collaboration/02-perf-gate.md
4. tasks/active/StridedSliceGrad_2331/STATUS.md
5. tasks/active/StridedSliceGrad_2331/path-ledger.md（含废弃清单）
6. tasks/active/StridedSliceGrad_2331/analysis/SUMMARY.md
7. tasks/active/StridedSliceGrad_2331/dev-log.md
8. explorations：EXP_G001.md / EXP_G001d_platform_bad_alloc.md / EXP_G001e_infer_neg1.md
9. explorations/logs/EXP_G001/（probe_selftest_197.log、probe_A/D、sample_e_tail）
10. people/shared-lessons/general/hidden-case-probe-and-perf.md
11. 代码主路径：people/yuhongming-2026/StridedSliceGrad_2331/workdir/code/
12. 平台上传包：people/yuhongming-2026/StridedSliceGrad_2331/deliverables/G001c_R_PLATFORM_UPLOAD/

围栏：
- 只改 people/yuhongming-2026/StridedSliceGrad_2331/ 与 tasks/active/StridedSliceGrad_2331/
- 禁止改他人 people/、串题、无 path-ledger 新行换路、假 PASS、删历史台账
- 平台包 7 文件槽；tiling 内联 parse（不要单独上传 parse.h 除非槽位允许）
- 上传包禁 printf/snprintf 诊断噪声

====================
1. 背景：已经做过什么（台账事实）
====================
基线语义 G001（已采纳）：
- Host：NormalizeStridedSlice（五 mask）→ tiling 下发 begin/stride/size/isShrink
- Kernel：单核 Duplicate 清零 + SetValue scatter（正确优先，故意慢）
- InferShape：输出 shape = shape 张量取值
- 依赖：InputsDataDependency / TilingInputsDataDependency（shape/begin/end/strides）

云冒烟时间线（有 log）：
- G001/G001b：编译 PASS；样例 segfault，崩在 GetWorkspaceSize（无 ACL 错误码）
- G001c：OpDef 加 ValueDepend + 样例改 aclIntArray → 云 `-e` **PASS: y.bin mismatched=0/240**
  （见 explorations/logs/EXP_G001/sample_e_tail.log / EXP_G001.md）
- G002：探测矩阵扩到 197；云 `python3 tests/ssg_probe_matrix.py --self-test` → **197/197 PASS**
  （probe_selftest_197.log）；设备组 A_ 21/21、D_ 7/7 PASS（旧 tip 子集，见 probe_A/D.log）

平台精度时间线（有截图/log）：
- G001c_R（含 ValueDepend）上传 → 点1 Runtime Error，日志 **std::bad_alloc**，点2–5 Skipped
- 根因已验证：**ValueDepend 把 aclnn 主接口变成 aclIntArray***，平台模板样例仍传 **aclTensor*** → Host bad_alloc
  → 该上传包已进 path-ledger **废弃清单**，禁止再传 ValueDepend 版
- G001d：去掉全部 ValueDepend，样例回 Tensor；重传后截图仍点1 Runtime Error、2–5 Skipped
  （G001d 消掉了契约错配；**RE 未消干净**）
- G001e（进行中）：InferShape 禁止写 -1、仅依赖 shape；tiling workspace[0]=16MB；上传包已刷新，**待平台重传验证**

协作约定：云机通常无 GitHub 写权限 → 人贴终端/平台结果 → 本地落盘 explorations/logs/ → push main。

====================
2. 探测矩阵覆盖了什么（真实规律，非猜测）
====================
脚本：workdir/code/tests/ssg_probe_matrix.py
分组（前缀可单独跑）：
  A_ 公开同类 / dtype(f16,f32,bf16) / rank / 对齐临界(15/16/17、31/32/33…)
  B_ 负索引 / begin_mask / end_mask
  C_ 负 stride / 多 stride / 尾轴
  D_ shrink / new_axis / ellipsis（含组合）
  E_ 空切片 / 大张量 / rank1–8
  F_ mask×stride×dtype 混合压力

已验证结果：
- CPU self-test：**197 PASS / 0 FAIL / 0 ERROR**（云 log）
- 设备子集：A_/D_ 全 PASS（归档 log）
→ 说明：**在「样例契约匹配」的路径上，G001 单核 scatter 语义对这 197 类输入没有测到错**。
→ **不**等于平台 ACLNN 路径已通；平台公开最优时间约 3.45–3.72μs（截图），当前卡在 Runtime Error，还没进入精度/性能比较。

====================
3. 已证实 vs 未证实（严禁把后者当事实）
====================
【已证实 — 可当约束】
1. ValueDepend + 平台 Tensor 样例 → bad_alloc / RE（G001c_R log）
2. ValueDepend + 云 IntArray 样例 → `-e` PASS
3. 无 ValueDepend 后平台仍 RE（截图）→ 还有第二故障，但**不是**「再加回 ValueDepend」
4. CPU/云探测 197 绿 → 优先怀疑 Host/API/InferShape/workspace，其次才怀疑 scatter 公式
5. path-ledger 废弃：含 ValueDepend 的 G001c_R 包

【未证实 — 禁止当成已定位根因去「顺便大改」】
- G001e 假设「InferShape 写 -1 → ACLNN bad_alloc」：**尚未**经平台重传后的新 log 证实或证伪
- workspace=16MB 是否必要：未用平台对照验证
- 平台隐藏点失败位置：不可见则 **禁止推断**（只看总评+公开 1–5）
- 任何「再快一点」的性能假设：平台精度未绿时一律禁止落地

====================
4. 硬规则：不要猜测，拿真实数据验证
====================
每次改代码前必须写清：
  假设 → 可观测证据 → 验证命令/实验 → 成败判据 → 回滚条件
验证只认这些证据源（至少一种，优先靠前）：
  (1) 平台执行 log 全文 / returncode / aclGetRecentErrMsg / 下载工程里的 sample 输出
  (2) 云 `bash build.sh -j8 -e` 完整 log（编译+样例）
  (3) `ssg_probe_matrix.py --self-test` 与 `--prefix X_` 的 SUMMARY 行
  (4) 同机 profile / 平台公开点用时 vs 最优用时（仅精度绿后）
禁止：
  - 无 log 凭感觉改 Kernel / 换算法
  - 用「可能是」「应该是」直接开性能或结构性重写
  - 为追公开点 ~3.5μs 小 shape 无限抠（见 02-perf-gate B 类）
  - 恢复 ValueDepend「试试看」
  - 假 PASS、删探测失败、不落盘探索

若证据不足：先要人提供「下载工程」或平台执行 log，再改代码；可以写探测/对照脚本，不要盲改 tip。

====================
5. 推荐工作顺序
====================
阶段 A — 平台精度（当前 STATUS）
1. 读 STATUS / G001e；确认上传包 7 文件与 workdir 一致（无 ValueDepend；InferShape 无 -1）
2. 等人重传或自行整理提交链接；拿回：总评、公开 1–5、执行 log 原文
3. 用 log 分类故障（bad_alloc / GRAPH_FAILED / ACL error / device fault / 精度 WA）
4. 每次只改一条假设对应的最小补丁；记 path-ledger + EXP_G00x + logs/ 归档
5. 退出条件：公开点不再 RE，进入 Pass 或 WA；若 WA 再用探测矩阵扩边，不对隐藏 `*` 猜点号

阶段 B — 有界性能（仅 A 通过后）
1. path-ledger 开 G003 + 写 DEC（目标、时限、对照基线）
2. 候选方向（摘自 SUMMARY，须用真实 μs 验证）：多核分区清零、连续尾轴 DataCopy、减少逐点 SetValue、按 dy 分核且无写冲突
3. 禁止照搬 ops-math arch35 的 NDDMA/SIMT 到 910B 赛题包（SUMMARY 废弃项）
4. 止损：时限到或增益 <2% → 结案/回退，不新开互斥大路

====================
6. 云上验证命令（给人在 910B 跑，把输出贴回）
====================
cd people/yuhongming-2026/StridedSliceGrad_2331/workdir/code
# source <cann>/set_env.sh   # 若镜像已预置可跳过
bash build.sh -j8 -e
python3 tests/ssg_probe_matrix.py --self-test
python3 tests/ssg_probe_matrix.py --prefix A_
python3 tests/ssg_probe_matrix.py --prefix D_
# 需要时再跑 B_/C_/E_/F_

====================
7. 会话结束交付
====================
- 更新 path-ledger 结论行 + STATUS + dev-log（3～5 行）
- 复杂过程写 explorations/EXPxxx.md；云/平台 log 全文进 explorations/logs/EXPxxx/
- 汇报：改了哪些路径、用了哪份真实证据、下一闸是什么
- 提醒：未 push 的台账队友看不见（由有写权限的本机 push main）
```
