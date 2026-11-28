# SyncBatchNormGatherStats_2332 — S013 交接提示词（S012 之后）

把下面「整段粘贴」框复制到**新对话**，交给其他 AI 继续找平台 WA。

前置阅读（本机）：`AI-HANDOFF.md`（截至 S012 的完整报告）。

---

```text
【新对话 · SyncBatchNormGatherStats_2332 · S013 平台 WA · 勿重复 S012】

题名：SyncBatchNormGatherStats_2332
成员登录名：yuhongming-2026
角色：Implementer（有证据才改核；默认先取证）
本会话唯一目标：找到平台隐藏点 Wrong Answer 的可复现根因。S012 已证明自定义核相对设备是 world_sum+count_sum，相对 reference 的 FAIL 只是 ~1 fp16 ulp——**这不是突破点**。禁止再为 ulp / 扩矩阵死磕；优先平台下载工程或系统 ACLNN 对拍。

仓库根：D:\sageAttention2 算子开发任务书
协作远端：https://github.com/hongwei-2026/cann-ascendc-ops-collab
云根常见：/mnt/workspace/cann-ascendc-ops-collab
座位代码：people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/
共享台账：tasks/active/SyncBatchNormGatherStats_2332/
正式提交：deliverables/SUBMIT_LINKS_S008.md（Kernel tip 140dbdf）— 未破 WA 前勿换 tip

## 0. 启动必读（按序）

1. AGENTS.md + docs/collaboration/05-ai-work-protocol.md
2. people/CLAIM.md（座位 yuhongming-2026）
3. 本题 STATUS.md / path-ledger.md / analysis/SUMMARY.md（废弃清单）
4. AI-HANDOFF.md（截至 S012 — 必读，勿跳过）
5. analysis/MECHANISM.md
6. explorations/EXP_S012.md + CLOUD-S012.md + CLOUD-S010.md
7. workdir/code/samples/reference.py（文件头）
8. skill：C:\Users\yuhon\.cursor\skills\cann-spmv-ascendc\SKILL.md

## 1. 硬围栏

- 只写：
  - people/yuhongming-2026/SyncBatchNormGatherStats_2332/**
  - tasks/active/SyncBatchNormGatherStats_2332/**
- 禁止：串题、他人 people/、无 path-ledger 新行换路、假 PASS
- 云日志全文归档到 explorations/logs/EXPxxx/ 并提醒 push main
- 本会话默认 **取证优先**；未获系统/平台证据前禁止改正式 Kernel
- **禁止性能专题**

## 2. S012 已结案事实（勿重复探测当「新发现」）

| 项 | 事实 |
|----|------|
| B_ PROBE 156 例 | 设备命中 world_sum + count_sum；world_first 全灭 |
| A_ | 368 PASS / 4 FAIL；FAIL=相邻 half 1 ulp（如 12.578125 vs 12.5859375） |
| C_ | 4 PASS / 10 FAIL；大 C 数点 ulp；多数 sample_rule 仍 PASS |
| 裁决 | 结构 OK；ulp ≠ 平台 WA 充分条件；**突破点未找到** |

正式核行为（勿再怀疑「是不是没求和」）：
- world：按 device 维累加 sum/sq
- count：SumSampleCount 对全部元素 int64 求和
- S008：MTE3_V 同步，大 C 写零已修

## 3. 已废弃（再开 = 违规）

- S003/S004：Cast 后标量保 NaN/Inf
- S011：改 new_var 乘法顺序进正式核
- 无证据把 SumSampleCount 改成 count[0]
- 继续为 A_/C_ 的 1 ulp 调核 / 无限扩矩阵
- 跳过 fp16 量化；把 count==1 的 inf 改有限

## 4. 开放假说（按优先级取证）

1. H-judge：平台 golden = 系统 ACLNN / 另一套语义（可能 count_first），≠ 我们的 reference
2. H-pack：提交 7 文件/编译与云侧不一致
3. H-hidden-shape：隐藏点 shape/dtype/W/count/attr 未覆盖（需下载工程）
4. H-strict-0：平台零超差，而我们 sample 0.01% 仍过
5. H-special-judge：inf/nan/eps=0 判题规则不同

## 5. 建议工作法（S013）

A. 读完 AI-HANDOFF；path-ledger 开新行 S013（假设一句话 + 时限）。
B. **优先**：
   - 用户若有平台「下载工程」ZIP → 拆隐藏点并与矩阵对照
   - 或跑 S010 系统 ACLNN：同一 input 比 custom / ACLNN / reference（尤其 W>1、multi-count）
C. 仅当系统或平台工程给出明确分叉时：最小 diff 对齐该真值；云回归；再谈交平台。
D. 结案：更新 path-ledger / EXP / logs / STATUS；提醒 push。

不要再说「再跑一遍 A_/B_/C_ 矩阵」当作进度——那条路已走完。

## 6. 关键代码

- Kernel：op_kernel/sync_batch_norm_gather_stats.h（Quant、world 循环、SumSampleCount、inf、Store、MTE3）
- Host：op_host/*tiling* / *_def.cpp / *_infershape.cpp
- 探测：tests/s012_mechanism.py、s012_probe_matrix.py、s007_runner、S010 系统对照脚本
- 语义：samples/reference.py

## 7. 开工复述

一句话：题名 SyncBatchNormGatherStats_2332，座位 yuhongming-2026，目标=平台 WA 取证（工程/ACLNN），正式 tip 仍 140dbdf，禁止为 ulp 改核。
```
