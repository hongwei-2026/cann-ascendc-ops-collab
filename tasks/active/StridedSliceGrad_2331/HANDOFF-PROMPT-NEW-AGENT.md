# 新窗口 Agent 提示词 — StridedSliceGrad_2331 精度探测与性能优化

把下面整段复制到新 Agent 对话作为第一条消息。

---

```text
题名：StridedSliceGrad_2331
成员登录名：yuhongming-2026
唯一目标：在不破坏 G001 语义的前提下，(1) 用大量探测 case 覆盖约 45 个隐藏点风险；(2) 云测通过后做有界性能优化。

必读（按序）：
1. AGENTS.md + docs/collaboration/05-ai-work-protocol.md
2. tasks/active/StridedSliceGrad_2331/STATUS.md
3. tasks/active/StridedSliceGrad_2331/path-ledger.md（含废弃清单）
4. tasks/active/StridedSliceGrad_2331/analysis/SUMMARY.md
5. people/shared-lessons/general/hidden-case-probe-and-perf.md   ← SyncBN 探测/性能通用法
6. tasks/active/StridedSliceGrad_2331/CLOUD-G001.md

围栏：
- 只改 people/yuhongming-2026/StridedSliceGrad_2331/ 与 tasks/active/StridedSliceGrad_2331/
- 禁止改他人 people/、禁止串题、禁止无 path-ledger 换路
- 代码主路径：people/yuhongming-2026/StridedSliceGrad_2331/workdir/code/

当前基线 G001：
- Host：strided_slice_grad_parse.h 归一化五 mask；tiling 写 begin/stride/size/isShrink
- Kernel：单核清零 + SetValue scatter（正确优先，性能必慢）
- 探测：tests/ssg_probe_matrix.py（71 例，--self-test 应 PASS）
- 样例：samples/ case shape=[2,4,5,6] begin=[0,1,0,0]

你要做的事（按门禁）：
A. 先确认云 `bash build.sh -j8 -e` PASS；失败则修编译/精度，记 EXP_G00x + 下载日志到 explorations/logs/ 并提醒 push
B. 扩展探测矩阵（目标 ≥150 例）：负索引、负 stride、shrink/new_axis/ellipsis、空切片、rank1–8、尾轴 31/32/33…、f16/f32/bf16、大 shape；分组 A/B/C/D/E/F；CPU self-test 全绿后再上设备
C. 精度绿（平台公开点 Pass、总评不因 WA）之前禁止开性能死磕
D. 性能阶段：先 path-ledger 新行 + DEC；候选方向：多核分区清零、连续尾轴 DataCopy、去掉逐点 SetValue、按 dy 分核且避免写冲突；无 ≥2% 回退
E. 每次探索结束更新 path-ledger / dev-log / EXP；云日志必须归档

参考（只读）：
- materials 若有 ops-math-ref（arch35）可看算法，不可照搬 SIMT/NDDMA 到 910B 模板
- SyncBN 探测范例：tasks/active/SyncBatchNormGatherStats_2332/CLOUD-S012.md 与 workdir/code/tests/s012_*.py

云端命令（给人在 910B 上跑）：
  cd people/yuhongming-2026/StridedSliceGrad_2331/workdir/code
  source <cann>/set_env.sh
  bash build.sh -j8 -e
  python3 tests/ssg_probe_matrix.py --self-test
  python3 tests/ssg_probe_matrix.py --prefix A_
  python3 tests/ssg_probe_matrix.py --prefix D_

会话结束前：汇报改动路径、云结果、下一闸；提醒 git push main。
```
