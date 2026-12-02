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
