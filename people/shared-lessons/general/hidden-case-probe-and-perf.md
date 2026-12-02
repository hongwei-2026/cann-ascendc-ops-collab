# G03 — 隐藏点探测 + 性能：从 SyncBN 提炼的通用办法

适用：平台约 50 点、仅 5 公开、45 隐藏；精度 WA / 性能慢于最优。来源：`SyncBatchNormGatherStats_2332` S007–S022。

## 1. 精度探测（先于改核）

1. **冻结正式核**：探测脚本独立，不把半成品语义写进 tip。
2. **矩阵分层**（前缀分组，可只跑一类）：
   - `A_` 公开同类 / dtype / 属性边界 / 对齐临界（15/16/17、31/32/33…）
   - `B_` **语义分叉 PROBE**（多卡、多 count、多义归约）——用候选 golden 对照，不是直接判 PASS
   - `C_` 大 shape / 尾块
   - `D_` 混合压力（mask×stride×dtype）
3. **双真值**：自写 `reference.py` +（有则）系统 ACLNN / TF / 内置算子；三者分歧时记 PROBE，禁止假装 PASS。
4. **ULP / 量化陷阱**：fp16 二次 Cast、最短十进制 attr、IEEE 位型重建；公开点 1ulp 不等于隐藏根因。
5. **平台反馈纪律**：隐藏点 `*` 不可见 → **不推断失败位置**；只看总评 + 5 公开点。
6. **下载工程**：能下则拆隐藏 shape/attr 进 `explorations/`；不能下就扩矩阵 + 系统对拍。

## 2. 性能（精度绿之后）

1. 先 **DEC/止损**：对标最优公开点 μs；无 ≥2% 收益回退。
2. 小 shape 冒烟 ≠ 性能门禁；单独建 perf case。
3. 禁止重开已废弃精度补丁「顺便再试」。
4. 路径：多核 / UB 切片 / 去掉 SyncAll / 连续维 DataCopy；每条路先 `path-ledger` 再改。

## 3. 云上闭环

```text
build.sh -j8 -e          # 首点冒烟
python3 tests/*_probe_matrix.py --prefix A_
# 回传 summary/runner.log → explorations/logs/EXPxxx/ → push main
```

平台上传包禁 `printf`/`snprintf`/诊断；旧 libstdc++ 慎用 `std::to_chars`。

## 4. 交接给新算子时最少交付

- `tests/<op>_probe_matrix.py`（≥50 例，可 `--self-test`）
- `CLOUD-*.md` 一键命令
- `path-ledger` 当前行 + 废弃清单
- 正式 workdir 七文件哈希/说明
