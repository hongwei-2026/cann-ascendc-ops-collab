# EXP_S012 — 机制打通 + 隐藏点大规模探测

## 动机

S008 交平台仍 WA。S009–S011 证明余差多为 1 ulp / 乘法顺序，**不足以解释**可见点后整段隐藏失败。  
需：(1) 把算子机制写死；(2) 用远超 C=6 冒烟的矩阵逼近隐藏点，尤其 **W>1 / multi-count**。

## 本机已完成（无 910B）

| 项 | 结果 |
|----|------|
| `analysis/MECHANISM.md` | Host/Kernel/reference 分叉全图 |
| `tests/s012_mechanism.py --self-test` | PASS；扫描 54 个分叉场景 |
| CPU 分叉摘要 | **14/54** 正式核(sum,sum,fused) 与 reference/折叠 reference 不一致；集中在 `count` / `world` / `mismatch` |
| `tests/s012_probe_matrix.py --self-test` | PASS；**546** 例（A 372 / B 156 / C 14 / D 4；oracle 386 / PROBE 160） |

关键证据（CPU）：

- `counts=[50,50]`、`W=2`：正式「count 求和」vs「取首元」→ 四输出几乎全通道不一致。  
- `W∈{2,3,4,8}` 且每卡 count 相同：若平台 golden 用 count[0] 而非 sum，会系统性 WA。  
- `W>1` 且仅 `counts=[100]`（全局 n）：与折叠后 reference 仅有少量 ulp 级差，不是主嫌疑。  
- 乘法顺序 fused/split：相对 count/world 语义是次要分叉（S011 已否决进正式核）。

## 待 910B

见 `CLOUD-S012.md`：先跑 B_ PROBE（对照 ACLNN/系统），再 A_/C_ 回归；全文 log 归档 `explorations/logs/EXP_S012/`。

## 结论（截至本机）

隐藏 WA 的最高优先级假说仍是 **H-count / H-world**，不是继续抠 ulp。  
正式提交基线暂不改（S008 / `140dbdf`），直到设备裁决某一候选语义。
