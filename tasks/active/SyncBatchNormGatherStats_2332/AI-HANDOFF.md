# AI 交接：SyncBatchNormGatherStats_2332（截至 S012）

> **S020已通过 / S021平台验证入口（最新）**：云 `20261128T070815Z-14525` 七文件工程四组模板独立CANN编译通过，`build -e`四输出0/6；原15小例和C524289全部EXECUTED/bytes_equal=true，无执行/保护区错误，`all_sixteen_byte_identical=true`。七文件包与S019 R等价已经验证。S021建议人工一次试交，入口 `deliverables/SUBMIT_LINKS_S021_R.md`；七源码固定 `07d721ef9dcd2d586025045e84e6a9bcc1cd07fb`，本地/Git/raw SHA一致，七链接200。**完整传七份，Host tiling和tiling_data.h也要配套；使用S020_R_PRECISION_REVIEW，workdir仍是S008回退基线。** 目前未记录R实际提交或平台结果，不再在结果前改候选，不开性能，不将145PASS/12PROBE或属性碰撞视为平台PASS。以下“待云测/暂不上传”是历史闸门，已经完成。

> **S019已云测通过reference矩阵 / S020最新闸**：跑次 `20261128T063708Z-5103`，云NumPy1.26.4；F/R两份CANN编译和各15小例按各自policy判据通过。F对原reference的四组compact仍各差variance2，R四组全部0；R矩阵完整157条为 **145PASS/0FAIL/0ERROR/12PROBE**，含C524289。属性碰撞反向2差仍在，不能把PROBE或全部Python原值算PASS。完整用户console已归档并逐条解析，十份R源SHA与本地模板一致。S020仅内联同一R helper形成自包含七源码，保存到座位 `deliverables/S020_R_PRECISION_REVIEW/`。Host/Kernel本机预处理文本一致（空CANN头只作展开比较），源码篡改及输出byte门禁自检通过，真正CANN编译和16例对旧R逐字节等价尚待云测。入口 `CLOUD-S020.md`；此时不自动提交平台、不覆盖正式S008，不开性能。

> **S018成功取证 / S019最新闸**：云 `20261128T060950Z-2402` 四组CANN模板编译成功，7次调用无执行/保护区错误，实际样例/量化陷阱全0，四组compact均从0/7/0/8变为0/0/0/8。精确Div/Sqrt消掉了本组invstd误差，尚未改正式核。S019新发现必须读EXP_S019：NumPy 1.x中reference的旧方差项先按float32运算，新项及最终相加float64；整式double仍错3处。API momentum=float32(.1)与原Python .1信息不等，直接将API值提升double仍有2处差。S019实现整数binary64及真实混合精度，两份属性解释副本：F=实际float32值提升，R=最短回转十进制。R只是诊断假说，不能还原任意原Python值；用同API不同golden的碰撞例明确报告。主机121046组×6运算和18606条实际NumPy表达式对照零失败；真实CANN/910B待跑。小例过闸才跑157例；正式七源码仍S008，不交平台。入口 `CLOUD-S019.md`。

> **S017已云测 / S018当前闸（最新）**：跑次 `20261128T055554Z-1177`，26例审计、5组/10次设备调用完整，无执行或保护区错误。真实样例0/0/0/0；15通道四组均0/7/0/8且A=q16(C)逐值一致。用户提取的原始位值证实：7个inv差1–2 fp32 ULP，跨half中点；new_variance与fp32模型逐位一致，8个最终差来自reference中fp64表达式。之前“ulp不是根因”不能继续当结论。S018只在独立S008副本替换Div/Sqrt为整数实现IEEE最近偶数舍入，量化和EMA顺序不动；主机254356组差分通过，真实云编译/设备结果待跑。它只验证inv机制，不解决已知variance差异，不进正式核、不交平台。见 `CLOUD-S018.md`、EXP_S017、EXP_S018。

> **S016 失败 / S017 当前闸（优先于下文）**：用户截图确认 D 试交公开点1 **WA / 83.33%**，点2–5 **Skipped**，隐藏点未知。D 平台路线已废弃，停止使用 `SUBMIT_LINKS_S016_D.md` 的候选。正式 workdir 七文件始终为 S008 `140dbdf`，不需要 Git 回滚；平台恢复只需换回 S008 kernel header（六份其他源码相同）。S008 隐藏 WA 仍未解决。S017 仅复用已有 A/C 诊断副本，提取 reference 比较并在旧 15 通道复现上采集量化前输出，不编译新核、不提交新候选。已有 1 ulp 误差是否造成平台 WA 仍未排除；后续候选必须先过已知公开样例回归。完整记录见 EXP_S016 / EXP_S017。

> **S016 当前授权**：用户已确认独立 D 平台验证，无需再次询问是否允许这次验证。`deliverables/SUBMIT_LINKS_S016_D.md` 提供固定 `20cf7d7` 的七文件入口；本地/Git/raw SHA256 全核验通过，七链接 HTTP 200。正式 workdir 保留 S008。当前没有记录到实际平台提交或结果，等待用户手动流程反馈；不得写已提交/PASS。S015 四例残留问题仍开放。下文“D 平台验证待用户决定”属于授权前历史状态。

> **S015 已云测（当前结论）**：跑次 `20261128T043923Z-1743`，D 的 11 个常规 f32 例对系统原生四输出均零超差，A/B/C 为 0/0/2；D 全部 f32 为 15/17。f16 四组 9/9 逐字节一致，但相对系统 eps=0 与大 C 仍有差异，极端 count 两例也未解决。D 总共 22/26 严格零超差，不能称全绿。已导出座位 `deliverables/S015_D_DIAGNOSTIC_REVIEW/` 供审核；正式 workdir 仍 S008，未自动提交平台。用户此前只授权诊断副本，下一步 D 平台验证仍由用户决定。日志尾段与提取 JSON 见 EXP_S015 对应跑次；原始完整云归档仍在云端。下文“待云测”为历史准备状态。

> **S015 当前闸**：S014 已确认 original OPP 可执行、isolated 全失败。用户已授权 f32 输入/输出量化四组隔离实验，见 `CLOUD-S015.md` / `explorations/EXP_S015.md`。A 保留 S008，B 仅去输入量化，C 仅去输出量化，D 两端均 f32；f16 四组对 A 逐字节检查。仅诊断副本，正式七文件仍 `140dbdf`，未自动提交平台。新工具本地验证完成，真实四组 CANN/910B 结果待跑。下文 S014 待预检及“未授权量化”等语句为历史状态，不覆盖本次限定授权。

> **S014 当前闸**：S013 云构建全通过，但 system 在 EXECUTE 报 361001，无可用独立对照。先按 `CLOUD-S014.md` 做 20 次小预检，区分 OPP 根、storageShape rank 与分配基址，双输入 S010/canonical 都成功且输出一致才续跑核心探测；不要再直接重跑 72 例。已有 custom 结果另行提取，不等于全绿。正式七文件仍 S008。详见 `explorations/EXP_S014.md`。

> **2026-11-28 S013 更新（优先于下文 S012 结论）**：用户授权补探测，72 例独立 custom/系统 ACLNN 工具已准备，尚未云测。先读 `explorations/EXP_S013.md` 和 `CLOUD-S013.md`。B_ 只证明自定义核自身 sum/sum；不能据此裁决系统或平台语义。新发现 count[:W] 候选、旧系统 runner count 固定 1、S012 量化陷阱实际方差约 0.99、长整数归约和非连续输入等覆盖缺口。CPU 旧源码计数模型出现明显分叉，待设备验证。平台工程不可获取，直接走系统接口取证。正式七文件仍与 S008 `140dbdf` 一致。下文保留为 S012 历史交接，不能把“ulp 无关”或“结构已否”当作平台已证事实。

> **给接手 AI**：平台仍 **Wrong Answer**；S012 **没有找到突破点**。  
> 下文写清：已做、已否、勿再做、下一闸。读完再改代码。  
> 可直接开新对话的粘贴稿：`HANDOFF-S013-PLATFORM-WA-PROMPT.md`

---

## 0. 一句话现状

| 项 | 事实 |
|----|------|
| 座位 | **只写** `people/yuhongming-2026/SyncBatchNormGatherStats_2332/` |
| 正式提交 | **S008 / Kernel tip `140dbdf`** → `deliverables/SUBMIT_LINKS_S008.md` |
| 云侧 | 样例 PASS；S007/S008 修过大 C 写零；S012 证实设备语义 = **world 求和 + count 求和** |
| 平台 | 可见点 1–5 Pass；隐藏点起 WA（约 50 点总量） |
| S012 结论 | **相对本地 reference 的 FAIL = ~1 fp16 ulp，不是结构 bug** → **不能解释平台 WA** |
| 突破点 | **尚未找到** |

---

## 1. 题是什么

算子：`SyncBatchNormGatherStats`（AscendC，910B）。

输入 `total_sum` / `total_square_sum` / `sample_count` + running `mean`/`variance` + attr `momentum`/`eps` →  
输出 `batch_mean` / `batch_invstd` / `new_mean` / `new_variance`。

权威语义文档：

- `workdir/code/samples/reference.py`（文件头必读）
- `analysis/MECHANISM.md`（Host/Kernel/reference 分叉全图，S012 写）

### 精度铁律（破了必挂）

1. 浮点输入先 **fp16 量化**再算（声明 fp32 也会走同一套）。
2. 中间 **fp32**；输出再落 **fp16 网格**（new_* 存 float 但值在 half 网格）。
3. `count==1` → `n/(n-1)=+inf`；**勿改成有限值**。
4. `new_mean` / `new_variance` OpDef 恒 **float**；`batch_*` 与输入同 dtype。

---

## 2. 路径与仓库

| 用途 | 路径 |
|------|------|
| 代码 | `people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/` |
| 台账 | `tasks/active/SyncBatchNormGatherStats_2332/` |
| 机制 | 本题 `analysis/MECHANISM.md` |
| 探测脚本 | `workdir/code/tests/s012_*.py`、`s007_runner`、`s010_*` |
| 云命令 | `CLOUD-S012.md`、`CLOUD-S010.md`、`CLOUD-RUN.md` |
| 协作仓 | `https://github.com/hongwei-2026/cann-ascendc-ops-collab` |
| 云根 | `/mnt/workspace/cann-ascendc-ops-collab` |

**禁止串题**（QuantUpdateScatter / ConfusionTransposeD / PRelu 等）。

---

## 3. 时间线（S001–S012）

| 路 | 做了什么 | 结果 | 对平台 WA |
|----|----------|------|-----------|
| S001 | 开题 + ZIP + SUMMARY | 定稿 | — |
| S002 | 基线云 `-e` | PASS；平台可见 1–5 Pass，隐藏 WA | 基线 |
| S003/S004 | Cast 后保 NaN/Inf | 云 PASS；平台仍 WA；更慢 | **废弃，禁止重开** |
| S005 | 回退 S003/S004 | 完成 | — |
| S006 | `x/n` 向量 Div | 样例 PASS | 未解 WA |
| S007 | 157 例矩阵 + PROBE | PASS=144 FAIL=1（大 C 写零）PROBE 偏 sum/sum | 证据 |
| S008 | MTE3_V 同步防写零 | 大片零消失；余差 ~ulp；**现提交 tip** | 仍 WA |
| S009–S011 | ulp / 系统对照 / 乘法顺序 | S011 **不进正式核**；ulp≠平台充分条件 | 未破 |
| **S012** | MECHANISM + 546 例 A/B/C + 910B | 见下节 | **结构假说否掉；仍无突破** |

---

## 4. S012 云测硬证据（接手必读）

### 4.1 B_ PROBE（W>1 / multi-count）

- **156/156** 命中候选：`world_sum` + `count_sum`
- `world_first` 全灭；`count_first` 仅在 count 单元素时与 sum 并列
- → **设备自定义核按「world 维累加 + count 全部元素求和」工作，与正式 Kernel 一致**
- → 假说「Kernel 算错成 first」**已否**（相对设备自身语义）

### 4.2 A_ 边界/属性/dtype

- **368 PASS / 4 FAIL**
- FAIL 全是单点 ~1 ulp，例：
  - `new_variance`：`12.578125` vs `12.5859375`（相邻 half）
  - `batch_invstd`：`0.2537` vs `0.2534`
- 中等 C 下 1 点即可破 0.01% sample 规则 → `sample FAIL`

### 4.3 C_ 大 C

- **4 PASS / 10 FAIL**（严格 mismatched 计数）
- 大 C 上若干点 ulp；**多数仍 `sample_rule PASS`**
- 无「整段输出错 / 大片写零」模式

### 4.4 裁决

```text
结构正确性（相对设备 + 正式核语义）≈ OK
相对本地 reference 的余差 ≈ fp16 1 ulp
平台隐藏 WA 根因 ≈ 仍未知
```

**禁止**为 A_/C_ 这点 ulp 改正式 Kernel。

---

## 5. 已废弃 / 禁止重开

| 项 | 原因 |
|----|------|
| S003/S004 NaN 标量保活 | 平台仍 WA + 性能税 |
| S011 改 new_var 乘法顺序进正式核 | 无充分收益 |
| 无证据把 `SumSampleCount` 改成只取 `count[0]` | B_ 证明设备是 **sum**；改 first 会系统性偏离当前设备语义 |
| 继续扩矩阵抠 1 ulp 当平台根因 | S009–S012 已证不够 |
| 性能专题 / 双缓冲 / 追可见点 μs | WA 未绿前不开 |
| 跳过 fp16 量化、把 count==1 的 inf 改有限 | 必挂 |

---

## 6. 仍开放的假说（按优先级）

> 这些 **尚未被平台 golden 或系统 ACLNN 钉死**。本地/自定义核矩阵已到天花板。

1. **H-judge**：平台 golden **不是**我们的 `reference.py`，而是系统 ACLNN / 另一套舍入或 count 语义。  
   - 注意：自定义核 = sum/sum；若平台 golden = count_first 且输入 `[W]` 不等值，会整段 WA。  
   - **必须用平台下载工程或 ACLNN 同输入对拍裁决，禁止猜。**
2. **H-pack**：提交包/图侧与云测不一致（漏文件、Host tiling、InferShape、编译选项）。对照 `SUBMIT_LINKS_S008.md` 七文件。  
3. **H-hidden-shape**：隐藏点 shape/dtype/W/count/eps/momentum 组合从未出现在矩阵（需下载工程）。  
4. **H-strict-0**：平台对某些点要求 **零超差**（我们 sample 0.01% 仍过、平台仍判 WA）。需平台规则或同 case 系统输出。  
5. **H-special-judge**：`count==1` / NaN / Inf / eps=0 的判题规则与我们不同。

**已基本排除（相对自定义核）**：H-world 算成 first、H-count 算成 first、大片写零、纯 NaN Cast 吞没。

---

## 7. 下一闸（建议 S013，给接手 AI）

唯一目标：**拿到平台/系统真值证据**，再决定是否改核。

### 优先动作（有证据才改代码）

1. **下载平台工程**（比赛页「下载工程」）→ 拆隐藏点 shape/dtype/W/count/attr；写入 `explorations/EXPxxx`。  
2. **系统 ACLNN 对拍**（沿用 S010 runner）：同一 input，custom vs ACLNN vs reference；重点看 B_w2_equal / multi-count / 平台隐藏同类 shape。  
3. 若 ACLNN 与 custom 在「平台可能用的语义」上系统性分叉 → 最小 diff 对齐 **系统**（不是对齐我们的 reference 1 ulp）。  
4. 若工程证明 count 必须 first → 另开台账行，最小改 `SumSampleCount` 或 Host 折 count，云回归后再交平台。

### 明确不要做

- 不要再为 A_/C_ 的 1 ulp 调 Kernel  
- 不要 merge S011  
- 不要无平台/系统证据改 count→first  
- 不要重开 S003/S004

### 正式提交

在找到可复现、可解释的平台根因并修通之前：**继续交 S008 `140dbdf`**。

---

## 8. 关键产物索引

| 文件 | 内容 |
|------|------|
| `STATUS.md` / `path-ledger.md` / `dev-log.md` | 当前闸与历史裁决 |
| `analysis/MECHANISM.md` | 机制与分叉表 |
| `analysis/SUMMARY.md` | 开题定稿 + 废弃清单 |
| `explorations/EXP_S012.md` | S012 探索 |
| `CLOUD-S012.md` | 910B 探测命令 |
| `CLOUD-S010.md` | 系统接口对照命令 |
| `HANDOFF-S013-PLATFORM-WA-PROMPT.md` | **新对话整段粘贴** |
| `deliverables/SUBMIT_LINKS_S008.md` | 平台上传 7 文件 |

---

## 9. 给 Owner 的诚实结论

S012 把「自定义核是不是算错 world/count」问清楚了：**没有算错（相对设备 sum/sum）**。  
平台 WA **仍未破**；突破点不在继续本地扩样，而在 **系统/平台 golden**。
