# EXP_S019 — NumPy混合精度与属性信息损失的隔离对照

2026-11-28，yuhongming-2026。正式七源码仍为S008 `140dbdf`，只写本题两个围栏目录，不开性能、不直接交平台。

## 起点与新增证据

S018四组compact均消掉invstd的7处差异，variance仍各8处。本轮没有重开S011的结合律试验，而是逐步核对实际NumPy表达式的数据类型。

本机NumPy 1.24.4与S017用户提取的15个原始reference位型一致：

- `n/(n-1) * mom * np.float64(batch_var)` 是float64数组，各步按binary64舍入。
- `np.float64(1-mom) * variance_q` 在NumPy 1.x的标量提升规则下是**float32数组**：先把标量舍入成float32，再做float32乘法。
- 两项相加被提升到float64，最终先float32，再half网格。
- 整个式子改成double，15通道仍有3处最终half错误。仅把真实API float32 momentum提升成double、其余按原混合规则算，仍有2处half错误（7、14）。

因此“全double即可修复”不成立。云端首先使用同一NumPy生成期望bin，并做主机逐位对照，环境提升规则不同就停止，避免把本机NumPy规则当作已证设备环境。

## 属性碰撞，不能假装可无损还原

Python `0.1` 与 `float(np.float32(0.1))` 分别约为0.1和0.10000000149011612。二者进入本题API后都是float32位型`0x3dcccccd`，Host也只取float32；reference却在15通道中产生2处不同的variance half输出。

这意味着任何只接收float32属性的核都无法同时满足所有相互冲突的Python float64原值。最短回转十进制只能是一种**明确标记的诊断解释**，不能声称恢复了任意原Python参数，不能未经验证放进正式核。

## 两份隔离副本

- **F_api_float**：将实际API float32 momentum精确提升到binary64。
- **R_shortest_decimal**：Host寻找能回转成同一float32位型的最短`%g`十进制数，再转binary64。Python侧采用相同搜索，主机自检核对两侧位型。

两份均保留S018的精确binary32 Div/Sqrt和输入/输出量化。`s019_ieee64.h`只用整数实现binary64加/乘/除及转换，按reference的真实混合规则计算variance；unbias使用count求和后保留的int64转binary64。`oneMinus`也按选定momentum解释计算再落float32，用于原有new_mean运算。count/world求和、dtype/shape、分核不变。

只修改独立副本的kernel、tiling源和tiling结构，新增诊断helper；正式七文件不变。两个属性策略分别编译，避免把属性解释与浮点指令精度混在一个未知开关中。

## 本地验证

- binary64实现对标准主机浮点：121046组，每组6类运算/转换，0失败。
- 实际NumPy表达式：18606条期望bin，含count0/1、2^24/2^53/2^63边界、正负值、次正规数及特殊值，逐位/NaN类对照0失败。
- 首次NumPy期望对照曾有410条失败，原因是NumPy 1.x的`min_scalar_type`以严格`abs(x)<3.4e38`选择float32，而不是FLT_MAX；已据实修正并保留完整失败stdout，最终零失败。这个常数属于NumPy提升语义，不是按用例修正数值。
- 两份副本生成/校验、量化锚点、15个小用例签名、篡改拒绝、Python/Bash语法通过。
- 模拟I/O只用于检查比较器、dtype、属性碰撞和闸门；明确标记**非设备结果**。证据见 `logs/EXP_S019/local/`。

## 云端顺序与闸门

1. 生成真实NumPy期望，主机差分必须零失败。
2. 编译F/R两份副本；各跑15个小用例：原S018的7个、两个属性碰撞例、6个接近1等属性用例，共30次调用。
3. 每份输出须与其**明确的属性解释**对应的reference零超差，输入/保护区不能有错，碰撞例在同一策略内应输出相同；同时完整记录对原Python值reference的差异。
4. R对13个非碰撞小例也全部零超差，才运行原157例：145条适用reference、12条PROBE。逐条记录严格及样例比例判据，不把PROBE计作PASS。

原Python属性碰撞例允许对原reference分叉，作为信息损失证据单列；不能把它们静默排除后称所有输入正确。若R严格矩阵通过，也只支持这批参数和该诊断策略，平台仍待独立验证。

以上为准备阶段记录。真实云测已完成，结果见下节；入口 `../CLOUD-S019.md` 保留用于复现，不自动覆盖正式提交版本。

## 云测结果（2026-11-28 更新）

跑次 `20261128T063708Z-5103`，云NumPy1.26.4。用户粘贴附件完整，工具一次显示截断不是附件截断。已将原文逐字节复制到 `logs/EXP_S019/20261128T063708Z-5103/console-from-user.log`，解析保存 `parsed-console.json`。30条小例与157条矩阵逐条核对完整，十份R已测源SHA与本地渲染完全相同；未把控制台解析冒充云端完整原始JSON。

云主机121046组×6运算/转换及18606条实际NumPy期望均0失败，混合精度fingerprint一致。两份候选各四组CANN模板编译成功，各15个小例无执行/保护区错误，对各自policy reference零超差。

- F四组compact：batch_mean/invstd/new_mean均0，new_variance对原literal reference各2差；对其API-float policy reference为0。
- R四组compact：四输出全部0；13个非碰撞小例对原reference全部零超差。
- 属性碰撞：F在literal例差2而promoted-f32例为0，R反之；同策略内两例输出字节相同。信息损失已在设备对照中重现，局限没有消失。
- R完整矩阵157条：**145 PASS / 0 FAIL / 0 ERROR / 12 PROBE**。大C524289由原invstd7/new_var13的残留变成严格PASS。四种dtype组合、尾块、count/属性/特殊值与rank1已在这批适用case通过。

采纳为reference精度证据，**不等于平台PASS**。下一步S020不改算法，只内联同一R成为七文件候选，做独立构建和原始输出逐字节等价验证；正式七文件仍S008。
