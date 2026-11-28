# EXP_S018 — 隔离精确 Div/Sqrt，量化不变

2026-11-28，座位yuhongming-2026。正式七文件仍为S008 `140dbdf`；只写本题允许路径，不开性能。

## 证据与问题

S017的15通道复现已经分清两类舍入前差异：invstd的7处错误差1–2个fp32 ULP，new_variance与fp32模型完全一致但与reference的fp64表达式不同。最终A=q16(C)，不应继续盲改Cast或取消量化。

本轮只裁决：把sum/n、square/n以及sqrt后1/root替换为IEEE最近偶数舍入，能否消掉invstd的7处差异。EMA、无偏系数、输入/输出量化、dtype/shape、world/count、切分均保留。

## 实现和隔离

`tests/s018_ieee.h` 用整数长除法和整数平方根保留余数，再按最近偶数舍入为binary32。它处理完整binary32的符号、次正规数、溢出、零及NaN/Inf类；NaN不要求payload相同。不按通道/例值/属性硬编码，不向单一方向加偏置。

`tests/s018_precision.py` 从已核对的S008生成独立 `samples/build/s018-<跑次>/project`，仅修改kernel header并添加诊断helper；scalar读取/写回使用V_S/S_V同步。正式七文件不变。只替换除法/开方，不把S011乘法顺序试验合入。

云端先核查S017原始输入/输出仍在，执行主机算法差分，再仅编译这一份诊断工程，调用对应runner。运行实际6通道样例、15通道四组dtype/count、f16/f32量化陷阱，共7次设备调用；前5组与S017 A的输入逐字节相同并对照旧输出。

## 本地验证

主机C++对照标准float除法和sqrtf：每项254356组、failure=0；包含随机binary32位型、全部指数边界、正负零、次正规数、Inf/NaN类、n=100。首次主机编译缺 `<initializer_list>`，已补齐并保留失败日志。该结果是主机验证，不等于CANN编译通过或设备通过。

本地生成副本并核查源码/量化/EMA锚点、Python/Bash语法；结果见 `logs/EXP_S018/local/`。真实CANN/910B待用户运行。

## 判据和止损

- 样例及两个量化陷阱须四输出零超差，执行/保护区不得有错。
- 四组compact的invstd若7→0，则支持精确除法/开方机制；正式核仍不自动更新。
- new_variance的fp64表达式差异本轮没有修复承诺，预期保留，逐组报告实际数目。
- 若invstd没有消掉，不加经验偏置，不直接交平台；保留失败原文，继续根据原始中间值裁决。

入口：`../CLOUD-S018.md`。平台WA仍未解决，这份标量诊断不作为正式提交版本。

## 云测结论（2026-11-28 更新）

跑次 `20261128T060950Z-2402`，用户完整控制台原文和解析见 `logs/EXP_S018/20261128T060950Z-2402/`。四组CANN模板二进制编译成功；7次设备调用均EXECUTED，无执行或保护区错误，正式七源码仍S008。

实际seed42样例及两个量化陷阱四输出均零超差。四组dtype/count的compact从 `0/7/0/8` 全部变为 `0/0/0/8`：本组invstd误差已消除，支持Div/Sqrt链舍入机制；new_variance仍8处。**不是完整精度通过，更不是平台PASS。**

转S019继续variance时发现：不能把reference整个EMA都算double；NumPy 1.x旧项仍fp32。且momentum原Python值不能从float32 API属性唯一恢复。详见EXP_S019，不合入未经裁决的属性正规化策略。
