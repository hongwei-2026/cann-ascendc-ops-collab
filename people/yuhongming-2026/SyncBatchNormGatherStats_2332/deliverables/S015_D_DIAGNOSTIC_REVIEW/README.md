# S015 D：独立诊断候选，供审核

> **停止用于平台：S016 试交失败。** 用户截图公开点1 WA / 83.33%；点2–5 Skipped。仅保留本目录的冻结源码和系统对照证据。正式 workdir 仍 S008，不能把本副本当作已修复版本。下文关于未来平台验证的文字为试验前历史记录。

本目录是七个源文件的冻结副本，来源为 S008 `140dbdf` 加 S015 D 生成规则。没有替换座位 workdir 的正式源码，没有自动提交平台，也没有把 S008 改成新的正式基线。

相对 S008 只变更 `op_kernel/sync_batch_norm_gather_stats.h` 的两处：

- float 模板加载 sum、square_sum、mean、variance 时保留原生 f32，不经过 half 网格。
- float 模板的四输出保留 f32，不经过 half 网格。

half 模板保留原输入、输出路径；count 归约、计算顺序、dtype/shape 声明、tiling 和 MTE3 同步均未改。源文件头的 S008 量化注释属于保留的历史文字，D 的实际差异以 `D-vs-S008.patch` 为准。

## 证据范围

云跑次 `20261128T043923Z-1743`：D 的 11 个常规 f32 例四输出均零超差，包含 W=3、C=524289；全部 f32 例为 15/17 个零超差。本批 count 均为 int32；未把系统尚不支持的 int64 对照计入通过。比较条件为 rtol=atol=1e-4、equal_nan=True，不能把零超差称为与系统逐位相同。

9 个 f16 例在四组间逐字节相同；这证明实验没有改变这些 f16 例，**不证明原 f16 路径全部正确**。D 相对系统仍有：

- `Q_half_input_eps0`：invstd 17/17 超差。
- `T_w3_c524289_f16`：invstd 30、new_variance 24 处超差。
- `X_overflow_w17_f32` / `X_overflow_w32_f32`：各有 invstd 3/3 超差。

平台 golden 仍未知，因此不能宣布平台 WA 修复。下一步若获授权，可把此副本用于一次独立平台验证；正式 workdir 继续保留 S008。

## 七文件

- [sync_batch_norm_gather_stats_def.cpp](op_host/sync_batch_norm_gather_stats_def.cpp)
- [sync_batch_norm_gather_stats_infershape.cpp](op_host/sync_batch_norm_gather_stats_infershape.cpp)
- [sync_batch_norm_gather_stats_tiling.cpp](op_host/sync_batch_norm_gather_stats_tiling.cpp)
- [sync_batch_norm_gather_stats.cpp](op_kernel/sync_batch_norm_gather_stats.cpp)
- [sync_batch_norm_gather_stats.h](op_kernel/sync_batch_norm_gather_stats.h)
- [sync_batch_norm_gather_stats_tiling_data.h](op_kernel/sync_batch_norm_gather_stats_tiling_data.h)
- [sync_batch_norm_gather_stats_tiling_key.h](op_kernel/sync_batch_norm_gather_stats_tiling_key.h)

[MANIFEST.json](MANIFEST.json) 提供 LF 规范化后的 SHA256。[D-vs-S008.patch](D-vs-S008.patch) 为完整最小 diff。这里不包含 CMakeLists，也没有修改 samples/reference.py。
