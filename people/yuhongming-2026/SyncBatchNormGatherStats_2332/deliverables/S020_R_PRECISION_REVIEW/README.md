# S020 R：七文件精度候选，待云端等价验证

本目录保留已测S019 R算法及最短回转十进制属性解释，将三个helper原样内联到Host/Kernel源码，满足七份源码自包含要求。没有覆盖正式workdir（仍S008 `140dbdf`），尚未提交平台。

S019云跑次 `20261128T063708Z-5103`：145 PASS、0 FAIL、0 ERROR、12 PROBE；四组15通道复现全0；R的13个非碰撞小例对原reference全0。两个属性碰撞例仍明确显示信息损失，不能把R策略当作任意Python原值的无损恢复。

本机核对了十份已测R源文件SHA256，并确认内联前后Host及Kernel预处理文本相同（本机使用空CANN头仅作include展开比较，不能替代CANN编译）。**S020真正的七文件云编译和16例原始输出逐字节对照仍待运行。暂不据本目录宣告可提交或平台PASS。**

七份源码：

- [sync_batch_norm_gather_stats_def.cpp](op_host/sync_batch_norm_gather_stats_def.cpp)
- [sync_batch_norm_gather_stats_infershape.cpp](op_host/sync_batch_norm_gather_stats_infershape.cpp)
- [sync_batch_norm_gather_stats_tiling.cpp](op_host/sync_batch_norm_gather_stats_tiling.cpp)
- [sync_batch_norm_gather_stats.cpp](op_kernel/sync_batch_norm_gather_stats.cpp)
- [sync_batch_norm_gather_stats.h](op_kernel/sync_batch_norm_gather_stats.h)
- [sync_batch_norm_gather_stats_tiling_data.h](op_kernel/sync_batch_norm_gather_stats_tiling_data.h)
- [sync_batch_norm_gather_stats_tiling_key.h](op_kernel/sync_batch_norm_gather_stats_tiling_key.h)

MANIFEST.json记录LF规范化SHA256及对应S019已测源SHA256。README与MANIFEST用于核验，不是平台源码清单的一部分。本目录不依赖外置s018/s019 helper，不包含CMakeLists。
