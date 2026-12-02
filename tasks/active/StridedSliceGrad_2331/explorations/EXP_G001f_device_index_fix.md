# G001f — Tensor 路径 Host 非法解引用修复候选

修改前登记见 AI_SESSION_G001f；真实故障证据见 EXP_G002d_cloud_Q6gv9D；运行命令见 ../CLOUD-G001f.md。

## 变化及原因

原 tiling 的 ReadInts 把 GetData 返回地址直接交给 CPU 读取。真实 Tensor runner 将输入放在 NPU，首例最终 SIGSEGV 已定位到该读取指令。仅声明 TilingInputsDataDependency 并没有在这个 Tensor 路径上保证该地址可由 CPU 读取；原“非空即可读”的前提无效。

Host 现在只读取输出/输入形状、索引 dtype、长度及五 mask；检查已知维度和乘积溢出，不接触 Tensor 数据。设备从四个原始 GM 输入按 INT32/INT64 读取，调用原 NormalizeStridedSlice，再建立原 MapDyToY 参数。Normalize 仅增加 __aicore__ 注解，MapDyToY、ClearY 和 ScatterDy 主体及同步不变。shape 值与输出形状、选取数与 dy 元素数不符时不写输出，非零 poison 会使测试暴露失败。

删除不再使用的值依赖登记，保持无 ValueDepend 的 Tensor 接口。InferShape 只保留调用者提供、rank 匹配且完全已知的输出形状；不支持缺该形状的 GE 动态推导。这是当前 Tensor 契约下明确记录的边界，尚待平台验证。

normalizer 在 workdir 和新七文件候选的 kernel 头内联，避免平台缺 parse.h 槽位以及内核复制阶段丢失跨 op_host 目录的 include。旧 G001e 七文件字节不动。

## 本地证据与限制

- 首轮 5,091 例 CPU 对拍通过；最终 15,091 例由实际 kernel 头的 Init、设备索引读取函数、Normalize 与 MapDyToY 组成，使用明确的 CPU API 桩，独立 NumPy 生成切片坐标和 dy 元素数。
- 组成：原197 + 对齐/索引边界4,224 + 固定种子随机10,000 + 真实云矩阵定义670。可表示为 INT32 的案例同时走两位宽并核对映射；大案例抽65坐标，小案例检查全部坐标，并在 y/dy 均≤4096时执行 CPU 桩清零/scatter及输出 guard。
- 最终明细：INT64初始化15,091次、INT32初始化15,079次；15,080例检查全部映射，11例抽样映射；15,054例检查CPU清零/scatter和guard。全部不是设备执行数据。
- 5 项针对性工具检查通过：实际 Host 源码在没有任何输入数据 API 的桩上编译并通过15个元数据断言；4种不一致/非法原始参数不写输出；内联解析同源；Host无值读取/依赖；七文件完全同源。
- 本地日志在 logs/EXP_G001f_local。这些不包含 CANN 编译或 NPU 指令、流水与 cache 行为，不当作 FP16/BF16 设备验证或真实非连续张量转换验证。
- 工具总回归32/32通过；旧矩阵、BF16编解码、失败判据和取证工具回归在内。各轮逐例JSON及C++输出无损gzip保存，解压校验SHA256见 compressed_evidence.json；最终源码对应 cpp_final_normalized/source.json 和 validation.json。
- workspace 16 MiB 暂保留，未用本次实验验证其必要性。精度与性能阶段保持分离，无本实现核 μs。

## 下一闸

新独立目录 CANN 构建 + Tensor gate6 + 完整670例，关闭性能采集；完整日志/归档回传。通过前 G001f 仅是候选，不回写“采纳（设备功能精度）”，不开 G003。
