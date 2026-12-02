# G001f 七文件候选（待真实云精度验证）

云验证通过后，将 op_host 三文件和 op_kernel 四文件替换到对应平台槽位。
parse 已内联在 op_kernel/strided_slice_grad.h，不需要额外 parse.h 槽位。
旧 G001e 包保留；本候选尚未取得设备或平台 PASS。
Host 只读元数据，设备读取原始 INT32/INT64 索引；单核清零/scatter 和16MiB workspace保持。
InferShape 要求调用者提供完整已知的输出形状；不支持缺该形状的GE动态推导。
