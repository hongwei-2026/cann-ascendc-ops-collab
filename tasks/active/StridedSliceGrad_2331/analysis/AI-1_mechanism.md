# AI-1 机制

StridedSliceGrad = 零初始化 + 按切片散射。五 mask 必须在 Host 归一化；Kernel 只消费 begin/stride/size。负 stride 与 shrink 是高频隐藏点。
