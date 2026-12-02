# AI-2 Host/Tiling

InferShape 依赖 shape 张量值（InputsDataDependency）。Tiling 同步依赖 begin/end/strides。dtype 组合须覆盖样例 INT32+FP32。单核 blockDim=1 作 G001。
