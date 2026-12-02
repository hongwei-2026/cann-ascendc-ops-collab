# EXP_G001e — 二次平台 Runtime Error（去 ValueDepend 后）

## 现象

去 ValueDepend 重传后仍点1 Runtime Error、2–5 Skipped（截图无新 log 文本）。

## 分析

1. ValueDepend 错配已排除（def 无 ValueDepend）。
2. **高可疑**：`InferShape` 在 `GetData==nullptr`（ACLNN device 张量）时把 y 写成全 `-1` 维 → Host 分配路径 `std::bad_alloc` / Runtime Error。平台 IDE 停在 `examples/test_aclnn_*.cpp`，符合 ACLNN 单算子路径。
3. InferShape 对 begin/end/strides 也挂了 `InputsDataDependency`，可能迫使框架在 Infer 阶段物化无关常量，增加失败面。

## 修正

- InferShape：有 shape 常量则读值；否则**保留已有已知 out shape**；绝不写 `-1`；仅依赖 `{shape}`。
- Tiling：`workspace[0]=16MB` 系统占位。
- 仍无 ValueDepend。

## 下一闸

重传 7 文件；若仍 RE，请点「下载工程」或把执行 log 全文贴回（需区分 bad_alloc / ACL error / 设备 fault）。
