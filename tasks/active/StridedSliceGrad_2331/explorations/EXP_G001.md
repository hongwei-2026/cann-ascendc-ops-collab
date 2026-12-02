# EXP_G001 — 云 `-e` 冒烟

## 结果分层

| 层 | 结果 |
|----|------|
| 编译 | **PASS**（`-j8 -e` 构建 + package 成功） |
| 样例 `-e` | **FAIL**：`Sample data generated.` 后 `sample` **Segmentation fault** |
| 探测矩阵 | 未跑（样例未过） |
| 平台总评 | 未交 |

## 现象

- 云机：`/mnt/workspace/cann-ascendc-ops-collab`，已 `git pull` 到 `7d0658c`
- `set_env.sh` 路径不存在（镜像预置 CANN，可跳过）
- `run.sh` 生成样例数据后执行 `examples/build/sample` 直接 segfault，无 ACL 错误码

## 假设（G001b）

1. Host tiling **未声明** `TilingInputsDataDependency(shape/begin/end/strides)`，与 ops-math / InferShape 不一致 → 常量 `GetData` 为空或框架路径异常  
2. tiling `SetDataSize` 未显式写出，大结构体可能未完整下发  
3. Kernel：ClearY 的 MTE3 写与 SetValue 标量路径缺 MTE3→S 同步  

## 修复（代码，语义仍为 G001 单核 scatter）

- `op_host/strided_slice_grad_tiling.cpp`：补 `TilingInputsDataDependency` + `SetDataSize(sizeof(...))`  
- `op_kernel/strided_slice_grad.h`：Clear→Scatter 加 `HardEvent::MTE3_S`；越界 yIndex 跳过  
- `examples/`：ACL 错误带 `aclGetRecentErrMsg` + 阶段日志，便于再崩定位  

## 日志归档

云端请：

```bash
cp /tmp/ssg2331_g001/build_e.log \
  /mnt/workspace/cann-ascendc-ops-collab/tasks/active/StridedSliceGrad_2331/explorations/logs/EXP_G001/
```

（本仓已建 `explorations/EXP_G001.md`；全文 log 待二次 `-e` 后补入 `explorations/logs/EXP_G001/`）

## 下一闸

重跑云 `bash build.sh --make_clean && bash build.sh -j8 -e`；样例 PASS 后再 A_/D_ 探测。
