# EXP_G001d — 平台 Runtime Error / std::bad_alloc

## 平台结果

| 项 | 值 |
|----|-----|
| 提交 | 13557230920 / 2026-12-02 13:35 |
| 总评 | Runtime Error |
| 公开点1 | Runtime Error 100% |
| 点2–5 | Skipped |
| 日志 | `returncode=2` + `std::bad_alloc` |

## 原因分析（按可能性）

1. **主因（高）**：`OpDef` 对 shape/begin/end/strides 使用了 `.ValueDepend(OPTIONAL)`。  
   - 效果：生成的 `aclnnStridedSliceGradGetWorkspaceSize` **主接口参数变为 `aclIntArray*`**。  
   - 平台工程仍用**模板样例** `examples/test_aclnn_strided_slice_grad.cpp`，传的是 **`aclTensor*`**。  
   - 错配时框架侧常直接 `std::bad_alloc` / returncode=2（与 ops-math PadV3Grad ValueDepend + Tensor 调用现象同类），**不是** Kernel 算错。  
   - 截图左侧打开的正是 `examples/run.sh` / sample 链路，与此一致。

2. **次因（低）**：tiling `GetData` 为空时 InferShape 填 `-1` 维，极端情况下分配爆炸。平台若走 GE 常量依赖，通常有值；且错误形态更像 bad_alloc 在 Host API，而非 NPU。

3. **已排除**：云 `-e` 在 ValueDepend+IntArray 下 PASS → 算子 scatter 语义本身可跑；问题在 **API 形态与平台样例契约**。

## 修正（G001d）

- 去掉全部 `.ValueDepend`；保留 `InputsDataDependency` + `TilingInputsDataDependency`。  
- 样例改回 **Tensor** 签名（对齐平台模板）。  
- 上传包 tiling 仍内联 parse（7 文件槽）。  
- **workdir 与 G001c_R 包同步无 ValueDepend。**

## 验证

重传平台；期望点1 不再 Runtime Error/bad_alloc（转为精度 Pass 或 WA）。  
云可选：`build.sh -j8 -e` 确认 Tensor 路径（若再崩，另开 Host 常量张量方案，不恢复 ValueDepend）。
