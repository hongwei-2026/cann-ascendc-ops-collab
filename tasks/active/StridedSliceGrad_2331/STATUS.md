# 状态 — StridedSliceGrad_2331

| 项 | 内容 |
|----|------|
| 状态 | **`实现中`（G001f 已修已定位的 Host 非法读取，待云精度）** |
| 平台 | 旧平台仍 RE；本次定位来自云首例，尚无 G001f 平台结果 |
| 上传包 | 新候选 `deliverables/G001f_PLATFORM_UPLOAD/`；旧 G001e 保留；新包待云验证 |
| 下一闸 | c81df42 云构建和旧Tensor样例PASS；真实矩阵669/670，`F_dense_031` RUNTIME_ERROR；先从归档取该例case/result/stdout/stderr，定位后再动代码；profile和性能阻断 |
| G002b | C++/NumPy 14,421 例无差异；Python golden 两类错误已修、同集全绿 |
| G002c | 6aa8678 两轮云构建 PASS；每轮 smoke 均 6 RUNTIME_ERROR / 132 BLOCKED；最新目录 152154 |
| G002d | 六入口均 GetWorkspaceSize / -11；首例已取栈至自定义 ReadInts<int> 对设备地址执行 ldr |
| G001f | Host仅元数据、设备读索引；云构建及旧Tensor样例PASS，真实670例669 PASS/1 RUNTIME_ERROR（F_dense_031）；根因待原始runner日志 |
| 性能时间 | 本实现无可追溯 NPU μs；3.45–3.72 μs 仅为交接转述的平台最优范围 |

## 一句话

已按真实栈修复 Host 直接读取设备索引的候选路径，设备和平台精度仍需实测，不开性能。

最新证据见 `explorations/EXP_G002d_cloud_Q6gv9D.md`；补丁和本地验证见 `explorations/EXP_G001f_device_index_fix.md`。旧 A_/D_ 是 CPU 参考，132 BLOCKED 未执行。
