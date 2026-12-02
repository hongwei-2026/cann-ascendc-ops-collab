# dev-log — StridedSliceGrad_2331

## 2026-12-02（开题 G001）

- 从模板 ZIP 建 `people/yuhongming-2026/StridedSliceGrad_2331/workdir/code`
- 修 OpDef：INT32/INT64 × FP16/FP32/BF16；tilingKey 按 **dy** dtype
- Host：`NormalizeStridedSlice` + InferShape InputsDataDependency
- Kernel：单核 Duplicate 清零 + SetValue scatter（无 SyncAll）
- `tests/ssg_probe_matrix.py` 71 例 CPU PASS
- 经验升格：`people/shared-lessons/general/hidden-case-probe-and-perf.md`（G03）
- 下一闸：云 `CLOUD-G001.md`
