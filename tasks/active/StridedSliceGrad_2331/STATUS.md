# 状态 — StridedSliceGrad_2331

| 项 | 内容 |
|----|------|
| 状态 | **`实现中`（G001 语义；G001c ValueDepend+aclIntArray）** |
| Owner / 座位 | yuhongming-2026 |
| 更新日期 | 2026-12-02 |
| tip | `people/yuhongming-2026/StridedSliceGrad_2331/workdir/code` |
| 探测 | `tests/ssg_probe_matrix.py`：71 例 CPU self-test PASS |
| 云 | 编译 PASS；样例 GetWorkspaceSize segfault；G001c 待复跑 |
| 平台 | 未交 |
| 下一闸 | 云复跑 `-e`（IntArray）→ A_/D_ 探测 → 平台精度试交 |

## 一句话

单核 scatter 不变；用 ValueDepend+aclIntArray 修 ACLNN 冒烟，过样例后再扩探测。
