# 状态 — StridedSliceGrad_2331

| 项 | 内容 |
|----|------|
| 状态 | **`实现中`（G001d：去 ValueDepend 后重传平台精度）** |
| Owner / 座位 | yuhongming-2026 |
| 更新日期 | 2026-12-02 |
| 上传包 | `deliverables/G001c_R_PLATFORM_UPLOAD/`（已去 ValueDepend；tiling 内联 parse） |
| 平台上次 | 13557230920 Runtime Error / `std::bad_alloc`（G001c_R 废弃） |
| 下一闸 | 重传 7 文件 → 回传总评+公开 5 点 |

## 一句话

平台 bad_alloc 因 ValueDepend 与模板 Tensor 样例错配；已去掉 ValueDepend，请重传。
