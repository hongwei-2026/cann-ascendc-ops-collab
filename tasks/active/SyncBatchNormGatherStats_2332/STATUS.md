# 状态 — SyncBatchNormGatherStats_2332

| 项 | 内容 |
|----|------|
| 状态 | **`实现中`（S012 云测结案；平台 WA 待系统/判题裁决）** |
| Owner / 座位 | yuhongming-2026 |
| 更新日期 | 2026-11-28 |
| tip | Kernel **`140dbdf`**（正式提交未改） |
| 云测 | B_=world/count **sum**；A_=368/4；C_=4/10；FAIL 均为 ~1 ulp |
| 平台 | 仍 **WA**；结构假说（count/world/大片写零）已否 |
| 提交 | 仍 `deliverables/SUBMIT_LINKS_S008.md` |
| 下一闸 | ACLNN/平台 golden；交接见 `AI-HANDOFF.md` + `HANDOFF-S013-PLATFORM-WA-PROMPT.md` |
| 交接 | **S012 无突破点**；勿为 ulp 改核 |

## 一句话

设备语义正确；相对 reference 的余差是 fp16 ulp。平台 WA 只能靠系统接口/下载工程对齐，不能再靠扩矩阵抠数。接手 AI 先读 `AI-HANDOFF.md`。
