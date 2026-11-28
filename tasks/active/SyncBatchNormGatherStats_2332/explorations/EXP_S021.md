# EXP_S021 — R候选一次平台验证准备

2026-11-28，yuhongming-2026。本轮只整理已测候选、归档证据与上传入口，不修改算式，不覆盖正式S008，不开性能。

## 提交候选及证据

候选为座位 `deliverables/S020_R_PRECISION_REVIEW/` 中的七份源码，固定提交 `07d721ef9dcd2d586025045e84e6a9bcc1cd07fb`。七源码保持S020云测时的字节；此次仅更新README、台账等说明。

- S019 R：145 PASS / 0 FAIL / 0 ERROR / 12 PROBE，四组15通道复现全0，大C524289严格PASS。
- S020云 `20261128T070815Z-14525`：七文件独立CANN编译和build-e通过，16例四输出与原R逐字节一致，无执行/保护区错误。
- 本轮核对本机七源码、固定Git对象、七个固定raw下载内容的LF规范化SHA256，全部相同；七个链接HTTP 200。记录见 `logs/EXP_S021/prepare/validation.json`。

入口：`../deliverables/SUBMIT_LINKS_S021_R.md`。完整传七份，Host tiling与tiling_data.h配套，不能只换kernel header；workdir仍是S008回退代码。

## 当前状态和局限

**建议用户按当前手动流程进行一次平台验证，尚未记录实际上传或R平台结果。** 本次未代操作平台，也未把145条reference通过/16条等价通过写成平台PASS。

R继续使用最短回转十进制属性解释。API float32会丢失原Python参数信息，已测属性碰撞例反向2差仍存在；12条PROBE也不能计入PASS。平台50点由真实评测裁决。

下一闸：用户回报平台总评及5个公开点精度；隐藏45点“*”只记不可见，不推断失败位置。结果回来前冻结七源码，保留S008回退入口，不继续改算式。
