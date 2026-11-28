# EXP_S020 — S019 R的七文件等价打包

2026-11-28，座位yuhongming-2026。正式workdir仍S008 `140dbdf`；本轮保持S019 R算法和属性解释，只处理平台七文件的自包含要求，不开性能。

## 已测来源

S019云跑次 `20261128T063708Z-5103` 已完成145PASS/0FAIL/0ERROR/12PROBE。四组compact与R的13个非碰撞小例全部零超差，属性碰撞例的反向2差如实保留。已解析完整console，核对所有矩阵条目和十份R源码SHA256。

## 冻结与改动

座位 `deliverables/S020_R_PRECISION_REVIEW/` 含七源码与校验说明。对比已测R：

- binary32、binary64 helper原样内联进kernel header；binary64头对已在前面定义的binary32重复include移除。
- 属性helper原样内联进Host tiling源。
- 其余源码不变；tiling结构继续使用已测R的结构。没有修改算式、量化、属性解释、count/world或切分。
- MANIFEST同时记录已测十源码SHA及冻结七源码SHA；生成时逐项核对来源，不依赖已忽略的本机构建目录。

## 本地验证

Host与Kernel用主机g++预处理内联前后版本，非空文本完全相同。CANN头在此项本地比较中为空stub，**只能证明include展开相同，不能当CANN编译成功**。独立工程由正式scaffold覆盖七源码得到，没有任何外置s018/s019 helper可供误引用。

源码SHA、依赖检查、Python/Bash语法、篡改拒绝通过。比较器用CPU模拟I/O检查16例和一处小于数值容差的字节修改，确认byte门禁会拒绝；这些模拟输出明确标记非设备数据。证据见 `logs/EXP_S020/local/`。

## 云闸门

`tests/s020_cloud.sh` 先核对原S019项目/矩阵/15小例的保存输出，再独立构建七文件项目并跑 `build.sh -j8 -e`。使用新库运行原15小例和C524289，输入逐字节对旧记录，四输出SHA逐项对原R保存的bin；执行与保护区须通过，16例须全部byte-identical。

以上是准备阶段的闸门。真实七文件CANN编译、设备等价验证已完成，见下一节；仍不自动交平台、不覆盖正式S008。

## 云等价验证结论（2026-11-28 更新）

跑次 `20261128T070815Z-14525`，完整用户console已归档到 `logs/EXP_S020/20261128T070815Z-14525/` 并解析核对：

- 七文件工程的四组CANN模板独立编译成功，打包动态源目录中没有外置s018/s019 helper。
- `build.sh -j8 -e` 成功，样例四输出分别0/6。
- 原15个小例与大C524289全部EXECUTED，四输出均与S019 R原始保存bin逐字节一致；无执行/保护区错误，`all_sixteen_byte_identical=true`。
- 七源码固定提交 `07d721ef9dcd2d586025045e84e6a9bcc1cd07fb`，正式workdir七文件仍S008。后续只更新说明与记录，没有修改已测七源码。

采纳七文件包等价结论，具备一次人工平台验证候选条件。S021提供配套七文件清单与三方SHA核验，结果回来前保持冻结；**仍非平台PASS**，R属性碰撞和12条PROBE的局限继续保留。
