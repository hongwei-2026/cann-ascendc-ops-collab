# G002b — 独立坐标对拍、参考实现错误与性能证据核对

日期：2026-12-02，座位 yuhongming-2026。正式算子仍处于平台精度阶段。

## 结论

以原始 NumPy 索引为独立预言机，直接编译现有 C++ `NormalizeStridedSlice`、tiling 参数打包片段与 Kernel `MapDyToY` 函数体：14,421 例中未发现 Host/映射公式差异。

本地 NumPy golden 发现 1,784 个真实异常，修复后相同输入全部通过。这些是参考实现的错误，尚无证据说明它们就是平台隐藏点失败原因；平台七文件不包含该 Python 文件。

本实现的 NPU 微秒耗时仍无可追溯原始数据。交接说明中的 3.45–3.72 μs 是平台最优范围，不能写成本实现的运行时间。

## 原证据的边界

- `EXP_G001/sample_e_tail.log`：G001c 的 IntArray 样例设备运行通过，`mismatched=0/240`，没有用时字段。
- `EXP_G001/probe_A.log`、`probe_D.log`、`probe_selftest_197.log`：CPU 参考函数执行结果。`ssg_probe_matrix.py` 的 `run_cpu` 没有调用设备、C++ Host 或比较 actual/expected；之前交接材料中的“设备 A_/D_ 全 PASS”应予纠正，旧日志原文保留。
- 旧 self-test 的 PASS 只表示参考函数返回，不能推出 C++ 或平台隐藏点正确，也没有验证真实 BF16。
- `EXP_G001d_platform_bad_alloc.md` 保存了旧平台 RE 的文字记录，未归档其执行日志全文。G001e 用户说明已重传，结果尚未进入本次会话。
- 已查本题两份工作区、Git 主线、本地附件、可访问聊天历史与历史会话索引，未找到独立于交接文字的 StridedSliceGrad 性能明细或新平台日志。没有把其他题目的用时混入本题。

## 探测设计与实际结果

命令（仓库根目录）：

```bash
python people/yuhongming-2026/StridedSliceGrad_2331/workdir/code/tests/ssg_cpp_oracle_probe.py --output tasks/active/StridedSliceGrad_2331/explorations/logs/EXP_G002b/reproduce --random 10000
```

用原始 `slice` / `None` / `Ellipsis` / 整数索引直接选择 `arange(prod(shape)).reshape(shape)`，获得独立的期望坐标。没有调用项目归一化代码产生期望值。实际值来自编译后的正式 C++ 片段；正式文件只读。

- 旧矩阵：197 例；C++ 197 PASS，修前/修后 golden 均 197 PASS。
- 定向边界：4,224 例；C++ 4,224 PASS；修前 golden 4,012 PASS / 212 ERROR；修后 4,224 PASS。
- 固定种子 2331 的组合：10,000 例；C++ 10,000 PASS；修前 golden 8,428 PASS / 1,572 ERROR；修后 10,000 PASS。
- 首轮完整进程返回码为 1，包含失败；负起点单补丁验证 4,421 例返回码 0；两补丁后同一 14,421 例返回码 0；旧 self-test 197/197 返回码 0。

覆盖 rank 1–8，负步长 9,719 例，begin_mask 7,267 例、end_mask 7,252 例、ellipsis 4,115 例、new_axis 2,310 例、shrink 4,801 例。输出含零维大小的张量 6,063 例，空 dy 10,454 例，非空 dy 3,967 例。

14,416 例比较全部坐标；5 个大例各比较 65 个均匀坐标并校验总元素数，总计比较 63,298 个坐标。最大原矩阵输出元素数 65,536。旧 197 例声明的 dy_shape 与独立预言机均一致。

这是有界输入空间的源级验证，不是遍历全部合法输入。未验证 CANN 实际编译、GetInputTensor 数据物化、ACLNN、GM 访问/同步、BF16 指令、设备输出或运行时间；本机未安装 TensorFlow，golden 比较使用 float32，索引由 NumPy int64 构造。

## 已复现的两类错误

1. 负步长的空切片：例如 `shape=[1], begin=[-2], end=[-4], strides=[-3], masks=0, dy.shape=[0]`。正确结果是 `[0]`。C++ 得到 `totalDy=0`；旧 golden 将归一化后代表头部之前的 `begin=-1` 再交给 Python，Python 把它解释为最后一个元素，继而对空 dy 抛广播异常。修复将这个哨兵写为 `-dim-1`，保留越界语义。首轮 1,784 个异常中有 1,776 个预期为空切片。
2. new_axis 与原生 singleton 混合：例如种子反例 `random_1316`，`shape=[4,1,2,2]`，`begin=[0,0,-1]`，`end=[0,0,0]`，`strides=[1,1,1]`，ellipsis_mask=1、new_axis_mask=2、shrink_axis_mask=4。合法 dy.shape 为 `[4,1,2,1]`，去掉插入轴后应为 `[4,1,2]`；旧 golden squeeze 首个 singleton，变成 `[4,2,1]`，广播失败。修复按真实目标切片形状 reshape，线性顺序不变。首轮有 8 个非空反例。

两处改动仅在本成员 `workdir/code/samples/reference.py` 的 NumPy fallback；没有因本实验修改正式 Host/Kernel，也没有改平台七文件。

## 从代码与输入验证出的规律

- 合法切片是坐标的一一映射；负索引先归一化、负步长按反向坐标枚举，shrink 固定坐标，new_axis 只插入大小为 1 的轴，ellipsis 扩展未显式描述的输入轴。
- 空 dy 仍须产生完整全零 y；输出本身含零维大小时，输出总元素数为 0。空切片不是非法用例。
- 原生 size=1 轴与 new_axis 插入轴不能任意互换；保持总元素数还不足以保证多维广播正确。
- 当前清零循环次数是 `ceil(totalY/2048)`，scatter 循环次数为 `totalDy`，映射循环随输入 rank 增长。它们是由代码得到的工作量计数，不是机器指令数或微秒预测。
- 公开样例 `shape=[2,4,5,6]`、dy `[2,3,5,6]`：totalY=240、totalDy=180，清零 1 轮，scatter 180 次，映射内层 720 次。当前没有数据把这些计数换算成 NPU 时间，也不能据此确定设备性能瓶颈。

## G001e 包核对

`upload_preflight.json` 记录七文件 SHA256（原字节与 LF 规范化）与 26/26 静态检查：6 个直接文件一致，内联 parse 与 workdir parse 一致，tiling 主体一致，项目头文件引用齐全，没有 ValueDepend 调用、printf/snprintf、写 -1/-2 维，InferShape 只依赖 shape，workspace 16 MiB。

这些检查仅证明包的内容与既定 G001e 补丁一致；InferShape 与 workspace 两项假设都还未得到平台对照验证。不得把静态检查视为平台 PASS。

## 日志与下一闸

`logs/EXP_G002b/` 保留修前、单补丁、双补丁三轮 stdout/stderr、编译命令/返回码、生成的 C++ harness、源码 SHA256 与逐例结果。逐例 JSON 另存无损 `results.json.gz`，可用 `gzip -dc` 解压；未删除首轮失败。

下一闸是归档已重传 G001e 的总评、公开 1–5 与执行日志；取得实际 NPU 时间后才能建立本实现的 μs 基线。未得到平台精度结论前不进入 G003，不修改正式性能路径。
