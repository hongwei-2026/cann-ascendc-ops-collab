# G002c — 真实 Tensor ACLNN 云端探测

2026-12-02 已收到首次云结果：构建通过，6 RUNTIME_ERROR / 132 BLOCKED；详见 `explorations/EXP_G002c_cloud_20261202.md`。当前优先执行 `CLOUD-G002d.md` 复用现场取栈，以下保留原完整矩阵的复现方法。

当前仍是平台精度阶段。此工具不修改正式 Host/Kernel 或 G001e 七文件；它补齐 CPU 对拍没有执行过的设备路径。默认完整集 670 例，smoke 集 138 例。

## 在 910B 云机直接运行

以下沿用原云仓路径。新建独立工作目录，保留云机原来的未推日志和代码，避免本地归档提交使 `git pull --ff-only` 失败。

```bash
(
set -e
cd /mnt/workspace/cann-ascendc-ops-collab
git -c http.version=HTTP/1.1 fetch origin main
SSG_RUN="/mnt/workspace/ssg2331_g002c_$(date +%Y%m%d_%H%M%S)_$$"
git worktree add --detach "$SSG_RUN" origin/main
cd "$SSG_RUN/people/yuhongming-2026/StridedSliceGrad_2331/workdir/code"
DEVICE_ID=0 bash tests/run_ssg_cloud_probe.sh
)
```

若 CANN 环境未预置，脚本尝试原约定的两个 `set_env.sh` 路径；都没有时需先 source 本镜像实际安装的环境文件。不安装或更新 CANN。

只跑较短的 smoke 集，将最后一行换成：

```bash
DEVICE_ID=0 SSG_SUITE=smoke bash tests/run_ssg_cloud_probe.sh
```

默认精度全绿后尝试 msprof。若只需要精度，可显式设置 `SSG_PROFILE=0`；TensorFlow 不可用时自动记录为 NumPy 原始切片 oracle，若显式要求 TF 则设置 `SSG_ORACLE=tensorflow`，导入失败直接失败，不静默回落。

## 尚未验证的规律与用例

- P：6 例 Tensor API gate，同一公开输入交叉 FP16/FP32/BF16 × INT32/INT64。
- R：12 例，G002b 两个真实反例的 dtype/index 交叉。
- S：18 例，rank0 输出、全部 shrink 后标量 dy、负索引 shrink。
- E：12 例，中间轴为零、dy 为空但 y 需要完整清零。
- N：12 例，dy 最后一轴使用物理 stride=2，包含全切片与反向/多步长切片，检验 AutoContiguous 集成。
- V：6 例，正负零、Inf、NaN、BF16 舍入临界值。采用逻辑值比较，NaN 对 NaN，另记 bitwise 差异。
- I64：12 例，正负 `2^40` 索引截断、正负超大步长；不是把小整数换个存储类型。
- T：102 例，0/1/2/7/8/15/16/17/31/32/33/63/64/65/2047/2048/2049 元素，覆盖搬运对齐和清零 tile 边界。
- L：394 例，原 197 例各跑 INT32 与 INT64，保留原值类型。
- F：96 例，固定种子 2331 的非空 dense 组合，rank 1–8、负步长、shrink、new_axis、ellipsis；补足旧随机探测多数为空的局限。

## 如何判定结果

实际 runner 直接按生成头的 Tensor 形参调用 ACLNN，输出动态库路径、workspace 字节数，以及 GetWorkspaceSize / execute / synchronize 阶段。没有 ValueDepend 或 IntArray 替代路径。

每例为独立子进程。输出先填 0xA5，真实分配前后各加 64B guard，运行后检查 guard 和所有输入未被修改；空输出的整个实际缓冲都按 guard 检查。必须同时满足返回码 0、完成标记、guard 检查通过、实际绑定本次构建的 custom opapi 库、输出存在、字节数正确、所有输出值符合独立 golden，才记 NPU PASS。

前 6 个 gate 任一失败则余下用例 BLOCKED；后续累计 10 个失败也会止损，其余 BLOCKED。每例 60 秒超时，超时/信号/错误码不会变成 PASS。此时先交失败归档，不要修改 Kernel 继续猜。

有 TensorFlow 时同时使用 CPU TensorFlow 和原始 NumPy 索引对拍，二者有分歧记 ORACLE_OR_DRIVER_ERROR；没有 TF 则明确记录 NumPy oracle。INT32/INT64 和 BF16 在送入 runner 的 `.bin` 里均为真实位宽。

## 核耗时的范围

仅在本次实际 NPU 集合全部精度通过后运行 msprof，采公开 f32/i32、2049 元素 bf16/i64、非连续反向 f16/i32 三组。

只读取原始 `op_summary*.csv` 中带明确 us/ms 单位的 `Task Duration`，筛选 StridedSliceGrad，保留 CSV 路径、原列名和原行号。统计按原始 CSV 分开，避免重复导出被当作多次运行。

这是每例一个新进程、没有 warmup 的 profiler 观测，不是稳定态性能基准，不与平台最优时间计算加速比。runner 的 GetWorkspaceSize / execute+sync Host wall time 标为 `host_wall_not_kernel`，不当作核时间。

若没有 msprof、profiler 报错或未找到本算子带单位的耗时行，记录对应状态并以非零返回码结束；精度 summary 独立保留，不能将“没采到时间”写成 0 μs。

## 回传文件

最后会打印：

```text
EVIDENCE_ARCHIVE=/tmp/ssg2331_G002c_<时间>_<pid>.tar.gz
PIPELINE_RETURNCODE=...
```

将这个完整归档下载后给本地路径即可。归档中包含：

- 源码快照、SHA256、Git 版本、环境、NPU 信息、生成的 ACLNN 头。
- `build_e.log`、runner 构建全文、每阶段真实返回码。
- `matrix/summary.json`、`results.json/csv`；每例输入、golden、设备输出、stderr/stdout 和结果。
- 若成功采时：`profiles/kernel_times.csv`、原始 profiler 导出及 summary。

不需要云机 push；本地归档到本题 `explorations/logs/EXP_G002c/` 后再共享。

## 本地交付验证

- 14 项工具测试通过，包括 BF16 真正位编码、两类 golden 回归、非连续布局、超时/信号/错库/缺输出等失败判定、gate 阻塞、shell 返回码。
- 670 例全量生成成功，状态为 PREPARED_NO_DEVICE；`precision_passed=false`。
- C++ 使用 stub 声明做语法检查；shell 做语法及返回码控制流检查。
- 本地没有 CANN / NPU / TensorFlow 验证结果；真实生成头、CANN 链接、设备结果和 profiler 命令均留待本次云跑验证。
