# SyncBatchNormGatherStats 机制全图（S012）

> 权威对照：`samples/reference.py` 文件头 + 当前正式 Kernel tip `140dbdf`（S008）。  
> 目标：把「算什么 / 谁归约 / 何时量化 / 哪里会和判题分叉」一次写清，供隐藏点探测用。

## 1. 算子角色

分布式 SyncBN 的 **统计归约核**：各卡已算好的 `total_sum` / `total_square_sum` / `sample_count`，
在本核内合成全局 `batch_mean` / `batch_invstd`，并更新 running `mean`/`variance` → `new_*`。

输入：

| 名 | 典型 shape | dtype |
|----|------------|-------|
| total_sum | `[W, C]` 或 `[C]` | fp32 / fp16 |
| total_square_sum | 同 sum | 同 |
| sample_count | `[1]` 或 `[W]` 等 | int32 / int64 |
| mean / variance | `[C]` | 同 sum |
| Attr | momentum（默认 0.1）、eps（默认 1e-5） | float |

输出：

| 名 | dtype |
|----|-------|
| batch_mean / batch_invstd | **与输入同**（fp16 用例 fp16，fp32 用例 fp32） |
| new_mean / new_variance | **恒 fp32**（但值落在 fp16 网格） |

并行维是 **C**（通道切核），不是 world。

## 2. Host / Tiling

1. `worldSize`：`sum` 除最后一维外前缀维乘积；`rank==1` → `W=1`。
2. `countNum`：`sample_count` 的 **元素个数**（原样透传，不折成 1）。
3. `blockFactor`：按 AIV 核数切 C；`kMinBlock=8`（通道不足则取 `C`）。
4. `ubFactor`：受 UB 预算约束，再向上对齐到 8。

关键：图上 `W` 与 `countNum` **可以不一致**；Kernel 各自独立使用。

## 3. Kernel 计算顺序（正式核）

对每个 tile（长度 `len`，向量侧 `AlignUp(len,8)`）：

```text
1) 对 device=0..W-1：
     LoadQuantized(sum[device, c0:c0+len]) → 累加到 accSum
     LoadQuantized(sq [device, c0:c0+len]) → 累加到 accSq
2) LoadQuantized(mean), LoadQuantized(variance)
3) n = SumSampleCount()          # 所有 count 元素 int64 累加，再 cast float
4) batch_mean = accSum / n       # 向量 Div（S006）
   batch_var  = accSq / n - mean^2
   invstd     = 1 / sqrt(batch_var + eps)
5) new_mean = (1-m)*mean + m*batch_mean
   unbiasMom = (n==1 ? +inf : n/(n-1)) * m
   new_var  = (1-m)*variance + unbiasMom * batch_var
6) 四输出 QuantFp16Vec（CAST_RINT→half→float）
7) 标量环：var+eps <0 → QuietNaN；==0 且向量结果为 0 → +Inf
8) Store：batch_* 按输入 dtype；new_* 写 float
9) MTE3_V + MTE3_MTE2（S008，防多 tile 写零）
```

`LoadQuantized`：fp32 输入先拷进 UB 再 `QuantFp16Vec`；fp16 输入 `CAST_NONE` 到 float。

## 4. reference.py 与 Kernel 的已知分叉

| 点 | reference | Kernel（正式） | 隐藏点风险 |
|----|-----------|----------------|------------|
| sample_count | 只取 `reshape(-1)[0]` | **求和** `countNum` 个元素 | **高**：平台若发 `[W]` 且语义是「全局 n 只读首元」或「每卡 count 应加」会直接 WA |
| world>1 | `reshape(-1)` 把 `[W,C]` 当成 `W*C` 一维，**不是**按设备累加 | 按设备维累加到 `[C]` | **高**：前 5 可见点可能全是 W=1 |
| 中间除法 | `float32(sum)/float32(n)` | 向量 `Div` | 低（S006 已对齐样例） |
| new_var 乘法 | `unbias * mom * var`（fp64 unbias） | `unbiasMom=unbias*m` 再 `*var`（fp32） | 中（S010/S011 ulp；未必平台 WA） |
| count==1 | new_var → ±inf/nan | 同 | 勿改有限 |
| Test_050 量化 | `100.001`→fp16 `100` → var=0 → invstd=1/sqrt(eps) | 同路径必走 Quant | 跳过量化必错 |

## 5. 平台 WA 作战假设（按优先级探测）

1. **H-count**：`countNum>1` 时「求和 vs 取首元」与平台不一致。  
2. **H-world**：`W>1` 时累加语义 / shape 折叠与平台不一致。  
3. **H-count×world**：`countNum != W`、`count=[n0,n1]` 且 `n0+n1≠全局`。  
4. **H-tiling**：多核 + 多 tile 边界（C=8k±1、超大 C、尾块）写穿或漏写（S008 已修大片零，仍需回归）。  
5. **H-dtype**：四组 dtype（尤其 int64 count、纯 fp16）隐藏点未覆盖。  
6. **H-attr**：momentum∈{0,1}、eps=0、极大/极小 eps。  
7. **H-special**：负 var+eps、count=0、count=1、fp16 溢出邻域。  
8. **H-ulp**：与系统 ACLNN / reference 1-ulp 分叉（S010）；**只有在平台按严格 0 超差时才可能挂**。

S003/S004 NaN 标量补丁族：**废弃，禁止重开**。

## 6. S012 产物

| 文件 | 作用 |
|------|------|
| `tests/s012_mechanism.py` | CPU 多语义 oracle；无设备即可扫「何处分叉」 |
| `tests/s012_probe_matrix.py` | 大规模 910B 探测矩阵（复用 s007_runner） |
| `CLOUD-S012.md` / `EXP_S012.md` | 云命令与探索记录 |

正式提交基线仍为 **S008 / `140dbdf`**，直到某条假说被设备+平台证据钉死。
