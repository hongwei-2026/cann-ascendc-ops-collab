# 题目：StridedSliceGrad

## 元信息

| 项 | 内容 |
|----|------|
| 题目 ID | 2331 |
| 类型 | A 算子（AscendC / ops-math） |
| 硬件 | ascend910b |
| 对标 | 内置 TBE / TF `StridedSliceGrad`；开源参考 ops-math（arch35，不可直接搬 910B） |
| 来源 ZIP | `D:\华为算子比赛\StridedSliceGrad_problem_2331_template.zip` |
| 实现座位 | `people/yuhongming-2026/StridedSliceGrad_2331/workdir/code/` |
| Issue | https://gitcode.com/cann/ops-math/issues （标题须含【华为ICT大赛算子赛】） |

## 语义

```text
y = zeros(shape)
y[strided_slice(begin,end,strides,masks)] = dy
```

- 输入：`shape, begin, end, strides, dy`；属性：`begin/end/ellipsis/new_axis/shrink_axis_mask`
- 比较：逻辑值比较（非纯二进制）；精度 float 1e-4 / half 1e-3
- 样例公开点：`shape=[2,4,5,6], begin=[0,1,0,0], end=shape, strides=1 → dy[2,3,5,6]`

## 验收注意

- 必须泛化：负索引、负 stride、五类 mask、空切片、多 rank
- 平台 ~50 case，仅 5 公开 → 本地/云探测矩阵先行（见 G03）
