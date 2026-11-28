# CLOUD-S012 — 910B 隐藏点探测

座位：`people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code`

## 0. 本机可先跑（不必等卡）

```bash
python3 tests/s012_mechanism.py --self-test
python3 tests/s012_mechanism.py
python3 tests/s012_probe_matrix.py --self-test
python3 tests/s012_probe_matrix.py --list
```

## 1. 构建（需已有 s007_runner）

```bash
bash build.sh -j8 -e
# 确认 examples/build/s007_runner 存在
```

## 2. 推荐执行顺序

```bash
# 2a. 语义 PROBE（W>1 / multi-count）— 优先
python3 tests/s012_probe_matrix.py --prefix B_ --output samples/build/s012_B

# 2b. 属性/边界/dtype 回归
python3 tests/s012_probe_matrix.py --prefix A_ --output samples/build/s012_A

# 2c. 大 C
python3 tests/s012_probe_matrix.py --prefix C_ --output samples/build/s012_C

# 2d. 多卡×较大 C
python3 tests/s012_probe_matrix.py --prefix D_ --output samples/build/s012_D
```

PROBE 结果看 `candidates.world_*_count_*` 哪组四输出 mismatched 全 0 → 即设备实际语义。

若有系统 ACLNN runner（S010），对同一 input 再跑一遍，交叉裁决。

## 3. 归档

把 `samples/build/s012_*/results.json`、各 `runner.log`、终端全文拷到：

`tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S012/<run_id>/`

然后更新 `path-ledger` / `STATUS` 并 **push main**。

## 4. 止损

- 禁止因 PROBE 未裁决就改正式 Kernel 进平台。  
- 禁止重开 S003/S004 NaN 补丁。  
- 若 B_ 显示设备对齐 `count_first` 而非 `count_sum`：另开 S013 **最小 diff**（SumSampleCount→取首元或 Host 折 count），先云再交平台。
