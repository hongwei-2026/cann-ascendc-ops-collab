# CLOUD-G001 — StridedSliceGrad 910B

座位：`people/yuhongming-2026/StridedSliceGrad_2331/workdir/code`

## 0. 环境

```bash
source /path/to/cann/set_env.sh   # 9.0/9.1
cd people/yuhongming-2026/StridedSliceGrad_2331/workdir/code
```

## 1. 冒烟

```bash
bash build.sh -j8 -e
# 期望：Sample data generated + PASS: y.bin
```

## 2. CPU 探测（可不占 NPU）

```bash
python3 tests/ssg_probe_matrix.py --self-test
python3 tests/ssg_probe_matrix.py --prefix A_
python3 tests/ssg_probe_matrix.py --prefix D_
```

## 3. 归档

把终端全文与 `samples/build-npu/` 关键日志拷到：

`tasks/active/StridedSliceGrad_2331/explorations/logs/EXP_G001/<run_id>/`

更新 `path-ledger` / `STATUS`，**push main**。

## 4. 平台七件套

冒烟 PASS 后按赛事页上传 Host/Kernel 等；回传总评 + 公开 5 点精度。隐藏 `*` 不推断。
