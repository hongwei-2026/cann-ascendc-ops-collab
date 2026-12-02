# EXP — F_dense_031 为探针误杀

## 证据（云 2026-12-02）

- 原全量：669 PASS / 1 RUNTIME_ERROR（`F_dense_031`）
- 单例复现 stderr：`[exception] invalid config vector rank`（`ssg_npu_runner.cpp` `ReadVector` 限制 `count>8`）
- case：`shape` rank 8，`dy_shape` rank **9**（new_axis）
- 将上限改为 `count>25` 并重编 runner 后：`F_dense_031` **PASS**，`mismatches=0`，`guard=PASS`，阶段含 GetWorkspaceSize / execute / synchronize
- 输出目录：`/tmp/ssg2331_F_dense_031_rerun3`

## 结论

非算子精度/崩溃问题。G001f 算子在该例上正确。需把 runner 修复合入 tip 后重跑全量 670（`SSG_PROFILE=0`）。
