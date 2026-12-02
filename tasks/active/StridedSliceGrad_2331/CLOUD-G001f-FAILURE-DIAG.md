# G001f：提取唯一设备失败用例

本轮固定提交 `c81df42c4c1fd41eb023ef220cff57a4336c16e9` 已通过 CANN 构建、旧 Tensor 样例以及 669/670 个真实 Tensor 用例。唯一失败为 `F_dense_031`，外层状态是 `RUNTIME_ERROR`。该状态仅表示 runner 进程返回非零；粘贴的控制台没有返回码、失败阶段或 ACL 错误，因此目前不能据此改 Host/Kernel。

控制台转录已逐字节归档：`explorations/logs/EXP_G001f_cloud_20261202_160858/console_full.log`。云端完整归档为 `/tmp/ssg2331_G001f_20261202_160858_1747.tar.gz`。下面从原归档提取失败用例配置和 runner 原始 stdout/stderr，不重跑整套、不触碰原证据：

```bash
set -eo pipefail
ARCHIVE=/tmp/ssg2331_G001f_20261202_160858_1747.tar.gz
BASE=$(basename "$ARCHIVE" .tar.gz)
CASE_JSON=$(tar -tzf "$ARCHIVE" | awk -v p="$BASE/matrix/cases/" 'index($0,p)==1 && $0 ~ /_F_dense_031\/case.json$/ {print; exit}')
test -n "$CASE_JSON"
CASE_DIR=${CASE_JSON%/case.json}
printf 'CASE_JSON=%s\nCASE_DIR=%s\n' "$CASE_JSON" "$CASE_DIR"
tar -xOf "$ARCHIVE" "$BASE/matrix/results.json" | python3 -c 'import json,sys; rows=json.load(sys.stdin); print(json.dumps([r for r in rows if r.get("name")=="F_dense_031"], indent=2))'
for f in case.json result.json runner_stdout.log runner_stderr.log; do
    printf '\n===== %s =====\n' "$f"
    tar -xOf "$ARCHIVE" "$CASE_DIR/$f" 2>/dev/null || echo '[file missing from archive]'
done
```

请把这段输出原样贴回；若平台支持下载，请直接附上原始 `.tar.gz`。归档中的 runner 错误与 case 元数据出来后，再判断是否需要对该用例单独复现或登记最小补丁。该失败已阻断 profile 和性能工作。

从固定提交的 case 生成器本地确定该例为 ordinal 605、`f16/i32`、rank-8 输出，且同时含 negative stride、ellipsis、new_axis；完整参数见 `explorations/logs/EXP_G001f_cloud_20261202_160858/F_dense_031_regenerated_from_c81df42.json`。这是按固定源码重建的描述，并非云端 `case.json` 原件，也不能说明运行时错误原因。
