#!/usr/bin/env bash
# Bounded precision diagnostics only. Does not edit/install a production kernel.
set -uo pipefail
code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(git -C "$code_root" rev-parse --show-toplevel)
: "${ASCEND_HOME_PATH:?Initialize the CANN environment first}"
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
log_root="$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S013/$run_id"
run_root="$code_root/samples/build/s013-$run_id"
tools_root="$code_root/samples/build/s013-tools-$run_id"
vendor="$code_root/build/packages/vendors/sync_batch_norm_gather_stats_custom"
mkdir -p "$log_root" "$run_root" "$tools_root"
printf 'S013 log archive: %s\nS013 raw cases: %s\n' "$log_root" "$run_root"
cd "$code_root" || exit 2
mkdir -p "$log_root/system-source"
for source_file in \
    "$ASCEND_HOME_PATH/include/aclnnop/aclnn_sync_batch_norm_gather_stats.h" \
    "$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/sync_batch_norm_gather_stats.py" \
    "$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/kernel/config/ascend910b/ops_legacy/sync_batch_norm_gather_stats.json"; do
    if [ -f "$source_file" ]; then cp -- "$source_file" "$log_root/system-source/"; fi
done

archive_results() {
    python3 -B - "$run_root" "$log_root" "$repo_root" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
source, dest, repo = map(Path, sys.argv[1:])
for name in ("audit.json", "results.json", "summary.json", "system-isolation.json"):
    if (source / name).is_file():
        shutil.copy2(source / name, dest / name)
for case in source.iterdir():
    if not case.is_dir() or case.name == "system_opp":
        continue
    for pattern in ("*.log", "case.json", "command.json", "input-hashes.json"):
        for item in case.rglob(pattern):
            target = dest / item.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)
paths = [*sorted((repo / 'people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests').glob('s013_*'))]
record = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}
commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()
(dest / 'SOURCE.json').write_text(json.dumps(dict(commit=commit, raw_cases=str(source), scripts_sha256=record,
    note='Full execution logs and JSON archived; raw input/output bins remain under samples/build.'), indent=2) + '\n', encoding='utf-8')
print('Archived diagnostic logs: ' + str(dest))
PY
}
trap archive_results EXIT

stage() {
    local name=$1
    shift
    "$@" 2>&1 | tee "$log_root/$name.log"
    local rc=${PIPESTATUS[0]}
    printf '%s=%s\n' "$name" "$rc" >> "$log_root/status.log"
    return "$rc"
}

if ! stage audit python3 -B tests/s013_probe.py --audit --output "$run_root"; then exit 2; fi
if ! stage selftest python3 -B tests/s013_probe.py --self-test; then exit 2; fi
if ! stage build_e bash build.sh -j8 -e; then exit 2; fi
if ! stage build_custom g++ -std=c++17 -O2 -Iexamples -I"$vendor/op_api/include" \
    -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp -L"$vendor/op_api/lib" -lcust_opapi \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
    -Wl,-rpath,"$vendor/op_api/lib:$ASCEND_HOME_PATH/lib64" -o "$tools_root/custom_runner"; then exit 2; fi
if ! stage build_system g++ -std=c++17 -O2 -DS013_SYSTEM_API -Iexamples \
    -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp "$ASCEND_HOME_PATH/lib64/libopapi.so" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
    -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" -o "$tools_root/system_runner"; then exit 2; fi

stage probe python3 -B tests/s013_probe.py --output "$run_root" --tools "$tools_root" "$@"
probe_status=$?
printf '\nS013 execution exit=%s (this is not a platform PASS/FAIL).\n' "$probe_status"
printf 'Share summary.json, results.json and status.log from %s\n' "$log_root"
exit "$probe_status"
