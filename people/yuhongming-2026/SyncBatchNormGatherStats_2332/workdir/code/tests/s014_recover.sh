#!/usr/bin/env bash
# Re-establish a working system reference before any larger precision run.
set -uo pipefail
code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(git -C "$code_root" rev-parse --show-toplevel)
: "${ASCEND_HOME_PATH:?Initialize the CANN environment first}"
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
run_root="$code_root/samples/build/s014-$run_id"
tools_root="$code_root/samples/build/s014-tools-$run_id"
log_root="$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S014/$run_id"
vendor="$code_root/build/packages/vendors/sync_batch_norm_gather_stats_custom"
mkdir -p "$run_root" "$tools_root" "$log_root/system-headers"
printf 'S014 logs: %s\nS014 raw data: %s\n' "$log_root" "$run_root"
cd "$code_root" || exit 2
for header in "$ASCEND_HOME_PATH/include/aclnn/aclnn_base.h" \
              "$ASCEND_HOME_PATH/include/acl/acl_base.h" \
              "$ASCEND_HOME_PATH/include/aclnnop/aclnn_sync_batch_norm_gather_stats.h"; do
    if [ -f "$header" ]; then cp -- "$header" "$log_root/system-headers/"; fi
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
for item in source.rglob('*'):
    relative = item.relative_to(source)
    if 'system_opp' in relative.parts or not item.is_file() or item.suffix not in ('.log', '.json'):
        continue
    target = dest / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(item, target)
tests = repo / 'people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests'
files = [tests / name for name in ('s010_builtin_runner.cpp', 's013_runner.cpp', 's013_probe.py',
                                  's013_cases.py', 's014_recover.py', 's014_recover.sh')]
record = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()
(dest / 'SOURCE.json').write_text(json.dumps(dict(commit=commit, raw_data=str(source), scripts_sha256=record,
    note='S014 controlled system-call diagnostics; original S013 data preserved.'), indent=2) + '\n', encoding='utf-8')
print('Archived logs: ' + str(dest))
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

if ! stage selftest python3 -B tests/s014_recover.py --self-test; then exit 2; fi
if ! stage build_s010 g++ -std=c++17 -O2 -Iexamples -I"$ASCEND_HOME_PATH/include" \
    tests/s010_builtin_runner.cpp "$ASCEND_HOME_PATH/lib64/libopapi.so" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
    -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" -o "$tools_root/s010_control"; then exit 2; fi
if ! stage build_system g++ -std=c++17 -O2 -DS013_SYSTEM_API -Iexamples \
    -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp "$ASCEND_HOME_PATH/lib64/libopapi.so" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
    -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" -o "$tools_root/system_runner"; then exit 2; fi

resume_args=()
if [ "${S014_PRECHECK_ONLY:-0}" != 1 ] && [ -f "$vendor/op_api/lib/libcust_opapi.so" ]; then
    if ! stage build_custom g++ -std=c++17 -O2 -Iexamples -I"$vendor/op_api/include" \
        -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp -L"$vendor/op_api/lib" -lcust_opapi \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
        -Wl,-rpath,"$vendor/op_api/lib:$ASCEND_HOME_PATH/lib64" -o "$tools_root/custom_runner"; then exit 2; fi
    resume_args=(--resume-core)
fi
stage recover python3 -B tests/s014_recover.py --output "$run_root" --tools "$tools_root" "${resume_args[@]}" "$@"
rc=$?
printf '\nS014 exit=%s. Share precheck-summary.json and previous-custom-findings.json from %s\n' "$rc" "$log_root"
exit "$rc"
