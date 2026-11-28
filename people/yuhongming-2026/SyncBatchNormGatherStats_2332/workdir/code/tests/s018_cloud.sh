#!/usr/bin/env bash
# Precision-only isolated Div/Sqrt experiment. Formal seven sources stay S008.
set -uo pipefail
code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(git -C "$code_root" rev-parse --show-toplevel)
: "${ASCEND_HOME_PATH:?Initialize the CANN environment first}"
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
run_root="$code_root/samples/build/s018-$run_id"
project="$run_root/project"
log_root="$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S018/$run_id"
baseline=${1:-"$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S017/20261128T055554Z-1177/audit"}
mkdir -p "$run_root" "$log_root"
cd "$code_root" || exit 2
printf 'S018 isolated run: %s\nLogs: %s\n' "$run_root" "$log_root"

archive_results() {
    python3 -B - "$run_root" "$log_root" "$code_root" "$repo_root" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
run, log, code, repo = map(Path, sys.argv[1:])
records = run / 'records'
if records.is_dir():
    for p in records.rglob('*'):
        if p.is_file() and p.suffix in ('.json', '.log', '.bin'):
            dest = log / 'records' / p.relative_to(records)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dest)
project = run / 'project'
for rel in ('manifest.json', 'diagnostic.patch', 'op_kernel/s018_ieee.h',
            'op_kernel/sync_batch_norm_gather_stats.h'):
    path = project / rel
    if path.is_file():
        dest = log / 'diagnostic-source' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
names = ('s018_cloud.sh', 's018_precision.py', 's018_ieee.h', 's018_ieee_selftest.cpp',
         's013_runner.cpp', 's013_probe.py', 's017_audit_existing.py')
hashes = {name: hashlib.sha256((code / 'tests' / name).read_bytes()).hexdigest() for name in names}
sys.path.insert(0, str(code / 'tests'))
from s013_probe import source_manifest
formal = source_manifest()
binary_root = project / 'build/op_kernel/ascendc_kernels/binary/ascend910b'
binaries = {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in binary_root.rglob('*') if p.is_file() and p.suffix in ('.json', '.o')}
commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True,
                        text=True, check=True).stdout.strip()
(log / 'SOURCE.json').write_text(json.dumps(dict(commit=commit, scripts_sha256=hashes,
    diagnostic_binary_sha256=binaries, baseline='140dbdf', formal_sources=formal,
    production_matches_s008=all(row['matches_s008'] for row in formal.values()),
    note='Isolated Div/Sqrt precision experiment. No platform submission or performance claim.'), indent=2) + '\n', encoding='utf-8')
print('Archived S018 logs (including failures): ' + str(log))
PY
}
trap archive_results EXIT

stage() {
    local label=$1
    shift
    "$@" 2>&1 | tee "$log_root/$label.log"
    local rc=${PIPESTATUS[0]}
    printf '%s=%s\n' "$label" "$rc" >> "$log_root/status.log"
    return "$rc"
}

build_project() { ( cd -- "$project" && bash build.sh -j8 ); }

if ! stage baseline_check python3 -B - "$baseline" <<'PY'
from pathlib import Path
import sys
base = Path(sys.argv[1])
for label in ('known_sample_seed42', 'compact_f32_i32', 'compact_f32_i64', 'compact_f16_i32', 'compact_f16_i64'):
    folder = base / 'captures' / label / 'A_qin_qout'
    for group, names in (('input', ('total_sum', 'total_square_sum', 'sample_count', 'mean', 'variance')),
                         ('output', ('batch_mean', 'batch_invstd', 'new_mean', 'new_variance'))):
        for name in names:
            if not (folder / group / (name + '.bin')).is_file():
                raise FileNotFoundError('S017 baseline unavailable: ' + str(folder / group / (name + '.bin')))
print('S017 baseline inputs/outputs present; no device called.')
PY
then exit 2; fi
if ! stage host_compile g++ -std=c++17 -O2 -Wall -Wextra -Itests tests/s018_ieee_selftest.cpp \
    -o "$run_root/ieee_selftest"; then exit 2; fi
if ! stage host_ieee_test "$run_root/ieee_selftest"; then exit 2; fi
if ! stage prepare python3 -B tests/s018_precision.py --prepare "$project"; then exit 2; fi
if ! stage build build_project; then exit 2; fi
vendor="$project/build/packages/vendors/sync_batch_norm_gather_stats_custom"
if ! stage runner_compile g++ -std=c++17 -O2 -Iexamples -I"$vendor/op_api/include" \
    -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp -L"$vendor/op_api/lib" -lcust_opapi \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
    -Wl,-rpath,"$vendor/op_api/lib:$ASCEND_HOME_PATH/lib64" -o "$run_root/runner"; then exit 2; fi
stage precision python3 -B tests/s018_precision.py --run "$project/manifest.json" \
    --runner "$run_root/runner" --output "$run_root/records" --baseline "$baseline"
rc=$?
printf '\nS018 exit=%s. Formal kernel unchanged; no platform candidate promoted.\n' "$rc"
exit "$rc"
