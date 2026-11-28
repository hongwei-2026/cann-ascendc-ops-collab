#!/usr/bin/env bash
# Four isolated quantization variants; no production edits or platform upload.
set -uo pipefail
code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(git -C "$code_root" rev-parse --show-toplevel)
: "${ASCEND_HOME_PATH:?Initialize the CANN environment first}"
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
run_root="$code_root/samples/build/s015-$run_id"
tools_root="$run_root/tools"
records_root="$run_root/records"
projects_root="$run_root/projects"
log_root="$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S015/$run_id"
mkdir -p "$tools_root" "$records_root" "$log_root"
printf 'S015 logs: %s\nS015 isolated projects: %s\n' "$log_root" "$projects_root"
cd "$code_root" || exit 2

archive_results() {
    python3 -B - "$run_root" "$log_root" "$repo_root" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
source, dest, repo = map(Path, sys.argv[1:])
records = source / 'records'
if records.is_dir():
    for item in records.rglob('*'):
        if not item.is_file() or item.suffix not in ('.log', '.json'):
            continue
        target = dest / item.relative_to(records)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
manifest = source / 'projects/manifest.json'
if manifest.is_file():
    shutil.copy2(manifest, dest / 'manifest.json')
    content = json.loads(manifest.read_text(encoding='utf-8'))
    for name, entry in content['variants'].items():
        target = dest / 'variants-source' / name
        target.mkdir(parents=True, exist_ok=True)
        project = Path(entry['project'])
        shutil.copy2(project / 'variant.patch', target / 'variant.patch')
        shutil.copy2(project / 'op_kernel/sync_batch_norm_gather_stats.h', target / 'sync_batch_norm_gather_stats.h')
        # Record the actual built package JSON/object digests without archiving a build tree.
        binary = project / 'build/op_kernel/ascendc_kernels/binary/ascend910b'
        artifacts = {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in binary.rglob('*') if p.is_file() and p.suffix in ('.json', '.o')}
        (target / 'binary-hashes.json').write_text(json.dumps(artifacts, indent=2) + '\n', encoding='utf-8')
tests = repo / 'people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests'
files = [tests / name for name in ('s007_matrix.py', 's013_runner.cpp', 's013_probe.py', 's013_cases.py',
                                  's015_prepare.py', 's015_experiment.py', 's015_cloud.sh')]
files.append(tests.parent / 'samples/reference.py')
hashes = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, capture_output=True, text=True).stdout.strip()
(dest / 'SOURCE.json').write_text(json.dumps(dict(commit=commit, raw_data=str(source), scripts_sha256=hashes,
    production_baseline='140dbdf', note='Diagnostic four-way experiment only; no candidate promoted.'), indent=2) + '\n', encoding='utf-8')
print('Archived S015 logs: ' + str(dest))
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

build_project() {
    ( cd -- "$1" && bash build.sh -j8 )
}

if ! stage prepare_selftest python3 -B tests/s015_prepare.py --self-test; then exit 2; fi
if ! stage experiment_selftest python3 -B tests/s015_experiment.py --self-test; then exit 2; fi
if ! stage prepare python3 -B tests/s015_prepare.py "$projects_root"; then exit 2; fi
if ! stage build_system g++ -std=c++17 -O2 -DS013_SYSTEM_API -Iexamples \
    -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp "$ASCEND_HOME_PATH/lib64/libopapi.so" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
    -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" -o "$tools_root/system_runner"; then exit 2; fi

# A required system execution failure stops before the four costly builds.
if ! stage system python3 -B tests/s015_experiment.py --collect-system \
    --manifest "$projects_root/manifest.json" --records "$records_root" --tools "$tools_root"; then exit 2; fi

for variant in A_qin_qout B_nativein_qout C_qin_nativeout D_nativein_nativeout; do
    project="$projects_root/$variant"
    if ! stage "build_$variant" build_project "$project"; then exit 2; fi
    vendor="$project/build/packages/vendors/sync_batch_norm_gather_stats_custom"
    if ! stage "runner_$variant" g++ -std=c++17 -O2 -Iexamples -I"$vendor/op_api/include" \
        -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp -L"$vendor/op_api/lib" -lcust_opapi \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
        -Wl,-rpath,"$vendor/op_api/lib:$ASCEND_HOME_PATH/lib64" -o "$tools_root/${variant}_runner"; then exit 2; fi
done

stage compare python3 -B tests/s015_experiment.py --compare --manifest "$projects_root/manifest.json" \
    --records "$records_root" --tools "$tools_root"
rc=$?
printf '\nS015 exit=%s; numerical disagreements are reported, not platform verdicts.\n' "$rc"
printf 'Share summary.json, results.json and status.log from %s\n' "$log_root"
exit "$rc"
