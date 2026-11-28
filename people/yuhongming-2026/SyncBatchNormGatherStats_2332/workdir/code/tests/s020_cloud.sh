#!/usr/bin/env bash
# Verify the frozen seven-source package against S019 R. No arithmetic changes.
set -uo pipefail
code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(git -C "$code_root" rev-parse --show-toplevel)
: "${ASCEND_HOME_PATH:?Initialize the CANN environment first}"
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
run_root="$code_root/samples/build/s020-$run_id"
project="$run_root/project"
baseline=${1:-"$code_root/samples/build/s019-20261128T063708Z-5103"}
log_root="$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S020/$run_id"
mkdir -p "$run_root" "$log_root"
cd "$code_root" || exit 2
printf 'S020 seven-file verification: %s\nS019 baseline: %s\nLogs: %s\n' "$project" "$baseline" "$log_root"

archive_results() {
    python3 -B - "$run_root" "$log_root" "$code_root" "$repo_root" <<'PY'
import hashlib,json,shutil,subprocess,sys
from pathlib import Path
run,log,code,repo=map(Path,sys.argv[1:])
for name in ('records',):
    source=run/name
    for p in source.rglob('*'):
        if not p.is_file() or p.suffix not in ('.json','.log','.bin'):continue
        if p.suffix=='.bin' and p.stat().st_size>1024*1024:continue
        dest=log/name/p.relative_to(source)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
sys.path.insert(0,str(code/'tests'))
from s013_probe import SOURCES,source_manifest
from s020_package import REVIEW
project=run/'project'
for rel in (*SOURCES,'s020-manifest.json'):
    p=project/rel
    if p.is_file():
        dest=log/'candidate-source'/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
formal=source_manifest()
scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (code/'tests').glob('s020*') if p.is_file()}
binary_root=project/'build/op_kernel/ascendc_kernels/binary/ascend910b'
binaries={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest()
    for p in binary_root.rglob('*') if p.is_file() and p.suffix in ('.json','.o')}
commit=subprocess.run(['git','rev-parse','HEAD'],cwd=repo,capture_output=True,text=True,check=True).stdout.strip()
(log/'SOURCE.json').write_text(json.dumps(dict(commit=commit,scripts_sha256=scripts,binary_sha256=binaries,
    frozen_candidate=str(REVIEW),formal_sources=formal,production_matches_s008=all(r['matches_s008'] for r in formal.values()),
    note='Seven-file packaging equivalence only; no formal promotion or platform claim.'),indent=2)+'\n',encoding='utf-8')
print('Archived S020 full logs and source: '+str(log))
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
build_project() { ( cd -- "$project" && bash build.sh -j8 -e ); }

if ! stage baseline_preflight python3 -B tests/s020_package.py --preflight "$baseline"; then exit 2; fi
if ! stage prepare python3 -B tests/s020_package.py --prepare "$project"; then exit 2; fi
if ! stage build_e build_project; then exit 2; fi
vendor="$project/build/packages/vendors/sync_batch_norm_gather_stats_custom"
if ! stage runner_compile g++ -std=c++17 -O2 -Iexamples -I"$vendor/op_api/include" \
    -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp -L"$vendor/op_api/lib" -lcust_opapi \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
    -Wl,-rpath,"$vendor/op_api/lib:$ASCEND_HOME_PATH/lib64" -o "$run_root/runner"; then exit 2; fi
stage equivalence python3 -B tests/s020_package.py --check "$project" --runner "$run_root/runner" \
    --output "$run_root/records" --baseline "$baseline"
rc=$?
printf '\nS020 exit=%s. The seven-file candidate remains separate from formal S008.\n' "$rc"
exit "$rc"
