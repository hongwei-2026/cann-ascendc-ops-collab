#!/usr/bin/env bash
# Two mixed-precision/attribute diagnostic copies. No formal source changes.
set -uo pipefail
code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(git -C "$code_root" rev-parse --show-toplevel)
: "${ASCEND_HOME_PATH:?Initialize the CANN environment first}"
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
run_root="$code_root/samples/build/s019-$run_id"
projects="$run_root/projects"
log_root="$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S019/$run_id"
mkdir -p "$run_root" "$log_root"
cd "$code_root" || exit 2
printf 'S019 diagnostic projects: %s\nLogs: %s\n' "$projects" "$log_root"

archive_results() {
    python3 -B - "$run_root" "$log_root" "$code_root" "$repo_root" <<'PY'
from pathlib import Path
import hashlib,json,shutil,subprocess,sys
run,log,code,repo=map(Path,sys.argv[1:])
for label in ('cpu','probes','matrix'):
    source=run/label
    for p in source.rglob('*'):
        if not p.is_file() or p.suffix not in ('.json','.log','.bin'): continue
        # Matrix inputs are deterministic; retain comparisons/full logs, not the large raw build tree.
        if label=='matrix' and p.suffix=='.bin': continue
        dest=log/label/p.relative_to(source)
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
manifest=run/'projects/manifest.json'
binary_hashes={}
if manifest.is_file():
    shutil.copy2(manifest,log/'manifest.json')
    data=json.loads(manifest.read_text())
    for name,entry in data['variants'].items():
        project=Path(entry['project'])
        for rel in ('s019.patch','op_kernel/sync_batch_norm_gather_stats.h',
                    'op_kernel/sync_batch_norm_gather_stats_tiling_data.h',
                    'op_host/sync_batch_norm_gather_stats_tiling.cpp','op_host/s019_attr.h',
                    'op_kernel/s018_ieee.h','op_kernel/s019_ieee64.h'):
            p=project/rel
            if p.is_file():
                dest=log/'diagnostic-source'/name/rel
                dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(p,dest)
        binary_root=project/'build/op_kernel/ascendc_kernels/binary/ascend910b'
        binary_hashes[name]={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in binary_root.rglob('*') if p.is_file() and p.suffix in ('.json','.o')}
sys.path.insert(0,str(code/'tests'))
from s013_probe import source_manifest
formal=source_manifest()
scripts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (code/'tests').glob('s019*') if p.is_file()}
commit=subprocess.run(['git','rev-parse','HEAD'],cwd=repo,capture_output=True,text=True,check=True).stdout.strip()
(log/'SOURCE.json').write_text(json.dumps(dict(commit=commit,scripts_sha256=scripts,binary_sha256=binary_hashes,
    formal_sources=formal,production_matches_s008=all(r['matches_s008'] for r in formal.values()),
    note='Diagnostic only. Attribute policies differ; original Python momentum is not recoverable from float32.'),indent=2)+'\n',encoding='utf-8')
print('Archived S019 full logs and small probes: '+str(log))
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
build_project() { ( cd -- "$1" && bash build.sh -j8 ); }

if ! stage numpy_fixtures python3 -B tests/s019_variance.py --fixtures "$run_root/cpu"; then exit 2; fi
if ! stage host_compile g++ -std=c++17 -O2 -Wall -Wextra -Itests tests/s019_ieee64_selftest.cpp \
    -o "$run_root/host_ieee64"; then exit 2; fi
if ! stage host_test "$run_root/host_ieee64" --fixture "$run_root/cpu/numpy-fixtures.bin"; then exit 2; fi
if ! stage prepare python3 -B tests/s019_variance.py --prepare "$projects"; then exit 2; fi
for policy in F_api_float R_shortest_decimal; do
    project="$projects/$policy"
    if ! stage "build_$policy" build_project "$project"; then exit 2; fi
    vendor="$project/build/packages/vendors/sync_batch_norm_gather_stats_custom"
    if ! stage "runner_$policy" g++ -std=c++17 -O2 -Iexamples -I"$vendor/op_api/include" \
        -I"$ASCEND_HOME_PATH/include" tests/s013_runner.cpp -L"$vendor/op_api/lib" -lcust_opapi \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase -ldl \
        -Wl,-rpath,"$vendor/op_api/lib:$ASCEND_HOME_PATH/lib64" -o "$run_root/${policy}_runner"; then exit 2; fi
    if ! stage "probe_$policy" python3 -B tests/s019_variance.py --probe "$policy" \
        --manifest "$projects/manifest.json" --runner "$run_root/${policy}_runner" \
        --output "$run_root/probes/$policy"; then exit 2; fi
done
vendor="$projects/R_shortest_decimal/build/packages/vendors/sync_batch_norm_gather_stats_custom"
if ! stage matrix_runner g++ -std=c++17 -O2 -Iexamples -I"$vendor/op_api/include" \
    -I"$ASCEND_HOME_PATH/include" tests/s007_runner.cpp -L"$vendor/op_api/lib" -lcust_opapi \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lnnopbase \
    -Wl,-rpath,"$vendor/op_api/lib:$ASCEND_HOME_PATH/lib64" -o "$run_root/matrix_runner"; then exit 2; fi
stage matrix python3 -B tests/s019_variance.py --matrix --manifest "$projects/manifest.json" \
    --runner "$run_root/matrix_runner" --output "$run_root/matrix" --probes "$run_root/probes"
rc=$?
printf '\nS019 exit=%s. No formal promotion or platform submission.\n' "$rc"
exit "$rc"
