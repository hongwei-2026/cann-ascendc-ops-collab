#!/usr/bin/env bash
# Reuse existing A/C binaries; do not compile, install, or change production.
set -uo pipefail
code_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo_root=$(git -C "$code_root" rev-parse --show-toplevel)
: "${ASCEND_HOME_PATH:?Initialize the CANN environment first}"
s015_root=${1:-"$code_root/samples/build/s015-20261128T043923Z-1743"}
run_id=$(date -u +%Y%m%dT%H%M%SZ)-$$
run_root="$code_root/samples/build/s017-$run_id"
log_root="$repo_root/tasks/active/SyncBatchNormGatherStats_2332/explorations/logs/EXP_S017/$run_id"
mkdir -p "$run_root" "$log_root"
cd "$code_root" || exit 2
printf 'S017 logs: %s\nReuse S015: %s\n' "$log_root" "$s015_root"

archive_results() {
    python3 -B - "$run_root" "$log_root" "$repo_root" "$s015_root" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
source, dest, repo, reused = map(Path, sys.argv[1:])
for item in source.rglob('*'):
    if item.is_file() and item.suffix in ('.log', '.json', '.bin'):
        # This run only writes the 6/15-channel captures, never the old large-C bins.
        if item.stat().st_size > 10 * 1024 * 1024 and item.suffix == '.bin':
            raise RuntimeError('unexpected large binary in bounded S017 captures: ' + str(item))
        target = dest / item.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
tests = repo / 'people/yuhongming-2026/SyncBatchNormGatherStats_2332/workdir/code/tests'
files = [tests / name for name in ('s017_audit_existing.py', 's017_cloud.sh', 's015_experiment.py',
    's015_prepare.py', 's013_probe.py', 's013_cases.py', 's010_builtin_compare.py', 's010_compact.py', 's007_matrix.py')]
files += [tests.parent / 'samples' / name for name in ('reference.py', 'sample.py')]
hashes = {str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True,
                        capture_output=True, check=True).stdout.strip()
(dest / 'SOURCE.json').write_text(json.dumps(dict(commit=commit, scripts_sha256=hashes,
    reused_s015=str(reused), production_baseline='140dbdf', kernel_builds=0,
    note='Quantization-preserving diagnostic only; D platform route rejected.'), indent=2) + '\n', encoding='utf-8')
print('Archived S017 full logs and small captures: ' + str(dest))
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

if ! stage selftest python3 -B tests/s017_audit_existing.py --self-test --output "$run_root/selftest"; then exit 2; fi
stage audit_capture python3 -B tests/s017_audit_existing.py --s015-root "$s015_root" \
    --capture-compact --output "$run_root/audit"
rc=$?
printf '\nS017 exit=%s; no new candidate is submitted. Logs: %s\n' "$rc" "$log_root"
exit "$rc"
