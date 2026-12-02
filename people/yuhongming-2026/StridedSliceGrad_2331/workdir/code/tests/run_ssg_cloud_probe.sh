#!/usr/bin/env bash
# G002c: build, actual device cases, optional profiler, lossless evidence archive.
set -eo pipefail
SSG_CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSG_REPO_ROOT="$(git -C "$SSG_CODE_ROOT" rev-parse --show-toplevel)"
SSG_OUT="${SSG_PROBE_OUT:-/tmp/ssg2331_G002c_$(date +%Y%m%d_%H%M%S)_$$}"
SSG_JOBS="${SSG_JOBS:-8}"
if [[ -e "$SSG_OUT" ]]; then
    echo "Refusing to overwrite existing evidence directory: $SSG_OUT" >&2
    exit 2
fi
mkdir -p "$SSG_OUT"
SSG_OUT="$(cd "$SSG_OUT" && pwd)"

finish() {
    local rc=$?
    trap - EXIT
    set +e
    printf 'pipeline_returncode=%s\n' "$rc" > "$SSG_OUT/pipeline_returncode.log"
    tar -czf "${SSG_OUT}.tar.gz" -C "$(dirname "$SSG_OUT")" "$(basename "$SSG_OUT")"
    local archive_rc=$?
    if (( archive_rc != 0 )); then
        echo "Evidence packaging failed; original directory retained: $SSG_OUT" >&2
        if (( rc == 0 )); then rc=3; fi
    else
        echo "EVIDENCE_ARCHIVE=${SSG_OUT}.tar.gz"
    fi
    echo "PIPELINE_RETURNCODE=$rc"
    exit "$rc"
}
trap finish EXIT

run_logged() {
    local stage=$1
    shift
    set +e
    "$@" 2>&1 | tee "$SSG_OUT/$stage.log"
    local stage_status=("${PIPESTATUS[@]}")
    local command_rc=${stage_status[0]}
    if (( command_rc == 0 && stage_status[1] != 0 )); then command_rc=${stage_status[1]}; fi
    set -e
    printf '%s\n' "$command_rc" > "$SSG_OUT/$stage.returncode.log"
    return "$command_rc"
}

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for env_file in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann/set_env.sh; do
        if [[ -f "$env_file" ]]; then
            source "$env_file"
            break
        fi
    done
fi
: "${ASCEND_HOME_PATH:?CANN environment missing; source the installed set_env.sh first}"
cd "$SSG_CODE_ROOT"
python3 -c 'import numpy; print("numpy=" + numpy.__version__)'

{
    date -u '+UTC %Y-%m-%dT%H:%M:%SZ'
    git -C "$SSG_REPO_ROOT" rev-parse HEAD
    git -C "$SSG_REPO_ROOT" status --short -- "people/yuhongming-2026/StridedSliceGrad_2331" "tasks/active/StridedSliceGrad_2331"
    printf 'ASCEND_HOME_PATH=%s\nDEVICE_ID=%s\n' "$ASCEND_HOME_PATH" "${DEVICE_ID:-0}"
    uname -a
    python3 --version
    cmake --version
} > "$SSG_OUT/environment.log" 2>&1
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info > "$SSG_OUT/npu_smi.log" 2>&1 || true
fi
mkdir -p "$SSG_OUT/source/op_host" "$SSG_OUT/source/op_kernel" "$SSG_OUT/source/tests" "$SSG_OUT/source/samples"
cp op_host/*.cpp op_host/*.h "$SSG_OUT/source/op_host/"
cp op_kernel/*.cpp op_kernel/*.h "$SSG_OUT/source/op_kernel/"
cp build.sh CMakeLists.txt "$SSG_OUT/source/"
cp samples/reference.py "$SSG_OUT/source/samples/"
cp tests/ssg_cloud_probe.py tests/ssg_probe_matrix.py tests/ssg_collect_profile.py tests/run_ssg_cloud_probe.sh "$SSG_OUT/source/tests/"
cp -R tests/npu_runner "$SSG_OUT/source/tests/"
find "$SSG_OUT/source" -type f -print0 | sort -z | xargs -0 sha256sum > "$SSG_OUT/source_sha256.log"

# A failed legacy sample still leaves useful ABI evidence. Proceed only when the
# current build actually reached its successful-package marker.
if run_logged build_e bash build.sh "-j$SSG_JOBS" -e; then
    echo "Legacy Tensor sample passed."
else
    if ! python3 - "$SSG_OUT/build_e.log" <<'PY'
import sys
from pathlib import Path
text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
raise SystemExit(0 if "[INFO] Build completed successfully!" in text else 1)
PY
    then
        echo "Build did not complete; see build_e.log."
        exit 1
    fi
    echo "Legacy sample failed after a successful build; running the six Tensor ABI cases for diagnosis."
fi

SSG_VENDOR="$SSG_CODE_ROOT/build/packages/vendors/strided_slice_grad_custom"
export ASCEND_CUSTOM_OPP_PATH="$SSG_VENDOR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$SSG_VENDOR/op_api/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
cp "$SSG_VENDOR/op_api/include/aclnn_strided_slice_grad.h" "$SSG_OUT/generated_aclnn_strided_slice_grad.h"
run_logged runner_configure cmake -S tests/npu_runner -B "$SSG_OUT/runner_build" "-DOPP_ROOT=$SSG_VENDOR"
run_logged runner_build cmake --build "$SSG_OUT/runner_build" --parallel "$SSG_JOBS"
SSG_RUNNER="$SSG_OUT/runner_build/ssg_npu_runner"
if run_logged npu_matrix python3 -u tests/ssg_cloud_probe.py \
    --runner "$SSG_RUNNER" --output "$SSG_OUT/matrix" --suite "${SSG_SUITE:-full}" \
    --oracle "${SSG_ORACLE:-auto}" --device "${DEVICE_ID:-0}" \
    --timeout "${SSG_CASE_TIMEOUT:-60}" --expected-library-root "$SSG_VENDOR/op_api/lib"; then
    echo "NPU matrix precision passed."
else
    echo "NPU matrix did not pass; profile is blocked."
    exit 1
fi
if [[ "${SSG_PROFILE:-1}" == "1" ]]; then
    run_logged profile python3 -u tests/ssg_collect_profile.py --matrix "$SSG_OUT/matrix" \
        --runner "$SSG_RUNNER" --output "$SSG_OUT/profiles" --device "${DEVICE_ID:-0}"
else
    printf '%s\n' 'SSG_PROFILE=0: kernel timing not collected' > "$SSG_OUT/profile_disabled.log"
fi
