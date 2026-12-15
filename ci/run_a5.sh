#!/usr/bin/env bash
# Copyright (c) 2026, Lu Lu
set -euo pipefail

# Host configuration in the runner account's home directory.
config="${HOME:?Runner HOME is not set}/deepep-ci/runner.env"
if [[ ! -f "$config" ]]; then
    echo "Missing $config; follow docs/ci.md" >&2
    exit 1
fi
source "$config"
: "${DEEPEP_CI_DEVICES:?Set the reserved device IDs in runner.env}"
: "${DEEPEP_CI_MASTER_PORT:?Set a reserved master port in runner.env}"
: "${DEEPEP_CI_SHMEM_PORT:?Set a reserved SHMEM port in runner.env}"
: "${SHMEM_ROOT:?Set the destination for the CI-built SHMEM SDK}"
: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh in runner.env}"
: "${DEEPEP_CI_LOCK:?Set one shared absolute machine lock path}"
export DEEPEP_CI_DEVICES DEEPEP_CI_MASTER_PORT DEEPEP_CI_SHMEM_PORT SHMEM_ROOT ASCEND_HOME_PATH
export DEEPEP_NPU_ARCH=Ascend950
export DEEPEP_MEGAMOE_TIMER=OFF DEEPEP_BUILD_EP_GMM_FUSED=OFF
unset PYTHONPATH PYTHONOPTIMIZE
command -v flock >/dev/null
command -v g++ >/dev/null

# All DeepEP runners on this host must use the same lock. The administrator
# reserves the corresponding devices and ports from non-CI workloads too.
exec 9>"$DEEPEP_CI_LOCK"
flock --exclusive --timeout 600 9
trusted_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ci_python="${DEEPEP_CI_PYTHON:-python3}"

publish_shmem_sdk() (
    local_stage=$(mktemp -d -- "$(dirname -- "$SHMEM_ROOT")/.shmem-sdk.XXXXXXXX")
    trap '
        if [[ -e "$local_stage/previous" || -L "$local_stage/previous" ]] &&
           [[ ! -e "$SHMEM_ROOT" && ! -L "$SHMEM_ROOT" ]]; then
            mv -T -- "$local_stage/previous" "$SHMEM_ROOT" || exit 1
        fi
        rm -rf -- "$local_stage"
    ' EXIT
    cp -a -- "$trusted_root/third-party/shmem/install/shmem/." "$local_stage/sdk"
    "$ci_python" "$trusted_root/scripts/record_shmem_sdk.py" --sdk "$local_stage/sdk" --check

    if [[ -f "$SHMEM_ROOT/deepep-sdk.json" ]]; then
        mv -T -- "$SHMEM_ROOT" "$local_stage/previous"
    elif [[ -e "$SHMEM_ROOT" || -L "$SHMEM_ROOT" ]]; then
        if ! rmdir -- "$SHMEM_ROOT"; then
            printf 'SHMEM_ROOT contains an unrecognized installation: %s\n' "$SHMEM_ROOT" >&2
            exit 1
        fi
    fi
    mv -T -- "$local_stage/sdk" "$SHMEM_ROOT"
)

trusted_pin=$(env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$trusted_root" rev-parse --verify HEAD:third-party/shmem)
source_pin=$(env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$1" rev-parse --verify HEAD:third-party/shmem)
if [[ "$source_pin" == "$trusted_pin" ]]; then
    printf '%s\n' 'Building the SHMEM SDK pinned by trusted CI'
    env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$trusted_root" submodule update --init --recursive -- third-party/shmem
    "$ci_python" "$trusted_root/scripts/build_shmem.py" --rebuild
    mkdir -p -- "$(dirname -- "$SHMEM_ROOT")"
    publish_shmem_sdk
else
    # Dependency updates may only use an SDK staged by the runner maintainer.
    # Never build a PR-supplied submodule or overwrite the default SDK here.
    [[ "$source_pin" =~ ^[0-9a-f]{40}$ ]] || exit 1
    export SHMEM_ROOT="$HOME/deepep-ci/shmem-sdks/$source_pin"
    printf 'Checking preinstalled SHMEM SDK for %s\n' "$source_pin"
fi
if [[ "${CI_MODE:-}" == auto ]]; then
    export DEEPEP_BUILD_MEGAMOE=OFF
else
    export DEEPEP_BUILD_MEGAMOE=ON
    printf '%s\n' 'Checking out the CATLASS headers pinned by trusted CI'
    env -u LD_LIBRARY_PATH -u LD_PRELOAD git -C "$trusted_root" submodule update --init -- third-party/catlass
    export CATLASS_ROOT="$trusted_root/third-party/catlass"
fi
unset PYTHONPATH PYTHONOPTIMIZE
"$ci_python" "$trusted_root/ci/run_a5.py" --source "$1" --output "$2"
