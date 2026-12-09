#!/bin/bash
# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

set -eo pipefail

usage() {
    cat <<'EOF'
Usage: ./run.sh [-n RANKS] [--build-only | --run-only] [--build-dir DIR]
                [--aic=N] [--reuse-group-tiles=N]
Build and run CCU GEMM AllReduce (default: 2 ranks, or the allocated card count).
Set ASCEND_CANN_PATH to the CANN set_env.sh and MPI_HOME to an MPICH install
when they are outside the usual paths. If present, task-submit allocates cards.
EOF
}

fail() {
    printf '%s\n' "$*" >&2
    exit 1
}

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
build_dir="$script_dir/build"
ranks=""
mode=${TASK_DEVICE:+run}
mode=${mode:-all}
gemm_args=()
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        -n|--nranks) ranks=${2:?"Missing rank count"}; shift ;;
        --build-dir) build_dir=${2:?"Missing build directory"}; shift ;;
        --build-only) mode=build ;;
        --run-only) mode=run ;;
        --aic=*|--reuse-group-tiles=*) gemm_args+=("$1") ;;
        --device)
            [[ -n "${TASK_DEVICE:-}" && "${2:-}" == "$TASK_DEVICE" ]] || fail "Invalid task-submit device argument"
            shift
            ;;
        *) fail "Unknown option: $1. See --help." ;;
    esac
    shift
done

if [[ -n "${TASK_DEVICE:-}" && "$mode" != build ]]; then
    [[ "$TASK_DEVICE" =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "Invalid TASK_DEVICE: $TASK_DEVICE"
    IFS=, read -r -a devices <<< "$TASK_DEVICE"
    ranks=${ranks:-${#devices[@]}}
    [[ "$ranks" == "${#devices[@]}" ]] || fail "Requested $ranks ranks but task-submit allocated ${#devices[@]} cards"
    export ASCEND_RT_VISIBLE_DEVICES="$TASK_DEVICE"
fi
ranks=${ranks:-2}
[[ "$ranks" =~ ^[1-8]$ ]] || fail "Rank count must be between 1 and 8"
build_dir=$(realpath -m -- "$build_dir")
export GEMM_AR_DIR=${GEMM_AR_DIR:-"$script_dir"}
export GEMM_AR_DIR=$(realpath -m -- "$GEMM_AR_DIR")

cann_env=${ASCEND_CANN_PATH:-}
if [[ -z "$cann_env" ]]; then
    if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        cann_env="$ASCEND_HOME_PATH/set_env.sh"
    else
        cann_env=$(printf '%s\n' /usr/local/Ascend/cann-*/set_env.sh | sort -V | tail -1)
    fi
fi
[[ -f "$cann_env" ]] || fail "Set ASCEND_CANN_PATH to the CANN set_env.sh"
export ASCEND_CANN_PATH=$(realpath -- "$cann_env")
source "$ASCEND_CANN_PATH"

fixture="$GEMM_AR_DIR/input/M5416_K6144_N1408_R${ranks}"
missing=0
for name in A B golden; do
    [[ -s "${fixture}_${name}.bin" ]] || missing=$((missing + 1))
done
if (( missing )); then
    if [[ "$mode" == run ]] || (( missing != 3 )); then
        fail "Incomplete input for $ranks ranks in $GEMM_AR_DIR/input. Prepare it with gen_data.py before running."
    fi
    python3 "$script_dir/gen_data.py" --ranks "$ranks" --case-dir "$GEMM_AR_DIR"
fi

if [[ "$mode" != run ]]; then
    cmake -S "$script_dir" -B "$build_dir"
    cmake --build "$build_dir" --target ccu_gemm_ar
fi
[[ "$mode" != build ]] || exit 0
[[ -x "$build_dir/bin/ccu_gemm_ar" ]] || fail "Build ccu_gemm_ar first with --build-only"

if [[ -n "${MPI_HOME:-}" ]]; then
    export MPI_HOME=$(realpath -- "$MPI_HOME")
    mpi_run="$MPI_HOME/bin/mpirun"
    mpi_lib="$MPI_HOME/lib"
    [[ -f "$mpi_lib/libmpi.so" ]] || mpi_lib="$MPI_HOME/lib64"
    export MPI_LIB_PATH=${MPI_LIB_PATH:-"$mpi_lib/libmpi.so"}
    export LD_LIBRARY_PATH="$mpi_lib:${LD_LIBRARY_PATH:-}"
else
    mpi_run=$(command -v mpirun.mpich || command -v mpirun || true)
fi
[[ -x "$mpi_run" ]] || fail "Add MPICH to PATH or set MPI_HOME"

if [[ -z "${TASK_DEVICE:-}" ]] && command -v task-submit >/dev/null; then
    task_args=()
    for var in ASCEND_CANN_PATH MPI_HOME MPI_LIB_PATH GEMM_AR_DIR PTO_CCU_GEMM_AR_USE_XN \
        PTO_CCU_FUSION_FORCE_GM HCCL_OP_EXPANSION_MODE HCCL_PTO_GATE_DIE_ID ASCEND_GLOBAL_LOG_LEVEL; do
        if [[ -v "$var" ]]; then
            task_args+=(--env "$var=${!var}")
        fi
    done
    printf -v task_command '%q ' "$script_dir/run.sh" --run-only --nranks "$ranks" --build-dir "$build_dir" "${gemm_args[@]}"
    exec task-submit --device auto --device-num "$ranks" "${task_args[@]}" --run "$task_command"
fi

export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-CCU_MS}
printf 'ccu_gemm_ar ranks=%s devices=%s\n' "$ranks" "${ASCEND_RT_VISIBLE_DEVICES:-default}"
exec "$mpi_run" -n "$ranks" "$build_dir/bin/ccu_gemm_ar" "${gemm_args[@]}"
