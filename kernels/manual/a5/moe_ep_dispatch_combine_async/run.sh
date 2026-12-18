#!/usr/bin/env bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PTO_EP_PYTHON:-python3}"
JOBS="${PTO_BUILD_JOBS:-2}"
ACTION=""
MODE=all
WORLD_SIZE=8
M=16384
H=7168
TOPK=6
EXPERTS=256
SEED=0
FIRST_DEVICE=0
CASE_DIR="$ROOT/build/fixture"
EXE="$ROOT/build/host/host/moe_ep_dispatch_combine_async"

usage() {
    echo "Usage: $0 {--build-only|--prepare-data|--run} [options]"
    echo "  --mode {all|dispatch}  --world-size 8  --m M  --hidden H"
    echo "  --topk 6  --experts 256  --seed SEED  --first-device ID"
}
while (($#)); do
    case "$1" in
        --build-only|--prepare-data|--run)
            [[ -z "$ACTION" ]] || { echo "Specify one action" >&2; exit 2; }
            ACTION="$1"; shift;;
        --help|-h)
            usage; exit 0;;
        --mode|--world-size|--m|--hidden|--topk|--experts|--seed|--first-device)
            [[ $# -ge 2 && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
            case "$1" in
                --mode) MODE="$2";;
                --world-size) WORLD_SIZE="$2";;
                --m) M="$2";;
                --hidden) H="$2";;
                --topk) TOPK="$2";;
                --experts) EXPERTS="$2";;
                --seed) SEED="$2";;
                --first-device) FIRST_DEVICE="$2";;
            esac
            shift 2;;
        *) echo "Unknown parameter: $1" >&2; exit 2;;
    esac
done
[[ -n "$ACTION" ]] || { usage >&2; exit 2; }
[[ "$MODE" == all || "$MODE" == dispatch ]] || { echo "Mode must be all or dispatch" >&2; exit 2; }
if [[ "$ACTION" != --build-only ]]; then
    [[ "$WORLD_SIZE" == 8 && "$M" =~ ^[1-9][0-9]{0,4}$ && "$M" -le 16384 &&
       "$H" =~ ^[1-9][0-9]{0,3}$ && "$H" -le 8192 && "$((H % 128))" == 0 &&
       "$TOPK" == 6 && "$EXPERTS" == 256 ]] || {
        echo "Dispatch requires EP8, M1..16384, H a positive multiple of 128 up to 8192, TopK6, E256, FP8." >&2
        exit 2
    }
    [[ "$MODE" == dispatch || "$H" == 7168 ]] || { echo "Combine requires hidden size 7168" >&2; exit 2; }
fi

setup_runtime() {
    if [[ -n "${CANN_SETUP:-}" ]]; then
        source "$CANN_SETUP"
    fi
    : "${ASCEND_HOME_PATH:?Source the CANN environment first or set CANN_SETUP}"
    : "${MPICH_ROOT:?Set MPICH_ROOT to the MPI installation directory}"
    export MPICH_ROOT
    MPI_BIN="$MPICH_ROOT/bin/mpirun"
    export MPI_LIB_PATH="${MPI_LIB_PATH:-$MPICH_ROOT/lib/libmpi.so}"
    export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:$MPICH_ROOT/lib:$ROOT/build/cce:${LD_LIBRARY_PATH:-}"
}

case "$ACTION" in
    --build-only)
        setup_runtime
        cmake -S "$ROOT/kernel" -B "$ROOT/build/cce"
        cmake --build "$ROOT/build/cce" --parallel "$JOBS"
        cmake -S "$ROOT" -B "$ROOT/build/host" -DCMAKE_CXX_COMPILER=g++
        cmake --build "$ROOT/build/host" --parallel "$JOBS"
        ;;
    --prepare-data)
        "$PYTHON" "$ROOT/scripts/prepare_inputs.py" \
            --m "$M" --hidden "$H" \
            --topk "$TOPK" --experts "$EXPERTS" --seed "$SEED"
        ;;
    --run)
        setup_runtime
        [[ -x "$EXE" ]] || { echo "Build first with --build-only" >&2; exit 76; }
        [[ -f "$CASE_DIR/host_manifest.txt" ]] || { echo "Prepare data first with --prepare-data" >&2; exit 75; }
        cd "$ROOT"
        "$MPI_BIN" -n "$WORLD_SIZE" "$EXE" --run --mode "$MODE" \
            --m "$M" --hidden "$H" --topk "$TOPK" --first-device "$FIRST_DEVICE"
        "$PYTHON" "$ROOT/scripts/check_outputs.py" --mode "$MODE"
        ;;
esac
