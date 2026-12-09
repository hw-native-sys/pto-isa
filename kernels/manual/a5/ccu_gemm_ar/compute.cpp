/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Cube GEMM issues tiles in snake order and stores them in packed slots.
// groupDone[g] tracks when the AIV can submit that group.

#ifndef PIPE_FIX
#define PIPE_FIX static_cast<pipe_t>(10)
#endif

#include <pto/pto-inst.hpp>

#include "ccu_group_table.hpp"
#include "config.h"
#include "gemm_k_iteration.hpp"
#include "ccu_gemm_ar.hpp"

using namespace pto;

constexpr uint32_t kKLoop = G_K / G_BASE_K;
constexpr uint32_t kStepK = 4;
static_assert(kKLoop % kStepK == 0, "K loop must be a multiple of stepK");

using MatA = Tile<
    TileType::Mat, half, G_BASE_M, G_BASE_K * kStepK, BLayout::ColMajor, G_BASE_M, G_BASE_K * kStepK,
    SLayout::RowMajor>;
using MatB = Tile<
    TileType::Mat, half, G_BASE_K * kStepK, G_BASE_N, BLayout::RowMajor, G_BASE_K * kStepK, G_BASE_N,
    SLayout::ColMajor>;
using Left = TileLeft<half, G_BASE_M, G_BASE_K, G_BASE_M, G_BASE_K>;
using Right = TileRight<half, G_BASE_K, G_BASE_N, G_BASE_K, G_BASE_N>;
using Acc = TileAcc<float, G_BASE_M, G_BASE_N, G_BASE_M, G_BASE_N>;

__global__ __aicore__ void gemm_ar_cube(ccu_gemm_ar::ComputeArgs args)
{
    const int core = get_block_idx();
    if (core >= static_cast<int>(args.blocks)) {
        return;
    }
    MatA matA[2];
    MatB matB[2];
    constexpr size_t l1A = G_BASE_M * G_BASE_K * kStepK * sizeof(half);
    constexpr size_t l1B = G_BASE_K * kStepK * G_BASE_N * sizeof(half);
    TASSIGN(matA[0], 0);
    TASSIGN(matA[1], l1A);
    TASSIGN(matB[0], 2 * l1A);
    TASSIGN(matB[1], 2 * l1A + l1B);
    Left left[2];
    Right right[2];
    Acc acc;
    TASSIGN(left[0], 0);
    TASSIGN(left[1], G_BASE_M * G_BASE_K * sizeof(half));
    TASSIGN(right[0], 0);
    TASSIGN(right[1], G_BASE_K * G_BASE_N * sizeof(half));
    TASSIGN(acc, 0);

    auto* out = reinterpret_cast<__gm__ half*>(args.output);
    auto* lhs = reinterpret_cast<__gm__ half*>(args.lhs);
    auto* rhs = reinterpret_cast<__gm__ half*>(args.rhs);
    auto* map = reinterpret_cast<__gm__ const ccu_gemm_ar::CcuGroupTileMap*>(args.groupMap);
    auto* done = reinterpret_cast<__gm__ int32_t*>(args.groupDone);
    set_st_atomic_cfg(ATOMIC_S32, ATOMIC_SUM);

    for (int linear = core; linear < static_cast<int>(G_NUM_TILES); linear += static_cast<int>(args.blocks)) {
        uint32_t mi = 0;
        uint32_t ni = 0;
        CcuGgSwizzleTileIndex(static_cast<uint32_t>(linear), mi, ni);
        auto* tileA = lhs + static_cast<uint64_t>(mi) * G_BASE_M * args.kPerRank;
        auto* tileB = rhs + static_cast<uint64_t>(ni) * G_BASE_N * args.kPerRank;
        uint8_t mte2 = 0;
        uint8_t mte1 = 0;
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        for (uint32_t k = 0; k < kKLoop; ++k) {
            pto::manual::ProcessKIteration<
                float, half, half, G_M, G_K, G_N, G_BASE_M, G_BASE_K, G_BASE_N, kStepK, kStepK>(
                k, tileA, tileB, matA, matB, left, right, acc, mte2, mte1, args.kPerRank);
        }
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

        const uint32_t packed = map->packedOfLinear[linear];
        using ShapeC = TileShape2D<half, G_BASE_M, G_BASE_N>;
        using WholeC = BaseShape2D<half, G_BASE_M, G_BASE_N>;
        using Out = GlobalTensor<half, ShapeC, WholeC>;
        Out dst(out + static_cast<uint64_t>(packed) * G_BASE_M * G_BASE_N);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TSTORE(dst, acc);
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        const uint32_t group = map->groupOfLinear[linear];
        __gm__ int32_t* slot = done + static_cast<uint64_t>(group) * ccu_gemm_ar::kReadyStride;
        dcci(slot, SINGLE_CACHE_LINE);
        st_atomic<int32_t>(1, slot);
        dcci(slot, SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
}

extern "C" void LaunchGemmArCube(void* stream, const ccu_gemm_ar::ComputeArgs& args)
{
    gemm_ar_cube<<<args.blocks, nullptr, stream>>>(args);
}
