/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MANUAL_A5_CCU_GEMM_AR_CONFIG_H
#define PTO_MANUAL_A5_CCU_GEMM_AR_CONFIG_H

#include <cstdint>

#include "ccu_gemm_ar.hpp"

constexpr uint32_t G_ORIG_M = 5416;
constexpr uint32_t G_ORIG_K = 6144;
constexpr uint32_t G_ORIG_N = 1408;
constexpr uint32_t G_BASE_M = ccu_gemm_ar::kTileM;
constexpr uint32_t G_BASE_K = 64;
constexpr uint32_t G_BASE_N = ccu_gemm_ar::kTileN;
constexpr uint32_t COMPUTE_BLOCK_NUM = 32;

#if defined(AICORE)
#define CCU_GEMM_AR_INLINE AICORE inline
#else
#define CCU_GEMM_AR_INLINE inline
#endif

CCU_GEMM_AR_INLINE constexpr uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

constexpr uint32_t G_M = CeilDiv(G_ORIG_M, G_BASE_M) * G_BASE_M;
constexpr uint32_t G_K = G_ORIG_K;
constexpr uint32_t G_N = CeilDiv(G_ORIG_N, G_BASE_N) * G_BASE_N;
constexpr uint32_t G_M_TILES = G_M / G_BASE_M;
constexpr uint32_t G_N_TILES = G_N / G_BASE_N;
constexpr uint32_t G_NUM_TILES = G_M_TILES * G_N_TILES;

#ifndef CONFIG_COMM_GROUP_TILES
#define CONFIG_COMM_GROUP_TILES 26
#endif
#ifndef CONFIG_COMM_GROUP_G0
#define CONFIG_COMM_GROUP_G0 CONFIG_COMM_GROUP_TILES
#endif
#ifndef CONFIG_COMM_GROUP_GMID
#define CONFIG_COMM_GROUP_GMID CONFIG_COMM_GROUP_TILES
#endif
#ifndef CONFIG_COMM_GROUP_GTAIL
#define CONFIG_COMM_GROUP_GTAIL 0
#endif

constexpr uint32_t G_COMM_GROUP_G0 = CONFIG_COMM_GROUP_G0;
constexpr uint32_t G_COMM_GROUP_GMID = CONFIG_COMM_GROUP_GMID;
constexpr uint32_t G_COMM_GROUP_GTAIL = CONFIG_COMM_GROUP_GTAIL;
static_assert(G_COMM_GROUP_G0 > 0 && G_COMM_GROUP_GMID > 0, "group sizes must be positive");

CCU_GEMM_AR_INLINE constexpr uint32_t CcuGgCountGroups(uint32_t n, uint32_t g0, uint32_t gMid, uint32_t gTail)
{
    if (n == 0 || g0 == 0 || gMid == 0) {
        return 0;
    }
    if (n <= g0) {
        return 1;
    }
    uint32_t left = n - g0;
    if (gTail != 0 && left > gTail) {
        // middle groups then one explicit tail
        const uint32_t midTiles = left - gTail;
        return 1 + CeilDiv(midTiles, gMid) + 1;
    }
    return 1 + CeilDiv(left, gMid);
}

static constexpr uint32_t G_NUM_GROUPS =
    CcuGgCountGroups(G_NUM_TILES, G_COMM_GROUP_G0, G_COMM_GROUP_GMID, G_COMM_GROUP_GTAIL);
static constexpr uint64_t G_TILE_BYTES = static_cast<uint64_t>(G_BASE_M) * G_BASE_N * sizeof(uint16_t);

CCU_GEMM_AR_INLINE constexpr uint32_t CcuGgSegmentSizeTiles(uint32_t g)
{
    if (g == 0) {
        return G_COMM_GROUP_G0;
    }
    if (G_COMM_GROUP_GTAIL != 0 && g == G_NUM_GROUPS - 1) {
        return G_COMM_GROUP_GTAIL;
    }
    return G_COMM_GROUP_GMID;
}

// Snake-scan dispatch: even M-rows left-to-right, odd M-rows right-to-left.
// linearIdx is the completion-order slot; (mi, ni) is the logical grid tile.
CCU_GEMM_AR_INLINE void CcuGgSwizzleTileIndex(uint32_t linearIdx, uint32_t& mi, uint32_t& ni)
{
    constexpr uint32_t sw = G_N_TILES;
    const uint32_t row = linearIdx / sw;
    const uint32_t local = linearIdx % sw;
    mi = row;
    ni = (row & 1) ? (sw - 1 - local) : local;
    if (mi >= G_M_TILES) {
        mi = linearIdx / G_N_TILES;
        ni = linearIdx % G_N_TILES;
    }
}

#undef CCU_GEMM_AR_INLINE

#endif // PTO_MANUAL_A5_CCU_GEMM_AR_CONFIG_H
