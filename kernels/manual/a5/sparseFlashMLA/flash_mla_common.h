/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef FLASH_MLA_BF16_COMMON_H_
#define FLASH_MLA_BF16_COMMON_H_

#include "flash_mla_layout.h"

#ifndef FLASH_MLA_SIM_RUNTIME
#define FLASH_MLA_SIM_RUNTIME 1
#endif
#ifndef FLASH_MLA_MARK_STAMP_COMPUTE_PIPE
#define FLASH_MLA_MARK_STAMP_COMPUTE_PIPE 0
#endif
#ifndef FLASH_MLA_MARK_STAMP_DATA_PIPE
#define FLASH_MLA_MARK_STAMP_DATA_PIPE 0
#endif
static_assert(FLASH_MLA_SIM_RUNTIME == 0 || FLASH_MLA_SIM_RUNTIME == 1, "FLASH_MLA_SIM_RUNTIME must be 0 or 1");
static_assert(
    FLASH_MLA_MARK_STAMP_COMPUTE_PIPE == 0 || FLASH_MLA_MARK_STAMP_COMPUTE_PIPE == 1,
    "FLASH_MLA_MARK_STAMP_COMPUTE_PIPE must be 0 or 1");
static_assert(
    FLASH_MLA_MARK_STAMP_DATA_PIPE == 0 || FLASH_MLA_MARK_STAMP_DATA_PIPE == 1,
    "FLASH_MLA_MARK_STAMP_DATA_PIPE must be 0 or 1");
// The runtime/stamp contract applies to both host and device compilation.
static_assert(
    !FLASH_MLA_SIM_RUNTIME || (!FLASH_MLA_MARK_STAMP_COMPUTE_PIPE && !FLASH_MLA_MARK_STAMP_DATA_PIPE),
    "Profiling stamps require RUN_MODE=npu; simulator builds require "
    "FLASH_MLA_MARK_STAMP_COMPUTE_PIPE=0 and FLASH_MLA_MARK_STAMP_DATA_PIPE=0");

#if defined(__CCE__)
#include <pto/pto-inst.hpp>
#endif

namespace flash_mla_bf16 {
#if defined(__CCE__)
using namespace pto;
#endif
#ifdef __DAV_CUBE__
constexpr bool DAV_CUBE = true;
#else
constexpr bool DAV_CUBE = false;
#endif
#ifdef __DAV_VEC__
constexpr bool DAV_VEC = true;
#else
constexpr bool DAV_VEC = false;
#endif

enum Event : uint32_t {
    KV_REGION_0 = 0,
    KV_REGION_1 = 2,
    SCORE_READY = 4,
    RESCALE_READY = 7,
    P_READY = 8,
    PV_READY = 10
};
constexpr uint32_t AIV1_EVENT_OFFSET = 16;
// Event numbers belong to a direction and an AIV endpoint. Opposite directions
// may reuse a number; each endpoint has 16 IDs, with Vec1 addressed at ID + 16.
// Data FIFOs use their base ID for readiness and base + 1 for release.
static_assert(
    KV_REGION_0 + 1 < KV_REGION_1 && KV_REGION_1 + 1 < SCORE_READY && SCORE_READY + 1 < RESCALE_READY &&
        RESCALE_READY < P_READY && P_READY + 1 < PV_READY && PV_READY + 1 < AIV1_EVENT_OFFSET,
    "Cross-core data and control events must fit disjoint 16-ID ranges");
// Factor-256 slack expressed in natural-log scaled-score units.
constexpr float RESCALE_THRESHOLD = 5.545177444479562f;
constexpr uint32_t RESCALE_SSBUF_BASE = 0x100;
constexpr uint32_t RESCALE_SSBUF_SLOT_BYTES = 32;
constexpr uint32_t RESCALE_SSBUF_REPLY_OFFSET = 16;
#if defined(__CCE__)
AICORE inline uint32_t rescaleSlotAddress(uint32_t slot)
{
    return RESCALE_SSBUF_BASE + (slot % BUFFER_NUM) * RESCALE_SSBUF_SLOT_BYTES;
}
#endif
#if defined(__CCE_AICORE__)
// Data channels split rows between A5's two vector cores. Control
// channels send a scalar per endpoint and never split a tile.
static_assert(AIV_PER_CUBE == 2);
constexpr auto VECTOR_RATIO = VecCubeRatio::V2C1_VECS;
constexpr auto DATA_SPLIT = TileSplitAxis::TILE_UP_DOWN;
constexpr auto CTRL_SPLIT = TileSplitAxis::TILE_NO_SPLIT;
constexpr auto PV_EXPORT = AccToVecMode::DualModeSplitM;
using CacheShape = Shape<1, 1, 1, DYNAMIC, CACHE_RECORD_BYTES>;
using CacheTensor = GlobalTensor<uint8_t, CacheShape, pto::Stride<1, 1, 1, CACHE_RECORD_BYTES, 1>>;
using MatQPart = Tile<TileType::Mat, bfloat16_t, M, Q_PART_D, BLayout::ColMajor, M, Q_PART_D, SLayout::RowMajor, 512>;
using MatK = Tile<
    TileType::Mat, bfloat16_t, D, KV_REGION_TOKENS, BLayout::RowMajor, D, KV_REGION_TOKENS, SLayout::ColMajor, 512>;
using MatV = Tile<
    TileType::Mat, bfloat16_t, KV_REGION_TOKENS, D, BLayout::ColMajor, KV_REGION_TOKENS, D, SLayout::RowMajor, 512>;
using MatP = Tile<TileType::Mat, bfloat16_t, M, N, BLayout::ColMajor, M, N, SLayout::RowMajor, 512>;
using VecKvNz = Tile<
    TileType::Vec, bfloat16_t, K_CHUNK, D, BLayout::ColMajor, K_CHUNK, D, SLayout::RowMajor, 512, PadValue::Null,
    CompactMode::RowPlusOne>;
static_assert(VecKvNz::StorageBytes == KV_NZ_BYTES);
using VecPNz = Tile<
    TileType::Vec, bfloat16_t, AIV_M, N, BLayout::ColMajor, AIV_M, N, SLayout::RowMajor, 512, PadValue::Null,
    CompactMode::RowPlusOne>;
static_assert(VecPNz::StorageBytes == P_NZ_BYTES);
using VecScore = Tile<TileType::Vec, float, AIV_M, N, BLayout::RowMajor, AIV_M, N>;
using VecPvFragment = Tile<TileType::Vec, float, AIV_M, PV_N, BLayout::RowMajor, AIV_M, PV_N>;
using VecPv = Tile<TileType::Vec, float, AIV_M, D, BLayout::RowMajor, AIV_M, D>;
#else
struct CacheTensor;
struct VecKvNz;
struct VecScore;
struct VecPvFragment;
#endif

#if defined(__CCE_AICORE__)
template <uint32_t Region>
using ManagedKv = TPipe<Region == 0 ? KV_REGION_0 : KV_REGION_1, Direction::DIR_V2C, KV_REGION_BYTES, KV_BUFFER_NUM>;

struct KvPipes {
    ManagedKv<0> first{nullptr, 0, L1_K};
    ManagedKv<1> second{nullptr, 0, L1_K + KV_REGION_RING_BYTES};

    template <uint32_t Region>
    AICORE ManagedKv<Region>& get()
    {
        static_assert(Region < KV_REGIONS);
        if constexpr (Region == 1) {
            return second;
        } else {
            return first;
        }
    }
};

struct KvKViews {
    MatK region[KV_REGIONS];
};

// One FIFO spans all jobs. Only nonempty attention tiles advance its P cursor.
using ManagedP = TPipe<P_READY, DIR_V2C, P_SLOT_STRIDE, BUFFER_NUM>;
using ScorePipe = TPipe<SCORE_READY, DIR_C2V, UB_SCORE_SLOT_STRIDE, SCORE_BUFFER_NUM, 2, false, true>;
using DataPipeCtrlConfig = CtrlPipeConfig<CtrlMergeMode::OR, VECTOR_RATIO>;
// A conditional export must fit before FIX publishes the next score. Return each slot after its GU.
using PvPipe = TPipe<PV_READY, DIR_C2V, UB_PV_SLOT_STRIDE, PV_FRAGMENTS, 2, false, false, DataPipeCtrlConfig, 1>;

struct CubeOutputPipes {
    ScorePipe score{nullptr, UB_SCORE, 0};
    PvPipe pv{nullptr, UB_PV, 0};
};

using RescaleCtrl = Tile<TileType::Ctrl, uint32_t, 1, 1>;
using RescaleRequestConfig = CtrlPipeConfig<CtrlMergeMode::OR, VECTOR_RATIO, true, false>;
using RescaleReplyConfig = CtrlPipeConfig<CtrlMergeMode::NONE, VECTOR_RATIO, true, false>;
// Each AIV consumes its previous reply before its next request. AIC waits for
// both requests before replying, so this exchange owns reuse of the SSBUF slot.
// Depth-one pipes use the caller's slot and retain event 7 in both directions.
// Backward credits are disabled: event 8 already belongs to P_READY.
using RescaleRequest = TPipe<RESCALE_READY, Direction::DIR_V2C_CTRL, 4, 1, 1, false, false, RescaleRequestConfig>;
using RescaleReply = TPipe<RESCALE_READY, Direction::DIR_C2V_CTRL, 4, 1, 1, false, false, RescaleReplyConfig>;
#else
struct ScorePipe;
struct PvPipe;
struct CubeOutputPipes;
struct KvKViews;
struct KvPipes;
struct ManagedP;
#endif

} // namespace flash_mla_bf16
#endif // FLASH_MLA_BF16_COMMON_H_
