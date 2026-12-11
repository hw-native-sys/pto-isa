/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include <pto/pto-inst.hpp>
#include "common/dispatch_mega_combine_tiling.h"
#include "common/const_args.hpp"
#include "op_kernel/schedule/priority_sync.h"
#include "op_kernel/schedule/gmm_schedule.hpp"

constexpr uint16_t kMegaMoeFixedSecondAivSubblockFlagOffset = 16U;
// Separate SSBUF control words while GMM1 StageEnd and GMM2 overlap.
constexpr uint32_t kGmm1SwigluControlWordBase = 0U;
constexpr uint32_t kGmm2CombineControlWordBase = 4U;

AICORE inline uint16_t GmmCvAiv1Flag(uint16_t logicalFlag)
{
    return static_cast<uint16_t>(logicalFlag + kMegaMoeFixedSecondAivSubblockFlagOffset);
}

// Both CV stages use the same SSBUF credit protocol. The stage's independent
// FIFO depth, READY/FREE flags and SSBUF region are compile-time parameters.
// A control shadow is a submission hint, never a payload completion flag.
template <uint32_t Depth, uint16_t ReadyBase, uint16_t FreeBase, uint32_t WordBase>
struct GmmCvControl {
    template <typename Pipe>
    AICORE static inline void Publish(Pipe& pipe, const MegaMoeGmmTask& task)
    {
        const uint32_t slot = pipe.prod.controlIndex % Depth;
        if (pipe.prod.controlIndex >= Depth)
            wait_intra_block(PIPE_S, GmmCvAiv1Flag(FreeBase + slot));
        *Slot(slot) = PackGmmTaskControl(task);
        set_intra_block(PIPE_S, GmmCvAiv1Flag(ReadyBase + slot));
        ++pipe.prod.controlIndex;
        PriorityCvPublish(pipe.priorityControl, pipe.prod.controlIndex);
    }

    AICORE static inline uint32_t Read(uint32_t index)
    {
        const uint32_t slot = index % Depth;
        wait_intra_block(PIPE_S, static_cast<uint16_t>(ReadyBase + slot));
        const uint32_t control = *Slot(slot);
        set_intra_block(PIPE_S, static_cast<uint16_t>(FreeBase + slot));
        return control;
    }

private:
    AICORE static inline volatile __ssbuf__ uint32_t* Slot(uint32_t slot)
    {
        return reinterpret_cast<volatile __ssbuf__ uint32_t*>(0) + WordBase + slot;
    }
};

constexpr uint16_t kGmm1SwigluCvReadyFlag = 7U;
constexpr uint16_t kGmm1SwigluCvFreeFlag = 8U;
constexpr uint16_t kGmm1SwigluControlReadyFlagBase = 9U;
constexpr uint16_t kGmm1SwigluControlFreeFlagBase = 11U;
constexpr uint32_t kGmm1SwigluCvTileRows = 256U;
constexpr uint32_t kGmm1SwigluCvOutputCols = 256U;
constexpr uint32_t kGmm1SwigluCvFifoDepth = 1U;
constexpr uint32_t kGmm1SwigluControlFifoDepth = kGmm1SwigluCvFifoDepth + 1U;
// One payload carries the Gate and Up columns of one full accumulator.
constexpr uint32_t kGmm1SwigluCvSlotBytes = kGmm1SwigluCvTileRows * kGmm1SwigluCvOutputCols * sizeof(bfloat16_t);
constexpr uint32_t kGmm1SwigluCvBufferOffset = 0U;
constexpr uint32_t kGmm1SwigluCvBufferBytes = kGmm1SwigluCvFifoDepth * kGmm1SwigluCvSlotBytes;

struct Gmm1SwigluCvPipe {
    struct ProducerEndpoint {
        uint32_t tileIndex = 0U;
        uint32_t controlIndex = 0U;
    };
    ProducerEndpoint prod;
    __gm__ uint32_t* priorityPayload = nullptr;
    __gm__ uint32_t* priorityControl = nullptr;
    bool producerRequiresInitialFree = false;
};

using Gmm1SwigluCvPairTile = pto::Tile<
    pto::TileType::Vec, bfloat16_t, kGmm1SwigluCvTileRows, kGmm1SwigluCvOutputCols, pto::BLayout::RowMajor,
    pto::DYNAMIC, pto::DYNAMIC, pto::SLayout::NoneBox>;

static_assert(kGmm1SwigluCvBufferBytes == kMegaMoeSwigluUbBytes);
static_assert(kGmm1SwigluCvBufferOffset + kGmm1SwigluCvBufferBytes <= AtlasA5::UB_SIZE);
static_assert(
    kGmm1SwigluControlFreeFlagBase + kGmm1SwigluControlFifoDepth - 1U + kMegaMoeFixedSecondAivSubblockFlagOffset < 32U);

using Gmm1CvControl = GmmCvControl<
    kGmm1SwigluControlFifoDepth, kGmm1SwigluControlReadyFlagBase, kGmm1SwigluControlFreeFlagBase,
    kGmm1SwigluControlWordBase>;

AICORE inline void Gmm1SwigluProducerAllocate(Gmm1SwigluCvPipe& pipe)
{
    if (pipe.producerRequiresInitialFree || pipe.prod.tileIndex >= kGmm1SwigluCvFifoDepth) {
        wait_intra_block(PIPE_FIX, GmmCvAiv1Flag(kGmm1SwigluCvFreeFlag));
    }
}

AICORE inline void Gmm1SwigluProducerRecord(Gmm1SwigluCvPipe& pipe)
{
    set_intra_block(PIPE_FIX, GmmCvAiv1Flag(kGmm1SwigluCvReadyFlag));
    ++pipe.prod.tileIndex;
}

AICORE inline void Gmm1SwigluConsumerWait() { wait_intra_block(PIPE_V, kGmm1SwigluCvReadyFlag); }

AICORE inline void Gmm1SwigluConsumerPrime() { set_intra_block(PIPE_V, kGmm1SwigluCvFreeFlag); }

AICORE inline void Gmm1SwigluConsumerRelease() { set_intra_block(PIPE_V, kGmm1SwigluCvFreeFlag); }

constexpr uint32_t kGmm2CombineCvTileRows = kMegaMoeGmmTileM;
constexpr uint32_t kGmm2CombineCvTileCols = kMegaMoeGmmTileN;
constexpr uint32_t kGmm2CombineCvFifoDepth = 1U;
constexpr uint32_t kGmm2CombineCvSlotBytes = kMegaMoeCombinePayloadBytes;
constexpr uint32_t kGmm2CombineCvBufferBytes = kGmm2CombineCvFifoDepth * kGmm2CombineCvSlotBytes;

constexpr uint16_t kGmm2CombineCvReadyFlagBase = 3U;
constexpr uint16_t kGmm2CombineCvFreeFlagBase = kGmm2CombineCvReadyFlagBase + kGmm2CombineCvFifoDepth;
constexpr uint16_t kGmm2CombineControlReadyFlagBase = kGmm2CombineCvFreeFlagBase + kGmm2CombineCvFifoDepth;
constexpr uint16_t kGmm2CombineControlFreeFlagBase = kGmm2CombineControlReadyFlagBase + kGmm2CombineCvFifoDepth;
constexpr uint32_t kGmm2CombineControlFifoDepth = kGmm2CombineCvFifoDepth;
constexpr uint32_t kGmm2CombineCvBufferOffset = 0U;
constexpr uint32_t kGmm2CombineMetadataOffset = kGmm2CombineCvBufferOffset + kGmm2CombineCvBufferBytes;

struct Gmm2CombineCvPipe {
    struct ProducerEndpoint {
        uint32_t tileIndex = 0U;
        uint32_t controlIndex = 0U;
    };

    ProducerEndpoint prod;
    __gm__ uint32_t* priorityPayload = nullptr;
    __gm__ uint32_t* priorityControl = nullptr;
};

using Gmm2CombineCvTile = pto::Tile<
    pto::TileType::Vec, bfloat16_t, kGmm2CombineCvTileRows, kGmm2CombineCvTileCols, pto::BLayout::RowMajor,
    pto::DYNAMIC, pto::DYNAMIC, pto::SLayout::NoneBox>;

static_assert(kGmm2CombineCvSlotBytes == 128U * 1024U);
static_assert(kGmm2CombineMetadataOffset == kMegaMoeCombinePayloadBytes);
static_assert(kGmm2CombineCvFreeFlagBase + kGmm2CombineCvFifoDepth <= 16U);
static_assert(kGmm2CombineControlFreeFlagBase + kGmm2CombineControlFifoDepth <= 16U);
static_assert(
    kGmm2CombineControlFreeFlagBase + kGmm2CombineControlFifoDepth - 1U + kMegaMoeFixedSecondAivSubblockFlagOffset <
    32U);
using Gmm2CvControl = GmmCvControl<
    kGmm2CombineControlFifoDepth, kGmm2CombineControlReadyFlagBase, kGmm2CombineControlFreeFlagBase,
    kGmm2CombineControlWordBase>;

AICORE inline void Gmm2CombineProducerAllocate()
{
    wait_intra_block(PIPE_FIX, GmmCvAiv1Flag(kGmm2CombineCvFreeFlagBase));
}

AICORE inline void Gmm2CombineConsumerPrime()
{
    // Reused AIV1 UB remains owned by SwiGLU until its final stores drain.
    set_intra_block(PIPE_MTE3, kGmm2CombineCvFreeFlagBase);
}

AICORE inline void Gmm2CombineProducerRecord(Gmm2CombineCvPipe& pipe)
{
    set_intra_block(PIPE_FIX, GmmCvAiv1Flag(kGmm2CombineCvReadyFlagBase));
    ++pipe.prod.tileIndex;
}

AICORE inline void Gmm2CombineControlProducerDrain(Gmm2CombineCvPipe& pipe)
{
    if (pipe.prod.controlIndex != 0U) {
        wait_intra_block(PIPE_S, GmmCvAiv1Flag(kGmm2CombineControlFreeFlagBase));
    }
    pipe.prod.controlIndex = 0U;
}

AICORE inline void Gmm2CombineProducerDrainWave(Gmm2CombineCvPipe& pipe)
{
    if (pipe.prod.tileIndex != 0U) {
        wait_intra_block(PIPE_FIX, GmmCvAiv1Flag(kGmm2CombineCvFreeFlagBase));
    }
    pipe.prod.tileIndex = 0U;
}

AICORE inline void Gmm2CombineConsumerEnqueueReadyWait() { wait_intra_block(PIPE_MTE3, kGmm2CombineCvReadyFlagBase); }

AICORE inline void Gmm2CombineConsumerRelease() { set_intra_block(PIPE_MTE3, kGmm2CombineCvFreeFlagBase); }
