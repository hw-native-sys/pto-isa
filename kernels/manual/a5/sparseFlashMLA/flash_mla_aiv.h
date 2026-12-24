/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef FLASH_MLA_BF16_AIV_H_
#define FLASH_MLA_BF16_AIV_H_

#include "flash_mla_aic.h"
#include "flash_mla_api.h"
#include "custom/TGatherMetaData.hpp"
#include "custom/TDequantKey.hpp"
#include "custom/TSoftMaxRow.hpp"
#include "custom/TSoftMaxProb.hpp"
#include "custom/TGlobalUpdate.hpp"
#include "custom/TOutputNormalize.hpp"

namespace flash_mla_bf16 {
constexpr uint32_t RESCALE_LOCAL_EVENT = 4;
constexpr uint32_t RAW_EVENT_BASE = 4;
constexpr uint32_t INDEX_EVENT_BASE = 1;
constexpr uint32_t KV_NZ_EVENT_BASE = 2;
constexpr uint32_t P_NZ_EVENT = 1;
constexpr uint32_t OUTPUT_READY_EVENT_BASE = 4;
constexpr uint32_t OUTPUT_REUSE_EVENT = 4;
constexpr uint32_t SINK_EVENT_BASE = 6;
// V<->MTE2 uses index1..3, raw4..5 and sink6..7; ID0 is for local fences.
// The same IDs on MTE3<->V protect independent resources.
// V<->MTE2: metadata and raw slots have independent reuse/readiness credits.
static_assert(INDEX_EVENT_BASE + INDEX_BUFFER_NUM <= RAW_EVENT_BASE);
// V->S: metadata dispatch and rescale decisions use distinct publications.
static_assert(INDEX_EVENT_BASE + INDEX_BUFFER_NUM <= RESCALE_LOCAL_EVENT);
static_assert(RAW_EVENT_BASE + RAW_SLOT_NUM <= SINK_EVENT_BASE);
static_assert(
    RAW_SLOT_NUM == JOB_STATE_NUM && RAW_SLOT_NUM == KV_NZ_SLOT_NUM,
    "Pipeline initialization pairs raw, NZ and sink credits");
static_assert(SINK_EVENT_BASE + JOB_STATE_NUM <= 8);
// V signals each output fragment independently. MTE3 releases O and LSE together.
static_assert(KV_NZ_EVENT_BASE + KV_NZ_SLOT_NUM <= OUTPUT_READY_EVENT_BASE);
static_assert(OUTPUT_READY_EVENT_BASE + PV_FRAGMENTS <= 8);
static_assert(AIV_M == 32 && D == 512 && PV_N == 128, "Unsupported output VF geometry");

struct WideValidity {
    uint32_t countBits = 0;

    AICORE bool full() const
    {
        // The metadata VF reduces one FP32 validity flag per token.
        static_assert(N == 128);
        constexpr uint32_t FULL_COUNT_BITS = 0x43000000u; // 128.0f
        return countBits == FULL_COUNT_BITS;
    }
};
AICORE inline uint32_t indexMaskAddress(uint32_t metadataSlot, uint32_t metadataPart)
{
    return UB_INDEX + metadataSlot * INDEX_SLOT_STRIDE + metadataPart * N * sizeof(uint32_t);
}
AICORE inline uint32_t pairMetadataAddress(uint32_t metadataSlot, uint32_t metadataPart, uint32_t slice)
{
    return UB_INDEX + metadataSlot * INDEX_SLOT_STRIDE + INDEX_OFFSET +
           (metadataPart * N + slice * K_CHUNK) / 2 * sizeof(uint64_t);
}
AICORE inline uint32_t rawSlotAddress(uint32_t slot) { return UB_RAW + slot * RAW_SLOT_STRIDE; }
AICORE inline event_t rawSlotEvent(uint32_t slot) { return static_cast<event_t>(RAW_EVENT_BASE + slot); }

// Every K64 region contains one slice from each AIV. AIV0 gathers
// slices 0/2 and AIV1 gathers slices 1/3 at N128.
AICORE inline uint32_t kvSlice(uint32_t ordinal, uint32_t subblock) { return ordinal * AIV_PER_CUBE + subblock; }

AICORE inline void clearRawSlot(uint32_t slot)
{
    using Raw = Tile<TileType::Vec, uint32_t, 1, RAW_SLOT_STRIDE / 4>;
    Raw raw;
    TASSIGN(raw, rawSlotAddress(slot));
    TEXPANDS(raw, 0u);
}

AICORE inline void initVectorPipeline()
{
    if constexpr (DAV_VEC) {
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(OUTPUT_REUSE_EVENT));
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(P_NZ_EVENT));
        for (uint32_t slot = 0; slot < RAW_SLOT_NUM; ++slot) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(SINK_EVENT_BASE + slot));
            clearRawSlot(slot);
            set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(KV_NZ_EVENT_BASE + slot));
            set_flag(PIPE_V, PIPE_MTE2, rawSlotEvent(slot));
        }
        for (uint32_t slot = 0; slot < INDEX_BUFFER_NUM; ++slot) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(INDEX_EVENT_BASE + slot));
        }
    }
}

AICORE inline void drainVectorPipeline()
{
    if constexpr (DAV_VEC) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(OUTPUT_REUSE_EVENT));
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(P_NZ_EVENT));
        for (uint32_t slot = 0; slot < RAW_SLOT_NUM; ++slot) {
            wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(SINK_EVENT_BASE + slot));
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(KV_NZ_EVENT_BASE + slot));
            wait_flag(PIPE_V, PIPE_MTE2, rawSlotEvent(slot));
        }
        for (uint32_t slot = 0; slot < INDEX_BUFFER_NUM; ++slot) {
            wait_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(INDEX_EVENT_BASE + slot));
        }
    }
}

// The sink is the only row-state input from MTE2. Its slot can be
// overwritten after the preceding job reads it during normalization.
AICORE inline void loadJobSink(__gm__ float* sink, uint32_t head, uint32_t jobSlot)
{
    const auto event = static_cast<event_t>(SINK_EVENT_BASE + jobSlot);
    wait_flag(PIPE_V, PIPE_MTE2, event);
    using GlobalSink = GlobalTensor<float, Shape<1, 1, 1, 1, AIV_M>, pto::Stride<1, 1, 1, AIV_M, 1>>;
    custom::RowStateTile sinkTile;
    TASSIGN(sinkTile, UB_SINK + jobSlot * ROW_SLOT_STRIDE);
    GlobalSink source(sink + head + get_subblockid() * AIV_M);
    TLOAD(sinkTile, source);
    set_flag(PIPE_MTE2, PIPE_V, event);
    wait_flag(PIPE_MTE2, PIPE_V, event);
}

AICORE inline void initJobOutput(bool empty)
{
    // Running O shares storage with the preceding job's output store.
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(OUTPUT_REUSE_EVENT));
    // Nonempty jobs initialize running O in their first consumed PV update.
    if (empty) {
        VecPv running;
        TASSIGN(running, UB_RUNNING_O);
        TEXPANDS(running, 0.0f);
    }
}

AICORE inline void processIndices(uint32_t count, uint32_t capacity, uint32_t slot)
{
    custom::GatherMetadataTile metadata;
    TASSIGN(metadata, UB_INDEX + slot * INDEX_SLOT_STRIDE);
    custom::TGatherMetaData(metadata, count, capacity);
}

AICORE inline void prepareIndices(
    __gm__ int32_t* indices, uint32_t start, uint32_t length, uint64_t capacity, uint32_t slot)
{
    const auto event = static_cast<event_t>(INDEX_EVENT_BASE + slot);
    // Called only for a nonempty tile in the selected cache scope, hence
    // start < length and its selected indices pointer is nonnull.
    const uint32_t count = length - start < INDEX_TOKENS ? length - start : INDEX_TOKENS;
    // Softmax is the last mask reader. Acquire its credit before replacing
    // this metadata slot, including when a physical AIV starts its next job.
    wait_flag(PIPE_V, PIPE_MTE2, event);
    using IndexTile = Tile<TileType::Vec, int32_t, 1, INDEX_TOKENS, BLayout::RowMajor, 1, -1>;
    using IndexGlobal = GlobalTensor<int32_t, Shape<1, 1, 1, 1, -1>, pto::Stride<1, 1, 1, -1, 1>>;
    IndexTile indexTile(count);
    IndexGlobal source(indices + start, Shape<1, 1, 1, 1, -1>(count), pto::Stride<1, 1, 1, -1, 1>(count));
    TASSIGN(indexTile, UB_INDEX + slot * INDEX_SLOT_STRIDE);
    TLOAD(indexTile, source);
    set_flag(PIPE_MTE2, PIPE_V, event);
    wait_flag(PIPE_MTE2, PIPE_V, event);
    processIndices(count, static_cast<uint32_t>(capacity), slot);
    // This handoff is required: scalar dispatch reads VF-produced UB offsets.
    set_flag(PIPE_V, PIPE_S, event);
}

AICORE inline void gatherPreparedSlice(
    CacheTensor& cache, uint32_t rawSlot, uint32_t tile, uint32_t slice, uint32_t metadataSlot, uint32_t metadataPart,
    bool allValid)
{
    custom::RawKeyTile raw;
    custom::PairMetadataTile pairs;
    TASSIGN(raw, rawSlotAddress(rawSlot));
    TASSIGN(pairs, pairMetadataAddress(metadataSlot, metadataPart, slice));
    const auto event = rawSlotEvent(rawSlot);
    wait_flag(PIPE_V, PIPE_MTE2, event);
    if (allValid) {
        MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired, true>(raw, cache, pairs);
    } else {
        MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired>(raw, cache, pairs);
    }
    set_flag(PIPE_MTE2, PIPE_V, event);
    stampData<PIPE_MTE2, StampStage::DEQUANT>(tile, dequantStampPart(slice));
}

// The transform restores pair order and produces a padded NZ panel for L1.
template <uint32_t Ordinal>
AICORE inline void prepareKvSlice(KvPipes& kvPipes, uint32_t tile, uint32_t metadataSlot, uint32_t metadataPart)
{
    static_assert(Ordinal < KV_REGIONS);
    const uint32_t slice = kvSlice(Ordinal, get_subblockid());
    const auto rawEvent = rawSlotEvent(Ordinal);
    custom::RawKeyTile raw;
    custom::PairControlTile controls;
    VecKvNz packed;
    TASSIGN(raw, rawSlotAddress(Ordinal));
    TASSIGN(controls, pairMetadataAddress(metadataSlot, metadataPart, slice) + PAIR_ROW_BYTES);
    TASSIGN(packed, UB_KV_NZ + Ordinal * KV_NZ_BYTES);
    wait_flag(PIPE_MTE2, PIPE_V, rawEvent);
    wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(KV_NZ_EVENT_BASE + Ordinal));
    // Dequant and final GU use the same scratch at disjoint points in V order.
    custom::DequantScaleTile scales;
    TASSIGN(scales, UB_MULTIPLIERS);
    custom::TDequantKey(packed, scales, raw, controls);
    set_flag(PIPE_V, PIPE_MTE2, rawEvent);
    stampCompute<PIPE_V, StampStage::DEQUANT>(tile, dequantStampPart(slice));
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(KV_NZ_EVENT_BASE + Ordinal));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(KV_NZ_EVENT_BASE + Ordinal));
    TPUSH<ManagedKv<Ordinal>, VecKvNz, DATA_SPLIT>(kvPipes.get<Ordinal>(), packed);
    set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(KV_NZ_EVENT_BASE + Ordinal));
    stampData<PIPE_MTE3, StampStage::DEQUANT>(tile, dequantStampPart(slice));
}

AICORE inline void finishKv(KvPipes& kvPipes, uint32_t tile, uint32_t metadataSlot, uint32_t metadataPart)
{
    if constexpr (DAV_VEC) {
        prepareKvSlice<1>(kvPipes, tile, metadataSlot, metadataPart);
    }
}

AICORE inline WideValidity beginKvGather(
    KvPipes& kvPipes, CacheTensor& cache, uint32_t tile, uint32_t metadataSlot, uint32_t metadataPart)
{
    WideValidity validity{};
    if constexpr (DAV_VEC) {
        if (metadataPart == 0) {
            wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(INDEX_EVENT_BASE + metadataSlot));
        }
        validity.countBits = *reinterpret_cast<__ubuf__ uint32_t*>(
            UB_INDEX + metadataSlot * INDEX_SLOT_STRIDE + INDEX_COUNT_OFFSET + metadataPart * sizeof(float));
        const uint32_t subblock = get_subblockid();
        gatherPreparedSlice(cache, 0, tile, kvSlice(0, subblock), metadataSlot, metadataPart, validity.full());
        // Dedicated NZ storage can feed QK while MTE2 gathers the other region.
        prepareKvSlice<0>(kvPipes, tile, metadataSlot, metadataPart);
        gatherPreparedSlice(cache, 1, tile, kvSlice(1, subblock), metadataSlot, metadataPart, validity.full());
    }
    return validity;
}

// The first VF publishes row-state and the predicate before the second VF
// emits probabilities and their denominator sum. BF16 P stores go directly
// to padded NZ panels; only row summaries cross the vector-function boundary.
// P and the denominator share a held row basis. Only a threshold crossing
// changes that basis; the Cube then exports the preceding resident PV segment.
template <bool AllValid, bool FirstTile, typename ScoreTile>
AICORE inline void onlineSoftmaxRows(
    ScoreTile& score, float scale, uint32_t slot, uint32_t metadataSlot, uint32_t metadataPart, uint32_t jobSlot)
{
    custom::RowStateTile maxima;
    custom::RowStateTile anchors;
    custom::DecisionTile decision;
    custom::RowStateTile sums;
    custom::RowStateTile alphas;
    custom::IndexMaskTile mask;
    custom::SoftMaxScratchTile scratch;

    TASSIGN(maxima, UB_MAX + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(anchors, UB_ANCHOR + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(decision, UB_RESCALE + slot * RESCALE_SLOT_BYTES);
    TASSIGN(sums, UB_SUM + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(alphas, UB_ALPHA + slot * ROW_SLOT_STRIDE);
    TASSIGN(mask, indexMaskAddress(metadataSlot, metadataPart));
    TASSIGN(scratch, UB_SOFTMAX_ROWS);
    custom::TSoftMaxRow<AllValid, FirstTile>(maxima, anchors, decision, alphas, scratch, score, sums, mask, scale);
    // Publish only row summaries; probability packing keeps its own VF boundary.
    if constexpr (!FirstTile) {
        set_flag(PIPE_V, PIPE_S, static_cast<event_t>(RESCALE_LOCAL_EVENT));
    }
}

template <bool AllValid, bool FirstTile>
AICORE inline void onlineSoftmaxProbabilities(
    VecScore& score, float scale, uint32_t slot, uint32_t metadataSlot, uint32_t metadataPart, uint32_t jobSlot)
{
    VecPNz probabilities;
    custom::RowStateTile anchors;
    custom::RowStateTile sums;
    custom::RowStateTile alphas;
    custom::IndexMaskTile mask;
    custom::SoftMaxScratchTile scratch;

    TASSIGN(probabilities, UB_P_NZ);
    TASSIGN(anchors, UB_ANCHOR + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(sums, UB_SUM + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(alphas, UB_ALPHA + slot * ROW_SLOT_STRIDE);
    TASSIGN(mask, indexMaskAddress(metadataSlot, metadataPart));
    TASSIGN(scratch, UB_SOFTMAX_ROWS);
    custom::TSoftMaxProb<AllValid, FirstTile>(probabilities, sums, scratch, score, anchors, alphas, mask, scale);
}

AICORE inline void beginSoftmaxRows(
    ScorePipe& scorePipe, VecScore& score, const WideValidity& valid, float scale, uint32_t slot, uint32_t jobSlot,
    uint32_t metadataSlot, uint32_t metadataPart, bool firstTile)
{
    if constexpr (DAV_VEC) {
        TPOP<ScorePipe, VecScore, DATA_SPLIT>(scorePipe, score, 0);
        // Acquire P-NZ reuse early; the probability VF writes it after the row stage.
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(P_NZ_EVENT));
        if (firstTile) {
            if (valid.full())
                onlineSoftmaxRows<true, true>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
            else
                onlineSoftmaxRows<false, true>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
        } else {
            if (valid.full())
                onlineSoftmaxRows<true, false>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
            else
                onlineSoftmaxRows<false, false>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
        }
    }
}

// Keep the score and metadata leases until this VF has reread both inputs.
AICORE inline void finishSoftmaxProbabilities(
    ManagedP& probabilityPipe, ScorePipe& scorePipe, VecScore& score, const WideValidity& valid, float scale,
    uint32_t slot, uint32_t tile, uint32_t jobSlot, uint32_t metadataSlot, uint32_t metadataPart, bool releaseMetadata,
    bool firstTile)
{
    if constexpr (DAV_VEC) {
        if (firstTile) {
            if (valid.full())
                onlineSoftmaxProbabilities<true, true>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
            else
                onlineSoftmaxProbabilities<false, true>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
        } else {
            if (valid.full())
                onlineSoftmaxProbabilities<true, false>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
            else
                onlineSoftmaxProbabilities<false, false>(score, scale, slot, metadataSlot, metadataPart, jobSlot);
        }
        if (releaseMetadata) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(INDEX_EVENT_BASE + metadataSlot));
        }
        TFREE<ScorePipe, DATA_SPLIT>(scorePipe);
        stampCompute<PIPE_V, StampStage::SOFTMAX>(tile);
        VecPNz probabilities;
        TASSIGN(probabilities, UB_P_NZ);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(P_NZ_EVENT));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(P_NZ_EVENT));
        TPUSH<ManagedP, VecPNz, DATA_SPLIT>(probabilityPipe, probabilities);
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(P_NZ_EVENT));
        stampData<PIPE_MTE3, StampStage::SOFTMAX>(tile);
    }
}

// Each nonfirst nonempty stream tile has one publication and acknowledgement.
// Tile 0 initializes its held basis; publications start at tile 1.
// Each publication follows consumption of the preceding acknowledgement.
AICORE inline void publishRescaleDecision(uint32_t slot)
{
    if constexpr (DAV_VEC) {
        wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(RESCALE_LOCAL_EVENT));
        custom::DecisionTile decision;
        TASSIGN(decision, UB_RESCALE + slot * RESCALE_SLOT_BYTES);
        RescaleRequest request(nullptr, 0, rescaleSlotAddress(slot));
        TPUSH<RescaleRequest, custom::DecisionTile, CTRL_SPLIT>(request, decision);
    }
}

AICORE inline bool consumeRescaleDecision(uint32_t slot)
{
    if constexpr (DAV_VEC) {
        RescaleReply reply(nullptr, rescaleSlotAddress(slot) + RESCALE_SSBUF_REPLY_OFFSET, 0);
        RescaleCtrl decision;
        TPOP<RescaleReply, RescaleCtrl, CTRL_SPLIT>(reply, decision);
        return decision.data() != 0;
    }
    return false;
}

template <uint32_t Fragment>
AICORE inline void consumeOutputFragments(PvPipe& pvPipe, uint32_t slot, uint32_t tile, bool initialize)
{
    // N128 shares one alpha load across two independently published PV fragments.
    constexpr uint32_t GROUP = 2;
    static_assert(PV_FRAGMENTS % GROUP == 0);
    custom::OutputPairTile running;
    custom::RowStateTile alphas;
    TASSIGN(running, UB_RUNNING_O + Fragment * PV_N * sizeof(float));
    TASSIGN(alphas, UB_ALPHA + (slot % ALPHA_BUFFER_NUM) * ROW_SLOT_STRIDE);

    VecPvFragment first, second;
    TPOP<PvPipe, VecPvFragment, DATA_SPLIT>(pvPipe, first, 0);
    TPOP<PvPipe, VecPvFragment, DATA_SPLIT>(pvPipe, second, 0);
    custom::TGlobalUpdate<custom::GlobalUpdateMode::STEADY>(running, first, second, alphas, initialize);
    TFREE<PvPipe, DATA_SPLIT>(pvPipe);
    TFREE<PvPipe, DATA_SPLIT>(pvPipe);
    stampCompute<PIPE_V, StampStage::GU>(tile, Fragment);
    if constexpr (Fragment + GROUP < PV_FRAGMENTS) {
        consumeOutputFragments<Fragment + GROUP>(pvPipe, slot, tile, initialize);
    }
}

AICORE inline void consumeOutput(PvPipe& pvPipe, uint32_t slot, uint32_t tile, bool& hasRunningO)
{
    if constexpr (DAV_VEC) {
        consumeOutputFragments<0>(pvPipe, slot, tile, !hasRunningO);
        hasRunningO = true;
    }
}

// Only the final update consumes these summaries. PIPE_V order protects the
// shared scratch until all fragments have read their row multipliers.
AICORE inline void prepareOutputNormalization(uint32_t jobSlot, bool hasSink)
{
    custom::RowStateTile anchor;
    custom::RowStateTile sum;
    custom::RowStateTile sink;
    custom::RowStateTile lse;
    custom::RowStateTile multipliers;

    TASSIGN(anchor, UB_ANCHOR + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(sum, UB_SUM + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(sink, UB_SINK + jobSlot * ROW_SLOT_STRIDE);
    TASSIGN(lse, UB_LSE);
    TASSIGN(multipliers, UB_MULTIPLIERS);
    custom::TOutputNormalize(lse, multipliers, anchor, sum, sink, hasSink);
}

template <typename PartialTile>
AICORE inline void updateFinalOutput(PartialTile& partial, uint32_t fragment, bool initialize)
{
    custom::OutputFragmentTile running;
    custom::PackedOutputFragmentTile output;
    custom::RowStateTile multipliers;

    TASSIGN(running, UB_RUNNING_O + fragment * PV_N * sizeof(float));
    TASSIGN(output, UB_RUNNING_O + fragment * PV_N * sizeof(bfloat16_t));
    TASSIGN(multipliers, UB_MULTIPLIERS);
    custom::TGlobalUpdate<custom::GlobalUpdateMode::FINAL>(output, running, partial, multipliers, initialize);
}

template <uint32_t Fragment>
AICORE inline void storeOutputFragment(__gm__ bfloat16_t* output, uint64_t row, uint64_t job)
{
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(OUTPUT_READY_EVENT_BASE + Fragment));
    using OutputTile = custom::PackedOutputFragmentTile;
    using OutputGlobal = GlobalTensor<bfloat16_t, Shape<1, 1, 1, AIV_M, PV_N>, pto::Stride<1, 1, 1, D, 1>>;
    OutputTile packed;
    OutputGlobal destination(output + (row + get_subblockid() * AIV_M) * D + Fragment * PV_N);
    TASSIGN(packed, UB_RUNNING_O + Fragment * PV_N * sizeof(bfloat16_t));
    TSTORE(destination, packed);
    stampData<PIPE_MTE3, StampStage::OUTPUT>(job, Fragment);
}

template <uint32_t Fragment>
AICORE inline void consumeFinalOutputFragments(
    PvPipe& pvPipe, __gm__ bfloat16_t* output, uint64_t row, uint32_t tile, uint64_t job, bool initialize)
{
    VecPvFragment partial;
    TPOP<PvPipe, VecPvFragment, DATA_SPLIT>(pvPipe, partial, 0);
    updateFinalOutput(partial, Fragment, initialize);
    TFREE<PvPipe, DATA_SPLIT>(pvPipe);
    stampCompute<PIPE_V, StampStage::GU>(tile, Fragment);
    // Queue the store immediately after the cast so it can overlap the remaining GUs.
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(OUTPUT_READY_EVENT_BASE + Fragment));
    storeOutputFragment<Fragment>(output, row, job);
    if constexpr (Fragment + 1 < PV_FRAGMENTS) {
        consumeFinalOutputFragments<Fragment + 1>(pvPipe, output, row, tile, job, initialize);
    }
}

AICORE inline void consumeFinalOutput(
    PvPipe& pvPipe, __gm__ bfloat16_t* output, uint64_t row, uint32_t tile, uint64_t job, uint32_t jobSlot,
    bool hasRunningO, bool hasSink)
{
    if constexpr (DAV_VEC) {
        prepareOutputNormalization(jobSlot, hasSink);
        consumeFinalOutputFragments<0>(pvPipe, output, row, tile, job, !hasRunningO);
    }
}

// initJobOutput already cleared O. Empty jobs bypass the normalization VF.
AICORE inline void finishEmptyOutput()
{
    custom::RowStateTile lse;
    TASSIGN(lse, UB_LSE);
    TEXPANDS(lse, __builtin_inff());
}

// With no sink the initial slot credit stays pending until the final drain.
// Otherwise a singleton successor can reuse the slot before LSE reaches GM.
AICORE inline void finishJobRows(uint64_t job, uint32_t jobSlot, bool hasSink)
{
    if constexpr (DAV_VEC) {
        stampCompute<PIPE_V, StampStage::OUTPUT>(job);
        if (hasSink) {
            set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(SINK_EVENT_BASE + jobSlot));
        }
    }
}

AICORE inline void storeEmptyOutput(__gm__ bfloat16_t* output, uint64_t row, uint64_t job)
{
    // Empty jobs need a separate handoff for zero O and LSE.
    localFence<PIPE_V, PIPE_MTE3>();
    using OutputTile = Tile<TileType::Vec, bfloat16_t, AIV_M, 2 * D, BLayout::RowMajor, AIV_M, D>;
    using OutputGlobal = GlobalTensor<bfloat16_t, Shape<1, 1, 1, AIV_M, D>, pto::Stride<1, 1, 1, D, 1>>;
    OutputTile packed;
    OutputGlobal destination(output + (row + get_subblockid() * AIV_M) * D);
    TASSIGN(packed, UB_RUNNING_O);
    TSTORE(destination, packed);
    stampData<PIPE_MTE3, StampStage::OUTPUT>(job, PV_FRAGMENTS - 1);
}

// The last fragment or the empty-job fence orders LSE before its store.
// Only then can the next job reuse the output buffer.
AICORE inline void storeJobLse(__gm__ float* lse, uint64_t row, uint64_t job)
{
    if constexpr (DAV_VEC) {
        // Each AIV writes 32 contiguous heads in [batch, query, head] order.
        using Stats = GlobalTensor<float, Shape<1, 1, 1, 1, AIV_M>, pto::Stride<1, 1, 1, AIV_M, 1>>;
        custom::RowStateTile packed;
        TASSIGN(packed, UB_LSE);
        Stats destination(lse + row + get_subblockid() * AIV_M);
        TSTORE(destination, packed);
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(OUTPUT_REUSE_EVENT));
        stampData<PIPE_MTE3, StampStage::OUTPUT>(job, PV_FRAGMENTS);
    }
}

} // namespace flash_mla_bf16
#endif // FLASH_MLA_BF16_AIV_H_
