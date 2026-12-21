/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#include "kernel_operator.h"
#include "common/contract.hpp"
#include "c_api/vector_datamove/vector_datamove.h"
#include <pto/pto-inst.hpp>
#include "epilogue_vf.hpp"
#include "common/urma_session.hpp"

#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
constexpr uint32_t kEP = kRanks, kE = LOCAL_EXPERTS, kCores = kAivs, kTopK = TOP_K;
constexpr uint32_t kMetaRing = 2U, kTokenRing = 3U, kStageRing = 3U;
constexpr uint32_t kUbRecv = 0U;           // 8 int32 counts
constexpr uint32_t kUbExpertPfx = 512U;    // 32 int64 expert prefixes
constexpr uint32_t kUbHits = 1024U;        // [srcRank 8][expert 32] local core
constexpr uint32_t kUbTotals = 2048U;      // 64-core accumulated H[rank][expert]
constexpr uint32_t kUbPrior = 3072U;       // earlier-core H[rank][expert]
constexpr uint32_t kUbRankOffsets = 4096U; // 9 int32 source-rank expanded offsets
constexpr uint32_t kUbRowStart = 4608U;    // 32 int64 expert/core output begins
constexpr uint32_t kUbCursor = 5120U;      // 32 int32 local per-expert cursors
constexpr uint32_t kUbTopk = 6144U;        // 128 * 8 * int32
constexpr uint32_t kUbHitList = 10240U;    // 6 * (int64 recvRow, int64 topk)
constexpr uint32_t kUbWaitStatus = 12288U; // 64 * 32 bytes
constexpr uint32_t kUbWaitSum = 14336U;    // first 32B sum
constexpr uint32_t kRingBegin = 16384U;
static_assert(kUbWaitSum + 32U <= kRingBegin);
inline __aicore__ uint32_t Align32(uint32_t x) { return (x + 31U) & ~31U; }
inline __aicore__ uint32_t Align512u(uint32_t x) { return (x + 511U) & ~511U; }
inline __aicore__ uint32_t SplitStart(uint32_t n, uint32_t core)
{
    const uint32_t q = n / kCores, r = n % kCores;
    return q * core + (core < r ? core : r);
}
inline __aicore__ uint32_t SplitCount(uint32_t n, uint32_t core) { return n / kCores + (core < n % kCores ? 1U : 0U); }
inline __aicore__ uint32_t Min(uint32_t x, uint32_t y) { return x < y ? x : y; }
inline __aicore__ __ubuf__ uint8_t* UbPtr(uint32_t x)
{
    return reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uint64_t>(x));
}
inline __aicore__ __gm__ uint8_t* GmPtr(uint64_t x) { return reinterpret_cast<__gm__ uint8_t*>(x); }
inline __aicore__ void Load(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    pto::pto_copy_gm_to_ubuf_align_v2(dst, src, 0U, 1U, bytes, 0U, 0U, false, 0U, bytes, bytes);
}
inline __aicore__ void Store(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    pto::pto_copy_ubuf_to_gm_align_v2(dst, src, 0U, 1U, bytes, 0U, bytes, bytes);
}
struct RingPlan {
    uint32_t tile = 0U, metaPitch = 0U, metaRingBytes = 0U;
    uint32_t planEnds = 0U, planPitch = 0U, planRingBytes = 0U;
    uint32_t tokenPitch = 0U, stagePitch = 0U;
    uint32_t meta = 0U, plan = 0U, token = 0U, stageMeta = 0U, stageWeight = 0U, stageIndex = 0U, end = 0U;
};
inline __aicore__ RingPlan MakePlan(uint32_t ubBytes, uint32_t hidden, uint32_t scalesBytes, uint32_t topk)
{
    RingPlan p{};
    const uint32_t kAlign = Align32(topk * 4U) / 4U;
    p.metaPitch = Align32((2U * kAlign + 2U) * 4U);
    p.tokenPitch = Align32(hidden) + Align32(scalesBytes);
    p.stagePitch = topk * 32U;
    uint32_t tile = 128U;
    while (tile >= 1U) {
        p.tile = tile;
        p.planEnds = Align32((tile + 1U) * 4U);
        p.planPitch = p.planEnds + Align32(tile * topk * 4U);
        p.metaRingBytes = 2U * tile * p.metaPitch;
        p.planRingBytes = 2U * p.planPitch;
        p.meta = kRingBegin;
        p.plan = Align512u(p.meta + p.metaRingBytes);
        p.token = Align512u(p.plan + p.planRingBytes);
        p.stageMeta = Align512u(p.token + kTokenRing * p.tokenPitch);
        p.stageWeight = Align512u(p.stageMeta + kStageRing * p.stagePitch);
        p.stageIndex = Align512u(p.stageWeight + kStageRing * p.stagePitch);
        p.end = Align512u(p.stageIndex + kStageRing * p.stagePitch);
        // Reserve 4 KiB for control data above the rings.
        if (p.end + 4096U <= ubBytes)
            return p;
        tile /= 2U;
    }
    p.tile = 0U;
    return p;
}
__simd_vf__ __aicore__ inline void Zero32(__ubuf__ int32_t* p, uint32_t n)
{
    vector_s32 z;
    vbr(z, 0);
    for (uint32_t i = 0; i < n; i += 64U) {
        uint32_t valid = (n - i < 64U) ? (n - i) : 64U;
        vector_bool mask = plt_b32(valid, POST_UPDATE);
        vsts(z, p, i, NORM_B32, mask);
    }
    mem_bar(VST_VLD);
}
__simd_vf__ __aicore__ inline void NegOne32(__ubuf__ int32_t* p, uint32_t n)
{
    vector_s32 z;
    vbr(z, -1);
    for (uint32_t i = 0; i < n; i += 64U) {
        uint32_t valid = (n - i < 64U) ? (n - i) : 64U;
        vector_bool mask = plt_b32(valid, POST_UPDATE);
        vsts(z, p, i, NORM_B32, mask);
    }
    mem_bar(VST_VLD);
}

// Epilogue: InitLocalRecvIndex, ComputePrefixSums, WaitDispatch.
// Use a scalar prefix sum across 32 experts.
__simd_vf__ __aicore__ inline void SumNotifyVF(__ubuf__ int32_t* states, __ubuf__ int32_t* output)
{
    vector_s32 idx, values, total;
    vector_bool all = pset_b32(PAT_ALL);
    vci(idx, 0, INC_ORDER);
    vmuls(idx, idx, 8, all, MODE_ZEROING);
    vgather2(values, states, (vector_u32&)idx, all);
    vcadd(total, values, all, MODE_ZEROING);
    vector_bool first = pset_b32(PAT_VL1);
    vsts(total, output, 0, NORM_B32, first);
    mem_bar(VST_VLD);
}
// Wait on 64 per-source/per-channel 512B flag rows. For
// EP8 Auto: each of the 64 slots is signalled with value 1.
inline __aicore__ bool WaitDispatch(const DispatchEpilogueArgs& a, const __gm__ DispatchEpilogueInfo& info)
{
    if (AivIndex() != kCores - 1U)
        return true;
    constexpr uint32_t expected = kEP * AUTO_CHANNELS_PER_PEER;
    static_assert(expected == 64U);
    auto* states = GmPtr(a.window + info.slotWinStateOffset);
    auto* ub = UbPtr(kUbWaitStatus);
    const uint64_t start = get_sys_cnt();
    uint32_t observed = 0;
    while (observed != expected) {
        pto::pto_copy_gm_to_ubuf_align_v2(ub, states, 0U, expected, 32U, 0U, 0U, false, 0U, DISPATCH_ROW_BYTES, 32U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_vf_call<SumNotifyVF>(
            reinterpret_cast<__ubuf__ int32_t*>(ub), reinterpret_cast<__ubuf__ int32_t*>(kUbWaitSum));
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        observed = *reinterpret_cast<__ubuf__ int32_t*>(kUbWaitSum);
        if (get_sys_cnt() - start > 20000000000ULL)
            return false;
    }
    asc_vf_call<Zero32>(reinterpret_cast<__ubuf__ int32_t*>(ub), expected * 8U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    pto::pto_copy_ubuf_to_gm_align_v2(states, ub, 0U, expected, 32U, 0U, DISPATCH_ROW_BYTES, 32U);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}
inline __aicore__ void InitLocalRecvIndex(const DispatchEpilogueArgs& a, const __gm__ DispatchEpilogueInfo& info)
{
    const uint32_t core = AivIndex();
    const uint32_t elements = info.cfg.numTokens * info.cfg.topK;
    const uint32_t blocks = (elements + 7U) / 8U; // Eight INT32 values per block
    const uint32_t startBlock = SplitStart(blocks, core);
    const uint32_t count = SplitCount(blocks, core);
    if (!count)
        return;
    auto* dst = GmPtr(a.recvMetadata + info.localRecvIndexOffset + static_cast<uint64_t>(startBlock) * 32U);
    auto* ub = UbPtr(kUbTopk);
    asc_vf_call<NegOne32>(reinterpret_cast<__ubuf__ int32_t*>(ub), 128U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint32_t done = 0; done < count; done += 16U) {
        uint32_t n = Min(16U, count - done);
        Store(dst + done * 32U, ub, n * 32U);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
}
inline __aicore__ void ComputePrefixSums(const DispatchEpilogueArgs& a)
{
    auto* ub = UbPtr(kUbExpertPfx);
    Load(ub, GmPtr(a.recvPerExpert), kE * sizeof(uint64_t));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    auto* prefix = reinterpret_cast<__ubuf__ int64_t*>(ub);
    uint64_t running = 0U;
    for (uint32_t e = 0; e < kE; ++e) {
        const uint64_t count = static_cast<uint64_t>(prefix[e]);
        prefix[e] = static_cast<int64_t>(running);
        running += count;
    }
}

// EP8 Direct layout: H[core][srcRank][localExpert] = [64][8][32] int32.
// CCE vector Histogram and 64-core vector reductions; no per-expert
// scalar rescans. The temporary full-H load reuses meta-ring UB capacity
// BEFORE CopySlots creates its 2/3/3 rings.

__aicore__ inline bool CountHits(
    const DispatchEpilogueArgs& a, const __gm__ DispatchEpilogueInfo& info, const RingPlan& plan)
{
    const uint32_t aiv = AivIndex();
    const uint32_t h = info.cfg.hidden;
    const uint32_t k = info.cfg.topK;
    const uint32_t slotBytes = info.cfg.perSlotBytes;
    const uint32_t scaleBytes = info.cfg.scalesBytes;
    const uint32_t topkOffset = h + Align32(scaleBytes);
    const uint32_t topkStride = Align32(k * 4U);
    const uint32_t maxM = info.cfg.numMaxTokensPerRank;
    const uint32_t self = info.cfg.epRankId;
    auto* countUb = UbPtr(kUbRecv);
    Load(countUb, GmPtr(a.recvPerRank), kEP * sizeof(int32_t));
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_vf_call<Zero32>(reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbHits)), kEP * kE);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    auto* rankSlots = reinterpret_cast<__ubuf__ int32_t*>(countUb);
    const uint64_t winBase = a.window + info.winDataOffset;
    bool valid = true;
    // Padded TopK entries use -1 so they cannot contribute to the histogram.
    asc_set_copy_pad_val(static_cast<int32_t>(-1));
    for (uint32_t rank = 0U; rank < kEP; ++rank) {
        const int32_t raw = rankSlots[rank];
        if (raw < 0 || static_cast<uint32_t>(raw) > maxM) {
            valid = false;
            continue;
        }
        const uint32_t slots = static_cast<uint32_t>(raw);
        const uint32_t begin = SplitStart(slots, aiv);
        const uint32_t count = SplitCount(slots, aiv);
        if (!count)
            continue;
        for (uint32_t offset = 0U; offset < count; offset += plan.tile) {
            const uint32_t n = Min(plan.tile, count - offset);
            auto* gm =
                GmPtr(winBase + uint64_t(rank) * maxM * slotBytes + uint64_t(begin + offset) * slotBytes + topkOffset);
            // One strided MTE2 request per tile; each TopK6 row is padded
            // to TopK8, with -1 so histogram must not count padding.
            pto::pto_copy_gm_to_ubuf_align_v2(
                reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbTopk)), reinterpret_cast<__gm__ int32_t*>(gm), 0U, n,
                k * sizeof(int32_t), 0U, (topkStride - k * sizeof(int32_t)) / sizeof(int32_t), true, 0U, slotBytes,
                topkStride);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_vf_call<CountTopkHitsVF>(
                reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbTopk)),
                reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbHits + rank * kE * sizeof(int32_t))),
                n * (topkStride / sizeof(int32_t)), self * kE);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        }
    }
    // Publish one complete [rank][expert] joint row per core.
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Store(GmPtr(a.workspace + uint64_t(aiv) * kEP * kE * sizeof(int32_t)), UbPtr(kUbHits), kEP * kE * sizeof(int32_t));
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return valid;
}

// Build rank row starts: total H across all 64 cores and sum from cores
// preceding this AIV, retaining the full 64-lane SIMD accumulation.
__simd_vf__ __aicore__ inline void SumJointVF(
    __ubuf__ int32_t* joint, __ubuf__ int32_t* totals, __ubuf__ int32_t* preceding, uint32_t currentCore)
{
    vector_bool all = pset_b32(PAT_ALL);
    for (uint32_t laneBlock = 0; laneBlock < 4U; ++laneBlock) {
        vector_s32 sum, prior, row;
        vbr(sum, 0);
        vbr(prior, 0);
        for (uint32_t c = 0U; c < kCores; ++c) {
            vlds(row, joint, c * kEP * kE + laneBlock * 64U, NORM);
            vadd(sum, sum, row, all, MODE_ZEROING);
            if (c < currentCore)
                vadd(prior, prior, row, all, MODE_ZEROING);
        }
        vsts(sum, totals, laneBlock * 64U, NORM_B32, all);
        vsts(prior, preceding, laneBlock * 64U, NORM_B32, all);
    }
    mem_bar(VST_VLD);
}

__aicore__ inline bool BuildRankRowStarts(const DispatchEpilogueArgs& a, const __gm__ DispatchEpilogueInfo& info)
{
    const uint32_t core = AivIndex();
    // 64 KiB H matrix in UB; two aligned 32 KiB bursts avoid 65535-byte
    // single DMA length limit and alias nothing in the persistent 0..16KiB.
    pto::pto_copy_gm_to_ubuf_align_v2(
        UbPtr(kRingBegin), GmPtr(a.workspace), 0U, 2U, 32768U, 0U, 0U, false, 0U, 32768U, 32768U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<SumJointVF>(
        reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kRingBegin)), reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbTotals)),
        reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbPrior)), core);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    // VF in-place: [rank][expert] row starts, plus expanded rank offsets.
    asc_vf_call<BuildMetadataStartsVF>(
        reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbTotals)), reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbPrior)),
        reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbRankOffsets)), kEP, kE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const int32_t rows = reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbRankOffsets))[kEP];
    if (static_cast<uint64_t>(rows) > info.outputCapacity)
        return false;
    if (core == 0U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        Store(
            GmPtr(a.recvMetadata + info.metadataRankOffsetsOffset), UbPtr(kUbRankOffsets),
            (kEP + 1U) * sizeof(int32_t));
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    return true;
}

// Two metadata banks, three token/scales MTE banks, three stage MTE3 banks,
// Two CSR plan banks. BuildSlotHits handles up to six per-token experts;
// bulk CountHits and prefix calculation use vector functions.

constexpr uint32_t kTileNone = 0xffffffffU;

struct TileRequest {
    uint32_t rank = 0U, start = 0U, count = 0U, slotStart = 0U;
    bool valid = false;
};

__aicore__ inline TileRequest NextTile(
    const RingPlan& plan, __ubuf__ int32_t* slots, uint32_t currentRank, uint32_t previousTile)
{
    const uint32_t core = AivIndex();
    TileRequest t{};
    for (uint32_t rank = currentRank; rank < kEP; ++rank) {
        const uint32_t n = static_cast<uint32_t>(slots[rank]);
        const uint32_t local = SplitCount(n, core);
        const uint32_t start = (rank == currentRank && previousTile != kTileNone) ? previousTile + plan.tile : 0U;
        if (start >= local)
            continue;
        t.rank = rank;
        t.start = start;
        t.count = Min(plan.tile, local - start);
        t.slotStart = SplitStart(n, core);
        t.valid = true;
        return t;
    }
    return t;
}
__aicore__ inline uint32_t GlobalSlot(__ubuf__ int32_t* recvCount, uint32_t rank, uint32_t slot)
{
    uint32_t prefix = slot;
    for (uint32_t r = 0; r < rank; ++r)
        prefix += recvCount[r];
    return prefix;
}
__aicore__ inline void IssueMeta(
    const DispatchEpilogueArgs& a, const __gm__ DispatchEpilogueInfo& info, const RingPlan& plan, TileRequest t,
    uint32_t bank)
{
    const uint32_t kAlign = Align32(info.cfg.topK * 4U);
    const uint32_t scalesAligned = Align32(info.cfg.scalesBytes);
    const uint32_t metaBytes = kAlign * 2U + 32U;
    const uint32_t metaOff = info.cfg.hidden + scalesAligned;
    const uint64_t src = a.window + info.winDataOffset +
                         uint64_t(t.rank) * info.cfg.numMaxTokensPerRank * info.cfg.perSlotBytes +
                         uint64_t(t.slotStart + t.start) * info.cfg.perSlotBytes + metaOff;
    const uint32_t dst = plan.meta + bank * plan.tile * plan.metaPitch;
    pto::pto_copy_gm_to_ubuf_align_v2(
        UbPtr(dst), GmPtr(src), 0U, t.count, metaBytes, 0U, 0U, false, 0U, info.cfg.perSlotBytes, plan.metaPitch);
    set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(EVENT_ID0 + bank));
}

// Reduce the per-rank earlier-core counts along the expert
// dimension, widen to 64-bit, add the expert prefix, and zero cursors.
// All row counts are bounded by EP8 * MAX_M * TOP_K < 2^32.
__simd_vf__ __aicore__ inline void BuildExpertRowBasesVF(
    __ubuf__ int32_t* preceding, __ubuf__ int64_t* expertPrefix, __ubuf__ int64_t* out, __ubuf__ int32_t* cursor)
{
    vector_s32 sum, row, zero, prefix, wide, unused;
    vector_bool all = pset_b32(PAT_ALL);
    uint32_t lanes = kE;
    vector_bool valid = plt_b32(lanes, POST_UPDATE);
    vbr(sum, 0);
    vbr(zero, 0);
    for (uint32_t rank = 0; rank < kEP; ++rank) {
        vlds(row, preceding, rank * kE, NORM);
        vadd(sum, sum, row, valid, MODE_ZEROING);
    }
    // Pack the 32 nonnegative int32 counts into 32 int64 elements, with
    // zero upper words. No carry is possible for this bounded EP8 layout.
    vintlv(wide, unused, sum, zero);
    vlds(prefix, reinterpret_cast<__ubuf__ int32_t*>(expertPrefix), 0, NORM);
    vadd(wide, prefix, wide, all, MODE_ZEROING);
    vsts(wide, reinterpret_cast<__ubuf__ int32_t*>(out), 0, NORM_B32, all);
    vsts(zero, cursor, 0, NORM_B32, valid);
    mem_bar(VST_VLD);
}

// Once RowBases has consumed the matrix, replace each rank's first
// entry with its earlier-core hit total. CopySlots needs only that value.
__simd_vf__ __aicore__ inline void ReduceRankCorePrefixesVF(__ubuf__ int32_t* preceding)
{
    uint32_t lanes = kE;
    vector_bool valid = plt_b32(lanes, POST_UPDATE);
    vector_bool first = pset_b32(PAT_VL1);
    vector_s32 row, total;
    for (uint32_t rank = 0; rank < kEP; ++rank) {
        vlds(row, preceding, rank * kE, NORM);
        vcadd(total, row, valid, MODE_ZEROING);
        vsts(total, preceding, rank * kE, NORM_B32, first);
    }
    mem_bar(VST_VLD);
}

// Compact UB hit list: [expanded output row, original TopK index].
// Metadata row allocation belongs to output loop B, not this scan.
__aicore__ inline uint32_t BuildSlotHits(
    __ubuf__ int32_t* metadata, __ubuf__ int64_t* rowBases, __ubuf__ int32_t* cursor, __ubuf__ int64_t* hitList,
    uint32_t self)
{
    const int32_t expertBegin = static_cast<int32_t>(self * kE);
    const int32_t expertEnd = expertBegin + kE;
    uint32_t hits = 0U;
    for (uint32_t k = 0; k < kTopK; ++k) {
        const int32_t expert = metadata[k];
        if (expert < expertBegin || expert >= expertEnd)
            continue;
        const uint32_t e = static_cast<uint32_t>(expert - expertBegin);
        const int64_t row = rowBases[e] + cursor[e];
        ++cursor[e];
        hitList[2U * hits] = row;
        hitList[2U * hits + 1U] = k;
        ++hits;
    }
    return hits;
}

__aicore__ inline bool CopySlots(
    const DispatchEpilogueArgs& a, const __gm__ DispatchEpilogueInfo& info, const RingPlan& plan)
{
    const uint64_t outputCapacity = info.outputCapacity;
    const uint32_t localTokens = info.cfg.numTokens, maxTokens = info.cfg.numMaxTokensPerRank;
    const uint32_t self = info.cfg.epRankId;
    const uint32_t K = info.cfg.topK, H = info.cfg.hidden;
    const uint32_t sc = info.cfg.scalesBytes;
    const uint32_t perSlot = info.cfg.perSlotBytes;
    const uint32_t axisKAlign = Align32(K * 4U) / 4U;
    const uint64_t remoteBase = a.window + info.winDataOffset;
    auto* count = reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbRecv));
    auto* preceding = reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbPrior));
    auto* starts = reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbTotals));
    auto* offsets = reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbRankOffsets));
    auto* rowBases = reinterpret_cast<__ubuf__ int64_t*>(UbPtr(kUbRowStart));
    auto* cursor = reinterpret_cast<__ubuf__ int32_t*>(UbPtr(kUbCursor));
    auto* expertPrefix = reinterpret_cast<__ubuf__ int64_t*>(UbPtr(kUbExpertPfx));
    auto* hitList = reinterpret_cast<__ubuf__ int64_t*>(UbPtr(kUbHitList));
    asc_vf_call<BuildExpertRowBasesVF>(preceding, expertPrefix, rowBases, cursor);
    asc_vf_call<ReduceRankCorePrefixesVF>(preceding);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    uint32_t metaSeq = 0, tokenSeq = 0, stageSeq = 0;
    uint32_t activeRank = kEP, planRowCursor = 0;
    TileRequest tile = NextTile(plan, count, 0U, kTileNone);
    if (tile.valid)
        IssueMeta(a, info, plan, tile, 0U);

    while (tile.valid) {
        const uint32_t bank = metaSeq % kMetaRing;
        const uint32_t metaEvent = EVENT_ID0 + bank;
        // One-tile metadata lookahead, including a source-rank change.
        const TileRequest next = NextTile(plan, count, tile.rank, tile.start);
        if (next.valid) {
            const uint32_t nextBank = (metaSeq + 1U) % kMetaRing;
            if (metaSeq + 1U >= kMetaRing)
                wait_flag(PIPE_S, PIPE_MTE2, static_cast<event_t>(EVENT_ID0 + nextBank));
            IssueMeta(a, info, plan, next, nextBank);
        }
        wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(metaEvent));
        if (metaSeq >= kMetaRing)
            wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(metaEvent));
        auto* meta = UbPtr(plan.meta + bank * plan.tile * plan.metaPitch);
        auto* planUb = UbPtr(plan.plan + bank * plan.planPitch);
        auto* planEnds = reinterpret_cast<__ubuf__ int32_t*>(planUb);
        auto* planRows = reinterpret_cast<__ubuf__ int32_t*>(planUb + plan.planEnds);
        const uint32_t globalSlot = GlobalSlot(count, tile.rank, tile.slotStart + tile.start);
        if (uint64_t(globalSlot) + tile.count > outputCapacity)
            return false;
        const bool directSelf = tile.rank == self;
        const uint64_t rankBase = remoteBase + uint64_t(tile.rank) * maxTokens * perSlot;
        const uint32_t rankExpertBase = tile.rank * kE;
        // Reset once per source rank, using the pre-reduced rank prefix.
        if (tile.rank != activeRank) {
            activeRank = tile.rank;
            planRowCursor = offsets[tile.rank] + preceding[rankExpertBase];
        }
        uint32_t localRows = 0;

        for (uint32_t slotIdx = 0U; slotIdx < tile.count; ++slotIdx) {
            const uint32_t sourceSlot = tile.slotStart + tile.start + slotIdx;
            auto* metadata = reinterpret_cast<__ubuf__ int32_t*>(meta + uint64_t(slotIdx) * plan.metaPitch);
            const int32_t srcRank = metadata[2U * axisKAlign];
            const int32_t srcToken = metadata[2U * axisKAlign + 1U];
            if (directSelf && static_cast<uint32_t>(srcToken) >= localTokens)
                return false;
            const uint64_t gmSlot = rankBase + uint64_t(sourceSlot) * perSlot;

            // Prefetch hidden/scales while Scalar builds the hit list.
            const uint32_t tokenBank = tokenSeq % kTokenRing;
            const event_t tev = static_cast<event_t>(EVENT_ID2 + tokenBank);
            if (tokenSeq >= kTokenRing)
                wait_flag(PIPE_MTE3, PIPE_MTE2, tev);
            ++tokenSeq;
            auto* tokenUb = UbPtr(plan.token + tokenBank * plan.tokenPitch);
            const uint64_t xInput = directSelf ? a.x + uint64_t(srcToken) * H : gmSlot;
            // Hidden data bypasses L2 allocation; scales retain the default policy.
            pto::pto_copy_gm_to_ubuf_align_v2(
                tokenUb, GmPtr(xInput), 0U, 1U, H, 0U, 0U, false, static_cast<uint8_t>(pto::TLoadL2Hint::NotAllocKeep),
                H, H);
            Load(tokenUb + Align32(H), GmPtr(gmSlot + H), sc);
            set_flag(PIPE_MTE2, PIPE_MTE3, tev);

            const uint32_t hitCount = BuildSlotHits(metadata, rowBases, cursor, hitList, self);
            wait_flag(PIPE_MTE2, PIPE_MTE3, tev);
            if (!hitCount) {
                set_flag(PIPE_MTE3, PIPE_MTE2, tev);
                planEnds[slotIdx] = planRowCursor + localRows;
                continue;
            }
            const uint32_t stageBuffer = stageSeq % kStageRing;
            const event_t sev = static_cast<event_t>(EVENT_ID5 + stageBuffer);
            if (stageSeq >= kStageRing)
                wait_flag(PIPE_MTE3, PIPE_S, sev);
            ++stageSeq;
            auto* stageMeta =
                reinterpret_cast<__ubuf__ int32_t*>(UbPtr(plan.stageMeta + stageBuffer * plan.stagePitch));
            auto* stageWeight =
                reinterpret_cast<__ubuf__ uint8_t*>(UbPtr(plan.stageWeight + stageBuffer * plan.stagePitch));
            auto* stageIndex =
                reinterpret_cast<__ubuf__ int32_t*>(UbPtr(plan.stageIndex + stageBuffer * plan.stagePitch));

            // Loop A: enqueue payload and prepare scalar metadata simultaneously.
            for (uint32_t i = 0U; i < hitCount; ++i) {
                const int64_t row = hitList[2U * i];
                const uint32_t k = static_cast<uint32_t>(hitList[2U * i + 1U]);
                // Expert prefixes come from the count exchange, independently of the metadata scan.
                if (static_cast<uint64_t>(row) >= outputCapacity)
                    return false;
                Store(GmPtr(a.recvX + uint64_t(row) * H), tokenUb, H);
                Store(GmPtr(a.recvScales + uint64_t(row) * sc), tokenUb + Align32(H), sc);
                auto* entry = stageMeta + i * 8U;
                entry[0] = srcRank;
                entry[1] = static_cast<uint32_t>(srcToken);
                entry[2] = k;
                entry[3] = sourceSlot;
                entry[4] = row;
                *reinterpret_cast<__ubuf__ float*>(stageWeight + i * 32U) =
                    reinterpret_cast<__ubuf__ float*>(metadata)[axisKAlign + k];
                if (directSelf)
                    stageIndex[i * 8U] = static_cast<int32_t>(row);
            }
            // Token bank is independent of the stage metadata ring.
            set_flag(PIPE_MTE3, PIPE_MTE2, tev);
            set_flag(PIPE_S, PIPE_MTE3, sev);
            wait_flag(PIPE_S, PIPE_MTE3, sev);
            // Loop B: store metadata, weights, reverse indices and compact CSR.
            for (uint32_t i = 0U; i < hitCount; ++i) {
                const int64_t row = hitList[2U * i];
                const uint32_t k = static_cast<uint32_t>(hitList[2U * i + 1U]);
                Store(GmPtr(a.recvWeights + uint64_t(row) * sizeof(float)), stageWeight + i * 32U, sizeof(float));
                const uint32_t localExpert = static_cast<uint32_t>(metadata[k]) - self * kE;
                const uint32_t rankExpertIndex = rankExpertBase + localExpert;
                const int32_t mrow = starts[rankExpertIndex];
                Store(
                    GmPtr(a.recvMetadata + uint64_t(mrow) * META_FIELDS * sizeof(int32_t)),
                    reinterpret_cast<__ubuf__ uint8_t*>(stageMeta + i * 8U), META_FIELDS * sizeof(int32_t));
                if (directSelf)
                    Store(
                        GmPtr(
                            a.recvMetadata + info.localRecvIndexOffset +
                            (uint64_t(srcToken) * K + k) * sizeof(int32_t)),
                        reinterpret_cast<__ubuf__ uint8_t*>(stageIndex + i * 8U), sizeof(int32_t));
                starts[rankExpertIndex] = mrow + 1;
                planRows[localRows++] = mrow;
            }
            set_flag(PIPE_MTE3, PIPE_S, sev);
            planEnds[slotIdx] = planRowCursor + localRows;
        }
        // Store the slot ends and row IDs in bulk for this tile.
        const event_t pev = static_cast<event_t>(metaEvent);
        set_flag(PIPE_S, PIPE_MTE3, pev);
        wait_flag(PIPE_S, PIPE_MTE3, pev);
        Store(
            GmPtr(a.recvMetadata + info.slotEndsOffset + uint64_t(globalSlot) * 4U), planUb,
            tile.count * sizeof(int32_t));
        if (localRows)
            Store(
                GmPtr(a.recvMetadata + info.slotRowIdsOffset + uint64_t(planRowCursor) * 4U),
                reinterpret_cast<__ubuf__ uint8_t*>(planRows), localRows * sizeof(int32_t));
        set_flag(PIPE_MTE3, PIPE_S, pev);
        planRowCursor += localRows;

        // Release current meta bank after Scalar consumed all tile fields.
        if (next.valid)
            set_flag(PIPE_S, PIPE_MTE2, static_cast<event_t>(metaEvent));
        ++metaSeq;
        tile = next;
    }
    pipe_barrier(PIPE_MTE3);
    return true;
}
#endif

extern "C" __global__ __aicore__ void PtoDispatchEpilogue(DispatchEpilogueArgs args)
{
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    if (!args.window || !args.tiling || !args.workspace || !args.urmaWorkspace || !args.recvPerRank ||
        !args.recvPerExpert || !args.x || !args.recvX || !args.recvMetadata || !args.recvScales || !args.recvWeights ||
        !args.completionAddr)
        return;
    const auto* tiling = reinterpret_cast<__gm__ DispatchEpilogueTiling*>(args.tiling);
    const __gm__ DispatchEpilogueInfo& info = tiling->moeEpDispatchEpilogueInfo;

    const auto plan =
        MakePlan(static_cast<uint32_t>(info.totalUbSize), info.cfg.hidden, info.cfg.scalesBytes, info.cfg.topK);
    if (!plan.tile || plan.end > info.totalUbSize) {
        ReportError(args.completionAddr, EpError::UB_LAYOUT);
        return;
    }

    // Keep all AIVs on the same barriers when a peer reports a failure.
    if (CollectiveHealthy(args.completionAddr)) {
        InitLocalRecvIndex(args, info);
        ComputePrefixSums(args);
        if (!WaitDispatch(args, info))
            ReportError(args.completionAddr, EpError::NOTIFY_TIMEOUT);
    }
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (CollectiveHealthy(args.completionAddr) && !CountHits(args, info, plan))
        ReportError(args.completionAddr, EpError::SLOT_COUNT);

    // Every core's histogram must be visible before computing the row starts.
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (!CollectiveHealthy(args.completionAddr))
        return;
    if (!BuildRankRowStarts(args, info)) {
        ReportError(args.completionAddr, EpError::ROW_COUNT);
        return;
    }
    if (!CopySlots(args, info, plan))
        ReportError(args.completionAddr, EpError::COPY);

    pipe_barrier(PIPE_MTE3);
    DrainFinalSend(args.completionAddr, args.urmaWorkspace, info.cfg.epRankId);
#else
    (void)args;
#endif
}
extern "C" void LaunchPtoDispatchEpilogue(DispatchEpilogueArgs a, void* stream)
{
    PtoDispatchEpilogue<<<32, nullptr, stream>>>(a);
}
