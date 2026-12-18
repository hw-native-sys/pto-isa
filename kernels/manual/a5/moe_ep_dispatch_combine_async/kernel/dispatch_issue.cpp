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
#include <pto/pto-inst.hpp>
#include "common/contract.hpp"
#include "route_vf.hpp"
#include "common/urma_session.hpp"

// Calculate route counts in vector registers and publish them using DMA atomic addition.
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
constexpr uint32_t kUbIds = 0U;
constexpr uint32_t kUbExpertScratch = 65536U;
constexpr uint32_t kUbRawRank = 98304U;
constexpr uint32_t kUbDedupRank = 131072U;
constexpr uint32_t kUbRankCounts = 163840U;
constexpr uint32_t kUbExpertCounts = 164096U;
constexpr uint32_t kPerGroupBytes = 32768U;
static_assert(kUbExpertCounts + 1024U <= 256U * 1024U);

__simd_vf__ __aicore__ inline void ZeroS32VF(__ubuf__ int32_t* dst, uint32_t count)
{
    vector_s32 zero;
    vbr(zero, 0);
    for (uint32_t i = 0; i < count; i += 64U) {
        uint32_t valid = count - i;
        if (valid > 64U)
            valid = 64U;
        vector_bool pg = plt_b32(valid, POST_UPDATE);
        vsts(zero, dst, i, NORM_B32, pg);
    }
    mem_bar(VST_VLD);
}

__aicore__ inline uint32_t CoreTokenStart(uint32_t m, uint32_t core)
{
    const uint32_t q = m / kAivs, rest = m % kAivs;
    return q * core + (core < rest ? core : rest);
}
__aicore__ inline uint32_t CoreTokenCount(uint32_t m, uint32_t core)
{
    return m / kAivs + (core < m % kAivs ? 1U : 0U);
}
__aicore__ inline __ubuf__ int32_t* CountRanks() { return reinterpret_cast<__ubuf__ int32_t*>(kUbRankCounts); }
__aicore__ inline __ubuf__ int32_t* CountExperts() { return reinterpret_cast<__ubuf__ int32_t*>(kUbExpertCounts); }

__aicore__ inline void CopyGmUb(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t bytes)
{
    pto::pto_copy_gm_to_ubuf_align_v2(dst, src, 0U, 1U, bytes, 0U, 0U, false, 0U, bytes, bytes);
}
__aicore__ inline void CopyUbGm(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t bytes)
{
    const uint32_t stride = (bytes + 31U) & ~31U;
    pto::pto_copy_ubuf_to_gm_align_v2(dst, src, 0U, 1U, bytes, 0U, stride, stride);
}

// Initialize and reset counters, then synchronize all AIVs.
__aicore__ inline void InitializeCounts(const DispatchIssueArgs& a)
{
    asc_vf_call<ZeroS32VF>(CountRanks(), kRanks);
    asc_vf_call<ZeroS32VF>(CountExperts(), EXPERTS);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (AivIndex() == kAivs - 1U) {
        auto* rankGM = reinterpret_cast<__gm__ uint8_t*>(a.workspace + uint64_t(kAivs) * DISPATCH_ROW_BYTES);
        auto* expertGM = rankGM + DISPATCH_ROW_BYTES;
        CopyUbGm(rankGM, reinterpret_cast<__ubuf__ uint8_t*>(CountRanks()), 32U);
        CopyUbGm(expertGM, reinterpret_cast<__ubuf__ uint8_t*>(CountExperts()), 1024U);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
}

// Calculate send counts with a 64-core contiguous token partition,
// vector histogram/dedup and per-core rank-count row.
// UB scratch: topk two 32-KiB banks, expert/rawRank 2x32KiB, dedup 32KiB.
__aicore__ inline void RunCount(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    const uint32_t core = AivIndex();
    const uint32_t M = info.cfg.numTokens;
    const uint32_t K = info.cfg.topK;
    const uint32_t start = CoreTokenStart(M, core);
    const uint32_t count = CoreTokenCount(M, core);
    const uint32_t perGroup = kPerGroupBytes / (sizeof(int16_t) * K);
    // Even cores with zero tokens must publish their zero count row;
    // every subsequent AIV consumes all preceding core rows.
    auto* ubIds = reinterpret_cast<__ubuf__ int32_t*>(kUbIds);
    auto* expert = reinterpret_cast<__ubuf__ int16_t*>(kUbExpertScratch);
    auto* rawRank = reinterpret_cast<__ubuf__ int16_t*>(kUbRawRank);
    auto* dedupRank = reinterpret_cast<__ubuf__ int16_t*>(kUbDedupRank);
    auto* gmIds = reinterpret_cast<__gm__ uint32_t*>(a.topkIdx);
    for (uint32_t offset = 0; offset < count; offset += perGroup) {
        uint32_t n = count - offset;
        if (n > perGroup)
            n = perGroup;
        const uint32_t dataOffset = (start + offset) * K;
        const uint32_t elems = n * K;
        CopyGmUb(
            reinterpret_cast<__ubuf__ uint8_t*>(ubIds), reinterpret_cast<__gm__ uint8_t*>(gmIds + dataOffset),
            elems * sizeof(int32_t));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_vf_call<DedupAndCalCnt>(ubIds, expert, rawRank, dedupRank, CountExperts(), CountRanks(), n, K);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    const uint64_t base = a.workspace + uint64_t(core) * DISPATCH_ROW_BYTES;
    CopyUbGm(reinterpret_cast<__gm__ uint8_t*>(base), reinterpret_cast<__ubuf__ uint8_t*>(CountRanks()), 32U);
    set_atomic_s32();
    set_atomic_add();
    CopyUbGm(
        reinterpret_cast<__gm__ uint8_t*>(a.workspace + uint64_t(kAivs) * DISPATCH_ROW_BYTES),
        reinterpret_cast<__ubuf__ uint8_t*>(CountRanks()), 32U);
    CopyUbGm(
        reinterpret_cast<__gm__ uint8_t*>(a.workspace + uint64_t(kAivs + 1U) * DISPATCH_ROW_BYTES),
        reinterpret_cast<__ubuf__ uint8_t*>(CountExperts()), 1024U);
    set_atomic_none();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

// Compact token indices in source order using vector masks.
constexpr uint32_t kUbMatrix = 0U;     // [64,8] compact GM core count rows
constexpr uint32_t kUbCompact = 4096U; // at most 256 token IDs / AIV
constexpr uint32_t kUbCompactCount = 8192U;
constexpr uint32_t kUbPrefix = 8256U;
constexpr uint32_t kUbSelfIndex = 12288U, kUbSelfCount = 13312U;
constexpr uint32_t kUbCountHeader = 9216U;
static_assert(kUbCountHeader >= kUbPrefix + 32U && kUbCountHeader + 32U <= kUbSelfIndex);

__simd_vf__ __aicore__ inline void SumPriorCoreCountsVF(
    __ubuf__ int32_t* joint, uint32_t priorCores, __ubuf__ int32_t* prefix)
{
    vector_s32 acc, part;
    vbr(acc, 0);
    uint32_t count = kRanks;
    vector_bool mask = plt_b32(count, POST_UPDATE);
    for (uint32_t row = 0; row < priorCores; ++row) {
        vlds(part, joint, row * kRanks, NORM);
        vadd(acc, acc, part, mask, MODE_ZEROING);
    }
    vsts(acc, prefix, 0, NORM_B32, mask);
    mem_bar(VST_VLD);
}

// Gather token IDs where dedupRank contains the target peer.
// One 64-token vector per iteration; each token emits exactly once, preserving
// the token-id ordering inherited from its AIV's contiguous token interval.
// B16 src ranks are gathered into duplicate even/odd lanes; narrowing to
// even lanes provides B32 mask compatible with 64-lane vsqz on int32 token IDs.
__simd_vf__ __aicore__ inline void CompactForRankVF(
    __ubuf__ int16_t* dedupRank, uint32_t tokenStart, uint32_t tokenCount, uint32_t topK, uint32_t destRank,
    __ubuf__ int32_t* compactIds, __ubuf__ uint32_t* countOut)
{
    vector_s16 lane16, tokenLane16, index16, rank16;
    vector_s32 lane32, tokenIds, rank32, packed;
    vector_bool all16 = pset_b16(PAT_ALL);
    vector_bool all32 = pset_b32(PAT_ALL);
    vci(lane16, 0, INC_ORDER);
    vshrs(tokenLane16, lane16, 1, all16, MODE_ZEROING);
    vci(lane32, 0, INC_ORDER);
    __ubuf__ int32_t* dst = compactIds;
    vector_align align;
    sprclr(SPR_AR);
    for (uint32_t base = 0; base < tokenCount; base += 64U) {
        uint32_t count = tokenCount - base;
        if (count > 64U)
            count = 64U;
        vector_bool active = plt_b32(count, POST_UPDATE);
        vector_bool any = pset_b32(PAT_ALLF);
        for (uint32_t k = 0; k < topK; ++k) {
            vmuls(index16, tokenLane16, static_cast<int16_t>(topK), all16, MODE_ZEROING);
            vadds(index16, index16, static_cast<int16_t>(base * topK + k), all16, MODE_ZEROING);
            vgather2(rank16, dedupRank, (vector_u16&)index16, all16);
            vcvt(rank32, rank16, all16, PART_EVEN);
            vector_bool hit;
            vcmps_eq(hit, rank32, static_cast<int32_t>(destRank), active);
            por(any, any, hit, active);
        }
        vadds(tokenIds, lane32, static_cast<int32_t>(tokenStart + base), all32, MODE_ZEROING);
        vsqz(packed, tokenIds, any, MODE_STORED);
        vstur(align, packed, dst, POST_UPDATE);
    }
    vstar(align, dst);
    sprsts(SPR_AR, countOut, 0);
    mem_bar(VST_VLD);
}

// Publish send counts: a single strided MTE3 transfer publishes each peer's
// compact count in its [M+1] header. Only AIV0 runs this path.
__aicore__ inline void PublishCompactCounts(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    if (AivIndex() != 0U)
        return;
    auto* countUb = reinterpret_cast<__ubuf__ uint8_t*>(kUbCountHeader);
    auto* gmCounts = reinterpret_cast<__gm__ uint8_t*>(a.workspace + uint64_t(kAivs) * DISPATCH_ROW_BYTES);
    CopyGmUb(countUb, gmCounts, 32U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    pto::pto_copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint8_t*>(a.dstBufferSlotIdx), countUb, 0U, kRanks, sizeof(int32_t), 0U,
        uint64_t(info.cfg.numTokens + 1U) * sizeof(int32_t), sizeof(int32_t));
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

// Prefix the counts from preceding AIVs to locate each peer's compact output range.
// Use 8-lane vector adds
// over compacted core-count rows (same rank prefix, no scalar per-token work).
__aicore__ inline void PackLocalAndRemoteIndices(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    uint32_t core = AivIndex();
    uint32_t M = info.cfg.numTokens, K = info.cfg.topK;
    uint32_t begin = CoreTokenStart(M, core);
    uint32_t rows = CoreTokenCount(M, core);
    if (rows == 0U)
        return;
    auto* matrix = reinterpret_cast<__ubuf__ uint8_t*>(kUbMatrix);
    auto* source = reinterpret_cast<__gm__ uint8_t*>(a.workspace);
    if (core > 0U) {
        // Scale-up counter GM stride=512, per-rank count row=8 int32.
        pto::pto_copy_gm_to_ubuf_align_v2(
            matrix, source, 0U, core, kRanks * sizeof(int32_t), 0U, 0U, false, 0U, DISPATCH_ROW_BYTES, 32U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    asc_vf_call<SumPriorCoreCountsVF>(
        reinterpret_cast<__ubuf__ int32_t*>(kUbMatrix), core, reinterpret_cast<__ubuf__ int32_t*>(kUbPrefix));
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    auto* prefix = reinterpret_cast<__ubuf__ int32_t*>(kUbPrefix);
    auto* compact = reinterpret_cast<__ubuf__ int32_t*>(kUbCompact);
    auto* written = reinterpret_cast<__ubuf__ uint32_t*>(kUbCompactCount);
    auto* ranks = reinterpret_cast<__ubuf__ int16_t*>(kUbDedupRank);
    for (uint32_t peer = 0; peer < kRanks; ++peer) {
        auto* compactPeer = peer == info.cfg.epRankId ? reinterpret_cast<__ubuf__ int32_t*>(kUbSelfIndex) : compact;
        auto* writtenPeer = peer == info.cfg.epRankId ? reinterpret_cast<__ubuf__ uint32_t*>(kUbSelfCount) : written;
        asc_vf_call<CompactForRankVF>(ranks, begin, rows, K, peer, compactPeer, writtenPeer);
        set_flag(PIPE_V, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
        // SPR_AR is the compressed byte count, not the number of token IDs.
        const uint32_t bytesWritten = writtenPeer[0];
        if (bytesWritten % sizeof(int32_t) != 0U)
            return;
        const uint32_t n = bytesWritten / sizeof(int32_t);
        if (n == 0U)
            continue;
        if (n > rows)
            return;
        const uint64_t indexOffset =
            (uint64_t(peer) * (M + 1U) + 1U + static_cast<uint32_t>(prefix[peer])) * sizeof(int32_t);
        auto* dst = reinterpret_cast<__gm__ uint8_t*>(a.dstBufferSlotIdx + indexOffset);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        const uint32_t full = (n / 8U) * 8U;
        if (full)
            CopyUbGm(dst, reinterpret_cast<__ubuf__ uint8_t*>(compactPeer), full * 4U);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
        auto* gmIndex = reinterpret_cast<__gm__ uint32_t*>(dst);
        for (uint32_t i = full; i < n; ++i)
            st_dev(static_cast<uint32_t>(compactPeer[i]), gmIndex + i, 0);
        if (full < n) {
            const uint64_t lastLine = reinterpret_cast<uint64_t>(gmIndex + full) & ~63ULL;
            dcci(reinterpret_cast<__gm__ void*>(lastLine), cache_line_t::SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    }
}

// Construct and store metadata: two meta banks, strided MTE2,
// VF rank/token scatter, MTE3 Stash and local-Window metadata copies.
// The current AIV's self token list is retained in UB during slot index construction.

constexpr uint32_t kMetaBank0 = 172032U;
constexpr uint32_t kMetaBankBytes = 16384U;
static_assert(kMetaBank0 + 2U * kMetaBankBytes <= 256U * 1024U);

__simd_vf__ __aicore__ inline void WriteRankTokenVF(
    __ubuf__ int32_t* meta, uint32_t rows, uint32_t stride, uint32_t offsetWords, uint32_t rank, uint32_t tokenStart)
{
    vector_s32 lane, index, ranks, tokens;
    vector_bool all = pset_b32(PAT_ALL);
    vector_bool valid = plt_b32(rows, POST_UPDATE);
    vci(lane, 0, INC_ORDER);
    vmuls(index, lane, static_cast<int32_t>(stride), all, MODE_ZEROING);
    vadds(index, index, static_cast<int32_t>(offsetWords), all, MODE_ZEROING);
    vbr(ranks, static_cast<int32_t>(rank));
    vadds(tokens, lane, static_cast<int32_t>(tokenStart), all, MODE_ZEROING);
    vscatter(ranks, meta, (vector_u32&)index, valid);
    vadds(index, index, 1, all, MODE_ZEROING);
    vscatter(tokens, meta, (vector_u32&)index, valid);
    mem_bar(VST_VLD);
}

__aicore__ inline void IssueMeta(
    const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info, uint32_t sourceToken, uint32_t count,
    uint32_t bank)
{
    const uint32_t slot = info.metaSlotBytes;
    const uint32_t sc = info.scalesBytes;
    const uint32_t k = info.cfg.topK;
    const uint32_t scaleAligned = (sc + 31U) & ~31U;
    const uint32_t kAligned = (k * 4U + 31U) & ~31U;
    const uint32_t offTopk = scaleAligned;
    const uint32_t offWeight = offTopk + kAligned;
    const uint32_t offRank = offWeight + kAligned;
    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(kMetaBank0 + bank * kMetaBankBytes);
    auto* srcScale = reinterpret_cast<__gm__ uint8_t*>(a.scales + uint64_t(sourceToken) * sc);
    auto* srcIdx = reinterpret_cast<__gm__ uint8_t*>(a.topkIdx + uint64_t(sourceToken) * k * sizeof(int32_t));
    auto* srcW = reinterpret_cast<__gm__ uint8_t*>(a.topkWeights + uint64_t(sourceToken) * k * sizeof(float));
    // Copy into distinct fields of the same Meta bank.
    pto::pto_copy_gm_to_ubuf_align_v2(dst, srcScale, 0U, count, sc, 0U, 0U, true, 0U, sc, slot);
    pto::pto_copy_gm_to_ubuf_align_v2(dst + offTopk, srcIdx, 0U, count, k * 4U, 0U, 0U, true, 0U, k * 4U, slot);
    pto::pto_copy_gm_to_ubuf_align_v2(dst + offWeight, srcW, 0U, count, k * 4U, 0U, 0U, true, 0U, k * 4U, slot);
    asc_vf_call<WriteRankTokenVF>(
        reinterpret_cast<__ubuf__ int32_t*>(dst), count, slot / 4U, offRank / 4U, info.cfg.epRankId, sourceToken);
    set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + bank));
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + bank));
}

__aicore__ inline void ProcessMetaSlot(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    const uint32_t core = AivIndex(), m = info.cfg.numTokens;
    const uint32_t begin = CoreTokenStart(m, core);
    const uint32_t count = CoreTokenCount(m, core);
    if (count == 0U)
        return;
    const uint32_t self = info.cfg.epRankId;
    const uint32_t slot = info.metaSlotBytes;
    const uint32_t tokenBytes = info.cfg.hidden;
    const uint32_t perSlot = info.perSlotBytes;
    const uint32_t metaBatch = info.metaBatch;
    if (metaBatch == 0U || metaBatch > 32U || metaBatch * slot > kMetaBankBytes)
        return;
    auto* local = gm<uint8_t>(a.window);
    const uint64_t stash = info.window.payloadStashWinOffset;
    const uint64_t localSlots = info.window.winDataOffset + uint64_t(self) * info.cfg.numMaxTokensPerRank * perSlot;
    const auto* selfIds = reinterpret_cast<__ubuf__ int32_t*>(kUbSelfIndex);
    const uint32_t localCount = *reinterpret_cast<__ubuf__ uint32_t*>(kUbSelfCount) / sizeof(int32_t);
    const auto* prefix = reinterpret_cast<__ubuf__ int32_t*>(kUbPrefix);
    const uint32_t localStart = prefix[self];
    uint32_t selfCursor = 0U;
    bool pending[2] = {false, false};
    uint32_t current = 0U;
    const uint32_t firstRows = count < metaBatch ? count : metaBatch;
    IssueMeta(a, info, begin, firstRows, 0U);
    for (uint32_t offset = 0U; offset < count; offset += metaBatch) {
        const uint32_t bank = current & 1U;
        const uint32_t sourceToken = begin + offset;
        uint32_t rows = count - offset;
        if (rows > metaBatch)
            rows = metaBatch;
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(kMetaBank0 + bank * kMetaBankBytes);
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + bank));
        wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(EVENT_ID0 + bank));
        // Pipeline: issue next MTE2/V preparation before current bank's MTE3.
        const uint32_t nextOffset = offset + rows;
        if (nextOffset < count) {
            const uint32_t nextBank = bank ^ 1U;
            if (pending[nextBank]) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EVENT_ID2 + nextBank));
                wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EVENT_ID2 + nextBank));
            }
            uint32_t nextRows = count - nextOffset;
            if (nextRows > metaBatch)
                nextRows = metaBatch;
            IssueMeta(a, info, begin + nextOffset, nextRows, nextBank);
        }
        CopyUbGm(local + stash + uint64_t(sourceToken) * slot, ub, rows * slot);
        // For local tokens only, MTE3 copies the same
        // metadata bank row into local receive slot, in stable token order.
        const uint32_t end = sourceToken + rows;
        while (selfCursor < localCount) {
            const uint32_t tokenId = selfIds[selfCursor];
            if (tokenId >= end)
                break;
            if (tokenId < sourceToken)
                return;
            auto* out = local + localSlots + uint64_t(localStart + selfCursor) * perSlot + tokenBytes;
            CopyUbGm(out, ub + uint64_t(tokenId - sourceToken) * slot, slot);
            ++selfCursor;
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EVENT_ID2 + bank));
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EVENT_ID2 + bank));
        pending[bank] = true;
        ++current;
    }
    for (uint32_t bank = 0U; bank < 2U; ++bank)
        if (pending[bank]) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EVENT_ID2 + bank));
            wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EVENT_ID2 + bank));
        }
}

// Exchange counts and publish completion state.
// Use one ordered PTO URMA
// TPUT_ASYNC batch: 32 S32 expert counts followed by a 512-B count flag.
// Ordering is maintained inside the kernel.

constexpr uint32_t kUbExpert = 212992U;
constexpr uint32_t kUbFlag = 213504U;
constexpr uint32_t kUbRecv = 214016U;
static_assert(kUbRecv + 4096U <= 256U * 1024U);
struct Pending {
    AsyncSession session{};
    AsyncEvent event{};
    bool live = false;
};

__simd_vf__ __aicore__ inline void MakeCountFlag(__ubuf__ uint32_t* words, uint32_t count)
{
    vector_u32 zero, row, one, value;
    vector_s32 lanes;
    vbr(zero, 0U);
    vbr(row, 0U);
    vbr(one, 1U);
    vbr(value, count);
    vci(lanes, 0, INC_ORDER);
    vector_bool all = pset_b32(PAT_ALL);
    vector_bool first, second;
    vcmps_eq(first, lanes, 0, all);
    vcmps_eq(second, lanes, 1, all);
    vsel(row, one, row, first);
    vsel(row, value, row, second);
    // Aligned two-word flag: [flag=1,count] -> little-endian uint64.
    // Avoid a scalar-sized NORM_B32 vector store to words+1.
    vsts(row, words, 0, NORM_B32, all);
    vsts(zero, words, 64, NORM_B32, all);
    mem_bar(VST_VLD);
}

__aicore__ inline AsyncEvent DispatchSendBytes(
    __gm__ uint8_t* src, __gm__ uint8_t* dst, uint32_t n, uint32_t peer, AsyncSession& session, bool commit)
{
    auto source = flat(src, n);
    auto dest = flat(dst, n);
    session.submitMode = commit ? AsyncSubmitMode::DEFER_AND_SUBMIT : AsyncSubmitMode::DEFER;
    session.cfg.urma.cqePolicy = commit ? UrmaCqePolicy::Final : UrmaCqePolicy::NoCqe;
    return pto::comm::TPUT_ASYNC<DmaEngine::URMA>(dest, source, session, peer);
}

__aicore__ inline bool Communication(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info, Pending& pending)
{
    const uint32_t peer = AivIndex(), self = info.cfg.epRankId;
    if (peer >= kRanks)
        return true;
    auto* local = gm<uint8_t>(a.window);
    auto* rankCounts = reinterpret_cast<__gm__ int32_t*>(a.workspace + uint64_t(kAivs) * DISPATCH_ROW_BYTES);
    // One independent (rank,count) row, then 32 consecutive expert counts.
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(rankCounts), 32U);
    const uint32_t count = static_cast<uint32_t>(ld_dev(rankCounts + peer, 0));
    auto* expertSrc = reinterpret_cast<__gm__ uint8_t*>(
        a.workspace + uint64_t(kAivs + 1U) * DISPATCH_ROW_BYTES + peer * LOCAL_EXPERTS * sizeof(int32_t));
    auto* expertUb = reinterpret_cast<__ubuf__ uint8_t*>(kUbExpert);
    CopyGmUb(expertUb, expertSrc, 128U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    // Count exchange uses a separate 16-row scratch area after payload state
    // to keep slot notifications independent of count messages.
    const uint64_t scratchBase =
        info.window.payloadWinStateOffset + uint64_t(AUTO_CHANNELS_PER_PEER) * DISPATCH_ROW_BYTES;
    __gm__ uint8_t* srcExpert = local + scratchBase + uint64_t(peer) * DISPATCH_ROW_BYTES;
    __gm__ uint8_t* srcFlag = local + scratchBase + uint64_t(kRanks + peer) * DISPATCH_ROW_BYTES;
    CopyUbGm(srcExpert, expertUb, 128U);
    asc_vf_call<MakeCountFlag>(reinterpret_cast<__ubuf__ uint32_t*>(kUbFlag), count);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    CopyUbGm(srcFlag, reinterpret_cast<__ubuf__ uint8_t*>(kUbFlag), DISPATCH_ROW_BYTES);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    DcciBlock(srcExpert, 128U);
    DcciBlock(srcFlag, DISPATCH_ROW_BYTES);
    const uint64_t expertOff =
        info.window.cntWinStateOffset + uint64_t(kRanks) * DISPATCH_ROW_BYTES + uint64_t(self) * DISPATCH_ROW_BYTES;
    const uint64_t flagOff = info.window.cntWinStateOffset + uint64_t(self) * DISPATCH_ROW_BYTES;
    if (peer == self) {
        CopyGmUb(expertUb, srcExpert, 128U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        CopyUbGm(local + expertOff, expertUb, 128U);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        // Flag must be published after expert data is visible.
        const uint64_t notify = (uint64_t(count) << 32U) | uint64_t{1};
        st_dev(notify, reinterpret_cast<__gm__ uint64_t*>(local + flagOff), 0);
        DcciBlock(local + expertOff, 128U);
        DcciBlock(local + flagOff, 64U);
        return true;
    }
    __gm__ uint8_t* remote = nullptr;
    if (!RegisterPeerQueueSession(a.urmaWorkspace, peer, 0U, pending.session, remote))
        return false;
    const auto data = DispatchSendBytes(srcExpert, remote + expertOff, 128U, peer, pending.session, false);
    if (!data.valid() || data.postFailed)
        return false;
    pending.event = DispatchSendBytes(srcFlag, remote + flagOff, DISPATCH_ROW_BYTES, peer, pending.session, true);
    if (!pending.event.valid() || pending.event.postFailed)
        return false;
    pending.live = true;
    return true;
}

// Each channel has a notification source shared by all destination ranks.
__simd_vf__ __aicore__ inline void MakeStatusVF(__ubuf__ int32_t* ub)
{
    vector_s32 reg;
    vbr(reg, 1);
    uint32_t lanes = 8;
    vector_bool pg = plt_b32(lanes, POST_UPDATE);
    vsts(reg, ub, 0, NORM_B32, pg);
    mem_bar(VST_VLD);
}

__aicore__ inline void SetStatus(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    const uint32_t core = AivIndex();
    if (core >= AUTO_CHANNELS_PER_PEER)
        return;
    auto* local = gm<uint8_t>(a.window);
    auto* ub = reinterpret_cast<__ubuf__ int32_t*>(kUbFlag);
    asc_vf_call<MakeStatusVF>(ub);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    CopyUbGm(
        local + info.window.payloadWinStateOffset + uint64_t(core) * DISPATCH_ROW_BYTES,
        reinterpret_cast<__ubuf__ uint8_t*>(ub), 32U);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
}

__simd_vf__ __aicore__ inline void SumExpertsVF(__ubuf__ int32_t* expertsMatrix, __ubuf__ int32_t* result)
{
    vector_s32 sum, part;
    vbr(sum, 0);
    uint32_t n = LOCAL_EXPERTS;
    vector_bool valid = plt_b32(n, POST_UPDATE);
    for (uint32_t src = 0; src < kRanks; ++src) {
        vlds(part, expertsMatrix + src * LOCAL_EXPERTS, 0, NORM);
        vadd(sum, sum, part, valid, MODE_ZEROING);
    }
    vsts(sum, result, 0, NORM_B32, valid);
    mem_bar(VST_VLD);
}

__aicore__ inline bool GetRecvCount(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    if (AivIndex() != kAivs - 1U)
        return true;
    auto* local = gm<uint8_t>(a.window);
    auto* matrix = reinterpret_cast<__ubuf__ uint8_t*>(kUbRecv);
    auto* result = reinterpret_cast<__ubuf__ int32_t*>(kUbRecv + 2048U);
    auto* recvRanks = reinterpret_cast<__gm__ int32_t*>(a.recvPerRank);
    auto* recvExperts = reinterpret_cast<__gm__ uint64_t*>(a.recvPerExpert);
    for (uint32_t src = 0; src < kRanks; ++src) {
        auto* flag = local + info.window.cntWinStateOffset + uint64_t(src) * DISPATCH_ROW_BYTES;
        uint64_t v = 0U;
        const uint64_t start = get_sys_cnt();
        do {
            DcciBlock(flag, 64U);
            v = ld_dev(reinterpret_cast<__gm__ uint64_t*>(flag), 0);
            if (get_sys_cnt() - start > 20000000000ULL)
                return false;
        } while (static_cast<uint32_t>(v) != 1U);
        st_dev(static_cast<uint32_t>(v >> 32U), recvRanks + src, 0);
        auto* expert = local + info.window.cntWinStateOffset + uint64_t(kRanks + src) * DISPATCH_ROW_BYTES;
        DcciBlock(expert, 128U);
        CopyGmUb(matrix + src * 128U, expert, 128U);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    }
    // Clear the status rows before reusing the count window.
    asc_vf_call<ZeroS32VF>(reinterpret_cast<__ubuf__ int32_t*>(kUbRecv + 3072U), 64U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    pto::pto_copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint8_t*>(local + info.window.cntWinStateOffset),
        reinterpret_cast<__ubuf__ uint8_t*>(kUbRecv + 3072U), 0U, kRanks, 32U, 0U, DISPATCH_ROW_BYTES, 32U);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_vf_call<SumExpertsVF>(reinterpret_cast<__ubuf__ int32_t*>(matrix), result);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    // Per-expert arithmetic is vectorized; this narrow ABI widening step
    // writes 32 int64 outputs and does not scan token data.
    for (uint32_t expert = 0; expert < LOCAL_EXPERTS; ++expert)
        st_dev(static_cast<uint64_t>(result[expert]), recvExperts + expert, 0);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(recvRanks), 32U);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(recvExperts), 256U);
    return true;
}

__aicore__ inline bool DrainPending(Pending& pending)
{
    if (!pending.live)
        return true;
    return pending.event.valid() && pending.event.Wait(pending.session);
}

// Double-buffer the compact indices and payloads for each channel.
constexpr uint32_t kIndex0 = 0U, kIndex1 = 1024U;
constexpr uint32_t kPayload0 = 2048U, kCountUb = 33024U;

__aicore__ inline void DcciEntireOut()
{
    dcci(reinterpret_cast<__gm__ int64_t*>(0), cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
}
__aicore__ inline void LoadPackIndices(
    const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info, const PackTask& task, uint32_t bank)
{
    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(bank ? kIndex1 : kIndex0);
    const uint64_t stride = uint64_t(info.cfg.numTokens + 1U) * sizeof(int32_t);
    auto* src = reinterpret_cast<__gm__ uint8_t*>(
        a.dstBufferSlotIdx + uint64_t(task.peer) * stride + uint64_t(task.start + 1U) * sizeof(int32_t));
    // Wait S->MTE2 release before index-bank overwrite.
    const event_t ev = static_cast<event_t>(EVENT_ID2 + bank);
    set_flag(PIPE_S, PIPE_MTE2, ev);
    wait_flag(PIPE_S, PIPE_MTE2, ev);
    CopyGmUb(dst, src, task.count * sizeof(int32_t));
    set_flag(PIPE_MTE2, PIPE_S, ev);
}
__aicore__ inline void LoadPayload(
    const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info, __gm__ uint8_t* local, uint32_t token,
    uint32_t bank)
{
    const uint32_t tokenBytes = info.cfg.hidden;
    const uint32_t metaBytes = info.metaSlotBytes;
    const uint32_t perSlot = info.perSlotBytes;
    auto* payload = reinterpret_cast<__ubuf__ uint8_t*>(kPayload0 + uint64_t(bank) * perSlot);
    auto* srcX = reinterpret_cast<__gm__ uint8_t*>(a.x + uint64_t(token) * tokenBytes);
    auto* srcMeta = local + info.window.payloadStashWinOffset + uint64_t(token) * metaBytes;
    CopyGmUb(payload, srcX, tokenBytes);
    CopyGmUb(payload + tokenBytes, srcMeta, metaBytes);
}
__aicore__ inline bool PackPayloadBatch(
    const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info, __gm__ uint8_t* local, const PackTask& task,
    __ubuf__ int32_t* indices)
{
    const uint32_t perSlot = info.perSlotBytes;
    const uint32_t count = task.count;
    const PackedLayout layout = {true, info.localPack.packedOffset, info.localPack.packedBytes, info.totalWinSizeEp};
    const auto range = SlotRange(layout, kRanks, info.cfg.numMaxTokensPerRank, perSlot, task.peer, task.start, count);
    if (!range.valid || count == 0U || count > PACKED_BATCH_TOKENS || kPayload0 + 2ULL * perSlot > kCountUb)
        return false;
    auto* target = local + range.offset;
    // Guard the lookahead load as well as the first token.
    const uint32_t numTokens = info.cfg.numTokens;
    for (uint32_t i = 0; i < count; ++i)
        if (static_cast<uint32_t>(indices[i]) >= numTokens)
            return false;
    bool pending[2] = {false, false};
    LoadPayload(a, info, local, static_cast<uint32_t>(indices[0]), 0U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t bank = i & 1U, other = bank ^ 1U;
        const event_t e = static_cast<event_t>(EVENT_ID0 + bank);
        const event_t next = static_cast<event_t>(EVENT_ID0 + other);
        if (i + 1U < count) {
            if (pending[other]) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, next);
                pending[other] = false;
            }
            LoadPayload(a, info, local, static_cast<uint32_t>(indices[i + 1U]), other);
            set_flag(PIPE_MTE2, PIPE_MTE3, next);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE3, e);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(kPayload0 + uint64_t(bank) * perSlot);
        CopyUbGm(target + uint64_t(i) * perSlot, ub, perSlot);
        set_flag(PIPE_MTE3, PIPE_MTE2, e);
        pending[bank] = true;
    }
    for (uint32_t bank = 0; bank < 2U; ++bank)
        if (pending[bank])
            wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EVENT_ID0 + bank));
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    return true;
}
__aicore__ inline bool PackChannel(
    const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info, __gm__ uint8_t* local, uint32_t peer,
    const ChannelRange& range)
{
    uint32_t processed = 0U, bank = 0U;
    if (range.count == 0U)
        return true;
    PackTask current{peer, range.start, BatchTokens(range.count)};
    LoadPackIndices(a, info, current, bank);
    while (processed < range.count) {
        wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(EVENT_ID2 + bank));
        const uint32_t nextOffset = processed + current.count, other = bank ^ 1U;
        const bool hasNext = nextOffset < range.count;
        PackTask next{peer, range.start + nextOffset, hasNext ? BatchTokens(range.count - nextOffset) : 0U};
        if (hasNext)
            LoadPackIndices(a, info, next, other);
        auto* idx = reinterpret_cast<__ubuf__ int32_t*>(bank ? kIndex1 : kIndex0);
        if (!PackPayloadBatch(a, info, local, current, idx)) {
            if (hasNext)
                wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(EVENT_ID2 + other));
            return false;
        }
        processed = nextOffset;
        current = next;
        bank = other;
    }
    DcciEntireOut();
    dsb(DSB_DDR);
    return true;
}

constexpr uint32_t kPayloadsPerSubmit = 4U;
constexpr uint32_t kUbReady = 45056U;

__aicore__ inline EpError SendChannel(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    const uint32_t core = AivIndex(), self = info.cfg.epRankId;
    const uint32_t peer = ChannelPeer(core), channel = ChannelIndex(core), slot = info.perSlotBytes;
    if (!slot)
        return EpError::SEND_BOUNDS;
    auto* local = gm<uint8_t>(a.window);
    auto* sourceCount = reinterpret_cast<__gm__ uint8_t*>(a.workspace + uint64_t(kAivs) * DISPATCH_ROW_BYTES);
    auto* countUb = reinterpret_cast<__ubuf__ uint8_t*>(kCountUb);
    // Invalidate the GM line updated by atomic count aggregation before MTE2.
    DcciBlock(sourceCount, 64U);
    CopyGmUb(countUb, sourceCount, 32U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    const int32_t n = reinterpret_cast<__ubuf__ int32_t*>(countUb)[peer];
    if (n < 0 || static_cast<uint32_t>(n) > info.cfg.numTokens ||
        static_cast<uint32_t>(n) > info.cfg.numMaxTokensPerRank)
        return EpError::SEND_COUNT;
    const auto range = DispatchRange(static_cast<uint32_t>(n), channel);
    const uint32_t tokens = range.count;

    const uint64_t srcOff =
        info.localPack.packedOffset + (uint64_t(peer) * info.cfg.numMaxTokensPerRank + range.start) * slot;
    const uint64_t dstOff =
        info.window.winDataOffset + (uint64_t(self) * info.cfg.numMaxTokensPerRank + range.start) * slot;
    const uint64_t notifyOff =
        info.window.slotWinStateOffset + (uint64_t(self) * AUTO_CHANNELS_PER_PEER + channel) * DISPATCH_ROW_BYTES;
    if (srcOff + uint64_t(tokens) * slot > info.totalWinSizeEp ||
        dstOff + uint64_t(tokens) * slot > info.totalWinSizeEp || notifyOff + DISPATCH_ROW_BYTES > info.totalWinSizeEp)
        return EpError::SEND_BOUNDS;
    if (!PackChannel(a, info, local, peer, range))
        return EpError::PACK;
    auto* src = local + srcOff;
    auto* localNotify = local + info.window.payloadWinStateOffset + uint64_t(channel) * DISPATCH_ROW_BYTES;
    DcciBlock(localNotify, 64U);
    if (ld_dev(reinterpret_cast<__gm__ uint32_t*>(localNotify), 0) != 1U)
        return EpError::SEND_FLAG;
    AsyncSession session{};
    __gm__ uint8_t* remote = nullptr;
    if (!RegisterPeerQueueSession(a.urmaWorkspace, peer, channel, session, remote))
        return EpError::SEND_SESSION;
    // The final group includes the notification, even for a channel with no payload.
    session.batchSize = kPayloadsPerSubmit + 1U;
    for (uint32_t batch = 0U; batch * PACKED_BATCH_TOKENS < tokens; ++batch) {
        if (batch % kPayloadsPerSubmit == 0U && !CollectiveHealthy(a.completionAddr))
            return EpError::PEER_FAILURE;
        const uint32_t start = batch * PACKED_BATCH_TOKENS;
        const uint32_t count = BatchTokens(tokens - start);
        const uint64_t offset = uint64_t(start) * slot;
        const bool commit = (batch + 1U) % kPayloadsPerSubmit == 0U && start + count < tokens;
        const auto posted =
            DispatchSendBytes(src + offset, remote + dstOff + offset, count * slot, peer, session, commit);
        if (posted.postFailed || !posted.valid())
            return EpError::SEND_PAYLOAD;
    }
    // The ordered notification covers all earlier writes on this Jetty.
    const auto last = DispatchSendBytes(localNotify, remote + notifyOff, DISPATCH_ROW_BYTES, peer, session, true);
    if (last.postFailed || !last.valid())
        return EpError::SEND_NOTIFY;
    return SaveFinalEvent(a.completionAddr, peer, channel, last) ? EpError::SUCCESS : EpError::SEND_EVENT;
}
__aicore__ inline void DispatchNotifySelf(const DispatchIssueArgs& a, const __gm__ DispatchIssueInfo& info)
{
    const uint32_t self = info.cfg.epRankId;
    const uint32_t core = AivIndex(), channel = ChannelIndex(core);
    auto* local = gm<uint8_t>(a.window);
    auto* src = local + info.window.payloadWinStateOffset + uint64_t(channel) * DISPATCH_ROW_BYTES;
    auto* dst = local + info.window.slotWinStateOffset +
                (uint64_t(self) * AUTO_CHANNELS_PER_PEER + channel) * DISPATCH_ROW_BYTES;
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(kUbReady);
    CopyGmUb(ub, src, 32U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    CopyUbGm(dst, ub, 32U);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    DcciEntireOut();
}
#endif

extern "C" __global__ __aicore__ void PtoDispatchIssue(DispatchIssueArgs args)
{
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    if (!args.tiling || !args.window || !args.workspace || !args.urmaWorkspace || !args.dstBufferSlotIdx ||
        !args.completionAddr) {
        return;
    }
    const auto* tiling = reinterpret_cast<__gm__ DispatchIssueTiling*>(args.tiling);
    const __gm__ DispatchIssueInfo& info = tiling->moeEpDispatchInfo;
    const uint32_t aiv = AivIndex();
    const uint32_t self = info.cfg.epRankId;

    InitializeCounts(args);
    RunCount(args, info);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();

    // Start count communication before packing. URMA TPUT_ASYNC is
    // enqueued on owner AIVs 0..7, while all AIVs process local indices/meta.
    Pending countEvent{};
    const bool sent = Communication(args, info, countEvent);
    PackLocalAndRemoteIndices(args, info);
    PublishCompactCounts(args, info);
    ProcessMetaSlot(args, info);
    SetStatus(args, info);
    const bool received = GetRecvCount(args, info);
    const bool drained = DrainPending(countEvent);
    if (!sent || !received || !drained)
        ReportError(args.completionAddr, EpError::COUNT_EXCHANGE);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    if (!CollectiveHealthy(args.completionAddr))
        return;

    if (!IsRemoteSender(aiv, self)) {
        DispatchNotifySelf(args, info);
        return;
    }
    const EpError status = SendChannel(args, info);
    if (status != EpError::SUCCESS)
        ReportError(args.completionAddr, status);
#else
    (void)args;
#endif
}
extern "C" void LaunchPtoDispatchIssue(DispatchIssueArgs a, void* stream)
{
    PtoDispatchIssue<<<32, nullptr, stream>>>(a);
}
