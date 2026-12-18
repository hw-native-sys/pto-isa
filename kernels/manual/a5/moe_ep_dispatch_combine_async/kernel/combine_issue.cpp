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
#include "common/device_utils.hpp"
#include "common/combine_transport.hpp"
#include "combine_vf.hpp"
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
constexpr uint64_t META_UB = 0x20000U;
constexpr uint64_t OFFSETS_UB = 0x24000U;
constexpr uint32_t ISSUE_SCRATCH_BYTES = 32U * 1024U;
static_assert(META_UB + 2U * META_STRIDE * sizeof(uint32_t) <= OFFSETS_UB);
static_assert(OFFSETS_UB + 2U * ADDR_STRIDE * sizeof(uint32_t) <= 256U * 1024U - ISSUE_SCRATCH_BYTES);
static_assert(DOORBELL_BATCH * SEGMENTS_PER_ROW * sizeof(pto::comm::GatherSegment) == DESCRIPTOR_BYTES);

AICORE inline void InitFlagSource(const CombineKernelArgs& a)
{
    using FlagTile = pto::Tile<pto::TileType::Vec, int32_t, 1, 128, pto::BLayout::RowMajor, -1, -1>;
    FlagTile flag(1, 128);
    pto::TASSIGN(flag, META_UB);
    pto::TEXPANDS(flag, int32_t(0));
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    flag.SetValue(0, static_cast<int32_t>(a.config.epoch));
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
    auto dst = flat(reinterpret_cast<__gm__ int32_t*>(a.symmetric + a.layout.flagSourceOffset), 128);
    pto::TSTORE(dst, flag);
    finishStores();
}

AICORE inline uint32_t BatchCount(uint32_t count, uint32_t batchTokens, uint32_t batch)
{
    const uint32_t rest = count - batch * batchTokens;
    return rest < batchTokens ? rest : batchTokens;
}
AICORE inline void CopyMetaBatch(
    __ubuf__ uint32_t* metadata, __gm__ uint32_t* source, uint32_t start, uint32_t n, uint32_t buffer)
{
    const auto ev = static_cast<event_t>(4U + buffer);
    set_flag(PIPE_S, PIPE_MTE2, ev);
    wait_flag(PIPE_S, PIPE_MTE2, ev);
    const uint32_t bytes = n * META_FIELDS * sizeof(uint32_t);
    pto::pto_copy_gm_to_ubuf_align_v2(
        reinterpret_cast<__ubuf__ uint8_t*>(metadata + buffer * META_STRIDE),
        reinterpret_cast<__gm__ uint8_t*>(source + uint64_t(start) * META_FIELDS), 0U, 1U, bytes, 0U, 0U, false, 0U,
        bytes, bytes);
    set_flag(PIPE_MTE2, PIPE_V, ev);
}
AICORE inline void LaunchOffsets(
    __ubuf__ uint32_t* metadata, __ubuf__ uint32_t* offsets, uint32_t n, uint32_t buffer, const CombineKernelArgs& a,
    uint32_t xBytes)
{
    const auto ev = static_cast<event_t>(4U + buffer);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    set_flag(PIPE_S, PIPE_V, ev);
    wait_flag(PIPE_S, PIPE_V, ev);
    asc_vf_call<BuildBatchOffsets>(
        metadata + buffer * META_STRIDE, offsets + buffer * ADDR_STRIDE, n, a.config.topK, a.layout.slotBytes, xBytes);
    set_flag(PIPE_V, PIPE_S, ev);
}

// The public Gather interface takes one remote address per call. Each pair of
// segments describes one row, and the last notification closes the channel.
AICORE inline bool SubmitRows(
    const CombineKernelArgs& a, uint32_t peer, __gm__ uint8_t* remoteData, __ubuf__ uint32_t* addr, uint32_t sub,
    uint32_t chunk, bool final, AsyncSession& session)
{
    auto* segments =
        gm<pto::comm::GatherSegment>(a.symmetric + a.layout.descriptorOffset + uint64_t(AivIndex()) * DESCRIPTOR_BYTES);
    for (uint32_t i = 0U; i < chunk; ++i) {
        auto* row = segments + i * SEGMENTS_PER_ROW;
        row[0].addr = gm<uint8_t>(a.expertOutput + addr[META_BATCH + sub + i]);
        row[0].length = a.layout.weightsOffset;
        row[1].addr = gm<uint8_t>(a.handle.recvWeights + addr[2U * META_BATCH + sub + i]);
        row[1].length = sizeof(float);
    }
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(segments), chunk * SEGMENTS_PER_ROW * sizeof(pto::comm::GatherSegment));
    dsb(DSB_DDR);
    session.cfg.urma.cqePolicy = UrmaCqePolicy::NoCqe;
    session.batchSize = UINT32_MAX;
    for (uint32_t i = 0U; i < chunk; ++i) {
        session.submitMode = (!final && i + 1U == chunk) ? AsyncSubmitMode::DEFER_AND_SUBMIT : AsyncSubmitMode::DEFER;
        auto event = pto::comm::TPUT_ASYNC<DmaEngine::URMA>(
            remoteData + addr[sub + i], segments + i * SEGMENTS_PER_ROW, SEGMENTS_PER_ROW, session, peer);
        if (!event.valid() || event.postFailed)
            return false;
    }
    return true;
}

AICORE inline void SendPeer(const CombineKernelArgs& a, uint32_t peer, uint32_t channel)
{
    const uint32_t self = a.config.rank;
    auto* local = gm<uint8_t>(a.symmetric);
    auto* offsets = gm<int32_t>(a.handle.rankOffsets);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(offsets), CACHE_LINE);
    const int32_t begin = ld_dev(offsets + peer, 0), end = ld_dev(offsets + peer + 1U, 0);
    if (begin < 0 || end < begin || uint64_t(end) > a.config.outputCapacity) {
        ReportError(a.completionAddr, EpError::COUNT);
        return;
    }
    const auto range = CombineRange(uint32_t(end - begin), channel);
    const uint32_t sendBegin = uint32_t(begin) + range.start;
    const uint32_t count = range.count;
    auto* notify = local + a.layout.flagSourceOffset;
    AsyncSession session{};
    __gm__ uint8_t* remote = nullptr;
    if (!RegisterPeerQueueSession<ISSUE_SCRATCH_BYTES>(a.urmaWorkspace, peer, channel, session, remote)) {
        ReportError(a.completionAddr, EpError::SESSION);
        return;
    }
    auto* sq = pto::comm::urma::detail::GetWqContextAt(session, peer, channel);
    if (sq->depth < 4U) {
        ReportError(a.completionAddr, EpError::CAPACITY);
        return;
    }
    const uint32_t cap = (sq->depth - 2U) / 2U;
    const uint32_t batchTokens = cap < META_BATCH ? cap : META_BATCH;
    const uint32_t xBytes = a.config.hidden * sizeof(uint16_t);
    auto* metadata = reinterpret_cast<__ubuf__ uint32_t*>(META_UB);
    auto* offsetsUb = reinterpret_cast<__ubuf__ uint32_t*>(OFFSETS_UB);
    auto* metaGm = gm<uint32_t>(a.handle.metadata);
    auto* remoteData = remote + a.layout.recvOffset;
    const uint32_t tokensPerCommit = DOORBELL_BATCH;
    const uint32_t batchCount = (count + batchTokens - 1U) / batchTokens;
    if (batchCount) {
        CopyMetaBatch(metadata, metaGm, sendBegin, BatchCount(count, batchTokens, 0U), 0U);
        if (batchCount > 1U)
            CopyMetaBatch(metadata, metaGm, sendBegin + batchTokens, BatchCount(count, batchTokens, 1U), 1U);
        LaunchOffsets(metadata, offsetsUb, BatchCount(count, batchTokens, 0U), 0U, a, xBytes);
    }
    for (uint32_t batch = 0U; batch < batchCount; ++batch) {
        const uint32_t buffer = batch & 1U, nextBuffer = buffer ^ 1U;
        const uint32_t n = BatchCount(count, batchTokens, batch);
        const auto ev = static_cast<event_t>(4U + buffer);
        wait_flag(PIPE_V, PIPE_S, ev);
        if (batch + 2U < batchCount) {
            CopyMetaBatch(
                metadata, metaGm, sendBegin + (batch + 2U) * batchTokens, BatchCount(count, batchTokens, batch + 2U),
                buffer);
        }
        if (batch + 1U < batchCount)
            LaunchOffsets(metadata, offsetsUb, BatchCount(count, batchTokens, batch + 1U), nextBuffer, a, xBytes);
        auto* addr = offsetsUb + buffer * ADDR_STRIDE;
        for (uint32_t sub = 0U; sub < n; sub += tokensPerCommit) {
            const uint32_t chunk = n - sub < tokensPerCommit ? n - sub : tokensPerCommit;
            const bool final = batch + 1U == batchCount && sub + chunk == n;
            if (!SubmitRows(a, peer, remoteData, addr, sub, chunk, final, session)) {
                ReportError(a.completionAddr, EpError::SUBMIT);
                return;
            }
        }
    }
    session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
    session.cfg.urma.cqePolicy = UrmaCqePolicy::Final;
    auto src = flat(notify, FLAG_BYTES);
    auto dst = flat(RemoteFlag(remote, self, channel), FLAG_BYTES);
    auto last = pto::comm::TPUT_ASYNC<DmaEngine::URMA>(dst, src, session, peer);
    if (!last.valid() || last.postFailed) {
        ReportError(a.completionAddr, EpError::SUBMIT);
        return;
    }
    if (!SaveFinalEvent(a.completionAddr, peer, channel, last))
        ReportError(a.completionAddr, EpError::COMPLETION);
}
#endif // __CCE_AICORE__ && __DAV_VEC__

__global__ AICORE void MoeEpCombineIssue(CombineKernelArgs args)
{
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    const uint32_t core = AivIndex();
    if (core >= AIV_COUNT)
        return;
    if (core == 0U)
        InitFlagSource(args);
    barrier();
    if (!CollectiveHealthy(args.completionAddr))
        return;

    if (IsRemoteSender(core, args.config.rank))
        SendPeer(args, ChannelPeer(core), ChannelIndex(core));
#else
    (void)args;
#endif
}
extern "C" void LaunchMoeEpCombineIssue(CombineKernelArgs args, void* stream)
{
    MoeEpCombineIssue<<<32, nullptr, stream>>>(args);
}
