/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_SIMT_FILL_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_SIMT_FILL_HPP

#include "pto/comm/async/urma/urma_gather_runtime.hpp"

#ifdef PTO_URMA_SUPPORTED
namespace pto {
namespace comm {
namespace urma {
namespace detail {

static_assert(sizeof(UrmaGatherSimtWqe) <= sizeof(UrmaGatherSimtScratch));

AICORE PTO_INLINE uint32_t UrmaSimtWaveCapacity(const AsyncSession& session)
{
    const uint32_t capacity = session.tmpBufSize / sizeof(UrmaGatherSimtWqe);
    return capacity < kUrmaGatherSimtWarps ? capacity : kUrmaGatherSimtWarps;
}

AICORE inline void StageUrmaGatherAddressWqe(
    __ubuf__ UrmaGatherSimtWqe& wqe, const UrmaGatherSqeGroup& group, uint64_t remoteAddress, uint32_t bbSequence,
    uint32_t jetty, uint32_t flags, const uint64_t* addrs = nullptr, const uint32_t* lengths = nullptr)
{
    wqe.remoteAddress = remoteAddress;
    if (addrs != nullptr) {
        for (uint32_t i = 0U; i < group.segmentCount; ++i) {
            wqe.addrs[i] = addrs[i];
            wqe.lengths[i] = lengths[i];
        }
    }
    wqe.bbSequence = bbSequence;
    wqe.jetty = static_cast<uint16_t>(jetty);
    wqe.segments = static_cast<uint8_t>(group.segmentCount);
    wqe.flags = static_cast<uint8_t>(flags);
}

#if defined(PTO_URMA_GATHER_SIMT_AVAILABLE)
__simt_callee__ AICORE PTO_INLINE void StoreUrmaGatherSimtSqWord(__gm__ uint64_t* address, uint64_t value)
{
    __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(address, value);
}

__simt_callee__ AICORE PTO_INLINE uint32_t
UrmaGatherSimtTargetRow(uint32_t layout, uint32_t peer, uint32_t jettyIndex, uint32_t rankCount, uint32_t rowsPerPeer)
{
    return layout == static_cast<uint32_t>(UrmaLayout::SHARED_POOL) ? jettyIndex * rankCount + peer :
                                                                      peer * rowsPerPeer + jettyIndex;
}

__simt_callee__ AICORE PTO_INLINE uint64_t BuildUrmaGatherSimtWqeWord(
    __ubuf__ const UrmaGatherSimtWqe& wqe, __gm__ const UrmaMemInfo* remoteMem, uint32_t wordIndex,
    uint32_t workQueueDepth)
{
    uint64_t wordValue = 0U;
    if (wordIndex < kUrmaSqeWordCount) {
        if (wordIndex == kUrmaSqeWord0Idx) {
            wordValue = PTO_URMA_SQE_WORD0(
                PTO_URMA_SQE_WORD0_STATIC(
                    remoteMem->tokenValueValid ? 1U : 0U, remoteMem->rmtJettyType, remoteMem->targetHint),
                wqe.bbSequence & (workQueueDepth - 1U), wqe.flags, PTO_URMA_SQE_OWNER(wqe.bbSequence, workQueueDepth),
                static_cast<uint32_t>(UrmaOpcode::WRITE));
        } else if (wordIndex == kUrmaSqeWord1Idx) {
            wordValue = PTO_URMA_SQE_WORD1(remoteMem->tpn, wqe.segments, remoteMem->tid);
        } else if (wordIndex == kUrmaSqeEidLowWordIdx || wordIndex == kUrmaSqeEidHighWordIdx) {
            __gm__ const uint64_t* remoteEid = reinterpret_cast<__gm__ const uint64_t*>(remoteMem->eidAddr);
            wordValue = remoteEid[wordIndex - kUrmaSqeEidLowWordIdx];
        } else if (wordIndex == kUrmaSqeTokenValueWordIdx) {
            wordValue = PTO_URMA_SQE_WORD4(remoteMem->rmtTokenValue);
        } else {
            wordValue = wqe.remoteAddress;
        }
    } else {
        const uint32_t sgeWordIndex = wordIndex - kUrmaSqeWordCount;
        const uint32_t sourceSegmentOffset = sgeWordIndex >> 1U;
        if (sourceSegmentOffset < wqe.segments) {
            wordValue = (sgeWordIndex & 1U) == 0U ?
                            PTO_URMA_SGE_WORD0(wqe.lengths[sourceSegmentOffset], remoteMem->localTokenId) :
                            wqe.addrs[sourceSegmentOffset];
        }
    }
    return wordValue;
}

AICORE __simt_vf__ LAUNCH_BOUND(kUrmaGatherSimtMaxThreads) PTO_INLINE
    void FillUrmaGatherAddressWave(__ubuf__ const UrmaGatherSimtWqe* wave, __gm__ const UrmaInfo* info, uint32_t peer)
{
    const uint32_t lane = threadIdx.x;
    const __ubuf__ auto& wqe = wave[threadIdx.y];
    const uint32_t bbCount =
        (kUrmaSqeSizeBytes + wqe.segments * kUrmaSgeSizeBytes + kUrmaBbSizeBytes - 1U) / kUrmaBbSizeBytes;
    if (lane >= bbCount * kUrmaWordsPerBb) {
        return;
    }

    const uint32_t layout = static_cast<uint32_t>(info->layout);
    const uint32_t row = info->layout == UrmaLayout::SHARED_POOL ? wqe.jetty : peer * info->rowsPerPeer + wqe.jetty;
    const auto* sq = reinterpret_cast<__gm__ const UrmaWQCtx*>(info->sqPtr) + row;
    const uint32_t targetRow = UrmaGatherSimtTargetRow(layout, peer, wqe.jetty, info->rankCount, info->rowsPerPeer);
    const auto* remote = reinterpret_cast<__gm__ const UrmaMemInfo*>(info->memPtr) + targetRow;
    const uint64_t word = BuildUrmaGatherSimtWqeWord(wqe, remote, lane, sq->depth);
    const uint32_t ringWords = sq->depth * kUrmaWordsPerBb;
    const uint32_t wordIndex = (wqe.bbSequence * kUrmaWordsPerBb + lane) & (ringWords - 1U);
    StoreUrmaGatherSimtSqWord(reinterpret_cast<__gm__ uint64_t*>(sq->bufAddr) + wordIndex, word);
}

AICORE inline void LaunchUrmaGatherAddressWave(
    __ubuf__ const UrmaGatherSimtWqe* wave, __gm__ const UrmaInfo* info, uint32_t peer, uint32_t& count,
    uint32_t syncId)
{
    if (count == 0U) {
        return;
    }
    set_flag(PIPE_S, PIPE_V, syncId);
    wait_flag(PIPE_S, PIPE_V, syncId);
    cce::async_invoke<FillUrmaGatherAddressWave>(cce::dim3{kUrmaGatherSimtWarpSize, count}, wave, info, peer);
    set_flag(PIPE_V, PIPE_S, syncId);
    wait_flag(PIPE_V, PIPE_S, syncId);
    count = 0U;
}
#else
// Non-SIMT builds still parse calls in discarded template branches.
AICORE inline void LaunchUrmaGatherAddressWave(
    __ubuf__ const UrmaGatherSimtWqe* wave, __gm__ const UrmaInfo* info, uint32_t peer, uint32_t& count,
    uint32_t syncId);
#endif // PTO_URMA_GATHER_SIMT_AVAILABLE

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto
#endif
#endif
