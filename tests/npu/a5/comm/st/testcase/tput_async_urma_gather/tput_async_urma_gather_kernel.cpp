/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <algorithm>
#include <iostream>
#include <vector>
#include <pto/pto-inst.hpp>

#include "../common.hpp"
#include "pto/common/pto_tile.hpp"
#include "tput_async_urma_gather_kernel.h"
#ifdef PTO_URMA_SUPPORTED
#include "pto/comm/async/urma/urma_async_intrin.hpp"

using UrmaGatherScratchTile = pto::Tile<pto::TileType::Vec, uint8_t, 1, sizeof(pto::comm::urma::UrmaGatherSimtScratch)>;
#endif

#if defined(PTO_URMA_GATHER_FORCE_SIMT)
constexpr bool kTestGatherSimt = true;
#else
constexpr bool kTestGatherSimt = false;
#endif

// ============================================================================
// TPUT_ASYNC gather via URMA — device kernels.
// ============================================================================

// One remote address. Each public TPUT_ASYNC call carries one of these.
struct GatherPutTarget {
    __gm__ uint8_t* addr;
    uint32_t segCount;
    uint32_t peer;
};
static_assert(sizeof(GatherPutTarget) == 16U, "gather PUT target layout");

#ifdef PTO_URMA_SUPPORTED
__global__ AICORE void TPutAsyncUrmaRawGatherCompileKernel(
    __gm__ uint8_t* dst, __gm__ const pto::comm::GatherSegment* segs, uint32_t segCount, uint32_t peer,
    __gm__ uint8_t* urmaWorkspace)
{
    UrmaGatherScratchTile scratchTile;
    TASSIGN(scratchTile, 0x0);
    pto::comm::AsyncSession session;
    if (pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(urmaWorkspace, scratchTile, session)) {
        auto event = pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(dst, segs, segCount, session, peer);
        (void)event.Wait(session);
    }
}

// One public TPUT_ASYNC per remote address. Earlier OneCqe/Final events are waited here so the
// returned event is the last one the caller waits. NoCqe events stay unwaited.
AICORE pto::comm::AsyncEvent SubmitGatherTargets(
    __gm__ const GatherPutTarget* targets, uint32_t targetCount, __gm__ const pto::comm::GatherSegment* segments,
    uint32_t /*segmentCount*/, const pto::comm::AsyncSession& session)
{
    if (targetCount == 0U) {
        return pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(nullptr, nullptr, 0U, session, 0U);
    }
    const bool waitEarlier = session.cfg.urma.cqePolicy != pto::comm::urma::UrmaCqePolicy::NoCqe;
    pto::comm::AsyncEvent event{};
    uint32_t cursor = 0U;
    for (uint32_t index = 0U; index < targetCount; ++index) {
        event = pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(
            targets[index].addr, segments + cursor, targets[index].segCount, session, targets[index].peer);
        if (event.postFailed) {
            return event;
        }
        cursor += targets[index].segCount;
        if (waitEarlier && index + 1U < targetCount && !event.Wait(session)) {
            return pto::comm::AsyncEvent::Failed(pto::comm::DmaEngine::URMA);
        }
    }
    return event;
}

#endif

constexpr size_t kGatherHiddenBytes = 64U;
constexpr size_t kGatherWeightBytes = 32U;
constexpr size_t kGatherPayloadBytes = kGatherHiddenBytes + kGatherWeightBytes;
constexpr size_t kGatherDescriptorOffset = 64U * sizeof(int32_t);
constexpr size_t kGatherMaxRanks = 8U;
constexpr size_t kGatherDestinationOffset = kGatherDescriptorOffset;
constexpr size_t kGatherSourceSegmentOffset = kGatherDestinationOffset + kGatherMaxRanks * 16U;
constexpr size_t kGatherPayloadOffset = kGatherSourceSegmentOffset + 2U * kGatherMaxRanks * 16U;
constexpr size_t kGatherReceiveOffset = kGatherPayloadOffset + kGatherPayloadBytes;
constexpr size_t kGatherWorkspaceBytes = kGatherReceiveOffset + kGatherPayloadBytes;

__global__ AICORE void TPutAsyncUrmaGatherKernel(
    __gm__ uint8_t* localBuffer, int rankCount, int rank, int firstRankId, int rootRank, __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    static_assert(sizeof(GatherPutTarget) == 16U);
    static_assert(sizeof(pto::comm::GatherSegment) == 16U);
    if (rank == rootRank && rankCount <= static_cast<int>(kGatherMaxRanks)) {
        __gm__ int32_t* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
        UrmaGatherScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, scratchTile, session, 3U, kTestGatherSimt)) {
            status[0] = -1;
            pipe_barrier(PIPE_ALL);
            return;
        }

        __gm__ auto* destinations = reinterpret_cast<__gm__ GatherPutTarget*>(localBuffer + kGatherDestinationOffset);
        __gm__ auto* sourceSegments =
            reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kGatherSourceSegmentOffset);
        __gm__ const uint8_t* hidden = localBuffer + kGatherPayloadOffset;
        __gm__ const uint8_t* weight = hidden + kGatherHiddenBytes;
        const uint32_t localPeer = static_cast<uint32_t>(rank - firstRankId);
        uint32_t destinationIndex = 0U;
        for (uint32_t peer = 0U; peer < static_cast<uint32_t>(rankCount); ++peer) {
            if (peer == localPeer) {
                continue;
            }
            const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, peer);
            destinations[destinationIndex].addr = reinterpret_cast<__gm__ uint8_t*>(remoteBase + kGatherReceiveOffset);
            destinations[destinationIndex].segCount = 2U;
            destinations[destinationIndex].peer = peer;
            sourceSegments[2U * destinationIndex].addr = hidden;
            sourceSegments[2U * destinationIndex].length = kGatherHiddenBytes;
            sourceSegments[2U * destinationIndex + 1U].addr = weight;
            sourceSegments[2U * destinationIndex + 1U].length = kGatherWeightBytes;
            ++destinationIndex;
        }
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(destinations), destinationIndex * sizeof(GatherPutTarget));
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments),
            2U * destinationIndex * sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);
        auto event =
            SubmitGatherTargets(destinations, destinationIndex, sourceSegments, 2U * destinationIndex, session);
        status[0] = !event.valid() ? -2 : (!event.Wait(session) ? -3 : 1);
    }
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunPutAsyncUrmaGatherKernel(
    int rankId, int rankCount, int deviceCount, int firstDeviceId, int firstRankId, int rootRank)
{
    UrmaTestContext context;
    if (!context.Setup(
            rankId, rankCount, deviceCount, firstDeviceId, rootRank, kGatherWorkspaceBytes, UrmaLayout::PER_PEER, 1U,
            1U)) {
        return false;
    }

    uint8_t payload[kGatherPayloadBytes]{};
    uint8_t received[kGatherPayloadBytes]{};
    for (size_t byte = 0U; byte < kGatherPayloadBytes; ++byte) {
        payload[byte] = static_cast<uint8_t>(byte + 17U);
        received[byte] = 0xFFU;
    }
    int32_t status = 0;
    aclrtMemcpy(context.devBuf, sizeof(status), &status, sizeof(status), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kGatherPayloadOffset, sizeof(payload), payload, sizeof(payload),
        ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kGatherReceiveOffset, sizeof(received), received, sizeof(received),
        ACL_MEMCPY_HOST_TO_DEVICE);

    CommMpiBarrier();
    TPutAsyncUrmaGatherKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<uint8_t*>(context.devBuf), rankCount, rankId, firstRankId, rootRank,
        reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()));
    const int syncResult = aclrtSynchronizeStream(context.stream);
    CommMpiBarrier();

    aclrtMemcpy(&status, sizeof(status), context.devBuf, sizeof(status), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(
        received, sizeof(received), static_cast<uint8_t*>(context.devBuf) + kGatherReceiveOffset, sizeof(received),
        ACL_MEMCPY_DEVICE_TO_HOST);
    bool success = syncResult == 0;
    if (rankId == rootRank) {
        success = success && status == 1;
    } else {
        success = success && std::memcmp(received, payload, sizeof(payload)) == 0;
    }
    context.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGather(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(rankCount, deviceCount, firstRankId, firstDeviceId, RunPutAsyncUrmaGatherKernel);
}

// Two destinations per peer with different segment counts. The pair lands on
// one queue, so SQE slots are handed out concurrently, and the narrower SQE
// leaves a WQEBB that has to be padded before the next slot starts.
constexpr size_t kMixedDestinationOffset = kGatherDescriptorOffset;
constexpr size_t kMixedSourceSegmentOffset = kMixedDestinationOffset + 2U * kGatherMaxRanks * 16U;
constexpr size_t kMixedPayloadOffset = kMixedSourceSegmentOffset + 3U * kGatherMaxRanks * 16U;
constexpr size_t kMixedReceiveWideOffset = kMixedPayloadOffset + kGatherPayloadBytes;
constexpr size_t kMixedReceiveNarrowOffset = kMixedReceiveWideOffset + kGatherPayloadBytes;
constexpr size_t kMixedWorkspaceBytes = kMixedReceiveNarrowOffset + kGatherHiddenBytes;

__global__ AICORE void TPutAsyncUrmaGatherMixedKernel(
    __gm__ uint8_t* localBuffer, int rankCount, int rank, int firstRankId, int rootRank, __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    if (rank == rootRank && rankCount <= static_cast<int>(kGatherMaxRanks)) {
        __gm__ int32_t* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
        UrmaGatherScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, scratchTile, session, 3U, kTestGatherSimt)) {
            status[0] = -1;
            pipe_barrier(PIPE_ALL);
            return;
        }

        __gm__ auto* destinations = reinterpret_cast<__gm__ GatherPutTarget*>(localBuffer + kMixedDestinationOffset);
        __gm__ auto* sourceSegments =
            reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kMixedSourceSegmentOffset);
        __gm__ const uint8_t* hidden = localBuffer + kMixedPayloadOffset;
        __gm__ const uint8_t* weight = hidden + kGatherHiddenBytes;
        const uint32_t localPeer = static_cast<uint32_t>(rank - firstRankId);
        uint32_t destinationIndex = 0U;
        uint32_t segmentIndex = 0U;
        for (uint32_t peer = 0U; peer < static_cast<uint32_t>(rankCount); ++peer) {
            if (peer == localPeer) {
                continue;
            }
            const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, peer);
            destinations[destinationIndex].addr =
                reinterpret_cast<__gm__ uint8_t*>(remoteBase + kMixedReceiveWideOffset);
            destinations[destinationIndex].segCount = 2U;
            destinations[destinationIndex].peer = peer;
            ++destinationIndex;
            sourceSegments[segmentIndex].addr = hidden;
            sourceSegments[segmentIndex].length = kGatherHiddenBytes;
            ++segmentIndex;
            sourceSegments[segmentIndex].addr = weight;
            sourceSegments[segmentIndex].length = kGatherWeightBytes;
            ++segmentIndex;

            destinations[destinationIndex].addr =
                reinterpret_cast<__gm__ uint8_t*>(remoteBase + kMixedReceiveNarrowOffset);
            destinations[destinationIndex].segCount = 1U;
            destinations[destinationIndex].peer = peer;
            ++destinationIndex;
            sourceSegments[segmentIndex].addr = hidden;
            sourceSegments[segmentIndex].length = kGatherHiddenBytes;
            ++segmentIndex;
        }
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(destinations), destinationIndex * sizeof(GatherPutTarget));
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments), segmentIndex * sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);
        auto event = SubmitGatherTargets(destinations, destinationIndex, sourceSegments, segmentIndex, session);
        status[0] = !event.valid() ? -2 : (!event.Wait(session) ? -3 : 1);
    }
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunPutAsyncUrmaGatherMixedKernel(
    int rankId, int rankCount, int deviceCount, int firstDeviceId, int firstRankId, int rootRank,
    UrmaLayout layout = UrmaLayout::PER_PEER)
{
    UrmaTestContext context;
    if (!context.Setup(rankId, rankCount, deviceCount, firstDeviceId, rootRank, kMixedWorkspaceBytes, layout, 1U, 1U)) {
        return false;
    }

    uint8_t payload[kGatherPayloadBytes]{};
    uint8_t receivedWide[kGatherPayloadBytes]{};
    uint8_t receivedNarrow[kGatherHiddenBytes]{};
    for (size_t byte = 0U; byte < kGatherPayloadBytes; ++byte) {
        payload[byte] = static_cast<uint8_t>(byte + 17U);
        receivedWide[byte] = 0xFFU;
    }
    for (size_t byte = 0U; byte < kGatherHiddenBytes; ++byte) {
        receivedNarrow[byte] = 0xFFU;
    }
    int32_t status = 0;
    aclrtMemcpy(context.devBuf, sizeof(status), &status, sizeof(status), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kMixedPayloadOffset, sizeof(payload), payload, sizeof(payload),
        ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kMixedReceiveWideOffset, sizeof(receivedWide), receivedWide,
        sizeof(receivedWide), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kMixedReceiveNarrowOffset, sizeof(receivedNarrow), receivedNarrow,
        sizeof(receivedNarrow), ACL_MEMCPY_HOST_TO_DEVICE);

    CommMpiBarrier();
    TPutAsyncUrmaGatherMixedKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<uint8_t*>(context.devBuf), rankCount, rankId, firstRankId, rootRank,
        reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()));
    const int syncResult = aclrtSynchronizeStream(context.stream);
    CommMpiBarrier();

    aclrtMemcpy(&status, sizeof(status), context.devBuf, sizeof(status), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(
        receivedWide, sizeof(receivedWide), static_cast<uint8_t*>(context.devBuf) + kMixedReceiveWideOffset,
        sizeof(receivedWide), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(
        receivedNarrow, sizeof(receivedNarrow), static_cast<uint8_t*>(context.devBuf) + kMixedReceiveNarrowOffset,
        sizeof(receivedNarrow), ACL_MEMCPY_DEVICE_TO_HOST);
    bool success = syncResult == 0;
    if (rankId == rootRank) {
        success = success && status == 1;
    } else {
        success = success && std::memcmp(receivedWide, payload, sizeof(receivedWide)) == 0 &&
                  std::memcmp(receivedNarrow, payload, sizeof(receivedNarrow)) == 0;
    }
    context.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGatherMixed(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherMixedKernel(rankId, ranks, devices, firstDevice, firstRank, root);
        });
}

bool RunPutAsyncUrmaGatherSharedPoolMixed(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherMixedKernel(
                rankId, ranks, devices, firstDevice, firstRank, root, UrmaLayout::SHARED_POOL);
        });
}

// ============================================================================
// Shaped gather: destinations-per-peer and segments-per-destination are kernel
// parameters, so one device path covers the single-queue (inline event),
// full-SGE, and multi-queue shapes.
// ============================================================================
constexpr uint32_t kShapedMaxDestPerPeer = 64U;
constexpr uint32_t kShapedMaxSimtSegPerDest = 12U;
constexpr uint32_t kShapedMaxSegPerDest = 48U;
constexpr uint32_t kShapedSegBytes = 32U;
constexpr size_t kShapedPayloadBytes = kShapedMaxSegPerDest * kShapedSegBytes;
constexpr size_t kShapedDestinationOffset = kGatherDescriptorOffset;
constexpr size_t kShapedSourceSegmentOffset = kShapedDestinationOffset + kGatherMaxRanks * kShapedMaxDestPerPeer * 16U;
constexpr size_t kShapedPayloadOffset =
    kShapedSourceSegmentOffset + kGatherMaxRanks * kShapedMaxDestPerPeer * kShapedMaxSegPerDest * 16U;
constexpr size_t kShapedReceiveOffset = kShapedPayloadOffset + kShapedPayloadBytes;
constexpr size_t kShapedWorkspaceBytes = kShapedReceiveOffset + kShapedMaxDestPerPeer * kShapedPayloadBytes;

__global__ AICORE void TPutAsyncUrmaGatherShapedKernel(
    __gm__ uint8_t* localBuffer, int rankCount, int rank, int firstRankId, int rootRank, uint32_t destPerPeer,
    uint32_t segPerDest, __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    static_assert(kShapedMaxSimtSegPerDest == pto::comm::urma::kUrmaMaxSgesPerSqe);
    if (rank == rootRank && rankCount <= static_cast<int>(kGatherMaxRanks) && destPerPeer <= kShapedMaxDestPerPeer &&
        segPerDest <= kShapedMaxSegPerDest) {
        __gm__ int32_t* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
        UrmaGatherScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, scratchTile, session, 3U, kTestGatherSimt)) {
            status[0] = -1;
            pipe_barrier(PIPE_ALL);
            return;
        }

        __gm__ auto* destinations = reinterpret_cast<__gm__ GatherPutTarget*>(localBuffer + kShapedDestinationOffset);
        __gm__ auto* sourceSegments =
            reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kShapedSourceSegmentOffset);
        __gm__ const uint8_t* payload = localBuffer + kShapedPayloadOffset;
        const uint32_t localPeer = static_cast<uint32_t>(rank - firstRankId);
        const uint64_t destinationBytes = static_cast<uint64_t>(segPerDest) * kShapedSegBytes;
        uint32_t destinationIndex = 0U;
        uint32_t segmentIndex = 0U;
        for (uint32_t peer = 0U; peer < static_cast<uint32_t>(rankCount); ++peer) {
            if (peer == localPeer) {
                continue;
            }
            const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, peer);
            for (uint32_t slot = 0U; slot < destPerPeer; ++slot) {
                destinations[destinationIndex].addr =
                    reinterpret_cast<__gm__ uint8_t*>(remoteBase + kShapedReceiveOffset + slot * destinationBytes);
                destinations[destinationIndex].segCount = segPerDest;
                destinations[destinationIndex].peer = peer;
                ++destinationIndex;
                for (uint32_t segment = 0U; segment < segPerDest; ++segment) {
                    sourceSegments[segmentIndex].addr = payload + segment * kShapedSegBytes;
                    sourceSegments[segmentIndex].length = kShapedSegBytes;
                    ++segmentIndex;
                }
            }
        }
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(destinations), destinationIndex * sizeof(GatherPutTarget));
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments), segmentIndex * sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);
        auto event = SubmitGatherTargets(destinations, destinationIndex, sourceSegments, segmentIndex, session);
        status[0] = !event.valid() ? -2 : (!event.Wait(session) ? -3 : 1);
    }
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunPutAsyncUrmaGatherShapedKernel(
    int rankId, int rankCount, int deviceCount, int firstDeviceId, int firstRankId, int rootRank, uint32_t destPerPeer,
    uint32_t segPerDest, uint32_t jettiesPerCore, UrmaLayout layout = UrmaLayout::PER_PEER)
{
    UrmaTestContext context;
    if (!context.Setup(
            rankId, rankCount, deviceCount, firstDeviceId, rootRank, kShapedWorkspaceBytes, layout, 1U,
            jettiesPerCore)) {
        return false;
    }

    const size_t destinationBytes = static_cast<size_t>(segPerDest) * kShapedSegBytes;
    uint8_t payload[kShapedPayloadBytes]{};
    uint8_t received[kShapedMaxDestPerPeer * kShapedPayloadBytes]{};
    for (size_t byte = 0U; byte < sizeof(payload); ++byte) {
        payload[byte] = static_cast<uint8_t>(byte + 17U);
    }
    for (size_t byte = 0U; byte < sizeof(received); ++byte) {
        received[byte] = 0xFFU;
    }
    int32_t status = 0;
    aclrtMemcpy(context.devBuf, sizeof(status), &status, sizeof(status), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kShapedPayloadOffset, sizeof(payload), payload, sizeof(payload),
        ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kShapedReceiveOffset, sizeof(received), received, sizeof(received),
        ACL_MEMCPY_HOST_TO_DEVICE);

    CommMpiBarrier();
    TPutAsyncUrmaGatherShapedKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<uint8_t*>(context.devBuf), rankCount, rankId, firstRankId, rootRank, destPerPeer, segPerDest,
        reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()));
    const int syncResult = aclrtSynchronizeStream(context.stream);
    CommMpiBarrier();

    aclrtMemcpy(&status, sizeof(status), context.devBuf, sizeof(status), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(
        received, sizeof(received), static_cast<uint8_t*>(context.devBuf) + kShapedReceiveOffset, sizeof(received),
        ACL_MEMCPY_DEVICE_TO_HOST);
    bool success = syncResult == 0;
    if (rankId == rootRank) {
        success = success && status == 1;
    } else {
        for (uint32_t slot = 0U; slot < destPerPeer; ++slot) {
            success = success && std::memcmp(received + slot * destinationBytes, payload, destinationBytes) == 0;
        }
    }
    if (!success) {
        std::cerr << "Rank " << rankId << " shaped gather failed: status=" << status << " syncRet=" << syncResult
                  << " destPerPeer=" << destPerPeer << " segPerDest=" << segPerDest << std::endl;
    }
    context.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGatherSharedPool(
    int rankCount, int deviceCount, int firstRankId, int firstDeviceId, uint32_t destPerPeer, uint32_t segPerDest,
    uint32_t jettiesPerCore)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [destPerPeer, segPerDest, jettiesPerCore](
            int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherShapedKernel(
                rankId, ranks, devices, firstDevice, firstRank, root, destPerPeer, segPerDest, jettiesPerCore,
                UrmaLayout::SHARED_POOL);
        });
}

// One destination total: the submission stays on a single queue, so the event
// is the inline handle rather than a completion slot.
bool RunPutAsyncUrmaGatherSinglePeer(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherShapedKernel(rankId, ranks, devices, firstDevice, firstRank, root, 1U, 1U, 1U);
        });
}

// A full 12-SGE WQE: the widest SQE the fast path can emit, and the widest
// fixed slot it can reserve.
bool RunPutAsyncUrmaGatherFullSge(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherShapedKernel(
                rankId, ranks, devices, firstDevice, firstRank, root, 1U, kShapedMaxSimtSegPerDest, 1U);
        });
}

// Twelve destinations on four ranks each become a 12-SGE WQE followed by a
// 1-SGE WQE. Four queues make any destination-vs-SQE ordinal mismatch visible.
bool RunPutAsyncUrmaGatherSimtSplit(
    int rankCount, int deviceCount, int firstRankId, int firstDeviceId, uint32_t segPerDestination, bool sharedPool)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [segPerDestination, sharedPool](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherShapedKernel(
                rankId, ranks, devices, firstDevice, firstRank, root, 4U, segPerDestination, 4U,
                sharedPool ? UrmaLayout::SHARED_POOL : UrmaLayout::PER_PEER);
        });
}

// Four jetties per core with four destinations per peer, so the round-robin
// queue selection spreads one peer's SQEs across every one of its queues.
bool RunPutAsyncUrmaGatherMultiQueue(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherShapedKernel(rankId, ranks, devices, firstDevice, firstRank, root, 4U, 2U, 4U);
        });
}

// A larger 1-SGE batch exercises the 8-lane subgroup fill: each warp emits
// four SQEs at once and every queue wraps through multiple slot claims.
bool RunPutAsyncUrmaGatherLargeBatch(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherShapedKernel(rankId, ranks, devices, firstDevice, firstRank, root, 16U, 1U, 4U);
        });
}

// ============================================================================
// Submit-mode doorbell behavior. Scenario 0 verifies that two DEFER calls
// on separate jetties reach batchSize=2 together. Scenario 1 stages queue 0, then uses
// DEFER_AND_SUBMIT on queue 1 and verifies that both queue heads advance.
// Scenario 2 publishes a queued Final and verifies that the gather batch closes.
// ============================================================================
constexpr size_t kSubmitModeDestinationOffset = kGatherDescriptorOffset;
constexpr size_t kSubmitModeSourceSegmentOffset = kSubmitModeDestinationOffset + 2U * 16U;
constexpr size_t kSubmitModePayloadOffset = kSubmitModeSourceSegmentOffset + 4U * 16U;
constexpr size_t kSubmitModeReceiveOffset = kSubmitModePayloadOffset + 64U;
constexpr size_t kSubmitModeWorkspaceBytes = kSubmitModeReceiveOffset + 64U;

__global__ AICORE void TPutAsyncUrmaGatherSubmitModeKernel(
    __gm__ uint8_t* localBuffer, int rank, int rootRank, uint32_t scenario, __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    if (rank == rootRank) {
        __gm__ int32_t* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
        UrmaGatherScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, scratchTile, session, 3U, kTestGatherSimt)) {
            status[0] = -1;
            pipe_barrier(PIPE_ALL);
            return;
        }
        const uint32_t requiredQueues = scenario == 2U ? 1U : 2U;
        if (session.cfg.urma.qpCount < requiredQueues) {
            status[0] = -2;
            pipe_barrier(PIPE_ALL);
            return;
        }

        constexpr uint32_t kTargetPeer = 1U;
        __gm__ auto* destinations =
            reinterpret_cast<__gm__ GatherPutTarget*>(localBuffer + kSubmitModeDestinationOffset);
        __gm__ auto* sourceSegments =
            reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kSubmitModeSourceSegmentOffset);
        __gm__ const uint8_t* payload = localBuffer + kSubmitModePayloadOffset;
        const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, kTargetPeer);
        for (uint32_t operation = 0U; operation < 2U; ++operation) {
            destinations[operation].addr =
                reinterpret_cast<__gm__ uint8_t*>(remoteBase + kSubmitModeReceiveOffset + operation * 32U);
            destinations[operation].segCount = 2U;
            destinations[operation].peer = kTargetPeer;
            const uint32_t firstSegment = operation * 2U;
            sourceSegments[firstSegment].addr = payload + operation * 32U;
            sourceSegments[firstSegment].length = 16U;
            sourceSegments[firstSegment + 1U].addr = payload + operation * 32U + 16U;
            sourceSegments[firstSegment + 1U].length = 16U;
        }
        pto::comm::urma::DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(destinations), 2U * sizeof(GatherPutTarget));
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments), 4U * sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);

        __gm__ pto::comm::urma::UrmaWQCtx* queue0 =
            pto::comm::urma::detail::GetWqContextAt(session, kTargetPeer, session.qpIdxBase);
        __gm__ pto::comm::urma::UrmaWQCtx* queue1 =
            pto::comm::urma::detail::GetWqContextAt(session, kTargetPeer, session.qpIdxBase + requiredQueues - 1U);
        const uint32_t initialHead0 = ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue0->headAddr), 0);
        const uint32_t initialHead1 = ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue1->headAddr), 0);

        session.cfg.urma.cqePolicy =
            scenario == 2U ? pto::comm::urma::UrmaCqePolicy::Final : pto::comm::urma::UrmaCqePolicy::OneCqe;
        session.batchSize = scenario == 0U ? 2U : UINT32_MAX;
        session.submitMode = pto::comm::AsyncSubmitMode::DEFER;
        pto::comm::AsyncEvent first = SubmitGatherTargets(destinations, 1U, sourceSegments, 2U, session);
        if (!first.valid() || ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue0->headAddr), 0) != initialHead0) {
            status[0] = -3;
            pipe_barrier(PIPE_ALL);
            return;
        }

        if (scenario == 2U) {
            if (!pto::comm::urma::detail::PrepareUrmaContinuousOneCqe(session, kTargetPeer) ||
                session.rt.urma.pendingStateMask != 0U ||
                ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue0->headAddr), 0) == initialHead0 ||
                !first.Wait(session)) {
                status[0] = -6;
                pipe_barrier(PIPE_ALL);
                return;
            }
            status[0] = 1;
            pipe_barrier(PIPE_ALL);
            return;
        }

        session.submitMode =
            scenario == 0U ? pto::comm::AsyncSubmitMode::DEFER : pto::comm::AsyncSubmitMode::DEFER_AND_SUBMIT;
        pto::comm::AsyncEvent second = SubmitGatherTargets(destinations + 1U, 1U, sourceSegments + 2U, 2U, session);
        const uint32_t publishedHead0 = ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue0->headAddr), 0);
        const uint32_t publishedHead1 = ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue1->headAddr), 0);
        const bool headsPublished = publishedHead0 != initialHead0 && publishedHead1 != initialHead1;
        if (!second.valid() || !headsPublished) {
            status[0] = -4;
            pipe_barrier(PIPE_ALL);
            return;
        }
        if (!first.Wait(session) || !second.Wait(session)) {
            status[0] = -5;
            pipe_barrier(PIPE_ALL);
            return;
        }
        status[0] = 1;
    }
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunPutAsyncUrmaGatherSubmitModeKernel(
    int rankId, int rankCount, int deviceCount, int firstDeviceId, int firstRankId, int rootRank, uint32_t scenario,
    UrmaLayout layout)
{
    const uint32_t jettiesPerCore = scenario == 2U ? 1U : 2U;
    UrmaTestContext context;
    if (!context.Setup(
            rankId, rankCount, deviceCount, firstDeviceId, rootRank, kSubmitModeWorkspaceBytes, layout, 1U,
            jettiesPerCore)) {
        return false;
    }

    uint8_t payload[64]{};
    uint8_t received[64]{};
    for (size_t byte = 0U; byte < sizeof(payload); ++byte) {
        payload[byte] = static_cast<uint8_t>(byte + 31U);
        received[byte] = 0xFFU;
    }
    int32_t status = 0;
    aclrtMemcpy(context.devBuf, sizeof(status), &status, sizeof(status), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kSubmitModePayloadOffset, sizeof(payload), payload, sizeof(payload),
        ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kSubmitModeReceiveOffset, sizeof(received), received, sizeof(received),
        ACL_MEMCPY_HOST_TO_DEVICE);

    CommMpiBarrier();
    TPutAsyncUrmaGatherSubmitModeKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<uint8_t*>(context.devBuf), rankId, rootRank, scenario,
        reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()));
    const int syncResult = aclrtSynchronizeStream(context.stream);
    CommMpiBarrier();
    aclrtMemcpy(&status, sizeof(status), context.devBuf, sizeof(status), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(
        received, sizeof(received), static_cast<uint8_t*>(context.devBuf) + kSubmitModeReceiveOffset, sizeof(received),
        ACL_MEMCPY_DEVICE_TO_HOST);

    bool success = syncResult == 0;
    if (rankId == rootRank) {
        success = success && status == 1;
    } else if (rankId - firstRankId == 1) {
        const size_t expectedBytes = scenario == 2U ? 32U : sizeof(payload);
        success = success && std::memcmp(received, payload, expectedBytes) == 0;
    }
    if (!success) {
        std::cerr << "Rank " << rankId << " gather submit-mode scenario=" << scenario
                  << " layout=" << static_cast<uint32_t>(layout) << " failed: status=" << status
                  << " syncRet=" << syncResult << std::endl;
    }
    context.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGatherSubmitModes(
    int rankCount, int deviceCount, int firstRankId, int firstDeviceId, bool sharedPool)
{
    bool success = true;
    for (uint32_t scenario = 0U; scenario < 3U; ++scenario) {
        success = RunUrmaTestMpiLaunch(
                      rankCount, deviceCount, firstRankId, firstDeviceId,
                      [=](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
                          return RunPutAsyncUrmaGatherSubmitModeKernel(
                              rankId, ranks, devices, firstDevice, firstRank, root, scenario,
                              sharedPool ? UrmaLayout::SHARED_POOL : UrmaLayout::PER_PEER);
                      }) &&
                  success;
    }
    return success;
}

// ============================================================================
// 256 MiB WQE byte boundary for the public single-target API. Submissions reuse
// the same source and remote ranges to bound the MR footprint.
// ============================================================================
constexpr uint32_t kByteBoundaryDestinationCount = 3U;
constexpr uint32_t kByteBoundaryExactSegments = 2U;
constexpr uint32_t kByteBoundarySplitSegments = 3U;
// Scalar packing uses two BBs for the two-SGE 256 MiB WQE and one BB for
// the one-SGE tail WQE.
constexpr uint32_t kByteBoundaryFullWqeBb = 2U;
constexpr uint32_t kByteBoundaryExactBb = kByteBoundaryDestinationCount * kByteBoundaryFullWqeBb;
constexpr uint32_t kByteBoundarySplitBb = kByteBoundaryDestinationCount * (kByteBoundaryFullWqeBb + 1U);
constexpr uint64_t kByteBoundaryHalfBytes = pto::comm::urma::kUrmaMaxWqeTransferBytes / 2U;
constexpr uint64_t kByteBoundaryTailBytes = 32U;
// WQEBBs the oversized destination may consume: three for the sequential
// builder's 2-SGE plus 1-SGE pair, four for a SIMT fixed-slot pair.
constexpr uint32_t kByteBoundaryMinSplitBbs = 3U * kByteBoundaryDestinationCount;
constexpr uint32_t kByteBoundaryMaxSplitBbs = 4U * kByteBoundaryDestinationCount;
constexpr size_t kByteBoundaryDestinationOffset = kGatherDescriptorOffset;
constexpr size_t kByteBoundarySourceSegmentOffset =
    kByteBoundaryDestinationOffset + kByteBoundaryDestinationCount * 16U;
constexpr size_t kByteBoundaryPayloadOffset =
    kByteBoundarySourceSegmentOffset + kByteBoundaryDestinationCount * kByteBoundarySplitSegments * 16U;
constexpr size_t kByteBoundaryPayloadBytes =
    static_cast<size_t>(pto::comm::urma::kUrmaMaxWqeTransferBytes + kByteBoundaryTailBytes);
constexpr size_t kByteBoundaryReceiveOffset = kByteBoundaryPayloadOffset + kByteBoundaryPayloadBytes;
constexpr size_t kByteBoundaryInvalidReceiveOffset = kByteBoundaryReceiveOffset + kByteBoundaryPayloadBytes;
constexpr size_t kByteBoundaryWorkspaceBytes = kByteBoundaryInvalidReceiveOffset + 64U;

__global__ AICORE void TPutAsyncUrmaGatherByteBoundaryKernel(
    __gm__ uint8_t* localBuffer, int rank, int rootRank, __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    if (rank == rootRank) {
        __gm__ int32_t* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
        UrmaGatherScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, scratchTile, session, 3U, kTestGatherSimt)) {
            status[0] = -1;
            return;
        }
        constexpr uint32_t kTargetPeer = 1U;
        __gm__ auto* destinations =
            reinterpret_cast<__gm__ GatherPutTarget*>(localBuffer + kByteBoundaryDestinationOffset);
        __gm__ auto* sourceSegments =
            reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kByteBoundarySourceSegmentOffset);
        __gm__ uint8_t* payload = localBuffer + kByteBoundaryPayloadOffset;
        const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, kTargetPeer);
        __gm__ pto::comm::urma::UrmaWQCtx* wq =
            pto::comm::urma::detail::GetWqContextAt(session, kTargetPeer, session.qpIdxBase);
        session.cfg.urma.cqePolicy = pto::comm::urma::UrmaCqePolicy::OneCqe;

        for (uint32_t destination = 0U; destination < kByteBoundaryDestinationCount; ++destination) {
            destinations[destination].addr = reinterpret_cast<__gm__ uint8_t*>(remoteBase + kByteBoundaryReceiveOffset);
            destinations[destination].segCount = kByteBoundaryExactSegments;
            destinations[destination].peer = kTargetPeer;
            const uint32_t first = destination * kByteBoundaryExactSegments;
            sourceSegments[first].addr = payload;
            sourceSegments[first].length = kByteBoundaryHalfBytes;
            sourceSegments[first + 1U].addr = payload + kByteBoundaryHalfBytes;
            sourceSegments[first + 1U].length = kByteBoundaryHalfBytes;
        }
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(destinations), kByteBoundaryDestinationCount * sizeof(GatherPutTarget));
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments),
            kByteBoundaryDestinationCount * kByteBoundaryExactSegments * sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);
        const uint32_t exactStartHead = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
        pto::comm::AsyncEvent exact = SubmitGatherTargets(
            destinations, kByteBoundaryDestinationCount, sourceSegments,
            kByteBoundaryDestinationCount * kByteBoundaryExactSegments, session);
        const uint32_t exactEndHead = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
        status[1] = static_cast<int32_t>(exactEndHead - exactStartHead);
        if (!exact.valid()) {
            status[0] = -2;
            return;
        }
        if (!exact.Wait(session)) {
            status[0] = -21;
            return;
        }
        if (exactEndHead - exactStartHead != kByteBoundaryExactBb) {
            status[0] = -22;
            return;
        }

        for (uint32_t destination = 0U; destination < kByteBoundaryDestinationCount; ++destination) {
            destinations[destination].segCount = kByteBoundarySplitSegments;
            const uint32_t first = destination * kByteBoundarySplitSegments;
            sourceSegments[first].addr = payload;
            sourceSegments[first].length = kByteBoundaryHalfBytes;
            sourceSegments[first + 1U].addr = payload + kByteBoundaryHalfBytes;
            sourceSegments[first + 1U].length = kByteBoundaryHalfBytes;
            sourceSegments[first + 2U].addr = payload + pto::comm::urma::kUrmaMaxWqeTransferBytes;
            sourceSegments[first + 2U].length = kByteBoundaryTailBytes;
        }
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(destinations), kByteBoundaryDestinationCount * sizeof(GatherPutTarget));
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments),
            kByteBoundaryDestinationCount * kByteBoundarySplitSegments * sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);
        const uint32_t splitStartHead = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
        pto::comm::AsyncEvent split = SubmitGatherTargets(
            destinations, kByteBoundaryDestinationCount, sourceSegments,
            kByteBoundaryDestinationCount * kByteBoundarySplitSegments, session);
        const uint32_t splitEndHead = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
        status[2] = static_cast<int32_t>(splitEndHead - splitStartHead);
        if (!split.valid()) {
            status[0] = -3;
            return;
        }
        if (!split.Wait(session)) {
            status[0] = -31;
            return;
        }
        // The two builders pack this split differently: the sequential one emits
        // a 2-SGE SQE plus a 1-SGE SQE for three WQEBBs per destination, while
        // SIMT fills fixed-size slots and takes four. Routing decides which one
        // runs, so bound the count instead of pinning it and leave the real
        // contract to the receive-side byte checks.
        const uint32_t splitBbs = splitEndHead - splitStartHead;
        if (splitBbs < kByteBoundaryMinSplitBbs || splitBbs > kByteBoundaryMaxSplitBbs) {
            status[0] = -32;
            return;
        }

        payload[kByteBoundaryPayloadBytes - 1U] = 0x7BU;
        sourceSegments[0].addr = payload;
        sourceSegments[0].length = static_cast<uint32_t>(kByteBoundaryPayloadBytes);
        pto::comm::urma::DcciCachelines(payload + kByteBoundaryPayloadBytes - 1U, 1U);
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments), sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);
        auto oversized = pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(
            destinations[0].addr, sourceSegments, 1U, session, kTargetPeer);
        if (!oversized.Wait(session) ||
            ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0) != splitEndHead + 2U) {
            status[0] = -33;
            return;
        }

        for (uint32_t destination = 0U; destination < kByteBoundaryDestinationCount; ++destination) {
            destinations[destination].addr =
                reinterpret_cast<__gm__ uint8_t*>(remoteBase + kByteBoundaryInvalidReceiveOffset);
            destinations[destination].segCount = 1U;
            sourceSegments[destination].addr = payload;
            sourceSegments[destination].length = pto::comm::urma::kUrmaMaxWqeTransferBytes + 1U;
        }
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(destinations), kByteBoundaryDestinationCount * sizeof(GatherPutTarget));
        pto::comm::urma::DcciCachelines(
            reinterpret_cast<__gm__ uint8_t*>(sourceSegments),
            kByteBoundaryDestinationCount * sizeof(pto::comm::GatherSegment));
        dsb(DSB_DDR);
        const uint32_t invalidStartHead = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
        pto::comm::AsyncEvent invalid = SubmitGatherTargets(
            destinations, kByteBoundaryDestinationCount, sourceSegments, kByteBoundaryDestinationCount, session);
        if (invalid.valid() || ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0) != invalidStartHead) {
            status[0] = -4;
            return;
        }
        status[0] = 1;
    }
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunPutAsyncUrmaGatherByteBoundaryKernel(
    int rankId, int rankCount, int deviceCount, int firstDeviceId, int firstRankId, int rootRank)
{
    UrmaTestContext context;
    if (!context.Setup(
            rankId, rankCount, deviceCount, firstDeviceId, rootRank, kByteBoundaryWorkspaceBytes, UrmaLayout::PER_PEER,
            1U, 1U)) {
        return false;
    }

    bool setupOk = aclrtMemset(
                       static_cast<uint8_t*>(context.devBuf) + kByteBoundaryPayloadOffset, kByteBoundaryPayloadBytes,
                       0x5A, kByteBoundaryPayloadBytes) == ACL_SUCCESS &&
                   aclrtMemset(
                       static_cast<uint8_t*>(context.devBuf) + kByteBoundaryReceiveOffset,
                       kByteBoundaryPayloadBytes + 64U, 0xA5, kByteBoundaryPayloadBytes + 64U) == ACL_SUCCESS;
    int32_t status[3]{};
    setupOk =
        setupOk &&
        aclrtMemcpy(context.devBuf, sizeof(status), status, sizeof(status), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;

    CommMpiBarrier();
    if (setupOk) {
        TPutAsyncUrmaGatherByteBoundaryKernel<<<1, nullptr, context.stream>>>(
            reinterpret_cast<uint8_t*>(context.devBuf), rankId, rootRank,
            reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()));
    }
    const int syncResult = setupOk ? aclrtSynchronizeStream(context.stream) : -1;
    CommMpiBarrier();
    aclrtMemcpy(status, sizeof(status), context.devBuf, sizeof(status), ACL_MEMCPY_DEVICE_TO_HOST);

    bool success = setupOk && syncResult == 0;
    if (rankId == rootRank) {
        success = success && status[0] == 1 && status[1] == static_cast<int32_t>(kByteBoundaryExactBb) &&
                  status[2] >= static_cast<int32_t>(kByteBoundaryMinSplitBbs) &&
                  status[2] <= static_cast<int32_t>(kByteBoundaryMaxSplitBbs);
    } else if (rankId - firstRankId == 1) {
        constexpr size_t kSampleCount = 5U;
        const size_t offsets[kSampleCount] = {
            0U, static_cast<size_t>(kByteBoundaryHalfBytes - 1U),
            static_cast<size_t>(pto::comm::urma::kUrmaMaxWqeTransferBytes - 1U),
            static_cast<size_t>(pto::comm::urma::kUrmaMaxWqeTransferBytes), kByteBoundaryPayloadBytes - 1U};
        for (size_t sample = 0U; success && sample < kSampleCount; ++sample) {
            uint8_t value = 0U;
            success = aclrtMemcpy(
                          &value, sizeof(value),
                          static_cast<uint8_t*>(context.devBuf) + kByteBoundaryReceiveOffset + offsets[sample],
                          sizeof(value), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                      value == (offsets[sample] == kByteBoundaryPayloadBytes - 1U ? 0x7BU : 0x5AU);
        }
        uint8_t invalidValue = 0U;
        success = success &&
                  aclrtMemcpy(
                      &invalidValue, sizeof(invalidValue),
                      static_cast<uint8_t*>(context.devBuf) + kByteBoundaryInvalidReceiveOffset, sizeof(invalidValue),
                      ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
                  invalidValue == 0xA5U;
    }
    if (!success) {
        std::cerr << "Rank " << rankId << " gather 256MiB boundary failed: status=" << status[0]
                  << " exactBb=" << status[1] << " splitBb=" << status[2] << " syncRet=" << syncResult << std::endl;
    }
    context.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGatherByteBoundary(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherByteBoundaryKernel(rankId, ranks, devices, firstDevice, firstRank, root);
        });
}

// ============================================================================
// One public TPUT_ASYNC, one remote address. Descriptors are prepared before
// timing. Wait runs after the stop timestamp.
// ============================================================================

constexpr uint32_t kPerfWarmup = 3U;
constexpr uint32_t kPerfSamples = 20U;
constexpr uint32_t kPerfMaxSegments = 512U;
constexpr size_t kPerfPayloadBytes = kPerfMaxSegments * kShapedSegBytes;
constexpr size_t kPerfSegmentOffset = kGatherDescriptorOffset;
constexpr size_t kPerfPayloadOffset = kPerfSegmentOffset + kPerfMaxSegments * 16U;
constexpr size_t kPerfReceiveOffset = kPerfPayloadOffset + kPerfPayloadBytes;
constexpr size_t kPerfMetricsOffset = kPerfReceiveOffset + kPerfPayloadBytes;
constexpr size_t kPerfWorkspaceBytes = kPerfMetricsOffset + 2U * kPerfSamples * sizeof(uint64_t);

__global__ AICORE void TPutAsyncUrmaGatherPerfKernel(
    __gm__ uint8_t* localBuffer, int rankCount, int rank, int firstRankId, uint32_t segCount, bool useScratch,
    bool finalPolicy, bool useSimt, uint32_t syncId, __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    auto* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
    auto* metrics = reinterpret_cast<__gm__ uint64_t*>(localBuffer + kPerfMetricsOffset);
    UrmaGatherScratchTile scratchTile;
    TASSIGN(scratchTile, 0U);
    pto::comm::AsyncSession session;
    const bool sessionOk = useScratch ?
                               pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                                   urmaWorkspace, scratchTile, session, syncId, useSimt) :
                               pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(urmaWorkspace, session, syncId);
    if (!sessionOk) {
        status[0] = -1;
        pipe_barrier(PIPE_ALL);
        return;
    }

    if (finalPolicy) {
        session.cfg.urma.cqePolicy = pto::comm::urma::UrmaCqePolicy::Final;
    }
    auto* sourceSegments = reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kPerfSegmentOffset);
    const uint32_t localPeer = static_cast<uint32_t>(rank - firstRankId);
    const uint32_t peer = (localPeer + 1U) % static_cast<uint32_t>(rankCount);
    const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, peer);
    auto* destination = reinterpret_cast<__gm__ uint8_t*>(remoteBase + kPerfReceiveOffset);
    for (uint32_t segment = 0U; segment < segCount; ++segment) {
        sourceSegments[segment].addr = localBuffer + kPerfPayloadOffset + segment * kShapedSegBytes;
        sourceSegments[segment].length = kShapedSegBytes;
    }
    pto::comm::urma::DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(sourceSegments), segCount * 16U);
    dsb(DSB_DDR);

    for (uint32_t iteration = 0U; iteration < kPerfWarmup + kPerfSamples; ++iteration) {
        const uint64_t start = pto::comm::urma::detail::UrmaReadSystemCycle();
        const auto event =
            pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(destination, sourceSegments, segCount, session, peer);
        const uint64_t posted = pto::comm::urma::detail::UrmaReadSystemCycle();
        if (!event.valid() || !event.Wait(session)) {
            status[0] = -2;
            pipe_barrier(PIPE_ALL);
            return;
        }
        const uint64_t completed = pto::comm::urma::detail::UrmaReadSystemCycle();
        if (iteration >= kPerfWarmup) {
            const uint32_t sample = iteration - kPerfWarmup;
            metrics[sample] = posted - start;
            metrics[kPerfSamples + sample] = completed - start;
        }
    }
    status[0] = 1;
#endif
    pipe_barrier(PIPE_ALL);
}

uint8_t GatherPerfPayload(uint32_t peer, size_t byte) { return static_cast<uint8_t>((peer * 29U + byte * 13U) % 251U); }

struct GatherPerfCycles {
    uint64_t submitMedian;
    uint64_t submitP90;
    uint64_t endToEndMedian;
};

bool RunPutAsyncUrmaGatherPerfShapes(
    int rank, int rankCount, int deviceCount, int firstDevice, int firstRank, int rootRank, uint32_t jetties)
{
    UrmaTestContext ctx;
    if (!ctx.Setup(
            rank, rankCount, deviceCount, firstDevice, rootRank, kPerfWorkspaceBytes, UrmaLayout::PER_PEER, 1U,
            jetties)) {
        return false;
    }
    const bool useScratch = std::getenv("PTO_URMA_GATHER_PERF_SCALAR") == nullptr;
    const bool finalPolicy = std::getenv("PTO_URMA_GATHER_PERF_FINAL") != nullptr;
    const bool useSimt = useScratch && (kTestGatherSimt || std::getenv("PTO_URMA_GATHER_PERF_SIMT") != nullptr);
    const char* backend = useSimt ? "simt" : useScratch ? "mte3" : "scalar";
    const uint32_t localRank = static_cast<uint32_t>(rank - firstRank);
    const uint32_t sourceRank = (localRank + rankCount - 1U) % rankCount;
    auto* base = static_cast<uint8_t*>(ctx.devBuf);
    std::vector<uint8_t> payload(kPerfPayloadBytes);
    for (size_t byte = 0U; byte < payload.size(); ++byte) {
        payload[byte] = GatherPerfPayload(localRank, byte);
    }
    bool success = aclrtMemcpy(
                       base + kPerfPayloadOffset, payload.size(), payload.data(), payload.size(),
                       ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    // 384 short segments fill exactly one 32-WQE SIMT wave while closing multiple jetties.
    for (uint32_t segCount : {1U, 2U, 6U, 12U, 13U, 24U, 48U, 128U, 384U, 512U}) {
        const size_t bytes = segCount * kShapedSegBytes;
        int32_t status = 0;
        bool ok = aclrtMemcpy(base, sizeof(status), &status, sizeof(status), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
        ok = (aclrtMemset(base + kPerfReceiveOffset, bytes, 0xCD, bytes) == ACL_SUCCESS) && ok;
        CommMpiBarrier();
        TPutAsyncUrmaGatherPerfKernel<<<1, nullptr, ctx.stream>>>(
            base, rankCount, rank, firstRank, segCount, useScratch, finalPolicy, useSimt, 3U,
            reinterpret_cast<uint8_t*>(ctx.urmaMgr.GetWorkspaceAddr()));
        ok = (aclrtSynchronizeStream(ctx.stream) == ACL_SUCCESS) && ok;
        CommMpiBarrier();
        ok = (aclrtMemcpy(&status, sizeof(status), base, sizeof(status), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
              status == 1) &&
             ok;
        std::vector<uint8_t> received(bytes);
        ok = (aclrtMemcpy(received.data(), bytes, base + kPerfReceiveOffset, bytes, ACL_MEMCPY_DEVICE_TO_HOST) ==
              ACL_SUCCESS) &&
             ok;
        for (size_t byte = 0U; byte < bytes && ok; ++byte) {
            ok = received[byte] == GatherPerfPayload(sourceRank, byte);
        }

        std::vector<uint64_t> metrics(2U * kPerfSamples);
        const size_t metricBytes = metrics.size() * sizeof(uint64_t);
        ok = (aclrtMemcpy(
                  metrics.data(), metricBytes, base + kPerfMetricsOffset, metricBytes, ACL_MEMCPY_DEVICE_TO_HOST) ==
              ACL_SUCCESS) &&
             ok;
        GatherPerfCycles local{};
        if (ok) {
            std::sort(metrics.begin(), metrics.begin() + kPerfSamples);
            std::sort(metrics.begin() + kPerfSamples, metrics.end());
            local = {
                metrics[kPerfSamples / 2U], metrics[kPerfSamples * 9U / 10U],
                metrics[kPerfSamples + kPerfSamples / 2U]};
        } else {
            std::cerr << "[GATHER_K_ERROR] backend=" << backend << " rank=" << rank << " jetties=" << jetties
                      << " sge=" << segCount << " status=" << status << std::endl;
        }

        // Collect the samples outside the timing window so only the root prints.
        std::vector<GatherPerfCycles> samples(rankCount);
        const bool collected = CommMpiAllgather(&local, sizeof(local), samples.data(), sizeof(local)) == 0;
        if (collected && rank == rootRank) {
            for (int i = 0; i < rankCount; ++i) {
                const auto& sample = samples[i];
                if (sample.submitMedian == 0U) {
                    continue;
                }
                std::cout << "[GATHER_K] api=TPUT_ASYNC ranks=" << rankCount << " jetties=" << jetties
                          << " sge=" << segCount << " median_cycles=" << sample.submitMedian
                          << " p90_cycles=" << sample.submitP90 << " e2e_median_cycles=" << sample.endToEndMedian
                          << " backend=" << backend << " policy=" << (finalPolicy ? "final" : "one")
                          << " rank=" << firstRank + i << std::endl;
            }
        }
        success = success && ok && collected;
        CommMpiBarrier();
    }
    ctx.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGatherPerfOneSegment(int rankCount, int deviceCount, int firstRank, int firstDevice)
{
    bool success = true;
    for (uint32_t jetties : {1U, 4U}) {
        success = RunUrmaTestMpiLaunch(
                      rankCount, deviceCount, firstRank, firstDevice,
                      [=](int rank, int ranks, int devices, int firstDev, int first, int root) {
                          return RunPutAsyncUrmaGatherPerfShapes(rank, ranks, devices, firstDev, first, root, jetties);
                      }) &&
                  success;
    }
    return success;
}

// ============================================================================
// NoCqe prefix closed by a Final submission.
//
// This is how a pipelined sender drives the queue: the payload rounds ask for
// no completions at all, then one closing round requests a single CQE that
// covers everything staged before it. Only the closing round is waitable.
// ============================================================================
constexpr uint32_t kFinalRoundCount = 3U;
// Every round rewrites one descriptor buffer, which is how a pipelined sender
// actually drives this: the submission must pick up each round's values rather
// than whatever the previous round left in those GM slots.
constexpr size_t kFinalDestinationOffset = kGatherDescriptorOffset;
constexpr size_t kFinalSourceSegmentOffset = kFinalDestinationOffset + kGatherMaxRanks * 16U;
constexpr size_t kFinalPayloadOffset = kFinalSourceSegmentOffset + 2U * kGatherMaxRanks * 16U;
constexpr size_t kFinalReceiveOffset = kFinalPayloadOffset + kGatherPayloadBytes;
constexpr size_t kFinalWorkspaceBytes = kFinalReceiveOffset + kFinalRoundCount * kGatherPayloadBytes;

// policyMode 0 drives the NoCqe prefix plus Final close described above.
// policyMode 1 asks every round for its own completion instead, which reuses
// the same queue stages across rounds without ever leaving a NoCqe prefix open:
// the control that separates "multi-round submission" from "NoCqe policy".
__global__ AICORE void TPutAsyncUrmaGatherNoCqeFinalKernel(
    __gm__ uint8_t* localBuffer, int rankCount, int rank, int firstRankId, int rootRank, uint32_t policyMode,
    __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    if (rank == rootRank && rankCount <= static_cast<int>(kGatherMaxRanks)) {
        __gm__ int32_t* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
        UrmaGatherScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, scratchTile, session, 3U, kTestGatherSimt)) {
            status[0] = -1;
            pipe_barrier(PIPE_ALL);
            return;
        }

        __gm__ const uint8_t* hidden = localBuffer + kFinalPayloadOffset;
        __gm__ const uint8_t* weight = hidden + kGatherHiddenBytes;
        const uint32_t localPeer = static_cast<uint32_t>(rank - firstRankId);

        for (uint32_t round = 0U; round < kFinalRoundCount; ++round) {
            const bool waitableRound = policyMode != 0U || (round + 1U) == kFinalRoundCount;
            if (policyMode == 0U) {
                session.cfg.urma.cqePolicy =
                    waitableRound ? pto::comm::urma::UrmaCqePolicy::Final : pto::comm::urma::UrmaCqePolicy::NoCqe;
            } else {
                session.cfg.urma.cqePolicy = pto::comm::urma::UrmaCqePolicy::OneCqe;
            }

            __gm__ auto* destinations =
                reinterpret_cast<__gm__ GatherPutTarget*>(localBuffer + kFinalDestinationOffset);
            __gm__ auto* sourceSegments =
                reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kFinalSourceSegmentOffset);

            uint32_t destinationIndex = 0U;
            for (uint32_t peer = 0U; peer < static_cast<uint32_t>(rankCount); ++peer) {
                if (peer == localPeer) {
                    continue;
                }
                const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, peer);
                destinations[destinationIndex].addr =
                    reinterpret_cast<__gm__ uint8_t*>(remoteBase + kFinalReceiveOffset + round * kGatherPayloadBytes);
                destinations[destinationIndex].segCount = 2U;
                destinations[destinationIndex].peer = peer;
                sourceSegments[2U * destinationIndex].addr = hidden;
                sourceSegments[2U * destinationIndex].length = kGatherHiddenBytes;
                sourceSegments[2U * destinationIndex + 1U].addr = weight;
                sourceSegments[2U * destinationIndex + 1U].length = kGatherWeightBytes;
                ++destinationIndex;
            }
            pto::comm::urma::DcciCachelines(
                reinterpret_cast<__gm__ uint8_t*>(destinations), destinationIndex * sizeof(GatherPutTarget));
            pto::comm::urma::DcciCachelines(
                reinterpret_cast<__gm__ uint8_t*>(sourceSegments),
                2U * destinationIndex * sizeof(pto::comm::GatherSegment));
            dsb(DSB_DDR);

            auto event =
                SubmitGatherTargets(destinations, destinationIndex, sourceSegments, 2U * destinationIndex, session);
            if (!event.valid()) {
                status[0] = -2;
                break;
            }
            // A NoCqe round has nothing to wait on, so Wait must refuse it;
            // every other round has to report completion.
            const bool waited = event.Wait(session);
            if (waited != waitableRound) {
                status[0] = waitableRound ? -3 : -4;
                break;
            }
            status[0] = (round + 1U) == kFinalRoundCount ? 1 : 0;
        }
    }
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunPutAsyncUrmaGatherNoCqeFinalKernel(
    int rankId, int rankCount, int deviceCount, int firstDeviceId, int firstRankId, int rootRank, uint32_t policyMode,
    UrmaLayout layout = UrmaLayout::PER_PEER, uint32_t jettiesPerCore = 1U)
{
    UrmaTestContext context;
    if (!context.Setup(
            rankId, rankCount, deviceCount, firstDeviceId, rootRank, kFinalWorkspaceBytes, layout, 1U,
            jettiesPerCore)) {
        return false;
    }

    uint8_t payload[kGatherPayloadBytes]{};
    uint8_t received[kFinalRoundCount * kGatherPayloadBytes]{};
    for (size_t byte = 0U; byte < sizeof(payload); ++byte) {
        payload[byte] = static_cast<uint8_t>(byte + 17U);
    }
    for (size_t byte = 0U; byte < sizeof(received); ++byte) {
        received[byte] = 0xFFU;
    }
    int32_t statusBlock[4]{};
    aclrtMemcpy(context.devBuf, sizeof(statusBlock), statusBlock, sizeof(statusBlock), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kFinalPayloadOffset, sizeof(payload), payload, sizeof(payload),
        ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kFinalReceiveOffset, sizeof(received), received, sizeof(received),
        ACL_MEMCPY_HOST_TO_DEVICE);

    CommMpiBarrier();
    TPutAsyncUrmaGatherNoCqeFinalKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<uint8_t*>(context.devBuf), rankCount, rankId, firstRankId, rootRank, policyMode,
        reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()));
    const int syncResult = aclrtSynchronizeStream(context.stream);
    CommMpiBarrier();

    aclrtMemcpy(statusBlock, sizeof(statusBlock), context.devBuf, sizeof(statusBlock), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(
        received, sizeof(received), static_cast<uint8_t*>(context.devBuf) + kFinalReceiveOffset, sizeof(received),
        ACL_MEMCPY_DEVICE_TO_HOST);
    const int32_t status = statusBlock[0];
    bool success = syncResult == 0;
    if (rankId == rootRank) {
        success = success && status == 1;
    } else {
        // The closing round's CQE covers the NoCqe rounds staged before it, so
        // once it lands every round must be visible.
        for (uint32_t round = 0U; round < kFinalRoundCount; ++round) {
            const bool roundOk = std::memcmp(received + round * kGatherPayloadBytes, payload, kGatherPayloadBytes) == 0;
            if (!roundOk) {
                std::cerr << "Rank " << rankId << " NoCqe/Final gather: round " << round << " payload missing"
                          << std::endl;
            }
            success = success && roundOk;
        }
    }
    if (!success) {
        std::cerr << "Rank " << rankId << " multi-round gather (policyMode=" << policyMode
                  << ") failed: status=" << status
                  << " (-2=invalid event, -3=Wait failed, -4=NoCqe Wait succeeded) syncRet=" << syncResult << std::endl;
    }
    context.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGatherNoCqeFinal(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherNoCqeFinalKernel(rankId, ranks, devices, firstDevice, firstRank, root, 0U);
        });
}

bool RunPutAsyncUrmaGatherSharedPoolNoCqeFinal(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherNoCqeFinalKernel(
                rankId, ranks, devices, firstDevice, firstRank, root, 0U, UrmaLayout::SHARED_POOL, 4U);
        });
}

// ============================================================================
// Prefix shapes where the closing Final differs from the prefix it closes.
//
// The rounds above all carry the same small payload, so they never exercise a
// closing submission that carries nothing, nor a prefix far larger than one
// WQE's worth. Both shapes came from tget_async_urma_scatter, which went away
// once scatter GET stopped being an interface.
// ============================================================================
constexpr size_t kPrefixShapeLargeBytes = 4U * 1024U * 1024U;
constexpr size_t kPrefixShapeSmallBytes = 64U;
constexpr uint32_t kPrefixShapeRoundCount = 2U;
constexpr size_t kPrefixShapeDestinationOffset = kGatherDescriptorOffset;
constexpr size_t kPrefixShapeSourceSegmentOffset = kPrefixShapeDestinationOffset + kGatherMaxRanks * 16U;
constexpr size_t kPrefixShapePayloadOffset = kPrefixShapeSourceSegmentOffset + 2U * kGatherMaxRanks * 16U;
constexpr size_t kPrefixShapeReceiveOffset = kPrefixShapePayloadOffset + kPrefixShapeLargeBytes;
constexpr size_t kPrefixShapeWorkspaceBytes =
    kPrefixShapeReceiveOffset + kPrefixShapeRoundCount * kPrefixShapeLargeBytes;

// Bytes each round sends, indexed by shape then round. A zero closes the prefix
// with a submission that describes no destination at all. A table rather than a
// helper because the kernel and the host check both read it, and a function
// would have to be either AICORE or host, not both.
constexpr size_t kPrefixShapeRoundBytes[3][kPrefixShapeRoundCount] = {
    {kPrefixShapeSmallBytes, 0U},
    {kPrefixShapeLargeBytes, kPrefixShapeSmallBytes},
    {kPrefixShapeLargeBytes, 0U},
};

// shapeMode 0: small NoCqe prefix closed by an empty Final.
// shapeMode 1: a large NoCqe prefix closed by a small Final.
// shapeMode 2: a large NoCqe prefix closed by an empty Final.
//
// One destination per round, which is what the retired cases used: the point is
// the prefix/Final shape, not the fan-out.
__global__ AICORE void TPutAsyncUrmaGatherPrefixShapeKernel(
    __gm__ uint8_t* localBuffer, int rankCount, int rank, int firstRankId, int rootRank, uint32_t shapeMode,
    __gm__ uint8_t* urmaWorkspace)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    if (rank == rootRank && rankCount <= static_cast<int>(kGatherMaxRanks)) {
        __gm__ int32_t* status = reinterpret_cast<__gm__ int32_t*>(localBuffer);
        UrmaGatherScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, scratchTile, session, 3U, kTestGatherSimt)) {
            status[0] = -1;
            pipe_barrier(PIPE_ALL);
            return;
        }

        __gm__ const uint8_t* payload = localBuffer + kPrefixShapePayloadOffset;
        const uint32_t localPeer = static_cast<uint32_t>(rank - firstRankId);
        const uint32_t targetPeer = localPeer == 0U ? 1U : 0U;
        const uint64_t remoteBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, targetPeer);

        for (uint32_t round = 0U; round < kPrefixShapeRoundCount; ++round) {
            const bool closing = (round + 1U) == kPrefixShapeRoundCount;
            const size_t bytes = kPrefixShapeRoundBytes[shapeMode][round];
            session.cfg.urma.cqePolicy =
                closing ? pto::comm::urma::UrmaCqePolicy::Final : pto::comm::urma::UrmaCqePolicy::NoCqe;

            __gm__ auto* destinations =
                reinterpret_cast<__gm__ GatherPutTarget*>(localBuffer + kPrefixShapeDestinationOffset);
            __gm__ auto* sourceSegments =
                reinterpret_cast<__gm__ pto::comm::GatherSegment*>(localBuffer + kPrefixShapeSourceSegmentOffset);
            const uint32_t destinationCount = bytes == 0U ? 0U : 1U;
            if (destinationCount != 0U) {
                destinations[0].addr = reinterpret_cast<__gm__ uint8_t*>(
                    remoteBase + kPrefixShapeReceiveOffset + round * kPrefixShapeLargeBytes);
                destinations[0].segCount = 1U;
                destinations[0].peer = targetPeer;
                sourceSegments[0].addr = payload;
                sourceSegments[0].length = bytes;
                pto::comm::urma::DcciCachelines(
                    reinterpret_cast<__gm__ uint8_t*>(destinations), sizeof(GatherPutTarget));
                pto::comm::urma::DcciCachelines(
                    reinterpret_cast<__gm__ uint8_t*>(sourceSegments), sizeof(pto::comm::GatherSegment));
                dsb(DSB_DDR);
            }

            // SubmitGatherTargets closes an empty submission on peer 0, which is
            // this rank itself here, so the empty Final goes straight to
            // TPUT_ASYNC with the peer whose prefix it closes.
            auto event =
                destinationCount == 0U ?
                    pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(nullptr, nullptr, 0U, session, targetPeer) :
                    SubmitGatherTargets(destinations, destinationCount, sourceSegments, destinationCount, session);
            if (!event.valid()) {
                status[0] = -2;
                break;
            }
            // Only the closing Final is waitable; the NoCqe prefix has no
            // completion to observe.
            if (event.Wait(session) != closing) {
                status[0] = closing ? -3 : -4;
                break;
            }
            status[0] = closing ? 1 : 0;
        }
    }
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunPutAsyncUrmaGatherPrefixShapeKernel(
    int rankId, int rankCount, int deviceCount, int firstDeviceId, int firstRankId, int rootRank, uint32_t shapeMode,
    UrmaLayout layout = UrmaLayout::PER_PEER, uint32_t jettiesPerCore = 1U)
{
    UrmaTestContext context;
    if (!context.Setup(
            rankId, rankCount, deviceCount, firstDeviceId, rootRank, kPrefixShapeWorkspaceBytes, layout, 1U,
            jettiesPerCore)) {
        return false;
    }

    // Megabytes, so these stay off the stack.
    std::vector<uint8_t> payload(kPrefixShapeLargeBytes);
    std::vector<uint8_t> received(kPrefixShapeRoundCount * kPrefixShapeLargeBytes, 0xFFU);
    for (size_t byte = 0U; byte < payload.size(); ++byte) {
        payload[byte] = static_cast<uint8_t>(byte + 17U);
    }

    int32_t statusBlock[4]{};
    aclrtMemcpy(context.devBuf, sizeof(statusBlock), statusBlock, sizeof(statusBlock), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kPrefixShapePayloadOffset, payload.size(), payload.data(),
        payload.size(), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(
        static_cast<uint8_t*>(context.devBuf) + kPrefixShapeReceiveOffset, received.size(), received.data(),
        received.size(), ACL_MEMCPY_HOST_TO_DEVICE);

    CommMpiBarrier();
    TPutAsyncUrmaGatherPrefixShapeKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<uint8_t*>(context.devBuf), rankCount, rankId, firstRankId, rootRank, shapeMode,
        reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()));
    const int syncResult = aclrtSynchronizeStream(context.stream);
    CommMpiBarrier();

    aclrtMemcpy(statusBlock, sizeof(statusBlock), context.devBuf, sizeof(statusBlock), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(
        received.data(), received.size(), static_cast<uint8_t*>(context.devBuf) + kPrefixShapeReceiveOffset,
        received.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    const int32_t status = statusBlock[0];
    bool success = syncResult == 0;
    if (rankId == rootRank) {
        success = success && status == 1;
    } else if (static_cast<uint32_t>(rankId - firstRankId) == (rootRank - firstRankId == 0 ? 1U : 0U)) {
        // The closing Final's CQE covers the NoCqe prefix, so once it lands the
        // prefix rounds must be visible. An empty closing round writes nothing.
        for (uint32_t round = 0U; round < kPrefixShapeRoundCount; ++round) {
            const size_t bytes = kPrefixShapeRoundBytes[shapeMode][round];
            if (bytes == 0U) {
                continue;
            }
            const bool roundOk =
                std::memcmp(received.data() + round * kPrefixShapeLargeBytes, payload.data(), bytes) == 0;
            if (!roundOk) {
                std::cerr << "Rank " << rankId << " prefix shape " << shapeMode << ": round " << round
                          << " payload missing" << std::endl;
            }
            success = success && roundOk;
        }
    }
    if (!success) {
        std::cerr << "Rank " << rankId << " gather prefix shape (shapeMode=" << shapeMode
                  << ") failed: status=" << status
                  << " (-2=invalid event, -3=Final Wait failed, -4=NoCqe Wait succeeded) syncRet=" << syncResult
                  << std::endl;
    }
    context.Cleanup();
    return success;
}

bool RunPutAsyncUrmaGatherPrefixShape(
    int rankCount, int deviceCount, int firstRankId, int firstDeviceId, uint32_t shapeMode, bool sharedPool)
{
    const UrmaLayout layout = sharedPool ? UrmaLayout::SHARED_POOL : UrmaLayout::PER_PEER;
    const uint32_t jettiesPerCore = sharedPool ? 4U : 1U;
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [=](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherPrefixShapeKernel(
                rankId, ranks, devices, firstDevice, firstRank, root, shapeMode, layout, jettiesPerCore);
        });
}

// Two ranks keep the whole submission on one queue, so each round's event is
// the inline handle and its ring coordinates are readable from the host.
bool RunPutAsyncUrmaGatherMultiRoundSingleQueue(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherNoCqeFinalKernel(rankId, ranks, devices, firstDevice, firstRank, root, 1U);
        });
}

bool RunPutAsyncUrmaGatherMultiRound(int rankCount, int deviceCount, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [](int rankId, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunPutAsyncUrmaGatherNoCqeFinalKernel(rankId, ranks, devices, firstDevice, firstRank, root, 1U);
        });
}

constexpr uint32_t kQueueBoundaryAivs = 4U;
constexpr uint32_t kQueueBoundaryStride = 64U;
constexpr uint32_t kQueueBoundaryDataBytes = 16U;
constexpr size_t kQueueBoundaryArea = kQueueBoundaryAivs * kQueueBoundaryStride;
constexpr size_t kQueueBoundaryWorkspaceBytes = 4U * kQueueBoundaryArea;

__global__ AICORE void TPutAsyncUrmaGatherQueueBoundaryKernel(
    __gm__ uint8_t* buffer, __gm__ uint8_t* workspace, uint32_t peer, uint32_t aivCount, bool wrap)
{
#ifdef PTO_URMA_SUPPORTED
    const uint32_t aiv = get_block_idx() * get_subblockdim() + get_subblockid();
    if (aiv >= aivCount) {
        return;
    }
    using namespace pto::comm;
    const uint32_t offset = aiv * kQueueBoundaryStride;
    auto* status = reinterpret_cast<__gm__ uint32_t*>(buffer + offset);
    UrmaGatherScratchTile scratch;
    TASSIGN(scratch, 0x0);
    AsyncSession session;
    if (!BuildAsyncSession<DmaEngine::URMA>(workspace, scratch, session, 3U, kTestGatherSimt) ||
        session.qpIdxBase != aiv) {
        *status = 2U;
        return;
    }
    auto* segments = reinterpret_cast<__gm__ GatherSegment*>(buffer + kQueueBoundaryArea + offset);
    auto* payload = buffer + 2U * kQueueBoundaryArea + offset;
    segments[0].addr = payload;
    segments[0].length = kQueueBoundaryDataBytes / 2U;
    segments[1].addr = payload + kQueueBoundaryDataBytes / 2U;
    segments[1].length = kQueueBoundaryDataBytes / 2U;
    urma::DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(segments), 2U * sizeof(GatherSegment));
    dsb(DSB_DDR);
    auto* dst =
        reinterpret_cast<__gm__ uint8_t*>(urma::UrmaPeerMrBaseAddr(workspace, peer) + 3U * kQueueBoundaryArea + offset);
    const auto* wq = urma::detail::GetWqContext(session, peer);
    const uint32_t rounds = wrap ? wq->depth / 2U + 2U : 1U;
    AsyncEvent event;
    for (uint32_t round = 0U; round < rounds; ++round) {
        event = TPUT_ASYNC<DmaEngine::URMA>(dst, segments, 2U, session, peer);
        if (!event.valid() || event.postFailed) {
            *status = 3U;
            return;
        }
    }
    *status = event.Wait(session) && (!wrap || wq->bbProducer > wq->depth) ? 1U : 4U;
#else
    (void)buffer;
    (void)workspace;
    (void)peer;
    (void)aivCount;
    (void)wrap;
#endif
}

bool RunPutAsyncUrmaGatherQueueBoundary(int rankCount, bool sharedPool, bool wrap)
{
    const uint32_t aivCount = wrap ? 1U : kQueueBoundaryAivs;
    const UrmaLayout layout = sharedPool ? UrmaLayout::SHARED_POOL : UrmaLayout::PER_PEER;
    return RunUrmaTestMpiLaunch(
        rankCount, rankCount, 0, 0, [=](int rank, int ranks, int devices, int firstDevice, int firstRank, int root) {
            UrmaTestContext context;
            if (!context.Setup(
                    rank, ranks, devices, firstDevice, root, kQueueBoundaryWorkspaceBytes, layout, aivCount, 1U)) {
                return false;
            }
            std::vector<uint8_t> expected(kQueueBoundaryWorkspaceBytes, 0U);
            for (uint32_t aiv = 0U; aiv < aivCount; ++aiv) {
                const uint32_t offset = aiv * kQueueBoundaryStride;
                for (uint32_t byte = 0U; byte < kQueueBoundaryDataBytes; ++byte) {
                    expected[2U * kQueueBoundaryArea + offset + byte] = static_cast<uint8_t>(17U * aiv + byte + 1U);
                }
            }
            bool success =
                aclrtMemcpy(
                    context.devBuf, expected.size(), expected.data(), expected.size(), ACL_MEMCPY_HOST_TO_DEVICE) == 0;
            const uint32_t peer = static_cast<uint32_t>(root == firstRank ? 1 : 0);
            CommMpiBarrier();
            if (rank == root) {
                TPutAsyncUrmaGatherQueueBoundaryKernel<<<aivCount, nullptr, context.stream>>>(
                    static_cast<uint8_t*>(context.devBuf), static_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()),
                    peer, aivCount, wrap);
                success = aclrtSynchronizeStream(context.stream) == 0 && success;
            }
            CommMpiBarrier();
            std::vector<uint8_t> actual(expected.size());
            success =
                aclrtMemcpy(actual.data(), actual.size(), context.devBuf, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST) ==
                    0 &&
                success;
            for (uint32_t aiv = 0U; aiv < aivCount; ++aiv) {
                const uint32_t offset = aiv * kQueueBoundaryStride;
                if (rank == root) {
                    success = success && actual[offset] == 1U;
                } else if (static_cast<uint32_t>(rank - firstRank) == peer) {
                    auto* received = actual.data() + 3U * kQueueBoundaryArea + offset;
                    const auto* payload = expected.data() + 2U * kQueueBoundaryArea + offset;
                    success = success && std::memcmp(received, payload, kQueueBoundaryStride) == 0;
                }
            }
            if (!success) {
                std::cerr << "Rank " << rank << " gather queue boundary failed, shared=" << sharedPool
                          << " wrap=" << wrap << " status=" << static_cast<unsigned>(actual[0]) << std::endl;
            }
            context.Cleanup();
            return success;
        });
}

constexpr uint32_t kSharedCqMaxAivs = 2U;
constexpr uint32_t kSharedCqMaxJetties = 4U;
constexpr uint32_t kSharedCqStride = 64U;
constexpr uint32_t kSharedCqDataBytes = 16U;
constexpr size_t kSharedCqAreaBytes = kSharedCqMaxAivs * kSharedCqMaxJetties * kSharedCqStride;
constexpr size_t kSharedCqDescriptorOffset = kSharedCqMaxAivs * kSharedCqStride;
constexpr size_t kSharedCqPayloadOffset = kSharedCqDescriptorOffset + kSharedCqAreaBytes;
constexpr size_t kSharedCqReceiveOffset = kSharedCqPayloadOffset + kSharedCqAreaBytes;
constexpr size_t kSharedCqWorkspaceBytes = kSharedCqReceiveOffset + kSharedCqAreaBytes;

__global__ AICORE void TPutAsyncUrmaGatherSharedCqKernel(
    __gm__ uint8_t* buffer, __gm__ uint8_t* workspace, uint32_t peer, uint32_t aivCount, uint32_t jettiesPerCore)
{
#ifdef PTO_URMA_SUPPORTED
    const uint32_t aiv = get_block_idx() * get_subblockdim() + get_subblockid();
    if (aiv >= aivCount) {
        return;
    }
    using namespace pto::comm;
    auto* status = reinterpret_cast<__gm__ uint32_t*>(buffer + aiv * kSharedCqStride);
    st_dev(2U, status, 0);
    UrmaGatherScratchTile scratch;
    TASSIGN(scratch, 0x0);
    AsyncSession session;
    if (!BuildAsyncSession<DmaEngine::URMA>(workspace, scratch, session, 3U, kTestGatherSimt) ||
        session.cfg.urma.shareCq == 0U || session.cfg.urma.qpCount != jettiesPerCore ||
        session.qpIdxBase != aiv * jettiesPerCore) {
        return;
    }

    uint32_t initialHeads[kSharedCqMaxJetties]{};
    AsyncEvent events[kSharedCqMaxJetties];
    for (uint32_t jetty = 0U; jetty < jettiesPerCore; ++jetty) {
        const uint32_t offset = (aiv * kSharedCqMaxJetties + jetty) * kSharedCqStride;
        auto* segments = reinterpret_cast<__gm__ GatherSegment*>(buffer + kSharedCqDescriptorOffset + offset);
        segments[0].addr = buffer + kSharedCqPayloadOffset + offset;
        segments[0].length = kSharedCqDataBytes / 2U;
        segments[1].addr = segments[0].addr + kSharedCqDataBytes / 2U;
        segments[1].length = kSharedCqDataBytes / 2U;
        urma::DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(segments), 2U * sizeof(GatherSegment));
        const auto* wq = urma::detail::GetWqContextAt(session, peer, session.qpIdxBase + jetty);
        initialHeads[jetty] = ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0);
    }
    dsb(DSB_DDR);
    const uint64_t remoteBase = urma::UrmaPeerMrBaseAddr(workspace, peer);
    uint32_t postedEventCount = 0U;
    bool allCompleted = true;
    for (uint32_t jetty = 0U; jetty < jettiesPerCore; ++jetty) {
        const uint32_t offset = (aiv * kSharedCqMaxJetties + jetty) * kSharedCqStride;
        const auto* segments = reinterpret_cast<__gm__ GatherSegment*>(buffer + kSharedCqDescriptorOffset + offset);
        auto* destination = reinterpret_cast<__gm__ uint8_t*>(remoteBase + kSharedCqReceiveOffset + offset);
        events[jetty] = TPUT_ASYNC<DmaEngine::URMA>(destination, segments, 2U, session, peer);
        postedEventCount = jetty + 1U;
        if (!events[jetty].valid() || events[jetty].postFailed) {
            allCompleted = false;
            break;
        }
    }
    for (uint32_t jetty = 0U; jetty < postedEventCount; ++jetty) {
        const bool completed = events[jetty].Wait(session) && events[jetty].Test(session);
        allCompleted = completed && allCompleted;
        const auto* wq = urma::detail::GetWqContextAt(session, peer, session.qpIdxBase + jetty);
        if (ld_dev(reinterpret_cast<__gm__ uint32_t*>(wq->headAddr), 0) == initialHeads[jetty]) {
            allCompleted = false;
        }
    }
    if (!allCompleted) {
        return;
    }
    st_dev(1U, status, 0);
    dsb(DSB_DDR);
#else
    (void)buffer;
    (void)workspace;
    (void)peer;
    (void)aivCount;
    (void)jettiesPerCore;
#endif
}

bool RunPutAsyncUrmaGatherSharedCq(
    int rankCount, int deviceCount, int firstRankId, int firstDeviceId, uint32_t aivCount, uint32_t jettiesPerCore)
{
    if (aivCount == 0U || aivCount > kSharedCqMaxAivs || jettiesPerCore == 0U || jettiesPerCore > kSharedCqMaxJetties) {
        return false;
    }
    return RunUrmaTestMpiLaunch(
        rankCount, deviceCount, firstRankId, firstDeviceId,
        [=](int rank, int ranks, int devices, int firstDevice, int firstRank, int root) {
            UrmaTestContext context;
            if (!context.Setup(
                    rank, ranks, devices, firstDevice, root, kSharedCqWorkspaceBytes, UrmaLayout::PER_PEER, aivCount,
                    jettiesPerCore, 0U, false, 1U)) {
                return false;
            }
            std::vector<uint8_t> expected(kSharedCqWorkspaceBytes, 0U);
            std::fill(expected.begin() + kSharedCqReceiveOffset, expected.end(), 0xA5U);
            for (uint32_t aiv = 0U; aiv < aivCount; ++aiv) {
                for (uint32_t jetty = 0U; jetty < jettiesPerCore; ++jetty) {
                    const uint32_t offset = (aiv * kSharedCqMaxJetties + jetty) * kSharedCqStride;
                    for (uint32_t byte = 0U; byte < kSharedCqDataBytes; ++byte) {
                        expected[kSharedCqPayloadOffset + offset + byte] =
                            static_cast<uint8_t>(67U * aiv + 13U * jetty + byte + 1U);
                    }
                }
            }
            bool success = aclrtMemcpy(
                               context.devBuf, expected.size(), expected.data(), expected.size(),
                               ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
            if (!ValidateAllRanks(success, ranks)) {
                context.Cleanup();
                return false;
            }
            constexpr uint32_t kTargetPeer = 1U;
            CommMpiBarrier();
            if (rank == root) {
                TPutAsyncUrmaGatherSharedCqKernel<<<aivCount, nullptr, context.stream>>>(
                    static_cast<uint8_t*>(context.devBuf), static_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()),
                    kTargetPeer, aivCount, jettiesPerCore);
                success = aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
            }
            CommMpiBarrier();
            std::vector<uint8_t> actual(expected.size());
            success =
                aclrtMemcpy(actual.data(), actual.size(), context.devBuf, actual.size(), ACL_MEMCPY_DEVICE_TO_HOST) ==
                    ACL_SUCCESS &&
                success;
            for (uint32_t aiv = 0U; aiv < aivCount; ++aiv) {
                if (rank == root) {
                    uint32_t status = 0U;
                    const bool statusCopied =
                        memcpy_s(&status, sizeof(status), actual.data() + aiv * kSharedCqStride, sizeof(status)) == EOK;
                    success = statusCopied && status == 1U && success;
                } else if (static_cast<uint32_t>(rank - firstRank) == kTargetPeer) {
                    for (uint32_t jetty = 0U; jetty < jettiesPerCore; ++jetty) {
                        const uint32_t offset = (aiv * kSharedCqMaxJetties + jetty) * kSharedCqStride;
                        success = std::memcmp(
                                      actual.data() + kSharedCqReceiveOffset + offset,
                                      expected.data() + kSharedCqPayloadOffset + offset, kSharedCqDataBytes) == 0 &&
                                  success;
                    }
                }
            }
            success = ValidateAllRanks(success, ranks);
            if (!success) {
                std::cerr << "Rank " << rank << " shared-CQ gather failed: aivCount=" << aivCount
                          << " jettiesPerCore=" << jettiesPerCore << std::endl;
            }
            context.Cleanup();
            return success;
        });
}
