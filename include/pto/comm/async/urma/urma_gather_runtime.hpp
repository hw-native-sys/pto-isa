/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_RUNTIME_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_RUNTIME_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_contiguous_submit.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

AICORE inline bool UrmaGatherRemoteRangeValid(
    __gm__ UrmaMemInfo* remoteMem, __gm__ uint8_t* remoteAddress, uint64_t bytes)
{
    const uint64_t memoryBegin = remoteMem->addr;
    return UrmaRemoteBoundsValid(
        memoryBegin, memoryBegin + remoteMem->len, reinterpret_cast<uint64_t>(remoteAddress), bytes);
}

// A caller that submits in a loop rewrites the same descriptor slots every
// round. Reading them through a plain load lets the compiler treat the array as
// loop-invariant -- it is reached here through a const pointer and nothing in
// the submission writes it -- and reuse the first round's values for every
// later one. The device-memory load is the one form the compiler will not hoist
// here; a volatile read still gets optimised away on this target.
AICORE PTO_INLINE uint64_t LoadUrmaGatherDescriptorWord(__gm__ const void* address)
{
    return ld_dev(reinterpret_cast<__gm__ uint64_t*>(const_cast<__gm__ void*>(address)), 0);
}

AICORE PTO_INLINE uint32_t LoadUrmaGatherDescriptorDword(__gm__ const void* address)
{
    return ld_dev(reinterpret_cast<__gm__ uint32_t*>(const_cast<__gm__ void*>(address)), 0);
}

struct UrmaRawGatherSourceSegmentList {
    __gm__ const GatherSegment* sourceSegments;

    AICORE __gm__ const uint8_t* GetLocalAddress(uint32_t index) const
    {
        return reinterpret_cast<__gm__ const uint8_t*>(LoadUrmaGatherDescriptorWord(&sourceSegments[index].addr));
    }
    AICORE uint64_t GetLengthBytes(uint32_t index) const
    {
        return LoadUrmaGatherDescriptorDword(&sourceSegments[index].length);
    }
};

// The public gather PUT carries its single destination in registers.
struct UrmaRegisterGatherTarget {
    static constexpr uint32_t kMaxSges = kUrmaMaxSgesPerSqe;
    __gm__ uint8_t* remote;
    uint32_t segmentCount;
    uint32_t peer;
};

AICORE PTO_INLINE constexpr uint32_t UrmaGatherBbCount(uint32_t segments)
{
    return (kUrmaSqeSizeBytes + segments * kUrmaSgeSizeBytes + kUrmaBbSizeBytes - 1U) / kUrmaBbSizeBytes;
}

// Source segments, or a slice of a single segment, described by one SQE.
struct UrmaGatherSqeGroup {
    uint32_t segmentCount = 0U;
    uint64_t byteCount = 0U;
};

// Capture the validated slice directly in the destination used by the WQE writer.
template <typename Target, bool capture = false, typename LocalList, typename Addr = uint64_t, typename Len = uint32_t>
AICORE inline bool CollectUrmaGatherSqeGroup(
    const LocalList& sourceSegments, uint32_t endSegment, uint32_t& segmentIndex, uint32_t& segmentOffset,
    UrmaGatherSqeGroup& group, bool validateLocalAddress = false, Addr* segAddrs = nullptr, Len* segLens = nullptr)
{
    const bool sliced = segmentOffset != 0U;
    while (segmentIndex < endSegment && group.segmentCount < Target::kMaxSges) {
        const bool checkAddress = validateLocalAddress && segmentOffset == 0U;
        const uint64_t addr =
            capture || checkAddress ? reinterpret_cast<uint64_t>(sourceSegments.GetLocalAddress(segmentIndex)) : 0U;
        const uint64_t segmentBytes = sourceSegments.GetLengthBytes(segmentIndex);
        if (segmentOffset >= segmentBytes) {
            return false;
        }
        const uint64_t remaining = segmentBytes - segmentOffset;
        if (group.segmentCount != 0U && remaining > kUrmaMaxWqeTransferBytes - group.byteCount) {
            break;
        }

        const uint32_t chunk =
            static_cast<uint32_t>(remaining > kUrmaMaxWqeTransferBytes ? kUrmaMaxWqeTransferBytes : remaining);
        if (checkAddress && !UrmaLocalSegmentValid(addr, segmentBytes)) {
            return false;
        }
        if constexpr (capture) {
            segAddrs[group.segmentCount] = addr + segmentOffset;
            segLens[group.segmentCount] = chunk;
        }

        // Keep chunks of an oversized descriptor in single-SGE WQEs.
        ++group.segmentCount;
        group.byteCount += chunk;
        if (remaining > chunk) {
            segmentOffset += chunk;
            break;
        }
        ++segmentIndex;
        segmentOffset = 0U;
        if (sliced) {
            break;
        }
    }
    return group.segmentCount != 0U;
}

template <uint32_t maxSges>
struct UrmaGatherFirstSqe {
    UrmaGatherSqeGroup group;
    uint32_t nextSegment;
    uint32_t nextOffset;
    uint64_t segAddrs[maxSges];
    uint32_t segLens[maxSges];
};

template <typename Target, typename LocalList>
AICORE PTO_INLINE bool NextScannedGatherGroup(
    const LocalList& sources, uint32_t segmentCount, uint32_t sqeOrdinal, uint32_t& segmentIdx, uint32_t& segmentOffset,
    UrmaGatherSqeGroup& group, UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe)
{
    if (sqeOrdinal == 0U) {
        group = firstSqe.group;
        segmentIdx = firstSqe.nextSegment;
        segmentOffset = firstSqe.nextOffset;
        return true;
    }
    return CollectUrmaGatherSqeGroup<Target, true>(
        sources, segmentCount, segmentIdx, segmentOffset, group, false, firstSqe.segAddrs, firstSqe.segLens);
}

struct UrmaGatherPayloadScan {
    uint32_t totalSqeCount;
    uint32_t slotSqeCount[kUrmaMaxJettiesPerCore];
    uint32_t slotBbCount[kUrmaMaxJettiesPerCore];
};

template <typename Target, bool singleJetty>
AICORE PTO_INLINE bool ValidateScannedGatherGroupRemote(
    const AsyncSession& session, __gm__ UrmaInfo* info, uint32_t peer, uint32_t baseJetty, uint32_t slotIdx,
    uint64_t singleMemBegin, uint64_t singleMemEnd, uint64_t remoteAddrVal, uint64_t byteCount)
{
    if constexpr (singleJetty) {
        return UrmaRemoteBoundsValid(singleMemBegin, singleMemEnd, remoteAddrVal, byteCount);
    }
    return ValidateUrmaSessionAt(session, peer, baseJetty + slotIdx) &&
           UrmaGatherRemoteRangeValid(
               GetRemoteMemInfo(info, peer, baseJetty + slotIdx), reinterpret_cast<__gm__ uint8_t*>(remoteAddrVal),
               byteCount);
}

template <typename Target, typename LocalList>
AICORE PTO_INLINE bool ScanNextGatherSqeGroup(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, uint32_t& segmentIndex, uint32_t& segmentOffset,
    UrmaGatherSqeGroup& group, uint32_t totalSqeCount, UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe)
{
    if (totalSqeCount == 0U) {
        if (!CollectUrmaGatherSqeGroup<Target, true>(
                sourceSegments, sourceSegmentCount, segmentIndex, segmentOffset, group, true, firstSqe.segAddrs,
                firstSqe.segLens)) {
            return false;
        }
        firstSqe.group = group;
        firstSqe.nextSegment = segmentIndex;
        firstSqe.nextOffset = segmentOffset;
        return true;
    }
    return CollectUrmaGatherSqeGroup<Target>(
        sourceSegments, sourceSegmentCount, segmentIndex, segmentOffset, group, true);
}

// Validates every source descriptor and remote memory range up front and computes
// exact per-jetty SQE and WQEBB counts before touching any queue or prior batch.
template <typename Target, bool singleJetty = false, typename LocalList>
AICORE inline bool ScanUrmaGatherPayload(
    const LocalList& sourceSegments, uint32_t sourceSegmentCount, const AsyncSession& session, __gm__ UrmaInfo* info,
    uint32_t peer, __gm__ uint8_t* remoteBase, UrmaGatherPayloadScan& scan,
    UrmaGatherFirstSqe<Target::kMaxSges>& firstSqe)
{
    scan = {};
    if (sourceSegmentCount == 0U) {
        return true;
    }

    const uint32_t qpCount = singleJetty ? 1U : session.cfg.urma.qpCount;
    const uint32_t baseJetty = session.qpIdxBase;
    const uint64_t remoteBaseAddress = reinterpret_cast<uint64_t>(remoteBase);
    uint64_t singleMemBegin = 0U;
    uint64_t singleMemEnd = 0U;
    if constexpr (singleJetty) {
        __gm__ UrmaMemInfo* singleRemoteMem = GetRemoteMemInfo(info, peer, baseJetty);
        singleMemBegin = singleRemoteMem->addr;
        singleMemEnd = singleMemBegin + singleRemoteMem->len;
    }

    uint32_t segmentIndex = 0U;
    uint32_t segmentOffset = 0U;
    uint64_t destinationBytes = 0U;
    uint32_t slotIdx = singleJetty ? 0U : UrmaFastMod(session.rt.urma.nextWqeSeq, qpCount);
    while (segmentIndex < sourceSegmentCount) {
        UrmaGatherSqeGroup group{};
        if (!ScanNextGatherSqeGroup<Target>(
                sourceSegments, sourceSegmentCount, segmentIndex, segmentOffset, group, scan.totalSqeCount, firstSqe) ||
            group.byteCount > UINT64_MAX - destinationBytes || destinationBytes > UINT64_MAX - remoteBaseAddress ||
            scan.totalSqeCount == UINT32_MAX ||
            !ValidateScannedGatherGroupRemote<Target, singleJetty>(
                session, info, peer, baseJetty, slotIdx, singleMemBegin, singleMemEnd,
                remoteBaseAddress + destinationBytes, group.byteCount)) {
            return false;
        }
        scan.slotSqeCount[slotIdx] += 1U;
        scan.slotBbCount[slotIdx] += UrmaGatherBbCount(group.segmentCount);
        scan.totalSqeCount += 1U;
        destinationBytes += group.byteCount;
        if constexpr (!singleJetty) {
            slotIdx = slotIdx + 1U == qpCount ? 0U : slotIdx + 1U;
        }
    }
    return segmentOffset == 0U;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_RUNTIME_HPP
