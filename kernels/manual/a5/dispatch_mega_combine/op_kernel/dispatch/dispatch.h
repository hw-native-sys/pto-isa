/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_DISPATCH_H
#define DISPATCH_MEGA_COMBINE_DISPATCH_H

#include "kernel_operator.h"

#include <pto/pto-inst.hpp>

#include "common/dispatch_mega_combine_tiling.h"
#include "common/const_args.hpp"
#include "op_kernel/schedule/priority_sync.h"
#include "op_kernel/schedule/vector_schedule.hpp"
#include "op_kernel/comm/hccl_window.hpp"
#include "op_kernel/comm/mega_moe_urma.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/compute/a8w4/a8w4_device.h"
#include "op_kernel/schedule/aicpu_device.h"
#include "common/layout/memory_layout.hpp"
#include "op_kernel/utils/pto_vector.hpp"
#include "op_kernel/comm/window_layout.hpp"

constexpr uint32_t kDispatchGatherPackedTileCols = 8192U;
constexpr uint32_t kDispatchGatherPackedWordTileCols = kDispatchGatherPackedTileCols / sizeof(uint32_t);
constexpr uint32_t kDispatchMaxBufferCount = 6U;
constexpr uint32_t kDispatchMetaSlotBytes = 32U;
constexpr event_t kDispatchRouteLoadEvent = kPriorityDispatchScalarEvent;
constexpr event_t kDispatchMaskVectorEvent = EVENT_ID0;
constexpr event_t kDispatchReadyCountEvent = kPriorityDispatchScalarEvent;
constexpr event_t kDispatchCumsumLoadEvent = kPriorityDispatchScalarEvent;
constexpr uint32_t kDispatchMaxCumsumElems = kMegaMoeExpertProgressMaxRanks * kMegaMoeFixedMaxExperts;

static_assert(kDispatchGatherPackedTileCols % sizeof(uint32_t) == 0);
static_assert(kDispatchGatherPackedWordTileCols <= 4095U);
static_assert(kDispatchMaxBufferCount <= kPriorityDispatchRingEvents);

__tf__ AICORE void CompressDispatchRouteMask(
    uint32_t routeIndexUbOffset, uint32_t maskUbOffset, uint32_t routeBegin, uint32_t validRouteCount,
    uint32_t routeCountUbOffset)
{
    constexpr uint32_t kRoutesPerRepeat = 64U;
    __ubuf__ uint8_t* ubBase = (__ubuf__ uint8_t*)0;
    __ubuf__ uint32_t* routeIndexPtr = (__ubuf__ uint32_t*)(ubBase + routeIndexUbOffset);
    __ubuf__ uint32_t* maskPtr = (__ubuf__ uint32_t*)(ubBase + maskUbOffset);
    __ubuf__ uint32_t* routeCountPtr = (__ubuf__ uint32_t*)(ubBase + routeCountUbOffset);
    const uint16_t repeatTimes = static_cast<uint16_t>((validRouteCount + kRoutesPerRepeat - 1U) / kRoutesPerRepeat);

    __VEC_SCOPE__
    {
        vector_s32 routeIndex;
        vector_s32 selectedRouteIndex;
        vector_u32 packedMask;
        vector_bool routeMask;
        vector_bool validMask;
        vector_bool executeMask;
        vector_align routeIndexAlign;
        vector_align maskAlign;
        uint32_t remainingRoutes = validRouteCount;

        sprclr(SPR_AR);
        for (uint16_t repeat = 0U; repeat < repeatTimes; ++repeat) {
            vci(routeIndex, routeBegin + static_cast<uint32_t>(repeat) * kRoutesPerRepeat, INC_ORDER);
            __ubuf__ uint32_t* currentMask = maskPtr + static_cast<uint32_t>(repeat) * 2U;
            vldas(maskAlign, currentMask);
            vldus(packedMask, maskAlign, currentMask);
            movvp(routeMask, packedMask, 0);
            validMask = plt_b32(remainingRoutes, POST_UPDATE);
            pand(executeMask, routeMask, validMask, validMask);
            vsqz(selectedRouteIndex, routeIndex, executeMask, MODE_STORED);
            vstur(routeIndexAlign, (vector_u32)selectedRouteIndex, routeIndexPtr, POST_UPDATE);
        }
        vstar(routeIndexAlign, routeIndexPtr);
        sprsts(SPR_AR, routeCountPtr, 0);
    }
}

// Check every valid entry of the MTE2-loaded tagged Count snapshot.
__simd_vf__ inline void CheckFrontCountEpoch(
    __ubuf__ uint32_t* raw, __ubuf__ uint32_t* pending, uint32_t tag, uint32_t elems)
{
    constexpr uint32_t lanes = CCE_VL / sizeof(uint32_t);
    vector_u32 value, epochMask, mismatch, one, result;
    const vector_bool full = pset_b32(PAT_ALL);
    vbr(epochMask, kFrontCountEpochMask);
    vbr(mismatch, 0U);
    vbr(one, 1U);
    uint32_t remaining = elems;
    for (uint32_t off = 0U; off < elems; off += lanes) {
        vector_bool invalid;
        const vector_bool active = plt_b32(remaining, POST_UPDATE);
        vlds(value, raw, off, NORM);
        vand(value, value, epochMask, active, MODE_ZEROING);
        vcmps_ne(invalid, value, tag, active);
        vsel(mismatch, one, mismatch, invalid);
    }
    vcmax(result, mismatch, full, MODE_ZEROING);
    vsts(result, pending, 0U, NORM_B32, pset_b32(PAT_VL1));
}

class DispatchGather {
public:
    AICORE inline void Init(GM_ADDR expertTokenNumsGM, GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
    {
        expertTokenNumsPtr_ = reinterpret_cast<__gm__ int32_t*>(expertTokenNumsGM);
        workspaceGM_ = workspaceGM;
        tilingData_ = tilingData;

        const auto& info = tilingData_->megaMoeInfo;
        problemK_ = info.K;
        topK_ = info.topK;
        expertPerRank_ = info.expertPerRank;
        routeElems_ = tilingData_->frontReorderTiling.routeElems;
        rankSize_ = tilingData_->runtimeInfo.rankSize;

        gmAPtr_ = reinterpret_cast<__gm__ int8_t*>(workspaceGM + tilingData_->dispatchTiling.gmAOffset);
        gmAScalePtr_ = reinterpret_cast<__gm__ uint8_t*>(workspaceGM + tilingData_->dispatchTiling.gmAScaleOffset);
        cumsumMMPtr_ = reinterpret_cast<__gm__ int32_t*>(workspaceGM + tilingData_->frontReorderTiling.cumsumMMOffset);

        remoteWindow_.Init(reinterpret_cast<GM_ADDR>(tilingData_->runtimeInfo.remoteWindowContext));
        if (MegaMoeUrmaEnabled(tilingData_))
            urmaTransport_.Init(tilingData_);
        MegaMoePeerMemoryLayout peerMemoryLayout;
        peerMemoryLayout.Init(tilingData_->frontReorderTiling);
        localRouteSlots_ =
            reinterpret_cast<__gm__ uint8_t*>(remoteWindow_.LocalBase() + peerMemoryLayout.routeMaskSlots);
    }

    AICORE inline void ProcessFixed(uint32_t workerIdx, uint32_t workerCount)
    {
        PrepareMetadata(workerIdx, workerCount);
        if (tilingData_->megaMoeInfo.M <= 256U)
            ProcessRollingCopy();
        else
            ProcessRankSplitCopy();
    }

    AICORE inline void StartPriorityService(uint32_t workerIdx, uint32_t workerCount)
    {
        PrepareMetadata(workerIdx, workerCount);
        serviceRolling_ = tilingData_->megaMoeInfo.M <= 256U;
        serviceDone_ = false;
        serviceExpert_ = 0U;
        serviceExpertBase_ = 0U;
    }

    AICORE inline bool PriorityDone() const { return serviceDone_; }

    AICORE inline bool PriorityStep()
    {
        if (serviceDone_)
            return false;

        if (serviceRangeActive_ && serviceRangeOrdinal_ == serviceRangeEnd_) {
            // The original segment-level ready-count boundary, not a
            // scheduling boundary. Retire the live credits exactly once.
            const uint32_t count = serviceRangeEnd_ - serviceRangeBegin_;
            const uint32_t buffers = tilingData_->dispatchTiling.bufferCount;
            for (uint32_t i = 0; i < buffers && i < count; ++i)
                wait_flag(PIPE_MTE3, PIPE_MTE2, DispatchGatherBufferEvent(i));
            PublishDispatchReadyRange(
                serviceExpert_, serviceSourceRowBase_ + serviceRangeBegin_, serviceSourceRowBase_ + serviceRangeEnd_);
            serviceRangeActive_ = false;
            return true;
        }
        if (!serviceRangeActive_ && !NextServiceRange()) {
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(kDispatchReadyCountEvent, kDispatchReadyCountEvent);
            dsb(DSB_DDR);
            // Actual last Dispatch store is complete, including ready-count
            // publication. Separate from the earlier expert-count handoff.
            if (tilingData_->directScheduleOffset != 0U) {
                st_dev(
                    1,
                    const_cast<__gm__ int32_t*>(
                        DirectScheduleSlot(workspaceGM_, tilingData_, kDirectDispatchDoneBase + coreIdx_)),
                    0);
            }
            serviceDone_ = true;
            return true;
        }
        // Each step submits a single token into the original asynchronous
        // MTE2/MTE3 ring. No MTE-to-Scalar wait or ring drain on a SwiGLU yield.
        if (tilingData_->frontReorderTiling.compactRouteIndexBytes == sizeof(int16_t))
            IssuePriorityToken<int16_t>();
        else
            IssuePriorityToken<int32_t>();
        return true;
    }

private:
    AICORE inline void PrepareMetadata(uint32_t workerIdx, uint32_t workerCount)
    {
        coreIdx_ = workerIdx;
        coreNum_ = workerCount;
        PrepareDispatchMetadata();

        const __gm__ MegaMoeDispatchTiling& dispatch = tilingData_->dispatchTiling;
        const bool rollingCountHandoff =
            tilingData_->megaMoeInfo.M <= 256U && workerCount == tilingData_->fixedGroupTiling.physicalAicNum;
        if (rollingCountHandoff) {
            auto* blockCounts = PairedExpertCounts(workspaceGM_, tilingData_, workerIdx);
            if (EarlyLocalCount(tilingData_))
                pto::PtoSetWaitFlag<PIPE_V, PIPE_MTE3>(kPriorityDispatchScalarEvent, kPriorityDispatchScalarEvent);
            else
                pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>(kPriorityDispatchScalarEvent, kPriorityDispatchScalarEvent);
            PtoStoreVector<int32_t, kMegaMoeFixedMaxExperts>(blockCounts, dispatch.expertCountUbOffset, expertPerRank_);
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(kPriorityDispatchScalarEvent, kPriorityDispatchScalarEvent);
            __gm__ int32_t* countReady = const_cast<__gm__ int32_t*>(
                FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncDispatchArrivalBase + workerIdx));
            st_dev(
                static_cast<uint32_t>(kMegaMoeFixedGmm1CountReadyMarker),
                reinterpret_cast<__gm__ uint32_t*>(countReady), 0);
        } else if (workerCount != 0U && workerIdx + 1U == workerCount) {
            // The AICPU has already published the shared expert-count table.
            // Keep the original large-M count-ready handoff to Direct Wave0.
            __gm__ int32_t* countReady = const_cast<__gm__ int32_t*>(
                FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncGmm1CountReadySlot));
            st_dev(
                static_cast<uint32_t>(kMegaMoeFixedGmm1CountReadyMarker),
                reinterpret_cast<__gm__ uint32_t*>(countReady), 0);
        }
    }

    AICORE inline bool NextServiceRange()
    {
        while (serviceExpert_ < expertPerRank_) {
            if (!serviceExpertPrepared_) {
                serviceCurrentM_ = RollingCumsumValue(rankSize_ - 1U, serviceExpert_);
                serviceActiveWorkers_ = 0U;
                serviceRowBegin_ = 0U;
                serviceRowEnd_ = 0U;
                serviceSrcRank_ = 0U;
                if (serviceRolling_) {
                    const uint32_t maxRows = tilingData_->megaMoeInfo.maxOutputSize;
                    const uint32_t validRows =
                        serviceExpertBase_ >= maxRows ?
                            0U :
                            (serviceCurrentM_ < maxRows - serviceExpertBase_ ? serviceCurrentM_ :
                                                                               maxRows - serviceExpertBase_);
                    serviceActiveWorkers_ = validRows < coreNum_ ? validRows : coreNum_;
                    if (GetRollingWorkerRange(
                            validRows, serviceActiveWorkers_, serviceNextWorker_, serviceRowBegin_, serviceRowEnd_)) {
                        serviceSrcRank_ = FindRollingSourceRank(serviceExpert_, serviceExpertBase_ + serviceRowBegin_);
                    }
                } else {
                    const auto assignment = GetDispatchWorkerAssignment(coreIdx_, coreNum_, rankSize_);
                    if (assignment.shardCount != 0U) {
                        serviceSrcRank_ = assignment.rank;
                        const uint32_t rows = RawRowsForLocalGroup(serviceSrcRank_, serviceExpert_);
                        serviceRowBegin_ = DispatchRowShardBegin(rows, assignment.shardIndex, assignment.shardCount);
                        serviceRowEnd_ = DispatchRowShardBegin(rows, assignment.shardIndex + 1U, assignment.shardCount);
                    }
                }
                serviceExpertPrepared_ = true;
            }

            if (serviceRowEnd_ > serviceRowBegin_ && serviceSrcRank_ < rankSize_) {
                const uint32_t srcRank = serviceSrcRank_++;
                const uint32_t sourceBegin = RollingCumsumBeforeSource(srcRank, serviceExpert_);
                const uint32_t sourceEnd = RollingCumsumValue(srcRank, serviceExpert_);
                uint32_t begin = serviceRowBegin_;
                uint32_t end = serviceRowEnd_;
                if (serviceRolling_) {
                    begin = (begin > sourceBegin ? begin : sourceBegin) - sourceBegin;
                    end = (end < sourceEnd ? end : sourceEnd) - sourceBegin;
                    if (sourceBegin >= serviceRowEnd_) {
                        serviceSrcRank_ = rankSize_;
                        continue;
                    }
                    if (sourceEnd <= serviceRowBegin_ || end <= begin)
                        continue;
                } else {
                    serviceSrcRank_ = rankSize_;
                }
                serviceCopyRank_ = srcRank;
                serviceSourceRowBase_ = sourceBegin;
                serviceRangeBegin_ = begin;
                serviceRangeEnd_ = end;
                serviceRangeOrdinal_ = begin;
                serviceBatchEnd_ = 0U;
                serviceRangeActive_ = true;
                return true;
            }
            serviceExpertBase_ += serviceCurrentM_;
            if (serviceRolling_) {
                serviceNextWorker_ += serviceActiveWorkers_;
                if (serviceNextWorker_ >= coreNum_)
                    serviceNextWorker_ -= coreNum_;
            }
            ++serviceExpert_;
            serviceExpertPrepared_ = false;
        }
        return false;
    }

    template <typename RouteSlot>
    AICORE inline void IssuePriorityToken()
    {
        const auto& dispatch = tilingData_->dispatchTiling;
        if (serviceRangeOrdinal_ >= serviceBatchEnd_) {
            const auto batch =
                GetDispatchRouteBatch<RouteSlot>(serviceRangeOrdinal_, serviceRangeEnd_, dispatch.routeItemsPerBatch);
            auto* routes = reinterpret_cast<__gm__ RouteSlot*>(LocalRouteSlot(serviceExpert_, serviceCopyRank_));
            PtoLoadVector<RouteSlot>(
                dispatch.routeIndexUbOffset, routes + batch.loadOrdinal, batch.firstRoute + batch.routeCount);
            pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_S>(kDispatchRouteLoadEvent, kDispatchRouteLoadEvent);
            serviceBatchBase_ = batch.loadOrdinal;
            serviceBatchEnd_ = serviceRangeOrdinal_ + batch.routeCount;
        }
        const uint32_t ordinal = serviceRangeOrdinal_ - serviceRangeBegin_;
        const uint32_t buffer = ordinal % dispatch.bufferCount;
        const uint32_t routeSlot =
            PtoGetValue<RouteSlot>(dispatch.routeIndexUbOffset, serviceRangeOrdinal_ - serviceBatchBase_);
        const uint32_t dst = serviceExpertBase_ + serviceSourceRowBase_ + serviceRangeOrdinal_;
        auto* records = reinterpret_cast<__gm__ int8_t*>(remoteWindow_.RemoteBase(0, serviceCopyRank_));
        // Slot reuse is ordered on the MTE pipes, not on Scalar. The store
        // waits for this slot's load on MTE3. Different slots can overlap.

        if (ordinal >= dispatch.bufferCount)
            IssueRemoteRouteToken<true>(records, routeSlot, buffer);
        else
            IssueRemoteRouteToken<false>(records, routeSlot, buffer);
        StoreDispatchRingToken(buffer, dst);
        ++serviceRangeOrdinal_;
    }

    AICORE inline void PrepareDispatchMetadata() const
    {
        const uint32_t rawCountElems = rankSize_ * expertPerRank_;
        const __gm__ MegaMoeDispatchTiling& dispatch = tilingData_->dispatchTiling;

        if (EarlyLocalCount(tilingData_)) {
            auto* incoming = reinterpret_cast<__gm__ int32_t*>(
                remoteWindow_.LocalBase() + tilingData_->frontReorderTiling.expertCountPeerOffset);
            const uint32_t epoch = remoteWindow_.DataReadyEpochBypass();
            const uint32_t tag = FrontCountEpochTag(epoch);
            auto* snapshot = reinterpret_cast<__ubuf__ int32_t*>(dispatch.cumsumUbOffset);
            auto* pending = reinterpret_cast<__ubuf__ uint32_t*>(dispatch.expertCountUbOffset);
            for (;;) {
                pto_copy_gm_to_ubuf_align_v2(
                    reinterpret_cast<__ubuf__ uint8_t*>(snapshot), reinterpret_cast<__gm__ uint8_t*>(incoming), 0,
                    rawCountElems, sizeof(int32_t), 0, 0, false, 0, kOpsFrontCountSlotBytes, sizeof(int32_t));
                pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_V>(kDispatchCumsumLoadEvent, kDispatchCumsumLoadEvent);
                asc_vf_call<CheckFrontCountEpoch>(
                    reinterpret_cast<__ubuf__ uint32_t*>(snapshot), pending, tag, rawCountElems);
                pto::PtoSetWaitFlag<PIPE_V, PIPE_S>(kDispatchCumsumLoadEvent, kDispatchCumsumLoadEvent);
                if (PtoGetValue<uint32_t, 8U>(dispatch.expertCountUbOffset, 0U) == 0U)
                    break;
                const uint64_t until = get_sys_cnt() + 250U;
                while (get_sys_cnt() < until) {
                    __asm__ __volatile__("");
                }
            }
            if (coreIdx_ == 0U)
                PublishAicpuValidatedFrontCounts(tilingData_);
            PtoBuildExpertMajorCountTablesInt32<kFrontCountValueMask>(
                dispatch.cumsumUbOffset, dispatch.expertCountUbOffset, expertPerRank_, rankSize_);
            return;
        }

        WaitEpochAcquire(
            FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncFrontMetadataReadySlot),
            kMegaMoeFixedFrontMetadataReadyMarker);
        PtoLoadVector<int32_t, kDispatchMaxCumsumElems>(dispatch.cumsumUbOffset, cumsumMMPtr_, rawCountElems);
        PtoLoadVector<int32_t, kMegaMoeFixedMaxExperts>(
            dispatch.expertCountUbOffset, expertTokenNumsPtr_, expertPerRank_);
        pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_S>(kDispatchCumsumLoadEvent, kDispatchCumsumLoadEvent);
    }

    AICORE inline uint32_t RollingExpertBasePrefix(uint32_t groupIdx) const
    {
        if (groupIdx == 0U) {
            return 0U;
        }
        return static_cast<uint32_t>(PtoGetValue<int32_t, kDispatchMaxCumsumElems>(
            tilingData_->dispatchTiling.cumsumUbOffset, groupIdx * rankSize_ - 1U));
    }

    AICORE inline uint32_t RollingGlobalPrefixValue(uint32_t srcRank, uint32_t groupIdx) const
    {
        return static_cast<uint32_t>(PtoGetValue<int32_t, kDispatchMaxCumsumElems>(
            tilingData_->dispatchTiling.cumsumUbOffset, groupIdx * rankSize_ + srcRank));
    }

    AICORE inline uint32_t RollingCumsumValue(uint32_t srcRank, uint32_t groupIdx) const
    {
        return RollingGlobalPrefixValue(srcRank, groupIdx) - RollingExpertBasePrefix(groupIdx);
    }

    AICORE inline uint32_t RollingCumsumBeforeSource(uint32_t srcRank, uint32_t groupIdx) const
    {
        return srcRank == 0U ? 0U : RollingCumsumValue(srcRank - 1U, groupIdx);
    }

    AICORE inline void LoadDispatchMask(__gm__ uint8_t* src, uint32_t maskBytes) const
    {
        const uint32_t loadBytes = (maskBytes + 31U) & ~31U;
        __ubuf__ uint8_t* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(0);
        __ubuf__ uint8_t* dst = ubBase + tilingData_->dispatchTiling.maskBufferUbOffset;
        pto_copy_gm_to_ubuf_align_v2(dst, src, 0, 1U, loadBytes, 0, 0, false, 0, loadBytes, loadBytes);
    }

    AICORE inline uint32_t FindRollingSourceRank(uint32_t groupIdx, uint32_t globalRowIdx) const
    {
        const uint32_t expertPrefixBegin = groupIdx * rankSize_;
        uint32_t searchBegin = expertPrefixBegin;
        uint32_t searchEnd = expertPrefixBegin + rankSize_;
        while (searchBegin < searchEnd) {
            const uint32_t middle = searchBegin + (searchEnd - searchBegin) / 2U;
            const uint32_t rankGlobalRowEnd = static_cast<uint32_t>(
                PtoGetValue<int32_t, kDispatchMaxCumsumElems>(tilingData_->dispatchTiling.cumsumUbOffset, middle));
            if (rankGlobalRowEnd <= globalRowIdx) {
                searchBegin = middle + 1U;
            } else {
                searchEnd = middle;
            }
        }
        return searchBegin - expertPrefixBegin;
    }

    AICORE inline bool GetRollingWorkerRange(
        uint32_t rows, uint32_t activeWorkers, uint32_t nextWorker, uint32_t& begin, uint32_t& end) const
    {
        const uint32_t logical = coreIdx_ >= nextWorker ? coreIdx_ - nextWorker : coreIdx_ + coreNum_ - nextWorker;
        if (logical >= activeWorkers)
            return false;
        if (rows < coreNum_) {
            begin = logical;
            end = logical + 1U;
        } else {
            const uint32_t perWorker = rows / coreNum_;
            const uint32_t extra = rows % coreNum_;
            begin = logical * perWorker + (logical < extra ? logical : extra);
            end = begin + perWorker + (logical < extra ? 1U : 0U);
        }
        return true;
    }

    AICORE inline void ProcessRollingCopy() const
    {
        if (coreNum_ == 0U || rankSize_ == 0U) {
            return;
        }

        uint32_t nextWorker = 0U;
        uint32_t expertBase = 0U;
        const uint32_t maxOutputSize = tilingData_->megaMoeInfo.maxOutputSize;
        for (uint32_t groupIdx = 0U; groupIdx < expertPerRank_; ++groupIdx) {
            const uint32_t currentM = RollingCumsumValue(rankSize_ - 1U, groupIdx);
            const uint32_t validCurrentM =
                expertBase >= maxOutputSize ?
                    0U :
                    (currentM < maxOutputSize - expertBase ? currentM : maxOutputSize - expertBase);
            const uint32_t activeWorkerCount = validCurrentM < coreNum_ ? validCurrentM : coreNum_;
            uint32_t expertRowBegin = 0U;
            uint32_t expertRowEnd = 0U;

            if (GetRollingWorkerRange(validCurrentM, activeWorkerCount, nextWorker, expertRowBegin, expertRowEnd)) {
                const uint32_t coreGlobalRowBegin = expertBase + expertRowBegin;

                uint32_t srcRank = FindRollingSourceRank(groupIdx, coreGlobalRowBegin);
                while (srcRank < rankSize_) {
                    const uint32_t sourceGlobalRowEnd = RollingGlobalPrefixValue(srcRank, groupIdx);
                    const uint32_t sourceGlobalRowBegin =
                        srcRank == 0U ? expertBase : RollingGlobalPrefixValue(srcRank - 1U, groupIdx);
                    if (sourceGlobalRowBegin >= expertBase + expertRowEnd) {
                        break;
                    }
                    const uint32_t sourceRowBegin = sourceGlobalRowBegin - expertBase;
                    const uint32_t sourceRowEnd = sourceGlobalRowEnd - expertBase;
                    const uint32_t overlapBegin = expertRowBegin > sourceRowBegin ? expertRowBegin : sourceRowBegin;
                    const uint32_t overlapEnd = expertRowEnd < sourceRowEnd ? expertRowEnd : sourceRowEnd;
                    if (overlapBegin < overlapEnd) {
                        FetchRankGroupRowsRange(
                            srcRank, groupIdx, expertBase, sourceRowBegin, overlapBegin - sourceRowBegin,
                            overlapEnd - sourceRowBegin);
                        PublishDispatchReadyRange(groupIdx, overlapBegin, overlapEnd);
                    }
                    ++srcRank;
                }
            }

            expertBase += currentM;
            const uint32_t next = nextWorker + activeWorkerCount;
            nextWorker = next >= coreNum_ ? next - coreNum_ : next;
        }
    }

    AICORE inline uint32_t PackedRowStride() const { return tilingData_->frontReorderTiling.packedRowStride; }

    AICORE inline uint64_t DispatchGatherPackedUbOffset(uint32_t bufferId) const
    {
        return tilingData_->dispatchTiling.copyBufferUbOffset +
               static_cast<uint64_t>(bufferId) * tilingData_->dispatchTiling.copyBufferBytes;
    }

    AICORE inline event_t DispatchGatherBufferEvent(uint32_t bufferId) const { return static_cast<event_t>(bufferId); }

    AICORE inline uint32_t RawRowsForLocalGroup(uint32_t srcRank, uint32_t groupIdx) const
    {
        return RollingCumsumValue(srcRank, groupIdx) - RollingCumsumBeforeSource(srcRank, groupIdx);
    }

    AICORE inline void PublishDispatchReadyRange(
        uint32_t groupIdx, uint32_t expertRowBegin, uint32_t expertRowEnd) const
    {
        if (expertRowBegin >= expertRowEnd) {
            return;
        }
        const uint32_t tileM = kMegaMoeGmmTileM;
        const uint32_t firstTile = expertRowBegin / tileM;
        const uint32_t lastTile = (expertRowEnd - 1U) / tileM;
        for (uint32_t tileIdx = firstTile; tileIdx <= lastTile; ++tileIdx) {
            const uint32_t tileBegin = tileIdx * tileM;
            const uint32_t tileEnd = tileBegin + tileM;
            const uint32_t overlapBegin = expertRowBegin > tileBegin ? expertRowBegin : tileBegin;
            const uint32_t overlapEnd = expertRowEnd < tileEnd ? expertRowEnd : tileEnd;
            const int32_t overlapRows = static_cast<int32_t>(overlapEnd - overlapBegin);
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(kDispatchReadyCountEvent, kDispatchReadyCountEvent);
            atomicAdd(DispatchReadyCountSlot(workspaceGM_, tilingData_, groupIdx, tileIdx), overlapRows);
        }
    }

    AICORE inline void StoreDispatchPayload(uint64_t ubOffsetBytes, uint32_t dstRow) const
    {
        __ubuf__ uint8_t* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(0);
        __ubuf__ uint8_t* src = ubBase + ubOffsetBytes;
        __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(gmAPtr_ + static_cast<uint64_t>(dstRow) * problemK_);
        copy_ubuf_to_gm_align_v2(dst, src, 0, 1U, problemK_, 0, problemK_, problemK_);
    }

    AICORE inline void StoreDispatchScale(uint64_t ubOffsetBytes, uint32_t dstRow) const
    {
        const uint32_t scaleCols = tilingData_->frontReorderTiling.quantScaleCols;
        __ubuf__ uint8_t* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(0);
        __ubuf__ uint8_t* src = ubBase + ubOffsetBytes + tilingData_->frontReorderTiling.quantDataStorageBytes;
        __gm__ uint8_t* dst = gmAScalePtr_ + static_cast<uint64_t>(dstRow) * scaleCols;
        copy_ubuf_to_gm_align_v2(dst, src, 0, 1U, scaleCols, 0, scaleCols, scaleCols);
    }

    AICORE inline void StoreDispatchRingToken(uint32_t bufferId, uint32_t dstRow) const
    {
        const event_t event = DispatchGatherBufferEvent(bufferId);
        const uint64_t ubOffsetBytes = DispatchGatherPackedUbOffset(bufferId);
        wait_flag(PIPE_MTE2, PIPE_MTE3, event);
        const uint32_t stride = tilingData_->dispatchTiling.gmm1InputStrideBytes;
        if (stride != 0U) {
            const uint32_t recordBytes = PackedRowStride();
            auto* src = reinterpret_cast<__ubuf__ uint8_t*>(ubOffsetBytes);
            auto* dst = reinterpret_cast<__gm__ uint8_t*>(gmAPtr_) + static_cast<uint64_t>(dstRow) * stride;
            copy_ubuf_to_gm_align_v2(dst, src, 0, 1U, recordBytes, 0, recordBytes, recordBytes);
        } else {
            StoreDispatchPayload(ubOffsetBytes, dstRow);
            StoreDispatchScale(ubOffsetBytes, dstRow);
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, event);
    }

    template <bool IsBufferReuse>
    AICORE inline void IssueRemoteRouteToken(__gm__ int8_t* remoteRecords, uint32_t routeSlot, uint32_t bufferId) const
    {
        const uint32_t packedStride = PackedRowStride();
        const event_t event = DispatchGatherBufferEvent(bufferId);
        const uint64_t ubOffsetBytes = DispatchGatherPackedUbOffset(bufferId);

        if constexpr (IsBufferReuse) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, event);
        }
        const uint32_t token = routeSlot / topK_;
        __ubuf__ int8_t* ubBase = reinterpret_cast<__ubuf__ int8_t*>(0);
        __ubuf__ int8_t* dst = ubBase + ubOffsetBytes;
        __gm__ int8_t* src = remoteRecords + static_cast<uint64_t>(token) * packedStride;
        pto_copy_gm_to_ubuf_align_v2(dst, src, 0, 1U, packedStride, 0, 0, false, 0, packedStride, packedStride);
        set_flag(PIPE_MTE2, PIPE_MTE3, event);
    }

    template <typename RouteSlot>
    AICORE inline void CopyRemoteRouteRange(
        uint32_t srcRank, uint32_t dstRowBegin, uint32_t routeIndexBegin, uint32_t routeCount) const
    {
        if (routeCount == 0U)
            return;
        const uint32_t bufferCount = tilingData_->dispatchTiling.bufferCount;
        const uint64_t routeIndexUbOffset = tilingData_->dispatchTiling.routeIndexUbOffset;
        __gm__ int8_t* remoteRecords = MegaMoeUrmaEnabled(tilingData_) ?
                                           urmaTransport_.DispatchSourceRecords(srcRank) :
                                           reinterpret_cast<__gm__ int8_t*>(remoteWindow_.RemoteBase(0, srcRank));

        const uint32_t firstRouteSlot = PtoGetValue<RouteSlot>(routeIndexUbOffset, routeIndexBegin);
        IssueRemoteRouteToken<false>(remoteRecords, firstRouteSlot, 0U);

        const uint32_t firstUseEnd = routeCount < bufferCount ? routeCount : bufferCount;
        for (uint32_t issueIdx = 1U; issueIdx < firstUseEnd; ++issueIdx) {
            const uint32_t routeSlot = PtoGetValue<RouteSlot>(routeIndexUbOffset, routeIndexBegin + issueIdx);
            IssueRemoteRouteToken<false>(remoteRecords, routeSlot, issueIdx);
            StoreDispatchRingToken(issueIdx - 1U, dstRowBegin + issueIdx - 1U);
        }
        for (uint32_t issueIdx = bufferCount; issueIdx < routeCount; ++issueIdx) {
            const uint32_t copyIdx = issueIdx - 1U;
            const uint32_t routeSlot = PtoGetValue<RouteSlot>(routeIndexUbOffset, routeIndexBegin + issueIdx);
            IssueRemoteRouteToken<true>(remoteRecords, routeSlot, issueIdx % bufferCount);
            StoreDispatchRingToken(copyIdx % bufferCount, dstRowBegin + copyIdx);
        }
        StoreDispatchRingToken((routeCount - 1U) % bufferCount, dstRowBegin + routeCount - 1U);

        for (uint32_t bufferId = 0U; bufferId < firstUseEnd; ++bufferId) {
            const event_t event = DispatchGatherBufferEvent(bufferId);
            wait_flag(PIPE_MTE3, PIPE_MTE2, event);
        }
    }

    AICORE inline __gm__ uint8_t* LocalRouteSlot(uint32_t groupIdx, uint32_t srcRank) const
    {
        const uint64_t slot = static_cast<uint64_t>(groupIdx) * rankSize_ + srcRank;
        return localRouteSlots_ + slot * tilingData_->frontReorderTiling.maskSlotBytes;
    }

    template <typename RouteSlot>
    AICORE inline void FetchCompactRouteRange(
        uint32_t srcRank, uint32_t groupIdx, uint32_t dstRowBase, uint32_t rowBegin, uint32_t rowEnd) const
    {
        const auto& dispatch = tilingData_->dispatchTiling;
        __gm__ RouteSlot* routeSlots = reinterpret_cast<__gm__ RouteSlot*>(LocalRouteSlot(groupIdx, srcRank));
        for (uint32_t ordinal = rowBegin; ordinal < rowEnd;) {
            const auto batch = GetDispatchRouteBatch<RouteSlot>(ordinal, rowEnd, dispatch.routeItemsPerBatch);
            PtoLoadVector<RouteSlot>(
                dispatch.routeIndexUbOffset, routeSlots + batch.loadOrdinal, batch.firstRoute + batch.routeCount);
            pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_S>(kDispatchRouteLoadEvent, kDispatchRouteLoadEvent);
            CopyRemoteRouteRange<RouteSlot>(srcRank, dstRowBase + ordinal, batch.firstRoute, batch.routeCount);
            ordinal += batch.routeCount;
        }
    }

    AICORE inline void FetchRankGroupRowsRange(
        uint32_t srcRank, uint32_t groupIdx, uint32_t expertBase, uint32_t sourceRowBase, uint32_t rowBegin,
        uint32_t rowEnd) const
    {
        if (rowBegin == rowEnd || topK_ == 0U) {
            return;
        }

        const uint32_t dstRowBase = expertBase + sourceRowBase;
        const uint32_t indexBytes = tilingData_->frontReorderTiling.compactRouteIndexBytes;
        if (indexBytes != 0U) {
            if (indexBytes == sizeof(int16_t)) {
                FetchCompactRouteRange<int16_t>(srcRank, groupIdx, dstRowBase, rowBegin, rowEnd);
            } else {
                FetchCompactRouteRange<int32_t>(srcRank, groupIdx, dstRowBase, rowBegin, rowEnd);
            }
            return;
        }

        const __gm__ MegaMoeDispatchTiling& dispatch = tilingData_->dispatchTiling;
        const uint32_t batchRoutes = dispatch.routeItemsPerBatch;
        const uint32_t routeBatchCount = ((routeElems_ + batchRoutes - 1U) / batchRoutes);

        __gm__ uint8_t* maskSlot = MegaMoeUrmaEnabled(tilingData_) ?
                                       urmaTransport_.MetadataMaskSlot(srcRank, groupIdx) :
                                       LocalRouteSlot(groupIdx, srcRank);
        uint32_t matchedOrdinal = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < routeBatchCount && matchedOrdinal < rowEnd; ++batchIdx) {
            const uint32_t batchStart = batchIdx * batchRoutes;
            const uint32_t validRoutes =
                routeElems_ - batchStart > batchRoutes ? batchRoutes : routeElems_ - batchStart;
            const uint32_t maskBytes = (validRoutes + 7U) / 8U;
            LoadDispatchMask(maskSlot + batchStart / 8U, maskBytes);
            pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_V>(kDispatchRouteLoadEvent, kDispatchRouteLoadEvent);
            CompressDispatchRouteMask(
                dispatch.routeIndexUbOffset, dispatch.maskBufferUbOffset, batchStart, validRoutes,
                dispatch.routeCountUbOffset);
            pto::PtoSetWaitFlag<PIPE_V, PIPE_S>(kDispatchMaskVectorEvent, kDispatchMaskVectorEvent);
            const uint32_t batchMatchedRouteCount =
                PtoGetValue<uint32_t, 8U>(dispatch.routeCountUbOffset, 0U) / sizeof(uint32_t);
            const uint32_t batchMatchOrdinalBegin = matchedOrdinal;
            const uint32_t batchMatchOrdinalEnd = matchedOrdinal + batchMatchedRouteCount;
            const uint32_t dispatchMatchOrdinalBegin =
                batchMatchOrdinalBegin > rowBegin ? batchMatchOrdinalBegin : rowBegin;
            const uint32_t dispatchMatchOrdinalEnd = batchMatchOrdinalEnd < rowEnd ? batchMatchOrdinalEnd : rowEnd;
            if (dispatchMatchOrdinalEnd > dispatchMatchOrdinalBegin) {
                const uint32_t batchLocalMatchBegin = dispatchMatchOrdinalBegin - batchMatchOrdinalBegin;
                const uint32_t dispatchRowCount = dispatchMatchOrdinalEnd - dispatchMatchOrdinalBegin;
                CopyRemoteRouteRange<uint32_t>(
                    srcRank, dstRowBase + dispatchMatchOrdinalBegin, batchLocalMatchBegin, dispatchRowCount);
            }
            matchedOrdinal = batchMatchOrdinalEnd;
        }
    }

    AICORE inline void ProcessRankSplitCopy() const
    {
        const DispatchWorkerAssignment assignment = GetDispatchWorkerAssignment(coreIdx_, coreNum_, rankSize_);
        const bool activeCopyCore = assignment.shardCount != 0U;
        const uint32_t srcRank = assignment.rank;
        const uint32_t shardIdx = assignment.shardIndex;
        const uint32_t lanesPerRank = assignment.shardCount;

        uint32_t prevGroupSum = 0U;
        for (uint32_t groupIdx = 0U; groupIdx < expertPerRank_; ++groupIdx) {
            const uint32_t currentM = RollingCumsumValue(rankSize_ - 1U, groupIdx);
            if (activeCopyCore) {
                const uint32_t rawRows = RawRowsForLocalGroup(srcRank, groupIdx);
                const uint32_t shardRowBegin = DispatchRowShardBegin(rawRows, shardIdx, lanesPerRank);
                const uint32_t shardRowEnd = DispatchRowShardBegin(rawRows, shardIdx + 1U, lanesPerRank);
                const uint32_t sourceRowBase = RollingCumsumBeforeSource(srcRank, groupIdx);
                FetchRankGroupRowsRange(srcRank, groupIdx, prevGroupSum, sourceRowBase, shardRowBegin, shardRowEnd);
                PublishDispatchReadyRange(groupIdx, sourceRowBase + shardRowBegin, sourceRowBase + shardRowEnd);
                prevGroupSum += currentM;
            }
        }
    }

    GM_ADDR workspaceGM_ = nullptr;
    bool serviceRolling_ = false;
    bool serviceDone_ = true;
    bool serviceExpertPrepared_ = false;
    bool serviceRangeActive_ = false;
    uint32_t serviceExpert_ = 0U;
    uint32_t serviceExpertBase_ = 0U;
    uint32_t serviceCurrentM_ = 0U;
    uint32_t serviceNextWorker_ = 0U;
    uint32_t serviceActiveWorkers_ = 0U;
    uint32_t serviceSrcRank_ = 0U;
    uint32_t serviceCopyRank_ = 0U;
    uint32_t serviceRowBegin_ = 0U;
    uint32_t serviceRowEnd_ = 0U;
    uint32_t serviceSourceRowBase_ = 0U;
    uint32_t serviceRangeBegin_ = 0U;
    uint32_t serviceRangeEnd_ = 0U;
    uint32_t serviceRangeOrdinal_ = 0U;
    uint32_t serviceBatchBase_ = 0U;
    uint32_t serviceBatchEnd_ = 0U;
    const __gm__ MegaMoeTilingData* tilingData_ = nullptr;
    __gm__ int8_t* gmAPtr_ = nullptr;
    __gm__ uint8_t* gmAScalePtr_ = nullptr;
    __gm__ uint8_t* localRouteSlots_ = nullptr;
    __gm__ int32_t* cumsumMMPtr_ = nullptr;
    __gm__ int32_t* expertTokenNumsPtr_ = nullptr;

    PtoRemoteWindow remoteWindow_;
    MegaMoeUrmaTransport urmaTransport_;

    uint32_t problemK_ = 0;
    uint32_t topK_ = 0;
    uint32_t routeElems_ = 0;
    uint32_t expertPerRank_ = 0;
    uint32_t rankSize_ = 0;
    uint32_t coreIdx_ = 0;
    uint32_t coreNum_ = 1;
};

#endif // DISPATCH_MEGA_COMBINE_DISPATCH_H
