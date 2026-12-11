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

#include <type_traits>
#include <pto/pto-inst.hpp>
#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/cv/cv_pipe.h"
#include "op_kernel/compute/gmm_common.h"
#include "op_kernel/schedule/gmm_task_queue_device.h"
#include "kernel_operator.h"
#include "common/const_args.hpp"
#include "op_kernel/schedule/priority_sync.h"
#include "op_kernel/schedule/gmm_schedule.hpp"
#include "op_kernel/comm/hccl_window.hpp"
#include "op_kernel/comm/mega_moe_urma.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/utils/pto_vector.hpp"
#include "op_kernel/schedule/aicpu_device.h"
#include "op_kernel/schedule/vector_schedule.hpp"

constexpr uint32_t kDirectCombineMetadataMaxElems = kMegaMoeExpertProgressMaxRanks * kMegaMoeFixedMaxExperts;
constexpr uint64_t kDirectCombineCumsumUbOffset = kGmm2CombineMetadataOffset;
constexpr uint64_t kDirectCombineCompletionUbOffset = REMOTE_WINDOW_PROGRESS_SIGNAL_UB_OFFSET;
constexpr uint64_t kDirectCombineCompletionUbBytes =
    static_cast<uint64_t>(kMegaMoeFixedMaxExperts) * REMOTE_WINDOW_READY_SIGNAL_SLOT_BYTES;

static_assert(MegaMoeCombineUbBytes(kDirectCombineMetadataMaxElems) <= A5_MAIN_UB_SIZE);
static_assert(PriorityCompletionBase(kMegaMoeFixedMaxExperts) + kDirectCombineCompletionUbBytes <= A5_MAIN_UB_SIZE);
static_assert(
    PriorityCompletionBase(kMegaMoeFixedMaxExperts) + kDirectCombineCompletionUbBytes <=
    REMOTE_WINDOW_PROGRESS_SIGNAL_UB_OFFSET);
static_assert(
    kDirectCombineCompletionUbOffset + kDirectCombineCompletionUbBytes <= REMOTE_WINDOW_FINAL_SIGNAL_UB_OFFSET);

template <typename CvTile>
AICORE inline void DirectCombineStrideStore(
    __gm__ bfloat16_t* dst, CvTile& srcTile, uint32_t rows, uint32_t cols, uint32_t dstLeadingDim)
{
    using StoreShape = pto::Shape<1, 1, 1, pto::DYNAMIC, pto::DYNAMIC>;
    using StoreStride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
    using StoreGlobal = pto::GlobalTensor<bfloat16_t, StoreShape, StoreStride, pto::Layout::ND>;

    // Keep the CV tile's physical row pitch; only this rank's valid rows/columns are written.
    const uint64_t outerStride = static_cast<uint64_t>(rows) * dstLeadingDim;
    StoreShape shape(rows, cols);
    StoreStride stride(outerStride, outerStride, outerStride, dstLeadingDim);
    StoreGlobal dstGlobal(dst, shape, stride);
    pto::TSTORE(dstGlobal, srcTile);
}

template <typename OutputElement>
class Combine {
public:
    AICORE inline void Init(GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData);
    AICORE inline void ProcessFixed();
    // Caller has acquired GMM2 entry and retired this lane's Dispatch/SwiGLU.
    AICORE inline void InitPriority(
        GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData, uint32_t physicalBlockId);
    AICORE inline bool PollPriority();
    AICORE inline bool PriorityDone() const { return serviceDone_; }
    AICORE inline void MarkGmDone() { serviceDone_ = true; }

private:
    static_assert(std::is_same_v<OutputElement, bfloat16_t>, "MXFP8 combine output must be BF16");

    AICORE inline void PublishCompletedExpertTiles(uint32_t expert, uint32_t tileCount) const;
    AICORE inline void PrepareExpertForTile(uint32_t expert, uint32_t& currentExpert, uint32_t& tileCount);
    AICORE inline void PrefetchDirectMetadata();
    AICORE inline void PrepareDirectExpert(uint32_t groupIdx);
    AICORE inline void StoreDirectTile(const GmmCommonTileInfo& tileInfo) const;
    AICORE inline void ConsumeDirectTile(const GmmCommonTileInfo& tileInfo);
    AICORE inline void ProcessImpl();

    GM_ADDR workspaceGM_ = nullptr;
    const __gm__ MegaMoeTilingData* tilingData_ = nullptr;
    __gm__ OutputElement* gmm2StagingPtr_ = nullptr;
    uint32_t stagingExpertBase_ = 0U;
    __gm__ int32_t* cumsumMMPtr_ = nullptr;
    __gm__ int32_t* preSumBeforeRankPtr_ = nullptr;
    uint64_t preSumUbOffset_ = 0U;
    __gm__ OutputElement* remoteOutputBase_[kMegaMoeExpertProgressMaxRanks] = {nullptr};

    uint32_t problemK_ = 0U;
    uint32_t routeElems_ = 0U;
    uint32_t expertPerRank_ = 0U;
    uint32_t rankSize_ = 0U;
    uint32_t directRankRowBegin_[kMegaMoeExpertProgressMaxRanks] = {0U};
    uint32_t directRankRowEnd_[kMegaMoeExpertProgressMaxRanks] = {0U};
    uint32_t directCompactRowBegin_[kMegaMoeExpertProgressMaxRanks] = {0U};
    __gm__ uint32_t* serviceControlSignal_ = nullptr;
    __gm__ uint32_t* servicePayloadSignal_ = nullptr;
    uint32_t serviceControlSequence_ = 1U;
    uint32_t servicePayloadSequence_ = 1U;
    uint32_t serviceCompletionExpert_ = UINT32_MAX;
    uint32_t serviceCompletionTiles_ = 0U;
    GmmCvTaskInferenceCache serviceInference_;
    GmmCommonTileInfo serviceTile_;
    bool serviceHasControl_ = false;
    bool serviceDone_ = false;
};

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::Init(GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    workspaceGM_ = workspaceGM;
    tilingData_ = tilingData;

    problemK_ = tilingData_->megaMoeInfo.K;
    routeElems_ = tilingData_->frontReorderTiling.routeElems;
    expertPerRank_ = tilingData_->megaMoeInfo.expertPerRank;
    rankSize_ = tilingData_->runtimeInfo.rankSize;

    PtoRemoteWindow remoteWindow;
    remoteWindow.Init(reinterpret_cast<GM_ADDR>(tilingData_->runtimeInfo.remoteWindowContext));
    if (MegaMoeUrmaEnabled(tilingData_)) {
        gmm2StagingPtr_ =
            reinterpret_cast<__gm__ OutputElement*>(workspaceGM + tilingData_->multiServerTiling.combineStagingOffset);
    }
    MegaMoePeerMemoryLayout peerMemoryLayout;
    peerMemoryLayout.Init(tilingData_->frontReorderTiling);
    cumsumMMPtr_ = reinterpret_cast<__gm__ int32_t*>(workspaceGM + tilingData_->frontReorderTiling.cumsumMMOffset);
    preSumBeforeRankPtr_ =
        reinterpret_cast<__gm__ int32_t*>(remoteWindow.LocalBase() + peerMemoryLayout.preSumBeforeRank);
    for (uint32_t srcRank = 0U; srcRank < rankSize_; ++srcRank) {
        if (MegaMoeIsCrossServerRank(tilingData_, srcRank))
            continue;
        remoteOutputBase_[srcRank] = reinterpret_cast<__gm__ OutputElement*>(
            remoteWindow.RemoteBase(peerMemoryLayout.combineOutputByRouteSlot, static_cast<int32_t>(srcRank)));
    }
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::PublishCompletedExpertTiles(uint32_t expert, uint32_t tileCount) const
{
    if (tileCount == 0U || expert >= expertPerRank_) {
        return;
    }
    // Expert progress is an acquire/release boundary for live Unpermute.
    // Drain this consumer's remote output stores before incrementing the
    // completion counter; merely ordering both operations on MTE3 allows the
    // local counter update to become visible before a remote store arrives.
    pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(kPriorityCombineEvent, kPriorityCombineEvent);
    const uint64_t scratchUbOffset =
        (PrioritySimdEnabled(tilingData_) ? PriorityCompletionBase(expertPerRank_) : kDirectCombineCompletionUbOffset) +
        static_cast<uint64_t>(expert) * REMOTE_WINDOW_READY_SIGNAL_SLOT_BYTES;
    PtoSetValue<int32_t, REMOTE_WINDOW_SYNC_VALUES_PER_SLOT>(scratchUbOffset, 0U, static_cast<int32_t>(tileCount));
    pto::PtoSetWaitFlag<PIPE_S, PIPE_MTE3>(kPriorityCombineEvent, kPriorityCombineEvent);
    PtoStoreAtomicAddVector<int32_t, REMOTE_WINDOW_SYNC_VALUES_PER_SLOT>(
        GmmExpertCompletionSlot(workspaceGM_, tilingData_->gmmSchedulerTiling.gmm2, expert), scratchUbOffset, 1U);
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::PrefetchDirectMetadata()
{
    const uint32_t metadataElems = rankSize_ * expertPerRank_;
    preSumUbOffset_ = kDirectCombineCumsumUbOffset + MegaMoeCombinePrefixTableBytes(metadataElems);
    PtoLoadVector<int32_t, kDirectCombineMetadataMaxElems>(kDirectCombineCumsumUbOffset, cumsumMMPtr_, metadataElems);
    PtoLoadVector<int32_t, kDirectCombineMetadataMaxElems>(preSumUbOffset_, preSumBeforeRankPtr_, metadataElems);
    pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_S>(kPriorityCombineEvent, kPriorityCombineEvent);
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::PrepareDirectExpert(uint32_t groupIdx)
{
    const uint32_t expertBase = groupIdx == 0U ?
                                    0U :
                                    static_cast<uint32_t>(PtoGetValue<int32_t, kDirectCombineMetadataMaxElems>(
                                        kDirectCombineCumsumUbOffset, groupIdx * rankSize_ - 1U));
    stagingExpertBase_ = expertBase;
    uint32_t rankRowBegin = 0U;
    for (uint32_t srcRank = 0U; srcRank < rankSize_; ++srcRank) {
        const uint32_t rankRowEnd = static_cast<uint32_t>(PtoGetValue<int32_t, kDirectCombineMetadataMaxElems>(
                                        kDirectCombineCumsumUbOffset, groupIdx * rankSize_ + srcRank)) -
                                    expertBase;
        directRankRowBegin_[srcRank] = rankRowBegin;
        directRankRowEnd_[srcRank] = rankRowEnd;
        directCompactRowBegin_[srcRank] = static_cast<uint32_t>(
            PtoGetValue<int32_t, kDirectCombineMetadataMaxElems>(preSumUbOffset_, srcRank * expertPerRank_ + groupIdx));
        rankRowBegin = rankRowEnd;
    }
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::StoreDirectTile(const GmmCommonTileInfo& tileInfo) const
{
    const uint32_t tileRowBegin = tileInfo.blockRowStart;
    const uint32_t tileRowEnd = tileRowBegin + tileInfo.actualM;
    for (uint32_t srcRank = 0U; srcRank < rankSize_; ++srcRank) {
        const uint32_t rankRowBegin = directRankRowBegin_[srcRank];
        const uint32_t rankRowEnd = directRankRowEnd_[srcRank];
        if (rankRowBegin >= tileRowEnd) {
            break;
        }
        if (rankRowEnd <= tileRowBegin) {
            continue;
        }
        const uint32_t intersectionBegin = rankRowBegin > tileRowBegin ? rankRowBegin : tileRowBegin;
        const uint32_t intersectionEnd = rankRowEnd < tileRowEnd ? rankRowEnd : tileRowEnd;
        if (intersectionEnd <= intersectionBegin) {
            continue;
        }
        const uint32_t rows = intersectionEnd - intersectionBegin;
        const uint32_t srcTileRow = intersectionBegin - tileRowBegin;
        const uint32_t compactRow = directCompactRowBegin_[srcRank] + intersectionBegin - rankRowBegin;
        if (compactRow >= routeElems_ || rows > routeElems_ - compactRow) {
            continue;
        }
        __gm__ OutputElement* dst = nullptr;
        if (MegaMoeIsCrossServerRank(tilingData_, srcRank)) {
            dst = gmm2StagingPtr_ + static_cast<uint64_t>(stagingExpertBase_ + intersectionBegin) * problemK_ +
                  tileInfo.blockColStart;
        } else {
            __gm__ OutputElement* dstBase = remoteOutputBase_[srcRank];
            if (dstBase == nullptr)
                continue;
            dst = dstBase + static_cast<uint64_t>(compactRow) * problemK_ + tileInfo.blockColStart;
        }
        const uint64_t srcOffset = kGmm2CombineCvBufferOffset +
                                   static_cast<uint64_t>(srcTileRow) * kGmm2CombineCvTileCols * sizeof(bfloat16_t);
        Gmm2CombineCvTile srcTile(rows, tileInfo.actualN);
        pto::TASSIGN(srcTile, srcOffset);
        DirectCombineStrideStore<Gmm2CombineCvTile>(dst, srcTile, rows, tileInfo.actualN, problemK_);
    }
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::ConsumeDirectTile(const GmmCommonTileInfo& tileInfo)
{
    // Keep descriptor/expert preparation on Scalar ahead of this wait. The
    // ready event still orders all payload reads behind the AIC FIX TMOV.
    Gmm2CombineConsumerEnqueueReadyWait();
    StoreDirectTile(tileInfo);
    Gmm2CombineConsumerRelease();
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::PrepareExpertForTile(
    uint32_t expert, uint32_t& currentExpert, uint32_t& tileCount)
{
    if (currentExpert == expert)
        return;
    PublishCompletedExpertTiles(currentExpert, tileCount);
    currentExpert = expert;
    tileCount = 0U;
    PrepareDirectExpert(expert);
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::ProcessImpl()
{
    uint32_t completionExpert = expertPerRank_;
    uint32_t completionTileCount = 0U;
    GmmCvTaskInferenceCache inferenceCache;
    while (true) {
        // Both rings use the same logical task sequence. Copy the packed
        // control first; payload ownership remains unchanged until MTE3
        // finishes consuming the matching CV slot.
        const uint32_t control = Gmm2CvControl::Read(0U);
        if (IsGmmStageEndControl(control)) {
            break;
        }
        const MegaMoeGmmTask task = InferGmmCvTask(control, cumsumMMPtr_, rankSize_, inferenceCache);

        const GmmCommonTileInfo tileInfo =
            GmmCommonBuildTileInfoFromCoord(task.currentM, problemK_, task.blockM, task.blockN);
        PrepareExpertForTile(task.expert, completionExpert, completionTileCount);
        ConsumeDirectTile(tileInfo);
        ++completionTileCount;
    }
    PublishCompletedExpertTiles(completionExpert, completionTileCount);
    // Payload stores were drained before the completion atomic above.
    // Its reserved UB source does not overlap Unpermute storage, so leave
    // the final completion in flight; the progress coordinator acquires it.
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::ProcessFixed()
{
    // The metadata coordinator publishes this view before GMM2 admission.
    // Dispatch is independently gated at per-expert/per-M-tile granularity.
    PrefetchDirectMetadata();
    ProcessImpl();
}

template <typename OutputElement>
AICORE inline void Combine<OutputElement>::InitPriority(
    GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData, uint32_t physicalBlockId)
{
    Init(workspaceGM, tilingData);
    serviceControlSignal_ = PriorityCvAt(workspaceGM_, tilingData_, physicalBlockId, PriorityCvKind::Gmm2Control);
    servicePayloadSignal_ = PriorityCvAt(workspaceGM_, tilingData_, physicalBlockId, PriorityCvKind::Gmm2Payload);
    serviceControlSequence_ = 1U;
    servicePayloadSequence_ = 1U;
    serviceCompletionExpert_ = expertPerRank_;
    serviceCompletionTiles_ = 0U;
    serviceInference_ = GmmCvTaskInferenceCache{};
    serviceHasControl_ = false;
    serviceDone_ = false;
    // Combine and TopK retain disjoint live UB regions.
    PrefetchDirectMetadata();
}

template <typename OutputElement>
AICORE inline bool Combine<OutputElement>::PollPriority()
{
    if (serviceDone_)
        return false;
    if (!serviceHasControl_) {
        if (!PriorityCvReady(serviceControlSignal_, serviceControlSequence_))
            return false;
        // The shadow is published after the original SSBUF control/READY.
        // Copy it before returning its credit; a later producer may reuse slot 0.
        const uint32_t control = Gmm2CvControl::Read(0U);
        ++serviceControlSequence_;
        if (IsGmmStageEndControl(control)) {
            PublishCompletedExpertTiles(serviceCompletionExpert_, serviceCompletionTiles_);
            // Done is also the lane's late-TopK admission boundary. Retire
            // final completion and remote output stores without joining V.
            pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(kPriorityCombineEvent, kPriorityCombineEvent);
            dsb(DSB_DDR);

            serviceDone_ = true;
            return true;
        }
        const MegaMoeGmmTask task = InferGmmCvTask(control, cumsumMMPtr_, rankSize_, serviceInference_);
        serviceTile_ = GmmCommonBuildTileInfoFromCoord(task.currentM, problemK_, task.blockM, task.blockN);
        PrepareExpertForTile(task.expert, serviceCompletionExpert_, serviceCompletionTiles_);
        serviceHasControl_ = true;
        // Do not wait for payload on the same call: the next control can be
        // announced while its AIC is still computing the corresponding tile.
        return true;
    }
    if (!PriorityCvReady(servicePayloadSignal_, servicePayloadSequence_))
        return false;

    ConsumeDirectTile(serviceTile_);
    ++serviceCompletionTiles_;
    ++servicePayloadSequence_;
    serviceHasControl_ = false;
    return true;
}

// Both consumers publish the same ordered prefix. Cross-server completion
// remains owned by URMA; this path notifies only same-server consumers.
template <event_t Event>
AICORE inline bool PublishReadyExpertPrefix(
    PtoRemoteWindow& window, const __gm__ MegaMoeTilingData* tiling, uint32_t prefix, int32_t epoch)
{
    dsb(DSB_DDR);
    const uint32_t expert = prefix - 1U;
    if (expert != 0U && expert % REMOTE_WINDOW_PROGRESS_SIGNAL_BUFFER_COUNT == 0U)
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(Event, Event);

    const bool last = prefix == tiling->megaMoeInfo.expertPerRank;
    for (uint32_t rank = 0U; rank < tiling->runtimeInfo.rankSize; ++rank) {
        if (!MegaMoeIsCrossServerRank(tiling, rank))
            window.PublishRankReadyMte(static_cast<int32_t>(rank), prefix, epoch, last, Event);
    }
    // Drain old notifications before the last expert, then retire the final
    // notification before relinquishing the progress UB.
    if (last || prefix + 1U == tiling->megaMoeInfo.expertPerRank)
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(Event, Event);
    return last;
}

// A dedicated AIV may wait; the cooperative AIV1 must keep serving CV work.
AICORE inline void PublishGmm2ExpertProgress(const __gm__ MegaMoeTilingData* tiling)
{
    PtoRemoteWindow window;
    window.Init(reinterpret_cast<GM_ADDR>(tiling->runtimeInfo.remoteWindowContext));
    const int32_t epoch = window.DataReadyEpoch();
    __gm__ MegaMoeAicpuControl* control = AicpuControl(tiling);
    for (uint32_t prefix = 1U; prefix <= tiling->megaMoeInfo.expertPerRank; ++prefix) {
        while (ReadAicpuControlWord(&control->readyPrefix) < prefix)
            EpochPollBackoff();
        PublishReadyExpertPrefix<EVENT_ID0>(window, tiling, prefix, epoch);
    }
}

class PriorityProgressService {
public:
    AICORE inline void Init(const __gm__ MegaMoeTilingData* tiling, uint32_t physicalBlockId)
    {
        tiling_ = tiling;
        nextPrefix_ = 1U;
        done_ = physicalBlockId + 2U != tiling->fixedGroupTiling.physicalAicNum;
        if (done_)
            return;
        window_.Init(reinterpret_cast<GM_ADDR>(tiling->runtimeInfo.remoteWindowContext));
        epoch_ = window_.DataReadyEpoch();
        control_ = AicpuControl(tiling);
    }

    AICORE inline bool Poll()
    {
        if (done_ || ReadAicpuControlWord(&control_->readyPrefix) < nextPrefix_)
            return false;
        const bool last = PublishReadyExpertPrefix<kPriorityProgressEvent>(window_, tiling_, nextPrefix_, epoch_);
        ++nextPrefix_;
        if (last) {
            dsb(DSB_DDR);
            done_ = true;
        }
        return true;
    }

    AICORE inline bool Done() const { return done_; }

private:
    const __gm__ MegaMoeTilingData* tiling_ = nullptr;
    __gm__ MegaMoeAicpuControl* control_ = nullptr;
    PtoRemoteWindow window_;
    uint32_t nextPrefix_ = 1U;
    int32_t epoch_ = 0;
    bool done_ = true;
};
