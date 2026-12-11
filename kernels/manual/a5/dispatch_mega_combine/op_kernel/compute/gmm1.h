/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_GMM1_H
#define DISPATCH_MEGA_COMBINE_GMM1_H

#include "kernel_operator.h"

#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/compute/gmm_common.h"
#include "op_kernel/compute/a8w4/a8w4_pipeline.h"
#include "op_kernel/cv/cv_pipe.h"
#include "op_kernel/schedule/gmm_task_queue_device.h"
#include "op_kernel/compute/a8w4/a8w4_direct_schedule.h"
#include "common/const_args.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/schedule/gmm_schedule.hpp"

class Gmm1 {
public:
    AICORE inline void Init(
        GM_ADDR weight1GM, GM_ADDR weightScale1GM, GM_ADDR expertTokenNumsGM, GM_ADDR workspaceGM,
        const __gm__ MegaMoeTilingData* tilingData);
    template <typename Pipeline>
    AICORE inline GmmClaimedTask ProcessFixed(uint32_t groupLocalId, uint32_t groupSize, Pipeline& gmmPipeline);

private:
    AICORE inline uint32_t CoreLoops(uint32_t currentM) const { return GmmCommonCoreLoops(currentM, outputN_); }
    AICORE inline uint32_t StartLoopIdx(uint32_t startCoreIdx) const
    {
        return GmmCommonStartLoopIdx(coreIdx_, coreNum_, startCoreIdx);
    }
    AICORE inline void WaitExpertCountReady() const
    {
        auto* ready = Gmm1ExpertCountReadySlot(workspaceGM_, tilingData_, coreIdx_);
        while (static_cast<int32_t>(ld_dev(const_cast<__gm__ int32_t*>(ready), 0)) < kMegaMoeFixedGmm1CountReadyMarker)
            EpochPollBackoff();
    }
    AICORE inline uint32_t CurrentM(uint32_t expert) const
    {
        __gm__ int32_t* counts = UsesPairedExpertCounts(tilingData_) ?
                                     PairedExpertCounts(workspaceGM_, tilingData_, coreIdx_) :
                                     expertTokenNumsPtr_;
        return static_cast<uint32_t>(ld_dev(counts + static_cast<uint64_t>(expert), 0));
    }

    struct DirectWaveAssignment {
        MegaMoeGmmTask task;
        GmmCommonTileInfo tileInfo;
    };

    class DirectWaveCursor {
    public:
        AICORE inline void Init(Gmm1* owner, uint32_t waveEnd)
        {
            owner_ = owner;
            waveEnd_ = waveEnd;
            uniformFastPathEnabled_ = UsesPairedExpertCounts(owner_->tilingData_);
            SetCoreTileBalancerRange(tileBalancer_, 0U, owner_->coreNum_);
        }

        AICORE inline bool Advance()
        {
            while (expertLoaded_ || expert_ < waveEnd_) {
                if (!expertLoaded_) {
                    currentM_ = owner_->CurrentM(expert_);
                    coreLoops_ = owner_->CoreLoops(currentM_);
                    if (!uniformFastPathEnabled_) {
                        startCoreIdx_ = SelectCoreTileStart(tileBalancer_, coreLoops_);
                    } else if (!uniformCoreLoopsValid_) {
                        uniformCoreLoops_ = coreLoops_;
                        uniformCoreLoopsValid_ = true;
                        startCoreIdx_ = SelectCoreTileStart(tileBalancer_, coreLoops_);
                    } else if (uniformSchedulePrefix_ && coreLoops_ == uniformCoreLoops_) {
                        startCoreIdx_ = tileBalancer_.cursorPhysical - tileBalancer_.activeBase;
                    } else {
                        uniformSchedulePrefix_ = false;
                        startCoreIdx_ = SelectCoreTileStart(tileBalancer_, coreLoops_);
                    }
                    nextLoopIdx_ = owner_->StartLoopIdx(startCoreIdx_);
                    expertLoaded_ = true;
                }
                if (nextLoopIdx_ < coreLoops_) {
                    const uint32_t loopIdx = nextLoopIdx_;
                    nextLoopIdx_ += owner_->coreNum_;
                    current_.tileInfo = owner_->BuildTileInfo(currentM_, loopIdx);
                    current_.task.flags = kGmmTaskFlagNormal;
                    current_.task.expert = expert_;
                    current_.task.expertBase = expertBase_;
                    current_.task.currentM = currentM_;
                    current_.task.blockM = current_.tileInfo.blockM;
                    current_.task.blockN = current_.tileInfo.blockN;
                    return true;
                }
                CommitCoreTileAssignment(tileBalancer_, startCoreIdx_, coreLoops_);
                expertBase_ += currentM_;
                ++expert_;
                expertLoaded_ = false;
            }
            return false;
        }

        AICORE inline const DirectWaveAssignment& Current() const { return current_; }

    private:
        Gmm1* owner_ = nullptr;
        MegaMoeCoreTileBalancer tileBalancer_;
        DirectWaveAssignment current_;
        uint32_t waveEnd_ = 0U;
        uint32_t expert_ = 0U;
        uint32_t expertBase_ = 0U;
        uint32_t currentM_ = 0U;
        uint32_t coreLoops_ = 0U;
        uint32_t startCoreIdx_ = 0U;
        uint32_t nextLoopIdx_ = 0U;
        uint32_t uniformCoreLoops_ = 0U;
        bool expertLoaded_ = false;
        bool uniformFastPathEnabled_ = false;
        bool uniformCoreLoopsValid_ = false;
        bool uniformSchedulePrefix_ = true;
    };

    AICORE inline void WaitDispatchTileReady(uint32_t expert, const GmmCommonTileInfo& tileInfo) const
    {
        volatile __gm__ int32_t* slot = DispatchReadyCountSlot(workspaceGM_, tilingData_, expert, tileInfo.blockM);
        uint32_t observed = static_cast<uint32_t>(ld_dev(const_cast<__gm__ int32_t*>(slot), 0));
        if (observed != tileInfo.actualM) {
            do {
                EpochPollBackoff();
                observed = static_cast<uint32_t>(ld_dev(const_cast<__gm__ int32_t*>(slot), 0));
            } while (observed != tileInfo.actualM);
        }
    }
    template <typename Pipeline>
    AICORE inline void BuildGmmPairRuns(
        const MegaMoeGmmTask& task, const GmmCommonTileInfo& tileInfo, uint32_t dataSlotBase, uint32_t scaleSlotBase,
        typename Pipeline::TileRun& firstPairRun, typename Pipeline::TileRun& secondPairRun) const
    {
        // Preserve the task/ticket geometry: one task still produces tileInfo.actualN SwiGLU columns.
        // Only the two internal MMADs change from [first 256], [second 256] to
        // [first 128 | second 128], [first 128 | second 128].
        // Host tiling guarantees a full or half-width Gate/Up tile.
        const uint32_t concatHalfN = tileInfo.actualN / 2U;

        const uint32_t scaleLeadingDim = problemK_ / kMegaMoeMxGroupSize;
        const uint32_t packedStride = tilingData_->dispatchTiling.gmm1InputStrideBytes;
        const uint32_t aStride = packedStride != 0U ? packedStride : problemK_;
        const uint32_t scaleStride = packedStride != 0U ? packedStride : scaleLeadingDim;
        firstPairRun = BuildGmmTileRun<!std::is_same_v<Pipeline, A8W4Pipeline>>(
            task, tileInfo, gmAPtr_, gmAScalePtr_, weight1Ptr_, weightScale1Ptr_, problemK_, problemN_, aStride,
            scaleStride, dataSlotBase, scaleSlotBase);
        firstPairRun.concatStrideN = outputN_;

        secondPairRun = firstPairRun;
        if constexpr (!std::is_same_v<Pipeline, A8W4Pipeline>) {
            secondPairRun.gmB += static_cast<uint64_t>(concatHalfN) * problemK_;
        }
        secondPairRun.gmBScale += static_cast<uint64_t>(concatHalfN) * scaleLeadingDim;
        secondPairRun.dataSlotBase = Pipeline::AdvanceDataSlotBase(dataSlotBase, problemK_, task.currentM);
        secondPairRun.scaleSlotBase = Pipeline::AdvanceScaleSlotBase(scaleSlotBase, problemK_, task.currentM);
    }
    AICORE inline GmmCommonTileInfo BuildTileInfo(uint32_t currentM, uint32_t loopIdx) const
    {
        return GmmCommonBuildTileInfo(currentM, outputN_, loopIdx);
    }
    AICORE inline void RunW4DirectExpert(
        A8W4Pipeline& pipeline, Gmm1SwigluCvPipe& cvPipe, uint32_t expert, uint32_t expertBase, uint32_t rows,
        uint32_t first, uint32_t stride, bool implicitControl, bool lastLocalRange = false);
    AICORE inline GmmClaimedTask ProcessW4Direct(A8W4Pipeline& pipeline, Gmm1SwigluCvPipe& cvPipe);
    template <typename Pipeline>
    AICORE inline GmmClaimedTask ProcessDirectWave0(Gmm1SwigluCvPipe& cvPipe, Pipeline& gmmPipeline);
    AICORE inline GmmClaimedTask WaitGmm1Successor(
        GmmMailboxConsumerCursor& mailboxCursor, GmmMailboxTicketProbe* successorProbe, uint32_t dataSlotBase,
        uint32_t scaleSlotBase);
    template <typename Pipeline>
    AICORE inline GmmClaimedTask ProcessMailbox(
        Pipeline& gmmPipeline, Gmm1SwigluCvPipe& cvPipe, const GmmClaimedTask& initialTask);

    GM_ADDR workspaceGM_ = nullptr;
    const __gm__ MegaMoeTilingData* tilingData_ = nullptr;

    __gm__ float8_e4m3_t* gmAPtr_ = nullptr;
    __gm__ float8_e8m0_t* gmAScalePtr_ = nullptr;
    __gm__ float8_e4m3_t* weight1Ptr_ = nullptr;
    __gm__ float8_e8m0_t* weightScale1Ptr_ = nullptr;
    __gm__ int32_t* expertTokenNumsPtr_ = nullptr;

    uint32_t problemK_ = 0;
    uint32_t problemN_ = 0;
    uint32_t outputN_ = 0;
    uint32_t expertPerRank_ = 0;
    uint32_t coreIdx_ = 0;
    uint32_t coreNum_ = 1;
};

AICORE inline void Gmm1::Init(
    GM_ADDR weight1GM, GM_ADDR weightScale1GM, GM_ADDR expertTokenNumsGM, GM_ADDR workspaceGM,
    const __gm__ MegaMoeTilingData* tilingData)
{
    workspaceGM_ = workspaceGM;
    tilingData_ = tilingData;

    problemK_ = tilingData_->megaMoeInfo.K;
    problemN_ = tilingData_->megaMoeInfo.N;
    outputN_ = problemN_ / 2U;
    expertPerRank_ = tilingData_->megaMoeInfo.expertPerRank;
    expertTokenNumsPtr_ = reinterpret_cast<__gm__ int32_t*>(expertTokenNumsGM);

    gmAPtr_ = reinterpret_cast<__gm__ float8_e4m3_t*>(workspaceGM + tilingData_->dispatchTiling.gmAOffset);
    gmAScalePtr_ = reinterpret_cast<__gm__ float8_e8m0_t*>(workspaceGM + tilingData_->dispatchTiling.gmAScaleOffset);
    weight1Ptr_ = reinterpret_cast<__gm__ float8_e4m3_t*>(weight1GM);
    weightScale1Ptr_ = reinterpret_cast<__gm__ float8_e8m0_t*>(weightScale1GM);
}
template <typename Pipeline>
AICORE inline GmmClaimedTask Gmm1::ProcessFixed(uint32_t groupLocalId, uint32_t groupSize, Pipeline& gmmPipeline)
{
    coreIdx_ = groupLocalId;
    coreNum_ = groupSize;
    Gmm1SwigluCvPipe cvPipe;
    cvPipe.producerRequiresInitialFree = UsesPairedExpertCounts(tilingData_);
    cvPipe.priorityPayload = PriorityCvAt(workspaceGM_, tilingData_, coreIdx_, PriorityCvKind::Gmm1Payload);
    cvPipe.priorityControl = PriorityCvAt(workspaceGM_, tilingData_, coreIdx_, PriorityCvKind::Gmm1Control);
    if constexpr (std::is_same_v<Pipeline, A8W4Pipeline>) {
        return ProcessW4Direct(gmmPipeline, cvPipe);
    } else {
        WaitExpertCountReady();
        const GmmClaimedTask first = ProcessDirectWave0(cvPipe, gmmPipeline);
        auto result = ProcessMailbox(gmmPipeline, cvPipe, first);
        return result;
    }
}

// Reserve GMM2 work during the final local Up MMAD. For DSV4.1
// K=5120 this means 20 of the 40 K128 subtiles remain at the probe
// position. The reservation is not a consumed ticket or data-ready marker.
struct W4Gmm1EntryProbe {
    GM_ADDR workspace;
    const __gm__ MegaMoeTilingData* tiling;
    uint32_t core;
    bool notified = false;
    AICORE inline void Notify()
    {
        if (!notified) {
            W4Gmm2PcConsumer<false>::NotifyEntry(workspace, tiling, core);
            notified = true;
        }
    }
    AICORE inline void ProbeProgress(uint32_t kTile, uint32_t count)
    {
        constexpr uint32_t kLeadKTiles = 20U;
        const uint32_t threshold = count > kLeadKTiles ? count - kLeadKTiles : 0U;
        if (!notified && count != 0U && kTile >= threshold)
            Notify();
    }
    AICORE inline void Probe() { Notify(); }
};

AICORE inline void Gmm1::RunW4DirectExpert(
    A8W4Pipeline& pipeline, Gmm1SwigluCvPipe& cvPipe, uint32_t expert, uint32_t expertBase, uint32_t rows,
    uint32_t first, uint32_t stride, bool implicitControl, bool lastLocalRange)
{
    const uint32_t loops = CoreLoops(rows);
    uint32_t readyM = UINT32_MAX;
    for (uint32_t loop = first; loop < loops; loop += stride) {
        const auto tile = BuildTileInfo(rows, loop);
        MegaMoeGmmTask task{};
        task.flags = kGmmTaskFlagNormal;
        task.expert = expert;
        task.expertBase = expertBase;
        task.currentM = rows;
        task.blockM = tile.blockM;
        task.blockN = tile.blockN;
        A8W4Pipeline::TileRun firstRun, secondRun;
        BuildGmmPairRuns<A8W4Pipeline>(task, tile, 0U, 0U, firstRun, secondRun);
        if (readyM != tile.blockM) {
            WaitDispatchTileReady(expert, tile);
            readyM = tile.blockM;
        }
        if (!implicitControl)
            Gmm1CvControl::Publish(cvPipe, task);
        if (lastLocalRange && loops - loop <= stride) {
            W4Gmm1EntryProbe probe{workspaceGM_, tilingData_, coreIdx_};
            pipeline.ComputePairDirect(cvPipe, firstRun, secondRun, probe);
        } else {
            A8W4Mmad::NoopPanelProbe probe;
            pipeline.ComputePairDirect(cvPipe, firstRun, secondRun, probe);
        }
    }
}

AICORE inline GmmClaimedTask Gmm1::ProcessW4Direct(A8W4Pipeline& pipeline, Gmm1SwigluCvPipe& cvPipe)
{
    W4DirectSchedule<false> schedule;
    W4DirectExpertRange range;
    schedule.Init(workspaceGM_, tilingData_, coreIdx_, reinterpret_cast<GM_ADDR>(expertTokenNumsPtr_));
    schedule.BeginGmm1();
    bool hasRange = schedule.NextGmm1(range);
    while (hasRange) {
        if (schedule.CanLookAheadGmm1Tail() && range.first < CoreLoops(range.rows)) {
            // Consume the existing deterministic schedule only once. Cache
            // the next owned range; skip ranges with no local tiles. Unlike
            // checking expert==E-1, this handles empty trailing experts and
            // the round-robin ownership of the actual last local tile.
            W4DirectExpertRange next;
            bool hasNext = false;
            while (schedule.NextGmm1(next)) {
                if (next.first < CoreLoops(next.rows)) {
                    hasNext = true;
                    break;
                }
            }
            RunW4DirectExpert(
                pipeline, cvPipe, range.expert, range.expertBase, range.rows, range.first, range.stride,
                range.implicitControl, !hasNext);
            if (hasNext)
                range = next;
            hasRange = hasNext;
        } else {
            RunW4DirectExpert(
                pipeline, cvPipe, range.expert, range.expertBase, range.rows, range.first, range.stride,
                range.implicitControl);
            hasRange = schedule.NextGmm1(range);
        }
    }

    Gmm1CvControl::Publish(cvPipe, GmmStageEndControl());

    pipe_barrier(PIPE_ALL);
    PublishScalarEpoch(
        FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncGmm1ArrivalBase + coreIdx_),
        kMegaMoeFixedGmm1DoneMarker);
    return {};
}

AICORE inline GmmClaimedTask Gmm1::WaitGmm1Successor(
    GmmMailboxConsumerCursor& mailboxCursor, GmmMailboxTicketProbe* successorProbe, uint32_t dataSlotBase,
    uint32_t scaleSlotBase)
{
    const __gm__ MegaMoeGmmMailboxTiling& mailbox = tilingData_->gmmSchedulerTiling.mailbox;
    GmmClaimedTask next = WaitGmmMailboxTask(
        workspaceGM_, mailbox, tilingData_->gmmSchedulerTiling.gmm1, kGmmMailboxFirstTaskTicket, coreIdx_,
        mailboxCursor, GmmTaskStage::kGmm1, successorProbe);
    if (next.stageTransition) {
        next = ResolveGmmMailboxStageTransition(
            workspaceGM_, tilingData_->gmmSchedulerTiling.gmm2, mailbox.gmm2TicketBase, next);
    }
    if (!next.valid) {
        return next;
    }

    next.dataSlotBase = dataSlotBase;
    next.scaleSlotBase = scaleSlotBase;
    return next;
}

template <typename Pipeline>
AICORE inline GmmClaimedTask Gmm1::ProcessDirectWave0(Gmm1SwigluCvPipe& cvPipe, Pipeline& gmmPipeline)
{
    GmmClaimedTask successor;
    const __gm__ MegaMoeFixedGroupTiling& fixed = tilingData_->fixedGroupTiling;
    const uint32_t directEnd = fixed.gmm1FullAicEnd;
    coreNum_ = fixed.physicalAicNum;
    DirectWaveCursor directCursor;
    directCursor.Init(this, directEnd);
    const bool hasDirectAssignment = directCursor.Advance();

    const __gm__ MegaMoeGmmMailboxTiling& mailbox = tilingData_->gmmSchedulerTiling.mailbox;
    GmmMailboxConsumerCursor mailboxCursor;
    if (!hasDirectAssignment) {
        PublishGmmMailboxDirectEnd(workspaceGM_, mailbox, coreIdx_);
        GmmMailboxTicketProbe successorProbe;
        ProbeGmmMailboxSuccessorTicket(workspaceGM_, mailbox, coreIdx_, kGmmMailboxGmm1DirectEndTicket, successorProbe);
        return WaitGmm1Successor(mailboxCursor, &successorProbe, 0U, 0U);
    }

    uint32_t readyExpert = UINT32_MAX;
    uint32_t readyBlockM = UINT32_MAX;
    while (true) {
        const DirectWaveAssignment assignment = directCursor.Current();
        const MegaMoeGmmTask task = assignment.task;
        const GmmCommonTileInfo tileInfo = assignment.tileInfo;
        typename Pipeline::TileRun firstPairRun;
        typename Pipeline::TileRun secondPairRun;
        if (readyExpert != task.expert || readyBlockM != tileInfo.blockM) {
            WaitDispatchTileReady(task.expert, tileInfo);
            readyExpert = task.expert;
            readyBlockM = tileInfo.blockM;
        }
        BuildGmmPairRuns<Pipeline>(task, tileInfo, 0U, 0U, firstPairRun, secondPairRun);
        GmmDirectWaveNextAssignmentProbe<DirectWaveCursor> panelProbe(
            workspaceGM_, mailbox, coreIdx_, kGmmMailboxGmm1DirectEndTicket, directCursor, GmmTaskStage::kGmm1);
        gmmPipeline.ComputePairDirect(cvPipe, firstPairRun, secondPairRun, panelProbe);
        const bool finalLocalTile = !panelProbe.HasNextAssignment();
        const uint32_t nextDataSlotBase =
            Pipeline::AdvanceDataSlotBase(secondPairRun.dataSlotBase, problemK_, secondPairRun.problemM);
        const uint32_t nextScaleSlotBase =
            Pipeline::AdvanceScaleSlotBase(secondPairRun.scaleSlotBase, problemK_, secondPairRun.problemM);
        GmmMailboxTicketProbe* successorProbe = panelProbe.SuccessorProbe();
        if (finalLocalTile && successorProbe->ready) {
            successor = WaitGmm1Successor(mailboxCursor, successorProbe, nextDataSlotBase, nextScaleSlotBase);
        }
        gmmPipeline.PublishSecondPairDirect(cvPipe, secondPairRun);
        if (finalLocalTile && successor.ticket == kGmmMailboxEmptyTicket) {
            successor = WaitGmm1Successor(mailboxCursor, successorProbe, nextDataSlotBase, nextScaleSlotBase);
        }
        if (finalLocalTile) {
            break;
        }
    }
    return successor;
}

template <typename Pipeline>
AICORE inline GmmClaimedTask Gmm1::ProcessMailbox(
    Pipeline& gmmPipeline, Gmm1SwigluCvPipe& cvPipe, const GmmClaimedTask& initialTask)
{
    GmmClaimedTask controlResult;
    const __gm__ MegaMoeGmmMailboxTiling& mailbox = tilingData_->gmmSchedulerTiling.mailbox;
    uint32_t dataSlotBase = initialTask.dataSlotBase;
    uint32_t scaleSlotBase = initialTask.scaleSlotBase;

    GmmMailboxConsumerCursor mailboxCursor = initialTask.mailboxCursor;
    GmmClaimedTask current;
    if (initialTask.ticket != kGmmMailboxEmptyTicket) {
        current = initialTask;
    } else {
        current = WaitGmmMailboxTask(
            workspaceGM_, mailbox, tilingData_->gmmSchedulerTiling.gmm1, kGmmMailboxFirstTaskTicket, coreIdx_,
            mailboxCursor, GmmTaskStage::kGmm1, nullptr);
    }
    if (current.stageTransition) {
        current = ResolveGmmMailboxStageTransition(
            workspaceGM_, tilingData_->gmmSchedulerTiling.gmm2, mailbox.gmm2TicketBase, current);
    }
    const bool initialIsGmm2 = current.ticket >= mailbox.gmm2TicketBase && current.ticket < kGmmMailboxTerminalTicket;
    if (current.valid && !initialIsGmm2) {
        Gmm1CvControl::Publish(cvPipe, current.task);
    }
    while (current.valid && !initialIsGmm2) {
        const MegaMoeGmmTask currentTask = current.task;
        const GmmCommonTileInfo tileInfo =
            GmmCommonBuildTileInfoFromCoord(currentTask.currentM, outputN_, currentTask.blockM, currentTask.blockN);
        typename Pipeline::TileRun firstPairRun;
        typename Pipeline::TileRun secondPairRun;
        BuildGmmPairRuns<Pipeline>(currentTask, tileInfo, dataSlotBase, scaleSlotBase, firstPairRun, secondPairRun);
        GmmMailboxPanelProbe panelProbe(
            workspaceGM_, mailbox, coreIdx_, current.ticket, GmmTaskStage::kGmm1, &mailboxCursor.progressSeq);
        gmmPipeline.ComputePairDirect(cvPipe, firstPairRun, secondPairRun, panelProbe);
        const uint32_t nextDataSlotBase =
            Pipeline::AdvanceDataSlotBase(secondPairRun.dataSlotBase, problemK_, secondPairRun.problemM);
        const uint32_t nextScaleSlotBase =
            Pipeline::AdvanceScaleSlotBase(secondPairRun.scaleSlotBase, problemK_, secondPairRun.problemM);
        GmmMailboxTicketProbe* successorProbe = panelProbe.SuccessorProbe();
        GmmClaimedTask next;
        if (successorProbe->ready) {
            next = WaitGmm1Successor(mailboxCursor, successorProbe, nextDataSlotBase, nextScaleSlotBase);
        }
        gmmPipeline.PublishSecondPairDirect(cvPipe, secondPairRun);
        if (next.ticket == kGmmMailboxEmptyTicket) {
            next = WaitGmm1Successor(mailboxCursor, successorProbe, nextDataSlotBase, nextScaleSlotBase);
        }
        const bool nextIsGmm2 = next.ticket >= mailbox.gmm2TicketBase && next.ticket < kGmmMailboxTerminalTicket;
        if (next.valid && !nextIsGmm2) {
            Gmm1CvControl::Publish(cvPipe, next.task);
        }
        dataSlotBase = nextDataSlotBase;
        scaleSlotBase = nextScaleSlotBase;
        current = next;
        if (nextIsGmm2) {
            break;
        }
    }
    {
        Gmm1CvControl::Publish(cvPipe, GmmStageEndControl());
    }
    current.mailboxCursor = mailboxCursor;
    controlResult = current;
    // Group1 reaches this point only after resolving its GMM1-to-GMM2 handoff.
    pipe_barrier(PIPE_ALL);
    PublishScalarEpoch(
        FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncGmm1ArrivalBase + coreIdx_),
        kMegaMoeFixedGmm1DoneMarker);
    return controlResult;
}

#endif // DISPATCH_MEGA_COMBINE_GMM1_H
