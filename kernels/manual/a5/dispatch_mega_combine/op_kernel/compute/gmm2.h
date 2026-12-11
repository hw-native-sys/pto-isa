/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_GMM2_H
#define DISPATCH_MEGA_COMBINE_GMM2_H

#include "kernel_operator.h"

#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/cv/cv_pipe.h"
#include "op_kernel/compute/gmm_common.h"
#include "op_kernel/compute/a8w4/a8w4_pipeline.h"
#include "op_kernel/schedule/gmm_task_queue_device.h"
#include "op_kernel/compute/a8w4/a8w4_direct_schedule.h"
#include "common/const_args.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/schedule/gmm_schedule.hpp"

class Gmm2 {
public:
    AICORE inline void Init(
        GM_ADDR weight2GM, GM_ADDR weightScale2GM, GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData);
    template <typename Pipeline>
    AICORE inline void ProcessFixed(uint32_t physicalBlockId, Pipeline& gmmPipeline, GmmClaimedTask initialTask = {});

private:
    template <typename Pipeline>
    AICORE inline typename Pipeline::TileRun BuildGmmRun(
        const MegaMoeGmmTask& task, const GmmCommonTileInfo& tileInfo, uint32_t dataSlotBase,
        uint32_t scaleSlotBase) const
    {
        return BuildGmmTileRun<!std::is_same_v<Pipeline, A8W4Pipeline>>(
            task, tileInfo, gmSwigluAPtr_, gmSwigluScalePtr_, weight2Ptr_, weightScale2Ptr_, inputK_, outputN_, inputK_,
            inputK_ / kMegaMoeMxGroupSize, dataSlotBase, scaleSlotBase);
    }

    struct InputReadyCache {
        uint32_t expert = UINT32_MAX;
    };

    AICORE inline void AcquireInputReady(const MegaMoeGmmTask& task, InputReadyCache& cache) const
    {
        if (cache.expert == task.expert) {
            return;
        }
        const __gm__ MegaMoeGmmQueueTiling& queue = tilingData_->gmmSchedulerTiling.gmm2;
        __gm__ int32_t* slot = GmmExpertDependencySlot(workspaceGM_, queue, task.expert);
        const uint32_t expected = GmmCommonCoreLoops(task.currentM, inputK_);
        uint32_t observed = static_cast<uint32_t>(ld_dev(slot, 0));
        if (observed < expected) {
            do {
                GmmPollBackoff();
                observed = static_cast<uint32_t>(ld_dev(slot, 0));
            } while (observed < expected);
        }
        dsb(DSB_DDR);
        cache.expert = task.expert;
    }
    AICORE inline void ProcessW4Pc(A8W4Pipeline& pipeline, Gmm2CombineCvPipe& cvPipe);
    template <typename Pipeline>
    AICORE inline void Finish(Pipeline& pipeline, Gmm2CombineCvPipe& cvPipe);
    AICORE inline GmmClaimedTask WaitGmm2Successor(
        GmmMailboxConsumerCursor& mailboxCursor, GmmMailboxTicketProbe* successorProbe, uint32_t dataSlotBase,
        uint32_t scaleSlotBase);
    template <typename Pipeline>
    AICORE inline void ProcessMailbox(GmmClaimedTask initialTask, Pipeline& gmmPipeline, Gmm2CombineCvPipe& cvPipe);

    GM_ADDR workspaceGM_ = nullptr;
    const __gm__ MegaMoeTilingData* tilingData_ = nullptr;

    __gm__ float8_e4m3_t* gmSwigluAPtr_ = nullptr;
    __gm__ float8_e8m0_t* gmSwigluScalePtr_ = nullptr;
    __gm__ float8_e4m3_t* weight2Ptr_ = nullptr;
    __gm__ float8_e8m0_t* weightScale2Ptr_ = nullptr;

    uint32_t inputK_ = 0;
    uint32_t outputN_ = 0;
    uint32_t physicalBlockId_ = 0;
};

AICORE inline void Gmm2::Init(
    GM_ADDR weight2GM, GM_ADDR weightScale2GM, GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    workspaceGM_ = workspaceGM;
    tilingData_ = tilingData;

    const uint32_t problemN = tilingData_->megaMoeInfo.N;
    const uint32_t problemK = tilingData_->megaMoeInfo.K;
    inputK_ = problemN / 2U;
    outputN_ = problemK;

    gmSwigluAPtr_ = reinterpret_cast<__gm__ float8_e4m3_t*>(workspaceGM + tilingData_->swigluTiling.gmSwigluAOffset);
    gmSwigluScalePtr_ =
        reinterpret_cast<__gm__ float8_e8m0_t*>(workspaceGM + tilingData_->swigluTiling.gmSwigluScaleOffset);
    weight2Ptr_ = reinterpret_cast<__gm__ float8_e4m3_t*>(weight2GM);
    weightScale2Ptr_ = reinterpret_cast<__gm__ float8_e8m0_t*>(weightScale2GM);
}

template <typename Pipeline>
AICORE inline void Gmm2::ProcessFixed(uint32_t physicalBlockId, Pipeline& gmmPipeline, GmmClaimedTask initialTask)
{
    physicalBlockId_ = physicalBlockId;
    Gmm2CombineCvPipe cvPipe;
    cvPipe.priorityPayload = PriorityCvAt(workspaceGM_, tilingData_, physicalBlockId, PriorityCvKind::Gmm2Payload);
    cvPipe.priorityControl = PriorityCvAt(workspaceGM_, tilingData_, physicalBlockId, PriorityCvKind::Gmm2Control);
    if constexpr (std::is_same_v<Pipeline, A8W4Pipeline>) {
        ProcessW4Pc(gmmPipeline, cvPipe);
    } else {
        ProcessMailbox(initialTask, gmmPipeline, cvPipe);
    }
}

AICORE inline void Gmm2::ProcessW4Pc(A8W4Pipeline& pipeline, Gmm2CombineCvPipe& cvPipe)
{
    InputReadyCache cache;
    W4Gmm2PcConsumer<false> pc;
    pc.Init(workspaceGM_, tilingData_, physicalBlockId_);
    MegaMoeGmmTask task;
    while (pc.Next(task)) {
        const auto tile = GmmCommonBuildTileInfoFromCoord(task.currentM, outputN_, task.blockM, task.blockN);
        const auto run = BuildGmmRun<A8W4Pipeline>(task, tile, 0U, 0U);
        AcquireInputReady(task, cache);
        Gmm2CvControl::Publish(cvPipe, task);
        A8W4Mmad::NoopPanelProbe probe;
        pipeline.ComputeGmm2Direct(cvPipe, run, probe);
    }
    Finish(pipeline, cvPipe);
}

template <typename Pipeline>
AICORE inline void Gmm2::Finish(Pipeline& pipeline, Gmm2CombineCvPipe& cvPipe)
{
    pipeline.SynchronizeBlock();
    Gmm2CombineProducerDrainWave(cvPipe);
    Gmm2CvControl::Publish(cvPipe, GmmStageEndControl());
    Gmm2CombineControlProducerDrain(cvPipe);
    pipe_barrier(PIPE_FIX);
}

AICORE inline GmmClaimedTask Gmm2::WaitGmm2Successor(
    GmmMailboxConsumerCursor& mailboxCursor, GmmMailboxTicketProbe* successorProbe, uint32_t dataSlotBase,
    uint32_t scaleSlotBase)
{
    const __gm__ MegaMoeGmmMailboxTiling& mailbox = tilingData_->gmmSchedulerTiling.mailbox;
    GmmClaimedTask next = WaitGmmMailboxTask(
        workspaceGM_, mailbox, tilingData_->gmmSchedulerTiling.gmm2, mailbox.gmm2TicketBase, physicalBlockId_,
        mailboxCursor, GmmTaskStage::kGmm2, successorProbe);
    if (!next.valid) {
        return next;
    }

    next.dataSlotBase = dataSlotBase;
    next.scaleSlotBase = scaleSlotBase;
    return next;
}

template <typename Pipeline>
AICORE inline void Gmm2::ProcessMailbox(GmmClaimedTask initialTask, Pipeline& gmmPipeline, Gmm2CombineCvPipe& cvPipe)
{
    const __gm__ MegaMoeGmmMailboxTiling& mailbox = tilingData_->gmmSchedulerTiling.mailbox;
    uint32_t dataSlotBase = initialTask.dataSlotBase;
    uint32_t scaleSlotBase = initialTask.scaleSlotBase;
    GmmMailboxConsumerCursor mailboxCursor = initialTask.mailboxCursor;
    GmmClaimedTask current = initialTask;
    if (current.ticket == kGmmMailboxEmptyTicket) {
        current = WaitGmmMailboxTask(
            workspaceGM_, mailbox, tilingData_->gmmSchedulerTiling.gmm2, mailbox.gmm2TicketBase, physicalBlockId_,
            mailboxCursor, GmmTaskStage::kGmm2, nullptr);
    }
    InputReadyCache inputReadyCache;
    bool firstTask = true;
    while (current.valid) {
        const MegaMoeGmmTask currentTask = current.task;
        AcquireInputReady(currentTask, inputReadyCache);
        const GmmCommonTileInfo tileInfo =
            GmmCommonBuildTileInfoFromCoord(currentTask.currentM, outputN_, currentTask.blockM, currentTask.blockN);
        const typename Pipeline::TileRun currentRun =
            BuildGmmRun<Pipeline>(currentTask, tileInfo, dataSlotBase, scaleSlotBase);
        GmmMailboxPanelProbe panelProbe(
            workspaceGM_, mailbox, physicalBlockId_, current.ticket, GmmTaskStage::kGmm2, &mailboxCursor.progressSeq);
        gmmPipeline.ComputeDirect(currentRun, panelProbe);

        if (firstTask) {
            Gmm2CvControl::Publish(cvPipe, currentTask);
            firstTask = false;
        }
        const uint32_t nextDataSlotBase =
            Pipeline::AdvanceDataSlotBase(currentRun.dataSlotBase, inputK_, currentRun.problemM);
        const uint32_t nextScaleSlotBase =
            Pipeline::AdvanceScaleSlotBase(currentRun.scaleSlotBase, inputK_, currentRun.problemM);
        GmmMailboxTicketProbe* successorProbe = panelProbe.SuccessorProbe();
        GmmClaimedTask next;
        if (successorProbe->ready) {
            next = WaitGmm2Successor(mailboxCursor, successorProbe, nextDataSlotBase, nextScaleSlotBase);
        }
        gmmPipeline.EnqueueDirectReserved(cvPipe, tileInfo.actualM, tileInfo.actualN);
        gmmPipeline.DrainDirectStore();
        gmmPipeline.RecordDirect(cvPipe);
        if (next.ticket == kGmmMailboxEmptyTicket) {
            next = WaitGmm2Successor(mailboxCursor, successorProbe, nextDataSlotBase, nextScaleSlotBase);
        }
        if (next.valid) {
            Gmm2CvControl::Publish(cvPipe, next.task);
        }
        dataSlotBase = nextDataSlotBase;
        scaleSlotBase = nextScaleSlotBase;
        current = next;
    }
    Finish(gmmPipeline, cvPipe);
    if (current.ticket != kGmmMailboxEmptyTicket) {
        PublishGmmMailboxProgress(workspaceGM_, mailbox, physicalBlockId_, mailboxCursor.progressSeq);
    }
}

#endif // DISPATCH_MEGA_COMBINE_GMM2_H
