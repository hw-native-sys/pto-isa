/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_H
#define DISPATCH_MEGA_COMBINE_H

#include "kernel_operator.h"

#include "op_kernel/schedule/aicpu_device.h"
#include "op_kernel/compute/a8w4/a8w4_device.h"
#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/comm/hccl_window.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"

#if defined(__DAV_VEC__)
#include "op_kernel/combine/combine.h"
#include "op_kernel/combine/combine_urma.h"
#include "op_kernel/dispatch/dispatch.h"
#include "op_kernel/dispatch/front_reorder.h"
#include "op_kernel/compute/swiglu.h"
#include "op_kernel/topk/priority_topk.h"
#include "op_kernel/compute/a8w4/a8w4_direct_schedule.h"
#endif

#if defined(__DAV_CUBE__)
#include "op_kernel/compute/gmm1.h"
#include "op_kernel/compute/gmm2.h"
#endif

template <typename CType_>
class MegaMoe {
public:
    __aicore__ inline void Init(
        GM_ADDR xGM, GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR expertIdGM, GM_ADDR weightScale1GM,
        GM_ADDR weightScale2GM, GM_ADDR probs, GM_ADDR outGM, GM_ADDR expertTokenNums, GM_ADDR workspaceGM,
        const __gm__ MegaMoeTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessFixedGroups();
#if defined(__DAV_VEC__)
    __aicore__ inline void ProcessPrioritySimd();
    __aicore__ inline void ProcessExclusiveTopk(uint32_t worker, uint32_t workerCount);
#endif
#if defined(__DAV_CUBE__)
    template <typename Pipeline>
    __aicore__ inline GmmClaimedTask ProcessFixedGmm1(uint32_t physicalBlockId, Pipeline& gmmPipeline);
    template <typename Pipeline>
    __aicore__ inline void ProcessFixedGmm2(
        uint32_t physicalBlockId, Pipeline& gmmPipeline, const GmmClaimedTask& initialTask);
#endif

    GM_ADDR xGM_ = nullptr;
    GM_ADDR weight1GM_ = nullptr;
    GM_ADDR weight2GM_ = nullptr;
    GM_ADDR weightScale1GM_ = nullptr;
    GM_ADDR weightScale2GM_ = nullptr;
    GM_ADDR expertIdGM_ = nullptr;
    GM_ADDR expertTokenNumsGM_ = nullptr;
    GM_ADDR workspaceGM_ = nullptr;
    GM_ADDR probsGM_ = nullptr;
    GM_ADDR outGM_ = nullptr;
    const __gm__ MegaMoeTilingData* tilingData_ = nullptr;
};

template <typename CType_>
__aicore__ inline void MegaMoe<CType_>::Init(
    GM_ADDR xGM, GM_ADDR weight1GM, GM_ADDR weight2GM, GM_ADDR expertIdGM, GM_ADDR weightScale1GM,
    GM_ADDR weightScale2GM, GM_ADDR probs, GM_ADDR outGM, GM_ADDR expertTokenNums, GM_ADDR workspaceGM,
    const __gm__ MegaMoeTilingData* tilingData)
{
    xGM_ = xGM;
    weight1GM_ = weight1GM;
    weight2GM_ = weight2GM;
    weightScale1GM_ = weightScale1GM;
    weightScale2GM_ = weightScale2GM;
    expertIdGM_ = expertIdGM;
    expertTokenNumsGM_ = expertTokenNums;
    workspaceGM_ = workspaceGM;
    probsGM_ = probs;
    outGM_ = outGM;
    tilingData_ = tilingData;
}

#if defined(__DAV_CUBE__)
template <typename CType_>
template <typename Pipeline>
__aicore__ inline GmmClaimedTask MegaMoe<CType_>::ProcessFixedGmm1(uint32_t physicalBlockId, Pipeline& gmmPipeline)
{
    const __gm__ MegaMoeFixedGroupTiling& fixed = tilingData_->fixedGroupTiling;
    Gmm1 gmm1;
    gmm1.Init(weight1GM_, weightScale1GM_, expertTokenNumsGM_, workspaceGM_, tilingData_);
    return gmm1.ProcessFixed(physicalBlockId, fixed.physicalAicNum, gmmPipeline);
}

template <typename CType_>
template <typename Pipeline>
__aicore__ inline void MegaMoe<CType_>::ProcessFixedGmm2(
    uint32_t physicalBlockId, Pipeline& gmmPipeline, const GmmClaimedTask& initialTask)
{
    // P publishes GMM2 tickets only after metadata readiness. Acquire the
    // actual SwiGLU input per expert in Gmm2, without draining the AIC here.
    Gmm2 gmm2;
    gmm2.Init(weight2GM_, weightScale2GM_, workspaceGM_, tilingData_);
    gmm2.ProcessFixed(physicalBlockId, gmmPipeline, initialTask);
}
#endif

template <typename CType_>
__aicore__ inline void MegaMoe<CType_>::ProcessFixedGroups()
{
    const __gm__ MegaMoeFixedGroupTiling& fixed = tilingData_->fixedGroupTiling;
    const uint32_t physicalBlockId = get_block_idx();

#if defined(__DAV_CUBE__)

    if (A8W4Enabled(tilingData_)) {
        A8W4Pipeline pipeline;
        pipeline.Init(workspaceGM_, tilingData_, physicalBlockId);
        const GmmClaimedTask next = ProcessFixedGmm1(physicalBlockId, pipeline);
        ProcessFixedGmm2(physicalBlockId, pipeline, next);
        pipeline.Finish();
        return;
    }
    GmmCommonPipeline sharedPipeline;
    const GmmClaimedTask initialGmm2 = ProcessFixedGmm1(physicalBlockId, sharedPipeline);
    ProcessFixedGmm2(physicalBlockId, sharedPipeline, initialGmm2);
#elif defined(__DAV_VEC__)
    if (PrioritySimdEnabled(tilingData_)) {
        ProcessPrioritySimd();
        return;
    }
    const uint32_t subblockId = get_subblockid();
    const uint32_t dispatchActiveWorkerCount = fixed.dispatchGroupSize;
    const bool smallMRollingDispatch = tilingData_->megaMoeInfo.M <= 256U;

    // Use direct Front-to-Dispatch admission. In small-M runs the paired
    // AIV1 prepares its count row and drains rolling Dispatch before releasing
    // the first SwiGLU CV credit; no producer/metadata role setup precedes it.
    const bool dispatchWorker =
        smallMRollingDispatch ? subblockId == 1U : (subblockId == 0U && physicalBlockId < dispatchActiveWorkerCount);
    if (dispatchWorker) {
        DispatchGather dispatchGather;
        dispatchGather.Init(expertTokenNumsGM_, workspaceGM_, tilingData_);
        const uint32_t workers = smallMRollingDispatch ? fixed.physicalAicNum : dispatchActiveWorkerCount;
        dispatchGather.ProcessFixed(physicalBlockId, workers);
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
        if (smallMRollingDispatch)
            Gmm1SwigluConsumerPrime();
    }

    const uint32_t progressPhysicalBlockId = fixed.physicalAicNum - 2U;
    if (subblockId == 0U && physicalBlockId >= fixed.dispatchGroupSize && physicalBlockId + 1U < fixed.physicalAicNum) {
        // The former Metadata workers only acquire the AICPU's completed
        // metadata before resuming their existing downstream roles.
        WaitEpochAcquire(
            FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncDeferredExpandedReadySlot),
            kMegaMoeFixedDeferredExpandedReadyMarker);
        if (physicalBlockId == progressPhysicalBlockId) {
            PublishGmm2ExpertProgress(tilingData_);
        }
    }

    if (subblockId == 1U) {
        Swiglu<CType_> swiglu;
        swiglu.Init(workspaceGM_, tilingData_);
        swiglu.ProcessFixed(physicalBlockId, fixed.physicalAicNum);

        {
            // Queue the initial free credit behind SwiGLU stores on MTE3.
            // The paired GMM2 FIX waits for this credit before reusing the UB.
            Gmm2CombineConsumerPrime();
            WaitGmm2EntryReady(workspaceGM_, tilingData_);
            Combine<bfloat16_t> combine;
            combine.Init(workspaceGM_, tilingData_);
            combine.ProcessFixed();
        }
    }

    if (MegaMoeUrmaEnabled(tilingData_) && subblockId == 0U) {
        UrmaCombineSender sender;
        sender.Init(workspaceGM_, tilingData_);
        for (uint32_t peer = physicalBlockId; peer < tilingData_->runtimeInfo.rankSize; peer += fixed.physicalAicNum) {
            sender.ProcessPeer(peer);
        }
        if (physicalBlockId == tilingData_->runtimeInfo.rank % fixed.physicalAicNum)
            sender.FinalizeRank();
    }

    const uint32_t topkWorkerIdx = subblockId == 0U ? physicalBlockId : fixed.physicalAicNum + physicalBlockId;
    const uint32_t topkWorkerCount = fixed.physicalAicNum * kMegaMoeFixedAivSubblocksPerPhysicalBlock;
    // All previous local users have retired before exclusive TopK reuses UB.
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    ProcessExclusiveTopk(topkWorkerIdx, topkWorkerCount);
#endif
}

#if defined(__DAV_VEC__)
template <typename CType_>
__aicore__ inline void MegaMoe<CType_>::ProcessExclusiveTopk(uint32_t worker, uint32_t workerCount)
{
    Combine<bfloat16_t> combine;
    combine.MarkGmDone();
    PriorityProgressService progress;
    PriorityTopkService topk;
    topk.Init(workspaceGM_, expertIdGM_, probsGM_, outGM_, tilingData_, worker, workerCount, true);
    topk.Run(combine, progress);
}

template <typename CType_>
__aicore__ inline void MegaMoe<CType_>::ProcessPrioritySimd()
{
    const bool w8 = !A8W4Enabled(tilingData_);
    const auto& fixed = tilingData_->fixedGroupTiling;
    const uint32_t core = get_block_idx();
    const bool rolling = tilingData_->megaMoeInfo.M <= 256U;
    const uint32_t workers = rolling ? fixed.physicalAicNum : fixed.dispatchGroupSize;
    if (get_subblockid() == 0U) {
        if (w8) {
            if (core < workers) {
                DispatchGather dispatch;
                dispatch.Init(expertTokenNumsGM_, workspaceGM_, tilingData_);
                dispatch.StartPriorityService(core, workers);
                while (!dispatch.PriorityDone())
                    (void)dispatch.PriorityStep();
                pipe_barrier(PIPE_ALL);
                dsb(DSB_DDR);
            }
            WaitEpochAcquire(
                FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncGmm1ArrivalBase + core),
                kMegaMoeFixedGmm1DoneMarker);
            ProcessExclusiveTopk(core, 2U * fixed.physicalAicNum);
            return;
        }
        ProcessW4DirectWeights(
            workspaceGM_, tilingData_, core, expertTokenNumsGM_, weight1GM_, weight2GM_,
            ReadA8W4L1Layout(&tilingData_->a8w4L1));
        return;
    }
    const bool ownsDispatch = !w8 && core < workers;
    DispatchGather dispatch;
    if (ownsDispatch) {
        dispatch.Init(expertTokenNumsGM_, workspaceGM_, tilingData_);
        dispatch.StartPriorityService(core, workers);
    }

    // Start the first token transfer before initializing the SwiGLU consumer.
    // Its UB and events are disjoint from Dispatch's live ring. The existing
    // priority order and per-expert ready-count protocol remain unchanged.
    if (ownsDispatch && tilingData_->frontReorderTiling.opsFrontCountSlots != 0U)
        (void)dispatch.PriorityStep();
    Swiglu<CType_> swiglu;
    swiglu.Init(workspaceGM_, tilingData_);
    swiglu.InitPriority(core, fixed.physicalAicNum);
    if (rolling)
        Gmm1SwigluConsumerPrime();

    // Prefer already-ready CV work; never wait for an absent CV while
    // Dispatch can produce inputs. Keep its live MTE ring across all yields.
    while (!swiglu.PriorityDone()) {
        if (swiglu.PollPriority())
            continue;
        if (!dispatch.PriorityStep())
            EpochPollBackoff();
    }
    // Retire SwiGLU vector work before releasing the GMM2 payload credit.
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

    Gmm2CombineConsumerPrime();
    // Do not idle this lane on GMM2 admission while it still has Dispatch.
    while (!Gmm2EntryReady(workspaceGM_, tilingData_)) {
        if (!dispatch.PriorityStep())
            EpochPollBackoff();
    }
    dsb(DSB_DDR);
    Combine<bfloat16_t> combine;
    combine.InitPriority(workspaceGM_, tilingData_, core);
    PriorityProgressService progress;
    progress.Init(tilingData_, core);
    // Dispatch must finish before TopK takes over its scratch. Combine
    // may already be running, so keep serving its intermittent CV work.
    while (!dispatch.PriorityDone()) {
        const bool cv = combine.PollPriority();
        const bool published = progress.Poll();
        if (!cv && !published)
            (void)dispatch.PriorityStep();
    }
    {
        PriorityTopkService topk;
        const uint32_t worker = w8 ? fixed.physicalAicNum + core : core;
        const uint32_t workerCount = w8 ? 2U * fixed.physicalAicNum : fixed.physicalAicNum;
        topk.Init(workspaceGM_, expertIdGM_, probsGM_, outGM_, tilingData_, worker, workerCount);
        topk.Run(combine, progress);
    }
    // Drain any remaining Combine work and final prefix publication.
    while (!combine.PriorityDone() || !progress.Done()) {
        const bool cv = combine.PollPriority();
        const bool published = progress.Poll();
        if (!cv && !published)
            EpochPollBackoff();
    }
}
#endif

template <typename CType_>
__aicore__ inline void MegaMoe<CType_>::Process()
{
#if defined(__DAV_VEC__)
    FrontReorderProcess<CType_>(xGM_, expertIdGM_, workspaceGM_, tilingData_);
#endif
    {
#if defined(__DAV_VEC__)
        if (tilingData_->frontReorderTiling.opsFrontCountSlots == 0U)
            PublishAicpuFrontEpoch(tilingData_);
#endif
        ProcessFixedGroups();
    }
}

#endif // DISPATCH_MEGA_COMBINE_H
