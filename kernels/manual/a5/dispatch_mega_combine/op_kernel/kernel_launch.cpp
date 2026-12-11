/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <acl/acl.h>

#ifndef PTO_NPU_ARCH_A5
#define PTO_NPU_ARCH_A5
#endif

#ifndef PIPE_FIX
#define PIPE_FIX static_cast<pipe_t>(10)
#endif

#include "kernel_operator.h"

#include <pto/pto-inst.hpp>

#include "op_kernel/dispatch_mega_combine.h"
#include "op_kernel/schedule/priority_sync.h"
#include "op_kernel/compute/a8w4/a8w4_device.h"
#include "common/kernel_launch.hpp"
#include "op_kernel/comm/hccl_window.hpp"

AICORE inline void RunMegaMoe(
    GM_ADDR x, GM_ADDR w1, GM_ADDR w2, GM_ADDR expertId, GM_ADDR weightScale1, GM_ADDR weightScale2, GM_ADDR probs,
    GM_ADDR c, GM_ADDR expertTokenNums, GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    MegaMoe<bfloat16_t> op;
    op.Init(x, w1, w2, expertId, weightScale1, weightScale2, probs, c, expertTokenNums, workspaceGM, tilingData);
    op.Process();
}

extern "C" __global__ __aicore__ void dispatch_mega_combine_kernel(
    GM_ADDR fftsAddr, GM_ADDR x, GM_ADDR w1, GM_ADDR w2, GM_ADDR expertId, GM_ADDR weightScale1, GM_ADDR weightScale2,
    GM_ADDR probs, GM_ADDR c, GM_ADDR expertTokenNums, GM_ADDR workspaceGM, GM_ADDR tilingGM, GM_ADDR kernelTimingGM,
    uint32_t startSync)
{
    size_t timingEntryIndex = static_cast<size_t>(get_block_idx()) * kMegaMoeKernelTimingEntriesPerBlock;
#if defined(__DAV_VEC__)
    timingEntryIndex += static_cast<size_t>(get_subblockid()) + 1U;
#endif
    volatile __gm__ MegaMoeKernelTimingEntry* timingEntry = reinterpret_cast<volatile __gm__ MegaMoeKernelTimingEntry*>(
        kernelTimingGM + timingEntryIndex * kMegaMoeKernelTimingEntryBytes);

    if (fftsAddr != nullptr) {
        set_ffts_base_addr(reinterpret_cast<uint64_t>(fftsAddr));
    }
    const __gm__ MegaMoeTilingData* tilingData = reinterpret_cast<__gm__ MegaMoeTilingData*>(tilingGM);
    if ((tilingData->aicpuControl.controlAddress == 0U || tilingData->aicpuControl.generation == 0U))
        trap();
#if defined(__DAV_VEC__)
    if (get_block_idx() == 0U && get_subblockid() == 0U) {
        ResetFixedSyncWorkspace(workspaceGM, tilingData);
        ResetPriorityCv(workspaceGM, tilingData);
        ResetDirectSchedule(workspaceGM, tilingData);
        PtoRemoteWindow remoteWindow;
        remoteWindow.Init(reinterpret_cast<GM_ADDR>(tilingData->runtimeInfo.remoteWindowContext));
        remoteWindow.PrepareDataReadyEpoch();
        PublishAicpuKernelReady(tilingData, remoteWindow);
    }
#endif
    pto::SYNCALL<pto::SyncCoreType::Mix>();
    // All ranks commit their three launches before any cross-rank wait or transfer.
    if (!AicpuLaunchAdmitted(tilingData))
        return;
    if (startSync != 0U) {
        if (tilingData->multiServerTiling.enabled != 0U) {
#if defined(__DAV_VEC__)
            if (get_block_idx() == 0U && get_subblockid() == 0U) {
                MegaMoeUrmaTransport transport;
                transport.InitForSubmission(tilingData);
                transport.StartSync();
            }
#endif
        } else {
            PtoRemoteWindow remoteWindow;
            remoteWindow.Init(reinterpret_cast<GM_ADDR>(tilingData->runtimeInfo.remoteWindowContext));
#if defined(__DAV_VEC__)
            remoteWindow.CrossRankStartSyncAiv();
#elif defined(__DAV_CUBE__)
            remoteWindow.CrossRankStartSyncAic();
#endif
        }
        pto::SYNCALL<pto::SyncCoreType::Mix>();
    }

    timingEntry->start = get_sys_cnt();
    RunMegaMoe(x, w1, w2, expertId, weightScale1, weightScale2, probs, c, expertTokenNums, workspaceGM, tilingData);

    pipe_barrier(PIPE_ALL);
    timingEntry->end = get_sys_cnt();
    // Retire one scalar GM completion transaction after all mixed-core work.
    // This is an ordering primitive for A5 stream completion, not profiling state.
    volatile __gm__ uint32_t* completionEntry = reinterpret_cast<volatile __gm__ uint32_t*>(
        workspaceGM + tilingData->fixedGroupTiling.completionOffset +
        static_cast<uint64_t>(get_block_idx()) * kMegaMoeFixedCompletionSlotBytes);
    *completionEntry = kMegaMoeFixedCompletionMarker;
}

void launchMegaMoe(const MegaMoeLaunchArgs& args, void* stream)
{
    dispatch_mega_combine_kernel<<<args.block_dim, nullptr, stream>>>(
        (GM_ADDR)args.ffts, (GM_ADDR)args.x, (GM_ADDR)args.weight1, (GM_ADDR)args.weight2, (GM_ADDR)args.expert_idx,
        (GM_ADDR)args.scale1, (GM_ADDR)args.scale2, (GM_ADDR)args.probs, (GM_ADDR)args.out,
        (GM_ADDR)args.expert_token_nums, (GM_ADDR)args.workspace, (GM_ADDR)args.tiling, (GM_ADDR)args.kernel_timing,
        args.start_sync);
}
