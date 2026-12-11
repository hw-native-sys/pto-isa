/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_OP_KERNEL_AICPU_DEVICE_H
#define DISPATCH_MEGA_COMBINE_OP_KERNEL_AICPU_DEVICE_H

#include "common/aicpu_control_abi.h"
#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/comm/hccl_window.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/comm/window_layout.hpp"

AICORE inline __gm__ MegaMoeAicpuControl* AicpuControl(const __gm__ MegaMoeTilingData* tiling)
{
    return reinterpret_cast<__gm__ MegaMoeAicpuControl*>(tiling->aicpuControl.controlAddress);
}

AICORE inline uint32_t ReadAicpuControlWord(volatile __gm__ uint32_t* word)
{
    return static_cast<uint32_t>(ReadScalarEpoch(reinterpret_cast<volatile __gm__ int32_t*>(word)));
}

AICORE inline bool AicpuLaunchAdmitted(const __gm__ MegaMoeTilingData* tiling)
{
    __gm__ MegaMoeAicpuControl* control = AicpuControl(tiling);
    const uint32_t generation = tiling->aicpuControl.generation;
    for (;;) {
        if (ReadAicpuControlWord(&control->go) == generation)
            return true;
        if (ReadAicpuControlWord(&control->cancel) == generation)
            return false;
        EpochPollBackoff();
    }
}

#if defined(__DAV_VEC__)

AICORE inline void PublishAicpuKernelReady(const __gm__ MegaMoeTilingData* tiling, const PtoRemoteWindow& window)
{
    __gm__ MegaMoeAicpuControl* control = AicpuControl(tiling);
    control->preSumReadyBase = reinterpret_cast<uint64_t>(window.LocalPreSumReadySlot(0));
    // This round value is already known before input preparation.
    // Only the separate Ready notification must wait for valid peer counts.
    if (tiling->frontReorderTiling.opsFrontCountSlots != 0U) {
        control->frontEpoch = static_cast<uint32_t>(window.DataReadyEpoch());
        dcci((__gm__ void*)&control->frontEpoch, SINGLE_CACHE_LINE);
    }
    dcci((__gm__ void*)&control->preSumReadyBase, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    PublishScalarEpoch(
        reinterpret_cast<volatile __gm__ int32_t*>(&control->kernelReady),
        static_cast<int32_t>(tiling->aicpuControl.generation));
}

AICORE inline void WaitAicpuSourcePrefix(const __gm__ MegaMoeTilingData* tiling)
{
    __gm__ MegaMoeAicpuControl* control = AicpuControl(tiling);
    while (ReadAicpuControlWord(&control->sourcePrefixReady) != tiling->aicpuControl.generation)
        EpochPollBackoff();
    dsb(DSB_DDR);
}

AICORE inline void PublishAicpuValidatedFrontCounts(const __gm__ MegaMoeTilingData* tiling)
{
    __gm__ MegaMoeAicpuControl* control = AicpuControl(tiling);
    // frontEpoch was published before KernelReady. This doorbell only
    // admits the AICPU reader after all peer Count tags have been checked.
    PublishScalarEpoch(
        reinterpret_cast<volatile __gm__ int32_t*>(&control->frontEpochReady),
        static_cast<int32_t>(tiling->aicpuControl.generation));
}

AICORE inline void PublishAicpuFrontEpoch(const __gm__ MegaMoeTilingData* tiling)
{
    __gm__ MegaMoeAicpuControl* control = AicpuControl(tiling);
    if (get_block_idx() != 0U || get_subblockid() != 0U)
        return;
    PtoRemoteWindow window;
    window.Init(reinterpret_cast<GM_ADDR>(tiling->runtimeInfo.remoteWindowContext));
    control->frontEpoch = static_cast<uint32_t>(window.FrontReadyEpoch());
    dcci((__gm__ void*)&control->frontEpoch, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    PublishScalarEpoch(
        reinterpret_cast<volatile __gm__ int32_t*>(&control->frontEpochReady),
        static_cast<int32_t>(tiling->aicpuControl.generation));
}
#endif

#endif // DISPATCH_MEGA_COMBINE_OP_KERNEL_AICPU_DEVICE_H
