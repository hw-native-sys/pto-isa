/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_OP_KERNEL_AICPU_CONTROL_ABI_H
#define DISPATCH_MEGA_COMBINE_OP_KERNEL_AICPU_CONTROL_ABI_H

#include <stddef.h>
#include <stdint.h>

// Host arguments of the two raw AICPU controllers, passed by value.
struct MegaMoeAicpuArgs {
    uint64_t workspace;
    uint64_t tiling;
    uint64_t control;
    uint32_t generation;
    uint32_t reserved;
    uint64_t expertId;
    uint64_t expertTokenNums;
};

struct MegaMoeAicpuTiling {
    uint64_t controlAddress = 0;
    uint32_t generation = 0;
    uint32_t reserved = 0;
};

// Cross-engine writers have separate cache lines. Generation zero denotes an
// inactive launch. The host joins the compute and two controller streams before reuse.
struct alignas(64) MegaMoeAicpuControl {
    alignas(64) uint32_t go;
    alignas(64) uint32_t cancel;

    alignas(64) uint32_t kernelReady;
    uint64_t preSumReadyBase;

    alignas(64) uint32_t frontEpochReady;
    uint32_t frontEpoch;

    alignas(64) uint32_t readyPrefix;
    alignas(64) uint32_t stagesDone;
    uint32_t stagesStatus;
    uint32_t stagesAdmitted;

    alignas(64) uint32_t producerDone;
    uint32_t producerStatus;
    uint32_t producerAdmitted;

    // Written by the Stage AICPU metadata prelude; readers compare the launch generation.
    alignas(64) uint32_t sourcePrefixReady;
    alignas(64) uint32_t metadataComplete;
    // Single writer (Stage), single reader (Producer), monotonic per launch.
    alignas(64) uint32_t gmm1ReadyTail;
};

static_assert(sizeof(MegaMoeAicpuArgs) == 48);
static_assert(sizeof(MegaMoeAicpuTiling) == 16);
static_assert(offsetof(MegaMoeAicpuControl, readyPrefix) == 256);
static_assert(offsetof(MegaMoeAicpuControl, sourcePrefixReady) == 448);
static_assert(offsetof(MegaMoeAicpuControl, metadataComplete) == 512);
static_assert(offsetof(MegaMoeAicpuControl, gmm1ReadyTail) == 576);
static_assert(sizeof(MegaMoeAicpuControl) == 640);

#endif // DISPATCH_MEGA_COMBINE_OP_KERNEL_AICPU_CONTROL_ABI_H
