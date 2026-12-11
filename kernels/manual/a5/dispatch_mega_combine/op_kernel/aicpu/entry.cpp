/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "op_kernel/aicpu/workers.h"
#include "op_kernel/aicpu/control_memory.h"

namespace {
using Worker = decltype(&MegaMoeRunControl);

uint32_t RunWorker(
    void* raw, Worker run, uint32_t MegaMoeAicpuControl::*admittedField, uint32_t MegaMoeAicpuControl::*statusField,
    uint32_t MegaMoeAicpuControl::*doneField)
{
    using namespace mega_moe_aicpu;
    if (raw == nullptr) {
        return 1U;
    }
    const auto& args = *static_cast<const MegaMoeAicpuArgs*>(raw);
    if (args.control == 0U || args.generation == 0U) {
        return 1U;
    }
    auto& control = *reinterpret_cast<MegaMoeAicpuControl*>(args.control);
    uint32_t status = 1U;
    if (args.workspace != 0U && args.tiling != 0U) {
        const auto& tiling = *reinterpret_cast<const MegaMoeTilingData*>(args.tiling);
        auto* workspace = reinterpret_cast<uint8_t*>(args.workspace);
        StoreRelease(&(control.*admittedField), args.generation);
        // The host admits all controllers before opening go.
        while (!Cancelled(control, args.generation)) {
            if (LoadAcquire(&control.go) == args.generation && LoadAcquire(&control.kernelReady) == args.generation) {
                status = run(workspace, tiling, control, args.generation, args);
                break;
            }
            WaitHint();
        }
    }
    StoreRelease(&(control.*statusField), status);
    StoreRelease(&(control.*doneField), args.generation);
    // A host-requested cancellation is reported through the control block.
    // Returning a kernel error here would additionally fault its stream.
    return status != 0U && Cancelled(control, args.generation) ? 0U : status;
}
} // namespace

extern "C" __attribute__((visibility("default"))) uint32_t MegaMoeProducer(void* raw)
{
    return RunWorker(
        raw, MegaMoeRunProducer, &MegaMoeAicpuControl::producerAdmitted, &MegaMoeAicpuControl::producerStatus,
        &MegaMoeAicpuControl::producerDone);
}

extern "C" __attribute__((visibility("default"))) uint32_t MegaMoeStage(void* raw)
{
    return RunWorker(
        raw, MegaMoeRunControl, &MegaMoeAicpuControl::stagesAdmitted, &MegaMoeAicpuControl::stagesStatus,
        &MegaMoeAicpuControl::stagesDone);
}
