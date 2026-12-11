/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_AICPU_WORKERS_H
#define DISPATCH_MEGA_COMBINE_AICPU_WORKERS_H

#include <cstdint>

#include "common/aicpu_control_abi.h"
#include "common/dispatch_mega_combine_tiling.h"

uint32_t MegaMoeRunProducer(
    uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control, uint32_t generation,
    const MegaMoeAicpuArgs& args);
uint32_t MegaMoeRunControl(
    uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control, uint32_t generation,
    const MegaMoeAicpuArgs& args);

uint32_t MegaMoeRunMetadata(
    uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control, uint32_t generation,
    const MegaMoeAicpuArgs& args);

#endif // DISPATCH_MEGA_COMBINE_AICPU_WORKERS_H
