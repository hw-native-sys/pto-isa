/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MANUAL_A5_CCU_GEMM_AR_GROUP_TABLE_HPP
#define PTO_MANUAL_A5_CCU_GEMM_AR_GROUP_TABLE_HPP

#include "config.h"

namespace ccu_gemm_ar {

// Cube maps each dispatch tile to its packed output slot and readiness counter.
struct CcuGroupTileMap {
    uint32_t groupOfLinear[G_NUM_TILES]{};
    uint32_t packedOfLinear[G_NUM_TILES]{};
};

struct CcuGroupGeometry {
    uint32_t numGroups{};
    uint32_t packedTiles{};
    uint32_t tilesInGroup[kMaxGroups]{};
    uint32_t shardTiles[kMaxGroups]{};
    uint32_t packedStart[kMaxGroups]{};
};

} // namespace ccu_gemm_ar

#endif // PTO_MANUAL_A5_CCU_GEMM_AR_GROUP_TABLE_HPP
