/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_GMM_COMMON_H
#define DISPATCH_MEGA_COMBINE_GMM_COMMON_H

#include "kernel_operator.h"

#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/utils/common_helpers.hpp"
#include "common/const_args.hpp"
#include "op_kernel/schedule/gmm_schedule.hpp"
#include "op_kernel/compute/pto_gmm_mx_preload.hpp"

constexpr uint32_t kMegaMoeMxScalePrefetchK = 4096U;

using GmmCommonPipeline = PtoGmmMxPreloadPipeline<
    kMegaMoeGmmTileM, kMegaMoeGmmTileN, 512U, kMegaMoeGmmTileM, kMegaMoeGmmTileN, 128U, kMegaMoeMxScalePrefetchK, 256U>;

struct GmmCommonTileInfo {
    uint32_t blockM = 0;
    uint32_t blockN = 0;
    uint32_t actualM = 0;
    uint32_t actualN = 0;
    uint32_t blockRowStart = 0;
    uint32_t blockColStart = 0;
};

AICORE inline uint32_t GmmCommonCoreLoops(uint32_t currentM, uint32_t problemN)
{
    return GmmCommonTileM(currentM) * GmmCommonTileN(problemN);
}

AICORE inline uint32_t GmmCommonStartLoopIdx(uint32_t coreIdx, uint32_t coreNum, uint32_t startCoreIdx)
{
    return ((coreIdx < startCoreIdx) ? (coreIdx + coreNum) : coreIdx) - startCoreIdx;
}

AICORE inline void GmmCommonGetActualBlockShapeMN(
    uint32_t blockM, uint32_t blockN, uint32_t tileM, uint32_t tileN, uint32_t currentM, uint32_t problemN,
    uint32_t& actualM, uint32_t& actualN)
{
    actualM = (blockM + 1U == tileM) ? (currentM - blockM * kMegaMoeGmmTileM) : kMegaMoeGmmTileM;
    actualN = (blockN + 1U == tileN) ? (problemN - blockN * kMegaMoeGmmTileN) : kMegaMoeGmmTileN;
}

AICORE inline GmmCommonTileInfo GmmCommonBuildTileInfo(uint32_t currentM, uint32_t problemN, uint32_t loopIdx)
{
    GmmCommonTileInfo info;
    const uint32_t tileM = GmmCommonTileM(currentM);
    const uint32_t tileN = GmmCommonTileN(problemN);
    GmmCommonGetBlockCoordMN(loopIdx, tileM, tileN, info.blockM, info.blockN);
    GmmCommonGetActualBlockShapeMN(
        info.blockM, info.blockN, tileM, tileN, currentM, problemN, info.actualM, info.actualN);
    info.blockRowStart = info.blockM * kMegaMoeGmmTileM;
    info.blockColStart = info.blockN * kMegaMoeGmmTileN;
    return info;
}

AICORE inline GmmCommonTileInfo GmmCommonBuildTileInfoFromCoord(
    uint32_t currentM, uint32_t problemN, uint32_t blockM, uint32_t blockN)
{
    GmmCommonTileInfo info;
    const uint32_t tileM = GmmCommonTileM(currentM);
    const uint32_t tileN = GmmCommonTileN(problemN);
    info.blockM = blockM;
    info.blockN = blockN;
    GmmCommonGetActualBlockShapeMN(blockM, blockN, tileM, tileN, currentM, problemN, info.actualM, info.actualN);
    info.blockRowStart = blockM * kMegaMoeGmmTileM;
    info.blockColStart = blockN * kMegaMoeGmmTileN;
    return info;
}

#if defined(__DAV_CUBE__)
// Common tile address contract: A and both scale matrices have identical
// logical layout for W8 and W4. Only W8 uses a GM FP8 B address.
template <bool WeightInGm>
AICORE inline GmmCommonPipeline::TileRun BuildGmmTileRun(
    const MegaMoeGmmTask& task, const GmmCommonTileInfo& tile, __gm__ float8_e4m3_t* a, __gm__ float8_e8m0_t* aScale,
    __gm__ float8_e4m3_t* b, __gm__ float8_e8m0_t* bScale, uint32_t k, uint32_t weightN, uint32_t aStride,
    uint32_t aScaleStride, uint32_t dataSlotBase, uint32_t scaleSlotBase)
{
    const uint32_t scaleK = k / kMegaMoeMxGroupSize;
    const uint64_t row = static_cast<uint64_t>(task.expertBase) + tile.blockRowStart;
    const uint64_t column = static_cast<uint64_t>(task.expert) * weightN + tile.blockColStart;
    GmmCommonPipeline::TileRun run{};
    run.gmA = a + row * aStride;
    run.gmAScale = aScale + row * aScaleStride;
    if constexpr (WeightInGm)
        run.gmB = b + column * k;
    run.gmBScale = bScale + column * scaleK;
    run.actualM = tile.actualM;
    run.actualN = tile.actualN;
    run.actualK = k;
    run.aLeadingDim = aStride;
    run.aScaleLeadingDim = aScaleStride;
    run.bLeadingDim = k;
    run.bScaleLeadingDim = scaleK;
    run.dataSlotBase = dataSlotBase;
    run.scaleSlotBase = scaleSlotBase;
    run.problemM = task.currentM;
    return run;
}
#endif

AICORE inline uint32_t MoeCurrentMRaw(__gm__ int32_t* cumsumMMPtr, uint32_t rankSize, uint32_t expert)
{
    const uint32_t end = static_cast<uint32_t>(cumsumMMPtr[(expert + 1ULL) * rankSize - 1U]);
    const uint32_t begin =
        expert == 0U ? 0U : static_cast<uint32_t>(cumsumMMPtr[static_cast<uint64_t>(expert) * rankSize - 1U]);
    return end - begin;
}

#endif // DISPATCH_MEGA_COMBINE_GMM_COMMON_H
