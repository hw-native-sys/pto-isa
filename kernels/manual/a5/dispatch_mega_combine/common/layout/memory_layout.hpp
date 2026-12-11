/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include <cstdint>
#include "common/const_args.hpp"

static constexpr uint32_t PTO_HCCL_MAX_RANKS = 64;

// Compact window view shared by Host, AIC and AICPU, not the SDK raw context.
struct PtoRemoteWindowContext {
    uint32_t rank = 0;
    uint32_t rankSize = 0;
    uint64_t windowBytes = 0;
    uint64_t windowIn[PTO_HCCL_MAX_RANKS] = {};
};

constexpr uint32_t kFrontQuantBufferNum = 2U;
constexpr uint32_t kFrontQuantMaxCols = 8192U;
constexpr uint32_t kFrontQuantMaxScaleCols = kFrontQuantMaxCols / kMegaMoeMxGroupSize;

struct FrontQuantUbPlan {
    uint32_t raw;
    uint32_t fp8;
    uint32_t e8;
    uint32_t max;
    uint32_t scaling;
    uint32_t bytesPerBuffer;
};

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || defined(__DAV_CUBE__) || defined(__DAV_VEC__)
__aicore__
#endif
    inline FrontQuantUbPlan
    MakeFrontQuantUbPlan(uint32_t bufferId, uint32_t dataStorageBytes, uint32_t packedRowStride, uint32_t scaleCols)
{
    // TQUANT pads raw to its static width and writes one BF16 maximum per static MX group.
    constexpr uint32_t rawBytes = kFrontQuantMaxCols * sizeof(uint16_t);
    constexpr uint32_t maxBytes = kFrontQuantMaxScaleCols * sizeof(uint16_t);
    const uint32_t scalingBytes = (scaleCols * sizeof(uint16_t) + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
    const uint32_t bytesPerBuffer = rawBytes + packedRowStride + maxBytes + scalingBytes;
    const uint32_t raw = bufferId * bytesPerBuffer;
    const uint32_t fp8 = raw + rawBytes;
    const uint32_t max = fp8 + packedRowStride;
    return {raw, fp8, fp8 + dataStorageBytes, max, max + maxBytes, bytesPerBuffer};
}

constexpr uint32_t kOpsFrontCountSlotBytes = 512U;

constexpr uint32_t kA8W4L1Bytes = 512U * 1024U;
constexpr uint32_t kA8W4TileM = 256U;
constexpr uint32_t kA8W4TileN = 256U;
constexpr uint32_t kA8W4TileK = 256U;
constexpr uint32_t kA8W4MaxABuffers = 6U;
constexpr uint32_t kA8W4MaxBBuffers = 8U;
constexpr uint32_t kA8W4ScaleGroup = 32U;

struct A8W4L1Layout {
    uint32_t aBufferNum = 0U;
    uint32_t bBufferNum = 0U;
    uint32_t scaleK = 0U;
    uint32_t scaleSlotBytes = 0U;
    uint32_t aOffsets[kA8W4MaxABuffers] = {};
    uint32_t bOffsets[kA8W4MaxBBuffers] = {};
    uint32_t scaleAOffsets[2] = {};
    uint32_t scaleBOffsets[2] = {};
};
