/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef FLASH_MLA_BF16_API_H_
#define FLASH_MLA_BF16_API_H_

#include <cstdint>

// Ascend A5 sparse attention supports 64 or 128 query heads.
// Each query or dequantized KV vector has 512 features, including RoPE.
struct FlashMLABf16Config {
    int32_t batchSize = 1;
    int32_t queryLength = 1;
    int32_t numHeads = 64;
    int32_t headDim = 512;
    int32_t pageSize = 256;
    int32_t numPages = 1;
    float softmaxScale = 0.0441941738f;
    int32_t topK = 0;
    int32_t extraTopK = 0;
    int32_t extraNumPages = 0;
    int32_t extraPageSize = 256;
};

// q and output use BF16 [B,Q,H,512]. cache and extraCache each store bytes in
// [pages,pageSize,288] order. Each record holds 256 packed E2M1 bytes followed
// by 32 finite E4M3 scale bytes, one per 16 features. The low nibble holds
// the even feature. Decoded K/V and P use BF16. QK and PV accumulate in FP32,
// and the kernel keeps row and running output state in FP32.
// The indices tensor uses int32 [B,Q,topK] and holds physical token indices.
// A value of -1 masks the entry. Optional topkLength uses int32 [B] in
// [0,topK]. The extra selection follows the same contract with its own
// cache and extraTopK.
// The caller validates active indices, prefix lengths and finite Q/cache data.
// The optional sink uses FP32 [H] and contributes to output normalization.
// lse now uses contiguous FP32 [B,Q,H] and excludes the sink. For Q > 1,
// callers consuming [B,H,Q] must use element strides [Q*H,1,H] or transpose
// and copy. Empty selections produce zero output and positive-infinity LSE.
// LaunchFlashMLABf16 keeps its signature and supports only 128-token tiles.
// Bound launchCount by the available AICs. Each AIC processes its assigned jobs.
extern "C" void LaunchFlashMLABf16(
    void* output, float* lse, const uint16_t* q, const uint8_t* cache, const float* sink, const int32_t* indices,
    const int32_t* topkLength, const uint8_t* extraCache, const int32_t* extraIndices, const int32_t* extraTopkLength,
    const FlashMLABf16Config& config, uint32_t launchCount, void* stream);

#endif // FLASH_MLA_BF16_API_H_
