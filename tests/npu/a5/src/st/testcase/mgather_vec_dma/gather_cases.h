/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef GATHER_CASES_H_
#define GATHER_CASES_H_

#include <cstddef>
#include <cstdint>

namespace mgather_test {

constexpr int TABLE_ROWS = 79;
constexpr int FP4_RECORD_BYTES = 288;
constexpr int BF16_RECORD_ELEMENTS = 512;
constexpr int FULL_ROWS = 32;
constexpr int TAIL_ROWS = 31;
constexpr int VECTOR_ROWS = 64;
constexpr int VECTOR_TAIL_ROWS = VECTOR_ROWS + 1;
constexpr int VECTOR_HALF_TAIL_ROWS = 2 * VECTOR_ROWS + VECTOR_ROWS / 2;
constexpr int GUARD_BYTES = 32;
constexpr int GM_INDICES = 1024;
constexpr int GM_SLICE_ROWS = 64;
constexpr int GM_PAGES = 64;
constexpr int ROWS_PER_PAGE = 32;

struct PaddedFp4 {
    static constexpr int TABLE_ROWS = 7;
    static constexpr int ROWS = 3;
    static constexpr int RECORD_BYTES = 32;
    static constexpr int GM_STRIDE_BYTES = 96;
    static constexpr int UB_STRIDE_BYTES = 64;
    static constexpr int OUTPUT_BYTES = ROWS * UB_STRIDE_BYTES + 2 * GUARD_BYTES;
};

enum class Payload { Fp4, Bf16 };
enum class Path {
    DmaScalar,
    DmaScalarColumnGm,
    DmaScalarColumnUb,
    DmaVector,
    DmaVectorColumnUb,
    DmaVectorUnsigned,
    DmaOffsets,
    DmaPaired,
    VfPaired,
#ifndef MGATHER_TEST_AUTO
    SimtSingle,
#endif
};

void launchGather(
    uint8_t* out, uint8_t* table, uint8_t* initial, uint8_t* metadata, uint64_t* timing, uint64_t* pairsOut,
    Payload payload, Path path, int rows, void* stream);

template <Path TestPath, bool LiveEvent = false>
void launchPaddedFp4(uint8_t* out, uint8_t* table, uint8_t* initial, void* metadata, void* stream);

void launchScalarGm(
    uint8_t* out, uint8_t* table, uint32_t* indices, uint64_t* timing, uint32_t* resolved, Payload payload,
    bool prefetch, void* stream);

#ifdef MGATHER_TEST_AUTO
struct AutoGather {
    static constexpr int TABLE_ROWS = 11;
    static constexpr int ROWS = 8;
    static constexpr int COLS = 8;
    static constexpr int TILE_ELEMENTS = ROWS * COLS;
};

enum class AutoGatherCase { ScalarFlat, ScalarRows, Vector, Offsets, Paired, LiveScalar };

void launchAutoGather(
    uint32_t* out, uint32_t* table, uint8_t* entries, int rounds, AutoGatherCase testCase, void* stream);
#endif

} // namespace mgather_test

#endif // GATHER_CASES_H_
