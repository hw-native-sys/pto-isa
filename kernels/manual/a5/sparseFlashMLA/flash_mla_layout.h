/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef FLASH_MLA_LAYOUT_H_
#define FLASH_MLA_LAYOUT_H_

#include "flash_mla_config.h"

namespace flash_mla_bf16 {
// The A5 vector pair splits QK and PV rows and contributes one
// K_CHUNK per AIV to each KV region.
constexpr uint32_t AIV_PER_CUBE = 2;
constexpr uint32_t AIV_M = M / AIV_PER_CUBE;
constexpr uint32_t Q_PART_D = D / 2;
constexpr uint32_t Q_PART_NUM = D / Q_PART_D;
constexpr uint32_t QK_K = 128;
constexpr uint32_t K_CHUNK = 32;
constexpr uint32_t KV_REGION_TOKENS = AIV_PER_CUBE * K_CHUNK;
constexpr uint32_t KV_REGIONS = N / KV_REGION_TOKENS;
constexpr uint32_t PV_K = KV_REGION_TOKENS;
constexpr uint32_t PV_N = 128;
constexpr uint32_t PV_FRAGMENTS = D / PV_N;
static_assert(KV_REGIONS == 2 && KV_REGIONS * KV_REGION_TOKENS == N);
static_assert(PV_FRAGMENTS * PV_N == D);

constexpr uint32_t SCORE_BUFFER_NUM = 1;
constexpr uint32_t ALPHA_BUFFER_NUM = BUFFER_NUM;
constexpr uint32_t RAW_SLOT_NUM = KV_REGIONS;
constexpr uint32_t KV_NZ_SLOT_NUM = KV_REGIONS;
static_assert(JOB_STATE_NUM == 2 && BUFFER_NUM == 2, "Job and accumulator state use parity slots");

// A physical FP4 record contains packed values followed by one scale per group.
struct Fp4Cache {
    static constexpr uint32_t GROUP_SIZE = 16;
    static constexpr uint32_t VALUE_BYTES = D / 2;
    static constexpr uint32_t SCALES = D / GROUP_SIZE;
    static constexpr uint32_t RECORD_BYTES = VALUE_BYTES + SCALES;
};
constexpr uint32_t CACHE_RECORD_BYTES = Fp4Cache::RECORD_BYTES;
constexpr uint64_t MAX_CACHE_TOKENS = INT32_MAX;
static_assert(
    (MAX_CACHE_TOKENS - 1) * CACHE_RECORD_BYTES < (uint64_t{1} << 40),
    "A DMA pair's byte distance must fit its 40-bit source stride");
constexpr uint32_t RAW_STRIDE = CACHE_RECORD_BYTES;
constexpr uint32_t RAW_SLOT_STRIDE = K_CHUNK * RAW_STRIDE;
constexpr uint32_t SCALE_BYTES = K_CHUNK * Fp4Cache::SCALES * sizeof(uint16_t);

// Each metadata bank holds validity masks, pair offsets, control words
// and one FP32 valid count per tile. Each row starts on a DMA boundary.
constexpr uint32_t PAIR_PITCH = INDEX_TOKENS / 2;
constexpr uint32_t PAIR_ROW_BYTES = PAIR_PITCH * sizeof(uint64_t);
constexpr uint32_t INDEX_OFFSET = INDEX_TOKENS * sizeof(uint32_t);
constexpr uint32_t INDEX_PAIR_OFFSET = INDEX_OFFSET + PAIR_ROW_BYTES;
constexpr uint32_t INDEX_COUNT_OFFSET = INDEX_PAIR_OFFSET + PAIR_ROW_BYTES;
// The last slice binds a full two-row tile at an offset inside row 0.
// Only K_CHUNK/2 columns are active, but reserve the complete physical view.
constexpr uint32_t LAST_PAIR_OFFSET = INDEX_OFFSET + (INDEX_TOKENS - K_CHUNK) / 2 * sizeof(uint64_t);
constexpr uint32_t INDEX_SLOT_STRIDE = (LAST_PAIR_OFFSET + 2 * PAIR_ROW_BYTES + 255) / 256 * 256;
static_assert(INDEX_COUNT_OFFSET + INDEX_BATCH_TILES * sizeof(float) <= INDEX_SLOT_STRIDE);
static_assert(INDEX_BUFFER_NUM == 3, "The A5 prefetch schedule needs three metadata banks");

// L1 holds one full Q and an alternate upper half. Two successive jobs
// can load their upper halves before the lower half becomes reusable.
constexpr uint32_t Q_HALF_BYTES = M * Q_PART_D * sizeof(uint16_t);
constexpr uint32_t L1_Q = 0;
constexpr uint32_t L1_K = L1_Q + M * D * sizeof(uint16_t);
constexpr uint32_t KV_REGION_BYTES = KV_REGION_TOKENS * D * sizeof(uint16_t);
constexpr uint32_t KV_REGION_RING_BYTES = KV_BUFFER_NUM * KV_REGION_BYTES;
constexpr uint32_t P_SLOT_STRIDE = M * N * sizeof(uint16_t);
constexpr uint32_t L1_P = L1_K + KV_REGIONS * KV_REGION_RING_BYTES;
constexpr uint32_t L1_Q_EXTRA = L1_P + BUFFER_NUM * P_SLOT_STRIDE;
constexpr uint32_t L1_END = L1_Q_EXTRA + Q_HALF_BYTES;
static_assert(L1_END <= 512 * 1024, "Q, KV and P allocations must fit the 512-KiB L1 capacity");

// P occupies the second 128-feature slice of each L0A bank. The first
// slice can receive the next Q while the preceding PV still reads P.
constexpr uint32_t P_FEATURE_OFFSET = QK_K;
static_assert(P_FEATURE_OFFSET + PV_K <= Q_PART_D);
static_assert(Q_PART_D == 2 * QK_K && Q_PART_NUM == 2);
constexpr uint32_t L0_AB_SLOT_STRIDE = 32768;
constexpr uint32_t L0_RIGHT_SLOT_NUM = 4;
constexpr uint32_t L0_RIGHT_SLOT_STRIDE = 16 * 1024;
static_assert(
    BUFFER_NUM * L0_AB_SLOT_STRIDE <= 64 * 1024 && L0_RIGHT_SLOT_NUM * L0_RIGHT_SLOT_STRIDE <= 64 * 1024,
    "Operand slot arenas must fit the 64-KiB capacity of L0A and L0B");
static_assert(
    QK_K * KV_REGION_TOKENS * sizeof(uint16_t) <= L0_RIGHT_SLOT_STRIDE, "A QK K operand must fit one L0B slot");
static_assert(PV_K * PV_N * sizeof(uint16_t) <= L0_RIGHT_SLOT_STRIDE, "A PV V operand must fit one L0B slot");
constexpr uint32_t L0_QK = 0;
constexpr uint32_t L0_QK_SLOT_STRIDE = M * N * sizeof(float);
constexpr uint32_t L0_PV = BUFFER_NUM * L0_QK_SLOT_STRIDE;
constexpr uint32_t L0_PV_SLOT_STRIDE = M * PV_N * sizeof(float);
static_assert(M * QK_K * sizeof(uint16_t) <= L0_AB_SLOT_STRIDE, "A QK Q operand must fit one L0A slot");
static_assert(M * PV_K * sizeof(uint16_t) <= L0_AB_SLOT_STRIDE, "A PV P operand must fit one L0A slot");
static_assert(
    L0_PV + PV_FRAGMENTS * L0_PV_SLOT_STRIDE <= 256 * 1024, "QK and PV accumulators must fit the 256-KiB L0C capacity");

// UB addresses are local to one AIV. Adding one row shifts consecutive
// 32-byte NZ panels across banks. Running O aliases its final BF16 cast.
constexpr uint32_t KV_NZ_ROWS = K_CHUNK + 1;
constexpr uint32_t KV_NZ_BYTES = KV_NZ_ROWS * D * sizeof(uint16_t);
constexpr uint32_t P_NZ_ROWS = AIV_M + 1;
constexpr uint32_t P_NZ_BYTES = P_NZ_ROWS * N * sizeof(uint16_t);
// NORM reads one full register even for a masked 32-row vector. Give
// each row state its own register so inactive lanes never alias live data.
constexpr uint32_t ROW_SLOT_STRIDE = 256;
static_assert(AIV_M * sizeof(float) <= ROW_SLOT_STRIDE);
constexpr uint32_t UB_SCORE = 0;
constexpr uint32_t UB_SCORE_SLOT_STRIDE = AIV_M * N * sizeof(float);
constexpr uint32_t UB_PV = UB_SCORE + SCORE_BUFFER_NUM * UB_SCORE_SLOT_STRIDE;
constexpr uint32_t UB_PV_SLOT_STRIDE = AIV_M * PV_N * sizeof(float);
constexpr uint32_t UB_RUNNING_O = UB_PV + PV_FRAGMENTS * UB_PV_SLOT_STRIDE;
constexpr uint32_t UB_RAW = UB_RUNNING_O + AIV_M * D * sizeof(float);
constexpr uint32_t UB_MAX = UB_RAW + RAW_SLOT_NUM * RAW_SLOT_STRIDE;
constexpr uint32_t UB_SUM = UB_MAX + JOB_STATE_NUM * ROW_SLOT_STRIDE;
constexpr uint32_t UB_ALPHA = UB_SUM + JOB_STATE_NUM * ROW_SLOT_STRIDE;
constexpr uint32_t UB_SINK = UB_ALPHA + ALPHA_BUFFER_NUM * ROW_SLOT_STRIDE;
constexpr uint32_t UB_LSE = UB_SINK + JOB_STATE_NUM * ROW_SLOT_STRIDE;
constexpr uint32_t UB_KV_NZ = (UB_LSE + ROW_SLOT_STRIDE + 1023) / 1024 * 1024;
// Dequantization scales and final row multipliers share the same scratch in V order.
constexpr uint32_t UB_MULTIPLIERS = UB_KV_NZ + KV_NZ_SLOT_NUM * KV_NZ_BYTES;
constexpr uint32_t UB_P_NZ = (UB_MULTIPLIERS + SCALE_BYTES + 511) / 512 * 512;
constexpr uint32_t UB_SOFTMAX_ROWS = (UB_P_NZ + P_NZ_BYTES + 255) / 256 * 256;
constexpr uint32_t UB_INDEX = UB_SOFTMAX_ROWS + 512;
constexpr uint32_t UB_ANCHOR = UB_INDEX + INDEX_BUFFER_NUM * INDEX_SLOT_STRIDE;
constexpr uint32_t UB_RESCALE = UB_ANCHOR + JOB_STATE_NUM * ROW_SLOT_STRIDE;
constexpr uint32_t RESCALE_SLOT_BYTES = 32;
constexpr uint32_t UB_END = UB_RESCALE + BUFFER_NUM * RESCALE_SLOT_BYTES;
static_assert(SCALE_BYTES >= ROW_SLOT_STRIDE && KV_NZ_SLOT_NUM >= KV_REGIONS && RAW_SLOT_NUM >= KV_REGIONS);
static_assert(KV_NZ_BYTES % 32 == 0 && RAW_SLOT_STRIDE % 256 == 0);
static_assert(UB_END <= 256 * 1024, "Vector allocations must fit the 256-KiB UB capacity");
} // namespace flash_mla_bf16
#endif // FLASH_MLA_LAYOUT_H_
