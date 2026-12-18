/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_COMBINE_MATH_H_
#define PTO_MOE_EP_COMBINE_MATH_H_

#include "common/combine_layout.hpp"
#include "common/device_utils.hpp"

#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)

constexpr uint32_t ROW_BYTES = HIDDEN * sizeof(bfloat16_t);
constexpr uint32_t QUEUE_DEPTH = 4U;
// Four independent VECIN/VECOUT slots, two FP32 rows, and a bound
// weight DMA queue. Metadata/control storage is reserved separately.
constexpr uint64_t INPUT_UB = 0x00000U;
constexpr uint64_t ACC_UB = 0x0e000U;
constexpr uint64_t TEMP_UB = 0x15000U;
constexpr uint64_t OUTPUT_UB = 0x1c000U;
constexpr uint64_t TOPK_UB = 0x2a000U;
constexpr uint64_t INVERSE_UB = 0x2b800U;
constexpr uint64_t WEIGHT_UB = 0x2d000U;
static_assert(INPUT_UB + QUEUE_DEPTH * ROW_BYTES == ACC_UB);
static_assert(ACC_UB + HIDDEN * sizeof(float) == TEMP_UB);
static_assert(TEMP_UB + HIDDEN * sizeof(float) == OUTPUT_UB);
static_assert(OUTPUT_UB + QUEUE_DEPTH * ROW_BYTES == TOPK_UB);
static_assert(WEIGHT_UB + QUEUE_DEPTH * 32U <= 255U * 1024U);

template <typename T, int Cols>
using VectorTile = pto::Tile<pto::TileType::Vec, T, 1, Cols, pto::BLayout::RowMajor, -1, -1>;

// A separate DMA queue restores the original weight while the vector pipeline accumulates expert rows.
class RowReducer {
public:
    AICORE void beginToken()
    {
        VectorTile<float, HIDDEN> accumulator(1, HIDDEN);
        pto::TASSIGN(accumulator, ACC_UB);
        pto::TEXPANDS(accumulator, 0.0f);
    }

    AICORE void add(uint64_t rowAddress, uint64_t weightAddress, __gm__ float* weightDestination)
    {
        const uint32_t id = nextInput_++ % QUEUE_DEPTH;
        const auto ev = static_cast<event_t>(id);
        if (inputUsed_[id])
            wait_flag(PIPE_V, PIPE_MTE2, ev);
        VectorTile<bfloat16_t, HIDDEN> input(1, HIDDEN);
        VectorTile<float, HIDDEN> temporary(1, HIDDEN);
        VectorTile<float, HIDDEN> accumulator(1, HIDDEN);
        pto::TASSIGN(input, INPUT_UB + uint64_t(id) * ROW_BYTES);
        pto::TASSIGN(temporary, TEMP_UB);
        pto::TASSIGN(accumulator, ACC_UB);
        auto source = flat(reinterpret_cast<__gm__ bfloat16_t*>(rowAddress), HIDDEN);
        pto::TLOAD(input, source);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        pto::TCVT(temporary, input, pto::RoundMode::CAST_NONE);
        pto::TADD(accumulator, accumulator, temporary);
        set_flag(PIPE_V, PIPE_MTE2, ev);
        inputUsed_[id] = true;
        copyWeight(weightAddress, weightDestination);
    }

    AICORE void endToken(__gm__ bfloat16_t* destination)
    {
        const uint32_t id = nextOutput_++ % QUEUE_DEPTH;
        const auto ev = static_cast<event_t>(id);
        if (outputUsed_[id])
            wait_flag(PIPE_MTE3, PIPE_V, ev);
        VectorTile<bfloat16_t, HIDDEN> output(1, HIDDEN);
        VectorTile<float, HIDDEN> accumulator(1, HIDDEN);
        pto::TASSIGN(output, OUTPUT_UB + uint64_t(id) * ROW_BYTES);
        pto::TASSIGN(accumulator, ACC_UB);
        pto::TCVT(output, accumulator, pto::RoundMode::CAST_RINT);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        auto target = flat(destination, HIDDEN);
        pto::TSTORE(target, output);
        set_flag(PIPE_MTE3, PIPE_V, ev);
        outputUsed_[id] = true;
    }

    AICORE void drain()
    {
        for (uint32_t id = 0U; id < QUEUE_DEPTH; ++id) {
            const auto ev = static_cast<event_t>(id);
            if (inputUsed_[id]) {
                wait_flag(PIPE_V, PIPE_MTE2, ev);
                inputUsed_[id] = false;
            }
            if (outputUsed_[id]) {
                wait_flag(PIPE_MTE3, PIPE_V, ev);
                outputUsed_[id] = false;
            }
            if (weightUsed_[id]) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
                weightUsed_[id] = false;
            }
        }
        pipe_barrier(PIPE_ALL);
    }

private:
    AICORE void copyWeight(uint64_t address, __gm__ float* destination)
    {
        const uint32_t id = nextWeight_++ % QUEUE_DEPTH;
        const auto ev = static_cast<event_t>(id);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(WEIGHT_UB + uint64_t(id) * 32U);
        if (weightUsed_[id])
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        pto::pto_copy_gm_to_ubuf_align_v2(
            ub, reinterpret_cast<__gm__ uint8_t*>(address), 0U, 1U, sizeof(float), 0U, 0U, false, 0U, sizeof(float),
            32U);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        pto::pto_copy_ubuf_to_gm_align_v2(
            reinterpret_cast<__gm__ uint8_t*>(destination), ub, 0U, 1U, sizeof(float), 0U, sizeof(float), 32U);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
        weightUsed_[id] = true;
    }

    uint32_t nextInput_ = 0U, nextOutput_ = 0U, nextWeight_ = 0U;
    bool inputUsed_[QUEUE_DEPTH]{};
    bool outputUsed_[QUEUE_DEPTH]{};
    bool weightUsed_[QUEUE_DEPTH]{};
};

#endif

#endif // PTO_MOE_EP_COMBINE_MATH_H_
