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

#include "kernel_operator.h"
#include "common/layout/memory_layout.hpp"
#include <pto/common/arch_cce_intrinsic.hpp>

constexpr uint32_t kA8W4HalfK = 128U;
constexpr uint32_t kA8W4PanelN = 256U;
constexpr uint32_t kA8W4UbSlots = 4U;
constexpr uint32_t kA8W4W4SlotBytes = kA8W4HalfK * kA8W4PanelN / 2U;
constexpr uint32_t kA8W4W8Base = kA8W4UbSlots * kA8W4W4SlotBytes;

#if defined(__DAV_VEC__)
__tf__ AICORE void ExpandA8W4Zn32Half(uint32_t srcUb, uint32_t dstUb, uint32_t packedBytes)
{
    auto* src = reinterpret_cast<__ubuf__ int8_t*>(static_cast<uint64_t>(srcUb));
    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uint64_t>(dstUb));
    const uint16_t repeats = packedBytes / (CCE_VL / 2U);
    __VEC_SCOPE__
    {
        vector_s8 packed;
        vector_s8 high;
        vector_s8 low;
        vector_s8 selected;
        vector_s8 mask;
        vector_s8 decoded;
        vector_bool all = pset_b8(PAT_ALL);
        vector_bool even = pset_b16(PAT_ALL);
        vdup(mask, static_cast<int8_t>(0x9c), all, MODE_ZEROING);
        for (uint16_t i = 0; i < repeats; ++i) {
            vlds(packed, src, i * (CCE_VL / 2U), US_B8);
            vshrs(high, packed, 2, all, MODE_ZEROING);
            vshls(low, packed, 4, all, MODE_ZEROING);
            vshrs(low, low, 2, all, MODE_ZEROING);
            vsel(selected, low, high, even);
            vand(decoded, selected, mask, all, MODE_ZEROING);
            vsts((vector_u8&)decoded, dst, i * CCE_VL * kA8W4UbSlots, NORM_B8, all);
        }
    }
}
#endif

constexpr uint16_t kA8W4BReady = 0U;
constexpr uint16_t kA8W4BFree = 1U;

#if defined(__DAV_VEC__)
// Source is one expert's packed [K/32, physicalN, 16] tensor.
// GMM1 reads Gate/Up as alternating half-width bursts, GMM2 reads one
// contiguous N slice. Both write the same compact ZN32 B-panel layout.
struct A8W4WeightTask {
    __gm__ uint8_t* weight = nullptr;
    uint32_t reductionK = 0U;
    uint32_t physicalN = 0U;
    uint32_t firstN = 0U;
    uint32_t tileN = 0U;
    uint32_t concatStrideN = 0U; // physical full-N/2 for GMM1, 0 for GMM2
};

class A8W4WeightPrologue {
public:
    AICORE inline void Init(const A8W4L1Layout& layout)
    {
        layout_ = layout;
        loadSeq_ = computeSeq_ = panelSeq_ = 0U;
        for (uint32_t slot = 0; slot < kA8W4UbSlots; ++slot) {
            const auto ev = Event(slot);
            set_flag(PIPE_V, PIPE_MTE2, ev);
            set_flag(PIPE_MTE3, PIPE_V, ev);
        }
    }

    AICORE inline void Run(const A8W4WeightTask& task)
    {
        const uint32_t panelCount = (task.reductionK + kA8W4TileK - 1U) / kA8W4TileK;
        const uint32_t totalHalves = 2U * panelCount;
        uint32_t nextHalf = 0U;
        for (; nextHalf < 2U && nextHalf < totalHalves; ++nextHalf)
            LoadHalf(task, nextHalf);

        for (uint32_t panel = 0; panel < panelCount; ++panel) {
            const uint32_t l1 = layout_.bOffsets[panelSeq_ % layout_.bBufferNum];
            for (uint32_t half = 0; half < 2U; ++half) {
                const uint32_t realK = HalfK(task, 2U * panel + half);
                const uint32_t slot = computeSeq_ & (kA8W4UbSlots - 1U);
                const auto ev = Event(slot);
                const uint32_t src = slot * kA8W4W4SlotBytes;
                const uint32_t dst = kA8W4W8Base + slot * CCE_VL;

                wait_flag(PIPE_MTE2, PIPE_V, ev);
                wait_flag(PIPE_MTE3, PIPE_V, ev);
                if (realK != 0U)
                    ExpandA8W4Zn32Half(src, dst, realK * task.tileN / 2U);
                set_flag(PIPE_V, PIPE_MTE2, ev);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

                if (nextHalf < totalHalves)
                    LoadHalf(task, nextHalf++);
                if (half == 0U)
                    wait_intra_block(PIPE_MTE3, kA8W4BFree);

                if (realK != 0U) {
                    constexpr uint32_t chunkBlocks = CCE_VL / 32U;
                    copy_ubuf_to_cbuf(
                        reinterpret_cast<__cbuf__ uint8_t*>(l1 + half * kA8W4HalfK * task.tileN),
                        reinterpret_cast<__ubuf__ uint8_t*>(dst), 0, realK * task.tileN / CCE_VL, chunkBlocks,
                        (kA8W4UbSlots - 1U) * chunkBlocks, 0);
                }
                set_flag(PIPE_MTE3, PIPE_V, ev);
                ++computeSeq_;
            }
            set_intra_block(PIPE_MTE3, kA8W4BReady);
            ++panelSeq_;
        }
    }

    AICORE inline void Finish()
    {
        for (uint32_t i = 0; i < layout_.bBufferNum; ++i)
            wait_intra_block(PIPE_MTE3, kA8W4BFree);
        for (uint32_t i = 0; i < kA8W4UbSlots; ++i) {
            const auto ev = Event(i);
            wait_flag(PIPE_MTE3, PIPE_V, ev);
            wait_flag(PIPE_V, PIPE_MTE2, ev);
        }
    }

private:
    AICORE inline static event_t Event(uint32_t slot) { return static_cast<event_t>(slot); }
    AICORE inline static uint32_t HalfK(const A8W4WeightTask& task, uint32_t halfSeq)
    {
        const uint32_t k = halfSeq * kA8W4HalfK;
        return k >= task.reductionK ? 0U : (task.reductionK - k < kA8W4HalfK ? task.reductionK - k : kA8W4HalfK);
    }

    AICORE inline void LoadHalf(const A8W4WeightTask& task, uint32_t halfSeq)
    {
        const uint32_t slot = loadSeq_ & (kA8W4UbSlots - 1U);
        const auto ev = Event(slot);
        const uint32_t realK = HalfK(task, halfSeq);
        wait_flag(PIPE_V, PIPE_MTE2, ev);
        if (realK != 0U) {
            const uint32_t k = halfSeq * kA8W4HalfK;
            const uint64_t offset = (static_cast<uint64_t>(k / 32U) * task.physicalN + task.firstN) * 16U;
            const bool concat = task.concatStrideN != 0U;
            const uint32_t cols = concat ? task.tileN / 2U : task.tileN;
            const uint32_t bursts = realK / 32U * (concat ? 2U : 1U);
            const uint32_t burstBytes = cols * 16U;
            const uint64_t gmStride = static_cast<uint64_t>(concat ? task.concatStrideN : task.physicalN) * 16U;
            pto_copy_gm_to_ubuf_align_v2(
                reinterpret_cast<__ubuf__ uint8_t*>(slot * kA8W4W4SlotBytes), task.weight + offset, 0, bursts,
                burstBytes, 0, 0, false, 0, gmStride, burstBytes);
        }
        set_flag(PIPE_MTE2, PIPE_V, ev);
        ++loadSeq_;
    }

    A8W4L1Layout layout_{};
    uint32_t loadSeq_ = 0U;
    uint32_t computeSeq_ = 0U;
    uint32_t panelSeq_ = 0U;
};
#endif
