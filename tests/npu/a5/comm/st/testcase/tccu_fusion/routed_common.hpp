/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_CCU_ROUTED_COMMON_HPP
#define PTO_TESTS_CCU_ROUTED_COMMON_HPP

#include <pto/pto-inst.hpp>
#include <pto/comm/comm_types.hpp>

using namespace pto;
using namespace pto::comm;

using ProgramShape = Shape<1, 1, 1, 1, -1>;
using ProgramStride = pto::Stride<-1, -1, -1, -1, 1>;
using Gm = GlobalTensor<half, ProgramShape, ProgramStride, Layout::ND>;

__aicore__ inline void BindRoutedViews(__gm__ uint64_t* addresses, int words, Gm (&views)[4][2])
{
    auto* raw = reinterpret_cast<__gm__ void*>(addresses);
    dcci(raw, cache_line_t::SINGLE_CACHE_LINE);
    dcci(reinterpret_cast<__gm__ void*>(addresses + 8), cache_line_t::SINGLE_CACHE_LINE);
    for (int i = 0; i < 4; ++i) {
        for (int rank = 0; rank < 2; ++rank) {
            views[i][rank] =
                Gm(reinterpret_cast<__gm__ half*>(addresses[2 * i + rank]), ProgramShape(1, 1, 1, 1, words),
                   ProgramStride(words, words, words, words, 1));
        }
    }
}

__aicore__ inline bool CheckNotification(
    CcuEvent event, __gm__ uint64_t* addresses, int words, uint32_t self, uint16_t expected)
{
    const uint64_t signalVA = addresses[8 + self];
    const auto* signal = reinterpret_cast<const volatile __gm__ uint64_t*>(signalVA);
    bool visible = false;
    for (uint32_t spin = 0; event.valid() && spin < 1000000; ++spin) {
        dcci(reinterpret_cast<__gm__ void*>(signalVA), cache_line_t::SINGLE_CACHE_LINE);
        if (*signal == 7) {
            visible = true;
            break;
        }
    }
    if (visible) {
        pipe_barrier(PIPE_ALL);
        const uint64_t receivedVA = addresses[6 + self];
        const auto* received = reinterpret_cast<const volatile __gm__ uint16_t*>(receivedVA);
        for (int offset = 0; offset < words; ++offset) {
            if (offset % (64 / sizeof(uint16_t)) == 0) {
                dcci(
                    reinterpret_cast<__gm__ void*>(receivedVA + offset * sizeof(uint16_t)),
                    cache_line_t::SINGLE_CACHE_LINE);
            }
            visible &= received[offset] == expected;
        }
    }
    const bool completed = event.Wait();
    return completed && visible;
}

#endif
