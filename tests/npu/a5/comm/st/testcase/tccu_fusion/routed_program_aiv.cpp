/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

using namespace pto;
using namespace pto::comm;

using ProgramShape = Shape<1, 1, 1, 1, -1>;
using ProgramStride = pto::Stride<-1, -1, -1, -1, 1>;
using Gm = GlobalTensor<half, ProgramShape, ProgramStride, Layout::ND>;

__global__ __aicore__ void routed_program(
    __gm__ uint64_t* addresses, uint64_t resultVA, int words, uint32_t self, uint32_t mode)
{
    auto* raw = reinterpret_cast<__gm__ void*>(addresses);
    dcci(raw, cache_line_t::SINGLE_CACHE_LINE);
    dcci(reinterpret_cast<__gm__ void*>(addresses + 8), cache_line_t::SINGLE_CACHE_LINE);
    Gm views[4][2];
    for (int i = 0; i < 4; ++i) {
        for (int rank = 0; rank < 2; ++rank) {
            views[i][rank] =
                Gm(reinterpret_cast<__gm__ half*>(addresses[2 * i + rank]), ProgramShape(1, 1, 1, 1, words),
                   ProgramStride(words, words, words, words, 1));
        }
    }
    const uint32_t peer = 1 - self;
    Signal local(reinterpret_cast<__gm__ int32_t*>(addresses[8 + self]));
    Signal remote(reinterpret_cast<__gm__ int32_t*>(addresses[8 + peer]));
    uint64_t result = 1;
    if (mode == 0) {
        ParallelGroup<Gm> ingress(views[1], 2, self);
        ParallelGroup<Gm> reduced(views[2], 2, self);
        const auto event = GetReduceNotify(ingress, reduced, views[0][peer], views[3][peer], remote, self, peer);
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
                visible &= received[offset] == 0x4200;
            }
        }
        const bool completed = event.Wait();
        result = completed && visible ? 1 : 0;
    } else if (mode == 1) {
        CopyRoundTrip(views[0][peer], views[1][self], views[3][peer], peer);
    } else if (mode == 2) {
        NotifyThenWait(remote, local, peer);
    } else if (mode == 3) {
        result = (self == 0 ? SampleSignal(local, -7, WaitCmp::EQ) : SampleSignal(local, 0, WaitCmp::NE)) ? 2 : 1;
    } else {
        result = SampleSignal(local, SampleSignal(local, 0, WaitCmp::EQ) ? 0 : 1, WaitCmp::EQ) ? 2 : 1;
    }
    *reinterpret_cast<volatile __gm__ uint64_t*>(resultVA) = result;
    dcci(reinterpret_cast<__gm__ void*>(resultVA), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

extern "C" __attribute__((visibility("default"))) void launch_routed_program(
    void* stream, uint64_t addressesVA, uint64_t resultVA, int words, uint32_t self, uint32_t mode, CcuExecContext ctx)
{
    routed_program<<<1, nullptr, stream>>>(
        reinterpret_cast<__gm__ uint64_t*>(addressesVA), resultVA, words, self, mode,
        mode == 0 ? ctx : CcuExecContext{}, mode == 1 ? ctx : CcuExecContext{}, mode == 2 ? ctx : CcuExecContext{},
        mode >= 3 ? ctx : CcuExecContext{});
}
