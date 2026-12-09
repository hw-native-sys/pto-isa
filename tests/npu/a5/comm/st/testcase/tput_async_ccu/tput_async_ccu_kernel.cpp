/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "pto/pto-inst.hpp"

#include "../common.hpp"

using namespace pto;
using namespace pto::comm;
using namespace pto::comm::st;

extern "C" __global__ AICORE void tput_async_ccu(
    uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t ranks)
{
    CcuExecContext ctx{state};
    auto oneDst = MakePayload(dst + sizeof(uint64_t), 1);
    auto oneSrc = MakePayload(src + 3 * sizeof(uint64_t), 1);
    auto badView = MakePayload(dst + 1152 * sizeof(uint64_t), 1);
    const auto badPeer = TPUT_ASYNC<CollEngine::CCU>(oneDst, oneSrc, ctx, ranks);
    const auto outOfRange = TPUT_ASYNC<CollEngine::CCU>(badView, oneSrc, ctx, peer);

    const uint32_t srcOffsets[] = {3, 8, 64};
    const uint32_t dstOffsets[] = {1, 24, 600};
    const uint32_t sizes[] = {1, 8, 513};
    CcuEvent events[3];
    for (uint32_t i = 0; i < 3; ++i) {
        auto target = MakePayload(dst + dstOffsets[i] * sizeof(uint64_t), sizes[i]);
        auto source = MakePayload(src + srcOffsets[i] * sizeof(uint64_t), sizes[i]);
        events[i] = TPUT_ASYNC<CollEngine::CCU>(target, source, ctx, peer);
    }
    bool ok = !badPeer.valid() && !outOfRange.valid();
    for (const auto& event : events) {
        ok = event.Wait() && ok;
    }
    StoreResult(result, FinishCcu(ctx) && ok);
}

extern "C" __attribute__((visibility("default"))) void launch_tput_async_ccu(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t ranks)
{
    tput_async_ccu<<<1, nullptr, stream>>>(state, dst, src, result, peer, ranks);
}

extern "C" __global__ AICORE void put_to_peers(uint64_t state, uint64_t addresses, uint64_t result, uint32_t ranks)
{
    auto* bases = reinterpret_cast<__gm__ const uint64_t*>(addresses);
    dcci(reinterpret_cast<__gm__ void*>(addresses), cache_line_t::SINGLE_CACHE_LINE);
    CcuExecContext ctx{state};
    auto source = MakePayload(bases[0], 8);
    bool accepted = true;
    for (uint32_t peer = 1; peer < ranks; ++peer) {
        auto destination = MakePayload(bases[peer] + 64, 8);
        accepted = TPUT_ASYNC<CollEngine::CCU>(destination, source, ctx, peer).valid() && accepted;
    }
    auto extra = MakePayload(bases[1] + 128, 8);
    const bool full = !TPUT_ASYNC<CollEngine::CCU>(extra, source, ctx, 1).valid();
    StoreResult(result, accepted && full);
}

extern "C" __attribute__((visibility("default"))) void launch_put_to_peers(
    void* stream, uint64_t state, uint64_t addresses, uint64_t result, uint32_t ranks)
{
    put_to_peers<<<1, nullptr, stream>>>(state, addresses, result, ranks);
}

extern "C" __global__ AICORE void stop_tput_async_ccu(uint64_t state)
{
    CcuExecContext ctx{state};
    if (!FinishCcu(ctx)) {
        trap();
    }
}

extern "C" __attribute__((visibility("default"))) void launch_stop_tput_async_ccu(void* stream, uint64_t state)
{
    stop_tput_async_ccu<<<1, nullptr, stream>>>(state);
}

extern "C" __global__ AICORE void tput_async_ccu_rejections(
    uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t rank)
{
    CcuExecContext ctx{state};
    auto source = MakePayload(src, 8);
    auto destination = MakePayload(dst, 8);
    auto shortDestination = MakePayload(dst, 7);
    auto unalignedDestination = MakePayload(dst + 1, 8);
    auto shortWordSource = MakePayload<uint16_t>(src, 3);
    auto shortWordDestination = MakePayload<uint16_t>(dst, 4);
    auto largeSource = MakePayload(src, 9);
    auto largeDestination = MakePayload(dst, 9);
    using StridedShape = Shape<1, 1, 1, 2, 4>;
    using StridedStride = pto::Stride<16, 16, 16, 8, 1>;
    GlobalTensor<uint64_t, StridedShape, StridedStride, Layout::ND> stridedSource(
        reinterpret_cast<__gm__ uint64_t*>(src));

    const auto self = TPUT_ASYNC<CollEngine::CCU>(destination, source, ctx, rank);
    const auto tooShort = TPUT_ASYNC<CollEngine::CCU>(shortDestination, source, ctx, peer);
    const auto unaligned = TPUT_ASYNC<CollEngine::CCU>(unalignedDestination, source, ctx, peer);
    const auto unalignedBytes = TPUT_ASYNC<CollEngine::CCU>(shortWordDestination, shortWordSource, ctx, peer);
    const auto oversized = TPUT_ASYNC<CollEngine::CCU>(largeDestination, largeSource, ctx, peer);
    const auto strided = TPUT_ASYNC<CollEngine::CCU>(destination, stridedSource, ctx, peer);
    const auto valid = TPUT_ASYNC<CollEngine::CCU>(destination, source, ctx, peer);
    const bool copied = valid.Wait();
    auto secondDestination = MakePayload(dst + 64, 8);
    const auto exhausted = TPUT_ASYNC<CollEngine::CCU>(secondDestination, source, ctx, peer);

    const bool rejected = !self.valid() && !tooShort.valid() && !unaligned.valid() && !unalignedBytes.valid() &&
                          !oversized.valid() && !strided.valid() && !exhausted.valid();
    StoreResult(result, FinishCcu(ctx) && rejected && copied);
}

extern "C" __attribute__((visibility("default"))) void launch_tput_async_ccu_rejections(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t rank)
{
    tput_async_ccu_rejections<<<1, nullptr, stream>>>(state, dst, src, result, peer, rank);
}
