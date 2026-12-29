/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "routed_common.hpp"

// Stages 0 and 7 are consecutive collectives even though their stage indices differ by seven.
__ccu__ CcuEvent ReduceGetBroadcastNotify(
    ParallelGroup<Gm>& ingress, ParallelGroup<Gm>& reduced, Gm& source, Gm& destination, Signal& remote, uint32_t self,
    uint32_t peer)
{
    auto ctx = ccu::GetContext();
    auto sum = TREDUCE<CollEngine::CCU>(ingress, reduced, ReduceOp::Sum, ctx);
    auto g1 = TGET_ASYNC<CollEngine::CCU>(ingress[self], source, ctx, peer, sum);
    auto g2 = TGET_ASYNC<CollEngine::CCU>(ingress[self], source, ctx, peer, g1);
    auto g3 = TGET_ASYNC<CollEngine::CCU>(ingress[self], source, ctx, peer, g2);
    auto g4 = TGET_ASYNC<CollEngine::CCU>(ingress[self], source, ctx, peer, g3);
    auto g5 = TGET_ASYNC<CollEngine::CCU>(ingress[self], source, ctx, peer, g4);
    auto g6 = TGET_ASYNC<CollEngine::CCU>(ingress[self], source, ctx, peer, g5);
    auto sent = TBROADCAST<CollEngine::CCU>(reduced, ingress, ctx, g6);
    return TPUT_ASYNC_NOTIFY<CollEngine::CCU>(destination, reduced[self], remote, 7, NotifyOp::Set, ctx, peer, sent);
}

__global__ __aicore__ void long_chain(__gm__ uint64_t* addresses, uint64_t resultVA, int words, uint32_t self)
{
    Gm views[4][2];
    BindRoutedViews(addresses, words, views);
    const uint32_t peer = 1 - self;
    Signal remote(reinterpret_cast<__gm__ int32_t*>(addresses[8 + peer]));
    ParallelGroup<Gm> ingress(views[1], 2, self);
    ParallelGroup<Gm> reduced(views[2], 2, self);
    const auto event = ReduceGetBroadcastNotify(ingress, reduced, views[0][peer], views[3][peer], remote, self, peer);
    *reinterpret_cast<volatile __gm__ uint64_t*>(resultVA) =
        CheckNotification(event, addresses, words, self, self == 0 ? 0x3c00 : 0x4000);
    dcci(reinterpret_cast<__gm__ void*>(resultVA), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

extern "C" __attribute__((visibility("default"))) void launch_long_chain(
    void* stream, uint64_t addressesVA, uint64_t resultVA, int words, uint32_t self, CcuExecContext ctx)
{
    long_chain<<<1, nullptr, stream>>>(reinterpret_cast<__gm__ uint64_t*>(addressesVA), resultVA, words, self, ctx);
}
