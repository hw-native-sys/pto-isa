/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/comm/comm_types.hpp>

using namespace pto;
using namespace pto::comm;

using ProgramShape = Shape<1, 1, 1, 1, -1>;
using ProgramStride = pto::Stride<-1, -1, -1, -1, 1>;
using Gm = GlobalTensor<half, ProgramShape, ProgramStride, Layout::ND>;

__ccu__ CcuEvent GetReduceNotify(
    ParallelGroup<Gm>& ingress, ParallelGroup<Gm>& reduced, Gm& source, Gm& destination, Signal& remote, uint32_t self,
    uint32_t peer)
{
    auto ctx = ccu::GetContext();
    auto data = TGET_ASYNC<CollEngine::CCU>(ingress[self], source, ctx, peer);
    auto sum = TREDUCE<CollEngine::CCU>(ingress, reduced, ReduceOp::Sum, ctx, data);
    return TPUT_ASYNC_NOTIFY<CollEngine::CCU>(destination, reduced[self], remote, 7, NotifyOp::Set, ctx, peer, sum);
}

__ccu__ RecordEvent CopyRoundTrip(Gm& source, Gm& local, Gm& destination, uint32_t peer)
{
    auto ctx = ccu::GetContext();
    auto copied = TGET_ASYNC<CollEngine::CCU>(local, source, ctx, peer);
    auto sent = TPUT_ASYNC<CollEngine::CCU>(destination, local, ctx, peer, copied);
    auto readBack = TGET<CollEngine::CCU>(local, destination, ctx, peer, sent);
    return TPUT<CollEngine::CCU>(destination, local, ctx, peer, readBack);
}

__ccu__ void NotifyThenWait(Signal& remote, Signal& local, uint32_t peer)
{
    auto ctx = ccu::GetContext();
    TNOTIFY<CollEngine::CCU>(remote, -7, NotifyOp::Set, ctx, peer);
    TWAIT<CollEngine::CCU>(local, -7, WaitCmp::EQ, ctx);
}

__ccu__ bool SampleSignal(Signal& local, int32_t expected, WaitCmp cmp)
{
    auto ctx = ccu::GetContext();
    return TTEST<CollEngine::CCU>(local, expected, cmp, ctx);
}
