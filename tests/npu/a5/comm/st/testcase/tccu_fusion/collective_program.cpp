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

__ccu__ CcuEvent BroadcastReduce(ParallelGroup<Gm>& input, ParallelGroup<Gm>& intermediate, ParallelGroup<Gm>& output)
{
    auto broadcastCtx = ccu::GetContext();
    auto reduceCtx = ccu::GetContext();
    auto broadcast = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(intermediate), ccu::WithRoot<0>(input), broadcastCtx);
    return TREDUCE<CollEngine::CCU>(
        ccu::WithRoot<0>(intermediate), ccu::WithRoot<0>(output), ReduceOp::Sum, reduceCtx, broadcast);
}

__ccu__ CcuEvent
BroadcastReduceBroadcast(ParallelGroup<Gm>& input, ParallelGroup<Gm>& intermediate, ParallelGroup<Gm>& output)
{
    auto scratch = ccu::ScratchLike(input[0]);
    auto broadcastCtx = ccu::GetContext();
    auto reduceCtx = ccu::GetContext();
    auto publishCtx = ccu::GetContext();
    auto broadcast = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(intermediate), ccu::WithRoot<0>(input), broadcastCtx);
    auto reduce =
        TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(intermediate), scratch, ReduceOp::Sum, reduceCtx, broadcast);
    return TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(output), scratch, publishCtx, reduce);
}
