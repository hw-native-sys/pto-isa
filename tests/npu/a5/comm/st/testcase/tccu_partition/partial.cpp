/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "partition_test.hpp"

__global__ __aicore__ void partial(__gm__ uint64_t* bases, int words, int rank)
{
    Gm groups[3][2];
    BindGroups(groups, bases, words);
    ParallelGroup<Gm> in(groups[0], 2, 0);
    ParallelGroup<Gm> mid(groups[1], 2, 0);
    ParallelGroup<Gm> out(groups[2], 2, 0);
    auto first = ccu::ScratchLike(in[0]);
    auto reduced = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(in), first, ReduceOp::Sum);
    auto ready = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(mid), first, reduced);
    ready.Wait();
    AddBias(mid[rank], bases, mid[rank].data());
    auto second = ccu::ScratchLike(mid[0]);
    auto sum = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(mid), second, ReduceOp::Sum);
    auto done = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(out), second, sum);
    if (!done.Wait()) {
        trap();
    }
}

extern "C" __attribute__((visibility("default"))) void launch_partial(
    void* stream, uint64_t bases, int words, int rank, CcuExecContext ctx)
{
    partial<<<1, nullptr, stream>>>(reinterpret_cast<__gm__ uint64_t*>(bases), words, rank, ctx);
}
