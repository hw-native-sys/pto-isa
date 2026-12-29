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

__global__ __aicore__ void interleaved(__gm__ uint64_t* bases, int words, int rank)
{
    Gm groups[4][2];
    BindGroups(groups, bases, words);
    ParallelGroup<Gm> in1(groups[0], 2, 0);
    ParallelGroup<Gm> in2(groups[3], 2, 0);
    ParallelGroup<Gm> out1(groups[1], 2, 0);
    ParallelGroup<Gm> out2(groups[2], 2, 0);
    auto tmp1 = ccu::ScratchLike(in1[0]);
    auto tmp2 = ccu::ScratchLike(in2[0]);
    auto a = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(in1), tmp1, ReduceOp::Sum);
    auto b = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(in2), tmp2, ReduceOp::Sum);
    auto first = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(out1), tmp1);
    auto done = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(out2), tmp2);
    if (!done.Wait()) {
        trap();
    }
}

extern "C" __attribute__((visibility("default"))) void launch_interleaved(
    void* stream, uint64_t bases, int words, int rank, CcuExecContext ctx)
{
    interleaved<<<1, nullptr, stream>>>(reinterpret_cast<__gm__ uint64_t*>(bases), words, rank, ctx);
}
