/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "partition_test.hpp"

__global__ __aicore__ void relay_bias(__gm__ uint64_t* bases, int words, int rank)
{
    Gm groups[3][2];
    BindGroups(groups, bases, words);
    ParallelGroup<Gm> src(groups[0], 2, rank);
    ParallelGroup<Gm> tmp(groups[1], 2, rank);
    ParallelGroup<Gm> dst(groups[2], 2, rank);
    const uint32_t peer = 1 - rank;
    auto got = TGET_ASYNC<CollEngine::CCU>(tmp[rank], src[peer], peer);
    got.Wait();
    AddBias(tmp[rank], bases, tmp[rank].data());
    auto sent = TPUT_ASYNC<CollEngine::CCU>(dst[peer], tmp[rank], peer);
    if (!sent.Wait()) {
        trap();
    }
}

extern "C" __attribute__((visibility("default"))) void launch_relay_bias(
    void* stream, uint64_t bases, int words, int rank, CcuExecContext ctx)
{
    relay_bias<<<1, nullptr, stream>>>(reinterpret_cast<__gm__ uint64_t*>(bases), words, rank, ctx);
}
