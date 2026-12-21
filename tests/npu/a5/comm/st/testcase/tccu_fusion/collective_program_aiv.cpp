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

__global__ __aicore__ void collective_program(
    __gm__ const uint64_t* addresses, uint64_t resultVA, int words, int rank, bool publish, uint32_t round)
{
    if (get_block_idx() != round) {
        return;
    }
    dcci(reinterpret_cast<__gm__ void*>(const_cast<__gm__ uint64_t*>(addresses)), cache_line_t::SINGLE_CACHE_LINE);
    Gm views[3][2];
    for (int i = 0; i < 3; ++i) {
        for (int rank = 0; rank < 2; ++rank) {
            views[i][rank] =
                Gm(reinterpret_cast<__gm__ half*>(addresses[2 * i + rank]), ProgramShape(1, 1, 1, 1, words),
                   ProgramStride(words, words, words, words, 1));
        }
    }
    ParallelGroup<Gm> input(views[0], 2, 0);
    ParallelGroup<Gm> intermediate(views[1], 2, 0);
    ParallelGroup<Gm> output(views[2], 2, 0);
    const auto event =
        publish ? BroadcastReduceBroadcast(input, intermediate, output) : BroadcastReduce(input, intermediate, output);
    const bool submitted = event.valid();
    uint16_t observed = 0;
    if (submitted) {
        Signal completion(reinterpret_cast<__gm__ int32_t*>(event.recordVA));
        TWAIT(completion, static_cast<int32_t>(event.seq), WaitCmp::GE);
        pipe_barrier(PIPE_ALL);
        auto* last = reinterpret_cast<__gm__ uint16_t*>(output[rank].data()) + words - 1;
        dcci(reinterpret_cast<__gm__ void*>(last), cache_line_t::SINGLE_CACHE_LINE);
        observed = *last;
    }
    auto* result = reinterpret_cast<__gm__ uint64_t*>(resultVA);
    result[0] = submitted ? event.seq : 0;
    result[1] = observed;
    dcci(reinterpret_cast<__gm__ void*>(resultVA), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

extern "C" __attribute__((visibility("default"))) void launch_collective_program(
    void* stream, uint64_t addressesVA, uint64_t resultVA, int words, int rank, bool publish, uint32_t round,
    CcuExecContext ctx)
{
    collective_program<<<2, nullptr, stream>>>(
        reinterpret_cast<__gm__ const uint64_t*>(addressesVA), resultVA, words, rank, publish, round,
        publish ? CcuExecContext{} : ctx, publish ? ctx : CcuExecContext{});
}
