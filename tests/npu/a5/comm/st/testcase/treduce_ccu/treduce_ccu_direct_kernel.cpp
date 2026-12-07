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
#include "pto/comm/async/ccu/ccu_types.hpp"
#include "pto/comm/comm_types.hpp"
#include "pto/common/pto_tile.hpp"

using namespace pto;
using namespace pto::comm;

using ShapeType = Shape<1, 1, 1, 1, -1>;
using StrideType = pto::Stride<-1, -1, -1, -1, 1>;
using Gm = GlobalTensor<half, ShapeType, StrideType, Layout::ND>;

__global__ __aicore__ void collective_direct(
    __gm__ uint64_t* args, __gm__ uint64_t* result, int words, int root, int reduction, CcuExecContext ctx)
{
    dcci(reinterpret_cast<__gm__ void*>(args), cache_line_t::SINGLE_CACHE_LINE);
    Gm inputs[2];
    Gm outputs[2];
    const ShapeType shape(1, 1, 1, 1, words);
    const StrideType stride(words, words, words, words, 1);
    for (int rank = 0; rank < 2; ++rank) {
        inputs[rank] = Gm(reinterpret_cast<__gm__ half*>(args[rank]), shape, stride);
        outputs[rank] = Gm(reinterpret_cast<__gm__ half*>(args[2 + rank]), shape, stride);
    }
    ParallelGroup<Gm> in(inputs, 2, root);
    ParallelGroup<Gm> out(outputs, 2, root);
    const CcuEvent event = TREDUCE<CollEngine::CCU>(in, out, static_cast<ReduceOp>(reduction), ctx);
    result[0] = event.recordVA;
    result[1] = event.seq;
    dcci(reinterpret_cast<__gm__ void*>(result), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

extern "C" __attribute__((visibility("default"))) void launch_ccu_collective_direct(
    void* stream, uint64_t argsVA, uint64_t resultVA, int words, int root, int reduction, CcuExecContext ctx)
{
    collective_direct<<<1, nullptr, stream>>>(
        reinterpret_cast<__gm__ uint64_t*>(argsVA), reinterpret_cast<__gm__ uint64_t*>(resultVA), words, root,
        reduction, ctx);
}
