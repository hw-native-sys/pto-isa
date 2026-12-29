/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "aiv_common.hpp"

namespace ccu_gemm_ar {

__global__ __aicore__ void gemm_ar_inline_aiv(__gm__ const ProgressArgs* args)
{
    const uint32_t root = args->self;
    for (uint32_t group = 0; group < args->groups; ++group) {
        WaitGroup(*args, group);
        Gm inputs[kMaxRanks];
        Gm outputs[kMaxRanks];
        BindShard(inputs, outputs, *args, group, root);
        ParallelGroup<Gm> in(inputs, static_cast<int>(args->ranks), static_cast<int>(root));
        ParallelGroup<Gm> out(outputs, static_cast<int>(args->ranks), static_cast<int>(root));
        auto scratch = ccu::ScratchLike(in[0]);
        auto reduced = TREDUCE<CollEngine::CCU>(in, scratch, ReduceOp::Sum);
        const auto event = TBROADCAST<CollEngine::CCU>(out, scratch, reduced);
        if (!event.valid()) {
            trap();
            return;
        }
        Signal done(reinterpret_cast<__gm__ int32_t*>(event.recordVA));
        TWAIT(done, static_cast<int32_t>(event.seq), WaitCmp::GE);
        pipe_barrier(PIPE_ALL);
    }
}

} // namespace ccu_gemm_ar

extern "C" void LaunchGemmArInlineAiv(void* stream, uint64_t argsVA, pto::comm::CcuExecContext context)
{
    ccu_gemm_ar::gemm_ar_inline_aiv<<<1, nullptr, stream>>>(
        reinterpret_cast<__gm__ const ccu_gemm_ar::ProgressArgs*>(argsVA), context);
}
