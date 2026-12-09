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

#include "ccu_gemm_ar.hpp"

namespace ccu_gemm_ar {
namespace {

using namespace pto::comm;
using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
using Gm = pto::GlobalTensor<half, Shape, pto::Stride<1, 1, 1, 1, 1>>;

__aicore__ inline void WaitGroup(const __gm__ ProgressArgs& args, uint32_t group)
{
    auto* ptr = reinterpret_cast<__gm__ int32_t*>(args.ready) + uint64_t{group} * kReadyStride;
    const int32_t expect = static_cast<int32_t>(args.spans[group].tiles);
    while (true) {
        dcci(ptr, cache_line_t::SINGLE_CACHE_LINE);
        if (*reinterpret_cast<volatile __gm__ int32_t*>(ptr) == expect) {
            return;
        }
    }
}

__aicore__ inline void BindShard(
    Gm* inputs, Gm* outputs, const __gm__ ProgressArgs& args, uint32_t group, uint32_t root)
{
    const uint64_t tileElems = uint64_t{kTileM} * kTileN;
    const uint64_t start = uint64_t{args.spans[group].packedTile} + uint64_t{root} * args.spans[group].shardTiles;
    const uint64_t count = uint64_t{args.spans[group].shardTiles} * tileElems;
    const uint64_t elem = start * tileElems;
    for (uint32_t peer = 0; peer < args.ranks; ++peer) {
        inputs[peer] = Gm(reinterpret_cast<__gm__ half*>(args.partial[peer]) + elem, Shape(count));
        outputs[peer] = Gm(reinterpret_cast<__gm__ half*>(args.output[peer]) + elem, Shape(count));
    }
}

} // namespace

__ccu__ CcuEvent AllReduce(ParallelGroup<Gm>& input, ParallelGroup<Gm>& output)
{
    auto scratch = ccu::ScratchLike(input[0]);
    auto reduceCtx = ccu::GetContext();
    auto broadcastCtx = ccu::GetContext();
    auto reduced = TREDUCE<CollEngine::CCU>(input, scratch, ReduceOp::Sum, reduceCtx);
    return TBROADCAST<CollEngine::CCU>(output, scratch, broadcastCtx, reduced);
}

__global__ __aicore__ void gemm_ar_aiv(__gm__ const ProgressArgs* args)
{
    const uint32_t root = args->self;
    for (uint32_t group = 0; group < args->groups; ++group) {
        WaitGroup(*args, group);
        Gm inputs[kMaxRanks];
        Gm outputs[kMaxRanks];
        BindShard(inputs, outputs, *args, group, root);
        ParallelGroup<Gm> in(inputs, static_cast<int>(args->ranks), static_cast<int>(root));
        ParallelGroup<Gm> out(outputs, static_cast<int>(args->ranks), static_cast<int>(root));
        const auto event = AllReduce(in, out);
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

extern "C" void LaunchGemmArAiv(void* stream, uint64_t argsVA, pto::comm::CcuExecContext context)
{
    ccu_gemm_ar::gemm_ar_aiv<<<1, nullptr, stream>>>(
        reinterpret_cast<__gm__ const ccu_gemm_ar::ProgressArgs*>(argsVA), context);
}
