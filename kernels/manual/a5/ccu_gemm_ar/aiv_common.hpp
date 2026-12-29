/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CCU_GEMM_AR_AIV_COMMON_HPP
#define PTO_CCU_GEMM_AR_AIV_COMMON_HPP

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
} // namespace ccu_gemm_ar

#endif
