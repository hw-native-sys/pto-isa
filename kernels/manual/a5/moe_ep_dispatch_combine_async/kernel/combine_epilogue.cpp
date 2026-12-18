/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "kernel_operator.h"
#include <pto/pto-inst.hpp>
#include "common/device_utils.hpp"
#include "common/combine_transport.hpp"
#include "combine_math.hpp"
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
constexpr uint32_t TILE = 256U;
static_assert(TILE * AIV_COUNT >= MAX_TOKENS);
static_assert(TOPK_UB + TILE * TOP_K * sizeof(int32_t) <= INVERSE_UB);
static_assert(INVERSE_UB + TILE * TOP_K * sizeof(int32_t) <= WEIGHT_UB);
using RestoreTile = VectorTile<int32_t, TILE * TOP_K>;

// Local results use the Dispatch reverse index. Remote results use the original token and TopK index.
AICORE inline bool ResolveRow(
    const CombineKernelArgs& a, uint32_t token, uint32_t local, uint32_t k, int32_t expert, RestoreTile& localRows,
    uint64_t& src, uint64_t& weight)
{
    const uint32_t localBegin = a.config.rank * LOCAL_EXPERTS;
    const uint32_t localEnd = localBegin + LOCAL_EXPERTS;
    const bool self = uint32_t(expert) >= localBegin && uint32_t(expert) < localEnd;
    if (self) {
        const int32_t row = localRows.GetValue(local * TOP_K + k);
        if (row < 0 || uint64_t(row) >= a.config.outputCapacity) {
            ReportError(a.completionAddr, EpError::METADATA);
            return false;
        }
        src = a.expertOutput + uint64_t(row) * HIDDEN * sizeof(bfloat16_t);
        weight = a.handle.recvWeights + uint64_t(row) * sizeof(float);
    } else {
        src = a.symmetric + a.layout.recvOffset + (uint64_t(token) * TOP_K + k) * a.layout.slotBytes;
        weight = src + a.layout.weightsOffset;
    }
    return true;
}

// Accumulate expert rows in original TopK order and restore weights independently.
AICORE inline bool RestoreToken(
    const CombineKernelArgs& a, uint32_t token, uint32_t local, RestoreTile& topks, RestoreTile& localRows,
    RowReducer& reducer)
{
    reducer.beginToken();
    auto* weightOutput = gm<float>(a.combinedWeights) + uint64_t(token) * TOP_K;
    for (uint32_t k = 0; k < TOP_K; ++k) {
        const int32_t expert = topks.GetValue(local * TOP_K + k);
        uint64_t src = 0, weight = 0;
        if (!ResolveRow(a, token, local, k, expert, localRows, src, weight))
            return false;
        reducer.add(src, weight, weightOutput + k);
    }
    reducer.endToken(gm<bfloat16_t>(a.combinedX) + uint64_t(token) * HIDDEN);
    return true;
}
#endif

__global__ AICORE void MoeEpCombineEpilogue(CombineKernelArgs args)
{
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
    const uint32_t core = AivIndex();
    if (core >= AIV_COUNT)
        return;

    // Preload the immutable routing data before waiting for incoming rows.
    const uint32_t q = args.config.tokens / AIV_COUNT;
    const uint32_t r = args.config.tokens % AIV_COUNT;
    const uint32_t begin = q * core + (core < r ? core : r);
    const uint32_t n = q + (core < r ? 1U : 0U);
    RestoreTile topks(1, n ? n * TOP_K : TOP_K);
    RestoreTile maps(1, n ? n * TOP_K : TOP_K);
    pto::TASSIGN(topks, TOPK_UB);
    pto::TASSIGN(maps, INVERSE_UB);
    if (n) {
        auto topkGm = flat(gm<int32_t>(args.topkIds) + uint64_t(begin) * TOP_K, n * TOP_K);
        auto localGm = flat(gm<int32_t>(args.handle.localRecvIndex) + uint64_t(begin) * TOP_K, n * TOP_K);
        pto::TLOAD(topks, topkGm);
        pto::TLOAD(maps, localGm);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    }
    WaitReceives(args);
    barrier();
    // Every AIV must reach the final barrier, including on receive or metadata errors.
    if (CollectiveHealthy(args.completionAddr)) {
        RowReducer reducer;
        for (uint32_t local = 0; local < n; ++local) {
            if (!RestoreToken(args, begin + local, local, topks, maps, reducer))
                break;
        }
        reducer.drain();
        finishStores();
        if (CollectiveHealthy(args.completionAddr))
            DrainFinalSend(args.completionAddr, args.urmaWorkspace, args.config.rank);
    }
    barrier();
#else
    (void)args;
#endif
}
extern "C" void LaunchMoeEpCombineEpilogue(CombineKernelArgs args, void* stream)
{
    MoeEpCombineEpilogue<<<32, nullptr, stream>>>(args);
}
