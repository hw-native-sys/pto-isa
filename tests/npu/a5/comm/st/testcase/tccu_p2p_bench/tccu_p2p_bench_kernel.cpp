/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "pto/pto-inst.hpp"

#include "../common.hpp"

using namespace pto;
using namespace pto::comm;
using namespace pto::comm::st;

extern "C" __global__ AICORE void p2p_payload_bench(
    uint64_t gateVA, uint64_t doneVA, uint64_t samplesVA, uint32_t warmup, uint32_t rounds)
{
    auto* samples = reinterpret_cast<volatile __gm__ uint64_t*>(samplesVA);
    Signal done(reinterpret_cast<__gm__ int32_t*>(doneVA));
    for (uint32_t i = 0; i < warmup + rounds; ++i) {
        const uint64_t start = get_sys_cnt();
        CkeTrigger(gateVA, ccu::CCU_GATE_MASK, nullptr);
        constexpr uint32_t pollLimit = 4000000;
        uint32_t poll = 0;
        while (!TTEST(done, static_cast<int32_t>(i + 1), WaitCmp::GE) && ++poll < pollLimit) {
        }
        if (poll == pollLimit) {
            samples[0] = 0;
            dcci(reinterpret_cast<__gm__ void*>(samplesVA), cache_line_t::SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
            return;
        }
        const uint64_t elapsed = get_sys_cnt() - start;
        if (i >= warmup) {
            samples[i - warmup] = elapsed;
            dcci(
                reinterpret_cast<__gm__ void*>(samplesVA + (i - warmup) * sizeof(uint64_t)),
                cache_line_t::SINGLE_CACHE_LINE);
        }
    }
    dsb(DSB_DDR);
}

extern "C" __attribute__((visibility("default"))) void launch_p2p_payload_bench(
    void* stream, uint64_t gateVA, uint64_t doneVA, uint64_t samplesVA, uint32_t warmup, uint32_t rounds)
{
    p2p_payload_bench<<<1, nullptr, stream>>>(gateVA, doneVA, samplesVA, warmup, rounds);
}

extern "C" __global__ AICORE void p2p_queue_bench(
    uint64_t stateVA, uint64_t dstVA, uint64_t srcVA, uint64_t resultVA, uint32_t words, uint32_t requests,
    uint32_t depth, bool put)
{
    CcuExecContext ctx{stateVA};
    constexpr uint32_t maxDepth = 16;
    CcuEvent pending[maxDepth];
    uint32_t submitted = 0;
    bool ok = depth != 0 && depth <= maxDepth;
    const uint64_t start = get_sys_cnt();
    for (; ok && submitted < requests; ++submitted) {
        const uint32_t slot = submitted % depth;
        if (submitted >= depth && !pending[slot].Wait()) {
            ok = false;
            break;
        }
        const uint64_t offset = uint64_t{submitted} * words * sizeof(uint64_t);
        auto dst = MakePayload(dstVA + offset, words);
        auto src = MakePayload(srcVA + offset, words);
        pending[slot] =
            put ? TPUT_ASYNC<CollEngine::CCU>(dst, src, ctx, 1) : TGET_ASYNC<CollEngine::CCU>(dst, src, ctx, 1);
        if (!pending[slot].valid()) {
            ok = false;
            break;
        }
    }
    if (ok) {
        for (uint32_t i = requests > depth ? requests - depth : 0; i < requests; ++i) {
            ok = pending[i % depth].Wait() && ok;
        }
    }
    const uint64_t elapsed = get_sys_cnt() - start;
    const bool stopped = FinishCcu(ctx);
    auto* result = reinterpret_cast<volatile __gm__ uint64_t*>(resultVA);
    result[0] = ok && stopped ? elapsed : 0;
    result[1] = submitted;
    dcci(reinterpret_cast<__gm__ void*>(resultVA), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

extern "C" __attribute__((visibility("default"))) void launch_p2p_queue_bench(
    void* stream, uint64_t stateVA, uint64_t dstVA, uint64_t srcVA, uint64_t resultVA, uint32_t words,
    uint32_t requests, uint32_t depth, bool put)
{
    p2p_queue_bench<<<1, nullptr, stream>>>(stateVA, dstVA, srcVA, resultVA, words, requests, depth, put);
}
