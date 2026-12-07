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

extern "C" __global__ AICORE void ttest_ccu(
    uint64_t state, uint64_t signalVA, uint64_t result, int32_t value, int32_t other, bool equal)
{
    CcuExecContext ctx{state};
    Signal signal(reinterpret_cast<__gm__ int32_t*>(signalVA));
    const auto cmp = equal ? WaitCmp::EQ : WaitCmp::NE;
    const bool sameValue = TTEST<CollEngine::CCU>(signal, value, cmp, ctx);
    const bool otherValue = TTEST<CollEngine::CCU>(signal, other, cmp, ctx);
    const uint32_t matches = sameValue | (otherValue << 1);
    StoreResult(result, FinishCcu(ctx) ? matches : 0);
}

extern "C" __attribute__((visibility("default"))) void launch_ttest_ccu(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, int32_t value, int32_t other, bool equal)
{
    ttest_ccu<<<1, nullptr, stream>>>(state, signal, result, value, other, equal);
}

extern "C" __global__ AICORE void ttest_pending(
    uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer)
{
    CcuExecContext ctx{state};
    auto destination = MakePayload(dst, 8);
    auto source = MakePayload(src, 8);
    const auto event = TGET_ASYNC<CollEngine::CCU>(destination, source, ctx, peer);
    auto* saved = reinterpret_cast<volatile __gm__ uint64_t*>(result + 64);
    saved[0] = event.recordVA;
    dcci(reinterpret_cast<__gm__ void*>(result + 64), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    Signal done(reinterpret_cast<__gm__ int32_t*>(event.recordVA));
    StoreResult(result, event.valid() && !TTEST(done, 0, WaitCmp::NE));
}

extern "C" __global__ AICORE void ttest_completed(uint64_t result)
{
    Signal done(reinterpret_cast<__gm__ int32_t*>(ReadWord(result + 64)));
    StoreResult(result, TTEST(done, 0, WaitCmp::NE));
}

extern "C" __global__ AICORE void stop_ttest_ccu(uint64_t state)
{
    CcuExecContext ctx{state};
    if (!FinishCcu(ctx)) {
        trap();
    }
}

extern "C" __attribute__((visibility("default"))) void launch_ttest_pending(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer)
{
    ttest_pending<<<1, nullptr, stream>>>(state, dst, src, result, peer);
}

extern "C" __attribute__((visibility("default"))) void launch_ttest_completed(void* stream, uint64_t result)
{
    ttest_completed<<<1, nullptr, stream>>>(result);
}

extern "C" __attribute__((visibility("default"))) void launch_stop_ttest_ccu(void* stream, uint64_t state)
{
    stop_ttest_ccu<<<1, nullptr, stream>>>(state);
}
