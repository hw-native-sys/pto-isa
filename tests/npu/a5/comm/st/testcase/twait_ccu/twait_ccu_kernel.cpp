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

extern "C" __global__ AICORE void twait_ccu(
    uint64_t state, uint64_t signalVA, uint64_t result, int32_t target, bool equal)
{
    CcuExecContext ctx{state};
    Signal signal(reinterpret_cast<__gm__ int32_t*>(signalVA));
    TWAIT<CollEngine::CCU>(signal, target, equal ? WaitCmp::EQ : WaitCmp::NE, ctx);
    StoreResult(result, FinishCcu(ctx));
}

extern "C" __attribute__((visibility("default"))) void launch_twait_ccu(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, int32_t target, bool equal)
{
    twait_ccu<<<1, nullptr, stream>>>(state, signal, result, target, equal);
}

extern "C" __global__ AICORE void p2p_delayed_wait(
    uint64_t waitState, uint64_t notifyState, uint64_t signalVA, uint64_t resultVA, uint32_t rank)
{
    Signal signal(reinterpret_cast<__gm__ int32_t*>(signalVA));
    if (get_block_idx() == 0) {
        CcuExecContext waiter{waitState};
        TWAIT<CollEngine::CCU>(signal, -7, WaitCmp::EQ, waiter);
        StoreResult(resultVA, 1);
        TWAIT<CollEngine::CCU>(signal, -7, WaitCmp::NE, waiter);
        StoreResult(resultVA, FinishCcu(waiter) ? 2 : 0);
        return;
    }

    CcuExecContext notifier{notifyState};
    const uint64_t stateVA = waitState & ~ccu::kCcuP2pContextTag;
    auto* state = reinterpret_cast<volatile __gm__ ccu::CcuP2pState*>(stateVA);
    auto* returned = reinterpret_cast<volatile __gm__ uint32_t*>(resultVA);
    uint32_t pending = 0;
    for (uint32_t round = 1; round <= 2; ++round) {
        constexpr uint32_t pollLimit = 2000000;
        bool issued = false;
        for (uint32_t i = 0; i < pollLimit; ++i) {
            dcci(reinterpret_cast<__gm__ void*>(stateVA), cache_line_t::SINGLE_CACHE_LINE);
            dsb(DSB_DDR);
            if (state->issued >= round) {
                issued = true;
                break;
            }
        }
        constexpr uint64_t delayTicks = 2000;
        const uint64_t start = get_sys_cnt();
        while (get_sys_cnt() - start < delayTicks) {
            asm volatile("");
        }
        dcci(reinterpret_cast<__gm__ void*>(resultVA), cache_line_t::SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
        if (issued && *returned < round) {
            pending |= 1u << (round - 1);
        }
        TNOTIFY<CollEngine::CCU>(signal, round == 1 ? -7 : -8, NotifyOp::Set, notifier, rank);
    }
    StoreResult(resultVA + 64, pending | (FinishCcu(notifier) ? 4u : 0u));
}

extern "C" __attribute__((visibility("default"))) void launch_p2p_delayed_wait(
    void* stream, uint64_t waitState, uint64_t notifyState, uint64_t signalVA, uint64_t resultVA, uint32_t rank)
{
    p2p_delayed_wait<<<2, nullptr, stream>>>(waitState, notifyState, signalVA, resultVA, rank);
}
