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

extern "C" __global__ AICORE void tput_async_notify_ccu(
    uint64_t state, uint64_t local, uint64_t remote, uint64_t signalVA, uint64_t result, uint32_t rank)
{
    CcuExecContext ctx{state};
    Signal signal(reinterpret_cast<__gm__ int32_t*>(signalVA));
    bool ok = true;
    if (rank == 0) {
        auto source = MakePayload(local, 8);
        auto destination = MakePayload(remote + 64, 8);
        const auto put = TPUT_ASYNC_NOTIFY<CollEngine::CCU>(destination, source, signal, 17, NotifyOp::Set, ctx, 1);
        auto getDestination = MakePayload(local + 64, 8);
        auto getSource = MakePayload(remote + 128, 8);
        const auto get = TGET_ASYNC<CollEngine::CCU>(getDestination, getSource, ctx, 1, put);
        ok = get.Wait();
    } else {
        TWAIT(signal, 17, WaitCmp::EQ);
        const auto* payload = reinterpret_cast<volatile __gm__ uint64_t*>(local + 64);
        dcci(reinterpret_cast<__gm__ void*>(local + 64), cache_line_t::SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
        for (uint32_t i = 0; i < 8; ++i) {
            ok = payload[i] == i + 1 && ok;
        }
    }
    StoreResult(result, FinishCcu(ctx) && ok);
}

extern "C" __attribute__((visibility("default"))) void launch_tput_async_notify_ccu(
    void* stream, uint64_t state, uint64_t local, uint64_t remote, uint64_t signal, uint64_t result, uint32_t rank)
{
    tput_async_notify_ccu<<<1, nullptr, stream>>>(state, local, remote, signal, result, rank);
}

extern "C" __global__ AICORE void p2p_rejected_put_notify(
    uint64_t putState, uint64_t waitState, uint64_t srcVA, uint64_t dstVA, uint64_t badDstVA, uint64_t remoteSignalVA,
    uint64_t localSignalVA, uint64_t resultVA, uint32_t peer)
{
    CcuExecContext put{putState};
    CcuExecContext waiter{waitState};
    Signal remoteSignal(reinterpret_cast<__gm__ int32_t*>(remoteSignalVA));
    Signal localSignal(reinterpret_cast<__gm__ int32_t*>(localSignalVA));
    auto src = MakePayload(srcVA, 8);
    auto dst = MakePayload(dstVA, 8);
    auto badDst = MakePayload(badDstVA, 8);
    const auto outOfRange = TPUT_ASYNC_NOTIFY<CollEngine::CCU>(badDst, src, remoteSignal, 42, NotifyOp::Set, put, peer);
    const auto unsupported =
        TPUT_ASYNC_NOTIFY<CollEngine::CCU>(dst, src, remoteSignal, 42, NotifyOp::AtomicAdd, put, peer);

    const auto dependency = ccu::SubmitCcuP2pSignal(localSignal, -1, waiter, 0, ccu::CcuP2pOp::WaitEq, false);
    const bool failedDependency = dependency.valid() && !dependency.Wait();
    const auto failed =
        TPUT_ASYNC_NOTIFY<CollEngine::CCU>(dst, src, remoteSignal, 42, NotifyOp::Set, put, peer, dependency);
    const bool putStopped = FinishCcu(put);
    const bool waiterStopped = FinishCcu(waiter);
    const bool passed = !outOfRange.valid() && !unsupported.valid() && failedDependency && !failed.valid() &&
                        putStopped && waiterStopped;
    StoreResult(resultVA, passed ? 1 : 0);
}

extern "C" __attribute__((visibility("default"))) void launch_p2p_rejected_put_notify(
    void* stream, uint64_t putState, uint64_t waitState, uint64_t srcVA, uint64_t dstVA, uint64_t badDstVA,
    uint64_t remoteSignalVA, uint64_t localSignalVA, uint64_t resultVA, uint32_t peer)
{
    p2p_rejected_put_notify<<<1, nullptr, stream>>>(
        putState, waitState, srcVA, dstVA, badDstVA, remoteSignalVA, localSignalVA, resultVA, peer);
}

extern "C" __global__ AICORE void p2p_stop(uint64_t stateVA)
{
    CcuExecContext ctx{stateVA};
    if (!FinishCcu(ctx)) {
        trap();
    }
}

extern "C" __attribute__((visibility("default"))) void launch_p2p_stop(void* stream, uint64_t stateVA)
{
    p2p_stop<<<1, nullptr, stream>>>(stateVA);
}

extern "C" __global__ AICORE void tput_async_notify_reuse(
    uint64_t state, uint64_t local, uint64_t remote, uint64_t localSignalVA, uint64_t remoteSignalVA, uint64_t result,
    uint32_t rank)
{
    CcuExecContext ctx{state};
    Signal localSignal(reinterpret_cast<__gm__ int32_t*>(localSignalVA));
    Signal remoteSignal(reinterpret_cast<__gm__ int32_t*>(remoteSignalVA));
    bool ok = true;
    for (uint32_t round = 0; round < 2; ++round) {
        const uint32_t srcWord = round * 8;
        const uint32_t words = round == 0 ? 1 : 9;
        const int32_t value = round == 0 ? 5 : -7;
        const int32_t ack = static_cast<int32_t>(round) + 1;
        if (rank == 0) {
            auto source = MakePayload(local + srcWord * sizeof(uint64_t), words);
            auto destination = MakePayload(remote + 64, words);
            const auto event =
                TPUT_ASYNC_NOTIFY<CollEngine::CCU>(destination, source, remoteSignal, value, NotifyOp::Set, ctx, 1);
            if (!event.Wait()) {
                ok = false;
                break;
            }
            TWAIT(localSignal, ack, WaitCmp::EQ);
        } else {
            TWAIT(localSignal, value, WaitCmp::EQ);
            for (uint32_t i = 0; i < words; ++i) {
                ok = ReadWord(local + 64 + i * sizeof(uint64_t)) == srcWord + i + 1 && ok;
            }
            TNOTIFY<CollEngine::CCU>(remoteSignal, ack, NotifyOp::Set, ctx, 0);
        }
    }
    StoreResult(result, FinishCcu(ctx) && ok);
}

extern "C" __attribute__((visibility("default"))) void launch_tput_async_notify_reuse(
    void* stream, uint64_t state, uint64_t local, uint64_t remote, uint64_t localSignal, uint64_t remoteSignal,
    uint64_t result, uint32_t rank)
{
    tput_async_notify_reuse<<<1, nullptr, stream>>>(state, local, remote, localSignal, remoteSignal, result, rank);
}
