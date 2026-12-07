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

extern "C" __global__ AICORE void tnotify_ccu(
    uint64_t state, uint64_t signalVA, uint64_t result, uint32_t peer, int32_t value)
{
    CcuExecContext ctx{state};
    Signal signal(reinterpret_cast<__gm__ int32_t*>(signalVA));
    TNOTIFY<CollEngine::CCU>(signal, value, NotifyOp::Set, ctx, peer);
    StoreResult(result, FinishCcu(ctx));
}

extern "C" __attribute__((visibility("default"))) void launch_tnotify_ccu(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, uint32_t peer, int32_t value)
{
    tnotify_ccu<<<1, nullptr, stream>>>(state, signal, result, peer, value);
}

extern "C" __global__ AICORE void tnotify_reuse_slot(uint64_t state, uint64_t signalVA, uint64_t result, uint32_t rank)
{
    CcuExecContext ctx{state};
    Signal signal(reinterpret_cast<__gm__ int32_t*>(signalVA));
    TNOTIFY<CollEngine::CCU>(signal, INT32_MIN, NotifyOp::Set, ctx, rank);
    const bool minWritten = ReadWord(signalVA) == static_cast<uint32_t>(INT32_MIN);
    TNOTIFY<CollEngine::CCU>(signal, INT32_MAX, NotifyOp::Set, ctx, rank);
    const bool maxWritten = ReadWord(signalVA) == INT32_MAX;
    TNOTIFY<CollEngine::CCU>(signal, 0, NotifyOp::Set, ctx, rank);
    const bool zeroWritten = ReadWord(signalVA) == 0;
    StoreResult(result, FinishCcu(ctx) && minWritten && maxWritten && zeroWritten);
}

extern "C" __attribute__((visibility("default"))) void launch_tnotify_reuse_slot(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, uint32_t rank)
{
    tnotify_reuse_slot<<<1, nullptr, stream>>>(state, signal, result, rank);
}
