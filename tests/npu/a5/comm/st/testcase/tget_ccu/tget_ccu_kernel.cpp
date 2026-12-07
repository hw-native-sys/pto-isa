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

template <typename T>
__global__ AICORE void tget_ccu(
    uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t words, uint32_t peer, uint64_t first,
    uint64_t last)
{
    CcuExecContext ctx{state};
    const uint32_t elements = words * sizeof(uint64_t) / sizeof(T);
    auto destination = MakePayload<T>(dst, elements);
    auto sourceView = MakePayload<T>(src, elements);
    TGET<CollEngine::CCU>(destination, sourceView, ctx, peer);
    const bool observed = ReadWord(dst) == first && ReadWord(dst + (words - 1) * sizeof(uint64_t)) == last;
    StoreResult(result, FinishCcu(ctx) && observed);
}

extern "C" __attribute__((visibility("default"))) void launch_tget_ccu(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t words, uint32_t peer,
    uint32_t elementBytes, uint64_t first, uint64_t last)
{
    if (elementBytes == sizeof(uint16_t)) {
        tget_ccu<uint16_t><<<1, nullptr, stream>>>(state, dst, src, result, words, peer, first, last);
    } else if (elementBytes == sizeof(int32_t)) {
        tget_ccu<int32_t><<<1, nullptr, stream>>>(state, dst, src, result, words, peer, first, last);
    } else {
        tget_ccu<uint64_t><<<1, nullptr, stream>>>(state, dst, src, result, words, peer, first, last);
    }
}
