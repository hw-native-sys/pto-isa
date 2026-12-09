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
__global__ AICORE void tput_ccu(
    uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t words, uint32_t peer)
{
    CcuExecContext ctx{state};
    const uint32_t elements = words * sizeof(uint64_t) / sizeof(T);
    auto destination = MakePayload<T>(dst, elements);
    auto sourceView = MakePayload<T>(src, elements);
    TPUT<CollEngine::CCU>(destination, sourceView, ctx, peer);
    auto* source = reinterpret_cast<volatile __gm__ uint64_t*>(src);
    for (uint32_t i = 0; i < words; ++i) {
        source[i] = 0;
    }
    for (uint32_t offset = 0; offset < words * sizeof(uint64_t); offset += 64) {
        dcci(reinterpret_cast<__gm__ void*>(src + offset), cache_line_t::SINGLE_CACHE_LINE);
    }
    dcci(reinterpret_cast<__gm__ void*>(src + (words - 1) * sizeof(uint64_t)), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    StoreResult(result, FinishCcu(ctx));
}

extern "C" __attribute__((visibility("default"))) void launch_tput_ccu(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t words, uint32_t peer,
    uint32_t elementBytes)
{
    if (elementBytes == sizeof(uint16_t)) {
        tput_ccu<uint16_t><<<1, nullptr, stream>>>(state, dst, src, result, words, peer);
    } else if (elementBytes == sizeof(int32_t)) {
        tput_ccu<int32_t><<<1, nullptr, stream>>>(state, dst, src, result, words, peer);
    } else {
        tput_ccu<uint64_t><<<1, nullptr, stream>>>(state, dst, src, result, words, peer);
    }
}
