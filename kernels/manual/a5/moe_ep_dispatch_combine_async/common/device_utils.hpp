/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_DEVICE_UTILS_H_
#define PTO_MOE_EP_DEVICE_UTILS_H_
#include <pto/pto-inst.hpp>
#include <pto/comm/async/urma/urma_async_intrin.hpp>

#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
template <typename T>
AICORE inline __gm__ T* gm(uint64_t p)
{
    return reinterpret_cast<__gm__ T*>(p);
}
template <typename T>
using Flat = pto::GlobalTensor<
    T, pto::Shape<1, 1, 1, 1, pto::DYNAMIC>, pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>,
    pto::Layout::ND>;
template <typename T>
AICORE inline Flat<T> flat(__gm__ T* p, uint64_t n)
{
    return Flat<T>(
        p, pto::Shape<1, 1, 1, 1, pto::DYNAMIC>(n),
        pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>(n, n, n, n));
}
AICORE inline uint32_t AivIndex()
{
    return static_cast<uint32_t>(get_block_idx()) +
           static_cast<uint32_t>(get_subblockid()) * static_cast<uint32_t>(get_block_num());
}
AICORE inline uint64_t systemCycles() { return pto::comm::urma::detail::UrmaReadSystemCycle(); }
AICORE inline void DcciBlock(__gm__ uint8_t* p, uint32_t bytes)
{
    for (uint32_t off = 0; off < bytes; off += 64U)
        dcci(reinterpret_cast<__gm__ void*>(p + off), cache_line_t::SINGLE_CACHE_LINE);
}
AICORE inline void finishStores()
{
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    dsb(DSB_DDR);
}
AICORE inline void barrier()
{
    finishStores();
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    dsb(DSB_DDR);
}
#endif

#endif // PTO_MOE_EP_DEVICE_UTILS_H_
