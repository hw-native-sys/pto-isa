/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_EVENT_HPP
#define PTO_COMM_ASYNC_CCU_CCU_EVENT_HPP

#if defined(PTO_NPU_ARCH_A5)
#include "pto/comm/a2a3/TWait.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"
#include "pto/comm/async/ccu/ccu_types.hpp"

namespace pto::comm {

namespace detail {

PTO_INTERNAL uint64_t ReadCcuCompletion(const CcuEvent& event)
{
    if (!event.valid()) {
        return 0;
    }
    auto* word = reinterpret_cast<volatile __gm__ uint64_t*>(event.recordVA);
    dcci(reinterpret_cast<__gm__ void*>(event.recordVA), cache_line_t::SINGLE_CACHE_LINE);
    return *word;
}

} // namespace detail

PTO_INTERNAL bool CcuEvent::Wait() const
{
    if (!valid()) {
        return false;
    }
    const bool perRequest = (seq & ccu::kCcuP2pSequenceTag) != 0;
    constexpr uint32_t maxSpins = 100000000;
    uint32_t spin = 0;
    while (!perRequest || spin < maxSpins) {
        const uint64_t word = detail::ReadCcuCompletion(*this);
        if (perRequest ? word != 0 : word >= seq) {
            pipe_barrier(PIPE_ALL);
            return !perRequest || word == ccu::kP2pSuccess || word == ccu::kP2pMatched;
        }
        detail::HandleWaitRetry(spin);
    }
    // Trapping leaves the request in flight.
    trap();
    return false;
}

} // namespace pto::comm
#endif

#endif // PTO_COMM_ASYNC_CCU_CCU_EVENT_HPP
