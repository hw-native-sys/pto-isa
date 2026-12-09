/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef PTO_COMM_A5_TTEST_HPP
#define PTO_COMM_A5_TTEST_HPP

#include "pto/comm/a2a3/TTest.hpp"

#if defined(PTO_NPU_ARCH_A5) && defined(__CCE_AICORE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
#include "pto/comm/async/ccu/ccu_p2p_submit.hpp"

namespace pto::comm {

template <typename... Events>
PTO_INTERNAL bool TTEST_CCU_IMPL(Signal& signal, int32_t value, WaitCmp cmp, CcuExecContext& ctx, Events&... events)
{
    if (cmp != WaitCmp::EQ && cmp != WaitCmp::NE) {
        trap();
        return false;
    }
    const auto op = cmp == WaitCmp::EQ ? ccu::CcuP2pOp::WaitEq : ccu::CcuP2pOp::WaitNe;
    const auto event = ccu::SubmitCcuP2pSignal(signal, value, ctx, 0, op, true, events...);
    if (!event.Wait()) {
        trap();
        return false;
    }
    return detail::ReadCcuCompletion(event) == ccu::kP2pMatched;
}

} // namespace pto::comm
#endif

#endif // PTO_COMM_A5_TTEST_HPP
