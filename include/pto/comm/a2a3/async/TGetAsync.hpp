/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_TGET_ASYNC_HPP
#define PTO_COMM_TGET_ASYNC_HPP

#include "pto/comm/async_common/TGetAsyncCommonDetail.hpp"
#if defined(PTO_RDMA_SUPPORTED) && defined(PTO_RDMA_BACKEND_IN_DIE_SUPPORTED) && !defined(__CPU_SIM)
#include "pto/comm/async/rdma/rdma_tensor.hpp"
#endif

namespace pto {
namespace comm {

// ============================================================================
// Main TGET_ASYNC_IMPL with DmaEngine template parameter
// A2/A3: SDMA; RDMA is available when the in-die backend is enabled.
// ============================================================================

template <DmaEngine engine = DmaEngine::SDMA, typename GlobalDstData, typename GlobalSrcData>
PTO_INTERNAL AsyncEvent
TGET_ASYNC_IMPL(GlobalDstData& dstGlobalData, GlobalSrcData& srcGlobalData, const AsyncSession& session)
{
    if constexpr (engine == DmaEngine::SDMA) {
        return detail::TGET_ASYNC_SDMA_IMPL(dstGlobalData, srcGlobalData, session);
#if defined(PTO_RDMA_SUPPORTED) && defined(PTO_RDMA_BACKEND_IN_DIE_SUPPORTED) && !defined(__CPU_SIM)
    } else if constexpr (engine == DmaEngine::RDMA) {
        return detail::TGET_ASYNC_RDMA_IMPL(dstGlobalData, srcGlobalData, session);
#endif
    } else {
        static_assert(engine == DmaEngine::SDMA, "TGET_ASYNC: engine unavailable for this build");
        return AsyncEvent(0, engine);
    }
}

} // namespace comm
} // namespace pto

#endif // PTO_COMM_TGET_ASYNC_HPP
