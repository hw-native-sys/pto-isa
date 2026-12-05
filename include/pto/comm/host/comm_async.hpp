/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_HOST_COMM_ASYNC_HPP
#define PTO_COMM_HOST_COMM_ASYNC_HPP

#ifdef PTO_RDMA_BACKEND_IN_DIE_SUPPORTED
#include "pto/common/type.hpp"
#endif

#ifdef PTO_RDMA_NATIVE_HOST
#include "pto/comm/host/comm_async_impl.hpp"

namespace pto::comm {

template <DmaEngine engine, typename Dst, typename Src, std::enable_if_t<engine == DmaEngine::RDMA, int> = 0>
inline AsyncEvent HPUT_ASYNC(Dst& dst, Src& src, const AsyncSession& session, uint32_t peer)
{
    return detail::HostRdmaTransfer<true>(dst, src, session, peer);
}

template <DmaEngine engine, typename Dst, typename Src, std::enable_if_t<engine == DmaEngine::RDMA, int> = 0>
inline AsyncEvent HGET_ASYNC(Dst& dst, Src& src, const AsyncSession& session, uint32_t peer)
{
    return detail::HostRdmaTransfer<false>(dst, src, session, peer);
}

} // namespace pto::comm
#endif // PTO_RDMA_NATIVE_HOST

#endif // PTO_COMM_HOST_COMM_ASYNC_HPP
