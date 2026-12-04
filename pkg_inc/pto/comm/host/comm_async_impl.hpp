/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_HOST_COMM_ASYNC_IMPL_HPP
#define PTO_COMM_HOST_COMM_ASYNC_IMPL_HPP

#include <type_traits>
#include "pto/comm/async_common/async_types.hpp"
#include "pto/comm/async/rdma/backends/in_die/in_die_host_submit.hpp"

namespace pto::comm {
namespace detail {
inline rdma::in_die::HostQueues* HostRdmaQueues(const AsyncSession& session)
{
    if (!session.valid || session.engine != DmaEngine::RDMA || session.contextGm != nullptr ||
        session.cfg.rdma.backend != RdmaBackend::IN_DIE) {
        return nullptr;
    }
    return static_cast<rdma::in_die::HostQueues*>(session.rt.rdmaHost);
}

template <typename View>
inline int64_t HostRdmaElements(View& view)
{
    const int64_t count = view.GetShape(GlobalTensorDim::DIM_4);
    if (!view.data() || count < 0 || view.GetStride(GlobalTensorDim::DIM_4) != 1) {
        return -1;
    }
    for (int dim = 0; dim < GlobalTensorDim::DIM_4; ++dim) {
        if (view.GetShape(dim) != 1 || view.GetStride(dim) != count) {
            return -1;
        }
    }
    return count;
}

template <bool Write, typename Dst, typename Src>
inline AsyncEvent HostRdmaTransfer(Dst& dst, Src& src, const AsyncSession& session, uint32_t peer)
{
    using Element = typename Src::RawDType;
    static_assert(
        std::is_same_v<Element, typename Dst::RawDType> && Src::layout == Dst::layout,
        "Host RDMA requires matching element types and layouts.");
    auto* queues = HostRdmaQueues(session);
    const int64_t count = HostRdmaElements(src);
    if (!queues || count < 0 || HostRdmaElements(dst) < count ||
        static_cast<uint64_t>(count) > UINT64_MAX / sizeof(Element)) {
        return AsyncEvent::Failed(DmaEngine::RDMA);
    }
    const uint64_t source = reinterpret_cast<uintptr_t>(src.data());
    const uint64_t target = reinterpret_cast<uintptr_t>(dst.data());
    uint64_t handle = 0;
    if (!queues->Post(
            peer, Write ? source : target, Write ? target : source, static_cast<uint64_t>(count) * sizeof(Element),
            Write, handle)) {
        return AsyncEvent::Failed(DmaEngine::RDMA);
    }
    return AsyncEvent(handle, DmaEngine::RDMA);
}
} // namespace detail

PTO_INTERNAL bool AsyncEvent::Wait(const AsyncSession& session) const
{
    auto* queues = detail::HostRdmaQueues(session);
    return queues && engine == DmaEngine::RDMA && !postFailed && (!handle || queues->Complete(handle, true));
}

PTO_INTERNAL bool AsyncEvent::Test(const AsyncSession& session) const
{
    auto* queues = detail::HostRdmaQueues(session);
    return queues && engine == DmaEngine::RDMA && !postFailed && (!handle || queues->Complete(handle, false));
}

// Wait and Test consume the Host CQ entries. There is no stable completion address to export.
PTO_INTERNAL uint32_t AsyncEvent::CompletionRecordCount(const AsyncSession&) const
{
    return handle == 0U ? 0U : kCompletionRecordCountError;
}

PTO_INTERNAL AsyncCompletionRecord AsyncEvent::CompletionRecordAt(const AsyncSession&, uint32_t) const { return {}; }

} // namespace pto::comm

#endif // PTO_COMM_HOST_COMM_ASYNC_IMPL_HPP
