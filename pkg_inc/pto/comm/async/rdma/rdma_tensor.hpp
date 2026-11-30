/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_TENSOR_HPP
#define PTO_COMM_ASYNC_RDMA_TENSOR_HPP

#if defined(PTO_RDMA_SUPPORTED) && !defined(__CPU_SIM)
#include "pto/comm/async_common/TPutAsyncCommonDetail.hpp"
#include "pto/comm/async_common/TGetAsyncCommonDetail.hpp"
#include "pto/comm/async/rdma/rdma_async_intrin.hpp"

namespace pto::comm::detail {

// RDMA PUT: async remote write. dst is remote, src is local.
template <typename GlobalDstData, typename GlobalSrcData>
PTO_INTERNAL AsyncEvent TPUT_ASYNC_RDMA_IMPL(
    GlobalDstData& dstGlobalData, GlobalSrcData& srcGlobalData, const AsyncSession& session, uint32_t peer)
{
    const uint64_t transferSize = TPutAsyncValidatePayload(dstGlobalData, srcGlobalData);
    if (transferSize == 0) {
        return AsyncEvent(0, DmaEngine::RDMA);
    }

    const uint64_t eventHandle = rdma::Write(
        session, reinterpret_cast<__gm__ uint8_t*>(dstGlobalData.data()),
        reinterpret_cast<__gm__ uint8_t*>(srcGlobalData.data()), transferSize, peer);
    return AsyncEvent(eventHandle, DmaEngine::RDMA);
}

template <typename GlobalDstData, typename GlobalSrcData>
PTO_INTERNAL AsyncEvent
TPUT_ASYNC_RDMA_IMPL(GlobalDstData& dstGlobalData, GlobalSrcData& srcGlobalData, const AsyncSession& session)
{
    return TPUT_ASYNC_RDMA_IMPL(dstGlobalData, srcGlobalData, session, session.destRankId);
}
template <typename GlobalDstData, typename GlobalSrcData, typename GlobalSignalData>
PTO_INTERNAL AsyncEvent TPUT_ASYNC_NOTIFY_RDMA(
    GlobalDstData& dstGlobalData, GlobalSrcData& srcGlobalData, GlobalSignalData& dstSignalData, int32_t signalValue,
    NotifyOp notifyOp, const AsyncSession& session, uint32_t peer)
{
    PTO_ASSERT(
        session.valid && session.engine == DmaEngine::RDMA, "TPUT_ASYNC_NOTIFY: RDMA requires a valid RDMA session.");
    const uint64_t transferSize = TPutAsyncValidatePayload(dstGlobalData, srcGlobalData);
    TPutAsyncValidateNotifySignal(dstSignalData, notifyOp);
    if (notifyOp != NotifyOp::Set && notifyOp != NotifyOp::AtomicAdd) {
        PTO_ASSERT(false, "TPUT_ASYNC_NOTIFY: notifyOp must be Set or AtomicAdd.");
        return AsyncEvent(rdma::EncodeErrorHandle(rdma::kRdmaUnsupportedOperationError), DmaEngine::RDMA);
    }
    PTO_ASSERT(transferSize <= 0x7fffffffULL, "TPUT_ASYNC_NOTIFY: RDMA payload must not exceed 0x7fffffff bytes.");

    const uint64_t eventHandle = rdma::WriteNotify(
        session, reinterpret_cast<__gm__ uint8_t*>(dstGlobalData.data()),
        reinterpret_cast<__gm__ uint8_t*>(srcGlobalData.data()), transferSize,
        reinterpret_cast<__gm__ int32_t*>(dstSignalData.data()), signalValue, peer, notifyOp);
    return AsyncEvent(eventHandle, DmaEngine::RDMA);
}

// RDMA GET: async remote read. dst is local, src is remote.
template <typename GlobalDstData, typename GlobalSrcData>
PTO_INTERNAL AsyncEvent TGET_ASYNC_RDMA_IMPL(
    GlobalDstData& dstGlobalData, GlobalSrcData& srcGlobalData, const AsyncSession& session, uint32_t peer)
{
    (void)TGetAsyncCheckTensorCompatibility<GlobalDstData, GlobalSrcData>();

    PTO_ASSERT(
        TGetAsyncIsFlatContiguous1D(srcGlobalData),
        "TGET_ASYNC RDMA: src tensor must be flat contiguous 1D (packed layout, single logical line).");
    PTO_ASSERT(
        TGetAsyncIsFlatContiguous1D(dstGlobalData),
        "TGET_ASYNC RDMA: dst tensor must be flat contiguous 1D (packed layout, single logical line).");

    const uint32_t srcElems = TGetAsyncGetTotalElemCount(srcGlobalData);
    const uint32_t dstElems = TGetAsyncGetTotalElemCount(dstGlobalData);
    PTO_ASSERT(dstElems >= srcElems, "TGET_ASYNC RDMA: dst buffer too small for src data");

    using T = typename GlobalSrcData::RawDType;
    const uint64_t transferSize = static_cast<uint64_t>(srcElems) * sizeof(T);
    if (transferSize == 0) {
        return AsyncEvent(0, DmaEngine::RDMA);
    }

    const uint64_t eventHandle = rdma::Read(
        session, reinterpret_cast<__gm__ uint8_t*>(dstGlobalData.data()),
        reinterpret_cast<__gm__ uint8_t*>(srcGlobalData.data()), transferSize, peer);
    return AsyncEvent(eventHandle, DmaEngine::RDMA);
}

template <typename GlobalDstData, typename GlobalSrcData>
PTO_INTERNAL AsyncEvent
TGET_ASYNC_RDMA_IMPL(GlobalDstData& dstGlobalData, GlobalSrcData& srcGlobalData, const AsyncSession& session)
{
    return TGET_ASYNC_RDMA_IMPL(dstGlobalData, srcGlobalData, session, session.destRankId);
}

} // namespace pto::comm::detail

#endif // PTO_RDMA_SUPPORTED && !__CPU_SIM

#endif // PTO_COMM_ASYNC_RDMA_TENSOR_HPP
