/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_EXTERNAL_HPP
#define PTO_COMM_ASYNC_RDMA_EXTERNAL_HPP

#include "../../../../../pkg_inc/pto/comm/async/rdma/rdma_workspace_types.hpp"
#include "../../../../../pkg_inc/pto/comm/async/rdma/backends/in_die/in_die_types.hpp"

namespace pto::comm::rdma::in_die {

namespace detail {

inline bool IsValidExternalTarget(const RdmaInfo& info, uint32_t index, uint32_t target)
{
    const uint64_t count = uint64_t(info.rankCount) * info.qpNum;
    return info.magic == kRdmaWorkspaceMagic && info.version == kInDieExternalWorkspaceVersion &&
           info.backend == RdmaBackend::IN_DIE && !info.reserved && info.sqPtr && info.memPtr && count <= UINT32_MAX &&
           index < count && target != 0;
}

inline bool IsValidExternalQueue(const Queue& queue, uint64_t progress)
{
    constexpr uint32_t kCqeBytes = 32;
    constexpr uint32_t kMinRingDepth = 2;
    const auto& sq = queue.sq;
    const auto& cq = queue.cq;
    return progress && sq.head && sq.tail && cq.tail && cq.buffer && cq.doorbell && cq.stride == kCqeBytes &&
           sq.depth >= kMinRingDepth && cq.depth >= kMinRingDepth && !(sq.depth & (sq.depth - 1)) &&
           !(cq.depth & (cq.depth - 1));
}

} // namespace detail

// One consumer per CQ. Pass the posting workspace and a nonzero handle once the SQ head is visible.
// Before polling, ensure the workspace header, queue descriptors and MR table are mapped and visible to the AICPU.
// The high 32 bits select peer * qpNum + qp. The low 32 bits give the target SQ head.
// Poll again on kRdmaPending. Release dependencies only on success (0) after DMA data is visible.
// A CQ error affects its target and all later targets on this QP.
// Access provides fresh GM loads, an ordered 64-bit MMIO doorbell write and tail writebacks.
// Store64 publishes progress atomically with release ordering after the doorbell and both tails.
template <typename Access>
inline uint32_t PollExternalCompletion(const RdmaInfo& info, uint64_t handle, Access& io)
{
    const uint32_t index = static_cast<uint32_t>(handle >> 32);
    const uint32_t target = static_cast<uint32_t>(handle);
    if (!detail::IsValidExternalTarget(info, index, target)) {
        return kRdmaInvalidWorkspaceError;
    }
    const auto& queue = reinterpret_cast<const Queue*>(info.sqPtr)[index];
    const auto& pages = reinterpret_cast<const RdmaMemInfo*>(info.memPtr)[info.rankCount];
    const uint64_t progress = ExternalProgressAddress(pages.addr, pages.size, index);
    if (!detail::IsValidExternalQueue(queue, progress)) {
        return kRdmaInvalidWorkspaceError;
    }

    const auto& sq = queue.sq;
    const auto& cq = queue.cq;
    const uint64_t snapshot = io.Load64(progress);
    const uint32_t begin = static_cast<uint32_t>(snapshot);
    uint32_t status = static_cast<uint32_t>(snapshot >> 32);
    const uint32_t head = io.Load32(sq.head);
    if (target > head || begin > head || head - begin >= sq.depth || head - begin >= cq.depth) {
        return kRdmaInvalidWorkspaceError;
    }
    if (target <= begin || status) {
        return target <= begin ? 0U : status;
    }

    // A later slot with the expected owner cannot prove success of an earlier one.
    uint32_t tail = begin;
    while (tail < target && tail - begin < kPollBatch) {
        const uint32_t word = io.Load32(cq.buffer + uint64_t(tail & (cq.depth - 1)) * cq.stride);
        if (!CqeReady(word, tail, cq.depth)) {
            break;
        }
        status = CqeStatus(word);
        if (status) {
            break;
        }
        ++tail;
    }
    if (tail != begin) {
        io.RingCq(cq.doorbell, CqDoorbell(cq.number, tail));
        io.Store32(cq.tail, tail);
        io.Store32(sq.tail, tail);
    }
    if (tail != begin || status) {
        // On error the first failed target is tail + 1. Never recycle that slot.
        io.Store64(progress, (uint64_t(status) << 32) | tail);
    }
    return status ? status : (tail == target ? 0U : kRdmaPending);
}

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_EXTERNAL_HPP
