/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_BACKEND_HPP
#define PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_BACKEND_HPP

#include "pto/comm/async/rdma/backends/in_die/in_die_types.hpp"
#include "pto/comm/async/rdma/rdma_device_common.hpp"

namespace pto::comm::rdma::in_die {

constexpr uint32_t kPending = kRdmaPending;
constexpr uint64_t kTimeoutCycles = 200000000ULL;

AICORE inline uint32_t Load(uint64_t addr) { return ld_dev(reinterpret_cast<__gm__ uint32_t*>(addr), 0); }

AICORE inline void CopyToGm(uint64_t dst, __ubuf__ uint8_t* src, uint32_t bytes, uint32_t sync)
{
    set_flag(PIPE_S, PIPE_MTE3, sync);
    wait_flag(PIPE_S, PIPE_MTE3, sync);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src), 0, 1, bytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, sync);
    wait_flag(PIPE_MTE3, PIPE_S, sync);
}

template <typename T>
AICORE inline void Store(uint64_t dst, T value, RdmaTmpBuffer tmp, uint32_t sync)
{
    *reinterpret_cast<__ubuf__ T*>(tmp.addr) = value;
    CopyToGm(dst, tmp.addr, sizeof(T), sync);
}

// Each level arbitrates between two subtrees. A core may enter the next level only
// while it owns its child gate, so at most one participant represents each side.
// Ordered MTE stores and bypass loads make flags visible across AIV data caches.
AICORE inline void Unlock(__gm__ Queue* queue, uint32_t leaf, int lastLevel, RdmaTmpBuffer tmp, uint32_t sync)
{
    for (int level = lastLevel; level >= 0; --level) {
        const uint32_t node = leaf >> level;
        Store(reinterpret_cast<uint64_t>(&queue->gates[(node >> 1) - 1].interested[node & 1U]), 0U, tmp, sync);
    }
}

AICORE inline bool Lock(
    __gm__ Queue* queue, uint32_t leaf, RdmaTmpBuffer tmp, uint32_t sync, bool blocking, uint64_t start)
{
    for (uint32_t level = 0; level < kCoreIdBits; ++level) {
        const uint32_t node = leaf >> level;
        const uint32_t side = node & 1U;
        auto& gate = queue->gates[(node >> 1) - 1];
        Store(reinterpret_cast<uint64_t>(&gate.interested[side]), 1U, tmp, sync);
        Store(reinterpret_cast<uint64_t>(&gate.victim), side, tmp, sync);
        while (Load(reinterpret_cast<uint64_t>(&gate.interested[1U - side])) &&
               Load(reinterpret_cast<uint64_t>(&gate.victim)) == side) {
            if (!blocking || ReadSystemCycle() - start >= kTimeoutCycles) {
                Unlock(queue, leaf, level, tmp, sync);
                return false;
            }
        }
    }
    return true;
}

AICORE inline uint32_t CoreLeaf() { return kCoreSlots + (static_cast<uint32_t>(get_coreid()) & (kCoreSlots - 1U)); }

AICORE inline bool InRange(__gm__ const RdmaMemInfo& mr, uint64_t addr, uint64_t bytes)
{
    return addr >= mr.addr && bytes <= mr.size && addr - mr.addr <= mr.size - bytes;
}

AICORE inline __gm__ Queue* GetQueue(__gm__ const RdmaInfo* info, uint32_t peer, uint32_t qp)
{
    return reinterpret_cast<__gm__ Queue*>(info->sqPtr) + uint64_t(peer) * info->qpNum + qp;
}

AICORE inline uint64_t PeerMrBaseAddr(__gm__ uint8_t* workspace, uint32_t peer)
{
    auto* info = reinterpret_cast<__gm__ RdmaInfo*>(workspace);
    return peer < info->rankCount ? reinterpret_cast<__gm__ RdmaMemInfo*>(info->memPtr)[peer].addr : 0;
}

AICORE inline bool BuildSession(
    __gm__ uint8_t* workspace, uint32_t myRank, const RdmaTmpBuffer& tmp, uint32_t sync, RdmaSession& session,
    uint32_t qp)
{
    auto* info = reinterpret_cast<__gm__ RdmaInfo*>(workspace);
    if (!IsWorkspaceHeaderValid(info) || info->backend != RdmaBackend::IN_DIE || myRank >= info->rankCount ||
        qp >= info->qpNum || !info->sqPtr || !info->memPtr || !tmp.addr || tmp.size < 64 || sync > 7) {
        return false;
    }
    session.execCtx = {workspace, RdmaBackend::IN_DIE, 0, qp, myRank, tmp, sync};
    session.eventCtx = {workspace, tmp, RdmaBackend::IN_DIE, sync};
    session.valid = 1;
    return true;
}

AICORE inline bool BuildSession(
    __gm__ uint8_t* workspace, uint32_t peer, uint32_t myRank, const RdmaTmpBuffer& tmp, uint32_t sync,
    RdmaSession& session, uint32_t qp)
{
    if (!BuildSession(workspace, myRank, tmp, sync, session, qp) ||
        peer >= reinterpret_cast<__gm__ RdmaInfo*>(workspace)->rankCount || peer == myRank) {
        session = {};
        return false;
    }
    session.execCtx.destRankId = peer;
    return true;
}

// Retire a bounded prefix while holding the queue lock. Each posted WQE requests one CQE.
AICORE inline uint32_t Progress(__gm__ Queue* queue, uint32_t target, RdmaTmpBuffer tmp, uint32_t sync)
{
    uint32_t status = Load(reinterpret_cast<uint64_t>(&queue->error));
    if (status != 0) {
        return status;
    }
    uint32_t tail = Load(queue->cq.tail);
    const uint32_t begin = tail;
    while (tail < target && tail - begin < kPollBatch) {
        const uint64_t entry = queue->cq.buffer + uint64_t(tail & (queue->cq.depth - 1)) * queue->cq.stride;
        const uint32_t word = Load(entry);
        if (!CqeReady(word, tail, queue->cq.depth)) {
            break;
        }
        status = CqeStatus(word);
        if (status != 0) {
            Store(reinterpret_cast<uint64_t>(&queue->error), status, tmp, sync);
            break;
        }
        ++tail;
    }
    if (tail != begin) {
        Store(queue->cq.doorbell, CqDoorbell(queue->cq.number, tail), tmp, sync);
        Store(queue->cq.tail, tail, tmp, sync);
        Store(queue->sq.tail, tail, tmp, sync);
    }
    return status != 0 ? status : (tail >= target ? 0U : kPending);
}

constexpr uint32_t kWrite = 3;
constexpr uint32_t kRead = 5;
constexpr uint32_t kReduceWrite = 0x14;
constexpr uint32_t kFence = 1U << 9;
constexpr uint32_t kInt32Sum = (2U << 24) | (2U << 28);

struct Transfer {
    uint64_t local;
    uint64_t remote;
    uint64_t bytes;
    uint32_t opcode;
};

AICORE inline void StageWqe(
    const RdmaExecContext& ctx, __gm__ Queue* queue, uint32_t head, const Transfer& transfer, uint32_t lkey,
    uint32_t rkey)
{
    auto* words = reinterpret_cast<__ubuf__ uint32_t*>(ctx.tmpBuf.addr);
    for (uint32_t i = 0; i < 16; ++i) {
        words[i] = 0;
    }
    words[0] = transfer.opcode | (1U << 8) | ((head & queue->sq.depth) == 0 ? (1U << 7) : 0U);
    words[1] = static_cast<uint32_t>(transfer.bytes);
    words[3] = 1U << 24; // one data SGE
    words[4] = (transfer.opcode & 0x1fU) == kReduceWrite ? kInt32Sum : 0U;
    words[5] = rkey;
    reinterpret_cast<__ubuf__ uint64_t*>(words)[3] = transfer.remote;
    words[8] = static_cast<uint32_t>(transfer.bytes);
    words[9] = lkey;
    reinterpret_cast<__ubuf__ uint64_t*>(words)[5] = transfer.local;
    CopyToGm(
        queue->sq.buffer + uint64_t(head & (queue->sq.depth - 1)) * queue->sq.stride, ctx.tmpBuf.addr, 64, ctx.syncId);
}

AICORE inline uint64_t ProgressAddress(__gm__ const RdmaInfo* info, uint32_t peer, uint32_t qp)
{
    const auto& pages = reinterpret_cast<__gm__ const RdmaMemInfo*>(info->memPtr)[info->rankCount];
    return ExternalProgressAddress(pages.addr, pages.size, peer * info->qpNum + qp);
}

AICORE inline uint64_t LoadProgress(uint64_t addr)
{
    const uint64_t snapshot = ld_dev(reinterpret_cast<__gm__ uint64_t*>(addr), 0);
    dsb(DSB_DDR);
    return snapshot;
}

// Neither tail alone grants credit. The external poller publishes after both tails and the CQ doorbell.
AICORE inline uint32_t ReserveExternal(
    const RdmaExecContext& ctx, __gm__ Queue* queue, uint64_t progress, uint32_t capacity, uint32_t& head)
{
    if (!progress) {
        return kRdmaInvalidWorkspaceError;
    }
    if (!Lock(queue, CoreLeaf(), ctx.tmpBuf, ctx.syncId, false, 0)) {
        return kRdmaQueueBusy;
    }
    head = Load(queue->sq.head);
    const uint64_t snapshot = LoadProgress(progress);
    const uint32_t completed = static_cast<uint32_t>(snapshot);
    uint32_t status = static_cast<uint32_t>(snapshot >> 32);
    if (status == 0) {
        if (completed > head || head - completed > capacity) {
            status = kRdmaInvalidWorkspaceError;
        } else if (head == UINT32_MAX) {
            status = kIndexExhausted;
        } else if (head - completed < capacity) {
            return 0;
        } else {
            status = kRdmaQueueBusy;
        }
    }
    Unlock(queue, CoreLeaf(), kCoreIdBits - 1, ctx.tmpBuf, ctx.syncId);
    return status;
}

// Leave the queue locked on success so a payload and its signal occupy consecutive entries.
template <bool withNotify>
AICORE inline uint32_t Reserve(
    const RdmaExecContext& ctx, __gm__ const RdmaInfo* info, __gm__ Queue* queue, uint32_t& head)
{
    constexpr uint32_t entries = withNotify ? 2U : 1U;
    uint32_t capacity = (queue->sq.depth < queue->cq.depth ? queue->sq.depth : queue->cq.depth) - 1;
    // Each signal uses its SQ index modulo the operand ring size. Retire the previous
    // occupant's CQE before overwriting its source, even when the hardware rings are larger.
    if constexpr (withNotify) {
        capacity = capacity < kOperandSlots ? capacity : kOperandSlots;
    }
    if (queue->sq.depth < 2 || queue->cq.depth < 2 || capacity < entries) {
        return kRdmaInvalidWorkspaceError;
    }
    if (info->version == kInDieExternalWorkspaceVersion) {
        return ReserveExternal(ctx, queue, ProgressAddress(info, ctx.destRankId, ctx.qpIdx), capacity, head);
    }
    const uint64_t start = ReadSystemCycle();
    do {
        if (!Lock(queue, CoreLeaf(), ctx.tmpBuf, ctx.syncId, true, start)) {
            break;
        }
        head = Load(queue->sq.head);
        const uint32_t tail = Load(queue->cq.tail);
        uint32_t status = Load(reinterpret_cast<uint64_t>(&queue->error));
        if (status == 0 && head > UINT32_MAX - entries) {
            status = kIndexExhausted;
        }
        if (status == 0) {
            if (head - tail <= capacity - entries) {
                return 0;
            }
            status = Progress(queue, head + entries - capacity, ctx.tmpBuf, ctx.syncId);
        }
        Unlock(queue, CoreLeaf(), kCoreIdBits - 1, ctx.tmpBuf, ctx.syncId);
        if (status != kPending && status != 0) {
            return status;
        }
    } while (ReadSystemCycle() - start < kTimeoutCycles);
    return kTimeout;
}

AICORE inline bool DisjointSignal(uint64_t dst, uint64_t bytes, uint64_t signal)
{
    return signal >= dst ? signal - dst >= bytes : dst - signal >= sizeof(int32_t);
}

AICORE inline uint32_t ValidateNotify(
    __gm__ const RdmaInfo* info, __gm__ const RdmaMemInfo& remote, const Transfer& transfer, uint64_t signal,
    NotifyOp op)
{
    if (info->version == kInDieExternalWorkspaceVersion || !(info->reserved & kHasNotifyOperands) ||
        (op != NotifyOp::Set && op != NotifyOp::AtomicAdd)) {
        return kRdmaUnsupportedOperationError;
    }
    if (transfer.bytes == 0 || signal % sizeof(int32_t) || !InRange(remote, signal, sizeof(int32_t)) ||
        !DisjointSignal(transfer.remote, transfer.bytes, signal)) {
        return kRdmaInvalidWorkspaceError;
    }
    return 0;
}

template <bool withNotify = false>
AICORE inline uint64_t Post(
    const RdmaExecContext& ctx, const Transfer& transfer, uint64_t signal = 0, int32_t value = 0,
    NotifyOp op = NotifyOp::Set)
{
    auto* info = reinterpret_cast<__gm__ RdmaInfo*>(ctx.contextGm);
    if (!IsWorkspaceHeaderValid(info) || info->backend != RdmaBackend::IN_DIE || ctx.destRankId >= info->rankCount ||
        ctx.myPe >= info->rankCount || ctx.myPe == ctx.destRankId || ctx.qpIdx >= info->qpNum || !ctx.tmpBuf.addr ||
        ctx.tmpBuf.size < 64 || transfer.bytes > 0x7fffffffU) {
        return EncodeErrorHandle(kRdmaInvalidWorkspaceError);
    }
    auto* memory = reinterpret_cast<__gm__ RdmaMemInfo*>(info->memPtr);
    const auto& remote = memory[ctx.destRankId];
    if (!InRange(memory[ctx.myPe], transfer.local, transfer.bytes) ||
        !InRange(remote, transfer.remote, transfer.bytes)) {
        return EncodeErrorHandle(kRdmaInvalidWorkspaceError);
    }
    if constexpr (withNotify) {
        const uint32_t error = ValidateNotify(info, remote, transfer, signal, op);
        if (error != 0) {
            return EncodeErrorHandle(error);
        }
    }
    auto* queue = GetQueue(info, ctx.destRankId, ctx.qpIdx);
    uint32_t head = 0;
    const uint32_t status = Reserve<withNotify>(ctx, info, queue, head);
    if (status != 0) {
        return EncodeErrorHandle(status);
    }
    StageWqe(ctx, queue, head++, transfer, memory[ctx.myPe].lkey, remote.rkey);
    if constexpr (withNotify) {
        const auto& operands = memory[info->rankCount];
        const uint64_t index = uint64_t(ctx.destRankId) * info->qpNum + ctx.qpIdx;
        const uint64_t slot = operands.addr + index * kOperandPageBytes + (head % kOperandSlots) * sizeof(int32_t);
        Store(slot, value, ctx.tmpBuf, ctx.syncId);
        const Transfer update{slot, signal, sizeof(int32_t), kFence | (op == NotifyOp::Set ? kWrite : kReduceWrite)};
        StageWqe(ctx, queue, head++, update, operands.lkey, remote.rkey);
    }
    const uint64_t doorbell =
        queue->sq.number | (uint64_t(head & 0xffffU) << 32) | (uint64_t(queue->serviceLevel) << 48);
    Store(queue->sq.doorbell, doorbell, ctx.tmpBuf, ctx.syncId);
    Store(queue->sq.head, head, ctx.tmpBuf, ctx.syncId);
    Unlock(queue, CoreLeaf(), kCoreIdBits - 1, ctx.tmpBuf, ctx.syncId);
    return EncodeHandle(ctx, head);
}

AICORE inline uint64_t Write(const RdmaExecContext& ctx, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len)
{
    return Post(ctx, {reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), len, kWrite});
}

AICORE inline uint64_t Read(const RdmaExecContext& ctx, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len)
{
    return Post(ctx, {reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), len, kRead});
}

AICORE inline uint64_t WriteNotify(
    const RdmaExecContext& ctx, __gm__ uint8_t* dst, __gm__ uint8_t* src, uint64_t len, __gm__ int32_t* signal,
    int32_t value, NotifyOp op)
{
    return Post<true>(
        ctx, {reinterpret_cast<uint64_t>(src), reinterpret_cast<uint64_t>(dst), len, kWrite},
        reinterpret_cast<uint64_t>(signal), value, op);
}

AICORE inline uint32_t ObserveExternal(uint64_t progress, uint32_t target, bool blocking)
{
    if (!progress || !target) {
        return kRdmaInvalidWorkspaceError;
    }
    const uint64_t start = ReadSystemCycle();
    do {
        const uint64_t snapshot = LoadProgress(progress);
        if (static_cast<uint32_t>(snapshot) >= target) {
            return 0; // A later failure cannot invalidate a completed prefix.
        }
        const uint32_t error = static_cast<uint32_t>(snapshot >> 32);
        if (error || !blocking) {
            return error ? error : kPending;
        }
    } while (ReadSystemCycle() - start < kTimeoutCycles);
    return kTimeout;
}

AICORE inline uint32_t CheckEvent(uint64_t handle, const RdmaEventContext& ctx, bool blocking)
{
    auto* info = reinterpret_cast<__gm__ RdmaInfo*>(ctx.contextGm);
    uint32_t peer, qp, target;
    if (!DecodeHandle(handle, info, peer, qp, target) || info->backend != RdmaBackend::IN_DIE) {
        return kRdmaInvalidWorkspaceError;
    }
    auto* queue = GetQueue(info, peer, qp);
    if (!queue->cq.tail || !ctx.tmpBuf.addr || ctx.tmpBuf.size < 64) {
        return kRdmaInvalidWorkspaceError;
    }
    if (info->version == kInDieExternalWorkspaceVersion) {
        return ObserveExternal(ProgressAddress(info, peer, qp), target, blocking);
    }
    const uint64_t start = ReadSystemCycle();
    do {
        const uint32_t error = Load(reinterpret_cast<uint64_t>(&queue->error));
        if (error != 0 || Load(queue->cq.tail) >= target) {
            dsb(DSB_DDR);
            return error;
        }
        if (Lock(queue, CoreLeaf(), ctx.tmpBuf, ctx.syncId, blocking, start)) {
            const uint32_t result = Progress(queue, target, ctx.tmpBuf, ctx.syncId);
            Unlock(queue, CoreLeaf(), kCoreIdBits - 1, ctx.tmpBuf, ctx.syncId);
            if (result != kPending) {
                return result;
            }
        }
        if (!blocking) {
            return kPending;
        }
    } while (ReadSystemCycle() - start < kTimeoutCycles);
    return kTimeout;
}

AICORE inline uint32_t WaitEventStatus(uint64_t handle, const RdmaEventContext& ctx)
{
    return CheckEvent(handle, ctx, true);
}

AICORE inline bool TestEvent(uint64_t handle, const RdmaEventContext& ctx)
{
    return CheckEvent(handle, ctx, false) != kPending;
}

AICORE inline bool GetRdmaCompletionRecord(uint64_t handle, const RdmaEventContext& ctx, AsyncCompletionRecord& record)
{
    auto* info = reinterpret_cast<__gm__ RdmaInfo*>(ctx.contextGm);
    uint32_t peer, qp, target;
    if (!DecodeHandle(handle, info, peer, qp, target) || info->backend != RdmaBackend::IN_DIE || !target) {
        return false;
    }
    auto* queue = GetQueue(info, peer, qp);
    if (!queue->cq.buffer || !queue->cq.depth) {
        return false;
    }
    const uint32_t index = target - 1U;
    record.addr = reinterpret_cast<__gm__ uint8_t*>(
        queue->cq.buffer + uint64_t(index & (queue->cq.depth - 1)) * queue->cq.stride);
    record.expected = (index & queue->cq.depth) == 0 ? 1U : 0U;
    record.kind = CompletionKind::RDMA_IN_DIE_CQE;
    return true;
}

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_BACKEND_HPP
