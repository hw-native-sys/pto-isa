/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>
#include <pto/pto-inst.hpp>

#include "../common.hpp"
#include "pto/common/pto_tile.hpp"
#include "tget_async_urma_kernel.h"
#ifdef PTO_URMA_SUPPORTED
#include "pto/comm/async/urma/urma_async_intrin.hpp"
#endif

#ifdef PTO_COMM_MIX_TEST

namespace {
constexpr uint32_t kMixBlocks = 2U, kMixAivs = 4U;
struct alignas(128) MixResources {
    uint32_t block, sub, dim, valid, qp, group[2];
    uint64_t queue, runtime, stages, done[2], flag[2];
};
static_assert(sizeof(MixResources) == 128U);

#if defined(__DAV_VEC__) && defined(PTO_URMA_SUPPORTED)
AICORE bool ProbeUrmaResources(__gm__ uint8_t* workspace, uint32_t rank, uint32_t owner, __gm__ MixResources* result)
{
    namespace urma = pto::comm::urma;
    pto::comm::AsyncSession session;
    urma::detail::UrmaGatherRuntimeView runtime{};
    __gm__ urma::UrmaInfo* info = nullptr;
    __gm__ urma::UrmaGatherQueueStage* stages = nullptr;
    if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(workspace, session) ||
        !urma::detail::GetUrmaGatherRuntime(session, runtime) ||
        !urma::detail::GetUrmaGatherQueueStages(session, info, stages))
        return false;
    result->qp = session.qpIdxBase;
    result->queue = urma::detail::GetWqContextAt(session, 1U - rank, session.qpIdxBase)->bufAddr;
    result->runtime = reinterpret_cast<uint64_t>(runtime.header);
    result->stages = reinterpret_cast<uint64_t>(stages);
    return stages == runtime.queueStages &&
           result->runtime == info->gatherRuntimeBase + owner * static_cast<uint64_t>(info->gatherRuntimeStride);
}

AICORE bool ProbeSdmaResources(__gm__ uint8_t* workspace, __gm__ MixResources* result)
{
    namespace sdma = pto::comm::sdma;
    pto::Tile<pto::TileType::Vec, uint8_t, 1, sdma::UB_ALIGN_SIZE> scratch;
    TASSIGN(scratch, 0U);
    sdma::SdmaSession typed, bridge;
    pto::comm::AsyncSession async;
    if (!sdma::BuildSdmaSession(scratch, workspace, typed) || !sdma::BuildSdmaSession(scratch, workspace, async))
        return false;
    sdma::detail::LoadSdmaSession(async, bridge);
    result->group[0] = typed.execCtx.channelGroupIdx;
    result->group[1] = async.cfg.sdma.channelGroupIdx;
    result->done[0] = reinterpret_cast<uint64_t>(typed.runtimeCtx.postDoneBase);
    result->done[1] = reinterpret_cast<uint64_t>(async.rt.sdma.postDoneBase);
    result->flag[0] = reinterpret_cast<uint64_t>(sdma::detail::ResolveFlagPayloadBase(typed.execCtx));
    result->flag[1] = reinterpret_cast<uint64_t>(sdma::detail::ResolveFlagPayloadBase(bridge.execCtx));
    return true;
}
#endif

__global__ AICORE void MixResourceKernel(
    __gm__ MixResources* results, __gm__ uint8_t* urmaWorkspace, __gm__ uint8_t* sdmaWorkspace, uint32_t rank)
{
#if defined(__DAV_VEC__) && defined(PTO_URMA_SUPPORTED)
    const uint32_t block = get_block_idx(), sub = get_subblockid();
    if (block >= kMixBlocks || sub >= 2U)
        return;
    const uint32_t owner = block * 2U + sub;
    auto* result = results + owner;
    result->block = block;
    result->sub = sub;
    result->dim = get_subblockdim();
    const bool urmaOk = ProbeUrmaResources(urmaWorkspace, rank, owner, result);
    result->valid = ProbeSdmaResources(sdmaWorkspace, result) && urmaOk;
    dcci(result, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
#elif defined(__DAV_CUBE__)
    auto* result = results + kMixAivs + get_block_idx();
    result->valid = 1U;
    dcci(result, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
#endif
}

bool CheckMixResources(const MixResources* results)
{
    for (uint32_t owner = 0U; owner < kMixAivs; ++owner) {
        const auto& r = results[owner];
        if (!r.valid || r.block != owner / 2U || r.sub != owner % 2U || r.dim != 2U || r.qp != owner ||
            r.group[0] != owner || r.group[1] != owner || r.done[0] != r.done[1] || r.flag[0] != r.flag[1]) {
            std::cerr << "MIX resource mapping failed for AIV " << owner << '\n';
            return false;
        }
        const uint64_t actual[]{r.queue, r.runtime, r.stages, r.done[0], r.flag[0]};
        for (uint32_t prior = 0U; prior <= owner; ++prior) {
            const auto& p = results[prior];
            const uint64_t other[]{p.queue, p.runtime, p.stages, p.done[0], p.flag[0]};
            for (uint32_t resource = 0U; resource < 5U; ++resource)
                if (!actual[resource] || (prior < owner && actual[resource] == other[resource]))
                    return false;
        }
    }
    return results[kMixAivs].valid == 1U && results[kMixAivs + 1U].valid == 1U;
}
} // namespace

bool RunMixResourceIsolation()
{
    return RunUrmaTestMpiLaunch(2, 2, 0, 0, [](int rank, int ranks, int devices, int firstDevice, int, int root) {
        UrmaTestContext context;
        SdmaWorkspaceManager sdma;
        void* workspace = nullptr;
        uint64_t bytes = 0U;
        bool ok = context.Setup(rank, ranks, devices, firstDevice, root, 4096U, UrmaLayout::SHARED_POOL, kMixAivs) &&
                  SdmaWorkspaceManager::GetWorkspaceSize(&bytes) == ACL_SUCCESS &&
                  aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
                  sdma.Init(workspace, bytes);
        if (ok) {
            MixResourceKernel<<<kMixBlocks, nullptr, context.stream>>>(
                reinterpret_cast<MixResources*>(context.devBuf),
                reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()),
                reinterpret_cast<uint8_t*>(sdma.GetWorkspaceAddr()), rank);
            MixResources results[kMixAivs + kMixBlocks]{};
            ok = aclrtSynchronizeStream(context.stream) == ACL_SUCCESS &&
                 aclrtMemcpy(results, sizeof(results), context.devBuf, sizeof(results), ACL_MEMCPY_DEVICE_TO_HOST) ==
                     ACL_SUCCESS &&
                 CheckMixResources(results);
        }
        sdma.Finalize();
        if (workspace)
            (void)aclrtFree(workspace);
        context.Cleanup();
        return ok;
    });
}

#else

// ============================================================================
// TGET_ASYNC via URMA — device kernel.
// ============================================================================

template <typename T, size_t count>
__global__ AICORE void TGetAsyncUrmaKernelImpl(
    __gm__ T* localBuf, int nranks, int my_rank, int first_rank_id, int root_rank, int elem_offset, int elem_count,
    __gm__ uint8_t* urmaWorkspace)
{
    using ShapeDyn = pto::Shape<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
    using StrideDyn = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
    using Global = pto::GlobalTensor<T, ShapeDyn, StrideDyn, pto::Layout::ND>;

    if (elem_count <= 0 || elem_offset < 0 || elem_offset + elem_count > static_cast<int>(count)) {
        pipe_barrier(PIPE_ALL);
        return;
    }

    ShapeDyn shape(1, 1, 1, 1, elem_count);
    StrideDyn stride(elem_count, elem_count, elem_count, elem_count, 1);

    constexpr size_t kDataOffset = 64 * sizeof(int32_t);

    __gm__ T* sendBuf = reinterpret_cast<__gm__ T*>(reinterpret_cast<__gm__ uint8_t*>(localBuf) + kDataOffset);
    __gm__ T* recvBuf = sendBuf + count;

    pipe_barrier(PIPE_ALL);

    if (my_rank == root_rank) {
#ifdef PTO_URMA_SUPPORTED
        const int my_peer = my_rank - first_rank_id;
        for (int target_peer = 0; target_peer < nranks; ++target_peer) {
            if (target_peer == my_peer) {
                continue;
            }
            uint64_t peerBase = pto::comm::urma::UrmaPeerMrBaseAddr(urmaWorkspace, static_cast<uint32_t>(target_peer));
            __gm__ T* remoteSendBuf = reinterpret_cast<__gm__ T*>(peerBase + kDataOffset) + elem_offset;
            __gm__ T* localRecvBuf = recvBuf + target_peer * count + elem_offset;
            Global remoteSendG(remoteSendBuf, shape, stride);
            Global localRecvG(localRecvBuf, shape, stride);

            pto::comm::AsyncSession session;
            pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(
                urmaWorkspace, static_cast<uint32_t>(target_peer), session);
            auto event = pto::comm::TGET_ASYNC<pto::comm::DmaEngine::URMA>(localRecvG, remoteSendG, session);
            event.Wait(session);
        }
#endif
    }

    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// Verify root-get results: each remote rank's data should match pattern i + rank * 10000.
// ============================================================================
template <typename T, size_t count>
bool VerifyRootGetResults(
    const uint8_t* output_host, int n_ranks, int first_rank_id, int root_rank, int rank_id, int deviceId, int syncRet)
{
    const int root_peer = root_rank - first_rank_id;
    for (int src_peer = 0; src_peer < n_ranks; ++src_peer) {
        if (src_peer == root_peer)
            continue;
        const int src_logical = first_rank_id + src_peer;
        const size_t base = static_cast<size_t>(src_peer) * count;
        for (size_t i = 0; i < count; ++i) {
            T value = reinterpret_cast<const T*>(output_host)[base + i];
            T expected = static_cast<T>(i + src_logical * 10000);
            if (value != expected) {
                std::cerr << "Rank " << rank_id << " Device " << deviceId << " SyncRet " << syncRet
                          << " Expected: " << (float)expected << " Actual: " << (float)value << std::endl;
                return false;
            }
        }
    }
    return true;
}

// ============================================================================
// Host-side runner.
// ============================================================================
template <typename T, size_t count>
bool RunGetAsyncUrmaRootGetKernel(
    int rank_id, int n_ranks, int n_devices, int first_device_id, int first_rank_id, int root_rank)
{
    const size_t recv_elems = static_cast<size_t>(n_ranks) * count;
    size_t commBytesNeeded = 64 * sizeof(int32_t) + (static_cast<size_t>(n_ranks) + 1) * count * sizeof(T);

    UrmaTestContext ctx;
    if (!ctx.Setup(rank_id, n_ranks, n_devices, first_device_id, root_rank, commBytesNeeded)) {
        return false;
    }

    uint8_t *input_host = nullptr, *output_host = nullptr;
    aclrtMallocHost(reinterpret_cast<void**>(&input_host), count * sizeof(T));
    aclrtMallocHost(reinterpret_cast<void**>(&output_host), recv_elems * sizeof(T));
    if (!input_host || !output_host) {
        std::cerr << "[ERROR] aclrtMallocHost failed!" << std::endl;
        ctx.Cleanup();
        return false;
    }
    for (size_t i = 0; i < count; ++i)
        reinterpret_cast<T*>(input_host)[i] = static_cast<T>(i + rank_id * 10000);
    for (size_t i = 0; i < recv_elems; ++i)
        reinterpret_cast<T*>(output_host)[i] = static_cast<T>(-1);

    constexpr size_t kDataOffset = 64 * sizeof(int32_t);
    T* sendBuf = reinterpret_cast<T*>(reinterpret_cast<uint8_t*>(ctx.devBuf) + kDataOffset);
    T* recvBuf = sendBuf + count;
    aclrtMemcpy(sendBuf, count * sizeof(T), input_host, count * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(recvBuf, recv_elems * sizeof(T), output_host, recv_elems * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);

    CommMpiBarrier();

    TGetAsyncUrmaKernelImpl<T, count><<<1, nullptr, ctx.stream>>>(
        reinterpret_cast<T*>(ctx.devBuf), n_ranks, rank_id, first_rank_id, root_rank, 0, static_cast<int>(count),
        reinterpret_cast<uint8_t*>(ctx.urmaMgr.GetWorkspaceAddr()));
    int syncRet = aclrtSynchronizeStream(ctx.stream);

    CommMpiBarrier();

    bool is_ok = true;
    if (rank_id == root_rank) {
        aclrtMemcpy(output_host, recv_elems * sizeof(T), recvBuf, recv_elems * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
        is_ok = VerifyRootGetResults<T, count>(
            output_host, n_ranks, first_rank_id, root_rank, rank_id, ctx.deviceId, syncRet);
    }

    aclrtFreeHost(input_host);
    aclrtFreeHost(output_host);
    ctx.Cleanup();

    return is_ok;
}

// ============================================================================
// MPI-based multi-rank launch.
// ============================================================================
template <typename T, size_t count>
bool RunGetAsyncUrmaRootGet(int n_ranks, int n_devices, int first_rank_id, int first_device_id)
{
    return RunUrmaTestMpiLaunch(
        n_ranks, n_devices, first_rank_id, first_device_id, RunGetAsyncUrmaRootGetKernel<T, count>);
}

// Explicit instantiations
template bool RunGetAsyncUrmaRootGet<float, 256>(int, int, int, int);
template bool RunGetAsyncUrmaRootGet<int32_t, 4096>(int, int, int, int);
template bool RunGetAsyncUrmaRootGet<uint8_t, 512>(int, int, int, int);
template bool RunGetAsyncUrmaRootGet<float, 524288>(int, int, int,
                                                    int);                    // MR = 8MB (>2MB)
template bool RunGetAsyncUrmaRootGet<int32_t, 67108864>(int, int, int, int); // MR ≈ 770MB (>512MB)
template bool RunGetAsyncUrmaRootGet<int32_t, 67371008>(int, int, int, int); // 257MB GET, two WQEs

namespace {
constexpr uint32_t kPolicyWords = 32U;
constexpr uint32_t kPolicySrcOffset = 256U;
constexpr uint32_t kPolicyDstOffset = 1024U;
constexpr uint32_t kPolicyBytes = 4096U;

AICORE bool PolicyWordsMatch(__gm__ uint32_t* address, uint32_t peer, uint32_t wordOffset, uint32_t count)
{
    for (uint32_t word = 0U; word < count; ++word) {
        const uint32_t expected = peer * 0x10000U + wordOffset + word;
        if (ld_dev(address + word, 0) != expected) {
            return false;
        }
    }
    return true;
}

#ifdef PTO_URMA_SUPPORTED
using PolicyShape = pto::Shape<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
using PolicyStride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
using PolicyTensor = pto::GlobalTensor<uint32_t, PolicyShape, PolicyStride, pto::Layout::ND>;

AICORE pto::comm::AsyncEvent PolicyGet(
    __gm__ uint32_t* local, __gm__ uint32_t* remote, uint32_t words, const pto::comm::AsyncSession& session,
    uint32_t peer)
{
    PolicyShape shape(1, 1, 1, 1, static_cast<int64_t>(words));
    PolicyStride stride(
        static_cast<int64_t>(words), static_cast<int64_t>(words), static_cast<int64_t>(words),
        static_cast<int64_t>(words), 1);
    PolicyTensor dst(local, shape, stride);
    PolicyTensor src(remote, shape, stride);
    return pto::comm::TGET_ASYNC<pto::comm::DmaEngine::URMA>(dst, src, session, peer);
}
#endif

__global__ AICORE void TGetAsyncUrmaPolicyKernel(
    __gm__ uint8_t* buffer, __gm__ uint8_t* workspace, uint32_t rank, uint32_t testCase)
{
    pipe_barrier(PIPE_ALL);
#ifdef PTO_URMA_SUPPORTED
    if (rank == 0U) {
        using namespace pto::comm;
        namespace ud = pto::comm::urma::detail;
        __gm__ uint32_t* words = reinterpret_cast<__gm__ uint32_t*>(buffer);
        __gm__ uint32_t* src =
            reinterpret_cast<__gm__ uint32_t*>(pto::comm::urma::UrmaPeerMrBaseAddr(workspace, 1U) + kPolicySrcOffset);
        __gm__ uint32_t* dst0 = reinterpret_cast<__gm__ uint32_t*>(buffer + kPolicyDstOffset);
        __gm__ uint32_t* dst1 = dst0 + kPolicyWords;
        AsyncSession session;
        int32_t status = BuildAsyncSession<DmaEngine::URMA>(workspace, session) ? 1 : -1;
        if (status > 0 && testCase == static_cast<uint32_t>(TGetUrmaPolicyCase::NoCqeFinal)) {
            session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::NoCqe;
            const AsyncEvent pending = PolicyGet(dst0, src, kPolicyWords, session, 1U);
            if (!pending.valid() || pending.Wait(session) || pending.Test(session)) {
                status = -2;
            } else {
                session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
                const AsyncEvent done = PolicyGet(dst1, src + kPolicyWords, kPolicyWords, session, 1U);
                if (done.postFailed || done.CompletionRecordCount(session) != 1U || !done.Wait(session) ||
                    !PolicyWordsMatch(dst0, 1U, 0U, kPolicyWords) ||
                    !PolicyWordsMatch(dst1, 1U, kPolicyWords, kPolicyWords)) {
                    status = -3;
                }
            }
        } else if (status > 0 && testCase == static_cast<uint32_t>(TGetUrmaPolicyCase::DeferDoorbell)) {
            __gm__ auto* workQueue = ud::GetWqContextAt(session, 1U, session.qpIdxBase);
            const uint32_t head = ld_dev(reinterpret_cast<__gm__ uint32_t*>(workQueue->headAddr), 0);
            session.batchSize = 2U;
            session.submitMode = AsyncSubmitMode::DEFER;
            const AsyncEvent staged = PolicyGet(dst0, src, kPolicyWords, session, 1U);
            const uint32_t deferredHead = ld_dev(reinterpret_cast<__gm__ uint32_t*>(workQueue->headAddr), 0);
            session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
            const AsyncEvent submitted = PolicyGet(dst1, src + kPolicyWords, kPolicyWords, session, 1U);
            const uint32_t publishedHead = ld_dev(reinterpret_cast<__gm__ uint32_t*>(workQueue->headAddr), 0);
            if (staged.postFailed || deferredHead != head) {
                status = -5;
            } else if (
                submitted.postFailed || publishedHead == head || !submitted.Wait(session) ||
                !PolicyWordsMatch(dst0, 1U, 0U, kPolicyWords) ||
                !PolicyWordsMatch(dst1, 1U, kPolicyWords, kPolicyWords)) {
                status = -6;
            }
        } else if (status > 0 && testCase == static_cast<uint32_t>(TGetUrmaPolicyCase::EmptyFinal)) {
            session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::NoCqe;
            const AsyncEvent pending = PolicyGet(dst0, src, kPolicyWords, session, 1U);
            session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
            PolicyShape shape(1, 1, 1, 1, 0);
            PolicyStride stride(0, 0, 0, 0, 1);
            PolicyTensor dst(dst1, shape, stride);
            PolicyTensor remote(src, shape, stride);
            const AsyncEvent done = TGET_ASYNC<DmaEngine::URMA>(dst, remote, session, 1U);
            if (pending.postFailed || !pending.valid() || pending.Wait(session) || done.postFailed ||
                !done.Wait(session) || !PolicyWordsMatch(dst0, 1U, 0U, kPolicyWords)) {
                status = -8;
            }
        } else if (status > 0 && testCase == static_cast<uint32_t>(TGetUrmaPolicyCase::DeferredOtherPeer)) {
            __gm__ auto* peer1Queue = ud::GetWqContextAt(session, 1U, session.qpIdxBase);
            const uint32_t peer1Head = ld_dev(reinterpret_cast<__gm__ uint32_t*>(peer1Queue->headAddr), 0);
            __gm__ uint32_t* src2 = reinterpret_cast<__gm__ uint32_t*>(
                pto::comm::urma::UrmaPeerMrBaseAddr(workspace, 2U) + kPolicySrcOffset);
            session.submitMode = AsyncSubmitMode::DEFER;
            session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::NoCqe;
            const AsyncEvent staged = PolicyGet(dst0, src, kPolicyWords, session, 1U);
            if (!staged.valid() || staged.postFailed ||
                ld_dev(reinterpret_cast<__gm__ uint32_t*>(peer1Queue->headAddr), 0) != peer1Head) {
                status = -9;
            } else {
                session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
                session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::OneCqe;
                const AsyncEvent other = PolicyGet(dst1, src2, kPolicyWords, session, 2U);
                if (!other.valid() || other.postFailed || !other.Wait(session) ||
                    !PolicyWordsMatch(dst1, 2U, 0U, kPolicyWords) ||
                    ld_dev(reinterpret_cast<__gm__ uint32_t*>(peer1Queue->headAddr), 0) != peer1Head) {
                    status = -10;
                } else {
                    session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
                    const AsyncEvent otherFinal = PolicyGet(dst1, src2, 0U, session, 2U);
                    if (otherFinal.postFailed || !otherFinal.Wait(session) ||
                        ld_dev(reinterpret_cast<__gm__ uint32_t*>(peer1Queue->headAddr), 0) != peer1Head) {
                        status = -11;
                    } else {
                        const AsyncEvent done = PolicyGet(dst0, src, 0U, session, 1U);
                        if (!done.valid() || done.postFailed || !done.Wait(session) ||
                            !PolicyWordsMatch(dst0, 1U, 0U, kPolicyWords)) {
                            status = -12;
                        }
                    }
                }
            }
        } else if (status > 0 && testCase == static_cast<uint32_t>(TGetUrmaPolicyCase::FinalBatchMultiJetty)) {
            __gm__ auto* queue0 = ud::GetWqContextAt(session, 1U, session.qpIdxBase);
            __gm__ auto* queue1 = ud::GetWqContextAt(session, 1U, session.qpIdxBase + 1U);
            const uint32_t head0 = ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue0->headAddr), 0);
            const uint32_t head1 = ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue1->headAddr), 0);
            session.submitMode = AsyncSubmitMode::DEFER;
            const AsyncEvent staged = PolicyGet(dst0, src, kPolicyWords, session, 1U);
            if (!staged.valid() || staged.postFailed ||
                ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue0->headAddr), 0) != head0) {
                status = -13;
            } else {
                session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
                session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
                const AsyncEvent done = PolicyGet(dst1, src + kPolicyWords, kPolicyWords, session, 1U);
                if (done.postFailed || done.CompletionRecordCount(session) != 2U ||
                    ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue0->headAddr), 0) == head0 ||
                    ld_dev(reinterpret_cast<__gm__ uint32_t*>(queue1->headAddr), 0) == head1 || !done.Wait(session) ||
                    !PolicyWordsMatch(dst0, 1U, 0U, kPolicyWords) ||
                    !PolicyWordsMatch(dst1, 1U, kPolicyWords, kPolicyWords)) {
                    status = -14;
                }
            }
        }
        words[0] = static_cast<uint32_t>(status);
    }
#else
    (void)buffer;
    (void)workspace;
    (void)rank;
    (void)testCase;
#endif
    pipe_barrier(PIPE_ALL);
}

bool RunGetAsyncUrmaPolicyKernel(
    int rankId, int ranks, int devices, int firstDevice, int firstRank, int root, TGetUrmaPolicyCase testCase)
{
    UrmaTestContext context;
    const bool multiJetty = testCase == TGetUrmaPolicyCase::FinalBatchMultiJetty;
    if (!context.Setup(
            rankId, ranks, devices, firstDevice, root, kPolicyBytes,
            multiJetty ? UrmaLayout::SHARED_POOL : UrmaLayout::PER_PEER, 1U, multiJetty ? 2U : 1U)) {
        return false;
    }
    std::vector<uint32_t> data(kPolicyBytes / sizeof(uint32_t), 0U);
    const uint32_t peer = static_cast<uint32_t>(rankId - firstRank);
    for (uint32_t word = 0U; word < kPolicyWords * 2U; ++word) {
        data[kPolicySrcOffset / sizeof(uint32_t) + word] = peer * 0x10000U + word;
    }
    bool success =
        aclrtMemcpy(context.devBuf, kPolicyBytes, data.data(), kPolicyBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    CommMpiBarrier();
    TGetAsyncUrmaPolicyKernel<<<1, nullptr, context.stream>>>(
        reinterpret_cast<uint8_t*>(context.devBuf), reinterpret_cast<uint8_t*>(context.urmaMgr.GetWorkspaceAddr()),
        peer, static_cast<uint32_t>(testCase));
    const int sync = aclrtSynchronizeStream(context.stream);
    CommMpiBarrier();
    success =
        success && sync == ACL_SUCCESS &&
        aclrtMemcpy(data.data(), kPolicyBytes, context.devBuf, kPolicyBytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    uint32_t status = data[0];
    CommMpiBcast(&status, sizeof(status), COMM_MPI_CHAR, root - firstRank);
    success = success && status == 1U;
    if (!success) {
        std::cerr << "TGET policy case=" << static_cast<uint32_t>(testCase) << " rank=" << rankId
                  << " status=" << static_cast<int32_t>(status) << " sync=" << sync << std::endl;
    }
    context.Cleanup();
    return success;
}
} // namespace

bool RunGetAsyncUrmaPolicy(TGetUrmaPolicyCase testCase, int nRanks, int nDevices, int firstRankId, int firstDeviceId)
{
    return RunUrmaTestMpiLaunch(
        nRanks, nDevices, firstRankId, firstDeviceId,
        [=](int rank, int ranks, int devices, int firstDevice, int firstRank, int root) {
            return RunGetAsyncUrmaPolicyKernel(rank, ranks, devices, firstDevice, firstRank, root, testCase);
        });
}

#endif // PTO_COMM_MIX_TEST
