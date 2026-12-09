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

#include <pto/pto-inst.hpp>
#include "pto/comm/async/sdma/sdma_types.hpp"
#include "pto/common/pto_tile.hpp"
#include "common.hpp"

// ============================================================================
// Constants
// ============================================================================
static constexpr size_t ELEM_COUNT = 256;
static constexpr size_t SYNC_BUF_BYTES = 64 * sizeof(int32_t);
static constexpr int32_t RANK_BASE = 1000;

using ShapeDyn = pto::Shape<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
using StrideDyn = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC>;
using GlobalI32 = pto::GlobalTensor<int32_t, ShapeDyn, StrideDyn, pto::Layout::ND>;
using ScratchTile = pto::Tile<pto::TileType::Vec, uint8_t, 1, pto::comm::sdma::UB_ALIGN_SIZE>;
using LocalTile = pto::Tile<pto::TileType::Vec, int32_t, 1, ELEM_COUNT, pto::BLayout::RowMajor, -1, -1>;

// ============================================================================
// Multi-core TPUT_ASYNC AllGather
//
// Launch with <<<nRanks, nullptr, stream>>>.
//   block_idx == myRank  -> local copy (sendBuf -> recvBuf[myRank])
//   block_idx != myRank  -> TPUT_ASYNC to remote rank block_idx
// ============================================================================
__global__ AICORE void AllgatherPutAsyncMulticoreKernel(
    __gm__ int32_t* dataBuf, int nranks, __gm__ CommDeviceContext* hcclCtx, __gm__ uint8_t* sdmaWorkspace,
    uint32_t sdmaSyncId)
{
    if (nranks < 2)
        return;

    int bid = block_idx;
    int myRank = static_cast<int>(hcclCtx->rankId);

    ShapeDyn shape(1, 1, 1, 1, ELEM_COUNT);
    StrideDyn stride(ELEM_COUNT, ELEM_COUNT, ELEM_COUNT, ELEM_COUNT, 1);

    __gm__ int32_t* sendBuf = dataBuf;
    __gm__ int32_t* recvBuf = dataBuf + ELEM_COUNT;

    if (bid == myRank) {
        LocalTile tile(1, ELEM_COUNT);
        TASSIGN(tile, 0x10000);
        GlobalI32 srcG(sendBuf, shape, stride);
        GlobalI32 dstG(recvBuf + myRank * ELEM_COUNT, shape, stride);
        TLOAD(tile, srcG);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(dstG, tile);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else {
        int target = bid;
        GlobalI32 sendG(sendBuf, shape, stride);
        __gm__ int32_t* remoteSlot = CommRemotePtr(hcclCtx, recvBuf, target) + myRank * ELEM_COUNT;
        GlobalI32 remoteG(remoteSlot, shape, stride);

        ScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession(scratchTile, sdmaWorkspace, session, sdmaSyncId)) {
            pipe_barrier(PIPE_ALL);
            return;
        }

        pto::comm::AsyncEvent event = pto::comm::TPUT_ASYNC(remoteG, sendG, session);
        (void)event.Wait(session);
    }

    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// Multi-core TGET_ASYNC AllGather
//
// Launch with <<<nRanks, nullptr, stream>>>.
//   block_idx == myRank  -> local copy
//   block_idx != myRank  -> TGET_ASYNC from remote rank block_idx
// ============================================================================
__global__ AICORE void AllgatherGetAsyncMulticoreKernel(
    __gm__ int32_t* dataBuf, int nranks, __gm__ CommDeviceContext* hcclCtx, __gm__ uint8_t* sdmaWorkspace,
    uint32_t sdmaSyncId)
{
    if (nranks < 2)
        return;

    int bid = block_idx;
    int myRank = static_cast<int>(hcclCtx->rankId);

    ShapeDyn shape(1, 1, 1, 1, ELEM_COUNT);
    StrideDyn stride(ELEM_COUNT, ELEM_COUNT, ELEM_COUNT, ELEM_COUNT, 1);

    __gm__ int32_t* sendBuf = dataBuf;
    __gm__ int32_t* recvBuf = dataBuf + ELEM_COUNT;

    if (bid == myRank) {
        LocalTile tile(1, ELEM_COUNT);
        TASSIGN(tile, 0x10000);
        GlobalI32 srcG(sendBuf, shape, stride);
        GlobalI32 dstG(recvBuf + myRank * ELEM_COUNT, shape, stride);
        TLOAD(tile, srcG);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(dstG, tile);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else {
        int srcRank = bid;
        __gm__ int32_t* remoteSend = CommRemotePtr(hcclCtx, sendBuf, srcRank);
        GlobalI32 remoteG(remoteSend, shape, stride);
        GlobalI32 localG(recvBuf + srcRank * ELEM_COUNT, shape, stride);

        ScratchTile scratchTile;
        TASSIGN(scratchTile, 0x0);
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession(scratchTile, sdmaWorkspace, session, sdmaSyncId)) {
            pipe_barrier(PIPE_ALL);
            return;
        }

        pto::comm::AsyncEvent event = pto::comm::TGET_ASYNC(localG, remoteG, session);
        (void)event.Wait(session);
    }

    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// Host-side helpers
// ============================================================================
static bool VerifyAllgather(const int32_t* host, int nRanks, size_t elemCount, int rankId, const char* tag)
{
    for (int r = 0; r < nRanks; ++r) {
        for (size_t i = 0; i < elemCount; ++i) {
            int32_t expected = static_cast<int32_t>(r) * RANK_BASE + static_cast<int32_t>(i);
            int32_t actual = host[r * elemCount + i];
            if (actual != expected) {
                std::cerr << "[" << tag << " FAIL] Rank " << rankId << ": recvBuf[" << r << "][" << i
                          << "] = " << actual << ", expected " << expected << std::endl;
                return false;
            }
        }
    }
    return true;
}

static void PrintSample(const int32_t* host, int nRanks, size_t elemCount, int rankId, const char* tag)
{
    std::cout << "[" << tag << " PASS] Rank " << rankId << ": ";
    for (int r = 0; r < nRanks && r < 3; ++r) {
        std::cout << "slot[" << r << "]=[";
        for (size_t i = 0; i < 3 && i < elemCount; ++i)
            std::cout << (i ? "," : "") << host[r * elemCount + i];
        std::cout << ",...] ";
    }
    if (nRanks > 3)
        std::cout << "...";
    std::cout << std::endl;
}

// ============================================================================
// RunAllgatherPutAsyncMC
// ============================================================================
static bool RunAllgatherPutAsyncMCKernel(
    int rankId, int nRanks, int nDevices, int firstDeviceId, const HcclRootInfo* rootInfo)
{
    TestContext ctx;
    if (!ctx.Init(rankId, nRanks, nDevices, firstDeviceId, rootInfo))
        return false;

    const size_t recvElems = static_cast<size_t>(nRanks) * ELEM_COUNT;

    int32_t* sendHost = nullptr;
    int32_t* recvHost = nullptr;
    aclrtMallocHost(reinterpret_cast<void**>(&sendHost), ELEM_COUNT * sizeof(int32_t));
    aclrtMallocHost(reinterpret_cast<void**>(&recvHost), recvElems * sizeof(int32_t));

    for (size_t i = 0; i < ELEM_COUNT; ++i)
        sendHost[i] = static_cast<int32_t>(rankId) * RANK_BASE + static_cast<int32_t>(i);
    for (size_t i = 0; i < recvElems; ++i)
        recvHost[i] = -1;

    uint64_t winBase = ctx.hostCtx.windowsIn[rankId];
    size_t winOff = 0;
    size_t winBytes = SYNC_BUF_BYTES + (ELEM_COUNT + recvElems) * sizeof(int32_t);
    void* commPtr = WindowAlloc(winBase, winOff, winBytes);

    int32_t* dataBuf = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(commPtr) + SYNC_BUF_BYTES);
    int32_t* sendBuf = dataBuf;
    int32_t* recvBuf = dataBuf + ELEM_COUNT;

    aclrtMemcpy(
        sendBuf, ELEM_COUNT * sizeof(int32_t), sendHost, ELEM_COUNT * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(recvBuf, recvElems * sizeof(int32_t), recvHost, recvElems * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);

    uint64_t workspaceSize = 0;
    SdmaWorkspaceManager::GetWorkspaceSize(&workspaceSize);
    void* workspaceAddr = nullptr;
    SdmaWorkspaceManager sdmaMgr;
    const aclError workspaceAllocRet =
        workspaceSize > 0 ? aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) : ACL_SUCCESS;
    if (workspaceAllocRet != ACL_SUCCESS) {
        std::cerr << "[ERROR] TPUT_ASYNC_MC: aclrtMalloc workspace failed: ret=" << workspaceAllocRet << std::endl;
        sdmaMgr.Finalize();
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        return false;
    }
    if (!sdmaMgr.Init(workspaceAddr, workspaceSize)) {
        std::cerr << "[ERROR] TPUT_ASYNC_MC: SdmaWorkspaceManager Init failed" << std::endl;
        sdmaMgr.Finalize();
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        return false;
    }

    HcclHostBarrier(ctx.comm, ctx.stream);

    AllgatherPutAsyncMulticoreKernel<<<nRanks, nullptr, ctx.stream>>>(
        dataBuf, nRanks, ctx.deviceCtx, (uint8_t*)sdmaMgr.GetWorkspaceAddr(), 0);
    ctx.aclStatus = aclrtSynchronizeStream(ctx.stream);

    HcclHostBarrier(ctx.comm, ctx.stream);
    aclrtMemcpy(recvHost, recvElems * sizeof(int32_t), recvBuf, recvElems * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);

    bool ok = VerifyAllgather(recvHost, nRanks, ELEM_COUNT, rankId, "TPUT_ASYNC_MC");
    if (ok)
        PrintSample(recvHost, nRanks, ELEM_COUNT, rankId, "TPUT_ASYNC_MC");

    aclrtFreeHost(sendHost);
    aclrtFreeHost(recvHost);
    sdmaMgr.Finalize();
    if (workspaceAddr != nullptr) {
        (void)aclrtFree(workspaceAddr);
    }
    return ctx.Finalize() && ok;
}

bool RunAllgatherPutAsyncMC(int nRanks, int firstRankId, int firstDeviceId)
{
    return ForkAndRunWithHcclRootInfo(
        nRanks, firstRankId, firstDeviceId, [&](int rankId, const HcclRootInfo* rootInfo) {
            return RunAllgatherPutAsyncMCKernel(rankId, nRanks, nRanks, firstDeviceId, rootInfo);
        });
}

// ============================================================================
// RunAllgatherGetAsyncMC
// ============================================================================
static bool RunAllgatherGetAsyncMCKernel(
    int rankId, int nRanks, int nDevices, int firstDeviceId, const HcclRootInfo* rootInfo)
{
    TestContext ctx;
    if (!ctx.Init(rankId, nRanks, nDevices, firstDeviceId, rootInfo))
        return false;

    const size_t recvElems = static_cast<size_t>(nRanks) * ELEM_COUNT;

    int32_t* sendHost = nullptr;
    int32_t* recvHost = nullptr;
    aclrtMallocHost(reinterpret_cast<void**>(&sendHost), ELEM_COUNT * sizeof(int32_t));
    aclrtMallocHost(reinterpret_cast<void**>(&recvHost), recvElems * sizeof(int32_t));

    for (size_t i = 0; i < ELEM_COUNT; ++i)
        sendHost[i] = static_cast<int32_t>(rankId) * RANK_BASE + static_cast<int32_t>(i);
    for (size_t i = 0; i < recvElems; ++i)
        recvHost[i] = -1;

    uint64_t winBase = ctx.hostCtx.windowsIn[rankId];
    size_t winOff = 0;
    size_t winBytes = SYNC_BUF_BYTES + (ELEM_COUNT + recvElems) * sizeof(int32_t);
    void* commPtr = WindowAlloc(winBase, winOff, winBytes);

    int32_t* dataBuf = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(commPtr) + SYNC_BUF_BYTES);
    int32_t* sendBuf = dataBuf;
    int32_t* recvBuf = dataBuf + ELEM_COUNT;

    aclrtMemcpy(
        sendBuf, ELEM_COUNT * sizeof(int32_t), sendHost, ELEM_COUNT * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(recvBuf, recvElems * sizeof(int32_t), recvHost, recvElems * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);

    uint64_t workspaceSize = 0;
    SdmaWorkspaceManager::GetWorkspaceSize(&workspaceSize);
    void* workspaceAddr = nullptr;
    SdmaWorkspaceManager sdmaMgr;
    const aclError workspaceAllocRet =
        workspaceSize > 0 ? aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) : ACL_SUCCESS;
    if (workspaceAllocRet != ACL_SUCCESS) {
        std::cerr << "[ERROR] TGET_ASYNC_MC: aclrtMalloc workspace failed: ret=" << workspaceAllocRet << std::endl;
        sdmaMgr.Finalize();
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        return false;
    }
    if (!sdmaMgr.Init(workspaceAddr, workspaceSize)) {
        std::cerr << "[ERROR] TGET_ASYNC_MC: SdmaWorkspaceManager Init failed" << std::endl;
        sdmaMgr.Finalize();
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        return false;
    }

    HcclHostBarrier(ctx.comm, ctx.stream);

    AllgatherGetAsyncMulticoreKernel<<<nRanks, nullptr, ctx.stream>>>(
        dataBuf, nRanks, ctx.deviceCtx, (uint8_t*)sdmaMgr.GetWorkspaceAddr(), 0);
    ctx.aclStatus = aclrtSynchronizeStream(ctx.stream);

    HcclHostBarrier(ctx.comm, ctx.stream);
    aclrtMemcpy(recvHost, recvElems * sizeof(int32_t), recvBuf, recvElems * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);

    bool ok = VerifyAllgather(recvHost, nRanks, ELEM_COUNT, rankId, "TGET_ASYNC_MC");
    if (ok)
        PrintSample(recvHost, nRanks, ELEM_COUNT, rankId, "TGET_ASYNC_MC");

    aclrtFreeHost(sendHost);
    aclrtFreeHost(recvHost);
    sdmaMgr.Finalize();
    if (workspaceAddr != nullptr) {
        (void)aclrtFree(workspaceAddr);
    }
    return ctx.Finalize() && ok;
}

bool RunAllgatherGetAsyncMC(int nRanks, int firstRankId, int firstDeviceId)
{
    return ForkAndRunWithHcclRootInfo(
        nRanks, firstRankId, firstDeviceId, [&](int rankId, const HcclRootInfo* rootInfo) {
            return RunAllgatherGetAsyncMCKernel(rankId, nRanks, nRanks, firstDeviceId, rootInfo);
        });
}

// ============================================================================
// Ring AllGather Round Kernel (TPUT_ASYNC)
//
// Ring algorithm: N-1 rounds for N ranks.
//   Round 0: rank i copies sendBuf -> recvBuf[i] (local), then pushes
//            sendBuf -> rank (i+1)'s recvBuf[i] via TPUT_ASYNC.
//   Round r: rank i pushes recvBuf[chunk] -> rank (i+1)'s recvBuf[chunk]
//            where chunk = (i - r + N) % N.
//
// Each round is a separate kernel launch. Host-side barrier between rounds
// ensures all SDMA writes complete before the next round begins.
// ============================================================================
__global__ AICORE void RingAllgatherRoundKernel(
    __gm__ int32_t* dataBuf, int nranks, __gm__ CommDeviceContext* hcclCtx, __gm__ uint8_t* sdmaWorkspace,
    uint32_t sdmaSyncId, int elemCount, int round)
{
    if (nranks < 2)
        return;

    int myRank = static_cast<int>(hcclCtx->rankId);
    int nextRank = (myRank + 1) % nranks;

    __gm__ int32_t* sendBuf = dataBuf;
    __gm__ int32_t* recvBuf = dataBuf + elemCount;

    ShapeDyn shape(1, 1, 1, 1, elemCount);
    StrideDyn stride(elemCount, elemCount, elemCount, elemCount, 1);

    if (round == 0) {
        LocalTile tile(1, ELEM_COUNT);
        TASSIGN(tile, 0x10000);
        int chunkSize = static_cast<int>(ELEM_COUNT);
        int numChunks = (elemCount + chunkSize - 1) / chunkSize;
        ShapeDyn cShape(1, 1, 1, 1, chunkSize);
        StrideDyn cStride(chunkSize, chunkSize, chunkSize, chunkSize, 1);
        for (int c = 0; c < numChunks; ++c) {
            int off = c * chunkSize;
            GlobalI32 srcC(sendBuf + off, cShape, cStride);
            GlobalI32 dstC(recvBuf + myRank * elemCount + off, cShape, cStride);
            TLOAD(tile, srcC);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dstC, tile);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }
        pipe_barrier(PIPE_ALL);
    }

    int sendChunkIdx = (myRank - round + nranks) % nranks;
    __gm__ int32_t* srcPtr = (round == 0) ? sendBuf : (recvBuf + sendChunkIdx * elemCount);
    __gm__ int32_t* remoteDst = CommRemotePtr(hcclCtx, recvBuf, nextRank) + sendChunkIdx * elemCount;

    GlobalI32 srcG(srcPtr, shape, stride);
    GlobalI32 remoteDstG(remoteDst, shape, stride);

    ScratchTile scratchTile;
    TASSIGN(scratchTile, 0x0);
    pto::comm::AsyncSession session;
    if (!pto::comm::BuildAsyncSession(scratchTile, sdmaWorkspace, session, sdmaSyncId)) {
        pipe_barrier(PIPE_ALL);
        return;
    }

    pto::comm::AsyncEvent event = pto::comm::TPUT_ASYNC(remoteDstG, srcG, session);
    (void)event.Wait(session);

    pipe_barrier(PIPE_ALL);
}

// ============================================================================
// RunAllgatherRing — Ring allgather host runner
// ============================================================================
static bool RunAllgatherRingKernel(
    int rankId, int nRanks, int nDevices, int firstDeviceId, const HcclRootInfo* rootInfo)
{
    TestContext ctx;
    if (!ctx.Init(rankId, nRanks, nDevices, firstDeviceId, rootInfo))
        return false;

    const size_t recvElems = static_cast<size_t>(nRanks) * ELEM_COUNT;

    int32_t* sendHost = nullptr;
    int32_t* recvHost = nullptr;
    aclrtMallocHost(reinterpret_cast<void**>(&sendHost), ELEM_COUNT * sizeof(int32_t));
    aclrtMallocHost(reinterpret_cast<void**>(&recvHost), recvElems * sizeof(int32_t));

    for (size_t i = 0; i < ELEM_COUNT; ++i)
        sendHost[i] = static_cast<int32_t>(rankId) * RANK_BASE + static_cast<int32_t>(i);
    for (size_t i = 0; i < recvElems; ++i)
        recvHost[i] = -1;

    uint64_t winBase = ctx.hostCtx.windowsIn[rankId];
    size_t winOff = 0;
    size_t winBytes = SYNC_BUF_BYTES + (ELEM_COUNT + recvElems) * sizeof(int32_t);
    void* commPtr = WindowAlloc(winBase, winOff, winBytes);

    int32_t* dataBuf = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(commPtr) + SYNC_BUF_BYTES);
    int32_t* sendBuf = dataBuf;
    int32_t* recvBuf = dataBuf + ELEM_COUNT;

    aclrtMemcpy(
        sendBuf, ELEM_COUNT * sizeof(int32_t), sendHost, ELEM_COUNT * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(recvBuf, recvElems * sizeof(int32_t), recvHost, recvElems * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE);

    uint64_t workspaceSize = 0;
    SdmaWorkspaceManager::GetWorkspaceSize(&workspaceSize);
    void* workspaceAddr = nullptr;
    SdmaWorkspaceManager sdmaMgr;
    const aclError workspaceAllocRet =
        workspaceSize > 0 ? aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) : ACL_SUCCESS;
    if (workspaceAllocRet != ACL_SUCCESS) {
        std::cerr << "[ERROR] RING_TPUT_ASYNC: aclrtMalloc workspace failed: ret=" << workspaceAllocRet << std::endl;
        sdmaMgr.Finalize();
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        return false;
    }
    if (!sdmaMgr.Init(workspaceAddr, workspaceSize)) {
        std::cerr << "[ERROR] RING_TPUT_ASYNC: SdmaWorkspaceManager Init failed" << std::endl;
        sdmaMgr.Finalize();
        if (workspaceAddr != nullptr) {
            aclrtFree(workspaceAddr);
        }
        return false;
    }

    HcclHostBarrier(ctx.comm, ctx.stream);

    int numRounds = nRanks - 1;
    for (int r = 0; r < numRounds; ++r) {
        RingAllgatherRoundKernel<<<1, nullptr, ctx.stream>>>(
            dataBuf, nRanks, ctx.deviceCtx, (uint8_t*)sdmaMgr.GetWorkspaceAddr(), 0, static_cast<int>(ELEM_COUNT), r);
        ctx.aclStatus = aclrtSynchronizeStream(ctx.stream);
        HcclHostBarrier(ctx.comm, ctx.stream);
    }

    aclrtMemcpy(recvHost, recvElems * sizeof(int32_t), recvBuf, recvElems * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);

    bool ok = VerifyAllgather(recvHost, nRanks, ELEM_COUNT, rankId, "RING_TPUT_ASYNC");
    if (ok)
        PrintSample(recvHost, nRanks, ELEM_COUNT, rankId, "RING_TPUT_ASYNC");

    aclrtFreeHost(sendHost);
    aclrtFreeHost(recvHost);
    sdmaMgr.Finalize();
    if (workspaceAddr != nullptr) {
        (void)aclrtFree(workspaceAddr);
    }
    return ctx.Finalize() && ok;
}

bool RunAllgatherRing(int nRanks, int firstRankId, int firstDeviceId)
{
    return ForkAndRunWithHcclRootInfo(
        nRanks, firstRankId, firstDeviceId, [&](int rankId, const HcclRootInfo* rootInfo) {
            return RunAllgatherRingKernel(rankId, nRanks, nRanks, firstDeviceId, rootInfo);
        });
}
