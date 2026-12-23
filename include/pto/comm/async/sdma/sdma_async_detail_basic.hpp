/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_SDMA_SDMA_ASYNC_DETAIL_BASIC_HPP
#define PTO_COMM_ASYNC_SDMA_SDMA_ASYNC_DETAIL_BASIC_HPP

#include "pto/comm/async/sdma/sdma_types.hpp"
#include "pto/comm/comm_types.hpp"
#include "pto/comm/async_common/async_types.hpp"
#include "pto/pto-inst.hpp"
#include <cstddef>
#include <cstdint>

// Use CCE intrinsics to keep SDK SIMT atomic declarations out of the public headers.
#if defined(PTO_NPU_ARCH_A5) && !defined(__DAV_CUBE__) && defined(__CCE_AICORE_SUPPORT_SIMT__)
#define PTO_SDMA_SIMT_SQE 1
#else
#define PTO_SDMA_SIMT_SQE 0
#endif

namespace pto {
namespace comm {
namespace sdma {
namespace detail {

static_assert(kSdmaEventSlotCount > 0, "SDMA_EVENT_SLOT_COUNT must be >= 1");

using UbTmpBuf = TmpBuffer;
constexpr uint32_t kPostDoneStrideBytes = 64U;
constexpr uint64_t kSdmaInt32AtomicAddOpcode = 0x21U;
constexpr uint32_t kPostPollLimit = 100000U;
constexpr uint32_t kSdmaHandleQueueBits = 6U;
constexpr uint32_t kSdmaHandlePostIdBits = 64U - kSdmaHandleQueueBits;
constexpr uint64_t kSdmaHandlePostIdMask = (1ULL << kSdmaHandlePostIdBits) - 1ULL;

PTO_INTERNAL uint32_t ResolveSdmaChannelCount(__gm__ uint8_t* workspace)
{
    if (workspace == nullptr) {
        return 0U;
    }
#if defined(PTO_NPU_ARCH_A5)
    const uint32_t count = ld_dev(reinterpret_cast<__gm__ uint32_t*>(workspace + kSdmaTotalQueueNumOffset), 0);
    if (count != 0U && count <= kSdmaA5MaxChannels) {
        return count;
    }
    if (count != 0U) {
        return 0U;
    }
#endif
    return kSdmaMaxChannelGroups;
}

PTO_INTERNAL uint32_t GetSdmaContextBytes(uint32_t channelCount)
{
    return channelCount > kSdmaLegacyContextChannelLimit ? kSdmaA5ContextWorkspaceBytes : kSdmaContextWorkspaceBytes;
}

PTO_INTERNAL uint64_t QueueCountToMask(uint32_t queueCount)
{
    return queueCount == 0U ? 0ULL : (1ULL << queueCount) - 1ULL;
}

PTO_INTERNAL bool EncodeSdmaEventHandle(uint64_t postId, uint32_t queueCount, uint64_t& handle)
{
    if (postId == 0ULL || postId > kSdmaHandlePostIdMask || queueCount == 0U || queueCount > kSdmaMaxQueuesPerSession) {
        handle = 0ULL;
        return false;
    }
    handle = (static_cast<uint64_t>(queueCount) << kSdmaHandlePostIdBits) | postId;
    return true;
}

PTO_INTERNAL bool DecodeSdmaEventHandle(uint64_t handle, uint64_t& postId, uint32_t& queueCount)
{
    postId = handle & kSdmaHandlePostIdMask;
    queueCount = static_cast<uint32_t>(handle >> kSdmaHandlePostIdBits);
    if (postId == 0ULL || queueCount == 0U || queueCount > kSdmaMaxQueuesPerSession) {
        postId = 0ULL;
        queueCount = 0U;
        return false;
    }
    return true;
}

// The committed post counter persisted in GM carries the writing session's final queue prefix in the
// same high bits the event handle uses, which postId never reaches. A session rebuilt on the same
// workspace needs that prefix: the flag payload slots it inherits were written by posts whose queue
// prefix is recorded nowhere else, and a per-queue record sitting below a slot's post id is
// indistinguishable from an SQE still in flight.
PTO_INTERNAL uint64_t EncodeCommittedPostId(uint64_t postId, uint32_t queueCount)
{
    return (static_cast<uint64_t>(queueCount) << kSdmaHandlePostIdBits) | postId;
}

// Returns whether the word carries a prefix this encoding wrote. Every persisted prefix is at least
// one, so a zero or out-of-range prefix marks a word that belongs to something else: a workspace
// written before this encoding existed, or a region a differently shaped session aliased onto this
// address. The post id is still resumed from such a word -- restarting it would hand two tasks the
// same id -- but queueNum is substituted for the prefix, which is the conservative wait the code
// used before any prefix was persisted.
PTO_INTERNAL bool DecodeCommittedPostId(uint64_t word, uint32_t queueNum, uint64_t& postId, uint32_t& queueCount)
{
    postId = word & kSdmaHandlePostIdMask;
    queueCount = static_cast<uint32_t>(word >> kSdmaHandlePostIdBits);
    if (queueCount == 0U || queueCount > queueNum) {
        queueCount = queueNum;
        return false;
    }
    return true;
}

PTO_INTERNAL bool MakeSdmaTmpLocal(__ubuf__ uint8_t* addr, uint32_t size, UbTmpBuf& tmpBuf)
{
    if (addr == nullptr || size < sizeof(uint64_t)) {
        return false;
    }
    tmpBuf.addr = addr;
    tmpBuf.size = size;
    return true;
}

PTO_INTERNAL bool IsValidTmpBuffer(const UbTmpBuf& tmpBuf)
{
    return tmpBuf.addr != nullptr && tmpBuf.size >= sizeof(uint64_t);
}

template <typename ScratchTile>
PTO_INTERNAL bool MakeTmpBufferFromTile(ScratchTile& scratchTile, UbTmpBuf& tmpBuf)
{
    static_assert(is_tile_data_v<ScratchTile>, "scratchTile must be a pto::Tile type");
    static_assert(ScratchTile::Loc == TileType::Vec, "scratchTile must be in Vec(UB) memory");
    tmpBuf.addr = reinterpret_cast<__ubuf__ uint8_t*>(scratchTile.data());
    tmpBuf.size = static_cast<uint32_t>(ScratchTile::Numel * sizeof(typename ScratchTile::DType));
    return IsValidTmpBuffer(tmpBuf);
}

template <typename T>
PTO_INTERNAL void SetValue(__gm__ uint8_t* addr, UbTmpBuf& tmpBuf, uint32_t syncId, T x)
{
    __ubuf__ T* ubPtr = reinterpret_cast<__ubuf__ T*>(tmpBuf.addr);
    *ubPtr = x;
    pipe_barrier(PIPE_ALL);

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint32_t*>(addr), reinterpret_cast<__ubuf__ uint32_t*>(ubPtr), 0, 1,
        static_cast<uint32_t>(sizeof(T)), 0, 0, 0);
#else
    copy_ubuf_to_gm_align_b32(
        (__gm__ void*)addr, (__ubuf__ void*)ubPtr, 0, 1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0);
#endif
    set_flag(PIPE_MTE3, PIPE_S, syncId);
    wait_flag(PIPE_MTE3, PIPE_S, syncId);
}

template <typename T>
PTO_INTERNAL T GetValue(__gm__ uint8_t* addr, UbTmpBuf& tmpBuf)
{
    __ubuf__ T* ubPtr = reinterpret_cast<__ubuf__ T*>(tmpBuf.addr);

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    copy_gm_to_ubuf_align_v2(
        reinterpret_cast<__ubuf__ uint32_t*>(ubPtr), reinterpret_cast<__gm__ uint32_t*>(addr), 0, 1,
        static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0, 0, 0);
#else
    copy_gm_to_ubuf_align_b32(
        (__ubuf__ void*)ubPtr, (__gm__ void*)addr, 0, 1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0, 0);
#endif
    pipe_barrier(PIPE_ALL);

    return *ubPtr;
}

#if PTO_SDMA_SIMT_SQE
// One lane writes one 64-byte SQE as two 32-byte stores. A fixed grid of at most
// 32 warps covers every post in a single launch; extra SQEs stride across lanes.
constexpr uint32_t kSdmaSimtSqeWordCount = 8U;
constexpr uint32_t kSdmaSimtWarpSize = 32U;
constexpr uint32_t kSdmaSimtMaxWarps = 32U;

#define PTO_SDMA_SIMT_SQE_WORD(wordLane, streamId, taskId, opcode, length, srcAddr, dstAddr)                    \
    ((wordLane) == 0U ? ((static_cast<uint64_t>(RT_STARS_SQE_TYPE_SDMA) & 0x3FULL) | (1ULL << 11) |             \
                         ((static_cast<uint64_t>(streamId) & 0xFFFFULL) << 32) |                                \
                         ((static_cast<uint64_t>(taskId) & 0xFFFFULL) << 48)) :                                 \
     (wordLane) == 1U ? ((static_cast<uint64_t>(K_CREDIT_TIME_DEFAULT) & 0xFFULL) << 48) :                      \
     (wordLane) == 2U ? ((static_cast<uint64_t>(opcode) & 0xFFULL) | (1ULL << 8) | (1ULL << 9) | (1ULL << 10) | \
                         (1ULL << 11)) :                                                                        \
     (wordLane) == 4U ? (srcAddr) :                                                                             \
     (wordLane) == 5U ? (dstAddr) :                                                                             \
     (wordLane) == 6U ? static_cast<uint64_t>(length) :                                                         \
                        0ULL)

__simt_callee__ AICORE PTO_INLINE uint64_t SdmaSimtSqeWord(
    uint32_t wordLane, uint32_t streamId, uint32_t taskId, uint32_t opcode, uint32_t length, uint64_t srcAddr,
    uint64_t dstAddr)
{
    return PTO_SDMA_SIMT_SQE_WORD(wordLane, streamId, taskId, opcode, length, srcAddr, dstAddr);
}

PTO_INTERNAL uint64_t SdmaScalarSqeWord(
    uint32_t wordLane, uint32_t streamId, uint32_t taskId, uint32_t opcode, uint32_t length, uint64_t srcAddr,
    uint64_t dstAddr)
{
    return PTO_SDMA_SIMT_SQE_WORD(wordLane, streamId, taskId, opcode, length, srcAddr, dstAddr);
}

#undef PTO_SDMA_SIMT_SQE_WORD

__simt_callee__ AICORE PTO_INLINE void SdmaSimtStoreOneSqe(
    __gm__ uint64_t* sqeWords, uint32_t streamId, uint32_t taskId, uint32_t opcode, uint32_t length, uint64_t srcAddr,
    uint64_t dstAddr)
{
#pragma unroll
    for (uint32_t word = 0U; word < kSdmaSimtSqeWordCount; ++word) {
        const uint64_t value = SdmaSimtSqeWord(word, streamId, taskId, opcode, length, srcAddr, dstAddr);
        __stg<ST_L2CacheType::L2_CACHE_HINT_NORMAL_FV, L1CacheType::NON_CACHEABLE>(sqeWords + word, value);
    }
}

// One launch writes every data SQE. Lanes stride when iterNum exceeds the grid.
AICORE __simt_vf__ LAUNCH_BOUND(1024) PTO_INLINE void SdmaSimtStoreDataSqesKernel(
    __gm__ BatchWriteChannelInfo* channels, __gm__ uint8_t* sendBase, __gm__ uint8_t* recvBase,
    __ubuf__ uint32_t* packedTailHead, uint64_t sqBase, uint32_t streamId, uint32_t depth, uint32_t depthMask,
    uint32_t tail0, uint32_t head, uint64_t opcode, uint64_t blockBytes, uint64_t perCoreBytes, uint32_t iterNum,
    uint32_t queueNum, uint32_t totalThreads)
{
    const uint32_t tid = threadIdx.y * kSdmaSimtWarpSize + threadIdx.x;
    if (queueNum == 0U || totalThreads == 0U || iterNum == 0U) {
        return;
    }
    const uint32_t op = static_cast<uint32_t>(opcode);
    for (uint32_t sqeIndex = tid; sqeIndex < iterNum; sqeIndex += totalThreads) {
        uint32_t slotTail = tail0;
        uint32_t slotHead = head;
        uint32_t slotStream = streamId;
        uint64_t slotBase = sqBase;
        uint32_t slotDepth = depth;
        uint32_t slotMask = depthMask;
        uint32_t ordinal = sqeIndex;
        if (queueNum != 1U) {
            const uint32_t queue = sqeIndex % queueNum;
            const uint32_t packed = packedTailHead[queue];
            slotTail = packed & 0xFFFFU;
            slotHead = packed >> 16U;
            // sq_base, sq_depth and stream_id are fixed after session setup. sq_tail sits on the same
            // line and is rewritten by scalar code; this kernel does not read it.
            __gm__ BatchWriteChannelInfo* channel = channels + queue;
            slotStream = channel->stream_id;
            slotBase = channel->sq_base;
            slotDepth = channel->sq_depth;
            slotMask = 0U;
            ordinal = sqeIndex / queueNum;
        }
        if (slotDepth == 0U || slotBase == 0ULL) {
            continue;
        }
        const uint32_t sum = slotTail + ordinal;
        const uint32_t tailAtSqe = slotMask != 0U ? (sum & slotMask) : (sum % slotDepth);
        const uint32_t taskId = tailAtSqe - slotHead;
        uint32_t length = static_cast<uint32_t>(blockBytes);
        if (sqeIndex + 1U == iterNum) {
            length = static_cast<uint32_t>(perCoreBytes - static_cast<uint64_t>(sqeIndex) * blockBytes);
        }
        const uint64_t byteOffset = static_cast<uint64_t>(sqeIndex) * blockBytes;
        __gm__ uint64_t* sqeWords =
            reinterpret_cast<__gm__ uint64_t*>(slotBase) + static_cast<uint64_t>(tailAtSqe) * kSdmaSimtSqeWordCount;
        SdmaSimtStoreOneSqe(
            sqeWords, slotStream, taskId, op, length, reinterpret_cast<uint64_t>(sendBase + byteOffset),
            reinterpret_cast<uint64_t>(recvBase + byteOffset));
    }
}

// Runs once per session. A mismatch means the hand-packed words no longer match the A5 bitfields.
PTO_INTERNAL void CheckSdmaSimtSqeLayout()
{
    static_assert(sizeof(BatchWriteItem) == kSdmaSimtSqeWordCount * sizeof(uint64_t), "SDMA SQE must be 64 bytes");
    BatchWriteItem sample{};
    sample.type = static_cast<uint8_t>(RT_STARS_SQE_TYPE_SDMA);
    sample.wrCqe = 1;
    sample.rtStreamId = 0x1234U;
    sample.taskId = 0x00ABU;
    sample.kernelCredit = static_cast<uint8_t>(K_CREDIT_TIME_DEFAULT);
    sample.opcode = 0x21U;
    sample.sssv = 1U;
    sample.dssv = 1U;
    sample.sns = 1U;
    sample.dns = 1U;
    sample.lengthMove = 0x1000U;
    sample.srcAddrLow = 0x11111111U;
    sample.srcAddrHigh = 0x22222222U;
    sample.dstAddrLow = 0x33333333U;
    sample.dstAddrHigh = 0x44444444U;
    const uint64_t* sampleWords = reinterpret_cast<const uint64_t*>(&sample);
    const uint64_t sampleSrc = 0x2222222211111111ULL;
    const uint64_t sampleDst = 0x4444444433333333ULL;
    for (uint32_t word = 0U; word < kSdmaSimtSqeWordCount; ++word) {
        if (sampleWords[word] != SdmaScalarSqeWord(word, 0x1234U, 0x00ABU, 0x21U, 0x1000U, sampleSrc, sampleDst)) {
            trap();
        }
    }
}

PTO_INTERNAL void LaunchSdmaDataSqesSimt(
    __gm__ BatchWriteChannelInfo* channels, __gm__ uint8_t* recvBuffer, __gm__ uint8_t* sendBuffer, uint64_t opcode,
    const SdmaConfig& config, __ubuf__ uint32_t* packedTailHead, uint64_t sqBase, uint32_t streamId, uint32_t depth,
    uint32_t depthMask, uint32_t tail0, uint32_t head, uint32_t syncId)
{
    uint32_t warps = (config.iter_num + kSdmaSimtWarpSize - 1U) / kSdmaSimtWarpSize;
    if (warps < 1U) {
        warps = 1U;
    }
    if (warps > kSdmaSimtMaxWarps) {
        warps = kSdmaSimtMaxWarps;
    }
    const uint32_t totalThreads = warps * kSdmaSimtWarpSize;
    __gm__ uint8_t* sendBase = sendBuffer + config.comm_block_offset;
    __gm__ uint8_t* recvBase = recvBuffer + config.comm_block_offset;
    cce::async_invoke<SdmaSimtStoreDataSqesKernel>(
        cce::dim3{kSdmaSimtWarpSize, warps}, channels, sendBase, recvBase, packedTailHead, sqBase, streamId, depth,
        depthMask, tail0, head, opcode, config.block_bytes, config.per_core_bytes, config.iter_num, config.queue_num,
        totalThreads);
    // PIPE_V->PIPE_S does not alias the MTE3->PIPE_S doorbell that reuses syncId.
    set_flag(PIPE_V, PIPE_S, syncId);
    wait_flag(PIPE_V, PIPE_S, syncId);
}

// Returns false when the SIMT path cannot represent this post. The caller then writes SQEs in scalar code.
PTO_INTERNAL bool StoreSdmaDataSqesSimt(
    __gm__ BatchWriteChannelInfo* channels, __gm__ uint8_t* recvBuffer, __gm__ uint8_t* sendBuffer, uint64_t opcode,
    const SdmaConfig& config, const uint32_t* sqTail, const uint32_t* sqHead, UbTmpBuf& tmpBuf, uint32_t syncId)
{
    if (config.iter_num == 0U || config.queue_num == 0U || config.queue_num > kSdmaMaxQueuesPerSession) {
        return false;
    }
    const bool singleQueue = config.queue_num == 1U;
    if (!singleQueue &&
        (tmpBuf.addr == nullptr || tmpBuf.size < config.queue_num * static_cast<uint32_t>(sizeof(uint32_t)))) {
        return false;
    }

    uint64_t sqBase = 0ULL;
    uint32_t streamId = 0U;
    uint32_t depth = 0U;
    uint32_t depthMask = 0U;
    uint32_t tail0 = 0U;
    uint32_t head = 0U;
    __ubuf__ uint32_t* packedTailHead = nullptr;
    if (singleQueue) {
        if (sqTail[0] > 0xFFFFU || sqHead[0] > 0xFFFFU || channels[0].sq_depth == 0U || channels[0].sq_base == 0ULL) {
            return false;
        }
        sqBase = channels[0].sq_base;
        streamId = channels[0].stream_id;
        depth = channels[0].sq_depth;
        tail0 = sqTail[0];
        head = sqHead[0];
        if ((depth & (depth - 1U)) == 0U) {
            depthMask = depth - 1U;
        }
    } else {
        packedTailHead = reinterpret_cast<__ubuf__ uint32_t*>(tmpBuf.addr);
        for (uint32_t queue = 0U; queue < config.queue_num; ++queue) {
            if (sqTail[queue] > 0xFFFFU || sqHead[queue] > 0xFFFFU || channels[queue].sq_depth == 0U) {
                return false;
            }
            packedTailHead[queue] = sqTail[queue] | (sqHead[queue] << 16U);
        }
        pipe_barrier(PIPE_ALL);
    }

    LaunchSdmaDataSqesSimt(
        channels, recvBuffer, sendBuffer, opcode, config, packedTailHead, sqBase, streamId, depth, depthMask, tail0,
        head, syncId);
    return true;
}
#endif

PTO_INTERNAL void FillSdmaMemcpySqeAddresses(__gm__ BatchWriteItem* sqe, __gm__ uint8_t* src, __gm__ uint8_t* dst)
{
    uint64_t src_addr = reinterpret_cast<uint64_t>(src);
    uint64_t dst_addr = reinterpret_cast<uint64_t>(dst);

    sqe->srcAddrLow = static_cast<uint32_t>(src_addr & 0xFFFFFFFFULL);
    sqe->srcAddrHigh = static_cast<uint32_t>((src_addr >> 32U) & 0xFFFFFFFFULL);
    sqe->dstAddrLow = static_cast<uint32_t>(dst_addr & 0xFFFFFFFFULL);
    sqe->dstAddrHigh = static_cast<uint32_t>((dst_addr >> 32U) & 0xFFFFFFFFULL);
}

PTO_INTERNAL void AddOneMemcpySqe(
    __gm__ BatchWriteChannelInfo* channelInfo, __gm__ uint8_t* src, __gm__ uint8_t* dst, uint64_t opcode,
    uint32_t length, uint32_t sqTail, uint32_t taskId)
{
    __gm__ BatchWriteItem* sqe = (__gm__ BatchWriteItem*)(channelInfo->sq_base);
    sqe += (sqTail % channelInfo->sq_depth);

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6)
    sqe->type = RT_STARS_SQE_TYPE_SDMA;
    sqe->wrCqe = 1;
    sqe->numBlocks = 0;
    sqe->rtStreamId = channelInfo->stream_id;
    sqe->taskId = taskId;
    sqe->kernelCredit = K_CREDIT_TIME_DEFAULT;
    sqe->opcode = static_cast<uint32_t>(opcode);
    sqe->sssv = 1U;
    sqe->dssv = 1U;
    sqe->sns = 1U;
    sqe->dns = 1U;
    sqe->lengthMove = length;

    FillSdmaMemcpySqeAddresses(sqe, src, dst);
#else
    sqe->type = RT_STARS_SQE_TYPE_SDMA;
    sqe->blockDim = 0;
    sqe->rtStreamId = channelInfo->stream_id;
    sqe->taskId = taskId;
    sqe->kernel_credit = K_CREDIT_TIME_DEFAULT;
    sqe->ptr_mode = 0;
    sqe->opcode = static_cast<uint32_t>(opcode);
    sqe->ie2 = 0;
    sqe->sssv = 1U;
    sqe->dssv = 1U;
    sqe->sns = 1U;
    sqe->dns = 1U;
    sqe->qos = 6;
    sqe->partid = 0U;
    sqe->mpam = 0;
    sqe->length = length;

    FillSdmaMemcpySqeAddresses(sqe, src, dst);
    sqe->linkType = static_cast<uint8_t>(255U);
#endif
}

PTO_INTERNAL bool BuildTransferConfig(const SdmaBaseConfig& baseConfig, uint64_t messageLen, SdmaConfig& config)
{
    if (baseConfig.queue_num == 0 || baseConfig.block_bytes == 0 || baseConfig.block_bytes > UINT32_MAX) {
        return false;
    }
    config.queue_num = baseConfig.queue_num;
    config.block_bytes = baseConfig.block_bytes;
    config.comm_block_offset = baseConfig.comm_block_offset;
    config.per_core_bytes = messageLen;
    const uint64_t iterNum =
        config.per_core_bytes / config.block_bytes + (config.per_core_bytes % config.block_bytes == 0U ? 0U : 1U);
    if (iterNum > UINT32_MAX) {
        return false;
    }
    config.iter_num = static_cast<uint32_t>(iterNum);
    return true;
}

PTO_INTERNAL void PrepareWorkspace(
    __gm__ uint8_t* workspace, const SdmaConfig& config, WorkspaceLayout& layout, uint32_t channelGroupIdx,
    uint32_t channelCount)
{
    const uint64_t perCoreRecvSize = static_cast<uint64_t>(config.queue_num) * kSdmaFlagLength;
    const uint64_t perGroupSendSize = static_cast<uint64_t>(config.queue_num) * kSdmaMinTransferBytes;

    // Event workspace layout:
    // [send staging: channelCount * 64B — one slot per queue]
    // [recv records: channelGroupIdx * (queue_num * kSdmaFlagLength)]
    __gm__ uint8_t* recvBase = workspace + channelCount * kSdmaMinTransferBytes;
    __gm__ uint8_t* myRecv = recvBase + static_cast<uint64_t>(channelGroupIdx) * perCoreRecvSize;

    layout.send_workspace = workspace + static_cast<uint64_t>(channelGroupIdx) * perGroupSendSize;
    layout.recv_workspace = myRecv;
}

PTO_INTERNAL __gm__ uint8_t* GetPostDoneRecordAddr(__gm__ uint8_t* postDoneBase, uint32_t queue)
{
    return postDoneBase + static_cast<uint64_t>(queue) * kPostDoneStrideBytes;
}

// Records occupy only the first kPostDoneStrideBytes of each queue's kSdmaFlagLength region, so the
// tail of the region past the last queue holds the committed post counter. A session rebuild must
// resume from it: restarting at zero hands two adjacent tasks the same postId and skips the
// flag-slot reuse check that reads this value. queueNum is part of this workspace layout; callers
// must keep it fixed for a given workspace and channel group for the lifetime of that workspace.
PTO_INTERNAL __gm__ uint8_t* GetNextPostIdAddr(__gm__ uint8_t* postDoneBase, uint32_t queueNum)
{
    return postDoneBase + static_cast<uint64_t>(queueNum) * kPostDoneStrideBytes;
}

PTO_INTERNAL __gm__ uint8_t* GetFlagPayloadAddr(__gm__ uint8_t* flagPayloadBase, uint64_t postId)
{
    return flagPayloadBase + (postId % kSdmaFlagPayloadDepth) * kSdmaPostIdFlagBytes;
}

PTO_INTERNAL __gm__ uint8_t* GetSignalValueSlotAddr(__gm__ uint8_t* signalValueSlotsBase, uint64_t postId)
{
    return signalValueSlotsBase + (postId % kSdmaFlagPayloadDepth) * kSdmaSignalValueBytes;
}

PTO_INTERNAL __gm__ uint8_t* ResolveFlagPayloadBase(const SdmaExecContext& execCtx, uint32_t channelCount)
{
    return execCtx.contextGm + GetSdmaContextBytes(channelCount) +
           static_cast<uint64_t>(execCtx.channelGroupIdx) * kSdmaFlagPayloadBytesPerGroup;
}

PTO_INTERNAL __gm__ uint8_t* ResolveSignalValueSlotsBase(const SdmaExecContext& execCtx, uint32_t channelCount)
{
    return execCtx.contextGm + GetSdmaContextBytes(channelCount) +
           static_cast<uint64_t>(channelCount) * kSdmaFlagPayloadBytesPerGroup +
           static_cast<uint64_t>(execCtx.channelGroupIdx) * kSdmaSignalValueSlotsBytesPerGroup;
}

PTO_INTERNAL __gm__ uint8_t* ResolvePostDoneBase(const SdmaExecContext& execCtx, uint32_t channelCount)
{
    __gm__ uint8_t* workspace =
        execCtx.contextGm + sizeof(BatchWriteFlagInfo) + channelCount * sizeof(BatchWriteChannelInfo);
    SdmaConfig config{};
    config.queue_num = execCtx.baseConfig.queue_num;
    WorkspaceLayout layout{};
    PrepareWorkspace(workspace, config, layout, execCtx.channelGroupIdx, channelCount);
    return layout.recv_workspace;
}

} // namespace detail
} // namespace sdma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_SDMA_SDMA_ASYNC_DETAIL_BASIC_HPP
