/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_TYPES_HPP
#define PTO_COMM_ASYNC_URMA_TYPES_HPP

#include <cstddef>
#include <cstdint>

#if defined(__CCE_AICORE_SUPPORT_SIMT__)
#define PTO_URMA_GATHER_SIMT_AVAILABLE
#endif

namespace pto {
namespace comm {
namespace urma {

// ============================================================================
// Constants
// ============================================================================
constexpr uint64_t kUrmaCyclesPerUs = 1000ULL;
constexpr uint64_t kUrmaPollCqTimeoutUs = 10ULL * 1000ULL * 1000ULL;
constexpr uint64_t kUrmaPollCqTimeoutCycles = kUrmaPollCqTimeoutUs * kUrmaCyclesPerUs;

// Submission resource waits use one cumulative budget across lock and capacity retries.
constexpr uint64_t kUrmaSharedSubmissionTimeoutUs = 10ULL * 60ULL * 1000ULL * 1000ULL;
constexpr uint64_t kUrmaSharedSubmissionTimeoutCycles = kUrmaSharedSubmissionTimeoutUs * kUrmaCyclesPerUs;
constexpr uint32_t kUrmaPollCycleStride = 256U;
constexpr uint64_t kCacheLineSize = 64;
constexpr size_t kUrmaEidBytes = 16;

// Sizes the per-AIV jetty arrays. Kept here so a host translation unit can
// include the URMA workspace types without pulling the AICORE tile headers
// that comm_types.hpp includes.
constexpr uint32_t kUrmaMaxJettiesPerCore = 8U;

constexpr uint32_t kUrmaCompletionRecordMinCqDepth = 128U;

constexpr uint64_t kUrmaMaxWqeTransferBytes = 256ULL * 1024ULL * 1024ULL;

constexpr uint32_t kUrmaAutoAivCount = UINT32_MAX;

constexpr uint32_t kUrmaAutoJettiesPerCore = 0U;

constexpr uint32_t kUrmaMaxRowsPerPeer = 256;

constexpr uint32_t kUrmaSqeSizeBytes = 48;
constexpr uint32_t kUrmaSgeSizeBytes = 16;
constexpr uint32_t kUrmaSqeRmtEidLOffset = 16;
constexpr uint32_t kUrmaSqeRmtEidHOffset = 24;
constexpr uint32_t kUrmaSqeRmtAddrLOffset = 40;
constexpr uint32_t kUrmaSqeRmtAddrHOffset = 44;

constexpr uint32_t kUrmaNotifyResourceCachelineBytes = 64U;
constexpr uint32_t kUrmaMaxSgesPerSqe = 12U;

constexpr uint32_t kUrmaWqebbShift = 6U;
constexpr uint32_t kUrmaWqebbSizeBytes = 1U << kUrmaWqebbShift;
constexpr uint32_t kUrmaWordsPerWqebb = kUrmaWqebbSizeBytes / sizeof(uint64_t);
constexpr uint32_t kUrmaCqeSizeBytes = 64U;
constexpr uint32_t kUrmaMaxSyncId = 7U;
constexpr uint32_t kUrmaHandleRankShift = 32U;
constexpr uint32_t kUrmaNonZeroHandleTarget = 1U;
constexpr uint32_t kUrmaCqDoorbellMask = 0xFFFFFFU;
constexpr uint32_t kUrmaMaxCqeShiftBits = 62U;
constexpr uint32_t kUrmaNotifySetBbCount = 1U;
constexpr uint32_t kUrmaNotifyFaaBbCount = 2U;
constexpr uint32_t kUrmaClosingNopBbCount = 1U;
constexpr uint32_t kUrmaMinDeferBatchSize = 2U;
constexpr uint32_t kUrmaMinCommunicatorRanks = 2U;

// Bounds for one single-address SIMT wave.
constexpr uint32_t kUrmaGatherSimtWarpSize = 32U;
constexpr uint32_t kUrmaGatherSimtWarps = 32U;
constexpr uint32_t kUrmaGatherSimtMaxThreads = kUrmaGatherSimtWarpSize * kUrmaGatherSimtWarps;

constexpr uint32_t kUrmaGatherSimtMaxSlotBbs =
    (kUrmaSqeSizeBytes + kUrmaMaxSgesPerSqe * kUrmaSgeSizeBytes + kUrmaWqebbSizeBytes - 1U) / kUrmaWqebbSizeBytes;
static_assert(
    kUrmaGatherSimtMaxSlotBbs * kUrmaWordsPerWqebb <= kUrmaGatherSimtWarpSize,
    "A fixed SQE slot must fit one 64-bit word per lane of a single warp");

constexpr size_t kUrmaGatherAlignment = 16U;
struct UrmaNotifyResourceRegion {
    int32_t faaResult;
    uint8_t reserved[kUrmaNotifyResourceCachelineBytes - sizeof(faaResult)];
};

static_assert(
    sizeof(UrmaNotifyResourceRegion) == kUrmaNotifyResourceCachelineBytes,
    "URMA notify resource region layout mismatch");
static_assert(alignof(UrmaNotifyResourceRegion) == alignof(uint32_t), "URMA notify resource region alignment mismatch");

// ============================================================================
// UrmaOpcode — URMA operation codes (binary-compatible with hcomm UB ABI)
// ============================================================================
enum class UrmaOpcode : uint32_t {
    SEND = 0,
    SEND_WITH_IMM,
    SEND_WITH_INV,
    WRITE,
    WRITE_WITH_IMM,
    WRITE_WITH_NOTIFY,
    READ,
    CAS,
    ATOMIC_SWAP,
    ATOMIC_STORE,
    ATOMIC_LOAD,
    FAA = 0xb,
    NOP = 0x11
};

// ============================================================================
// UrmaLayout — how the SQ/CQ context table is indexed
//
// PER_PEER:    one private run of jettiesPerCore queues per AIV on every peer.
//              Queue aiv * jettiesPerCore + slot reaches only that peer. The
//              runs are created at init, so a block never shares a WQ. A ctx
//              row is (peer, queue).
// SHARED_POOL: a pool of jetties, each reaching every peer. Peer and queue are
//              chosen independently, so a ctx row is a jetty. The pool is
//              carved into one exclusive run per AIV. The default run contains
//              one queue; an explicit jettiesPerCore > 1 gives each AIV more
//              queue slots. Host-side weighted placement distributes all queue
//              instances over the available rails. Device code rotates only
//              within the current AIV's run.
// ============================================================================
enum class UrmaLayout : uint32_t { PER_PEER = 0, SHARED_POOL = 1 };

// ============================================================================
// UrmaInfo — device-side workspace root
// ============================================================================
struct UrmaInfo {
    uint32_t rowsPerPeer; // SQ/CQ ctx rows occupied per peer; >= 1
    uint32_t rankCount;
    uint64_t sqPtr;
    uint64_t rqPtr;
    uint64_t scqPtr;
    uint64_t rcqPtr;
    uint64_t memPtr;
    uint64_t notifyPoolPtr;
    UrmaLayout layout;
    uint32_t jettyCount;
    uint32_t jettiesPerCore;
    uint64_t gatherRuntimeBase;
    uint32_t gatherRuntimeStride;
    // Preserve the workspace ABI offsets of the queue capacity and MR fields.
    alignas(uint64_t) uint32_t gatherQueueStageCapacity;
    uint64_t localMrBase;
    uint64_t localMrLength;
    // Zero keeps the private-JFC path. One workspace owns one shared JFC state.
    uint64_t sharedJfcStateAddress;
};

enum class UrmaQueueState : uint8_t {
    Clean = 0,
    OpenNoCqePrefix = 1,
    FinalQueued = 2,
};

struct alignas(kUrmaGatherAlignment) UrmaAivRuntimeHeader {
    uint32_t queueStageCapacity;
    uint32_t publishedNoCqeQueueCount;
    uint32_t activeEpoch; // Monotonic. 0 means no session has claimed this runtime.
    uint32_t reserved[5];
};
static_assert(sizeof(UrmaAivRuntimeHeader) == 32U, "URMA runtime header must be 32 bytes");

struct alignas(kUrmaGatherAlignment) UrmaQueueStage {
    uint32_t publishedBbSequence;
    uint32_t nextBbSequence;
    uint32_t publishedCqeSequence;
    uint32_t nextCqeSequence;
    uint32_t unpublishedEpoch;    // Valid only while it equals the owning session's epoch.
    uint32_t batchOperationCount; // Stored in the first stage of the physical queue group.
    uint32_t lastPeer;
    UrmaQueueState state;
    uint8_t initialized;
    uint8_t unpublishedTailNoCqe; // 1 while this session's unpublished tail on this queue carries no CQE.
    uint8_t unpublishedFinalTail; // 1 while this session's unpublished tail was closed under Final policy.
};
static_assert(sizeof(UrmaQueueStage) == 32U, "URMA queue stage layout mismatch");

struct alignas(kUrmaGatherAlignment) UrmaGatherQueueSubmission {
    uint32_t peer;
    uint16_t jettyIndex;
    uint16_t stageIndex;
    uint32_t nextBbSequence;
    uint32_t remainingSqeCount;
    uint32_t payloadBbCount;
    uint32_t requestedCqeCount;
    uint32_t beginBbSequence;
    uint32_t endBbSequence;
    uint32_t beginCqeSequence;
    uint32_t endCqeSequence;
    uint8_t finalizeOnly;
    uint8_t reserved[3];
};
static_assert(sizeof(UrmaGatherQueueSubmission) == 48U, "URMA gather queue submission layout mismatch");

constexpr uint64_t kUrmaGatherQueueRuntimeBytes = sizeof(UrmaQueueStage) + sizeof(UrmaGatherQueueSubmission);

struct alignas(kUrmaGatherAlignment) UrmaGatherSubmissionPlan {
    uint32_t queueCount;
    uint32_t payloadSqeCount;
    uint32_t batchOperationCount;
    uint32_t completionQueueCount; // Includes previously staged queues published by this call.
};
static_assert(sizeof(UrmaGatherSubmissionPlan) == 4U * sizeof(uint32_t), "URMA gather submission plan layout mismatch");

// ============================================================================
namespace detail {
struct UrmaGatherSimtWqe {
    uint64_t remoteAddress;
    uint64_t addrs[kUrmaMaxSgesPerSqe];
    uint32_t lengths[kUrmaMaxSgesPerSqe];
    uint32_t bbSequence;
    uint16_t jetty;
    uint8_t segments;
    uint8_t flags;
};
} // namespace detail

struct alignas(uint64_t) UrmaGatherSimtScratch {
    static constexpr uint32_t kMinBytes = 1024U;
    uint8_t bytes[kMinBytes];
};

// ============================================================================
// UrmaMemInfo — per-peer memory authentication info
// ============================================================================
struct UrmaMemInfo {
    uint64_t addr;
    uint64_t eidAddr;
    uint64_t len;
    uint32_t tpn;
    uint32_t tid;
    uint32_t rmtTokenValue;
    uint32_t localTokenId;
    uint32_t notifyTokenId;
    uint8_t tokenValueValid;
    uint8_t rmtJettyType;
    uint8_t targetHint;
    uint8_t reserved;
};

// ============================================================================
// UrmaDbMode — doorbell mode for URMA queues
// ============================================================================
enum class UrmaDbMode : int32_t { INVALID_DB = -1, HW_DB = 0, SW_DB };

// ============================================================================
// UrmaWQCtx — send/receive work queue context
// ============================================================================
struct UrmaWQCtx {
    uint64_t bufAddr;
    uint64_t headAddr;
    uint64_t tailAddr;
    uint64_t dbAddr;
    uint32_t wqn;
    uint32_t wqeShiftSize;
    uint32_t depth;
    UrmaDbMode dbMode;
    uint32_t publishedNoCqePeer; // Saved while the shared SQ has an unpublished tail.
    // Cached SQ BB producer and completion cursors. Only external polling
    // refreshes the completion cursor from tailAddr, on the slow path.
    uint32_t bbProducer;
    uint32_t completedBb;
    // Keep the mutable CQ-accounting counter at byte 60 in each 64-byte row.
    uint32_t submittedWqeCount;
};

static_assert(sizeof(UrmaWQCtx) == 64U, "URMA WQ context layout mismatch");

// ============================================================================
// UrmaCqCtx — completion queue context
// ============================================================================
enum class UrmaCqConsumer : uint8_t { AivSelf, ExternalPoller };

struct alignas(kCacheLineSize) UrmaCqCtx {
    uint64_t bufAddr;
    uint64_t headAddr;
    uint64_t tailAddr;
    uint64_t dbAddr;
    uint32_t cqn;
    uint32_t cqeShiftSize;
    uint32_t depth;
    UrmaDbMode dbMode;
    // Cached CQE consumer cursor. The external poller publishes full 32-bit
    // SQ and CQ tails after updating the CQ doorbell, SQ tail first.
    uint32_t completedCqe;
    UrmaCqConsumer cqConsumer;
#ifdef __CPU_SIM
    bool simProgressValid;
    uint32_t simExecutedBb;
    uint32_t simProducedCqe;
#endif
};

static_assert(sizeof(UrmaCqCtx) == kCacheLineSize, "URMA CQ context layout mismatch");

constexpr uint64_t kUrmaQueueMetadataOffset = (sizeof(UrmaInfo) + kCacheLineSize - 1U) & ~(kCacheLineSize - 1U);
constexpr uint64_t kUrmaQueueMetadataRowBytes = 2U * (sizeof(UrmaWQCtx) + sizeof(UrmaCqCtx));

// Opt-in shared-JFC state. The root address is stored once in UrmaInfo;
// WQ and CQ rows retain the optimized private queue layouts.
// Sharing uses USER_CTL_NORMAL queues with absolute PI (piType == 0).
// A GM CAS lock serializes metadata, queue-prefix publication and ready
// CQ drain. No hardware or capacity wait may hold the lock. CPU/provider polling
// of the same physical CQ is forbidden. Wait/Test observe per-SQ completion
// counters and the sticky shared error; shared JFCs expose no completion records.
// The shared state owns the used/reserved CQ credits and consumer sequence.
constexpr uint32_t kUrmaSharedJfcMaxMembers = 256U;

struct alignas(kCacheLineSize) UrmaSharedJfcState {
    uint64_t infoAddress;
    uint32_t reserved;
    uint32_t error;
    uint32_t usedCqeNum;
    uint32_t consumer;
    // This entire cache line is accessed only through real atomic operations.
    alignas(kCacheLineSize) uint32_t lockWord;
};
static_assert(sizeof(UrmaSharedJfcState) == 128U, "URMA shared-JFC state layout mismatch");
static_assert(offsetof(UrmaSharedJfcState, lockWord) == 64U, "URMA shared-JFC lock must have its own cache line");

inline void SetSharedJfcStateAddress(UrmaInfo& info, uint64_t sharedJfcStateAddress)
{
    info.sharedJfcStateAddress = sharedJfcStateAddress;
}

// Independent producer requirements for the WQ BB ring and CQE ring.
// The producer sequences already include any software-staged entries.
struct UrmaQueueCapacityRequest {
    uint32_t bbProducerSequence;
    uint32_t cqeProducerSequence;
    uint32_t requiredBbCount;
    uint32_t requiredCqeCount;
};

// ============================================================================
// UrmaSqeCtx — 48-byte SQE (ABI-compatible with hcomm UB JFS WQE layout)
// ============================================================================
struct UrmaSqeCtx {
    /* byte 0 - 4 */
    uint32_t sqeBbIdx : 16;
    uint32_t flag : 8;
    uint32_t rsv0 : 3;
    uint32_t nf : 1;
    uint32_t tokenEn : 1;
    uint32_t rmtJettyType : 2;
    uint32_t owner : 1;
    /* byte 4 - 8 */
    uint32_t targetHint : 8;
    uint32_t opcode : 8;
    uint32_t rsv1 : 6;
    uint32_t inlineMsgLen : 10;
    /* byte 8 - 12 */
    uint32_t tpId : 24;
    uint32_t sgeNum : 8;
    /* byte 12 - 16 */
    uint32_t rmtJettyOrSegId : 20;
    uint32_t rsv2 : 12;
    /* byte 16 - 32 */
    uint64_t rmtEidL;
    uint64_t rmtEidH;
    /* byte 32 - 36 */
    uint32_t rmtTokenValue;
    /* byte 36 - 40 */
    uint32_t udfType : 8;
    uint32_t reduceDataType : 4;
    uint32_t reduceOpcode : 4;
    uint32_t rsv3 : 16;
    /* byte 40 - 48 */
    uint32_t rmtAddrLOrTokenId;
    uint32_t rmtAddrHOrTokenValue;
};

// ============================================================================
// UrmaSgeCtx — scatter-gather entry
// ============================================================================
struct UrmaSgeCtx {
    uint32_t len;
    uint32_t tokenId;
    uint64_t va;
};

// ============================================================================
// UrmaJfcCqeCtx — 64-byte CQE (ABI-compatible with hcomm UB JFC CQE layout)
// ============================================================================
struct UrmaJfcCqeCtx {
    /* DW0 */
    uint32_t sR : 1;
    uint32_t isJetty : 1;
    uint32_t owner : 1;
    uint32_t inlineEn : 1;
    uint32_t opcode : 3;
    uint32_t fd : 1;
    uint32_t rsv : 8;
    uint32_t substatus : 8;
    uint32_t status : 8;
    /* DW1 */
    uint32_t entryIdx : 16;
    uint32_t localNumL : 16;
    /* DW2 */
    uint32_t localNumH : 4;
    uint32_t rmtIdx : 20;
    uint32_t rsv1 : 8;
    /* DW3 */
    uint32_t tpn : 24;
    uint32_t rsv2 : 8;
    /* DW4 */
    uint32_t byteCnt;
    /* DW5 ~ DW6 */
    uint32_t userDataL;
    uint32_t userDataH;
    /* DW7 ~ DW10 */
    uint32_t rmtEid[4];
    /* DW11 ~ DW12 */
    uint32_t dataL;
    uint32_t dataH;
    /* DW13 ~ DW15 */
    uint32_t inlineData[3];
};

} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_TYPES_HPP
