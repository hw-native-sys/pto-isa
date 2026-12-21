/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_ASYNC_TYPES_HPP
#define PTO_COMM_ASYNC_ASYNC_TYPES_HPP

#include <cstdint>
#include <climits>
#include "pto/comm/async_common/sdma_constants.hpp"
#include "pto/comm/comm_types.hpp"

namespace pto {
namespace comm {

namespace urma {

// Controls completion generation for URMA Gather/contiguous TPUT_ASYNC and contiguous TGET_ASYNC.
enum class UrmaCqePolicy : uint8_t {
    NoCqe = 0,
    OneCqe = 1,
    Final = 2,
};

} // namespace urma

struct GatherSegment {
    __gm__ const uint8_t* addr;
    uint32_t length;
};

namespace sdma {

// ============================================================================
// Public SDMA constants (used by kernel code for buffer sizing, etc.)
// ============================================================================
constexpr uint32_t kSdmaFlagLength = 128U;
constexpr uint32_t kUbAlignSize = 256U;
constexpr uint32_t kSdmaEventRecordBytes = 16U;
constexpr uint32_t kSdmaEventSlotCount = kSdmaFlagLength / kSdmaEventRecordBytes;
constexpr uint32_t SDMA_FLAG_LENGTH = kSdmaFlagLength;
constexpr uint32_t UB_ALIGN_SIZE = kUbAlignSize;
constexpr uint32_t SDMA_EVENT_RECORD_BYTES = kSdmaEventRecordBytes;
constexpr uint32_t SDMA_EVENT_SLOT_COUNT = kSdmaEventSlotCount;

// ============================================================================
// SdmaBaseConfig: static transfer parameters supplied by caller context.
// ============================================================================
struct SdmaBaseConfig {
    uint64_t block_bytes;       // Block size per SQE
    uint64_t comm_block_offset; // Transfer offset for this operation
    uint32_t queue_num;         // Number of queues per core
};
using sdma_base_config_t = SdmaBaseConfig;

// ============================================================================
// Context types for SDMA async operations
// ============================================================================
struct TmpBuffer {
    __ubuf__ uint8_t* addr;
    uint32_t size;
};

struct SdmaExecContext {
    __gm__ uint8_t* contextGm;
    TmpBuffer tmpBuf;
    uint32_t syncId;
    uint32_t channelGroupIdx;
    SdmaBaseConfig baseConfig;
};

struct SdmaEventContext {
    TmpBuffer tmpBuf;
    uint32_t syncId;
};

namespace detail {

struct SdmaRuntimeContext {
    uint64_t nextPostId;
    // Single completion watermark: every queue in the confirmedQueueCount prefix is known to have
    // retired all posts up to confirmedPostId. A narrower observation leaves it untouched, which
    // only costs an extra GM poll.
    uint64_t confirmedPostId;
    uint8_t confirmedQueueCount;
    // Widest queue prefix a flag payload slot reuse may have to wait on. Slots are reused in postId
    // order, so this bounds the queues an old slot's flag could still be in flight on. A session
    // resumed on an existing workspace seeds it from the prefix its predecessor committed, because
    // the slots it inherits were fenced by that session rather than by this one.
    uint8_t lastPostQueueCount;
    // Explicit stand-in for the padding the compiler would otherwise insert before
    // usedQueueCount. Keeping it named means the layout is stated rather than implied.
    uint8_t resv[2];
    // Cumulative queue prefix used by this session. Every Post fences these queues. A resumed session
    // starts from its predecessor's final prefix rather than zero, which keeps the prefix monotonic
    // across every session that shares one workspace. It is persisted alongside nextPostId.
    uint32_t usedQueueCount;
    // Data SQEs staged by TPUT_ASYNC(DEFER) but not published yet.
    uint32_t batchStagedDataSqeCount;
    // Successful non-empty TPUT_ASYNC calls in the current physical batch.
    uint32_t batchStagedOperationCount;
    __gm__ uint8_t* postDoneBase;
};

} // namespace detail

// ============================================================================
// SdmaSession: bundles ExecContext + EventContext for convenient async usage.
// ============================================================================
struct SdmaSession {
    SdmaExecContext execCtx{};
    SdmaEventContext eventCtx{};
    mutable detail::SdmaRuntimeContext runtimeCtx{};
    uint8_t valid{0};
    uint8_t resv[7]{};
};

constexpr uint32_t kAutoChannelGroupIdx = UINT32_MAX;
constexpr uint64_t kDefaultSdmaBlockBytes = 1024 * 1024;

// Session configuration only the SDMA backend reads. Fields shared with another
// engine stay in AsyncSession itself.
//
// No default member initializers here, nor in the URMA and RDMA counterparts below: they are union
// alternatives, and assigning to an alternative only begins its lifetime when its type is trivially
// default constructible. A default member initializer would make the implicit default constructor
// non-trivial and turn every engine switch into undefined behaviour. The defaults these used to
// carry live in the builder signatures, which are their only writers anyway.
struct SdmaSessionConfig {
    uint32_t channelGroupIdx;
    uint32_t queueNum;
    uint64_t blockBytes;
    uint64_t commBlockOffset;
};

} // namespace sdma

namespace urma {

// Session configuration only the URMA backend reads.
struct UrmaSessionConfig {
    uint32_t qpCount;
    UrmaCqePolicy cqePolicy;
    bool gatherUseSimt;
    uint8_t shareCq; // Workspace mode, cached once when the session is built.
};

namespace detail {

// SQE words that are fixed for a (peer, jetty) queue, hoisted out of the per-WQE
// fill. The fields behind them live in GM, so rebuilding them for every WQE cost
// nine GM loads that the queue had already determined. Keyed rather than simply
// cached: a shared-pool session reaches several peers through the same queues.
//
// A zero valid means empty, which is what a runtime reset leaves behind -- the
// key fields alone could not say so, since peer and jetty zero are both real.
// The word layout belongs to urma::detail::BuildUrmaSqeTemplate; this header
// carries the struct only because UrmaRuntimeContext has to embed it.
struct UrmaSqeTemplate {
    uint64_t word0Static;
    uint64_t word1;
    uint64_t eidL;
    uint64_t eidH;
    uint64_t word4;
    uint64_t remoteAddr;
    uint64_t remoteLen;
    uint32_t localTokenId;
    uint32_t notifyTokenId;
    uint32_t peer;
    uint16_t jettyIndex;
    uint8_t valid;
};

// State of the UB staging arena: which WQEBBs are built in UB and not yet moved
// to the SQ. Accumulation is driven by contiguity: WQEs keep piling up while
// they target the same SQ at consecutive ring positions, so one MTE3 move
// publishes the lot; the first WQE that breaks the run flushes what came before.
// A zero sqBaseAddr / stagedBbCount means nothing is staged.
struct UrmaStagingState {
    uint64_t sqBaseAddr;
    uint32_t sqDepth;
    uint32_t sqBbSizeBytes;
    uint32_t firstHead;
    uint32_t stagedBbCount;
};

constexpr uint8_t kUrmaPendingActiveBatch = 0x01U;
constexpr uint8_t kUrmaPendingSpilledQueue = 0x02U;
constexpr uint8_t kUrmaPendingPublishedNoCqe = 0x04U;

struct UrmaRuntimeContext {
    uint32_t batchStagedWqeCount;
    uint32_t batchStagedOperationCount;
    uint32_t batchPeer;
    uint32_t batchFirstStagedWqeSeq;
    uint32_t batchUnpublishedEndWqeSeq;
    // Unpublished BBs, CQEs, and last target peer per jetty slot for the active queue group.
    uint32_t stagedWqesPerJetty[urma::kUrmaMaxJettiesPerCore];
    uint32_t stagedCqePerJetty[urma::kUrmaMaxJettiesPerCore];
    uint32_t batchBeginCqePerJetty[urma::kUrmaMaxJettiesPerCore];
    uint32_t batchLastPeerPerJetty[urma::kUrmaMaxJettiesPerCore];
    uint32_t nextWqeSeq;
    // Copied from the per-AIV runtime header. Unpublished queue records with a different epoch are ignored.
    uint32_t sessionEpoch;
    // Queues this session has staged but not published. A new session starts at zero and does not adopt them.
    uint32_t unpublishedQueueCount;
    UrmaCqePolicy batchCqePolicy;
    uint8_t batchActiveSlotMask;
    uint8_t batchTailNoCqeMask;
    // Single-byte clean gate: 0 iff no active batch, no spilled queues, and no published NoCqe prefix.
    uint8_t pendingStateMask;
    uint8_t scalarSqPending;
    // Number of leading UB staging slots whose static SQE/SGE header words match sqeTemplate.
    uint16_t stagingPrefilledBbCount;
    UrmaSqeTemplate sqeTemplate;
    UrmaStagingState staging;
    __gm__ const uint32_t* batchUbCompletedCqe;
    uint32_t batchUbFirstCqe;
    uint32_t batchUbLimit;
    uint32_t batchUbMaxBb;
    uint32_t batchUbMaxCqe;

    // Clears everything a finished or abandoned batch owns. The SQE template and
    // the staging key survive because they describe the queue and the UB arena
    // rather than the batch, and a batch boundary is exactly where the next post
    // would want them still warm.
    AICORE void ResetBatchState()
    {
        if (batchActiveSlotMask <= 1U) {
            stagedWqesPerJetty[0] = 0U;
            stagedCqePerJetty[0] = 0U;
            batchBeginCqePerJetty[0] = 0U;
            batchLastPeerPerJetty[0] = 0U;
        } else {
            for (uint32_t slot = 0U; slot < urma::kUrmaMaxJettiesPerCore; ++slot) {
                stagedWqesPerJetty[slot] = 0U;
                stagedCqePerJetty[slot] = 0U;
                batchBeginCqePerJetty[slot] = 0U;
                batchLastPeerPerJetty[slot] = 0U;
            }
        }
        batchStagedWqeCount = 0U;
        batchStagedOperationCount = 0U;
        batchPeer = 0U;
        batchFirstStagedWqeSeq = 0U;
        batchUnpublishedEndWqeSeq = 0U;
        batchCqePolicy = UrmaCqePolicy::OneCqe;
        batchActiveSlotMask = 0U;
        batchTailNoCqeMask = 0U;
        pendingStateMask = static_cast<uint8_t>(pendingStateMask & ~kUrmaPendingActiveBatch);
        batchUbCompletedCqe = nullptr;
        batchUbFirstCqe = 0U;
        batchUbLimit = 0U;
        batchUbMaxBb = 0U;
        batchUbMaxCqe = 0U;
    }
};

} // namespace detail
} // namespace urma

namespace rdma {

// Session configuration only the RDMA backend reads.
struct RdmaSessionConfig {
    RdmaBackend backend;
    uint32_t myPe;
};

} // namespace rdma

// ============================================================================
// Engine-exclusive session payloads.
//
// AsyncSession::engine is the discriminant for both unions below: a builder
// must set engine and the matching alternative together via
// detail::ActivateEngineState, and only that alternative may be read
// afterwards. Fields used by more than one engine are deliberately left
// outside, so the common paths need no union qualification.
//
// Neither union declares a constructor, which makes both aggregates: the cfg{}
// and rt{} initializers in AsyncSession then start the first alternative, and
// DmaEngine defaults to SDMA to match.
//
// Every alternative of both unions must stay trivially default constructible,
// which is why none of them carries a default member initializer. Adding one
// still compiles: it just stops the assignment in ActivateEngineState from
// beginning that alternative's lifetime, leaving every later read undefined.
// ============================================================================
union EngineSessionConfig {
    sdma::SdmaSessionConfig sdma;
    urma::UrmaSessionConfig urma;
    rdma::RdmaSessionConfig rdma;
};

namespace detail {

// AIV RDMA keeps its state in GM. Native Host RDMA keeps it in the communication domain.
union EngineRuntimeContext {
    sdma::detail::SdmaRuntimeContext sdma;
    urma::detail::UrmaRuntimeContext urma;
    void* rdmaHost;
};

} // namespace detail

// ============================================================================
// AsyncSession: engine-agnostic session for async DMA operations.
// Users build via comm::BuildAsyncSession<engine>() and pass to
// TPUT_ASYNC / TGET_ASYNC / event.Wait() without knowing engine internals.
// ============================================================================
struct AsyncSession {
    DmaEngine engine{DmaEngine::SDMA};
    uint8_t valid{0};
    AsyncSubmitMode submitMode{AsyncSubmitMode::IMMEDIATE};
    // Explicit stand-in for the padding the compiler would otherwise insert before
    // batchSize. Keeping it named means the layout is stated rather than implied.
    uint8_t resv{0};
    // Zero disables batching. UINT32_MAX effectively disables threshold-based
    // auto-submit while retaining explicit mode-controlled submission.
    uint32_t batchSize{UINT32_MAX};

    __gm__ uint8_t* contextGm{nullptr};

    // Scratch storage supplied by the kernel for engines that need UB control data.
    __ubuf__ uint8_t* tmpBufAddr{nullptr};
    uint32_t tmpBufSize{0};
    uint32_t syncId{0};

    // URMA and RDMA.
    uint32_t destRankId{0};
    uint32_t qpIdxBase{0};

    // Engine-exclusive configuration. Written once at build time.
    EngineSessionConfig cfg{};

    // Engine-exclusive persistent runtime state. The backend threads this across
    // successive posts/waits, so it is mutated even through const references
    // (mirrors sdma::SdmaSession::runtimeCtx). Kept separate from cfg so that
    // making it mutable does not also expose the configuration to writes.
    mutable detail::EngineRuntimeContext rt{};
};

namespace detail {

// The only place that switches a session between engines. Setting AsyncSession::engine on its own
// does not move either union's active alternative, and assigning a whole AsyncSession leaves both on
// SDMA, so each builder has to activate its own alternative explicitly. Routing that through one
// helper is what keeps the discriminant and the two unions from drifting apart.
template <DmaEngine engine>
PTO_INTERNAL void ActivateEngineState(AsyncSession& session)
{
    session.engine = engine;
    if constexpr (engine == DmaEngine::SDMA) {
        session.cfg.sdma = sdma::SdmaSessionConfig{};
        session.rt.sdma = sdma::detail::SdmaRuntimeContext{};
    } else if constexpr (engine == DmaEngine::URMA) {
        session.cfg.urma = urma::UrmaSessionConfig{};
        session.rt.urma = urma::detail::UrmaRuntimeContext{};
    } else {
        // AIV reads its queue state from the device workspace.
        session.cfg.rdma = rdma::RdmaSessionConfig{};
    }
}

} // namespace detail

} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_ASYNC_TYPES_HPP
