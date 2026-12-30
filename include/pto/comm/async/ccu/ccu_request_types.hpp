/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_REQUEST_TYPES_HPP
#define PTO_COMM_ASYNC_CCU_CCU_REQUEST_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include "pto/comm/async/ccu/ccu_go_size.hpp"
#include "pto/comm/async/ccu/ccu_types.hpp"

namespace pto::comm {

enum class CcuFusionOpKind : uint8_t {
    Reduce = 0,
    Broadcast,
    Gather,
    Scatter,
    Put,
    Get,
    PutNotify,
    SignalNotify,
    SignalWait,
    SignalTest,
};

// Reserved event ID for a stage without an upstream dependency.
inline constexpr uint32_t kCcuNoUpstreamEvent = 0xFFFFFFFFu;

namespace ccu {

enum class CcuP2pOp : uint64_t {
    Stop,
    Put,
    Get,
    PutNotify,
    Notify,
    WaitEq,
    WaitNe,
};

inline constexpr uint64_t kP2pFailure = 1;
inline constexpr uint64_t kP2pSuccess = 2;
inline constexpr uint64_t kP2pMatched = 3;
inline constexpr uint32_t kCcuP2pTaskArgCount = 4U;
inline constexpr uint32_t kP2pPayloadAlignment = 8;
inline constexpr uint32_t kP2pSignalBytes = sizeof(uint64_t);
inline constexpr uint32_t kSignalWaitSampleLimit = 1024;

struct CcuP2pWindow {
    uint64_t base{0};
    uint64_t bytes{0};
    uint64_t token{0};
};

struct alignas(kCcuRequestAlignment) CcuP2pPeerWindows {
    CcuP2pWindow payload{};
    CcuP2pWindow signal{};
};

template <size_t Alignment>
struct alignas(Alignment) CcuP2pRequestData {
    CcuP2pOp op{CcuP2pOp::Stop};
    uint64_t srcOffset{0};
    uint64_t dstOffset{0};
    uint64_t bytes{0}; // Transfer bytes or the unmatched wait result.
    uint64_t signalOffset{0};
    uint64_t signalValue{0};
    uint64_t negTarget{0};
    uint64_t samples{0};
};
using CcuP2pRequest = CcuP2pRequestData<kCcuRequestAlignment>;
static_assert(sizeof(CcuP2pRequest) == 64);

template <size_t Alignment>
struct CcuP2pRouteData {
    CcuP2pRequestData<Alignment> request;
    uint64_t peer{0};
    uint64_t localToken{0};
    uint64_t remoteToken{0};
    uint64_t signalToken{0};
};
using CcuP2pRoutedRequest = CcuP2pRouteData<kCcuRequestAlignment>;
static_assert(alignof(CcuP2pRoutedRequest) == kCcuRequestAlignment);
static_assert(sizeof(CcuP2pRoutedRequest) == 128);
static_assert(offsetof(CcuP2pRoutedRequest, peer) == sizeof(CcuP2pRequest));

struct alignas(kCcuRequestAlignment) CcuP2pState {
    uint64_t requestVA{0};
    uint64_t completionVA{0};
    uint64_t gateVA{0};
    uint64_t publishedVA{0};
    uint32_t issued{0};
    uint32_t maxRequests{0};
    uint32_t self{0};
    bool closed{false};
    uint8_t queueDepth{1};

    alignas(kCcuRequestAlignment) uint64_t peersVA{0};
    uint64_t maxPayloadBytes{0};
    uint32_t rankSize{0};
};
static_assert(offsetof(CcuP2pState, peersVA) == 64);
static_assert(sizeof(CcuP2pState) == 128);

constexpr uint32_t kCcuProgramMaxRanks = 16;
constexpr uint32_t kCcuProgramMaxStages = std::numeric_limits<uint32_t>::digits;
constexpr uint32_t kCcuProgramMaxViews = 8;
constexpr uint32_t kCcuLocalRoot = UINT32_MAX;
constexpr uint32_t kCcuUnboundRoot = UINT32_MAX - 1;
constexpr uint32_t kCcuProgramWords = 8;

constexpr uint32_t CcuProgramRowWords(uint32_t stages) { return kCcuProgramWords + 2 * stages; }

constexpr uint32_t CcuProgramRowStride(uint32_t stages)
{
    return (CcuProgramRowWords(stages) * sizeof(uint64_t) + 63u) & ~63u;
}

template <uint32_t StageCount>
inline constexpr uint32_t kCcuProgramRowStride = CcuProgramRowStride(StageCount);

static_assert(kCcuProgramWords * sizeof(uint64_t) == 64 && kCcuProgramRowStride<0> == 64);

constexpr uint32_t CcuRoutedProgramRowStride(uint32_t stages)
{
    return CcuProgramRowStride(stages) + stages * sizeof(CcuP2pRoutedRequest);
}

template <uint32_t StageCount>
inline constexpr uint32_t kCcuRoutedProgramRowStride = CcuRoutedProgramRowStride(StageCount);

constexpr bool IsCcuRoutedStage(CcuFusionOpKind op) { return op >= CcuFusionOpKind::Put; }

struct alignas(kCcuRequestAlignment) CcuProgramViewState {
    uint64_t bytes{0};
    uint32_t root{kCcuUnboundRoot};
    uint64_t base[kCcuProgramMaxRanks]{};
};

struct CcuProgramPeerBase {
    uint64_t input{0};
    uint64_t output{0};
};

struct alignas(kCcuRequestAlignment) CcuCompletionState {
    uint64_t completed{0};
};

struct alignas(kCcuRequestAlignment) CcuProgramLaunchState {
    uint64_t issued{0};
    uint64_t inputBytes{0};
    uint64_t outputBytes{0};
    uint32_t workItemCount{0};
    alignas(kCcuRequestAlignment) CcuProgramPeerBase bases[kCcuProgramMaxRanks]{};
    CcuCompletionState completion{};
};

static_assert(offsetof(CcuProgramLaunchState, issued) < 64);
static_assert(offsetof(CcuProgramLaunchState, bases) == 64);
static_assert(offsetof(CcuProgramLaunchState, completion) % 64 == 0);

struct alignas(kCcuRequestAlignment) CcuProgramState {
    CcuProgramLaunchState launch{};
    uint64_t entryVA{0};
    uint64_t rowsVA{0};
    uint64_t completedVA{0};
    uint64_t payloadCapacity{0};
    uint32_t gateMask{0};
    uint32_t rankId{0};
    uint32_t rankSize{0};
    uint32_t loopCount{0};
    uint32_t chunkBytes{0};
    bool requiresFullChunk{false};
    uint64_t parameterXN[kCcuProgramWords]{};
    uint64_t viewsVA{0};
    uint32_t viewCount{0};
    uint32_t stageCount{0};
    uint32_t routedStages{0};
    uint64_t peersVA{0};
    uint32_t singleOp{UINT32_MAX};
    uint32_t reduceOp{UINT32_MAX};
    CcuAdaptiveLoopMode adaptiveMode{CcuAdaptiveLoopMode::None};
    CcuTuningLut tuning{};
};

static_assert(offsetof(CcuProgramState, launch) == 0);

} // namespace ccu
} // namespace pto::comm

#endif // PTO_COMM_ASYNC_CCU_CCU_REQUEST_TYPES_HPP
