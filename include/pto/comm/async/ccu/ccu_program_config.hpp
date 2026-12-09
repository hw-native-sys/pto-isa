/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PROGRAM_CONFIG_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PROGRAM_CONFIG_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

#include "acl/acl.h"

#include "pto/comm/async/ccu/ccu_collective_common.hpp"
#include "pto/comm/async/ccu/ccu_loopgroup.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace pto::comm::ccu {

inline constexpr uint32_t kCcuMaxTaskArgs = 32;
inline constexpr uint32_t kDefaultFusionParallelChunks = kCcuSchedMsBudget / CCU_MS_INTERLEAVE;

inline uint32_t ResolveFusionParallelChunks(uint32_t banksPerLane = CCU_MS_INTERLEAVE)
{
    const char* env = std::getenv("PTO_CCU_PARALLEL_CHUNKS");
    if (env != nullptr && *env != '\0') {
        const int requested = std::atoi(env);
        if (requested > 0) {
            return std::clamp(static_cast<uint32_t>(requested), kMinLoopCount, kMaxParallelChunks);
        }
    }
    return DefaultParallelChunks(banksPerLane);
}

inline bool CompactOperandLanesEnabled() { return detail::EnvFlagEnabled("PTO_CCU_COMPACT_OPERAND_LANES"); }

struct CcuChunkPolicy {
    static constexpr uint64_t kChunkBytes = CCU_MS_SIZE;
    uint32_t parallelChunks{kDefaultFusionParallelChunks};
    uint32_t chunkBytes{kChunkBytes};

    static CcuChunkPolicy ForOperands(uint32_t operandCount)
    {
        if (!CompactOperandLanesEnabled() || operandCount == 0) {
            const uint32_t laneBanks = ActiveMsBanksPerLane();
            const uint32_t usedBanks = operandCount * OperandAwareMsPerLoop(operandCount, laneBanks);
            return CcuChunkPolicy{
                ResolveFusionParallelChunks(std::max(1u, usedBanks)), OperandAwareChunkBytes(operandCount, laneBanks)};
        }
        const uint32_t banksPerLane = CompactOperandBanksPerLane(operandCount);
        const uint32_t byModeBudget = std::max(kMinLoopCount, ActiveCcuMsBudget() / banksPerLane);
        const uint32_t byEvent = std::max(kMinLoopCount, ActiveCcuEventBudget());
        const uint32_t byPoolBudget = std::max(kMinLoopCount, kMaxMsBufsPerKernel / banksPerLane);
        const char* env = std::getenv("PTO_CCU_PARALLEL_CHUNKS");
        const uint32_t requested = (env != nullptr && env[0] != '\0' && std::atoi(env) > 0) ?
                                       ResolveFusionParallelChunks() :
                                       std::min(byModeBudget, byEvent);
        const uint32_t chunks = std::min({requested, byPoolBudget, kMaxParallelChunks});
        return CcuChunkPolicy{chunks, CompactOperandChunkBytes()};
    }
};

struct CcuWorkItemPolicy {
    uint32_t descriptorStride{kCcuProgramRowStride<0>};
    uint32_t msEdges{0};
    uint32_t fixedRootStages{0};
    uint32_t stageOffsetCount{0};
    uint32_t routedStages{0};
    uint64_t routedRowToken{0};
    uint64_t launchArgsVA{0};
    CcuVariableHandle parameterXN{};
    uint32_t notifyIndex{0};
    uint32_t dieId{0};
    CcuInsHandle instance{};
};

namespace detail {

template <typename Program>
bool RequiresFullCcuProgramChunk(const CcuChunkPolicy& chunk)
{
    return chunk.chunkBytes > CCU_MS_SIZE && std::any_of(
                                                 Program::kStages.begin(), Program::kStages.end(),
                                                 [](const auto& stage) { return stage.op == CcuFusionOpKind::Reduce; });
}

template <typename Program>
uint32_t CcuProgramLaunchArrayCount(const uint32_t& msEdges_, const uint32_t& routedStages_)
{
    using Fusion = typename Program::Fusion;
    constexpr int kStageAddressArrays = 2;
    uint32_t arrays = kStageAddressArrays * Fusion::kStageCount + 1;
    for (size_t i = 0; i < Fusion::kStageCount; ++i) {
        arrays -= kStageAddressArrays * (((msEdges_ | routedStages_) >> i) & 1u);
    }
    return arrays;
}

template <typename Program>
void ConfigureCcuProgramSingleOp(CcuProgramState& state)
{
    using Fusion = typename Program::Fusion;
    constexpr int kSingleOpViewCount = 2;
    if constexpr (
        Fusion::kStageCount == 1 && Program::kViewCount == kSingleOpViewCount && Program::kTemporaryCount == 0 &&
        !Program::kCompact && Program::kStages[0].input == 0 && Program::kStages[0].output == 1) {
        constexpr int kDeviceReduceMin = 2;
        state.singleOp = static_cast<uint32_t>(Program::kStages[0].op);
        // Publish the Device ReduceOp value.
        switch (Program::kStages[0].reduceOp) {
            case HCCL_REDUCE_SUM:
                state.reduceOp = 0;
                break;
            case HCCL_REDUCE_MAX:
                state.reduceOp = 1;
                break;
            case HCCL_REDUCE_MIN:
                state.reduceOp = kDeviceReduceMin;
                break;
            default:
                break;
        }
    }
}

template <typename Program, typename Stage>
void ConfigureCcuProgramMsEdge(size_t i, bool tryMs, const Stage& stage, CcuWorkItemPolicy& policy)
{
    using Fusion = typename Program::Fusion;
    if (tryMs && stage.privateEdge && i + 1 < Fusion::kStageCount &&
        (i == 0 || ((policy.msEdges >> (i - 1)) & 1u) == 0) && Fusion::kExportsMs[i] && Fusion::kConsumesMs[i + 1] &&
        Program::kStages[i + 1].dataIn == i && Program::kStages[i + 1].root == stage.root) {
        policy.msEdges |= 1u << i;
    }
}

template <typename Program>
bool ConfigureCcuProgramStages(
    uint32_t rankId, uint32_t rankSize, const CcuChunkPolicy& chunk, CcuWorkItemPolicy& policy,
    std::array<uint32_t, Program::kViewCount>& roots)
{
    using Fusion = typename Program::Fusion;
    constexpr size_t bufferCount = Program::kViewCount + Program::kTemporaryCount;
    roots.fill(kCcuUnboundRoot);
    const bool tryMs =
        !EnvFlagEnabled("PTO_CCU_FUSION_FORCE_GM") && chunk.parallelChunks <= ActiveCcuEventBudget() &&
        uint64_t{chunk.parallelChunks} * rankSize * (chunk.chunkBytes / CCU_MS_SIZE) <= ActiveCcuMsBudget();
    bool mayTimeout = false;
    for (size_t i = 0; i < Fusion::kStageCount; ++i) {
        const auto& stage = Program::kStages[i];
        if (stage.eventIn != (i == 0 ? kCcuNoUpstreamEvent : i - 1)) {
            return false;
        }
        if (IsCcuRoutedStage(stage.op)) {
            policy.routedStages |= 1u << i;
            mayTimeout |= stage.op == CcuFusionOpKind::SignalWait;
            continue;
        }
        const uint32_t root = stage.root == kCcuLocalRoot ? rankId : stage.root;
        if (mayTimeout || root >= rankSize || stage.input >= bufferCount || stage.output >= bufferCount) {
            return false;
        }
        const bool rootedInput = stage.op == CcuFusionOpKind::Reduce || stage.op == CcuFusionOpKind::Gather;
        const uint32_t group = rootedInput ? stage.input : stage.output;
        if (group < Program::kViewCount) {
            if (roots[group] != kCcuUnboundRoot && roots[group] != root) {
                return false;
            }
            roots[group] = root;
        }
        if (stage.root != kCcuLocalRoot) {
            policy.fixedRootStages |= 1u << i;
        }
        ConfigureCcuProgramMsEdge<Program>(i, tryMs, stage, policy);
    }
    return true;
}

inline CcuResult PrepareCcuGateWorkItem(
    uint64_t rowsVA, uint64_t payloadBytes, const CcuChunkPolicy& chunk, bool requiresFullChunk)
{
    GoSize go{};
    if (!TryCalcCcuProgramGoSize(
            payloadBytes, {chunk.parallelChunks, CCU_MS_INTERLEAVE, chunk.chunkBytes}, requiresFullChunk, go)) {
        return CcuResult::CCU_E_PARA;
    }
    const uint64_t row[kCcuProgramRowStride<1> / sizeof(uint64_t)]{
        0, payloadBytes, go.addrOffset, go.loopIterNum, go.parallelParam, go.residual, 1};
    return aclrtMemcpy(reinterpret_cast<void*>(rowsVA), sizeof(row), row, sizeof(row), ACL_MEMCPY_HOST_TO_DEVICE) ==
                   ACL_SUCCESS ?
               CcuResult::CCU_SUCCESS :
               CcuResult::CCU_E_INTERNAL;
}

} // namespace detail

class CcuFusionConfig {
public:
    CcuFusionConfig(
        uint32_t rankId, uint32_t rankSize, std::vector<ChannelHandle> channels, CcuChunkPolicy chunkPolicy,
        CcuWorkItemPolicy workItemPolicy)
        : rankId_(rankId),
          rankSize_(rankSize),
          channels_(std::move(channels)),
          chunkPolicy_(chunkPolicy),
          workItemPolicy_(workItemPolicy)
    {}

    uint32_t RankId() const { return rankId_; }
    uint32_t RankSize() const { return rankSize_; }
    const std::vector<ChannelHandle>& Channels() const { return channels_; }
    const CcuChunkPolicy& ChunkPolicy() const { return chunkPolicy_; }
    const CcuWorkItemPolicy& WorkItemPolicy() const { return workItemPolicy_; }

private:
    uint32_t rankId_{0};
    uint32_t rankSize_{1};
    std::vector<ChannelHandle> channels_;
    CcuChunkPolicy chunkPolicy_{};
    CcuWorkItemPolicy workItemPolicy_{};
};

struct CcuStageTaskArg {
    uint64_t length{0};
    uint32_t peerCount{0};
    uint64_t peerInput[kCcuProgramMaxRanks]{};
    uint64_t peerOutput[kCcuProgramMaxRanks]{};
    uint64_t peerToken[kCcuProgramMaxRanks]{};

    CcuResult SetPeerAddrs(
        uint32_t rankSize, const uint64_t* inputs, const uint64_t* outputs, const uint64_t* tokens, uint64_t bytes)
    {
        if (rankSize == 0 || rankSize > kCcuProgramMaxRanks || inputs == nullptr || outputs == nullptr ||
            tokens == nullptr) {
            return CcuResult::CCU_E_PARA;
        }
        peerCount = rankSize;
        length = bytes;
        for (uint32_t i = 0; i < rankSize; ++i) {
            peerInput[i] = inputs[i];
            peerOutput[i] = outputs[i];
            peerToken[i] = tokens[i];
        }
        return CcuResult::CCU_SUCCESS;
    }
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_PROGRAM_CONFIG_HPP
