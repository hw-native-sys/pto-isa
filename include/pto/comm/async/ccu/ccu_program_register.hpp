/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PROGRAM_REGISTER_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PROGRAM_REGISTER_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_program_register.hpp is a host-only header and cannot be included in device code."
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "hccl/hccl.h"
#include "hccl/hccl_res.h"
#include "hcomm/ccu/ccu_res.h"
#include "pto/comm/async/ccu/ccu_device.hpp"
#include "pto/comm/async/ccu/ccu_program_kernel.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace pto::comm::ccu {
namespace detail {
template <bool Compact, size_t BufferCount, typename... Programs>
struct CcuPartitionedMission;
} // namespace detail

template <size_t StageCount>
struct CcuLaunchArgs {
    // One address array per stage boundary, ordered by rank. An MS seam takes nullptr.
    std::array<const uint64_t*, StageCount + 1> buffers;
    const uint64_t* tokens;
    uint64_t inputBytes;
    uint64_t outputBytes;
    uint64_t scratchBytes;
    uint32_t workItemCount;
};

struct CcuProgramStage {
    CcuFusionOpKind op;
    uint32_t input;
    uint32_t output;
    uint32_t root;
    uint32_t eventIn;
    uint32_t dataIn;
    HcclReduceOp reduceOp;
    bool privateEdge;
};

struct CcuProgramBuffer {
    const uint64_t* bases;
    uint64_t bytes;
};

template <size_t BufferCount>
struct CcuProgramLaunchArgs {
    std::array<CcuProgramBuffer, BufferCount> buffers;
    const uint64_t* tokens;
    uint32_t workItemCount;
    const CcuP2pPeerWindows* peerWindows{nullptr};
};

template <typename Program, HcclDataType DataType, bool Partitioned = false>
class CcuRegisteredProgram {
public:
    using Fusion = typename Program::Fusion;
    static constexpr size_t kBufferCount = Program::kViewCount + Program::kTemporaryCount;
    static_assert(Fusion::kStageCount <= kCcuProgramMaxStages && Program::kViewCount <= kCcuProgramMaxViews);
    static_assert(Program::kStages.size() == Fusion::kStageCount);
    using LaunchArgs =
        std::conditional_t<Program::kCompact, CcuLaunchArgs<Fusion::kStageCount>, CcuProgramLaunchArgs<kBufferCount>>;

    static constexpr bool NeedsPayload()
    {
        for (auto stage : Program::kStages) {
            if (stage.op < CcuFusionOpKind::SignalNotify) {
                return true;
            }
        }
        return false;
    }

    bool UsesMsHandoff() const { return msEdges_ != 0; }

    CcuRegisteredProgram(const CcuRegisteredProgram&) = delete;
    CcuRegisteredProgram& operator=(const CcuRegisteredProgram&) = delete;
    CcuRegisteredProgram(CcuRegisteredProgram&&) noexcept = default;
    CcuRegisteredProgram& operator=(CcuRegisteredProgram&&) = delete;

    CcuExecContext Context() const { return CcuExecContext{active_ ? stateVA_ : 0}; }

    uint64_t PayloadCapacity() const { return maxPayloadBytes_; }

    aclError Synchronize(int32_t timeoutMs)
    {
        const auto result = aclrtSynchronizeStreamWithTimeout(stream_, timeoutMs);
        if (result == ACL_SUCCESS) {
            active_ = false;
        }
        return result;
    }

    static std::optional<CcuRegisteredProgram> Create(CcuDevice& device, const CcuRegisterArgs& args)
    {
        const uint32_t rankId = device.RankId();
        const uint32_t rankSize = device.RankSize();
        if (rankSize == 0 || rankSize > kCcuProgramMaxRanks || rankId >= rankSize || args.maxRequests == 0 ||
            (NeedsPayload() && args.maxPayloadBytes == 0) || device.Channels().size() != rankSize - 1) {
            return std::nullopt;
        }
        if (!Program::kCompact && args.useMappedXN) {
            return std::nullopt;
        }
        CcuRegisteredProgram entry;
        entry.rankSize_ = rankSize;
        entry.maxRequests_ = args.maxRequests;
        entry.maxPayloadBytes_ = args.maxPayloadBytes;
        std::array<CcuKernelArg, Fusion::kStageCount> kernelArgs{};
        for (size_t i = 0; i < kernelArgs.size(); ++i) {
            const auto& stage = Program::kStages[i];
            kernelArgs[i] = {rankId,   rankSize,      entry.ResolveRoot(stage.root, rankId), args.maxPayloadBytes,
                             DataType, stage.reduceOp};
        }

        CcuWorkItemPolicy policy{};
        if (!PlanRegistration(entry, device, args, rankId, rankSize, kernelArgs, policy)) {
            return std::nullopt;
        }
        const uint32_t peerWords =
            rankSize * detail::CcuProgramLaunchArrayCount<Program>(entry.msEdges_, entry.routedStages_);
        const uint32_t controlWords = ControlWords(args);
        const bool indirect = peerWords + controlWords > kCcuMaxTaskArgs;
        const uint32_t expected = (indirect ? 1 : peerWords) + controlWords;
        CcuProgramState state{};
        if (!AllocateProgramState(entry, device, args, rankSize, peerWords, indirect, policy, state)) {
            return std::nullopt;
        }
        const CcuFusionConfig config(rankId, rankSize, device.Channels(), entry.chunk_, policy);
        if (!RegisterProgramState(entry, device, args, rankId, rankSize, kernelArgs, config, policy, expected, state)) {
            return std::nullopt;
        }
        if (aclrtMemcpy(
                reinterpret_cast<void*>(entry.stateVA_), sizeof(state), &state, sizeof(state),
                ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return std::nullopt;
        }
        entry.rowsVA_ = state.rowsVA;
        entry.viewsVA_ = state.viewsVA;
        entry.peersVA_ = state.peersVA;
        entry.completedVA_ = state.completedVA;
        return entry;
    }

    // Serialize host Launch/Synchronize calls on each registered program.
    CcuResult Launch(const LaunchArgs& args, uint64_t payloadBytes = 0, CcuGateDescriptor* trigger = nullptr)
    {
        std::vector<uint64_t> packed;
        const auto status = PrepareLaunch(args, packed, 0, payloadBytes, trigger);
        return status == CcuResult::CCU_SUCCESS ? LaunchPrepared(packed, trigger) : status;
    }

private:
    static constexpr uint32_t ControlWords(const CcuRegisterArgs& args)
    {
        return (args.useMappedXN ? 1u : 2u) + (Partitioned ? 1u : 0u);
    }

    CcuResult PrepareLaunch(
        const LaunchArgs& args, std::vector<uint64_t>& packed, uint64_t decisionVA, uint64_t payloadBytes = 0,
        CcuGateDescriptor* trigger = nullptr)
    {
        const auto status = ValidateLaunch(args, payloadBytes, trigger);
        if (status != CcuResult::CCU_SUCCESS) {
            return status;
        }
        std::array<CcuProgramBuffer, kBufferCount> buffers{};
        if constexpr (Program::kCompact) {
            buffers[0] = {args.buffers[0], args.inputBytes};
            buffers[1] = {args.buffers[2], args.outputBytes};
            buffers[2] = {args.buffers[1], args.scratchBytes};
        } else {
            buffers = args.buffers;
            if (routedStages_ != 0 && !ValidWindows(args.peerWindows)) {
                return CcuResult::CCU_E_PARA;
            }
        }
        std::array<CcuStageTaskArg, Fusion::kStageCount> tasks{};
        if (!BindTasks(args.tokens, buffers, tasks)) {
            return CcuResult::CCU_E_PARA;
        }
        if (trigger != nullptr) {
            const auto& stage = Program::kStages[0];
            if (payloadBytes > buffers[stage.input].bytes || payloadBytes > buffers[stage.output].bytes) {
                return CcuResult::CCU_E_PARA;
            }
            const uint32_t typeSize = detail::DataTypeSize(DataType);
            if (typeSize == 0 || payloadBytes % typeSize != 0) {
                return CcuResult::CCU_E_PARA;
            }
            const auto prep = detail::PrepareCcuGateWorkItem(
                rowsVA_, payloadBytes, chunk_, detail::RequiresFullCcuProgramChunk<Program>(chunk_));
            if (prep != CcuResult::CCU_SUCCESS) {
                return prep;
            }
        }
        if (!UploadLaunch(args, buffers, trigger)) {
            return CcuResult::CCU_E_INTERNAL;
        }
        return fusion_->PrepareLaunch(registered_, tasks, rowsVA_, completedVA_, decisionVA, packed);
    }

    static bool PlanRegistration(
        CcuRegisteredProgram& entry, CcuDevice& device, const CcuRegisterArgs& args, uint32_t rankId, uint32_t rankSize,
        const std::array<CcuKernelArg, Fusion::kStageCount>& kernelArgs, CcuWorkItemPolicy& policy)
    {
        const auto planForDie = [&](uint32_t candidate, bool queryOnly) {
            const auto bound = BindActiveCcuInstance(device.Comm(), candidate);
            // A dry query can still detect channel placement without a primary MS budget.
            if (bound != CcuResult::CCU_SUCCESS && !(queryOnly && bound == CcuResult::CCU_E_UNAVAIL)) {
                return bound;
            }
            return entry.PlanStages(rankId, rankSize, candidate, policy);
        };
        const auto queryResources = [&](uint32_t candidate) {
            const auto planned = planForDie(candidate, true);
            if (planned != CcuResult::CCU_SUCCESS) {
                return planned;
            }
            const CcuFusionConfig config(rankId, rankSize, device.Channels(), entry.chunk_, policy);
            const bool indirect =
                rankSize * detail::CcuProgramLaunchArrayCount<Program>(entry.msEdges_, entry.routedStages_) +
                    ControlWords(args) >
                kCcuMaxTaskArgs;
            return Fusion::FromKernelArgs(config, kernelArgs).QueryResources(candidate, args.useMappedXN, indirect);
        };

        uint32_t die = 0;
        auto status = detail::ResolveCcuKernelDie(device.ChannelDie(), queryResources, die);
        if (status == CcuResult::CCU_SUCCESS) {
            status = planForDie(die, false);
        }
        if (status != CcuResult::CCU_SUCCESS) {
            std::fprintf(
                stderr, "[CCU program] failed to plan kernel %s on die %u: %d\n", Program::kKernelName, die,
                static_cast<int>(status));
            return false;
        }
        std::fprintf(stderr, "[CCU] register die=%u kernel=%s\n", die, Program::kKernelName);
        return true;
    }

    static bool AllocateProgramState(
        CcuRegisteredProgram& entry, CcuDevice& device, const CcuRegisterArgs& args, uint32_t rankSize,
        uint32_t peerWords, bool indirect, CcuWorkItemPolicy& policy, CcuProgramState& state)
    {
        if (!device.Alloc(sizeof(state), entry.stateVA_) ||
            (indirect && !device.Alloc(uint64_t{peerWords} * sizeof(uint64_t), policy.launchArgsVA)) ||
            (!Program::kCompact && Program::kViewCount != 0 &&
             !device.Alloc(sizeof(CcuProgramViewState) * Program::kViewCount, state.viewsVA)) ||
            (!args.useMappedXN && !device.Alloc(uint64_t{policy.descriptorStride} * args.maxRequests, state.rowsVA)) ||
            !device.CreateStream(entry.stream_)) {
            return false;
        }
        if (policy.routedStages != 0 &&
            (!device.MemToken(
                 state.rowsVA, uint64_t{policy.descriptorStride} * args.maxRequests, policy.routedRowToken) ||
             !device.Alloc(sizeof(CcuP2pPeerWindows) * rankSize, state.peersVA) ||
             !device.Alloc(sizeof(uint64_t) * uint64_t{args.maxRequests}, state.completedVA))) {
            return false;
        }
        if (!device.ReserveNotifyIndex(policy.notifyIndex)) {
            std::fprintf(stderr, "[CCU program] no unreserved channel notify slots\n");
            return false;
        }
        auto status = device.ReserveProgramInstance(policy.notifyIndex, policy.dieId, policy.instance);
        if (status != CcuResult::CCU_SUCCESS) {
            std::fprintf(stderr, "[CCU program] separate mission reservation failed: %d\n", static_cast<int>(status));
            return false;
        }
        if (!AllocateMappedParameters(args, policy, state)) {
            return false;
        }
        return true;
    }

    static bool AllocateMappedParameters(const CcuRegisterArgs& args, CcuWorkItemPolicy& policy, CcuProgramState& state)
    {
        if (args.useMappedXN) {
            if (HcommCcuVariableAlloc(
                    policy.instance, static_cast<uint8_t>(policy.dieId), kCcuProgramWords, &policy.parameterXN) !=
                CcuResult::CCU_SUCCESS) {
                std::fprintf(stderr, "[CCU program] failed to reserve mapped XN parameters\n");
                return false;
            }
            for (uint32_t i = 0; i < kCcuProgramWords; ++i) {
                if (HcommCcuVariableGetAddr(policy.parameterXN, i, &state.parameterXN[i]) != CcuResult::CCU_SUCCESS ||
                    state.parameterXN[i] == 0) {
                    std::fprintf(stderr, "[CCU program] failed to map XN parameter %u\n", i);
                    return false;
                }
            }
        }
        return true;
    }

    static bool RegisterProgramState(
        CcuRegisteredProgram& entry, CcuDevice& device, const CcuRegisterArgs& args, uint32_t rankId, uint32_t rankSize,
        const std::array<CcuKernelArg, Fusion::kStageCount>& kernelArgs, const CcuFusionConfig& config,
        CcuWorkItemPolicy& policy, uint32_t expected, CcuProgramState& state)
    {
        entry.fusion_.emplace(Fusion::FromKernelArgs(config, kernelArgs));
        if (entry.fusion_->Register(device.Comm(), &entry.registered_, Program::kKernelName) !=
            CcuResult::CCU_SUCCESS) {
            return false;
        }
        uint32_t argCount = 0;
        if (HcommCcuGetTaskArgsNum(entry.registered_.Handle(), &argCount) != CcuResult::CCU_SUCCESS ||
            argCount != expected) {
            std::fprintf(stderr, "[CCU program] task arguments: actual=%u expected=%u\n", argCount, expected);
            return false;
        }
        if (HcclThreadAcquireWithStream(device.Comm(), COMM_ENGINE_CCU, entry.stream_, 1, &entry.thread_) !=
            HCCL_SUCCESS) {
            return false;
        }

        const auto& gate = entry.registered_.EntryGate();
        state.entryVA = gate.mmioAddr;
        state.gateMask = gate.mask;
        state.payloadCapacity = args.maxPayloadBytes;
        state.rankId = rankId;
        state.rankSize = rankSize;
        state.loopCount = entry.chunk_.parallelChunks;
        state.chunkBytes = entry.chunk_.chunkBytes;
        state.requiresFullChunk = detail::RequiresFullCcuProgramChunk<Program>(entry.chunk_);
        if (policy.routedStages == 0) {
            state.completedVA = CompletionVA(entry.stateVA_);
        }
        state.routedStages = policy.routedStages;
        state.viewCount = Program::kViewCount;
        state.stageCount = Fusion::kStageCount;
        detail::ConfigureCcuProgramSingleOp<Program>(state);
        return true;
    }

    CcuResult ValidateLaunch(const LaunchArgs& args, uint64_t payloadBytes, CcuGateDescriptor* trigger) const
    {
        if (launchFailed_) {
            return CcuResult::CCU_E_INTERNAL;
        }
        if (active_) {
            return CcuResult::CCU_E_DRV_BUSY;
        }
        if (!registered_.Valid() || args.workItemCount == 0 || args.workItemCount > maxRequests_ ||
            (Program::kViewCount != 0 && args.tokens == nullptr)) {
            return CcuResult::CCU_E_PARA;
        }
        if ((trigger == nullptr && DataType != HCCL_DATA_TYPE_FP16) ||
            (trigger != nullptr && (Program::kCompact || Fusion::kStageCount != 1 || routedStages_ != 0 ||
                                    args.workItemCount != 1 || payloadBytes == 0 || payloadBytes > maxPayloadBytes_))) {
            return CcuResult::CCU_E_PARA;
        }
        return CcuResult::CCU_SUCCESS;
    }

    bool UploadLaunch(
        const LaunchArgs& args, const std::array<CcuProgramBuffer, kBufferCount>& buffers,
        CcuGateDescriptor* trigger) const
    {
        CcuProgramLaunchState launch{};
        launch.issued = trigger == nullptr ? 0 : args.workItemCount;
        launch.workItemCount = args.workItemCount;
        if constexpr (Program::kCompact) {
            launch.inputBytes = buffers[0].bytes;
            launch.outputBytes = buffers[1].bytes;
            for (uint32_t r = 0; r < rankSize_; ++r) {
                launch.bases[r] = {buffers[0].bases[r], buffers[1].bases[r]};
            }
        } else {
            if ((Program::kViewCount != 0 && !UploadViews(buffers)) || (routedStages_ != 0 && !UploadRoutes(args))) {
                return false;
            }
        }
        if (aclrtMemcpy(
                reinterpret_cast<void*>(stateVA_), sizeof(launch), &launch, sizeof(launch),
                ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return false;
        }
        return true;
    }

    CcuResult LaunchPrepared(const std::vector<uint64_t>& packed, CcuGateDescriptor* trigger = nullptr)
    {
        const auto result = Fusion::LaunchPrepared(thread_, registered_, packed);
        if (result == CcuResult::CCU_SUCCESS) {
            active_ = true;
            if (trigger != nullptr) {
                *trigger = registered_.EntryGate();
            }
        } else {
            launchFailed_ = true;
        }
        return result;
    }

    CcuResult PlanStages(uint32_t rankId, uint32_t rankSize, uint32_t die, CcuWorkItemPolicy& policy)
    {
        chunk_ = CcuChunkPolicy::ForOperands(rankSize);
        if constexpr (!Program::kCompact && Fusion::kStageCount == 1) {
            if (maxPayloadBytes_ < chunk_.chunkBytes) {
                chunk_.chunkBytes = CCU_MS_SIZE;
            }
        }
        policy = {};
        policy.partitioned = Partitioned;
        policy.dieId = die;
        policy.stageOffsetCount = Program::kCompact ? 0 : Fusion::kStageCount;
        policy.descriptorStride = CcuProgramRowStride(policy.stageOffsetCount);
        if (!detail::ConfigureCcuProgramStages<Program>(rankId, rankSize, chunk_, policy, roots_)) {
            return CcuResult::CCU_E_PARA;
        }
        msEdges_ = policy.msEdges;
        routedStages_ = policy.routedStages;
        if (policy.routedStages != 0) {
            policy.descriptorStride = CcuRoutedProgramRowStride(policy.stageOffsetCount);
        }
        return CcuResult::CCU_SUCCESS;
    }

    template <bool, size_t, typename...>
    friend struct detail::CcuPartitionedMission;

    CcuRegisteredProgram() = default;

    static uint32_t ResolveRoot(uint32_t root, uint32_t self) { return root == kCcuLocalRoot ? self : root; }

    bool ValidBuffer(const CcuProgramBuffer& buffer, uint64_t minimum) const
    {
        if (buffer.bases == nullptr || buffer.bytes == 0 || buffer.bytes < minimum) {
            return false;
        }
        for (uint32_t r = 0; r < rankSize_; ++r) {
            if (buffer.bases[r] == 0 || buffer.bases[r] > UINT64_MAX - buffer.bytes) {
                return false;
            }
        }
        return true;
    }

    bool BindTasks(
        const uint64_t* tokens, const std::array<CcuProgramBuffer, kBufferCount>& buffers,
        std::array<CcuStageTaskArg, Fusion::kStageCount>& tasks) const
    {
        const uint64_t omitted[kCcuProgramMaxRanks]{};
        for (size_t i = 0; i < tasks.size(); ++i) {
            if (((routedStages_ >> i) & 1u) != 0) {
                if (tasks[i].SetPeerAddrs(rankSize_, omitted, omitted, tokens ? tokens : omitted, maxPayloadBytes_) !=
                    CcuResult::CCU_SUCCESS) {
                    return false;
                }
                continue;
            }
            const auto& stage = Program::kStages[i];
            const bool inputInMs = i != 0 && ((msEdges_ >> (i - 1)) & 1u) != 0;
            const bool outputInMs = ((msEdges_ >> i) & 1u) != 0;
            const auto& input = buffers[stage.input];
            const auto& output = buffers[stage.output];
            if ((!inputInMs && !ValidBuffer(input, stage.input >= Program::kViewCount ? maxPayloadBytes_ : 0)) ||
                (!outputInMs && !ValidBuffer(output, stage.output >= Program::kViewCount ? maxPayloadBytes_ : 0))) {
                return false;
            }
            const auto result = tasks[i].SetPeerAddrs(
                rankSize_, inputInMs ? omitted : input.bases, outputInMs ? omitted : output.bases, tokens,
                maxPayloadBytes_);
            if (result != CcuResult::CCU_SUCCESS) {
                return false;
            }
        }
        return true;
    }

    bool UploadViews(const std::array<CcuProgramBuffer, kBufferCount>& buffers) const
    {
        std::array<CcuProgramViewState, Program::kViewCount> views{};
        for (size_t i = 0; i < views.size(); ++i) {
            views[i].bytes = buffers[i].bytes;
            views[i].root = roots_[i];
            for (uint32_t r = 0; r < rankSize_; ++r) {
                views[i].base[r] = buffers[i].bases[r];
            }
        }
        return aclrtMemcpy(
                   reinterpret_cast<void*>(viewsVA_), sizeof(views), views.data(), sizeof(views),
                   ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
    }

    static constexpr uint64_t CompletionVA(uint64_t stateVA)
    {
        return stateVA + offsetof(CcuProgramLaunchState, completion);
    }

    bool ValidWindows(const CcuP2pPeerWindows* windows) const
    {
        if (windows == nullptr) {
            return false;
        }
        const auto valid = [](const CcuP2pWindow& window) {
            return window.base == 0 ? window.bytes == 0 : window.bytes != 0 && window.base <= UINT64_MAX - window.bytes;
        };
        for (uint32_t rank = 0; rank < rankSize_; ++rank) {
            if (!valid(windows[rank].payload) || !valid(windows[rank].signal)) {
                return false;
            }
        }
        return true;
    }

    bool UploadRoutes(const CcuProgramLaunchArgs<kBufferCount>& args) const
    {
        const size_t bytes = sizeof(CcuP2pPeerWindows) * rankSize_;
        const size_t completionBytes = sizeof(uint64_t) * uint64_t{args.workItemCount};
        return aclrtMemcpy(
                   reinterpret_cast<void*>(peersVA_), bytes, args.peerWindows, bytes, ACL_MEMCPY_HOST_TO_DEVICE) ==
                   ACL_SUCCESS &&
               aclrtMemset(reinterpret_cast<void*>(completedVA_), completionBytes, 0, completionBytes) == ACL_SUCCESS;
    }

    uint32_t rankSize_{0};
    uint32_t maxRequests_{0};
    uint64_t maxPayloadBytes_{0};
    CcuChunkPolicy chunk_{};
    std::optional<Fusion> fusion_;
    typename Fusion::Registered registered_{};
    ThreadHandle thread_{};
    aclrtStream stream_{};
    uint64_t stateVA_{0};
    uint64_t rowsVA_{0};
    uint64_t viewsVA_{0};
    uint64_t peersVA_{0};
    uint64_t completedVA_{0};
    uint32_t routedStages_{0};
    uint32_t msEdges_{0};
    std::array<uint32_t, Program::kViewCount> roots_{};
    bool active_{false};
    bool launchFailed_{false};
};

namespace detail {

template <typename Program, HcclDataType DataType = HCCL_DATA_TYPE_FP16, bool Partitioned = false>
struct CcuCollectiveMission {
    using Registered = CcuRegisteredProgram<Program, DataType, Partitioned>;
    static constexpr bool kSupportsQueue = false;

    static bool Supports(const CcuDevice& device, const CcuRegisterArgs& args)
    {
        return device.RankSize() <= kCcuProgramMaxRanks && (!Registered::NeedsPayload() || args.maxPayloadBytes != 0);
    }

    static std::optional<Registered> Register(CcuDevice& device, const CcuRegisterArgs& args)
    {
        return Registered::Create(device, args);
    }
};

} // namespace detail

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_PROGRAM_REGISTER_HPP
