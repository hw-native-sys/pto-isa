/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_REGISTER_HPP
#define PTO_COMM_ASYNC_CCU_CCU_REGISTER_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_register.hpp is a host-only header and cannot be included in device code."
#endif

#include <algorithm>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "pto/comm/async/ccu/ccu_device.hpp"
#include "pto/comm/async/ccu/ccu_p2p_kernel.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace pto::comm::ccu {

struct CcuRegisterArgs {
    uint32_t queueDepth{1};  // Applies to the point-to-point mission.
    uint32_t maxRequests{0}; // Zero uses queueDepth.
    uint64_t maxPayloadBytes{0};
    bool useMappedXN{false};
};

} // namespace pto::comm::ccu

#include "pto/comm/async/ccu/ccu_program_register.hpp"

namespace pto::comm::ccu {

struct CcuP2pLaunchArgs {
    std::vector<CcuP2pPeerWindows> peerWindows{};
};

namespace detail {

inline bool IsCcuP2pWindowValid(const CcuP2pWindow& window)
{
    return window.base == 0 ? window.bytes == 0 : window.bytes != 0 && window.base <= UINT64_MAX - window.bytes;
}

} // namespace detail

class CcuRegisteredP2pProgram {
public:
    using LaunchArgs = CcuP2pLaunchArgs;
    CcuRegisteredP2pProgram(CcuRegisteredP2pProgram&&) noexcept = default;
    CcuRegisteredP2pProgram(const CcuRegisteredP2pProgram&) = delete;
    CcuRegisteredP2pProgram& operator=(const CcuRegisteredP2pProgram&) = delete;

    CcuExecContext Context() const
    {
        return CcuExecContext{submitted_ == 0 ? 0 : (storage_[submitted_ - 1].stateVA | kCcuP2pContextTag)};
    }
    // Synchronize after the AIV producers have issued Stop for all submitted launches.
    aclError Synchronize(int32_t timeoutMs)
    {
        const auto result = aclrtSynchronizeStreamWithTimeout(stream_, timeoutMs);
        if (result == ACL_SUCCESS) {
            submitted_ = 0;
        } else {
            failed_ = true;
        }
        return result;
    }

    static std::optional<CcuRegisteredP2pProgram> CreateRouted(
        CcuDevice& device, uint32_t maxRequests, uint8_t queueDepth, uint64_t maxPayloadBytes)
    {
        CcuRegisteredP2pProgram program;
        program.maxRequests_ = maxRequests;
        program.self_ = device.RankId();
        program.ranks_ = device.RankSize();
        program.queueDepth_ = queueDepth;
        program.maxPayloadBytes_ = maxPayloadBytes;
        if (!program.Prepare(device)) {
            return std::nullopt;
        }
        return program;
    }

    CcuResult Launch(const LaunchArgs& args)
    {
        if (failed_) {
            return CcuResult::CCU_E_INTERNAL;
        }
        if (args.peerWindows.size() != ranks_ ||
            std::any_of(args.peerWindows.begin(), args.peerWindows.end(), [](const auto& windows) {
                return !detail::IsCcuP2pWindowValid(windows.payload) || !detail::IsCcuP2pWindowValid(windows.signal);
            })) {
            return CcuResult::CCU_E_PARA;
        }
        if (submitted_ == storage_.size() && !AddStorage(*device_)) {
            return CcuResult::CCU_E_UNAVAIL;
        }
        const auto& slot = storage_[submitted_];
        CcuP2pState state{};
        state.requestVA = slot.requestVA;
        state.completionVA = slot.completionVA;
        state.gateVA = gateVA_;
        state.publishedVA = slot.publishedVA;
        state.maxRequests = maxRequests_;
        state.self = self_;
        state.queueDepth = queueDepth_;
        state.peersVA = slot.peersVA;
        state.maxPayloadBytes = maxPayloadBytes_;
        state.rankSize = ranks_;
        const uint64_t peersBytes = uint64_t{ranks_} * sizeof(CcuP2pPeerWindows);
        if (aclrtMemset(reinterpret_cast<void*>(slot.publishedVA), sizeof(uint64_t), 0, sizeof(uint64_t)) !=
                ACL_SUCCESS ||
            aclrtMemcpy(
                reinterpret_cast<void*>(slot.peersVA), peersBytes, args.peerWindows.data(), peersBytes,
                ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS ||
            aclrtMemset(reinterpret_cast<void*>(slot.completionVA), CompletionBytes(), 0, CompletionBytes()) !=
                ACL_SUCCESS ||
            aclrtMemcpy(
                reinterpret_cast<void*>(slot.stateVA), sizeof(state), &state, sizeof(state),
                ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return CcuResult::CCU_E_INTERNAL;
        }

        const uint64_t taskArgs[] = {slot.requestVA, slot.completionVA, slot.publishedVA, slot.requestToken};
        const auto result = HcommCcuKernelLaunch(thread_, kernel_, taskArgs, kCcuP2pTaskArgCount);
        if (result == CcuResult::CCU_SUCCESS) {
            ++submitted_;
        } else {
            failed_ = true;
        }
        return result;
    }

private:
    struct LaunchStorage {
        uint64_t requestVA{0};
        uint64_t requestToken{0};
        uint64_t completionVA{0};
        uint64_t stateVA{0};
        uint64_t publishedVA{0};
        uint64_t peersVA{0};
    };

    CcuRegisteredP2pProgram() = default;

    uint64_t CompletionBytes() const { return uint64_t{maxRequests_} * sizeof(uint64_t); }

    bool Prepare(CcuDevice& device)
    {
        const detail::CcuP2pRoutedKernelArgs kernelArgs{device.Channels(), self_, 0};
        const void* args[] = {&kernelArgs};
        const auto* synth = reinterpret_cast<const void*>(&detail::CcuP2pRoutedSynth);
        const auto queryResources = [&](uint32_t candidate) {
            return detail::QueryCcuKernelResources(candidate, synth, args, 1);
        };
        uint32_t die = 0;
        if (detail::ResolveCcuKernelDie(device.ChannelDie(), queryResources, die) != CcuResult::CCU_SUCCESS) {
            return false;
        }
        device_ = &device;
        return Build(device, die) && device.CreateStream(stream_) &&
               HcclThreadAcquireWithStream(device.Comm(), COMM_ENGINE_CCU, stream_, 1, &thread_) == HCCL_SUCCESS &&
               AddStorage(device);
    }

    bool AddStorage(CcuDevice& device)
    {
        const uint64_t requestBytes = (uint64_t{maxRequests_} + 1) * sizeof(CcuP2pRoutedRequest);
        constexpr uint64_t alignment = alignof(CcuP2pState);
        const uint64_t stateOffset = requestBytes + (CompletionBytes() + alignment - 1) / alignment * alignment;
        const uint64_t publishedOffset = stateOffset + sizeof(CcuP2pState);
        const uint64_t peersOffset = publishedOffset + alignment;
        const uint64_t bytes = peersOffset + uint64_t{ranks_} * sizeof(CcuP2pPeerWindows);
        LaunchStorage slot;
        if (!device.Alloc(bytes, slot.requestVA) ||
            (ranks_ > 1 && !device.MemToken(slot.requestVA, requestBytes, slot.requestToken))) {
            return false;
        }
        slot.completionVA = slot.requestVA + requestBytes;
        slot.stateVA = slot.requestVA + stateOffset;
        slot.publishedVA = slot.requestVA + publishedOffset;
        slot.peersVA = slot.requestVA + peersOffset;
        storage_.push_back(slot);
        return true;
    }

    bool Build(CcuDevice& device, uint32_t die)
    {
        detail::CcuP2pRoutedKernelArgs kernelArgs{device.Channels(), self_, 0};
        const void* args[] = {&kernelArgs};
        const auto* synth = reinterpret_cast<const void*>(&detail::CcuP2pRoutedSynth);
        HcommCcuResDescHandle desc = 0;
        if (HcommCcuInsResDescCreate(die, &desc) != CcuResult::CCU_SUCCESS) {
            return false;
        }
        CcuInsHandle instance = 0;
        const bool allocated =
            HcommCcuKernelQueryResReq(synth, args, 1, desc) == CcuResult::CCU_SUCCESS &&
            HcommCcuInsResDescSetNum(desc, HCOMM_CCU_RES_TYPE_CCU_THREAD, 1) == CcuResult::CCU_SUCCESS &&
            device.CreateInstance(desc, instance) == CcuResult::CCU_SUCCESS;
        HcommCcuInsResDescDestroy(desc);
        if (!allocated ||
            HcommCcuEventAlloc(instance, static_cast<uint8_t>(die), 1, &kernelArgs.entry) != CcuResult::CCU_SUCCESS ||
            HcommCcuEventGetAddr(kernelArgs.entry, 0, &gateVA_) != CcuResult::CCU_SUCCESS || gateVA_ == 0) {
            return false;
        }
        if (HcommCcuKernelRegisterStart(instance) != CcuResult::CCU_SUCCESS) {
            return false;
        }
        const auto result = HcommCcuKernelRegister(instance, die, "pto_ccu_p2p", synth, args, 1, &kernel_);
        const auto end = HcommCcuKernelRegisterEnd(instance);
        uint32_t count = 0;
        return result == CcuResult::CCU_SUCCESS && end == CcuResult::CCU_SUCCESS &&
               HcommCcuGetTaskArgsNum(kernel_, &count) == CcuResult::CCU_SUCCESS && count == kCcuP2pTaskArgCount;
    }

    uint32_t maxRequests_{0};
    uint32_t self_{0};
    uint32_t ranks_{0};
    aclrtStream stream_{};
    ThreadHandle thread_{};
    CcuKernelHandle kernel_{};
    CcuDevice* device_{nullptr};
    std::vector<LaunchStorage> storage_;
    size_t submitted_{0};
    uint64_t gateVA_{0};
    uint64_t maxPayloadBytes_{0};
    uint8_t queueDepth_{1};
    bool failed_{false};
};

namespace detail {

struct CcuP2pMission {
    using Registered = CcuRegisteredP2pProgram;
    static constexpr bool kSupportsQueue = true;

    static bool Supports(const CcuDevice&, const CcuRegisterArgs& args) { return args.queueDepth <= UINT8_MAX; }

    static std::optional<Registered> Register(CcuDevice& device, const CcuRegisterArgs& args)
    {
        return Registered::CreateRouted(
            device, args.maxRequests, static_cast<uint8_t>(args.queueDepth), args.maxPayloadBytes);
    }
};

template <CcuFusionOpKind Op, typename Stage, uint32_t Root, HcclReduceOp Reduction = HCCL_REDUCE_SUM>
struct CcuSingleStageProgram {
    static_assert(Reduction == HCCL_REDUCE_SUM || Reduction == HCCL_REDUCE_MAX || Reduction == HCCL_REDUCE_MIN);
    using Fusion = CcuFusion<Stage>;
    static constexpr std::array<CcuProgramStage, 1> kStages{{
        {Op, 0, 1, Root, kCcuNoUpstreamEvent, kCcuNoUpstreamEvent, Reduction, false},
    }};
    static constexpr uint32_t kViewCount = 2;
    static constexpr uint32_t kTemporaryCount = 0;
    static constexpr bool kCompact = false;
    static constexpr const char* kKernelName = Stage::Op::kName;
};

} // namespace detail

template <typename... Missions>
class CcuRegisteredKernel {
public:
    template <size_t Index>
    using MissionType = std::tuple_element_t<Index, std::tuple<typename Missions::Registered...>>;

    template <size_t Index = 0>
    MissionType<Index>& Mission()
    {
        return *std::get<Index>(missions_);
    }

    template <size_t Index = 0>
    const MissionType<Index>& Mission() const
    {
        return *std::get<Index>(missions_);
    }

    static std::optional<CcuRegisteredKernel> Create(CcuDevice& device, CcuRegisterArgs args)
    {
        static_assert(sizeof...(Missions) > 0, "CCU kernel requires at least one mission");
        if (args.maxRequests == 0) {
            args.maxRequests = args.queueDepth;
        }
        if (args.queueDepth == 0 || args.queueDepth > args.maxRequests || args.maxRequests == UINT32_MAX ||
            (args.queueDepth > 1 && !(Missions::kSupportsQueue || ...)) || !(Missions::Supports(device, args) && ...) ||
            !device.AcquireChannels()) {
            return std::nullopt;
        }
        CcuRegisteredKernel kernel;
        if (!kernel.RegisterMissions(device, args, std::index_sequence_for<Missions...>{})) {
            return std::nullopt;
        }
        return kernel;
    }

private:
    CcuRegisteredKernel() = default;

    template <size_t... Index>
    bool RegisterMissions(CcuDevice& device, const CcuRegisterArgs& args, std::index_sequence<Index...>)
    {
        return (RegisterMission<Missions, Index>(device, args) && ...);
    }

    template <typename Mission, size_t Index>
    bool RegisterMission(CcuDevice& device, const CcuRegisterArgs& args)
    {
        auto result = Mission::Register(device, args);
        if (!result) {
            return false;
        }
        std::get<Index>(missions_).emplace(std::move(*result));
        return true;
    }

    std::tuple<std::optional<typename Missions::Registered>...> missions_;
};

template <typename... Missions>
struct CcuKernel {
    using Registered = CcuRegisteredKernel<Missions...>;
};

template <HcclReduceOp Op = HCCL_REDUCE_SUM, uint32_t Root = 0, HcclDataType DataType = HCCL_DATA_TYPE_FP16>
inline constexpr CcuKernel<detail::CcuCollectiveMission<
    detail::CcuSingleStageProgram<CcuFusionOpKind::Reduce, CcuReduceStage, Root, Op>, DataType>>
    CcuReduceKernel{};

template <uint32_t Root = 0>
inline constexpr CcuKernel<
    detail::CcuCollectiveMission<detail::CcuSingleStageProgram<CcuFusionOpKind::Broadcast, CcuBroadcastStage, Root>>>
    CcuBroadcastKernel{};

template <uint32_t Root = 0>
inline constexpr CcuKernel<
    detail::CcuCollectiveMission<detail::CcuSingleStageProgram<CcuFusionOpKind::Gather, CcuGatherStage, Root>>>
    CcuGatherKernel{};

template <uint32_t Root = 0>
inline constexpr CcuKernel<
    detail::CcuCollectiveMission<detail::CcuSingleStageProgram<CcuFusionOpKind::Scatter, CcuScatterStage, Root>>>
    CcuScatterKernel{};

template <typename... Missions>
std::optional<CcuRegisteredKernel<Missions...>> RegisterCcu(
    CcuDevice& device, CcuKernel<Missions...>, const CcuRegisterArgs& args = {})
{
    return CcuRegisteredKernel<Missions...>::Create(device, args);
}

template <typename RegisteredProgram>
CcuResult LaunchCcu(RegisteredProgram& registered, const typename RegisteredProgram::LaunchArgs& args)
{
    return registered.Launch(args);
}

template <typename RegisteredProgram>
CcuResult LaunchCcu(
    RegisteredProgram& registered, const typename RegisteredProgram::LaunchArgs& args, uint64_t payloadBytes,
    CcuGateDescriptor& trigger)
{
    return registered.Launch(args, payloadBytes, &trigger);
}

template <typename RegisteredProgram>
CcuResult RelaunchCcu(RegisteredProgram& registered, uint32_t workItemCount)
{
    return registered.Relaunch(workItemCount);
}

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_REGISTER_HPP
