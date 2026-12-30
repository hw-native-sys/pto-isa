/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PROGRAM_KERNEL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PROGRAM_KERNEL_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_program_kernel.hpp is a host-only header and cannot be included in device code."
#endif

#include <array>
#include <limits>
#include <tuple>
#include <vector>
#include "pto/comm/async/ccu/ccu_resources.hpp"
#include "pto/comm/async/ccu/ccu_program_work_item.hpp"

namespace pto::comm::ccu {

namespace detail {

template <typename Program>
inline std::optional<Program>& FusionProgramSlot()
{
    static thread_local std::optional<Program> program;
    return program;
}

template <typename Program>
inline std::optional<CcuFusionConfig>& FusionConfigSlot()
{
    static thread_local std::optional<CcuFusionConfig> config;
    return config;
}

template <typename Program>
inline CcuEventHandle& FusionEntryGateSlot()
{
    static thread_local CcuEventHandle handle = 0;
    return handle;
}

template <typename Program>
inline CcuResult SynthesizeFusion(
    const Program& program, const CcuFusionConfig& config, CcuEventHandle entryGate, bool mappedParameters,
    bool indirectLaunch)
{
    try {
        CcuFusionRuntime runtime(config, entryGate, mappedParameters, indirectLaunch);
        runtime.PrepareProgram(program);
        runtime.EmitWorkItems(program);
        if (runtime.Failed() || runtime.StageCount() == 0) {
            std::fprintf(
                stderr, "[CCU_FUSION/synth] program failed=%d stages=%zu\n", static_cast<int>(runtime.Failed()),
                runtime.StageCount());
            return CcuResult::CCU_E_INTERNAL;
        }
        std::fprintf(stderr, "[CCU_FUSION/synth] stages=%zu\n", runtime.StageCount());
        return CcuResult::CCU_SUCCESS;
    } catch (const accu::detail::CcuException& ex) {
        std::fprintf(stderr, "[CCU_FUSION/synth] CcuException: %s\n", ex.what());
        return CcuResult::CCU_E_INTERNAL;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[CCU_FUSION/synth] std::exception: %s\n", ex.what());
        return CcuResult::CCU_E_INTERNAL;
    } catch (...) {
        std::fprintf(stderr, "[CCU_FUSION/synth] unknown exception\n");
        return CcuResult::CCU_E_INTERNAL;
    }
}

template <typename Program>
inline CcuResult FusionSynthEntry()
{
    const auto& program = FusionProgramSlot<Program>();
    const auto& config = FusionConfigSlot<Program>();
    const auto entryGate = FusionEntryGateSlot<Program>();
    if (!program || !config || entryGate == 0) {
        return CcuResult::CCU_E_INTERNAL;
    }
    const auto& policy = config->WorkItemPolicy();
    return SynthesizeFusion(*program, *config, entryGate, policy.parameterXN != 0, policy.launchArgsVA != 0);
}

template <typename Program>
struct CcuFusionResourceQuery {
    const Program& program;
    const CcuFusionConfig& config;
    bool mappedParameters;
    bool indirectLaunch;

    static CcuResult Synthesize(const CcuFusionResourceQuery* query)
    {
        // The query uses a scratch CKE and XNs. The selected die supplies the mapped resources.
        return SynthesizeFusion(query->program, query->config, 0, query->mappedParameters, query->indirectLaunch);
    }

    CcuResult OnDie(uint32_t die) const
    {
        const void* args[] = {this};
        return QueryCcuKernelResources(die, reinterpret_cast<const void*>(&Synthesize), args, 1);
    }
};

} // namespace detail

struct CcuBuiltFusedMicrocode {
    CcuInsHandle ccuIns{0};
    CcuKernelHandle handle{0};
    CcuGateDescriptor entryGate{};
    bool pendingDownload{false};

    CcuBuiltFusedMicrocode() = default;
    CcuBuiltFusedMicrocode(const CcuBuiltFusedMicrocode&) = delete;
    CcuBuiltFusedMicrocode& operator=(const CcuBuiltFusedMicrocode&) = delete;
    CcuBuiltFusedMicrocode(CcuBuiltFusedMicrocode&& other) noexcept
        : ccuIns(std::exchange(other.ccuIns, 0)),
          handle(std::exchange(other.handle, 0)),
          entryGate(other.entryGate),
          pendingDownload(std::exchange(other.pendingDownload, false))
    {}
    CcuBuiltFusedMicrocode& operator=(CcuBuiltFusedMicrocode&& other) noexcept
    {
        if (this != &other) {
            AbortPendingDownload();
            ccuIns = std::exchange(other.ccuIns, 0);
            handle = std::exchange(other.handle, 0);
            entryGate = other.entryGate;
            pendingDownload = std::exchange(other.pendingDownload, false);
        }
        return *this;
    }
    ~CcuBuiltFusedMicrocode() { AbortPendingDownload(); }

    bool Generated() const { return pendingDownload && handle != 0; }

    void AbortPendingDownload()
    {
        if (!pendingDownload || ccuIns == 0) {
            return;
        }
        (void)HcommCcuKernelRegisterEnd(ccuIns);
        pendingDownload = false;
    }
};

namespace detail {

template <typename Program>
inline CcuResult ResolveTypedFusionInstance(
    HcclComm comm, const CcuFusionConfig& config, const Program& program, CcuInsHandle& ccuIns, uint32_t& dieId)
{
    if (ccuIns == 0) {
        std::optional<uint32_t> channelDie;
        auto status = QueryCcuChannelsDie(config.Channels(), channelDie);
        if (status == CcuResult::CCU_SUCCESS) {
            const auto& policy = config.WorkItemPolicy();
            const detail::CcuFusionResourceQuery<Program> query{
                program, config, policy.parameterXN != 0, policy.launchArgsVA != 0};
            status = detail::ResolveCcuKernelDie(
                channelDie, [&query](uint32_t candidate) { return query.OnDie(candidate); }, dieId);
            if (status == CcuResult::CCU_SUCCESS && policy.parameterXN != 0 && policy.dieId != dieId) {
                return CcuResult::CCU_E_PARA;
            }
        }
        if (status == CcuResult::CCU_SUCCESS) {
            status = BindActiveCcuInstance(comm, dieId);
        }
        if (status == CcuResult::CCU_SUCCESS) {
            status = QueryPrimaryCcuIns(comm, &ccuIns);
        }
        if (status != CcuResult::CCU_SUCCESS) {
            return status;
        }
    }
    return CcuResult::CCU_SUCCESS;
}

template <typename Program>
inline CcuResult PrepareTypedFusionEntry(
    const CcuFusionConfig& config, const Program& program, CcuInsHandle ccuIns, uint32_t dieId,
    CcuBuiltFusedMicrocode* outBuilt, CcuEventHandle& entryHandle)
{
    entryHandle = 0;
    auto cret = HcommCcuEventAlloc(ccuIns, static_cast<uint8_t>(dieId), 1, &entryHandle);
    if (cret != CcuResult::CCU_SUCCESS || entryHandle == 0) {
        std::fprintf(stderr, "[CCU_FUSION] HcommCcuEventAlloc entry failed: %d\n", static_cast<int>(cret));
        entryHandle = 0;
        return cret != CcuResult::CCU_SUCCESS ? cret : CcuResult::CCU_E_INTERNAL;
    }
    uint64_t entryVa = 0;
    cret = HcommCcuEventGetAddr(entryHandle, 0, &entryVa);
    if (cret != CcuResult::CCU_SUCCESS || entryVa == 0) {
        std::fprintf(stderr, "[CCU_FUSION] HcommCcuEventGetAddr entry failed: %d\n", static_cast<int>(cret));
        entryHandle = 0;
        return cret != CcuResult::CCU_SUCCESS ? cret : CcuResult::CCU_E_INTERNAL;
    }
    outBuilt->entryGate = CcuGateDescriptor{
        entryVa, dieId, std::numeric_limits<uint32_t>::max(), program.template KernelArg<0>().gateMask, 0};
    detail::FusionConfigSlot<Program>() = std::optional<CcuFusionConfig>(config);
    detail::FusionProgramSlot<Program>() = program;

    return CcuResult::CCU_SUCCESS;
}

} // namespace detail

template <typename Program>
inline CcuResult BuildTypedFusedCcuMicrocode(
    HcclComm comm, const CcuFusionConfig& config, const Program& program, CcuBuiltFusedMicrocode* outBuilt,
    const char* kernelName)
{
    if (outBuilt == nullptr) {
        return CcuResult::CCU_E_PTR;
    }
    *outBuilt = CcuBuiltFusedMicrocode{};

    CcuInsHandle ccuIns = config.WorkItemPolicy().instance;
    uint32_t dieId = config.WorkItemPolicy().dieId;
    auto status = detail::ResolveTypedFusionInstance(comm, config, program, ccuIns, dieId);
    if (status != CcuResult::CCU_SUCCESS) {
        return status;
    }
    if (dieId > std::numeric_limits<uint8_t>::max()) {
        return CcuResult::CCU_E_PARA;
    }
    auto& entryHandle = detail::FusionEntryGateSlot<Program>();
    auto cret = detail::PrepareTypedFusionEntry(config, program, ccuIns, dieId, outBuilt, entryHandle);
    if (cret != CcuResult::CCU_SUCCESS) {
        return cret;
    }
    cret = HcommCcuKernelRegisterStart(ccuIns);
    if (cret != CcuResult::CCU_SUCCESS) {
        std::fprintf(stderr, "[CCU_FUSION] HcommCcuKernelRegisterStart failed: %d\n", static_cast<int>(cret));
        entryHandle = 0;
        return cret;
    }

    auto synth = &detail::FusionSynthEntry<Program>;
    CcuKernelHandle handle = 0;
    CcuResult regRet =
        HcommCcuKernelRegister(ccuIns, dieId, kernelName, reinterpret_cast<const void*>(synth), nullptr, 0, &handle);
    if (regRet != CcuResult::CCU_SUCCESS) {
        std::fprintf(stderr, "[CCU_FUSION] HcommCcuKernelRegister (generate) failed: %d\n", static_cast<int>(regRet));
        (void)HcommCcuKernelRegisterEnd(ccuIns);
        entryHandle = 0;
        return regRet;
    }

    outBuilt->ccuIns = ccuIns;
    outBuilt->handle = handle;
    outBuilt->pendingDownload = true;
    std::fprintf(
        stderr, "[CCU_FUSION] microcode generated via HCOMM (pending RegisterEnd download) handle=%llu\n",
        static_cast<unsigned long long>(handle));
    return CcuResult::CCU_SUCCESS;
}

inline CcuResult RegisterFusedCcuMicrocode(
    CcuBuiltFusedMicrocode& built, CcuKernelHandle* outHandle, CcuGateDescriptor* outEntryGate)
{
    if (outHandle == nullptr || outEntryGate == nullptr) {
        return CcuResult::CCU_E_PTR;
    }
    if (!built.Generated()) {
        std::fprintf(stderr, "[CCU_FUSION] Register download requires generated microcode\n");
        return CcuResult::CCU_E_PARA;
    }

    CcuResult endRet = HcommCcuKernelRegisterEnd(built.ccuIns);
    built.pendingDownload = false;
    if (endRet != CcuResult::CCU_SUCCESS) {
        std::fprintf(
            stderr, "[CCU_FUSION] HcommCcuKernelRegisterEnd (download) failed: %d\n", static_cast<int>(endRet));
        return endRet;
    }

    *outEntryGate = built.entryGate;
    *outHandle = built.handle;
    return CcuResult::CCU_SUCCESS;
}

template <typename Op_, typename KernelArg_>
struct CcuFusionStage {
    using Op = Op_;
    using KernelArg = KernelArg_;
};

using CcuReduceStage = CcuFusionStage<CcuReduceOp, CcuReduceStageArg>;
using CcuBroadcastStage = CcuFusionStage<CcuBroadcastOp, CcuBroadcastStageArg>;
using CcuGatherStage = CcuFusionStage<CcuGatherOp, CcuGatherStageArg>;
using CcuScatterStage = CcuFusionStage<CcuScatterOp, CcuScatterStageArg>;
template <CcuFusionOpKind Kind>
struct CcuRoutedStage : CcuFusionStage<CcuRoutedOp<Kind>, CcuRoutedKernelArg> {};

template <typename... Stages>
class CcuTypedFusionProgram {
public:
    static_assert(sizeof...(Stages) > 0, "CcuTypedFusionProgram requires at least one Stage");
    static_assert(
        (std::is_base_of<CcuRootedStageArgBase, typename Stages::KernelArg>::value && ...),
        "Every CcuFusion Stage::KernelArg must derive from CcuRootedStageArgBase");

    explicit CcuTypedFusionProgram(typename Stages::KernelArg... kernelArgs) : kernelArgs_(std::move(kernelArgs)...) {}

    void operator()(CcuFusionRuntime& runtime) const { CallStages(runtime, std::index_sequence_for<Stages...>{}); }

    template <size_t I>
    const auto& KernelArg() const
    {
        static_assert(I < sizeof...(Stages), "CcuTypedFusionProgram stage index is out of range");
        return std::get<I>(kernelArgs_);
    }

private:
    template <size_t I>
    void CallStage(CcuFusionRuntime& runtime) const
    {
        using Stage = typename std::tuple_element<I, std::tuple<Stages...>>::type;
        runtime.Call<typename Stage::Op>(std::get<I>(kernelArgs_));
    }

    template <size_t... I>
    void CallStages(CcuFusionRuntime& runtime, std::index_sequence<I...>) const
    {
        (CallStage<I>(runtime), ...);
    }

    std::tuple<typename Stages::KernelArg...> kernelArgs_;
};

template <typename... Stages>
class CcuFusion;

template <typename... Stages>
class CcuRegisteredFusion {
public:
    static constexpr size_t kStageCount = sizeof...(Stages);

    bool Valid() const { return valid_ && config_.has_value(); }
    CcuKernelHandle Handle() const { return handle_; }

    const CcuGateDescriptor& EntryGate() const { return entryGate_; }

private:
    friend class CcuFusion<Stages...>;

    CcuKernelHandle handle_{0};
    CcuGateDescriptor entryGate_{};
    std::array<uint64_t, kStageCount> payloadBytes_{};
    std::optional<CcuFusionConfig> config_;
    bool valid_{false};
};

template <typename... Stages>
class CcuFusion {
public:
    static_assert(sizeof...(Stages) > 0, "CcuFusion requires at least one Stage");
    static_assert(sizeof...(Stages) <= 32, "CcuFusion supports at most 32 stages");
    static_assert(
        (std::is_base_of<CcuRootedStageArgBase, typename Stages::KernelArg>::value && ...),
        "Every CcuFusion Stage::KernelArg must derive from CcuRootedStageArgBase");

    using Program = CcuTypedFusionProgram<Stages...>;
    static constexpr size_t kStageCount = sizeof...(Stages);
    using TaskArgs = std::array<CcuStageTaskArg, kStageCount>;
    using Registered = CcuRegisteredFusion<Stages...>;

    CcuFusion(const CcuFusionConfig& config, typename Stages::KernelArg... kernelArgs)
        : config_(config), program_(std::move(kernelArgs)...)
    {}

    static CcuFusion FromKernelArgs(const CcuFusionConfig& config, const std::array<CcuKernelArg, kStageCount>& args)
    {
        return FromKernelArgs(config, args, std::index_sequence_for<Stages...>{});
    }

    CcuResult QueryResources(uint32_t die, bool mappedParameters, bool indirectLaunch) const
    {
        const detail::CcuFusionResourceQuery<Program> query{program_, config_, mappedParameters, indirectLaunch};
        return query.OnDie(die);
    }

    static constexpr std::array<bool, kStageCount> kExportsMs{detail::CanExportMsChunk<typename Stages::Op>::value...};
    static constexpr std::array<bool, kStageCount> kConsumesMs{
        detail::CanConsumeMsChunk<typename Stages::Op>::value...};

    using BuiltMicrocode = CcuBuiltFusedMicrocode;

    CcuResult Build(HcclComm comm, BuiltMicrocode* outBuilt, const char* kernelName = "pto_ccu_fused_kernel") const
    {
        if (outBuilt == nullptr) {
            return CcuResult::CCU_E_PTR;
        }
        CcuResult ret = ValidateConfig(config_);
        if (ret != CcuResult::CCU_SUCCESS) {
            return ret;
        }
        return BuildTypedFusedCcuMicrocode(comm, config_, program_, outBuilt, kernelName);
    }

    CcuResult Register(BuiltMicrocode& built, Registered* out) const
    {
        if (out == nullptr) {
            return CcuResult::CCU_E_PTR;
        }
        Registered candidate;
        CcuResult ret = RegisterFusedCcuMicrocode(built, &candidate.handle_, &candidate.entryGate_);
        detail::FusionEntryGateSlot<Program>() = 0;
        if (ret != CcuResult::CCU_SUCCESS) {
            return ret;
        }
        candidate.config_ = config_;
        FillRegistrationMetadata(candidate, std::index_sequence_for<Stages...>{});
        candidate.valid_ = true;
        *out = std::move(candidate);
        return CcuResult::CCU_SUCCESS;
    }

    CcuResult Register(HcclComm comm, Registered* out, const char* kernelName = "pto_ccu_fused_kernel") const
    {
        BuiltMicrocode built;
        CcuResult ret = Build(comm, &built, kernelName);
        if (ret != CcuResult::CCU_SUCCESS) {
            return ret;
        }
        return Register(built, out);
    }

    CcuResult Launch(
        ThreadHandle threadHandle, const Registered& registered, const TaskArgs& taskArgs, uint64_t rowsVA,
        uint64_t launchCompletionVA) const
    {
        std::vector<uint64_t> args;
        const auto status = PrepareLaunch(registered, taskArgs, rowsVA, launchCompletionVA, 0, args);
        return status == CcuResult::CCU_SUCCESS ? LaunchPrepared(threadHandle, registered, args) : status;
    }

    CcuResult PrepareLaunch(
        const Registered& registered, const TaskArgs& taskArgs, uint64_t rowsVA, uint64_t launchCompletionVA,
        uint64_t decisionVA, std::vector<uint64_t>& args) const
    {
        if (!registered.Valid() || launchCompletionVA == 0 || launchCompletionVA % alignof(uint64_t) != 0) {
            return CcuResult::CCU_E_PARA;
        }
        const auto& config = *registered.config_;
        const auto& policy = config.WorkItemPolicy();
        if (policy.parameterXN == 0 && rowsVA == 0) {
            std::fprintf(stderr, "[CCU_FUSION/launch] missing work-item descriptor table\n");
            return CcuResult::CCU_E_PARA;
        }

        if (policy.partitioned != (decisionVA != 0)) {
            return CcuResult::CCU_E_PARA;
        }
        args.clear();
        constexpr int kStageAddressArrays = 2;
        constexpr int kTaskControlWords = 3;
        args.reserve((kStageAddressArrays * kStageCount + 1) * config.RankSize() + kTaskControlWords);
        CcuResult ret = PackStages(registered, taskArgs, rowsVA, args);
        if (ret != CcuResult::CCU_SUCCESS) {
            return ret;
        }
        if (policy.launchArgsVA != 0) {
            const size_t bytes = args.size() * sizeof(uint64_t);
            if (aclrtMemcpy(
                    reinterpret_cast<void*>(policy.launchArgsVA), bytes, args.data(), bytes,
                    ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
                return CcuResult::CCU_E_INTERNAL;
            }
            args.assign(1, policy.launchArgsVA);
            if (policy.parameterXN == 0) {
                args.push_back(rowsVA);
            }
        }
        args.push_back(launchCompletionVA);
        if (decisionVA != 0) {
            args.push_back(decisionVA);
        }
        return CcuResult::CCU_SUCCESS;
    }

    static CcuResult LaunchPrepared(
        ThreadHandle threadHandle, const Registered& registered, const std::vector<uint64_t>& packedArgs)
    {
        return (!registered.Valid() || packedArgs.empty()) ?
                   CcuResult::CCU_E_PARA :
                   HcommCcuKernelLaunch(
                       threadHandle, registered.handle_, packedArgs.data(), static_cast<uint32_t>(packedArgs.size()));
    }

private:
    template <size_t... I>
    static CcuFusion FromKernelArgs(
        const CcuFusionConfig& config, const std::array<CcuKernelArg, kStageCount>& args, std::index_sequence<I...>)
    {
        return CcuFusion(config, typename Stages::KernelArg(args[I])...);
    }

    static CcuResult ValidateConfig(const CcuFusionConfig& config)
    {
        if (config.RankSize() == 0 || config.RankSize() > kCcuProgramMaxRanks || config.RankId() >= config.RankSize()) {
            std::fprintf(stderr, "[CCU_FUSION/config] invalid rank=%u/%u\n", config.RankId(), config.RankSize());
            return CcuResult::CCU_E_PARA;
        }
        const auto& policy = config.WorkItemPolicy();
        const uint32_t expectedStride = policy.routedStages == 0 ? CcuProgramRowStride(policy.stageOffsetCount) :
                                                                   CcuRoutedProgramRowStride(policy.stageOffsetCount);
        if (policy.descriptorStride != expectedStride ||
            (policy.routedStages != 0 && (policy.stageOffsetCount != kStageCount || policy.parameterXN != 0)) ||
            (policy.stageOffsetCount != 0 && policy.stageOffsetCount != kStageCount)) {
            return CcuResult::CCU_E_PARA;
        }
        if (config.Channels().size() != static_cast<size_t>(config.RankSize() - 1) ||
            config.ChunkPolicy().parallelChunks < kMinLoopCount ||
            config.ChunkPolicy().parallelChunks > kMaxParallelChunks || config.ChunkPolicy().chunkBytes < CCU_MS_SIZE ||
            config.ChunkPolicy().chunkBytes > CCU_MS_INTERLEAVE * CCU_MS_SIZE ||
            config.ChunkPolicy().chunkBytes % CCU_MS_SIZE != 0) {
            std::fprintf(
                stderr, "[CCU_FUSION/config] channels=%zu rankSize=%u parallelChunks=%u chunkBytes=%u\n",
                config.Channels().size(), config.RankSize(), config.ChunkPolicy().parallelChunks,
                config.ChunkPolicy().chunkBytes);
            return CcuResult::CCU_E_PARA;
        }
        return CcuResult::CCU_SUCCESS;
    }

    CcuResult PackStages(
        const Registered& registered, const TaskArgs& taskArgs, uint64_t rowsVA, std::vector<uint64_t>& args) const
    {
        const CcuFusionConfig& config = *registered.config_;
        const auto& policy = config.WorkItemPolicy();
        for (size_t stage = 0; stage < taskArgs.size(); ++stage) {
            const auto& task = taskArgs[stage];
            if (task.length != registered.payloadBytes_[stage]) {
                std::fprintf(
                    stderr, "[CCU_FUSION/launch] stage=%zu payload length mismatch: expected=%llu actual=%llu\n", stage,
                    static_cast<unsigned long long>(registered.payloadBytes_[stage]),
                    static_cast<unsigned long long>(task.length));
                return CcuResult::CCU_E_PARA;
            }
            if (task.peerCount != config.RankSize()) {
                std::fprintf(
                    stderr, "[CCU_FUSION/launch] stage=%zu peerCount=%u != rankSize=%u\n", stage, task.peerCount,
                    config.RankSize());
                return CcuResult::CCU_E_PARA;
            }
            if (((policy.routedStages >> stage) & 1u) == 0) {
                if (stage == 0 || ((policy.msEdges >> (stage - 1)) & 1u) == 0) {
                    args.insert(args.end(), task.peerInput, task.peerInput + task.peerCount);
                }
                if (((policy.msEdges >> stage) & 1u) == 0) {
                    args.insert(args.end(), task.peerOutput, task.peerOutput + task.peerCount);
                }
            }
            if (stage == 0) {
                args.insert(args.end(), task.peerToken, task.peerToken + task.peerCount);
                if (policy.parameterXN == 0 && policy.launchArgsVA == 0) {
                    args.push_back(rowsVA);
                }
            }
        }
        return CcuResult::CCU_SUCCESS;
    }

    template <size_t... I>
    void FillRegistrationMetadata(Registered& registered, std::index_sequence<I...>) const
    {
        ((registered.payloadBytes_[I] = program_.template KernelArg<I>().payloadBytes), ...);
    }

    CcuFusionConfig config_;
    Program program_;
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_PROGRAM_KERNEL_HPP
