/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PROGRAM_WORK_ITEM_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PROGRAM_WORK_ITEM_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>

#include "pto/comm/async/ccu/ccu_broadcast_kernel.hpp"
#include "pto/comm/async/ccu/ccu_program_config.hpp"
#include "pto/comm/async/ccu/ccu_program_stage.hpp"
#include "pto/comm/async/ccu/ccu_gather_kernel.hpp"
#include "pto/comm/async/ccu/ccu_reduce_kernel.hpp"
#include "pto/comm/async/ccu/ccu_routed_ops.hpp"
#include "pto/comm/async/ccu/ccu_scatter_kernel.hpp"

namespace pto::comm::ccu {

class CcuFusionRuntime {
public:
    CcuFusionRuntime(
        const CcuFusionConfig& config, CcuEventHandle entryGate, bool mappedParameters, bool indirectLaunch)
        : rankId_(config.RankId()),
          rankSize_(config.RankSize()),
          descriptorStride_(config.WorkItemPolicy().descriptorStride),
          partitioned_(config.WorkItemPolicy().partitioned),
          msEdges_(config.WorkItemPolicy().msEdges),
          stageOffsetCount_(config.WorkItemPolicy().stageOffsetCount),
          routedStages_(config.WorkItemPolicy().routedStages),
          parameterXN_(config.WorkItemPolicy().parameterXN),
          adaptiveMode_(config.WorkItemPolicy().adaptiveMode),
          mappedParameters_(mappedParameters),
          indirectLaunch_(indirectLaunch),
          stageRuntime_(config, entryGate, failed_)
    {
        if (rankSize_ == 0 || rankSize_ > kCcuProgramMaxRanks) {
            failed_ = true;
            std::fprintf(
                stderr, "[CCU_FUSION/rt] rank=%u invalid rankSize=%u (max %u)\n", rankId_, rankSize_,
                kCcuProgramMaxRanks);
        }
        const bool validRankSize = rankSize_ > 0 && rankSize_ <= kCcuProgramMaxRanks;
        if (validRankSize && config.Channels().size() != static_cast<size_t>(rankSize_ - 1)) {
            failed_ = true;
            std::fprintf(
                stderr, "[CCU_FUSION/rt] rank=%u channels=%zu != rankSize-1=%u\n", rankId_, config.Channels().size(),
                rankSize_ - 1);
        }
        const auto& chunkPolicy = config.ChunkPolicy();
        if (chunkPolicy.parallelChunks < kMinLoopCount || chunkPolicy.parallelChunks > kMaxParallelChunks) {
            failed_ = true;
            std::fprintf(
                stderr, "[CCU_FUSION/rt] rank=%u invalid parallelChunks=%u (expected %u..%u)\n", rankId_,
                chunkPolicy.parallelChunks, kMinLoopCount, kMaxParallelChunks);
        }
        stageRuntime_.Reserve();
    }

    CcuFusionRuntime(const CcuFusionRuntime&) = delete;
    CcuFusionRuntime& operator=(const CcuFusionRuntime&) = delete;

    template <typename Op, typename Arg>
    size_t Call(const Arg& arg)
    {
        return stageRuntime_.Call<Op>(
            arg, mode_ == Mode::Prepare, routedStatus_ ? &*routedStatus_ : nullptr,
            [this](CcuStageRuntimeVars& vars, size_t stageIdx) { LoadStageLaunchArgs(vars, stageIdx); });
    }

    bool Failed() const { return failed_; }
    size_t StageCount() const { return stageRuntime_.Count(); }

    template <typename Program>
    void PrepareProgram(const Program& program)
    {
        mode_ = Mode::Prepare;
        stageRuntime_.ResetCursor();
        if (routedStages_ != 0) {
            routedStatus_.emplace();
        }
        program(*this);
        stageRuntime_.PlanMsHandoff();
        if (failed_ || StageCount() == 0) {
            failed_ = true;
            return;
        }
        const uint32_t words = CcuProgramRowWords(stageOffsetCount_);
        if (parameterXN_ != 0) {
            sharedWorkDescriptor_ = std::make_unique<accu::Array<accu::Variable>>(parameterXN_, words);
        } else {
            sharedWorkDescriptor_ = std::make_unique<accu::Array<accu::Variable>>(words);
        }
        if (!mappedParameters_) {
            nextWorkItemDescAddr_ = stageRuntime_.Records().front().vars.workItemTableAddr;
        }
    }

    template <typename Program>
    void EmitWorkItems(const Program& program)
    {
        if (failed_) {
            return;
        }

        launchCompletionAddr_.emplace();
        detail::RequireCcuSuccess(
            accu::LoadArg(*launchCompletionAddr_, nextLaunchArgIndex_++),
            "CCU fusion LoadArg completion address failed");
        completionCounter_ = 0;
        completionStep_ = routedStages_ == 0 ? 1u : sizeof(uint64_t);
        descriptorStrideVar_ = descriptorStride_;

        mode_ = Mode::Emit;
        if (partitioned_) {
            // No entry waits, peer barriers or payload accesses before every
            // local kernel has been enqueued. Cancel exits without a doorbell.
            accu::Variable address, decision;
            detail::RequireCcuSuccess(
                accu::LoadArg(address, nextLaunchArgIndex_++), "CCU LoadArg partition decision failed");
            CCU_DO { detail::RequireCcuSuccess(accu::Load(address, decision), "CCU Load partition decision failed"); }
            CCU_WHILE(decision == kPartitionPending);
            CCU_IF(decision == kPartitionRun) { EmitLoop(program); }
        } else {
            EmitLoop(program);
        }
    }

private:
    template <typename Program>
    void EmitLoop(const Program& program)
    {
        CCU_DO { EmitOneWorkItem(program); }
        CCU_WHILE(workItemEnd_ == static_cast<uint64_t>(0));
    }

    using StageRec = detail::CcuFusionStageRuntime::StageRec;

    enum class Mode {
        Prepare,
        Emit,
    };

    template <typename Program>
    void EmitOneWorkItem(const Program& program)
    {
        auto& stages = stageRuntime_.Records();
        const auto& entry = stages.front();
        detail::RequireCcuSuccess(
            accu::EventWait(*entry.vars.gateEvent, static_cast<uint16_t>(entry.gateMask)),
            "CCU fusion submission EventWait failed");
        if (!mappedParameters_) {
            detail::RequireCcuSuccess(
                accu::Load(nextWorkItemDescAddr_, *sharedWorkDescriptor_, CcuProgramRowWords(stageOffsetCount_)),
                "CCU fusion Load shared work-item descriptor failed");
        }
        workItemEnd_ = (*sharedWorkDescriptor_)[6];
        for (size_t stage = 0; stage < stages.size(); ++stage) {
            BindStageDescriptor(stages[stage], stage);
        }
        if (routedStatus_) {
            *routedStatus_ = kP2pSuccess;
        }
        stageRuntime_.ResetCursor();
        program(*this);
        if (stageRuntime_.EmittedCount() != stages.size()) {
            failed_ = true;
        }
        if (routedStatus_) {
            detail::RequireCcuSuccess(
                accu::Store(*launchCompletionAddr_, *routedStatus_), "CCU route Store completion failed");
            *launchCompletionAddr_ = *launchCompletionAddr_ + completionStep_;
        } else {
            completionCounter_ = completionCounter_ + completionStep_;
            detail::RequireCcuSuccess(
                accu::Store(*launchCompletionAddr_, completionCounter_), "CCU fusion Store completion counter failed");
        }
        if (!mappedParameters_) {
            nextWorkItemDescAddr_ = nextWorkItemDescAddr_ + descriptorStrideVar_;
        }
    }

    void BindStageDescriptor(StageRec& rec, size_t stageIdx)
    {
        CcuStageRuntimeVars& sv = rec.vars;
        if (sv.routeAddr) {
            accu::Variable offset;
            offset = CcuProgramRowStride(stageOffsetCount_) + stageIdx * sizeof(CcuP2pRoutedRequest);
            *sv.routeAddr = nextWorkItemDescAddr_ + offset;
            return;
        }
        auto& descriptor = *sharedWorkDescriptor_;
        if (stageOffsetCount_ != 0) {
            sv.workOffset = descriptor[kCcuProgramWords + 2 * stageIdx];
            *sv.workOutputOffset = descriptor[kCcuProgramWords + 2 * stageIdx + 1];
        } else {
            if (stageIdx == 0) {
                sv.workOffset = descriptor[0];
            } else {
                sv.workOffset = uint64_t{0};
            }
            if (stageIdx + 1 == StageCount()) {
                *sv.workOutputOffset = descriptor[7];
            } else {
                *sv.workOutputOffset = uint64_t{0};
            }
        }
        if (adaptiveMode_ != CcuAdaptiveLoopMode::None) {
            sv.fullParallelParam = &descriptor[1];
            if (adaptiveMode_ == CcuAdaptiveLoopMode::DirectDynamicGrain) {
                sv.dynamicGrain = &descriptor[0];
                sv.dynamicOffsetParam = &descriptor[7];
            }
        }
        sv.transferAddrOffset = descriptor[2];
        sv.transferLoopCount = descriptor[3];
        sv.transferParallelParam = descriptor[4];
        sv.transferResidual = descriptor[5];
    }

    void LoadPeerArg(accu::Variable& arg)
    {
        if (launchArgsAddr_) {
            detail::RequireCcuSuccess(accu::Load(*launchArgsAddr_, arg), "CCU fusion Load peer argument failed");
            *launchArgsAddr_ = *launchArgsAddr_ + *launchArgStep_;
        } else {
            detail::RequireCcuSuccess(accu::LoadArg(arg, nextLaunchArgIndex_++), "CCU fusion LoadArg peer failed");
        }
    }

    void LoadStageLaunchArgs(CcuStageRuntimeVars& sv, size_t index)
    {
        const bool firstStage = index == 0;
        if (firstStage && indirectLaunch_) {
            launchArgsAddr_.emplace();
            launchArgStep_.emplace();
            *launchArgStep_ = sizeof(uint64_t);
            detail::RequireCcuSuccess(
                accu::LoadArg(*launchArgsAddr_, nextLaunchArgIndex_++), "CCU fusion LoadArg argument table failed");
        }
        for (uint32_t r = 0; r < rankSize_ && !sv.routeAddr; ++r) {
            if (firstStage || ((msEdges_ >> (index - 1)) & 1u) == 0) {
                LoadPeerArg(sv.input[r]);
            } else {
                sv.input[r] = uint64_t{0};
            }
        }
        for (uint32_t r = 0; r < rankSize_ && !sv.routeAddr; ++r) {
            if (((msEdges_ >> index) & 1u) == 0) {
                LoadPeerArg(sv.output[r]);
            } else {
                sv.output[r] = uint64_t{0};
            }
        }
        if (firstStage) {
            for (auto& token : sv.token) {
                LoadPeerArg(token);
            }
            if (!mappedParameters_) {
                detail::RequireCcuSuccess(
                    accu::LoadArg(sv.workItemTableAddr, nextLaunchArgIndex_++), "CCU LoadArg rows failed");
            }
        } else {
            for (uint32_t r = 0; r < rankSize_; ++r) {
                sv.token[r] = stageRuntime_.Records().front().vars.token[r];
            }
        }
        sv.workOutputOffset.emplace();
    }

    uint32_t rankId_{0};
    uint32_t rankSize_{1};
    uint32_t descriptorStride_{kCcuProgramRowStride<0>};
    uint32_t nextLaunchArgIndex_{0};
    Mode mode_{Mode::Prepare};
    bool partitioned_{false};
    uint32_t msEdges_{0};
    uint32_t stageOffsetCount_{0};
    uint32_t routedStages_{0};
    std::optional<accu::Variable> routedStatus_;
    CcuVariableHandle parameterXN_{};
    CcuAdaptiveLoopMode adaptiveMode_{CcuAdaptiveLoopMode::None};
    bool mappedParameters_{false};
    bool indirectLaunch_{false};
    std::optional<accu::Variable> launchArgsAddr_;
    std::optional<accu::Variable> launchArgStep_;
    bool failed_{false};
    accu::Variable completionCounter_;
    std::optional<accu::Variable> launchCompletionAddr_;
    accu::Variable completionStep_;
    accu::Variable workItemEnd_;
    accu::Variable descriptorStrideVar_;
    accu::Variable nextWorkItemDescAddr_;
    std::unique_ptr<accu::Array<accu::Variable>> sharedWorkDescriptor_;
    detail::CcuFusionStageRuntime stageRuntime_;
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_PROGRAM_WORK_ITEM_HPP
