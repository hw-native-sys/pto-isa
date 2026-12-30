/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PROGRAM_STAGE_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PROGRAM_STAGE_HPP

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "pto/comm/async/ccu/ccu_collective_common.hpp"
#include "pto/comm/async/ccu/ccu_program_config.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace pto::comm::ccu::detail {

template <typename Op, typename = void>
struct EmitOnAllRanks : std::false_type {};

template <typename Op>
struct EmitOnAllRanks<Op, std::void_t<decltype(Op::kEmitOnAllRanks)>>
    : std::integral_constant<bool, Op::kEmitOnAllRanks> {};

template <typename Op, typename = void>
struct CanExportMsChunk : std::false_type {};

template <typename Op>
struct CanExportMsChunk<
    Op, std::void_t<decltype(std::declval<Op&>().EmitExporting(
            std::declval<CcuStageRuntimeVars&>(), std::declval<const std::vector<ChannelHandle>&>(),
            std::declval<const CcuMsChunkSink&>()))>> : std::true_type {};

template <typename Op, typename = void>
struct CanConsumeMsChunk : std::false_type {};

template <typename Op>
struct CanConsumeMsChunk<
    Op, std::void_t<decltype(std::declval<Op&>().MakeMsChunkSink(
            std::declval<CcuStageRuntimeVars&>(), std::declval<const std::vector<ChannelHandle>&>()))>>
    : std::true_type {};

class CcuFusionStageRuntime {
public:
    struct StageRec {
        CcuStageRuntimeVars vars;
        uint32_t gateMask{CCU_GATE_MASK};
        uint32_t rootId{0};
        bool usePreSync{false};
        bool emitOnAllRanks{false};
        bool absorbed{false};
        const char* opName{nullptr};
        std::function<void(CcuStageRuntimeVars&)> emit;
        std::function<void(CcuStageRuntimeVars&, const CcuMsChunkSink&)> emitExport;
        std::function<CcuMsChunkSink(CcuStageRuntimeVars&)> makeSink;
    };

    CcuFusionStageRuntime(const CcuFusionConfig& config, CcuEventHandle entryGate, bool& failed)
        : rankId_(config.RankId()),
          rankSize_(config.RankSize()),
          parallelChunks_(config.ChunkPolicy().parallelChunks),
          chunkBytes_(config.ChunkPolicy().chunkBytes),
          msEdges_(config.WorkItemPolicy().msEdges),
          fixedRootStages_(config.WorkItemPolicy().fixedRootStages),
          routedStages_(config.WorkItemPolicy().routedStages),
          routedRowToken_(config.WorkItemPolicy().routedRowToken),
          notifyIndex_(config.WorkItemPolicy().notifyIndex),
          failed_(failed),
          channels_(config.Channels()),
          entryGate_(entryGate),
          sharedLoopGroupResources_(
              config.WorkItemPolicy().adaptiveMode == CcuAdaptiveLoopMode::ReduceMultiLayout ? CCU_MS_INTERLEAVE : 0U)
    {}

    void Reserve()
    {
        // The instruction stream borrows stage handles.
        stages_.reserve(kCcuProgramMaxStages);
    }

    std::vector<StageRec>& Records() { return stages_; }
    size_t Count() const { return stages_.size(); }

    void ResetCursor()
    {
        nextStageIndex_ = 0;
        nextCollectiveIndex_ = 0;
    }
    size_t EmittedCount() const { return nextStageIndex_; }

    template <typename Op, typename Arg, typename LoadStageArgs>
    size_t Call(const Arg& arg, bool preparing, accu::Variable* routedStatus, LoadStageArgs&& loadStageArgs)
    {
        static_assert(
            std::is_base_of<CcuRootedStageArgBase, Arg>::value,
            "CCU collective arg must derive from CcuRootedStageArgBase");
        if (failed_) {
            return stages_.size();
        }
        if (arg.rankId != rankId_ || arg.rankSize != rankSize_) {
            failed_ = true;
            std::fprintf(
                stderr, "[CCU_FUSION/stage] rank=%u %s arg rank=%u/%u != mission rank=%u/%u\n", rankId_, Op::kName,
                arg.rankId, arg.rankSize, rankId_, rankSize_);
            return stages_.size();
        }
        if (preparing) {
            auto op = std::make_shared<Op>(arg);
            const HcclResult ret = op->Init(parallelChunks_, chunkBytes_, sharedLoopGroupResources_);
            if (ret != HcclResult::HCCL_SUCCESS) {
                failed_ = true;
                std::fprintf(
                    stderr, "[CCU_FUSION/stage] rank=%u %s Init failed ret=%d\n", rankId_, Op::kName,
                    static_cast<int>(ret));
                return stages_.size();
            }
            Op* raw = op.get();
            ownedOps_.push_back(std::move(op));
            const size_t stage = PrepareStage(
                arg, Op::kUsePreSync, EmitOnAllRanks<Op>::value, Op::kName,
                [this, raw](CcuStageRuntimeVars& sv) { raw->Emit(sv, channels_); }, routedStatus,
                std::forward<LoadStageArgs>(loadStageArgs));
            if (stage < stages_.size()) {
                StageRec& rec = stages_[stage];
                if constexpr (CanExportMsChunk<Op>::value) {
                    rec.emitExport = [this, raw](CcuStageRuntimeVars& sv, const CcuMsChunkSink& sink) {
                        raw->EmitExporting(sv, channels_, sink);
                    };
                }
                if constexpr (CanConsumeMsChunk<Op>::value) {
                    rec.makeSink = [this, raw](CcuStageRuntimeVars& sv) { return raw->MakeMsChunkSink(sv, channels_); };
                }
            }
            return stage;
        }
        return EmitPreparedStage(arg);
    }

    void PlanMsHandoff()
    {
        if (failed_ || msEdges_ == 0) {
            return;
        }
        for (size_t stage = 0; stage + 1 < stages_.size(); ++stage) {
            StageRec& producer = stages_[stage];
            StageRec& consumer = stages_[stage + 1];
            if (((msEdges_ >> stage) & 1u) == 0) {
                continue;
            }
            if (producer.absorbed || consumer.absorbed || !producer.emitExport || !consumer.makeSink) {
                failed_ = true;
                continue;
            }
            auto emitExport = producer.emitExport;
            auto makeSink = consumer.makeSink;
            CcuStageRuntimeVars* consumerVars = &consumer.vars;
            producer.emit = [emitExport, makeSink, consumerVars](CcuStageRuntimeVars& sv) {
                emitExport(sv, makeSink(*consumerVars));
            };
            consumer.absorbed = true;
            std::fprintf(
                stderr, "[CCU_FUSION/handoff] rank=%u stage=%zu %s -> stage=%zu %s\n", rankId_, stage,
                producer.opName != nullptr ? producer.opName : "?", stage + 1,
                consumer.opName != nullptr ? consumer.opName : "?");
        }
    }

private:
    template <typename EmitFn, typename LoadStageArgs>
    size_t PrepareStage(
        const CcuRootedStageArgBase& arg, bool usePreSync, bool emitOnAllRanks, const char* opName, EmitFn&& emit,
        accu::Variable* routedStatus, LoadStageArgs&& loadStageArgs)
    {
        if (stages_.size() >= kCcuProgramMaxStages) {
            failed_ = true;
            std::fprintf(stderr, "[CCU_FUSION/stage] rank=%u too many fusion stages\n", rankId_);
            return stages_.size();
        }
        if (arg.gateMask == 0 || arg.gateMask > std::numeric_limits<uint16_t>::max()) {
            failed_ = true;
            std::fprintf(
                stderr, "[CCU_FUSION/stage] rank=%u stage=%zu invalid gate mask=0x%x\n", rankId_, stages_.size(),
                arg.gateMask);
            return stages_.size();
        }

        const size_t stageIdx = stages_.size();
        std::fprintf(
            stderr, "[CCU_FUSION/stage] rank=%u stage=%zu op=%s root=%u preSync=%d\n", rankId_, stageIdx, opName,
            arg.rootId, static_cast<int>(usePreSync));

        stages_.emplace_back();
        StageRec& rec = stages_.back();
        rec.gateMask = arg.gateMask;
        rec.rootId = arg.rootId;
        rec.usePreSync = usePreSync;
        rec.emitOnAllRanks = emitOnAllRanks;
        rec.opName = opName;
        rec.emit = std::forward<EmitFn>(emit);
        CcuStageRuntimeVars& sv = rec.vars;
        sv.notifyIndex = notifyIndex_;
        if (((routedStages_ >> stageIdx) & 1u) != 0) {
            sv.routeAddr.emplace();
            sv.routeStatus = routedStatus;
            sv.routeToken = routedRowToken_;
        }
        InitializeStageOperands(sv, stageIdx);

        loadStageArgs(sv, stageIdx);
        return stageIdx;
    }

    void InitializeStageOperands(CcuStageRuntimeVars& sv, size_t stageIdx)
    {
        sv.input.reserve(rankSize_);
        sv.output.reserve(rankSize_);
        sv.token.reserve(rankSize_);
        for (uint32_t peer = 0; peer < rankSize_; ++peer) {
            sv.input.emplace_back();
            sv.output.emplace_back();
            sv.token.emplace_back();
        }
        if (stageIdx == 0) {
            if (entryGate_ != 0) {
                sv.gateEvent.emplace(entryGate_, 0u);
            } else {
                sv.gateEvent.emplace();
            }
        }
    }

    template <typename Arg>
    size_t EmitPreparedStage(const Arg& arg)
    {
        if (nextStageIndex_ >= stages_.size()) {
            failed_ = true;
            std::fprintf(stderr, "[CCU_FUSION/stage] rank=%u emitted too many stages\n", rankId_);
            return stages_.size();
        }
        const size_t stageIdx = nextStageIndex_++;
        StageRec& rec = stages_[stageIdx];
        if (rec.rootId != arg.rootId || rec.gateMask != arg.gateMask) {
            failed_ = true;
            std::fprintf(
                stderr, "[CCU_FUSION/stage] rank=%u stage=%zu changed between prepare and emit\n", rankId_, stageIdx);
            return stageIdx;
        }
        if (rec.absorbed) {
            // The producer's post barrier covers both operations.
            return stageIdx;
        }
        CcuStageRuntimeVars& sv = rec.vars;
        if (sv.routeAddr) {
            EmitRouteStage(rec);
            return stageIdx;
        }
        // Count only emitted collectives: routed and absorbed stages have no barrier.
        // A different intervening barrier makes every peer consume the old bit before
        // we reuse it. The first pre-barrier also separates successive work items.
        const uint32_t collective = nextCollectiveIndex_++;
        constexpr uint32_t preBit = 1u; // Bit zero belongs to the collective data path.
        const uint32_t postBit = 2u + (collective % 2u);
        const bool fixedRoot = ((fixedRootStages_ >> stageIdx) & 1u) != 0;
        // The pre-barrier also makes peer inputs ready for both GM and MS transfers.
        sv.groupPreSynced = collective == 0 || rec.usePreSync || fixedRoot;
        if (sv.groupPreSynced) {
            NotifyBarrier(preBit);
        }
        if ((rec.emitOnAllRanks && !fixedRoot) || rankId_ == rec.rootId) {
            rec.emit(sv);
        }
        NotifyBarrier(postBit);
        return stageIdx;
    }

    void NotifyBarrier(uint32_t syncBit)
    {
        const uint16_t mask = static_cast<uint16_t>(1u << syncBit);
        for (const auto& ch : channels_) {
            RequireCcuSuccess(accu::NotifyRecord(ch, notifyIndex_, mask), "CCU fusion NotifyRecord failed");
        }
        for (const auto& ch : channels_) {
            RequireCcuSuccess(accu::NotifyWait(ch, notifyIndex_, mask), "CCU fusion NotifyWait failed");
        }
    }

    void EmitRouteStage(StageRec& rec)
    {
        CCU_IF(*rec.vars.routeStatus != kP2pFailure) { rec.emit(rec.vars); }
    }

    uint32_t rankId_;
    uint32_t rankSize_;
    uint32_t parallelChunks_;
    uint32_t chunkBytes_;
    uint32_t msEdges_;
    uint32_t fixedRootStages_;
    uint32_t routedStages_;
    uint64_t routedRowToken_;
    uint32_t notifyIndex_;
    bool& failed_;
    std::vector<ChannelHandle> channels_;
    CcuEventHandle entryGate_;
    size_t nextStageIndex_{0};
    uint32_t nextCollectiveIndex_{0};
    CcuLoopGroupResourcePool sharedLoopGroupResources_;
    std::vector<StageRec> stages_;
    std::vector<std::shared_ptr<void>> ownedOps_;
};

} // namespace pto::comm::ccu::detail

#endif // PTO_COMM_ASYNC_CCU_CCU_PROGRAM_STAGE_HPP
