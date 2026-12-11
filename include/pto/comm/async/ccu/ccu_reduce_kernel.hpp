/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_REDUCE_KERNEL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_REDUCE_KERNEL_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_reduce_kernel.hpp is a host-only header and cannot be included in device code."
#endif

#include "pto/comm/async/ccu/ccu_collective_common.hpp"

namespace pto::comm::ccu {

class CcuReduceStep {
public:
    CcuReduceStep(
        uint32_t rankId, uint32_t rankSize, HcclDataType dataType, HcclDataType outputDataType, HcclReduceOp reduceOp)
        : rankId_(rankId),
          rankSize_(rankSize),
          dataType_(dataType),
          outputDataType_(outputDataType),
          reduceOp_(reduceOp)
    {}

    void SetMsPerLoop(uint32_t msPerLoop) { msPerLoop_ = msPerLoop; }

    static constexpr bool kResultInMs = true;

    uint32_t BankDemand() const
    {
        return (rankSize_ > kCcuReduceMaxOperands) ? kCcuReduceMaxOperands : (rankSize_ * msPerLoop_);
    }

    bool ReadsPeers() const { return rankSize_ > 1; }

    HcclResult Reserve()
    {
        for (auto& addrs : peerSrc_) {
            addrs.clear();
            addrs.reserve(rankSize_ > 0 ? rankSize_ - 1 : 0);
            for (uint32_t i = 1; i < rankSize_; ++i) {
                addrs.emplace_back();
            }
        }
        reduceOperands_.reserve(rankSize_);
        return HcclResult::HCCL_SUCCESS;
    }

    void Bind(uint32_t slot, const CcuSliceStables& stables, const accu::Variable& offset)
    {
        // Channels omit the local rank.
        uint32_t peer = 0;
        for (uint32_t r = 0; r < rankSize_; ++r) {
            if (r == rankId_) {
                continue;
            }
            OverwriteLoopAddr(peerSrc_[slot][peer].addr, stables.input[r].addr, offset);
            peerSrc_[slot][peer].token = stables.input[r].token;
            ++peer;
        }
        OverwriteLoopAddr(selfSrc_[slot].addr, stables.input[rankId_].addr, offset);
        selfSrc_[slot].token = stables.input[rankId_].token;
    }

    CcuChunkValue Emit(const CcuLane& lane, uint32_t slot)
    {
        const accu::Event event = lane.Event();
        const accu::Variable& length = lane.Length();
        accu::CcuBuffer* buffers = lane.Banks();
        if (rankSize_ > kCcuReduceMaxOperands) {
            EmitBatched(lane, slot, buffers);
            return CcuChunkValue::InBank(&buffers[0]);
        }

        LoadInputs(lane, slot, buffers);

        if (rankSize_ > 1) {
            if (msPerLoop_ == 1) {
                reduceOperands_.clear();
                for (uint32_t rank = 0; rank < rankSize_; ++rank) {
                    reduceOperands_.push_back(buffers[rank]);
                }
                detail::RequireCcuSuccess(
                    accu::LocalReduce(
                        reduceOperands_.data(), rankSize_, dataType_, outputDataType_, reduceOp_, length, event,
                        static_cast<uint16_t>(1u)),
                    "CCU Reduce LocalReduce failed");
                lane.Wait(static_cast<uint16_t>(1u), "CCU Reduce LocalReduce EventWait failed");
            } else {
                accu::Variable msLength;
                msLength = CCU_MS_SIZE;
                uint16_t reduceMask = 0;
                for (uint32_t subChunk = 0; subChunk < msPerLoop_; ++subChunk) {
                    reduceOperands_.clear();
                    for (uint32_t rank = 0; rank < rankSize_; ++rank) {
                        reduceOperands_.push_back(buffers[rank * msPerLoop_ + subChunk]);
                    }
                    const uint16_t mask = static_cast<uint16_t>(1u << subChunk);
                    detail::RequireCcuSuccess(
                        accu::LocalReduce(
                            reduceOperands_.data(), rankSize_, dataType_, outputDataType_, reduceOp_, msLength, event,
                            mask),
                        "CCU Reduce LocalReduce failed");
                    reduceMask = static_cast<uint16_t>(reduceMask | mask);
                }
                lane.Wait(reduceMask, "CCU Reduce LocalReduce EventWait failed");
            }
        }
        return CcuChunkValue::InBank(&buffers[0]);
    }

private:
    void LoadInputs(const CcuLane& lane, uint32_t slot, accu::CcuBuffer* buffers)
    {
        uint16_t loadMask = 0;
        for (uint32_t rank = 0; rank < rankSize_; ++rank) {
            const uint32_t bufferIdx = rank * msPerLoop_;
            // Completion bits follow transfer-head bank indices, including when msPerLoop > 1.
            const uint16_t mask = static_cast<uint16_t>(1u << bufferIdx);
            LoadRank(lane, slot, rank, buffers[bufferIdx], mask);
            loadMask = static_cast<uint16_t>(loadMask | mask);
        }
        lane.Wait(loadMask, "CCU Reduce input EventWait failed");
    }

    void LoadRank(const CcuLane& lane, uint32_t slot, uint32_t rank, accu::CcuBuffer bank, uint16_t mask)
    {
        if (rank == rankId_) {
            detail::RequireCcuSuccess(
                accu::LocalCopy(bank, selfSrc_[slot], lane.Length(), lane.Event(), mask),
                "CCU Reduce LocalCopy input failed");
            return;
        }
        const uint32_t channelIdx = (rank < rankId_) ? rank : rank - 1;
        detail::RequireCcuSuccess(
            accu::Read(
                lane.Channels()[channelIdx], bank, peerSrc_[slot][channelIdx], lane.Length(), lane.Event(), mask),
            "CCU Reduce Read failed");
    }

    // The running accumulator stays in bank 0 across batches.
    void EmitBatched(const CcuLane& lane, uint32_t slot, accu::CcuBuffer* buffers)
    {
        uint32_t nextRank = 0;
        bool hasAccumulator = false;
        while (nextRank < rankSize_) {
            const uint32_t firstBuffer = hasAccumulator ? 1u : 0u;
            const uint32_t batchCapacity = kCcuReduceMaxOperands - firstBuffer;
            const uint32_t batchSize = std::min(batchCapacity, rankSize_ - nextRank);
            uint16_t loadMask = 0;
            for (uint32_t batchIdx = 0; batchIdx < batchSize; ++batchIdx) {
                const uint32_t bufferIdx = firstBuffer + batchIdx;
                const uint16_t mask = static_cast<uint16_t>(1u << bufferIdx);
                LoadRank(lane, slot, nextRank + batchIdx, buffers[bufferIdx], mask);
                loadMask = static_cast<uint16_t>(loadMask | mask);
            }
            lane.Wait(loadMask, "CCU Reduce input EventWait failed");

            const uint32_t reduceInputCount = batchSize + firstBuffer;
            if (reduceInputCount > 1) {
                detail::RequireCcuSuccess(
                    accu::LocalReduce(
                        buffers, reduceInputCount, dataType_, outputDataType_, reduceOp_, lane.Length(), lane.Event(),
                        static_cast<uint16_t>(1u)),
                    "CCU Reduce LocalReduce failed");
                lane.Wait(static_cast<uint16_t>(1u), "CCU Reduce LocalReduce EventWait failed");
            }
            hasAccumulator = true;
            nextRank += batchSize;
        }
    }

    uint32_t rankId_{0};
    uint32_t rankSize_{1};
    HcclDataType dataType_{HcclDataType::HCCL_DATA_TYPE_FP32};
    HcclDataType outputDataType_{HcclDataType::HCCL_DATA_TYPE_FP32};
    HcclReduceOp reduceOp_{HcclReduceOp::HCCL_REDUCE_SUM};
    uint32_t msPerLoop_{1};
    std::array<accu::LocalAddr, kCcuBufferSlots> selfSrc_;
    std::array<std::vector<accu::RemoteAddr>, kCcuBufferSlots> peerSrc_;
    std::vector<accu::CcuBuffer> reduceOperands_;
};

class CcuReduceOp {
public:
    static constexpr const char* kName = "TReduce";
    // All ranks enter Emit so the composed operation can synchronize its peers.
    static constexpr bool kUsePreSync = false;
    static constexpr bool kEmitOnAllRanks = true;

    explicit CcuReduceOp(const CcuReduceStageArg& arg)
        : rankId_(arg.rankId),
          rankSize_(arg.rankSize),
          rootId_(arg.rootId),
          dataType_(arg.dataType),
          outputDataType_(arg.outputDataType),
          payloadBytes_(arg.payloadBytes),
          impl_(
              arg.rankSize, CcuReduceStep(arg.rankId, arg.rankSize, arg.dataType, arg.outputDataType, arg.reduceOp),
              CcuPublishStep(arg.rankId, arg.rankSize, /*toPeers=*/false, /*selfCopy=*/true))
    {}

    HcclResult Init(uint32_t parallelChunks, uint32_t chunkBytes, CcuLoopGroupResourcePool& sharedResources)
    {
        if (!detail::ValidRootedArg(rankId_, rankSize_, rootId_) || outputDataType_ != dataType_) {
            return HcclResult::HCCL_E_PARA;
        }
        const uint32_t typeSize = detail::DataTypeSize(dataType_);
        if (typeSize == 0 || payloadBytes_ % typeSize != 0 || chunkBytes < CCU_MS_SIZE ||
            chunkBytes % CCU_MS_SIZE != 0) {
            return HcclResult::HCCL_E_PARA;
        }
        const uint32_t msPerLoop = chunkBytes / CCU_MS_SIZE;
        if (msPerLoop == 0 || (msPerLoop > 1 && rankSize_ * msPerLoop > kCcuLaneEventMaskBits) ||
            (msPerLoop > 1 && payloadBytes_ % chunkBytes != 0)) {
            return HcclResult::HCCL_E_PARA;
        }
        impl_.GetProducer().SetMsPerLoop(msPerLoop);
        return impl_.Init(parallelChunks, chunkBytes, sharedResources);
    }

    void Emit(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels) { impl_.Emit(sv, channels); }

    void EmitExporting(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels, const CcuMsChunkSink& sink)
    {
        impl_.EmitExporting(sv, channels, sink);
    }

private:
    uint32_t rankId_{0};
    uint32_t rankSize_{1};
    uint32_t rootId_{0};
    HcclDataType dataType_{HcclDataType::HCCL_DATA_TYPE_FP32};
    HcclDataType outputDataType_{HcclDataType::HCCL_DATA_TYPE_FP32};
    uint64_t payloadBytes_{0};
    CcuComposedOp<CcuReduceStep, CcuPublishStep> impl_;
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_REDUCE_KERNEL_HPP
