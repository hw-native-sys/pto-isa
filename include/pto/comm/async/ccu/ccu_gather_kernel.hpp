/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_GATHER_KERNEL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_GATHER_KERNEL_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_gather_kernel.hpp is a host-only header and cannot be included in device code."
#endif

#include "pto/comm/async/ccu/ccu_collective_common.hpp"

namespace pto::comm::ccu {

class CcuGatherOp {
public:
    static constexpr const char* kName = "TGather";
    static constexpr bool kUsePreSync = true;

    explicit CcuGatherOp(const CcuGatherStageArg& arg)
        : rankId_(arg.rankId), rankSize_(arg.rankSize), rootId_(arg.rootId)
    {}

    HcclResult Init(uint32_t parallelChunks, uint32_t chunkBytes, CcuLoopGroupResourcePool& sharedResources)
    {
        if (!detail::ValidRootedArg(rankId_, rankSize_, rootId_)) {
            return HcclResult::HCCL_E_PARA;
        }
        for (uint32_t slot = 0; slot < kCcuBufferSlots; ++slot) {
            srcAddrs_[slot].reserve(rankSize_ - 1);
            remoteDstAddrs_[slot].reserve(rankSize_ - 1);
            for (uint32_t i = 1; i < rankSize_; ++i) {
                srcAddrs_[slot].emplace_back();
                remoteDstAddrs_[slot].emplace_back();
            }
        }
        return executor_.Init(parallelChunks, 0, chunkBytes, sharedResources);
    }

    void Emit(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels)
    {
        const CcuSliceStables stables = BindSliceStables(sv, rankSize_);
        auto bindChunk = [this, stables](uint32_t slot, accu::Variable offset, accu::Variable length) {
            uint32_t peer = 0;
            for (uint32_t r = 0; r < rankSize_; ++r) {
                if (r != rootId_) {
                    OverwriteLoopAddr(srcAddrs_[slot][peer].addr, stables.input[r].addr, offset);
                    srcAddrs_[slot][peer].token = stables.input[r].token;
                    OverwriteLoopAddr(remoteDstAddrs_[slot][peer].addr, stables.output[r].addr, offset);
                    remoteDstAddrs_[slot][peer].token = stables.input[rankId_].token;
                    ++peer;
                }
            }
            OverwriteLoopAddr(selfSrcAddrs_[slot].addr, stables.input[rankId_].addr, offset);
            selfSrcAddrs_[slot].token = stables.input[rankId_].token;
            OverwriteLoopAddr(selfDstAddrs_[slot].addr, stables.output[rankId_].addr, offset);
            selfDstAddrs_[slot].token = stables.output[rankId_].token;
            lengths_[slot] = length;
        };
        auto emitChunk = [this, &channels](uint32_t slot) {
            accu::Event event = executor_.Event(slot);
            uint32_t chIdx = 0;
            for (; chIdx + 1 < rankSize_; ++chIdx) {
                detail::RequireCcuSuccess(
                    accu::Read(
                        channels[chIdx], remoteDstAddrs_[slot][chIdx], srcAddrs_[slot][chIdx], lengths_[slot], event,
                        static_cast<uint16_t>(1u << chIdx)),
                    "CCU Gather Read failed");
            }
            detail::RequireCcuSuccess(
                accu::LocalCopy(
                    selfDstAddrs_[slot], selfSrcAddrs_[slot], lengths_[slot], event,
                    static_cast<uint16_t>(1u << chIdx)),
                "CCU Gather LocalCopy failed");
            detail::RequireCcuSuccess(
                accu::EventWait(event, detail::RankMask(rankSize_)), "CCU Gather EventWait failed");
        };
        executor_.Emit(
            sv.transferAddrOffset, sv.transferLoopCount, sv.transferParallelParam, sv.transferResidual, bindChunk,
            emitChunk, sv.fullParallelParam, 0, sv.dynamicGrain, sv.dynamicOffsetParam);
    }

private:
    uint32_t rankId_{0};
    uint32_t rankSize_{1};
    uint32_t rootId_{0};
    CcuLoopGroupExecutor executor_;
    std::array<std::vector<accu::RemoteAddr>, kCcuBufferSlots> srcAddrs_;
    std::array<std::vector<accu::LocalAddr>, kCcuBufferSlots> remoteDstAddrs_;
    std::array<accu::LocalAddr, kCcuBufferSlots> selfSrcAddrs_;
    std::array<accu::LocalAddr, kCcuBufferSlots> selfDstAddrs_;
    std::array<accu::Variable, kCcuBufferSlots> lengths_;
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_GATHER_KERNEL_HPP
