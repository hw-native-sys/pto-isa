/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_SCATTER_KERNEL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_SCATTER_KERNEL_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_scatter_kernel.hpp is a host-only header and cannot be included in device code."
#endif

#include "pto/comm/async/ccu/ccu_collective_common.hpp"

namespace pto::comm::ccu {

class CcuScatterOp {
public:
    static constexpr const char* kName = "TScatter";
    static constexpr bool kUsePreSync = false;

    explicit CcuScatterOp(const CcuScatterStageArg& arg)
        : rankId_(arg.rankId), rankSize_(arg.rankSize), rootId_(arg.rootId)
    {}

    HcclResult Init(uint32_t parallelChunks, uint32_t chunkBytes, CcuLoopGroupResourcePool& sharedResources)
    {
        if (!detail::ValidRootedArg(rankId_, rankSize_, rootId_)) {
            return HcclResult::HCCL_E_PARA;
        }
        for (uint32_t slot = 0; slot < kCcuBufferSlots; ++slot) {
            srcSliceAddrs_[slot].reserve(rankSize_ - 1);
            dstAddrs_[slot].reserve(rankSize_ - 1);
            for (uint32_t i = 1; i < rankSize_; ++i) {
                srcSliceAddrs_[slot].emplace_back();
                dstAddrs_[slot].emplace_back();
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
                if (r != rankId_) {
                    OverwriteLoopAddr(srcSliceAddrs_[slot][peer].addr, stables.input[r].addr, offset);
                    srcSliceAddrs_[slot][peer].token = stables.input[rankId_].token;
                    OverwriteLoopAddr(dstAddrs_[slot][peer].addr, stables.output[r].addr, offset);
                    dstAddrs_[slot][peer].token = stables.output[r].token;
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
                    accu::Write(
                        channels[chIdx], dstAddrs_[slot][chIdx], srcSliceAddrs_[slot][chIdx], lengths_[slot], event,
                        static_cast<uint16_t>(1u << chIdx)),
                    "CCU Scatter Write failed");
            }
            detail::RequireCcuSuccess(
                accu::LocalCopy(
                    selfDstAddrs_[slot], selfSrcAddrs_[slot], lengths_[slot], event,
                    static_cast<uint16_t>(1u << chIdx)),
                "CCU Scatter LocalCopy failed");
            detail::RequireCcuSuccess(
                accu::EventWait(event, detail::RankMask(rankSize_)), "CCU Scatter EventWait failed");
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
    std::array<std::vector<accu::LocalAddr>, kCcuBufferSlots> srcSliceAddrs_;
    std::array<std::vector<accu::RemoteAddr>, kCcuBufferSlots> dstAddrs_;
    std::array<accu::LocalAddr, kCcuBufferSlots> selfSrcAddrs_;
    std::array<accu::LocalAddr, kCcuBufferSlots> selfDstAddrs_;
    std::array<accu::Variable, kCcuBufferSlots> lengths_;
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_SCATTER_KERNEL_HPP
