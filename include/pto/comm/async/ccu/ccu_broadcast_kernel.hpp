/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_BROADCAST_KERNEL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_BROADCAST_KERNEL_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_broadcast_kernel.hpp is a host-only header and cannot be included in device code."
#endif

#include "pto/comm/async/ccu/ccu_collective_common.hpp"

namespace pto::comm::ccu {

class CcuBroadcastOp {
public:
    static constexpr const char* kName = "TBroadcast";
    static constexpr bool kUsePreSync = false;

    explicit CcuBroadcastOp(const CcuBroadcastStageArg& arg)
        : rankId_(arg.rankId),
          rankSize_(arg.rankSize),
          rootId_(arg.rootId),
          impl_(
              arg.rankSize, CcuGmSourceStep(arg.rankId),
              CcuPublishStep(
                  arg.rankId, arg.rankSize, /*toPeers=*/true,
                  /*selfCopy=*/!detail::EnvFlagEnabled("PTO_CCU_BCAST_SKIP_SELF_COPY")))
    {}

    HcclResult Init(uint32_t parallelChunks, uint32_t chunkBytes, CcuLoopGroupResourcePool& sharedResources)
    {
        if (!detail::ValidRootedArg(rankId_, rankSize_, rootId_)) {
            return HcclResult::HCCL_E_PARA;
        }
        return impl_.Init(parallelChunks, chunkBytes, sharedResources);
    }

    void Emit(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels) { impl_.Emit(sv, channels); }

    CcuMsChunkSink MakeMsChunkSink(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>&)
    {
        auto stables = std::make_shared<CcuSliceStables>(BindSliceStables(sv, rankSize_));
        CcuPublishStep* publisher = &impl_.GetPublisher();
        CcuMsChunkSink sink;
        sink.readsPeers = publisher->ReadsPeers();
        sink.bind = [publisher, stables](uint32_t slot, const accu::Variable& offset) {
            publisher->Bind(slot, *stables, offset);
        };
        sink.publish = [publisher](const CcuLane& lane, uint32_t slot, const CcuChunkValue& value) {
            publisher->Emit(lane, slot, value);
        };
        return sink;
    }

private:
    uint32_t rankId_{0};
    uint32_t rankSize_{1};
    uint32_t rootId_{0};
    CcuComposedOp<CcuGmSourceStep, CcuPublishStep> impl_;
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_BROADCAST_KERNEL_HPP
