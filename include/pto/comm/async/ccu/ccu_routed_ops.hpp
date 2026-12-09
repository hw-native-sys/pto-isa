/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_ROUTED_OPS_HPP
#define PTO_COMM_ASYNC_CCU_CCU_ROUTED_OPS_HPP

#include "pto/comm/async/ccu/ccu_p2p_kernel.hpp"

namespace pto::comm::ccu {

template <CcuFusionOpKind Kind>
class CcuRoutedOp {
public:
    static constexpr const char* kName = "CCU route";
    static constexpr bool kUsePreSync = false;

    explicit CcuRoutedOp(const CcuRootedStageArgBase& arg) : self_(arg.rankId) {}

    HcclResult Init(uint32_t, uint32_t, CcuLoopGroupResourcePool&) { return HcclResult::HCCL_SUCCESS; }

    void Emit(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels)
    {
        accu::Variable& status = *sv.routeStatus;
        const auto& descriptor = *sv.routeAddr;
        accu::Array<accu::Variable> words(kDescriptorWordCount);
        detail::RequireCcuSuccess(accu::Load(descriptor, words, kDescriptorWordCount), "CCU route Load descriptor");
        auto& peer = words[8];
        if constexpr (Kind == CcuFusionOpKind::SignalWait || Kind == CcuFusionOpKind::SignalTest) {
            status = words[3];
            CCU_IF(words[0] == static_cast<uint64_t>(CcuP2pOp::WaitEq))
            {
                detail::EmitCcuP2pSample(words[4], words[6], words[7], status, true);
            }
            CCU_ELSE { detail::EmitCcuP2pSample(words[4], words[6], words[7], status, false); }
        } else {
            EmitTransfer(sv, channels, words, peer);
        }
    }

private:
    static constexpr auto kDescriptorWordCount = 12;

    void EmitTransfer(
        CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels, accu::Array<accu::Variable>& words,
        accu::Variable& peer)
    {
        accu::LocalAddr local, signalSrc;
        accu::RemoteAddr remote, signalDst;
        accu::Event done;
        if constexpr (Kind == CcuFusionOpKind::SignalNotify || Kind == CcuFusionOpKind::PutNotify) {
            accu::Address row;
            row = *sv.routeAddr;
            accu::Variable valueOffset;
            valueOffset = offsetof(CcuP2pRequest, signalValue);
            signalSrc.addr = row + valueOffset;
            signalSrc.token = sv.routeToken;
        }
        if constexpr (Kind == CcuFusionOpKind::SignalNotify) {
            CCU_IF(peer == static_cast<uint64_t>(self_))
            {
                detail::RequireCcuSuccess(accu::Store(words[4], words[5]), "CCU route store local signal");
            }
        }
        for (uint32_t i = 0; i < channels.size(); ++i) {
            const uint32_t rank = i < self_ ? i : i + 1;
            const auto channel = channels[i];
            CCU_IF(peer == static_cast<uint64_t>(rank))
            {
                if constexpr (Kind != CcuFusionOpKind::SignalNotify) {
                    local.token = words[9];
                    remote.token = words[10];
                    if constexpr (Kind == CcuFusionOpKind::Get) {
                        local.addr = words[2];
                        remote.addr = words[1];
                        detail::EmitCcuP2pRead(channel, local, remote, words[3], done);
                    } else {
                        local.addr = words[1];
                        remote.addr = words[2];
                        detail::EmitCcuP2pWrite(channel, remote, local, words[3], done);
                    }
                }
                if constexpr (Kind == CcuFusionOpKind::SignalNotify || Kind == CcuFusionOpKind::PutNotify) {
                    accu::Variable bytes;
                    bytes = kP2pSignalBytes;
                    signalDst.addr = words[4];
                    signalDst.token = words[11];
                    detail::EmitCcuP2pWrite(channel, signalDst, signalSrc, bytes, done);
                }
            }
        }
    }

    uint32_t self_;
};

struct CcuRoutedKernelArg : public CcuRootedStageArgBase {
    explicit CcuRoutedKernelArg(const CcuKernelArg& arg)
        : CcuRootedStageArgBase(arg.rankId, arg.rankSize, arg.rootId, arg.payloadBytes, arg.gateMask)
    {}
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_ROUTED_OPS_HPP
