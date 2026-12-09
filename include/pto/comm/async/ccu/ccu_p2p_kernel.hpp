/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_P2P_KERNEL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_P2P_KERNEL_HPP

#include <cstdio>

#include "pto/comm/async/ccu/ccu_resources.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace pto::comm::ccu {

namespace detail {

inline constexpr auto kP2pRouteWordCount = 4;

inline void EmitCcuP2pSample(
    accu::Variable& address, accu::Variable& negTarget, accu::Variable& samples, accu::Variable& result, bool equal)
{
    accu::Variable observed, decrement;
    decrement = UINT64_MAX;
    CCU_WHILE(samples != uint64_t{0})
    {
        RequireCcuSuccess(accu::Load(address, observed), "CCU P2P Load signal failed");
        observed = observed + negTarget;
        samples = samples + decrement;
        if (equal) {
            CCU_IF(observed == uint64_t{0})
            {
                result = kP2pMatched;
                samples = uint64_t{0};
            }
        } else {
            CCU_IF(observed != uint64_t{0})
            {
                result = kP2pMatched;
                samples = uint64_t{0};
            }
        }
    }
}

inline void EmitCcuP2pRead(
    ChannelHandle channel, accu::LocalAddr& dst, accu::RemoteAddr& src, accu::Variable& bytes, accu::Event& done)
{
    RequireCcuSuccess(accu::Read(channel, dst, src, bytes, done, 1), "CCU P2P Read failed");
    RequireCcuSuccess(accu::EventWait(done, 1), "CCU P2P Read wait failed");
}

inline void EmitCcuP2pWrite(
    ChannelHandle channel, accu::RemoteAddr& dst, accu::LocalAddr& src, accu::Variable& bytes, accu::Event& done)
{
    RequireCcuSuccess(accu::Write(channel, dst, src, bytes, done, 1), "CCU P2P Write failed");
    RequireCcuSuccess(accu::EventWait(done, 1), "CCU P2P Write wait failed");
}

struct CcuP2pRoutedKernelArgs {
    const std::vector<ChannelHandle>& channels;
    uint32_t self;
    CcuEventHandle entry;
};

inline void EmitCcuP2pLocalRequest(
    const CcuP2pRoutedKernelArgs& args, accu::Variable& peer, accu::Variable& op, accu::Variable& bytes,
    accu::Variable& signalVA, accu::Variable& result, accu::Array<accu::Variable>& words)
{
    CCU_IF(peer == static_cast<uint64_t>(args.self))
    {
        CCU_IF(op == static_cast<uint64_t>(CcuP2pOp::Notify))
        {
            RequireCcuSuccess(accu::Store(signalVA, words[5]), "CCU P2P store signal");
            result = kP2pSuccess;
        }
        CCU_IF(op == static_cast<uint64_t>(CcuP2pOp::WaitEq))
        {
            result = bytes;
            EmitCcuP2pSample(signalVA, words[6], words[7], result, true);
        }
        CCU_IF(op == static_cast<uint64_t>(CcuP2pOp::WaitNe))
        {
            result = bytes;
            EmitCcuP2pSample(signalVA, words[6], words[7], result, false);
        }
    }
}

inline void EmitCcuP2pRemoteRequest(
    uint32_t rank, ChannelHandle channel, accu::Variable& peer, accu::Variable& op, accu::Variable& bytes,
    accu::Variable& signalVA, accu::Variable& result, accu::Array<accu::Variable>& words,
    accu::Array<accu::Variable>& route, accu::LocalAddr& local, accu::RemoteAddr& remote, accu::LocalAddr& signalSrc,
    accu::RemoteAddr& signalDst, accu::Event& complete, accu::Variable& signalBytes, accu::Address& requestAddr,
    accu::Variable& valueOffset)
{
    CCU_IF(peer == static_cast<uint64_t>(rank))
    {
        local.token = route[1];
        remote.token = route[2];
        CCU_IF(op == static_cast<uint64_t>(CcuP2pOp::Get))
        {
            local.addr = words[2];
            remote.addr = words[1];
            EmitCcuP2pRead(channel, local, remote, bytes, complete);
            result = kP2pSuccess;
        }
        CCU_IF(op == static_cast<uint64_t>(CcuP2pOp::Put))
        {
            local.addr = words[1];
            remote.addr = words[2];
            EmitCcuP2pWrite(channel, remote, local, bytes, complete);
            result = kP2pSuccess;
        }
        CCU_IF(op == static_cast<uint64_t>(CcuP2pOp::PutNotify))
        {
            local.addr = words[1];
            remote.addr = words[2];
            EmitCcuP2pWrite(channel, remote, local, bytes, complete);
            op = static_cast<uint64_t>(CcuP2pOp::Notify);
        }
        CCU_IF(op == static_cast<uint64_t>(CcuP2pOp::Notify))
        {
            signalSrc.addr = requestAddr + valueOffset;
            signalDst.addr = signalVA;
            signalDst.token = route[3];
            EmitCcuP2pWrite(channel, signalDst, signalSrc, signalBytes, complete);
            result = kP2pSuccess;
        }
    }
}

inline void EmitCcuP2pRoutedRequests(
    const CcuP2pRoutedKernelArgs& args, accu::Event& entry, accu::Variable& request, accu::Variable& completion,
    accu::Variable& published, accu::Variable& consumed, accu::Variable& negPublished, accu::Variable& remaining,
    accu::Variable& one, accu::Variable& requestStride, accu::Variable& completionStride, accu::Variable& routeOffset,
    accu::Variable& routeAddr, accu::Variable& result, accu::Array<accu::Variable>& words,
    accu::Array<accu::Variable>& route, accu::Variable& op, accu::Variable& bytes, accu::Variable& signalVA,
    accu::Variable& peer, accu::LocalAddr& local, accu::LocalAddr& signalSrc, accu::RemoteAddr& remote,
    accu::RemoteAddr& signalDst, accu::Event& complete, accu::Variable& signalBytes, accu::Address& requestAddr,
    accu::Variable& valueOffset)
{
    CCU_DO
    {
        // A preceding SQE can consume the kick. Read the FIFO before waiting.
        RequireCcuSuccess(accu::Load(published, negPublished), "CCU P2P load published sequence");
        remaining = consumed + negPublished;
        CCU_WHILE(remaining != uint64_t{0})
        {
            requestAddr = request;
            RequireCcuSuccess(accu::Load(request, words, 8), "CCU P2P load descriptor");
            CCU_IF(op != static_cast<uint64_t>(CcuP2pOp::Stop))
            {
                routeAddr = request + routeOffset;
                RequireCcuSuccess(accu::Load(routeAddr, route, kP2pRouteWordCount), "CCU P2P load route");
                result = kP2pFailure;
                EmitCcuP2pLocalRequest(args, peer, op, bytes, signalVA, result, words);
                for (uint32_t index = 0; index < args.channels.size(); ++index) {
                    const uint32_t rank = index < args.self ? index : index + 1;
                    const auto channel = args.channels[index];
                    EmitCcuP2pRemoteRequest(
                        rank, channel, peer, op, bytes, signalVA, result, words, route, local, remote, signalSrc,
                        signalDst, complete, signalBytes, requestAddr, valueOffset);
                }
                RequireCcuSuccess(accu::Store(completion, result), "CCU P2P publish completion");
                request = request + requestStride;
                completion = completion + completionStride;
            }
            consumed = consumed + one;
            remaining = consumed + negPublished;
        }
        CCU_IF(op != static_cast<uint64_t>(CcuP2pOp::Stop))
        {
            RequireCcuSuccess(accu::EventWait(entry, CCU_GATE_MASK), "CCU P2P wait for submission");
        }
    }
    CCU_WHILE(op != static_cast<uint64_t>(CcuP2pOp::Stop));
}

inline CcuResult CcuP2pRoutedSynth(::CcuKernelArg opaque)
{
    try {
        const auto& args = *static_cast<const CcuP2pRoutedKernelArgs*>(opaque);
        auto entry = args.entry == 0 ? accu::Event{} : accu::Event{args.entry};
        accu::Variable request, completion, published, consumed, negPublished, remaining, one, requestStride;
        accu::Variable completionStride, routeOffset, routeAddr, descriptorToken, valueOffset, result;
        const std::array<accu::Variable, kCcuP2pTaskArgCount> taskArgs{request, completion, published, descriptorToken};
        for (uint32_t i = 0; i < taskArgs.size(); ++i) {
            RequireCcuSuccess(accu::LoadArg(taskArgs[i], i), "CCU P2P load launch argument");
        }
        consumed = uint64_t{0};
        one = uint64_t{1};
        requestStride = sizeof(CcuP2pRoutedRequest);
        completionStride = sizeof(uint64_t);
        routeOffset = offsetof(CcuP2pRoutedRequest, peer);
        valueOffset = offsetof(CcuP2pRequest, signalValue);
        accu::Array<accu::Variable> words(sizeof(CcuP2pRequest) / sizeof(uint64_t));
        accu::Array<accu::Variable> route(kP2pRouteWordCount);
        accu::Variable& op = words[0];
        accu::Variable& bytes = words[3];
        accu::Variable& signalVA = words[4];
        accu::Variable& peer = route[0];
        op = static_cast<uint64_t>(CcuP2pOp::Put);
        accu::LocalAddr local, signalSrc;
        accu::RemoteAddr remote, signalDst;
        accu::Event complete;
        accu::Variable signalBytes;
        accu::Address requestAddr;
        signalSrc.token = descriptorToken;
        signalBytes = kP2pSignalBytes;

        EmitCcuP2pRoutedRequests(
            args, entry, request, completion, published, consumed, negPublished, remaining, one, requestStride,
            completionStride, routeOffset, routeAddr, result, words, route, op, bytes, signalVA, peer, local, signalSrc,
            remote, signalDst, complete, signalBytes, requestAddr, valueOffset);
        return CcuResult::CCU_SUCCESS;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[CCU P2P] routed synthesis failed: %s\n", ex.what());
        return CcuResult::CCU_E_INTERNAL;
    }
}

} // namespace detail

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_P2P_KERNEL_HPP
