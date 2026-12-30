/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_COLLECTIVE_COMMON_HPP
#define PTO_COMM_ASYNC_CCU_CCU_COLLECTIVE_COMMON_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_collective_common.hpp is a host-only header and cannot be included in device code."
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "pto/comm/async/ccu/ccu_loopgroup.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"
#include "pto/comm/async/ccu/ccu_resources.hpp"

namespace pto::comm::ccu {

namespace detail {

inline bool EnvFlagEnabled(const char* name)
{
    const char* env = std::getenv(name);
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

inline uint16_t RankMask(uint32_t rankSize)
{
    return rankSize == kCcuProgramMaxRanks ? std::numeric_limits<uint16_t>::max() :
                                             static_cast<uint16_t>((uint32_t{1} << rankSize) - 1);
}

inline bool ValidRootedArg(uint32_t rankId, uint32_t rankSize, uint32_t rootId)
{
    return rankSize != 0 && rankSize <= kCcuProgramMaxRanks && rankId < rankSize && rootId < rankSize;
}

inline uint32_t DataTypeSize(HcclDataType dataType)
{
    constexpr uint32_t kInt128Bytes = 16U;
    switch (dataType) {
        case HcclDataType::HCCL_DATA_TYPE_INT8:
        case HcclDataType::HCCL_DATA_TYPE_UINT8:
        case HcclDataType::HCCL_DATA_TYPE_HIF8:
        case HcclDataType::HCCL_DATA_TYPE_FP8E4M3:
        case HcclDataType::HCCL_DATA_TYPE_FP8E5M2:
        case HcclDataType::HCCL_DATA_TYPE_FP8E8M0:
            return 1;
        case HcclDataType::HCCL_DATA_TYPE_INT16:
        case HcclDataType::HCCL_DATA_TYPE_UINT16:
        case HcclDataType::HCCL_DATA_TYPE_FP16:
        case HcclDataType::HCCL_DATA_TYPE_BFP16:
            return sizeof(uint16_t);
        case HcclDataType::HCCL_DATA_TYPE_INT32:
        case HcclDataType::HCCL_DATA_TYPE_UINT32:
        case HcclDataType::HCCL_DATA_TYPE_FP32:
            return sizeof(uint32_t);
        case HcclDataType::HCCL_DATA_TYPE_INT64:
        case HcclDataType::HCCL_DATA_TYPE_UINT64:
        case HcclDataType::HCCL_DATA_TYPE_FP64:
            return sizeof(uint64_t);
        case HcclDataType::HCCL_DATA_TYPE_INT128:
            return kInt128Bytes;
        default:
            return 0;
    }
}

} // namespace detail

struct CcuKernelArg {
    uint32_t rankId{0};
    uint32_t rankSize{1};
    uint32_t rootId{0};
    uint64_t payloadBytes{0};
    HcclDataType dataType{HcclDataType::HCCL_DATA_TYPE_FP32};
    HcclReduceOp reduceOp{HcclReduceOp::HCCL_REDUCE_SUM};
    uint32_t gateMask{CCU_GATE_MASK};
};

struct CcuRootedStageArgBase {
    uint32_t rankId{0};
    uint32_t rankSize{1};
    uint32_t rootId{0};
    uint32_t gateMask{CCU_GATE_MASK};
    uint64_t payloadBytes{0};

    CcuRootedStageArgBase() = default;
    CcuRootedStageArgBase(uint32_t rid, uint32_t rsize, uint32_t root, uint64_t bytes, uint32_t gMask = CCU_GATE_MASK)
        : rankId(rid), rankSize(rsize), rootId(root), gateMask(gMask), payloadBytes(bytes)
    {}
};

struct CcuReduceStageArg : public CcuRootedStageArgBase {
    HcclDataType dataType{HcclDataType::HCCL_DATA_TYPE_FP32};
    HcclDataType outputDataType{HcclDataType::HCCL_DATA_TYPE_FP32};
    HcclReduceOp reduceOp{HcclReduceOp::HCCL_REDUCE_SUM};

    CcuReduceStageArg() = default;
    CcuReduceStageArg(
        uint32_t rid, uint32_t rsize, uint32_t root, HcclDataType dt, HcclReduceOp op, uint64_t bytes,
        uint32_t gMask = CCU_GATE_MASK)
        : CcuRootedStageArgBase(rid, rsize, root, bytes, gMask), dataType(dt), outputDataType(dt), reduceOp(op)
    {}

    explicit CcuReduceStageArg(const CcuKernelArg& arg)
        : CcuReduceStageArg(
              arg.rankId, arg.rankSize, arg.rootId, arg.dataType, arg.reduceOp, arg.payloadBytes, arg.gateMask)
    {}
};

struct CcuBroadcastStageArg : public CcuRootedStageArgBase {
    using CcuRootedStageArgBase::CcuRootedStageArgBase;

    CcuBroadcastStageArg() = default;
    explicit CcuBroadcastStageArg(const CcuKernelArg& arg)
        : CcuRootedStageArgBase(arg.rankId, arg.rankSize, arg.rootId, arg.payloadBytes, arg.gateMask)
    {}
};

struct CcuGatherStageArg : public CcuRootedStageArgBase {
    using CcuRootedStageArgBase::CcuRootedStageArgBase;

    CcuGatherStageArg() = default;
    explicit CcuGatherStageArg(const CcuKernelArg& arg)
        : CcuRootedStageArgBase(arg.rankId, arg.rankSize, arg.rootId, arg.payloadBytes, arg.gateMask)
    {}
};

struct CcuScatterStageArg : public CcuRootedStageArgBase {
    using CcuRootedStageArgBase::CcuRootedStageArgBase;

    CcuScatterStageArg() = default;
    explicit CcuScatterStageArg(const CcuKernelArg& arg)
        : CcuRootedStageArgBase(arg.rankId, arg.rankSize, arg.rootId, arg.payloadBytes, arg.gateMask)
    {}
};

struct CcuStageRuntimeVars {
    std::vector<accu::Variable> input;
    std::vector<accu::Variable> output;
    std::vector<accu::Variable> token;
    accu::Variable transferAddrOffset;
    accu::Variable transferLoopCount;
    const accu::Variable* fullParallelParam{nullptr};
    const accu::Variable* dynamicGrain{nullptr};
    const accu::Variable* dynamicOffsetParam{nullptr};
    accu::Variable transferParallelParam;
    accu::Variable transferResidual;
    uint32_t notifyIndex{0};
    bool groupPreSynced{false};
    accu::Variable workOffset;
    std::optional<accu::Variable> workOutputOffset;
    accu::Variable workItemTableAddr;

    std::optional<accu::Event> gateEvent;
    std::optional<accu::Variable> routeAddr;
    accu::Variable* routeStatus{nullptr};
    uint64_t routeToken{0};
};

// Stable addresses are kept separate from the registers advanced by LoopGroup.
struct CcuSliceStables {
    std::vector<accu::LocalAddr> input;
    std::vector<accu::LocalAddr> output;
};

inline CcuSliceStables BindSliceStables(CcuStageRuntimeVars& sv, uint32_t rankSize)
{
    CcuSliceStables stables;
    stables.input.resize(rankSize);
    stables.output.resize(rankSize);
    for (uint32_t r = 0; r < rankSize; ++r) {
        stables.input[r].addr = sv.input[r];
        stables.input[r].addr += sv.workOffset;
        stables.output[r].addr = sv.output[r];
        stables.output[r].addr += sv.workOutputOffset.has_value() ? *sv.workOutputOffset : sv.workOffset;
        stables.input[r].token = sv.token[r];
        stables.output[r].token = sv.token[r];
    }
    return stables;
}

inline void OverwriteLoopAddr(accu::Address& loop, const accu::Address& stable, const accu::Variable& chunkOffset)
{
    loop = stable + chunkOffset;
}

inline void SyncRanksBeforeMove(const std::vector<ChannelHandle>& channels, uint32_t syncBit, uint32_t notifyIndex)
{
    const uint16_t mask = static_cast<uint16_t>(1u << syncBit);
    for (const auto& ch : channels) {
        detail::RequireCcuSuccess(accu::NotifyRecord(ch, notifyIndex, mask), "CCU pre-move NotifyRecord failed");
    }
    for (const auto& ch : channels) {
        detail::RequireCcuSuccess(accu::NotifyWait(ch, notifyIndex, mask), "CCU pre-move NotifyWait failed");
    }
}

// The emitting step owns the handles. A spare LocalAddr would reserve an address register.
class CcuChunkValue {
public:
    CcuChunkValue() = default;

    static CcuChunkValue InBank(accu::CcuBuffer* bank)
    {
        CcuChunkValue value;
        value.bank_ = bank;
        return value;
    }

    static CcuChunkValue InGm(accu::LocalAddr* addr)
    {
        CcuChunkValue value;
        value.gm_ = addr;
        return value;
    }

    bool InMs() const { return bank_ != nullptr; }
    accu::CcuBuffer& Bank() const { return *bank_; }
    accu::LocalAddr& Gm() const { return *gm_; }

private:
    accu::CcuBuffer* bank_{nullptr};
    accu::LocalAddr* gm_{nullptr};
};

class CcuLane {
public:
    CcuLane(
        accu::Event event, accu::CcuBuffer* banks, const std::vector<ChannelHandle>& channels,
        const accu::Variable& length)
        : event_(event), banks_(banks), channels_(&channels), length_(&length)
    {}

    accu::Event Event() const { return event_; }
    accu::CcuBuffer* Banks() const { return banks_; }
    const std::vector<ChannelHandle>& Channels() const { return *channels_; }
    const accu::Variable& Length() const { return *length_; }

    void Wait(uint16_t mask, const char* what) const { detail::RequireCcuSuccess(accu::EventWait(event_, mask), what); }

private:
    accu::Event event_;
    accu::CcuBuffer* banks_{nullptr};
    const std::vector<ChannelHandle>* channels_{nullptr};
    const accu::Variable* length_{nullptr};
};

class CcuPublishStep {
public:
    CcuPublishStep(uint32_t rankId, uint32_t rankSize, bool toPeers, bool selfCopy)
        : rankId_(rankId), rankSize_(rankSize), peerCount_(toPeers ? rankSize - 1 : 0), selfCopy_(selfCopy)
    {}

    uint32_t BankDemand() const { return 0; }
    bool ReadsPeers() const { return false; }

    HcclResult Reserve()
    {
        for (auto& addrs : peerDst_) {
            addrs.clear();
            addrs.reserve(peerCount_);
            for (uint32_t i = 0; i < peerCount_; ++i) {
                // Copied RemoteAddr wrappers alias address and token handles.
                addrs.emplace_back();
            }
        }
        return HcclResult::HCCL_SUCCESS;
    }

    void Bind(uint32_t slot, const CcuSliceStables& stables, const accu::Variable& offset)
    {
        uint32_t peer = 0;
        for (uint32_t r = 0; r < rankSize_; ++r) {
            accu::Address base;
            base = stables.output[r].addr;
            if (r == rankId_) {
                if (selfCopy_) {
                    OverwriteLoopAddr(selfDst_[slot].addr, base, offset);
                    selfDst_[slot].token = stables.output[r].token;
                }
            } else if (peer < peerCount_) {
                OverwriteLoopAddr(peerDst_[slot][peer].addr, base, offset);
                peerDst_[slot][peer].token = stables.output[r].token;
                ++peer;
            }
        }
    }

    void Emit(const CcuLane& lane, uint32_t slot, const CcuChunkValue& value)
    {
        const accu::Event event = lane.Event();
        const accu::Variable& length = lane.Length();
        uint16_t done = 0;
        uint32_t bit = 0;
        if (selfCopy_) {
            const uint16_t mask = static_cast<uint16_t>(1u << bit);
            if (value.InMs()) {
                detail::RequireCcuSuccess(
                    accu::LocalCopy(selfDst_[slot], value.Bank(), length, event, mask),
                    "CCU publish LocalCopy self failed");
            } else {
                detail::RequireCcuSuccess(
                    accu::LocalCopy(selfDst_[slot], value.Gm(), length, event, mask),
                    "CCU publish LocalCopy self failed");
            }
            done = static_cast<uint16_t>(done | mask);
            ++bit;
        }
        for (uint32_t peer = 0; peer < peerCount_; ++peer, ++bit) {
            const uint16_t mask = static_cast<uint16_t>(1u << bit);
            if (value.InMs()) {
                detail::RequireCcuSuccess(
                    accu::Write(lane.Channels()[peer], peerDst_[slot][peer], value.Bank(), length, event, mask),
                    "CCU publish Write peer failed");
            } else {
                detail::RequireCcuSuccess(
                    accu::Write(lane.Channels()[peer], peerDst_[slot][peer], value.Gm(), length, event, mask),
                    "CCU publish Write peer failed");
            }
            done = static_cast<uint16_t>(done | mask);
        }
        if (done != 0) {
            lane.Wait(done, "CCU publish EventWait failed");
        }
    }

private:
    uint32_t rankId_{0};
    uint32_t rankSize_{1};
    uint32_t peerCount_{0};
    bool selfCopy_{true};
    std::array<accu::LocalAddr, kCcuBufferSlots> selfDst_;
    std::array<std::vector<accu::RemoteAddr>, kCcuBufferSlots> peerDst_;
};

class CcuGmSourceStep {
public:
    explicit CcuGmSourceStep(uint32_t rankId) : rankId_(rankId) {}

    uint32_t BankDemand() const { return 0; }
    bool ReadsPeers() const { return false; }
    HcclResult Reserve() { return HcclResult::HCCL_SUCCESS; }

    void Bind(uint32_t slot, const CcuSliceStables& stables, const accu::Variable& offset)
    {
        OverwriteLoopAddr(src_[slot].addr, stables.input[rankId_].addr, offset);
        src_[slot].token = stables.input[rankId_].token;
    }

    CcuChunkValue Emit(const CcuLane&, uint32_t slot) { return CcuChunkValue::InGm(&src_[slot]); }

private:
    uint32_t rankId_{0};
    std::array<accu::LocalAddr, kCcuBufferSlots> src_;
};

struct CcuMsChunkSink {
    std::function<void(uint32_t slot, const accu::Variable& offset)> bind;
    std::function<void(const CcuLane& lane, uint32_t slot, const CcuChunkValue& value)> publish;
    bool readsPeers{false};
};

namespace detail {

template <typename Producer, typename = void>
struct ProducerResultInMs : std::false_type {};

template <typename Producer>
struct ProducerResultInMs<Producer, std::void_t<decltype(Producer::kResultInMs)>>
    : std::integral_constant<bool, Producer::kResultInMs> {};

} // namespace detail

template <typename Producer, typename Publisher>
class CcuComposedOp {
public:
    CcuComposedOp(uint32_t rankSize, Producer producer, Publisher publisher)
        : rankSize_(rankSize), producer_(std::move(producer)), publisher_(std::move(publisher))
    {}

    Producer& GetProducer() { return producer_; }
    Publisher& GetPublisher() { return publisher_; }

    HcclResult Init(uint32_t parallelChunks, uint32_t chunkBytes, CcuLoopGroupResourcePool& sharedResources)
    {
        HcclResult ret = producer_.Reserve();
        if (ret != HcclResult::HCCL_SUCCESS) {
            return ret;
        }
        ret = publisher_.Reserve();
        if (ret != HcclResult::HCCL_SUCCESS) {
            return ret;
        }
        const uint32_t bankDemand = std::max(producer_.BankDemand(), publisher_.BankDemand());
        return executor_.Init(parallelChunks, bankDemand, chunkBytes, sharedResources);
    }

    void Emit(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels)
    {
        if (!sv.groupPreSynced && (producer_.ReadsPeers() || publisher_.ReadsPeers())) {
            SyncRanksBeforeMove(channels, kSyncBeforeMoveBit, sv.notifyIndex);
        }
        const CcuSliceStables stables = BindSliceStables(sv, rankSize_);
        auto bindChunk = [this, stables](uint32_t slot, accu::Variable offset, accu::Variable length) {
            producer_.Bind(slot, stables, offset);
            publisher_.Bind(slot, stables, offset);
            lengths_[slot] = length;
        };
        auto emitChunk = [this, &channels](uint32_t slot) {
            const CcuLane lane(executor_.Event(slot), executor_.Buffers(slot), channels, lengths_[slot]);
            publisher_.Emit(lane, slot, producer_.Emit(lane, slot));
        };
        EmitAdaptive(sv, bindChunk, emitChunk);
    }

    void EmitExporting(CcuStageRuntimeVars& sv, const std::vector<ChannelHandle>& channels, const CcuMsChunkSink& sink)
    {
        static_assert(Producer::kResultInMs, "EmitExporting requires a producer that leaves its chunk in MS");
        if (!sv.groupPreSynced && (producer_.ReadsPeers() || sink.readsPeers)) {
            SyncRanksBeforeMove(channels, kSyncBeforeMoveBit, sv.notifyIndex);
        }
        const CcuSliceStables stables = BindSliceStables(sv, rankSize_);
        auto bindChunk = [this, stables, &sink](uint32_t slot, accu::Variable offset, accu::Variable length) {
            producer_.Bind(slot, stables, offset);
            sink.bind(slot, offset);
            lengths_[slot] = length;
        };
        auto emitChunk = [this, &channels, &sink](uint32_t slot) {
            const CcuLane lane(executor_.Event(slot), executor_.Buffers(slot), channels, lengths_[slot]);
            sink.publish(lane, slot, producer_.Emit(lane, slot));
        };
        EmitAdaptive(sv, bindChunk, emitChunk);
    }

private:
    static constexpr uint32_t kSyncBeforeMoveBit = 0u;

    template <typename BindChunk, typename EmitChunk>
    void EmitAdaptive(CcuStageRuntimeVars& sv, BindChunk& bindChunk, EmitChunk& emitChunk)
    {
        if (sv.fullParallelParam == nullptr) {
            executor_.Emit(
                sv.transferAddrOffset, sv.transferLoopCount, sv.transferParallelParam, sv.transferResidual, bindChunk,
                emitChunk);
            return;
        }
        if constexpr (!detail::ProducerResultInMs<Producer>::value) {
            executor_.Emit(
                sv.transferAddrOffset, sv.transferLoopCount, sv.transferParallelParam, sv.transferResidual, bindChunk,
                emitChunk, sv.fullParallelParam, 0, sv.dynamicGrain, sv.dynamicOffsetParam);
            return;
        } else {
            // Operand bank offsets and completion masks are immediate fields.
            // Emit each legal layout once and share the same eight banks per lane.
            auto emitLayout = [&](uint32_t m) {
                producer_.SetMsPerLoop(m);
                executor_.Emit(
                    sv.transferAddrOffset, sv.transferLoopCount, sv.transferParallelParam, sv.transferResidual,
                    bindChunk, emitChunk, sv.fullParallelParam, m * CCU_MS_SIZE);
            };
            constexpr uint32_t kWideMsFour = 4U;
            constexpr uint32_t kWideMsTwo = 2U;
            auto emitNarrow = [&]() {
                CCU_IF(sv.transferResidual == kWideMsTwo * CCU_MS_SIZE) { emitLayout(kWideMsTwo); }
                CCU_ELSE { emitLayout(1U); }
            };
            const uint32_t maxMs = MaxReduceMsPerLoop(rankSize_);
            if (maxMs == kWideMsFour) {
                CCU_IF(sv.transferResidual == kWideMsFour * CCU_MS_SIZE) { emitLayout(kWideMsFour); }
                CCU_ELSE { emitNarrow(); }
            } else if (maxMs == kWideMsTwo) {
                emitNarrow();
            } else {
                emitLayout(1U);
            }
        }
    }

    uint32_t rankSize_{1};
    Producer producer_;
    Publisher publisher_;
    CcuLoopGroupExecutor executor_;
    std::array<accu::Variable, kCcuBufferSlots> lengths_;
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_COLLECTIVE_COMMON_HPP
