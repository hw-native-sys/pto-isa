/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_LOOPGROUP_HPP
#define PTO_COMM_ASYNC_CCU_CCU_LOOPGROUP_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_loopgroup.hpp is a host-only header and cannot be included in device code."
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include "hcomm/ccu/ccu_primitives.hpp"

#include "pto/comm/async/ccu/ccu_go_size.hpp"

namespace pto {
namespace comm {
namespace ccu {

// Use the CCU_SCHED quotas until the instance's die budgets have been queried.
inline constexpr uint32_t kCcuSchedMsBudget = 128;
inline constexpr uint32_t kCcuMsModeMsBudget = 1024;
inline constexpr uint32_t kCcuSchedEventBudget = 48;

struct BoundCcuDieBudget {
    bool bound{false};
    uint32_t dieId{0};
    uint32_t ms{0};
    uint32_t events{0};
};

inline BoundCcuDieBudget& BoundCcuDieBudgetSlot()
{
    static thread_local BoundCcuDieBudget slot;
    return slot;
}

inline void PublishBoundCcuDieBudget(uint32_t dieId, uint32_t ms, uint32_t events)
{
    auto& slot = BoundCcuDieBudgetSlot();
    slot.bound = true;
    slot.dieId = dieId;
    slot.ms = ms;
    slot.events = events;
}
inline constexpr uint32_t kMaxMsBufsPerKernel = kCcuMsModeMsBudget;

inline uint32_t ActiveCcuMsBudget()
{
    const BoundCcuDieBudget& slot = BoundCcuDieBudgetSlot();
    if (slot.bound && slot.ms > 0) {
        return slot.ms;
    }
    return kCcuSchedMsBudget;
}

inline uint32_t ActiveCcuEventBudget()
{
    const BoundCcuDieBudget& slot = BoundCcuDieBudgetSlot();
    if (slot.bound && slot.events > 0) {
        return slot.events;
    }
    return kCcuSchedEventBudget;
}

inline uint32_t DefaultParallelChunks(uint32_t banksPerLane)
{
    if (banksPerLane == 0) {
        banksPerLane = 1;
    }
    const uint32_t byMs = std::max(kMinLoopCount, ActiveCcuMsBudget() / banksPerLane);
    const uint32_t byEvent = std::max(kMinLoopCount, ActiveCcuEventBudget());
    return std::min({byMs, byEvent, kMaxParallelChunks});
}

// The reduce instruction encodes the operand count in three bits.
inline constexpr uint32_t kCcuReduceMaxOperands = 8;

// Transfer-head bank indices must fit the 16-bit completion mask.
inline constexpr uint32_t kCcuLaneEventMaskBits = 16;

namespace detail {

// Zero denotes an unset or invalid override. Keep the original positive int range.
inline uint32_t ReadPositiveEnv(const char* name, std::atomic_flag& warned)
{
    const char* env = std::getenv(name);
    if (env == nullptr || *env == '\0') {
        return 0;
    }
    const char* end = env + std::strlen(env);
    int value = 0;
    const auto result = std::from_chars(env, end, value);
    if (result.ec != std::errc{} || result.ptr != end || value <= 0) {
        if (!warned.test_and_set(std::memory_order_relaxed)) {
            std::fprintf(
                stderr, "[CCU] Invalid %s, expected decimal digits only in range 1..INT_MAX. Using default.\n", name);
        }
        return 0;
    }
    return static_cast<uint32_t>(value);
}

inline uint32_t MsBanksPerLaneOverride()
{
    static std::atomic_flag warned = ATOMIC_FLAG_INIT;
    return ReadPositiveEnv("PTO_CCU_MS_BANKS_PER_LANE", warned);
}

} // namespace detail

inline uint32_t ActiveMsBanksPerLane()
{
    const uint32_t requested = detail::MsBanksPerLaneOverride();
    return requested == 0 ? CCU_MS_INTERLEAVE : std::min(requested, kCcuLaneEventMaskBits);
}

inline constexpr uint32_t OperandAwareMsPerLoop(uint32_t operandCount, uint32_t banksPerLane = CCU_MS_INTERLEAVE)
{
    return operandCount == 0 ? 1 : std::max(1u, banksPerLane / operandCount);
}

inline constexpr uint32_t OperandAwareChunkBytes(uint32_t operandCount, uint32_t banksPerLane = CCU_MS_INTERLEAVE)
{
    return OperandAwareMsPerLoop(operandCount, banksPerLane) * CCU_MS_SIZE;
}

inline constexpr uint32_t CompactOperandBanksPerLane(uint32_t operandCount) { return std::max(1u, operandCount); }

inline constexpr uint32_t CompactOperandChunkBytes() { return CCU_MS_SIZE; }

} // namespace ccu
} // namespace comm
} // namespace pto

namespace pto {
namespace comm {
namespace ccu {

namespace executor_accu = ::AscendC::ccu;

// Sequential stages of one Mission can reuse MS and CKE resources.
class CcuLoopGroupResourcePool {
public:
    explicit CcuLoopGroupResourcePool(uint32_t minimumStride = 0) : minimumStride_(minimumStride) {}

    uint32_t LaneStride(uint32_t demand) const { return demand == 0 ? 0 : std::max(demand, minimumStride_); }

    // The stride counts MS banks per lane. Zero reserves only CKE resources.
    HcclResult Acquire(uint32_t parallelChunks, uint32_t ccuBufferStride)
    {
        if (parallelChunks < kMinLoopCount || parallelChunks > kMaxParallelChunks ||
            (ccuBufferStride != 0 && ccuBufferStride > kCcuLaneEventMaskBits) ||
            (ccuBufferStride != 0 && parallelChunks > kMaxMsBufsPerKernel / ccuBufferStride) ||
            (parallelChunks_ != 0 && parallelChunks_ != parallelChunks) ||
            (bufferStride_ != 0 && ccuBufferStride != 0 && bufferStride_ != ccuBufferStride)) {
            return HcclResult::HCCL_E_PARA;
        }

        parallelChunks_ = parallelChunks;
        if (events_ == nullptr) {
            events_ = std::make_unique<executor_accu::Array<executor_accu::Event>>(parallelChunks_);
        }
        if (ccuBufferStride != 0 && buffers_ == nullptr) {
            bufferStride_ = ccuBufferStride;
            buffers_ =
                std::make_unique<executor_accu::Array<executor_accu::CcuBuffer>>(parallelChunks_ * bufferStride_);
        }
        return HcclResult::HCCL_SUCCESS;
    }

    executor_accu::Event Event(uint32_t slot) const { return (*events_)[slot]; }

    executor_accu::CcuBuffer* Buffers(uint32_t slot, uint32_t ccuBufferStride) const
    {
        if (ccuBufferStride == 0 || buffers_ == nullptr || bufferStride_ == 0) {
            return nullptr;
        }
        return &(*buffers_)[slot * bufferStride_];
    }

private:
    uint32_t parallelChunks_{0};
    uint32_t minimumStride_{0};
    uint32_t bufferStride_{0};
    std::unique_ptr<executor_accu::Array<executor_accu::Event>> events_;
    std::unique_ptr<executor_accu::Array<executor_accu::CcuBuffer>> buffers_;
};

// A Loop belongs to one LoopGroup. The main and remainder groups use distinct Loops.
class CcuLoopGroupExecutor {
public:
    HcclResult Init(uint32_t parallelChunks, uint32_t ccuBufferStride, uint32_t chunkBytes = CCU_MS_SIZE)
    {
        return Init(parallelChunks, ccuBufferStride, chunkBytes, ownResources_);
    }

    HcclResult Init(
        uint32_t parallelChunks, uint32_t ccuBufferStride, uint32_t chunkBytes,
        CcuLoopGroupResourcePool& sharedResources)
    {
        if (chunkBytes < CCU_MS_SIZE || chunkBytes > CCU_MS_INTERLEAVE * CCU_MS_SIZE || chunkBytes % CCU_MS_SIZE != 0) {
            return HcclResult::HCCL_E_PARA;
        }
        ccuBufferStride = sharedResources.LaneStride(ccuBufferStride);
        const HcclResult ret = sharedResources.Acquire(parallelChunks, ccuBufferStride);
        if (ret != HcclResult::HCCL_SUCCESS) {
            return ret;
        }
        parallelChunks_ = parallelChunks;
        ccuBufferStride_ = ccuBufferStride;
        chunkBytes_ = chunkBytes;
        resources_ = &sharedResources;
        return HcclResult::HCCL_SUCCESS;
    }

    executor_accu::Event Event(uint32_t slot) const { return resources_->Event(slot); }

    executor_accu::CcuBuffer* Buffers(uint32_t slot) const { return resources_->Buffers(slot, ccuBufferStride_); }

    template <typename BindChunk, typename EmitChunk>
    void Emit(
        executor_accu::Variable transferAddrOffset, executor_accu::Variable transferLoopCount,
        executor_accu::Variable transferParallelParam, executor_accu::Variable transferResidual, BindChunk&& bindChunk,
        EmitChunk&& emitChunk, const executor_accu::Variable* fullParallelParam = nullptr, uint32_t grain = 0,
        const executor_accu::Variable* dynamicGrain = nullptr,
        const executor_accu::Variable* dynamicOffsetParam = nullptr)
    {
        const uint32_t activeGrain = grain == 0 ? chunkBytes_ : grain;
        EmitMainGroup(
            transferLoopCount, bindChunk, emitChunk, fullParallelParam, activeGrain, dynamicGrain, dynamicOffsetParam);
        EmitRemainderGroup(
            transferAddrOffset, transferParallelParam, transferResidual, bindChunk, emitChunk, activeGrain,
            dynamicGrain, dynamicOffsetParam);
    }

private:
    static constexpr auto kRemainderLoopCount = 2;

    template <typename BindChunk, typename EmitChunk>
    void EmitMainGroup(
        executor_accu::Variable transferLoopCount, BindChunk&& bindChunk, EmitChunk&& emitChunk,
        const executor_accu::Variable* fullParallelParam, uint32_t activeGrain,
        const executor_accu::Variable* dynamicGrain, const executor_accu::Variable* dynamicOffsetParam)
    {
        CCU_IF(transferLoopCount != 0)
        {
            executor_accu::Variable offset;
            offset = 0;
            executor_accu::Variable length;
            if (dynamicGrain != nullptr) {
                length = *dynamicGrain;
            } else {
                length = activeGrain;
            }
            bindChunk(0, offset, length);

            executor_accu::Func mainBody([&emitChunk]() { emitChunk(0); });
            executor_accu::Variable loopParam;
            executor_accu::Variable parallelCfg;
            if (fullParallelParam != nullptr) {
                loopParam = transferLoopCount;
                parallelCfg = *fullParallelParam;
            } else {
                loopParam = EncodeLoopParam(0, static_cast<uint64_t>(activeGrain) * parallelChunks_, 0);
                loopParam = loopParam + transferLoopCount;
                parallelCfg = EncodeParallelParam(parallelChunks_ - 1, 0, 1);
            }
            executor_accu::Loop mainLoop(loopParam, mainBody);
            executor_accu::Variable offsetCfg;
            if (dynamicOffsetParam != nullptr) {
                offsetCfg = *dynamicOffsetParam;
            } else {
                offsetCfg = EncodeOffsetParam(activeGrain, ccuBufferStride_, 1);
            }
            std::vector<executor_accu::Loop> loops{mainLoop};
            executor_accu::LoopGroup mainGroup(parallelCfg, offsetCfg, /*maxLoopNum=*/1, loops);
        }
    }

    template <typename BindChunk, typename EmitChunk>
    void EmitRemainderGroup(
        executor_accu::Variable transferAddrOffset, executor_accu::Variable transferParallelParam,
        executor_accu::Variable transferResidual, BindChunk&& bindChunk, EmitChunk&& emitChunk, uint32_t activeGrain,
        const executor_accu::Variable* dynamicGrain, const executor_accu::Variable* dynamicOffsetParam)
    {
        CCU_IF(transferParallelParam != 0)
        {
            executor_accu::Variable residualOffset;
            residualOffset = transferAddrOffset;
            bindChunk(0, residualOffset, transferResidual);

            executor_accu::Variable fullChunkOffset;
            fullChunkOffset = transferAddrOffset + transferResidual;
            executor_accu::Variable fullChunkLength;
            if (dynamicGrain != nullptr) {
                fullChunkLength = *dynamicGrain;
            } else {
                fullChunkLength = activeGrain;
            }
            bindChunk(1, fullChunkOffset, fullChunkLength);

            executor_accu::Func residualBody([&emitChunk]() { emitChunk(0); });
            executor_accu::Func fullChunkBody([&emitChunk]() { emitChunk(1); });
            executor_accu::Variable residualLoopParam;
            residualLoopParam = EncodeLoopParam(0, 0, 1);
            executor_accu::Variable fullChunkLoopParam;
            fullChunkLoopParam = EncodeLoopParam(0, 0, 1);
            executor_accu::Loop residualLoop(residualLoopParam, residualBody);
            executor_accu::Loop fullChunkLoop(fullChunkLoopParam, fullChunkBody);

            executor_accu::Variable offsetCfg;
            if (dynamicOffsetParam != nullptr) {
                offsetCfg = *dynamicOffsetParam;
            } else {
                offsetCfg = EncodeOffsetParam(activeGrain, ccuBufferStride_, 1);
            }
            std::vector<executor_accu::Loop> loops{residualLoop, fullChunkLoop};
            executor_accu::LoopGroup remainderGroup(
                transferParallelParam, offsetCfg, /*maxLoopNum=*/kRemainderLoopCount, loops);
        }
    }

    uint32_t parallelChunks_{0};
    uint32_t ccuBufferStride_{0};
    uint32_t chunkBytes_{CCU_MS_SIZE};
    CcuLoopGroupResourcePool ownResources_;
    CcuLoopGroupResourcePool* resources_{nullptr};
};

} // namespace ccu
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_CCU_CCU_LOOPGROUP_HPP
