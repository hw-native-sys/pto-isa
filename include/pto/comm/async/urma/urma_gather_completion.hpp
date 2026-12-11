/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_GATHER_COMPLETION_HPP
#define PTO_COMM_ASYNC_URMA_GATHER_COMPLETION_HPP

#ifdef PTO_URMA_SUPPORTED

#include "pto/comm/async/urma/urma_gather_runtime.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

AICORE inline bool ValidateUrmaGatherCompletionSlot(
    const AsyncEvent& event, const AsyncSession& session, __gm__ UrmaGatherCompletionSlotHeader*& slot,
    UrmaCqePolicy& policy)
{
    slot = reinterpret_cast<__gm__ UrmaGatherCompletionSlotHeader*>(event.handle);
    DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(slot), sizeof(*slot));
    __gm__ UrmaInfo* info = reinterpret_cast<__gm__ UrmaInfo*>(session.contextGm);
    policy = static_cast<UrmaCqePolicy>(slot->cqePolicy);
    if (slot->generation != event.urmaTargetCqe || slot->state != UrmaGatherSlotState::Published ||
        slot->targetCount == 0U || slot->targetCount > info->gatherQueueStageCapacity ||
        slot->slotBytes != info->gatherCompletionSlotStride ||
        (policy != UrmaCqePolicy::OneCqe && policy != UrmaCqePolicy::Final)) {
        return false;
    }
    return true;
}

AICORE inline bool IsUrmaGatherInlineEvent(const AsyncEvent& event)
{
    return event.urmaJettyCount == kUrmaGatherInlineEvent || event.urmaJettyCount == kUrmaGatherMultiJettyEvent;
}

AICORE inline uint32_t UrmaGatherInlineTargetCount(const AsyncEvent& event)
{
    if (event.urmaJettyCount == kUrmaGatherInlineEvent) {
        return 1U;
    }
    const uint32_t count = event.urmaTargetCqe >> kUrmaInlineJettyCountShift;
    return count <= kUrmaMaxJettiesPerCore ? count : 0U;
}

AICORE inline UrmaCompletionTarget UrmaGatherInlineTarget(const AsyncEvent& event, uint32_t peer, uint32_t index)
{
    UrmaCompletionTarget target{};
    target.peer = peer;
    target.targetBbSequence = event.urmaTargetBbPerJetty[index];
    if (event.urmaJettyCount == kUrmaGatherInlineEvent) {
        target.jettyIndex = event.urmaJettyBase;
        target.beginCqeSequence = event.urmaTargetCqePerJetty[0];
        target.endCqeSequence = event.urmaTargetCqe;
    } else {
        constexpr uint32_t slotMask = (1U << kUrmaInlineJettyBits) - 1U;
        const uint32_t slot = (event.urmaTargetCqe >> (kUrmaInlineJettyBits * index)) & slotMask;
        target.jettyIndex = event.urmaJettyBase + slot;
        target.beginCqeSequence = event.urmaBeginCqePerJetty[index];
        target.endCqeSequence = event.urmaTargetCqePerJetty[index];
    }
    return target;
}

AICORE inline bool UrmaGatherInlineEventComplete(const AsyncEvent& event, const AsyncSession& session, bool blocking)
{
    uint32_t peer = 0U;
    UrmaCqePolicy policy = UrmaCqePolicy::NoCqe;
    const uint32_t count = UrmaGatherInlineTargetCount(event);
    if (count == 0U || !DecodeUrmaGatherInlineHandle(event.handle, peer, policy)) {
        return false;
    }
    for (uint32_t index = 0U; index < count; ++index) {
        const UrmaCompletionTarget target = UrmaGatherInlineTarget(event, peer, index);
        bool completed = false;
        if (!UrmaPollCqAt(
                session, peer, target.jettyIndex, target.targetBbSequence, target.endCqeSequence, blocking,
                completed) ||
            !completed) {
            return false;
        }
    }
    return true;
}

AICORE inline bool UrmaGatherEventComplete(const AsyncEvent& event, const AsyncSession& session, bool blocking)
{
    if (event.engine != DmaEngine::URMA || !session.valid || session.engine != DmaEngine::URMA ||
        session.contextGm == nullptr) {
        return false;
    }
    if (event.urmaJettyCount == kUrmaGatherNoCompletionEvent) {
        return false;
    }
    if (IsUrmaGatherInlineEvent(event)) {
        return UrmaGatherInlineEventComplete(event, session, blocking);
    }
    if (event.urmaJettyCount != kUrmaGatherSlotEvent) {
        return false;
    }
    __gm__ UrmaGatherCompletionSlotHeader* slot = nullptr;
    UrmaCqePolicy policy = UrmaCqePolicy::NoCqe;
    if (!ValidateUrmaGatherCompletionSlot(event, session, slot, policy)) {
        return false;
    }
    __gm__ UrmaCompletionTarget* targets = UrmaGatherSlotTargets(slot);
    for (uint32_t targetIndex = 0U; targetIndex < slot->targetCount; ++targetIndex) {
        bool completed = false;
        __gm__ const UrmaCompletionTarget* target = targets + targetIndex;
        if (!UrmaPollCqAt(
                session, target->peer, target->jettyIndex, target->targetBbSequence, target->endCqeSequence, blocking,
                completed) ||
            !completed) {
            return false;
        }
    }
    if (blocking) {
        slot->state = UrmaGatherSlotState::Retired;
        DcciCachelines(reinterpret_cast<__gm__ uint8_t*>(slot), sizeof(*slot));
    }
    return true;
}

AICORE inline uint32_t UrmaGatherInlineCompletionRecordCount(const AsyncEvent& event, const AsyncSession& session)
{
    uint32_t peer = 0U;
    UrmaCqePolicy policy = UrmaCqePolicy::NoCqe;
    const uint32_t targetCount = UrmaGatherInlineTargetCount(event);
    if (targetCount == 0U || !DecodeUrmaGatherInlineHandle(event.handle, peer, policy)) {
        return kCompletionRecordCountError;
    }
    uint32_t count = 0U;
    for (uint32_t index = 0U; index < targetCount; ++index) {
        const UrmaCompletionTarget target = UrmaGatherInlineTarget(event, peer, index);
        const uint32_t records = policy == UrmaCqePolicy::Final ? 1U : target.endCqeSequence - target.beginCqeSequence;
        AsyncCompletionRecord record{};
        if (records == 0U || count > UINT32_MAX - records ||
            !GetUrmaCompletionRecordAt(session, peer, target.jettyIndex, target.endCqeSequence, record)) {
            return kCompletionRecordCountError;
        }
        count += records;
    }
    return count;
}

AICORE inline uint32_t UrmaGatherCompletionRecordCount(const AsyncEvent& event, const AsyncSession& session)
{
    if (event.engine != DmaEngine::URMA || !session.valid || session.engine != DmaEngine::URMA ||
        session.contextGm == nullptr) {
        return kCompletionRecordCountError;
    }
    if (event.urmaJettyCount == kUrmaGatherNoCompletionEvent) {
        return kCompletionRecordCountError;
    }
    if (IsUrmaGatherInlineEvent(event)) {
        return UrmaGatherInlineCompletionRecordCount(event, session);
    }
    if (event.urmaJettyCount != kUrmaGatherSlotEvent) {
        return kCompletionRecordCountError;
    }
    __gm__ UrmaGatherCompletionSlotHeader* slot = nullptr;
    UrmaCqePolicy policy = UrmaCqePolicy::NoCqe;
    if (!ValidateUrmaGatherCompletionSlot(event, session, slot, policy)) {
        return kCompletionRecordCountError;
    }
    uint32_t count = 0U;
    __gm__ UrmaCompletionTarget* targets = UrmaGatherSlotTargets(slot);
    for (uint32_t targetIndex = 0U; targetIndex < slot->targetCount; ++targetIndex) {
        const uint32_t targetCount = policy == UrmaCqePolicy::Final ?
                                         1U :
                                         targets[targetIndex].endCqeSequence - targets[targetIndex].beginCqeSequence;
        AsyncCompletionRecord record{};
        if (targetCount == 0U || count > UINT32_MAX - targetCount ||
            !GetUrmaCompletionRecordAt(
                session, targets[targetIndex].peer, targets[targetIndex].jettyIndex,
                targets[targetIndex].endCqeSequence, record)) {
            return kCompletionRecordCountError;
        }
        count += targetCount;
    }
    return count;
}

AICORE inline AsyncCompletionRecord UrmaGatherInlineCompletionRecordAt(
    const AsyncEvent& event, const AsyncSession& session, uint32_t recordIndex, AsyncCompletionRecord& record)
{
    uint32_t peer = 0U;
    UrmaCqePolicy policy = UrmaCqePolicy::NoCqe;
    if (!DecodeUrmaGatherInlineHandle(event.handle, peer, policy)) {
        return record;
    }
    const uint32_t targetCount = UrmaGatherInlineTargetCount(event);
    for (uint32_t index = 0U; index < targetCount; ++index) {
        const UrmaCompletionTarget target = UrmaGatherInlineTarget(event, peer, index);
        const uint32_t count = policy == UrmaCqePolicy::Final ? 1U : target.endCqeSequence - target.beginCqeSequence;
        if (recordIndex < count) {
            const uint32_t cqe =
                policy == UrmaCqePolicy::Final ? target.endCqeSequence : target.beginCqeSequence + recordIndex + 1U;
            (void)GetUrmaCompletionRecordAt(session, peer, target.jettyIndex, cqe, record);
            return record;
        }
        recordIndex -= count;
    }
    return record;
}

AICORE inline AsyncCompletionRecord UrmaGatherCompletionRecordAt(
    const AsyncEvent& event, const AsyncSession& session, uint32_t recordIndex)
{
    AsyncCompletionRecord record{};
    if (event.engine != DmaEngine::URMA || !session.valid || session.engine != DmaEngine::URMA ||
        session.contextGm == nullptr) {
        return record;
    }
    if (IsUrmaGatherInlineEvent(event)) {
        return UrmaGatherInlineCompletionRecordAt(event, session, recordIndex, record);
    }
    if (event.urmaJettyCount != kUrmaGatherSlotEvent) {
        return record;
    }
    __gm__ UrmaGatherCompletionSlotHeader* slot = nullptr;
    UrmaCqePolicy policy = UrmaCqePolicy::NoCqe;
    if (!ValidateUrmaGatherCompletionSlot(event, session, slot, policy)) {
        return record;
    }
    __gm__ UrmaCompletionTarget* targets = UrmaGatherSlotTargets(slot);
    for (uint32_t targetIndex = 0U; targetIndex < slot->targetCount; ++targetIndex) {
        __gm__ const UrmaCompletionTarget* target = targets + targetIndex;
        const uint32_t count = policy == UrmaCqePolicy::Final ? 1U : target->endCqeSequence - target->beginCqeSequence;
        if (recordIndex < count) {
            const uint32_t targetCqe =
                policy == UrmaCqePolicy::Final ? target->endCqeSequence : target->beginCqeSequence + recordIndex + 1U;
            (void)GetUrmaCompletionRecordAt(session, target->peer, target->jettyIndex, targetCqe, record);
            return record;
        }
        recordIndex -= count;
    }
    return record;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_URMA_SUPPORTED
#endif // PTO_COMM_ASYNC_URMA_GATHER_COMPLETION_HPP
