/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include "kernel_operator.h"
#include "common/dispatch_mega_combine_tiling.h"

#if defined(__DAV_VEC__)
// Events are addressed by ordered (source pipe, destination pipe, event ID).
// Use distinct numeric ID bands for simultaneously live services as well.
// Dispatch and TopK share scratch and never run together. Local SwiGLU
// retires before local Combine starts, so their high-priority ID can be reused.
constexpr uint32_t kPriorityDispatchRingEvents = 6U; // IDs 0..5
constexpr event_t kPriorityDispatchScalarEvent = EVENT_ID5;
constexpr event_t kPrioritySwigluEvent = EVENT_ID6;
constexpr event_t kPriorityCombineEvent = EVENT_ID6;
constexpr event_t kPriorityProgressEvent = EVENT_ID7;
// TopK starts after Dispatch retirement. Its input ring uses 0..3 and
// output ring uses 4..5; Combine and Progress keep 6 and 7.
constexpr event_t kPriorityTopkInput0Event = EVENT_ID0;
constexpr event_t kPriorityTopkOutput0Event = EVENT_ID4;
constexpr event_t kPriorityTopkOutput1Event = EVENT_ID5;
constexpr event_t kPriorityTopkScalarEvent = EVENT_ID5;
constexpr event_t kPriorityTopkVectorDoneEvent = EVENT_ID4;
static_assert(kPriorityDispatchRingEvents <= static_cast<uint32_t>(kPrioritySwigluEvent));
static_assert(kPriorityCombineEvent != kPriorityTopkScalarEvent);
static_assert(kPriorityCombineEvent != kPriorityTopkVectorDoneEvent);
static_assert(kPriorityCombineEvent != kPriorityProgressEvent);
static_assert(static_cast<uint32_t>(kPriorityTopkInput0Event) + 4U <= static_cast<uint32_t>(kPriorityTopkOutput0Event));
static_assert(kPriorityTopkOutput1Event != kPriorityCombineEvent);
#endif

// Only control availability and payload submission are mirrored; the original SSBUF controls, FIX payloads,
// hardware READY/FREE events and AIC scheduling are unchanged.
// Reset occurs before mixed-core admission, one writer per 64B line.
enum class PriorityCvKind : uint32_t { Gmm1Payload, Gmm1Control, Gmm2Payload, Gmm2Control };
AICORE inline bool PrioritySimdEnabled(const __gm__ MegaMoeTilingData* tiling)
{
    return tiling->priorityCvOffset != 0U;
}
AICORE inline __gm__ uint32_t* PriorityCvAt(
    GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t core, PriorityCvKind kind)
{
    if (!PrioritySimdEnabled(tiling))
        return nullptr;
    return reinterpret_cast<__gm__ uint32_t*>(
        workspace + tiling->priorityCvOffset +
        (core * kPriorityCvSignalsPerCore + static_cast<uint32_t>(kind)) * kPriorityCvSignalBytes);
}
// A payload sequence is a submission hint, not a data-ready flag.
// Hardware READY/FREE events still guard actual reads and buffer reuse.
AICORE inline void PriorityCvPublish(__gm__ uint32_t* signal, uint32_t sequence)
{
    if (signal != nullptr)
        st_dev(sequence, signal, 0);
}
AICORE inline bool PriorityCvReady(__gm__ uint32_t* signal, uint32_t sequence)
{
    return signal != nullptr && ld_dev(signal, 0) >= sequence;
}
AICORE inline void ResetPriorityCv(GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling)
{
    if (!PrioritySimdEnabled(tiling))
        return;
    auto* base = PriorityCvAt(workspace, tiling, 0U, PriorityCvKind::Gmm1Payload);
    for (uint32_t i = 0; i < tiling->fixedGroupTiling.physicalAicNum * kPriorityCvSignalsPerCore; ++i)
        st_dev(0U, base + i * (kPriorityCvSignalBytes / sizeof(uint32_t)), 0);
    dsb(DSB_DDR);
}
