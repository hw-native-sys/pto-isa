/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// C++ API tier for GQM publish-subscribe (pto::publish, pto::subscribe),
// memory ordering (pto::fence), and intra-core PE barrier (pto::SYNC_CORE).
#ifndef PTO_GQM_SYNC_HPP_
#define PTO_GQM_SYNC_HPP_

#include "detail/pto_sync_notify_message.hpp"
#include "linx_gqm_sync.h"
#include "pto_gqm.hpp"
#include "pto_message.hpp"

namespace pto {

static_assert(VerifyMessageTags<SyncNotifyMessage>(), "SyncNotifyMessage must satisfy MSGB static tag contract");

inline constexpr uint64_t SA_COUNTER_DESC_MAGIC = UINT64_C(0x53415f434e545231);

// 64B-aligned Sync Agent (SA) counter instance (64B QUEUE_DESC + 8B request ring).
// Pre-initializes descriptor[0] as an empty 8B-element QUEUE_DESC so users may use
// pto::SaCounter directly with pto::publish / pto::subscribe without boilerplate
// host init, while also supporting dynamic pto::sa_counter_init / sa_counter_destroy.
template <size_t Capacity = 64>
struct alignas(64) SaCounterStorage {
    static_assert(Capacity > 0 && Capacity <= 511, "SA counter queue capacity must be in 1..511");
    static constexpr uint64_t kInitialDesc0 =
        (UINT64_C(2) << 18u) | (UINT64_C(1) << 20u) | ((static_cast<uint64_t>(Capacity) & UINT64_C(0x1ff)) << 22u);
    uint64_t descriptor[8]{kInitialDesc0, SA_COUNTER_DESC_MAGIC, 0u, 0u, 0u, 0u, 0u, 0u};
    uint64_t entries[Capacity]{};
};

using SaCounter = SaCounterStorage<64>;

enum FenceAccess : unsigned {
    FENCE_READ = LINX_FENCE_READ,
    FENCE_WRITE = LINX_FENCE_WRITE,
    FENCE_DEVICE = LINX_FENCE_DEVICE,
    FENCE_RW = LINX_FENCE_READ | LINX_FENCE_WRITE,
    FENCE_W_DEV = LINX_FENCE_WRITE | LINX_FENCE_DEVICE,
    FENCE_ALL = LINX_FENCE_READ | LINX_FENCE_WRITE | LINX_FENCE_DEVICE
};

// Memory ordering fence wrapping FENCE.D / DSB (pto-spec asl/scalar/sys/DSB.asl).
// Default pto::fence() emits fence.d 2, 6, ordering prior TSTORE writes before
// subsequent memory writes and GQM publish enqueue (#358); pto::fence<3, 7>()
// emits a full DSB (READ|WRITE -> READ|WRITE|DEVICE).
template <unsigned Pred = FENCE_WRITE, unsigned Succ = FENCE_W_DEV>
inline void fence()
{
    static_assert(Pred >= 1u && Pred <= 7u, "pto::fence Pred mask must be in 0x1..0x7");
    static_assert(Succ >= 1u && Succ <= 7u, "pto::fence Succ mask must be in 0x1..0x7");
    linx_fence_d(Pred, Succ);
}

inline void fence(unsigned pred, unsigned succ) { linx_fence_d(pred, succ); }

// Intra-core PE barrier at the same instruction tier as pto::fence.
inline void SYNC_CORE() { linx_sync_core(); }

// Sync Agent counter lifecycle (#358). Internal sa_op is encapsulated in the intrinsic tier.
inline ::pto::gqm::Status sa_counter_init(uintptr_t counter, uint16_t capacity = 0)
{
    return {linx_gqm_sa_counter_init(counter, capacity)};
}

template <size_t Capacity>
inline ::pto::gqm::Status sa_counter_init(SaCounterStorage<Capacity>* counter, uint16_t capacity = 0)
{
    const uint16_t cap = (capacity == 0u) ? static_cast<uint16_t>(Capacity) : capacity;
    return {linx_gqm_sa_counter_init(reinterpret_cast<uintptr_t>(counter), cap)};
}

template <typename T>
inline ::pto::gqm::Status sa_counter_init(T* counter, uint16_t capacity = 0)
{
    return {linx_gqm_sa_counter_init(reinterpret_cast<uintptr_t>(counter), capacity)};
}

inline ::pto::gqm::Status sa_counter_destroy(uintptr_t counter) { return {linx_gqm_sa_counter_destroy(counter)}; }

template <typename T>
inline ::pto::gqm::Status sa_counter_destroy(T* counter)
{
    return {linx_gqm_sa_counter_destroy(reinterpret_cast<uintptr_t>(counter))};
}

// Publish & subscribe C++ APIs (#358): counter is the address of an SA instance.
// Internal sa_op and notify_endpoint stay encapsulated in the intrinsic tier.
inline ::pto::gqm::Status publish(uintptr_t counter) { return {linx_gqm_sa_publish(counter)}; }

template <typename T>
inline ::pto::gqm::Status publish(T* counter)
{
    return {linx_gqm_sa_publish(reinterpret_cast<uintptr_t>(counter))};
}

inline ::pto::gqm::Status subscribe(uintptr_t counter, uint16_t threshold, uint32_t msgb_id = 0)
{
    return {linx_gqm_sa_subscribe_on(counter, threshold, msgb_id)};
}

template <typename T>
inline ::pto::gqm::Status subscribe(T* counter, uint16_t threshold, uint32_t msgb_id = 0)
{
    return {linx_gqm_sa_subscribe_on(reinterpret_cast<uintptr_t>(counter), threshold, msgb_id)};
}

} // namespace pto

#if defined(__CPU_SIM)
#include "../pto/cpu/linx/collective_runtime.hpp"
#endif

#endif // PTO_GQM_SYNC_HPP_
