/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_TYPES_HPP
#define PTO_COMM_ASYNC_CCU_CCU_TYPES_HPP

// CCU backend types — POD structs shared between host and AIV code.
// Safe to include from both g++ and bisheng compilation units.

#include <cstddef>
#include <cstdint>

namespace pto {
namespace comm {
namespace ccu {

inline constexpr uint32_t kCcuBufferSlots = 2U;
inline constexpr std::size_t kCcuRequestAlignment = 64U;

// Gate descriptor: minimal ABI struct describing one CKE-based gate that a
// CCU stream is waiting on. Produced by the CCU kernel (GeneArgs → Publish)
// and consumed by the AIV trigger entry (pto::comm::CkeTrigger) or
// host trigger path.
struct CcuGateDescriptor {
    uint64_t mmioAddr; // Per-CKE 8B slot VA from rtGetDevResAddress(dieId, ckeId)
    uint32_t dieId;    // Physical die index (matches driver udie_idx, typically 0 or 1)
    uint32_t ckeId;    // CKE entry index (0-based, resolved during Translate)
    uint32_t mask;     // 16-bit signal-event mask (low 16 bits used)
    uint32_t resv;
};

static_assert(sizeof(CcuGateDescriptor) == 24, "CcuGateDescriptor ABI size changed: update consumers");
static_assert(alignof(CcuGateDescriptor) == 8, "CcuGateDescriptor must be 8-byte aligned");

constexpr uint32_t CCU_GATE_MASK = 1u << 0;

// State addresses are aligned and collective sequence values fit in 32 bits.
inline constexpr uint64_t kCcuP2pContextTag = 1;
inline constexpr uint64_t kCcuP2pSequenceTag = uint64_t{1} << 63;

} // namespace ccu

struct CcuExecContext {
    uint64_t stateVA{0};
};

struct CcuEvent {
    // Finish reading the event before its completion record is reused or freed.
    uint64_t recordVA{0};
    uint64_t seq{0};

#ifdef PTO_INTERNAL
    PTO_INTERNAL bool valid() const { return recordVA != 0 && seq != 0; }
    PTO_INTERNAL bool Wait() const;
#else
    bool valid() const { return recordVA != 0 && seq != 0; }
    bool Wait() const;
#endif
};
static_assert(sizeof(CcuExecContext) == sizeof(uint64_t));
static_assert(sizeof(CcuEvent) == 2 * sizeof(uint64_t));

} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_CCU_CCU_TYPES_HPP
