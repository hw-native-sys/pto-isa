/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_TYPES_HPP
#define PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_TYPES_HPP

#include <cstddef>
#include <cstdint>

namespace pto::comm::rdma::in_die {

// The last, local-only MR has one page per send queue. Version 3 uses the pages
// for notify operands. Version 4 reserves them for external CQ publication.
constexpr uint32_t kHasNotifyOperands = 1;
constexpr uint32_t kOperandSlots = 1024;
constexpr uint32_t kOperandPageBytes = kOperandSlots * sizeof(int32_t);
constexpr uint32_t kPollBatch = 32;

#if defined(__CCE_AICORE__)
#define PTO_IN_DIE_INLINE __aicore__ inline
#else
#define PTO_IN_DIE_INLINE inline
#endif

// The first aligned word in each page holds [first CQ error:32 | successful head:32].
// It never shares a cache line with producer gates or another poller.
PTO_IN_DIE_INLINE uint64_t ExternalProgressAddress(uint64_t base, uint64_t size, uint32_t queueIndex)
{
    const uint64_t offset = uint64_t(queueIndex) * kOperandPageBytes;
    if (!base || base % sizeof(uint64_t) || offset + sizeof(uint64_t) > size || base > UINT64_MAX - offset) {
        return 0;
    }
    return base + offset;
}

PTO_IN_DIE_INLINE bool CqeReady(uint32_t word, uint32_t tail, uint32_t depth)
{
    return ((word >> 7) & 1U) != static_cast<uint32_t>((tail & depth) != 0);
}

PTO_IN_DIE_INLINE uint32_t CqeStatus(uint32_t word) { return (word >> 8) & 0xffU; }

PTO_IN_DIE_INLINE uint64_t CqDoorbell(uint32_t number, uint32_t tail)
{
    return number | (3U << 24) | (uint64_t(tail & 0xffffffU) << 32) | (1ULL << 56);
}

#undef PTO_IN_DIE_INLINE

struct Ring {
    uint64_t buffer;
    uint64_t doorbell;
    uint64_t head;
    uint64_t tail;
    uint32_t number;
    uint32_t depth;
    uint32_t stride;
};

// The low byte of COREID selects the physical AIV on one 2201 device.
constexpr uint32_t kCoreIdBits = 8;
constexpr uint32_t kCoreSlots = 1U << kCoreIdBits;

struct Gate {
    uint32_t interested[2];
    uint32_t victim;
};

struct Queue {
    Ring sq;
    Ring cq;
    uint32_t serviceLevel;
    uint32_t error;
    Gate gates[kCoreSlots - 1];
};

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_TYPES_HPP
