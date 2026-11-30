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

// When this bit is set in RdmaInfo::reserved, the business MR table is followed
// by the local-only MR for one page of notification operands per send queue.
constexpr uint32_t kHasNotifyOperands = 1;
constexpr uint32_t kOperandSlots = 1024;
constexpr uint32_t kOperandPageBytes = kOperandSlots * sizeof(int32_t);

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
