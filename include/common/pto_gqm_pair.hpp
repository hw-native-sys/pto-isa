/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_GQM_PAIR_HPP_
#define PTO_GQM_PAIR_HPP_

#include <stdint.h>

#if defined(__CPU_SIM)
#ifndef __linx_gqm_pair
#define __linx_gqm_pair 1
#endif
#include "../pto/cpu/linx/collective_runtime.hpp"
#else
#ifndef __linx_gqm_pair
#error "This header requires the paired Linx HL.Q ABI"
#endif
#endif

namespace pto::gqm {

struct Entry {
    uint64_t low;
    uint64_t high;
};
static_assert(sizeof(Entry) == 16);

struct Status {
    uint64_t raw;
    unsigned code() const { return static_cast<unsigned>(raw >> 62); }
    unsigned count() const { return raw & 0x1fffu; }
    bool ok() const { return code() == 0; }
};

struct PopResult {
    Status status;
    Entry entry;
};

struct CountResult {
    Status status;
    uint64_t count;
};

#if defined(__CPU_SIM)

inline Status initialize(uintptr_t base, uint64_t config)
{
    auto [fabric, ctx] = ::pto::linx_collective::currentWorker();
    const auto res = fabric->executeStatelessGqm(ctx, base, ::pto::linx_collective::GQM_CMD_INIT, 3u, &config);
    return {res.status};
}

inline CountResult remaining(uintptr_t base)
{
    auto [fabric, ctx] = ::pto::linx_collective::currentWorker();
    const auto res = fabric->executeStatelessGqm(ctx, base, ::pto::linx_collective::GQM_CMD_RMNCNT, 3u, nullptr);
    return {{res.status}, res.words[0]};
}

inline Status try_push(uintptr_t base, uint64_t low, uint64_t high)
{
    auto [fabric, ctx] = ::pto::linx_collective::currentWorker();
    const uint64_t words[2] = {low, high};
    const auto res = fabric->executeStatelessGqm(ctx, base, ::pto::linx_collective::GQM_CMD_PUSH, 3u, words);
    return {res.status};
}

inline PopResult try_pop(uintptr_t base)
{
    auto [fabric, ctx] = ::pto::linx_collective::currentWorker();
    const auto res = fabric->executeStatelessGqm(ctx, base, ::pto::linx_collective::GQM_CMD_POP, 3u, nullptr);
    return {{res.status}, {res.words[0], res.words[1]}};
}

#else // !defined(__CPU_SIM)

inline Status initialize(uintptr_t base, uint64_t config)
{
    uint64_t status;
    asm volatile("C.BSTART.STD FALL\nhl.qinit.inter [%1], %2, ->%0" : "=r"(status) : "r"(base), "r"(config) : "memory");
    return {status};
}

inline CountResult remaining(uintptr_t base)
{
    uint64_t status;
    uint64_t count;
    asm volatile("C.BSTART.STD FALL\nhl.qrmncnt.inter [%2], ->%0, %1"
                 : "=&r"(status), "=&r"(count)
                 : "r"(base)
                 : "memory");
    return {{status}, count};
}

inline Status try_push(uintptr_t base, uint64_t low, uint64_t high)
{
    uint64_t status;
    asm volatile("C.BSTART.STD FALL\nhl.qpush.inter.rl [%1], %2, %3, ->%0"
                 : "=r"(status)
                 : "r"(base), "r"(low), "r"(high)
                 : "memory");
    return {status};
}

inline PopResult try_pop(uintptr_t base)
{
    uint64_t status;
    uint64_t low;
    uint64_t high;
    asm volatile("C.BSTART.STD FALL\nhl.qpop.inter.aq [%3], ->%0, %1, %2"
                 : "=&r"(status), "=&r"(low), "=&r"(high)
                 : "r"(base)
                 : "memory");
    return {{status}, {low, high}};
}

#endif // defined(__CPU_SIM)

} // namespace pto::gqm

#endif // PTO_GQM_PAIR_HPP_
