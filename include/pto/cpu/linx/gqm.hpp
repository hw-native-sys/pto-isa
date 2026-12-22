/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_GQM_HPP_
#define PTO_CPU_LINX_GQM_HPP_

#include <array>
#include <cstdint>

#include "../target_config.hpp"
#include "../../../common/pto_gqm.hpp"
#include "../../../common/pto_gqm_sync.hpp"
#include "msgb.hpp"

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN

enum GqmCmd : uint64_t { GQM_PUSH = 1u, GQM_POP = 2u, GQM_INIT = 4u, GQM_RMNCNT = 5u };

enum HlQmtFlags : uint8_t { HL_QMT_RESTORE = 0x1u, HL_QMT_SUSPEND = 0x2u, HL_QMT_EVENT = 0x4u, HL_QMT_INIT = 0x8u };

enum HlQpushFlags : uint8_t { HL_QPUSH_RELAXED = 0x1u, HL_QPUSH_EVENT = 0x4u, HL_QPUSH_HEAD = 0x8u };

enum HlQpopFlags : uint8_t { HL_QPOP_RELAXED = 0x1u, HL_QPOP_EVENT = 0x2u };

struct GqmLd16BResult {
    ::pto::gqm::Status status;
    uint64_t low = 0;
    uint64_t high = 0;
};

struct GqmLd64BResult {
    ::pto::gqm::Status status;
    std::array<uint64_t, 8> words{};
};

// -----------------------------------------------------------------------------
// Block ISA Memory Ordering Instructions (FENCE.D / DSB, pto-spec DSB.asl)
// -----------------------------------------------------------------------------
template <unsigned Pred = 2u, unsigned Succ = 6u>
inline void FENCE_D()
{
    static_assert(Pred >= 1u && Pred <= 7u, "FENCE.D Pred mask must be in 0x1..0x7");
    static_assert(Succ >= 1u && Succ <= 7u, "FENCE.D Succ mask must be in 0x1..0x7");
    linx_fence_io_d(Pred, Succ);
}

inline void FENCE_D(unsigned pred, unsigned succ) { linx_fence_io_d(pred, succ); }

template <unsigned Pred = 3u, unsigned Succ = 7u>
inline void DSB()
{
    FENCE_D<Pred, Succ>();
}

inline void DSB(unsigned pred, unsigned succ) { FENCE_D(pred, succ); }

#if defined(__CPU_SIM)

// -----------------------------------------------------------------------------
// Stateless QUEUE_DESC GQM Block ISA Instructions (#437, #361, #358)
// -----------------------------------------------------------------------------
inline GqmLd16BResult GQMLD16B(uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    uint64_t low = 0;
    uint64_t high = 0;
    const uint64_t status = pto_linx_sim_gqm_io_ld16b(queueBase, cmd, initConfig, &low, &high);
    return {{status}, low, high};
}

inline void GQMLD16B(uint64_t& status, uint64_t& data, uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    const auto res = GQMLD16B(queueBase, cmd, initConfig);
    status = res.status.raw;
    data = res.low;
}

inline void GQMLD16B(
    uint64_t& status, ::pto::gqm::Entry& entry, uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    const auto res = GQMLD16B(queueBase, cmd, initConfig);
    status = res.status.raw;
    entry = {res.low, res.high};
}

inline uint64_t GQMST16B(uintptr_t queueBase, uint64_t cmd, uint64_t data = 0)
{
    return pto_linx_sim_gqm_io_st16b(queueBase, cmd, data);
}

inline uint64_t GQMST16B(uintptr_t queueBase, uint64_t cmd, uint64_t low, uint64_t high)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    const unsigned qdat = (cmd == GQM_INIT) ? 3u : 0u;
    const uint64_t words[2] = {low, high};
    return fabric->executeStatelessGqm(ctx, queueBase, static_cast<uint8_t>(cmd), qdat, words).status;
}

inline uint64_t GQMST16B(uintptr_t queueBase, uint64_t cmd, const ::pto::gqm::Entry& entry)
{
    return GQMST16B(queueBase, cmd, entry.low, entry.high);
}

inline GqmLd64BResult GQMLD64B(uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    std::array<uint64_t, 8> cfg{};
    cfg[0] = initConfig;
    const auto res = fabric->executeStatelessGqm(ctx, queueBase, static_cast<uint8_t>(cmd), 2u, cfg.data());
    return {{res.status}, res.words};
}

inline void GQMLD64B(
    uint64_t& status, std::array<uint64_t, 8>& data, uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    const auto res = GQMLD64B(queueBase, cmd, initConfig);
    status = res.status.raw;
    data = res.words;
}

inline uint64_t GQMST64B(uintptr_t queueBase, uint64_t cmd, const std::array<uint64_t, 8>& data)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    return fabric->executeStatelessGqm(ctx, queueBase, static_cast<uint8_t>(cmd), 2u, data.data()).status;
}

inline uint64_t GQMST64B(uintptr_t queueBase, uint64_t cmd, const uint64_t (&data)[8])
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    return fabric->executeStatelessGqm(ctx, queueBase, static_cast<uint8_t>(cmd), 2u, data).status;
}

// -----------------------------------------------------------------------------
// Stateful 8B GQM Block ISA Instructions (HL.QMT / HL.QPUSH / HL.QPOP)
// -----------------------------------------------------------------------------
inline ::pto::gqm::Status HL_QMT(uintptr_t queueAddr, uint64_t capacitySource = 0, uint8_t flags = 0)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    (void)ctx;
    return {fabric->executeQmt(queueAddr, capacitySource, flags)};
}

inline ::pto::gqm::Status HL_QPUSH(uintptr_t queueAddr, uint64_t entry, uint8_t flags = 0)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    return {fabric->executeQpush8B(ctx, queueAddr, entry, flags)};
}

inline ::pto::gqm::Status HL_QPOP(uint64_t& value, uintptr_t queueAddr, uint8_t flags = 0)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    const auto [popped, status] = fabric->executeQpop8B(ctx, queueAddr, flags);
    value = popped;
    return {status};
}

#else // Native LinxV5 NPU target

inline void GQMLD16B(uint64_t& status, uint64_t& data, uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    uint64_t high = 0;
    status = linx_gqm_io_ld16b(queueBase, cmd, initConfig, &data, &high);
}

inline GqmLd16BResult GQMLD16B(uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    if (cmd == GQM_INIT) {
        const auto st = ::pto::gqm::initialize(queueBase, initConfig);
        return {st, st.count(), 0u};
    }
    if (cmd == GQM_RMNCNT) {
        const auto cnt = ::pto::gqm::remaining(queueBase);
        return {cnt.status, cnt.count, 0u};
    }
    if (cmd == GQM_POP) {
        const auto pop = ::pto::gqm::try_pop(queueBase);
        return {pop.status, pop.entry.low, pop.entry.high};
    }
    uint64_t st = 0;
    uint64_t word = 0;
    GQMLD16B(st, word, queueBase, cmd, initConfig);
    return {{st}, word, 0u};
}

inline void GQMLD16B(
    uint64_t& status, uint64_t& low, uint64_t& high, uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    const auto res = GQMLD16B(queueBase, cmd, initConfig);
    status = res.status.raw;
    low = res.low;
    high = res.high;
}

inline uint64_t GQMST16B(uintptr_t queueBase, uint64_t cmd, uint64_t data = 0)
{
    return linx_gqm_io_st16b(queueBase, cmd, data);
}

inline uint64_t GQMST16B(uintptr_t queueBase, uint64_t cmd, uint64_t low, uint64_t high)
{
    if (cmd == GQM_PUSH) {
        return ::pto::gqm::try_push(queueBase, low, high).raw;
    }
    return GQMST16B(queueBase, cmd, low);
}

inline void GQMST16B(uint64_t& status, uintptr_t queueBase, uint64_t cmd, uint64_t data)
{
    status = GQMST16B(queueBase, cmd, data);
}

inline void GQMST16B(uint64_t& status, uintptr_t queueBase, uint64_t cmd, uint64_t low, uint64_t high)
{
    status = GQMST16B(queueBase, cmd, low, high);
}

inline GqmLd64BResult GQMLD64B(uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    (void)initConfig;
    GqmLd64BResult out{};
    uint64_t st = 0;
    __asm__ volatile("C.BSTART.STD FALL\n\tGQMLD64B [%2], %3, ->%0, %1"
                     : "=&r"(st), "=&r"(out.words[0])
                     : "r"(queueBase), "r"(cmd)
                     : "memory");
    out.status = {st};
    return out;
}

inline void GQMLD64B(
    uint64_t& status, std::array<uint64_t, 8>& data, uintptr_t queueBase, uint64_t cmd, uint64_t initConfig = 0)
{
    const auto res = GQMLD64B(queueBase, cmd, initConfig);
    status = res.status.raw;
    data = res.words;
}

inline uint64_t GQMST64B(uintptr_t queueBase, uint64_t cmd, const std::array<uint64_t, 8>& data)
{
    uint64_t status;
    __asm__ volatile("C.BSTART.STD FALL\n\tGQMST64B [%1], %2, %3, ->%0"
                     : "=r"(status)
                     : "r"(queueBase), "r"(cmd), "r"(data[0])
                     : "memory");
    return status;
}

inline uint64_t GQMST64B(uintptr_t queueBase, uint64_t cmd, const uint64_t (&data)[8])
{
    uint64_t status;
    __asm__ volatile("C.BSTART.STD FALL\n\tGQMST64B [%1], %2, %3, ->%0"
                     : "=r"(status)
                     : "r"(queueBase), "r"(cmd), "r"(data[0])
                     : "memory");
    return status;
}

inline ::pto::gqm::Status HL_QMT(uintptr_t queueAddr, uint64_t capacitySource = 0, uint8_t flags = 0)
{
    uint64_t status = 0;
    if (flags & HL_QMT_INIT) {
        __asm__ volatile("C.BSTART.STD FALL\n\thl.qmt.i %1, %2, ->%0"
                         : "=r"(status)
                         : "r"(queueAddr), "r"(capacitySource)
                         : "memory");
    } else {
        __asm__ volatile("C.BSTART.STD FALL\n\thl.qmt %1, ->%0" : "=r"(status) : "r"(queueAddr) : "memory");
    }
    return {status};
}

inline ::pto::gqm::Status HL_QPUSH(uintptr_t queueAddr, uint64_t entry, uint8_t flags = 0)
{
    (void)flags;
    uint64_t status = 0;
    __asm__ volatile("C.BSTART.STD FALL\n\thl.qpush %1, %2, ->%0"
                     : "=r"(status)
                     : "r"(queueAddr), "r"(entry)
                     : "memory");
    return {status};
}

inline ::pto::gqm::Status HL_QPOP(uint64_t& value, uintptr_t queueAddr, uint8_t flags = 0)
{
    (void)flags;
    uint64_t status = 0;
    __asm__ volatile("C.BSTART.STD FALL\n\thl.qpop %2, ->%0, %1"
                     : "=&r"(status), "=&r"(value)
                     : "r"(queueAddr)
                     : "memory");
    return {status};
}

#endif // defined(__CPU_SIM)

PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto

#endif // PTO_CPU_LINX_GQM_HPP_
