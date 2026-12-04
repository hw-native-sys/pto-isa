/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Block ISA native & CPU-SIM hardware I/O layer for GQM (GQMST16B / GQMLD16B),
// memory ordering (DSB / FENCE.D), and intra-core PE barrier (SYNC_CORE).
#ifndef LINX_GQM_SYNC_NATIVE_H_
#define LINX_GQM_SYNC_NATIVE_H_

#include <stdint.h>

#if defined(__CPU_SIM)

#ifdef __cplusplus
#include "linx_msgb_sim_bridge.hpp"
#define LINX_GQM_SIM_TRAP(addr, msg) \
    throw ::pto::linx_collective::GqmFault(::pto::linx_collective::GqmFault::Kind::Protocol, (addr), (msg))
#else
uint64_t pto_linx_sim_gqm_io_st16b(uintptr_t queue_base, uint64_t cmd, uint64_t data);
uint64_t pto_linx_sim_gqm_io_ld16b(
    uintptr_t queue_base, uint64_t cmd, uint64_t init_cfg, uint64_t* out_low, uint64_t* out_high);
void pto_linx_sim_fence_io_d(unsigned pred, unsigned succ);
void pto_linx_sim_sync_core(void);
#define LINX_GQM_SIM_TRAP(addr, msg) __builtin_trap()
#endif

static inline uint64_t linx_gqm_io_st16b(uintptr_t queue_base, uint64_t cmd, uint64_t data)
{
    return pto_linx_sim_gqm_io_st16b(queue_base, cmd, data);
}

static inline uint64_t linx_gqm_io_ld16b(
    uintptr_t queue_base, uint64_t cmd, uint64_t init_cfg, uint64_t* out_low, uint64_t* out_high)
{
    return pto_linx_sim_gqm_io_ld16b(queue_base, cmd, init_cfg, out_low, out_high);
}

static inline void linx_fence_io_d(unsigned pred, unsigned succ)
{
    if (pred == 0u || (pred & ~7u) != 0u || succ == 0u || (succ & ~7u) != 0u) {
        LINX_GQM_SIM_TRAP(0u, "FENCE.D / DSB access category mask must be in 0x1..0x7");
    }
    pto_linx_sim_fence_io_d(pred, succ);
}

static inline void linx_pe_io_sync_core(void) { pto_linx_sim_sync_core(); }

#undef LINX_GQM_SIM_TRAP

#else // !defined(__CPU_SIM)

#if !defined(__linx_v5) || __linx_xlen != 64
#error "The GQM sync native transport requires a Linx V5 64-bit target"
#endif

#define LINX_GQM_SYS(instruction) "C.BSTART.SYS FALL\n\t" instruction "\n\tC.BSTART.STD FALL"

static inline uint64_t linx_gqm_io_st16b(uintptr_t queue_base, uint64_t cmd, uint64_t data)
{
    uint64_t status = 0;
    __asm__ volatile("C.BSTART.STD FALL\n\tGQMST16B [%1], %2, %3, ->%0"
                     : "=r"(status)
                     : "r"(queue_base), "r"(cmd), "r"(data)
                     : "memory");
    return status;
}

static inline uint64_t linx_gqm_io_ld16b(
    uintptr_t queue_base, uint64_t cmd, uint64_t init_cfg, uint64_t* out_low, uint64_t* out_high)
{
    (void)init_cfg;
    uint64_t status = 0;
    uint64_t word = 0;
    __asm__ volatile("C.BSTART.STD FALL\n\tGQMLD16B [%2], %3, ->%0, %1"
                     : "=&r"(status), "=&r"(word)
                     : "r"(queue_base), "r"(cmd)
                     : "memory");
    if (out_low) {
        *out_low = word;
    }
    if (out_high) {
        *out_high = 0u;
    }
    return status;
}

#define LINX_FENCE_D_CASE(p, s)                                               \
    case (((p) << 3u) | (s)):                                                 \
        __asm__ volatile(LINX_GQM_SYS("fence.d " #p ", " #s) : : : "memory"); \
        return

#define LINX_FENCE_D_PRED_CASES(p) \
    LINX_FENCE_D_CASE(p, 1);       \
    LINX_FENCE_D_CASE(p, 2);       \
    LINX_FENCE_D_CASE(p, 3);       \
    LINX_FENCE_D_CASE(p, 4);       \
    LINX_FENCE_D_CASE(p, 5);       \
    LINX_FENCE_D_CASE(p, 6);       \
    LINX_FENCE_D_CASE(p, 7)

static inline void linx_fence_io_d(unsigned pred, unsigned succ)
{
    if (pred == 0u || (pred & ~7u) != 0u || succ == 0u || (succ & ~7u) != 0u) {
        __builtin_trap();
    }
    switch ((pred << 3u) | succ) {
        LINX_FENCE_D_PRED_CASES(1);
        LINX_FENCE_D_PRED_CASES(2);
        LINX_FENCE_D_PRED_CASES(3);
        LINX_FENCE_D_PRED_CASES(4);
        LINX_FENCE_D_PRED_CASES(5);
        LINX_FENCE_D_PRED_CASES(6);
        LINX_FENCE_D_PRED_CASES(7);
        default:
            __builtin_trap();
    }
}

static inline void linx_pe_io_sync_core(void) { __asm__ volatile(LINX_GQM_SYS("SYNC_CORE") : : : "memory"); }

#undef LINX_FENCE_D_PRED_CASES
#undef LINX_FENCE_D_CASE
#undef LINX_GQM_SYS

#endif // defined(__CPU_SIM)

#endif // LINX_GQM_SYNC_NATIVE_H_
