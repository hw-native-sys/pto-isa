/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef LINX_MSGB_NATIVE_H_
#define LINX_MSGB_NATIVE_H_

#include <stdint.h>

#include "linx_msgb_registers.h"

#if defined(__CPU_SIM)

#ifdef __cplusplus
#include "linx_msgb_sim_bridge.hpp"
#define LINX_MSGB_SIM_TRAP(msg) throw ::pto::linx_collective::MsgbFault(msg)
#else
uint64_t pto_linx_sim_msgb_io_read(unsigned reg);
void pto_linx_sim_msgb_io_write(unsigned reg, uint64_t value);
void pto_linx_sim_msgb_io_send(uint64_t control);
void pto_linx_sim_msgb_io_wait_event(void);
#define LINX_MSGB_SIM_TRAP(msg) __builtin_trap()
#endif

static inline uint64_t linx_msgb_io_read(unsigned reg)
{
    switch (reg) {
        case LINX_MSGB_DATA1:
        case LINX_MSGB_DATA1 + 1:
        case LINX_MSGB_DATA1 + 2:
        case LINX_MSGB_DATA1 + 3:
        case LINX_MSGB_DATA1 + 4:
        case LINX_MSGB_DATA1 + 5:
        case LINX_MSGB_DATA1 + 6:
        case LINX_MSGB_DATA1 + 7:
        case LINX_MSGB_DATA1 + 8:
        case LINX_MSGB_DATA1 + 9:
        case LINX_MSGB_RXSTATE:
        case LINX_MSGB_RXTOKEN:
        case LINX_MSGB_RXID_HI:
        case LINX_MSGB_RXID_LO:
        case LINX_MSGB_RXCONTROL:
        case LINX_MSGB_ACKSTAT:
        case LINX_MSGB_ACKID:
        case LINX_MSGB_TXID_HI:
        case LINX_MSGB_TXID_LO:
        case LINX_MSGB_TXSTAT:
        case LINX_MSGB_ENDPOINT:
            return pto_linx_sim_msgb_io_read(reg);
        default:
            LINX_MSGB_SIM_TRAP("MSGB operational read register out of range");
    }
}

static inline void linx_msgb_io_write(unsigned reg, uint64_t value)
{
    switch (reg) {
        case LINX_MSGB_DATA1:
        case LINX_MSGB_DATA1 + 1:
        case LINX_MSGB_DATA1 + 2:
        case LINX_MSGB_DATA1 + 3:
        case LINX_MSGB_DATA1 + 4:
        case LINX_MSGB_DATA1 + 5:
        case LINX_MSGB_DATA1 + 6:
        case LINX_MSGB_DATA1 + 7:
        case LINX_MSGB_DATA1 + 8:
        case LINX_MSGB_DATA1 + 9:
        case LINX_MSGB_RXCLAIM:
        case LINX_MSGB_RXRELEASE:
        case LINX_MSGB_ACK:
            pto_linx_sim_msgb_io_write(reg, value);
            return;
        default:
            LINX_MSGB_SIM_TRAP("MSGB operational write register out of range");
    }
}

static inline void linx_msgb_io_send(uint64_t control) { pto_linx_sim_msgb_io_send(control); }

static inline void linx_msgb_io_wait_event(void) { pto_linx_sim_msgb_io_wait_event(); }

static inline void linx_msgb_io_stage(unsigned index, uint64_t value)
{
    if (index >= 10) {
        LINX_MSGB_SIM_TRAP("MSGB stage word index out of range");
    }
    linx_msgb_io_write(LINX_MSGB_DATA1 + index, value);
}

static inline uint64_t linx_msgb_io_load(unsigned index)
{
    if (index >= 10) {
        LINX_MSGB_SIM_TRAP("MSGB load word index out of range");
    }
    return linx_msgb_io_read(LINX_MSGB_DATA1 + index);
}

#undef LINX_MSGB_SIM_TRAP

#else // !defined(__CPU_SIM)

#if !defined(__linx_v5) || __linx_xlen != 64
#error "The MSGB native transport requires a Linx V5 64-bit target"
#endif

/* Each register access executes in a sequential SYS block. Restore STD for
 * the compiler's following scalar instructions. The memory clobber orders C
 * accesses around the command at compile time; it emits no GM fence. */
#define LINX_MSGB_SYS(instruction) "C.BSTART.SYS FALL\n\t" instruction "\n\tC.BSTART.STD FALL"

#define LINX_MSGB_READ_CASE(address)                                                                \
    case address:                                                                                   \
        __asm__ volatile(LINX_MSGB_SYS("SSRGET %1, ->%0") : "=r"(value) : "i"(address) : "memory"); \
        return value

#define LINX_MSGB_WRITE_CASE(address)                                                             \
    case address:                                                                                 \
        __asm__ volatile(LINX_MSGB_SYS("SSRSET %0, %1") : : "r"(value), "i"(address) : "memory"); \
        return

/* SSRGET and SSRSET take an immediate address. D1..D10 read from the
 * current RX snapshot and write to TX staging. */
#define LINX_MSGB_DATA_CASES(op) \
    op(LINX_MSGB_DATA1);         \
    op(LINX_MSGB_DATA1 + 1);     \
    op(LINX_MSGB_DATA1 + 2);     \
    op(LINX_MSGB_DATA1 + 3);     \
    op(LINX_MSGB_DATA1 + 4);     \
    op(LINX_MSGB_DATA1 + 5);     \
    op(LINX_MSGB_DATA1 + 6);     \
    op(LINX_MSGB_DATA1 + 7);     \
    op(LINX_MSGB_DATA1 + 8);     \
    op(LINX_MSGB_DATA1 + 9)

static inline uint64_t linx_msgb_io_read(unsigned reg)
{
    uint64_t value;
    switch (reg) {
        LINX_MSGB_DATA_CASES(LINX_MSGB_READ_CASE);
        LINX_MSGB_READ_CASE(LINX_MSGB_RXSTATE);
        LINX_MSGB_READ_CASE(LINX_MSGB_RXTOKEN);
        LINX_MSGB_READ_CASE(LINX_MSGB_RXID_HI);
        LINX_MSGB_READ_CASE(LINX_MSGB_RXID_LO);
        LINX_MSGB_READ_CASE(LINX_MSGB_RXCONTROL);
        LINX_MSGB_READ_CASE(LINX_MSGB_ACKSTAT);
        LINX_MSGB_READ_CASE(LINX_MSGB_ACKID);
        LINX_MSGB_READ_CASE(LINX_MSGB_TXID_HI);
        LINX_MSGB_READ_CASE(LINX_MSGB_TXID_LO);
        LINX_MSGB_READ_CASE(LINX_MSGB_TXSTAT);
        LINX_MSGB_READ_CASE(LINX_MSGB_ENDPOINT);
        default:
            __builtin_trap();
    }
}

static inline void linx_msgb_io_write(unsigned reg, uint64_t value)
{
    switch (reg) {
        LINX_MSGB_DATA_CASES(LINX_MSGB_WRITE_CASE);
        LINX_MSGB_WRITE_CASE(LINX_MSGB_RXCLAIM);
        LINX_MSGB_WRITE_CASE(LINX_MSGB_RXRELEASE);
        LINX_MSGB_WRITE_CASE(LINX_MSGB_ACK);
        default:
            __builtin_trap();
    }
}

static inline void linx_msgb_io_send(uint64_t control)
{
    __asm__ volatile(LINX_MSGB_SYS("BSE %0") : : "r"(control) : "memory");
}

static inline void linx_msgb_io_wait_event(void) { __asm__ volatile(LINX_MSGB_SYS("BWE zero") : : : "memory"); }

static inline void linx_msgb_io_stage(unsigned index, uint64_t value)
{
    if (index >= 10) {
        __builtin_trap();
    }
    linx_msgb_io_write(LINX_MSGB_DATA1 + index, value);
}

static inline uint64_t linx_msgb_io_load(unsigned index)
{
    if (index >= 10) {
        __builtin_trap();
    }
    return linx_msgb_io_read(LINX_MSGB_DATA1 + index);
}

#undef LINX_MSGB_DATA_CASES
#undef LINX_MSGB_READ_CASE
#undef LINX_MSGB_WRITE_CASE
#undef LINX_MSGB_SYS

#endif // defined(__CPU_SIM)

#endif // LINX_MSGB_NATIVE_H_
