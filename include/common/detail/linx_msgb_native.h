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
uint64_t pto_linx_sim_msgb_io_read_bank(uint32_t msgb_id, unsigned reg);
void pto_linx_sim_msgb_io_write_bank(uint32_t msgb_id, unsigned reg, uint64_t value);
void pto_linx_sim_msgb_io_send_bank(uint32_t msgb_id, uint64_t control);
void pto_linx_sim_msgb_io_wait_event_bank(uint32_t msgb_id);
#define LINX_MSGB_SIM_TRAP(msg) __builtin_trap()
#endif

static inline int linx_msgb_is_valid_op_read(unsigned reg)
{
    if (reg < LINX_MSGB_DATA1 || reg > LINX_MSGB_ENDPOINT) {
        return 0;
    }
    return reg != LINX_MSGB_RXCLAIM && reg != LINX_MSGB_RXRELEASE && reg != LINX_MSGB_ACK;
}

static inline int linx_msgb_is_valid_op_write(unsigned reg)
{
    return (reg >= LINX_MSGB_DATA1 && reg <= LINX_MSGB_DATA1 + 9) || reg == LINX_MSGB_RXCLAIM ||
           reg == LINX_MSGB_RXRELEASE || reg == LINX_MSGB_ACK;
}

static inline uint64_t linx_msgb_io_read(unsigned reg)
{
    if (!linx_msgb_is_valid_op_read(reg)) {
        LINX_MSGB_SIM_TRAP("MSGB operational read register out of range");
    }
    return pto_linx_sim_msgb_io_read(reg);
}

static inline uint64_t linx_msgb_io_read_bank(uint32_t msgb_id, unsigned reg)
{
    if (msgb_id >= 2u) {
        LINX_MSGB_SIM_TRAP("MSGB bank index out of range");
    }
    if (!linx_msgb_is_valid_op_read(reg)) {
        LINX_MSGB_SIM_TRAP("MSGB operational read register out of range");
    }
    return pto_linx_sim_msgb_io_read_bank(msgb_id, reg);
}

static inline void linx_msgb_io_write(unsigned reg, uint64_t value)
{
    if (!linx_msgb_is_valid_op_write(reg)) {
        LINX_MSGB_SIM_TRAP("MSGB operational write register out of range");
    }
    pto_linx_sim_msgb_io_write(reg, value);
}

static inline void linx_msgb_io_write_bank(uint32_t msgb_id, unsigned reg, uint64_t value)
{
    if (msgb_id >= 2u) {
        LINX_MSGB_SIM_TRAP("MSGB bank index out of range");
    }
    if (!linx_msgb_is_valid_op_write(reg)) {
        LINX_MSGB_SIM_TRAP("MSGB operational write register out of range");
    }
    pto_linx_sim_msgb_io_write_bank(msgb_id, reg, value);
}

static inline void linx_msgb_io_send(uint64_t control) { pto_linx_sim_msgb_io_send(control); }

static inline void linx_msgb_io_send_bank(uint32_t msgb_id, uint64_t control)
{
    if (msgb_id >= 2u) {
        LINX_MSGB_SIM_TRAP("MSGB bank index out of range");
    }
    pto_linx_sim_msgb_io_send_bank(msgb_id, control);
}

static inline void linx_msgb_io_wait_event(void) { pto_linx_sim_msgb_io_wait_event(); }

static inline void linx_msgb_io_wait_event_bank(uint32_t msgb_id)
{
    if (msgb_id >= 2u) {
        LINX_MSGB_SIM_TRAP("MSGB bank index out of range");
    }
    pto_linx_sim_msgb_io_wait_event_bank(msgb_id);
}

static inline void linx_msgb_io_stage(unsigned index, uint64_t value)
{
    if (index >= 10) {
        LINX_MSGB_SIM_TRAP("MSGB stage word index out of range");
    }
    linx_msgb_io_write(LINX_MSGB_DATA1 + index, value);
}

static inline void linx_msgb_io_stage_bank(uint32_t msgb_id, unsigned index, uint64_t value)
{
    if (index >= 10) {
        LINX_MSGB_SIM_TRAP("MSGB stage word index out of range");
    }
    linx_msgb_io_write_bank(msgb_id, LINX_MSGB_DATA1 + index, value);
}

static inline uint64_t linx_msgb_io_load(unsigned index)
{
    if (index >= 10) {
        LINX_MSGB_SIM_TRAP("MSGB load word index out of range");
    }
    return linx_msgb_io_read(LINX_MSGB_DATA1 + index);
}

static inline uint64_t linx_msgb_io_load_bank(uint32_t msgb_id, unsigned index)
{
    if (index >= 10) {
        LINX_MSGB_SIM_TRAP("MSGB load word index out of range");
    }
    return linx_msgb_io_read_bank(msgb_id, LINX_MSGB_DATA1 + index);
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

static inline uint64_t linx_msgb_io_read_bank(uint32_t msgb_id, unsigned reg)
{
    if (msgb_id >= 2u) {
        __builtin_trap();
    }
    uint64_t value = linx_msgb_io_read(reg);
    if (reg == LINX_MSGB_ENDPOINT) {
        value = (value & ~UINT64_C(0x40)) | ((uint64_t)(msgb_id & 1u) << 6u);
    }
    return value;
}

static inline void linx_msgb_io_write_bank(uint32_t msgb_id, unsigned reg, uint64_t value)
{
    if (msgb_id >= 2u) {
        __builtin_trap();
    }
    linx_msgb_io_write(reg, value);
}

static inline void linx_msgb_io_send_bank(uint32_t msgb_id, uint64_t control)
{
    if (msgb_id >= 2u) {
        __builtin_trap();
    }
    linx_msgb_io_send(control);
}

static inline void linx_msgb_io_wait_event_bank(uint32_t msgb_id)
{
    if (msgb_id >= 2u) {
        __builtin_trap();
    }
    linx_msgb_io_wait_event();
}

static inline void linx_msgb_io_stage_bank(uint32_t msgb_id, unsigned index, uint64_t value)
{
    if (msgb_id >= 2u) {
        __builtin_trap();
    }
    linx_msgb_io_stage(index, value);
}

static inline uint64_t linx_msgb_io_load_bank(uint32_t msgb_id, unsigned index)
{
    if (msgb_id >= 2u) {
        __builtin_trap();
    }
    return linx_msgb_io_load(index);
}

#undef LINX_MSGB_DATA_CASES
#undef LINX_MSGB_READ_CASE
#undef LINX_MSGB_WRITE_CASE
#undef LINX_MSGB_SYS

#endif // defined(__CPU_SIM)

#endif // LINX_MSGB_NATIVE_H_
