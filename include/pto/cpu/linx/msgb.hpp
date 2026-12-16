/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_MSGB_HPP_
#define PTO_CPU_LINX_MSGB_HPP_

#include <cstdint>

#include "../target_config.hpp"
#include "../../../common/linx_msgb.h"
#include "../../../common/pto_message.hpp"

#if defined(__CPU_SIM)
#include "collective_runtime.hpp"
#endif

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN

enum LinxSsrReg : uint32_t {
    SYS_LXLCID = 0x0021u,
    SYS_THREAD_ID = 0x0026u,
    SYS_PEID = 0x0802u,
    MSGB_TXCONTROL = 0x0830u,
    MSGB_DATA1 = 0x0831u,
    MSGB_DATA2 = 0x0832u,
    MSGB_DATA3 = 0x0833u,
    MSGB_DATA4 = 0x0834u,
    MSGB_DATA5 = 0x0835u,
    MSGB_DATA6 = 0x0836u,
    MSGB_DATA7 = 0x0837u,
    MSGB_DATA8 = 0x0838u,
    MSGB_DATA9 = 0x0839u,
    MSGB_DATA10 = 0x083au,
    MSGB_RXCLAIM = 0x083bu,
    MSGB_RXSTATE = 0x083cu,
    MSGB_RXTOKEN = 0x083du,
    MSGB_RXID_HI = 0x083eu,
    MSGB_RXID_LO = 0x083fu,
    MSGB_RXCONTROL = 0x0840u,
    MSGB_RXRELEASE = 0x0841u,
    MSGB_ACK = 0x0842u,
    MSGB_ACKSTAT = 0x0843u,
    MSGB_ACKID = 0x0844u,
    MSGB_TXID_HI = 0x0845u,
    MSGB_TXID_LO = 0x0846u,
    MSGB_TXSTAT = 0x0847u,
    MSGB_ENDPOINT = 0x0848u,
    MSGB_CFGSEL = 0x0849u,
    MSGB_CFG = 0x084au,
    MSGB_DOMAIN = 0x084bu
};

#if defined(__CPU_SIM)

template <uint32_t Reg>
inline uint64_t SSRGET()
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    return fabric->ssrRead(ctx, Reg);
}

template <uint32_t Reg>
inline uint64_t SSRGET(uint32_t msgb_id)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    return fabric->ssrReadBank(ctx, msgb_id, Reg);
}

inline uint64_t SSRGET(uint32_t reg)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    return fabric->ssrRead(ctx, reg);
}

inline uint64_t SSRGET(uint32_t msgb_id, uint32_t reg)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    return fabric->ssrReadBank(ctx, msgb_id, reg);
}

template <uint32_t Reg>
inline void SSRSET(uint64_t value)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->ssrWrite(ctx, Reg, value);
}

template <uint32_t Reg>
inline void SSRSET(uint32_t msgb_id, uint64_t value)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->ssrWriteBank(ctx, msgb_id, Reg, value);
}

inline void SSRSET(uint32_t reg, uint64_t value)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->ssrWrite(ctx, reg, value);
}

inline void SSRSET(uint32_t msgb_id, uint32_t reg, uint64_t value)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->ssrWriteBank(ctx, msgb_id, reg, value);
}

inline void BSE(uint64_t control)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->bseSend(ctx, control);
}

inline void BSE(uint32_t msgb_id, uint64_t control)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->bseSendBank(ctx, msgb_id, control);
}

inline void BWE()
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->bweWait(ctx);
}

inline void BWE(uint32_t msgb_id)
{
    auto [fabric, ctx] = ::pto::linx_collective::activeWorker();
    fabric->bweWaitBank(ctx, msgb_id);
}

#else // Native LinxV5 NPU target

template <uint32_t Reg>
inline uint64_t SSRGET()
{
    uint64_t value;
    __asm__ volatile("C.BSTART.SYS FALL\n\tSSRGET %1, ->%0\n\tC.BSTART.STD FALL" : "=r"(value) : "i"(Reg) : "memory");
    return value;
}

template <uint32_t Reg>
inline uint64_t SSRGET(uint32_t msgb_id)
{
    return linx_msgb_io_read_bank(msgb_id, Reg);
}

inline uint64_t SSRGET(uint32_t reg)
{
    switch (reg) {
        case SYS_LXLCID:
            return SSRGET<SYS_LXLCID>();
        case SYS_THREAD_ID:
            return SSRGET<SYS_THREAD_ID>();
        case SYS_PEID:
            return SSRGET<SYS_PEID>();
        case MSGB_TXCONTROL:
            return SSRGET<MSGB_TXCONTROL>();
        case MSGB_CFGSEL:
            return SSRGET<MSGB_CFGSEL>();
        case MSGB_CFG:
            return SSRGET<MSGB_CFG>();
        case MSGB_DOMAIN:
            return SSRGET<MSGB_DOMAIN>();
        default:
            return linx_msgb_io_read(reg);
    }
}

inline uint64_t SSRGET(uint32_t msgb_id, uint32_t reg) { return linx_msgb_io_read_bank(msgb_id, reg); }

template <uint32_t Reg>
inline void SSRSET(uint64_t value)
{
    __asm__ volatile("C.BSTART.SYS FALL\n\tSSRSET %0, %1\n\tC.BSTART.STD FALL" : : "r"(value), "i"(Reg) : "memory");
}

template <uint32_t Reg>
inline void SSRSET(uint32_t msgb_id, uint64_t value)
{
    linx_msgb_io_write_bank(msgb_id, Reg, value);
}

inline void SSRSET(uint32_t reg, uint64_t value)
{
    switch (reg) {
        case MSGB_CFGSEL:
            SSRSET<MSGB_CFGSEL>(value);
            return;
        case MSGB_CFG:
            SSRSET<MSGB_CFG>(value);
            return;
        case MSGB_DOMAIN:
            SSRSET<MSGB_DOMAIN>(value);
            return;
        default:
            linx_msgb_io_write(reg, value);
            return;
    }
}

inline void SSRSET(uint32_t msgb_id, uint32_t reg, uint64_t value) { linx_msgb_io_write_bank(msgb_id, reg, value); }

inline void BSE(uint64_t control) { linx_msgb_io_send(control); }

inline void BSE(uint32_t msgb_id, uint64_t control) { linx_msgb_io_send_bank(msgb_id, control); }

inline void BWE() { linx_msgb_io_wait_event(); }

inline void BWE(uint32_t msgb_id) { linx_msgb_io_wait_event_bank(msgb_id); }

#endif // defined(__CPU_SIM)

PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto

#endif // PTO_CPU_LINX_MSGB_HPP_
