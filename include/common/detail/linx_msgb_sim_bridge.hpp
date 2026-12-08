/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef LINX_MSGB_SIM_BRIDGE_HPP_
#define LINX_MSGB_SIM_BRIDGE_HPP_

#include <cstdint>
#include <stdexcept>

namespace pto::linx_collective {

struct MsgbFault : std::runtime_error {
    explicit MsgbFault(const char* message) : std::runtime_error(message) {}
};

struct GqmFault : std::runtime_error {
    enum class Kind : uint8_t { Alignment = 0, Bounds = 1, Protocol = 2 };
    Kind kind;
    uintptr_t address;
    GqmFault(Kind faultKind, uintptr_t faultAddress, const char* message)
        : std::runtime_error(message), kind(faultKind), address(faultAddress)
    {}
};

inline thread_local void (*tlsCoreSyncHook)() = nullptr;

} // namespace pto::linx_collective

extern "C" {
uint64_t pto_linx_sim_msgb_io_read(unsigned reg);
void pto_linx_sim_msgb_io_write(unsigned reg, uint64_t value);
void pto_linx_sim_msgb_io_send(uint64_t control);
void pto_linx_sim_msgb_io_wait_event(void);
uint64_t pto_linx_sim_msgb_io_read_bank(uint32_t msgb_id, unsigned reg);
void pto_linx_sim_msgb_io_write_bank(uint32_t msgb_id, unsigned reg, uint64_t value);
void pto_linx_sim_msgb_io_send_bank(uint32_t msgb_id, uint64_t control);
void pto_linx_sim_msgb_io_wait_event_bank(uint32_t msgb_id);

uint64_t pto_linx_sim_gqm_io_st16b(uintptr_t queue_base, uint64_t cmd, uint64_t data);
uint64_t pto_linx_sim_gqm_io_ld16b(
    uintptr_t queue_base, uint64_t cmd, uint64_t init_cfg, uint64_t* out_low, uint64_t* out_high);
void pto_linx_sim_fence_io_d(unsigned pred, unsigned succ);
void pto_linx_sim_sync_core(void);
}

#endif // LINX_MSGB_SIM_BRIDGE_HPP_
