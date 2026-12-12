/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Intrinsic-tier GQM publish-subscribe request encoding, SA counter lifecycle,
// and memory-ordering wrappers (#358, DSB.asl). Internal wire fields such as
// sa_op and notify_endpoint stay confined to this C intrinsic tier.
#ifndef LINX_GQM_SYNC_TRANSPORT_H_
#define LINX_GQM_SYNC_TRANSPORT_H_

#include <stddef.h>
#include <stdint.h>

#include "../linx_msgb.h"
#include "linx_gqm_sync_native.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum linx_gqm_cmd {
    LINX_GQM_CMD_PUSH = 1u,
    LINX_GQM_CMD_POP = 2u,
    LINX_GQM_CMD_INIT = 4u,
    LINX_GQM_CMD_RMNCNT = 5u
} linx_gqm_cmd;

typedef enum linx_sa_op {
    LINX_SA_OP_PUBLISH = 1u,
    LINX_SA_OP_SUBSCRIBE = 2u,
    LINX_SA_OP_COUNTER_INIT = 4u,
    LINX_SA_OP_COUNTER_DESTROY = 8u
} linx_sa_op;

typedef enum linx_fence_access {
    LINX_FENCE_READ = 0x1u,
    LINX_FENCE_WRITE = 0x2u,
    LINX_FENCE_DEVICE = 0x4u
} linx_fence_access;

static inline uint64_t linx_gqm_pack_publish(uint16_t sa_op) { return (uint64_t)sa_op << 48u; }

static inline uint64_t linx_gqm_pack_subscribe(uint16_t sa_op, uint16_t threshold, uint32_t notify_endpoint)
{
    return ((uint64_t)sa_op << 48u) | ((uint64_t)threshold << 32u) | (uint64_t)notify_endpoint;
}

static inline uint64_t linx_gqm_sa_publish_raw(uintptr_t counter, uint16_t sa_op)
{
    return linx_gqm_io_st16b(counter, LINX_GQM_CMD_PUSH, linx_gqm_pack_publish(sa_op));
}

static inline uint64_t linx_gqm_sa_subscribe_raw(
    uintptr_t counter, uint16_t sa_op, uint16_t threshold, uint32_t notify_endpoint)
{
    return linx_gqm_io_st16b(counter, LINX_GQM_CMD_PUSH, linx_gqm_pack_subscribe(sa_op, threshold, notify_endpoint));
}

static inline uint64_t linx_gqm_sa_publish(uintptr_t counter)
{
    return linx_gqm_sa_publish_raw(counter, LINX_SA_OP_PUBLISH);
}

static inline uint64_t linx_gqm_sa_subscribe_on(uintptr_t counter, uint16_t threshold, uint32_t msgb_id)
{
    if (msgb_id >= LINX_MSGB_PER_PE) {
        return (uint64_t)2u << 62u;
    }
    const uint32_t notify_endpoint = (uint32_t)linx_msgb_io_read_bank(msgb_id, LINX_MSGB_ENDPOINT);
    return linx_gqm_sa_subscribe_raw(counter, LINX_SA_OP_SUBSCRIBE, threshold, notify_endpoint);
}

static inline uint64_t linx_gqm_sa_subscribe(uintptr_t counter, uint16_t threshold)
{
    return linx_gqm_sa_subscribe_on(counter, threshold, 0u);
}

static inline uint64_t linx_gqm_sa_counter_init_raw(uintptr_t counter, uint16_t sa_op, uint16_t capacity)
{
    uint64_t low = 0u;
    uint64_t high = 0u;
    const uint64_t ctrl = ((uint64_t)sa_op << 48u) | ((uint64_t)capacity << 16u) | (uint64_t)LINX_GQM_CMD_INIT;
    return linx_gqm_io_ld16b(counter, ctrl, capacity, &low, &high);
}

static inline uint64_t linx_gqm_sa_counter_init(uintptr_t counter, uint16_t capacity)
{
    return linx_gqm_sa_counter_init_raw(counter, LINX_SA_OP_COUNTER_INIT, capacity);
}

static inline uint64_t linx_gqm_sa_counter_destroy(uintptr_t counter)
{
    return linx_gqm_io_st16b(counter, ((uint64_t)LINX_SA_OP_COUNTER_DESTROY << 48u), 0u);
}

static inline void linx_fence_d(unsigned pred, unsigned succ) { linx_fence_io_d(pred, succ); }

static inline void linx_dsb(void) { linx_fence_io_d(3u, 7u); }

static inline void linx_sync_core(void) { linx_pe_io_sync_core(); }

#ifdef __cplusplus
} // extern "C"
#endif

#endif // LINX_GQM_SYNC_TRANSPORT_H_
