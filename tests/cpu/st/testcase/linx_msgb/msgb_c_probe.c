/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "msgb_c_probe.h"

#include <linx_gqm_sync.h>
#include <linx_msgb.h>

uint32_t linx_msgb_c_local_endpoint(void) { return (uint32_t)linx_msgb_io_read(LINX_MSGB_ENDPOINT); }

uint32_t linx_msgb_c_local_endpoint_on(uint32_t msgb_id)
{
    return (uint32_t)linx_msgb_io_read_bank(msgb_id, LINX_MSGB_ENDPOINT);
}

int linx_msgb_c_send_probe_on(
    uint32_t msgb_id, uint32_t destination, const uint64_t* words, unsigned count, uint64_t* id_lo_out)
{
    linx_msgb_id id = {0, 0};
    linx_msgb_result res = linx_msgb_try_send_on(msgb_id, destination, words, count, &id);
    if ((res == LINX_MSGB_OK || res == LINX_MSGB_DUPLICATE) && id_lo_out != NULL) {
        *id_lo_out = id.lo;
    }
    return (int)res;
}

int linx_msgb_c_send_probe(uint32_t destination, const uint64_t* words, unsigned count, uint64_t* id_lo_out)
{
    linx_msgb_id id = {0, 0};
    linx_msgb_result res = linx_msgb_try_send(destination, words, count, &id);
    if ((res == LINX_MSGB_OK || res == LINX_MSGB_DUPLICATE) && id_lo_out != NULL) {
        *id_lo_out = id.lo;
    }
    return (int)res;
}

int linx_msgb_c_recv_probe_on(uint32_t msgb_id, uint64_t* words_out, unsigned* count_out, uint32_t* endpoint_out)
{
    linx_msgb_message msg;
    linx_msgb_result res = linx_msgb_try_claim_on(msgb_id, &msg);
    if (res != LINX_MSGB_OK) {
        return (int)res;
    }

    linx_msgb_message retained;
    res = linx_msgb_read_claim_on(msgb_id, &retained);
    if (res != LINX_MSGB_OK || retained.acked != 0u || retained.claim.token != msg.claim.token) {
        return (int)LINX_MSGB_IO_ERROR;
    }

    res = linx_msgb_ack_on(msgb_id, msg.claim);
    if (res != LINX_MSGB_OK) {
        return (int)res;
    }

    res = linx_msgb_read_claim_on(msgb_id, &retained);
    if (res != LINX_MSGB_OK || retained.acked != 1u) {
        return (int)LINX_MSGB_IO_ERROR;
    }

    res = linx_msgb_release_on(msgb_id, msg.claim);
    if (res != LINX_MSGB_OK) {
        return (int)res;
    }

    if (count_out != NULL) {
        *count_out = msg.count;
    }
    if (endpoint_out != NULL) {
        *endpoint_out = msg.claim.endpoint;
    }
    if (words_out != NULL) {
        for (unsigned i = 0; i < msg.count; ++i) {
            words_out[i] = msg.words[i];
        }
    }
    return (int)LINX_MSGB_OK;
}

int linx_msgb_c_subscribe_probe_on(uintptr_t counter, uint16_t threshold, uint32_t msgb_id)
{
    uint64_t status = linx_gqm_sa_subscribe_on(counter, threshold, msgb_id);
    return (int)(status >> 62u);
}

int linx_msgb_c_recv_probe(uint64_t* words_out, unsigned* count_out, uint32_t* endpoint_out)
{
    linx_msgb_message msg;
    linx_msgb_result res = linx_msgb_try_claim(&msg);
    if (res != LINX_MSGB_OK) {
        return (int)res;
    }

    linx_msgb_message retained;
    res = linx_msgb_read_claim(&retained);
    if (res != LINX_MSGB_OK || retained.acked != 0u || retained.claim.token != msg.claim.token) {
        return (int)LINX_MSGB_IO_ERROR;
    }

    res = linx_msgb_ack(msg.claim);
    if (res != LINX_MSGB_OK) {
        return (int)res;
    }

    res = linx_msgb_read_claim(&retained);
    if (res != LINX_MSGB_OK || retained.acked != 1u) {
        return (int)LINX_MSGB_IO_ERROR;
    }

    res = linx_msgb_release(msg.claim);
    if (res != LINX_MSGB_OK) {
        return (int)res;
    }

    if (count_out != NULL) {
        *count_out = msg.count;
    }
    if (endpoint_out != NULL) {
        *endpoint_out = msg.claim.endpoint;
    }
    if (words_out != NULL) {
        for (unsigned i = 0; i < msg.count; ++i) {
            words_out[i] = msg.words[i];
        }
    }
    return (int)LINX_MSGB_OK;
}
