/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef LINX_MSGB_C_PROBE_H_
#define LINX_MSGB_C_PROBE_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int linx_msgb_c_send_probe(uint32_t destination, const uint64_t* words, unsigned count, uint64_t* id_lo_out);
int linx_msgb_c_recv_probe(uint64_t* words_out, unsigned* count_out, uint32_t* endpoint_out);
uint32_t linx_msgb_c_local_endpoint(void);

uint32_t linx_msgb_c_local_endpoint_on(uint32_t msgb_id);
int linx_msgb_c_send_probe_on(
    uint32_t msgb_id, uint32_t destination, const uint64_t* words, unsigned count, uint64_t* id_lo_out);
int linx_msgb_c_recv_probe_on(uint32_t msgb_id, uint64_t* words_out, unsigned* count_out, uint32_t* endpoint_out);
int linx_msgb_c_subscribe_probe_on(uintptr_t counter, uint16_t threshold, uint32_t msgb_id);

#ifdef __cplusplus
}
#endif

#endif // LINX_MSGB_C_PROBE_H_
