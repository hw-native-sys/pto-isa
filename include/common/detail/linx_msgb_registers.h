/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Kernel operational registers from PTO-SPEC #426, message-buffer-state.asl.
#ifndef LINX_MSGB_REGISTERS_H_
#define LINX_MSGB_REGISTERS_H_

enum {
    LINX_MSGB_DATA1 = 0x0831,
    LINX_MSGB_RXCLAIM = 0x083b,
    LINX_MSGB_RXSTATE = 0x083c,
    LINX_MSGB_RXTOKEN = 0x083d,
    LINX_MSGB_RXID_HI = 0x083e,
    LINX_MSGB_RXID_LO = 0x083f,
    LINX_MSGB_RXCONTROL = 0x0840,
    LINX_MSGB_RXRELEASE = 0x0841,
    LINX_MSGB_ACK = 0x0842,
    LINX_MSGB_ACKSTAT = 0x0843,
    LINX_MSGB_ACKID = 0x0844,
    LINX_MSGB_TXID_HI = 0x0845,
    LINX_MSGB_TXID_LO = 0x0846,
    LINX_MSGB_TXSTAT = 0x0847,
    LINX_MSGB_ENDPOINT = 0x0848
};

#endif // LINX_MSGB_REGISTERS_H_
