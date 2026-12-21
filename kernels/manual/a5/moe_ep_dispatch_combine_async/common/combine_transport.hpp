/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_COMBINE_TRANSPORT_H_
#define PTO_MOE_EP_COMBINE_TRANSPORT_H_
#include "common/combine_handle.hpp"
#include "common/device_utils.hpp"
#include "common/urma_session.hpp"
#if defined(__CCE_AICORE__) && defined(__DAV_VEC__)
AICORE inline __gm__ uint8_t* RemoteFlag(__gm__ uint8_t* remote, uint32_t sourceRank, uint32_t channel)
{
    return remote + (uint64_t(sourceRank) * AUTO_CHANNELS_PER_PEER + channel) * FLAG_BYTES;
}
AICORE inline void WaitReceives(const CombineKernelArgs& a)
{
    const uint32_t core = AivIndex();
    const uint32_t source = ChannelPeer(core);
    if (source == a.config.rank)
        return;
    const uint32_t channel = ChannelIndex(core);
    auto* flag = reinterpret_cast<__gm__ uint32_t*>(RemoteFlag(gm<uint8_t>(a.symmetric), source, channel));
    const uint64_t start = systemCycles();
    uint32_t polls = 0U;
    while (true) {
        DcciBlock(reinterpret_cast<__gm__ uint8_t*>(flag), 64U);
        if (ld_dev(flag, 0) == a.config.epoch)
            break;
        if ((++polls & 255U) == 0U) {
            if (!CollectiveHealthy(a.completionAddr))
                return;
            if (systemCycles() - start >= a.config.timeoutCycles) {
                ReportError(a.completionAddr, EpError::TIMEOUT);
                return;
            }
        }
    }
    st_dev(0U, flag, 0);
    DcciBlock(reinterpret_cast<__gm__ uint8_t*>(flag), 64U);
}
#endif

#endif // PTO_MOE_EP_COMBINE_TRANSPORT_H_
