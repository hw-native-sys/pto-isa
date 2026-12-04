/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_SYNC_NOTIFY_MESSAGE_HPP_
#define PTO_SYNC_NOTIFY_MESSAGE_HPP_

#include <stdint.h>

namespace pto {

inline constexpr uint64_t SYNC_NOTIFY_TAG = UINT64_C(0x47514d53594e4301);

// Unified fixed 3-word (24-byte) MSGB notification payload shared between the
// centralized Sync Agent's automatic pto::PTOSendMessage and subscribed
// workers' pto::PTORecvMessage (#358: [SYNC_NOTIFY, counter, 0]).
struct SyncNotifyMessage {
    static constexpr uint64_t kMsgTag = SYNC_NOTIFY_TAG;
    uint64_t tag = SYNC_NOTIFY_TAG;
    uint64_t counter = 0;
    uint64_t reserved = 0;

    constexpr bool matches(uintptr_t expected) const noexcept
    {
        return tag == kMsgTag && counter == static_cast<uint64_t>(expected) && reserved == 0u;
    }

    template <typename T>
    bool matches(const T* expected) const noexcept
    {
        return matches(reinterpret_cast<uintptr_t>(expected));
    }
};

} // namespace pto

#endif // PTO_SYNC_NOTIFY_MESSAGE_HPP_
