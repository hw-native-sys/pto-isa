/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef LINX_GQM_PUBSUB_KERNEL_H_
#define LINX_GQM_PUBSUB_KERNEL_H_

#include <cstddef>
#include <cstdint>

enum class ExchangeSchedule : uint8_t {
    Concurrent = 0,
    Core0SubscribesEarlyCore1SubscribesLate = 1,
    DelayedStoreVisibility = 2
};

struct ExchangeTelemetry {
    uint64_t counterBeforeAnyVisibility = 99;
    uint64_t counterAfterCore0Visibility = 99;
    uint64_t notificationsAfterCore0Visibility = 99;
    uint64_t counterAfterBothVisible = 0;
    uint64_t deliveredNotifications = 0;
    std::size_t recordedSubscriptions = 0;
    bool exec1CompletedBeforeWait[2] = {false, false};
    bool counterDestroyedCleanly = false;
};

bool RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule schedule, ExchangeTelemetry* telemetry);
bool RunTwoThreadPerPeSharedMsgbPubSub();
bool RunGqmPairEightWorkerMpmcFifo();
bool RunMultiCorePubSubAllGather();
bool RunMultiCorePubSubAllReduce();
bool RunMultiCorePubSubAllToAll();

#if defined(PTO_LINX_COLLECTIVE_HAS_LINX_TARGET) || defined(LINX_GQM_BUILD_LINX_TARGET_OBJECT)
namespace linx_target {
bool RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule schedule, ExchangeTelemetry* telemetry);
bool RunTwoThreadPerPeSharedMsgbPubSub();
bool RunGqmPairEightWorkerMpmcFifo();
bool RunMultiCorePubSubAllGather();
bool RunMultiCorePubSubAllReduce();
bool RunMultiCorePubSubAllToAll();
} // namespace linx_target
#endif

#endif // LINX_GQM_PUBSUB_KERNEL_H_
