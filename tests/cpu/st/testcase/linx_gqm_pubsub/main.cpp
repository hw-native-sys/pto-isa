/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include <pto/linx_collective.hpp>

#include "linx_gqm_pubsub_kernel.h"

namespace {

struct alignas(64) Queue64BStorage {
    uint64_t descriptor[8]{};
    uint64_t payload[4][8]{};
};

} // namespace

TEST(LinxGqmPubSubTest, StatelessQueueDesc16BAnd64BAndLegacyHlQ)
{
    pto::linx_collective::CollectiveFabric fabric;
    fabric.enableCoreEndpoint(0, 0, 0, 0, 1, 1);
    pto::linx_collective::ScopedWorkerContext bind(fabric, 0, 0, 0, 0, 0, 1, false);

    // 1. 64B stateless QUEUE_DESC (#437): GQM_INIT, GQM_RMNCNT, GQM_PUSH, GQM_POP.
    Queue64BStorage q64{};
    const uintptr_t q64Addr = reinterpret_cast<uintptr_t>(&q64);

    // Uninitialized pop/rmncnt reports code 2 (corrupt/uninitialized descriptor).
    EXPECT_EQ(pto::GQMLD64B(q64Addr, pto::GQM_RMNCNT).status.code(), 2u);

    const auto init64 = pto::GQMLD64B(q64Addr, pto::GQM_INIT, 4u);
    ASSERT_TRUE(init64.status.ok());
    EXPECT_EQ(init64.status.count(), 4u * 64u);

    std::array<uint64_t, 8> elem0 = {10u, 20u, 30u, 40u, 50u, 60u, 70u, 80u};
    std::array<uint64_t, 8> elem1 = {11u, 21u, 31u, 41u, 51u, 61u, 71u, 81u};
    EXPECT_EQ((pto::GQMST64B(q64Addr, pto::GQM_PUSH, elem0) >> 62u), 0u);
    EXPECT_EQ((pto::GQMST64B(q64Addr, pto::GQM_PUSH, elem1) >> 62u), 0u);
    EXPECT_EQ(pto::GQMLD64B(q64Addr, pto::GQM_RMNCNT).words[0], 2u);
    EXPECT_EQ(pto::GQMLD64B(q64Addr, pto::GQM_RMNCNT).status.count(), 2u);

    const auto pop64_0 = pto::GQMLD64B(q64Addr, pto::GQM_POP);
    const auto pop64_1 = pto::GQMLD64B(q64Addr, pto::GQM_POP);
    const auto pop64_empty = pto::GQMLD64B(q64Addr, pto::GQM_POP);
    ASSERT_TRUE(pop64_0.status.ok());
    ASSERT_TRUE(pop64_1.status.ok());
    EXPECT_EQ(pop64_0.words, elem0);
    EXPECT_EQ(pop64_1.words, elem1);
    EXPECT_EQ(pop64_empty.status.code(), 1u);

    // Alignment fault check on non-64B-aligned base address.
    EXPECT_THROW((void)pto::GQMLD16B(q64Addr + 8u, pto::GQM_RMNCNT), pto::linx_collective::GqmFault);

    // 2. Idle counter pool via 8B QUEUE_DESC (#358 idle pool pattern: GQM_POP returns counter Q).
    alignas(64) uint64_t idlePool[16]{};
    const uintptr_t poolAddr = reinterpret_cast<uintptr_t>(idlePool);
    ASSERT_EQ((pto::GQMST16B(poolAddr, pto::GQM_INIT, 4u) >> 62u), 0u);
    ASSERT_EQ((pto::GQMST16B(poolAddr, pto::GQM_PUSH, q64Addr) >> 62u), 0u);
    uint64_t popSt = 0;
    uint64_t poppedQ = 0;
    pto::GQMLD16B(popSt, poppedQ, poolAddr, pto::GQM_POP);
    EXPECT_EQ(popSt >> 62u, 0u);
    EXPECT_EQ(poppedQ, q64Addr);

    // 3. Stateful 8B HL_QMT / HL_QPUSH / HL_QPOP (including head push & suspend/restore).
    const uintptr_t q8Addr = 0x200000u;
    ASSERT_TRUE(pto::HL_QMT(q8Addr, 4u, pto::HL_QMT_INIT).ok());
    ASSERT_TRUE(pto::HL_QPUSH(q8Addr, 0x111u).ok());
    ASSERT_TRUE(pto::HL_QPUSH(q8Addr, 0x222u).ok());
    ASSERT_TRUE(pto::HL_QPUSH(q8Addr, 0x000u, pto::HL_QPUSH_HEAD).ok());

    ASSERT_TRUE(pto::HL_QMT(q8Addr, 0u, pto::HL_QMT_SUSPEND).ok());
    EXPECT_EQ(pto::HL_QPUSH(q8Addr, 0x333u).code(), 1u);
    ASSERT_TRUE(pto::HL_QMT(q8Addr, 0u, pto::HL_QMT_RESTORE).ok());

    uint64_t v0 = 0;
    uint64_t v1 = 0;
    uint64_t v2 = 0;
    ASSERT_TRUE(pto::HL_QPOP(v0, q8Addr).ok());
    ASSERT_TRUE(pto::HL_QPOP(v1, q8Addr).ok());
    ASSERT_TRUE(pto::HL_QPOP(v2, q8Addr).ok());
    EXPECT_EQ(v0, 0x000u);
    EXPECT_EQ(v1, 0x111u);
    EXPECT_EQ(v2, 0x222u);
}

TEST(LinxGqmPubSubTest, CentralizedSaMultiThresholdAndDualCounterNotifications)
{
    pto::linx_collective::CollectiveFabric fabric;
    for (unsigned core = 0u; core < 3u; ++core) {
        fabric.beginCoreInvocation(core, 1u, 1u);
    }

    pto::SaCounter sharedCounter{};
    const uintptr_t sharedQ = reinterpret_cast<uintptr_t>(&sharedCounter);

    // Core 0 subscribes with threshold 1 (default msgb_id = 0), Core 1 with threshold 2 (msgb_id = 1),
    // Core 2 with threshold 3 (msgb_id = 0). Out-of-range msgb_id >= 2 returns error status code 2.
    {
        pto::linx_collective::ScopedWorkerContext bindInvalid(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);
        EXPECT_EQ(pto::subscribe(&sharedCounter, 1u, 2u).code(), 2u);
        EXPECT_EQ(pto::subscribe(sharedQ, 1u, 99u).code(), 2u);
    }
    for (unsigned core = 0u; core < 3u; ++core) {
        pto::linx_collective::ScopedWorkerContext bind(fabric, core, 0u, 0u, 0u, core, 1u, true);
        const uint32_t targetMsgb = (core == 1u) ? 1u : 0u;
        ASSERT_TRUE((core == 0u ? pto::subscribe(&sharedCounter, 1u) :
                                  pto::subscribe(&sharedCounter, static_cast<uint16_t>(core + 1u), targetMsgb))
                        .ok());
    }

    const auto subs = fabric.saSubscriptions(sharedQ);
    ASSERT_EQ(subs.size(), 3u);
    for (unsigned core = 0u; core < 3u; ++core) {
        const uint32_t expectedMsgb = (core == 1u) ? 1u : 0u;
        EXPECT_EQ(subs[core].workerCore, core);
        EXPECT_EQ(subs[core].msgbId, expectedMsgb);
        EXPECT_EQ(
            subs[core].endpoint, pto::linx_collective::CollectiveFabric::peEndpointId(core, 0u, expectedMsgb, 0u));
        EXPECT_EQ(subs[core].counter, sharedQ);
        EXPECT_EQ(subs[core].threshold, static_cast<uint16_t>(core + 1u));
        EXPECT_FALSE(subs[core].notified);
    }

    // Publish #1 -> counter reaches 1; centralized SA notifies ONLY Core 0 (msgb_id = 0) via pto::PTOSendMessage.
    {
        pto::linx_collective::ScopedWorkerContext bind0(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);
        pto::fence();
        ASSERT_TRUE(pto::publish(&sharedCounter).ok());
        pto::SyncNotifyMessage msg0{};
        EXPECT_EQ(pto::PTORecvMessage(1u, msg0), LINX_MSGB_EMPTY);
        ASSERT_EQ(pto::PTORecvMessage(0u, msg0), LINX_MSGB_OK);
        EXPECT_TRUE(msg0.matches(&sharedCounter));
    }
    {
        pto::linx_collective::ScopedWorkerContext bind1(fabric, 1u, 0u, 0u, 0u, 1u, 1u, true);
        pto::SyncNotifyMessage msg1{};
        EXPECT_EQ(pto::PTORecvMessage(0u, msg1), LINX_MSGB_EMPTY);
        EXPECT_EQ(pto::PTORecvMessage(1u, msg1), LINX_MSGB_EMPTY);
    }

    // Publish #2 -> counter reaches 2; centralized SA notifies Core 1's msgb_id = 1, and Thread 1 on PE 0 receives it!
    {
        pto::linx_collective::ScopedWorkerContext bind1Thread1(fabric, 1u, 0u, 0u, 1u, 1u, 1u, true);
        pto::fence();
        ASSERT_TRUE(pto::publish(sharedQ).ok());
        pto::SyncNotifyMessage msg1{};
        EXPECT_EQ(pto::PTORecvMessage(0u, msg1), LINX_MSGB_EMPTY);
        ASSERT_EQ(pto::PTORecvMessage(1u, msg1), LINX_MSGB_OK);
        EXPECT_TRUE(msg1.matches(sharedQ));
    }
    {
        pto::linx_collective::ScopedWorkerContext bind2(fabric, 2u, 0u, 0u, 0u, 2u, 1u, true);
        pto::SyncNotifyMessage msg2{};
        EXPECT_EQ(pto::PTORecvMessage(0u, msg2), LINX_MSGB_EMPTY);
    }

    // Publish #3 -> counter reaches 3; centralized SA notifies Core 2 (msgb_id = 0).
    {
        pto::linx_collective::ScopedWorkerContext bind2(fabric, 2u, 0u, 0u, 0u, 2u, 1u, true);
        pto::fence();
        ASSERT_TRUE(pto::publish(&sharedCounter).ok());
        pto::SyncNotifyMessage msg2{};
        ASSERT_EQ(pto::PTORecvMessage(0u, msg2), LINX_MSGB_OK);
        EXPECT_TRUE(msg2.matches(&sharedCounter));
    }
    EXPECT_EQ(fabric.managedCounterValue(sharedQ), 3u);
    EXPECT_EQ(fabric.deliveredNotificationCount(), 3u);

    // Dual-counter subscription on the same MSGB bank (msgb_id = 0): second notification defers while bank slot is
    // occupied and delivers automatically once the first notification is acknowledged and released.
    pto::SaCounter counterA{};
    pto::SaCounter counterB{};
    {
        pto::linx_collective::ScopedWorkerContext bind0(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);
        ASSERT_TRUE(pto::subscribe(&counterA, 1u, 0u).ok());
        ASSERT_TRUE(pto::subscribe(&counterB, 1u, 0u).ok());
        pto::fence();
        ASSERT_TRUE(pto::publish(&counterA).ok());
        ASSERT_TRUE(pto::publish(&counterB).ok());

        pto::SyncNotifyMessage first{};
        pto::SyncNotifyMessage second{};
        ASSERT_EQ(pto::PTORecvMessage(0u, first), LINX_MSGB_OK);
        ASSERT_EQ(pto::PTORecvMessage(0u, second), LINX_MSGB_OK);
        EXPECT_TRUE(first.matches(&counterA));
        EXPECT_TRUE(second.matches(&counterB));
    }
}

TEST(LinxGqmPubSubTest, TwoThreadsOnePeSharedMsgbCrossBankPubSub) { ASSERT_TRUE(RunTwoThreadPerPeSharedMsgbPubSub()); }

TEST(LinxGqmPubSubTest, Paired16BEightWorkerMpmcFifoAndSyncCore) { ASSERT_TRUE(RunGqmPairEightWorkerMpmcFifo()); }

TEST(LinxGqmPubSubTest, Issue358TwoCoreTwoTStoreConcurrent)
{
    ExchangeTelemetry telemetry{};
    ASSERT_TRUE(RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule::Concurrent, &telemetry));
    EXPECT_EQ(telemetry.counterAfterBothVisible, 2u);
    EXPECT_EQ(telemetry.deliveredNotifications, 2u);
    EXPECT_EQ(telemetry.recordedSubscriptions, 2u);
    EXPECT_TRUE(telemetry.exec1CompletedBeforeWait[0]);
    EXPECT_TRUE(telemetry.exec1CompletedBeforeWait[1]);
    EXPECT_TRUE(telemetry.counterDestroyedCleanly);
}

TEST(LinxGqmPubSubTest, Issue358LateSubscriberSatisfiedWhileCounterActive)
{
    ExchangeTelemetry telemetry{};
    ASSERT_TRUE(
        RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule::Core0SubscribesEarlyCore1SubscribesLate, &telemetry));
    EXPECT_EQ(telemetry.counterAfterBothVisible, 2u);
    EXPECT_EQ(telemetry.deliveredNotifications, 2u);
    EXPECT_EQ(telemetry.recordedSubscriptions, 2u);
    EXPECT_TRUE(telemetry.counterDestroyedCleanly);
}

TEST(LinxGqmPubSubTest, Issue358DelayedTStoreVisibilityGating)
{
    ExchangeTelemetry telemetry{};
    ASSERT_TRUE(RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule::DelayedStoreVisibility, &telemetry));
    EXPECT_EQ(telemetry.counterBeforeAnyVisibility, 0u);
    EXPECT_EQ(telemetry.counterAfterCore0Visibility, 1u);
    EXPECT_EQ(telemetry.notificationsAfterCore0Visibility, 0u);
    EXPECT_EQ(telemetry.counterAfterBothVisible, 2u);
    EXPECT_EQ(telemetry.deliveredNotifications, 2u);
    EXPECT_EQ(telemetry.recordedSubscriptions, 2u);
    EXPECT_TRUE(telemetry.counterDestroyedCleanly);
}

TEST(LinxGqmPubSubTest, FourCoreMultiRoundPubSubAllGather) { ASSERT_TRUE(RunMultiCorePubSubAllGather()); }

TEST(LinxGqmPubSubTest, FourCorePubSubAllReduce) { ASSERT_TRUE(RunMultiCorePubSubAllReduce()); }

TEST(LinxGqmPubSubTest, FourCorePubSubAllToAll) { ASSERT_TRUE(RunMultiCorePubSubAllToAll()); }

TEST(LinxGqmPubSubTest, MissingWriteFenceRejectedAndIdleCounterPoolReuse)
{
    alignas(64) uint64_t idlePoolStorage[16]{};
    alignas(64) uint64_t counterStorageA[24]{};
    alignas(64) uint64_t counterStorageB[24]{};
    alignas(64) std::array<uint64_t, 8> sharedData{};

    const uintptr_t poolQ = reinterpret_cast<uintptr_t>(idlePoolStorage);
    const uintptr_t counterQA = reinterpret_cast<uintptr_t>(counterStorageA);
    const uintptr_t counterQB = reinterpret_cast<uintptr_t>(counterStorageB);

    std::array<pto::linx_collective::SharedRegionDesc, 4> regions = {{
        {idlePoolStorage, sizeof(idlePoolStorage)},
        {counterStorageA, sizeof(counterStorageA)},
        {counterStorageB, sizeof(counterStorageB)},
        {sharedData.data(), sizeof(sharedData)},
    }};

    pto::linx_collective::CollectiveFabric fabric;
    fabric.beginCoreInvocation(0u, 1u, 1u);
    fabric.registerSharedRegions(regions, 1u);
    pto::linx_collective::ScopedWorkerContext bind0(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);

    // Populate idle counter pool with 2 counter descriptor addresses (#358 idle pool lifecycle).
    ASSERT_EQ((pto::GQMST16B(poolQ, pto::GQM_INIT, 4u) >> 62u), 0u);
    ASSERT_EQ((pto::GQMST16B(poolQ, pto::GQM_PUSH, counterQA) >> 62u), 0u);
    ASSERT_EQ((pto::GQMST16B(poolQ, pto::GQM_PUSH, counterQB) >> 62u), 0u);

    uint64_t popStatus = 0;
    uintptr_t leasedQ = 0;
    pto::GQMLD16B(popStatus, leasedQ, poolQ, pto::GQM_POP);
    ASSERT_EQ(popStatus >> 62u, 0u);
    ASSERT_EQ(leasedQ, counterQA);
    ASSERT_TRUE(pto::sa_counter_init(leasedQ, 8u).ok());

    // 1) Publish WITHOUT prior pto::fence is rejected by the Sync Agent when dirty writes exist.
    uint64_t* shadow = pto::linx_collective::coreAddress(sharedData.data(), sharedData.size());
    shadow[0] = 0x12345678u;
    ASSERT_TRUE(pto::publish(leasedQ).ok());
    EXPECT_EQ(fabric.managedCounterValue(leasedQ), 0u);
    EXPECT_EQ(fabric.protocolRejectedCount(), 1u);

    // 2) Read-only pto::fence<1, 6>() while dirty shared writes exist does not order prior writes.
    pto::fence<1u, 6u>();
    ASSERT_TRUE(pto::publish(leasedQ).ok());
    EXPECT_EQ(fabric.managedCounterValue(leasedQ), 0u);
    EXPECT_EQ(fabric.protocolRejectedCount(), 2u);

    // 3) Full DSB-equivalent pto::fence<3, 7>() flushes dirty writes and allows publish + subscribe + notify.
    pto::fence<pto::FENCE_RW, pto::FENCE_ALL>();
    ASSERT_TRUE(pto::publish(leasedQ).ok());
    ASSERT_TRUE(pto::subscribe(leasedQ, 1u).ok());
    EXPECT_EQ(fabric.managedCounterValue(leasedQ), 1u);

    pto::SyncNotifyMessage notice{};
    ASSERT_EQ(
        pto::PTORecvMessage(
            0u, notice, [leasedQ](const pto::SyncNotifyMessage& m) { return m.matches(leasedQ); },
            pto::MsgWaitPolicy::Spin),
        LINX_MSGB_OK);
    EXPECT_EQ(sharedData[0], 0x12345678u);

    // Destroy counter, return Q to idle pool, pop again, and verify clean re-initialization.
    ASSERT_TRUE(pto::sa_counter_destroy(leasedQ).ok());
    ASSERT_EQ((pto::GQMST16B(poolQ, pto::GQM_PUSH, leasedQ) >> 62u), 0u);

    uintptr_t nextLeasedQ = 0;
    pto::GQMLD16B(popStatus, nextLeasedQ, poolQ, pto::GQM_POP);
    ASSERT_EQ(popStatus >> 62u, 0u);
    EXPECT_EQ(nextLeasedQ, counterQB);

    pto::GQMLD16B(popStatus, nextLeasedQ, poolQ, pto::GQM_POP);
    ASSERT_EQ(popStatus >> 62u, 0u);
    EXPECT_EQ(nextLeasedQ, counterQA);
    ASSERT_TRUE(pto::sa_counter_init(nextLeasedQ, 8u).ok());
    EXPECT_EQ(fabric.managedCounterValue(nextLeasedQ), 0u);
    ASSERT_TRUE(pto::sa_counter_destroy(nextLeasedQ).ok());
}

#if defined(PTO_LINX_COLLECTIVE_HAS_LINX_TARGET)
TEST(LinxGqmPubSubTest, LinxTargetPtoCTwoCoreTwoTStoreConcurrentAndDelayed)
{
    ExchangeTelemetry concurrent{};
    ASSERT_TRUE(linx_target::RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule::Concurrent, &concurrent));
    EXPECT_EQ(concurrent.counterAfterBothVisible, 2u);
    EXPECT_EQ(concurrent.deliveredNotifications, 2u);
    EXPECT_EQ(concurrent.recordedSubscriptions, 2u);
    EXPECT_TRUE(concurrent.exec1CompletedBeforeWait[0]);
    EXPECT_TRUE(concurrent.exec1CompletedBeforeWait[1]);
    EXPECT_TRUE(concurrent.counterDestroyedCleanly);

    ExchangeTelemetry delayed{};
    ASSERT_TRUE(linx_target::RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule::DelayedStoreVisibility, &delayed));
    EXPECT_EQ(delayed.counterBeforeAnyVisibility, 0u);
    EXPECT_EQ(delayed.counterAfterCore0Visibility, 1u);
    EXPECT_EQ(delayed.notificationsAfterCore0Visibility, 0u);
    EXPECT_EQ(delayed.counterAfterBothVisible, 2u);
    EXPECT_EQ(delayed.deliveredNotifications, 2u);
}

TEST(LinxGqmPubSubTest, LinxTargetPtoCPairedMpmcAndAllGatherAllReduceAllToAll)
{
    ASSERT_TRUE(linx_target::RunTwoThreadPerPeSharedMsgbPubSub());
    ASSERT_TRUE(linx_target::RunGqmPairEightWorkerMpmcFifo());
    ASSERT_TRUE(linx_target::RunMultiCorePubSubAllGather());
    ASSERT_TRUE(linx_target::RunMultiCorePubSubAllReduce());
    ASSERT_TRUE(linx_target::RunMultiCorePubSubAllToAll());
}
#endif
