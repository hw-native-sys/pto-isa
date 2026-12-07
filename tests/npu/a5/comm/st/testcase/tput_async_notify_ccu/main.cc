/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "../ccu_test_main.hpp"

using namespace pto::comm::ccu;
using namespace pto::comm::ccu::st;

extern "C" void launch_tput_async_notify_ccu(
    void* stream, uint64_t state, uint64_t local, uint64_t remote, uint64_t signal, uint64_t result, uint32_t rank);
extern "C" void launch_p2p_rejected_put_notify(
    void* stream, uint64_t putState, uint64_t waitState, uint64_t src, uint64_t dst, uint64_t badDst,
    uint64_t remoteSignal, uint64_t localSignal, uint64_t result, uint32_t peer);
extern "C" void launch_p2p_stop(void* stream, uint64_t state);

namespace {
constexpr uint32_t kWords = 24;
constexpr uint64_t kBytes = kWords * sizeof(uint64_t);
constexpr uint64_t kSentinel = 919;
} // namespace

using TPutAsyncNotifyCcu = CcuP2pTest;

TEST_F(TPutAsyncNotifyCcu, PayloadVisibleWhenSignalArrives)
{
    if (ranks != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes, sizeof(uint64_t)));
    const auto& local = launch.peerWindows[rank];
    const auto& remote = launch.peerWindows[1 - rank];
    auto payload = MakePayload(kWords);
    ASSERT_EQ(Upload(local.payload.base, payload.data(), kBytes), ACL_SUCCESS);
    CcuRegisterArgs reg;
    reg.maxRequests = 2;
    auto registered = RegisterCcu(device, kP2pKernel, reg);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);

    CommMpiBarrier();
    launch_tput_async_notify_ccu(
        stream, mission.Context().stateVA, local.payload.base, remote.payload.base,
        rank == 0 ? remote.signal.base : local.signal.base, resultVA, rank);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();
    ExpectResult(1);
    for (uint32_t i = 0; i < 8; ++i) {
        payload[8 + i] = rank == 0 ? PayloadWord(1, 16 + i) : PayloadWord(0, i);
    }
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local.payload.base, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
    uint64_t signal = 0;
    ASSERT_EQ(Download(&signal, local.signal.base, sizeof(signal)), ACL_SUCCESS);
    EXPECT_EQ(signal, rank == 0 ? 0u : 17u);
}

TEST_F(TPutAsyncNotifyCcu, RejectedRequestsPreservePayloadAndSignal)
{
    if (ranks != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes, sizeof(uint64_t)));
    const auto& local = launch.peerWindows[rank];
    const auto expected = MakePayload(kWords);
    ASSERT_EQ(Upload(local.payload.base, expected.data(), kBytes), ACL_SUCCESS);
    ASSERT_EQ(Upload(local.signal.base, &kSentinel, sizeof(kSentinel)), ACL_SUCCESS);
    const int peer = 1 - rank;
    auto& remote = launch.peerWindows[peer];
    remote.payload.bytes -= 8 * sizeof(uint64_t);
    auto registered = RegisterCcu(device, kP2pKernel);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    CommMpiBarrier();

    if (rank == 0) {
        auto registeredWaiter = RegisterCcu(device, kP2pKernel);
        ASSERT_TRUE(registeredWaiter);
        auto& waiter = registeredWaiter->Mission();
        ASSERT_EQ(LaunchCcu(waiter, launch), CcuResult::CCU_SUCCESS);
        launch_p2p_rejected_put_notify(
            stream, mission.Context().stateVA, waiter.Context().stateVA, local.payload.base, remote.payload.base,
            remote.payload.base + remote.payload.bytes, remote.signal.base, local.signal.base, resultVA, peer);
        ASSERT_NO_FATAL_FAILURE(Synchronize(waiter));
        ExpectResult(1);
    } else {
        launch_p2p_stop(stream, mission.Context().stateVA);
    }
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();
    uint64_t signal = 0;
    ASSERT_EQ(Download(&signal, local.signal.base, sizeof(signal)), ACL_SUCCESS);
    EXPECT_EQ(signal, kSentinel);
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local.payload.base, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, expected);
}

extern "C" void launch_tput_async_notify_reuse(
    void* stream, uint64_t state, uint64_t local, uint64_t remote, uint64_t localSignal, uint64_t remoteSignal,
    uint64_t result, uint32_t rank);

TEST_F(TPutAsyncNotifyCcu, ReuseSignalAfterReceiverConsumesPayload)
{
    if (ranks != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes, sizeof(uint64_t)));
    const auto& local = launch.peerWindows[rank];
    const auto& remote = launch.peerWindows[1 - rank];
    auto payload = MakePayload(kWords);
    ASSERT_EQ(Upload(local.payload.base, payload.data(), kBytes), ACL_SUCCESS);
    CcuRegisterArgs reg;
    reg.maxRequests = 2;
    auto registered = RegisterCcu(device, kP2pKernel, reg);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);

    CommMpiBarrier();
    launch_tput_async_notify_reuse(
        stream, mission.Context().stateVA, local.payload.base, remote.payload.base, local.signal.base,
        remote.signal.base, resultVA, rank);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();
    ExpectResult(1);
    if (rank == 1) {
        for (uint32_t i = 0; i < 9; ++i) {
            payload[8 + i] = PayloadWord(0, 8 + i);
        }
    }
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local.payload.base, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
    uint64_t signal = 0;
    ASSERT_EQ(Download(&signal, local.signal.base, sizeof(signal)), ACL_SUCCESS);
    EXPECT_EQ(signal, rank == 0 ? 2u : static_cast<uint32_t>(-7));
}

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
