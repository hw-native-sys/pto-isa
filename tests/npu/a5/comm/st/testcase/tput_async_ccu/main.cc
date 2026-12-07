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

extern "C" void launch_tput_async_ccu(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t ranks);

using TPutAsyncCcu = CcuP2pTest;

TEST_F(TPutAsyncCcu, MultipleRequestsWithOffsets)
{
    constexpr uint64_t kBytes = uint64_t{kTransferWords} * sizeof(uint64_t);
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes));
    const auto local = launch.peerWindows[rank].payload.base;
    const int peer = NextRank();
    const auto remote = launch.peerWindows[peer].payload.base;
    auto payload = MakePayload(kTransferWords);
    ASSERT_EQ(Upload(local, payload.data(), kBytes), ACL_SUCCESS);
    CcuRegisterArgs reg;
    reg.queueDepth = kTransferSlices.size();
    auto registered = RegisterCcu(device, kP2pKernel, reg);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);

    CommMpiBarrier();
    launch_tput_async_ccu(stream, mission.Context().stateVA, remote, local, resultVA, peer, ranks);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();
    ExpectResult(1);
    for (const auto& slice : kTransferSlices) {
        for (uint32_t i = 0; i < slice.words; ++i) {
            payload[slice.dst + i] = PayloadWord(PreviousRank(), slice.src + i);
        }
    }
    std::vector<uint64_t> observed(kTransferWords);
    ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
}

extern "C" void launch_put_to_peers(void* stream, uint64_t state, uint64_t addresses, uint64_t result, uint32_t ranks);
extern "C" void launch_stop_tput_async_ccu(void* stream, uint64_t state);

TEST_F(TPutAsyncCcu, QueueFullAcrossPeers)
{
    constexpr uint32_t kWords = 24;
    constexpr uint64_t kBytes = uint64_t{kWords} * sizeof(uint64_t);
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes));
    const auto local = launch.peerWindows[rank].payload.base;
    auto payload = MakePayload(kWords);
    ASSERT_EQ(Upload(local, payload.data(), kBytes), ACL_SUCCESS);
    CcuRegisterArgs reg;
    reg.queueDepth = ranks - 1;
    reg.maxRequests = ranks;
    auto registered = RegisterCcu(device, kP2pKernel, reg);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto first = mission.Context();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto queued = mission.Context();

    uint64_t addressesVA = 0;
    if (rank == 0) {
        std::array<uint64_t, 4> addresses{};
        for (int peer = 0; peer < ranks; ++peer) {
            addresses[peer] = launch.peerWindows[peer].payload.base;
        }
        ASSERT_TRUE(device.Alloc(sizeof(addresses), addressesVA));
        ASSERT_EQ(Upload(addressesVA, addresses.data(), sizeof(addresses)), ACL_SUCCESS);
    }
    CommMpiBarrier();
    if (rank == 0) {
        launch_put_to_peers(stream, queued.stateVA, addressesVA, resultVA, ranks);
        ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);
        ExpectResult(1);
    }
    // Keep the first Launch active until the following queue has been filled.
    launch_stop_tput_async_ccu(stream, first.stateVA);
    launch_stop_tput_async_ccu(stream, queued.stateVA);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();

    if (rank != 0) {
        for (uint32_t i = 0; i < 8; ++i) {
            payload[8 + i] = PayloadWord(0, i);
        }
    }
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
}

extern "C" void launch_tput_async_ccu_rejections(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t rank);

TEST_F(TPutAsyncCcu, RejectedRequestsLeaveSlotAvailable)
{
    constexpr uint32_t kWords = 32;
    constexpr uint32_t kCopyWords = 8;
    constexpr uint64_t kBytes = kWords * sizeof(uint64_t);
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes));
    const auto local = launch.peerWindows[rank].payload.base;
    const auto peer = NextRank();
    const auto remote = launch.peerWindows[peer].payload.base;
    auto payload = MakePayload(kWords);
    ASSERT_EQ(Upload(local, payload.data(), kBytes), ACL_SUCCESS);

    CcuRegisterArgs reg;
    reg.maxRequests = 1;
    reg.maxPayloadBytes = kCopyWords * sizeof(uint64_t);
    auto registered = RegisterCcu(device, kP2pKernel, reg);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    CommMpiBarrier();
    launch_tput_async_ccu_rejections(stream, mission.Context().stateVA, remote + 128, local, resultVA, peer, rank);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();
    ExpectResult(1);
    for (uint32_t i = 0; i < kCopyWords; ++i) {
        payload[16 + i] = PayloadWord(PreviousRank(), i);
    }
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
}

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
