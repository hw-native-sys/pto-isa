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

extern "C" void launch_tget_async_ccu(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t ranks);

using TGetAsyncCcu = CcuP2pTest;

TEST_F(TGetAsyncCcu, MultipleRequestsWithOffsets)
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
    launch_tget_async_ccu(stream, mission.Context().stateVA, local, remote, resultVA, peer, ranks);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();
    ExpectResult(1);
    for (const auto& slice : kTransferSlices) {
        for (uint32_t i = 0; i < slice.words; ++i) {
            payload[slice.dst + i] = PayloadWord(peer, slice.src + i);
        }
    }
    std::vector<uint64_t> observed(kTransferWords);
    ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
}

extern "C" void launch_submit_one_get(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer);
extern "C" void launch_stop_tget_async_ccu(void* stream, uint64_t state);

TEST_F(TGetAsyncCcu, RepeatedLaunchOnOneRegistration)
{
    constexpr uint32_t kWords = 32;
    constexpr uint64_t kBytes = uint64_t{kWords} * sizeof(uint64_t);
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes));
    const auto local = launch.peerWindows[rank].payload.base;
    const int peer = NextRank();
    const auto remote = launch.peerWindows[peer].payload.base;
    auto payload = MakePayload(kWords);
    ASSERT_EQ(Upload(local, payload.data(), kBytes), ACL_SUCCESS);

    auto registered = RegisterCcu(device, kP2pKernel);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto first = mission.Context();
    EXPECT_EQ(LaunchCcu(mission, CcuP2pLaunchArgs{}), CcuResult::CCU_E_PARA);
    EXPECT_EQ(mission.Context().stateVA, first.stateVA);
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto next = mission.Context();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto last = mission.Context();
    ASSERT_NE(first.stateVA, next.stateVA);
    ASSERT_NE(first.stateVA, last.stateVA);
    ASSERT_NE(next.stateVA, last.stateVA);

    CommMpiBarrier();
    launch_stop_tget_async_ccu(stream, last.stateVA);
    launch_submit_one_get(stream, next.stateVA, local + 128, remote, resultVA + sizeof(uint32_t), peer);
    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);
    CcuP2pState nextState{};
    ASSERT_EQ(Download(&nextState, next.stateVA & ~kCcuP2pContextTag, sizeof(nextState)), ACL_SUCCESS);
    uint64_t completion = 0;
    ASSERT_EQ(Download(&completion, nextState.completionVA, sizeof(completion)), ACL_SUCCESS);
    EXPECT_EQ(completion, 0u);

    launch_submit_one_get(stream, first.stateVA, local + 64, remote, resultVA, peer);
    launch_stop_tget_async_ccu(stream, first.stateVA);
    launch_stop_tget_async_ccu(stream, next.stateVA);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    ExpectResult(1);
    ExpectResult(1, sizeof(uint32_t));
    ASSERT_EQ(Download(&completion, nextState.completionVA, sizeof(completion)), ACL_SUCCESS);
    EXPECT_EQ(completion, kP2pSuccess);
    EXPECT_EQ(mission.Context().stateVA, 0u);

    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto reused = mission.Context();
    EXPECT_EQ(reused.stateVA, first.stateVA);
    CcuP2pState reusedState{};
    ASSERT_EQ(Download(&reusedState, reused.stateVA & ~kCcuP2pContextTag, sizeof(reusedState)), ACL_SUCCESS);
    ASSERT_EQ(Download(&completion, reusedState.completionVA, sizeof(completion)), ACL_SUCCESS);
    EXPECT_EQ(completion, 0u);
    launch_submit_one_get(stream, reused.stateVA, local + 192, remote, resultVA + 2 * sizeof(uint32_t), peer);
    launch_stop_tget_async_ccu(stream, reused.stateVA);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    ExpectResult(1, 2 * sizeof(uint32_t));
    ASSERT_EQ(Download(&completion, reusedState.completionVA, sizeof(completion)), ACL_SUCCESS);
    EXPECT_EQ(completion, kP2pSuccess);
    for (uint32_t i = 0; i < 24; ++i) {
        payload[8 + i] = PayloadWord(peer, i % 8);
    }
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
    CommMpiBarrier();
}

extern "C" void launch_tget_async_ccu_rejections(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer, uint32_t rank);

TEST_F(TGetAsyncCcu, RejectedRequestsLeaveSlotAvailable)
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
    launch_tget_async_ccu_rejections(stream, mission.Context().stateVA, local + 128, remote, resultVA, peer, rank);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    CommMpiBarrier();
    ExpectResult(1);
    for (uint32_t i = 0; i < kCopyWords; ++i) {
        payload[16 + i] = PayloadWord(peer, i);
    }
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
}

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
