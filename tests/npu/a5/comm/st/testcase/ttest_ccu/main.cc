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

extern "C" void launch_ttest_ccu(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, int32_t value, int32_t other, bool equal);
extern "C" void launch_ttest_pending(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t peer);
extern "C" void launch_ttest_completed(void* stream, uint64_t result);
extern "C" void launch_stop_ttest_ccu(void* stream, uint64_t state);

class TTestCcu : public CcuP2pTest {
protected:
    void CheckSignal(int32_t value, int32_t other, bool equal)
    {
        const std::array<uint64_t, 2> initial{static_cast<uint32_t>(other), static_cast<uint32_t>(value)};
        ASSERT_NO_FATAL_FAILURE(BindWindows(0, sizeof(initial)));
        const auto local = launch.peerWindows[rank].signal.base;
        ASSERT_EQ(Upload(local, initial.data(), sizeof(initial)), ACL_SUCCESS);
        CcuRegisterArgs reg;
        reg.maxRequests = 2;
        auto registered = RegisterCcu(device, kP2pKernel, reg);
        ASSERT_TRUE(registered);
        auto& mission = registered->Mission();
        ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
        launch_ttest_ccu(stream, mission.Context().stateVA, local + sizeof(uint64_t), resultVA, value, other, equal);
        ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
        ExpectResult(equal ? 1 : 2);
        std::array<uint64_t, 2> observed{};
        ASSERT_EQ(Download(observed.data(), local, sizeof(observed)), ACL_SUCCESS);
        EXPECT_EQ(observed, initial);
    }
};

TEST_F(TTestCcu, SignalEqMatchAndMismatch) { CheckSignal(INT32_MIN, INT32_MAX, true); }
TEST_F(TTestCcu, SignalNeMatchAndMismatch) { CheckSignal(0, -1, false); }

TEST_F(TTestCcu, PendingAndCompleteViaSignal)
{
    constexpr uint32_t kWords = 16;
    constexpr uint64_t kBytes = kWords * sizeof(uint64_t);
    ASSERT_NO_FATAL_FAILURE(BindWindows(kBytes));
    const auto local = launch.peerWindows[rank].payload.base;
    const auto peer = NextRank();
    const auto remote = launch.peerWindows[peer].payload.base;
    auto payload = MakePayload(kWords);
    ASSERT_EQ(Upload(local, payload.data(), kBytes), ACL_SUCCESS);
    auto registered = RegisterCcu(device, kP2pKernel);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto first = mission.Context();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    const auto queued = mission.Context();

    CommMpiBarrier();
    launch_ttest_pending(stream, queued.stateVA, local + 64, remote, resultVA, peer);
    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);
    ExpectResult(1);
    launch_stop_ttest_ccu(stream, first.stateVA);
    launch_stop_ttest_ccu(stream, queued.stateVA);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    launch_ttest_completed(stream, resultVA);
    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);
    ExpectResult(1);
    for (uint32_t i = 0; i < 8; ++i) {
        payload[8 + i] = PayloadWord(peer, i);
    }
    std::vector<uint64_t> observed(kWords);
    ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
    EXPECT_EQ(observed, payload);
    CommMpiBarrier();
}

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
