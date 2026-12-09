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

extern "C" void launch_twait_ccu(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, int32_t target, bool equal);
extern "C" void launch_p2p_delayed_wait(
    void* stream, uint64_t waitState, uint64_t notifyState, uint64_t signal, uint64_t result, uint32_t rank);

class TWaitCcu : public CcuP2pTest {
protected:
    void CheckMatched(int32_t initial, int32_t target, bool equal)
    {
        const std::array<uint64_t, 2> values{0, static_cast<uint32_t>(initial)};
        ASSERT_NO_FATAL_FAILURE(BindWindows(0, sizeof(values)));
        const auto local = launch.peerWindows[rank].signal.base;
        ASSERT_EQ(Upload(local, values.data(), sizeof(values)), ACL_SUCCESS);
        auto registered = RegisterCcu(device, kP2pKernel);
        ASSERT_TRUE(registered);
        auto& mission = registered->Mission();
        ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
        launch_twait_ccu(stream, mission.Context().stateVA, local + sizeof(uint64_t), resultVA, target, equal);
        ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
        ExpectResult(1);
    }
};

TEST_F(TWaitCcu, AlreadyMatchesEq) { CheckMatched(INT32_MIN, INT32_MIN, true); }
TEST_F(TWaitCcu, AlreadyMatchesNe) { CheckMatched(INT32_MAX, INT32_MIN, false); }

TEST_F(TWaitCcu, DelayedWaitAcrossMissions)
{
    ASSERT_NO_FATAL_FAILURE(BindWindows(0, sizeof(uint64_t)));
    const auto local = launch.peerWindows[rank].signal.base;
    CcuRegisterArgs reg;
    reg.maxRequests = 2;
    auto registeredWaiter = RegisterCcu(device, kP2pKernel, reg);
    auto registeredNotifier = RegisterCcu(device, kP2pKernel, reg);
    ASSERT_TRUE(registeredWaiter);
    ASSERT_TRUE(registeredNotifier);
    auto& waiter = registeredWaiter->Mission();
    auto& notifier = registeredNotifier->Mission();
    ASSERT_EQ(LaunchCcu(waiter, launch), CcuResult::CCU_SUCCESS);
    launch.submitterBlockId = 1;
    ASSERT_EQ(LaunchCcu(notifier, launch), CcuResult::CCU_SUCCESS);
    launch_p2p_delayed_wait(stream, waiter.Context().stateVA, notifier.Context().stateVA, local, resultVA, rank);
    ASSERT_NO_FATAL_FAILURE(Synchronize(waiter));
    ASSERT_EQ(notifier.Synchronize(kTestTimeoutMs), ACL_SUCCESS);
    ExpectResult(2);
    ExpectResult(7, 64);
    uint64_t value = 0;
    ASSERT_EQ(Download(&value, local, sizeof(value)), ACL_SUCCESS);
    EXPECT_EQ(value, static_cast<uint32_t>(-8));
}

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
