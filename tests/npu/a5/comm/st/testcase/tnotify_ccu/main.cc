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

extern "C" void launch_tnotify_ccu(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, uint32_t peer, int32_t value);

class TNotifyCcu : public CcuP2pTest {
protected:
    void CheckSet(int target, int source)
    {
        constexpr std::array<uint64_t, 3> initial{0x1122334455667788, 0, 0xfedcba9876543210};
        ASSERT_NO_FATAL_FAILURE(BindWindows(0, sizeof(initial)));
        const auto local = launch.peerWindows[rank].signal.base;
        ASSERT_EQ(Upload(local, initial.data(), sizeof(initial)), ACL_SUCCESS);
        auto registered = RegisterCcu(device, kP2pKernel);
        ASSERT_TRUE(registered);
        auto& mission = registered->Mission();
        ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
        CommMpiBarrier();
        launch_tnotify_ccu(
            stream, mission.Context().stateVA, launch.peerWindows[target].signal.base + sizeof(uint64_t), resultVA,
            target, -7 - rank);
        ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
        CommMpiBarrier();
        ExpectResult(1);
        auto expected = initial;
        expected[1] = static_cast<uint32_t>(-7 - source);
        std::array<uint64_t, 3> observed{};
        ASSERT_EQ(Download(observed.data(), local, sizeof(observed)), ACL_SUCCESS);
        EXPECT_EQ(observed, expected);
    }
};

TEST_F(TNotifyCcu, LocalSet) { CheckSet(rank, rank); }
TEST_F(TNotifyCcu, RemoteSet) { CheckSet(NextRank(), PreviousRank()); }

extern "C" void launch_tnotify_reuse_slot(
    void* stream, uint64_t state, uint64_t signal, uint64_t result, uint32_t rank);

TEST_F(TNotifyCcu, ReuseSlotForSignedLimitsAndZero)
{
    constexpr std::array<uint64_t, 3> initial{0x1122334455667788, 7, 0xfedcba9876543210};
    ASSERT_NO_FATAL_FAILURE(BindWindows(0, sizeof(initial)));
    const auto local = launch.peerWindows[rank].signal.base;
    ASSERT_EQ(Upload(local, initial.data(), sizeof(initial)), ACL_SUCCESS);
    CcuRegisterArgs reg;
    reg.maxRequests = 3;
    auto registered = RegisterCcu(device, kP2pKernel, reg);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
    launch_tnotify_reuse_slot(stream, mission.Context().stateVA, local + sizeof(uint64_t), resultVA, rank);
    ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
    ExpectResult(1);
    auto expected = initial;
    expected[1] = 0;
    std::array<uint64_t, 3> observed{};
    ASSERT_EQ(Download(observed.data(), local, sizeof(observed)), ACL_SUCCESS);
    EXPECT_EQ(observed, expected);
}

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
