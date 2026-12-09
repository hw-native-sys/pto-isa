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

extern "C" void launch_tget_ccu(
    void* stream, uint64_t state, uint64_t dst, uint64_t src, uint64_t result, uint32_t words, uint32_t peer,
    uint32_t elementBytes, uint64_t first, uint64_t last);

class TGetCcu : public CcuP2pTest {
protected:
    void CheckTransfer(uint32_t srcOffset, uint32_t dstOffset, uint32_t words, uint32_t elementBytes)
    {
        constexpr uint32_t kWords = 1280;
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

        CommMpiBarrier();
        launch_tget_ccu(
            stream, mission.Context().stateVA, local + dstOffset * sizeof(uint64_t),
            remote + srcOffset * sizeof(uint64_t), resultVA, words, peer, elementBytes, PayloadWord(peer, srcOffset),
            PayloadWord(peer, srcOffset + words - 1));
        ASSERT_NO_FATAL_FAILURE(Synchronize(mission));
        CommMpiBarrier();
        ExpectResult(1);
        for (uint32_t i = 0; i < words; ++i) {
            payload[dstOffset + i] = PayloadWord(peer, srcOffset + i);
        }
        std::vector<uint64_t> observed(kWords);
        ASSERT_EQ(Download(observed.data(), local, kBytes), ACL_SUCCESS);
        EXPECT_EQ(observed, payload);
    }
};

TEST_F(TGetCcu, SingleWordUint16) { CheckTransfer(1, 9, 1, sizeof(uint16_t)); }
TEST_F(TGetCcu, AcrossCacheLinesInt32) { CheckTransfer(7, 48, 17, sizeof(int32_t)); }
TEST_F(TGetCcu, RegisteredWindowEndUint64) { CheckTransfer(767, 7, 513, sizeof(uint64_t)); }

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
