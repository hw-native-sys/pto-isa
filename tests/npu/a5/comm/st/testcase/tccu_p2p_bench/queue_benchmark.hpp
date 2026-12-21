/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TEST_CCU_P2P_QUEUE_BENCHMARK_HPP
#define PTO_TEST_CCU_P2P_QUEUE_BENCHMARK_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "pto/comm/async/ccu/ccu_register.hpp"
#include "../ccu_test_main.hpp"

extern "C" void launch_p2p_queue_bench(
    void* stream, uint64_t stateVA, uint64_t dstVA, uint64_t srcVA, uint64_t resultVA, uint32_t words,
    uint32_t requests, uint32_t depth, bool put);

namespace pto::comm::ccu::st::queue_bench {

constexpr uint32_t kRequests = 96;
constexpr uint32_t kSamples = 3;
constexpr uint32_t kMaxBytes = 1024 * 1024;
constexpr uint32_t kGuardBytes = 64;
constexpr std::array<uint32_t, 6> kSizes{64, 4096, 16384, 65536, 262144, kMaxBytes};
constexpr std::array<uint8_t, 5> kDepths{1, 3, 4, 8, 16};

template <typename Func>
inline bool RunOnRank(int rank, int owner, Func run)
{
    int passed = 0;
    if (rank == owner) {
        run();
        passed = !::testing::Test::HasFatalFailure();
    }
    CommMpiBcast(&passed, sizeof(passed), COMM_MPI_CHAR, owner);
    return passed != 0;
}

inline void Run(CcuDevice& device, int rank, bool smoke)
{
    CcuP2pLaunchArgs launch;
    launch.peerWindows.resize(2);
    CcuP2pPeerWindows windows{};
    auto& local = windows.payload;
    local.bytes = uint64_t{kRequests} * kMaxBytes + kGuardBytes;
    if (!device.AcquireChannels() || !device.Alloc(local.bytes, local.base) ||
        !device.MemToken(local.base, local.bytes, local.token)) {
        local.bytes = 0;
    }
    ASSERT_EQ(CommMpiAllgather(&windows, sizeof(windows), launch.peerWindows.data(), sizeof(windows)), 0);
    for (const auto& peer : launch.peerWindows) {
        ASSERT_NE(peer.payload.bytes, 0u);
    }

    aclrtStream aiv = nullptr;
    uint64_t resultVA = 0;
    ASSERT_TRUE(RunOnRank(rank, 0, [&] {
        ASSERT_TRUE(device.CreateStream(aiv));
        ASSERT_TRUE(device.Alloc(64, resultVA));
    }));

    auto* dev = reinterpret_cast<void*>(local.base);
    std::vector<uint64_t> expected(local.bytes / sizeof(uint64_t));
    std::vector<uint64_t> observed(expected.size());
    constexpr CcuKernel<::pto::comm::ccu::detail::CcuP2pMission> kernel{};
    for (const uint8_t depth : kDepths) {
        auto registered = rank == 0 ? RegisterCcu(device, kernel, {depth, kRequests, kMaxBytes}) : std::nullopt;
        int ready = registered.has_value();
        CommMpiBcast(&ready, sizeof(ready), COMM_MPI_CHAR, 0);
        ASSERT_EQ(ready, 1) << "depth=" << static_cast<unsigned>(depth);

        for (bool put : {true, false}) {
            const int sourceRank = put ? 0 : 1;
            const uint64_t dstVA = launch.peerWindows[1 - sourceRank].payload.base;
            const uint64_t srcVA = launch.peerWindows[sourceRank].payload.base;
            for (const uint32_t bytes : kSizes) {
                if (smoke && bytes != 4096 && bytes != 65536) {
                    continue;
                }
                const uint64_t extent = uint64_t{kRequests} * bytes;
                const size_t words = extent / sizeof(uint64_t);
                for (size_t i = 0; i < words; ++i) {
                    expected[i] = (i + 1) * UINT64_C(0x9e3779b97f4a7c15) + sourceRank;
                }
                std::fill_n(expected.begin() + words, kGuardBytes / sizeof(uint64_t), 0);
                ASSERT_TRUE(RunOnRank(rank, sourceRank, [&] {
                    ASSERT_EQ(
                        aclrtMemcpy(dev, local.bytes, expected.data(), extent, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
                }));
                std::array<uint64_t, kSamples> ticks{};
                for (uint32_t trial = 0; trial <= kSamples; ++trial) {
                    ASSERT_TRUE(RunOnRank(rank, 1 - sourceRank, [&] {
                        ASSERT_EQ(aclrtMemset(dev, local.bytes, 0, extent + kGuardBytes), ACL_SUCCESS);
                    }));
                    ASSERT_TRUE(RunOnRank(rank, 0, [&] {
                        auto& mission = registered->Mission();
                        ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
                        launch_p2p_queue_bench(
                            aiv, mission.Context().stateVA, dstVA, srcVA, resultVA, bytes / sizeof(uint64_t), kRequests,
                            depth, put);
                        ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(aiv, kTestTimeoutMs), ACL_SUCCESS)
                            << "depth=" << static_cast<unsigned>(depth) << " bytes=" << bytes;
                        std::array<uint64_t, 2> result{};
                        ASSERT_EQ(
                            aclrtMemcpy(
                                result.data(), sizeof(result), reinterpret_cast<const void*>(resultVA), sizeof(result),
                                ACL_MEMCPY_DEVICE_TO_HOST),
                            ACL_SUCCESS);
                        ASSERT_EQ(mission.Synchronize(kTestTimeoutMs), ACL_SUCCESS);
                        ASSERT_GT(result[0], 0u) << "bytes=" << bytes << " stalled at request " << result[1];
                        ASSERT_EQ(result[1], kRequests);
                        if (trial > 0) {
                            ticks[trial - 1] = result[0];
                        }
                    }));
                    ASSERT_TRUE(RunOnRank(
                        rank, 1 - sourceRank,
                        [&] {
                            ASSERT_EQ(
                                aclrtMemcpy(
                                    observed.data(), local.bytes, dev, extent + kGuardBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                                ACL_SUCCESS);
                            const auto end = expected.begin() + words + kGuardBytes / sizeof(uint64_t);
                            ASSERT_TRUE(std::equal(expected.begin(), end, observed.begin()));
                        }))
                        << "depth=" << static_cast<unsigned>(depth) << " bytes=" << bytes;
                }
                if (rank == 0) {
                    std::sort(ticks.begin(), ticks.end());
                    const auto median = ticks[ticks.size() / 2];
                    std::printf(
                        "P2P_QUEUE %s,fifo,%u,%u,%u,%llu,%llu,%llu\n", put ? "put" : "get",
                        static_cast<unsigned>(depth), bytes, kRequests, static_cast<unsigned long long>(median),
                        static_cast<unsigned long long>(ticks.front()), static_cast<unsigned long long>(ticks.back()));
                    std::fflush(stdout);
                }
            }
        }
    }
}

} // namespace pto::comm::ccu::st::queue_bench
#endif
