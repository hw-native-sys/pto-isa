/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A5_COMM_ST_TESTCASE_CCU_TEST_MAIN_HPP
#define PTO_TESTS_NPU_A5_COMM_ST_TESTCASE_CCU_TEST_MAIN_HPP

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <optional>
#include <sstream>
#include <utility>

#include "acl/acl.h"
#include <gtest/gtest.h>

#include "pto/comm/async/ccu/ccu_types.hpp"

#include "comm_mpi.h"

#if defined(PTO_CCU_P2P_ST) || defined(PTO_CCU_COLLECTIVE_ST) || defined(PTO_CCU_TRIGGER_ST)
#include <algorithm>
#include <array>
#include <vector>

#include "pto/comm/async/ccu/ccu_register.hpp"
#endif

#ifdef PTO_CCU_COLLECTIVE_ST
extern "C" void launch_ccu_collective_direct(
    void* stream, uint64_t argsVA, uint64_t resultVA, int words, int root, int reduceOp, pto::comm::CcuExecContext ctx);
#endif

namespace pto {
namespace comm {
namespace ccu {
namespace st {

inline constexpr int kTestTimeoutMs = 60000;

inline std::optional<int> DeviceForRank(int rank)
{
    const char* devices = std::getenv("TASK_DEVICE");
    if (devices == nullptr) {
        return rank;
    }
    std::istringstream stream(devices);
    int deviceId = 0;
    for (int i = 0; i <= rank; ++i) {
        char separator = 0;
        if ((i != 0 && (!(stream >> separator) || separator != ',')) || !(stream >> deviceId)) {
            return std::nullopt;
        }
    }
    return deviceId;
}

inline int RunCcuStMain(int argc, char** argv, void (*cleanup)())
{
    setvbuf(stderr, nullptr, _IONBF, 0);
    if (!CommMpiInit(&argc, &argv)) {
        return 2;
    }
    const char* worldSize = std::getenv("PMI_SIZE");
    if (worldSize != nullptr && std::strtol(worldSize, nullptr, 10) > 1 && CommMpiSize() == 1) {
        std::fprintf(stderr, "CCU ST: PMI_SIZE=%s but MPI reports one rank. Check MPI_LIB_PATH.\n", worldSize);
        CommMpiFinalize();
        return 2;
    }
    aclError ar = aclInit(nullptr);
    if (ar != ACL_SUCCESS && static_cast<int>(ar) != 100002) {
        CommMpiFinalize();
        return 2;
    }
    ::testing::InitGoogleTest(&argc, argv);
    int ret = RUN_ALL_TESTS();
    if (cleanup != nullptr)
        cleanup();
    aclFinalize();
    CommMpiBarrier();
    CommMpiFinalize();
    return ret;
}

#ifdef PTO_CCU_P2P_ST
inline constexpr CcuKernel<::pto::comm::ccu::detail::CcuP2pMission> kP2pKernel{};

inline aclError Upload(uint64_t dst, const void* src, size_t bytes)
{
    return aclrtMemcpy(reinterpret_cast<void*>(dst), bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
}

inline aclError Download(void* dst, uint64_t src, size_t bytes)
{
    return aclrtMemcpy(dst, bytes, reinterpret_cast<const void*>(src), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
}

inline uint64_t PayloadWord(int rank, size_t index) { return (static_cast<uint64_t>(rank) << 32) | (index + 1); }

struct TransferSlice {
    uint32_t src;
    uint32_t dst;
    uint32_t words;
};

inline constexpr uint32_t kTransferWords = 1152;
inline constexpr std::array<TransferSlice, 3> kTransferSlices{{{3, 1, 1}, {8, 24, 8}, {64, 600, 513}}};

class CcuP2pTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        rank = CommMpiRank();
        ranks = CommMpiSize();
        if (ranks < 2 || ranks > 4) {
            GTEST_SKIP() << "Two to four MPI ranks are required";
        }
        const auto deviceId = DeviceForRank(rank);
        ASSERT_TRUE(deviceId);
        ASSERT_EQ(aclrtSetDevice(*deviceId), ACL_SUCCESS);
        HcclRootInfo root{};
        if (rank == 0) {
            ASSERT_EQ(HcclGetRootInfo(&root), HCCL_SUCCESS);
        }
        CommMpiBcast(&root, sizeof(root), COMM_MPI_CHAR, 0);
        ASSERT_TRUE(device.InitComm(ranks, root, rank));
        ASSERT_TRUE(device.CreateStream(stream));
        ASSERT_TRUE(device.Alloc(128, resultVA));
    }

    void BindWindows(uint64_t payloadBytes, uint64_t signalBytes = 0)
    {
        launch.peerWindows.resize(ranks);
        auto& local = launch.peerWindows[rank];
        ASSERT_TRUE(AllocateWindow(payloadBytes, local.payload));
        ASSERT_TRUE(AllocateWindow(signalBytes, local.signal));
        for (int peer = 0; peer < ranks; ++peer) {
            auto& windows = launch.peerWindows[peer];
            CommMpiBcast(&windows, sizeof(windows), COMM_MPI_CHAR, peer);
        }
    }

    int NextRank() const { return (rank + 1) % ranks; }
    int PreviousRank() const { return (rank + ranks - 1) % ranks; }

    std::vector<uint64_t> MakePayload(size_t words) const
    {
        std::vector<uint64_t> payload(words);
        for (size_t i = 0; i < words; ++i) {
            payload[i] = PayloadWord(rank, i);
        }
        return payload;
    }

    void Synchronize(CcuRegisteredP2pProgram& mission)
    {
        ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);
        ASSERT_EQ(mission.Synchronize(kTestTimeoutMs), ACL_SUCCESS);
    }

    void ExpectResult(uint32_t expected, size_t offset = 0) const
    {
        uint32_t observed = 0;
        ASSERT_EQ(Download(&observed, resultVA + offset, sizeof(observed)), ACL_SUCCESS);
        EXPECT_EQ(observed, expected);
    }

    CcuDevice device;
    CcuP2pLaunchArgs launch;
    aclrtStream stream{nullptr};
    uint64_t resultVA{0};
    int rank{0};
    int ranks{0};

private:
    bool AllocateWindow(uint64_t bytes, CcuP2pWindow& window)
    {
        window.bytes = bytes;
        return bytes == 0 || (device.Alloc(bytes, window.base) && device.MemToken(window.base, bytes, window.token));
    }
};
#endif

#ifdef PTO_CCU_TRIGGER_ST
template <CcuFusionOpKind Kind, typename Kernel, typename Trigger>
void RunCcuTrigger(Kernel kernel, int rootRank, int expectedRanks, Trigger trigger, bool aivStored = false)
{
    const int ranks = CommMpiSize();
    if (ranks < 2 || ranks > static_cast<int>(kCcuProgramMaxRanks) || (expectedRanks != 0 && ranks != expectedRanks)) {
        GTEST_SKIP() << "This test requires the configured number of MPI ranks";
    }
    const int rank = CommMpiRank();
    const auto deviceId = DeviceForRank(rank);
    ASSERT_TRUE(deviceId);
    ASSERT_EQ(aclrtSetDevice(*deviceId), ACL_SUCCESS);
    HcclRootInfo info{};
    if (rank == 0) {
        ASSERT_EQ(HcclGetRootInfo(&info), HCCL_SUCCESS);
    }
    CommMpiBcast(&info, sizeof(info), COMM_MPI_CHAR, 0);

    constexpr size_t count = 1024;
    constexpr uint64_t bytes = count * sizeof(float);
    CcuDevice device;
    ASSERT_TRUE(device.InitComm(ranks, info, rank));
    const auto registration = CcuRegisterArgs{1, 1, bytes};
    auto registered = RegisterCcu(device, kernel, registration);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    aclrtStream stream{};
    ASSERT_TRUE(device.CreateStream(stream));

    uint64_t bases[kCcuProgramMaxRanks]{};
    uint64_t tokens[kCcuProgramMaxRanks]{};
    uint64_t input[kCcuProgramMaxRanks]{};
    uint64_t output[kCcuProgramMaxRanks]{};
    for (int peer = 0; peer < ranks; ++peer) {
        uint64_t buffer[2]{};
        if (peer == rank) {
            const uint64_t total = 2 * ranks * bytes;
            ASSERT_TRUE(device.Alloc(total, buffer[0]));
            ASSERT_TRUE(device.MemToken(buffer[0], total, buffer[1]));
        }
        CommMpiBcast(buffer, sizeof(buffer), COMM_MPI_CHAR, peer);
        bases[peer] = buffer[0];
        tokens[peer] = buffer[1];
    }
    std::vector<float> values(count);
    for (int peer = 0; peer < ranks; ++peer) {
        input[peer] = Kind == CcuFusionOpKind::Scatter ? bases[rootRank] + peer * bytes : bases[peer];
        output[peer] =
            Kind == CcuFusionOpKind::Gather ? bases[rootRank] + (ranks + peer) * bytes : bases[peer] + ranks * bytes;
        const int owner = Kind == CcuFusionOpKind::Scatter ? rootRank : peer;
        if (rank == owner) {
            for (size_t index = 0; index < count; ++index) {
                values[index] =
                    aivStored ? -1.0f : static_cast<float>(peer + 1 + (Kind == CcuFusionOpKind::Reduce ? 0 : index));
            }
            ASSERT_EQ(
                aclrtMemcpy(
                    reinterpret_cast<void*>(input[peer]), bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                ACL_SUCCESS);
        }
    }
    CommMpiBarrier();

    typename std::decay_t<decltype(mission)>::LaunchArgs launch{};
    launch.buffers = {{{input, bytes}, {output, bytes}}};
    launch.tokens = tokens;
    launch.workItemCount = 1;
    CcuGateDescriptor gate{};
    ASSERT_EQ(LaunchCcu(mission, launch, bytes, gate), CcuResult::CCU_SUCCESS);
    ASSERT_EQ(trigger(stream, input[rank], output[rank], rank, ranks, gate), 0);
    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);
    ASSERT_EQ(mission.Synchronize(kTestTimeoutMs), ACL_SUCCESS);

    for (int peer = 0; peer < ranks; ++peer) {
        bool read = false;
        float expected = 0;
        if constexpr (Kind == CcuFusionOpKind::Reduce) {
            read = rank == rootRank && peer == rootRank;
            expected = static_cast<float>(ranks * (ranks + 1) / 2);
        } else if constexpr (Kind == CcuFusionOpKind::Broadcast) {
            read = peer == rank;
            expected = static_cast<float>(rootRank + 1);
        } else if constexpr (Kind == CcuFusionOpKind::Gather) {
            read = rank == rootRank;
            expected = static_cast<float>(peer + 1);
        } else {
            read = peer == rank;
            expected = static_cast<float>(rank + 1);
        }
        if (read) {
            ASSERT_EQ(
                aclrtMemcpy(
                    values.data(), bytes, reinterpret_cast<const void*>(output[peer]), bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST),
                ACL_SUCCESS);
            for (size_t index = 0; index < count; ++index) {
                const float offset = Kind == CcuFusionOpKind::Reduce ? 0.0f : static_cast<float>(index);
                EXPECT_EQ(values[index], expected + offset) << "at index " << index;
            }
        }
    }
    CommMpiBarrier();
}
#endif

#ifdef PTO_CCU_COLLECTIVE_ST
template <CcuFusionOpKind Kind, typename Kernel>
void RunCollectiveDirect(Kernel kernel, int rootRank, int deviceReduceOp = 0, uint64_t payloadBytes = 0)
{
    constexpr int ranks = 2;
    if (CommMpiSize() != ranks) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    const int rank = CommMpiRank();
    const auto deviceId = DeviceForRank(rank);
    ASSERT_TRUE(deviceId);
    ASSERT_EQ(aclrtSetDevice(*deviceId), ACL_SUCCESS);
    HcclRootInfo root{};
    if (rank == 0) {
        ASSERT_EQ(HcclGetRootInfo(&root), HCCL_SUCCESS);
    }
    CommMpiBcast(&root, sizeof(root), COMM_MPI_CHAR, 0);

    CcuDevice device;
    ASSERT_TRUE(device.InitComm(ranks, root, rank));
    const uint64_t bytes = payloadBytes != 0 ? payloadBytes : CcuChunkPolicy::ForOperands(ranks).chunkBytes;
    constexpr uint64_t align = 64;
    const uint64_t slotBytes = (bytes + align - 1) / align * align;
    const uint64_t window = 2 * slotBytes;
    auto registered = RegisterCcu(device, kernel, {1, 1, bytes});
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    aclrtStream stream{};
    uint64_t argsVA = 0;
    uint64_t resultVA = 0;
    ASSERT_TRUE(device.CreateStream(stream));
    ASSERT_TRUE(device.Alloc(64, argsVA));
    ASSERT_TRUE(device.Alloc(64, resultVA));

    uint64_t bases[ranks]{};
    uint64_t tokens[ranks]{};
    uint64_t input[ranks]{};
    uint64_t output[ranks]{};
    for (int peer = 0; peer < ranks; ++peer) {
        uint64_t buffer[2]{};
        if (peer == rank) {
            ASSERT_TRUE(device.Alloc(4 * window, buffer[0]));
            ASSERT_TRUE(device.MemToken(buffer[0], 4 * window, buffer[1]));
        }
        CommMpiBcast(buffer, sizeof(buffer), COMM_MPI_CHAR, peer);
        bases[peer] = buffer[0];
        tokens[peer] = buffer[1];
    }
    for (int peer = 0; peer < ranks; ++peer) {
        input[peer] = Kind == CcuFusionOpKind::Scatter ? bases[rootRank] + peer * window : bases[peer];
        output[peer] =
            Kind == CcuFusionOpKind::Gather ? bases[rootRank] + (2 + peer) * window : bases[peer] + 2 * window;
    }

    typename std::decay_t<decltype(mission)>::LaunchArgs launch{};
    launch.buffers = {{{input, window}, {output, window}}};
    launch.tokens = tokens;
    launch.workItemCount = 1;

    constexpr uint8_t guard = 0xa5;
    ASSERT_EQ(
        aclrtMemset(reinterpret_cast<void*>(bases[rank] + 2 * window), 2 * window, guard, 2 * window), ACL_SUCCESS);
    constexpr uint16_t values[ranks] = {0x3c00, 0x4000};
    std::vector<uint16_t> words(bytes / sizeof(uint16_t));
    for (int index = 0; index < ranks; ++index) {
        const int owner = Kind == CcuFusionOpKind::Scatter ? rootRank : index;
        if (rank == owner) {
            for (int round = 0; round < 2; ++round) {
                std::fill(words.begin(), words.end(), values[index ^ round]);
                ASSERT_EQ(
                    aclrtMemcpy(
                        reinterpret_cast<void*>(input[index] + round * slotBytes), bytes, words.data(), bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE),
                    ACL_SUCCESS);
            }
        }
    }
    CommMpiBarrier();

    const bool producesOutput =
        rank == rootRank || (Kind != CcuFusionOpKind::Reduce && Kind != CcuFusionOpKind::Gather);
    const auto expected = [=](int index, int round) -> uint16_t {
        if constexpr (Kind == CcuFusionOpKind::Reduce) {
            return deviceReduceOp == 0 ? 0x4200 : values[deviceReduceOp == 1];
        } else if constexpr (Kind == CcuFusionOpKind::Broadcast) {
            return values[rootRank ^ round];
        } else {
            return values[index ^ round];
        }
    };
    for (int round = 0; round < 2; ++round) {
        uint64_t args[2 * ranks]{};
        for (int peer = 0; peer < ranks; ++peer) {
            args[peer] = input[peer] + round * slotBytes;
            args[ranks + peer] = output[peer] + (1 - round) * slotBytes;
        }
        ASSERT_EQ(
            aclrtMemcpy(reinterpret_cast<void*>(argsVA), sizeof(args), args, sizeof(args), ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_SUCCESS);
        ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);
        if (rank != 0) {
            CommMpiBarrier();
        }
        launch_ccu_collective_direct(
            stream, argsVA, resultVA, static_cast<int>(words.size()), rootRank, deviceReduceOp, mission.Context());
        const auto submitResult = aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs);
        CcuEvent event{};
        if (submitResult == ACL_SUCCESS) {
            EXPECT_EQ(
                aclrtMemcpy(
                    &event, sizeof(event), reinterpret_cast<const void*>(resultVA), sizeof(event),
                    ACL_MEMCPY_DEVICE_TO_HOST),
                ACL_SUCCESS);
        }

        if (rank == 0) {
            // Rank 1 has not submitted. Rank 0 must return with its event still pending.
            if (event.valid()) {
                uint64_t completed = UINT64_MAX;
                EXPECT_EQ(
                    aclrtMemcpy(
                        &completed, sizeof(completed), reinterpret_cast<const void*>(event.recordVA), sizeof(completed),
                        ACL_MEMCPY_DEVICE_TO_HOST),
                    ACL_SUCCESS);
                EXPECT_LT(completed, event.seq);
            }
            CommMpiBarrier();
        }
        ASSERT_EQ(submitResult, ACL_SUCCESS);
        ASSERT_TRUE(event.valid());
        EXPECT_EQ(event.seq, 1u);
        ASSERT_EQ(mission.Synchronize(kTestTimeoutMs), ACL_SUCCESS);
        uint64_t completed = 0;
        ASSERT_EQ(
            aclrtMemcpy(
                &completed, sizeof(completed), reinterpret_cast<const void*>(event.recordVA), sizeof(completed),
                ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        EXPECT_GE(completed, event.seq);
        if (producesOutput) {
            for (int index = 0; index < ranks; ++index) {
                if (Kind == CcuFusionOpKind::Gather || index == rank) {
                    ASSERT_EQ(
                        aclrtMemcpy(
                            words.data(), bytes, reinterpret_cast<const void*>(args[ranks + index]), bytes,
                            ACL_MEMCPY_DEVICE_TO_HOST),
                        ACL_SUCCESS);
                    EXPECT_TRUE(std::all_of(
                        words.begin(), words.end(), [=](uint16_t word) { return word == expected(index, round); }));
                    if (slotBytes != bytes) {
                        std::vector<uint8_t> tail(slotBytes - bytes);
                        ASSERT_EQ(
                            aclrtMemcpy(
                                tail.data(), tail.size(), reinterpret_cast<const void*>(args[ranks + index] + bytes),
                                tail.size(), ACL_MEMCPY_DEVICE_TO_HOST),
                            ACL_SUCCESS);
                        EXPECT_TRUE(
                            std::all_of(tail.begin(), tail.end(), [=](uint8_t value) { return value == guard; }));
                    }
                }
            }
        }
        CommMpiBarrier();
    }
}
#endif

} // namespace st
} // namespace ccu
} // namespace comm
} // namespace pto

#endif // PTO_TESTS_NPU_A5_COMM_ST_TESTCASE_CCU_TEST_MAIN_HPP
