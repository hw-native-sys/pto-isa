/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>

#include "../ccu_test_main.hpp"
#include "collective_program.hpp"
#include "routed_program.hpp"
#include "long_chain.hpp"

extern "C" void launch_collective_program(
    void* stream, uint64_t addressesVA, uint64_t resultVA, int words, int rank, bool publish, uint32_t round,
    pto::comm::CcuExecContext ctx);

extern "C" void launch_routed_program(
    void* stream, uint64_t addressesVA, uint64_t resultVA, int words, uint32_t self, uint32_t mode,
    pto::comm::CcuExecContext ctx);

extern "C" void launch_long_chain(
    void* stream, uint64_t addressesVA, uint64_t resultVA, int words, uint32_t self, pto::comm::CcuExecContext ctx);

using namespace pto::comm::ccu;
using pto::comm::ccu::st::DeviceForRank;
using pto::comm::ccu::st::kTestTimeoutMs;

namespace {

template <bool Publish>
void RunCollectiveProgram()
{
    const int rank = CommMpiRank();
    if (CommMpiSize() != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    const auto deviceId = DeviceForRank(rank);
    ASSERT_TRUE(deviceId);
    ASSERT_EQ(aclrtSetDevice(*deviceId), ACL_SUCCESS);
    HcclRootInfo root{};
    if (rank == 0) {
        ASSERT_EQ(HcclGetRootInfo(&root), HCCL_SUCCESS);
    }
    CommMpiBcast(&root, sizeof(root), COMM_MPI_CHAR, 0);

    CcuDevice device;
    ASSERT_TRUE(device.InitComm(2, root, rank));
    const uint64_t bytes = CcuChunkPolicy::ForOperands(2).chunkBytes;
    const uint64_t window = 3 * bytes;
    CcuRegisterArgs registration;
    registration.maxRequests = 2;
    registration.maxPayloadBytes = bytes;
    using Program = std::conditional_t<
        Publish, pto_ccu_generated::BroadcastReduceBroadcastCcuFunction, pto_ccu_generated::BroadcastReduceCcuFunction>;
    auto registered =
        RegisterCcu(device, CcuKernel<pto::comm::ccu::detail::CcuCollectiveMission<Program>>{}, registration);
    ASSERT_TRUE(registered);
    auto& mission = registered->Mission();
    const bool forceGm = pto::comm::ccu::detail::EnvFlagEnabled("PTO_CCU_FUSION_FORCE_GM");
    ASSERT_EQ(mission.UsesMsHandoff(), Publish && !forceGm);

    std::array<uint64_t, 2> tokens{};
    std::array<std::array<uint64_t, 2>, 3> bases{};
    for (int peer = 0; peer < 2; ++peer) {
        uint64_t memory[2]{};
        if (peer == rank) {
            const uint64_t allocation = (bases.size() + (Publish ? 1 : 0)) * window;
            ASSERT_TRUE(device.Alloc(allocation, memory[0]));
            ASSERT_TRUE(device.MemToken(memory[0], allocation, memory[1]));
        }
        CommMpiBcast(memory, sizeof(memory), COMM_MPI_CHAR, peer);
        tokens[peer] = memory[1];
        for (size_t view = 0; view < bases.size(); ++view) {
            bases[view][peer] = memory[0] + view * window;
        }
    }
    uint64_t addressesVA = 0;
    uint64_t resultVA = 0;
    aclrtStream stream{};
    ASSERT_TRUE(device.Alloc(64, addressesVA));
    ASSERT_TRUE(device.Alloc(64, resultVA));
    ASSERT_TRUE(device.CreateStream(stream));

    std::vector<uint16_t> words(bytes / sizeof(uint16_t));
    constexpr uint16_t inputs[] = {0x3c00, 0x4000};
    constexpr uint16_t outputs[] = {0x4000, 0x4400};
    for (uint32_t i = 0; i < 2; ++i) {
        std::fill(words.begin(), words.end(), rank == 0 ? inputs[i] : uint16_t{0x4200});
        ASSERT_EQ(
            aclrtMemcpy(
                reinterpret_cast<void*>(bases[0][rank] + i * bytes), bytes, words.data(), bytes,
                ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_SUCCESS);
    }
    using Mission = std::decay_t<decltype(mission)>;
    typename Mission::LaunchArgs launch{};
    for (size_t view = 0; view < bases.size(); ++view) {
        launch.buffers[view] = {bases[view].data(), window};
    }
    const uint64_t scratch[] = {bases.back()[0] + window, bases.back()[1] + window};
    if constexpr (Publish) {
        launch.buffers[3] = {scratch, window};
    }
    launch.tokens = tokens.data();
    launch.workItemCount = 2;
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);

    for (uint32_t i = 0; i < 2; ++i) {
        const uint64_t offsets[] = {i * bytes, (i + 1) * bytes, (2 - i) * bytes};
        std::array<uint64_t, 6> addresses{};
        for (size_t view = 0; view < bases.size(); ++view) {
            for (size_t peer = 0; peer < tokens.size(); ++peer) {
                addresses[2 * view + peer] = bases[view][peer] + offsets[view];
            }
        }
        ASSERT_EQ(
            aclrtMemcpy(
                reinterpret_cast<void*>(addressesVA), sizeof(addresses), addresses.data(), sizeof(addresses),
                ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_SUCCESS);
        // Round 0 submits from block 0 and round 1 submits from block 1 on the same mission.
        launch_collective_program(
            stream, addressesVA, resultVA, static_cast<int>(words.size()), rank, Publish, i, mission.Context());
        ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);

        uint64_t result[2]{};
        ASSERT_EQ(
            aclrtMemcpy(
                result, sizeof(result), reinterpret_cast<const void*>(resultVA), sizeof(result),
                ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        const uint16_t expected = rank == 0 || Publish ? outputs[i] : 0;
        EXPECT_EQ(result[0], i + 1);
        EXPECT_EQ(result[1], expected);
        ASSERT_EQ(
            aclrtMemcpy(
                words.data(), bytes, reinterpret_cast<const void*>(addresses[2 + rank]), bytes,
                ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        EXPECT_TRUE(std::all_of(
            words.begin(), words.end(), [expected = inputs[i]](uint16_t word) { return word == expected; }));
        ASSERT_EQ(
            aclrtMemcpy(
                words.data(), bytes, reinterpret_cast<const void*>(addresses[4 + rank]), bytes,
                ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        EXPECT_TRUE(std::all_of(words.begin(), words.end(), [expected](uint16_t word) { return word == expected; }));
    }
    ASSERT_EQ(mission.Synchronize(kTestTimeoutMs), ACL_SUCCESS);
    CommMpiBarrier();
}

TEST(CcuCollectiveProgram, BroadcastThenReduce) { RunCollectiveProgram<false>(); }
TEST(CcuCollectiveProgram, GmThenMs) { RunCollectiveProgram<true>(); }

template <typename Program>
constexpr CcuKernel<pto::comm::ccu::detail::CcuCollectiveMission<Program>> kSingleMission{};

template <uint32_t Mode, typename Kernel>
void RunRoutedFusion(Kernel kernel)
{
    const uint32_t self = CommMpiRank();
    if (CommMpiSize() != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    const auto deviceId = DeviceForRank(self);
    ASSERT_TRUE(deviceId);
    ASSERT_EQ(aclrtSetDevice(*deviceId), ACL_SUCCESS);
    HcclRootInfo root{};
    if (self == 0) {
        ASSERT_EQ(HcclGetRootInfo(&root), HCCL_SUCCESS);
    }
    CommMpiBcast(&root, sizeof(root), COMM_MPI_CHAR, 0);

    CcuDevice device;
    ASSERT_TRUE(device.InitComm(2, root, self));
    const uint64_t bytes = CcuChunkPolicy::ForOperands(2).chunkBytes;
    std::array<CcuP2pPeerWindows, 2> windows{};
    auto& local = windows[self];
    constexpr bool longChain = Mode == 5;
    constexpr bool notifyPayload = Mode == 0 || longChain;
    local.payload.bytes = (longChain ? 5 : 4) * bytes;
    local.signal.bytes = sizeof(uint64_t);
    ASSERT_TRUE(device.Alloc(local.payload.bytes, local.payload.base));
    ASSERT_TRUE(device.Alloc(local.signal.bytes, local.signal.base));
    ASSERT_TRUE(device.MemToken(local.payload.base, local.payload.bytes, local.payload.token));
    ASSERT_TRUE(device.MemToken(local.signal.base, local.signal.bytes, local.signal.token));
    std::vector<uint16_t> data(bytes / sizeof(uint16_t), self == 0 ? 0x3c00 : 0x4000);
    ASSERT_EQ(
        aclrtMemcpy(reinterpret_cast<void*>(local.payload.base), bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
        ACL_SUCCESS);
    if constexpr (longChain) {
        ASSERT_EQ(
            aclrtMemcpy(
                reinterpret_cast<void*>(local.payload.base + bytes), bytes, data.data(), bytes,
                ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_SUCCESS);
    }
    if constexpr (Mode == 3 || Mode == 4) {
        const uint64_t sample = Mode == 3 ? (self == 0 ? static_cast<uint32_t>(-7) : 0u) : self * 2u;
        ASSERT_EQ(
            aclrtMemcpy(
                reinterpret_cast<void*>(local.signal.base), sizeof(sample), &sample, sizeof(sample),
                ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_SUCCESS);
    }
    std::array<uint64_t, 2> tokens{};
    std::array<uint64_t, 10> addresses{};
    std::array<uint64_t, 2> ingress{};
    std::array<uint64_t, 2> reduced{};
    for (uint32_t rank = 0; rank < windows.size(); ++rank) {
        CommMpiBcast(&windows[rank], sizeof(windows[rank]), COMM_MPI_CHAR, rank);
        const uint64_t base = windows[rank].payload.base;
        tokens[rank] = windows[rank].payload.token;
        for (uint32_t view = 0; view < 4; ++view) {
            addresses[view * 2 + rank] = base + view * bytes;
        }
        addresses[8 + rank] = windows[rank].signal.base;
        ingress[rank] = base + bytes;
        // Each local broadcast root writes its own slice on both ranks.
        if constexpr (longChain) {
            addresses[4 + rank] = base + (2 + self) * bytes;
            addresses[6 + rank] = base + 4 * bytes;
        }
        reduced[rank] = addresses[4 + rank];
    }

    CcuRegisterArgs registration;
    registration.maxPayloadBytes = (Mode < 2 || longChain) ? bytes : 0;
    registration.maxRequests = Mode == 4 ? 2 : 1;
    auto registered = RegisterCcu(device, kernel, registration);
    ASSERT_TRUE(registered);
    auto& mission = registered->template Mission<>();
    using Mission = std::decay_t<decltype(mission)>;
    typename Mission::LaunchArgs launch{};
    if constexpr (notifyPayload) {
        launch.buffers = {{{ingress.data(), bytes}, {reduced.data(), bytes}}};
        launch.tokens = tokens.data();
    }
    launch.peerWindows = windows.data();
    launch.workItemCount = Mode == 4 ? 2 : 1;
    uint64_t argsVA = 0;
    uint64_t resultVA = 0;
    aclrtStream stream{};
    ASSERT_TRUE(device.Alloc(128, argsVA));
    ASSERT_TRUE(device.Alloc(64, resultVA));
    ASSERT_TRUE(device.CreateStream(stream));
    ASSERT_EQ(
        aclrtMemcpy(
            reinterpret_cast<void*>(argsVA), sizeof(addresses), addresses.data(), sizeof(addresses),
            ACL_MEMCPY_HOST_TO_DEVICE),
        ACL_SUCCESS);
    ASSERT_EQ(LaunchCcu(mission, launch), CcuResult::CCU_SUCCESS);

    CommMpiBarrier();
    if constexpr (longChain) {
        launch_long_chain(stream, argsVA, resultVA, static_cast<int>(data.size()), self, mission.Context());
    } else {
        launch_routed_program(stream, argsVA, resultVA, static_cast<int>(data.size()), self, Mode, mission.Context());
    }
    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs), ACL_SUCCESS);
    ASSERT_EQ(mission.Synchronize(kTestTimeoutMs), ACL_SUCCESS);
    CommMpiBarrier();

    uint64_t result = 0;
    ASSERT_EQ(
        aclrtMemcpy(
            &result, sizeof(result), reinterpret_cast<const void*>(resultVA), sizeof(result),
            ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_SUCCESS);
    EXPECT_EQ(result, (Mode == 3 || Mode == 4) && self == 0 ? 2u : 1u);
    if constexpr (notifyPayload || Mode == 2) {
        uint64_t signal = 0;
        ASSERT_EQ(
            aclrtMemcpy(
                &signal, sizeof(signal), reinterpret_cast<const void*>(local.signal.base), sizeof(signal),
                ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        EXPECT_EQ(signal, notifyPayload ? 7u : static_cast<uint32_t>(-7));
    }
    if constexpr (Mode < 2 || longChain) {
        ASSERT_EQ(
            aclrtMemcpy(
                data.data(), bytes, reinterpret_cast<const void*>(addresses[6 + self]), bytes,
                ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        const uint16_t expected = Mode == 0 ? 0x4200 : (self == 0 ? 0x3c00 : 0x4000);
        EXPECT_TRUE(std::all_of(data.begin(), data.end(), [expected](uint16_t v) { return v == expected; }));
    }
}

TEST(CcuRoutedFusion, GetReduceNotify)
{
    RunRoutedFusion<0>(kSingleMission<pto_ccu_generated::GetReduceNotifyCcuFunction>);
}
TEST(CcuRoutedFusion, CollectivesSeparatedBySixGets)
{
    using Op = pto::comm::CcuFusionOpKind;
    constexpr auto& stages = pto_ccu_generated::ReduceGetBroadcastNotifyCcuFunction::kStages;
    static_assert(
        stages.size() == 9 && stages[0].op == Op::Reduce && stages[7].op == Op::Broadcast &&
        stages[8].op == Op::PutNotify);
    for (size_t i = 1; i <= 6; ++i) {
        ASSERT_EQ(stages[i].op, Op::Get);
        ASSERT_EQ(stages[i].eventIn, i - 1);
    }
    RunRoutedFusion<5>(pto_ccu_generated::long_chain);
}
TEST(CcuRoutedFusion, CopyRoundTrip)
{
    RunRoutedFusion<1>(kSingleMission<pto_ccu_generated::CopyRoundTripCcuFunction>);
}
TEST(CcuRoutedFusion, NotifyThenWait)
{
    RunRoutedFusion<2>(kSingleMission<pto_ccu_generated::NotifyThenWaitCcuFunction>);
}
TEST(CcuRoutedFusion, SignalTest) { RunRoutedFusion<3>(kSingleMission<pto_ccu_generated::SampleSignalCcuFunction>); }

TEST(CcuRoutedFusion, NestedSignalTest)
{
    RunRoutedFusion<4>(kSingleMission<pto_ccu_generated::SampleSignalCcuFunction>);
}

} // namespace

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
