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
#include <vector>

#include "../ccu_test_main.hpp"
#include "bound_later.ccu.hpp"
#include "rank_reuse.ccu.hpp"
#include "saved.ccu.hpp"
#include "dependent.ccu.hpp"
#include "independent.ccu.hpp"
#include "interleaved.ccu.hpp"
#include "materialized.ccu.hpp"
#include "partial.ccu.hpp"
#include "relay.ccu.hpp"
#include "relay_bias.ccu.hpp"

using namespace pto::comm::ccu;
using pto::comm::ccu::st::DeviceForRank;
using pto::comm::ccu::st::kTestTimeoutMs;

using Launcher = void(void*, uint64_t, int, int, pto::comm::CcuExecContext);
extern "C" Launcher launch_independent, launch_interleaved, launch_dependent, launch_partial, launch_materialized;
extern "C" Launcher launch_bound_later, launch_rank_reuse, launch_saved, launch_relay, launch_relay_bias;

enum class Fault { None, Upload, Launch, AfterEnqueue };
static thread_local Fault fault = Fault::None;
static thread_local int uploads = 0;
static thread_local int attempts = 0;

extern "C" aclError __real_aclrtMemcpy(void*, size_t, const void*, size_t, aclrtMemcpyKind);
extern "C" aclError __wrap_aclrtMemcpy(void* dst, size_t capacity, const void* src, size_t bytes, aclrtMemcpyKind kind)
{
    if (fault == Fault::Upload && kind == ACL_MEMCPY_HOST_TO_DEVICE && bytes == 2 * sizeof(CcuProgramViewState) &&
        ++uploads == 2) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return __real_aclrtMemcpy(dst, capacity, src, bytes, kind);
}

extern "C" CcuResult __real_HcommCcuKernelLaunch(ThreadHandle, CcuKernelHandle, const void*, uint32_t);
extern "C" CcuResult __wrap_HcommCcuKernelLaunch(
    ThreadHandle thread, CcuKernelHandle kernel, const void* args, uint32_t count)
{
    if (fault != Fault::None && ++attempts == 2 && fault == Fault::Launch) {
        return CcuResult::CCU_E_INTERNAL;
    }
    const auto result = __real_HcommCcuKernelLaunch(thread, kernel, args, count);
    if (fault == Fault::AfterEnqueue && attempts == 2 && result == CcuResult::CCU_SUCCESS) {
        return CcuResult::CCU_E_INTERNAL;
    }
    return result;
}

namespace {
namespace generated = pto_ccu_generated::target_tccu_partition_kernel;

enum class Scenario {
    Independent,
    Interleaved,
    Dependent,
    Partial,
    Materialized,
    RankReuse,
    Saved,
    BoundLater,
    Relay,
    RelayBias
};

// Both ranks must agree to continue before either enters the next collective.
::testing::AssertionResult AllRanks(bool ok)
{
    const int failed = !ok;
    int failures[2]{};
    if (CommMpiAllgather(&failed, sizeof(failed), failures, sizeof(failed)) != 0) {
        return ::testing::AssertionFailure() << "Partition status exchange failed";
    }
    for (int rank = 0; rank < 2; ++rank) {
        if (failures[rank]) {
            return ::testing::AssertionFailure() << "Partition step failed on rank " << rank;
        }
    }
    return ::testing::AssertionSuccess();
}

template <typename Step>
::testing::AssertionResult RunStep(Step step)
{
    step();
    return AllRanks(!::testing::Test::HasFatalFailure());
}

template <Scenario Test, typename Kernel>
void CheckPartition(Kernel kernel, Launcher* submit, Fault inject = Fault::None)
{
    const int rank = CommMpiRank();
    if (CommMpiSize() != 2) {
        GTEST_SKIP() << "Two MPI ranks are required";
    }
    const auto deviceId = DeviceForRank(rank);
    HcclRootInfo root{};
    ASSERT_TRUE(RunStep([&] {
        ASSERT_TRUE(deviceId);
        ASSERT_EQ(aclrtSetDevice(*deviceId), ACL_SUCCESS);
        if (rank == 0) {
            ASSERT_EQ(HcclGetRootInfo(&root), HCCL_SUCCESS);
        }
    }));
    CommMpiBcast(&root, sizeof(root), COMM_MPI_CHAR, 0);

    CcuDevice device;
    ASSERT_TRUE(AllRanks(device.InitComm(2, root, rank)));
    const uint64_t bytes = CcuChunkPolicy::ForOperands(2).chunkBytes;
    CcuRegisterArgs registration;
    registration.maxPayloadBytes = bytes;
    registration.maxRequests = 1;
    auto registered = RegisterCcu(device, kernel, registration);
    ASSERT_TRUE(AllRanks(registered.has_value()));
    auto& mission = registered->template Mission<0>();
    using Mission = std::decay_t<decltype(mission)>;
    constexpr bool independent = Test == Scenario::Independent;
    constexpr bool interleaved = Test == Scenario::Interleaved;
    constexpr bool partial = Test == Scenario::Partial;
    constexpr bool materialized = Test == Scenario::Materialized;
    constexpr bool relay = Test == Scenario::Relay || Test == Scenario::RelayBias;
    const bool expectMs = (independent || partial || interleaved) && !detail::EnvFlagEnabled("PTO_CCU_FUSION_FORCE_GM");
    ASSERT_TRUE(RunStep([&] {
        ASSERT_EQ(mission.UsesMsHandoff(), expectMs);
        if constexpr (!independent && Test != Scenario::Relay) {
            static_assert(Mission::kMissionCount == 2);
            ASSERT_EQ(mission.template Mission<0>().UsesMsHandoff(), expectMs);
            ASSERT_EQ(mission.template Mission<1>().UsesMsHandoff(), expectMs);
        }
    }));

    // Input, intermediate, output, bias, AIV result and two private temporaries.
    std::array<std::array<uint64_t, 2>, 7> bases{};
    std::array<uint64_t, 2> tokens{};
    const auto allocation = bases.size() * bytes;
    uint64_t memory[2]{};
    ASSERT_TRUE(AllRanks(
        device.Alloc(allocation, memory[0]) && device.MemToken(memory[0], allocation, memory[1]) &&
        aclrtMemset(reinterpret_cast<void*>(memory[0]), allocation, 0, allocation) == ACL_SUCCESS));
    uint64_t windows[2][2]{};
    ASSERT_TRUE(AllRanks(CommMpiAllgather(memory, sizeof(memory), windows, sizeof(memory)) == 0));
    for (int peer = 0; peer < 2; ++peer) {
        tokens[peer] = windows[peer][1];
        for (size_t slot = 0; slot < bases.size(); ++slot) {
            bases[slot][peer] = windows[peer][0] + slot * bytes;
        }
    }
    constexpr uint16_t one = 0x3c00, two = 0x4000, three = 0x4200, four = 0x4400, six = 0x4600, eight = 0x4800;
    std::vector<uint16_t> data(bytes / sizeof(uint16_t));
    uint64_t table = 0;
    aclrtStream stream{};
    ASSERT_TRUE(RunStep([&] {
        for (int slot : {0, 3}) {
            std::fill(data.begin(), data.end(), slot == 0 && rank == 1 ? two : one);
            ASSERT_EQ(
                aclrtMemcpy(
                    reinterpret_cast<void*>(bases[slot][rank]), bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                ACL_SUCCESS);
        }
        const uint64_t addresses[] = {
            bases[0][0],
            bases[0][1],
            bases[1][0],
            bases[1][1],
            bases[2][0],
            bases[2][1],
            interleaved ? bases[3][0] : bases[3][rank],
            interleaved ? bases[3][1] : bases[4][rank]};
        ASSERT_TRUE(device.Alloc(sizeof(addresses), table));
        ASSERT_TRUE(device.CreateStream(stream));
        ASSERT_EQ(
            aclrtMemcpy(
                reinterpret_cast<void*>(table), sizeof(addresses), addresses, sizeof(addresses),
                ACL_MEMCPY_HOST_TO_DEVICE),
            ACL_SUCCESS);
    }));
    typename Mission::LaunchArgs launch{};
    launch.tokens = tokens.data();
    launch.workItemCount = 1;
    constexpr bool privateMid = independent || materialized || Test == Scenario::BoundLater;
    constexpr bool rankReuse = Test == Scenario::RankReuse;
    std::array<int, 6> order{0, 1, 2, 5, 6};
    if (interleaved) {
        order = {0, 3, 1, 2, 5, 6};
    } else if (privateMid) {
        order = {0, 2, 5};
    } else if (rankReuse) {
        order = {0, 1, 1, 2, 5};
    }
    for (size_t i = 0; i < launch.buffers.size(); ++i) {
        const auto slot = order[i];
        // Omit private addresses to prove there is no GM transfer on an MS edge.
        if (slot < 5 || !expectMs) {
            launch.buffers[i] = {bases[slot].data(), bytes};
        }
    }
    std::array<CcuP2pPeerWindows, 2> peers{};
    if constexpr (relay) {
        static_assert(launch.buffers.size() == 0);
        ASSERT_TRUE(AllRanks(LaunchCcu(mission, launch) == CcuResult::CCU_E_PARA));
        for (size_t i = 0; i < peers.size(); ++i) {
            peers[i].payload = {windows[i][0], allocation, windows[i][1]};
        }
        launch.peerWindows = peers.data();
    } else if constexpr (!independent) {
        auto invalid = launch;
        invalid.buffers[privateMid ? 1 : rankReuse ? 3 : 2] = {};
        ASSERT_TRUE(AllRanks(LaunchCcu(mission, invalid) == CcuResult::CCU_E_PARA));
        ASSERT_TRUE(AllRanks(mission.Context().stateVA == 0));
    }
    if constexpr (interleaved) {
        // Broadcast 1 moved before Reduce 2. Reject even partial aliasing
        // of its destination with the second input before enqueueing.
        auto invalid = launch;
        auto overlap = bases[3];
        overlap[1] += bytes / 2;
        invalid.buffers[2] = {overlap.data(), bytes};
        ASSERT_TRUE(AllRanks(LaunchCcu(mission, invalid) == CcuResult::CCU_E_PARA));
        ASSERT_TRUE(AllRanks(mission.Context().stateVA == 0));
    }
    uploads = attempts = 0;
    fault = inject;
    const auto status = LaunchCcu(mission, launch);
    fault = Fault::None;
    if (inject != Fault::None) {
        ASSERT_TRUE(AllRanks(status == CcuResult::CCU_E_INTERNAL && mission.Context().stateVA == 0));
        EXPECT_EQ(attempts, inject == Fault::Upload ? 0 : 2);
        if (inject == Fault::Upload) {
            EXPECT_EQ(uploads, 2);
        }
        ASSERT_TRUE(AllRanks(mission.Synchronize(5000) == ACL_SUCCESS));
        for (int slot : {1, 2}) {
            ASSERT_EQ(
                aclrtMemcpy(
                    data.data(), bytes, reinterpret_cast<void*>(bases[slot][rank]), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
                ACL_SUCCESS);
            EXPECT_TRUE(std::all_of(data.begin(), data.end(), [](uint16_t x) { return x == 0; }));
        }
        return;
    }
    ASSERT_TRUE(AllRanks(status == CcuResult::CCU_SUCCESS));
    submit(stream, table, static_cast<int>(data.size()), rank, mission.Context());
    ASSERT_TRUE(AllRanks(aclrtSynchronizeStreamWithTimeout(stream, kTestTimeoutMs) == ACL_SUCCESS));
    ASSERT_TRUE(AllRanks(mission.Synchronize(kTestTimeoutMs) == ACL_SUCCESS));
    // Only the first tile receives the AIV bias. Verify the untouched tail too.
    auto check = [&](int slot, uint16_t first, uint16_t rest) {
        ASSERT_EQ(
            aclrtMemcpy(
                data.data(), bytes, reinterpret_cast<void*>(bases[slot][rank]), bytes, ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        for (size_t i = 0; i < data.size(); ++i) {
            ASSERT_EQ(data[i], i < 128 ? first : rest) << "slot " << slot << ", element " << i << ", rank " << rank;
        }
    };
    if constexpr (relay) {
        const uint16_t remote = rank == 0 ? two : one;
        const uint16_t local = rank == 0 ? one : two;
        check(1, Test == Scenario::Relay ? remote : (rank == 0 ? three : two), remote);
        check(2, Test == Scenario::Relay ? local : (rank == 0 ? two : three), local);
        return;
    }
    if (interleaved) {
        check(1, three, three);
        check(2, two, two);
        if (!expectMs && rank == 0) {
            check(5, three, three);
            check(6, two, two);
        }
        return;
    }
    if (rankReuse || Test == Scenario::Saved) {
        check(2, six, six);
        if (rank == 0) {
            check(5, rankReuse ? three : six, rankReuse ? three : six);
            constexpr uint16_t seven = 0x4700;
            check(4, rankReuse ? four : seven, 0);
        }
        return;
    }
    if (Test == Scenario::BoundLater) {
        if (rank == 1) {
            check(2, four, four);
        } else {
            check(4, four, 0);
        }
        return;
    }
    if (independent) {
        check(2, three, three);
        check(4, rank == 0 ? two : three, 0);
    } else {
        check(2, partial ? eight : four, partial ? six : three);
        if (partial || rank == 0) {
            check(materialized ? 5 : 1, four, three);
        }
    }
}

TEST(CcuPartition, Independent)
{
    CheckPartition<Scenario::Independent>(generated::source_independent::independent, launch_independent);
}
TEST(CcuPartition, Interleaved)
{
    CheckPartition<Scenario::Interleaved>(generated::source_interleaved::interleaved, launch_interleaved);
}
TEST(CcuPartition, Dependent)
{
    CheckPartition<Scenario::Dependent>(generated::source_dependent::dependent, launch_dependent);
}
TEST(CcuPartition, AsyncGetPut)
{
    using Op = pto::comm::CcuFusionOpKind;
    constexpr auto& stages = generated::source_relay::PtoCcuInlineRelayCcuFunction::kStages;
    static_assert(stages.size() == 2 && stages[0].op == Op::Get && stages[1].op == Op::Put);
    static_assert(stages[1].eventIn == 0 && stages[1].dataIn == 0 && !stages[0].privateEdge);
    CheckPartition<Scenario::Relay>(generated::source_relay::relay, launch_relay);
}
TEST(CcuPartition, AsyncGetBiasPut)
{
    CheckPartition<Scenario::RelayBias>(generated::source_relay_bias::relay_bias, launch_relay_bias);
}
TEST(CcuPartition, Partial) { CheckPartition<Scenario::Partial>(generated::source_partial::partial, launch_partial); }
TEST(CcuPartition, Materialized)
{
    CheckPartition<Scenario::Materialized>(generated::source_materialized::materialized, launch_materialized);
}
TEST(CcuPartition, Saved) { CheckPartition<Scenario::Saved>(generated::source_saved::saved, launch_saved); }
TEST(CcuPartition, RankReuse)
{
    CheckPartition<Scenario::RankReuse>(generated::source_rank_reuse::rank_reuse, launch_rank_reuse);
}
TEST(CcuPartition, BoundLater)
{
    CheckPartition<Scenario::BoundLater>(generated::source_bound_later::bound_later, launch_bound_later);
}
TEST(CcuPartition, UploadFailure)
{
    CheckPartition<Scenario::Dependent>(generated::source_dependent::dependent, launch_dependent, Fault::Upload);
}
TEST(CcuPartition, LaunchFailure)
{
    CheckPartition<Scenario::Dependent>(generated::source_dependent::dependent, launch_dependent, Fault::Launch);
}
TEST(CcuPartition, AfterEnqueueFailure)
{
    CheckPartition<Scenario::Dependent>(generated::source_dependent::dependent, launch_dependent, Fault::AfterEnqueue);
}
} // namespace

int main(int argc, char** argv) { return pto::comm::ccu::st::RunCcuStMain(argc, argv, nullptr); }
