/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_A2A3_RDMA_HOST_TEST_HPP
#define PTO_TESTS_A2A3_RDMA_HOST_TEST_HPP

#include <array>
#include <gtest/gtest.h>
#include "communication/host/comm_context.hpp"
#include "pto/comm/host/comm_async.hpp"
#include "../comm_mpi.h"
#include "../rdma_test_config.hpp"

template <bool Write, size_t Count, typename View>
static bool SubmitHostRdma(
    const pto::comm::domain::CommContext& ctx, const pto::comm::AsyncSession& session, uint8_t* src, uint8_t* dst,
    size_t bytes)
{
    using namespace pto::comm;
    std::array<AsyncEvent, Count> events{};
    for (size_t i = 0; i < Count; ++i) {
        View local{(Write ? src : dst) + i * bytes};
        auto remote = domain::RemoteTensor<View>(ctx, (Write ? dst : src) + i * bytes, 1);
        events[i] = Write ? HPUT_ASYNC<DmaEngine::RDMA>(remote, local, session, 1) :
                            HGET_ASYNC<DmaEngine::RDMA>(local, remote, session, 1);
    }
    for (size_t i = Count; i > 0; --i) {
        const auto& event = events[i - 1];
        if (!event.valid() || !event.Wait(session) || !event.Test(session)) {
            return false;
        }
    }
    return true;
}

static bool BuildAndCloseSecondHostDomain(
    pto::comm::domain::CommConfig cfg, const pto::comm::domain::CommWorkspaceSizes& sizes)
{
    using namespace pto::comm::domain;
    ++cfg.rdma.basePort;
    CommContext second;
    CommWorkspaceAddresses addresses{};
    const bool allocated =
        aclrtMalloc(&addresses.rdmaSymmetric, sizes.rdmaSymmetric, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    const bool built = AllRanksReady(allocated, cfg.rankNum, "second Host RDMA allocation") &&
                       BuildComm(cfg, addresses, sizes, second);
    const bool released =
        TryDestroyComm(second) && (!addresses.rdmaSymmetric || aclrtFree(addresses.rdmaSymmetric) == ACL_SUCCESS);
    return AllRanksReady(built && released, cfg.rankNum, "second Host RDMA domain");
}

template <bool Write, size_t Count = 1>
static void ExpectHostRdmaTransfer(bool closeSecondDomain = false)
{
    SKIP_IF_RANKS_LT(2);
    using namespace pto;
    using namespace pto::comm;
    constexpr size_t bytes = 64;
    using View = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, bytes>, Stride<bytes, bytes, bytes, bytes, 1>>;
    const int rank = CommMpiRank();
    const int ranks = CommMpiSize();
    domain::CommConfig cfg{};
    cfg.rankId = rank;
    cfg.rankNum = ranks;
    cfg.deviceId = RankDeviceId(rank, ranks, 0);
    cfg.backends = domain::CommBackend::RDMA;
    cfg.symBytes = domain::kSignalPrefixBytes + 2 * Count * bytes;
    cfg.rdma.submitter = domain::RdmaSubmitter::Host;
    domain::CommContext ctx;
    domain::CommWorkspaceSizes sizes{};
    domain::CommWorkspaceAddresses addresses{};
    const aclError init = aclInit(nullptr);
    bool ok = (init == ACL_SUCCESS || init == ACL_ERROR_REPEAT_INITIALIZE) &&
              aclrtSetDevice(cfg.deviceId) == ACL_SUCCESS &&
              rdma::test::ReadLocalRoceOverride(rank, ranks, cfg.rdma.localIp) &&
              domain::GetCommWorkspaceSize(cfg, &sizes) == ACL_SUCCESS &&
              aclrtMalloc(&addresses.rdmaSymmetric, sizes.rdmaSymmetric, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    ok = AllRanksReady(ok, ranks, "Host RDMA allocation") && domain::BuildComm(cfg, addresses, sizes, ctx);
    const bool unavailable = ctx.rdmaReport.status == domain::RdmaInitStatus::Unavailable;
    if (closeSecondDomain && AllRanksReady(ok, ranks, "first Host RDMA domain")) {
        ok = BuildAndCloseSecondHostDomain(cfg, sizes);
    }
    AsyncSession session{};
    std::array<uint8_t, Count * bytes> expected{}, actual{};
    for (size_t i = 0; i < expected.size(); ++i) {
        expected[i] = static_cast<uint8_t>(i + 7);
    }
    auto* base = static_cast<uint8_t*>(addresses.rdmaSymmetric);
    if (ok) {
        base += domain::kSignalPrefixBytes;
        ok = domain::BuildAsyncSession(ctx, DmaEngine::RDMA, session) &&
             aclrtMemcpy(
                 base, expected.size(), rank == (Write ? 0 : 1) ? expected.data() : actual.data(), expected.size(),
                 ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclrtMemset(base + expected.size(), actual.size(), 0, actual.size()) == ACL_SUCCESS;
    }
    ok = AllRanksReady(ok, ranks, "Host RDMA input");
    if (ok && rank == 0) {
        ok = SubmitHostRdma<Write, Count, View>(ctx, session, base, base + expected.size(), bytes);
    }
    ok = AllRanksReady(ok, ranks, "Host CQ completion");
    if (ok && rank == (Write ? 1 : 0)) {
        ok = aclrtMemcpy(
                 actual.data(), actual.size(), base + expected.size(), actual.size(), ACL_MEMCPY_DEVICE_TO_HOST) ==
                 ACL_SUCCESS &&
             actual == expected;
    }
    ok = AllRanksReady(ok, ranks, "Host RDMA data");
    const bool released =
        domain::TryDestroyComm(ctx) && (!addresses.rdmaSymmetric || aclrtFree(addresses.rdmaSymmetric) == ACL_SUCCESS);
    ASSERT_TRUE(AllRanksReady(released, ranks, "Host RDMA cleanup"));
    if (unavailable) {
        GTEST_SKIP() << "Host-polled RoCE queues are unavailable";
    }
    ASSERT_TRUE(ok);
}
#endif // PTO_TESTS_A2A3_RDMA_HOST_TEST_HPP
