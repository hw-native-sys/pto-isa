/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_BACKEND_HPP
#define PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_BACKEND_HPP

#include <arpa/inet.h>
#include <algorithm>
#include <cstring>
#include <iterator>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <acl/acl.h>

#include "../../comm_mpi.h"
#include "pto/comm/async/rdma/backends/in_die/in_die_types.hpp"
#include "pto/comm/async/rdma/backends/in_die/in_die_device.hpp"

namespace pto::comm::rdma::test {

constexpr auto kCompletionKind = CompletionKind::RDMA_IN_DIE_CQE;

inline bool ReadLocalRoceOverride(int rank, int ranks, std::string& localIp)
{
    const char* env = std::getenv("PTO_ROCE_IPS");
    const std::string value = env == nullptr ? "" : env;
    if (value.empty()) {
        return true;
    }
    std::istringstream list(value);
    int count = 0;
    for (std::string ip; std::getline(list, ip, ','); ++count) {
        if (count == rank) {
            localIp = ip;
        }
    }
    return count == ranks && value.back() != ',' && !localIp.empty();
}

struct BackendBootstrap {
    uint32_t phyId{0};
    uint16_t basePort{60032};
    std::vector<std::string> peerIps;
    std::vector<uint32_t> peerPhyIds;
    std::vector<uint64_t> peerSymAddrs;

    bool Init(int rank, int ranks, int device, void* buffer, bool (*agree)(bool, int, const char*, bool*))
    {
        const char* env = std::getenv("PTO_ROCE_IPS");
        std::string ips = env == nullptr ? "" : env;
        if (ips.empty()) {
            int32_t physical = -1;
            rdev local{};
            bool found = aclrtGetPhyDevIdByLogicDevId(device, &physical) == ACL_SUCCESS && physical >= 0;
            local.phyId = static_cast<uint32_t>(physical);
            auto* provider = found ? in_die::AcquireDevice(local) : nullptr;
            char address[INET6_ADDRSTRLEN]{};
            found =
                provider != nullptr &&
                inet_ntop(provider->address.family, &provider->address.localIp, address, sizeof(address)) != nullptr;
            found = in_die::ReleaseDevice(provider) && found;
            if (!agree(found, ranks, "local RoCE address", nullptr)) {
                return false;
            }
            std::vector<std::array<char, INET6_ADDRSTRLEN>> discovered(static_cast<size_t>(ranks));
            if (CommMpiAllgather(address, sizeof(address), discovered.data(), sizeof(address)) != 0) {
                return false;
            }
            for (const auto& entry : discovered) {
                if (!ips.empty()) {
                    ips += ',';
                }
                ips += entry.data();
            }
        }
        std::istringstream list(ips);
        for (std::string ip; std::getline(list, ip, ',');) {
            peerIps.push_back(ip);
        }
        int32_t physical = -1;
        struct Endpoint {
            uint64_t base;
            uint32_t device;
            in_addr ip;
        } local{};
        bool ready = rank >= 0 && rank < ranks && !ips.empty() && ips.back() != ',' &&
                     peerIps.size() == static_cast<size_t>(ranks) &&
                     inet_pton(AF_INET, peerIps[rank].c_str(), &local.ip) == 1 &&
                     aclrtGetPhyDevIdByLogicDevId(device, &physical) == ACL_SUCCESS && physical >= 0;
        if (!agree(ready, ranks, "physical device and PTO_ROCE_IPS (one RoCE IPv4 per rank)", nullptr)) {
            return false;
        }
        phyId = static_cast<uint32_t>(physical);
        local.device = phyId;
        local.base = reinterpret_cast<uint64_t>(buffer);
        std::vector<Endpoint> peers(ranks);
        if (CommMpiAllgather(&local, sizeof(local), peers.data(), sizeof(local)) != 0) {
            return false;
        }
        for (int i = 0; i < ranks; ++i) {
            in_addr expected{};
            ready = ready && inet_pton(AF_INET, peerIps[i].c_str(), &expected) == 1 &&
                    expected.s_addr == peers[i].ip.s_addr;
            peerPhyIds.push_back(peers[i].device);
            peerSymAddrs.push_back(peers[i].base);
        }
        return agree(ready, ranks, "consistent RoCE addresses across ranks", nullptr);
    }
};

struct BackendQueueSnapshot {
    uint32_t sqDepth{}, cqDepth{};
    struct {
        uint32_t postedHead{}, completedHead{}, sqTail{}, error{};
        bool unlocked{};
    } state;

    bool Drained(uint64_t target) const
    {
        return state.postedHead == target && state.completedHead == target && state.sqTail == target &&
               state.error == 0 && state.unlocked;
    }

    void Print(std::ostream& os) const
    {
        os << " sqHead/sqTail/cqTail=" << state.postedHead << '/' << state.sqTail << '/' << state.completedHead;
    }
};

template <class T>
inline bool ReadDeviceValue(uint64_t addr, T& value)
{
    return addr && aclrtMemcpy(
                       &value, sizeof(value), reinterpret_cast<void*>(addr), sizeof(value),
                       ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
}

// HCCP exports these indices in the AIV address space. Stage the three values
// in the test's ordinary GM before the host reads them with aclrtMemcpy.
[[bisheng::core_ratio(0, 1)]] __global__ AICORE void ReadInDieIndices(
    uint64_t sqHead, uint64_t sqTail, uint64_t cqTail, __gm__ uint8_t* result)
{
    auto* values = reinterpret_cast<__ubuf__ uint32_t*>(0x100);
    values[0] = ld_dev(reinterpret_cast<__gm__ uint32_t*>(sqHead), 0);
    values[1] = ld_dev(reinterpret_cast<__gm__ uint32_t*>(sqTail), 0);
    values[2] = ld_dev(reinterpret_cast<__gm__ uint32_t*>(cqTail), 0);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(result, values, 0, 1, 3 * sizeof(uint32_t), 0, 0, 0, 0);
    pipe_barrier(PIPE_ALL);
}

// The stream is idle when the host inspects the AIV-owned queues and arbitration flags.
inline bool ReadBackendQueueSnapshot(
    const void* workspace, uint32_t peer, BackendQueueSnapshot& snapshot, uint32_t qpIdx, aclrtStream stream,
    uint8_t* staging)
{
    RdmaInfo info{};
    if (!ReadDeviceValue(reinterpret_cast<uint64_t>(workspace), info) || !info.sqPtr || peer >= info.rankCount ||
        qpIdx >= info.qpNum) {
        return false;
    }
    in_die::Queue queue{};
    const uint64_t index = uint64_t(peer) * info.qpNum + qpIdx;
    if (!ReadDeviceValue(info.sqPtr + index * sizeof(queue), queue)) {
        return false;
    }
    snapshot.sqDepth = queue.sq.depth;
    snapshot.cqDepth = queue.cq.depth;
    snapshot.state.error = queue.error;
    snapshot.state.unlocked = std::all_of(std::begin(queue.gates), std::end(queue.gates), [](const in_die::Gate& gate) {
        return gate.interested[0] == 0 && gate.interested[1] == 0;
    });
    if (!queue.sq.head || !queue.sq.tail || !queue.cq.tail) {
        return false;
    }
    // clang-format off
    ReadInDieIndices<<<1, nullptr, stream>>>(queue.sq.head, queue.sq.tail, queue.cq.tail, staging);
    // clang-format on
    uint32_t indices[3]{};
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS ||
        !ReadDeviceValue(reinterpret_cast<uint64_t>(staging), indices)) {
        return false;
    }
    snapshot.state.postedHead = indices[0];
    snapshot.state.sqTail = indices[1];
    snapshot.state.completedHead = indices[2];
    return true;
}

inline const char* DescribeBackendCompletionStatus(uint32_t status)
{
    if (status == in_die::kTimeout)
        return "queue_progress_timeout";
    if (status == in_die::kIndexExhausted)
        return "queue_index_exhausted";
    return nullptr;
}

} // namespace pto::comm::rdma::test

#endif // PTO_TESTS_NPU_A2A3_COMM_ST_RDMA_TEST_BACKEND_HPP
