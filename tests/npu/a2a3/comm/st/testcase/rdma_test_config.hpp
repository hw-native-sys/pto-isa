/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_A2A3_RDMA_TEST_CONFIG_HPP
#define PTO_TESTS_A2A3_RDMA_TEST_CONFIG_HPP

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>
#include "comm_mpi.h"

static bool AllRanksReady(bool localReady, int nRanks, const char* stage, bool* anyRankNotReady = nullptr)
{
    if (anyRankNotReady != nullptr) {
        *anyRankNotReady = false;
    }
    uint8_t local = localReady ? 1 : 0;
    std::vector<uint8_t> all(static_cast<size_t>(nRanks), 0);
    if (CommMpiAllgather(&local, 1, all.data(), 1) != 0) {
        std::cerr << "[ERROR] MPI_Allgather failed while agreeing on " << stage << std::endl;
        return false;
    }
    for (int rank = 0; rank < nRanks; ++rank) {
        if (all[rank] == 0) {
            if (anyRankNotReady != nullptr) {
                *anyRankNotReady = true;
            }
            std::cerr << "[RDMA] rank " << rank << " is not ready at stage: " << stage << std::endl;
        }
    }
    return anyRankNotReady == nullptr ? std::all_of(all.begin(), all.end(), [](uint8_t ready) { return ready != 0; }) :
                                        !*anyRankNotReady;
}

static int RankDeviceId(int rank, int nDevices, int firstDeviceId)
{
    const char* local = std::getenv("PTO_RDMA_DEVICE_ID");
    if (!local) {
        return firstDeviceId + rank % nDevices;
    }
    int device = -1;
    const char* end = local + std::strlen(local);
    const auto parsed = std::from_chars(local, end, device);
    return parsed.ec == std::errc{} && parsed.ptr == end ? device : -1;
}

namespace pto::comm::rdma::test {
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

} // namespace pto::comm::rdma::test

#endif
