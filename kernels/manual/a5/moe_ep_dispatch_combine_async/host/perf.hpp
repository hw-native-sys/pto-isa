/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_PERF_H_
#define PTO_MOE_EP_PERF_H_
#include "host/runtime.hpp"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

enum class TransferUnit { TokenPerRank, ExpertRow };
struct PerfWorkload {
    uint32_t capacity, hidden, topK, experts, ranks;
    const std::vector<int32_t>& topkIds;
    const char* dtype;
    TransferUnit unit;
    uint64_t bytesPerTransfer;
};

inline uint32_t ParsePerfCount(const char* text)
{
    size_t parsed = 0;
    const auto count = std::stoull(text, &parsed);
    if (parsed != std::string(text).size() || count > 1000U)
        throw std::runtime_error("invalid performance iteration count");
    return static_cast<uint32_t>(count);
}

// Count actual remote expert routes and unique (token, destination rank)
// records from the input routing. For Combine the transfers are reversed,
// so the collective totals are identical even when the rank loads differ.
inline std::array<uint64_t, 4> CountPerfWork(uint32_t rank, const PerfWorkload& work)
{
    const uint32_t expertsPerRank = work.experts / work.ranks;
    const uint64_t tokens = work.topkIds.size() / work.topK;
    uint64_t remoteRoutes = 0, remoteSlots = 0;
    for (uint64_t token = 0; token < tokens; ++token) {
        uint32_t destinations = 0;
        for (uint32_t k = 0; k < work.topK; ++k) {
            const uint32_t peer = static_cast<uint32_t>(work.topkIds[token * work.topK + k]) / expertsPerRank;
            if (peer == rank)
                continue;
            ++remoteRoutes;
            const uint32_t bit = 1U << peer;
            if ((destinations & bit) == 0U) {
                ++remoteSlots;
                destinations |= bit;
            }
        }
    }
    return {tokens, tokens * work.topK, remoteRoutes, remoteSlots};
}

inline void PrintPerfProfile(
    const char* family, const PerfWorkload& work, uint32_t warmups, const std::vector<double>& samples,
    const std::array<uint64_t, 4>& totals)
{
    const auto range = std::minmax_element(samples.begin(), samples.end());
    const double meanUs = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    // Dispatch sends a token once per remote rank. Combine returns each remote expert row and weight.
    const uint64_t transfers = work.unit == TransferUnit::ExpertRow ? totals[2] : totals[3];
    const double bytes = static_cast<double>(transfers) * static_cast<double>(work.bytesPerTransfer);
    const double eqGbs = meanUs > 0.0 ? bytes / meanUs / 1000.0 : 0.0;
    std::ostringstream out;
    out << std::fixed << std::setprecision(2) << "\n================================================================\n"
        << "[PROFILE] " << family << "\n"
        << "  M=" << work.capacity << " H=" << work.hidden << " ranks=" << work.ranks << " topK=" << work.topK
        << " expertPerPe=" << work.experts / work.ranks << " dtype=" << work.dtype << " warmup=" << warmups
        << " measured=" << samples.size() << "\n"
        << "  logical work(all ranks): input_tokens=" << totals[0] << " routed_tokens=" << totals[1]
        << " remote_routed_tokens=" << totals[2] << " remote_slots=" << totals[3] << "\n"
        << "  kernel_e2e: avg=" << meanUs << " us min=" << *range.first << " us max=" << *range.second << " us\n"
        << "  eq_comm: " << eqGbs / work.ranks << " GB/s/rank (" << eqGbs << " GB/s all ranks)\n"
        << "================================================================\n";
    std::cout << out.str() << std::flush;
}

// Only the Issue/Epilogue pair is inside the event interval. Rank
// rendezvous, completion reset, verification and aggregation are outside it.
template <class Reset, class Launch, class Check>
void PerfPairs(
    uint32_t rank, const char* family, aclrtStream stream, const PerfWorkload& work, Reset reset, Launch launch,
    Check check)
{
    const char* count = std::getenv("PTO_PERF_SAMPLES");
    if (!count)
        return;
    const uint32_t samples = ParsePerfCount(count);
    if (!samples)
        throw std::runtime_error("invalid PTO_PERF_SAMPLES");
    const char* warm = std::getenv("PTO_PERF_WARMUPS");
    const uint32_t warmups = warm ? ParsePerfCount(warm) : 10U;
    std::vector<double> localSamples;
    localSamples.reserve(samples);
    const auto localWork = CountPerfWork(rank, work);
    const auto createEvent = [] {
        aclrtEvent event = nullptr;
        RequireAcl(aclrtCreateEvent(&event), "create perf event");
        using PerfEvent = std::unique_ptr<std::remove_pointer_t<aclrtEvent>, decltype(&aclrtDestroyEvent)>;
        return PerfEvent(event, &aclrtDestroyEvent);
    };
    for (uint32_t i = 0; i < warmups + samples; ++i) {
        RequireMpi(MPI_Barrier(MPI_COMM_WORLD), "previous pair complete");
        reset(i);
        RequireAcl(aclrtSynchronizeStream(stream), "perf reset complete");
        auto start = createEvent();
        auto end = createEvent();
        RequireMpi(MPI_Barrier(MPI_COMM_WORLD), "perf rank rendezvous");
        RequireAcl(aclrtRecordEvent(start.get(), stream), "perf start record");
        launch();
        RequireAcl(aclrtRecordEvent(end.get(), stream), "perf end record");
        RequireAcl(aclrtSynchronizeStreamWithTimeout(stream, 20000), "perf pair synchronize");
        float ms = 0.0f;
        RequireAcl(aclrtEventElapsedTime(&ms, start.get(), end.get()), "perf event elapsed");
        RequireAcl(aclrtDestroyEvent(start.release()), "perf destroy start");
        RequireAcl(aclrtDestroyEvent(end.release()), "perf destroy end");
        check();
        if (i >= warmups)
            localSamples.push_back(static_cast<double>(ms) * 1000.0);
    }
    RequireMpi(MPI_Barrier(MPI_COMM_WORLD), "last perf pair complete");
    std::vector<double> globalSamples(samples);
    std::array<uint64_t, 4> globalWork{};
    RequireMpi(
        MPI_Reduce(
            localSamples.data(), globalSamples.data(), static_cast<int>(samples), MPI_DOUBLE, MPI_MAX, 0,
            MPI_COMM_WORLD),
        "reduce kernel samples");
    RequireMpi(
        MPI_Reduce(
            localWork.data(), globalWork.data(), static_cast<int>(globalWork.size()), MPI_UINT64_T, MPI_SUM, 0,
            MPI_COMM_WORLD),
        "reduce communication workload");
    if (rank == 0U)
        PrintPerfProfile(family, work, warmups, globalSamples, globalWork);
}

#endif // PTO_MOE_EP_PERF_H_
