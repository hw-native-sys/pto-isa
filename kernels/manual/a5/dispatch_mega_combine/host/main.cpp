/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "pto/comm/logger/host_log.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>

#include "acl/acl.h"
#include "hccl/hccl_types.h"
#include "securec.h"

#include "host/runtime/aicpu_launch.hpp"
#include "host/runtime/comm_mpi.h"
#include "host/data_utils.hpp"
#include "common/kernel_launch.hpp"
#include "host/runtime/transport_options.hpp"
#include "common/const_args.hpp"
#include "host/runtime/runtime_context.hpp"
#include "host/tiling/tiling_builder.hpp"

extern "C" rtError_t rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

namespace {

constexpr int kDefaultWarmupIters = 3;
constexpr int kDefaultMeasureIters = 5;
constexpr double kNanosecondsPerMicrosecond = 1000.0;

struct RunOptions {
    MegaMoeTransportOptions transport;
    int warmupIters = kDefaultWarmupIters;
    int measureIters = kDefaultMeasureIters;
    uint32_t requestedAicoreNum = 0U;
    bool startSync = false;
};

struct TimingStats {
    double avg = 0.0;
    double min = 0.0;
    double max = 0.0;
    double stddev = 0.0;
};

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0U;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr(std::exchange(other.ptr, nullptr)), bytes(std::exchange(other.bytes, 0U))
    {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept
    {
        if (this != &other) {
            if (ptr != nullptr) {
                aclrtFree(ptr);
            }
            ptr = std::exchange(other.ptr, nullptr);
            bytes = std::exchange(other.bytes, 0U);
        }
        return *this;
    }

    ~DeviceBuffer()
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

struct RankDeviceBuffers {
    DeviceBuffer x;
    DeviceBuffer weight1;
    DeviceBuffer weight2;
    DeviceBuffer expertIdx;
    DeviceBuffer weightScale1;
    DeviceBuffer weightScale2;
    DeviceBuffer probs;
    DeviceBuffer out;
    DeviceBuffer expertTokenNums;
    DeviceBuffer workspace;
    DeviceBuffer tiling;
    DeviceBuffer kernelTiming;
};

DeviceBuffer MakeDeviceBuffer(size_t bytes, const void* hostSrc = nullptr)
{
    DeviceBuffer buffer;
    buffer.bytes = bytes;
    if (bytes == 0U) {
        return buffer;
    }
    if (aclrtMalloc(&buffer.ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        throw std::runtime_error("aclrtMalloc failed");
    }
    if (hostSrc != nullptr &&
        aclrtMemcpy(buffer.ptr, bytes, hostSrc, bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        throw std::runtime_error("aclrtMemcpy host->device failed");
    }
    return buffer;
}

template <typename T>
DeviceBuffer MakeDeviceBuffer(const std::vector<T>& input)
{
    return MakeDeviceBuffer(input.size() * sizeof(T), input.data());
}

RunOptions LoadRunOptions()
{
    RunOptions options;
    options.transport = LoadMegaMoeTransportOptions();
    options.warmupIters = MegaMoeEnvInteger("WARMUP_ITERS", INT32_MAX, kDefaultWarmupIters, 10);
    options.measureIters = MegaMoeEnvInteger("MEASURE_ITERS", INT32_MAX, kDefaultMeasureIters, 10);
    options.requestedAicoreNum = MegaMoeEnvInteger("AICORE_NUM", kMegaMoeFixedPhysicalAicNum, 0U, 10);
    options.startSync = MegaMoeEnvInteger("START_SYNC", 1U, 0U, 10) != 0U;
    return options;
}

bool ParseFirstDevice(int argc, char** argv, int worldSize, int& firstDevice)
{
    firstDevice = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--first-device") != 0) {
            continue;
        }
        if (i + 1 >= argc) {
            PTO_HOST_LOG_ERROR("MegaMoE", "--first-device requires a non-negative device ID");
            return false;
        }
        const std::string text = argv[++i];
        size_t parsed = 0U;
        long long value = -1;
        try {
            value = std::stoll(text, &parsed);
        } catch (const std::exception&) {
            parsed = 0U;
        }
        if (parsed != text.size() || value < 0 || value > std::numeric_limits<int>::max()) {
            PTO_HOST_LOG_ERROR("MegaMoE", "invalid --first-device value: " << text);
            return false;
        }
        firstDevice = static_cast<int>(value);
    }
    if (worldSize <= 0 || firstDevice > std::numeric_limits<int>::max() - (worldSize - 1)) {
        PTO_HOST_LOG_ERROR(
            "MegaMoE", "device range overflows int: first_device=" << firstDevice << " world_size=" << worldSize);
        return false;
    }
    return true;
}

struct MaskPullLocalValidation {
    uint64_t recvRows[PTO_HCCL_MAX_RANKS] = {};
    uint32_t firstInvalidSlot = UINT32_MAX;
    int32_t firstInvalidExpert = 0;
};

void ValidateMaskPullRoutes(const CaseConfig& cfg, const RankHostInputs& inputs, int rankId, int worldSize)
{
    MaskPullLocalValidation local;
    const size_t routeCount = inputs.expertIdx.size();
    const uint64_t globalExpertCount = static_cast<uint64_t>(cfg.world_size) * cfg.expert_per_rank;

    for (uint32_t slot = 0U; slot < routeCount; ++slot) {
        const int32_t expert = inputs.expertIdx[slot];
        if (expert < 0 || static_cast<uint64_t>(expert) >= globalExpertCount) {
            local.firstInvalidSlot = slot;
            local.firstInvalidExpert = expert;
            break;
        }
        ++local.recvRows[static_cast<uint32_t>(expert) / cfg.expert_per_rank];
    }

    const auto gathered = CommMpiGather(&local, 1, rankId, worldSize);

    int valid = 1;
    if (rankId == 0) {
        uint64_t recvRows[PTO_HCCL_MAX_RANKS] = {};
        for (int sourceRank = 0; sourceRank < worldSize; ++sourceRank) {
            const auto& rankLocal = gathered[sourceRank];
            if (rankLocal.firstInvalidSlot != UINT32_MAX) {
                PTO_HOST_LOG_ERROR(
                    "MegaMoE", "invalid expert id on rank " << sourceRank << " slot=" << rankLocal.firstInvalidSlot
                                                            << " expert=" << rankLocal.firstInvalidExpert);
                valid = 0;
                break;
            }
            for (int dstRank = 0; dstRank < worldSize; ++dstRank)
                recvRows[dstRank] += rankLocal.recvRows[dstRank];
        }
        if (valid) {
            for (int dstRank = 0; dstRank < worldSize; ++dstRank) {
                if (recvRows[dstRank] > cfg.max_output_size) {
                    PTO_HOST_LOG_ERROR(
                        "MegaMoE", "receive capacity exceeded on dst rank "
                                       << dstRank << ": rows=" << recvRows[dstRank]
                                       << " maxOutputSize=" << cfg.max_output_size);
                    valid = 0;
                    break;
                }
            }
        }
    }
    CommMpiBcast(valid);
    if (!valid)
        throw std::runtime_error("invalid routing metadata");
}

void ZeroDeviceMemory(void* address, size_t bytes, const char* name)
{
    if (bytes != 0U && aclrtMemset(address, bytes, 0, bytes) != ACL_SUCCESS) {
        throw std::runtime_error(std::string("failed to zero ") + name);
    }
}

void ZeroWorkspaceForLaunch(const DeviceBuffer& workspace, const MegaMoeTilingData& tiling)
{
    const MegaMoeFixedGroupTiling& fixed = tiling.fixedGroupTiling;
    auto* bytes = static_cast<uint8_t*>(workspace.ptr);
    ZeroDeviceMemory(bytes, fixed.syncOffset, "workspace prefix");
    const uint64_t suffixOffset = fixed.syncOffset + kMegaMoeFixedSyncBytes;
    ZeroDeviceMemory(bytes + suffixOffset, workspace.bytes - suffixOffset, "workspace suffix");
}

void PrepareLaunchState(
    const StandaloneRankRuntime& runtime, const RankDeviceBuffers& buffers, const MegaMoeTilingData& tiling)
{
    const auto& hccl = runtime.hccl;
    ZeroDeviceMemory(hccl.WindowClearBase(), hccl.WindowClearBytes(), "HCCL window");
    ZeroDeviceMemory(buffers.out.ptr, buffers.out.bytes, "out buffer");
    ZeroDeviceMemory(buffers.expertTokenNums.ptr, buffers.expertTokenNums.bytes, "expert_token_nums");
    ZeroDeviceMemory(buffers.kernelTiming.ptr, buffers.kernelTiming.bytes, "kernel timing");
    ZeroWorkspaceForLaunch(buffers.workspace, tiling);
}

std::string BuildAccuracyReport(int rankId, const AccuracyReport& report)
{
    std::ostringstream os;
    os << std::setprecision(6) << "rank=" << rankId << " max_diff=" << report.max_abs_err
       << " max_ratio=" << report.max_rel_err << " err=" << report.mismatch_count << "/" << report.err_threshold
       << " -> " << (report.pass ? "PASS" : "FAIL");
    return os.str();
}

void PrintOrderedByRank(int rankId, int worldSize, const std::string& text, bool pass)
{
    for (int turn = 0; turn < worldSize; ++turn) {
        CommMpiBarrier();
        if (turn == rankId) {
            if (pass)
                PTO_HOST_LOG_INFO("MegaMoE", text);
            else
                PTO_HOST_LOG_ERROR("MegaMoE", text);
        }
    }
    CommMpiBarrier();
}

TimingStats CalculateTimingStats(const std::vector<double>& samples)
{
    TimingStats stats;
    stats.min = *std::min_element(samples.begin(), samples.end());
    stats.max = *std::max_element(samples.begin(), samples.end());
    stats.avg = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    double variance = 0.0;
    for (double sample : samples) {
        const double delta = sample - stats.avg;
        variance += delta * delta;
    }
    stats.stddev = std::sqrt(variance / static_cast<double>(samples.size()));
    return stats;
}

std::vector<double> GatherMaxSamplesToRoot(const std::vector<double>& localSamples, int rankId, int worldSize)
{
    if (localSamples.empty()) {
        return {};
    }
    const auto gathered = CommMpiGather(localSamples.data(), localSamples.size(), rankId, worldSize);
    if (rankId != 0) {
        return {};
    }

    std::vector<double> maxSamples(localSamples.size(), 0.0);
    for (size_t sampleIdx = 0; sampleIdx < localSamples.size(); ++sampleIdx) {
        double maxValue = gathered[sampleIdx];
        for (int rank = 1; rank < worldSize; ++rank) {
            maxValue = std::max(maxValue, gathered[static_cast<size_t>(rank) * localSamples.size() + sampleIdx]);
        }
        maxSamples[sampleIdx] = maxValue;
    }
    return maxSamples;
}

void PrintTimingSummary(const CaseConfig& cfg, const std::vector<double>& samples)
{
    if (samples.empty())
        return;
    const auto stats = CalculateTimingStats(samples);
    PTO_HOST_LOG_INFO(
        "MegaMoE", "m=" << cfg.m << " k=" << cfg.k << " n=" << cfg.n << " topk=" << cfg.topk
                        << " experts=" << cfg.expert_per_rank << " weight_bits=" << cfg.weight_bits
                        << " ranks=" << cfg.world_size << " aic=" << cfg.aic_num);
    PTO_HOST_LOG_INFO(
        "MegaMoE", std::fixed << std::setprecision(2) << "kernel(syscnt max rank per iteration): avg=" << stats.avg
                              << " us min=" << stats.min << " us max=" << stats.max << " us stddev=" << stats.stddev
                              << " us");
}

MegaMoeBuildResult BuildAndValidateTiling(const CaseConfig& cfg, const StandaloneRankRuntime& runtime, int rankId)
{
    MegaMoeBuildResult build = BuildMegaMoeTiling(cfg, runtime);
    const MegaMoeFixedGroupTiling& fixed = build.tiling.fixedGroupTiling;
    PTO_HOST_LOG_INFO(
        "MegaMoE", "rank=" << rankId << " selectedTopology=aic:" << fixed.physicalAicNum
                           << ",first_wave_end:" << fixed.gmm1FirstWaveEnd << ",full_aic_end:" << fixed.gmm1FullAicEnd
                           << ",dispatch_aiv0:" << fixed.dispatchGroupSize << ",aiv:"
                           << fixed.physicalAicNum * kMegaMoeFixedAivSubblocksPerPhysicalBlock << ",gmm1_mode:"
                           << (build.tiling.directScheduleOffset != 0U ? "direct_groups" : "wave0_mailbox_suffix"));
    return build;
}

RankDeviceBuffers AllocateRankDeviceBuffers(
    const CaseConfig& cfg, const MegaMoeBuildResult& build, const RankHostInputs& inputs)
{
    RankDeviceBuffers buffers;
    buffers.x = MakeDeviceBuffer(inputs.x);
    buffers.weight1 = MakeDeviceBuffer(inputs.weight1);
    buffers.weight2 = MakeDeviceBuffer(inputs.weight2);
    buffers.expertIdx = MakeDeviceBuffer(inputs.expertIdx);
    buffers.weightScale1 = MakeDeviceBuffer(inputs.weightScale1);
    buffers.weightScale2 = MakeDeviceBuffer(inputs.weightScale2);
    buffers.probs = MakeDeviceBuffer(inputs.probs);
    buffers.out = MakeDeviceBuffer(static_cast<size_t>(cfg.m) * cfg.k * sizeof(uint16_t));
    buffers.expertTokenNums = MakeDeviceBuffer(static_cast<size_t>(cfg.expert_per_rank) * sizeof(int32_t));
    buffers.workspace = MakeDeviceBuffer(build.workspace_bytes);
    buffers.tiling = MakeDeviceBuffer(sizeof(build.tiling), &build.tiling);
    buffers.kernelTiming = MakeDeviceBuffer(MegaMoeKernelTimingBytes(build.block_dim));
    return buffers;
}

MegaMoeLaunchArgs BuildLaunchArgs(
    const MegaMoeBuildResult& build, const RankDeviceBuffers& buffers, int rankId, bool startSync)
{
    uint64_t fftsAddr = 0U;
    uint32_t fftsLen = 0U;
    const rtError_t result = rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
    if (result != 0) {
        PTO_HOST_LOG_WARN(
            "MegaMoE",
            "rank=" << rankId << " warning: rtGetC2cCtrlAddr failed ret=" << result << ", continuing with ffts=0");
        fftsAddr = 0U;
    }

    MegaMoeLaunchArgs args;
    args.ffts = reinterpret_cast<void*>(fftsAddr);
    args.x = buffers.x.ptr;
    args.weight1 = buffers.weight1.ptr;
    args.weight2 = buffers.weight2.ptr;
    args.expert_idx = buffers.expertIdx.ptr;
    args.scale1 = buffers.weightScale1.ptr;
    args.scale2 = buffers.weightScale2.ptr;
    args.probs = buffers.probs.ptr;
    args.out = buffers.out.ptr;
    args.expert_token_nums = buffers.expertTokenNums.ptr;
    args.workspace = buffers.workspace.ptr;
    args.tiling = buffers.tiling.ptr;
    args.kernel_timing = buffers.kernelTiming.ptr;
    args.block_dim = build.block_dim;
    args.start_sync = startSync ? 1U : 0U;
    return args;
}

void RunIteration(
    const StandaloneRankRuntime& runtime, const RankDeviceBuffers& buffers, const MegaMoeTilingData& tiling,
    const MegaMoeLaunchArgs& args, MegaMoeAicpuLauncher& controller)
{
    PrepareLaunchState(runtime, buffers, tiling);
    CommMpiBarrier();
    controller.LaunchAndJoin(args, runtime.compute_stream);
    CommMpiBarrier();
}

double ReadKernelTimingUs(const DeviceBuffer& kernelTiming, uint32_t blockDim)
{
    const size_t expectedBytes = kernelTiming.bytes;
    std::vector<uint8_t> timingHost(expectedBytes);
    if (aclrtMemcpy(timingHost.data(), expectedBytes, kernelTiming.ptr, expectedBytes, ACL_MEMCPY_DEVICE_TO_HOST) !=
        ACL_SUCCESS) {
        throw std::runtime_error("failed to copy kernel timing data");
    }

    uint64_t startMin = std::numeric_limits<uint64_t>::max();
    uint64_t endMax = 0U;
    for (uint32_t block = 0U; block < blockDim; ++block) {
        for (size_t entryIdx = 0U; entryIdx < kMegaMoeKernelTimingEntriesPerBlock; ++entryIdx) {
            const size_t byteOffset = static_cast<size_t>(block) * kMegaMoeKernelTimingBytesPerBlock +
                                      entryIdx * kMegaMoeKernelTimingEntryBytes;
            MegaMoeKernelTimingEntry entry{};
            if (memcpy_s(&entry, sizeof(entry), timingHost.data() + byteOffset, sizeof(entry)) != EOK) {
                throw std::runtime_error("failed to copy kernel timing entry");
            }
            if (entry.start == 0U || entry.end < entry.start) {
                throw std::runtime_error("invalid kernel timing entry");
            }
            startMin = std::min(startMin, entry.start);
            endMax = std::max(endMax, entry.end);
        }
    }
    return static_cast<double>(endMax - startMin) / kNanosecondsPerMicrosecond;
}

std::vector<uint16_t> CopyOutputToHost(const CaseConfig& cfg, const DeviceBuffer& out)
{
    std::vector<uint16_t> actual(static_cast<size_t>(cfg.m) * cfg.k);
    const size_t bytes = actual.size() * sizeof(uint16_t);
    if (aclrtMemcpy(actual.data(), bytes, out.ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        throw std::runtime_error("device->host output copy failed");
    }
    return actual;
}

bool ValidateTransportLaunch(const RunOptions& run, int rank, int ranks, bool& singleHost)
{
    const auto& options = run.transport;
    struct Identity {
        char host[256] = {};
        uint32_t perServer = 0U;
        uint32_t urma = 0U;
        uint32_t localMapping = 0U;
        uint32_t startSync = 0U;
        int warmupIters = 0;
        int measureIters = 0;
    } local;
    local.perServer = MegaMoeRanksPerServer(options, static_cast<uint32_t>(ranks));
    local.urma = options.urma;
    local.localMapping = options.localDeviceMapping;
    local.startSync = run.startSync;
    local.warmupIters = run.warmupIters;
    local.measureIters = run.measureIters;
    if (gethostname(local.host, sizeof(local.host) - 1U) != 0)
        local.host[0] = '\0';
    const auto peers = CommMpiGather(&local, 1, rank, ranks);
    int valid = 1;
    int sameHost = 1;
    if (rank == 0) {
        for (int peer = 0; peer < ranks; ++peer) {
            const auto& p = peers[peer];
            if (std::strcmp(p.host, local.host) != 0)
                sameHost = 0;
            if (p.host[0] == '\0' || p.perServer != local.perServer || p.urma != local.urma ||
                p.localMapping != local.localMapping || p.startSync != local.startSync ||
                p.warmupIters != local.warmupIters || p.measureIters != local.measureIters) {
                PTO_HOST_LOG_ERROR(
                    "MegaMoE", "rank=" << peer << " launch options differ from rank 0: "
                                       << "host=" << p.host << " per_server=" << p.perServer << " urma=" << p.urma
                                       << " local_mapping=" << p.localMapping << " start_sync=" << p.startSync
                                       << " warmup_iters=" << p.warmupIters << " measure_iters=" << p.measureIters
                                       << "; rank0: host=" << local.host << " per_server=" << local.perServer
                                       << " urma=" << local.urma << " local_mapping=" << local.localMapping
                                       << " start_sync=" << local.startSync << " warmup_iters=" << local.warmupIters
                                       << " measure_iters=" << local.measureIters);
                valid = 0;
            }
            if (options.localDeviceMapping) {
                const uint32_t group = static_cast<uint32_t>(peer) / local.perServer;
                if (std::strcmp(p.host, peers[group * local.perServer].host) != 0)
                    valid = 0;
                for (uint32_t earlier = 0U; earlier < group; ++earlier)
                    if (std::strcmp(p.host, peers[earlier * local.perServer].host) == 0)
                        valid = 0;
            }
        }
        if (!valid)
            PTO_HOST_LOG_ERROR(
                "MegaMoE",
                "MegaMoE launch mismatch: start-sync/topology must match; "
                "iteration counts must match; server-local ranks must be contiguous and unique per physical host");
    }
    CommMpiBcast(valid);
    CommMpiBcast(sameHost);
    singleHost = sameHost != 0;
    return valid != 0;
}

bool ValidatePeerLayout(const CaseConfig& cfg, const StandaloneRankRuntime& runtime, bool urma)
{
    // MTE peers derive the slot format and all peer offsets from these inputs.
    // Preserve URMA's additional checks on the compute geometry.
    const uint64_t local[] = {
        cfg.m,
        cfg.k,
        cfg.topk,
        cfg.expert_per_rank,
        cfg.world_size,
        cfg.max_output_size,
        runtime.hccl.WindowBytes(),
        cfg.n,
        cfg.aic_num,
        cfg.weight_bits};
    constexpr size_t fieldCount = sizeof(local) / sizeof(local[0]);
    constexpr const char* names[] = {
        "m", "k",       "topk",       "expert_per_rank", "world_size", "max_output_size", "window_bytes",
        "n", "aic_num", "weight_bits"};
    static_assert(sizeof(names) / sizeof(names[0]) == fieldCount);
    const int rank = runtime.hccl.rank_id, ranks = runtime.hccl.world_size;
    const auto all = CommMpiGather(local, fieldCount, rank, ranks);
    int valid = 1;
    if (rank == 0) {
        for (int peer = 1; peer < ranks; ++peer) {
            for (size_t field = 0; field < fieldCount; ++field) {
                const uint64_t value = all[peer * fieldCount + field];
                if (value != local[field]) {
                    PTO_HOST_LOG_ERROR(
                        "MegaMoE", (urma ? "URMA" : "MTE")
                                       << " peer layout mismatch for " << names[field] << ": rank 0=" << local[field]
                                       << ", rank " << peer << "=" << value);
                    valid = 0;
                }
            }
        }
    }
    CommMpiBcast(valid);
    return valid != 0;
}

bool RunOneRank(
    int rankId, int worldSize, uint32_t aicoreNum, const std::string& caseDir, const HcclRootInfo& rootInfo,
    bool singleHost, const RunOptions& options)
{
    StandaloneRankRuntime runtime;
    runtime.rank_num_per_server =
        options.transport.urma ? MegaMoeRanksPerServer(options.transport, static_cast<uint32_t>(worldSize)) : 0U;
    if (!InitStandaloneRankRuntime(runtime, rankId, worldSize, rootInfo)) {
        CommMpiAbort("rank runtime initialization failed");
    }

    bool ok = false;
    try {
        CaseConfig cfg = LoadCaseConfig(caseDir + "/case.json");
        cfg.aic_num = aicoreNum;

        if (!ValidatePeerLayout(cfg, runtime, options.transport.urma))
            throw std::runtime_error("asymmetric peer layout");
        if (cfg.world_size != static_cast<uint32_t>(worldSize)) {
            throw std::runtime_error("case world_size does not match MPI world size");
        }
        if (options.transport.urma) {
            if (cfg.weight_bits == 4U)
                throw std::runtime_error("A8W4 currently supports single-server MTE only");
            // Physical host topology, not the simulated ranks-per-server,
            // determines whether a shared rail or per-peer queue is used.
            const auto layout =
                singleHost ? pto::comm::urma::UrmaLayout::PER_PEER : pto::comm::urma::UrmaLayout::SHARED_POOL;
            if (!InitStandaloneUrmaRuntime(runtime, cfg.aic_num, layout))
                throw std::runtime_error("failed to initialize URMA on the HCCL window");
        }
        const MegaMoeBuildResult build = BuildAndValidateTiling(cfg, runtime, rankId);
        const RankHostInputs inputs = LoadRankHostInputs(caseDir, rankId, cfg);
        ValidateMaskPullRoutes(cfg, inputs, rankId, worldSize);
        if (build.tiling.multiServerTiling.enabled != 0U) {
            const auto& multi = build.tiling.multiServerTiling;
            PTO_HOST_LOG_INFO(
                "MegaMoE", "rank=" << rankId << " URMA layout peer_bytes=" << multi.peerDataBytes
                                   << " combine_staging_bytes=" << multi.combineStagingBytes
                                   << " ranks_per_server=" << multi.rankNumPerServer << " servers=" << multi.serverNum);
        }
        RankDeviceBuffers buffers = AllocateRankDeviceBuffers(cfg, build, inputs);
        const MegaMoeLaunchArgs args = BuildLaunchArgs(build, buffers, rankId, options.startSync);

        MegaMoeAicpuLauncher controller;
        controller.Initialize(runtime.compute_stream);
        for (int iter = 0; iter < options.warmupIters; ++iter)
            RunIteration(runtime, buffers, build.tiling, args, controller);
        std::vector<double> localSamples;
        localSamples.reserve(static_cast<size_t>(options.measureIters));
        for (int iter = 0; iter < options.measureIters; ++iter) {
            RunIteration(runtime, buffers, build.tiling, args, controller);
            localSamples.push_back(ReadKernelTimingUs(buffers.kernelTiming, args.block_dim));
        }
        const std::vector<double> kernelSamples = GatherMaxSamplesToRoot(localSamples, rankId, worldSize);
        if (rankId == 0) {
            PrintTimingSummary(cfg, kernelSamples);
        }
        RunIteration(runtime, buffers, build.tiling, args, controller);
        const std::vector<uint16_t> actual = CopyOutputToHost(cfg, buffers.out);
        WriteBinaryFile(
            caseDir + "/output_rank" + std::to_string(rankId) + ".bin", actual.data(),
            actual.size() * sizeof(uint16_t));
        const AccuracyReport report = CompareBf16(inputs.expectedOut, actual, cfg.compare_atol, cfg.compare_rtol);
        ok = report.pass;
        PrintOrderedByRank(rankId, worldSize, BuildAccuracyReport(rankId, report), ok);
    } catch (const std::exception& ex) {
        PTO_HOST_LOG_ERROR("MegaMoE", "rank=" << rankId << " error: " << ex.what());
        CommMpiAbort(ex.what());
    }

    DestroyStandaloneRankRuntime(runtime);
    return ok;
}

int RunOnDevice(
    int rankId, int worldSize, int deviceId, const std::string& caseDir, bool singleHost, const RunOptions& options)
{
    int64_t queriedAicoreNum = 0;
    const aclError queryResult =
        aclrtGetDeviceInfo(static_cast<uint32_t>(deviceId), ACL_DEV_ATTR_AICORE_CORE_NUM, &queriedAicoreNum);
    if (queryResult != ACL_SUCCESS || queriedAicoreNum <= 0 ||
        queriedAicoreNum > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        PTO_HOST_LOG_ERROR(
            "MegaMoE",
            "rank=" << rankId << " failed to query AICore count, ret=" << queryResult << " value=" << queriedAicoreNum);
        CommMpiAbort("query AICore count failed");
    }

    const uint32_t runtimeAicoreNum = static_cast<uint32_t>(queriedAicoreNum);
    const uint32_t requestedAicoreNum = options.requestedAicoreNum;
    if (requestedAicoreNum > runtimeAicoreNum) {
        PTO_HOST_LOG_ERROR(
            "MegaMoE", "rank=" << rankId << " invalid requested AICore count=" << requestedAicoreNum
                               << " runtime=" << runtimeAicoreNum);
        CommMpiAbort("requested AICore count exceeds physical cores");
    }
    const uint32_t effectiveAicoreNum = requestedAicoreNum == 0 ? runtimeAicoreNum : requestedAicoreNum;
    const A5CoreTopology* defaultSchedule = FindA5CoreTopology(effectiveAicoreNum);
    if (defaultSchedule == nullptr) {
        PTO_HOST_LOG_ERROR(
            "MegaMoE", "rank=" << rankId << " unsupported effective A5 AICore count=" << effectiveAicoreNum
                               << "; supported counts are 28, 32, and 36");
        CommMpiAbort("unsupported effective A5 AICore count");
    }
    PTO_HOST_LOG_INFO(
        "MegaMoE", "rank=" << rankId << " runtimeAicoreNum=" << runtimeAicoreNum
                           << " effectiveAicoreNum=" << effectiveAicoreNum
                           << " defaultSchedule=dispatch_aiv0:" << defaultSchedule->DefaultDispatchAiv0Count()
                           << ",aiv:" << defaultSchedule->PhysicalAivNum());

    HcclRootInfo rootInfo{};
    const HcclResult rootResult = rankId == 0 ? HcclGetRootInfo(&rootInfo) : HCCL_SUCCESS;
    if (rootResult != HCCL_SUCCESS) {
        PTO_HOST_LOG_ERROR("MegaMoE", "rank=" << rankId << " HcclGetRootInfo failed ret=" << rootResult);
        CommMpiAbort("HcclGetRootInfo failed");
    }
    CommMpiBcast(rootInfo);
    CommMpiBarrier();

    const bool ok = RunOneRank(rankId, worldSize, effectiveAicoreNum, caseDir, rootInfo, singleHost, options);

    CommMpiBarrier();
    return ok ? 0 : 1;
}

int RunDistributed(int argc, char** argv, const RunOptions& options)
{
    const int rankId = CommMpiRank();
    const int worldSize = CommMpiSize();
    int firstDevice = 0;
    if (!ParseFirstDevice(argc, argv, worldSize, firstDevice)) {
        CommMpiAbort("invalid device mapping");
    }
    const auto& transportOptions = options.transport;
    int deviceId = 0;
    bool singleHost = false;
    try {
        deviceId = static_cast<int>(MegaMoeDeviceForRank(transportOptions, rankId, worldSize, firstDevice));
        if (!ValidateTransportLaunch(options, rankId, worldSize, singleHost)) {
            CommMpiAbort("inconsistent transport options");
        }
    } catch (const std::exception& error) {
        PTO_HOST_LOG_ERROR("MegaMoE", "rank=" << rankId << " transport topology: " << error.what());
        CommMpiAbort("invalid transport topology");
    }
    // MPI must initialize under the normal CANN environment. Select the
    // MegaMoE AICPU package after MPI_Init but before ACL/RT device initialization.
    try {
        MegaMoeAicpuLauncher::PrepareRuntimeEnvironment();
    } catch (const std::exception& ex) {
        PTO_HOST_LOG_ERROR("MegaMoE", "MegaMoE AICPU preload: " << ex.what());
        CommMpiAbort("AICPU preload failed");
    }

    if (transportOptions.urma) {
        PTO_HOST_LOG_INFO(
            "MegaMoE", "rank=" << rankId << " transport=URMA server="
                               << rankId / MegaMoeRanksPerServer(transportOptions, worldSize)
                               << " physical_device=" << deviceId
                               << " device_map=" << (transportOptions.localDeviceMapping ? "server-local" : "global"));
    }
    const char* caseDirEnv = std::getenv("DISPATCH_MEGA_COMBINE_CASE_DIR");
    const std::string caseDir = caseDirEnv == nullptr ? "../out" : caseDirEnv;

    if (rankId == 0 && !transportOptions.localDeviceMapping) {
        PTO_HOST_LOG_INFO(
            "MegaMoE", "rank/device mapping: ranks=[0," << worldSize << ") physical_devices=[" << firstDevice << ","
                                                        << firstDevice + worldSize << ")");
    }

    const aclError aclInitResult = aclInit(nullptr);
    if (aclInitResult != ACL_SUCCESS) {
        PTO_HOST_LOG_ERROR("MegaMoE", "rank=" << rankId << " aclInit failed ret=" << aclInitResult);
        CommMpiAbort("aclInit failed");
    }
    const aclError aclSetRet = aclrtSetDevice(deviceId);
    if (aclSetRet != ACL_SUCCESS) {
        PTO_HOST_LOG_ERROR(
            "MegaMoE", "rank=" << rankId << " aclrtSetDevice failed device=" << deviceId << " ret=" << aclSetRet);
        CommMpiAbort("aclrtSetDevice failed");
    }

    const int result = RunOnDevice(rankId, worldSize, deviceId, caseDir, singleHost, options);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return result;
}

} // namespace

int main(int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--check-transport") == 0) {
            try {
                (void)LoadRunOptions();
                PTO_HOST_LOG_INFO("MegaMoE", "transport options valid");
                return 0;
            } catch (const std::exception& ex) {
                PTO_HOST_LOG_ERROR("MegaMoE", "MegaMoE option error: " << ex.what());
                return 2;
            }
        }
    }
    if (!CommMpiInit(&argc, &argv)) {
        PTO_HOST_LOG_ERROR("MegaMoE", "MPI_Init failed");
        return 1;
    }

    try {
        const int result = RunDistributed(argc, argv, LoadRunOptions());
        CommMpiFinalize();
        return result;
    } catch (const std::exception& ex) {
        CommMpiAbort(ex.what());
    }
}
