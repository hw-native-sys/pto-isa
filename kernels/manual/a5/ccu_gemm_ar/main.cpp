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
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "acl/acl.h"
#include "hccl/hccl.h"
#if defined(PTO_CCU_INSTRUCTION_FUSION)
#include "inline_aiv_kernel.ccu.hpp"
#else
#include "aiv_kernel.hpp"
#endif

#include "ccu_group_table.hpp"
#include "comm_mpi.h"
#include "config.h"
#include "ccu_gemm_ar.hpp"
#include "verify_output.hpp"

namespace {

using namespace pto::comm::ccu;
using ccu_gemm_ar::ComputeArgs;
using ccu_gemm_ar::GroupSpan;
using ccu_gemm_ar::kMaxGroups;
using ccu_gemm_ar::kMaxRanks;
using ccu_gemm_ar::kReadyStride;
using ccu_gemm_ar::ProgressArgs;

#if defined(PTO_CCU_INSTRUCTION_FUSION)
constexpr auto kGemmCcuKernel = pto_ccu_generated::target_ccu_gemm_ar_aiv::source_inline_aiv_kernel::gemm_ar_inline_aiv;
constexpr auto kLaunchGemmArAiv = LaunchGemmArInlineAiv;
constexpr auto kCcuMode = "inline-ccu";
#else
constexpr auto kGemmCcuKernel = pto_ccu_generated::gemm_ar_aiv;
constexpr auto kLaunchGemmArAiv = LaunchGemmArAiv;
constexpr auto kCcuMode = "explicit-ccu";
#endif

constexpr int kWarmup = 5;
constexpr int kComputeOnly = 5;
constexpr int kMeasure = 10;
constexpr uint32_t kTimeoutMs = 60000;
constexpr int kAclRepeatInit = 100002;

struct RankShare {
    uint64_t partial{};
    uint64_t output{};
    uint64_t scratch{};
    uint64_t token{};
};

using PeerValues = std::array<uint64_t, kMaxRanks>;
using GemmCcuKernel = decltype(kGemmCcuKernel);
using FusionMission = GemmCcuKernel::Registered::MissionType<0>;

struct GroupPlan {
    ccu_gemm_ar::CcuGroupGeometry geometry{};
    ccu_gemm_ar::CcuGroupTileMap map{};

    uint64_t PackedBytes() const { return uint64_t{geometry.packedTiles} * G_TILE_BYTES; }
};

bool Check(int code, const char* action)
{
    if (code != 0) {
        std::fprintf(stderr, "[CCU_GEMM_AR] rank=%d %s failed (%d)\n", CommMpiRank(), action, code);
    }
    return code == 0;
}

bool UploadDevice(uint64_t dst, const void* src, uint64_t bytes, const char* label)
{
    return Check(aclrtMemcpy(reinterpret_cast<void*>(dst), bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), label);
}

int FailMpi()
{
    CommMpiFinalize();
    return 1;
}

bool AllRanksOk(bool local, uint32_t ranks)
{
    int result = local ? 1 : 0;
    int results[kMaxRanks]{};
    if (CommMpiAllgather(&result, sizeof(result), results, sizeof(result)) != 0) {
        return false;
    }
    return std::all_of(results, results + ranks, [](int success) { return success != 0; });
}

bool BuildGroupPlan(uint32_t ranks, uint32_t groupTiles, GroupPlan& plan)
{
    plan = {};
    auto& geo = plan.geometry;
    const uint32_t groupLimit = groupTiles == 0 ? std::min(G_NUM_GROUPS, kMaxGroups) : kMaxGroups;
    uint32_t cursor = 0;
    while (cursor < G_NUM_TILES && geo.numGroups < groupLimit) {
        const uint32_t group = geo.numGroups;
        const uint32_t take =
            std::min(groupTiles == 0 ? CcuGgSegmentSizeTiles(group) : groupTiles, G_NUM_TILES - cursor);
        const uint32_t shards = CeilDiv(take, ranks);
        geo.tilesInGroup[group] = take;
        geo.shardTiles[group] = shards;
        geo.packedStart[group] = geo.packedTiles;
        for (uint32_t tile = 0; tile < take; ++tile) {
            plan.map.groupOfLinear[cursor + tile] = group;
            plan.map.packedOfLinear[cursor + tile] = geo.packedTiles + tile;
        }
        cursor += take;
        geo.packedTiles += ranks * shards;
        ++geo.numGroups;
    }
    return cursor == G_NUM_TILES;
}

bool ReadOptions(int argc, char** argv, uint32_t& groupTiles, uint32_t& aicBlocks)
{
    constexpr std::string_view groupOption = "--reuse-group-tiles=";
    constexpr std::string_view aicOption = "--aic=";
    for (int i = 1; i < argc; ++i) {
        const std::string_view option(argv[i]);
        uint32_t* target = nullptr;
        uint32_t limit = 0;
        const char* value = argv[i];
        if (option.substr(0, groupOption.size()) == groupOption) {
            target = &groupTiles;
            limit = G_NUM_TILES;
            value += groupOption.size();
        } else if (option.substr(0, aicOption.size()) == aicOption) {
            target = &aicBlocks;
            limit = COMPUTE_BLOCK_NUM;
            value += aicOption.size();
        } else {
            return false;
        }
        char* end = nullptr;
        const auto parsed = std::strtoul(value, &end, 10);
        if (end == value || *end != '\0' || parsed == 0 || parsed > limit) {
            return false;
        }
        *target = static_cast<uint32_t>(parsed);
    }
    return true;
}

bool PublishGroupPlan(
    const GroupPlan& plan, const FusionMission& mission, uint64_t bufferCapacityBytes, uint64_t groupMap,
    ProgressArgs& args)
{
    const auto& geo = plan.geometry;
    if (geo.numGroups == 0 || geo.numGroups > kMaxGroups || plan.PackedBytes() > bufferCapacityBytes) {
        return false;
    }
    args.groups = geo.numGroups;
    uint64_t maxBytes = 0;
    for (uint32_t group = 0; group < args.groups; ++group) {
        args.spans[group] = GroupSpan{geo.tilesInGroup[group], geo.shardTiles[group], geo.packedStart[group]};
        maxBytes = std::max(maxBytes, uint64_t{geo.shardTiles[group]} * G_TILE_BYTES);
    }
    if (!UploadDevice(groupMap, &plan.map, sizeof(plan.map), "upload group map")) {
        return false;
    }
    if (args.self == 0) {
        std::fprintf(
            stderr, "[CCU_GEMM_AR] published groups=%u maxBytes=%llu capacity=%llu\n", args.groups,
            static_cast<unsigned long long>(maxBytes), static_cast<unsigned long long>(mission.PayloadCapacity()));
    }
    return true;
}

std::string InputPrefix(uint32_t ranks)
{
    const char* dir = std::getenv("GEMM_AR_DIR");
    const std::string root = (dir != nullptr && dir[0] != '\0') ? dir : PTO_CCU_GEMM_AR_CASE_DIR;
    return root + "/input/M" + std::to_string(G_ORIG_M) + "_K" + std::to_string(G_K) + "_N" + std::to_string(G_ORIG_N) +
           "_R" + std::to_string(ranks);
}

bool LoadInputs(uint32_t self, const std::string& prefix, std::vector<uint16_t>& a, std::vector<uint16_t>& b)
{
    const size_t aCount = static_cast<size_t>(G_M) * G_K;
    const size_t bCount = static_cast<size_t>(G_N) * G_K;
    a.resize(aCount);
    b.resize(bCount);
    std::ifstream aFile(prefix + "_A.bin", std::ios::binary);
    std::ifstream bFile(prefix + "_B.bin", std::ios::binary);
    if (!aFile || !bFile) {
        std::fprintf(stderr, "[CCU_GEMM_AR] rank=%u missing %s\n", self, prefix.c_str());
        return false;
    }
    aFile.seekg(static_cast<std::streamoff>(static_cast<size_t>(self) * aCount * sizeof(uint16_t)));
    aFile.read(reinterpret_cast<char*>(a.data()), static_cast<std::streamsize>(a.size() * sizeof(uint16_t)));
    bFile.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(b.size() * sizeof(uint16_t)));
    return static_cast<bool>(aFile) && static_cast<bool>(bFile);
}

bool LoadGolden(const std::string& prefix, std::vector<float>& golden)
{
    const std::string path = prefix + "_golden.bin";
    golden.resize(static_cast<size_t>(G_M) * G_N);
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::fprintf(stderr, "[CCU_GEMM_AR] missing %s\n", path.c_str());
        return false;
    }
    file.read(reinterpret_cast<char*>(golden.data()), static_cast<std::streamsize>(golden.size() * sizeof(float)));
    return static_cast<bool>(file);
}

bool Verify(uint32_t self, const ProgressArgs& args, const ccu_gemm_ar::CcuGroupGeometry& geo, const float* golden)
{
    std::vector<uint16_t> packed(static_cast<size_t>(geo.packedTiles) * G_BASE_M * G_BASE_N);
    if (aclrtMemcpy(
            packed.data(), packed.size() * sizeof(uint16_t), reinterpret_cast<void*>(args.output[self]),
            packed.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
        return false;
    }
    ccu_gemm_ar::OutputCheck check;
    for (uint32_t linear = 0; linear < G_NUM_TILES; ++linear) {
        uint32_t mi = 0;
        uint32_t ni = 0;
        CcuGgSwizzleTileIndex(linear, mi, ni);
        uint32_t group = 0;
        uint32_t cursor = 0;
        for (; group < geo.numGroups; ++group) {
            if (linear < cursor + geo.tilesInGroup[group]) {
                break;
            }
            cursor += geo.tilesInGroup[group];
        }
        const uint32_t packedTile = geo.packedStart[group] + (linear - cursor);
        for (uint32_t r = 0; r < G_BASE_M && mi * G_BASE_M + r < G_ORIG_M; ++r) {
            for (uint32_t c = 0; c < G_BASE_N && ni * G_BASE_N + c < G_ORIG_N; ++c) {
                const size_t src = (static_cast<size_t>(packedTile) * G_BASE_M + r) * G_BASE_N + c;
                const size_t dst =
                    (static_cast<size_t>(mi) * G_BASE_M + r) * G_N + (static_cast<size_t>(ni) * G_BASE_N + c);
                check.Add(packed[src], golden[dst]);
            }
        }
    }
    const bool pass = check.errors == 0;
    std::fprintf(
        stderr, "[CCU_GEMM_AR] rank=%u %s maxDiff=%g err=%zu\n", self, pass ? "PASS" : "FAIL", check.maxDiff,
        check.errors);
    return pass;
}

enum class BenchMode { ComputeOnly, Sequential, Pipelined };
using BenchClock = std::chrono::steady_clock;

struct BenchSample {
    double total{};
    double compute{};
    double comm{};
};

struct CubeEvents {
    aclrtEvent start{};
    aclrtEvent end{};

    ~CubeEvents()
    {
        for (aclrtEvent ev : {start, end}) {
            if (ev != nullptr) {
                aclrtDestroyEvent(ev);
            }
        }
    }
};

double ElapsedUs(BenchClock::time_point start, BenchClock::time_point end)
{
    return std::chrono::duration<double, std::micro>(end - start).count();
}

bool ClearDevice(uint64_t addr, uint64_t bytes, const char* label)
{
    return Check(aclrtMemset(reinterpret_cast<void*>(addr), bytes, 0, bytes), label);
}

bool LaunchTimedCube(
    aclrtStream cube, const ComputeArgs& compute, const CubeEvents* events, bool recordCube,
    BenchClock::time_point& startTime)
{
    startTime = BenchClock::now();
    bool ok = !recordCube || Check(aclrtRecordEvent(events->start, cube), "record Cube start");
    LaunchGemmArCube(cube, compute);
    return (!recordCube || Check(aclrtRecordEvent(events->end, cube), "record Cube end")) && ok;
}

bool PrepareRunOnce(
    const ProgressArgs& args, const ComputeArgs& compute, uint64_t deviceArgs, uint64_t packedBytes,
    FusionMission& mission, const FusionMission::LaunchArgs& launchArgs, aclrtStream cube, bool communicate,
    bool earlyCube, const CubeEvents* events, bool recordCube, BenchClock::time_point& startTime)
{
    const uint64_t readyBytes = uint64_t{args.groups} * kReadyStride * sizeof(int32_t);
    bool ok = ClearDevice(args.ready, readyBytes, "clear groupDone") &&
              (earlyCube || (ClearDevice(args.partial[args.self], packedBytes, "clear partial") &&
                             (!communicate || ClearDevice(args.output[args.self], packedBytes, "clear output"))));
    const bool cubeSubmitted = earlyCube && ok;
    if (cubeSubmitted) {
        ok = LaunchTimedCube(cube, compute, events, recordCube, startTime);
    }
    if (ok && communicate) {
        const auto rc = mission.HasCachedLaunch() ? RelaunchCcu(mission, args.groups) : LaunchCcu(mission, launchArgs);
        ok = Check(rc, "launch CCU") && UploadDevice(deviceArgs, &args, sizeof(args), "upload args");
    }
    if (AllRanksOk(ok, args.ranks)) {
        return true;
    }
    if (cubeSubmitted) {
        (void)Check(aclrtSynchronizeStreamWithTimeout(cube, kTimeoutMs), "drain early Cube");
    }
    return false;
}

bool RunOnce(
    const ProgressArgs& args, const ComputeArgs& compute, uint64_t deviceArgs, uint64_t packedBytes,
    FusionMission& mission, FusionMission::LaunchArgs launchArgs, aclrtStream cube, aclrtStream aiv,
    BenchMode mode = BenchMode::Pipelined, BenchSample* sample = nullptr, const CubeEvents* events = nullptr)
{
    const bool communicate = mode != BenchMode::ComputeOnly;
    const bool overlap = mode == BenchMode::Pipelined;
    const bool recordCube = overlap && sample != nullptr;
    const bool earlyCube =
        overlap && communicate && mission.HasCachedLaunch() && detail::EnvFlagEnabled("PTO_CCU_GEMM_AR_EARLY_CUBE");
    launchArgs.workItemCount = args.groups;
    BenchClock::time_point t0{};
    if (!PrepareRunOnce(
            args, compute, deviceArgs, packedBytes, mission, launchArgs, cube, communicate, earlyCube, events,
            recordCube, t0)) {
        return false;
    }
    bool ok = earlyCube || LaunchTimedCube(cube, compute, events, recordCube, t0);
    ok = (overlap || Check(aclrtSynchronizeStreamWithTimeout(cube, kTimeoutMs), "sync Cube")) && ok;
    const auto computeDone = BenchClock::now();
    if (communicate) {
        kLaunchGemmArAiv(aiv, deviceArgs, mission.Context());
        const bool aivDone = Check(aclrtSynchronizeStreamWithTimeout(aiv, kTimeoutMs), "sync AIV");
        ok = aivDone && Check(mission.Synchronize(kTimeoutMs), "sync CCU") && ok;
    }
    if (overlap) {
        ok = Check(aclrtSynchronizeStreamWithTimeout(cube, kTimeoutMs), "sync Cube") && ok;
    }
    const auto done = BenchClock::now();
    if (sample != nullptr && ok) {
        sample->total = ElapsedUs(t0, done);
        sample->compute = mode == BenchMode::ComputeOnly ? sample->total : ElapsedUs(t0, computeDone);
        sample->comm = mode == BenchMode::Sequential ? ElapsedUs(computeDone, done) : 0.0;
        if (recordCube) {
            float cubeMs = 0;
            ok = Check(aclrtEventElapsedTime(&cubeMs, events->start, events->end), "measure Cube");
            sample->compute = cubeMs * 1000.0;
            sample->comm = sample->total;
        }
    }
    return AllRanksOk(ok, args.ranks);
}

bool ReportBenchmark(const char* name, const std::vector<BenchSample>& samples, const ProgressArgs& args)
{
    const uint32_t ranks = args.ranks;
    const size_t iters = samples.size();
    const int sampleBytes = static_cast<int>(iters * sizeof(BenchSample));
    std::vector<BenchSample> all(iters * ranks);
    if (CommMpiAllgather(samples.data(), sampleBytes, all.data(), sampleBytes) != 0) {
        return false;
    }
    if (args.self != 0) {
        return true;
    }

    const bool printSamples = std::getenv("PTO_CCU_GEMM_AR_PRINT_SAMPLES") != nullptr;
    BenchSample sum{};
    for (size_t iter = 0; iter < iters; ++iter) {
        auto slowest = all[iter];
        for (uint32_t rank = 1; rank < ranks; ++rank) {
            const auto& current = all[rank * iters + iter];
            if (current.total > slowest.total) {
                slowest = current;
            }
        }
        if (printSamples) {
            std::printf(
                "[BENCH_SAMPLE] mode=%s iter=%zu total=%.3f compute=%.3f comm=%.3f\n", name, iter, slowest.total,
                slowest.compute, slowest.comm);
        }
        sum.total += slowest.total;
        sum.compute += slowest.compute;
        sum.comm += slowest.comm;
    }
    std::printf(
        "[BENCH_SUMMARY] mode=%s n=%zu total=%.3f compute=%.3f comm=%.3f groups=%u\n", name, iters, sum.total / iters,
        sum.compute / iters, sum.comm / iters, args.groups);
    return true;
}

bool RunBenchmarks(
    ProgressArgs& args, const ComputeArgs& compute, uint64_t deviceArgs, const GroupPlan& pipelinedPlan,
    uint64_t bufferCapacityBytes, FusionMission& mission, const FusionMission::LaunchArgs& launchArgs, aclrtStream cube,
    aclrtStream aiv, const float* golden)
{
    GroupPlan sequentialPlan{};
    if (!AllRanksOk(BuildGroupPlan(args.ranks, G_NUM_TILES, sequentialPlan), args.ranks)) {
        return false;
    }
    CubeEvents events;
    if (!AllRanksOk(
            Check(aclrtCreateEvent(&events.start), "create Cube start event") &&
                Check(aclrtCreateEvent(&events.end), "create Cube end event"),
            args.ranks)) {
        return false;
    }
    for (const auto mode : {BenchMode::ComputeOnly, BenchMode::Sequential, BenchMode::Pipelined}) {
        const auto& plan = mode == BenchMode::Sequential ? sequentialPlan : pipelinedPlan;
        const uint64_t packedBytes = plan.PackedBytes();
        if (!AllRanksOk(PublishGroupPlan(plan, mission, bufferCapacityBytes, compute.groupMap, args), args.ranks)) {
            return false;
        }
        for (int iter = 0; iter < kWarmup; ++iter) {
            if (!RunOnce(args, compute, deviceArgs, packedBytes, mission, launchArgs, cube, aiv, mode)) {
                return false;
            }
        }
        const int iters = mode == BenchMode::ComputeOnly ? kComputeOnly : kMeasure;
        std::vector<BenchSample> samples(iters);
        for (auto& sample : samples) {
            if (!RunOnce(
                    args, compute, deviceArgs, packedBytes, mission, launchArgs, cube, aiv, mode, &sample, &events)) {
                return false;
            }
        }
        const char* name = mode == BenchMode::ComputeOnly ? "compute-only" :
                           mode == BenchMode::Sequential  ? "sequential" :
                                                            "pipelined";
        if (!AllRanksOk(ReportBenchmark(name, samples, args), args.ranks)) {
            return false;
        }
        if (mode != BenchMode::ComputeOnly && !AllRanksOk(Verify(args.self, args, plan.geometry, golden), args.ranks)) {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    if (!CommMpiInit(&argc, &argv)) {
        return 1;
    }
    const auto ranks = static_cast<uint32_t>(CommMpiSize());
    const auto self = static_cast<uint32_t>(CommMpiRank());
    if (ranks == 0 || ranks > kMaxRanks) {
        std::fprintf(stderr, "[CCU_GEMM_AR] rank count %u exceeds the supported range 1..%u\n", ranks, kMaxRanks);
        return FailMpi();
    }
    const aclError initRc = aclInit(nullptr);
    if (initRc != ACL_SUCCESS && static_cast<int>(initRc) != kAclRepeatInit) {
        return FailMpi();
    }
    const int device = static_cast<int>(self);
    if (aclrtSetDevice(device) != ACL_SUCCESS) {
        std::fprintf(stderr, "[CCU_GEMM_AR] rank=%u aclrtSetDevice(%d) failed\n", self, device);
        return FailMpi();
    }

    uint32_t reuseGroupTiles = 0;
    uint32_t aicBlocks = COMPUTE_BLOCK_NUM;
    GroupPlan plan{}, reusePlan{};
    if (!AllRanksOk(
            ReadOptions(argc, argv, reuseGroupTiles, aicBlocks) && BuildGroupPlan(ranks, 0, plan) &&
                (reuseGroupTiles == 0 || BuildGroupPlan(ranks, reuseGroupTiles, reusePlan)),
            ranks)) {
        if (self == 0) {
            std::fprintf(stderr, "Invalid arguments. Usage: ccu_gemm_ar [--aic=N] [--reuse-group-tiles=N]\n");
        }
        aclrtResetDevice(device);
        aclFinalize();
        CommMpiFinalize();
        return 1;
    }
    if (self == 0) {
        std::printf("ccu_gemm_ar M=%u K=%u N=%u groups=", G_ORIG_M, G_K, G_ORIG_N);
        for (uint32_t i = 0; i < plan.geometry.numGroups; ++i) {
            std::printf("%s%u", i == 0 ? "" : ",", plan.geometry.tilesInGroup[i]);
        }
        std::printf(" ranks=%u aic=%u mode=%s aiv-parameters\n", ranks, aicBlocks, kCcuMode);
    }

    ProgressArgs args{};
    args.self = self;
    args.ranks = ranks;

    auto ccuDevice = std::make_unique<CcuDevice>();
    HcclRootInfo rootInfo{};
    const bool rootReady = self != 0 || Check(HcclGetRootInfo(&rootInfo), "HcclGetRootInfo");
    if (!AllRanksOk(rootReady, ranks)) {
        return FailMpi();
    }
    CommMpiBcast(&rootInfo, HCCL_ROOT_INFO_BYTES, COMM_MPI_CHAR, 0);
    if (!AllRanksOk(ccuDevice->InitComm(ranks, rootInfo, self), ranks)) {
        return FailMpi();
    }

    // Each group can add up to ranks - 1 padding tiles. Use the same
    // packed offset space for partial, scratch, and output across plans.
    const uint64_t bufferCapacityBytes = (uint64_t{G_NUM_TILES} + uint64_t{ranks - 1} * kMaxGroups) * G_TILE_BYTES;
    // Keep the output one tile past its registered base so tests exercise
    // distinct input and output offsets with the same kernel registration.
    const uint64_t outputShiftBytes = G_TILE_BYTES;
    const uint64_t maxPayloadBytes = uint64_t{CeilDiv(G_NUM_TILES, ranks)} * G_TILE_BYTES;
    const char* parameterSource = std::getenv("PTO_CCU_GEMM_AR_USE_XN");
    const bool useMappedXN = parameterSource != nullptr && std::strcmp(parameterSource, "1") == 0;
    CcuRegisterArgs registration;
    registration.maxRequests = kMaxGroups;
    registration.maxPayloadBytes = maxPayloadBytes;
    registration.useMappedXN = useMappedXN;
    auto registered = RegisterCcu(*ccuDevice, kGemmCcuKernel, registration);
    if (!AllRanksOk(registered.has_value(), ranks)) {
        return FailMpi();
    }
    FusionMission& mission = registered->Mission();
    const bool msHandoff = mission.UsesMsHandoff();
    const uint64_t blockBytes = bufferCapacityBytes * (msHandoff ? 2 : 3) + outputShiftBytes;
    RankShare local{};
    uint64_t payload = 0;
    uint64_t groupMap = 0;
    uint64_t deviceArgs = 0;
    aclrtStream cube{};
    aclrtStream aiv{};
    bool allocated = ccuDevice->Alloc(blockBytes, payload);
    if (allocated) {
        local.partial = payload;
        local.output = payload + bufferCapacityBytes;
        if (!msHandoff) {
            local.scratch = payload + bufferCapacityBytes * 2 + outputShiftBytes;
        }
        allocated = ccuDevice->MemToken(payload, blockBytes, local.token);
    }
    allocated = allocated && ccuDevice->Alloc(uint64_t{kMaxGroups} * kReadyStride * sizeof(int32_t), args.ready) &&
                ccuDevice->Alloc(sizeof(plan.map), groupMap) && ccuDevice->Alloc(sizeof(args), deviceArgs) &&
                ccuDevice->CreateStream(cube) && ccuDevice->CreateStream(aiv);
    uint64_t lhs = 0;
    uint64_t rhs = 0;
    allocated = allocated && ccuDevice->Alloc(uint64_t{G_M} * G_K * sizeof(uint16_t), lhs) &&
                ccuDevice->Alloc(uint64_t{G_N} * G_K * sizeof(uint16_t), rhs);
    if (!AllRanksOk(allocated, ranks)) {
        return FailMpi();
    }
    RankShare peers[kMaxRanks]{};
    if (CommMpiAllgather(&local, sizeof(local), peers, sizeof(local)) != 0) {
        return FailMpi();
    }
    PeerValues peerPartial{}, peerScratch{}, peerOutput{}, peerToken{};
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        peerPartial[rank] = peers[rank].partial;
        peerScratch[rank] = peers[rank].scratch;
        peerOutput[rank] = peers[rank].output;
        peerToken[rank] = peers[rank].token;
        args.partial[rank] = peerPartial[rank];
        args.output[rank] = peerOutput[rank] + outputShiftBytes;
    }

    std::vector<uint16_t> hostA;
    std::vector<uint16_t> hostB;
    std::vector<float> golden;
    const auto inputPrefix = InputPrefix(ranks);
    if (!AllRanksOk(LoadInputs(self, inputPrefix, hostA, hostB) && LoadGolden(inputPrefix, golden), ranks)) {
        return FailMpi();
    }
    ComputeArgs compute{args.partial[self], lhs, rhs, args.ready, groupMap, aicBlocks, G_K};

    const FusionMission::LaunchArgs launchArgs{
        {peerPartial.data(), msHandoff ? nullptr : peerScratch.data(), peerOutput.data()},
        peerToken.data(),
        bufferCapacityBytes,
        bufferCapacityBytes + outputShiftBytes,
        msHandoff ? 0 : bufferCapacityBytes,
        0};
    if (!AllRanksOk(
            UploadDevice(compute.lhs, hostA.data(), hostA.size() * sizeof(uint16_t), "upload A") &&
                UploadDevice(compute.rhs, hostB.data(), hostB.size() * sizeof(uint16_t), "upload B"),
            ranks)) {
        return FailMpi();
    }

    bool ok = RunBenchmarks(
        args, compute, deviceArgs, plan, bufferCapacityBytes, mission, launchArgs, cube, aiv, golden.data());
    if (ok && reuseGroupTiles != 0) {
        ok = AllRanksOk(PublishGroupPlan(reusePlan, mission, bufferCapacityBytes, groupMap, args), ranks);
        if (ok) {
            ok = RunOnce(args, compute, deviceArgs, reusePlan.PackedBytes(), mission, launchArgs, cube, aiv);
            ok = AllRanksOk(ok && Verify(self, args, reusePlan.geometry, golden.data()), ranks);
        }
        if (self == 0) {
            std::fprintf(stderr, "[CCU_GEMM_AR] reuse registered mission %s\n", ok ? "PASS" : "FAIL");
        }
    }

    registered.reset();
    ccuDevice.reset();
    aclrtResetDevice(device);
    aclFinalize();
    CommMpiFinalize();
    return ok ? 0 : 1;
}
