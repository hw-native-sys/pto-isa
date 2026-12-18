/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "common/contract.hpp"
#include "host/runner.hpp"
#include "host/perf.hpp"
#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

extern "C" void LaunchPtoDispatchIssue(DispatchIssueArgs a, void* stream);
extern "C" void LaunchPtoDispatchEpilogue(DispatchEpilogueArgs a, void* stream);

static uint32_t TokensForRank(uint32_t capacity, uint32_t rank) { return capacity > rank ? capacity - rank : 1U; }
static TilingPackage BuildDirectTiling(uint32_t cap, uint32_t rank, uint32_t h, uint64_t aAlloc, uint32_t k)
{
    const uint32_t m = TokensForRank(cap, rank);
    TilingPackage t{};
    const uint32_t scales = (h / 128U) * 4U;
    const uint32_t kAlign = static_cast<uint32_t>((k * 4U + 31U) & ~31U);
    const uint32_t metaSlot = static_cast<uint32_t>(Align512(uint64_t((scales + 31U) & ~31U) + 2U * kAlign + 32U));
    const uint32_t perSlot = h + metaSlot;
    t.window = BuildDispatchWindow(cap, perSlot, metaSlot);
    auto& d = t.issue.moeEpDispatchInfo;
    d.cfg = {rank, m, h, k, cap};
    d.window.cntWinStateOffset = t.window.cntState;
    d.window.slotWinStateOffset = t.window.slotState;
    d.window.payloadWinStateOffset = t.window.payloadState;
    d.window.winDataOffset = t.window.winData;
    d.window.payloadStashWinOffset = t.window.payloadStash;
    static_assert(Align512(kRanks * sizeof(int32_t)) == DISPATCH_ROW_BYTES);
    constexpr uint64_t sendRank = DISPATCH_ROW_BYTES;
    const uint64_t coreCountRows = kAivs * sendRank;
    const uint64_t sendExpert = Align512(EXPERTS * sizeof(int32_t));
    t.workspaceBytes = coreCountRows + sendRank + sendExpert;
    d.totalWinSizeEp = t.window.total;
    d.scalesBytes = scales;
    d.perSlotBytes = perSlot;
    d.metaSlotBytes = metaSlot;
    // Metadata batch size is bounded by 32, local core token count and
    // 65,535B per MTE2 batch. Two 16KiB banks can hold 2x32x512.
    const uint32_t coreTokens = (m + kAivs - 1U) / kAivs;
    d.metaBatch = std::max(1U, std::min(32U, std::min(coreTokens, 65535U / metaSlot)));
    d.localPack.packedOffset = t.window.packedOffset;
    d.localPack.packedBytes = t.window.packedBytes;
    t.epilogueWorkspaceBytes = Align512(kAivs * EXPERTS * sizeof(int32_t));
    auto& e = t.epi.moeEpDispatchEpilogueInfo;
    e.cfg = {rank, m, h, k, cap, scales, perSlot};
    e.totalUbSize = 256ULL * 1024ULL;
    e.winDataOffset = t.window.winData;
    e.slotWinStateOffset = t.window.slotState;
    t.tail = MakeOutputTail(aAlloc, m, k, kRanks);
    e.metadataRankOffsetsOffset = t.tail.rankOffsets;
    e.localRecvIndexOffset = t.tail.localIndex;
    e.slotEndsOffset = t.tail.slotEnds;
    e.slotRowIdsOffset = t.tail.slotRowIds;
    e.outputCapacity = aAlloc;
    return t;
}

uint32_t U32(const std::string& s)
{
    size_t parsed = 0;
    const auto v = std::stoull(s, &parsed);
    if (parsed != s.size() || v > UINT32_MAX)
        throw std::runtime_error("invalid unsigned argument: " + s);
    return static_cast<uint32_t>(v);
}
Args Parse(int argc, char** argv)
{
    Args a{};
    if (argc < 2 || std::string(argv[1]) != "--run")
        throw std::runtime_error("require --run");
    for (int i = 2; i < argc; i += 2) {
        if (i + 1 >= argc)
            throw std::runtime_error("missing option value");
        const std::string opt = argv[i], val = argv[i + 1];
        if (opt == "--m")
            a.m = U32(val);
        else if (opt == "--hidden")
            a.h = U32(val);
        else if (opt == "--topk")
            a.k = U32(val);
        else if (opt == "--mode") {
            if (val != "all" && val != "dispatch")
                throw std::runtime_error("mode must be all or dispatch");
            a.dispatchOnly = val == "dispatch";
        } else if (opt == "--first-device") {
            const uint32_t first = U32(val);
            if (first > INT32_MAX - (kRanks - 1U))
                throw std::runtime_error("invalid first device");
            a.firstDevice = static_cast<int>(first);
        } else
            throw std::runtime_error("unknown argument: " + opt);
    }
    if (a.m == 0U || a.m > MAX_TOKENS || a.h == 0U || a.h > 8192U || a.h % 128U || a.k != TOP_K)
        throw std::runtime_error("Dispatch requires EP8, M1..16384, H a multiple of 128 up to 8192, K6");
    if (!a.dispatchOnly && a.h != HIDDEN)
        throw std::runtime_error("Combine requires hidden size 7168");
    a.outputDir = std::filesystem::path("build/actual") / (a.dispatchOnly ? "dispatch" : "all");
    return a;
}
Fixture ReadFixture(const std::filesystem::path& dir)
{
    std::ifstream stream(dir / "host_manifest.txt");
    if (!stream)
        throw std::runtime_error("missing validated host_manifest.txt");
    std::string marker, line;
    Fixture f{};
    if (!(stream >> marker >> f.ep >> f.capacity >> f.hidden >> f.topK >> f.experts) ||
        marker != "PTO_EP_DISPATCH_FP8_V1" || f.ep != kRanks || f.capacity == 0U || f.capacity > MAX_TOKENS ||
        f.topK != TOP_K || f.experts != EXPERTS)
        throw std::runtime_error("invalid input fixture manifest header");
    if (!(stream >> line) || line != "tokens")
        throw std::runtime_error("missing tokens");
    for (auto& v : f.tokens)
        if (!(stream >> v))
            throw std::runtime_error("missing token count");
    if (!(stream >> line) || line != "expanded")
        throw std::runtime_error("missing expanded");
    for (auto& v : f.expanded)
        if (!(stream >> v))
            throw std::runtime_error("missing expanded count");
    if (stream >> line)
        throw std::runtime_error("unexpected trailing manifest fields");
    for (uint32_t r = 0; r < kRanks; ++r)
        if (f.tokens[r] != TokensForRank(f.capacity, r))
            throw std::runtime_error("rank fixture shape inconsistent");
    return f;
}
std::vector<uint8_t> ReadBytes(const std::filesystem::path& p, size_t expected)
{
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f)
        throw std::runtime_error("cannot open input " + p.string());
    const auto sz = f.tellg();
    if (sz < 0 || static_cast<uint64_t>(sz) != expected)
        throw std::runtime_error("input size mismatch: " + p.string());
    f.seekg(0);
    std::vector<uint8_t> bytes(expected);
    if (expected > 0 && !f.read(reinterpret_cast<char*>(bytes.data()), expected))
        throw std::runtime_error("input truncated: " + p.string());
    return bytes;
}
template <typename Index>
static std::vector<int32_t> LoadTopkIds(const std::filesystem::path& path, size_t count)
{
    auto ids = LoadArray<Index>(path, count);
    for (const auto id : ids) {
        if (id < 0 || id >= static_cast<int32_t>(EXPERTS))
            throw std::runtime_error("TopK expert ID out of range");
    }
    if constexpr (std::is_same_v<Index, int32_t>) {
        return ids;
    } else {
        return {ids.begin(), ids.end()};
    }
}
static std::vector<int32_t> ReadTopkIds(const std::filesystem::path& path, uint32_t rows, uint32_t k)
{
    const size_t count = size_t(rows) * k;
    // Validate the original IDs before converting to the kernel's INT32 format.
    return std::filesystem::file_size(path) == count * sizeof(int32_t) ? LoadTopkIds<int32_t>(path, count) :
                                                                         LoadTopkIds<int64_t>(path, count);
}
static std::unique_ptr<DeviceBuffer> CreateFrom(const void* p, size_t n)
{
    auto result = std::make_unique<DeviceBuffer>(n);
    result->Set(p, n);
    return result;
}
void Clear(DeviceBuffer& dst) { RequireAcl(aclrtMemset(dst.data, dst.bytes, 0, dst.bytes), "aclrtMemset"); }
void DumpBytes(const std::filesystem::path& p, const void* ptr, size_t bytes)
{
    std::vector<uint8_t> host(bytes);
    if (bytes)
        RequireAcl(aclrtMemcpy(host.data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy D2H");
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out)
        throw std::runtime_error("cannot create output " + p.string());
    if (bytes)
        out.write(reinterpret_cast<const char*>(host.data()), static_cast<std::streamsize>(bytes));
    if (!out)
        throw std::runtime_error("cannot write output " + p.string());
}
void DumpRange(const std::filesystem::path& p, const DeviceBuffer& b, size_t offset, size_t bytes)
{
    if (offset > b.bytes || bytes > b.bytes - offset)
        throw std::runtime_error("dump buffer overflow");
    DumpBytes(p, static_cast<uint8_t*>(b.data) + offset, bytes);
}

// Count actual routes before allocating device outputs. The same histogram defines
// the expert intervals used to construct the example expert results.
static ExpertOffsets ValidateReceiveCapacity(const Fixture& f, const std::vector<int32_t>& topk, uint32_t rank)
{
    static_assert(EXPERTS == kRanks * LOCAL_EXPERTS);
    std::array<uint32_t, EXPERTS> local{}, global{};
    for (int32_t id : topk)
        ++local[static_cast<uint32_t>(id)];
    RequireMpi(
        MPI_Allreduce(local.data(), global.data(), EXPERTS, MPI_UINT32_T, MPI_SUM, MPI_COMM_WORLD),
        "MPI_Allreduce expert routes");
    for (uint32_t peer = 0U; peer < kRanks; ++peer) {
        const auto begin = global.begin() + peer * LOCAL_EXPERTS;
        if (std::accumulate(begin, begin + LOCAL_EXPERTS, 0U) != f.expanded[peer])
            throw std::runtime_error(
                "TopK route count differs from expanded capacity for rank " + std::to_string(peer));
    }
    ExpertOffsets offsets{};
    const auto begin = global.begin() + rank * LOCAL_EXPERTS;
    std::partial_sum(begin, begin + LOCAL_EXPERTS, offsets.begin() + 1);
    return offsets;
}

static void VerifyExpertCounts(const DeviceBuffer& recvPerExpert, const ExpertOffsets& offsets, uint32_t rank)
{
    std::array<int64_t, LOCAL_EXPERTS> counts{};
    RequireAcl(
        aclrtMemcpy(counts.data(), sizeof(counts), recvPerExpert.data, sizeof(counts), ACL_MEMCPY_DEVICE_TO_HOST),
        "read Dispatch expert counts");
    for (uint32_t e = 0; e < LOCAL_EXPERTS; ++e) {
        const auto expected = offsets[e + 1U] - offsets[e];
        if (counts[e] != expected)
            throw std::runtime_error(
                "Dispatch expert " + std::to_string(rank * LOCAL_EXPERTS + e) + " expected " +
                std::to_string(expected) + " rows, received " + std::to_string(counts[e]));
    }
}

void Run(const Args& a, const MpiSession& mpi)
{
    const auto f = ReadFixture(a.caseDir);
    if (a.m != f.capacity || a.h != f.hidden || a.k != f.topK)
        throw std::runtime_error("requested shape differs from fixture");
    const uint32_t r = static_cast<uint32_t>(mpi.rank), M = f.tokens[r];
    const uint64_t expanded = f.expanded[r];

    auto x = ReadBytes(a.caseDir / ("rank" + std::to_string(r) + "_x.bin"), size_t(M) * a.h);
    auto scales = LoadArray<float>(a.caseDir / ("rank" + std::to_string(r) + "_scales.bin"), size_t(M) * (a.h / 128U));
    auto weights = LoadArray<float>(a.caseDir / ("rank" + std::to_string(r) + "_weights.bin"), size_t(M) * a.k);
    auto topk = ReadTopkIds(a.caseDir / ("rank" + std::to_string(r) + "_topk_idx.bin"), M, a.k);
    const auto expertOffsets = ValidateReceiveCapacity(f, topk, r);
    const auto tiling = BuildDirectTiling(f.capacity, r, f.hidden, expanded, f.topK);
    RankRuntime runtime{};
    runtime.Init(mpi, a.firstDevice, tiling.window.total);
    const auto& dispatch = *runtime.dispatch;
    auto& win = *dispatch.window;
    Clear(win);

    auto tilingIssue = CreateFrom(&tiling.issue, sizeof(tiling.issue));
    auto tilingEpi = CreateFrom(&tiling.epi, sizeof(tiling.epi));
    auto xDev = CreateFrom(x.data(), x.size());
    auto scalesDev = CreateFrom(scales.data(), scales.size() * sizeof(float));
    auto weightsDev = CreateFrom(weights.data(), weights.size() * sizeof(float));
    auto topkDev = CreateFrom(topk.data(), topk.size() * sizeof(int32_t));
    auto issueWorkspace = std::make_unique<DeviceBuffer>(tiling.workspaceBytes);
    auto epiWorkspace = std::make_unique<DeviceBuffer>(tiling.epilogueWorkspaceBytes);
    auto recvPerRank = std::make_unique<DeviceBuffer>(kRanks * sizeof(int32_t));
    auto recvPerExpert = std::make_unique<DeviceBuffer>(LOCAL_EXPERTS * sizeof(int64_t));
    auto slotIdx = std::make_unique<DeviceBuffer>(kRanks * (M + 1U) * sizeof(int32_t));
    auto recvX = std::make_unique<DeviceBuffer>(std::max<uint64_t>(1, expanded * a.h));
    auto recvMetadata = std::make_unique<DeviceBuffer>(tiling.tail.bytes);
    auto recvScales = std::make_unique<DeviceBuffer>(std::max<uint64_t>(1, expanded * (a.h / 128U) * sizeof(float)));
    auto recvWeights = std::make_unique<DeviceBuffer>(std::max<uint64_t>(1, expanded * sizeof(float)));
    auto completion = std::make_unique<DeviceBuffer>(sizeof(SenderCompletion) * (kAivs + 1U));
    Clear(*issueWorkspace);
    Clear(*epiWorkspace);
    Clear(*recvPerRank);
    Clear(*recvPerExpert);
    RequireAcl(aclrtMemset(slotIdx->data, slotIdx->bytes, 0xff, slotIdx->bytes), "init dst_buffer_slot_idx");
    Clear(*recvMetadata);
    Clear(*recvX);
    Clear(*recvScales);
    Clear(*recvWeights);
    std::array<SenderCompletion, kAivs + 1U> initialCompletion{};
    for (uint32_t core = 0; core < kAivs; ++core) {
        if (IsRemoteSender(core, r))
            initialCompletion[core].errorCode = UINT32_MAX;
    }
    auto resetCompletion = [&](uint32_t) { completion->Set(initialCompletion.data(), sizeof(initialCompletion)); };
    resetCompletion(0U);

    DispatchIssueArgs issue{};
    issue.window = win.Address();
    issue.x = xDev->Address();
    issue.scales = scalesDev->Address();
    issue.topkIdx = topkDev->Address();
    issue.topkWeights = weightsDev->Address();
    issue.workspace = issueWorkspace->Address();
    issue.urmaWorkspace = dispatch.queues->Address();
    issue.tiling = tilingIssue->Address();
    issue.recvPerRank = recvPerRank->Address();
    issue.recvPerExpert = recvPerExpert->Address();
    issue.dstBufferSlotIdx = slotIdx->Address();
    issue.completionAddr = completion->Address();
    DispatchEpilogueArgs epilogue{};
    epilogue.window = issue.window;
    epilogue.x = issue.x;
    epilogue.recvPerRank = issue.recvPerRank;
    epilogue.recvPerExpert = issue.recvPerExpert;
    epilogue.recvX = recvX->Address();
    epilogue.recvMetadata = recvMetadata->Address();
    epilogue.recvWeights = recvWeights->Address();
    epilogue.recvScales = recvScales->Address();
    epilogue.workspace = epiWorkspace->Address();
    epilogue.tiling = tilingEpi->Address();
    epilogue.completionAddr = issue.completionAddr;
    epilogue.urmaWorkspace = issue.urmaWorkspace;
    RequireMpi(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier before dispatch");
    auto launch = [&]() {
        LaunchPtoDispatchIssue(issue, runtime.stream);
        LaunchPtoDispatchEpilogue(epilogue, runtime.stream);
    };
    auto verify = [&]() {
        VerifyCompletion(*completion, r, "Dispatch");
        VerifyExpertCounts(*recvPerExpert, expertOffsets, r);
    };
    launch();
    RequireAcl(aclrtSynchronizeStream(runtime.stream), "Dispatch Issue+Epilogue sync");
    verify();
    PerfPairs(
        r, "MoeEpDispatchAsync", runtime.stream,
        {f.capacity, f.hidden, f.topK, f.experts, f.ep, topk, "fp8", TransferUnit::TokenPerRank,
         tiling.issue.moeEpDispatchInfo.perSlotBytes},
        resetCompletion, launch, verify);
    if (!a.dispatchOnly) {
        RunCombine(
            f, r, runtime, mpi.BroadcastRoot(),
            {topk, weights, *topkDev, *recvMetadata, *recvWeights, tiling.tail, expertOffsets});
    }

    std::filesystem::create_directories(a.outputDir);
    const std::string prefix = "rank" + std::to_string(r) + "_";
    DumpRange(a.outputDir / (prefix + "recv_x.bin"), *recvX, 0, expanded * a.h);
    DumpRange(a.outputDir / (prefix + "recv_scales.bin"), *recvScales, 0, expanded * (a.h / 128U) * sizeof(float));
    DumpRange(a.outputDir / (prefix + "recv_topk_weights.bin"), *recvWeights, 0, expanded * sizeof(float));
    DumpRange(
        a.outputDir / (prefix + "recv_src_metadata.bin"), *recvMetadata, 0, expanded * META_FIELDS * sizeof(int32_t));
    DumpRange(
        a.outputDir / (prefix + "recv_rank_offsets.bin"), *recvMetadata, tiling.tail.rankOffsets,
        (kRanks + 1U) * sizeof(int32_t));
    DumpRange(
        a.outputDir / (prefix + "local_recv_index.bin"), *recvMetadata, tiling.tail.localIndex,
        size_t(M) * a.k * sizeof(int32_t));
    DumpRange(
        a.outputDir / (prefix + "slot_ends.bin"), *recvMetadata, tiling.tail.slotEnds, expanded * sizeof(int32_t));
    DumpRange(
        a.outputDir / (prefix + "slot_row_ids.bin"), *recvMetadata, tiling.tail.slotRowIds, expanded * sizeof(int32_t));
    DumpRange(a.outputDir / (prefix + "num_recv_tokens_per_rank.bin"), *recvPerRank, 0, kRanks * sizeof(int32_t));
    DumpRange(
        a.outputDir / (prefix + "num_recv_tokens_per_expert.bin"), *recvPerExpert, 0, LOCAL_EXPERTS * sizeof(int64_t));
    DumpRange(a.outputDir / (prefix + "dst_buffer_slot_idx.bin"), *slotIdx, 0, kRanks * (M + 1U) * sizeof(int32_t));
    RequireMpi(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier after output");
    if (!a.dispatchOnly && r == 0U)
        std::cout << "[combine] PASS BF16 output and TopK weights\n";
}

int main(int argc, char** argv)
{
    std::optional<MpiSession> mpi;
    try {
        const auto a = Parse(argc, argv);
        mpi.emplace(&argc, &argv);
        Run(a, *mpi);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[moe_ep] " << e.what() << std::endl;
        // A failed rank cannot join the remaining collectives.
        if (mpi)
            MPI_Abort(MPI_COMM_WORLD, 2);
        return 2;
    }
}
