/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "host/tiling/tiling_builder.hpp"
#include "common/schedule/task_layout.hpp"

#include <algorithm>
#include "common/layout/memory_layout.hpp"
#include <stdexcept>
#include <string>

#include "common/const_args.hpp"

namespace {

constexpr uint32_t kA8W4DataSlotBytes = kA8W4TileK * kA8W4TileN;
constexpr uint32_t kA8W4MinScaleBytes = kA8W4TileM * (kA8W4TileK / kA8W4ScaleGroup);
constexpr uint32_t kA8W4MinScaleTotalBytes = 4U * kA8W4MinScaleBytes;

constexpr A8W4L1Layout BuildA8W4L1Layout(uint32_t maxGmmK)
{
    A8W4L1Layout layout{};
    const uint64_t fullKScalePairBytes =
        static_cast<uint64_t>(kA8W4TileM + kA8W4TileN) * ((static_cast<uint64_t>(maxGmmK) + 63U) / 64U * 2U);
    const uint32_t candidateA =
        fullKScalePairBytes < kA8W4L1Bytes ?
            static_cast<uint32_t>((kA8W4L1Bytes - fullKScalePairBytes) / (2U * kA8W4DataSlotBytes)) :
            1U;
    layout.aBufferNum = std::min(candidateA == 0U ? 1U : candidateA, kA8W4MaxABuffers);
    layout.bBufferNum = std::min(
        (kA8W4L1Bytes - layout.aBufferNum * kA8W4DataSlotBytes - kA8W4MinScaleTotalBytes) / kA8W4DataSlotBytes,
        kA8W4MaxBBuffers);
    const uint32_t scaleBudget = kA8W4L1Bytes - (layout.aBufferNum + layout.bBufferNum) * kA8W4DataSlotBytes;
    const uint32_t requiredKTiles = maxGmmK == 0U ? 1U : (maxGmmK - 1U) / kA8W4TileK + 1U;
    const uint32_t scaleKTiles = std::min(scaleBudget / kA8W4MinScaleTotalBytes, requiredKTiles);
    layout.scaleK = scaleKTiles * kA8W4TileK;
    layout.scaleSlotBytes = scaleKTiles * kA8W4MinScaleBytes;
    for (uint32_t i = 0; i < layout.aBufferNum; ++i)
        layout.aOffsets[i] = i * kA8W4DataSlotBytes;
    const uint32_t bBase = layout.aBufferNum * kA8W4DataSlotBytes;
    for (uint32_t i = 0; i < layout.bBufferNum; ++i) {
        const uint32_t physical = (i & 1U) * ((layout.bBufferNum + 1U) / 2U) + i / 2U;
        layout.bOffsets[i] = bBase + physical * kA8W4DataSlotBytes;
    }
    const uint32_t scaleBase = bBase + layout.bBufferNum * kA8W4DataSlotBytes;
    for (uint32_t i = 0; i < 2U; ++i) {
        layout.scaleAOffsets[i] = scaleBase + i * 2U * layout.scaleSlotBytes;
        layout.scaleBOffsets[i] = layout.scaleAOffsets[i] + layout.scaleSlotBytes;
    }
    return layout;
}

static_assert(BuildA8W4L1Layout(7168U).aBufferNum == 3U);
static_assert(BuildA8W4L1Layout(7168U).bBufferNum == 4U);
static_assert(BuildA8W4L1Layout(7168U).scaleK == 2048U);
static_assert(BuildA8W4L1Layout(5120U).scaleBOffsets[1] + BuildA8W4L1Layout(5120U).scaleSlotBytes <= kA8W4L1Bytes);

// GMM1 and GMM2 share the physical tile M/N geometry. The case has
// already passed shape and topology validation before wave planning.
uint32_t CalcExpertsPerWave(const CaseConfig& cfg)
{
    const uint64_t expectedRows = HostCeilDiv(static_cast<uint64_t>(cfg.m) * cfg.topk, cfg.expert_per_rank);
    const uint64_t mTiles = HostCeilDiv(expectedRows, kMegaMoeGmmTileM);
    const uint64_t nTiles = std::min(HostCeilDiv(cfg.n, 2ULL * kMegaMoeGmmTileN), HostCeilDiv(cfg.k, kMegaMoeGmmTileN));
    const uint64_t expertsToFillAic = HostCeilDiv(cfg.aic_num, mTiles * nTiles);
    const uint64_t requestedExperts = expertsToFillAic * HostCeilDiv(cfg.n, cfg.k);
    return static_cast<uint32_t>(std::min<uint64_t>(requestedExperts, cfg.expert_per_rank));
}

constexpr uint32_t kDispatchGatherPackedTileCols = 8192U;
constexpr uint32_t kDispatchMinBufferCount = 2U;
constexpr uint32_t kDispatchMaxBufferCount = 6U;
constexpr uint32_t kDispatchBaseRouteItemsPerBatch = 12288U;
constexpr uint32_t kDispatchRouteItemAlignment = 256U;
constexpr uint32_t kDispatchMetaSlotBytes = 32U;
constexpr uint32_t kDispatchRouteCountBytes = 32U;
constexpr uint32_t kDispatchMaskLoadGuardBytes = 256U;
constexpr uint32_t kMxDataAlignmentBytes = 256U;
constexpr uint32_t kMxScaleAlignmentBytes = 32U;

uint64_t AlignUp(uint64_t value, uint64_t align);

uint64_t CheckedAdd(uint64_t lhs, uint64_t rhs, const char* name);

// Supported physical-core topologies.
constexpr A5CoreTopology kA5CoreTopologies[] = {
    {.physicalAicNum = 28U},
    {.physicalAicNum = 32U},
    {.physicalAicNum = 36U},
};

void RequireMxShape(uint32_t k, uint32_t n)
{
    if (n == 0U || (n & 1U) != 0U) {
        throw std::runtime_error("N must be positive and even for SwiGLU");
    }
    if (k % 128U != 0U || (n / 2U) % 128U != 0U) {
        throw std::runtime_error("MXFP8 GMM reduction dimensions must be multiples of 128");
    }
}

uint64_t MxQuantDataStorageBytes(uint32_t cols) { return AlignUp(cols, kMxDataAlignmentBytes); }

uint64_t MxQuantScaleCols(uint32_t cols) { return cols / kMegaMoeMxGroupSize; }

uint64_t MxQuantScaleStorageBytes(uint32_t cols) { return AlignUp(MxQuantScaleCols(cols), kMxScaleAlignmentBytes); }

uint64_t MxPackedRowStride(uint32_t cols) { return MxQuantDataStorageBytes(cols) + MxQuantScaleStorageBytes(cols); }

void RequireDispatchPackedRowCapacity(uint64_t packedRowStride)
{
    if (packedRowStride > kDispatchGatherPackedTileCols) {
        throw std::runtime_error("dispatch packed row exceeds the A5 vector tile width");
    }
}

uint64_t AlignUp(uint64_t value, uint64_t align)
{
    if (align == 0U) {
        throw std::runtime_error("AlignUp requires nonzero align");
    }
    if (value > UINT64_MAX - (align - 1U)) {
        throw std::runtime_error("AlignUp overflows uint64");
    }
    return (value + align - 1) / align * align;
}

void PopulateCompactDispatchTiling(
    MegaMoeDispatchTiling& dispatch, const MegaMoeFrontReorderTiling& front, const CaseConfig& cfg)
{
    // A hot expert may have up to M * topK hits. Its fixed peer slot is consumed in bounded batches.
    constexpr uint32_t kRouteIndexBudgetBytes = 8192U;
    const uint32_t indexBytes = front.compactRouteIndexBytes;
    dispatch.routeItemsPerBatch = static_cast<uint32_t>(
        std::min<uint64_t>(AlignUp(cfg.m, kDispatchRouteItemAlignment), kRouteIndexBudgetBytes / indexBytes));
    dispatch.copyBufferBytes = front.packedRowStride;
    dispatch.bufferCount = kDispatchMaxBufferCount;
    dispatch.routeIndexUbOffset = dispatch.bufferCount * dispatch.copyBufferBytes;
    const uint32_t indexBatchBytes = dispatch.routeItemsPerBatch * indexBytes;
    dispatch.cumsumUbOffset = static_cast<uint32_t>(AlignUp(dispatch.routeIndexUbOffset + indexBatchBytes, UB_ALIGN));
    // Keep the existing prefix buffer extent; Dispatch now loads the CPU-computed table.
    constexpr uint32_t kPrefixVectorBytes = 256U;
    const uint64_t prefixBytes = AlignUp(static_cast<uint64_t>(front.expertNum) * sizeof(int32_t), kPrefixVectorBytes);
    dispatch.expertCountUbOffset = static_cast<uint32_t>(dispatch.cumsumUbOffset + prefixBytes);
    const uint64_t expertCountBytes = AlignUp(static_cast<uint64_t>(cfg.expert_per_rank) * sizeof(int32_t), UB_ALIGN);
    if (dispatch.expertCountUbOffset + expertCountBytes > A5_MAIN_UB_SIZE) {
        throw std::runtime_error("compact dispatch token ring, route indices and counts exceed A5 main UB budget");
    }
}

void PopulateDispatchBufferTiling(
    MegaMoeDispatchTiling& dispatch, const MegaMoeFrontReorderTiling& front, const CaseConfig& cfg)
{
    if (front.routeElems == 0U || front.packedRowStride == 0U) {
        throw std::runtime_error("dispatch requires nonzero route items and packed row stride");
    }

    if (front.compactRouteIndexBytes != 0U) {
        PopulateCompactDispatchTiling(dispatch, front, cfg);
        return;
    }

    const uint64_t alignedTotalRouteItems = AlignUp(front.routeElems, kDispatchRouteItemAlignment);
    uint64_t routeItemsPerBatch = std::min<uint64_t>(alignedTotalRouteItems, kDispatchBaseRouteItemsPerBatch);
    const uint64_t copyBufferBytes = front.packedRowStride;
    const uint64_t dispatchSlotBytes = copyBufferBytes;
    const uint64_t countTableBytes = AlignUp(static_cast<uint64_t>(front.expertNum) * sizeof(int32_t), UB_ALIGN);

    auto routeBufferBytes = [](uint64_t routeItems) {
        const uint64_t routeIndexBytes = AlignUp(routeItems * sizeof(uint32_t), UB_ALIGN);
        const uint64_t maskBytes = AlignUp((routeItems + 7U) / 8U, UB_ALIGN);
        return routeIndexBytes + maskBytes + kDispatchRouteCountBytes + kDispatchMaskLoadGuardBytes;
    };

    const uint64_t nonSlotBytes = routeBufferBytes(routeItemsPerBatch) + 2U * countTableBytes;
    const uint64_t slotBudget = nonSlotBytes < A5_MAIN_UB_SIZE ? A5_MAIN_UB_SIZE - nonSlotBytes : 0U;
    uint64_t bufferCount = std::min<uint64_t>(slotBudget / dispatchSlotBytes, kDispatchMaxBufferCount);
    if (bufferCount < kDispatchMinBufferCount) {
        throw std::runtime_error("dispatch cannot fit the minimum two token ring slots in A5 main UB");
    }

    if (routeItemsPerBatch < alignedTotalRouteItems) {
        const uint64_t fixedBytes = bufferCount * dispatchSlotBytes + kDispatchRouteCountBytes +
                                    kDispatchMaskLoadGuardBytes + 2U * countTableBytes;
        const uint64_t routeBudget = fixedBytes < A5_MAIN_UB_SIZE ? A5_MAIN_UB_SIZE - fixedBytes : 0U;
        uint64_t expandedRouteItems = routeBudget * 8U / 33U;
        expandedRouteItems = expandedRouteItems / kDispatchRouteItemAlignment * kDispatchRouteItemAlignment;
        expandedRouteItems = std::min(expandedRouteItems, alignedTotalRouteItems);
        routeItemsPerBatch = std::max(routeItemsPerBatch, expandedRouteItems);
    }

    dispatch.routeItemsPerBatch = static_cast<uint32_t>(routeItemsPerBatch);
    dispatch.bufferCount = static_cast<uint32_t>(bufferCount);
    dispatch.copyBufferBytes = static_cast<uint32_t>(copyBufferBytes);

    uint64_t ubOffset = bufferCount * copyBufferBytes;
    dispatch.routeIndexUbOffset = static_cast<uint32_t>(ubOffset);
    ubOffset = AlignUp(ubOffset + routeItemsPerBatch * sizeof(uint32_t), UB_ALIGN);
    dispatch.routeCountUbOffset = static_cast<uint32_t>(ubOffset);
    ubOffset += kDispatchRouteCountBytes;
    dispatch.maskBufferUbOffset = static_cast<uint32_t>(ubOffset);
    const uint64_t maskBufferBytes = AlignUp((routeItemsPerBatch + 7U) / 8U, UB_ALIGN);
    ubOffset += maskBufferBytes + kDispatchMaskLoadGuardBytes;
    dispatch.cumsumUbOffset = static_cast<uint32_t>(AlignUp(ubOffset, UB_ALIGN));
    dispatch.expertCountUbOffset = dispatch.cumsumUbOffset + static_cast<uint32_t>(countTableBytes);
    ubOffset = dispatch.expertCountUbOffset + countTableBytes;
    if (ubOffset > A5_MAIN_UB_SIZE) {
        throw std::runtime_error("dispatch token ring and route buffers exceed A5 main UB budget");
    }
}

struct W4DirectConfig {
    uint32_t waves = 1U;
    uint32_t minGmm1 = 0U;
};

bool IsW4TunedFamily(const CaseConfig& cfg)
{
    return cfg.weight_bits == 4U && cfg.world_size == 8U && cfg.aic_num == 32U && cfg.k == 5120U && cfg.n == 4608U &&
           cfg.topk == 6U && cfg.expert_per_rank == 48U;
}

W4DirectConfig SelectW4DirectConfig(const CaseConfig& cfg)
{
    if (!IsW4TunedFamily(cfg))
        return {};

    struct BatchDirectConfig {
        uint32_t m;
        W4DirectConfig direct;
    };
    constexpr BatchDirectConfig configs[] = {
        {16U, {2U, 22U}},
        {512U, {9U, 13U}},
        {2048U, {9U, 13U}},
        {4096U, {16U, 15U}},
    };
    for (const auto& c : configs)
        if (cfg.m == c.m)
            return c.direct;
    return {};
}

bool IsW8TunedFamily(const CaseConfig& cfg)
{
    return cfg.weight_bits == 8U && cfg.world_size == 8U && cfg.aic_num == 32U && cfg.expert_per_rank == 16U &&
           cfg.k == 7168U && cfg.n == 4096U && cfg.topk == 8U;
}

// The mailbox consumes only the suffix after the full-core prefix.
uint32_t SelectW8FullAicEnd(const CaseConfig& cfg, uint32_t fullAicExpertsPerWave)
{
    const uint64_t rows = HostCeilDiv(static_cast<uint64_t>(cfg.m) * cfg.topk, cfg.expert_per_rank);
    // A full mean tile also benefits from completing the full-core prefix.
    // Keep this geometry-based rather than selecting waves by input M.
    const uint32_t target = (rows <= kMegaMoeGmmTileM / 4U || rows == kMegaMoeGmmTileM) ?
                                cfg.expert_per_rank :
                                static_cast<uint32_t>(HostCeilDiv(3ULL * cfg.expert_per_rank, 4U));
    uint32_t prefix = 0U;
    while (prefix < target)
        prefix += GetWaveExpertCount(prefix, cfg.expert_per_rank, fullAicExpertsPerWave);
    return prefix;
}

// Compute the initial full-core prefix on the host. A requested wave
// count must not exceed the number of nonempty expert ranges.
inline uint32_t GetFullAicDirectEnd(uint32_t expertCount, uint32_t fullAicExpertsPerWave, uint32_t fullAicWaveCount)
{
    uint32_t end = 0U;
    for (uint32_t wave = 0U; wave < fullAicWaveCount; ++wave) {
        const uint32_t width = GetWaveExpertCount(end, expertCount, fullAicExpertsPerWave);
        if (width == 0U)
            return 0U;
        end += width;
    }
    return end;
}

void PopulateWaveSchedule(MegaMoeTilingData& tiling, const CaseConfig& cfg)
{
    MegaMoeFixedGroupTiling& fixed = tiling.fixedGroupTiling;
    fixed.fullAicExpertsPerWave = CalcExpertsPerWave(cfg);
    fixed.gmm1FirstWaveEnd = GetWaveExpertCount(0U, cfg.expert_per_rank, fixed.fullAicExpertsPerWave);
    if (tiling.dispatchTiling.gmm1InputStrideBytes != 0U) {
        fixed.gmm1FullAicEnd = SelectW8FullAicEnd(cfg, fixed.fullAicExpertsPerWave);
    } else {
        const uint32_t waves = SelectW4DirectConfig(cfg).waves;
        fixed.gmm1FullAicEnd = GetFullAicDirectEnd(cfg.expert_per_rank, fixed.fullAicExpertsPerWave, waves);
    }
}

void ValidateFixedSchedule(const MegaMoeFixedGroupTiling& fixed, const CaseConfig& cfg)
{
    if (fixed.dispatchGroupSize == 0U || fixed.dispatchGroupSize > kMegaMoeFixedDispatchGroupSize ||
        fixed.dispatchGroupSize + 1U >= fixed.physicalAicNum)
        throw std::runtime_error("Dispatch group exceeds the A5 mixed-core capacity");
    if (fixed.fullAicExpertsPerWave == 0U || fixed.fullAicExpertsPerWave > cfg.expert_per_rank ||
        fixed.gmm1FirstWaveEnd == 0U || fixed.gmm1FullAicEnd < fixed.gmm1FirstWaveEnd ||
        fixed.gmm1FullAicEnd > cfg.expert_per_rank)
        throw std::runtime_error("invalid expert wave partition");
}

uint64_t CheckedAdd(uint64_t lhs, uint64_t rhs, const char* name)
{
    if (rhs > UINT64_MAX - lhs) {
        throw std::runtime_error(std::string(name) + " end offset overflows uint64");
    }
    return lhs + rhs;
}

uint64_t AllocateAlignedSection(uint64_t& offset, uint64_t rawBytes, const char* name)
{
    const uint64_t begin = AlignUp(offset, 512U);
    offset = AlignUp(CheckedAdd(begin, rawBytes, name), 512U);
    return begin;
}

uint64_t PopulateFrontTiling(
    MegaMoeFrontReorderTiling& front, const CaseConfig& cfg, const StandaloneRankRuntime& runtime)
{
    front.opsFrontCountSlots = IsW4TunedFamily(cfg) && !runtime.urma_enabled && cfg.m == 16U;
    const bool w8TaggedFront = IsW8TunedFamily(cfg) && !runtime.urma_enabled && cfg.m <= 256U;
    constexpr uint64_t kPeerAlignBytes = 512U;
    constexpr uint64_t kPeerSignalBytes = MB_SIZE;

    const uint64_t expertNum = CheckedHostMul(cfg.world_size, cfg.expert_per_rank, "expert count");
    const uint64_t routeElems = CheckedHostMul(cfg.m, cfg.topk, "route count");
    if (expertNum > kMegaMoeMetadataMaxExperts || routeElems > INT32_MAX) {
        throw std::runtime_error("expert or route count exceeds metadata capacity");
    }

    const uint64_t quantDataStorageBytes = MxQuantDataStorageBytes(cfg.k);
    const uint64_t quantScaleCols = MxQuantScaleCols(cfg.k);
    const uint64_t quantScaleStorageBytes = MxQuantScaleStorageBytes(cfg.k);
    const uint64_t packedRowStride = CheckedAdd(quantDataStorageBytes, quantScaleStorageBytes, "MX token record");
    if (quantDataStorageBytes > UINT32_MAX || quantScaleCols > UINT32_MAX || quantScaleStorageBytes > UINT32_MAX ||
        packedRowStride > UINT32_MAX) {
        throw std::runtime_error("MX token record fields exceed uint32");
    }

    front.expertNum = static_cast<uint32_t>(expertNum);
    front.routeElems = static_cast<uint32_t>(routeElems);
    front.quantDataStorageBytes = static_cast<uint32_t>(quantDataStorageBytes);
    front.quantScaleCols = static_cast<uint32_t>(quantScaleCols);
    front.packedRowStride = static_cast<uint32_t>(packedRowStride);
    const auto quantUb =
        MakeFrontQuantUbPlan(0U, front.quantDataStorageBytes, front.packedRowStride, front.quantScaleCols);
    const uint64_t quantBytes = kFrontQuantBufferNum * static_cast<uint64_t>(quantUb.bytesPerBuffer);
    if (quantBytes > A5_MAIN_UB_SIZE) {
        throw std::runtime_error("front quant ping-pong buffers exceed A5 main UB budget");
    }

    front.maskBytes = static_cast<uint32_t>(AlignUp((routeElems + 7U) / 8U, 32U));
    front.maskSlotBytes = front.maskBytes + kMegaMoeFrontMaskCountRecordBytes;
    constexpr uint64_t kMaskMinBufferCount = 2U;
    constexpr uint64_t kMaskMaxBufferCount = 6U;
    constexpr uint64_t kMaskRouteItemAlignment = 256U;
    constexpr uint64_t kMaskBaseRouteItemsPerBatch = 12288U;
    constexpr uint64_t kMaskMaxRouteItemsPerBatch = 24576U;
    const uint64_t alignedMaskRoutes = AlignUp(routeElems, kMaskRouteItemAlignment);
    uint64_t maskRouteItems = std::min(alignedMaskRoutes, kMaskBaseRouteItemsPerBatch);
    const uint64_t routeBatchCount = HostCeilDiv(routeElems, maskRouteItems);
    const uint64_t ownedExpertMax = HostCeilDiv(expertNum, cfg.aic_num * kMegaMoeFixedAivSubblocksPerPhysicalBlock);
    const uint64_t maskPushCount = routeBatchCount * ownedExpertMax;
    // Front drains the quant slots before reusing UB for routes. Keep the original
    // bitmap batching heuristic for URMA and for MTE peers using the bitmap fallback.
    const uint64_t bitmapQuantBytesPerBuffer = AlignUp(cfg.k * sizeof(uint16_t), UB_ALIGN) + AlignUp(cfg.k, UB_ALIGN) +
                                               AlignUp(quantScaleCols, UB_ALIGN) +
                                               2U * AlignUp(quantScaleCols * sizeof(uint16_t), UB_ALIGN);
    const uint64_t fixedBufferBytes =
        kFrontQuantBufferNum * bitmapQuantBytesPerBuffer + AlignUp(ownedExpertMax * 4U, UB_ALIGN) + UB_ALIGN;
    const uint64_t routeIndexBytes = maskRouteItems * sizeof(int32_t);
    const uint64_t maskBufferBytes = AlignUp((maskRouteItems + 7U) / 8U, UB_ALIGN);
    const uint64_t bytesWithoutMask = fixedBufferBytes + 2U * routeIndexBytes;
    const uint64_t maskBudget = bytesWithoutMask < A5_MAIN_UB_SIZE ? A5_MAIN_UB_SIZE - bytesWithoutMask : 0U;
    uint64_t maskBufferCount = std::min(maskBudget / maskBufferBytes, kMaskMaxBufferCount);
    if (maskPushCount != 0U)
        maskBufferCount = std::min(maskBufferCount, maskPushCount);
    maskBufferCount = std::max(maskBufferCount, kMaskMinBufferCount);
    if (maskRouteItems < routeElems) {
        const uint64_t fixedWithMasks = fixedBufferBytes + maskBufferCount * UB_ALIGN;
        const uint64_t budget = fixedWithMasks < A5_MAIN_UB_SIZE ? A5_MAIN_UB_SIZE - fixedWithMasks : 0U;
        uint64_t expanded = budget * 8U / (64U + maskBufferCount);
        expanded = expanded / kMaskRouteItemAlignment * kMaskRouteItemAlignment;
        expanded = std::min(std::min(expanded, alignedMaskRoutes), kMaskMaxRouteItemsPerBatch);
        maskRouteItems = std::max(maskRouteItems, expanded);
    }
    front.maskRouteItemsPerBatch = static_cast<uint32_t>(maskRouteItems);
    front.maskBufferCount = static_cast<uint32_t>(maskBufferCount);

    const uint64_t sourceTokenRecordBytes = CheckedHostMul(cfg.m, front.packedRowStride, "source token records");
    front.routeMaskOffset = AlignUp(sourceTokenRecordBytes, kPeerAlignBytes);
    const uint64_t maskSlotCount = CheckedHostMul(cfg.expert_per_rank, cfg.world_size, "route mask slots");
    const uint32_t countSlotBytes = front.opsFrontCountSlots != 0U ? kOpsFrontCountSlotBytes : sizeof(int32_t);
    uint64_t expertCountBytes =
        AlignUp(CheckedHostMul(maskSlotCount, countSlotBytes, "raw expert counts"), kPeerAlignBytes);
    const uint64_t combineRowsAndCols = CheckedHostMul(routeElems, cfg.k, "combine route output");
    const uint64_t combineOutputBytes =
        AlignUp(CheckedHostMul(combineRowsAndCols, sizeof(uint16_t), "combine route output"), kPeerAlignBytes);
    const uint64_t preSumBeforeRankPeerBytes =
        AlignUp(CheckedHostMul(expertNum, sizeof(int32_t), "preSumBeforeRank peer rows"), kPeerAlignBytes);
    const uint64_t windowBytes = runtime.hccl.WindowBytes();
    if (windowBytes < kPeerSignalBytes) {
        throw std::runtime_error("HCCL window is smaller than the reserved signal section");
    }
    const uint64_t peerSignalOffset = windowBytes - kPeerSignalBytes;
    if (!runtime.urma_enabled) {
        const uint32_t indexBytes = routeElems <= uint64_t{INT16_MAX} + 1U ? sizeof(int16_t) : sizeof(int32_t);
        // Repeated expert IDs in one token are distinct routes. A consumer can request at most maxOutputSize
        // rows from any single slot; the full (unclipped) count is stored separately for the prefix tables.
        const uint64_t maxSlotRows = std::min<uint64_t>(routeElems, cfg.max_output_size);
        const uint64_t compactSlotBytes = AlignUp(maxSlotRows * indexBytes, UB_ALIGN);
        uint64_t fixedDataBytes = CheckedAdd(
            CheckedAdd(front.routeMaskOffset, expertCountBytes, "fixed peer data"),
            CheckedAdd(combineOutputBytes, preSumBeforeRankPeerBytes, "fixed peer output"), "fixed peer data");
        const uint64_t compactDataBytes =
            AlignUp(CheckedHostMul(maskSlotCount, compactSlotBytes, "compact route slots"), kPeerAlignBytes);
        if (w8TaggedFront && indexBytes == sizeof(int16_t) && compactSlotBytes <= UINT32_MAX) {
            const uint64_t taggedCountBytes =
                AlignUp(CheckedHostMul(maskSlotCount, kOpsFrontCountSlotBytes, "tagged counts"), kPeerAlignBytes);
            const uint64_t taggedFixedBytes =
                CheckedAdd(fixedDataBytes - expertCountBytes, taggedCountBytes, "tagged peer data");
            if (taggedFixedBytes <= peerSignalOffset && compactDataBytes <= peerSignalOffset - taggedFixedBytes) {
                front.opsFrontCountSlots = 1U;
                expertCountBytes = taggedCountBytes;
                fixedDataBytes = taggedFixedBytes;
            }
        }
        if (compactSlotBytes <= UINT32_MAX && fixedDataBytes <= peerSignalOffset &&
            compactDataBytes <= peerSignalOffset - fixedDataBytes) {
            front.compactRouteIndexBytes = indexBytes;
            front.maskSlotBytes = static_cast<uint32_t>(compactSlotBytes);
        }
    }
    const uint64_t routeMaskBytes = CheckedHostMul(maskSlotCount, front.maskSlotBytes, "route slots");
    front.expertCountPeerOffset =
        AlignUp(CheckedAdd(front.routeMaskOffset, routeMaskBytes, "route slots"), kPeerAlignBytes);
    front.combineOutputOffset = CheckedAdd(front.expertCountPeerOffset, expertCountBytes, "raw expert counts");
    front.preSumBeforeRankPeerOffset =
        CheckedAdd(front.combineOutputOffset, combineOutputBytes, "combine route output");
    const uint64_t peerDataBytes =
        CheckedAdd(front.preSumBeforeRankPeerOffset, preSumBeforeRankPeerBytes, "preSumBeforeRank peer rows");
    if (peerDataBytes > peerSignalOffset) {
        throw std::runtime_error(
            "HCCL window is too small for Mask Pull peer layout: windowBytes=" + std::to_string(windowBytes) +
            " dataBytes=" + std::to_string(peerDataBytes) + " signalOffset=" + std::to_string(peerSignalOffset));
    }

    uint64_t frontWorkspaceOffset = 0U;
    front.cumsumMMOffset = frontWorkspaceOffset;
    const uint64_t cumsumBytes = CheckedHostMul(maskSlotCount, sizeof(int32_t), "cumsumMM");
    frontWorkspaceOffset = AlignUp(CheckedAdd(frontWorkspaceOffset, cumsumBytes, "cumsumMM"), kPeerAlignBytes);

    front.expandedRowIdxOffset = frontWorkspaceOffset;
    const uint64_t expandedRowIdxBytes =
        AlignUp(CheckedHostMul(routeElems, sizeof(int32_t), "expandedRowIdx"), kPeerAlignBytes);
    frontWorkspaceOffset =
        AlignUp(CheckedAdd(frontWorkspaceOffset, expandedRowIdxBytes, "expandedRowIdx"), kPeerAlignBytes);

    const uint64_t sourceTableBytes = CheckedHostMul(expertNum, sizeof(int32_t), "AICPU source metadata");
    front.sourcePrefixOffset = AllocateAlignedSection(frontWorkspaceOffset, sourceTableBytes, "AICPU source prefix");
    front.sourceCursorOffset =
        AllocateAlignedSection(frontWorkspaceOffset, sourceTableBytes, "AICPU source histogram/cursor");
    return frontWorkspaceOffset;
}

uint64_t AllocatePipelineWorkspace(MegaMoeTilingData& tiling, const CaseConfig& cfg, uint64_t frontWorkspaceBytes)
{
    auto& dispatch = tiling.dispatchTiling;
    auto& swiglu = tiling.swigluTiling;

    const uint64_t rowCount = cfg.max_output_size;
    const uint64_t gmAElems = CheckedHostMul(rowCount, cfg.k, "gmA elements");
    const uint64_t gmAScaleElems = CheckedHostMul(rowCount, cfg.k / kMegaMoeMxGroupSize, "gmAScale elements");
    const uint64_t swigluCols = cfg.n / 2U;
    const uint64_t gmSwigluAElems = CheckedHostMul(rowCount, swigluCols, "gmSwigluA elements");
    const uint64_t gmSwigluScaleElems =
        CheckedHostMul(rowCount, swigluCols / kMegaMoeMxGroupSize, "gmSwigluScale elements");

    uint64_t workspaceOffset = frontWorkspaceBytes;
    if (dispatch.gmm1InputStrideBytes != 0U) {
        dispatch.gmAOffset = AllocateAlignedSection(
            workspaceOffset, CheckedHostMul(rowCount, dispatch.gmm1InputStrideBytes, "packed GMM1 input"),
            "packed GMM1 input");
        dispatch.gmAScaleOffset = dispatch.gmAOffset + tiling.frontReorderTiling.quantDataStorageBytes;
    } else {
        dispatch.gmAOffset = AllocateAlignedSection(workspaceOffset, gmAElems, "gmA");
        dispatch.gmAScaleOffset = AllocateAlignedSection(workspaceOffset, gmAScaleElems, "gmAScale");
    }
    swiglu.gmSwigluAOffset = AllocateAlignedSection(workspaceOffset, gmSwigluAElems, "gmSwigluA");
    swiglu.gmSwigluScaleOffset = AllocateAlignedSection(workspaceOffset, gmSwigluScaleElems, "gmSwigluScale");

    dispatch.gmm1ExpertCountStrideBytes = static_cast<uint32_t>(AlignUp(cfg.expert_per_rank * 4ULL, 64U));
    dispatch.gmm1ExpertCountOffset = AllocateAlignedSection(
        workspaceOffset, CheckedHostMul(cfg.aic_num, dispatch.gmm1ExpertCountStrideBytes, "paired expert counts"),
        "paired expert counts");

    const uint64_t maxTilesPerExpert = HostCeilDiv(rowCount, kMegaMoeGmmTileM);
    if (maxTilesPerExpert == 0U || maxTilesPerExpert > UINT32_MAX) {
        throw std::runtime_error("Dispatch ready-count tile capacity exceeds uint32");
    }
    dispatch.readyCountMaxTilesPerExpert = static_cast<uint32_t>(maxTilesPerExpert);
    const uint64_t readyCountExpertStrideBytes =
        CheckedHostMul(maxTilesPerExpert, kMegaMoeReadyCountSlotBytes, "Dispatch ready-count expert stride");
    const uint64_t readyCountRawBytes =
        CheckedHostMul(cfg.expert_per_rank, readyCountExpertStrideBytes, "Dispatch ready-count workspace");
    dispatch.readyCountOffset =
        AllocateAlignedSection(workspaceOffset, readyCountRawBytes, "Dispatch ready-count workspace");
    return workspaceOffset;
}

void AllocateGmmDescriptors(MegaMoeGmmQueueTiling& queue, uint64_t capacity, uint64_t& workspaceOffset)
{
    queue.taskOffset = AllocateAlignedSection(
        workspaceOffset, CheckedHostMul(capacity, sizeof(MegaMoeGmmTaskDescriptor), "GMM task descriptors"),
        "GMM task descriptors");
}

void AllocateGmmSchedulerWorkspace(MegaMoeTilingData& tiling, const CaseConfig& cfg, uint64_t& workspaceOffset)
{
    const MegaMoeFixedGroupTiling& fixed = tiling.fixedGroupTiling;
    MegaMoeGmmSchedulerTiling& scheduler = tiling.gmmSchedulerTiling;
    const uint64_t maxMTiles = HostCeilDiv(cfg.max_output_size, kMegaMoeGmmTileM);
    const uint64_t mTileCapacity = CheckedAdd(maxMTiles, cfg.expert_per_rank - 1U, "GMM M-tile capacity");
    const uint64_t gmm1NTiles = HostCeilDiv(cfg.n / 2U, kMegaMoeGmmTileN);
    const uint64_t gmm2NTiles = HostCeilDiv(cfg.k, kMegaMoeGmmTileN);
    if (cfg.expert_per_rank > kGmmTaskExpertMask + 1U || maxMTiles > kGmmTaskBlockMMask + 1U ||
        gmm1NTiles > kGmmTaskBlockNMask + 1U || gmm2NTiles > kGmmTaskBlockNMask + 1U) {
        throw std::runtime_error("GMM task coordinates exceed the packed descriptor bit capacity");
    }
    const uint64_t gmm1NormalCapacity = CheckedHostMul(mTileCapacity, gmm1NTiles, "GMM1 normal task capacity");
    const uint64_t gmm2NormalCapacity = CheckedHostMul(mTileCapacity, gmm2NTiles, "GMM2 normal task capacity");
    if (gmm1NormalCapacity == 0U || gmm1NormalCapacity > UINT32_MAX || gmm2NormalCapacity == 0U ||
        gmm2NormalCapacity > UINT32_MAX)
        throw std::runtime_error("GMM task capacity exceeds the queue protocol");

    const bool direct = cfg.weight_bits == 4U;
    if (!direct) {
        scheduler.gmm1.controlOffset =
            AllocateAlignedSection(workspaceOffset, sizeof(MegaMoeGmmQueueControl), "GMM1 descriptor tail");
        AllocateGmmDescriptors(scheduler.gmm1, gmm1NormalCapacity, workspaceOffset);
        AllocateGmmDescriptors(scheduler.gmm2, gmm2NormalCapacity, workspaceOffset);
    }
    const uint64_t expertCounters =
        CheckedHostMul(cfg.expert_per_rank, kMegaMoeFixedSyncSlotBytes, "GMM2 expert counters");
    scheduler.gmm2.dependencyOffset = AllocateAlignedSection(workspaceOffset, expertCounters, "GMM2 input readiness");
    scheduler.gmm2.completionOffset = AllocateAlignedSection(workspaceOffset, expertCounters, "GMM2 expert completion");
    if (direct) {
        tiling.directScheduleOffset =
            AllocateAlignedSection(workspaceOffset, kDirectScheduleBytes, "GMM direct phase boundaries");
        tiling.w4Gmm2PcOffset = AllocateAlignedSection(
            workspaceOffset, W4PcStorageBytes(fixed.physicalAicNum), "W4 GMM2 PC ring and credits");
        return;
    }

    const uint64_t gmm2TicketBase = CheckedAdd(1U, gmm1NormalCapacity, "GMM2 mailbox ticket base");
    const uint64_t gmm2TicketEnd = CheckedAdd(gmm2TicketBase, gmm2NormalCapacity, "GMM2 mailbox ticket span");
    if (gmm2TicketEnd >= kGmmMailboxTerminalTicket) {
        throw std::runtime_error("GMM mailbox ticket namespace exceeds the control-token range");
    }

    MegaMoeGmmMailboxTiling& mailbox = scheduler.mailbox;
    mailbox.gmm2TicketBase = static_cast<uint32_t>(gmm2TicketBase);
    mailbox.p2cOffset = AllocateAlignedSection(
        workspaceOffset, GmmMailboxP2cStorageBytes(kMegaMoeFixedPhysicalAicNum), "GMM P2C mailbox");
    mailbox.c2pOffset =
        AllocateAlignedSection(workspaceOffset, GmmMailboxC2pStorageBytes(fixed.physicalAicNum), "GMM C2P mailbox");
}

uint32_t SelectGmmGroupSplitForLagWindow(
    uint32_t physicalAicNum, uint32_t expertCount, uint32_t prefixExpertCount, uint32_t gmm1WorkUnits,
    uint32_t gmm2WorkUnits, uint32_t minLagExperts, uint32_t maxLagExperts, uint32_t preferredLagNumerator,
    uint32_t preferredLagDenominator)
{
    uint32_t best = 0U;
    if (physicalAicNum < 2U || expertCount == 0U || prefixExpertCount >= expertCount || gmm1WorkUnits == 0U ||
        gmm2WorkUnits == 0U || minLagExperts > maxLagExperts || preferredLagDenominator == 0U ||
        static_cast<uint64_t>(preferredLagNumerator) < static_cast<uint64_t>(minLagExperts) * preferredLagDenominator ||
        static_cast<uint64_t>(preferredLagNumerator) > static_cast<uint64_t>(maxLagExperts) * preferredLagDenominator) {
        return best;
    }

    const uint64_t remainingExperts = expertCount - prefixExpertCount;
    bool haveBest = false;
    bool bestInWindow = false;
    uint64_t bestScoreNumerator = 0U;
    uint64_t bestScoreDenominator = 1U;
    for (uint32_t gmm2GroupSize = 1U; gmm2GroupSize < physicalAicNum; ++gmm2GroupSize) {
        const uint32_t gmm1GroupSize = physicalAicNum - gmm2GroupSize;
        const uint64_t lagDenominator = static_cast<uint64_t>(gmm2WorkUnits) * gmm1GroupSize;
        const uint64_t gmm2ProgressNumerator = remainingExperts * static_cast<uint64_t>(gmm1WorkUnits) * gmm2GroupSize;
        const uint64_t gmm1FinalProgressNumerator = static_cast<uint64_t>(expertCount) * lagDenominator;
        const uint64_t lagNumerator = gmm2ProgressNumerator >= gmm1FinalProgressNumerator ?
                                          0U :
                                          gmm1FinalProgressNumerator - gmm2ProgressNumerator;
        const uint64_t minLagNumerator = static_cast<uint64_t>(minLagExperts) * lagDenominator;
        const uint64_t maxLagNumerator = static_cast<uint64_t>(maxLagExperts) * lagDenominator;
        if (lagNumerator < minLagNumerator) {
            continue;
        }

        const bool inWindow = lagNumerator <= maxLagNumerator;
        const uint64_t actualScaledLag = lagNumerator * preferredLagDenominator;
        const uint64_t preferredScaledLag = static_cast<uint64_t>(preferredLagNumerator) * lagDenominator;
        const uint64_t scoreNumerator = actualScaledLag >= preferredScaledLag ? actualScaledLag - preferredScaledLag :
                                                                                preferredScaledLag - actualScaledLag;
        const uint64_t scoreDenominator = lagDenominator * preferredLagDenominator;
        const bool betterClass = !haveBest || (inWindow && !bestInWindow);
        const bool sameClassBetterScore = haveBest && inWindow == bestInWindow &&
                                          scoreNumerator * bestScoreDenominator < bestScoreNumerator * scoreDenominator;
        if (betterClass || sameClassBetterScore) {
            best = gmm1GroupSize;
            bestInWindow = inWindow;
            bestScoreNumerator = scoreNumerator;
            bestScoreDenominator = scoreDenominator;
            haveBest = true;
        }
    }
    return best;
}

void PopulateRuntimeGmmSplitTable(MegaMoeFixedGroupTiling& fixed, const CaseConfig& cfg)
{
    const uint32_t maxLag = cfg.expert_per_rank - 1U;
    // These lag objectives only derive the runtime split table; they
    // are not independent device-side scheduling choices.
    const uint32_t lagMin = std::min(cfg.m <= 128U ? 4U : 1U, maxLag);
    const uint32_t lagMax = std::min(cfg.m <= 128U ? 6U : 2U, maxLag);
    const uint32_t lagPreferred = std::min(cfg.m <= 128U ? 10U : 3U, 2U * lagMax);
    const uint32_t minGmm1 = SelectW4DirectConfig(cfg).minGmm1;
    for (uint32_t prefix = 0U; prefix < cfg.expert_per_rank; ++prefix) {
        const uint32_t gmm1GroupSize = SelectGmmGroupSplitForLagWindow(
            fixed.physicalAicNum, cfg.expert_per_rank, prefix, 2U, 1U, lagMin, lagMax, lagPreferred, 2U);
        if (gmm1GroupSize == 0U) {
            throw std::runtime_error("runtime GMM balancing found no dependency-safe AIC split");
        }
        fixed.runtimeGmm1GroupSizeByCalcStartExpert[prefix] = std::max(gmm1GroupSize, minGmm1);
    }
}

void AllocateFixedGroupWorkspace(
    MegaMoeTilingData& tiling, const A5CoreTopology& schedule, const CaseConfig& cfg, uint64_t& workspaceOffset)
{
    MegaMoeFixedGroupTiling& fixed = tiling.fixedGroupTiling;
    PopulateWaveSchedule(tiling, cfg);
    PopulateRuntimeGmmSplitTable(fixed, cfg);
    ValidateFixedSchedule(fixed, cfg);

    AllocateGmmSchedulerWorkspace(tiling, cfg, workspaceOffset);

    fixed.syncOffset = AllocateAlignedSection(workspaceOffset, kMegaMoeFixedSyncBytes, "fixed-group sync");
    fixed.completionOffset = AllocateAlignedSection(
        workspaceOffset, MegaMoeFixedCompletionBytes(schedule.physicalAicNum), "completion doorbell");
}

void PopulateUnpermuteTiling(MegaMoeTilingData& tiling, const CaseConfig& cfg)
{
    auto& unpermute = tiling.unpermuteTiling;
    const uint32_t cores = tiling.fixedGroupTiling.physicalAicNum;
    const bool w4 = cfg.weight_bits == 4U;
    const uint32_t workers = w4 ? cores : 2U * cores;
    const uint32_t perWorker = static_cast<uint32_t>(HostCeilDiv(cfg.m, workers));
    // Keep the measured tuned-family metadata batch and the bounded batch
    // for other large-M W8 shapes. Ownership is independent of batch size.
    const bool boundedW8 = !w4 && tiling.dispatchTiling.gmm1InputStrideBytes == 0U && cfg.m >= kTopkBoundedBatchMinM;
    unpermute.unpermuteTokenBatch = std::min(perWorker, boundedW8 ? kTopkBoundedBatchTokens : kTopkMaxBatchTokens);
    unpermute.unpermuteInputBufferCount = std::max(
        kMegaMoeUnpermuteMinInputBufferCount,
        std::min(kMegaMoeUnpermuteMaxInputBufferCount, unpermute.unpermuteTokenBatch * cfg.topk));
}

void PopulateMultiServerTiling(MegaMoeBuildResult& result, const CaseConfig& cfg, const StandaloneRankRuntime& runtime)
{
    if (!runtime.urma_enabled)
        return;
    auto& multi = result.tiling.multiServerTiling;
    const auto& front = result.tiling.frontReorderTiling;
    const uint32_t ranks = cfg.world_size;
    const uint32_t rank = static_cast<uint32_t>(runtime.hccl.rank_id);
    const uint32_t perServer = runtime.rank_num_per_server;
    if (rank >= ranks || perServer == 0U || perServer > ranks || ranks % perServer != 0U ||
        runtime.urma_workspace == nullptr || runtime.urma_jetty_count == 0U ||
        runtime.urma_jetty_count % cfg.aic_num != 0U) {
        throw std::runtime_error("URMA topology/workspace is incomplete");
    }
    multi.enabled = 1U;
    multi.rankNumPerServer = perServer;
    multi.serverNum = ranks / perServer;
    multi.serverId = rank / perServer;
    multi.urmaWorkspace = reinterpret_cast<uint64_t>(runtime.urma_workspace);
    multi.urmaJettyCount = runtime.urma_jetty_count;
    const uint64_t masks = CheckedHostMul(cfg.expert_per_rank, front.maskSlotBytes, "URMA mask block");
    const uint64_t counts = AlignUp(masks, 32U);
    const uint64_t preSum = AlignUp(CheckedAdd(counts, cfg.expert_per_rank * 4ULL, "URMA counts"), 32U);
    const uint64_t block = AlignUp(CheckedAdd(preSum, cfg.expert_per_rank * 4ULL, "URMA preSum"), 512U);
    if (block > UINT32_MAX)
        throw std::runtime_error("URMA metadata block exceeds WQE size field");
    multi.metadataCountOffsetBytes = static_cast<uint32_t>(counts);
    multi.metadataPreSumOffsetBytes = static_cast<uint32_t>(preSum);
    multi.metadataBlockBytes = block;
    uint64_t offset = AlignUp(
        CheckedAdd(
            front.preSumBeforeRankPeerOffset,
            AlignUp(CheckedHostMul(ranks, cfg.expert_per_rank * 4ULL, "preSum end"), 512U), "peer end"),
        512U);
    multi.metadataSendOffset = AllocateAlignedSection(offset, CheckedHostMul(ranks, block, "URMA send"), "URMA send");
    multi.metadataRecvOffset = AllocateAlignedSection(offset, CheckedHostMul(ranks, block, "URMA recv"), "URMA recv");
    multi.metadataReadyOffset =
        AllocateAlignedSection(offset, uint64_t(ranks) * kMegaMoeUrmaReadySlotBytes, "URMA front epoch");
    multi.startReadyOffset =
        AllocateAlignedSection(offset, uint64_t(ranks) * kMegaMoeUrmaReadySlotBytes, "URMA start epoch");
    multi.relaySourceStrideBytes = AlignUp(CheckedHostMul(cfg.m, front.packedRowStride, "URMA token rows"), 512U);
    multi.relayDataOffset = AllocateAlignedSection(
        offset, CheckedHostMul(multi.serverNum, multi.relaySourceStrideBytes, "URMA relay"), "URMA relay");
    multi.combineTxOwnerStrideBytes = AlignUp(
        CheckedHostMul(
            cfg.k, sizeof(uint16_t) * uint64_t(kMegaMoeUrmaCombineTxChunkRows) * kMegaMoeUrmaCombineTxSlotCount,
            "URMA TX slots"),
        512U);
    multi.combineTxStagingOffset = AllocateAlignedSection(
        offset, CheckedHostMul(ranks, multi.combineTxOwnerStrideBytes, "URMA TX owners"), "URMA TX owners");
    multi.transportReadyOffset =
        AllocateAlignedSection(offset, uint64_t(ranks) * kMegaMoeUrmaReadySlotBytes, "URMA transport epoch");
    multi.peerDataBytes = offset;
    if (runtime.hccl.WindowBytes() < MB_SIZE || offset > runtime.hccl.WindowBytes() - MB_SIZE) {
        throw std::runtime_error(
            "HCCL window too small for URMA: dataBytes=" + std::to_string(offset) +
            " windowBytes=" + std::to_string(runtime.hccl.WindowBytes()));
    }
    const uint64_t maxReceiveRows = std::min<uint64_t>(
        cfg.max_output_size,
        CheckedHostMul(CheckedHostMul(ranks, cfg.m, "URMA global tokens"), cfg.topk, "URMA global routes"));
    multi.combineStagingBytes = AlignUp(CheckedHostMul(maxReceiveRows, cfg.k * 2ULL, "URMA Combine workspace"), 512U);
    multi.combineStagingOffset =
        AllocateAlignedSection(result.workspace_bytes, multi.combineStagingBytes, "URMA Combine workspace");
}

} // namespace

const A5CoreTopology* FindA5CoreTopology(uint32_t effectiveAicNum)
{
    for (const A5CoreTopology& schedule : kA5CoreTopologies) {
        if (schedule.physicalAicNum == effectiveAicNum) {
            return &schedule;
        }
    }
    return nullptr;
}

MegaMoeBuildResult BuildMegaMoeTiling(const CaseConfig& cfg, const StandaloneRankRuntime& runtime)
{
    if (cfg.weight_bits != 8U && cfg.weight_bits != 4U) {
        throw std::runtime_error("unsupported weight precision");
    }
    const A5CoreTopology* schedule = FindA5CoreTopology(cfg.aic_num);
    if (schedule == nullptr) {
        throw std::runtime_error(
            "unsupported A5 AICore count " + std::to_string(cfg.aic_num) + "; supported counts are 28, 32, and 36");
    }
    const uint32_t maxDispatchRanks = std::min(kMegaMoeFixedDispatchGroupSize, schedule->physicalAicNum - 2U);
    if (cfg.world_size != static_cast<uint32_t>(runtime.hccl.world_size)) {
        throw std::runtime_error("case world size does not match HCCL world size");
    }
    if (runtime.hccl.world_size <= 0 || cfg.world_size > maxDispatchRanks) {
        throw std::runtime_error(
            "fixed-group dispatch requires a positive rank size no larger than " + std::to_string(maxDispatchRanks) +
            " for the selected topology");
    }
    const uint32_t expertCapacity = cfg.weight_bits == 4U ? kMegaMoeFixedMaxExperts : 32U;
    if (cfg.expert_per_rank < 2U || cfg.expert_per_rank > expertCapacity) {
        throw std::runtime_error("expert count exceeds runtime GMM policy capacity");
    }
    // Validate dimensions before any derived tiling or allocation.
    if (cfg.m == 0U || cfg.k == 0U || cfg.max_output_size == 0U || cfg.topk == 0U || cfg.topk > 32U)
        throw std::runtime_error("invalid M/K/TopK/maxOutputSize");
    RequireMxShape(cfg.k, cfg.n);
    RequireDispatchPackedRowCapacity(MxPackedRowStride(cfg.k));

    MegaMoeBuildResult result;
    result.block_dim = cfg.aic_num;
    result.tiling.megaMoeInfo = {
        .M = cfg.m,
        .K = cfg.k,
        .N = cfg.n,
        .expertPerRank = cfg.expert_per_rank,
        .topK = cfg.topk,
        .maxOutputSize = cfg.max_output_size,
    };
    result.tiling.runtimeInfo = {
        .remoteWindowContext = reinterpret_cast<uint64_t>(runtime.hccl.RemoteWindowContextPtr()),
        .rank = static_cast<uint32_t>(runtime.hccl.rank_id),
        .rankSize = static_cast<uint32_t>(runtime.hccl.world_size),
    };
    auto& fixed = result.tiling.fixedGroupTiling;
    fixed.physicalAicNum = schedule->physicalAicNum;
    // EP2/4/8 use floor(2*C/3) Dispatch AIV0s. Wider EP needs at least one per rank.
    fixed.dispatchGroupSize = std::max(schedule->DefaultDispatchAiv0Count(), cfg.world_size);
    const uint64_t frontWorkspaceBytes = PopulateFrontTiling(result.tiling.frontReorderTiling, cfg, runtime);
    PopulateDispatchBufferTiling(result.tiling.dispatchTiling, result.tiling.frontReorderTiling, cfg);
    const bool prioritySimd = !runtime.urma_enabled && result.tiling.frontReorderTiling.compactRouteIndexBytes != 0U &&
                              MegaMoeCombineUbBytes(cfg.world_size * cfg.expert_per_rank) <= kPriorityDispatchBase;
    if (cfg.weight_bits == 4U && !prioritySimd)
        throw std::runtime_error("A8W4 requires compact single-server MTE and AIV1 priority scheduling");
    if (result.tiling.frontReorderTiling.opsFrontCountSlots != 0U &&
        (!prioritySimd || result.tiling.frontReorderTiling.compactRouteIndexBytes != sizeof(int16_t)))
        throw std::runtime_error("OPS-style Front requires compact int16 route slots");
    if (prioritySimd) {
        auto& dispatch = result.tiling.dispatchTiling;
        dispatch.copyBufferUbOffset = kPriorityDispatchBase;
        const uint32_t indexBytes = result.tiling.frontReorderTiling.compactRouteIndexBytes;
        const uint64_t indexBatchBytes =
            AlignUp(static_cast<uint64_t>(dispatch.routeItemsPerBatch) * indexBytes, UB_ALIGN);
        const uint64_t prefixBytes =
            AlignUp(static_cast<uint64_t>(result.tiling.frontReorderTiling.expertNum) * sizeof(int32_t), 256U);
        const uint64_t countBytes = AlignUp(cfg.expert_per_rank * sizeof(int32_t), UB_ALIGN);
        const uint64_t budget = kPriorityDispatchEnd - kPriorityDispatchBase;
        const uint64_t fixedBytes = indexBatchBytes + prefixBytes + countBytes;
        const uint64_t slots = fixedBytes < budget ? (budget - fixedBytes) / dispatch.copyBufferBytes : 0U;
        dispatch.bufferCount = static_cast<uint32_t>(std::min<uint64_t>(kDispatchMaxBufferCount, slots));
        if (dispatch.bufferCount < kDispatchMinBufferCount)
            throw std::runtime_error("priority Dispatch cannot fit two packed token slots");
        dispatch.routeIndexUbOffset = dispatch.copyBufferUbOffset + dispatch.bufferCount * dispatch.copyBufferBytes;
        dispatch.cumsumUbOffset = static_cast<uint32_t>(dispatch.routeIndexUbOffset + indexBatchBytes);
        dispatch.expertCountUbOffset = static_cast<uint32_t>(dispatch.cumsumUbOffset + prefixBytes);
        if (dispatch.expertCountUbOffset + AlignUp(cfg.expert_per_rank * sizeof(int32_t), UB_ALIGN) >
            kPriorityDispatchEnd)
            throw std::runtime_error("priority Dispatch scratch overlaps reserved synchronization area");
    }
    if (prioritySimd && IsW8TunedFamily(cfg) &&
        result.tiling.frontReorderTiling.compactRouteIndexBytes == sizeof(int16_t)) {
        result.tiling.dispatchTiling.gmm1InputStrideBytes =
            static_cast<uint32_t>(AlignUp(result.tiling.frontReorderTiling.packedRowStride, 512U));
    }
    result.workspace_bytes = AllocatePipelineWorkspace(result.tiling, cfg, frontWorkspaceBytes);
    AllocateFixedGroupWorkspace(result.tiling, *schedule, cfg, result.workspace_bytes);
    PopulateUnpermuteTiling(result.tiling, cfg);
    PopulateMultiServerTiling(result, cfg, runtime);
    if (prioritySimd) {
        result.tiling.priorityCvOffset = AllocateAlignedSection(
            result.workspace_bytes,
            CheckedHostMul(cfg.aic_num, kPriorityCvSignalsPerCore * kPriorityCvSignalBytes, "priority CV readiness"),
            "priority CV readiness");
    }
    if (cfg.weight_bits == 4U) {
        result.tiling.a8w4L1 = BuildA8W4L1Layout(std::max(cfg.k, cfg.n / 2U));
        result.tiling.a8w4Gmm1OutputOffset = AllocateAlignedSection(
            result.workspace_bytes, CheckedHostMul(cfg.aic_num, kMegaMoeSwigluUbBytes, "W4 GMM1 output slots"),
            "W4 GMM1 output slots");
    }
    return result;
}
