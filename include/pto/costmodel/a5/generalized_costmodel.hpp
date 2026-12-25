/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COSTMODEL_A5_GENERALIZED_COSTMODEL_HPP
#define PTO_COSTMODEL_A5_GENERALIZED_COSTMODEL_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

#include <pto/costmodel/lightweight_costmodel_types.hpp>

namespace pto::mocker::lightweight::a5 {

inline constexpr uint64_t kA5BlockBytes = 32;
inline constexpr uint64_t kA5SectorBytes = 128;
inline constexpr uint64_t kA5UbCapacityBytes = 262144;
inline constexpr uint64_t kA5MaxMeasuredPipeBlocks = 16;
inline constexpr int64_t kA5MaxMeasuredSyncAllCores = 8;
inline constexpr uint64_t kA5OwnedSdmaPrefetchCycles = 7440;
inline constexpr uint64_t kA5ExternalSdmaPrefetchCycles = 7800;

inline constexpr uint64_t A5ElementBytesFromName(std::string_view dtype)
{
    if (dtype == "int8" || dtype == "uint8")
        return 1;
    if (dtype == "fp16" || dtype == "bf16" || dtype == "int16" || dtype == "uint16")
        return 2;
    if (dtype == "fp32" || dtype == "int32" || dtype == "uint32")
        return 4;
    if (dtype == "int64" || dtype == "uint64")
        return 8;
    return 0;
}

inline bool HasA5WarmProfile(const DefaultInputGeometry& g)
{
    return g.present && g.enabled && g.supported_layout && g.profile == DefaultInputProfile::WarmSameAddressApproximate;
}

inline bool ValidA5AssignedUbBounds(const OperandGeometry& ub, uint64_t bytes)
{
    if (!ub.has_address)
        return true;
    if (bytes == 0 || ub.rows <= 0 || ub.cols <= 0 || ub.address % kA5BlockBytes != 0 ||
        ub.address >= kA5UbCapacityBytes) {
        return false;
    }
    const uint64_t rows = static_cast<uint64_t>(ub.rows);
    const uint64_t cols = static_cast<uint64_t>(ub.cols);
    return rows <= kA5UbCapacityBytes / bytes && cols <= (kA5UbCapacityBytes - ub.address) / bytes / rows;
}

inline uint64_t EstimateA5NdLoadCycles(
    uint64_t rows, uint64_t cols, uint64_t ubCols, uint64_t gmStride, uint64_t bytes, bool l2Drop)
{
    constexpr double kCyclesPerBlock = 0.320;
    constexpr uint64_t kSmallBlocksCap = 16;
    constexpr uint64_t kMidBlocksCap = 64;
    constexpr uint64_t kSmallLoadCycles = 15;
    constexpr uint64_t kMidLoadCycles = 27;
    constexpr uint64_t kSectorBlocks = 4;
    constexpr uint64_t kSubBlockBytes = 16;
    constexpr uint64_t kWideStrideBytes = 512;

    const uint64_t rowBytes = cols * bytes;
    const uint64_t strideBytes = gmStride * bytes;
    const uint64_t pitch = (rowBytes + kA5BlockBytes - 1) / kA5BlockBytes;
    const uint64_t totalBlocks = rows * pitch;
    const bool dense = (rowBytes % kA5BlockBytes == 0) && (rows == 1 || (gmStride == cols && ubCols == cols));
    if (l2Drop) {
        return static_cast<uint64_t>(std::llround(std::max(
            300.0 + 0.048 * static_cast<double>(totalBlocks), kCyclesPerBlock * static_cast<double>(totalBlocks))));
    }
    if (dense || rows == 1) {
        if (totalBlocks <= kSmallBlocksCap)
            return kSmallLoadCycles;
        if (totalBlocks <= kMidBlocksCap)
            return kMidLoadCycles;
        return static_cast<uint64_t>(std::llround(
            std::max(static_cast<double>(kMidLoadCycles), kCyclesPerBlock * static_cast<double>(totalBlocks))));
    }
    const uint64_t sectorBlocks = ((pitch + kSectorBlocks - 1) / kSectorBlocks) * kSectorBlocks;
    const double bwCycles = kCyclesPerBlock * static_cast<double>(rows * sectorBlocks);
    if (rowBytes % kA5BlockBytes != 0) {
        if (strideBytes >= kWideStrideBytes)
            return static_cast<uint64_t>(std::llround(std::max(bwCycles, 3.0 * static_cast<double>(rows))));
        if (rowBytes % kSubBlockBytes != 0)
            return static_cast<uint64_t>(std::llround(std::max(bwCycles, 10.6 * static_cast<double>(rows))));
        return static_cast<uint64_t>(std::llround(std::max(bwCycles, 55.0 + 2.13 * static_cast<double>(rows))));
    }
    if (strideBytes >= kWideStrideBytes)
        return static_cast<uint64_t>(std::llround(std::max(static_cast<double>(kMidLoadCycles), bwCycles)));
    return static_cast<uint64_t>(
        std::llround(std::max({static_cast<double>(kMidLoadCycles), bwCycles, 3.0 * static_cast<double>(rows)})));
}

inline uint64_t EstimateA5NdStoreCycles(
    uint64_t rows, uint64_t cols, uint64_t ubCols, uint64_t gmStride, uint64_t bytes, bool l2Clean, bool atomicAdd)
{
    constexpr double kStoreBaseCycles = 34.0;
    constexpr double kStoreBytesPerCycle = 128.0;
    constexpr uint64_t kSectorBlocks = 4;
    constexpr uint64_t kSubBlockBytes = 16;
    constexpr uint64_t kNarrowStrideBytes = 64;
    constexpr uint64_t kWideStrideBytes = 512;

    const uint64_t rowBytes = cols * bytes;
    const uint64_t strideBytes = gmStride * bytes;
    const uint64_t pitch = (rowBytes + kA5BlockBytes - 1) / kA5BlockBytes;
    const uint64_t totalBlocks = rows * pitch;
    const uint64_t totalBytes = rows * rowBytes;
    const bool dense = (rowBytes % kA5BlockBytes == 0) && (rows == 1 || (gmStride == cols && ubCols == cols));
    const double streamCycles = kStoreBaseCycles + static_cast<double>(totalBytes) / kStoreBytesPerCycle;
    if (l2Clean) {
        return static_cast<uint64_t>(
            std::llround(std::max(314.0 + 0.045 * static_cast<double>(totalBlocks), streamCycles)));
    }
    if (atomicAdd) {
        const double atomicFloor = bytes <= sizeof(uint16_t) ? 91.0 : 76.0;
        return static_cast<uint64_t>(std::llround(std::max(atomicFloor, streamCycles)));
    }
    if (dense) {
        return static_cast<uint64_t>(std::llround(streamCycles));
    }
    const uint64_t sectorBytes = ((pitch + kSectorBlocks - 1) / kSectorBlocks) * kA5SectorBytes;
    const double bwCycles = kStoreBaseCycles + static_cast<double>(rows * sectorBytes) / kStoreBytesPerCycle;
    if (rowBytes % kA5BlockBytes != 0) {
        if (strideBytes >= kWideStrideBytes)
            return static_cast<uint64_t>(std::llround(std::max(200.0, bwCycles)));
        if (rowBytes % kSubBlockBytes != 0 || strideBytes <= kNarrowStrideBytes)
            return static_cast<uint64_t>(std::llround(std::max(412.0, bwCycles)));
        return static_cast<uint64_t>(std::llround(std::max(221.0, bwCycles)));
    }
    return static_cast<uint64_t>(std::llround(std::max(202.0, bwCycles)));
}

inline bool TryEstimateA5WarmNdTransfer(const CostModelInput& input, uint64_t& cycles)
{
    const std::string_view form = input.a5_op_params;
    const bool loadWarm = form == "nd_warm_load" || form == "nd_warm_load_b64";
    const bool loadDrop = form == "nd_l2drop_load" || form == "nd_l2drop_load_b64";
    const bool storeWarm = form == "nd_warm_store" || form == "nd_warm_store_b64";
    const bool storeClean = form == "nd_l2clean_store" || form == "nd_l2clean_store_b64";
    const bool storeAtomic = form == "nd_atomic_add_store";
    const bool isLoad = loadWarm || loadDrop;
    const bool isStore = storeWarm || storeClean || storeAtomic;
    if (!isLoad && !isStore)
        return false;
    if ((isLoad && input.op != PtoOpcode::TLOAD) || (isStore && input.op != PtoOpcode::TSTORE))
        return false;
    const auto& g = input.default_input;
    if (!HasA5WarmProfile(g))
        return false;
    const bool wide = form == "nd_warm_load_b64" || form == "nd_l2drop_load_b64" || form == "nd_warm_store_b64" ||
                      form == "nd_l2clean_store_b64";
    uint64_t bytes = sizeof(uint64_t);
    if (!wide && (!TryGetDTypeSizeBytes(input.dtype, bytes) || bytes == 0 || bytes > sizeof(uint32_t)))
        return false;
    const auto& ub = isStore ? g.src : g.dst;
    const auto& gm = isStore ? g.dst : g.src;
    if (!gm.has_address || gm.address == 0 || gm.address % kA5BlockBytes != 0 || gm.valid_rows <= 0 ||
        gm.valid_cols <= 0 || gm.row_stride < gm.valid_cols || ub.rows <= 0 || ub.cols <= 0 || ub.valid_rows <= 0 ||
        ub.valid_cols <= 0 || ub.valid_rows > ub.rows || ub.valid_cols > ub.cols || gm.valid_rows != ub.valid_rows ||
        gm.valid_cols != ub.valid_cols || (static_cast<uint64_t>(ub.cols) * bytes) % kA5BlockBytes != 0) {
        return false;
    }
    if (!ValidA5AssignedUbBounds(ub, bytes))
        return false;
    const uint64_t rows = static_cast<uint64_t>(ub.valid_rows);
    const uint64_t cols = static_cast<uint64_t>(ub.valid_cols);
    const uint64_t ubCols = static_cast<uint64_t>(ub.cols);
    const uint64_t gmStride = static_cast<uint64_t>(gm.row_stride);
    const bool dense = ((cols * bytes) % kA5BlockBytes == 0) && (rows == 1 || (gmStride == cols && ubCols == cols));
    // L2 bypass and AtomicAdd profiles are calibrated only on dense 32B-aligned ND transfers.
    if ((loadDrop || storeClean || storeAtomic) && !dense)
        return false;
    cycles = isStore ? EstimateA5NdStoreCycles(rows, cols, ubCols, gmStride, bytes, storeClean, storeAtomic) :
                       EstimateA5NdLoadCycles(rows, cols, ubCols, gmStride, bytes, loadDrop);
    return cycles > 0;
}

inline bool TryEstimateA5WarmPrefetchCycles(const CostModelInput& input, uint64_t& cycles)
{
    if (input.op != PtoOpcode::TPREFETCH)
        return false;
    const auto& g = input.default_input;
    const bool wide = input.a5_op_params == "nd_warm_b64";
    if ((!wide && input.a5_op_params != "nd_warm") || !HasA5WarmProfile(g))
        return false;
    uint64_t bytes = sizeof(uint64_t);
    if (!wide && (!TryGetDTypeSizeBytes(input.dtype, bytes) || bytes == 0 || bytes > sizeof(uint32_t)))
        return false;
    const auto& tile = g.dst;
    const auto& gm = g.src;
    if (!gm.has_address || gm.address == 0 || gm.address % kA5BlockBytes != 0 || tile.rows <= 0 || tile.cols <= 0 ||
        gm.valid_rows <= 0 || gm.valid_cols <= 0 || gm.row_stride < gm.valid_cols ||
        (static_cast<uint64_t>(tile.cols) * bytes) % kA5BlockBytes != 0 || !ValidA5AssignedUbBounds(tile, bytes)) {
        return false;
    }
    const uint64_t tileRows = static_cast<uint64_t>(tile.rows);
    const uint64_t tileCols = static_cast<uint64_t>(tile.cols);
    const uint64_t gmRows = static_cast<uint64_t>(gm.valid_rows);
    const uint64_t gmCols = static_cast<uint64_t>(gm.valid_cols);
    const uint64_t gmStride = static_cast<uint64_t>(gm.row_stride);
    if (gmRows > UINT64_MAX / gmCols || tileRows > UINT64_MAX / tileCols)
        return false;
    // Mirror a5/TPrefetch.hpp: single copy when the full GM slice fits in tileBytes;
    // otherwise pipelined tile-sized row/column chunks with explicit tail chunks.
    if (gmRows * gmCols <= tileRows * tileCols) {
        cycles = EstimateA5NdLoadCycles(gmRows, gmCols, gmCols, gmStride, bytes, false);
        return cycles > 0;
    }
    constexpr uint64_t kSectorBlocks = 4;
    constexpr double kCyclesPerBlock = 0.320;
    const uint64_t nRowChunks = (gmRows + tileRows - 1) / tileRows;
    const uint64_t nColChunks = (gmCols + tileCols - 1) / tileCols;
    const uint64_t fullRowChunks = gmRows / tileRows;
    const uint64_t tailRows = gmRows % tileRows;
    const uint64_t fullColChunks = gmCols / tileCols;
    const uint64_t tailCols = gmCols % tileCols;
    double issueCycles = 0.0;
    if (nRowChunks == 1) {
        constexpr double kFullChunkIssue = 16.0;
        constexpr double kSmallChunkIssue = 6.0;
        const double fullCost = (tileCols * bytes >= kA5SectorBytes) ? kFullChunkIssue : kSmallChunkIssue;
        const double tailCost = (tailCols * bytes >= kA5SectorBytes) ? kFullChunkIssue : kSmallChunkIssue;
        issueCycles = static_cast<double>(fullColChunks) * fullCost + (tailCols > 0 ? tailCost : 0.0);
    } else {
        constexpr double kChunk2dBase = 25.0;
        constexpr double kChunk2dPerRow = 0.25;
        issueCycles = static_cast<double>(fullRowChunks * nColChunks) *
                      (kChunk2dBase + kChunk2dPerRow * static_cast<double>(tileRows));
        if (tailRows > 0) {
            issueCycles +=
                static_cast<double>(nColChunks) * (kChunk2dBase + kChunk2dPerRow * static_cast<double>(tailRows));
        }
    }
    const uint64_t rowBytes = gmCols * bytes;
    const uint64_t pitch = (rowBytes + kA5BlockBytes - 1) / kA5BlockBytes;
    const bool dense = (gmStride == gmCols) && (rowBytes % kA5BlockBytes == 0);
    const uint64_t effBlocks = dense ? pitch : (((pitch + kSectorBlocks - 1) / kSectorBlocks) * kSectorBlocks);
    const double bwCycles = kCyclesPerBlock * static_cast<double>(gmRows * effBlocks);
    cycles = static_cast<uint64_t>(std::llround(std::max(issueCycles, bwCycles)));
    return cycles > 0;
}

inline uint64_t EstimateA5WarmColumnCycles(bool nz, bool store, uint64_t blocks)
{
    constexpr uint64_t kNzStoreFloor = 195;
    constexpr uint64_t kNzLoadShortCap = 16;
    constexpr uint64_t kNzLoadShortFloor = 25;
    constexpr uint64_t kNzLoadLongFloor = 38;
    constexpr uint64_t kLoadSlopeNum = 32;
    constexpr uint64_t kPercentDen = 100;
    constexpr uint64_t kPercentHalf = 50;
    constexpr uint64_t kDnLargeStoreThreshold = 640;
    constexpr uint64_t kDnMidStoreThreshold = 256;
    constexpr uint64_t kDnLargeStoreBase = 34;
    constexpr uint64_t kDnMidStoreBase = 198;
    constexpr uint64_t kDnMidStoreSlope = 15;
    constexpr uint64_t kDnSmallStorePeak = 232;
    constexpr uint64_t kDnShortLoadFloor = 18;
    constexpr uint64_t kDnMidLoadFloor = 37;
    constexpr uint64_t kDnLongLoadFloor = 27;

    if (nz) {
        if (store)
            return std::max(kNzStoreFloor, (blocks + 2) / 4);
        return std::max(
            blocks <= kNzLoadShortCap ? kNzLoadShortFloor : kNzLoadLongFloor,
            (kLoadSlopeNum * blocks + kPercentHalf) / kPercentDen);
    }
    if (!store) {
        const bool shortLoad = blocks <= 8 || (blocks >= 13 && blocks <= 16);
        const uint64_t floorCyc =
            shortLoad ? kDnShortLoadFloor : (blocks >= 25 && blocks <= 28 ? kDnMidLoadFloor : kDnLongLoadFloor);
        return std::max(floorCyc, (kLoadSlopeNum * blocks + kPercentHalf) / kPercentDen);
    }
    if (blocks > kDnLargeStoreThreshold)
        return kDnLargeStoreBase + (blocks + 2) / 4;
    if (blocks > kDnMidStoreThreshold)
        return kDnMidStoreBase + (kDnMidStoreSlope * (blocks - kDnMidStoreThreshold) + kPercentHalf) / kPercentDen;
    return (blocks > 8 && blocks < 16) ? kDnSmallStorePeak : kNzStoreFloor;
}

inline bool TryEstimateA5WarmColumnTransfer(const CostModelInput& input, uint64_t& cycles)
{
    const std::string_view form = input.a5_op_params;
    const bool dn = form == "dn_warm" || form == "dn_warm_b64";
    const bool nz = form == "nz_warm";
    if (!dn && !nz)
        return false;
    const bool store = input.op == PtoOpcode::TSTORE;
    const auto& g = input.default_input;
    if ((!store && input.op != PtoOpcode::TLOAD) || !HasA5WarmProfile(g))
        return false;
    const bool wide = form == "dn_warm_b64";
    uint64_t bytes = sizeof(uint64_t);
    if (!wide && (!TryGetDTypeSizeBytes(input.dtype, bytes) || bytes == 0 || bytes > sizeof(uint32_t)))
        return false;
    const auto& tile = store ? g.src : g.dst;
    const auto& gm = store ? g.dst : g.src;
    if (!gm.has_address || gm.address == 0 || gm.address % kA5BlockBytes != 0 || tile.rows <= 0 ||
        tile.valid_rows <= 0 || tile.valid_cols <= 0 || tile.valid_rows > tile.rows || tile.valid_cols > tile.cols ||
        !ValidA5AssignedUbBounds(tile, bytes)) {
        return false;
    }
    const uint64_t totalBytes = static_cast<uint64_t>(tile.valid_rows) * static_cast<uint64_t>(tile.valid_cols) * bytes;
    if (totalBytes % kA5BlockBytes != 0)
        return false;
    cycles = EstimateA5WarmColumnCycles(nz, store, totalBytes / kA5BlockBytes);
    return cycles > 0;
}

inline uint64_t EstimateA5IsolatedPopCycles(uint64_t rows, uint64_t blocks)
{
    constexpr uint64_t kWidePopFloor = 26;
    constexpr uint64_t kWidePopRatePerBlock = 32;
    constexpr uint64_t kPercentDen = 100;
    constexpr uint64_t kPercentHalf = 50;
    if (blocks > kA5MaxMeasuredPipeBlocks)
        return std::max(kWidePopFloor, (rows * blocks * kWidePopRatePerBlock + kPercentHalf) / kPercentDen);

    constexpr uint64_t kRate[16] = {100, 100, 100, 128, 200, 200, 224, 256, 384, 384, 448, 384, 512, 512, 576, 512};
    constexpr uint64_t kFloor[16] = {27, 27, 27, 28, 28, 28, 28, 49, 95, 85, 85, 70, 77, 72, 74, 26};
    uint64_t startup = kFloor[blocks - 1];
    if (rows == 1)
        startup = (blocks >= 9 && blocks <= 12) ? 27 : 18;
    else if (rows <= 7 && blocks <= 3 && rows * blocks <= 10)
        startup = 18;
    else if (rows < 7 && blocks > 8 && blocks < 16)
        startup = (87 * startup + kPercentHalf) / kPercentDen;
    return std::max(startup, (rows * kRate[blocks - 1] + kPercentHalf) / kPercentDen);
}

inline uint64_t EstimateA5SplitPipeCycles(bool push, uint64_t rows, uint64_t blocks)
{
    constexpr uint64_t kBlocksPerSeg = 4;
    constexpr uint64_t kSegThreshold = 162;
    constexpr uint64_t kPushSegBase = 34;
    constexpr uint64_t kPushPartialPenalty = 26;
    const uint64_t segments = (blocks + kBlocksPerSeg - 1) / kBlocksPerSeg;
    const bool partial = blocks % kBlocksPerSeg == 3;
    const size_t idx = static_cast<size_t>(std::min(blocks, kA5MaxMeasuredPipeBlocks) - 1);

    if (!push) {
        constexpr uint64_t kStartup[16] = {170, 92, 82, 50, 60, 49, 49, 28, 49, 48, 48, 38, 48, 37, 37, 26};
        if (rows == 1)
            return (blocks >= 9 && blocks <= 12) ? 27 : 18;
        const uint64_t rate = 128 * segments + (partial ? 64 : 0);
        uint64_t floorCyc = kStartup[idx];
        if (blocks <= 3)
            floorCyc = std::min(floorCyc, 9 + 10 * rows);
        return std::max(floorCyc, (rows * rate + 50) / 100);
    }
    constexpr uint64_t kStartup[16] = {480, 230, 233, 196, 227, 214, 217, 195, 214, 210, 205, 196, 206, 206, 211, 198};
    if (rows == 1)
        return blocks <= 8 ? 190 : 220;
    if (rows * segments > kSegThreshold)
        return kPushSegBase + rows * segments + (partial ? kPushPartialPenalty : 0);
    if (blocks >= kA5MaxMeasuredPipeBlocks)
        return std::max<uint64_t>(198, 162 + (13 * rows * blocks + 50) / 100);
    return kStartup[idx];
}

inline uint64_t EstimateA5IsolatedPipeCycles(bool push, const DefaultInputGeometry& g, uint64_t bytes)
{
    constexpr uint64_t kBlocksPerSeg = 4;
    constexpr uint64_t kSegThreshold = 162;
    constexpr uint64_t kPushSegBase = 34;
    constexpr uint64_t kPushFloor = 198;
    constexpr uint64_t kPushShortBase = 161;
    constexpr uint64_t kPushShortSlope = 141;
    constexpr uint64_t kMilliDen = 1000;
    constexpr uint64_t kMilliHalf = 500;

    const auto& ub = push ? g.src : g.dst;
    const auto& gm = push ? g.dst : g.src;
    if (!HasA5WarmProfile(g) || bytes == 0 || bytes > sizeof(uint64_t) || !gm.has_address || ub.valid_rows <= 0 ||
        ub.valid_cols <= 0 || (static_cast<uint64_t>(ub.valid_cols) * bytes) % kA5BlockBytes != 0 ||
        !ValidA5AssignedUbBounds(ub, bytes)) {
        return 0;
    }
    const uint64_t blocks = (static_cast<uint64_t>(ub.valid_cols) * bytes) / kA5BlockBytes;
    const uint64_t rows = static_cast<uint64_t>(ub.valid_rows);
    if (gm.row_stride > gm.cols)
        return EstimateA5SplitPipeCycles(push, rows, blocks);
    if (!push)
        return EstimateA5IsolatedPopCycles(rows, blocks);
    const uint64_t segments = rows * ((blocks + kBlocksPerSeg - 1) / kBlocksPerSeg);
    if (segments > kSegThreshold)
        return kPushSegBase + segments;
    return std::max(kPushFloor, kPushShortBase + (kPushShortSlope * rows * blocks + kMilliHalf) / kMilliDen);
}

inline uint64_t EstimateA5ByteScatterRate(uint64_t rows, uint64_t pitch)
{
    struct Profile {
        int onsetBytes;
        int peakRate;
        int rampPercent;
        int steadyRate;
        int alignedPenalty;
        int decayPercent;
    };
    constexpr Profile kProfiles[8] = {
        {128, 50, 0, 48, 0, 0},      {104, 70, 0, 55, 14, 36},    {88, 106, 0, 75, 31, 122},
        {74, 130, 30, 95, 29, 144},  {68, 138, 57, 106, 25, 192}, {64, 146, 71, 114, 23, 250},
        {60, 151, 79, 122, 16, 200}, {56, 158, 83, 127, 13, 200},
    };
    const uint64_t clampedRows = std::min<uint64_t>(rows, 8);
    const auto& p = kProfiles[clampedRows - 1];
    if (pitch <= kA5SectorBytes) {
        const int start = 44 + 3 * static_cast<int>(clampedRows);
        const int width = static_cast<int>(pitch);
        const int delta = std::max(0, width - p.onsetBytes);
        const int ramp = std::min(delta, static_cast<int>(kA5SectorBytes) - width) * p.rampPercent;
        const int scale = 100 * delta * (p.peakRate - start) / (static_cast<int>(kA5SectorBytes) + 1 - p.onsetBytes);
        return static_cast<uint64_t>(std::min(p.peakRate, start + (scale + ramp + 50) / 100));
    }
    const int offset = static_cast<int>(pitch % kA5SectorBytes);
    const int distance = std::min(offset, static_cast<int>(kA5SectorBytes) - offset);
    const int penalty = std::max(0, 100 * p.alignedPenalty - p.decayPercent * distance);
    return static_cast<uint64_t>(p.steadyRate + (penalty + 50) / 100 + (distance == 64 && clampedRows >= 3 ? 10 : 0));
}

inline uint64_t EstimateA5ScatterRowCycles(uint64_t rows, uint64_t cols, uint64_t bytes)
{
    constexpr uint64_t kHalfRates[8] = {49, 55, 60, 67, 73, 83, 94, 100};
    const uint64_t pitch = cols * bytes;
    const uint64_t offset = pitch % kA5SectorBytes;
    const bool nearBoundary = offset <= 8 || offset >= 120;
    const uint64_t setup = 510 + 85 * rows - (pitch <= kA5BlockBytes && bytes <= 2 ? 100 : 0);
    if (bytes == sizeof(uint32_t)) {
        const uint64_t aligned = (offset == 0 && rows >= 7) ? 14 : 0;
        return setup + cols * (44 + aligned) + (12 * rows * cols + 2) / 5;
    }
    if (bytes == sizeof(uint16_t)) {
        const uint64_t clamped = std::min<uint64_t>(rows, 8);
        uint64_t rate = kHalfRates[clamped - 1];
        if (nearBoundary && clamped >= 4)
            rate += (offset == 0) ? 22 : 11;
        if (pitch <= 96 && clamped >= 3)
            rate = std::min(rate, 40 + 3 * clamped + (22 * pitch) / 100);
        if (pitch >= 96 && pitch <= kA5SectorBytes && clamped >= 6)
            rate += 11;
        return setup + cols * rate;
    }
    return setup + cols * EstimateA5ByteScatterRate(rows, pitch);
}

inline uint64_t EstimateA5TableCycles(
    bool scatter, bool element, bool direct, bool atomic, const DefaultInputGeometry& g, uint64_t bytes)
{
    const bool validIdx = g.index_dtype == DType::Int32 || g.index_dtype == DType::Uint32;
    if (!g.present || !g.enabled || !g.supported_layout || g.profile != DefaultInputProfile::IdentityBlocks ||
        !validIdx || bytes == 0 || bytes > sizeof(uint32_t)) {
        return 0;
    }
    const auto& tile = scatter ? g.src : g.dst;
    const auto& table = scatter ? g.dst : g.src;
    if (!table.has_address || table.valid_rows <= 0 || table.valid_cols <= 0 || table.row_stride < table.valid_cols ||
        tile.valid_rows <= 0 || tile.valid_cols <= 0 || !ValidA5AssignedUbBounds(tile, bytes) ||
        !ValidA5AssignedUbBounds(g.index, sizeof(uint32_t))) {
        return 0;
    }
    const uint64_t rows = static_cast<uint64_t>(tile.valid_rows);
    const uint64_t cols = static_cast<uint64_t>(tile.valid_cols);
    if (element) {
        if (g.index.valid_rows != tile.valid_rows || g.index.valid_cols != tile.valid_cols)
            return 0;
    } else if (table.valid_cols < tile.valid_cols || g.index.valid_rows != 1 || g.index.valid_cols < tile.valid_rows) {
        return 0;
    }
    if (scatter && (direct || atomic)) {
        const uint64_t count = rows * cols;
        if (atomic) {
            if (bytes < sizeof(uint16_t))
                return 0;
            const double base = element ? 341.0 : 368.0;
            const double perElem = bytes <= sizeof(uint16_t) ? 0.586 : 0.257;
            return static_cast<uint64_t>(std::llround(base + perElem * static_cast<double>(count)));
        }
        const double base = element ? 280.0 : 301.0;
        return static_cast<uint64_t>(std::llround(base + 0.18 * static_cast<double>(count)));
    }
    if (element) {
        const uint64_t count = rows * cols;
        if (scatter)
            return 450 + 201 * count;
        const uint64_t extra = count > 128 ? count - 128 : 0;
        const uint64_t base = bytes == sizeof(uint32_t) ? 325 : 333;
        const uint64_t rate = bytes == sizeof(uint32_t) ? 24 : 28;
        return base + (14 * count + rate * extra + 50) / 100;
    }
    if (scatter)
        return EstimateA5ScatterRowCycles(rows, cols, bytes);
    const uint64_t groups = rows * ((cols + kA5BlockBytes - 1) / kA5BlockBytes);
    if (groups <= 4)
        return 480;
    if (groups <= 8)
        return 540;
    if (groups <= 32)
        return 320 + 26 * groups;
    return 1010 + (44 * groups + 5) / 10;
}

inline uint64_t EstimateA5SyncAllCycles(std::string_view tag, int64_t participants)
{
    // Calibrated on Ascend950DT_9574 for 1..8 participating cores; reject unmeasured extrapolation.
    if (participants <= 0 || participants > kA5MaxMeasuredSyncAllCores)
        return 0;
    const double c = static_cast<double>(participants);
    if (tag == "hard_aiv")
        return participants == 1 ? 126 : static_cast<uint64_t>(std::llround(221.0 + 1.5 * c));
    if (tag == "hard_aic")
        return participants == 1 ? 121 : static_cast<uint64_t>(std::llround(219.0 + 0.85 * c));
    if (tag == "soft_aiv") {
        if (participants == 1)
            return 1014;
        return static_cast<uint64_t>(std::llround(participants <= 4 ? 621.0 * c - 35.0 : 758.0 * c - 583.0));
    }
    if (tag == "soft_aic") {
        if (participants == 1)
            return 992;
        return static_cast<uint64_t>(std::llround(participants <= 4 ? 562.0 * c + 82.0 : 653.0 * c - 282.0));
    }
    return 0;
}

inline uint64_t EstimateA5DebugPrintCycles(std::string_view dtype, int rows, int cols, std::string_view tag)
{
    constexpr uint64_t kHeaderCycles = 23000;
    constexpr uint64_t kRowCycles = 350;
    const uint64_t bytes = A5ElementBytesFromName(dtype);
    if (tag != "debug_nd_default" || rows <= 0 || cols <= 0 || bytes == 0 || bytes > sizeof(uint32_t) ||
        dtype == "bf16")
        return 0;
    const uint64_t perElem = dtype == "fp16"   ? 6025 :
                             dtype == "fp32"   ? 5675 :
                             dtype == "int8"   ? 5054 :
                             dtype == "int16"  ? 4893 :
                             dtype == "int32"  ? 4705 :
                             dtype == "uint32" ? 4062 :
                                                 4195;
    return kHeaderCycles + kRowCycles * static_cast<uint64_t>(rows) +
           perElem * static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
}

inline uint64_t EstimateA5UnmappedIssue(
    std::string_view op, int rows, int cols, std::string_view srcDtype, std::string_view dstDtype, int64_t participants,
    const DefaultInputGeometry& geom, std::string_view tag, DefaultInputProfile& outProfile)
{
    outProfile = DefaultInputProfile::None;
    if (op == "SYNCALL")
        return EstimateA5SyncAllCycles(tag, participants);
    if (op == "TPRINT")
        return EstimateA5DebugPrintCycles(srcDtype, rows, cols, tag);
    if (op == "TPREFETCH_ASYNC") {
        const uint64_t bytes = A5ElementBytesFromName(srcDtype);
        const auto& src = geom.src;
        if (!HasA5WarmProfile(geom) || bytes == 0 || src.rows != 1 || src.valid_rows != 1 || src.valid_cols <= 0 ||
            !src.has_address || (static_cast<uint64_t>(src.valid_cols) * bytes) % kA5BlockBytes != 0) {
            return 0;
        }
        const uint64_t cyc = tag == "sdma_reused_owned"    ? kA5OwnedSdmaPrefetchCycles :
                             tag == "sdma_reused_external" ? kA5ExternalSdmaPrefetchCycles :
                                                             0;
        if (cyc > 0)
            outProfile = geom.profile;
        return cyc;
    }
    if (op == "TPUSH" || op == "TPOP") {
        const bool isIso = tag == "vec_fifo_isolated" || tag == "vec_fifo_isolated_b64";
        if (!isIso)
            return 0;
        const uint64_t bytes = tag == "vec_fifo_isolated_b64" ? sizeof(uint64_t) : A5ElementBytesFromName(srcDtype);
        const uint64_t cyc = EstimateA5IsolatedPipeCycles(op == "TPUSH", geom, bytes);
        if (cyc > 0)
            outProfile = geom.profile;
        return cyc;
    }
    if (op == "MGATHER" || op == "MSCATTER") {
        const bool isScatter = op == "MSCATTER";
        const bool elemLast = tag == "table_element";
        const bool rowLast = tag == "table_row";
        const bool elemDirect = isScatter && tag == "table_element_direct";
        const bool rowDirect = isScatter && tag == "table_row_direct";
        const bool elemAtomic = isScatter && tag == "table_element_atomic";
        const bool rowAtomic = isScatter && tag == "table_row_atomic";
        if (!elemLast && !rowLast && !elemDirect && !rowDirect && !elemAtomic && !rowAtomic)
            return 0;
        const std::string_view dataDtype =
            (op == "MGATHER" && !dstDtype.empty() && dstDtype != "unknown") ? dstDtype : srcDtype;
        const uint64_t bytes = A5ElementBytesFromName(dataDtype);
        const bool element = elemLast || elemDirect || elemAtomic;
        const bool direct = elemDirect || rowDirect;
        const bool atomic = elemAtomic || rowAtomic;
        const uint64_t cyc = EstimateA5TableCycles(isScatter, element, direct, atomic, geom, bytes);
        if (cyc > 0)
            outProfile = geom.profile;
        return cyc;
    }
    return 0;
}

} // namespace pto::mocker::lightweight::a5

#endif // PTO_COSTMODEL_A5_GENERALIZED_COSTMODEL_HPP
