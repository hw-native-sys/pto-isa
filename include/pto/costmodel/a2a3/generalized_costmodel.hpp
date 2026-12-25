/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COSTMODEL_A2A3_GENERALIZED_COSTMODEL_HPP
#define PTO_COSTMODEL_A2A3_GENERALIZED_COSTMODEL_HPP

#include <algorithm>
#include <cstdint>
#include <string_view>

#include <pto/costmodel/lightweight_costmodel_types.hpp>

namespace pto::mocker::a2a3_fit {

inline constexpr uint64_t kBlockBytes = 32;
inline constexpr uint64_t kSegmentBytes = 64;
inline constexpr uint64_t kRepeatBytes = 256;
inline constexpr uint64_t kBlocksPerSectorPeriod = 16;
inline constexpr uint64_t kBlocksPerWaveGroup = 64;
inline constexpr uint64_t kSmallSectorCap = 4;
inline constexpr uint64_t kHalfSectorBlocks = 8;
inline constexpr uint64_t kThreeQuarterSectorBlocks = 12;
inline constexpr uint64_t kQuantPreCycles = 2;
inline constexpr uint64_t kFpcCycles = 1;
inline constexpr uint64_t kImgManualConfigCycles = 1;
inline constexpr uint64_t kSingleParticipantSoftSyncCycles = 686;
inline constexpr uint64_t kOwnedSdmaPrefetchCycles = 4273;
inline constexpr uint64_t kExternalSdmaPrefetchCycles = 4363;
inline constexpr uint64_t kDebugPrintHeaderCycles = 12100;
inline constexpr uint64_t kDebugPrintPerElemCycles = 2780;

inline constexpr uint64_t ElementBytesFromName(std::string_view dtype)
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

inline uint64_t UnalignedQuantTenths(uint64_t cols, bool asym)
{
    constexpr uint64_t kBlock32 = 32;
    constexpr uint64_t kBlock16 = 16;
    constexpr uint64_t kBlock8 = 8;
    constexpr uint64_t kSub8[2] = {281, 352};
    constexpr uint64_t kSub16[2] = {165, 181};
    constexpr uint64_t kSub32[2] = {107, 125};
    constexpr uint64_t kAligned32[2] = {47, 65};
    const size_t idx = asym ? 1 : 0;
    if (cols % kBlock8 != 0)
        return kSub8[idx];
    if (cols % kBlock16 != 0)
        return kSub16[idx];
    if (cols % kBlock32 != 0)
        return kSub32[idx];
    return kAligned32[idx];
}

inline uint64_t EstimateRowQuantCycles(uint64_t rows, uint64_t cols, bool asym)
{
    constexpr uint64_t kFp32PerRepeat = 64;
    constexpr uint64_t kTenths = 10;
    constexpr uint64_t kRoundHalf = 5;
    constexpr uint64_t kFloor[2] = {162, 190};
    constexpr uint64_t kAlignedSetup[2] = {104, 125};
    constexpr uint64_t kAlignedBase[2] = {309, 333};
    constexpr uint64_t kAlignedStep[2] = {33, 67};
    constexpr uint64_t kUnalignedSetup[2] = {139, 182};
    constexpr uint64_t kUnalignedStep[2] = {305, 330};

    // Generalize 910B1 row-quantization calibration across arbitrary FP32 repeat counts.
    const size_t idx = asym ? 1 : 0;
    const uint64_t repeats = (cols + kFp32PerRepeat - 1) / kFp32PerRepeat;
    const bool aligned = cols % kFp32PerRepeat == 0;
    const uint64_t setup = aligned ? kAlignedSetup[idx] : kUnalignedSetup[idx];
    const uint64_t tenths = aligned ? (kAlignedBase[idx] + (repeats - 1) * kAlignedStep[idx]) :
                                      (UnalignedQuantTenths(cols, asym) + (repeats - 1) * kUnalignedStep[idx]);
    return std::max(kFloor[idx], setup + (tenths * rows + kRoundHalf) / kTenths);
}

inline uint64_t EstimateVectorSequenceCycles(uint64_t cols, bool narrow, bool down)
{
    constexpr uint64_t kShortBase[2] = {170, 240};
    constexpr uint64_t kShortDownDelta = 45;
    constexpr uint64_t kShortUnalignedDelta = 20;
    constexpr uint64_t kDownBase[2] = {209, 281};
    constexpr uint64_t kDownPartialDelta = 42;
    constexpr uint64_t kDownRepeatSlope = 3;
    constexpr int64_t kUpBase[2] = {167, 239};
    constexpr int64_t kUpPartialDelta = 28;
    constexpr int64_t kUpAltBase[2] = {-106, 77};
    constexpr int64_t kUpAltSlope = 6;
    constexpr int64_t kUpAltPartialDelta = 11;

    const size_t idx = narrow ? 1 : 0;
    const uint64_t totalBytes = cols * (narrow ? sizeof(int16_t) : sizeof(int32_t));
    const int64_t repeats = static_cast<int64_t>(totalBytes / kRepeatBytes);
    const int64_t partial = (totalBytes % kRepeatBytes != 0) ? 1 : 0;
    if (repeats == 0) {
        const uint64_t unaligned = (totalBytes % kBlockBytes != 0) ? 1 : 0;
        return kShortBase[idx] + (down ? kShortDownDelta : 0) + kShortUnalignedDelta * unaligned;
    }
    if (down) {
        return kDownBase[idx] + kDownPartialDelta * static_cast<uint64_t>(partial) +
               kDownRepeatSlope * static_cast<uint64_t>(repeats);
    }
    const int64_t branchA = kUpBase[idx] + repeats + kUpPartialDelta * partial;
    const int64_t branchB = kUpAltBase[idx] + kUpAltSlope * repeats + kUpAltPartialDelta * partial;
    return static_cast<uint64_t>(std::max(branchA, branchB));
}

inline bool TryEstimateSequenceCycles(const lightweight::CostModelInput& input, uint64_t& cycles)
{
    constexpr uint64_t kScalarBase = 6;
    constexpr uint64_t kNarrowSlopeNum = 513;
    constexpr uint64_t kNarrowSlopeDen = 200;
    constexpr uint64_t kNarrowRound = 100;
    constexpr uint64_t kWideSlope = 2;

    const auto isSeq = [](lightweight::DType dt) {
        return dt == lightweight::DType::Int16 || dt == lightweight::DType::Uint16 || dt == lightweight::DType::Int32 ||
               dt == lightweight::DType::Uint32;
    };
    const auto seqType = isSeq(input.dst_dtype) ? input.dst_dtype : input.dtype;
    const bool narrow = seqType == lightweight::DType::Int16 || seqType == lightweight::DType::Uint16;
    const bool wide = seqType == lightweight::DType::Int32 || seqType == lightweight::DType::Uint32;
    if ((!narrow && !wide) || input.valid_rows != 1 || input.valid_cols <= 0)
        return false;
    const uint64_t cols = static_cast<uint64_t>(input.valid_cols);
    const std::string_view tag = input.a5_op_params;
    if (tag == "ci_dynamic_scalar") {
        cycles = kScalarBase + (narrow ? (kNarrowSlopeNum * cols + kNarrowRound) / kNarrowSlopeDen : kWideSlope * cols);
        return true;
    }
    const bool down = tag == "ci_vector_down";
    if (!down && tag != "ci_vector_up")
        return false;
    cycles = EstimateVectorSequenceCycles(cols, narrow, down);
    return true;
}

inline bool TryEstimateUnalignedConcatCycles(const lightweight::CostModelInput& input, uint64_t& cycles)
{
    constexpr uint64_t kScalarConcatBase = 60;
    constexpr uint64_t kScalarElemNum = 128;
    constexpr uint64_t kScalarElemDen = 10;
    constexpr uint64_t kScalarRowFixed = 5;
    if (input.a5_op_params != "a2a3_concat_scalar" || input.valid_rows <= 0 || input.valid_cols <= 0 ||
        input.concat_src0_cols <= 0 || input.concat_src1_cols <= 0 ||
        input.concat_src0_cols + input.concat_src1_cols != input.valid_cols) {
        return false;
    }
    const uint64_t rows = static_cast<uint64_t>(input.valid_rows);
    const uint64_t cols = static_cast<uint64_t>(input.valid_cols);
    cycles = kScalarConcatBase + rows * ((kScalarElemNum * cols) / kScalarElemDen + kScalarRowFixed);
    return true;
}

inline bool TryEstimateGatherCompareCycles(const lightweight::CostModelInput& input, uint64_t& cycles)
{
    constexpr uint64_t kInitCyclesPerElem = 2;
    constexpr uint64_t kFixedOverhead = 363;
    constexpr uint64_t kRowOverhead = 136;
    constexpr uint64_t kCompareCost = 2;
    const bool equal = input.a5_op_params == "gather_uniform_eq";
    if (!equal && input.a5_op_params != "gather_uniform_gt")
        return false;
    const bool validOut = input.dst_dtype == lightweight::DType::Int32 || input.dst_dtype == lightweight::DType::Uint32;
    const bool validSrc = input.dtype == lightweight::DType::Half || input.dtype == lightweight::DType::Float ||
                          (equal && input.dtype == lightweight::DType::Int32);
    const int64_t rows = input.valid_rows > 0 ? input.valid_rows : input.rows;
    const int64_t cols = input.valid_cols > 0 ? input.valid_cols : input.cols;
    if (!validOut || !validSrc || input.rows <= 0 || input.cols <= 0 || rows <= 0 || rows > input.rows || cols <= 0 ||
        cols > input.cols) {
        return false;
    }
    const uint64_t bytes = input.dtype == lightweight::DType::Half ? sizeof(uint16_t) : sizeof(uint32_t);
    const uint64_t compares = (static_cast<uint64_t>(cols) * bytes + kRepeatBytes - 1) / kRepeatBytes;
    cycles = kInitCyclesPerElem * static_cast<uint64_t>(input.rows) * static_cast<uint64_t>(input.cols) +
             kFixedOverhead + (kRowOverhead + kCompareCost * compares) * static_cast<uint64_t>(rows);
    return true;
}

inline bool TryEstimateCompactImg2ColCycles(const lightweight::CostModelInput& input, uint64_t& cycles)
{
    constexpr uint64_t kFractalRows = 16;
    constexpr uint64_t kHalfFractalRows = 8;
    constexpr uint64_t kManualSetup = 1;
    constexpr uint64_t kAutoExtra = 25;
    const bool automatic = input.a5_op_params == "nc1hwc0_auto";
    if (!automatic && input.a5_op_params != "nc1hwc0_manual")
        return false;
    const uint64_t bytes = input.dtype == lightweight::DType::Int8 ? sizeof(int8_t) :
                           (input.dtype == lightweight::DType::Half || input.dtype == lightweight::DType::BFloat16) ?
                                                                     sizeof(uint16_t) :
                           input.dtype == lightweight::DType::Float ? sizeof(float) :
                                                                      0;
    const int64_t rows = input.valid_rows > 0 ? input.valid_rows : input.rows;
    const int64_t cols = input.valid_cols > 0 ? input.valid_cols : input.cols;
    if (bytes == 0 || rows <= 0 || cols <= 0 || (static_cast<uint64_t>(cols) * bytes) % kBlockBytes != 0)
        return false;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t perPlane = 2 * ((r + kFractalRows - 1) / kFractalRows) + (r % kHalfFractalRows != 0 ? 1 : 0);
    const uint64_t channels = (static_cast<uint64_t>(cols) * bytes) / kBlockBytes;
    cycles = kManualSetup + perPlane * channels + (automatic ? kAutoExtra : 0);
    return true;
}

inline bool TryEstimateGeneralizedMappedCycles(const lightweight::CostModelInput& input, uint64_t& cycles)
{
    using lightweight::PtoOpcode;
    const std::string_view tag = input.a5_op_params;
    switch (input.op) {
        case PtoOpcode::SET_QUANT_SCALAR:
            return tag == "a2a3_quant_scalar" && (cycles = kQuantPreCycles, true);
        case PtoOpcode::SET_QUANT_VECTOR:
            return tag == "a2a3_quant_vector" && (cycles = kFpcCycles, true);
        case PtoOpcode::SETFMATRIX:
        case PtoOpcode::SET_IMG2COL_RPT:
        case PtoOpcode::SET_IMG2COL_PADDING:
            if (tag == "a2a3_img_manual" || tag == "a2a3_img_auto") {
                cycles = tag == "a2a3_img_manual" ? kImgManualConfigCycles : 0;
                return true;
            }
            return false;
        case PtoOpcode::TQUANT:
            if ((tag == "quant_row_sym" || tag == "quant_row_asym") && input.valid_rows > 0 && input.valid_cols > 0) {
                cycles = EstimateRowQuantCycles(
                    static_cast<uint64_t>(input.valid_rows), static_cast<uint64_t>(input.valid_cols),
                    tag == "quant_row_asym");
                return true;
            }
            return false;
        case PtoOpcode::TCI:
            return TryEstimateSequenceCycles(input, cycles);
        case PtoOpcode::TCONCAT:
            return TryEstimateUnalignedConcatCycles(input, cycles);
        case PtoOpcode::TGATHER:
            return TryEstimateGatherCompareCycles(input, cycles);
        case PtoOpcode::TIMG2COL:
            return TryEstimateCompactImg2ColCycles(input, cycles);
        default:
            return false;
    }
}

inline uint64_t EstimateTableElementCycles(
    bool store, const lightweight::DefaultInputGeometry& geom, uint64_t elemBytes)
{
    constexpr uint64_t kGatherBase = 34;
    constexpr uint64_t kGatherRowBase = 172;
    constexpr uint64_t kGatherColSlope = 25;
    constexpr uint64_t kGatherSegCost = 163;
    constexpr uint64_t kScatterSingleBase = 320;
    constexpr uint64_t kScatterSingleRow = 110;
    constexpr uint64_t kScatterSingleBytesSlope = 7;
    constexpr uint64_t kScatterBase = 152;
    constexpr uint64_t kScatterRowBase = 210;
    constexpr uint64_t kScatterColSlope = 24;
    constexpr uint64_t kScatterSegCost = 207;

    const auto& data = store ? geom.src : geom.dst;
    const auto& table = store ? geom.dst : geom.src;
    if (!table.has_address || table.valid_rows <= 0 || table.valid_cols <= 0 || table.row_stride < table.valid_cols ||
        data.valid_rows <= 0 || data.valid_cols <= 0 || geom.index.valid_rows != data.valid_rows ||
        geom.index.valid_cols != data.valid_cols) {
        return 0;
    }
    const uint64_t rows = static_cast<uint64_t>(data.valid_rows);
    const uint64_t cols = static_cast<uint64_t>(data.valid_cols);
    const uint64_t extraSegments = (cols * elemBytes - 1) / kSegmentBytes;
    if (!store)
        return kGatherBase + rows * (kGatherRowBase + kGatherColSlope * cols + kGatherSegCost * extraSegments);
    if (cols == 1)
        return kScatterSingleBase + rows * (kScatterSingleRow - kScatterSingleBytesSlope * elemBytes);
    return kScatterBase + rows * (kScatterRowBase + kScatterColSlope * cols + kScatterSegCost * extraSegments);
}

inline uint64_t EstimateTableRowCycles(bool store, const lightweight::DefaultInputGeometry& geom, uint64_t elemBytes)
{
    constexpr uint64_t kGatherBase = 215;
    constexpr uint64_t kGatherRowSlope = 20;
    constexpr uint64_t kGatherExtraSector = 70;
    constexpr uint64_t kGatherChunkSlope = 16;
    constexpr uint64_t kScatterRowBase = 257;
    constexpr uint64_t kScatterExtraSector = 89;
    constexpr uint64_t kScatterChunkSlope = 128;

    const auto& data = store ? geom.src : geom.dst;
    const auto& table = store ? geom.dst : geom.src;
    if (!table.has_address || table.valid_rows <= 0 || table.valid_cols < data.valid_cols ||
        table.row_stride < table.valid_cols || data.valid_rows <= 0 || data.valid_cols <= 0 ||
        (static_cast<uint64_t>(data.valid_cols) * elemBytes) % kBlockBytes != 0 || geom.index.valid_rows != 1 ||
        geom.index.valid_cols < data.valid_rows) {
        return 0;
    }
    const uint64_t rows = static_cast<uint64_t>(data.valid_rows);
    const uint64_t rowBlocks = (static_cast<uint64_t>(data.valid_cols) * elemBytes) / kBlockBytes;
    const uint64_t extraChunks = (rowBlocks - 1) / kBlocksPerSectorPeriod;
    const uint64_t tailBlocks = rowBlocks - extraChunks * kBlocksPerSectorPeriod;
    const uint64_t tailExtra =
        (tailBlocks <= kSmallSectorCap || tailBlocks == kHalfSectorBlocks || tailBlocks == kBlocksPerSectorPeriod) ?
            0 :
            (tailBlocks <= kThreeQuarterSectorBlocks ? 1 : 2);
    if (store)
        return rows * (kScatterRowBase + kScatterExtraSector * tailExtra + kScatterChunkSlope * extraChunks);
    return kGatherBase + kGatherRowSlope * rows + kGatherExtraSector * tailExtra +
           kGatherChunkSlope * rows * extraChunks;
}

inline uint64_t EstimateContiguousPipeCycles(bool push, uint64_t totalBlocks)
{
    constexpr uint64_t kBandwidthNum[2] = {196, 287};
    constexpr uint64_t kBandwidthDen = 1000;
    constexpr uint64_t kBandwidthRound = 500;
    constexpr uint64_t kPushSetup[4] = {89, 96, 73, 83};
    constexpr uint64_t kPushFloorHigh = 94;
    constexpr uint64_t kPopWave[4] = {65, 76, 69, 79};
    constexpr uint64_t kPopFloor[3] = {68, 78, 81};
    constexpr uint64_t kPopMidLimit = 3;

    const uint64_t end = totalBlocks % kBlocksPerSectorPeriod;
    const uint64_t waves =
        (end <= kSmallSectorCap || end == kHalfSectorBlocks) ? 1 : (end <= kThreeQuarterSectorBlocks ? 2 : 3);
    const uint64_t group = (totalBlocks - 1) / kBlocksPerWaveGroup;
    const size_t waveIdx = group == 0 ? 0 : group == 1 ? 1 : (group % 2 == 0 ? 2 : 3);
    const uint64_t bw = (kBandwidthNum[push ? 1 : 0] * totalBlocks + kBandwidthRound) / kBandwidthDen;
    if (push) {
        const uint64_t floorCycles = group == 0 ? kPushSetup[0] : kPushFloorHigh;
        return std::max({floorCycles, bw, waves * kPushSetup[waveIdx]});
    }
    const uint64_t floorCycles = group == 0 ? kPopFloor[0] : (group < kPopMidLimit ? kPopFloor[1] : kPopFloor[2]);
    return std::max({floorCycles, bw, waves * kPopWave[waveIdx]});
}

inline uint64_t EstimateIsolatedVecPipeCycles(
    bool push, const lightweight::DefaultInputGeometry& geom, uint64_t elemBytes)
{
    constexpr uint64_t kStridedOverhead[2] = {8, 10};
    const auto& tile = push ? geom.src : geom.dst;
    const auto& gm = push ? geom.dst : geom.src;
    if (elemBytes == 0 || elemBytes > sizeof(uint64_t) || !gm.has_address || tile.valid_rows <= 0 ||
        tile.valid_cols <= 0 || (static_cast<uint64_t>(tile.valid_cols) * elemBytes) % kBlockBytes != 0) {
        return 0;
    }
    const uint64_t rows = static_cast<uint64_t>(tile.valid_rows);
    const uint64_t rowBlocks = (static_cast<uint64_t>(tile.valid_cols) * elemBytes) / kBlockBytes;
    const uint64_t contiguous = EstimateContiguousPipeCycles(push, rows * rowBlocks);
    if (gm.row_stride <= gm.cols)
        return contiguous;
    return std::max(contiguous, rows * (kStridedOverhead[push ? 1 : 0] + rowBlocks));
}

inline uint64_t EstimatePrefetchAsyncCycles(
    const lightweight::DefaultInputGeometry& geom, std::string_view tag, uint64_t elemBytes)
{
    if (!geom.enabled || !geom.present || !geom.supported_layout ||
        geom.profile != lightweight::DefaultInputProfile::WarmSameAddressApproximate || elemBytes == 0) {
        return 0;
    }
    const auto& src = geom.src;
    if (src.rows != 1 || src.valid_rows != 1 || src.valid_cols <= 0 || !src.has_address ||
        (static_cast<uint64_t>(src.valid_cols) * elemBytes) % kBlockBytes != 0) {
        return 0;
    }
    if (tag == "sdma_reused_owned")
        return kOwnedSdmaPrefetchCycles;
    if (tag == "sdma_reused_external")
        return kExternalSdmaPrefetchCycles;
    return 0;
}

inline uint64_t EstimateDebugPrintCycles(std::string_view dtype, int rows, int cols, std::string_view tag)
{
    const uint64_t elemBytes = ElementBytesFromName(dtype);
    if (tag != "debug_nd_default" || rows <= 0 || cols <= 0 || dtype == "bf16" || elemBytes == 0 ||
        elemBytes > sizeof(int32_t)) {
        return 0;
    }
    return kDebugPrintHeaderCycles +
           kDebugPrintPerElemCycles * static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
}

inline uint64_t EstimateTableOrPipeIssue(
    std::string_view op, std::string_view srcDtype, std::string_view dstDtype,
    const lightweight::DefaultInputGeometry& geom, std::string_view tag, lightweight::DefaultInputProfile& outProfile)
{
    using lightweight::DefaultInputProfile;
    using lightweight::DType;
    if (op == "TPUSH" || op == "TPOP") {
        const bool isIso = tag == "vec_fifo_isolated" || tag == "vec_fifo_isolated_b64";
        if (!isIso || !geom.enabled || !geom.present || !geom.supported_layout ||
            geom.profile != DefaultInputProfile::WarmSameAddressApproximate) {
            return 0;
        }
        const uint64_t bytes = tag == "vec_fifo_isolated_b64" ? sizeof(uint64_t) : ElementBytesFromName(srcDtype);
        const uint64_t cyc = EstimateIsolatedVecPipeCycles(op == "TPUSH", geom, bytes);
        if (cyc > 0)
            outProfile = geom.profile;
        return cyc;
    }
    if (op == "MGATHER" || op == "MSCATTER") {
        const std::string_view dataDtype =
            (op == "MGATHER" && !dstDtype.empty() && dstDtype != "unknown") ? dstDtype : srcDtype;
        const uint64_t bytes = ElementBytesFromName(dataDtype);
        const bool validIdx = geom.index_dtype == DType::Int32 || geom.index_dtype == DType::Uint32;
        if (!geom.enabled || !geom.present || !geom.supported_layout ||
            geom.profile != DefaultInputProfile::IdentityBlocks || !validIdx || bytes == 0 || bytes > sizeof(int32_t)) {
            return 0;
        }
        const bool store = op == "MSCATTER";
        const uint64_t cyc = (tag == "table_element") ? EstimateTableElementCycles(store, geom, bytes) :
                             (tag == "table_row")     ? EstimateTableRowCycles(store, geom, bytes) :
                                                        0;
        if (cyc > 0)
            outProfile = geom.profile;
        return cyc;
    }
    return 0;
}

inline uint64_t EstimateUnmappedIssue(
    std::string_view op, int rows, int cols, std::string_view srcDtype, std::string_view dstDtype, int64_t participants,
    const lightweight::DefaultInputGeometry& geom, std::string_view tag, lightweight::DefaultInputProfile& outProfile)
{
    outProfile = lightweight::DefaultInputProfile::None;
    if (op == "SYNCALL") {
        return (participants == 1 && (tag == "soft_aiv_single" || tag == "soft_aic_single")) ?
                   kSingleParticipantSoftSyncCycles :
                   0;
    }
    if (op == "TPRINT")
        return EstimateDebugPrintCycles(srcDtype, rows, cols, tag);
    if (op == "TPREFETCH_ASYNC") {
        const uint64_t cyc = EstimatePrefetchAsyncCycles(geom, tag, ElementBytesFromName(srcDtype));
        if (cyc > 0)
            outProfile = geom.profile;
        return cyc;
    }
    return EstimateTableOrPipeIssue(op, srcDtype, dstDtype, geom, tag, outProfile);
}

inline bool IsExplicitZeroOp(std::string_view op, std::string_view tag)
{
    if (op == "TASSIGN" || op == "SYNCALL" || op == "MGATHER" || op == "MSCATTER" || op == "TPREFETCH_ASYNC" ||
        op == "TPRINT")
        return true;
    if ((op == "SETFMATRIX" || op == "SET_IMG2COL_RPT" || op == "SET_IMG2COL_PADDING") && tag == "a2a3_img_auto")
        return true;
    if (op == "TALLOC" && tag == "fifo_single_no_wait")
        return true;
    if (op == "TFREE" && (tag == "fifo_free_tile" || tag == "fifo_free_disabled"))
        return true;
    return (op == "TPUSH" || op == "TPOP") && (tag == "vec_fifo_isolated" || tag == "vec_fifo_isolated_b64");
}

inline bool ShouldOverrideMeasuredCycles(std::string_view op, std::string_view tag, bool emptyTrace)
{
    if (IsExplicitZeroOp(op, tag))
        return true;
    if (op == "SET_QUANT_SCALAR" && tag == "a2a3_quant_scalar")
        return true;
    if (op == "SET_QUANT_VECTOR" && tag == "a2a3_quant_vector")
        return true;
    if (op == "TQUANT" && (tag == "quant_row_sym" || tag == "quant_row_asym"))
        return true;
    if (op == "TCI" && (tag == "ci_dynamic_scalar" || tag == "ci_vector_up" || tag == "ci_vector_down"))
        return true;
    if (op == "TGATHER" && (tag == "gather_uniform_eq" || tag == "gather_uniform_gt"))
        return true;
    if (op == "TIMG2COL" && (tag == "nc1hwc0_manual" || tag == "nc1hwc0_auto"))
        return true;
    return op == "TCONCAT" && tag == "a2a3_concat_scalar" && emptyTrace;
}

} // namespace pto::mocker::a2a3_fit

#endif // PTO_COSTMODEL_A2A3_GENERALIZED_COSTMODEL_HPP
