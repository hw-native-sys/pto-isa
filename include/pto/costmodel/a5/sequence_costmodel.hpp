/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef PTO_MOCKER_A5_SEQUENCE_COSTMODEL_HPP
#define PTO_MOCKER_A5_SEQUENCE_COSTMODEL_HPP

#include <pto/costmodel/a5/formula_costmodel/formula_backend_vf.hpp>

namespace pto::mocker::lightweight::a5 {

// Bounds describe the calibration domain, not hardware limits.
inline constexpr int64_t kSequenceMaxRows = 4096;
inline constexpr int64_t kLegacySequenceMaxRows = 16;
inline constexpr int64_t kShiftMinCols = 32;
inline constexpr int64_t kShiftMaxCols = 512;
inline constexpr int64_t kPartialArgMultiRowMaxCols = 256;
inline constexpr int64_t kPartialArgFloatMaxRows = 2048;
inline constexpr int64_t kShiftMaxTileBytes = 131072;
inline constexpr int64_t kInterleaveMaxTileBytes = 131072;
inline constexpr int64_t kCiMaxTileBytes = 196608;
inline constexpr int64_t kPartialArgFloatMaxTileBytes = 65536;
inline constexpr int64_t kDeinterleaveHalfMaxCols = 768;
inline constexpr int64_t kDeinterleaveFloatMaxCols = 280;
inline constexpr int64_t kSequenceBlockBytes = 32;
inline constexpr int64_t kSequenceVectorBytes = 256;
inline constexpr int64_t kHalfRowDivisor = 2;

inline int64_t SequenceElementBytes(DType dtype)
{
    switch (dtype) {
        case DType::Int8:
        case DType::Uint8:
            return sizeof(int8_t);
        case DType::Int16:
        case DType::Uint16:
        case DType::Half:
            return sizeof(int16_t);
        case DType::Int32:
        case DType::Uint32:
        case DType::Float:
            return sizeof(int32_t);
        default:
            return 0;
    }
}

inline std::string_view SequenceDTypeKey(DType dtype)
{
    switch (dtype) {
        case DType::Int8:
            return "int8";
        case DType::Uint8:
            return "uint8";
        case DType::Int16:
            return "int16";
        case DType::Uint16:
            return "uint16";
        case DType::Half:
            return "fp16";
        case DType::Int32:
            return "int32";
        case DType::Uint32:
            return "uint32";
        case DType::Float:
            return "fp32";
        default:
            return "";
    }
}

inline bool LookupSequenceFit(const CostModelInput& input, std::string_view branch, const fit::VfFormulaParam*& param)
{
    const std::string_view dtype = SequenceDTypeKey(input.dtype);
    if (dtype.empty())
        return false;
    const fit::VfCurveKey key{PtoOpcodeToString(input.op), dtype, "none", fit::ShapePath::Path1D, "NO_POST_UPDATE",
                              fit::TailKind::Full,         branch};
    return fit::TryLookupVfFormulaParam(key, param);
}

inline bool IsSequenceShift(PtoOpcode op)
{
    return op == PtoOpcode::TSHL || op == PtoOpcode::TSHR || op == PtoOpcode::TSHLS || op == PtoOpcode::TSHRS;
}

inline bool TryEstimateSequenceCiCycles(
    const CostModelInput& input, int64_t rows, int64_t cols, int64_t bytes, uint64_t repeat, uint64_t& cycles)
{
    if (rows != 1 || cols > kCiMaxTileBytes / bytes ||
        (input.a5_op_params != "ci_scalar" && input.a5_op_params != "ci_vector"))
        return false;
    const fit::VfFormulaParam* param = nullptr;
    if (!LookupSequenceFit(input, input.a5_op_params, param))
        return false;
    cycles = fit::EvalVfFormula(*param, input.a5_op_params == "ci_scalar" ? cols : repeat, 1, 1, 0, 1);
    return true;
}

inline bool ValidSequenceShiftOrPartialDomain(
    const CostModelInput& input, int64_t rows, int64_t cols, int64_t bytes, bool part)
{
    // Only physical single rows or the measured dynamic-valid 2D path.
    if (rows > 1 && input.a5_shape_path != A5ShapePathHint::Path2D)
        return false;
    if (!part)
        return rows <= kSequenceMaxRows && rows <= kShiftMaxTileBytes / bytes / cols;
    if (input.dtype == DType::Float)
        return rows <= kPartialArgFloatMaxRows && rows <= kPartialArgFloatMaxTileBytes / bytes / cols;
    return rows <= kLegacySequenceMaxRows && cols >= kShiftMinCols && cols <= kShiftMaxCols &&
           (rows == 1 || cols <= kPartialArgMultiRowMaxCols);
}

inline bool TryEstimateSequenceShiftOrPartialCycles(
    const CostModelInput& input, int64_t rows, int64_t cols, int64_t bytes, uint64_t repeat, bool part,
    uint64_t& cycles)
{
    if (!ValidSequenceShiftOrPartialDomain(input, rows, cols, bytes, part))
        return false;
    const fit::VfFormulaParam* param = nullptr;
    if (!LookupSequenceFit(input, rows == 1 ? "sequence_row1" : "sequence_rows", param))
        return false;
    cycles = fit::EvalVfFormula(*param, repeat, rows, repeat, 0, repeat);
    if (rows > 1) {
        const fit::VfFormulaParam* single = nullptr;
        if (!LookupSequenceFit(input, "sequence_row1", single))
            return false;
        // Short row loops retain the single-row latency floor. Coefficients
        // are shared with the independently measured single-row curve.
        const uint64_t floorCycles = fit::EvalVfFormula(*single, static_cast<uint64_t>(rows) * repeat, 1, 1, 0, 1);
        cycles = std::max(cycles, floorCycles);
    }
    return true;
}

inline bool TryEstimateSequenceInterleaveCycles(
    const CostModelInput& input, int64_t rows, int64_t cols, int64_t bytes, uint64_t& cycles)
{
    if (cols % kHalfRowDivisor != 0)
        return false;
    const bool aligned = (cols * bytes / kHalfRowDivisor) % kSequenceBlockBytes == 0;
    if (input.op == PtoOpcode::TDEINTERLEAVE) {
        const int64_t maxCols = bytes == sizeof(int16_t) ? kDeinterleaveHalfMaxCols : kDeinterleaveFloatMaxCols;
        if (!aligned || rows > kLegacySequenceMaxRows || cols > maxCols)
            return false;
    } else if (rows > kSequenceMaxRows || rows > kInterleaveMaxTileBytes / bytes / cols) {
        return false;
    }
    const fit::VfFormulaParam* param = nullptr;
    if (!LookupSequenceFit(input, aligned ? "interleave_aligned" : "interleave_unaligned", param))
        return false;
    const uint64_t halfRepeat = static_cast<uint64_t>(
        (cols / kHalfRowDivisor + kSequenceVectorBytes / bytes - 1) / (kSequenceVectorBytes / bytes));
    cycles = fit::EvalVfFormula(*param, halfRepeat, rows, halfRepeat, 0, halfRepeat);
    return true;
}

inline bool TryEstimateA5SequenceCycles(const CostModelInput& input, uint64_t& cycles)
{
    const bool shift = IsSequenceShift(input.op);
    const bool part = input.op == PtoOpcode::TPARTARGMAX || input.op == PtoOpcode::TPARTARGMIN;
    const bool interleave = input.op == PtoOpcode::TINTERLEAVE || input.op == PtoOpcode::TDEINTERLEAVE;
    const bool ci = input.op == PtoOpcode::TCI;
    if (!shift && !part && !interleave && !ci)
        return false;
    const int64_t rows = input.valid_rows > 0 ? input.valid_rows : input.rows;
    const int64_t cols = input.valid_cols > 0 ? input.valid_cols : input.cols;
    const int64_t bytes = SequenceElementBytes(input.dtype);
    if (rows <= 0 || cols <= 0 || rows != input.rows || cols != input.cols || bytes == 0 ||
        cols % (kSequenceBlockBytes / bytes) != 0)
        return false;
    const uint64_t repeat =
        static_cast<uint64_t>((cols + kSequenceVectorBytes / bytes - 1) / (kSequenceVectorBytes / bytes));
    if (ci)
        return TryEstimateSequenceCiCycles(input, rows, cols, bytes, repeat, cycles);
    if (input.a5_op_params != (part ? "dense_index32" : "dense"))
        return false;
    if (shift || part)
        return TryEstimateSequenceShiftOrPartialCycles(input, rows, cols, bytes, repeat, part, cycles);
    return TryEstimateSequenceInterleaveCycles(input, rows, cols, bytes, cycles);
}
} // namespace pto::mocker::lightweight::a5
#endif
