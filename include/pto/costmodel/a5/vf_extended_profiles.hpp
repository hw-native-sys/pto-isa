/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COSTMODEL_A5_VF_EXTENDED_PROFILES_HPP
#define PTO_COSTMODEL_A5_VF_EXTENDED_PROFILES_HPP

#include <algorithm>
#include <cstdint>
#include <string_view>

#include <pto/costmodel/a5/vf_costmodel_geometry.hpp>

namespace pto::mocker::lightweight::a5 {

inline bool TryEstimateA5CompactImg2ColCycles(const CostModelInput& input, uint64_t& cycles)
{
    constexpr uint64_t kBlockBytes = 32;
    constexpr uint64_t kFractalRows = 16;
    constexpr uint64_t kHalfFractalRows = 8;
    constexpr uint64_t kManualSetupCycles = 3;
    constexpr uint64_t kAutoSetupCycles = 26;

    const bool automatic = input.a5_op_params == "nc1hwc0_auto";
    if (!automatic && input.a5_op_params != "nc1hwc0_manual")
        return false;
    uint64_t bytes = 0;
    const int64_t rows = input.valid_rows > 0 ? input.valid_rows : input.rows;
    const int64_t cols = input.valid_cols > 0 ? input.valid_cols : input.cols;
    if (!TryGetDTypeSizeBytes(input.dtype, bytes) || bytes == 0 || rows <= 0 || cols <= 0 ||
        (static_cast<uint64_t>(cols) * bytes) % kBlockBytes != 0) {
        return false;
    }
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t perBlock = 2 * CeilDivU64(r, kFractalRows) + (r % kHalfFractalRows != 0 ? 1 : 0);
    const uint64_t channels = (static_cast<uint64_t>(cols) * bytes) / kBlockBytes;
    cycles = (automatic ? kAutoSetupCycles : kManualSetupCycles) + perBlock * channels;
    return true;
}

inline bool TryEstimateA5HistogramByteCycles(const CostModelInput& input, uint64_t& cycles)
{
    constexpr uint64_t kElemsPerIter = 256;
    const std::string_view form = input.a5_op_params;
    const int pass = form == "hist_byte0" ? 0 :
                     form == "hist_byte1" ? 1 :
                     form == "hist_byte2" ? 2 :
                     form == "hist_byte3" ? 3 :
                                            -1;
    if (pass < 0)
        return false;
    const bool isU16 = input.dtype == DType::Uint16;
    const bool isU32 = input.dtype == DType::Uint32;
    const int64_t rows = input.valid_rows > 0 ? input.valid_rows : input.rows;
    const int64_t cols = input.valid_cols > 0 ? input.valid_cols : input.cols;
    if ((!isU16 && !isU32) || (isU16 && pass > 1) || rows < 1 || cols < 1)
        return false;

    struct HistogramRate {
        double setup;
        double row;
        double group;
        double column;
    };
    constexpr HistogramRate kRates[6] = {
        {47.0, 3.27, 10.15, -0.74}, {44.0, 2.95, 9.74, -0.24}, {49.0, 5.72, 14.83, 0.94},
        {45.0, 5.50, 13.75, 2.08},  {50.0, 4.73, 11.53, 0.74}, {51.0, 3.54, 11.33, -1.76},
    };
    const auto& rate = kRates[isU16 ? pass : pass + 2];
    const uint64_t groups = CeilDivU64(static_cast<uint64_t>(cols), kElemsPerIter);
    const double estimate = rate.setup + rate.row * static_cast<double>(rows) +
                            (rate.group * static_cast<double>(rows) + rate.column) * static_cast<double>(groups);
    cycles = static_cast<uint64_t>(std::max(1.0, estimate + 0.5));
    return true;
}

inline uint64_t EstimateA5MxOcpNdRows(uint64_t h, uint64_t w, bool bf16)
{
    constexpr uint64_t kGroupWidth = 32;
    const uint64_t setup = h == 1 ? (bf16 ? 95 : 105) : (h == 2 ? 78 : 54);
    const uint64_t base = w <= 256 ? (bf16 ? 90 : 104) : (bf16 ? 148 : 153);
    int64_t rate = static_cast<int64_t>(base + 5 * (w / kGroupWidth));
    if (h % 4 == 0 && (w == 64 || w == 192))
        rate -= 10;
    if ((h % 4 == 0 && w == 128) || (h % 2 == 0 && w == 256))
        rate -= 22;
    return setup + h * static_cast<uint64_t>(std::max<int64_t>(1, rate));
}

inline uint64_t EstimateA5MxFp8DnCols(uint64_t h, uint64_t w, bool fp32, bool bf16, bool nv)
{
    constexpr uint64_t kGroupRows = 32;
    constexpr uint64_t kColsPerSlice = 64;
    const uint64_t groups = h / kGroupRows;
    const bool aligned = w % 4 == 0;
    const uint64_t extraSlices = w > kColsPerSlice ? (w - 1) / kColsPerSlice : 0;
    if (fp32) {
        const uint64_t startup = aligned ? 93 : 110;
        const uint64_t first = aligned ? (nv ? 118 : 108) : (nv ? 226 : 217);
        const uint64_t step = nv ? 118 : 106;
        return startup + groups * (first + extraSlices * step);
    }
    const uint64_t tail = (w % 2 != 0) ? 143 : (aligned ? 0 : 36);
    const uint64_t base = nv ? 213 : (bf16 ? 204 : 363);
    const uint64_t step = nv ? 12 : 0;
    return 115 + groups * (base + tail + extraSlices * step);
}

inline uint64_t EstimateA5MxFp4DnCols(uint64_t h, uint64_t w, uint64_t physCols, bool bf16, bool nv)
{
    constexpr uint64_t kGroupRows = 32;
    constexpr uint64_t kColsPerSlice = 64;
    const uint64_t groups = h / kGroupRows;
    const uint64_t startup = bf16 ? 112 : 134;
    const bool aligned = w % 8 == 0;
    const uint64_t extraSlices = w > kColsPerSlice ? (w - 1) / kColsPerSlice : 0;
    uint64_t rate = bf16 ? (aligned ? 167 : 239) : 1314;
    if (nv) {
        rate = bf16 ? (aligned ? 175 : 249) : 1132;
        rate += extraSlices * (bf16 ? 12 : 14);
    }
    if (w == physCols)
        rate = bf16 ? (nv ? 154 : 133) : (nv ? 1111 : 1277);
    return startup + groups * rate;
}

inline uint64_t EstimateA5MxNdRows(DType dtype, uint64_t h, uint64_t w, bool fp4, bool nv)
{
    constexpr uint64_t kPairWidth = 64;
    constexpr size_t kTableLen = 8;
    struct RowCost {
        uint64_t setup;
        uint64_t perRow[kTableLen];
    };
    constexpr RowCost kFp4Rates[4] = {
        {139, {366, 433, 532, 383, 552, 634, 716, 585}},
        {195, {349, 439, 555, 432, 630, 726, 837, 722}},
        {88, {203, 204, 239, 204, 350, 362, 386, 364}},
        {198, {224, 245, 300, 285, 456, 483, 534, 523}},
    };
    constexpr RowCost kFp8Rates[4] = {
        {51, {126, 152, 196, 212, 324, 359, 396, 425}},
        {52, {126, 147, 196, 210, 320, 353, 391, 420}},
        {112, {29, 48, 68, 88, 110, 132, 154, 176}},
        {93, {78, 114, 153, 191, 229, 272, 306, 351}},
    };
    const bool fp32 = dtype == DType::Float;
    const bool bf16 = dtype == DType::BFloat16;
    const size_t typeIdx = fp32 ? 2 : (bf16 ? 1 : 0);
    const auto& rate = fp4 ? kFp4Rates[2 * typeIdx + (nv ? 1 : 0)] : kFp8Rates[typeIdx + ((fp32 && nv) ? 1 : 0)];
    const uint64_t pairs = w / kPairWidth;
    if (pairs <= kTableLen)
        return rate.setup + h * rate.perRow[pairs - 1];
    const uint64_t step = rate.perRow[kTableLen - 1] > rate.perRow[kTableLen - 2] ?
                              (rate.perRow[kTableLen - 1] - rate.perRow[kTableLen - 2]) :
                              (rate.perRow[kTableLen - 1] / kTableLen);
    return rate.setup + h * (rate.perRow[kTableLen - 1] + (pairs - kTableLen) * step);
}

inline bool TryEstimateA5MxQuantCycles(const CostModelInput& input, uint64_t& cycles)
{
    constexpr uint64_t kGroupSize = 32;
    constexpr uint64_t kPairWidth = 64;
    const std::string_view form = input.a5_op_params;
    const bool isDn = form.ends_with("_dn");
    const bool isNd = form.ends_with("_nd");
    if (!isDn && !isNd)
        return false;
    const std::string_view base = form.substr(0, form.size() - 3);
    const bool fp4 = base == "mx_fp4_nv" || base == "mx_fp4_ocp";
    const bool fp8 = base == "mx_fp8_nv" || base == "mx_fp8_ocp";
    if (!fp4 && !fp8)
        return false;
    const bool nv = base == "mx_fp4_nv" || base == "mx_fp8_nv";
    const bool bf16 = input.dtype == DType::BFloat16;
    const bool fp32 = input.dtype == DType::Float;
    if (!bf16 && input.dtype != DType::Half && !(fp32 && fp8))
        return false;
    const int64_t rows = input.valid_rows > 0 ? input.valid_rows : input.rows;
    const int64_t cols = input.valid_cols > 0 ? input.valid_cols : input.cols;
    if (rows <= 0 || cols <= 0)
        return false;
    const uint64_t h = static_cast<uint64_t>(rows);
    const uint64_t w = static_cast<uint64_t>(cols);
    const bool ocpNdFp8 = isNd && !nv && fp8 && !fp32;
    if (isDn) {
        if (h % kGroupSize != 0 || (fp4 && w % 2 != 0))
            return false;
        const uint64_t physCols = static_cast<uint64_t>(input.cols > 0 ? input.cols : cols);
        cycles = fp4 ? EstimateA5MxFp4DnCols(h, w, physCols, bf16, nv) : EstimateA5MxFp8DnCols(h, w, fp32, bf16, nv);
        return true;
    }
    const uint64_t align = ocpNdFp8 ? kGroupSize : kPairWidth;
    if (w % align != 0)
        return false;
    cycles = ocpNdFp8 ? EstimateA5MxOcpNdRows(h, w, bf16) : EstimateA5MxNdRows(input.dtype, h, w, fp4, nv);
    return true;
}

} // namespace pto::mocker::lightweight::a5

#endif // PTO_COSTMODEL_A5_VF_EXTENDED_PROFILES_HPP
