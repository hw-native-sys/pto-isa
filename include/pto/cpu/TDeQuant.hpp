/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef TDEQUANT_CPU_HPP
#define TDEQUANT_CPU_HPP

#include <cstring>
#include <pto/common/pto_tile.hpp>
#include "pto/cpu/tile_offsets.hpp"

namespace pto {
template <typename TileDataDst, typename TileDataSrc, typename TileDataPara>
PTO_INTERNAL void TDEQUANT_IMPL(TileDataDst& dst, TileDataSrc& src, TileDataPara& scale, TileDataPara& offset)
{
    static_assert(
        !TileDataDst::kRowPlusOneNZ && !TileDataSrc::kRowPlusOneNZ && !TileDataPara::kRowPlusOneNZ,
        "RowPlusOne mode for TDEQUANT Op is not supported in CPU-SIM currently.");
    if constexpr (TileDataPara::ValidCol != DYNAMIC) {
        static_assert(TileDataPara::ValidCol == 1, "Fix: TDEQUANT parameter tile valid column count must be 1.");
    }
    const unsigned rows = dst.GetValidRow();
    const unsigned cols = dst.GetValidCol();
    PTO_CPU_ASSERT(
        scale.GetValidRow() == rows && offset.GetValidRow() == rows && scale.GetValidCol() == 1 &&
            offset.GetValidCol() == 1,
        "TDEQUANT scale and offset must have one valid value per row.");

    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned c = 0; c < cols; ++c) {
            const auto scaleVal = scale.data()[GetTileElementOffset<TileDataPara>(r, 0)];
            const auto offsetVal = offset.data()[GetTileElementOffset<TileDataPara>(r, 0)];
            const auto srcVal = src.data()[GetTileElementOffset<TileDataSrc>(r, c)];
            dst.data()[GetTileElementOffset<TileDataDst>(r, c)] = static_cast<typename TileDataDst::DType>(
                (static_cast<typename TileDataDst::DType>(srcVal) -
                 static_cast<typename TileDataDst::DType>(offsetVal)) *
                static_cast<typename TileDataDst::DType>(scaleVal));
        }
    }
}

namespace detail {
inline float DecodeE8M0Cpu(uint8_t e)
{
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    if (e == 0x00u || e == 0xFFu) {
        bits |= 0x00400000u;
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float DecodeF8E4M3FnCpu(uint8_t b)
{
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp = (b >> 3) & 0xFu;
    uint32_t man = b & 0x7u;
    uint32_t bits = 0;
    if (exp == 0xFu && man == 0x7u) {
        bits = (sign << 31) | 0x7FC00000u;
    } else if (exp == 0u) {
        if (man == 0u) {
            bits = sign << 31;
        } else {
            float v = static_cast<float>(man) * (1.0f / 512.0f);
            return sign ? -v : v;
        }
    } else {
        bits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float DecodeF4E2M1NibbleCpu(uint8_t nib)
{
    static constexpr float kLut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kLut[nib & 0xFu];
}
} // namespace detail

template <
    QuantType quant_type, typename TileDataDst, typename TileDataSrc, typename TileDataExp, typename TileDataScratch>
PTO_INTERNAL void TDEQUANT_IMPL(
    TileDataDst& dst, TileDataSrc& src, TileDataExp& exp, [[maybe_unused]] TileDataScratch& scratch)
{
    using DstT = typename TileDataDst::DType;
    constexpr uint32_t kScratchBytesPerGroup =
        (quant_type == QuantType::MXFP8) ? 8u : (std::is_same_v<DstT, float> ? 4u : 2u);
    constexpr size_t kScratchCapBytes =
        static_cast<size_t>(TileDataScratch::Rows) * TileDataScratch::Cols * sizeof(typename TileDataScratch::DType);
    if constexpr (TileDataDst::ValidRow != DYNAMIC && TileDataDst::ValidCol != DYNAMIC) {
        constexpr size_t kMinStaticScratchBytes =
            static_cast<size_t>(TileDataDst::ValidRow) * ((TileDataDst::ValidCol + 31u) / 32u) * kScratchBytesPerGroup;
        PTO_STATIC_ASSERT(
            kScratchCapBytes >= kMinStaticScratchBytes,
            "Fix: TDEQUANT scratch tile capacity is smaller than required (MXFP8: 8 B/group, "
            "MXFP4->FP32: 4 B/group, MXFP4->BF16: 2 B/group).");
    }
    const unsigned rows = dst.GetValidRow();
    const unsigned cols = dst.GetValidCol();
    const unsigned groupsPerRow = (cols + 31u) / 32u;
    const size_t requiredScratchBytes = static_cast<size_t>(rows) * groupsPerRow * kScratchBytesPerGroup;
    PTO_ASSERT(
        kScratchCapBytes >= requiredScratchBytes,
        "Fix: TDEQUANT scratch too small: have %u bytes, need at least %u bytes (%u bytes/group).",
        static_cast<unsigned>(kScratchCapBytes), static_cast<unsigned>(requiredScratchBytes),
        static_cast<unsigned>(kScratchBytesPerGroup));
    constexpr bool kExp2D = (TileDataExp::Rows > 1);
    constexpr unsigned kSrcRowBytes = TileDataSrc::Cols / TileDataSrc::kPackedElementsPerByte;
    const auto* srcBytes = reinterpret_cast<const uint8_t*>(src.data());
    const auto* expBytes = reinterpret_cast<const uint8_t*>(exp.data());
    for (unsigned r = 0; r < rows; ++r) {
        for (unsigned c = 0; c < cols; ++c) {
            const unsigned g = c / 32u;
            const uint8_t e = kExp2D ? expBytes[r * TileDataExp::Cols + g] : expBytes[r * groupsPerRow + g];
            const float scale = detail::DecodeE8M0Cpu(e);
            float val = 0.0f;
            if constexpr (quant_type == QuantType::MXFP8) {
                val = detail::DecodeF8E4M3FnCpu(srcBytes[r * TileDataSrc::Cols + c]) * scale;
            } else {
                const uint8_t packed = srcBytes[r * kSrcRowBytes + (c / 2u)];
                const uint8_t nib = (c & 1u) ? (packed >> 4) : (packed & 0xFu);
                val = detail::DecodeF4E2M1NibbleCpu(nib) * scale;
            }
            dst.data()[GetTileElementOffset<TileDataDst>(r, c)] = static_cast<DstT>(val);
        }
    }
}
} // namespace pto

#endif
