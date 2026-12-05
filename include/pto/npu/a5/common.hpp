/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef COMMON_HPP
#define COMMON_HPP

#include "datatype.hpp"
#include <pto/common/type.hpp>
#include <pto/common/arch_capability.hpp>

namespace pto {

// 32-byte aligned block shared by the A5/A6 move & sort paths (TSort32, TMov ZZ).
// Guarded so per-arch copies (e.g. kirinDev0000/kirin9050 TSort32) don't
// re-define it; not placed in the global constants.hpp because a2a3/TSort32.hpp
// carries its own unguarded definition that would collide in a2a3 units.
#ifndef PTO_DEFINED_BLOCK_SIZE
constexpr const uint32_t BLOCK_SIZE = 32;
#define PTO_DEFINED_BLOCK_SIZE
#endif

template <typename T>
PTO_INTERNAL uint64_t GetByteSize(const uint64_t value)
{
    if constexpr (caps::IsFP4<T>()) {
        return (value >> 1) + (value & 1); // fp4/hif4: ceil division without overflowing the element count
    }
    return sizeof(T) * value;
}

template <typename T, int U, int... Args>
AICORE constexpr bool SupportBytes()
{
    if constexpr (sizeof...(Args) > 0) {
        return sizeof(T) == U || SupportBytes<T, Args...>();
    }
    return sizeof(T) == U;
}

using MaskReg = vector_bool;
using UnalignReg = vector_align;
using AddrReg = vector_address;

template <typename T>
PTO_INTERNAL MaskReg CreatePredicateImpl(uint32_t& scalar)
{
    MaskReg reg;
    if constexpr (sizeof(T) == 1) {
        reg = plt_b8(scalar, POST_UPDATE);
    } else if constexpr (sizeof(T) == 2) {
        reg = plt_b16(scalar, POST_UPDATE);
    } else if constexpr (sizeof(T) == 4) {
        reg = plt_b32(scalar, POST_UPDATE);
    }
    return reg;
}

template <typename T>
PTO_INTERNAL MaskReg CreatePredicate(uint32_t& scalar)
{
    return CreatePredicateImpl<T>(scalar);
}

template <typename T>
struct RegTensor {
    PTO_INTERNAL RegTensor() {};
    using RegType = typename TypeGet<T>::T;
    RegType reg;

    PTO_INTERNAL operator RegType&() { return reg; }
    AICORE void Print() const;
};

template <typename SrcType, typename DstType>
PTO_INTERNAL constexpr QuantMode_t GetCastPreQuantMode()
{
    QuantMode_t quantPre = QuantMode_t::NoQuant;
    if constexpr (caps::IsFP32<SrcType>()) {
        if constexpr (caps::IsBF16<DstType>()) {
            quantPre = QuantMode_t::F322BF16;
        } else if constexpr (caps::IsFP16<DstType>()) {
            quantPre = QuantMode_t::F322F16;
        }
    }
    return quantPre;
}

template <typename SrcType, typename DstType>
PTO_INTERNAL constexpr QuantMode_t GetScalarPreQuantMode()
{
    QuantMode_t quantPre = QuantMode_t::NoQuant;
    if constexpr (caps::IsFP32<SrcType>()) {
        if constexpr (caps::IsInt8<DstType>()) {
            quantPre = QuantMode_t::QF322B8_PRE;
        } else if constexpr (caps::IsHF8<DstType>()) {
            quantPre = QuantMode_t::QF322HIF8_PRE;
        } else if constexpr (caps::IsFP16<DstType>()) {
            quantPre = QuantMode_t::QF322F16_PRE;
        } else if constexpr (caps::IsBF16<DstType>()) {
            quantPre = QuantMode_t::QF322BF16_PRE;
        } else if constexpr (caps::IsFP8E4M3<DstType>()) {
            quantPre = QuantMode_t::QF322FP8_PRE;
        } else if constexpr (caps::IsFP32<DstType>()) {
            quantPre = QuantMode_t::QF322F32_PRE;
        }
    } else if constexpr (caps::IsSInt32<SrcType>()) {
        if constexpr (caps::IsInt8<DstType>()) {
            quantPre = QuantMode_t::REQ8;
        } else if constexpr (caps::IsFP16<DstType>()) {
            quantPre = QuantMode_t::DEQF16;
        } else if constexpr (caps::IsBF16<DstType>()) {
            quantPre = QuantMode_t::QS322BF16_PRE;
        }
    }
    return quantPre;
}

template <typename SrcType, typename DstType>
PTO_INTERNAL constexpr QuantMode_t GetVectorPreQuantMode()
{
    QuantMode_t quantPre = QuantMode_t::NoQuant;
    if constexpr (caps::IsFP32<SrcType>()) {
        if constexpr (caps::IsInt8<DstType>()) {
            quantPre = QuantMode_t::VQF322B8_PRE;
        } else if constexpr (caps::IsHF8<DstType>()) {
            quantPre = QuantMode_t::VQF322HIF8_PRE;
        } else if constexpr (caps::IsFP16<DstType>()) {
            quantPre = QuantMode_t::VQF322F16_PRE;
        } else if constexpr (caps::IsBF16<DstType>()) {
            quantPre = QuantMode_t::VQF322BF16_PRE;
        } else if constexpr (caps::IsFP8E4M3<DstType>()) {
            quantPre = QuantMode_t::VQF322FP8_PRE;
        } else if constexpr (caps::IsFP32<DstType>()) {
            quantPre = QuantMode_t::VQF322F32_PRE;
        }
    } else if constexpr (caps::IsSInt32<SrcType>()) {
        if constexpr (caps::IsInt8<DstType>()) {
            quantPre = QuantMode_t::VREQ8;
        } else if constexpr (caps::IsFP16<DstType>()) {
            quantPre = QuantMode_t::VDEQF16;
        } else if constexpr (caps::IsBF16<DstType>()) {
            quantPre = QuantMode_t::VQS322BF16_PRE;
        }
    }
    return quantPre;
}

template <typename DstTileData, typename SrcTileData, typename DstType, typename SrcType, bool isQuant = false>
PTO_INTERNAL void CheckTMovAccValid()
{
    static_assert((SrcTileData::Loc == TileType::Acc), "Source TileType only support Acc.");
    static_assert(
        (!SrcTileData::isRowMajor && SrcTileData::SFractal == SLayout::RowMajor),
        "Src fractal format should be (BFractal: ColMajor, SFractal: RowMajor).");
    static_assert(
        ((std::is_same<SrcType, float>::value) || (std::is_same<SrcType, int32_t>::value)),
        "Src data type only support float or int32_t.");
    if constexpr (isQuant) {
        if constexpr (std::is_same<SrcType, float>::value) {
            static_assert(
                (std::is_same<DstType, int8_t>::value) || (std::is_same<DstType, uint8_t>::value) ||
                    (std::is_same<DstType, hifloat8_t>::value) || (std::is_same<DstType, half>::value) ||
                    (std::is_same<DstType, bfloat16_t>::value) || (std::is_same<DstType, float8_e4m3_t>::value) ||
                    (std::is_same<DstType, float>::value),
                "The output data type must be restricted to int8_t/uint8_t/hifloat/bfloat8_t/half/bfloat16_t/ \
                    float8_e4m3_t/float.");
        } else if constexpr (std::is_same<SrcType, int32_t>::value) {
            static_assert(
                (std::is_same<DstType, int8_t>::value) || (std::is_same<DstType, uint8_t>::value) ||
                    (std::is_same<DstType, half>::value) || (std::is_same<DstType, bfloat16_t>::value),
                "The output data type must be restricted to int8_t/uint8_t/half/bfloat16_t.");
        }
    } else {
        if constexpr (std::is_same<SrcType, float>::value) {
            static_assert(
                (std::is_same<DstType, half>::value) || (std::is_same<DstType, bfloat16_t>::value) ||
                    (std::is_same<DstType, float>::value),
                "The output data type must be restricted to half/bfloat16_t/float.");
        } else if constexpr (std::is_same<SrcType, int32_t>::value) {
            static_assert(
                (std::is_same<DstType, int32_t>::value), "The output data type must be restricted to int32_t.");
        }
    }
    if constexpr (is_conv_tile_v<DstTileData>) {
        static_assert(DstTileData::Loc == TileType::Vec, "TMov ConvTile destination only support Vec.");
        static_assert(
            (DstTileData::layout == Layout::NCHW) || (DstTileData::layout == Layout::NCDHW),
            "TMov ConvTile destination only support NCHW or NCDHW.");
        static_assert(DstTileData::totalDimCount == 5, "TMov ConvTile destination shape must have 5 dimensions.");
    } else {
        static_assert(
            ((DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox) ||
             (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox) ||
             (!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::RowMajor)),
            "Only support nz2nz, nz2nd or nz2dn.");
    }
}

template <typename DstTileData, typename SrcTileData, AccToVecMode mode, QuantMode_t quantPre>
PTO_INTERNAL constexpr uint8_t GetDualDstCtl()
{
    if constexpr (mode == AccToVecMode::DualModeSplitM || mode == AccToVecMode::DualModeSplitN) {
#if defined(PTO_NPU_ARCH_A6)
        static_assert(
            mode != AccToVecMode::DualModeSplitM && mode != AccToVecMode::DualModeSplitN,
            "A6 (dav-9201) does not support dual-destination Acc->Vec moves "
            "(DualModeSplitM/DualModeSplitN); use SingleModeVec0 or a software split.");
#endif
        static_assert(quantPre == QuantMode_t::NoQuant, "Quant is not support in dual Dst Mode.");
        static_assert(
            (!(!DstTileData::isRowMajor && DstTileData::SFractal == SLayout::NoneBox)),
            "Dual Dst Mode is not support in nz2dn.");
        return ((mode == AccToVecMode::DualModeSplitM) ? 1 : 2);
    }
    return 0;
}

template <typename T>
struct Padding {
    using Type = std::conditional_t<
        sizeof(T) == sizeof(uint32_t), uint32_t, std::conditional_t<sizeof(T) == sizeof(uint16_t), uint16_t, uint8_t>>;

    PTO_INTERNAL static constexpr Type GetPaddingMin()
    {
        if constexpr (std::is_same_v<T, float>) {
            return (Type)0xff800000UL;
        } else if constexpr (std::is_same_v<T, half>) {
            return (Type)0xfc00UL;
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            return (Type)0xff80UL;
        } else if constexpr (std::is_same_v<T, int32_t>) {
            return (Type)0x80000000UL;
        } else if constexpr (std::is_same_v<T, int16_t>) {
            return (Type)0x8000UL;
        } else if constexpr (std::is_same_v<T, int8_t>) {
            return (Type)0x80UL;
        } else {
            return (Type)0;
        }
    }

    PTO_INTERNAL static constexpr Type GetPaddingMax()
    {
        if constexpr (std::is_same_v<T, float>) {
            return (Type)0x7f800000UL;
        } else if constexpr (std::is_same_v<T, half>) {
            return (Type)0x7c00UL;
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            return (Type)0x7f80UL;
        } else if constexpr (std::is_same_v<T, int32_t>) {
            return (Type)0x7fffffffUL;
        } else if constexpr (std::is_same_v<T, int16_t>) {
            return (Type)0x7fffUL;
        } else if constexpr (std::is_same_v<T, int8_t>) {
            return (Type)0x7fUL;
        } else {
            return (Type)(~(Type)0);
        }
    }

    static constexpr Type Null = (Type)0;
    static constexpr Type Zero = (Type)0;
    static constexpr Type Min = GetPaddingMin();
    static constexpr Type Max = GetPaddingMax();
};

} // namespace pto

#endif
