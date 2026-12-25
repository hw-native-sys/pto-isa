/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COSTMODEL_A5_VECTOR_VALIDATION_HPP
#define PTO_COSTMODEL_A5_VECTOR_VALIDATION_HPP

#include <algorithm>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include <pto/common/constants.hpp>
#include <pto/common/type.hpp>
#include <pto/costmodel/a5/vector_forms.hpp>

namespace pto::mocker {

template <typename T>
inline constexpr bool IsTileOperand = requires(const std::remove_cvref_t<T>& tile) {
    typename std::remove_cvref_t<T>::DType;
    std::remove_cvref_t<T>::Loc;
    std::remove_cvref_t<T>::Rows;
    std::remove_cvref_t<T>::Cols;
    std::remove_cvref_t<T>::isRowMajor;
    std::remove_cvref_t<T>::SFractal;
    tile.GetValidRow();
    tile.GetValidCol();
};

template <typename T>
inline bool HasValidVecTileShape(const T& tile)
{
    using Tile = std::remove_cvref_t<T>;
    if constexpr (!IsTileOperand<Tile>) {
        return false;
    } else if constexpr (Tile::Loc != TileType::Vec || Tile::SFractal != SLayout::NoneBox) {
        return false;
    } else {
        const auto rows = static_cast<int64_t>(tile.GetValidRow());
        const auto cols = static_cast<int64_t>(tile.GetValidCol());
        return rows > 0 && cols > 0 && rows <= Tile::Rows && cols <= Tile::Cols;
    }
}

template <typename T>
inline bool IsValidRowMajorVecTile(const T& tile)
{
    using Tile = std::remove_cvref_t<T>;
    if constexpr (!IsTileOperand<Tile>) {
        return false;
    } else if constexpr (!Tile::isRowMajor) {
        return false;
    } else {
        return HasValidVecTileShape(tile);
    }
}

template <typename A, typename B>
inline constexpr bool HasSameTileDType()
{
    if constexpr (!IsTileOperand<A> || !IsTileOperand<B>) {
        return false;
    } else {
        return std::is_same_v<typename std::remove_cvref_t<A>::DType, typename std::remove_cvref_t<B>::DType>;
    }
}

template <typename A, typename B>
inline bool HasMatchingVecTile(const A& a, const B& b)
{
    if constexpr (!HasSameTileDType<A, B>()) {
        return false;
    } else {
        return IsValidRowMajorVecTile(a) && IsValidRowMajorVecTile(b) && a.GetValidRow() == b.GetValidRow() &&
               a.GetValidCol() == b.GetValidCol();
    }
}

template <typename T>
inline bool IsValidRowReduceOutputTile(const T& tile)
{
    using Tile = std::remove_cvref_t<T>;
    if constexpr (!IsTileOperand<Tile>) {
        return false;
    } else if constexpr (!Tile::isRowMajor && Tile::Cols != 1) {
        return false;
    } else {
        return HasValidVecTileShape(tile);
    }
}

template <typename T>
inline constexpr bool IsIndex32Tile()
{
    if constexpr (!IsTileOperand<T>) {
        return false;
    } else {
        using D = typename std::remove_cvref_t<T>::DType;
        return std::is_same_v<D, int32_t> || std::is_same_v<D, uint32_t>;
    }
}

template <typename T>
inline constexpr bool IsIndex16Tile()
{
    if constexpr (!IsTileOperand<T>) {
        return false;
    } else {
        using D = typename std::remove_cvref_t<T>::DType;
        return std::is_same_v<D, int16_t> || std::is_same_v<D, uint16_t>;
    }
}

template <typename T>
inline constexpr bool IsMaskTile()
{
    if constexpr (!IsTileOperand<T>) {
        return false;
    } else {
        using D = typename std::remove_cvref_t<T>::DType;
        return std::is_integral_v<D> && std::is_unsigned_v<D> && sizeof(D) <= sizeof(uint32_t);
    }
}

template <typename T>
inline constexpr bool IsFloatingElement()
{
    return std::is_floating_point_v<T> || std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>;
}

template <lightweight::PtoOpcode Op, typename Dst, typename... Rest>
inline bool IsValidElementwiseVectorCall(const Dst& dst, const Rest&... rest)
{
    using PtoOp = lightweight::PtoOpcode;
    auto args = std::forward_as_tuple(rest...);
    if constexpr (Op == PtoOp::TTRI) {
        return IsValidRowMajorVecTile(dst);
    } else if constexpr (Op == PtoOp::TEXPANDS && sizeof...(Rest) == 1) {
        using Scalar = std::remove_cvref_t<decltype(std::get<0>(args))>;
        using D = typename std::remove_cvref_t<Dst>::DType;
        return !IsTileOperand<Scalar> && HasValidVecTileShape(dst) &&
               (sizeof(D) != sizeof(uint64_t) || std::remove_cvref_t<Dst>::isRowMajor);
    } else if constexpr (MatchesOpcode<PtoOp::TABS, PtoOp::TNEG, PtoOp::TRECIP>(Op) && sizeof...(Rest) == 1) {
        return HasMatchingVecTile(dst, std::get<0>(args));
    } else if constexpr (
        MatchesOpcode<
            PtoOp::TADD, PtoOp::TSUB, PtoOp::TMUL, PtoOp::TMIN, PtoOp::TMAX, PtoOp::TDIV, PtoOp::TFMOD, PtoOp::TSHL,
            PtoOp::TSHR>(Op) &&
        sizeof...(Rest) == 2) {
        return HasMatchingVecTile(dst, std::get<0>(args)) && HasMatchingVecTile(dst, std::get<1>(args));
    } else if constexpr (MatchesOpcode<PtoOp::TPOW, PtoOp::TREM>(Op) && sizeof...(Rest) == 3) {
        const auto& tmp = std::get<2>(args);
        if (!IsValidRowMajorVecTile(tmp)) {
            return false;
        }
        const bool tmpShapeOk = !IsFloatingElement<typename std::remove_cvref_t<Dst>::DType>() ||
                                (tmp.GetValidRow() == dst.GetValidRow() && tmp.GetValidCol() == dst.GetValidCol());
        return HasMatchingVecTile(dst, std::get<0>(args)) && HasMatchingVecTile(dst, std::get<1>(args)) &&
               (Op != PtoOp::TPOW || tmpShapeOk);
    }
    return false;
}

template <lightweight::PtoOpcode Op, typename Dst, typename... Rest>
inline bool IsValidScalarVectorCall(const Dst& dst, const Rest&... rest)
{
    using PtoOp = lightweight::PtoOpcode;
    auto args = std::forward_as_tuple(rest...);
    if constexpr (
        MatchesOpcode<
            PtoOp::TADDS, PtoOp::TSUBS, PtoOp::TMULS, PtoOp::TDIVS, PtoOp::TMINS, PtoOp::TMAXS, PtoOp::TFMODS,
            PtoOp::TANDS, PtoOp::TORS, PtoOp::TSHLS, PtoOp::TSHRS>(Op) &&
        sizeof...(Rest) == 2) {
        using Arg0 = std::remove_cvref_t<decltype(std::get<0>(args))>;
        using Arg1 = std::remove_cvref_t<decltype(std::get<1>(args))>;
        if constexpr (IsTileOperand<Arg0> && !IsTileOperand<Arg1>) {
            return HasMatchingVecTile(dst, std::get<0>(args));
        } else if constexpr (Op == PtoOp::TDIVS && !IsTileOperand<Arg0> && IsTileOperand<Arg1>) {
            return HasMatchingVecTile(dst, std::get<1>(args));
        }
    } else if constexpr (MatchesOpcode<PtoOp::TPOWS, PtoOp::TREMS, PtoOp::TXORS>(Op) && sizeof...(Rest) == 3) {
        using Arg1 = std::remove_cvref_t<decltype(std::get<1>(args))>;
        return !IsTileOperand<Arg1> && HasMatchingVecTile(dst, std::get<0>(args)) &&
               IsValidRowMajorVecTile(std::get<2>(args));
    }
    return false;
}

template <lightweight::PtoOpcode Op, typename Dst, typename... Rest>
inline bool IsValidRowReductionVectorCall(const Dst& dst, const Rest&... rest)
{
    using PtoOp = lightweight::PtoOpcode;
    auto args = std::forward_as_tuple(rest...);
    if constexpr (MatchesOpcode<PtoOp::TROWSUM, PtoOp::TROWMAX, PtoOp::TROWMIN>(Op) && sizeof...(Rest) == 2) {
        const auto& src = std::get<0>(args);
        const auto& tmp = std::get<1>(args);
        if constexpr (!HasSameTileDType<Dst, decltype(src)>()) {
            return false;
        } else {
            return IsValidRowReduceOutputTile(dst) && IsValidRowMajorVecTile(src) && HasValidVecTileShape(tmp) &&
                   src.GetValidRow() == dst.GetValidRow();
        }
    } else if constexpr (MatchesOpcode<PtoOp::TROWARGMAX, PtoOp::TROWARGMIN>(Op) && sizeof...(Rest) == 2) {
        const auto& src = std::get<0>(args);
        const auto& tmp = std::get<1>(args);
        if constexpr (!IsIndex32Tile<Dst>() || !IsTileOperand<decltype(src)>) {
            return false;
        } else {
            return IsValidRowReduceOutputTile(dst) && IsValidRowMajorVecTile(src) && HasValidVecTileShape(tmp) &&
                   src.GetValidRow() == dst.GetValidRow();
        }
    } else if constexpr (MatchesOpcode<PtoOp::TROWARGMAX, PtoOp::TROWARGMIN>(Op) && sizeof...(Rest) == 3) {
        const auto& dstIdx = std::get<0>(args);
        const auto& src = std::get<1>(args);
        const auto& tmp = std::get<2>(args);
        if constexpr (!HasSameTileDType<Dst, decltype(src)>() || !IsTileOperand<decltype(dstIdx)>) {
            return false;
        } else {
            using SrcDType = typename std::remove_cvref_t<decltype(src)>::DType;
            constexpr bool idxOk = IsIndex32Tile<decltype(dstIdx)>() ||
                                   (sizeof(SrcDType) == sizeof(uint16_t) && IsIndex16Tile<decltype(dstIdx)>());
            return idxOk && IsValidRowReduceOutputTile(dst) && IsValidRowReduceOutputTile(dstIdx) &&
                   IsValidRowMajorVecTile(src) && HasValidVecTileShape(tmp) && src.GetValidRow() == dst.GetValidRow() &&
                   src.GetValidRow() == dstIdx.GetValidRow();
        }
    }
    return false;
}

template <lightweight::PtoOpcode Op, typename Dst, typename... Rest>
inline bool IsValidColReductionVectorCall(const Dst& dst, const Rest&... rest)
{
    using PtoOp = lightweight::PtoOpcode;
    auto args = std::forward_as_tuple(rest...);
    if constexpr (MatchesOpcode<PtoOp::TCOLSUM, PtoOp::TCOLPROD, PtoOp::TCOLMAX, PtoOp::TCOLMIN>(Op)) {
        if constexpr (sizeof...(Rest) == 1 || (Op == PtoOp::TCOLSUM && sizeof...(Rest) == 3)) {
            const auto& src = std::get<0>(args);
            if constexpr (!HasSameTileDType<Dst, decltype(src)>()) {
                return false;
            } else {
                const bool baseOk = IsValidRowMajorVecTile(dst) && IsValidRowMajorVecTile(src) &&
                                    dst.GetValidRow() == 1 && src.GetValidCol() == dst.GetValidCol();
                if constexpr (sizeof...(Rest) == 3) {
                    return baseOk && HasValidVecTileShape(std::get<1>(args));
                }
                return baseOk;
            }
        }
    } else if constexpr (MatchesOpcode<PtoOp::TCOLARGMAX, PtoOp::TCOLARGMIN>(Op) && sizeof...(Rest) == 2) {
        const auto& src = std::get<0>(args);
        const auto& tmp = std::get<1>(args);
        if constexpr (!IsIndex32Tile<Dst>() || !HasSameTileDType<decltype(tmp), decltype(src)>()) {
            return false;
        } else {
            using SrcDType = typename std::remove_cvref_t<decltype(src)>::DType;
            return sizeof(SrcDType) <= sizeof(uint32_t) && IsValidRowMajorVecTile(dst) && IsValidRowMajorVecTile(src) &&
                   HasValidVecTileShape(tmp) && dst.GetValidRow() == 1 && src.GetValidCol() == dst.GetValidCol();
        }
    }
    return false;
}

template <typename Dst, typename Broad>
inline bool IsValidRowBroadcastOperand(const Dst& dst, const Broad& broad)
{
    if constexpr (!IsTileOperand<Broad>) {
        return false;
    } else {
        constexpr uint64_t kBlockBytes = 32;
        using D = typename std::remove_cvref_t<Dst>::DType;
        using BroadTile = std::remove_cvref_t<Broad>;
        const auto broadCols = static_cast<uint64_t>(broad.GetValidCol());
        const bool validWidth = broadCols == 1 || (BroadTile::isRowMajor && broadCols == kBlockBytes / sizeof(D));
        return HasValidVecTileShape(broad) && broad.GetValidRow() == dst.GetValidRow() && validWidth;
    }
}

template <lightweight::PtoOpcode Op, typename Dst, typename... Rest>
inline bool IsValidExpandVectorCall(const Dst& dst, const Rest&... rest)
{
    using PtoOp = lightweight::PtoOpcode;
    auto args = std::forward_as_tuple(rest...);
    if constexpr (Op == PtoOp::TROWEXPAND && sizeof...(Rest) == 1) {
        const auto& src = std::get<0>(args);
        return HasSameTileDType<Dst, decltype(src)>() && IsValidRowMajorVecTile(dst) && HasValidVecTileShape(src) &&
               src.GetValidRow() == dst.GetValidRow();
    } else if constexpr (
        MatchesOpcode<
            PtoOp::TROWEXPANDADD, PtoOp::TROWEXPANDSUB, PtoOp::TROWEXPANDMUL, PtoOp::TROWEXPANDDIV,
            PtoOp::TROWEXPANDMAX, PtoOp::TROWEXPANDMIN>(Op) &&
        sizeof...(Rest) == 2) {
        const auto& src0 = std::get<0>(args);
        const auto& src1 = std::get<1>(args);
        const bool src0Full = HasMatchingVecTile(dst, src0) && IsValidRowBroadcastOperand(dst, src1);
        const bool src1Full = HasMatchingVecTile(dst, src1) && IsValidRowBroadcastOperand(dst, src0);
        return HasSameTileDType<Dst, decltype(src0)>() && HasSameTileDType<Dst, decltype(src1)>() &&
               (src0Full || src1Full);
    } else if constexpr (Op == PtoOp::TCOLEXPAND && sizeof...(Rest) == 1) {
        const auto& src = std::get<0>(args);
        return HasSameTileDType<Dst, decltype(src)>() && IsValidRowMajorVecTile(dst) && IsValidRowMajorVecTile(src) &&
               src.GetValidRow() == 1 && src.GetValidCol() == dst.GetValidCol();
    } else if constexpr (
        MatchesOpcode<
            PtoOp::TCOLEXPANDADD, PtoOp::TCOLEXPANDSUB, PtoOp::TCOLEXPANDMUL, PtoOp::TCOLEXPANDDIV,
            PtoOp::TCOLEXPANDMAX, PtoOp::TCOLEXPANDMIN>(Op) &&
        sizeof...(Rest) == 2) {
        const auto& src0 = std::get<0>(args);
        const auto& src1 = std::get<1>(args);
        const bool src0Full = HasMatchingVecTile(dst, src0) && IsValidRowMajorVecTile(src1) &&
                              src1.GetValidRow() == 1 && src1.GetValidCol() == dst.GetValidCol();
        const bool src1Full = HasMatchingVecTile(dst, src1) && IsValidRowMajorVecTile(src0) &&
                              src0.GetValidRow() == 1 && src0.GetValidCol() == dst.GetValidCol();
        return HasSameTileDType<Dst, decltype(src0)>() && HasSameTileDType<Dst, decltype(src1)>() &&
               (src0Full || src1Full);
    }
    return false;
}

template <lightweight::PtoOpcode Op, typename Dst, typename... Rest>
inline bool IsValidPartialOrSelectVectorCall(const Dst& dst, const Rest&... rest)
{
    using PtoOp = lightweight::PtoOpcode;
    auto args = std::forward_as_tuple(rest...);
    if constexpr (
        MatchesOpcode<PtoOp::TPARTADD, PtoOp::TPARTMUL, PtoOp::TPARTMAX, PtoOp::TPARTMIN>(Op) && sizeof...(Rest) == 2) {
        const auto& src0 = std::get<0>(args);
        const auto& src1 = std::get<1>(args);
        if constexpr (!HasSameTileDType<Dst, decltype(src0)>() || !HasSameTileDType<Dst, decltype(src1)>()) {
            return false;
        } else {
            if (!IsValidRowMajorVecTile(dst) || !IsValidRowMajorVecTile(src0) || !IsValidRowMajorVecTile(src1)) {
                return false;
            }
            const auto dR = dst.GetValidRow();
            const auto dC = dst.GetValidCol();
            const auto s0R = src0.GetValidRow();
            const auto s0C = src0.GetValidCol();
            const auto s1R = src1.GetValidRow();
            const auto s1C = src1.GetValidCol();
            return ((dR == s0R && dC == s0C) || (dR == s1R && dC == s1C)) && std::max(s0R, s1R) == dR &&
                   std::max(s0C, s1C) == dC;
        }
    } else if constexpr (Op == PtoOp::TSEL && sizeof...(Rest) == 4) {
        const auto& mask = std::get<0>(args);
        const auto& src0 = std::get<1>(args);
        const auto& src1 = std::get<2>(args);
        const auto& tmp = std::get<3>(args);
        return HasMatchingVecTile(dst, src0) && HasMatchingVecTile(dst, src1) && IsMaskTile<decltype(mask)>() &&
               IsValidRowMajorVecTile(mask) && HasValidVecTileShape(tmp) && mask.GetValidRow() == dst.GetValidRow();
    } else if constexpr (Op == PtoOp::TSELS && sizeof...(Rest) == 4) {
        const auto& mask = std::get<0>(args);
        const auto& src = std::get<1>(args);
        const auto& tmp = std::get<2>(args);
        using Scalar = std::remove_cvref_t<decltype(std::get<3>(args))>;
        return !IsTileOperand<Scalar> && HasMatchingVecTile(dst, src) && IsMaskTile<decltype(mask)>() &&
               IsValidRowMajorVecTile(mask) && HasValidVecTileShape(tmp) && mask.GetValidRow() == dst.GetValidRow();
    }
    return false;
}

template <lightweight::PtoOpcode Op, typename Dst, typename... Rest>
inline bool IsValidA5VectorCall(const Dst& dst, const Rest&... rest)
{
    if constexpr (!IsTileOperand<Dst>) {
        return false;
    } else {
        return IsValidElementwiseVectorCall<Op>(dst, rest...) || IsValidScalarVectorCall<Op>(dst, rest...) ||
               IsValidRowReductionVectorCall<Op>(dst, rest...) || IsValidColReductionVectorCall<Op>(dst, rest...) ||
               IsValidExpandVectorCall<Op>(dst, rest...) || IsValidPartialOrSelectVectorCall<Op>(dst, rest...);
    }
}

template <typename Tmp>
inline uint64_t ContiguousVecTileElements(const Tmp&)
{
    using Tile = std::remove_cvref_t<Tmp>;
    if constexpr (Tile::Rows == 1 || Tile::RowStride == Tile::Cols) {
        return static_cast<uint64_t>(Tile::Rows) * static_cast<uint64_t>(Tile::Cols);
    }
    return static_cast<uint64_t>(Tile::Cols);
}

template <typename SrcDType, typename Dst, typename Src, typename Idx, typename... Tmp>
inline bool HasValidA5Sort32Storage(uint64_t srcCols, const Dst&, const Src&, const Idx&, const Tmp&... tmp)
{
    constexpr uint64_t kSort32BlockElements = 32;
    constexpr uint64_t kSort32MaxRepeats = 255;
    constexpr uint64_t kMaxUbTmpBytes = kSort32BlockElements * kSort32MaxRepeats;
    constexpr uint64_t kDstColFactor = sizeof(uint64_t) / sizeof(SrcDType);
    const uint64_t paddedCols = ((srcCols + kSort32BlockElements - 1) / kSort32BlockElements) * kSort32BlockElements;
    const bool aligned = srcCols % kSort32BlockElements == 0;
    if constexpr (sizeof...(Tmp) == 0) {
        if (!aligned) {
            return false;
        }
    }
    if (static_cast<uint64_t>(std::remove_cvref_t<Src>::Cols) < paddedCols ||
        static_cast<uint64_t>(std::remove_cvref_t<Idx>::Cols) < paddedCols ||
        static_cast<uint64_t>(std::remove_cvref_t<Dst>::Cols) < paddedCols * kDstColFactor) {
        return false;
    }
    if constexpr (sizeof...(Tmp) == 1) {
        if (!aligned) {
            // A5 TSORT32 copies the full row to tmp when row bytes <= 8160,
            // and switches to tail-only chunking (one 32-element block) above it.
            const uint64_t srcRowBytes = srcCols * sizeof(SrcDType);
            const uint64_t requiredTmpElements = srcRowBytes <= kMaxUbTmpBytes ? paddedCols : kSort32BlockElements;
            if (!((ContiguousVecTileElements(tmp) >= requiredTmpElements) && ...)) {
                return false;
            }
        }
    }
    return true;
}

template <typename Dst, typename Src, typename Idx, typename... Tmp>
inline bool IsValidA5Sort32Call(const Dst& dst, const Src& src, const Idx& idx, const Tmp&... tmp)
{
    if constexpr (
        !HasSameTileDType<Dst, Src>() || !IsTileOperand<Idx> ||
        !std::is_same_v<typename std::remove_cvref_t<Idx>::DType, uint32_t>) {
        return false;
    } else if constexpr (!((HasSameTileDType<Tmp, Src>()) && ...)) {
        return false;
    } else {
        using SrcDType = typename std::remove_cvref_t<Src>::DType;
        if constexpr (!std::is_same_v<SrcDType, half> && !std::is_same_v<SrcDType, float>) {
            return false;
        }
        if (!IsValidRowMajorVecTile(dst) || !IsValidRowMajorVecTile(src) || !IsValidRowMajorVecTile(idx) ||
            !(IsValidRowMajorVecTile(tmp) && ...)) {
            return false;
        }
        constexpr uint64_t kDstColFactor = sizeof(uint64_t) / sizeof(SrcDType);
        const auto srcRows = static_cast<uint64_t>(src.GetValidRow());
        const auto srcCols = static_cast<uint64_t>(src.GetValidCol());
        const auto dstRows = static_cast<uint64_t>(dst.GetValidRow());
        const auto dstCols = static_cast<uint64_t>(dst.GetValidCol());
        const auto idxRows = static_cast<uint64_t>(idx.GetValidRow());
        const auto idxCols = static_cast<uint64_t>(idx.GetValidCol());
        const bool rowMatch = srcRows == dstRows && (idxRows == 1 || srcRows == idxRows);
        if (!rowMatch || idxCols < srcCols || dstCols < srcCols * kDstColFactor) {
            return false;
        }
        return HasValidA5Sort32Storage<SrcDType>(srcCols, dst, src, idx, tmp...);
    }
}

} // namespace pto::mocker

#endif // PTO_COSTMODEL_A5_VECTOR_VALIDATION_HPP
