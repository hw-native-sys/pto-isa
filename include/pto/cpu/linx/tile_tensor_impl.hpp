/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_TILE_TENSOR_IMPL_H_
#include <pto/cpu/linx/pto_tile.hpp>
#endif

#ifndef PTO_CPU_LINX_TILE_TENSOR_IMPL_H_
#define PTO_CPU_LINX_TILE_TENSOR_IMPL_H_

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN

template <
    Location Loc_, typename Element_, const int Rows_, const int Cols_, const BLayout B_Fractal_, const int RowValid_,
    const int ColValid_, const SLayout S_Fractal_, const int S_FractalSize_, const PadValue PadVal_,
    const CompactMode Compact_, const bool ElementProfile_>
template <int RowMask, int ColMask>
inline Tile<
    Loc_, Element_, Rows_, Cols_, B_Fractal_, RowValid_, ColValid_, S_Fractal_, S_FractalSize_, PadVal_, Compact_,
    ElementProfile_>::Tile(std::enable_if_t<(RowMask > 0) && (ColMask > 0), DType> s)
{
    static_assert(IsValidLocalActiveSize, "Local Tile capacity exceeds 64 KiB");
    linx_cpu::fillDimensions(*this, s, 0, 0, 0);
}

template <
    Location Loc_, typename Element_, const int Rows_, const int Cols_, const BLayout B_Fractal_, const int RowValid_,
    const int ColValid_, const SLayout S_Fractal_, const int S_FractalSize_, const PadValue PadVal_,
    const CompactMode Compact_, const bool ElementProfile_>
template <int RowMask, int ColMask>
inline Tile<
    Loc_, Element_, Rows_, Cols_, B_Fractal_, RowValid_, ColValid_, S_Fractal_, S_FractalSize_, PadVal_, Compact_,
    ElementProfile_>::
    Tile(
        typename Tile::DType s, std::enable_if_t<RowMask == -1 && ColMask == -1, size_t> ValidRow,
        std::enable_if_t<RowMask == -1 && ColMask == -1, size_t> ValidCol)
{
    static_assert(IsValidLocalActiveSize, "Local Tile capacity exceeds 64 KiB");
    RowMaskInternal = ValidRow;
    ColMaskInternal = ValidCol;
    linx_cpu::fillDimensions(*this, s, 0, 0, 0);
}

template <
    Location Loc_, typename Element_, const int Rows_, const int Cols_, const BLayout B_Fractal_, const int RowValid_,
    const int ColValid_, const SLayout S_Fractal_, const int S_FractalSize_, const PadValue PadVal_,
    const CompactMode Compact_, const bool ElementProfile_>
template <int RowMask, int ColMask>
inline Tile<
    Loc_, Element_, Rows_, Cols_, B_Fractal_, RowValid_, ColValid_, S_Fractal_, S_FractalSize_, PadVal_, Compact_,
    ElementProfile_>::Tile(typename Tile::DType s, std::enable_if_t<(RowMask == -1) && (ColMask > 0), size_t> ValidRow)
{
    static_assert(IsValidLocalActiveSize, "Local Tile capacity exceeds 64 KiB");
    RowMaskInternal = ValidRow;
    linx_cpu::fillDimensions(*this, s, 0, 0, 0);
}

template <
    Location Loc_, typename Element_, const int Rows_, const int Cols_, const BLayout B_Fractal_, const int RowValid_,
    const int ColValid_, const SLayout S_Fractal_, const int S_FractalSize_, const PadValue PadVal_,
    const CompactMode Compact_, const bool ElementProfile_>
template <int RowMask, int ColMask>
inline Tile<
    Loc_, Element_, Rows_, Cols_, B_Fractal_, RowValid_, ColValid_, S_Fractal_, S_FractalSize_, PadVal_, Compact_,
    ElementProfile_>::Tile(DType s, std::enable_if_t<(RowMask > 0) && (ColMask == -1), size_t> ValidCol)
{
    static_assert(IsValidLocalActiveSize, "Local Tile capacity exceeds 64 KiB");
    ColMaskInternal = ValidCol;
    linx_cpu::fillDimensions(*this, s, 0, 0, 0);
}

PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto

#endif
