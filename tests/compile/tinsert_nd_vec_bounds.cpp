/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Compile from the repository root with the A5 device compiler:
// bisheng -xcce --cce-aicore-arch=dav-c310-vec --cce-aicore-only -DREGISTER_BASE -std=c++17 -I include -I pkg_inc
//         -fsyntax-only -Xclang -verify -Xclang -verify-ignore-unexpected=note tests/compile/tinsert_nd_vec_bounds.cpp
#include <pto/pto-inst.hpp>

using namespace pto;

using DstND = Tile<TileType::Vec, float, 16, 16, BLayout::RowMajor>;
using AlignedSubview = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 8, 8>;
using UnalignedSubview = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 8, 5>;
using FullSubview = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 16, 16>;
using UnitSubview = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 1, 1>;
using TallSubview = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 17, 8>;
using WideSubview = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 8, 17>;
using LargeSubview = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, 20, 20>;

using DynamicView = Tile<TileType::Vec, float, 16, 16, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
using RowBoundedDynamicView = Tile<TileType::Vec, float, 32, 16, BLayout::RowMajor, 8, DYNAMIC>;
using ColBoundedDynamicView = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, DYNAMIC, 5>;
using TallDynamicView = Tile<TileType::Vec, float, 32, 16, BLayout::RowMajor, DYNAMIC, 8>;
using WideDynamicView = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, 8, DYNAMIC>;
using LargeDynamicView = Tile<TileType::Vec, float, 32, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC>;

using DstHif8 = Tile<TileType::Vec, hifloat8_t, 32, 32, BLayout::RowMajor>;
using Hif8Subview = Tile<TileType::Vec, hifloat8_t, 64, 64, BLayout::RowMajor, 8, 5>;
using DstPackedFp4 = Tile<TileType::Vec, float4_e2m1x2_t, 16, 64, BLayout::RowMajor>;
using PackedFp4Subview = Tile<TileType::Vec, float4_e2m1x2_t, 16, 128, BLayout::RowMajor, 8, 64>;

using DstNZ = Tile<TileType::Vec, float, 16, 16, BLayout::ColMajor, 16, 16, SLayout::RowMajor>;
using NZSubview = Tile<TileType::Vec, float, 32, 32, BLayout::ColMajor, 16, 16, SLayout::RowMajor>;
using WideNZ = Tile<TileType::Vec, float, 16, 32, BLayout::ColMajor, 16, 32, SLayout::RowMajor>;
using WideDynamicNZ = Tile<TileType::Vec, float, 16, 32, BLayout::ColMajor, 16, DYNAMIC, SLayout::RowMajor>;
using ColMajorND = Tile<TileType::Vec, float, 16, 16, BLayout::ColMajor, 16, 16, SLayout::NoneBox>;

AICORE void checkStaticSubviews(
    DstND& dst, AlignedSubview& aligned, UnalignedSubview& unaligned, FullSubview& full, UnitSubview& unit,
    TallSubview& tall, WideSubview& wide, LargeSubview& larger)
{
    TINSERT(dst, aligned, 0, 0);
    TINSERT(dst, unaligned, 0, 0);
    TINSERT(dst, full, 0, 0);
    TINSERT(dst, unit, 5, 7);

    TINSERT(dst, tall, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source rows must not exceed destination rows}}

    TINSERT(dst, wide, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source cols must not exceed destination cols}}

    TINSERT(dst, larger, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source rows must not exceed destination rows}}

    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source cols must not exceed destination cols}}
}

AICORE void checkDynamicViews(
    DstND& dst, DynamicView& dyn, RowBoundedDynamicView& rowBounded, ColBoundedDynamicView& colBounded,
    TallDynamicView& tallDyn, WideDynamicView& wideDyn, LargeDynamicView& largeDyn)
{
    TINSERT(dst, dyn, 0, 0);
    TINSERT(dst, rowBounded, 0, 0);
    TINSERT(dst, colBounded, 0, 0);

    TINSERT(dst, tallDyn, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source rows must not exceed destination rows}}

    TINSERT(dst, wideDyn, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source cols must not exceed destination cols}}

    TINSERT(dst, largeDyn, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source rows must not exceed destination rows}}

    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source cols must not exceed destination cols}}
}

AICORE void checkPackedDtypes(DstHif8& dstHif8, Hif8Subview& srcHif8, DstPackedFp4& dstFp4, PackedFp4Subview& srcFp4)
{
    TINSERT(dstHif8, srcHif8, 0, 0);
    TINSERT(dstFp4, srcFp4, 4, 0);
}

AICORE void checkNzAndLayoutViews(
    DstNZ& dstNz, NZSubview& subNz, WideNZ& wideNz, WideDynamicNZ& wideDynNz, ColMajorND& dstDn, ColMajorND& srcDn)
{
    TINSERT(dstNz, subNz, 0, 0);

    TINSERT(dstNz, wideNz, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source cols must not exceed destination cols}}

    TINSERT(dstNz, wideDynNz, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source cols must not exceed destination cols}}

    TINSERT(dstDn, srcDn, 0, 0); // expected-note {{in instantiation}}
    // expected-error@pto/common/arch/register/tinsert_common.hpp:* {{Source and destination layout must match}}
}
