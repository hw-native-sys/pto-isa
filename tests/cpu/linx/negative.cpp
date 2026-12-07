/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
using namespace pto;
using V = Tile<Location::Vec, float, 1, 32>;
using I = Tile<Location::Vec, uint32_t, 1, 32>;
void rejected(V& v, I& i, float* ptr)
{
#if LINX_NEGATIVE == 1
    TADD(reinterpret_tile<uint32_t>(v), i, i);
#elif LINX_NEGATIVE == 2
    TADD(v, TileWriter<V>{}, v);
#elif LINX_NEGATIVE == 3
    TileReader<V> dangling(V{});
#elif LINX_NEGATIVE == 4
    global_tensor<const float, RowMajor<1, 32> > memory(ptr);
    TSTORE(memory, v);
#elif LINX_NEGATIVE == 5
    auto wrong = reinterpret_tile<uint64_t>(v);
#elif LINX_NEGATIVE == 6
    TSEL(v, i, v, v);
#elif LINX_NEGATIVE == 7
    TLOAD(i, global_tensor<float, RowMajor<1, 32> >(ptr));
#elif LINX_NEGATIVE == 8
    TADD(v, V{}, v);
#elif LINX_NEGATIVE == 9
    TileWriter<V> writer;
    TileReader reader(writer);
#elif LINX_NEGATIVE == 10
    Tile<Location::Vec, float, 1, 64> larger;
    GMOV(v, 0, larger);
#elif LINX_NEGATIVE == 11
    GMOV(v, 0, i);
#elif LINX_NEGATIVE == 12
    CubeTileN8<float, 4, 8> a, b;
    GMOV(a, 0, b);
#elif LINX_NEGATIVE == 13
    Tile<Location::Vec, float, 1, 32> offsets;
    MGATHER(v, global_tensor<float, RowMajor<1, 32> >(ptr), offsets);
#elif LINX_NEGATIVE == 14
    MGATHER(i, global_tensor<float, RowMajor<1, 32> >(ptr), i);
#elif LINX_NEGATIVE == 15
    Tile<Location::Vec, float, 64, 512> oversizedLocal;
#elif LINX_NEGATIVE == 16
    CubeTileM16<__half, 16, 16> a;
    CubeTileN8<__half, 16, 8> b;
    CubeAccumulatorM16<float, 16, 8> d;
    TMATMUL(d, a, b, fixp::keep_acc().acc_hint());
#elif LINX_NEGATIVE == 17
    CubeTileM16<__half, 16, 16> a;
    CubeTileN8<__half, 16, 8> b;
    CubeAccumulatorM16<float, 16, 8> c, d;
    TMATMUL_ACC(d, c, a, b, fixp::keep_acc().relu().raw_acc());
#elif LINX_NEGATIVE == 18
    CubeTileM16<__half, 1, 32> vec;
    CubeTileN8<__half, 32, 8> mtx;
    CubeAccumulatorM16<float, 1, 8> c, d;
    VecTileM32<uint8_t, 32, 4, 1, 1> scale;
    TGEMV_ACC(d, c, mtx, vec, fixp::keep_acc().cscale(scale));
#elif LINX_NEGATIVE == 19
    Tile<Location::Vec, __fp4_hif4x2, 1, 128> hif4;
    Tile<Location::Vec, float, 1, 256> dst;
    TCVT(dst, hif4);
#elif LINX_NEGATIVE == 20
    Tile<Location::Vec, __fp8_e6m2, 1, 128> e6m2;
    Tile<Location::Vec, __half, 1, 128> dst;
    TCVT<LINX_RTZ>(dst, e6m2);
#elif LINX_NEGATIVE == 21
    CubeTileN8<float, 4, 8> n8Src;
    CubeTileN8<int32_t, 4, 8> n8Dst;
    TCVT(n8Dst, n8Src);
#elif LINX_NEGATIVE == 22
    Tile<Location::Vec, float, 1, 32> src;
    Tile<Location::Vec, int32_t, 1, 64> dst;
    TCVT(dst, src);
#elif LINX_NEGATIVE == 23
    CubeTileM16<__half, 16, 16> a;
    CubeTileN8<__half, 16, 8> b;
    CubeAccumulatorM16<float, 16, 8> c, d;
    TMATMUL_ACC(d, c, a, b, fixp::keep_acc().cscale_enable());
#elif LINX_NEGATIVE == 24
    using pto::TCI_2D;
#elif LINX_NEGATIVE == 25
    using pto::TCI_COL;
#elif LINX_NEGATIVE == 26
    using pto::TCI_ROW;
#elif LINX_NEGATIVE == 27
    using pto::TLOAD_CUBE;
#elif LINX_NEGATIVE == 28
    using pto::TSTORE_PART;
#elif LINX_NEGATIVE == 29
    using pto::TMOV_CUBE_TO_SHARED_ND;
#elif LINX_NEGATIVE == 30
    using pto::TMOV_SHARED_ND_TO_CUBE;
#elif LINX_NEGATIVE == 31
    using pto::TSTORE_ATOMIC_ADD;
#elif LINX_NEGATIVE == 32
    using pto::TSTORE_ATOMIC_AND;
#elif LINX_NEGATIVE == 33
    using pto::TSTORE_ATOMIC_DEC;
#elif LINX_NEGATIVE == 34
    using pto::TSTORE_ATOMIC_INC;
#elif LINX_NEGATIVE == 35
    using pto::TSTORE_ATOMIC_MAX;
#elif LINX_NEGATIVE == 36
    using pto::TSTORE_ATOMIC_MIN;
#elif LINX_NEGATIVE == 37
    using pto::TSTORE_ATOMIC_OR;
#elif LINX_NEGATIVE == 38
    using pto::TSTORE_ATOMIC_XOR;
#elif LINX_NEGATIVE == 39
    using pto::TIMG2COL;
#endif
}
