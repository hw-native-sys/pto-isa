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
template <typename T, int R, int C>
using Mem = global_tensor<T, RowMajor<R, C>>;
constexpr TIMG2COLParams imageParams(unsigned h, unsigned w, unsigned channels)
{
    return {
        uint64_t(h) | (uint64_t(w) << 16) | (uint64_t(channels) << 32) | (uint64_t(1) << 48) | (uint64_t(1) << 56),
        (uint64_t(1) << 32) | (uint64_t(1) << 37) | (uint64_t(1) << 42) | (uint64_t(1) << 48), 0};
}
void imageND(float* input, float* output)
{
    CubeTileM16<float, 16, 8> d;
    Mem<float, 16, 3> src(input);
    Mem<float, 16, 8> out(output);
    auto p = imageParams(4, 4, 3);
    TIMG2COL(d, src, p.param0, p.param1, p.param2);
    if (get_thread_idx() == 0)
        TSTORE(out, d);
}
void imageDN(float* input, float* output)
{
    using S = Tile<Location::Left, float, 16, 8>;
    SharedTile<S> shared;
    S local;
    Mem<float, 3, 16> src(input);
    Mem<float, 16, 8> out(output);
    TIMG2COL<DN2ND, 8>(shared, src, imageParams(4, 4, 3));
    TMOV(local, shared);
    TSTORE(out, local);
}
void weights(float* input, float* output)
{
    using S = SharedMatrixRight<float, 8, 8>;
    SharedTile<S> shared;
    S local;
    Mem<float, 8, 3> src(input);
    Mem<float, 8, 8> out(output);
    TLOAD<OHWI2NK, 8>(shared, src, make_weight_tload_params(3, 8, 1, 1));
    TMOV(local, shared);
    TSTORE(out, local);
}
void slots(float* image, float* weight, float* output)
{
    using A = SharedMatrixLeft<float, 64, 8>;
    using B = SharedMatrixRight<float, 8, 8>;
    using D = CubeAccumulatorM16<float, 16, 8>;
    Mem<float, 64, 3> src(image);
    Mem<float, 8, 3> w(weight);
    D dst;
    SharedTile<A> a;
    SharedTile<B> b;
    TIMG2COL<NORM, 8>(a, src, imageParams(8, 8, 3));
    TLOAD<OIHW2NK, 8>(b, w, make_weight_tload_params(3, 8, 1, 1));
    TMATMUL(dst, a, b);
    Mem<float, 16, 8> out(output + get_thread_idx() * 128);
    TSTORE(out, dst);
}
#if defined(__CPU_SIM) && !defined(LINX_TEST_KERNEL_ONLY)
#include <array>
#include <iostream>
#include <stdexcept>
static void check(bool value, const char* message)
{
    if (!value)
        throw std::runtime_error(message);
}
int main()
{
    std::array<float, 192> image{}, nchw{};
    std::array<float, 24> weight{};
    std::array<float, 512> out{};
    for (unsigned i = 0; i < image.size(); ++i)
        image[i] = float(i % 13) - 6;
    for (unsigned i = 0; i < 16; ++i)
        for (unsigned c = 0; c < 3; ++c)
            nchw[c * 16 + i] = image[i * 3 + c];
    for (unsigned i = 0; i < weight.size(); ++i)
        weight[i] = float(i % 7) - 3;
    linx_cpu::runCore([&] { imageND(image.data(), out.data()); });
    for (unsigned r = 0; r < 16; ++r)
        for (unsigned c = 0; c < 8; ++c)
            check(out[r * 8 + c] == (c < 3 ? image[r * 3 + c] : 0), "TIMG2COL NHWC and C0 padding");
    imageDN(nchw.data(), out.data());
    for (unsigned r = 0; r < 16; ++r)
        for (unsigned c = 0; c < 8; ++c)
            check(out[r * 8 + c] == (c < 3 ? image[r * 3 + c] : 0), "TIMG2COL NCHW Shared SPART");
    using Parent = Tile<Location::Vec, __half, 32, 16, BLayout::RowMajor, 20, 16>;
    using Part = Tile<Location::Vec, __half, 16, 16>;
    std::array<__half, 320> frame{}, restored{};
    for (unsigned i = 0; i < frame.size(); ++i)
        frame[i] = static_cast<__half>(i);
    linx_cpu::runCore([&] {
        global_tensor<const __half, RowMajor<20, 16>> source(frame.data());
        TileWriter<SharedTile<Parent>> writer;
        auto pe = get_thread_idx();
        auto params = imageParams(4, 5, 16);
        if (pe == 0)
            TIMG2COL(writer.first<Part>(0), source, params);
        else if (pe == 3)
            TIMG2COL(writer.last<Part>(0), source, params);
        else
            TIMG2COL(writer.middle<Part>(0), source, params);
        auto shared = writer.finish();
        if (pe == 0) {
            Parent local;
            TMOV(local, shared);
            global_tensor<__half, RowMajor<20, 16>> dst(restored.data());
            TSTORE(dst, local);
        }
    });
    check(restored == frame, "four-PE TIMG2COL partial final stripe");
    weights(weight.data(), out.data());
    for (unsigned r = 0; r < 8; ++r)
        for (unsigned c = 0; c < 8; ++c)
            check(out[r * 8 + c] == (c < 3 ? weight[r * 3 + c] : 0), "weight TLOAD NK packing");
    linx_cpu::runCore([&] { slots(image.data(), weight.data(), out.data()); });
    for (unsigned r = 0; r < 64; ++r)
        for (unsigned n = 0; n < 8; ++n) {
            float sum = 0;
            for (unsigned k = 0; k < 3; ++k)
                sum += image[r * 3 + k] * weight[n * 3 + k];
            check(out[r * 8 + n] == sum, "Shared slot image/weight to matrix pipeline");
        }
    std::cout << "Linx image, weight, and Shared slot execution checks passed\n";
}
#endif
