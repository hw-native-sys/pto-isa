/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <pto/pto-inst.hpp>

using namespace pto;

void check(bool ok, const char* message)
{
    if (!ok)
        throw std::runtime_error(message);
}

template <class F>
void rejects(F fn, const char* message)
{
    bool rejected = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected, message);
}

template <class T, int R, int C>
using Mem = global_tensor<T, RowMajor<R, C>>;

template <class T, BLayout Layout>
void sequences()
{
    using V = Tile<Location::Left, T, Layout == BLayout::CubeM16 ? 16 : 32, 8, Layout, 3, 5>;
    using U = std::make_unsigned_t<T>;
    V v;
    std::array<T, 15> out{};
    Mem<T, 3, 5> gm(out.data());
    for (T seed : {T(0), T(7), std::numeric_limits<T>::max(), std::numeric_limits<T>::min()}) {
        TCI(v, seed);
        TSTORE(gm, v);
        for (unsigned r = 0; r < 3; ++r)
            for (unsigned c = 0; c < 5; ++c)
                check(U(out[r * 5 + c]) == U(U(seed) + c), "TCI modulo arithmetic/partial extent");
        TCI<V&, T, 1>(v, seed);
        TSTORE(gm, v);
        for (unsigned r = 0; r < 3; ++r)
            for (unsigned c = 0; c < 5; ++c)
                check(U(out[r * 5 + c]) == U(U(seed) - U(c)), "descending TCI modulo arithmetic/partial extent");
    }
}

template <class S, BLayout Layout>
void lea()
{
    using D = std::conditional_t<std::is_signed_v<S>, int64_t, uint64_t>;
    using I = Tile<Location::Vec, S, 32, 4, Layout, 3, 4>;
    using O = Tile<Location::Vec, D, 32, 4, Layout, 3, 4>;
    std::array<S, 12> input{
        S(0),   S(1),   S(2),   S(-1), std::numeric_limits<S>::min(), std::numeric_limits<S>::max(), S(7), S(31),
        S(-16), S(101), S(256), S(-3)};
    std::array<D, 12> out{};
    I i;
    O o;
    Mem<S, 3, 4> src(input.data());
    Mem<D, 3, 4> dst(out.data());
    TLOAD(i, src);
    for (unsigned width : {8, 16, 32, 64}) {
        TLEA(o, i, width);
        TSTORE(dst, o);
        for (unsigned n = 0; n < input.size(); ++n)
            check(uint64_t(out[n]) == uint64_t(input[n]) * (width / 8), "TLEA extension and 64-bit wrap");
        if constexpr (sizeof(S) == 8) {
            auto alias = i;
            TLEA(alias, alias, width);
            TSTORE(dst, alias);
            for (unsigned n = 0; n < input.size(); ++n)
                check(uint64_t(out[n]) == uint64_t(input[n]) * (width / 8), "TLEA exact in-place alias");
        }
    }
    for (unsigned width : {0, 4, 24, 128})
        rejects([&] { TLEA(o, i, width); }, "TLEA invalid element_bits");
}

void leaShape()
{
    using I = Tile<Location::Vec, int32_t, 1, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
    using O = Tile<Location::Vec, int64_t, 1, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
    I source(1, 7);
    O destination(1, 3);
    TEXPANDS(source, -1);
    TEXPANDS(destination, int64_t(99));
    rejects([&] { TLEA(destination, source, 64); }, "TLEA must reject mismatched valid shapes");
    std::array<int64_t, 3> data{};
    Mem<int64_t, 1, 3> gm(data.data());
    TSTORE(gm, destination);
    check(data == std::array<int64_t, 3>{99, 99, 99}, "TLEA failure preserves destination");
}

void leaFragments()
{
    using I = Tile<Location::Vec, int32_t, 2, 32>;
    using IP = Tile<Location::Vec, int32_t, 1, 32>;
    using O = Tile<Location::Vec, int64_t, 2, 32>;
    using OP = Tile<Location::Vec, int64_t, 1, 32>;
    std::array<int32_t, 64> in{};
    std::array<int64_t, 64> out{};
    for (int i = 0; i < 64; ++i)
        in[i] = i - 31;
    I source;
    Mem<int32_t, 2, 32> mi(in.data());
    Mem<int64_t, 2, 32> mo(out.data());
    TLOAD(source, mi);
    TileReader reader(source);
    TileWriter<O> writer;
    TLEA(writer.first<OP>(0), reader.read<IP>(1), 32);
    TLEA(writer.last<OP>(2), reader.read<IP>(0), 64);
    auto result = writer.finish();
    TSTORE(mo, result);
    for (int i = 0; i < 64; ++i)
        check(out[i] == int64_t(in[(i + 32) % 64]) * (i < 32 ? 4 : 8), "TLEA Reader/Writer CELL offsets");
    TileWriter<OP> retry;
    auto slot = retry.single<OP>(0, 1, 8);
    rejects([&] { TLEA(slot, reader.read<IP>(0, 1, 7), 32); }, "TLEA fragment shape mismatch");
    TLEA(slot, reader.read<IP>(0, 1, 8), 32);
    auto tail = retry.finish();
    std::array<int64_t, 8> values{};
    Mem<int64_t, 1, 8> dst(values.data());
    TSTORE(dst, TileReader(tail).read<OP>(0, 1, 8));
    for (int i = 0; i < 8; ++i)
        check(values[i] == int64_t(in[i]) * 4, "TLEA failed instruction leaves Writer reusable");
}

template <int Mask>
void sharedStore()
{
    using V = Tile<Location::Vec, int32_t, 4, 32, BLayout::RowMajor, 3, 17>;
    std::array<int32_t, 51> input{};
    std::array<int32_t, 4 * 3 * 23> output{};
    for (unsigned i = 0; i < input.size(); ++i)
        input[i] = int(i) - 25;
    output.fill(-12345);
    linx_cpu::runCore([&] {
        Mem<const int32_t, 3, 17> src(input.data());
        auto shared = TLOAD<V, 8>(src);
        global_tensor<int32_t, RowMajor<DYNAMIC, DYNAMIC>> dst(output.data() + get_thread_idx() * 69, 3, 17, 23);
        TSTORE<Mask>(dst, shared);
    });
    for (unsigned pe = 0; pe < 4; ++pe)
        for (unsigned row = 0; row < 3; ++row)
            for (unsigned col = 0; col < 23; ++col)
                check(
                    output[pe * 69 + row * 23 + col] ==
                        ((Mask & (8 >> pe)) && col < 17 ? input[row * 17 + col] : -12345),
                    "TSTORE mask, per-PE destination, pitch and guarded tails");
    SharedTile<V> unpublished;
    Mem<int32_t, 3, 17> null(nullptr);
    TSTORE<0>(null, unpublished);
}

void matrixBias()
{
    CubeTileM16<float, 16, 32> a;
    CubeTileN8<float, 32, 8> b;
    CubeAccumulatorM16<float, 16, 8> result;
    CubeAccumulatorM16<__half, 16, 8> rounded;
    CubeBias<float, 8> bias;
    std::array<float, 512> left{};
    std::array<float, 256> right{};
    std::array<float, 8> biasData{};
    std::array<float, 128> out{};
    std::array<__half, 128> half{};
    for (unsigned i = 0; i < left.size(); ++i)
        left[i] = (int(i * 7 % 19) - 9) * .25f;
    for (unsigned i = 0; i < right.size(); ++i)
        right[i] = (int(i * 3 % 11) - 5) * .5f;
    for (unsigned i = 0; i < 8; ++i)
        biasData[i] = float(int(i) - 4);
    Mem<float, 16, 32> ma(left.data());
    Mem<float, 32, 8> mb(right.data());
    Mem<float, 1, 8> mc(biasData.data());
    Mem<float, 16, 8> md(out.data());
    Mem<__half, 16, 8> mh(half.data());
    TLOAD(a, ma);
    TLOAD(b, mb);
    TLOAD(bias, mc);
    TMATMUL_BIAS(result, a, b, bias);
    TSTORE(md, result);
    TMATMUL_BIAS(rounded, a, b, bias, fixp::f16().relu());
    TSTORE(mh, rounded);
    for (unsigned r = 0; r < 16; ++r)
        for (unsigned c = 0; c < 8; ++c) {
            float expected = 0;
            for (unsigned k = 0; k < 32; ++k)
                expected = std::fma(left[r * 32 + k], right[k * 8 + c], expected);
            expected += biasData[c];
            check(out[r * 8 + c] == expected, "TMATMUL_BIAS column bias after dot product");
            check(half[r * 8 + c] == __half(std::fmax(expected, 0.0f)), "TMATMUL_BIAS f16/ReLU options");
        }
    // Bias must be added after the dot: seeding the accumulator with 2^24 loses the first 1.
    left.fill(0);
    right.fill(1);
    for (unsigned r = 0; r < 16; ++r) {
        left[r * 32] = 1;
        left[r * 32 + 1] = -16777216.f;
    }
    biasData.fill(16777216.f);
    TLOAD(a, ma);
    TLOAD(b, mb);
    TLOAD(bias, mc);
    TMATMUL_BIAS(result, a, b, bias);
    TSTORE(md, result);
    for (auto v : out)
        check(v == 1.f, "TMATMUL_BIAS rounding order");
}

void matrixBiasShared()
{
    using A = CubeTileM16<__half, 16, 32, DYNAMIC, 19>;
    using B = SharedMatrixRight<__half, 8, 32, 8, 19>;
    using D = CubeAccumulatorM16<float, 16, 8, DYNAMIC, 8>;
    using Row = VecTileM16<float, 16, 2, DYNAMIC, 1>;
    std::array<__half, 20 * 19> left{};
    std::array<__half, 8 * 19> right{};
    std::array<float, 8> biasData{};
    std::array<float, 20 * 8> output{}, optionsOutput{};
    std::array<float, 20> maxOutput{};
    for (unsigned i = 0; i < left.size(); ++i)
        left[i] = __half(int(i % 7) - 3);
    for (unsigned i = 0; i < right.size(); ++i)
        right[i] = __half(int(i % 5) - 2);
    for (unsigned i = 0; i < biasData.size(); ++i)
        biasData[i] = int(i) - 4;
    linx_cpu::runCore([&] {
        unsigned start = std::min(16u * get_thread_idx(), 20u);
        unsigned rows = std::min(16u, 20u - start);
        A a(rows);
        D d(rows), withOptions(rows);
        Row row(rows);
        CubeBias<float, 8> bias;
        global_tensor<__half, RowMajor<DYNAMIC, DYNAMIC>> ma(left.data() + start * 19, rows, 19, 19);
        Mem<__half, 8, 19> mb(right.data());
        Mem<float, 1, 8> mc(biasData.data());
        TLOAD(a, ma);
        auto b = TLOAD<B, 8>(mb);
        TLOAD(bias, mc);
        TMATMUL_BIAS(d, a, b, bias, size_t{20});
        TMATMUL_BIAS(withOptions, a, b, bias, fixp::keep_acc().row_max(row), size_t{20});
        if (rows) {
            global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>> md(output.data() + start * 8, rows, 8, 8);
            global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>> mo(optionsOutput.data() + start * 8, rows, 8, 8);
            global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>> mr(maxOutput.data() + start, rows, 1, 1);
            TSTORE(md, d);
            TSTORE(mo, withOptions);
            TSTORE(mr, row);
        }
    });
    for (unsigned r = 0; r < 20; ++r) {
        float maximum = -std::numeric_limits<float>::infinity();
        for (unsigned c = 0; c < 8; ++c) {
            float expected = 0;
            for (unsigned k = 0; k < 19; ++k)
                expected = std::fma(float(left[r * 19 + k]), float(right[c * 19 + k]), expected);
            expected += biasData[c];
            maximum = std::fmax(maximum, expected);
            check(
                output[r * 8 + c] == expected && optionsOutput[r * 8 + c] == expected,
                "TMATMUL_BIAS groupM tail and Shared NK orientation");
        }
        check(maxOutput[r] == maximum, "TMATMUL_BIAS row maximum and idle PEs");
    }
}

template <class T>
void integerRandom()
{
    using U = std::make_unsigned_t<T>;
    using V = Tile<Location::Vec, T, 4, 32>;
    std::array<T, 128> x{}, y{}, z{}, out{};
    std::mt19937_64 generator(0x2202);
    Mem<T, 4, 32> mx(x.data()), my(y.data()), mz(z.data()), mo(out.data());
    V a, b, c, d;
    for (unsigned seed = 0; seed < 8; ++seed) {
        for (unsigned i = 0; i < 128; ++i) {
            x[i] = std::bit_cast<T>(U(generator()));
            y[i] = std::bit_cast<T>(U(generator()));
            z[i] = std::bit_cast<T>(U(generator()));
        }
        TLOAD(a, mx);
        TLOAD(b, my);
        TLOAD(c, mz);
        for (unsigned op = 0; op < (sizeof(T) == 8 ? 9 : 8); ++op) {
            switch (op) {
                case 0:
                    TADD(d, a, b);
                    break;
                case 1:
                    TSUB(d, a, b);
                    break;
                case 2:
                    TMUL(d, a, b);
                    break;
                case 3:
                    TAND(d, a, b);
                    break;
                case 4:
                    TOR(d, a, b);
                    break;
                case 5:
                    TXOR(d, a, b);
                    break;
                case 6:
                    TSHL(d, a, b);
                    break;
                case 7:
                    TSHR(d, a, b);
                    break;
                default:
                    if constexpr (sizeof(T) == 8)
                        TFMA(d, a, b, c);
                    break;
            }
            TSTORE(mo, d);
            for (unsigned i = 0; i < 128; ++i) {
                U u = U(x[i]), v = U(y[i]), expected{};
                unsigned shift = v % (8 * sizeof(T));
                switch (op) {
                    case 0:
                        expected = u + v;
                        break;
                    case 1:
                        expected = u - v;
                        break;
                    case 2:
                        expected = U(uint64_t(u) * uint64_t(v));
                        break;
                    case 3:
                        expected = u & v;
                        break;
                    case 4:
                        expected = u | v;
                        break;
                    case 5:
                        expected = u ^ v;
                        break;
                    case 6:
                        expected = u << shift;
                        break;
                    case 7:
                        expected = U(x[i] >> shift);
                        break;
                    default:
                        expected = u * v + U(z[i]);
                        break;
                }
                check(U(out[i]) == expected, "random signed/unsigned arithmetic and bit operations");
            }
        }
    }
}

int main()
{
    unsigned failed = 0;
    auto run = [&](const char* name, auto fn) {
        try {
            fn();
            std::cout << name << " PASS\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << name << " FAIL: " << e.what() << '\n';
        }
    };
    run("sequences16", [] {
        sequences<int16_t, BLayout::CubeM16>();
        sequences<uint16_t, BLayout::CubeM32>();
    });
    run("sequences32", [] {
        sequences<int32_t, BLayout::CubeM16>();
        sequences<uint32_t, BLayout::CubeM32>();
    });
    run("sequences64", [] {
        sequences<int64_t, BLayout::CubeM32>();
        sequences<uint64_t, BLayout::CubeM32>();
    });
    run("lea32", [] {
        lea<int32_t, BLayout::RowMajor>();
        lea<uint32_t, BLayout::CubeM32>();
    });
    run("lea64", [] {
        lea<int64_t, BLayout::CubeM32>();
        lea<uint64_t, BLayout::RowMajor>();
    });
    run("lea_shape", leaShape);
    run("lea_fragments", leaFragments);
    run("shared_store_masks", [] {
        sharedStore<0>();
        sharedStore<1>();
        sharedStore<2>();
        sharedStore<4>();
        sharedStore<8>();
        sharedStore<12>();
        sharedStore<14>();
        sharedStore<15>();
    });
    run("matrix_bias", matrixBias);
    run("matrix_bias_shared", matrixBiasShared);
    run("integer16", [] {
        integerRandom<int16_t>();
        integerRandom<uint16_t>();
    });
    run("integer32", [] {
        integerRandom<int32_t>();
        integerRandom<uint32_t>();
    });
    run("integer64", [] {
        integerRandom<int64_t>();
        integerRandom<uint64_t>();
    });
    return failed != 0;
}
