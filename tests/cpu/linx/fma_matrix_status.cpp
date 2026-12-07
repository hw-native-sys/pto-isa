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
#include <cfenv>
#include <iostream>
#include <stdexcept>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
#include <pto/pto-inst.hpp>
using namespace pto;

void check(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

struct Environment {
    std::fenv_t saved;
    Environment() { std::fegetenv(&saved); }
    ~Environment() { std::fesetenv(&saved); }
};

template <class T, int Fraction>
void fusedRounding()
{
    Environment environment;
    using V = Tile<Location::Vec, T, 1, 32>;
    V a, b, c, out;
    const auto one = linx_cpu::encode<T>(1.L);
    TEXPANDS(a, one);
    TEXPANDS(b, one);
    TEXPANDS(c, linx_cpu::encode<T>(std::ldexp(1.L, -Fraction - 1)));
    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        std::feclearexcept(FE_ALL_EXCEPT);
        std::feraiseexcept(FE_DIVBYZERO);
        TFMA(out, a, b, c);
        check(linx_cpu::readBits(out, 0, 0) == linx_cpu::scalarBits(one), "TFMA must use target RNE");
        check(std::fegetround() == mode, "TFMA changed caller rounding");
        check(std::fetestexcept(FE_ALL_EXCEPT) == (FE_DIVBYZERO | FE_INEXACT), "TFMA sticky status");
    }
    const auto format = linx_cpu::binaryFormat(linx_cpu::code<T>);
    const uint64_t infinity = ((uint64_t{1} << format.exponent) - 1) << format.fraction;
    const uint64_t quiet = infinity | (uint64_t{1} << (format.fraction - 1));
    TEXPANDS(c, linx_cpu::encode<T>(0.L));
    for (uint64_t raw : {quiet | 1, infinity | 1}) {
        TEXPANDS(a, linx_cpu::fromBits<T>(raw));
        std::feclearexcept(FE_ALL_EXCEPT);
        TFMA(out, a, b, c);
        check(linx_cpu::readBits(out, 0, 0) == quiet, "TFMA must canonicalize NaNs");
        check(std::fetestexcept(FE_ALL_EXCEPT) == (raw == (infinity | 1) ? FE_INVALID : 0), "TFMA NaN status");
    }
}

void fusedSpecialValues()
{
    Environment environment;
    using V = Tile<Location::Vec, float, 1, 32>;
    V a, b, c, out;
    TEXPANDS(a, 0x1.000002p0f);
    TEXPANDS(b, 0x1.fffffcp-1f);
    TEXPANDS(c, -1.f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TFMA(out, a, b, c);
    check(linx_cpu::read(out, 0, 0) == -0x1p-46f, "TFMA must preserve fused cancellation");
    check(std::fetestexcept(FE_ALL_EXCEPT) == 0, "exact fused cancellation raised status");
    TEXPANDS(a, 0.f);
    TEXPANDS(b, std::numeric_limits<float>::infinity());
    std::feclearexcept(FE_ALL_EXCEPT);
    TFMA(out, a, b, c);
    check(linx_cpu::readBits(out, 0, 0) == 0x7fc00000, "invalid TFMA canonical NaN");
    check(std::fetestexcept(FE_ALL_EXCEPT) == FE_INVALID, "invalid TFMA status");
    using H = Tile<Location::Vec, __half, 1, 64>;
    H x, y, z, result;
    TEXPANDS(x, linx_cpu::fromBits<__half>(0x7bff));
    TEXPANDS(y, linx_cpu::encode<__half>(2));
    TEXPANDS(z, linx_cpu::encode<__half>(0));
    std::feclearexcept(FE_ALL_EXCEPT);
    TFMA(result, x, y, z);
    check(linx_cpu::readBits(result, 0, 0) == 0x7c00, "narrow TFMA overflow result");
    check(std::fetestexcept(FE_ALL_EXCEPT) == (FE_OVERFLOW | FE_INEXACT), "narrow TFMA overflow status");
}

struct Matrix {
    using A = CubeTileM32<float, 32, 8>;
    using B = CubeTileN8<float, 8, 8>;
    using D = CubeAccumulatorM32<float, 32, 8>;
    using Aux = CubeAccumulatorM32<float, 32, 1>;
    A a;
    B b;
    D d;
    Aux row, group;
    std::array<float, 256> left{};
    std::array<float, 64> right{};
    Matrix()
    {
        right.fill(1.f);
        for (int r = 0; r < 32; ++r) {
            left[r * 8] = 1.f;
            left[r * 8 + 1] = 0x1p-24f;
        }
        load();
        TEXPANDS(d, -7.f);
        TEXPANDS(row, -8.f);
        TEXPANDS(group, -9.f);
    }
    void load()
    {
        global_tensor<float, RowMajor<32, 8>> ma(left.data());
        global_tensor<float, RowMajor<8, 8>> mb(right.data());
        TLOAD(a, ma);
        TLOAD(b, mb);
    }
};

void matrixRounding()
{
    Environment environment;
    Matrix m;
    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        std::feclearexcept(FE_ALL_EXCEPT);
        std::feraiseexcept(FE_DIVBYZERO);
        TMATMUL(m.d, m.a, m.b, fixp::keep_acc().row_max(m.row).group_max<8>(m.group));
        check(linx_cpu::readBits(m.d, 0, 0) == 0x3f800000, "matrix must use target RNE");
        check(
            linx_cpu::read(m.row, 0, 0) == 1.f && linx_cpu::read(m.group, 0, 0) == 1.f,
            "matrix auxiliary output publication");
        check(std::fegetround() == mode, "matrix changed caller rounding");
        check(std::fetestexcept(FE_ALL_EXCEPT) == (FE_DIVBYZERO | FE_INEXACT), "matrix sticky status");
    }
    for (uint32_t raw : {0x7fc12345u, 0x7f800001u}) {
        m.left.fill(0.f);
        m.left[0] = std::bit_cast<float>(raw);
        m.load();
        std::feclearexcept(FE_ALL_EXCEPT);
        TMATMUL(m.d, m.a, m.b);
        check(linx_cpu::readBits(m.d, 0, 0) == 0x7fc00000, "matrix must canonicalize NaNs");
        check(std::fetestexcept(FE_ALL_EXCEPT) == (raw == 0x7f800001u ? FE_INVALID : 0), "matrix NaN status");
    }
}

void hostSubnormalControls()
{
#if defined(__aarch64__) || defined(__SSE__)
    Environment environment;
    Matrix m;
    m.left.fill(0.f);
    m.left[0] = std::bit_cast<float>(0x00800000u);
    m.right.fill(0.5f);
    m.load();
    using V = Tile<Location::Vec, float, 1, 32>;
    V a, b, c, out;
    TEXPANDS(a, std::bit_cast<float>(0x00800000u));
    TEXPANDS(b, 0.5f);
    TEXPANDS(c, 0.f);
#if defined(__aarch64__)
    uint64_t control;
    asm volatile("mrs %0, fpcr" : "=r"(control));
    control |= uint64_t{1} << 24;
    asm volatile("msr fpcr, %0" : : "r"(control));
    auto currentControl = [] {
        uint64_t value;
        asm volatile("mrs %0, fpcr" : "=r"(value));
        return value;
    };
#else
    const auto control = _mm_getcsr() | (1u << 15) | (1u << 6);
    _mm_setcsr(control);
    auto currentControl = [] { return _mm_getcsr(); };
#endif
    TFMA(out, a, b, c);
    check(linx_cpu::readBits(out, 0, 0) == 0x00400000, "TFMA flushed a subnormal result");
    check(currentControl() == control, "TFMA changed caller subnormal controls");
    // The input subnormal must survive a host denormals-are-zero setting too.
    TFMA(out, out, b, c);
    check(linx_cpu::readBits(out, 0, 0) == 0x00200000, "TFMA flushed a subnormal input");
    TMATMUL(m.d, m.a, m.b);
    check(linx_cpu::readBits(m.d, 0, 0) == 0x00400000, "matrix flushed a subnormal result");
    check(currentControl() == control, "matrix changed caller subnormal controls");
#endif
}

void fusedFailurePublication()
{
    Environment environment;
    using V = Tile<Location::Vec, float, 1, 64>;
    V a, c, out;
    Tile<Location::Vec, float, 1, 1> shortB;
    TEXPANDS(a, 1.f);
    TEXPANDS(shortB, 1.f);
    TEXPANDS(c, 0x1p-24f);
    TEXPANDS(out, -7.f);
    const auto saved = out.data();
    std::fesetround(FE_UPWARD);
    std::feclearexcept(FE_ALL_EXCEPT);
    std::feraiseexcept(FE_DIVBYZERO);
    bool rejected = false;
    try {
        TFMA(out, a, shortB, c);
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected && out.data() == saved, "failed TFMA changed its output");
    check(
        std::fegetround() == FE_UPWARD && std::fetestexcept(FE_ALL_EXCEPT) == FE_DIVBYZERO,
        "failed TFMA changed caller floating environment");
}

void matrixFailurePublication()
{
    Environment environment;
    Matrix m;
    CubeAccumulatorM16<float, 16, 8, 16, 1> tooSmall;
    using DynamicAux = CubeAccumulatorM32<float, 32, 1, DYNAMIC, 1>;
    DynamicAux invalidGroup(16);
    TEXPANDS(tooSmall, -10.f);
    TEXPANDS(invalidGroup, -11.f);
    auto unchanged = [&](auto operation) {
        const auto d = m.d.data();
        const auto row = m.row.data(), group = m.group.data();
        const auto small = tooSmall.data();
        const auto invalid = invalidGroup.data();
        std::fesetround(FE_UPWARD);
        std::feclearexcept(FE_ALL_EXCEPT);
        std::feraiseexcept(FE_DIVBYZERO);
        bool rejected = false;
        try {
            operation();
        } catch (const std::exception&) {
            rejected = true;
        }
        check(rejected, "matrix must reject invalid outputs");
        check(
            m.d.data() == d && m.row.data() == row && m.group.data() == group && tooSmall.data() == small &&
                invalidGroup.data() == invalid,
            "failed matrix changed an output");
        check(
            std::fegetround() == FE_UPWARD && std::fetestexcept(FE_ALL_EXCEPT) == FE_DIVBYZERO,
            "failed matrix changed caller floating environment");
    };
    unchanged([&] { TMATMUL(m.d, m.a, m.b, fixp::keep_acc().row_max(tooSmall)); });
    unchanged([&] { TMATMUL(m.d, m.a, m.b, fixp::keep_acc().row_max(m.row).group_max<8>(invalidGroup)); });
    unchanged([&] { TMATMUL(m.d, m.a, m.b, fixp::keep_acc().row_max(m.row).group_max<8>(m.row)); });
    // A late source read can fail after earlier lanes have raised inexact.
    CubeAccumulatorM32<float, 32, 1> smallC;
    TEXPANDS(smallC, 0.f);
    unchanged([&] { TMATMUL_ACC(m.d, smallC, m.a, m.b); });
}

int main()
{
    int failed = 0;
    for (auto test :
         {fusedRounding<float, 23>, fusedRounding<double, 52>, fusedRounding<__half, 10>, fusedRounding<__bf16, 7>,
          fusedSpecialValues, matrixRounding, hostSubnormalControls, fusedFailurePublication,
          matrixFailurePublication}) {
        try {
            test();
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            ++failed;
        }
    }
    return failed != 0;
}
