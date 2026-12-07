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
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <pto/pto-inst.hpp>

using namespace pto;
using F8 = __fp8_e4m3;
using V8 = Tile<Location::Vec, F8, 1, 128>;

void check(bool condition, const char* message)
{
    if (!condition)
        throw std::runtime_error(message);
}

template <class T>
struct ConversionCase {
    T input;
    unsigned expected;
    int flags;
};

template <class T>
auto conversionCases()
{
    const auto infinity = std::numeric_limits<T>::infinity();
    // Independent E4M3FN RNE results: the upper midpoint 464 rounds to even 448.
    return std::array<ConversionCase<T>, 10>{{
        {0, 0x00, 0},
        {448, 0x7e, 0},
        {449, 0x7e, FE_INEXACT},
        {std::nextafter(T(464), T(0)), 0x7e, FE_INEXACT},
        {464, 0x7e, FE_INEXACT},
        {std::nextafter(T(464), infinity), 0x7f, FE_OVERFLOW | FE_INEXACT},
        {465, 0x7f, FE_OVERFLOW | FE_INEXACT},
        {std::numeric_limits<T>::max(), 0x7f, FE_OVERFLOW | FE_INEXACT},
        {infinity, 0x7f, 0},
        {std::numeric_limits<T>::quiet_NaN(), 0x7f, 0},
    }};
}

void prepareStatus(int sticky)
{
    std::feclearexcept(FE_ALL_EXCEPT);
    std::feraiseexcept(sticky);
}

void checkStatus(int flags, int hostMode)
{
    check(std::fetestexcept(FE_ALL_EXCEPT) == flags, "E4M3 exception flags");
    check(std::fegetround() == hostMode, "E4M3 changed caller rounding mode");
}

template <class T>
void conversions(int hostMode, int sticky)
{
    using Source = Tile<Location::Vec, T, 1, 128>;
    for (const auto& sample : conversionCases<T>()) {
        for (bool negative : {false, true}) {
            const T input = negative ? -sample.input : sample.input;
            const unsigned expected = sample.expected == 0x7f ? 0x7f : sample.expected | (negative ? 0x80 : 0);
            for (int mode : {LINX_RNONE, LINX_RNE}) {
                for (bool saturate : {false, true}) {
                    const unsigned raw =
                        saturate && sample.expected == 0x7f && !std::isnan(input) ? (negative ? 0xfe : 0x7e) : expected;
                    check(
                        linx_cpu::encodeNumber(linx_cpu::code<F8>, input, mode, saturate) == raw,
                        "E4M3 RNE boundary encoding");
                    prepareStatus(sticky);
                    check(
                        linx_cpu::convertRaw(
                            linx_cpu::code<F8>, linx_cpu::code<T>, linx_cpu::scalarBits(input), mode, saturate) == raw,
                        "E4M3 RNE boundary conversion");
                    checkStatus(sticky | sample.flags, hostMode);
                }
            }

            std::array<T, 128> source;
            source.fill(input);
            std::array<F8, 128> result{};
            global_tensor<const T, RowMajor<1, 128>> gm(source.data());
            global_tensor<F8, RowMajor<1, 128>> out(result.data());
            Source src;
            V8 dst;
            TLOAD(src, gm);
            for (int mode : {LINX_RNONE, LINX_RNE}) {
                prepareStatus(sticky);
                if (mode == LINX_RNONE)
                    TCVT(dst, src);
                else
                    TCVT<LINX_RNE>(dst, src);
                TSTORE(out, dst);
                checkStatus(sticky | sample.flags, hostMode);
                for (auto value : result)
                    check(linx_cpu::scalarBits(value) == expected, "TCVT E4M3 boundary result");
            }
        }
    }
}

void additions(int hostMode, int sticky)
{
    struct Case {
        unsigned left, right, expected;
        int flags;
    };
    constexpr std::array<Case, 10> cases{{
        {0x7e, 0x00, 0x7e, 0},
        {0xfe, 0x80, 0xfe, 0},
        {0x7e, 0x38, 0x7e, FE_INEXACT},
        {0xfe, 0xb8, 0xfe, FE_INEXACT},
        {0x7e, 0x58, 0x7e, FE_INEXACT},
        {0xfe, 0xd8, 0xfe, FE_INEXACT},
        {0x7e, 0x59, 0x7f, FE_OVERFLOW | FE_INEXACT},
        {0xfe, 0xd9, 0x7f, FE_OVERFLOW | FE_INEXACT},
        {0x7e, 0xb8, 0x7e, FE_INEXACT},
        {0x7d, 0x60, 0x7e, 0},
    }};
    for (const auto& sample : cases) {
        std::array<F8, 128> left, right, result{};
        left.fill(linx_cpu::fromBits<F8>(sample.left));
        right.fill(linx_cpu::fromBits<F8>(sample.right));
        global_tensor<const F8, RowMajor<1, 128>> a(left.data()), b(right.data());
        global_tensor<F8, RowMajor<1, 128>> out(result.data());
        V8 x, y, z;
        TLOAD(x, a);
        TLOAD(y, b);
        prepareStatus(sticky);
        TADD(z, x, y);
        TSTORE(out, z);
        checkStatus(sticky | sample.flags, hostMode);
        for (auto value : result)
            check(linx_cpu::scalarBits(value) == sample.expected, "TADD E4M3 boundary result");
    }
}

void otherRoundingModes()
{
    for (int mode : {LINX_RTZ, LINX_RDN, LINX_RUP, LINX_RNA, LINX_RTO, LINX_RHB}) {
        for (double magnitude : {448., 449., 464., 465.}) {
            for (bool negative : {false, true}) {
                const auto value = negative ? -magnitude : magnitude;
                for (bool saturate : {false, true}) {
                    const auto expected = saturate || magnitude == 448 ? (negative ? 0xfeu : 0x7eu) : 0x7fu;
                    prepareStatus(0);
                    check(
                        linx_cpu::convertRaw(
                            linx_cpu::code<F8>, linx_cpu::code<double>, linx_cpu::scalarBits(value), mode, saturate) ==
                            expected,
                        "E4M3 non-RNE boundary result");
                    checkStatus(saturate && magnitude > 448 ? FE_INEXACT : 0, FE_TONEAREST);
                }
            }
        }
    }
}

int main()
{
    for (unsigned peCount : {1u, 4u}) {
        linx_cpu::runCore(
            [] {
                for (int hostMode : {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
                    std::fesetround(hostMode);
                    for (int sticky : {0, FE_DIVBYZERO}) {
                        conversions<float>(hostMode, sticky);
                        conversions<double>(hostMode, sticky);
                        additions(hostMode, sticky);
                    }
                }
                std::fesetround(FE_TONEAREST);
                otherRoundingModes();
            },
            {.peCount = peCount});
    }
    std::cout << "E4M3 boundary results and status passed on one and four PEs\n";
}
