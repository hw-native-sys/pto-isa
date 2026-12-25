/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COSTMODEL_A5_VECTOR_FORMS_HPP
#define PTO_COSTMODEL_A5_VECTOR_FORMS_HPP

#include <cstdint>
#include <string_view>
#include <type_traits>

#include <pto/common/type.hpp>
#include <pto/costmodel/lightweight_costmodel_types.hpp>
#include <pto/costmodel/perf_sim/costmodel_provider.hpp>

namespace pto::mocker {

template <lightweight::PtoOpcode... Ops>
inline constexpr bool MatchesOpcode(lightweight::PtoOpcode op)
{
    return ((op == Ops) || ...);
}

// The host mock instantiates A2/A3 device templates even when the runtime
// context selects A5. Skip instantiating their static assertions for vector
// forms only supported by A5; shared forms keep recording CCE leaves.
template <typename T>
inline constexpr bool A5ArithmeticForm(lightweight::PtoOpcode op)
{
    using Op = lightweight::PtoOpcode;
    constexpr bool bf16 = std::is_same_v<T, bfloat16_t> && !std::is_same_v<bfloat16_t, half>;
    constexpr bool byte = std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>;
    constexpr bool wide = std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>;
    constexpr bool unsignedWord = std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t>;
    if (MatchesOpcode<
            Op::TROWEXPANDADD, Op::TROWEXPANDSUB, Op::TROWEXPANDMAX, Op::TROWEXPANDMIN, Op::TCOLEXPANDADD,
            Op::TCOLEXPANDSUB, Op::TCOLEXPANDMAX, Op::TCOLEXPANDMIN, Op::TCOLSUM, Op::TCOLMAX, Op::TCOLMIN,
            Op::TPARTADD, Op::TADD, Op::TSUB, Op::TMIN, Op::TMAX, Op::TADDS, Op::TSUBS, Op::TMINS, Op::TMAXS>(op)) {
        return bf16 || byte || wide || unsignedWord;
    }
    if (MatchesOpcode<
            Op::TROWEXPANDMUL, Op::TCOLEXPANDMUL, Op::TCOLPROD, Op::TPARTMAX, Op::TPARTMIN, Op::TPARTMUL, Op::TMUL,
            Op::TMULS>(op)) {
        return bf16 || wide || unsignedWord;
    }
    if (MatchesOpcode<Op::TROWEXPANDDIV, Op::TCOLEXPANDDIV, Op::TDIV>(op)) {
        return std::is_integral_v<T> && !byte;
    }
    if (MatchesOpcode<Op::TDIVS, Op::TROWSUM>(op)) {
        return wide || unsignedWord;
    }
    if (MatchesOpcode<Op::TRECIP>(op)) {
        return wide || unsignedWord || byte;
    }
    return false;
}

template <typename T>
inline constexpr bool A5LogicForm(lightweight::PtoOpcode op)
{
    using Op = lightweight::PtoOpcode;
    constexpr bool bf16 = std::is_same_v<T, bfloat16_t> && !std::is_same_v<bfloat16_t, half>;
    constexpr bool byte = std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>;
    constexpr bool wide = std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>;
    constexpr bool unsignedWord = std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t>;
    if (MatchesOpcode<Op::TROWMIN, Op::TROWMAX>(op)) {
        return byte || wide || unsignedWord;
    }
    if (MatchesOpcode<Op::TROWARGMIN, Op::TROWARGMAX>(op)) {
        return unsignedWord || wide;
    }
    if (MatchesOpcode<Op::TCOLARGMIN, Op::TCOLARGMAX>(op)) {
        return bf16 || byte || wide || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t>;
    }
    if (MatchesOpcode<Op::TFMOD, Op::TFMODS>(op)) {
        return std::is_same_v<T, half> || unsignedWord || wide || std::is_same_v<T, int16_t> ||
               std::is_same_v<T, int32_t>;
    }
    if (MatchesOpcode<Op::TREM, Op::TREMS>(op)) {
        return wide || unsignedWord || std::is_same_v<T, half> || std::is_same_v<T, int16_t>;
    }
    if (MatchesOpcode<Op::TPOW, Op::TPOWS>(op)) {
        return bf16 || wide || std::is_same_v<T, half>;
    }
    return false;
}

template <typename T>
inline constexpr bool A5OnlyVectorForm(lightweight::PtoOpcode op)
{
    using Op = lightweight::PtoOpcode;
    constexpr bool bf16 = std::is_same_v<T, bfloat16_t> && !std::is_same_v<bfloat16_t, half>;
    constexpr bool byte = std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>;
    constexpr bool wide = std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>;
    if (op == Op::TABS) {
        return std::is_integral_v<T> && std::is_signed_v<T>;
    }
    if (op == Op::TNEG) {
        return bf16 || wide || std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t>;
    }
    if (A5ArithmeticForm<T>(op) || A5LogicForm<T>(op)) {
        return true;
    }
    if (MatchesOpcode<Op::TSHLS, Op::TSHRS, Op::TSEL, Op::TSELS>(op)) {
        return byte || wide;
    }
    if (MatchesOpcode<Op::TSHL, Op::TSHR, Op::TROWEXPAND, Op::TCOLEXPAND, Op::TEXPANDS, Op::TANDS, Op::TORS>(op)) {
        return wide;
    }
    if (MatchesOpcode<Op::TXORS>(op)) {
        return wide || std::is_same_v<T, float>;
    }
    return false;
}

inline bool IsSameLayoutElementwiseOp(std::string_view op)
{
    return op == "TADD" || op == "TSUB" || op == "TMUL" || op == "TMIN" || op == "TMAX" || op == "TDIV" ||
           op == "TFMOD" || op == "TAND" || op == "TOR" || op == "TABS" || op == "TNEG" || op == "TEXP" ||
           op == "TLOG" || op == "TRECIP" || op == "TRELU" || op == "TRSQRT" || op == "TSQRT" || op == "TNOT" ||
           op == "TADDS" || op == "TSUBS" || op == "TMULS" || op == "TDIVS" || op == "TMINS" || op == "TMAXS" ||
           op == "TFMODS" || op == "TANDS" || op == "TORS" || op == "TLRELU" || op == "TAXPY";
}

// Row-major VF kernels flatten a multi-row full-width tile only if every data
// operand has a compile-time full width. Scalar operands carry no layout.
template <typename T>
inline constexpr bool FullOperandWidth()
{
    using Tile = std::remove_cvref_t<T>;
    if constexpr (requires {
                      Tile::ValidCol;
                      Tile::Cols;
                  }) {
        return Tile::ValidCol == Tile::Cols;
    }
    return true;
}

template <typename First, typename... Rest>
inline void DowngradeMixedOperandShapePath(
    perf_sim::LightweightEstimateOptions& estimateOptions, std::string_view opcode, const First&, const Rest&...)
{
    if (estimateOptions.a5_shape_path != lightweight::A5ShapePathHint::Path1D || estimateOptions.physical_rows <= 1 ||
        !IsSameLayoutElementwiseOp(opcode)) {
        return;
    }
    constexpr bool allFullWidth = FullOperandWidth<First>() && (FullOperandWidth<Rest>() && ...);
    if constexpr (!allFullWidth) {
        estimateOptions.a5_shape_path = lightweight::A5ShapePathHint::Path2D;
    }
}

} // namespace pto::mocker

#endif // PTO_COSTMODEL_A5_VECTOR_FORMS_HPP
