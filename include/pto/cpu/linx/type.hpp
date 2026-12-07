/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_TYPE_HPP
#define PTO_CPU_LINX_TYPE_HPP

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include <pto/cpu/target_config.hpp>
#include <pto/cpu/linx/element_types.hpp>

static_assert(
    sizeof(unsigned long) == 8 && std::endian::native == std::endian::little,
    "Linx CPU-SIM requires a little-endian LP64 host");

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN

template <typename Element>
inline constexpr int tile_element_bits_v =
    linx_cpu::type_traits<std::remove_cv_t<Element>>::TypeCode == linx_cpu::type_fp4_e2m1x2 ||
            linx_cpu::type_traits<std::remove_cv_t<Element>>::TypeCode == linx_cpu::type_fp4_e1m2x2 ||
            linx_cpu::type_traits<std::remove_cv_t<Element>>::TypeCode == linx_cpu::type_fp4_hif4x2 ||
            linx_cpu::type_traits<std::remove_cv_t<Element>>::TypeCode == linx_cpu::type_int4x2 ||
            linx_cpu::type_traits<std::remove_cv_t<Element>>::TypeCode == linx_cpu::type_uint4x2 ?
        4 :
    (linx_cpu::type_traits<std::remove_cv_t<Element>>::TypeCode == linx_cpu::type_fp6_e3m2 ||
     linx_cpu::type_traits<std::remove_cv_t<Element>>::TypeCode == linx_cpu::type_fp5_e2m3) ?
        8 :
        linx_cpu::type_traits<std::remove_cv_t<Element>>::bits;

namespace linx_cpu {

template <int LogicalBytes, typename Scalar = uint32_t>
struct linx_tile_carrier {
    static_assert(LogicalBytes % sizeof(Scalar) == 0);
    static constexpr unsigned kElements = LogicalBytes / sizeof(Scalar);
    using ScalarType = Scalar;
    using RegisterType = std::array<Scalar, kElements>;
    RegisterType Register{};
};

} // namespace linx_cpu

PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto

#endif
