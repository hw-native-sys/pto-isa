/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_ELEMENT_TYPES_HPP
#define PTO_CPU_LINX_ELEMENT_TYPES_HPP

#include <cstddef>
#include <type_traits>

#include <pto/cpu/target_config.hpp>
#include "pto/cpu/linx/storage_types.hpp"

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
namespace linx_cpu {

template <class E>
struct type_traits {
    static constexpr int TypeCode = -1;
    static constexpr int bits = sizeof(E) * 8;
};

enum type_code {
    type_fp64 = 0,
    type_fp32 = 1,
    type_tf32 = 2,
    type_hf32 = 3,

    type_fp16 = 4,
    type_bf16 = 5,
    type_hif8 = 6,

    type_fp8_e4m3 = 7,
    type_fp8_e5m2 = 8,
    type_fp6_e3m2 = 9,
    type_fp5_e2m3 = 10,

    type_fp4_e2m1x2 = 11,
    type_fp4_e1m2x2 = 12,
    type_fp8_e8m0 = 13,

    type_fp4_hif4x2 = 14,
    type_fp8_e6m2 = 15,

    type_int64 = 16,
    type_int32 = 17,
    type_int16 = 18,
    type_int8 = 19,
    type_int4x2 = 20,
    type_rcpe6m2 = 21,

    type_uint64 = 24,
    type_uint32 = 25,
    type_uint16 = 26,
    type_uint8 = 27,
    type_uint4x2 = 28,
};

template <int C, int b>
struct type_traits_base {
    static constexpr int TypeCode = C;
    static constexpr int bits = b;
};

// clang-format off
template<> struct type_traits<double>             : public type_traits_base<type_fp64, 64> {};
template<> struct type_traits<__fp32>             : public type_traits_base<type_fp32, 32> {};
template<> struct type_traits<__tf32>             : public type_traits_base<type_tf32, 32> {};
template<> struct type_traits<__hf32>             : public type_traits_base<type_hf32, 32> {};

template<> struct type_traits<__half>             : public type_traits_base<type_fp16, 16> {};
template<> struct type_traits<__bf16>             : public type_traits_base<type_bf16, 16> {};
template<> struct type_traits<__hif8>             : public type_traits_base<type_hif8, 8> {};

template<> struct type_traits<__fp8_e4m3>         : public type_traits_base<type_fp8_e4m3, 8> {};
template<> struct type_traits<__fp8_e5m2>         : public type_traits_base<type_fp8_e5m2, 8> {};
template<> struct type_traits<__fp6_e3m2>         : public type_traits_base<type_fp6_e3m2, 6> {};
template<> struct type_traits<__fp6_e2m3>         : public type_traits_base<type_fp5_e2m3, 6> {};
template<> struct type_traits<__fp4_e2m1x2>       : public type_traits_base<type_fp4_e2m1x2, 8> {};
template<> struct type_traits<__fp4_e1m2x2>       : public type_traits_base<type_fp4_e1m2x2, 8> {};
template<> struct type_traits<__fp8_e8m0>         : public type_traits_base<type_fp8_e8m0, 8> {};
template<> struct type_traits<__fp4_hif4x2>       : public type_traits_base<type_fp4_hif4x2, 8> {};
template<> struct type_traits<__fp8_e6m2>         : public type_traits_base<type_fp8_e6m2, 8> {};
template<> struct type_traits<__fp8_rcpe6m2>      : public type_traits_base<type_rcpe6m2, 8> {};

template<> struct type_traits<int64_t>            : public type_traits_base<type_int64, 64> {};
template<> struct type_traits<int32_t>            : public type_traits_base<type_int32, 32> {};
template<> struct type_traits<int16_t>            : public type_traits_base<type_int16, 16> {};
template<> struct type_traits<int8_t>             : public type_traits_base<type_int8, 8> {};
template<> struct type_traits<__int4x2>           : public type_traits_base<type_int4x2, 8> {};

template<> struct type_traits<unsigned long>      : public type_traits_base<type_uint64, 64> {};
template<> struct type_traits<unsigned long long> : public type_traits_base<type_uint64, 64> {};
template<> struct type_traits<unsigned int>       : public type_traits_base<type_uint32, 32> {};
template<> struct type_traits<unsigned short>     : public type_traits_base<type_uint16, 16> {};
template<> struct type_traits<unsigned char>      : public type_traits_base<type_uint8, 8> {};
template<> struct type_traits<__uint4x2>          : public type_traits_base<type_uint4x2, 8> {};
// clang-format on

// SizeCode is a 4-bit code encoding the per-PE tile size (PTO-ISA ADR 0069,
// commit 1e91bf9). There is no 4-PE (whole-core) multiplier: the developer's
// byte count is the size that flows directly into the encoded SizeCode.
//   B.IOT (Local) destination: 1..10 = 128 B..64 KB per PE
//   B.IOS (Shared) destination: 1..12 = 128 B..256 KB per PE
//   0 is the source-only encoding; 13..15 reserved.
enum tilesize_code {
    tilesize_implicit = 0,
    tilesize_128B = 1,
    tilesize_256B = 2,
    tilesize_512B = 3,
    tilesize_1KB = 4,
    tilesize_2KB = 5,
    tilesize_4KB = 6,
    tilesize_8KB = 7,
    tilesize_16KB = 8,
    tilesize_32KB = 9,
    tilesize_64KB = 10,
    tilesize_128KB = 11,
    tilesize_256KB = 12,
    tilesize_unknown = -1
};

// PTO ISA 0.58.3 encodes a three-bit PEMode, not an arbitrary four-bit
// participation mask.  Keep masks at the C++ API boundary because they are
// easier to read in call sites, but reject every mask which the fixed decoder
// cannot produce.
constexpr bool is_valid_pe_mask(unsigned mask)
{
    return mask == 0 || mask == 8 || mask == 4 || mask == 2 || mask == 1 || mask == 12 || mask == 14 || mask == 15;
}

constexpr unsigned pe_mode_from_mask(unsigned mask)
{
    return mask == 0  ? 0 :
           mask == 8  ? 1 :
           mask == 4  ? 2 :
           mask == 2  ? 3 :
           mask == 1  ? 4 :
           mask == 12 ? 5 :
           mask == 14 ? 6 :
           mask == 15 ? 7 :
                        8; // 8 is an invalid sentinel, never encodable.
}

template <typename T>
struct tile_type_traits {
private:
    using PlainT = std::remove_cv_t<std::remove_reference_t<T>>;
    static constexpr std::size_t PETileBytes = sizeof(PlainT);

    static constexpr int mapBytesToEnum(std::size_t b)
    {
        return b == 128    ? tilesize_128B :
               b == 256    ? tilesize_256B :
               b == 512    ? tilesize_512B :
               b == 1024   ? tilesize_1KB :
               b == 2048   ? tilesize_2KB :
               b == 4096   ? tilesize_4KB :
               b == 8192   ? tilesize_8KB :
               b == 16384  ? tilesize_16KB :
               b == 32768  ? tilesize_32KB :
               b == 65536  ? tilesize_64KB :
               b == 131072 ? tilesize_128KB :
               b == 262144 ? tilesize_256KB :
                             tilesize_unknown;
    }

public:
    static constexpr int TilesizeCode = mapBytesToEnum(PETileBytes);
    static constexpr int Regsize = PETileBytes;
    // B.IOT (Local) destination capacity: 1..10 (128 B..64 KB per PE).
    static constexpr bool IsValidActiveSize = TilesizeCode >= tilesize_128B && TilesizeCode <= tilesize_64KB;
    // B.IOS (Shared) destination capacity: 1..12 (128 B..256 KB per PE).
    static constexpr bool IsValidSharedActiveSize = TilesizeCode >= tilesize_128B && TilesizeCode <= tilesize_256KB;
};

} // namespace linx_cpu
PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto

#endif
