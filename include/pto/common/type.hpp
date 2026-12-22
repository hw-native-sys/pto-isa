/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef _PTO_INCLUDE_NPU_TYPE_H_
#define _PTO_INCLUDE_NPU_TYPE_H_

#include <pto/cpu/target_config.hpp>
#if defined(PTO_CPU_SIM_TARGET_LINX)
#include <pto/cpu/linx/type.hpp>
#else
#include <cstdint>
// A native Host RDMA translation unit uses real CANN and only tensor metadata.
#if defined(PTO_RDMA_BACKEND_IN_DIE_SUPPORTED) && !defined(__CCE__) && !defined(__DAV__) && \
    !defined(__CCE_AICORE__) && !defined(__CCE_KT_TEST__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
#define PTO_RDMA_NATIVE_HOST 1
#ifndef __gm__
#define __gm__
#endif
#ifndef __ubuf__
#define __ubuf__
#endif
#endif
#if !defined(__CPU_SIM) && !defined(__COSTMODEL) && !defined(PTO_RDMA_NATIVE_HOST)
#define AICORE [aicore]
#else
#define AICORE
#endif
#define PTO_INLINE inline __attribute__((always_inline))

// for pto instruction declaration
#define PTO_INST AICORE PTO_INLINE __attribute__((visibility("default")))
// for pto internal implementation
#define PTO_INTERNAL AICORE PTO_INLINE

// Marker for __ccu__ fusion entry functions (must appear first on the function declaration).
#if defined(PTO_CCU_EXTRACTING)
#define __ccu__ [[clang::annotate("pto_ccu")]] __aicore__
#elif !defined(__CPU_SIM) && !defined(__COSTMODEL)
#define __ccu__                                                                              \
    static_assert(false, "__ccu__ requires CCU fusion preprocessing (set PTO_AUTO_CCU=ON)"); \
    __aicore__
#endif

#if defined(__CPU_SIM) || defined(__COSTMODEL)
#define OP_NAME(Name)
#define OP_TYPE(TypeName)
#else
#define OP_NAME(Name) __attribute__((vf_name(#Name)))
#define OP_TYPE(TypeName) __attribute__((vf_kind(#TypeName)))
#endif

// -----------------------------------------------------------------------------
// PTO assertion helpers
//
// Goals:
// - Provide a consistent diagnostic prefix across compile-time and runtime checks.
// - Always print/encode the violated condition when possible.
// - Provide a stable “next step” for users: see docs/en/coding/debug.md.
//
// Note:
// - `static_assert` diagnostics are compile-time only; we use a macro so we can
//   include the condition string and a docs hint consistently.
// - CPU simulator uses `PTO_CPU_ASSERT(...)` for runtime checks; it prints and
//   aborts (always enabled).
// -----------------------------------------------------------------------------

#define PTO_DETAIL_STR_(x) #x
#define PTO_DETAIL_STR(x) PTO_DETAIL_STR_(x)

#define PTO_STATIC_ASSERT_1(cond)                 \
    static_assert(                                \
        (cond), "[PTO][SA] Constraint violated. " \
                "Condition: " #cond ". "          \
                "Hint: see docs/en/coding/debug.md and search for " __FILE__ ":" PTO_DETAIL_STR(__LINE__))

#define PTO_STATIC_ASSERT_2(cond, msg)   \
    static_assert(                       \
        (cond), "[PTO][SA] " msg " "     \
                "Condition: " #cond ". " \
                "Hint: see docs/en/coding/debug.md and search for " __FILE__ ":" PTO_DETAIL_STR(__LINE__))

#define PTO_DETAIL_GET_MACRO(_1, _2, NAME, ...) NAME
#define PTO_STATIC_ASSERT(...) PTO_DETAIL_GET_MACRO(__VA_ARGS__, PTO_STATIC_ASSERT_2, PTO_STATIC_ASSERT_1)(__VA_ARGS__)

#if defined(__CPU_SIM) || defined(__COSTMODEL) || defined(PTO_RDMA_NATIVE_HOST)
#include <cstdio>
#include <cstdlib>

#define PTO_CPU_ASSERT_1(cond)                                                                         \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(                                                                              \
                stderr,                                                                                \
                "[PTO][CA] Constraint violated. Condition: %s. Hint: see docs/en/coding/debug.md and " \
                "search for %s:%d\n",                                                                  \
                #cond, __FILE__, __LINE__);                                                            \
            std::abort();                                                                              \
        }                                                                                              \
    } while (0)

#define PTO_CPU_ASSERT_2(cond, msg)                                                                                    \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::fprintf(                                                                                              \
                stderr, "[PTO][CA] %s Condition: %s. Hint: see docs/en/coding/debug.md and search for %s:%d\n", (msg), \
                #cond, __FILE__, __LINE__);                                                                            \
            std::abort();                                                                                              \
        }                                                                                                              \
    } while (0)

#define PTO_CPU_ASSERT(...) PTO_DETAIL_GET_MACRO(__VA_ARGS__, PTO_CPU_ASSERT_2, PTO_CPU_ASSERT_1)(__VA_ARGS__)
#else
// Non-CPU builds should not depend on CPU-only assertion behavior.
#define PTO_CPU_ASSERT(...) ((void)0)
#endif

// Signed 4-bit integer type (packed: 2 elements per byte using uint8_t storage).
// Compatible with AscendC int4b_t. The vconv intrinsics use void* for the packed side.
//
// Defined inside `namespace pto` to avoid conflicting with AscendC's own
// global `int4b_t` type alias (e.g. `using int4b_t = IntegerSubType<...>;`)
// which is exposed by some AscendC internal headers in global scope.
// Inside `namespace pto`, unqualified `int4b_t` resolves to `pto::int4b_t`.

#include <type_traits>

namespace pto {
struct int4b_t {
    uint8_t storage;
    int4b_t() = default;
    explicit int4b_t(int32_t value) : storage(static_cast<uint8_t>(value) & 0x0F) {}
    operator int8_t() const
    {
        return (storage & 0x08) ? static_cast<int8_t>(storage | 0xF0) : static_cast<int8_t>(storage & 0x0F);
    }
};
struct hif4_scale {
    uint32_t value = 0;
};
} // namespace pto

namespace pto {
enum class TileType {
    Vec,
    Mat,
    Left,
    Right,
    Acc,
    Bias,
    Scaling,
    ScaleLeft,
    ScaleRight,
    Ctrl,
};

enum class BLayout {
    RowMajor = 0,
    ColMajor = 1,
};

enum class SLayout {
    NoneBox = 0,
    RowMajor = 1,
    ColMajor = 2,
};

enum class PrintFormat : uint8_t {
    Width8_Precision4 = 0,
    Width8_Precision2 = 1,
    Width10_Precision6 = 2,
};
// 01-bits patterns are read from right to left.
// Right bits are low bits, corresponding to low index positions of data.
enum class MaskPattern : uint8_t {
    // 以下1~7与指令VREDUCEv2的pattern mode保持一致
    P0101 = 1, // 1: 01010101...0101 # 每个repeat内每两个元素取第一个元素
    P1010 = 2, // 2: 10101010...1010 # 每个repeat内每两个元素取第二个元素
    P0001 = 3, // 3: 00010001...0001 # 每个repeat内每四个元素取第一个元素
    P0010 = 4, // 4: 00100010...0010 # 每个repeat内每四个元素取第二个元素
    P0100 = 5, // 5: 01000100...0100 # 每个repeat内每四个元素取第三个元素
    P1000 = 6, // 6: 10001000...1000 # 每个repeat内每四个元素取第四个元素
    P1111 = 7, // 7: 11111111...1111 # 每个repeat内取全部元素
};

enum class Layout {
    ND, // ND RowMajor
    DN, // DN ColMajor
    NZ, // NZ for cube
    SCALE,
    MX_A_ND,
    MX_A_DN,
    MX_A_ZZ,
    MX_B_ND,
    MX_B_DN,
    MX_B_NN,
    HIF4_A_ZZ,
    HIF4_B_NN,
    HIF4_SCALE_ND,
    HIF4_SCALE_DN,
    NC1HWC0,
    NC1HW1HW0C0, // [N, C1, HW/16, 16, C0]
    GNC1HWC0,
    NCHW,
    GNCHW,
    NHWC,
    NDC1HWC0,
    NDC1HW1HW0C0, // [N, D, C1, HW/16, 16, C0]
    NCDHW,
    FRACTAL_Z, // [C1HW, N/16, 16, C0]
    FRACTAL_Z_S16S8,
    FRACTAL_Z_3D, // [DC1HW, N/16, 16, C0]
    MAX,
};

enum class CmpMode : uint8_t {
    EQ = 0,
    NE = 1,
    LT = 2,
    LE = 3,
    GT = 4,
    GE = 5,
};

enum class QuantType {
    MXFP8 = 0,
    MXFP4_E2M1 = 1,
    INT8_SYM = 2,
    INT8_ASYM = 3,
};

enum class QuantScaleAlg {
    OCP = 0,
    NV = 1,
};

// Unified MX-quant algorithm tag: encodes MX destination format
// (FP8_E4M3 / FP4_E2M1) and the shared-exponent scale algorithm (OCP / NV) in a
// single enum
enum class MxQuantAlg {
    OcpMxFp8E4M3 = 0, // QuantType::MXFP8      + QuantScaleAlg::OCP
    NvMxFp8E4M3 = 1,  // QuantType::MXFP8      + QuantScaleAlg::NV
    OcpMxFp4E2M1 = 2, // QuantType::MXFP4_E2M1 + QuantScaleAlg::OCP
    NvMxFp4E2M1 = 3,  // QuantType::MXFP4_E2M1 + QuantScaleAlg::NV
    Hif4 = 4,         // HiFloat4 (BF16 -> FP4 e1m2)
};

// Source of the MX group max (stage-1 abs+group-max) for TQUANT.
//   Compute  — TQUANT reduces the group max itself (default 5-tile path).
//   FixpGMax — A6R2 only: the group max was already produced by the FIXP unit
//              (TPUSH MaxTrack) and popped via TPOP(pipe, vec, gMax). TQUANT
//              skips stage 1 and runs stages 2-3 on the popped tiles.
// Used as an explicit template argument on the A6R2 TQUANT overload so it
// never participates in overload resolution unless requested.
enum class MxMaxSource {
    Compute = 0,
    FixpGMax = 1,
};

enum class VecStoreMode {
    ND = 0,
    NZ = 1,
};

// UF store phase encodes unit flag behavior for accumulator move-outs (L0C to L1, to UB or to GM).
// The values are NOT symmetric with AccPhase: the TMATMUL that produced the L0C result must already be
// AccPhase::Final, i.e. the data is ready. Final marks the last move-out and releases the unit flag;
// Partial is only for the non-last move-outs when one L0C tile is drained more than once, and does not
// release the flag. Pairing STPhase::Partial with AccPhase::Partial makes the fixpipe wait on a flag
// that never arrives, which hangs.
enum class STPhase : uint8_t {
    Unspecified = 0x0,
    Partial = 0x2,
    Final = 0x3,
};

// Accumulate phase for unit-flag aware TMATMUL paths; Unknown is kept as an alias for compatibility.
enum class AccPhase : uint8_t {
    Unspecified = 0x0,
    Unknown = Unspecified,
    Partial = 0x2,
    Final = 0x3,
};

enum VFImplKind : unsigned {
    VFIMPL_DEFAULT = 0, // 默认版本
    VFIMPL_1D_NO_POST_UPDATE = 1,
    VFIMPL_2D_NO_POST_UPDATE = 2,
    VFIMPL_1D_POST_UPDATE = 3,
    VFIMPL_2D_POST_UPDATE = 4,
};

enum class RoundMode : uint8_t {
    CAST_NONE = 0,
    CAST_RINT = 1,  // round to nearest, tie to even
    CAST_ROUND = 2, // round to nearest, tie away from zero
    CAST_FLOOR = 3, // round to minus infinity
    CAST_CEIL = 4,  // round to positive infinity
    CAST_TRUNC = 5, // round to zero
    CAST_ODD = 6,   // round to odd (Von Neumann rounding)
};

enum class TCopyMode : uint8_t {
    SHALLOW_COPY = 0,
    DEEP_COPY = 1,
};

enum class SyncAllMode : uint8_t {
    Hard = 0,
    Soft = 1,
};

enum class SyncCoreType : uint8_t {
    AIVOnly = 0,
    AICOnly = 1,
    Mix = 2,
};

constexpr uint16_t SYNC_AIC_FLAG = 11;
constexpr uint16_t SYNC_AIV_FLAG = 12;
constexpr uint16_t SYNC_AIC_AIV_FLAG = 13;
constexpr uint16_t SYNC_AIV_ONLY_ALL = 14;
constexpr uint16_t SYNC_FLAG_ID_MAX = 16;

// Soft SYNCALL uses only the first int32 of its GM workspace, as the counter every
// participant atomically increments. That counter is published with dcci, which
// writes back a whole 64-byte cache line, so the workspace has to reserve the full
// line and share it with nothing else: 16 int32 = 64 bytes.
constexpr int32_t SYNCALL_SOFT_WORKSPACE_INT32 = 16;
constexpr int32_t SYNCALL_SOFT_BACKOFF_THRESHOLD = 16;
constexpr int32_t SYNCALL_SOFT_MAX_POLL_ITERATIONS = 1000000;

enum class AccToVecMode : uint8_t {
    SingleModeVec0 = 0,
    SingleModeVec1 = 1,
    DualModeSplitM = 2,
    DualModeSplitN = 3,
};

enum class ReluPreMode : uint8_t {
    NoRelu = 0,
    NormalRelu = 1,
};

enum class AtomicType : uint8_t {
    AtomicNone = 0,
    AtomicAdd = 1,
};

// PadValue enum with uint64_t underlying type to support custom pad values.
// - Standard values (Null, Zero, Max, Min) use values 0-3
// - Custom values use bits [32:63] for the float bit pattern
// - Use PadCustom<-1.0f> helper from constants.hpp for custom values
enum class PadValue : uint64_t {
    Null = 0,
    Zero = 1,
    Max = 2,
    Min = 3,
    // CustomBase marks the start of custom values (bit 32 set)
    CustomBase = 0x100000000ULL,
};

enum class TFillPadMode : uint8_t {
    Normal = 0,
    InPlace = 1,
    Expand = 2,
};

// Match AscendC asc_load_l2_cache_mode (do not expose home/dual/inter-domain/prefetch first).
enum class TLoadL2Hint : uint8_t {
    NormalFirstVictim = 0, // DEFAULT, normal first victim
    NormalLastVictim = 1,  // normal last victim
    NormalPersistent = 2,  // normal persistent
    NotAllocKeep = 4,      // not-alloc keep
    NotAllocClean = 5,     // not-alloc clean
    NotAllocDrop = 6,      // not-alloc drop
};

// Match AscendC asc_store_l2_cache_mode (only NotAllocClean for not-alloc store).
enum class TStoreL2Hint : uint8_t {
    NormalFirstVictim = 0, // DEFAULT, normal first victim
    NormalLastVictim = 1,
    NormalPersistent = 2,
    NotAllocClean = 4, // only not-alloc store mode in ASC
};

enum class SaturationMode : uint8_t {
    // Saturation enabled (default) - CTRL bit 59 = 0
    ON = 0,

    // Saturation disabled - CTRL bit 59 = 1
    OFF = 1,
};

enum class CompactMode {
    Null,
    Normal,
    RowPlusOne,
    RowAlignedPadding, // apply padding only to the part of ValidRow aligned upward to 16 in TFILLPAD.
};
enum class SetFmatrixMode {
    FMATRIX_A_AUTO,
    FMATRIX_B_AUTO,
    FMATRIX_A_MANUAL,
    FMATRIX_B_MANUAL,
};

enum class TileLayoutCustom : uint8_t {
    ND,
    DN,
    NZ,
    ZN,
    ZZ,
    NONE,
};

// Enum identifying which byte of a multi-byte element is being histogrammed.
// BYTE_0 = LSB (bits 7-0), BYTE_3 = MSB (bits 31-24).
// Radix sort processes MSB-first: BYTE_3 → BYTE_2 → BYTE_1 → BYTE_0.
enum class HistByte : uint8_t {
    BYTE_0 = 0, // LSB (bits 7-0)
    BYTE_1 = 1, // bits 15-8
    BYTE_2 = 2, // bits 23-16
    BYTE_3 = 3  // MSB (bits 31-24)
};

template <typename T>
union FloatIntUnion {
    using UIntegerType = std::conditional_t<sizeof(T) == sizeof(float), uint32_t, uint16_t>;
    UIntegerType i;
#ifdef __CCE_AICORE__
    T f;
    constexpr PTO_INTERNAL FloatIntUnion() : f(0.0f) {}
    constexpr PTO_INTERNAL FloatIntUnion(UIntegerType val) : i(val) {}
#endif
};

using FloatUnion = FloatIntUnion<float>;
#ifdef __CCE_AICORE__
using HalfUnion = FloatIntUnion<half>;
#endif

enum class PowAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class DivAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class SqrtAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class RsqrtAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class RecipAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class ExpAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class LogAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class FmodAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class FmodSAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class RemAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class RemSAlgorithm : uint8_t { DEFAULT, HIGH_PRECISION };

enum class ScatterAxis : uint8_t { SCATTER_ROW = 0, SCATTER_COL = 1 };

enum class ScatterAtomicOp : uint8_t { None = 0, Add = 1, Max = 2, Min = 3 };

enum class ScatterOOB : uint8_t { Undefined = 0, Skip = 1, Clamp = 2, Wrap = 3 };

enum class ScatterConflict : uint8_t { Last = 0, Default = 1 };

enum class GatherAxis : uint8_t { GATHER_ROW = 0, GATHER_COL = 1 };

enum class GatherOOB : uint8_t { Undefined = 0, Clamp = 1, Wrap = 2, Zero = 3 };

#ifndef TINSERT_MODE_DEFINED
#define TINSERT_MODE_DEFINED
enum class TInsertMode : uint8_t {
    SPLIT2 = 2,
    SPLIT4 = 3,
};
#endif

enum class Coalesce : uint8_t { Row = 0, Elem = 1 };

enum class GatherSync : uint8_t { Default = 0, Async = 1 };

enum class GatherMode : uint8_t { DmaScalar, DmaVector, DmaOffsets, DmaPaired };

struct MrgSortExecutedNumList {
    uint16_t mrgSortList0;
    uint16_t mrgSortList1;
    uint16_t mrgSortList2;
    uint16_t mrgSortList3;
};

namespace GlobalTensorDim {
constexpr int DIM_0 = 0;
constexpr int DIM_1 = 1;
constexpr int DIM_2 = 2;
constexpr int DIM_3 = 3;
constexpr int DIM_4 = 4;
constexpr int TOTAL_DIM = 5;
} // namespace GlobalTensorDim

constexpr int PTO_RANDOM_KEY_SIZE = 2;
constexpr int PTO_RANDOM_COUNTER_SIZE = 4;
using TRandomKey = uint32_t[PTO_RANDOM_KEY_SIZE];
using TRandomCounter = uint32_t[PTO_RANDOM_COUNTER_SIZE];
} // namespace pto

#if defined(__CPU_SIM) || defined(__COSTMODEL)
typedef _Float16 half;
typedef _Float16 aclFloat16;
typedef half float16_t;
typedef float float32_t;
// Note: clang version should be >=15 and gcc version should be >=14
// Use native BF16 automatically when the current toolchain already supports it.
// PTO_CPU_SIM_ENABLE_BF16 remains useful as a strict request: if callers define
// it on an unsupported toolchain, we fail loudly instead of silently falling back
// to the placeholder _Float16 alias.
#if defined(__has_include) && __has_include(<stdfloat>) && __cplusplus >= 202302L && defined(__STDCPP_BFLOAT16_T__)
#include <stdfloat>
typedef std::bfloat16_t bfloat16_t;
#if defined(__COSTMODEL)
#define PTO_COSTMODEL_NATIVE_BFLOAT16 1
#endif
#elif defined(__COSTMODEL) && !defined(__CPU_SIM) && !defined(PTO_CPU_SIM_ENABLE_BF16) && defined(__clang__) && \
    defined(__is_identifier)
#if !__is_identifier(__bf16)
// Costmodel routing needs BF16 type identity, not a half placeholder. Clang
// provides this native extension independently of libstdc++'s C++23 typedef.
// Keep CPU_SIM's stricter numerical-emulation opt-in contract unchanged.
typedef __bf16 bfloat16_t;
#define PTO_COSTMODEL_NATIVE_BFLOAT16 1
#else
typedef _Float16 bfloat16_t;
#endif
#elif defined(PTO_CPU_SIM_ENABLE_BF16)
#error "PTO_CPU_SIM_ENABLE_BF16 requires C++23 <stdfloat> with std::bfloat16_t support."
#else
// macOS libc++ (and some other toolchains) may not ship <stdfloat> yet.
// For CPU simulation, a best-effort 16-bit float type is sufficient.
// Default CPU simulator builds keep the existing compiler baseline.
// bfloat16_t remains available as a placeholder type, but BF16 ST coverage and
// bit-accurate custom-value paths are compiled only when CPU_SIM_BFLOAT_ENABLED is set.
typedef _Float16 bfloat16_t;
#endif
#endif

#endif // defined(PTO_CPU_SIM_TARGET_LINX)

#endif
