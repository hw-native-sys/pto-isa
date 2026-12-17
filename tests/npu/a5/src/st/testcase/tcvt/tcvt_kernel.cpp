/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/common/pto_tile.hpp>
#include <pto/common/constants.hpp>
#include "acl/acl.h"

using namespace std;
using namespace pto;

// FP8 wrappers for testing
struct fp8_e4m3_wrapper {
    int8_t value;
    operator int8_t() const { return value; }
    operator float() const { return static_cast<float>(value); }
};
struct fp8_e5m2_wrapper {
    int8_t value;
    operator int8_t() const { return value; }
    operator float() const { return static_cast<float>(value); }
};
struct hifloat8_wrapper {
    int8_t value;
    operator int8_t() const { return value; }
    operator float() const { return static_cast<float>(value); }
};
struct fp4_e1m2x2_wrapper {
    uint8_t value;
    operator uint8_t() const { return value; }
};
struct fp4_e2m1x2_wrapper {
    uint8_t value;
    operator uint8_t() const { return value; }
};
struct bf16_wrapper {
    uint16_t value;
    operator uint16_t() const { return value; }
};

template <typename T, bool UseDynamicTile>
PTO_INTERNAL T getTile(int kValidRows, int kValidCols)
{
    if constexpr (UseDynamicTile) {
        return T(kValidRows, kValidCols);
    } else {
        return T();
    }
}

template <
    typename T, typename S, int kGRows_, int kGCols_, int kTRows_, int kTCols_, int kValidRows_ = kTRows_,
    int kValidCols_ = kTCols_>
__global__ AICORE void runTCVT(__gm__ T* out, __gm__ S* src)
{
    using DynShapeDim4 = pto::Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim4 = pto::Stride<1, 1, 1, kGCols_, 1>;
    using GlobalData_src = GlobalTensor<S, DynShapeDim4, DynStridDim4>;
    using GlobalData_dst = GlobalTensor<T, DynShapeDim4, DynStridDim4>;

    constexpr bool useDynamicTile = (kValidRows_ != kTRows_) || (kValidCols_ != kTCols_);

    using TileDataSrc = std::conditional_t<
        useDynamicTile, Tile<TileType::Vec, S, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>,
        Tile<TileType::Vec, S, kTRows_, kTCols_, BLayout::RowMajor>>;
    using TileDataDst = std::conditional_t<
        useDynamicTile, Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>,
        Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor>>;

    // auto mode doesn't allow copy-initialize and copy-assignment of tiles
    auto srcTile = getTile<TileDataSrc, useDynamicTile>(kValidRows_, kValidCols_);
    auto dstTile = getTile<TileDataDst, useDynamicTile>(kValidRows_, kValidCols_);

    TASSIGN(srcTile, 0x0 + 0x400 * block_idx);
    TASSIGN(dstTile, 0x20000 + 0x400 * block_idx);

    GlobalData_src srcGlobal(src);

    GlobalData_dst dstGlobal(out);

    TLOAD(srcTile, srcGlobal);

#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif

    // FP16->H8 conversion only supports ROUND_A or ROUND_H, use CAST_ROUND instead of CAST_RINT
    if constexpr (std::is_same_v<T, hifloat8_t> && std::is_same_v<S, half>) {
        TCVT(dstTile, srcTile, RoundMode::CAST_ROUND);
    } else {
        TCVT(dstTile, srcTile, RoundMode::CAST_RINT);
    }

#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#endif

    TSTORE(dstGlobal, dstTile);

    out = dstGlobal.data();
}

template <
    typename D, typename S, int kGRows_, int kGCols_, int kTRows_, int kTCols_, int kValidRows_ = kTRows_,
    int kValidCols_ = kTCols_>
void launchTCVT(D* dst, S* src, void* stream)
{
    // Map aclFloat16 to half for kernel execution
    using DstType = std::conditional_t<
        std::is_same_v<D, aclFloat16>, half,
        std::conditional_t<
            std::is_same_v<D, fp8_e4m3_wrapper>, float8_e4m3_t,
            std::conditional_t<
                std::is_same_v<D, fp8_e5m2_wrapper>, float8_e5m2_t,
                std::conditional_t<
                    std::is_same_v<D, hifloat8_wrapper>, hifloat8_t,
                    std::conditional_t<
                        std::is_same_v<D, fp4_e1m2x2_wrapper>, float4_e1m2x2_t,
                        std::conditional_t<
                            std::is_same_v<D, fp4_e2m1x2_wrapper>, float4_e2m1x2_t,
                            std::conditional_t<std::is_same_v<D, bf16_wrapper>, bfloat16_t, D>>>>>>>;
    using SrcType = std::conditional_t<
        std::is_same_v<S, aclFloat16>, half,
        std::conditional_t<
            std::is_same_v<S, fp8_e4m3_wrapper>, float8_e4m3_t,
            std::conditional_t<
                std::is_same_v<S, fp8_e5m2_wrapper>, float8_e5m2_t,
                std::conditional_t<
                    std::is_same_v<S, hifloat8_wrapper>, hifloat8_t,
                    std::conditional_t<
                        std::is_same_v<S, bf16_wrapper>, bfloat16_t,
                        std::conditional_t<
                            std::is_same_v<S, fp4_e1m2x2_wrapper>, float4_e1m2x2_t,
                            std::conditional_t<std::is_same_v<S, fp4_e2m1x2_wrapper>, float4_e2m1x2_t, S>>>>>>>;

    runTCVT<DstType, SrcType, kGRows_, kGCols_, kTRows_, kTCols_, kValidRows_, kValidCols_>
        <<<1, nullptr, stream>>>(reinterpret_cast<DstType*>(dst), reinterpret_cast<SrcType*>(src));
}

#define INSTANTIATE_TCVT(dst_type, src_type)                                                                           \
    template void launchTCVT<dst_type, src_type, 1, 128, 1, 128>(dst_type * dst, src_type * src, void* stream);        \
    template void launchTCVT<dst_type, src_type, 2, 64, 2, 64>(dst_type * dst, src_type * src, void* stream);          \
    template void launchTCVT<dst_type, src_type, 4, 32, 4, 32>(dst_type * dst, src_type * src, void* stream);          \
    template void launchTCVT<dst_type, src_type, 2, 128, 2, 128>(dst_type * dst, src_type * src, void* stream);        \
    template void launchTCVT<dst_type, src_type, 4, 128, 4, 128, 4, 65>(dst_type * dst, src_type * src, void* stream); \
    template void launchTCVT<dst_type, src_type, 4, 256, 4, 256, 4, 200>(                                              \
        dst_type * dst, src_type * src, void* stream);                                                                 \
    template void launchTCVT<dst_type, src_type, 1, 256, 1, 256, 1, 129>(dst_type * dst, src_type * src, void* stream);

// fp4 packs 2 nibbles/byte: a [4,32] fp4 tile has 16B rows — below the 32B vec
// row alignment enforced by pto_tile (CPU harness convention: fp4 only at
// >= 64-nibble shapes). fp4 pairs skip the 4x32 instantiation.
#define INSTANTIATE_TCVT_FP4(dst_type, src_type)                                                                       \
    template void launchTCVT<dst_type, src_type, 1, 128, 1, 128>(dst_type * dst, src_type * src, void* stream);        \
    template void launchTCVT<dst_type, src_type, 2, 64, 2, 64>(dst_type * dst, src_type * src, void* stream);          \
    template void launchTCVT<dst_type, src_type, 2, 128, 2, 128>(dst_type * dst, src_type * src, void* stream);        \
    template void launchTCVT<dst_type, src_type, 4, 128, 4, 128, 4, 65>(dst_type * dst, src_type * src, void* stream); \
    template void launchTCVT<dst_type, src_type, 4, 256, 4, 256, 4, 200>(                                              \
        dst_type * dst, src_type * src, void* stream);                                                                 \
    template void launchTCVT<dst_type, src_type, 1, 256, 1, 256, 1, 129>(dst_type * dst, src_type * src, void* stream);

// FP32 Source → fp16, bf16, int16, int32, int64, fp8 variants
INSTANTIATE_TCVT(aclFloat16, float)
INSTANTIATE_TCVT(bfloat16_t, float)
INSTANTIATE_TCVT(int16_t, float)
INSTANTIATE_TCVT(int32_t, float)
INSTANTIATE_TCVT(int64_t, float)
INSTANTIATE_TCVT(fp8_e4m3_wrapper, float)
INSTANTIATE_TCVT(fp8_e5m2_wrapper, float)
INSTANTIATE_TCVT(hifloat8_wrapper, float)
INSTANTIATE_TCVT(float, float)

// FP16 Source → fp32, int32, int16, int8, uint8, h8
INSTANTIATE_TCVT(float, aclFloat16)
INSTANTIATE_TCVT(int32_t, aclFloat16)
INSTANTIATE_TCVT(int16_t, aclFloat16)
INSTANTIATE_TCVT(int8_t, aclFloat16)
INSTANTIATE_TCVT(uint8_t, aclFloat16)
INSTANTIATE_TCVT(hifloat8_wrapper, aclFloat16)

// BF16 Source → fp32, int32, half, fp4
INSTANTIATE_TCVT(float, bfloat16_t)
INSTANTIATE_TCVT(int32_t, bfloat16_t)
// INSTANTIATE_TCVT(aclFloat16, bfloat16_t)
INSTANTIATE_TCVT_FP4(fp4_e1m2x2_wrapper, bf16_wrapper)
INSTANTIATE_TCVT_FP4(fp4_e2m1x2_wrapper, bf16_wrapper)
template void launchTCVT<fp4_e1m2x2_wrapper, bf16_wrapper, 4, 64, 4, 64, 4, 53>(
    fp4_e1m2x2_wrapper* dst, bf16_wrapper* src, void* stream);
template void launchTCVT<fp4_e2m1x2_wrapper, bf16_wrapper, 4, 64, 4, 64, 4, 53>(
    fp4_e2m1x2_wrapper* dst, bf16_wrapper* src, void* stream);

// FP4 Source → bf16
INSTANTIATE_TCVT_FP4(bf16_wrapper, fp4_e1m2x2_wrapper)
INSTANTIATE_TCVT_FP4(bf16_wrapper, fp4_e2m1x2_wrapper)

// U8 Source → half, uint16
INSTANTIATE_TCVT(aclFloat16, uint8_t)
// INSTANTIATE_TCVT(uint16_t, uint8_t)

// I8 Source → half, int16, int32
INSTANTIATE_TCVT(aclFloat16, int8_t)
INSTANTIATE_TCVT(int16_t, int8_t)
INSTANTIATE_TCVT(int32_t, int8_t)

// I16 Source → uint8, half, float, uint32, int32
INSTANTIATE_TCVT(uint8_t, int16_t)
INSTANTIATE_TCVT(aclFloat16, int16_t)
INSTANTIATE_TCVT(float, int16_t)
INSTANTIATE_TCVT(uint32_t, int16_t)
INSTANTIATE_TCVT(int32_t, int16_t)

// I32 Source → float, int16, uint16, int64, uint8
INSTANTIATE_TCVT(float, int32_t)
INSTANTIATE_TCVT(int16_t, int32_t)
// INSTANTIATE_TCVT(uint16_t, int32_t)
INSTANTIATE_TCVT(int64_t, int32_t)
INSTANTIATE_TCVT(uint8_t, int32_t)

// U32 Source → uint8, uint16, int16
INSTANTIATE_TCVT(uint8_t, uint32_t)
// INSTANTIATE_TCVT(uint16_t, uint32_t)
INSTANTIATE_TCVT(int16_t, uint32_t)

// I64 Source → float, int32
INSTANTIATE_TCVT(float, int64_t)
INSTANTIATE_TCVT(int32_t, int64_t)

// FP8 Source → float
INSTANTIATE_TCVT(float, fp8_e4m3_wrapper)
INSTANTIATE_TCVT(float, fp8_e5m2_wrapper)
INSTANTIATE_TCVT(float, hifloat8_wrapper)

// ============================================================================
// Saturation Mode Test Kernels
// ============================================================================
// Test kernel to demonstrate saturation mode behavior
// Tests saturation ON, OFF, and DEFAULT modes
template <
    typename T, typename S, int kGRows_, int kGCols_, int kTRows_, int kTCols_, int kValidRows_ = kTRows_,
    int kValidCols_ = kTCols_>
__global__ AICORE void runTCVTSaturationTest(
    __gm__ T* outSaturated, __gm__ T* outTruncated, __gm__ T* outDefault, __gm__ S* src)
{
    using DynShapeDim4 = pto::Shape<1, 1, 1, kGRows_, kGCols_>;
    using DynStridDim4 = pto::Stride<1, 1, 1, kGCols_, 1>;
    using GlobalData_src = GlobalTensor<S, DynShapeDim4, DynStridDim4>;
    using GlobalData_dst = GlobalTensor<T, DynShapeDim4, DynStridDim4>;

    // Partial-valid shapes (kValidRows_/kValidCols_ != tile dims) force the 2D
    // castData path, mirroring runTCVT's dynamic tile handling.
    constexpr bool useDynamicTile = (kValidRows_ != kTRows_) || (kValidCols_ != kTCols_);

    using TileDataSrc = std::conditional_t<
        useDynamicTile, Tile<TileType::Vec, S, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>,
        Tile<TileType::Vec, S, kTRows_, kTCols_, BLayout::RowMajor>>;
    using TileDataDst = std::conditional_t<
        useDynamicTile, Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor, -1, -1>,
        Tile<TileType::Vec, T, kTRows_, kTCols_, BLayout::RowMajor>>;

    auto srcTile = getTile<TileDataSrc, useDynamicTile>(kValidRows_, kValidCols_);
    auto dstTileSat = getTile<TileDataDst, useDynamicTile>(kValidRows_, kValidCols_);
    auto dstTileTrunc = getTile<TileDataDst, useDynamicTile>(kValidRows_, kValidCols_);
    auto dstTileDefault = getTile<TileDataDst, useDynamicTile>(kValidRows_, kValidCols_);

    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTileSat, 0x1000);
    TASSIGN(dstTileTrunc, 0x2000);
    TASSIGN(dstTileDefault, 0x3000);

    GlobalData_src srcGlobal(src);
    GlobalData_dst dstGlobalSat(outSaturated);
    GlobalData_dst dstGlobalTrunc(outTruncated);
    GlobalData_dst dstGlobalDefault(outDefault);

    TLOAD(srcTile, srcGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif

    // Enter with the global CTRL saturation state set (CTRL[60]=1, CTRL[59]=0).
    // FP8 float->float narrowing must saturate via the per-instruction #sat
    // operand, not the global CTRL[59] state: SaturationCtrlTraits forces
    // CTRL[60]=0 around FP8 conversions so #sat stays authoritative. Without it,
    // a stale CTRL[60]=1 makes RS_ENABLE overflow to NaN instead of clamping
    // (reviewer P2). This entry state makes the test fail if CTRL[60] is ever
    // left set, so the FP8 #sat path can't silently regress.
    set_ctrl(sbitset1(get_ctrl(), 60));
    set_ctrl(sbitset0(get_ctrl(), 59));

    // Test 1: Saturation mode ON (default)
    // Out-of-range values clamp to [min, max]
    // Example: 300.0f -> int8 = 127 (max for int8)
    TCVT(dstTileSat, srcTile, RoundMode::CAST_RINT, SaturationMode::ON);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
#endif

    // Test 2: Saturation mode OFF (truncation)
    // Convert to int64, then extract low N bits
    // Example: 300.0f -> int8 = 44 (0x12C & 0xFF = 0x2C = 44)
    TCVT(dstTileTrunc, srcTile, RoundMode::CAST_RINT, SaturationMode::OFF);
#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
#endif

    // Test 3: Default mode (no explicit saturation parameter)
    // Uses type-based defaults: OFF for fp16→uint8/int8, fp32/fp16→int16, int64→int32, int32→int16
    // All other conversions use ON
    TCVT(dstTileDefault, srcTile, RoundMode::CAST_RINT);

#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
#endif

    TSTORE(dstGlobalSat, dstTileSat);
    TSTORE(dstGlobalTrunc, dstTileTrunc);
    TSTORE(dstGlobalDefault, dstTileDefault);
}

// Launcher for saturation mode tests (including default mode)
template <
    typename D, typename S, int kGRows_, int kGCols_, int kTRows_, int kTCols_, int kValidRows_ = kTRows_,
    int kValidCols_ = kTCols_>
void launchTCVTSaturationTest(D* dstSaturated, D* dstTruncated, D* dstDefault, S* src, void* stream)
{
    using DstType = std::conditional_t<
        std::is_same_v<D, aclFloat16>, half,
        std::conditional_t<
            std::is_same_v<D, fp8_e4m3_wrapper>, float8_e4m3_t,
            std::conditional_t<
                std::is_same_v<D, fp8_e5m2_wrapper>, float8_e5m2_t,
                std::conditional_t<std::is_same_v<D, hifloat8_wrapper>, hifloat8_t, D>>>>;
    using SrcType = std::conditional_t<
        std::is_same_v<S, aclFloat16>, half,
        std::conditional_t<
            std::is_same_v<S, fp8_e4m3_wrapper>, float8_e4m3_t,
            std::conditional_t<
                std::is_same_v<S, fp8_e5m2_wrapper>, float8_e5m2_t,
                std::conditional_t<std::is_same_v<S, hifloat8_wrapper>, hifloat8_t, S>>>>;

    runTCVTSaturationTest<DstType, SrcType, kGRows_, kGCols_, kTRows_, kTCols_, kValidRows_, kValidCols_>
        <<<1, nullptr, stream>>>(
            reinterpret_cast<DstType*>(dstSaturated), reinterpret_cast<DstType*>(dstTruncated),
            reinterpret_cast<DstType*>(dstDefault), reinterpret_cast<SrcType*>(src));
}
template void launchTCVTSaturationTest<int8_t, aclFloat16, 1, 32, 1, 32>(
    int8_t* dstSat, int8_t* dstTrunc, int8_t* dstDefault, aclFloat16* src, void* stream);
template void launchTCVTSaturationTest<int16_t, float, 1, 32, 1, 32>(
    int16_t* dstSat, int16_t* dstTrunc, int16_t* dstDefault, float* src, void* stream);
template void launchTCVTSaturationTest<int16_t, aclFloat16, 1, 32, 1, 32>(
    int16_t* dstSat, int16_t* dstTrunc, int16_t* dstDefault, aclFloat16* src, void* stream);
template void launchTCVTSaturationTest<uint8_t, aclFloat16, 1, 32, 1, 32>(
    uint8_t* dstSat, uint8_t* dstTrunc, uint8_t* dstDefault, aclFloat16* src, void* stream);
template void launchTCVTSaturationTest<int32_t, int64_t, 1, 32, 1, 32>(
    int32_t* dstSat, int32_t* dstTrunc, int32_t* dstDefault, int64_t* src, void* stream);
template void launchTCVTSaturationTest<int16_t, int32_t, 1, 32, 1, 32>(
    int16_t* dstSat, int16_t* dstTrunc, int16_t* dstDefault, int32_t* src, void* stream);

// FP8 saturation regression (pto-isa#470-equivalent): FP32/FP16 -> FP8 wider->narrower
// conversions must honor SaturationMode::ON (clamp to +/-max) vs OFF (inf/NaN).
// Before the fix, SaturationCtrlTraits left useCtrl59/useCtrl60 false for FP8 dst,
// so the satMode was silently discarded.
template void launchTCVTSaturationTest<fp8_e4m3_wrapper, float, 1, 32, 1, 32>(
    fp8_e4m3_wrapper* dstSat, fp8_e4m3_wrapper* dstTrunc, fp8_e4m3_wrapper* dstDefault, float* src, void* stream);
template void launchTCVTSaturationTest<fp8_e5m2_wrapper, float, 1, 32, 1, 32>(
    fp8_e5m2_wrapper* dstSat, fp8_e5m2_wrapper* dstTrunc, fp8_e5m2_wrapper* dstDefault, float* src, void* stream);
template void launchTCVTSaturationTest<hifloat8_wrapper, float, 1, 32, 1, 32>(
    hifloat8_wrapper* dstSat, hifloat8_wrapper* dstTrunc, hifloat8_wrapper* dstDefault, float* src, void* stream);
template void launchTCVTSaturationTest<hifloat8_wrapper, aclFloat16, 1, 32, 1, 32>(
    hifloat8_wrapper* dstSat, hifloat8_wrapper* dstTrunc, hifloat8_wrapper* dstDefault, aclFloat16* src, void* stream);

// 2D-path regressions: multi-row + partial valid columns force the cast32to8/
// castData (2D) branches, which the 1x32 cases never exercise.
template void launchTCVTSaturationTest<fp8_e4m3_wrapper, float, 4, 128, 4, 128, 4, 65>(
    fp8_e4m3_wrapper* dstSat, fp8_e4m3_wrapper* dstTrunc, fp8_e4m3_wrapper* dstDefault, float* src, void* stream);
template void launchTCVTSaturationTest<fp8_e5m2_wrapper, float, 4, 128, 4, 128, 4, 65>(
    fp8_e5m2_wrapper* dstSat, fp8_e5m2_wrapper* dstTrunc, fp8_e5m2_wrapper* dstDefault, float* src, void* stream);
template void launchTCVTSaturationTest<hifloat8_wrapper, float, 4, 128, 4, 128, 4, 65>(
    hifloat8_wrapper* dstSat, hifloat8_wrapper* dstTrunc, hifloat8_wrapper* dstDefault, float* src, void* stream);
template void launchTCVTSaturationTest<hifloat8_wrapper, aclFloat16, 4, 128, 4, 128, 4, 65>(
    hifloat8_wrapper* dstSat, hifloat8_wrapper* dstTrunc, hifloat8_wrapper* dstDefault, aclFloat16* src, void* stream);

// ============================================================================
// BF16 -> FP16 saturation regression (pto-isa#461)
// ============================================================================
// TCVT(BF16 -> FP16, SaturationMode::ON) must saturate overflowing inputs to
// ±65504 even when SPR.CTRL[60] (USE_API) is 0 on entry, and must restore
// CTRL[60] to 0 on exit. Before the fix, SaturationCtrlTraits left useCtrl60
// false for the fp16/bf16 pair, so clearing CTRL[60] silently disabled the
// saturation and produced ±inf. Fixed 1x32 shape to match the golden generator.
__global__ AICORE void runTCVTBF16FP16SatCtrl60Test(
    __gm__ half* outSaturated, __gm__ half* outTruncated, __gm__ uint32_t* outCtrl60After, __gm__ bfloat16_t* src)
{
    constexpr int kRows = 1;
    constexpr int kCols = 32;
    using DynShapeDim4 = pto::Shape<1, 1, 1, kRows, kCols>;
    using DynStridDim4 = pto::Stride<1, 1, 1, kCols, 1>;
    using GlobalData_src = GlobalTensor<bfloat16_t, DynShapeDim4, DynStridDim4>;
    using GlobalData_dst = GlobalTensor<half, DynShapeDim4, DynStridDim4>;

    using TileDataSrc = Tile<TileType::Vec, bfloat16_t, kRows, kCols, BLayout::RowMajor>;
    using TileDataDst = Tile<TileType::Vec, half, kRows, kCols, BLayout::RowMajor>;

    TileDataSrc srcTile;
    TileDataDst dstTileSat;
    TileDataDst dstTileTrunc;

    TASSIGN(srcTile, 0x0);
    TASSIGN(dstTileSat, 0x1000);
    TASSIGN(dstTileTrunc, 0x2000);

    GlobalData_src srcGlobal(src);
    GlobalData_dst dstGlobalSat(outSaturated);
    GlobalData_dst dstGlobalTrunc(outTruncated);

    TLOAD(srcTile, srcGlobal);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#endif

    // Simulate a kernel running under USE_API saturation mode (CTRL[60] = 0).
    set_ctrl(sbitset0(get_ctrl(), 60));

    TCVT(dstTileSat, srcTile, RoundMode::CAST_RINT, SaturationMode::ON);
    TCVT(dstTileTrunc, srcTile, RoundMode::CAST_RINT, SaturationMode::OFF);

    // TCVT must restore CTRL[60] to its entry value (0) on exit. Publish via a
    // scalar GM store with explicit dcci + dsb so the host D2H copy sees it
    // (mirrors the CkeTrigger/syncall scalar-store idiom).
    *outCtrl60After = static_cast<uint32_t>((get_ctrl() >> 60) & 1ULL);
    dcci(static_cast<__gm__ void*>(outCtrl60After), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);

#ifndef __PTO_AUTO__
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
#endif

    TSTORE(dstGlobalSat, dstTileSat);
    TSTORE(dstGlobalTrunc, dstTileTrunc);
}

void launchTCVTBF16FP16SatCtrl60Test(
    aclFloat16* dstSaturated, aclFloat16* dstTruncated, uint32_t* ctrl60After, bf16_wrapper* src, void* stream)
{
    runTCVTBF16FP16SatCtrl60Test<<<1, nullptr, stream>>>(
        reinterpret_cast<half*>(dstSaturated), reinterpret_cast<half*>(dstTruncated), ctrl60After,
        reinterpret_cast<bfloat16_t*>(src));
}
