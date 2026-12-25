/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef PTO_INSTR_HPP
#define PTO_INSTR_HPP
#include <bit>
#include <cmath>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

// Intentionally reuse the common PTO include guard so this header can act as a
// drop-in replacement when <pto/pto-inst.hpp> selects it for __COSTMODEL.

#include "pto/common/debug.h"
#include "pto/common/event.hpp"
#include "pto/common/tassign_check.hpp"
#include "pto/common/utils.hpp"
#include "pto/common/pto_instr_impl.hpp"
#if defined(PTO_NPU_ARCH_A2A3) && defined(__COSTMODEL)
#include "pto/npu/a2a3/TQuant.hpp"
#include "pto/npu/a2a3/SetQuantScalar.hpp"
#endif
#ifdef __COSTMODEL
#include "pto/costmodel/trace.hpp"
#include "pto/costmodel/perf_sim/recorder.hpp"
#include "pto/costmodel/perf_sim/tile_dep_tracker.hpp"
#include "pto/costmodel/perf_sim/latency.hpp"
#include "pto/costmodel/perf_sim/costmodel_provider.hpp"
#include "pto/costmodel/a5/vector_forms.hpp"
#include "pto/costmodel/a5/vector_validation.hpp"
#include "pto/costmodel/a2a3/hybrid_costmodel.hpp"
namespace perf_sim = ::pto::perf_sim;
#endif
#if !defined(PTO_COMM_NOT_SUPPORTED)
#if defined(__COSTMODEL) && (defined(PTO_NPU_ARCH_A2A3) || defined(PTO_NPU_ARCH_A5)) && !defined(__CPU_SIM)
#include "pto/comm/async_common/async_event_impl.hpp"
#if defined(PTO_NPU_ARCH_A2A3)
#include "pto/npu/a2a3/TPrefetchAsync.hpp"
#else
#include "pto/npu/a5/TPrefetchAsync.hpp"
#endif
#else
#include "pto/comm/pto_comm_inst.hpp"
#endif
#endif

#define TSTORE_FP_IMPL TSTORE_IMPL
#define TEXTRACT_FP_IMPL TEXTRACT_IMPL
#define TINSERT_FP_IMPL TINSERT_IMPL
#define TMOV_FP_IMPL TMOV_IMPL

#ifdef __COSTMODEL
namespace pto::mocker {

inline uint64_t GetCurrentPtoInstrCycles()
{
    auto& trace = GetMutableTrace();
    if (trace.executed_pto.empty()) {
        return 0;
    }

    if (trace.active_pto_stack.size() == 1) {
        FlushAllPendingTailsExceptVector();
    }

    if (trace.active_pto_stack.empty()) {
        return trace.executed_pto.back().total_cycles;
    }
    return trace.executed_pto[trace.active_pto_stack.back()].total_cycles;
}

template <typename T>
inline void InjectTileCycles(T& obj)
{
    if constexpr (requires { obj.SetLastCycle(0.0f); }) {
        obj.SetLastCycle(static_cast<float>(GetCurrentPtoInstrCycles()));
    }
}

inline void RecordUnsupportedInstr(const char* opcode)
{
    PtoInstrScope scope(opcode);
    scope.Finish();
    perf_sim::GetCostModelCtx().last_assumed_input_profile = lightweight::DefaultInputProfile::None;
}

template <typename First>
inline void RecordUnsupportedInstr(const char* opcode, First& first)
{
    RecordUnsupportedInstr(opcode);
    InjectTileCycles(first);
}

// Record one PTO instruction to the pipeline simulator.

template <typename T>
inline constexpr const char* CostModelTileDTypeString()
{
    using TileType = std::remove_cvref_t<T>;
    if constexpr (requires { typename TileType::DType; }) {
        using TileDType = typename TileType::DType;
        // Preserve wide integer types on the A5 string-based estimator. The
        // legacy TileTraits fallback otherwise labels these operands as fp16.
        if constexpr ((std::is_same_v<TileDType, int64_t> || std::is_same_v<TileDType, uint64_t>) && requires {
                          requires TileType::Loc == ::pto::TileType::Vec;
                      }) {
            const uint32_t npuArch = perf_sim::GetCostModelCtx().npu_arch;
            if (npuArch == perf_sim::kAscend950Arch || npuArch == perf_sim::kAscend950UrmaArch) {
                return std::is_signed_v<TileDType> ? "int64" : "uint64";
            }
        }
        // Some host compilers alias bfloat16_t to half. In that configuration
        // the alias cannot identify BF16 and must not relabel every FP16 tile.
        if constexpr (std::is_same_v<TileDType, bfloat16_t> && !std::is_same_v<bfloat16_t, half>) {
            const uint32_t npuArch = perf_sim::GetCostModelCtx().npu_arch;
            if (npuArch == perf_sim::kAscend950Arch || npuArch == perf_sim::kAscend950UrmaArch) {
                return "bf16";
            }
        }
    }
    return perf_sim::TileTraits<TileType>::dtype_str();
}

// Helper: try to extract dimensions + dtype from a single tile; returns true if successful.
template <typename T>
inline bool TryTileInfo(int& rows, int& cols, std::string& dtype, T&& tile)
{
    if constexpr (requires {
                      tile.GetValidRow();
                      tile.GetValidCol();
                  }) {
        rows = static_cast<int>(tile.GetValidRow());
        cols = static_cast<int>(tile.GetValidCol());
        dtype = CostModelTileDTypeString<T>();
        return true;
    } else if constexpr (requires {
                             tile.Rows;
                             tile.Cols;
                         }) {
        rows = tile.Rows;
        cols = tile.Cols;
        dtype = CostModelTileDTypeString<T>();
        return true;
    }
    return false;
}

struct CostModelTileInfo {
    int physical_rows = 0;
    int physical_cols = 0;
    int valid_rows = 0;
    int valid_cols = 0;
    std::string dtype;
    bool static_full_cols = false;
    lightweight::A5ShapePathHint a5_shape_path = lightweight::A5ShapePathHint::Auto;
};

template <typename T>
inline bool TryCostModelTileInfo(CostModelTileInfo& info, T&& tile)
{
    using Tile = std::remove_cvref_t<T>;
    if constexpr (requires {
                      typename Tile::DType;
                      Tile::Rows;
                      Tile::Cols;
                      tile.GetValidRow();
                      tile.GetValidCol();
                  }) {
        info.physical_rows = static_cast<int>(Tile::Rows);
        info.physical_cols = static_cast<int>(Tile::Cols);
        info.valid_rows = static_cast<int>(tile.GetValidRow());
        info.valid_cols = static_cast<int>(tile.GetValidCol());
        info.dtype = CostModelTileDTypeString<T>();
        if constexpr (requires { Tile::ValidCol; }) {
            info.static_full_cols = Tile::ValidCol == Tile::Cols;
            constexpr bool kUsesOneDimensionalVfPath = Tile::Rows == 1 || Tile::ValidCol == Tile::Cols;
            info.a5_shape_path =
                kUsesOneDimensionalVfPath ? lightweight::A5ShapePathHint::Path1D : lightweight::A5ShapePathHint::Path2D;
        }
        return true;
    }
    return false;
}

template <typename T>
inline void ExtractFirstCostModelTileInfo(CostModelTileInfo& info, T&& tile)
{
    TryCostModelTileInfo(info, std::forward<T>(tile));
}

template <typename T, typename T2, typename... Rest>
inline void ExtractFirstCostModelTileInfo(CostModelTileInfo& info, T&& first, T2&& second, Rest&&... rest)
{
    if (!TryCostModelTileInfo(info, std::forward<T>(first))) {
        ExtractFirstCostModelTileInfo(info, std::forward<T2>(second), std::forward<Rest>(rest)...);
    }
}

inline bool UsesSourceWorkShape(std::string_view opcode)
{
    return opcode == "TROWSUM" || opcode == "TROWMAX" || opcode == "TROWMIN" || opcode == "TROWPROD" ||
           opcode == "TROWARGMAX" || opcode == "TROWARGMIN" || opcode == "TCOLSUM" || opcode == "TCOLMAX" ||
           opcode == "TCOLMIN" || opcode == "TCOLPROD" || opcode == "TCOLARGMAX" || opcode == "TCOLARGMIN" ||
           opcode == "TSORT32";
}

inline bool IsIndexReductionOpcode(std::string_view opcode)
{
    return opcode == "TROWARGMAX" || opcode == "TROWARGMIN" || opcode == "TCOLARGMAX" || opcode == "TCOLARGMIN";
}

struct A5SequenceFitTag {
    std::string_view key;
};

template <typename D, typename S>
inline lightweight::TransposeGeometry TransposeFitGeometry(const D& dst, const S& src)
{
    lightweight::TransposeGeometry geometry;
    // Convolution Tiles have a separate implementation and must not be treated
    // as ordinary two-dimensional transposes.
    if constexpr (!is_conv_tile_v<D> && !is_conv_tile_v<S> && requires {
                      D::RowStride;
                      S::RowStride;
                  }) {
        geometry = {
            D::Loc == TileType::Vec && S::Loc == TileType::Vec && D::isRowMajor && S::isRowMajor &&
                std::is_same_v<typename D::DType, typename S::DType>,
            S::Rows,
            S::Cols,
            src.GetValidRow(),
            src.GetValidCol(),
            S::RowStride,
            D::Rows,
            D::Cols,
            dst.GetValidRow(),
            dst.GetValidCol(),
            D::RowStride};
    }
    return geometry;
}

inline bool IsA5SequenceFit()
{
    const auto arch = perf_sim::GetCostModelCtx().npu_arch;
    return arch == perf_sim::kAscend950Arch || arch == perf_sim::kAscend950UrmaArch;
}

template <typename T>
inline lightweight::DType MatrixFitDType()
{
    using D = typename T::DType;
    using lightweight::DType;
    static_assert(
        std::is_same_v<D, half> || std::is_same_v<D, bfloat16_t> || std::is_same_v<D, float> ||
            std::is_same_v<D, int8_t> || std::is_same_v<D, int32_t> || std::is_same_v<D, float8_e4m3_t> ||
            std::is_same_v<D, float8_e5m2_t> || std::is_same_v<D, hifloat8_t> || std::is_same_v<D, float4_e1m2x2_t> ||
            std::is_same_v<D, float4_e2m1x2_t>,
        "Unsupported matrix costmodel operand dtype");
    if constexpr (std::is_same_v<D, float8_e4m3_t>)
        return DType::Float8E4M3;
    if constexpr (std::is_same_v<D, float8_e5m2_t>)
        return DType::Float8E5M2;
    if constexpr (std::is_same_v<D, hifloat8_t>)
        return DType::HFloat8;
    if constexpr (std::is_same_v<D, float4_e1m2x2_t>)
        return DType::Float4E1M2;
    if constexpr (std::is_same_v<D, float4_e2m1x2_t>)
        return DType::Float4E2M1;
    return perf_sim::MapDType(CostModelTileDTypeString<T>());
}

template <typename C, typename A, typename B>
inline perf_sim::MatrixFitGeometry MatrixFitShape(const C&, const A& left, const B& right, bool gemv, bool mx = false)
{
    // Ordinary GEMV reads K from B; MX GEMV reads K from A, as on device.
    return {
        true,
        gemv ? 1 : left.GetValidRow(),
        gemv && !mx ? right.GetValidRow() : left.GetValidCol(),
        right.GetValidCol(),
        MatrixFitDType<A>(),
        MatrixFitDType<B>(),
        MatrixFitDType<C>()};
}

template <typename A, typename B>
inline constexpr bool kLegacyMadTypes =
    std::is_same_v<typename A::DType, typename B::DType> &&
    (std::is_same_v<typename A::DType, half> || std::is_same_v<typename A::DType, float> ||
     std::is_same_v<typename A::DType, bfloat16_t> || std::is_same_v<typename A::DType, int8_t>);

template <typename D, typename S>
inline bool HasSameDenseGeometry(const D& dst, const S& src)
{
    return D::Loc == TileType::Vec && S::Loc == TileType::Vec && D::isRowMajor && S::isRowMajor && D::Rows == S::Rows &&
           D::Cols == S::Cols && dst.GetValidRow() == D::Rows && dst.GetValidCol() == D::Cols &&
           src.GetValidRow() == S::Rows && src.GetValidCol() == S::Cols;
}

template <typename D, typename... S>
inline A5SequenceFitTag DenseSequenceTag(const D& dst, const S&... src)
{
    const bool types = (std::is_same_v<typename D::DType, typename S::DType> && ...);
    return {
        types && HasSameDenseGeometry(dst, dst) && (HasSameDenseGeometry(dst, src) && ...) ? "dense" : "unsupported"};
}

template <typename D, typename S0, typename S1, typename I, typename I0, typename I1>
inline A5SequenceFitTag PartialArgSequenceTag(
    const D& dst, const S0& s0, const S1& s1, const I& idx, const I0& idx0, const I1& idx1)
{
    const bool signedIndices = std::is_same_v<typename I::DType, int32_t> &&
                               std::is_same_v<typename I0::DType, int32_t> &&
                               std::is_same_v<typename I1::DType, int32_t>;
    const bool unsignedIndices = std::is_same_v<typename I::DType, uint32_t> &&
                                 std::is_same_v<typename I0::DType, uint32_t> &&
                                 std::is_same_v<typename I1::DType, uint32_t>;
    return {
        (signedIndices || unsignedIndices) && DenseSequenceTag(dst, s0, s1).key == "dense" &&
                HasSameDenseGeometry(dst, idx) && HasSameDenseGeometry(dst, idx0) && HasSameDenseGeometry(dst, idx1) ?
            "dense_index32" :
            "unsupported"};
}

template <HistByte Byte, typename D, typename S, typename I>
inline constexpr bool SupportsA5MultiByteHistogram()
{
    constexpr int64_t kByteBins = 256;
    constexpr int64_t kShortFilterRows = 32;
    constexpr int kShortPasses = 2;
    constexpr int kWordPasses = 4;
    constexpr bool isU16 = std::is_same_v<typename S::DType, uint16_t>;
    constexpr bool isU32 = std::is_same_v<typename S::DType, uint32_t>;
    constexpr int pass = static_cast<int>(Byte);
    constexpr bool validFilter = isU16 ? (!I::isRowMajor && I::Rows == kShortFilterRows && I::Cols == 1) :
                                         (I::isRowMajor && I::Rows == (pass < 3 ? 3 - pass : 1) && I::Cols == S::Cols);
    return validFilter && (isU16 || isU32) && pass >= 0 && pass < (isU16 ? kShortPasses : kWordPasses) &&
           std::is_same_v<typename D::DType, uint32_t> && std::is_same_v<typename I::DType, uint8_t> &&
           D::Loc == TileType::Vec && S::Loc == TileType::Vec && I::Loc == TileType::Vec && D::isRowMajor &&
           S::isRowMajor && D::RowStride == D::Cols && S::RowStride == S::Cols && D::Rows == S::Rows &&
           D::Cols == kByteBins;
}

template <HistByte Byte, typename D, typename S, typename I>
inline A5SequenceFitTag HistogramFitTag(const D& dst, const S& src, const I&)
{
    constexpr int64_t kByteBins = 256;
    constexpr int64_t kSourceElementsPerLoad = 256;
    const auto rows = src.GetValidRow();
    const auto cols = src.GetValidCol();
    const bool legacy =
        Byte == HistByte::BYTE_3 && std::is_same_v<typename S::DType, uint32_t> &&
        std::is_same_v<typename D::DType, uint32_t> && std::is_same_v<typename I::DType, uint8_t> &&
        D::Loc == TileType::Vec && S::Loc == TileType::Vec && I::Loc == TileType::Vec && D::isRowMajor &&
        S::isRowMajor && D::RowStride == D::Cols && S::RowStride == S::Cols && D::Rows == S::Rows &&
        D::Cols == kByteBins && rows == S::Rows && dst.GetValidRow() == D::Rows && dst.GetValidCol() == kByteBins &&
        cols > 0 && S::Cols == ((cols + kSourceElementsPerLoad - 1) / kSourceElementsPerLoad) * kSourceElementsPerLoad;
    if (legacy) {
        return {"u32_byte3_padded256"};
    }
    if constexpr (SupportsA5MultiByteHistogram<Byte, D, S, I>()) {
        if (rows >= 1 && cols >= 1 && dst.GetValidRow() == rows && dst.GetValidCol() == kByteBins) {
            constexpr const char* kPassTags[] = {"hist_byte0", "hist_byte1", "hist_byte2", "hist_byte3"};
            return {kPassTags[static_cast<int>(Byte)]};
        }
    }
    return {"unsupported"};
}

template <auto Quant, typename D, typename S, typename P>
inline A5SequenceFitTag QuantFitTag(const D& dst, const S& src, const P& scale, const P* offset)
{
    constexpr int64_t kScaleBlockElements = 32 / sizeof(float);
    const bool asymmetric = Quant == QuantType::INT8_ASYM;
    const bool types = std::is_same_v<typename S::DType, float> && std::is_same_v<typename P::DType, float> &&
                       ((Quant == QuantType::INT8_SYM && std::is_same_v<typename D::DType, int8_t>) ||
                        (asymmetric && std::is_same_v<typename D::DType, uint8_t>));
    const auto parameterGeometry = [&](const P& value) {
        return P::Loc == TileType::Vec && P::isRowMajor && P::RowStride == P::Cols && P::Rows == 1 &&
               P::Cols == ((S::Rows + kScaleBlockElements - 1) / kScaleBlockElements) * kScaleBlockElements &&
               value.GetValidRow() == P::Rows && value.GetValidCol() == P::Cols;
    };
    const bool supported = types && HasSameDenseGeometry(dst, src) && D::RowStride == D::Cols &&
                           S::RowStride == S::Cols && parameterGeometry(scale) &&
                           (!asymmetric || (offset && parameterGeometry(*offset)));
    return {supported ? (asymmetric ? "dense_fp32_int8_asym" : "dense_fp32_int8_sym") : "unsupported"};
}

// Shadow only the explicit B-bank configuration needed by the calibrated
// manual image path. Configuration execution has a separately calibrated domain.
inline auto& ImageManualFitState() { return perf_sim::GetCostModelCtx().imageManual; }

inline constexpr int kImageConfigFmapWidth = 0;
inline constexpr int kImageConfigDstStride = 1;
inline constexpr int kImageConfigPadValue = 2;
inline constexpr int kImagePaddingSides = 4;
inline constexpr int kImageCalibratedRepeatMode = 0;

template <typename S>
inline bool HasManualImageConfigLayout(const S& src)
{
    constexpr int kNc1hwc0Dimensions = GlobalTensorDim::TOTAL_DIM;
    // NC1HWC0 dimensions are N, C1, H, W and C0 in that order.
    constexpr int kCalibratedChannelBlocks = 2;
    constexpr int kCalibratedImageWidth = 16;
    constexpr int kChannelsPerBlock = 16;
    return std::is_same_v<typename S::DType, half> && S::Loc == TileType::Mat && S::layout == Layout::NC1HWC0 &&
           S::totalDimCount == kNc1hwc0Dimensions && src.GetShape(GlobalTensorDim::DIM_0) == 1 &&
           src.GetShape(GlobalTensorDim::DIM_1) == kCalibratedChannelBlocks &&
           src.GetShape(GlobalTensorDim::DIM_2) == 1 && src.GetShape(GlobalTensorDim::DIM_3) == kCalibratedImageWidth &&
           src.GetShape(GlobalTensorDim::DIM_4) == kChannelsPerBlock;
}

template <typename S>
inline bool HasManualImageConfigKernel(const S& src)
{
    constexpr int kCalibratedChannels = 32;
    return src.GetFmapH() == 1 && src.GetFilterH() == 1 && src.GetFilterW() == 1 && src.GetStrideH() == 1 &&
           src.GetStrideW() == 1 && src.GetDilationH() == 1 && src.GetDilationW() == 1 &&
           src.GetChannelSize() == kCalibratedChannels && !src.GetTranspose() && src.GetRepeatTime() == 1 &&
           src.GetRepeatMode() == kImageCalibratedRepeatMode && src.GetRepeatStride() == 0 &&
           src.GetDstMposition() == 0;
}

template <int Kind, auto Mode, typename S>
inline A5SequenceFitTag ImageConfigFitTag(const S& src)
{
    constexpr int kMinFmapWidth = 8;
    constexpr int kMaxFmapWidth = 65;
    constexpr int kDefaultFmapWidth = 16;
    constexpr int kMinDstStride = 1;
    constexpr int kMaxDstStride = 10;
    constexpr int kMinPadValue = 0;
    constexpr int kMaxPadValue = 9;
    bool supported = (Mode == SetFmatrixMode::FMATRIX_A_MANUAL || Mode == SetFmatrixMode::FMATRIX_B_MANUAL) &&
                     HasManualImageConfigLayout(src) && HasManualImageConfigKernel(src);
    for (int i = 0; i < S::totalDimCount; ++i) {
        supported = supported && src.GetShape(i) == src.GetValidShape(i);
    }
    for (int i = 0; i < kImagePaddingSides; ++i) {
        supported = supported && src.GetPadList(i) == 0;
    }
    const float pad = static_cast<float>(src.GetPadValue());
    supported =
        supported &&
        (Kind == kImageConfigFmapWidth ? src.GetFmapW() >= kMinFmapWidth && src.GetFmapW() <= kMaxFmapWidth :
                                         src.GetFmapW() == kDefaultFmapWidth) &&
        (Kind == kImageConfigDstStride ? src.GetDstStride() >= kMinDstStride && src.GetDstStride() <= kMaxDstStride :
                                         src.GetDstStride() == kMinDstStride) &&
        (Kind == kImageConfigPadValue ? pad >= kMinPadValue && pad <= kMaxPadValue && pad == static_cast<int>(pad) :
                                        pad == kMinPadValue);
    return {supported ? "image_config_manual_half" : "unsupported_image_config"};
}

template <auto Mode, typename D, typename S>
inline A5SequenceFitTag ImageFitTag(const D& dst, const S& src, uint16_t posM, uint16_t posK)
{
    constexpr int kImageMinDimension = 16;
    constexpr int kImageMaxRows = 96;
    constexpr int kImageMaxCols = 128;
    constexpr int kImageDimensionAlignment = 16;
    constexpr int kChannelsPerBlock = 16;
    const auto& state = ImageManualFitState();
    const auto rows = dst.GetValidRow();
    const auto cols = dst.GetValidCol();
    bool supported =
        Mode == SetFmatrixMode::FMATRIX_B_MANUAL && std::is_same_v<typename D::DType, half> &&
        std::is_same_v<typename S::DType, half> && D::Loc == TileType::Left && !D::isRowMajor &&
        D::SFractal == SLayout::RowMajor && D::SFractalSize == TileConfig::fractalABSize &&
        D::Compact == CompactMode::Null && D::Rows == rows && D::Cols == cols && rows >= kImageMinDimension &&
        rows <= kImageMaxRows && rows % kImageDimensionAlignment == 0 && cols >= kImageMinDimension &&
        cols <= kImageMaxCols && cols % kImageDimensionAlignment == 0 && S::Loc == TileType::Mat &&
        S::layout == Layout::NC1HWC0 && S::totalDimCount == GlobalTensorDim::TOTAL_DIM &&
        src.GetShape(GlobalTensorDim::DIM_0) == 1 && src.GetShape(GlobalTensorDim::DIM_1) == cols / kChannelsPerBlock &&
        src.GetShape(GlobalTensorDim::DIM_2) == 1 && src.GetShape(GlobalTensorDim::DIM_3) == rows &&
        src.GetShape(GlobalTensorDim::DIM_4) == kChannelsPerBlock && src.GetFilterH() == 1 && src.GetFilterW() == 1 &&
        src.GetStrideH() == 1 && src.GetStrideW() == 1 && src.GetDilationH() == 1 && src.GetDilationW() == 1 &&
        !src.GetTranspose() && src.GetChannelSize() == cols && posM == 0 && posK == 0 && state.fmapH == 1 &&
        state.fmapW == rows && state.zeroPadding && state.zeroPadValue && state.repeatOne &&
        state.dstStride == rows / kImageDimensionAlignment;
    for (int i = 0; i < S::totalDimCount; ++i) {
        supported = supported && src.GetValidShape(i) == src.GetShape(i);
    }
    return {supported ? "image_left_manual_1x1" : "unsupported_image"};
}

template <typename S>
inline bool IsDenseUnpaddedConvKernel(const S& src, int64_t rows, int64_t cols, int64_t c0)
{
    constexpr int64_t kFractalRows = 16;
    constexpr int kPadListCount = 4;
    bool dense = src.GetShape(GlobalTensorDim::DIM_0) == 1 && src.GetShape(GlobalTensorDim::DIM_1) * c0 == cols &&
                 src.GetShape(GlobalTensorDim::DIM_2) == 1 && src.GetShape(GlobalTensorDim::DIM_3) == rows &&
                 src.GetShape(GlobalTensorDim::DIM_4) == c0 && src.GetFilterH() == 1 && src.GetFilterW() == 1 &&
                 src.GetStrideH() == 1 && src.GetStrideW() == 1 && src.GetDilationH() == 1 && src.GetDilationW() == 1 &&
                 !src.GetTranspose() && src.GetRepeatTime() == 1 &&
                 src.GetDstStride() == (rows + kFractalRows - 1) / kFractalRows;
    for (int i = 0; i < S::totalDimCount; ++i) {
        dense = dense && src.GetShape(i) == src.GetValidShape(i);
    }
    for (int i = 0; i < kPadListCount; ++i) {
        dense = dense && src.GetPadList(i) == 0;
    }
    return dense;
}

template <auto Mode, typename D, typename S>
inline A5SequenceFitTag CompactImageFitTag(const D& dst, const S& src, uint16_t posM, uint16_t posK)
{
    if constexpr (
        D::Loc == TileType::Left && D::Compact == CompactMode::Normal && S::Loc == TileType::Mat &&
        S::layout == Layout::NC1HWC0 && S::totalDimCount == GlobalTensorDim::TOTAL_DIM &&
        std::is_same_v<typename D::DType, typename S::DType>) {
        constexpr int64_t kBlockBytes = 32;
        constexpr int64_t c0 = kBlockBytes / static_cast<int64_t>(sizeof(typename D::DType));
        const int64_t rows = dst.GetValidRow();
        const int64_t cols = dst.GetValidCol();
        if (posM == 0 && posK == 0 && rows > 0 && cols > 0 && cols % c0 == 0 &&
            IsDenseUnpaddedConvKernel(src, rows, cols, c0)) {
            constexpr bool automatic = Mode == SetFmatrixMode::FMATRIX_A_AUTO || Mode == SetFmatrixMode::FMATRIX_B_AUTO;
            return {automatic ? "nc1hwc0_auto" : "nc1hwc0_manual"};
        }
    }
    (void)dst;
    (void)src;
    (void)posM;
    (void)posK;
    return {"unsupported_image"};
}

template <AtomicType Atomic, ReluPreMode Relu, typename G, typename S, typename F>
inline A5SequenceFitTag FpStoreFitTag(G& dst, const S& src, const F& fp)
{
    constexpr int64_t kRowAlignment = 16;
    const int64_t rows = src.GetValidRow();
    constexpr int64_t cols = S::Cols;
    // TileAcc and the explicit Acc tile using the default fractal size
    // generate identical non-compact ND stores on A5.
    const bool supported =
        Atomic == AtomicType::AtomicNone && Relu == ReluPreMode::NoRelu && std::is_same_v<typename G::RawDType, half> &&
        G::layout == Layout::ND && S::Loc == TileType::Acc &&
        (std::is_same_v<typename S::DType, float> || std::is_same_v<typename S::DType, int32_t>) && !S::isRowMajor &&
        S::SFractal == SLayout::RowMajor &&
        (S::SFractalSize == TileConfig::fractalCSize || S::SFractalSize == TileConfig::fractalABSize) &&
        S::Compact == CompactMode::Null && S::Rows == ((rows + kRowAlignment - 1) / kRowAlignment) * kRowAlignment &&
        src.GetValidCol() == cols && F::Loc == TileType::Scaling && std::is_same_v<typename F::DType, uint64_t> &&
        F::isRowMajor && F::SFractal == SLayout::NoneBox && F::Rows == 1 && F::Cols == cols && F::RowStride == cols &&
        fp.GetValidRow() == 1 && fp.GetValidCol() == cols && dst.GetShape(0) == 1 && dst.GetShape(1) == 1 &&
        dst.GetShape(2) == 1 && dst.GetShape(3) == rows && dst.GetShape(4) == cols && dst.GetStride(4) == 1 &&
        dst.GetStride(3) == cols && dst.GetStride(2) == rows * cols && dst.GetStride(1) == rows * cols &&
        dst.GetStride(0) == rows * cols;
    return {supported ? "fp_acc_gm_f16" : "unsupported_fp_store"};
}

template <bool Insert, auto Relu, typename D, typename S, typename F>
inline A5SequenceFitTag FpSliceFitTag(const D& dst, const S& src, const F& fp, uint16_t row, uint16_t col)
{
    constexpr int kSliceColOffset = 64;
    constexpr int kSourceRowAlignment = 16;
    constexpr int kDestinationExtraRows = 1;
    constexpr int kDestinationExtraCols = 96;
    constexpr int kMinMeasuredRows = 16;
    constexpr int kMaxMeasuredRows = 64;
    constexpr int kMeasuredRowAlignment = 8;
    constexpr int kMinMeasuredCols = 32;
    constexpr int kMaxMeasuredCols = 256;
    constexpr int kMeasuredColAlignment = 16;
    const int64_t rows = src.GetValidRow();
    const int64_t cols = src.GetValidCol() - (Insert ? 0 : kSliceColOffset);
    const bool supported =
        std::is_same_v<typename S::DType, float> && std::is_same_v<typename D::DType, half> &&
        std::is_same_v<typename F::DType, uint64_t> && S::Loc == TileType::Acc && D::Loc == TileType::Vec &&
        F::Loc == TileType::Scaling && !S::isRowMajor && S::SFractal == SLayout::RowMajor &&
        S::SFractalSize == TileConfig::fractalCSize && S::Compact == CompactMode::Null && D::isRowMajor &&
        D::SFractal == SLayout::NoneBox && D::RowStride == D::Cols && F::isRowMajor &&
        F::SFractal == SLayout::NoneBox && F::Rows == 1 && F::Cols == S::Cols && fp.GetValidRow() == 1 &&
        fp.GetValidCol() == src.GetValidCol() &&
        S::Rows == ((rows + (kSourceRowAlignment - 1)) / kSourceRowAlignment) * kSourceRowAlignment &&
        S::Cols == src.GetValidCol() && D::Rows == rows + kDestinationExtraRows &&
        D::Cols == cols + kDestinationExtraCols && dst.GetValidRow() == (Insert ? D::Rows : rows) &&
        dst.GetValidCol() == (Insert ? D::Cols : cols) && rows >= kMinMeasuredRows && rows <= kMaxMeasuredRows &&
        rows % kMeasuredRowAlignment == 0 && cols >= kMinMeasuredCols && cols <= kMaxMeasuredCols &&
        cols % kMeasuredColAlignment == 0 && row == 0 && col == kSliceColOffset && Relu == ReluPreMode::NormalRelu;
    // Only the measured Acc-to-Vec vector-quantization path; never a Vec slice or Acc-to-Mat copy.
    return {supported ? "fp_acc_vec_offset64_relu" : "unsupported_fp_slice"};
}

template <typename Small, typename Large>
inline A5SequenceFitTag SliceFitTag(const Small& small, const Large& large, uint16_t row, uint16_t col)
{
    // ConvTile describes multidimensional convolution storage, not a Vec slice.
    if constexpr (is_conv_tile_v<Small> || is_conv_tile_v<Large>) {
        return {"unsupported"};
    } else {
        constexpr int64_t kMeasuredOffsetBytes = 32;
        constexpr int64_t kMeasuredOffsetRows = 1;
        // A static ValidCol selects a DMA or single-chunk specialization instead
        // of the dynamic-column VF used to collect these curves.
        const bool supported =
            Small::ValidCol == DYNAMIC && Large::ValidCol == DYNAMIC && Small::Loc == TileType::Vec &&
            Large::Loc == TileType::Vec && Small::isRowMajor && Large::isRowMajor && Small::RowStride == Small::Cols &&
            Large::RowStride == Large::Cols && std::is_same_v<typename Small::DType, typename Large::DType> &&
            row == kMeasuredOffsetRows && col * sizeof(typename Small::DType) == kMeasuredOffsetBytes &&
            Large::Rows == Small::Rows + row && Large::Cols == Small::Cols + col &&
            small.GetValidRow() == Small::Rows && small.GetValidCol() == Small::Cols &&
            large.GetValidRow() == Large::Rows && large.GetValidCol() == Large::Cols;
        return {supported ? "dynamic_slice_offset1_32B" : "unsupported"};
    }
}

inline constexpr uint16_t kPhiloxReducedRounds = 7;
inline constexpr uint16_t kPhiloxDefaultRounds = 10;

template <uint16_t Rounds, typename D>
inline A5SequenceFitTag RandomFitTag(const D& dst)
{
    if (!HasSameDenseGeometry(dst, dst)) {
        return {"unsupported"};
    }
    return {Rounds == kPhiloxReducedRounds ? "dense_rounds7" : "dense_rounds10"};
}

template <typename D, typename S>
inline A5SequenceFitTag InplacePaddingTag(const D& dst, const S& src)
{
    constexpr int64_t kMeasuredSuffixBytes = 32;
    const bool supported = D::Loc == TileType::Vec && S::Loc == TileType::Vec && D::isRowMajor && S::isRowMajor &&
                           D::RowStride == D::Cols && S::RowStride == S::Cols && D::Rows == S::Rows &&
                           D::Cols == S::Cols && std::is_same_v<typename D::DType, typename S::DType> &&
                           D::PadVal == PadValue::Zero && dst.GetValidRow() == src.GetValidRow() &&
                           dst.GetValidCol() == src.GetValidCol() &&
                           (D::Cols - src.GetValidCol()) * sizeof(typename S::DType) == kMeasuredSuffixBytes;
    return {supported ? "suffix32B_no_bottom" : "unsupported"};
}

template <typename T>
inline constexpr bool IsObservableVecGeometry = requires {
    T::Loc;
    T::Rows;
    T::Cols;
    T::RowStride;
    T::isRowMajor;
    T::SFractal;
};

template <typename T>
inline lightweight::OperandGeometry ObservableOperandGeometry(const T& tile)
{
    if constexpr (IsObservableVecGeometry<T>) {
        lightweight::OperandGeometry geometry{T::Rows, T::Cols, tile.GetValidRow(), tile.GetValidCol(), T::RowStride};
        if constexpr (requires {
                          tile.HasCostModelAssignedAddress();
                          tile.GetCostModelAssignedAddress();
                      }) {
            geometry.has_address = tile.HasCostModelAssignedAddress();
            geometry.address = tile.GetCostModelAssignedAddress();
        }
        return geometry;
    }
    return {};
}

template <typename T>
inline constexpr bool IsMeasuredMetadataLayout()
{
    if constexpr (IsObservableVecGeometry<T>) {
        using D = typename T::DType;
        constexpr bool knownDtype =
            std::is_same_v<D, float> || std::is_same_v<D, half> || std::is_same_v<D, bfloat16_t> ||
            std::is_same_v<D, int8_t> || std::is_same_v<D, uint8_t> || std::is_same_v<D, int16_t> ||
            std::is_same_v<D, uint16_t> || std::is_same_v<D, int32_t> || std::is_same_v<D, uint32_t>;
        return T::Loc == TileType::Vec && T::isRowMajor && T::SFractal == SLayout::NoneBox && T::RowStride == T::Cols &&
               knownDtype;
    }
    return false;
}

template <typename T>
inline constexpr bool IsWarmVecTransferLayout()
{
    if constexpr (IsObservableVecGeometry<T>) {
        using D = typename T::DType;
        constexpr bool wideInt = std::is_same_v<D, int64_t> || std::is_same_v<D, uint64_t>;
        return IsMeasuredMetadataLayout<T>() || (wideInt && T::Loc == TileType::Vec && T::isRowMajor &&
                                                 T::SFractal == SLayout::NoneBox && T::RowStride == T::Cols);
    }
    return false;
}

template <typename T>
inline constexpr bool HasRuntimeMetadataShape()
{
    if constexpr (requires {
                      T::ValidRow;
                      T::ValidCol;
                  })
        return T::ValidRow == -1 && T::ValidCol == -1;
    return false;
}

template <typename D, typename A, typename B>
inline lightweight::MetadataGeometry PartialGeometryTag(const D& dst, const A& src0, const B& src1)
{
    lightweight::MetadataGeometry g;
    g.kind = lightweight::MetadataGeometry::Kind::Partial;
    g.runtime_valid_shape =
        HasRuntimeMetadataShape<D>() && HasRuntimeMetadataShape<A>() && HasRuntimeMetadataShape<B>();
    g.supported_layout = IsMeasuredMetadataLayout<D>() && IsMeasuredMetadataLayout<A>() &&
                         IsMeasuredMetadataLayout<B>() && std::is_same_v<typename D::DType, typename A::DType> &&
                         std::is_same_v<typename D::DType, typename B::DType>;
    g.dst = ObservableOperandGeometry(dst);
    g.src0 = ObservableOperandGeometry(src0);
    g.src1 = ObservableOperandGeometry(src1);
    return g;
}

template <lightweight::DefaultInputProfile Profile, typename D, typename S, typename I>
inline lightweight::DefaultInputGeometry DefaultIndexedGeometryTag(const D& dst, const S& src, const I& index)
{
    lightweight::DefaultInputGeometry g;
    g.present = true;
    g.profile = Profile;
    g.dst = ObservableOperandGeometry(dst);
    g.src = ObservableOperandGeometry(src);
    g.index = ObservableOperandGeometry(index);
    g.index_dtype = perf_sim::MapDType(CostModelTileDTypeString<I>());
    g.supported_layout = IsMeasuredMetadataLayout<D>() && IsMeasuredMetadataLayout<S>() &&
                         IsMeasuredMetadataLayout<I>() && std::is_same_v<typename D::DType, typename S::DType> &&
                         (std::is_same_v<typename I::DType, int16_t> || std::is_same_v<typename I::DType, uint16_t> ||
                          std::is_same_v<typename I::DType, int32_t> || std::is_same_v<typename I::DType, uint32_t>);
    g.runtime_valid_shape =
        HasRuntimeMetadataShape<D>() && HasRuntimeMetadataShape<S>() && HasRuntimeMetadataShape<I>();
    return g;
}

template <TLoadL2Hint Hint, bool AllowWide = false, typename D, typename G>
inline lightweight::DefaultInputGeometry DefaultLoadGeometryTag(const D& dst, G& src)
{
    lightweight::DefaultInputGeometry g;
    g.present = true;
    g.profile = lightweight::DefaultInputProfile::WarmSameAddressApproximate;
    g.dst = ObservableOperandGeometry(dst);
    g.runtime_valid_shape = HasRuntimeMetadataShape<D>();
    if constexpr (requires {
                      G::layout;
                      typename G::RawDType;
                      src.GetShape(GlobalTensorDim::DIM_0);
                      src.GetStride(GlobalTensorDim::DIM_0);
                      src.data();
                  }) {
        constexpr bool validTile = AllowWide ? IsWarmVecTransferLayout<D>() : IsMeasuredMetadataLayout<D>();
        g.supported_layout = validTile && Hint == TLoadL2Hint::NormalFirstVictim && G::layout == Layout::ND &&
                             std::is_same_v<typename D::DType, typename G::RawDType> &&
                             src.GetShape(GlobalTensorDim::DIM_0) == 1 && src.GetShape(GlobalTensorDim::DIM_1) == 1 &&
                             src.GetShape(GlobalTensorDim::DIM_2) == 1 && src.GetStride(GlobalTensorDim::DIM_4) == 1;
        g.src.rows = g.src.valid_rows = src.GetShape(GlobalTensorDim::DIM_3);
        g.src.cols = g.src.valid_cols = src.GetShape(GlobalTensorDim::DIM_4);
        g.src.row_stride = src.GetStride(GlobalTensorDim::DIM_3);
        g.src.has_address = src.data() != nullptr;
        g.src.address = reinterpret_cast<uintptr_t>(src.data());
    }
    return g;
}

template <bool Dn, typename G>
inline bool MatchesA5ColumnLayout(G& gm, int64_t h, int64_t w, int64_t c0)
{
    constexpr int64_t kNzFractalRows = 16;
    if (gm.GetShape(GlobalTensorDim::DIM_0) != 1) {
        return false;
    }
    if constexpr (Dn) {
        return gm.GetShape(GlobalTensorDim::DIM_1) == 1 && gm.GetShape(GlobalTensorDim::DIM_2) == 1 &&
               gm.GetShape(GlobalTensorDim::DIM_3) == h && gm.GetShape(GlobalTensorDim::DIM_4) == w &&
               gm.GetStride(GlobalTensorDim::DIM_3) == 1 && gm.GetStride(GlobalTensorDim::DIM_4) == h;
    }
    return gm.GetShape(GlobalTensorDim::DIM_1) * c0 == w && gm.GetShape(GlobalTensorDim::DIM_2) * kNzFractalRows == h &&
           gm.GetShape(GlobalTensorDim::DIM_3) == kNzFractalRows && gm.GetShape(GlobalTensorDim::DIM_4) == c0 &&
           gm.GetStride(GlobalTensorDim::DIM_4) == 1 && gm.GetStride(GlobalTensorDim::DIM_3) == c0 &&
           gm.GetStride(GlobalTensorDim::DIM_2) == kNzFractalRows * c0 &&
           gm.GetStride(GlobalTensorDim::DIM_1) == h * c0;
}

template <bool Store, typename V, typename G>
inline constexpr bool IsA5WarmColumnTransfer()
{
    if constexpr (is_conv_tile_v<V> || !IsObservableVecGeometry<V> || !is_global_data_v<G>) {
        return false;
    } else if constexpr (requires { V::PadVal; }) {
        constexpr bool dn = G::layout == Layout::DN && V::SFractal == SLayout::NoneBox;
        constexpr bool nz = G::layout == Layout::NZ && V::SFractal == SLayout::RowMajor && V::SFractalSize == 512 &&
                            sizeof(typename V::DType) <= sizeof(uint32_t);
        return V::Loc == TileType::Vec && !V::isRowMajor && V::PadVal == PadValue::Null &&
               std::is_same_v<typename V::DType, typename G::RawDType> && (dn || nz);
    } else {
        return false;
    }
}

template <bool Store, typename V, typename G>
inline lightweight::DefaultInputGeometry A5WarmColumnGeometry(const V& tile, G& gm, A5SequenceFitTag& outTag)
{
    constexpr bool dn = G::layout == Layout::DN;
    constexpr bool wide = sizeof(typename V::DType) == sizeof(uint64_t);
    constexpr int64_t kBlockBytes = 32;
    constexpr int64_t c0 = kBlockBytes / static_cast<int64_t>(sizeof(typename V::DType));
    const int64_t h = tile.GetValidRow();
    const int64_t w = tile.GetValidCol();
    lightweight::DefaultInputGeometry g{};
    g.present = true;
    g.enabled = perf_sim::GetCostModelCtx().assume_default_inputs;
    g.runtime_valid_shape = HasRuntimeMetadataShape<V>();
    g.profile = lightweight::DefaultInputProfile::WarmSameAddressApproximate;
    g.dst = ObservableOperandGeometry(tile);
    g.src = {h, w, h, w, 1, gm.data() != nullptr, reinterpret_cast<uintptr_t>(gm.data())};
    g.supported_layout = h > 0 && w > 0 && MatchesA5ColumnLayout<dn>(gm, h, w, c0);
    if constexpr (Store) {
        std::swap(g.src, g.dst);
    }
    outTag.key = dn ? (wide ? "dn_warm_b64" : "dn_warm") : "nz_warm";
    return g;
}

template <typename T>
inline constexpr bool IsA5ValidStoreAtomicAddDType()
{
    return std::is_same_v<T, half> || std::is_same_v<T, float> || std::is_same_v<T, bfloat16_t> ||
           std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> || std::is_same_v<T, int32_t>;
}

template <typename T, ScatterAtomicOp Atomic>
inline constexpr bool IsA5ValidScatterAtomic()
{
    return (Atomic == ScatterAtomicOp::None) ||
           ((Atomic == ScatterAtomicOp::Add) &&
            (std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, float> ||
             std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>)) ||
           ((Atomic == ScatterAtomicOp::Max || Atomic == ScatterAtomicOp::Min) &&
            (std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, float>));
}

template <typename V, typename G>
inline constexpr bool IsA5WarmNdTransfer()
{
    if constexpr (is_conv_tile_v<V> || !IsWarmVecTransferLayout<V>() || !is_global_data_v<G>) {
        return false;
    } else {
        return G::layout == Layout::ND && std::is_same_v<typename V::DType, typename G::RawDType>;
    }
}

template <bool Store, typename V, typename G>
inline lightweight::DefaultInputGeometry A5WarmNdBaseGeometry(const V& tile, G& gm, bool validHint)
{
    bool padOk = true;
    if constexpr (requires { V::PadVal; }) {
        padOk = V::PadVal == PadValue::Null;
    }
    lightweight::DefaultInputGeometry g{};
    g.present = true;
    g.enabled = perf_sim::GetCostModelCtx().assume_default_inputs;
    g.runtime_valid_shape = HasRuntimeMetadataShape<V>();
    g.profile = lightweight::DefaultInputProfile::WarmSameAddressApproximate;
    g.dst = ObservableOperandGeometry(tile);
    g.src.rows = g.src.valid_rows = gm.GetShape(GlobalTensorDim::DIM_3);
    g.src.cols = g.src.valid_cols = gm.GetShape(GlobalTensorDim::DIM_4);
    g.src.row_stride = gm.GetStride(GlobalTensorDim::DIM_3);
    g.src.has_address = gm.data() != nullptr;
    g.src.address = reinterpret_cast<uintptr_t>(gm.data());
    g.supported_layout = padOk && validHint && gm.GetShape(GlobalTensorDim::DIM_0) == 1 &&
                         gm.GetShape(GlobalTensorDim::DIM_1) == 1 && gm.GetShape(GlobalTensorDim::DIM_2) == 1 &&
                         gm.GetStride(GlobalTensorDim::DIM_4) == 1;
    if constexpr (Store) {
        std::swap(g.src, g.dst);
    }
    return g;
}

template <TLoadL2Hint Hint, typename V, typename G>
inline lightweight::DefaultInputGeometry A5WarmNdLoadGeometry(const V& dst, G& src, A5SequenceFitTag& outTag)
{
    constexpr bool wide = sizeof(typename V::DType) == sizeof(uint64_t);
    constexpr bool normalHint = Hint == TLoadL2Hint::NormalFirstVictim || Hint == TLoadL2Hint::NormalLastVictim ||
                                Hint == TLoadL2Hint::NormalPersistent;
    constexpr bool dropHint = Hint == TLoadL2Hint::NotAllocDrop;
    outTag.key = normalHint ? (wide ? "nd_warm_load_b64" : "nd_warm_load") :
                 dropHint   ? (wide ? "nd_l2drop_load_b64" : "nd_l2drop_load") :
                              "nd_unsupported";
    return A5WarmNdBaseGeometry<false>(dst, src, normalHint || dropHint);
}

template <TStoreL2Hint Hint, AtomicType Atomic, typename V, typename G>
inline lightweight::DefaultInputGeometry A5WarmNdStoreGeometry(const V& src, G& dst, A5SequenceFitTag& outTag)
{
    constexpr bool wide = sizeof(typename V::DType) == sizeof(uint64_t);
    constexpr bool normalHint = Hint == TStoreL2Hint::NormalFirstVictim || Hint == TStoreL2Hint::NormalLastVictim ||
                                Hint == TStoreL2Hint::NormalPersistent;
    constexpr bool cleanHint = Hint == TStoreL2Hint::NotAllocClean;
    constexpr bool isAtomicNone = Atomic == AtomicType::AtomicNone;
    constexpr bool isAtomicAdd = Atomic == AtomicType::AtomicAdd;
    constexpr bool validCombo = (isAtomicNone && (normalHint || cleanHint)) ||
                                (isAtomicAdd && normalHint && IsA5ValidStoreAtomicAddDType<typename V::DType>());
    outTag.key = (isAtomicAdd && validCombo)  ? "nd_atomic_add_store" :
                 (isAtomicNone && cleanHint)  ? (wide ? "nd_l2clean_store_b64" : "nd_l2clean_store") :
                 (isAtomicNone && normalHint) ? (wide ? "nd_warm_store_b64" : "nd_warm_store") :
                                                "nd_unsupported";
    return A5WarmNdBaseGeometry<true>(src, dst, validCombo);
}

template <typename T>
inline bool MatchesMxGroupShape(const T* tile, int64_t expRows, int64_t expCols)
{
    if (tile == nullptr) {
        return false;
    }
    const int64_t r = tile->GetValidRow();
    const int64_t c = tile->GetValidCol();
    return (r == expRows && c == expCols) || (r == 1 && c >= expRows * expCols);
}

template <int GrpAxis, auto MxAlg, typename D, typename S, typename E, typename M, typename Sc>
inline A5SequenceFitTag MxQuantFitTag(const D& dst, const S& src, const E* exp, const M* max, const Sc* scaling)
{
    if constexpr (
        std::is_same_v<decltype(MxAlg), MxQuantAlg> && (GrpAxis == 0 || GrpAxis == 1) &&
        IsMeasuredMetadataLayout<S>() && D::Loc == TileType::Vec && D::isRowMajor && D::SFractal == SLayout::NoneBox &&
        E::Loc == TileType::Vec && E::isRowMajor && std::is_same_v<typename E::DType, uint8_t> &&
        M::Loc == TileType::Vec && M::isRowMajor && Sc::Loc == TileType::Vec && Sc::isRowMajor) {
        constexpr bool dn = GrpAxis == 0;
        constexpr bool fp4 = MxAlg == MxQuantAlg::NvMxFp4E2M1 || MxAlg == MxQuantAlg::OcpMxFp4E2M1;
        constexpr bool nv = MxAlg == MxQuantAlg::NvMxFp4E2M1 || MxAlg == MxQuantAlg::NvMxFp8E4M3;
        constexpr bool validSrc = std::is_same_v<typename S::DType, half> ||
                                  std::is_same_v<typename S::DType, bfloat16_t> ||
                                  (!fp4 && std::is_same_v<typename S::DType, float>);
        constexpr bool validDst =
            fp4 ? std::is_same_v<typename D::DType, float4_e2m1x2_t> :
                  (std::is_same_v<typename D::DType, float8_e4m3_t> || std::is_same_v<typename D::DType, int8_t>);
        constexpr bool validStat =
            (std::is_same_v<typename M::DType, typename S::DType> || std::is_same_v<typename M::DType, float>) &&
            (std::is_same_v<typename Sc::DType, typename S::DType> || std::is_same_v<typename Sc::DType, float>);
        if constexpr (validSrc && validDst && validStat) {
            constexpr int64_t kGroupSize = 32;
            const int64_t h = src.GetValidRow();
            const int64_t w = src.GetValidCol();
            if (h > 0 && w > 0 && (dn ? (h % kGroupSize == 0) : (w % kGroupSize == 0))) {
                const int64_t expR = dn ? h / kGroupSize : h;
                const int64_t expC = dn ? w : w / kGroupSize;
                const int64_t dstR = dst.GetValidRow();
                const int64_t dstC = dst.GetValidCol();
                const bool dstOk =
                    (dstR == h && dstC == w) || (fp4 && ((dstR == 1 && dstC >= h * w) || (dstR == h && dstC * 2 == w)));
                if (dstOk && MatchesMxGroupShape(exp, expR, expC) && MatchesMxGroupShape(max, expR, expC) &&
                    MatchesMxGroupShape(scaling, expR, expC)) {
                    constexpr const char* kTag =
                        fp4 ? (nv ? (dn ? "mx_fp4_nv_dn" : "mx_fp4_nv_nd") : (dn ? "mx_fp4_ocp_dn" : "mx_fp4_ocp_nd")) :
                              (nv ? (dn ? "mx_fp8_nv_dn" : "mx_fp8_nv_nd") : (dn ? "mx_fp8_ocp_dn" : "mx_fp8_ocp_nd"));
                    return {kTag};
                }
            }
        }
    }
    (void)dst;
    (void)src;
    (void)exp;
    (void)max;
    (void)scaling;
    return {"unsupported"};
}

template <typename D>
inline constexpr bool IsApproximateDefaultLoad()
{
    // Do not instantiate ordinary Tile metadata for convolution tiles.
    // Match only dynamic-valid RowMajor 16x16 VecTiles calibrated by the provisional model;
    // static-shape and ColMajor 16x16 tiles route to the general ND / column models.
    if constexpr (is_conv_tile_v<D>) {
        return false;
    } else {
        constexpr int kDefaultLoadTileExtent = 16;
        return IsMeasuredMetadataLayout<D>() && HasRuntimeMetadataShape<D>() && D::Rows == kDefaultLoadTileExtent &&
               D::Cols == kDefaultLoadTileExtent &&
               (std::is_same_v<typename D::DType, half> || std::is_same_v<typename D::DType, float> ||
                std::is_same_v<typename D::DType, int32_t>);
    }
}

template <bool Expand, typename D, typename S>
inline lightweight::MetadataGeometry PaddingGeometryTag(const D& dst, const S& src)
{
    lightweight::MetadataGeometry g;
    g.kind = Expand ? lightweight::MetadataGeometry::Kind::PaddingExpand : lightweight::MetadataGeometry::Kind::Padding;
    g.runtime_valid_shape = HasRuntimeMetadataShape<D>() && HasRuntimeMetadataShape<S>();
    g.supported_layout = IsMeasuredMetadataLayout<D>() && IsMeasuredMetadataLayout<S>() &&
                         std::is_same_v<typename D::DType, typename S::DType> && D::PadVal == PadValue::Zero;
    g.dst = ObservableOperandGeometry(dst);
    g.src0 = ObservableOperandGeometry(src);
    return g;
}

template <typename D, typename S, typename R>
inline lightweight::MetadataGeometry ComparisonGeometryTag(const D& dst, const S& src, const R& rhs, CmpMode mode)
{
    lightweight::MetadataGeometry g;
    g.kind = lightweight::MetadataGeometry::Kind::Comparison;
    g.runtime_valid_shape = HasRuntimeMetadataShape<D>() && HasRuntimeMetadataShape<S>();
    g.supported_layout =
        IsMeasuredMetadataLayout<D>() && IsMeasuredMetadataLayout<S>() && std::is_same_v<typename D::DType, uint8_t>;
    g.dst = ObservableOperandGeometry(dst);
    g.src0 = ObservableOperandGeometry(src);
    g.comparison_mode = static_cast<int>(mode);
    g.comparison_codegen = perf_sim::GetCostModelCtx().comparison_codegen;
    g.data_dtype = perf_sim::MapDType(CostModelTileDTypeString<S>());
    CostModelTileInfo sourceInfo;
    TryCostModelTileInfo(sourceInfo, src);
    g.source_shape_path = sourceInfo.a5_shape_path;
    if constexpr (IsObservableVecGeometry<R>) {
        g.runtime_valid_shape = g.runtime_valid_shape && HasRuntimeMetadataShape<R>();
        g.supported_layout =
            g.supported_layout && IsMeasuredMetadataLayout<R>() && std::is_same_v<typename S::DType, typename R::DType>;
        g.src1 = ObservableOperandGeometry(rhs);
    } else {
        g.scalar_rhs = true;
        if constexpr (std::is_same_v<R, bfloat16_t> && !std::is_same_v<bfloat16_t, half>) {
            constexpr int kBFloat16ToFloatShift = 16;
            const uint32_t bits = uint32_t(std::bit_cast<uint16_t>(rhs)) << kBFloat16ToFloatShift;
            g.scalar_value = double(std::bit_cast<float>(bits));
        } else
            g.scalar_value = double(rhs);
    }
    return g;
}

inline bool HasExplicitComparisonCodegen()
{
    return IsA5SequenceFit() &&
           perf_sim::GetCostModelCtx().comparison_codegen != lightweight::ComparisonCodegen::Unknown;
}

template <bool Binary = false, typename D, typename S>
inline bool UseObservableComparison(const D& dst, const S& src)
{
    // Explicit declarations must not fall back to a legacy, unidentified path,
    // including unsupported dtypes and equal-width destination layouts.
    if (HasExplicitComparisonCodegen())
        return true;
    // Preserve the established legacy equal-width mock route. The new route
    // describes actual packed uint8 output, including unknown-address rejects.
    using T = typename S::DType;
    constexpr bool measured = (std::is_same_v<T, bfloat16_t> && !std::is_same_v<bfloat16_t, half>) ||
                              std::is_same_v<T, float> || std::is_same_v<T, int32_t> ||
                              (!Binary && (std::is_same_v<T, uint32_t> || std::is_same_v<T, uint16_t> ||
                                           std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>));
    return measured && IsA5SequenceFit() && (D::Cols != S::Cols || dst.GetValidCol() != src.GetValidCol());
}

template <typename D, typename S>
inline bool PreserveLegacyScalarComparison(const D& dst, const S& src, typename S::DType scalar, CmpMode mode)
{
    if (HasExplicitComparisonCodegen())
        return false;
    using T = typename S::DType;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, int32_t> || std::is_same_v<T, uint16_t>) {
        constexpr T kLegacyUnitScalar = T(1);
        constexpr T kLegacyDoubleScalar = T(2);
        constexpr uint64_t kA5UbCapacityBytes = 256 * 1024;
        if (mode != CmpMode::EQ || (scalar != kLegacyUnitScalar && scalar != kLegacyDoubleScalar))
            return false;
        const auto d = ObservableOperandGeometry(dst);
        const auto s = ObservableOperandGeometry(src);
        // Existing mock-only EQ profiles also accept host buffers. Preserve
        // that old route when device addresses are not observable; never
        // reinterpret host pointers as UB addresses for the new fitted route.
        return !d.has_address || !s.has_address || d.address >= kA5UbCapacityBytes || s.address >= kA5UbCapacityBytes;
    }
    return false;
}

template <typename SrcType>
inline constexpr bool IsObservableScalarComparisonType()
{
    return std::is_same_v<SrcType, bfloat16_t> || std::is_same_v<SrcType, float> || std::is_same_v<SrcType, int32_t> ||
           std::is_same_v<SrcType, uint32_t> || std::is_same_v<SrcType, int16_t> || std::is_same_v<SrcType, uint16_t> ||
           std::is_same_v<SrcType, int8_t> || std::is_same_v<SrcType, uint8_t>;
}

template <typename D, typename S>
inline bool MatchesLegacyScalarComparisonFixture(const D& dst, const S& src, typename S::DType scalar, CmpMode mode)
{
    constexpr int kLegacyImmediateEqScalar = 2;
    return IsA5SequenceFit() && mode == CmpMode::EQ &&
           scalar == static_cast<typename S::DType>(kLegacyImmediateEqScalar) && src.GetValidRow() == S::Rows &&
           src.GetValidCol() == S::Cols && dst.GetValidRow() == src.GetValidRow() &&
           dst.GetValidCol() == src.GetValidCol() && D::Rows == S::Rows && D::Cols == S::Cols &&
           D::RowStride == D::Cols && S::RowStride == S::Cols;
}

template <int Direction, typename D>
inline lightweight::MetadataGeometry TriangleGeometryTag(const D& dst, int diagonal)
{
    lightweight::MetadataGeometry g;
    g.kind = lightweight::MetadataGeometry::Kind::Triangle;
    g.runtime_valid_shape = HasRuntimeMetadataShape<D>();
    g.supported_layout = IsMeasuredMetadataLayout<D>() && (Direction == 0 || Direction == 1);
    g.dst = ObservableOperandGeometry(dst);
    g.upper = Direction == 1;
    g.diagonal = diagonal;
    return g;
}

template <typename D, typename M, typename S, typename B>
inline lightweight::MetadataGeometry SelectGeometryTag(const D& dst, const M& mask, const S& src0, const B& src1)
{
    lightweight::MetadataGeometry g;
    g.kind = lightweight::MetadataGeometry::Kind::Select;
    g.runtime_valid_shape = HasRuntimeMetadataShape<D>() && HasRuntimeMetadataShape<M>() &&
                            HasRuntimeMetadataShape<S>() && HasRuntimeMetadataShape<B>();
    g.supported_layout =
        IsMeasuredMetadataLayout<D>() && IsMeasuredMetadataLayout<M>() && IsMeasuredMetadataLayout<S>() &&
        IsMeasuredMetadataLayout<B>() && std::is_same_v<typename D::DType, typename B::DType> &&
        std::is_same_v<typename D::DType, typename S::DType> && std::is_same_v<typename M::DType, uint8_t>;
    g.dst = ObservableOperandGeometry(dst);
    g.src0 = ObservableOperandGeometry(src0);
    g.src1 = ObservableOperandGeometry(src1);
    g.mask = ObservableOperandGeometry(mask);
    g.data_dtype = perf_sim::MapDType(CostModelTileDTypeString<S>());
    CostModelTileInfo sourceInfo;
    TryCostModelTileInfo(sourceInfo, src0);
    g.source_shape_path = sourceInfo.a5_shape_path;
    return g;
}

// Packed predicates use one bit per output element. Check the physical row
// capacity separately from the dtype and valid shape of the data operands.
template <typename D, typename M>
inline bool HasSelectMaskStorage(const D& dst, const M& mask)
{
    constexpr uint64_t kBitsPerByte = 8;
    constexpr uint64_t rowBits = uint64_t(M::Cols) * sizeof(typename M::DType) * kBitsPerByte;
    return IsMaskTile<M>() && IsValidRowMajorVecTile(mask) && mask.GetValidRow() == dst.GetValidRow() &&
           rowBits >= static_cast<uint64_t>(dst.GetValidCol());
}

template <typename T>
inline void UpdateLightweightEstimateOptions(perf_sim::LightweightEstimateOptions& options, T&& value)
{
    using Value = std::remove_cvref_t<T>;
    if constexpr (std::is_same_v<Value, perf_sim::MatrixFitGeometry>) {
        options.matrix = value;
    } else if constexpr (std::is_same_v<Value, lightweight::TransposeGeometry>) {
        options.transpose = value;
    } else if constexpr (std::is_same_v<Value, lightweight::MetadataGeometry>) {
        options.metadata = value;
    } else if constexpr (std::is_same_v<Value, lightweight::DefaultInputGeometry>) {
        options.default_input = value;
    } else if constexpr (std::is_same_v<Value, A5SequenceFitTag>) {
        options.a5_op_params = value.key;
    } else if constexpr (std::is_same_v<Value, RoundMode>) {
        options.round_mode = value;
    } else if constexpr (std::is_same_v<Value, MaskPattern>) {
        options.has_mask_pattern = true;
        options.mask_pattern = value;
    } else if constexpr (std::is_same_v<Value, GatherAxis>) {
        options.gather_axis = value;
    } else if constexpr (std::is_same_v<Value, ScatterAxis>) {
        options.scatter_axis = value;
    } else if constexpr (std::is_same_v<Value, SaturationMode>) {
        options.saturation_mode = value;
    } else if constexpr (std::is_same_v<Value, VFImplKind>) {
        options.vf_impl_kind = value;
        if (value == VFImplKind::VFIMPL_1D_NO_POST_UPDATE || value == VFImplKind::VFIMPL_1D_POST_UPDATE) {
            options.a5_shape_path = lightweight::A5ShapePathHint::Path1D;
        } else if (value == VFImplKind::VFIMPL_2D_NO_POST_UPDATE || value == VFImplKind::VFIMPL_2D_POST_UPDATE) {
            options.a5_shape_path = lightweight::A5ShapePathHint::Path2D;
        }
    }
}

// Recursive: try tiles in order, extract dims+dtype from first one that has them.
template <typename T>
inline void ExtractFirstTileInfo(int& rows, int& cols, std::string& dtype, T&& tile)
{
    TryTileInfo(rows, cols, dtype, std::forward<T>(tile));
}

template <typename T, typename T2, typename... Rest>
inline void ExtractFirstTileInfo(int& rows, int& cols, std::string& dtype, T&& first, T2&& second, Rest&&... rest)
{
    if (!TryTileInfo(rows, cols, dtype, std::forward<T>(first))) {
        ExtractFirstTileInfo(rows, cols, dtype, std::forward<T2>(second), std::forward<Rest>(rest)...);
    }
}

inline constexpr lightweight::TransferTileType MapTransferTileType(TileType tileType)
{
    switch (tileType) {
        case TileType::Vec:
            return lightweight::TransferTileType::VecTile;
        case TileType::Mat:
            return lightweight::TransferTileType::MatTile;
        case TileType::Acc:
            return lightweight::TransferTileType::AccTile;
        case TileType::Left:
            return lightweight::TransferTileType::LeftTile;
        case TileType::Right:
            return lightweight::TransferTileType::RightTile;
        case TileType::Bias:
            return lightweight::TransferTileType::BiasTile;
        case TileType::Scaling:
            return lightweight::TransferTileType::ScalingTile;
        default:
            return lightweight::TransferTileType::Unknown;
    }
}

template <typename T>
inline constexpr lightweight::TransferTileType CostModelTileType()
{
    using Tile = std::remove_cvref_t<T>;
    return MapTransferTileType(perf_sim::SafeGetTileLoc<Tile>());
}

template <typename First, typename... Rest>
inline lightweight::TransferTileType ResolveCostModelTransferTileType(const char* opcode)
{
    if (std::string_view(opcode) == "TLOAD") {
        return CostModelTileType<First>();
    }
    if constexpr (sizeof...(Rest) > 0) {
        if (std::string_view(opcode) == "TSTORE") {
            using Src = std::tuple_element_t<0, std::tuple<Rest...>>;
            return CostModelTileType<Src>();
        }
    }
    return lightweight::TransferTileType::Unknown;
}

// Index reductions pass (index destination, source, temporary) after the first destination.
inline constexpr size_t kIndexReductionRestOperandCount = 3;
inline constexpr size_t kIndexReductionSourcePosition = 1;

inline void ExtractRecordedWorkShape(
    perf_sim::InstrRecord& r, const char* opcode, auto&& first_tile, auto&&... rest_tiles)
{
    // Tile dimensions + dtype: try each tile argument in order, use first one with info.
    // For TSTORE(dst=GlobalData, src=TileData), this skips GlobalData and uses TileData.
    // Reduction outputs are 1 x cols and TSORT32 destinations store expanded
    // (value, index) pairs. Their work is determined by the source rows x cols,
    // so select the first source tile rather than the destination.
    if constexpr (sizeof...(rest_tiles) > 0) {
        if (UsesSourceWorkShape(opcode)) {
            if constexpr (sizeof...(rest_tiles) >= kIndexReductionRestOperandCount) {
                if (IsIndexReductionOpcode(opcode)) {
                    auto restTuple = std::forward_as_tuple(rest_tiles...);
                    TryTileInfo(r.rows, r.cols, r.dtype, std::get<kIndexReductionSourcePosition>(restTuple));
                } else {
                    ExtractFirstTileInfo(r.rows, r.cols, r.dtype, rest_tiles...);
                }
            } else {
                ExtractFirstTileInfo(r.rows, r.cols, r.dtype, rest_tiles...);
            }
        } else {
            ExtractFirstTileInfo(r.rows, r.cols, r.dtype, first_tile, rest_tiles...);
        }
    } else {
        ExtractFirstTileInfo(r.rows, r.cols, r.dtype, first_tile);
    }
}

inline void ExtractRecordedModelTileInfo(
    CostModelTileInfo& modelTileInfo, const char* opcode, auto&& first_tile, auto&&... rest_tiles)
{
    if constexpr (sizeof...(rest_tiles) > 0) {
        // Comparison destinations pack bits; their width is not the input work size.
        if (UsesSourceWorkShape(opcode) || std::string_view(opcode) == "TCMPS") {
            if constexpr (sizeof...(rest_tiles) >= kIndexReductionRestOperandCount) {
                if (IsIndexReductionOpcode(opcode)) {
                    auto restTuple = std::forward_as_tuple(rest_tiles...);
                    TryCostModelTileInfo(modelTileInfo, std::get<kIndexReductionSourcePosition>(restTuple));
                } else {
                    ExtractFirstCostModelTileInfo(modelTileInfo, rest_tiles...);
                }
            } else {
                ExtractFirstCostModelTileInfo(modelTileInfo, rest_tiles...);
            }
        } else {
            ExtractFirstCostModelTileInfo(modelTileInfo, first_tile, rest_tiles...);
        }
    } else {
        ExtractFirstCostModelTileInfo(modelTileInfo, first_tile);
    }
}

inline void UpdateIndexedInstrEstimateOptions(
    perf_sim::LightweightEstimateOptions& estimateOptions, const char* opcode, auto&&... rest_tiles)
{
    constexpr size_t kIndexedRestOperandCount = 2;
    constexpr size_t kIndexOperandPosition = 1;
    if constexpr (sizeof...(rest_tiles) >= kIndexedRestOperandCount) {
        if (std::string_view(opcode) == "TGATHER" || std::string_view(opcode) == "TSCATTER") {
            auto restTuple = std::forward_as_tuple(rest_tiles...);
            CostModelTileInfo indexTileInfo;
            if (TryCostModelTileInfo(indexTileInfo, std::get<kIndexOperandPosition>(restTuple))) {
                estimateOptions.dtype2 = perf_sim::MapDType(indexTileInfo.dtype);
                estimateOptions.has_dtype2 = true;
            }
        }
        if (std::string_view(opcode) == "TSORT32") {
            constexpr auto kSort32TemporaryOperandCount = 3;
            // Tag 3-arg vs 4-arg explicitly so A5 rejects non-32-aligned 3-arg
            // calls and routes non-32-aligned 4-arg calls to the tail-padding fit.
            estimateOptions.a5_op_params =
                sizeof...(rest_tiles) >= kSort32TemporaryOperandCount ? "with_tmp" : "no_tmp";
        }
    }
}

inline void UpdateConversionInstrEstimateOptions(
    perf_sim::LightweightEstimateOptions& estimateOptions, const char* opcode, auto&& first_tile, auto&&... rest_tiles)
{
    if (std::string_view(opcode) == "TCVT") {
        CostModelTileInfo sourceInfo;
        CostModelTileInfo destinationInfo;
        if constexpr (sizeof...(rest_tiles) > 0) {
            ExtractFirstCostModelTileInfo(sourceInfo, rest_tiles...);
        }
        TryCostModelTileInfo(destinationInfo, first_tile);
        // Match implTCVT: both operand layouts must permit the flat loop.
        // VFIMPL_1D_POST_UPDATE on padded tiles still executes a 2D loop.
        const bool flatOperands = (sourceInfo.physical_rows == 1 && destinationInfo.physical_rows == 1) ||
                                  (sourceInfo.static_full_cols && destinationInfo.static_full_cols);
        estimateOptions.a5_shape_path =
            flatOperands ? lightweight::A5ShapePathHint::Path1D : lightweight::A5ShapePathHint::Path2D;
        // Opt into dense conversion fits only with both operand geometries known.
        // Do not infer a destination stride from the source work shape.
        if constexpr (sizeof...(rest_tiles) > 0) {
            auto operands = std::forward_as_tuple(rest_tiles...);
            using D = std::remove_cvref_t<decltype(first_tile)>;
            using S = std::remove_cvref_t<decltype(std::get<0>(operands))>;
            if constexpr (requires {
                              D::Loc;
                              S::Loc;
                              D::RowStride;
                              S::RowStride;
                              D::isRowMajor;
                              S::isRowMajor;
                          }) {
                if (HasSameDenseGeometry(first_tile, std::get<0>(operands)) && D::RowStride == D::Cols &&
                    S::RowStride == S::Cols) {
                    estimateOptions.dst_rows = destinationInfo.physical_rows;
                    estimateOptions.dst_cols = destinationInfo.physical_cols;
                    estimateOptions.dst_valid_rows = destinationInfo.valid_rows;
                    estimateOptions.dst_valid_cols = destinationInfo.valid_cols;
                }
            }
        }
    }
}

inline void UpdatePatternInstrEstimateOptions(
    perf_sim::LightweightEstimateOptions& estimateOptions, auto&& first_tile, auto&&... rest_tiles)
{
    if (estimateOptions.has_mask_pattern) {
        CostModelTileInfo sourceInfo;
        CostModelTileInfo destinationInfo;
        if constexpr (sizeof...(rest_tiles) > 0) {
            ExtractFirstCostModelTileInfo(sourceInfo, rest_tiles...);
        }
        TryCostModelTileInfo(destinationInfo, first_tile);
        estimateOptions.physical_rows = sourceInfo.physical_rows;
        estimateOptions.physical_cols = sourceInfo.physical_cols;
        estimateOptions.valid_rows = sourceInfo.valid_rows;
        estimateOptions.valid_cols = sourceInfo.valid_cols;
        estimateOptions.a5_shape_path = sourceInfo.a5_shape_path;
        estimateOptions.dst_rows = destinationInfo.physical_rows;
        estimateOptions.dst_cols = destinationInfo.physical_cols;
        estimateOptions.dst_valid_rows = destinationInfo.valid_rows;
        estimateOptions.dst_valid_cols = destinationInfo.valid_cols;
    }
}

inline perf_sim::LightweightEstimateOptions BuildRecordedEstimateOptions(
    const char* opcode, auto&& first_tile, auto&&... rest_tiles)
{
    constexpr size_t kScalarCompareRestOperandCount = 3;
    constexpr size_t kScalarOperandPosition = 1;
    constexpr size_t kConcatSourceCount = 2;
    CostModelTileInfo modelTileInfo;
    ExtractRecordedModelTileInfo(modelTileInfo, opcode, first_tile, rest_tiles...);
    perf_sim::LightweightEstimateOptions estimateOptions{
        .physical_rows = modelTileInfo.physical_rows,
        .physical_cols = modelTileInfo.physical_cols,
        .valid_rows = modelTileInfo.valid_rows,
        .valid_cols = modelTileInfo.valid_cols,
        .a5_shape_path = modelTileInfo.a5_shape_path,
    };
    DowngradeMixedOperandShapePath(estimateOptions, opcode, first_tile, rest_tiles...);
    UpdateIndexedInstrEstimateOptions(estimateOptions, opcode, rest_tiles...);
    (UpdateLightweightEstimateOptions(estimateOptions, rest_tiles), ...);
    UpdateConversionInstrEstimateOptions(estimateOptions, opcode, first_tile, rest_tiles...);
    if constexpr (sizeof...(rest_tiles) == kScalarCompareRestOperandCount) {
        if (std::string_view(opcode) == "TCMPS") {
            auto sources = std::forward_as_tuple(rest_tiles...);
            CostModelTileInfo scalarTile;
            if (TryCostModelTileInfo(scalarTile, std::get<kScalarOperandPosition>(sources))) {
                // A scalar tile requires a broadcast load absent from the immediate-scalar fit.
                estimateOptions.a5_op_params = "scalar_tile";
            }
        }
    }
    if constexpr (sizeof...(rest_tiles) == kConcatSourceCount) {
        if (std::string_view(opcode) == "TCONCAT") {
            auto sources = std::forward_as_tuple(rest_tiles...);
            CostModelTileInfo source0;
            CostModelTileInfo source1;
            if (TryCostModelTileInfo(source0, std::get<0>(sources)) &&
                TryCostModelTileInfo(source1, std::get<1>(sources))) {
                estimateOptions.concat_src0_cols = source0.valid_cols;
                estimateOptions.concat_src1_cols = source1.valid_cols;
                estimateOptions.concat_dense_sources =
                    source0.physical_cols == source0.valid_cols && source1.physical_cols == source1.valid_cols &&
                    source0.physical_rows == source0.valid_rows && source1.physical_rows == source1.valid_rows &&
                    source0.valid_rows == modelTileInfo.valid_rows && source1.valid_rows == modelTileInfo.valid_rows;
            }
        }
    }
    UpdatePatternInstrEstimateOptions(estimateOptions, first_tile, rest_tiles...);
    return estimateOptions;
}

inline uint64_t ResolveRecordedInstrCycles(
    const char* opcode, const perf_sim::InstrRecord& r, const std::string& dstDtype, const std::string& srcDtype,
    int64_t innerDimension, lightweight::TransferTileType transferTileType,
    const perf_sim::LightweightEstimateOptions& estimateOptions)
{
    const uint64_t measured_cycles = GetLastPtoInstrCycles();
    uint64_t cycles = measured_cycles;
    const auto& trace = GetTrace();
    const PtoInstrRecord* currentTrace = trace.executed_pto.empty() ? nullptr : &trace.executed_pto.back();
    const uint32_t npuArch = perf_sim::GetCostModelCtx().npu_arch;
    const bool useA5Fit = npuArch == perf_sim::kAscend950Arch || npuArch == perf_sim::kAscend950UrmaArch;
    const bool emptyTrace = currentTrace == nullptr || currentTrace->cce_calls.empty();
    const bool a2a3Override =
        !useA5Fit && a2a3_fit::ShouldOverrideMeasuredCycles(opcode, estimateOptions.a5_op_params, emptyTrace);
    const auto hybridEstimate = (useA5Fit || a2a3Override) ? hybrid::CycleEstimate{} :
                                                             hybrid::EstimatePtoCycles({
                                                                 opcode,
                                                                 r.rows,
                                                                 r.cols,
                                                                 dstDtype,
                                                                 srcDtype.empty() ? r.dtype : srcDtype,
                                                                 measured_cycles,
                                                                 currentTrace,
                                                             });
    const uint64_t estimated_cycles =
        hybridEstimate ?
            0 :
            perf_sim::EstimateInstrCycles(
                opcode, r.rows, r.cols, srcDtype.empty() ? (r.dtype.empty() ? "unknown" : r.dtype.c_str()) : srcDtype,
                dstDtype.empty() ? "unknown" : dstDtype, innerDimension, transferTileType, estimateOptions);
    // A5 uses calibrated fits only: the mock trace follows the A2/A3 implementation
    // and is not an A5 hardware measurement, even when it reports nonzero cycles.
    const bool useEstimatedCycles = hybridEstimate || useA5Fit || a2a3Override || cycles == 0 ||
                                    (std::string_view(opcode) == "TROWEXPAND" && estimated_cycles > cycles) ||
                                    (std::string_view(opcode) == "TDIVS" && (r.dtype == "int16" || r.dtype == "int32"));
    if (useEstimatedCycles) {
        cycles = hybridEstimate ? hybridEstimate.cycles : estimated_cycles;
        auto& trace = ::pto::mocker::GetMutableTrace();
        if (!trace.executed_pto.empty()) {
            trace.executed_pto.back().total_cycles = cycles;
        }
    }
    return cycles;
}

inline void RecordInstr(const char* opcode, auto&& first_tile, auto&&... rest_tiles)
{
    // Look up pipeline stage from opcode name and tile types (TLOAD/TSTORE need tile routing)
    perf_sim::PipeStage stage = perf_sim::ResolvePipeStageArgs(opcode, first_tile, rest_tiles...);

    // 1. Track data dependencies (cross-pipe waits + signal event for this instr)
    auto dep = perf_sim::TileDepTracker::TrackByAddr(opcode, stage, first_tile, rest_tiles...);

    // 2. Build InstrRecord
    perf_sim::InstrRecord r;
    r.opcode = opcode;
    r.stage = stage;
    r.signal_event = dep.signal_event;
    for (int i = 0; i < dep.wait_count && i < perf_sim::InstrRecord::MAX_WAIT_EVENTS; ++i) {
        r.wait_events[i] = dep.wait_events[i];
    }
    r.wait_count = dep.wait_count;

    ExtractRecordedWorkShape(r, opcode, first_tile, rest_tiles...);
    std::string dstDtype;
    int srcCols = 0;
    std::string srcDtype;
    int dstRows = 0;
    int dstCols = 0;
    TryTileInfo(dstRows, dstCols, dstDtype, first_tile);
    int srcRows = 0;
    if constexpr (sizeof...(rest_tiles) > 0) {
        if constexpr (sizeof...(rest_tiles) >= kIndexReductionRestOperandCount) {
            if (IsIndexReductionOpcode(opcode)) {
                auto restTuple = std::forward_as_tuple(rest_tiles...);
                TryTileInfo(srcRows, srcCols, srcDtype, std::get<kIndexReductionSourcePosition>(restTuple));
            } else {
                ExtractFirstTileInfo(srcRows, srcCols, srcDtype, rest_tiles...);
            }
        } else {
            ExtractFirstTileInfo(srcRows, srcCols, srcDtype, rest_tiles...);
        }
    }
    const auto transferTileType =
        ResolveCostModelTransferTileType<decltype(first_tile), decltype(rest_tiles)...>(opcode);
    const int64_t innerDimension = std::string_view(opcode) == "TMATMUL" ? srcCols : 0;
    const auto estimateOptions = BuildRecordedEstimateOptions(opcode, first_tile, rest_tiles...);
    r.estimated_cycles =
        ResolveRecordedInstrCycles(opcode, r, dstDtype, srcDtype, innerDimension, transferTileType, estimateOptions);
    perf_sim::CvSyncRecorder::ApplyPending(opcode, r);
    perf_sim::PtoRecorder::Record(std::move(r));
}

// Scalar-stage overload for instructions with no tile arguments
// Scalar-stage ops don't register as data producers (per TileDepTracker design),
// so we skip TrackByAddr and use signal_event=-1.
inline void RecordInstr(const char* opcode)
{
    perf_sim::PipeStage stage = perf_sim::StaticPipeStageLookup(opcode);
    perf_sim::InstrRecord r;
    r.opcode = opcode;
    r.stage = stage;
    r.signal_event = -1;
    r.estimated_cycles = perf_sim::EstimateInstrCycles(opcode, 0, 0, "unknown");
    perf_sim::CvSyncRecorder::ApplyPending(opcode, r);
    perf_sim::PtoRecorder::Record(std::move(r));
}

template <typename RawT>
inline constexpr const char* RawDTypeString()
{
    if constexpr (std::is_same_v<RawT, float>)
        return "fp32";
    if constexpr (std::is_same_v<RawT, bfloat16_t> && !std::is_same_v<bfloat16_t, half>)
        return "bf16";
    if constexpr (std::is_same_v<RawT, half>)
        return "fp16";
    if constexpr (std::is_same_v<RawT, int8_t>)
        return "int8";
    if constexpr (std::is_same_v<RawT, uint8_t>)
        return "uint8";
    if constexpr (std::is_same_v<RawT, int16_t>)
        return "int16";
    if constexpr (std::is_same_v<RawT, uint16_t>)
        return "uint16";
    if constexpr (std::is_same_v<RawT, int32_t>)
        return "int32";
    if constexpr (std::is_same_v<RawT, uint32_t>)
        return "uint32";
    if constexpr (std::is_same_v<RawT, int64_t>)
        return "int64";
    if constexpr (std::is_same_v<RawT, uint64_t>)
        return "uint64";
    return "unknown";
}

inline void RecordScalarIssue(
    const char* opcode, const char* dtype, int rows, int cols, int64_t participants,
    const perf_sim::LightweightEstimateOptions& options)
{
    PtoInstrScope scope(opcode);
    scope.Finish();
    perf_sim::InstrRecord r;
    r.opcode = opcode;
    r.stage = perf_sim::StaticPipeStageLookup(opcode);
    r.signal_event = -1;
    r.dtype = dtype;
    r.rows = rows;
    r.cols = cols;
    r.estimated_cycles = perf_sim::EstimateLightweightCycles(
        opcode, rows, cols, dtype, "unknown", participants, lightweight::TransferTileType::Unknown, options);
    GetMutableTrace().executed_pto.back().total_cycles = r.estimated_cycles;
    perf_sim::CvSyncRecorder::ApplyPending(opcode, r);
    perf_sim::PtoRecorder::Record(std::move(r));
}

template <bool Store, typename V, typename G, typename I>
inline lightweight::DefaultInputGeometry TableTransferGeometry(const V& data, G& table, const I& index)
{
    auto g = DefaultLoadGeometryTag<TLoadL2Hint::NormalFirstVictim>(data, table);
    g.enabled = perf_sim::GetCostModelCtx().assume_default_inputs;
    g.profile = lightweight::DefaultInputProfile::IdentityBlocks;
    if constexpr (IsMeasuredMetadataLayout<I>()) {
        g.index = ObservableOperandGeometry(index);
        g.index_dtype = perf_sim::MapDType(CostModelTileDTypeString<I>());
        g.supported_layout =
            g.supported_layout && sizeof(typename V::DType) <= sizeof(int32_t) &&
            (std::is_same_v<typename I::DType, int32_t> || std::is_same_v<typename I::DType, uint32_t>);
    } else {
        g.supported_layout = false;
    }
    if constexpr (Store) {
        std::swap(g.dst, g.src);
    }
    return g;
}

template <PrintFormat Format, typename SrcT>
inline void RecordDebugPrint(SrcT& src)
{
    perf_sim::LightweightEstimateOptions options{};
    int rows = 0;
    int cols = 0;
    const char* dtype = "unknown";
    if constexpr (Format == PrintFormat::Width8_Precision4 && is_global_data_v<SrcT>) {
        if (SrcT::layout == Layout::ND && src.GetShape(0) == 1 && src.GetShape(1) == 1 && src.GetShape(2) == 1 &&
            src.GetStride(4) == 1 && src.GetStride(3) == src.GetShape(4)) {
            rows = src.GetShape(3);
            cols = src.GetShape(4);
            dtype = RawDTypeString<typename SrcT::RawDType>();
            options.a5_op_params = "debug_nd_default";
        }
    } else if constexpr (Format == PrintFormat::Width8_Precision4 && IsMeasuredMetadataLayout<SrcT>()) {
        rows = static_cast<int>(src.GetValidRow());
        cols = static_cast<int>(src.GetValidCol());
        dtype = RawDTypeString<typename SrcT::DType>();
        options.a5_op_params = "debug_nd_default";
    }
    RecordScalarIssue("TPRINT", dtype, rows, cols, 0, options);
}

} // namespace pto::mocker

// RecordInstr variant: first_tile is in the variadic position (MAP_INSTR_IMPL style)
// Accepts any types (tiles or scalars); filters to only tile references before passing to RecordInstr.
template <typename OpcodeStr, typename First, typename... Args>
inline void RecordInstrFromFirst(OpcodeStr&& opcode_str, First&& first, Args&&... args)
{
    ::pto::mocker::RecordInstr(
        std::forward<OpcodeStr>(opcode_str), std::forward<First>(first), std::forward<Args>(args)...);
    // RecordInstr may replace the raw CCE sum with a PTO-level estimate. Store
    // that final value on the output tile so dependency consumers and the
    // exported instruction record observe the same cycle count.
    ::pto::mocker::InjectTileCycles(first);
}

//

// TPUSH: Record push event to CV ring buffer
// pipe: TPipe<FlagID, DirType, ...> or TMPipe<FlagID, ...> instance
// tile: Tile being pushed
// tile_index: pipe.prod.tileIndex (sequential counter)
template <typename Pipe, typename TileProd>
inline void RecordTPushSync(Pipe& pipe, TileProd& tile, int tile_index)
{
    uint64_t key = perf_sim::MakeCvFifoKey<Pipe>();
    perf_sim::CvSyncRecorder::SetPending(perf_sim::CvSyncKind::Push, key);
    (void)pipe;
    (void)tile;
    (void)tile_index;
}

// TPOP: Record pop event to CV ring buffer
// pipe: TPipe<FlagID, DirType, ...> or TMPipe<FlagID, ...> instance
// tile: Tile being popped
// tile_index: pipe.cons.tileIndex (sequential counter)
template <typename Pipe, typename TileCons>
inline void RecordTPopSync(Pipe& pipe, TileCons& tile, int tile_index)
{
    uint64_t key = perf_sim::MakeCvFifoKey<Pipe>();
    perf_sim::CvSyncRecorder::SetPending(perf_sim::CvSyncKind::Pop, key);
    (void)pipe;
    (void)tile;
    (void)tile_index;
}

namespace pto::mocker {

template <
    bool Store, Coalesce CMode, ScatterAtomicOp Atomic, ScatterConflict Conflict = ScatterConflict::Last,
    typename FirstArg, typename SecondArg, typename TileInd>
inline void RecordTableTransfer(FirstArg& first, SecondArg& second, TileInd& indexes)
{
    const char* op = Store ? "MSCATTER" : "MGATHER";
    lightweight::DefaultInputGeometry geom{};
    const char* tagStr = CMode == Coalesce::Elem ? "table_element" : "table_row";
    if constexpr (Store) {
        geom = TableTransferGeometry<true>(second, first, indexes);
        if (IsA5SequenceFit()) {
            constexpr bool validConflict = Conflict == ScatterConflict::Last || Conflict == ScatterConflict::Default;
            constexpr bool validAtomic = IsA5ValidScatterAtomic<typename SecondArg::DType, Atomic>();
            geom.supported_layout = geom.supported_layout && validConflict && validAtomic;
            if constexpr (Atomic != ScatterAtomicOp::None) {
                tagStr = CMode == Coalesce::Elem ? "table_element_atomic" : "table_row_atomic";
            } else if constexpr (Conflict == ScatterConflict::Default) {
                tagStr = CMode == Coalesce::Elem ? "table_element_direct" : "table_row_direct";
            }
        } else {
            geom.supported_layout = geom.supported_layout && Atomic == ScatterAtomicOp::None;
        }
    } else {
        geom = TableTransferGeometry<false>(first, second, indexes);
    }
    geom.supported_layout = geom.supported_layout && (CMode == Coalesce::Row || CMode == Coalesce::Elem);
    const A5SequenceFitTag tag{tagStr};
    PtoInstrScope scope(op);
    scope.Finish();
    ::RecordInstrFromFirst(op, first, second, indexes, geom, tag);
}

#if defined(PTO_NPU_ARCH_A2A3) || defined(PTO_NPU_ARCH_A5)
template <bool Push, TileSplitAxis Split, typename Pipe, typename V>
inline bool RecordIsolatedVecPipe(Pipe& pipe, V& tile)
{
    if constexpr (requires {
                      requires(Push ? Pipe::is_v2c : Pipe::is_c2v);
                      requires IsWarmVecTransferLayout<V>();
                      requires(
                          Split == TileSplitAxis::TILE_NO_SPLIT || Split == TileSplitAxis::TILE_UP_DOWN ||
                          Split == TileSplitAxis::TILE_LEFT_RIGHT);
                      pipe.prod.getAllocateStatus();
                      pipe.prod.getRecordStatus();
                      pipe.cons.getWaitStatus();
                      pipe.cons.getFreeStatus();
                      pipe.fifo.GM_SLOT_BUFFER;
                  }) {
        if constexpr (Push) {
            if (pipe.prod.getAllocateStatus() || pipe.prod.getRecordStatus()) {
                return false;
            }
        } else {
            if (pipe.cons.getWaitStatus() || pipe.cons.getFreeStatus()) {
                return false;
            }
        }
        const char* op = Push ? "TPUSH" : "TPOP";
        PtoInstrScope scope(op);
        bool ranImpl = false;
        if (!IsA5SequenceFit()) {
#if defined(PTO_NPU_ARCH_A2A3)
            if constexpr (
                sizeof(typename V::DType) <= sizeof(uint32_t) &&
                (!std::is_same_v<typename V::DType, bfloat16_t> || std::is_same_v<bfloat16_t, half>)) {
                if constexpr (Push) {
                    TPUSH_IMPL<Pipe, V, Split>(pipe, tile);
                } else {
                    TPOP_IMPL<Pipe, V, Split>(pipe, tile);
                }
                ranImpl = true;
            }
#endif
        }
        if (!ranImpl) {
            if constexpr (Push) {
                pipe.prod.tileIndex++;
            } else {
                pipe.cons.tileIndex++;
                if constexpr (requires { pipe.cons.freeIndex; }) {
                    pipe.cons.freeIndex++;
                }
            }
        }
        scope.Finish();
        if constexpr (Push) {
            ::RecordTPushSync(pipe, tile, pipe.prod.tileIndex);
        } else {
            ::RecordTPopSync(pipe, tile, pipe.cons.tileIndex);
        }
        lightweight::DefaultInputGeometry g{};
        g.present = g.runtime_valid_shape = g.supported_layout = true;
        g.enabled = perf_sim::GetCostModelCtx().assume_default_inputs;
        g.profile = lightweight::DefaultInputProfile::WarmSameAddressApproximate;
        g.dst = ObservableOperandGeometry(tile);
        g.src.rows = g.src.valid_rows = g.dst.valid_rows;
        g.src.cols = g.src.valid_cols = g.dst.valid_cols;
        g.src.row_stride = g.src.cols * (Split == TileSplitAxis::TILE_LEFT_RIGHT ? 2 : 1);
        g.src.has_address = pipe.fifo.GM_SLOT_BUFFER != nullptr;
        g.src.address = reinterpret_cast<uintptr_t>(pipe.fifo.GM_SLOT_BUFFER);
        if constexpr (Push) {
            std::swap(g.src, g.dst);
        }
        constexpr const char* tagStr =
            sizeof(typename V::DType) == sizeof(uint64_t) ? "vec_fifo_isolated_b64" : "vec_fifo_isolated";
        ::RecordInstrFromFirst(op, pipe, tile, g, A5SequenceFitTag{tagStr});
        return true;
    }
    return false;
}

template <auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara>
inline constexpr bool kA2A3RowQuantTypes =
    std::is_same_v<decltype(quant_type), QuantType> &&
    ((quant_type == QuantType::INT8_SYM && std::is_same_v<typename TileDataOut::DType, int8_t>) ||
     (quant_type == QuantType::INT8_ASYM && std::is_same_v<typename TileDataOut::DType, uint8_t>)) &&
    std::is_same_v<typename TileDataSrc::DType, float> && std::is_same_v<typename TileDataPara::DType, float> &&
    IsMeasuredMetadataLayout<TileDataOut>() && IsMeasuredMetadataLayout<TileDataSrc>() &&
    TileDataPara::Loc == TileType::Vec && !TileDataPara::isRowMajor && TileDataPara::Cols == 1 &&
    TileDataSrc::Rows > 0 && TileDataSrc::Cols > 0 &&
    TileDataOut::Rows == TileDataSrc::Rows&& TileDataOut::Cols ==
        TileDataSrc::Cols&& TileDataPara::Rows >= TileDataSrc::Rows;

template <typename TileDataSrc>
inline constexpr unsigned A2A3QuantTmpFloats()
{
    constexpr unsigned kBlockFp32 = 8;
    constexpr unsigned kMaxBcastRows = 256;
    constexpr unsigned kBcastUnitFloats = 64;
    constexpr unsigned padCols =
        ((static_cast<unsigned>(TileDataSrc::Cols) + kBlockFp32 - 1) / kBlockFp32) * kBlockFp32;
    constexpr unsigned clampedRows = static_cast<unsigned>(TileDataSrc::Rows) < kMaxBcastRows ?
                                         static_cast<unsigned>(TileDataSrc::Rows) :
                                         kMaxBcastRows;
    constexpr unsigned bcastFloats = ((clampedRows + kBlockFp32 - 1) / kBlockFp32) * kBcastUnitFloats;
    constexpr unsigned elemCount = static_cast<unsigned>(TileDataSrc::Rows) * static_cast<unsigned>(TileDataSrc::Cols);
    constexpr unsigned s32Region = bcastFloats > elemCount ? bcastFloats : elemCount;
    return s32Region + static_cast<unsigned>(TileDataSrc::Rows) * padCols;
}

template <bool Asym, typename TileDataOut, typename TileDataSrc, typename TileDataPara>
inline bool IsValidA2A3RowQuantShape(
    const TileDataOut& dst, const TileDataSrc& src, const TileDataPara& scale, const TileDataPara* offset)
{
    const int rows = src.GetValidRow();
    const int cols = src.GetValidCol();
    return rows > 0 && cols > 0 && dst.GetValidRow() == rows && dst.GetValidCol() == cols &&
           scale.GetValidRow() == rows && scale.GetValidCol() == 1 &&
           (!Asym || (offset != nullptr && offset->GetValidRow() == rows && offset->GetValidCol() == 1));
}

template <auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara, typename TileDataTmp>
inline bool RunA2A3RowQuant(
    TileDataOut& dst, TileDataSrc& src, TileDataPara& scale, TileDataTmp& tmp, TileDataPara* offset)
{
    constexpr bool asym = quant_type == QuantType::INT8_ASYM;
    PtoInstrScope scope("TQUANT");
    TQUANT_IMPL<quant_type>(dst, src, scale, tmp, offset);
    scope.Finish();
    ::RecordInstrFromFirst("TQUANT", dst, src, scale, A5SequenceFitTag{asym ? "quant_row_asym" : "quant_row_sym"});
    return true;
}

template <auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara>
inline bool TryRunA2A3QuantAutoTmp(TileDataOut& dst, TileDataSrc& src, TileDataPara& scale, TileDataPara* offset)
{
    if constexpr (kA2A3RowQuantTypes<quant_type, TileDataOut, TileDataSrc, TileDataPara>) {
        if (IsValidA2A3RowQuantShape<quant_type == QuantType::INT8_ASYM>(dst, src, scale, offset)) {
            constexpr unsigned kTmpFloats = A2A3QuantTmpFloats<TileDataSrc>();
            constexpr size_t kAlignFloats = 128;
            constexpr uintptr_t kAlignMask = 511u;
            std::vector<float> storage(kTmpFloats + kAlignFloats, 0.0f);
            const uintptr_t aligned = (reinterpret_cast<uintptr_t>(storage.data()) + kAlignMask) & ~kAlignMask;
            Tile<TileType::Vec, float, 1, static_cast<int>(kTmpFloats), BLayout::RowMajor, -1, -1> tmp(
                1, static_cast<int>(kTmpFloats));
            TASSIGN_IMPL(tmp, aligned);
            return RunA2A3RowQuant<quant_type>(dst, src, scale, tmp, offset);
        }
    }
    return false;
}

template <auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara, typename TileDataTmp>
inline bool TryRunA2A3QuantExplicitTmp(
    TileDataOut& dst, TileDataSrc& src, TileDataPara& scale, TileDataTmp& tmp, TileDataPara* offset)
{
    if constexpr (
        kA2A3RowQuantTypes<quant_type, TileDataOut, TileDataSrc, TileDataPara> &&
        std::is_same_v<typename TileDataTmp::DType, float> && TileDataTmp::Loc == TileType::Vec &&
        static_cast<unsigned long>(TileDataTmp::RowStride) * TileDataTmp::Rows >= A2A3QuantTmpFloats<TileDataSrc>()) {
        if (IsValidA2A3RowQuantShape<quant_type == QuantType::INT8_ASYM>(dst, src, scale, offset)) {
            return RunA2A3RowQuant<quant_type>(dst, src, scale, tmp, offset);
        }
    }
    return false;
}
#endif

} // namespace pto::mocker

#define PTO_FIRST_ARG(first, ...) first
#define PTO_SECOND_ARG(_first, second, ...) second
#define PTO_TEMPLATE_ARGS(...) <__VA_ARGS__>

#if defined(PTO_NPU_ARCH_KIRIN9030) || defined(PTO_NPU_ARCH_KIRINX90) || defined(PTO_NPU_ARCH_KIRIN9050)
#define PTO_FORWARD_L2HINT_TO_IMPL 0
#else
#define PTO_FORWARD_L2HINT_TO_IMPL 1
#endif
#define MAP_INSTR_IMPL(API, ...)                   \
    do {                                           \
        ::pto::mocker::PtoInstrScope _scope(#API); \
        API##_IMPL(__VA_ARGS__);                   \
        _scope.Finish();                           \
        ::RecordInstrFromFirst(#API, __VA_ARGS__); \
    } while (0)
// Template calls use a dedicated macro because the preprocessor does not parse
// template commas in a generic `_IMPL(...)` wrapper reliably.
#define MAP_INSTR_IMPL_T(API, TEMPLATE_ARGS, ...)  \
    do {                                           \
        ::pto::mocker::PtoInstrScope _scope(#API); \
        API##_IMPL TEMPLATE_ARGS(__VA_ARGS__);     \
        _scope.Finish();                           \
        ::RecordInstrFromFirst(#API, __VA_ARGS__); \
    } while (0)
#define RECORD_INSTR_ONLY(API, ...)                \
    do {                                           \
        ::pto::mocker::PtoInstrScope _scope(#API); \
        _scope.Finish();                           \
        ::RecordInstrFromFirst(#API, __VA_ARGS__); \
    } while (0)
// Only the A5 estimator can execute these specializations. The mock target
// has no corresponding CCE trace and must never return a fabricated cost.
#define PTO_RECORD_A5_VECTOR(API, ...)                                                                     \
    do {                                                                                                   \
        if (::pto::mocker::IsA5SequenceFit() &&                                                            \
            ::pto::mocker::IsValidA5VectorCall<::pto::mocker::lightweight::PtoOpcode::API>(__VA_ARGS__)) { \
            RECORD_INSTR_ONLY(API, __VA_ARGS__);                                                           \
        } else {                                                                                           \
            ::pto::mocker::RecordUnsupportedInstr(#API, PTO_FIRST_ARG(__VA_ARGS__));                       \
        }                                                                                                  \
    } while (0)
#define PTO_MAP_VECTOR(API, DST, ...)                                                                         \
    do {                                                                                                      \
        using Operand = typename std::remove_cvref_t<decltype(DST)>::DType;                                   \
        if constexpr (::pto::mocker::A5OnlyVectorForm<Operand>(::pto::mocker::lightweight::PtoOpcode::API)) { \
            PTO_RECORD_A5_VECTOR(API, DST, __VA_ARGS__);                                                      \
        } else {                                                                                              \
            MAP_INSTR_IMPL(API, DST, __VA_ARGS__);                                                            \
        }                                                                                                     \
    } while (0)
#define PTO_MAP_VECTOR_BY(API, PROBE_TYPE, ...)                                                                  \
    do {                                                                                                         \
        if constexpr (::pto::mocker::A5OnlyVectorForm<PROBE_TYPE>(::pto::mocker::lightweight::PtoOpcode::API)) { \
            PTO_RECORD_A5_VECTOR(API, __VA_ARGS__);                                                              \
        } else {                                                                                                 \
            MAP_INSTR_IMPL(API, __VA_ARGS__);                                                                    \
        }                                                                                                        \
    } while (0)
#define PTO_MAP_VECTOR_T(API, TARGS, DST, ...)                                                                \
    do {                                                                                                      \
        using Operand = typename std::remove_cvref_t<decltype(DST)>::DType;                                   \
        if constexpr (::pto::mocker::A5OnlyVectorForm<Operand>(::pto::mocker::lightweight::PtoOpcode::API)) { \
            PTO_RECORD_A5_VECTOR(API, DST, __VA_ARGS__);                                                      \
        } else {                                                                                              \
            MAP_INSTR_IMPL_T(API, TARGS, DST, __VA_ARGS__);                                                   \
        }                                                                                                     \
    } while (0)
#define PTO_RECORD_A5_MX(API, GEMV, C, A, B, ...)                                                    \
    do {                                                                                             \
        if (::pto::mocker::IsA5SequenceFit()) {                                                      \
            RECORD_INSTR_ONLY(API, __VA_ARGS__, ::pto::mocker::MatrixFitShape(C, A, B, GEMV, true)); \
        } else {                                                                                     \
            ::pto::mocker::RecordUnsupportedInstr(#API, C);                                          \
        }                                                                                            \
    } while (0)
#define PTO_RECORD_IMG2COL_CFG(API, CFG_KIND, CONV_T, MODE, SRC)                                                      \
    do {                                                                                                              \
        if (::pto::mocker::IsA5SequenceFit()) {                                                                       \
            const auto tag = ::pto::mocker::ImageConfigFitTag<::pto::mocker::CFG_KIND, MODE>(SRC);                    \
            RECORD_INSTR_ONLY(API, SRC, tag);                                                                         \
        } else {                                                                                                      \
            constexpr bool isAuto = MODE == SetFmatrixMode::FMATRIX_A_AUTO || MODE == SetFmatrixMode::FMATRIX_B_AUTO; \
            ::pto::mocker::PtoInstrScope scope(#API);                                                                 \
            API##_IMPL<CONV_T, MODE>(SRC);                                                                            \
            scope.Finish();                                                                                           \
            ::RecordInstrFromFirst(                                                                                   \
                #API, SRC, ::pto::mocker::A5SequenceFitTag{isAuto ? "a2a3_img_auto" : "a2a3_img_manual"});            \
        }                                                                                                             \
    } while (0)

namespace pto::mocker {

template <TLoadL2Hint Hint, typename TileData, typename GlobalData>
inline bool TryRecordA5Load(TileData& dst, GlobalData& src)
{
    if constexpr (
        IsApproximateDefaultLoad<TileData>() && is_global_data_v<GlobalData> && GlobalData::layout == Layout::ND) {
        if (IsA5SequenceFit() && dst.GetValidRow() == 16 && dst.GetValidCol() == 16) {
            const auto tag = DefaultLoadGeometryTag<Hint>(dst, src);
            RECORD_INSTR_ONLY(TLOAD, dst, tag);
            return true;
        }
    }
    if constexpr (Hint == TLoadL2Hint::NormalFirstVictim && IsA5WarmColumnTransfer<false, TileData, GlobalData>()) {
        if (IsA5SequenceFit()) {
            A5SequenceFitTag formTag{};
            const auto geom = A5WarmColumnGeometry<false>(dst, src, formTag);
            RECORD_INSTR_ONLY(TLOAD, dst, src, geom, formTag);
            return true;
        }
    }
    if constexpr (IsA5WarmNdTransfer<TileData, GlobalData>()) {
        if (IsA5SequenceFit()) {
            A5SequenceFitTag formTag{};
            const auto geom = A5WarmNdLoadGeometry<Hint>(dst, src, formTag);
            RECORD_INSTR_ONLY(TLOAD, dst, src, geom, formTag);
            return true;
        }
    }
    return false;
}

template <TStoreL2Hint Hint, AtomicType Atomic, bool AllowColumn, typename GlobalData, typename TileData>
inline bool TryRecordA5Store(GlobalData& dst, TileData& src)
{
    if constexpr (
        AllowColumn && Hint == TStoreL2Hint::NormalFirstVictim &&
        IsA5WarmColumnTransfer<true, TileData, GlobalData>()) {
        if (IsA5SequenceFit()) {
            A5SequenceFitTag formTag{};
            const auto geom = A5WarmColumnGeometry<true>(src, dst, formTag);
            RECORD_INSTR_ONLY(TSTORE, dst, src, geom, formTag);
            return true;
        }
    }
    if constexpr (IsA5WarmNdTransfer<TileData, GlobalData>()) {
        if (IsA5SequenceFit()) {
            A5SequenceFitTag formTag{};
            const auto geom = A5WarmNdStoreGeometry<Hint, Atomic>(src, dst, formTag);
            RECORD_INSTR_ONLY(TSTORE, dst, src, geom, formTag);
            return true;
        }
    }
    return false;
}

} // namespace pto::mocker

// TPUSH/TPOP special macro: records FFTS sync events for ring buffer
// First arg is Pipe, second is Tile, third is tile index
#define MAP_INSTR_IMPL_TPUSH_POP(IS_TPUSH, API, TEMPLATE_ARGS, ...)                                                  \
    do {                                                                                                             \
        ::pto::mocker::PtoInstrScope _scope(#API);                                                                   \
        API##_IMPL TEMPLATE_ARGS(__VA_ARGS__);                                                                       \
        _scope.Finish();                                                                                             \
        /* Call RecordTPushSync or RecordTPopSync for FFTS sync */                                                   \
        if constexpr (IS_TPUSH) {                                                                                    \
            ::RecordTPushSync(PTO_FIRST_ARG(__VA_ARGS__), PTO_NTH_ARG(__VA_ARGS__, 2), PTO_NTH_ARG(__VA_ARGS__, 3)); \
        } else {                                                                                                     \
            ::RecordTPopSync(PTO_FIRST_ARG(__VA_ARGS__), PTO_NTH_ARG(__VA_ARGS__, 2), PTO_NTH_ARG(__VA_ARGS__, 3));  \
        }                                                                                                            \
        ::RecordInstrFromFirst(#API, __VA_ARGS__);                                                                   \
    } while (0)

// Special macro for TPUSH: includes CV ring buffer FFTS sync recording
// Args: API, TEMPLATE_ARGS, pipe, tile, [tile_index]
#define MAP_INSTR_IMPL_T_TPUSH(API, TEMPLATE_ARGS, ...)                                                          \
    do {                                                                                                         \
        ::pto::mocker::PtoInstrScope _scope(#API);                                                               \
        API##_IMPL TEMPLATE_ARGS(__VA_ARGS__);                                                                   \
        _scope.Finish();                                                                                         \
        ::RecordTPushSync(                                                                                       \
            PTO_FIRST_ARG(__VA_ARGS__), PTO_SECOND_ARG(__VA_ARGS__), PTO_FIRST_ARG(__VA_ARGS__).prod.tileIndex); \
        ::RecordInstrFromFirst(#API, __VA_ARGS__);                                                               \
    } while (0)

// Special macro for TPOP: includes CV ring buffer FFTS sync recording
#define MAP_INSTR_IMPL_T_TPOP(API, TEMPLATE_ARGS, ...)                                                           \
    do {                                                                                                         \
        ::pto::mocker::PtoInstrScope _scope(#API);                                                               \
        API##_IMPL TEMPLATE_ARGS(__VA_ARGS__);                                                                   \
        _scope.Finish();                                                                                         \
        ::RecordTPopSync(                                                                                        \
            PTO_FIRST_ARG(__VA_ARGS__), PTO_SECOND_ARG(__VA_ARGS__), PTO_FIRST_ARG(__VA_ARGS__).cons.tileIndex); \
        ::RecordInstrFromFirst(#API, __VA_ARGS__);                                                               \
    } while (0)

#define PTO_FIRST_ARG(first, ...) first
#define PTO_SECOND_ARG(_first, second, ...) second
#define PTO_TEMPLATE_ARGS(...) <__VA_ARGS__>
#endif

namespace pto {

namespace detail {
template <Op OpCode>
PTO_INTERNAL void PtoSyncOp()
{
    TSYNC_IMPL<OpCode>();
}

template <typename... WaitEvents>
PTO_INTERNAL void PtoWaitEvents(WaitEvents&... events)
{
    WaitAllEvents(events...);
}

} // namespace detail

template <typename T, typename AddrType>
PTO_INST void TASSIGN(T& obj, AddrType addr)
{
    MAP_INSTR_IMPL(TASSIGN, obj, addr);
}

// Compile-time address overload: TASSIGN<Addr>(tile)
// Performs static bounds and alignment checks when Addr is a compile-time constant.
// Only enabled for Tile / ConvTile types (not GlobalTensor).
template <std::size_t Addr, typename T>
PTO_INST std::enable_if_t<is_tile_data_v<T> || is_conv_tile_v<T>> TASSIGN(T& obj)
{
    // Trigger compile-time checks (static_assert inside tassign_static_check).
    (void)detail::tassign_static_check<std::remove_cv_t<T>, Addr>{};

    // Delegate to the existing runtime TASSIGN path.
    TASSIGN(obj, static_cast<std::size_t>(Addr));
}

template <SyncCoreType CoreType = SyncCoreType::AIVOnly>
PTO_INST void SYNCALL()
{
    perf_sim::LightweightEstimateOptions options{};
    int64_t count = 0;
#ifndef __PTO_AUTO__
    if (::pto::mocker::IsA5SequenceFit()) {
        count = static_cast<int64_t>(perf_sim::GetCostModelCtx().block_dim);
        if constexpr (CoreType == SyncCoreType::AIVOnly) {
            options.a5_op_params = "hard_aiv";
        } else if constexpr (CoreType == SyncCoreType::AICOnly) {
            options.a5_op_params = "hard_aic";
        }
    }
#endif
    ::pto::mocker::RecordScalarIssue("SYNCALL", "unknown", 0, 0, count, options);
}

template <
    SyncAllMode Mode, SyncCoreType CoreType = SyncCoreType::AIVOnly, typename GlobalData,
    std::enable_if_t<is_global_data_v<GlobalData>, int> = 0>
PTO_INST void SYNCALL(GlobalData& gmWorkspace, int32_t usedCores = 0)
{
    if constexpr (Mode == SyncAllMode::Hard) {
        SYNCALL<CoreType>();
        return;
    }
    perf_sim::LightweightEstimateOptions options{};
    const int64_t launchedCores = static_cast<int64_t>(perf_sim::GetCostModelCtx().block_dim);
    const int64_t count = usedCores == 0 ? launchedCores : static_cast<int64_t>(usedCores);
    // A software barrier waiting for more cores than launched (usedCores > block_dim) cannot arrive.
    const bool reachableParticipants = launchedCores > 0 && count > 0 && count <= launchedCores;
#ifndef __PTO_AUTO__
    if constexpr (CoreType != SyncCoreType::Mix && std::is_same_v<typename GlobalData::RawDType, int32_t>) {
        if (reachableParticipants && gmWorkspace.data() != nullptr) {
            if (::pto::mocker::IsA5SequenceFit()) {
                options.a5_op_params = CoreType == SyncCoreType::AIVOnly ? "soft_aiv" : "soft_aic";
            } else if (count == 1) {
                options.a5_op_params = CoreType == SyncCoreType::AIVOnly ? "soft_aiv_single" : "soft_aic_single";
            }
        }
    }
#endif
    ::pto::mocker::RecordScalarIssue("SYNCALL", "int32", 1, 1, count, options);
}

#if !defined(PTO_COMM_NOT_SUPPORTED) && !defined(__CPU_SIM)
template <typename GlobalData, typename... WaitEvents, std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST comm::AsyncEvent TPREFETCH_ASYNC(GlobalData& srcGlobalData, PrefetchAsyncContext& ctx, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    perf_sim::LightweightEstimateOptions options{};
    auto& g = options.default_input;
    g.enabled = perf_sim::GetCostModelCtx().assume_default_inputs;
    g.present = true;
    g.profile = ::pto::mocker::lightweight::DefaultInputProfile::WarmSameAddressApproximate;
    g.runtime_valid_shape = GlobalData::staticShape[4] == DYNAMIC;
#ifndef __PTO_AUTO__
    auto& session = ctx.GetSession();
    g.supported_layout =
        GlobalData::layout == Layout::ND && ::pto::detail::TPrefetchAsyncIsFlatContiguous1D(srcGlobalData);
    if (session.valid && session.engine == comm::DmaEngine::SDMA && session.cfg.sdma.queueNum == 1 &&
        session.rt.sdma.batchStagedDataSqeCount == 0) {
        options.a5_op_params = ctx.externalSession != nullptr ? "sdma_reused_external" : "sdma_reused_owned";
    }
#endif
    g.src.rows = g.src.valid_rows = srcGlobalData.GetShape(3);
    g.src.cols = g.src.valid_cols = srcGlobalData.GetShape(4);
    g.src.row_stride = srcGlobalData.GetStride(3);
    g.src.has_address = srcGlobalData.data() != nullptr;
    g.src.address = reinterpret_cast<uintptr_t>(srcGlobalData.data());
    const char* dtype = ::pto::mocker::RawDTypeString<typename GlobalData::RawDType>();
    ::pto::mocker::RecordScalarIssue("TPREFETCH_ASYNC", dtype, g.src.rows, g.src.cols, 0, options);
#ifndef __PTO_AUTO__
    const uint64_t elemBytes = ::pto::mocker::a2a3_fit::ElementBytesFromName(dtype);
    const bool validSdmaSubmission = session.valid && session.engine == comm::DmaEngine::SDMA &&
                                     session.cfg.sdma.queueNum > 0 && session.rt.sdma.batchStagedDataSqeCount == 0 &&
                                     g.supported_layout && g.src.has_address && g.src.rows == 1 &&
                                     g.src.valid_rows == 1 && g.src.valid_cols > 0 && elemBytes > 0;
    if (validSdmaSubmission) {
        uint64_t handle = 0ULL;
        const uint64_t postId = session.rt.sdma.nextPostId + 1ULL;
        if (comm::sdma::detail::EncodeSdmaEventHandle(postId, session.cfg.sdma.queueNum, handle)) {
            session.rt.sdma.nextPostId = postId;
            session.rt.sdma.usedQueueCount = session.cfg.sdma.queueNum;
            comm::AsyncEvent event(handle, comm::DmaEngine::SDMA);
            event.costmodelSimulated = true;
            return event;
        }
    }
#endif
    return comm::AsyncEvent(0, comm::DmaEngine::SDMA);
}
#endif

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TADD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TADD, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TABS(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TABS, dst, src);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TAND(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TAND, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TOR(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TOR, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TSUB(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TSUB, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TMUL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TMUL, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TMADD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TMADD, dst, src0, src1);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A6)
// A6 sign-variant overload retaining the TMADD name: TMADD<NegProduct, NegAddend>(dst, src0, src1).
template <
    bool NegProduct, bool NegAddend, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1,
    typename... WaitEvents>
PTO_INST RecordEvent TMADD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMADD, PTO_TEMPLATE_ARGS(NegProduct, NegAddend), dst, src0, src1);
    return RecordEvent{};
}
#endif

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TMULA(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TMULA, dst, src0, src1);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A6)
// A6 sign-variant overload retaining the TMULA name: TMULA<NegProduct, NegAcc>(dst, src0, src1).
template <
    bool NegProduct, bool NegAcc, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1,
    typename... WaitEvents>
PTO_INST RecordEvent TMULA(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMULA, PTO_TEMPLATE_ARGS(NegProduct, NegAcc), dst, src0, src1);
    return RecordEvent{};
}
#endif

template <
    auto PrecisionType = PowAlgorithm::DEFAULT, typename DstTile, typename BaseTile, typename ExpTile, typename TmpTile,
    typename... WaitEvents>
PTO_INST RecordEvent TPOW(DstTile& dst, BaseTile& base, ExpTile& exp, TmpTile& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_T(TPOW, PTO_TEMPLATE_ARGS(PrecisionType), dst, base, exp, tmp);
    return RecordEvent{};
}

template <
    auto PrecisionType = PowAlgorithm::DEFAULT, typename DstTile, typename BaseTile, typename TmpTile,
    typename... WaitEvents>
PTO_INST RecordEvent
TPOWS(DstTile& dst, BaseTile& base, typename DstTile::DType exp, TmpTile& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_T(TPOWS, PTO_TEMPLATE_ARGS(PrecisionType), dst, base, exp, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TMIN(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TMIN, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TMAX(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TMAX, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileData, typename... WaitEvents>
PTO_INST RecordEvent TEXPANDS(TileData& dst, typename TileData::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TEXPANDS, dst, scalar);
    return RecordEvent{};
}

template <typename TileData, typename GlobalData, typename... WaitEvents>
PTO_INST RecordEvent TLOAD(TileData& dst, GlobalData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::TryRecordA5Load<TLoadL2Hint::NormalFirstVictim>(dst, src)) {
        return RecordEvent{};
    }
#if PTO_FORWARD_L2HINT_TO_IMPL
    MAP_INSTR_IMPL_T(TLOAD, PTO_TEMPLATE_ARGS(TLoadL2Hint::NormalFirstVictim), dst, src);
#else
    // Kirin IMPLs keep pre-L2-hint signatures.
    MAP_INSTR_IMPL(TLOAD, dst, src);
#endif
    return RecordEvent{};
}

template <
    TLoadL2Hint l2Control, typename TileData, typename GlobalData, typename... WaitEvents,
    std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TLOAD(TileData& dst, GlobalData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::TryRecordA5Load<l2Control>(dst, src)) {
        return RecordEvent{};
    }
#if PTO_FORWARD_L2HINT_TO_IMPL
    MAP_INSTR_IMPL_T(TLOAD, PTO_TEMPLATE_ARGS(l2Control), dst, src);
#else
    (void)static_cast<uint8_t>(l2Control);
    MAP_INSTR_IMPL(TLOAD, dst, src);
#endif
    return RecordEvent{};
}

template <typename TileData, typename GlobalData>
PTO_INST RecordEvent TPREFETCH(TileData& dst, GlobalData& src)
{
    if (::pto::mocker::IsA5SequenceFit()) {
        if constexpr (!is_conv_tile_v<TileData> && ::pto::mocker::IsWarmVecTransferLayout<TileData>()) {
            const auto geom = ::pto::mocker::DefaultLoadGeometryTag<TLoadL2Hint::NormalFirstVictim, true>(dst, src);
            constexpr const char* kTag =
                sizeof(typename TileData::DType) == sizeof(uint64_t) ? "nd_warm_b64" : "nd_warm";
            RECORD_INSTR_ONLY(TPREFETCH, dst, src, geom, ::pto::mocker::A5SequenceFitTag{kTag});
        } else {
            ::pto::mocker::RecordUnsupportedInstr("TPREFETCH", dst);
        }
        return RecordEvent{};
    }
    MAP_INSTR_IMPL(TPREFETCH, dst, src);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TROWSUM(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWSUM, dst, src, tmp);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TROWPROD(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWPROD, dst, src, tmp);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename... WaitEvents>
PTO_INST RecordEvent TCOLSUM(TileDataOut& dst, TileDataIn& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLSUM, dst, src);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TCOLSUM(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, bool isBinary, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLSUM, dst, src, tmp, isBinary);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename... WaitEvents>
PTO_INST RecordEvent TCOLPROD(TileDataOut& dst, TileDataIn& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLPROD, dst, src);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename... WaitEvents>
PTO_INST RecordEvent TCOLMAX(TileDataOut& dst, TileDataIn& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLMAX, dst, src);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TROWMAX(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWMAX, dst, src, tmp);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TROWARGMAX(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_BY(TROWARGMAX, typename TileDataIn::DType, dst, src, tmp);
    return RecordEvent{};
}

template <
    typename TileDataOutVal, typename TileDataOutIdx, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWARGMAX(TileDataOutVal& dstVal, TileDataOutIdx& dstIdx, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_BY(TROWARGMAX, typename TileDataIn::DType, dstVal, dstIdx, src, tmp);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename... WaitEvents>
PTO_INST RecordEvent TRESHAPE(TileDataOut& dst, TileDataIn& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TRESHAPE, dst, src);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TROWMIN(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWMIN, dst, src, tmp);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TROWARGMIN(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_BY(TROWARGMIN, typename TileDataIn::DType, dst, src, tmp);
    return RecordEvent{};
}

template <
    typename TileDataOutVal, typename TileDataOutIdx, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWARGMIN(TileDataOutVal& dstVal, TileDataOutIdx& dstIdx, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_BY(TROWARGMIN, typename TileDataIn::DType, dstVal, dstIdx, src, tmp);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataMask, typename TileDataSrc, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TSELS(
    TileDataDst& dst, TileDataMask& mask, TileDataSrc& src, TileDataTmp& tmp, typename TileDataSrc::DType scalar,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        if (::pto::mocker::HasMatchingVecTile(dst, src) && ::pto::mocker::HasSelectMaskStorage(dst, mask)) {
            // The estimator reads the first source dtype. Keep the mask as a dependency.
            RECORD_INSTR_ONLY(TSELS, dst, src, mask, tmp, scalar);
        } else {
            ::pto::mocker::RecordUnsupportedInstr("TSELS", dst);
        }
        return RecordEvent{};
    }
    PTO_MAP_VECTOR(TSELS, dst, mask, src, tmp, scalar);
    return RecordEvent{};
}

template <typename TileData, typename MaskTile, typename TmpTile, typename... WaitEvents>
PTO_INST RecordEvent
TSEL(TileData& dst, MaskTile& selMask, TileData& src0, TileData& src1, TmpTile& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (
        std::is_same_v<typename TileData::DType, uint16_t> || std::is_same_v<typename TileData::DType, uint32_t>) {
        if (::pto::mocker::IsA5SequenceFit()) {
            // A5 does not use tmp for these dtypes. Keep packed-mask and data
            // metadata separate instead of selecting the mask dtype.
            RECORD_INSTR_ONLY(
                TSEL, dst, selMask, src0, src1, tmp, ::pto::mocker::SelectGeometryTag(dst, selMask, src0, src1));
            return RecordEvent{};
        }
    }
    PTO_MAP_VECTOR(TSEL, dst, selMask, src0, src1, tmp);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename MaskTile, typename TileDataSrc0, typename TileDataSrc1, typename TmpTile,
    typename... WaitEvents>
PTO_INST RecordEvent TPARTSEL(
    TileDataDst& dst, MaskTile& selMask, TileDataSrc0& src0, TileDataSrc1& src1, TmpTile& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        using T = typename TileDataDst::DType;
        if constexpr (std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t>) {
            RECORD_INSTR_ONLY(
                TSEL, dst, selMask, src0, src1, tmp, ::pto::mocker::SelectGeometryTag(dst, selMask, src0, src1));
        } else if (
            ::pto::mocker::HasMatchingVecTile(dst, src0) && ::pto::mocker::HasMatchingVecTile(dst, src1) &&
            ::pto::mocker::HasSelectMaskStorage(dst, selMask)) {
            // TPARTSEL uses the TSEL implementation. Select its curve from the data, not the predicate.
            RECORD_INSTR_ONLY(TSEL, dst, src0, src1, selMask, tmp);
        } else {
            ::pto::mocker::RecordUnsupportedInstr("TSEL", dst);
        }
        return RecordEvent{};
    }
    PTO_MAP_VECTOR(TSEL, dst, selMask, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TTRANS(TileDataDst& dst, TileDataSrc& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TTRANS, dst, src, tmp, ::pto::mocker::TransposeFitGeometry(dst, src));
    } else {
        MAP_INSTR_IMPL(TTRANS, dst, src, tmp);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TMINS(TileDataDst& dst, TileDataSrc& src, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TMINS, dst, src, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPAND(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWEXPAND, dst, src);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPANDDIV(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWEXPANDDIV, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWEXPANDDIV(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDDIV, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPANDMUL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWEXPANDMUL, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWEXPANDMUL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDMUL, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPANDSUB(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWEXPANDSUB, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWEXPANDSUB(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDSUB, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPANDADD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWEXPANDADD, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWEXPANDADD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDADD, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPANDMAX(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWEXPANDMAX, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWEXPANDMAX(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDMAX, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPANDMIN(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TROWEXPANDMIN, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWEXPANDMIN(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDMIN, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TROWEXPANDEXPDIF(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDEXPDIF, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TROWEXPANDEXPDIF(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TROWEXPANDEXPDIF, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TRSQRT(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TRSQRT, dst, src);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc, typename TileDataTmp, typename... WaitEvents,
    typename = std::void_t<typename TileDataTmp::DType>>
PTO_INST RecordEvent TRSQRT(TileDataDst& dst, TileDataSrc& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TRSQRT, dst, src, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TSQRT(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TSQRT, dst, src);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TEXP(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TEXP, dst, src);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TNOT(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TNOT, dst, src);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TRELU(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TRELU, dst, src);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename TileDataOffset, typename... WaitEvents>
PTO_INST RecordEvent TGATHERB(TileDataDst& dst, TileDataSrc& src, TileDataOffset& offset, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const auto tag =
            ::pto::mocker::DefaultIndexedGeometryTag<::pto::mocker::lightweight::DefaultInputProfile::IdentityBlocks>(
                dst, src, offset);
        RECORD_INSTR_ONLY(TGATHERB, dst, tag);
        return RecordEvent{};
    }
    MAP_INSTR_IMPL(TGATHERB, dst, src, offset);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TADDS(TileDataDst& dst, TileDataSrc& src0, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TADDS, dst, src0, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TAXPY(TileDataDst& dst, TileDataSrc& src0, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TAXPY, dst, src0, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TSUBS(TileDataDst& dst, TileDataSrc& src0, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TSUBS, dst, src0, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TDIVS(TileDataDst& dst, TileDataSrc& src0, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TDIVS, dst, src0, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TMULS(TileDataDst& dst, TileDataSrc& src0, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TMULS, dst, src0, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TDIVS(TileDataDst& dst, typename TileDataDst::DType scalar, TileDataSrc& src0, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TDIVS, dst, scalar, src0);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TFMODS(TileDataDst& dst, TileDataSrc& src, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TFMODS, dst, src, scalar);
    return RecordEvent{};
}

template <
    auto PrecisionType = RemSAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc, typename TileDataTmp,
    typename... WaitEvents>
PTO_INST RecordEvent
TREMS(TileDataDst& dst, TileDataSrc& src, typename TileDataSrc::DType scalar, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_T(TREMS, PTO_TEMPLATE_ARGS(PrecisionType), dst, src, scalar, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TMAXS(TileDataDst& dst, TileDataSrc& src, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TMAXS, dst, src, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TANDS(TileDataDst& dst, TileDataSrc& src, typename TileDataDst::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TANDS, dst, src, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TORS(TileDataDst& dst, TileDataSrc& src, typename TileDataDst::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TORS, dst, src, scalar);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TSHLS(TileDataDst& dst, TileDataSrc& src, typename TileDataDst::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TSHLS, dst, src, scalar, ::pto::mocker::DenseSequenceTag(dst, src));
    } else {
        PTO_MAP_VECTOR(TSHLS, dst, src, scalar);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TSHRS(TileDataDst& dst, TileDataSrc& src, typename TileDataDst::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TSHRS, dst, src, scalar, ::pto::mocker::DenseSequenceTag(dst, src));
    } else {
        PTO_MAP_VECTOR(TSHRS, dst, src, scalar);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TXORS(TileDataDst& dst, TileDataSrc& src0, typename TileDataSrc::DType scalar, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TXORS, dst, src0, scalar, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TLRELU(TileDataDst& dst, TileDataSrc& src, typename TileDataSrc::DType scalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TLRELU, dst, src, scalar);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename... WaitEvents>
PTO_INST RecordEvent TCOLMIN(TileDataOut& dst, TileDataIn& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLMIN, dst, src);
    return RecordEvent{};
}

template <typename TileDataD, typename TileDataS, typename TileDataI, typename... WaitEvents>
PTO_INST RecordEvent TSCATTER(TileDataD& dst, TileDataS& src, TileDataI& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const auto tag =
            ::pto::mocker::DefaultIndexedGeometryTag<::pto::mocker::lightweight::DefaultInputProfile::ZeroIndex>(
                dst, src, indexes);
        RECORD_INSTR_ONLY(TSCATTER, dst, tag);
        return RecordEvent{};
    }
    if constexpr (sizeof(typename TileDataD::DType) == sizeof(uint64_t)) {
        // The 64-bit destination is exclusive to A5.
        ::pto::mocker::RecordUnsupportedInstr("TSCATTER", dst);
    } else {
        MAP_INSTR_IMPL(TSCATTER, dst, src, indexes);
    }
    return RecordEvent{};
}

template <
    MaskPattern maskPattern = MaskPattern::P1111, auto ScatterType = ScatterAxis::SCATTER_ROW, typename DstTileData,
    typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TSCATTER(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::PtoInstrScope scope("TSCATTER");
    TSCATTER_IMPL<maskPattern, ScatterType>(dst, src);
    scope.Finish();
    ::RecordInstrFromFirst("TSCATTER", dst, src, maskPattern, ScatterType);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPAND(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLEXPAND, dst, src);
    return RecordEvent{};
}

template <
    typename TileDst, typename GlobalData, typename TileInd, typename... WaitEvents,
    std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::RecordTableTransfer<false, Coalesce::Row, ScatterAtomicOp::None>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce CMode, typename TileDst, typename GlobalData, typename TileInd, typename... WaitEvents,
    std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::RecordTableTransfer<false, CMode, ScatterAtomicOp::None>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce CMode, GatherOOB Mode, typename TileDst, typename GlobalData, typename TileInd, typename... WaitEvents,
    std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)Mode;
    ::pto::mocker::RecordTableTransfer<false, CMode, ScatterAtomicOp::None>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce CMode, GatherOOB Mode, GatherSync Sync, typename TileDst, typename GlobalData, typename TileInd,
    typename... WaitEvents, std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)Mode;
    (void)Sync;
    ::pto::mocker::RecordTableTransfer<false, CMode, ScatterAtomicOp::None>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce CMode, typename TileDst, typename GlobalData, typename GlobalIdx, typename GlobalScratch,
    std::enable_if_t<is_global_data_v<GlobalScratch>, int> = 0>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, GlobalIdx& indexes, GlobalScratch& scratch)
{
    (void)src;
    (void)indexes;
    (void)scratch;
    ::pto::mocker::RecordUnsupportedInstr("MGATHER", dst);
    return RecordEvent{};
}

template <
    Coalesce CMode, GatherOOB Mode, typename TileDst, typename GlobalData, typename GlobalIdx, typename GlobalScratch,
    std::enable_if_t<is_global_data_v<GlobalScratch>, int> = 0>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, GlobalIdx& indexes, GlobalScratch& scratch)
{
    (void)Mode;
    (void)src;
    (void)indexes;
    (void)scratch;
    ::pto::mocker::RecordUnsupportedInstr("MGATHER", dst);
    return RecordEvent{};
}

template <
    typename GlobalData, typename TileSrc, typename TileInd, typename... WaitEvents,
    std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MSCATTER(GlobalData& dst, TileSrc& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::RecordTableTransfer<true, Coalesce::Row, ScatterAtomicOp::None>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce Mode, typename GlobalData, typename TileSrc, typename TileInd, typename... WaitEvents,
    std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MSCATTER(GlobalData& dst, TileSrc& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::RecordTableTransfer<true, Mode, ScatterAtomicOp::None>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce Mode, ScatterAtomicOp Atomic, typename GlobalData, typename TileSrc, typename TileInd,
    typename... WaitEvents, std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MSCATTER(GlobalData& dst, TileSrc& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::RecordTableTransfer<true, Mode, Atomic>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce Mode, ScatterAtomicOp Atomic, ScatterOOB Oob, typename GlobalData, typename TileSrc, typename TileInd,
    typename... WaitEvents, std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MSCATTER(GlobalData& dst, TileSrc& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)Oob;
    ::pto::mocker::RecordTableTransfer<true, Mode, Atomic>(dst, src, indexes);
    return RecordEvent{};
}

template <
    Coalesce Mode, ScatterAtomicOp Atomic, ScatterOOB Oob, ScatterConflict Conflict, typename GlobalData,
    typename TileSrc, typename TileInd, typename... WaitEvents, std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent MSCATTER(GlobalData& dst, TileSrc& src, TileInd& indexes, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)Oob;
    ::pto::mocker::RecordTableTransfer<true, Mode, Atomic, Conflict>(dst, src, indexes);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TNEG(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TNEG, dst, src);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPANDDIV(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLEXPANDDIV, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPANDMUL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLEXPANDMUL, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPANDADD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLEXPANDADD, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPANDMAX(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLEXPANDMAX, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPANDMIN(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLEXPANDMIN, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPANDSUB(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TCOLEXPANDSUB, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCOLEXPANDEXPDIF(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TCOLEXPANDEXPDIF, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename TileDataPara, typename... WaitEvents>
PTO_INST RecordEvent
TDEQUANT(TileDataDst& dst, TileDataSrc& src, TileDataPara& scale, TileDataPara& offset, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TDEQUANT, dst, src, scale, offset);
    return RecordEvent{};
}

template <
    auto PrecisionType = RemAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1,
    typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TREM(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_T(TREM, PTO_TEMPLATE_ARGS(PrecisionType), dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TFMOD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TFMOD, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TCMPS(TileDataDst& dst, TileDataSrc& src0, typename TileDataSrc::DType src1, CmpMode mode, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::HasExplicitComparisonCodegen()) {
        RECORD_INSTR_ONLY(TCMPS, dst, src0, src1, mode, ::pto::mocker::ComparisonGeometryTag(dst, src0, src1, mode));
        return RecordEvent{};
    }
    using SrcType = typename TileDataSrc::DType;
    if constexpr (::pto::mocker::IsObservableScalarComparisonType<SrcType>()) {
        if (::pto::mocker::UseObservableComparison(dst, src0) &&
            !::pto::mocker::PreserveLegacyScalarComparison(dst, src0, src1, mode)) {
            RECORD_INSTR_ONLY(
                TCMPS, dst, src0, src1, mode, ::pto::mocker::ComparisonGeometryTag(dst, src0, src1, mode));
            return RecordEvent{};
        }
    }
    if constexpr (std::is_same_v<SrcType, int64_t> || std::is_same_v<SrcType, uint64_t>) {
        // An explicit A5 comparison declaration has already been handled above.
        ::pto::mocker::RecordUnsupportedInstr("TCMPS", dst);
    } else if constexpr (std::is_same_v<SrcType, bfloat16_t> && !std::is_same_v<bfloat16_t, half>) {
        // The A2/A3 mock cannot instantiate native BF16. Only the guarded A5
        // metadata route above can describe this host type; unsupported native
        // compilation paths deliberately return no prediction.
        ::pto::mocker::PtoInstrScope scope("TCMPS");
        scope.Finish();
    } else if constexpr (
        std::is_same_v<SrcType, int8_t> || std::is_same_v<SrcType, uint8_t> || std::is_same_v<SrcType, uint32_t>) {
        // These A5 source types cannot instantiate the A2/A3 mock lowering.
        // Keep the existing calibrated backend, without inventing a mock cost.
        // This bridge covers the measured immediate-EQ, full row-major fixture.
        ::pto::mocker::PtoInstrScope scope("TCMPS");
        scope.Finish();
        if constexpr (
            TileDataDst::Loc == TileType::Vec && TileDataSrc::Loc == TileType::Vec && TileDataDst::isRowMajor &&
            TileDataSrc::isRowMajor && std::is_same_v<typename TileDataDst::DType, uint8_t>) {
            if (::pto::mocker::MatchesLegacyScalarComparisonFixture(dst, src0, src1, mode)) {
                ::RecordInstrFromFirst("TCMPS", dst, src0, src1, mode);
            }
        }
    } else {
        MAP_INSTR_IMPL(TCMPS, dst, src0, src1, mode);
    }
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1,
    typename = std::void_t<typename TileDataSrc1::DType>, typename... WaitEvents>
PTO_INST RecordEvent
TCMPS(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, CmpMode mode, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::UseObservableComparison(dst, src0)) {
        RECORD_INSTR_ONLY(TCMPS, dst, src0, src1, mode, ::pto::mocker::ComparisonGeometryTag(dst, src0, src1, mode));
        return RecordEvent{};
    }
    using T = typename TileDataSrc0::DType;
    if constexpr (
        std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t> || std::is_same_v<T, uint32_t> ||
        std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t> ||
        (std::is_same_v<T, bfloat16_t> && !std::is_same_v<bfloat16_t, half>)) {
        // These A5-only types cannot instantiate the A2/A3 mock implementation.
        ::pto::mocker::RecordUnsupportedInstr("TCMPS", dst);
    } else {
        MAP_INSTR_IMPL(TCMPS, dst, src0, src1, mode);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TCMP(TileDataDst& dst, TileDataSrc& src0, TileDataSrc& src1, CmpMode cmpMode, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::UseObservableComparison<true>(dst, src0)) {
        RECORD_INSTR_ONLY(
            TCMP, dst, src0, src1, cmpMode, ::pto::mocker::ComparisonGeometryTag(dst, src0, src1, cmpMode));
        return RecordEvent{};
    }
    using SrcType = typename TileDataSrc::DType;
    if constexpr (
        !std::is_same_v<SrcType, half> && !std::is_same_v<SrcType, float> && !std::is_same_v<SrcType, int32_t>) {
        // TCMP on the A2/A3 mock accepts only half, float and int32_t.
        ::pto::mocker::RecordUnsupportedInstr("TCMP", dst);
    } else {
        MAP_INSTR_IMPL(TCMP, dst, src0, src1, cmpMode);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCONCAT(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::PtoInstrScope scope("TCONCAT");
    TCONCAT_IMPL(dst, src0, src1);
    scope.Finish();
    const auto& tr = ::pto::mocker::GetTrace().executed_pto;
    const bool scalarFallback = !::pto::mocker::IsA5SequenceFit() && !tr.empty() && tr.back().cce_calls.empty();
    if (scalarFallback) {
        ::RecordInstrFromFirst("TCONCAT", dst, src0, src1, ::pto::mocker::A5SequenceFitTag{"a2a3_concat_scalar"});
    } else {
        ::RecordInstrFromFirst("TCONCAT", dst, src0, src1);
    }
    return RecordEvent{};
}

template <typename TileData, typename GlobalData, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::TryRecordA5Store<TStoreL2Hint::NormalFirstVictim, AtomicType::AtomicNone, true>(dst, src)) {
        return RecordEvent{};
    }
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, AtomicType::AtomicNone), dst, src);
    return RecordEvent{};
}

// UF-aware overload: allow selecting unit-flag phase while keeping the TSTORE name.
template <STPhase Phase, typename TileData, typename GlobalData, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, AtomicType::AtomicNone, Phase), dst, src);
    return RecordEvent{};
}

template <typename TileData, typename GlobalData, AtomicType atomicType, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::TryRecordA5Store<TStoreL2Hint::NormalFirstVictim, atomicType, false>(dst, src)) {
        return RecordEvent{};
    }
    if constexpr (
        atomicType == AtomicType::AtomicAdd &&
        !::pto::mocker::IsA5ValidStoreAtomicAddDType<typename GlobalData::RawDType>()) {
        ::pto::mocker::RecordUnsupportedInstr("TSTORE", dst);
    } else {
        MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType), dst, src);
    }
    return RecordEvent{};
}

template <STPhase Phase, typename TileData, typename GlobalData, AtomicType atomicType, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, Phase), dst, src);
    return RecordEvent{};
}

template <
    typename TileData, typename GlobalData, AtomicType atomicType = AtomicType::AtomicNone, ReluPreMode reluPreMode,
    typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, reluPreMode), dst, src);
    return RecordEvent{};
}

template <
    STPhase Phase, typename TileData, typename GlobalData, AtomicType atomicType = AtomicType::AtomicNone,
    ReluPreMode reluPreMode, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, reluPreMode, Phase), dst, src);
    return RecordEvent{};
}

template <
    typename TileData, typename GlobalData, AtomicType atomicType = AtomicType::AtomicNone,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, uint64_t preQuantScalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, reluPreMode), dst, src, preQuantScalar);
    return RecordEvent{};
}

template <
    STPhase Phase, typename TileData, typename GlobalData, AtomicType atomicType = AtomicType::AtomicNone,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, uint64_t preQuantScalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, reluPreMode, Phase), dst, src, preQuantScalar);
    return RecordEvent{};
}

namespace detail {
template <
    AtomicType atomicType, ReluPreMode reluPreMode, STPhase Phase = STPhase::Unspecified, typename TileData,
    typename GlobalData, typename FpTileData, typename... WaitEvents>
inline RecordEvent RecordFpStore(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const auto tag = ::pto::mocker::FpStoreFitTag<atomicType, reluPreMode>(dst, src, fp);
        RECORD_INSTR_ONLY(TSTORE, dst, src, fp, tag);
        return RecordEvent{};
    }
#if defined(PTO_NPU_ARCH_A2A3)
    // A2/A3 quantized float stores only accept byte outputs. Avoid instantiating
    // that intrinsic for the A5-only float-to-half path in the shared host build.
    if constexpr (
        std::is_same_v<typename TileData::DType, float> && std::is_same_v<typename GlobalData::RawDType, half>) {
        RECORD_INSTR_ONLY(TSTORE, dst, src, fp);
    } else if constexpr (Phase == STPhase::Unspecified) {
        MAP_INSTR_IMPL_T(
            TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, FpTileData, atomicType, reluPreMode), dst, src, fp);
    } else {
        MAP_INSTR_IMPL_T(
            TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, FpTileData, atomicType, reluPreMode, Phase), dst, src, fp);
    }
#else
    (void)Phase;
    RECORD_INSTR_ONLY(TSTORE, dst, src, fp);
#endif
    return RecordEvent{};
}
} // namespace detail

template <
    typename TileData, typename GlobalData, typename FpTileData, AtomicType atomicType = AtomicType::AtomicNone,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events)
{
    return detail::RecordFpStore<atomicType, reluPreMode>(dst, src, fp, events...);
}

template <
    STPhase Phase, typename TileData, typename GlobalData, typename FpTileData,
    AtomicType atomicType = AtomicType::AtomicNone, ReluPreMode reluPreMode = ReluPreMode::NoRelu,
    typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events)
{
    return detail::RecordFpStore<atomicType, reluPreMode, Phase>(dst, src, fp, events...);
}

template <
    typename TileData, typename GlobalData, typename FpTileData, AtomicType atomicType = AtomicType::AtomicNone,
    ReluPreMode reluPreMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TSTORE_FP(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events)
{
    return detail::RecordFpStore<atomicType, reluPreMode>(dst, src, fp, events...);
}

template <
    STPhase Phase, typename TileData, typename GlobalData, typename FpTileData,
    AtomicType atomicType = AtomicType::AtomicNone, ReluPreMode reluPreMode = ReluPreMode::NoRelu,
    typename... WaitEvents, std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TSTORE_FP(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events)
{
    return detail::RecordFpStore<atomicType, reluPreMode, Phase>(dst, src, fp, events...);
}

template <TStoreL2Hint l2Control, typename TileData, typename GlobalData, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    if (::pto::mocker::TryRecordA5Store<l2Control, AtomicType::AtomicNone, true>(dst, src)) {
        return {};
    }
#if PTO_FORWARD_L2HINT_TO_IMPL
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, AtomicType::AtomicNone, STPhase::Unspecified, l2Control), dst,
        src);
#else
    (void)static_cast<uint8_t>(l2Control);
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData), dst, src);
#endif
    return {};
}

template <TStoreL2Hint l2Control, STPhase Phase, typename TileData, typename GlobalData, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
#if PTO_FORWARD_L2HINT_TO_IMPL
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, AtomicType::AtomicNone, Phase, l2Control), dst, src);
#else
    (void)static_cast<uint8_t>(l2Control);
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, AtomicType::AtomicNone, Phase), dst, src);
#endif
    return {};
}

template <TStoreL2Hint l2Control, typename TileData, typename GlobalData, AtomicType atomicType, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    if (::pto::mocker::TryRecordA5Store<l2Control, atomicType, false>(dst, src)) {
        return {};
    }
    if constexpr (
        atomicType == AtomicType::AtomicAdd &&
        !::pto::mocker::IsA5ValidStoreAtomicAddDType<typename GlobalData::RawDType>()) {
        ::pto::mocker::RecordUnsupportedInstr("TSTORE", dst);
    } else {
#if PTO_FORWARD_L2HINT_TO_IMPL
        MAP_INSTR_IMPL_T(
            TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, STPhase::Unspecified, l2Control), dst, src);
#else
        (void)static_cast<uint8_t>(l2Control);
        MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType), dst, src);
#endif
    }
    return {};
}

template <
    TStoreL2Hint l2Control, STPhase Phase, typename TileData, typename GlobalData, AtomicType atomicType,
    typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
#if PTO_FORWARD_L2HINT_TO_IMPL
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, Phase, l2Control), dst, src);
#else
    (void)static_cast<uint8_t>(l2Control);
    MAP_INSTR_IMPL_T(TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, atomicType, Phase), dst, src);
#endif
    return {};
}

template <
    TStoreL2Hint l2Control, typename TileData, typename GlobalData, typename FpTileData,
    AtomicType atomicType = AtomicType::AtomicNone, ReluPreMode reluPreMode = ReluPreMode::NoRelu,
    typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
#if PTO_FORWARD_L2HINT_TO_IMPL
#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3) || defined(__CPU_SIM)
    MAP_INSTR_IMPL_T(
        TSTORE,
        PTO_TEMPLATE_ARGS(TileData, GlobalData, FpTileData, atomicType, reluPreMode, STPhase::Unspecified, l2Control),
        dst, src, fp);
#else
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, FpTileData, atomicType, reluPreMode, l2Control), dst, src, fp);
#endif
#else
    (void)static_cast<uint8_t>(l2Control);
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, FpTileData, atomicType, reluPreMode), dst, src, fp);
#endif
    return {};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3) || defined(PTO_NPU_ARCH_KIRIN9030) || \
    defined(PTO_NPU_ARCH_KIRIN9050) || defined(__CPU_SIM)
template <
    TStoreL2Hint l2Control, STPhase Phase, typename TileData, typename GlobalData, typename FpTileData,
    AtomicType atomicType = AtomicType::AtomicNone, ReluPreMode reluPreMode = ReluPreMode::NoRelu,
    typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
#if PTO_FORWARD_L2HINT_TO_IMPL
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, FpTileData, atomicType, reluPreMode, Phase, l2Control), dst,
        src, fp);
#else
    (void)static_cast<uint8_t>(l2Control);
    MAP_INSTR_IMPL_T(
        TSTORE, PTO_TEMPLATE_ARGS(TileData, GlobalData, FpTileData, atomicType, reluPreMode, Phase), dst, src, fp);
#endif
    return {};
}
#endif

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TDIV(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR(TDIV, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TSHL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TSHL, dst, src0, src1, ::pto::mocker::DenseSequenceTag(dst, src0, src1));
    } else {
        PTO_MAP_VECTOR(TSHL, dst, src0, src1);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TSHR(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TSHR, dst, src0, src1, ::pto::mocker::DenseSequenceTag(dst, src0, src1));
    } else {
        PTO_MAP_VECTOR(TSHR, dst, src0, src1);
    }
    return RecordEvent{};
}

template <typename TileData, typename... WaitEvents>
PTO_INST RecordEvent TAND(TileData& dst, TileData& src0, TileData& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TAND, dst, src0, src1);
    return RecordEvent{};
}

template <typename TileData, typename... WaitEvents>
PTO_INST RecordEvent TOR(TileData& dst, TileData& src0, TileData& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TOR, dst, src0, src1);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TXOR(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TXOR, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TLOG(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TLOG, dst, src);
    return RecordEvent{};
}

template <
    auto PrecisionType = RecipAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent TRECIP(TileDataDst& dst, TileDataSrc& src, WaitEvents&... events)
{
    constexpr int kReciprocalNumerator = 1;
    ::pto::detail::PtoWaitEvents(events...);
    // TRECIP lowers to TDIVS, but it is still one public TRECIP instruction.
    // Preserve the public opcode in both traces so consumers can retrieve its
    // cycle instead of silently observing zero records named TRECIP.
    if constexpr (::pto::mocker::A5OnlyVectorForm<typename TileDataSrc::DType>(
                      ::pto::mocker::lightweight::PtoOpcode::TRECIP)) {
        PTO_RECORD_A5_VECTOR(TRECIP, dst, src);
    } else {
        ::pto::mocker::PtoInstrScope scope("TRECIP");
        TDIVS_IMPL<static_cast<DivAlgorithm>(PrecisionType)>(dst, kReciprocalNumerator, src);
        scope.Finish();
        ::RecordInstrFromFirst("TRECIP", dst, src);
    }
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TPRELU(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TPRELU, dst, src0, src1, tmp);
    return RecordEvent{};
}

template <
    PrintFormat Format = PrintFormat::Width8_Precision4, typename TileData, typename... WaitEvents,
    std::enable_if_t<all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TPRINT(TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::RecordDebugPrint<Format>(src);
    return RecordEvent{};
}

template <
    PrintFormat Format = PrintFormat::Width8_Precision4, typename TileData, typename GlobalData, typename... WaitEvents,
    std::enable_if_t<is_tile_data_v<TileData> && is_global_data_v<GlobalData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TPRINT(TileData& src, GlobalData& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)tmp;
    ::pto::mocker::RecordDebugPrint<Format>(src);
    return RecordEvent{};
}

template <typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent TMATMUL(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL(TMATMUL, cMatrix, aMatrix, bMatrix);
    } else if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TMATMUL, cMatrix, aMatrix, bMatrix, ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, false));
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TMATMUL", cMatrix);
    }
    return RecordEvent{};
}

template <
    typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight, typename TileRightScale,
    typename... WaitEvents>
PTO_INST RecordEvent TGEMV_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(TGEMV_MX, true, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix);
    return {};
}

template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight,
    typename TileRightScale, typename... WaitEvents>
PTO_INST RecordEvent TGEMV_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(TGEMV_MX, true, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix);
    return {};
}

template <
    typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight, typename TileRightScale,
    typename... WaitEvents>
PTO_INST RecordEvent TGEMV_MX(
    TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix,
    TileRightScale& bScaleMatrix, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TGEMV_MX, true, cOutMatrix, aMatrix, bMatrix, cOutMatrix, cInMatrix, aMatrix, aScaleMatrix, bMatrix,
        bScaleMatrix);
    return {};
}

template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight,
    typename TileRightScale, typename... WaitEvents>
PTO_INST RecordEvent TGEMV_MX(
    TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix,
    TileRightScale& bScaleMatrix, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TGEMV_MX, true, cOutMatrix, aMatrix, bMatrix, cOutMatrix, cInMatrix, aMatrix, aScaleMatrix, bMatrix,
        bScaleMatrix);
    return {};
}

template <
    typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight, typename TileRightScale,
    typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent TGEMV_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    TileBias& biasData, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TGEMV_MX, true, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix, biasData);
    return {};
}

template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight,
    typename TileRightScale, typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent TGEMV_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    TileBias& biasData, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TGEMV_MX, true, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix, biasData);
    return {};
}

template <
    typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight, typename TileRightScale,
    typename... WaitEvents>
PTO_INST RecordEvent TMATMUL_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TMATMUL_MX, false, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix);
    return {};
}

// UF-aware overload enabling unit-flag selection via AccPhase while retaining the TMATMUL name.
template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight,
    typename TileRightScale, typename... WaitEvents>
PTO_INST RecordEvent TMATMUL_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TMATMUL_MX, false, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix);
    return {};
}

template <
    typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight, typename TileRightScale,
    typename... WaitEvents>
PTO_INST RecordEvent TMATMUL_MX(
    TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix,
    TileRightScale& bScaleMatrix, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TMATMUL_MX, false, cOutMatrix, aMatrix, bMatrix, cOutMatrix, cInMatrix, aMatrix, aScaleMatrix, bMatrix,
        bScaleMatrix);
    return {};
}

template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight,
    typename TileRightScale, typename... WaitEvents>
PTO_INST RecordEvent TMATMUL_MX(
    TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix,
    TileRightScale& bScaleMatrix, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TMATMUL_MX, false, cOutMatrix, aMatrix, bMatrix, cOutMatrix, cInMatrix, aMatrix, aScaleMatrix, bMatrix,
        bScaleMatrix);
    return {};
}

template <
    typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight, typename TileRightScale,
    typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent TMATMUL_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    TileBias& biasData, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TMATMUL_MX, false, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix, biasData);
    return {};
}

template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileLeftScale, typename TileRight,
    typename TileRightScale, typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent TMATMUL_MX(
    TileRes& cMatrix, TileLeft& aMatrix, TileLeftScale& aScaleMatrix, TileRight& bMatrix, TileRightScale& bScaleMatrix,
    TileBias& biasData, WaitEvents&... events)
{
    detail::PtoWaitEvents(events...);
    PTO_RECORD_A5_MX(
        TMATMUL_MX, false, cMatrix, aMatrix, bMatrix, cMatrix, aMatrix, aScaleMatrix, bMatrix, bScaleMatrix, biasData);
    return {};
}

// UF-aware overload enabling unit-flag selection via AccPhase while retaining the TMATMUL name.
template <AccPhase Phase, typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent TMATMUL(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL_T(TMATMUL, PTO_TEMPLATE_ARGS(Phase), cMatrix, aMatrix, bMatrix);
    } else if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TMATMUL, cMatrix, aMatrix, bMatrix, ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, false));
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TMATMUL", cMatrix);
    }
    return RecordEvent{};
}

template <typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent
TMATMUL_ACC(TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TMATMUL_ACC, cOutMatrix, cInMatrix, aMatrix, bMatrix,
            ::pto::mocker::MatrixFitShape(cOutMatrix, aMatrix, bMatrix, false));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL(TMATMUL_ACC, cOutMatrix, cInMatrix, aMatrix, bMatrix);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TMATMUL_ACC", cOutMatrix);
    }
    return RecordEvent{};
}

// UF-aware overloads for TMATMUL_ACC: explicit input/output or shared accumulator tile.
template <AccPhase Phase, typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent
TMATMUL_ACC(TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TMATMUL_ACC, cOutMatrix, cInMatrix, aMatrix, bMatrix,
            ::pto::mocker::MatrixFitShape(cOutMatrix, aMatrix, bMatrix, false));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL_T(TMATMUL_ACC, PTO_TEMPLATE_ARGS(Phase), cOutMatrix, cInMatrix, aMatrix, bMatrix);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TMATMUL_ACC", cOutMatrix);
    }
    return RecordEvent{};
}

template <
    AccPhase Phase = AccPhase::Unspecified, typename TileRes, typename TileLeft, typename TileRight,
    typename... WaitEvents>
PTO_INST RecordEvent TMATMUL_ACC(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TMATMUL_ACC, cMatrix, aMatrix, bMatrix, ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, false));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL_T(TMATMUL_ACC, PTO_TEMPLATE_ARGS(Phase), cMatrix, aMatrix, bMatrix);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TMATMUL_ACC", cMatrix);
    }
    return RecordEvent{};
}

template <typename TileRes, typename TileLeft, typename TileRight, typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent
TMATMUL_BIAS(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, TileBias& biasData, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TMATMUL_BIAS, cMatrix, aMatrix, bMatrix, biasData,
            ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, false));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL(TMATMUL_BIAS, cMatrix, aMatrix, bMatrix, biasData);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TMATMUL_BIAS", cMatrix);
    }
    return RecordEvent{};
}

// UF-aware overload enabling unit-flag selection for bias matmul while keeping the TMATMUL_BIAS name.
template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileRight, typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent
TMATMUL_BIAS(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, TileBias& biasData, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TMATMUL_BIAS, cMatrix, aMatrix, bMatrix, biasData,
            ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, false));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL_T(TMATMUL_BIAS, PTO_TEMPLATE_ARGS(Phase), cMatrix, aMatrix, bMatrix, biasData);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TMATMUL_BIAS", cMatrix);
    }
    return RecordEvent{};
}

template <typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent TGEMV(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TGEMV, cMatrix, aMatrix, bMatrix, ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, true));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL(TGEMV, cMatrix, aMatrix, bMatrix);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TGEMV", cMatrix);
    }
    return RecordEvent{};
}

template <AccPhase Phase, typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent TGEMV(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TGEMV, cMatrix, aMatrix, bMatrix, ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, true));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL_T(TGEMV, PTO_TEMPLATE_ARGS(Phase), cMatrix, aMatrix, bMatrix);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TGEMV", cMatrix);
    }
    return RecordEvent{};
}

template <typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent
TGEMV_ACC(TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TGEMV_ACC, cOutMatrix, cInMatrix, aMatrix, bMatrix,
            ::pto::mocker::MatrixFitShape(cOutMatrix, aMatrix, bMatrix, true));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL(TGEMV_ACC, cOutMatrix, cInMatrix, aMatrix, bMatrix);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TGEMV_ACC", cOutMatrix);
    }
    return RecordEvent{};
}

template <AccPhase Phase, typename TileRes, typename TileLeft, typename TileRight, typename... WaitEvents>
PTO_INST RecordEvent
TGEMV_ACC(TileRes& cOutMatrix, TileRes& cInMatrix, TileLeft& aMatrix, TileRight& bMatrix, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TGEMV_ACC, cOutMatrix, cInMatrix, aMatrix, bMatrix,
            ::pto::mocker::MatrixFitShape(cOutMatrix, aMatrix, bMatrix, true));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL_T(TGEMV_ACC, PTO_TEMPLATE_ARGS(Phase), cOutMatrix, cInMatrix, aMatrix, bMatrix);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TGEMV_ACC", cOutMatrix);
    }
    return RecordEvent{};
}

template <typename TileRes, typename TileLeft, typename TileRight, typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent
TGEMV_BIAS(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, TileBias& biasData, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TGEMV_BIAS, cMatrix, aMatrix, bMatrix, biasData,
            ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, true));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL(TGEMV_BIAS, cMatrix, aMatrix, bMatrix, biasData);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TGEMV_BIAS", cMatrix);
    }
    return RecordEvent{};
}

template <
    AccPhase Phase, typename TileRes, typename TileLeft, typename TileRight, typename TileBias, typename... WaitEvents>
PTO_INST RecordEvent
TGEMV_BIAS(TileRes& cMatrix, TileLeft& aMatrix, TileRight& bMatrix, TileBias& biasData, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TGEMV_BIAS, cMatrix, aMatrix, bMatrix, biasData,
            ::pto::mocker::MatrixFitShape(cMatrix, aMatrix, bMatrix, true));
    } else if constexpr (::pto::mocker::kLegacyMadTypes<TileLeft, TileRight>) {
        MAP_INSTR_IMPL_T(TGEMV_BIAS, PTO_TEMPLATE_ARGS(Phase), cMatrix, aMatrix, bMatrix, biasData);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TGEMV_BIAS", cMatrix);
    }
    return RecordEvent{};
}

template <
    typename DstTileData, typename TmpTileData, typename Src0TileData, typename Src1TileData, typename Src2TileData,
    typename Src3TileData, bool exhausted, typename... WaitEvents>
PTO_INST RecordEvent TMRGSORT(
    DstTileData& dst, MrgSortExecutedNumList& executedNumList, TmpTileData& tmp, Src0TileData& src0, Src1TileData& src1,
    Src2TileData& src2, Src3TileData& src3, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TMRGSORT,
        PTO_TEMPLATE_ARGS(DstTileData, TmpTileData, Src0TileData, Src1TileData, Src2TileData, Src3TileData, exhausted),
        dst, executedNumList, tmp, src0, src1, src2, src3);
    return RecordEvent{};
}

template <
    typename DstTileData, typename TmpTileData, typename Src0TileData, typename Src1TileData, typename Src2TileData,
    bool exhausted, typename... WaitEvents>
PTO_INST RecordEvent TMRGSORT(
    DstTileData& dst, MrgSortExecutedNumList& executedNumList, TmpTileData& tmp, Src0TileData& src0, Src1TileData& src1,
    Src2TileData& src2, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TMRGSORT, PTO_TEMPLATE_ARGS(DstTileData, TmpTileData, Src0TileData, Src1TileData, Src2TileData, exhausted), dst,
        executedNumList, tmp, src0, src1, src2);
    return RecordEvent{};
}

template <
    typename DstTileData, typename TmpTileData, typename Src0TileData, typename Src1TileData, bool exhausted,
    typename... WaitEvents>
PTO_INST RecordEvent TMRGSORT(
    DstTileData& dst, MrgSortExecutedNumList& executedNumList, TmpTileData& tmp, Src0TileData& src0, Src1TileData& src1,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TMRGSORT, PTO_TEMPLATE_ARGS(DstTileData, TmpTileData, Src0TileData, Src1TileData, exhausted), dst,
        executedNumList, tmp, src0, src1);
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TMRGSORT(DstTileData& dst, SrcTileData& src, uint32_t blockLen, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TMRGSORT, dst, src, blockLen);
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent
TEXTRACT(DstTileData& dst, SrcTileData& src, uint16_t indexRow = 0, uint16_t indexCol = 0, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (is_conv_tile_v<DstTileData> || is_conv_tile_v<SrcTileData>) {
        MAP_INSTR_IMPL(TEXTRACT, dst, src, indexRow, indexCol);
    } else if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TEXTRACT, dst, src, indexRow, indexCol, ::pto::mocker::SliceFitTag(dst, src, indexRow, indexCol));
    } else if constexpr (
        DstTileData::Loc == TileType::Vec && SrcTileData::Loc == TileType::Vec && DstTileData::isRowMajor &&
        SrcTileData::isRowMajor && sizeof(typename DstTileData::DType) == sizeof(uint8_t) &&
        DstTileData::ValidCol == DYNAMIC) {
        // A2/A3 ND slices require a statically even byte width.
        ::pto::mocker::RecordUnsupportedInstr("TEXTRACT", dst);
    } else {
        MAP_INSTR_IMPL(TEXTRACT, dst, src, indexRow, indexCol);
    }
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, typename... WaitEvents>
PTO_INST RecordEvent
TEXTRACT(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode), dst, src, indexRow, indexCol);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents>
PTO_INST RecordEvent
TEXTRACT(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode, Phase), dst, src, indexRow, indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint16_t indexRow, uint16_t indexCol,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode), dst, src, preQuantScalar, indexRow, indexCol);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint16_t indexRow, uint16_t indexCol,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode, Phase), dst, src, preQuantScalar, indexRow,
        indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TEXTRACT(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode), dst, src, fp, indexRow, indexCol);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TEXTRACT(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode, Phase), dst, src, fp, indexRow,
        indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents, std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TEXTRACT_FP(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const auto tag = ::pto::mocker::FpSliceFitTag<false, reluMode>(dst, src, fp, indexRow, indexCol);
        RECORD_INSTR_ONLY(TEXTRACT, dst, tag);
    } else {
#if defined(PTO_NPU_ARCH_A2A3)
        // The A5 formula harness also compiles against A2/A3 stubs. Its Vec
        // destination must not instantiate the A2/A3 Acc-to-Mat implementation.
        if constexpr (DstTileData::Loc == TileType::Mat) {
#endif
            MAP_INSTR_IMPL_T(
                TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode), dst, src, fp, indexRow,
                indexCol);
#if defined(PTO_NPU_ARCH_A2A3)
        } else {
            RECORD_INSTR_ONLY(TEXTRACT, dst, ::pto::mocker::A5SequenceFitTag{"unsupported_fp_slice"});
        }
#endif
    }
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TEXTRACT_FP(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TEXTRACT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode, Phase), dst, src, fp, indexRow,
        indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TEXTRACT(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)mode;
    RECORD_INSTR_ONLY(TEXTRACT, dst, src, fp, indexRow, indexCol);
    return RecordEvent{};
}

template <
    typename TileData, typename ConvTileData, SetFmatrixMode FmatrixMode = SetFmatrixMode::FMATRIX_A_MANUAL,
    typename... WaitEvents>
PTO_INST RecordEvent
TIMG2COL(TileData& dst, ConvTileData& src, uint16_t posM = 0, uint16_t posK = 0, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        auto tag = ::pto::mocker::ImageFitTag<FmatrixMode>(dst, src, posM, posK);
        if (tag.key == "unsupported_image") {
            tag = ::pto::mocker::CompactImageFitTag<FmatrixMode>(dst, src, posM, posK);
        }
        RECORD_INSTR_ONLY(TIMG2COL, dst, tag);
        if constexpr (FmatrixMode == SetFmatrixMode::FMATRIX_B_AUTO) {
            ::pto::mocker::ImageManualFitState() = {};
        }
    } else {
        if constexpr (TileData::isRowMajor) {
            const auto compactTag = ::pto::mocker::CompactImageFitTag<FmatrixMode>(dst, src, posM, posK);
            if (compactTag.key != "unsupported_image") {
                ::pto::mocker::PtoInstrScope scope("TIMG2COL");
                TIMG2COL_IMPL<TileData, ConvTileData, FmatrixMode>(dst, src, posM, posK);
                scope.Finish();
                ::RecordInstrFromFirst("TIMG2COL", dst, src, posM, posK, compactTag);
            } else {
                MAP_INSTR_IMPL_T(
                    TIMG2COL, PTO_TEMPLATE_ARGS(TileData, ConvTileData, FmatrixMode), dst, src, posM, posK);
            }
        } else {
            ::pto::mocker::RecordUnsupportedInstr("TIMG2COL", dst);
        }
    }
    return RecordEvent{};
}

template <typename FpTileData, typename... WaitEvents>
PTO_INST RecordEvent SET_QUANT_VECTOR(FpTileData& fpTile, WaitEvents&... events)
{
    constexpr int kMeasuredScaleElements = 128;
    constexpr uintptr_t kMinMeasuredScaleAddress = 1024;
    constexpr uintptr_t kMaxMeasuredScaleAddress = 3072;
    constexpr uintptr_t kScaleAddressAlignmentBytes = 128;
    detail::PtoWaitEvents(events...);
    using F = std::remove_cvref_t<FpTileData>;
    bool supported = false;
#ifndef __PTO_AUTO__
    if constexpr (
        std::is_same_v<typename F::DType, uint64_t> && F::Loc == TileType::Scaling && F::isRowMajor &&
        F::SFractal == SLayout::NoneBox && F::Rows == 1 && F::Cols == kMeasuredScaleElements &&
        F::RowStride == kMeasuredScaleElements) {
        // In the costmodel's NPU TASSIGN implementation, a nonzero explicit
        // address is preserved as a pointer value. Unassigned tiles instead
        // allocate host storage in data(); these are outside this measured domain.
        const auto address = reinterpret_cast<std::uintptr_t>(fpTile.data());
        supported = fpTile.GetValidRow() == 1 && fpTile.GetValidCol() == kMeasuredScaleElements &&
                    address >= kMinMeasuredScaleAddress && address <= kMaxMeasuredScaleAddress &&
                    address % kScaleAddressAlignmentBytes == 0;
    }
#endif
    if (::pto::mocker::IsA5SequenceFit()) {
        const pto::mocker::A5SequenceFitTag tag{
            supported ? "quant_vector_scaling_u64_128" : "unsupported_quant_vector"};
        RECORD_INSTR_ONLY(SET_QUANT_VECTOR, fpTile, tag);
        return RecordEvent{};
    }
#if defined(PTO_NPU_ARCH_A2A3) && !defined(__PTO_AUTO__)
    if constexpr (
        (std::is_same_v<typename F::DType, uint64_t> || std::is_same_v<typename F::DType, int64_t>) &&
        F::Loc == TileType::Scaling && F::isRowMajor && F::SFractal == SLayout::NoneBox && F::Rows == 1) {
        if (fpTile.GetValidRow() == 1 && fpTile.GetValidCol() >= 1) {
            constexpr uint64_t kAddrShift = 7;
            constexpr uint64_t kFpcBitOffset = 8;
            const auto address = reinterpret_cast<uintptr_t>(fpTile.data());
            ::pto::mocker::PtoInstrScope scope("SET_QUANT_VECTOR");
            set_fpc((static_cast<uint64_t>(address) >> kAddrShift) << kFpcBitOffset);
            scope.Finish();
            ::RecordInstrFromFirst("SET_QUANT_VECTOR", fpTile, ::pto::mocker::A5SequenceFitTag{"a2a3_quant_vector"});
            return RecordEvent{};
        }
    }
#endif
    ::pto::mocker::RecordUnsupportedInstr("SET_QUANT_VECTOR", fpTile);
    return RecordEvent{};
}

template <typename OutType, typename... WaitEvents>
PTO_INST RecordEvent SET_QUANT_SCALAR(float preQuantScalar, WaitEvents&... events)
{
    constexpr float kMinMeasuredScale = 0.5f;
    constexpr float kMaxMeasuredScale = 7.0f;
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        // Positive finite scales in the measured half-output domain. Comparisons also reject NaN/Inf.
        const bool supported =
            std::is_same_v<OutType, half> && preQuantScalar >= kMinMeasuredScale && preQuantScalar <= kMaxMeasuredScale;
        const ::pto::mocker::A5SequenceFitTag tag{
            supported ? "quant_scalar_half_positive" : "unsupported_quant_scalar"};
        RECORD_INSTR_ONLY(SET_QUANT_SCALAR, preQuantScalar, tag);
        return RecordEvent{};
    }
#if defined(PTO_NPU_ARCH_A2A3)
    if constexpr (
        std::is_same_v<OutType, half> || std::is_same_v<OutType, bfloat16_t> || std::is_same_v<OutType, int16_t> ||
        std::is_same_v<OutType, int8_t> || std::is_same_v<OutType, uint8_t>) {
        if (std::isfinite(preQuantScalar) && preQuantScalar > 0.0f) {
            ::pto::mocker::PtoInstrScope scope("SET_QUANT_SCALAR");
            SET_QUANT_SCALAR_IMPL<OutType>(preQuantScalar);
            scope.Finish();
            ::RecordInstrFromFirst(
                "SET_QUANT_SCALAR", preQuantScalar, ::pto::mocker::A5SequenceFitTag{"a2a3_quant_scalar"});
            return RecordEvent{};
        }
    }
#endif
    ::pto::mocker::RecordUnsupportedInstr("SET_QUANT_SCALAR");
    return RecordEvent{};
}

template <typename ConvTileData, SetFmatrixMode FmatrixMode = SetFmatrixMode::FMATRIX_A_MANUAL, typename... WaitEvents>
PTO_INST RecordEvent SETFMATRIX(ConvTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (FmatrixMode == SetFmatrixMode::FMATRIX_B_MANUAL) {
        auto& state = ::pto::mocker::ImageManualFitState();
        state.fmapH = src.GetFmapH();
        state.fmapW = src.GetFmapW();
        state.zeroPadding = true;
        for (int i = 0; i < ::pto::mocker::kImagePaddingSides; ++i) {
            state.zeroPadding = state.zeroPadding && src.GetPadList(i) == 0;
        }
    }
    PTO_RECORD_IMG2COL_CFG(SETFMATRIX, kImageConfigFmapWidth, ConvTileData, FmatrixMode, src);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A2A3) || defined(PTO_NPU_ARCH_A5)
template <typename ConvTileData, SetFmatrixMode FmatrixMode = SetFmatrixMode::FMATRIX_A_MANUAL, typename... WaitEvents>
PTO_INST RecordEvent SET_IMG2COL_RPT(ConvTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (FmatrixMode == SetFmatrixMode::FMATRIX_B_MANUAL) {
        auto& state = ::pto::mocker::ImageManualFitState();
        state.repeatOne = src.GetRepeatTime() == 1 &&
                          src.GetRepeatMode() == ::pto::mocker::kImageCalibratedRepeatMode &&
                          src.GetRepeatStride() == 0 && src.GetDstMposition() == 0;
        state.dstStride = src.GetDstStride();
    }
    PTO_RECORD_IMG2COL_CFG(SET_IMG2COL_RPT, kImageConfigDstStride, ConvTileData, FmatrixMode, src);
    return RecordEvent{};
}

template <typename ConvTileData, SetFmatrixMode FmatrixMode = SetFmatrixMode::FMATRIX_A_MANUAL, typename... WaitEvents>
PTO_INST RecordEvent SET_IMG2COL_PADDING(ConvTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (FmatrixMode == SetFmatrixMode::FMATRIX_B_MANUAL) {
        ::pto::mocker::ImageManualFitState().zeroPadValue = src.GetPadValue() == 0;
    }
    PTO_RECORD_IMG2COL_CFG(SET_IMG2COL_PADDING, kImageConfigPadValue, ConvTileData, FmatrixMode, src);
    return RecordEvent{};
}
#endif
template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent
TINSERT(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (is_conv_tile_v<DstTileData> || is_conv_tile_v<SrcTileData>) {
        MAP_INSTR_IMPL(TINSERT, dst, src, indexRow, indexCol);
    } else if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TINSERT, dst, src, indexRow, indexCol, ::pto::mocker::SliceFitTag(src, dst, indexRow, indexCol));
    } else if constexpr (
        SrcTileData::Loc == TileType::Vec && DstTileData::Loc == TileType::Vec && SrcTileData::isRowMajor &&
        DstTileData::isRowMajor && sizeof(typename SrcTileData::DType) == sizeof(uint8_t) &&
        SrcTileData::ValidCol == DYNAMIC) {
        // A2/A3 ND slices require a statically even byte width.
        ::pto::mocker::RecordUnsupportedInstr("TINSERT", dst);
    } else {
        MAP_INSTR_IMPL(TINSERT, dst, src, indexRow, indexCol);
    }
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, typename... WaitEvents>
PTO_INST RecordEvent
TINSERT(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode), dst, src, indexRow, indexCol);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents>
PTO_INST RecordEvent
TINSERT(DstTileData& dst, SrcTileData& src, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode, Phase), dst, src, indexRow, indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint16_t indexRow, uint16_t indexCol,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode), dst, src, preQuantScalar, indexRow, indexCol);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents>
PTO_INST RecordEvent TINSERT(
    DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, uint16_t indexRow, uint16_t indexCol,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode, Phase), dst, src, preQuantScalar, indexRow,
        indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent
TINSERT(DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode), dst, src, fp, indexRow, indexCol);
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent
TINSERT(DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode, Phase), dst, src, fp, indexRow,
        indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents, std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TINSERT_FP(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const auto tag = ::pto::mocker::FpSliceFitTag<true, reluMode>(dst, src, fp, indexRow, indexCol);
        RECORD_INSTR_ONLY(TINSERT, dst, tag);
    } else {
#if defined(PTO_NPU_ARCH_A2A3)
        // Preserve native Acc-to-Mat execution without instantiating it for
        // the A5-only Acc-to-Vec formula inputs in the shared test harness.
        if constexpr (DstTileData::Loc == TileType::Mat) {
#endif
            MAP_INSTR_IMPL_T(
                TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode), dst, src, fp, indexRow,
                indexCol);
#if defined(PTO_NPU_ARCH_A2A3)
        } else {
            RECORD_INSTR_ONLY(TINSERT, dst, ::pto::mocker::A5SequenceFitTag{"unsupported_fp_slice"});
        }
#endif
    }
    return RecordEvent{};
}

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A2A3)
template <
    STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TINSERT_FP(
    DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TINSERT, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode, Phase), dst, src, fp, indexRow,
        indexCol);
    return RecordEvent{};
}
#endif

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent
TINSERT(DstTileData& dst, SrcTileData& src, FpTileData& fp, uint16_t indexRow, uint16_t indexCol, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)mode;
    RECORD_INSTR_ONLY(TINSERT, dst, src, fp, indexRow, indexCol);
    return RecordEvent{};
}

template <
    typename TileData, PadValue PadVal = PadValue::Zero, std::enable_if_t<(TileData::Loc == TileType::Mat), int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TFILLPAD(TileData& dst, TileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TFILLPAD, PTO_TEMPLATE_ARGS(TileData, PadVal), dst, src);
    return RecordEvent{};
}

template <
    TFillPadMode mode = TFillPadMode::Normal, typename DstTileData, typename SrcTileData,
    std::enable_if_t<(DstTileData::Loc == TileType::Vec) && (SrcTileData::Loc == TileType::Vec), int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TFILLPAD(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    static_assert(
        mode == TFillPadMode::Normal || mode == TFillPadMode::InPlace || mode == TFillPadMode::Expand,
        "TFILLPAD: invalid mode.");
    ::pto::detail::PtoWaitEvents(events...);
    if constexpr (mode == TFillPadMode::Normal) {
        // The new metadata calibration does not replace the pre-existing
        // fp16 padding contract. Its original lowering/routing stays intact.
        if (::pto::mocker::IsA5SequenceFit() && !std::is_same_v<typename DstTileData::DType, half>) {
            RECORD_INSTR_ONLY(TFILLPAD, dst, src, ::pto::mocker::PaddingGeometryTag<false>(dst, src));
        } else {
            MAP_INSTR_IMPL_T(TFILLPAD, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData), dst, src);
        }
    } else if constexpr (mode == TFillPadMode::InPlace) {
        if (::pto::mocker::IsA5SequenceFit()) {
            RECORD_INSTR_ONLY(TFILLPAD_INPLACE, dst, src, ::pto::mocker::InplacePaddingTag(dst, src));
        } else {
            MAP_INSTR_IMPL(TFILLPAD_INPLACE, dst, src);
        }
    } else if constexpr (mode == TFillPadMode::Expand) {
        if (::pto::mocker::IsA5SequenceFit() && !std::is_same_v<typename DstTileData::DType, half>) {
            RECORD_INSTR_ONLY(TFILLPAD_EXPAND, dst, src, ::pto::mocker::PaddingGeometryTag<true>(dst, src));
        } else {
            MAP_INSTR_IMPL(TFILLPAD_EXPAND, dst, src);
        }
    }
    return RecordEvent{};
}

template <uint16_t Rounds = 10, typename DstTile, typename... WaitEvents>
PTO_INST RecordEvent TRANDOM(DstTile& dst, TRandomKey& key, TRandomCounter& counter, WaitEvents&... events)
{
    static_assert(
        Rounds == ::pto::mocker::kPhiloxReducedRounds || Rounds == ::pto::mocker::kPhiloxDefaultRounds,
        "TRANDOM supports 7 or 10 rounds.");
    static_assert(
        std::is_same_v<typename DstTile::DType, int32_t> || std::is_same_v<typename DstTile::DType, uint32_t>,
        "TRANDOM requires int32 or uint32.");
    static_assert(DstTile::isRowMajor, "TRANDOM requires row major layout.");
    ::pto::detail::PtoWaitEvents(events...);
    // Philox key/counter values do not change its fixed arithmetic instruction path.
    (void)key;
    (void)counter;
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TRANDOM, dst, ::pto::mocker::RandomFitTag<Rounds>(dst));
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TRANDOM", dst);
    }
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TFILLPAD_INPLACE(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    return TFILLPAD<TFillPadMode::InPlace>(dst, src, events...);
}

template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TFILLPAD_EXPAND(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    return TFILLPAD<TFillPadMode::Expand>(dst, src, events...);
}

template <typename DstTileData, typename SrcTileData, typename IdxTileData, typename TmpTileData>
PTO_INST RecordEvent TSORT32(DstTileData& dst, SrcTileData& src, IdxTileData& idx, TmpTileData& tmp)
{
    if (::pto::mocker::IsA5SequenceFit()) {
        if (::pto::mocker::IsValidA5Sort32Call(dst, src, idx, tmp)) {
            RECORD_INSTR_ONLY(TSORT32, dst, src, idx, tmp);
        } else {
            ::pto::mocker::RecordUnsupportedInstr("TSORT32", dst);
        }
    } else {
        MAP_INSTR_IMPL(TSORT32, dst, src, idx, tmp);
    }
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, typename IdxTileData>
PTO_INST RecordEvent TSORT32(DstTileData& dst, SrcTileData& src, IdxTileData& idx)
{
    if (::pto::mocker::IsA5SequenceFit()) {
        if (::pto::mocker::IsValidA5Sort32Call(dst, src, idx)) {
            RECORD_INSTR_ONLY(TSORT32, dst, src, idx);
        } else {
            ::pto::mocker::RecordUnsupportedInstr("TSORT32", dst);
        }
    } else {
        MAP_INSTR_IMPL(TSORT32, dst, src, idx);
    }
    return RecordEvent{};
}

template <typename TileDataD, typename TileDataS0, typename TileDataS1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent
TGATHER(TileDataD& dst, TileDataS0& src0, TileDataS1& src1, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const auto tag =
            ::pto::mocker::DefaultIndexedGeometryTag<::pto::mocker::lightweight::DefaultInputProfile::ZeroIndex>(
                dst, src0, src1);
        RECORD_INSTR_ONLY(TGATHER, dst, tag);
        return RecordEvent{};
    }
    if constexpr (
        (sizeof(typename TileDataD::DType) == sizeof(uint16_t) ||
         sizeof(typename TileDataD::DType) == sizeof(uint32_t)) &&
        sizeof(typename TileDataS1::DType) == sizeof(uint32_t) &&
        std::is_same_v<typename TileDataTmp::DType, typename TileDataS1::DType> &&
        std::is_same_v<typename TileDataD::DType, typename TileDataS0::DType>) {
        MAP_INSTR_IMPL(TGATHER, dst, src0, src1, tmp);
    } else {
        // A5 does not use tmp and accepts b16 indices. Those calls must not
        // instantiate the incompatible A2/A3 mock in the formula test harness.
        ::pto::mocker::RecordUnsupportedInstr("TGATHER", dst);
    }
    return RecordEvent{};
}

template <
    typename TileDataD, typename TileDataS, typename TileDataC, typename TileDataTmp, CmpMode cmpMode, int offset,
    typename... WaitEvents>
PTO_INST RecordEvent TGATHER(
    TileDataD& dst, TileDataS& src0, typename TileDataS::DType k_value, TileDataC& cdst, TileDataTmp& tmp,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)k_value;
    (void)offset;
    (void)tmp;
    constexpr bool supported =
        (cmpMode == CmpMode::GT || cmpMode == CmpMode::EQ) && ::pto::mocker::IsMeasuredMetadataLayout<TileDataD>() &&
        ::pto::mocker::IsMeasuredMetadataLayout<TileDataS>() &&
        (std::is_same_v<typename TileDataD::DType, int32_t> || std::is_same_v<typename TileDataD::DType, uint32_t>) &&
        TileDataD::Rows == TileDataS::Rows && TileDataD::Cols == TileDataS::Cols && TileDataC::Loc == TileType::Vec &&
        TileDataC::Rows >= TileDataS::Rows && TileDataC::Cols == 1 &&
        std::is_same_v<typename TileDataC::DType, typename TileDataD::DType> && TileDataTmp::Loc == TileType::Vec &&
        std::is_same_v<typename TileDataTmp::DType, uint8_t> && TileDataTmp::Rows >= TileDataS::Rows &&
        TileDataTmp::Cols >= (TileDataS::Cols + 7) / 8;
    const bool sameShape = dst.GetValidRow() == src0.GetValidRow() && dst.GetValidCol() == src0.GetValidCol() &&
                           cdst.GetValidRow() == src0.GetValidRow() && cdst.GetValidCol() == 1;
    if constexpr (supported) {
        if (!::pto::mocker::IsA5SequenceFit() && sameShape) {
            constexpr const char* kTag = cmpMode == CmpMode::EQ ? "gather_uniform_eq" : "gather_uniform_gt";
            RECORD_INSTR_ONLY(TGATHER, dst, src0, ::pto::mocker::A5SequenceFitTag{kTag});
            return RecordEvent{};
        }
    }
    ::pto::mocker::RecordUnsupportedInstr("TGATHER", dst);
    return RecordEvent{};
}

template <typename TileData, typename T, int descending, typename... WaitEvents>
PTO_INST RecordEvent TCI(TileData& dst, T start, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const bool supported = (descending == 0 || descending == 1) && std::is_same_v<typename TileData::DType, T> &&
                               ::pto::mocker::DenseSequenceTag(dst).key == "dense";
        RECORD_INSTR_ONLY(TCI, dst, start, (::pto::mocker::A5SequenceFitTag{supported ? "ci_scalar" : "unsupported"}));
    } else {
        constexpr bool supported = (descending == 0 || descending == 1) &&
                                   std::is_same_v<typename TileData::DType, T> &&
                                   ::pto::mocker::IsMeasuredMetadataLayout<TileData>() && TileData::Rows == 1 &&
                                   (std::is_same_v<T, int16_t> || std::is_same_v<T, uint16_t> ||
                                    std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>);
        if constexpr (supported) {
            if (dst.GetValidRow() == 1 && dst.GetValidCol() > 0) {
                RECORD_INSTR_ONLY(TCI, dst, start, (::pto::mocker::A5SequenceFitTag{"ci_dynamic_scalar"}));
                return RecordEvent{};
            }
        }
        ::pto::mocker::RecordUnsupportedInstr("TCI", dst);
    }
    return RecordEvent{};
}

template <typename TileData, typename TileDataTmp, typename T, int descending, typename... WaitEvents>
PTO_INST RecordEvent TCI(TileData& dst, T start, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        const bool supported = (descending == 0 || descending == 1) && std::is_same_v<typename TileData::DType, T> &&
                               ::pto::mocker::DenseSequenceTag(dst, tmp).key == "dense";
        RECORD_INSTR_ONLY(
            TCI, dst, start, tmp, (::pto::mocker::A5SequenceFitTag{supported ? "ci_vector" : "unsupported"}));
        return RecordEvent{};
    }
    constexpr bool supported = (descending == 0 || descending == 1) && std::is_same_v<typename TileData::DType, T> &&
                               ::pto::mocker::IsMeasuredMetadataLayout<TileData>() && TileData::Rows == 1 &&
                               std::is_same_v<typename TileDataTmp::DType, float> &&
                               ::pto::mocker::IsMeasuredMetadataLayout<TileDataTmp>() && TileDataTmp::Rows == 1 &&
                               (std::is_same_v<T, int16_t> || std::is_same_v<T, uint16_t> ||
                                std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>);
    if constexpr (supported) {
        if (dst.GetValidRow() == 1 && dst.GetValidCol() > 0) {
            RECORD_INSTR_ONLY(
                TCI, dst, start, tmp,
                (::pto::mocker::A5SequenceFitTag{descending ? "ci_vector_down" : "ci_vector_up"}));
            return RecordEvent{};
        }
    }
    ::pto::mocker::RecordUnsupportedInstr("TCI", dst);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TINTERLEAVE(TileDataDst& dst1, TileDataDst& dst0, TileDataSrc& src1, TileDataSrc& src0, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    RECORD_INSTR_ONLY(TINTERLEAVE, dst1, dst0, src1, src0, ::pto::mocker::DenseSequenceTag(dst1, dst0, src1, src0));
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc, typename... WaitEvents>
PTO_INST RecordEvent
TDEINTERLEAVE(TileDataDst& dst1, TileDataDst& dst0, TileDataSrc& src1, TileDataSrc& src0, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    RECORD_INSTR_ONLY(TDEINTERLEAVE, dst1, dst0, src1, src0, ::pto::mocker::DenseSequenceTag(dst1, dst0, src1, src0));
    return RecordEvent{};
}

template <typename TileData, int isUpperOrLower, typename... WaitEvents>
PTO_INST RecordEvent TTRI(TileData& dst, int diagonal, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    using T = typename TileData::DType;
    constexpr bool shared = std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, int16_t> ||
                            std::is_same_v<T, int32_t> || std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t>;
    if constexpr (!shared) {
        PTO_RECORD_A5_VECTOR(TTRI, dst, diagonal, ::pto::mocker::TriangleGeometryTag<isUpperOrLower>(dst, diagonal));
    } else if (::pto::mocker::IsA5SequenceFit() && !std::is_same_v<T, uint16_t> && !std::is_same_v<T, uint32_t>) {
        RECORD_INSTR_ONLY(TTRI, dst, diagonal, ::pto::mocker::TriangleGeometryTag<isUpperOrLower>(dst, diagonal));
    } else {
        MAP_INSTR_IMPL_T(TTRI, PTO_TEMPLATE_ARGS(TileData, isUpperOrLower), dst, diagonal);
    }
    return RecordEvent{};
}

template <
    typename DstTileData, typename SrcTileData, MaskPattern maskPattern = MaskPattern::P1111,
    auto gatherType = GatherAxis::GATHER_ROW, typename... WaitEvents>
PTO_INST RecordEvent TGATHER(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    ::pto::mocker::PtoInstrScope scope("TGATHER");
    TGATHER_IMPL<DstTileData, SrcTileData, maskPattern, gatherType>(dst, src);
    scope.Finish();
    ::RecordInstrFromFirst("TGATHER", dst, src, maskPattern, gatherType);
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TPARTADD(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit() && !std::is_same_v<typename TileDataDst::DType, half>) {
        RECORD_INSTR_ONLY(TPARTADD, dst, src0, src1, ::pto::mocker::PartialGeometryTag(dst, src0, src1));
    } else {
        PTO_MAP_VECTOR(TPARTADD, dst, src0, src1);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TPARTMUL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit() && !std::is_same_v<typename TileDataDst::DType, half>) {
        RECORD_INSTR_ONLY(TPARTMUL, dst, src0, src1, ::pto::mocker::PartialGeometryTag(dst, src0, src1));
    } else {
        PTO_MAP_VECTOR(TPARTMUL, dst, src0, src1);
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TPARTMAX(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit() && !std::is_same_v<typename TileDataDst::DType, half>) {
        RECORD_INSTR_ONLY(TPARTMAX, dst, src0, src1, ::pto::mocker::PartialGeometryTag(dst, src0, src1));
    } else {
        if constexpr (
            std::is_same_v<typename TileDataDst::DType, int8_t> ||
            std::is_same_v<typename TileDataDst::DType, uint8_t>) {
            ::pto::mocker::PtoInstrScope scope("TPARTMAX");
            scope.Finish();
        } else {
            PTO_MAP_VECTOR(TPARTMAX, dst, src0, src1);
        }
    }
    return RecordEvent{};
}

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TPARTMIN(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit() && !std::is_same_v<typename TileDataDst::DType, half>) {
        RECORD_INSTR_ONLY(TPARTMIN, dst, src0, src1, ::pto::mocker::PartialGeometryTag(dst, src0, src1));
    } else {
        if constexpr (
            std::is_same_v<typename TileDataDst::DType, int8_t> ||
            std::is_same_v<typename TileDataDst::DType, uint8_t>) {
            ::pto::mocker::PtoInstrScope scope("TPARTMIN");
            scope.Finish();
        } else {
            PTO_MAP_VECTOR(TPARTMIN, dst, src0, src1);
        }
    }
    return RecordEvent{};
}

template <typename TileDataD, typename TileDataS, typename TmpTileData, typename... WaitEvents>
PTO_INST RecordEvent
TCVT(TileDataD& dst, TileDataS& src, TmpTileData& tmp, RoundMode mode, SaturationMode satMode, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TCVT, dst, src, tmp, mode, satMode);
    return RecordEvent{};
}

template <typename TileDataD, typename TileDataS, typename TmpTileData, typename... WaitEvents>
PTO_INST RecordEvent TCVT(TileDataD& dst, TileDataS& src, TmpTileData& tmp, RoundMode mode, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TCVT, dst, src, tmp, mode);
    return RecordEvent{};
}

template <typename TileDataD, typename TileDataS, typename... WaitEvents>
PTO_INST RecordEvent TCVT(TileDataD& dst, TileDataS& src, RoundMode mode, SaturationMode satMode, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TCVT, dst, src, mode, satMode);
    return RecordEvent{};
}

template <typename TileDataD, typename TileDataS, typename... WaitEvents>
PTO_INST RecordEvent TCVT(TileDataD& dst, TileDataS& src, RoundMode mode, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TCVT, dst, src, mode);
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL(TMOV, dst, src);
    return RecordEvent{};
}

template <STPhase Phase, typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, ReluPreMode::NoRelu, Phase), dst, src);
    return RecordEvent{};
}

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode), dst, src);
    return RecordEvent{};
}

template <STPhase Phase, typename DstTileData, typename SrcTileData, ReluPreMode reluMode, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode, Phase), dst, src);
    return RecordEvent{};
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, mode, reluMode), dst, src);
    return RecordEvent{};
}

template <
    STPhase Phase, typename DstTileData, typename SrcTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, mode, reluMode, Phase), dst, src);
    return RecordEvent{};
}

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, FpTileData& fp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode), dst, src, fp);
    return RecordEvent{};
}

template <
    STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, FpTileData& fp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
#if defined(PTO_NPU_ARCH_A2A3)
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode, Phase), dst, src, fp);
#else
    (void)Phase;
    RECORD_INSTR_ONLY(TMOV, dst, src, fp);
#endif
    return RecordEvent{};
}

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents, std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TMOV_FP(DstTileData& dst, SrcTileData& src, FpTileData& fp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode), dst, src, fp);
    return RecordEvent{};
}

template <
    STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<is_tile_data_v<FpTileData> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TMOV_FP(DstTileData& dst, SrcTileData& src, FpTileData& fp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
#if defined(PTO_NPU_ARCH_A2A3)
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, FpTileData, reluMode, Phase), dst, src, fp);
#else
    (void)Phase;
    RECORD_INSTR_ONLY(TMOV, dst, src, fp);
#endif
    return RecordEvent{};
}

template <
    typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, FpTileData& fp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)mode;
    RECORD_INSTR_ONLY(TMOV, dst, src, fp);
    return RecordEvent{};
}

template <
    STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents,
    std::enable_if_t<
        is_tile_data_v<FpTileData> && (FpTileData::Loc == TileType::Scaling) && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, FpTileData& fp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    (void)Phase;
    (void)mode;
    RECORD_INSTR_ONLY(TMOV, dst, src, fp);
    return RecordEvent{};
}

template <
    typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode), dst, src, preQuantScalar);
    return RecordEvent{};
}

template <
    STPhase Phase, typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, reluMode, Phase), dst, src, preQuantScalar);
    return RecordEvent{};
}

template <
    typename DstTileData, typename SrcTileData, AccToVecMode mode, ReluPreMode reluMode = ReluPreMode::NoRelu,
    typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, mode, reluMode), dst, src, preQuantScalar);
    return RecordEvent{};
}

template <
    STPhase Phase, typename DstTileData, typename SrcTileData, AccToVecMode mode,
    ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData& dst, SrcTileData& src, uint64_t preQuantScalar, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(
        TMOV, PTO_TEMPLATE_ARGS(DstTileData, SrcTileData, mode, reluMode, Phase), dst, src, preQuantScalar);
    return RecordEvent{};
}

template <
    typename Pipe, typename TileProd, TileSplitAxis Split, std::enable_if_t<!is_global_data_v<TileProd>, int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TPUSH(Pipe& pipe, TileProd& tile, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
#if defined(PTO_NPU_ARCH_A2A3) || defined(PTO_NPU_ARCH_A5)
    if (::pto::mocker::RecordIsolatedVecPipe<true, Split>(pipe, tile)) {
        return RecordEvent{};
    }
#endif
    if constexpr (
        sizeof(typename TileProd::DType) <= sizeof(uint32_t) &&
        (!std::is_same_v<typename TileProd::DType, bfloat16_t> || std::is_same_v<bfloat16_t, half>)) {
        MAP_INSTR_IMPL_T_TPUSH(TPUSH, PTO_TEMPLATE_ARGS(Pipe, TileProd, Split), pipe, tile);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TPUSH", tile);
    }
    return RecordEvent{};
}

template <typename TileData, typename Pipe, typename... WaitEvents>
PTO_INST RecordEvent TPUSH(TileData& tile, Pipe& pipe, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TPUSH, PTO_TEMPLATE_ARGS(TileData, Pipe), tile, pipe);
    return RecordEvent{};
}

template <
    typename Pipe, typename TileCons, TileSplitAxis Split, std::enable_if_t<!is_global_data_v<TileCons>, int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TPOP(Pipe& pipe, TileCons& tile, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
#if defined(PTO_NPU_ARCH_A2A3) || defined(PTO_NPU_ARCH_A5)
    if (::pto::mocker::RecordIsolatedVecPipe<false, Split>(pipe, tile)) {
        return RecordEvent{};
    }
#endif
    if constexpr (
        sizeof(typename TileCons::DType) <= sizeof(uint32_t) &&
        (!std::is_same_v<typename TileCons::DType, bfloat16_t> || std::is_same_v<bfloat16_t, half>)) {
        MAP_INSTR_IMPL_T_TPOP(TPOP, PTO_TEMPLATE_ARGS(Pipe, TileCons, Split), pipe, tile);
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TPOP", tile);
    }
    return RecordEvent{};
}

template <typename TileData, typename Pipe, typename... WaitEvents>
PTO_INST RecordEvent TPOP(TileData& tile, Pipe& pipe, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TPOP, PTO_TEMPLATE_ARGS(TileData, Pipe), tile, pipe);
    return RecordEvent{};
}

template <typename Pipe, TileSplitAxis Split, typename... WaitEvents>
PTO_INST RecordEvent TFREE(Pipe& pipe, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T(TFREE, PTO_TEMPLATE_ARGS(Pipe, Split), pipe);
    return RecordEvent{};
}

template <typename Pipe, typename... WaitEvents>
PTO_INST RecordEvent TFREE(Pipe& pipe, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
#if defined(PTO_NPU_ARCH_A2A3)
    if (!::pto::mocker::IsA5SequenceFit()) {
        ::pto::mocker::PtoInstrScope scope("TFREE");
        TFREE_IMPL<Pipe>(pipe);
        scope.Finish();
        ::RecordInstrFromFirst("TFREE", pipe, ::pto::mocker::A5SequenceFitTag{"fifo_free_tile"});
        return RecordEvent{};
    }
#endif
    MAP_INSTR_IMPL_T(TFREE, PTO_TEMPLATE_ARGS(Pipe), pipe);
    return RecordEvent{};
}

template <
    typename Pipe, typename GlobalData, TileSplitAxis Split, std::enable_if_t<is_global_data_v<GlobalData>, int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TALLOC(Pipe& pipe, GlobalData& gmTensor, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
#if defined(PTO_NPU_ARCH_A2A3)
    if constexpr (requires { pipe.prod.getAllocateStatus(); }) {
        if (!::pto::mocker::IsA5SequenceFit() && !pipe.prod.getAllocateStatus()) {
            ::pto::mocker::PtoInstrScope scope("TALLOC");
            TALLOC_IMPL<Pipe, GlobalData, Split>(pipe, gmTensor);
            scope.Finish();
            ::RecordInstrFromFirst("TALLOC", pipe, gmTensor, ::pto::mocker::A5SequenceFitTag{"fifo_single_no_wait"});
            return RecordEvent{};
        }
    }
#endif
    MAP_INSTR_IMPL_T(TALLOC, PTO_TEMPLATE_ARGS(Pipe, GlobalData, Split), pipe, gmTensor);
    return RecordEvent{};
}

template <
    typename Pipe, typename GlobalData, TileSplitAxis Split, std::enable_if_t<is_global_data_v<GlobalData>, int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TPUSH(Pipe& pipe, GlobalData& gmTensor, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T_TPUSH(TPUSH, PTO_TEMPLATE_ARGS(Pipe, GlobalData, Split), pipe, gmTensor);
    return RecordEvent{};
}

template <
    typename Pipe, typename GlobalData, TileSplitAxis Split, std::enable_if_t<is_global_data_v<GlobalData>, int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TPOP(Pipe& pipe, GlobalData& gmTensor, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    MAP_INSTR_IMPL_T_TPOP(TPOP, PTO_TEMPLATE_ARGS(Pipe, GlobalData, Split), pipe, gmTensor);
    return RecordEvent{};
}

template <
    typename Pipe, typename GlobalData, TileSplitAxis Split, std::enable_if_t<is_global_data_v<GlobalData>, int> = 0,
    typename... WaitEvents>
PTO_INST RecordEvent TFREE(Pipe& pipe, GlobalData& gmTensor, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
#if defined(PTO_NPU_ARCH_A2A3)
    if constexpr (requires { pipe.cons.getFreeStatus(); }) {
        if (!::pto::mocker::IsA5SequenceFit() && !pipe.cons.getFreeStatus()) {
            ::pto::mocker::PtoInstrScope scope("TFREE");
            TFREE_IMPL<Pipe, GlobalData, Split>(pipe, gmTensor);
            scope.Finish();
            ::RecordInstrFromFirst("TFREE", pipe, gmTensor, ::pto::mocker::A5SequenceFitTag{"fifo_free_disabled"});
            return RecordEvent{};
        }
    }
#endif
    MAP_INSTR_IMPL_T(TFREE, PTO_TEMPLATE_ARGS(Pipe, GlobalData, Split), pipe, gmTensor);
    return RecordEvent{};
}

template <HistByte byte, typename TileDataDst, typename TileDataSrc, typename TileDataIdx, typename... WaitEvents>
PTO_INST RecordEvent THISTOGRAM(TileDataDst& dst, TileDataSrc& src, TileDataIdx& idx, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        // The workload is the source matrix; the destination always has 256 bins.
        RECORD_INSTR_ONLY(THISTOGRAM, src, ::pto::mocker::HistogramFitTag<byte>(dst, src, idx));
    } else {
        ::pto::mocker::RecordUnsupportedInstr("THISTOGRAM", dst);
    }
    return RecordEvent{};
}

template <
    int grp_axis, auto mx_alg, typename TileDataOut = void, typename TileDataSrc = void, typename TileDataExp = void,
    typename TileDataMax = void, typename TileDataScaling = void, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(
    TileDataOut& dst, TileDataSrc& src, TileDataExp* exp, TileDataMax* max, TileDataScaling* scaling,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TQUANT, src, ::pto::mocker::MxQuantFitTag<grp_axis, mx_alg>(dst, src, exp, max, scaling));
    } else {
        ::pto::mocker::RecordUnsupportedInstr("TQUANT", dst);
    }
    return RecordEvent{};
}

template <auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara, typename... WaitEvents>
PTO_INST RecordEvent
TQUANT(TileDataOut& dst, TileDataSrc& src, TileDataPara& scale, TileDataPara* offset = nullptr, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(TQUANT, dst, ::pto::mocker::QuantFitTag<quant_type>(dst, src, scale, offset));
        return RecordEvent{};
    }
#if defined(PTO_NPU_ARCH_A2A3)
    if (::pto::mocker::TryRunA2A3QuantAutoTmp<quant_type>(dst, src, scale, offset)) {
        return RecordEvent{};
    }
#endif
    ::pto::mocker::RecordUnsupportedInstr("TQUANT", dst);
    return RecordEvent{};
}

template <
    auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara, typename TileDataTmp,
    typename... WaitEvents, std::enable_if_t<is_tile_data_v<TileDataTmp> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent TQUANT(
    TileDataOut& dst, TileDataSrc& src, TileDataPara& scale, TileDataTmp& tmp, TileDataPara* offset = nullptr,
    WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        (void)tmp;
        RECORD_INSTR_ONLY(TQUANT, dst, ::pto::mocker::QuantFitTag<quant_type>(dst, src, scale, offset));
        return RecordEvent{};
    }
#if defined(PTO_NPU_ARCH_A2A3)
    if (::pto::mocker::TryRunA2A3QuantExplicitTmp<quant_type>(dst, src, scale, tmp, offset)) {
        return RecordEvent{};
    }
#endif
    ::pto::mocker::RecordUnsupportedInstr("TQUANT", dst);
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataDstIdx,
    typename TileDataSrc0Idx, typename TileDataSrc1Idx, typename... WaitEvents>
PTO_INST RecordEvent TPARTARGMAX(
    TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataDstIdx& dstIdx, TileDataSrc0Idx& src0Idx,
    TileDataSrc1Idx& src1Idx, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TPARTARGMAX, dst, src0, src1, dstIdx, src0Idx, src1Idx,
            ::pto::mocker::PartialArgSequenceTag(dst, src0, src1, dstIdx, src0Idx, src1Idx));
    } else {
        MAP_INSTR_IMPL(TPARTARGMAX, dst, src0, src1, dstIdx, src0Idx, src1Idx);
    }
    return RecordEvent{};
}

template <
    typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataDstIdx,
    typename TileDataSrc0Idx, typename TileDataSrc1Idx, typename... WaitEvents>
PTO_INST RecordEvent TPARTARGMIN(
    TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataDstIdx& dstIdx, TileDataSrc0Idx& src0Idx,
    TileDataSrc1Idx& src1Idx, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        RECORD_INSTR_ONLY(
            TPARTARGMIN, dst, src0, src1, dstIdx, src0Idx, src1Idx,
            ::pto::mocker::PartialArgSequenceTag(dst, src0, src1, dstIdx, src0Idx, src1Idx));
    } else {
        MAP_INSTR_IMPL(TPARTARGMIN, dst, src0, src1, dstIdx, src0Idx, src1Idx);
    }
    return RecordEvent{};
}

template <
    typename TileDataOutVal, typename TileDataOutIdx, typename TileDataIn, typename TileDataTmp, typename... WaitEvents,
    std::enable_if_t<is_tile_data_v<TileDataTmp> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent
TCOLARGMAX(TileDataOutVal& dstVal, TileDataOutIdx& dstIdx, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        ::pto::mocker::RecordUnsupportedInstr("TCOLARGMAX", dstIdx);
    } else {
        MAP_INSTR_IMPL(TCOLARGMAX, dstVal, dstIdx, src, tmp);
    }
    return RecordEvent{};
}

template <
    typename TileDataOutVal, typename TileDataOutIdx, typename TileDataIn, typename TileDataTmp, typename... WaitEvents,
    std::enable_if_t<is_tile_data_v<TileDataTmp> && all_events_v<WaitEvents...>, int> = 0>
PTO_INST RecordEvent
TCOLARGMIN(TileDataOutVal& dstVal, TileDataOutIdx& dstIdx, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    if (::pto::mocker::IsA5SequenceFit()) {
        ::pto::mocker::RecordUnsupportedInstr("TCOLARGMIN", dstIdx);
    } else {
        MAP_INSTR_IMPL(TCOLARGMIN, dstVal, dstIdx, src, tmp);
    }
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TCOLARGMAX(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_BY(TCOLARGMAX, typename TileDataIn::DType, dst, src, tmp);
    return RecordEvent{};
}

template <typename TileDataOut, typename TileDataIn, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TCOLARGMIN(TileDataOut& dst, TileDataIn& src, TileDataTmp& tmp, WaitEvents&... events)
{
    ::pto::detail::PtoWaitEvents(events...);
    PTO_MAP_VECTOR_BY(TCOLARGMIN, typename TileDataIn::DType, dst, src, tmp);
    return RecordEvent{};
}

#undef PTO_MAP_VECTOR
#undef PTO_RECORD_A5_VECTOR

} // namespace pto
#endif
