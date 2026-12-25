/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_PERF_SIM_COSTMODEL_PROVIDER_HPP
#define PTO_PERF_SIM_COSTMODEL_PROVIDER_HPP

#include "config.hpp"
#include "recorder.hpp"
#include "latency.hpp"
#include <pto/costmodel/lightweight_costmodel.hpp>
#include <string>
#include <string_view>

namespace pto::perf_sim {

#if defined(__NPU_ARCH__)
inline constexpr uint32_t kDefaultNpuArch = __NPU_ARCH__;
#else
inline constexpr uint32_t kDefaultNpuArch = 2201;
#endif
inline constexpr uint32_t kAscend950Arch = 3101;
inline constexpr uint32_t kAscend950UrmaArch = 3510;

// ── Magic number constants ──
static constexpr uint64_t kPercentMultiplier = 100;
static constexpr uint64_t kMatrixLatencyBase = 4;
static constexpr uint64_t kElemsPerMatrixUnit = 16;
static constexpr uint64_t kGMLatencyBase = 3;
static constexpr uint64_t kGMCycleMultiplier = 2;
static constexpr uint64_t kGMElemsPerUnit = 64;
static constexpr uint64_t kMTE1LatencyBase = 1;
static constexpr uint64_t kMTE1ElemsPerUnit = 64;
static constexpr uint64_t kDefaultLatencyBase = 2;
static constexpr uint64_t kDefaultElemsPerUnit = 32;

// ── Runtime context passed to costmodel ──

struct CostModelRuntimeCtx {
    uint32_t block_dim = 1;
    uint32_t npu_arch = kDefaultNpuArch;
    mocker::lightweight::ComparisonCodegen comparison_codegen = mocker::lightweight::ComparisonCodegen::Unknown;
    // Missing tensor values use documented profiles, never inferred contents.
    // Set false for strict rejection of these assumption-based estimates.
    bool assume_default_inputs = true;
    mocker::lightweight::DefaultInputProfile last_assumed_input_profile =
        mocker::lightweight::DefaultInputProfile::None;
    // Shadow explicit B-bank image configuration within this simulation context.
    // Resetting the context also invalidates all manual image configuration.
    struct ImageManualState {
        int fmapH = -1;
        int fmapW = -1;
        bool zeroPadding = false;
        bool zeroPadValue = false;
        bool repeatOne = false;
        int dstStride = -1;
    } imageManual;
};

inline CostModelRuntimeCtx& GetCostModelCtx()
{
    static thread_local CostModelRuntimeCtx ctx;
    return ctx;
}

using ComparisonCodegen = mocker::lightweight::ComparisonCodegen;

// CPU-only configuration; it neither inspects nor changes the NPU binary.
// Declare ConstantFolded only when the target VF has no runtime mode dispatch.
// The public wrapper snapshots this setting into each instruction's metadata.
// Context reset replaces the default; do not reset a context inside a scope.
class [[nodiscard]] ScopedComparisonCodegen final {
public:
    explicit ScopedComparisonCodegen(ComparisonCodegen codegen) noexcept
        : previous_(GetCostModelCtx().comparison_codegen)
    {
        GetCostModelCtx().comparison_codegen = codegen;
    }
    ~ScopedComparisonCodegen() noexcept { GetCostModelCtx().comparison_codegen = previous_; }
    ScopedComparisonCodegen(const ScopedComparisonCodegen&) = delete;
    ScopedComparisonCodegen& operator=(const ScopedComparisonCodegen&) = delete;
    ScopedComparisonCodegen(ScopedComparisonCodegen&&) = delete;
    ScopedComparisonCodegen& operator=(ScopedComparisonCodegen&&) = delete;

private:
    ComparisonCodegen previous_;
};

// ── String → lightweight::PtoOpcode mapping (X-macro, single source of truth) ──
// Enum names in lightweight::PtoOpcode match opcode strings exactly.

// clang-format off
#define PTO_PERF_SIM_OPCODE_LIST                                                                                      \
    X(TADD)                                                                                                           \
    X(TSUB)                                                                                                           \
    X(TMUL)                                                                                                           \
    X(TDIV)                                                                                                           \
    X(TRECIP)                                                                                                         \
    X(TMAX)                                                                                                           \
    X(TMIN)                                                                                                           \
    X(TAND)                                                                                                           \
    X(TOR)                                                                                                            \
    X(TANDS) X(TORS) X(TXOR) X(TXORS) X(TFMOD) X(TFMODS) X(TREM) X(TREMS) X(TPOW) X(TPOWS) X(TMADD) X(TMULA)        \
        X(TPRELU) X(TPARTADD) X(TPARTMUL) X(TPARTMAX) X(TPARTMIN)                                                     \
    X(TADDS)                                                                                                          \
    X(TSUBS)                                                                                                          \
    X(TMULS)                                                                                                          \
    X(TDIVS) X(TMINS) X(TMAXS) X(TABS) X(TNEG) X(TEXP) X(TSQRT) X(TRSQRT) X(TLOG) X(TRELU) X(TLRELU) X(TNOT)          \
        X(TROWSUM) X(TROWMAX) X(TROWMIN) X(TROWPROD) X(TCOLSUM) X(TCOLMAX) X(TCOLMIN) X(TCOLPROD) X(TMATMUL) X(TGEMV) \
            X(TCVT) X(TMOV) X(TLOAD) X(TSTORE) X(TTRANS) X(TPREFETCH) X(TSORT32) X(TMRGSORT) X(TSEL) X(TSCATTER)      \
                X(TEXTRACT) X(TINSERT) X(TROWEXPAND) X(TCOLEXPAND) X(TLOADCONV)                                      \
    X(TAXPY) X(TCMP) X(TCMPS) X(TROWARGMAX) X(TROWARGMIN) X(TCOLARGMAX) X(TCOLARGMIN)                                \
        X(TROWEXPANDADD) X(TROWEXPANDSUB) X(TROWEXPANDMUL) X(TROWEXPANDDIV) X(TROWEXPANDMAX)                         \
            X(TROWEXPANDMIN) X(TROWEXPANDEXPDIF) X(TCOLEXPANDADD) X(TCOLEXPANDSUB) X(TCOLEXPANDMUL)                  \
                X(TCOLEXPANDDIV) X(TCOLEXPANDMAX) X(TCOLEXPANDMIN) X(TCOLEXPANDEXPDIF) X(TEXPANDS) X(TSELS)          \
                    X(TCONCAT) X(TGATHER) X(TGATHERB) X(TFILLPAD) X(TFILLPAD_EXPAND) X(TTRI) X(TDEQUANT) X(TRESHAPE) \
                    X(TSHL) X(TSHR) X(TSHLS) X(TSHRS) X(TPARTARGMAX) X(TPARTARGMIN) X(TCI) \
                    X(TINTERLEAVE) X(TDEINTERLEAVE) X(TMATMUL_ACC) X(TMATMUL_BIAS) X(TMATMUL_MX) \
                    X(TGEMV_ACC) X(TGEMV_BIAS) X(TGEMV_MX) X(TFILLPAD_INPLACE) X(TRANDOM) X(TQUANT) X(THISTOGRAM) X(TIMG2COL) X(SETFMATRIX) X(SET_IMG2COL_RPT) X(SET_IMG2COL_PADDING) X(SET_QUANT_SCALAR) X(SET_QUANT_VECTOR)
// clang-format on

inline bool TryMapOpcode(const std::string& opcode, ::pto::mocker::lightweight::PtoOpcode& out)
{
#define X(name)                                            \
    if (opcode == #name) {                                 \
        out = ::pto::mocker::lightweight::PtoOpcode::name; \
        return true;                                       \
    }
    PTO_PERF_SIM_OPCODE_LIST
#undef X
    return false;
}

// ── String → lightweight::DType mapping (X-macro, paired str↔enum) ──

#define PTO_PERF_SIM_DTYPE_LIST \
    X("fp32", Float)            \
    X("fp16", Half)             \
    X("int8", Int8)             \
    X("int16", Int16) X("int32", Int32) X("uint8", Uint8) X("uint16", Uint16) X("uint32", Uint32) X("bf16", BFloat16)

inline ::pto::mocker::lightweight::DType MapDType(const std::string& dtype)
{
    using DType = ::pto::mocker::lightweight::DType;
    if (dtype == "fp8_e4m3")
        return DType::Float8E4M3;
    if (dtype == "fp8_e5m2")
        return DType::Float8E5M2;
    if (dtype == "hif8")
        return DType::HFloat8;
    if (dtype == "fp4_e1m2")
        return DType::Float4E1M2;
    if (dtype == "fp4_e2m1")
        return DType::Float4E2M1;
#define X(str, enum_val)                                    \
    if (dtype == str) {                                     \
        return ::pto::mocker::lightweight::DType::enum_val; \
    }
    PTO_PERF_SIM_DTYPE_LIST
#undef X
    return ::pto::mocker::lightweight::DType::Half;
}

// ── LightweightFormula backend ──

struct MatrixFitGeometry {
    bool present = false;
    int64_t m = 0;
    int64_t k = 0;
    int64_t n = 0;
    ::pto::mocker::lightweight::DType left{};
    ::pto::mocker::lightweight::DType right{};
    ::pto::mocker::lightweight::DType accumulator{};
};

struct LightweightEstimateOptions {
    MatrixFitGeometry matrix{};
    int physical_rows = 0;
    int physical_cols = 0;
    int valid_rows = 0;
    int valid_cols = 0;
    ::pto::mocker::lightweight::A5ShapePathHint a5_shape_path = ::pto::mocker::lightweight::A5ShapePathHint::Auto;
    ::pto::mocker::lightweight::DType dtype2 = ::pto::mocker::lightweight::DType::Float;
    bool has_dtype2 = false;
    ::pto::VFImplKind vf_impl_kind = ::pto::VFImplKind::VFIMPL_DEFAULT;
    ::pto::RoundMode round_mode = ::pto::RoundMode::CAST_NONE;
    ::pto::SaturationMode saturation_mode = ::pto::SaturationMode::ON;
    std::string_view a5_op_params{};
    ::pto::mocker::lightweight::TransposeGeometry transpose{};
    bool has_mask_pattern = false;
    ::pto::MaskPattern mask_pattern = ::pto::MaskPattern::P1111;
    ::pto::GatherAxis gather_axis = ::pto::GatherAxis::GATHER_ROW;
    ::pto::ScatterAxis scatter_axis = ::pto::ScatterAxis::SCATTER_ROW;
    int dst_rows = 0;
    int dst_cols = 0;
    int dst_valid_rows = 0;
    int dst_valid_cols = 0;
    int concat_src0_cols = 0;
    int concat_src1_cols = 0;
    bool concat_dense_sources = false;
    ::pto::mocker::lightweight::MetadataGeometry metadata{};
    ::pto::mocker::lightweight::DefaultInputGeometry default_input{};
};

inline void ApplyLightweightGeometry(
    ::pto::mocker::lightweight::CostModelInput& input, int rows, int cols, const LightweightEstimateOptions& options)
{
    using namespace ::pto::mocker::lightweight;
    // A5 vector paths use physical strides to select their implementation.
    // Legacy formulas and matrix M/N dimensions describe valid work instead.
    const bool isGatherCompareA2A3 =
        input.arch == CostModelArch::A2A3 && input.op == PtoOpcode::TGATHER &&
        (options.a5_op_params == "gather_uniform_eq" || options.a5_op_params == "gather_uniform_gt");
    const bool usePhysicalShape =
        (input.arch == CostModelArch::A5 && !a5::IsMatrixOpcode(input.op)) || isGatherCompareA2A3;
    input.rows = usePhysicalShape && options.physical_rows > 0 ? options.physical_rows : rows;
    input.cols = usePhysicalShape && options.physical_cols > 0 ? options.physical_cols : cols;
    input.valid_rows = options.valid_rows > 0 ? options.valid_rows : rows;
    input.valid_cols = options.valid_cols > 0 ? options.valid_cols : cols;
    input.a5_shape_path = options.a5_shape_path;
    input.vf_impl_kind = options.vf_impl_kind;
    input.round_mode = options.round_mode;
    input.saturation_mode = options.saturation_mode;
    input.a5_op_params = options.a5_op_params;
    input.transpose = options.transpose;
    input.has_mask_pattern = options.has_mask_pattern;
    input.mask_pattern = options.mask_pattern;
    input.gather_axis = options.gather_axis;
    input.scatter_axis = options.scatter_axis;
    input.dst_rows = options.dst_rows;
    input.dst_cols = options.dst_cols;
    input.dst_valid_rows = options.dst_valid_rows;
    input.dst_valid_cols = options.dst_valid_cols;
    input.concat_src0_cols = options.concat_src0_cols;
    input.concat_src1_cols = options.concat_src1_cols;
    input.concat_dense_sources = options.concat_dense_sources;
    input.metadata = options.metadata;
    input.default_input = options.default_input;
    input.default_input.enabled = GetCostModelCtx().assume_default_inputs;
    if (input.arch == CostModelArch::A5 &&
        (input.metadata.kind == mocker::lightweight::MetadataGeometry::Kind::Select ||
         input.metadata.kind == mocker::lightweight::MetadataGeometry::Kind::Comparison)) {
        const auto& geometry = input.metadata;
        input.rows = geometry.src0.rows;
        input.cols = geometry.src0.cols;
        input.valid_rows = geometry.src0.valid_rows;
        input.valid_cols = geometry.src0.valid_cols;
        input.dtype = geometry.data_dtype;
        input.a5_shape_path = geometry.source_shape_path;
    }
}

inline uint64_t EstimateLightweightCycles(
    const std::string& opcode, int rows, int cols, const std::string& src_dtype,
    const std::string& dst_dtype = "unknown", int64_t inner_dimension = 0,
    ::pto::mocker::lightweight::TransferTileType tile_type = ::pto::mocker::lightweight::TransferTileType::Unknown,
    const LightweightEstimateOptions& options = {})
{
    using namespace ::pto::mocker::lightweight;
    PtoOpcode pto_op;
    const uint32_t npu_arch = GetCostModelCtx().npu_arch;
    const CostModelArch arch =
        (npu_arch == kAscend950Arch || npu_arch == kAscend950UrmaArch) ? CostModelArch::A5 : CostModelArch::A2A3;
    if (!TryMapOpcode(opcode, pto_op)) {
        auto defaultInput = options.default_input;
        defaultInput.enabled = GetCostModelCtx().assume_default_inputs;
        DefaultInputProfile profile = DefaultInputProfile::None;
        uint64_t cyc = 0;
        if (arch == CostModelArch::A2A3) {
            cyc = ::pto::mocker::a2a3_fit::EstimateUnmappedIssue(
                opcode, rows, cols, src_dtype, dst_dtype, inner_dimension, defaultInput, options.a5_op_params, profile);
        } else if (arch == CostModelArch::A5) {
            cyc = ::pto::mocker::lightweight::a5::EstimateA5UnmappedIssue(
                opcode, rows, cols, src_dtype, dst_dtype, inner_dimension, defaultInput, options.a5_op_params, profile);
        }
        GetCostModelCtx().last_assumed_input_profile = profile;
        return cyc;
    }
    CostModelInput input{};
    input.op = pto_op;
    input.arch = arch;
    const auto isWideInt = [](std::string_view dtype) { return dtype == "int64" || dtype == "uint64"; };
    const bool allowWideIntOnA5 =
        pto_op == PtoOpcode::SET_QUANT_VECTOR ||
        (pto_op == PtoOpcode::TPREFETCH && options.a5_op_params == "nd_warm_b64") ||
        ((pto_op == PtoOpcode::TLOAD || pto_op == PtoOpcode::TSTORE) &&
         (options.a5_op_params == "dn_warm_b64" || options.a5_op_params == "nd_warm_load_b64" ||
          options.a5_op_params == "nd_l2drop_load_b64" || options.a5_op_params == "nd_warm_store_b64" ||
          options.a5_op_params == "nd_l2clean_store_b64"));
    if (input.arch == CostModelArch::A5 && !allowWideIntOnA5 && (isWideInt(src_dtype) || isWideInt(dst_dtype))) {
        // The lightweight DType enum has no 64-bit integer entry; reject wide
        // integer operands explicitly instead of falling back to DType::Half.
        GetCostModelCtx().last_assumed_input_profile = DefaultInputProfile::None;
        return 0;
    }
    input.dtype = MapDType(src_dtype);
    input.dtype2 = options.has_dtype2 ? options.dtype2 : input.dtype;
    input.has_dtype2 = options.has_dtype2;
    if (dst_dtype != "unknown") {
        input.dst_dtype = MapDType(dst_dtype);
    }
    ApplyLightweightGeometry(input, rows, cols, options);
    input.data_size = static_cast<int64_t>(input.valid_rows) * input.valid_cols;
    input.tile_type = tile_type;
    if (a5::IsMatrixOpcode(pto_op)) {
        input.k = inner_dimension > 0 ? inner_dimension : cols;
    }
    if (input.arch == CostModelArch::A5 && a5::IsMatrixOpcode(pto_op) && options.matrix.present) {
        input.rows = options.matrix.m;
        input.k = options.matrix.k;
        input.cols = options.matrix.n;
        input.dtype = options.matrix.left;
        input.dtype2 = options.matrix.right;
        input.has_dtype2 = true;
        input.dst_dtype = options.matrix.accumulator;
    }
    CostModelResult result = EstimateCycles(input);
    GetCostModelCtx().last_assumed_input_profile = result.assumed_input_profile;
    if (result.cycles > 0.0)
        return static_cast<uint64_t>(result.cycles);
    return 0;
}

// ── Fallback for unsupported instructions ──

inline uint64_t FallbackCycles(const std::string& opcode, int rows, int cols)
{
    if (opcode == "TROWEXPAND") {
        constexpr uint64_t kIntegerRowCycles = 14;
        constexpr uint64_t kFixedEventCycles = 37;
        // The non-VBRCB A2/A3 implementation serializes every output row through
        // V->S and S->V event pairs before issuing vector_dup.  Existing fitted
        // TROWEXPAND entries reduce to approximately 14 cycles per row plus a
        // 37-cycle fixed cost.  Keep that behavior for integer dtypes and column
        // sizes not present in the formula table instead of falling through to
        // the generic element-throughput estimate, which misses the row events.
        return kIntegerRowCycles * static_cast<uint64_t>(rows) + kFixedEventCycles;
    }
    uint64_t elems = static_cast<uint64_t>(rows) * cols;
    PipeStage stage = StaticPipeStageLookup(opcode);
    if (stage == PipeStage::Scalar)
        return 1;
    if (stage == PipeStage::Matrix)
        return kMatrixLatencyBase + elems / kElemsPerMatrixUnit;
    if (IsGMAccessPipe(stage))
        return kGMLatencyBase + elems * kGMCycleMultiplier / kGMElemsPerUnit;
    if (stage == PipeStage::MTE1)
        return kMTE1LatencyBase + elems / kMTE1ElemsPerUnit;
    return kDefaultLatencyBase + elems / kDefaultElemsPerUnit;
}

// ── Unified estimation entry (used when CCE mock trace is unavailable) ──

inline uint64_t EstimateInstrCycles(
    const std::string& opcode, int rows, int cols, const std::string& src_dtype,
    const std::string& dst_dtype = "unknown", int64_t inner_dimension = 0,
    ::pto::mocker::lightweight::TransferTileType tile_type = ::pto::mocker::lightweight::TransferTileType::Unknown,
    const LightweightEstimateOptions& options = {})
{
    uint64_t cycles =
        EstimateLightweightCycles(opcode, rows, cols, src_dtype, dst_dtype, inner_dimension, tile_type, options);
    const auto arch = GetCostModelCtx().npu_arch;
    if (arch == kAscend950Arch || arch == kAscend950UrmaArch) {
        // An unsupported A5 fit key must not silently become a generic estimate.
        return cycles;
    }
    if (::pto::mocker::a2a3_fit::IsExplicitZeroOp(opcode, options.a5_op_params)) {
        return cycles;
    }
    return cycles > 0 ? cycles : FallbackCycles(opcode, rows, cols);
}

} // namespace pto::perf_sim

#endif
