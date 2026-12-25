/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef PTO_MOCKER_A2A3_HYBRID_COSTMODEL_HPP
#define PTO_MOCKER_A2A3_HYBRID_COSTMODEL_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <pto/costmodel/a2a3/hybrid_costmodel/context.hpp>
#include <pto/costmodel/a2a3/hybrid_costmodel/basic_elementwise.hpp>
#include <pto/costmodel/a2a3/hybrid_costmodel/comparison_reduction.hpp>
#include <pto/costmodel/a2a3/hybrid_costmodel/data_transform.hpp>

namespace pto::mocker::hybrid {

inline bool HasFmodTopology(const PtoCycleContext& ctx, bool scalar)
{
    constexpr uint64_t kScalarBarrierCountPerRow = 5;
    constexpr uint64_t kTensorBarrierCountPerRow = 4;
    if (ctx.trace == nullptr || ctx.rows <= 0) {
        return false;
    }
    const uint64_t rows = static_cast<uint64_t>(ctx.rows);
    if (CountCceCalls(*ctx.trace, "vdiv") != rows || CountCceCalls(*ctx.trace, "vconv_f322f32z") != rows ||
        CountCceCalls(*ctx.trace, "vsub") != rows) {
        return false;
    }
    if (scalar) {
        return CountCceCalls(*ctx.trace, "vector_dup") == rows && CountCceCalls(*ctx.trace, "vmuls") == rows &&
               CountCceCalls(*ctx.trace, "pipe_barrier") == rows * kScalarBarrierCountPerRow;
    }
    return CountCceCalls(*ctx.trace, "vmul") == rows &&
           CountCceCalls(*ctx.trace, "pipe_barrier") == rows * kTensorBarrierCountPerRow;
}

inline CycleEstimate EstimateFmod(const PtoCycleContext& ctx)
{
    constexpr uint64_t kFp32ElementsPerRepeat = 64;
    constexpr uint64_t kScalarShortRowCycles = 96;
    constexpr uint64_t kScalarRowBaseCycles = 91;
    constexpr uint64_t kScalarRepeatCycles = 6;
    constexpr uint64_t kTensorShortRowCycles = 84;
    constexpr uint64_t kTensorRowBaseCycles = 78;
    constexpr uint64_t kTensorRepeatCycles = 8;
    constexpr uint64_t kSharedEndpointCycles = 4;
    const bool scalar = ctx.opcode == "TFMODS";
    if ((ctx.opcode != "TFMOD" && !scalar) || ctx.dst_dtype != "fp32" || ctx.rows <= 0 || ctx.cols <= 0 ||
        !HasFmodTopology(ctx, scalar)) {
        return {};
    }

    // Both PTO variants process one row at a time under a count mask. The
    // repeat term follows the 256-byte CCE vector width. The fixed row term
    // accounts for the serialized DIV/CONV/MUL/SUB dependency chain while the
    // final four cycles are the shared target-pipe endpoint, charged once per
    // public PTO call rather than once per CCE intrinsic.
    const uint64_t repeats = (static_cast<uint64_t>(ctx.cols) + kFp32ElementsPerRepeat - 1) / kFp32ElementsPerRepeat;
    uint64_t cyclesPerRow;
    if (scalar) {
        cyclesPerRow = ctx.cols < static_cast<int>(kFp32ElementsPerRepeat) ?
                           kScalarShortRowCycles :
                           kScalarRowBaseCycles + kScalarRepeatCycles * repeats;
    } else {
        cyclesPerRow = ctx.cols < static_cast<int>(kFp32ElementsPerRepeat) ?
                           kTensorShortRowCycles :
                           kTensorRowBaseCycles + kTensorRepeatCycles * repeats;
    }
    return {static_cast<uint64_t>(ctx.rows) * cyclesPerRow + kSharedEndpointCycles, ModelKind::PTO_COMPOSITE_ANALYTIC};
}

inline CycleEstimate EstimateMaskedDivTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kFp16ElementsPerRepeat = 128;
    constexpr uint64_t kFp32ElementsPerRepeat = 64;
    constexpr uint64_t kFp16RepeatCycles = 8;
    constexpr uint64_t kFp32RepeatCycles = 4;
    constexpr uint64_t kVectorStartupCycles = 14;
    constexpr uint64_t kRowControlCycles = 2;
    constexpr uint64_t kRowControlEndpointCycles = 16;
    if (ctx.opcode != "TDIV" || ctx.trace == nullptr || ctx.rows <= 0 || ctx.cols <= 0 ||
        (ctx.src_dtype != "fp16" && ctx.src_dtype != "fp32") || CountCceCalls(*ctx.trace, "vdiv") != 1) {
        return {};
    }
    const uint64_t elementsPerRepeat = ctx.src_dtype == "fp16" ? kFp16ElementsPerRepeat : kFp32ElementsPerRepeat;
    if (static_cast<uint64_t>(ctx.cols) >= elementsPerRepeat) {
        return {};
    }

    // The small-column PTO path emits one strided VDIV whose repeat count is
    // rows and whose normal mask contains only cols elements.  Charging every
    // repeat as a full 256-byte vector overstates work (most visibly for
    // FP16).  Project the calibrated 8/4-cycle full-repeat slope by effective mask
    // volume, while retaining the measured mask/row-control issue floor.
    const uint64_t totalElements = static_cast<uint64_t>(ctx.rows) * static_cast<uint64_t>(ctx.cols);
    const uint64_t effectiveRepeats = (totalElements + elementsPerRepeat - 1) / elementsPerRepeat;
    const uint64_t slope = ctx.src_dtype == "fp16" ? kFp16RepeatCycles : kFp32RepeatCycles;
    const uint64_t vectorWork = slope * effectiveRepeats + kVectorStartupCycles;
    const uint64_t rowControlFloor = kRowControlCycles * static_cast<uint64_t>(ctx.rows) + kRowControlEndpointCycles;
    return {vectorWork > rowControlFloor ? vectorWork : rowControlFloor, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimateMaddTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kFp16ElementsPerRepeat = 128;
    constexpr uint64_t kFp32ElementsPerRepeat = 64;
    constexpr uint64_t kFullRepeatCycles = 4;
    constexpr uint64_t kPartialRepeatCycles = 2;
    constexpr uint64_t kPartialEndpointCycles = 13;
    if (ctx.opcode != "TMADD" || ctx.trace == nullptr || ctx.rows <= 0 || ctx.cols <= 0 ||
        (ctx.src_dtype != "fp16" && ctx.src_dtype != "fp32") || CountCceCalls(*ctx.trace, "vmadd") == 0) {
        return {};
    }
    const uint64_t elementsPerRepeat = ctx.src_dtype == "fp16" ? kFp16ElementsPerRepeat : kFp32ElementsPerRepeat;
    const uint64_t fullRepeats = static_cast<uint64_t>(ctx.cols) / elementsPerRepeat;
    const bool hasPartialRepeat = static_cast<uint64_t>(ctx.cols) % elementsPerRepeat != 0;

    // The new native profile establishes a 6-cycle completion slope for
    // separate-operand VMADD and a 4-cycle slope for the accumulator-alias
    // variant. A3 target-pipe active time follows the 4-cycle full-repeat issue
    // rate. Count-masked partial repeats use the measured two-cycle issue body
    // plus one shared source-call observer endpoint.
    uint64_t cyclesPerRow = kFullRepeatCycles * fullRepeats;
    if (hasPartialRepeat) {
        cyclesPerRow += kPartialRepeatCycles;
    }
    const uint64_t endpoint = hasPartialRepeat ? kPartialEndpointCycles : 0;
    return {static_cast<uint64_t>(ctx.rows) * cyclesPerRow + endpoint, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimateMulaTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kFp16ElementsPerRepeat = 128;
    constexpr uint64_t kFp32ElementsPerRepeat = 64;
    constexpr uint64_t kFullRepeatCycles = 4;
    constexpr uint64_t kPartialRowCycles = 2;
    constexpr uint64_t kPartialEndpointCycles = 13;
    if (ctx.opcode != "TMULA" || ctx.trace == nullptr || ctx.rows <= 0 || ctx.cols <= 0 ||
        (ctx.src_dtype != "fp16" && ctx.src_dtype != "fp32") || CountCceCalls(*ctx.trace, "vmla") != 1) {
        return {};
    }
    const uint64_t elementsPerRepeat = ctx.src_dtype == "fp16" ? kFp16ElementsPerRepeat : kFp32ElementsPerRepeat;
    const uint64_t rows = static_cast<uint64_t>(ctx.rows);
    const uint64_t cols = static_cast<uint64_t>(ctx.cols);
    if (cols >= elementsPerRepeat) {
        // Full-width TMULA is the accumulator-alias VMLA case measured by
        // at a four-cycle issue/completion slope.
        const uint64_t repeats = rows * ((cols + elementsPerRepeat - 1) / elementsPerRepeat);
        return {kFullRepeatCycles * repeats, ModelKind::CCE_TARGET_PIPE_PROJECTION};
    }
    // The strided sub-vector path issues two target-pipe cycles per row and
    // retains one 13-cycle mask/observer endpoint for the public PTO call.
    return {kPartialRowCycles * rows + kPartialEndpointCycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimatePowTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kElementsPerRepeat = 64;
    constexpr uint64_t kScalarShortBaseCycles = 132;
    constexpr uint64_t kScalarShortRowNumerator = 115;
    constexpr uint64_t kScalarShortRowDenominator = 16;
    constexpr uint64_t kTensorShortBaseCycles = 131;
    constexpr uint64_t kTensorShortRowNumerator = 67;
    constexpr uint64_t kTensorShortRowDenominator = 8;
    constexpr uint64_t kTensorRowBaseCycles = 116;
    constexpr uint64_t kTensorRepeatCycles = 12;
    const bool scalar = ctx.opcode == "TPOWS";
    if ((ctx.opcode != "TPOW" && !scalar) || ctx.trace == nullptr || ctx.rows <= 0 || ctx.cols <= 0 ||
        ctx.src_dtype != "fp32" || CountCceCalls(*ctx.trace, "vln") == 0 || CountCceCalls(*ctx.trace, "vexp") == 0) {
        return {};
    }
    const uint64_t rows = static_cast<uint64_t>(ctx.rows);
    const uint64_t cols = static_cast<uint64_t>(ctx.cols);
    if (cols < kElementsPerRepeat) {
        // One strided call per composite leaf.  Project the calibrated CCE leaf
        // completion profiles to the A3 target-pipe stream and retain the
        // shared mask/observer endpoint once per public PTO instruction.
        const uint64_t cycles =
            scalar ? kScalarShortBaseCycles + (kScalarShortRowNumerator * rows) / kScalarShortRowDenominator :
                     kTensorShortBaseCycles + (kTensorShortRowNumerator * rows) / kTensorShortRowDenominator;
        return {cycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
    }
    if (!scalar) {
        // Vector exponent TPOW lowers row-by-row.  Each extra native repeat
        // adds the combined 12-cycle issue work of the two LN/MUL/EXP chains;
        // 116 cycles are the per-row dependency and observer boundary.
        const uint64_t repeatsPerRow = (cols + kElementsPerRepeat - 1) / kElementsPerRepeat;
        return {rows * (kTensorRowBaseCycles + kTensorRepeatCycles * repeatsPerRow), ModelKind::PTO_COMPOSITE_ANALYTIC};
    }
    // TPOWS uses the continuous scalar-binary lowering.  Its aligned cases
    // already agree with hardware, so preserve the CCE-composed result.
    return {ctx.stub_cycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimateRemainderTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kBarrierCompletionCycles = 16;
    constexpr uint64_t kNonTargetCyclesPerBarrier = 4;
    if ((ctx.opcode != "TREM" && ctx.opcode != "TREMS") || ctx.trace == nullptr || ctx.stub_cycles == 0) {
        return {};
    }
    // The floating-point lowering already sits on the target-pipe scale, so it
    // never takes the non-target barrier discount.  Return before the three
    // full trace scans (HIGH_PRECISION can carry tens of thousands of calls).
    const bool floatPath = ctx.src_dtype == "fp32" || ctx.src_dtype == "fp16" || ctx.src_dtype == "bf16";
    if (floatPath) {
        return {ctx.stub_cycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
    }
    const uint64_t barriers = CountCceCalls(*ctx.trace, "pipe_barrier", kBarrierCompletionCycles);
    if (barriers == 0 || CountCceCalls(*ctx.trace, "vdiv") == 0 || CountCceCalls(*ctx.trace, "vsub") == 0) {
        return {};
    }
    // The CCE profile uses a 16-cycle completion boundary.  aiv_vec_time observes the
    // target PIPE_V portion; the four non-target observer cycles must not be
    // charged at every internal barrier of this long composite.
    //
    // The discount is calibrated on the integer lowering, whose raw CCE stub
    // over-charges the non-target barrier work.
    const uint64_t discount = kNonTargetCyclesPerBarrier * barriers;
    return {
        ctx.stub_cycles > discount ? ctx.stub_cycles - discount : ctx.stub_cycles,
        ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimateAxpyTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kFp16ElementsPerRepeat = 128;
    constexpr uint64_t kFp32ElementsPerRepeat = 64;
    constexpr uint64_t kPartialRowEndpointCycles = 11;
    if (ctx.opcode != "TAXPY" || ctx.trace == nullptr || ctx.rows <= 0 || ctx.cols <= 0 ||
        (ctx.src_dtype != "fp16" && ctx.src_dtype != "fp32") || CountCceCalls(*ctx.trace, "vaxpy") != 1) {
        return {};
    }
    const uint64_t nativeWidth = ctx.src_dtype == "fp16" ? kFp16ElementsPerRepeat : kFp32ElementsPerRepeat;
    if (static_cast<uint64_t>(ctx.cols) >= nativeWidth) {
        return {};
    }
    // Partial-row AXPY keeps eleven cycles of the native 18-cycle completion
    // head in the target-pipe window; the remaining head overlaps mask/control.
    // Full and multi-repeat rows retain the unmodified CCE leaf result.
    return {ctx.stub_cycles + kPartialRowEndpointCycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimateRecipTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kFp16ElementsPerRepeat = 128;
    constexpr uint64_t kFp32ElementsPerRepeat = 64;
    constexpr int kSmallColumnThreshold = 32;
    constexpr uint64_t kFp32OrSmallRowCycles = 3;
    constexpr uint64_t kFp32OrSmallEndpointCycles = 29;
    constexpr uint64_t kFp16RowCycles = 5;
    constexpr uint64_t kFp16EndpointCycles = 27;
    const bool scalarDiv = ctx.opcode == "TDIVS";
    if ((ctx.opcode != "TRECIP" && !scalarDiv) || ctx.trace == nullptr || ctx.rows <= 0 || ctx.cols <= 0 ||
        (ctx.src_dtype != "fp16" && ctx.src_dtype != "fp32") || CountCceCalls(*ctx.trace, "vector_dup") != 1 ||
        CountCceCalls(*ctx.trace, "vdiv") != 1 || CountCceCalls(*ctx.trace, "pipe_barrier") != 1) {
        return {};
    }
    const uint64_t rows = static_cast<uint64_t>(ctx.rows);
    const uint64_t fullWidth = ctx.src_dtype == "fp16" ? kFp16ElementsPerRepeat : kFp32ElementsPerRepeat;
    if (static_cast<uint64_t>(ctx.cols) >= fullWidth) {
        // For normal finite inputs (and non-alias TDIVS) the native
        // full-repeat stream already matches the calibrated CCE completion closely.
        return {ctx.stub_cycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
    }
    if (ctx.src_dtype == "fp32" || ctx.cols <= kSmallColumnThreshold) {
        return {kFp32OrSmallRowCycles * rows + kFp32OrSmallEndpointCycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
    }
    return {kFp16RowCycles * rows + kFp16EndpointCycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimateGemvTargetPipe(const PtoCycleContext& ctx)
{
    constexpr std::size_t kMadMArgumentIndex = 3;
    constexpr std::size_t kMadKArgumentIndex = 4;
    constexpr std::size_t kMadNArgumentIndex = 5;
    constexpr uint64_t kGemvM = 1;
    constexpr uint64_t kPaddedN = 16;
    constexpr uint64_t kMacElementsPerCycle = 8;
    constexpr uint64_t kRoundOffsetElements = 4;
    constexpr uint64_t kMinimumCycles = 3;
    if ((ctx.opcode != "TGEMV" && ctx.opcode != "TGEMV_ACC" && ctx.opcode != "TGEMV_BIAS") || ctx.trace == nullptr ||
        CountCceCalls(*ctx.trace, "mad") != 1) {
        return {};
    }
    const CceCallRecord* mad = nullptr;
    for (const auto& call : ctx.trace->cce_calls) {
        if (call.name == "mad") {
            mad = &call;
            break;
        }
    }
    if (mad == nullptr || mad->args.size() <= kMadNArgumentIndex || mad->args[kMadMArgumentIndex] != kGemvM ||
        mad->args[kMadNArgumentIndex] != kPaddedN) {
        return {};
    }
    // The A2/A3 GEMV overload lowers to a single MAD with M=1 and padded N=16;
    // only K changes the MAC-pipe active span.  The CCE completion model
    // retains the MAD head (7/10/14 cycles for K=16/64/128), whereas the
    // repeated MAC active-time contract observes a K/8 steady-state slope.
    const uint64_t k = mad->args[kMadKArgumentIndex];
    uint64_t cycles = (k + kRoundOffsetElements) / kMacElementsPerCycle;
    if (cycles < kMinimumCycles) {
        cycles = kMinimumCycles;
    }
    return {cycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimatePreluTargetPipe(const PtoCycleContext& ctx)
{
    constexpr uint64_t kMinimumBarrierCount = 3;
    constexpr uint64_t kCyclesPerRow = 17;
    if (ctx.opcode != "TPRELU" || ctx.trace == nullptr || ctx.rows <= 0 || ctx.cols <= 0 ||
        CountCceCalls(*ctx.trace, "vmul") == 0 || CountCceCalls(*ctx.trace, "vsel") == 0 ||
        CountCceCalls(*ctx.trace, "pipe_barrier") < kMinimumBarrierCount) {
        return {};
    }
    // TPRELU is TMUL -> TCMPS -> TSEL.  Real A3 execution retains a 17-cycle
    // per-row dependency/mask issue interval that is absent when the three
    // independently calibrated CCE streams are merged by the stub timeline.
    return {ctx.stub_cycles + kCyclesPerRow * static_cast<uint64_t>(ctx.rows), ModelKind::PTO_COMPOSITE_ANALYTIC};
}

// TSORT32's non-32-element-aligned lowering runs a per-row copy/dup/vbitsort
// loop (BLOCK_SIZE == 32 elements).  The raw CCE stub charges a 16-cycle
// PIPE_V drain at every internal barrier, whereas the target-pipe measurement
// excludes those drains.  Project the internal barrier drains out across all
// non-aligned shapes so the estimate stays monotonic in both rows and columns;
// the 32-element-aligned bare vbitsort lowering has no copy/dup calls and
// keeps the raw stub.
inline CycleEstimate EstimateUnalignedSort32TargetPipe(const PtoCycleContext& ctx)
{
    if (ctx.opcode != "TSORT32" || ctx.trace == nullptr || ctx.stub_cycles == 0 || ctx.rows <= 0 || ctx.cols <= 0) {
        return {};
    }
    if (CountCceCalls(*ctx.trace, "copy_ubuf_to_ubuf") == 0 || CountCceCalls(*ctx.trace, "vector_dup") == 0 ||
        CountCceCalls(*ctx.trace, "vbitsort") == 0) {
        return {};
    }
    uint64_t barrierCycles = 0;
    for (const auto& call : ctx.trace->cce_calls) {
        if (call.name == "pipe_barrier") {
            barrierCycles += call.cycles;
        }
    }
    if (barrierCycles == 0 || barrierCycles >= ctx.stub_cycles) {
        return {};
    }
    return {ctx.stub_cycles - barrierCycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

// Count-mode vector ops encode the bytes moved per repeat in the most recent
// set_vector_mask(0, count); `repeat` is the number of such repeats.  The CCE
// profile charges one 256 B block per repeat, so every repeat wider than one
// block is undercounted by (units - 1).  Derive the correction from the trace
// instead of the dst valid geometry, which differs from the src copy width for
// TFILLPAD_EXPAND and would also match the Mat/L1 create_cbuf_matrix lowering.
inline uint64_t FillPadCountModeBlockCorrection(const PtoInstrRecord& trace, uint64_t dtypeBytes)
{
    constexpr uint64_t kVectorRepeatBytes = 256;
    constexpr std::size_t kVectorMaskMinArgs = 2;
    constexpr std::size_t kVectorMaskLowIndex = 0;
    constexpr std::size_t kVectorMaskCountIndex = 1;
    constexpr std::size_t kVectorRepeatMinArgs = 3;
    constexpr std::size_t kRepeatArgumentIndex = 2;
    // Byte-sized sources are copied through a uint16_t pointer, so the mask
    // count is expressed in 2-byte units even when dtypeBytes == 1.
    constexpr uint64_t kMinCopyElementBytes = sizeof(uint16_t);
    const uint64_t effectiveElemBytes = dtypeBytes < kMinCopyElementBytes ? kMinCopyElementBytes : dtypeBytes;
    bool countMode = false;
    uint64_t count = 0;
    uint64_t extra = 0;
    for (const auto& call : trace.cce_calls) {
        if (call.name == "set_mask_count") {
            countMode = true;
            continue;
        }
        if (call.name == "set_mask_norm") {
            countMode = false;
            count = 0;
            continue;
        }
        if (countMode && call.name == "set_vector_mask") {
            count = (call.args.size() >= kVectorMaskMinArgs && call.args[kVectorMaskLowIndex] == 0) ?
                        call.args[kVectorMaskCountIndex] :
                        0;
            continue;
        }
        if (!countMode || count == 0 || count == ~0ULL || call.args.size() < kVectorRepeatMinArgs) {
            continue;
        }
        if (call.name != "vcopy" && call.name != "vector_dup") {
            continue;
        }
        const uint64_t repeat = call.args[kRepeatArgumentIndex];
        if (repeat == 0) {
            continue;
        }
        const uint64_t bytes = count * effectiveElemBytes;
        const uint64_t units = (bytes + kVectorRepeatBytes - 1) / kVectorRepeatBytes;
        if (units > 1) {
            extra += (units - 1) * repeat;
        }
    }
    return extra;
}

// Out-of-place TFILLPAD / TFILLPAD_EXPAND first copy the valid src region into
// the destination and then patch the pad columns/rows.
//
// The stub records the copy as a count-mode vcopy with repeat == valid rows and
// the row width encoded in the mask count.  Its cost table charges one vector
// repeat per row, so rows wider than 256 B are undercounted by the missing
// (units - 1) blocks per row.  Restore those blocks explicitly here instead of
// changing the shared count-mode convention (other ops such as TGATHER rely on
// the existing repeat semantics).
//
// After the byte correction the target-pipe baseline, a 4096-call steady-state
// average that keeps the copy -> pad dependency serialized, is still ~1.4x the
// ideally-overlapped stub for the normal form and ~1.5x for EXPAND (the expand
// path additionally widens the destination).  The in-place form has no copy
// stage and already matches its calibrated tolerance, so it stays on the raw
// stub.
inline CycleEstimate EstimateFillPadSteadyState(const PtoCycleContext& ctx)
{
    constexpr uint64_t kNormalScaleNumerator = 7;
    constexpr uint64_t kNormalScaleDenominator = 5;
    constexpr uint64_t kExpandScaleNumerator = 3;
    constexpr uint64_t kExpandScaleDenominator = 2;
    constexpr uint64_t kNearestRoundingDivisor = 2;
    const bool expand = ctx.opcode == "TFILLPAD_EXPAND";
    if ((!expand && ctx.opcode != "TFILLPAD") || ctx.trace == nullptr || ctx.stub_cycles == 0) {
        return {};
    }
    // The Mat/L1 overload lowers to create_cbuf_matrix and has no UB copy; the
    // steady-state completion correction only applies to the vcopy path.
    if (CountCceCalls(*ctx.trace, "vcopy") == 0) {
        return {};
    }
    const uint64_t dtypeBytes = DTypeBytes(ctx.src_dtype);
    if (dtypeBytes == 0) {
        return {};
    }
    const uint64_t corrected = ctx.stub_cycles + FillPadCountModeBlockCorrection(*ctx.trace, dtypeBytes);
    const uint64_t numerator = expand ? kExpandScaleNumerator : kNormalScaleNumerator;
    const uint64_t denominator = expand ? kExpandScaleDenominator : kNormalScaleDenominator;
    const uint64_t cycles = (corrected * numerator + denominator / kNearestRoundingDivisor) / denominator;
    return {cycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

// The smallest INT8 -> INT32 TMATMUL shapes lower to a single MAD whose raw
// CCE completion is 7-19 cycles, while the measured target-pipe baseline is
// ~17-22 cycles.  The gap is a fixed small-shape completion floor, not a
// shape-dependent slope.  Apply the same floor to every sub-floor shape so
// the estimate stays monotonic; shapes at or above the floor keep their raw
// completion.
inline CycleEstimate EstimateSmallInt8MatmulFloor(const PtoCycleContext& ctx)
{
    constexpr uint64_t kMinimumCycles = 20;
    const bool matmulLike = ctx.opcode == "TMATMUL" || ctx.opcode == "TMATMUL_ACC" || ctx.opcode == "TMATMUL_BIAS";
    if (!matmulLike || ctx.trace == nullptr || ctx.dst_dtype != "int32" || ctx.stub_cycles == 0 ||
        ctx.stub_cycles >= kMinimumCycles) {
        return {};
    }
    // The 3-argument TMATMUL_ACC(c, a, b) and TMATMUL_BIAS(c, a, b, bias)
    // expose the int8 input as src_dtype; only the 4-argument
    // TMATMUL_ACC(cOut, cIn, a, b) exposes the int32 accumulator instead.
    if (ctx.opcode != "TMATMUL_ACC" && ctx.src_dtype != "int8") {
        return {};
    }
    if (ctx.opcode == "TMATMUL_ACC" && ctx.src_dtype != "int8" && ctx.src_dtype != "int32") {
        return {};
    }
    if (CountCceCalls(*ctx.trace, "mad") != 1) {
        return {};
    }
    return {kMinimumCycles, ModelKind::CCE_TARGET_PIPE_PROJECTION};
}

inline CycleEstimate EstimatePtoCycles(const PtoCycleContext& ctx)
{
    using Estimator = CycleEstimate (*)(const PtoCycleContext&);
    // Preserve the first matching model and the original estimator priority.
    static constexpr Estimator estimators[] = {
        EstimateColumnReduce,
        EstimateFmod,
        EstimateCompareTargetPipe,
        EstimateMaddTargetPipe,
        EstimateMulaTargetPipe,
        EstimatePowTargetPipe,
        EstimateIntegerBinaryTargetPipe,
        EstimateSerializedVectorLeaf,
        EstimateMultiCallShiftTargetPipe,
        EstimateTinyFp16UnaryFloor,
        EstimateAxpyTargetPipe,
        EstimateNotTargetPipe,
        EstimateSingleCallCvtTargetPipe,
        EstimateGatherPatternTargetPipe,
        EstimateScalarLoopShift,
        EstimateMaskedDivTargetPipe,
        EstimateScalarBitwiseComposite,
        EstimateBinaryXorComposite,
        EstimateBinaryBitwiseRowStream,
        EstimateRemainderTargetPipe,
        EstimateIntegerRowMinMaxTargetPipe,
        EstimateRowArgCompositeTargetPipe,
        EstimateRowSumTargetPipe,
        EstimateRowExpandDivTargetPipe,
        EstimateRowExpandAddSubTargetPipe,
        EstimateRowExpandMulMinMaxTargetPipe,
        EstimateRowExpandExpDifTargetPipe,
        EstimateRecipTargetPipe,
        EstimateUbToUbTargetPipe,
        EstimateConcatTargetPipe,
        EstimateGemvTargetPipe,
        EstimateColArgTargetPipe,
        EstimatePartArgTargetPipe,
        EstimatePreluTargetPipe,
        EstimateDequantTargetPipe,
        EstimateSelsTargetPipe,
        EstimateExpandsTargetPipe,
        EstimateImg2ColTargetPipe,
        EstimateUnalignedSort32TargetPipe,
        EstimateSmallInt8MatmulFloor,
        EstimateFillPadSteadyState,
    };
    for (const auto estimate : estimators) {
        if (auto result = estimate(ctx)) {
            return result;
        }
    }
    return {};
}

} // namespace pto::mocker::hybrid

#endif
