/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TREMS_HPP
#define TREMS_HPP

#include <pto/common/constants.hpp>
#include "TRem.hpp"

namespace pto {
// ---- High precision remainder (issue #2), TREMS (scalar divisor) ----
// Scalar-divisor variants of the TRem.hpp machinery: the scaled divisor is
// dup'd per iteration from a host-computed |scalar|*scale product (no
// divisor buffer lives across iterations) and the divisor-dependent special
// cases are resolved on the host.
PTO_INTERNAL unsigned HpScratchRequiredCols(unsigned capVecs)
{
    // the extra 64 floats of per-vector state keep the fallback's footprint
    // negligible instead of scaling with the staged capacity; the last term is
    // the exact-step window (seven vectors per batched chunk, clamped to the
    // row's vector count) plus the split mask
    return 128 * capVecs + HpScratchMaskFloats(capVecs) + 8 + (capVecs == 1 ? 64 : 0) + HpExactWindowFloats(capVecs);
}

PTO_INTERNAL void HpScratchInit(HpScratchA2A3& s, __ubuf__ float* tmp, unsigned capVecs)
{
    unsigned v = 64 * capVecs;
    s.bTmp = tmp;
    s.k = tmp + v;
    s.cmpMask = reinterpret_cast<__ubuf__ uint8_t*>(tmp + 2 * v);
    s.addrBuf = reinterpret_cast<__ubuf__ uint32_t*>(tmp + 2 * v + HpScratchMaskFloats(capVecs));
    s.state = reinterpret_cast<__ubuf__ float*>(s.addrBuf + BIT_TO_BYTE);
    s.div = nullptr; // TREMS: the divisor is dup'd per iteration from scalars
    s.comp = s.state + (capVecs == 1 ? 64 : 0);
    HpScratchInitWindow(s, capVecs);
}

// Scalar 12/12 split (scalar code): dH keeps the top 12 significant bits of
// d, dL = d - dH is exact and holds the remaining 12.
PTO_INTERNAL void HpSplitScalar(float d, float& dH, float& dL)
{
    uint32_t bits = *reinterpret_cast<uint32_t*>(&d);
    bits &= 0xFFFFF000u;
    dH = *reinterpret_cast<float*>(&bits);
    dL = d - dH;
}

// Scalar-divisor exact step (HpExactSubS): uses vmuls with scalar d, dH, dL
// directly, eliminating all vector broadcasts of d/dH/dL and shrinking the
// required scratch window from 7+1 vectors/chunk to 4+1 vectors/chunk.
PTO_INTERNAL void HpExactSubS(
    __ubuf__ float* state, __ubuf__ float* k, float d, float dH, float dL, float scale, HpScratchA2A3& s, unsigned rep)
{
    unsigned v = rep * REPEAT_BYTE / sizeof(float);
    __ubuf__ float* kH = s.comp;
    __ubuf__ float* kL = s.comp + v;
    __ubuf__ float* p = s.comp + 2 * v;
    __ubuf__ float* c = s.comp + 3 * v;

    set_mask_norm();
    set_vector_mask(-1, -1);
    // Stage 1: kH and p both read k, write disjoint kH, p
    vand(
        reinterpret_cast<__ubuf__ uint16_t*>(kH), reinterpret_cast<__ubuf__ uint16_t*>(k),
        reinterpret_cast<__ubuf__ uint16_t*>(s.mask), static_cast<uint8_t>(rep), 1, 1, 1, 8, 8, 8);
    vmuls(p, k, d, rep, 1, 1, 8, 8); // p = RN(k*d)
    pipe_barrier(PIPE_V);
    // Stage 2: kL = k - kH and clamp p to FLT_MAX/scale
    float pMax = FMOD_HP_MAXVALUE / scale;
    vsub(kL, k, kH, rep, 1, 1, 1, 8, 8, 8);
    vmins(p, p, pMax, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 3: B = kH*dL (into k) and C = kL*dH (into c)
    vmuls(k, kH, dL, rep, 1, 1, 8, 8);
    vmuls(c, kL, dH, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 4: A = kH*dH (into kH) and D = kL*dL (into kL)
    vmuls(kH, kH, dH, rep, 1, 1, 8, 8);
    vmuls(kL, kL, dL, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 5: A - p
    vsub(kH, kH, p, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 6: + B, and in parallel scale p
    vadd(kH, kH, k, rep, 1, 1, 1, 8, 8, 8);
    if (scale != 1.0f) {
        vmuls(p, p, scale, rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    // Stage 7: + C, and in parallel state -= p*scale
    vadd(kH, kH, c, rep, 1, 1, 1, 8, 8, 8);
    vsub(state, state, p, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 8: + D -> e = k*d - p
    vadd(kH, kH, kL, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (scale != 1.0f) {
        vmuls(kH, kH, scale, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsub(state, state, kH, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// One SolveScale iteration over `rep` batched vectors with a scalar divisor.
// Uses scalar vmuls in exact rungs (no d/dH/dL vector buffers) and direct
// vector_dup of the scaled divisor into s.bTmp for vdiv.
template <bool isFmod, int32_t iterationNum, bool bTmpReady>
PTO_INTERNAL void HpSolveScaleS(
    __ubuf__ float* state, float scalarAbs, float dH, float dL, bool divIsSub, HpScratchA2A3& s, unsigned rep)
{
    float maxValue = FMOD_HP_MAXVALUE;
    float zeroV = 0.0f;
    float scale1 = FMOD_HP_SCALE1[iterationNum - 1];
    float scale2 = FMOD_HP_SCALE2[iterationNum - 1];
    unsigned lanes = rep * REPEAT_BYTE / sizeof(float);

    float div = scalarAbs;
    float dHv = dH;
    float dLv = dL;
    if constexpr (iterationNum == 1) {
        if (divIsSub) {
            float lift = FMOD_HP_SCALE1[0];
            vmuls(state, state, lift, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            div = scalarAbs * lift;
            HpSplitScalar(div, dHv, dLv);
        }
        if constexpr (!bTmpReady) {
            set_mask_norm();
            set_vector_mask(-1, -1);
            vector_dup(s.bTmp, div, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    } else if constexpr (iterationNum <= FMOD_HP_EXACT_RUNGS_A2A3) {
        if constexpr (!bTmpReady) {
            float bScale = scalarAbs * scale1;
            set_mask_norm();
            set_vector_mask(-1, -1);
            vector_dup(s.bTmp, bScale, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    } else {
        if constexpr (!bTmpReady) {
            float bScale = scalarAbs * scale1;
            bScale = bScale * scale2;
            set_mask_norm();
            set_vector_mask(-1, -1);
            vector_dup(s.bTmp, bScale, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    set_mask_norm();
    set_vector_mask(-1, -1);
    vdiv(s.k, state, s.bTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    HpRoundToInt<isFmod>(s.k, rep);

    if constexpr (iterationNum <= FMOD_HP_EXACT_RUNGS_A2A3) {
        float scale = iterationNum == 1 ? 1.0f : scale1;
        HpExactSubS(state, s.k, div, dHv, dLv, scale, s, rep);
    } else {
        vmins(s.bTmp, s.bTmp, maxValue, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(s.k, s.k, s.bTmp, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(state, state, s.k, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    if constexpr (iterationNum == 1) {
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(s.cmpMask, state, 0.0f, rep, 1, 1, 8, 8);
        vector_dup(s.k, zeroV, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(s.k, s.bTmp, s.k, s, rep, lanes);
        vadd(state, state, s.k, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

// Active iteration chain startRung -> 1 on one state buffer (per-vector path).
template <bool isFmod, int32_t iterationNum>
PTO_INTERNAL void HpSolveScaleSeqS(
    __ubuf__ float* state, float scalarAbs, float dH, float dL, bool divIsSub, HpScratchA2A3& s, unsigned rep,
    int32_t startRung)
{
    if (iterationNum <= startRung) {
        HpSolveScaleS<isFmod, iterationNum, false>(state, scalarAbs, dH, dL, divIsSub, s, rep);
    }
    if constexpr (iterationNum > 1) {
        HpSolveScaleSeqS<isFmod, iterationNum - 1>(state, scalarAbs, dH, dL, divIsSub, s, rep, startRung);
    }
}

// Postprocessing for a scalar divisor (TREMS): dividend sign restore,
// subnormal rescale, exception fixups and the remainder sign correction.
// Mirrors a5 TFmodRemHPPost<false> with the divisor-dependent branches
// resolved on the host (the scalar is known at kernel launch); t is reused
// across disjoint lifetimes (probe -> candidate) instead of a second temp.
PTO_INTERNAL void HpPostS(
    __ubuf__ float* state, __ubuf__ float* src0, float scalar, float absScalar, HpScratchA2A3& s, unsigned rep)
{
    unsigned lanes = rep * REPEAT_BYTE / sizeof(float);
    // sign restore: state = (src0 < 0) ? -state : state
    // (A5: multiply by 1 - 2*signbit(src0); same op count without the
    // sign-bit extraction buffers. vcmpvs_lt sees negative subnormals; -0.0
    // reads as 0, and the src0==0 exception fix overwrites that lane anyway.)
    set_mask_norm();
    set_vector_mask(-1, -1);
    vcmpvs_lt(s.cmpMask, src0, 0.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(s.k, state, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(state, s.k, state, s, rep, lanes);

    // subnormal-divisor rescale: state *= 2^-24 when |scalar| <= min normal
    if (absScalar <= FMOD_HP_SUBNORMAL) {
        float postScale = FMOD_HP_POST_SCALE;
        vmuls(state, state, postScale, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    if (HpScalarIsInf(scalar)) {
        // x % +-inf: src0 (NaN when src0 is also +-inf). Order mirrors
        // SolveExceptionScenarios: src1-inf selects src0, then any +-inf
        // dividend selects NaN.
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_eq(s.cmpMask, src0, scalar, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(state, src0, state, s, rep, lanes);
        vabs(s.k, src0, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcmpvs_eq(s.cmpMask, s.k, HpInf(), rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vector_dup(s.k, HpNan(), rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(state, s.k, state, s, rep, lanes);
    } else if (scalar != 0.0f) {
        // finite nonzero scalar: src0 = +-0 keeps src0 (sign of zero result)
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_eq(s.cmpMask, src0, 0.0f, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(state, src0, state, s, rep, lanes);
    }

    // remainder sign correction: if state and scalar have opposite signs, state += scalar.
    // The probe is state * sign(scalar), not state * scalar: the latter underflows to
    // zero for a small remainder and a small divisor, and the correction was then
    // skipped, so the lane kept the sign of x (issue #968). t holds the probe only
    // until vcmp consumes it, then becomes the candidate - no second temp buffer
    // needed. Skipped for an inf scalar: x % +-inf = x (the exception chain above
    // already fixed those lanes).
    if (!HpScalarIsInf(scalar)) {
        float signScalar = scalar < 0.0f ? -1.0f : 1.0f;
        vmuls(s.k, state, signScalar, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(s.cmpMask, s.k, 0.0f, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(s.k, state, scalar, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(state, s.k, state, s, rep, lanes);
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
}

// x % +-inf short-circuit: dst = |src| inf ? NaN : src (fmod semantics).
// The per-iteration divisor dups and the sign-correction probe both
// misbehave when the scalar itself is +-inf, so an inf scalar never enters
// the iteration chain.
template <unsigned dstRowStride, unsigned srcRowStride>
PTO_INTERNAL void TRemSInfScalar(
    __ubuf__ float* dst, __ubuf__ float* src, float scalar, __ubuf__ float* tmp, unsigned validRows, unsigned validCols)
{
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(float);
    unsigned fullPerRow = validCols / elementsPerRepeat;
    unsigned tailCount = validCols - fullPerRow * elementsPerRepeat;
    HpScratchA2A3 s;
    HpScratchInit(s, tmp, 1);
    for (unsigned row = 0; row < validRows; ++row) {
        __ubuf__ float* dstRow = dst + row * dstRowStride;
        __ubuf__ float* srcRow = src + row * srcRowStride;
        for (unsigned j = 0; j <= fullPerRow; ++j) {
            unsigned count = (j < fullPerRow) ? elementsPerRepeat : tailCount;
            if (count == 0) {
                break;
            }
            __ubuf__ float* d = dstRow + j * elementsPerRepeat;
            __ubuf__ float* x = srcRow + j * elementsPerRepeat;
            set_mask_norm();
            set_vector_mask(-1, -1);
            vabs(s.k, x, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vcmpvs_eq(s.cmpMask, s.k, HpInf(), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vector_dup(s.k, HpNan(), 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            // |x|==inf -> NaN lands in s.bTmp (unused here): src stays
            // read-only. Floored: opposite-sign x -> x + scalar, same-sign
            // x -> x; zero lanes keep x (0*inf probe is NaN).
            HpSelect(s.bTmp, s.k, x, s, 1, count);
            vmuls(s.k, s.bTmp, scalar, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadds(d, s.bTmp, scalar, 1, 1, 1, 8, 8); // candidate = x + scalar = copysign(inf, scalar)
            pipe_barrier(PIPE_V);
            vcmpvs_lt(s.cmpMask, s.k, 0.0f, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            HpSelect(d, d, s.bTmp, s, 1, count);
        }
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
}

// ---- Staged TREMS drivers ----
// Staging reuses dst as scratch, so it needs enough full vectors to amortize
// the extra seed/fixup passes and must not alias the input.
template <typename TileDataDst, typename TileDataSrc>
PTO_INTERNAL bool TRemSStagedEligibleA2A3(
    const __ubuf__ float* dst, const __ubuf__ float* src, uint32_t validRows, uint32_t validCols)
{
    constexpr uint32_t elemsPerRepeat = REPEAT_BYTE / sizeof(float);
    if (validRows * (validCols / elemsPerRepeat) < TREM_HP_STAGED_MIN_VECS_A2A3) {
        return false;
    }
    return TRemHpStagedDisjointA2A3<float>(
        dst, TileDataDst::Rows * TileDataDst::Cols, src, TileDataSrc::Rows * TileDataSrc::Cols);
}

// One full-vector row through all 11 iterations with the state kept in a
// scratch buffer, then postprocessing and one masked write to dst. This is
// the per-vector ("register path") organization: it is the fallback below the
// staging threshold, for aliased tiles, and for each row's tail.
template <bool isFmod, unsigned dstRowStride, unsigned srcRowStride>
PTO_INTERNAL void TRemSHpVector(
    __ubuf__ float* dstRow, __ubuf__ float* srcRow, float scalar, float absScalar, float dH, float dL, bool divIsSub,
    HpScratchA2A3& s, unsigned count)
{
    set_mask_count();
    set_vector_mask(0, count);
    vabs(s.state, srcRow, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmax(s.k, s.state, 1, 1, 1, 8, ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float maxAbsX = s.k[0];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int32_t startRung = HpComputeStartRung(maxAbsX, absScalar);

    HpSolveScaleSeqS<isFmod, FMOD_ITERATION_NUM_MAX_A2A3>(s.state, absScalar, dH, dL, divIsSub, s, 1, startRung);
    HpPostS(s.state, srcRow, scalar, absScalar, s, 1);

    set_mask_count();
    set_vector_mask(0, count);
    vadds(dstRow, s.state, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

// Per-vector path over every full vector and tail of the tile.
template <bool isFmod, unsigned dstRowStride, unsigned srcRowStride>
PTO_INTERNAL void TRemSHpRegister(
    __ubuf__ float* dst, __ubuf__ float* src, float scalar, __ubuf__ float* tmp, unsigned validRows, unsigned validCols)
{
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(float);
    unsigned fullPerRow = validCols / elementsPerRepeat;
    unsigned tailCount = validCols - fullPerRow * elementsPerRepeat;
    float absScalar = scalar < 0.0f ? -scalar : scalar;
    bool divIsSub = absScalar <= FMOD_HP_SUBNORMAL;
    float dH = 0.0f;
    float dL = 0.0f;
    HpSplitScalar(absScalar, dH, dL);

    HpScratchA2A3 s;
    HpScratchInit(s, tmp, 1);

    for (unsigned row = 0; row < validRows; ++row) {
        __ubuf__ float* dstRow = dst + row * dstRowStride;
        __ubuf__ float* srcRow = src + row * srcRowStride;
        for (unsigned j = 0; j < fullPerRow; ++j) {
            TRemSHpVector<isFmod, dstRowStride, srcRowStride>(
                dstRow + j * elementsPerRepeat, srcRow + j * elementsPerRepeat, scalar, absScalar, dH, dL, divIsSub, s,
                elementsPerRepeat);
        }
        if (tailCount > 0) {
            TRemSHpVector<isFmod, dstRowStride, srcRowStride>(
                dstRow + fullPerRow * elementsPerRepeat, srcRow + fullPerRow * elementsPerRepeat, scalar, absScalar, dH,
                dL, divIsSub, s, tailCount);
        }
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
}

// One iteration over every row's full vectors (state staged in dst rows).
// Broadcasts s.bTmp ONCE per rung (instead of per row/chunk) and skips dead upper rungs.
template <bool isFmod, int32_t iterationNum, unsigned dstRowStride, unsigned srcRowStride>
PTO_INTERNAL void TRemSStageSeqS(
    __ubuf__ float* dst, float scalarAbs, float dH, float dL, bool divIsSub, HpScratchA2A3& s, unsigned validRows,
    unsigned fullPerRow, int32_t startRung)
{
    constexpr unsigned elemsPerRepeat = REPEAT_BYTE / sizeof(float);
    if (iterationNum <= startRung) {
        if constexpr (iterationNum <= FMOD_HP_EXACT_RUNGS_A2A3) {
            unsigned chunkCap = HpExactChunk(fullPerRow);
            float bScale = scalarAbs;
            if constexpr (iterationNum == 1) {
                if (divIsSub) {
                    bScale = scalarAbs * FMOD_HP_SCALE1[0];
                }
            } else {
                bScale = scalarAbs * FMOD_HP_SCALE1[iterationNum - 1];
            }
            set_mask_norm();
            set_vector_mask(-1, -1);
            vector_dup(s.bTmp, bScale, chunkCap, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            for (unsigned row = 0; row < validRows; ++row) {
                for (unsigned j = 0; j < fullPerRow; j += TREM_HP_FUSED_CHUNK_A2A3) {
                    unsigned rep = fullPerRow - j;
                    if (rep > TREM_HP_FUSED_CHUNK_A2A3) {
                        rep = TREM_HP_FUSED_CHUNK_A2A3;
                    }
                    HpSolveScaleS<isFmod, iterationNum, true>(
                        dst + row * dstRowStride + j * elemsPerRepeat, scalarAbs, dH, dL, divIsSub, s, rep);
                }
            }
        } else {
            float bScale = scalarAbs * FMOD_HP_SCALE1[iterationNum - 1];
            bScale = bScale * FMOD_HP_SCALE2[iterationNum - 1];
            set_mask_norm();
            set_vector_mask(-1, -1);
            vector_dup(s.bTmp, bScale, fullPerRow, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            for (unsigned row = 0; row < validRows; ++row) {
                HpSolveScaleS<isFmod, iterationNum, true>(
                    dst + row * dstRowStride, scalarAbs, dH, dL, divIsSub, s, fullPerRow);
            }
        }
    }
    if constexpr (iterationNum > 1) {
        TRemSStageSeqS<isFmod, iterationNum - 1, dstRowStride, srcRowStride>(
            dst, scalarAbs, dH, dL, divIsSub, s, validRows, fullPerRow, startRung);
    }
}

// Staged path: seed |src0| + fold max(|src0|) once, skip dead upper rungs,
// run active rungs with scalar vmuls and hoisted bTmp dup, then post + tails.
template <bool isFmod, unsigned dstRowStride, unsigned srcRowStride>
PTO_INTERNAL void TRemSStagedA2A3(
    __ubuf__ float* dst, __ubuf__ float* src, float scalar, __ubuf__ float* tmp, unsigned validRows, unsigned validCols)
{
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(float);
    unsigned fullPerRow = validCols / elementsPerRepeat;
    unsigned tailCount = validCols - fullPerRow * elementsPerRepeat;
    float absScalar = scalar < 0.0f ? -scalar : scalar;
    bool divIsSub = absScalar <= FMOD_HP_SUBNORMAL;
    float dH = 0.0f;
    float dL = 0.0f;
    HpSplitScalar(absScalar, dH, dL);

    PTO_ASSERT(fullPerRow <= 255, "TREMS HP staged: validCols exceeds 255 full vectors per row; split the tile.");

    HpScratchA2A3 s;
    HpScratchInit(s, tmp, fullPerRow);

    // Seed dst = |src0| and fold max(|src0|) into 64-float accumulator in s.k.
    set_mask_norm();
    set_vector_mask(-1, -1);
    __ubuf__ float* accMax = s.k;
    vector_dup(accMax, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (unsigned row = 0; row < validRows; ++row) {
        __ubuf__ float* dstRow = dst + row * dstRowStride;
        vabs(dstRow, src + row * srcRowStride, fullPerRow, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(accMax, accMax, dstRow, fullPerRow, 1, 1, 1, 0, 0, 8);
        pipe_barrier(PIPE_V);
    }
    vcmax(accMax, accMax, 1, 1, 1, 8, ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float maxAbsX = accMax[0];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int32_t startRung = HpComputeStartRung(maxAbsX, absScalar);

    TRemSStageSeqS<isFmod, FMOD_ITERATION_NUM_MAX_A2A3, dstRowStride, srcRowStride>(
        dst, absScalar, dH, dL, divIsSub, s, validRows, fullPerRow, startRung);

    // postprocessing pass
    for (unsigned row = 0; row < validRows; ++row) {
        __ubuf__ float* dstRow = dst + row * dstRowStride;
        HpPostS(dstRow, src + row * srcRowStride, scalar, absScalar, s, fullPerRow);
    }

    if (tailCount > 0) {
        HpScratchA2A3 s1;
        HpScratchInit(s1, tmp, 1);
        for (unsigned row = 0; row < validRows; ++row) {
            TRemSHpVector<isFmod, dstRowStride, srcRowStride>(
                dst + row * dstRowStride + fullPerRow * elementsPerRepeat,
                src + row * srcRowStride + fullPerRow * elementsPerRepeat, scalar, absScalar, dH, dL, divIsSub, s1,
                tailCount);
        }
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
}

// Formula: remainder(a, b) = a - floor(a/b) * b; if result * scalar < 0, add
// scalar so the result takes the scalar's sign.
// tmp layout (single row, columns measured in T elements):
//   [0, dstRowStride)                    sign-correction candidate (dst + x)
//   [dstRowStride, dstRowStride+maskF)   packed compare bitmask, 32-byte aligned
//   [dstRowStride+maskF, +8)             cmpmask address buffer (64-bit)
struct RemSOp {
    // vcmpvs_lt must run in norm mask mode with explicit repeatTimes: a single
    // repeat only emits the first 64 bits of the packed mask and leaves stale
    // UB beyond element 64, so vsel would pick stale bits for validCols > 64.
    // VSEL_TENSOR_TENSOR_MODE (2) reads the packed bitmask through the
    // two-level address indirection (same convention as TRem / TSel).
    PTO_INTERNAL static void RemSF32Instr(
        __ubuf__ float* dst, __ubuf__ float* src, float x, __ubuf__ float* tmp, unsigned dstRowStride,
        unsigned repeatTimes, unsigned validCols)
    {
        // Step 1: tmp = x (broadcast scalar)
        vector_dup(tmp, x, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Step 2: tmp = src / x
        vdiv(tmp, src, tmp, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Step 3: tmp = floor(tmp) - truncate towards zero
        vconv_f322f32f(tmp, tmp, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Step 4: tmp = tmp * x = floor(src/x) * x
        // (kept in tmp: dst may alias src, so dst must not be written before
        // src's last read below)
        vmuls(tmp, tmp, x, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Step 5: tmp = src - tmp = src - floor(src/x) * x (remainder r)
        vsub(tmp, src, tmp, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Sign correction: if r * scalar < 0, then r += scalar.
        // src is fully consumed, so dst is safe to use as the probe register.
        // Step 6: dst = r * x (check if signs differ)
        vmuls(dst, tmp, x, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        unsigned maskBytes = CeilDivision(dstRowStride, BIT_TO_BYTE);
        unsigned maskFloats = CeilDivision(maskBytes, BLOCK_BYTE_SIZE) * BIT_TO_BYTE;
        __ubuf__ uint8_t* cmpMask = reinterpret_cast<__ubuf__ uint8_t*>(tmp + dstRowStride);
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(cmpMask, dst, 0.0f, repeatTimes, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // set_cmpmask dereferences a full 64-bit address. Duplicating the 32-bit
        // address with vector_dup fills both halves ((addr<<32)|addr), so vsel
        // reads the packed mask from a garbage address (observed as effectively
        // random per-element selects). Store the true 64-bit address with a
        // scalar UB store, flags around it (pypto arch32 select idiom).
        __ubuf__ uint64_t* addrBuf = reinterpret_cast<__ubuf__ uint64_t*>(tmp + dstRowStride + maskFloats);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        *addrBuf = static_cast<uint64_t>(reinterpret_cast<int64_t>(cmpMask));
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_cmpmask(addrBuf);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0, validCols);
        // Step 7: candidate = r + x into dst[0..validCols)
        vadds(dst, tmp, x, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Step 8: vsel mode 2 — pick dst (r + x) where the packed mask bit is
        // set, tmp (r) otherwise
        vsel(dst, dst, tmp, 1, 1, 1, 1, 8, 8, 8, 2);
        pipe_barrier(PIPE_V);
    }

    // INT32 remainder in a strictly read-only-src form: the float-domain
    // dividend and the divisor/quotient chain live in tmp (rows [0,R) and
    // [R,2R)), src is never written, and dst receives rint(a) as src's last
    // read completes. tmp contract: 2*dstRowStride + maskF + 8 floats.
    PTO_INTERNAL static void RemSInt32Instr(
        __ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t x, __ubuf__ int32_t* tmp, unsigned dstRowStride,
        unsigned repeatTimes, unsigned validCols)
    {
        __ubuf__ float* dst_f = reinterpret_cast<__ubuf__ float*>(dst);
        __ubuf__ float* rowA_f = reinterpret_cast<__ubuf__ float*>(tmp);
        __ubuf__ float* rowQ_f = rowA_f + dstRowStride;
        __ubuf__ int32_t* rowQ_i = reinterpret_cast<__ubuf__ int32_t*>(rowQ_f);

        vconv_s322f32(rowA_f, src, 1, 1, 1, 8, 8); // rowA = float(a); src untouched
        vector_dup(rowQ_f, (float)x, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vconv_f322s32r(dst, rowA_f, 1, 1, 1, 8, 8); // dst = rint(a) (src's last read above)
        pipe_barrier(PIPE_V);

        vdiv(rowQ_f, rowA_f, rowQ_f, 1, 1, 1, 1, 8, 8, 8); // rowQ = q_f (divisor consumed)
        pipe_barrier(PIPE_V);
        vconv_f322s32f(rowQ_i, rowQ_f, 1, 1, 1, 8, 8); // floor quotient q (int)
        pipe_barrier(PIPE_V);
        vmuls(rowQ_i, rowQ_i, x, 1, 1, 1, 8, 8); // q * x (int)
        pipe_barrier(PIPE_V);
        vsub(dst, dst, rowQ_i, 1, 1, 1, 1, 8, 8, 8); // r = rint(a) - q*x
        pipe_barrier(PIPE_V);

        vconv_s322f32(dst_f, dst, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(rowQ_f, dst_f, (float)x, 1, 1, 1, 8, 8); // sign probe: r * x
        pipe_barrier(PIPE_V);

        unsigned maskBytes = CeilDivision(dstRowStride, BIT_TO_BYTE);
        unsigned maskFloats = CeilDivision(maskBytes, BLOCK_BYTE_SIZE) * BIT_TO_BYTE;
        __ubuf__ uint8_t* cmpMask = reinterpret_cast<__ubuf__ uint8_t*>(rowQ_f + dstRowStride);
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(cmpMask, rowQ_f, 0.0f, repeatTimes, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        __ubuf__ uint32_t* addrBuf = reinterpret_cast<__ubuf__ uint32_t*>(rowQ_f + dstRowStride + maskFloats);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        *(reinterpret_cast<__ubuf__ uint64_t*>(addrBuf)) = static_cast<uint64_t>(reinterpret_cast<int64_t>(cmpMask));
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_cmpmask(addrBuf);
        pipe_barrier(PIPE_V);

        set_mask_count();
        set_vector_mask(0, validCols);
        vadds(rowQ_f, dst_f, (float)x, 1, 1, 1, 8, 8); // candidate r + x
        pipe_barrier(PIPE_V);

        vsel(dst_f, rowQ_f, dst_f, 1, 1, 1, 1, 8, 8, 8, 2);
        pipe_barrier(PIPE_V);

        vconv_f322s32z(dst, dst_f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
};

template <
    auto PrecisionType, typename TileDataDst, typename TileDataSrc, typename TileDataTmp, unsigned elementsPerRepeat,
    unsigned blockSizeElem, unsigned dstRowStride, unsigned srcRowStride>
__tf__ PTO_INTERNAL void TRemS(
    typename TileDataDst::TileDType __out__ dst, typename TileDataSrc::TileDType __in__ src,
    typename TileDataDst::DType x, typename TileDataTmp::TileDType __in__ tmp, unsigned validRows, unsigned validCols)
{
    using T = typename TileDataDst::DType;

    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* srcPtr = (__ubuf__ T*)__cce_get_tile_ptr(src);
    __ubuf__ T* tmpPtr = (__ubuf__ T*)__cce_get_tile_ptr(tmp);

    if constexpr (
        PrecisionType == RemSAlgorithm::HIGH_PRECISION && (std::is_same_v<T, float> || std::is_same_v<T, float32_t>)) {
        // Staged loop inversion when eligible (enough full vectors, no
        // aliasing), per-vector iterations otherwise. An inf scalar
        // short-circuits with floored inf semantics (see appendix).
        if (HpScalarIsInf((float)x)) {
            TRemSInfScalar<dstRowStride, srcRowStride>(
                reinterpret_cast<__ubuf__ float*>(dstPtr), reinterpret_cast<__ubuf__ float*>(srcPtr), (float)x,
                reinterpret_cast<__ubuf__ float*>(tmpPtr), validRows, validCols);
            set_mask_norm();
            set_vector_mask(-1, -1);
            return;
        }
        unsigned capVecs = validCols / elementsPerRepeat;
        if (capVecs == 0) {
            capVecs = 1; // per-vector path scratch
        }
        if (TRemSStagedEligibleA2A3<TileDataDst, TileDataSrc>(
                reinterpret_cast<__ubuf__ float*>(dstPtr), reinterpret_cast<__ubuf__ float*>(srcPtr), validRows,
                validCols)) {
            TRemSStagedA2A3<false, dstRowStride, srcRowStride>(
                reinterpret_cast<__ubuf__ float*>(dstPtr), reinterpret_cast<__ubuf__ float*>(srcPtr), (float)x,
                reinterpret_cast<__ubuf__ float*>(tmpPtr), validRows, validCols);
        } else {
            TRemSHpRegister<false, dstRowStride, srcRowStride>(
                reinterpret_cast<__ubuf__ float*>(dstPtr), reinterpret_cast<__ubuf__ float*>(srcPtr), (float)x,
                reinterpret_cast<__ubuf__ float*>(tmpPtr), validRows, validCols);
        }
        set_mask_norm();
        set_vector_mask(-1, -1);
        return;
    }

    uint16_t repeatTimes = CeilDivision(validCols, elementsPerRepeat);

    set_mask_count();
    set_vector_mask(0, validCols);
    for (int i = 0; i < (int)validRows; ++i) {
        __ubuf__ T* dstNext = dstPtr + i * dstRowStride;
        __ubuf__ T* s0Next = srcPtr + i * srcRowStride;
        // Note: tmp buffer is reused for each row iteration to save memory
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, float32_t>) {
            RemSOp::RemSF32Instr(dstNext, s0Next, x, tmpPtr, dstRowStride, repeatTimes, validCols);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            RemSOp::RemSInt32Instr(dstNext, s0Next, x, tmpPtr, dstRowStride, repeatTimes, validCols);
        } else {
            static_assert(sizeof(T) == 0, "TREMS: Unsupported tile DType.");
        }
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
}

template <auto PrecisionType = RemSAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc, typename TileDataTmp>
PTO_INTERNAL void TREMS_IMPL(TileDataDst& dst, TileDataSrc& src, typename TileDataSrc::DType scalar, TileDataTmp& tmp)
{
    using T = typename TileDataDst::DType;

    // static assertions
    static_assert(
        std::is_same_v<T, typename TileDataSrc::DType>, "TREMS: The data types of dst and src must be the same.");
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, float32_t> || std::is_same_v<T, int32_t>,
        "Fix: TREMS supports only float and int32 element types.");
    static_assert(
        TileDataDst::Loc == TileType::Vec && TileDataSrc::Loc == TileType::Vec,
        "TREMS: TileType of dst and src tiles must be TileType::Vec.");
    static_assert(TileDataDst::isRowMajor && TileDataSrc::isRowMajor, "TREMS: Only support row major layout.");

    // dynamic checks
    PTO_ASSERT(
        dst.GetValidRow() == src.GetValidRow() && dst.GetValidRow() > 0,
        "TREMS: Number of valid rows of dst and src must be the same, and both greater than 0.");
    PTO_ASSERT(
        dst.GetValidCol() == src.GetValidCol() && dst.GetValidCol() > 0,
        "TREMS: Number of valid columns of dst and src must be the same, and all greater than 0.");
    // Single-row tmp layout: [0, dstRowStride) sign-correction candidate,
    // [dstRowStride, dstRowStride+maskFloats) packed bitmask (32-byte aligned),
    // then an 8-element (32-byte) address buffer.
    constexpr unsigned dstRowStride = TileDataDst::RowStride;
    // BIT_TO_BYTE bits per byte, packed mask rounded up to BLOCK_BYTE_SIZE bytes
    constexpr unsigned maskBytes = (dstRowStride + BIT_TO_BYTE - 1) / BIT_TO_BYTE;
    constexpr unsigned maskFloats = ((maskBytes + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE) * (BLOCK_BYTE_SIZE / 4);
    // the int path keeps the float-domain dividend and the quotient chain in
    // tmp (src is read-only), so it needs one row more than the float path
    constexpr unsigned tmpRequiredCols =
        (std::is_same_v<T, int32_t> ? 2 * dstRowStride : dstRowStride) + maskFloats + BIT_TO_BYTE;
    // The high precision path needs the larger scratch contract from
    // HpScratchRequiredCols above, sized for the staged capacity (full vectors per
    // row, at least 1 for the per-vector fallback).
    unsigned hpRequiredCols = 0;
    if constexpr (
        PrecisionType == RemSAlgorithm::HIGH_PRECISION && (std::is_same_v<T, float> || std::is_same_v<T, float32_t>)) {
        constexpr unsigned elemsPerRepeatHp = REPEAT_BYTE / sizeof(float);
        unsigned capVecs = dst.GetValidCol() / elemsPerRepeatHp;
        hpRequiredCols = HpScratchRequiredCols(capVecs > 0 ? capVecs : 1);
    }
    PTO_ASSERT(
        tmp.GetValidRow() >= 1 &&
            tmp.GetValidCol() >= (tmpRequiredCols > hpRequiredCols ? tmpRequiredCols : hpRequiredCols),
        "TREMS: tmp tile must have 1 row and enough columns for candidate, mask and address buffer.");

    constexpr unsigned blockSizeElem = BLOCK_BYTE_SIZE / sizeof(T);
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(T);
    constexpr unsigned srcRowStride = TileDataSrc::RowStride;
    TRemS<
        PrecisionType, TileDataDst, TileDataSrc, TileDataTmp, elementsPerRepeat, blockSizeElem, dstRowStride,
        srcRowStride>(dst.data(), src.data(), scalar, tmp.data(), dst.GetValidRow(), dst.GetValidCol());
}
} // namespace pto

#endif
