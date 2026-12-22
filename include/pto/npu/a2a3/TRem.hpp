/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under
the terms and conditions of CANN Open Software License Agreement Version 2.0
(the "License"). Please refer to the License for details. You may not use this
file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS
IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A
PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the
full text of the License.
*/

#ifndef TREM_HPP
#define TREM_HPP

#include <pto/common/constants.hpp>

namespace pto {
// ---- High precision remainder (issue #2), A2/A3 ----
// TREM owns the shared HP math here (digit-peeling core, scratch/select
// machinery, staged loop inversion); TRemS.hpp adds the scalar-divisor
// variants. All operands are UB buffers with pipe_barrier between dependent
// ops. Rigorous algorithm notes: docs/en/isa/TREM.md appendix.
constexpr uint32_t FMOD_ITERATION_NUM_MAX_A2A3 = 11;

constexpr float FMOD_HP_SUBNORMAL = 1.1754944e-38f; // min normal, same threshold as A5
constexpr float FMOD_HP_MAXVALUE = 3.4028235e38f;

// Scaling schedule of the A5 implementation (a5/TRem.hpp) as exact powers of two (hex float
// literals): rung i divides the state by |y| * SCALE1[i-1] * SCALE2[i-1] = |y| * 2^(24*(i-1)).
// Applied as two exact steps, the upper rungs overflow to inf, where the digit is 0.
constexpr float FMOD_HP_SCALE1[FMOD_ITERATION_NUM_MAX_A2A3] = {
    0x1p24f, 0x1p24f, 0x1p48f, 0x1p72f, 0x1p96f, 0x1p120f, 0x1p120f, 0x1p120f, 0x1p120f, 0x1p120f, 0x1p120f};
constexpr float FMOD_HP_SCALE2[FMOD_ITERATION_NUM_MAX_A2A3] = {1.0f,    1.0f,    1.0f,    1.0f,    1.0f,    1.0f,
                                                               0x1p24f, 0x1p48f, 0x1p72f, 0x1p96f, 0x1p120f};
constexpr float FMOD_HP_POST_SCALE = 5.9604645e-8f; // 2^-24
// Rungs 1..FMOD_HP_EXACT_RUNGS_A2A3 subtract the exact product k * b (HpExactSub). The rungs above
// it take the plain rounded product; their lowest scaled divisor is |y| * 2^144, which exceeds
// every finite |x| once |y| >= 2^-16, so for such divisors their digit is 0 and they are no-ops.
constexpr int32_t FMOD_HP_EXACT_RUNGS_A2A3 = 6;
// Batching of the exact rungs in the staged passes: each batched call advances this many vectors
// of a row; 1 reproduces the per-vector behavior. The comp scratch scales with it (see
// HpExactWindowFloats).
#ifndef TREM_HP_FUSED_CHUNK_A2A3_OVERRIDE
constexpr uint32_t TREM_HP_FUSED_CHUNK_A2A3 = 16;
#else
constexpr uint32_t TREM_HP_FUSED_CHUNK_A2A3 = TREM_HP_FUSED_CHUNK_A2A3_OVERRIDE;
#endif

// Scratch contract, in floats from the tmp tile base, for a capacity of C
// 64-element vectors (C = full vectors per row for the staged passes, 1 for
// the per-vector path); disjoint lifetimes share storage:
//   [0, 64C)        bTmp    scaled divisor (dup'd from |scalar|*scale per iter)
//   [64C, 128C)     k/t     quotient (f32/s32 views), then general temp
//                           (k*bTmp product, sign, select/probe operands)
//   [128C, +maskF)  cmpMask packed compare bitmask (32B aligned, padded)
//   [+maskF, +8)    addrBuf 64-bit cmpmask address buffer
//   cap == 1 only: [+8, +72) state across the 11 iterations (staged passes
//                  keep state in dst; sign handling is compare+select on t)
//   then HpExactWindowFloats(C): the exact-step window, HP_EXACT_TEMPS_A2A3
//   vectors per batched vector, and the split mask
struct HpScratchA2A3 {
    __ubuf__ float* bTmp;
    __ubuf__ float* k; // quotient and post-quotient temp share this region
    __ubuf__ uint8_t* cmpMask;
    __ubuf__ uint32_t* addrBuf;
    __ubuf__ float* state; // per-vector path (cap == 1) only
    __ubuf__ float* div;   // TREM only: |src1| row, live through one pass
    __ubuf__ float* comp;  // exact-step window (see HpExactSub)
    __ubuf__ float* mask;  // one vector per batched vector: the split mask, after the window
    __ubuf__ float* dup;   // TREMS per-vector path only: broadcast unscaled divisor
    __ubuf__ float* dH;    // per-vector path only: 12/12 split of the divisor, hoisted out of rungs 6..2
    __ubuf__ float* dL;
};

PTO_INTERNAL unsigned HpScratchMaskFloats(unsigned capVecs)
{
    unsigned maskBytes = capVecs * BIT_TO_BYTE; // 64 bits per vector = 8 bytes
    return ((maskBytes + BLOCK_BYTE_SIZE - 1) / BLOCK_BYTE_SIZE) * (BLOCK_BYTE_SIZE / 4);
}

// Exact-step window (HpExactSub): HP_EXACT_TEMPS_A2A3 vectors of 64 floats per
// batched vector, sized by the chunk (clamped to the row's vector count), and
// the split mask, which vand addresses per repeat like any operand and which
// therefore spans the chunk as well.
constexpr uint32_t HP_EXACT_TEMPS_A2A3 = 7;

PTO_INTERNAL unsigned HpExactChunk(unsigned capVecs)
{
    return capVecs < TREM_HP_FUSED_CHUNK_A2A3 ? capVecs : TREM_HP_FUSED_CHUNK_A2A3;
}

PTO_INTERNAL unsigned HpExactWindowFloats(unsigned capVecs)
{
    return (HP_EXACT_TEMPS_A2A3 + 1) * 64 * HpExactChunk(capVecs);
}

// TREM (vector divisor) scratch: the |src1| row stays live through a whole
// pass, adding one more 64C region ahead of the TREMS layout:
//   [0, 64C) div, [64C, 128C) bTmp, [128C, 192C) k, then cmpMask/addrBuf,
//   state (cap == 1 only) and the exact-step window after them.
PTO_INTERNAL unsigned HpScratchRequiredColsV(unsigned capVecs)
{
    return 192 * capVecs + HpScratchMaskFloats(capVecs) + 8 + (capVecs == 1 ? 64 : 0) + HpExactWindowFloats(capVecs);
}

// Shared tail of the TREM and TREMS layouts: s.comp is set on entry.
PTO_INTERNAL void HpScratchInitWindow(HpScratchA2A3& s, unsigned capVecs)
{
    s.mask = s.comp + HP_EXACT_TEMPS_A2A3 * 64 * HpExactChunk(capVecs);
    s.dup = capVecs == 1 ? s.comp + 4 * 64 : nullptr;
    s.dH = capVecs == 1 ? s.comp + 5 * 64 : nullptr;
    s.dL = capVecs == 1 ? s.comp + 6 * 64 : nullptr;
    // split mask: keep the top 11 mantissa bits of every lane (0xFFFFF000 per 32-bit word; vand
    // sees the lanes as int16 pairs 0xF000 / 0xFFFF)
    set_mask_norm();
    set_vector_mask(-1, -1);
    vector_dup(
        reinterpret_cast<__ubuf__ int32_t*>(s.mask), static_cast<int32_t>(0xFFFFF000u),
        static_cast<uint8_t>(HpExactChunk(capVecs)), 1, 1, 8, 8);
    // Write the 64-bit cmpMask address into addrBuf once for this scratch layout
    // (addrBuf is never overwritten), avoiding per-HpSelect V<->S syncs.
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    *(reinterpret_cast<__ubuf__ uint64_t*>(s.addrBuf)) = static_cast<uint64_t>(reinterpret_cast<int64_t>(s.cmpMask));
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
}

PTO_INTERNAL void HpScratchInitV(HpScratchA2A3& s, __ubuf__ float* tmp, unsigned capVecs)
{
    unsigned v = 64 * capVecs;
    s.div = tmp;
    s.bTmp = tmp + v;
    s.k = tmp + 2 * v;
    s.cmpMask = reinterpret_cast<__ubuf__ uint8_t*>(tmp + 3 * v);
    s.addrBuf = reinterpret_cast<__ubuf__ uint32_t*>(tmp + 3 * v + HpScratchMaskFloats(capVecs));
    s.state = reinterpret_cast<__ubuf__ float*>(s.addrBuf + BIT_TO_BYTE);
    s.comp = s.state + (capVecs == 1 ? 64 : 0);
    HpScratchInitWindow(s, capVecs);
}

// set_cmpmask dereferences the 64-bit address stored once in s.addrBuf by
// HpScratchInitWindow; the caller already produced s.cmpMask.
PTO_INTERNAL void HpSetCmpMask(const HpScratchA2A3& s)
{
    set_cmpmask(s.addrBuf);
    pipe_barrier(PIPE_V);
}

// dst = mask ? a : b over `rep` repeats (`lanes` active lanes) using the
// packed mask currently in s.cmpMask.
PTO_INTERNAL void HpSelect(
    __ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* b, const HpScratchA2A3& s, unsigned rep, unsigned lanes)
{
    HpSetCmpMask(s);
    set_mask_count();
    set_vector_mask(0, lanes);
    vsel(dst, a, b, rep, 1, 1, 1, 8, 8, 8, 2);
    pipe_barrier(PIPE_V);
}

// Scalar helpers without libm (device side): bit-level inf/nan tests.
PTO_INTERNAL bool HpScalarIsInf(float v)
{
    uint32_t bits = *reinterpret_cast<uint32_t*>(&v);
    return (bits & 0x7FFFFFFFu) == 0x7F800000u;
}

PTO_INTERNAL float HpInf()
{
    uint32_t bits = 0x7F800000u;
    return *reinterpret_cast<float*>(&bits);
}

PTO_INTERNAL float HpNan()
{
    uint32_t bits = 0x7FC00000u;
    return *reinterpret_cast<float*>(&bits);
}

// k = roundToInt(k) as float in a single vector op (f32 -> f32 floor/trunc).
template <bool isFmod>
PTO_INTERNAL void HpRoundToInt(__ubuf__ float* k, unsigned rep)
{
    if constexpr (isFmod) {
        vconv_f322f32z(k, k, rep, 1, 1, 8, 8);
    } else {
        vconv_f322f32f(k, k, rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

// Compute the starting rung (1..11) for a tile/vector with max |x| <= maxAbsX
// and min |y| >= minAbsY. Any rung i >= 2 with b_i = minAbsY * 2^(24*(i-1))
// satisfying b_i == inf or maxAbsX < 0.5 * b_i has |x|/b_i < 0.5 on every lane,
// so floor(RN(|x|/b_i)) == 0 and the rung is an exact no-op.
PTO_INTERNAL int32_t HpComputeStartRung(float maxAbsX, float minAbsY)
{
    if (!(minAbsY > 0.0f)) {
        return FMOD_ITERATION_NUM_MAX_A2A3;
    }
    if (HpScalarIsInf(minAbsY)) {
        return 1;
    }
    int32_t start = 1;
    for (int32_t it = 2; it <= static_cast<int32_t>(FMOD_ITERATION_NUM_MAX_A2A3); ++it) {
        float b = minAbsY * FMOD_HP_SCALE1[it - 1];
        if (it > 6) {
            b = b * FMOD_HP_SCALE2[it - 1];
        }
        if (HpScalarIsInf(b)) {
            break;
        }
        // Only skip when maxAbsX is strictly below 0.5 * b (also false if maxAbsX is inf/NaN).
        if (!(maxAbsX < b * 0.5f)) {
            start = it;
        } else {
            break;
        }
    }
    return start;
}

// 12/12 split of a divisor vector by bit mask: dH keeps the top 12 significant
// bits (the leading 1 and mantissa bits 22..12), dL = d - dH is exact and holds
// the remaining 12, so dH + dL == d exactly. vand sees the lanes as int16 pairs,
// hence the 0xFFFFF000 pattern of s.mask. Stale lanes beyond a tail's count are
// split too; they never reach dst.
PTO_INTERNAL void HpSplit12(__ubuf__ float* dH, __ubuf__ float* dL, __ubuf__ float* d, HpScratchA2A3& s, unsigned rep)
{
    set_mask_norm();
    set_vector_mask(-1, -1);
    vand(
        reinterpret_cast<__ubuf__ uint16_t*>(dH), reinterpret_cast<__ubuf__ uint16_t*>(d),
        reinterpret_cast<__ubuf__ uint16_t*>(s.mask), static_cast<uint8_t>(rep), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(dL, d, dH, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// Exact `state -= k * d * scale` for one peel rung: a single rounding, and
// none at all whenever the remainder is representable (it always is here).
// Dekker's error-free product. d is the unscaled divisor with its 12/12 split
// dH + dL, scale the rung's power of two (1 for the final rung), k the integer
// digit with |k| < 2^24. Every partial product holds at most 24 bits:
//   kH*dH, kH*dL, kL*dH, kL*dL  with  k = kH + kL  (kH = top 12 bits of k)
// and with p = RN(k*d), clamped to FLT_MAX/scale, the product error e = k*d - p
// comes out exact as ((kH*dH - p) + kH*dL + kL*dH) + kL*dL. Then state - p*scale
// is exact by Sterbenz and subtracting e*scale rounds once. Proof and conditions
// in docs/en/isa/TREMS.md appendix A. Needs s.comp: four vectors per batched
// vector, plus d/dH/dL outside them (window slots 4..6).
PTO_INTERNAL void HpExactSub(
    __ubuf__ float* state, __ubuf__ float* k, __ubuf__ float* d, __ubuf__ float* dH, __ubuf__ float* dL, float scale,
    HpScratchA2A3& s, unsigned rep)
{
    unsigned v = rep * REPEAT_BYTE / sizeof(float);
    // c0 kH -> A -> e | c1 kL -> D | c2 p -> p*scale | c3 C = kL*dH;
    // B = kH*dL takes k's place once the split is done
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
    vmul(p, k, d, rep, 1, 1, 1, 8, 8, 8); // p = RN(k*d)
    pipe_barrier(PIPE_V);
    // Stage 2: kL = k - kH and clamp p to FLT_MAX/scale (disjoint kL, p)
    float pMax = FMOD_HP_MAXVALUE / scale;
    vsub(kL, k, kH, rep, 1, 1, 1, 8, 8, 8);
    vmins(p, p, pMax, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 3: B = kH*dL (into k) and C = kL*dH (into c)
    vmul(k, kH, dL, rep, 1, 1, 1, 8, 8, 8);
    vmul(c, kL, dH, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 4: A = kH*dH (into kH) and D = kL*dL (into kL)
    vmul(kH, kH, dH, rep, 1, 1, 1, 8, 8, 8);
    vmul(kL, kL, dL, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 5: A - p
    vsub(kH, kH, p, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 6: + B, and in parallel scale p (p no longer read by e)
    vadd(kH, kH, k, rep, 1, 1, 1, 8, 8, 8);
    if (scale != 1.0f) {
        vmuls(p, p, scale, rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    // Stage 7: + C, and in parallel state -= p*scale (exact by Sterbenz)
    vadd(kH, kH, c, rep, 1, 1, 1, 8, 8, 8);
    vsub(state, state, p, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    // Stage 8: + D -> e = k*d - p, exact
    vadd(kH, kH, kL, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (scale != 1.0f) {
        vmuls(kH, kH, scale, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsub(state, state, kH, rep, 1, 1, 1, 8, 8, 8); // - e*scale: exact
    pipe_barrier(PIPE_V);
}

// ---- TREM (vector divisor) variants ----
// Same digit-peeling iteration, but the divisor comes from a |src1| row
// buffer and the subnormal regime is decided per element (A5 semantics:
// masked 2^24 lift of divisor and state where |div| <= min normal). The k
// region is free before the quotient, so it backs the lift temporaries.

// One SolveScale iteration over `rep` batched vectors with a vector divisor.
// `div` holds |src1| for the same lanes; state is updated in place. dH/dL is
// scratch for the divisor split of this rung (64*rep floats each; the
// per-vector path passes its hoisted split of div, which rung 1 overwrites).
template <bool isFmod, int32_t iterationNum>
PTO_INTERNAL void HpSolveScaleV(
    __ubuf__ float* state, __ubuf__ float* div, __ubuf__ float* dH, __ubuf__ float* dL, HpScratchA2A3& s, unsigned rep)
{
    // plain locals: the bisheng variadic intrinsic checker rejects
    // constexpr-qualified scalar operands
    float maxValue = FMOD_HP_MAXVALUE;
    float subNormal = FMOD_HP_SUBNORMAL;
    float zeroV = 0.0f;
    float scale1 = FMOD_HP_SCALE1[iterationNum - 1];
    float scale2 = FMOD_HP_SCALE2[iterationNum - 1];
    unsigned lanes = rep * REPEAT_BYTE / sizeof(float);

    if constexpr (iterationNum == 1) {
        // per-element subnormal-divisor regime: lift divisor and state by
        // 2^24 only where |div| <= min normal (the post pass rescales those
        // lanes by 2^-24)
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_le(s.cmpMask, div, subNormal, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmuls(s.k, div, scale1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(s.bTmp, s.k, div, s, rep, lanes); // bTmp = sub ? div*2^24 : div
        vmuls(s.k, state, scale1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(state, s.k, state, s, rep, lanes); // state = sub ? state*2^24 : state
    } else {
        vmuls(s.bTmp, div, scale1, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if constexpr (iterationNum > 6) {
            vmuls(s.bTmp, s.bTmp, scale2, rep, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    vdiv(s.k, state, s.bTmp, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    HpRoundToInt<isFmod>(s.k, rep);

    if constexpr (iterationNum <= FMOD_HP_EXACT_RUNGS_A2A3) {
        // state -= k * div * scale, exact. The split divisor never feeds a
        // product with bTmp = inf (k is 0 there): the products use div.
        if constexpr (iterationNum == 1) {
            // the effective divisor is bTmp (lifted per lane)
            HpSplit12(dH, dL, s.bTmp, s, rep);
            HpExactSub(state, s.k, s.bTmp, dH, dL, 1.0f, s, rep);
        } else {
            HpExactSub(state, s.k, div, dH, dL, scale1, s, rep);
        }
    } else {
        // not necessary to check for inf in the final iteration
        vmins(s.bTmp, s.bTmp, maxValue, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        // state -= k * bTmp (positive k; see HpSolveScaleS)
        vmul(s.k, s.k, s.bTmp, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsub(state, state, s.k, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    if constexpr (iterationNum == 1) {
        // r = r + (r < 0) * bTmp, reusing the k region (quotient dead)
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(s.cmpMask, state, 0.0f, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vector_dup(s.k, zeroV, rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        HpSelect(s.k, s.bTmp, s.k, s, rep, lanes);
        vadd(state, state, s.k, rep, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

// Full iteration chain startRung -> 1 on one state buffer (per-vector TREM path).
template <bool isFmod, int32_t iterationNum>
PTO_INTERNAL void HpSolveScaleSeqV(
    __ubuf__ float* state, __ubuf__ float* div, __ubuf__ float* dH, __ubuf__ float* dL, HpScratchA2A3& s, unsigned rep,
    int32_t startRung)
{
    if (iterationNum <= startRung) {
        HpSolveScaleV<isFmod, iterationNum>(state, div, dH, dL, s, rep);
    }
    if constexpr (iterationNum > 1) {
        HpSolveScaleSeqV<isFmod, iterationNum - 1>(state, div, dH, dL, s, rep, startRung);
    }
}

// Postprocessing with a vector divisor (TREM), mirroring a5
// TFmodRemHPPost<false>: sign restore, subnormal rescale, exception fixups,
// sign correction. Precondition: src1 is nonzero and not NaN.
PTO_INTERNAL void HpPostV(
    __ubuf__ float* state, __ubuf__ float* src0, __ubuf__ float* src1, HpScratchA2A3& s, unsigned rep)
{
    float subNormal = FMOD_HP_SUBNORMAL;
    float postScale = FMOD_HP_POST_SCALE;
    unsigned lanes = rep * REPEAT_BYTE / sizeof(float);

    // sign restore: state = (src0 < 0) ? -state : state
    set_mask_norm();
    set_vector_mask(-1, -1);
    vcmpvs_lt(s.cmpMask, src0, 0.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(s.k, state, -1.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(state, s.k, state, s, rep, lanes);

    // per-element subnormal rescale: state *= 2^-24 where |src1| <= min normal
    set_mask_norm();
    set_vector_mask(-1, -1);
    vabs(s.k, src1, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_le(s.cmpMask, s.k, subNormal, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(s.k, state, postScale, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(state, s.k, state, s, rep, lanes);

    // exception: src0 = +-0 (divisor in-domain) -> src0
    set_mask_norm();
    set_vector_mask(-1, -1);
    vcmpvs_eq(s.cmpMask, src0, 0.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(state, src0, state, s, rep, lanes);

    // remainder sign correction: if state and src1 have opposite signs, state += src1.
    // The probe is state * sign(src1), built from the sign of src1 by a compare and a
    // select. The former probe state * src1 underflows to zero for a small remainder
    // and a small divisor and the correction was then skipped, so the lane kept the
    // sign of x (issue #968). A zero state gives a zero probe: no correction.
    set_mask_norm();
    set_vector_mask(-1, -1);
    vmuls(s.k, state, -1.0f, rep, 1, 1, 8, 8);
    vcmpvs_lt(s.cmpMask, src1, 0.0f, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(s.bTmp, s.k, state, s, rep, lanes); // probe operand: sign(src1) * state
    set_mask_norm();
    set_vector_mask(-1, -1);
    vcmpvs_lt(s.cmpMask, s.bTmp, 0.0f, rep, 1, 1, 8, 8);
    vadd(s.k, state, src1, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(state, s.k, state, s, rep, lanes);
    // inf-divisor lanes -> floored semantics: same-sign x -> x, opposite
    // sign -> x + y. The candidate lives in s.div: 64C-wide and dead in the
    // post pass (s.comp only holds the exact-step window of min(C, chunk)
    // vectors). See appendix.
    set_mask_norm();
    set_vector_mask(-1, -1);
    vmul(s.k, src0, src1, rep, 1, 1, 1, 8, 8, 8);
    vadd(s.div, src0, src1, rep, 1, 1, 1, 8, 8, 8); // candidate x + y
    pipe_barrier(PIPE_V);
    vcmpvs_lt(s.cmpMask, s.k, 0.0f, rep, 1, 1, 8, 8); // opposite-sign lanes
    pipe_barrier(PIPE_V);
    HpSelect(s.bTmp, s.div, src0, s, rep, lanes); // selA = opp ? x+y : x
    set_mask_norm();
    set_vector_mask(-1, -1);
    vabs(s.k, src1, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(s.cmpMask, s.k, HpInf(), rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(state, s.bTmp, state, s, rep, lanes); // inf-div ? selA : state
    // exception: any +-inf dividend -> NaN (must run after the inf-divisor select)
    set_mask_norm();
    set_vector_mask(-1, -1);
    vabs(s.k, src0, rep, 1, 1, 8, 8);
    vector_dup(s.bTmp, HpNan(), rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(s.cmpMask, s.k, HpInf(), rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    HpSelect(state, s.bTmp, state, s, rep, lanes);
    set_mask_norm();
    set_vector_mask(-1, -1);
}

// ---- Staged loop inversion (issue #2) ----
// One SolveScale iteration per pass over all full vectors of a row (state
// staged in dst), each op batched into single repeat instructions; the
// per-vector path pays one instruction + pipe drain per 64 elements. The
// per-op pipe_barrier subsumes the A5 mem_bar(VST_VLD) between passes.
#ifndef TREM_HP_STAGED_MIN_VECS
#define TREM_HP_STAGED_MIN_VECS 48
#endif
constexpr uint32_t TREM_HP_STAGED_MIN_VECS_A2A3 = TREM_HP_STAGED_MIN_VECS;

template <typename T>
PTO_INTERNAL bool TRemHpStagedDisjointA2A3(const __ubuf__ T* a, uint32_t aElems, const __ubuf__ T* b, uint32_t bElems)
{
    return a + aElems <= b || b + bElems <= a;
}

// ---- TREM (vector divisor) drivers ----
// Same eligibility and loop inversion as the TREMS drivers; the divisor row
// is reloaded (vabs) from the original src1 each pass because a scaled
// divisor must not feed the next pass.

template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1>
PTO_INTERNAL bool TRemVStagedEligibleA2A3(
    const __ubuf__ float* dst, const __ubuf__ float* src0, const __ubuf__ float* src1, uint32_t validRows,
    uint32_t validCols)
{
    constexpr uint32_t elemsPerRepeat = REPEAT_BYTE / sizeof(float);
    if (validRows * (validCols / elemsPerRepeat) < TREM_HP_STAGED_MIN_VECS_A2A3) {
        return false;
    }
    return TRemHpStagedDisjointA2A3<float>(
               dst, TileDataDst::Rows * TileDataDst::Cols, src0, TileDataSrc0::Rows * TileDataSrc0::Cols) &&
           TRemHpStagedDisjointA2A3<float>(
               dst, TileDataDst::Rows * TileDataDst::Cols, src1, TileDataSrc1::Rows * TileDataSrc1::Cols);
}

// One 64-lane vector through active iterations + post (tails and fallback).
template <bool isFmod, unsigned dstRowStride, unsigned src0RowStride, unsigned src1RowStride>
PTO_INTERNAL void TRemVHpVector(
    __ubuf__ float* dstVec, __ubuf__ float* src0Vec, __ubuf__ float* src1Vec, HpScratchA2A3& s, unsigned count)
{
    set_mask_count();
    set_vector_mask(0, count);
    vabs(s.state, src0Vec, 1, 1, 1, 8, 8);
    vabs(s.div, src1Vec, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    // Reduce max(|x|) and min(|y|) over the active lanes to skip dead upper rungs.
    vcmax(s.k, s.state, 1, 1, 1, 8, ONLY_VALUE);
    vcmin(s.bTmp, s.div, 1, 1, 1, 8, ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float maxAbsX = s.k[0];
    float minAbsY = s.bTmp[0];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int32_t startRung = HpComputeStartRung(maxAbsX, minAbsY);

    if (startRung >= 2) {
        // divisor split hoisted out of rungs 6..2 (rung 1 splits its lifted divisor)
        HpSplit12(s.dH, s.dL, s.div, s, 1);
    }

    HpSolveScaleSeqV<isFmod, FMOD_ITERATION_NUM_MAX_A2A3>(s.state, s.div, s.dH, s.dL, s, 1, startRung);
    HpPostV(s.state, src0Vec, src1Vec, s, 1);

    set_mask_count();
    set_vector_mask(0, count);
    vadds(dstVec, s.state, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

// Per-vector TREM path over every full vector and tail of the tile.
template <bool isFmod, unsigned dstRowStride, unsigned src0RowStride, unsigned src1RowStride>
PTO_INTERNAL void TRemVHpRegister(
    __ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1, __ubuf__ float* tmp, unsigned validRows,
    unsigned validCols)
{
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(float);
    unsigned fullPerRow = validCols / elementsPerRepeat;
    unsigned tailCount = validCols - fullPerRow * elementsPerRepeat;

    HpScratchA2A3 s;
    HpScratchInitV(s, tmp, 1);

    for (unsigned row = 0; row < validRows; ++row) {
        __ubuf__ float* dstRow = dst + row * dstRowStride;
        __ubuf__ float* s0Row = src0 + row * src0RowStride;
        __ubuf__ float* s1Row = src1 + row * src1RowStride;
        for (unsigned j = 0; j < fullPerRow; ++j) {
            TRemVHpVector<isFmod, dstRowStride, src0RowStride, src1RowStride>(
                dstRow + j * elementsPerRepeat, s0Row + j * elementsPerRepeat, s1Row + j * elementsPerRepeat, s,
                elementsPerRepeat);
        }
        if (tailCount > 0) {
            TRemVHpVector<isFmod, dstRowStride, src0RowStride, src1RowStride>(
                dstRow + fullPerRow * elementsPerRepeat, s0Row + fullPerRow * elementsPerRepeat,
                s1Row + fullPerRow * elementsPerRepeat, s, tailCount);
        }
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
}

// Plain upper rungs (11..7) over all rows (only executed if startRung >= 7).
template <bool isFmod, int32_t iterationNum, unsigned dstRowStride, unsigned src1RowStride>
PTO_INTERNAL void TRemVStagePlainSeqV(
    __ubuf__ float* dst, __ubuf__ float* src1, HpScratchA2A3& s, unsigned validRows, unsigned fullPerRow,
    int32_t startRung)
{
    if (iterationNum <= startRung) {
        set_mask_norm();
        set_vector_mask(-1, -1);
        for (unsigned row = 0; row < validRows; ++row) {
            vabs(s.div, src1 + row * src1RowStride, fullPerRow, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            HpSolveScaleV<isFmod, iterationNum>(dst + row * dstRowStride, s.div, nullptr, nullptr, s, fullPerRow);
        }
    }
    if constexpr (iterationNum > FMOD_HP_EXACT_RUNGS_A2A3 + 1) {
        TRemVStagePlainSeqV<isFmod, iterationNum - 1, dstRowStride, src1RowStride>(
            dst, src1, s, validRows, fullPerRow, startRung);
    }
}

template <bool isFmod, unsigned dstRowStride, unsigned src0RowStride, unsigned src1RowStride>
PTO_INTERNAL void TRemVStagedA2A3(
    __ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1, __ubuf__ float* tmp, unsigned validRows,
    unsigned validCols)
{
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(float);
    unsigned fullPerRow = validCols / elementsPerRepeat;
    unsigned tailCount = validCols - fullPerRow * elementsPerRepeat;

    // repeatTimes is 8-bit: one row-batch instruction covers at most 255
    // full vectors (see docs/en/isa/TREMS.md for the resulting tiling caps)
    PTO_ASSERT(fullPerRow <= 255, "TREM HP staged: validCols exceeds 255 full vectors per row; split the tile.");

    HpScratchA2A3 s;
    HpScratchInitV(s, tmp, fullPerRow);

    // Seed dst = |src0| and simultaneously fold max(|src0|) and min(|src1|) into 64-float accumulators.
    set_mask_norm();
    set_vector_mask(-1, -1);
    __ubuf__ float* accMax = s.bTmp;
    __ubuf__ float* accMin = s.k;
    vector_dup(accMax, 0.0f, 1, 1, 1, 8, 8);
    vector_dup(accMin, HpInf(), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (unsigned row = 0; row < validRows; ++row) {
        __ubuf__ float* dstRow = dst + row * dstRowStride;
        vabs(dstRow, src0 + row * src0RowStride, fullPerRow, 1, 1, 8, 8);
        vabs(s.div, src1 + row * src1RowStride, fullPerRow, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(accMax, accMax, dstRow, fullPerRow, 1, 1, 1, 0, 0, 8);
        vmin(accMin, accMin, s.div, fullPerRow, 1, 1, 1, 0, 0, 8);
        pipe_barrier(PIPE_V);
    }
    vcmax(accMax, accMax, 1, 1, 1, 8, ONLY_VALUE);
    vcmin(accMin, accMin, 1, 1, 1, 8, ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float maxAbsX = accMax[0];
    float minAbsY = accMin[0];
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    int32_t startRung = HpComputeStartRung(maxAbsX, minAbsY);

    if (startRung > FMOD_HP_EXACT_RUNGS_A2A3) {
        TRemVStagePlainSeqV<isFmod, FMOD_ITERATION_NUM_MAX_A2A3, dstRowStride, src1RowStride>(
            dst, src1, s, validRows, fullPerRow, startRung);
    }

    // Exact rungs (min(startRung, 6) -> 1): loop-inverted so vabs(|src1|) runs ONCE per row
    // and HpSplit12 runs ONCE per chunk across rungs 6..2.
    int32_t exactStart = startRung < FMOD_HP_EXACT_RUNGS_A2A3 ? startRung : FMOD_HP_EXACT_RUNGS_A2A3;
    for (unsigned row = 0; row < validRows; ++row) {
        set_mask_norm();
        set_vector_mask(-1, -1);
        vabs(s.div, src1 + row * src1RowStride, fullPerRow, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        for (unsigned j = 0; j < fullPerRow; j += TREM_HP_FUSED_CHUNK_A2A3) {
            unsigned rep = fullPerRow - j;
            if (rep > TREM_HP_FUSED_CHUNK_A2A3) {
                rep = TREM_HP_FUSED_CHUNK_A2A3;
            }
            set_mask_norm();
            set_vector_mask(-1, -1);
            __ubuf__ float* div = s.div + j * elementsPerRepeat;
            __ubuf__ float* stateChunk = dst + row * dstRowStride + j * elementsPerRepeat;
            __ubuf__ float* dH = s.comp + 5 * 64 * rep;
            __ubuf__ float* dL = s.comp + 6 * 64 * rep;
            if (exactStart >= 2) {
                HpSplit12(dH, dL, div, s, rep);
            }
            HpSolveScaleSeqV<isFmod, FMOD_HP_EXACT_RUNGS_A2A3>(stateChunk, div, dH, dL, s, rep, exactStart);
        }
    }

    // postprocessing pass
    for (unsigned row = 0; row < validRows; ++row) {
        HpPostV(dst + row * dstRowStride, src0 + row * src0RowStride, src1 + row * src1RowStride, s, fullPerRow);
    }

    if (tailCount > 0) {
        // per-vector tails reuse the same tmp tile through the cap-1 layout
        HpScratchA2A3 s1;
        HpScratchInitV(s1, tmp, 1);
        for (unsigned row = 0; row < validRows; ++row) {
            TRemVHpVector<isFmod, dstRowStride, src0RowStride, src1RowStride>(
                dst + row * dstRowStride + fullPerRow * elementsPerRepeat,
                src0 + row * src0RowStride + fullPerRow * elementsPerRepeat,
                src1 + row * src1RowStride + fullPerRow * elementsPerRepeat, s1, tailCount);
        }
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
}

// Formula: remainder(a, b) = a - floor(a/b) * b
// Note: For fp32, after computing remainder, we check if result * divider < 0.
//       If signs differ, we add divider to result to ensure the result has the same sign as divider.
template <typename T, unsigned dstRowStride>
struct RemOp {
    PTO_INTERNAL static void RemF32Instr(
        __ubuf__ float* dst, __ubuf__ float* src0, __ubuf__ float* src1, __ubuf__ float* tmp, unsigned repeatTimes,
        unsigned validCols)
    {
        set_mask_count();
        set_vector_mask(0, validCols);
        vdiv(tmp, src0, src1, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vconv_f322f32f(tmp, tmp, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // keep q*y and r in tmp: dst may alias src0, so dst must not be
        // written before src0's last read below (src1 never aliases dst)
        vmul(tmp, tmp, src1, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vsub(tmp, src0, tmp, 1, 1, 1, 1, 8, 8, 8); // r in tmp
        pipe_barrier(PIPE_V);
        vmul(dst, tmp, src1, 1, 1, 1, 1, 8, 8, 8); // sign probe r*y into dst
        pipe_barrier(PIPE_V);

        // vcmpvs_lt must run in norm mask mode with explicit repeatTimes: unlike
        // arithmetic ops, the compare op does not auto-extend a single repeat to
        // the whole count (CANN CompareScalarCompute passes ceil(count*sizeof(T)/256)
        // repeats), so repeat=1 would only emit the first 64 bits of the packed
        // mask and leave stale UB in the rest.
        __ubuf__ uint8_t* cmpMask = reinterpret_cast<__ubuf__ uint8_t*>(tmp + dstRowStride);
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(cmpMask, dst, 0.0f, repeatTimes, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0, validCols);

        vadd(dst, tmp, src1, 1, 1, 1, 1, 8, 8, 8); // candidate r + y into dst
        pipe_barrier(PIPE_V);

        // VSEL reads the packed bitmask via 64-bit address indirection: dup of
        // the 32-bit address puts garbage in the high half, so store the true
        // 64-bit address with a scalar UB store (flags around it). cmpMask
        // occupies dstRowStride..dstRowStride+maskFloats; addrBuf follows, 32B-aligned.
        unsigned maskBytes = CeilDivision(dstRowStride, BIT_TO_BYTE);
        unsigned maskFloats = CeilDivision(maskBytes, BLOCK_BYTE_SIZE) * BIT_TO_BYTE;
        __ubuf__ uint32_t* addrBuf = reinterpret_cast<__ubuf__ uint32_t*>(tmp + dstRowStride + maskFloats);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        *(reinterpret_cast<__ubuf__ uint64_t*>(addrBuf)) = static_cast<uint64_t>(reinterpret_cast<int64_t>(cmpMask));
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_cmpmask(addrBuf);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, validCols);
        vsel(dst, dst, tmp, 1, 1, 1, 1, 8, 8, 8, 2); // pick dst (r + y) where the mask bit is set
        pipe_barrier(PIPE_V);
    }

    // INT32 remainder in a strictly read-only-src form: the float-domain
    // dividend (row [0,R)), divisor (row [R,2R), reused by the epilogue probe)
    // and the quotient/rint chain (row [2R,3R)) all live in tmp. Neither src
    // tile is ever written; dst receives rint(a) as src0's last read
    // completes. tmp contract: 3*dstRowStride + maskF + 8 floats.
    PTO_INTERNAL static void RemInt32Instr(
        __ubuf__ int32_t* dst, __ubuf__ int32_t* src0, __ubuf__ int32_t* src1, __ubuf__ int32_t* tmp,
        unsigned repeatTimes, unsigned validCols)
    {
        __ubuf__ float* dst_f = reinterpret_cast<__ubuf__ float*>(dst);
        __ubuf__ float* rowA_f = reinterpret_cast<__ubuf__ float*>(tmp);
        __ubuf__ float* rowY_f = rowA_f + dstRowStride;
        __ubuf__ float* rowQ_f = rowY_f + dstRowStride;
        __ubuf__ int32_t* rowA_i = reinterpret_cast<__ubuf__ int32_t*>(rowA_f);
        __ubuf__ int32_t* rowQ_i = reinterpret_cast<__ubuf__ int32_t*>(rowQ_f);

        set_mask_count();
        set_vector_mask(0, validCols);

        vconv_s322f32(rowA_f, src0, 1, 1, 1, 8, 8); // rowA = float(a); src0 untouched
        vconv_s322f32(rowY_f, src1, 1, 1, 1, 8, 8); // rowY = float(y); src1 untouched
        pipe_barrier(PIPE_V);

        vconv_f322s32r(dst, rowA_f, 1, 1, 1, 8, 8); // dst = rint(a) (src0's last read above)
        pipe_barrier(PIPE_V);

        vdiv(rowQ_f, rowA_f, rowY_f, 1, 1, 1, 1, 8, 8, 8); // rowQ = q_f
        pipe_barrier(PIPE_V);
        vconv_f322s32f(rowQ_i, rowQ_f, 1, 1, 1, 8, 8); // floor quotient q (int)
        pipe_barrier(PIPE_V);
        vconv_f322s32r(rowA_i, rowY_f, 1, 1, 1, 8, 8); // y' = rint(y) int into rowA (a_f dead)
        pipe_barrier(PIPE_V);
        vmul(rowA_i, rowQ_i, rowA_i, 1, 1, 1, 1, 8, 8, 8); // rowA = q * y'
        pipe_barrier(PIPE_V);

        vsub(dst, dst, rowA_i, 1, 1, 1, 1, 8, 8, 8); // r = rint(a) - q*y'
        pipe_barrier(PIPE_V);

        vconv_s322f32(dst_f, dst, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(rowQ_f, dst_f, rowY_f, 1, 1, 1, 1, 8, 8, 8); // sign probe: r * float(y)
        pipe_barrier(PIPE_V);

        __ubuf__ uint8_t* cmpMask = reinterpret_cast<__ubuf__ uint8_t*>(rowQ_f + dstRowStride);
        set_mask_norm();
        set_vector_mask(-1, -1);
        vcmpvs_lt(cmpMask, rowQ_f, 0.0f, repeatTimes, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0, validCols);

        vadd(rowQ_f, dst_f, rowY_f, 1, 1, 1, 1, 8, 8, 8); // candidate r + y
        pipe_barrier(PIPE_V);

        unsigned maskByte = CeilDivision(dstRowStride, BIT_TO_BYTE); // shape
        unsigned maskFloat = CeilDivision(maskByte, BLOCK_BYTE_SIZE) * BIT_TO_BYTE;
        __ubuf__ uint32_t* addrBufs = reinterpret_cast<__ubuf__ uint32_t*>(rowQ_f + dstRowStride + maskFloat);
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        *(reinterpret_cast<__ubuf__ uint64_t*>(addrBufs)) = static_cast<uint64_t>(reinterpret_cast<int64_t>(cmpMask));
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_cmpmask(addrBufs);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, validCols);
        vsel(dst_f, rowQ_f, dst_f, 1, 1, 1, 1, 8, 8, 8, 2);
        pipe_barrier(PIPE_V);

        vconv_f322s32z(dst, dst_f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    PTO_INTERNAL static void RemInstr(
        __ubuf__ T* dst, __ubuf__ T* src0, __ubuf__ T* src1, __ubuf__ T* tmp, unsigned repeatTimes, unsigned validCols)
    {
        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, float32_t>) {
            RemF32Instr(dst, src0, src1, tmp, repeatTimes, validCols);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            RemInt32Instr(dst, src0, src1, tmp, repeatTimes, validCols);
        }
    }
};

template <
    auto PrecisionType, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp,
    unsigned elementsPerRepeat, unsigned blockSizeElem, unsigned dstRowStride, unsigned src0RowStride = dstRowStride,
    unsigned src1RowStride = dstRowStride>
__tf__ PTO_INTERNAL void TRem(
    typename TileDataDst::TileDType __out__ dst, typename TileDataSrc0::TileDType __in__ src0,
    typename TileDataSrc1::TileDType __in__ src1, typename TileDataTmp::TileDType __in__ tmp, unsigned validRows,
    unsigned validCols)
{
    using T = typename TileDataDst::DType;
    __ubuf__ T* dstPtr = (__ubuf__ T*)__cce_get_tile_ptr(dst);
    __ubuf__ T* src0Ptr = (__ubuf__ T*)__cce_get_tile_ptr(src0);
    __ubuf__ T* src1Ptr = (__ubuf__ T*)__cce_get_tile_ptr(src1);
    __ubuf__ T* tmpPtr = (__ubuf__ T*)__cce_get_tile_ptr(tmp);

    if constexpr (
        PrecisionType == RemAlgorithm::HIGH_PRECISION && (std::is_same_v<T, float> || std::is_same_v<T, float32_t>)) {
        // High precision remainder (issue #2): staged loop inversion when the
        // tile has enough full vectors and dst aliases neither input;
        // per-vector iterations otherwise (see the staged drivers above).
        if (TRemVStagedEligibleA2A3<TileDataDst, TileDataSrc0, TileDataSrc1>(
                reinterpret_cast<__ubuf__ float*>(dstPtr), reinterpret_cast<__ubuf__ float*>(src0Ptr),
                reinterpret_cast<__ubuf__ float*>(src1Ptr), validRows, validCols)) {
            TRemVStagedA2A3<false, dstRowStride, src0RowStride, src1RowStride>(
                reinterpret_cast<__ubuf__ float*>(dstPtr), reinterpret_cast<__ubuf__ float*>(src0Ptr),
                reinterpret_cast<__ubuf__ float*>(src1Ptr), reinterpret_cast<__ubuf__ float*>(tmpPtr), validRows,
                validCols);
        } else {
            TRemVHpRegister<false, dstRowStride, src0RowStride, src1RowStride>(
                reinterpret_cast<__ubuf__ float*>(dstPtr), reinterpret_cast<__ubuf__ float*>(src0Ptr),
                reinterpret_cast<__ubuf__ float*>(src1Ptr), reinterpret_cast<__ubuf__ float*>(tmpPtr), validRows,
                validCols);
        }
        set_mask_norm();
        set_vector_mask(-1, -1);
        return;
    }

    constexpr unsigned tmpRowStride = TileDataTmp::RowStride;
    uint16_t repeatTimes = CeilDivision(validCols, elementsPerRepeat);

    uint16_t rowLimit = static_cast<uint16_t>(validRows);
    for (uint16_t i = 0; i < rowLimit; i++) {
        __ubuf__ T* dstNext = dstPtr + i * dstRowStride;
        __ubuf__ T* s0Next = src0Ptr + i * src0RowStride;
        __ubuf__ T* s1Next = src1Ptr + i * src1RowStride;

        RemOp<T, dstRowStride>::RemInstr(dstNext, s0Next, s1Next, tmpPtr, repeatTimes, validCols);
        set_mask_norm();
        set_vector_mask(-1, -1);
    }
}

template <typename T, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename TileDataTmp>
PTO_INTERNAL void TRemCheck(
    const TileDataDst& dst, const TileDataSrc0& src0, const TileDataSrc1& src1, const TileDataTmp& tmp)
{
    static_assert(
        std::is_same_v<T, float> || std::is_same_v<T, float32_t> || std::is_same_v<T, int32_t>,
        "Fix: TREM supports only float and int32 element types.");
    static_assert(
        std::is_same_v<T, typename TileDataSrc0::DType> && std::is_same_v<T, typename TileDataSrc0::DType>,
        "Fix: TREM type of dst must be same with src0 and src1.");
    static_assert(
        TileDataDst::isRowMajor && TileDataSrc0::isRowMajor && TileDataSrc1::isRowMajor,
        "Fix: TREM support only row major layout.");
    unsigned validRows = dst.GetValidRow();
    unsigned validCols = dst.GetValidCol();
    PTO_ASSERT(
        src0.GetValidRow() == validRows && src0.GetValidCol() == validCols,
        "Fix: TREM input tile src0 valid shape mismatch with output tile dst shape.");
    PTO_ASSERT(
        src1.GetValidRow() == validRows && src1.GetValidCol() == validCols,
        "Fix: TREM input tile src1 valid shape mismatch with output tile dst shape.");
    // Single-row tmp layout: [0, dstRowStride) candidate, [dstRowStride, dstRowStride+maskFloats)
    // packed bitmask (32-byte aligned), then an 8-element (32-byte) address buffer.
    unsigned maskBytes = CeilDivision(TileDataDst::RowStride, BIT_TO_BYTE);
    unsigned maskFloats = CeilDivision(maskBytes, BLOCK_BYTE_SIZE) * BIT_TO_BYTE;
    // the int path keeps the float-domain dividend, divisor and quotient
    // chain in tmp (both src tiles are read-only), so it needs two rows more
    // than the float path
    unsigned tmpRequiredCols =
        (std::is_same_v<T, int32_t> ? 3 * TileDataDst::RowStride : TileDataDst::RowStride) + maskFloats + BIT_TO_BYTE;
    PTO_ASSERT(
        tmp.GetValidRow() >= 1 && tmp.GetValidCol() >= tmpRequiredCols,
        "Fix: TREM tmp tile must have at least 1 row and enough columns for candidate, mask and address buffer.");
}

template <
    auto PrecisionType = RemAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1,
    typename TileDataTmp>
PTO_INTERNAL void TREM_IMPL(TileDataDst& dst, TileDataSrc0& src0, TileDataSrc1& src1, TileDataTmp& tmp)
{
    using T = typename TileDataDst::DType;
    TRemCheck<T, TileDataDst, TileDataSrc0, TileDataSrc1, TileDataTmp>(dst, src0, src1, tmp);
    if constexpr (
        PrecisionType == RemAlgorithm::HIGH_PRECISION && (std::is_same_v<T, float> || std::is_same_v<T, float32_t>)) {
        // HP scratch contract (vector divisor, HpScratchRequiredColsV above),
        // sized for the staged capacity (full vectors per row, >= 1)
        constexpr unsigned elemsPerRepeatHp = REPEAT_BYTE / sizeof(float);
        unsigned capVecs = dst.GetValidCol() / elemsPerRepeatHp;
        PTO_ASSERT(
            tmp.GetValidRow() >= 1 && tmp.GetValidCol() >= HpScratchRequiredColsV(capVecs > 0 ? capVecs : 1),
            "TREM HP: tmp tile too small for the high precision scratch contract (see docs/en/isa/TREMS.md).");
    }
    constexpr unsigned blockSizeElem = BLOCK_BYTE_SIZE / sizeof(T);
    constexpr unsigned elementsPerRepeat = REPEAT_BYTE / sizeof(T);
    constexpr unsigned dstRowStride = TileDataDst::RowStride;
    constexpr unsigned src0RowStride = TileDataSrc0::RowStride;
    constexpr unsigned src1RowStride = TileDataSrc1::RowStride;
    TRem<
        PrecisionType, TileDataDst, TileDataSrc0, TileDataSrc1, TileDataTmp, elementsPerRepeat, blockSizeElem,
        dstRowStride, src0RowStride, src1RowStride>(
        dst.data(), src0.data(), src1.data(), tmp.data(), dst.GetValidRow(), dst.GetValidCol());
}
} // namespace pto
#endif
