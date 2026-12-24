/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef FLASH_MLA_BF16_AIC_H_
#define FLASH_MLA_BF16_AIC_H_

#include "flash_mla_common.h"
#include "flash_mla_cursor.h"
#include "flash_mla_profile.h"

namespace flash_mla_bf16 {

// MTE1<->M events protect L0A and L0B independently. FIX<->M
// accumulator credits use a different pipe pair and may reuse these IDs.
constexpr uint32_t L0_LEFT_EVENT = 2;
constexpr uint32_t L0_RIGHT_EVENT = 4;
constexpr uint32_t Q_JOB_EVENT_BASE = 6;
constexpr uint32_t Q_EXTRA_EVENT = 5;
static_assert(Q_EXTRA_EVENT < Q_JOB_EVENT_BASE);
static_assert(Q_JOB_EVENT_BASE + Q_PART_NUM <= 8);
constexpr uint32_t QK_ACC_EVENT = 2;
constexpr uint32_t PV_ACC_EVENT = 4;
constexpr uint32_t PV_FINAL_EVENT = 4;
// MTE1<->M operand events, FIX->M accumulator leases, and M->FIX
// final relays occupy independent event domains.
static_assert(L0_LEFT_EVENT + BUFFER_NUM <= L0_RIGHT_EVENT);
static_assert(L0_RIGHT_EVENT + L0_RIGHT_SLOT_NUM <= 8);
static_assert(QK_ACC_EVENT + BUFFER_NUM <= PV_ACC_EVENT);
static_assert(PV_ACC_EVENT + PV_FRAGMENTS <= 8);
static_assert(QK_ACC_EVENT + BUFFER_NUM <= PV_FINAL_EVENT);
static_assert(PV_FINAL_EVENT + PV_FRAGMENTS <= 8);

// Pair a producer event with its consumer wait on the selected pipe domain.
template <pipe_t Src, pipe_t Dst>
AICORE inline void localFence()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
AICORE inline void setLocalCredit(uint32_t id)
{
    set_flag(Src, Dst, static_cast<event_t>(id));
}

template <pipe_t Src, pipe_t Dst>
AICORE inline void waitLocalCredit(uint32_t id)
{
    wait_flag(Src, Dst, static_cast<event_t>(id));
}

// Seed credits once per physical block, including across empty logical jobs.
// Local ID0 remains reserved for the paired localFence helper.
AICORE inline void initAicPipeline()
{
    if constexpr (DAV_CUBE) {
        setLocalCredit<PIPE_MTE1, PIPE_MTE2>(Q_EXTRA_EVENT);
#pragma unroll
        for (uint32_t part = 0; part < Q_PART_NUM; ++part) {
            setLocalCredit<PIPE_MTE1, PIPE_MTE2>(Q_JOB_EVENT_BASE + part);
        }
        for (uint32_t slot = 0; slot < BUFFER_NUM; ++slot) {
            setLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + slot);
            setLocalCredit<PIPE_FIX, PIPE_M>(QK_ACC_EVENT + slot);
        }
#pragma unroll
        for (uint32_t fragment = 0; fragment < PV_FRAGMENTS; ++fragment) {
            setLocalCredit<PIPE_FIX, PIPE_M>(PV_ACC_EVENT + fragment);
        }
        for (uint32_t slot = 0; slot < L0_RIGHT_SLOT_NUM; ++slot) {
            setLocalCredit<PIPE_M, PIPE_MTE1>(L0_RIGHT_EVENT + slot);
        }
    }
}

// Collect the physical credits once after all assigned logical jobs finish.
AICORE inline void drainAicPipeline()
{
    if constexpr (DAV_CUBE) {
        waitLocalCredit<PIPE_MTE1, PIPE_MTE2>(Q_EXTRA_EVENT);
#pragma unroll
        for (uint32_t part = 0; part < Q_PART_NUM; ++part) {
            waitLocalCredit<PIPE_MTE1, PIPE_MTE2>(Q_JOB_EVENT_BASE + part);
        }
        for (uint32_t slot = 0; slot < BUFFER_NUM; ++slot) {
            waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + slot);
            waitLocalCredit<PIPE_FIX, PIPE_M>(QK_ACC_EVENT + slot);
        }
#pragma unroll
        for (uint32_t fragment = 0; fragment < PV_FRAGMENTS; ++fragment) {
            waitLocalCredit<PIPE_FIX, PIPE_M>(PV_ACC_EVENT + fragment);
        }
        for (uint32_t slot = 0; slot < L0_RIGHT_SLOT_NUM; ++slot) {
            waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_RIGHT_EVENT + slot);
        }
    }
}

// The lower half always uses the same L1 address. Alternate the upper half
// by job parity so a new job can prefetch it two stream positions ahead.
AICORE inline uint32_t qEvent(uint32_t part, uint32_t jobSlot)
{
    return part == 1 && jobSlot ? Q_EXTRA_EVENT : Q_JOB_EVENT_BASE + part;
}
AICORE inline uint32_t qBase(uint32_t part, uint32_t jobSlot)
{
    return part == 1 && jobSlot ? L1_Q_EXTRA : L1_Q + part * Q_HALF_BYTES;
}
template <uint32_t Part>
AICORE inline void loadQueryPart(__gm__ bfloat16_t* q, uint64_t row, uint32_t jobSlot)
{
    if constexpr (DAV_CUBE) {
        using GlobalQ = GlobalTensor<bfloat16_t, Shape<1, 1, 1, M, Q_PART_D>, pto::Stride<M * D, M * D, M * D, D, 1>>;
        MatQPart qTile;
        GlobalQ qGlobal(q + row * D + Part * Q_PART_D);
        TASSIGN(qTile, qBase(Part, jobSlot));
        waitLocalCredit<PIPE_MTE1, PIPE_MTE2>(qEvent(Part, jobSlot));
        TLOAD(qTile, qGlobal);
        setLocalCredit<PIPE_MTE2, PIPE_MTE1>(qEvent(Part, jobSlot));
        stampData<PIPE_MTE2, StampStage::Q_LOAD>(row / M, Part);
    }
}

// Finish each K64 token region across all feature slices before acquiring the
// next region. Cube can consume region0 while MTE3 is still filling region1.
AICORE inline void qk(
    KvPipes& kvPipes, KvKViews& kViews, uint32_t scoreSlot, uint32_t tile, bool last, bool hasPv, uint32_t jobSlot)
{
    if constexpr (DAV_CUBE) {
        using QLeft = TileLeft<bfloat16_t, M, QK_K>;
        using KRight = TileRight<bfloat16_t, QK_K, KV_REGION_TOKENS>;
        using RegionAcc = TileAcc<float, M, KV_REGION_TOKENS>;

        waitLocalCredit<PIPE_FIX, PIPE_M>(QK_ACC_EVENT + scoreSlot);
        // Relay the lease generation before arithmetic. Unit flags supply
        // per-unit readiness; FIX returns the lease after both AIV copies.
        setLocalCredit<PIPE_M, PIPE_FIX>(QK_ACC_EVENT + scoreSlot);
        static_assert(M * D * sizeof(bfloat16_t) == BUFFER_NUM * L0_AB_SLOT_STRIDE);
        static_assert(L0_AB_SLOT_STRIDE == 2 * M * QK_K * sizeof(bfloat16_t));
        static_assert(M * PV_K * sizeof(bfloat16_t) <= L0_AB_SLOT_STRIDE / 2);
#pragma unroll
        for (uint32_t region = 0; region < KV_REGIONS; ++region) {
            MatK& kTile = kViews.region[region];
            // The NZ score layout has a 64-row pitch for both views, so these
            // disjoint regions form the full-width score tile.
            RegionAcc score;
            TASSIGN(score, L0_QK + scoreSlot * L0_QK_SLOT_STRIDE + region * M * KV_REGION_TOKENS * sizeof(float));
#pragma unroll
            for (uint32_t k = 0; k < D; k += QK_K) {
                const uint32_t rightSlot = (k / QK_K) % L0_RIGHT_SLOT_NUM;
                MatQPart qTile;
                TASSIGN(qTile, qBase(k / Q_PART_D, jobSlot));
                QLeft left;
                KRight right;

                // First tiles initialize each Q slice before its K-side
                // waits, overlapping Q loading with incoming KV.
                TASSIGN(right, rightSlot * L0_RIGHT_SLOT_STRIDE);
                TASSIGN(left, k * M * sizeof(bfloat16_t));
                if (tile == 0 && region == 0) {
                    // A preceding PV already acquired both banks. Its P slices
                    // occupy only the second D128 slice, so wait there for the last reader.
                    if (k % Q_PART_D == 0) {
                        if (!hasPv) {
                            waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + k / Q_PART_D);
                        }
                        waitLocalCredit<PIPE_MTE2, PIPE_MTE1>(qEvent(k / Q_PART_D, jobSlot));
                    } else if (hasPv) {
                        waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + k / Q_PART_D);
                    }
                    TEXTRACT(left, qTile, 0, k % Q_PART_D);
                    if (last && k % Q_PART_D + QK_K == Q_PART_D) {
                        setLocalCredit<PIPE_MTE1, PIPE_MTE2>(qEvent(k / Q_PART_D, jobSlot));
                    }
                }
                // K owns an independent L0B slot. On subsequent tiles,
                // start its copy while PV may still be reading P in L0A.
                waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_RIGHT_EVENT + rightSlot);
                if (k == 0) {
                    // TPOP waits for both AIVs on MTE1 and binds this L1 view.
                    if (region == 0) {
                        TPOP<ManagedKv<0>, MatK, DATA_SPLIT>(kvPipes.get<0>(), kTile, 0);
                    } else {
                        TPOP<ManagedKv<1>, MatK, DATA_SPLIT>(kvPipes.get<1>(), kTile, 0);
                    }
                }
                TEXTRACT(right, kTile, k, 0);
                if (tile != 0 && region == 0 && k % Q_PART_D == P_FEATURE_OFFSET) {
                    waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + k / Q_PART_D);
                    // Q occupies [0,32) and [32,64) KiB in L0A. Only a
                    // preceding PV overwrites [16,24) and [48,56) KiB.
                    // Always consume the bank credit and release L1 on
                    // the final tile, even when Q is already resident.
                    if (hasPv) {
                        TileLeft<bfloat16_t, M, PV_K> restore;
                        TASSIGN(restore, k * M * sizeof(bfloat16_t));
                        TEXTRACT(restore, qTile, 0, k % Q_PART_D);
                    }
                    if (last) {
                        setLocalCredit<PIPE_MTE1, PIPE_MTE2>(qEvent(k / Q_PART_D, jobSlot));
                    }
                }
                setLocalCredit<PIPE_MTE1, PIPE_M>(L0_RIGHT_EVENT + rightSlot);
                stampData<PIPE_MTE1, StampStage::QK>(tile, region * (D / QK_K) + k / QK_K);
                // Operand readiness follows both K and Q extraction in MTE1,
                // so it also orders each retained Q slice before its MMAD.
                waitLocalCredit<PIPE_MTE1, PIPE_M>(L0_RIGHT_EVENT + rightSlot);
                if (k == 0) {
                    TMATMUL<AccPhase::Partial>(score, left, right);
                } else if (k + QK_K == D) {
                    TMATMUL_ACC<AccPhase::Final>(score, score, left, right);
                } else {
                    TMATMUL_ACC<AccPhase::Partial>(score, score, left, right);
                }
                setLocalCredit<PIPE_M, PIPE_MTE1>(L0_RIGHT_EVENT + rightSlot);
                if (region + 1 == KV_REGIONS && ((k + QK_K) * M * sizeof(bfloat16_t)) % L0_AB_SLOT_STRIDE == 0) {
                    // Return each half after its last regional read, so
                    // following PV may load P while QK uses the other half.
                    setLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + k * M * sizeof(bfloat16_t) / L0_AB_SLOT_STRIDE);
                }
            }
        }
        stampCompute<PIPE_M, StampStage::QK>(tile, KV_REGIONS * (D / QK_K) - 1);
    }
}

// Each copy clears only the complete 512-byte unit flags of its own AIV rows.
// The valid row count is local to that AIV and the NZ source pitch spans all M rows.
template <typename VecTile>
AICORE inline void exportFinalAccumulator(VecTile& dst, uint32_t srcAddress)
{
    static_assert(VecTile::Rows == AIV_M && AIV_M % 32 == 0);
    using AccHalf = TileAcc<float, M, VecTile::Cols, AIV_M>;
    AccHalf first;
    AccHalf second;
    TASSIGN(first, srcAddress);
    TASSIGN(second, srcAddress + AIV_M * ACC_C0_SIZE * sizeof(float));
    TMOV<STPhase::Final, VecTile, AccHalf, AccToVecMode::SingleModeVec0>(dst, first);
    TMOV<STPhase::Final, VecTile, AccHalf, AccToVecMode::SingleModeVec1>(dst, second);
}

// A required PV flush is submitted before score publication.
// QK computation can overlap that segment's FIXP transfer.
AICORE inline void exportQk(ScorePipe& scorePipe, uint32_t scoreSlot, uint32_t tile)
{
    if constexpr (DAV_CUBE) {
        waitLocalCredit<PIPE_M, PIPE_FIX>(QK_ACC_EVENT + scoreSlot);
        using ScoreAcc = TileAcc<float, M, N>;
        ScoreAcc score;
        TASSIGN(score, L0_QK + scoreSlot * L0_QK_SLOT_STRIDE);
        TPUSH<ScorePipe, ScoreAcc, DATA_SPLIT>(scorePipe, score);
        setLocalCredit<PIPE_FIX, PIPE_M>(QK_ACC_EVENT + scoreSlot);
        stampData<PIPE_FIX, StampStage::QK>(tile, KV_REGIONS * (D / QK_K) - 1);
    }
}

// One L0C segment spans any number of tiles sharing their row scaling bases.
// A threshold crossing exports the accumulated segment before the current PV starts.
// Mid-job exports use explicit M/FIX ownership. Unit flags span the whole job:
// first MMAD acquires them, last MMAD publishes them, final FIXP releases them.

AICORE inline bool receiveRescaleDecision(uint32_t slot)
{
    RescaleRequest request(nullptr, 0, rescaleSlotAddress(slot));
    RescaleReply reply(nullptr, rescaleSlotAddress(slot) + RESCALE_SSBUF_REPLY_OFFSET, 0);
    RescaleCtrl decision;
    TPOP<RescaleRequest, RescaleCtrl, CTRL_SPLIT>(request, decision);
    TPUSH<RescaleReply, RescaleCtrl, CTRL_SPLIT>(reply, decision);
    return decision.data() != 0;
}

// Each publication covers one 128-column L0C fragment and both AIV destinations.
template <bool Final>
AICORE inline void exportPvFragment(PvPipe& pvPipe, uint32_t fragment, uint32_t tile)
{
    VecPvFragment slot;
    TALLOC<PvPipe, VecPvFragment, DATA_SPLIT>(pvPipe, slot);
    const uint32_t address = L0_PV + fragment * L0_PV_SLOT_STRIDE;
    if constexpr (Final) {
        exportFinalAccumulator(slot, address);
    } else {
        using PvAcc = TileAcc<float, M, PV_N, M, PV_N>;
        PvAcc output;
        TASSIGN(output, address);
        TEXTRACT<VecPvFragment, PvAcc, PV_EXPORT>(slot, output, 0, 0);
    }
    TPUSH<PvPipe, VecPvFragment, DATA_SPLIT>(pvPipe, slot);
    setLocalCredit<PIPE_FIX, PIPE_M>(PV_ACC_EVENT + fragment);
    stampData<PIPE_FIX, StampStage::PV>(tile, fragment);
}

// Template steps resolve each PV operand slot and event ID at compile time.
template <uint32_t Col, uint32_t K, typename Output, typename PMatrix, typename VMatrix>
AICORE inline void pvMmad(
    ManagedP& probabilityPipe, KvPipes& kvPipes, CubeOutputPipes& outputPipes, VMatrix& vViews, Output& output,
    PMatrix& pTile, const PipelineWork& work, const PipelineWork& nextScore, bool& rescale)
{
    static_assert(Col < D && Col % PV_N == 0);
    static_assert(K < N && K % PV_K == 0);
    constexpr uint32_t fragment = Col / PV_N;
    using PLeft = TileLeft<bfloat16_t, M, PV_K>;
    using VRight = TileRight<bfloat16_t, PV_K, PV_N>;
    constexpr uint32_t rightSlot = ((Col / PV_N) * (N / PV_K) + K / PV_K) % L0_RIGHT_SLOT_NUM;
    // P is independent of the output-column fragment. Keep each
    // K region in one L0A bank while L0B continues to rotate.
    constexpr uint32_t leftSlot = K / PV_K;
    PLeft left;
    VRight right;
    TASSIGN(left, leftSlot * L0_AB_SLOT_STRIDE + M * P_FEATURE_OFFSET * sizeof(bfloat16_t));
    TASSIGN(right, rightSlot * L0_RIGHT_SLOT_STRIDE);
    // Submit both first PV operands before the S wait.
    // The operand pipelines continue while scalar reads the VF flag.
    waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_RIGHT_EVENT + rightSlot);
    TEXTRACT(right, vViews[K / PV_K], 0, Col);
    if constexpr (Col + PV_N == D) {
        // Each PV_K-token region can be replaced after its final
        // V read. TFREE posts the release on MTE1 behind that extract.
        TFREE<ManagedKv<K / PV_K>, DATA_SPLIT>(kvPipes.get<K / PV_K>());
    }
    setLocalCredit<PIPE_MTE1, PIPE_M>(L0_RIGHT_EVENT + rightSlot);
    if constexpr (Col == 0 && K == 0) {
        TPOP<ManagedP, MatP, DATA_SPLIT>(probabilityPipe, pTile, 0);
    }
    if constexpr (Col == 0) {
        waitLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + leftSlot);
        TEXTRACT(left, pTile, 0, K);
    }
    if constexpr (Col == 0 && K + PV_K == N) {
        // Remaining P reads use the retained L0A copy, so
        // the L1 slot can already be filled again.
        TFREE<ManagedP, DATA_SPLIT>(probabilityPipe);
    }
    if constexpr (Col == 0) {
        setLocalCredit<PIPE_MTE1, PIPE_M>(L0_LEFT_EVENT + leftSlot);
    }
    stampData<PIPE_MTE1, StampStage::PV>(work.tile, (Col / PV_N) * (N / PV_K) + K / PV_K);
    if constexpr (Col == 0 && K == 0) {
        // Predicate handoffs start at tile 1; tile 0 initializes the segment.
        if (work.tile != 0) {
            rescale = receiveRescaleDecision(work.slot());
        }
        if (rescale) {
            // The preceding iteration fenced this accumulated segment before
            // submitting its trailing QK.
#pragma unroll
            for (uint32_t part = 0; part < PV_FRAGMENTS; ++part) {
                exportPvFragment<false>(outputPipes.pv, part, work.tile);
            }
        }
        if (nextScore.hasKv()) {
            exportQk(outputPipes.score, nextScore.slot(), nextScore.tile);
        }
    }
    if constexpr (K == 0) {
        if (work.tile == 0 || rescale) {
            // Acquire the fragment before its forward relay; this also orders
            // reuse after the preceding job's final consumer.
            waitLocalCredit<PIPE_FIX, PIPE_M>(PV_ACC_EVENT + fragment);
        }
        if (work.last()) {
            // Relay before arithmetic; final unit readiness protects
            // each L0C unit while FIXP streams the last segment.
            setLocalCredit<PIPE_M, PIPE_FIX>(PV_FINAL_EVENT + fragment);
        }
    }
    waitLocalCredit<PIPE_MTE1, PIPE_M>(L0_RIGHT_EVENT + rightSlot);
    if constexpr (Col == 0) {
        waitLocalCredit<PIPE_MTE1, PIPE_M>(L0_LEFT_EVENT + leftSlot);
    }
    // Each fragment has two K regions. Only the first can start a new
    // segment, and only the second can complete the job.
    if constexpr (K == 0) {
        if (work.tile == 0) {
            TMATMUL<AccPhase::Partial>(output, left, right);
        } else if (rescale) {
            TMATMUL(output, left, right);
        } else {
            TMATMUL_ACC(output, output, left, right);
        }
    } else if (work.last()) {
        TMATMUL_ACC<AccPhase::Final>(output, output, left, right);
    } else {
        TMATMUL_ACC(output, output, left, right);
    }
    if constexpr (Col + PV_N == D) {
        setLocalCredit<PIPE_M, PIPE_MTE1>(L0_LEFT_EVENT + leftSlot);
    }
    setLocalCredit<PIPE_M, PIPE_MTE1>(L0_RIGHT_EVENT + rightSlot);
}

template <uint32_t Col, typename PMatrix, typename VMatrix>
AICORE inline void pvFragments(
    ManagedP& probabilityPipe, KvPipes& kvPipes, CubeOutputPipes& outputPipes, VMatrix& vViews, PMatrix& pTile,
    const PipelineWork& work, const PipelineWork& nextScore, bool& rescale)
{
    constexpr uint32_t fragment = Col / PV_N;
    TileAcc<float, M, PV_N, M, PV_N> output;
    TASSIGN(output, L0_PV + fragment * L0_PV_SLOT_STRIDE);
    pvMmad<Col, 0>(probabilityPipe, kvPipes, outputPipes, vViews, output, pTile, work, nextScore, rescale);
    pvMmad<Col, PV_K>(probabilityPipe, kvPipes, outputPipes, vViews, output, pTile, work, nextScore, rescale);
    stampCompute<PIPE_M, StampStage::PV>(work.tile, fragment);
    if (work.last()) {
        waitLocalCredit<PIPE_M, PIPE_FIX>(PV_FINAL_EVENT + fragment);
        exportPvFragment<true>(outputPipes.pv, fragment, work.tile);
    }
    if constexpr (Col + PV_N < D) {
        pvFragments<Col + PV_N>(probabilityPipe, kvPipes, outputPipes, vViews, pTile, work, nextScore, rescale);
    }
}

AICORE inline void pv(
    ManagedP& probabilityPipe, KvPipes& kvPipes, CubeOutputPipes& outputPipes, KvKViews& kViews,
    const PipelineWork& work, const PipelineWork& nextScore)
{
    if constexpr (DAV_CUBE) {
        MatP pTile;
        MatV vViews[KV_REGIONS];
        // K and V describe the same NZ bytes with transposed logical axes.
#pragma unroll
        for (uint32_t region = 0; region < KV_REGIONS; ++region) {
            TRESHAPE(vViews[region], kViews.region[region]);
        }
        bool rescale = false;
        pvFragments<0>(probabilityPipe, kvPipes, outputPipes, vViews, pTile, work, nextScore, rescale);
    }
}
} // namespace flash_mla_bf16
#endif // FLASH_MLA_BF16_AIC_H_
