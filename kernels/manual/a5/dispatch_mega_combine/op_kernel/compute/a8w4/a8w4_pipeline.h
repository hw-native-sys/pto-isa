/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include "kernel_operator.h"
#include <pto/pto-inst.hpp>
#include "common/layout/memory_layout.hpp"
#include "op_kernel/compute/a8w4/a8w4_weight_prologue.h"
#include "op_kernel/compute/a8w4/a8w4_device.h"
#include "op_kernel/compute/gmm_common.h"

#if defined(__DAV_CUBE__)
struct A8W4MmadTask {
    __gm__ float8_e4m3_t* a = nullptr;
    __gm__ float8_e8m0_t* scaleA = nullptr;
    __gm__ float8_e8m0_t* scaleB = nullptr; // starts at first physical N column
    __gm__ bfloat16_t* output = nullptr;    // compact/interleaved compute tile in GM
    uint32_t m = 0U;
    uint32_t n = 0U;
    uint32_t k = 0U;
    uint32_t aLeadingDim = 0U;
    uint32_t scaleALeadingDim = 0U;
    uint32_t scaleBLeadingDim = 0U;
    uint32_t outputLeadingDim = 0U;
    uint32_t concatStrideN = 0U; // full physical Gate/Up half, or zero
};

class A8W4Mmad {
    static constexpr uint32_t kStripM = 128U;
    static constexpr uint32_t kL0K = 128U;
    static constexpr uint32_t kL0ScaleK = kL0K / kA8W4ScaleGroup;
    static constexpr uint32_t kL0SlotBytes = 32U * 1024U;
    static constexpr uint32_t kScaleEventBase = kA8W4MaxABuffers;
    using Left = pto::TileLeftCompact<float8_e4m3_t, kStripM, kL0K, pto::DYNAMIC, kL0K>;
    using Right = pto::TileRightCompact<float8_e4m3_t, kL0K, kA8W4TileN, kL0K, pto::DYNAMIC>;
    using LeftScale = pto::TileLeftScaleCompact<float8_e8m0_t, kStripM, kL0ScaleK, pto::DYNAMIC, kL0ScaleK>;
    using RightScale = pto::TileRightScaleCompact<float8_e8m0_t, kL0ScaleK, kA8W4TileN, kL0ScaleK, pto::DYNAMIC>;
    using Acc = pto::TileAccCompact<float, kStripM, kA8W4TileN, pto::DYNAMIC, pto::DYNAMIC>;

public:
    AICORE inline void Init(const A8W4L1Layout& layout)
    {
        layout_ = layout;
        aSlot_ = bSlot_ = scaleSlot_ = l0a_ = l0b_ = 0U;
        for (uint32_t i = 0; i < layout_.bBufferNum; ++i)
            set_intra_block(PIPE_MTE1, kA8W4BFree);
        for (uint32_t i = 0; i < layout_.aBufferNum; ++i)
            set_flag(PIPE_MTE1, PIPE_MTE2, Event(i));
        for (uint32_t i = 0; i < 2U; ++i) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ScaleEvent(i));
            set_flag(PIPE_M, PIPE_MTE1, Event(i));
            set_flag(PIPE_M, PIPE_MTE1, Event(i + 2U));
        }
    }

    struct NoopPanelProbe {
        AICORE inline void Probe() {}
        AICORE inline void ProbeProgress(uint32_t, uint32_t) {}
    };

    template <typename CvTile = void, typename PanelProbe>
    AICORE inline void Compute(const A8W4MmadTask& task, PanelProbe& probe, uint32_t ubOffset = 0U)
    {
        // Initial A/scale prefetch is bounded by both available A slots and
        // the two live scale windows. Never enqueue a third scale-window
        // wait ahead of an A load required by the current consumer.
        uint32_t nextAK = 0U, nextScaleK = 0U;
        uint32_t aCopySlot = aSlot_, scaleCopySlot = scaleSlot_;
        for (uint32_t k = 0U;; k += kA8W4TileK) {
            const uint32_t aLimit = k + layout_.aBufferNum * kA8W4TileK;
            const uint32_t scaleLimit = (k / layout_.scaleK + 2U) * layout_.scaleK;
            while (nextAK < task.k && nextAK < aLimit && nextAK < scaleLimit) {
                if (nextAK == nextScaleK) {
                    LoadScales(task, nextScaleK, scaleCopySlot);
                    nextScaleK += layout_.scaleK;
                    scaleCopySlot ^= 1U;
                }
                LoadA(task, nextAK, aCopySlot);
                nextAK += kA8W4TileK;
                aCopySlot = (aCopySlot + 1U) % layout_.aBufferNum;
            }
            if (k != 0U) {
                set_intra_block(PIPE_MTE1, kA8W4BFree);
                bSlot_ = (bSlot_ + 1U) % layout_.bBufferNum;
            }
            if (k >= task.k)
                break;

            if (k % layout_.scaleK == 0U)
                wait_flag(PIPE_MTE2, PIPE_MTE1, ScaleEvent(scaleSlot_));
            wait_flag(PIPE_MTE2, PIPE_MTE1, Event(aSlot_));
            wait_intra_block(PIPE_MTE1, kA8W4BReady);
            ComputePanel<CvTile>(task, k, probe, ubOffset);
            set_flag(PIPE_MTE1, PIPE_MTE2, Event(aSlot_));
            aSlot_ = (aSlot_ + 1U) % layout_.aBufferNum;
            const uint32_t nextK = k + kA8W4TileK;
            if (nextK >= task.k || nextK % layout_.scaleK == 0U) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ScaleEvent(scaleSlot_));
                scaleSlot_ ^= 1U;
            }
        }
    }

    AICORE inline void Finish()
    {
        // Only drain at the end, not at every Tile.
        pipe_barrier(PIPE_FIX);
        for (uint32_t i = 0; i < layout_.aBufferNum; ++i)
            wait_flag(PIPE_MTE1, PIPE_MTE2, Event(i));
        for (uint32_t i = 0; i < 2U; ++i) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, ScaleEvent(i));
            wait_flag(PIPE_M, PIPE_MTE1, Event(i));
            wait_flag(PIPE_M, PIPE_MTE1, Event(i + 2U));
        }
    }

private:
    AICORE static inline event_t Event(uint32_t slot) { return static_cast<event_t>(slot); }
    AICORE static inline event_t ScaleEvent(uint32_t slot) { return Event(kScaleEventBase + slot); }
    AICORE static inline uint32_t Align16(uint32_t n) { return (n + 15U) & ~15U; }
    AICORE static inline uint32_t Min(uint32_t a, uint32_t b) { return a < b ? a : b; }

    AICORE static inline void SetNzStride(uint32_t stride)
    {
        set_mte2_nz_para((static_cast<uint64_t>(stride) << 32U) | (1ULL << 16U) | 1ULL);
    }

    AICORE inline void LoadA(const A8W4MmadTask& task, uint32_t k, uint32_t slot)
    {
        const auto ev = Event(slot);
        const uint32_t realK = Min(kA8W4TileK, task.k - k);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        SetNzStride(Align16(task.m));
        copy_gm_to_cbuf_multi_nd2nz(
            reinterpret_cast<__cbuf__ uint8_t*>(layout_.aOffsets[slot]), reinterpret_cast<__gm__ uint8_t*>(task.a + k),
            0, task.aLeadingDim, 0, task.m, realK, 0, false);
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
    }

    AICORE inline void LoadScales(const A8W4MmadTask& task, uint32_t k, uint32_t slot)
    {
        const auto ev = ScaleEvent(slot);
        const uint32_t realPairs = Min(layout_.scaleK, task.k - k) / 64U;
        wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
        SetNzStride(realPairs);
        copy_gm_to_cbuf_multi_dn2nz(
            reinterpret_cast<__cbuf__ uint16_t*>(layout_.scaleAOffsets[slot]),
            reinterpret_cast<__gm__ uint16_t*>(task.scaleA + k / 32U), 0, task.scaleALeadingDim, 0, realPairs, task.m,
            0, false);
        if (task.concatStrideN != 0U) {
            const uint32_t halfN = task.n / 2U;
            const uint32_t matrixStride = halfN * realPairs / 16U;
            // The original ScaleBDN layout is retained: two physical N
            // halves are placed side-by-side in the compute tile.
            set_mte2_nz_para(
                (static_cast<uint64_t>(matrixStride) << 48U) | (static_cast<uint64_t>(realPairs) << 32U) |
                (1ULL << 16U) | 2ULL);
            copy_gm_to_cbuf_multi_dn2nz(
                reinterpret_cast<__cbuf__ uint16_t*>(layout_.scaleBOffsets[slot]),
                reinterpret_cast<__gm__ uint16_t*>(task.scaleB + k / 32U), 0, task.scaleBLeadingDim, 0, realPairs,
                halfN, static_cast<uint64_t>(task.concatStrideN) * task.scaleBLeadingDim, false);
        } else {
            SetNzStride(realPairs);
            copy_gm_to_cbuf_multi_dn2nz(
                reinterpret_cast<__cbuf__ uint16_t*>(layout_.scaleBOffsets[slot]),
                reinterpret_cast<__gm__ uint16_t*>(task.scaleB + k / 32U), 0, task.scaleBLeadingDim, 0, realPairs,
                task.n, 0, false);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, ev);
    }

    __tf__ PTO_INTERNAL static void ExtractB(
        Right::TileDType __out__ bDst, RightScale::TileDType __out__ scaleDst, uint64_t bL1, uint64_t scaleL1,
        uint16_t nAlign, uint16_t localK, uint16_t scaleK, uint16_t fullScalePairs)
    {
        auto* b = reinterpret_cast<__cb__ float8_e4m3_t*>(__cce_get_tile_ptr(bDst));
        const uint8_t nStep = nAlign / 16U;
        pto_load_cbuf_to_cb<false>(
            b, reinterpret_cast<__cbuf__ float8_e4m3_t*>(bL1), 0, localK / 32U, nStep, kL0K / 32U, nStep, nStep);
        load_cbuf_to_cb_mx(
            reinterpret_cast<uint64_t>(__cce_get_tile_ptr(scaleDst)), reinterpret_cast<__cbuf__ void*>(scaleL1), 0,
            scaleK / 64U, nStep, kL0K / 64U, fullScalePairs, kL0K / 64U);
    }

    __tf__ PTO_INTERNAL static void ExtractA(
        Left::TileDType __out__ aDst, LeftScale::TileDType __out__ scaleDst, uint64_t aL1, uint64_t scaleL1,
        uint16_t mAlign, uint16_t stripAlign, uint16_t mOffset, uint16_t localK, uint16_t scaleK,
        uint16_t fullScalePairs)
    {
        auto* a = reinterpret_cast<__ca__ float8_e4m3_t*>(__cce_get_tile_ptr(aDst));
        const uint8_t mStep = stripAlign / 16U;
        load_cbuf_to_ca(
            a, reinterpret_cast<__cbuf__ float8_e4m3_t*>(aL1), mOffset / 16U, localK / 32U, mStep, kL0K / 32U,
            mAlign / 16U, mStep, 0);
        load_cbuf_to_ca_mx(
            reinterpret_cast<uint64_t>(__cce_get_tile_ptr(scaleDst)), reinterpret_cast<__cbuf__ void*>(scaleL1),
            mOffset / 16U, scaleK / 64U, mStep, kL0K / 64U, fullScalePairs, kL0K / 64U);
    }

    AICORE inline void StoreStrip(const A8W4MmadTask& task, Acc& acc, uint32_t mOffset, uint32_t rows)
    {
        using Shape = pto::Shape<1, 1, 1, pto::DYNAMIC, pto::DYNAMIC>;
        using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
        using Global = pto::GlobalTensor<bfloat16_t, Shape, Stride, pto::Layout::ND>;
        const uint64_t outer = static_cast<uint64_t>(rows) * task.outputLeadingDim;
        Global output(
            task.output + static_cast<uint64_t>(mOffset) * task.outputLeadingDim, Shape(rows, task.n),
            Stride(outer, outer, outer, task.outputLeadingDim));
        pto::TSTORE<pto::TStoreL2Hint::NormalFirstVictim, pto::STPhase::Final>(output, acc, uint64_t{0x42800000U});
    }

    template <typename CvTile>
    AICORE inline void StoreCvStrip(
        const A8W4MmadTask& task, Acc& acc, uint32_t mOffset, uint32_t rows, uint32_t ubOffset)
    {
        CvTile cv(rows, task.n);
        pto::TASSIGN(cv, ubOffset + static_cast<uint64_t>(mOffset) * CvTile::Cols * sizeof(bfloat16_t));
        pto::TMOV<pto::STPhase::Final, CvTile, Acc, pto::AccToVecMode::SingleModeVec1>(cv, acc, uint64_t{0x42800000U});
    }

    template <typename CvTile, typename PanelProbe>
    AICORE inline void ComputePanel(const A8W4MmadTask& task, uint32_t k, PanelProbe& probe, uint32_t ubOffset)
    {
        const uint32_t realK = Min(kA8W4TileK, task.k - k);
        const uint32_t mAlign = Align16(task.m);
        const uint32_t nAlign = Align16(task.n);
        const uint32_t scaleWindowStart = k / layout_.scaleK * layout_.scaleK;
        const uint32_t fullPairs = Min(layout_.scaleK, task.k - scaleWindowStart) / 64U;
        for (uint32_t localK = 0U; localK < realK; localK += kL0K) {
            const uint32_t scaleK = (k + localK) % layout_.scaleK;
            const bool first = k + localK == 0U;
            const bool last = k + localK + kL0K == task.k;
            const auto bEvent = Event(l0b_ + 2U);
            Right b(task.n);
            RightScale bs(task.n);
            pto::TASSIGN(b, static_cast<uint64_t>(l0b_) * kL0SlotBytes);
            pto::TASSIGN(bs, pto::GetScaleAddr(b.data()));
            wait_flag(PIPE_M, PIPE_MTE1, bEvent);
            ExtractB(
                b.data(), bs.data(), layout_.bOffsets[bSlot_], layout_.scaleBOffsets[scaleSlot_], nAlign, localK,
                scaleK, fullPairs);

            for (uint32_t mOffset = 0U; mOffset < task.m; mOffset += kStripM) {
                const uint32_t rows = Min(kStripM, task.m - mOffset);
                const auto aEvent = Event(l0a_);
                Left a(rows);
                LeftScale as(rows);
                pto::TASSIGN(a, static_cast<uint64_t>(l0a_) * kL0SlotBytes);
                pto::TASSIGN(as, pto::GetScaleAddr(a.data()));
                wait_flag(PIPE_M, PIPE_MTE1, aEvent);
                ExtractA(
                    a.data(), as.data(), layout_.aOffsets[aSlot_], layout_.scaleAOffsets[scaleSlot_], mAlign,
                    Align16(rows), mOffset, localK, scaleK, fullPairs);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                Acc acc(rows, task.n);
                pto::TASSIGN(acc, static_cast<uint64_t>(mOffset) * nAlign * sizeof(float));
                if (first) {
                    if (last)
                        pto::TMATMUL_MX<pto::AccPhase::Final>(acc, a, as, b, bs);
                    else
                        pto::TMATMUL_MX<pto::AccPhase::Partial>(acc, a, as, b, bs);
                } else {
                    if (last)
                        pto::TMATMUL_MX<pto::AccPhase::Final>(acc, acc, a, as, b, bs);
                    else
                        pto::TMATMUL_MX<pto::AccPhase::Partial>(acc, acc, a, as, b, bs);
                }
                set_flag(PIPE_M, PIPE_MTE1, aEvent);
                l0a_ ^= 1U;
                if (last) {
                    if constexpr (std::is_void_v<CvTile>)
                        StoreStrip(task, acc, mOffset, rows);
                    else
                        StoreCvStrip<CvTile>(task, acc, mOffset, rows, ubOffset);
                }
            }
            set_flag(PIPE_M, PIPE_MTE1, bEvent);
            l0b_ ^= 1U;
            probe.ProbeProgress((k + localK) / kL0K, task.k / kL0K);
            if (last)
                probe.Probe();
        }
    }

    A8W4L1Layout layout_{};
    uint32_t aSlot_ = 0U, bSlot_ = 0U, scaleSlot_ = 0U;
    uint32_t l0a_ = 0U, l0b_ = 0U;
};
#endif

#if defined(__DAV_CUBE__)
// Same epilogue/task interfaces as the A8W8 pipeline. The W4 Direct
// scheduler owns expert/tile assignments; this pipeline owns weight/MMAD
// and CV credits. Ring cursors survive both core-group handovers.
class A8W4Pipeline {
public:
    using TileRun = GmmCommonPipeline::TileRun;
    AICORE inline void Init(GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t core)
    {
        mm_.Init(ReadA8W4L1Layout(&tiling->a8w4L1));
        gmm1Output_ = reinterpret_cast<__gm__ bfloat16_t*>(A8W4Gmm1OutputAt(workspace, tiling, core));
    }
    AICORE static inline uint32_t AdvanceDataSlotBase(uint32_t, uint32_t, uint32_t) { return 0U; }
    AICORE static inline uint32_t AdvanceScaleSlotBase(uint32_t, uint32_t, uint32_t) { return 0U; }

    template <typename PanelProbe>
    AICORE inline void ComputePairDirect(
        Gmm1SwigluCvPipe& pipe, const TileRun& first, const TileRun& second, PanelProbe& probe)
    {
        A8W4Mmad::NoopPanelProbe noop;
        ComputeGmm1(pipe, first, noop);
        ComputeGmm1(pipe, second, probe);
    }

    template <typename PanelProbe>
    AICORE inline void ComputeGmm2Direct(Gmm2CombineCvPipe& pipe, const TileRun& run, PanelProbe& probe)
    {
        Gmm2CombineProducerAllocate();
        mm_.Compute<Gmm2CombineCvTile>(MakeMmadTask(run), probe, kGmm2CombineCvBufferOffset);
        // FIX READY follows the final TMOV, not the Scalar issue hint.
        Gmm2CombineProducerRecord(pipe);
        PriorityCvPublish(pipe.priorityPayload, pipe.prod.tileIndex);
    }

    AICORE inline void SynchronizeBlock() { pipe_barrier(PIPE_ALL); }
    AICORE inline void Finish() { mm_.Finish(); }

private:
    AICORE inline static A8W4MmadTask MakeMmadTask(const TileRun& run)
    {
        A8W4MmadTask task;
        task.a = run.gmA;
        task.scaleA = run.gmAScale;
        task.scaleB = run.gmBScale;
        task.m = run.actualM;
        task.n = run.actualN;
        task.k = run.actualK;
        task.aLeadingDim = run.aLeadingDim;
        task.scaleALeadingDim = run.aScaleLeadingDim;
        task.scaleBLeadingDim = run.bScaleLeadingDim;
        task.concatStrideN = run.concatStrideN;
        return task;
    }
    template <typename PanelProbe>
    AICORE inline void ComputeGmm1(Gmm1SwigluCvPipe& pipe, const TileRun& run, PanelProbe& probe)
    {
        Gmm1SwigluProducerAllocate(pipe);
        auto task = MakeMmadTask(run);
        task.output = gmm1Output_;
        task.outputLeadingDim = kGmm1SwigluCvOutputCols;
        mm_.Compute(task, probe);
        // AIV1 MTE2 waits on actual FIX READY before reading the GM slot.
        Gmm1SwigluProducerRecord(pipe);
        PriorityCvPublish(pipe.priorityPayload, pipe.prod.tileIndex);
    }
    A8W4Mmad mm_;
    __gm__ bfloat16_t* gmm1Output_ = nullptr;
};
#endif
