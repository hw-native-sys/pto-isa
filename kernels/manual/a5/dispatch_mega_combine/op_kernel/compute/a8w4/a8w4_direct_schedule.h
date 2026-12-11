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
#include "op_kernel/compute/gmm_common.h"
#include "op_kernel/compute/a8w4/a8w4_weight_prologue.h"
#include "op_kernel/compute/a8w4/a8w4_device.h"
#include "op_kernel/schedule/gmm_schedule.hpp"

// AIC and its paired AIV0 replay exactly the same expert/tile traversal.
// P grants the full-core GMM1 range and publishes the first split; AIC
// requests extension only after local wave work. AIV0 reads the same range.
struct W4DirectExpertRange {
    uint32_t expert, expertBase, rows, first, stride;
    bool implicitControl;
};

template <bool WeightLane>
class W4DirectSchedule {
public:
    AICORE inline void Init(
        GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t core, GM_ADDR expertCounts)
    {
        workspace_ = workspace;
        tiling_ = tiling;
        core_ = core;
        cores_ = tiling->fixedGroupTiling.physicalAicNum;
        experts_ = tiling->megaMoeInfo.expertPerRank;
        n_ = tiling->megaMoeInfo.N / 2U;
        counts_ = reinterpret_cast<__gm__ int32_t*>(expertCounts);
        expert_ = expertBase_ = phaseTiles_ = phase_ = boundary_ = group1_ = 0U;
        grantEnd_ = 0U;
        waveHasWork_ = waveOwnedWork_ = false;
    }

    AICORE inline void BeginGmm1()
    {
        const auto& fixed = tiling_->fixedGroupTiling;
        wave0End_ = fixed.gmm1FirstWaveEnd;
        // Static full-core grants reduce P polling without changing the
        // implicit Wave0 CV protocol or the cyclic owner mapping.
        grantEnd_ = fixed.gmm1FullAicEnd;
        if (UsesPairedExpertCounts(tiling_))
            counts_ = PairedExpertCounts(workspace_, tiling_, core_);
        auto* ready = Gmm1ExpertCountReadySlot(workspace_, tiling_, core_);
        while (ld_dev(const_cast<__gm__ int32_t*>(ready), 0) < kMegaMoeFixedGmm1CountReadyMarker)
            EpochPollBackoff();
        SetCoreTileBalancerRange(balancer_, 0U, cores_);
    }

    AICORE inline bool NextGmm1(W4DirectExpertRange& r)
    {
        if (phase_ == 0U) {
            if (expert_ < wave0End_) {
                const uint32_t rows = RowsGmm1(), loops = GmmCommonCoreLoops(rows, n_);
                const uint32_t start = SelectCoreTileStart(balancer_, loops);
                r = {expert_, expertBase_, rows, GmmCommonStartLoopIdx(core_, cores_, start), cores_, true};
                CommitCoreTileAssignment(balancer_, start, loops);
                TrackWaveWork(loops, r.first);
                expertBase_ += rows;
                ++expert_;
                return true;
            }
            phaseTiles_ = balancer_.cursorPhysical;
            phase_ = 1U;
        }
        if (phase_ == 1U) {
            const uint32_t decision = expert_ >= grantEnd_ ? WaitGmm1WaveOrSplit() : 0U;
            if (decision == 0U) {
                Emit(r, RowsGmm1(), cores_);
                TrackWaveWork(GmmCommonCoreLoops(r.rows, n_), r.first);
                return true;
            }
            boundary_ = DirectSplitExpert(decision);
            group1_ = DirectSplitGroup1(decision);
            if (boundary_ < expert_ || boundary_ > experts_ || group1_ >= cores_)
                trap();
            phase_ = 2U;
        }
        if (phase_ == 2U) {
            if (expert_ < boundary_) {
                Emit(r, RowsGmm1(), cores_);
                return true;
            }
            phase_ = 3U;
            if (core_ >= group1_)
                return false;
            phaseTiles_ = (phaseTiles_ % cores_) % group1_;
        }
        if (core_ >= group1_ || expert_ == experts_)
            return false;
        Emit(r, RowsGmm1(), group1_);
        return true;
    }

    // Only after the first split is fixed is it safe to read ahead across
    // GMM1 expert ranges. Before that, NextGmm1 may wait on a decision that
    // depends on finishing the current tile.
    AICORE inline bool CanLookAheadGmm1Tail() const { return phase_ == 3U && group1_ != 0U && core_ < group1_; }

private:
    AICORE inline void TrackWaveWork(uint32_t loops, uint32_t first)
    {
        waveHasWork_ = waveHasWork_ || loops != 0U;
        waveOwnedWork_ = waveOwnedWork_ || first < loops;
    }

    AICORE inline uint32_t WaitGmm1WaveOrSplit()
    {
        auto* grant = const_cast<__gm__ int32_t*>(DirectScheduleSlot(workspace_, tiling_, kDirectGmm1GrantedEnd));
        auto* split = FixedSyncSlot(workspace_, tiling_, kMegaMoeFixedSyncGmm1SplitDecisionSlot);
        bool requested = false;
        while (true) {
            const uint32_t decision = static_cast<uint32_t>(ReadScalarEpoch(split));
            if (decision != 0U)
                return decision;
            const uint32_t end = static_cast<uint32_t>(ld_dev(grant, 0));
            if (end > expert_) {
                if (end > experts_)
                    trap();
                grantEnd_ = end;
                waveHasWork_ = waveOwnedWork_ = false;
                return 0U;
            }
            if constexpr (!WeightLane) {
                // An idle core cannot race ahead and force extra waves.
                // A wholly empty wave is allowed to advance normally.
                if (!requested && expert_ < experts_ && (waveOwnedWork_ || !waveHasWork_)) {
                    st_dev(
                        static_cast<int32_t>(expert_),
                        const_cast<__gm__ int32_t*>(
                            DirectScheduleSlot(workspace_, tiling_, kDirectGmm1WaveRequestBase + core_)),
                        0);
                    requested = true;
                }
            }
            EpochPollBackoff();
        }
    }

    AICORE inline uint32_t RowsGmm1() const { return static_cast<uint32_t>(ld_dev(counts_ + expert_, 0)); }
    AICORE inline void Emit(W4DirectExpertRange& r, uint32_t rows, uint32_t count)
    {
        r = {expert_, expertBase_, rows, DirectFirstTile(core_, 0U, count, phaseTiles_), count, false};
        phaseTiles_ += GmmCommonCoreLoops(rows, n_);
        expertBase_ += rows;
        ++expert_;
    }
    GM_ADDR workspace_ = nullptr;
    const __gm__ MegaMoeTilingData* tiling_ = nullptr;
    __gm__ int32_t* counts_ = nullptr;
    uint32_t core_ = 0U, cores_ = 0U, experts_ = 0U, n_ = 0U;
    uint32_t expert_ = 0U, expertBase_ = 0U, phaseTiles_ = 0U, phase_ = 0U;
    uint32_t wave0End_ = 0U, boundary_ = 0U, group1_ = 0U;
    uint32_t grantEnd_ = 0U;
    bool waveHasWork_ = false, waveOwnedWork_ = false;
    MegaMoeCoreTileBalancer balancer_{};
};

#if defined(__DAV_VEC__)
AICORE inline void ProcessW4DirectWeights(
    GM_ADDR workspace, const __gm__ MegaMoeTilingData* tiling, uint32_t core, GM_ADDR counts, GM_ADDR w1, GM_ADDR w2,
    const A8W4L1Layout& layout)
{
    const uint32_t k = tiling->megaMoeInfo.K, n = tiling->megaMoeInfo.N, halfN = n / 2U;
    A8W4WeightPrologue prologue;
    prologue.Init(layout);
    W4DirectSchedule<true> schedule;
    W4DirectExpertRange r;
    schedule.Init(workspace, tiling, core, counts);
    schedule.BeginGmm1();
    while (schedule.NextGmm1(r)) {
        auto* weight = reinterpret_cast<__gm__ uint8_t*>(w1) + static_cast<uint64_t>(r.expert) * k * n / 2U;
        const uint32_t loops = GmmCommonCoreLoops(r.rows, halfN);
        for (uint32_t i = r.first; i < loops; i += r.stride) {
            const auto tile = GmmCommonBuildTileInfo(r.rows, halfN, i);
            A8W4WeightTask task{weight, k, n, tile.blockColStart, tile.actualN, halfN};
            prologue.Run(task);
            task.firstN += tile.actualN / 2U;
            prologue.Run(task);
        }
    }
    W4Gmm2PcConsumer<true> pc;
    pc.Init(workspace, tiling, core);
    MegaMoeGmmTask task;
    while (pc.Next(task)) {
        const auto tile = GmmCommonBuildTileInfoFromCoord(task.currentM, k, task.blockM, task.blockN);
        auto* weight = reinterpret_cast<__gm__ uint8_t*>(w2) + static_cast<uint64_t>(task.expert) * halfN * k / 2U;
        A8W4WeightTask w{weight, halfN, k, tile.blockColStart, tile.actualN, 0U};
        prologue.Run(w);
    }
    prologue.Finish();
}
#endif
