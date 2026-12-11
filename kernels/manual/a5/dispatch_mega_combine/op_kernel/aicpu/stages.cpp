/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "op_kernel/aicpu/workers.h"
#include "op_kernel/aicpu/control_memory.h"
#include "op_kernel/comm/window_layout.hpp"
#include "op_kernel/schedule/gmm_schedule.hpp"

using namespace mega_moe_aicpu;

namespace {
uint32_t* FixedSlot(uint8_t* workspace, const MegaMoeTilingData& tiling, uint32_t slot)
{
    return reinterpret_cast<uint32_t*>(
        workspace + tiling.fixedGroupTiling.syncOffset + static_cast<uint64_t>(slot) * kMegaMoeFixedSyncSlotBytes);
}

constexpr uint32_t kFixedStrideWords = kMegaMoeFixedSyncSlotBytes / sizeof(uint32_t);

// A cursor can keep arrivals already seen: these per-launch slots are monotonic
// and the host joins all streams before preparing the next launch.
bool PollArrivals(const uint32_t* slots, uint32_t stride, uint32_t count, uint32_t expected, uint32_t& cursor)
{
    while (cursor < count && LoadAcquire(slots + cursor * stride) >= expected)
        ++cursor;
    return cursor == count;
}

void ReadExpectedTiles(uint8_t* workspace, const MegaMoeTilingData& tiling, uint32_t* expected)
{
    const uint32_t ranks = tiling.runtimeInfo.rankSize;
    const auto* cumsum = reinterpret_cast<const uint32_t*>(workspace + tiling.frontReorderTiling.cumsumMMOffset);
    const uint32_t columns = GmmCommonTileN(tiling.megaMoeInfo.K);
    uint32_t begin = 0U;
    for (uint32_t e = 0; e < tiling.megaMoeInfo.expertPerRank; ++e) {
        const uint32_t end = LoadAcquire(cumsum + (e + 1U) * ranks - 1U);
        expected[e] = GmmCommonTileM(end - begin) * columns;
        begin = end;
    }
}

// Stage owns the Dispatch readiness frontier; Producer owns the publication cursor.
class Gmm1ReadyScanner {
public:
    Gmm1ReadyScanner(uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control)
        : workspace_(workspace),
          t_(tiling),
          control_(control),
          experts_(tiling.megaMoeInfo.expertPerRank),
          tileN_(GmmCommonTileN(tiling.megaMoeInfo.N / 2U))
    {
        // W4 uses the direct GMM1 schedule; no descriptor readiness frontier.
        if (t_.directScheduleOffset != 0U)
            return;
        const auto* sums = reinterpret_cast<const uint32_t*>(workspace_ + t_.frontReorderTiling.cumsumMMOffset);
        uint32_t previousEnd = 0U;
        for (uint32_t e = 0U; e < experts_; ++e) {
            const uint32_t end = LoadAcquire(sums + (e + 1U) * t_.runtimeInfo.rankSize - 1U);
            rows_[e] = end - previousEnd;
            previousEnd = end;
            taskBase_[e + 1U] = taskBase_[e] + GmmCommonTileM(rows_[e]) * tileN_;
        }
        const auto& fixed = t_.fixedGroupTiling;
        scanExpert_ = fixed.gmm1FullAicEnd;
        readyTail_ = taskBase_[scanExpert_];
        // The direct prefix is already reserved; the frontier starts after it.
        if (readyTail_ != 0U)
            StoreRelease(&control_.gmm1ReadyTail, readyTail_);
    }

    bool Done() const { return readyTail_ == taskBase_[experts_]; }

    void Poll()
    {
        if (Done())
            return;
        const uint32_t previous = readyTail_;
        // Publish a bounded batch to make early frontiers available to P.
        // Empty experts do not consume the budget.
        constexpr uint32_t kExpertBudget = 4U;
        for (uint32_t visited = 0U; visited < kExpertBudget && !Done(); ++visited) {
            while (scanExpert_ < experts_ && readyTail_ == taskBase_[scanExpert_ + 1U])
                ++scanExpert_;
            if (scanExpert_ == experts_)
                break;
            const uint32_t tileM = GmmCommonTileM(rows_[scanExpert_]);
            const auto& disp = t_.dispatchTiling;
            const uint64_t base = disp.readyCountOffset + static_cast<uint64_t>(scanExpert_) *
                                                              disp.readyCountMaxTilesPerExpert *
                                                              kMegaMoeReadyCountSlotBytes;

            // Keep exactly the original contiguous swizzled ticket order.
            uint32_t previousBlockM = UINT32_MAX;
            while (readyTail_ < taskBase_[scanExpert_ + 1U]) {
                uint32_t blockM, blockN;
                GmmCommonGetBlockCoordMN(readyTail_ - taskBase_[scanExpert_], tileM, tileN_, blockM, blockN);
                if (blockM != previousBlockM) {
                    const uint32_t rowsLeft = rows_[scanExpert_] - blockM * kMegaMoeGmmTileM;
                    const uint32_t expected = rowsLeft < kMegaMoeGmmTileM ? rowsLeft : kMegaMoeGmmTileM;
                    const uint64_t offset = base + static_cast<uint64_t>(blockM) * kMegaMoeReadyCountSlotBytes;
                    if (LoadAcquire(reinterpret_cast<const uint32_t*>(workspace_ + offset)) < expected)
                        break;
                    previousBlockM = blockM;
                }
                ++readyTail_;
            }
            if (readyTail_ != taskBase_[scanExpert_ + 1U])
                break;
        }
        if (readyTail_ != previous)
            StoreRelease(&control_.gmm1ReadyTail, readyTail_);
    }

private:
    uint8_t* workspace_;
    const MegaMoeTilingData& t_;
    MegaMoeAicpuControl& control_;
    uint32_t experts_, tileN_;
    uint32_t rows_[kMegaMoeFixedMaxExperts]{};
    uint32_t taskBase_[kMegaMoeFixedMaxExperts + 1U]{};
    uint32_t scanExpert_ = 0U, readyTail_ = 0U;
};

uint32_t RunStages(
    uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control, uint32_t generation,
    const MegaMoeAicpuArgs&)
{
    const uint32_t ranks = tiling.runtimeInfo.rankSize;
    const uint32_t experts = tiling.megaMoeInfo.expertPerRank;
    const uint32_t cores = tiling.fixedGroupTiling.physicalAicNum;
    const bool mte = tiling.multiServerTiling.enabled == 0U;
    if (!workspace || !ranks || ranks > kMegaMoeExpertProgressMaxRanks || !experts ||
        experts > kMegaMoeFixedMaxExperts || !cores || cores > kMegaMoeFixedPhysicalAicNum ||
        (mte && !control.preSumReadyBase))
        return 2U;

    const auto* preSum = reinterpret_cast<const uint32_t*>(control.preSumReadyBase);
    const auto* completed =
        reinterpret_cast<const uint32_t*>(workspace + tiling.gmmSchedulerTiling.gmm2.completionOffset);
    uint32_t expected[kMegaMoeFixedMaxExperts] = {};
    uint32_t preSumCursor = 0U;
    uint32_t dispatchCursor = 0U;
    const bool waitDispatch = tiling.directScheduleOffset != 0U;
    const uint32_t dispatchWorkers = tiling.megaMoeInfo.M <= 256U ? cores : tiling.fixedGroupTiling.dispatchGroupSize;
    const auto* dispatchDone = waitDispatch ? reinterpret_cast<const uint32_t*>(
                                                  workspace + tiling.directScheduleOffset +
                                                  uint64_t(kDirectDispatchDoneBase) * kDirectScheduleSlotBytes) :
                                              nullptr;
    if (waitDispatch && (dispatchWorkers == 0U || dispatchWorkers > cores))
        return 2U;
    uint32_t readyPrefix = 0U;
    bool entryPending = true;
    uint32_t frontEpoch = 0U;
    // The metadata prelude normally completed on this controller. Keep the
    // generation check at this boundary, not in every progress poll.
    while (true) {
        if (Cancelled(control, generation))
            return 1U;
        if (LoadAcquire(&control.metadataComplete) == generation)
            break;
        WaitHint();
    }
    StoreRelease(
        FixedSlot(workspace, tiling, kMegaMoeFixedSyncDeferredExpandedReadySlot),
        static_cast<uint32_t>(kMegaMoeFixedDeferredExpandedReadyMarker));
    Gmm1ReadyScanner scanner(workspace, tiling, control);
    ReadExpectedTiles(workspace, tiling, expected);

    // Each service is nonblocking. An unfinished Dispatch tile must not
    // prevent GMM2 admission or publication of an available Combine prefix.
    while (entryPending || !scanner.Done() || readyPrefix < experts) {
        if (Cancelled(control, generation))
            return 1U;
        if (entryPending) {
            if (mte && !frontEpoch && LoadAcquire(&control.frontEpochReady) == generation)
                frontEpoch = LoadAcquire(&control.frontEpoch);
            const bool preSumReady =
                !mte || (frontEpoch && PollArrivals(preSum, PRESUM_READY_STRIDE, ranks, frontEpoch, preSumCursor));
            const bool dispatchReady = !waitDispatch || PollArrivals(
                                                            dispatchDone, kDirectScheduleSlotBytes / sizeof(uint32_t),
                                                            dispatchWorkers, 1U, dispatchCursor);
            if (preSumReady && dispatchReady) {
                StoreRelease(
                    FixedSlot(workspace, tiling, kMegaMoeFixedSyncGmm2EntryReadySlot),
                    static_cast<uint32_t>(kMegaMoeFixedGmm2EntryReadyMarker));
                entryPending = false;
            }
        }

        scanner.Poll();

        if (readyPrefix < experts) {
            const uint32_t previous = readyPrefix;
            while (readyPrefix < experts &&
                   LoadAcquire(completed + readyPrefix * kFixedStrideWords) >= expected[readyPrefix]) {
                ++readyPrefix;
            }
            if (readyPrefix != previous) {
                // The AIV bridge publishes this prefix only to same-server consumers.
                // Cross-server final readiness stays behind the URMA owner's PUT completions.
                StoreRelease(&control.readyPrefix, readyPrefix);
            }
        }
        WaitHint();
    }
    return 0U;
}

} // namespace

uint32_t MegaMoeRunControl(
    uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control, uint32_t generation,
    const MegaMoeAicpuArgs& args)
{
    const uint32_t status = MegaMoeRunMetadata(workspace, tiling, control, generation, args);
    if (status != 0U)
        return status;
    return RunStages(workspace, tiling, control, generation, args);
}
