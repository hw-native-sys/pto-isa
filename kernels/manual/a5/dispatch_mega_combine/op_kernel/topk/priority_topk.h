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

#include "op_kernel/schedule/priority_sync.h"
#include "op_kernel/combine/combine.h"
#include "op_kernel/schedule/vector_schedule.hpp"
#include "op_kernel/utils/pto_vector.hpp"

constexpr uint32_t kUnpermuteVecTileElems = 8192U;

// Widen one register of BF16 route values and accumulate directly into the FP32 row.
__tf__ AICORE inline void UnpermuteBf16Axpy(uint64_t inputOffset, uint64_t accOffset, float prob, uint32_t cols)
{
    auto input = reinterpret_cast<__ubuf__ bfloat16_t*>(inputOffset);
    auto acc = reinterpret_cast<__ubuf__ float*>(accOffset);
    constexpr uint32_t lanes = CCE_VL / sizeof(float);
    const uint16_t repeats = static_cast<uint16_t>((cols + lanes - 1U) / lanes);
    __VEC_SCOPE__
    {
        pto::RegTensor<bfloat16_t> src;
        pto::RegTensor<float> widened, sum;
        uint32_t bf16Lanes = CCE_VL / sizeof(bfloat16_t);
        const pto::MaskReg castMask = pto::CreatePredicate<bfloat16_t>(bf16Lanes);
        uint32_t remaining = cols;
        for (uint16_t i = 0; i < repeats; ++i) {
            const uint32_t offset = i * lanes;
            pto::MaskReg valid = pto::CreatePredicate<float>(remaining);
            vlds(src, input, offset, UNPK_B16);
            vlds(sum, acc, offset, NORM);
            vcvt(widened, src, castMask, PART_EVEN);
            vaxpy(sum, widened, prob, valid);
            vsts(sum, acc, offset, NORM_B32, valid);
        }
    }
}

// Each participating AIV owns a static token range and polls expert readiness.
// Combine and progress retain priority while the local CV payload is live.
class PriorityTopkService {
    static constexpr uint32_t kMaxInputs = kMegaMoeUnpermuteMaxInputBufferCount;
    // Retain the fixed metadata reservation for the exclusive UB layout.
    static constexpr uint32_t kTaskMetaBytes = kTopkMaxBatchTokens * 32U * sizeof(uint32_t);
    static constexpr uint32_t kFastMetaBytes = 4U * kTaskMetaBytes;
    static constexpr uint32_t kDrainBanks = 2U;
    static constexpr uint32_t kDrainRoutes = 6U;
    static constexpr uint32_t kDrainInputRows = kDrainBanks * kDrainRoutes;
    // A bounded local bitmap advances through the assigned token range.
    static constexpr uint32_t kDirectPendingWords = 16U;
    static constexpr uint32_t kDirectWindowTokens = kDirectPendingWords * 32U;
    static_assert(
        kFastMetaBytes + (2U * (kMaxInputs + kPriorityTopkOutputSlots) + 4U) * kUnpermuteVecTileElems <=
        PriorityCompletionBase(kMegaMoeFixedMaxExperts));
    using Bf16Tile =
        pto::Tile<pto::TileType::Vec, bfloat16_t, 1, kUnpermuteVecTileElems, pto::BLayout::RowMajor, -1, -1>;
    using Fp32Tile = pto::Tile<pto::TileType::Vec, float, 1, kUnpermuteVecTileElems, pto::BLayout::RowMajor, -1, -1>;

public:
    AICORE inline void Init(
        GM_ADDR workspace, GM_ADDR expertIds, GM_ADDR probs, GM_ADDR output, const __gm__ MegaMoeTilingData* tiling,
        uint32_t worker, uint32_t workerCount, bool exclusive = false)
    {
        tiling_ = tiling;
        workspace_ = workspace;
        columns_ = tiling->megaMoeInfo.K;
        topk_ = tiling->megaMoeInfo.topK;
        ranks_ = tiling->runtimeInfo.rankSize;
        experts_ = tiling->megaMoeInfo.expertPerRank;
        window_.Init(reinterpret_cast<GM_ADDR>(tiling->runtimeInfo.remoteWindowContext));
        epoch_ = window_.DataReadyEpoch();
        MegaMoePeerMemoryLayout layout;
        layout.Init(tiling->frontReorderTiling);
        combine_ = reinterpret_cast<__gm__ bfloat16_t*>(window_.LocalBase() + layout.combineOutputByRouteSlot);
        rows_ = reinterpret_cast<__gm__ int32_t*>(workspace + tiling->frontReorderTiling.expandedRowIdxOffset);
        ids_ = reinterpret_cast<__gm__ int32_t*>(expertIds);
        probs_ = reinterpret_cast<__gm__ float*>(probs);
        output_ = reinterpret_cast<__gm__ bfloat16_t*>(output);
        const auto range = GetTokenRange(tiling->megaMoeInfo.M, workerCount, worker);
        directWindowBegin_ = range.begin;
        directEnd_ = range.begin + range.count;
        BeginDirectWindow();
        ConfigureLayout(exclusive);
    }

    // Keep the original token/route traversal on Scalar. CV and progress
    // are intermittent callbacks, not another state-machine transition.
    AICORE inline void Run(Combine<bfloat16_t>& combine, PriorityProgressService& progress)
    {
        for (;;) {
            ServicePriority(combine, progress);
            const bool combineDone = combine.PriorityDone();
            if (combineDone && ended_) {
                RetireRings();
                return;
            }
            if (combineDone && !fast_) {
                // The last token is fully submitted. Retire old credits once
                // before changing the UB layout; Combine has released its UB.
                RetireRings();
                ConfigureLayout(true);
            }

            // Continue servicing Combine and progress while no token is ready.
            if (!SelectDirectToken()) {
                EpochPollBackoff();
                continue;
            }
            ProcessToken(combine, progress);
        }
    }

private:
    AICORE inline void ServicePriority(Combine<bfloat16_t>& combine, PriorityProgressService& progress)
    {
        // PollPriority may consume a control descriptor first and a payload
        // on the next call. Drain all immediately available work; it never
        // waits for an absent descriptor or a not-yet-issued payload hint.
        while (!combine.PriorityDone() || !progress.Done()) {
            const bool cv = combine.PollPriority();
            const bool published = progress.Poll();
            if (!cv && !published)
                break;
        }
    }

    AICORE inline void CheckBetweenIssues(Combine<bfloat16_t>& combine, PriorityProgressService& progress)
    {
        if (!fast_)
            ServicePriority(combine, progress);
    }

    AICORE inline void ProcessToken(Combine<bfloat16_t>& combine, PriorityProgressService& progress)
    {
        CheckBetweenIssues(combine, progress);
        if (metadataPending_) {
            wait_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkScalarEvent)));
            if (fast_)
                metadataLoaded_ = true;
            metadataPending_ = false;
        }
        if (drainBatch_) {
            ProcessDrainBatch();
            return;
        }
        for (col_ = 0U; col_ < columns_;) {
            CheckBetweenIssues(combine, progress);
            BeginSlice();
            for (uint32_t route = 0U; route < topk_; ++route) {
                // Insert CV work before issuing the next route, with all
                // input credits, accumulator and output credits still live.
                CheckBetweenIssues(combine, progress);
                AccumulateRoute(route);
            }
            CheckBetweenIssues(combine, progress);
            IssueConvert();
            CheckBetweenIssues(combine, progress);
            IssueStore();
            if (!fast_ && liveOutstanding_ >= kPriorityTopkLiveWindow) {
                // Keep a bounded live MTE3 window; service Combine before waiting.
                set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkScalarEvent)));
                CheckBetweenIssues(combine, progress);
                wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkScalarEvent)));
                liveOutstanding_ = 0U;
            }
        }
    }

    // Combine is retired on this lane. One MTE2/V credit per complete
    // token bank; keep route order and the original FP32 accumulation.
    // The other bank can receive the following token while V drains this
    // one. Output credits remain independent on MTE3/V (IDs 4 and 5).
    AICORE inline void ProcessDrainBatch()
    {
        const uint32_t bank = inputSlot_;
        const event_t event = InputEvent(bank);
        if (inputUsed_[bank])
            wait_flag(PIPE_V, PIPE_MTE2, event);
        const uint64_t bankUb = ubInput_ + static_cast<uint64_t>(bank) * kDrainRoutes * 2U * tileCols_;
        float weights[kDrainRoutes];
        uint32_t mask = 0U;
        slice_ = columns_;
        col_ = 0U;
        for (uint32_t r = 0U; r < kDrainRoutes; ++r) {
            const int32_t row = PtoGetValue<int32_t, kUnpermuteVecTileElems>(ubBase_, metaOffset_ + r);
            if (row < 0)
                continue;
            weights[r] = PtoGetValue<float, kUnpermuteVecTileElems>(metaProb_, metaOffset_ + r);
            mask |= 1U << r;
            PtoLoadVector<bfloat16_t, kUnpermuteVecTileElems>(
                bankUb + static_cast<uint64_t>(r) * 2U * tileCols_, combine_ + static_cast<uint64_t>(row) * columns_,
                slice_);
        }
        set_flag(PIPE_MTE2, PIPE_V, event);
        PtoFillUb<float, kUnpermuteVecTileElems>(ubAcc_, 0.0f, slice_);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        pto::PtoSetWaitFlag<PIPE_S, PIPE_V>(kPriorityTopkScalarEvent, kPriorityTopkScalarEvent);
        for (uint32_t r = 0U; r < kDrainRoutes; ++r) {
            if ((mask & (1U << r)) != 0U)
                UnpermuteBf16Axpy(bankUb + static_cast<uint64_t>(r) * 2U * tileCols_, ubAcc_, weights[r], slice_);
        }
        set_flag(PIPE_V, PIPE_MTE2, event);
        inputUsed_[bank] = true;
        inputSlot_ ^= 1U;
        IssueConvert();
        IssueStore();
    }

    AICORE inline bool StaticReady(uint32_t token, const uint32_t* ready) const
    {
        for (uint32_t r = 0; r < topk_; ++r) {
            const uint32_t expert = static_cast<uint32_t>(ids_[static_cast<uint64_t>(token) * topk_ + r]);
            if (ready[expert / experts_] <= expert % experts_)
                return false;
        }
        return true;
    }

    AICORE inline void BeginDirectWindow()
    {
        const uint32_t remaining = directEnd_ - directWindowBegin_;
        directWindowCount_ = remaining < kDirectWindowTokens ? remaining : kDirectWindowTokens;
        directPendingCount_ = directWindowCount_;
        directScan_ = 0U;
        for (uint32_t i = 0U; i < kDirectPendingWords; ++i) {
            const uint32_t offset = i * 32U;
            const uint32_t count = offset >= directWindowCount_ ? 0U : directWindowCount_ - offset;
            directPending_[i] = count >= 32U ? UINT32_MAX : (1U << count) - 1U;
        }
        ended_ = directWindowCount_ == 0U;
        metadataLoaded_ = false;
    }

    AICORE inline bool RefreshDirectProgress()
    {
        if (directAllReady_)
            return false;
        uint32_t snapshot[kMegaMoeExpertProgressMaxRanks] = {};
        window_.ReadExpertProgressMte(epoch_, experts_, snapshot, kPriorityTopkScalarEvent);
        bool advanced = !directProgressValid_;
        bool allReady = true;
        for (uint32_t r = 0U; r < ranks_; ++r) {
            if (snapshot[r] > directReady_[r]) {
                directReady_[r] = snapshot[r];
                advanced = true;
            }
            if (directReady_[r] < experts_)
                allReady = false;
        }
        directProgressValid_ = true;
        directAllReady_ = allReady;
        return advanced;
    }

    AICORE inline bool SelectDirectToken()
    {
        if (ended_)
            return false;
        if (!directMetadataReady_) {
            if (ReadScalarEpoch(FixedSyncSlot(workspace_, tiling_, kMegaMoeFixedSyncDeferredExpandedReadySlot)) <
                kMegaMoeFixedDeferredExpandedReadyMarker)
                return false;
            directMetadataReady_ = true;
        }
        if (directPendingCount_ == 0U) {
            directWindowBegin_ += directWindowCount_;
            BeginDirectWindow();
            if (ended_)
                return false;
        }
        // Scan a cached monotonic prefix once. If none of the remaining
        // tokens is ready, refresh the prefix before another scan.
        if (!directProgressValid_)
            RefreshDirectProgress();
        if (directScan_ == directWindowCount_) {
            if (!RefreshDirectProgress())
                return false;
            directScan_ = 0U;
        }
        for (; directScan_ < directWindowCount_;) {
            const uint32_t bit = directScan_++;
            if ((directPending_[bit / 32U] & (1U << (bit % 32U))) == 0U)
                continue;
            const uint32_t token = directWindowBegin_ + bit;

            if (!directAllReady_ && !StaticReady(token, directReady_))
                continue;
            dsb(DSB_DDR);
            token_ = token;
            bit_ = bit;
            PrepareSelectedToken();
            return true;
        }
        return false;
    }

    AICORE inline void PrepareSelectedToken()
    {
        // Cache the static metadata batch after Combine retires.
        // The live overlap phase uses one token's metadata.
        uint32_t metaBegin = token_, metaCount = 1U;
        metaProb_ = ubBase_ + 128U;
        metaOffset_ = 0U;
        if (fast_) {
            const uint32_t batch = tiling_->unpermuteTiling.unpermuteTokenBatch;
            const uint32_t localBegin = bit_ / batch * batch;
            metaBegin = directWindowBegin_ + localBegin;
            const uint32_t remaining = directWindowCount_ - localBegin;
            metaCount = remaining < batch ? remaining : batch;
            metaProb_ = ubBase_ + kTaskMetaBytes;
            metaOffset_ = (bit_ - localBegin) * topk_;
            if (metadataLoaded_ && directMetaBegin_ == metaBegin) {
                metadataPending_ = false;
                return;
            }
            directMetaBegin_ = metaBegin;
            metadataLoaded_ = false;
        }
        PtoLoadVector<int32_t, kUnpermuteVecTileElems>(
            ubBase_, rows_ + static_cast<uint64_t>(metaBegin) * topk_, metaCount * topk_);
        PtoLoadVector<float, kUnpermuteVecTileElems>(
            metaProb_, probs_ + static_cast<uint64_t>(metaBegin) * topk_, metaCount * topk_);
        set_flag(PIPE_MTE2, PIPE_S, static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkScalarEvent)));
        metadataPending_ = true;
    }

    AICORE inline void ConfigureLayout(bool exclusive)
    {
        fast_ = exclusive;
        ubBase_ = exclusive ? 0U : PriorityTopkLiveBase(ranks_ * experts_);
        tileCols_ = exclusive ? columns_ : PriorityTopkLiveCols(ranks_ * experts_, columns_, experts_);
        inputCount_ = exclusive ? tiling_->unpermuteTiling.unpermuteInputBufferCount : kPriorityTopkLiveInputSlots;
        const uint32_t metaBytes = exclusive ? kFastMetaBytes : kPriorityTopkMetaBytes;
        ubInput_ = ubBase_ + metaBytes;
        // The exclusive topk=6, full-row path replaces the four route
        // slots with two six-route banks, if the real UB budget permits.
        const uint64_t drainBytes =
            metaBytes + static_cast<uint64_t>(2U * (kDrainInputRows + kPriorityTopkOutputSlots) + 4U) * tileCols_;
        drainBatch_ = exclusive && topk_ == kDrainRoutes && drainBytes <= PriorityCompletionBase(experts_);
        if (drainBatch_)
            inputCount_ = kDrainBanks;
        const uint32_t inputRows = drainBatch_ ? kDrainInputRows : inputCount_;
        ubOutput_ = ubInput_ + static_cast<uint64_t>(inputRows) * 2U * tileCols_;
        ubAcc_ = ubOutput_ + static_cast<uint64_t>(kPriorityTopkOutputSlots) * 2U * tileCols_;
        if (tileCols_ == 0U || ubAcc_ + 4ULL * tileCols_ > PriorityCompletionBase(experts_))
            trap();
        inputSlot_ = 0U;
        outputSlot_ = 0U;
        liveOutstanding_ = 0U;
        for (uint32_t i = 0; i < kMaxInputs; ++i)
            inputUsed_[i] = false;
        for (uint32_t i = 0; i < kPriorityTopkOutputSlots; ++i)
            outputUsed_[i] = false;
        metadataLoaded_ = false;
    }

    AICORE inline event_t InputEvent(uint32_t slot) const
    {
        return static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkInput0Event) + slot);
    }

    AICORE inline event_t OutputEvent(uint32_t slot) const
    {
        return static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkOutput0Event) + slot);
    }

    AICORE inline uint64_t OutputUb() const { return ubOutput_ + 2ULL * tileCols_ * outputSlot_; }

    AICORE inline void BeginSlice()
    {
        slice_ = columns_ - col_ < tileCols_ ? columns_ - col_ : tileCols_;

        PtoFillUb<float, kUnpermuteVecTileElems>(ubAcc_, 0.0f, slice_);
    }

    AICORE inline void AccumulateRoute(uint32_t route)
    {
        const int32_t row = PtoGetValue<int32_t, kUnpermuteVecTileElems>(ubBase_, metaOffset_ + route);
        if (row < 0)
            return;
        const float prob = PtoGetValue<float, kUnpermuteVecTileElems>(metaProb_, metaOffset_ + route);
        const uint32_t slot = inputSlot_;
        const uint64_t ub = ubInput_ + 2ULL * tileCols_ * slot;
        const event_t event = InputEvent(slot);
        if (inputUsed_[slot])
            wait_flag(PIPE_V, PIPE_MTE2, event);
        PtoLoadVector<bfloat16_t, kUnpermuteVecTileElems>(
            ub, combine_ + static_cast<uint64_t>(row) * columns_ + col_, slice_);
        set_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        pto::PtoSetWaitFlag<PIPE_S, PIPE_V>(kPriorityTopkScalarEvent, kPriorityTopkScalarEvent);
        UnpermuteBf16Axpy(ub, ubAcc_, prob, slice_);
        set_flag(PIPE_V, PIPE_MTE2, event);
        inputUsed_[slot] = true;
        if (++inputSlot_ == inputCount_)
            inputSlot_ = 0U;
    }

    AICORE inline void IssueConvert()
    {
        const event_t event = OutputEvent(outputSlot_);
        // An earlier MTE3 store of this slot may still be running.
        // Gate only this conversion, leaving the other output slot live.
        if (outputUsed_[outputSlot_])
            wait_flag(PIPE_MTE3, PIPE_V, event);
        Fp32Tile acc(1U, slice_);
        Bf16Tile out(1U, slice_);
        pto::TASSIGN(acc, ubAcc_);
        pto::TASSIGN(out, OutputUb());
        pto::TCVT(out, acc, pto::RoundMode::CAST_RINT);
        if (fast_) {
            // No Combine remains on this lane: use the original asynchronous
            // V->MTE3 dependency rather than blocking the main scalar.
            set_flag(PIPE_V, PIPE_MTE3, event);
        } else {
            set_flag(PIPE_V, PIPE_S, static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkVectorDoneEvent)));
        }
    }

    AICORE inline void IssueStore()
    {
        if (fast_) {
            wait_flag(PIPE_V, PIPE_MTE3, OutputEvent(outputSlot_));
        } else {
            // Recheck Combine before waiting for this one converted output.
            // Never insert an unfinished low-priority V wait into MTE3.
            wait_flag(PIPE_V, PIPE_S, static_cast<event_t>(static_cast<uint32_t>(kPriorityTopkVectorDoneEvent)));
        }
        PtoStoreVector<bfloat16_t, kUnpermuteVecTileElems>(
            output_ + static_cast<uint64_t>(token_) * columns_ + col_, OutputUb(), slice_);
        set_flag(PIPE_MTE3, PIPE_V, OutputEvent(outputSlot_));
        outputUsed_[outputSlot_] = true;
        outputSlot_ ^= 1U;
        col_ += slice_;
        if (col_ == columns_)
            FinishToken();
        if (!fast_)
            ++liveOutstanding_;
    }

    AICORE inline void RetireRings()
    {
        for (uint32_t slot = 0; slot < inputCount_; ++slot) {
            if (inputUsed_[slot])
                wait_flag(PIPE_V, PIPE_MTE2, InputEvent(slot));
        }
        for (uint32_t slot = 0; slot < kPriorityTopkOutputSlots; ++slot) {
            if (outputUsed_[slot])
                wait_flag(PIPE_MTE3, PIPE_V, OutputEvent(slot));
        }
        pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_S>(kPriorityTopkScalarEvent, kPriorityTopkScalarEvent);
        pto::PtoSetWaitFlag<PIPE_V, PIPE_S>(kPriorityTopkVectorDoneEvent, kPriorityTopkVectorDoneEvent);
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(kPriorityTopkScalarEvent, kPriorityTopkScalarEvent);
        dsb(DSB_DDR);
    }

    AICORE inline void FinishToken()
    {
        directPending_[bit_ / 32U] &= ~(1U << (bit_ % 32U));
        --directPendingCount_;
        if (directPendingCount_ == 0U && directWindowBegin_ + directWindowCount_ == directEnd_)
            ended_ = true;
    }

    const __gm__ MegaMoeTilingData* tiling_ = nullptr;
    GM_ADDR workspace_ = nullptr;
    PtoRemoteWindow window_;
    __gm__ bfloat16_t* combine_ = nullptr;
    __gm__ bfloat16_t* output_ = nullptr;
    __gm__ int32_t* ids_ = nullptr;
    __gm__ int32_t* rows_ = nullptr;
    __gm__ float* probs_ = nullptr;
    int32_t epoch_ = 0;
    uint32_t columns_ = 0U, topk_ = 0U, ranks_ = 0U, experts_ = 0U;
    uint64_t ubBase_ = 0U, ubInput_ = 0U, ubOutput_ = 0U, ubAcc_ = 0U;
    uint64_t metaProb_ = 0U;
    uint32_t metaOffset_ = 0U, tileCols_ = 0U, inputCount_ = 0U;
    uint32_t inputSlot_ = 0U, outputSlot_ = 0U, liveOutstanding_ = 0U;
    bool inputUsed_[kMaxInputs] = {}, outputUsed_[kPriorityTopkOutputSlots] = {};
    uint32_t directPending_[kDirectPendingWords] = {};
    uint32_t directReady_[kMegaMoeExpertProgressMaxRanks] = {};
    uint32_t token_ = 0U, bit_ = 0U;
    uint32_t col_ = 0U, slice_ = 0U;
    uint32_t directEnd_ = 0U, directWindowBegin_ = 0U, directWindowCount_ = 0U;
    uint32_t directPendingCount_ = 0U, directScan_ = 0U, directMetaBegin_ = UINT32_MAX;
    bool directMetadataReady_ = false, directProgressValid_ = false, directAllReady_ = false;
    bool ended_ = false, fast_ = false, metadataLoaded_ = false, metadataPending_ = false;
    bool drainBatch_ = false;
};
