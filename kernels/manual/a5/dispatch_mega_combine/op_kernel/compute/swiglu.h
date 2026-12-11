/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_SWIGLU_H
#define DISPATCH_MEGA_COMBINE_SWIGLU_H

#include "kernel_operator.h"

#include <type_traits>

#include <pto/pto-inst.hpp>

#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/compute/gmm_common.h"
#include "op_kernel/compute/a8w4/a8w4_device.h"
#include "op_kernel/cv/cv_pipe.h"
#include "op_kernel/schedule/gmm_task_queue_device.h"
#include "common/const_args.hpp"
#include "op_kernel/schedule/priority_sync.h"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/schedule/gmm_schedule.hpp"
#include "op_kernel/utils/pto_vector.hpp"

constexpr uint32_t kDirectSwigluTileRows = kGmm1SwigluCvTileRows;
constexpr uint32_t kDirectSwigluInputCols = kGmm1SwigluCvOutputCols;
constexpr uint32_t kDirectSwigluStoreEvent = static_cast<uint32_t>(kPrioritySwigluEvent);

// Each FIX payload holds one interleaved gate/up pair. Forward compaction
// produces a dense BF16 tile at offset zero before quantization reuses its tail.
template <uint32_t Cols>
struct DirectSwigluLayout {
    static_assert(Cols == 64U || Cols == 128U);
    static constexpr uint32_t kElements = kDirectSwigluTileRows * Cols;
    static constexpr uint32_t kScaleElements = kElements / kMegaMoeMxGroupSize;
    static constexpr uint32_t kFp8Offset = kElements * sizeof(bfloat16_t);
    static constexpr uint32_t kE8Offset = kFp8Offset + kElements;
    static constexpr uint32_t kMaxOffset = kE8Offset + kScaleElements;
    static constexpr uint32_t kScalingOffset = kMaxOffset + kScaleElements * sizeof(bfloat16_t);
    static constexpr uint32_t kEnd = kScalingOffset + kScaleElements * sizeof(bfloat16_t);

    // DINTLV reads full 512-byte windows. All maximum spans are integral
    // windows and the tail window of a shorter tile stays in the same span.
    static_assert(kFp8Offset % 512U == 0U && kElements % 512U == 0U);
    static_assert(kScaleElements % 512U == 0U);
    static_assert(kEnd + 512U <= kGmm1SwigluCvSlotBytes);

    using Src = pto::Tile<
        pto::TileType::Vec, bfloat16_t, kDirectSwigluTileRows, Cols, pto::BLayout::RowMajor, pto::DYNAMIC, pto::DYNAMIC,
        pto::SLayout::NoneBox, 512, pto::PadValue::Zero>;
    using Fp8 = pto::Tile<
        pto::TileType::Vec, int8_t, kDirectSwigluTileRows, Cols, pto::BLayout::RowMajor, pto::DYNAMIC, pto::DYNAMIC,
        pto::SLayout::NoneBox, 512, pto::PadValue::Zero>;
    using E8 = pto::Tile<
        pto::TileType::Vec, uint8_t, 1, kScaleElements, pto::BLayout::RowMajor, pto::DYNAMIC, pto::DYNAMIC,
        pto::SLayout::NoneBox, 512, pto::PadValue::Zero>;
    using Scale = pto::Tile<
        pto::TileType::Vec, bfloat16_t, 1, kScaleElements, pto::BLayout::RowMajor, pto::DYNAMIC, pto::DYNAMIC>;
};

static_assert(kGmm1SwigluCvBufferOffset == 0U);
static_assert(kGmm1SwigluCvBufferBytes == 128U * 1024U);
static_assert(DirectSwigluLayout<128U>::kEnd == 101U * 1024U);

template <uint32_t Cols, typename DstTile>
__tf__ AICORE inline void DirectSwigluActivate(
    typename DstTile::TileDType __out__ dstData, Gmm1SwigluCvPairTile::TileDType __in__ pairData, uint32_t rows)
{
    __ubuf__ bfloat16_t* dst = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(dstData));
    __ubuf__ bfloat16_t* pair = reinterpret_cast<__ubuf__ bfloat16_t*>(__cce_get_tile_ptr(pairData));
    constexpr uint32_t kFp32VectorElems = 64U;
    constexpr uint16_t parts = static_cast<uint16_t>(Cols / kFp32VectorElems);
    __VEC_SCOPE__
    {
        pto::RegTensor<bfloat16_t> firstBf16, secondBf16, outBf16;
        pto::RegTensor<float> firstFp32, secondFp32, negFp32, expFp32, denominatorFp32, siluFp32, outFp32;
        uint32_t bf16Count = 2U * kFp32VectorElems;
        uint32_t fp32Count = kFp32VectorElems;
        pto::MaskReg bf16Mask = pto::CreatePredicate<bfloat16_t>(bf16Count);
        pto::MaskReg mask = pto::CreatePredicate<float>(fp32Count);
        // FIX always strides 256 BF16 values, even when it writes a 128-column tail.
        // Compact in increasing row order so stores can only overwrite consumed inputs.
        for (uint16_t row = 0U; row < static_cast<uint16_t>(rows); ++row) {
            for (uint16_t part = 0U; part < parts; ++part) {
                uint32_t col = static_cast<uint32_t>(part) * kFp32VectorElems;
                uint32_t first = static_cast<uint32_t>(row) * kDirectSwigluInputCols + col;
                uint32_t second = first + Cols;
                uint32_t out = static_cast<uint32_t>(row) * Cols + col;
                vlds(firstBf16, pair, first, UNPK_B16);
                vlds(secondBf16, pair, second, UNPK_B16);
                vcvt(firstFp32, firstBf16, bf16Mask, PART_EVEN);
                vcvt(secondFp32, secondBf16, bf16Mask, PART_EVEN);
                vmuls(negFp32, firstFp32, -1.0f, mask, MODE_ZEROING);
                vexp(expFp32, negFp32, mask, MODE_ZEROING);
                vadds(denominatorFp32, expFp32, 1.0f, mask, MODE_ZEROING);
                vdiv(siluFp32, firstFp32, denominatorFp32, mask, MODE_ZEROING);
                vmul(outFp32, siluFp32, secondFp32, mask, MODE_ZEROING);
                vcvt(outBf16, outFp32, mask, ROUND_R, RS_DISABLE, PART_EVEN);
                vsts(outBf16, dst, out, PK_B32, mask);
            }
        }
    }
}

template <uint32_t Cols, typename DataTile, typename ScaleTile>
__tf__ AICORE inline void DirectSwigluStore(
    __gm__ int8_t* dataDst, __gm__ uint8_t* scaleDst, typename DataTile::TileDType __in__ dataTile,
    typename ScaleTile::TileDType __in__ scaleTile, uint32_t rows, uint32_t dataLeadingDim, uint32_t scaleLeadingDim)
{
    __ubuf__ int8_t* dataSrc = reinterpret_cast<__ubuf__ int8_t*>(__cce_get_tile_ptr(dataTile));
    __ubuf__ uint8_t* scaleSrc = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(scaleTile));
    constexpr uint32_t scaleCols = Cols / kMegaMoeMxGroupSize;
    copy_ubuf_to_gm_align_v2(dataDst, dataSrc, 0, rows, Cols, 0, dataLeadingDim, Cols);
    copy_ubuf_to_gm_align_v2(scaleDst, scaleSrc, 0, rows, scaleCols, 0, scaleLeadingDim, scaleCols);
}

template <typename InputElement>
class Swiglu {
public:
    AICORE inline void Init(GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData);
    AICORE inline void ProcessFixed(uint32_t groupLocalId, uint32_t groupSize);
    AICORE inline void InitPriority(uint32_t core, uint32_t cores);
    AICORE inline bool PollPriority();
    AICORE inline bool PriorityDone() const { return priorityDone_; }

private:
    AICORE inline uint32_t CoreLoops(uint32_t currentM) const { return GmmCommonCoreLoops(currentM, outputN_); }

    AICORE inline uint32_t StartLoopIdx(uint32_t startCoreIdx) const
    {
        return GmmCommonStartLoopIdx(coreIdx_, coreNum_, startCoreIdx);
    }

    AICORE inline GmmCommonTileInfo BuildPairTileInfo(uint32_t currentM, uint32_t loopIdx) const
    {
        return GmmCommonBuildTileInfo(currentM, outputN_, loopIdx);
    }

    template <uint32_t Cols>
    AICORE inline void ActivateQuantizeAndStore(uint32_t globalRow, uint32_t globalCol, uint32_t rows) const
    {
        using Layout = DirectSwigluLayout<Cols>;
        using Src = typename Layout::Src;
        using Fp8 = typename Layout::Fp8;
        using E8 = typename Layout::E8;
        using Scale = typename Layout::Scale;
        Gmm1SwigluCvPairTile pair(rows, 2U * Cols);
        Src src(rows, Cols);
        pto::TASSIGN(pair, kGmm1SwigluCvBufferOffset);
        pto::TASSIGN(src, kGmm1SwigluCvBufferOffset);
        DirectSwigluActivate<Cols, Src>(src.data(), pair.data(), rows);

        const uint32_t scales = rows * (Cols / kMegaMoeMxGroupSize);
        Fp8 fp8(rows, Cols);
        E8 e8(1U, scales);
        Scale maxTile(1U, scales), scaling(1U, scales);
        pto::TASSIGN(fp8, Layout::kFp8Offset);
        pto::TASSIGN(e8, Layout::kE8Offset);
        pto::TASSIGN(maxTile, Layout::kMaxOffset);
        pto::TASSIGN(scaling, Layout::kScalingOffset);
        pto::TQUANT<pto::QuantType::MXFP8, Fp8, Src, E8, Scale, Scale, pto::QuantScaleAlg::OCP>(
            fp8, src, &e8, &maxTile, &scaling);

        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kDirectSwigluStoreEvent));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(kDirectSwigluStoreEvent));
        __gm__ int8_t* dataDst =
            reinterpret_cast<__gm__ int8_t*>(gmSwigluAPtr_) + static_cast<uint64_t>(globalRow) * outputN_ + globalCol;
        __gm__ uint8_t* scaleDst = reinterpret_cast<__gm__ uint8_t*>(gmSwigluScalePtr_) +
                                   static_cast<uint64_t>(globalRow) * ScaleCols() + globalCol / kMegaMoeMxGroupSize;
        DirectSwigluStore<Cols, Fp8, E8>(dataDst, scaleDst, fp8.data(), e8.data(), rows, outputN_, ScaleCols());
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kDirectSwigluStoreEvent));
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(kDirectSwigluStoreEvent));
    }

    AICORE inline void ComputeDirectPayload(uint32_t globalRow, uint32_t pairN, uint32_t pairCol, uint32_t rows) const
    {
        const uint32_t cols = pairN / 2U;
        // N/2 is a multiple of 128: each pair has 128 or 256 columns.
        for (uint32_t part = 0U; part < 2U; ++part) {
            Gmm1SwigluConsumerWait();

            {
                const uint32_t col = pairCol + part * cols;
                if (cols == 128U) {
                    ActivateQuantizeAndStore<128U>(globalRow, col, rows);
                } else {
                    ActivateQuantizeAndStore<64U>(globalRow, col, rows);
                }
            }
            // Both GM stores for this pair precede its free credit.
            Gmm1SwigluConsumerRelease();
        }
    }

    AICORE inline void ConsumeDirectWave0() const
    {
        const __gm__ MegaMoeFixedGroupTiling& fixed = tilingData_->fixedGroupTiling;
        const uint32_t participantCount = fixed.physicalAicNum;
        uint32_t groupBase = 0U;
        MegaMoeCoreTileBalancer tileBalancer;
        SetCoreTileBalancerRange(tileBalancer, 0U, participantCount);
        for (uint32_t expert = 0U; expert < fixed.gmm1FirstWaveEnd; ++expert) {
            const uint32_t currentM = MoeCurrentMRaw(cumsumMMPtr_, rankSize_, expert);
            const uint32_t coreLoops = CoreLoops(currentM);
            const uint32_t startCoreIdx = SelectCoreTileStart(tileBalancer, coreLoops);
            const uint32_t startLoopIdx = StartLoopIdx(startCoreIdx);
            for (uint32_t loopIdx = startLoopIdx; loopIdx < coreLoops; loopIdx += participantCount) {
                const GmmCommonTileInfo tileInfo = BuildPairTileInfo(currentM, loopIdx);
                ComputeDirectPayload(
                    groupBase + tileInfo.blockRowStart, tileInfo.actualN, tileInfo.blockColStart, tileInfo.actualM);
                PublishGmm2InputExpertTileReady(expert);
            }
            groupBase += currentM;
            CommitCoreTileAssignment(tileBalancer, startCoreIdx, coreLoops);
        }
        dsb(DSB_DDR);
    }

    AICORE inline uint32_t ScaleCols() const { return outputN_ / kMegaMoeMxGroupSize; }

    AICORE inline void PublishGmm2InputExpertTileReady(uint32_t expert) const
    {
        const __gm__ MegaMoeGmmQueueTiling& queue = tilingData_->gmmSchedulerTiling.gmm2;
        __gm__ int32_t* slot = GmmExpertDependencySlot(workspaceGM_, queue, expert);
        // Do not let the scalar counter overtake the SwiGLU GM stores.
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_S>(kPrioritySwigluEvent, kPrioritySwigluEvent);
        dsb(DSB_DDR);
        (void)atomicAdd(slot, 1);
    }

    AICORE inline void ProcessHybrid();

    AICORE inline bool NextPriorityTask();
    uint32_t priorityControlIndex_ = 0U;
    GmmCvTaskInferenceCache priorityInference_;
    MegaMoeCoreTileBalancer priorityBalancer_;
    MegaMoeGmmTask priorityTask_;
    GmmCommonTileInfo priorityTile_;
    __gm__ uint32_t* priorityPayload_ = nullptr;
    __gm__ uint32_t* priorityControl_ = nullptr;
    uint32_t priorityPayloadSeq_ = 1U;
    uint32_t priorityWaveEnd_ = 0U;
    uint32_t priorityExpert_ = 0U;
    uint32_t priorityGroupBase_ = 0U;
    uint32_t priorityCurrentM_ = 0U;
    uint32_t priorityLoops_ = 0U;
    uint32_t priorityStartCore_ = 0U;
    uint32_t priorityLoop_ = 0U;
    uint32_t priorityPart_ = 0U;
    bool priorityMetadataReady_ = false;
    bool priorityExpertPrepared_ = false;
    bool priorityHasTask_ = false;
    bool priorityDone_ = false;

    GM_ADDR workspaceGM_ = nullptr;
    const __gm__ MegaMoeTilingData* tilingData_ = nullptr;
    __gm__ float8_e4m3_t* gmSwigluAPtr_ = nullptr;
    __gm__ float8_e8m0_t* gmSwigluScalePtr_ = nullptr;
    __gm__ int32_t* cumsumMMPtr_ = nullptr;
    uint32_t outputN_ = 0U;
    uint32_t expertPerRank_ = 0U;
    uint32_t rankSize_ = 0U;
    uint32_t coreIdx_ = 0U;
    uint32_t coreNum_ = 1U;
};

template <typename InputElement>
AICORE inline void Swiglu<InputElement>::Init(GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    static_assert(std::is_same_v<InputElement, bfloat16_t>, "MXFP8 SwiGLU requires BF16 GMM output");
    workspaceGM_ = workspaceGM;
    tilingData_ = tilingData;
    outputN_ = tilingData_->megaMoeInfo.N / 2U;
    expertPerRank_ = tilingData_->megaMoeInfo.expertPerRank;
    rankSize_ = tilingData_->runtimeInfo.rankSize;

    gmSwigluAPtr_ = reinterpret_cast<__gm__ float8_e4m3_t*>(workspaceGM_ + tilingData_->swigluTiling.gmSwigluAOffset);
    gmSwigluScalePtr_ =
        reinterpret_cast<__gm__ float8_e8m0_t*>(workspaceGM_ + tilingData_->swigluTiling.gmSwigluScaleOffset);
    cumsumMMPtr_ = reinterpret_cast<__gm__ int32_t*>(workspaceGM_ + tilingData_->frontReorderTiling.cumsumMMOffset);
}

template <typename InputElement>
AICORE inline void Swiglu<InputElement>::ProcessFixed(uint32_t groupLocalId, uint32_t groupSize)
{
    coreIdx_ = groupLocalId;
    coreNum_ = groupSize;
    ProcessHybrid();
}

template <typename InputElement>
AICORE inline void Swiglu<InputElement>::ProcessHybrid()
{
    WaitEpochAcquire(
        FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncFrontMetadataReadySlot),
        kMegaMoeFixedFrontMetadataReadyMarker);

    ConsumeDirectWave0();
    uint32_t controlIndex = 0U;

    GmmCvTaskInferenceCache inferenceCache;
    while (true) {
        const uint32_t control = Gmm1CvControl::Read(controlIndex);
        ++controlIndex;
        if (IsGmmStageEndControl(control)) {
            break;
        }
        const MegaMoeGmmTask task = InferGmmCvTask(control, cumsumMMPtr_, rankSize_, inferenceCache);
        const GmmCommonTileInfo tileInfo =
            GmmCommonBuildTileInfoFromCoord(task.currentM, outputN_, task.blockM, task.blockN);
        ComputeDirectPayload(
            task.expertBase + tileInfo.blockRowStart, tileInfo.actualN, tileInfo.blockColStart, tileInfo.actualM);
        PublishGmm2InputExpertTileReady(task.expert);
    }
    dsb(DSB_DDR);
}

template <typename InputElement>
AICORE inline void Swiglu<InputElement>::InitPriority(uint32_t core, uint32_t cores)
{
    coreIdx_ = core;
    coreNum_ = cores;
    const auto& fixed = tilingData_->fixedGroupTiling;
    priorityWaveEnd_ =
        tilingData_->dispatchTiling.gmm1InputStrideBytes != 0U ? fixed.gmm1FullAicEnd : fixed.gmm1FirstWaveEnd;
    SetCoreTileBalancerRange(priorityBalancer_, 0U, cores);
    priorityPayload_ = PriorityCvAt(workspaceGM_, tilingData_, core, PriorityCvKind::Gmm1Payload);
    priorityControl_ = PriorityCvAt(workspaceGM_, tilingData_, core, PriorityCvKind::Gmm1Control);
    priorityMetadataReady_ = !EarlyLocalCount(tilingData_);
    if (priorityMetadataReady_)
        WaitEpochAcquire(
            FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncFrontMetadataReadySlot),
            kMegaMoeFixedFrontMetadataReadyMarker);
}

template <typename InputElement>
AICORE inline bool Swiglu<InputElement>::NextPriorityTask()
{
    while (priorityExpert_ < priorityWaveEnd_) {
        if (!priorityExpertPrepared_) {
            priorityCurrentM_ = MoeCurrentMRaw(cumsumMMPtr_, rankSize_, priorityExpert_);
            priorityLoops_ = CoreLoops(priorityCurrentM_);
            priorityStartCore_ = SelectCoreTileStart(priorityBalancer_, priorityLoops_);
            priorityLoop_ = StartLoopIdx(priorityStartCore_);
            priorityExpertPrepared_ = true;
        }
        if (priorityLoop_ < priorityLoops_) {
            priorityTask_.expert = priorityExpert_;
            priorityTask_.expertBase = priorityGroupBase_;
            priorityTask_.currentM = priorityCurrentM_;
            priorityTile_ = BuildPairTileInfo(priorityCurrentM_, priorityLoop_);
            priorityLoop_ += coreNum_;
            return true;
        }
        priorityGroupBase_ += priorityCurrentM_;
        CommitCoreTileAssignment(priorityBalancer_, priorityStartCore_, priorityLoops_);
        ++priorityExpert_;
        priorityExpertPrepared_ = false;
    }
    if (!PriorityCvReady(priorityControl_, priorityControlIndex_ + 1U))
        return false;
    const uint32_t control = Gmm1CvControl::Read(priorityControlIndex_);
    ++priorityControlIndex_;
    if (IsGmmStageEndControl(control)) {
        dsb(DSB_DDR);
        priorityDone_ = true;
        return false;
    }
    priorityTask_ = InferGmmCvTask(control, cumsumMMPtr_, rankSize_, priorityInference_);
    priorityTile_ =
        GmmCommonBuildTileInfoFromCoord(priorityTask_.currentM, outputN_, priorityTask_.blockM, priorityTask_.blockN);
    return true;
}

template <typename InputElement>
AICORE inline bool Swiglu<InputElement>::PollPriority()
{
    if (priorityDone_)
        return false;
    if (!priorityMetadataReady_) {
        // Until the authoritative Cumsum is published, let the AIV1 service
        // loop make Dispatch progress instead of blocking in InitPriority.
        auto* slot = FixedSyncSlot(workspaceGM_, tilingData_, kMegaMoeFixedSyncFrontMetadataReadySlot);
        if (ld_dev(const_cast<__gm__ int32_t*>(slot), 0) < kMegaMoeFixedFrontMetadataReadyMarker)
            return false;
        dsb(DSB_DDR);
        priorityMetadataReady_ = true;
    }
    if (!priorityHasTask_) {
        priorityHasTask_ = NextPriorityTask();
        if (!priorityHasTask_)
            return priorityDone_;
        priorityPart_ = 0U;
    }
    if (!PriorityCvReady(priorityPayload_, priorityPayloadSeq_))
        return false;
    const uint32_t rows = priorityTile_.actualM;
    const uint32_t cols = priorityTile_.actualN / 2U;
    const uint32_t row = priorityTask_.expertBase + priorityTile_.blockRowStart;
    const uint32_t col = priorityTile_.blockColStart + priorityPart_ * cols;
    if (A8W4Enabled(tilingData_)) {
        // FIX wrote a BF16 interleaved pair into a bounded per-core GM
        // slot. The same CV credit protects the slot; MTE2 waits for
        // actual completion, and the independent SwiGLU event orders V.
        wait_intra_block(PIPE_MTE2, kGmm1SwigluCvReadyFlag);
        const uint32_t pitch = kGmm1SwigluCvOutputCols * sizeof(bfloat16_t);
        pto_copy_gm_to_ubuf_align_v2(
            reinterpret_cast<__ubuf__ uint8_t*>(kGmm1SwigluCvBufferOffset),
            reinterpret_cast<__gm__ uint8_t*>(A8W4Gmm1OutputAt(workspaceGM_, tilingData_, coreIdx_)), 0, rows,
            2U * cols * sizeof(bfloat16_t), 0, 0, false, 0, pitch, pitch);
        pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_V>(kPrioritySwigluEvent, kPrioritySwigluEvent);
    } else {
        Gmm1SwigluConsumerWait();
    }

    {
        if (cols == 128U)
            ActivateQuantizeAndStore<128U>(row, col, rows);
        else
            ActivateQuantizeAndStore<64U>(row, col, rows);
    }
    Gmm1SwigluConsumerRelease();
    ++priorityPayloadSeq_;
    if (++priorityPart_ == 2U) {
        PublishGmm2InputExpertTileReady(priorityTask_.expert);
        priorityHasTask_ = false;
    }
    return true;
}

#endif // DISPATCH_MEGA_COMBINE_SWIGLU_H
