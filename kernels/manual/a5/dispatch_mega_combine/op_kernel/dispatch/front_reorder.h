/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_FRONT_REORDER_H
#define DISPATCH_MEGA_COMBINE_FRONT_REORDER_H

#include "kernel_operator.h"

#include <type_traits>

#include <pto/pto-inst.hpp>

#include "op_kernel/schedule/aicpu_device.h"
#include "common/dispatch_mega_combine_tiling.h"
#include "op_kernel/utils/common_helpers.hpp"
#include "common/const_args.hpp"
#include "common/layout/memory_layout.hpp"
#include "op_kernel/comm/hccl_window.hpp"
#include "op_kernel/comm/mega_moe_urma.hpp"
#include "op_kernel/schedule/mega_expert_sync.hpp"
#include "op_kernel/utils/pto_vector.hpp"
#include "op_kernel/comm/window_layout.hpp"

constexpr uint32_t kFrontMaskMaxBatchRoutes = 24576U;
constexpr uint32_t kFrontMaskMaxBatchBytes = kFrontMaskMaxBatchRoutes / 8U;
constexpr uint32_t kFrontBufferNum = kFrontQuantBufferNum;
constexpr uint16_t kFrontTokenDataReadyEvent = 8U;
constexpr uint32_t kFrontMaskMaxBufferCount = 6U;
constexpr uint32_t kFrontQuantMaxRecordBytes =
    ((kFrontQuantMaxCols + 256U - 1U) / 256U) * 256U + ((kFrontQuantMaxScaleCols + 32U - 1U) / 32U) * 32U;
constexpr uint32_t kFrontMaskRoutesPerStoreBlock = kMegaMoeFrontMaskCountRecordBytes * 8U;
constexpr uint64_t kFrontMaskSrcUbBase = 0U;
constexpr uint64_t kFrontMaskSrcUbStride = static_cast<uint64_t>(kFrontMaskMaxBatchRoutes) * sizeof(int32_t);
constexpr uint64_t kFrontMaskUbBase = 2U * kFrontMaskSrcUbStride;
constexpr uint64_t kFrontMaskUbStride = kFrontMaskMaxBatchBytes;
constexpr uint64_t kFrontMaskCountUb = kFrontMaskUbBase + kFrontMaskMaxBufferCount * kFrontMaskUbStride;
constexpr uint64_t kFrontBatchCountUb = kFrontMaskCountUb + kMegaMoeFrontMaskCountRecordBytes;
// W4 uses the compact path exclusively; the bitmap/URMA path retains
// the original E<=32 capacity and UB footprint.
constexpr uint32_t kFrontBitmapMaxExperts = kMegaMoeExpertProgressMaxRanks * 32U;
constexpr uint32_t kFrontBatchCountMaxExperts = kMegaMoeExpertProgressMaxRanks * kMegaMoeFixedMaxExperts;

using FrontMaskSrcTile =
    pto::Tile<pto::TileType::Vec, int32_t, 1, kFrontMaskMaxBatchRoutes, pto::BLayout::RowMajor, -1, -1>;
using FrontMaskDstTile =
    pto::Tile<pto::TileType::Vec, uint8_t, 1, kFrontMaskMaxBatchBytes, pto::BLayout::RowMajor, -1, -1>;
using FrontQuantSrcTile = pto::Tile<
    pto::TileType::Vec, bfloat16_t, 1, kFrontQuantMaxCols, pto::BLayout::RowMajor, -1, -1, pto::SLayout::NoneBox, 512,
    pto::PadValue::Zero>;
using FrontQuantFp8Tile = pto::Tile<
    pto::TileType::Vec, int8_t, 1, kFrontQuantMaxCols, pto::BLayout::RowMajor, -1, -1, pto::SLayout::NoneBox, 512,
    pto::PadValue::Zero>;
using FrontQuantE8Tile = pto::Tile<
    pto::TileType::Vec, uint8_t, 1, kFrontQuantMaxScaleCols, pto::BLayout::RowMajor, -1, -1, pto::SLayout::NoneBox, 512,
    pto::PadValue::Zero>;
using FrontQuantBf16ScaleTile =
    pto::Tile<pto::TileType::Vec, bfloat16_t, 1, kFrontQuantMaxScaleCols, pto::BLayout::RowMajor, -1, -1>;
using FrontQuantRecordTile =
    pto::Tile<pto::TileType::Vec, uint8_t, 1, kFrontQuantMaxRecordBytes, pto::BLayout::RowMajor, -1, -1>;

static_assert(kMegaMoeFrontMaskCountRecordBytes == UB_ALIGN);
static_assert(kFrontMaskMaxBatchRoutes % kFrontMaskRoutesPerStoreBlock == 0U);
static_assert(kFrontBatchCountUb + static_cast<uint64_t>(kFrontBitmapMaxExperts) * sizeof(int32_t) <= A5_MAIN_UB_SIZE);

// Compact Front scans small route batches once per owning AIV. Two output slots
// let MTE3 send one expert's list while Vector selects the next expert's list.
constexpr uint32_t kFrontCompactBatchRoutes = 2048U;
constexpr uint32_t kFrontCompactSlots = 2U;
constexpr uint64_t kFrontCompactOutputUb = kFrontCompactBatchRoutes * sizeof(int32_t);

template <typename Index>
__tf__ AICORE void SelectCompactFrontRoutes(
    uint64_t outputUb, uint64_t countUb, uint32_t routeBegin, uint32_t validRoutes, int32_t expert)
{
    constexpr uint32_t idsPerVector = CCE_VL / sizeof(int32_t);
    constexpr uint32_t indicesPerVector = CCE_VL / sizeof(Index);
    using IndexVector = std::conditional_t<sizeof(Index) == 2U, vector_s16, vector_s32>;
    using UnsignedVector = std::conditional_t<sizeof(Index) == 2U, vector_u16, vector_u32>;
    using UnsignedIndex = std::make_unsigned_t<Index>;
    __ubuf__ int32_t* ids = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ UnsignedIndex* out = reinterpret_cast<__ubuf__ UnsignedIndex*>(outputUb);
    __ubuf__ uint32_t* count = reinterpret_cast<__ubuf__ uint32_t*>(countUb);
    const uint16_t repeats = static_cast<uint16_t>((validRoutes + indicesPerVector - 1U) / indicesPerVector);
    __VEC_SCOPE__
    {
        vector_align storeState;
        IndexVector slots;
        IndexVector selected;
        vector_s32 id;
        uint32_t remaining = validRoutes;
        sprclr(SPR_AR);
        for (uint16_t repeat = 0U; repeat < repeats; ++repeat) {
            const uint32_t offset = static_cast<uint32_t>(repeat) * indicesPerVector;
            vector_bool active = plt_b32(remaining, POST_UPDATE);
            vector_bool mask;
            vlds(id, ids, offset, NORM);
            vcmps_eq(mask, id, expert, active);
            if constexpr (sizeof(Index) == 2U) {
                // Combine two 64-lane int32 predicates into the 128-lane int16 predicate.
                vector_bool upper, discarded;
                active = plt_b32(remaining, POST_UPDATE);
                vlds(id, ids, offset + idsPerVector, NORM);
                vcmps_eq(upper, id, expert, active);
                pdintlv_b16(mask, discarded, mask, upper);
            }
            vci(slots, static_cast<Index>(routeBegin + offset), INC_ORDER);
            vsqz(selected, slots, mask, MODE_STORED);
            vstur(storeState, (UnsignedVector)selected, out, POST_UPDATE);
        }
        vstar(storeState, out);
        sprsts(SPR_AR, count, 0);
    }
}

constexpr uint32_t kOpsSmallFrontExperts = 6U;
constexpr uint64_t kOpsSmallIndexUb = 512U;
constexpr uint64_t kOpsSmallRouteRingUb = 1024U;
constexpr uint64_t kOpsSmallRouteSlotBytes = CCE_VL;
constexpr uint64_t kOpsSmallSqueezeCountUb = kOpsSmallRouteRingUb + kOpsSmallFrontExperts * kOpsSmallRouteSlotBytes;
constexpr uint64_t kOpsSmallCountTableUb = kOpsSmallSqueezeCountUb + 256U;

__tf__ AICORE void CreateOpsSmallRouteIndices()
{
    __ubuf__ int16_t* dst = reinterpret_cast<__ubuf__ int16_t*>(kOpsSmallIndexUb);
    __VEC_SCOPE__
    {
        vector_s16 slots;
        vci(slots, 0, INC_ORDER);
        vsts(slots, dst, 0U, NORM_B16, pset_b16(PAT_ALL));
    }
}

__tf__ AICORE void SelectOpsSmallExpertRoutes(uint64_t outputUb, uint32_t validRoutes, int32_t expert)
{
    __ubuf__ int32_t* ids = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ int16_t* indices = reinterpret_cast<__ubuf__ int16_t*>(kOpsSmallIndexUb);
    __ubuf__ uint16_t* dst = reinterpret_cast<__ubuf__ uint16_t*>(outputUb);
    __ubuf__ uint32_t* count = reinterpret_cast<__ubuf__ uint32_t*>(kOpsSmallSqueezeCountUb);
    __VEC_SCOPE__
    {
        vector_s32 lo, hi;
        vector_s16 slots, selected;
        vector_bool lower, upper, discarded;
        vector_align storeState;
        uint32_t remaining = validRoutes;
        vector_bool loActive = plt_b32(remaining, POST_UPDATE);
        vector_bool hiActive = plt_b32(remaining, POST_UPDATE);
        vlds(lo, ids, 0U, NORM);
        vlds(hi, ids, CCE_VL / sizeof(int32_t), NORM);
        vlds(slots, indices, 0U, NORM);
        vcmps_eq(lower, lo, expert, loActive);
        vcmps_eq(upper, hi, expert, hiActive);
        pdintlv_b16(lower, discarded, lower, upper);
        sprclr(SPR_AR);
        vsqz(selected, slots, lower, MODE_STORED);
        vstur(storeState, (vector_u16)selected, dst, POST_UPDATE);
        vstar(storeState, dst);
        sprsts(SPR_AR, count, 0);
    }
}

__tf__ AICORE void TagOpsSmallFrontCounts(uint32_t tag)
{
    __ubuf__ uint32_t* counts = reinterpret_cast<__ubuf__ uint32_t*>(kOpsSmallCountTableUb);
    __VEC_SCOPE__
    {
        vector_u32 value, tagReg;
        uint32_t remaining = kOpsSmallFrontExperts;
        vector_bool active = plt_b32(remaining, POST_UPDATE);
        vlds(value, counts, 0U, NORM);
        vbr(tagReg, tag);
        vor(value, value, tagReg, active, MODE_ZEROING);
        vsts(value, counts, 0U, NORM_B32, active);
    }
}

template <typename InputElement>
class FrontMaskPull {
public:
    AICORE inline void Init(
        GM_ADDR xGM, GM_ADDR expertIdGM, GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
    {
        static_assert(std::is_same_v<InputElement, bfloat16_t>, "MXFP8 Front requires BF16 input");
        xPtr_ = reinterpret_cast<__gm__ InputElement*>(xGM);
        expertIdPtr_ = reinterpret_cast<__gm__ int32_t*>(expertIdGM);
        workspaceGM_ = workspaceGM;
        tilingData_ = tilingData;

        const __gm__ MegaMoeInfo& info = tilingData_->megaMoeInfo;
        problemM_ = info.M;
        problemK_ = info.K;
        expertPerRank_ = info.expertPerRank;
        expertNum_ = tilingData_->frontReorderTiling.expertNum;
        routeElems_ = tilingData_->frontReorderTiling.routeElems;
        rank_ = tilingData_->runtimeInfo.rank;
        rankSize_ = tilingData_->runtimeInfo.rankSize;
        coreIdx_ = get_block_idx() + get_subblockid() * get_block_num();
        coreNum_ = get_block_num() * get_subblockdim();

        remoteWindow_.Init(reinterpret_cast<GM_ADDR>(tilingData_->runtimeInfo.remoteWindowContext));
        if (MegaMoeUrmaEnabled(tilingData_))
            urmaTransport_.InitForSubmission(tilingData_);
        peerMemoryLayout_.Init(tilingData_->frontReorderTiling);
        sourceTokenRecords_ = reinterpret_cast<__gm__ int8_t*>(remoteWindow_.LocalBase());
    }

    AICORE inline void Process()
    {
        QuantizeSourceTokens();
        const bool tagged = tilingData_->frontReorderTiling.opsFrontCountSlots != 0U;
        if (tagged) {
            // All AIVs, including empty token owners, notify on MTE3 behind
            // their quantized token writes. Do not wait here: route selection
            // and sends may overlap other lanes' quantization.
            ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0U, kFrontTokenDataReadyEvent));
        }
        BuildAndPushRouteMasks();
        if (tagged)
            return; // Count carries the input readiness, no peer barrier.
        pipe_barrier(PIPE_ALL);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        if (MegaMoeUrmaEnabled(tilingData_)) {
            ExchangeUrmaFront();
            if (coreIdx_ == 0U)
                remoteWindow_.PrepareFrontReadyEpoch();
            pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        } else {
            remoteWindow_.CrossRankFrontSync(coreIdx_, coreNum_);
        }
    }

private:
    AICORE inline void BuildUrmaPreSum() const
    {
        const auto& multi = tilingData_->multiServerTiling;
        // Source prefix is published before the AICPU waits for Front.
        // Reuse count UB after Front's route stores have drained.
        WaitAicpuSourcePrefix(tilingData_);
        __gm__ int32_t* sourcePrefix =
            reinterpret_cast<__gm__ int32_t*>(workspaceGM_ + tilingData_->frontReorderTiling.sourcePrefixOffset);
        PtoLoadVector<int32_t, kFrontBitmapMaxExperts>(kFrontBatchCountUb, sourcePrefix, expertNum_);
        pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
        for (uint32_t dst = 0U; dst < rankSize_; ++dst) {
            __gm__ uint32_t* preSum = reinterpret_cast<__gm__ uint32_t*>(
                urmaTransport_.MetadataSendBlock(dst) + multi.metadataPreSumOffsetBytes);
            for (uint32_t e = 0U; e < expertPerRank_; ++e) {
                const uint32_t prefix = static_cast<uint32_t>(
                    PtoGetValue<int32_t, kFrontBitmapMaxExperts>(kFrontBatchCountUb, dst * expertPerRank_ + e));
                st_dev(prefix, preSum + e, 0);
            }
        }
        dsb(DSB_DDR);
    }

    AICORE inline void ExchangeUrmaFront() const
    {
        if (coreIdx_ == 0U)
            BuildUrmaPreSum();
        pipe_barrier(PIPE_ALL);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        if (get_subblockid() == 0U) {
            const uint32_t owners = tilingData_->fixedGroupTiling.physicalAicNum;
            for (uint32_t peer = get_block_idx(); peer < rankSize_; peer += owners) {
                if (peer == rank_)
                    continue;
                urmaTransport_.SendMetadataToPeer(peer);
            }
            for (uint32_t server = 0U; server < urmaTransport_.ServerNum(); ++server) {
                const uint32_t relay = urmaTransport_.RelayRankForTargetServer(server);
                if (server == urmaTransport_.ServerId() || !urmaTransport_.IsPeerOwner(relay))
                    continue;
                urmaTransport_.SendDenseRelayToTargetServer(server);
            }
        }
        // Every owner drains its own events before the coordinator GETs completion on its own queue.
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
        if (coreIdx_ == 0U) {
            urmaTransport_.MarkLocalFrontDone();
            urmaTransport_.WaitAllFrontDoneByGet();
            // Keep the [source-rank][local-expert] preSum layout for all existing consumers.
            __gm__ uint32_t* dst = reinterpret_cast<__gm__ uint32_t*>(
                remoteWindow_.LocalBase() + tilingData_->frontReorderTiling.preSumBeforeRankPeerOffset);
            __gm__ uint32_t* rawCounts = reinterpret_cast<__gm__ uint32_t*>(
                remoteWindow_.LocalBase() + tilingData_->frontReorderTiling.expertCountPeerOffset);
            for (uint32_t src = 0U; src < rankSize_; ++src) {
                for (uint32_t e = 0U; e < expertPerRank_; ++e) {
                    const auto& multi = tilingData_->multiServerTiling;
                    const uint32_t count = ld_dev(
                        reinterpret_cast<__gm__ uint32_t*>(
                            urmaTransport_.MetadataBlockForSource(src) + multi.metadataCountOffsetBytes) +
                            e,
                        0);
                    st_dev(count, rawCounts + static_cast<uint64_t>(e) * rankSize_ + src, 0);
                    st_dev(
                        ld_dev(reinterpret_cast<__gm__ uint32_t*>(urmaTransport_.MetadataPreSum(src, e)), 0),
                        dst + src * expertPerRank_ + e, 0);
                }
            }
            dsb(DSB_DDR);
        }
        pipe_barrier(PIPE_ALL);
        pto::SYNCALL<pto::SyncCoreType::AIVOnly>();
    }

    AICORE inline uint32_t PackedRowStride() const { return tilingData_->frontReorderTiling.packedRowStride; }

    AICORE inline event_t FrontBufferEvent(uint32_t bufferId) const { return static_cast<event_t>(bufferId); }

    AICORE inline __gm__ uint8_t* RemoteMaskSlot(uint32_t globalExpert) const
    {
        const uint32_t dstRank = globalExpert / expertPerRank_;
        const uint32_t localExpert = globalExpert - dstRank * expertPerRank_;
        if (MegaMoeUrmaEnabled(tilingData_)) {
            return urmaTransport_.MetadataSendBlock(dstRank) +
                   static_cast<uint64_t>(localExpert) * tilingData_->frontReorderTiling.maskSlotBytes;
        }
        __gm__ uint8_t* remoteBase = reinterpret_cast<__gm__ uint8_t*>(
            remoteWindow_.RemoteBase(peerMemoryLayout_.routeMaskSlots, static_cast<int32_t>(dstRank)));
        const uint64_t slot = static_cast<uint64_t>(localExpert) * rankSize_ + rank_;
        return remoteBase + slot * tilingData_->frontReorderTiling.maskSlotBytes;
    }

    AICORE inline __gm__ int32_t* RemoteExpertCountSlot(uint32_t globalExpert) const
    {
        const uint32_t dstRank = globalExpert / expertPerRank_;
        const uint32_t localExpert = globalExpert % expertPerRank_;
        if (MegaMoeUrmaEnabled(tilingData_)) {
            return reinterpret_cast<__gm__ int32_t*>(
                       urmaTransport_.MetadataSendBlock(dstRank) +
                       tilingData_->multiServerTiling.metadataCountOffsetBytes) +
                   localExpert;
        }
        __gm__ int32_t* base = reinterpret_cast<__gm__ int32_t*>(
            remoteWindow_.RemoteBase(peerMemoryLayout_.expertCounts, static_cast<int32_t>(dstRank)));
        const uint64_t index = static_cast<uint64_t>(localExpert) * rankSize_ + rank_;
        const uint32_t words =
            tilingData_->frontReorderTiling.opsFrontCountSlots != 0U ? kOpsFrontCountSlotBytes / sizeof(int32_t) : 1U;
        return base + index * words;
    }

    AICORE inline FrontQuantUbPlan FrontQuantUbPlanForInput(uint32_t bufferId) const
    {
        const auto& front = tilingData_->frontReorderTiling;
        return MakeFrontQuantUbPlan(bufferId, front.quantDataStorageBytes, front.packedRowStride, front.quantScaleCols);
    }

    AICORE inline void PrepareFrontQuantEvents() const
    {
        for (uint32_t bufferId = 0U; bufferId < kFrontBufferNum; ++bufferId) {
            const event_t event = FrontBufferEvent(bufferId);
            set_flag(PIPE_V, PIPE_MTE2, event);
            set_flag(PIPE_MTE3, PIPE_V, event);
        }
    }

    AICORE inline void PrefetchSourceToken(uint32_t token, uint32_t bufferId) const
    {
        const FrontQuantUbPlan plan = FrontQuantUbPlanForInput(bufferId);
        const event_t event = FrontBufferEvent(bufferId);
        wait_flag(PIPE_V, PIPE_MTE2, event);
        PtoLoadVector<InputElement>(plan.raw, xPtr_ + static_cast<uint64_t>(token) * problemK_, problemK_);
        set_flag(PIPE_MTE2, PIPE_V, event);
    }

    AICORE inline void QuantizeAndStoreSourceToken(uint32_t token, uint32_t bufferId) const
    {
        const FrontQuantUbPlan plan = FrontQuantUbPlanForInput(bufferId);
        const event_t event = FrontBufferEvent(bufferId);
        wait_flag(PIPE_MTE2, PIPE_V, event);
        wait_flag(PIPE_MTE3, PIPE_V, event);

        const uint32_t scaleCols = tilingData_->frontReorderTiling.quantScaleCols;
        FrontQuantSrcTile srcTile(1U, problemK_);
        FrontQuantFp8Tile fp8Tile(1U, problemK_);
        FrontQuantE8Tile e8Tile(1U, scaleCols);
        FrontQuantBf16ScaleTile maxTile(1U, scaleCols);
        FrontQuantBf16ScaleTile scalingTile(1U, scaleCols);
        pto::TASSIGN(srcTile, plan.raw);
        pto::TASSIGN(fp8Tile, plan.fp8);
        pto::TASSIGN(e8Tile, plan.e8);
        pto::TASSIGN(maxTile, plan.max);
        pto::TASSIGN(scalingTile, plan.scaling);
        pto::TQUANT<
            pto::QuantType::MXFP8, FrontQuantFp8Tile, FrontQuantSrcTile, FrontQuantE8Tile, FrontQuantBf16ScaleTile,
            FrontQuantBf16ScaleTile, pto::QuantScaleAlg::OCP>(fp8Tile, srcTile, &e8Tile, &maxTile, &scalingTile);

        set_flag(PIPE_V, PIPE_MTE2, event);
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        const uint32_t recordBytes = PackedRowStride();
        FrontQuantRecordTile recordTile(1U, recordBytes);
        pto::TASSIGN(recordTile, plan.fp8);
        PtoVectorShape<uint8_t> dstShape(recordBytes);
        PtoVectorStride<uint8_t> dstStride(recordBytes, recordBytes, recordBytes, recordBytes);
        PtoVectorGlobal<uint8_t> dstGlobal(
            reinterpret_cast<__gm__ uint8_t*>(sourceTokenRecords_) + static_cast<uint64_t>(token) * recordBytes,
            dstShape, dstStride);
        pto::TSTORE(dstGlobal, recordTile);
        set_flag(PIPE_MTE3, PIPE_V, event);
    }

    AICORE inline void FinalizeFrontQuantEvents() const
    {
        for (uint32_t bufferId = 0U; bufferId < kFrontBufferNum; ++bufferId) {
            const event_t event = FrontBufferEvent(bufferId);
            wait_flag(PIPE_V, PIPE_MTE2, event);
            wait_flag(PIPE_MTE3, PIPE_V, event);
        }
    }

    AICORE inline void QuantizeSourceTokens() const
    {
        const uint32_t tokensPerCore = coreNum_ == 0U ? 0U : static_cast<uint32_t>(ceilDiv(problemM_, coreNum_));
        const uint32_t tokenBegin = coreIdx_ * tokensPerCore;
        const uint32_t tokenCount =
            tokenBegin >= problemM_ ? 0U :
                                      (problemM_ - tokenBegin < tokensPerCore ? problemM_ - tokenBegin : tokensPerCore);
        if (tilingData_->frontReorderTiling.opsFrontCountSlots != 0U && tokenCount == 0U)
            return;
        PrepareFrontQuantEvents();
        const uint32_t preloadCount = tokenCount < kFrontBufferNum ? tokenCount : kFrontBufferNum;
        for (uint32_t offset = 0U; offset < preloadCount; ++offset) {
            PrefetchSourceToken(tokenBegin + offset, offset);
        }
        for (uint32_t offset = 0U; offset < tokenCount; ++offset) {
            const uint32_t bufferId = offset % kFrontBufferNum;
            QuantizeAndStoreSourceToken(tokenBegin + offset, bufferId);
            const uint32_t nextOffset = offset + kFrontBufferNum;
            if (nextOffset < tokenCount) {
                PrefetchSourceToken(tokenBegin + nextOffset, bufferId);
            }
        }
        FinalizeFrontQuantEvents();
    }

    AICORE inline uint64_t FrontMaskSrcUb(uint32_t bufferId) const
    {
        return kFrontMaskSrcUbBase + static_cast<uint64_t>(bufferId) * kFrontMaskSrcUbStride;
    }

    AICORE inline uint64_t FrontMaskUb(uint32_t bufferId) const
    {
        return kFrontMaskUbBase + static_cast<uint64_t>(bufferId) * kFrontMaskUbStride;
    }

    AICORE inline uint32_t CompareAndPushResidentFrontMask(
        uint32_t globalExpert, __gm__ uint8_t* remoteSlot, uint32_t batchStart, uint32_t validRoutes,
        uint32_t storeMaskBytes, uint32_t bufferId) const
    {
        const event_t event = FrontBufferEvent(bufferId);
        const uint64_t srcUb = FrontMaskSrcUb(0U);
        const uint64_t maskUb = FrontMaskUb(bufferId);
        const uint32_t validMaskBytes = (validRoutes + 7U) / 8U;
        wait_flag(PIPE_MTE3, PIPE_V, event);
        PtoFillUb<uint8_t, kFrontMaskMaxBatchBytes>(maskUb, 0U, storeMaskBytes);
        FrontMaskSrcTile srcTile(1U, validRoutes);
        FrontMaskDstTile dstTile(1U, validMaskBytes);
        pto::TASSIGN(srcTile, srcUb);
        pto::TASSIGN(dstTile, maskUb);
        pto::TCMPS(dstTile, srcTile, static_cast<int32_t>(globalExpert), pto::CmpMode::EQ);
        PtoGatherMaskCountInt32(srcUb, maskUb, FrontMaskSrcUb(1U), kFrontMaskCountUb, validRoutes);
        set_flag(PIPE_V, PIPE_S, event);
        set_flag(PIPE_V, PIPE_MTE3, event);
        wait_flag(PIPE_V, PIPE_MTE3, event);
        PtoStoreVector<uint8_t, kFrontMaskMaxBatchBytes>(remoteSlot + batchStart / 8U, maskUb, storeMaskBytes);
        set_flag(PIPE_MTE3, PIPE_V, event);

        wait_flag(PIPE_V, PIPE_S, event);
        return PtoGetValue<uint32_t, 8U>(kFrontMaskCountUb, 0U) / sizeof(int32_t);
    }

    template <typename Index>
    AICORE inline uint32_t SelectAndPushCompactRoutes(
        uint32_t expert, uint32_t routeBegin, uint32_t validRoutes, uint32_t previousCount, uint32_t bufferId,
        uint64_t countUb) const
    {
        constexpr uint64_t slotBytes = kFrontCompactBatchRoutes * sizeof(Index);
        const uint64_t outputUb = kFrontCompactOutputUb + static_cast<uint64_t>(bufferId) * slotBytes;
        const event_t event = FrontBufferEvent(bufferId);
        wait_flag(PIPE_MTE3, PIPE_V, event);
        SelectCompactFrontRoutes<Index>(outputUb, countUb, routeBegin, validRoutes, static_cast<int32_t>(expert));
        set_flag(PIPE_V, PIPE_S, event);
        wait_flag(PIPE_V, PIPE_S, event);
        const uint32_t matched = PtoGetValue<uint32_t, 8U>(countUb, 0U) / sizeof(Index);
        const uint32_t capacity = tilingData_->megaMoeInfo.maxOutputSize;
        const uint32_t remaining = previousCount < capacity ? capacity - previousCount : 0U;
        const uint32_t stored = matched < remaining ? matched : remaining;
        if (stored != 0U) {
            __gm__ uint8_t* dst = RemoteMaskSlot(expert) + static_cast<uint64_t>(previousCount) * sizeof(Index);
            __ubuf__ uint8_t* src = reinterpret_cast<__ubuf__ uint8_t*>(outputUb);
            const uint32_t bytes = stored * sizeof(Index);
            set_flag(PIPE_V, PIPE_MTE3, event);
            wait_flag(PIPE_V, PIPE_MTE3, event);
            // The previous batch may end at an unaligned route ordinal.
            // Write exactly the selected bytes without disturbing neighboring entries.
            copy_ubuf_to_gm_align_v2(dst, src, 0, 1U, bytes, 0, bytes, bytes);
        }
        set_flag(PIPE_MTE3, PIPE_V, event);
        return matched;
    }

    template <uint32_t MaxExperts>
    AICORE inline void StoreFrontExpertCountSegment(
        uint32_t globalExpertBegin, uint32_t ownedOffset, uint32_t segmentExpertCount, uint64_t totalsUb,
        uint64_t scratchUb) const
    {
        constexpr uint32_t kInt32Per256B = 256U / sizeof(int32_t);
        __ubuf__ uint8_t* ubBase = reinterpret_cast<__ubuf__ uint8_t*>(0);
        __ubuf__ int32_t* countBase = reinterpret_cast<__ubuf__ int32_t*>(ubBase + totalsUb);
        __ubuf__ int32_t* countSrc = countBase + ownedOffset;
        if (ownedOffset % kInt32Per256B != 0U) {
            for (uint32_t i = 0U; i < segmentExpertCount; ++i) {
                PtoSetValue<int32_t, MaxExperts>(
                    scratchUb, i, PtoGetValue<int32_t, MaxExperts>(totalsUb, ownedOffset + i));
            }
            countSrc = reinterpret_cast<__ubuf__ int32_t*>(ubBase + scratchUb);
        }

        __gm__ int32_t* countDst = RemoteExpertCountSlot(globalExpertBegin);
        const event_t event = FrontBufferEvent(7U);
        set_flag(PIPE_S, PIPE_MTE3, event);
        wait_flag(PIPE_S, PIPE_MTE3, event);
        copy_ubuf_to_gm_align_v2(
            countDst, countSrc, 0, segmentExpertCount, sizeof(int32_t), 0,
            static_cast<uint64_t>(MegaMoeUrmaEnabled(tilingData_) ? 1U : rankSize_) *
                (tilingData_->frontReorderTiling.opsFrontCountSlots != 0U ? kOpsFrontCountSlotBytes : sizeof(int32_t)),
            sizeof(int32_t));
        set_flag(PIPE_MTE3, PIPE_S, event);
        wait_flag(PIPE_MTE3, PIPE_S, event);
    }

    template <uint32_t MaxExperts>
    AICORE inline void PublishFrontExpertCounts(
        uint32_t ownedExpertBegin, uint32_t ownedExpertNum, uint64_t totalsUb, uint64_t scratchUb) const
    {
        uint32_t ownedOffset = 0U;
        while (ownedOffset < ownedExpertNum) {
            const uint32_t globalExpert = ownedExpertBegin + ownedOffset;
            const uint32_t localExpert = globalExpert % expertPerRank_;
            const uint32_t remainingInRank = expertPerRank_ - localExpert;
            const uint32_t remainingOwned = ownedExpertNum - ownedOffset;
            const uint32_t segmentExpertCount = remainingOwned < remainingInRank ? remainingOwned : remainingInRank;
            StoreFrontExpertCountSegment<MaxExperts>(
                globalExpert, ownedOffset, segmentExpertCount, totalsUb, scratchUb);
            ownedOffset += segmentExpertCount;
        }
    }

    AICORE inline void BuildAndPushOpsSmallRoutes() const
    {
        // One six-expert contiguous range never crosses a destination rank.
        constexpr uint32_t num = kOpsSmallFrontExperts;
        const uint32_t begin = coreIdx_ * num;
        const event_t source = FrontBufferEvent(6U);
        const event_t countEvent = FrontBufferEvent(7U);

        pto::PtoSetWaitFlag<PIPE_V, PIPE_MTE2>(source, source);
        pto::PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>(source, source);
        PtoLoadVector<int32_t, kFrontCompactBatchRoutes>(0U, expertIdPtr_, routeElems_);
        pto::PtoSetWaitFlag<PIPE_MTE2, PIPE_V>(source, source);
        CreateOpsSmallRouteIndices();

        for (uint32_t i = 0U; i < num; ++i)
            set_flag(PIPE_MTE3, PIPE_V, FrontBufferEvent(i));
        const uint32_t capacity = tilingData_->megaMoeInfo.maxOutputSize;
        for (uint32_t i = 0U; i < num; ++i) {
            const event_t event = FrontBufferEvent(i);
            const uint64_t out = kOpsSmallRouteRingUb + i * kOpsSmallRouteSlotBytes;
            wait_flag(PIPE_MTE3, PIPE_V, event);
            SelectOpsSmallExpertRoutes(out, routeElems_, static_cast<int32_t>(begin + i));
            pto::PtoSetWaitFlag<PIPE_V, PIPE_S>(event, event);
            const uint32_t matched = PtoGetValue<uint32_t, 8U>(kOpsSmallSqueezeCountUb, 0U) / sizeof(int16_t);
            PtoSetValue<uint32_t, 8U>(kOpsSmallCountTableUb, i, matched);
            const uint32_t stored = matched < capacity ? matched : capacity;
            if (stored != 0U) {
                pto::PtoSetWaitFlag<PIPE_S, PIPE_MTE3>(event, event);
                auto* src = reinterpret_cast<__ubuf__ uint8_t*>(out);
                const uint32_t bytes = stored * sizeof(int16_t);
                copy_ubuf_to_gm_align_v2(RemoteMaskSlot(begin + i), src, 0, 1U, bytes, 0, bytes, bytes);
            }
            set_flag(PIPE_MTE3, PIPE_V, event);
        }
        for (uint32_t i = 0U; i < num; ++i)
            wait_flag(PIPE_MTE3, PIPE_V, FrontBufferEvent(i));

        {
            wait_flag_dev(PIPE_MTE3, kFrontTokenDataReadyEvent);
            // Count values are written by Scalar; tag only after that write.
            pto::PtoSetWaitFlag<PIPE_S, PIPE_V>(countEvent, countEvent);
            TagOpsSmallFrontCounts(FrontCountEpochTag(remoteWindow_.DataReadyEpochBypass()));
            pto::PtoSetWaitFlag<PIPE_V, PIPE_MTE3>(countEvent, countEvent);
        }
        auto* src = reinterpret_cast<__ubuf__ int32_t*>(kOpsSmallCountTableUb);
        copy_ubuf_to_gm_align_v2(
            RemoteExpertCountSlot(begin), src, 0, num, sizeof(int32_t), 0,
            static_cast<uint64_t>(rankSize_) * kOpsFrontCountSlotBytes, sizeof(int32_t));

        // No MTE3->Scalar drain before Metadata. Protect the Front Count
        // scratch when the following stage reuses it through V/MTE2.
        set_flag(PIPE_MTE3, PIPE_MTE2, countEvent);
        wait_flag(PIPE_MTE3, PIPE_MTE2, countEvent);
        set_flag(PIPE_MTE3, PIPE_V, countEvent);
        wait_flag(PIPE_MTE3, PIPE_V, countEvent);
    }

    template <typename RouteElement>
    AICORE inline void BuildAndPushRoutesBatchFirst() const
    {
        constexpr bool compact = !std::is_same_v<RouteElement, uint8_t>;
        constexpr uint64_t selectionCountUb =
            kFrontCompactOutputUb + kFrontCompactSlots * kFrontCompactBatchRoutes * sizeof(RouteElement);
        constexpr uint64_t totalsUb = compact ? selectionCountUb + UB_ALIGN : kFrontBatchCountUb;
        constexpr uint64_t publishScratchUb = compact ? kFrontMaskSrcUbBase : kFrontMaskSrcUbStride;
        constexpr uint32_t maxExperts = compact ? kFrontBatchCountMaxExperts : kFrontBitmapMaxExperts;
        static_assert(totalsUb + maxExperts * sizeof(int32_t) <= A5_MAIN_UB_SIZE);
        const uint32_t expertsPerCore = expertNum_ / coreNum_;
        const uint32_t extraExpertCores = expertNum_ % coreNum_;
        const uint32_t ownedExpertNum = expertsPerCore + (coreIdx_ < extraExpertCores ? 1U : 0U);
        const uint32_t ownedExpertBegin =
            coreIdx_ * expertsPerCore + (coreIdx_ < extraExpertCores ? coreIdx_ : extraExpertCores);
        if (ownedExpertNum == 0U) {
            return;
        }

        const event_t sourceEvent = FrontBufferEvent(6U);
        if constexpr (compact) {
            // Quantization drains both slots on V. Scalar must wait before reusing their UB for counts.
            set_flag(PIPE_V, PIPE_S, sourceEvent);
            wait_flag(PIPE_V, PIPE_S, sourceEvent);
        }
        for (uint32_t ownedIdx = 0U; ownedIdx < ownedExpertNum; ++ownedIdx) {
            PtoSetValue<int32_t, maxExperts>(totalsUb, ownedIdx, 0);
        }
        const uint32_t maskBufferCount = compact ? kFrontCompactSlots : tilingData_->frontReorderTiling.maskBufferCount;
        for (uint32_t bufferId = 0U; bufferId < maskBufferCount; ++bufferId) {
            set_flag(PIPE_MTE3, PIPE_V, FrontBufferEvent(bufferId));
        }
        set_flag(PIPE_V, PIPE_MTE2, sourceEvent);

        const uint32_t batchRoutes =
            compact ? kFrontCompactBatchRoutes : tilingData_->frontReorderTiling.maskRouteItemsPerBatch;
        const uint32_t batchCount = static_cast<uint32_t>(ceilDiv(routeElems_, batchRoutes));
        uint32_t maskSequence = 0U;
        for (uint32_t batchIdx = 0U; batchIdx < batchCount; ++batchIdx) {
            const uint32_t batchStart = batchIdx * batchRoutes;
            const uint32_t validRoutes =
                routeElems_ - batchStart > batchRoutes ? batchRoutes : routeElems_ - batchStart;

            wait_flag(PIPE_V, PIPE_MTE2, sourceEvent);
            PtoLoadVector<int32_t, compact ? kFrontCompactBatchRoutes : kFrontMaskMaxBatchRoutes>(
                FrontMaskSrcUb(0U), expertIdPtr_ + batchStart, validRoutes);
            set_flag(PIPE_MTE2, PIPE_V, sourceEvent);
            wait_flag(PIPE_MTE2, PIPE_V, sourceEvent);

            for (uint32_t ownedIdx = 0U; ownedIdx < ownedExpertNum; ++ownedIdx) {
                const uint32_t globalExpert = ownedExpertBegin + ownedIdx;
                const uint32_t bufferId = maskSequence % maskBufferCount;
                const uint32_t totalMatched =
                    static_cast<uint32_t>(PtoGetValue<int32_t, maxExperts>(totalsUb, ownedIdx));
                uint32_t batchMatched;
                if constexpr (compact) {
                    batchMatched = SelectAndPushCompactRoutes<RouteElement>(
                        globalExpert, batchStart, validRoutes, totalMatched, bufferId, selectionCountUb);
                } else {
                    const uint32_t remainingBytes = tilingData_->frontReorderTiling.maskBytes - batchStart / 8U;
                    const uint32_t storeBytes = remainingBytes < batchRoutes / 8U ? remainingBytes : batchRoutes / 8U;
                    batchMatched = CompareAndPushResidentFrontMask(
                        globalExpert, RemoteMaskSlot(globalExpert), batchStart, validRoutes, storeBytes, bufferId);
                }
                PtoSetValue<int32_t, maxExperts>(totalsUb, ownedIdx, static_cast<int32_t>(totalMatched + batchMatched));
                ++maskSequence;
            }
            // Vector finishes every expert's comparison before MTE2 replaces the source batch.
            set_flag(PIPE_V, PIPE_MTE2, sourceEvent);
        }

        wait_flag(PIPE_V, PIPE_MTE2, sourceEvent);
        for (uint32_t bufferId = 0U; bufferId < maskBufferCount; ++bufferId) {
            wait_flag(PIPE_MTE3, PIPE_V, FrontBufferEvent(bufferId));
        }
        if constexpr (compact) {
            // Count publication can use the route-ID input area as scalar scratch.
            set_flag(PIPE_V, PIPE_S, sourceEvent);
            wait_flag(PIPE_V, PIPE_S, sourceEvent);
        }
        // A tag releases the completed route list and every local token record.
        if (EarlyLocalCount(tilingData_)) {
            const uint32_t tag = FrontCountEpochTag(remoteWindow_.DataReadyEpochBypass());
            for (uint32_t i = 0U; i < ownedExpertNum; ++i) {
                const uint32_t count = static_cast<uint32_t>(PtoGetValue<int32_t, maxExperts>(totalsUb, i));
                PtoSetValue<int32_t, maxExperts>(totalsUb, i, static_cast<int32_t>(count | tag));
            }
            wait_flag_dev(PIPE_MTE3, kFrontTokenDataReadyEvent);
        }
        PublishFrontExpertCounts<maxExperts>(ownedExpertBegin, ownedExpertNum, totalsUb, publishScratchUb);
    }

    AICORE inline void BuildAndPushRouteMasks() const
    {
        const auto indexBytes = tilingData_->frontReorderTiling.compactRouteIndexBytes;
        if (EarlyLocalCount(tilingData_) && tilingData_->directScheduleOffset != 0U) {
            BuildAndPushOpsSmallRoutes();
        } else if (indexBytes == sizeof(int16_t)) {
            BuildAndPushRoutesBatchFirst<int16_t>();
        } else if (indexBytes == sizeof(int32_t)) {
            BuildAndPushRoutesBatchFirst<int32_t>();
        } else {
            BuildAndPushRoutesBatchFirst<uint8_t>();
        }
    }

    GM_ADDR workspaceGM_ = nullptr;
    __gm__ InputElement* xPtr_ = nullptr;
    __gm__ int32_t* expertIdPtr_ = nullptr;
    __gm__ int8_t* sourceTokenRecords_ = nullptr;
    const __gm__ MegaMoeTilingData* tilingData_ = nullptr;
    PtoRemoteWindow remoteWindow_;
    MegaMoeUrmaTransport urmaTransport_;
    MegaMoePeerMemoryLayout peerMemoryLayout_;

    uint32_t problemM_ = 0U;
    uint32_t problemK_ = 0U;
    uint32_t expertPerRank_ = 0U;
    uint32_t expertNum_ = 0U;
    uint32_t routeElems_ = 0U;
    uint32_t rank_ = 0U;
    uint32_t rankSize_ = 0U;
    uint32_t coreIdx_ = 0U;
    uint32_t coreNum_ = 1U;
};

template <typename InputElement>
AICORE inline void FrontReorderProcess(
    GM_ADDR xGM, GM_ADDR expertIdGM, GM_ADDR workspaceGM, const __gm__ MegaMoeTilingData* tilingData)
{
    FrontMaskPull<InputElement> front;
    front.Init(xGM, expertIdGM, workspaceGM, tilingData);
    front.Process();
}

#endif // DISPATCH_MEGA_COMBINE_FRONT_REORDER_H
