/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
 * \file dispatch_mega_combine_tiling.h
 * \brief
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include "common/aicpu_control_abi.h"
#include "common/layout/memory_layout.hpp"
#include "common/schedule/task_layout.hpp"
#include "common/const_args.hpp"

#if defined(__DAV_VEC__) || defined(__DAV_CUBE__)
#define MEGA_MOE_HOST_DEVICE_CONSTEXPR AICORE constexpr
#else
#define MEGA_MOE_HOST_DEVICE_CONSTEXPR constexpr
#endif

constexpr uint32_t kMegaMoeGmmTileM = 256U;
constexpr uint32_t kMegaMoeGmmTileN = 256U;
constexpr uint32_t kMegaMoeCombinePayloadBytes = kMegaMoeGmmTileM * kMegaMoeGmmTileN * sizeof(uint16_t);

MEGA_MOE_HOST_DEVICE_CONSTEXPR uint64_t MegaMoeCombinePrefixTableBytes(uint32_t metadataElems)
{
    const uint64_t bytes = static_cast<uint64_t>(metadataElems) * sizeof(int32_t);
    return (bytes + UB_ALIGN - 1U) / UB_ALIGN * UB_ALIGN;
}

MEGA_MOE_HOST_DEVICE_CONSTEXPR uint64_t MegaMoeCombineUbBytes(uint32_t metadataElems)
{
    return kMegaMoeCombinePayloadBytes + 2U * MegaMoeCombinePrefixTableBytes(metadataElems);
}

constexpr uint32_t kMegaMoeSwigluUbBytes = kMegaMoeGmmTileM * kMegaMoeGmmTileN * sizeof(uint16_t);
static_assert(kMegaMoeSwigluUbBytes == 128U * 1024U);
static_assert(
    kMegaMoeSwigluUbBytes + 32U * 1024U <= A5_MAIN_UB_SIZE,
    "SwiGLU must leave 32 KiB available below the synchronization region");
constexpr uint32_t kMegaMoeReadyCountSlotBytes = 64U;

struct MegaMoeInfo {
    uint32_t M;
    uint32_t K;
    uint32_t N;
    uint32_t expertPerRank;
    uint32_t topK;
    uint32_t maxOutputSize = 0U;
};

struct MegaMoeRuntimeInfo {
    uint64_t remoteWindowContext = 0;
    uint32_t rank = 0;
    uint32_t rankSize = 0;
};

struct MegaMoeFrontReorderTiling {
    uint32_t routeElems = 0;
    uint32_t expertNum = 0;
    uint32_t quantDataStorageBytes = 0;
    uint32_t quantScaleCols = 0;
    uint32_t packedRowStride = 0;
    uint32_t maskBytes = 0;
    uint32_t maskSlotBytes = 0;
    uint32_t maskRouteItemsPerBatch = 0;
    uint32_t maskBufferCount = 0;
    // Zero selects the bitmap wire format. Compact slots hold ascending flattened route indices.
    uint32_t compactRouteIndexBytes = 0;
    uint32_t opsFrontCountSlots = 0U;
    uint64_t expertCountPeerOffset = 0;
    uint64_t routeMaskOffset = 0;
    // Source ranks publish one ExpertPerRank prefix slice to each destination.
    uint64_t preSumBeforeRankPeerOffset = 0;
    uint64_t combineOutputOffset = 0;
    uint64_t cumsumMMOffset = 0;
    uint64_t expandedRowIdxOffset = 0;
    // Immutable source prefix and reusable histogram/inverse-map cursor.
    // Each table has expertNum int32 elements.
    uint64_t sourcePrefixOffset = 0;
    uint64_t sourceCursorOffset = 0;
};

struct MegaMoeDispatchTiling {
    uint64_t gmAOffset = 0;
    uint64_t gmAScaleOffset = 0;
    uint64_t gmm1ExpertCountOffset = 0;
    uint32_t gmm1ExpertCountStrideBytes = 0;
    uint32_t cumsumUbOffset = 0;
    uint32_t expertCountUbOffset = 0;
    uint64_t readyCountOffset = 0;
    uint32_t readyCountMaxTilesPerExpert = 0;
    uint32_t routeItemsPerBatch = 0;
    uint32_t bufferCount = 0;
    uint32_t copyBufferBytes = 0;
    uint32_t routeIndexUbOffset = 0;
    uint32_t routeCountUbOffset = 0;
    uint32_t maskBufferUbOffset = 0;
    uint32_t copyBufferUbOffset = 0;
    // Nonzero only for the tuned W8 path; A and Scale share the packed row pitch.
    uint32_t gmm1InputStrideBytes = 0;
};

struct MegaMoeSwigluTiling {
    uint64_t gmSwigluAOffset = 0;
    uint64_t gmSwigluScaleOffset = 0;
};

struct MegaMoeGmmQueueTiling {
    uint64_t controlOffset = 0;
    uint64_t taskOffset = 0;
    uint64_t dependencyOffset = 0;
    uint64_t completionOffset = 0;
};

struct MegaMoeGmmMailboxTiling {
    uint64_t p2cOffset = 0;
    uint64_t c2pOffset = 0;
    uint32_t gmm2TicketBase = kGmmMailboxFirstTaskTicket;
};

struct MegaMoeGmmSchedulerTiling {
    MegaMoeGmmQueueTiling gmm1;
    MegaMoeGmmQueueTiling gmm2;
    MegaMoeGmmMailboxTiling mailbox;
};

struct MegaMoeUnpermuteTiling {
    uint32_t unpermuteTokenBatch = 256;
    uint32_t unpermuteInputBufferCount = 2;
};

constexpr uint32_t kMegaMoeUnpermuteMaxInputBufferCount = 4U;
constexpr uint32_t kTopkMaxBatchTokens = 32U;

constexpr uint32_t kMegaMoeFixedMaxExperts = 48U;
constexpr uint32_t kMegaMoeMetadataMaxExperts = kMegaMoeExpertProgressMaxRanks * kMegaMoeFixedMaxExperts;

constexpr uint32_t kMegaMoeFixedSyncSlotBytes = kMegaMoeReadyCountSlotBytes;
constexpr uint32_t kMegaMoeFixedSyncFrontMetadataReadySlot = 0U;
constexpr uint32_t kMegaMoeFixedSyncGmm1ArrivalBase = kMegaMoeFixedSyncFrontMetadataReadySlot + 1U;
constexpr uint32_t kMegaMoeFixedSyncGmm1ArrivalSlotCount = kMegaMoeFixedPhysicalAicNum;
constexpr uint32_t kMegaMoeFixedSyncDeferredExpandedReadySlot =
    kMegaMoeFixedSyncGmm1ArrivalBase + kMegaMoeFixedSyncGmm1ArrivalSlotCount;
constexpr uint32_t kMegaMoeFixedSyncGmm2EntryReadySlot = kMegaMoeFixedSyncDeferredExpandedReadySlot + 1U;
constexpr uint32_t kMegaMoeFixedSyncGmm1SplitDecisionSlot = kMegaMoeFixedSyncGmm2EntryReadySlot + 1U;
constexpr uint32_t kMegaMoeFixedSyncDispatchArrivalBase = kMegaMoeFixedSyncGmm1SplitDecisionSlot + 1U;
constexpr uint32_t kMegaMoeFixedSyncGmm1CountReadySlot =
    kMegaMoeFixedSyncDispatchArrivalBase + kMegaMoeFixedPhysicalAicNum;
constexpr uint32_t kMegaMoeFixedSyncSlotCount = kMegaMoeFixedSyncGmm1CountReadySlot + 1U;
constexpr uint32_t kMegaMoeFixedSyncBytes =
    (kMegaMoeFixedSyncSlotCount * kMegaMoeFixedSyncSlotBytes + 511U) / 512U * 512U;
constexpr uint32_t kMegaMoeFixedCompletionSlotBytes = 64U;
constexpr uint32_t kMegaMoeFixedCompletionMarker = 1U;

constexpr uint64_t MegaMoeFixedCompletionBytes(uint32_t physicalAicNum)
{
    const uint64_t rawBytes = static_cast<uint64_t>(physicalAicNum) * kMegaMoeFixedCompletionSlotBytes;
    return (rawBytes + 511U) / 512U * 512U;
}

constexpr int32_t kMegaMoeFixedFrontMetadataReadyMarker = 1;
constexpr int32_t kMegaMoeFixedDeferredExpandedReadyMarker = 1;
constexpr int32_t kMegaMoeFixedGmm1DoneMarker = 1;
constexpr int32_t kMegaMoeFixedGmm1CountReadyMarker = 1;
constexpr int32_t kMegaMoeFixedGmm2EntryReadyMarker = 1;

static_assert(kMegaMoeFixedSyncSlotCount == 77U);
static_assert(kMegaMoeFixedSyncBytes == 5120U);
static_assert(kMegaMoeFixedSyncSlotCount * kMegaMoeFixedSyncSlotBytes <= kMegaMoeFixedSyncBytes);

struct MegaMoeFixedGroupTiling {
    uint64_t syncOffset = 0;
    // A scalar completion transaction keeps the mixed-core kernel ordered on A5.
    uint64_t completionOffset = 0;
    uint32_t physicalAicNum = 0;
    uint32_t dispatchGroupSize = 0;
    uint32_t fullAicExpertsPerWave = 1U;
    uint32_t gmm1FirstWaveEnd = 1U;
    uint32_t gmm1FullAicEnd = 1U;
    uint32_t runtimeGmm1GroupSizeByCalcStartExpert[kMegaMoeFixedMaxExperts + 1U] = {};
};

static_assert(sizeof(MegaMoeSwigluTiling) == 16);
static_assert(sizeof(MegaMoeDispatchTiling) == 88);
static_assert(sizeof(MegaMoeGmmQueueTiling) == 32);
static_assert(sizeof(MegaMoeGmmMailboxTiling) == 24);
static_assert(sizeof(MegaMoeGmmSchedulerTiling) == 88);
static_assert(sizeof(MegaMoeUnpermuteTiling) == 8);
static_assert(sizeof(MegaMoeFixedGroupTiling) == 232);

// URMA transfer geometry is fixed; host allocation and device access
// must use the same constants.
constexpr uint32_t kMegaMoeUrmaReadySlotBytes = 64U;
constexpr uint32_t kMegaMoeUrmaCombineTxChunkRows = 16U;
constexpr uint32_t kMegaMoeUrmaCombineTxSlotCount = 2U;

// URMA peer-window and staging layout.
struct MegaMoeMultiServerTiling {
    uint64_t urmaWorkspace = 0;
    uint32_t enabled = 0;
    uint32_t rankNumPerServer = 0;
    uint32_t serverNum = 0;
    uint32_t serverId = 0;
    uint32_t urmaJettyCount = 0;
    uint64_t metadataSendOffset = 0;
    uint64_t metadataRecvOffset = 0;
    uint64_t metadataBlockBytes = 0;
    uint64_t metadataReadyOffset = 0;
    uint64_t relayDataOffset = 0;
    uint64_t relaySourceStrideBytes = 0;
    uint64_t combineTxStagingOffset = 0;
    uint64_t combineTxOwnerStrideBytes = 0;
    uint64_t transportReadyOffset = 0;
    uint64_t startReadyOffset = 0;
    uint64_t peerDataBytes = 0;
    uint64_t combineStagingOffset = 0;
    uint64_t combineStagingBytes = 0;
    uint32_t metadataCountOffsetBytes = 0;
    uint32_t metadataPreSumOffsetBytes = 0;
};

struct MegaMoeTilingData {
    MegaMoeInfo megaMoeInfo;
    MegaMoeRuntimeInfo runtimeInfo;
    MegaMoeFrontReorderTiling frontReorderTiling;
    MegaMoeDispatchTiling dispatchTiling;
    MegaMoeSwigluTiling swigluTiling;
    MegaMoeGmmSchedulerTiling gmmSchedulerTiling;
    MegaMoeUnpermuteTiling unpermuteTiling;
    MegaMoeFixedGroupTiling fixedGroupTiling;
    MegaMoeMultiServerTiling multiServerTiling;
    MegaMoeAicpuTiling aicpuControl;
    uint64_t priorityCvOffset = 0;
    uint64_t a8w4Gmm1OutputOffset = 0U;
    A8W4L1Layout a8w4L1{};
    uint64_t directScheduleOffset = 0U;
    uint64_t w4Gmm2PcOffset = 0U;
};
