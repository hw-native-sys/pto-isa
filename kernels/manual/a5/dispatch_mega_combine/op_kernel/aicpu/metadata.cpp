/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "op_kernel/aicpu/workers.h"

#include "op_kernel/aicpu/control_memory.h"
#include "op_kernel/schedule/gmm_schedule.hpp"
#include "op_kernel/comm/window_layout.hpp"
#include "common/layout/memory_layout.hpp"

namespace {

using mega_moe_aicpu::Cancelled;
using mega_moe_aicpu::LoadAcquire;
using mega_moe_aicpu::StoreRelease;
using mega_moe_aicpu::WaitHint;

class MetadataPrelude {
public:
    MetadataPrelude(uint8_t* workspace, const MegaMoeTilingData& tiling, const MegaMoeAicpuArgs& args)
        : workspace_(workspace),
          t_(tiling),
          windows_(*reinterpret_cast<const PtoRemoteWindowContext*>(tiling.runtimeInfo.remoteWindowContext)),
          expertId_(reinterpret_cast<const int32_t*>(args.expertId)),
          expertTokenNums_(reinterpret_cast<int32_t*>(args.expertTokenNums)),
          rank_(tiling.runtimeInfo.rank),
          ranks_(tiling.runtimeInfo.rankSize),
          experts_(tiling.megaMoeInfo.expertPerRank)
    {}

    uint32_t Run(MegaMoeAicpuControl& control, uint32_t generation)
    {
        BuildSourcePrefix();
        StoreRelease(&control.sourcePrefixReady, generation);

        // URMA Front consumes sourcePrefix before it can complete its exchange.
        // Waiting for Front only after publishing the prefix avoids a dependency cycle.
        while (LoadAcquire(&control.frontEpochReady) != generation) {
            if (Cancelled(control, generation))
                return 1U;
            WaitHint();
        }
        const uint32_t frontEpoch = LoadAcquire(&control.frontEpoch);

        if (!BuildReceivedCounts(frontEpoch))
            return 2U;
        StoreRelease(Sync(kMegaMoeFixedSyncFrontMetadataReadySlot), kMegaMoeFixedFrontMetadataReadyMarker);

        if (t_.multiServerTiling.enabled == 0U) {
            PublishPeerPreSum(frontEpoch);
        }

        if (t_.directScheduleOffset == 0U) {
            const auto& gmm1 = t_.gmmSchedulerTiling.gmm1;
            const uint32_t tail = BuildDescriptors(gmm1, t_.megaMoeInfo.N / 2U);
            auto* queueControl = reinterpret_cast<MegaMoeGmmQueueControl*>(workspace_ + gmm1.controlOffset);
            StoreRelease(&queueControl->generatedTail, static_cast<int32_t>(tail));
            BuildDescriptors(t_.gmmSchedulerTiling.gmm2, t_.megaMoeInfo.K);
        }

        BuildExpandedRowIdx();

        StoreRelease(&control.metadataComplete, generation);
        return 0U;
    }

private:
    int32_t* Scratch(uint64_t offset) const { return reinterpret_cast<int32_t*>(workspace_ + offset); }

    int32_t* Sync(uint32_t slot) const
    {
        return Scratch(t_.fixedGroupTiling.syncOffset + static_cast<uint64_t>(slot) * kMegaMoeFixedSyncSlotBytes);
    }

    void BuildSourcePrefix()
    {
        const auto& front = t_.frontReorderTiling;
        auto* prefix = Scratch(front.sourcePrefixOffset);
        auto* cursor = Scratch(front.sourceCursorOffset);
        const uint32_t globalExperts = ranks_ * experts_;
        for (uint32_t expert = 0U; expert < globalExperts; ++expert)
            cursor[expert] = 0;
        for (uint32_t route = 0U; route < front.routeElems; ++route)
            ++cursor[expertId_[route]];

        int32_t sum = 0;
        for (uint32_t expert = 0U; expert < globalExperts; ++expert) {
            const int32_t count = cursor[expert];
            prefix[expert] = sum;
            cursor[expert] = sum;
            sum += count;
        }
    }

    bool BuildReceivedCounts(uint32_t frontEpoch)
    {
        const auto& front = t_.frontReorderTiling;
        const auto* incoming = reinterpret_cast<const int32_t*>(windows_.windowIn[rank_] + front.expertCountPeerOffset);
        auto* cumsum = Scratch(front.cumsumMMOffset);
        int32_t sum = 0;
        for (uint32_t expert = 0U; expert < experts_; ++expert) {
            const int32_t begin = sum;
            for (uint32_t source = 0U; source < ranks_; ++source) {
                const uint32_t index = expert * ranks_ + source;
                const uint32_t rawIndex =
                    front.opsFrontCountSlots != 0U ? index * (kOpsFrontCountSlotBytes / sizeof(int32_t)) : index;
                uint32_t value = static_cast<uint32_t>(incoming[rawIndex]);
                if (front.opsFrontCountSlots != 0U) {
                    // The AIV1 publisher has checked all round tags before
                    // release. Never interpret a stale tag as a token count.
                    if ((value & kFrontCountEpochMask) != FrontCountEpochTag(frontEpoch))
                        return false;
                    value &= kFrontCountValueMask;
                }
                sum += static_cast<int32_t>(value);
                cumsum[index] = sum;
            }
            expertTokenNums_[expert] = sum - begin;
        }
        return true;
    }

    void PublishPeerPreSum(uint32_t frontEpoch)
    {
        const auto& front = t_.frontReorderTiling;
        const auto* prefix = Scratch(front.sourcePrefixOffset);
        for (uint32_t destination = 0U; destination < ranks_; ++destination) {
            auto* row = reinterpret_cast<int32_t*>(
                windows_.windowIn[destination] + front.preSumBeforeRankPeerOffset +
                static_cast<uint64_t>(rank_) * experts_ * sizeof(int32_t));
            for (uint32_t expert = 0U; expert < experts_; ++expert) {
                row[expert] = prefix[destination * experts_ + expert];
            }
        }
        // Keep the existing payload and Ready layout. Each receiver independently
        // acquires its Ready epoch; the source does not wait for a consumption ACK.
        for (uint32_t destination = 0U; destination < ranks_; ++destination) {
            auto* ready = reinterpret_cast<uint32_t*>(
                windows_.windowIn[destination] + windows_.windowBytes - MB_SIZE +
                (PRESUM_READY_BASE_INDEX + static_cast<uint64_t>(rank_) * PRESUM_READY_STRIDE) * sizeof(int32_t));
            StoreRelease(ready, frontEpoch);
        }
    }

    uint32_t BuildDescriptors(const MegaMoeGmmQueueTiling& queue, uint32_t problemN)
    {
        auto* table = reinterpret_cast<MegaMoeGmmTaskDescriptor*>(workspace_ + queue.taskOffset);
        const uint32_t tileN = GmmCommonTileN(problemN);
        uint32_t ticket = 0U;
        uint32_t expertBase = 0U;
        for (uint32_t expert = 0U; expert < experts_; ++expert) {
            const uint32_t rows = static_cast<uint32_t>(expertTokenNums_[expert]);
            const uint32_t tileM = GmmCommonTileM(rows);
            const uint32_t tasks = tileM * tileN;
            for (uint32_t localTask = 0U; localTask < tasks; ++localTask, ++ticket) {
                MegaMoeGmmTask task;
                task.flags = kGmmTaskFlagNormal;
                task.expert = expert;
                task.expertBase = expertBase;
                task.currentM = rows;
                GmmCommonGetBlockCoordMN(localTask, tileM, tileN, task.blockM, task.blockN);
                auto& descriptor = table[ticket];
                descriptor.control = PackGmmTaskControl(task);
                descriptor.expertBase = task.expertBase;
                descriptor.currentM = task.currentM;
                // Version is local to this table, including the Direct prefix.
                StoreRelease(&descriptor.version, ticket + 1U);
            }
            expertBase += rows;
        }
        return ticket;
    }

    void BuildExpandedRowIdx()
    {
        const auto& front = t_.frontReorderTiling;
        auto* cursor = Scratch(front.sourceCursorOffset);
        auto* expanded = Scratch(front.expandedRowIdxOffset);
        // Sequential routes preserve the original slot order within each expert,
        // including repeated experts in one token's topK.
        for (uint32_t route = 0U; route < front.routeElems; ++route) {
            expanded[route] = cursor[expertId_[route]]++;
        }
    }

    uint8_t* workspace_;
    const MegaMoeTilingData& t_;
    const PtoRemoteWindowContext& windows_;
    const int32_t* expertId_;
    int32_t* expertTokenNums_;
    uint32_t rank_, ranks_, experts_;
};

} // namespace

uint32_t MegaMoeRunMetadata(
    uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control, uint32_t generation,
    const MegaMoeAicpuArgs& args)
{
    if ((tiling.frontReorderTiling.routeElems != 0U && args.expertId == 0U) || args.expertTokenNums == 0U ||
        tiling.runtimeInfo.remoteWindowContext == 0U)
        return 1U;
    MetadataPrelude metadata(workspace, tiling, args);
    return metadata.Run(control, generation);
}
