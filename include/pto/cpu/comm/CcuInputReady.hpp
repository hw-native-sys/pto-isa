/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_COMM_CCU_INPUT_READY_HPP
#define PTO_CPU_COMM_CCU_INPUT_READY_HPP

#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "pto/common/pto_instr.hpp"
#include "pto/comm/comm_types.hpp"

namespace pto::comm::detail {

enum class CcuCollective { Gather, Reduce };

template <CcuCollective Op, typename Group>
struct CcuInputReadiness {
    struct Round {
        Round(int size, int root) : ready(size, false), remaining(size), root(root) {}

        std::vector<bool> ready;
        int remaining;
        int root;
        std::function<void()> finish;
    };

    // Rank calls may use different ParallelGroup wrappers over the same tensor array.
    static inline std::map<const void*, Round> pending;
    static inline std::mutex mutex;
};

// Publish before marking ready. The last publisher runs the root's work, which
// lets ranks arrive sequentially as well as on separate CPU workers.
template <CcuCollective Op, typename Group, typename TileData, typename MakeFinish>
void publishCcuInput(Group& group, TileData& tile, const CcuTriggerContext& ctx, MakeFinish makeFinish)
{
    const int size = group.GetSize();
    const int root = group.GetRootIdx();
    const bool valid = size > 0 && root >= 0 && root < size && ctx.selfIdx < static_cast<uint32_t>(size);
    PTO_ASSERT(valid, "Invalid CPU-SIM CCU rank or group");
    if (!valid) {
        return;
    }

    using Readiness = CcuInputReadiness<Op, Group>;
    const void* groupKey = &group[0];
    std::function<void()> finish;
    {
        std::lock_guard<std::mutex> lock(Readiness::mutex);
        auto entry = Readiness::pending.try_emplace(groupKey, size, root).first;
        auto& round = entry->second;
        const int self = static_cast<int>(ctx.selfIdx);
        const bool canPublish =
            round.ready.size() == static_cast<std::size_t>(size) && round.root == root && !round.ready[self];
        PTO_ASSERT(canPublish, "CPU-SIM CCU requires a consistent group and one publication per rank per round");
        if (!canPublish) {
            return;
        }

        TSTORE(group[self], tile);
        if (self == root) {
            round.finish = makeFinish();
        }
        round.ready[self] = true;
        if (--round.remaining == 0) {
            finish = std::move(round.finish);
        }
    }

    if (finish) {
        // Retain the round until aggregation stops reading the published inputs.
        finish();
        std::lock_guard<std::mutex> lock(Readiness::mutex);
        Readiness::pending.erase(groupKey);
    }
}

} // namespace pto::comm::detail

#endif // PTO_CPU_COMM_CCU_INPUT_READY_HPP
