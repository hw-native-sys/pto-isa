/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PARTITION_SUBMIT_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PARTITION_SUBMIT_HPP

#include "pto/comm/async/ccu/ccu_program_submit.hpp"

namespace pto::comm::ccu {

PTO_INTERNAL CcuExecContext PartitionContext(CcuExecContext table, uint32_t index)
{
    if (table.stateVA == 0) {
        return {};
    }
    dcci(reinterpret_cast<__gm__ void*>(table.stateVA), cache_line_t::SINGLE_CACHE_LINE);
    return {reinterpret_cast<volatile __gm__ uint64_t*>(table.stateVA)[index]};
}

// AIV-visible ScratchLike uses the registered GM allocation, at offset zero,
// with the same shape as the source group for this work item.
template <typename Gm>
PTO_INTERNAL ParallelGroup<Gm> PartitionScratch(
    CcuExecContext table, uint32_t index, uint32_t slot, ParallelGroup<Gm>& like, Gm* storage)
{
    const auto ctx = PartitionContext(table, index);
    if (ctx.stateVA == 0) {
        trap();
        return {};
    }
    auto* state = reinterpret_cast<__gm__ CcuProgramState*>(ctx.stateVA);
    dcci(reinterpret_cast<__gm__ void*>(state), cache_line_t::SINGLE_CACHE_LINE);
    const uint32_t ranks = state->rankSize;
    if (ranks > kCcuProgramMaxRanks || like.GetSize() != static_cast<int>(ranks) || like.tensors == nullptr ||
        slot >= state->viewCount || state->viewsVA == 0) {
        trap();
        return {};
    }
    auto& view = reinterpret_cast<__gm__ CcuProgramViewState*>(state->viewsVA)[slot];
    RefreshCcuProgramView(view, ranks);
    for (uint32_t i = 0; i < ranks; ++i) {
        storage[i] = like[i];
        pto::TASSIGN(storage[i], reinterpret_cast<typename Gm::DType*>(view.base[i]));
    }
    // Shape and root are independent. The extractor selects the mission
    // which binds this group even when the first use has no root constraint.
    const int root = view.root == kCcuUnboundRoot ? like.GetRootIdx() : static_cast<int>(view.root);
    return {storage, like.GetSize(), root};
}

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_PARTITION_SUBMIT_HPP
