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

#include <cstdint>
#include <stdexcept>
#include <string>

#include "common/dispatch_mega_combine_tiling.h"
#include "host/runtime/runtime_context.hpp"

struct CaseConfig {
    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t n = 0;
    uint32_t topk = 0;
    uint32_t expert_per_rank = 0;
    uint32_t world_size = 0;
    uint32_t max_output_size = 0;
    uint32_t aic_num = 0;
    double compare_atol = 1e-3;
    double compare_rtol = 1e-3;
    uint32_t weight_bits = 8U;
};

struct MegaMoeBuildResult {
    MegaMoeTilingData tiling{};
    uint32_t block_dim = 1;
    uint64_t workspace_bytes = 0;
};

// Supported physical-core topology and its derived AIV counts.
struct A5CoreTopology {
    uint32_t physicalAicNum = 0U;

    constexpr uint32_t PhysicalAivNum() const { return physicalAicNum * kMegaMoeFixedAivSubblocksPerPhysicalBlock; }
    constexpr uint32_t DefaultDispatchAiv0Count() const { return 2U * physicalAicNum / 3U; }
};

// Returns nullptr for unsupported effective launch counts.
const A5CoreTopology* FindA5CoreTopology(uint32_t effectiveAicNum);

MegaMoeBuildResult BuildMegaMoeTiling(const CaseConfig& cfg, const StandaloneRankRuntime& runtime);

constexpr uint32_t kTopkBoundedBatchTokens = 8U;
constexpr uint32_t kTopkBoundedBatchMinM = 512U;
constexpr uint32_t kPriorityDispatchBase = 144U * 1024U;
constexpr uint32_t kPriorityDispatchEnd = 192U * 1024U;
constexpr uint32_t kMegaMoeUnpermuteMinInputBufferCount = 2U;

inline uint64_t HostCeilDiv(uint64_t value, uint64_t divisor)
{
    if (divisor == 0U) {
        throw std::runtime_error("ceil division requires a nonzero divisor");
    }
    return value / divisor + (value % divisor != 0U);
}

inline uint64_t CheckedHostMul(uint64_t lhs, uint64_t rhs, const char* name)
{
    if (lhs != 0U && rhs > UINT64_MAX / lhs) {
        throw std::runtime_error(std::string(name) + " byte size overflows uint64");
    }
    return lhs * rhs;
}
