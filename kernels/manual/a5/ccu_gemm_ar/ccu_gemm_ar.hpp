/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MANUAL_A5_CCU_GEMM_AR_HPP
#define PTO_MANUAL_A5_CCU_GEMM_AR_HPP

#include <cstdint>

#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace ccu_gemm_ar {

constexpr uint32_t kMaxRanks = pto::comm::ccu::kCcuProgramMaxRanks;
constexpr uint32_t kMaxGroups = 16;
constexpr uint32_t kReadyStride = 16;
constexpr uint32_t kTileM = 128;
constexpr uint32_t kTileN = 256;

struct GroupSpan {
    uint32_t tiles{};
    uint32_t shardTiles{};
    uint32_t packedTile{};
};

// GEMM data and group readiness. CCU contexts travel in the generated launch ABI.
struct ProgressArgs {
    uint64_t partial[kMaxRanks]{};
    uint64_t output[kMaxRanks]{};
    uint64_t ready{};
    GroupSpan spans[kMaxGroups]{};
    uint32_t groups{};
    uint32_t ranks{};
    uint32_t self{};
};

struct ComputeArgs {
    uint64_t output{};
    uint64_t lhs{};
    uint64_t rhs{};
    uint64_t groupDone{};
    uint64_t groupMap{};
    uint32_t blocks{};
    uint32_t kPerRank{};
};

} // namespace ccu_gemm_ar

extern "C" void LaunchGemmArCube(void* stream, const ccu_gemm_ar::ComputeArgs& args);
extern "C" void LaunchGemmArAiv(void* stream, uint64_t argsVA, pto::comm::CcuExecContext context);
extern "C" void LaunchGemmArInlineAiv(void* stream, uint64_t argsVA, pto::comm::CcuExecContext context);

#endif
