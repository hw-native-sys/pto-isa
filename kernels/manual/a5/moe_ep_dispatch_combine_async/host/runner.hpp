/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_RUNNER_H_
#define PTO_MOE_EP_RUNNER_H_

#include "host/runtime.hpp"
#include "common/window_layout.hpp"
#include "common/combine_layout.hpp"
#include <array>
#include <filesystem>
#include <memory>
#include <vector>

struct TilingPackage {
    DispatchIssueTiling issue{};
    DispatchEpilogueTiling epi{};
    WindowLayout window{};
    OutputTail tail{};
    uint64_t workspaceBytes = 0;
    uint64_t epilogueWorkspaceBytes = 0;
};

struct Args {
    int firstDevice = 0;
    bool dispatchOnly = false;
    uint32_t m = MAX_TOKENS, h = HIDDEN, k = TOP_K;
    const std::filesystem::path caseDir{"build/fixture"};
    std::filesystem::path outputDir;
};
struct Fixture {
    uint32_t ep = kRanks, capacity = 0, hidden = 0, topK = 0, experts = 0;
    std::array<uint32_t, kRanks> tokens{};
    std::array<uint32_t, kRanks> expanded{};
};
std::vector<uint8_t> ReadBytes(const std::filesystem::path& p, size_t expected);
void Clear(DeviceBuffer& dst);

template <typename T>
std::vector<T> LoadArray(const std::filesystem::path& p, size_t count)
{
    const auto raw = ReadBytes(p, count * sizeof(T));
    std::vector<T> v(count);
    CopyMemory(v.data(), v.size() * sizeof(T), raw.data(), raw.size());
    return v;
}

inline void VerifyCompletion(const DeviceBuffer& buffer, uint32_t rank, const char* operation)
{
    std::array<SenderCompletion, kAivs + 1U> states{};
    if (buffer.bytes < sizeof(states))
        throw std::runtime_error("completion buffer too small");
    RequireAcl(
        aclrtMemcpy(states.data(), sizeof(states), buffer.data, sizeof(states), ACL_MEMCPY_DEVICE_TO_HOST),
        "read completion states");
    for (uint32_t core = 0; core < kAivs; ++core) {
        if (states[core].errorCode != 0U && states[core].errorCode != UINT32_MAX)
            throw std::runtime_error(
                std::string(operation) + " AIV " + std::to_string(core) + " error " +
                std::to_string(states[core].errorCode));
    }
    if (states[kAivs].errorCode != 0U)
        throw std::runtime_error(
            std::string(operation) + " collective error " + std::to_string(states[kAivs].errorCode));
    for (uint32_t core = 0; core < kAivs; ++core) {
        if (states[core].errorCode != 0U || (IsRemoteSender(core, rank) && states[core].completed != 1U))
            throw std::runtime_error(std::string(operation) + " incomplete send on AIV " + std::to_string(core));
    }
}

using ExpertOffsets = std::array<uint32_t, LOCAL_EXPERTS + 1U>;
struct CombineInputs {
    const std::vector<int32_t>& topk;
    const std::vector<float>& weights;
    const DeviceBuffer& topkDev;
    const DeviceBuffer& metadata;
    const DeviceBuffer& recvWeights;
    const OutputTail& tail;
    const ExpertOffsets& expertOffsets;
};

void RunCombine(
    const Fixture& f, uint32_t rank, const RankRuntime& runtime, const HcclRootInfo& root, const CombineInputs& inputs);

#endif // PTO_MOE_EP_RUNNER_H_
