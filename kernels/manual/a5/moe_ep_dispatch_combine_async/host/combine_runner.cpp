/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "host/runner.hpp"
#include "common/combine_handle.hpp"
#include "host/perf.hpp"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

static uint16_t ReferenceToBf16(float value)
{
    uint32_t bits = 0;
    CopyMemory(&bits, sizeof(bits), &value, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<uint16_t>((bits >> 16) | 0x40U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<uint16_t>(bits >> 16);
}

static float ReferenceFromBf16(uint16_t value)
{
    const uint32_t bits = uint32_t(value) << 16;
    float result = 0;
    CopyMemory(&result, sizeof(result), &bits, sizeof(result));
    return result;
}

constexpr uint32_t PATTERN_COLS = 16U;
using ExpertPattern = std::array<uint16_t, PATTERN_COLS>;
static_assert(HIDDEN % PATTERN_COLS == 0U);

static ExpertPattern ReferenceExpertResult(uint32_t source, uint32_t token, uint32_t expert, uint32_t k)
{
    // Cancellation distinguishes FP32 accumulation from intermediate BF16 rounding and reordered sums.
    constexpr float precision[TOP_K] = {256.0F, 0.5F, -256.0F, 0.0F, 0.0F, 0.0F};
    constexpr float order[TOP_K] = {16777216.0F, 0.5F, -16777216.0F, 0.0F, 0.0F, 0.0F};
    constexpr float roundEven[TOP_K] = {1.0F, 0.00390625F, 0.0F, 0.0F, 0.0F, 0.0F};
    ExpertPattern result{};
    result[0] = ReferenceToBf16(precision[k]);
    result[1] = ReferenceToBf16(order[k]);
    result[2] = ReferenceToBf16(roundEven[k]);
    // Give every TopK position a separate column identifying its expert.
    result[3U + k] = ReferenceToBf16(static_cast<float>(expert + 1U) * 0.125F);
    for (uint32_t col = 3U + TOP_K; col < PATTERN_COLS; ++col) {
        const uint32_t key = token * 37U + source * 17U + expert * 13U + k * 7U + col * 11U;
        const int32_t value = static_cast<int32_t>(key % 251U) - 125;
        result[col] = ReferenceToBf16(static_cast<float>(value) / static_cast<float>(1U << (key % 9U)));
    }
    return result;
}

static ExpertPattern ReferenceCombinedDirect(const std::vector<int32_t>& ids, uint32_t source, uint32_t token)
{
    std::array<float, PATTERN_COLS> sum{};
    for (uint32_t k = 0; k < TOP_K; ++k) {
        const auto expert = static_cast<uint32_t>(ids[size_t(token) * TOP_K + k]);
        const auto row = ReferenceExpertResult(source, token, expert, k);
        for (uint32_t col = 0U; col < PATTERN_COLS; ++col)
            sum[col] += ReferenceFromBf16(row[col]);
    }
    ExpertPattern result{};
    for (uint32_t col = 0U; col < PATTERN_COLS; ++col)
        result[col] = ReferenceToBf16(sum[col]);
    return result;
}

static void PrepareExpertOutputs(
    const Fixture& f, uint32_t rank, const CombineInputs& inputs, const CombineLayout& layout, DeviceBuffer& window)
{
    const uint32_t expanded = f.expanded[rank];
    // Copy the rank offsets together with the immutable metadata used by Combine.
    const size_t metadataBytes = inputs.tail.rankOffsets + (kRanks + 1U) * sizeof(int32_t);
    const size_t weightBytes = size_t(expanded) * sizeof(float);
    if (metadataBytes > inputs.metadata.bytes || weightBytes > inputs.recvWeights.bytes)
        throw std::runtime_error("Dispatch routing buffers too small");
    std::vector<int32_t> metadata(metadataBytes / sizeof(int32_t));
    RequireAcl(
        aclrtMemcpy(metadata.data(), metadataBytes, inputs.metadata.data, metadataBytes, ACL_MEMCPY_DEVICE_TO_HOST),
        "read Dispatch metadata");
    const auto* rankOffsets = metadata.data() + inputs.tail.rankOffsets / sizeof(int32_t);
    if (rankOffsets[0] != 0 || rankOffsets[kRanks] != static_cast<int32_t>(expanded) ||
        !std::is_sorted(rankOffsets, rankOffsets + kRanks + 1U))
        throw std::runtime_error("Invalid Dispatch rank offsets");
    if (expanded == 0U)
        return;
    std::vector<uint16_t> expertOutput(size_t(expanded) * f.hidden);
    std::vector<uint8_t> seenRows(static_cast<size_t>(expanded), 0U);
    for (uint32_t index = 0; index < expanded; ++index) {
        const int32_t source = metadata[index * META_FIELDS + 0U];
        const int32_t token = metadata[index * META_FIELDS + 1U];
        const int32_t topk = metadata[index * META_FIELDS + 2U];
        const int32_t row = metadata[index * META_FIELDS + 4U];
        if (source < 0 || source >= static_cast<int32_t>(f.ep) || index < static_cast<uint32_t>(rankOffsets[source]) ||
            index >= static_cast<uint32_t>(rankOffsets[source + 1]) || token < 0 ||
            static_cast<uint32_t>(token) >= f.tokens[static_cast<uint32_t>(source)] || topk < 0 ||
            topk >= static_cast<int32_t>(f.topK) || row < 0 || static_cast<uint64_t>(row) >= expanded ||
            seenRows[static_cast<uint32_t>(row)]) {
            throw std::runtime_error("Dispatch metadata row is invalid or duplicated");
        }
        seenRows[static_cast<uint32_t>(row)] = 1U;
        // Select the expert by its actual output row. The reference uses the original TopK IDs.
        const auto end =
            std::upper_bound(inputs.expertOffsets.begin(), inputs.expertOffsets.end(), static_cast<uint32_t>(row));
        const auto localExpert = static_cast<uint32_t>(end - inputs.expertOffsets.begin() - 1);
        const auto pattern = ReferenceExpertResult(
            static_cast<uint32_t>(source), static_cast<uint32_t>(token), rank * LOCAL_EXPERTS + localExpert,
            static_cast<uint32_t>(topk));
        uint16_t* dst = expertOutput.data() + size_t(row) * f.hidden;
        for (uint32_t col = 0U; col < f.hidden; ++col)
            dst[col] = pattern[col % PATTERN_COLS];
    }

    // The two Gather segments must be inside the registered communication window.
    auto* base = static_cast<uint8_t*>(window.data);
    RequireAcl(
        aclrtMemcpy(
            base + layout.expertOffset, layout.expertWeightOffset - layout.expertOffset, expertOutput.data(),
            expertOutput.size() * sizeof(uint16_t), ACL_MEMCPY_HOST_TO_DEVICE),
        "initialize registered expert output");
    RequireAcl(
        aclrtMemcpy(
            base + layout.expertWeightOffset, window.bytes - layout.expertWeightOffset, inputs.recvWeights.data,
            weightBytes, ACL_MEMCPY_DEVICE_TO_DEVICE),
        "initialize registered weight input");
}

static void VerifyCombineOutputs(
    const Fixture& f, uint32_t rank, const CombineInputs& inputs, const DeviceBuffer& combinedX,
    const DeviceBuffer& combinedWeights)
{
    const uint32_t tokens = f.tokens[rank];
    std::vector<uint16_t> actualX(size_t(tokens) * f.hidden);
    std::vector<float> actualWeights(size_t(tokens) * f.topK);
    RequireAcl(
        aclrtMemcpy(
            actualX.data(), actualX.size() * sizeof(uint16_t), combinedX.data, actualX.size() * sizeof(uint16_t),
            ACL_MEMCPY_DEVICE_TO_HOST),
        "read combined_x");
    RequireAcl(
        aclrtMemcpy(
            actualWeights.data(), actualWeights.size() * sizeof(float), combinedWeights.data,
            actualWeights.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST),
        "read combined_topk_weights");
    for (uint32_t token = 0; token < tokens; ++token) {
        const auto expected = ReferenceCombinedDirect(inputs.topk, rank, token);
        for (uint32_t col = 0; col < f.hidden; ++col) {
            if (actualX[size_t(token) * f.hidden + col] != expected[col % PATTERN_COLS])
                throw std::runtime_error(
                    "Combine BF16 output mismatch rank=" + std::to_string(rank) + " token=" + std::to_string(token) +
                    " col=" + std::to_string(col));
        }
        for (uint32_t k = 0; k < f.topK; ++k) {
            const size_t offset = size_t(token) * f.topK + k;
            if (actualWeights[offset] != inputs.weights[offset])
                throw std::runtime_error("Combine TopK weight restore mismatch");
        }
    }
}

void RunCombine(
    const Fixture& f, uint32_t rank, const RankRuntime& runtime, const HcclRootInfo& root, const CombineInputs& inputs)
{
    const uint32_t tokens = f.tokens[rank];
    CombineConfig cfg{};
    cfg.rank = rank;
    cfg.tokens = tokens;
    cfg.maxTokens = f.capacity;
    cfg.hidden = f.hidden;
    cfg.topK = f.topK;
    cfg.expertCount = f.experts;
    cfg.worldSize = f.ep;
    cfg.outputCapacity = f.expanded[rank];
    cfg.sourceCapacity = *std::max_element(f.expanded.begin(), f.expanded.end());
    CombineLayout layout{};
    const char* reason = nullptr;
    if (!MakeCombineLayout(cfg, layout, &reason))
        throw std::runtime_error(std::string("Combine layout: ") + (reason ? reason : "invalid"));
    auto combine = OpenCommunication(rank, root, layout.requiredBytes);
    if (combine->dualRail != runtime.dispatch->dualRail)
        throw std::runtime_error("Dispatch and Combine selected different URMA networks");
    auto& combineWindow = *combine->window;
    // Each channel publishes its epoch after posting all remote rows.
    const size_t controlBytes = static_cast<size_t>(layout.flagSourceOffset + FLAG_BYTES);
    RequireAcl(aclrtMemset(combineWindow.data, combineWindow.bytes, 0, controlBytes), "clear Combine notify state");

    PrepareExpertOutputs(f, rank, inputs, layout, combineWindow);
    DeviceBuffer combinedX(size_t(tokens) * f.hidden * sizeof(uint16_t));
    DeviceBuffer combinedWeights(size_t(tokens) * f.topK * sizeof(float));
    DeviceBuffer completion(sizeof(SenderCompletion) * (AIV_COUNT + 1U));
    Clear(completion);
    Clear(combinedX);
    Clear(combinedWeights);

    CombineKernelArgs args{};
    args.config = cfg;
    args.layout = layout;
    args.symmetric = combineWindow.Address();
    args.urmaWorkspace = combine->queues->Address();
    args.completionAddr = completion.Address();
    args.expertOutput = args.symmetric + layout.expertOffset;
    args.topkIds = inputs.topkDev.Address();
    args.combinedX = combinedX.Address();
    args.combinedWeights = combinedWeights.Address();
    args.handle.recvWeights = args.symmetric + layout.expertWeightOffset;
    args.handle.metadata = inputs.metadata.Address();
    args.handle.rankOffsets = args.handle.metadata + inputs.tail.rankOffsets;
    args.handle.localRecvIndex = args.handle.metadata + inputs.tail.localIndex;

    auto launch = [&]() {
        LaunchMoeEpCombineIssue(args, runtime.stream);
        LaunchMoeEpCombineEpilogue(args, runtime.stream);
    };
    auto verify = [&]() { VerifyCompletion(completion, rank, "Combine"); };
    RequireMpi(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier before Combine");
    launch();
    RequireAcl(aclrtSynchronizeStream(runtime.stream), "Combine Issue+Epilogue sync");
    verify();
    PerfPairs(
        rank, "MoeEpCombineAsync", runtime.stream,
        {f.capacity, f.hidden, f.topK, f.experts, f.ep, inputs.topk, "bf16", TransferUnit::ExpertRow,
         f.hidden * sizeof(uint16_t) + sizeof(float)},
        [&](uint32_t iteration) {
            Clear(completion);
            args.config.epoch = iteration + 2U;
        },
        launch, verify);
    VerifyCombineOutputs(f, rank, inputs, combinedX, combinedWeights);
}
