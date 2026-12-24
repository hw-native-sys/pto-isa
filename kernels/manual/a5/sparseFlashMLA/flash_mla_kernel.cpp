/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "flash_mla_aic.h"
#include "flash_mla_aiv.h"
#include "flash_mla_cursor.h"

namespace {
using namespace flash_mla_bf16;

// A5 keeps three KV tiles in flight. A stream position holds one tile or
// an empty job. The delayed store stage only needs each job's final tile.
struct PipelineStages {
    PipelineWork current, next;
    PipelineWork score, softmax, output, store;

    AICORE bool active() const { return current.valid || score.valid || softmax.valid || output.valid || store.valid; }

    AICORE void advance(PipelineCursor& cursor)
    {
        store = output;
        store.valid = output.valid && output.last();
        output = softmax;
        softmax = score;
        score = current;
        current = next;
        next = cursor.take();
    }
};

// A metadata batch never crosses from the main cache to the extra cache.
AICORE inline void prefetchWorkIndices(
    const PipelineWork& work, __gm__ int32_t* indices, __gm__ int32_t* extraIndices, const FlashMLABf16Config& cfg)
{
    if (!work.startsBatch()) {
        return;
    }
    const uint64_t row = work.queryRow(cfg);
    if (work.tile < work.mainTiles) {
        prepareIndices(
            indices + row * cfg.topK, work.tile * N, work.mainLength,
            static_cast<uint64_t>(cfg.pageSize) * cfg.numPages, work.metadataSlot);
    } else {
        prepareIndices(
            extraIndices + row * cfg.extraTopK, (work.tile - work.mainTiles) * N, work.extraLength,
            static_cast<uint64_t>(cfg.extraPageSize) * cfg.extraNumPages, work.metadataSlot);
    }
}

AICORE inline void gatherWork(
    const PipelineWork& work, KvPipes& kvPipes, CacheTensor& mainTable, CacheTensor& extraTable, WideValidity* valid)
{
    if (work.hasKv()) {
        valid[work.validitySlot()] = beginKvGather(
            kvPipes, work.tile < work.mainTiles ? mainTable : extraTable, work.tile, work.metadataSlot,
            work.metadataPart);
    }
}

// A conditional export may precede the mandatory final export on the same tile.
AICORE inline void retireOutput(const PipelineWork& work, PvPipe& pvPipe, bool& hasRunningO)
{
    if (work.tile == 0) {
        hasRunningO = false;
    } else if (consumeRescaleDecision(work.slot())) {
        if (!hasRunningO) {
            initJobOutput(false);
        }
        consumeOutput(pvPipe, work.slot(), work.tile, hasRunningO);
    }
}

AICORE inline void packFinalOutput(
    const PipelineWork& work, PvPipe& pvPipe, __gm__ bfloat16_t* output, bool hasRunningO, bool hasSink)
{
    if (!hasRunningO) {
        initJobOutput(work.totalTiles == 0);
    }
    if (work.totalTiles == 0) {
        finishEmptyOutput();
        storeEmptyOutput(output, work.row(), work.job);
    } else {
        consumeFinalOutput(pvPipe, output, work.row(), work.tile, work.job, work.jobSlot, hasRunningO, hasSink);
    }
    finishJobRows(work.job, work.jobSlot, hasSink);
}

AICORE inline void cubeStep(
    const PipelineStages& stages, const PipelineWork& ahead, __gm__ bfloat16_t* q, ManagedP& probabilityPipe,
    KvPipes& kvPipes, CubeOutputPipes& outputPipes, KvKViews* kvViews)
{
    const auto& current = stages.current;
    const auto& next = stages.next;
    const auto& scoreWork = stages.score;
    const auto& softmaxWork = stages.softmax;
    const bool hasScore = scoreWork.hasKv();
    const bool hasPv = softmaxWork.hasKv();
    // Consume the oldest PV while gather/DQ retain their lookahead.
    // PV exports the preceding score after any resident segment flush;
    // the score's L0C parity is free before its next QK reuse.
    if (hasPv) {
        pv(probabilityPipe, kvPipes, outputPipes, kvViews[softmaxWork.slot()], softmaxWork, scoreWork);
    } else if (hasScore) {
        exportQk(outputPipes.score, scoreWork.slot(), scoreWork.tile);
    }
    if (hasScore && scoreWork.tile != 0) {
        // The next iteration may flush this PV segment. Capture its
        // producer before unrelated QK enters M; FIX consumes the
        // token even when that next rescale predicate skips.
        localFence<PIPE_M, PIPE_FIX>();
    }
    if (current.hasKv()) {
        qk(kvPipes, kvViews[current.slot()], current.slot(), current.tile, current.last(), hasPv, current.jobSlot);
    }
    if (next.hasKv() && next.tile == 0) {
        // Current QK already queued each half's last read and release,
        // including a singleton, before the next load can wait on it.
        loadQueryPart<0>(q, next.row(), next.jobSlot);
    }
    if (ahead.hasKv() && ahead.tile == 0) {
        loadQueryPart<1>(q, ahead.row(), ahead.jobSlot);
    }
}

// Immutable GM bindings are separate from the per-tile state and pipe cursors.
struct VectorTensors {
    __gm__ bfloat16_t* output;
    __gm__ float* lse;
    __gm__ float* sink;
    __gm__ int32_t* indices;
    __gm__ int32_t* extraIndices;
};

AICORE inline void vectorStep(
    const PipelineStages& stages, const PipelineWork& ahead, ManagedP& probabilityPipe, KvPipes& kvPipes,
    CubeOutputPipes& outputPipes, CacheTensor& mainTable, CacheTensor& extraTable, WideValidity* valid,
    bool& hasRunningO, const VectorTensors& tensors, const FlashMLABf16Config& cfg)
{
    const auto& current = stages.current;
    const auto& next = stages.next;
    const auto& scoreWork = stages.score;
    const auto& softmaxWork = stages.softmax;
    const auto& outputWork = stages.output;
    if (current.hasKv()) {
        finishKv(kvPipes, current.tile, current.metadataSlot, current.metadataPart);
    }

    // Priming already covered the first lookahead. After that, a batch
    // two positions ahead can wrap onto one of two live mask readers.
    // A score collision defers the load one step (ahead becomes next,
    // score becomes softmax). A softmax collision waits until this step's
    // last mask read. Every other batch can start before softmax.
    const bool canPrefetch =
        scoreWork.valid && (scoreWork.totalTiles == 0 || ahead.metadataSlot != scoreWork.metadataSlot);
    const bool afterMask = softmaxWork.hasKv() && ahead.metadataSlot == softmaxWork.metadataSlot;
    const bool deferNext = next.startsBatch() && softmaxWork.hasKv() && next.metadataSlot == softmaxWork.metadataSlot;
    if (canPrefetch && !afterMask) {
        prefetchWorkIndices(ahead, tensors.indices, tensors.extraIndices, cfg);
    }

    // A nonfinal conditional update uses the opposite alpha slot. Return
    // its PV fragments between the row and probability VFs.
    const bool updateDuringSoftmax = outputWork.valid && outputWork.tile != 0 && !outputWork.last();
    if (tensors.sink != nullptr && softmaxWork.valid && softmaxWork.tile == 0) {
        loadJobSink(tensors.sink, softmaxWork.head(cfg), softmaxWork.jobSlot);
    }
    if (softmaxWork.hasKv()) {
        const bool firstTile = softmaxWork.tile == 0;
        VecScore score;
        beginSoftmaxRows(
            outputPipes.score, score, valid[softmaxWork.validitySlot()], cfg.softmaxScale, softmaxWork.slot(),
            softmaxWork.jobSlot, softmaxWork.metadataSlot, softmaxWork.metadataPart, firstTile);
        if (updateDuringSoftmax) {
            retireOutput(outputWork, outputPipes.pv, hasRunningO);
        }
        finishSoftmaxProbabilities(
            probabilityPipe, outputPipes.score, score, valid[softmaxWork.validitySlot()], cfg.softmaxScale,
            softmaxWork.slot(), softmaxWork.tile, softmaxWork.jobSlot, softmaxWork.metadataSlot,
            softmaxWork.metadataPart, softmaxWork.metadataLast(), firstTile);
    }
    if (outputWork.valid && !updateDuringSoftmax) {
        retireOutput(outputWork, outputPipes.pv, hasRunningO);
    }
    // Publish P before the preceding job's final GU. Its LSE waits one
    // more iteration, then releases the shared running-O allocation.
    if (stages.store.valid) {
        storeJobLse(tensors.lse, stages.store.row(), stages.store.job);
    }
    if (outputWork.valid && outputWork.last()) {
        packFinalOutput(outputWork, outputPipes.pv, tensors.output, hasRunningO, tensors.sink != nullptr);
    }
    if (deferNext) {
        prefetchWorkIndices(next, tensors.indices, tensors.extraIndices, cfg);
    }
    if (canPrefetch && afterMask) {
        prefetchWorkIndices(ahead, tensors.indices, tensors.extraIndices, cfg);
    }
    // Publish before a scalar wait on a just-prepared batch. Otherwise
    // overlap the scalar decision with the next KV transfer.
    const bool sendDecision = softmaxWork.hasKv() && softmaxWork.tile != 0;
    if (deferNext && sendDecision) {
        publishRescaleDecision(softmaxWork.slot());
    }
    gatherWork(next, kvPipes, mainTable, extraTable, valid);
    if (!deferNext && sendDecision) {
        publishRescaleDecision(softmaxWork.slot());
    }
}

AICORE inline void runCrossJobPipeline(
    __gm__ bfloat16_t* output, __gm__ float* lse, __gm__ bfloat16_t* q, __gm__ uint8_t* cache, __gm__ float* sink,
    __gm__ int32_t* indices, __gm__ int32_t* topkLength, __gm__ uint8_t* extraCache, __gm__ int32_t* extraIndices,
    __gm__ int32_t* extraTopkLength, const FlashMLABf16Config& cfg, uint32_t logicalJobs, uint32_t launchCount)
{
    ManagedP probabilityPipe(nullptr, 0, L1_P);
    KvPipes kvPipes;
    CubeOutputPipes outputPipes;
    CacheTensor mainTable(cache, CacheShape(static_cast<int64_t>(cfg.pageSize) * cfg.numPages));
    CacheTensor extraTable(extraCache, CacheShape(static_cast<int64_t>(cfg.extraPageSize) * cfg.extraNumPages));
    PipelineCursor cursor{{}, logicalJobs, launchCount, topkLength, extraTopkLength, cfg};
    cursor.work.job = block_idx;
    cursor.loadJob();
    PipelineStages stages{cursor.take(), cursor.take(), {}, {}, {}, {}};
    // PV consumes its TPOP-bound views two iterations later, before QK rebinds this parity.
    KvKViews kvViews[BUFFER_NUM];
    const VectorTensors tensors{output, lse, sink, indices, extraIndices};
    WideValidity valid[KV_BUFFER_NUM]{};
    bool hasRunningO = false;
    if constexpr (DAV_VEC) {
        // Start gathering before preparing more descriptors. Three independent
        // banks accommodate even a sequence of singleton batches.
        prefetchWorkIndices(stages.current, indices, extraIndices, cfg);
        gatherWork(stages.current, kvPipes, mainTable, extraTable, valid);
        prefetchWorkIndices(stages.next, indices, extraIndices, cfg);
        prefetchWorkIndices(cursor.work, indices, extraIndices, cfg);
    }
    if constexpr (DAV_CUBE) {
        if (stages.current.hasKv()) {
            loadQueryPart<0>(q, stages.current.row(), stages.current.jobSlot);
            loadQueryPart<1>(q, stages.current.row(), stages.current.jobSlot);
        }
        if (stages.next.hasKv() && stages.next.tile == 0) {
            loadQueryPart<1>(q, stages.next.row(), stages.next.jobSlot);
        }
    }

    while (stages.active()) {
        if (stages.current.valid && stages.current.tile == 0) {
            stampJob(stages.current.job, 0);
        }
        if constexpr (DAV_CUBE) {
            cubeStep(stages, cursor.work, q, probabilityPipe, kvPipes, outputPipes, kvViews);
        }
        if constexpr (DAV_VEC) {
            vectorStep(
                stages, cursor.work, probabilityPipe, kvPipes, outputPipes, mainTable, extraTable, valid, hasRunningO,
                tensors, cfg);
        }
        if (stages.store.valid) {
            stampJob(stages.store.job, 1);
        }
        stages.advance(cursor);
    }
}

__global__ AICORE void flashMlaBf16Kernel(
    __gm__ bfloat16_t* output, __gm__ float* lse, __gm__ bfloat16_t* q, __gm__ uint8_t* cache, __gm__ float* sink,
    __gm__ int32_t* indices, __gm__ int32_t* topkLength, __gm__ uint8_t* extraCache, __gm__ int32_t* extraIndices,
    __gm__ int32_t* extraTopkLength, FlashMLABf16Config cfg, uint32_t logicalJobs, uint32_t launchCount)
{
    // Physical credits persist across all assigned jobs, including empty jobs.
    initAicPipeline();
    initVectorPipeline();
    runCrossJobPipeline(
        output, lse, q, cache, sink, indices, topkLength, extraCache, extraIndices, extraTopkLength, cfg, logicalJobs,
        launchCount);
    drainAicPipeline();
    drainVectorPipeline();
}

void validateLaunch(const FlashMLABf16Config& cfg, uint32_t launchCount)
{
    if (cfg.batchSize <= 0 || cfg.queryLength <= 0 || (cfg.numHeads != 64 && cfg.numHeads != 128) || cfg.headDim != D ||
        cfg.pageSize <= 0 || cfg.numPages <= 0 || cfg.topK < 0 || cfg.extraTopK < 0 || launchCount == 0) {
        throw std::invalid_argument("Invalid sparse FlashMLA dimensions or launch count");
    }
    if (!std::isfinite(cfg.softmaxScale)) {
        throw std::invalid_argument("FlashMLA softmax scale must be finite");
    }
    if (static_cast<uint64_t>(cfg.pageSize) * cfg.numPages > MAX_CACHE_TOKENS) {
        throw std::invalid_argument("FlashMLA page capacity exceeds the cache format limit");
    }
    if (cfg.extraTopK > 0 && (cfg.extraPageSize <= 0 || cfg.extraNumPages <= 0 ||
                              static_cast<uint64_t>(cfg.extraPageSize) * cfg.extraNumPages > MAX_CACHE_TOKENS)) {
        throw std::invalid_argument("Invalid FlashMLA extra cache capacity");
    }
    const uint64_t jobs = static_cast<uint64_t>(cfg.batchSize) * cfg.queryLength * (cfg.numHeads / M);
    if (jobs > std::numeric_limits<uint32_t>::max() || launchCount > jobs) {
        throw std::invalid_argument("FlashMLA job count exceeds launch bounds");
    }
}
} // namespace

extern "C" void LaunchFlashMLABf16(
    void* output, float* lse, const uint16_t* q, const uint8_t* cache, const float* sink, const int32_t* indices,
    const int32_t* topkLength, const uint8_t* extraCache, const int32_t* extraIndices, const int32_t* extraTopkLength,
    const FlashMLABf16Config& config, uint32_t launchCount, void* stream)
{
    validateLaunch(config, launchCount);
    if (output == nullptr || lse == nullptr || q == nullptr ||
        (config.topK > 0 && (cache == nullptr || indices == nullptr)) ||
        (config.extraTopK > 0 && (extraCache == nullptr || extraIndices == nullptr))) {
        throw std::invalid_argument("Missing required sparse FlashMLA tensor");
    }
    const uint32_t logicalJobs = static_cast<uint64_t>(config.batchSize) * config.queryLength * (config.numHeads / M);
    flashMlaBf16Kernel<<<launchCount, nullptr, stream>>>(
        (__gm__ bfloat16_t*)output, (__gm__ float*)lse, (__gm__ bfloat16_t*)q, (__gm__ uint8_t*)cache,
        (__gm__ float*)sink, (__gm__ int32_t*)indices, (__gm__ int32_t*)topkLength, (__gm__ uint8_t*)extraCache,
        (__gm__ int32_t*)extraIndices, (__gm__ int32_t*)extraTopkLength, config, logicalJobs, launchCount);
}
