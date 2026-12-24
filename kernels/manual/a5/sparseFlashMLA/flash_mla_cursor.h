/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#ifndef FLASH_MLA_CURSOR_H_
#define FLASH_MLA_CURSOR_H_

#include "flash_mla_api.h"
#include "flash_mla_config.h"
#if defined(__CCE__)
#include <pto/pto-inst.hpp>
#endif

namespace flash_mla_bf16 {
// Job traversal depends only on the logical shapes and tile counts. Both
// sides of the pipeline derive the same stream without sharing a counter.
AICORE inline uint32_t selectionLength(__gm__ int32_t* lengths, uint32_t batch, uint32_t maximum)
{
    if (lengths == nullptr) {
        return maximum;
    }
    // The caller validates each length against the selection capacity.
    return static_cast<uint32_t>(lengths[batch]);
}

struct PipelineWork {
    uint64_t job = 0;
    uint32_t jobSlot = 0;
    uint32_t mainLength = 0, extraLength = 0, mainTiles = 0, totalTiles = 0;
    uint32_t tile = 0, streamTile = 0, metadataSlot = 0, metadataPart = 0;
    bool valid = false;

    // Jobs are ordered by [query row, head group]. Launch validation
    // guarantees a positive whole number of groups per query.
    AICORE uint64_t row() const { return job * M; }
    AICORE uint32_t queryRow(const FlashMLABf16Config& cfg) const
    {
        const uint32_t headGroups = cfg.numHeads / M;
        return static_cast<uint32_t>(job) / headGroups;
    }
    AICORE uint32_t head(const FlashMLABf16Config& cfg) const
    {
        const uint32_t headGroups = cfg.numHeads / M;
        return (static_cast<uint32_t>(job) % headGroups) * M;
    }
    AICORE bool last() const { return tile + 1 >= totalTiles; }
    AICORE bool hasKv() const { return valid && totalTiles != 0; }
    AICORE bool startsBatch() const { return hasKv() && metadataPart == 0; }
    AICORE bool metadataLast() const
    {
        return metadataPart + 1 == INDEX_BATCH_TILES || tile + 1 == mainTiles || last();
    }
    AICORE uint32_t slot() const { return streamTile % BUFFER_NUM; }
    AICORE uint32_t validitySlot() const { return streamTile % KV_BUFFER_NUM; }
};

struct PipelineCursor {
    PipelineWork work;
    uint32_t logicalJobs, launchCount;
    __gm__ int32_t* lengths;
    __gm__ int32_t* extraLengths;
    const FlashMLABf16Config& cfg;

    AICORE void loadJob()
    {
        work.valid = work.job < logicalJobs;
        if (!work.valid) {
            return;
        }
        const uint32_t batch = work.queryRow(cfg) / cfg.queryLength;
        work.mainLength = selectionLength(lengths, batch, cfg.topK);
        work.extraLength = selectionLength(extraLengths, batch, cfg.extraTopK);
        work.mainTiles = (work.mainLength + N - 1) / N;
        work.totalTiles = work.mainTiles + (work.extraLength + N - 1) / N;
    }

    AICORE PipelineWork take()
    {
        const PipelineWork result = work;
        if (work.valid) {
            // Score and vector metadata validity share this stream phase.
            // Wrap at a common multiple of both ring depths.
            if (++work.streamTile == BUFFER_NUM * KV_BUFFER_NUM) {
                work.streamTile = 0;
            }
            // A batch ends at its capacity, a cache boundary or a job boundary.
            // Empty jobs consume stream positions, but no metadata bank.
            if (work.totalTiles != 0) {
                if (work.metadataLast()) {
                    if (++work.metadataSlot == INDEX_BUFFER_NUM) {
                        work.metadataSlot = 0;
                    }
                    work.metadataPart = 0;
                } else {
                    ++work.metadataPart;
                }
            }
            if (work.last()) {
                work.tile = 0;
                work.job += launchCount;
                work.jobSlot = (work.jobSlot + 1) % JOB_STATE_NUM;
                loadJob();
            } else {
                ++work.tile;
            }
        }
        return result;
    }
};

} // namespace flash_mla_bf16
#endif // FLASH_MLA_CURSOR_H_
