/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PROGRAM_LAUNCH_CACHE_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PROGRAM_LAUNCH_CACHE_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_program_launch_cache.hpp is a host-only header and cannot be included in device code."
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace pto::comm::ccu::detail {

struct CcuCachedBufferEntry {
    uint64_t bytes{0};
    std::array<uint64_t, kCcuProgramMaxRanks> bases{};
};

inline bool EqualP2pWindow(const CcuP2pWindow& lhs, const CcuP2pWindow& rhs)
{
    return lhs.base == rhs.base && lhs.bytes == rhs.bytes && lhs.token == rhs.token;
}

inline bool EqualPeerWindows(const CcuP2pPeerWindows& lhs, const CcuP2pPeerWindows& rhs)
{
    return EqualP2pWindow(lhs.payload, rhs.payload) && EqualP2pWindow(lhs.signal, rhs.signal);
}

inline bool ValidCcuPeerWindows(const CcuP2pPeerWindows* windows, uint32_t rankSize)
{
    if (windows == nullptr) {
        return false;
    }
    const auto valid = [](const CcuP2pWindow& w) {
        return w.base == 0 ? w.bytes == 0 : (w.bytes != 0 && w.base <= UINT64_MAX - w.bytes);
    };
    for (uint32_t rank = 0; rank < rankSize; ++rank) {
        if (!valid(windows[rank].payload) || !valid(windows[rank].signal)) {
            return false;
        }
    }
    return true;
}

template <typename ProgramBuffer>
inline bool ValidCcuProgramBuffer(const ProgramBuffer& buffer, uint32_t rankSize, uint64_t minimum)
{
    if (buffer.bases == nullptr || buffer.bytes == 0 || buffer.bytes < minimum) {
        return false;
    }
    for (uint32_t r = 0; r < rankSize; ++r) {
        if (buffer.bases[r] == 0 || buffer.bases[r] > UINT64_MAX - buffer.bytes) {
            return false;
        }
    }
    return true;
}

// Value-based cache for invariant per-launch HBM metadata (views, routed peer windows,
// compact bases, and packed CCU task arguments). Comparing by value guarantees no stale
// reuse when a caller mutates peer base arrays in place.
template <size_t BufferCount>
struct CcuProgramLaunchCache {
    bool valid{false};
    bool hasPeerWindows{false};
    uint32_t rankSize{0};
    std::array<CcuCachedBufferEntry, BufferCount> buffers{};
    std::array<uint64_t, kCcuProgramMaxRanks> tokens{};
    std::array<CcuP2pPeerWindows, kCcuProgramMaxRanks> peerWindows{};
    std::vector<uint64_t> packedTaskArgs;

    void Invalidate() { valid = false; }

    template <typename BufferArray>
    bool Matches(
        uint32_t ranks, const BufferArray& curBuffers, const uint64_t* curTokens,
        const CcuP2pPeerWindows* curWindows) const
    {
        if (!valid || rankSize != ranks || hasPeerWindows != (curWindows != nullptr)) {
            return false;
        }
        for (size_t i = 0; i < BufferCount; ++i) {
            if (buffers[i].bytes != curBuffers[i].bytes) {
                return false;
            }
            const bool curNull = curBuffers[i].bases == nullptr;
            for (uint32_t r = 0; r < ranks; ++r) {
                const uint64_t va = curNull ? 0ULL : curBuffers[i].bases[r];
                if (buffers[i].bases[r] != va) {
                    return false;
                }
            }
        }
        for (uint32_t r = 0; r < ranks; ++r) {
            const uint64_t tok = curTokens == nullptr ? 0ULL : curTokens[r];
            if (tokens[r] != tok) {
                return false;
            }
        }
        if (curWindows != nullptr) {
            for (uint32_t r = 0; r < ranks; ++r) {
                if (!EqualPeerWindows(peerWindows[r], curWindows[r])) {
                    return false;
                }
            }
        }
        return true;
    }

    template <typename BufferArray>
    void Store(
        uint32_t ranks, const BufferArray& curBuffers, const uint64_t* curTokens, const CcuP2pPeerWindows* curWindows,
        std::vector<uint64_t>&& packed)
    {
        rankSize = ranks;
        hasPeerWindows = curWindows != nullptr;
        for (size_t i = 0; i < BufferCount; ++i) {
            buffers[i].bytes = curBuffers[i].bytes;
            buffers[i].bases.fill(0ULL);
            if (curBuffers[i].bases != nullptr) {
                for (uint32_t r = 0; r < ranks; ++r) {
                    buffers[i].bases[r] = curBuffers[i].bases[r];
                }
            }
        }
        tokens.fill(0ULL);
        if (curTokens != nullptr) {
            for (uint32_t r = 0; r < ranks; ++r) {
                tokens[r] = curTokens[r];
            }
        }
        if (curWindows != nullptr) {
            for (uint32_t r = 0; r < ranks; ++r) {
                peerWindows[r] = curWindows[r];
            }
        }
        packedTaskArgs = std::move(packed);
        valid = true;
    }

    void FillCompactLaunchState(uint32_t workItemCount, bool triggered, CcuProgramLaunchState& launch) const
    {
        launch = {};
        launch.issued = triggered ? workItemCount : 0ULL;
        launch.workItemCount = workItemCount;
        if constexpr (BufferCount >= 2) {
            launch.inputBytes = buffers[0].bytes;
            launch.outputBytes = buffers[1].bytes;
            for (uint32_t r = 0; r < rankSize; ++r) {
                launch.bases[r] = {buffers[0].bases[r], buffers[1].bases[r]};
            }
        }
    }
};

// Invalidate stale metadata before changing device tables. Commit the new entry
// only after all uploads succeed; partitioned missions enqueue in a separate pass.
template <
    size_t BufferCount, typename BufferArray, typename UploadFn, typename PrepareFn, typename UploadStateFn,
    typename StatusType>
inline StatusType ExecuteUncachedLaunch(
    CcuProgramLaunchCache<BufferCount>& cache, uint32_t rankSize, const BufferArray& buffers, const uint64_t* tokens,
    const CcuP2pPeerWindows* peerWindows, StatusType successCode, StatusType internalErrorCode, UploadFn&& uploadMeta,
    PrepareFn&& prepareArgs, UploadStateFn&& uploadState)
{
    cache.Invalidate();
    if (!uploadMeta()) {
        return internalErrorCode;
    }
    std::vector<uint64_t> packed;
    const StatusType prep = prepareArgs(packed);
    if (prep != successCode) {
        return prep;
    }
    CcuProgramLaunchCache<BufferCount> candidate;
    candidate.Store(rankSize, buffers, tokens, peerWindows, std::move(packed));
    const StatusType status = uploadState(candidate);
    if (status == successCode) {
        cache = std::move(candidate);
    }
    return status;
}

} // namespace pto::comm::ccu::detail

#endif // PTO_COMM_ASYNC_CCU_CCU_PROGRAM_LAUNCH_CACHE_HPP
