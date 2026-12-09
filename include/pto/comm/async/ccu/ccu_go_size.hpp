/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_GO_SIZE_HPP
#define PTO_COMM_ASYNC_CCU_GO_SIZE_HPP

#include <cstdint>
#include <limits>

#if defined(__CCE_AICORE__) && defined(PTO_INTERNAL)
#define PTO_CCU_GO_INLINE PTO_INTERNAL
#else
#define PTO_CCU_GO_INLINE inline
#endif

namespace pto::comm::ccu {

inline constexpr uint32_t CCU_MS_SIZE = 4096;
inline constexpr uint32_t CCU_MS_INTERLEAVE = 8;
inline constexpr uint32_t CCU_MS_DEFAULT_LOOP_COUNT = 64;

struct GoConfig {
    uint32_t loopCount{CCU_MS_DEFAULT_LOOP_COUNT};
    uint32_t msInterleave{CCU_MS_INTERLEAVE};
    uint64_t memSlice{CCU_MS_SIZE};
};

struct GoSize {
    uint64_t addrOffset{0};
    uint64_t loopIterNum{0};
    uint64_t parallelParam{0};
    uint64_t residual{0};
};

namespace detail {

PTO_CCU_GO_INLINE constexpr uint64_t SetBits(uint16_t end) { return ((uint64_t(1) << (end + 1)) - uint64_t(1)); }

} // namespace detail

PTO_CCU_GO_INLINE uint64_t GetMaxLoopIterNum()
{
    constexpr uint16_t loopNumBitNum = 12;
    return detail::SetBits(loopNumBitNum);
}

PTO_CCU_GO_INLINE uint64_t EncodeLoopParam(uint64_t loopCtxId, uint64_t gsaOffset, uint64_t loopIterNum)
{
    constexpr uint16_t ctxIdBitNum = 8;
    constexpr uint16_t ctxIdShiftBit = 45;
    constexpr uint16_t gsaBitNum = 32;
    constexpr uint16_t gsaShiftBit = 13;
    constexpr uint16_t loopNumBitNum = 13;
    constexpr uint16_t loopNumShiftBit = 0;
    return ((loopCtxId & detail::SetBits(ctxIdBitNum)) << ctxIdShiftBit) |
           ((gsaOffset & detail::SetBits(gsaBitNum)) << gsaShiftBit) |
           ((loopIterNum & detail::SetBits(loopNumBitNum)) << loopNumShiftBit);
}

PTO_CCU_GO_INLINE uint64_t EncodeParallelParam(uint64_t repeatNum, uint64_t repeatLoopIndex, uint64_t totalLoopNum)
{
    constexpr uint16_t repeatBitNum = 7;
    constexpr uint16_t repeatNumShiftBit = 55;
    constexpr uint16_t repeatLoopBitNum = 7;
    constexpr uint16_t repeatLoopShiftBit = 48;
    constexpr uint16_t totalLoopBitNum = 7;
    constexpr uint16_t totalLoopShiftBit = 41;
    return ((repeatNum & detail::SetBits(repeatBitNum)) << repeatNumShiftBit) |
           ((repeatLoopIndex & detail::SetBits(repeatLoopBitNum)) << repeatLoopShiftBit) |
           ((totalLoopNum & detail::SetBits(totalLoopBitNum)) << totalLoopShiftBit);
}

PTO_CCU_GO_INLINE uint64_t EncodeOffsetParam(uint64_t gsaOffset, uint64_t msOffset, uint64_t ckeOffset)
{
    constexpr uint16_t gsaBitNum = 32;
    constexpr uint16_t gsaShiftBit = 21;
    constexpr uint16_t msBitNum = 11;
    constexpr uint16_t msShiftBit = 10;
    constexpr uint16_t ckeBitNum = 10;
    constexpr uint16_t ckeShiftBit = 0;
    return ((gsaOffset & detail::SetBits(gsaBitNum)) << gsaShiftBit) |
           ((msOffset & detail::SetBits(msBitNum)) << msShiftBit) |
           ((ckeOffset & detail::SetBits(ckeBitNum)) << ckeShiftBit);
}

// EncodeParallelParam.repeatNum is 7-bit: loopCount - 1 ≤ 127 → hard max 128.
inline constexpr uint32_t kMaxLoopCountByEncoding = 128;
inline constexpr uint32_t kMaxParallelChunks = kMaxLoopCountByEncoding;
// LoopGroup crashes with loopCount=1 (repeatNum=0 triggers invalid CcuBuf access).
inline constexpr uint32_t kMinLoopCount = 2;

PTO_CCU_GO_INLINE GoSize CalcGoSize(uint64_t totalBytes, const GoConfig& cfg)
{
    GoSize result{};
    const uint64_t memSlice = (cfg.memSlice != 0) ? cfg.memSlice : CCU_MS_SIZE;
    const uint32_t loopCount = (cfg.loopCount != 0) ? cfg.loopCount : kMinLoopCount;
    uint64_t loopSize = static_cast<uint64_t>(loopCount) * memSlice;
    if (loopSize == 0) {
        return result;
    }

    uint64_t m = totalBytes / loopSize;
    uint64_t n = (totalBytes - m * loopSize) / memSlice;
    uint64_t p = totalBytes - m * loopSize - n * memSlice;

    uint64_t maxSize = loopSize * (GetMaxLoopIterNum() + 1);
    if (totalBytes == maxSize) {
        m = GetMaxLoopIterNum();
        n = loopCount - 1;
        p = memSlice;
    }

    result.addrOffset = memSlice * loopCount * m;
    result.loopIterNum = m;

    if (n == 0 && p == 0) {
        result.parallelParam = 0;
        result.residual = 0;
    } else if (n != 0 && p == 0) {
        result.parallelParam = EncodeParallelParam(n - 1, 0, 1);
        result.residual = memSlice;
    } else if (n == 0 && p != 0) {
        result.parallelParam = EncodeParallelParam(0, 0, 1);
        result.residual = p;
    } else {
        constexpr int kMixedLoopCount = 2;
        result.parallelParam = EncodeParallelParam(n - 1, 1, kMixedLoopCount);
        result.residual = p;
    }

    return result;
}

PTO_CCU_GO_INLINE bool TryCalcMaxPayloadBytes(const GoConfig& cfg, uint64_t& maxPayloadBytes)
{
    if (cfg.loopCount < kMinLoopCount || cfg.loopCount > kMaxParallelChunks || cfg.memSlice == 0) {
        return false;
    }

    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t loopCount = cfg.loopCount;
    if (cfg.memSlice > kMax / loopCount) {
        return false;
    }

    const uint64_t loopSize = loopCount * cfg.memSlice;
    const uint64_t maxLoopIterations = GetMaxLoopIterNum() + 1;
    if (loopSize > kMax / maxLoopIterations) {
        return false;
    }

    maxPayloadBytes = loopSize * maxLoopIterations;
    return true;
}

PTO_CCU_GO_INLINE bool TryCalcGoSize(uint64_t totalBytes, const GoConfig& cfg, GoSize& result)
{
    uint64_t maxPayloadBytes = 0;
    if (!TryCalcMaxPayloadBytes(cfg, maxPayloadBytes) || totalBytes > maxPayloadBytes) {
        return false;
    }

    result = CalcGoSize(totalBytes, cfg);
    return true;
}

PTO_CCU_GO_INLINE bool TryCalcCcuProgramGoSize(uint64_t bytes, const GoConfig& cfg, bool requiresFullChunk, GoSize& go)
{
    return (!requiresFullChunk || (cfg.memSlice != 0 && bytes % cfg.memSlice == 0)) && TryCalcGoSize(bytes, cfg, go);
}

} // namespace pto::comm::ccu

#undef PTO_CCU_GO_INLINE

#endif // PTO_COMM_ASYNC_CCU_GO_SIZE_HPP
