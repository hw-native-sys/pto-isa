/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_SCHEDULE_H_
#define PTO_MOE_EP_SCHEDULE_H_
#include <cstdint>

#if defined(__CCE__) && __CCE__
#define PTO_DISPATCH_HD __aicore__ inline constexpr
#else
#define PTO_DISPATCH_HD inline constexpr
#endif

constexpr uint32_t EP_RANKS = 8U;
constexpr uint32_t DISPATCH_ROW_BYTES = 512U;
constexpr uint32_t AUTO_CHANNELS_PER_PEER = 8;
constexpr uint32_t AUTO_AIVS = EP_RANKS * AUTO_CHANNELS_PER_PEER;
constexpr uint32_t PACKED_BATCH_TOKENS = 256;
// Source rank, token, TopK index, source slot and expert row.
constexpr uint32_t META_FIELDS = 5U;
constexpr uint32_t TOP_K = 6U;
constexpr uint32_t EXPERTS = 256U;
constexpr uint32_t LOCAL_EXPERTS = EXPERTS / EP_RANKS;
constexpr uint32_t MAX_TOKENS = 16384U;

// Issue records the final event for each sender. Epilogue sets completed after retiring its CQE.
struct alignas(64) SenderCompletion {
    uint32_t errorCode = 0, completed = 0;
    uint32_t peer = 0;
    uint64_t eventHandle = 0;
    uint32_t targetBb = 0, targetCqe = 0;
};
static_assert(sizeof(SenderCompletion) == 64U);

struct PackTask {
    uint32_t peer, start, count;
};

struct ChannelRange {
    uint32_t start, count;
};
PTO_DISPATCH_HD uint32_t ChannelPeer(uint32_t core) { return core / AUTO_CHANNELS_PER_PEER; }
PTO_DISPATCH_HD uint32_t ChannelIndex(uint32_t core) { return core % AUTO_CHANNELS_PER_PEER; }
PTO_DISPATCH_HD bool IsRemoteSender(uint32_t core, uint32_t self)
{
    return core < AUTO_AIVS && ChannelPeer(core) != self;
}
// Dispatch: ceil(count/channels), clipped for the final/empty slices.
PTO_DISPATCH_HD ChannelRange DispatchRange(uint32_t count, uint32_t channel)
{
    const uint32_t step = (count + AUTO_CHANNELS_PER_PEER - 1U) / AUTO_CHANNELS_PER_PEER;
    const uint32_t raw = channel * step;
    const uint32_t start = raw < count ? raw : count;
    const uint32_t remain = count - start;
    return {start, remain < step ? remain : step};
}
// Split expanded expert rows evenly among the channels for a source rank.
PTO_DISPATCH_HD ChannelRange CombineRange(uint32_t count, uint32_t channel)
{
    const uint32_t base = count / AUTO_CHANNELS_PER_PEER, extra = count % AUTO_CHANNELS_PER_PEER;
    return {channel * base + (channel < extra ? channel : extra), base + uint32_t(channel < extra)};
}
PTO_DISPATCH_HD uint32_t BatchTokens(uint32_t tokens)
{
    return tokens > PACKED_BATCH_TOKENS ? PACKED_BATCH_TOKENS : tokens;
}

struct PackedLayout {
    bool valid;
    uint64_t offset, bytes, requiredBytes;
};
struct ByteRange {
    bool valid;
    uint64_t offset;
};

// Host computes the packed plane size. Device slot arithmetic uses
// 32x32 partial products to avoid a 128-bit multiply runtime helper.
PTO_DISPATCH_HD bool SlotByteOffset(uint64_t slots, uint32_t slotBytes, uint64_t& result)
{
    const uint64_t low = uint64_t(uint32_t(slots)) * slotBytes;
    const uint64_t high = (slots >> 32) * slotBytes + (low >> 32);
    if (high > UINT32_MAX)
        return false;
    result = (high << 32) | uint32_t(low);
    return true;
}
PTO_DISPATCH_HD PackedLayout MakePackedLayout(uint64_t prefix, uint32_t peers, uint32_t capacity, uint32_t slotBytes)
{
    if (!peers || !capacity || !slotBytes || slotBytes > UINT32_MAX / PACKED_BATCH_TOKENS)
        return {};
    if (prefix > UINT64_MAX - 511)
        return {};
    const uint64_t offset = (prefix + 511) & ~uint64_t(511);
    uint64_t bytes = 0;
    if (!SlotByteOffset(uint64_t(peers) * capacity, slotBytes, bytes) || bytes > UINT64_MAX - offset)
        return {};
    return {true, offset, bytes, offset + bytes};
}
PTO_DISPATCH_HD ByteRange SlotRange(
    const PackedLayout& layout, uint32_t peers, uint32_t capacity, uint32_t slotBytes, uint32_t peer, uint32_t start,
    uint32_t count)
{
    if (!layout.valid || !slotBytes || peer >= peers || start > capacity || count > capacity - start)
        return {};
    uint64_t offset = 0;
    if (!SlotByteOffset(uint64_t(peer) * capacity + start, slotBytes, offset))
        return {};
    const uint64_t bytes = uint64_t(count) * slotBytes;
    if (offset > layout.bytes || bytes > layout.bytes - offset || offset > UINT64_MAX - layout.offset)
        return {};
    return {true, layout.offset + offset};
}

#undef PTO_DISPATCH_HD

#endif // PTO_MOE_EP_SCHEDULE_H_
