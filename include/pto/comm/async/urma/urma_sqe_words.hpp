/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_SQE_WORDS_HPP
#define PTO_COMM_ASYNC_URMA_SQE_WORDS_HPP

#include <cstddef>

#include "pto/comm/async/urma/urma_types.hpp"
#include "pto/comm/async_common/async_types.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

constexpr uint32_t kUrmaBbSizeBytes = kUrmaWqebbSizeBytes;
constexpr uint32_t kUrmaWordsPerBb = kUrmaWordsPerWqebb;
constexpr uint32_t kUrmaSqeWordCount = kUrmaSqeSizeBytes / sizeof(uint64_t);
constexpr uint32_t kUrmaSgeWordCount = kUrmaSgeSizeBytes / sizeof(uint64_t);

constexpr uint32_t kUrmaPlaceOrderNone = 0x00U;
constexpr uint32_t kUrmaPlaceOrderRelax = 0x01U;
constexpr uint32_t kUrmaPlaceOrderStrong = 0x02U;
constexpr uint32_t kUrmaSqeFlagCompOrder = 0x04U;
constexpr uint32_t kUrmaSqeFlagFence = 0x08U;
constexpr uint32_t kUrmaSqeFlagCqe = 0x20U;
constexpr uint32_t kUrmaSqeFlagInline = 0x40U;

constexpr uint32_t kUrmaSqeBbIdxMask = 0xFFFFU;
constexpr uint32_t kUrmaSqeFlagShift = 16U;
constexpr uint32_t kUrmaSqeFlagMask = 0xFFU;
constexpr uint32_t kUrmaSqeTokenEnShift = 28U;
constexpr uint32_t kUrmaSqeTokenEnMask = 0x1U;
constexpr uint32_t kUrmaSqeJettyTypeShift = 29U;
constexpr uint32_t kUrmaSqeJettyTypeMask = 0x3U;
constexpr uint32_t kUrmaSqeOwnerShift = 31U;
constexpr uint32_t kUrmaSqeOwnerMask = 0x1U;
constexpr uint32_t kUrmaSqeTargetHintShift = 32U;
constexpr uint32_t kUrmaSqeTargetHintMask = 0xFFU;
constexpr uint32_t kUrmaSqeOpcodeShift = 40U;
constexpr uint32_t kUrmaSqeOpcodeMask = 0xFFU;
constexpr uint32_t kUrmaSqeInlineLengthShift = 54U;

constexpr uint32_t kUrmaSqeTpnMask = 0x00FFFFFFU;
constexpr uint32_t kUrmaSqeSgeCountShift = 24U;
constexpr uint32_t kUrmaSqeSgeCountFieldMask = 0xFFU;
constexpr uint64_t kUrmaSqeSgeCountMask = static_cast<uint64_t>(kUrmaSqeSgeCountFieldMask) << kUrmaSqeSgeCountShift;
constexpr uint32_t kUrmaSqeTidShift = 32U;
constexpr uint32_t kUrmaSqeTidMask = 0x000FFFFFU;
constexpr uint32_t kUrmaSgeTokenIdShift = 32U;

constexpr uint32_t kUrmaSqeWord0Idx = 0U;
constexpr uint32_t kUrmaSqeWord1Idx = 1U;
constexpr uint32_t kUrmaSqeEidLowWordIdx = 2U;
constexpr uint32_t kUrmaSqeEidHighWordIdx = 3U;
constexpr uint32_t kUrmaSqeTokenValueWordIdx = 4U;
constexpr uint32_t kUrmaSqeRemoteAddrWordIdx = 5U;

// A WQE reaches the SQ as 64-bit words from three writers: the scalar post path
// and the two SIMT gather fill kernels. Each word is packed here once so those
// writers cannot drift apart, and CheckUrmaSqeLayout pins the formulas to the
// UrmaSqeCtx and UrmaSgeCtx bitfields. Macros rather than functions because the
// SIMT kernels need __simt_callee__ copies of the same expressions.
//
// The fields a queue cannot change -- everything UrmaMemInfo contributes -- are
// packed separately from the per-WQE ones so a caller can hoist them. Word 0
// splits across both: the static half is OR-ed with the per-WQE half.

// UrmaSqeCtx DW0 bits 28..30 and DW1 bits 0..7.
#define PTO_URMA_SQE_WORD0_STATIC(tokenEn, rmtJettyType, targetHint)                             \
    ((static_cast<uint64_t>((tokenEn) & kUrmaSqeTokenEnMask) << kUrmaSqeTokenEnShift) |          \
     (static_cast<uint64_t>((rmtJettyType) & kUrmaSqeJettyTypeMask) << kUrmaSqeJettyTypeShift) | \
     (static_cast<uint64_t>((targetHint) & kUrmaSqeTargetHintMask) << kUrmaSqeTargetHintShift))

// UrmaSqeCtx DW0 bits 0..15 / 16..23 / 31 and DW1 bits 8..15.
// Inline WRITE adds its length in DW1 bits 22..31.
#define PTO_URMA_SQE_WORD0(word0Static, sqeBbIdx, flag, owner, opcode)            \
    ((word0Static) | static_cast<uint64_t>((sqeBbIdx) & kUrmaSqeBbIdxMask) |      \
     (static_cast<uint64_t>((flag) & kUrmaSqeFlagMask) << kUrmaSqeFlagShift) |    \
     (static_cast<uint64_t>((owner) & kUrmaSqeOwnerMask) << kUrmaSqeOwnerShift) | \
     (static_cast<uint64_t>((opcode) & kUrmaSqeOpcodeMask) << kUrmaSqeOpcodeShift))

// UrmaSqeCtx DW2 and DW3; rsv2 stays zero.
#define PTO_URMA_SQE_WORD1(tpn, sgeNum, tid)                                                  \
    (static_cast<uint64_t>((tpn) & kUrmaSqeTpnMask) |                                         \
     (static_cast<uint64_t>((sgeNum) & kUrmaSqeSgeCountFieldMask) << kUrmaSqeSgeCountShift) | \
     (static_cast<uint64_t>((tid) & kUrmaSqeTidMask) << kUrmaSqeTidShift))

// UrmaSqeCtx DW8 and DW9; udfType, reduceDataType, reduceOpcode and rsv3 stay zero.
#define PTO_URMA_SQE_WORD4(rmtTokenValue) (static_cast<uint64_t>(rmtTokenValue))

// UrmaSgeCtx len and tokenId. The second SGE word is the local address verbatim.
#define PTO_URMA_SGE_WORD0(len, tokenId) \
    (static_cast<uint64_t>(static_cast<uint32_t>(len)) | (static_cast<uint64_t>(tokenId) << kUrmaSgeTokenIdShift))

// Owner alternates with each lap of the ring, so the NIC can tell a freshly
// written WQE from the one the previous lap left in that slot.
#define PTO_URMA_SQE_OWNER(bbSequence, depth) (((bbSequence) & (depth)) == 0U ? 1U : 0U)

AICORE inline uint64_t UrmaSqeWord0Static(uint32_t tokenEn, uint32_t rmtJettyType, uint32_t targetHint)
{
    return PTO_URMA_SQE_WORD0_STATIC(tokenEn, rmtJettyType, targetHint);
}

AICORE inline uint64_t UrmaSqeWord0(
    uint64_t word0Static, uint32_t sqeBbIdx, uint32_t flag, uint32_t owner, uint32_t opcode)
{
    return PTO_URMA_SQE_WORD0(word0Static, sqeBbIdx, flag, owner, opcode);
}

AICORE inline uint64_t UrmaSqeWord1(uint32_t tpn, uint32_t sgeNum, uint32_t tid)
{
    return PTO_URMA_SQE_WORD1(tpn, sgeNum, tid);
}

AICORE inline uint64_t UrmaSgeWord0(uint32_t len, uint32_t tokenId) { return PTO_URMA_SGE_WORD0(len, tokenId); }

AICORE inline void VerifyUrmaSqeWordOffsets()
{
    static_assert(sizeof(UrmaSqeCtx) == kUrmaSqeSizeBytes, "URMA SQE must be 48 bytes");
    static_assert(sizeof(UrmaSgeCtx) == kUrmaSgeSizeBytes, "URMA SGE must be 16 bytes");
    static_assert(
        kUrmaSqeWordCount + kUrmaSgeWordCount == kUrmaWordsPerBb, "A single-SGE URMA WQE must fill one 64-byte WQEBB");

    // Pins each formula to the byte offset it encodes, so a field that moves
    // within the SQE fails here instead of silently landing in another word.
    static_assert(kUrmaSqeRmtEidLOffset == kUrmaSqeEidLowWordIdx * sizeof(uint64_t), "URMA SQE EID low word moved");
    static_assert(kUrmaSqeRmtEidHOffset == kUrmaSqeEidHighWordIdx * sizeof(uint64_t), "URMA SQE EID high word moved");
    static_assert(
        kUrmaSqeRmtAddrLOffset == kUrmaSqeRemoteAddrWordIdx * sizeof(uint64_t), "URMA SQE remote address word moved");
    static_assert(
        kUrmaSqeRmtAddrHOffset == kUrmaSqeRemoteAddrWordIdx * sizeof(uint64_t) + sizeof(uint32_t),
        "URMA SQE remote address word moved");
    static_assert(offsetof(UrmaSqeCtx, rmtEidL) == kUrmaSqeRmtEidLOffset, "URMA SQE EID offset mismatch");
    static_assert(offsetof(UrmaSqeCtx, rmtEidH) == kUrmaSqeRmtEidHOffset, "URMA SQE EID offset mismatch");
    static_assert(
        offsetof(UrmaSqeCtx, rmtTokenValue) == kUrmaSqeTokenValueWordIdx * sizeof(uint64_t),
        "URMA SQE token value word moved");
    static_assert(
        offsetof(UrmaSqeCtx, rmtAddrLOrTokenId) == kUrmaSqeRmtAddrLOffset, "URMA SQE remote address offset mismatch");
    static_assert(offsetof(UrmaSgeCtx, va) == sizeof(uint64_t), "URMA SGE local address word moved");
}

// Copies object storage into an aligned word. A uint64_t* into the object would
// read it through an incompatible type.
AICORE inline uint64_t UrmaCopyObjectWord(const void* object, uint32_t wordIndex)
{
    uint64_t word = 0U;
    const auto* bytes = static_cast<const uint8_t*>(object);
    __builtin_memcpy(&word, bytes + static_cast<uint32_t>(wordIndex * sizeof(word)), sizeof(word));
    return word;
}

AICORE inline bool CheckUrmaSgeLayout()
{
    constexpr uint32_t kSampleLen = 0x00FF1234U;
    constexpr uint32_t kSampleTokenId = 0x76543210U;
    constexpr uint64_t kSampleVa = 0x0123456789ABCDEFULL;

    UrmaSgeCtx sge{};
    sge.len = kSampleLen;
    sge.tokenId = kSampleTokenId;
    sge.va = kSampleVa;
    if (UrmaCopyObjectWord(&sge, 0U) != UrmaSgeWord0(kSampleLen, kSampleTokenId) ||
        UrmaCopyObjectWord(&sge, 1U) != kSampleVa) {
        return false;
    }

    // StageUrmaSqe rewrites only the length half of the SGE length/token word,
    // which assumes the length occupies the low 32 bits in memory. Confirm that
    // against the bitfields instead of trusting the target's byte order.
    const uint64_t packedSge = UrmaSgeWord0(kSampleLen, kSampleTokenId);
    uint32_t sgeHalves[2] = {0U, 0U};
    __builtin_memcpy(sgeHalves, &packedSge, sizeof(sgeHalves));
    return sgeHalves[0] == kSampleLen && sgeHalves[1] == kSampleTokenId;
}

// Runs once per session, and reports rather than traps so CPU-SIM and NPU fail
// the same way: the caller refuses to build the session. A mismatch means the
// packing above no longer agrees with the SQE bitfields, which no transfer test
// can catch from the outside -- the NIC would read a well-formed WQE that
// describes the wrong transfer.
AICORE inline bool CheckUrmaSqeLayout()
{
    VerifyUrmaSqeWordOffsets();

    constexpr uint32_t kSampleBbIdx = 0x1234U;
    constexpr uint32_t kSampleFlag = 0xA5U;
    constexpr uint32_t kSampleOpcode = 0x0BU;
    constexpr uint32_t kSampleTargetHint = 0x5AU;
    constexpr uint32_t kSampleJettyType = 0x2U;
    constexpr uint32_t kSampleTpn = 0x00ABCDEFU;
    constexpr uint32_t kSampleSgeNum = 0x07U;
    constexpr uint32_t kSampleTid = 0x000FEDCU;
    constexpr uint32_t kSampleTokenValue = 0x89ABCDEFU;

    UrmaSqeCtx sqe{};
    sqe.sqeBbIdx = static_cast<uint16_t>(kSampleBbIdx);
    sqe.flag = kSampleFlag;
    sqe.rsv0 = 0U;
    sqe.nf = 0U;
    sqe.tokenEn = 1U;
    sqe.rmtJettyType = kSampleJettyType;
    sqe.owner = 1U;
    sqe.targetHint = kSampleTargetHint;
    sqe.opcode = kSampleOpcode;
    sqe.rsv1 = 0U;
    sqe.tpId = kSampleTpn;
    sqe.sgeNum = kSampleSgeNum;
    sqe.rmtJettyOrSegId = kSampleTid;
    sqe.rsv2 = 0U;
    sqe.rmtTokenValue = kSampleTokenValue;
    sqe.udfType = 0U;
    sqe.reduceDataType = 0U;
    sqe.reduceOpcode = 0U;
    sqe.rsv3 = 0U;
    sqe.inlineMsgLen = sizeof(int32_t);

    const uint64_t word0Static = UrmaSqeWord0Static(1U, kSampleJettyType, kSampleTargetHint);
    const uint64_t inlineLength = static_cast<uint64_t>(sizeof(int32_t)) << kUrmaSqeInlineLengthShift;
    const bool sqeValid =
        UrmaCopyObjectWord(&sqe, kUrmaSqeWord0Idx) ==
            (UrmaSqeWord0(word0Static, kSampleBbIdx, kSampleFlag, 1U, kSampleOpcode) | inlineLength) &&
        UrmaCopyObjectWord(&sqe, kUrmaSqeWord1Idx) == UrmaSqeWord1(kSampleTpn, kSampleSgeNum, kSampleTid) &&
        UrmaCopyObjectWord(&sqe, kUrmaSqeTokenValueWordIdx) == PTO_URMA_SQE_WORD4(kSampleTokenValue);
    return sqeValid && CheckUrmaSgeLayout();
}

// Packs the SQE fields a queue cannot change. UrmaMemInfo and the EID it points
// at both live in GM, so a post that rebuilt these per WQE paid nine GM loads
// for values that were already fixed when the queue was created.
AICORE inline void BuildUrmaSqeTemplate(__gm__ const UrmaMemInfo* remoteMem, uint32_t sgeNum, UrmaSqeTemplate& tmpl)
{
    __gm__ const uint64_t* eid = reinterpret_cast<__gm__ const uint64_t*>(remoteMem->eidAddr);
    tmpl.word0Static =
        UrmaSqeWord0Static(remoteMem->tokenValueValid ? 1U : 0U, remoteMem->rmtJettyType, remoteMem->targetHint);
    tmpl.word1 = UrmaSqeWord1(remoteMem->tpn, sgeNum, remoteMem->tid);
    tmpl.eidL = eid[0];
    tmpl.eidH = eid[1];
    tmpl.word4 = PTO_URMA_SQE_WORD4(remoteMem->rmtTokenValue);
    tmpl.localTokenId = remoteMem->localTokenId;
    tmpl.notifyTokenId = remoteMem->notifyTokenId;
    tmpl.remoteAddr = remoteMem->addr;
    tmpl.remoteLen = remoteMem->len;
    tmpl.peer = 0U;
    tmpl.jettyIndex = 0U;
    tmpl.valid = 0U;
}

// Cache the single-SGE transfer template; multi-SGE and zero-SGE callers patch
// word1's SGE count on a local copy via UrmaSqeTemplateWithSgeCount.
AICORE inline const UrmaSqeTemplate& ResolveUrmaSqeTemplate(
    const AsyncSession& session, __gm__ const UrmaMemInfo* remoteMem, uint32_t peer, uint32_t jettyIndex)
{
    UrmaSqeTemplate& cached = session.rt.urma.sqeTemplate;
    if (cached.valid != 0U && cached.peer == peer && cached.jettyIndex == static_cast<uint16_t>(jettyIndex)) {
        return cached;
    }
    BuildUrmaSqeTemplate(remoteMem, 1U, cached);
    cached.peer = peer;
    cached.jettyIndex = static_cast<uint16_t>(jettyIndex);
    cached.valid = 1U;
    session.rt.urma.stagingPrefilledBbCount = 0U;
    return cached;
}

AICORE PTO_INLINE bool UrmaTemplateCoversRemote(
    const UrmaSqeTemplate& tmpl, __gm__ uint8_t* remoteAddress, uint64_t bytes)
{
    const uint64_t begin = tmpl.remoteAddr;
    const uint64_t end = begin + tmpl.remoteLen;
    const uint64_t address = reinterpret_cast<uint64_t>(remoteAddress);
    return bytes != 0U && end >= begin && address >= begin && address <= end && bytes <= end - address;
}

AICORE inline UrmaSqeTemplate UrmaSqeTemplateWithSgeCount(const UrmaSqeTemplate& baseTemplate, uint32_t sgeNum)
{
    UrmaSqeTemplate sqeTemplate = baseTemplate;
    sqeTemplate.word1 = (baseTemplate.word1 & ~kUrmaSqeSgeCountMask) |
                        (static_cast<uint64_t>(sgeNum & kUrmaSqeSgeCountFieldMask) << kUrmaSqeSgeCountShift);
    return sqeTemplate;
}

// Writes the 48-byte SQE as six whole words. Nothing is read back, so the
// untouched reserved fields cost no GM traffic.
//
// WordPtr is deduced so the same packing serves both destinations: __gm__ for a
// scalar write straight into the SQ, __ubuf__ for a WQE staged in UB and moved
// by MTE3. Keeping one definition is what makes the two paths unable to drift.
template <typename WordPtr>
AICORE inline void WriteUrmaSqeWords(
    WordPtr words, const UrmaSqeTemplate& sqeTemplate, uint32_t sqeBbIdx, uint32_t flag, uint32_t owner,
    uint32_t opcode, uint64_t remoteAddr, uint32_t inlineBytes = 0U)
{
    const uint64_t inlineLength = static_cast<uint64_t>(inlineBytes) << kUrmaSqeInlineLengthShift;
    words[kUrmaSqeWord0Idx] = UrmaSqeWord0(sqeTemplate.word0Static, sqeBbIdx, flag, owner, opcode) | inlineLength;
    words[kUrmaSqeWord1Idx] = inlineBytes == 0U ? sqeTemplate.word1 : sqeTemplate.word1 & ~kUrmaSqeSgeCountMask;
    words[kUrmaSqeEidLowWordIdx] = sqeTemplate.eidL;
    words[kUrmaSqeEidHighWordIdx] = sqeTemplate.eidH;
    words[kUrmaSqeTokenValueWordIdx] = sqeTemplate.word4;
    words[kUrmaSqeRemoteAddrWordIdx] = remoteAddr;
}

template <typename WordPtr>
AICORE inline void WriteUrmaSgeWords(WordPtr words, uint32_t byteLength, uint32_t tokenId, uint64_t localAddr)
{
    words[0] = UrmaSgeWord0(byteLength, tokenId);
    words[1] = localAddr;
}

// ============================================================================
// UB staging prefill. Four of the eight words a single-SGE WQE needs (w1..w4)
// and the high half of w6 (localTokenId) are invariant for a given queue. MTE3
// reads the UB arena without modifying it, so later WQEs in the same owned run
// rewrite only w0, w5, the 32-bit length half of w6, and w7. Once the run is
// flushed and scratch is released, those words are gone: the caller may reuse
// the tile, and the next run has to prefill again.
// ============================================================================
constexpr uint32_t kUrmaSgeLenTokenWordIdx = kUrmaSqeWordCount;
constexpr uint32_t kUrmaSgeLenHalfWordIdx = kUrmaSgeLenTokenWordIdx * 2U;
constexpr uint32_t kUrmaSgeAddrWordIdx = kUrmaSqeWordCount + 1U;

AICORE inline void PrefillUrmaStagingHeader(__ubuf__ uint64_t* words, const UrmaSqeTemplate& sqeTemplate)
{
    words[kUrmaSqeWord1Idx] = sqeTemplate.word1;
    words[kUrmaSqeEidLowWordIdx] = sqeTemplate.eidL;
    words[kUrmaSqeEidHighWordIdx] = sqeTemplate.eidH;
    words[kUrmaSqeTokenValueWordIdx] = sqeTemplate.word4;
    words[kUrmaSgeLenTokenWordIdx] = UrmaSgeWord0(0U, sqeTemplate.localTokenId);
}

AICORE inline uint64_t UrmaStagingWord0Base(const UrmaSqeTemplate& sqeTemplate, uint32_t flag, uint32_t opcode)
{
    return PTO_URMA_SQE_WORD0(sqeTemplate.word0Static, 0U, flag, 0U, opcode);
}

AICORE inline void StageUrmaSqe(
    __ubuf__ uint64_t* words, uint64_t word0Base, uint32_t sqeBbIdx, uint32_t owner, uint64_t remoteAddr,
    uint32_t byteLength, uint64_t localAddr)
{
    words[kUrmaSqeWord0Idx] = word0Base | static_cast<uint64_t>(sqeBbIdx & kUrmaSqeBbIdxMask) |
                              (static_cast<uint64_t>(owner & kUrmaSqeOwnerMask) << kUrmaSqeOwnerShift);
    words[kUrmaSqeRemoteAddrWordIdx] = remoteAddr;
    reinterpret_cast<__ubuf__ uint32_t*>(words)[kUrmaSgeLenHalfWordIdx] = byteLength;
    words[kUrmaSgeAddrWordIdx] = localAddr;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_SQE_WORDS_HPP
