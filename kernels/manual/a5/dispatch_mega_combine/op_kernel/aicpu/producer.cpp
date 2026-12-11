/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "op_kernel/aicpu/workers.h"
#include "op_kernel/aicpu/control_memory.h"
#include "op_kernel/schedule/gmm_schedule.hpp"

namespace {

using mega_moe_aicpu::Cancelled;
using mega_moe_aicpu::LoadAcquire;
using mega_moe_aicpu::StoreRelease;
using mega_moe_aicpu::WaitHint;

constexpr uint32_t kAckWordCount = (kMegaMoeFixedPhysicalAicNum + 7U) / 8U;
using AckWord = uint64_t __attribute__((may_alias));
constexpr uint32_t kMailboxStoreWords = 8U; // one 32-byte paired NEON store
constexpr uint32_t kMailboxImageWords =
    (kMegaMoeFixedPhysicalAicNum + kMailboxStoreWords - 1U) / kMailboxStoreWords * kMailboxStoreWords;
static_assert(kGmmMailboxEmptyTicket == 0U);
static_assert(kMailboxImageWords * sizeof(uint32_t) == GmmMailboxP2cStorageBytes(kMegaMoeFixedPhysicalAicNum));

// P is the sole writer after kernelReady. AICs only read their own aligned
// uint32_t slots. Rewriting unchanged words must preserve the last published
// ticket (not the cleared outstanding/credit state). The image and workspace
// are both aligned and padded for complete 32-byte stores. The whole image
// need not become visible atomically: each consumer uses only its own word.
inline void PublishMailboxImage(uint32_t* dst, const uint32_t* image, uint32_t lanes)
{
    // Caller publishes the payload ordering barrier before copying the image.
    for (uint32_t i = 0U; i < lanes; i += kMailboxStoreWords) {
        asm volatile("ldp q0, q1, [%[src]]\n\t"
                     "stp q0, q1, [%[dst]]" ::[src] "r"(image + i),
                     [dst] "r"(dst + i)
                     : "v0", "v1", "memory");
    }
}

struct Lane {
    uint8_t ack = kGmmMailboxProgressEmpty;
    uint32_t outstanding = kGmmMailboxEmptyTicket;
};

class Producer {
public:
    Producer(uint8_t* workspace, const MegaMoeTilingData& tiling)
        : workspace_(workspace),
          t_(tiling),
          lanes_(tiling.fixedGroupTiling.physicalAicNum),
          experts_(tiling.megaMoeInfo.expertPerRank)
    {}

    uint32_t Run(MegaMoeAicpuControl& control, uint32_t generation)
    {
        control_ = &control;

        directMask_ = emptyMask_ = (1ULL << lanes_) - 1ULL;

        // Run from kernelReady, not metadataComplete. Record DirectEnd as
        // soon as each AIC advertises credit; never reset these lane masks
        // when the cumulative counts become available.
        while (LoadAcquire(Sync(kMegaMoeFixedSyncFrontMetadataReadySlot)) != kMegaMoeFixedFrontMetadataReadyMarker) {
            if (Cancelled(control, generation))
                return 1U;
            ScanStartupAcks();
        }

        PrepareTasks();

        // AICs may already be executing Direct. The generatedTail is
        // published after the last GMM1 descriptor, independently of GMM2
        // descriptor construction and expanded-row metadata.
        const auto* descriptors =
            reinterpret_cast<const MegaMoeGmmQueueControl*>(workspace_ + t_.gmmSchedulerTiling.gmm1.controlOffset);

        while (LoadAcquire(&descriptors->generatedTail) < static_cast<int32_t>(taskBase_[experts_])) {
            if (Cancelled(control, generation))
                return 1U;
            ScanStartupAcks();
        }

        // GMM2 handoff retains the existing Gmm2EntryReady gate, which is
        // published by the control worker after both descriptor tables exist.

        // After admission, P drains its lanes normally. The host aborts all
        // submitted streams on execution failure; no cancel polling in PC.
        while (doneLanes_ < lanes_) {
            ReadReadyTail();
            ReadAcks();
            AdvanceSplit();
            RefillMailboxes();
            if (++laneCursor_ == lanes_)
                laneCursor_ = 0U;
            WaitHint();
        }

        return 0U;
    }

private:
    void ScanStartupAcks()
    {
        ReadAcks();

        WaitHint();
    }

    int32_t* Sync(uint32_t slot) const
    {
        return reinterpret_cast<int32_t*>(
            workspace_ + t_.fixedGroupTiling.syncOffset + static_cast<uint64_t>(slot) * kMegaMoeFixedSyncSlotBytes);
    }

    void PrepareTasks()
    {
        const auto* sums = reinterpret_cast<const int32_t*>(workspace_ + t_.frontReorderTiling.cumsumMMOffset);
        const uint32_t rankSize = t_.runtimeInfo.rankSize;
        const uint32_t gmm1TileN = GmmCommonTileN(t_.megaMoeInfo.N / 2U);
        const uint32_t gmm2TileN = GmmCommonTileN(t_.megaMoeInfo.K);
        uint32_t previousEnd = 0U;
        for (uint32_t e = 0U; e < experts_; ++e) {
            const uint32_t end = static_cast<uint32_t>(LoadAcquire(sums + (e + 1ULL) * rankSize - 1U));
            const uint32_t blocks = GmmCommonTileM(end - previousEnd);
            previousEnd = end;
            taskBase_[e + 1U] = taskBase_[e] + blocks * gmm1TileN;
            gmm2Tasks_ += blocks * gmm2TileN;
        }

        const auto& fixed = t_.fixedGroupTiling;
        wave0End_ = fixed.gmm1FirstWaveEnd;
        publishExpert_ = fixed.gmm1FullAicEnd;
        readyTail_ = taskBase_[publishExpert_];
        publishTail_ = readyTail_;
    }

    void ReadReadyTail()
    {
        if (readyTail_ == taskBase_[experts_])
            return;
        const uint32_t observed = LoadAcquire(&control_->gmm1ReadyTail);
        if (observed > readyTail_)
            readyTail_ = observed;
    }

    void ReadAcks()
    {
        // Each eight contiguous ACK bytes occupy one uint64_t.
        // AICs own disjoint bytes; a mixed-age snapshot remains safe.
        const auto& mailbox = t_.gmmSchedulerTiling.mailbox;
        const auto* progress = reinterpret_cast<const AckWord*>(workspace_ + mailbox.c2pOffset);
        alignas(16) AckWord snapshot[kAckWordCount];
        const uint32_t words = (lanes_ + 7U) / 8U;

        static_assert(kAckWordCount >= 4U && kAckWordCount <= 5U);
        asm volatile("ldp q0, q1, [%[src]]\n\t"
                     "stp q0, q1, [%[dst]]" ::[src] "r"(progress),
                     [dst] "r"(snapshot)
                     : "v0", "v1", "memory");
        if (words > 4U)
            snapshot[4U] = __atomic_load_n(progress + 4U, __ATOMIC_RELAXED);

        mega_moe_aicpu::AcquirePayload();

        for (uint32_t w = 0U; w < words; ++w) {
            const uint64_t current = snapshot[w];
            uint64_t changed = current ^ previousAck_[w];
            previousAck_[w] = current;
            while (changed != 0U) {
                const uint32_t shift = static_cast<uint32_t>(__builtin_ctzll(changed)) & ~7U;
                changed &= ~(0xffULL << shift);
                const uint32_t i = w * 8U + shift / 8U;
                if (i >= lanes_)
                    break;
                const uint64_t bit = 1ULL << i;
                const uint8_t value = static_cast<uint8_t>(current >> shift);
                if ((directMask_ & bit) && value == kGmmMailboxProgressGmm1DirectEnd) {
                    directMask_ &= ~bit;
                    gmm1Mask_ |= bit;

                    continue;
                }
                Lane& lane = state_[i];
                if (lane.outstanding == kGmmMailboxEmptyTicket || value != NextGmmMailboxProgressAck(lane.ack))
                    continue;
                lane.ack = value;

                if (lane.outstanding == kGmmMailboxTerminalTicket) {
                    directMask_ &= ~bit;
                    gmm1Mask_ &= ~bit;
                    gmm2Mask_ &= ~bit;
                    ++doneLanes_;
                } else {
                    emptyMask_ |= bit;
                }
                lane.outstanding = kGmmMailboxEmptyTicket;
            }
        }
    }

    void AdvanceSplit()
    {
        if (!splitPlanned_) {
            if (LoadAcquire(Sync(kMegaMoeFixedSyncGmm2EntryReadySlot)) != kMegaMoeFixedGmm2EntryReadyMarker)
                return;

            while (publishExpert_ < experts_ && publishTail_ >= taskBase_[publishExpert_ + 1U])
                ++publishExpert_;
            const uint32_t anchor =
                ResolveRuntimeGmmCalcStartExpert(t_.megaMoeInfo.M, wave0End_, publishExpert_, experts_);
            const uint32_t cutover =
                ResolveRuntimeGmmCutoverExpert(publishExpert_, publishTail_, taskBase_[publishExpert_], experts_);
            cutoverTicket_ = taskBase_[cutover];
            group1Lanes_ = t_.fixedGroupTiling.runtimeGmm1GroupSizeByCalcStartExpert[anchor];
            const uint32_t packed =
                (anchor & 0x3fU) | ((cutover & 0x3fU) << 6U) | ((group1Lanes_ & 0x3fU) << 12U) | 0x40000000U;
            StoreRelease(Sync(kMegaMoeFixedSyncGmm1SplitDecisionSlot), static_cast<int32_t>(packed));
            splitPlanned_ = true;
        }
        splitActive_ = publishTail_ >= cutoverTicket_;
    }

    uint32_t NextGmm2OrTerminal()
    {
        if (gmm2Next_ == gmm2Tasks_)
            return kGmmMailboxTerminalTicket;
        return t_.gmmSchedulerTiling.mailbox.gmm2TicketBase + gmm2Next_++;
    }

    void Issue(uint32_t index, uint32_t ticket)
    {
        state_[index].outstanding = ticket;
        mailboxImage_[index] = ticket;
        emptyMask_ &= ~(1ULL << index);
        ++pendingCount_;
    }

    void FlushTickets()
    {
        if (pendingCount_ == 0U)
            return;
        auto* slots = reinterpret_cast<MegaMoeGmmP2cSlot*>(workspace_ + t_.gmmSchedulerTiling.mailbox.p2cOffset);

        // Publish the full mailbox image after the descriptor/ready gates.
        // For 28/32 AIC this is 128 bytes (four STP Q); for 36 AIC the padded
        // tail adds one 32-byte store. No per-ticket release store is needed.

        mega_moe_aicpu::PublishPayload();

        PublishMailboxImage(reinterpret_cast<uint32_t*>(slots), mailboxImage_, lanes_);

        pendingCount_ = 0U;
    }

    void RefillMailboxes()
    {
        // Match the existing adjacent GMM2 pair priority and rotating cursor.
        const uint64_t steady = gmm2Mask_ & emptyMask_;
        uint64_t pairs = steady & (steady >> 1U) & 0x5555555555555555ULL;
        while (pairs != 0U) {
            const uint32_t i = static_cast<uint32_t>(__builtin_ctzll(pairs));
            pairs &= pairs - 1U;
            Issue(i, NextGmm2OrTerminal());
            Issue(i + 1U, NextGmm2OrTerminal());
        }

        uint64_t handoff = 0U;
        if (splitActive_) {
            const uint64_t group1 = (1ULL << group1Lanes_) - 1ULL;
            handoff = (directMask_ | gmm1Mask_) & ~group1;
            if (publishTail_ >= taskBase_[experts_])
                handoff |= gmm1Mask_ & group1;
        }
        const uint64_t gmm2Refill = gmm2Mask_ | handoff;
        uint64_t gmm1Refill = gmm1Mask_ & ~gmm2Refill & emptyMask_;
        if (publishTail_ >= readyTail_) {
            gmm1Refill = 0U;
        }
        uint64_t visit = (gmm2Refill & emptyMask_) | gmm1Refill;
        uint32_t cursor = laneCursor_;
        while (visit != 0U) {
            const uint64_t atOrAfter = visit & (~0ULL << cursor);
            const uint32_t i = static_cast<uint32_t>(__builtin_ctzll(atOrAfter != 0U ? atOrAfter : visit));
            const uint64_t bit = 1ULL << i;
            visit &= ~bit;
            cursor = i + 1U == lanes_ ? 0U : i + 1U;
            if (gmm2Refill & bit) {
                directMask_ &= ~bit;
                gmm1Mask_ &= ~bit;
                gmm2Mask_ |= bit;
                Issue(i, NextGmm2OrTerminal());
            } else if (publishTail_ < readyTail_) {
                Issue(i, kGmmMailboxFirstTaskTicket + publishTail_++);
            }
        }

        FlushTickets();
    }

    uint8_t* workspace_;
    MegaMoeAicpuControl* control_ = nullptr;
    const MegaMoeTilingData& t_;
    uint32_t lanes_, experts_;
    Lane state_[kMegaMoeFixedPhysicalAicNum]{};
    // Preserve the previous ticket even after its ACK releases the lane.
    alignas(32) uint32_t mailboxImage_[kMailboxImageWords]{};
    AckWord previousAck_[kAckWordCount]{};
    uint64_t directMask_ = 0U, gmm1Mask_ = 0U, gmm2Mask_ = 0U, emptyMask_ = 0U;
    uint32_t pendingCount_ = 0U;
    uint32_t taskBase_[kMegaMoeFixedMaxExperts + 1U]{};
    uint32_t wave0End_ = 0U, publishExpert_ = 0U;
    uint32_t readyTail_ = 0U, publishTail_ = 0U;
    uint32_t gmm2Tasks_ = 0U, gmm2Next_ = 0U;
    uint32_t cutoverTicket_ = 0U, group1Lanes_ = 0U;
    bool splitPlanned_ = false, splitActive_ = false;
    uint32_t laneCursor_ = 0U, doneLanes_ = 0U;
};

// A single P owns every GMM2 tile. After the first split the suffix
// may prefetch; prefix lanes are admitted independently when either
// paired reader enters GMM2. A small two-reader window limits reservations
// on a slow lane. Readiness is per expert, matching AcquireInputReady.
uint32_t RunW4Gmm2Pc(
    uint8_t* workspace, const MegaMoeTilingData& t, MegaMoeAicpuControl& control, uint32_t generation, uint32_t group1)
{
    const uint32_t cores = t.fixedGroupTiling.physicalAicNum;
    const uint32_t experts = t.megaMoeInfo.expertPerRank;
    const uint32_t ranks = t.runtimeInfo.rankSize;
    if (!ranks || !experts || experts > kMegaMoeFixedMaxExperts || !cores || cores > kMegaMoeFixedPhysicalAicNum ||
        group1 >= cores)
        return 2U;
    const auto* sums = reinterpret_cast<const uint32_t*>(workspace + t.frontReorderTiling.cumsumMMOffset);
    auto* pcBase = workspace + t.w4Gmm2PcOffset;
    auto* tickets = reinterpret_cast<uint64_t*>(pcBase);
    constexpr uint32_t group = kW4PcAckGroupLanes;
    const uint32_t groups = W4PcAckGroups(cores);
    const uint32_t padded = W4PcPaddedCores(cores);
    uint32_t aicNext[kW4PcMaxLanes]{}, weightNext[kW4PcMaxLanes]{};
    uint64_t lastA[kW4PcMaxLanes / 4U]{}, lastW[kW4PcMaxLanes / 4U]{};
    alignas(64) uint64_t image[kW4Gmm2PcDepth][kW4PcMaxLanes]{};
    uint64_t dirty[kW4Gmm2PcDepth]{};
    const uint64_t all = (uint64_t{1} << cores) - 1U;
    uint64_t admitted = all & (~uint64_t{0} << group1);
    uint64_t terminal = 0U, refill = admitted;
    const auto* deps = reinterpret_cast<const uint8_t*>(workspace + t.gmmSchedulerTiling.gmm2.dependencyOffset);
    const uint32_t nTiles = GmmCommonTileN(t.megaMoeInfo.K);
    const uint32_t w1NTiles = GmmCommonTileN(t.megaMoeInfo.N / 2U);
    uint32_t mTiles[kMegaMoeFixedMaxExperts] = {};
    uint32_t nextTile[kMegaMoeFixedMaxExperts] = {};
    uint32_t issued[kMegaMoeFixedPhysicalAicNum] = {};
    uint64_t pending = 0U, ready = 0U;
    uint32_t begin = 0U, total = 0U, assigned = 0U, done = 0U;
    for (uint32_t e = 0; e < experts; ++e) {
        const uint32_t end = LoadAcquire(sums + (e + 1U) * ranks - 1U);
        if (end < begin)
            return 2U;
        mTiles[e] = GmmCommonTileM(end - begin);
        begin = end;
        if (mTiles[e] != 0U) {
            total += mTiles[e] * nTiles;
            pending |= uint64_t{1} << e;
        }
    }
    // Probe only when another tile is needed; remember ready experts.
    // Skip an unready expert rather than blocking all consumers on it.
    auto nextControl = [&](uint32_t& packed) {
        if (ready == 0U) {
            uint64_t mask = pending;
            while (mask != 0U) {
                const uint32_t e = static_cast<uint32_t>(__builtin_ctzll(mask));
                const uint64_t bit = uint64_t{1} << e;
                mask &= ~bit;
                const auto* dep = reinterpret_cast<const uint32_t*>(deps + uint64_t(e) * kMegaMoeFixedSyncSlotBytes);
                if (LoadAcquire(dep) >= mTiles[e] * w1NTiles) {
                    ready |= bit;
                    pending &= ~bit;
                    break;
                }
            }
        }
        if (ready == 0U)
            return false;
        const uint32_t e = static_cast<uint32_t>(__builtin_ctzll(ready));
        MegaMoeGmmTask task{};
        task.flags = kGmmTaskFlagNormal;
        task.expert = e;
        GmmCommonGetBlockCoordMN(nextTile[e]++, mTiles[e], nTiles, task.blockM, task.blockN);
        if (nextTile[e] == mTiles[e] * nTiles)
            ready &= ~(uint64_t{1} << e);
        packed = PackGmmTaskControl(task);
        ++assigned;
        return true;
    };

    // Match the old single-P algorithm: snapshot C2P first, decode only
    // changed lanes, accumulate the next immutable P2C image in local memory,
    // and publish it in a separate batched store phase.
    auto update = [&](uint32_t c) {
        const uint64_t bit = uint64_t{1} << c;
        if (terminal & bit)
            return;
        if (aicNext[c] != 0U || weightNext[c] != 0U)
            admitted |= bit;
        const uint32_t a = W4PcConsumed(aicNext[c]);
        const uint32_t b = W4PcConsumed(weightNext[c]);
        const uint32_t consumed = a < b ? a : b;
        if ((admitted & bit) && issued[c] < consumed + kW4Gmm2PcAhead)
            refill |= bit;
        else
            refill &= ~bit;
    };
    auto snapshot = [&](const uint8_t* bytes) -> uint64_t {
        return __atomic_load_n(reinterpret_cast<const uint32_t*>(bytes), __ATOMIC_RELAXED);
    };
    auto decode = [&](uint32_t g, uint64_t value, uint64_t& last, uint32_t* cursor, uint64_t& changed) {
        uint64_t diff = value ^ last;
        last = value;
        while (diff) {
            const uint32_t shift = static_cast<uint32_t>(__builtin_ctzll(diff)) & ~7U;
            diff &= ~(0xffULL << shift);
            const uint32_t c = g * group + shift / 8U;
            if (c < cores) {
                cursor[c] = W4PcAdvanceAck(cursor[c], static_cast<uint8_t>(value >> shift));
                changed |= uint64_t{1} << c;
            }
        }
    };
    auto readAcks = [&]() {
        uint64_t changed = 0U;
        uint64_t a[kW4PcMaxLanes / 4U], w[kW4PcMaxLanes / 4U];
        const auto* base = pcBase + W4PcAckBase(cores);
#pragma GCC unroll 4
        for (uint32_t g = 0U; g < groups; ++g) {
            a[g] = snapshot(base + uint64_t(2U * g) * kW4PcAckGroupStride);
            w[g] = snapshot(base + uint64_t(2U * g + 1U) * kW4PcAckGroupStride);
        }
        for (uint32_t g = 0U; g < groups; ++g) {
            decode(g, a[g], lastA[g], aicNext, changed);
            decode(g, w[g], lastW[g], weightNext, changed);
        }
        while (changed) {
            const uint32_t c = static_cast<uint32_t>(__builtin_ctzll(changed));
            changed &= changed - 1U;
            update(c);
        }
    };

    auto flush = [&]() {
        // One publication barrier per nonempty batch, as in the old P.
        // A 64-bit word carries its own sequence and control. Use STP X
        // pairs of naturally aligned 64-bit stores rather than relying on
        // a 128-bit SIMD access being indivisible. Rewriting an unchanged
        // adjacent lane preserves exactly the last issued ticket.
        mega_moe_aicpu::PublishPayload();
        for (uint32_t s = 0U; s < kW4Gmm2PcDepth; ++s) {
            uint64_t visit = dirty[s];
            dirty[s] = 0U;
            while (visit) {
                const uint32_t c = static_cast<uint32_t>(__builtin_ctzll(visit)) & ~1U;
                visit &= ~(uint64_t{3} << c);
                auto* dst = tickets + uint64_t(s) * padded + c;
                const auto* src = image[s] + c;
                asm volatile("stp %x[x], %x[y], [%[dst]]" ::[x] "r"(src[0]), [y] "r"(src[1]), [dst] "r"(dst)
                             : "memory");
            }
        }
    };
    uint32_t cursor = group1, idleRounds = 0U;
    while (done != cores) {
        readAcks();
        if (assigned == total)
            refill |= all & ~admitted & ~terminal;
        uint64_t visit = refill & ~terminal;
        bool progress = false;
        while (visit) {
            const uint64_t atOrAfter = visit & (~uint64_t{0} << cursor);
            const uint32_t c = static_cast<uint32_t>(__builtin_ctzll(atOrAfter ? atOrAfter : visit));
            const uint64_t bit = uint64_t{1} << c;
            visit &= ~bit;
            cursor = c + 1U == cores ? 0U : c + 1U;
            uint32_t packed;
            if (assigned == total) {
                MegaMoeGmmTask end{};
                end.flags = kGmmTaskFlagStageEnd;
                packed = PackGmmTaskControl(end);
                terminal |= bit;
                refill &= ~bit;
                ++done;
            } else if (!nextControl(packed)) {
                break;
            }
            const uint32_t seq = ++issued[c], slot = W4PcSlot(seq);
            image[slot][c] = W4PcPack(seq, packed);
            dirty[slot] |= bit;
            update(c);
            progress = true;
        }
        if (progress) {
            flush();
            idleRounds = 0U;
        } else {
            // Avoid a GM Cancel load on every idle scan; retain bounded
            // abort polling for the host protocol/failure path.
            if ((idleRounds++ & 63U) == 0U && Cancelled(control, generation))
                return 1U;
            WaitHint();
        }
        if (++cursor == cores)
            cursor = 0U;
    }
    return 0U;
}

// P grants full-core GMM1 waves, then closes the common first range as
// soon as Metadata/PreSum/Dispatch are ready. No first-boundary rendezvous.
// The PC ring owns all GMM2 tile assignment.
uint32_t RunDirectCoordinator(
    uint8_t* workspace, const MegaMoeTilingData& t, MegaMoeAicpuControl& control, uint32_t generation)
{
    const auto& fixed = t.fixedGroupTiling;
    const uint32_t cores = fixed.physicalAicNum, experts = t.megaMoeInfo.expertPerRank;
    auto slot = [&](uint32_t i) {
        return reinterpret_cast<uint32_t*>(workspace + t.directScheduleOffset + uint64_t(i) * kDirectScheduleSlotBytes);
    };
    auto sync = [&](uint32_t i) {
        return reinterpret_cast<int32_t*>(workspace + fixed.syncOffset + uint64_t(i) * kMegaMoeFixedSyncSlotBytes);
    };
    uint32_t cutover = fixed.gmm1FullAicEnd;
    if (cutover == 0U || cutover > experts || cores == 0U || t.w4Gmm2PcOffset == 0U)
        return 2U;
    StoreRelease(slot(kDirectGmm1GrantedEnd), cutover);
    uint32_t probeCore = 0U;
    while (LoadAcquire(sync(kMegaMoeFixedSyncGmm2EntryReadySlot)) < kMegaMoeFixedGmm2EntryReadyMarker) {
        if (Cancelled(control, generation))
            return 1U;
        if (cutover < experts && LoadAcquire(slot(kDirectGmm1WaveRequestBase + probeCore)) >= cutover) {
            // Check readiness again before extending the irreversible range.
            if (LoadAcquire(sync(kMegaMoeFixedSyncGmm2EntryReadySlot)) >= kMegaMoeFixedGmm2EntryReadyMarker)
                break;
            const uint32_t next = GetWaveExpertCount(cutover, experts, fixed.fullAicExpertsPerWave);
            if (next == 0U || next > experts - cutover)
                return 2U;
            cutover += next;
            StoreRelease(slot(kDirectGmm1GrantedEnd), cutover);
        }
        if (++probeCore == cores)
            probeCore = 0U;
        WaitHint();
    }
    // Every granted expert is irrevocably owned by the full group. Recompute
    // the split against the actual cut, including any extension of M16.
    const uint32_t group1 = cutover == experts ? 0U : fixed.runtimeGmm1GroupSizeByCalcStartExpert[cutover];
    if (cutover < experts && (group1 == 0U || group1 >= cores))
        return 2U;
    StoreRelease(sync(kMegaMoeFixedSyncGmm1SplitDecisionSlot), static_cast<int32_t>(DirectPackSplit(cutover, group1)));
    return RunW4Gmm2Pc(workspace, t, control, generation, group1);
}

} // namespace

uint32_t MegaMoeRunProducer(
    uint8_t* workspace, const MegaMoeTilingData& tiling, MegaMoeAicpuControl& control, uint32_t generation,
    const MegaMoeAicpuArgs&)
{
    if (tiling.directScheduleOffset != 0U)
        return RunDirectCoordinator(workspace, tiling, control, generation);
    Producer producer(workspace, tiling);
    return producer.Run(control, generation);
}
