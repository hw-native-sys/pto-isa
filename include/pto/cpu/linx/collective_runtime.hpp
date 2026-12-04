/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_COLLECTIVE_RUNTIME_HPP_
#define PTO_CPU_LINX_COLLECTIVE_RUNTIME_HPP_

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "../target_config.hpp"
#include "../../../common/detail/linx_msgb_sim_bridge.hpp"
#include "../../../common/detail/pto_sync_notify_message.hpp"
#include "../../../common/pto_message.hpp"

#if defined(PTO_CPU_SIM_TARGET_LINX) && __has_include("runtime.hpp")
#include "runtime.hpp"
#define PTO_LINX_HAS_CORE_RUNTIME 1
#else
#define PTO_LINX_HAS_CORE_RUNTIME 0
#endif

#if defined(PTO_CPU_SIM_TARGET_LINX)
#define PTO_COLLECTIVE_TARGET_NS_BEGIN inline namespace cpu_target_linx {
#define PTO_COLLECTIVE_TARGET_NS_END }
#else
#define PTO_COLLECTIVE_TARGET_NS_BEGIN PTO_CPU_TARGET_NAMESPACE_BEGIN
#define PTO_COLLECTIVE_TARGET_NS_END PTO_CPU_TARGET_NAMESPACE_END
#endif

namespace pto::linx_collective {

enum SsrAddress : uint32_t {
    SSR_SYS_LXLCID = 0x0021u,
    SSR_PEID = 0x0802u,
    SSR_MSGB_TXCONTROL = 0x0830u,
    SSR_MSGB_DATA1 = 0x0831u,
    SSR_MSGB_DATA10 = 0x083au,
    SSR_MSGB_RXCLAIM = 0x083bu,
    SSR_MSGB_RXSTATE = 0x083cu,
    SSR_MSGB_RXTOKEN = 0x083du,
    SSR_MSGB_RXID_HI = 0x083eu,
    SSR_MSGB_RXID_LO = 0x083fu,
    SSR_MSGB_RXCONTROL = 0x0840u,
    SSR_MSGB_RXRELEASE = 0x0841u,
    SSR_MSGB_ACK = 0x0842u,
    SSR_MSGB_ACKSTAT = 0x0843u,
    SSR_MSGB_ACKID = 0x0844u,
    SSR_MSGB_TXID_HI = 0x0845u,
    SSR_MSGB_TXID_LO = 0x0846u,
    SSR_MSGB_TXSTAT = 0x0847u,
    SSR_MSGB_ENDPOINT = 0x0848u,
    SSR_MSGB_CFGSEL = 0x0849u,
    SSR_MSGB_CFG = 0x084au,
    SSR_MSGB_DOMAIN = 0x084bu
};

enum GqmCommand : uint8_t { GQM_CMD_PUSH = 1u, GQM_CMD_POP = 2u, GQM_CMD_INIT = 4u, GQM_CMD_RMNCNT = 5u };

enum SyncAgentOp : uint16_t { SA_OP_PUBLISH = 1u, SA_OP_SUBSCRIBE = 2u, SA_OP_COUNTER_INIT = 4u };

inline constexpr uint64_t kSyncNotifyTag = ::pto::SYNC_NOTIFY_TAG;
inline constexpr uint64_t kSaCounterDescMagic = UINT64_C(0x53415f434e545231);

class CollectiveFabric;

struct WorkerContextInfo {
    unsigned core = 0;
    unsigned pe = 0;
    unsigned acr = 0;
    unsigned slot = 0;
    uint64_t logicalCoreId = 0;
    uint64_t invocation = 1;
    bool kernel = true;
    bool serviceAgent = false;
};

struct ThreadWorkerBinding {
    CollectiveFabric* fabric = nullptr;
    WorkerContextInfo context{};
    bool bound = false;
};

inline thread_local ThreadWorkerBinding tlsWorkerBinding{};

struct SharedMemoryMapping {
    uintptr_t address = 0;
    std::byte* data = nullptr;
    std::size_t sizeBytes = 0;

    SharedMemoryMapping() = default;
    SharedMemoryMapping(void* ptr, std::size_t bytes)
        : address(reinterpret_cast<uintptr_t>(ptr)), data(static_cast<std::byte*>(ptr)), sizeBytes(bytes)
    {}
    SharedMemoryMapping(uintptr_t base, void* ptr, std::size_t bytes)
        : address(base), data(static_cast<std::byte*>(ptr)), sizeBytes(bytes)
    {}
};

class CollectiveFabric {
public:
    static constexpr unsigned kMaxCores = 16;
    static constexpr unsigned kPEs = 4;
    static constexpr unsigned kACRs = 16;
    static constexpr unsigned kThreads = 2;
    static constexpr unsigned kWorkers = kPEs * kThreads;
    static constexpr unsigned kEndpoints = kMaxCores * kWorkers * kACRs;
    static constexpr unsigned kServiceBank = kEndpoints;
    static constexpr uint32_t kServiceEndpoint = 0xffffffffu;
    static constexpr uint64_t kMaxClaimSequence = UINT64_C(0xffffffffffff);
    static constexpr unsigned kMaxWords = 10;
    static constexpr unsigned kMaxReceipts = 16;

    enum MsgbCode : uint8_t {
        MSGB_NONE = 0,
        MSGB_OK = 1,
        MSGB_DUPLICATE = 2,
        MSGB_EMPTY = 3,
        MSGB_BUSY = 4,
        MSGB_NO_CLAIM = 5,
        MSGB_NOT_OWNER = 6,
        MSGB_TOKEN_MISMATCH = 7,
        MSGB_STALE_EPOCH = 8,
        MSGB_BAD_TOKEN = 9,
        MSGB_NOT_READ = 10,
        MSGB_EXHAUSTED = 11,
        MSGB_BAD_COMMAND = 12,
        MSGB_IO_ERROR = 13
    };

    using WorkerContext = WorkerContextInfo;

    struct SubscriptionRecord {
        unsigned workerCore = 0;
        unsigned workerPe = 0;
        uint32_t endpoint = 0;
        uintptr_t counter = 0;
        uint16_t threshold = 0;
        bool notified = false;
    };

    struct GqmTransferResult {
        uint64_t status = 0;
        std::array<uint64_t, 8> words{};
    };

    explicit CollectiveFabric(bool autoEnableBanks = true) : autoEnableBanks_(autoEnableBanks)
    {
        reset(autoEnableBanks);
    }

    static constexpr uint32_t endpointId(unsigned core, unsigned pe, unsigned acr = 0, unsigned slot = 0)
    {
        return static_cast<uint32_t>((core * kWorkers + slot * kPEs + pe) * kACRs + acr);
    }

    static constexpr uint64_t statusWord(uint64_t primary, unsigned status)
    {
        return (uint64_t(status & 3u) << 62u) | (primary & 0x1fffu);
    }

    void reset(bool autoEnableBanks = true)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        autoEnableBanks_ = autoEnableBanks;
        banks_ = {};
        selectors_ = {};
        invocations_ = {};
        draining_ = {};
        queues8B_.clear();
        managedCounters_.clear();
        pendingNotifications_.clear();
        unfencedWrites_.clear();
        releaseTickets_.clear();
        lastFencedTicket_.clear();
        sharedRegions_.clear();
        coreBarrierArrived_ = {};
        coreBarrierGeneration_ = {};
        configuredPeCount_ = 1;
        nextReleaseTicket_ = 1;
        storeVisibilityDelayed_ = false;
        saDelivering_ = false;
        saDeliveringThread_ = std::thread::id{};
        releaseEpoch_ = 0;
        lastAcquireEpoch_ = 0;
        eventEpoch_ = 0;
        lastEventAddress_ = 0;
        protocolRejected_ = 0;
        deliveredNotifications_ = 0;
        activeWorkers_ = 0;
        clusterAbort_ = false;

        enableServiceBankLocked();
        if (autoEnableBanks_) {
            for (unsigned c = 0; c < kMaxCores; ++c) {
                invocations_[c] = 1;
                enableAllBanksForCoreLocked(c, 1u, 1u, true);
            }
        }
    }

    void registerSharedRegions(std::span<const SharedMemoryMapping> mappings, unsigned coreCount)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        sharedRegions_.clear();
        if (coreCount > kMaxCores) {
            throw std::invalid_argument("Linx collective cluster exceeds maximum core count");
        }
        for (std::size_t i = 0; i < mappings.size(); ++i) {
            const auto& m = mappings[i];
            if (!m.data || m.sizeBytes == 0 || m.sizeBytes > std::numeric_limits<uintptr_t>::max() - m.address) {
                throw std::invalid_argument("Invalid shared memory mapping in Linx collective cluster");
            }
            for (std::size_t j = 0; j < i; ++j) {
                const auto& prev = mappings[j];
                if (m.address < prev.address + prev.sizeBytes && prev.address < m.address + m.sizeBytes) {
                    throw std::invalid_argument("Overlapping shared memory mappings in Linx collective cluster");
                }
            }
            SharedRegion region;
            region.address = m.address;
            region.sharedData = m.data;
            region.sizeBytes = m.sizeBytes;
            region.coreViews.resize(coreCount);
            region.coreBaselines.resize(coreCount);
            for (unsigned c = 0; c < coreCount; ++c) {
                region.coreViews[c].assign(m.data, m.data + m.sizeBytes);
                region.coreBaselines[c].assign(m.data, m.data + m.sizeBytes);
            }
            sharedRegions_.push_back(std::move(region));
        }
    }

    std::byte* coreShadowPointer(unsigned core, void* sharedPtr, std::size_t bytes = 1)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(sharedPtr);
        for (auto& region : sharedRegions_) {
            if (addr >= region.address && addr <= region.address + region.sizeBytes &&
                bytes <= region.sizeBytes - (addr - region.address) && core < region.coreViews.size()) {
                return region.coreViews[core].data() + (addr - region.address);
            }
        }
        return static_cast<std::byte*>(sharedPtr);
    }

    std::vector<std::pair<uintptr_t, std::span<std::byte>>> coreShadowMappings(unsigned core)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        std::vector<std::pair<uintptr_t, std::span<std::byte>>> result;
        result.reserve(sharedRegions_.size());
        for (auto& region : sharedRegions_) {
            if (core < region.coreViews.size()) {
                result.emplace_back(
                    region.address, std::span<std::byte>(region.coreViews[core].data(), region.sizeBytes));
            }
        }
        return result;
    }

    void enableCoreEndpoint(
        unsigned core, unsigned pe = 0, unsigned acr = 0, unsigned slot = 0, uint64_t domain = 1,
        uint64_t invocation = 1)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (core >= kMaxCores || pe >= kPEs || acr >= kACRs || slot >= kThreads || invocation == 0) {
            throw MsgbFault("Invalid endpoint coordinates or invocation for MSGB enable");
        }
        invocations_[core] = invocation;
        draining_[core] = false;
        enableServiceBankLocked(domain);
        auto& b = banks_[endpointId(core, pe, acr, slot)];
        b.domain = domain;
        b.domainBound = true;
        if (b.rxEpoch == 0 && b.sourceEpoch == 0) {
            b.rxEpoch = 1;
            b.sourceEpoch = 1;
        }
        b.invocation = invocation;
        b.enabled = true;
    }

    void beginCoreInvocation(unsigned core, uint64_t invocation, uint64_t domain = 1)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (core >= kMaxCores || invocation == 0) {
            throw MsgbFault("Invalid core or invocation for MSGB launch");
        }
        invocations_[core] = invocation;
        draining_[core] = false;
        enableServiceBankLocked(domain);
        enableAllBanksForCoreLocked(core, invocation, domain, false);
    }

    void setActiveWorkerCount(unsigned count)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        activeWorkers_ = count;
        clusterAbort_ = false;
        changed_.notify_all();
    }

    void notifyWorkerFinished()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (activeWorkers_ > 0) {
            --activeWorkers_;
        }
        changed_.notify_all();
    }

    void notifyClusterAbort()
    {
        std::lock_guard<std::mutex> guard(mutex_);
        clusterAbort_ = true;
        changed_.notify_all();
    }

    // -------------------------------------------------------------------------
    // System Register & MSGB Operations (PTO-SPEC #426)
    // -------------------------------------------------------------------------
    uint64_t ssrRead(const WorkerContext& ctx, uint32_t address)
    {
        if (address == SSR_SYS_LXLCID) {
            return ctx.logicalCoreId;
        }
        if (address == SSR_PEID) {
            return ctx.pe;
        }
        if (!ctx.serviceAgent) {
            deliverPendingNotifications(&ctx);
        }
        std::lock_guard<std::mutex> guard(mutex_);
        if (!ctx.serviceAgent) {
            progressManagedQueuesLocked();
        }
        if (!validMsgbAccess(address, false, ctx.acr)) {
            throw MsgbFault("MSGB read access class violation");
        }
        validateContextLocked(ctx, !isConfigReg(address));
        if (address == SSR_MSGB_CFGSEL) {
            return ctx.serviceAgent ? 0u : selectors_[ctx.core][ctx.pe][ctx.slot];
        }
        Bank& b = banks_[isConfigReg(address) ? selectedEndpointLocked(ctx) : indexOf(ctx)];
        return readMsgbBankRegLocked(b, ctx, address);
    }

    void ssrWrite(const WorkerContext& ctx, uint32_t address, uint64_t value)
    {
        if (!ctx.serviceAgent && address == SSR_MSGB_RXCLAIM) {
            deliverPendingNotifications(&ctx);
        }
        bool postDeliver = false;
        bool yieldOnEmptyClaim = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            if (!validMsgbAccess(address, true, ctx.acr)) {
                throw MsgbFault("MSGB write access class violation");
            }
            validateContextLocked(ctx, !isConfigReg(address));
            if (address == SSR_MSGB_CFGSEL) {
                if (value >= kACRs || ctx.serviceAgent) {
                    throw MsgbFault("MSGBCFGSEL reserved bits");
                }
                selectors_[ctx.core][ctx.pe][ctx.slot] = static_cast<unsigned>(value);
                return;
            }
            Bank& b = banks_[isConfigReg(address) ? selectedEndpointLocked(ctx) : indexOf(ctx)];
            writeMsgbBankRegLocked(b, ctx, address, value, postDeliver, yieldOnEmptyClaim);
        }
        if (postDeliver) {
            deliverPendingNotifications(&ctx);
        } else if (yieldOnEmptyClaim) {
            std::this_thread::yield();
        }
    }

    void bseSend(const WorkerContext& ctx, uint64_t control, uint64_t occurrenceKey = 0)
    {
        bool wasBusy = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            validateContextLocked(ctx, true);
            const unsigned srcIndex = indexOf(ctx);
            Bank& source = banks_[srcIndex];
            if (clusterAbort_) {
                source.tx = MSGB_IO_ERROR;
                source.txValid = true;
                return;
            }
            if (occurrenceKey != 0 && checkDuplicateReceiptLocked(source, ctx, control, occurrenceKey)) {
                return;
            }
            MsgbCode result =
                (ctx.serviceAgent || !draining_[ctx.core]) ? admitPacketLocked(srcIndex, control) : MSGB_BAD_COMMAND;
            if (result == MSGB_BUSY && ctx.serviceAgent) {
                result = MSGB_IO_ERROR;
            }
            source.tx = result;
            source.txValid = true;
            if (result == MSGB_OK) {
                recordSendReceiptLocked(source, ctx, control, occurrenceKey);
                changed_.notify_all();
            } else if (result == MSGB_BUSY) {
                wasBusy = true;
            }
        }
        if (wasBusy) {
            std::this_thread::yield();
        }
    }

    void bweWait(const WorkerContext& ctx)
    {
        if (!ctx.serviceAgent) {
            deliverPendingNotifications(&ctx);
        }
        bool needDeliver = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            validateContextLocked(ctx, true);
            const unsigned ep = indexOf(ctx);
            Bank& b = banks_[ep];
            ++b.waitEvents;
            progressManagedQueuesLocked();
            if (b.queued.valid || hasPendingNotificationForEndpointLocked(ep) || activeWorkers_ <= 1 || clusterAbort_) {
                needDeliver = !b.queued.valid && hasPendingNotificationForEndpointLocked(ep);
            } else {
                b.waiting = true;
                changed_.wait_for(lock, std::chrono::microseconds(500), [&] {
                    progressManagedQueuesLocked();
                    return b.queued.valid || hasPendingNotificationForEndpointLocked(ep) || activeWorkers_ <= 1 ||
                           clusterAbort_;
                });
                b.waiting = false;
                needDeliver = !b.queued.valid && hasPendingNotificationForEndpointLocked(ep);
            }
        }
        if (needDeliver && !ctx.serviceAgent) {
            deliverPendingNotifications(&ctx);
        }
    }

    void setConfiguredPeCount(unsigned peCount)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        configuredPeCount_ = (peCount >= 1u && peCount <= kPEs) ? peCount : 1u;
        coreBarrierArrived_ = {};
        coreBarrierGeneration_ = {};
    }

    void syncCore(const WorkerContext& ctx)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (ctx.core >= kMaxCores) {
            throw MsgbFault("SYNC_CORE core index out of range");
        }
        const unsigned peCount = configuredPeCount_;
        if (peCount <= 1u || activeWorkers_ <= 1u) {
            hostMemoryFence(std::memory_order_seq_cst);
            return;
        }
        const unsigned activeMask = (1u << peCount) - 1u;
        const unsigned bit = 1u << (ctx.pe % kPEs);
        const uint64_t gen = coreBarrierGeneration_[ctx.core];
        coreBarrierArrived_[ctx.core] |= bit;
        if ((coreBarrierArrived_[ctx.core] & activeMask) == activeMask) {
            coreBarrierArrived_[ctx.core] = 0u;
            ++coreBarrierGeneration_[ctx.core];
            changed_.notify_all();
        } else {
            changed_.wait(lock, [&] { return coreBarrierGeneration_[ctx.core] != gen || clusterAbort_; });
        }
    }

    uint64_t endpointWaitCount(uint32_t endpoint) const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        return endpoint < kEndpoints ? banks_[endpoint].waitEvents : 0;
    }

    void setClaimSequenceForTest(uint32_t endpoint, uint64_t sequence)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if (endpoint >= kEndpoints) {
            throw MsgbFault("Endpoint out of range");
        }
        banks_[endpoint].claimSequence = sequence & kMaxClaimSequence;
    }

    // -------------------------------------------------------------------------
    // Memory Ordering, Staged TSTORE, FENCE.D / DSB
    // -------------------------------------------------------------------------
    void stageStoreBytes(const WorkerContext& ctx, void* dst, const void* src, std::size_t bytes)
    {
        if (bytes == 0) {
            return;
        }
        if (!dst || !src) {
            throw std::invalid_argument("Null pointer in staged store");
        }
        std::lock_guard<std::mutex> guard(mutex_);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
        for (auto& region : sharedRegions_) {
            if (addr >= region.address && addr <= region.address + region.sizeBytes &&
                bytes <= region.sizeBytes - (addr - region.address) && ctx.core < region.coreViews.size()) {
                std::memcpy(region.coreViews[ctx.core].data() + (addr - region.address), src, bytes);
                return;
            }
        }
        StagedWrite write;
        write.destination = static_cast<std::byte*>(dst);
        write.payload.resize(bytes);
        std::memcpy(write.payload.data(), src, bytes);
        if (!storeVisibilityDelayed_) {
            std::memcpy(write.destination, write.payload.data(), bytes);
        }
        unfencedWrites_[{ctx.core, ctx.pe}].push_back(std::move(write));
    }

    void fenceD(const WorkerContext& ctx, unsigned pred = 2u, unsigned succ = 6u)
    {
        bool needDeliver = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            const bool ordersPriorWrites = (pred & 0x2u) != 0u;
            const bool ordersSubsequentWritesOrDevice = (succ & 0x6u) != 0u;
            const bool ordersReads = ((pred & 0x1u) != 0u) || ((succ & 0x1u) != 0u);
            if (ordersPriorWrites && ordersSubsequentWritesOrDevice) {
                needDeliver = flushWriteOrderingFenceLocked(ctx);
            }
            if (ordersReads) {
                refreshCoreShadowReadsLocked(ctx.core);
            }
            hostMemoryFence(std::memory_order_seq_cst);
        }
        if (needDeliver && !ctx.serviceAgent) {
            deliverPendingNotifications(&ctx);
        }
    }

    void refreshWorkerReads(const WorkerContext& ctx)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        refreshCoreShadowReadsLocked(ctx.core);
        hostMemoryFence(std::memory_order_acquire);
    }

    void setStoreVisibilityDelayed(bool delayed)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        storeVisibilityDelayed_ = delayed;
    }

    bool storeVisibilityDelayed() const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        return storeVisibilityDelayed_;
    }

    bool commitNextDelayedStore()
    {
        bool committed = false;
        bool needDeliver = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            for (auto& [id, ticket] : releaseTickets_) {
                (void)id;
                if (ticket.state == TicketState::Delayed) {
                    commitTicketWritesLocked(ticket);
                    ticket.state = TicketState::Visible;
                    progressManagedQueuesLocked();
                    cleanupFinishedVisibleTicketsLocked();
                    needDeliver = !pendingNotifications_.empty();
                    changed_.notify_all();
                    committed = true;
                    break;
                }
            }
        }
        if (needDeliver) {
            deliverPendingNotifications(nullptr);
        }
        return committed;
    }

    std::size_t completeDelayedStoresForCore(unsigned core)
    {
        std::size_t committed = 0;
        bool needDeliver = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            for (auto& [id, ticket] : releaseTickets_) {
                (void)id;
                if (ticket.core == core && ticket.state == TicketState::Delayed) {
                    commitTicketWritesLocked(ticket);
                    ticket.state = TicketState::Visible;
                    ++committed;
                }
            }
            if (committed > 0) {
                progressManagedQueuesLocked();
                cleanupFinishedVisibleTicketsLocked();
                needDeliver = !pendingNotifications_.empty();
                changed_.notify_all();
            }
        }
        if (needDeliver) {
            deliverPendingNotifications(nullptr);
        }
        return committed;
    }

    std::size_t flushDelayedStores()
    {
        std::size_t committed = 0;
        bool needDeliver = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            for (auto& [id, ticket] : releaseTickets_) {
                (void)id;
                if (ticket.state == TicketState::Delayed) {
                    commitTicketWritesLocked(ticket);
                    ticket.state = TicketState::Visible;
                    ++committed;
                }
            }
            if (committed > 0) {
                progressManagedQueuesLocked();
                cleanupFinishedVisibleTicketsLocked();
                needDeliver = !pendingNotifications_.empty();
                changed_.notify_all();
            }
        }
        if (needDeliver) {
            deliverPendingNotifications(nullptr);
        }
        return committed;
    }

    std::size_t delayedTicketCount() const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        std::size_t count = 0;
        for (const auto& [id, ticket] : releaseTickets_) {
            (void)id;
            if (ticket.state == TicketState::Delayed) {
                ++count;
            }
        }
        return count;
    }

    // -------------------------------------------------------------------------
    // Stateless QUEUE_DESC GQM Engine (#437, #361, #358)
    //   qdatCode: 0 = 16B-width instruction auto-resolving stored 8B/16B descriptor,
    //             1 = 8B element, 2 = 64B element, 3 = 16B paired element
    // -------------------------------------------------------------------------
    GqmTransferResult executeStatelessGqm(
        const WorkerContext& ctx, uintptr_t address, uint8_t command, unsigned qdatCode, const uint64_t* inputWords)
    {
        GqmTransferResult response{};
        bool needDeliver = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            if ((address & 63u) != 0u) {
                throw GqmFault(
                    GqmFault::Kind::Alignment, address, "GQM QUEUE_DESC base address must be 64-byte aligned");
            }
            if (address == 0u) {
                throw GqmFault(GqmFault::Kind::Bounds, address, "GQM QUEUE_DESC base address cannot be null");
            }
            std::byte* descBytes = resolveSharedAddressLocked(address, 64u);
            if (command == GQM_CMD_INIT) {
                return executeStatelessInitLocked(address, descBytes, qdatCode, inputWords);
            }
            response =
                executeStatelessAccessLocked(ctx, address, descBytes, command, qdatCode, inputWords, needDeliver);
        }
        if (needDeliver && !ctx.serviceAgent) {
            deliverPendingNotifications(&ctx);
        }
        return response;
    }

    // -------------------------------------------------------------------------
    // Existing 8B Stateful GQM Instructions (HL.QMT / HL.QPUSH / HL.QPOP)
    // -------------------------------------------------------------------------
    uint64_t executeQmt(uintptr_t address, uint64_t capacitySource, uint8_t flags)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        if ((flags & 3u) == 3u) {
            throw GqmFault(GqmFault::Kind::Protocol, address, "HL.QMT suspend and restore cannot be combined");
        }
        const bool initialize = (flags & 8u) != 0u;
        const bool event = (flags & 4u) != 0u;
        const bool suspend = (flags & 2u) != 0u;
        const bool restore = (flags & 1u) != 0u;
        uint64_t result = statusWord(0u, 1u);
        bool succeeded = false;

        if (initialize) {
            const uint16_t capacity = static_cast<uint16_t>(capacitySource & 0x3ffu);
            auto old = queues8B_.find(address);
            if (old != queues8B_.end()) {
                discardQueue8BTicketsLocked(old->second);
            }
            StatefulQueue8B q;
            q.capacity = capacity;
            q.entries.resize(capacity);
            queues8B_[address] = std::move(q);
            result = statusWord(uint64_t(capacity) * 8u, 0u);
            succeeded = true;
        } else {
            auto found = queues8B_.find(address);
            if (found != queues8B_.end() && !found->second.corrupt) {
                result = statusWord(found->second.capacity - found->second.count, 0u);
                succeeded = true;
            }
        }

        if (succeeded) {
            if (event) {
                ++eventEpoch_;
                lastEventAddress_ = address;
            }
            auto& q = queues8B_.at(address);
            if (suspend) {
                q.suspended = true;
            } else if (restore) {
                q.suspended = false;
            }
        }
        return result;
    }

    uint64_t executeQpush8B(const WorkerContext& ctx, uintptr_t address, uint64_t entry, uint8_t flags)
    {
        uint64_t result = 0u;
        bool needDeliver = false;
        {
            std::lock_guard<std::mutex> guard(mutex_);
            auto found = queues8B_.find(address);
            if (found == queues8B_.end() || found->second.corrupt) {
                return statusWord(0u, 2u);
            }
            StatefulQueue8B& q = found->second;
            const uint16_t remaining = static_cast<uint16_t>(q.capacity - q.count);
            if (q.suspended || remaining == 0u) {
                return statusWord(remaining, 1u);
            }
            const bool atHead = (flags & 8u) != 0u;
            const uint16_t index = atHead ? ((q.head == 0u) ? static_cast<uint16_t>(q.capacity - 1u) :
                                                              static_cast<uint16_t>(q.head - 1u)) :
                                            static_cast<uint16_t>((q.head + q.count) % q.capacity);
            if (atHead) {
                q.head = index;
            }
            q.entries[index] = buildStatefulEntryLocked(ctx, address, entry, (flags & 1u) != 0u);
            ++q.count;
            if ((flags & 4u) != 0u) {
                ++eventEpoch_;
                lastEventAddress_ = address;
            }
            auto counterIt = managedCounters_.find(address);
            if (counterIt != managedCounters_.end() && counterIt->second.active) {
                drainStatefulManagedQueueLocked(address, counterIt->second, q);
                needDeliver = !pendingNotifications_.empty();
                changed_.notify_all();
            }
            result = statusWord(static_cast<uint16_t>(q.capacity - q.count), 0u);
        }
        if (needDeliver && !ctx.serviceAgent) {
            deliverPendingNotifications(&ctx);
        }
        return result;
    }

    std::pair<uint64_t, uint64_t> executeQpop8B(const WorkerContext& ctx, uintptr_t address, uint8_t flags)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        auto found = queues8B_.find(address);
        if (found == queues8B_.end() || found->second.corrupt) {
            return {0u, statusWord(0u, 2u)};
        }
        StatefulQueue8B& q = found->second;
        if (q.count == 0u) {
            return {0u, statusWord(0u, 1u)};
        }
        StatefulEntry8B entry = popStatefulEntryLocked(q);
        if (entry.serviceTicket != 0u) {
            releaseDelayedTicketRefLocked(entry.serviceTicket);
        }
        if ((flags & 1u) == 0u && entry.releaseEpoch != 0u) {
            lastAcquireEpoch_ = entry.releaseEpoch;
            refreshCoreShadowReadsLocked(ctx.core);
        }
        if ((flags & 2u) != 0u) {
            ++eventEpoch_;
            lastEventAddress_ = address;
        }
        return {entry.value, statusWord(q.count, 0u)};
    }

    // -------------------------------------------------------------------------
    // Centralized WSE Sync Agent Counter Lifecycle & Inspection (#358)
    // -------------------------------------------------------------------------
    GqmTransferResult saCounterInit(
        const WorkerContext& ctx, uintptr_t counterAddr, uint16_t saOp = SA_OP_COUNTER_INIT, uint16_t capacity = 0)
    {
        if (saOp == 0u) {
            GqmTransferResult invalid{};
            invalid.status = statusWord(0u, 2u);
            return invalid;
        }
        const uint64_t initWord = resolveCounterInitCapacity(counterAddr, capacity);
        GqmTransferResult res = executeStatelessGqm(ctx, counterAddr, GQM_CMD_INIT, 1u, &initWord);
        if ((res.status >> 62u) != 0u) {
            return res;
        }

        std::lock_guard<std::mutex> guard(mutex_);
        enableServiceBankLocked();
        if ((counterAddr & 63u) == 0u && counterAddr != 0u) {
            std::byte* descBytes = resolveSharedAddressLocked(counterAddr, 64u);
            const uint64_t magic = kSaCounterDescMagic;
            std::memcpy(descBytes + sizeof(uint64_t), &magic, sizeof(uint64_t));
            syncDescriptorAcrossShadowsLocked(counterAddr);
        }
        releaseCounterPendingTicketsLocked(counterAddr);
        ManagedCounter counter;
        counter.active = true;
        counter.saOp = saOp;
        managedCounters_[counterAddr] = std::move(counter);
        res.words[0] = counterAddr;
        return res;
    }

    uint64_t saCounterDestroy(uintptr_t counterAddr)
    {
        std::lock_guard<std::mutex> guard(mutex_);
        auto found = managedCounters_.find(counterAddr);
        bool hadMagic = false;
        if ((counterAddr & 63u) == 0u && counterAddr != 0u) {
            std::byte* descBytes = resolveSharedAddressLocked(counterAddr, 64u);
            uint64_t magic = 0;
            std::memcpy(&magic, descBytes + sizeof(uint64_t), sizeof(uint64_t));
            hadMagic = (magic == kSaCounterDescMagic);
        }
        if ((found == managedCounters_.end() || !found->second.active) && !hadMagic) {
            return statusWord(0u, 2u);
        }
        if (found != managedCounters_.end()) {
            for (const auto& req : found->second.pendingQueue) {
                if (req.serviceTicket != 0u) {
                    releaseDelayedTicketRefLocked(req.serviceTicket);
                }
            }
            managedCounters_.erase(found);
        }
        pendingNotifications_.erase(
            std::remove_if(
                pendingNotifications_.begin(), pendingNotifications_.end(),
                [counterAddr](const Notification& n) { return n.queue == counterAddr; }),
            pendingNotifications_.end());

        if ((counterAddr & 63u) == 0u && counterAddr != 0u) {
            std::byte* descBytes = resolveSharedAddressLocked(counterAddr, 64u);
            std::memset(descBytes, 0, 64u);
            syncDescriptorAcrossShadowsLocked(counterAddr);
        }
        return statusWord(0u, 0u);
    }

    std::vector<SubscriptionRecord> saSubscriptions(uintptr_t counterAddr = 0) const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        std::vector<SubscriptionRecord> records;
        if (counterAddr != 0u) {
            auto found = managedCounters_.find(counterAddr);
            if (found != managedCounters_.end()) {
                records = found->second.subscribers;
            }
            return records;
        }
        for (const auto& [addr, counter] : managedCounters_) {
            (void)addr;
            records.insert(records.end(), counter.subscribers.begin(), counter.subscribers.end());
        }
        return records;
    }

    uint64_t managedCounterValue(uintptr_t counterAddr) const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        auto found = managedCounters_.find(counterAddr);
        return found != managedCounters_.end() ? found->second.count : 0u;
    }

    bool managedCounterActive(uintptr_t counterAddr) const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        auto found = managedCounters_.find(counterAddr);
        return found != managedCounters_.end() && found->second.active;
    }

    uint64_t protocolRejectedCount() const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        return protocolRejected_;
    }

    uint64_t deliveredNotificationCount() const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        return deliveredNotifications_;
    }

    std::size_t pendingNotificationCount() const
    {
        std::lock_guard<std::mutex> guard(mutex_);
        return pendingNotifications_.size();
    }

private:
    struct Packet {
        bool valid = false;
        uint64_t invocation = 0;
        uint64_t sourceInvocation = 0;
        uint64_t control = 0;
        uint64_t idHi = 0;
        uint64_t idLo = 0;
        unsigned count = 0;
        std::array<uint64_t, kMaxWords> words{};
    };

    struct Snapshot {
        bool valid = false;
        bool acked = false;
        uint64_t owner = 0;
        uint64_t token = 0;
        uint16_t reads = 0;
        Packet packet{};
    };

    struct Receipt {
        bool valid = false;
        uint64_t invocation = 0;
        uint64_t domain = 0;
        uint64_t pc = 0;
        uint64_t control = 0;
        uint64_t idHi = 0;
        uint64_t idLo = 0;
        unsigned acr = 0;
    };

    struct Bank {
        bool enabled = false;
        bool domainBound = false;
        bool waiting = false;
        uint64_t domain = 0;
        uint64_t invocation = 0;
        uint16_t rxEpoch = 0;
        uint32_t sourceEpoch = 0;
        uint64_t txSequence = 0;
        uint64_t claimSequence = 0;
        std::array<uint64_t, kMaxWords> staging{};
        uint64_t control = 0;
        uint64_t txHi = 0;
        uint64_t txLo = 0;
        MsgbCode tx = MSGB_NONE;
        bool txValid = false;
        Packet queued{};
        Snapshot snapshot{};
        MsgbCode rx = MSGB_NONE;
        MsgbCode ack = MSGB_NONE;
        bool ackValid = false;
        bool lastSuccessValid = false;
        uint64_t ackId = 0;
        uint64_t lastSuccess = 0;
        std::array<Receipt, kMaxReceipts> receipts{};
        std::size_t receiptCursor = 0;
        uint64_t waitEvents = 0;
    };

    struct SharedRegion {
        uintptr_t address = 0;
        std::byte* sharedData = nullptr;
        std::size_t sizeBytes = 0;
        std::vector<std::vector<std::byte>> coreViews;
        std::vector<std::vector<std::byte>> coreBaselines;
    };

    struct StagedWrite {
        std::byte* destination = nullptr;
        std::vector<std::byte> payload;
    };

    enum class TicketState : uint8_t { Delayed = 0, Visible = 1 };

    struct ReleaseTicket {
        unsigned core = 0;
        unsigned pe = 0;
        TicketState state = TicketState::Visible;
        uint32_t pendingRefs = 0;
        std::vector<StagedWrite> writes;
    };

    struct StatefulEntry8B {
        uint64_t value = 0;
        uint64_t releaseEpoch = 0;
        unsigned producerCore = 0;
        unsigned producerPe = 0;
        uint64_t serviceTicket = 0;
        bool missingWriteFence = false;
    };

    struct StatefulQueue8B {
        uint16_t capacity = 0;
        uint16_t count = 0;
        uint16_t head = 0;
        bool suspended = false;
        bool corrupt = false;
        std::vector<StatefulEntry8B> entries;
    };

    struct ManagedRequest {
        uint64_t word = 0;
        unsigned producerCore = 0;
        unsigned producerPe = 0;
        uint64_t serviceTicket = 0;
        bool missingWriteFence = false;
    };

    struct ManagedCounter {
        bool active = false;
        uint16_t saOp = SA_OP_COUNTER_INIT;
        uint64_t count = 0;
        std::deque<ManagedRequest> pendingQueue;
        std::vector<SubscriptionRecord> subscribers;
    };

    struct Notification {
        uint32_t endpoint = 0;
        uintptr_t queue = 0;
    };

    static bool isMsgbReg(uint32_t a) { return a >= SSR_MSGB_TXCONTROL && a <= SSR_MSGB_DOMAIN; }
    static bool isConfigReg(uint32_t a) { return a >= SSR_MSGB_CFGSEL && a <= SSR_MSGB_DOMAIN; }
    static bool validMsgbAccess(uint32_t a, bool write, unsigned acr)
    {
        if (!isMsgbReg(a) || acr >= kACRs || (isConfigReg(a) && acr != 0u)) {
            return false;
        }
        const bool writeOnly = (a == SSR_MSGB_RXCLAIM || a == SSR_MSGB_RXRELEASE || a == SSR_MSGB_ACK);
        const bool readWrite = (a >= SSR_MSGB_DATA1 && a <= SSR_MSGB_DATA10) || isConfigReg(a);
        return write ? (writeOnly || readWrite) : !writeOnly;
    }

    static bool isQuiet(const Bank& b) { return !b.queued.valid && !b.snapshot.valid; }
    static bool validToken(uint64_t t) { return (t >> 48u) != 0u && (t & kMaxClaimSequence) != 0u; }
    static uint64_t resultWord(MsgbCode r, bool valid) { return uint64_t(r) | (valid ? 0x100u : 0u); }
    static void hostMemoryFence(std::memory_order order)
    {
#if defined(__SANITIZE_THREAD__)
        (void)order;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
        (void)order;
#else
        std::atomic_thread_fence(order);
#endif
#else
        std::atomic_thread_fence(order);
#endif
    }
    static bool isOwner(const Bank& b, const WorkerContext& c)
    {
        return b.snapshot.valid && b.snapshot.owner == c.invocation;
    }
    static unsigned indexOf(const WorkerContext& c)
    {
        return c.serviceAgent ? kServiceBank : endpointId(c.core, c.pe, c.acr, c.slot);
    }

    unsigned selectedEndpointLocked(const WorkerContext& c) const
    {
        return c.serviceAgent ? kServiceBank : endpointId(c.core, c.pe, selectors_[c.core][c.pe][c.slot], c.slot);
    }

    bool enabledLocked(const WorkerContext& c) const
    {
        if (c.serviceAgent) {
            return banks_[kServiceBank].enabled && c.kernel && c.invocation != 0;
        }
        if (c.core >= kMaxCores || c.pe >= kPEs || c.acr >= kACRs || c.slot >= kThreads) {
            return false;
        }
        const Bank& b = banks_[indexOf(c)];
        return b.enabled && c.kernel && c.invocation != 0 && invocations_[c.core] == c.invocation &&
               b.invocation == c.invocation;
    }

    void validateContextLocked(const WorkerContext& c, bool requireEnabled) const
    {
        if (c.serviceAgent) {
            if (!c.kernel || c.invocation == 0 || (requireEnabled && !enabledLocked(c))) {
                throw MsgbFault("MSGB service agent requires enabled service bank");
            }
            return;
        }
        if (c.core >= kMaxCores || c.pe >= kPEs || c.acr >= kACRs || c.slot >= kThreads || !c.kernel ||
            c.invocation == 0 || invocations_[c.core] != c.invocation || (requireEnabled && !enabledLocked(c))) {
            throw MsgbFault("MSGB requires current enabled kernel binding");
        }
    }

    void enableServiceBankLocked(uint64_t domain = 1)
    {
        Bank& b = banks_[kServiceBank];
        if (b.enabled) {
            return;
        }
        b.domainBound = true;
        b.domain = domain;
        b.invocation = 1;
        b.sourceEpoch = 1;
        b.rxEpoch = 1;
        b.enabled = true;
    }

    void enableAllBanksForCoreLocked(unsigned core, uint64_t invocation, uint64_t domain, bool forceBind)
    {
        constexpr unsigned kBanksPerCore = kPEs * kThreads * kACRs;
        const unsigned base = core * kBanksPerCore;
        for (unsigned offset = 0; offset < kBanksPerCore; ++offset) {
            Bank& b = banks_[base + offset];
            if (forceBind || !b.domainBound) {
                b.domain = domain;
                b.domainBound = true;
            }
            if (forceBind || (b.rxEpoch == 0 && b.sourceEpoch == 0)) {
                b.rxEpoch = 1;
                b.sourceEpoch = 1;
            }
            b.invocation = invocation;
            b.enabled = true;
        }
    }

    uint64_t readMsgbRxMetaLocked(const Bank& b, const WorkerContext& ctx, uint32_t address) const
    {
        if (address == SSR_MSGB_RXSTATE) {
            if (!isOwner(b, ctx)) {
                return uint64_t(b.rx);
            }
            return uint64_t(b.rx) | 0x100u | (b.snapshot.acked ? 0x200u : 0u) |
                   (uint64_t(b.snapshot.packet.count) << 12u);
        }
        if (address == SSR_MSGB_RXTOKEN) {
            return isOwner(b, ctx) ? b.snapshot.token : 0u;
        }
        if (!isOwner(b, ctx)) {
            throw MsgbFault("MSGB RX snapshot missing");
        }
        if (address == SSR_MSGB_RXID_HI) {
            return b.snapshot.packet.idHi;
        }
        return address == SSR_MSGB_RXID_LO ? b.snapshot.packet.idLo : b.snapshot.packet.control;
    }

    uint64_t readMsgbBankRegLocked(Bank& b, const WorkerContext& ctx, uint32_t address)
    {
        if (address >= SSR_MSGB_DATA1 && address <= SSR_MSGB_DATA10) {
            const unsigned word = address - SSR_MSGB_DATA1;
            if (!isOwner(b, ctx) || word >= b.snapshot.packet.count) {
                throw MsgbFault("MSGB RX payload not owned or word index out of range");
            }
            b.snapshot.reads |= static_cast<uint16_t>(1u << word);
            return b.snapshot.packet.words[word];
        }
        if (address == SSR_MSGB_RXSTATE || address == SSR_MSGB_RXTOKEN ||
            (address >= SSR_MSGB_RXID_HI && address <= SSR_MSGB_RXCONTROL)) {
            return readMsgbRxMetaLocked(b, ctx, address);
        }
        switch (address) {
            case SSR_MSGB_CFG:
                return uint64_t(b.enabled) | (uint64_t(b.rxEpoch) << 16u) | (uint64_t(b.sourceEpoch) << 32u);
            case SSR_MSGB_DOMAIN:
                return b.domain;
            case SSR_MSGB_ENDPOINT:
                return ctx.serviceAgent ? uint64_t(kServiceEndpoint) : uint64_t(indexOf(ctx));
            case SSR_MSGB_TXCONTROL:
                return b.control;
            case SSR_MSGB_ACKSTAT:
                return resultWord(b.ack, b.ackValid);
            case SSR_MSGB_ACKID:
                return b.ackId;
            case SSR_MSGB_TXID_HI:
                return b.txHi;
            case SSR_MSGB_TXID_LO:
                return b.txLo;
            case SSR_MSGB_TXSTAT:
                return resultWord(b.tx, b.txValid);
            default:
                throw MsgbFault("MSGB reserved read");
        }
    }

    void writeMsgbBankRegLocked(
        Bank& b, const WorkerContext& ctx, uint32_t address, uint64_t value, bool& postDeliver, bool& yieldOnEmptyClaim)
    {
        if (address == SSR_MSGB_DOMAIN) {
            if (b.enabled || !isQuiet(b) || (b.domainBound && b.domain != value)) {
                throw MsgbFault("MSGB domain is immutable after binding");
            }
            b.domain = value;
            b.domainBound = true;
            return;
        }
        if (address == SSR_MSGB_CFG) {
            configureBankLocked(b, ctx, value);
            return;
        }
        if (address >= SSR_MSGB_DATA1 && address <= SSR_MSGB_DATA10) {
            b.staging[address - SSR_MSGB_DATA1] = value;
            return;
        }
        if (address == SSR_MSGB_RXCLAIM) {
            progressManagedQueuesLocked();
            claimBankLocked(b, ctx, value);
            if (b.rx == MSGB_OK && !ctx.serviceAgent) {
                refreshCoreShadowReadsLocked(ctx.core);
            } else if (b.rx == MSGB_EMPTY && activeWorkers_ > 1u) {
                yieldOnEmptyClaim = true;
            }
            return;
        }
        if (address == SSR_MSGB_RXRELEASE || address == SSR_MSGB_ACK) {
            if (address == SSR_MSGB_RXRELEASE) {
                releaseBankLocked(b, ctx, value);
            } else {
                ackBankLocked(b, ctx, value);
                if (!ctx.serviceAgent) {
                    refreshCoreShadowReadsLocked(ctx.core);
                }
            }
            postDeliver = !ctx.serviceAgent && !pendingNotifications_.empty();
            changed_.notify_all();
            return;
        }
        throw MsgbFault("MSGB reserved write");
    }

    static bool checkDuplicateReceiptLocked(
        Bank& source, const WorkerContext& ctx, uint64_t control, uint64_t occurrenceKey)
    {
        for (const auto& r : source.receipts) {
            if (r.valid && r.invocation == ctx.invocation && r.acr == ctx.acr && r.domain == source.domain &&
                r.pc == occurrenceKey) {
                source.tx = (r.control == control) ? MSGB_DUPLICATE : MSGB_BAD_COMMAND;
                source.txValid = true;
                if (r.control == control) {
                    source.control = r.control;
                    source.txHi = r.idHi;
                    source.txLo = r.idLo;
                }
                return true;
            }
        }
        return false;
    }

    static void recordSendReceiptLocked(
        Bank& source, const WorkerContext& ctx, uint64_t control, uint64_t occurrenceKey)
    {
        Receipt& slot = source.receipts[source.receiptCursor % kMaxReceipts];
        ++source.receiptCursor;
        slot.valid = (occurrenceKey != 0);
        slot.invocation = ctx.invocation;
        slot.acr = ctx.acr;
        slot.domain = source.domain;
        slot.pc = occurrenceKey;
        slot.control = control;
        slot.idHi = source.txHi;
        slot.idLo = source.txLo;
    }

    void gatherFencedWritesLocked(const WorkerContext& ctx, std::vector<StagedWrite>& writes)
    {
        auto prevIt = lastFencedTicket_.find({ctx.core, ctx.pe});
        if (prevIt != lastFencedTicket_.end()) {
            auto ticketIt = releaseTickets_.find(prevIt->second);
            if (ticketIt != releaseTickets_.end() && ticketIt->second.pendingRefs == 0u) {
                if (ticketIt->second.state == TicketState::Delayed) {
                    writes.insert(
                        writes.end(), std::make_move_iterator(ticketIt->second.writes.begin()),
                        std::make_move_iterator(ticketIt->second.writes.end()));
                }
                releaseTickets_.erase(ticketIt);
            }
            lastFencedTicket_.erase(prevIt);
        }
        auto unfencedIt = unfencedWrites_.find({ctx.core, ctx.pe});
        if (unfencedIt != unfencedWrites_.end()) {
            writes.insert(
                writes.end(), std::make_move_iterator(unfencedIt->second.begin()),
                std::make_move_iterator(unfencedIt->second.end()));
            unfencedWrites_.erase(unfencedIt);
        }
        collectCoreShadowDiffsLocked(ctx.core, writes);
    }

    bool flushWriteOrderingFenceLocked(const WorkerContext& ctx)
    {
        std::vector<StagedWrite> writes;
        gatherFencedWritesLocked(ctx, writes);
        if (storeVisibilityDelayed_ && !writes.empty()) {
            const uint64_t ticketId = nextReleaseTicket_++;
            ReleaseTicket ticket;
            ticket.core = ctx.core;
            ticket.pe = ctx.pe;
            ticket.state = TicketState::Delayed;
            ticket.writes = std::move(writes);
            releaseTickets_[ticketId] = std::move(ticket);
            lastFencedTicket_[{ctx.core, ctx.pe}] = ticketId;
            return false;
        }
        ReleaseTicket immediate;
        immediate.core = ctx.core;
        immediate.pe = ctx.pe;
        immediate.state = TicketState::Visible;
        immediate.writes = std::move(writes);
        commitTicketWritesLocked(immediate);
        progressManagedQueuesLocked();
        changed_.notify_all();
        return !pendingNotifications_.empty();
    }

    static uint64_t packStatelessDesc(unsigned qdat, uint16_t cap, unsigned st, uint16_t hd, uint16_t tl)
    {
        return (uint64_t(tl) & 0x1ffu) | ((uint64_t(hd) & 0x1ffu) << 9u) | (uint64_t(st & 3u) << 18u) |
               (uint64_t(qdat & 3u) << 20u) | ((uint64_t(cap) & 0x1ffu) << 22u);
    }

    GqmTransferResult executeStatelessInitLocked(
        uintptr_t address, std::byte* descBytes, unsigned qdatCode, const uint64_t* inputWords)
    {
        GqmTransferResult response{};
        const uint64_t cfgWord = inputWords ? inputWords[0] : 0u;
        const uint16_t requested = static_cast<uint16_t>(cfgWord & 0x1ffu);
        if (requested == 0u) {
            response.status = statusWord(0u, 2u);
            return response;
        }
        unsigned initQdat = qdatCode;
        if (initQdat == 0u) {
            const unsigned cfgQdat = static_cast<unsigned>((cfgWord >> 20u) & 3u);
            initQdat = (cfgQdat == 1u || cfgQdat == 3u) ? cfgQdat : 3u;
        }
        const std::size_t elemBytes = initQdat == 1u ? 8u : (initQdat == 2u ? 64u : 16u);
        const uint64_t initialized = packStatelessDesc(initQdat, requested, 2u, 0u, 0u);
        std::memset(descBytes, 0, 64u);
        std::memcpy(descBytes, &initialized, sizeof(uint64_t));
        syncDescriptorAcrossShadowsLocked(address);
        response.status = statusWord(uint64_t(requested) * elemBytes, 0u);
        response.words[0] = uint64_t(requested) * elemBytes;
        return response;
    }

    void enqueueManagedStatelessPushLocked(
        const WorkerContext& ctx, uintptr_t address, unsigned activeQdat, uint64_t magicWord, uint64_t reqWord,
        bool& needDeliver)
    {
        auto counterIt = managedCounters_.find(address);
        if (counterIt == managedCounters_.end() && activeQdat == 1u && magicWord == kSaCounterDescMagic) {
            enableServiceBankLocked();
            ManagedCounter autoCounter;
            autoCounter.active = true;
            autoCounter.saOp = SA_OP_COUNTER_INIT;
            counterIt = managedCounters_.emplace(address, std::move(autoCounter)).first;
        }
        if (counterIt == managedCounters_.end() || !counterIt->second.active) {
            return;
        }
        ManagedRequest req;
        req.word = reqWord;
        req.producerCore = ctx.core;
        req.producerPe = ctx.pe;
        if (static_cast<uint16_t>(req.word >> 48u) == SA_OP_PUBLISH) {
            req.missingWriteFence = hasDirtyWritesLocked(ctx.core, ctx.pe);
            if (!req.missingWriteFence) {
                req.serviceTicket = bindDelayedTicketLocked(ctx.core, ctx.pe);
            }
        }
        counterIt->second.pendingQueue.push_back(req);
        progressManagedQueuesLocked();
        needDeliver = !pendingNotifications_.empty();
        changed_.notify_all();
    }

    GqmTransferResult executeStatelessAccessLocked(
        const WorkerContext& ctx, uintptr_t address, std::byte* descBytes, uint8_t command, unsigned qdatCode,
        const uint64_t* inputWords, bool& needDeliver)
    {
        GqmTransferResult response{};
        uint64_t oldDesc = 0;
        uint64_t magicWord = 0;
        std::memcpy(&oldDesc, descBytes, sizeof(uint64_t));
        std::memcpy(&magicWord, descBytes + sizeof(uint64_t), sizeof(uint64_t));

        const uint16_t capacity = static_cast<uint16_t>((oldDesc >> 22u) & 0x1ffu);
        const uint16_t head = static_cast<uint16_t>((oldDesc >> 9u) & 0x1ffu);
        const uint16_t tail = static_cast<uint16_t>(oldDesc & 0x1ffu);
        const unsigned state = static_cast<unsigned>((oldDesc >> 18u) & 3u);
        const unsigned storedQdat = static_cast<unsigned>((oldDesc >> 20u) & 3u);
        const unsigned activeQdat =
            (qdatCode == 0u) ? ((storedQdat == 1u || storedQdat == 3u) ? storedQdat : 0u) : qdatCode;
        const unsigned used = state == 1u ? capacity : (tail >= head ? (tail - head) : (capacity - head + tail));
        const bool valid = capacity != 0u && head < capacity && tail < capacity && activeQdat != 0u &&
                           storedQdat == activeQdat && state != 3u && ((head == tail) == (state != 0u));
        if (!valid || (command != GQM_CMD_RMNCNT && command != GQM_CMD_PUSH && command != GQM_CMD_POP)) {
            response.status = statusWord(0u, 2u);
            return response;
        }
        if (command == GQM_CMD_RMNCNT) {
            response.words[0] = capacity - used;
            response.status = statusWord(capacity - used, 0u);
            return response;
        }
        if ((command == GQM_CMD_PUSH && used == capacity) || (command == GQM_CMD_POP && used == 0u)) {
            response.status = statusWord(0u, 1u);
            return response;
        }
        return executeStatelessSlotTransferLocked(
            ctx, address, descBytes, command, activeQdat, capacity, head, tail, used, magicWord, inputWords,
            needDeliver);
    }

    GqmTransferResult executeStatelessSlotTransferLocked(
        const WorkerContext& ctx, uintptr_t address, std::byte* descBytes, uint8_t command, unsigned activeQdat,
        uint16_t capacity, uint16_t head, uint16_t tail, unsigned used, uint64_t magicWord, const uint64_t* inputWords,
        bool& needDeliver)
    {
        GqmTransferResult response{};
        const std::size_t elemBytes = activeQdat == 1u ? 8u : (activeQdat == 2u ? 64u : 16u);
        const std::size_t elemWords = elemBytes / sizeof(uint64_t);
        const uint16_t slotIndex = (command == GQM_CMD_PUSH) ? tail : head;
        const uint64_t byteOffset = 64u + uint64_t(slotIndex) * elemBytes;
        if (byteOffset > std::numeric_limits<uintptr_t>::max() - address) {
            throw GqmFault(GqmFault::Kind::Bounds, address, "GQM slot address overflow");
        }
        const uintptr_t slotAddr = address + static_cast<uintptr_t>(byteOffset);
        std::byte* slotBytes = resolveSharedAddressLocked(slotAddr, elemBytes);
        if (command == GQM_CMD_PUSH) {
            for (std::size_t w = 0; w < elemWords; ++w) {
                const uint64_t word = inputWords ? inputWords[w] : 0u;
                std::memcpy(slotBytes + w * sizeof(uint64_t), &word, sizeof(uint64_t));
            }
            const uint16_t nextTail = static_cast<uint16_t>((tail + 1u) % capacity);
            const uint64_t updated =
                packStatelessDesc(activeQdat, capacity, (nextTail == head) ? 1u : 0u, head, nextTail);
            std::memcpy(descBytes, &updated, sizeof(uint64_t));
            syncRangeAcrossShadowsLocked(slotAddr, elemBytes);
            syncDescriptorAcrossShadowsLocked(address);
            enqueueManagedStatelessPushLocked(
                ctx, address, activeQdat, magicWord, inputWords ? inputWords[0] : 0u, needDeliver);
            hostMemoryFence(std::memory_order_release);
            response.status = statusWord(capacity - used - 1u, 0u);
            return response;
        }
        for (std::size_t w = 0; w < elemWords; ++w) {
            std::memcpy(&response.words[w], slotBytes + w * sizeof(uint64_t), sizeof(uint64_t));
        }
        const uint16_t nextHead = static_cast<uint16_t>((head + 1u) % capacity);
        const uint64_t updated = packStatelessDesc(activeQdat, capacity, (nextHead == tail) ? 2u : 0u, nextHead, tail);
        std::memcpy(descBytes, &updated, sizeof(uint64_t));
        syncDescriptorAcrossShadowsLocked(address);
        refreshCoreShadowReadsLocked(ctx.core);
        hostMemoryFence(std::memory_order_acquire);
        response.status = statusWord(used - 1u, 0u);
        return response;
    }

    StatefulEntry8B buildStatefulEntryLocked(const WorkerContext& ctx, uintptr_t address, uint64_t entry, bool relaxed)
    {
        StatefulEntry8B queued;
        queued.value = entry;
        queued.producerCore = ctx.core;
        queued.producerPe = ctx.pe;
        auto counterIt = managedCounters_.find(address);
        if (counterIt != managedCounters_.end() && counterIt->second.active &&
            static_cast<uint16_t>(entry >> 48u) == SA_OP_PUBLISH) {
            queued.missingWriteFence = hasDirtyWritesLocked(ctx.core, ctx.pe);
            if (!queued.missingWriteFence) {
                queued.serviceTicket = bindDelayedTicketLocked(ctx.core, ctx.pe);
            }
        }
        if (!relaxed) {
            queued.releaseEpoch = ++releaseEpoch_;
        }
        return queued;
    }

    uint16_t resolveCounterInitCapacity(uintptr_t counterAddr, uint16_t capacity)
    {
        if (capacity != 0u) {
            return capacity;
        }
        std::lock_guard<std::mutex> guard(mutex_);
        if ((counterAddr & 63u) == 0u && counterAddr != 0u) {
            std::byte* descBytes = resolveSharedAddressLocked(counterAddr, 64u);
            uint64_t existingDesc = 0;
            std::memcpy(&existingDesc, descBytes, sizeof(uint64_t));
            const uint16_t existingCap = static_cast<uint16_t>((existingDesc >> 22u) & 0x1ffu);
            const unsigned existingQdat = static_cast<unsigned>((existingDesc >> 20u) & 3u);
            if (existingCap != 0u && existingQdat == 1u) {
                return existingCap;
            }
        }
        return 64u;
    }

    void releaseCounterPendingTicketsLocked(uintptr_t counterAddr)
    {
        auto prev = managedCounters_.find(counterAddr);
        if (prev == managedCounters_.end()) {
            return;
        }
        for (const auto& req : prev->second.pendingQueue) {
            if (req.serviceTicket != 0u) {
                releaseDelayedTicketRefLocked(req.serviceTicket);
            }
        }
    }

    static void clearInvocation(Bank& b)
    {
        if (!isQuiet(b)) {
            throw MsgbFault("MSGB retirement requires bank quiescence");
        }
        b.waiting = false;
        b.enabled = false;
        b.invocation = 0;
        b.staging = {};
        b.control = 0;
        b.txHi = 0;
        b.txLo = 0;
        b.tx = MSGB_NONE;
        b.txValid = false;
        b.rx = MSGB_NONE;
        b.ack = MSGB_NONE;
        b.ackValid = false;
        b.lastSuccessValid = false;
        b.ackId = 0;
        b.lastSuccess = 0;
        b.receipts = {};
        b.receiptCursor = 0;
        b.queued = Packet{};
        b.snapshot = Snapshot{};
    }

    void configureBankLocked(Bank& b, const WorkerContext& c, uint64_t v)
    {
        if ((v & 0xfffeu) != 0u) {
            throw MsgbFault("MSGBCFG reserved bits");
        }
        if ((v & 1u) == 0u) {
            if (v != 0u || !isQuiet(b)) {
                throw MsgbFault("MSGBCFG disable requires zero and quiescence");
            }
            b.waiting = false;
            b.enabled = false;
            return;
        }
        const uint16_t rx = static_cast<uint16_t>(v >> 16u);
        const uint32_t source = static_cast<uint32_t>(v >> 32u);
        if (c.invocation == 0 || !isQuiet(b) || !b.domainBound || rx == 0 || source == 0) {
            throw MsgbFault("MSGBCFG enable geometry/binding");
        }
        const bool changed = (b.invocation != c.invocation);
        const bool first = (b.rxEpoch == 0 && b.sourceEpoch == 0);
        const bool same = (rx == b.rxEpoch && source == b.sourceEpoch);
        const bool advance = b.rxEpoch != UINT16_MAX && b.sourceEpoch != UINT32_MAX &&
                             unsigned(rx) == unsigned(b.rxEpoch) + 1u &&
                             uint64_t(source) == uint64_t(b.sourceEpoch) + 1u;
        if (!first && !same && !advance) {
            throw MsgbFault("MSGBCFG epochs must advance exactly without wrap");
        }
        if (changed) {
            clearInvocation(b);
        }
        if (first || advance) {
            b.rxEpoch = rx;
            b.sourceEpoch = source;
            b.txSequence = 0;
            b.claimSequence = 0;
        }
        if (advance) {
            b.lastSuccessValid = false;
            b.lastSuccess = 0;
            b.ackValid = false;
            b.rx = MSGB_NONE;
        }
        b.invocation = c.invocation;
        b.enabled = true;
    }

    void claimBankLocked(Bank& b, const WorkerContext& c, uint64_t v)
    {
        if (v == 0u) {
            return;
        }
        if (v != 1u) {
            b.rx = MSGB_BAD_COMMAND;
            return;
        }
        if (b.snapshot.valid) {
            b.rx = MSGB_BUSY;
            return;
        }
        if (!b.queued.valid) {
            b.rx = MSGB_EMPTY;
            return;
        }
        if (b.claimSequence == kMaxClaimSequence) {
            b.rx = MSGB_EXHAUSTED;
            return;
        }
        ++b.claimSequence;
        b.snapshot.valid = true;
        b.snapshot.acked = false;
        b.snapshot.owner = c.invocation;
        b.snapshot.token = (uint64_t(b.rxEpoch) << 48u) | b.claimSequence;
        b.snapshot.reads = 0;
        b.snapshot.packet = b.queued;
        b.rx = MSGB_OK;
    }

    void ackBankLocked(Bank& b, const WorkerContext& c, uint64_t token)
    {
        MsgbCode result = MSGB_OK;
        const uint16_t required = static_cast<uint16_t>((1u << b.snapshot.packet.count) - 1u);
        if (!validToken(token)) {
            result = MSGB_BAD_TOKEN;
        } else if (static_cast<uint16_t>(token >> 48u) != b.rxEpoch) {
            result = MSGB_STALE_EPOCH;
        } else if (b.lastSuccessValid && token == b.lastSuccess) {
            result = MSGB_DUPLICATE;
        } else if (!b.snapshot.valid) {
            result = MSGB_NO_CLAIM;
        } else if (!isOwner(b, c)) {
            result = MSGB_NOT_OWNER;
        } else if (token != b.snapshot.token) {
            result = MSGB_TOKEN_MISMATCH;
        } else if ((b.snapshot.reads & required) != required) {
            result = MSGB_NOT_READ;
        } else if (
            !b.queued.valid || b.queued.idHi != b.snapshot.packet.idHi || b.queued.idLo != b.snapshot.packet.idLo) {
            result = MSGB_IO_ERROR;
        } else {
            b.queued = Packet{};
            b.snapshot.acked = true;
            b.lastSuccessValid = true;
            b.lastSuccess = token;
        }
        b.ack = result;
        b.ackValid = true;
        b.ackId = token;
    }

    void releaseBankLocked(Bank& b, const WorkerContext& c, uint64_t token)
    {
        if (!validToken(token)) {
            b.rx = MSGB_BAD_TOKEN;
        } else if (static_cast<uint16_t>(token >> 48u) != b.rxEpoch) {
            b.rx = MSGB_STALE_EPOCH;
        } else if (!b.snapshot.valid) {
            b.rx = MSGB_NO_CLAIM;
        } else if (!isOwner(b, c)) {
            b.rx = MSGB_NOT_OWNER;
        } else if (token != b.snapshot.token) {
            b.rx = MSGB_TOKEN_MISMATCH;
        } else if (!b.snapshot.acked && b.claimSequence == kMaxClaimSequence) {
            b.rx = MSGB_EXHAUSTED;
        } else {
            b.snapshot = Snapshot{};
            b.rx = MSGB_OK;
        }
    }

    MsgbCode admitPacketLocked(unsigned sourceIndex, uint64_t control)
    {
        const uint64_t destination = static_cast<uint32_t>(control);
        const unsigned count = static_cast<unsigned>((control >> 32u) & 0xfu);
        if ((control >> 36u) != 0u || count > kMaxWords ||
            (destination >= kEndpoints && destination != kServiceEndpoint)) {
            return MSGB_BAD_COMMAND;
        }
        const unsigned target = (destination == kServiceEndpoint) ? kServiceBank : static_cast<unsigned>(destination);
        Bank& source = banks_.at(sourceIndex);
        Bank& dest = banks_.at(target);
        if (!source.enabled || !dest.enabled || dest.domain != source.domain) {
            return MSGB_BAD_COMMAND;
        }
        if (target != kServiceBank) {
            const unsigned destCore = target / (kWorkers * kACRs);
            if (draining_[destCore] || invocations_[destCore] == 0 || dest.invocation != invocations_[destCore]) {
                return MSGB_BAD_COMMAND;
            }
        }
        if (dest.queued.valid) {
            return MSGB_BUSY;
        }
        if (dest.claimSequence == kMaxClaimSequence || source.txSequence == UINT64_MAX) {
            return MSGB_EXHAUSTED;
        }

        Packet packet;
        packet.valid = true;
        packet.invocation = dest.invocation;
        packet.sourceInvocation = source.invocation;
        packet.control = control;
        packet.count = count;
        packet.idHi = ((sourceIndex == kServiceBank ? uint64_t(kServiceEndpoint) : uint64_t(sourceIndex)) << 32u) |
                      source.sourceEpoch;
        packet.idLo = ++source.txSequence;
        for (unsigned i = 0; i < count; ++i) {
            packet.words[i] = source.staging[i];
        }
        dest.queued = packet;
        dest.waiting = false;
        source.control = control;
        source.txHi = packet.idHi;
        source.txLo = packet.idLo;
        return MSGB_OK;
    }

    MsgbCode submitServicePacketLocked(
        uint32_t destination, const std::array<uint64_t, kMaxWords>& words, unsigned count)
    {
        if (count > kMaxWords) {
            return MSGB_BAD_COMMAND;
        }
        banks_[kServiceBank].staging = words;
        return admitPacketLocked(kServiceBank, (uint64_t(count) << 32u) | destination);
    }

    // -------------------------------------------------------------------------
    // Shared Memory Shadow & Ticket Helpers (caller holds mutex_)
    // -------------------------------------------------------------------------
    std::byte* resolveSharedAddressLocked(uintptr_t address, std::size_t bytes)
    {
        for (auto& region : sharedRegions_) {
            if (address >= region.address && address <= region.address + region.sizeBytes &&
                bytes <= region.sizeBytes - (address - region.address)) {
                return region.sharedData + (address - region.address);
            }
        }
        return reinterpret_cast<std::byte*>(address);
    }

    void syncRangeAcrossShadowsLocked(uintptr_t address, std::size_t bytes)
    {
        for (auto& region : sharedRegions_) {
            if (address >= region.address && address <= region.address + region.sizeBytes &&
                bytes <= region.sizeBytes - (address - region.address)) {
                const std::size_t offset = address - region.address;
                for (std::size_t c = 0; c < region.coreViews.size(); ++c) {
                    std::memcpy(region.coreViews[c].data() + offset, region.sharedData + offset, bytes);
                    std::memcpy(region.coreBaselines[c].data() + offset, region.sharedData + offset, bytes);
                }
                return;
            }
        }
    }

    void syncDescriptorAcrossShadowsLocked(uintptr_t descAddr) { syncRangeAcrossShadowsLocked(descAddr, 64u); }

    bool hasCoreShadowDiffsLocked(unsigned core) const
    {
        for (const auto& region : sharedRegions_) {
            if (core >= region.coreViews.size()) {
                continue;
            }
            if (std::memcmp(region.coreViews[core].data(), region.coreBaselines[core].data(), region.sizeBytes) != 0) {
                return true;
            }
        }
        return false;
    }

    void collectCoreShadowDiffsLocked(unsigned core, std::vector<StagedWrite>& outWrites)
    {
        for (auto& region : sharedRegions_) {
            if (core >= region.coreViews.size()) {
                continue;
            }
            auto& view = region.coreViews[core];
            auto& base = region.coreBaselines[core];
            std::size_t idx = 0;
            while (idx < region.sizeBytes) {
                if (view[idx] == base[idx]) {
                    ++idx;
                    continue;
                }
                const std::size_t runStart = idx;
                while (idx < region.sizeBytes && view[idx] != base[idx]) {
                    ++idx;
                }
                const std::size_t runLen = idx - runStart;
                StagedWrite w;
                w.destination = region.sharedData + runStart;
                w.payload.assign(
                    view.begin() + static_cast<std::ptrdiff_t>(runStart),
                    view.begin() + static_cast<std::ptrdiff_t>(idx));
                std::memcpy(base.data() + runStart, view.data() + runStart, runLen);
                outWrites.push_back(std::move(w));
            }
        }
    }

    static void applyWriteToShadowRegionLocked(
        SharedRegion& region, uintptr_t dstAddr, const std::vector<std::byte>& payload)
    {
        const uintptr_t sharedBase = reinterpret_cast<uintptr_t>(region.sharedData);
        if (dstAddr < sharedBase || dstAddr > sharedBase + region.sizeBytes ||
            payload.size() > region.sizeBytes - (dstAddr - sharedBase)) {
            return;
        }
        const std::size_t offset = dstAddr - sharedBase;
        for (std::size_t c = 0; c < region.coreViews.size(); ++c) {
            for (std::size_t b = 0; b < payload.size(); ++b) {
                if (region.coreViews[c][offset + b] == region.coreBaselines[c][offset + b]) {
                    region.coreViews[c][offset + b] = payload[b];
                    region.coreBaselines[c][offset + b] = payload[b];
                }
            }
        }
    }

    void commitTicketWritesLocked(const ReleaseTicket& ticket)
    {
        for (const auto& w : ticket.writes) {
            if (!w.destination || w.payload.empty()) {
                continue;
            }
            std::memcpy(w.destination, w.payload.data(), w.payload.size());
            const uintptr_t dstAddr = reinterpret_cast<uintptr_t>(w.destination);
            for (auto& region : sharedRegions_) {
                applyWriteToShadowRegionLocked(region, dstAddr, w.payload);
            }
        }
        hostMemoryFence(std::memory_order_release);
    }

    void refreshCoreShadowReadsLocked(unsigned core)
    {
        for (auto& region : sharedRegions_) {
            if (core >= region.coreViews.size()) {
                continue;
            }
            auto& view = region.coreViews[core];
            auto& base = region.coreBaselines[core];
            for (std::size_t i = 0; i < region.sizeBytes; ++i) {
                if (view[i] == base[i]) {
                    view[i] = region.sharedData[i];
                    base[i] = region.sharedData[i];
                }
            }
        }
    }

    bool hasDirtyWritesLocked(unsigned core, unsigned pe) const
    {
        const auto it = unfencedWrites_.find({core, pe});
        if (it != unfencedWrites_.end() && !it->second.empty()) {
            return true;
        }
        return hasCoreShadowDiffsLocked(core);
    }

    uint64_t bindDelayedTicketLocked(unsigned core, unsigned pe)
    {
        auto lfIt = lastFencedTicket_.find({core, pe});
        if (lfIt == lastFencedTicket_.end()) {
            return 0u;
        }
        auto ticketIt = releaseTickets_.find(lfIt->second);
        if (ticketIt == releaseTickets_.end() || ticketIt->second.state != TicketState::Delayed) {
            lastFencedTicket_.erase(lfIt);
            return 0u;
        }
        ++ticketIt->second.pendingRefs;
        return lfIt->second;
    }

    void releaseDelayedTicketRefLocked(uint64_t ticketId)
    {
        if (ticketId == 0u) {
            return;
        }
        auto it = releaseTickets_.find(ticketId);
        if (it == releaseTickets_.end()) {
            return;
        }
        if (it->second.pendingRefs > 0u) {
            --it->second.pendingRefs;
        }
        if (it->second.pendingRefs == 0u && it->second.state == TicketState::Visible) {
            auto lfIt = lastFencedTicket_.find({it->second.core, it->second.pe});
            if (lfIt != lastFencedTicket_.end() && lfIt->second == ticketId) {
                lastFencedTicket_.erase(lfIt);
            }
            releaseTickets_.erase(it);
        }
    }

    void cleanupFinishedVisibleTicketsLocked()
    {
        for (auto it = releaseTickets_.begin(); it != releaseTickets_.end();) {
            if (it->second.state == TicketState::Visible && it->second.pendingRefs == 0u) {
                auto lfIt = lastFencedTicket_.find({it->second.core, it->second.pe});
                if (lfIt != lastFencedTicket_.end() && lfIt->second == it->first) {
                    lastFencedTicket_.erase(lfIt);
                }
                it = releaseTickets_.erase(it);
            } else {
                ++it;
            }
        }
    }

    static StatefulEntry8B popStatefulEntryLocked(StatefulQueue8B& q)
    {
        StatefulEntry8B entry{};
        if (q.count == 0u || q.capacity == 0u) {
            return entry;
        }
        entry = q.entries[q.head];
        q.head = static_cast<uint16_t>((q.head + 1u) % q.capacity);
        --q.count;
        if (q.count == 0u) {
            q.head = 0u;
        }
        return entry;
    }

    void discardQueue8BTicketsLocked(const StatefulQueue8B& q)
    {
        for (unsigned i = 0; i < q.count; ++i) {
            const unsigned slot = q.capacity == 0u ? 0u : (q.head + i) % q.capacity;
            const uint64_t ticket = q.entries[slot].serviceTicket;
            if (ticket != 0u) {
                releaseDelayedTicketRefLocked(ticket);
            }
        }
    }

    void dequeueOneStatelessSlotLocked(uintptr_t address)
    {
        if ((address & 63u) != 0u || address == 0u) {
            return;
        }
        std::byte* descBytes = resolveSharedAddressLocked(address, 64u);
        uint64_t oldDesc = 0;
        std::memcpy(&oldDesc, descBytes, sizeof(uint64_t));
        const uint16_t capacity = static_cast<uint16_t>((oldDesc >> 22u) & 0x1ffu);
        const uint16_t head = static_cast<uint16_t>((oldDesc >> 9u) & 0x1ffu);
        const uint16_t tail = static_cast<uint16_t>(oldDesc & 0x1ffu);
        const unsigned state = static_cast<unsigned>((oldDesc >> 18u) & 3u);
        const unsigned qdat = static_cast<unsigned>((oldDesc >> 20u) & 3u);
        if (capacity == 0u || state == 2u || state == 3u) {
            return;
        }
        const uint16_t nextHead = static_cast<uint16_t>((head + 1u) % capacity);
        const unsigned nextState = (nextHead == tail) ? 2u : 0u;
        const uint64_t updated = (uint64_t(tail) & 0x1ffu) | ((uint64_t(nextHead) & 0x1ffu) << 9u) |
                                 (uint64_t(nextState & 3u) << 18u) | (uint64_t(qdat & 3u) << 20u) |
                                 ((uint64_t(capacity) & 0x1ffu) << 22u);
        std::memcpy(descBytes, &updated, sizeof(uint64_t));
        syncDescriptorAcrossShadowsLocked(address);
    }

    bool processManagedRequestLocked(uintptr_t address, ManagedCounter& counter, ManagedRequest& req)
    {
        const uint16_t op = static_cast<uint16_t>(req.word >> 48u);
        if (op == SA_OP_PUBLISH) {
            if (req.missingWriteFence) {
                if (req.serviceTicket != 0u) {
                    releaseDelayedTicketRefLocked(req.serviceTicket);
                    req.serviceTicket = 0u;
                }
                ++protocolRejected_;
                return true;
            }
            if (req.serviceTicket != 0u) {
                auto ticketIt = releaseTickets_.find(req.serviceTicket);
                if (ticketIt != releaseTickets_.end() && ticketIt->second.state != TicketState::Visible) {
                    return false;
                }
                releaseDelayedTicketRefLocked(req.serviceTicket);
                req.serviceTicket = 0u;
            }
            ++counter.count;
            queueSatisfiedSubscribersLocked(address, counter);
            return true;
        }
        if (op == SA_OP_SUBSCRIBE) {
            const uint16_t threshold = static_cast<uint16_t>((req.word >> 32u) & 0xffffu);
            const uint32_t endpoint = static_cast<uint32_t>(req.word);
            if (threshold == 0u || endpoint >= kEndpoints) {
                ++protocolRejected_;
                return true;
            }
            SubscriptionRecord sub;
            sub.workerCore = endpoint / (kWorkers * kACRs);
            sub.workerPe = (endpoint / kACRs) % kPEs;
            sub.endpoint = endpoint;
            sub.counter = address;
            sub.threshold = threshold;
            sub.notified = false;
            counter.subscribers.push_back(sub);
            queueSatisfiedSubscribersLocked(address, counter);
            return true;
        }
        ++protocolRejected_;
        return true;
    }

    void queueSatisfiedSubscribersLocked(uintptr_t address, ManagedCounter& counter)
    {
        for (auto& sub : counter.subscribers) {
            if (sub.notified || counter.count < sub.threshold) {
                continue;
            }
            sub.notified = true;
            pendingNotifications_.push_back(Notification{sub.endpoint, address});
        }
    }

    void drainStatefulManagedQueueLocked(uintptr_t address, ManagedCounter& counter, StatefulQueue8B& q)
    {
        while (q.count != 0u) {
            StatefulEntry8B& front = q.entries[q.head];
            ManagedRequest req{
                front.value, front.producerCore, front.producerPe, front.serviceTicket, front.missingWriteFence};
            if (!processManagedRequestLocked(address, counter, req)) {
                break;
            }
            front.serviceTicket = req.serviceTicket;
            popStatefulEntryLocked(q);
        }
    }

    void progressManagedQueuesLocked()
    {
        for (auto& [address, counter] : managedCounters_) {
            if (!counter.active) {
                continue;
            }
            for (auto it = counter.pendingQueue.begin(); it != counter.pendingQueue.end();) {
                if (processManagedRequestLocked(address, counter, *it)) {
                    it = counter.pendingQueue.erase(it);
                    dequeueOneStatelessSlotLocked(address);
                } else {
                    ++it;
                }
            }
            auto q8It = queues8B_.find(address);
            if (q8It != queues8B_.end()) {
                drainStatefulManagedQueueLocked(address, counter, q8It->second);
            }
        }
    }

    bool hasPendingNotificationForEndpointLocked(uint32_t endpoint) const
    {
        for (const auto& n : pendingNotifications_) {
            if (n.endpoint == endpoint) {
                return true;
            }
        }
        return false;
    }

    linx_msgb_result sendServiceNotificationUnlocked(uint32_t endpoint, uintptr_t queueAddr)
    {
        const ThreadWorkerBinding prevBinding = tlsWorkerBinding;
        struct RestoreGuard {
            const ThreadWorkerBinding& prev;
            ~RestoreGuard() { tlsWorkerBinding = prev; }
        } restore{prevBinding};

        tlsWorkerBinding.fabric = this;
        tlsWorkerBinding.context = WorkerContext{};
        tlsWorkerBinding.context.invocation = 1;
        tlsWorkerBinding.context.kernel = true;
        tlsWorkerBinding.context.serviceAgent = true;
        tlsWorkerBinding.bound = true;

        const ::pto::SyncNotifyMessage notice{::pto::SYNC_NOTIFY_TAG, static_cast<uint64_t>(queueAddr), UINT64_C(0)};
        return ::pto::PTOSendMessage(endpoint, notice);
    }

    bool beginNotificationDeliveryLocked(std::unique_lock<std::mutex>& lock)
    {
        progressManagedQueuesLocked();
        if (saDelivering_) {
            if (saDeliveringThread_ == std::this_thread::get_id()) {
                return false;
            }
            changed_.wait(lock, [&] { return !saDelivering_ || clusterAbort_; });
            if (saDelivering_ || pendingNotifications_.empty() || clusterAbort_) {
                return false;
            }
        } else if (pendingNotifications_.empty() || clusterAbort_) {
            return false;
        }
        saDelivering_ = true;
        saDeliveringThread_ = std::this_thread::get_id();
        return true;
    }

    // Centralized Sync Agent notification delivery: dispatches unified
    // pto::SyncNotifyMessage payloads via pto::PTOSendMessage (#358).
    void deliverPendingNotifications(const WorkerContext* caller = nullptr)
    {
        (void)caller;
        std::unique_lock<std::mutex> lock(mutex_);
        if (!beginNotificationDeliveryLocked(lock)) {
            return;
        }
        std::size_t scanIdx = 0;
        while (!clusterAbort_ && scanIdx < pendingNotifications_.size()) {
            const Notification n = pendingNotifications_[scanIdx];
            if (n.endpoint >= kEndpoints) {
                pendingNotifications_.erase(pendingNotifications_.begin() + static_cast<std::ptrdiff_t>(scanIdx));
                ++protocolRejected_;
                continue;
            }
            const Bank& dest = banks_[n.endpoint];
            const unsigned destCore = n.endpoint / (kWorkers * kACRs);
            const bool destReady = dest.enabled && !draining_[destCore] && invocations_[destCore] != 0 &&
                                   dest.invocation == invocations_[destCore];
            if (!destReady || dest.queued.valid) {
                ++scanIdx;
                continue;
            }
            pendingNotifications_.erase(pendingNotifications_.begin() + static_cast<std::ptrdiff_t>(scanIdx));
            enableServiceBankLocked(dest.domain);
            banks_[kServiceBank].domain = dest.domain;
            lock.unlock();
            const linx_msgb_result sendRes = sendServiceNotificationUnlocked(n.endpoint, n.queue);
            lock.lock();
            if (sendRes == LINX_MSGB_OK || sendRes == LINX_MSGB_DUPLICATE) {
                ++deliveredNotifications_;
                changed_.notify_all();
            } else if (!clusterAbort_) {
                const std::size_t pos = std::min(scanIdx, pendingNotifications_.size());
                pendingNotifications_.insert(pendingNotifications_.begin() + static_cast<std::ptrdiff_t>(pos), n);
                ++scanIdx;
            }
        }
        saDelivering_ = false;
        saDeliveringThread_ = std::thread::id{};
        changed_.notify_all();
    }

    bool autoEnableBanks_ = true;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::array<Bank, kEndpoints + 1> banks_{};
    std::array<std::array<std::array<unsigned, kThreads>, kPEs>, kMaxCores> selectors_{};
    std::array<uint64_t, kMaxCores> invocations_{};
    std::array<bool, kMaxCores> draining_{};
    std::map<uintptr_t, StatefulQueue8B> queues8B_;
    std::map<uintptr_t, ManagedCounter> managedCounters_;
    std::deque<Notification> pendingNotifications_;
    std::map<std::pair<unsigned, unsigned>, std::vector<StagedWrite>> unfencedWrites_;
    std::map<uint64_t, ReleaseTicket> releaseTickets_;
    std::map<std::pair<unsigned, unsigned>, uint64_t> lastFencedTicket_;
    std::vector<SharedRegion> sharedRegions_;
    std::array<unsigned, kMaxCores> coreBarrierArrived_{};
    std::array<uint64_t, kMaxCores> coreBarrierGeneration_{};
    unsigned configuredPeCount_ = 1;
    uint64_t nextReleaseTicket_ = 1;
    bool storeVisibilityDelayed_ = false;
    bool saDelivering_ = false;
    std::thread::id saDeliveringThread_{};
    uint64_t releaseEpoch_ = 0;
    uint64_t lastAcquireEpoch_ = 0;
    uint64_t eventEpoch_ = 0;
    uintptr_t lastEventAddress_ = 0;
    uint64_t protocolRejected_ = 0;
    uint64_t deliveredNotifications_ = 0;
    unsigned activeWorkers_ = 0;
    bool clusterAbort_ = false;
};

// -----------------------------------------------------------------------------
// Thread-Local Worker Context & Multi-Core Cluster Launcher
// -----------------------------------------------------------------------------
inline CollectiveFabric& defaultFabric()
{
    static CollectiveFabric fabric(true);
    return fabric;
}

inline std::pair<CollectiveFabric*, CollectiveFabric::WorkerContext> currentWorker()
{
    if (tlsWorkerBinding.bound && tlsWorkerBinding.fabric != nullptr) {
        return {tlsWorkerBinding.fabric, tlsWorkerBinding.context};
    }
    CollectiveFabric::WorkerContext ctx{};
    return {&defaultFabric(), ctx};
}

class ScopedWorkerContext {
public:
    ScopedWorkerContext(
        CollectiveFabric& fabric, unsigned core, unsigned pe = 0, unsigned acr = 0, unsigned slot = 0,
        uint64_t logicalCoreId = std::numeric_limits<uint64_t>::max(), uint64_t invocation = 1, bool kernel = true)
        : previous_(tlsWorkerBinding)
    {
        tlsWorkerBinding.fabric = &fabric;
        tlsWorkerBinding.context.core = core;
        tlsWorkerBinding.context.pe = pe;
        tlsWorkerBinding.context.acr = acr;
        tlsWorkerBinding.context.slot = slot;
        tlsWorkerBinding.context.logicalCoreId =
            (logicalCoreId == std::numeric_limits<uint64_t>::max()) ? uint64_t(core) : logicalCoreId;
        tlsWorkerBinding.context.invocation = invocation;
        tlsWorkerBinding.context.kernel = kernel;
        tlsWorkerBinding.context.serviceAgent = false;
        tlsWorkerBinding.bound = true;
    }

    ~ScopedWorkerContext() { tlsWorkerBinding = previous_; }

    ScopedWorkerContext(const ScopedWorkerContext&) = delete;
    ScopedWorkerContext& operator=(const ScopedWorkerContext&) = delete;

private:
    ThreadWorkerBinding previous_;
};

using SharedRegionDesc = SharedMemoryMapping;

struct MultiCoreConfig {
    unsigned coreCount = 2;
    unsigned peCount = 1;
    uint64_t domain = 1;
    bool storeVisibilityDelayed = false;
    std::span<const SharedMemoryMapping> sharedMemory{};
    CollectiveFabric* fabric = nullptr;
    bool resetFabric = false;
    std::function<void(CollectiveFabric&)> launcherInit{};
    std::function<void(CollectiveFabric&)> controller{};
    std::function<void(CollectiveFabric&)> launcherFini{};
};

using ClusterConfig = MultiCoreConfig;

PTO_COLLECTIVE_TARGET_NS_BEGIN

inline std::pair<CollectiveFabric*, CollectiveFabric::WorkerContext> activeWorker()
{
    if (tlsWorkerBinding.bound && tlsWorkerBinding.fabric != nullptr) {
        return {tlsWorkerBinding.fabric, tlsWorkerBinding.context};
    }
    CollectiveFabric::WorkerContext ctx{};
#if PTO_LINX_HAS_CORE_RUNTIME
    ctx.pe = pto::linx_cpu::threadIndex();
    ctx.logicalCoreId = ctx.pe;
#endif
    return {&defaultFabric(), ctx};
}

inline void prepareFabricForMultiCore(CollectiveFabric& fabric, const MultiCoreConfig& config)
{
    if (config.resetFabric) {
        fabric.reset(true);
    }
    fabric.setStoreVisibilityDelayed(config.storeVisibilityDelayed);
    fabric.setConfiguredPeCount(config.peCount);
    for (unsigned c = 0; c < config.coreCount; ++c) {
        fabric.beginCoreInvocation(c, 1u, config.domain);
    }
    if (!config.sharedMemory.empty()) {
        fabric.registerSharedRegions(config.sharedMemory, config.coreCount);
    }
    if (config.launcherInit) {
        ScopedWorkerContext launcherBind(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);
        config.launcherInit(fabric);
    }
    fabric.setActiveWorkerCount(config.coreCount * config.peCount);
}

#if PTO_LINX_HAS_CORE_RUNTIME
struct LinxClusterRuntimeState {
    std::vector<std::shared_ptr<pto::linx_cpu::CoreContext>> cores;
    std::vector<std::vector<pto::linx_cpu::MemoryRegion>> regions;
};

inline LinxClusterRuntimeState createLinxClusterRuntime(CollectiveFabric& fabric, const MultiCoreConfig& config)
{
    LinxClusterRuntimeState state;
    state.cores.resize(config.coreCount);
    state.regions.resize(config.coreCount);
    for (unsigned c = 0; c < config.coreCount; ++c) {
        state.cores[c] = std::make_shared<pto::linx_cpu::CoreContext>();
        state.cores[c]->activeMask = (1u << config.peCount) - 1u;
        const auto mappings = fabric.coreShadowMappings(c);
        state.regions[c].reserve(mappings.size());
        for (const auto& [addr, view] : mappings) {
            state.regions[c].push_back(pto::linx_cpu::MemoryRegion{addr, view});
        }
        state.cores[c]->memory = state.regions[c];
    }
    return state;
}
#endif

template <typename KernelFn, typename ErrorFn>
void executeMultiCoreWorker(
    CollectiveFabric& fabric, unsigned c, unsigned p, uint64_t lxlcid, KernelFn& kernel, ErrorFn& recordError
#if PTO_LINX_HAS_CORE_RUNTIME
    ,
    pto::linx_cpu::CoreContext* linxCore
#endif
)
{
    ScopedWorkerContext bind(fabric, c, p, 0u, 0u, lxlcid, 1u, true);
#if PTO_LINX_HAS_CORE_RUNTIME
    pto::linx_cpu::peIndex = p;
    pto::linx_cpu::currentCore = linxCore;
    ::pto::linx_collective::tlsCoreSyncHook = &pto::linx_cpu::syncCore;
#endif
    try {
        if constexpr (std::is_invocable_v<KernelFn, unsigned, unsigned>) {
            kernel(c, p);
        } else if constexpr (std::is_invocable_v<KernelFn, unsigned>) {
            kernel(static_cast<unsigned>(lxlcid));
        } else {
            kernel();
        }
    } catch (...) {
        recordError(std::current_exception());
#if PTO_LINX_HAS_CORE_RUNTIME
        std::lock_guard lock(linxCore->mutex);
        if (!linxCore->error) {
            linxCore->error = std::current_exception();
        }
        linxCore->changed.notify_all();
#endif
    }
#if PTO_LINX_HAS_CORE_RUNTIME
    {
        std::lock_guard lock(linxCore->mutex);
        linxCore->finished |= (1u << p);
        pto::linx_cpu::retireSharedExchanges(*linxCore);
        linxCore->changed.notify_all();
    }
    ::pto::linx_collective::tlsCoreSyncHook = nullptr;
    pto::linx_cpu::currentCore = nullptr;
#endif
    fabric.notifyWorkerFinished();
}

inline void joinThreadsAndFinalize(
    std::vector<std::thread>& threads, std::exception_ptr firstError, CollectiveFabric& fabric,
    const MultiCoreConfig& config)
{
    for (auto& t : threads) {
        if (t.joinable()) {
            t.join();
        }
    }
    if (firstError) {
        std::rethrow_exception(firstError);
    }
    if (config.launcherFini) {
        ScopedWorkerContext launcherBind(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);
        config.launcherFini(fabric);
    }
}

template <typename KernelFn>
void runMultiCore(KernelFn&& kernel, MultiCoreConfig config = {})
{
    if (config.coreCount < 1 || config.coreCount > CollectiveFabric::kMaxCores || config.peCount < 1 ||
        config.peCount > CollectiveFabric::kPEs) {
        throw std::invalid_argument("Linx multi-core cluster requires 1..16 cores and 1..4 PEs");
    }
    std::unique_ptr<CollectiveFabric> ownedFabric = config.fabric ? nullptr : std::make_unique<CollectiveFabric>(true);
    CollectiveFabric& fabric = config.fabric ? *config.fabric : *ownedFabric;
    prepareFabricForMultiCore(fabric, config);

    std::mutex errMutex;
    std::exception_ptr firstError = nullptr;
    auto recordError = [&](std::exception_ptr ep) {
        std::lock_guard<std::mutex> guard(errMutex);
        if (!firstError) {
            firstError = ep;
        }
        fabric.notifyClusterAbort();
    };
#if PTO_LINX_HAS_CORE_RUNTIME
    LinxClusterRuntimeState linxState = createLinxClusterRuntime(fabric, config);
#endif
    const unsigned totalWorkers = config.coreCount * config.peCount;
    std::vector<std::thread> threads;
    threads.reserve(totalWorkers + (config.controller ? 1u : 0u));
    for (unsigned idx = 0; idx < totalWorkers; ++idx) {
        const unsigned c = idx / config.peCount;
        const unsigned p = idx % config.peCount;
        const uint64_t lxlcid = (config.peCount == 1u) ? uint64_t(c) : uint64_t(idx);
        threads.emplace_back([&, c, p, lxlcid] {
            executeMultiCoreWorker(
                fabric, c, p, lxlcid, kernel, recordError
#if PTO_LINX_HAS_CORE_RUNTIME
                ,
                linxState.cores[c].get()
#endif
            );
        });
    }
    if (config.controller) {
        threads.emplace_back([&] {
            try {
                config.controller(fabric);
            } catch (...) {
                recordError(std::current_exception());
            }
        });
    }
    joinThreadsAndFinalize(threads, firstError, fabric, config);
}

template <typename T>
inline T* coreAddress(T* sharedPtr, std::size_t elemCount = 1)
{
#if PTO_LINX_HAS_CORE_RUNTIME
    (void)elemCount;
    return sharedPtr;
#else
    auto [fabric, ctx] = activeWorker();
    using RawT = std::remove_cv_t<T>;
    auto* rawBytes = fabric->coreShadowPointer(ctx.core, const_cast<RawT*>(sharedPtr), elemCount * sizeof(RawT));
    return reinterpret_cast<T*>(rawBytes);
#endif
}

PTO_COLLECTIVE_TARGET_NS_END

} // namespace pto::linx_collective

#if defined(__GNUC__) || defined(__clang__)
#define PTO_LINX_C_ABI_USED __attribute__((used))
#else
#define PTO_LINX_C_ABI_USED
#endif

// C ABI bridge for C/C++ <common/linx_msgb.h> under __CPU_SIM
extern "C" PTO_LINX_C_ABI_USED inline uint64_t pto_linx_sim_msgb_io_read(unsigned reg)
{
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    return fabric->ssrRead(ctx, reg);
}

extern "C" PTO_LINX_C_ABI_USED inline void pto_linx_sim_msgb_io_write(unsigned reg, uint64_t value)
{
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    fabric->ssrWrite(ctx, reg, value);
}

extern "C" PTO_LINX_C_ABI_USED inline void pto_linx_sim_msgb_io_send(uint64_t control)
{
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    fabric->bseSend(ctx, control);
}

extern "C" PTO_LINX_C_ABI_USED inline void pto_linx_sim_msgb_io_wait_event(void)
{
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    fabric->bweWait(ctx);
}

extern "C" PTO_LINX_C_ABI_USED inline uint64_t pto_linx_sim_gqm_io_st16b(
    uintptr_t queue_base, uint64_t cmd, uint64_t data)
{
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    const uint16_t saOp = static_cast<uint16_t>(cmd >> 48u);
    if (saOp == 8u) {
        return fabric->saCounterDestroy(queue_base);
    }
    const uint8_t rawCmd = static_cast<uint8_t>(cmd & 0xffu);
    unsigned qdat = 0u;
    if (rawCmd == pto::linx_collective::GQM_CMD_INIT) {
        const unsigned cfgQdat = static_cast<unsigned>((data >> 20u) & 3u);
        qdat = (cfgQdat == 3u) ? 3u : 1u;
    }
    const uint64_t words[2] = {data, 0u};
    return fabric->executeStatelessGqm(ctx, queue_base, rawCmd, qdat, words).status;
}

extern "C" PTO_LINX_C_ABI_USED inline uint64_t pto_linx_sim_gqm_io_ld16b(
    uintptr_t queue_base, uint64_t cmd, uint64_t init_cfg, uint64_t* out_low, uint64_t* out_high)
{
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    const uint16_t saOp = static_cast<uint16_t>(cmd >> 48u);
    const uint8_t rawCmd = static_cast<uint8_t>(cmd & 0xffu);
    if (rawCmd == pto::linx_collective::GQM_CMD_INIT && saOp != 0u) {
        const uint16_t cap =
            (init_cfg != 0u) ? static_cast<uint16_t>(init_cfg) : static_cast<uint16_t>((cmd >> 16u) & 0xffffu);
        const auto res = fabric->saCounterInit(ctx, queue_base, saOp, cap);
        if (out_low) {
            *out_low = res.words[0];
        }
        if (out_high) {
            *out_high = res.words[1];
        }
        return res.status;
    }
    const uint64_t cfgWords[2] = {init_cfg, 0u};
    const auto res = fabric->executeStatelessGqm(ctx, queue_base, rawCmd, 0u, cfgWords);
    if (out_low) {
        *out_low = res.words[0];
    }
    if (out_high) {
        *out_high = res.words[1];
    }
    return res.status;
}

extern "C" PTO_LINX_C_ABI_USED inline void pto_linx_sim_fence_io_d(unsigned pred, unsigned succ)
{
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    fabric->fenceD(ctx, pred, succ);
}

extern "C" PTO_LINX_C_ABI_USED inline void pto_linx_sim_sync_core(void)
{
    if (pto::linx_collective::tlsCoreSyncHook != nullptr) {
        pto::linx_collective::tlsCoreSyncHook();
        return;
    }
    auto [fabric, ctx] = pto::linx_collective::currentWorker();
    fabric->syncCore(ctx);
}

#undef PTO_LINX_C_ABI_USED

#endif // PTO_CPU_LINX_COLLECTIVE_RUNTIME_HPP_
