/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "linx_gqm_pubsub_kernel.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>

#include <pto/linx_collective.hpp>
#include <pto/pto-inst.hpp>

#if defined(LINX_GQM_BUILD_LINX_TARGET_OBJECT)
namespace linx_target {
#endif

namespace {

constexpr std::size_t kRowElems = 32u;

#if defined(PTO_CPU_SIM_TARGET_LINX)
using VecRowTile = pto::Tile<pto::Location::Vec, float, 1, static_cast<int>(kRowElems)>;
using GlobalRowTensor = pto::global_tensor<float, pto::RowMajor<1, static_cast<int>(kRowElems)>>;
inline void AssignVecTile(VecRowTile&, uint64_t) {}
#else
using VecRowTile = pto::Tile<
    pto::TileType::Vec, float, 1, static_cast<int>(kRowElems), pto::BLayout::RowMajor, 1, static_cast<int>(kRowElems)>;
using GlobalRowTensor = pto::GlobalTensor<
    float, pto::Shape<1, 1, 1, 1, static_cast<int>(kRowElems)>, pto::Stride<1, 1, 1, static_cast<int>(kRowElems), 1>>;
inline void AssignVecTile(VecRowTile& tile, uint64_t ubOffset) { pto::TASSIGN(tile, ubOffset); }
#endif

template <unsigned N>
struct alignas(64) PairedQueueStorage {
    uint64_t header[8]{};
    pto::gqm::Entry slots[N]{};
    uint64_t guard = UINT64_C(0x94ac87364bfa529e);
};

uint64_t PairedHighWord(uint64_t low) { return ((low << 23u) | (low >> 41u)) ^ UINT64_C(0xdebc753ba9812347); }

void SpinPushPaired(uintptr_t queue, uint64_t low, uint64_t high)
{
    for (;;) {
        const auto s = pto::gqm::try_push(queue, low, high);
        if (s.code() == 0u) {
            return;
        }
        if (s.code() != 1u) {
            throw pto::linx_collective::GqmFault(
                pto::linx_collective::GqmFault::Kind::Protocol, queue, "Unexpected paired push status");
        }
        std::this_thread::yield();
    }
}

pto::gqm::Entry SpinPopPaired(uintptr_t queue)
{
    for (;;) {
        const auto p = pto::gqm::try_pop(queue);
        if (p.status.code() == 0u) {
            return p.entry;
        }
        if (p.status.code() != 1u || p.entry.low != 0u || p.entry.high != 0u) {
            throw pto::linx_collective::GqmFault(
                pto::linx_collective::GqmFault::Kind::Protocol, queue, "Unexpected paired pop status");
        }
        std::this_thread::yield();
    }
}

void CollectProducerAckMask(uintptr_t queue, unsigned first)
{
    unsigned mask = 0u;
    while (mask != 0xfu) {
        const auto e = SpinPopPaired(queue);
        if (e.low < first || e.low >= first + 4u || e.high != PairedHighWord(e.low)) {
            throw pto::linx_collective::GqmFault(
                pto::linx_collective::GqmFault::Kind::Protocol, queue, "Corrupt ack entry");
        }
        const unsigned bit = 1u << static_cast<unsigned>(e.low - first);
        if ((mask & bit) != 0u) {
            throw pto::linx_collective::GqmFault(
                pto::linx_collective::GqmFault::Kind::Protocol, queue, "Duplicate ack entry");
        }
        mask |= bit;
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Linx-TileOP-API #358: 2-core, 2-TSTORE + pto::fence + pto::publish +
// pto::subscribe + centralized SA -> pto::PTOSendMessage -> pto::PTORecvMessage
// -----------------------------------------------------------------------------
bool RunTwoCoreTwoTStorePubSubExchange(ExchangeSchedule schedule, ExchangeTelemetry* telemetry)
{
    alignas(64) std::array<float, kRowElems> sram0SlotB{};
    alignas(64) std::array<float, kRowElems> sram1SlotA{};
    alignas(64) std::array<std::array<float, kRowElems>, 2> input0{};
    alignas(64) std::array<std::array<float, kRowElems>, 2> input1{};
    alignas(64) std::array<std::array<float, kRowElems>, 2> finalOut{};
    pto::SaCounter syncCounter{};

    for (std::size_t i = 0; i < kRowElems; ++i) {
        sram0SlotB[i] = -999.0f;
        sram1SlotA[i] = -999.0f;
        input0[0][i] = static_cast<float>(i + 1u);
        input1[0][i] = 10.0f;
        input0[1][i] = static_cast<float>((i + 1u) * 2u);
        input1[1][i] = 100.0f;
    }

    const uintptr_t counterQ = reinterpret_cast<uintptr_t>(&syncCounter);
    std::array<pto::linx_collective::SharedRegionDesc, 3> sharedRegions = {{
        {sram0SlotB.data(), sram0SlotB.size() * sizeof(float)},
        {sram1SlotA.data(), sram1SlotA.size() * sizeof(float)},
        {&syncCounter, sizeof(syncCounter)},
    }};

    std::atomic<bool> core0Subscribed{false};
    std::atomic<unsigned> bothSubmitted{0u};
    std::atomic<bool> kernelOk{true};
    std::array<std::atomic<bool>, 2> exec1Done{{{false}, {false}}};
    ExchangeTelemetry observed{};

    pto::linx_collective::ClusterConfig cfg;
    cfg.coreCount = 2u;
    cfg.peCount = 1u;
    cfg.domain = 1u;
    cfg.storeVisibilityDelayed = (schedule == ExchangeSchedule::DelayedStoreVisibility);
    cfg.sharedMemory = sharedRegions;

    cfg.launcherInit = [&](pto::linx_collective::CollectiveFabric&) {
        if (!pto::sa_counter_init(&syncCounter).ok()) {
            kernelOk.store(false, std::memory_order_relaxed);
        }
    };

    if (schedule == ExchangeSchedule::DelayedStoreVisibility) {
        cfg.controller = [&](pto::linx_collective::CollectiveFabric& fabric) {
            while (bothSubmitted.load(std::memory_order_acquire) < 2u) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            observed.counterBeforeAnyVisibility = fabric.managedCounterValue(counterQ);
            fabric.completeDelayedStoresForCore(0u);
            observed.counterAfterCore0Visibility = fabric.managedCounterValue(counterQ);
            observed.notificationsAfterCore0Visibility = fabric.deliveredNotificationCount();
            fabric.completeDelayedStoresForCore(1u);
        };
    }

    cfg.launcherFini = [&](pto::linx_collective::CollectiveFabric& fabric) {
        observed.counterAfterBothVisible = fabric.managedCounterValue(counterQ);
        observed.deliveredNotifications = fabric.deliveredNotificationCount();
        observed.recordedSubscriptions = fabric.saSubscriptions(counterQ).size();
        const auto destroyStatus = pto::sa_counter_destroy(&syncCounter);
        const bool inactiveAfterDestroy = !fabric.managedCounterActive(counterQ);
        const auto secondDestroy = pto::sa_counter_destroy(&syncCounter);
        observed.counterDestroyedCleanly = destroyStatus.ok() && inactiveAfterDestroy && (secondDestroy.code() == 2u);
    };

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned pe) {
            if (pe != 0u) {
                return;
            }
            float* writePeerSlot = (core == 0u) ? pto::linx_collective::coreAddress(sram1SlotA.data(), kRowElems) :
                                                  pto::linx_collective::coreAddress(sram0SlotB.data(), kRowElems);
            float* readLocalSlot = (core == 0u) ? pto::linx_collective::coreAddress(sram0SlotB.data(), kRowElems) :
                                                  pto::linx_collective::coreAddress(sram1SlotA.data(), kRowElems);

            GlobalRowTensor in0Global(input0[core].data());
            GlobalRowTensor in1Global(input1[core].data());
            GlobalRowTensor peerWriteGlobal(writePeerSlot);
            GlobalRowTensor localReadGlobal(readLocalSlot);
            GlobalRowTensor outGlobal(finalOut[core].data());

            VecRowTile tileIn0;
            VecRowTile tileIn1;
            VecRowTile tileProduced;
            VecRowTile tileExec1;
            VecRowTile tilePeer;
            VecRowTile tileFinal;
            AssignVecTile(tileIn0, 0x000u);
            AssignVecTile(tileIn1, 0x200u);
            AssignVecTile(tileProduced, 0x400u);
            AssignVecTile(tileExec1, 0x600u);
            AssignVecTile(tilePeer, 0x800u);
            AssignVecTile(tileFinal, 0xa00u);

            // exec0: each core produces 32 x FP32 (128B) and writes to peer SRAM via TSTORE.
            pto::TLOAD(tileIn0, in0Global);
            pto::TLOAD(tileIn1, in1Global);
            pto::TADD(tileProduced, tileIn0, tileIn1);
            pto::TSTORE(peerWriteGlobal, tileProduced);

            // Order prior TSTORE writes before subsequent GQM publish enqueue (fence.d 2, 6).
            pto::fence();

            if (schedule == ExchangeSchedule::Core0SubscribesEarlyCore1SubscribesLate) {
                if (core == 0u) {
                    if (!pto::publish(&syncCounter).ok() || !pto::subscribe(&syncCounter, 2u).ok()) {
                        kernelOk.store(false, std::memory_order_relaxed);
                        return;
                    }
                    core0Subscribed.store(true, std::memory_order_release);
                } else {
                    while (!core0Subscribed.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                    // Core 1's publish brings the shared SA counter to 2/2 BEFORE Core 1 subscribes.
                    if (!pto::publish(&syncCounter).ok() || !pto::subscribe(&syncCounter, 2u).ok()) {
                        kernelOk.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            } else {
                if (!pto::publish(&syncCounter).ok() || !pto::subscribe(&syncCounter, 2u).ok()) {
                    kernelOk.store(false, std::memory_order_relaxed);
                    return;
                }
                bothSubmitted.fetch_add(1u, std::memory_order_acq_rel);
            }

            // exec1: independent local computation overlapped before waiting on MSGB notification.
            pto::TADD(tileExec1, tileProduced, tileIn0);
            exec1Done[core].store(true, std::memory_order_relaxed);

            pto::SyncNotifyMessage notice{};
            const auto recvRes = pto::PTORecvMessage(
                0u, notice, [&syncCounter](const pto::SyncNotifyMessage& msg) { return msg.matches(&syncCounter); },
                pto::MsgWaitPolicy::WaitEvent);
            if (recvRes != LINX_MSGB_OK) {
                kernelOk.store(false, std::memory_order_relaxed);
                return;
            }

            // exec2: read peer-written tile from local SRAM and combine with exec1 result.
            pto::TLOAD(tilePeer, localReadGlobal);
            pto::TADD(tileFinal, tileExec1, tilePeer);
            pto::TSTORE(outGlobal, tileFinal);
        },
        cfg);

    observed.exec1CompletedBeforeWait[0] = exec1Done[0].load(std::memory_order_relaxed);
    observed.exec1CompletedBeforeWait[1] = exec1Done[1].load(std::memory_order_relaxed);
    if (telemetry != nullptr) {
        *telemetry = observed;
    }
    if (!kernelOk.load() || !observed.counterDestroyedCleanly) {
        return false;
    }

    for (std::size_t i = 0; i < kRowElems; ++i) {
        const float expectedA = input0[0][i] + input1[0][i];
        const float expectedB = input0[1][i] + input1[1][i];
        const float expectedOut0 = (expectedA + input0[0][i]) + expectedB;
        const float expectedOut1 = (expectedB + input0[1][i]) + expectedA;
        if (std::fabs(sram1SlotA[i] - expectedA) > 1e-5f || std::fabs(sram0SlotB[i] - expectedB) > 1e-5f ||
            std::fabs(finalOut[0][i] - expectedOut0) > 1e-5f || std::fabs(finalOut[1][i] - expectedOut1) > 1e-5f) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// 2-Core x 1-PE x 2-Thread shared-MSGB publish-subscribe:
//   Each PE's 2 threads share 2 MSGBs (msgb_id in 0..1) without thread isolation.
//   Thread tid in {0, 1} TSTOREs a tile to peer core, fences, publishes, and
//   subscribes on the CROSSED MSGB bank (rxBank = 1 - tid) so centralized SA's
//   PTOSendMessage(destination, SyncNotifyMessage) routes to msgb_id = 1 - tid,
//   which Thread tid receives via PTORecvMessage(rxBank, ...).
// -----------------------------------------------------------------------------
bool RunTwoThreadPerPeSharedMsgbPubSub()
{
    alignas(64) std::array<std::array<std::array<float, kRowElems>, 2>, 2> peerInbox{};
    alignas(64) std::array<std::array<std::array<float, kRowElems>, 2>, 2> finalOut{};
    pto::SaCounter syncCounter{};
    const uintptr_t counterQ = reinterpret_cast<uintptr_t>(&syncCounter);

    std::array<pto::linx_collective::SharedRegionDesc, 2> sharedRegions = {{
        {peerInbox.data(), sizeof(peerInbox)},
        {&syncCounter, sizeof(syncCounter)},
    }};

    std::atomic<bool> kernelOk{true};
    bool subscriptionsVerified = false;

    pto::linx_collective::MultiCoreConfig cfg;
    cfg.coreCount = 2u;
    cfg.peCount = 1u;
    cfg.threadsPerPe = 2u;
    cfg.domain = 1u;
    cfg.sharedMemory = sharedRegions;

    cfg.launcherFini = [&](pto::linx_collective::CollectiveFabric& fabric) {
        const auto subs = fabric.saSubscriptions(counterQ);
        unsigned mask = 0u;
        for (const auto& s : subs) {
            if (s.workerCore >= 2u || s.workerPe != 0u || s.msgbId >= 2u || s.threshold != 4u || !s.notified ||
                s.endpoint != pto::linx_collective::CollectiveFabric::peEndpointId(s.workerCore, 0u, s.msgbId)) {
                return;
            }
            mask |= (1u << (s.workerCore * 2u + s.msgbId));
        }
        subscriptionsVerified = (subs.size() == 4u) && (mask == 0xfu) && (fabric.managedCounterValue(counterQ) == 4u) &&
                                (fabric.deliveredNotificationCount() == 4u);
    };

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned pe, unsigned tid) {
            if (pe != 0u || tid >= 2u || pto::SSRGET<pto::SYS_PEID>() != 0u ||
                pto::SSRGET<pto::SYS_THREAD_ID>() != tid) {
                kernelOk.store(false, std::memory_order_relaxed);
                return;
            }

            alignas(64) std::array<float, kRowElems> localData{};
            alignas(64) std::array<float, kRowElems> biasData{};
            for (std::size_t i = 0; i < kRowElems; ++i) {
                localData[i] = static_cast<float>((core + 1u) * 100u + tid * 10u + i);
                biasData[i] = static_cast<float>(tid + 1u) * 0.5f;
            }

            const unsigned peerCore = 1u - core;
            const uint32_t rxBank = 1u - tid;
            float* peerDstPtr = pto::linx_collective::coreAddress(peerInbox[peerCore][tid].data(), kRowElems);
            float* crossReadPtr = pto::linx_collective::coreAddress(peerInbox[core][rxBank].data(), kRowElems);

            GlobalRowTensor srcG(localData.data());
            GlobalRowTensor biasG(biasData.data());
            GlobalRowTensor peerWriteG(peerDstPtr);
            GlobalRowTensor peerReadG(crossReadPtr);
            GlobalRowTensor outG(finalOut[core][tid].data());

            VecRowTile localTile;
            VecRowTile biasTile;
            VecRowTile peerTile;
            VecRowTile outTile;
            AssignVecTile(localTile, 0x000u);
            AssignVecTile(biasTile, 0x200u);
            AssignVecTile(peerTile, 0x400u);
            AssignVecTile(outTile, 0x600u);

            pto::TLOAD(localTile, srcG);
            pto::TSTORE(peerWriteG, localTile);

            pto::fence();
            if (!pto::publish(&syncCounter).ok() || !pto::subscribe(&syncCounter, 4u, rxBank).ok()) {
                kernelOk.store(false, std::memory_order_relaxed);
                return;
            }

            pto::TLOAD(biasTile, biasG);
            pto::SyncNotifyMessage notice{};
            const pto::MsgWaitPolicy policy = (tid == 0u) ? pto::MsgWaitPolicy::WaitEvent : pto::MsgWaitPolicy::Spin;
            if (pto::PTORecvMessage(
                    rxBank, notice, [&syncCounter](const pto::SyncNotifyMessage& m) { return m.matches(&syncCounter); },
                    policy) != LINX_MSGB_OK) {
                kernelOk.store(false, std::memory_order_relaxed);
                return;
            }

            pto::TLOAD(peerTile, peerReadG);
            pto::TADD(outTile, peerTile, biasTile);
            pto::TSTORE(outG, outTile);
        },
        cfg);

    if (!kernelOk.load() || !subscriptionsVerified) {
        return false;
    }

    for (unsigned core = 0u; core < 2u; ++core) {
        const unsigned peerCore = 1u - core;
        for (unsigned tid = 0u; tid < 2u; ++tid) {
            const unsigned srcTid = 1u - tid;
            const float bias = static_cast<float>(tid + 1u) * 0.5f;
            for (std::size_t i = 0; i < kRowElems; ++i) {
                const float expected = static_cast<float>((peerCore + 1u) * 100u + srcTid * 10u + i) + bias;
                if (std::fabs(finalOut[core][tid][i] - expected) > 1e-4f) {
                    return false;
                }
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Linx-TileOP-API PR #361: 8-worker (4P + 4C, 2 cores x 4 PEs) paired 16B GQM
// FIFO stress test + pto::SYNC_CORE() intra-core PE barrier verification
// -----------------------------------------------------------------------------
bool RunGqmPairEightWorkerMpmcFifo()
{
    constexpr unsigned kProducers = 4u;
    constexpr unsigned kConsumers = 4u;
    constexpr unsigned kItems = 6u;
    constexpr unsigned kCapacity = 4u;
    constexpr uint64_t kStop = UINT64_C(0xfedcba98765432ff);
    constexpr uint64_t kTag = UINT64_C(0xa500000000000000);

    PairedQueueStorage<kCapacity> dataQueue{};
    PairedQueueStorage<8u> ackQueue{};
    PairedQueueStorage<4u> startQueue{};
    PairedQueueStorage<3u> proceedQueue{};

    std::array<std::array<pto::gqm::Entry, kProducers * kItems>, kConsumers> consumed{};
    std::array<unsigned, kConsumers> consumedCounts{};
    std::array<std::array<std::atomic<uint32_t>, 4>, 2> peStageDone{};
    std::atomic<unsigned> fullCodeObserved{0u};
    std::atomic<uint64_t> finalFreeCount{0u};
    std::atomic<unsigned> finalEmptyCode{0u};

    const uintptr_t dataAddr = reinterpret_cast<uintptr_t>(&dataQueue);
    const uintptr_t ackAddr = reinterpret_cast<uintptr_t>(&ackQueue);
    const uintptr_t startAddr = reinterpret_cast<uintptr_t>(&startQueue);
    const uintptr_t proceedAddr = reinterpret_cast<uintptr_t>(&proceedQueue);

    std::array<pto::linx_collective::SharedRegionDesc, 4> regions = {{
        {&dataQueue, sizeof(dataQueue)},
        {&ackQueue, sizeof(ackQueue)},
        {&startQueue, sizeof(startQueue)},
        {&proceedQueue, sizeof(proceedQueue)},
    }};

    pto::linx_collective::ClusterConfig cfg;
    cfg.coreCount = 2u;
    cfg.peCount = 4u;
    cfg.domain = 1u;
    cfg.sharedMemory = regions;

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned pe) {
            const uint64_t id = pto::SSRGET<pto::SYS_LXLCID>();
            if (id >= 8u || core >= 2u || pe >= 4u) {
                throw std::runtime_error("Worker ID out of 0..7 range");
            }

            // Exercise intra-core PE barrier pto::SYNC_CORE() across all 4 PEs of each core.
            peStageDone[core][pe].store(1u, std::memory_order_relaxed);
            pto::SYNC_CORE();
            for (unsigned peerPe = 0u; peerPe < 4u; ++peerPe) {
                if (peStageDone[core][peerPe].load(std::memory_order_relaxed) != 1u) {
                    throw std::runtime_error("pto::SYNC_CORE did not synchronize all PEs in core");
                }
            }

            if (id == 0u) {
                if (pto::gqm::initialize(proceedAddr, 3u).raw != 3u * 16u ||
                    pto::gqm::initialize(ackAddr, 8u).raw != 8u * 16u ||
                    pto::gqm::initialize(startAddr, 4u).raw != 4u * 16u ||
                    pto::gqm::initialize(dataAddr, kCapacity).raw != kCapacity * 16u) {
                    throw std::runtime_error("Paired GQM initialize returned unexpected byte capacity");
                }
            } else {
                for (;;) {
                    const auto rem = pto::gqm::remaining(dataAddr);
                    if (rem.status.code() == 0u) {
                        break;
                    }
                    if (rem.status.code() != 2u) {
                        throw std::runtime_error("Unexpected pre-init remaining status code");
                    }
                    std::this_thread::yield();
                }
            }

            if (id < kProducers) {
                const uint64_t first = kTag | (id << 32u);
                SpinPushPaired(dataAddr, first, PairedHighWord(first));
                SpinPushPaired(ackAddr, id, PairedHighWord(id));
                if (id == 0u) {
                    CollectProducerAckMask(ackAddr, 0u);
                    const auto full = pto::gqm::try_push(dataAddr, kStop, PairedHighWord(kStop));
                    fullCodeObserved.store(full.code(), std::memory_order_relaxed);
                    for (unsigned c = 0u; c < kConsumers; ++c) {
                        SpinPushPaired(startAddr, 1u, 2u);
                    }
                    for (unsigned p = 1u; p < kProducers; ++p) {
                        SpinPushPaired(proceedAddr, 3u, 4u);
                    }
                } else {
                    const auto gate = SpinPopPaired(proceedAddr);
                    if (gate.low != 3u || gate.high != 4u) {
                        throw std::runtime_error("Proceed gate payload mismatch");
                    }
                }

                for (unsigned i = 1u; i < kItems; ++i) {
                    const uint64_t low = first | i;
                    SpinPushPaired(dataAddr, low, PairedHighWord(low));
                }
                SpinPushPaired(ackAddr, id + 8u, PairedHighWord(id + 8u));

                if (id == 0u) {
                    CollectProducerAckMask(ackAddr, 8u);
                    for (unsigned c = 0u; c < kConsumers; ++c) {
                        SpinPushPaired(dataAddr, kStop, PairedHighWord(kStop));
                    }
                    CollectProducerAckMask(ackAddr, 4u);
                    const auto free = pto::gqm::remaining(dataAddr);
                    const auto empty = pto::gqm::try_pop(dataAddr);
                    finalFreeCount.store(free.count, std::memory_order_relaxed);
                    finalEmptyCode.store(empty.status.code(), std::memory_order_relaxed);
                }
            } else {
                const auto go = SpinPopPaired(startAddr);
                if (go.low != 1u || go.high != 2u) {
                    throw std::runtime_error("Consumer start gate mismatch");
                }
                unsigned count = 0u;
                for (;;) {
                    const auto e = SpinPopPaired(dataAddr);
                    if (e.high != PairedHighWord(e.low)) {
                        throw std::runtime_error("Paired 16B word tearing detected");
                    }
                    if (e.low == kStop) {
                        break;
                    }
                    if (count >= kProducers * kItems) {
                        throw std::runtime_error("Consumer overflow");
                    }
                    consumed[static_cast<std::size_t>(id - 4u)][count++] = e;
                }
                consumedCounts[static_cast<std::size_t>(id - 4u)] = count;
                SpinPushPaired(ackAddr, id, PairedHighWord(id));
            }
        },
        cfg);

    if (fullCodeObserved.load() != 1u || finalFreeCount.load() != kCapacity || finalEmptyCode.load() != 1u) {
        return false;
    }
    if (dataQueue.guard != UINT64_C(0x94ac87364bfa529e) || ackQueue.guard != UINT64_C(0x94ac87364bfa529e)) {
        return false;
    }

    // Verify exact item conservation (24 unique items) and per-producer FIFO order within each consumer.
    std::array<std::array<bool, kItems>, kProducers> seen{};
    unsigned total = 0u;
    for (unsigned c = 0u; c < kConsumers; ++c) {
        std::array<int, kProducers> lastSeq = {-1, -1, -1, -1};
        for (unsigned idx = 0u; idx < consumedCounts[c]; ++idx) {
            const uint64_t low = consumed[c][idx].low;
            if ((low & UINT64_C(0xff00000000000000)) != kTag) {
                return false;
            }
            const auto prod = static_cast<unsigned>((low >> 32u) & 0x00ffffffu);
            const auto seq = static_cast<unsigned>(low & 0xffffffffu);
            if (prod >= kProducers || seq >= kItems || seen[prod][seq] || static_cast<int>(seq) <= lastSeq[prod]) {
                return false;
            }
            seen[prod][seq] = true;
            lastSeq[prod] = static_cast<int>(seq);
            ++total;
        }
    }
    return total == kProducers * kItems;
}

// -----------------------------------------------------------------------------
// Collective 1: 4-Core Multi-Round AllGather
// Pattern: TSTORE -> pto::fence -> pto::publish -> pto::subscribe ->
//          pto::PTORecvMessage -> TLOAD all peers' gathered shards
// -----------------------------------------------------------------------------
bool RunMultiCorePubSubAllGather()
{
    constexpr unsigned kCores = 4u;
    constexpr unsigned kRounds = 3u;
    alignas(64) std::array<std::array<float, kRowElems>, kCores> sharedGather{};
    alignas(64) std::array<std::array<std::array<float, kRowElems>, kCores>, kCores> gatheredOut{};
    std::array<pto::SaCounter, kRounds> readyCounters{};
    std::array<pto::SaCounter, kRounds> doneCounters{};

    std::array<pto::linx_collective::SharedRegionDesc, 1u + 2u * kRounds> regions{};
    regions[0] = {sharedGather.data(), sizeof(sharedGather)};
    for (unsigned r = 0u; r < kRounds; ++r) {
        regions[1u + r] = {&readyCounters[r], sizeof(pto::SaCounter)};
        regions[1u + kRounds + r] = {&doneCounters[r], sizeof(pto::SaCounter)};
    }

    pto::linx_collective::ClusterConfig cfg;
    cfg.coreCount = kCores;
    cfg.peCount = 1u;
    cfg.domain = 1u;
    cfg.sharedMemory = regions;

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned) {
            for (unsigned r = 0u; r < kRounds; ++r) {
                alignas(64) std::array<float, kRowElems> localShard{};
                for (std::size_t i = 0; i < kRowElems; ++i) {
                    localShard[i] = static_cast<float>((r + 1u) * 100u + core * 10u + i);
                }

                float* myGatherSlot = pto::linx_collective::coreAddress(sharedGather[core].data(), kRowElems);
                GlobalRowTensor srcGlobal(localShard.data());
                GlobalRowTensor dstGlobal(myGatherSlot);
                VecRowTile tileLocal;
                AssignVecTile(tileLocal, 0x000u);
                pto::TLOAD(tileLocal, srcGlobal);
                pto::TSTORE(dstGlobal, tileLocal);

                pto::fence();
                pto::SaCounter* readyCounter = &readyCounters[r];
                if (!pto::publish(readyCounter).ok() ||
                    !pto::subscribe(readyCounter, static_cast<uint16_t>(kCores)).ok()) {
                    throw std::runtime_error("AllGather ready publish/subscribe failed");
                }

                const pto::MsgWaitPolicy waitPolicy =
                    (r % 2u == 0u) ? pto::MsgWaitPolicy::WaitEvent : pto::MsgWaitPolicy::Spin;
                pto::SyncNotifyMessage readyNotice{};
                if (pto::PTORecvMessage(
                        0u, readyNotice,
                        [readyCounter](const pto::SyncNotifyMessage& m) { return m.matches(readyCounter); },
                        waitPolicy) != LINX_MSGB_OK) {
                    throw std::runtime_error("AllGather ready PTORecvMessage failed");
                }

                // Every core gathers all 4 shards via TLOAD -> TSTORE into its local output table.
                for (unsigned peer = 0u; peer < kCores; ++peer) {
                    VecRowTile peerTile;
                    AssignVecTile(peerTile, 0x200u);
                    GlobalRowTensor peerGlobal(pto::linx_collective::coreAddress(sharedGather[peer].data(), kRowElems));
                    GlobalRowTensor outGlobal(gatheredOut[core][peer].data());
                    pto::TLOAD(peerTile, peerGlobal);
                    pto::TSTORE(outGlobal, peerTile);
                }

                // Order prior shared reads before signaling round completion so next round cannot overwrite early.
                pto::fence<pto::FENCE_READ, pto::FENCE_W_DEV>();
                pto::SaCounter* doneCounter = &doneCounters[r];
                if (!pto::publish(doneCounter).ok() ||
                    !pto::subscribe(doneCounter, static_cast<uint16_t>(kCores)).ok()) {
                    throw std::runtime_error("AllGather done publish/subscribe failed");
                }
                pto::SyncNotifyMessage doneNotice{};
                if (pto::PTORecvMessage(
                        0u, doneNotice,
                        [doneCounter](const pto::SyncNotifyMessage& m) { return m.matches(doneCounter); },
                        pto::MsgWaitPolicy::WaitEvent) != LINX_MSGB_OK) {
                    throw std::runtime_error("AllGather done PTORecvMessage failed");
                }
            }
        },
        cfg);

    for (unsigned observer = 0u; observer < kCores; ++observer) {
        for (unsigned srcCore = 0u; srcCore < kCores; ++srcCore) {
            for (std::size_t i = 0; i < kRowElems; ++i) {
                const float expected = static_cast<float>(kRounds * 100u + srcCore * 10u + i);
                if (std::fabs(gatheredOut[observer][srcCore][i] - expected) > 1e-4f) {
                    return false;
                }
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Collective 2: 4-Core AllReduce (Reduce-Scatter + AllGather)
// Phase 1 (Reduce-Scatter): each core TSTOREs 4 partition tiles to partition
//   owners, calls pto::fence(), publishes to all 4 scatter SA counters,
//   subscribes to its own partition counter (threshold = 4), receives SA
//   notification via pto::PTORecvMessage, and reduces its partition via TADD.
// Phase 2 (AllGather): each core TSTOREs its reduced partition tile, calls
//   pto::fence(), publishes/subscribes on gatherCounter (threshold = 4),
//   waits via pto::PTORecvMessage, and TLOADs all 4 reduced partitions.
// -----------------------------------------------------------------------------
bool RunMultiCorePubSubAllReduce()
{
    constexpr unsigned kCores = 4u;
    alignas(64) std::array<std::array<std::array<float, kRowElems>, kCores>, kCores> scatterStage{};
    alignas(64) std::array<std::array<float, kRowElems>, kCores> reducedPartitions{};
    alignas(64) std::array<std::array<std::array<float, kRowElems>, kCores>, kCores> localInputs{};
    alignas(64) std::array<std::array<std::array<float, kRowElems>, kCores>, kCores> allReduceOut{};
    std::array<pto::SaCounter, kCores> scatterCounters{};
    pto::SaCounter gatherCounter{};

    for (unsigned c = 0u; c < kCores; ++c) {
        for (unsigned part = 0u; part < kCores; ++part) {
            for (std::size_t i = 0; i < kRowElems; ++i) {
                localInputs[c][part][i] = static_cast<float>((c + 1u) * 100u + part * 10u + i) * 0.5f;
            }
        }
    }

    std::array<pto::linx_collective::SharedRegionDesc, 3u + kCores> regions{};
    regions[0] = {scatterStage.data(), sizeof(scatterStage)};
    regions[1] = {reducedPartitions.data(), sizeof(reducedPartitions)};
    regions[2] = {&gatherCounter, sizeof(gatherCounter)};
    for (unsigned c = 0u; c < kCores; ++c) {
        regions[3u + c] = {&scatterCounters[c], sizeof(pto::SaCounter)};
    }

    pto::linx_collective::ClusterConfig cfg;
    cfg.coreCount = kCores;
    cfg.peCount = 1u;
    cfg.domain = 1u;
    cfg.sharedMemory = regions;

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned) {
            // Phase 1: TSTORE each partition [0..3] to its partition owner's staging slot.
            for (unsigned owner = 0u; owner < kCores; ++owner) {
                VecRowTile partTile;
                AssignVecTile(partTile, 0x000u);
                GlobalRowTensor srcGlobal(localInputs[core][owner].data());
                float* stageSlot = pto::linx_collective::coreAddress(scatterStage[owner][core].data(), kRowElems);
                GlobalRowTensor stageGlobal(stageSlot);
                pto::TLOAD(partTile, srcGlobal);
                pto::TSTORE(stageGlobal, partTile);
            }

            // Single write->device fence orders all 4 prior TSTOREs before publishing to the 4 partition counters.
            pto::fence();
            for (unsigned owner = 0u; owner < kCores; ++owner) {
                if (!pto::publish(&scatterCounters[owner]).ok()) {
                    throw std::runtime_error("AllReduce scatter publish failed");
                }
            }
            if (!pto::subscribe(&scatterCounters[core], static_cast<uint16_t>(kCores)).ok()) {
                throw std::runtime_error("AllReduce scatter subscribe failed");
            }

            pto::SyncNotifyMessage scatterNotice{};
            if (pto::PTORecvMessage(
                    0u, scatterNotice,
                    [&](const pto::SyncNotifyMessage& m) { return m.matches(&scatterCounters[core]); },
                    pto::MsgWaitPolicy::WaitEvent) != LINX_MSGB_OK) {
                throw std::runtime_error("AllReduce scatter PTORecvMessage failed");
            }

            // Reduce owned partition `core` across all 4 peers via TLOAD + TADD, then TSTORE reduced shard.
            VecRowTile accTile;
            AssignVecTile(accTile, 0x200u);
            GlobalRowTensor firstContrib(pto::linx_collective::coreAddress(scatterStage[core][0].data(), kRowElems));
            pto::TLOAD(accTile, firstContrib);
            for (unsigned srcCore = 1u; srcCore < kCores; ++srcCore) {
                VecRowTile contribTile;
                AssignVecTile(contribTile, 0x400u);
                GlobalRowTensor contribGlobal(
                    pto::linx_collective::coreAddress(scatterStage[core][srcCore].data(), kRowElems));
                pto::TLOAD(contribTile, contribGlobal);
                pto::TADD(accTile, accTile, contribTile);
            }
            GlobalRowTensor reducedDst(pto::linx_collective::coreAddress(reducedPartitions[core].data(), kRowElems));
            pto::TSTORE(reducedDst, accTile);

            // Phase 2: AllGather reduced partitions across all 4 cores.
            pto::fence();
            if (!pto::publish(&gatherCounter).ok() ||
                !pto::subscribe(&gatherCounter, static_cast<uint16_t>(kCores)).ok()) {
                throw std::runtime_error("AllReduce gather publish/subscribe failed");
            }

            pto::SyncNotifyMessage gatherNotice{};
            if (pto::PTORecvMessage(
                    0u, gatherNotice, [&](const pto::SyncNotifyMessage& m) { return m.matches(&gatherCounter); },
                    pto::MsgWaitPolicy::WaitEvent) != LINX_MSGB_OK) {
                throw std::runtime_error("AllReduce gather PTORecvMessage failed");
            }

            for (unsigned part = 0u; part < kCores; ++part) {
                VecRowTile reducedTile;
                AssignVecTile(reducedTile, 0x600u);
                GlobalRowTensor reducedSrc(
                    pto::linx_collective::coreAddress(reducedPartitions[part].data(), kRowElems));
                GlobalRowTensor finalDst(allReduceOut[core][part].data());
                pto::TLOAD(reducedTile, reducedSrc);
                pto::TSTORE(finalDst, reducedTile);
            }
        },
        cfg);

    for (unsigned core = 0u; core < kCores; ++core) {
        for (unsigned part = 0u; part < kCores; ++part) {
            for (std::size_t i = 0; i < kRowElems; ++i) {
                float expected = 0.0f;
                for (unsigned src = 0u; src < kCores; ++src) {
                    expected += localInputs[src][part][i];
                }
                if (std::fabs(allReduceOut[core][part][i] - expected) > 1e-4f) {
                    return false;
                }
            }
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Collective 3: 4-Core Personalized All-to-All Exchange
// Core `src` writes tile `send[src][dst]` directly into `inbox[dst][src]` via
// TSTORE for all dst in 0..3, executes pto::fence(), publishes to each
// destination's inboxCounter[dst], subscribes to inboxCounter[src] with
// threshold = 4, overlaps local bias tile preparation, waits via
// pto::PTORecvMessage, and TLOADs + processes its transposed [4 x 32] tiles.
// -----------------------------------------------------------------------------
bool RunMultiCorePubSubAllToAll()
{
    constexpr unsigned kCores = 4u;
    alignas(64) std::array<std::array<std::array<float, kRowElems>, kCores>, kCores> sendMatrix{};
    alignas(64) std::array<std::array<std::array<float, kRowElems>, kCores>, kCores> sharedInbox{};
    alignas(64) std::array<std::array<std::array<float, kRowElems>, kCores>, kCores> recvMatrix{};
    std::array<pto::SaCounter, kCores> inboxCounters{};

    for (unsigned src = 0u; src < kCores; ++src) {
        for (unsigned dst = 0u; dst < kCores; ++dst) {
            for (std::size_t i = 0; i < kRowElems; ++i) {
                sendMatrix[src][dst][i] = static_cast<float>(src * 1000u + dst * 100u + i);
            }
        }
    }

    std::array<pto::linx_collective::SharedRegionDesc, 1u + kCores> regions{};
    regions[0] = {sharedInbox.data(), sizeof(sharedInbox)};
    for (unsigned c = 0u; c < kCores; ++c) {
        regions[1u + c] = {&inboxCounters[c], sizeof(pto::SaCounter)};
    }

    pto::linx_collective::ClusterConfig cfg;
    cfg.coreCount = kCores;
    cfg.peCount = 1u;
    cfg.domain = 1u;
    cfg.sharedMemory = regions;

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned) {
            // 1. Scatter personalized tiles to every destination core's inbox slot via TSTORE.
            for (unsigned dst = 0u; dst < kCores; ++dst) {
                VecRowTile outbound;
                AssignVecTile(outbound, 0x000u);
                GlobalRowTensor srcGlobal(sendMatrix[core][dst].data());
                float* dstInboxSlot = pto::linx_collective::coreAddress(sharedInbox[dst][core].data(), kRowElems);
                GlobalRowTensor dstGlobal(dstInboxSlot);
                pto::TLOAD(outbound, srcGlobal);
                pto::TSTORE(dstGlobal, outbound);
            }

            // 2. Order all 4 TSTOREs before enqueuing GQM publish notifications.
            pto::fence();
            for (unsigned dst = 0u; dst < kCores; ++dst) {
                if (!pto::publish(&inboxCounters[dst]).ok()) {
                    throw std::runtime_error("All-to-All publish failed");
                }
            }
            if (!pto::subscribe(&inboxCounters[core], static_cast<uint16_t>(kCores)).ok()) {
                throw std::runtime_error("All-to-All subscribe failed");
            }

            // 3. Overlap local bias tile preparation before waiting on centralized SA notification.
            alignas(64) std::array<float, kRowElems> localBiasData{};
            localBiasData.fill(static_cast<float>(core + 1u));
            VecRowTile biasTile;
            AssignVecTile(biasTile, 0x200u);
            GlobalRowTensor biasGlobal(localBiasData.data());
            pto::TLOAD(biasTile, biasGlobal);

            // 4. Receive unified SyncNotifyMessage dispatched by centralized SA via pto::PTOSendMessage.
            pto::SyncNotifyMessage notice{};
            if (pto::PTORecvMessage(
                    0u, notice, [&](const pto::SyncNotifyMessage& m) { return m.matches(&inboxCounters[core]); },
                    pto::MsgWaitPolicy::WaitEvent) != LINX_MSGB_OK) {
                throw std::runtime_error("All-to-All PTORecvMessage failed");
            }

            // 5. Consume all 4 received tiles from local inbox and combine with overlapped local bias tile.
            for (unsigned from = 0u; from < kCores; ++from) {
                VecRowTile inbound;
                VecRowTile combined;
                AssignVecTile(inbound, 0x400u);
                AssignVecTile(combined, 0x600u);
                GlobalRowTensor inboxGlobal(
                    pto::linx_collective::coreAddress(sharedInbox[core][from].data(), kRowElems));
                GlobalRowTensor outGlobal(recvMatrix[core][from].data());
                pto::TLOAD(inbound, inboxGlobal);
                pto::TADD(combined, inbound, biasTile);
                pto::TSTORE(outGlobal, combined);
            }
        },
        cfg);

    for (unsigned dst = 0u; dst < kCores; ++dst) {
        const float bias = static_cast<float>(dst + 1u);
        for (unsigned src = 0u; src < kCores; ++src) {
            for (std::size_t i = 0; i < kRowElems; ++i) {
                const float expected = static_cast<float>(src * 1000u + dst * 100u + i) + bias;
                if (std::fabs(recvMatrix[dst][src][i] - expected) > 1e-4f) {
                    return false;
                }
            }
        }
    }
    return true;
}

#if defined(LINX_GQM_BUILD_LINX_TARGET_OBJECT)
} // namespace linx_target
#endif
