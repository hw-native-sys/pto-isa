/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <cstring>
#include <vector>
#include <gtest/gtest.h>
#include <pto/pto-inst.hpp>
#include <pto/comm/async/rdma/rdma_external.hpp>

// Run the device backend against ordinary memory. Trap CQ reads by the producer
// and advance a deterministic clock so a paused poller also exercises Wait.
namespace pto::comm::rdma::in_die {

static uint64_t cqBegin;
static uint64_t cqEnd;
static uint32_t cqReads;

inline uint64_t ReadSystemCycle()
{
    static uint64_t ticks = 0;
    return ticks += 10000000U;
}

template <typename T>
inline T ld_dev(T* addr, int)
{
    const auto address = reinterpret_cast<uint64_t>(addr);
    cqReads += address >= cqBegin && address < cqEnd;
    return *addr;
}

inline void copy_ubuf_to_gm_align_b32(void* dst, void* src, int, int, uint32_t bytes, int, int, int, int)
{
    std::memcpy(dst, src, bytes);
}

} // namespace pto::comm::rdma::in_die

#include <pto/comm/async/rdma/rdma_async_intrin.hpp>

namespace {
using namespace pto::comm;
namespace die = rdma::in_die;

uint64_t Address(const void* ptr) { return reinterpret_cast<uint64_t>(ptr); }

struct Rings {
    uint32_t head{};
    uint32_t sqTail{};
    uint32_t cqTail{};
    uint64_t sqDb{};
    uint64_t cqDb{};
    std::array<std::array<uint32_t, 16>, 4> sq{};
    uint32_t cq[4][8]{};
};

// Capture the order of observable effects, including the final publication.
struct PollAccess {
    std::vector<uint64_t> writes;
    uint32_t Load32(uint64_t addr) { return *reinterpret_cast<const uint32_t*>(addr); }
    uint64_t Load64(uint64_t addr) { return *reinterpret_cast<const uint64_t*>(addr); }
    void Store32(uint64_t addr, uint32_t value)
    {
        writes.push_back(addr);
        *reinterpret_cast<uint32_t*>(addr) = value;
    }
    void Store64(uint64_t addr, uint64_t value)
    {
        writes.push_back(addr);
        *reinterpret_cast<uint64_t*>(addr) = value;
    }
    void RingCq(uint64_t addr, uint64_t value) { Store64(addr, value); }
};

class RdmaExternal : public testing::Test {
protected:
    rdma::RdmaInfo info{};
    die::Queue queues[4]{};
    rdma::RdmaMemInfo memory[3]{};
    alignas(64) uint8_t local[64]{};
    alignas(64) uint8_t remote[64]{};
    alignas(64) uint8_t scratch[256]{};
    alignas(64) uint64_t pages[4][die::kOperandPageBytes / 8]{};
    Rings rings[2]{};
    Rings& q = rings[0];
    PollAccess poller;
    AsyncSession session{};

    void SetUp() override
    {
        info.magic = rdma::kRdmaWorkspaceMagic;
        info.version = rdma::kInDieExternalWorkspaceVersion;
        info.backend = RdmaBackend::IN_DIE;
        info.rankCount = 2;
        info.qpNum = 2;
        info.sqPtr = info.scqPtr = Address(queues);
        info.memPtr = Address(memory);
        memory[0] = {sizeof(local), Address(local), 1, 1};
        memory[1] = {sizeof(remote), Address(remote), 2, 2};
        memory[2] = {sizeof(pages), Address(pages), 3, 0};
        for (uint32_t i = 0; i < 2; ++i) {
            auto& r = rings[i];
            queues[2 + i].sq = {Address(r.sq.data()), Address(&r.sqDb), Address(&r.head), Address(&r.sqTail), 5, 4, 64};
            queues[2 + i].cq = {Address(r.cq), Address(&r.cqDb), 0, Address(&r.cqTail), 7, 4, 32};
        }
        die::cqBegin = Address(q.cq);
        die::cqEnd = die::cqBegin + sizeof(q.cq);
        die::cqReads = 0;
        ASSERT_TRUE(Bind(0));
    }

    bool Bind(uint32_t qp)
    {
        return rdma::BuildSession(reinterpret_cast<uint8_t*>(&info), 0, {scratch, sizeof(scratch)}, 0, session, qp);
    }

    AsyncEvent Put() { return {rdma::Write(session, remote, local, sizeof(local), 1), DmaEngine::RDMA}; }
    AsyncEvent Get() { return {rdma::Read(session, local, remote, sizeof(local), 1), DmaEngine::RDMA}; }
    uint32_t Poll(AsyncEvent event) { return die::PollExternalCompletion(info, event.handle, poller); }
    uint32_t Wait(AsyncEvent event) { return rdma::WaitEventStatus(event.handle, session); }
};

TEST_F(RdmaExternal, PausedFullQueueAndRetry)
{
    const auto first = Put();
    const auto second = Get();
    const auto third = Put();
    ASSERT_EQ(first.handle, (2ULL << 32) | 1);
    ASSERT_EQ(second.handle, (2ULL << 32) | 2);
    ASSERT_EQ(third.handle, (2ULL << 32) | 3);
    EXPECT_EQ(q.sq[0][0] & 31U, die::kWrite);
    EXPECT_EQ(q.sq[1][0] & 31U, die::kRead);
    const auto original = q.sq;
    const auto db = q.sqDb;
    q.cq[0][0] = 0x80;
    const auto busy = Get();
    EXPECT_EQ(rdma::GetSubmitStatus(busy), rdma::kRdmaQueueBusy);
    AsyncCompletionRecord record{};
    EXPECT_FALSE(rdma::GetRdmaCompletionRecord(busy.handle, session, record));
    EXPECT_EQ(Wait(busy), rdma::kRdmaQueueBusy);
    EXPECT_FALSE(rdma::TestEvent(first.handle, session));
    EXPECT_EQ(Wait(first), die::kTimeout);
    EXPECT_EQ(q.cqDb, 0);
    EXPECT_EQ(q.cqTail, 0);
    EXPECT_EQ(q.sqTail, 0);
    EXPECT_EQ(die::cqReads, 0);
    EXPECT_EQ(q.head, 3);
    EXPECT_EQ(q.sq, original);
    EXPECT_EQ(q.sqDb, db);

    EXPECT_EQ(Poll(third), rdma::kRdmaPending);
    EXPECT_EQ(
        poller.writes,
        (std::vector<uint64_t>{Address(&q.cqDb), Address(&q.cqTail), Address(&q.sqTail), Address(pages[2])}));
    EXPECT_EQ(q.cqDb, 0x0100000103000007ULL);
    EXPECT_EQ(q.sqTail, 1);
    EXPECT_EQ(q.cqTail, 1);
    EXPECT_EQ(Wait(first), 0);
    EXPECT_FALSE(rdma::TestEvent(second.handle, session));
    const auto fourth = Get();
    EXPECT_EQ(fourth.handle, (2ULL << 32) | 4);
    EXPECT_EQ(q.head, 4);
    EXPECT_EQ(q.sq[1], original[1]);
    EXPECT_EQ(q.sq[2], original[2]);
    EXPECT_EQ(Poll(first), 0);
    EXPECT_EQ(poller.writes.size(), 4);
    EXPECT_EQ(die::cqReads, 0);
}

TEST_F(RdmaExternal, ShorterRingAndPartialTailUpdatesDoNotGrantCredit)
{
    for (bool shortSq : {true, false}) {
        q = {};
        queues[2].sq.depth = shortSq ? 2 : 4;
        queues[2].cq.depth = shortSq ? 4 : 2;
        const auto event = Get();
        ASSERT_EQ(rdma::GetSubmitStatus(event), 0);
        q.cqTail = 1;
        EXPECT_EQ(rdma::GetSubmitStatus(Put()), rdma::kRdmaQueueBusy);
        q.sqTail = 1;
        EXPECT_EQ(rdma::GetSubmitStatus(Put()), rdma::kRdmaQueueBusy);
        EXPECT_FALSE(rdma::TestEvent(event.handle, session));
        EXPECT_EQ(q.head, 1);
    }
}

TEST_F(RdmaExternal, ProducerContentionAndIndexExhaustion)
{
    const uint32_t leaf = die::CoreLeaf();
    auto& gate = queues[2].gates[(leaf >> 1) - 1];
    gate.interested[1 - (leaf & 1U)] = 1;
    EXPECT_EQ(rdma::GetSubmitStatus(Get()), rdma::kRdmaQueueBusy);
    EXPECT_EQ(gate.interested[leaf & 1U], 0);
    EXPECT_EQ(q.head, 0);
    gate.interested[1 - (leaf & 1U)] = 0;
    q.head = UINT32_MAX - 1;
    pages[2][0] = q.head;
    ASSERT_EQ(Put().handle, (2ULL << 32) | UINT32_MAX);
    EXPECT_EQ(rdma::GetSubmitStatus(Get()), die::kIndexExhausted);
    EXPECT_EQ(q.head, UINT32_MAX);
    EXPECT_EQ(die::cqReads, 0);
}

TEST_F(RdmaExternal, BoundedPollResumesAtPublishedHead)
{
    std::array<std::array<uint32_t, 8>, 64> cq{};
    queues[2].cq.buffer = Address(cq.data());
    queues[2].cq.depth = queues[2].sq.depth = cq.size();
    q.head = die::kPollBatch + 1;
    for (auto& entry : cq) {
        entry[0] = 0x80;
    }
    const AsyncEvent last{(2ULL << 32) | q.head, DmaEngine::RDMA};
    EXPECT_EQ(Poll(last), rdma::kRdmaPending);
    EXPECT_EQ(q.cqTail, die::kPollBatch);
    EXPECT_FALSE(rdma::TestEvent(last.handle, session));
    cq[0][0] = 0x780; // Retired slots must never be read a second time.
    EXPECT_EQ(Poll(last), 0);
    EXPECT_EQ(Wait(last), 0);
    EXPECT_EQ(q.cqTail, q.head);
}

TEST_F(RdmaExternal, WrapAndIndependentQps)
{
    const auto first = Get();
    ASSERT_TRUE(Bind(1));
    const auto other = Put();
    ASSERT_EQ(other.handle, (3ULL << 32) | 1);
    rings[1].cq[0][0] = 0x80;
    ASSERT_EQ(Poll(other), 0);
    EXPECT_EQ(Wait(other), 0);
    EXPECT_FALSE(rdma::TestEvent(first.handle, session));
    ASSERT_TRUE(Bind(0));
    for (uint32_t i = 0; i < 16; ++i) {
        const auto event = i == 0 ? first : (i & 1 ? Put() : Get());
        ASSERT_EQ(event.handle, (2ULL << 32) | (i + 1));
        ASSERT_EQ(Poll(event), rdma::kRdmaPending);
        q.cq[i % 4][0] = (i & 4) ? 0 : 0x80;
        ASSERT_EQ(Poll(event), 0);
        EXPECT_EQ(Wait(event), 0);
        EXPECT_EQ(Wait(first), 0);
    }
    EXPECT_EQ(die::cqReads, 0);
    EXPECT_EQ(q.cqTail, 16);
    EXPECT_EQ(rings[1].cqTail, 1);
}

TEST_F(RdmaExternal, ErrorStopsAtFirstFailedCqe)
{
    const auto first = Put();
    const auto failed = Get();
    const auto later = Put();
    q.cq[0][0] = q.cq[2][0] = 0x80;
    q.cq[1][0] = 0x780;
    ASSERT_EQ(Poll(later), 7);
    EXPECT_EQ(q.cqTail, 1);
    EXPECT_EQ(q.sqTail, 1);
    EXPECT_EQ(pages[2][0], (7ULL << 32) | 1);
    EXPECT_EQ(queues[2].error, 0);
    EXPECT_TRUE(rdma::TestEvent(failed.handle, session));
    EXPECT_EQ(Wait(failed), 7);
    EXPECT_EQ(Wait(later), 7);
    EXPECT_EQ(Wait(first), 0);
    EXPECT_EQ(Poll(first), 0);
    EXPECT_EQ(Poll(failed), 7);
    EXPECT_EQ(rdma::GetSubmitStatus(Get()), 7);
    EXPECT_EQ(q.head, 3);
    EXPECT_EQ(poller.writes.size(), 4);
    EXPECT_EQ(die::cqReads, 0);
}

TEST_F(RdmaExternal, ErrorBeforeAnySuccessDoesNotRing)
{
    const auto event = Get();
    q.cq[0][0] = 0x180;
    EXPECT_EQ(Poll(event), 1);
    EXPECT_EQ(Wait(event), 1);
    EXPECT_EQ(poller.writes, (std::vector<uint64_t>{Address(pages[2])}));
    EXPECT_EQ(q.cqDb, 0);
}

TEST_F(RdmaExternal, RejectInvalidTargetsAndNotify)
{
    EXPECT_EQ(Poll(Put()), rdma::kRdmaPending);
    for (uint64_t handle : std::array<uint64_t, 5>{0, 2ULL << 32, (2ULL << 32) | 2, (4ULL << 32) | 1, UINT64_MAX}) {
        EXPECT_EQ(die::PollExternalCompletion(info, handle, poller), rdma::kRdmaInvalidWorkspaceError);
    }
    const auto notify = rdma::WriteNotify(session, remote, local, 32, reinterpret_cast<int32_t*>(remote + 32), 1, 1);
    EXPECT_EQ(rdma::WaitEventStatus(notify, session), rdma::kRdmaUnsupportedOperationError);
    EXPECT_EQ(q.head, 1);
    EXPECT_TRUE(poller.writes.empty());
    memory[2].size = 0;
    EXPECT_EQ(rdma::GetSubmitStatus(Put()), rdma::kRdmaInvalidWorkspaceError);
}

TEST_F(RdmaExternal, CompletionRecordRequiresTargetAndCq)
{
    const auto event = Put();
    AsyncCompletionRecord record{};
    ASSERT_TRUE(rdma::GetRdmaCompletionRecord(event.handle, session, record));
    EXPECT_EQ(Address(record.addr), Address(q.cq[0]));
    EXPECT_FALSE(rdma::GetRdmaCompletionRecord(rdma::EncodeHandle(2, 0), session, record));

    auto& cq = queues[2].cq;
    cq.buffer = 0;
    EXPECT_FALSE(rdma::GetRdmaCompletionRecord(event.handle, session, record));
    cq.buffer = Address(q.cq);
    cq.depth = 0;
    EXPECT_FALSE(rdma::GetRdmaCompletionRecord(event.handle, session, record));
}

TEST_F(RdmaExternal, RejectMismatchedWorkspace)
{
    const auto event = Put();
    info.reserved = die::kHasNotifyOperands;
    EXPECT_FALSE(Bind(0));
    EXPECT_EQ(Poll(event), rdma::kRdmaInvalidWorkspaceError);
    info.reserved = 0;
    info.backend = RdmaBackend::HNS_1825;
    EXPECT_FALSE(rdma::IsWorkspaceHeaderValid(&info));
    EXPECT_EQ(Poll(event), rdma::kRdmaInvalidWorkspaceError);
    info.backend = RdmaBackend::IN_DIE;
    ++info.version;
    EXPECT_FALSE(Bind(0));
    EXPECT_EQ(Poll(event), rdma::kRdmaInvalidWorkspaceError);
    EXPECT_TRUE(poller.writes.empty());
}

TEST_F(RdmaExternal, SelfPollingWorkspaceStillConsumes)
{
    info.version = rdma::kRdmaWorkspaceVersion;
    info.reserved = die::kHasNotifyOperands;
    ASSERT_TRUE(Bind(0));
    const auto event = Put();
    q.cq[0][0] = 0x80;
    EXPECT_EQ(Poll(event), rdma::kRdmaInvalidWorkspaceError);
    EXPECT_TRUE(rdma::TestEvent(event.handle, session));
    EXPECT_EQ(Wait(event), 0);
    EXPECT_EQ(q.cqTail, 1);
    EXPECT_EQ(q.sqTail, 1);
    EXPECT_EQ(die::cqReads, 1);
    EXPECT_TRUE(poller.writes.empty());
}

} // namespace
