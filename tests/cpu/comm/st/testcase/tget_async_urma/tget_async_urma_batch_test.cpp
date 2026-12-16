/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include <pto/pto-inst.hpp>
#include <pto/comm/async/urma/urma_contiguous_submit.hpp>
#include <pto/comm/async/urma/urma_gather_async.hpp>
#include <pto/comm/async/urma/urma_gather_protocol.hpp>

#include "../urma_context.hpp"

namespace {

using pto::comm::AsyncSession;
using pto::comm::AsyncSubmitMode;
using pto::comm::DmaEngine;
namespace urma = pto::comm::urma;
namespace ud = pto::comm::urma::detail;

constexpr uint32_t kBatchIterations = 65U; // One more batch than the former 64-slot completion pool.

uint32_t QueueHead(const AsyncSession& session, uint32_t peer, uint32_t slot)
{
    const auto* wq = ud::GetWqContextAt(session, peer, session.qpIdxBase + slot);
    return *reinterpret_cast<const uint32_t*>(wq->headAddr);
}

// Model completion of the posted SQEs. These tests check doorbell and Event
// boundaries without copying the payload of the large READ.
void CompleteQueue(const AsyncSession& session, uint32_t peer, uint32_t slot)
{
    const uint32_t jetty = session.qpIdxBase + slot;
    auto* wq = ud::GetWqContextAt(session, peer, jetty);
    auto* cq = ud::GetCqContextAt(session, peer, jetty);
    ud::PublishCqAndWqTails(QueueHead(session, peer, slot), wq->submittedWqeCount, cq, wq);
}

class UrmaGatherBatchTest : public testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_TRUE(
            workspace.Init(0U, peers.size(), peers[0], buffers[0].size(), peers, urma::UrmaLayout::PER_PEER, 1U, 2U));
        ASSERT_TRUE(pto::comm::BuildAsyncSession<DmaEngine::URMA>(
            static_cast<uint8_t*>(workspace.GetWorkspaceAddr()), session));
    }

    std::array<std::array<uint8_t, 64>, 3> buffers{};
    std::vector<uint8_t*> peers{buffers[0].data(), buffers[1].data(), buffers[2].data()};
    UrmaWorkspaceManager workspace;
    AsyncSession session;
};

TEST_F(UrmaGatherBatchTest, PublicGatherNoCqePrefixCompletesWithEmptyFinal)
{
    constexpr uint32_t peer = 1U;
    buffers[0][1] = 17U;
    buffers[0][3] = 23U;
    const pto::comm::GatherSegment segments[] = {{peers[0] + 3U, 1U}, {peers[0] + 1U, 1U}};
    session.submitMode = AsyncSubmitMode::DEFER;
    session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::NoCqe;

    const auto staged = pto::comm::TPUT_ASYNC(peers[peer], segments, 2U, session, peer);
    ASSERT_TRUE(staged.valid());
    EXPECT_FALSE(staged.Test(session));
    EXPECT_FALSE(staged.Wait(session));
    EXPECT_EQ(staged.CompletionRecordCount(session), pto::comm::kCompletionRecordCountError);
    EXPECT_EQ(buffers[peer][0], 0U);
    EXPECT_EQ(buffers[peer][1], 0U);

    session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
    session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
    const auto submitted = pto::comm::TPUT_ASYNC(nullptr, nullptr, 0U, session, peer);
    ASSERT_TRUE(submitted.valid());
    EXPECT_EQ(submitted.CompletionRecordCount(session), 1U);
    EXPECT_NE(submitted.CompletionRecordAt(session, 0U).addr, nullptr);
    // FIFO execution alone would pass the payload checks even without the fence bit.
    for (uint32_t slot = 0U; slot < session.cfg.urma.qpCount; ++slot) {
        const uint32_t head = QueueHead(session, peer, slot);
        if (head == 0U) {
            continue;
        }
        const auto* wq = ud::GetWqContextAt(session, peer, session.qpIdxBase + slot);
        const auto* finalSqe = reinterpret_cast<const urma::UrmaSqeCtx*>(
            wq->bufAddr + (static_cast<uint64_t>((head - 1U) % wq->depth) << wq->wqeShiftSize));
        EXPECT_EQ(finalSqe->opcode, static_cast<uint32_t>(urma::UrmaOpcode::NOP));
        EXPECT_NE(finalSqe->flag & ud::kUrmaSqeFlagFence, 0U);
    }
    ASSERT_TRUE(submitted.Wait(session));
    EXPECT_EQ(buffers[peer][0], 23U);
    EXPECT_EQ(buffers[peer][1], 17U);
    EXPECT_FALSE(staged.Test(session));
}

TEST_F(UrmaGatherBatchTest, BatchSizeCountsOperationsAcrossThePeersJetties)
{
    session.submitMode = AsyncSubmitMode::DEFER;
    session.batchSize = 2U;
    ASSERT_TRUE(ud::SubmitUrmaContiguousRead(peers[0], peers[2], 1U, 2U, session).valid());
    ASSERT_TRUE(ud::SubmitUrmaContiguousRead(peers[0] + 1U, peers[1], 1U, 1U, session).valid());
    EXPECT_EQ(QueueHead(session, 1U, 1U), 0U);

    const auto submitted = ud::SubmitUrmaContiguousRead(peers[0] + 2U, peers[1] + 1U, 1U, 1U, session);
    ASSERT_TRUE(submitted.valid());
    EXPECT_EQ(QueueHead(session, 1U, 0U), 1U);
    EXPECT_EQ(QueueHead(session, 1U, 1U), 1U);
    EXPECT_EQ(QueueHead(session, 2U, 0U), 0U);
    EXPECT_EQ(QueueHead(session, 2U, 1U), 0U);

    CompleteQueue(session, 1U, 0U);
    EXPECT_FALSE(submitted.Test(session));
    CompleteQueue(session, 1U, 1U);
    EXPECT_TRUE(submitted.Wait(session));
}

TEST_F(UrmaGatherBatchTest, ContiguousGetReadsIntoLocalGmOutsideRegisteredMr)
{
    const std::array<uint8_t, 4> expected{17U, 23U, 31U, 41U};
    std::copy(expected.begin(), expected.end(), peers[1]);
    std::array<uint8_t, 4> local{};
    const auto event = ud::SubmitUrmaContiguousRead(local.data(), peers[1], local.size(), 1U, session);
    ASSERT_TRUE(event.valid());
    const uint32_t jetty = session.qpIdxBase;
    ASSERT_TRUE(ud::CpuSimUrmaDrainNIC(
        session, 1U, jetty, ud::GetWqContextAt(session, 1U, jetty), ud::GetCqContextAt(session, 1U, jetty),
        QueueHead(session, 1U, 0U), false));
    ASSERT_TRUE(event.Test(session));
    EXPECT_EQ(local, expected);
}

TEST_F(UrmaGatherBatchTest, ImmediateGatherPutFlushesBothJettiesForItsPeer)
{
    buffers[0][0] = 17U;
    buffers[0][1] = 23U;
    const pto::comm::GatherSegment first{peers[0], 1U};
    const pto::comm::GatherSegment second{peers[0] + 1U, 1U};
    session.submitMode = AsyncSubmitMode::DEFER;
    ASSERT_TRUE(ud::SubmitUrmaGatherPut(peers[1], &first, 1U, 1U, session).valid());
    EXPECT_EQ(QueueHead(session, 1U, 0U), 0U);

    session.submitMode = AsyncSubmitMode::IMMEDIATE;
    const auto submitted = ud::SubmitUrmaGatherPut(peers[1] + 1U, &second, 1U, 1U, session);
    ASSERT_TRUE(submitted.valid());
    ASSERT_EQ(QueueHead(session, 1U, 0U), 1U);
    ASSERT_EQ(QueueHead(session, 1U, 1U), 1U);

    for (uint32_t slot : {1U, 0U}) {
        const uint32_t jetty = session.qpIdxBase + slot;
        ASSERT_TRUE(ud::CpuSimUrmaDrainNIC(
            session, 1U, jetty, ud::GetWqContextAt(session, 1U, jetty), ud::GetCqContextAt(session, 1U, jetty),
            QueueHead(session, 1U, slot), false));
        EXPECT_EQ(submitted.Test(session), slot == 0U);
    }
    EXPECT_TRUE(submitted.Wait(session));
    EXPECT_EQ(buffers[1][0], 17U);
    EXPECT_EQ(buffers[1][1], 23U);
}

TEST_F(UrmaGatherBatchTest, DeferredFinalKeepsBothReadsStagedUntilSubmit)
{
    session.submitMode = AsyncSubmitMode::DEFER;
    session.batchSize = 10U;
    session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
    const auto first = ud::SubmitUrmaContiguousRead(peers[0], peers[1], 1U, 1U, session);
    const auto second = ud::SubmitUrmaContiguousRead(peers[0] + 1U, peers[1] + 1U, 1U, 1U, session);
    ASSERT_TRUE(first.valid() && second.valid());
    EXPECT_EQ(QueueHead(session, 1U, 0U), 0U);
    EXPECT_EQ(QueueHead(session, 1U, 1U), 0U);

    session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
    const auto submitted = ud::SubmitUrmaContiguousRead(peers[0], peers[1], 0U, 1U, session);
    ASSERT_TRUE(submitted.valid());
    EXPECT_EQ(submitted.CompletionRecordCount(session), 2U);
    EXPECT_EQ(QueueHead(session, 1U, 0U), 1U);
    EXPECT_EQ(QueueHead(session, 1U, 1U), 1U);
    CompleteQueue(session, 1U, 0U);
    EXPECT_FALSE(submitted.Test(session));
    CompleteQueue(session, 1U, 1U);
    EXPECT_TRUE(submitted.Wait(session));
    EXPECT_TRUE(first.Wait(session));
    EXPECT_TRUE(second.Wait(session));
}

TEST_F(UrmaGatherBatchTest, GatherPutRetainsDeferredEventsWithoutCompletionSlots)
{
    std::array<pto::comm::GatherSegment, 2U * urma::kUrmaMaxSgesPerSqe + 1U> segments{};
    for (size_t index = 0U; index < segments.size(); ++index) {
        segments[index] = {peers[0] + index, 1U};
    }
    for (uint32_t batch = 0U; batch < kBatchIterations; ++batch) {
        session.submitMode = AsyncSubmitMode::DEFER;
        const auto staged = ud::SubmitUrmaGatherPut(peers[1], segments.data(), segments.size(), 1U, session);
        ASSERT_TRUE(staged.valid()) << batch;
        ASSERT_EQ(staged.CompletionRecordCount(session), 3U);
        for (uint32_t record = 0U; record < 3U; ++record) {
            EXPECT_NE(staged.CompletionRecordAt(session, record).addr, nullptr);
        }

        session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
        const auto submitted = ud::SubmitUrmaGatherPut(peers[1] + segments.size(), segments.data(), 1U, 1U, session);
        ASSERT_TRUE(submitted.valid()) << batch;
        CompleteQueue(session, 1U, 0U);
        CompleteQueue(session, 1U, 1U);
        ASSERT_TRUE(submitted.Wait(session));
        if (batch == 0U) {
            EXPECT_TRUE(staged.Wait(session));
        }
    }
}

TEST_F(UrmaGatherBatchTest, GetForAnotherPeerLeavesTensorPutStaged)
{
    buffers[0][0] = 17U;
    buffers[0][1] = 23U;
    buffers[2][0] = 41U;
    session.submitMode = AsyncSubmitMode::DEFER;
    const auto firstPut = ud::StageUrmaContiguous(peers[1], peers[0], 1U, session, 1U);
    ASSERT_TRUE(firstPut.valid());

    pto::comm::AsyncEvent flushed;
    ASSERT_TRUE(ud::PrepareUrmaBatchHandoff<true>(session, 2U, &flushed));
    const auto read = ud::SubmitUrmaContiguousRead(peers[0] + 2U, peers[2], 1U, 2U, session);
    ASSERT_TRUE(read.valid() && !read.postFailed);
    EXPECT_EQ(QueueHead(session, 1U, 0U), 0U);
    EXPECT_EQ(session.rt.urma.batchStagedWqeCount, 1U);

    const auto secondPut = ud::StageUrmaContiguous(peers[1] + 1U, peers[0] + 1U, 1U, session, 1U);
    ASSERT_TRUE(secondPut.valid());
    const auto submittedPut = ud::FinishUrmaAsyncPutBatch(session, 1U);
    ASSERT_TRUE(submittedPut.valid());
    // The intervening GET advances the session sequence. It must not change the PUT routing.
    for (uint32_t slot = 0U; slot < 2U; ++slot) {
        ASSERT_EQ(QueueHead(session, 1U, slot), 1U);
        EXPECT_EQ(QueueHead(session, 2U, slot), 0U);
        const uint32_t jetty = session.qpIdxBase + slot;
        ASSERT_TRUE(ud::CpuSimUrmaDrainNIC(
            session, 1U, jetty, ud::GetWqContextAt(session, 1U, jetty), ud::GetCqContextAt(session, 1U, jetty),
            QueueHead(session, 1U, slot), false));
    }
    ASSERT_TRUE(submittedPut.Wait(session));
    EXPECT_EQ(buffers[1][0], 17U);
    EXPECT_EQ(buffers[1][1], 23U);

    session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
    ASSERT_TRUE(ud::PrepareUrmaBatchHandoff<true>(session, 2U, &flushed));
    const auto submittedGet = ud::SubmitUrmaContiguousRead(peers[0] + 3U, peers[2], 1U, 2U, session);
    ASSERT_TRUE(submittedGet.valid() && !submittedGet.postFailed);
    ASSERT_EQ(QueueHead(session, 2U, 1U), 2U);
    const uint32_t jetty = session.qpIdxBase + 1U;
    ASSERT_TRUE(ud::CpuSimUrmaDrainNIC(
        session, 2U, jetty, ud::GetWqContextAt(session, 2U, jetty), ud::GetCqContextAt(session, 2U, jetty),
        QueueHead(session, 2U, 1U), false));
    ASSERT_TRUE(submittedGet.Wait(session));
    EXPECT_EQ(buffers[0][2], 41U);
    EXPECT_EQ(buffers[0][3], 41U);
}

TEST(UrmaGatherBatchTestStandalone, GetForAnotherPeerPublishesTensorPutOnSharedJetty)
{
    std::array<std::array<uint8_t, 64>, 3> buffers{};
    const std::vector<uint8_t*> peers{buffers[0].data(), buffers[1].data(), buffers[2].data()};
    UrmaWorkspaceManager workspace;
    ASSERT_TRUE(
        workspace.Init(0U, peers.size(), peers[0], buffers[0].size(), peers, urma::UrmaLayout::SHARED_POOL, 1U, 1U));
    AsyncSession session;
    ASSERT_TRUE(
        pto::comm::BuildAsyncSession<DmaEngine::URMA>(static_cast<uint8_t*>(workspace.GetWorkspaceAddr()), session));
    buffers[0][0] = 19U;
    buffers[2][0] = 47U;
    session.submitMode = AsyncSubmitMode::DEFER;
    const auto write = ud::StageUrmaContiguous(peers[1], peers[0], 1U, session, 1U);
    ASSERT_TRUE(write.valid());
    EXPECT_EQ(QueueHead(session, 1U, 0U), 0U);

    pto::comm::AsyncEvent flushed;
    ASSERT_TRUE(ud::PrepareUrmaBatchHandoff<true>(session, 2U, &flushed));
    ASSERT_EQ(QueueHead(session, 1U, 0U), 1U);
    EXPECT_EQ(session.rt.urma.batchStagedWqeCount, 0U);

    session.submitMode = AsyncSubmitMode::IMMEDIATE;
    const auto read = ud::SubmitUrmaContiguousRead(peers[0] + 1U, peers[2], 1U, 2U, session);
    ASSERT_TRUE(read.valid() && !read.postFailed);
    ASSERT_EQ(QueueHead(session, 2U, 0U), 2U);
    const uint32_t jetty = session.qpIdxBase;
    ASSERT_TRUE(ud::CpuSimUrmaDrainNIC(
        session, 2U, jetty, ud::GetWqContextAt(session, 2U, jetty), ud::GetCqContextAt(session, 2U, jetty),
        QueueHead(session, 2U, 0U), false));
    ASSERT_TRUE(read.Wait(session));
    EXPECT_EQ(buffers[1][0], 19U);
    EXPECT_EQ(buffers[0][1], 47U);
}

void CheckNotifyWithStagedPut(urma::UrmaLayout layout, uint32_t notifyPeer)
{
    constexpr uint32_t putPeer = 1U;
    constexpr int32_t signalValue = 71;
    std::array<std::array<int32_t, 4>, 3> buffers{};
    const std::vector<uint8_t*> peers{
        reinterpret_cast<uint8_t*>(buffers[0].data()), reinterpret_cast<uint8_t*>(buffers[1].data()),
        reinterpret_cast<uint8_t*>(buffers[2].data())};
    UrmaWorkspaceManager workspace;
    ASSERT_TRUE(workspace.Init(0U, peers.size(), peers[0], sizeof(buffers[0]), peers, layout, 1U, 1U));
    AsyncSession session;
    ASSERT_TRUE(
        pto::comm::BuildAsyncSession<DmaEngine::URMA>(static_cast<uint8_t*>(workspace.GetWorkspaceAddr()), session));
    buffers[0][0] = 17;
    buffers[0][1] = 23;
    session.submitMode = AsyncSubmitMode::DEFER;
    const auto staged = ud::StageUrmaContiguous(peers[putPeer], peers[0], sizeof(int32_t), session, putPeer);
    ASSERT_TRUE(staged.valid());
    EXPECT_EQ(QueueHead(session, putPeer, 0U), 0U);

    using Word = pto::GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>>;
    Word dst(buffers[notifyPeer].data() + 2);
    Word src(buffers[0].data() + 1);
    Word signal(buffers[notifyPeer].data() + 3);
    const auto event = pto::comm::TPUT_ASYNC_NOTIFY<DmaEngine::URMA>(
        dst, src, signal, signalValue, pto::comm::NotifyOp::Set, session, notifyPeer);
    ASSERT_TRUE(event.valid());
    ASSERT_TRUE(event.Test(session));
    EXPECT_EQ(buffers[notifyPeer][2], 23);
    EXPECT_EQ(buffers[notifyPeer][3], signalValue);

    if (layout == urma::UrmaLayout::SHARED_POOL || notifyPeer == putPeer) {
        EXPECT_EQ(QueueHead(session, putPeer, 0U), 3U);
        EXPECT_EQ(session.rt.urma.batchStagedWqeCount, 0U);
    } else {
        EXPECT_EQ(QueueHead(session, notifyPeer, 0U), 2U);
        EXPECT_EQ(QueueHead(session, putPeer, 0U), 0U);
        EXPECT_EQ(buffers[putPeer][0], 0);
        EXPECT_EQ(session.rt.urma.batchStagedWqeCount, 1U);
        ASSERT_TRUE(ud::FinishUrmaAsyncPutBatch(session, putPeer).valid());
        const uint32_t jetty = session.qpIdxBase;
        ASSERT_TRUE(ud::CpuSimUrmaDrainNIC(
            session, putPeer, jetty, ud::GetWqContextAt(session, putPeer, jetty),
            ud::GetCqContextAt(session, putPeer, jetty), QueueHead(session, putPeer, 0U)));
    }
    EXPECT_TRUE(staged.Test(session));
    EXPECT_EQ(buffers[putPeer][0], 17);
}

TEST(UrmaGatherBatchTestStandalone, NotifyForAnotherPeerLeavesTensorPutStaged)
{
    CheckNotifyWithStagedPut(urma::UrmaLayout::PER_PEER, 2U);
}

TEST(UrmaGatherBatchTestStandalone, NotifyForSamePeerPublishesTensorPut)
{
    CheckNotifyWithStagedPut(urma::UrmaLayout::PER_PEER, 1U);
}

TEST(UrmaGatherBatchTestStandalone, NotifyForAnotherPeerPublishesTensorPutOnSharedJetty)
{
    CheckNotifyWithStagedPut(urma::UrmaLayout::SHARED_POOL, 2U);
}

TEST(UrmaGatherBatchTestStandalone, SharedBatchEventCoversReadsFromDifferentPeers)
{
    std::array<std::array<uint8_t, 64>, 3> buffers{};
    buffers[1][0] = 11U;
    buffers[2][0] = 29U;
    const std::vector<uint8_t*> peers{buffers[0].data(), buffers[1].data(), buffers[2].data()};
    UrmaWorkspaceManager workspace;
    ASSERT_TRUE(
        workspace.Init(0U, peers.size(), peers[0], buffers[0].size(), peers, urma::UrmaLayout::SHARED_POOL, 1U, 2U));
    AsyncSession session;
    ASSERT_TRUE(
        pto::comm::BuildAsyncSession<DmaEngine::URMA>(static_cast<uint8_t*>(workspace.GetWorkspaceAddr()), session));

    session.submitMode = AsyncSubmitMode::DEFER;
    ASSERT_TRUE(ud::SubmitUrmaContiguousRead(peers[0], peers[1], 1U, 1U, session).valid());
    EXPECT_EQ(QueueHead(session, 1U, 0U), 0U);
    session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
    session.cfg.urma.cqePolicy = urma::UrmaCqePolicy::Final;
    const auto submitted = ud::SubmitUrmaContiguousRead(peers[0] + 1U, peers[2], 1U, 2U, session);
    ASSERT_TRUE(submitted.valid());
    EXPECT_EQ(submitted.CompletionRecordCount(session), 2U);
    ASSERT_EQ(QueueHead(session, 1U, 0U), 1U);
    ASSERT_EQ(QueueHead(session, 2U, 1U), 1U);

    for (uint32_t slot : {1U, 0U}) {
        const uint32_t peer = slot + 1U;
        const uint32_t jetty = session.qpIdxBase + slot;
        ASSERT_TRUE(ud::CpuSimUrmaDrainNIC(
            session, peer, jetty, ud::GetWqContextAt(session, peer, jetty), ud::GetCqContextAt(session, peer, jetty),
            QueueHead(session, peer, slot), false));
        EXPECT_EQ(submitted.Test(session), slot == 0U);
    }
    EXPECT_TRUE(submitted.Wait(session));
    EXPECT_EQ(buffers[0][0], 11U);
    EXPECT_EQ(buffers[0][1], 29U);
}

TEST(UrmaGatherBatchTestStandalone, LargeDeferredGetsReleaseNoCompletionSlots)
{
    constexpr auto size = static_cast<size_t>(urma::kUrmaMaxWqeTransferBytes + 1U);
    const auto allocate = [] {
        return std::unique_ptr<uint8_t, decltype(&std::free)>(static_cast<uint8_t*>(std::calloc(size, 1U)), &std::free);
    };
    const auto local = allocate();
    const auto remote = allocate();
    ASSERT_NE(local, nullptr);
    ASSERT_NE(remote, nullptr);

    const std::vector<uint8_t*> peers{local.get(), remote.get()};
    UrmaWorkspaceManager workspace;
    ASSERT_TRUE(workspace.Init(0U, peers.size(), local.get(), size, peers, urma::UrmaLayout::PER_PEER, 1U, 2U));
    AsyncSession session;
    ASSERT_TRUE(
        pto::comm::BuildAsyncSession<DmaEngine::URMA>(static_cast<uint8_t*>(workspace.GetWorkspaceAddr()), session));
    for (uint32_t batch = 0U; batch < kBatchIterations; ++batch) {
        session.submitMode = AsyncSubmitMode::DEFER;
        const auto staged = ud::SubmitUrmaContiguousRead(local.get(), remote.get(), size, 1U, session);
        ASSERT_TRUE(staged.valid()) << batch;
        ASSERT_EQ(staged.CompletionRecordCount(session), 2U);

        session.submitMode = AsyncSubmitMode::DEFER_AND_SUBMIT;
        const auto submitted = ud::SubmitUrmaContiguousRead(local.get(), remote.get(), 1U, 1U, session);
        ASSERT_TRUE(submitted.valid()) << batch;
        CompleteQueue(session, 1U, 0U);
        CompleteQueue(session, 1U, 1U);
        ASSERT_TRUE(submitted.Wait(session));
        if (batch == 0U) {
            EXPECT_TRUE(staged.Wait(session));
        }
    }
}

TEST(UrmaGatherBatchTestStandalone, LargeGatherSegmentKeepsOrderAndBatchesAsOneCall)
{
    constexpr uint32_t limit = static_cast<uint32_t>(urma::kUrmaMaxWqeTransferBytes);
    constexpr uint32_t size = limit + 4U;
    const auto allocate = [] {
        return std::unique_ptr<uint8_t, decltype(&std::free)>(static_cast<uint8_t*>(std::calloc(size, 1U)), &std::free);
    };
    const auto local = allocate();
    const auto remote = allocate();
    const auto registered = allocate();
    ASSERT_NE(local, nullptr);
    ASSERT_NE(remote, nullptr);
    ASSERT_NE(registered, nullptr);

    const std::vector<uint8_t*> peers{registered.get(), remote.get()};
    UrmaWorkspaceManager workspace;
    ASSERT_TRUE(workspace.Init(0U, peers.size(), registered.get(), size, peers, urma::UrmaLayout::PER_PEER, 1U, 2U));
    AsyncSession session;
    ASSERT_TRUE(
        pto::comm::BuildAsyncSession<DmaEngine::URMA>(static_cast<uint8_t*>(workspace.GetWorkspaceAddr()), session));
    session.submitMode = AsyncSubmitMode::DEFER;
    session.batchSize = 2U;

    local.get()[0] = 17U;
    local.get()[limit - 1U] = 23U;
    local.get()[limit] = 31U;
    local.get()[limit + 1U] = 41U;
    local.get()[limit + 2U] = 47U;
    local.get()[limit + 3U] = 53U;
    const pto::comm::GatherSegment segments[] = {
        {local.get() + limit + 2U, 1U}, {local.get(), limit + 1U}, {local.get() + limit + 1U, 1U}};
    const auto staged = pto::comm::TPUT_ASYNC(remote.get(), segments, 3U, session, 1U);
    ASSERT_TRUE(staged.valid());
    EXPECT_EQ(QueueHead(session, 1U, 0U), 0U);
    EXPECT_EQ(QueueHead(session, 1U, 1U), 0U);

    const pto::comm::GatherSegment last{local.get() + limit + 3U, 1U};
    const auto submitted = pto::comm::TPUT_ASYNC(remote.get() + limit + 3U, &last, 1U, session, 1U);
    ASSERT_TRUE(submitted.valid());
    ASSERT_EQ(QueueHead(session, 1U, 0U), 3U);
    ASSERT_EQ(QueueHead(session, 1U, 1U), 2U);
    EXPECT_TRUE(submitted.Test(session));
    EXPECT_TRUE(submitted.Wait(session));
    EXPECT_TRUE(staged.Wait(session));
    EXPECT_EQ(remote.get()[0], 47U);
    EXPECT_EQ(remote.get()[1], 17U);
    EXPECT_EQ(remote.get()[limit], 23U);
    EXPECT_EQ(remote.get()[limit + 1U], 31U);
    EXPECT_EQ(remote.get()[limit + 2U], 41U);
    EXPECT_EQ(remote.get()[limit + 3U], 53U);
}
} // namespace
