/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <gtest/gtest.h>

#include "../comm_mpi.h"
#include "tput_async_notify_urma_kernel.h"

// Verify one int32 SET notify, payload delivery, and adjacent signal canaries.
TEST(TPutAsyncNotifyUrma, Int32SetAndCanaries)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunTPutAsyncNotifyUrma(2, 2, 0, 0, UrmaNotifyStMode::Set));
}

// Verify the receiver consumes the URMA payload after observing the notification.
TEST(TPutAsyncNotifyUrma, ReceiverConsumesPayload)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunTPutAsyncNotifyUrma(2, 2, 0, 0, UrmaNotifyStMode::ReceiverConsumeSet));
}

// Verify one int32 FAA notify, payload delivery, and adjacent signal canaries.
TEST(TPutAsyncNotifyUrma, Int32AtomicAddAndCanaries)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunTPutAsyncNotifyUrma(2, 2, 0, 0, UrmaNotifyStMode::AtomicAdd));
}

// Verify 65 SET notifies with inline values and a single wait at the end.
TEST(TPutAsyncNotifyUrma, SixtyFiveSetBatchDrain)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunTPutAsyncNotifyUrma(2, 2, 0, 0, UrmaNotifyStMode::SetBatchDrain65));
}

// Verify 65 FAA notifies safely share the manager-owned ignored result sink.
TEST(TPutAsyncNotifyUrma, SixtyFiveFaaSharedSink)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunTPutAsyncNotifyUrma(2, 2, 0, 0, UrmaNotifyStMode::FaaSharedSink65));
}

// Verify wait-last completion across an ordered PUT, SET, GET, and FAA stream.
TEST(TPutAsyncNotifyUrma, MixedPutSetGetAddFinalWaitOnly)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunTPutAsyncNotifyUrma(2, 2, 0, 0, UrmaNotifyStMode::MixedPutSetGetAdd));
}

// SharedPool notify: one AIV owning one jetty SET-notifies every peer.
TEST(TPutAsyncNotifyUrma, Pool_OneJettyManyPeers_4Ranks)
{
    SKIP_IF_RANKS_LT(4);
    ASSERT_TRUE((RunNotifyUrmaPool<int32_t, 256, 1, 1>(4, 4, 0, 0)));
}

// SharedPool notify: two AIVs on disjoint one-jetty runs notify every peer.
TEST(TPutAsyncNotifyUrma, Pool_MultiAivDisjointRuns_4Ranks)
{
    SKIP_IF_RANKS_LT(4);
    ASSERT_TRUE((RunNotifyUrmaPool<int32_t, 256, 2, 1>(4, 4, 0, 0)));
}

// SharedPool notify against 4-jetty runs.
TEST(TPutAsyncNotifyUrma, Pool_WideRunNotifyStaysOnOneJetty_4Ranks)
{
    SKIP_IF_RANKS_LT(4);
    ASSERT_TRUE((RunNotifyUrmaPool<int32_t, 262144, 2, 4>(4, 4, 0, 0)));
}

// >256MB SET notify
TEST(TPutAsyncNotifyUrma, Pool_SetOver256MB_Chunked)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE((RunNotifyUrmaPool<int32_t, 67371008, 1, 4>(2, 2, 0, 0)));
}

// Exercise SET and AtomicAdd notifications on both queues sharing one CQ.
TEST(TPutAsyncNotifyUrma, SharedCq_OneAivTwoJetties)
{
    if (CommMpiSize() != 2) {
        GTEST_SKIP() << "Requires exactly 2 MPI ranks";
    }
    ASSERT_TRUE(RunTPutAsyncNotifyUrmaSharedCq(1U, 2U, UrmaNotifyStMode::Set));
    ASSERT_TRUE(RunTPutAsyncNotifyUrmaSharedCq(1U, 2U, UrmaNotifyStMode::AtomicAdd));
}

// Exercise two AIVs with four queues each and one shared completion queue.
TEST(TPutAsyncNotifyUrma, SharedCq_TwoAivFourJettiesPerAiv)
{
    if (CommMpiSize() != 2) {
        GTEST_SKIP() << "Requires exactly 2 MPI ranks";
    }
    ASSERT_TRUE(RunTPutAsyncNotifyUrmaSharedCq(2U, 4U, UrmaNotifyStMode::Set));
    ASSERT_TRUE(RunTPutAsyncNotifyUrmaSharedCq(2U, 4U, UrmaNotifyStMode::AtomicAdd));
}

int main(int argc, char** argv)
{
    CommMpiInit(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    const int ret = RUN_ALL_TESTS();
    FinalizeTPutAsyncNotifyUrma();
    CommMpiFinalize();
    return ret;
}
