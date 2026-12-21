/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>

#include "tget_async_urma_kernel.h"
#include "../comm_mpi.h"

// ============================================================================
// 1D Vector Tile Tests (URMA true async GET on A5 3510)
// ============================================================================
TEST(TGetAsyncUrma, Vec_FloatSmall)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE((RunGetAsyncUrmaRootGet<float, 256>(2, 2, 0, 0)));
}
TEST(TGetAsyncUrma, Vec_Int32Large)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE((RunGetAsyncUrmaRootGet<int32_t, 4096>(2, 2, 0, 0)));
}
TEST(TGetAsyncUrma, Vec_Uint8Small)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE((RunGetAsyncUrmaRootGet<uint8_t, 512>(2, 2, 0, 0)));
}

TEST(TGetAsyncUrma, SharedCq_OneAivTwoJetties)
{
    if (CommMpiSize() != 2) {
        GTEST_SKIP() << "Requires exactly 2 MPI ranks";
    }
    ASSERT_TRUE(RunGetAsyncUrmaSharedCq(1U, 2U));
}
TEST(TGetAsyncUrma, SharedCq_TwoAivFourJettiesPerAiv)
{
    if (CommMpiSize() != 2) {
        GTEST_SKIP() << "Requires exactly 2 MPI ranks";
    }
    ASSERT_TRUE(RunGetAsyncUrmaSharedCq(2U, 4U));
}

// ============================================================================
// Large MR boundary tests
// ============================================================================
TEST(TGetAsyncUrma, Vec_Float_MR_8MB)
{
    SKIP_IF_RANKS_LT(2);
    // 512K floats → commBytesNeeded ≈ 6MB (3 buffers), exact alloc (no 2MB round-up)
    ASSERT_TRUE((RunGetAsyncUrmaRootGet<float, 524288>(2, 2, 0, 0)));
}
TEST(TGetAsyncUrma, Vec_Int32_MR_Over512MB)
{
    SKIP_IF_RANKS_LT(2);
    // 64M int32 → commBytesNeeded ≈ 768MB (3 buffers), exact alloc
    ASSERT_TRUE((RunGetAsyncUrmaRootGet<int32_t, 67108864>(2, 2, 0, 0)));
}

// >256MB single GET: one TGET_ASYNC whose payload exceeds a single WQE's 256MB
// cap must split into 256MB + 1MB on the same jetty.
TEST(TGetAsyncUrma, Vec_Int32_Over256MB_Chunked)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE((RunGetAsyncUrmaRootGet<int32_t, 67371008>(2, 2, 0, 0)));
}

TEST(TGetAsyncUrma, NoCqeThenFinal)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunGetAsyncUrmaPolicy(TGetUrmaPolicyCase::NoCqeFinal, 2, 2, 0, 0));
}
TEST(TGetAsyncUrma, DeferDoorbell)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunGetAsyncUrmaPolicy(TGetUrmaPolicyCase::DeferDoorbell, 2, 2, 0, 0));
}
TEST(TGetAsyncUrma, EmptyFinal)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunGetAsyncUrmaPolicy(TGetUrmaPolicyCase::EmptyFinal, 2, 2, 0, 0));
}
TEST(TGetAsyncUrma, DeferredOtherPeer_4Ranks)
{
    SKIP_IF_RANKS_LT(4);
    ASSERT_TRUE(RunGetAsyncUrmaPolicy(TGetUrmaPolicyCase::DeferredOtherPeer, 4, 4, 0, 0));
}
TEST(TGetAsyncUrma, SharedPoolFinalBatchMultiJetty)
{
    SKIP_IF_RANKS_LT(2);
    ASSERT_TRUE(RunGetAsyncUrmaPolicy(TGetUrmaPolicyCase::FinalBatchMultiJetty, 2, 2, 0, 0));
}

// Common session resource mapping; no communication requests are submitted.
TEST(TGetAsyncUrma, Mix_ResourceIsolation)
{
    if (CommMpiSize() != 2)
        GTEST_SKIP() << "Requires exactly two ranks";
    ASSERT_TRUE(RunMixResourceIsolation());
}

int main(int argc, char** argv)
{
    CommMpiInit(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    int ret = RUN_ALL_TESTS();
    CommMpiFinalize();
    return ret;
}
