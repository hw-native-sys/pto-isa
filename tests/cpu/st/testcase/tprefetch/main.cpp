/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "test_common.h"
#include <pto/pto-inst.hpp>
#include <pto/common/constants.hpp>
#include <gtest/gtest.h>

using namespace std;
using namespace pto;
using namespace PtoTestCommon;

template <int32_t tilingKey>
void launchTPREFETCH_demo(uint8_t* out, uint8_t* src, void* stream);

class TPREFETCHTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    std::string fullPath = "../" + suiteName + "." + caseName;
    return fullPath;
}

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void LaunchTPrefetch(T* out, T* src, void* stream);

template <typename T, int kGRows_, int kGCols_, int kTRows_, int kTCols_>
void test_tprefetch()
{
    size_t fileSize = kGRows_ * kGCols_ * sizeof(T);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *srcHost;
    T *dstDevice, *srcDevice;

    aclrtMallocHost((void**)(&dstHost), fileSize);
    aclrtMallocHost((void**)(&srcHost), fileSize);

    aclrtMalloc((void**)&dstDevice, fileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, fileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/input.bin", fileSize, srcHost, fileSize));
    aclrtMemset(dstDevice, fileSize, 0, fileSize);

    aclrtMemcpy(srcDevice, fileSize, srcHost, fileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchTPrefetch<T, kGRows_, kGCols_, kTRows_, kTCols_>(dstDevice, srcDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, fileSize, dstDevice, fileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, fileSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(fileSize / sizeof(T));
    std::vector<T> devFinal(fileSize / sizeof(T));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/golden.bin", fileSize, golden.data(), fileSize));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/output.bin", fileSize, devFinal.data(), fileSize));

    bool ret = ResultCmp<T>(golden, devFinal, 0.001f);

    EXPECT_TRUE(ret);
}

TEST_F(TPREFETCHTest, case_float_64x64_64x64_64x64) { test_tprefetch<float, NUM_64, NUM_64, NUM_64, NUM_64>(); }
TEST_F(TPREFETCHTest, case_int32_64x64_64x64_64x64) { test_tprefetch<int32_t, NUM_64, NUM_64, NUM_64, NUM_64>(); }
TEST_F(TPREFETCHTest, case_int16_64x64_64x64_64x64) { test_tprefetch<int16_t, NUM_64, NUM_64, NUM_64, NUM_64>(); }
TEST_F(TPREFETCHTest, case_half_16x256_16x256_16x256)
{
    test_tprefetch<aclFloat16, NUM_16, NUM_256, NUM_16, NUM_256>();
}
#ifdef CPU_SIM_BFLOAT_ENABLED
TEST_F(TPREFETCHTest, case_bf16_16x256_16x256_16x256)
{
    test_tprefetch<bfloat16_t, NUM_16, NUM_256, NUM_16, NUM_256>();
}
#endif

TEST_F(TPREFETCHTest, case_global_tensor_row_stride)
{
    using Global = GlobalTensor<int32_t, Shape<1, 1, 1, 2, 8>, Stride<24, 24, 24, 12, 1>>;
    using TileData = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1>;
    int32_t source[24];
    for (int32_t i = 0; i < 24; ++i) {
        source[i] = 100 + i;
    }

    Global src(source);
    TileData dst(2, 8);
    TASSIGN(dst, 0);
    TPREFETCH(dst, src);

    for (int32_t col = 0; col < 8; ++col) {
        EXPECT_EQ(dst.data()[col], 100 + col);
        EXPECT_EQ(dst.data()[8 + col], 112 + col);
    }
}
