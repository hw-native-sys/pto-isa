/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "test_common.h"
#include "acl/acl.h"
#include <gtest/gtest.h>

using namespace std;
using namespace PtoTestCommon;

template <int32_t testKey>
void launchTExtractNDVec(uint8_t* out, uint8_t* srcIn, uint8_t* dstInitIn, void* stream);

template <int32_t testKey>
void launchTExtractNDVecScalar(uint8_t* out, uint8_t* srcIn, uint8_t* dstInitIn, void* stream);

class TExtractNDVecTest : public testing::Test {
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

using NdVecLaunchFn = void (*)(uint8_t*, uint8_t*, uint8_t*, void*);

template <typename dType>
void runTExtractNDVecTest(size_t srcByteSize, size_t dstByteSize, NdVecLaunchFn launch)
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint8_t *outHost, *srcHost, *dstInitHost;
    uint8_t *outDevice, *srcDevice, *dstInitDevice;

    aclrtMallocHost((void**)(&outHost), dstByteSize);
    aclrtMallocHost((void**)(&srcHost), srcByteSize);
    aclrtMallocHost((void**)(&dstInitHost), dstByteSize);

    aclrtMalloc((void**)&outDevice, dstByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dstInitDevice, dstByteSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/src_input.bin", srcByteSize, srcHost, srcByteSize);
    ReadFile(GetGoldenDir() + "/dst_init.bin", dstByteSize, dstInitHost, dstByteSize);

    aclrtMemcpy(srcDevice, srcByteSize, srcHost, srcByteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dstInitDevice, dstByteSize, dstInitHost, dstByteSize, ACL_MEMCPY_HOST_TO_DEVICE);

    launch(outDevice, srcDevice, dstInitDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(outHost, dstByteSize, outDevice, dstByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output.bin", outHost, dstByteSize);

    aclrtFree(outDevice);
    aclrtFree(srcDevice);
    aclrtFree(dstInitDevice);
    aclrtFreeHost(outHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(dstInitHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<dType> golden(dstByteSize / sizeof(dType));
    std::vector<dType> devFinal(dstByteSize / sizeof(dType));
    ReadFile(GetGoldenDir() + "/golden_output.bin", dstByteSize, golden.data(), dstByteSize);
    ReadFile(GetGoldenDir() + "/output.bin", dstByteSize, devFinal.data(), dstByteSize);
    bool ret = ResultCmp(golden, devFinal, 0.0f);
    EXPECT_TRUE(ret);
}

template <int32_t testKey, typename dType>
void testTExtractNDVec(int32_t srcRows, int32_t srcCols, int32_t dstRows, int32_t dstCols)
{
    runTExtractNDVecTest<dType>(
        srcRows * srcCols * sizeof(dType), dstRows * dstCols * sizeof(dType), launchTExtractNDVec<testKey>);
}

template <int32_t testKey, typename dType>
void testTExtractNDVecScalar(int32_t srcRows, int32_t srcCols)
{
    constexpr size_t minAlignedCols = 32 / sizeof(dType);
    runTExtractNDVecTest<dType>(
        srcRows * srcCols * sizeof(dType), 1 * minAlignedCols * sizeof(dType), launchTExtractNDVecScalar<testKey>);
}

TEST_F(TExtractNDVecTest, case_nd_vec_1) { testTExtractNDVec<1, float>(16, 16, 8, 8); }

TEST_F(TExtractNDVecTest, case_nd_vec_2) { testTExtractNDVec<2, float>(16, 16, 8, 8); }

TEST_F(TExtractNDVecTest, case_nd_vec_3) { testTExtractNDVec<3, uint16_t>(32, 32, 16, 16); }

TEST_F(TExtractNDVecTest, case_nd_vec_4) { testTExtractNDVec<4, int8_t>(64, 64, 32, 32); }

TEST_F(TExtractNDVecTest, case_nd_vec_5) { testTExtractNDVec<5, uint16_t>(32, 48, 16, 16); }

TEST_F(TExtractNDVecTest, case_nd_vec_6) { testTExtractNDVec<6, float>(16, 24, 8, 8); }

TEST_F(TExtractNDVecTest, case_nd_vec_7) { testTExtractNDVec<7, float>(16, 24, 8, 8); }

TEST_F(TExtractNDVecTest, case_nd_vec_8) { testTExtractNDVec<8, uint16_t>(16, 48, 8, 16); }

TEST_F(TExtractNDVecTest, case_nd_vec_9) { testTExtractNDVec<9, int8_t>(64, 64, 32, 32); }

TEST_F(TExtractNDVecTest, case_nd_vec_10) { testTExtractNDVecScalar<1, float>(16, 16); }

TEST_F(TExtractNDVecTest, case_nd_vec_11) { testTExtractNDVecScalar<2, uint16_t>(32, 32); }

TEST_F(TExtractNDVecTest, case_nd_vec_12) { testTExtractNDVecScalar<3, int8_t>(64, 64); }

template <int DstCols>
void launchTExtractVecToMatDynamicStride(
    int8_t* out, int8_t* src, uint32_t srcVC, uint32_t dstVR, uint32_t dstVC, uint16_t idxR, uint16_t idxC,
    void* stream);

template <int DstCols>
void testTExtractVecToMatDynamicStride(uint32_t srcVC, uint32_t dstVR, uint32_t dstVC, uint16_t idxR, uint16_t idxC)
{
    const size_t dstBytes = 16 * DstCols;
    const size_t srcBytes = dstBytes + 8 * 64;

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    std::vector<int8_t> hSrc(srcBytes, 0x5A);
    std::vector<int8_t> hOut(dstBytes, 0x33);
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 64; ++c) {
            hSrc[dstBytes + r * 64 + c] = static_cast<int8_t>(r * 64 + c);
        }
    }

    int8_t *dSrc = nullptr, *dOut = nullptr;
    aclrtMalloc((void**)&dSrc, srcBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dOut, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dSrc, srcBytes, hSrc.data(), srcBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dOut, dstBytes, hOut.data(), dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    launchTExtractVecToMatDynamicStride<DstCols>(dOut, dSrc, srcVC, dstVR, dstVC, idxR, idxC, stream);
    EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
    aclrtMemcpy(hOut.data(), dstBytes, dOut, dstBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dSrc);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    for (int r = 0; r < 16; ++r) {
        for (int c = 0; c < DstCols; ++c) {
            const bool inside = r < static_cast<int>(dstVR) && c < static_cast<int>(dstVC);
            const int8_t expected =
                inside ? static_cast<int8_t>((r + idxR) * 64 + (c + idxC)) : static_cast<int8_t>(0x5A);
            ASSERT_EQ(hOut[r * DstCols + c], expected) << "r=" << r << " c=" << c;
        }
    }
}

TEST_F(TExtractNDVecTest, case_vec2mat_dynamic_src_stride) { testTExtractVecToMatDynamicStride<32>(32, 4, 32, 1, 0); }
TEST_F(TExtractNDVecTest, case_vec2mat_dynamic_dst_stride) { testTExtractVecToMatDynamicStride<64>(32, 4, 32, 1, 0); }
TEST_F(TExtractNDVecTest, case_vec2mat_zero_extent) { testTExtractVecToMatDynamicStride<64>(32, 0, 32, 0, 0); }
