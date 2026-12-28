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
#include "acl_env.h"
#include "acl/acl.h"
#include <array>
#include <gtest/gtest.h>

using namespace std;
using namespace PtoTestCommon;

template <int32_t testKey>
void launchTInsertAcc2Mat(uint8_t* out, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t testKey>
void launchTInsertNZ(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertND(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertNDVec(uint8_t* out, uint8_t* srcIn, uint8_t* dstIn, void* stream);

template <int32_t testKey>
void launchTInsertNDVecScalar(uint8_t* out, uint8_t* srcIn, uint8_t* dstIn, void* stream);

template <int32_t testKey>
void launchTInsertNDVecValidShape(uint8_t* out, uint8_t* srcIn, uint8_t* dstIn, void* stream);

template <int32_t testKey>
void launchTInsertNZUnaligned(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertNZTwoInsert(uint64_t* out, uint64_t* src1, uint64_t* src2, void* stream);

template <int32_t testKey>
void launchTInsertNZOverwrite(uint64_t* out, uint64_t* src1, uint64_t* src2, void* stream);

template <int32_t testKey>
void launchTInsertNZVecToVec(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertNZSplitCustom(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertNZTwoInput(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertNZDoubleInput(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertNZFp4Offset(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertCompactNullTLoad(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertCompactNormalTMov(uint64_t* out, uint64_t* src, void* stream);

template <int32_t testKey>
void launchTInsertCompactRowPlusOneTMov(uint64_t* out, uint64_t* src, void* stream);

class TInsertTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    return "../" + std::string(testInfo->test_suite_name()) + "." + std::string(testInfo->name());
}

template <int32_t testKey, typename AType, typename CType>
void testTInsertAcc2Mat(int32_t m, int32_t k, int32_t n)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);

    size_t aFileSize = m * k * sizeof(AType);
    size_t bFileSize = k * n * sizeof(AType);
    size_t cFileSize = m * n * sizeof(CType);
    uint8_t *outHost, *src0Host, *src1Host, *outDevice, *src0Device, *src1Device;

    aclrtMallocHost((void**)(&outHost), cFileSize);
    aclrtMallocHost((void**)(&src0Host), aFileSize);
    aclrtMallocHost((void**)(&src1Host), bFileSize);
    aclrtMalloc((void**)&outDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0Device, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/x1_gm.bin", aFileSize, src0Host, aFileSize);
    ReadFile(GetGoldenDir() + "/x2_gm.bin", bFileSize, src1Host, bFileSize);
    aclrtMemcpy(src0Device, aFileSize, src0Host, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, bFileSize, src1Host, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE);

    launchTInsertAcc2Mat<testKey>(outDevice, src0Device, src1Device, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(outHost, cFileSize, outDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output_z.bin", outHost, cFileSize);

    aclrtFree(outDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);
    aclrtFreeHost(outHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtDestroyStream(stream);

    std::vector<CType> golden(cFileSize / sizeof(CType));
    std::vector<CType> devFinal(cFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden.bin", cFileSize, golden.data(), cFileSize);
    ReadFile(GetGoldenDir() + "/output_z.bin", cFileSize, devFinal.data(), cFileSize);
    EXPECT_TRUE(ResultCmp(golden, devFinal, 0.001f));
}

TEST_F(TInsertTest, case_acc2mat_1) { testTInsertAcc2Mat<1, uint16_t, float>(16, 16, 16); }
TEST_F(TInsertTest, case_acc2mat_2) { testTInsertAcc2Mat<2, uint16_t, float>(32, 32, 32); }
TEST_F(TInsertTest, case_acc2mat_uf_final) { testTInsertAcc2Mat<3, uint16_t, float>(16, 16, 16); }
TEST_F(TInsertTest, case_acc2mat_uf_multi_drain) { testTInsertAcc2Mat<4, uint16_t, float>(16, 16, 16); }

using LaunchFn2 = void (*)(uint64_t*, uint64_t*, void*);

template <typename dType>
void testSingleSrc(size_t srcByteSize, size_t dstByteSize, LaunchFn2 launch)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint64_t *dstHost, *srcHost, *dstDevice, *srcDevice;
    aclrtMallocHost((void**)(&dstHost), dstByteSize);
    aclrtMallocHost((void**)(&srcHost), srcByteSize);
    aclrtMalloc((void**)&dstDevice, dstByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcByteSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input_arr.bin", srcByteSize, srcHost, srcByteSize);
    aclrtMemset(dstDevice, dstByteSize, 0, dstByteSize);
    aclrtMemcpy(srcDevice, srcByteSize, srcHost, srcByteSize, ACL_MEMCPY_HOST_TO_DEVICE);

    launch(dstDevice, srcDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstByteSize, dstDevice, dstByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output_z.bin", dstHost, dstByteSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtDestroyStream(stream);

    std::vector<dType> golden(dstByteSize / sizeof(dType));
    std::vector<dType> devFinal(dstByteSize / sizeof(dType));
    ReadFile(GetGoldenDir() + "/golden_output.bin", dstByteSize, golden.data(), dstByteSize);
    ReadFile(GetGoldenDir() + "/output_z.bin", dstByteSize, devFinal.data(), dstByteSize);
    EXPECT_TRUE(ResultCmp(golden, devFinal, 0.001f));
}

// NZ basic tests
TEST_F(TInsertTest, case_nz_1) { testSingleSrc<float>(16 * 32 * 4, 16 * 32 * 4, launchTInsertNZ<1>); }
TEST_F(TInsertTest, case_nz_2) { testSingleSrc<float>(16 * 32 * 4, 16 * 32 * 4, launchTInsertNZ<2>); }
TEST_F(TInsertTest, case_nz_3) { testSingleSrc<float>(32 * 64 * 4, 32 * 64 * 4, launchTInsertNZ<3>); }
TEST_F(TInsertTest, case_nz_4) { testSingleSrc<int32_t>(32 * 32 * 4, 32 * 32 * 4, launchTInsertNZ<4>); }
TEST_F(TInsertTest, case_nz_5) { testSingleSrc<float>(32 * 32 * 4, 32 * 32 * 4, launchTInsertNZ<5>); }
TEST_F(TInsertTest, case_nz_6) { testSingleSrc<float>(32 * 32 * 4, 32 * 32 * 4, launchTInsertNZ<6>); }
TEST_F(TInsertTest, case_nz_7) { testSingleSrc<float>(64 * 64 * 4, 64 * 64 * 4, launchTInsertNZ<7>); }

// ND tests (output.bin instead of output_z.bin)
template <int32_t testKey, typename dType>
void testTInsertND(int32_t rows, int32_t cols)
{
    size_t byteSize = rows * cols * sizeof(dType);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint64_t *dstHost, *srcHost, *dstDevice, *srcDevice;
    aclrtMallocHost((void**)(&dstHost), byteSize);
    aclrtMallocHost((void**)(&srcHost), byteSize);
    aclrtMalloc((void**)&dstDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input_arr.bin", byteSize, srcHost, byteSize);
    aclrtMemset(dstDevice, byteSize, 0, byteSize);
    aclrtMemcpy(srcDevice, byteSize, srcHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);

    launchTInsertND<testKey>(dstDevice, srcDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, byteSize, dstDevice, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output.bin", dstHost, byteSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtDestroyStream(stream);

    std::vector<dType> golden(byteSize / sizeof(dType));
    std::vector<dType> devFinal(byteSize / sizeof(dType));
    ReadFile(GetGoldenDir() + "/golden_output.bin", byteSize, golden.data(), byteSize);
    ReadFile(GetGoldenDir() + "/output.bin", byteSize, devFinal.data(), byteSize);
    EXPECT_TRUE(ResultCmp(golden, devFinal, 0.001f));
}

TEST_F(TInsertTest, case_nd_1) { testTInsertND<1, int8_t>(64, 32); }
TEST_F(TInsertTest, case_nd_2) { testTInsertND<2, int8_t>(128, 64); }

using NdVecLaunchFn = void (*)(uint8_t*, uint8_t*, uint8_t*, void*);

template <typename dType>
void testNDVec(size_t srcByteSize, size_t dstByteSize, NdVecLaunchFn launch)
{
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

    std::vector<dType> golden(dstByteSize / sizeof(dType));
    std::vector<dType> devFinal(dstByteSize / sizeof(dType));
    ReadFile(GetGoldenDir() + "/golden_output.bin", dstByteSize, golden.data(), dstByteSize);
    ReadFile(GetGoldenDir() + "/output.bin", dstByteSize, devFinal.data(), dstByteSize);
    EXPECT_TRUE(ResultCmp(golden, devFinal, 0.0f));
}

TEST_F(TInsertTest, case_nd_vec_1) { testNDVec<float>(8 * 8 * 4, 16 * 16 * 4, launchTInsertNDVec<1>); }
TEST_F(TInsertTest, case_nd_vec_2) { testNDVec<float>(8 * 8 * 4, 16 * 16 * 4, launchTInsertNDVec<2>); }
TEST_F(TInsertTest, case_nd_vec_3) { testNDVec<uint16_t>(16 * 16 * 2, 32 * 32 * 2, launchTInsertNDVec<3>); }
TEST_F(TInsertTest, case_nd_vec_4) { testNDVec<int8_t>(32 * 32 * 1, 64 * 64 * 1, launchTInsertNDVec<4>); }
TEST_F(TInsertTest, case_nd_vec_5) { testNDVec<uint16_t>(16 * 16 * 2, 32 * 48 * 2, launchTInsertNDVec<5>); }
TEST_F(TInsertTest, case_nd_vec_6) { testNDVec<float>(8 * 8 * 4, 16 * 24 * 4, launchTInsertNDVec<6>); }
TEST_F(TInsertTest, case_nd_vec_7) { testNDVec<float>(8 * 8 * 4, 16 * 24 * 4, launchTInsertNDVec<7>); }
TEST_F(TInsertTest, case_nd_vec_8) { testNDVec<uint16_t>(8 * 16 * 2, 16 * 48 * 2, launchTInsertNDVec<8>); }
TEST_F(TInsertTest, case_nd_vec_9) { testNDVec<int8_t>(32 * 32, 64 * 64, launchTInsertNDVec<9>); }
TEST_F(TInsertTest, case_nd_vec_10) { testNDVec<float>(1 * 8 * 4, 16 * 16 * 4, launchTInsertNDVecScalar<1>); }
TEST_F(TInsertTest, case_nd_vec_11) { testNDVec<uint16_t>(1 * 16 * 2, 32 * 32 * 2, launchTInsertNDVecScalar<2>); }
TEST_F(TInsertTest, case_nd_vec_12) { testNDVec<int8_t>(1 * 32, 64 * 64, launchTInsertNDVecScalar<3>); }
TEST_F(TInsertTest, case_nd_vec_13) { testNDVec<float>(4 * 8 * 4, 16 * 16 * 4, launchTInsertNDVecValidShape<1>); }
TEST_F(TInsertTest, case_nd_vec_14) { testNDVec<uint16_t>(8 * 16 * 2, 16 * 32 * 2, launchTInsertNDVecValidShape<2>); }
TEST_F(TInsertTest, case_nd_vec_15) { testNDVec<int8_t>(16 * 32, 32 * 64, launchTInsertNDVecValidShape<3>); }
TEST_F(TInsertTest, case_nd_vec_16) { testNDVec<float>(4 * 8 * 4, 16 * 16 * 4, launchTInsertNDVecValidShape<4>); }
TEST_F(TInsertTest, case_nd_vec_17) { testNDVec<uint16_t>(8 * 16 * 2, 16 * 32 * 2, launchTInsertNDVecValidShape<5>); }
TEST_F(TInsertTest, case_nd_vec_18) { testNDVec<int8_t>(16 * 32, 32 * 64, launchTInsertNDVecValidShape<6>); }
TEST_F(TInsertTest, case_nd_vec_19) { testNDVec<uint16_t>(4 * 128 * 2, 8 * 144 * 2, launchTInsertNDVec<10>); }
TEST_F(TInsertTest, case_nd_vec_20) { testNDVec<uint16_t>(4 * 144 * 2, 8 * 160 * 2, launchTInsertNDVec<11>); }

// NZ unaligned tests
TEST_F(TInsertTest, case_nz_8) { testSingleSrc<float>(15 * 32 * 4, 16 * 32 * 4, launchTInsertNZUnaligned<1>); }
TEST_F(TInsertTest, case_nz_9) { testSingleSrc<float>(10 * 32 * 4, 32 * 32 * 4, launchTInsertNZUnaligned<2>); }
TEST_F(TInsertTest, case_nz_11) { testSingleSrc<float>(10 * 32 * 4, 32 * 32 * 4, launchTInsertNZUnaligned<3>); }

using LaunchFn3 = void (*)(uint64_t*, uint64_t*, uint64_t*, void*);

template <typename dType>
void testTwoSrc(size_t src1Bytes, size_t src2Bytes, size_t dstBytes, LaunchFn3 launch)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint64_t *dstHost, *src1Host, *src2Host, *dstDevice, *src1Device, *src2Device;
    aclrtMallocHost((void**)(&dstHost), dstBytes);
    aclrtMallocHost((void**)(&src1Host), src1Bytes);
    aclrtMallocHost((void**)(&src2Host), src2Bytes);
    aclrtMalloc((void**)&dstDevice, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, src1Bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src2Device, src2Bytes, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/src1_input.bin", src1Bytes, src1Host, src1Bytes);
    ReadFile(GetGoldenDir() + "/src2_input.bin", src2Bytes, src2Host, src2Bytes);
    aclrtMemset(dstDevice, dstBytes, 0, dstBytes);
    aclrtMemcpy(src1Device, src1Bytes, src1Host, src1Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src2Device, src2Bytes, src2Host, src2Bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    launch(dstDevice, src1Device, src2Device, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstBytes, dstDevice, dstBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output_z.bin", dstHost, dstBytes);

    aclrtFree(dstDevice);
    aclrtFree(src1Device);
    aclrtFree(src2Device);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(src1Host);
    aclrtFreeHost(src2Host);
    aclrtDestroyStream(stream);

    std::vector<dType> golden(dstBytes / sizeof(dType));
    std::vector<dType> devFinal(dstBytes / sizeof(dType));
    ReadFile(GetGoldenDir() + "/golden_output.bin", dstBytes, golden.data(), dstBytes);
    ReadFile(GetGoldenDir() + "/output_z.bin", dstBytes, devFinal.data(), dstBytes);
    EXPECT_TRUE(ResultCmp(golden, devFinal, 0.001f));
}

TEST_F(TInsertTest, case_nz_10)
{
    testTwoSrc<float>(15 * 32 * 4, 10 * 32 * 4, 32 * 32 * 4, launchTInsertNZTwoInsert<1>);
}
TEST_F(TInsertTest, case_nz_12)
{
    testTwoSrc<float>(32 * 32 * 4, 10 * 32 * 4, 32 * 32 * 4, launchTInsertNZOverwrite<1>);
}
TEST_F(TInsertTest, case_nz_13)
{
    testTwoSrc<float>(8 * 256 * 4, 8 * 256 * 4, 16 * 256 * 4, launchTInsertNZTwoInsert<2>);
}

// NZ large tile tests
TEST_F(TInsertTest, case_nz_14) { testSingleSrc<float>(32 * 32 * 4, 32 * 32 * 4, launchTInsertNZ<8>); }
TEST_F(TInsertTest, case_nz_15) { testSingleSrc<float>(32 * 32 * 4, 32 * 32 * 4, launchTInsertNZ<9>); }

// NZ Vec→Vec tests
TEST_F(TInsertTest, case_nz_vec_1) { testSingleSrc<float>(16 * 32 * 4, 16 * 32 * 4, launchTInsertNZVecToVec<1>); }
TEST_F(TInsertTest, case_nz_vec_2) { testSingleSrc<float>(16 * 32 * 4, 16 * 32 * 4, launchTInsertNZVecToVec<2>); }
TEST_F(TInsertTest, case_nz_vec_3) { testSingleSrc<float>(16 * 32 * 4, 32 * 32 * 4, launchTInsertNZVecToVec<3>); }
TEST_F(TInsertTest, case_nz_vec_4) { testSingleSrc<uint16_t>(16 * 32 * 2, 16 * 32 * 2, launchTInsertNZVecToVec<4>); }
TEST_F(TInsertTest, case_nz_vec_5) { testSingleSrc<uint16_t>(16 * 32 * 2, 16 * 32 * 2, launchTInsertNZVecToVec<5>); }
TEST_F(TInsertTest, case_nz_vec_6) { testSingleSrc<uint8_t>(16 * 64, 16 * 64, launchTInsertNZVecToVec<6>); }
TEST_F(TInsertTest, case_nz_vec_7) { testSingleSrc<uint8_t>(16 * 64, 16 * 64, launchTInsertNZVecToVec<7>); }

// NZ Split custom tests
TEST_F(TInsertTest, case_nz_split_1) { testSingleSrc<float>(8 * 256 * 4, 16 * 256 * 4, launchTInsertNZSplitCustom<1>); }
TEST_F(TInsertTest, case_nz_split_2) { testSingleSrc<float>(8 * 256 * 4, 16 * 256 * 4, launchTInsertNZSplitCustom<2>); }
TEST_F(TInsertTest, case_nz_split_3)
{
    testSingleSrc<float>(128 * 128 * 4, 128 * 128 * 4, launchTInsertNZSplitCustom<3>);
}
TEST_F(TInsertTest, case_nz_split_4)
{
    testSingleSrc<float>(128 * 128 * 4, 128 * 128 * 4, launchTInsertNZSplitCustom<4>);
}

// NZ hif8 tests
TEST_F(TInsertTest, case_nz_hif8_1) { testSingleSrc<uint8_t>(16 * 64, 16 * 64, launchTInsertNZ<10>); }
TEST_F(TInsertTest, case_nz_hif8_2) { testSingleSrc<uint8_t>(16 * 64, 16 * 64, launchTInsertNZ<11>); }
TEST_F(TInsertTest, case_nz_hif8_3) { testSingleSrc<uint8_t>(16 * 128, 16 * 128, launchTInsertNZ<12>); }

template <int32_t testKey, typename dType, int32_t ValidRows, int32_t DstRows, int32_t Cols>
void testTInsertNZTwoInput()
{
    constexpr int32_t nzRow = 16;
    constexpr int32_t AlignedRow = ((ValidRows + nzRow - 1) / nzRow) * nzRow;
    constexpr int32_t c0Size = 32 / static_cast<int32_t>(sizeof(dType));
    constexpr int32_t burstNum = Cols / c0Size;
    constexpr size_t nz1TotalBytes = static_cast<size_t>(burstNum) * (AlignedRow + 1) * c0Size * sizeof(dType);
    constexpr size_t zeroBytes = static_cast<size_t>(DstRows) * Cols * sizeof(dType);

    testSingleSrc<dType>(zeroBytes + nz1TotalBytes, zeroBytes, launchTInsertNZTwoInput<testKey>);
}

TEST_F(TInsertTest, case_nz_twoinput_fp16_1) { testTInsertNZTwoInput<1, uint16_t, 8, 16, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_bf16_1) { testTInsertNZTwoInput<2, uint16_t, 8, 16, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp32_1) { testTInsertNZTwoInput<3, float, 8, 16, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_int8_1) { testTInsertNZTwoInput<4, uint8_t, 8, 16, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp8e5_1) { testTInsertNZTwoInput<5, uint8_t, 8, 16, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp8e4_1) { testTInsertNZTwoInput<6, uint8_t, 8, 16, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_hif8_1) { testTInsertNZTwoInput<7, uint8_t, 8, 16, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp16_2) { testTInsertNZTwoInput<8, uint16_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_twoinput_bf16_2) { testTInsertNZTwoInput<9, uint16_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp32_2) { testTInsertNZTwoInput<10, float, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_twoinput_int8_2) { testTInsertNZTwoInput<11, uint8_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp8e5_2) { testTInsertNZTwoInput<12, uint8_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp8e4_2) { testTInsertNZTwoInput<13, uint8_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_twoinput_hif8_2) { testTInsertNZTwoInput<14, uint8_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp4e2m1_1) { testTInsertNZTwoInput<15, uint8_t, 8, 16, 64>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp4e1m2_1) { testTInsertNZTwoInput<16, uint8_t, 8, 16, 64>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp4e2m1_2) { testTInsertNZTwoInput<17, uint8_t, 129, 256, 128>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp4e1m2_2) { testTInsertNZTwoInput<18, uint8_t, 129, 256, 128>(); }

template <int32_t testKey, typename dType, int32_t TileRows, int32_t DstRows, int32_t Cols>
void testTInsertNZDoubleInput()
{
    constexpr int32_t c0Size = 32 / static_cast<int32_t>(sizeof(dType));
    constexpr int32_t burstNum = Cols / c0Size;
    constexpr size_t nz1Bytes = static_cast<size_t>(burstNum) * TileRows * c0Size * sizeof(dType);
    constexpr size_t zeroBytes = static_cast<size_t>(DstRows) * Cols * sizeof(dType);
    testSingleSrc<dType>(zeroBytes + 2 * nz1Bytes, zeroBytes, launchTInsertNZDoubleInput<testKey>);
}

TEST_F(TInsertTest, case_nz_dblinput_fp4e2m1_1) { testTInsertNZDoubleInput<1, uint8_t, 17, 16, 64>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp4e1m2_1) { testTInsertNZDoubleInput<2, uint8_t, 17, 16, 64>(); }
TEST_F(TInsertTest, case_nz_dblinput_hif8_1) { testTInsertNZDoubleInput<3, uint8_t, 17, 16, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp4e2m1_2) { testTInsertNZDoubleInput<4, uint8_t, 129, 256, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp4e1m2_2) { testTInsertNZDoubleInput<5, uint8_t, 129, 256, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_hif8_2) { testTInsertNZDoubleInput<6, uint8_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp16_1) { testTInsertNZDoubleInput<7, uint16_t, 17, 16, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_bf16_1) { testTInsertNZDoubleInput<8, uint16_t, 17, 16, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp32_1) { testTInsertNZDoubleInput<9, float, 17, 16, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_int8_1) { testTInsertNZDoubleInput<10, uint8_t, 17, 16, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp8e5_1) { testTInsertNZDoubleInput<11, uint8_t, 17, 16, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp8e4_1) { testTInsertNZDoubleInput<12, uint8_t, 17, 16, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp16_2) { testTInsertNZDoubleInput<13, uint16_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_dblinput_bf16_2) { testTInsertNZDoubleInput<14, uint16_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp32_2) { testTInsertNZDoubleInput<15, float, 129, 256, 128>(); }
TEST_F(TInsertTest, case_nz_dblinput_int8_2) { testTInsertNZDoubleInput<16, uint8_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp8e5_2) { testTInsertNZDoubleInput<17, uint8_t, 129, 256, 256>(); }
TEST_F(TInsertTest, case_nz_dblinput_fp8e4_2) { testTInsertNZDoubleInput<18, uint8_t, 129, 256, 256>(); }

// FP4 split remainder tests (3 NZ c0 blocks with SPLIT2 → partBurstNum=1, lastBurstNum=2)
TEST_F(TInsertTest, case_nz_twoinput_fp4e2m1_3) { testTInsertNZTwoInput<19, uint8_t, 8, 16, 96>(); }
TEST_F(TInsertTest, case_nz_twoinput_fp4e1m2_3) { testTInsertNZTwoInput<20, uint8_t, 8, 16, 96>(); }

// FP4 non-zero indexCol tests
template <int32_t testKey, int32_t SrcRows, int32_t SrcByteCols, int32_t DstRows, int32_t DstByteCols>
void testTInsertNZFp4Offset()
{
    constexpr size_t srcNzBytes = static_cast<size_t>(SrcRows) * SrcByteCols;
    constexpr size_t dstBytes = static_cast<size_t>(DstRows) * DstByteCols;
    testSingleSrc<uint8_t>(dstBytes + srcNzBytes, dstBytes, launchTInsertNZFp4Offset<testKey>);
}

TEST_F(TInsertTest, case_nz_fp4_offset_e2m1_col) { testTInsertNZFp4Offset<1, 16, 32, 16, 128>(); }
TEST_F(TInsertTest, case_nz_fp4_offset_e1m2_col) { testTInsertNZFp4Offset<2, 16, 32, 16, 128>(); }
TEST_F(TInsertTest, case_nz_fp4_offset_e2m1_rowcol) { testTInsertNZFp4Offset<3, 16, 32, 16, 128>(); }
TEST_F(TInsertTest, case_nz_fp4_offset_e1m2_rowcol) { testTInsertNZFp4Offset<4, 16, 32, 16, 128>(); }

template <
    int32_t testKey, typename dType, int32_t SrcRows, int32_t SrcCols, int32_t ValidRow, int32_t ValidCol,
    int32_t DstRows, int32_t DstCols>
void testTInsertCompactNullTLoad()
{
    constexpr size_t initBytes = static_cast<size_t>(DstRows) * DstCols * sizeof(dType);
    constexpr size_t srcBytes = static_cast<size_t>(SrcRows) * SrcCols * sizeof(dType);
    constexpr size_t dstBytes = static_cast<size_t>(DstRows) * DstCols * sizeof(dType);
    testSingleSrc<dType>(initBytes + srcBytes, dstBytes, launchTInsertCompactNullTLoad<testKey>);
}

template <int32_t testKey, typename dType, int32_t ValidRow, int32_t ValidCol, int32_t DstRows, int32_t DstCols>
void testTInsertCompactTMov(LaunchFn2 launch)
{
    constexpr size_t initBytes = static_cast<size_t>(DstRows) * DstCols * sizeof(dType);
    constexpr size_t srcBytes = static_cast<size_t>(ValidRow) * ValidCol * sizeof(dType);
    constexpr size_t dstBytes = static_cast<size_t>(DstRows) * DstCols * sizeof(dType);
    testSingleSrc<dType>(initBytes + srcBytes, dstBytes, launch);
}

TEST_F(TInsertTest, case_compact_null_tload_fp16_idx0_0)
{
    testTInsertCompactNullTLoad<1, uint16_t, 128, 64, 64, 32, 128, 128>();
}
TEST_F(TInsertTest, case_compact_null_tload_fp16_idx0_32)
{
    testTInsertCompactNullTLoad<2, uint16_t, 128, 64, 64, 32, 128, 128>();
}
TEST_F(TInsertTest, case_compact_null_tload_fp32_idx0_8)
{
    testTInsertCompactNullTLoad<3, float, 64, 32, 32, 16, 64, 64>();
}
TEST_F(TInsertTest, case_compact_null_tload_bf16_unaligned_idx0_16)
{
    testTInsertCompactNullTLoad<4, uint16_t, 128, 128, 80, 48, 128, 128>();
}

TEST_F(TInsertTest, case_compact_normal_tmov_fp16_idx0_0)
{
    testTInsertCompactTMov<1, uint16_t, 64, 32, 128, 128>(launchTInsertCompactNormalTMov<1>);
}
TEST_F(TInsertTest, case_compact_normal_tmov_fp16_idx0_32)
{
    testTInsertCompactTMov<2, uint16_t, 64, 32, 128, 128>(launchTInsertCompactNormalTMov<2>);
}
TEST_F(TInsertTest, case_compact_normal_tmov_fp32_idx0_8)
{
    testTInsertCompactTMov<3, float, 32, 16, 128, 64>(launchTInsertCompactNormalTMov<3>);
}
TEST_F(TInsertTest, case_compact_normal_tmov_bf16_idx0_16)
{
    testTInsertCompactTMov<4, uint16_t, 64, 48, 128, 128>(launchTInsertCompactNormalTMov<4>);
}

TEST_F(TInsertTest, case_compact_rowplusone_tmov_fp16_idx0_0)
{
    testTInsertCompactTMov<1, uint16_t, 64, 32, 128, 128>(launchTInsertCompactRowPlusOneTMov<1>);
}
TEST_F(TInsertTest, case_compact_rowplusone_tmov_fp16_idx0_32)
{
    testTInsertCompactTMov<2, uint16_t, 64, 32, 128, 128>(launchTInsertCompactRowPlusOneTMov<2>);
}
TEST_F(TInsertTest, case_compact_rowplusone_tmov_fp32_idx0_8)
{
    testTInsertCompactTMov<3, float, 32, 16, 128, 64>(launchTInsertCompactRowPlusOneTMov<3>);
}
TEST_F(TInsertTest, case_compact_rowplusone_tmov_bf16_idx0_16)
{
    testTInsertCompactTMov<4, uint16_t, 64, 48, 128, 128>(launchTInsertCompactRowPlusOneTMov<4>);
}

template <int ModeId, int TypeId>
void launchTInsertFp4OddValidCol(uint8_t* out, uint8_t* src, uint32_t validCol, void* stream);

template <int ModeId, int TypeId>
void testTInsertFp4OddValidCols()
{
    constexpr size_t dstBytes = 3 * 32 * 32;
    constexpr size_t srcPayloadBytes = 3 * 16 * 32;
    constexpr size_t totalSrcBytes = dstBytes + srcPayloadBytes;

    aclrtStream stream;
    aclrtCreateStream(&stream);

    std::vector<uint8_t> hSrc(totalSrcBytes, 0);
    std::vector<uint8_t> hOut(dstBytes, 0xCC);
    for (int blk = 0; blk < 3; ++blk) {
        for (int r = 0; r < 16; ++r) {
            for (int b = 0; b < 32; ++b) {
                hSrc[dstBytes + blk * 512 + r * 32 + b] =
                    static_cast<uint8_t>(0x11 + blk * 0x30 + ((r * 3 + b) % 0x2F));
            }
        }
    }

    uint8_t *dSrc = nullptr, *dOut = nullptr;
    aclrtMalloc((void**)&dSrc, totalSrcBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dOut, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dSrc, totalSrcBytes, hSrc.data(), totalSrcBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    for (uint32_t validCol : {1u, 65u, 129u}) {
        std::fill(hOut.begin(), hOut.end(), 0xCC);
        aclrtMemcpy(dOut, dstBytes, hOut.data(), dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        launchTInsertFp4OddValidCol<ModeId, TypeId>(dOut, dSrc, validCol, stream);
        EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        aclrtMemcpy(hOut.data(), dstBytes, dOut, dstBytes, ACL_MEMCPY_DEVICE_TO_HOST);

        const int expectedBlocks = static_cast<int>((validCol + 63) / 64);
        for (int blk = 0; blk < 3; ++blk) {
            for (int r = 0; r < 32; ++r) {
                for (int b = 0; b < 32; ++b) {
                    const uint8_t expected =
                        (blk < expectedBlocks && r < 16) ? hSrc[dstBytes + blk * 512 + r * 32 + b] : 0;
                    ASSERT_EQ(hOut[blk * 1024 + r * 32 + b], expected)
                        << "validCol=" << validCol << " blk=" << blk << " r=" << r << " b=" << b;
                }
            }
        }
    }

    aclrtFree(dSrc);
    aclrtFree(dOut);
    aclrtDestroyStream(stream);
}

TEST_F(TInsertTest, case_fp4_e2m1_nosplit_odd_validcol) { testTInsertFp4OddValidCols<0, 0>(); }
TEST_F(TInsertTest, case_fp4_e2m1_split2_odd_validcol) { testTInsertFp4OddValidCols<2, 0>(); }
TEST_F(TInsertTest, case_fp4_e2m1_split4_odd_validcol) { testTInsertFp4OddValidCols<4, 0>(); }
TEST_F(TInsertTest, case_fp4_e1m2_split2_odd_validcol) { testTInsertFp4OddValidCols<2, 1>(); }
TEST_F(TInsertTest, case_fp4_e1m2_split4_odd_validcol) { testTInsertFp4OddValidCols<4, 1>(); }

template <int CaseId>
void launchTInsertNDVecSubview(
    uint8_t* out, uint8_t* src, uint8_t* dstInit, uint16_t idxRow, uint16_t idxCol, void* stream);

template <int CaseId>
void launchTInsertNDVecDynamic(
    uint8_t* out, uint8_t* src, uint8_t* dstInit, uint32_t validRow, uint32_t validCol, uint16_t idxRow,
    uint16_t idxCol, void* stream);

template <
    typename ElemT, int CaseId, int SrcRows, int SrcCols, int ValidRows, int ValidCols, int DstRows, int DstCols,
    int SubRowOff = 0, int SubColOff = 0>
void verifyNDVecSubview(aclrtStream stream, std::initializer_list<std::pair<uint16_t, uint16_t>> offsets)
{
    constexpr size_t srcElems = static_cast<size_t>(SrcRows) * SrcCols;
    constexpr size_t dstElems = static_cast<size_t>(DstRows) * DstCols;
    constexpr size_t srcBytes = srcElems * sizeof(ElemT);
    constexpr size_t dstBytes = dstElems * sizeof(ElemT);

    std::vector<ElemT> hSrc(srcElems);
    std::vector<ElemT> hDstInit(dstElems);
    std::vector<ElemT> hOut(dstElems);
    for (int r = 0; r < SrcRows; ++r) {
        for (int c = 0; c < SrcCols; ++c) {
            if constexpr (std::is_same_v<ElemT, float>) {
                hSrc[r * SrcCols + c] = static_cast<float>(r * SrcCols + c + 1);
            } else if constexpr (std::is_same_v<ElemT, uint16_t>) {
                hSrc[r * SrcCols + c] = static_cast<uint16_t>(0x1000u + (r * SrcCols + c));
            } else {
                hSrc[r * SrcCols + c] = static_cast<ElemT>(1 + ((r * 37 + c * 13) % 100));
            }
        }
    }
    for (int r = 0; r < DstRows; ++r) {
        for (int c = 0; c < DstCols; ++c) {
            if constexpr (std::is_same_v<ElemT, float>) {
                hDstInit[r * DstCols + c] = -static_cast<float>(1000 + r * DstCols + c);
            } else if constexpr (std::is_same_v<ElemT, uint16_t>) {
                hDstInit[r * DstCols + c] = static_cast<uint16_t>(0xA000u + (r * DstCols + c));
            } else {
                hDstInit[r * DstCols + c] = static_cast<ElemT>(110 + ((r * 7 + c * 5) % 15));
            }
        }
    }

    uint8_t *dSrc = nullptr, *dDstInit = nullptr, *dOut = nullptr;
    aclrtMalloc((void**)&dSrc, srcBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dDstInit, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dOut, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dSrc, srcBytes, hSrc.data(), srcBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDstInit, dstBytes, hDstInit.data(), dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    for (auto [idxRow, idxCol] : offsets) {
        std::fill(hOut.begin(), hOut.end(), static_cast<ElemT>(0));
        aclrtMemcpy(dOut, dstBytes, hOut.data(), dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        launchTInsertNDVecSubview<CaseId>(dOut, dSrc, dDstInit, idxRow, idxCol, stream);
        EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        aclrtMemcpy(hOut.data(), dstBytes, dOut, dstBytes, ACL_MEMCPY_DEVICE_TO_HOST);

        for (int r = 0; r < DstRows; ++r) {
            for (int c = 0; c < DstCols; ++c) {
                const bool inWindow = (r >= idxRow && r < idxRow + ValidRows && c >= idxCol && c < idxCol + ValidCols);
                const ElemT expected = inWindow ? hSrc[(SubRowOff + r - idxRow) * SrcCols + (SubColOff + c - idxCol)] :
                                                  hDstInit[r * DstCols + c];
                ASSERT_EQ(hOut[r * DstCols + c], expected)
                    << "CaseId=" << CaseId << " idx=(" << idxRow << "," << idxCol << ") pos=(" << r << "," << c << ")";
            }
        }
    }

    aclrtFree(dSrc);
    aclrtFree(dDstInit);
    aclrtFree(dOut);
}

template <int CaseId, int SrcRows, int SrcCols, int DstRows, int DstCols>
void verifyNDVecDynamic(aclrtStream stream, std::initializer_list<std::array<uint32_t, 4>> specs)
{
    constexpr size_t srcElems = static_cast<size_t>(SrcRows) * SrcCols;
    constexpr size_t dstElems = static_cast<size_t>(DstRows) * DstCols;
    constexpr size_t srcBytes = srcElems * sizeof(float);
    constexpr size_t dstBytes = dstElems * sizeof(float);

    std::vector<float> hSrc(srcElems);
    std::vector<float> hDstInit(dstElems);
    std::vector<float> hOut(dstElems);
    for (int r = 0; r < SrcRows; ++r) {
        for (int c = 0; c < SrcCols; ++c) {
            hSrc[r * SrcCols + c] = static_cast<float>(r * SrcCols + c + 1);
        }
    }
    for (int r = 0; r < DstRows; ++r) {
        for (int c = 0; c < DstCols; ++c) {
            hDstInit[r * DstCols + c] = -static_cast<float>(1000 + r * DstCols + c);
        }
    }

    uint8_t *dSrc = nullptr, *dDstInit = nullptr, *dOut = nullptr;
    aclrtMalloc((void**)&dSrc, srcBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dDstInit, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dOut, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dSrc, srcBytes, hSrc.data(), srcBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dDstInit, dstBytes, hDstInit.data(), dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    for (auto spec : specs) {
        const uint32_t vr = spec[0];
        const uint32_t vc = spec[1];
        const uint16_t ir = static_cast<uint16_t>(spec[2]);
        const uint16_t ic = static_cast<uint16_t>(spec[3]);
        std::fill(hOut.begin(), hOut.end(), 0.0f);
        aclrtMemcpy(dOut, dstBytes, hOut.data(), dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        launchTInsertNDVecDynamic<CaseId>(dOut, dSrc, dDstInit, vr, vc, ir, ic, stream);
        EXPECT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        aclrtMemcpy(hOut.data(), dstBytes, dOut, dstBytes, ACL_MEMCPY_DEVICE_TO_HOST);

        for (int r = 0; r < DstRows; ++r) {
            for (int c = 0; c < DstCols; ++c) {
                const bool inWindow =
                    (vr > 0 && vc > 0 && r >= ir && r < static_cast<int>(ir + vr) && c >= ic &&
                     c < static_cast<int>(ic + vc));
                const float expected = inWindow ? hSrc[(r - ir) * SrcCols + (c - ic)] : hDstInit[r * DstCols + c];
                ASSERT_EQ(hOut[r * DstCols + c], expected)
                    << "CaseId=" << CaseId << " valid=(" << vr << "," << vc << ") idx=(" << ir << "," << ic << ") pos=("
                    << r << "," << c << ")";
            }
        }
    }

    aclrtFree(dSrc);
    aclrtFree(dDstInit);
    aclrtFree(dOut);
}

TEST_F(TInsertTest, case_nd_vec_subview_fp32_8x8)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);
    verifyNDVecSubview<float, 1, 32, 32, 8, 8, 16, 16>(stream, {{0, 0}, {4, 8}, {5, 3}});
    verifyNDVecSubview<float, 2, 32, 32, 8, 8, 16, 16, 24, 24>(stream, {{0, 0}, {5, 3}});
    aclrtDestroyStream(stream);
}

TEST_F(TInsertTest, case_nd_vec_subview_fp32_8x5)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);
    verifyNDVecSubview<float, 3, 32, 32, 8, 5, 16, 16>(stream, {{0, 0}, {4, 8}, {8, 11}});
    verifyNDVecSubview<float, 4, 32, 32, 8, 5, 16, 16, 24, 24>(stream, {{0, 0}, {8, 11}});
    aclrtDestroyStream(stream);
}

TEST_F(TInsertTest, case_nd_vec_subview_fp32_boundary_and_scalar)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);
    verifyNDVecSubview<float, 5, 32, 32, 16, 16, 16, 16>(stream, {{0, 0}});
    verifyNDVecSubview<float, 6, 32, 32, 1, 1, 16, 16>(stream, {{0, 0}, {5, 7}, {15, 15}});
    aclrtDestroyStream(stream);
}

TEST_F(TInsertTest, case_nd_vec_subview_dtypes_and_multirepeat)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);
    verifyNDVecSubview<uint16_t, 7, 32, 32, 8, 8, 16, 16>(stream, {{0, 0}, {4, 3}});
    verifyNDVecSubview<uint16_t, 8, 32, 32, 8, 16, 16, 16>(stream, {{4, 0}});
    verifyNDVecSubview<uint16_t, 9, 32, 32, 8, 5, 16, 16>(stream, {{0, 0}, {3, 5}});
    verifyNDVecSubview<uint16_t, 10, 32, 32, 1, 1, 16, 16>(stream, {{15, 15}});
    verifyNDVecSubview<int8_t, 11, 64, 64, 8, 32, 32, 32>(stream, {{4, 0}});
    verifyNDVecSubview<int8_t, 12, 64, 64, 8, 5, 32, 32>(stream, {{0, 0}, {3, 7}});
    verifyNDVecSubview<int8_t, 13, 64, 64, 1, 1, 32, 32>(stream, {{31, 31}});
    verifyNDVecSubview<uint8_t, 14, 64, 64, 8, 5, 32, 32>(stream, {{0, 0}, {3, 7}});
    verifyNDVecSubview<uint16_t, 15, 16, 256, 4, 136, 8, 160>(stream, {{2, 0}, {2, 5}});
    verifyNDVecSubview<uint8_t, 16, 16, 64, 8, 32, 16, 32>(stream, {{4, 0}});
    aclrtDestroyStream(stream);
}

TEST_F(TInsertTest, case_nd_vec_dynamic_and_zero)
{
    aclrtStream stream;
    aclrtCreateStream(&stream);
    verifyNDVecDynamic<1, 16, 16, 16, 16>(
        stream, {{8, 8, 0, 0},
                 {8, 5, 0, 0},
                 {8, 5, 4, 8},
                 {8, 5, 8, 11},
                 {1, 1, 0, 0},
                 {1, 1, 15, 15},
                 {0, 8, 0, 0},
                 {8, 0, 0, 0},
                 {0, 0, 0, 0},
                 {8, 0, 3, 5}});
    verifyNDVecDynamic<2, 32, 16, 16, 16>(stream, {{8, 8, 0, 0}, {8, 5, 4, 8}, {8, 5, 8, 11}, {8, 0, 0, 0}});
    verifyNDVecDynamic<3, 16, 32, 16, 16>(
        stream, {{8, 5, 0, 0}, {8, 5, 4, 8}, {8, 5, 8, 11}, {1, 5, 15, 11}, {0, 5, 0, 0}});
    aclrtDestroyStream(stream);
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    testing::AddGlobalTestEnvironment(new AclEnv());
    return RUN_ALL_TESTS();
}
