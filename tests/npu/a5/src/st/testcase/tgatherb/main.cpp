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
#include "acl/acl.h"
#include <cstring>
#include <gtest/gtest.h>

using namespace std;
using namespace PtoTestCommon;

class TGATHERBTest : public testing::Test {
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

template <
    typename T, uint64_t dstS1, uint64_t dstS0, uint64_t offsetS1, uint64_t offsetS0, uint64_t srcS1, uint64_t srcS0>
void LaunchTGatherB(T* out, T* src, uint32_t* offset, void* stream);

template <
    typename T, uint64_t dstS1, uint64_t dstS0, uint64_t offsetS1, uint64_t offsetS0, uint64_t srcS1, uint64_t srcS0>
void test_tgatherb()
{
    size_t dstFileSize = dstS1 * dstS0 * sizeof(T);
    size_t srcFileSize = srcS1 * srcS0 * sizeof(T);
    size_t offsetFileSize = offsetS1 * offsetS0 * 4;

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *srcHost, *dstDevice, *srcDevice;
    uint32_t *offsetHost, *offsetDevice;

    aclrtMallocHost((void**)(&dstHost), dstFileSize);
    aclrtMallocHost((void**)(&srcHost), srcFileSize);
    aclrtMallocHost((void**)(&offsetHost), offsetFileSize);

    aclrtMalloc((void**)&dstDevice, dstFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&offsetDevice, offsetFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/x.bin", srcFileSize, srcHost, srcFileSize);
    ReadFile(GetGoldenDir() + "/offset.bin", offsetFileSize, offsetHost, offsetFileSize);

    aclrtMemcpy(srcDevice, srcFileSize, srcHost, srcFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(offsetDevice, offsetFileSize, offsetHost, offsetFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchTGatherB<T, dstS1, dstS0, offsetS1, offsetS0, srcS1, srcS0>(dstDevice, srcDevice, offsetDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstFileSize, dstDevice, dstFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, dstFileSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFree(offsetDevice);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(offsetHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(dstFileSize / sizeof(T));
    std::vector<T> devFinal(dstFileSize / sizeof(T));
    ReadFile(GetGoldenDir() + "/golden.bin", dstFileSize, golden.data(), dstFileSize);
    ReadFile(GetGoldenDir() + "/output.bin", dstFileSize, devFinal.data(), dstFileSize);

    bool ret = ResultCmp<T>(golden, devFinal, 0.001f);

    EXPECT_TRUE(ret);
}

TEST_F(TGATHERBTest, case_float_2x128_2x16_2x128) { test_tgatherb<float, 2, 128, 2, 16, 2, 128>(); }
TEST_F(TGATHERBTest, case_int32_2x128_2x16_2x128) { test_tgatherb<int32_t, 2, 128, 2, 16, 2, 128>(); }
TEST_F(TGATHERBTest, case_uint32_2x128_2x16_2x128) { test_tgatherb<uint32_t, 2, 128, 2, 16, 2, 128>(); }
TEST_F(TGATHERBTest, case_int16_1x32768_1x2048_1x32768) { test_tgatherb<int16_t, 1, 32768, 1, 2048, 1, 32768>(); }
TEST_F(TGATHERBTest, case_uint16_257x128_257x8_257x128) { test_tgatherb<uint16_t, 257, 128, 257, 8, 257, 128>(); }
TEST_F(TGATHERBTest, case_int8_2x256_2x8_2x256) { test_tgatherb<int8_t, 2, 256, 2, 8, 2, 256>(); }
TEST_F(TGATHERBTest, case_int8_2x32768_2x1024_2x32768) { test_tgatherb<int8_t, 2, 32768, 2, 1024, 2, 32768>(); }
TEST_F(TGATHERBTest, case_uint8_2x32768_2x1024_2x32768) { test_tgatherb<uint8_t, 2, 32768, 2, 1024, 2, 32768>(); }

template <typename T, uint64_t dstS1, uint64_t dstS0, uint64_t offsetS1, uint64_t offsetS0>
void LaunchTGatherBDynamic(T* out, T* src, uint32_t* offset, uint32_t validRow, uint32_t validCol, void* stream);

template <typename T, uint64_t dstS1, uint64_t dstS0, uint64_t offsetS1, uint64_t offsetS0>
void test_tgatherb_dynamic_zero(uint32_t validRow, uint32_t validCol)
{
    const size_t dataBytes = dstS1 * dstS0 * sizeof(T);
    const size_t offsetBytes = offsetS1 * offsetS0 * sizeof(uint32_t);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *srcHost, *dstDevice, *srcDevice;
    uint32_t *offsetHost, *offsetDevice;

    aclrtMallocHost((void**)(&dstHost), dataBytes);
    aclrtMallocHost((void**)(&srcHost), dataBytes);
    aclrtMallocHost((void**)(&offsetHost), offsetBytes);

    aclrtMalloc((void**)&dstDevice, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&offsetDevice, offsetBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    std::memset(dstHost, 0x5A, dataBytes);
    for (size_t i = 0; i < dstS1 * dstS0; ++i) {
        srcHost[i] = static_cast<T>(i & 0x7F);
    }
    std::memset(offsetHost, 0, offsetBytes);

    aclrtMemcpy(dstDevice, dataBytes, dstHost, dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(srcDevice, dataBytes, srcHost, dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(offsetDevice, offsetBytes, offsetHost, offsetBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    LaunchTGatherBDynamic<T, dstS1, dstS0, offsetS1, offsetS0>(
        dstDevice, srcDevice, offsetDevice, validRow, validCol, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dataBytes, dstDevice, dataBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    for (size_t i = 0; i < dstS1 * dstS0; ++i) {
        EXPECT_EQ(dstHost[i], static_cast<T>(0x5A));
    }

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFree(offsetDevice);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(offsetHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
}

TEST_F(TGATHERBTest, case_int8_dynamic_rowwise_zero_col) { test_tgatherb_dynamic_zero<int8_t, 1, 512, 1, 16>(1, 0); }
TEST_F(TGATHERBTest, case_int8_dynamic_colwise_zero_col) { test_tgatherb_dynamic_zero<int8_t, 2, 256, 2, 8>(2, 0); }
TEST_F(TGATHERBTest, case_int8_dynamic_colwise_zero_row) { test_tgatherb_dynamic_zero<int8_t, 2, 256, 2, 8>(0, 32); }
