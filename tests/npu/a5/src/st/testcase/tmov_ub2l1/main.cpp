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
#include <gtest/gtest.h>

using namespace std;
using namespace PtoTestCommon;

template <int32_t testKey>
void launchTmovUb2l1(uint64_t* out, uint64_t* src, void* stream);

class TMovUb2l1Test : public testing::Test {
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

template <int32_t testKey, typename dType>
void testTMovUb2L1(int32_t srcRows, int32_t srcCols, int32_t dstRows, int32_t dstCols)
{
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    size_t srcByteSize = srcRows * srcCols * sizeof(dType);
    size_t dstByteSize = dstRows * dstCols * sizeof(dType);
    uint64_t *dstHost, *srcHost, *dstDevice, *srcDevice;

    aclrtMallocHost((void**)(&dstHost), dstByteSize);
    aclrtMallocHost((void**)(&srcHost), srcByteSize);
    aclrtMalloc((void**)&dstDevice, dstByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcByteSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input_arr.bin", srcByteSize, srcHost, srcByteSize);
    aclrtMemset(dstDevice, dstByteSize, 0, dstByteSize);
    aclrtMemcpy(srcDevice, srcByteSize, srcHost, srcByteSize, ACL_MEMCPY_HOST_TO_DEVICE);

    launchTmovUb2l1<testKey>(dstDevice, srcDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstByteSize, dstDevice, dstByteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output.bin", dstHost, dstByteSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<dType> golden(dstByteSize / sizeof(dType));
    std::vector<dType> devFinal(dstByteSize / sizeof(dType));
    ReadFile(GetGoldenDir() + "/golden_output.bin", dstByteSize, golden.data(), dstByteSize);
    ReadFile(GetGoldenDir() + "/output.bin", dstByteSize, devFinal.data(), dstByteSize);
    bool ret = ResultCmp(golden, devFinal, 0.001f);
    EXPECT_TRUE(ret);
}

TEST_F(TMovUb2l1Test, case1) { testTMovUb2L1<1, uint16_t>(16, 32, 16, 32); }

TEST_F(TMovUb2l1Test, case2) { testTMovUb2L1<2, uint16_t>(64, 256, 64, 256); }

TEST_F(TMovUb2l1Test, case3) { testTMovUb2L1<3, float>(48, 72, 48, 72); }

TEST_F(TMovUb2l1Test, case4) { testTMovUb2L1<4, float>(96, 8, 96, 8); }

TEST_F(TMovUb2l1Test, case5) { testTMovUb2L1<5, int8_t>(32, 512, 32, 512); }

TEST_F(TMovUb2l1Test, case6) { testTMovUb2L1<6, int8_t>(64, 96, 64, 96); }

TEST_F(TMovUb2l1Test, case7) { testTMovUb2L1<7, uint16_t>(64, 64, 48, 48); }

TEST_F(TMovUb2l1Test, case8) { testTMovUb2L1<8, float>(128, 128, 64, 64); }

TEST_F(TMovUb2l1Test, case9) { testTMovUb2L1<9, int8_t>(256, 256, 32, 32); }

TEST_F(TMovUb2l1Test, case10) { testTMovUb2L1<10, uint8_t>(16, 64, 16, 64); }

TEST_F(TMovUb2l1Test, case11) { testTMovUb2L1<11, uint8_t>(64, 96, 32, 64); }

TEST_F(TMovUb2l1Test, case12) { testTMovUb2L1<12, uint16_t>(64, 64, 48, 48); }

TEST_F(TMovUb2l1Test, case13) { testTMovUb2L1<13, int8_t>(64, 64, 48, 32); }

TEST_F(TMovUb2l1Test, case14) { testTMovUb2L1<14, float>(64, 64, 48, 48); }

TEST_F(TMovUb2l1Test, case15) { testTMovUb2L1<15, uint8_t>(64, 128, 48, 64); }

TEST_F(TMovUb2l1Test, case16) { testTMovUb2L1<16, uint16_t>(4096, 32, 4096, 32); }

TEST_F(TMovUb2l1Test, case17) { testTMovUb2L1<17, float>(64, 256, 64, 256); }

TEST_F(TMovUb2l1Test, case18) { testTMovUb2L1<18, uint16_t>(16, 512, 16, 512); }

TEST_F(TMovUb2l1Test, case19) { testTMovUb2L1<19, uint16_t>(64, 128, 32, 64); }

TEST_F(TMovUb2l1Test, case20) { testTMovUb2L1<20, float>(32, 64, 32, 64); }

TEST_F(TMovUb2l1Test, case21) { testTMovUb2L1<21, float>(32, 64, 32, 64); }

TEST_F(TMovUb2l1Test, case22) { testTMovUb2L1<22, int8_t>(16, 512, 64, 256); }
