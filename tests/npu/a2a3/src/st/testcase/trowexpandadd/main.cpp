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

template <typename T, int validRow, int validCol, int Row, int Col, bool src0eqdst, bool inspectAdjacent = false>
void launchTRowExpandAdd(T* out, T* src0, T* src1, void* stream);

template <typename T, int validRow, int validCol, int Row, int Col, bool src0eqdst>
void launchTRowExpandAdd2(T* out, T* src0, T* src1, void* stream);

template <typename T, int validRow, int validCol, int Row, int Col, bool src0eqdst>
void launchTRowExpandAdd3(T* out, T* src0, T* src1, void* stream);

class TROWEXPANDADDTest : public testing::Test {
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
    typename T, int validRow, int validCol, int Row, int Col, bool src0eqdst, bool isRowMajor, bool declTmp = false,
    bool inspectAdjacent = false>
void test_trowexpandadd()
{
    size_t src0FileSize = Row * Col * sizeof(T);
    size_t src1FileSize = ((validRow * sizeof(T) + 31) / 32) * 32;
    if (isRowMajor) {
        src1FileSize = Row * 32;
    }
    size_t dstFileSize = src0FileSize + (inspectAdjacent ? 8 * Col * sizeof(T) : 0);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *src0Host, *src1Host;
    T *dstDevice, *src0Device, *src1Device;

    aclrtMallocHost((void**)(&dstHost), dstFileSize);
    aclrtMallocHost((void**)(&src0Host), src0FileSize);
    aclrtMallocHost((void**)(&src1Host), src1FileSize);

    aclrtMalloc((void**)&dstDevice, dstFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0Device, src0FileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, src1FileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input1.bin", src0FileSize, src0Host, src0FileSize);
    ReadFile(GetGoldenDir() + "/input2.bin", src1FileSize, src1Host, src1FileSize);
    // ReadFile clamps its size& argument to the actual file size; the golden input only holds
    // the valid region, so keep the pristine clamped-compare semantics for non-adjacent cases
    // (otherwise the D2H copy and golden comparison would cover tile padding and fail).
    if (!inspectAdjacent) {
        dstFileSize = src0FileSize;
    }

    aclrtMemcpy(src0Device, src0FileSize, src0Host, src0FileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, src1FileSize, src1Host, src1FileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if (inspectAdjacent) {
        aclrtMemset(dstDevice, dstFileSize, 0, dstFileSize);
    }
    if (declTmp) {
        launchTRowExpandAdd3<T, validRow, validCol, Row, Col, src0eqdst>(dstDevice, src0Device, src1Device, stream);
    } else if (isRowMajor) {
        launchTRowExpandAdd2<T, validRow, validCol, Row, Col, src0eqdst>(dstDevice, src0Device, src1Device, stream);
    } else {
        launchTRowExpandAdd<T, validRow, validCol, Row, Col, src0eqdst, inspectAdjacent>(
            dstDevice, src0Device, src1Device, stream);
    }

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstFileSize, dstDevice, dstFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, dstFileSize);

    aclrtFree(dstDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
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

TEST_F(TROWEXPANDADDTest, case1) { test_trowexpandadd<float, 16, 16, 16, 16, true, false>(); }

TEST_F(TROWEXPANDADDTest, case2) { test_trowexpandadd<float, 16, 16, 32, 32, true, false>(); }
TEST_F(TROWEXPANDADDTest, case3) { test_trowexpandadd<aclFloat16, 16, 16, 16, 16, true, false>(); }

TEST_F(TROWEXPANDADDTest, case4) { test_trowexpandadd<aclFloat16, 16, 16, 32, 32, true, false>(); }
TEST_F(TROWEXPANDADDTest, case5) { test_trowexpandadd<float, 1, 16384, 1, 16384, true, false>(); }

TEST_F(TROWEXPANDADDTest, case6) { test_trowexpandadd<float, 2048, 1, 2048, 8, true, false>(); }

TEST_F(TROWEXPANDADDTest, case7) { test_trowexpandadd<float, 16, 16, 16, 16, true, true>(); }

TEST_F(TROWEXPANDADDTest, case8) { test_trowexpandadd<float, 16, 16, 32, 32, true, true>(); }
TEST_F(TROWEXPANDADDTest, case9) { test_trowexpandadd<aclFloat16, 16, 16, 16, 16, true, true>(); }

TEST_F(TROWEXPANDADDTest, case10) { test_trowexpandadd<aclFloat16, 16, 16, 32, 32, true, true>(); }
TEST_F(TROWEXPANDADDTest, case11) { test_trowexpandadd<float, 1, 16384, 1, 16384, true, true>(); }

TEST_F(TROWEXPANDADDTest, case12) { test_trowexpandadd<float, 2048, 1, 2048, 8, true, true>(); }

TEST_F(TROWEXPANDADDTest, case13) { test_trowexpandadd<float, 16, 16, 16, 16, false, false>(); }

TEST_F(TROWEXPANDADDTest, case14) { test_trowexpandadd<float, 16, 16, 16, 16, false, true>(); }

TEST_F(TROWEXPANDADDTest, case15) { test_trowexpandadd<float, 16, 16, 32, 32, true, false, true>(); }

TEST_F(TROWEXPANDADDTest, case16) { test_trowexpandadd<aclFloat16, 16, 16, 16, 16, true, false, true>(); }

TEST_F(TROWEXPANDADDTest, case17) { test_trowexpandadd<float, 1, 16384, 1, 16384, true, false, true>(); }

TEST_F(TROWEXPANDADDTest, case18) { test_trowexpandadd<float, 2048, 1, 2048, 8, true, false, true>(); }

TEST_F(TROWEXPANDADDTest, case19) { test_trowexpandadd<int32_t, 16, 16, 16, 16, true, false>(); }

TEST_F(TROWEXPANDADDTest, case20) { test_trowexpandadd<int32_t, 16, 16, 16, 16, true, true>(); }

TEST_F(TROWEXPANDADDTest, case21) { test_trowexpandadd<int16_t, 16, 16, 16, 16, true, false>(); }

TEST_F(TROWEXPANDADDTest, case22) { test_trowexpandadd<int16_t, 16, 16, 16, 16, true, true>(); }

TEST_F(TROWEXPANDADDTest, case23) { test_trowexpandadd<float, 473, 16, 473, 16, true, false, false, true>(); }
