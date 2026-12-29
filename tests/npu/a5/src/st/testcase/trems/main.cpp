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
#include <gtest/gtest.h>
#include <acl/acl.h>

using namespace std;
using namespace PtoTestCommon;

template <
    typename T, int dstTileRow, int dstTileCol, int srcTileRow, int srcTileCol, int validRow, int validCol,
    bool highPrecision = false>
void LaunchTRemS(T* out, T* src, T scalar, void* stream);

template <
    int dstTileRow, int dstTileCol, int srcTileRow, int srcTileCol, int validRow, int validCol,
    bool highPrecision = false>
void LaunchTRemSHalf(aclFloat16* out, aclFloat16* src, aclFloat16 scalar, void* stream);

template <typename T, int tileRow, int tileCol, int validRow, int validCol>
void LaunchTRemSInplace(T* out, T* src, T scalar, void* stream);

class TREMSTest : public testing::Test {
public:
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
    typename T, int dstTileRow, int dstTileCol, int srcTileRow, int srcTileCol, int validRow, int validCol,
    bool isHalf = false, bool highPrecision = false>
inline void TRemSTestFramework()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    aclrtStream stream;
    aclrtCreateStream(&stream);

    size_t dstByteSize = dstTileRow * dstTileCol * sizeof(T);
    size_t srcByteSize = srcTileRow * srcTileCol * sizeof(T);
    size_t scalarByteSize = sizeof(T);
    T* dstHost;
    T* srcHost;
    T* dstDevice;
    T* srcDevice;
    T scalar;

    aclrtMallocHost((void**)(&dstHost), dstByteSize);
    aclrtMallocHost((void**)(&srcHost), srcByteSize);

    aclrtMalloc((void**)&dstDevice, dstByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcByteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dstDevice, dstByteSize, 0, dstByteSize);

    ReadFile(GetGoldenDir() + "/input.bin", srcByteSize, srcHost, srcByteSize);
    ReadFile(GetGoldenDir() + "/divider.bin", scalarByteSize, &scalar, scalarByteSize);

    aclrtMemcpy(srcDevice, srcByteSize, srcHost, srcByteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if constexpr (isHalf) {
        LaunchTRemSHalf<dstTileRow, dstTileCol, srcTileRow, srcTileCol, validRow, validCol, highPrecision>(
            dstDevice, srcDevice, scalar, stream);
    } else {
        LaunchTRemS<T, dstTileRow, dstTileCol, srcTileRow, srcTileCol, validRow, validCol, highPrecision>(
            dstDevice, srcDevice, scalar, stream);
    }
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

    std::vector<T> golden(dstByteSize / sizeof(T));
    std::vector<T> devFinal(dstByteSize / sizeof(T));
    ReadFile(GetGoldenDir() + "/golden.bin", dstByteSize, golden.data(), dstByteSize);
    ReadFile(GetGoldenDir() + "/output.bin", dstByteSize, devFinal.data(), dstByteSize);

    bool res;
    if constexpr (isHalf) {
        std::vector<float> goldenFloat(golden.size());
        std::vector<float> actualFloat(devFinal.size());
        for (size_t i = 0; i < golden.size(); ++i) {
            goldenFloat[i] = aclFloat16ToFloat(golden[i]);
            actualFloat[i] = aclFloat16ToFloat(devFinal[i]);
        }
        res = ResultCmp(goldenFloat, actualFloat, 0.001f);
    } else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
        res = ResultCmpExact(golden, devFinal.data());
    } else {
        res = ResultCmp<T>(golden, devFinal, 0.001f);
    }
    EXPECT_TRUE(res);
}

template <typename T, int tileRow, int tileCol, int validRow, int validCol>
void TRemSInplaceTestFramework()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    aclrtStream stream;
    aclrtCreateStream(&stream);

    size_t byteSize = tileRow * tileCol * sizeof(T);
    T* dstHost;
    T* dstDevice;
    T scalar;

    aclrtMallocHost((void**)(&dstHost), byteSize);
    aclrtMalloc((void**)&dstDevice, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input.bin", byteSize, dstHost, byteSize);
    size_t scalarSize = sizeof(T);
    ReadFile(GetGoldenDir() + "/divider.bin", scalarSize, &scalar, sizeof(T));

    aclrtMemcpy(dstDevice, byteSize, dstHost, byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchTRemSInplace<T, tileRow, tileCol, validRow, validCol>(dstDevice, dstDevice, scalar, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, byteSize, dstDevice, byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output.bin", dstHost, byteSize);

    aclrtFree(dstDevice);
    aclrtFreeHost(dstHost);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(byteSize / sizeof(T));
    std::vector<T> devFinal(byteSize / sizeof(T));
    ReadFile(GetGoldenDir() + "/golden.bin", byteSize, golden.data(), byteSize);
    ReadFile(GetGoldenDir() + "/output.bin", byteSize, devFinal.data(), byteSize);

    bool res;
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
        res = ResultCmpExact(golden, devFinal.data());
    } else {
        res = ResultCmp<T>(golden, devFinal, 0.001f);
    }
    EXPECT_TRUE(res);
}

TEST_F(TREMSTest, case1) { TRemSTestFramework<float, 32, 128, 32, 128, 32, 64>(); }

TEST_F(TREMSTest, case2) { TRemSTestFramework<aclFloat16, 63, 128, 63, 128, 63, 64, true>(); }

TEST_F(TREMSTest, case3) { TRemSTestFramework<int32_t, 31, 256, 31, 256, 31, 128>(); }

TEST_F(TREMSTest, case4) { TRemSTestFramework<int16_t, 15, 192, 15, 192, 15, 192>(); }

TEST_F(TREMSTest, case5) { TRemSTestFramework<float, 7, 512, 7, 512, 7, 448>(); }

TEST_F(TREMSTest, case6) { TRemSTestFramework<float, 256, 32, 256, 32, 256, 31>(); }

TEST_F(TREMSTest, caseHP1) { TRemSTestFramework<float, 64, 64, 64, 64, 64, 64, false, true>(); }

TEST_F(TREMSTest, case_hp_sign) { TRemSTestFramework<float, 64, 64, 64, 64, 64, 64, false, true>(); }

TEST_F(TREMSTest, case_hp_sign_neg) { TRemSTestFramework<float, 64, 64, 64, 64, 64, 64, false, true>(); }

TEST_F(TREMSTest, caseHP2) { TRemSTestFramework<float, 64, 64, 64, 64, 64, 61, false, true>(); }
TEST_F(TREMSTest, case_int64_4x16) { TRemSTestFramework<int64_t, 4, 16, 4, 16, 4, 16>(); }
TEST_F(TREMSTest, case_uint64_4x16) { TRemSTestFramework<uint64_t, 4, 16, 4, 16, 4, 16>(); }
TEST_F(TREMSTest, case_uint64_zero_divisor_4x16) { TRemSTestFramework<uint64_t, 4, 16, 4, 16, 4, 16>(); }
TEST_F(TREMSTest, case_int64_4x64) { TRemSTestFramework<int64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_uint64_4x64) { TRemSTestFramework<uint64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_1x10912) { TRemSTestFramework<int64_t, 1, 10912, 1, 10912, 1, 10912>(); }
TEST_F(TREMSTest, case_uint64_1x10912) { TRemSTestFramework<uint64_t, 1, 10912, 1, 10912, 1, 10912>(); }
TEST_F(TREMSTest, case_int64_4x32_inplace) { TRemSInplaceTestFramework<int64_t, 4, 32, 4, 32>(); }
TEST_F(TREMSTest, case_uint64_4x32_inplace) { TRemSInplaceTestFramework<uint64_t, 4, 32, 4, 32>(); }
TEST_F(TREMSTest, case_int64_1x1024_inplace) { TRemSInplaceTestFramework<int64_t, 1, 1024, 1, 1024>(); }
TEST_F(TREMSTest, case_int64_4x64_40_inplace) { TRemSInplaceTestFramework<int64_t, 4, 64, 4, 40>(); }
TEST_F(TREMSTest, case_int64_1x2048_2045_inplace) { TRemSInplaceTestFramework<int64_t, 1, 2048, 1, 2045>(); }
TEST_F(TREMSTest, case_int64_floor_positive_divisor_4x64) { TRemSTestFramework<int64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_floor_negative_divisor_4x64) { TRemSTestFramework<int64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_floor_minus_one_divisor_4x64) { TRemSTestFramework<int64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_floor_min_divisor_4x64) { TRemSTestFramework<int64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_floor_large_divisor_4x64) { TRemSTestFramework<int64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_zero_divisor_4x64) { TRemSTestFramework<int64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_floor_negative_divisor_4x64_40_inplace)
{
    TRemSInplaceTestFramework<int64_t, 4, 64, 4, 40>();
}
TEST_F(TREMSTest, case_uint64_one_divisor_4x64) { TRemSTestFramework<uint64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_uint64_high_bit_divisor_4x64) { TRemSTestFramework<uint64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_uint64_max_divisor_4x64) { TRemSTestFramework<uint64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_uint64_large_divisor_4x64) { TRemSTestFramework<uint64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_uint64_zero_divisor_4x64) { TRemSTestFramework<uint64_t, 4, 64, 4, 64, 4, 64>(); }
TEST_F(TREMSTest, case_int64_zero_divisor_4x64_40_inplace) { TRemSInplaceTestFramework<int64_t, 4, 64, 4, 40>(); }
TEST_F(TREMSTest, case_uint64_zero_divisor_4x64_40_inplace) { TRemSInplaceTestFramework<uint64_t, 4, 64, 4, 40>(); }
