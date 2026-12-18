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

template <
    int format, typename T, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0,
    int gWholeShape1, int gWholeShape2, int gWholeShape3, int gWholeShape4>
void LaunchTStore(T* out, T* src0, void* stream);
template <
    int format, typename T, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4, int gWholeShape0,
    int gWholeShape1, int gWholeShape2, int gWholeShape3, int gWholeShape4>
void LaunchTStoreB4(T* out, T* src0, void* stream);

template <int Rows, int Width, int Pitch, bool Dynamic, typename T>
void LaunchTStorePackedRows(T* out, T* src, void* stream);
void LaunchTStorePitched(uint16_t* out, uint16_t* src, void* stream);
#ifndef _DEBUG
void LaunchTStoreGuards(float* out, float* src, void* stream);
#endif

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    std::string fullPath = "../" + suiteName + "." + caseName;
    return fullPath;
}

class TStoreTest : public testing::Test {
protected:
    void SetUp() override
    {
        ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
        initialized = true;
        ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
        deviceSet = true;
        ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
    }

    void TearDown() override
    {
        if (dstDevice) {
            EXPECT_EQ(aclrtFree(dstDevice), ACL_SUCCESS);
        }
        if (srcDevice) {
            EXPECT_EQ(aclrtFree(srcDevice), ACL_SUCCESS);
        }
        if (stream) {
            EXPECT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
        }
        if (deviceSet) {
            EXPECT_EQ(aclrtResetDevice(0), ACL_SUCCESS);
        }
        if (initialized) {
            EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
        }
    }

    template <typename DataType>
    void runTStore(size_t elements, void (*launch)(DataType*, DataType*, void*), bool exact = false)
    {
        const size_t dataSize = elements * sizeof(DataType);
        const auto dir = GetGoldenDir();
        std::vector<DataType> input(elements), golden(elements), output(elements);
        size_t bytesRead = 0;
        ASSERT_TRUE(ReadFile(dir + "/input.bin", bytesRead, input.data(), dataSize));
        ASSERT_EQ(bytesRead, dataSize);
        ASSERT_TRUE(ReadFile(dir + "/golden.bin", bytesRead, golden.data(), dataSize));
        ASSERT_EQ(bytesRead, dataSize);

        ASSERT_EQ(aclrtMalloc(&dstDevice, dataSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
        ASSERT_EQ(aclrtMalloc(&srcDevice, dataSize, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemset(dstDevice, dataSize, 0, dataSize), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(srcDevice, dataSize, input.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        launch(static_cast<DataType*>(dstDevice), static_cast<DataType*>(srcDevice), stream);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(output.data(), dataSize, dstDevice, dataSize, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);

        EXPECT_TRUE(WriteFile(dir + "/output.bin", output.data(), dataSize));
        if (exact) {
            EXPECT_EQ(output, golden);
        } else {
            EXPECT_TRUE(ResultCmp<DataType>(golden, output, 0.001f));
        }
    }

    template <
        int format, typename DataType, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4,
        int gWholeShape0, int gWholeShape1, int gWholeShape2, int gWholeShape3, int gWholeShape4>
    void test_tstore()
    {
        constexpr size_t elements = gWholeShape0 * gWholeShape1 * gWholeShape2 * gWholeShape3 * gWholeShape4;
        runTStore<DataType>(
            elements, LaunchTStore<
                          format, DataType, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1,
                          gWholeShape2, gWholeShape3, gWholeShape4>);
    }

    template <
        int format, typename DataType, int gShape0, int gShape1, int gShape2, int gShape3, int gShape4,
        int gWholeShape0, int gWholeShape1, int gWholeShape2, int gWholeShape3, int gWholeShape4>
    void TestTstoreB4()
    {
        constexpr size_t elements = gWholeShape0 * gWholeShape1 * gWholeShape2 * gWholeShape3 * gWholeShape4;
        runTStore<DataType>(
            elements, LaunchTStoreB4<
                          format, DataType, gShape0, gShape1, gShape2, gShape3, gShape4, gWholeShape0, gWholeShape1,
                          gWholeShape2, gWholeShape3, gWholeShape4>);
    }

    template <int Rows, int Width, int Pitch, bool Dynamic = false, typename T = float>
    void testPackedRows()
    {
        // Allow a full 32-element burst at the last row so excess writes land in the checked buffer.
        constexpr int elements = (Rows > 0 ? (Rows - 1) * Pitch : 0) + 32 + 16;
        runTStore<T>(elements, LaunchTStorePackedRows<Rows, Width, Pitch, Dynamic, T>, true);
    }

private:
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    void* dstDevice = nullptr;
    void* srcDevice = nullptr;
};

TEST_F(TStoreTest, case1) { test_tstore<2, float, 1, 1, 1, 16, 8, 1, 1, 2, 16, 8>(); }

TEST_F(TStoreTest, case2) { test_tstore<2, uint8_t, 1, 2, 1, 16, 32, 2, 4, 2, 16, 32>(); }

TEST_F(TStoreTest, case3) { test_tstore<2, int16_t, 2, 2, 2, 16, 16, 5, 3, 3, 16, 16>(); }

TEST_F(TStoreTest, case4) { test_tstore<0, float, 2, 1, 1, 39, 47, 3, 2, 1, 43, 61>(); }

TEST_F(TStoreTest, case5) { test_tstore<0, int16_t, 1, 2, 1, 23, 121, 3, 2, 2, 35, 125>(); }

TEST_F(TStoreTest, case6) { test_tstore<0, int8_t, 2, 2, 3, 23, 47, 3, 3, 4, 32, 50>(); }

TEST_F(TStoreTest, case7) { test_tstore<1, float, 1, 1, 1, 4, 21, 1, 1, 1, 8, 32>(); }

TEST_F(TStoreTest, case8) { test_tstore<1, uint16_t, 3, 1, 1, 1, 124, 5, 1, 1, 2, 128>(); }

TEST_F(TStoreTest, case9) { test_tstore<1, int8_t, 2, 3, 7, 47, 13, 2, 3, 7, 55, 29>(); }

TEST_F(TStoreTest, case10) { test_tstore<0, int64_t, 1, 1, 2, 16, 16, 2, 2, 2, 16, 16>(); }

TEST_F(TStoreTest, case11) { test_tstore<1, uint64_t, 1, 1, 2, 16, 64, 2, 2, 2, 16, 64>(); }

TEST_F(TStoreTest, case12) { test_tstore<0, int64_t, 1, 1, 2, 39, 47, 2, 2, 2, 43, 50>(); }

TEST_F(TStoreTest, fp4case1) { TestTstoreB4<2, uint8_t, 1, 2, 1, 16, 32, 2, 4, 2, 16, 32>(); }
TEST_F(TStoreTest, fp4case2) { TestTstoreB4<0, uint8_t, 2, 2, 3, 23, 47, 3, 3, 4, 32, 50>(); }
TEST_F(TStoreTest, fp4case3) { TestTstoreB4<1, uint8_t, 2, 3, 7, 47, 13, 2, 3, 7, 55, 29>(); }

TEST_F(TStoreTest, PackedRows_Contiguous) { testPackedRows<1, 32, 32>(); }
TEST_F(TStoreTest, PackedRows_Strided) { testPackedRows<32, 1, 4>(); }
TEST_F(TStoreTest, PackedRows_MultiColumn) { testPackedRows<8, 4, 16>(); }
TEST_F(TStoreTest, PackedRows_Dynamic) { testPackedRows<4, 3, 8, true>(); }
TEST_F(TStoreTest, PackedRows_Byte) { testPackedRows<4, 3, 8, false, uint8_t>(); }
TEST_F(TStoreTest, PackedRows_FP16) { testPackedRows<4, 3, 8, false, uint16_t>(); }
TEST_F(TStoreTest, PackedRows_Int64) { testPackedRows<4, 3, 8, false, int64_t>(); }
TEST_F(TStoreTest, PackedRows_Empty) { testPackedRows<0, 4, 8>(); }
#ifndef _DEBUG
TEST_F(TStoreTest, PackedRows_Guards) { runTStore<float>(27 * 64, LaunchTStoreGuards, true); }
#endif
TEST_F(TStoreTest, FlatStore_Pitched) { runTStore<uint16_t>(32 * 1024, LaunchTStorePitched, true); }
TEST_F(TStoreTest, FlatStore_PaddedRow) { testPackedRows<1, 13, 32>(); }
