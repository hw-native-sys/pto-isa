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
#include <algorithm>
#include <gtest/gtest.h>
#include <acl/acl.h>

using namespace std;
using namespace PtoTestCommon;

template <typename dstType, typename srcType, int kTRows_, int kTCols_, int vRows, int vCols>
void launchTDequant(dstType* out, srcType* src, dstType* scale, dstType* offset, void* stream);

template <bool IsFp4, bool OutBf16, int Rows, int Cols>
void launchTDequantMx(uint8_t* out, uint8_t* src, uint8_t* exp, void* stream);

template <int Rows, int Cols>
void launchTDequantMxFp4Typed(uint8_t* out, uint8_t* src, uint8_t* exp, void* stream);

template <int Rows, int Cols, int ExpStaticCols>
void launchTDequantMxFp8Exp2D(uint8_t* out, uint8_t* src, uint8_t* exp, void* stream);

template <int Rows, int Cols, int ScratchFloats>
void launchTDequantMxFp8Guard(
    uint8_t* out, uint8_t* guardOut, uint8_t* src, uint8_t* exp, uint8_t* guardIn, void* stream);

class TDEQUANTTest : public testing::Test {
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

template <typename dstType, typename srcType, int kTRows_, int kTCols_, int vRows, int vCols>
void test_tdequant()
{
    size_t dstFileSize = kTRows_ * kTCols_ * sizeof(dstType);
    size_t srcFileSize = kTRows_ * kTCols_ * sizeof(srcType);
    size_t paraFileSize = kTRows_ * 1 * sizeof(dstType);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    dstType *dstHost, *scaleHost, *offsetHost;
    dstType *dstDevice, *scaleDevice, *offsetDevice;
    srcType* srcHost;
    srcType* srcDevice;

    aclrtMallocHost((void**)(&dstHost), dstFileSize);
    aclrtMallocHost((void**)(&scaleHost), paraFileSize);
    aclrtMallocHost((void**)(&offsetHost), paraFileSize);
    aclrtMallocHost((void**)(&srcHost), srcFileSize);

    aclrtMalloc((void**)&dstDevice, dstFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&scaleDevice, paraFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&offsetDevice, paraFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input.bin", srcFileSize, srcHost, srcFileSize);
    ReadFile(GetGoldenDir() + "/scale.bin", paraFileSize, scaleHost, paraFileSize);
    ReadFile(GetGoldenDir() + "/offset.bin", paraFileSize, offsetHost, paraFileSize);

    aclrtMemcpy(srcDevice, srcFileSize, srcHost, srcFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(scaleDevice, paraFileSize, scaleHost, paraFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(offsetDevice, paraFileSize, offsetHost, paraFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    launchTDequant<dstType, srcType, kTRows_, kTCols_, vRows, vCols>(
        dstDevice, srcDevice, scaleDevice, offsetDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstFileSize, dstDevice, dstFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, dstFileSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFree(scaleDevice);
    aclrtFree(offsetDevice);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(scaleHost);
    aclrtFreeHost(offsetHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<dstType> golden(dstFileSize / sizeof(dstType));
    std::vector<dstType> devFinal(dstFileSize / sizeof(dstType));
    ReadFile(GetGoldenDir() + "/golden.bin", dstFileSize, golden.data(), dstFileSize);
    ReadFile(GetGoldenDir() + "/output.bin", dstFileSize, devFinal.data(), dstFileSize);

    bool ret = ResultCmp<dstType>(golden, devFinal, 0.001f);

    EXPECT_TRUE(ret);
}

TEST_F(TDEQUANTTest, case1) { test_tdequant<float, int16_t, 64, 64, 64, 64>(); }

TEST_F(TDEQUANTTest, case2) { test_tdequant<float, int16_t, 128, 128, 64, 64>(); }

TEST_F(TDEQUANTTest, case3) { test_tdequant<float, int16_t, 128, 128, 63, 63>(); }

TEST_F(TDEQUANTTest, case4) { test_tdequant<float, int8_t, 64, 64, 64, 64>(); }

TEST_F(TDEQUANTTest, case5) { test_tdequant<float, int8_t, 128, 128, 64, 64>(); }

TEST_F(TDEQUANTTest, case6) { test_tdequant<float, int8_t, 128, 128, 63, 63>(); }

TEST_F(TDEQUANTTest, case7) { test_tdequant<float, int16_t, 51, 112, 51, 112>(); }

TEST_F(TDEQUANTTest, case8) { test_tdequant<float, int16_t, 64, 128, 64, 128>(); }

TEST_F(TDEQUANTTest, case9) { test_tdequant<float, int8_t, 64, 128, 64, 128>(); }

template <bool IsFp4, bool OutBf16, int Rows, int Cols, typename LaunchFn>
void test_tdequant_mx_custom(LaunchFn launchFn)
{
    const size_t elemBytes = OutBf16 ? 2u : 4u;
    size_t dstFileSize = static_cast<size_t>(Rows) * Cols * elemBytes;
    size_t srcFileSize = static_cast<size_t>(Rows) * (IsFp4 ? (Cols / 2) : Cols);
    size_t expFileSize = static_cast<size_t>(Rows) * (Cols / 32);

    std::vector<uint8_t> srcBytes(srcFileSize);
    std::vector<uint8_t> expBytes(expFileSize);
    ASSERT_TRUE(ReadFile(GetGoldenDir() + "/input.bin", srcFileSize, srcBytes.data(), srcFileSize));
    ASSERT_TRUE(ReadFile(GetGoldenDir() + "/scale.bin", expFileSize, expBytes.data(), expFileSize));

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint8_t *dstHost = nullptr, *srcHost = nullptr, *expHost = nullptr;
    uint8_t *dstDevice = nullptr, *srcDevice = nullptr, *expDevice = nullptr;
    aclrtMallocHost((void**)&dstHost, dstFileSize);
    aclrtMallocHost((void**)&srcHost, srcFileSize);
    aclrtMallocHost((void**)&expHost, expFileSize);
    aclrtMalloc((void**)&dstDevice, dstFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&expDevice, expFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    std::copy(srcBytes.begin(), srcBytes.end(), srcHost);
    std::copy(expBytes.begin(), expBytes.end(), expHost);
    aclrtMemcpy(srcDevice, srcFileSize, srcHost, srcFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(expDevice, expFileSize, expHost, expFileSize, ACL_MEMCPY_HOST_TO_DEVICE);

    launchFn(dstDevice, srcDevice, expDevice, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstFileSize, dstDevice, dstFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    bool writeOk = WriteFile(GetGoldenDir() + "/output.bin", dstHost, dstFileSize);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFree(expDevice);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(expHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    ASSERT_TRUE(writeOk);

    std::vector<uint8_t> goldenBytes(dstFileSize);
    std::vector<uint8_t> outBytes(dstFileSize);
    ASSERT_TRUE(ReadFile(GetGoldenDir() + "/golden.bin", dstFileSize, goldenBytes.data(), dstFileSize));
    ASSERT_TRUE(ReadFile(GetGoldenDir() + "/output.bin", dstFileSize, outBytes.data(), dstFileSize));

    size_t mismatches = 0;
    if constexpr (OutBf16) {
        const auto* g = reinterpret_cast<const uint16_t*>(goldenBytes.data());
        const auto* o = reinterpret_cast<const uint16_t*>(outBytes.data());
        for (size_t i = 0; i < static_cast<size_t>(Rows) * Cols; ++i) {
            bool gNan = ((g[i] & 0x7F80u) == 0x7F80u) && ((g[i] & 0x007Fu) != 0u);
            bool oNan = ((o[i] & 0x7F80u) == 0x7F80u) && ((o[i] & 0x007Fu) != 0u);
            bool bothZero = ((g[i] & 0x7FFFu) == 0u) && ((o[i] & 0x7FFFu) == 0u);
            if (!(g[i] == o[i] || (gNan && oNan) || bothZero)) {
                if (mismatches < 8) {
                    printf("BF16 mismatch idx=%zu golden=0x%04x got=0x%04x\n", i, g[i], o[i]);
                }
                ++mismatches;
            }
        }
    } else {
        const auto* g = reinterpret_cast<const uint32_t*>(goldenBytes.data());
        const auto* o = reinterpret_cast<const uint32_t*>(outBytes.data());
        for (size_t i = 0; i < static_cast<size_t>(Rows) * Cols; ++i) {
            bool gNan = ((g[i] & 0x7F800000u) == 0x7F800000u) && ((g[i] & 0x007FFFFFu) != 0u);
            bool oNan = ((o[i] & 0x7F800000u) == 0x7F800000u) && ((o[i] & 0x007FFFFFu) != 0u);
            bool bothZero = ((g[i] & 0x7FFFFFFFu) == 0u) && ((o[i] & 0x7FFFFFFFu) == 0u);
            if (!(g[i] == o[i] || (gNan && oNan) || bothZero)) {
                if (mismatches < 8) {
                    printf("FP32 mismatch idx=%zu golden=0x%08x got=0x%08x\n", i, g[i], o[i]);
                }
                ++mismatches;
            }
        }
    }
    EXPECT_EQ(mismatches, 0u);
}

template <bool IsFp4, bool OutBf16, int Rows, int Cols>
void test_tdequant_mx()
{
    test_tdequant_mx_custom<IsFp4, OutBf16, Rows, Cols>([](uint8_t* dst, uint8_t* src, uint8_t* exp, void* stream) {
        launchTDequantMx<IsFp4, OutBf16, Rows, Cols>(dst, src, exp, stream);
    });
}

TEST_F(TDEQUANTTest, case_mxfp8_fp32_128x128) { test_tdequant_mx<false, false, 128, 128>(); }
TEST_F(TDEQUANTTest, case_mxfp8_bf16_128x128) { test_tdequant_mx<false, true, 128, 128>(); }
TEST_F(TDEQUANTTest, case_mxfp8_ocp_special_fp32_64x128) { test_tdequant_mx<false, false, 64, 128>(); }
TEST_F(TDEQUANTTest, case_mxfp4_bf16_128x128) { test_tdequant_mx<true, true, 128, 128>(); }
TEST_F(TDEQUANTTest, case_mxfp4_fp32_128x128) { test_tdequant_mx<true, false, 128, 128>(); }
TEST_F(TDEQUANTTest, case_mxfp4_ocp_special_bf16_64x128) { test_tdequant_mx<true, true, 64, 128>(); }
TEST_F(TDEQUANTTest, case_mxfp4_typed_bf16_128x128)
{
    test_tdequant_mx_custom<true, true, 128, 128>([](uint8_t* dst, uint8_t* src, uint8_t* exp, void* stream) {
        launchTDequantMxFp4Typed<128, 128>(dst, src, exp, stream);
    });
}
TEST_F(TDEQUANTTest, case_mxfp4_fp32_3x128) { test_tdequant_mx<true, false, 3, 128>(); }
TEST_F(TDEQUANTTest, case_mxfp8_exp2d_fp32_3x128)
{
    test_tdequant_mx_custom<false, false, 3, 128>([](uint8_t* dst, uint8_t* src, uint8_t* exp, void* stream) {
        launchTDequantMxFp8Exp2D<3, 128, 32>(dst, src, exp, stream);
    });
}
TEST_F(TDEQUANTTest, case_mxfp8_scratch_guard_fp32_8x128)
{
    constexpr size_t kRows = 8, kCols = 128, kGuardBytes = 256;
    constexpr size_t kDstBytes = kRows * kCols * sizeof(float);
    constexpr size_t kSrcBytes = kRows * kCols;
    constexpr size_t kExpBytes = kRows * (kCols / 32);
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint8_t *dstHost = nullptr, *srcHost = nullptr, *expHost = nullptr, *guardInHost = nullptr, *guardOutHost = nullptr;
    uint8_t *dstDev = nullptr, *srcDev = nullptr, *expDev = nullptr, *guardInDev = nullptr, *guardOutDev = nullptr;
    aclrtMallocHost((void**)&dstHost, kDstBytes);
    aclrtMallocHost((void**)&srcHost, kSrcBytes);
    aclrtMallocHost((void**)&expHost, kExpBytes);
    aclrtMallocHost((void**)&guardInHost, kGuardBytes);
    aclrtMallocHost((void**)&guardOutHost, kGuardBytes);
    aclrtMalloc((void**)&dstDev, kDstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDev, kSrcBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&expDev, kExpBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&guardInDev, kGuardBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&guardOutDev, kGuardBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    std::fill_n(srcHost, kSrcBytes, static_cast<uint8_t>(0x38));       // E4M3 1.0
    std::fill_n(expHost, kExpBytes, static_cast<uint8_t>(127));        // E8M0 2^0
    std::fill_n(guardInHost, kGuardBytes, static_cast<uint8_t>(0xA5)); // guard canary
    aclrtMemcpy(srcDev, kSrcBytes, srcHost, kSrcBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(expDev, kExpBytes, expHost, kExpBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(guardInDev, kGuardBytes, guardInHost, kGuardBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    launchTDequantMxFp8Guard<8, 128, 64>(dstDev, guardOutDev, srcDev, expDev, guardInDev, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, kDstBytes, dstDev, kDstBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(guardOutHost, kGuardBytes, guardOutDev, kGuardBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    size_t guardCorrupted = 0;
    for (size_t i = 0; i < kGuardBytes; ++i) {
        if (guardOutHost[i] != 0xA5u) {
            ++guardCorrupted;
        }
    }
    const auto* outF32 = reinterpret_cast<const float*>(dstHost);
    size_t valMismatches = 0;
    for (size_t i = 0; i < kRows * kCols; ++i) {
        if (outF32[i] != 1.0f) {
            ++valMismatches;
        }
    }

    aclrtFree(dstDev);
    aclrtFree(srcDev);
    aclrtFree(expDev);
    aclrtFree(guardInDev);
    aclrtFree(guardOutDev);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(expHost);
    aclrtFreeHost(guardInHost);
    aclrtFreeHost(guardOutHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    EXPECT_EQ(guardCorrupted, 0u);
    EXPECT_EQ(valMismatches, 0u);
}
