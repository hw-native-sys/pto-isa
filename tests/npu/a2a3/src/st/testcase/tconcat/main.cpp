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
#include <cstring>
#include <gtest/gtest.h>

using namespace std;
using namespace PtoTestCommon;

class TCONCATTest : public testing::Test {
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
    typename T, int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW, int vRows,
    int vCols0, int vCols1>
void LaunchTConcat(T* out, T* src0, T* src1, void* stream);

template <
    int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW, int vRows, int vCols0,
    int vCols1>
void LaunchTConcatHalf(aclFloat16* out, aclFloat16* src0, aclFloat16* src1, void* stream);

template <
    typename T, int dstTileH, int dstTileW, int src0TileH, int src0TileW, int src1TileH, int src1TileW, int vRows,
    int vCols0, int vCols1>
void test_tconcat()
{
    size_t fileSizeDst = dstTileH * dstTileW * sizeof(T);
    size_t fileSizeSrc0 = src0TileH * src0TileW * sizeof(T);
    size_t fileSizeSrc1 = src1TileH * src1TileW * sizeof(T);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *src0Host, *src1Host;
    T *dstDevice, *src0Device, *src1Device;

    aclrtMallocHost((void**)(&dstHost), fileSizeDst);
    aclrtMallocHost((void**)(&src0Host), fileSizeSrc0);
    aclrtMallocHost((void**)(&src1Host), fileSizeSrc1);

    aclrtMalloc((void**)&dstDevice, fileSizeDst, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0Device, fileSizeSrc0, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, fileSizeSrc1, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input1.bin", fileSizeSrc0, src0Host, fileSizeSrc0);
    ReadFile(GetGoldenDir() + "/input2.bin", fileSizeSrc1, src1Host, fileSizeSrc1);

    memset(dstHost, 0, fileSizeDst);
    aclrtMemcpy(dstDevice, fileSizeDst, dstHost, fileSizeDst, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src0Device, fileSizeSrc0, src0Host, fileSizeSrc0, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, fileSizeSrc1, src1Host, fileSizeSrc1, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtSynchronizeStream(stream);
    if constexpr (std::is_same<T, aclFloat16>::value) {
        LaunchTConcatHalf<dstTileH, dstTileW, src0TileH, src0TileW, src1TileH, src1TileW, vRows, vCols0, vCols1>(
            dstDevice, src0Device, src1Device, stream);
    } else {
        LaunchTConcat<T, dstTileH, dstTileW, src0TileH, src0TileW, src1TileH, src1TileW, vRows, vCols0, vCols1>(
            dstDevice, src0Device, src1Device, stream);
    }

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, fileSizeDst, dstDevice, fileSizeDst, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, fileSizeDst);

    aclrtFree(dstDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(fileSizeDst / sizeof(T));
    std::vector<T> devFinal(fileSizeDst / sizeof(T));
    ReadFile(GetGoldenDir() + "/golden.bin", fileSizeDst, golden.data(), fileSizeDst);
    ReadFile(GetGoldenDir() + "/output.bin", fileSizeDst, devFinal.data(), fileSizeDst);

    bool ret = ResultCmp<T>(golden, devFinal, 0.001f);
    ASSERT_TRUE(ret);
}

TEST_F(TCONCATTest, case_float_64x128_64x64_64x64_64x64_64x64)
{
    test_tconcat<float, 64, 128, 64, 64, 64, 64, 64, 64, 64>();
}

TEST_F(TCONCATTest, case_int32_64x128_64x64_64x64_64x64_64x64)
{
    test_tconcat<int32_t, 64, 128, 64, 64, 64, 64, 64, 64, 64>();
}

TEST_F(TCONCATTest, case_half_16x256_16x128_16x128_16x128_16x128)
{
    test_tconcat<aclFloat16, 16, 256, 16, 128, 16, 128, 16, 128, 128>();
}

TEST_F(TCONCATTest, case_float_16x64_16x32_16x32_16x32_16x32)
{
    test_tconcat<float, 16, 64, 16, 32, 16, 32, 16, 32, 32>();
}

TEST_F(TCONCATTest, case_int16_32x256_32x128_32x128_32x128_32x128)
{
    test_tconcat<int16_t, 32, 256, 32, 128, 32, 128, 32, 128, 128>();
}

TEST_F(TCONCATTest, case_half_16x128_16x64_16x64_16x63_16x64)
{
    test_tconcat<aclFloat16, 16, 128, 16, 64, 16, 64, 16, 63, 64>();
}

TEST_F(TCONCATTest, case_float_16x64_16x32_16x32_16x31_16x32)
{
    test_tconcat<float, 16, 64, 16, 32, 16, 32, 16, 31, 32>();
}

TEST_F(TCONCATTest, case_int16_32x256_32x128_32x128_32x127_32x128)
{
    test_tconcat<int16_t, 32, 256, 32, 128, 32, 128, 32, 127, 128>();
}

TEST_F(TCONCATTest, case_int16_32x192_32x128_32x128_32x128_32x64)
{
    test_tconcat<int16_t, 32, 192, 32, 128, 32, 128, 32, 128, 64>();
}

TEST_F(TCONCATTest, case_half_16x64_16x32_16x32_16x31_16x32)
{
    test_tconcat<aclFloat16, 16, 64, 16, 32, 16, 32, 16, 31, 32>();
}

TEST_F(TCONCATTest, case_float_128x64_56x32_56x32_56x32_56x16)
{
    test_tconcat<float, 128, 64, 56, 32, 56, 32, 56, 32, 16>();
}

TEST_F(TCONCATTest, case_int8_128x64_56x32_56x32_56x32_56x16)
{
    test_tconcat<int8_t, 128, 64, 56, 32, 56, 32, 56, 32, 16>();
}

TEST_F(TCONCATTest, case_int8_16x64_16x32_16x32_16x31_16x32)
{
    test_tconcat<int8_t, 16, 64, 16, 32, 16, 32, 16, 31, 32>();
}

TEST_F(TCONCATTest, case_int8_32x128_32x64_32x64_32x33_32x31)
{
    test_tconcat<int8_t, 32, 128, 32, 64, 32, 64, 32, 33, 31>();
}

TEST_F(TCONCATTest, case_float_32x128_32x64_32x64_32x33_32x31)
{
    test_tconcat<float, 32, 128, 32, 64, 32, 64, 32, 33, 31>();
}

template <typename T, int R, int dstW, int src0W, int src1W, bool WithDstIdx>
void LaunchTConcatIndexed(T* out, T* src0, T* src1, int32_t* dstIdx, int32_t* src0Idx, int32_t* src1Idx, void* stream);
void LaunchTConcatIndexedBf16(
    uint16_t* out, uint16_t* src0, uint16_t* src1, int32_t* dstIdx, int32_t* src0Idx, int32_t* src1Idx, void* stream);
void LaunchTConcatIndexedPipeHazard(
    float* out, float* src0, float* src1, int32_t* dstIdx, int32_t* src0Idx, int32_t* src1Idx, void* stream);

template <typename T, int R, int dstW, int src0W, int src1W, bool WithDstIdx, typename LaunchFn>
void test_tconcat_indexed(LaunchFn launchFn, bool loadInitDst = false)
{
    size_t dstBytes = static_cast<size_t>(R) * dstW * sizeof(T);
    size_t src0Bytes = static_cast<size_t>(R) * src0W * sizeof(T);
    size_t src1Bytes = static_cast<size_t>(R) * src1W * sizeof(T);
    size_t idxBytes = static_cast<size_t>(R) * 8 * sizeof(int32_t);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    T *dstHost, *src0Host, *src1Host;
    int32_t *src0IdxHost, *src1IdxHost, *dstIdxHost;
    T *dstDevice, *src0Device, *src1Device;
    int32_t *src0IdxDevice, *src1IdxDevice, *dstIdxDevice;

    aclrtMallocHost((void**)&dstHost, dstBytes);
    aclrtMallocHost((void**)&src0Host, src0Bytes);
    aclrtMallocHost((void**)&src1Host, src1Bytes);
    aclrtMallocHost((void**)&src0IdxHost, idxBytes);
    aclrtMallocHost((void**)&src1IdxHost, idxBytes);
    aclrtMallocHost((void**)&dstIdxHost, idxBytes);

    aclrtMalloc((void**)&dstDevice, dstBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0Device, src0Bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, src1Bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0IdxDevice, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1IdxDevice, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dstIdxDevice, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input1.bin", src0Bytes, src0Host, src0Bytes);
    ReadFile(GetGoldenDir() + "/input2.bin", src1Bytes, src1Host, src1Bytes);
    ReadFile(GetGoldenDir() + "/src0_idx.bin", idxBytes, src0IdxHost, idxBytes);
    ReadFile(GetGoldenDir() + "/src1_idx.bin", idxBytes, src1IdxHost, idxBytes);
    if (loadInitDst) {
        ReadFile(GetGoldenDir() + "/dst_init.bin", dstBytes, dstHost, dstBytes);
    } else {
        memset(dstHost, 0, dstBytes);
    }
    memset(dstIdxHost, 0, idxBytes);

    aclrtMemcpy(dstDevice, dstBytes, dstHost, dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src0Device, src0Bytes, src0Host, src0Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, src1Bytes, src1Host, src1Bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src0IdxDevice, idxBytes, src0IdxHost, idxBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1IdxDevice, idxBytes, src1IdxHost, idxBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dstIdxDevice, idxBytes, dstIdxHost, idxBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    launchFn(dstDevice, src0Device, src1Device, dstIdxDevice, src0IdxDevice, src1IdxDevice, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstBytes, dstDevice, dstBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output.bin", dstHost, dstBytes);
    if constexpr (WithDstIdx) {
        aclrtMemcpy(dstIdxHost, idxBytes, dstIdxDevice, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        WriteFile(GetGoldenDir() + "/outputIdx.bin", dstIdxHost, idxBytes);
    }

    aclrtFree(dstDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);
    aclrtFree(src0IdxDevice);
    aclrtFree(src1IdxDevice);
    aclrtFree(dstIdxDevice);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtFreeHost(src0IdxHost);
    aclrtFreeHost(src1IdxHost);
    aclrtFreeHost(dstIdxHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(dstBytes / sizeof(T));
    std::vector<T> devFinal(dstBytes / sizeof(T));
    ReadFile(GetGoldenDir() + "/golden.bin", dstBytes, golden.data(), dstBytes);
    ReadFile(GetGoldenDir() + "/output.bin", dstBytes, devFinal.data(), dstBytes);
    ASSERT_TRUE(ResultCmp<T>(golden, devFinal, 0.001f));
    if constexpr (WithDstIdx) {
        std::vector<int32_t> goldenIdx(idxBytes / sizeof(int32_t));
        std::vector<int32_t> devFinalIdx(idxBytes / sizeof(int32_t));
        ReadFile(GetGoldenDir() + "/goldenIdx.bin", idxBytes, goldenIdx.data(), idxBytes);
        ReadFile(GetGoldenDir() + "/outputIdx.bin", idxBytes, devFinalIdx.data(), idxBytes);
        ASSERT_TRUE(ResultCmp<int32_t>(goldenIdx, devFinalIdx, 0.001f));
    }
}

TEST_F(TCONCATTest, case_idx_float_1x16448_src0_repeat_256_tail)
{
    test_tconcat_indexed<float, 1, 16448, 16448, 8, false>(LaunchTConcatIndexed<float, 1, 16448, 16448, 8, false>);
}

TEST_F(TCONCATTest, case_idx_float_1x16448_src1_repeat_256_tail)
{
    test_tconcat_indexed<float, 1, 16448, 8, 16448, false>(LaunchTConcatIndexed<float, 1, 16448, 8, 16448, false>);
}

TEST_F(TCONCATTest, case_dstidx_float_1x16448_src0_repeat_256_tail)
{
    test_tconcat_indexed<float, 1, 16448, 16448, 8, true>(LaunchTConcatIndexed<float, 1, 16448, 16448, 8, true>);
}

TEST_F(TCONCATTest, case_dstidx_float_1x16448_src1_repeat_256_tail)
{
    test_tconcat_indexed<float, 1, 16448, 8, 16448, true>(LaunchTConcatIndexed<float, 1, 16448, 8, 16448, true>);
}

TEST_F(TCONCATTest, case_dstidx_float_1x16512_src0_repeat_257_tail)
{
    test_tconcat_indexed<float, 1, 16512, 16512, 8, true>(LaunchTConcatIndexed<float, 1, 16512, 16512, 8, true>, true);
}

TEST_F(TCONCATTest, case_dstidx_float_1x16512_clip_overflow)
{
    test_tconcat_indexed<float, 1, 16512, 16512, 8, true>(LaunchTConcatIndexed<float, 1, 16512, 16512, 8, true>, true);
}

TEST_F(TCONCATTest, case_dstidx_int8_16x128_nonzero_dst_odd_boundaries)
{
    test_tconcat_indexed<int8_t, 16, 128, 64, 64, true>(LaunchTConcatIndexed<int8_t, 16, 128, 64, 64, true>, true);
}

TEST_F(TCONCATTest, case_dstidx_uint8_1x65600_src1_repeat_256_odd)
{
    test_tconcat_indexed<uint8_t, 1, 65600, 32, 65600, true>(
        LaunchTConcatIndexed<uint8_t, 1, 65600, 32, 65600, true>, true);
}

TEST_F(TCONCATTest, case_dstidx_bf16_1x32896_src0_repeat_256_tail)
{
    test_tconcat_indexed<uint16_t, 1, 32896, 32896, 16, true>(LaunchTConcatIndexedBf16, true);
}

TEST_F(TCONCATTest, case_dstidx_float_8x64_pipe_v_hazard)
{
    test_tconcat_indexed<float, 8, 64, 32, 32, true>(LaunchTConcatIndexedPipeHazard);
}
