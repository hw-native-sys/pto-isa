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
#include <pto/pto-inst.hpp>

using namespace std;
using namespace PtoTestCommon;

template <typename dstType, typename srcType, int kTRows_, int kTCols_, int vRows, int vCols>
void launchTDequant(dstType* out, srcType* src, dstType* scale, dstType* offset, void* stream);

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

TEST_F(TDEQUANTTest, case2) { test_tdequant<float, int8_t, 64, 64, 64, 64>(); }

using TDequantSrcTile = pto::Tile<pto::TileType::Vec, int8_t, 1, 32, pto::BLayout::RowMajor, -1, -1>;
using TDequantDstTile = pto::Tile<pto::TileType::Vec, float, 1, 8, pto::BLayout::RowMajor, -1, -1>;
using TDequantParaTile = pto::Tile<pto::TileType::Vec, float, 8, 8, pto::BLayout::ColMajor, -1, -1>;

void InvokeTDequantForParameterShapeValidation(unsigned paraRows, unsigned paraCols)
{
    TDequantSrcTile src(1, 2);
    TDequantDstTile dst(1, 2);
    TDequantParaTile scale(paraRows, paraCols);
    TDequantParaTile offset(paraRows, paraCols);
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::TASSIGN(src, 0);
    pto::TASSIGN(dst, src.GetSizeInBytes());
    pto::TASSIGN(scale, src.GetSizeInBytes() + dst.GetSizeInBytes());
    pto::TASSIGN(offset, src.GetSizeInBytes() + dst.GetSizeInBytes() + scale.GetSizeInBytes());
    std::fill_n(src.data(), TDequantSrcTile::Numel, int8_t{10});
    std::fill_n(scale.data(), TDequantParaTile::Numel, 2.0f);
    std::fill_n(offset.data(), TDequantParaTile::Numel, 1.0f);
    pto::TDEQUANT(dst, src, scale, offset);
    EXPECT_FLOAT_EQ(dst.data()[0], 18.0f);
    EXPECT_FLOAT_EQ(dst.data()[1], 18.0f);
}

TEST_F(TDEQUANTTest, case_cpu_rejects_multiple_parameter_columns)
{
    EXPECT_DEATH(InvokeTDequantForParameterShapeValidation(1, 2), "one valid value per row");
}

TEST_F(TDEQUANTTest, case_cpu_rejects_mismatched_parameter_rows)
{
    EXPECT_DEATH(InvokeTDequantForParameterShapeValidation(2, 1), "one valid value per row");
}

TEST_F(TDEQUANTTest, case_cpu_accepts_single_parameter_column) { InvokeTDequantForParameterShapeValidation(1, 1); }
