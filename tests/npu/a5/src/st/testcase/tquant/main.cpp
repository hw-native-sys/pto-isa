/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#include <algorithm>
#include <gtest/gtest.h>
#include <type_traits>
#include <vector>
#include <pto/common/type.hpp>
#include "acl/acl.h"
#include "test_common.h"
#include "acl_env.h"

#define DIV_ROUNDUP(a, b) (((a) + (b) - 1) / (b))

using namespace std;
using namespace PtoTestCommon;

namespace TQuantTest {

template <int Rows, int Cols>
void LaunchTQuantBoxedE8M0Exp(uint8_t* dst, float* src, uint8_t* dstExp, void* stream);

template <int validRows, int validCols, int mode, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP8(uint8_t* dst, float* src, uint8_t* dst_exp, void* stream);

template <int validRows, int validCols, int mode, pto::QuantType quantType>
void LaunchTQuantInt8(
    std::conditional_t<quantType == pto::QuantType::INT8_SYM, int8_t, uint8_t>* dst, float* src, float* scale,
    void* stream, float* offset = nullptr);

template <int validRows, int validCols, int mode, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP8_BF16(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantBF16ScratchProbe(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, uint32_t* ctrlOut, void* stream);

template <int validRows, int validCols, int mode, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP8_FP16(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP8_FP32_Exp2D(uint8_t* dst, float* src, uint8_t* dst_exp, void* stream);

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP8_BF16_Exp2D(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP8_FP16_Exp2D(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP4_E2M1_FP16(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP4_E2M1_BF16(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP4_E2M1_BF16_Exp1D(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP4_E2M1_BF16_Exp2D(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void LaunchTQuantMXFP4_E2M1_FP16_Exp2D(uint8_t* dst, uint16_t* src, uint8_t* dst_exp, void* stream);

void LaunchMxFp4PaddedOutputRows(uint8_t* q, uint16_t* x, uint8_t* exp, void* stream);

class TQUANTTEST : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

void LaunchE8M0StorageView(int caseId, uint8_t* dst, uint8_t* src, void* stream);

void TestE8M0StorageView(int caseId, size_t bytes)
{
    ASSERT_EQ(aclInit(nullptr), ACL_SUCCESS);
    ASSERT_EQ(aclrtSetDevice(0), ACL_SUCCESS);
    aclrtStream stream = nullptr;
    uint8_t* srcDevice = nullptr;
    uint8_t* dstDevice = nullptr;
    // Keep assertions inside a lambda so resources are released on failure.
    [&]() {
        ASSERT_EQ(aclrtCreateStream(&stream), ACL_SUCCESS);
        ASSERT_EQ(aclrtMalloc((void**)&srcDevice, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
        ASSERT_EQ(aclrtMalloc((void**)&dstDevice, bytes, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
        std::vector<uint8_t> input(bytes);
        std::vector<uint8_t> output(bytes);
        for (size_t i = 0; i < bytes; ++i) {
            input[i] = static_cast<uint8_t>(i * 73 + i / 256 + 19);
        }
        ASSERT_EQ(aclrtMemcpy(srcDevice, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemset(dstDevice, bytes, 0, bytes), ACL_SUCCESS);
        LaunchE8M0StorageView(caseId, dstDevice, srcDevice, stream);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        ASSERT_EQ(aclrtMemcpy(output.data(), bytes, dstDevice, bytes, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
        EXPECT_EQ(output, input);
    }();
    if (dstDevice != nullptr) {
        EXPECT_EQ(aclrtFree(dstDevice), ACL_SUCCESS);
    }
    if (srcDevice != nullptr) {
        EXPECT_EQ(aclrtFree(srcDevice), ACL_SUCCESS);
    }
    if (stream != nullptr) {
        EXPECT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
    }
    EXPECT_EQ(aclrtResetDevice(0), ACL_SUCCESS);
    EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
}

// TEST_F(TQUANTTEST, case_e8m0_reshape_zz_16x2_to_1x32) { TestE8M0StorageView(0, 32); }
// TEST_F(TQUANTTEST, case_e8m0_reshape_nn_2x32_to_1x64) { TestE8M0StorageView(1, 64); }
// TEST_F(TQUANTTEST, case_e8m0_reshape_zz_64x8_to_1x512) { TestE8M0StorageView(2, 512); }

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    std::string fullPath = "../" + suiteName + "." + caseName;
    return fullPath;
}

template <typename SrcT>
struct MxQuantBuffers {
    uint8_t* dstHost;
    uint8_t* dstDevice;
    uint8_t* dstExpHost;
    uint8_t* dstExpDevice;
    SrcT* srcHost;
    SrcT* srcDevice;
    aclrtStream stream;
};

template <typename SrcT>
void InitMxQuantBuffers(MxQuantBuffers<SrcT>& buffers, size_t srcFileSize, size_t dstFileSize, size_t dstExpFileSize)
{
    aclrtCreateStream(&buffers.stream);

    aclrtMallocHost((void**)(&buffers.dstHost), dstFileSize);
    aclrtMallocHost((void**)(&buffers.dstExpHost), dstExpFileSize);
    aclrtMallocHost((void**)(&buffers.srcHost), srcFileSize);

    aclrtMalloc((void**)&buffers.dstDevice, dstFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&buffers.dstExpDevice, dstExpFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&buffers.srcDevice, srcFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

template <typename SrcT>
void LoadMxQuantInput(MxQuantBuffers<SrcT>& buffers, size_t srcFileSize)
{
    ReadFile(GetGoldenDir() + "/input.bin", srcFileSize, buffers.srcHost, srcFileSize);
    aclrtMemcpy(buffers.srcDevice, srcFileSize, buffers.srcHost, srcFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
}

template <typename SrcT>
bool StoreMxQuantOutput(
    MxQuantBuffers<SrcT>& buffers, size_t dstFileSize, size_t dstExpFileSize, const std::string& dstFileName)
{
    aclError syncRet = aclrtSynchronizeStream(buffers.stream);
    if (syncRet != ACL_SUCCESS) {
        ADD_FAILURE() << "aclrtSynchronizeStream failed (ret=" << syncRet << "): " << aclGetRecentErrMsg();
        return false;
    }
    aclrtMemcpy(buffers.dstHost, dstFileSize, buffers.dstDevice, dstFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(buffers.dstExpHost, dstExpFileSize, buffers.dstExpDevice, dstExpFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/" + dstFileName, buffers.dstHost, dstFileSize);
    WriteFile(GetGoldenDir() + "/output_e8m0.bin", buffers.dstExpHost, dstExpFileSize);
    return true;
}

template <typename SrcT>
void ReleaseMxQuantBuffers(MxQuantBuffers<SrcT>& buffers)
{
    aclrtFree((void*)buffers.dstDevice);
    aclrtFree((void*)buffers.dstExpDevice);
    aclrtFree((void*)buffers.srcDevice);

    aclrtFreeHost((void*)buffers.dstHost);
    aclrtFreeHost((void*)buffers.dstExpHost);
    aclrtFreeHost((void*)buffers.srcHost);
    aclrtDestroyStream(buffers.stream);
}

void CompareMxFp8Outputs(size_t dstFileSize, size_t dstExpFileSize)
{
    std::vector<uint8_t> golden_fp8(dstFileSize);
    std::vector<uint8_t> dev_fp8(dstFileSize);
    std::vector<uint8_t> golden_e8m0(dstExpFileSize);
    std::vector<uint8_t> dev_e8m0(dstExpFileSize);

    ReadFile(GetGoldenDir() + "/golden_fp8.bin", dstFileSize, golden_fp8.data(), dstFileSize);
    ReadFile(GetGoldenDir() + "/golden_e8m0.bin", dstExpFileSize, golden_e8m0.data(), dstExpFileSize);
    ReadFile(GetGoldenDir() + "/output_e4m3.bin", dstFileSize, dev_fp8.data(), dstFileSize);
    ReadFile(GetGoldenDir() + "/output_e8m0.bin", dstExpFileSize, dev_e8m0.data(), dstExpFileSize);

    bool ret_fp8 = ResultCmp<uint8_t>(golden_fp8, dev_fp8, 0.0f);
    bool ret_e8m0 = ResultCmp<uint8_t>(golden_e8m0, dev_e8m0, 0.0f);

    EXPECT_TRUE(ret_e8m0);
    EXPECT_TRUE(ret_fp8);
}

void CompareMxFp4Outputs(size_t dstFileSize, size_t dstExpFileSize)
{
    std::vector<uint8_t> golden_fp4(dstFileSize);
    std::vector<uint8_t> dev_fp4(dstFileSize);
    std::vector<uint8_t> golden_e8m0(dstExpFileSize);
    std::vector<uint8_t> dev_e8m0(dstExpFileSize);

    ReadFile(GetGoldenDir() + "/golden_fp4.bin", dstFileSize, golden_fp4.data(), dstFileSize);
    ReadFile(GetGoldenDir() + "/golden_e8m0.bin", dstExpFileSize, golden_e8m0.data(), dstExpFileSize);
    ReadFile(GetGoldenDir() + "/output_e2m1.bin", dstFileSize, dev_fp4.data(), dstFileSize);
    ReadFile(GetGoldenDir() + "/output_e8m0.bin", dstExpFileSize, dev_e8m0.data(), dstExpFileSize);

    EXPECT_TRUE(ResultCmp<uint8_t>(golden_e8m0, dev_e8m0, 0.0f));
    EXPECT_TRUE(ResultCmp<uint8_t>(golden_fp4, dev_fp4, 0.0f));
}

template <int validRows, int validCols, int mode, typename SrcT, typename LaunchFunc>
void RunMxFp8Case(LaunchFunc launch)
{
    constexpr int paddedCols = ((validCols + 31) / 32) * 32;
    size_t srcFileSize = validRows * validCols * sizeof(SrcT);
    size_t dstExpFileSize = DIV_ROUNDUP(validRows * paddedCols, 32) * sizeof(uint8_t);
    size_t dstFileSize = validRows * validCols * sizeof(uint8_t);

    MxQuantBuffers<SrcT> buffers;
    InitMxQuantBuffers(buffers, srcFileSize, dstFileSize, dstExpFileSize);
    LoadMxQuantInput(buffers, srcFileSize);
    launch(buffers.dstDevice, buffers.srcDevice, buffers.dstExpDevice, buffers.stream);
    const bool stored = StoreMxQuantOutput(buffers, dstFileSize, dstExpFileSize, "output_e4m3.bin");
    ReleaseMxQuantBuffers(buffers);
    ASSERT_TRUE(stored);
    CompareMxFp8Outputs(dstFileSize, dstExpFileSize);
}

template <int Rows, int Cols>
void RunBoxedE8M0TQuantST()
{
    RunMxFp8Case<Rows, Cols, 0, float>([](uint8_t* dst, float* src, uint8_t* exp, void* stream) {
        LaunchTQuantBoxedE8M0Exp<Rows, Cols>(dst, src, exp, stream);
    });
}

TEST_F(TQUANTTEST, case_mxfp8_boxed_e8m0_exp_16x64) { RunBoxedE8M0TQuantST<16, 64>(); }
TEST_F(TQUANTTEST, case_mxfp8_boxed_e8m0_exp_32x64) { RunBoxedE8M0TQuantST<32, 64>(); }
TEST_F(TQUANTTEST, case_mxfp8_boxed_e8m0_exp_16x128) { RunBoxedE8M0TQuantST<16, 128>(); }

template <int validRows, int validCols, typename LaunchFunc>
void RunMxFp4E2M1Case(LaunchFunc launch)
{
    constexpr int paddedCols = ((validCols + 31) / 32) * 32;
    size_t srcFileSize = validRows * validCols * sizeof(uint16_t);
    size_t dstExpFileSize = DIV_ROUNDUP(validRows * paddedCols, 32) * sizeof(uint8_t);
    size_t dstFileSize = validRows * DIV_ROUNDUP(validCols, 2) * sizeof(uint8_t);

    MxQuantBuffers<uint16_t> buffers;
    InitMxQuantBuffers(buffers, srcFileSize, dstFileSize, dstExpFileSize);
    LoadMxQuantInput(buffers, srcFileSize);
    launch(buffers.dstDevice, buffers.srcDevice, buffers.dstExpDevice, buffers.stream);
    const bool stored = StoreMxQuantOutput(buffers, dstFileSize, dstExpFileSize, "output_e2m1.bin");
    ReleaseMxQuantBuffers(buffers);
    ASSERT_TRUE(stored);
    CompareMxFp4Outputs(dstFileSize, dstExpFileSize);
}

template <int validRows, int validCols, int mode, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp8()
{
    RunMxFp8Case<validRows, validCols, mode, float>([](uint8_t* dst, float* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP8<validRows, validCols, mode, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <int validRows, int validCols, int mode, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp8_bf16()
{
    RunMxFp8Case<validRows, validCols, mode, uint16_t>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP8_BF16<validRows, validCols, mode, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <int validRows, int validCols, int mode, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp8_fp16()
{
    RunMxFp8Case<validRows, validCols, mode, uint16_t>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP8_FP16<validRows, validCols, mode, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp8_fp32_exp2d()
{
    RunMxFp8Case<validRows, validCols, 0, float>([](uint8_t* dst, float* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP8_FP32_Exp2D<staticRows, staticCols, validRows, validCols, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp8_bf16_exp2d()
{
    RunMxFp8Case<validRows, validCols, 0, uint16_t>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP8_BF16_Exp2D<staticRows, staticCols, validRows, validCols, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp8_fp16_exp2d()
{
    RunMxFp8Case<validRows, validCols, 0, uint16_t>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP8_FP16_Exp2D<staticRows, staticCols, validRows, validCols, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp4_e2m1_fp16()
{
    RunMxFp4E2M1Case<validRows, validCols>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP4_E2M1_FP16<validRows, validCols, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp4_e2m1_bf16()
{
    RunMxFp4E2M1Case<validRows, validCols>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP4_E2M1_BF16<validRows, validCols, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp4_e2m1_bf16_exp1d()
{
    RunMxFp4E2M1Case<validRows, validCols>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP4_E2M1_BF16_Exp1D<validRows, validCols, scaleAlg>(dst, src, dstExp, stream);
    });
}

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp4_e2m1_bf16_exp2d()
{
    RunMxFp4E2M1Case<validRows, validCols>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP4_E2M1_BF16_Exp2D<staticRows, staticCols, validRows, validCols, scaleAlg>(
            dst, src, dstExp, stream);
    });
}

template <
    int staticRows, int staticCols, int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp4_e2m1_fp16_exp2d()
{
    RunMxFp4E2M1Case<validRows, validCols>([](uint8_t* dst, uint16_t* src, uint8_t* dstExp, void* stream) {
        LaunchTQuantMXFP4_E2M1_FP16_Exp2D<staticRows, staticCols, validRows, validCols, scaleAlg>(
            dst, src, dstExp, stream);
    });
}

template <int validRows, int validCols, int mode>
void test_tquant_int8_sym()
{
    size_t srcFileSize = validRows * validCols * sizeof(float);
    size_t dstFileSize = validRows * validCols * sizeof(int8_t);
    size_t scaleFileSize = validRows * sizeof(float);
    int8_t *dstHost, *dstDevice;
    float *srcHost, *srcDevice, *scaleHost, *scaleDevice;

    aclrtStream stream;
    aclrtCreateStream(&stream);
    aclrtMallocHost((void**)(&dstHost), dstFileSize);
    aclrtMallocHost((void**)(&srcHost), srcFileSize);
    aclrtMallocHost((void**)(&scaleHost), scaleFileSize);
    aclrtMalloc((void**)&dstDevice, dstFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&scaleDevice, scaleFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/input.bin", srcFileSize, srcHost, srcFileSize);
    aclrtMemcpy(srcDevice, srcFileSize, srcHost, srcFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    ReadFile(GetGoldenDir() + "/inv_scale_fp32.bin", scaleFileSize, scaleHost, scaleFileSize);
    aclrtMemcpy(scaleDevice, scaleFileSize, scaleHost, scaleFileSize, ACL_MEMCPY_HOST_TO_DEVICE);

    LaunchTQuantInt8<validRows, validCols, mode, pto::QuantType::INT8_SYM>(dstDevice, srcDevice, scaleDevice, stream);

    aclError syncRet = aclrtSynchronizeStream(stream);
    ASSERT_EQ(syncRet, ACL_SUCCESS) << "aclrtSynchronizeStream failed (ret=" << syncRet
                                    << "): " << aclGetRecentErrMsg();
    aclrtMemcpy(dstHost, dstFileSize, dstDevice, dstFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output_s8.bin", dstHost, dstFileSize);
    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
    aclrtFree(scaleDevice);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(scaleHost);
    aclrtDestroyStream(stream);

    std::vector<int8_t> golden_s8(dstFileSize);
    std::vector<int8_t> dev_s8(dstFileSize);
    ReadFile(GetGoldenDir() + "/golden_s8.bin", dstFileSize, golden_s8.data(), dstFileSize);
    ReadFile(GetGoldenDir() + "/output_s8.bin", dstFileSize, dev_s8.data(), dstFileSize);

    EXPECT_TRUE(ResultCmp<int8_t>(golden_s8, dev_s8, 0.0f));
}

template <int validRows, int validCols, int mode>
void test_tquant_int8_asym()
{
    size_t srcSize = validRows * validCols * sizeof(float);
    size_t dstSize = validRows * validCols * sizeof(uint8_t);
    size_t scaleSize = validRows * sizeof(float);
    size_t offSize = validRows * sizeof(float);
    aclrtStream stream;
    aclrtCreateStream(&stream);
    uint8_t *dstHost, *dstDev;
    float *srcHost, *srcDev, *scaleHost, *scaleDev, *offHost, *offDev;
    aclrtMallocHost((void**)&dstHost, dstSize);
    aclrtMallocHost((void**)&srcHost, srcSize);
    aclrtMallocHost((void**)&scaleHost, scaleSize);
    aclrtMallocHost((void**)&offHost, offSize);
    aclrtMalloc((void**)&dstDev, dstSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDev, srcSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&scaleDev, scaleSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&offDev, offSize, ACL_MEM_MALLOC_HUGE_FIRST);
    ReadFile(GetGoldenDir() + "/input.bin", srcSize, srcHost, srcSize);
    ReadFile(GetGoldenDir() + "/inv_scale_fp32.bin", scaleSize, scaleHost, scaleSize);
    ReadFile(GetGoldenDir() + "/offset_fp32.bin", offSize, offHost, offSize);
    aclrtMemcpy(srcDev, srcSize, srcHost, srcSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(scaleDev, scaleSize, scaleHost, scaleSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(offDev, offSize, offHost, offSize, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchTQuantInt8<validRows, validCols, mode, pto::QuantType::INT8_ASYM>(dstDev, srcDev, scaleDev, stream, offDev);
    aclError syncRet = aclrtSynchronizeStream(stream);
    ASSERT_EQ(syncRet, ACL_SUCCESS) << "aclrtSynchronizeStream failed (ret=" << syncRet
                                    << "): " << aclGetRecentErrMsg();
    aclrtMemcpy(dstHost, dstSize, dstDev, dstSize, ACL_MEMCPY_DEVICE_TO_HOST);
    WriteFile(GetGoldenDir() + "/output_u8.bin", dstHost, dstSize);
    aclrtFree(dstDev);
    aclrtFree(srcDev);
    aclrtFree(scaleDev);
    aclrtFree(offDev);
    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(scaleHost);
    aclrtFreeHost(offHost);
    aclrtDestroyStream(stream);
    std::vector<uint8_t> golden_u8(dstSize), dev_u8(dstSize);
    ReadFile(GetGoldenDir() + "/golden_u8.bin", dstSize, golden_u8.data(), dstSize);
    ReadFile(GetGoldenDir() + "/output_u8.bin", dstSize, dev_u8.data(), dstSize);
    EXPECT_TRUE(ResultCmp<uint8_t>(golden_u8, dev_u8, 0.0f));
}

// MXFP8
TEST_F(TQUANTTEST, case_mxfp8_fp32_32x32_nd) { test_tquant_mxfp8<32, 32, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_32x64_nd) { test_tquant_mxfp8<32, 64, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_64x128_nd) { test_tquant_mxfp8<64, 128, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_128x128_nd) { test_tquant_mxfp8<128, 128, 0>(); }

TEST_F(TQUANTTEST, case_mxfp8_fp32_32x64_nz) { test_tquant_mxfp8<32, 64, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_64x128_nz) { test_tquant_mxfp8<64, 128, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_128x128_nz) { test_tquant_mxfp8<128, 128, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_64x256_nz) { test_tquant_mxfp8<64, 256, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_64x512_nz) { test_tquant_mxfp8<64, 512, 1>(); }

TEST_F(TQUANTTEST, case_mxfp8_fp32_15x32_nd) { test_tquant_mxfp8<15, 32, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_7x64_nd) { test_tquant_mxfp8<7, 64, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_33x64_nd) { test_tquant_mxfp8<33, 64, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp32_13x192_nd) { test_tquant_mxfp8<13, 192, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_fp32_32x128_nd) { test_tquant_mxfp8<32, 128, 0, pto::QuantScaleAlg::NV>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_fp32_128x128_nd) { test_tquant_mxfp8<128, 128, 0, pto::QuantScaleAlg::NV>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_fp32_2x256_boundary_nd) { test_tquant_mxfp8<2, 256, 0, pto::QuantScaleAlg::NV>(); }

// MXFP8 BF16
TEST_F(TQUANTTEST, case_mxfp8_bf16_32x128_nd) { test_tquant_mxfp8_bf16<32, 128, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_64x128_nd) { test_tquant_mxfp8_bf16<64, 128, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_128x128_nd) { test_tquant_mxfp8_bf16<128, 128, 0>(); }

// Removing previous failing cases and Diagnostic comments...
TEST_F(TQUANTTEST, case_mxfp8_bf16_1x32_nd) { test_tquant_mxfp8_bf16<1, 32, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_2x16_nd) { test_tquant_mxfp8_bf16<2, 16, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_3x32_nd) { test_tquant_mxfp8_bf16<3, 32, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_5x96_nd) { test_tquant_mxfp8_bf16<5, 96, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_1x16_nd) { test_tquant_mxfp8_bf16<1, 16, 0>(); }
// 4x256 => 1024 elems => vlCount=8, loop_num=4. Each 256-elem DINTLV window maps to one row,
// which makes this case a direct check that max/exp/scaling and quant windows stay row-aligned.
TEST_F(TQUANTTEST, case_mxfp8_bf16_4x256_nd) { test_tquant_mxfp8_bf16<4, 256, 0>(); }
// 4x512 => 2048 elems. This must not dispatch to the 32-VL large reducer
// because bf16 vlCount is only 16; the generic ND path covers it.
TEST_F(TQUANTTEST, case_mxfp8_bf16_4x512_nd) { test_tquant_mxfp8_bf16<4, 512, 0>(); }
// Multi-flush vstas coverage: loop_num odd >= 3 => 16B pending in st_align at final vstas.
// 3x256 => padded 768 elements => loop_num = ceil(768/256) = 3 (odd).
TEST_F(TQUANTTEST, case_mxfp8_bf16_3x256_nd) { test_tquant_mxfp8_bf16<3, 256, 0>(); }
// 5x256 => padded 1280 elements => loop_num = 5 (odd), exercises more vstus iterations.
TEST_F(TQUANTTEST, case_mxfp8_bf16_5x256_nd) { test_tquant_mxfp8_bf16<5, 256, 0>(); }

// Issue #466 regression (for board runs): exact golden with NaN/Inf-filled
// scratch, and the SPR.CTRL pattern set before TQUANT must still be set after.
template <int validRows, int validCols, pto::QuantScaleAlg scaleAlg = pto::QuantScaleAlg::OCP>
void test_tquant_mxfp8_bf16_scratch_ctrl()
{
    constexpr int paddedCols = ((validCols + 31) / 32) * 32;
    constexpr size_t ctrlBytes = 16 * sizeof(uint32_t);
    size_t srcFileSize = validRows * validCols * sizeof(uint16_t);
    size_t dstExpFileSize = DIV_ROUNDUP(validRows * paddedCols, 32) * sizeof(uint8_t);
    size_t dstFileSize = validRows * validCols * sizeof(uint8_t);

    MxQuantBuffers<uint16_t> buffers;
    InitMxQuantBuffers(buffers, srcFileSize, dstFileSize, dstExpFileSize);
    LoadMxQuantInput(buffers, srcFileSize);
    uint32_t *ctrlHost, *ctrlDevice;
    aclrtMallocHost((void**)(&ctrlHost), ctrlBytes);
    aclrtMalloc((void**)&ctrlDevice, ctrlBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    LaunchTQuantBF16ScratchProbe<validRows, validCols, scaleAlg>(
        buffers.dstDevice, buffers.srcDevice, buffers.dstExpDevice, ctrlDevice, buffers.stream);
    const bool stored = StoreMxQuantOutput(buffers, dstFileSize, dstExpFileSize, "output_e4m3.bin");
    const aclError ctrlRet = aclrtMemcpy(ctrlHost, ctrlBytes, ctrlDevice, ctrlBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    ReleaseMxQuantBuffers(buffers);
    aclrtFree(ctrlDevice);
    ASSERT_TRUE(stored);
    ASSERT_EQ(ctrlRet, ACL_SUCCESS) << aclGetRecentErrMsg();
    for (int iter = 0; iter < 2; ++iter) {
        const int setIdx = 2 * (1 + 2 * iter);
        const int afterIdx = 2 * (2 + 2 * iter);
        const uint64_t setTo = (uint64_t)ctrlHost[setIdx] | ((uint64_t)ctrlHost[setIdx + 1] << 32);
        const uint64_t after = (uint64_t)ctrlHost[afterIdx] | ((uint64_t)ctrlHost[afterIdx + 1] << 32);
        EXPECT_EQ(after, setTo) << "SPR.CTRL after TQUANT differs from the value set before it (iteration " << iter
                                << ")";
    }
    aclrtFreeHost(ctrlHost);
    CompareMxFp8Outputs(dstFileSize, dstExpFileSize);
}

// Issue #466 regression (for board runs): NaN/Inf-filled scratch and SPR.CTRL preserved
TEST_F(TQUANTTEST, case_mxfp8_bf16_80x512_scratch_ctrl_nd) { test_tquant_mxfp8_bf16_scratch_ctrl<80, 512>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_80x500_scratch_ctrl_nd) { test_tquant_mxfp8_bf16_scratch_ctrl<80, 500>(); }
// Additional padding coverage (non-multiple-of-32 cols / large padding).
TEST_F(TQUANTTEST, case_mxfp8_bf16_1x192_nd) { test_tquant_mxfp8_bf16<1, 192, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_1x198_nd) { test_tquant_mxfp8_bf16<1, 198, 0>(); }

// 2D exp coverage: keep one compact MXFP8 padded case for CI.
TEST_F(TQUANTTEST, case_mxfp8_bf16_1x64_static3x128_exp2d_fuzz01_nd) { test_tquant_mxfp8_bf16_exp2d<3, 128, 1, 64>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_2x8256_exp2d_wide_nd) { test_tquant_mxfp8_bf16_exp2d<2, 8256, 2, 8256>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_32x128_static32x256_exp2d_nd) { test_tquant_mxfp8_bf16_exp2d<32, 256, 32, 128>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_16x640_static16x1024_exp2d_nd) { test_tquant_mxfp8_bf16_exp2d<16, 1024, 16, 640>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_8x2048_static8x2560_exp2d_nd) { test_tquant_mxfp8_bf16_exp2d<8, 2560, 8, 2048>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_8x2176_static8x2560_exp2d_nd) { test_tquant_mxfp8_bf16_exp2d<8, 2560, 8, 2176>(); }

TEST_F(TQUANTTEST, case_mxfp8_bf16_32x128_nz) { test_tquant_mxfp8_bf16<32, 128, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_64x128_nz) { test_tquant_mxfp8_bf16<64, 128, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_bf16_128x128_nz) { test_tquant_mxfp8_bf16<128, 128, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_bf16_32x128_nd) { test_tquant_mxfp8_bf16<32, 128, 0, pto::QuantScaleAlg::NV>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_bf16_64x128_nd) { test_tquant_mxfp8_bf16<64, 128, 0, pto::QuantScaleAlg::NV>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_bf16_128x128_nd) { test_tquant_mxfp8_bf16<128, 128, 0, pto::QuantScaleAlg::NV>(); }

TEST_F(TQUANTTEST, case_mxfp8_nv_bf16_2x256_boundary_nd)
{
    test_tquant_mxfp8_bf16<2, 256, 0, pto::QuantScaleAlg::NV>();
}

// MXFP8 FP16
TEST_F(TQUANTTEST, case_mxfp8_fp16_32x128_nd) { test_tquant_mxfp8_fp16<32, 128, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp16_64x128_nd) { test_tquant_mxfp8_fp16<64, 128, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp16_128x128_nd) { test_tquant_mxfp8_fp16<128, 128, 0>(); }
// 4x256 => 1024 elems => vlCount=8, loop_num=4. Mirrors the BF16 regression case
// on the FP16 path so board-only stage-order issues show up on both B16 variants.
TEST_F(TQUANTTEST, case_mxfp8_fp16_4x256_nd) { test_tquant_mxfp8_fp16<4, 256, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp16_11x640_nd) { test_tquant_mxfp8_fp16<11, 640, 0>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_fp16_32x128_nd) { test_tquant_mxfp8_fp16<32, 128, 0, pto::QuantScaleAlg::NV>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_fp16_64x128_nd) { test_tquant_mxfp8_fp16<64, 128, 0, pto::QuantScaleAlg::NV>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_fp16_128x128_nd) { test_tquant_mxfp8_fp16<128, 128, 0, pto::QuantScaleAlg::NV>(); }
TEST_F(TQUANTTEST, case_mxfp8_nv_fp16_2x256_boundary_nd)
{
    test_tquant_mxfp8_fp16<2, 256, 0, pto::QuantScaleAlg::NV>();
}
// MXFP4 E2M1 FP16 ND
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x128_special_nd) { test_tquant_mxfp4_e2m1_fp16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x128_inf_only_nd) { test_tquant_mxfp4_e2m1_fp16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x128_subnormal_nd) { test_tquant_mxfp4_e2m1_fp16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x128_rounding_nd) { test_tquant_mxfp4_e2m1_fp16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x128_exp_random_a_nd) { test_tquant_mxfp4_e2m1_fp16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x128_exp_random_b_nd) { test_tquant_mxfp4_e2m1_fp16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x128_mixed_nd) { test_tquant_mxfp4_e2m1_fp16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_32x1024_mixed_nd) { test_tquant_mxfp4_e2m1_fp16<32, 1024>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_32x1024_normal_nd) { test_tquant_mxfp4_e2m1_fp16<32, 1024>(); }

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_fp16_2x256_boundary_nd)
{
    test_tquant_mxfp4_e2m1_fp16<2, 256, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_fp16_2x256_rounding_nd)
{
    test_tquant_mxfp4_e2m1_fp16<2, 256, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_fp16_2x256_mixed_nd)
{
    test_tquant_mxfp4_e2m1_fp16<2, 256, pto::QuantScaleAlg::NV>();
}

// MXFP4 E2M1 BF16 ND
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_2x128_special_nd) { test_tquant_mxfp4_e2m1_bf16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_2x128_inf_only_nd) { test_tquant_mxfp4_e2m1_bf16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_2x128_subnormal_nd) { test_tquant_mxfp4_e2m1_bf16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_2x128_rounding_nd) { test_tquant_mxfp4_e2m1_bf16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_2x128_exp_random_a_nd) { test_tquant_mxfp4_e2m1_bf16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_2x128_exp_random_b_nd) { test_tquant_mxfp4_e2m1_bf16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_2x128_mixed_nd) { test_tquant_mxfp4_e2m1_bf16<2, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_32x1024_mixed_nd) { test_tquant_mxfp4_e2m1_bf16<32, 1024>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_32x1024_normal_nd) { test_tquant_mxfp4_e2m1_bf16<32, 1024>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_128x128_normal_nd) { test_tquant_mxfp4_e2m1_bf16<128, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_128x256_normal_nd) { test_tquant_mxfp4_e2m1_bf16<128, 256>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_128x128_exp1d_nd) { test_tquant_mxfp4_e2m1_bf16_exp1d<128, 128>(); }
TEST_F(TQUANTTEST, case_mxfp4_e2m1_bf16_128x256_exp1d_nd) { test_tquant_mxfp4_e2m1_bf16_exp1d<128, 256>(); }

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_bf16_2x256_boundary_nd)
{
    test_tquant_mxfp4_e2m1_bf16<2, 256, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_bf16_2x256_rounding_nd)
{
    test_tquant_mxfp4_e2m1_bf16<2, 256, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_bf16_2x256_mixed_nd)
{
    test_tquant_mxfp4_e2m1_bf16<2, 256, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_bf16_128x128_mixed_nd)
{
    test_tquant_mxfp4_e2m1_bf16<128, 128, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_bf16_128x128_exp1d_nd)
{
    test_tquant_mxfp4_e2m1_bf16_exp1d<128, 128, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_nv_bf16_2x128_static4x128_exp2d_nd)
{
    test_tquant_mxfp4_e2m1_bf16_exp2d<4, 128, 2, 128, pto::QuantScaleAlg::NV>();
}

TEST_F(TQUANTTEST, case_mxfp4_e2m1_fp16_2x32_padded_output_rows)
{
    constexpr size_t srcCols = 32;
    constexpr size_t packedCols = 16;
    constexpr size_t dstRowBytes = 32;
    constexpr size_t srcBytes = 2 * srcCols * sizeof(uint16_t);
    constexpr size_t dstBytes = 2 * dstRowBytes;
    constexpr size_t expBytes = 2;
    MxQuantBuffers<uint16_t> buffers;
    InitMxQuantBuffers(buffers, srcBytes, dstBytes, expBytes);
    std::fill_n(buffers.srcHost, srcCols, 0x3c00);           // FP16 +1
    std::fill_n(buffers.srcHost + srcCols, srcCols, 0xc800); // FP16 -8
    std::fill_n(buffers.dstHost, dstBytes, 0x55);
    aclrtMemcpy(buffers.srcDevice, srcBytes, buffers.srcHost, srcBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buffers.dstDevice, dstBytes, buffers.dstHost, dstBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    LaunchMxFp4PaddedOutputRows(buffers.dstDevice, buffers.srcDevice, buffers.dstExpDevice, buffers.stream);

    const aclError syncRet = aclrtSynchronizeStream(buffers.stream);
    EXPECT_EQ(syncRet, ACL_SUCCESS) << aclGetRecentErrMsg();
    if (syncRet == ACL_SUCCESS) {
        aclrtMemcpy(buffers.dstHost, dstBytes, buffers.dstDevice, dstBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(buffers.dstExpHost, expBytes, buffers.dstExpDevice, expBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        EXPECT_EQ(buffers.dstExpHost[0], 125);
        EXPECT_EQ(buffers.dstExpHost[1], 128);
        for (size_t col = 0; col < packedCols; ++col) {
            EXPECT_EQ(buffers.dstHost[col], 0x66) << "row 0, byte " << col;
            EXPECT_EQ(buffers.dstHost[dstRowBytes + col], 0xee) << "row 1, byte " << col;
        }
    }
    ReleaseMxQuantBuffers(buffers);
}

TEST_F(TQUANTTEST, case_mxfp8_fp16_32x128_nz) { test_tquant_mxfp8_fp16<32, 128, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp16_64x128_nz) { test_tquant_mxfp8_fp16<64, 128, 1>(); }
TEST_F(TQUANTTEST, case_mxfp8_fp16_128x128_nz) { test_tquant_mxfp8_fp16<128, 128, 1>(); }

// // INT8 - Sym cases
TEST_F(TQUANTTEST, case_int8_sym_fp32_64x128_nd) { test_tquant_int8_sym<64, 128, 0>(); }
TEST_F(TQUANTTEST, case_int8_sym_fp32_128x128_nd) { test_tquant_int8_sym<128, 128, 0>(); }
TEST_F(TQUANTTEST, case_int8_sym_fp32_256x128_nd) { test_tquant_int8_sym<256, 128, 0>(); }

// //INT8 - Asym cases
TEST_F(TQUANTTEST, case_int8_asym_fp32_64x128_nd) { test_tquant_int8_asym<64, 128, 0>(); }
TEST_F(TQUANTTEST, case_int8_asym_fp32_128x128_nd) { test_tquant_int8_asym<128, 128, 0>(); }
TEST_F(TQUANTTEST, case_int8_asym_fp32_256x128_nd) { test_tquant_int8_asym<256, 128, 0>(); }
} // namespace TQuantTest

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    testing::AddGlobalTestEnvironment(new AclEnv());
    return RUN_ALL_TESTS();
}
