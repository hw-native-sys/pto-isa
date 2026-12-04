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

template <int32_t tilingKey>
void LaunchTMOVAcc2VecNZ2ND(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecNZ2DN(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecRowMaxOnlyNZ2ND(uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecRowMaxOnlyNZ2DN(uint8_t* out, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecFBQuantNZ2ND(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecSCQuantNZ2ND(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecFBQuantNZ2DN(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, uint8_t* src2, void* stream);

template <int32_t tilingKey>
void LaunchTMOVAcc2VecSCQuantNZ2DN(
    uint8_t* out, uint8_t* outGMax, uint8_t* outRMax, uint8_t* src0, uint8_t* src1, void* stream);

class TMOVTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    return "../" + suiteName + "." + caseName;
}

template <int32_t funcKey, typename CType, typename AType, typename BType, int32_t key>
void tmov_acc2vec_rowmax_only_test(uint32_t M, uint32_t K, uint32_t N)
{
    size_t aFileSize = M * K * sizeof(AType);
    size_t bFileSize = K * N * sizeof(BType);
    size_t cFileSize = M * N * sizeof(CType);
    size_t rMaxFileSize = M * sizeof(CType);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint8_t *dstHost, *rMaxHost, *src0Host, *src1Host;
    uint8_t *dstDevice, *rMaxDevice, *src0Device, *src1Device;

    aclrtMallocHost((void**)(&dstHost), cFileSize);
    aclrtMallocHost((void**)(&rMaxHost), rMaxFileSize);
    aclrtMallocHost((void**)(&src0Host), aFileSize);
    aclrtMallocHost((void**)(&src1Host), bFileSize);

    aclrtMalloc((void**)&dstDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&rMaxDevice, rMaxFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0Device, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/x1_gm.bin", aFileSize, src0Host, aFileSize);
    ReadFile(GetGoldenDir() + "/x2_gm.bin", bFileSize, src1Host, bFileSize);
    aclrtMemset(dstDevice, cFileSize, 0, cFileSize);
    aclrtMemset(rMaxDevice, rMaxFileSize, 0, rMaxFileSize);

    aclrtMemcpy(src0Device, aFileSize, src0Host, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, bFileSize, src1Host, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if constexpr (funcKey == 1) {
        LaunchTMOVAcc2VecRowMaxOnlyNZ2ND<key>(dstDevice, rMaxDevice, src0Device, src1Device, stream);
    } else if constexpr (funcKey == 3) {
        LaunchTMOVAcc2VecRowMaxOnlyNZ2DN<key>(dstDevice, rMaxDevice, src0Device, src1Device, stream);
    }

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, cFileSize, dstDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(rMaxHost, rMaxFileSize, rMaxDevice, rMaxFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output_z.bin", dstHost, cFileSize);
    WriteFile(GetGoldenDir() + "/output_rmax.bin", rMaxHost, rMaxFileSize);

    aclrtFree(dstDevice);
    aclrtFree(rMaxDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(rMaxHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<CType> golden(cFileSize / sizeof(CType));
    std::vector<CType> devFinal(cFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden.bin", cFileSize, golden.data(), cFileSize);
    ReadFile(GetGoldenDir() + "/output_z.bin", cFileSize, devFinal.data(), cFileSize);
    bool ret = ResultCmp(golden, devFinal, 0.001f);

    std::vector<CType> rMaxGolden(rMaxFileSize / sizeof(CType));
    std::vector<CType> rMaxDev(rMaxFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden_rmax.bin", rMaxFileSize, rMaxGolden.data(), rMaxFileSize);
    ReadFile(GetGoldenDir() + "/output_rmax.bin", rMaxFileSize, rMaxDev.data(), rMaxFileSize);
    bool rMaxRet = ResultCmp(rMaxGolden, rMaxDev, 0.001f);

    EXPECT_TRUE(ret);
    EXPECT_TRUE(rMaxRet);
}

template <int32_t funcKey, typename CType, typename AType, typename BType, int32_t key>
void tmov_acc2vec_test(uint32_t M, uint32_t K, uint32_t N)
{
    size_t aFileSize = M * K * sizeof(AType);
    size_t bFileSize = K * N * sizeof(BType);
    size_t cFileSize = M * N * sizeof(CType);
    constexpr uint32_t groupNum = 8;
    size_t gMaxFileSize = M * ((N + groupNum - 1) / groupNum) * sizeof(CType);
    size_t rMaxFileSize = M * sizeof(CType);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint8_t *dstHost, *gMaxHost, *rMaxHost, *src0Host, *src1Host;
    uint8_t *dstDevice, *gMaxDevice, *rMaxDevice, *src0Device, *src1Device;

    aclrtMallocHost((void**)(&dstHost), cFileSize);
    aclrtMallocHost((void**)(&gMaxHost), gMaxFileSize);
    aclrtMallocHost((void**)(&rMaxHost), rMaxFileSize);
    aclrtMallocHost((void**)(&src0Host), aFileSize);
    aclrtMallocHost((void**)(&src1Host), bFileSize);

    aclrtMalloc((void**)&dstDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&gMaxDevice, gMaxFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&rMaxDevice, rMaxFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0Device, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/x1_gm.bin", aFileSize, src0Host, aFileSize);
    ReadFile(GetGoldenDir() + "/x2_gm.bin", bFileSize, src1Host, bFileSize);
    aclrtMemset(dstDevice, cFileSize, 0, cFileSize);
    aclrtMemset(gMaxDevice, gMaxFileSize, 0, gMaxFileSize);
    aclrtMemset(rMaxDevice, rMaxFileSize, 0, rMaxFileSize);

    aclrtMemcpy(src0Device, aFileSize, src0Host, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, bFileSize, src1Host, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if constexpr (funcKey == 1) {
        LaunchTMOVAcc2VecNZ2ND<key>(dstDevice, gMaxDevice, rMaxDevice, src0Device, src1Device, stream);
    } else if constexpr (funcKey == 3) {
        LaunchTMOVAcc2VecNZ2DN<key>(dstDevice, gMaxDevice, rMaxDevice, src0Device, src1Device, stream);
    } else if constexpr (funcKey == 4) {
        LaunchTMOVAcc2VecSCQuantNZ2ND<key>(dstDevice, gMaxDevice, rMaxDevice, src0Device, src1Device, stream);
    } else if constexpr (funcKey == 5) {
        LaunchTMOVAcc2VecSCQuantNZ2DN<key>(dstDevice, gMaxDevice, rMaxDevice, src0Device, src1Device, stream);
    }

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, cFileSize, dstDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(gMaxHost, gMaxFileSize, gMaxDevice, gMaxFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(rMaxHost, rMaxFileSize, rMaxDevice, rMaxFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output_z.bin", dstHost, cFileSize);
    WriteFile(GetGoldenDir() + "/output_gmax.bin", gMaxHost, gMaxFileSize);
    WriteFile(GetGoldenDir() + "/output_rmax.bin", rMaxHost, rMaxFileSize);

    aclrtFree(dstDevice);
    aclrtFree(gMaxDevice);
    aclrtFree(rMaxDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(gMaxHost);
    aclrtFreeHost(rMaxHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<CType> golden(cFileSize / sizeof(CType));
    std::vector<CType> devFinal(cFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden.bin", cFileSize, golden.data(), cFileSize);
    ReadFile(GetGoldenDir() + "/output_z.bin", cFileSize, devFinal.data(), cFileSize);

    bool ret = ResultCmp(golden, devFinal, 0.001f);

    std::vector<CType> gMaxGolden(gMaxFileSize / sizeof(CType));
    std::vector<CType> gMaxDev(gMaxFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden_gmax.bin", gMaxFileSize, gMaxGolden.data(), gMaxFileSize);
    ReadFile(GetGoldenDir() + "/output_gmax.bin", gMaxFileSize, gMaxDev.data(), gMaxFileSize);
    bool gMaxRet = ResultCmp(gMaxGolden, gMaxDev, 0.001f);

    std::vector<CType> rMaxGolden(rMaxFileSize / sizeof(CType));
    std::vector<CType> rMaxDev(rMaxFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden_rmax.bin", rMaxFileSize, rMaxGolden.data(), rMaxFileSize);
    ReadFile(GetGoldenDir() + "/output_rmax.bin", rMaxFileSize, rMaxDev.data(), rMaxFileSize);
    bool rMaxRet = ResultCmp(rMaxGolden, rMaxDev, 0.001f);

    EXPECT_TRUE(ret);
    EXPECT_TRUE(gMaxRet);
    EXPECT_TRUE(rMaxRet);
}

template <int32_t funcKey, typename CType, typename AType, typename BType, typename QuantType, int32_t key>
void tmov_acc2vec_fb_quant_test(uint32_t M, uint32_t K, uint32_t N)
{
    size_t aFileSize = M * K * sizeof(AType);
    size_t bFileSize = K * N * sizeof(BType);
    size_t cFileSize = M * N * sizeof(CType);
    size_t FBQuantFileSize = N * sizeof(QuantType);
    constexpr uint32_t groupNum = 8;
    size_t gMaxFileSize = M * ((N + groupNum - 1) / groupNum) * sizeof(CType);
    size_t rMaxFileSize = M * sizeof(CType);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint8_t *dstHost, *gMaxHost, *rMaxHost, *src0Host, *src1Host, *src2Host;
    uint8_t *dstDevice, *gMaxDevice, *rMaxDevice, *src0Device, *src1Device, *src2Device;

    aclrtMallocHost((void**)(&dstHost), cFileSize);
    aclrtMallocHost((void**)(&gMaxHost), gMaxFileSize);
    aclrtMallocHost((void**)(&rMaxHost), rMaxFileSize);
    aclrtMallocHost((void**)(&src0Host), aFileSize);
    aclrtMallocHost((void**)(&src1Host), bFileSize);
    aclrtMallocHost((void**)(&src2Host), FBQuantFileSize);

    aclrtMalloc((void**)&dstDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&gMaxDevice, gMaxFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&rMaxDevice, rMaxFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src0Device, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src1Device, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&src2Device, FBQuantFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/x1_gm.bin", aFileSize, src0Host, aFileSize);
    ReadFile(GetGoldenDir() + "/x2_gm.bin", bFileSize, src1Host, bFileSize);
    ReadFile(GetGoldenDir() + "/quant_gm.bin", FBQuantFileSize, src2Host, FBQuantFileSize);
    aclrtMemset(dstDevice, cFileSize, 0, cFileSize);
    aclrtMemset(gMaxDevice, gMaxFileSize, 0, gMaxFileSize);
    aclrtMemset(rMaxDevice, rMaxFileSize, 0, rMaxFileSize);

    aclrtMemcpy(src0Device, aFileSize, src0Host, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src1Device, bFileSize, src1Host, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(src2Device, FBQuantFileSize, src2Host, FBQuantFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    if constexpr (funcKey == 1) {
        LaunchTMOVAcc2VecFBQuantNZ2ND<key>(
            dstDevice, gMaxDevice, rMaxDevice, src0Device, src1Device, src2Device, stream);
    } else if constexpr (funcKey == 3) {
        LaunchTMOVAcc2VecFBQuantNZ2DN<key>(
            dstDevice, gMaxDevice, rMaxDevice, src0Device, src1Device, src2Device, stream);
    }

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, cFileSize, dstDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(gMaxHost, gMaxFileSize, gMaxDevice, gMaxFileSize, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(rMaxHost, rMaxFileSize, rMaxDevice, rMaxFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output_z.bin", dstHost, cFileSize);
    WriteFile(GetGoldenDir() + "/output_gmax.bin", gMaxHost, gMaxFileSize);
    WriteFile(GetGoldenDir() + "/output_rmax.bin", rMaxHost, rMaxFileSize);

    aclrtFree(dstDevice);
    aclrtFree(gMaxDevice);
    aclrtFree(rMaxDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);
    aclrtFree(src2Device);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(gMaxHost);
    aclrtFreeHost(rMaxHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtFreeHost(src2Host);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<CType> golden(cFileSize / sizeof(CType));
    std::vector<CType> devFinal(cFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden.bin", cFileSize, golden.data(), cFileSize);
    ReadFile(GetGoldenDir() + "/output_z.bin", cFileSize, devFinal.data(), cFileSize);

    bool ret = ResultCmp(golden, devFinal, 0.001f);

    std::vector<CType> gMaxGolden(gMaxFileSize / sizeof(CType));
    std::vector<CType> gMaxDev(gMaxFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden_gmax.bin", gMaxFileSize, gMaxGolden.data(), gMaxFileSize);
    ReadFile(GetGoldenDir() + "/output_gmax.bin", gMaxFileSize, gMaxDev.data(), gMaxFileSize);
    bool gMaxRet = ResultCmp(gMaxGolden, gMaxDev, 0.001f);

    std::vector<CType> rMaxGolden(rMaxFileSize / sizeof(CType));
    std::vector<CType> rMaxDev(rMaxFileSize / sizeof(CType));
    ReadFile(GetGoldenDir() + "/golden_rmax.bin", rMaxFileSize, rMaxGolden.data(), rMaxFileSize);
    ReadFile(GetGoldenDir() + "/output_rmax.bin", rMaxFileSize, rMaxDev.data(), rMaxFileSize);
    bool rMaxRet = ResultCmp(rMaxGolden, rMaxDev, 0.001f);

    EXPECT_TRUE(ret);
    EXPECT_TRUE(gMaxRet);
    EXPECT_TRUE(rMaxRet);
}

TEST_F(TMOVTest, case_nz2nd_fp32) { tmov_acc2vec_test<1, uint32_t, uint16_t, uint16_t, 1>(60, 127, 120); }
TEST_F(TMOVTest, case_nz2nd_fp16) { tmov_acc2vec_test<1, uint16_t, uint16_t, uint16_t, 2>(110, 100, 80); }
TEST_F(TMOVTest, case_nz2nd_bf16) { tmov_acc2vec_test<1, uint16_t, uint16_t, uint16_t, 3>(6, 7, 8); }

TEST_F(TMOVTest, case_nz2nd_fp32_scalar_quant) { tmov_acc2vec_test<4, uint32_t, uint16_t, uint16_t, 1>(60, 127, 120); }
TEST_F(TMOVTest, case_nz2nd_fp16_scalar_quant) { tmov_acc2vec_test<4, uint16_t, uint16_t, uint16_t, 2>(110, 100, 80); }
TEST_F(TMOVTest, case_nz2nd_bf16_scalar_quant) { tmov_acc2vec_test<4, uint16_t, uint16_t, uint16_t, 3>(6, 7, 8); }

TEST_F(TMOVTest, case_nz2nd_fp32_tensor_quant)
{
    tmov_acc2vec_fb_quant_test<1, uint32_t, uint16_t, uint16_t, uint64_t, 1>(60, 127, 120);
}
TEST_F(TMOVTest, case_nz2nd_fp16_tensor_quant)
{
    tmov_acc2vec_fb_quant_test<1, uint16_t, uint16_t, uint16_t, uint64_t, 2>(110, 100, 80);
}
TEST_F(TMOVTest, case_nz2nd_bf16_tensor_quant)
{
    tmov_acc2vec_fb_quant_test<1, uint16_t, uint16_t, uint16_t, uint64_t, 3>(6, 7, 8);
}

TEST_F(TMOVTest, case_nz2dn_fp32) { tmov_acc2vec_test<3, uint32_t, uint32_t, uint32_t, 1>(8, 7, 6); }
TEST_F(TMOVTest, case_nz2dn_fp16) { tmov_acc2vec_test<3, uint16_t, uint16_t, uint16_t, 2>(112, 48, 95); }
TEST_F(TMOVTest, case_nz2dn_bf16) { tmov_acc2vec_test<3, uint16_t, uint16_t, uint16_t, 3>(48, 31, 31); }

TEST_F(TMOVTest, case_nz2dn_fp32_scalar_quant) { tmov_acc2vec_test<5, uint32_t, uint32_t, uint32_t, 1>(8, 7, 6); }
TEST_F(TMOVTest, case_nz2dn_fp16_scalar_quant) { tmov_acc2vec_test<5, uint16_t, uint16_t, uint16_t, 2>(112, 48, 95); }
TEST_F(TMOVTest, case_nz2dn_bf16_scalar_quant) { tmov_acc2vec_test<5, uint16_t, uint16_t, uint16_t, 3>(48, 31, 31); }

TEST_F(TMOVTest, case_nz2dn_fp32_tensor_quant)
{
    tmov_acc2vec_fb_quant_test<3, uint32_t, uint32_t, uint32_t, uint64_t, 1>(8, 7, 6);
}
TEST_F(TMOVTest, case_nz2dn_fp16_tensor_quant)
{
    tmov_acc2vec_fb_quant_test<3, uint16_t, uint16_t, uint16_t, uint64_t, 2>(112, 48, 95);
}
TEST_F(TMOVTest, case_nz2dn_bf16_tensor_quant)
{
    tmov_acc2vec_fb_quant_test<3, uint16_t, uint16_t, uint16_t, uint64_t, 3>(48, 31, 31);
}

TEST_F(TMOVTest, case_nz2nd_fp32_rowmax_only)
{
    tmov_acc2vec_rowmax_only_test<1, uint32_t, uint16_t, uint16_t, 1>(60, 127, 120);
}
TEST_F(TMOVTest, case_nz2nd_fp16_rowmax_only)
{
    tmov_acc2vec_rowmax_only_test<1, uint16_t, uint16_t, uint16_t, 2>(110, 100, 80);
}
TEST_F(TMOVTest, case_nz2nd_bf16_rowmax_only)
{
    tmov_acc2vec_rowmax_only_test<1, uint16_t, uint16_t, uint16_t, 3>(6, 7, 8);
}

TEST_F(TMOVTest, case_nz2dn_fp32_rowmax_only)
{
    tmov_acc2vec_rowmax_only_test<3, uint32_t, uint32_t, uint32_t, 1>(8, 7, 6);
}
TEST_F(TMOVTest, case_nz2dn_fp16_rowmax_only)
{
    tmov_acc2vec_rowmax_only_test<3, uint16_t, uint16_t, uint16_t, 2>(112, 48, 95);
}
TEST_F(TMOVTest, case_nz2dn_bf16_rowmax_only)
{
    tmov_acc2vec_rowmax_only_test<3, uint16_t, uint16_t, uint16_t, 3>(48, 31, 31);
}
