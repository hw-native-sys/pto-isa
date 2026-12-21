/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "acl/acl.h"
#include "test_common.h"
#include <cstdint>
#include <cstdlib>
using namespace std;
using namespace PtoTestCommon;

static void CheckAcl(aclError ret, const char* op)
{
    if (ret != ACL_SUCCESS) {
        printf("ACL error: %s failed, ret=%d\n", op, static_cast<int>(ret));
        exit(1);
    }
}

template <typename T>
void LaunchGEMME2E(uint8_t* out, uint8_t* src0, uint8_t* src1, void* stream);

template <
    typename T, typename U, typename S, uint32_t blockDim, uint32_t m, uint32_t k, uint32_t n, uint32_t singleCoreM,
    uint32_t singleCoreK, uint32_t singleCoreN, uint32_t baseM, uint32_t baseK, uint32_t baseN, uint32_t stepM,
    uint32_t stepKa, uint32_t stepKb, uint32_t stepN>
void GemmE2E()
{
    constexpr size_t cElementCount = static_cast<size_t>(m) * n;
    size_t aFileSize = static_cast<size_t>(m) * k * sizeof(U); // uint16_t represent half
    size_t bFileSize = static_cast<size_t>(k) * n * sizeof(S); // uint16_t represent half
    size_t cFileSize = cElementCount * sizeof(T);

    CheckAcl(aclInit(nullptr), "aclInit");
    CheckAcl(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream stream;
    CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

    uint8_t *dstHost, *src0Host, *src1Host;
    uint8_t *dstDevice, *src0Device, *src1Device;

    CheckAcl(aclrtMallocHost((void**)(&dstHost), cFileSize), "aclrtMallocHost(dstHost)");
    CheckAcl(aclrtMallocHost((void**)(&src0Host), aFileSize), "aclrtMallocHost(src0Host)");
    CheckAcl(aclrtMallocHost((void**)(&src1Host), bFileSize), "aclrtMallocHost(src1Host)");

    CheckAcl(aclrtMalloc((void**)&dstDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(dstDevice)");
    CheckAcl(aclrtMalloc((void**)&src0Device, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(src0Device)");
    CheckAcl(aclrtMalloc((void**)&src1Device, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc(src1Device)");

    ReadFile("../input/x1_gm.bin", aFileSize, src0Host, aFileSize);
    ReadFile("../input/x2_gm.bin", bFileSize, src1Host, bFileSize);

    CheckAcl(aclrtMemcpy(src0Device, aFileSize, src0Host, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(src0)");
    CheckAcl(aclrtMemcpy(src1Device, bFileSize, src1Host, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy(src1)");
    LaunchGEMME2E<U>(dstDevice, src0Device, src1Device, stream);

    CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
    CheckAcl(aclrtMemcpy(dstHost, cFileSize, dstDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST), "aclrtMemcpy(dst)");

    WriteFile("../output/output_z.bin", dstHost, cFileSize);

    aclrtFree(dstDevice);
    aclrtFree(src0Device);
    aclrtFree(src1Device);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(src0Host);
    aclrtFreeHost(src1Host);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<T> golden(cElementCount);
    std::vector<T> devFinal(cElementCount);
    ReadFile("../output/golden.bin", cFileSize, golden.data(), cFileSize);
    ReadFile("../output/output_z.bin", cFileSize, devFinal.data(), cFileSize);

    bool ret = ResultCmp(golden, devFinal, 0.001f);
    if (ret) {
        printf("test success: GEMM result precision comparison passed\n");
    } else {
        printf("test failed: GEMM result precision comparison failed\n");
    }
}

int main()
{
    constexpr uint32_t m = 6144;
    constexpr uint32_t k = 6144;
    constexpr uint32_t n = 6144;
    constexpr uint32_t singleCoreM = 1536;
    constexpr uint32_t singleCoreK = 6144;
    constexpr uint32_t singleCoreN = 1024;
    constexpr uint32_t blockDim = 24;
    constexpr uint32_t baseM = 128;
    constexpr uint32_t baseK = 64;
    constexpr uint32_t baseN = 256;
    constexpr uint32_t stepM = 1;
    constexpr uint32_t stepKa = 4;
    constexpr uint32_t stepKb = 4;
    constexpr uint32_t stepN = 1;

    GemmE2E<
        float, uint16_t, uint16_t, blockDim, m, k, n, singleCoreM, singleCoreK, singleCoreN, baseM, baseK, baseN, stepM,
        stepKa, stepKb, stepN>();
}
