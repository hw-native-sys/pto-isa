/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "acl/acl.h"
#include "test_common.h"
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>
#include <climits>
#include <string>
#include <vector>

using namespace PtoTestCommon;

void LaunchTQuantGMax(
    uint16_t* srcA, uint16_t* srcB, uint16_t* outVec, uint16_t* outGMax, uint8_t* outFp8, uint8_t* outExp,
    void* stream);

class TQuantGMaxTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// run_st.py: gen_data writes build/<Suite.Case>/ ; binary runs from build/bin/.
// Prefer path next to the executable so a non-bin cwd still finds goldens.
static bool IsDir(const std::string& path)
{
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string Dirname(const std::string& path)
{
    const auto pos = path.find_last_of('/');
    if (pos == std::string::npos) {
        return ".";
    }
    if (pos == 0) {
        return "/";
    }
    return path.substr(0, pos);
}

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseDir = std::string(testInfo->test_suite_name()) + "." + testInfo->name();

    std::vector<std::string> candidates;
    candidates.push_back("../" + caseDir); // cwd == build/bin (run_st.py)
    candidates.push_back(caseDir);         // cwd == build
    candidates.push_back("./" + caseDir);

    char exeBuf[PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", exeBuf, sizeof(exeBuf) - 1);
    if (n > 0) {
        exeBuf[n] = '\0';
        candidates.insert(candidates.begin(), Dirname(std::string(exeBuf)) + "/../" + caseDir);
    }

    for (const auto& cand : candidates) {
        if (IsDir(cand)) {
            return cand;
        }
    }

    char cwdBuf[PATH_MAX];
    const char* cwd = getcwd(cwdBuf, sizeof(cwdBuf)) ? cwdBuf : "<unknown>";
    ADD_FAILURE() << "Golden dir not found for " << caseDir << " (cwd=" << cwd
                  << "). Run via run_st.py so gen_data.py creates build/" << caseDir
                  << "/ (build_st.py does not generate goldens).";
    return "../" + caseDir;
}

// A[128,128]@B[128,128] bf16 -> C fp32 -> FIXP MaxTrack (F322BF16, group 32)
// -> TPOP vec+gMax -> TQUANT BF16->MXFP8 (OCP). All outputs are exact:
// integer-valued inputs keep every intermediate representable in bf16.
void TQuantGMaxTestFunc()
{
    constexpr uint32_t tileM = 128;
    constexpr uint32_t tileN = 128;
    constexpr uint32_t groupNum = 32;
    constexpr uint32_t gMaxStorageCols = 16; // 4 groups of 32 padded to 32 B
    constexpr uint32_t expStride = 32;       // 32-B-aligned exp scratch row (TQUANT contract)
    constexpr uint32_t expCount = tileM * expStride;

    size_t abCount = static_cast<size_t>(tileM) * tileN;
    size_t abBytes = abCount * sizeof(uint16_t);
    size_t vecBytes = abBytes;
    size_t gMaxBytes = static_cast<size_t>(tileM) * gMaxStorageCols * sizeof(uint16_t);
    size_t fp8Bytes = abCount;
    size_t expBytes = expCount;

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint16_t* srcAHost = nullptr;
    uint16_t* srcBHost = nullptr;
    uint16_t* outVecHost = nullptr;
    uint16_t* outGMaxHost = nullptr;
    uint8_t* outFp8Host = nullptr;
    uint8_t* outExpHost = nullptr;
    uint16_t* srcADevice = nullptr;
    uint16_t* srcBDevice = nullptr;
    uint16_t* outVecDevice = nullptr;
    uint16_t* outGMaxDevice = nullptr;
    uint8_t* outFp8Device = nullptr;
    uint8_t* outExpDevice = nullptr;

    aclrtMallocHost((void**)(&srcAHost), abBytes);
    aclrtMallocHost((void**)(&srcBHost), abBytes);
    aclrtMallocHost((void**)(&outVecHost), vecBytes);
    aclrtMallocHost((void**)(&outGMaxHost), gMaxBytes);
    aclrtMallocHost((void**)(&outFp8Host), fp8Bytes);
    aclrtMallocHost((void**)(&outExpHost), expBytes);

    aclrtMalloc((void**)&srcADevice, abBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcBDevice, abBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&outVecDevice, vecBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&outGMaxDevice, gMaxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&outFp8Device, fp8Bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&outExpDevice, expBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    ReadFile(GetGoldenDir() + "/x1_gm.bin", abBytes, srcAHost, abBytes);
    ReadFile(GetGoldenDir() + "/x2_gm.bin", abBytes, srcBHost, abBytes);

    aclrtMemcpy(srcADevice, abBytes, srcAHost, abBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(srcBDevice, abBytes, srcBHost, abBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    LaunchTQuantGMax(srcADevice, srcBDevice, outVecDevice, outGMaxDevice, outFp8Device, outExpDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(outVecHost, vecBytes, outVecDevice, vecBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(outGMaxHost, gMaxBytes, outGMaxDevice, gMaxBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(outFp8Host, fp8Bytes, outFp8Device, fp8Bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(outExpHost, expBytes, outExpDevice, expBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    const std::string goldenDir = GetGoldenDir();
    WriteFile(goldenDir + "/output_vec.bin", outVecHost, vecBytes);
    WriteFile(goldenDir + "/output_gmax.bin", outGMaxHost, gMaxBytes);
    WriteFile(goldenDir + "/output_fp8.bin", outFp8Host, fp8Bytes);
    WriteFile(goldenDir + "/output_exp.bin", outExpHost, expBytes);

    aclrtFree(srcADevice);
    aclrtFree(srcBDevice);
    aclrtFree(outVecDevice);
    aclrtFree(outGMaxDevice);
    aclrtFree(outFp8Device);
    aclrtFree(outExpDevice);
    aclrtFreeHost(srcAHost);
    aclrtFreeHost(srcBHost);
    aclrtFreeHost(outVecHost);
    aclrtFreeHost(outGMaxHost);
    aclrtFreeHost(outFp8Host);
    aclrtFreeHost(outExpHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    std::vector<uint16_t> goldenVec(abCount);
    std::vector<uint16_t> goldenGMax(tileM * gMaxStorageCols);
    std::vector<uint8_t> goldenFp8(abCount);
    std::vector<uint8_t> goldenExp(expCount);
    std::vector<uint16_t> outVec(abCount);
    std::vector<uint16_t> outGMax(tileM * gMaxStorageCols);
    std::vector<uint8_t> outFp8(abCount);
    std::vector<uint8_t> outExp(expCount);

    ReadFile(goldenDir + "/golden_vec.bin", vecBytes, goldenVec.data(), vecBytes);
    ReadFile(goldenDir + "/golden_gmax.bin", gMaxBytes, goldenGMax.data(), gMaxBytes);
    ReadFile(goldenDir + "/golden_fp8.bin", fp8Bytes, goldenFp8.data(), fp8Bytes);
    ReadFile(goldenDir + "/golden_exp.bin", expBytes, goldenExp.data(), expBytes);
    ReadFile(goldenDir + "/output_vec.bin", vecBytes, outVec.data(), vecBytes);
    ReadFile(goldenDir + "/output_gmax.bin", gMaxBytes, outGMax.data(), gMaxBytes);
    ReadFile(goldenDir + "/output_fp8.bin", fp8Bytes, outFp8.data(), fp8Bytes);
    ReadFile(goldenDir + "/output_exp.bin", expBytes, outExp.data(), expBytes);

    // bf16 F322BF16 conversion of integer-valued C is exact: bit-exact compare.
    std::cout << "vec compare:" << std::endl;
    EXPECT_TRUE(ResultCmpExact(goldenVec, outVec.data()));
    std::cout << "gmax compare (padded rows, tail must be zero):" << std::endl;
    EXPECT_TRUE(ResultCmpExact(goldenGMax, outGMax.data()));
    std::cout << "fp8 compare:" << std::endl;
    EXPECT_TRUE(ResultCmpExact(goldenFp8, outFp8.data()));
    std::cout << "exp compare:" << std::endl;
    EXPECT_TRUE(ResultCmpExact(goldenExp, outExp.data()));
}

TEST_F(TQuantGMaxTest, case_tquant_gmax_bf16_mxfp8_128_128_128) { TQuantGMaxTestFunc(); }
