/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software; you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <algorithm>
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
#include "acl/acl.h"

void LaunchTStoreLargeStride(uint8_t* out, uint8_t* src, int64_t rowStride, void* stream);
void LaunchTStoreLargeStrideDn(uint8_t* out, uint8_t* src, int64_t colStride, void* stream);
void LaunchTStoreLargeStrideNz(uint8_t* out, uint8_t* src, int64_t blockStride, void* stream);

namespace {
constexpr int64_t kRowStride = (1LL << 32) + 32;
constexpr int64_t kNzBlockStride = (1LL << 32) + 512;
constexpr size_t kRowBytes = 32;
constexpr uint8_t kSentinel = 0xa5;

struct Resources {
    bool initialized = false;
    bool deviceSet = false;
    aclrtStream stream = nullptr;
    uint8_t* input = nullptr;
    uint8_t* denseOutput = nullptr;
    uint8_t* reservedOutput = nullptr;
    std::vector<void*> mappings;
    std::vector<aclrtDrvMemHandle> handles;

    ~Resources()
    {
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        for (void* mapping : mappings) {
            aclrtUnmapMem(mapping);
        }
        for (aclrtDrvMemHandle handle : handles) {
            aclrtFreePhysical(handle);
        }
        if (reservedOutput != nullptr) {
            aclrtReleaseMemAddress(reservedOutput);
        }
        if (denseOutput != nullptr) {
            aclrtFree(denseOutput);
        }
        if (input != nullptr) {
            aclrtFree(input);
        }
        if (deviceSet) {
            aclrtResetDevice(0);
        }
        if (initialized) {
            aclFinalize();
        }
    }
};

bool Initialize(Resources& r)
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return false;
    }
    r.initialized = true;
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        return false;
    }
    r.deviceSet = true;
    return aclrtCreateStream(&r.stream) == ACL_SUCCESS;
}

std::vector<uint8_t> InputPattern(size_t burstBytes)
{
    std::vector<uint8_t> input(burstBytes * 2);
    std::fill(input.begin(), input.begin() + burstBytes, 0x11);
    std::fill(input.begin() + burstBytes, input.end(), 0x22);
    return input;
}

bool AllocateSparseOutput(Resources& r, int64_t stride, size_t burstBytes)
{
    aclrtPhysicalMemProp prop{};
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t granularity = 0;
    if (aclrtMemGetAllocationGranularity(&prop, ACL_RT_MEM_ALLOC_GRANULARITY_MINIMUM, &granularity) != ACL_SUCCESS ||
        granularity == 0) {
        return false;
    }
    const size_t requiredSize = static_cast<size_t>(stride) + burstBytes;
    const size_t reservationSize = (requiredSize + granularity - 1) / granularity * granularity;
    void* reservedOutput = nullptr;
    if (aclrtReserveMemAddress(&reservedOutput, reservationSize, 0, nullptr, 0) != ACL_SUCCESS) {
        return false;
    }
    r.reservedOutput = static_cast<uint8_t*>(reservedOutput);

    std::vector<size_t> offsets{
        0, burstBytes * 2 - 1, static_cast<size_t>(stride), static_cast<size_t>(stride) + burstBytes - 1};
    std::vector<size_t> pages;
    for (size_t offset : offsets) {
        pages.push_back(offset / granularity * granularity);
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
    for (size_t page : pages) {
        aclrtDrvMemHandle handle = nullptr;
        if (aclrtMallocPhysical(&handle, granularity, &prop, 0) != ACL_SUCCESS) {
            return false;
        }
        r.handles.push_back(handle);
        void* mapping = r.reservedOutput + page;
        if (aclrtMapMem(mapping, granularity, 0, handle, 0) != ACL_SUCCESS) {
            return false;
        }
        r.mappings.push_back(mapping);
        if (aclrtMemset(mapping, granularity, kSentinel, granularity) != ACL_SUCCESS) {
            return false;
        }
    }
    return true;
}

bool AllocateInput(Resources& r, size_t burstBytes)
{
    const size_t inputSize = burstBytes * 2;
    if (aclrtMalloc(reinterpret_cast<void**>(&r.input), inputSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    const auto input = InputPattern(burstBytes);
    return aclrtMemcpy(r.input, inputSize, input.data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

using Launcher = void (*)(uint8_t*, uint8_t*, int64_t, void*);

void ExpectDenseStrideControl(Launcher launch, int64_t stride, size_t burstBytes)
{
    Resources r;
    const size_t size = burstBytes * 2;
    ASSERT_TRUE(Initialize(r));
    ASSERT_TRUE(AllocateInput(r, burstBytes));
    ASSERT_EQ(aclrtMalloc(reinterpret_cast<void**>(&r.denseOutput), size, ACL_MEM_MALLOC_HUGE_FIRST), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemset(r.denseOutput, size, kSentinel, size), ACL_SUCCESS);
    launch(r.denseOutput, r.input, stride, r.stream);
    ASSERT_EQ(aclrtSynchronizeStream(r.stream), ACL_SUCCESS);

    std::vector<uint8_t> actual(size);
    ASSERT_EQ(aclrtMemcpy(actual.data(), actual.size(), r.denseOutput, size, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    EXPECT_EQ(actual, InputPattern(burstBytes));
}

void ExpectWideStride(Launcher launch, int64_t stride, size_t burstBytes)
{
    Resources r;
    ASSERT_TRUE(Initialize(r));
    ASSERT_TRUE(AllocateInput(r, burstBytes));
    ASSERT_TRUE(AllocateSparseOutput(r, stride, burstBytes));
    launch(r.reservedOutput, r.input, stride, r.stream);
    ASSERT_EQ(aclrtSynchronizeStream(r.stream), ACL_SUCCESS);

    std::vector<uint8_t> low(burstBytes * 2);
    std::vector<uint8_t> high(burstBytes);
    ASSERT_EQ(
        aclrtMemcpy(low.data(), low.size(), r.reservedOutput, low.size(), ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
    ASSERT_EQ(
        aclrtMemcpy(high.data(), high.size(), r.reservedOutput + stride, high.size(), ACL_MEMCPY_DEVICE_TO_HOST),
        ACL_SUCCESS);

    const auto input = InputPattern(burstBytes);
    EXPECT_TRUE(std::equal(low.begin(), low.begin() + burstBytes, input.begin()))
        << "first burst was not stored at base";
    EXPECT_TRUE(std::all_of(low.begin() + burstBytes, low.end(), [](uint8_t x) { return x == kSentinel; }))
        << "second burst was incorrectly stored near the base";
    EXPECT_TRUE(std::equal(high.begin(), high.end(), input.begin() + burstBytes))
        << "second burst was not stored at the 64-bit destination stride";
}

} // namespace

TEST(TStoreLargeStrideTest, DenseStrideControl)
{
    ExpectDenseStrideControl(LaunchTStoreLargeStride, kRowBytes, kRowBytes);
}

TEST(TStoreLargeStrideTest, RowStrideBeyond32BitGap)
{
    ExpectWideStride(LaunchTStoreLargeStride, kRowStride, kRowBytes);
}

TEST(TStoreLargeStrideTest, DenseDnStrideControl)
{
    ExpectDenseStrideControl(LaunchTStoreLargeStrideDn, kRowBytes, kRowBytes);
}

TEST(TStoreLargeStrideTest, DnStrideBeyond32BitGap)
{
    ExpectWideStride(LaunchTStoreLargeStrideDn, kRowStride, kRowBytes);
}

TEST(TStoreLargeStrideTest, DenseNzStrideControl) { ExpectDenseStrideControl(LaunchTStoreLargeStrideNz, 512, 512); }

TEST(TStoreLargeStrideTest, NzStrideBeyond32BitGap)
{
    ExpectWideStride(LaunchTStoreLargeStrideNz, kNzBlockStride, 512);
}
