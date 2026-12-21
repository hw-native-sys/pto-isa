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
#include <array>
#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "acl/acl.h"
#include "acl_env.h"
#include "gather_cases.h"
#include "test_common.h"

namespace mgather_test {
namespace {

constexpr uint8_t GM_GUARD = 0xE3;

struct DeviceBuffer {
    void* data = nullptr;

    aclError allocate(size_t bytes) { return aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST); }

    template <typename T>
    aclError upload(const std::vector<T>& input)
    {
        const size_t bytes = input.size() * sizeof(T);
        const auto status = allocate(bytes);
        if (status != ACL_SUCCESS) {
            return status;
        }
        return aclrtMemcpy(data, bytes, input.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    }

    template <typename Buffer>
    aclError download(Buffer& output) const
    {
        const size_t bytes = output.size() * sizeof(typename Buffer::value_type);
        return aclrtMemcpy(output.data(), bytes, data, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    }

    ~DeviceBuffer()
    {
        if (data != nullptr) {
            aclrtFree(data);
        }
    }

    template <typename T = uint8_t>
    T* get()
    {
        return static_cast<T*>(data);
    }
};

// Keep one command queue for the suite so the simulator can run multiple launches.
aclrtStream testStream = nullptr;

class MGatherEnv : public AclEnv {
public:
    void SetUp() override
    {
        AclEnv::SetUp();
        ASSERT_EQ(aclrtCreateStream(&testStream), ACL_SUCCESS);
    }

    void TearDown() override
    {
        if (testStream != nullptr) {
            EXPECT_EQ(aclrtDestroyStream(testStream), ACL_SUCCESS);
        }
        AclEnv::TearDown();
    }
};

bool readExact(const std::string& path, std::vector<uint8_t>& bytes)
{
    size_t actual = bytes.size();
    return PtoTestCommon::ReadFile(path, actual, bytes.data(), bytes.size()) && actual == bytes.size();
}

void checkOutput(const std::vector<uint8_t>& result, const std::vector<uint8_t>& expected)
{
    const auto guardsMatch = [](uint8_t value) { return value == GM_GUARD; };
    ASSERT_TRUE(std::all_of(result.begin(), result.begin() + GUARD_BYTES, guardsMatch));
    ASSERT_TRUE(std::all_of(result.end() - GUARD_BYTES, result.end(), guardsMatch));
    const auto mismatch = std::mismatch(expected.begin(), expected.end(), result.begin() + GUARD_BYTES);
    ASSERT_EQ(mismatch.first, expected.end())
        << "First incorrect byte at offset " << std::distance(expected.begin(), mismatch.first);
}

const char* payloadName(Payload payload) { return payload == Payload::Fp4 ? "fp4" : "bf16"; }

int recordBytes(Payload payload)
{
    return payload == Payload::Fp4 ? FP4_RECORD_BYTES : BF16_RECORD_ELEMENTS * sizeof(uint16_t);
}

void runScalarGmCase(Payload payload, bool paged, bool prefetch)
{
    const int bytes = recordBytes(payload);
    const std::string fixture = std::string("../mgather_vec_dma_") + payloadName(payload) + "_scalar_gm/";
    std::vector<uint8_t> table(GM_PAGES * ROWS_PER_PAGE * bytes);
    std::vector<uint8_t> metadata((GM_INDICES + (paged ? GM_PAGES : 0)) * sizeof(uint32_t));
    std::vector<uint8_t> expected(GM_INDICES * bytes);
    std::vector<uint8_t> result(expected.size() + 2 * GUARD_BYTES, GM_GUARD);
    ASSERT_TRUE(readExact(fixture + "table.bin", table));
    ASSERT_TRUE(readExact(fixture + (paged ? "paged.bin" : "direct.bin"), metadata));
    ASSERT_TRUE(readExact(fixture + "golden.bin", expected));

    DeviceBuffer tableDevice, metadataDevice, outDevice, timingDevice, resolvedDevice;
    ASSERT_EQ(tableDevice.upload(table), ACL_SUCCESS);
    ASSERT_EQ(metadataDevice.upload(metadata), ACL_SUCCESS);
    ASSERT_EQ(outDevice.upload(result), ACL_SUCCESS);
    if (paged) {
        ASSERT_EQ(resolvedDevice.allocate(GM_INDICES * sizeof(uint32_t)), ACL_SUCCESS);
    }
#ifndef MGATHER_TEST_AUTO
    std::array<uint64_t, 2> timing{};
    ASSERT_EQ(timingDevice.allocate(sizeof(timing)), ACL_SUCCESS);
#endif
    launchScalarGm(
        outDevice.get() + GUARD_BYTES, tableDevice.get(), metadataDevice.get<uint32_t>(), timingDevice.get<uint64_t>(),
        resolvedDevice.get<uint32_t>(), payload, prefetch, testStream);
    ASSERT_EQ(aclrtSynchronizeStream(testStream), ACL_SUCCESS);
    ASSERT_EQ(outDevice.download(result), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(checkOutput(result, expected));
#ifndef MGATHER_TEST_AUTO
    ASSERT_EQ(timingDevice.download(timing), ACL_SUCCESS);
    ASSERT_LT(0u, timing[0]);
    ASSERT_LT(timing[0], timing[1]);
    std::cout << "MGATHER_SCALAR_GM_CSV," << payloadName(payload) << ',' << (paged ? "paged" : "direct") << ','
              << (prefetch ? "on" : "off") << ',' << GM_INDICES << ',' << bytes << ',' << timing[0] << ',' << timing[1]
              << ',' << timing[1] - timing[0] << '\n';
#endif
}

#ifndef MGATHER_TEST_AUTO
const char* pathName(Path path)
{
    switch (path) {
        case Path::DmaScalar:
            return "dma_scalar";
        case Path::DmaScalarColumnGm:
            return "dma_scalar_column_gm";
        case Path::DmaScalarColumnUb:
            return "dma_scalar_column_ub";
        case Path::DmaVector:
            return "dma_vector";
        case Path::DmaVectorColumnUb:
            return "dma_vector_column_ub";
        case Path::DmaVectorUnsigned:
            return "dma_vector_unsigned";
        case Path::DmaOffsets:
            return "dma_offsets";
        case Path::DmaPaired:
            return "dma_paired";
        case Path::VfPaired:
            return "vf_paired";
        case Path::SimtSingle:
            return "simt_single";
    }
    return "unknown";
}
#endif

void runCase(Payload payload, Path path, int rows)
{
    const int bytes = recordBytes(payload);
    const bool paired = path == Path::DmaPaired || path == Path::VfPaired;
    const int pairCols = ((rows + 1) / 2 + 3) / 4 * 4;
    const size_t pairBytes = 2 * pairCols * sizeof(uint64_t);
    const char* metadataName = "row_ids.bin";
    size_t metadataBytes = ((rows + 7) / 8 * 8) * sizeof(uint32_t);
    if (path == Path::DmaOffsets) {
        metadataName = "offsets.bin";
        metadataBytes = ((rows + 3) / 4 * 4) * sizeof(int64_t);
    } else if (path == Path::DmaPaired) {
        metadataName = "pairs.bin";
        metadataBytes = pairBytes;
    } else if (path == Path::VfPaired) {
        metadataName = "paired_ids.bin";
        metadataBytes = rows * sizeof(uint32_t);
    }

    const std::string fixture =
        std::string("../mgather_vec_dma_") + payloadName(payload) + "_" + std::to_string(rows) + "/";
    std::vector<uint8_t> table(TABLE_ROWS * bytes + 2 * GUARD_BYTES);
    std::vector<uint8_t> initial(rows * bytes + 2 * GUARD_BYTES);
    std::vector<uint8_t> metadata(metadataBytes);
    std::vector<uint8_t> expected(initial.size());
    std::vector<uint8_t> result(initial.size() + 2 * GUARD_BYTES, GM_GUARD);
    ASSERT_TRUE(readExact(fixture + "table.bin", table));
    ASSERT_TRUE(readExact(fixture + "initial.bin", initial));
    ASSERT_TRUE(readExact(fixture + metadataName, metadata));
    ASSERT_TRUE(readExact(fixture + (paired ? "golden_paired.bin" : "golden_ordered.bin"), expected));

    DeviceBuffer tableDevice, initialDevice, metadataDevice, outDevice, timingDevice, pairsOutDevice;
    ASSERT_EQ(tableDevice.upload(table), ACL_SUCCESS);
    ASSERT_EQ(initialDevice.upload(initial), ACL_SUCCESS);
    ASSERT_EQ(metadataDevice.upload(metadata), ACL_SUCCESS);
    ASSERT_EQ(outDevice.upload(result), ACL_SUCCESS);
    if (path == Path::VfPaired) {
        ASSERT_EQ(pairsOutDevice.allocate(pairBytes), ACL_SUCCESS);
    }
#ifndef MGATHER_TEST_AUTO
    std::array<uint64_t, 2> timing{};
    ASSERT_EQ(timingDevice.allocate(sizeof(timing)), ACL_SUCCESS);
#endif

    launchGather(
        outDevice.get(), tableDevice.get(), initialDevice.get(), metadataDevice.get(), timingDevice.get<uint64_t>(),
        pairsOutDevice.get<uint64_t>(), payload, path, rows, testStream);
    ASSERT_EQ(aclrtSynchronizeStream(testStream), ACL_SUCCESS);
    ASSERT_EQ(outDevice.download(result), ACL_SUCCESS);
    ASSERT_NO_FATAL_FAILURE(checkOutput(result, expected));
    if (path == Path::VfPaired) {
        std::vector<uint8_t> expectedPairs(pairBytes), observedPairs(pairBytes);
        ASSERT_TRUE(readExact(fixture + "pairs.bin", expectedPairs));
        ASSERT_EQ(pairsOutDevice.download(observedPairs), ACL_SUCCESS);
        EXPECT_EQ(observedPairs, expectedPairs);
    }
#ifndef MGATHER_TEST_AUTO
    ASSERT_EQ(timingDevice.download(timing), ACL_SUCCESS);
    ASSERT_LT(0u, timing[0]);
    ASSERT_LT(timing[0], timing[1]);
    std::cout << "MGATHER_VEC_DMA_CSV," << payloadName(payload) << ',' << pathName(path) << ',' << rows << ',' << bytes
              << ',' << timing[0] << ',' << timing[1] << ',' << timing[1] - timing[0] << '\n';
#endif
}

template <Path TestPath, bool LiveEvent = false, typename Word, size_t Count>
void checkPaddedFp4(const std::array<Word, Count>& descriptors)
{
    using Case = PaddedFp4;
    constexpr std::array<int, Case::ROWS> REQUESTED = {3, 1, 0};
    constexpr std::array<int, Case::ROWS> PAIRED = {1, 3, 0};
    constexpr auto ROW_IDS = TestPath == Path::DmaPaired ? PAIRED : REQUESTED;
    std::vector<uint8_t> table(Case::TABLE_ROWS * Case::GM_STRIDE_BYTES, 0xDB);
    for (int row = 0; row < Case::TABLE_ROWS; ++row) {
        for (int col = 0; col < Case::RECORD_BYTES; ++col) {
            table[row * Case::GM_STRIDE_BYTES + col] = static_cast<uint8_t>(row * Case::RECORD_BYTES + col);
        }
    }
    std::vector<uint8_t> initial(Case::OUTPUT_BYTES, 0xA5);
    auto expected = initial;
    for (int row = 0; row < Case::ROWS; ++row) {
        std::copy_n(
            table.begin() + ROW_IDS[row] * Case::GM_STRIDE_BYTES, Case::RECORD_BYTES,
            expected.begin() + GUARD_BYTES + row * Case::UB_STRIDE_BYTES);
    }

    std::vector<Word> metadata(descriptors.begin(), descriptors.end());
    std::vector<uint8_t> result(Case::OUTPUT_BYTES + 2 * GUARD_BYTES, GM_GUARD);
    DeviceBuffer tableDevice, initialDevice, metadataDevice, outDevice;
    ASSERT_EQ(tableDevice.upload(table), ACL_SUCCESS);
    ASSERT_EQ(initialDevice.upload(initial), ACL_SUCCESS);
    ASSERT_EQ(metadataDevice.upload(metadata), ACL_SUCCESS);
    ASSERT_EQ(outDevice.upload(result), ACL_SUCCESS);
    launchPaddedFp4<TestPath, LiveEvent>(
        outDevice.get() + GUARD_BYTES, tableDevice.get(), initialDevice.get(), metadataDevice.data, testStream);
    ASSERT_EQ(aclrtSynchronizeStream(testStream), ACL_SUCCESS);
    ASSERT_EQ(outDevice.download(result), ACL_SUCCESS);
    checkOutput(result, expected);
}

constexpr std::array<int32_t, 8> PADDED_IDS = {3, 1, 0, -1, -1, -1, -1, -1};

TEST(MGATHERVECDMATest, NativeFp4PaddedScalar) { checkPaddedFp4<Path::DmaScalar>(PADDED_IDS); }

TEST(MGATHERVECDMATest, NativeFp4PaddedVector) { checkPaddedFp4<Path::DmaVector>(PADDED_IDS); }

#ifndef MGATHER_TEST_AUTO
TEST(MGATHERVECDMATest, NativeFp4DmaVectorLiveEvent) { checkPaddedFp4<Path::DmaVector, true>(PADDED_IDS); }
#endif

TEST(MGATHERVECDMATest, NativeFp4PaddedOffsets)
{
    constexpr int64_t STRIDE = PaddedFp4::GM_STRIDE_BYTES;
    checkPaddedFp4<Path::DmaOffsets>(std::array<int64_t, 4>{3 * STRIDE, STRIDE, 0, -32});
}

TEST(MGATHERVECDMATest, NativeFp4PaddedPaired)
{
    constexpr uint64_t ACTIVE = uint64_t{1} << 63;
    constexpr uint64_t REVERSED = uint64_t{1} << 62;
    constexpr uint64_t DST = uint64_t{PaddedFp4::UB_STRIDE_BYTES} << 40;
    constexpr uint64_t SRC = PaddedFp4::GM_STRIDE_BYTES;
    // DMA reads rows 1 and 3 in physical order and reads row zero as a single tail.
    checkPaddedFp4<Path::DmaPaired>(std::array<uint64_t, 8>{
        SRC, 0, UINT64_MAX, UINT64_MAX, ACTIVE | REVERSED | DST | (2 * SRC), ACTIVE | DST, 0, 0});
}

#define GATHER_TEST(payload, path)                                                               \
    TEST(MGATHERVECDMATest, payload##path) { runCase(Payload::payload, Path::path, FULL_ROWS); } \
    TEST(MGATHERVECDMATest, payload##path##Tail) { runCase(Payload::payload, Path::path, TAIL_ROWS); }

GATHER_TEST(Fp4, DmaScalar)
GATHER_TEST(Fp4, DmaVector)
GATHER_TEST(Fp4, DmaOffsets)
GATHER_TEST(Fp4, DmaPaired)
GATHER_TEST(Fp4, VfPaired)
GATHER_TEST(Bf16, DmaScalar)
GATHER_TEST(Bf16, DmaVector)
GATHER_TEST(Bf16, DmaOffsets)
GATHER_TEST(Bf16, DmaPaired)
GATHER_TEST(Bf16, VfPaired)
#undef GATHER_TEST

TEST(MGATHERVECDMATest, Fp4DmaScalarColumnGm) { runCase(Payload::Fp4, Path::DmaScalarColumnGm, FULL_ROWS); }

TEST(MGATHERVECDMATest, Fp4DmaScalarColumnUb) { runCase(Payload::Fp4, Path::DmaScalarColumnUb, FULL_ROWS); }

TEST(MGATHERVECDMATest, Fp4DmaVectorColumnUb) { runCase(Payload::Fp4, Path::DmaVectorColumnUb, FULL_ROWS); }

TEST(MGATHERVECDMATest, Fp4DmaVectorUnsigned64) { runCase(Payload::Fp4, Path::DmaVectorUnsigned, VECTOR_ROWS); }

TEST(MGATHERVECDMATest, Fp4DmaVectorUnsignedTail65)
{
    runCase(Payload::Fp4, Path::DmaVectorUnsigned, VECTOR_TAIL_ROWS);
}

TEST(MGATHERVECDMATest, Fp4DmaVectorUnsignedHalfTail160)
{
    runCase(Payload::Fp4, Path::DmaVectorUnsigned, VECTOR_HALF_TAIL_ROWS);
}

#define SCALAR_GM_TEST(payload, name, paged)                                                              \
    TEST(MGATHERVECDMATest, payload##ScalarGm##name) { runScalarGmCase(Payload::payload, paged, false); } \
    TEST(MGATHERVECDMATest, payload##ScalarGm##name##Prefetch) { runScalarGmCase(Payload::payload, paged, true); }

SCALAR_GM_TEST(Fp4, Direct, false)
SCALAR_GM_TEST(Fp4, Paged, true)
SCALAR_GM_TEST(Bf16, Direct, false)
SCALAR_GM_TEST(Bf16, Paged, true)
#undef SCALAR_GM_TEST

#ifndef MGATHER_TEST_AUTO
TEST(MGATHERVECDMATest, Fp4SimtSingle) { runCase(Payload::Fp4, Path::SimtSingle, FULL_ROWS); }

TEST(MGATHERVECDMATest, Bf16SimtSingle) { runCase(Payload::Bf16, Path::SimtSingle, FULL_ROWS); }
#endif

#ifdef MGATHER_TEST_AUTO
aclError uploadAutoMetadata(DeviceBuffer& device, const std::vector<uint32_t>& ids, AutoGatherCase testCase)
{
    using Case = AutoGather;
    constexpr uint64_t STRIDE = Case::COLS * sizeof(uint32_t);
    if (testCase == AutoGatherCase::Offsets) {
        std::vector<int64_t> offsets(ids.size());
        std::transform(ids.begin(), ids.end(), offsets.begin(), [](uint32_t id) { return id * STRIDE; });
        return device.upload(offsets);
    }
    if (testCase == AutoGatherCase::Paired) {
        constexpr int PAIRS = Case::ROWS / 2;
        constexpr uint64_t ACTIVE = uint64_t{1} << 63;
        std::vector<uint64_t> descriptors(ids.size());
        for (size_t first = 0; first < ids.size(); first += Case::ROWS) {
            for (int pair = 0; pair < PAIRS; ++pair) {
                const uint64_t a = ids[first + 2 * pair];
                const uint64_t b = ids[first + 2 * pair + 1];
                descriptors[first + pair] = a * STRIDE;
                descriptors[first + PAIRS + pair] = ACTIVE | (STRIDE << 40) | ((b - a) * STRIDE);
            }
        }
        return device.upload(descriptors);
    }
    return device.upload(ids);
}

void checkAutoGather(AutoGatherCase testCase)
{
    using Case = AutoGather;
    const bool liveScalar = testCase == AutoGatherCase::LiveScalar;
    constexpr int rounds = 3;
    static_assert(rounds < Case::TABLE_ROWS);
    std::vector<uint32_t> table(Case::TABLE_ROWS * Case::COLS);
    std::vector<uint32_t> entries(rounds * Case::ROWS);
    std::vector<uint32_t> expected(rounds * Case::TILE_ELEMENTS);
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = 1000 + i;
    }
    for (int round = 0; round < rounds; ++round) {
        for (int row = 0; row < Case::ROWS; ++row) {
            entries[round * Case::ROWS + row] = (3 * row + (liveScalar ? 0 : 4 * round) + 1) % Case::TABLE_ROWS;
        }
        if (testCase == AutoGatherCase::Paired) {
            for (int row = 0; row < Case::ROWS; row += 2) {
                auto* pair = entries.data() + round * Case::ROWS + row;
                if (pair[0] > pair[1]) {
                    std::swap(pair[0], pair[1]);
                }
            }
        }
        for (int row = 0; row < Case::ROWS; ++row) {
            const int dstRow = round * Case::ROWS + row;
            std::copy_n(
                table.begin() + entries[dstRow] * Case::COLS, Case::COLS, expected.begin() + dstRow * Case::COLS);
        }
    }

    if (liveScalar) {
        for (int round = 0; round < rounds; ++round) {
            expected.push_back(table[round * Case::COLS]);
        }
    }
    // Keep the scalar readback and the DMA output on separate GM cache lines.
    std::vector<uint32_t> result(expected.size());
    DeviceBuffer tableDevice, metadataDevice, outDevice;
    ASSERT_EQ(tableDevice.upload(table), ACL_SUCCESS);
    ASSERT_EQ(uploadAutoMetadata(metadataDevice, entries, testCase), ACL_SUCCESS);
    const size_t outputBytes = result.size() * sizeof(uint32_t);
    ASSERT_EQ(outDevice.allocate(outputBytes), ACL_SUCCESS);
    ASSERT_EQ(aclrtMemset(outDevice.data, outputBytes, GM_GUARD, outputBytes), ACL_SUCCESS);
    launchAutoGather(
        outDevice.get<uint32_t>(), tableDevice.get<uint32_t>(), metadataDevice.get(), rounds, testCase, testStream);
    ASSERT_EQ(aclrtSynchronizeStream(testStream), ACL_SUCCESS);
    ASSERT_EQ(outDevice.download(result), ACL_SUCCESS);
    EXPECT_EQ(result, expected);
}

TEST(MGATHERVECDMATest, AutoStandaloneFlat) { checkAutoGather(AutoGatherCase::ScalarFlat); }

TEST(MGATHERVECDMATest, AutoStandaloneRows) { checkAutoGather(AutoGatherCase::ScalarRows); }

TEST(MGATHERVECDMATest, AutoReuseDmaVector) { checkAutoGather(AutoGatherCase::Vector); }

TEST(MGATHERVECDMATest, AutoReuseDmaOffsets) { checkAutoGather(AutoGatherCase::Offsets); }

TEST(MGATHERVECDMATest, AutoReuseDmaPaired) { checkAutoGather(AutoGatherCase::Paired); }

TEST(MGATHERVECDMATest, AutoLiveScalar) { checkAutoGather(AutoGatherCase::LiveScalar); }
#endif

} // namespace
} // namespace mgather_test

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    testing::AddGlobalTestEnvironment(new mgather_test::MGatherEnv());
    return RUN_ALL_TESTS();
}
