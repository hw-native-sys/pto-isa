/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <acl/acl.h>
#include <gtest/gtest.h>

#include "tpipe_period.h"

namespace tpipe_period_test {
namespace {
constexpr uint16_t BF16_ONE = 0x3f80;

struct DeviceBuffer {
    void* address = nullptr;

    ~DeviceBuffer()
    {
        if (address != nullptr) {
            EXPECT_EQ(aclrtFree(address), ACL_SUCCESS);
        }
    }

    aclError upload(const void* source, size_t bytes)
    {
        const aclError result = aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
        return result == ACL_SUCCESS ? aclrtMemcpy(address, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE) : result;
    }
};

template <typename T>
void saveFixture(const char* name, const std::vector<T>& words)
{
    FILE* file = std::fopen(name, "wb");
    ASSERT_NE(file, nullptr);
    EXPECT_EQ(std::fwrite(words.data(), sizeof(T), words.size(), file), words.size());
    EXPECT_EQ(std::fclose(file), 0);
}

std::vector<uint16_t> makeIdentity()
{
    std::vector<uint16_t> identity(COLS * COLS);
    for (int row = 0; row < COLS; ++row) {
        identity[row * COLS + row] = BF16_ONE;
    }
    return identity;
}

struct OutputErrors {
    size_t payload = 0;
    size_t guards = 0;
};

OutputErrors checkOutput(
    const std::vector<uint32_t>& output, const std::vector<uint32_t>& golden, int words, bool dynamicC2V = false)
{
    OutputErrors errors;
    for (size_t index = 0; index < output.size(); ++index) {
        if (output[index] != golden[index]) {
            const int offset = index % words;
            if (errors.payload + errors.guards == 0) {
                std::printf(
                    "First differing word in tile %zu, offset %d, expected %#x, observed %#x\n", index / words, offset,
                    golden[index], output[index]);
            }
            const bool inPayload = offset >= GUARD_WORDS && offset < words - GUARD_WORDS &&
                                   (!dynamicC2V || (offset - GUARD_WORDS) % C2V_COLS < c2vValidCols(index / words));
            ++(inPayload ? errors.payload : errors.guards);
        }
    }
    return errors;
}

class TPipePeriodTest : public testing::Test {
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
        if (stream != nullptr) {
            EXPECT_EQ(aclrtDestroyStream(stream), ACL_SUCCESS);
        }
        if (deviceSet) {
            EXPECT_EQ(aclrtResetDevice(0), ACL_SUCCESS);
        }
        if (initialized) {
            EXPECT_EQ(aclFinalize(), ACL_SUCCESS);
        }
    }

    template <uint32_t Period, bool LocalSlot = false>
    void check(int firstCount, int secondCount)
    {
        constexpr uint16_t PADDING_POISON = 0x4170;
        const int count = firstCount + secondCount;
        std::vector<uint16_t> packedInput(count * 2 * PANEL_WORDS, PADDING_POISON);
        const auto identity = makeIdentity();
        std::vector<uint32_t> output(count * OUTPUT_WORDS, GUARD);
        std::vector<uint32_t> golden(count * OUTPUT_WORDS, GUARD);
        std::array<uint64_t, 2> ticks{};
        for (int tile = 0; tile < count; ++tile) {
            for (int row = 0; row < ROWS; ++row) {
                const int laneBase = (2 * tile + row / PANEL_ROWS) * PANEL_WORDS;
                for (int col = 0; col < COLS; ++col) {
                    // Each covered slot reuse has a new value at every location.
                    const uint16_t bits = BF16_ONE + (tile * 17 + row * 29 + col * 13) % 128;
                    const int panel = col / NZ_COLUMNS;
                    const int within = row % PANEL_ROWS * NZ_COLUMNS + col % NZ_COLUMNS;
                    packedInput[laneBase + panel * PANEL_PITCH * NZ_COLUMNS + within] = bits;
                    golden[tile * OUTPUT_WORDS + GUARD_WORDS + row * COLS + col] = static_cast<uint32_t>(bits) << 16;
                }
            }
        }

        if (std::getenv("TPIPE_PERIOD_SAVE_FIXTURE") != nullptr) {
            saveFixture("input.bf16.bin", packedInput);
            saveFixture("identity.bf16.bin", identity);
            saveFixture("golden.fp32.bin", golden);
        }

        DeviceBuffer inputBuffer, identityBuffer, outputBuffer, ticksBuffer;
        const size_t outputBytes = output.size() * sizeof(output[0]);
        ASSERT_EQ(inputBuffer.upload(packedInput.data(), packedInput.size() * sizeof(packedInput[0])), ACL_SUCCESS);
        ASSERT_EQ(identityBuffer.upload(identity.data(), identity.size() * sizeof(identity[0])), ACL_SUCCESS);
        ASSERT_EQ(outputBuffer.upload(output.data(), outputBytes), ACL_SUCCESS);
        ASSERT_EQ(ticksBuffer.upload(ticks.data(), sizeof(ticks)), ACL_SUCCESS);

        launch<Period, LocalSlot>(
            inputBuffer.address, identityBuffer.address, outputBuffer.address, ticksBuffer.address, firstCount,
            secondCount, stream);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        ASSERT_EQ(
            aclrtMemcpy(output.data(), outputBytes, outputBuffer.address, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        ASSERT_EQ(
            aclrtMemcpy(ticks.data(), sizeof(ticks), ticksBuffer.address, sizeof(ticks), ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);

        const auto errors = checkOutput(output, golden, OUTPUT_WORDS);
        const uint64_t elapsed = ticks[1] > ticks[0] ? ticks[1] - ticks[0] : 0;
        std::printf(
            "TPIPE_PERIOD_CSV,%u,%d,%d,%llu,%llu,%llu,%zu,%zu\n", Period, firstCount, secondCount,
            static_cast<unsigned long long>(ticks[0]), static_cast<unsigned long long>(ticks[1]),
            static_cast<unsigned long long>(elapsed), errors.payload, errors.guards);
        EXPECT_EQ(errors.payload, 0u);
        EXPECT_EQ(errors.guards, 0u);
        ASSERT_GT(ticks[0], 0u);
        EXPECT_GT(ticks[1], ticks[0]);
    }

    void checkC2V(void (*launchC2V)(void*, void*, void*, void*), bool dynamicCols = false)
    {
        std::vector<uint16_t> input(C2V_COUNT * C2V_ELEMENTS);
        const auto identity = makeIdentity();
        std::vector<uint32_t> output(C2V_COUNT * C2V_OUTPUT_WORDS, GUARD);
        auto golden = output;
        for (int tile = 0; tile < C2V_COUNT; ++tile) {
            for (int row = 0; row < ROWS; ++row) {
                for (int col = 0; col < C2V_COLS; ++col) {
                    const int word = row * C2V_COLS + col;
                    // Distinct exponents separate FIFO generations, AIV lanes, and column halves.
                    const int lane = row / PANEL_ROWS;
                    const int half = col / (C2V_COLS / 2);
                    const uint16_t bits = BF16_ONE + (tile * 4 + lane * 2 + half) * 128 + (row * 17 + col * 23) % 128;
                    input[tile * C2V_ELEMENTS + word] = bits;
                    if (!dynamicCols || col < c2vValidCols(tile)) {
                        golden[tile * C2V_OUTPUT_WORDS + GUARD_WORDS + word] = static_cast<uint32_t>(bits) << 16;
                    }
                }
            }
        }

        DeviceBuffer inputBuffer, identityBuffer, outputBuffer;
        const size_t outputBytes = output.size() * sizeof(output[0]);
        ASSERT_EQ(inputBuffer.upload(input.data(), input.size() * sizeof(input[0])), ACL_SUCCESS);
        ASSERT_EQ(identityBuffer.upload(identity.data(), identity.size() * sizeof(identity[0])), ACL_SUCCESS);
        ASSERT_EQ(outputBuffer.upload(output.data(), outputBytes), ACL_SUCCESS);

        launchC2V(inputBuffer.address, identityBuffer.address, outputBuffer.address, stream);
        ASSERT_EQ(aclrtSynchronizeStream(stream), ACL_SUCCESS);
        ASSERT_EQ(
            aclrtMemcpy(output.data(), outputBytes, outputBuffer.address, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST),
            ACL_SUCCESS);
        const auto errors = checkOutput(output, golden, C2V_OUTPUT_WORDS, dynamicCols);
        std::printf("TPIPE_C2V_CSV,%d,%zu,%zu\n", C2V_COUNT, errors.payload, errors.guards);
        EXPECT_EQ(errors.payload, 0u);
        EXPECT_EQ(errors.guards, 0u);
    }

private:
    aclrtStream stream = nullptr;
    bool initialized = false;
    bool deviceSet = false;
};

TEST_F(TPipePeriodTest, SteadyPeriod1) { check<1>(12, 0); }
TEST_F(TPipePeriodTest, SteadyPeriod2) { check<2>(12, 0); }
TEST_F(TPipePeriodTest, ReusePeriod1) { check<1>(13, 3); }
TEST_F(TPipePeriodTest, ReusePeriod2) { check<2>(13, 3); }
TEST_F(TPipePeriodTest, EmptyPeriod1) { check<1>(0, 3); }
TEST_F(TPipePeriodTest, EmptyPeriod2) { check<2>(0, 3); }
TEST_F(TPipePeriodTest, LocalPaddedV2C) { check<2, true>(13, 3); }
TEST_F(TPipePeriodTest, LocalWideC2V) { checkC2V(launchWideC2V); }
TEST_F(TPipePeriodTest, OrdinaryUpDownC2V) { checkC2V(launchOrdinaryC2V<C2VMode::OrdinaryUpDown>); }
TEST_F(TPipePeriodTest, UnitFlagUpDownC2V) { checkC2V(launchOrdinaryC2V<C2VMode::FinalUpDown>, true); }
TEST_F(TPipePeriodTest, UnitFlagNoSplitC2V) { checkC2V(launchOrdinaryC2V<C2VMode::FinalNoSplit>); }
} // namespace
} // namespace tpipe_period_test
