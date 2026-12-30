/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <atomic>
#include <cstdlib>
#include <string>

#include <gtest/gtest.h>

#include "pto/comm/async/ccu/ccu_program_config.hpp"

namespace pto::comm::ccu {
namespace {

class ScopedEnv {
public:
    explicit ScopedEnv(const char* name) : name_(name)
    {
        const char* value = std::getenv(name);
        if (value != nullptr) {
            wasSet_ = true;
            original_ = value;
        }
    }

    ~ScopedEnv()
    {
        if (wasSet_) {
            setenv(name_, original_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }

    void Unset() const { ASSERT_EQ(unsetenv(name_), 0); }
    void Set(const char* value) const { ASSERT_EQ(setenv(name_, value, 1), 0); }

private:
    const char* name_;
    bool wasSet_{false};
    std::string original_;
};

TEST(CcuConfig, UnsetOverridesUseDefaults)
{
    ScopedEnv banks("PTO_CCU_MS_BANKS_PER_LANE");
    ScopedEnv chunks("PTO_CCU_PARALLEL_CHUNKS");
    ScopedEnv compact("PTO_CCU_COMPACT_OPERAND_LANES");
    banks.Unset();
    chunks.Unset();
    EXPECT_EQ(ActiveMsBanksPerLane(), CCU_MS_INTERLEAVE);
    compact.Set("0");
    EXPECT_EQ(CcuChunkPolicy::ForOperands(2).parallelChunks, DefaultParallelChunks(CCU_MS_INTERLEAVE));
    compact.Set("1");
    EXPECT_EQ(CcuChunkPolicy::ForOperands(2).parallelChunks, DefaultParallelChunks(2));
}

TEST(CcuConfig, WarnsOnceWithoutCachingValue)
{
    constexpr auto name = "PTO_CCU_TEST_OVERRIDE";
    ScopedEnv env(name);
    std::atomic_flag warned = ATOMIC_FLAG_INIT;
    env.Set("3xyz");
    testing::internal::CaptureStderr();
    EXPECT_EQ(detail::ReadPositiveEnv(name, warned), 0u);
    EXPECT_EQ(detail::ReadPositiveEnv(name, warned), 0u);
    const std::string output = testing::internal::GetCapturedStderr();
    const auto first = output.find(name);
    ASSERT_NE(first, std::string::npos);
    EXPECT_EQ(output.find(name, first + 1), std::string::npos);
    env.Set("7");
    EXPECT_EQ(detail::ReadPositiveEnv(name, warned), 7u);
}

TEST(CcuConfig, InvalidOverridesUseDefaults)
{
    ScopedEnv banks("PTO_CCU_MS_BANKS_PER_LANE");
    ScopedEnv chunks("PTO_CCU_PARALLEL_CHUNKS");
    ScopedEnv compact("PTO_CCU_COMPACT_OPERAND_LANES");
    compact.Set("1");
    const char* invalid[] = {"",   "0",    "-1",         "+3",         " 3",
                             "3 ", "3xyz", "2147483648", "4294967299", "99999999999999999999"};
    for (const char* value : invalid) {
        SCOPED_TRACE(value);
        banks.Set(value);
        chunks.Set(value);
        EXPECT_EQ(ActiveMsBanksPerLane(), CCU_MS_INTERLEAVE);
        EXPECT_EQ(ResolveFusionParallelChunks(), DefaultParallelChunks(CCU_MS_INTERLEAVE));
        EXPECT_EQ(CcuChunkPolicy::ForOperands(2).parallelChunks, DefaultParallelChunks(2));
    }
}

TEST(CcuConfig, OnlyValidOverridesDisableAutoTune)
{
    ScopedEnv banks("PTO_CCU_MS_BANKS_PER_LANE");
    ScopedEnv chunks("PTO_CCU_PARALLEL_CHUNKS");
    ScopedEnv compact("PTO_CCU_COMPACT_OPERAND_LANES");
    compact.Set("0");
    banks.Set("3xyz");
    chunks.Set("2147483648");
    EXPECT_FALSE(detail::HasManualChunkEnv());
    banks.Set("8");
    EXPECT_TRUE(detail::HasManualChunkEnv());
    banks.Unset();
    chunks.Set("16");
    EXPECT_TRUE(detail::HasManualChunkEnv());
    chunks.Unset();
    compact.Set("1");
    EXPECT_TRUE(detail::HasManualChunkEnv());
}

TEST(CcuConfig, ValidOverridesRespectLimits)
{
    ScopedEnv banks("PTO_CCU_MS_BANKS_PER_LANE");
    ScopedEnv chunks("PTO_CCU_PARALLEL_CHUNKS");
    ScopedEnv compact("PTO_CCU_COMPACT_OPERAND_LANES");
    compact.Set("0");
    banks.Set("003");
    chunks.Set("1");
    EXPECT_EQ(ActiveMsBanksPerLane(), 3u);
    EXPECT_EQ(CcuChunkPolicy::ForOperands(2).parallelChunks, kMinLoopCount);
    compact.Set("1");
    chunks.Set("7");
    EXPECT_EQ(CcuChunkPolicy::ForOperands(2).parallelChunks, 7u);
    banks.Set("17");
    chunks.Set("2147483647");
    EXPECT_EQ(ActiveMsBanksPerLane(), kCcuLaneEventMaskBits);
    EXPECT_EQ(ResolveFusionParallelChunks(), kMaxParallelChunks);
    EXPECT_EQ(CcuChunkPolicy::ForOperands(16).parallelChunks, kMaxMsBufsPerKernel / 16);
}

} // namespace
} // namespace pto::comm::ccu
