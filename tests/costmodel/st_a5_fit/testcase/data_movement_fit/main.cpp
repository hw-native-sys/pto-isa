/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <gtest/gtest.h>

#include <pto/pto-inst.hpp>

#include "a5_cost_check.hpp"

namespace {

using namespace ::pto::mocker::lightweight;

struct DequantFitCase {
    int64_t rows;
    int64_t cols;
    double profilingCycles;
};

constexpr DequantFitCase kDequantCases[] = {
    {1, 64, 50.1}, {1, 128, 51.0}, {1, 256, 57.0}, {1, 512, 67.0},
    {2, 64, 55.0}, {4, 128, 69.0}, {8, 128, 92.0}, {16, 128, 164.0},
};

TEST(A5DataMovementFit, DequantHardwareProfiles)
{
    constexpr double kRequiredPrecision = 0.90;
    for (const auto& testCase : kDequantCases) {
        CostModelInput input{
            .op = PtoOpcode::TDEQUANT,
            .dtype = DType::Int8,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .dst_dtype = DType::Float,
            .valid_rows = testCase.rows,
            .valid_cols = testCase.cols,
        };
        pto::test::ExpectA5CycleNear("TDEQUANT", input, testCase.profilingCycles, kRequiredPrecision);
    }
}

TEST(A5DataMovementFit, DequantAdapterPreservesArchitectureAndDTypes)
{
    constexpr uint64_t kExpectedCycles = 98;
    auto& runtimeContext = ::pto::perf_sim::GetCostModelCtx();
    const uint32_t originalArch = runtimeContext.npu_arch;
    runtimeContext.npu_arch = ::pto::perf_sim::kAscend950Arch;
    EXPECT_EQ(::pto::perf_sim::EstimateLightweightCycles("TDEQUANT", 8, 128, "int8", "fp32"), kExpectedCycles);
    runtimeContext.npu_arch = originalArch;
}

TEST(A5DataMovementFit, ReshapeUsesScalarAliasCost)
{
    CostModelInput input{
        .op = PtoOpcode::TRESHAPE,
        .dtype = DType::Half,
        .rows = 1,
        .cols = 128,
        .arch = CostModelArch::A5,
    };
    const CostModelResult result = EstimateCycles(input);
    EXPECT_EQ(result.cycles, 1.0);
}

struct StoreFitCase {
    DType dtype;
    int64_t rows;
    int64_t cols;
    double profilingCycles;
};

constexpr StoreFitCase kStoreCases[] = {
    {DType::Half, 16, 16, 38.4},    {DType::Half, 16, 64, 50.0},    {DType::Half, 16, 256, 98.0},
    {DType::Half, 64, 128, 162.4},  {DType::Half, 128, 128, 290.1}, {DType::Float, 16, 16, 42.5},
    {DType::Float, 16, 64, 66.0},   {DType::Float, 64, 128, 290.1}, {DType::Int32, 16, 16, 42.5},
    {DType::Int32, 16, 256, 162.1},
};

TEST(A5DataMovementFit, StoreStreamingHardwareProfiles)
{
    constexpr double kRequiredPrecision = 0.90;
    for (const auto& testCase : kStoreCases) {
        CostModelInput input{
            .op = PtoOpcode::TSTORE,
            .dtype = testCase.dtype,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .layout = MemLayout::ND,
            .tile_type = TransferTileType::VecTile,
            .data_size = testCase.rows * testCase.cols,
        };
        pto::test::ExpectA5CycleNear("TSTORE", input, testCase.profilingCycles, kRequiredPrecision);
    }
}

template <int M, int N, typename T = float>
void CheckFpStore(double measured)
{
    using namespace pto;
    using Acc = TileAcc<T, (M + 15) / 16 * 16, N, M, N>;
    using Scale = Tile<TileType::Scaling, uint64_t, 1, N, BLayout::RowMajor, 1, N, SLayout::NoneBox>;
    using Output = GlobalTensor<half, pto::Shape<1, 1, 1, M, N>, pto::Stride<M * N, M * N, M * N, N, 1>>;
    Acc acc;
    Scale scale;
    Output dst(nullptr);
    TSTORE_FP(dst, acc, scale);
    EXPECT_NEAR(mocker::GetLastPtoInstrCycles(), measured, 0.10 * measured);
    TSTORE(dst, acc, scale);
    EXPECT_NEAR(mocker::GetLastPtoInstrCycles(), measured, 0.10 * measured);
    TSTORE_FP<Acc, Output, Scale, AtomicType::AtomicNone, ReluPreMode::NormalRelu>(dst, acc, scale);
    EXPECT_EQ(mocker::GetLastPtoInstrCycles(), 0);
}

TEST(A5DataMovementFit, FpStorePublicHardwareProfiles)
{
    auto& context = pto::perf_sim::GetCostModelCtx();
    const auto oldArch = context.npu_arch;
    for (auto arch : {pto::perf_sim::kAscend950Arch, pto::perf_sim::kAscend950UrmaArch}) {
        context.npu_arch = arch;
        // Single-core FIX cycles per store, from the 1024 vs 256 iteration slope.
        CheckFpStore<16, 16, int32_t>(159.87);
        CheckFpStore<64, 64, int32_t>(245.56);
        CheckFpStore<32, 256, int32_t>(355.74);
        CheckFpStore<24, 256, int32_t>(281.60);
        CheckFpStore<96, 16>(191.9455);
        CheckFpStore<160, 32>(272.0161);
        CheckFpStore<128, 48>(303.2722);
        CheckFpStore<80, 80>(332.8712);
        CheckFpStore<24, 144>(649.0017);
        CheckFpStore<192, 144>(1823.8177);
        CheckFpStore<56, 160>(588.1508);
        CheckFpStore<64, 176>(814.5253);
        CheckFpStore<248, 176>(2035.5986);
        CheckFpStore<128, 192>(729.7380);
        CheckFpStore<48, 208>(678.2876);
        CheckFpStore<192, 224>(1548.2328);
        CheckFpStore<160, 240>(1625.1335);
        CheckFpStore<112, 256>(662.2006);
    }
    context.npu_arch = oldArch;
}

TEST(A5DataMovementFit, FpStoreRejectsUnmeasuredInputs)
{
    using namespace pto;
    auto& context = perf_sim::GetCostModelCtx();
    const auto oldArch = context.npu_arch;
    context.npu_arch = perf_sim::kAscend950Arch;
    TileAcc<float, 32, 48> acc;
    TileAcc<int32_t, 32, 48> integerAcc;
    Tile<TileType::Scaling, uint64_t, 1, 48, BLayout::RowMajor, 1, 48> scale;
    GlobalTensor<half, pto::Shape<1, 1, 1, 32, 48>, pto::Stride<1536, 1536, 1536, 48, 1>> dst(nullptr);
    GlobalTensor<half, pto::Shape<1, 1, 1, 32, 48>, pto::Stride<2048, 2048, 2048, 64, 1>> padded(nullptr);
    Tile<TileType::Acc, float, 32, 48, BLayout::ColMajor, 32, 48, SLayout::RowMajor> explicitAcc;
    TSTORE_FP(dst, explicitAcc, scale);
    EXPECT_NEAR(mocker::GetLastPtoInstrCycles(), 203.0, 20.3);
    TSTORE_FP(padded, acc, scale);
    EXPECT_EQ(mocker::GetLastPtoInstrCycles(), 0);
    TSTORE_FP(dst, integerAcc, scale);
    EXPECT_EQ(mocker::GetLastPtoInstrCycles(), 0);
    TileAcc<float, 32, 48, 24, 48> partial;
    TSTORE_FP(dst, partial, scale);
    EXPECT_EQ(mocker::GetLastPtoInstrCycles(), 0);
    Tile<TileType::Scaling, uint64_t, 1, 16, BLayout::RowMajor, 1, 16> shortScale;
    TSTORE_FP(dst, acc, shortScale);
    EXPECT_EQ(mocker::GetLastPtoInstrCycles(), 0);
    context.npu_arch = oldArch;
}

} // namespace
