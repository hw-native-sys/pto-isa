/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstdint>

#include <gtest/gtest.h>

#include <pto/pto-inst.hpp>
#include <pto/costmodel/lightweight_costmodel.hpp>

#include "a5_cost_check.hpp"

namespace {

using namespace ::pto::mocker::lightweight;

constexpr double kAlignedPublicMaxRelError = 0.10;
constexpr double kTailPublicMaxRelError = 0.05;
constexpr int kSort32BlockElements = 32;

struct FitCase {
    PtoOpcode op;
    const char* name;
    DType dtype;
    int64_t rows;
    int64_t cols;
    double profilingCycles;
};

constexpr FitCase kCases[] = {
    {PtoOpcode::TMRGSORT, "TMRGSORT", DType::Half, 1, 8192, 1123.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Half, 128, 32, 6400.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Half, 1, 32, 50.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Half, 1, 256, 162.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Half, 64, 128, 6272.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Float, 2, 32, 100.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Float, 16, 64, 1056.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Float, 64, 64, 4224.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Float, 16, 256, 2592.0},
    {PtoOpcode::TSORT32, "TSORT32", DType::Float, 24, 256, 3888.0},
};

template <typename T, int PhysRows, int PhysCols>
double RunDynamicPublicSort32(int validRows, int validCols, bool withTmp)
{
    using namespace pto;
    constexpr int kDstColFactor = static_cast<int>(sizeof(uint64_t) / sizeof(T));
    constexpr int kTmpCols = ((PhysCols + kSort32BlockElements - 1) / kSort32BlockElements) * kSort32BlockElements;
    constexpr uint64_t kSrcBytes = static_cast<uint64_t>(PhysRows) * PhysCols * sizeof(T);
    constexpr uint64_t kIdxBytes = static_cast<uint64_t>(PhysRows) * PhysCols * sizeof(uint32_t);
    constexpr uint64_t kDstBytes = static_cast<uint64_t>(PhysRows) * PhysCols * kDstColFactor * sizeof(T);

    auto& context = perf_sim::GetCostModelCtx();
    const auto saved = context;
    context.npu_arch = perf_sim::kAscend950Arch;

    using SrcTile = Tile<TileType::Vec, T, PhysRows, PhysCols, BLayout::RowMajor, -1, -1>;
    using IdxTile = Tile<TileType::Vec, uint32_t, PhysRows, PhysCols, BLayout::RowMajor, -1, -1>;
    using DstTile = Tile<TileType::Vec, T, PhysRows, PhysCols * kDstColFactor, BLayout::RowMajor, -1, -1>;
    using TmpTile = Tile<TileType::Vec, T, 1, kTmpCols, BLayout::RowMajor>;

    SrcTile src(validRows, validCols);
    IdxTile idx(validRows, validCols);
    DstTile dst(validRows, validCols * kDstColFactor);
    TmpTile tmp;
    TASSIGN(src, 0x0);
    TASSIGN(idx, kSrcBytes);
    TASSIGN(dst, kSrcBytes + kIdxBytes);
    TASSIGN(tmp, kSrcBytes + kIdxBytes + kDstBytes);

    if (withTmp) {
        TSORT32(dst, src, idx, tmp);
    } else {
        TSORT32(dst, src, idx);
    }
    const double cycles = static_cast<double>(mocker::GetLastPtoInstrCycles());
    context = saved;
    return cycles;
}

template <typename T, int Rows, int Cols>
double RunStaticPublicSort32NoTmp()
{
    using namespace pto;
    constexpr int kDstColFactor = static_cast<int>(sizeof(uint64_t) / sizeof(T));
    constexpr uint64_t kSrcBytes = static_cast<uint64_t>(Rows) * Cols * sizeof(T);
    constexpr uint64_t kIdxBytes = static_cast<uint64_t>(Rows) * Cols * sizeof(uint32_t);

    auto& context = perf_sim::GetCostModelCtx();
    const auto saved = context;
    context.npu_arch = perf_sim::kAscend950Arch;

    using SrcTile = Tile<TileType::Vec, T, Rows, Cols, BLayout::RowMajor>;
    using IdxTile = Tile<TileType::Vec, uint32_t, Rows, Cols, BLayout::RowMajor>;
    using DstTile = Tile<TileType::Vec, T, Rows, Cols * kDstColFactor, BLayout::RowMajor>;

    SrcTile src;
    IdxTile idx;
    DstTile dst;
    TASSIGN(src, 0x0);
    TASSIGN(idx, kSrcBytes);
    TASSIGN(dst, kSrcBytes + kIdxBytes);

    TSORT32(dst, src, idx);
    const double cycles = static_cast<double>(mocker::GetLastPtoInstrCycles());
    context = saved;
    return cycles;
}

template <typename T, int PhysRows, int PhysCols>
void CheckAlignedPublicSort32(int validRows, int validCols, double expectedCycles)
{
    const double withTmpCycles = RunDynamicPublicSort32<T, PhysRows, PhysCols>(validRows, validCols, true);
    const double noTmpCycles = RunDynamicPublicSort32<T, PhysRows, PhysCols>(validRows, validCols, false);
    EXPECT_NEAR(withTmpCycles, expectedCycles, expectedCycles * kAlignedPublicMaxRelError);
    EXPECT_NEAR(noTmpCycles, expectedCycles, expectedCycles * kAlignedPublicMaxRelError);
    EXPECT_DOUBLE_EQ(noTmpCycles, withTmpCycles);
}

template <typename T, int PhysRows, int PhysCols>
void CheckUnalignedPublicSort32WithTmp(int validRows, int validCols, double expectedCycles)
{
    const double withTmpCycles = RunDynamicPublicSort32<T, PhysRows, PhysCols>(validRows, validCols, true);
    EXPECT_NEAR(withTmpCycles, expectedCycles, expectedCycles * kTailPublicMaxRelError);
}

TEST(A5SortFit, HardwareProfiles)
{
    constexpr double kRequiredPrecision = 0.90;
    for (const auto& testCase : kCases) {
        CostModelInput input{
            .op = testCase.op,
            .dtype = testCase.dtype,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .valid_rows = testCase.rows,
            .valid_cols = testCase.cols,
        };
        pto::test::ExpectA5CycleNear(testCase.name, input, testCase.profilingCycles, kRequiredPrecision);
    }
}

TEST(A5SortFit, SortWithoutTemporaryTileShortRows)
{
    struct SortCase {
        DType dtype;
        const char* name;
        int64_t rows;
        int64_t cols;
        double profilingCycles;
    };
    constexpr SortCase kSortCases[] = {
        {DType::Half, "TSORT32/no_tmp/fp16", 16, 16, 138.2},
        {DType::Float, "TSORT32/no_tmp/fp32", 16, 16, 137.2},
        {DType::Half, "TSORT32/no_tmp/fp16", 64, 16, 522.2},
    };
    constexpr double kRequiredPrecision = 0.95;
    for (const auto& testCase : kSortCases) {
        const CostModelInput input{
            .op = PtoOpcode::TSORT32,
            .dtype = testCase.dtype,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .valid_rows = testCase.rows,
            .valid_cols = testCase.cols,
            .a5_shape_path = A5ShapePathHint::Path2D,
            .a5_op_params = "no_tmp_subrepeat",
        };
        pto::test::ExpectA5CycleNear(testCase.name, input, testCase.profilingCycles, kRequiredPrecision);
    }
}

TEST(A5SortFit, PublicApiAlignedOverloadsMatchAndUseSourceCols)
{
    CheckAlignedPublicSort32<half, 1, 32>(1, 32, 50.0);
    CheckAlignedPublicSort32<half, 1, 256>(1, 256, 162.0);
    CheckAlignedPublicSort32<float, 2, 32>(2, 32, 100.0);
    CheckAlignedPublicSort32<float, 16, 32>(16, 32, 800.0);
    CheckAlignedPublicSort32<float, 16, 64>(16, 64, 1056.0);
}

TEST(A5SortFit, PublicApiNoTmpRejectsUnalignedValidCols)
{
    EXPECT_DOUBLE_EQ((RunDynamicPublicSort32<half, 16, 32>(16, 16, false)), 0.0);
    EXPECT_DOUBLE_EQ((RunDynamicPublicSort32<float, 16, 32>(16, 16, false)), 0.0);
    EXPECT_DOUBLE_EQ((RunDynamicPublicSort32<half, 64, 32>(64, 16, false)), 0.0);
    EXPECT_DOUBLE_EQ((RunDynamicPublicSort32<float, 16, 64>(16, 48, false)), 0.0);
    EXPECT_DOUBLE_EQ((RunDynamicPublicSort32<half, 16, 128>(16, 48, false)), 0.0);
    EXPECT_DOUBLE_EQ((RunStaticPublicSort32NoTmp<half, 16, 16>()), 0.0);

    for (const int64_t cols : {16, 48}) {
        const CostModelInput input{
            .op = PtoOpcode::TSORT32,
            .dtype = DType::Float,
            .rows = 16,
            .cols = 64,
            .arch = CostModelArch::A5,
            .valid_rows = 16,
            .valid_cols = cols,
            .a5_op_params = "no_tmp",
        };
        uint64_t cycles = 0;
        EXPECT_FALSE(a5::TryEstimateA5VfCycles(input, cycles));
        EXPECT_DOUBLE_EQ(EstimateCycles(input).cycles, 0.0);
    }
}

TEST(A5SortFit, PublicApiWithTmpUnalignedMatchesHardwareProfiles)
{
    // A5 hardware measurements for 4-arg TSORT32 tail-padding path.
    CheckUnalignedPublicSort32WithTmp<half, 1, 32>(1, 16, 125.0);
    CheckUnalignedPublicSort32WithTmp<half, 16, 32>(16, 16, 2000.0);
    CheckUnalignedPublicSort32WithTmp<half, 64, 32>(64, 16, 8000.0);
    CheckUnalignedPublicSort32WithTmp<half, 16, 64>(16, 48, 2256.0);
    CheckUnalignedPublicSort32WithTmp<half, 16, 256>(16, 240, 3808.0);
    CheckUnalignedPublicSort32WithTmp<float, 16, 32>(16, 16, 2000.0);
    CheckUnalignedPublicSort32WithTmp<float, 16, 64>(16, 48, 2256.0);
    CheckUnalignedPublicSort32WithTmp<float, 16, 96>(16, 80, 2528.0);
    CheckUnalignedPublicSort32WithTmp<float, 16, 256>(16, 240, 3840.0);
}

TEST(A5SortFit, PublicApiUsesSourceValidColsOverPhysicalAndDstCols)
{
    CheckAlignedPublicSort32<float, 16, 128>(16, 64, 1056.0);
    CheckAlignedPublicSort32<half, 1, 64>(1, 32, 50.0);
    EXPECT_DOUBLE_EQ((RunDynamicPublicSort32<half, 16, 64>(16, 16, false)), 0.0);
    EXPECT_DOUBLE_EQ((RunDynamicPublicSort32<float, 16, 128>(16, 48, false)), 0.0);
    CheckUnalignedPublicSort32WithTmp<half, 16, 64>(16, 16, 2000.0);
    CheckUnalignedPublicSort32WithTmp<float, 16, 128>(16, 48, 2256.0);
}

template <typename T, int PhysRows, int PhysCols>
double RunBroadcastIdxPublicSort32(int validRows, int validCols, int idxRows, bool withTmp, uint32_t arch)
{
    using namespace pto;
    constexpr int kSort32BlockElements = 32;
    constexpr int kDstColFactor = static_cast<int>(sizeof(uint64_t) / sizeof(T));
    constexpr int kTmpCols = ((PhysCols + kSort32BlockElements - 1) / kSort32BlockElements) * kSort32BlockElements;

    auto& context = perf_sim::GetCostModelCtx();
    const auto saved = context;
    context.npu_arch = arch;

    using SrcTile = Tile<TileType::Vec, T, PhysRows, PhysCols, BLayout::RowMajor, -1, -1>;
    using IdxTile = Tile<TileType::Vec, uint32_t, PhysRows, PhysCols, BLayout::RowMajor, -1, -1>;
    using DstTile = Tile<TileType::Vec, T, PhysRows, PhysCols * kDstColFactor, BLayout::RowMajor, -1, -1>;
    using TmpTile = Tile<TileType::Vec, T, 1, kTmpCols, BLayout::RowMajor>;

    SrcTile src(validRows, validCols);
    IdxTile idx(idxRows, validCols);
    DstTile dst(validRows, validCols * kDstColFactor);
    TmpTile tmp;

    if (withTmp) {
        TSORT32(dst, src, idx, tmp);
    } else {
        TSORT32(dst, src, idx);
    }
    const double cycles = static_cast<double>(mocker::GetLastPtoInstrCycles());
    context = saved;
    return cycles;
}

TEST(A5SortFit, PublicApiBroadcastIndexMatchesNonBroadcast)
{
    for (const uint32_t arch : {pto::perf_sim::kAscend950Arch, pto::perf_sim::kAscend950UrmaArch}) {
        const double alignedRef = RunDynamicPublicSort32<float, 16, 64>(16, 64, false);
        const double tailRef = RunDynamicPublicSort32<float, 16, 64>(16, 48, true);
        const double fp16TailRef = RunDynamicPublicSort32<half, 16, 64>(16, 48, true);
        ASSERT_DOUBLE_EQ(alignedRef, 1056.0);
        ASSERT_GT(tailRef, 0.0);
        ASSERT_GT(fp16TailRef, 0.0);

        EXPECT_DOUBLE_EQ((RunBroadcastIdxPublicSort32<float, 16, 64>(16, 64, 1, false, arch)), alignedRef);
        EXPECT_DOUBLE_EQ((RunBroadcastIdxPublicSort32<float, 16, 64>(16, 64, 1, true, arch)), alignedRef);
        EXPECT_DOUBLE_EQ((RunBroadcastIdxPublicSort32<float, 16, 64>(16, 48, 1, true, arch)), tailRef);
        EXPECT_DOUBLE_EQ((RunBroadcastIdxPublicSort32<half, 16, 64>(16, 48, 1, true, arch)), fp16TailRef);
        EXPECT_DOUBLE_EQ((RunBroadcastIdxPublicSort32<float, 16, 64>(16, 64, 2, false, arch)), 0.0);

        // Static 1x64 broadcast index tile is also valid for 16x48 unaligned input.
        auto& ctx = pto::perf_sim::GetCostModelCtx();
        const auto saved = ctx;
        ctx.npu_arch = arch;
        pto::Tile<pto::TileType::Vec, float, 16, 64, pto::BLayout::RowMajor, -1, -1> src(16, 48);
        pto::Tile<pto::TileType::Vec, uint32_t, 1, 64, pto::BLayout::RowMajor> staticIdx;
        pto::Tile<pto::TileType::Vec, float, 16, 128, pto::BLayout::RowMajor, -1, -1> dst(16, 96);
        pto::Tile<pto::TileType::Vec, float, 1, 64, pto::BLayout::RowMajor> tmp;
        pto::TSORT32(dst, src, staticIdx, tmp);
        EXPECT_DOUBLE_EQ(static_cast<double>(pto::mocker::GetLastPtoInstrCycles()), tailRef);
        ctx = saved;
    }
}

TEST(A5SortFit, PublicApiTailPaddingValidatesPhysicalStorageCapacity)
{
    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = pto::perf_sim::kAscend950Arch;

    // FP32 16x48 requires padded 64 cols (src>=16x64, idx>=16x64 or 1x64, dst>=16x128, tmp>=64).
    pto::Tile<pto::TileType::Vec, float, 16, 64, pto::BLayout::RowMajor, -1, -1> srcOk(16, 48);
    pto::Tile<pto::TileType::Vec, uint32_t, 16, 64, pto::BLayout::RowMajor, -1, -1> idxOk(16, 48);
    pto::Tile<pto::TileType::Vec, float, 16, 128, pto::BLayout::RowMajor, -1, -1> dstOk(16, 96);
    pto::Tile<pto::TileType::Vec, float, 1, 64, pto::BLayout::RowMajor> tmpOk;
    pto::TSORT32(dstOk, srcOk, idxOk, tmpOk);
    const uint64_t expected = pto::mocker::GetLastPtoInstrCycles();
    ASSERT_GT(expected, 0U);

    pto::Tile<pto::TileType::Vec, float, 1, 8, pto::BLayout::RowMajor> tmpTooSmall;
    pto::TSORT32(dstOk, srcOk, idxOk, tmpTooSmall);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);

    pto::Tile<pto::TileType::Vec, float, 16, 96, pto::BLayout::RowMajor, -1, -1> dstTooNarrow(16, 96);
    pto::TSORT32(dstTooNarrow, srcOk, idxOk, tmpOk);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);

    pto::Tile<pto::TileType::Vec, float, 16, 48, pto::BLayout::RowMajor, -1, -1> srcTooNarrow(16, 48);
    pto::TSORT32(dstOk, srcTooNarrow, idxOk, tmpOk);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);

    pto::Tile<pto::TileType::Vec, uint32_t, 1, 48, pto::BLayout::RowMajor, -1, -1> idxTooNarrow(1, 48);
    pto::TSORT32(dstOk, srcOk, idxTooNarrow, tmpOk);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);

    ctx = saved;
}

TEST(A5SortFit, PublicApiLargeRowPreservesTailOnlyTmpThreshold)
{
    auto& ctx = pto::perf_sim::GetCostModelCtx();
    const auto saved = ctx;
    ctx.npu_arch = pto::perf_sim::kAscend950Arch;

    // FP32 1x2032 -> 8128B <= 8160B (Path A): needs full padded row (2048 floats) in tmp.
    pto::Tile<pto::TileType::Vec, float, 1, 2048, pto::BLayout::RowMajor, -1, -1> srcPathA(1, 2032);
    pto::Tile<pto::TileType::Vec, uint32_t, 1, 2048, pto::BLayout::RowMajor, -1, -1> idxPathA(1, 2032);
    pto::Tile<pto::TileType::Vec, float, 1, 4096, pto::BLayout::RowMajor, -1, -1> dstPathA(1, 4064);
    pto::Tile<pto::TileType::Vec, float, 1, 32, pto::BLayout::RowMajor> tmpOneBlock;
    pto::Tile<pto::TileType::Vec, float, 1, 2048, pto::BLayout::RowMajor> tmpFullRow;
    pto::TSORT32(dstPathA, srcPathA, idxPathA, tmpOneBlock);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TSORT32(dstPathA, srcPathA, idxPathA, tmpFullRow);
    EXPECT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);

    // FP32 1x2064 -> 8256B > 8160B (Path B): tail-only chunking requires only 32 floats in tmp.
    pto::Tile<pto::TileType::Vec, float, 1, 2080, pto::BLayout::RowMajor, -1, -1> srcPathB(1, 2064);
    pto::Tile<pto::TileType::Vec, uint32_t, 1, 2080, pto::BLayout::RowMajor, -1, -1> idxPathB(1, 2064);
    pto::Tile<pto::TileType::Vec, float, 1, 4160, pto::BLayout::RowMajor, -1, -1> dstPathB(1, 4128);
    pto::Tile<pto::TileType::Vec, float, 1, 16, pto::BLayout::RowMajor> tmpHalfBlock;
    pto::TSORT32(dstPathB, srcPathB, idxPathB, tmpOneBlock);
    EXPECT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TSORT32(dstPathB, srcPathB, idxPathB, tmpHalfBlock);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);

    // FP16 1x4112 -> 8224B > 8160B (Path B): tail-only chunking requires only 32 halves in tmp.
    pto::Tile<pto::TileType::Vec, half, 1, 4128, pto::BLayout::RowMajor, -1, -1> hSrcPathB(1, 4112);
    pto::Tile<pto::TileType::Vec, uint32_t, 1, 4128, pto::BLayout::RowMajor, -1, -1> hIdxPathB(1, 4112);
    pto::Tile<pto::TileType::Vec, half, 1, 16512, pto::BLayout::RowMajor, -1, -1> hDstPathB(1, 16448);
    pto::Tile<pto::TileType::Vec, half, 1, 32, pto::BLayout::RowMajor> hTmpOneBlock;
    pto::Tile<pto::TileType::Vec, half, 1, 16, pto::BLayout::RowMajor> hTmpHalfBlock;
    pto::TSORT32(hDstPathB, hSrcPathB, hIdxPathB, hTmpOneBlock);
    EXPECT_GT(pto::mocker::GetLastPtoInstrCycles(), 0U);
    pto::TSORT32(hDstPathB, hSrcPathB, hIdxPathB, hTmpHalfBlock);
    EXPECT_EQ(pto::mocker::GetLastPtoInstrCycles(), 0U);

    ctx = saved;
}

} // namespace
