/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/common/constants.hpp>
#include <gtest/gtest.h>
#include <vector>
#include <cstdint>

#include "cost_check.hpp"

using namespace pto;

namespace {

// NOTE: TROWEXPAND's impl reads the tile backing buffer — we must provide real
// memory instead of a bogus raw address.

template <typename T, int rows, int cols, float profiling, float accuracy>
void runTRowExpand()
{
    using TileData = Tile<TileType::Vec, T, rows, cols, BLayout::RowMajor, -1, -1>;
    TileData srcTile(rows, cols);
    TileData dstTile(rows, cols);

    std::vector<T> srcBuf(rows * cols, T{});
    std::vector<T> dstBuf(rows * cols, T{});
    TASSIGN(srcTile, reinterpret_cast<std::uintptr_t>(srcBuf.data()));
    TASSIGN(dstTile, reinterpret_cast<std::uintptr_t>(dstBuf.data()));

    TROWEXPAND(dstTile, srcTile);

    EXPECT_CYCLE_NEAR(profiling, accuracy);
}

} // namespace

TEST(TRowExpand, float_64x64) { runTRowExpand<float, 64, 64, 933.0f, 0.075026f>(); }
TEST(TRowExpand, half_64x64) { runTRowExpand<half, 64, 64, 933.0f, 0.075026f>(); }
TEST(TRowExpand, int16_64x64) { runTRowExpand<int16_t, 64, 64, 933.0f, 0.90f>(); }
TEST(TRowExpand, half_16x256) { runTRowExpand<half, 16, 256, 277.0f, 0.90f>(); }

namespace {

template <typename T, int rows, int cols>
uint64_t RunRowExpandExpDifRowMajor32B()
{
    constexpr int kBlockElems = 32 / static_cast<int>(sizeof(T));
    using MainTile = Tile<TileType::Vec, T, rows, cols, BLayout::RowMajor, -1, -1>;
    using BroadcastTile = Tile<TileType::Vec, T, rows, kBlockElems, BLayout::RowMajor, -1, -1>;
    MainTile dst(rows, cols);
    MainTile src0(rows, cols);
    BroadcastTile src1(rows, kBlockElems);
    std::vector<T> dstBuf(static_cast<std::size_t>(rows) * cols, T{});
    std::vector<T> src0Buf(static_cast<std::size_t>(rows) * cols, T{});
    std::vector<T> src1Buf(static_cast<std::size_t>(rows) * kBlockElems, T{});
    TASSIGN(dst, reinterpret_cast<std::uintptr_t>(dstBuf.data()));
    TASSIGN(src0, reinterpret_cast<std::uintptr_t>(src0Buf.data()));
    TASSIGN(src1, reinterpret_cast<std::uintptr_t>(src1Buf.data()));
    TROWEXPANDEXPDIF(dst, src0, src1);
    return ::pto::mocker::GetTrace().executed_pto.back().total_cycles;
}

template <typename T, int rows, int cols>
uint64_t RunRowExpandExpDifColMajor()
{
    constexpr int kBlockElems = 32 / static_cast<int>(sizeof(T));
    constexpr int kAlignedRows = ((rows + kBlockElems - 1) / kBlockElems) * kBlockElems;
    using MainTile = Tile<TileType::Vec, T, rows, cols, BLayout::RowMajor, -1, -1>;
    using VecTile = Tile<TileType::Vec, T, kAlignedRows, 1, BLayout::ColMajor, -1, -1>;
    using TmpTile = Tile<TileType::Vec, T, kAlignedRows, kBlockElems, BLayout::RowMajor, -1, -1>;
    MainTile dst(rows, cols);
    MainTile src0(rows, cols);
    VecTile src1(rows, 1);
    TmpTile tmp(rows, kBlockElems);
    std::vector<T> dstBuf(static_cast<std::size_t>(rows) * cols, T{});
    std::vector<T> src0Buf(static_cast<std::size_t>(rows) * cols, T{});
    std::vector<T> src1Buf(static_cast<std::size_t>(kAlignedRows), T{});
    std::vector<T> tmpBuf(static_cast<std::size_t>(kAlignedRows) * kBlockElems, T{});
    TASSIGN(dst, reinterpret_cast<std::uintptr_t>(dstBuf.data()));
    TASSIGN(src0, reinterpret_cast<std::uintptr_t>(src0Buf.data()));
    TASSIGN(src1, reinterpret_cast<std::uintptr_t>(src1Buf.data()));
    TASSIGN(tmp, reinterpret_cast<std::uintptr_t>(tmpBuf.data()));
    TROWEXPANDEXPDIF(dst, src0, src1, tmp);
    return ::pto::mocker::GetTrace().executed_pto.back().total_cycles;
}

} // namespace

TEST(TRowExpandExpDif, RowMajor32BPathPreserved)
{
    auto sumCceCycles = [](const ::pto::mocker::PtoInstrRecord& trace) {
        uint64_t total = 0;
        for (const auto& call : trace.cce_calls) {
            total += call.cycles;
        }
        return total;
    };

    const uint64_t fp32Cycles = RunRowExpandExpDifRowMajor32B<float, 64, 64>();
    const auto& fp32Trace = ::pto::mocker::GetTrace().executed_pto.back();
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(fp32Trace, "vbrcb"), 0U);
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(fp32Trace, "pipe_barrier"), 1U);
    const uint64_t fp32RawStub = sumCceCycles(fp32Trace);
    const auto fp32Est = ::pto::mocker::hybrid::EstimateRowExpandExpDifTargetPipe(
        {"TROWEXPANDEXPDIF", 64, 64, "fp32", "fp32", fp32RawStub, &fp32Trace});
    ASSERT_TRUE(static_cast<bool>(fp32Est));
    EXPECT_EQ(fp32Est.kind, ::pto::mocker::hybrid::ModelKind::PTO_COMPOSITE_ANALYTIC);
    EXPECT_EQ(fp32Cycles, 260U);
    EXPECT_LT(fp32Cycles, fp32RawStub);

    const uint64_t fp16Cycles = RunRowExpandExpDifRowMajor32B<half, 64, 128>();
    const auto& fp16Trace = ::pto::mocker::GetTrace().executed_pto.back();
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(fp16Trace, "vbrcb"), 0U);
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(fp16Trace, "pipe_barrier"), 1U);
    const uint64_t fp16RawStub = sumCceCycles(fp16Trace);
    const auto fp16Est = ::pto::mocker::hybrid::EstimateRowExpandExpDifTargetPipe(
        {"TROWEXPANDEXPDIF", 64, 128, "fp16", "fp16", fp16RawStub, &fp16Trace});
    ASSERT_TRUE(static_cast<bool>(fp16Est));
    EXPECT_EQ(fp16Est.kind, ::pto::mocker::hybrid::ModelKind::PTO_COMPOSITE_ANALYTIC);
    EXPECT_EQ(fp16Cycles, 387U);
    EXPECT_LT(fp16Cycles, fp16RawStub);
}

TEST(TRowExpandExpDif, ColMajorBrcbCalibratedAndIntermediateCols)
{
    EXPECT_EQ((RunRowExpandExpDifColMajor<float, 16, 16>()), 66U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<float, 32, 32>()), 112U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<float, 64, 64>()), 289U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<float, 64, 128>()), 547U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<float, 16, 256>()), 282U);

    // Intermediate fp32 width (192 = 3 repeats) scales linearly instead of
    // jumping to the 256-column (4-repeat) bucket.
    const uint64_t c128 = RunRowExpandExpDifColMajor<float, 128, 128>();
    const uint64_t c192 = RunRowExpandExpDifColMajor<float, 128, 192>();
    const uint64_t c256 = RunRowExpandExpDifColMajor<float, 128, 256>();
    EXPECT_GT(c192, c128);
    EXPECT_LT(c192, c256);
    EXPECT_EQ(c192, 1584U);

    EXPECT_EQ((RunRowExpandExpDifColMajor<half, 16, 16>()), 79U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<half, 2, 32>()), 24U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<half, 64, 64>()), 247U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<half, 64, 128>()), 390U);
    EXPECT_EQ((RunRowExpandExpDifColMajor<half, 16, 256>()), 218U);
}

TEST(TRowExpandExpDif, RowAndColDomainBoundaries)
{
    // validRow == 255 uses single vbrcb (2 barriers) and hits the calibrated model.
    const uint64_t r255 = RunRowExpandExpDifColMajor<float, 255, 8>();
    const auto& t255 = ::pto::mocker::GetTrace().executed_pto.back();
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(t255, "vbrcb"), 1U);
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(t255, "pipe_barrier"), 2U);
    EXPECT_EQ(r255, 389U);

    // validRow == 256 lowers via TRowExpandBinaryNormMode (240+16 chunks ->
    // 2 vbrcb, 4 barriers) and falls back cleanly to the raw stub.
    RunRowExpandExpDifColMajor<float, 256, 8>();
    const auto& t256 = ::pto::mocker::GetTrace().executed_pto.back();
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(t256, "vbrcb"), 2U);
    EXPECT_EQ(::pto::mocker::hybrid::CountCceCalls(t256, "pipe_barrier"), 4U);
    const auto est256 = ::pto::mocker::hybrid::EstimateRowExpandExpDifTargetPipe(
        {"TROWEXPANDEXPDIF", 256, 8, "fp32", "fp32", ::pto::mocker::GetLastPtoInstrCycles(), &t256});
    EXPECT_FALSE(static_cast<bool>(est256));

    // cols > 256 falls back cleanly to the raw stub.
    RunRowExpandExpDifColMajor<float, 16, 512>();
    const auto& t512 = ::pto::mocker::GetTrace().executed_pto.back();
    const auto est512 = ::pto::mocker::hybrid::EstimateRowExpandExpDifTargetPipe(
        {"TROWEXPANDEXPDIF", 16, 512, "fp32", "fp32", ::pto::mocker::GetLastPtoInstrCycles(), &t512});
    EXPECT_FALSE(static_cast<bool>(est512));
}
