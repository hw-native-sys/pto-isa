/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <pto/pto-inst.hpp>

using namespace pto;
using pto::mocker::lightweight::DefaultInputProfile;

namespace {

void ResetA5Context(bool assumeDefaultInputs = true, uint32_t arch = perf_sim::kAscend950Arch)
{
    auto& ctx = perf_sim::GetCostModelCtx();
    ctx = {};
    ctx.npu_arch = arch;
    ctx.assume_default_inputs = assumeDefaultInputs;
    mocker::ResetTrace();
}

template <typename Fn>
uint64_t RunAndExpectTrace(const char* expectedOpcode, Fn&& fn)
{
    const size_t before = mocker::GetTrace().executed_pto.size();
    fn();
    const auto& executed = mocker::GetTrace().executed_pto;
    EXPECT_EQ(executed.size(), before + 1u);
    if (!executed.empty()) {
        EXPECT_EQ(executed.back().name, expectedOpcode);
    }
    return mocker::GetLastPtoInstrCycles();
}

void ExpectWithinRel(uint64_t predicted, double measured, double maxRelErr = 0.10)
{
    ASSERT_GT(measured, 0.0);
    EXPECT_LE(std::abs(static_cast<double>(predicted) - measured) / measured, maxRelErr)
        << "predicted=" << predicted << " measured=" << measured;
}

template <typename T, int R, int C, int S = C>
using NdGm = GlobalTensor<T, Shape<1, 1, 1, R, C>, Stride<R * S, R * S, R * S, S, 1>>;

template <typename T, int R, int C>
using StaticVecTile = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, R, C>;

template <typename T, int R, int C>
using DynVecTile = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, -1, -1>;

template <int TR, int TC, int GR, int GC, int GS = GC>
uint64_t CheckPrefetch(float* buf, double measured)
{
    StaticVecTile<float, TR, TC> tile;
    NdGm<float, GR, GC, GS> gm(buf);
    const uint64_t cycles = RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(tile, gm); });
    ExpectWithinRel(cycles, measured);
    return cycles;
}

template <typename T, int R, int C>
void CheckNdLoad(T* buf, double measured)
{
    StaticVecTile<T, R, C> tile;
    NdGm<T, R, C> gm(buf);
    ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD(tile, gm); }), measured);
}

template <int R, int PC, int VC, int S>
void CheckNdStrided(float* buf, double loadMeas, double storeMeas)
{
    NdGm<float, R, VC, S> gm(buf);
    if constexpr (PC == VC) {
        StaticVecTile<float, R, PC> tile;
        ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD(tile, gm); }), loadMeas);
        ExpectWithinRel(RunAndExpectTrace("TSTORE", [&] { TSTORE(gm, tile); }), storeMeas);
    } else {
        DynVecTile<float, R, PC> tile(R, VC);
        ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD(tile, gm); }), loadMeas);
        ExpectWithinRel(RunAndExpectTrace("TSTORE", [&] { TSTORE(gm, tile); }), storeMeas);
    }
}

template <typename T, int R, int C>
uint64_t RunNdAtomicAdd(T* buf)
{
    using TileT = StaticVecTile<T, R, C>;
    using GmT = NdGm<T, R, C>;
    TileT tile;
    GmT gm(buf);
    return RunAndExpectTrace("TSTORE", [&] { TSTORE<TileT, GmT, AtomicType::AtomicAdd>(gm, tile); });
}

} // namespace

TEST(A5GeneralizedFit, TableTransfersAndSyncControl)
{
    ResetA5Context(true);
    alignas(512) float tableBuf[64 * 32]{};
    GlobalTensor<float, Shape<1, 1, 1, 64, 32>, Stride<2048, 2048, 2048, 32, 1>> gm(tableBuf);
    Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1> data(8, 32);
    Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, -1, -1> rowIdx(1, 8);
    Tile<TileType::Vec, int32_t, 8, 32, BLayout::RowMajor, -1, -1> elemIdx(8, 32);

    const uint64_t gatherRow = RunAndExpectTrace("MGATHER", [&] { MGATHER(data, gm, rowIdx); });
    EXPECT_GT(gatherRow, 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::IdentityBlocks);
    EXPECT_GT(RunAndExpectTrace("MGATHER", [&] { MGATHER<Coalesce::Elem>(data, gm, elemIdx); }), 0u);
    EXPECT_GT(RunAndExpectTrace("MGATHER", [&] { MGATHER<Coalesce::Row, GatherOOB::Zero>(data, gm, rowIdx); }), 0u);

    const uint64_t scatterRowLast = RunAndExpectTrace("MSCATTER", [&] { MSCATTER(gm, data, rowIdx); });
    const uint64_t scatterElemLast =
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Elem>(gm, data, elemIdx); });
    const uint64_t scatterRowDirect = RunAndExpectTrace("MSCATTER", [&] {
        MSCATTER<Coalesce::Row, ScatterAtomicOp::None, ScatterOOB::Undefined, ScatterConflict::Default>(
            gm, data, rowIdx);
    });
    const uint64_t scatterElemDirect = RunAndExpectTrace("MSCATTER", [&] {
        MSCATTER<Coalesce::Elem, ScatterAtomicOp::None, ScatterOOB::Undefined, ScatterConflict::Default>(
            gm, data, elemIdx);
    });
    const uint64_t scatterRowAdd =
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Add>(gm, data, rowIdx); });
    const uint64_t scatterRowMax =
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Max>(gm, data, rowIdx); });
    const uint64_t scatterElemAdd =
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Elem, ScatterAtomicOp::Add>(gm, data, elemIdx); });
    const uint64_t scatterElemMin =
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Elem, ScatterAtomicOp::Min>(gm, data, elemIdx); });

    // Ascend950DT_9574 PMU reference cycles: Conflict::Default is ~10x/82x faster than Conflict::Last.
    EXPECT_GT(scatterRowLast, scatterRowDirect * 5u);
    EXPECT_GT(scatterElemLast, scatterElemDirect * 50u);
    ExpectWithinRel(scatterRowDirect, 347.61);
    ExpectWithinRel(scatterElemDirect, 324.85);
    ExpectWithinRel(scatterRowAdd, 433.85);
    ExpectWithinRel(scatterRowMax, 434.18);
    ExpectWithinRel(scatterElemAdd, 406.49);
    ExpectWithinRel(scatterElemMin, 406.61);

    // FP32 16x32 & FP16 8x64 Row direct/atomic + invalid atomic dtype rejection.
    Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1> data16x32(16, 32);
    Tile<TileType::Vec, int32_t, 1, 16, BLayout::RowMajor, -1, -1> rowIdx16(1, 16);
    ExpectWithinRel(
        RunAndExpectTrace(
            "MSCATTER",
            [&] {
                MSCATTER<Coalesce::Row, ScatterAtomicOp::None, ScatterOOB::Undefined, ScatterConflict::Default>(
                    gm, data16x32, rowIdx16);
            }),
        394.51);
    ExpectWithinRel(
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Add>(gm, data16x32, rowIdx16); }),
        499.59);

    alignas(512) half halfTableBuf[64 * 64]{};
    GlobalTensor<half, Shape<1, 1, 1, 64, 64>, Stride<4096, 4096, 4096, 64, 1>> gmHalf(halfTableBuf);
    Tile<TileType::Vec, half, 8, 64, BLayout::RowMajor, -1, -1> halfData(8, 64);
    ExpectWithinRel(
        RunAndExpectTrace(
            "MSCATTER",
            [&] {
                MSCATTER<Coalesce::Row, ScatterAtomicOp::None, ScatterOOB::Undefined, ScatterConflict::Default>(
                    gmHalf, halfData, rowIdx);
            }),
        384.38);
    ExpectWithinRel(
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Add>(gmHalf, halfData, rowIdx); }),
        667.99);
    // half supports Add, but not Max/Min; int8 supports no atomic op.
    EXPECT_EQ(
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Max>(gmHalf, halfData, rowIdx); }),
        0u);
    EXPECT_EQ(
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Min>(gmHalf, halfData, rowIdx); }),
        0u);
    alignas(512) int8_t i8TableBuf[64 * 64]{};
    GlobalTensor<int8_t, Shape<1, 1, 1, 64, 64>, Stride<4096, 4096, 4096, 64, 1>> gmI8(i8TableBuf);
    Tile<TileType::Vec, int8_t, 8, 64, BLayout::RowMajor, -1, -1> i8Data(8, 64);
    EXPECT_EQ(
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Add>(gmI8, i8Data, rowIdx); }),
        0u);

    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    EXPECT_EQ(RunAndExpectTrace("MGATHER", [&] { MGATHER(data, gm, rowIdx); }), 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::None);
    EXPECT_EQ(RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Elem>(gm, data, elemIdx); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Add>(gm, data, rowIdx); }), 0u);
}

TEST(A5GeneralizedFit, WarmPrefetchAndColumnTransfers)
{
    ResetA5Context(true);
    alignas(512) float ndBuf[64 * 64]{};
    alignas(512) int64_t nd64Buf[32 * 16]{};
    GlobalTensor<float, Shape<1, 1, 1, 64, 64>, Stride<4096, 4096, 4096, 64, 1>> gmNd(ndBuf);
    GlobalTensor<int64_t, Shape<1, 1, 1, 32, 16>, Stride<512, 512, 512, 16, 1>> gmNd64(nd64Buf);
    Tile<TileType::Vec, float, 64, 64, BLayout::RowMajor, -1, -1> ndTile(32, 64);
    Tile<TileType::Vec, int64_t, 32, 16, BLayout::RowMajor, -1, -1> ndTile64(32, 16);

    EXPECT_GT(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(ndTile, gmNd); }), 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::WarmSameAddressApproximate);
    EXPECT_GT(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(ndTile64, gmNd64); }), 0u);

    // Multi-chunk and strided TPREFETCH calibrated against Ascend950DT_9574 hardware PMU cycles.
    alignas(512) float chunkBuf[64 * 64]{};
    StaticVecTile<float, 1, 32> tinyTile;
    CheckPrefetch<1, 32, 1, 32>(chunkBuf, 14.04);
    CheckPrefetch<1, 32, 1, 64>(chunkBuf, 32.27);
    const uint64_t eightChunks = CheckPrefetch<1, 32, 1, 256>(chunkBuf, 128.58);
    EXPECT_GT((CheckPrefetch<1, 32, 1, 272>(chunkBuf, 132.29)), eightChunks);
    CheckPrefetch<2, 32, 2, 32>(chunkBuf, 15.51);
    CheckPrefetch<2, 32, 5, 48>(chunkBuf, 151.38);
    CheckPrefetch<16, 32, 32, 64>(chunkBuf, 117.82);
    CheckPrefetch<32, 32, 64, 64>(ndBuf, 163.82);
    ExpectWithinRel(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(ndTile, gmNd); }), 163.80);
    CheckPrefetch<16, 32, 16, 32, 64>(chunkBuf, 48.45);
    CheckPrefetch<16, 48, 16, 48, 64>(chunkBuf, 48.07);
    CheckPrefetch<16, 32, 8, 64>(chunkBuf, 27.14);
    ExpectWithinRel(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(ndTile64, gmNd64); }), 41.00);

    // Multi-batch 5D slice (s0 > 1) and unaligned GM pointer must be rejected.
    GlobalTensor<float, Shape<2, 1, 1, 1, 32>, Stride<32, 32, 32, 32, 1>> gmBatch2(chunkBuf);
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(tinyTile, gmBatch2); }), 0u);
    GlobalTensor<float, Shape<1, 1, 1, 64, 64>, Stride<4096, 4096, 4096, 64, 1>> gmUnaligned(ndBuf + 1);
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(ndTile, gmUnaligned); }), 0u);

    // TPREFETCH must validate assigned UB address alignment and capacity (exact fit vs overflow).
    Tile<TileType::Vec, float, 16, 16, BLayout::RowMajor, 16, 16> prefUbTile;
    GlobalTensor<float, Shape<1, 1, 1, 16, 16>, Stride<256, 256, 256, 16, 1>> gm16x16(chunkBuf);
    constexpr uint64_t kUbCap = 262144;
    constexpr uint64_t kTileBytes = 16u * 16u * sizeof(float);
    TASSIGN(prefUbTile, kUbCap - kTileBytes);
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(prefUbTile, gm16x16); }), 27u);
    TASSIGN(prefUbTile, kUbCap - kTileBytes + 32u);
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(prefUbTile, gm16x16); }), 0u);
    TASSIGN(prefUbTile, kUbCap - 32u);
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(prefUbTile, gm16x16); }), 0u);
    TASSIGN(prefUbTile, 16u);
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(prefUbTile, gm16x16); }), 0u);

    // DN warm load/store (float & int64).
    alignas(512) float dnBuf[32 * 32]{};
    GlobalTensor<float, Shape<1, 1, 1, 32, 32>, Stride<1024, 1024, 1024, 1, 32>, Layout::DN> gmDn(dnBuf);
    Tile<TileType::Vec, float, 32, 32, BLayout::ColMajor, -1, -1, SLayout::NoneBox> dnTile(32, 32);
    EXPECT_GT(RunAndExpectTrace("TLOAD", [&] { TLOAD(dnTile, gmDn); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TSTORE", [&] { TSTORE(gmDn, dnTile); }), 0u);

    alignas(512) int64_t dn64Buf[16 * 16]{};
    GlobalTensor<int64_t, Shape<1, 1, 1, 16, 16>, Stride<256, 256, 256, 1, 16>, Layout::DN> gmDn64(dn64Buf);
    Tile<TileType::Vec, int64_t, 16, 16, BLayout::ColMajor, -1, -1, SLayout::NoneBox> dnTile64(16, 16);
    EXPECT_GT(RunAndExpectTrace("TLOAD", [&] { TLOAD(dnTile64, gmDn64); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TSTORE", [&] { TSTORE(gmDn64, dnTile64); }), 0u);

    // NZ warm load/store (float).
    alignas(512) float nzBuf[4 * 2 * 16 * 8]{};
    GlobalTensor<float, Shape<1, 4, 2, 16, 8>, Stride<1024, 256, 128, 8, 1>, Layout::NZ> gmNz(nzBuf);
    Tile<TileType::Vec, float, 32, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512> nzTile(32, 32);
    EXPECT_GT(RunAndExpectTrace("TLOAD", [&] { TLOAD(nzTile, gmNz); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TSTORE", [&] { TSTORE(gmNz, nzTile); }), 0u);

    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH", [&] { TPREFETCH(ndTile, gmNd); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(dnTile, gmDn); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TSTORE", [&] { TSTORE(gmNz, nzTile); }), 0u);
}

TEST(A5GeneralizedFit, DebugPrintAndIsolatedFifoPipe)
{
    ResetA5Context(true);
    std::vector<float> buf(32, 0.0f);
    GlobalTensor<float, Shape<1, 1, 1, 4, 8>, Stride<32, 32, 32, 8, 1>> gmPrint(buf.data());
    Tile<TileType::Vec, float, 4, 8, BLayout::RowMajor, 4, 8> vtPrint;
    EXPECT_EQ(RunAndExpectTrace("TPRINT", [&] { TPRINT(gmPrint); }), 23000u + 350u * 4u + 5675u * 32u);
    EXPECT_EQ(RunAndExpectTrace("TPRINT", [&] { TPRINT(vtPrint); }), 23000u + 350u * 4u + 5675u * 32u);
    EXPECT_EQ(RunAndExpectTrace("TPRINT", [&] { TPRINT<PrintFormat::Width8_Precision2>(vtPrint); }), 0u);
    if constexpr (!std::is_same_v<bfloat16_t, half>) {
        Tile<TileType::Vec, bfloat16_t, 4, 16, BLayout::RowMajor, 4, 16> vtBf16;
        EXPECT_EQ(RunAndExpectTrace("TPRINT", [&] { TPRINT(vtBf16); }), 0u);
    }

    using PipeV2C = TPipe<0, Direction::DIR_V2C, 65536, 1, 1>;
    using PipeC2V = TPipe<1, Direction::DIR_C2V, 65536, 1, 1>;
    using VTile = Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1>;
    using VTile64 = Tile<TileType::Vec, int64_t, 16, 16, BLayout::RowMajor, -1, -1>;
    using GmPipe = GlobalTensor<float, Shape<1, 1, 1, 16, 64>, Stride<1024, 1024, 1024, 64, 1>>;
    alignas(512) float pipeBuf[16384]{};
    GmPipe gmPipe(pipeBuf);
    PipeV2C pv(pipeBuf, 0, 0);
    PipeC2V pc(pipeBuf, 0, 0);
    VTile vt(16, 64);
    VTile64 vt64(16, 16);
    pv.prod.setAllocateStatus(false);
    pv.prod.setRecordStatus(false);
    pc.cons.setWaitStatus(false);
    pc.cons.setFreeStatus(false);

    EXPECT_EQ(
        RunAndExpectTrace("TALLOC", [&] { TALLOC<PipeV2C, GmPipe, TileSplitAxis::TILE_NO_SPLIT>(pv, gmPipe); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TPUSH", [&] { TPUSH<PipeV2C, VTile, TileSplitAxis::TILE_NO_SPLIT>(pv, vt); }), 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::WarmSameAddressApproximate);
    EXPECT_GT(RunAndExpectTrace("TPUSH", [&] { TPUSH<PipeV2C, VTile64, TileSplitAxis::TILE_NO_SPLIT>(pv, vt64); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TPOP", [&] { TPOP<PipeC2V, VTile, TileSplitAxis::TILE_LEFT_RIGHT>(pc, vt); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace("TFREE", [&] { TFREE<PipeC2V, GmPipe, TileSplitAxis::TILE_NO_SPLIT>(pc, gmPipe); }), 0u);

    // Depth-2 FIFO must advance producer/consumer tileIndex across isolated calls and preserve credit state on sync
    // resume.
    using PipeV2C2 = TPipe<2, Direction::DIR_V2C, 65536, 2, 1>;
    using PipeC2V2 = TPipe<3, Direction::DIR_C2V, 65536, 2, 1>;
    alignas(512) float pipeBuf2[32768]{};
    PipeV2C2 pv2(pipeBuf2, 0, 0);
    PipeC2V2 pc2(pipeBuf2, 0, 0);
    pv2.prod.setAllocateStatus(false);
    pv2.prod.setRecordStatus(false);
    pc2.cons.setWaitStatus(false);
    pc2.cons.setFreeStatus(false);
    EXPECT_EQ(pv2.prod.tileIndex, 0);
    EXPECT_FALSE(PipeV2C2::shouldWaitFree(pv2.prod.tileIndex));
    EXPECT_GT(RunAndExpectTrace("TPUSH", [&] { TPUSH<PipeV2C2, VTile, TileSplitAxis::TILE_NO_SPLIT>(pv2, vt); }), 0u);
    EXPECT_EQ(pv2.prod.tileIndex, 1);
    EXPECT_FALSE(PipeV2C2::shouldWaitFree(pv2.prod.tileIndex));
    EXPECT_GT(RunAndExpectTrace("TPUSH", [&] { TPUSH<PipeV2C2, VTile, TileSplitAxis::TILE_NO_SPLIT>(pv2, vt); }), 0u);
    EXPECT_EQ(pv2.prod.tileIndex, 2);
    EXPECT_TRUE(PipeV2C2::shouldWaitFree(pv2.prod.tileIndex));
    pv2.prod.setAllocateStatus(true);
    pv2.prod.setRecordStatus(true);
    TPUSH<PipeV2C2, VTile, TileSplitAxis::TILE_NO_SPLIT>(pv2, vt);
    EXPECT_EQ(pv2.prod.tileIndex, 3);

    EXPECT_EQ(pc2.cons.tileIndex, 0);
    EXPECT_GT(RunAndExpectTrace("TPOP", [&] { TPOP<PipeC2V2, VTile, TileSplitAxis::TILE_NO_SPLIT>(pc2, vt); }), 0u);
    EXPECT_EQ(pc2.cons.tileIndex, 1);
    EXPECT_GT(RunAndExpectTrace("TPOP", [&] { TPOP<PipeC2V2, VTile, TileSplitAxis::TILE_NO_SPLIT>(pc2, vt); }), 0u);
    EXPECT_EQ(pc2.cons.tileIndex, 2);
    pc2.cons.setWaitStatus(true);
    pc2.cons.setFreeStatus(true);
    TPOP<PipeC2V2, VTile, TileSplitAxis::TILE_NO_SPLIT>(pc2, vt);
    EXPECT_EQ(pc2.cons.tileIndex, 3);

    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    EXPECT_EQ(RunAndExpectTrace("TPUSH", [&] { TPUSH<PipeV2C, VTile, TileSplitAxis::TILE_NO_SPLIT>(pv, vt); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TPOP", [&] { TPOP<PipeC2V, VTile, TileSplitAxis::TILE_NO_SPLIT>(pc, vt); }), 0u);
}

#if !defined(PTO_COMM_NOT_SUPPORTED)
TEST(A5GeneralizedFit, AsyncSdmaPrefetchReusedSession)
{
    ResetA5Context(true);
    alignas(512) float buf[256]{};
    GlobalTensor<float, Shape<1, 1, 1, 1, 256>, Stride<256, 256, 256, 256, 1>> gm(buf);
    PrefetchAsyncContext ownedCtx{};
    ownedCtx.session.valid = true;
    ownedCtx.session.engine = comm::DmaEngine::SDMA;
    ownedCtx.session.cfg.sdma.queueNum = 1;
    ownedCtx.session.rt.sdma.batchStagedDataSqeCount = 0;

    comm::AsyncEvent ownedEv{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { ownedEv = TPREFETCH_ASYNC(gm, ownedCtx); }), 7440u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::WarmSameAddressApproximate);
    EXPECT_TRUE(ownedEv.valid());
    EXPECT_TRUE(ownedEv.Test(ownedCtx.GetSession()));
    EXPECT_TRUE(ownedEv.Wait(ownedCtx.GetSession()));
    EXPECT_EQ(ownedCtx.session.rt.sdma.nextPostId, 1u);

    // Event-gated downstream control flow must execute without accessing hardware.
    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1> addDst(16, 64), addSrc(16, 64);
    bool ranAfterPrefetch = false;
    if (ownedEv.valid() && ownedEv.Wait(ownedCtx.GetSession())) {
        EXPECT_GT(RunAndExpectTrace("TADD", [&] { TADD(addDst, addSrc, addSrc); }), 0u);
        ranAfterPrefetch = true;
    }
    EXPECT_TRUE(ranAfterPrefetch);

    auto extSession = ownedCtx.session;
    extSession.rt.sdma.nextPostId = 0;
    PrefetchAsyncContext extCtx{};
    extCtx.externalSession = &extSession;
    comm::AsyncEvent extEv{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { extEv = TPREFETCH_ASYNC(gm, extCtx); }), 7800u);
    EXPECT_TRUE(extEv.valid());
    EXPECT_TRUE(extEv.Wait(extCtx.GetSession()));

    // Waiting on an invalid or unposted session must fail cleanly without dereferencing hardware.
    comm::AsyncSession invalidSession{};
    EXPECT_FALSE(extEv.Wait(invalidSession));
    PrefetchAsyncContext badCtx{};
    comm::AsyncEvent badEv{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { badEv = TPREFETCH_ASYNC(gm, badCtx); }), 0u);
    EXPECT_FALSE(badEv.valid());

    // Non-null postDoneBase with null or zeroed tmpBuf must stay on simulated completion (no device poll / crash).
    alignas(64) uint8_t postDoneBuf[256]{};
    alignas(256) uint8_t tmpScratchBuf[4096]{};
    PrefetchAsyncContext nonNullDoneNullTmpCtx{};
    nonNullDoneNullTmpCtx.session.valid = true;
    nonNullDoneNullTmpCtx.session.engine = comm::DmaEngine::SDMA;
    nonNullDoneNullTmpCtx.session.cfg.sdma.queueNum = 1;
    nonNullDoneNullTmpCtx.session.rt.sdma.postDoneBase = postDoneBuf;
    comm::AsyncEvent simEvNullTmp{};
    EXPECT_EQ(
        RunAndExpectTrace("TPREFETCH_ASYNC", [&] { simEvNullTmp = TPREFETCH_ASYNC(gm, nonNullDoneNullTmpCtx); }),
        7440u);
    EXPECT_TRUE(simEvNullTmp.valid());
    EXPECT_TRUE(simEvNullTmp.Test(nonNullDoneNullTmpCtx.GetSession()));
    EXPECT_TRUE(simEvNullTmp.Wait(nonNullDoneNullTmpCtx.GetSession()));

    PrefetchAsyncContext nonNullDoneWithTmpCtx = nonNullDoneNullTmpCtx;
    nonNullDoneWithTmpCtx.session.rt.sdma.nextPostId = 0;
    nonNullDoneWithTmpCtx.session.tmpBufAddr = tmpScratchBuf;
    nonNullDoneWithTmpCtx.session.tmpBufSize = sizeof(tmpScratchBuf);
    comm::AsyncEvent simEvWithTmp{};
    EXPECT_EQ(
        RunAndExpectTrace("TPREFETCH_ASYNC", [&] { simEvWithTmp = TPREFETCH_ASYNC(gm, nonNullDoneWithTmpCtx); }),
        7440u);
    EXPECT_TRUE(simEvWithTmp.valid());
    EXPECT_TRUE(simEvWithTmp.Test(nonNullDoneWithTmpCtx.GetSession()));
    EXPECT_TRUE(simEvWithTmp.Wait(nonNullDoneWithTmpCtx.GetSession()));

    // Unposted or invalid sessions with non-null postDoneBase and null tmpBuf must fail cleanly without crashing.
    comm::AsyncSession unpostedSession = nonNullDoneNullTmpCtx.session;
    unpostedSession.rt.sdma.nextPostId = 0;
    EXPECT_FALSE(simEvNullTmp.Test(unpostedSession));
    EXPECT_FALSE(simEvNullTmp.Wait(unpostedSession));
    comm::AsyncSession invalidNonNullSession = nonNullDoneNullTmpCtx.session;
    invalidNonNullSession.valid = 0;
    EXPECT_FALSE(simEvNullTmp.Test(invalidNonNullSession));
    EXPECT_FALSE(simEvNullTmp.Wait(invalidNonNullSession));

    // Opting out of default-input pricing zeroes cycles while preserving simulated event control flow.
    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    comm::AsyncEvent unpricedEv{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { unpricedEv = TPREFETCH_ASYNC(gm, ownedCtx); }), 0u);
    EXPECT_TRUE(unpricedEv.valid());
    EXPECT_NE(unpricedEv.handle, ownedEv.handle);
    EXPECT_TRUE(unpricedEv.Wait(ownedCtx.GetSession()));
}
#endif

TEST(A5GeneralizedFit, ExtendedVfMxQuantAndHistogram)
{
    ResetA5Context(true);

    // 1. TQUANT MXFP8 (ND & DN) and MXFP4 (ND & DN) + negative fp32->fp4 check.
    Tile<TileType::Vec, half, 64, 128, BLayout::RowMajor, -1, -1> mxSrcNd(64, 128);
    Tile<TileType::Vec, float8_e4m3_t, 64, 128, BLayout::RowMajor, -1, -1> mxDstFp8Nd(64, 128);
    Tile<TileType::Vec, float4_e2m1x2_t, 64, 128, BLayout::RowMajor, -1, -1> mxDstFp4Nd(64, 128);
    Tile<TileType::Vec, uint8_t, 64, 32, BLayout::RowMajor, -1, -1> mxExpNd(64, 4);
    Tile<TileType::Vec, half, 64, 16, BLayout::RowMajor, -1, -1> mxStatNd(64, 4);
    EXPECT_GT(
        RunAndExpectTrace(
            "TQUANT",
            [&] { TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(mxDstFp8Nd, mxSrcNd, &mxExpNd, &mxStatNd, &mxStatNd); }),
        0u);
    EXPECT_GT(
        RunAndExpectTrace(
            "TQUANT", [&] { TQUANT<1, MxQuantAlg::NvMxFp4E2M1>(mxDstFp4Nd, mxSrcNd, &mxExpNd, &mxStatNd, &mxStatNd); }),
        0u);

    Tile<TileType::Vec, half, 64, 64, BLayout::RowMajor, -1, -1> mxSrcDn(64, 64);
    Tile<TileType::Vec, float8_e4m3_t, 64, 64, BLayout::RowMajor, -1, -1> mxDstFp8Dn(64, 64);
    Tile<TileType::Vec, float4_e2m1x2_t, 64, 64, BLayout::RowMajor, -1, -1> mxDstFp4Dn(64, 64);
    Tile<TileType::Vec, uint8_t, 2, 64, BLayout::RowMajor, -1, -1> mxExpDn(2, 64);
    Tile<TileType::Vec, half, 2, 64, BLayout::RowMajor, -1, -1> mxStatDn(2, 64);
    EXPECT_GT(
        RunAndExpectTrace(
            "TQUANT", [&] { TQUANT<0, MxQuantAlg::NvMxFp8E4M3>(mxDstFp8Dn, mxSrcDn, &mxExpDn, &mxStatDn, &mxStatDn); }),
        0u);
    EXPECT_GT(
        RunAndExpectTrace(
            "TQUANT",
            [&] { TQUANT<0, MxQuantAlg::OcpMxFp4E2M1>(mxDstFp4Dn, mxSrcDn, &mxExpDn, &mxStatDn, &mxStatDn); }),
        0u);

    Tile<TileType::Vec, float, 64, 128, BLayout::RowMajor, -1, -1> mxSrcF32(64, 128);
    Tile<TileType::Vec, float, 64, 8, BLayout::RowMajor, -1, -1> mxStatF32(64, 4);
    EXPECT_EQ(
        RunAndExpectTrace(
            "TQUANT",
            [&] { TQUANT<1, MxQuantAlg::OcpMxFp4E2M1>(mxDstFp4Nd, mxSrcF32, &mxExpNd, &mxStatF32, &mxStatF32); }),
        0u);

    // 2. THISTOGRAM multi-byte passes (uint16 BYTE_0/BYTE_1 and uint32 BYTE_0..BYTE_2) + bad filter rejection.
    Tile<TileType::Vec, uint32_t, 16, 256, BLayout::RowMajor, -1, -1> histDst(8, 256);
    Tile<TileType::Vec, uint16_t, 16, 512, BLayout::RowMajor, -1, -1> histU16(8, 512);
    Tile<TileType::Vec, uint8_t, 32, 1, BLayout::ColMajor> u16Filter;
    EXPECT_GT(RunAndExpectTrace("THISTOGRAM", [&] { THISTOGRAM<HistByte::BYTE_0>(histDst, histU16, u16Filter); }), 0u);
    EXPECT_GT(RunAndExpectTrace("THISTOGRAM", [&] { THISTOGRAM<HistByte::BYTE_1>(histDst, histU16, u16Filter); }), 0u);

    Tile<TileType::Vec, uint32_t, 16, 512, BLayout::RowMajor, -1, -1> histU32(8, 512);
    Tile<TileType::Vec, uint8_t, 3, 512, BLayout::RowMajor> u32FilterB0;
    Tile<TileType::Vec, uint8_t, 1, 512, BLayout::RowMajor> u32FilterB2;
    EXPECT_GT(
        RunAndExpectTrace("THISTOGRAM", [&] { THISTOGRAM<HistByte::BYTE_0>(histDst, histU32, u32FilterB0); }), 0u);
    EXPECT_GT(
        RunAndExpectTrace("THISTOGRAM", [&] { THISTOGRAM<HistByte::BYTE_2>(histDst, histU32, u32FilterB2); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace("THISTOGRAM", [&] { THISTOGRAM<HistByte::BYTE_2>(histDst, histU32, u32FilterB0); }), 0u);
}

TEST(A5GeneralizedFit, CompactImg2ColAutoAndManual)
{
    ResetA5Context(true);
    using CompactLeft = Tile<
        TileType::Left, half, 64, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, TileConfig::fractalABSize,
        PadValue::Null, CompactMode::Normal>;
    using CompactConv = ConvTile<TileType::Mat, half, 48 * 128, Layout::NC1HWC0, ConvTileShape<1, 8, 1, 48, 16>>;
    CompactLeft imgDst(48, 128);
    CompactConv imgSrc;
    imgSrc.SetFilterH(1);
    imgSrc.SetFilterW(1);
    imgSrc.SetStrideH(1);
    imgSrc.SetStrideW(1);
    imgSrc.SetDilationH(1);
    imgSrc.SetDilationW(1);
    imgSrc.SetTranspose(false);
    imgSrc.SetRepeatTime(1);
    imgSrc.SetDstStride(3);
    const uint64_t manualCyc = RunAndExpectTrace(
        "TIMG2COL", [&] { TIMG2COL<CompactLeft, CompactConv, SetFmatrixMode::FMATRIX_A_MANUAL>(imgDst, imgSrc); });
    const uint64_t autoCyc = RunAndExpectTrace(
        "TIMG2COL", [&] { TIMG2COL<CompactLeft, CompactConv, SetFmatrixMode::FMATRIX_B_AUTO>(imgDst, imgSrc); });
    EXPECT_GT(manualCyc, 0u);
    EXPECT_GT(autoCyc, manualCyc);
}

TEST(A5GeneralizedFit, SyncAllHardAndSoftScaling)
{
    ResetA5Context(true);
    alignas(512) int32_t wsBuf[64]{};
    GlobalTensor<int32_t, Shape<1, 1, 1, 1, 64>, Stride<64, 64, 64, 64, 1>> gmWs(wsBuf);

    struct SyncCase {
        uint32_t cores;
        double hardAiv;
        double hardAic;
        double softAiv;
        double softAic;
    };
    constexpr SyncCase kCases[] = {
        {1, 125.55, 120.45, 1013.48, 992.38},
        {2, 224.23, 219.17, 1206.57, 1205.88},
        {4, 226.38, 224.24, 2448.93, 2330.13},
        {8, 233.90, 225.04, 5481.32, 4940.38},
    };
    for (const auto arch : {perf_sim::kAscend950Arch, perf_sim::kAscend950UrmaArch}) {
        ResetA5Context(true, arch);
        for (const auto& c : kCases) {
            perf_sim::GetCostModelCtx().block_dim = c.cores;
            ExpectWithinRel(RunAndExpectTrace("SYNCALL", [] { SYNCALL<SyncCoreType::AIVOnly>(); }), c.hardAiv, 0.05);
            ExpectWithinRel(RunAndExpectTrace("SYNCALL", [] { SYNCALL<SyncCoreType::AICOnly>(); }), c.hardAic, 0.05);
            ExpectWithinRel(
                RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Hard, SyncCoreType::AIVOnly>(gmWs); }),
                c.hardAiv, 0.05);
            ExpectWithinRel(
                RunAndExpectTrace(
                    "SYNCALL",
                    [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, static_cast<int32_t>(c.cores)); }),
                c.softAiv, 0.05);
            ExpectWithinRel(
                RunAndExpectTrace(
                    "SYNCALL",
                    [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AICOnly>(gmWs, static_cast<int32_t>(c.cores)); }),
                c.softAic, 0.05);
            // usedCores == 0 defaults to ctx.block_dim.
            ExpectWithinRel(
                RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs); }),
                c.softAiv, 0.05);
        }
    }

    // Negative cases: Mix, null workspace, unreachable participants (usedCores > block_dim), and > 8 extrapolation.
    ResetA5Context(true);
    perf_sim::GetCostModelCtx().block_dim = 4;
    // Valid subset barrier: 2 <= block_dim (4) and within measured 1..8 core domain.
    ExpectWithinRel(
        RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 2); }), 1206.57,
        0.05);
    // Unreachable participants: usedCores > block_dim would deadlock on hardware.
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 8); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 1000); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [] { SYNCALL<SyncCoreType::Mix>(); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::Mix>(gmWs, 4); }), 0u);
    GlobalTensor<int32_t, Shape<1, 1, 1, 1, 64>, Stride<64, 64, 64, 64, 1>> nullWs(nullptr);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(nullWs, 4); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, -1); }), 0u);

    // Beyond calibrated 1..8 core domain: reject > 8 cores while allowing a reachable subset <= 8.
    perf_sim::GetCostModelCtx().block_dim = 16;
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [] { SYNCALL<SyncCoreType::AIVOnly>(); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [] { SYNCALL<SyncCoreType::AICOnly>(); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 0); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 16); }), 0u);
    ExpectWithinRel(
        RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 4); }), 2448.93,
        0.05);

    perf_sim::GetCostModelCtx().block_dim = 0;
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [] { SYNCALL<SyncCoreType::AIVOnly>(); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 0); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 1); }), 0u);
}

TEST(A5GeneralizedFit, NdVecLoadAndStoreHardwareProfiles)
{
    ResetA5Context(true);
    alignas(512) float f32Buf[64 * 128]{};
    alignas(512) half f16Buf[64 * 128]{};
    alignas(512) int8_t i8Buf[64 * 256]{};
    alignas(512) int32_t i32Buf[64 * 64]{};
    alignas(512) uint32_t u32Buf[16 * 64]{};
    alignas(512) int64_t i64Buf[64 * 32]{};

    // 1. Dense ND TLOAD across shapes and dtypes (Ascend950DT_9574 PMU cycles).
    CheckNdLoad<float, 1, 8>(f32Buf, 14.01);
    CheckNdLoad<float, 1, 256>(f32Buf, 26.48);
    CheckNdLoad<float, 8, 32>(f32Buf, 26.07);
    CheckNdLoad<float, 16, 32>(f32Buf, 27.23);
    CheckNdLoad<float, 16, 64>(f32Buf, 40.96);
    CheckNdLoad<float, 32, 64>(f32Buf, 81.95);
    CheckNdLoad<float, 64, 64>(f32Buf, 163.82);
    CheckNdLoad<float, 64, 128>(f32Buf, 327.70);
    CheckNdLoad<half, 32, 64>(f16Buf, 41.00);
    CheckNdLoad<int8_t, 64, 256>(i8Buf, 163.84);
    CheckNdLoad<int64_t, 16, 16>(i64Buf, 27.34);
    CheckNdLoad<int64_t, 64, 32>(i64Buf, 163.79);

    // 2. Strided & unaligned ND TLOAD and TSTORE (Suite C2 hardware profiles).
    CheckNdStrided<16, 48, 48, 64>(f32Buf, 48.59, 206.22);
    CheckNdStrided<16, 64, 48, 64>(f32Buf, 47.39, 212.48);
    CheckNdStrided<32, 24, 24, 32>(f32Buf, 96.56, 205.73);
    CheckNdStrided<64, 16, 12, 16>(f32Buf, 191.18, 405.70);
    CheckNdStrided<64, 128, 100, 128>(f32Buf, 327.67, 286.94);
    CheckNdStrided<16, 16, 10, 16>(f32Buf, 170.30, 418.46);
    CheckNdStrided<16, 32, 20, 32>(f32Buf, 90.57, 221.21);
    CheckNdStrided<64, 16, 16, 128>(f32Buf, 81.98, 188.02);

    // 3. TLoadL2Hint & TStoreL2Hint (NormalPersistent vs NotAllocDrop / NotAllocClean).
    StaticVecTile<float, 16, 64> t16x64;
    NdGm<float, 16, 64> g16x64(f32Buf);
    StaticVecTile<float, 64, 64> t64x64;
    NdGm<float, 64, 64> g64x64(f32Buf);
    NdGm<float, 16, 16> g16x16(f32Buf);
    ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NormalPersistent>(t64x64, g64x64); }), 163.91);
    ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocDrop>(t16x64, g16x64); }), 305.82);
    ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocDrop>(t64x64, g64x64); }), 324.61);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocKeep>(t64x64, g64x64); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocClean>(t64x64, g64x64); }), 0u);

    ExpectWithinRel(RunAndExpectTrace("TSTORE", [&] { TSTORE<TStoreL2Hint::NotAllocClean>(g16x64, t16x64); }), 320.11);
    ExpectWithinRel(RunAndExpectTrace("TSTORE", [&] { TSTORE<TStoreL2Hint::NotAllocClean>(g64x64, t64x64); }), 337.38);
    // Dense streaming ND TSTORE (including int64).
    ExpectWithinRel(RunAndExpectTrace("TSTORE", [&] { TSTORE(g16x64, t16x64); }), 63.80);
    ExpectWithinRel(RunAndExpectTrace("TSTORE", [&] { TSTORE(g64x64, t64x64); }), 158.49);
    StaticVecTile<int64_t, 64, 32> tI64_64x32;
    NdGm<int64_t, 64, 32> gI64_64x32(i64Buf);
    ExpectWithinRel(RunAndExpectTrace("TSTORE", [&] { TSTORE(gI64_64x32, tI64_64x32); }), 158.49);

    // 4. TSTORE AtomicType::AtomicAdd (Suite D1 hardware profiles) + invalid dtype / combo rejection.
    ExpectWithinRel(RunNdAtomicAdd<float, 16, 16>(f32Buf), 80.61);
    ExpectWithinRel(RunNdAtomicAdd<float, 16, 64>(f32Buf), 74.11);
    ExpectWithinRel(RunNdAtomicAdd<float, 64, 64>(f32Buf), 159.00);
    ExpectWithinRel(RunNdAtomicAdd<half, 16, 64>(f16Buf), 90.60);
    ExpectWithinRel(RunNdAtomicAdd<int32_t, 16, 64>(i32Buf), 72.61);
    EXPECT_EQ((RunNdAtomicAdd<uint32_t, 16, 64>(u32Buf)), 0u);
    EXPECT_EQ((RunNdAtomicAdd<int64_t, 64, 32>(i64Buf)), 0u);
    EXPECT_EQ(
        RunAndExpectTrace(
            "TSTORE",
            [&] {
                TSTORE<TStoreL2Hint::NotAllocClean, decltype(t16x64), decltype(g16x64), AtomicType::AtomicAdd>(
                    g16x64, t16x64);
            }),
        0u);

    // 5. Strict negative boundaries: null/unaligned GM, shape mismatch, UB OOB, strided L2-bypass/atomic, opt-out.
    GlobalTensor<float, Shape<1, 1, 1, 16, 64>, Stride<1024, 1024, 1024, 64, 1>> nullGm(nullptr);
    GlobalTensor<float, Shape<1, 1, 1, 16, 64>, Stride<1024, 1024, 1024, 64, 1>> unalignedGm(f32Buf + 1);
    GlobalTensor<float, Shape<1, 1, 1, 16, 64>, Stride<2048, 2048, 2048, 128, 1>> stridedGm(f32Buf);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(t16x64, nullGm); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(t16x64, unalignedGm); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(t16x64, g64x64); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocDrop>(t16x64, stridedGm); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TSTORE", [&] { TSTORE<TStoreL2Hint::NotAllocClean>(stridedGm, t16x64); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace(
            "TSTORE", [&] { TSTORE<decltype(t16x64), decltype(stridedGm), AtomicType::AtomicAdd>(stridedGm, t16x64); }),
        0u);

    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, 16, 64> oobTile;
    TASSIGN(oobTile, 262144 - 32);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(oobTile, g16x64); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TSTORE", [&] { TSTORE(g16x64, oobTile); }), 0u);

    // 6. Static 16x16 tiles must bypass the dynamic-only provisional path and match the ND model.
    Tile<TileType::Vec, float, 16, 16, BLayout::RowMajor, 16, 16> staticF32_16x16;
    TASSIGN(staticF32_16x16, 0);
    Tile<TileType::Vec, float, 32, 16, BLayout::RowMajor, -1, -1> refF32_32x16(16, 16);
    TASSIGN(refF32_32x16, 0);
    const uint64_t staticLoad16x16 = RunAndExpectTrace("TLOAD", [&] { TLOAD(staticF32_16x16, g16x16); });
    const uint64_t refLoad16x16 = RunAndExpectTrace("TLOAD", [&] { TLOAD(refF32_32x16, g16x16); });
    EXPECT_EQ(staticLoad16x16, refLoad16x16);
    ExpectWithinRel(staticLoad16x16, 26.33);
    const uint64_t staticDrop16x16 =
        RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocDrop>(staticF32_16x16, g16x16); });
    const uint64_t refDrop16x16 =
        RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocDrop>(refF32_32x16, g16x16); });
    EXPECT_EQ(staticDrop16x16, refDrop16x16);
    EXPECT_EQ(staticDrop16x16, 302u);
    TASSIGN(staticF32_16x16, 32);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(staticF32_16x16, g16x16); }), 27u);
    GlobalTensor<float, Shape<1, 1, 1, 16, 16>, Stride<1024, 1024, 1024, 64, 1>> g16x16s64(f32Buf);
    ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD(staticF32_16x16, g16x16s64); }), 49.07);

    Tile<TileType::Vec, half, 16, 16, BLayout::RowMajor, 16, 16> staticF16_16x16;
    GlobalTensor<half, Shape<1, 1, 1, 16, 16>, Stride<256, 256, 256, 16, 1>> gF16_16x16(f16Buf);
    ExpectWithinRel(RunAndExpectTrace("TLOAD", [&] { TLOAD(staticF16_16x16, gF16_16x16); }), 14.06);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD<TLoadL2Hint::NotAllocDrop>(staticF16_16x16, gF16_16x16); }), 301u);

    // Dynamic ColMajor 16x16 DN tile must route to the column model rather than the ND provisional path.
    GlobalTensor<float, Shape<1, 1, 1, 16, 16>, Stride<256, 256, 256, 1, 16>, Layout::DN> gDn16x16(f32Buf);
    Tile<TileType::Vec, float, 16, 16, BLayout::ColMajor, -1, -1, SLayout::NoneBox> dn16x16(16, 16);
    EXPECT_GT(RunAndExpectTrace("TLOAD", [&] { TLOAD(dn16x16, gDn16x16); }), 0u);
    TASSIGN(dn16x16, 262144 - 32);
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(dn16x16, gDn16x16); }), 0u);

    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    EXPECT_EQ(RunAndExpectTrace("TLOAD", [&] { TLOAD(t16x64, g16x64); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TSTORE", [&] { TSTORE(g16x64, t16x64); }), 0u);
}
