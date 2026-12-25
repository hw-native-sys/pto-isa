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
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include <pto/pto-inst.hpp>

namespace {

using namespace pto;
using pto::mocker::lightweight::DefaultInputProfile;

void ResetA2A3Context(bool assumeDefault = true)
{
    auto& ctx = perf_sim::GetCostModelCtx();
    ctx = {};
    ctx.npu_arch = 2201;
    ctx.assume_default_inputs = assumeDefault;
    mocker::ResetTrace();
}

template <typename Fn>
uint64_t RunAndExpectTrace(const char* expectedOpcode, Fn&& fn)
{
    const size_t before = mocker::GetTrace().executed_pto.size();
    fn();
    const auto& tr = mocker::GetTrace().executed_pto;
    EXPECT_EQ(tr.size(), before + 1u);
    EXPECT_EQ(tr.back().name, expectedOpcode);
    return mocker::GetLastPtoInstrCycles();
}

TEST(A2A3GeneralizedFit, QuantConfigAndRowQuant)
{
    ResetA2A3Context();
    EXPECT_EQ(RunAndExpectTrace("SET_QUANT_SCALAR", [] { SET_QUANT_SCALAR<half>(2.5f); }), 2u);
    EXPECT_EQ(mocker::GetTrace().executed_pto.back().cce_calls.size(), 1u);
    EXPECT_EQ(RunAndExpectTrace("SET_QUANT_SCALAR", [] { SET_QUANT_SCALAR<int8_t>(0.25f); }), 2u);
    EXPECT_EQ(RunAndExpectTrace("SET_QUANT_SCALAR", [] { SET_QUANT_SCALAR<half>(-1.0f); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace("SET_QUANT_SCALAR", [] { SET_QUANT_SCALAR<half>(std::numeric_limits<float>::quiet_NaN()); }),
        0u);
    EXPECT_EQ(RunAndExpectTrace("SET_QUANT_SCALAR", [] { SET_QUANT_SCALAR<float>(1.0f); }), 0u);

    Tile<TileType::Scaling, uint64_t, 1, 64, BLayout::RowMajor> fp64;
    TASSIGN(fp64, 1024);
    EXPECT_EQ(RunAndExpectTrace("SET_QUANT_VECTOR", [&] { SET_QUANT_VECTOR(fp64); }), 1u);
    EXPECT_EQ(mocker::GetTrace().executed_pto.back().cce_calls.size(), 1u);
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 64> badVec;
    EXPECT_EQ(RunAndExpectTrace("SET_QUANT_VECTOR", [&] { SET_QUANT_VECTOR(badVec); }), 0u);

    // 4-arg TQUANT (internal scratch) for small and wide shapes.
    Tile<TileType::Vec, float, 8, 32, BLayout::RowMajor, -1, -1> srcSmall(8, 32);
    Tile<TileType::Vec, int8_t, 8, 32, BLayout::RowMajor, -1, -1> dstSmall(8, 32);
    Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1> scaleSmall(8, 1);
    const uint64_t symSmall =
        RunAndExpectTrace("TQUANT", [&] { TQUANT<QuantType::INT8_SYM>(dstSmall, srcSmall, scaleSmall); });
    EXPECT_GT(symSmall, 0u);
    EXPECT_GT(mocker::GetTrace().executed_pto.back().cce_calls.size(), 0u);

    Tile<TileType::Vec, float, 16, 192, BLayout::RowMajor, -1, -1> srcWide(16, 192);
    Tile<TileType::Vec, int8_t, 16, 192, BLayout::RowMajor, -1, -1> dstWide(16, 192);
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1> scaleWide(16, 1);
    const uint64_t symWide =
        RunAndExpectTrace("TQUANT", [&] { TQUANT<QuantType::INT8_SYM>(dstWide, srcWide, scaleWide); });
    EXPECT_GT(symWide, symSmall);

    // 5-arg TQUANT (explicit tmp) symmetric + asymmetric + undersized tmp rejection.
    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1> src16(16, 64);
    Tile<TileType::Vec, uint8_t, 16, 64, BLayout::RowMajor, -1, -1> dstAsym(16, 64);
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1> scale16(16, 1);
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1> offset16(16, 1);
    Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1> goodTmp(1, 4096);
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, -1, -1> tinyTmp(1, 64);
    const uint64_t asymCyc =
        RunAndExpectTrace("TQUANT", [&] { TQUANT<QuantType::INT8_ASYM>(dstAsym, src16, scale16, goodTmp, &offset16); });
    EXPECT_GT(asymCyc, 0u);
    EXPECT_EQ(
        RunAndExpectTrace("TQUANT", [&] { TQUANT<QuantType::INT8_ASYM>(dstAsym, src16, scale16, tinyTmp, &offset16); }),
        0u);

    // MX TQUANT overload compiles cleanly and returns 0 on A2/A3.
    Tile<TileType::Vec, int8_t, 16, 64, BLayout::RowMajor, -1, -1> dstMx(16, 64);
    Tile<TileType::Vec, uint8_t, 16, 32, BLayout::RowMajor, -1, -1> expMx(16, 2);
    Tile<TileType::Vec, float, 16, 8, BLayout::RowMajor, -1, -1> maxMx(16, 2);
    Tile<TileType::Vec, float, 16, 8, BLayout::RowMajor, -1, -1> scMx(16, 2);
    EXPECT_EQ(
        RunAndExpectTrace("TQUANT", [&] { TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(dstMx, src16, &expMx, &maxMx, &scMx); }),
        0u);
}

TEST(A2A3GeneralizedFit, ImageConfigAndImg2Col)
{
    ResetA2A3Context();
    using Img = ConvTile<TileType::Mat, half, 32768, Layout::NC1HWC0, ConvTileShape<1, 1, 16, 16>>;
    using LeftRow = Tile<TileType::Left, half, 64, 32, BLayout::RowMajor, 64, 32, SLayout::RowMajor>;
    using LeftCol = Tile<TileType::Left, half, 64, 32, BLayout::ColMajor, 64, 32, SLayout::RowMajor>;
    Img img;
    LeftRow dstRow;
    LeftCol dstCol;

    EXPECT_EQ(RunAndExpectTrace("SETFMATRIX", [&] { SETFMATRIX<Img, SetFmatrixMode::FMATRIX_A_MANUAL>(img); }), 1u);
    EXPECT_EQ(mocker::GetTrace().executed_pto.back().cce_calls.size(), 1u);
    EXPECT_EQ(RunAndExpectTrace("SETFMATRIX", [&] { SETFMATRIX<Img, SetFmatrixMode::FMATRIX_A_AUTO>(img); }), 0u);

    EXPECT_EQ(
        RunAndExpectTrace("SET_IMG2COL_RPT", [&] { SET_IMG2COL_RPT<Img, SetFmatrixMode::FMATRIX_A_MANUAL>(img); }), 1u);
    EXPECT_EQ(mocker::GetTrace().executed_pto.back().cce_calls.size(), 1u);
    EXPECT_EQ(
        RunAndExpectTrace("SET_IMG2COL_RPT", [&] { SET_IMG2COL_RPT<Img, SetFmatrixMode::FMATRIX_A_AUTO>(img); }), 0u);

    EXPECT_EQ(
        RunAndExpectTrace(
            "SET_IMG2COL_PADDING", [&] { SET_IMG2COL_PADDING<Img, SetFmatrixMode::FMATRIX_A_MANUAL>(img); }),
        1u);
    EXPECT_EQ(
        RunAndExpectTrace(
            "SET_IMG2COL_PADDING", [&] { SET_IMG2COL_PADDING<Img, SetFmatrixMode::FMATRIX_A_AUTO>(img); }),
        0u);

    EXPECT_GT(
        RunAndExpectTrace(
            "TIMG2COL", [&] { TIMG2COL<LeftRow, Img, SetFmatrixMode::FMATRIX_A_MANUAL>(dstRow, img, 0, 0); }),
        0u);
    EXPECT_EQ(
        RunAndExpectTrace(
            "TIMG2COL", [&] { TIMG2COL<LeftCol, Img, SetFmatrixMode::FMATRIX_A_MANUAL>(dstCol, img, 0, 0); }),
        0u);
}

TEST(A2A3GeneralizedFit, SyncAllAndTableTransfer)
{
    ResetA2A3Context(true);
    std::vector<int32_t> ws(64, 0);
    GlobalTensor<int32_t, Shape<1, 1, 1, 1, 64>, Stride<64, 64, 64, 64, 1>> gmWs(ws.data());

    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [] { SYNCALL(); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 1); }), 686u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AICOnly>(gmWs, 1); }), 686u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 4); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::Mix>(gmWs, 1); }), 0u);

    alignas(512) std::vector<float> table(64 * 64, 0.0f);
    GlobalTensor<float, Shape<1, 1, 1, 64, 64>, Stride<4096, 4096, 4096, 64, 1>> gm(table.data());
    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1> data(16, 64);
    Tile<TileType::Vec, int32_t, 1, 16, BLayout::RowMajor, -1, -1> rowIdx(1, 16);
    Tile<TileType::Vec, int32_t, 16, 64, BLayout::RowMajor, -1, -1> elemIdx(16, 64);

    EXPECT_GT(RunAndExpectTrace("MGATHER", [&] { MGATHER(data, gm, rowIdx); }), 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::IdentityBlocks);
    EXPECT_GT(RunAndExpectTrace("MGATHER", [&] { MGATHER<Coalesce::Elem>(data, gm, elemIdx); }), 0u);
    EXPECT_GT(RunAndExpectTrace("MGATHER", [&] { MGATHER<Coalesce::Row, GatherOOB::Zero>(data, gm, rowIdx); }), 0u);

    EXPECT_GT(RunAndExpectTrace("MSCATTER", [&] { MSCATTER(gm, data, rowIdx); }), 0u);
    EXPECT_GT(RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Elem>(gm, data, elemIdx); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Row, ScatterAtomicOp::Add>(gm, data, rowIdx); }), 0u);

    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    EXPECT_EQ(RunAndExpectTrace("MGATHER", [&] { MGATHER(data, gm, rowIdx); }), 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::None);
    EXPECT_EQ(RunAndExpectTrace("MSCATTER", [&] { MSCATTER<Coalesce::Elem>(gm, data, elemIdx); }), 0u);

    // On A5 architecture, SYNCALL and MGATHER/MSCATTER route to A5 models (not A2/A3) and respect opt-out.
    perf_sim::GetCostModelCtx().npu_arch = perf_sim::kAscend950Arch;
    perf_sim::GetCostModelCtx().assume_default_inputs = true;
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::AIVOnly>(gmWs, 1); }), 1014u);
    EXPECT_EQ(RunAndExpectTrace("SYNCALL", [&] { SYNCALL<SyncAllMode::Soft, SyncCoreType::Mix>(gmWs, 1); }), 0u);
    EXPECT_GT(RunAndExpectTrace("MGATHER", [&] { MGATHER(data, gm, rowIdx); }), 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::IdentityBlocks);
    EXPECT_GT(RunAndExpectTrace("MSCATTER", [&] { MSCATTER(gm, data, rowIdx); }), 0u);
    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    EXPECT_EQ(RunAndExpectTrace("MGATHER", [&] { MGATHER(data, gm, rowIdx); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("MSCATTER", [&] { MSCATTER(gm, data, rowIdx); }), 0u);
}

TEST(A2A3GeneralizedFit, DebugPrintFifoSequenceAndNativeCceApis)
{
    ResetA2A3Context(true);
    std::vector<float> buf(32, 0.0f);
    GlobalTensor<float, Shape<1, 1, 1, 4, 8>, Stride<32, 32, 32, 8, 1>> gmPrint(buf.data());
    Tile<TileType::Vec, float, 4, 8, BLayout::RowMajor, 4, 8> vtPrint;
    EXPECT_EQ(RunAndExpectTrace("TPRINT", [&] { TPRINT(gmPrint); }), 12100u + 2780u * 32u);
    EXPECT_EQ(RunAndExpectTrace("TPRINT", [&] { TPRINT(vtPrint); }), 12100u + 2780u * 32u);
    EXPECT_EQ(RunAndExpectTrace("TPRINT", [&] { TPRINT<PrintFormat::Width8_Precision2>(vtPrint); }), 0u);

    // Wait-free TALLOC/TFREE and isolated TPUSH/TPOP.
    using PipeV2C = TPipe<0, Direction::DIR_V2C, 65536, 1, 1>;
    using PipeC2V = TPipe<1, Direction::DIR_C2V, 65536, 1, 1>;
    using VTile = Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1>;
    using GmPipe = GlobalTensor<float, Shape<1, 1, 1, 16, 64>, Stride<1024, 1024, 1024, 64, 1>>;
    alignas(512) std::vector<float> pipeBuf(16384, 0.0f);
    GmPipe gmPipe(pipeBuf.data());
    PipeV2C pv(pipeBuf.data(), 0, 0);
    PipeC2V pc(pipeBuf.data(), 0, 0);
    VTile vt(16, 64);
    pv.prod.setAllocateStatus(false);
    pv.prod.setRecordStatus(false);
    pc.cons.setWaitStatus(false);
    pc.cons.setFreeStatus(false);

    EXPECT_EQ(
        RunAndExpectTrace("TALLOC", [&] { TALLOC<PipeV2C, GmPipe, TileSplitAxis::TILE_NO_SPLIT>(pv, gmPipe); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TPUSH", [&] { TPUSH<PipeV2C, VTile, TileSplitAxis::TILE_NO_SPLIT>(pv, vt); }), 0u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::WarmSameAddressApproximate);
    EXPECT_GT(RunAndExpectTrace("TPOP", [&] { TPOP<PipeC2V, VTile, TileSplitAxis::TILE_NO_SPLIT>(pc, vt); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TFREE", [&] { TFREE<PipeC2V>(pc); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace("TFREE", [&] { TFREE<PipeC2V, GmPipe, TileSplitAxis::TILE_NO_SPLIT>(pc, gmPipe); }), 0u);

    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    EXPECT_EQ(RunAndExpectTrace("TPUSH", [&] { TPUSH<PipeV2C, VTile, TileSplitAxis::TILE_NO_SPLIT>(pv, vt); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TPOP", [&] { TPOP<PipeC2V, VTile, TileSplitAxis::TILE_NO_SPLIT>(pc, vt); }), 0u);
    perf_sim::GetCostModelCtx().assume_default_inputs = true;

    // TCI scalar + vector & 4-arg TCOLARGMAX/TCOLARGMIN.
    Tile<TileType::Vec, int32_t, 1, 128, BLayout::RowMajor, -1, -1> ci(1, 128);
    Tile<TileType::Vec, float, 1, 512, BLayout::RowMajor, -1, -1> ciTmp(1, 512);
    EXPECT_EQ(RunAndExpectTrace("TCI", [&] { TCI<decltype(ci), int32_t, 0>(ci, 0); }), 262u);
    EXPECT_EQ(RunAndExpectTrace("TCI", [&] { TCI<decltype(ci), decltype(ciTmp), int32_t, 0>(ci, 0, ciTmp); }), 169u);

    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1> redSrc(16, 64), redTmp(16, 64);
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, -1, -1> redVal(1, 64);
    Tile<TileType::Vec, int32_t, 1, 64, BLayout::RowMajor, -1, -1> redIdx(1, 64);
    EXPECT_GT(RunAndExpectTrace("TCOLARGMAX", [&] { TCOLARGMAX(redVal, redIdx, redSrc, redTmp); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TCOLARGMIN", [&] { TCOLARGMIN(redVal, redIdx, redSrc, redTmp); }), 0u);

    // Native CCE-backed A2/A3 APIs previously unprobed.
    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1> s0(16, 64), s1(16, 64);
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1> concatDst(16, 128);
    EXPECT_GT(RunAndExpectTrace("TCONCAT", [&] { TCONCAT(concatDst, s0, s1); }), 0u);
    Tile<TileType::Vec, half, 16, 16, BLayout::RowMajor, -1, -1> gbDst(16, 16), gbSrc(16, 16);
    Tile<TileType::Vec, uint32_t, 16, 8, BLayout::RowMajor, -1, -1> gbOff(16, 8);
    EXPECT_GT(RunAndExpectTrace("TGATHERB", [&] { TGATHERB(gbDst, gbSrc, gbOff); }), 0u);
    Tile<TileType::Vec, float, 17, 72, BLayout::RowMajor, -1, -1> insDst(17, 72);
    EXPECT_GT(RunAndExpectTrace("TINSERT", [&] { TINSERT(insDst, s0, 1, 8); }), 0u);

    Tile<TileType::Acc, int32_t, 64, 64, BLayout::ColMajor, 64, 64, SLayout::RowMajor> acc64;
    Tile<TileType::Mat, half, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor> mat32;
    Tile<TileType::Mat, half, 64, 64, BLayout::ColMajor, 64, 64, SLayout::RowMajor> mat64;
    Tile<TileType::Acc, int32_t, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor> acc32;
    Tile<TileType::Scaling, uint64_t, 1, 32, BLayout::RowMajor> fp32;
    TASSIGN(fp32, 128);
    EXPECT_GT(RunAndExpectTrace("TEXTRACT", [&] { TEXTRACT_FP(mat32, acc64, fp32, 0, 0); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TINSERT", [&] { TINSERT_FP(mat64, acc32, fp32, 0, 0); }), 0u);

    Tile<TileType::Left, half, 32, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor> matA(32, 64);
    Tile<TileType::Right, half, 64, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor> matB(64, 32);
    Tile<TileType::Acc, float, 32, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor> matC(32, 32);
    Tile<TileType::Left, half, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor> vecA(1, 64);
    Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor> vecC(1, 32);
    Tile<TileType::Bias, float, 1, 32> bias;
    EXPECT_GT(RunAndExpectTrace("TMATMUL_BIAS", [&] { TMATMUL_BIAS(matC, matA, matB, bias); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TGEMV", [&] { TGEMV(vecC, vecA, matB); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TGEMV_ACC", [&] { TGEMV_ACC(vecC, vecC, vecA, matB); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TGEMV_BIAS", [&] { TGEMV_BIAS(vecC, vecA, matB, bias); }), 0u);
}

TEST(A2A3GeneralizedFit, A5OnlyAndNonLegacyRejectedOnA2A3)
{
    ResetA2A3Context();
    // Prime last cycles to non-zero to prove unsupported ops reset cycles to 0.
    EXPECT_EQ(RunAndExpectTrace("SET_QUANT_SCALAR", [] { SET_QUANT_SCALAR<half>(1.0f); }), 2u);

    Tile<TileType::Vec, uint32_t, 16, 32, BLayout::RowMajor, -1, -1> rnd(16, 32);
    TRandomKey key{1, 2};
    TRandomCounter cnt{0, 0};
    EXPECT_EQ(RunAndExpectTrace("TRANDOM", [&] { TRANDOM<10>(rnd, key, cnt); }), 0u);

    Tile<TileType::Vec, uint32_t, 1, 256, BLayout::RowMajor, -1, -1> hdst(1, 256);
    Tile<TileType::Vec, uint32_t, 4, 64, BLayout::RowMajor, -1, -1> hsrc(4, 64), hidx(4, 64);
    EXPECT_EQ(RunAndExpectTrace("THISTOGRAM", [&] { THISTOGRAM<HistByte::BYTE_0>(hdst, hsrc, hidx); }), 0u);

    Tile<TileType::Left, float8_e4m3_t, 32, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor> fp8A(32, 64);
    Tile<TileType::Right, float8_e4m3_t, 64, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor> fp8B(64, 32);
    Tile<TileType::Left, uint8_t, 32, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, TileConfig::fractalMxSize> mxSA(
        32, 2);
    Tile<TileType::Right, uint8_t, 32, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, TileConfig::fractalMxSize>
        mxSB(2, 32);
    Tile<TileType::Acc, float, 32, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor> accC(32, 32);
    Tile<TileType::Bias, float, 1, 32> bias;
    EXPECT_EQ(RunAndExpectTrace("TMATMUL_MX", [&] { TMATMUL_MX(accC, fp8A, mxSA, fp8B, mxSB); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TGEMV_MX", [&] { TGEMV_MX(accC, fp8A, mxSA, fp8B, mxSB); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TMATMUL_ACC", [&] { TMATMUL_ACC(accC, accC, fp8A, fp8B); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TMATMUL_BIAS", [&] { TMATMUL_BIAS(accC, fp8A, fp8B, bias); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TGEMV", [&] { TGEMV(accC, fp8A, fp8B); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TGEMV_ACC", [&] { TGEMV_ACC(accC, accC, fp8A, fp8B); }), 0u);
    EXPECT_EQ(RunAndExpectTrace("TGEMV_BIAS", [&] { TGEMV_BIAS(accC, fp8A, fp8B, bias); }), 0u);
}

#if !defined(PTO_COMM_NOT_SUPPORTED) && !defined(__CPU_SIM)
TEST(A2A3GeneralizedFit, PrefetchAsyncSdmaIssue)
{
    ResetA2A3Context(true);
    alignas(512) float buf[256]{};
    GlobalTensor<float, Shape<1, 1, 1, 1, -1>, Stride<256, 256, 256, 256, 1>> gm(buf, Shape<1, 1, 1, 1, -1>(256));
    PrefetchAsyncContext pctx;
    pctx.session.valid = true;
    pctx.session.engine = comm::DmaEngine::SDMA;
    pctx.session.cfg.sdma.queueNum = 1;
    pctx.session.rt.sdma.batchStagedDataSqeCount = 0;
    comm::AsyncEvent ev{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { ev = TPREFETCH_ASYNC(gm, pctx); }), 4273u);
    EXPECT_EQ(perf_sim::GetCostModelCtx().last_assumed_input_profile, DefaultInputProfile::WarmSameAddressApproximate);
    EXPECT_TRUE(ev.valid());
    EXPECT_TRUE(ev.Test(pctx.GetSession()));
    EXPECT_TRUE(ev.Wait(pctx.GetSession()));

    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1> addDst(16, 64), addSrc(16, 64);
    bool ranAfterPrefetch = false;
    if (ev.valid() && ev.Wait(pctx.GetSession())) {
        EXPECT_GT(RunAndExpectTrace("TADD", [&] { TADD(addDst, addSrc, addSrc); }), 0u);
        ranAfterPrefetch = true;
    }
    EXPECT_TRUE(ranAfterPrefetch);

    PrefetchAsyncContext invalidCtx{};
    comm::AsyncEvent invalidEv{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { invalidEv = TPREFETCH_ASYNC(gm, invalidCtx); }), 0u);
    EXPECT_FALSE(invalidEv.valid());

    // Non-null postDoneBase with null or zeroed tmpBuf must stay on simulated completion on A2/A3 too.
    alignas(64) uint8_t postDoneBuf[256]{};
    PrefetchAsyncContext nonNullDoneCtx{};
    nonNullDoneCtx.session.valid = true;
    nonNullDoneCtx.session.engine = comm::DmaEngine::SDMA;
    nonNullDoneCtx.session.cfg.sdma.queueNum = 1;
    nonNullDoneCtx.session.rt.sdma.postDoneBase = postDoneBuf;
    comm::AsyncEvent nonNullEv{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { nonNullEv = TPREFETCH_ASYNC(gm, nonNullDoneCtx); }), 4273u);
    EXPECT_TRUE(nonNullEv.valid());
    EXPECT_TRUE(nonNullEv.Test(nonNullDoneCtx.GetSession()));
    EXPECT_TRUE(nonNullEv.Wait(nonNullDoneCtx.GetSession()));

    perf_sim::GetCostModelCtx().assume_default_inputs = false;
    comm::AsyncEvent unpricedEv{};
    EXPECT_EQ(RunAndExpectTrace("TPREFETCH_ASYNC", [&] { unpricedEv = TPREFETCH_ASYNC(gm, pctx); }), 0u);
    EXPECT_TRUE(unpricedEv.valid());
    EXPECT_TRUE(unpricedEv.Wait(pctx.GetSession()));
}
#endif

TEST(A2A3GeneralizedFit, TAssignThresholdGatherCompactImg2ColAndFpStore)
{
    ResetA2A3Context(true);

    // 1. TASSIGN must return 0 cycles on A2/A3 (local UB metadata rebind, not a fallback 1-cycle issue).
    Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1> assignTile(16, 32);
    EXPECT_EQ(RunAndExpectTrace("TASSIGN", [&] { TASSIGN(assignTile, 0); }), 0u);

    // 2. 5-arg threshold-comparison TGATHER (GT & EQ) on A2/A3; unsupported CmpMode::LT and A5 return 0.
    using DstIdx = Tile<TileType::Vec, int32_t, 16, 64, BLayout::RowMajor, -1, -1>;
    using SrcData = Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1>;
    using CountTile = Tile<TileType::Vec, int32_t, 16, 1, BLayout::ColMajor, -1, -1>;
    using TmpMask = Tile<TileType::Vec, uint8_t, 16, 32, BLayout::RowMajor, -1, -1>;
    DstIdx gDst(8, 64);
    SrcData gSrc(8, 64);
    CountTile gCount(8, 1);
    TmpMask gTmp(8, 32);
    const uint64_t expectedGt = 2u * 16u * 64u + 363u + (136u + 2u * 1u) * 8u;
    EXPECT_EQ(
        RunAndExpectTrace(
            "TGATHER",
            [&] { TGATHER<DstIdx, SrcData, CountTile, TmpMask, CmpMode::GT, 0>(gDst, gSrc, 1.0f, gCount, gTmp); }),
        expectedGt);
    EXPECT_EQ(
        RunAndExpectTrace(
            "TGATHER",
            [&] { TGATHER<DstIdx, SrcData, CountTile, TmpMask, CmpMode::EQ, 0>(gDst, gSrc, 1.0f, gCount, gTmp); }),
        expectedGt);
    EXPECT_EQ(
        RunAndExpectTrace(
            "TGATHER",
            [&] { TGATHER<DstIdx, SrcData, CountTile, TmpMask, CmpMode::LT, 0>(gDst, gSrc, 1.0f, gCount, gTmp); }),
        0u);

    // 3. 4-arg TGATHER unsupported b16 index on A2/A3 must reset destination cycles to 0 (no stale leakage).
    Tile<TileType::Vec, uint16_t, 16, 64, BLayout::RowMajor, -1, -1> idx16(8, 64);
    Tile<TileType::Vec, float, 16, 64, BLayout::RowMajor, -1, -1> dstF(8, 64);
    TADD(dstF, gSrc, gSrc);
    EXPECT_GT(dstF.GetCycle(), 0.0f);
    EXPECT_EQ(RunAndExpectTrace("TGATHER", [&] { TGATHER(dstF, gSrc, idx16, idx16); }), 0u);
    EXPECT_FLOAT_EQ(dstF.GetCycle(), 0.0f);

    // 4. TIMG2COL CompactMode::Normal Left tile (AUTO vs MANUAL) on A2/A3.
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
    EXPECT_EQ(manualCyc, 1u + 6u * 8u);
    EXPECT_EQ(autoCyc, manualCyc + 25u);

    // 5. STPhase TSTORE / TSTORE_FP overloads route cleanly on A5 and compile safely for float->half on A2/A3.
    alignas(512) half outHalf[16 * 32]{};
    GlobalTensor<half, Shape<1, 1, 1, 16, 32>, Stride<512, 512, 512, 32, 1>> gmHalf(outHalf);
    Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor> accF32(16, 32);
    Tile<TileType::Scaling, uint64_t, 1, 32, BLayout::RowMajor, 1, 32> fpScale;
    perf_sim::GetCostModelCtx().npu_arch = perf_sim::kAscend950Arch;
    EXPECT_GT(RunAndExpectTrace("TSTORE", [&] { TSTORE<STPhase::Final>(gmHalf, accF32, fpScale); }), 0u);
    EXPECT_GT(RunAndExpectTrace("TSTORE", [&] { TSTORE_FP<STPhase::Final>(gmHalf, accF32, fpScale); }), 0u);
    EXPECT_EQ(
        RunAndExpectTrace(
            "TGATHER",
            [&] { TGATHER<DstIdx, SrcData, CountTile, TmpMask, CmpMode::GT, 0>(gDst, gSrc, 1.0f, gCount, gTmp); }),
        0u);
}

} // namespace
