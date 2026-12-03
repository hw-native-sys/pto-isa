/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// A6R2 (dav-920r2) TQUANT GMax ST harness — FA-style BF16 -> MXFP8 pipeline
// with the MX group max produced by the FIXP unit:
//   cube: TLOAD bf16 A/B -> TMATMUL (fp32 Acc) -> TPUSH MaxTrack
//         (abs + groupmax, group 32, F322BF16 consumer) -> C2V FIFO
//   vec:  TPOP(vecTile, gMaxTile) -> TQUANT<1, OcpMxFp8E4M3, FixpGMax>
//         (stages 2-3 only; stage-1 abs/groupmax comes from the FIXP)
//         -> TSTORE fp8 / exp / vec / gMax
// Single 128x128x128 tile. gMax rows are 32-B padded by the FIXP (4 groups of
// 32 in a 16-element bf16 row); the padded lanes are stored and checked zero.

#include <pto/pto-inst.hpp>
#include <pto/common/fifo.hpp>
#include <pto/common/fixpipe.hpp>

using namespace pto;

#ifdef __DAV_CUBE__
constexpr bool DAV_CUBE = true;
#else
constexpr bool DAV_CUBE = false;
#endif

#ifdef __DAV_VEC__
constexpr bool DAV_VEC = true;
#else
constexpr bool DAV_VEC = false;
#endif

template <pipe_t srcPipe, pipe_t dstPipe>
AICORE inline void SetFlag(uint32_t id)
{
    set_flag(srcPipe, dstPipe, static_cast<event_t>(id));
}

template <pipe_t srcPipe, pipe_t dstPipe>
AICORE inline void WaitFlag(uint32_t id)
{
    wait_flag(srcPipe, dstPipe, static_cast<event_t>(id));
}

__global__ AICORE void RunTQuantGMax(
    __gm__ bfloat16_t* srcA, __gm__ bfloat16_t* srcB, __gm__ bfloat16_t* outVec, __gm__ bfloat16_t* outGMax,
    __gm__ int8_t* outFp8, __gm__ uint8_t* outExp)
{
    constexpr int TileM = 128;
    constexpr int TileK = 128;
    constexpr int TileN = 128;
    constexpr uint8_t kGroupNum = 32;
    constexpr int kGroupsPerRow = TileN / kGroupNum;
    constexpr int kGMaxStorageCols = MaxTrackGMaxStorageCols<bfloat16_t>(kGroupsPerRow);
    // Stage-2 (exponent/scaling extraction) stores each src row's exp/scaling
    // with a 32-B-aligned VST, so both scratch row strides must be 32-B
    // multiples; lanes past N/32 are never written (exp zero-init keeps them
    // zero so the padded rows can be stored and checked).
    constexpr int kExpStride = 32;     // uint8 bytes per exp row
    constexpr int kScalingStride = 16; // bf16 elems (32 B) per scaling row
    constexpr int kExpRegionFloats = TileM * kExpStride / 4;

    constexpr uint16_t FLAG_ID = 0;
    constexpr uint8_t FIFO_DEPTH = 2;

    using AccTile = TileAcc<float, TileM, TileN, TileM, TileN>;
    using VecTile = Tile<TileType::Vec, bfloat16_t, TileM, TileN, BLayout::RowMajor, TileM, TileN>;
    using GMaxTile = Tile<TileType::Vec, bfloat16_t, TileM, kGMaxStorageCols, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
    using ExpTile = Tile<TileType::Vec, uint8_t, TileM, kExpStride, BLayout::RowMajor, TileM, kExpStride>;
    using ExpZeroTile = Tile<TileType::Vec, float, 1, kExpRegionFloats, BLayout::RowMajor, 1, kExpRegionFloats>;
    using ScalingTile =
        Tile<TileType::Vec, bfloat16_t, TileM, kScalingStride, BLayout::RowMajor, TileM, kScalingStride>;
    using Fp8Tile = Tile<TileType::Vec, int8_t, TileM, TileN, BLayout::RowMajor, TileM, TileN>;

    // FIXP MaxTrack: abs + groupmax (group 32) on the F322BF16 consumer stream.
    using MaxTrackCfg = MaxTrack<true, true, false, false, false, kGroupNum>;
    using FixpipeConfig = FixpipeParams<
        LayoutMode_t::NZ2ND, QuantMode_t::F322BF16, ReluPreMode::NoRelu, STPhase::Unspecified, 0,
        AtomicType::AtomicNone, ClipReluMode_t::NOCLIP_RELU, false, MaxTrackCfg>;

    constexpr uint32_t kVecSlotBytes = static_cast<uint32_t>(sizeof(bfloat16_t) * TileM * TileN);
    using MatPipe = TPipe<FLAG_ID, Direction::DIR_C2V, kVecSlotBytes, FIFO_DEPTH, 2, true>;

    // UB: C2V FIFO (2 x 32 KiB) | GMax sideband (2 x 4 KiB, padded rows) |
    // RMax base (unused) | exp [128,32] u8 (4 KiB) | scaling [128,16] bf16
    // (4 KiB) | fp8 (16 KiB).
    constexpr uint32_t C2V_BUF = 0x0;
    constexpr uint32_t GMAX_BUF = 0x10000;
    constexpr uint32_t RMAX_BUF = 0x12000;
    constexpr uint32_t EXP_ADDR = 0x13000;
    constexpr uint32_t SCALING_ADDR = 0x14000;
    constexpr uint32_t FP8_ADDR = 0x15000;
    MatPipe pipe((__gm__ void*)(uint64_t)0x0, C2V_BUF, (uint32_t)0x0, GMAX_BUF, RMAX_BUF);

    using GlobalAPanel = GlobalTensor<
        bfloat16_t, pto::Shape<1, 1, 1, TileM, TileK>,
        pto::Stride<TileM * TileK, TileM * TileK, TileM * TileK, TileK, 1>>;
    using GlobalBPanel = GlobalTensor<
        bfloat16_t, pto::Shape<1, 1, 1, TileK, TileN>,
        pto::Stride<TileK * TileN, TileK * TileN, TileK * TileN, TileN, 1>>;
    using GlobalOutVec = GlobalTensor<
        bfloat16_t, pto::Shape<1, 1, 1, TileM, TileN>,
        pto::Stride<TileM * TileN, TileM * TileN, TileM * TileN, TileN, 1>>;
    using GlobalOutGMax = GlobalTensor<
        bfloat16_t, pto::Shape<1, 1, 1, TileM, kGMaxStorageCols>,
        pto::Stride<TileM * kGMaxStorageCols, TileM * kGMaxStorageCols, TileM * kGMaxStorageCols, kGMaxStorageCols, 1>>;
    using GlobalOutFp8 = GlobalTensor<
        int8_t, pto::Shape<1, 1, 1, TileM, TileN>, pto::Stride<TileM * TileN, TileM * TileN, TileM * TileN, TileN, 1>>;
    using GlobalOutExp = GlobalTensor<
        uint8_t, pto::Shape<1, 1, 1, TileM, kExpStride>,
        pto::Stride<TileM * kExpStride, TileM * kExpStride, TileM * kExpStride, kExpStride, 1>>;

    using TileMatA =
        Tile<TileType::Mat, bfloat16_t, TileM, TileK, BLayout::ColMajor, TileM, TileK, SLayout::RowMajor, 512>;
    using TileMatB =
        Tile<TileType::Mat, bfloat16_t, TileK, TileN, BLayout::ColMajor, TileK, TileN, SLayout::RowMajor, 512>;
    using LeftTile = TileLeft<bfloat16_t, TileM, TileK, TileM, TileK>;
    using RightTile = TileRight<bfloat16_t, TileK, TileN, TileK, TileN>;

    if constexpr (DAV_CUBE) {
        constexpr uint32_t kL1ABytes = static_cast<uint32_t>(TileM * TileK * sizeof(bfloat16_t));
        constexpr uint32_t kL1BBytes = static_cast<uint32_t>(TileK * TileN * sizeof(bfloat16_t));

        TileMatA aMatTile;
        TileMatB bMatTile;
        LeftTile aTile;
        RightTile bTile;
        AccTile accTile;

        TASSIGN(aMatTile, 0x0);
        TASSIGN(bMatTile, kL1ABytes);
        TASSIGN(aTile, 0x0);
        TASSIGN(bTile, 0x0);
        TASSIGN(accTile, 0x0);

        GlobalAPanel globalA(srcA);
        GlobalBPanel globalB(srcB);

        // Single tile: seed exactly the credits this flow consumes.
        SetFlag<PIPE_MTE1, PIPE_MTE2>(0);
        SetFlag<PIPE_M, PIPE_MTE1>(0);
        SetFlag<PIPE_FIX, PIPE_M>(0);

        WaitFlag<PIPE_MTE1, PIPE_MTE2>(0);
        TLOAD(aMatTile, globalA);
        TLOAD(bMatTile, globalB);
        SetFlag<PIPE_MTE2, PIPE_MTE1>(0);

        WaitFlag<PIPE_M, PIPE_MTE1>(0);
        WaitFlag<PIPE_MTE2, PIPE_MTE1>(0);
        TMOV(aTile, aMatTile);
        TMOV(bTile, bMatTile);
        SetFlag<PIPE_MTE1, PIPE_MTE2>(0);

        SetFlag<PIPE_MTE1, PIPE_M>(0);
        WaitFlag<PIPE_MTE1, PIPE_M>(0);
        WaitFlag<PIPE_FIX, PIPE_M>(0);
        TMATMUL(accTile, aTile, bTile);
        SetFlag<PIPE_M, PIPE_MTE1>(0);

        SetFlag<PIPE_M, PIPE_FIX>(0);
        WaitFlag<PIPE_M, PIPE_FIX>(0);
        TPUSH<MatPipe, AccTile, FixpipeConfig>(pipe, accTile);
        SetFlag<PIPE_FIX, PIPE_M>(0);

        pipe_barrier(PIPE_ALL);
    }

    if constexpr (DAV_VEC) {
        if (get_subblockid() == 0) {
            VecTile vecTile;
            GMaxTile gMaxTile;
            ExpTile expTile;
            ExpZeroTile expZeroTile;
            ScalingTile scalingTile;
            Fp8Tile fp8Tile;

            TASSIGN(expTile, EXP_ADDR);
            TASSIGN(expZeroTile, EXP_ADDR);
            TASSIGN(scalingTile, SCALING_ADDR);
            TASSIGN(fp8Tile, FP8_ADDR);

            // Zero the exp scratch (incl. the never-written tail lanes past
            // N/32) so the padded exp rows can be stored and bit-checked.
            TEXPANDS(expZeroTile, 0.0f);

            TPOP<MatPipe, VecTile, GMaxTile, FixpipeConfig, TileSplitAxis::TILE_NO_SPLIT>(pipe, vecTile, gMaxTile);

            // Stage-1-free MXFP8 quant: group max comes from the FIXP (gMaxTile).
            TQUANT<
                1, MxQuantAlg::OcpMxFp8E4M3, MxMaxSource::FixpGMax, Fp8Tile, VecTile, ExpTile, GMaxTile, ScalingTile>(
                fp8Tile, vecTile, &expTile, &gMaxTile, &scalingTile);

            // Widen gMax valid shape to the padded storage row so TSTORE also
            // checks the FIXP zero-pads the 32-B row tail.
            gMaxTile.SetValidShape(TileM, kGMaxStorageCols);

            GlobalOutVec globalOutVec(outVec);
            GlobalOutGMax globalOutGMax(outGMax);
            GlobalOutFp8 globalOutFp8(outFp8);
            GlobalOutExp globalOutExp(outExp);

            SetFlag<PIPE_V, PIPE_MTE3>(0);
            WaitFlag<PIPE_V, PIPE_MTE3>(0);
            TSTORE(globalOutVec, vecTile);
            TSTORE(globalOutGMax, gMaxTile);
            TSTORE(globalOutFp8, fp8Tile);
            TSTORE(globalOutExp, expTile);
            SetFlag<PIPE_MTE3, PIPE_V>(0);
            WaitFlag<PIPE_MTE3, PIPE_V>(0);

            TFREE<MatPipe, TileSplitAxis::TILE_NO_SPLIT>(pipe);
        }

        pipe_barrier(PIPE_ALL);
    }
}

void LaunchTQuantGMax(
    uint16_t* srcA, uint16_t* srcB, uint16_t* outVec, uint16_t* outGMax, uint8_t* outFp8, uint8_t* outExp, void* stream)
{
    RunTQuantGMax<<<1, 0, stream>>>(
        reinterpret_cast<bfloat16_t*>(srcA), reinterpret_cast<bfloat16_t*>(srcB), reinterpret_cast<bfloat16_t*>(outVec),
        reinterpret_cast<bfloat16_t*>(outGMax), reinterpret_cast<int8_t*>(outFp8), outExp);
}
