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

#include "tpipe_period.h"

using namespace pto;

namespace tpipe_period_test {
namespace {
#if defined(__CCE_AICORE__)
constexpr uint32_t L1_SLOT_BASE = 0x10000;
constexpr uint32_t L1_SLOT_BYTES = TILE_ELEMENTS * sizeof(bfloat16_t);
constexpr uint32_t SLOTS = 2;
constexpr uint16_t MANAGED_EVENT = 0;
constexpr uint16_t START_EVENT = 13;
constexpr uint16_t AIV1_OFFSET = 16;
constexpr auto SPLIT = TileSplitAxis::TILE_UP_DOWN;

template <uint32_t Period>
using ManagedPipe = TPipe<
    MANAGED_EVENT, DIR_V2C, L1_SLOT_BYTES, SLOTS, 2, false, false,
    CtrlPipeConfig<CtrlMergeMode::OR, VecCubeRatio::V2C1_VECS>, Period>;

static_assert(ManagedPipe<0>::SyncPeriod == 2);
static_assert(ManagedPipe<1>::SyncPeriod == 1);
static_assert(ManagedPipe<2>::SyncPeriod == 2);

template <typename T, int Height, int Width>
using GlobalTile = GlobalTensor<
    T, Shape<1, 1, 1, Height, Width>, pto::Stride<Height * Width, Height * Width, Height * Width, Width, 1>>;

using PanelTile = Tile<
    TileType::Vec, bfloat16_t, PANEL_ROWS, COLS, BLayout::ColMajor, PANEL_ROWS, COLS, SLayout::RowMajor, 512,
    PadValue::Null, CompactMode::RowPlusOne>;
static_assert(PanelTile::StorageNumel == PANEL_WORDS);
using LinearTile = Tile<TileType::Vec, bfloat16_t, 1, PANEL_WORDS>;
using MatTile = Tile<TileType::Mat, bfloat16_t, ROWS, COLS, BLayout::ColMajor, ROWS, COLS, SLayout::RowMajor, 512>;
using LeftTile = TileLeft<bfloat16_t, ROWS, COLS, ROWS, COLS>;
using RightTile = TileRight<bfloat16_t, COLS, COLS, COLS, COLS>;
using AccTile = TileAcc<float, ROWS, COLS, ROWS, COLS>;
using OutGlobal = GlobalTile<float, ROWS, COLS>;

template <pipe_t From, pipe_t To>
AICORE void fence()
{
    set_flag(From, To, EVENT_ID0);
    wait_flag(From, To, EVENT_ID0);
}

AICORE uint64_t readCounter()
{
    uint64_t value = 0;
    asm volatile("MOV %0, SYS_CNT\n" : "+l"(value) : : "memory");
    return value;
}

AICORE void writeTicks(__gm__ uint64_t* ticks, uint64_t start)
{
    const uint64_t end = readCounter();
    ticks[0] = start;
    ticks[1] = end;
    asm volatile("" : : : "memory");
    dcci((__gm__ void*)ticks, cache_line_t::SINGLE_CACHE_LINE);
    asm volatile("" : : : "memory");
    dsb(DSB_DDR);
}

template <uint32_t Period, bool LocalSlot>
AICORE void produce(__gm__ bfloat16_t* input, int count)
{
    LinearTile linear;
    PanelTile nz;
    TASSIGN(linear, 0);
    TASSIGN(nz, 0);
    const int lane = get_subblockid();
    wait_intra_block(PIPE_MTE3, START_EVENT);
    fence<PIPE_MTE3, PIPE_MTE2>();

    using Pipe = ManagedPipe<Period>;
    Pipe pipe(nullptr, 0, L1_SLOT_BASE);
#pragma unroll 1
    for (int index = 0; index < count; ++index) {
        GlobalTile<bfloat16_t, 1, PANEL_WORDS> src(input + (index * 2 + lane) * PANEL_WORDS);
        TLOAD(linear, src);
        fence<PIPE_MTE2, PIPE_MTE3>();
        if constexpr (LocalSlot) {
            MatTile slot;
            TALLOC<Pipe, MatTile, SPLIT>(pipe, slot);
            TINSERT(slot, nz, lane * PANEL_ROWS, 0);
            TPUSH<Pipe, MatTile, SPLIT>(pipe, slot);
        } else {
            TPUSH<Pipe, PanelTile, SPLIT>(pipe, nz);
        }
        fence<PIPE_MTE3, PIPE_MTE2>();
    }
}

AICORE void loadIdentity(RightTile& identity, __gm__ bfloat16_t* identityGm)
{
    MatTile identityMat;
    TASSIGN(identityMat, 0);
    TASSIGN(identity, 0);
    GlobalTile<bfloat16_t, COLS, COLS> identityGlobal(identityGm);
    TLOAD(identityMat, identityGlobal);
    fence<PIPE_MTE2, PIPE_MTE1>();
    TMOV(identity, identityMat);
}

AICORE void storeProduct(AccTile& acc, LeftTile& left, RightTile& identity, __gm__ float* output)
{
    fence<PIPE_MTE1, PIPE_M>();
    TMATMUL(acc, left, identity);
    fence<PIPE_M, PIPE_FIX>();
    OutGlobal dst(output);
    TSTORE(dst, acc);
    fence<PIPE_FIX, PIPE_MTE1>();
}

template <uint32_t Period>
AICORE void consume(RightTile& identity, __gm__ float* output, int count)
{
    LeftTile left;
    AccTile acc;
    TASSIGN(left, 0);
    TASSIGN(acc, 0);
    set_intra_block(PIPE_MTE1, START_EVENT);
    set_intra_block(PIPE_MTE1, START_EVENT + AIV1_OFFSET);

    ManagedPipe<Period> pipe(nullptr, 0, L1_SLOT_BASE);
#pragma unroll 1
    for (int index = 0; index < count; ++index) {
        MatTile tile;
        TPOP<ManagedPipe<Period>, MatTile, SPLIT>(pipe, tile);
        TMOV(left, tile);
        TFREE<ManagedPipe<Period>, SPLIT>(pipe);
        storeProduct(acc, left, identity, output + index * OUTPUT_WORDS + GUARD_WORDS);
    }
}

constexpr int C2V_CHUNK_COLS = C2V_COLS / 2;
constexpr uint32_t UB_SLOT_BASE = 0x1000;
using WideVec = Tile<TileType::Vec, float, PANEL_ROWS, C2V_COLS>;
using WidePipe = TPipe<
    0, DIR_C2V, WideVec::StorageBytes, SLOTS, 2, false, false,
    CtrlPipeConfig<CtrlMergeMode::OR, VecCubeRatio::V2C1_VECS>, 1>;
using WideAcc = TileAcc<float, ROWS, C2V_COLS, ROWS, C2V_COLS>;
using AccRows = TileAcc<float, ROWS, C2V_COLS, PANEL_ROWS>;
using AccChunk = TileAcc<float, ROWS, C2V_CHUNK_COLS, ROWS, C2V_CHUNK_COLS>;
using VecChunk = Tile<TileType::Vec, float, PANEL_ROWS, C2V_COLS, BLayout::RowMajor, PANEL_ROWS, C2V_CHUNK_COLS>;
using WideMat =
    Tile<TileType::Mat, bfloat16_t, COLS, C2V_COLS, BLayout::ColMajor, COLS, C2V_COLS, SLayout::RowMajor, 512>;
using WideRight = TileRight<bfloat16_t, COLS, C2V_COLS, COLS, C2V_COLS>;

AICORE void exportChunks(WideVec& slot)
{
    const auto address = reinterpret_cast<uintptr_t>(slot.data());
    for (int half = 0; half < 2; ++half) {
        AccChunk input;
        VecChunk output;
        TASSIGN(input, half * ROWS * C2V_CHUNK_COLS * sizeof(float));
        TASSIGN(output, address + half * C2V_CHUNK_COLS * sizeof(float));
        TEXTRACT<VecChunk, AccChunk, AccToVecMode::DualModeSplitM>(output, input, 0, 0);
    }
}

AICORE void exportFinal(WideVec& slot)
{
    AccRows first;
    AccRows second;
    TASSIGN(first, 0);
    TASSIGN(second, PANEL_ROWS * ACC_C0_SIZE * sizeof(float));
    // Each final copy releases the accumulator units belonging to its own AIV rows.
    TMOV<STPhase::Final, WideVec, AccRows, AccToVecMode::SingleModeVec0>(slot, first);
    TMOV<STPhase::Final, WideVec, AccRows, AccToVecMode::SingleModeVec1>(slot, second);
}

AICORE void produceWide(__gm__ bfloat16_t* input, __gm__ bfloat16_t* identityGm)
{
    MatTile identityMat;
    LeftTile identity;
    WideMat inputMat;
    WideRight right;
    WideAcc acc;
    TASSIGN(identityMat, 0);
    TASSIGN(identity, 0);
    TASSIGN(inputMat, L1_SLOT_BASE);
    TASSIGN(right, 0);
    TASSIGN(acc, 0);
    GlobalTile<bfloat16_t, ROWS, COLS> identityGlobal(identityGm);
    TLOAD(identityMat, identityGlobal);
    fence<PIPE_MTE2, PIPE_MTE1>();
    TMOV(identity, identityMat);

    WidePipe pipe(nullptr, UB_SLOT_BASE, 0);
    for (int index = 0; index < C2V_COUNT; ++index) {
        GlobalTile<bfloat16_t, COLS, C2V_COLS> src(input + index * C2V_ELEMENTS);
        TLOAD(inputMat, src);
        fence<PIPE_MTE2, PIPE_MTE1>();
        TMOV(right, inputMat);
        fence<PIPE_MTE1, PIPE_M>();
        // Exercise both export modes on each physical slot after wrapping.
        const bool final = index == 0 || index >= 3;
        if (final) {
            TMATMUL<AccPhase::Final>(acc, identity, right);
        } else {
            TMATMUL(acc, identity, right);
        }
        fence<PIPE_M, PIPE_FIX>();
        WideVec slot;
        TALLOC<WidePipe, WideVec, SPLIT>(pipe, slot);
        if (final) {
            exportFinal(slot);
        } else {
            exportChunks(slot);
        }
        TPUSH<WidePipe, WideVec, SPLIT>(pipe, slot);
        fence<PIPE_FIX, PIPE_MTE2>();
    }
}

AICORE void consumeWide(__gm__ float* output)
{
    const int lane = get_subblockid();
    WidePipe pipe(nullptr, UB_SLOT_BASE, 0);
    for (int index = 0; index < C2V_COUNT; ++index) {
        WideVec slot;
        TPOP<WidePipe, WideVec, SPLIT>(pipe, slot);
        fence<PIPE_V, PIPE_MTE3>();
        GlobalTile<float, PANEL_ROWS, C2V_COLS> dst(
            output + index * C2V_OUTPUT_WORDS + GUARD_WORDS + lane * PANEL_ROWS * C2V_COLS);
        TSTORE(dst, slot);
        fence<PIPE_MTE3, PIPE_V>();
        TFREE<WidePipe, SPLIT>(pipe);
    }
}

constexpr uint32_t C2V_ACC_BASE = 0x2000;
constexpr uint32_t C2V_ENTRY_OFFSET = 0x100;

template <C2VMode Mode>
struct C2VConfig {
    static constexpr bool NO_SPLIT = Mode == C2VMode::FinalNoSplit;
    static constexpr bool UNIT_FLAG = Mode != C2VMode::OrdinaryUpDown;
    static constexpr bool DYNAMIC_COLS = Mode == C2VMode::FinalUpDown;
    static constexpr int VALID_COLS = DYNAMIC_COLS ? DYNAMIC : C2V_COLS;
    static constexpr int CONSUMER_ROWS = NO_SPLIT ? ROWS : PANEL_ROWS;
    static constexpr auto AXIS = NO_SPLIT ? TileSplitAxis::TILE_NO_SPLIT : SPLIT;
    using Vec = Tile<TileType::Vec, float, CONSUMER_ROWS, C2V_COLS, BLayout::RowMajor, CONSUMER_ROWS, VALID_COLS>;
    using Pipe = TPipe<
        0, DIR_C2V, Vec::StorageBytes + C2V_ENTRY_OFFSET, SLOTS, 2, NO_SPLIT, UNIT_FLAG,
        CtrlPipeConfig<CtrlMergeMode::OR, VecCubeRatio::V2C1_VECS>, 1>;
};

template <C2VMode Mode>
AICORE void produceOrdinaryC2V(__gm__ bfloat16_t* input, __gm__ bfloat16_t* identityGm)
{
    using Config = C2VConfig<Mode>;
    using Pipe = typename Config::Pipe;
    // MMAD uses the valid N to determine the L0B pitch.
    using Right = TileRightCompact<bfloat16_t, COLS, C2V_COLS, COLS, Config::VALID_COLS>;
    using Acc = TileAcc<float, ROWS, C2V_COLS, ROWS, Config::VALID_COLS>;
    MatTile identityMat;
    LeftTile identity;
    WideMat inputMat;
    Right right;
    Acc acc;
    TASSIGN(identityMat, 0);
    TASSIGN(identity, 0);
    TASSIGN(inputMat, L1_SLOT_BASE);
    TASSIGN(right, 0);
    TASSIGN(acc, C2V_ACC_BASE);
    GlobalTile<bfloat16_t, ROWS, COLS> identityGlobal(identityGm);
    TLOAD(identityMat, identityGlobal);
    fence<PIPE_MTE2, PIPE_MTE1>();
    TMOV(identity, identityMat);

    Pipe pipe(nullptr, UB_SLOT_BASE, 0);
    pipe.prod.setEntryOffset(C2V_ENTRY_OFFSET);
    for (int index = 0; index < C2V_COUNT; ++index) {
        if constexpr (Config::DYNAMIC_COLS) {
            const int cols = c2vValidCols(index);
            right.SetValidCol(cols);
            acc.SetValidCol(cols);
        }
        GlobalTile<bfloat16_t, COLS, C2V_COLS> src(input + index * C2V_ELEMENTS);
        TLOAD(inputMat, src);
        fence<PIPE_MTE2, PIPE_MTE1>();
        TMOV(right, inputMat);
        fence<PIPE_MTE1, PIPE_M>();
        if constexpr (Config::UNIT_FLAG) {
            TMATMUL<AccPhase::Final>(acc, identity, right);
        } else {
            TMATMUL(acc, identity, right);
        }
        fence<PIPE_M, PIPE_FIX>();
        TPUSH<Pipe, Acc, Config::AXIS>(pipe, acc);
        fence<PIPE_FIX, PIPE_MTE2>();
    }
}

template <C2VMode Mode>
AICORE void consumeOrdinaryC2V(__gm__ float* output)
{
    using Config = C2VConfig<Mode>;
    using Pipe = typename Config::Pipe;
    using Vec = typename Config::Vec;
    using OutputShape = Shape<1, 1, 1, Config::CONSUMER_ROWS, DYNAMIC>;
    using OutputStride = typename GlobalTile<float, Config::CONSUMER_ROWS, C2V_COLS>::Stride;
    const int lane = get_subblockid();
    if constexpr (Config::NO_SPLIT) {
        if (lane != 0) {
            return;
        }
    }

    Pipe pipe(nullptr, UB_SLOT_BASE, 0);
    pipe.cons.setEntryOffset(C2V_ENTRY_OFFSET);
    for (int index = 0; index < C2V_COUNT; ++index) {
        Vec slot;
        if constexpr (Config::DYNAMIC_COLS) {
            slot.SetValidCol(c2vValidCols(index));
        }
        TPOP<Pipe, Vec, Config::AXIS>(pipe, slot);
        fence<PIPE_V, PIPE_MTE3>();
        GlobalTensor<float, OutputShape, OutputStride> dst(
            output + index * C2V_OUTPUT_WORDS + GUARD_WORDS + lane * Config::CONSUMER_ROWS * C2V_COLS,
            OutputShape(slot.GetValidCol()));
        TSTORE(dst, slot);
        fence<PIPE_MTE3, PIPE_V>();
        TFREE<Pipe, Config::AXIS>(pipe);
    }
}
#endif

template <uint32_t Period, bool LocalSlot>
__global__ AICORE void run(
    __gm__ bfloat16_t* input, __gm__ bfloat16_t* identityGm, __gm__ float* output, __gm__ uint64_t* ticks,
    int firstCount, int secondCount)
{
#if defined(__DAV_VEC__)
    produce<Period, LocalSlot>(input, firstCount);
    // The next START_EVENT orders reuse after all consumer reads, including a partial credit group.
    if (secondCount > 0) {
        produce<Period, LocalSlot>(input + firstCount * 2 * PANEL_WORDS, secondCount);
    }
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_CUBE__)
    RightTile identity;
    loadIdentity(identity, identityGm);
    fence<PIPE_MTE1, PIPE_S>();
    const uint64_t start = readCounter();
    consume<Period>(identity, output, firstCount);
    if (secondCount > 0) {
        consume<Period>(identity, output + firstCount * OUTPUT_WORDS, secondCount);
    }
    fence<PIPE_MTE1, PIPE_S>();
    writeTicks(ticks, start);
#endif
}

__global__ AICORE void runWideC2V(__gm__ bfloat16_t* input, __gm__ bfloat16_t* identity, __gm__ float* output)
{
#if defined(__DAV_VEC__)
    consumeWide(output);
    pipe_barrier(PIPE_ALL);
#elif defined(__DAV_CUBE__)
    produceWide(input, identity);
    pipe_barrier(PIPE_ALL);
#endif
}

template <C2VMode Mode>
__global__ AICORE void runOrdinaryC2V(__gm__ bfloat16_t* input, __gm__ bfloat16_t* identity, __gm__ float* output)
{
#if defined(__DAV_VEC__)
    consumeOrdinaryC2V<Mode>(output);
#elif defined(__DAV_CUBE__)
    produceOrdinaryC2V<Mode>(input, identity);
#endif
#if defined(__DAV_VEC__) || defined(__DAV_CUBE__)
    pipe_barrier(PIPE_ALL);
#endif
}
} // namespace

template <uint32_t Period, bool LocalSlot>
void launch(void* input, void* identity, void* output, void* ticks, int firstCount, int secondCount, void* stream)
{
    run<Period, LocalSlot><<<1, nullptr, stream>>>(
        static_cast<bfloat16_t*>(input), static_cast<bfloat16_t*>(identity), static_cast<float*>(output),
        static_cast<uint64_t*>(ticks), firstCount, secondCount);
}

template void launch<1, false>(void*, void*, void*, void*, int, int, void*);
template void launch<2, false>(void*, void*, void*, void*, int, int, void*);
template void launch<2, true>(void*, void*, void*, void*, int, int, void*);

void launchWideC2V(void* input, void* identity, void* output, void* stream)
{
    runWideC2V<<<1, nullptr, stream>>>(
        static_cast<bfloat16_t*>(input), static_cast<bfloat16_t*>(identity), static_cast<float*>(output));
}

template <C2VMode Mode>
void launchOrdinaryC2V(void* input, void* identity, void* output, void* stream)
{
    runOrdinaryC2V<Mode><<<1, nullptr, stream>>>(
        static_cast<bfloat16_t*>(input), static_cast<bfloat16_t*>(identity), static_cast<float*>(output));
}

template void launchOrdinaryC2V<C2VMode::OrdinaryUpDown>(void*, void*, void*, void*);
template void launchOrdinaryC2V<C2VMode::FinalUpDown>(void*, void*, void*, void*);
template void launchOrdinaryC2V<C2VMode::FinalNoSplit>(void*, void*, void*, void*);
} // namespace tpipe_period_test
