/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <type_traits>

#include <pto/pto-inst.hpp>
#include <pto/common/pto_tile.hpp>

#include "gather_cases.h"
#include "gather_metadata.h"

#if defined(__DAV_VEC__) && (defined(MGATHER_TEST_AUTO) != defined(__PTO_AUTO__))
#error "MGATHER test mode must match the compiler's PTO auto mode."
#endif

using namespace pto;

namespace mgather_test {

template <typename T, int Rows, int Cols>
using NdTensor = GlobalTensor<T, pto::Shape<1, 1, 1, Rows, Cols>, pto::Stride<1, 1, 1, Cols, 1>>;

template <typename T, int Cols, int ValidCols = Cols>
using Vector = Tile<TileType::Vec, T, 1, Cols, BLayout::RowMajor, 1, ValidCols>;

#if defined(__DAV_VEC__)
// Check the 40-bit stride boundary without allocating a terabyte of GM.
using DynamicGather = pto::detail::GatherDmaGeometry<Vector<uint8_t, 64>, NdTensor<uint8_t, DYNAMIC, 32>>;
static_assert(DynamicGather::canPair(32, 32));
static_assert(!DynamicGather::canPair(32, 0));
static_assert(DynamicGather::canPair(32, uint64_t{1} << 40));
static_assert(!DynamicGather::canPair(0, uint64_t{1} << 40));
#endif

constexpr int OUTPUT_UB = 0;
constexpr int METADATA_UB = 64 * 1024;
constexpr int SCRATCH_UB = 68 * 1024;

#ifndef MGATHER_TEST_AUTO
// The SIMT comparison uses only the output and index regions.
constexpr uint32_t SIMT_UB_BYTES = 96U * 1024U;

AICORE inline uint64_t readClock()
{
    uint64_t count;
    asm volatile("MOV %0, SYS_CNT\n" : "=l"(count) : : "memory");
    return count;
}
#endif

template <pipe_t From, pipe_t To>
PTO_INTERNAL void waitForPipeline()
{
#ifndef MGATHER_TEST_AUTO
    set_flag(From, To, EVENT_ID0);
    wait_flag(From, To, EVENT_ID0);
#endif
}

// A separate stage resolves application-specific page mappings before MGATHER.
template <bool Prefetch>
__global__ AICORE void runResolvePages(__gm__ uint32_t* physical, __gm__ uint32_t* logical)
{
    auto* pages = logical + GM_INDICES;
    if constexpr (Prefetch) {
        prefetchScalarMetadata<64>(pages, GM_PAGES * sizeof(uint32_t));
    }
#pragma unroll 1
    for (int first = 0; first < GM_INDICES; first += GM_SLICE_ROWS) {
        if constexpr (Prefetch) {
            prefetchScalarMetadata<GM_SLICE_ROWS * sizeof(uint32_t)>(
                logical + first, (GM_INDICES - first) * sizeof(uint32_t));
        }
#pragma unroll 1
        for (int i = 0; i < GM_SLICE_ROWS; ++i) {
            const uint32_t id = logical[first + i];
            const uint32_t row = pages[id / ROWS_PER_PAGE] * ROWS_PER_PAGE + id % ROWS_PER_PAGE;
            st_dev(row, physical + first + i, 0);
        }
    }
}

template <typename T, int Cols, bool Prefetch>
__global__ AICORE void runScalarGm(
    __gm__ uint8_t* out, __gm__ uint8_t* table, __gm__ uint32_t* indices, __gm__ uint64_t* timing)
{
    constexpr int ROWS = GM_SLICE_ROWS;
    constexpr int SLICE_BYTES = ROWS * sizeof(uint32_t);
    static_assert(GM_INDICES % ROWS == 0);
    NdTensor<T, GM_PAGES * ROWS_PER_PAGE, Cols> source(reinterpret_cast<__gm__ T*>(table));
#ifndef MGATHER_TEST_AUTO
    constexpr int BUFFERS = 2;
    constexpr int RECORD_BYTES = Cols * sizeof(T);
    const auto start = readClock();
#endif
    if constexpr (Prefetch) {
        prefetchScalarMetadata<SLICE_BYTES>(indices, GM_INDICES * sizeof(uint32_t));
    }

    Vector<T, ROWS * Cols> slice;
#pragma unroll 1
    for (int first = 0; first < GM_INDICES; first += ROWS) {
        if constexpr (Prefetch) {
            const int next = first + ROWS;
            prefetchScalarMetadata<SLICE_BYTES>(indices + next, (GM_INDICES - next) * sizeof(uint32_t));
        }
#ifndef MGATHER_TEST_AUTO
        const int slot = (first / ROWS) % BUFFERS;
        const auto event = static_cast<event_t>(slot);
        TASSIGN(slice, slot * ROWS * RECORD_BYTES);
        if (first >= BUFFERS * ROWS) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, event);
        }
#endif
        NdTensor<uint32_t, 1, ROWS> ids(indices + first);
        NdTensor<T, 1, ROWS * Cols> dest(reinterpret_cast<__gm__ T*>(out) + first * Cols);
        MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaScalar>(slice, source, ids);
#ifndef MGATHER_TEST_AUTO
        set_flag(PIPE_MTE2, PIPE_MTE3, event);
        wait_flag(PIPE_MTE2, PIPE_MTE3, event);
#endif
        TSTORE(dest, slice);
#ifndef MGATHER_TEST_AUTO
        if (first + BUFFERS * ROWS < GM_INDICES) {
            set_flag(PIPE_MTE3, PIPE_MTE2, event);
        }
#endif
    }
#ifndef MGATHER_TEST_AUTO
    waitForPipeline<PIPE_MTE3, PIPE_S>();
    const auto end = readClock();
    st_dev(start, timing, 0);
    st_dev(end, timing + 1, 0);
#endif
}

template <bool Prefetch>
void launchScalarGmMode(
    uint8_t* out, uint8_t* table, uint32_t* indices, uint64_t* timing, uint32_t* resolved, Payload payload,
    void* stream)
{
    if (resolved != nullptr) {
        runResolvePages<Prefetch><<<1, nullptr, stream>>>(resolved, indices);
        indices = resolved;
    }
    if (payload == Payload::Fp4) {
        runScalarGm<uint8_t, FP4_RECORD_BYTES, Prefetch><<<1, nullptr, stream>>>(out, table, indices, timing);
    } else {
        runScalarGm<bfloat16_t, BF16_RECORD_ELEMENTS, Prefetch><<<1, nullptr, stream>>>(out, table, indices, timing);
    }
}

void launchScalarGm(
    uint8_t* out, uint8_t* table, uint32_t* indices, uint64_t* timing, uint32_t* resolved, Payload payload,
    bool prefetch, void* stream)
{
    auto launch = prefetch ? launchScalarGmMode<true> : launchScalarGmMode<false>;
    launch(out, table, indices, timing, resolved, payload, stream);
}

template <typename TileData, typename BackingTile>
PTO_INTERNAL void viewMetadata(TileData& tile, BackingTile& backing)
{
#ifdef MGATHER_TEST_AUTO
    pto::detail::PtoSubTileView(tile, backing, 0, 0);
#else
    TASSIGN(tile, METADATA_UB);
    TASSIGN(backing, METADATA_UB);
#endif
}

template <
    Path TestPath, int Rows, int SrcStride, int DstStride = SrcStride, bool UseReservedEvent = false, typename Dst,
    typename Table>
PTO_INTERNAL void gather(Dst& dst, Table& table, __gm__ void* input, __gm__ uint64_t* pairsOut)
{
    if constexpr (TestPath == Path::DmaPaired || TestPath == Path::VfPaired) {
        constexpr int COLS = PAIR_COLS<Rows>;
        GatherPairs<Rows> pairs;
        if constexpr (TestPath == Path::VfPaired) {
            static_assert(Rows == FULL_ROWS || Rows == TAIL_ROWS);
            GatherRowIds<Rows> ids;
#ifndef MGATHER_TEST_AUTO
            TASSIGN(ids, SCRATCH_UB);
            TASSIGN(pairs, METADATA_UB);
#endif
            NdTensor<uint32_t, 1, Rows> gmIds(reinterpret_cast<__gm__ uint32_t*>(input));
            TLOAD(ids, gmIds);
            waitForPipeline<PIPE_MTE2, PIPE_V>();
            prepareGatherPairs<TABLE_ROWS, SrcStride, DstStride>(ids, pairs);
            waitForPipeline<PIPE_V, PIPE_S>();
            MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired, Rows == FULL_ROWS>(dst, table, pairs);
            NdTensor<uint64_t, 2, COLS> gmPairs(pairsOut);
            waitForPipeline<PIPE_V, PIPE_MTE3>();
            TSTORE(gmPairs, pairs);
        } else {
            using GmPairs =
                GlobalTensor<uint64_t, pto::Shape<1, 1, 1, 2, (Rows + 1) / 2>, pto::Stride<1, 1, 1, COLS, 1>>;
            GmPairs gmPairs(reinterpret_cast<__gm__ uint64_t*>(input));
#ifndef MGATHER_TEST_AUTO
            TASSIGN(pairs, METADATA_UB);
#endif
            Event<Op::TLOAD, Op::SCALAR> ready = TLOAD(pairs, gmPairs);
            MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired, Rows == FULL_ROWS>(
                dst, table, pairs, ready);
        }
    } else if constexpr (TestPath == Path::DmaScalarColumnGm) {
        NdTensor<int32_t, Rows, 1> gmIds(reinterpret_cast<__gm__ int32_t*>(input));
        MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaScalar>(dst, table, gmIds);
    } else {
        constexpr bool OFFSETS = TestPath == Path::DmaOffsets;
        constexpr bool COLUMN = TestPath == Path::DmaScalarColumnUb || TestPath == Path::DmaVectorColumnUb;
        using Word = std::conditional_t<
            OFFSETS, int64_t, std::conditional_t<TestPath == Path::DmaVectorUnsigned, uint32_t, int32_t>>;
        constexpr int ALIGN = 32 / sizeof(Word);
        constexpr int COLS = (Rows + ALIGN - 1) / ALIGN * ALIGN;
        using Backing =
            std::conditional_t<COLUMN, Tile<TileType::Vec, Word, COLS, 1, BLayout::ColMajor>, Vector<Word, COLS>>;
        using Entries = std::conditional_t<
            COLUMN, Tile<TileType::Vec, Word, COLS, 1, BLayout::ColMajor, Rows, 1>, Vector<Word, COLS, Rows>>;
        using GmEntries = std::conditional_t<
            COLUMN, GlobalTensor<Word, pto::Shape<1, 1, 1, COLS, 1>, pto::Stride<1, 1, 1, 1, 1>, Layout::DN>,
            NdTensor<Word, 1, COLS>>;
        Backing backing;
        Entries entries;
        viewMetadata(entries, backing);
        GmEntries gmEntries(reinterpret_cast<__gm__ Word*>(input));
        // Load every physical entry so out-of-range padding reaches UB.
        if constexpr (
            TestPath == Path::DmaVector || TestPath == Path::DmaVectorUnsigned || TestPath == Path::DmaVectorColumnUb) {
            Vector<int64_t, (Rows + 3) / 4 * 4, Rows> tmp;
#ifndef MGATHER_TEST_AUTO
            TASSIGN(tmp, SCRATCH_UB);
#endif
            Event<Op::TLOAD, Op::VECTOR> ready = TLOAD(backing, gmEntries);
            if constexpr (UseReservedEvent) {
                // The live-event test holds V-to-S event 0 across this call.
                MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaVector, EVENT_ID6>(
                    dst, table, entries, tmp, ready);
            } else {
                MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaVector>(dst, table, entries, tmp, ready);
            }
        } else if constexpr (OFFSETS) {
            Event<Op::TLOAD, Op::SCALAR> ready = TLOAD(backing, gmEntries);
            MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaOffsets>(dst, table, entries, ready);
#ifndef MGATHER_TEST_AUTO
        } else if constexpr (TestPath == Path::SimtSingle) {
            TLOAD(backing, gmEntries);
            waitForPipeline<PIPE_MTE2, PIPE_V>();
            MGATHER<Coalesce::Row, GatherOOB::Undefined>(dst, table, entries);
#endif
        } else {
            static_assert(TestPath == Path::DmaScalar || TestPath == Path::DmaScalarColumnUb);
            Event<Op::TLOAD, Op::SCALAR> ready = TLOAD(backing, gmEntries);
            MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaScalar>(dst, table, entries, ready);
        }
    }
}

template <typename T, int Cols, int Rows, Path TestPath>
__global__ AICORE void runGather(
    __gm__ uint8_t* out, __gm__ uint8_t* table, __gm__ uint8_t* initial, __gm__ uint8_t* metadata,
    __gm__ uint64_t* timing, __gm__ uint64_t* pairsOut)
{
    constexpr int GUARD_COLS = GUARD_BYTES / sizeof(T);
    constexpr int OUTPUT_COLS = 2 * GUARD_COLS + Rows * Cols;
    NdTensor<T, 1, OUTPUT_COLS> gmInitial(reinterpret_cast<__gm__ T*>(initial));
    NdTensor<T, 1, OUTPUT_COLS> gmOut(reinterpret_cast<__gm__ T*>(out + GUARD_BYTES));
    NdTensor<T, TABLE_ROWS, Cols> gmTable(reinterpret_cast<__gm__ T*>(table + GUARD_BYTES));
    Vector<T, OUTPUT_COLS> guarded;
#ifndef MGATHER_TEST_AUTO
    constexpr int RECORD_BYTES = Cols * sizeof(T);
    using RowsTile = Tile<TileType::Vec, T, Rows, Cols, BLayout::RowMajor, Rows, Cols>;
    constexpr bool SIMT = TestPath == Path::SimtSingle;
    using Dst = std::conditional_t<SIMT, RowsTile, Vector<T, Rows * Cols>>;
    Dst dst;
    TASSIGN(guarded, OUTPUT_UB);
    TASSIGN(dst, OUTPUT_UB + GUARD_BYTES);
    TLOAD(guarded, gmInitial);
    waitForPipeline<PIPE_MTE2, PIPE_S>();
    const auto start = readClock();
    gather<TestPath, Rows, RECORD_BYTES>(dst, gmTable, metadata, pairsOut);
    if constexpr (SIMT) {
        waitForPipeline<PIPE_V, PIPE_S>();
        waitForPipeline<PIPE_V, PIPE_MTE3>();
    } else {
        waitForPipeline<PIPE_MTE2, PIPE_S>();
        waitForPipeline<PIPE_MTE2, PIPE_MTE3>();
    }
    const auto end = readClock();
    st_dev(start, timing, 0);
    st_dev(end, timing + 1, 0);
    TSTORE(gmOut, guarded);
#else
    Vector<T, OUTPUT_COLS> seed, snapshot;
    Vector<T, Rows * Cols> dst;
    pto::detail::PtoSubTileView(dst, guarded, 0, GUARD_COLS);
    TLOAD(seed, gmInitial);
    TMOV(guarded, seed);
    gather<TestPath, Rows, Cols * sizeof(T)>(dst, gmTable, metadata, pairsOut);
    TMOV(snapshot, guarded);
    TSTORE(gmOut, snapshot);
#endif
}

template <typename T, int RecordCols, int Rows>
void launchShape(
    uint8_t* out, uint8_t* table, uint8_t* initial, uint8_t* metadata, uint64_t* timing, uint64_t* pairsOut, Path path,
    void* stream)
{
    switch (path) {
#define LAUNCH_PATH(name)                                                              \
    case Path::name:                                                                   \
        runGather<T, RecordCols, Rows, Path::name>                                     \
            <<<1, nullptr, stream>>>(out, table, initial, metadata, timing, pairsOut); \
        return
        LAUNCH_PATH(DmaScalar);
        LAUNCH_PATH(DmaScalarColumnGm);
        LAUNCH_PATH(DmaScalarColumnUb);
        LAUNCH_PATH(DmaVector);
        LAUNCH_PATH(DmaVectorColumnUb);
        LAUNCH_PATH(DmaVectorUnsigned);
        LAUNCH_PATH(DmaOffsets);
        LAUNCH_PATH(DmaPaired);
        LAUNCH_PATH(VfPaired);
#undef LAUNCH_PATH
#ifndef MGATHER_TEST_AUTO
        case Path::SimtSingle:
            if constexpr (Rows == FULL_ROWS) {
                runGather<T, RecordCols, Rows, Path::SimtSingle>
                    <<<1, SIMT_UB_BYTES, stream>>>(out, table, initial, metadata, timing, pairsOut);
            }
            return;
#endif
    }
}

template <typename T, int RecordCols>
void launchPayload(
    uint8_t* out, uint8_t* table, uint8_t* initial, uint8_t* metadata, uint64_t* timing, uint64_t* pairsOut, Path path,
    int rows, void* stream)
{
    if (rows == TAIL_ROWS) {
        launchShape<T, RecordCols, TAIL_ROWS>(out, table, initial, metadata, timing, pairsOut, path, stream);
    } else {
        launchShape<T, RecordCols, FULL_ROWS>(out, table, initial, metadata, timing, pairsOut, path, stream);
    }
}

void launchGather(
    uint8_t* out, uint8_t* table, uint8_t* initial, uint8_t* metadata, uint64_t* timing, uint64_t* pairsOut,
    Payload payload, Path path, int rows, void* stream)
{
    if (rows == VECTOR_ROWS) {
        runGather<uint8_t, FP4_RECORD_BYTES, VECTOR_ROWS, Path::DmaVectorUnsigned>
            <<<1, nullptr, stream>>>(out, table, initial, metadata, timing, pairsOut);
    } else if (rows == VECTOR_TAIL_ROWS) {
        runGather<uint8_t, FP4_RECORD_BYTES, VECTOR_TAIL_ROWS, Path::DmaVectorUnsigned>
            <<<1, nullptr, stream>>>(out, table, initial, metadata, timing, pairsOut);
    } else if (rows == VECTOR_HALF_TAIL_ROWS) {
        runGather<uint8_t, FP4_RECORD_BYTES, VECTOR_HALF_TAIL_ROWS, Path::DmaVectorUnsigned>
            <<<1, nullptr, stream>>>(out, table, initial, metadata, timing, pairsOut);
    } else if (payload == Payload::Fp4) {
        launchPayload<uint8_t, FP4_RECORD_BYTES>(out, table, initial, metadata, timing, pairsOut, path, rows, stream);
    } else {
        launchPayload<bfloat16_t, BF16_RECORD_ELEMENTS>(
            out, table, initial, metadata, timing, pairsOut, path, rows, stream);
    }
}

template <Path TestPath, bool LiveEvent>
__global__ AICORE void runPaddedFp4(
    __gm__ uint8_t* out, __gm__ uint8_t* src, __gm__ uint8_t* initial, __gm__ void* metadata)
{
    using Case = PaddedFp4;
    using T = float4_e2m1x2_t;
    // FP4 shapes and strides count logical elements, two per byte.
    constexpr int COLS = 2 * Case::RECORD_BYTES;
    using Table = GlobalTensor<
        T, pto::Shape<1, 1, 1, Case::TABLE_ROWS, COLS>, pto::Stride<1, 1, 1, 2 * Case::GM_STRIDE_BYTES, 1>>;
    Table table(reinterpret_cast<__gm__ T*>(src));
    Tile<TileType::Vec, T, Case::ROWS, 2 * Case::UB_STRIDE_BYTES, BLayout::RowMajor, Case::ROWS, COLS> dst;
    Vector<uint8_t, Case::OUTPUT_BYTES> bytes;
    NdTensor<uint8_t, 1, Case::OUTPUT_BYTES> gmInitial(initial), gmOut(out);

    // The byte view includes both guards and all UB row padding.
#ifdef MGATHER_TEST_AUTO
    Vector<uint8_t, Case::ROWS * Case::UB_STRIDE_BYTES> payload;
    pto::detail::PtoSubTileView(payload, bytes, 0, GUARD_BYTES);
    TRESHAPE(dst, payload);
#else
    TASSIGN(bytes, OUTPUT_UB);
    TASSIGN(dst, OUTPUT_UB + GUARD_BYTES);
#endif
    TLOAD(bytes, gmInitial);
    waitForPipeline<PIPE_MTE2, PIPE_S>();
#ifndef MGATHER_TEST_AUTO
    if constexpr (LiveEvent) {
        static_assert(TestPath == Path::DmaVector);
        // Keep the caller's V-to-S token live across the vector gather's internal handoff.
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
#endif
    gather<TestPath, Case::ROWS, Case::GM_STRIDE_BYTES, Case::UB_STRIDE_BYTES, LiveEvent>(
        dst, table, metadata, nullptr);
#ifndef MGATHER_TEST_AUTO
    if constexpr (LiveEvent) {
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    }
#endif
    waitForPipeline<PIPE_MTE2, PIPE_MTE3>();
    TSTORE(gmOut, bytes);
}

template <Path TestPath, bool LiveEvent>
void launchPaddedFp4(uint8_t* out, uint8_t* table, uint8_t* initial, void* metadata, void* stream)
{
    runPaddedFp4<TestPath, LiveEvent><<<1, nullptr, stream>>>(out, table, initial, metadata);
}

template void launchPaddedFp4<Path::DmaScalar>(uint8_t*, uint8_t*, uint8_t*, void*, void*);
template void launchPaddedFp4<Path::DmaVector>(uint8_t*, uint8_t*, uint8_t*, void*, void*);
template void launchPaddedFp4<Path::DmaOffsets>(uint8_t*, uint8_t*, uint8_t*, void*, void*);
template void launchPaddedFp4<Path::DmaPaired>(uint8_t*, uint8_t*, uint8_t*, void*, void*);
#ifndef MGATHER_TEST_AUTO
template void launchPaddedFp4<Path::DmaVector, true>(uint8_t*, uint8_t*, uint8_t*, void*, void*);
#endif

#ifdef MGATHER_TEST_AUTO
using AutoGatherTable = NdTensor<uint32_t, AutoGather::TABLE_ROWS, AutoGather::COLS>;
using AutoGatherRows = Tile<TileType::Vec, uint32_t, AutoGather::ROWS, AutoGather::COLS>;

template <bool Flat, GatherMode Mode = GatherMode::DmaScalar>
__global__ AICORE void runAutoGatherLoop(
    __gm__ uint32_t* out, __gm__ uint32_t* table, __gm__ uint8_t* entries, int rounds)
{
    using Case = AutoGather;
    using Word = std::conditional_t<
        Mode == GatherMode::DmaPaired, uint64_t, std::conditional_t<Mode == GatherMode::DmaOffsets, int64_t, uint32_t>>;
    using Metadata =
        std::conditional_t<Mode == GatherMode::DmaPaired, GatherPairs<Case::ROWS>, Vector<Word, Case::ROWS>>;
    using Dst = std::conditional_t<Flat, Vector<uint32_t, Case::TILE_ELEMENTS>, AutoGatherRows>;
    AutoGatherTable gmTable(table);
    Metadata metadata;
    [[maybe_unused]] Vector<int64_t, Case::ROWS> scratch;
    Dst dst;

    // Reuse inputs, vector scratch and destination across the loop back edge.
#pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
        NdTensor<Word, Metadata::Rows, Metadata::Cols> gmMetadata(
            reinterpret_cast<__gm__ Word*>(entries) + round * Metadata::Rows * Metadata::Cols);
        NdTensor<uint32_t, Dst::Rows, Dst::Cols> gmOut(out + round * Case::TILE_ELEMENTS);
        TLOAD(metadata, gmMetadata);
        if constexpr (Mode == GatherMode::DmaVector) {
            MGATHER<Coalesce::Row, GatherOOB::Undefined, Mode>(dst, gmTable, metadata, scratch);
        } else {
            MGATHER<Coalesce::Row, GatherOOB::Undefined, Mode>(dst, gmTable, metadata);
        }
        TSTORE(gmOut, dst);
    }
}

__global__ AICORE void runAutoGatherLiveScalar(
    __gm__ uint32_t* out, __gm__ uint32_t* table, __gm__ uint32_t* entries, int rounds)
{
    using Case = AutoGather;
    using Metadata = Vector<uint32_t, Case::ROWS>;
    AutoGatherTable gmTable(table);
    NdTensor<uint32_t, 1, Case::COLS> gmA(table);
    NdTensor<uint32_t, 1, Case::ROWS> gmMetadata(entries);
    Vector<uint32_t, Case::COLS> tileA;
    Metadata metadata;
    AutoGatherRows dst;
    TLOAD(tileA, gmA);
    TLOAD(metadata, gmMetadata);
    const Metadata& descriptors = metadata;
    // Keep the compiler's MTE2-to-scalar event for tileA live across each gather.
#pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
        NdTensor<uint32_t, Case::ROWS, Case::COLS> gmOut(out + round * Case::TILE_ELEMENTS);
        MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaScalar>(dst, gmTable, descriptors);
        TSTORE(gmOut, dst);
        st_dev(tileA.GetValue(0), out + rounds * Case::TILE_ELEMENTS + round, 0);
        NdTensor<uint32_t, 1, Case::COLS> next(table + (round + 1) * Case::COLS);
        TLOAD(tileA, next);
    }
}

void launchAutoGather(
    uint32_t* out, uint32_t* table, uint8_t* entries, int rounds, AutoGatherCase testCase, void* stream)
{
    switch (testCase) {
        case AutoGatherCase::ScalarFlat:
            runAutoGatherLoop<true><<<1, nullptr, stream>>>(out, table, entries, rounds);
            return;
        case AutoGatherCase::ScalarRows:
            runAutoGatherLoop<false><<<1, nullptr, stream>>>(out, table, entries, rounds);
            return;
        case AutoGatherCase::Vector:
            runAutoGatherLoop<false, GatherMode::DmaVector><<<1, nullptr, stream>>>(out, table, entries, rounds);
            return;
        case AutoGatherCase::Offsets:
            runAutoGatherLoop<false, GatherMode::DmaOffsets><<<1, nullptr, stream>>>(out, table, entries, rounds);
            return;
        case AutoGatherCase::Paired:
            runAutoGatherLoop<false, GatherMode::DmaPaired><<<1, nullptr, stream>>>(out, table, entries, rounds);
            return;
        case AutoGatherCase::LiveScalar:
            runAutoGatherLiveScalar<<<1, nullptr, stream>>>(out, table, reinterpret_cast<uint32_t*>(entries), rounds);
            return;
    }
}
#endif

} // namespace mgather_test
