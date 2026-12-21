/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef GATHER_METADATA_H_
#define GATHER_METADATA_H_

#include <pto/pto-inst.hpp>
#include <pto/common/pto_tile.hpp>

namespace mgather_test {

// Hint a slice of immutable, 64-byte-aligned GM metadata before its scalar loads.
// availableBytes counts from the slice start to the end of the backing array.
// The A5 simulator refills one 64-byte line per hint. Keep 256 bytes of backing
// per hint and leave any short tail to demand loads. This does not synchronize.
template <uint32_t SliceBytes, typename T>
AICORE inline void prefetchScalarMetadata(__gm__ T* metadata, uint64_t availableBytes)
{
    constexpr uint32_t LINE_BYTES = 64;
    constexpr uint32_t PRELOAD_BYTES = 256;
    static_assert(SliceBytes > 0 && SliceBytes % LINE_BYTES == 0);
#pragma unroll
    for (uint64_t offset = 0; offset < SliceBytes; offset += LINE_BYTES) {
        if (offset + PRELOAD_BYTES <= availableBytes) {
            dc_preload(reinterpret_cast<__gm__ uint64_t*>(metadata), offset);
        }
    }
}

// The example VF processes up to 32 row IDs and emits up to 16 paired descriptors.
constexpr int SLICE_ROWS = 32;

// Reserve a full A5 vector for the unmasked load. The VF masks IDs beyond the valid length.
template <int Rows>
using GatherRowIds = pto::Tile<pto::TileType::Vec, uint32_t, 1, 2 * SLICE_ROWS, pto::BLayout::RowMajor, 1, Rows>;

template <int Rows>
constexpr int PAIR_COLS = ((Rows + 1) / 2 + 3) / 4 * 4;

template <int Rows>
using GatherPairs =
    pto::Tile<pto::TileType::Vec, uint64_t, 2, PAIR_COLS<Rows>, pto::BLayout::RowMajor, 2, (Rows + 1) / 2>;

namespace detail {

// Interleave the low and high halves of each 64-bit word. This slice uses only the first output register.
template <int Count>
PTO_INTERNAL void storeWords(__ubuf__ uint32_t* dst, vector_u32 low, vector_u32 high)
{
    static_assert(Count > 0 && Count <= SLICE_ROWS);
    vector_u32 words, unused;
    vintlv(words, unused, low, high);
    uint32_t lanes = 2 * Count;
    vsts(words, dst, 0, NORM_B32, plt_b32(lanes, POST_UPDATE));
}

template <uint32_t TableRows, int Rows>
PTO_INTERNAL void makePairs(__ubuf__ uint32_t* src, vector_u32& first, vector_u32& distance, vector_u32& flags)
{
    static_assert(TableRows > 0 && Rows > 0 && Rows <= SLICE_ROWS);
    const auto all = pset_b32(PAT_ALL);
    vector_u32 ids, invalid, zero, even, odd, last, bit;
    vlds(ids, src, 0, NORM);
    vbr(invalid, UINT32_MAX);
    vbr(zero, 0u);
    // Exclude the missing partner of an odd tail before sorting by physical address.
    uint32_t lanes = Rows;
    vsel(ids, ids, invalid, plt_b32(lanes, POST_UPDATE));
    vdintlv(even, odd, ids, ids);
    vmin(first, even, odd, all, MODE_ZEROING);
    vmax(last, even, odd, all, MODE_ZEROING);

    // One valid row gives a zero distance (duplicate). Two invalid rows disable the copy.
    vector_bool active, both, reversed;
    vcmps_lt(active, first, TableRows, all);
    vcmps_lt(both, last, TableRows, all);
    vcmp_gt(reversed, even, odd, both);
    vsub(distance, last, first, both, MODE_ZEROING);
    vsel(first, first, zero, active);
    vbr(bit, static_cast<uint32_t>(pto::GATHER_PAIR_ACTIVE >> 32));
    vsel(flags, bit, zero, active);
    vbr(bit, static_cast<uint32_t>(pto::GATHER_PAIR_REVERSED >> 32));
    vsel(bit, bit, zero, reversed);
    vor(flags, flags, bit, all, MODE_ZEROING);
}

// DmaPaired stores byte offsets in the first tile row and DMA control words in the second.
// Each column describes one pair.
template <uint32_t TableRows, uint32_t SrcStride, uint32_t DstStride, int Rows>
__tf__ PTO_INTERNAL void prepareGatherPairsImpl(
    typename GatherRowIds<Rows>::TileDType __in__ ids, typename GatherPairs<Rows>::TileDType __out__ pairs)
{
    static_assert(SrcStride > 0 && SrcStride % 32 == 0 && DstStride > 0 && DstStride % 32 == 0);
    static_assert(uint64_t{TableRows - 1} * SrcStride < (uint64_t{1} << 40));
    static_assert(DstStride < (1u << 21));
    auto* src = __cce_get_tile_ptr(ids);
    auto* bases = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(pairs));
    auto* config = bases + 2 * PAIR_COLS<Rows>;
    __VEC_SCOPE__
    {
        const auto all = pset_b32(PAT_ALL);
        vector_u32 first, distance, flags, stride, low, high;
        detail::makePairs<TableRows, Rows>(src, first, distance, flags);
        vbr(stride, SrcStride);
        vmull(low, high, first, stride, all);
        detail::storeWords<(Rows + 1) / 2>(bases, low, high);
        vmull(low, high, distance, stride, all);
        // The destination pitch starts at bit 40 of the control word.
        vadds(flags, flags, DstStride << 8, all, MODE_ZEROING);
        vor(high, high, flags, all, MODE_ZEROING);
        detail::storeWords<(Rows + 1) / 2>(config, low, high);
    }
}

} // namespace detail

template <uint32_t TableRows, uint32_t SrcStride, uint32_t DstStride, int Rows>
PTO_INTERNAL void prepareGatherPairs(GatherRowIds<Rows>& ids, GatherPairs<Rows>& pairs)
{
    detail::prepareGatherPairsImpl<TableRows, SrcStride, DstStride, Rows>(ids.data(), pairs.data());
}

} // namespace mgather_test

#endif // GATHER_METADATA_H_
