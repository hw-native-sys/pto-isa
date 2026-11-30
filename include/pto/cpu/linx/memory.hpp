/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_MEMORY_HPP
#define PTO_CPU_LINX_MEMORY_HPP
#include <pto/cpu/linx/vector.hpp>
namespace pto {
template <Writable D, Readable I, GlobalMemoryView G, TmaPadValue Pad = TmaPadValue::Null>
void MGATHER(D&& dst, const G& src, I&& offset)
{
    linx_cpu::checkBorrow<I>();
    linx_cpu::output(dst, [&](auto& out) {
        linx_cpu::memoryGather<int(Pad)>(out, src, offset, linx_cpu::noOperand, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, GlobalMemoryView G, TmaPadValue Pad = TmaPadValue::Null>
void MGATHER(D&& dst, const G& src, I&& offset, IndexedByteRange range)
{
    linx_cpu::checkBorrow<I>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::memoryGather<int(Pad)>(out, src, offset, linx_cpu::noOperand, range); });
}
template <Writable D, Readable I, Readable V>
void MGATHER_ADD(D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_ADD", out, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_ADD(
    D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_ADD", out, base, index, value, validCol, validRow, range);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_AND(D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_AND", out, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_AND(
    D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_AND", out, base, index, value, validCol, validRow, range);
    });
}
template <Writable DstTile, Readable IndexTile, Readable ExpectedTile, Readable ReplacementTile>
void MGATHER_CAS(
    DstTile&& observedOld, uint64_t base, IndexTile&& byteDisplacements, ExpectedTile&& expected,
    ReplacementTile&& replacement, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<IndexTile, ExpectedTile, ReplacementTile>();
    linx_cpu::output(observedOld, [&](auto& out) {
        linx_cpu::memoryAtomic(
            "MGATHER_CAS", out, base, byteDisplacements, replacement, validCol, validRow, linx_cpu::unboundedRange,
            expected);
    });
}
template <Writable DstTile, Readable IndexTile, Readable ExpectedTile, Readable ReplacementTile>
void MGATHER_CAS(
    DstTile&& observedOld, uint64_t base, IndexTile&& byteDisplacements, ExpectedTile&& expected,
    ReplacementTile&& replacement, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<IndexTile, ExpectedTile, ReplacementTile>();
    linx_cpu::output(observedOld, [&](auto& out) {
        linx_cpu::memoryAtomic(
            "MGATHER_CAS", out, base, byteDisplacements, replacement, validCol, validRow, range, expected);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_DEC(D&& old, uint64_t base, I&& index, V&& limit, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_DEC", out, base, index, limit, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_DEC(
    D&& old, uint64_t base, I&& index, V&& limit, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_DEC", out, base, index, limit, validCol, validRow, range);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_EXCH(D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_EXCH", out, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_EXCH(
    D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_EXCH", out, base, index, value, validCol, validRow, range);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_INC(D&& old, uint64_t base, I&& index, V&& limit, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_INC", out, base, index, limit, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_INC(
    D&& old, uint64_t base, I&& index, V&& limit, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_INC", out, base, index, limit, validCol, validRow, range);
    });
}
template <Writable D, Readable I, IndexedMaskReadable M, GlobalMemoryView G, TmaPadValue Pad = TmaPadValue::Null>
void MGATHER_MASK(D&& dst, const G& src, I&& offset, M&& mask)
{
    linx_cpu::checkBorrow<I>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::memoryGather<int(Pad)>(out, src, offset, mask, linx_cpu::unboundedRange); });
}
template <Writable D, Readable I, IndexedMaskReadable M, GlobalMemoryView G, TmaPadValue Pad = TmaPadValue::Null>
void MGATHER_MASK(D&& dst, const G& src, I&& offset, M&& mask, IndexedByteRange range)
{
    linx_cpu::checkBorrow<I>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::memoryGather<int(Pad)>(out, src, offset, mask, range); });
}
template <Writable D, Readable I, Readable V>
void MGATHER_MAX(D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_MAX", out, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_MAX(
    D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_MAX", out, base, index, value, validCol, validRow, range);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_MIN(D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_MIN", out, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_MIN(
    D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_MIN", out, base, index, value, validCol, validRow, range);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_OR(D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_OR", out, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_OR(
    D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_OR", out, base, index, value, validCol, validRow, range);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_XOR(D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_XOR", out, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
    });
}
template <Writable D, Readable I, Readable V>
void MGATHER_XOR(
    D&& old, uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::output(old, [&](auto& out) {
        linx_cpu::memoryAtomic("MGATHER_XOR", out, base, index, value, validCol, validRow, range);
    });
}
template <Readable S, Readable I, GlobalMemoryView G>
void MSCATTER(G& dst, S&& src, I&& offset)
{
    linx_cpu::checkBorrow<S, I>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::memoryScatter(dst, src, offset, linx_cpu::noOperand, linx_cpu::unboundedRange);
}
template <Readable S, Readable I, GlobalMemoryView G>
void MSCATTER(G& dst, S&& src, I&& offset, IndexedByteRange range)
{
    linx_cpu::checkBorrow<S, I>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::memoryScatter(dst, src, offset, linx_cpu::noOperand, range);
}
template <Readable I, Readable V>
void MSCATTER_ADD(uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_ADD", linx_cpu::noOperand, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_ADD(uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_ADD", linx_cpu::noOperand, base, index, value, validCol, validRow, range);
}
template <Readable I, Readable V>
void MSCATTER_AND(uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_AND", linx_cpu::noOperand, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_AND(uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_AND", linx_cpu::noOperand, base, index, value, validCol, validRow, range);
}
template <Readable I, Readable V>
void MSCATTER_DEC(uint64_t base, I&& index, V&& limit, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_DEC", linx_cpu::noOperand, base, index, limit, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_DEC(uint64_t base, I&& index, V&& limit, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_DEC", linx_cpu::noOperand, base, index, limit, validCol, validRow, range);
}
template <Readable I, Readable V>
void MSCATTER_INC(uint64_t base, I&& index, V&& limit, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_INC", linx_cpu::noOperand, base, index, limit, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_INC(uint64_t base, I&& index, V&& limit, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_INC", linx_cpu::noOperand, base, index, limit, validCol, validRow, range);
}
template <Readable S, Readable I, IndexedMaskReadable M, GlobalMemoryView G>
void MSCATTER_MASK(G& dst, S&& src, I&& offset, M&& mask)
{
    linx_cpu::checkBorrow<S, I>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::memoryScatter(dst, src, offset, mask, linx_cpu::unboundedRange);
}
template <Readable S, Readable I, IndexedMaskReadable M, GlobalMemoryView G>
void MSCATTER_MASK(G& dst, S&& src, I&& offset, M&& mask, IndexedByteRange range)
{
    linx_cpu::checkBorrow<S, I>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::memoryScatter(dst, src, offset, mask, range);
}
template <Readable I, Readable V>
void MSCATTER_MAX(uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_MAX", linx_cpu::noOperand, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_MAX(uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_MAX", linx_cpu::noOperand, base, index, value, validCol, validRow, range);
}
template <Readable I, Readable V>
void MSCATTER_MIN(uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_MIN", linx_cpu::noOperand, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_MIN(uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_MIN", linx_cpu::noOperand, base, index, value, validCol, validRow, range);
}
template <Readable I, Readable V>
void MSCATTER_OR(uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_OR", linx_cpu::noOperand, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_OR(uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_OR", linx_cpu::noOperand, base, index, value, validCol, validRow, range);
}
template <Readable I>
void MSCATTER_POPC(uint64_t base, I&& index, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I>();
    linx_cpu::memoryPopcount(base, index, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I>
void MSCATTER_POPC(uint64_t base, I&& index, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I>();
    linx_cpu::memoryPopcount(base, index, validCol, validRow, range);
}
template <Readable I, Readable V>
void MSCATTER_XOR(uint64_t base, I&& index, V&& value, uint32_t validCol, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic(
        "MSCATTER_XOR", linx_cpu::noOperand, base, index, value, validCol, validRow, linx_cpu::unboundedRange);
}
template <Readable I, Readable V>
void MSCATTER_XOR(uint64_t base, I&& index, V&& value, uint32_t validCol, IndexedByteRange range, uint32_t validRow = 1)
{
    linx_cpu::checkBorrow<I, V>();
    linx_cpu::memoryAtomic("MSCATTER_XOR", linx_cpu::noOperand, base, index, value, validCol, validRow, range);
}
template <LayoutCvtEnum SourceOrder = NORM, is_tile_data_v D, GlobalMemoryView G>
void TIMG2COL(D& dst, const G& src, uint64_t param0, uint64_t param1, uint64_t param2)
{
    linx_cpu::imageToColumn<SourceOrder>(dst, src, TIMG2COLParams{param0, param1, param2});
}
template <LayoutCvtEnum SourceOrder = NORM, is_tile_data_v D, GlobalMemoryView G>
void TIMG2COL(D& dst, const G& src, uint64_t param0, uint64_t param1, uint64_t param2, size_t groupRows)
{
    linx_cpu::imageToColumn<SourceOrder>(dst, src, TIMG2COLParams{param0, param1, param2}, groupRows);
}
template <LayoutCvtEnum SourceOrder = NORM, SharedAssemblyOutput D, GlobalMemoryView G>
void TIMG2COL(D&& dst, const G& src, TIMG2COLParams params)
{
    dst.writer.template image<SourceOrder>(dst, src, params);
}
template <LayoutCvtEnum SourceOrder, unsigned PEMask, is_tile_data_v Shape, GlobalMemoryView G>
void TIMG2COL(SharedTile<Shape>& dst, const G& src, TIMG2COLParams params)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8);
    linx_cpu::imageToColumn<SourceOrder>(dst, src, params, 0, PEMask);
}
template <Writable D, GlobalMemoryView G>
void TLOAD(D&& dst, const G& src)
{
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::load(out, src); });
}
template <is_tile_data_v shp, int PEMask, GlobalMemoryView gm_shape>
SharedTile<shp> TLOAD(const gm_shape& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8);
    SharedTile<shp> result;
    linx_cpu::load<PEMask>(result, src);
    return result;
}
template <WeightLayoutEnum WeightLayout, int PEMask = 1, is_tile_data_v shp, GlobalMemoryView gm_shape>
void TLOAD(SharedTile<shp>& dst, const gm_shape& src, WeightTLOADParams params)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::weightLoad<WeightLayout, PEMask>(dst, src, params);
}
template <int PEMask, SharedWritable D, GlobalMemoryView G>
void TLOAD(D&& dst, const G& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    if constexpr (PEMask == 0)
        return;
    static_assert(PEMask == 0 || SharedAssemblyOutput<D> || std::has_single_bit(unsigned(PEMask)));
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::loadShared<PEMask>(out, dst, src); }, PEMask);
}
template <TmaPadValue Pad = TmaPadValue::Zero, Writable D, GlobalMemoryView G>
void TLOAD_CUBE(D&& dst, const G& src)
{
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::load<15, int(Pad)>(out, src); });
}
template <Writable D, Readable S>
void TMOV(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::copy(out, src); });
}
template <int PEMask, SharedWritable D, Readable S>
void TMOV(D&& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    if constexpr (PEMask == 0)
        return;
    static_assert(PEMask == 0 || SharedAssemblyOutput<D> || std::has_single_bit(unsigned(PEMask)));
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::moveShared<PEMask>(out, src); }, PEMask);
}
template <int PEMask = 15, Writable D, SharedReadable S>
    requires(!is_cube_layout_v<D>)
void TMOV(D&& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    if constexpr (PEMask == 0)
        return;
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::sharedExtract<PEMask>(out, src); });
}
template <int PEMask = 15, is_local_tile_v D, SharedReadable S>
    requires is_cube_layout_v<D>
void TMOV(D& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    if constexpr (PEMask == 0)
        return;
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::sharedExtract<PEMask>(out, src); });
}
template <int PEMask, SharedWritable D, Readable S>
void TMOV_CUBE_TO_SHARED_ND(D&& dst, const S& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    if constexpr (PEMask == 0)
        return;
    static_assert(PEMask == 0 || SharedAssemblyOutput<D> || std::has_single_bit(unsigned(PEMask)));
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::moveShared<PEMask>(out, src); }, PEMask);
}
template <int PEMask = 15, is_local_tile_v D, SharedReadable S>
void TMOV_SHARED_ND_TO_CUBE(D& dst, const S& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    if constexpr (PEMask == 0)
        return;
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::sharedExtract<PEMask>(out, src); });
}
template <GlobalMemoryView G>
void TPREFETCH(const G& src, uint32_t valid_col, uint32_t valid_row)
{
    linx_cpu::prefetch(src, valid_col, valid_row);
}
template <GlobalMemoryView G, Readable S>
void TSTORE(G& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::store(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::store<PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_ADD(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<0, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_ADD(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<0, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_ADD(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<0, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_AND(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<3, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_AND(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<3, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_AND(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<3, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_DEC(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<7, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_DEC(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<7, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_DEC(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<7, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_INC(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<6, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_INC(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<6, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_INC(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<6, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_MAX(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<2, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_MAX(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<2, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_MAX(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<2, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_MIN(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<1, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_MIN(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<1, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_MIN(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<1, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_OR(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<4, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_OR(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<4, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_OR(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<4, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, Readable S>
void TSTORE_ATOMIC_XOR(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<5, PEMask>(dst, src);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_ATOMIC_XOR(G& dst, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<5, PEMask>(dst, src);
}
template <int PEMask = 15, bool PredInv = false, GlobalMemoryView G, Readable S, PredicateReadable P>
void TSTORE_ATOMIC_XOR(G& dst, S&& src, P&& active)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::atomicStore<5, PEMask, PredInv>(dst, src, active);
}
template <int PEMask = 15, GlobalMemoryView G, SharedReadable S>
void TSTORE_PART(G& dst, const S& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    static_assert(!std::is_const_v<typename G::DType>);
    linx_cpu::store<PEMask>(dst, src);
}
} // namespace pto
#endif
