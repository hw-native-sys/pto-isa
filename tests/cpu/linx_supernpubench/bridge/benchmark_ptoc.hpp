/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef LINX_SUPERNPUBENCH_BRIDGE_BENCHMARK_PTOC_HPP_
#define LINX_SUPERNPUBENCH_BRIDGE_BENCHMARK_PTOC_HPP_

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

// The FIXP driver consumes MX before including the TileOP API. A forced
// include must perform the same step before template parsing.
#ifdef MX
#define FIXP_MODE_MX
#undef MX
#endif
#include <pto/pto-inst.hpp>
namespace bench_ptoc {
inline void synchronize() { pto::linx_cpu::syncCore(); }

template <class T>
constexpr auto storageBits(const T& value)
{
    if constexpr (requires { value.data; }) {
        return value.data;
    } else if constexpr (sizeof(T) == 1) {
        return std::bit_cast<uint8_t>(value);
    } else if constexpr (sizeof(T) == 2) {
        return std::bit_cast<uint16_t>(value);
    } else {
        return std::bit_cast<uint32_t>(value);
    }
}
inline void writeFinisher(uint32_t value)
{
    if ((value & 0xffffu) != 0x5555u)
        throw std::runtime_error("SuperNPUBench test-finisher reported failure");
}
template <class E, class S>
using Rebind = pto::Tile<
    S::Loc, E, S::Rows, S::Cols, S::Distribution, S::BFractal, S::ValidRow, S::ValidCol, S::SFractal, S::SFractalSize,
    S::PadVal, S::Compact>;
template <class E, class S>
auto bits_copy(const S& src)
{
    auto out = pto::linx_cpu::shapeValue<Rebind<E, S>>(src.GetValidRow(), src.GetValidCol());
    pto::TMOV(out, pto::reinterpret_tile<E>(src));
    return out;
}
// The device fixtures use both signed and unsigned lane indices. Generate
// their bit patterns with a signed sequence and retain the result width.
template <int Row, int Col, class D, class T>
void sequence(D& dst, T start)
{
    using E = typename D::DType;
    using Signed = std::make_signed_t<E>;
    using Shape = pto::Tile<
        pto::Location::Vec, Signed, D::Rows, D::Cols, D::Distribution, pto::BLayout::RowMajor, D::ValidRow,
        D::ValidCol>;
    auto ramp = pto::linx_cpu::shapeValue<Shape>(dst.GetValidRow(), dst.GetValidCol());
    pto::TCI<Shape&, Signed, Row, Col>(ramp, static_cast<Signed>(start));
    if constexpr (D::BFractal == pto::BLayout::RowMajor)
        pto::TMOV(dst, pto::reinterpret_tile<E>(ramp));
    else
        pto::linx_cpu::copy(dst, ramp);
}
template <bool Row, bool Max, class D, class S>
void indexReduction(D& dst, const S& src)
{
    using Shape = pto::Tile<
        pto::Location::Vec, uint16_t, Row ? S::Rows : 16, Row ? 1 : S::Cols, pto::BankDistribution::Contiguous,
        pto::BLayout::RowMajor, pto::DYNAMIC, pto::DYNAMIC>;
    Shape indices(Row ? src.GetValidRow() : 1, Row ? 1 : src.GetValidCol());
    if constexpr (Row && Max)
        pto::TROWARGMAX(indices, src);
    else if constexpr (Row)
        pto::TROWARGMIN(indices, src);
    else if constexpr (Max)
        pto::TCOLARGMAX(indices, src);
    else
        pto::TCOLARGMIN(indices, src);
    pto::linx_cpu::produce(dst, indices.GetValidCol(), indices.GetValidRow(), [&](auto r, auto c) {
        return pto::linx_cpu::readBits(indices, r, c);
    });
}

// These device-only instructions have no public PTO-C overload. Keep their
// arithmetic in the fixture and preserve the original driver and reference.
template <class D, class A, class B>
void divide(D& dst, A& a, B& b)
{
    pto::linx_cpu::binary<3>(dst, a, b);
}
template <bool Row, class D, class A, class B>
void divideBroadcast(D& dst, A& a, B& b)
{
    pto::linx_cpu::broadcast<3, Row>(dst, a, b);
}
template <class D, class A>
void divideScalar(D& dst, A& a, typename A::DType b)
{
    pto::linx_cpu::scalar<3>(dst, a, b);
}
template <class D, class A, class B>
void remainder(D& dst, A& a, B& b)
{
    pto::linx_cpu::binary<4>(dst, a, b);
}
template <class D, class A>
void remainderScalar(D& dst, A& a, typename A::DType b)
{
    pto::linx_cpu::scalar<4>(dst, a, b);
}
template <bool Row, class D, class S>
void product(D& dst, S& s)
{
    pto::linx_cpu::reduce<Row ? 67 : 83>(dst, s);
}
template <class D>
void triangle(D& dst)
{
    pto::linx_cpu::triangle(dst);
}
template <class D>
void bitPlanes(D& dst, uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    pto::linx_cpu::gprToTile(dst, a, b, c, d);
}

template <class View, class T, class... Dims>
auto memory(T* ptr, Dims... dims)
{
    if constexpr (!requires { typename View::MLayout; })
        return View(ptr, dims...);
    else {
        using E = std::conditional_t<std::is_const_v<T>, const typename View::DType, typename View::DType>;
        using G = pto::global_tensor<E, typename View::MLayout>;
        if constexpr (sizeof...(Dims) == 2) {
            auto dense = [&](size_t rows, size_t cols) { return G(ptr, rows, cols, cols); };
            return dense(dims...);
        } else
            return G(ptr, dims...);
    }
}
template <class D, class G, class I>
void gatherRows(D& dst, const G& src, const I& rows)
{
    using Offsets = Rebind<uint64_t, D>;
    auto offsets = pto::linx_cpu::shapeValue<Offsets>(dst.GetValidRow(), dst.GetValidCol());
    pto::linx_cpu::require(
        rows.GetValidRow() == 1 && rows.GetValidCol() >= dst.GetValidRow(), "row gather index shape");
    for (int r = 0; r < dst.GetValidRow(); ++r) {
        const auto row = pto::linx_cpu::rowIndex(rows, 0, r, src.GetShape(3));
        for (int c = 0; c < dst.GetValidCol(); ++c) {
            const auto stride = src.GetStrideBytes(3);
            const auto column = uint64_t(c) * sizeof(typename D::DType);
            pto::linx_cpu::require(!row || stride <= (UINT64_MAX - column) / row, "row gather offset overflow");
            pto::linx_cpu::writeBits(offsets, r, c, row * stride + column);
        }
    }
    pto::MGATHER(dst, src, offsets);
}
template <class G, class S, class I>
void scatterNarrow(G& dst, const S& src, const I& indices)
{
    static_assert(std::is_same_v<typename I::DType, uint16_t>);
    auto offsets = pto::linx_cpu::shapeValue<Rebind<uint32_t, I>>(indices.GetValidRow(), indices.GetValidCol());
    pto::TCVT(offsets, indices);
    pto::MSCATTER(dst, src, offsets);
}
template <class D, class I, class E, class V>
void casBits(
    D& old, uint64_t base, const I& indices, const E& expected, const V& replacement, uint32_t cols, uint32_t rows)
{
    // The legacy fixture stores FP32 encodings but compares their raw bits.
    // PTO-C exposes this operation through its U32 payload interface.
    static_assert(std::is_same_v<typename D::DType, float>);
    auto exp = bits_copy<uint32_t>(expected), rep = bits_copy<uint32_t>(replacement);
    auto observed = pto::linx_cpu::shapeValue<Rebind<uint32_t, D>>(old.GetValidRow(), old.GetValidCol());
    pto::MGATHER_CAS(observed, base, indices, exp, rep, cols, rows);
    pto::TMOV(old, pto::reinterpret_tile<float>(observed));
}
template <class G, class S>
void storeEncoded(G& bytes, const S& src)
{
    using E = typename S::DType;
    if constexpr (std::is_same_v<E, typename G::DType>)
        pto::TSTORE(bytes, src);
    else {
        static_assert(std::is_same_v<typename G::DType, uint8_t>);
        const auto stride = bytes.GetStrideBytes(3) * 8 / pto::tile_element_bits_v<E>;
        pto::global_tensor<E, pto::RowMajor<pto::DYNAMIC, pto::DYNAMIC>> view(
            reinterpret_cast<E*>(bytes.data()), src.GetValidRow(), src.GetValidCol(), stride);
        pto::TSTORE(view, src);
    }
}
template <class S>
auto predicate(const S& src)
{
    pto::PredicateTile<S> mask(src.GetValidRow(), src.GetValidCol());
    pto::TCMPS<pto::CmpMode::NE>(mask, src, {});
    return mask;
}
template <pto::CmpMode Mode = pto::CmpMode::EQ, class D, class S, class B>
void compare(D& dst, const S& a, const B& b)
{
    pto::PredicateTile<S> mask(a.GetValidRow(), a.GetValidCol());
    if constexpr (pto::Readable<const B&>)
        pto::TCMP<Mode>(mask, a, b);
    else
        pto::TCMPS<Mode>(mask, a, b);
    auto one = dst;
    pto::TEXPANDS(one, typename D::DType(1));
    pto::TSELS(dst, mask, typename D::DType{}, one);
}
template <class D, class P, class S>
void select(D& dst, const P& condition, const S& yes)
{
    auto mask = predicate(condition);
    pto::TSEL(dst, mask, yes, dst);
}
template <class D, class P, class V, class S>
void select_scalar(D& dst, const P& condition, V no, const S& yes)
{
    auto mask = predicate(condition);
    pto::TSELS(dst, mask, no, yes);
}

template <class P, class T>
auto prefix(const T& tile)
{
    return pto::TileReader(tile).template read<P>(
        0, P::ValidRow == pto::DYNAMIC ? tile.GetValidRow() : P::ValidRow,
        P::ValidCol == pto::DYNAMIC ? tile.GetValidCol() : P::ValidCol);
}
template <class Part, int Count, class W>
auto slot(W& w, int index)
{
    const auto offset = index * Part::LogicalTileBytes / 128;
    if constexpr (Count == 1)
        return w.template single<Part>(offset);
    else if (index == 0)
        return w.template first<Part>(offset);
    else if (index + 1 == Count)
        return w.template last<Part>(offset);
    else
        return w.template middle<Part>(offset);
}
template <class E, class Parent>
void storeLogical32(E* output, const Parent& snapshot, int count)
{
    using Leaf = pto::ElementTile<E, 32>;
    pto::TileReader reader(snapshot);
    for (int first = 0; first < count; first += 32) {
        const int valid = std::min(32, count - first);
        pto::global_tensor<E, pto::RowMajor<pto::DYNAMIC, 1>> dst(output + first, valid, 1, 1);
        pto::TSTORE(dst, reader.template read<Leaf>(first / 32, valid, 1));
    }
}
} // namespace bench_ptoc
using namespace pto;

#endif // LINX_SUPERNPUBENCH_BRIDGE_BENCHMARK_PTOC_HPP_
