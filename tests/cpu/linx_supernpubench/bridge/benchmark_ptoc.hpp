/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once
#include <common/pto_tileop.hpp>
namespace bench_ptoc {
inline void writeFinisher(uint32_t value)
{
    if ((value & 0xffffu) != 0x5555u)
        throw std::runtime_error("SuperNPUBench test-finisher reported failure");
}
template <class E, class S>
using Rebind = pto::Tile<
    S::Loc, E, S::Rows, S::Cols, S::BFractal, S::ValidRow, S::ValidCol, S::SFractal, S::SFractalSize, S::PadVal,
    S::Compact>;
template <class E, class S>
auto bits_copy(const S& src)
{
    auto out = pto::linx_cpu::shapeValue<Rebind<E, S>>(src.GetValidRow(), src.GetValidCol());
    pto::TMOV(out, pto::reinterpret_tile<E>(src));
    return out;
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
