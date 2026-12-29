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
// LXT1..4 use physical indices 1..4 and benchmark ranks 0..3.
inline unsigned matrixRank()
{
    const auto tid = pto::get_thread_idx();
#if __has_include(<pto/cpu/linx/block_runtime.hpp>)
    if (pto::linx_cpu::inBlock() && tid)
        return tid - 1;
#endif
    return tid;
}
inline void synchronize() { pto::linx_cpu::syncCore(); }

// A column reduction on SMT0 produces a row per occupied M-bank. The
// original 16-row fixtures check a single row. Recompact the four partial
// rows through private STREG for the second, single-bank reduction.
template <bool Maximum, class D, class S>
void columnReduction(D& dst, S& src)
{
    using T = typename S::DType;
    constexpr int pitch = S::Cols;
    constexpr int cols = S::ValidCol;
    using Rows = pto::Tile<pto::Location::Vec, T, 16, pitch, pto::BLayout::RowMajor, 4, cols>;
    using Total = pto::Tile<pto::Location::Vec, T, 16, pitch, pto::BLayout::RowMajor, 1, cols>;
    Rows partial, compact;
    Total total;
    pto::SharedTile<pto::Tile<pto::Location::Vec, T, 4, pitch, pto::BLayout::RowMajor, 4, cols>> tmp;
    auto reduce = [](auto& out, auto& in) {
        if constexpr (Maximum)
            pto::TCOLMAX(out, in);
        else
            pto::TCOLSUM(out, in);
    };
    reduce(partial, src);
    pto::TMOV(tmp, partial);
    pto::TMOV(compact, tmp);
    reduce(total, compact);
    pto::TMOV(dst, total);
}

template <bool Rows, typename D, typename T>
void axisIndex(D& dst, T base)
{
    using namespace pto::linx_cpu;
    produce(dst, validCols(dst), validRows(dst), [&](auto r, auto c) {
        return scalarBits(encode<dtype_t<D>>(number(base) + int64_t(Rows ? r : c)));
    });
}
// Packed parameter words consumed by BSTART.TIMG2COL.  The bit layout is
// defined by PTO-BSTART-TIMG2COL-PARAMS-001; keeping the words opaque here
// prevents the API from duplicating the architectural field packing.
struct ImageParams {
    uint64_t param0 = 0;
    uint64_t param1 = 0;
    uint64_t param2 = 0;
};

// PTO-BSTART-TIMG2COL-PARAMS-001.  Keep ImageParams ABI-compatible as
// three opaque words, but expose the normative decode here so wrappers can
// reject malformed runtime parameters before emitting the bundle.
struct TIMG2COLDecodedParams {
    uint32_t input_h;
    uint32_t input_w;
    uint32_t cin;
    uint32_t kernel_h;
    uint32_t kernel_w;
    uint32_t pad_top;
    uint32_t pad_left;
    uint32_t pad_bottom;
    uint32_t pad_right;
    uint32_t dilation_h;
    uint32_t dilation_w;
    uint32_t conv_stride_h;
    uint32_t conv_stride_w;
    uint32_t param_version;
    uint32_t extension_class;
    uint64_t row_start;
    uint64_t col_start;
};

constexpr TIMG2COLDecodedParams decode_timg2col_params(ImageParams p)
{
    return {
        static_cast<uint32_t>(p.param0 & 0xffff),
        static_cast<uint32_t>((p.param0 >> 16) & 0xffff),
        static_cast<uint32_t>((p.param0 >> 32) & 0xffff),
        static_cast<uint32_t>((p.param0 >> 48) & 0xff),
        static_cast<uint32_t>((p.param0 >> 56) & 0xff),
        static_cast<uint32_t>(p.param1 & 0xff),
        static_cast<uint32_t>((p.param1 >> 8) & 0xff),
        static_cast<uint32_t>((p.param1 >> 16) & 0xff),
        static_cast<uint32_t>((p.param1 >> 24) & 0xff),
        static_cast<uint32_t>((p.param1 >> 32) & 0x1f),
        static_cast<uint32_t>((p.param1 >> 37) & 0x1f),
        static_cast<uint32_t>((p.param1 >> 42) & 0x3f),
        static_cast<uint32_t>((p.param1 >> 48) & 0x3f),
        static_cast<uint32_t>((p.param1 >> 55) & 0xf),
        static_cast<uint32_t>((p.param1 >> 59) & 0xf),
        p.param2 & 0xffffffffULL,
        p.param2 >> 32};
}

constexpr bool is_timg2col_params_base_extension_legal(ImageParams p)
{
    return ((p.param1 >> 54) & 1) == 0 && ((p.param1 >> 63) & 1) == 0 && ((p.param1 >> 55) & 0xff) == 0;
}

constexpr bool is_timg2col_params_base_legal(ImageParams p)
{
    const auto d = decode_timg2col_params(p);
    return d.input_h != 0 && d.input_w != 0 && d.cin != 0 && d.kernel_h != 0 && d.kernel_w != 0 && d.dilation_h != 0 &&
           d.dilation_w != 0 && d.conv_stride_h != 0 && d.conv_stride_w != 0 && d.param_version == 0 &&
           d.extension_class == 0 && is_timg2col_params_base_extension_legal(p);
}

template <pto::LayoutCvtEnum Order, unsigned mask, typename D, typename G>
void imageToColumn(D& dst, const G& src, ImageParams params)
{
    using namespace pto;
    using namespace pto::linx_cpu;
    if (skipSharedProducer(dst, mask))
        return;
    const auto p = decode_timg2col_params(params);
    require(is_timg2col_params_base_legal(params), "invalid TIMG2COL parameter words");
    const int64_t hout =
        (int64_t(p.input_h) + p.pad_top + p.pad_bottom - (p.kernel_h - 1) * p.dilation_h - 1) / p.conv_stride_h + 1;
    const int64_t wout =
        (int64_t(p.input_w) + p.pad_left + p.pad_right - (p.kernel_w - 1) * p.dilation_w - 1) / p.conv_stride_w + 1;
    require(hout > 0 && wout > 0, "TIMG2COL has no output spatial positions");
    constexpr unsigned c0 = 256 / bits<dtype_t<G>>;
    const uint64_t channels = (p.cin + c0 - 1) / c0 * c0;
    const auto rows = validRows(dst);
    require(
        p.row_start + rows <= uint64_t(hout) * wout &&
            p.col_start + validCols(dst) <= p.kernel_h * p.kernel_w * channels,
        "TIMG2COL requested rectangle exceeds output shape");
    require(p.col_start % c0 == 0 && validCols(dst) % c0 == 0, "TIMG2COL K window is not C0 aligned");
    produce(
        dst, validCols(dst), rows,
        [&](auto r, auto c) {
            uint64_t expandedRow = p.row_start + r, expandedCol = p.col_start + c;
            auto kernel = expandedCol / channels, channel = expandedCol % channels;
            int64_t h = (expandedRow / wout) * p.conv_stride_h + (kernel / p.kernel_w) * p.dilation_h - p.pad_top;
            int64_t w = (expandedRow % wout) * p.conv_stride_w + (kernel % p.kernel_w) * p.dilation_w - p.pad_left;
            if (h < 0 || w < 0 || h >= p.input_h || w >= p.input_w || channel >= p.cin)
                return uint64_t{0};
            uint64_t idx =
                Order == DN2ND ? (channel * p.input_h + h) * p.input_w + w : (h * p.input_w + w) * p.cin + channel;
            return globalElement<dtype_t<G>>(src.data(), idx);
        },
        mask);
}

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
