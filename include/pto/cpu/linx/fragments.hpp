/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_FRAGMENTS_HPP
#define PTO_CPU_LINX_FRAGMENTS_HPP
#include <pto/cpu/linx/operations.hpp>
#include <iterator>
#include <utility>

namespace pto {
namespace linx_cpu {
template <class Shape>
struct Geometry {
    using DType = typename Shape::DType;
    static constexpr auto Loc = Shape::Loc, BFractal = Shape::BFractal;
    static constexpr auto SFractal = Shape::SFractal, PadVal = Shape::PadVal;
    static constexpr bool IsCubeLayout = Shape::IsCubeLayout;
    static constexpr int CubeElementBits = bits<DType>;
    static constexpr int Rows = Shape::Rows, Cols = Shape::Cols;
    static constexpr int InnerRows = Shape::InnerRows, InnerCols = Shape::InnerCols;
    static constexpr int PhysicalRows = Shape::PhysicalRows, PhysicalCols = Shape::PhysicalCols;
    static constexpr int ValidRow = Shape::ValidRow, ValidCol = Shape::ValidCol;
    static constexpr int LogicalTileBytes = Shape::LogicalTileBytes;
    int rows, cols;
    Geometry(size_t r, size_t c) : rows(r), cols(c)
    {
        require(r <= PhysicalRows && c <= PhysicalCols, "valid shape exceeds physical geometry");
    }
    int GetValidRow() const { return rows; }
    int GetValidCol() const { return cols; }
};
} // namespace linx_cpu
namespace predicate {
struct GPRMask {
    uint64_t low, high;
};
} // namespace predicate
template <class Shape>
struct PredicateTile : linx_cpu::Geometry<Shape> {
    using NumericShape = Shape;
    using PartType = PredicateTile;
    using DType = uint8_t;
    static_assert(
        Shape::BFractal == BLayout::RowMajor || Shape::BFractal == BLayout::CubeM16 ||
        Shape::BFractal == BLayout::CubeM32);
    static_assert(
        Shape::SFractal == SLayout::NoneBox && (Shape::CubeElementBits != 64 || Shape::BFractal != BLayout::CubeM16));
    static constexpr int LogicalTileBytes = Shape::round_capacity(
        Shape::BFractal == BLayout::RowMajor ?
            (Shape::Rows * Shape::Cols + 7) / 8 :
            ((Shape::Cols + 128 / Shape::PhysicalRows - 1) / (128 / Shape::PhysicalRows)) * 128);
    PredicateTile() : linx_cpu::Geometry<Shape>(std::max(Shape::ValidRow, 0), std::max(Shape::ValidCol, 0)) {}
    explicit PredicateTile(size_t r, size_t c) : linx_cpu::Geometry<Shape>(r, c) {}
    auto& data() { return storage_; }
    const auto& data() const { return storage_; }

private:
    std::array<std::byte, LogicalTileBytes> storage_{};
};
namespace linx_cpu {
template <class T>
concept PredicateShape = requires { typename T::NumericShape; };
template <class T>
struct PartOf {
    using type = T;
};
template <class T>
    requires requires { typename T::PartType; }
struct PartOf<T> {
    using type = typename T::PartType;
};
template <class T>
using part_t = typename PartOf<plain_t<T>>::type;
template <class T>
constexpr size_t cells = T::LogicalTileBytes / 128;
template <class Parent, class Part>
void checkFragment(size_t offset)
{
    static_assert(Parent::BFractal == Part::BFractal && Parent::SFractal == Part::SFractal);
    static_assert(std::is_same_v<typename Parent::DType, typename Part::DType>);
    static_assert(PredicateShape<Parent> == PredicateShape<Part>);
    if constexpr (PredicateShape<Parent>)
        static_assert(std::is_same_v<typename Parent::NumericShape::DType, typename Part::NumericShape::DType>);
    constexpr auto limit = Parent::Loc == Location::Shared ? 2048 : 512;
    static_assert(cells<Part> <= limit && cells<Parent> <= limit);
    require(offset <= cells<Parent> && cells<Part> <= cells<Parent> - offset, "fragment exceeds parent");
    if constexpr (Part::BFractal == BLayout::CubeM32 && bits<typename Part::DType> == 64)
        require(offset % 2 == 0 && cells<Part> % 2 == 0, "M32 b64 requires a CELL pair");
}

template <class Parent, class Part, class Element = typename Part::DType>
struct ReadFragment : Geometry<Part> {
    using PartType = Part;
    using DType = Element;
    static constexpr auto Loc = Parent::Loc;
    static constexpr int CubeElementBits = bits<Element>;
    const Parent& source;
    size_t offset;
    ReadFragment(const Parent& p, size_t off, size_t r, size_t c) : Geometry<Part>(r, c), source(p), offset(off)
    {
        checkFragment<Parent, Part>(off);
    }
    size_t GetRangeBase() const { return offset; }
    decltype(auto) data() const
        requires(Loc != Location::Shared)
    {
        return source.data();
    }
    auto handle() const
        requires(Loc == Location::Shared)
    {
        return source.handle();
    }
};

enum class Stage { First, Middle, Last, Single };
template <class Writer, class Part>
struct WriteFragment : Geometry<Part> {
    using PartType = Part;
    static constexpr auto Loc = Writer::ParentType::Loc;
    Writer& writer;
    size_t offset;
    Stage stage;
    bool consumed = false;
    WriteFragment(Writer& w, Stage s, size_t off, size_t r, size_t c)
        : Geometry<Part>(r, c), writer(w), offset(off), stage(s)
    {
        checkFragment<typename Writer::ParentType, Part>(off);
    }
    WriteFragment(const WriteFragment&) = delete;
};
template <class T>
concept ReadView = requires(const T& v) {
    v.source;
    v.GetRangeBase();
};
template <class T>
concept WriteView = requires(T& v) {
    v.writer;
    v.consumed;
};
template <class Part, class Owner, bool Output>
class FragmentRange {
    Owner& owner;
    size_t count;

public:
    FragmentRange(Owner& o, size_t n) : owner(o), count(n)
    {
        static_assert(Part::ValidCol != DYNAMIC && Part::ValidRow != DYNAMIC);
        require(n <= cells<typename Owner::ParentType> / cells<Part> && (!Output || n), "invalid fragment count");
    }
    struct Iterator {
        FragmentRange& range;
        size_t pos;
        auto operator*() const
        {
            auto& o = range.owner;
            auto offset = pos * cells<Part>;
            if constexpr (Output) {
                require(o.iterationIndex() == pos, "writer iterator out of sequence");
                auto stage = range.count == 1       ? Stage::Single :
                             pos == 0               ? Stage::First :
                             pos + 1 == range.count ? Stage::Last :
                                                      Stage::Middle;
                return WriteFragment<Owner, Part>(o, stage, offset, Part::ValidRow, Part::ValidCol);
            } else
                return o.template read<Part>(offset);
        }
        Iterator& operator++()
        {
            if constexpr (Output)
                require(range.owner.iterationIndex() == pos + 1, "unconsumed writer fragment");
            ++pos;
            return *this;
        }
        bool operator==(const Iterator& other) const { return &range == &other.range && pos == other.pos; }
    };
    Iterator begin() { return {*this, 0}; }
    Iterator end() { return {*this, count}; }
};
} // namespace linx_cpu
template <class Parent>
class TileReader {
    static_assert(is_tile_data_v<Parent> || is_shared_tile_v<Parent> || linx_cpu::PredicateShape<Parent>);
    const Parent& parent;

public:
    using ParentType = Parent;
    explicit TileReader(const Parent& p) : parent(p) {}
    TileReader(Parent&&) = delete;
    TileReader(const Parent&&) = delete;
    template <class Part>
    auto read(size_t offset, size_t rows, size_t cols) const
    {
        return linx_cpu::ReadFragment<Parent, Part>(parent, offset, rows, cols);
    }
    template <class Part>
    auto read(size_t offset) const
        requires(Part::ValidRow >= 0 && Part::ValidCol >= 0)
    {
        return read<Part>(offset, Part::ValidRow, Part::ValidCol);
    }
    template <class Part>
    auto fragments(size_t count) const
    {
        return linx_cpu::FragmentRange<Part, const TileReader, false>(*this, count);
    }
};

namespace linx_cpu {
template <class Parent>
void publishFragments(
    Parent& parent, unsigned mask, const std::vector<bool>& submitted, const std::vector<bool>& covered, bool first,
    bool last, size_t unit = 128)
{
    auto& storage = sharedStorage.at(parent.handle());
    if (!currentCore || std::has_single_bit(mask)) {
        if (last) {
            require(
                std::all_of(covered.begin(), covered.end(), [](bool v) { return v; }), "incomplete Shared coverage");
            publishShared(parent, mask, true);
        }
        return;
    }
    auto& core = *currentCore;
    std::lock_guard lock(core.mutex);
    const auto pe = threadIndex();
    unsigned participants = 0;
    for (unsigned i = 0; i < 4; ++i)
        if (mask & (8u >> i))
            participants |= 1u << i;
    require((participants & ~core.activeMask) == 0, "Shared writer needs all selected PEs");
    if (!storage.pending) {
        auto index = core.sharedSequence[mask][pe]++;
        storage.pending = &core.sharedExchanges[{mask, index}];
        storage.context = &core;
        storage.participants = participants;
    }
    auto& exchange = *storage.pending;
    require(storage.participants == participants, "Shared writer mask changed within generation");
    if (exchange.result.empty()) {
        exchange.result.resize(storage.payload.size());
        exchange.cells.resize(submitted.size());
    }
    require(
        exchange.result.size() == storage.payload.size() && exchange.cells.size() == submitted.size(),
        "inconsistent Shared parent geometry");
    if (participants & (1u << pe)) {
        exchange.arrived |= 1u << pe;
        exchange.init |= first;
        exchange.last |= last;
        for (size_t i = 0; i < submitted.size(); ++i)
            if (submitted[i]) {
                require(!exchange.cells[i], "overlapping Shared submissions");
                std::copy_n(storage.payload.begin() + unit * i, unit, exchange.result.begin() + unit * i);
                exchange.cells[i] = true;
            }
        if (exchange.arrived == participants && exchange.init && exchange.last &&
            std::all_of(exchange.cells.begin(), exchange.cells.end(), [](bool v) { return v; })) {
            exchange.ready = true;
            core.changed.notify_all();
        }
    }
    storage.published = true;
}
template <class T>
auto shapeValue(size_t rows, size_t cols)
{
    require(
        rows <= T::PhysicalRows && cols <= T::PhysicalCols && (T::ValidRow == DYNAMIC || rows == T::ValidRow) &&
            (T::ValidCol == DYNAMIC || cols == T::ValidCol),
        "invalid writer parent shape");
    if constexpr (is_shared_tile_v<T>)
        return T(shapeValue<typename T::LocalTileType>(rows, cols));
    else if constexpr (PredicateShape<T> || (T::ValidRow == DYNAMIC && T::ValidCol == DYNAMIC))
        return T(rows, cols);
    else if constexpr (T::ValidRow == DYNAMIC)
        return T(rows);
    else if constexpr (T::ValidCol == DYNAMIC)
        return T(cols);
    else
        return T{};
}

template <class Part>
struct FragmentStorage : Geometry<Part> {
    using PartType = Part;
    static constexpr auto Loc = Location::Vec;
    using Geometry<Part>::Geometry;
    std::array<std::byte, Part::LogicalTileBytes> storage{};
    auto& data() { return storage; }
    const auto& data() const { return storage; }
};
} // namespace linx_cpu
template <class Parent>
class TileWriter {
    static_assert(is_tile_data_v<Parent> || is_shared_tile_v<Parent> || linx_cpu::PredicateShape<Parent>);
    using Stage = linx_cpu::Stage;
    Parent parent;
    std::vector<bool> coverage;
    size_t writes = 0;
    bool complete = false, finished = false;

public:
    using ParentType = Parent;
    TileWriter()
        requires(Parent::ValidRow >= 0 && Parent::ValidCol >= 0)
        : TileWriter(Parent::ValidRow, Parent::ValidCol)
    {}
    TileWriter(size_t r, size_t c) : parent(linx_cpu::shapeValue<Parent>(r, c)), coverage(linx_cpu::cells<Parent>) {}
    TileWriter(const TileWriter&) = delete;
    TileWriter(TileWriter&&) = delete;
    size_t iterationIndex() const { return writes; }
    auto parentShape() const { return std::pair{size_t(parent.GetValidRow()), size_t(parent.GetValidCol())}; }
#define PTO_LINX_WRITER_STAGE(method, phase)                                              \
    template <class Part>                                                                 \
    auto method(size_t off, size_t r, size_t c)                                           \
    {                                                                                     \
        return linx_cpu::WriteFragment<TileWriter, Part>(*this, Stage::phase, off, r, c); \
    }                                                                                     \
    template <class Part>                                                                 \
    auto method(size_t off)                                                               \
        requires(Part::ValidRow >= 0 && Part::ValidCol >= 0)                              \
    {                                                                                     \
        return method<Part>(off, Part::ValidRow, Part::ValidCol);                         \
    }
    PTO_LINX_WRITER_STAGE(first, First)
    PTO_LINX_WRITER_STAGE(middle, Middle)
    PTO_LINX_WRITER_STAGE(last, Last)
    PTO_LINX_WRITER_STAGE(single, Single)
#undef PTO_LINX_WRITER_STAGE
    template <class Part>
    auto fragments(size_t count)
    {
        return linx_cpu::FragmentRange<Part, TileWriter, true>(*this, count);
    }
    template <class Part, class F>
    void write(linx_cpu::WriteFragment<TileWriter, Part>& out, unsigned mask, F&& fn)
    {
        using namespace linx_cpu;
        require(!out.consumed && !finished && !complete, "writer descriptor already closed");
        const bool first = out.stage == Stage::First || out.stage == Stage::Single;
        const bool last = out.stage == Stage::Last || out.stage == Stage::Single;
        if constexpr (Parent::Loc != Location::Shared)
            require(first == (writes == 0), "invalid Local writer stage");
        auto begin = coverage.begin() + out.offset, end = begin + cells<Part>;
        require(std::find(begin, end, true) == end, "overlapping writer fragments");
        auto next = coverage;
        std::fill(next.begin() + out.offset, next.begin() + out.offset + cells<Part>, true);
        if constexpr (Parent::Loc != Location::Shared)
            if (last) {
                auto gap = std::find(next.begin(), next.end(), false);
                require(std::find(gap, next.end(), true) == next.end(), "incomplete writer prefix");
            }
        FragmentStorage<Part> result(out.rows, out.cols);
        if constexpr (Parent::Loc == Location::Shared) {
            if (mask & (8u >> threadIndex()))
                fn(result);
            if (!writes)
                prepareDestination(parent);
        } else
            fn(result);
        auto target = [&] {
            if constexpr (Parent::Loc == Location::Shared)
                return sharedStorage.at(parent.handle()).payload.data();
            else
                return bytes(parent);
        }();
        std::memcpy(target + 128 * out.offset, result.data().data(), Part::LogicalTileBytes);
        coverage.swap(next);
        ++writes;
        complete = last;
        out.consumed = true;
        if constexpr (Parent::Loc == Location::Shared) {
            std::vector<bool> submitted(coverage.size());
            std::fill(submitted.begin() + out.offset, submitted.begin() + out.offset + cells<Part>, true);
            publishFragments(parent, mask, submitted, coverage, first, last);
        }
    }
    template <LayoutCvtEnum Order, class Part, class G>
    void image(linx_cpu::WriteFragment<TileWriter, Part>& out, const G& src, TIMG2COLParams params)
    {
        using namespace linx_cpu;
        static_assert(
            Parent::Loc == Location::Shared && Parent::BFractal == BLayout::RowMajor && Part::Cols == Parent::Cols);
        static_assert(std::is_same_v<dtype_t<Parent>, dtype_t<G>>);
        const auto pe = threadIndex();
        const Stage phase = pe == 0 ? Stage::First : pe == 3 ? Stage::Last : Stage::Middle;
        require(
            currentCore && currentCore->activeMask == 15 && !writes && !finished && !out.consumed && out.offset == 0 &&
                out.stage == phase,
            "invalid four-PE image writer stage");
        const size_t rows = validRows(parent), cols = validCols(parent), shard = rows <= 64 ? 16 : 32;
        require(rows && rows <= 128 && is_timg2col_params_base_legal(params), "invalid shared image parameters");
        const size_t origin = std::min(rows, pe * shard), active = std::min(rows - origin, shard);
        const size_t rowBytes = Parent::Cols * bits<dtype_t<Parent>> / 8;
        require(
            rowBytes % 32 == 0 && active * rowBytes <= size_t(Part::LogicalTileBytes), "image writer stripe geometry");
        FragmentStorage<Part> scratch(active, cols);
        if (active) {
            require(origin <= UINT32_MAX - uint32_t(params.param2), "image row window overflows");
            params.param2 += origin;
            imageToColumn<Order>(scratch, src, params, active, 15, false);
        }
        prepareDestination(parent);
        auto& storage = sharedStorage.at(parent.handle());
        const size_t begin = origin * rowBytes, end = begin + active * rowBytes;
        require(end <= storage.payload.size(), "image writer exceeds parent");
        if (active)
            std::memcpy(storage.payload.data() + begin, scratch.data().data(), end - begin);
        std::vector<bool> stripes(storage.payload.size() / 32);
        std::fill(stripes.begin() + begin / 32, pe == 3 ? stripes.end() : stripes.begin() + end / 32, true);
        ++writes;
        out.consumed = true;
        complete = true;
        publishFragments(parent, 15, stripes, stripes, pe == 0, pe == 3, 32);
    }
    Parent finish()
    {
        linx_cpu::require(
            !finished && (Parent::Loc == Location::Shared ? writes != 0 : complete), "writer has no completed result");
        if constexpr (Parent::Loc == Location::Shared) {
            auto& storage = linx_cpu::sharedStorage.at(parent.handle());
            if (storage.pending) {
                std::lock_guard lock(storage.context->mutex);
                storage.pending->closed |= 1u << linx_cpu::threadIndex();
                storage.context->changed.notify_all();
                linx_cpu::require(
                    storage.pending->ready || (storage.pending->closed & storage.participants) != storage.participants,
                    "incomplete Shared generation");
            } else
                linx_cpu::require(complete, "incomplete single-PE Shared writer");
        }
        finished = true;
        return std::move(parent);
    }
};

template <class O>
using element_type_t = typename std::remove_cvref_t<O>::DType;
template <class O>
constexpr bool is_cube_layout_v = std::remove_cvref_t<O>::IsCubeLayout;
template <class O>
concept Readable = !linx_cpu::PredicateShape<linx_cpu::part_t<O>> &&
                   (is_tile_data_v<linx_cpu::plain_t<O>> ||
                    (linx_cpu::ReadView<linx_cpu::plain_t<O>> && linx_cpu::plain_t<O>::Loc != Location::Shared));
template <class O>
concept Writable = !std::is_const_v<std::remove_reference_t<O>> && !linx_cpu::PredicateShape<linx_cpu::part_t<O>> &&
                   ((is_tile_data_v<linx_cpu::plain_t<O>> && std::is_lvalue_reference_v<O>) ||
                    (linx_cpu::WriteView<linx_cpu::plain_t<O>> && linx_cpu::plain_t<O>::Loc != Location::Shared));
template <class O>
concept SharedReadable = is_shared_tile_v<linx_cpu::plain_t<O>> ||
                         (linx_cpu::ReadView<linx_cpu::plain_t<O>> && linx_cpu::plain_t<O>::Loc == Location::Shared);
template <class O>
concept SharedAssemblyOutput =
    linx_cpu::WriteView<linx_cpu::plain_t<O>> && linx_cpu::plain_t<O>::Loc == Location::Shared;
template <class O>
concept SharedWritable =
    !std::is_const_v<std::remove_reference_t<O>> &&
    (SharedAssemblyOutput<O> || (is_shared_tile_v<linx_cpu::plain_t<O>> && std::is_lvalue_reference_v<O>));
template <class O>
concept PredicateReadable = linx_cpu::PredicateShape<linx_cpu::part_t<O>> &&
                            (linx_cpu::ReadView<linx_cpu::plain_t<O>> ||
                             (linx_cpu::PredicateShape<linx_cpu::plain_t<O>> && std::is_lvalue_reference_v<O>));
template <class O>
concept PredicateWritable =
    !std::is_const_v<std::remove_reference_t<O>> && linx_cpu::PredicateShape<linx_cpu::part_t<O>> &&
    (linx_cpu::WriteView<linx_cpu::plain_t<O>> ||
     (linx_cpu::PredicateShape<linx_cpu::plain_t<O>> && std::is_lvalue_reference_v<O>));
template <class G>
concept GlobalMemoryView = requires(const G& g) {
    g.data();
    g.GetStrideBytes(3);
    typename G::DType;
};
template <class M>
concept IndexedMaskReadable =
    (Readable<M> && std::is_same_v<element_type_t<M>, uint8_t>) || (PredicateReadable<M> && is_cube_layout_v<M>);
namespace linx_cpu {
// const-reference parameters deduce a value type; forwarding-reference
// instruction parameters also check the value category of their actual input.
template <class... O>
constexpr void checkBorrow()
{
    static_assert(
        ((!is_tile_data_v<plain_t<O>> || std::is_lvalue_reference_v<O>) && ...),
        "a complete input Tile must be a live lvalue");
}
} // namespace linx_cpu
// The const-reference CUBE-to-Shared transport borrows a complete Local Tile.
template <int PEMask, SharedWritable D, class S>
    requires(is_tile_data_v<linx_cpu::plain_t<S>> && !std::is_lvalue_reference_v<S>)
void TMOV_CUBE_TO_SHARED_ND(D&&, S&&) = delete;
template <class NewDType, Readable S>
auto reinterpret_tile(S&& src)
{
    linx_cpu::checkBorrow<S>();
    static_assert(linx_cpu::bits<NewDType> == linx_cpu::bits<element_type_t<S>>);
    using Part = linx_cpu::part_t<S>;
    if constexpr (linx_cpu::ReadView<linx_cpu::plain_t<S>>)
        return linx_cpu::ReadFragment<std::remove_cvref_t<decltype(src.source)>, Part, NewDType>(
            src.source, src.offset, src.rows, src.cols);
    else
        return linx_cpu::ReadFragment<Part, Part, NewDType>(src, 0, src.GetValidRow(), src.GetValidCol());
}
namespace linx_cpu {
template <class D, class F>
void output(D& dst, F&& fn, unsigned mask = 15)
{
    if constexpr (WriteView<D>)
        dst.writer.write(dst, mask, std::forward<F>(fn));
    else {
        static_assert(D::LogicalTileBytes <= (D::Loc == Location::Shared ? 262144 : 65536));
        fn(dst);
    }
}
} // namespace linx_cpu
} // namespace pto
#endif
