/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_VECTOR_HPP
#define PTO_CPU_LINX_VECTOR_HPP
#include <pto/cpu/linx/fragments.hpp>
namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
enum LinxRMode { LINX_RNONE, LINX_RNE, LINX_RTZ, LINX_RDN, LINX_RUP, LINX_RNA, LINX_RTO, LINX_RHB };
enum class TmaPadValue { Zero, Max, Min, Null };
inline unsigned get_thread_idx() { return linx_cpu::threadIndex(); }
inline unsigned get_thread_id() { return get_thread_idx(); }
namespace linx_cpu {
template <int Op, class T>
constexpr bool arithmeticType()
{
    constexpr auto t = code<T>;
    constexpr bool fp = t == 0 || t == 1 || t == 4 || t == 5;
    constexpr bool ext = fp || t == 2 || t == 3 || t == 7 || t == 8;
    constexpr bool integer = std::is_integral_v<T> && !std::is_same_v<T, bool>;
    if constexpr (Op == 0 || Op == 3 || Op == 15)
        return integer || ext;
    if constexpr (Op == 1 || Op == 11 || Op == 12)
        return integer || fp;
    if constexpr (Op == 2 || Op == 4)
        return (integer && sizeof(T) >= 2) || fp;
    if constexpr (Op == 17)
        return fp || (integer && (std::is_signed_v<T> || sizeof(T) == 8));
    if constexpr (Op == 23)
        return fp || (integer && (sizeof(T) == 8 || (std::is_signed_v<T> && sizeof(T) == 4)));
    if constexpr (Op == 18)
        return ext;
    if constexpr (Op == 29 || (Op >= 19 && Op <= 22))
        return fp;
    return integer;
}
template <class... T>
constexpr void vectorLayout()
{
    static_assert(
        (((plain_t<T>::BFractal == BLayout::RowMajor || plain_t<T>::BFractal == BLayout::CubeM16 ||
           plain_t<T>::BFractal == BLayout::CubeM32) &&
          plain_t<T>::SFractal == SLayout::NoneBox) &&
         ...));
    static_assert(((plain_t<T>::LogicalTileBytes <= 65536) && ...));
}
template <int Op, class D, class S, class... T>
constexpr void arithmeticOperands()
{
    vectorLayout<D, S, T...>();
    static_assert(
        ((plain_t<S>::BFractal == plain_t<T>::BFractal) && ...) && plain_t<D>::BFractal == plain_t<S>::BFractal);
    static_assert((std::is_same_v<element_type_t<S>, element_type_t<T>> && ...));
    static_assert(arithmeticType<Op, element_type_t<S>>());
    static_assert(
        std::is_same_v<element_type_t<D>, element_type_t<S>> ||
        (Op == 29 && std::is_same_v<element_type_t<D>, float> && sizeof(element_type_t<S>) == 2));
}
template <int Op, class D, class A, class B>
void logical(D& dst, A& a, B& b, unsigned cols, unsigned rows, unsigned pitch)
{
    using DA = part_t<A>;
    using DB = part_t<B>;
    constexpr bool pa = PredicateShape<DA>, pb = PredicateShape<DB>;
    static_assert((!pa || DA::IsCubeLayout) && (!pb || DB::IsCubeLayout));
    static_assert(
        (pa || std::is_same_v<element_type_t<A>, uint8_t>) && (pb || std::is_same_v<element_type_t<B>, uint8_t>));
    if constexpr (pa && pb)
        static_assert(std::is_same_v<typename part_t<D>::NumericShape::DType, uint8_t>);
    else
        static_assert(std::is_same_v<element_type_t<D>, uint8_t>);
    cols = cols ? cols : validCols(a);
    rows = rows ? rows : validRows(a);
    dimensions<D>(cols, rows, pitch);
    produce(
        dst, cols, rows,
        [&](auto r, auto c) {
            auto lhs = readBits(a, r, c, pitch ? pitch : A::Cols), rhs = readBits(b, r, c, pitch ? pitch : B::Cols);
            if constexpr (pa)
                require(lhs <= 1, "noncanonical predicate byte");
            if constexpr (pb)
                require(rhs <= 1, "noncanonical predicate byte");
            return Op == 6 ? lhs & rhs : Op == 7 ? lhs | rhs : lhs ^ rhs;
        },
        15, true, false, pitch ? pitch : D::Cols);
}
template <class D, class A, class B>
void selectWords(D& dst, predicate::GPRMask mask, bool two, A& a, B& b)
{
    static_assert(A::IsCubeLayout && A::BFractal != BLayout::CubeN8);
    constexpr auto rowBits = A::BFractal == BLayout::CubeM16 ? 16 : 32;
    require(
        (bits<dtype_t<A>> == 8) == two && validCols(a) <= int((two ? 128 : 64) / rowBits), "GPR mask width mismatch");
    produce(dst, validCols(a), validRows(a), [&](auto r, auto c) {
        auto bit = c * rowBits + r;
        return ((bit < 64 ? mask.low : mask.high) >> (bit % 64)) & 1 ? readBits(a, r, c) : readBits(b, r, c);
    });
}
} // namespace linx_cpu
namespace linx_cpu {
template <int Mask, class D, class Desc, class G>
void loadShared(D& d, Desc& desc, const G& src)
{
    if constexpr (WriteView<Desc>) {
        using Parent = typename std::remove_reference_t<decltype(desc.writer)>::ParentType;
        constexpr auto elementBits = bits<dtype_t<D>>;
        constexpr size_t parentLanes = Parent::LogicalTileBytes * 8 / elementBits;
        constexpr size_t partLanes = D::LogicalTileBytes * 8 / elementBits;
        const auto start = std::has_single_bit(unsigned(Mask)) ? 0 : parentLanes * threadIndex() / 4;
        const auto count = std::has_single_bit(unsigned(Mask)) ? partLanes : std::min(partLanes, parentLanes / 4);
        const auto [rows, cols] = desc.writer.parentShape();
        checkTransferShape(src, rows, cols);
        for (size_t lane = 0; lane < count && start + lane < parentLanes; ++lane) {
            const auto r = (start + lane) / Parent::PhysicalCols, c = (start + lane) % Parent::PhysicalCols;
            if (r < rows && c < cols)
                writeBits(d, lane / D::PhysicalCols, lane % D::PhysicalCols, readGlobal(src, r, c));
        }
    } else
        load<Mask>(d, src);
}
template <int Mask, class D, class S>
void moveShared(D& d, const S& src)
{
    if constexpr (D::Loc == Location::Shared)
        copy(d, src, Mask);
    else
        produce(d, validCols(d), validRows(d), [&](auto r, auto c) { return readBits(src, r, c); });
}
} // namespace linx_cpu
template <int PEMask = 15, Writable D, Readable S>
void GMOV(D&& dst, uint64_t peer_tid, S&& src)
{
    static_assert(
        PEMask == 0 || PEMask == 1 || PEMask == 2 || PEMask == 4 || PEMask == 8 || PEMask == 12 || PEMask == 14 ||
        PEMask == 15);
    linx_cpu::checkBorrow<S>();
    if constexpr (PEMask != 0) {
        using Destination = linx_cpu::part_t<D>;
        using Source = linx_cpu::part_t<S>;
        static_assert(
            Destination::Loc == Location::Vec && Source::Loc == Location::Vec, "GMOV requires Local Vec operands");
        static_assert(std::is_same_v<element_type_t<D>, element_type_t<S>>, "GMOV requires matching element types");
        static_assert(
            Destination::BFractal == Source::BFractal && Destination::SFractal == Source::SFractal &&
                Destination::SFractalSize == Source::SFractalSize &&
                Destination::LogicalTileBytes == Source::LogicalTileBytes &&
                Destination::PhysicalRows == Source::PhysicalRows && Destination::PhysicalCols == Source::PhysicalCols,
            "GMOV requires matching physical geometry and capacity");
        static_assert(
            Destination::SFractal == SLayout::NoneBox &&
                (Destination::BFractal == BLayout::RowMajor || Destination::BFractal == BLayout::CubeM16 ||
                 Destination::BFractal == BLayout::CubeM32),
            "unsupported GMOV layout");
        static_assert(
            is_gmov_type_code(linx_cpu::code<element_type_t<D>>) ||
                linx_cpu::code<element_type_t<D>> == linx_cpu::type_fp64 ||
                linx_cpu::code<element_type_t<D>> == linx_cpu::type_int64 ||
                linx_cpu::code<element_type_t<D>> == linx_cpu::type_uint64,
            "unsupported GMOV dtype");
        static_assert(
            linx_cpu::bits<element_type_t<D>> != 64 || Destination::BFractal != BLayout::CubeM16,
            "GMOV b64 requires RowMajor or CUBE_M32");
        linx_cpu::require(
            dst.GetValidRow() == src.GetValidRow() && dst.GetValidCol() == src.GetValidCol(),
            "GMOV requires matching valid shapes");
        linx_cpu::output(dst, [&](auto& out) { linx_cpu::groupMove<PEMask>(out, peer_tid, src); });
    }
}
template <Writable D, Readable S>
void TABS(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<15, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<15>(out, src); });
}
template <Writable D, Readable A, Readable B>
void TADD(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<0, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<0>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TADDS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<0, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<0>(out, src, s); });
}
template <Writable D, Readable A, Readable B>
void TAND(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<6, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<6>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <PredicateWritable D, PredicateReadable A, PredicateReadable B>
void TAND(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<6>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, PredicateReadable A, Readable B>
void TAND(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<B>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<6>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable A, PredicateReadable B>
void TAND(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<6>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TANDS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<6, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<6>(out, src, s); });
}
template <Writable D, typename T, int descending = 0>
void TCI(D&& dst, T s)
{
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::sequence<descending>(out, s); });
}
template <CmpMode Mode, PredicateWritable D, Readable A, Readable B>
void TCMP(D&& dst, A&& src0, B&& src1)
{
    static_assert(is_valid_cmp_mode(Mode));
    linx_cpu::checkBorrow<A, B>();
    static_assert(std::is_same_v<typename linx_cpu::part_t<D>::NumericShape::DType, element_type_t<A>>);
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::compare<Mode>(out, src0, src1); });
}
template <CmpMode Mode, PredicateWritable D, Readable S>
void TCMPS(D&& dst, S&& src, element_type_t<S> s)
{
    static_assert(is_valid_cmp_mode(Mode));
    linx_cpu::checkBorrow<S>();
    static_assert(std::is_same_v<typename linx_cpu::part_t<D>::NumericShape::DType, element_type_t<S>>);
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::compareScalar<Mode>(out, src, s); });
}
template <CmpMode Mode, bool High = false, Readable S>
uint64_t TCMPS(S&& src, element_type_t<S> s)
{
    static_assert(is_valid_cmp_mode(Mode));
    linx_cpu::checkBorrow<S>();
    uint64_t result;
    linx_cpu::assignCompareGpr<Mode, High>(result, src, s);
    return result;
}
template <Writable D, Readable S>
void TCOLARGMAX(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    static_assert(std::is_same_v<element_type_t<D>, uint32_t>);
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<92>(out, src); });
}
template <Writable D, Readable S>
void TCOLARGMIN(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    static_assert(std::is_same_v<element_type_t<D>, uint32_t>);
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<93>(out, src); });
}
template <Writable D, Readable S>
void TCOLEXPAND(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::expand<false, 0>(out, src); });
}
template <Writable D, Readable A, Readable B>
void TCOLEXPANDADD(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<0, false, 0>(out, src0, src1); });
}
template <Writable D, Readable A, Readable B>
void TCOLEXPANDDIV(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<3, false, 0>(out, src0, src1); });
}
template <Writable D, Readable A, Readable B>
void TCOLEXPANDEXPDIF(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<29, false, 0>(out, src0, src1); });
}
template <Writable D, Readable A, Readable B>
void TCOLEXPANDMAX(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<11, false, 0>(out, src0, src1); });
}
template <Writable D, Readable A, Readable B>
void TCOLEXPANDMIN(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<12, false, 0>(out, src0, src1); });
}
template <Writable D, Readable A, Readable B>
void TCOLEXPANDMUL(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<2, false, 0>(out, src0, src1); });
}
template <Writable D, Readable A, Readable B>
void TCOLEXPANDSUB(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<1, false, 0>(out, src0, src1); });
}
template <Writable D, Readable S>
void TCOLMAX(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<81>(out, src); });
}
template <Writable D, Readable S>
void TCOLMIN(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<82>(out, src); });
}
template <Writable D, Readable S>
void TCOLPROD(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<83>(out, src); });
}
template <Writable D, Readable S>
void TCOLSUM(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<80>(out, src); });
}
template <int RMode = LINX_RNONE, Writable D, Readable S>
void TCVT(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    using Destination = linx_cpu::part_t<D>;
    using Source = linx_cpu::part_t<S>;
    static_assert(RMode >= LINX_RNONE && RMode <= LINX_RHB);
    static_assert(is_legal_tcvt_datatype_pair(linx_cpu::code<element_type_t<S>>, linx_cpu::code<element_type_t<D>>));
    static_assert(
        is_legal_tcvt_rounding_mode(RMode, linx_cpu::code<element_type_t<S>>, linx_cpu::code<element_type_t<D>>));
    static_assert(
        Destination::BFractal != BLayout::CubeN8 && Source::BFractal != BLayout::CubeN8 &&
        Destination::BFractal == Source::BFractal && Destination::SFractal == SLayout::NoneBox &&
        Source::SFractal == SLayout::NoneBox);
    static_assert(
        Destination::IsCubeLayout || (Destination::Rows == Source::Rows && Destination::Cols == Source::Cols));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::convert<RMode>(out, src); });
}
template <Writable D, Readable A, Readable B>
void TDIV(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<3, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<3>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TDIVS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<3, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<3>(out, src, s); });
}
template <Writable D, Readable S>
void TEXP(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<18, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<18>(out, src); });
}
template <Writable D>
void TEXPANDS(
    D&& dst, element_type_t<D> s, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::fillDimensions(out, s, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable A, Readable B>
void TEXPDIF(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<29, D, A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::binary<29>(out, src0, src1); });
}
template <Writable D, Readable A, Readable B, Readable C>
void TFMA(D&& dst, A&& src0, B&& src1, C&& src2)
{
    linx_cpu::checkBorrow<A, B, C>();
    static_assert(
        linx_cpu::arithmeticType<29, element_type_t<A>>() ||
        (std::is_integral_v<element_type_t<A>> && sizeof(element_type_t<A>) == 8));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::fma(out, src0, src1, src2); });
}
template <Writable D, Readable S, Readable I>
void TGATHER(D&& dst, S&& src, I&& off)
{
    linx_cpu::checkBorrow<S, I>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::gather(out, src, off); });
}
template <Writable D>
void TGPR2T(D&& dst, uint64_t gpr0, uint64_t gpr1, uint64_t gpr2, uint64_t gpr3)
{
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::gprToTile(out, gpr0, gpr1, gpr2, gpr3); });
}
template <Writable D, Readable S>
void TLEA(D&& dst, S&& src, unsigned element_bits)
{
    linx_cpu::checkBorrow<S>();
    static_assert(
        std::is_integral_v<element_type_t<S>> && (sizeof(element_type_t<S>) == 4 || sizeof(element_type_t<S>) == 8) &&
        std::is_integral_v<element_type_t<D>> && sizeof(element_type_t<D>) == 8 &&
        std::is_signed_v<element_type_t<S>> == std::is_signed_v<element_type_t<D>>);
    static_assert(
        linx_cpu::plain_t<D>::BFractal == linx_cpu::plain_t<S>::BFractal &&
        (linx_cpu::plain_t<D>::BFractal == BLayout::RowMajor || linx_cpu::plain_t<D>::BFractal == BLayout::CubeM32));
    linx_cpu::require(
        element_bits == 8 || element_bits == 16 || element_bits == 32 || element_bits == 64,
        "invalid TLEA element width");
    linx_cpu::output(dst, [&](auto& out) {
        linx_cpu::shape(out);
        linx_cpu::shape(src);
        linx_cpu::require(
            out.GetValidRow() == src.GetValidRow() && out.GetValidCol() == src.GetValidCol(),
            "TLEA requires matching source and destination valid shapes");
        linx_cpu::produce(out, src.GetValidCol(), src.GetValidRow(), [&](auto r, auto c) {
            return uint64_t(linx_cpu::read(src, r, c)) * (element_bits / 8);
        });
    });
}
template <Writable D, Readable S>
void TLOG(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<19, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<19>(out, src); });
}
template <Writable D, Readable A, Readable B>
void TMAX(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<11, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<11>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TMAXS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<11, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<11>(out, src, s); });
}
template <Writable D, Readable A, Readable B>
void TMIN(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<12, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<12>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TMINS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<12, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<12>(out, src, s); });
}
template <Writable D, Readable A, Readable B>
void TMUL(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<2, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<2>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TMULS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<2, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<2>(out, src, s); });
}
template <Writable D, Readable S>
void TNEG(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<17, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<17>(out, src); });
}
template <Writable D, Readable S>
void TNOT(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<16, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<16>(out, src); });
}
template <Writable D, Readable A, Readable B>
void TOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<7, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<7>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <PredicateWritable D, PredicateReadable A, PredicateReadable B>
void TOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<7>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, PredicateReadable A, Readable B>
void TOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<B>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<7>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable A, PredicateReadable B>
void TOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<7>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TORS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<7, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<7>(out, src, s); });
}
template <Writable D, Readable A, Readable B>
void TPACK(D&& dst, A&& src0, B&& src1, uint64_t control)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::pack(out, src0, src1, control); });
}
template <Writable D, Readable A, Readable B, Readable I>
void TPERMUTE(D&& dst, A&& src0, B&& src1, I&& indices)
{
    linx_cpu::checkBorrow<A, B, I>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::permute(out, src0, src1, indices); });
}
template <Writable D, Readable S>
void TRECIP(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<20, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<20>(out, src); });
}
template <Writable D, Readable S>
void TRELU(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<23, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<23>(out, src); });
}
template <Writable D, Readable A, Readable B>
void TREM(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<4, D, A, B>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::binary<4>(out, src0, src1); });
}
template <Writable D, Readable S>
void TREMS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<4, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<4>(out, src, s); });
}
template <Writable D, Readable S>
void TROWARGMAX(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    static_assert(std::is_same_v<element_type_t<D>, uint32_t>);
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<76>(out, src); });
}
template <Writable D, Readable S>
void TROWARGMIN(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    static_assert(std::is_same_v<element_type_t<D>, uint32_t>);
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<77>(out, src); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable S>
void TROWEXPAND(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::expand<true, BroadcastByteOffset>(out, src); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable A, Readable B>
void TROWEXPANDADD(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<0, true, BroadcastByteOffset>(out, src0, src1); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable A, Readable B>
void TROWEXPANDDIV(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<3, true, BroadcastByteOffset>(out, src0, src1); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable A, Readable B>
void TROWEXPANDEXPDIF(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<29, true, BroadcastByteOffset>(out, src0, src1); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable A, Readable B>
void TROWEXPANDMAX(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<11, true, BroadcastByteOffset>(out, src0, src1); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable A, Readable B>
void TROWEXPANDMIN(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<12, true, BroadcastByteOffset>(out, src0, src1); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable A, Readable B>
void TROWEXPANDMUL(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<2, true, BroadcastByteOffset>(out, src0, src1); });
}
template <unsigned BroadcastByteOffset = 0, Writable D, Readable A, Readable B>
void TROWEXPANDSUB(D&& dst, A&& src0, B&& src1)
{
    linx_cpu::checkBorrow<A, B>();
    static_assert(
        BroadcastByteOffset <= 7 &&
        (!BroadcastByteOffset || (is_cube_layout_v<D> && BroadcastByteOffset % sizeof(element_type_t<D>) == 0)));
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::broadcast<1, true, BroadcastByteOffset>(out, src0, src1); });
}
template <Writable D, Readable S>
void TROWMAX(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<65>(out, src); });
}
template <Writable D, Readable S>
void TROWMIN(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<66>(out, src); });
}
template <Writable D, Readable S>
void TROWPROD(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<67>(out, src); });
}
template <Writable tile_shape_out, Readable tile_shape_in>
void TROWSUM(tile_shape_out&& dst, tile_shape_in&& src)
{
    linx_cpu::checkBorrow<tile_shape_in>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::reduce<64>(out, src); });
}
template <Writable D, Readable S>
void TRSQRT(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<22, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<22>(out, src); });
}
template <Writable D, Readable S, Readable I>
void TSCATTER(D&& dst, S&& src, I&& off)
{
    linx_cpu::checkBorrow<S, I>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scatter(out, src, off); });
}
template <Writable D, PredicateReadable P, Readable T, Readable F>
void TSEL(D&& dst, P&& mask, T&& when_true, F&& when_false)
{
    linx_cpu::checkBorrow<T, F>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::select(out, mask, when_true, when_false); });
}
template <Writable D, Readable T, Readable F>
void TSEL(D&& dst, uint64_t mask, T&& when_true, F&& when_false)
{
    linx_cpu::checkBorrow<T, F>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::selectWords(out, predicate::GPRMask{mask, 0}, false, when_true, when_false); });
}
template <Writable D, Readable T, Readable F>
void TSEL(D&& dst, predicate::GPRMask mask, T&& when_true, F&& when_false)
{
    linx_cpu::checkBorrow<T, F>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::selectWords(out, mask, true, when_true, when_false); });
}
template <Writable D, PredicateReadable P, Readable S>
void TSELS(D&& dst, P&& predicate, element_type_t<S> false_scalar, S&& src_true)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::selectScalar(out, predicate, src_true, false_scalar); });
}
template <Writable D, Readable A, Readable B>
void TSHL(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<9, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<9>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TSHLS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<9, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<9>(out, src, s); });
}
template <Writable D, Readable A, Readable B>
void TSHR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<10, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<10>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TSHRS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<10, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<10>(out, src, s); });
}
template <Writable D, Readable S, Readable C>
void TSHUF(D&& dst, S&& src, C&& controls, uint64_t control)
{
    linx_cpu::checkBorrow<S, C>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::shuffle(out, src, controls, control); });
}
template <Writable D, Readable S>
void TSQRT(D&& dst, S&& src)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<21, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unary<21>(out, src); });
}
template <Writable D, Readable A, Readable B>
void TSUB(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<1, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<1>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TSUBS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<1, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<1>(out, src, s); });
}
template <Writable D>
void TTRI(D&& dst)
{
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::triangle(out); });
}
template <Writable D, Readable S>
void TUNPACK(D&& dst, S&& src, uint64_t control)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::unpack(out, src, control); });
}
template <Writable D, Readable A, Readable B>
void TXOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A, B>();
    linx_cpu::arithmeticOperands<8, D, A, B>();
    linx_cpu::dimensions<D>(
        UserValidCol ? UserValidCol : src0.GetValidCol(), UserValidRow ? UserValidRow : src0.GetValidRow(),
        UserPhysicalCol);
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::binary<8>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <PredicateWritable D, PredicateReadable A, PredicateReadable B>
void TXOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<8>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, PredicateReadable A, Readable B>
void TXOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<B>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<8>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable A, PredicateReadable B>
void TXOR(
    D&& dst, A&& src0, B&& src1, unsigned UserValidCol = 0, unsigned UserValidRow = 0, unsigned UserPhysicalCol = 0)
{
    linx_cpu::checkBorrow<A>();
    linx_cpu::output(
        dst, [&](auto& out) { linx_cpu::logical<8>(out, src0, src1, UserValidCol, UserValidRow, UserPhysicalCol); });
}
template <Writable D, Readable S>
void TXORS(D&& dst, S&& src, element_type_t<S> s)
{
    linx_cpu::checkBorrow<S>();
    linx_cpu::arithmeticOperands<8, D, S>();
    linx_cpu::output(dst, [&](auto& out) { linx_cpu::scalar<8>(out, src, s); });
}
PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto
#endif
