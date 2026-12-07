/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_LINX_OPERATIONS_HPP
#include <pto/cpu/linx/pto_tile.hpp>
#endif

#ifndef PTO_CPU_LINX_OPERATIONS_HPP
#define PTO_CPU_LINX_OPERATIONS_HPP

#include <pto/cpu/linx/numeric.hpp>
#include <pto/cpu/linx/runtime.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <pto/cpu/linx/pto_indexed_range.hpp>
#include <pto/cpu/linx/pto_tile.hpp>

namespace pto {
PTO_CPU_TARGET_NAMESPACE_BEGIN
namespace linx_cpu {

template <typename T>
struct AddressSpace6 {
    T data;
};
inline void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

template <typename T>
using plain_t = std::remove_cvref_t<T>;
template <typename T>
using dtype_t = std::remove_cv_t<typename plain_t<T>::DType>;

template <typename T>
int validRows(const T& tile)
{
    if constexpr (requires { typename T::reduction_prefix_parent; })
        return T::ValidRow == DYNAMIC ? tile.parent().GetValidRow() : T::ValidRow;
    else
        return tile.GetValidRow();
}
template <typename T>
int validCols(const T& tile)
{
    if constexpr (requires { typename T::reduction_prefix_parent; })
        return T::ValidCol == DYNAMIC ? tile.parent().GetValidCol() : T::ValidCol;
    else
        return tile.GetValidCol();
}

template <typename T>
constexpr std::size_t capacity()
{
    if constexpr (requires { T::CapacityBytes; })
        return T::CapacityBytes;
    else
        return T::LogicalTileBytes;
}
template <typename T>
std::size_t viewOffset(const T& tile)
{
    if constexpr (requires { tile.GetRangeBase(); }) {
        std::size_t offset = tile.GetRangeBase();
        if constexpr (requires { T::OffsetUnits; })
            offset += T::OffsetUnits;
        return offset * 128;
    } else
        return 0;
}
inline thread_local unsigned long nextSharedHandle = 1;
template <class T>
SharedStorage& sharedRecord(const T& tile)
{
    if (!tile.cpuStorage())
        throw std::invalid_argument("Shared source has no producer generation");
    return *tile.cpuStorage();
}

inline void resolveShared(SharedStorage& storage)
{
    if (!storage.pending)
        return;
    auto owner = storage.context.lock();
    auto& exchange = *storage.pending;
    std::unique_lock<std::mutex> lock;
    if (owner) {
        auto& core = *owner;
        lock = std::unique_lock(core.mutex);
        core.changed.wait(lock, [&] {
            return exchange.ready || core.error || (core.finished & storage.participants & ~exchange.arrived) ||
                   ((exchange.closed | core.finished) & storage.participants) == storage.participants;
        });
        if (core.error)
            std::rethrow_exception(core.error);
    }
    require(exchange.ready, "Shared producer participant exited before publication");
    require(exchange.result.size() == storage.payload.size(), "Shared participants disagree on capacity");
    storage.payload = exchange.result;
    storage.pending = nullptr;
}

template <typename D>
void prepareDestination(D& dst, bool associated = false, bool active = true)
{
    if constexpr (D::Loc == Location::Shared) {
        bool allocate = !associated;
        if (allocate || (!active && !dst.cpuStorage())) {
            dst.handle_ref() = nextSharedHandle++;
            dst.cpuStorage() = std::make_shared<SharedStorage>();
            dst.cpuStorage()->payload.resize(capacity<D>());
        } else
            require(bool(dst.cpuStorage()), "Shared assembly has no INIT generation");
        auto& record = sharedRecord(dst);
        if (!active)
            return;
        resolveShared(record);
        record.published = false;
    }
}
template <typename T>
auto bytes(T& tile)
{
    using Byte = std::conditional_t<std::is_const_v<T>, const std::byte, std::byte>;
    if constexpr (T::Loc == Location::Shared) {
        auto& storage = sharedRecord(tile);
        resolveShared(storage);
        if constexpr (std::is_const_v<T>)
            require(storage.published, "Shared source is not published");
        require(viewOffset(tile) < storage.payload.size(), "Shared view exceeds parent capacity");
        return static_cast<Byte*>(storage.payload.data()) + viewOffset(tile);
    } else {
        require(viewOffset(tile) < sizeof(const_cast<plain_t<T>&>(tile).data()), "Local view exceeds parent capacity");
        return reinterpret_cast<Byte*>(&const_cast<plain_t<T>&>(tile).data()) + viewOffset(tile);
    }
}
template <typename T>
constexpr int physicalRows()
{
    if constexpr (requires { T::PhysicalRows; })
        return T::PhysicalRows;
    else
        return T::Rows;
}
template <typename T>
constexpr int physicalCols()
{
    if constexpr (requires { T::PhysicalCols; })
        return T::PhysicalCols;
    else
        return T::Cols;
}
template <typename T>
void shape(const T& tile)
{
    if (validRows(tile) < 0 || validRows(tile) > physicalRows<T>() || validCols(tile) < 0 ||
        validCols(tile) > physicalCols<T>())
        throw std::invalid_argument(
            "Linx valid shape " + std::to_string(validRows(tile)) + "x" + std::to_string(validCols(tile)) +
            " exceeds physical tile " + std::to_string(physicalRows<T>()) + "x" + std::to_string(physicalCols<T>()));
}
template <typename T>
void checkAccess(const T& tile, std::size_t offset, std::size_t length)
{
    std::size_t total;
    if constexpr (T::Loc == Location::Shared)
        total = sharedRecord(tile).payload.size();
    else
        total = sizeof(const_cast<plain_t<T>&>(tile).data());
    const auto base = viewOffset(tile);
    require(offset <= capacity<T>() && length <= capacity<T>() - offset, "access exceeds fragment");
    require(
        base <= total && offset <= total - base && length <= total - base - offset,
        "Linx Tile access exceeds its parent allocation");
    if constexpr (requires { T::SubviewSizeCode; })
        require(offset + length <= (128u << (T::SubviewSizeCode - 1)), "Linx source exceeds its subview");
}

template <typename T>
std::size_t elementIndex(std::size_t row, std::size_t col, size_t pitch = T::Cols)
{
    using E = dtype_t<T>;
    constexpr int width = bits<E>;
    if constexpr (T::BFractal == BLayout::CubeM32 || T::BFractal == BLayout::CubeM16) {
        constexpr int rows = T::BFractal == BLayout::CubeM32 ? 32 : 16;
        constexpr int columns = 1024 / (rows * width);
        if constexpr (width == 64 && rows == 32)
            return col * 32 + row;
        else {
            auto inner = col % columns;
            if constexpr (width == 4 && rows == 16) {
                if (inner >= 4 && inner < 8)
                    inner += 4;
                else if (inner >= 8 && inner < 12)
                    inner -= 4;
            }
            return col / columns * rows * columns + row * columns + inner;
        }
    } else if constexpr (T::BFractal == BLayout::CubeN8) {
        constexpr int rows = 1024 / (8 * width);
        constexpr int repeats = (T::Rows + rows - 1) / rows;
        return (col / 8 * repeats + row / rows) * rows * 8 + col % 8 * rows + row % rows;
    } else if constexpr (T::SFractal != SLayout::NoneBox) {
        constexpr int ir = T::InnerRows, ic = T::InnerCols;
        auto outer = T::BFractal == BLayout::RowMajor ? row / ir * (T::Cols / ic) + col / ic :
                                                        col / ic * (T::Rows / ir) + row / ir;
        auto inner = T::SFractal == SLayout::RowMajor ? row % ir * ic + col % ic : col % ic * ir + row % ir;
        return outer * ir * ic + inner;
    } else
        return T::BFractal == BLayout::RowMajor ? row * ((pitch * width + 7) / 8 * 8 / width) + col :
                                                  col * T::Rows + row;
}
template <typename T>
uint64_t readBits(const T& tile, std::size_t row, std::size_t col, size_t pitch = T::Cols)
{
    using E = dtype_t<T>;
    const auto* ptr = bytes(tile);
    uint64_t raw = 0;
    if constexpr (T::BFractal == BLayout::CubeM32 && bits<E> == 64) {
        checkAccess(tile, col * 256 + 128 + row * 4, 4);
        uint32_t low, high;
        std::memcpy(&low, ptr + col * 256 + row * 4, 4);
        std::memcpy(&high, ptr + col * 256 + 128 + row * 4, 4);
        return uint64_t(high) << 32 | low;
    } else {
        const auto index = elementIndex<T>(row, col, pitch);
        checkAccess(tile, index * bits<E> / 8, (bits<E> + 7) / 8);
        if constexpr (bits<E> == 4)
            return (std::to_integer<unsigned>(ptr[index / 2]) >> ((index & 1) * 4)) & 15;
        else {
            std::memcpy(&raw, ptr + index * sizeof(E), sizeof(E));
            return raw;
        }
    }
}
template <typename T>
void writeBits(T& tile, std::size_t row, std::size_t col, uint64_t raw, size_t pitch = T::Cols)
{
    using E = dtype_t<T>;
    auto* ptr = bytes(tile);
    if constexpr (T::BFractal == BLayout::CubeM32 && bits<E> == 64) {
        checkAccess(tile, col * 256 + 128 + row * 4, 4);
        uint32_t low = raw, high = raw >> 32;
        std::memcpy(ptr + col * 256 + row * 4, &low, 4);
        std::memcpy(ptr + col * 256 + 128 + row * 4, &high, 4);
    } else {
        const auto index = elementIndex<T>(row, col, pitch);
        checkAccess(tile, index * bits<E> / 8, (bits<E> + 7) / 8);
        if constexpr (bits<E> == 4) {
            const auto shift = (index & 1) * 4;
            ptr[index / 2] =
                std::byte((std::to_integer<unsigned>(ptr[index / 2]) & ~(15 << shift)) | ((raw & 15) << shift));
        } else
            std::memcpy(ptr + index * sizeof(E), &raw, sizeof(E));
    }
}
template <typename T>
auto read(const T& tile, std::size_t row, std::size_t col)
{
    return fromBits<dtype_t<T>>(readBits(tile, row, col));
}
template <typename D>
void publishShared(D& dst, unsigned mask, bool publish);

template <typename D>
bool skipSharedProducer(D& dst, unsigned mask, bool publish = true, bool associated = false)
{
    if (mask == 0)
        return true;
    if constexpr (D::Loc == Location::Shared) {
        if (currentCore && !(mask & (8u >> threadIndex()))) {
            prepareDestination(dst, associated, false);
            publishShared(dst, mask, publish);
            return true;
        }
    }
    return false;
}

template <typename T, typename F>
void produce(
    T& dst, std::size_t columns, std::size_t rows, F fn, unsigned peMask = 15, bool publish = true,
    bool associated = false, size_t pitch = T::Cols, bool clearPadding = false, uint64_t padding = 0)
{
    if (peMask == 0)
        return;
    if (skipSharedProducer(dst, peMask, publish, associated))
        return;
    InstructionStatus status;
    require(columns <= physicalCols<T>() && rows <= physicalRows<T>(), "Linx operation shape exceeds destination");
    if constexpr (T::Loc != Location::Shared)
        checkAccess(dst, 0, capacity<T>());
    // Every instruction consumes its complete input generation before publishing output.
    std::vector<uint64_t> result(rows * columns);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < columns; ++c) {
            bool selected = true;
            if constexpr (T::Loc == Location::Shared) {
                if (currentCore) {
                    if (std::popcount(peMask) == 1)
                        selected = (peMask & (8u >> threadIndex())) != 0;
                    else
                        selected = (peMask & (8u >> threadIndex())) &&
                                   (elementIndex<T>(r, c) * bits<dtype_t<T>> / 8 * 4 / capacity<T>() == threadIndex());
                }
            }
            if (selected)
                result[r * columns + c] = fn(r, c);
        }
    prepareDestination(dst, associated);
    if (clearPadding) {
        checkAccess(dst, 0, capacity<T>());
        auto* target = bytes(dst);
        if (padding == 0)
            std::memset(target, 0, capacity<T>());
        else if constexpr (bits<dtype_t<T>> == 4)
            std::memset(target, (padding & 15) * 17, capacity<T>());
        else if constexpr (T::BFractal == BLayout::CubeM32 && bits<dtype_t<T>> == 64) {
            for (size_t offset = 0; offset < capacity<T>(); offset += 4) {
                const uint32_t word = offset % 256 < 128 ? uint32_t(padding) : uint32_t(padding >> 32);
                std::memcpy(target + offset, &word, 4);
            }
        } else {
            for (size_t offset = 0; offset < capacity<T>(); offset += sizeof(dtype_t<T>))
                std::memcpy(target + offset, &padding, sizeof(dtype_t<T>));
        }
    }
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < columns; ++c)
            writeBits(dst, r, c, result[r * columns + c], pitch);
    if constexpr (T::Loc == Location::Shared)
        publishShared(dst, peMask, publish);
}
template <class D>
void dimensions(unsigned cols, unsigned rows, unsigned pitch)
{
    require(!pitch || (pitch >= cols && pitch <= unsigned(plain_t<D>::Cols)), "invalid physical column override");
    require(
        cols <= unsigned(plain_t<D>::PhysicalCols) && rows <= unsigned(plain_t<D>::PhysicalRows),
        "invalid active dimensions");
}
template <class D, class V>
void fillDimensions(D& d, V value, unsigned cols, unsigned rows, unsigned pitch)
{
    cols = cols ? cols : validCols(d);
    rows = rows ? rows : validRows(d);
    dimensions<D>(cols, rows, pitch);
    produce(d, cols, rows, [&](auto, auto) { return scalarBits(value); }, 15, true, false, pitch ? pitch : D::Cols);
}
template <int Op, typename T>
T calculate(T a, T b)
{
    if constexpr (integral<T>) {
        const uint64_t x = scalarBits(a), y = scalarBits(b);
        if constexpr (Op == 0)
            return fromBits<T>(x + y);
        if constexpr (Op == 1)
            return fromBits<T>(x - y);
        if constexpr (Op == 2)
            return fromBits<T>(x * y);
        if constexpr (Op == 6)
            return fromBits<T>(x & y);
        if constexpr (Op == 7)
            return fromBits<T>(x | y);
        if constexpr (Op == 8)
            return fromBits<T>(x ^ y);
        if constexpr (Op == 9)
            return fromBits<T>(x << (y % bits<T>));
        if constexpr (Op == 10) {
            if constexpr (code<T> < 24)
                return encode<T>(static_cast<int64_t>(number(a)) >> (y % bits<T>));
            else
                return fromBits<T>(x >> (y % bits<T>));
        }
        if constexpr (Op == 3 || Op == 4) {
            require(y != 0, "Linx integer division by zero");
            if constexpr (code<T> < 24) {
                auto lhs = static_cast<int64_t>(number(a)), rhs = static_cast<int64_t>(number(b));
                if (lhs == std::numeric_limits<int64_t>::min() && rhs == -1)
                    return Op == 3 ? a : fromBits<T>(0);
                if constexpr (Op == 3)
                    return fromBits<T>(uint64_t(lhs / rhs));
                auto remainder = lhs % rhs;
                if (remainder != 0 && (remainder < 0) != (rhs < 0))
                    remainder += rhs;
                return fromBits<T>(uint64_t(remainder));
            } else
                return fromBits<T>(Op == 3 ? x / y : x % y);
        }
    }
    NumericStatus status;
    if (signalingNaN(code<T>, scalarBits(a)) || signalingNaN(code<T>, scalarBits(b)))
        status.raise(FE_INVALID);
    if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, double>) && Op >= 0 && Op <= 3) {
#if defined(__clang__)
        // Keep arithmetic and exception reads inside NumericStatus's FP environment.
#pragma STDC FENV_ACCESS ON
#endif
        // Execute at the target precision with RNE, including its exceptions.
        // Volatile operands prevent constant folding of the target arithmetic.
        volatile T left = a, right = b;
        T result;
        if constexpr (Op == 0)
            result = left + right;
        if constexpr (Op == 1)
            result = left - right;
        if constexpr (Op == 2)
            result = left * right;
        if constexpr (Op == 3)
            result = left / right;
        status.raise(std::fetestexcept(FE_ALL_EXCEPT));
        return std::isnan(result) ? fromBits<T>(encodeNumber(code<T>, std::numeric_limits<long double>::quiet_NaN())) :
                                    result;
    }
    const long double x = number(a), y = number(b);
    auto finish = [&](long double value) {
        // Narrow formats need the target encoder's OF/UF/NX as well as invalid,
        // divide-by-zero and inexact raised by the wider arithmetic itself.
        auto raw = convertRaw(code<T>, type_fp64, scalarBits(static_cast<double>(value)), 0, false);
        status.raise(std::fetestexcept(FE_ALL_EXCEPT));
        return fromBits<T>(raw);
    };
    if constexpr (Op == 0)
        return finish(x + y);
    if constexpr (Op == 1)
        return finish(x - y);
    if constexpr (Op == 2)
        return finish(x * y);
    if constexpr (Op == 3)
        return finish(x / y);
    if constexpr (Op == 4)
        return finish(std::fmod(x, y));
    if constexpr (Op == 11 || Op == 12)
        return fromBits<T>(minMax(code<T>, scalarBits(a), scalarBits(b), Op == 11));
    if constexpr (Op == 29) {
        // TEXPDIF is a typed SUB followed by EXP, not a fused exp(a-b).
        const auto difference = finish(x - y);
        return finish(std::exp(number(difference)));
    }
    throw std::invalid_argument("Linx binary operation does not support this dtype");
}
template <int Op, typename D, typename A, typename B>
void binary(D& dst, A& a, B& b, unsigned columns = 0, unsigned rows = 0, unsigned pitch = 0)
{
    shape(a);
    shape(b);
    columns = columns ? columns : validCols(a);
    rows = rows ? rows : validRows(a);
    require(
        columns && rows && columns <= unsigned(validCols(a)) && rows <= unsigned(validRows(a)) &&
            columns <= unsigned(validCols(b)) && rows <= unsigned(validRows(b)),
        "elementwise input does not cover active rectangle");
    produce(
        dst, columns, rows,
        [&](auto r, auto c) {
            if constexpr (Op == 29) {
                // Widening forms subtract in FP32; same-type forms round the
                // intermediate subtraction in FP16/BF16/FP32 before EXP.
                const auto difference = encode<dtype_t<D>>(
                    decodeNumber(code<dtype_t<A>>, readBits(a, r, c, pitch ? pitch : A::Cols)) -
                    decodeNumber(code<dtype_t<B>>, readBits(b, r, c, pitch ? pitch : B::Cols)));
                return scalarBits(encode<dtype_t<D>>(std::exp(number(difference))));
            } else
                return scalarBits(calculate<Op>(
                    fromBits<dtype_t<A>>(readBits(a, r, c, pitch ? pitch : A::Cols)),
                    fromBits<dtype_t<A>>(readBits(b, r, c, pitch ? pitch : B::Cols))));
        },
        15, true, false, pitch ? pitch : D::Cols);
}
template <int Op, typename D, typename S>
void unary(D& dst, S& src)
{
    shape(src);
    produce(dst, validCols(src), validRows(src), [&](auto r, auto c) {
        auto raw = readBits(src, r, c);
        if constexpr (Op == 15 && integral<dtype_t<S>>) {
            constexpr auto sign = uint64_t{1} << (bits<dtype_t<S>> - 1);
            return code<dtype_t<S>> < 24 && (raw & sign) ? uint64_t{0} - raw : raw;
        }
        if constexpr (Op == 17 && integral<dtype_t<S>>)
            return uint64_t{0} - raw;
        if constexpr (Op == 16)
            return ~raw;
        if constexpr ((Op == 15 || Op == 17) && code<dtype_t<S>> <= 5) {
            const auto f = binaryFormat(code<dtype_t<S>>);
            const uint64_t sign = uint64_t{1} << (f.exponent + f.fraction + f.shift);
            return Op == 15 ? raw & ~sign : raw ^ sign;
        }
        NumericStatus status;
        if (signalingNaN(code<dtype_t<S>>, raw))
            status.raise(FE_INVALID);
        const long double x = number(fromBits<dtype_t<S>>(raw));
        long double value;
        if constexpr (Op == 15)
            value = std::fabs(x);
        else if constexpr (Op == 17)
            value = -x;
        else if constexpr (Op == 18)
            value = std::exp(x);
        else if constexpr (Op == 19) {
            // The native model rounds log2 and the ln(2) multiply separately.
            // Narrow floating formats use FP32 before the final conversion.
            if constexpr (std::is_same_v<dtype_t<S>, double>) {
                const double log2 = std::log2(static_cast<double>(x));
                value = log2 * 0x1.62e42fefa39efp-1;
            } else if constexpr (!integral<dtype_t<S>>) {
                const float log2 = std::log2(static_cast<float>(x));
                value = log2 * 0x1.62e430p-1f;
            } else
                value = std::log(x);
        } else if constexpr (Op == 20)
            value = 1 / x;
        else if constexpr (Op == 21)
            value = std::sqrt(x);
        else if constexpr (Op == 22) {
            value = 1 / std::sqrt(x);
        } else if constexpr (Op == 23)
            value = std::isnan(x) ? x : x > 0 ? x : 0.L;
        if constexpr (integral<dtype_t<D>>)
            return scalarBits(encode<dtype_t<D>>(value));
        else {
            const auto result =
                convertRaw(code<dtype_t<D>>, type_fp64, scalarBits(static_cast<double>(value)), 0, false);
            status.raise(std::fetestexcept(FE_ALL_EXCEPT));
            return result;
        }
    });
}
template <int Op, typename D, typename S, typename V>
void scalar(D& dst, S& src, V value)
{
    shape(src);
    produce(dst, validCols(src), validRows(src), [&](auto r, auto c) {
        return scalarBits(calculate<Op>(read(src, r, c), value));
    });
}
template <typename D, typename V>
void fill(D& dst, V value)
{
    shape(dst);
    produce(dst, validCols(dst), validRows(dst), [&](auto, auto) { return scalarBits(value); });
}
template <typename D, typename S>
void copy(D& dst, const S& src, unsigned mask = 15, bool publish = true)
{
    if (mask == 0)
        return;
    if (skipSharedProducer(dst, mask, publish))
        return;
    shape(src);
    produce(dst, validCols(src), validRows(src), [&](auto r, auto c) { return readBits(src, r, c); }, mask, publish);
}
template <class G>
void checkTransferShape(const G& gm, size_t rows, size_t cols)
{
    if constexpr (requires {
                      gm.GetShape(3);
                      gm.GetShape(4);
                  })
        if (gm.GetShape(3) < 0 || gm.GetShape(4) < 0 || rows > size_t(gm.GetShape(3)) || cols > size_t(gm.GetShape(4)))
            throw std::invalid_argument(
                "transfer " + std::to_string(rows) + "x" + std::to_string(cols) + " exceeds GM view " +
                std::to_string(gm.GetShape(3)) + "x" + std::to_string(gm.GetShape(4)));
}
template <class G>
auto gmElement(const G& gm, size_t row, size_t col)
{
    constexpr unsigned width = bits<std::remove_cv_t<dtype_t<G>>>;
    const size_t rowBytes = gm.GetStrideBytes(3);
    if constexpr (requires { G::isRowMajor; }) {
        if constexpr (!G::isRowMajor) {
            auto address = globalAddress(gm.data(), col * gm.GetStrideBytes(4) + (row * width) / 8, (width + 7) / 8);
            return std::pair{address, unsigned((row * width) % 8)};
        }
    }
    const size_t colBytes = width == 4 ? col / 2 : col * gm.GetStrideBytes(4);
    require(!row || rowBytes <= (SIZE_MAX - colBytes) / row, "GM element offset overflow");
    return std::pair{
        globalAddress(gm.data(), row * rowBytes + colBytes, (width + 7) / 8), unsigned(width == 4 ? 4 * (col % 2) : 0)};
}
template <class G>
uint64_t readGlobal(const G& src, size_t r, size_t c)
{
    using E = std::remove_cv_t<dtype_t<G>>;
    const auto [address, shift] = gmElement(src, r, c);
    if constexpr (bits<E> == 4)
        return (std::to_integer<unsigned>(*address) >> shift) & 15u;
    else {
        uint64_t raw = 0;
        std::memcpy(&raw, address, sizeof(E));
        return raw;
    }
}
template <int Mask = 15, int Pad = 0, bool Associated = false, typename D, typename G>
void load(D& dst, const G& src)
{
    static_assert(std::is_same_v<std::remove_cv_t<dtype_t<G>>, dtype_t<D>>);
    if (skipSharedProducer(dst, Mask, true, Associated))
        return;
    shape(dst);
    checkTransferShape(src, validRows(dst), validCols(dst));
    produce(
        dst, validCols(dst), validRows(dst), [&](auto r, auto c) { return readGlobal(src, r, c); }, Mask, true,
        Associated);
    // Null leaves the physical tail untouched; the other encodings initialize
    // only the cells belonging to the persistent CUBE rectangle.
    if constexpr (D::IsCubeLayout && Pad != 3) {
        const auto value = Pad == 0 ? uint64_t{0} :
                                      encodeNumber(
                                          code<dtype_t<D>>,
                                          Pad == 1 ? std::numeric_limits<long double>::infinity() :
                                                     -std::numeric_limits<long double>::infinity(),
                                          0, true);
        constexpr int physicalRows = [] {
            if constexpr (requires { D::PhysicalRows; })
                return D::PhysicalRows;
            else
                return D::Rows;
        }();
        constexpr int physicalCols = [] {
            if constexpr (requires { D::PhysicalCols; })
                return D::PhysicalCols;
            else
                return D::Cols;
        }();
        for (int r = 0; r < physicalRows; ++r)
            for (int c = 0; c < physicalCols; ++c)
                if (r >= validRows(dst) || c >= validCols(dst))
                    writeBits(dst, r, c, value);
    }
}
template <int Mask = 15, typename G, typename S>
void store(G& dst, const S& src)
{
    static_assert((!std::is_const_v<typename G::DType> && std::is_same_v<dtype_t<G>, dtype_t<S>>));
    if (!(Mask & (8u >> threadIndex())))
        return;
    shape(src);
    checkTransferShape(dst, validRows(src), validCols(src));
    struct StoreElement {
        std::byte* address;
        unsigned shift;
        uint64_t value;
    };
    std::vector<StoreElement> writes;
    for (int r = 0; r < validRows(src); ++r) {
        for (int c = 0; c < validCols(src); ++c) {
            auto value = readBits(src, r, c);
            auto [address, shift] = gmElement(dst, r, c);
            writes.push_back({address, shift, value});
        }
    }
    for (auto [address, shift, value] : writes) {
        if constexpr (bits<dtype_t<S>> == 4)
            *address = std::byte((std::to_integer<unsigned>(*address) & ~(15u << shift)) | ((value & 15u) << shift));
        else
            std::memcpy(address, &value, sizeof(dtype_t<S>));
    }
}
template <int RMode, typename D, typename S>
void convert(D& dst, const S& src)
{
    shape(dst);
    shape(src);
    require(
        validRows(dst) == validRows(src) && validCols(dst) == validCols(src),
        "TCVT requires matching source and destination valid shapes");
    produce(dst, validCols(src), validRows(src), [&](auto r, auto c) {
        return convertRaw(code<dtype_t<D>>, code<dtype_t<S>>, readBits(src, r, c), RMode, false);
    });
}
template <int Descending, typename D, typename V>
void sequence(D& dst, V value)
{
    static_assert(std::is_integral_v<V> && std::is_same_v<V, dtype_t<D>>);
    static_assert(Descending == 0 || Descending == 1);
    produce(dst, validCols(dst), validRows(dst), [&](auto, auto c) {
        return Descending ? scalarBits(value) - uint64_t(c) : scalarBits(value) + uint64_t(c);
    });
}
template <typename D>
void triangle(D& dst)
{
    produce(dst, validCols(dst), validRows(dst), [&](auto r, auto c) {
        return scalarBits(encode<dtype_t<D>>(c <= r ? 1 : 0));
    });
}
template <typename D, typename A, typename B, typename C>
void fma(D& dst, A& a, B& b, C& c)
{
    InstructionStatus instruction;
    NumericStatus status;
    produce(dst, validCols(a), validRows(a), [&](auto r, auto col) {
        if constexpr (integral<dtype_t<A>>)
            return readBits(a, r, col) * readBits(b, r, col) + readBits(c, r, col);
        else {
            const auto x = read(a, r, col), y = read(b, r, col), z = read(c, r, col);
            if (signalingNaN(code<dtype_t<A>>, scalarBits(x)) || signalingNaN(code<dtype_t<B>>, scalarBits(y)) ||
                signalingNaN(code<dtype_t<C>>, scalarBits(z)))
                status.raise(FE_INVALID);
            if constexpr (std::is_same_v<dtype_t<A>, float> || std::is_same_v<dtype_t<A>, double>) {
                // Keep the fused operation inside the instruction's RNE environment.
                volatile dtype_t<A> left = x, right = y, addend = z;
                const auto value = std::fma(left, right, addend);
                return std::isnan(value) ?
                           encodeNumber(code<dtype_t<D>>, std::numeric_limits<long double>::quiet_NaN()) :
                           scalarBits(value);
            } else {
                const auto value = std::fma(number(x), number(y), number(z));
                return convertRaw(code<dtype_t<D>>, type_fp64, scalarBits(static_cast<double>(value)), 0, false);
            }
        }
    });
    status.raise(std::fetestexcept(FE_ALL_EXCEPT));
}
template <int Op, typename D, typename S>
void reduce(D& dst, S& src)
{
    constexpr bool rowWise = Op < 80;
    constexpr int kind = rowWise ? Op - 64 : Op - 80;
    const int count = rowWise ? validCols(src) : validRows(src);
    produce(dst, rowWise ? 1 : validCols(src), rowWise ? validRows(src) : 1, [&](auto r, auto c) {
        require(count > 0, "empty reduction");
        auto acc = (kind == 0) ? encode<dtype_t<S>>(0) : (kind == 3) ? encode<dtype_t<S>>(1) : read(src, r, c);
        unsigned index = 0;
        for (int i = 0; i < count; ++i) {
            auto x = read(src, rowWise ? r : i, rowWise ? i : c);
            if constexpr (kind == 0)
                acc = calculate<0>(acc, x);
            else if constexpr (kind == 3)
                acc = calculate<2>(acc, x);
            else if constexpr (kind == 1 || kind == 12 || kind == 2 || kind == 13) {
                auto next = calculate < (kind == 1 || kind == 12) ? 11 : 12 > (acc, x);
                if (scalarBits(next) == scalarBits(x) && scalarBits(next) != scalarBits(acc))
                    index = i;
                acc = next;
            }
        }
        if constexpr (kind == 12 || kind == 13)
            return uint64_t(index);
        else
            return scalarBits(acc);
    });
}
template <bool RowWise, int ByteOffset = 0, typename D, typename S>
void expand(D& dst, S& src)
{
    produce(dst, validCols(dst), validRows(dst), [&](auto r, auto c) {
        return readBits(src, RowWise ? r : 0, RowWise ? ByteOffset / sizeof(dtype_t<S>) : c);
    });
}
template <int Op, bool RowWise, int ByteOffset = 0, typename D, typename A, typename B>
void broadcast(D& dst, A& a, B& b)
{
    produce(dst, validCols(dst), validRows(dst), [&](auto r, auto c) {
        return scalarBits(
            calculate<Op>(read(a, r, c), read(b, RowWise ? r : 0, RowWise ? ByteOffset / sizeof(dtype_t<B>) : c)));
    });
}
struct NoOperand {};
inline constexpr NoOperand noOperand{};
inline constexpr IndexedByteRange unboundedRange{
    std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};

template <CmpMode Mode, typename T>
bool compareValue(T a, T b)
{
    const auto x = number(a), y = number(b);
    if constexpr (Mode == CmpMode::EQ)
        return x == y;
    if constexpr (Mode == CmpMode::NE)
        return x != y;
    if constexpr (Mode == CmpMode::LT)
        return x < y;
    if constexpr (Mode == CmpMode::GT)
        return x > y;
    if constexpr (Mode == CmpMode::LE)
        return x <= y;
    if constexpr (Mode == CmpMode::GE)
        return x >= y;
}
template <typename Basis>
std::size_t predicateIndex(std::size_t r, std::size_t c)
{
    constexpr int rows = Basis::BFractal == BLayout::CubeM16 ? 16 : 32;
    constexpr int cols = 128 / rows;
    return c / cols * 128 + r * cols + c % cols;
}
template <typename Basis, typename M>
bool maskBit(const M& mask, std::size_t r, std::size_t c)
{
    const auto* p = bytes(mask);
    if constexpr (Basis::BFractal == BLayout::RowMajor) {
        const auto i = r * Basis::Cols + c;
        checkAccess(mask, i / 8, 1);
        return (std::to_integer<unsigned>(p[i / 8]) >> (i % 8)) & 1;
    } else {
        const auto index = predicateIndex<Basis>(r, c);
        checkAccess(mask, index, 1);
        return std::to_integer<unsigned>(p[index]) != 0;
    }
}
template <typename Basis, typename D, typename Fn>
void predicate(D& dst, const Basis& src, Fn fn)
{
    const auto extent = capacity<D>();
    std::vector<std::byte> result(extent);
    for (int r = 0; r < validRows(src); ++r)
        for (int c = 0; c < validCols(src); ++c) {
            if constexpr (Basis::BFractal == BLayout::RowMajor) {
                const auto i = r * Basis::Cols + c;
                require(i / 8 < result.size(), "predicate exceeds destination capacity");
                if (fn(r, c))
                    result[i / 8] |= std::byte(1 << (i % 8));
            } else {
                const auto i = predicateIndex<Basis>(r, c);
                require(i < result.size(), "predicate CELL exceeds destination capacity");
                result[i] = fn(r, c) ? std::byte{1} : std::byte{};
            }
        }
    prepareDestination(dst);
    checkAccess(dst, 0, result.size());
    std::memcpy(bytes(dst), result.data(), result.size());
    if constexpr (D::Loc == Location::Shared)
        publishShared(dst, 15, true);
}
template <CmpMode Mode, typename D, typename A, typename B>
void compare(D& dst, A& a, B& b)
{
    predicate(dst, a, [&](auto r, auto c) {
        return compareValue<Mode>(read(a, r, c), fromBits<dtype_t<A>>(readBits(b, r, c)));
    });
}
template <CmpMode Mode, typename D, typename S, typename V>
void compareScalar(D& dst, S& src, V value)
{
    predicate(dst, src, [&](auto r, auto c) { return compareValue<Mode>(read(src, r, c), value); });
}
template <CmpMode Mode, bool High, typename S, typename V>
void assignCompareGpr(uint64_t& result, S& src, V value)
{
    constexpr int width = S::BFractal == BLayout::CubeM16 ? 16 : 32;
    constexpr int fields = width == 32 ? 2 : (bits<dtype_t<S>> == 32 ? 2 : 4);
    result = 0;
    for (int c = 0; c < fields; ++c)
        for (int r = 0; r < validRows(src); ++r) {
            const int col = c + (High ? fields : 0);
            if (col < validCols(src) && compareValue<Mode>(read(src, r, col), value))
                result |= uint64_t{1} << (c * width + r);
        }
}
template <typename D, typename M, typename A, typename B>
void select(D& dst, M& mask, A& a, B& b)
{
    produce(dst, validCols(a), validRows(a), [&](auto r, auto c) {
        return maskBit<M>(mask, r, c) ? readBits(a, r, c) : readBits(b, r, c);
    });
}
template <typename D, typename M, typename A, typename V>
void selectScalar(D& dst, M& mask, A& a, V value)
{
    produce(dst, validCols(a), validRows(a), [&](auto r, auto c) {
        return maskBit<M>(mask, r, c) ? readBits(a, r, c) : scalarBits(value);
    });
}
template <typename G>
void prefetch(const G& src, unsigned cols, unsigned rows)
{
    static_assert(bits<dtype_t<G>> >= 8);
    const size_t physicalCols = src.GetShape(4);
    require(
        std::has_single_bit(physicalCols) && cols && rows && cols <= physicalCols && rows <= size_t(src.GetShape(3)),
        "invalid prefetch rectangle");
    require(src.GetStrideBytes(3) >= cols * sizeof(dtype_t<G>), "invalid prefetch stride");
    for (unsigned r = 0; r < rows; ++r)
        (void)globalAddress(src.data(), r * src.GetStrideBytes(3), cols * sizeof(dtype_t<G>));
}

template <typename I>
uint64_t rowIndex(const I& indices, std::size_t row, std::size_t col, std::size_t bound)
{
    using E = dtype_t<I>;
    static_assert(std::is_integral_v<E> && sizeof(E) >= 2, "row indices require S/U16, S/U32 or S/U64");
    // Conversion to unsigned is defined for negative integers and leaves them
    // above any legal row bound, without a lossy floating-point intermediate.
    const auto index = static_cast<uint64_t>(read(indices, row, col));
    require(index < bound, "Local row index exceeds valid shape");
    return index;
}
template <typename D, typename S, typename I>
void gather(D& dst, S& src, I& off)
{
    static_assert(std::is_same_v<dtype_t<D>, dtype_t<S>> && bits<dtype_t<S>> >= 8);
    shape(src);
    shape(off);
    require(validCols(off) <= validCols(src), "TGATHER source does not cover the output columns");
    produce(dst, validCols(off), validRows(off), [&](auto r, auto c) {
        const auto i = rowIndex(off, r, c, validRows(src));
        return readBits(src, i, c);
    });
}
template <typename D, typename S, typename I>
void scatter(D& dst, S& src, I& off)
{
    static_assert(std::is_same_v<dtype_t<D>, dtype_t<S>> && bits<dtype_t<S>> >= 8);
    shape(src);
    shape(off);
    shape(dst);
    require(
        validRows(src) == validRows(off) && validCols(src) == validCols(off), "TSCATTER source/index shape differs");
    require(validRows(dst) > 0 && validCols(dst) == validCols(src), "TSCATTER destination shape differs");
    checkAccess(dst, 0, capacity<D>());
    std::vector<std::pair<uint64_t, uint64_t>> writes;
    std::vector<bool> occupied(size_t(validRows(dst)) * validCols(dst));
    for (int r = 0; r < validRows(off); ++r)
        for (int c = 0; c < validCols(off); ++c) {
            const auto i = rowIndex(off, r, c, validRows(dst)) * validCols(dst) + c;
            require(!occupied[i], "TSCATTER duplicate destination");
            occupied[i] = true;
            writes.emplace_back(i, readBits(src, r, c));
        }
    std::memset(bytes(dst), 0, capacity<D>());
    for (auto [i, v] : writes)
        writeBits(dst, i / validCols(dst), i % validCols(dst), v);
}
inline std::uintptr_t indexedAddress(const void* base, int64_t displacement, IndexedByteRange range, std::size_t width)
{
    require(
        range.min <= range.max && displacement >= range.min && displacement <= range.max,
        "indexed byte displacement exceeds certified range");
    auto address = reinterpret_cast<std::uintptr_t>(base);
    if (displacement < 0) {
        const uint64_t magnitude = 0 - uint64_t(displacement);
        require(address >= magnitude, "indexed address underflow");
        address -= magnitude;
    } else {
        require(address <= std::numeric_limits<std::uintptr_t>::max() - displacement, "indexed address overflow");
        address += displacement;
    }
    require(address <= std::numeric_limits<std::uintptr_t>::max() - (width - 1), "indexed access wraps address space");
    require(address % width == 0, "indexed access is misaligned");
    return reinterpret_cast<uintptr_t>(globalAddressAt(base, address, width));
}
template <typename I>
int64_t byteDisplacement(const I& indices, std::size_t row, std::size_t col)
{
    using E = dtype_t<I>;
    static_assert(std::is_integral_v<E> && (sizeof(E) == 4 || sizeof(E) == 8), "byte indices require S/U32 or S/U64");
    auto value = read(indices, row, col);
    if constexpr (std::is_unsigned_v<E>)
        require(uint64_t(value) <= uint64_t(INT64_MAX), "unsigned byte displacement exceeds signed address range");
    return static_cast<int64_t>(value);
}
// GPR predicate forms used by native inline emitters. Disabled lanes do not
// access GM; selections snapshot both sources before an aliased destination.
template <typename D, typename I>
void gatherGpr(D& dst, const void* base, const I& offsets, uint64_t mask)
{
    produce(dst, validCols(offsets), validRows(offsets), [&](auto r, auto c) {
        const auto bit =
            (I::BFractal == BLayout::RowMajor ? r * I::Cols + c : c * (I::BFractal == BLayout::CubeM16 ? 16 : 32) + r);
        require(bit < 64, "GPR gather mask exceeds one carrier");
        uint64_t raw = 0;
        if (mask & (uint64_t{1} << bit)) {
            auto address = indexedAddress(base, byteDisplacement(offsets, r, c), unboundedRange, sizeof(dtype_t<D>));
            std::memcpy(&raw, reinterpret_cast<const void*>(address), sizeof(dtype_t<D>));
        }
        return raw;
    });
}
template <typename D, typename A, typename B>
void selectGpr(D& dst, uint64_t mask, const A& yes, const B& no)
{
    produce(dst, validCols(yes), validRows(yes), [&](auto r, auto c) {
        const auto bit =
            (A::BFractal == BLayout::RowMajor ? r * A::Cols + c : c * (A::BFractal == BLayout::CubeM16 ? 16 : 32) + r);
        require(bit < 64, "GPR select mask exceeds one carrier");
        return mask & (uint64_t{1} << bit) ? readBits(yes, r, c) : readBits(no, r, c);
    });
}
template <CmpMode Mode, typename A, typename B>
uint64_t compareGpr(const A& a, const B& b)
{
    uint64_t result = 0;
    for (int r = 0; r < validRows(a); ++r)
        for (int c = 0; c < validCols(a); ++c) {
            const auto bit =
                (A::BFractal == BLayout::RowMajor ? r * A::Cols + c :
                                                    c * (A::BFractal == BLayout::CubeM16 ? 16 : 32) + r);
            require(bit < 64, "GPR compare mask exceeds one carrier");
            if (compareValue<Mode>(read(a, r, c), read(b, r, c)))
                result |= uint64_t{1} << bit;
        }
    return result;
}
template <typename M>
bool indexedMaskActive(const M& mask, std::size_t row, std::size_t col)
{
    // Indexed TLSU masks contain canonical U8 lanes, not RowMajor TCMP bits.
    const std::size_t index =
        plain_t<M>::BFractal == BLayout::RowMajor ? row * plain_t<M>::Cols + col : predicateIndex<M>(row, col);
    checkAccess(mask, index, 1);
    const auto value = std::to_integer<unsigned>(bytes(mask)[index]);
    require(value <= 1, "indexed mask byte must be 0 or 1");
    return value != 0;
}
template <int Pad, typename D, typename G, typename I, typename M>
void memoryGather(D& dst, const G& src, const I& offset, const M& mask, IndexedByteRange range)
{
    require(range.min <= range.max, "invalid indexed byte range");
    static_assert(std::is_same_v<dtype_t<D>, dtype_t<G>>, "indexed GM dtype must match payload");
    static_assert(Pad >= 0 && Pad <= 3);
    constexpr unsigned pair = bits<dtype_t<D>> == 4 ? 2 : 1;
    const auto padding = [] {
        if constexpr (Pad == 1 || Pad == 2)
            return encodeNumber(
                code<dtype_t<D>>,
                Pad == 1 ? std::numeric_limits<long double>::infinity() : -std::numeric_limits<long double>::infinity(),
                0, true);
        else
            return uint64_t{0};
    }();
    shape(offset);
    if constexpr (!std::is_same_v<M, NoOperand>) {
        shape(mask);
        require(
            validRows(mask) == validRows(offset) && validCols(mask) == validCols(offset),
            "indexed mask shape differs from index");
    }
    produce(
        dst, pair * validCols(offset), validRows(offset),
        [&](auto r, auto c) {
            const auto indexCol = c / pair;
            bool active = true;
            if constexpr (!std::is_same_v<M, NoOperand>)
                active = indexedMaskActive(mask, r, indexCol);
            if (!active) {
                if constexpr (Pad == 1 || Pad == 2)
                    return encodeNumber(
                        code<dtype_t<D>>,
                        Pad == 1 ? std::numeric_limits<long double>::infinity() :
                                   -std::numeric_limits<long double>::infinity(),
                        0, true);
                else
                    return uint64_t{0};
            }
            const int64_t off = byteDisplacement(offset, r, indexCol);
            const auto p = indexedAddress(src.data(), off, range, sizeof(dtype_t<D>));
            uint64_t value = 0;
            std::memcpy(&value, reinterpret_cast<const void*>(p), sizeof(dtype_t<D>));
            if constexpr (pair == 2)
                value = (value >> ((c % 2) * 4)) & 15;
            return value;
        },
        15, true, false, D::Cols, true, padding);
}
template <typename G, typename S, typename I, typename M>
void memoryScatter(G& dst, const S& src, const I& offset, const M& mask, IndexedByteRange range)
{
    require(range.min <= range.max, "invalid indexed byte range");
    static_assert(
        !std::is_const_v<typename G::DType> && std::is_same_v<dtype_t<S>, dtype_t<G>>,
        "indexed GM destination must be writable and match payload");
    constexpr unsigned pair = bits<dtype_t<S>> == 4 ? 2 : 1;
    shape(src);
    shape(offset);
    require(
        validRows(src) == validRows(offset) && validCols(src) == pair * validCols(offset),
        "indexed payload shape differs from index");
    if constexpr (!std::is_same_v<M, NoOperand>) {
        shape(mask);
        require(
            validRows(mask) == validRows(offset) && validCols(mask) == validCols(offset),
            "indexed mask shape differs from index");
    }
    std::vector<std::pair<std::uintptr_t, uint64_t>> writes;
    for (int r = 0; r < validRows(offset); ++r)
        for (int c = 0; c < validCols(offset); ++c) {
            if constexpr (!std::is_same_v<M, NoOperand>)
                if (!indexedMaskActive(mask, r, c))
                    continue;
            const int64_t off = byteDisplacement(offset, r, c);
            auto value = readBits(src, r, pair * c);
            if constexpr (pair == 2)
                value |= readBits(src, r, pair * c + 1) << 4;
            writes.emplace_back(indexedAddress(dst.data(), off, range, sizeof(dtype_t<S>)), value);
        }
    for (auto [p, value] : writes)
        std::memcpy(reinterpret_cast<void*>(p), &value, sizeof(dtype_t<S>));
}
template <int Op, typename D, typename A, typename B>
void broadcastOpcode(D& dst, A& a, B& b)
{
    constexpr bool row = Op < 80;
    constexpr int kind = Op - (row ? 69 : 85);
    constexpr int arithmetic = kind < 4 ? kind : kind == 4 ? 11 : kind == 5 ? 12 : 29;
    broadcast<arithmetic, row>(dst, a, b);
}

template <int Mask, bool Publish, typename D, typename S>
void sharedCopy(D& dst, const S& src)
{
    copy(dst, src, Mask, Publish);
}
template <int Mask, typename D, typename S>
void sharedExtract(D& dst, const S& src)
{
    if (Mask & (8u >> threadIndex()))
        copy(dst, src);
}

template <FixpAttr Attr>
uint64_t matrixPostprocess(uint64_t raw, int accumulatorType, int destinationType, uint64_t quant, uint64_t relu)
{
    constexpr int mode = static_cast<int>(Attr.PreQuant);
    if constexpr (mode == 0 && Attr.Relu == FixpReluMode::None)
        return raw;
    auto value = decodeNumber(accumulatorType, raw);
    if constexpr (mode == 12 || mode == 13) {
        int32_t x = std::bit_cast<int32_t>(uint32_t(raw));
        const int shift = ((quant >> 32) & 15) + 1;
        return encodeNumber(18, x >> shift, 1, true);
    }
    constexpr bool hasParameter = mode != 0 && mode != 1 && mode != 16;
    long double scale = hasParameter ? decodeNumber(1, uint32_t(quant) & 0xffffe000u) : 1.L;
    if (std::signbit(value)) {
        if constexpr (Attr.Relu == FixpReluMode::Relu)
            scale = 0;
        else if constexpr (Attr.Relu == FixpReluMode::LRelu || Attr.Relu == FixpReluMode::PRelu)
            scale = decodeNumber(1, (relu & 0x7ffff) << 13);
    }
    // FPATR classifies the accumulator before scaling or the intermediate
    // integer clamp. Negative infinity times a zero activation is the one
    // special-value case that proceeds as a finite zero.
    if (!std::isfinite(value) && !(std::isinf(value) && std::signbit(value) && scale == 0)) {
        if (integerCode(destinationType))
            return destinationType < 24 ? uint64_t{1} << (numericBits(destinationType) - 1) : 0;
        return encodeNumber(destinationType, value, 1, false);
    }
    if (scale == 0 && std::isinf(value))
        value = 0;
    else
        value *= scale;
    constexpr int width = (mode == 17 || mode == 18)                           ? 5 :
                          (mode == 2 || mode == 3 || mode == 23 || mode == 24) ? 9 :
                          (mode == 19 || mode == 20)                           ? 17 :
                                                                                 0;
    if constexpr (width != 0) {
        value = std::clamp(roundIntegral(value, 1), -std::ldexp(1.L, width - 1), std::ldexp(1.L, width - 1) - 1);
        uint64_t rawOffset = (quant >> 37) & ((1u << width) - 1);
        int64_t offset = (rawOffset & (1u << (width - 1))) ? int64_t(rawOffset) - (1 << width) : int64_t(rawOffset);
        value += offset;
    }
    if (integerCode(destinationType) && !std::isfinite(value))
        return destinationType < 24 ? uint64_t{1} << (numericBits(destinationType) - 1) : 0;
    return encodeNumber(destinationType, value, mode == 25 || mode == 28 ? 7 : 1, false);
}
template <typename S>
long double matrixScale(const S& scale, std::size_t row, std::size_t group)
{
    return number(read(scale, row, group));
}
// Matrix bundles snapshot all operands and all auxiliary outputs before any
// publication.
template <
    FixpAttr Attr, bool Accumulate, bool Bias, int ScaleMask, int SrcMask, int OutMask, typename D, typename A,
    typename B, typename C, typename SA, typename SB, typename CS, typename RI, typename Q, typename P, typename RO,
    typename GO>
void matrix(
    D& dst, const A& a, const B& b, const C& extra, const SA& scaleA, const SB& scaleB, const CS& cscale,
    const RI& rowIn, const Q& quantTile, const P& reluTile, RO& rowOut, GO& groupOut, uint64_t quantGpr,
    uint64_t reluGpr, std::size_t M, std::size_t N, std::size_t K)
{
    // The complete bundle owns its floating environment, including failures
    // during source reads or preparation of any auxiliary destination.
    InstructionStatus instruction;
    NumericStatus status;
    constexpr bool sharedA = A::Loc == Location::Shared, sharedB = B::Loc == Location::Shared;
    constexpr bool floating = !integral<dtype_t<A>>;
    constexpr int accumulatorType =
        floating ? type_fp32 : (code<dtype_t<A>> >= 24 && code<dtype_t<B>> >= 24 ? type_uint32 : type_int32);
    const std::size_t shard = (sharedA || sharedB) ? threadIndex() * (M <= 64 ? 16 : 32) : 0;
    const std::size_t rows = shard < M ? std::min<std::size_t>(validRows(dst), M - shard) : 0;
    require(N <= std::size_t(validCols(dst)), "matrix N exceeds destination valid columns");
    constexpr unsigned groupN = Attr.GroupNCode == 0 ? 0 : Attr.GroupNCode == 1 ? 8 : (Attr.GroupNCode - 1) * 16;
    const size_t groups = Attr.GroupMaxEn ? (N + groupN - 1) / groupN : 0;
    auto checkOutput = [&](const auto& target, size_t columns) {
        using T = plain_t<decltype(target)>;
        static_assert(T::Loc != Location::Shared);
        static_assert(std::is_nothrow_copy_assignable_v<typename T::TileRegisterType>);
        shape(target);
        require(
            rows <= size_t(validRows(target)) && columns <= size_t(validCols(target)),
            "matrix output does not cover result shape");
        checkAccess(target, 0, capacity<T>());
    };
    checkOutput(dst, N);
    if constexpr (OutMask & 1) {
        checkOutput(rowOut, 1);
        require(static_cast<const void*>(&dst) != static_cast<const void*>(&rowOut), "matrix outputs alias");
    }
    if constexpr (OutMask & 2) {
        checkOutput(groupOut, groups);
        require(static_cast<const void*>(&dst) != static_cast<const void*>(&groupOut), "matrix outputs alias");
    }
    if constexpr (OutMask == 3)
        require(
            static_cast<const void*>(&rowOut) != static_cast<const void*>(&groupOut), "matrix auxiliary outputs alias");
    std::vector<uint64_t> output(rows * N), rowResults(rows), groupResults;
    if constexpr (OutMask & 2)
        groupResults.resize(rows * groups);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t n = 0; n < N; ++n) {
            uint64_t acc = 0;
            if constexpr (Accumulate) {
                acc = readBits(extra, r, n);
                if constexpr (Attr.CScaleEn)
                    acc = encodeNumber(
                        accumulatorType,
                        std::ldexp(decodeNumber(accumulatorType, acc), -int(readBits(cscale, r, 0) & 255)), 1);
            }
            for (std::size_t k = 0; k < K; ++k) {
                auto av = [&] {
                    if constexpr (sharedA && Attr.TransA)
                        return read(a, k, r + shard);
                    else
                        return read(a, r + (sharedA ? shard : 0), k);
                }();
                auto bv = [&] {
                    if constexpr (sharedB && !Attr.TransB)
                        return read(b, n, k);
                    else
                        return read(b, k, n);
                }();
                if constexpr (floating) {
                    if (signalingNaN(code<dtype_t<A>>, scalarBits(av)) ||
                        signalingNaN(code<dtype_t<B>>, scalarBits(bv)))
                        status.raise(FE_INVALID);
                    long double x = number(av), y = number(bv);
                    if constexpr (ScaleMask & 1) {
                        constexpr auto group = code<dtype_t<A>> == type_fp4_hif4x2 ? 64 : 32;
                        if constexpr (code<dtype_t<A>> == type_fp4_hif4x2) {
                            auto word = readBits(scaleA, r + (sharedA ? shard : 0), k / group);
                            x *= std::ldexp(
                                decodeNumber(type_fp8_e6m2, word & 255),
                                ((word >> (8 + k % 64 / 8)) & 1) + ((word >> (16 + k % 64 / 4)) & 1));
                        } else
                            x *= matrixScale(scaleA, r + (sharedA ? shard : 0), k / group);
                    }
                    if constexpr (ScaleMask & 2) {
                        constexpr auto group = code<dtype_t<B>> == type_fp4_hif4x2 ? 64 : 32;
                        auto scale = [&] {
                            if constexpr (code<dtype_t<B>> == type_fp4_hif4x2) {
                                auto word = (SB::Loc == Location::Shared || SB::BFractal == BLayout::CubeM32) ?
                                                readBits(scaleB, n, k / group) :
                                                readBits(scaleB, k / group, n);
                                return std::ldexp(
                                    decodeNumber(type_fp8_e6m2, word & 255),
                                    ((word >> (8 + k % 64 / 8)) & 1) + ((word >> (16 + k % 64 / 4)) & 1));
                            } else if constexpr (SB::Loc == Location::Shared || SB::BFractal == BLayout::CubeM32)
                                return matrixScale(scaleB, n, k / group);
                            else
                                return matrixScale(scaleB, k / group, n);
                        }();
                        y *= scale;
                    }
                    volatile float left = float(x), right = float(y), addend = fromBits<float>(acc);
                    const auto value = std::fma(left, right, addend);
                    acc = std::isnan(value) ? uint64_t{0x7fc00000} : scalarBits(value);
                } else {
                    auto x = static_cast<int64_t>(number(av)), y = static_cast<int64_t>(number(bv));
                    acc = uint32_t(acc + uint64_t(x) * uint64_t(y));
                }
            }
            if constexpr (Bias) {
                if constexpr (floating)
                    acc = encodeNumber(
                        accumulatorType, decodeNumber(accumulatorType, acc) + number(read(extra, 0, n)), 1);
                else
                    acc = uint32_t(acc + readBits(extra, 0, n));
            }
            uint64_t q = quantGpr, p = reluGpr;
            if constexpr (SrcMask & 2)
                q = readBits(quantTile, 0, n);
            if constexpr (SrcMask & 4)
                p = readBits(reluTile, 0, n);
            output[r * N + n] = matrixPostprocess<Attr>(acc, accumulatorType, code<dtype_t<D>>, q, p);
        }
    auto maxStep = [&](uint64_t left, uint64_t right) {
        constexpr auto resultType = code<dtype_t<D>>;
        auto x = decodeNumber(resultType, left), y = decodeNumber(resultType, right);
        if constexpr (Attr.MaxAbsEn) {
            x = std::fabs(x);
            y = std::fabs(y);
        }
        if constexpr (Attr.MaxAbsEn) {
            left = encodeNumber(resultType, x, 0, integerCode(resultType));
            right = encodeNumber(resultType, y, 0, integerCode(resultType));
        }
        return minMax(resultType, left, right, true);
    };
    for (std::size_t r = 0; r < rows; ++r) {
        if constexpr (OutMask & 1) {
            auto v = maxStep(output[r * N], output[r * N]);
            for (std::size_t n = 1; n < N; ++n)
                v = maxStep(v, output[r * N + n]);
            if constexpr (SrcMask & 1)
                v = maxStep(readBits(rowIn, r, 0), v);
            rowResults[r] = v;
        }
        if constexpr (OutMask & 2)
            for (int g = 0; g < groups; ++g) {
                auto v = maxStep(output[r * N + g * groupN], output[r * N + g * groupN]);
                for (std::size_t n = g * groupN + 1; n < std::min(N, std::size_t((g + 1) * groupN)); ++n)
                    v = maxStep(v, output[r * N + n]);
                groupResults[r * groups + g] = v;
            }
    }
    // Finish every potentially throwing allocation/access on private copies.
    // Only the final, non-throwing carrier assignments publish the output group.
    auto stage = [&](const auto& target, size_t columns, const std::vector<uint64_t>& values) {
        auto result = target;
        produce(result, columns, rows, [&](auto r, auto c) { return values[r * columns + c]; });
        return result;
    };
    auto nextDst = stage(dst, N, output);
    auto nextRow = [&] {
        if constexpr (OutMask & 1)
            return stage(rowOut, 1, rowResults);
        else
            return noOperand;
    }();
    auto nextGroup = [&] {
        if constexpr (OutMask & 2)
            return stage(groupOut, groups, groupResults);
        else
            return noOperand;
    }();
    dst.data() = nextDst.data();
    if constexpr (OutMask & 1)
        rowOut.data() = nextRow.data();
    if constexpr (OutMask & 2)
        groupOut.data() = nextGroup.data();
    status.raise(std::fetestexcept(FE_ALL_EXCEPT));
}
template <
    FixpAttr Attr, bool Accumulate = false, bool Bias = false, int ScaleMask = 0, typename D, typename A, typename B,
    typename E = NoOperand, typename SA = NoOperand, typename SB = NoOperand>
void matrixBasic(
    D& dst, const A& a, const B& b, std::size_t M, std::size_t N, std::size_t K, const E& extra = noOperand,
    const SA& sa = noOperand, const SB& sb = noOperand)
{
    matrix<Attr, Accumulate, Bias, ScaleMask, 0, 0>(
        dst, a, b, extra, sa, sb, noOperand, noOperand, noOperand, noOperand, noOperand, noOperand, 0, 0, M, N, K);
}

template <typename T>
uint8_t cellByte(const T& tile, std::size_t row, std::size_t index)
{
    if constexpr (bits<dtype_t<T>> == 4)
        return readBits(tile, row, index * 2) | (readBits(tile, row, index * 2 + 1) << 4);
    else
        return readBits(tile, row, index / sizeof(dtype_t<T>)) >> ((index % sizeof(dtype_t<T>)) * 8);
}
template <typename D, typename F>
void produceBytes(D& dst, F fn, unsigned columns = 0)
{
    produce(dst, columns ? columns : validCols(dst), validRows(dst), [&](auto r, auto c) {
        if constexpr (bits<dtype_t<D>> == 4)
            return uint64_t((fn(r, c / 2) >> (c % 2 * 4)) & 15);
        else {
            uint64_t v = 0;
            for (unsigned i = 0; i < sizeof(dtype_t<D>); ++i)
                v |= uint64_t(fn(r, c * sizeof(dtype_t<D>) + i)) << (i * 8);
            return v;
        }
    });
}
template <typename D, typename A, typename B, typename I>
void permute(D& dst, A& a, B& b, I& indices)
{
    constexpr unsigned cellBytes = D::BFractal == BLayout::CubeM16 ? 8 : 4;
    produceBytes(dst, [&](auto r, auto i) {
        auto idx = cellByte(indices, r, i);
        require(idx < 2 * cellBytes, "TPERMUTE byte index is outside both source CELLs");
        return idx < cellBytes ? cellByte(a, r, i / cellBytes * cellBytes + idx) :
                                 cellByte(b, r, i / cellBytes * cellBytes + idx - cellBytes);
    });
}
template <typename D, typename S, typename C>
void shuffle(D& dst, S& src, C& controls, uint64_t control)
{
    const unsigned mode = control & 255, segment = (control >> 8) & 255, boundary = (control >> 16) & 255;
    require((control >> 24) == 0 && mode < 4 && segment < 5 && boundary < 2, "reserved TSHUF control");
    const unsigned width = 2u << segment;
    constexpr unsigned cellRows = S::BFractal == BLayout::CubeM16 ? 16 : 32;
    require(width <= cellRows, "TSHUF segment exceeds CELL rows");
    produce(dst, validCols(dst), validRows(dst), [&](auto r, auto c) {
        const unsigned shift = readBits(controls, r, c * bits<dtype_t<S>> / 32) & 31;
        const unsigned lane = r % cellRows, local = lane % width, base = r - local;
        int selected = mode == 0 ? int(local) - int(shift) :
                       mode == 1 ? local + shift :
                       mode == 2 ? local ^ shift :
                                   shift % width;
        bool valid = selected >= 0 && selected < int(width) && base + selected < unsigned(validRows(src));
        return valid ? readBits(src, base + selected, c) : boundary == 0 ? readBits(src, r, c) : uint64_t{0};
    });
}
template <typename D, typename A, typename B>
void pack(D& dst, A& a, B& b, uint64_t control)
{
    const unsigned left = control & 255, right = (control >> 8) & 255;
    require(
        control >> 32 == 0 && left >= 1 && left <= 4 && right >= 1 && right <= 4 && left + right <= 4,
        "invalid TPACK byte selection");
    // An assembled destination describes the parent; only this source's raw
    // words belong to the current writer. Do not read/write the next fragment.
    const unsigned columns = ((validCols(a) * sizeof(dtype_t<A>) + 3) / 4) * (4 / sizeof(dtype_t<D>));
    produceBytes(
        dst,
        [&](auto r, auto i) -> uint8_t {
            unsigned pos = i % 4, word = i / 4 * 4;
            return pos < left ? cellByte(a, r, word + pos) : pos < left + right ? cellByte(b, r, word + pos - left) : 0;
        },
        columns);
}
template <typename D, typename S>
void unpack(D& dst, S& src, uint64_t control)
{
    const unsigned offset = control & 255, count = (control >> 8) & 255;
    require(control >> 32 == 0 && count >= 1 && count <= 4 && offset + count <= 4, "invalid TUNPACK byte selection");
    produceBytes(dst, [&](auto r, auto i) -> uint8_t {
        return i % 4 < count ? cellByte(src, r, i / 4 * 4 + offset + i % 4) : 0;
    });
}
template <typename D>
void gprToTile(D& dst, uint64_t g0, uint64_t g1, uint64_t g2, uint64_t g3)
{
    const uint64_t words[] = {g0, g1, g2, g3};
    constexpr unsigned rows = D::BFractal == BLayout::CubeM16 ? 16 : 32;
    produce(dst, validCols(dst), validRows(dst), [&](auto r, auto c) {
        uint64_t v = 0;
        if (c >= 32 / rows)
            return v;
        for (unsigned bit = 0; bit < 8; ++bit) {
            unsigned plane = c * 8 + bit;
            v |= ((words[plane / (64 / rows)] >> ((plane % (64 / rows)) * rows + r)) & 1) << bit;
        }
        return v;
    });
}
inline std::mutex memoryAtomicMutex;
inline bool atomicType(std::string_view op, int type)
{
    if (op.ends_with("CAS"))
        return type == type_uint16 || type == type_uint32 || type == type_uint64;
    if (op.ends_with("INC") || op.ends_with("DEC") || op.ends_with("POPC"))
        return type == type_uint32;
    if (op.ends_with("ADD"))
        return type == type_fp16 || type == type_bf16 || type == type_fp32 || type == type_fp64 || type == type_int32 ||
               type == type_uint32 || type == type_uint64;
    if (op.ends_with("MIN") || op.ends_with("MAX"))
        return type == type_int32 || type == type_int64 || type == type_uint32 || type == type_uint64;
    return type == type_uint32 || type == type_uint64;
}
inline uint64_t atomicValue(std::string_view op, int type, uint64_t old, uint64_t value, uint64_t expected = 0)
{
    NumericStatus status; // GM atomics do not publish numerical status flags.
    if (op.ends_with("CAS"))
        return old == expected ? value : old;
    if (op.ends_with("EXCH"))
        return value;
    if (op.ends_with("INC"))
        return old >= value ? 0 : old + 1;
    if (op.ends_with("DEC"))
        return old == 0 || old > value ? value : old - 1;
    if (op.ends_with("AND"))
        return old & value;
    if (op.ends_with("XOR"))
        return old ^ value;
    if (op.ends_with("OR"))
        return old | value;
    if (op.ends_with("POPC"))
        return old + 1;
    auto x = decodeNumber(type, old), y = decodeNumber(type, value);
    if (op.ends_with("MAX"))
        return minMax(type, old, value, true);
    if (op.ends_with("MIN"))
        return minMax(type, old, value, false);
    if (integerCode(type))
        return old + value;
    return encodeNumber(type, x + y);
}
template <typename D, typename I, typename V, typename E = NoOperand>
void memoryAtomic(
    std::string_view op, D& dst, uint64_t base, const I& indices, const V& operand, unsigned columns, unsigned rows,
    IndexedByteRange range, const E& expected = noOperand)
{
    using Value = dtype_t<V>;
    require(range.min <= range.max, "invalid indexed byte range");
    require(atomicType(op, code<Value>), "unsupported atomic payload dtype");
    shape(operand);
    shape(indices);
    if constexpr (!std::is_same_v<plain_t<D>, NoOperand>) {
        if constexpr (D::ValidCol != DYNAMIC)
            columns = validCols(dst);
        if constexpr (D::ValidRow != DYNAMIC)
            rows = validRows(dst);
    } else {
        if constexpr (V::ValidCol != DYNAMIC)
            columns = validCols(operand);
        if constexpr (V::ValidRow != DYNAMIC)
            rows = validRows(operand);
    }
    require(
        columns && rows && columns <= unsigned(validCols(operand)) && rows <= unsigned(validRows(operand)),
        "atomic operand does not cover the requested rectangle");
    if constexpr (!std::is_same_v<plain_t<E>, NoOperand>) {
        static_assert(std::is_same_v<Value, dtype_t<E>>);
        shape(expected);
        require(
            columns <= unsigned(validCols(expected)) && rows <= unsigned(validRows(expected)), "CAS expected shape");
    }
    if constexpr (!std::is_same_v<plain_t<D>, NoOperand>) {
        static_assert(std::is_same_v<Value, dtype_t<D>>);
        require(columns <= physicalCols<D>() && rows <= physicalRows<D>(), "observed atomic output too small");
        checkAccess(dst, 0, capacity<D>());
    }
    require(
        columns <= unsigned(validCols(indices)) && rows <= unsigned(validRows(indices)),
        "atomic dimensions exceed index");
    require(columns <= I::Cols && rows <= I::Rows, "atomic operation exceeds index shape");
    struct Update {
        uintptr_t address;
        uint64_t value, expected;
    };
    std::vector<Update> updates;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < columns; ++c) {
            auto address = indexedAddress(
                reinterpret_cast<const void*>(base), byteDisplacement(indices, r, c), range, sizeof(Value));
            require(address % sizeof(Value) == 0, "atomic address is misaligned");
            uint64_t exp = 0;
            if constexpr (!std::is_same_v<E, NoOperand>)
                exp = readBits(expected, r, c);
            updates.push_back({address, readBits(operand, r, c), exp});
        }
    std::vector<uint64_t> observed(updates.size());
    {
        std::lock_guard lock(memoryAtomicMutex);
        for (unsigned i = 0; i < updates.size(); ++i) {
            auto u = updates[i];
            uint64_t old = 0;
            std::memcpy(&old, reinterpret_cast<const void*>(u.address), sizeof(Value));
            observed[i] = old;
            auto next = atomicValue(op, code<Value>, old, u.value, u.expected);
            std::memcpy(reinterpret_cast<void*>(u.address), &next, sizeof(Value));
        }
    }
    if constexpr (!std::is_same_v<D, const NoOperand> && !std::is_same_v<D, NoOperand>)
        produce(
            dst, columns, rows, [&](auto r, auto c) { return observed[r * columns + c]; }, 15, true, false, D::Cols,
            true);
}
template <typename I>
void memoryPopcount(uint64_t base, const I& indices, unsigned columns, unsigned rows, IndexedByteRange range)
{
    require(range.min <= range.max, "invalid indexed byte range");
    shape(indices);
    if constexpr (I::ValidCol != DYNAMIC)
        columns = validCols(indices);
    if constexpr (I::ValidRow != DYNAMIC)
        rows = validRows(indices);
    require(
        columns <= unsigned(validCols(indices)) && rows <= unsigned(validRows(indices)),
        "atomic dimensions exceed index");
    std::vector<uintptr_t> addresses;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < columns; ++c) {
            auto p = indexedAddress(reinterpret_cast<const void*>(base), byteDisplacement(indices, r, c), range, 4);
            require(p % 4 == 0, "MSCATTER.POPC address is misaligned");
            addresses.push_back(p);
        }
    std::lock_guard lock(memoryAtomicMutex);
    for (auto p : addresses) {
        uint32_t value;
        std::memcpy(&value, reinterpret_cast<const void*>(p), 4);
        ++value;
        std::memcpy(reinterpret_cast<void*>(p), &value, 4);
    }
}
template <typename E>
uint64_t globalElement(const void* base, std::size_t index)
{
    uint64_t raw = 0;
    if constexpr (bits<E> == 4)
        return (std::to_integer<unsigned>(*globalAddress(base, index / 2, 1)) >> (index % 2 * 4)) & 15;
    else {
        std::memcpy(&raw, globalAddress(base, index * sizeof(E), sizeof(E)), sizeof(E));
        return raw;
    }
}
template <WeightLayoutEnum Layout, int Mask = 1, typename D, typename G>
void weightLoad(D& dst, const G& src, WeightTLOADParams params)
{
    if (skipSharedProducer(dst, Mask))
        return;
    const unsigned ci = params.shape_word & 65535, co = (params.shape_word >> 16) & 65535;
    const unsigned kh = (params.shape_word >> 32) & 255, kw = (params.shape_word >> 40) & 255;
    const uint64_t nstart = uint32_t(params.start_word), kstart = params.start_word >> 32;
    constexpr unsigned c0 = 256 / bits<dtype_t<G>>;
    const unsigned channels = (ci + c0 - 1) / c0 * c0;
    require((params.shape_word >> 48) == 0 && ci && co && kh && kw, "invalid weight TLOAD shape word");
    require(
        nstart + validRows(dst) <= co && kstart + validCols(dst) <= uint64_t(kh) * kw * channels,
        "weight TLOAD window exceeds source shape");
    require(kstart % c0 == 0 && validCols(dst) % c0 == 0, "weight TLOAD K window is not C0 aligned");
    produce(
        dst, validCols(dst), validRows(dst),
        [&](auto r, auto c) {
            auto k = kstart + c, n = nstart + r;
            auto channel = k % channels, spatial = k / channels;
            if (channel >= ci)
                return uint64_t{0};
            auto index =
                Layout == OHWI2NK ? (n * kh * kw + spatial) * ci + channel : (n * ci + channel) * kh * kw + spatial;
            return globalElement<dtype_t<G>>(src.data(), index);
        },
        Mask);
}
inline thread_local std::array<std::shared_ptr<SharedStorage>, 64> sharedSlots{};
template <unsigned Slot, int Mask, typename T>
void publishSlot(SharedTile<T>& dst)
{
    static_assert(Slot < 64 && std::popcount(unsigned(Mask)) == 1, "Shared slot requires one producer PE");
    sharedSlots[Slot] = dst.cpuStorage();
    if (!currentCore || !(Mask & (8u >> threadIndex())))
        return;
    auto& storage = sharedRecord(dst);
    resolveShared(storage);
    require(storage.published, "Shared slot producer did not publish its parent");
    std::lock_guard lock(currentCore->mutex);
    auto& core = *currentCore;
    core.sharedSlots[{Slot, core.slotPublished[Slot]++}] = storage.payload;
    currentCore->changed.notify_all();
}
template <unsigned Slot, typename T>
void acquireSlot(SharedTile<T>& dst)
{
    static_assert(Slot < 64, "Shared slot requires S0..S63");
    if (!currentCore) {
        dst.cpuStorage() = sharedSlots[Slot];
        dst.handle_ref() = nextSharedHandle++;
        return;
    }
    auto& core = *currentCore;
    std::unique_lock lock(core.mutex);
    const auto key = std::make_pair(Slot, core.slotConsumed[Slot][threadIndex()]);
    core.slotWaiters |= 1u << threadIndex();
    core.changed.notify_all();
    core.changed.wait(lock, [&] {
        return core.sharedSlots.contains(key) || core.error || (core.finished | core.slotWaiters) == core.activeMask;
    });
    core.slotWaiters &= ~(1u << threadIndex());
    if (core.error)
        std::rethrow_exception(core.error);
    require(core.sharedSlots.contains(key), "Shared slot has no producer generation");
    const auto& payload = core.sharedSlots.at(key);
    require(payload.size() == capacity<SharedTile<T>>(), "Shared slot capacity differs from its consumer");
    dst.handle_ref() = nextSharedHandle++;
    dst.cpuStorage() = std::make_shared<SharedStorage>();
    auto& storage = sharedRecord(dst);
    storage.payload = payload;
    storage.published = true;
    ++core.slotConsumed[Slot][threadIndex()];
    bool consumed = true;
    for (unsigned pe = 0; pe < 4; ++pe)
        if ((core.activeMask & (1u << pe)) && core.slotConsumed[Slot][pe] <= key.second)
            consumed = false;
    if (consumed)
        core.sharedSlots.erase(key);
}
template <unsigned SlotA, typename A, unsigned SlotB, typename B, FixpAttr Attr, typename D>
void matrixSlot(D& dst)
{
    SharedTile<typename A::LocalTileType> a;
    SharedTile<typename B::LocalTileType> b;
    acquireSlot<SlotA>(a);
    acquireSlot<SlotB>(b);
    matrixBasic<Attr>(dst, a, b, A::ValidRow, Attr.TransB ? B::ValidCol : B::ValidRow, A::ValidCol);
}

template <int Mask, typename D, typename S>
void groupMove(D& dst, uint64_t peer, const S& src)
{
    shape(dst);
    shape(src);
    require(
        capacity<D>() == capacity<S>() && validRows(dst) == validRows(src) && validCols(dst) == validCols(src),
        "GMOV source and destination geometry differ");
    checkAccess(dst, 0, capacity<D>());
    checkAccess(src, 0, capacity<S>());
    require(peer < 4, "GMOV peer identity is outside Core4");
    if (!currentCore) {
        require(peer == threadIndex(), "GMOV peer exchange requires linx_cpu::runCore");
        if (Mask & (8u >> threadIndex()))
            copy(dst, src);
        return;
    }
    auto& core = *currentCore;
    // A one-PE model launch admits self movement without a Core4 rendezvous.
    if (core.activeMask == 1) {
        require(peer == 0, "GMOV peer is not active");
        if (Mask & 8)
            copy(dst, src);
        return;
    }
    std::unique_lock lock(core.mutex);
    require(core.activeMask == 15, "GMOV requires all four PEs");
    if (core.error)
        std::rethrow_exception(core.error);
    require(core.finished == 0, "GMOV participant exited before the collective");
    const auto generation = core.generation;
    auto& entry = core.copies[threadIndex()];
    entry.destination = bytes(dst);
    entry.capacity = capacity<D>();
    entry.rows = validRows(src);
    entry.cols = validCols(src);
    entry.physicalRows = physicalRows<S>();
    entry.physicalCols = physicalCols<S>();
    entry.type = code<dtype_t<S>>;
    entry.layout = static_cast<int>(S::BFractal);
    entry.peer = peer;
    entry.mask = Mask;
    entry.source.assign(bytes(src), bytes(src) + capacity<S>());
    if (++core.arrived == 4) {
        for (unsigned pe = 0; pe < 4; ++pe) {
            const auto& item = core.copies[pe];
            const auto& from = core.copies[item.peer];
            const auto& first = core.copies[0];
            require(
                from.source.size() == item.capacity && item.source.size() == first.source.size() &&
                    item.rows == first.rows && item.cols == first.cols && item.type == first.type &&
                    item.layout == first.layout && item.mask == first.mask && item.physicalRows == first.physicalRows &&
                    item.physicalCols == first.physicalCols,
                "GMOV peers disagree on geometry, dtype, or mask");
        }
        // Validate the whole collective before writing any participant's output.
        for (unsigned pe = 0; pe < 4; ++pe) {
            const auto& item = core.copies[pe];
            const auto& from = core.copies[item.peer];
            if (item.mask & (8u >> pe))
                std::memcpy(item.destination, from.source.data(), item.capacity);
        }
        core.arrived = 0;
        ++core.generation;
        core.changed.notify_all();
    } else {
        core.changed.wait(lock, [&] { return core.generation != generation || core.error; });
        if (core.error)
            std::rethrow_exception(core.error);
    }
}

template <typename D, typename S>
void sharedNDtoCube(D& dst, const S& src, unsigned rows, unsigned columns)
{
    const auto* base = [&] {
        if constexpr (requires { src.parent(); })
            return bytes(src.parent()) + (src.GetRangeBase() + S::Offset) * 128;
        else
            return bytes(src);
    }();
    constexpr auto stride = [] {
        if constexpr (requires { typename S::ParentTile; })
            return S::ParentTile::Cols;
        else
            return S::Cols;
    }();
    produce(dst, columns, rows, [&](auto r, auto c) { return globalElement<dtype_t<D>>(base, r * stride + c); });
}

template <typename D>
void publishShared(D& dst, unsigned mask, bool publish)
{
    auto& storage = sharedRecord(dst);
    if (currentCore) {
        auto& core = *currentCore;
        std::unique_lock lock(core.mutex);
        if (core.error)
            std::rethrow_exception(core.error);
        const auto pe = threadIndex();
        const auto ordinal = core.sharedSequence[mask][pe]++;
        auto exchangeOwner = sharedExchange(core, mask, ordinal);
        auto& exchange = *exchangeOwner;
        unsigned participants = 0;
        for (unsigned worker = 0; worker < 4; ++worker)
            if (mask & (8u >> worker))
                participants |= 1u << worker;
        require((participants & ~core.activeMask) == 0, "Shared producer needs all selected PEs");
        if (participants & (1u << pe)) {
            exchange.sources[pe] = storage.payload;
            exchange.arrived |= 1u << pe;
        }
        if (!exchange.ready && exchange.arrived == participants) {
            const bool singleton = std::popcount(mask) == 1;
            unsigned issuer = std::countr_zero(participants);
            auto result = exchange.sources[issuer];
            if (singleton)
                result = exchange.sources[issuer];
            else
                for (unsigned worker = 0; worker < 4; ++worker)
                    if (participants & (1u << worker)) {
                        require(
                            exchange.sources[worker].size() == result.size(), "Shared producers disagree on capacity");
                        auto first = result.size() * worker / 4, last = result.size() * (worker + 1) / 4;
                        std::copy(
                            exchange.sources[worker].begin() + first, exchange.sources[worker].begin() + last,
                            result.begin() + first);
                    }
            exchange.result = std::move(result);
            for (auto& source : exchange.sources)
                std::vector<std::byte>().swap(source);
            exchange.ready = true;
            core.changed.notify_all();
        }
        if (participants & (1u << pe)) {
            core.changed.wait(lock, [&] {
                return exchange.ready || core.error || (core.finished & participants & ~exchange.arrived);
            });
            if (core.error)
                std::rethrow_exception(core.error);
            require(exchange.ready, "Shared producer participant exited before publication");
            require(exchange.result.size() == storage.payload.size(), "Shared participants disagree on capacity");
            storage.payload = exchange.result;
        } else {
            // A masked-out producer is a no-op and cannot wait for selected
            // PEs. Resolve the generation lazily if this PE later consumes it.
            storage.context = core.shared_from_this();
            storage.pending = exchangeOwner;
            storage.participants = participants;
        }
        retireSharedExchanges(core);
    }
    storage.published = publish;
}
} // namespace linx_cpu
PTO_CPU_TARGET_NAMESPACE_END
} // namespace pto
#endif
