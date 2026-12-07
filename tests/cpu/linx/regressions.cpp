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
#include <array>
#include <cassert>
#include <cfenv>
#include <chrono>
#include <limits>
#include <memory>
using namespace pto;

template <class F>
void rejects(F fn)
{
    bool failed = false;
    try {
        fn();
    } catch (const std::exception&) {
        failed = true;
    }
    assert(failed);
}

void collectivePreflight()
{
    using V = Tile<Location::Vec, float, 1, 32, BLayout::RowMajor, 1, DYNAMIC>;
    std::array<V, 4> source{V(16), V(32), V(32), V(32)};
    std::array<V, 4> dest{V(16), V(32), V(32), V(32)};
    for (unsigned pe = 0; pe < 4; ++pe) {
        TEXPANDS(source[pe], 1.f);
        TEXPANDS(dest[pe], 99.f);
    }
    rejects([&] {
        linx_cpu::runCore([&] {
            auto pe = get_thread_idx();
            GMOV(dest[pe], 0, source[pe]);
        });
    });
    for (auto& v : dest)
        assert(linx_cpu::read(v, 0, 0) == 99.f);
    using Narrow = Tile<Location::Vec, float, 4, 32, BLayout::RowMajor, 2, 32>;
    using Wide = Tile<Location::Vec, float, 2, 64, BLayout::RowMajor, 2, 32>;
    Narrow narrowIn, narrowOut;
    std::array<Wide, 4> wideIn, wideOut;
    TEXPANDS(narrowIn, 1.f);
    TEXPANDS(narrowOut, 99.f);
    for (unsigned pe = 0; pe < 4; ++pe) {
        TEXPANDS(wideIn[pe], 1.f);
        TEXPANDS(wideOut[pe], 99.f);
    }
    rejects([&] {
        linx_cpu::runCore([&] {
            auto pe = get_thread_idx();
            if (pe == 0)
                GMOV(narrowOut, 0, narrowIn);
            else
                GMOV(wideOut[pe], 0, wideIn[pe]);
        });
    });
    assert(linx_cpu::read(narrowOut, 0, 0) == 99.f);
    for (auto& v : wideOut)
        assert(linx_cpu::read(v, 0, 0) == 99.f);
    rejects([&] { GMOV(dest[0], 0, source[1]); });
    // A zero mask neither validates a runtime peer nor consumes a writer stage.
    using P = Tile<Location::Vec, float, 1, 32>;
    P input;
    TileWriter<P> writer;
    auto stage = writer.single<P>(0);
    GMOV<0>(stage, UINT64_MAX, input);
    TEXPANDS(stage, 3.f);
    assert(linx_cpu::read(writer.finish(), 0, 0) == 3.f);
}

void conversionStatus()
{
    using F = VecTileM32<float, 32, 1>;
    using H = VecTileM32<__half, 32, 1>;
    F src;
    H dst;
    TEXPANDS(src, 0x1.8p-24f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TCVT(dst, src);
    int flags = std::fetestexcept(FE_ALL_EXCEPT);
    assert(linx_cpu::readBits(dst, 0, 0) == 2);
    assert((flags & (FE_UNDERFLOW | FE_INEXACT)) == (FE_UNDERFLOW | FE_INEXACT));
    TEXPANDS(src, 0x1p-24f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TCVT(dst, src);
    assert(!(std::fetestexcept(FE_UNDERFLOW | FE_INEXACT)));
    TEXPANDS(src, 1e10f);
    std::feclearexcept(FE_ALL_EXCEPT);
    std::feraiseexcept(FE_DIVBYZERO);
    TCVT<LINX_RTZ>(dst, src);
    flags = std::fetestexcept(FE_ALL_EXCEPT);
    assert(linx_cpu::readBits(dst, 0, 0) == 0x7bff);
    assert((flags & (FE_OVERFLOW | FE_INEXACT | FE_DIVBYZERO)) == (FE_OVERFLOW | FE_INEXACT | FE_DIVBYZERO));
    // Rounding to the smallest normal must not signal underflow after rounding.
    TEXPANDS(src, 0x1.ffcp-15f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TCVT(dst, src);
    assert(linx_cpu::readBits(dst, 0, 0) == 0x400);
    assert(!std::fetestexcept(FE_UNDERFLOW));
    // Only target exceptions are published; host decoding/rounding is internal.
    const int rounding = std::fegetround();
    std::fesetround(FE_DOWNWARD);
    for (auto raw : {0x7fc00001u, 0x7f800001u}) {
        TEXPANDS(src, std::bit_cast<float>(raw));
        std::feclearexcept(FE_ALL_EXCEPT);
        TCVT(dst, src);
        assert(linx_cpu::readBits(dst, 0, 0) == 0x7e00);
        assert(std::fetestexcept(FE_ALL_EXCEPT) == (raw == 0x7f800001u ? FE_INVALID : 0));
        assert(std::fegetround() == FE_DOWNWARD);
    }
    std::fesetround(rounding);
    VecTileM32<__fp8_e6m2, 32, 1> scale;
    for (auto raw : {0u, 0x8000u, 0x7c00u}) {
        TEXPANDS(dst, linx_cpu::fromBits<__half>(raw));
        std::feclearexcept(FE_ALL_EXCEPT);
        TCVT(scale, dst);
        const bool infinite = raw == 0x7c00u;
        assert(linx_cpu::readBits(scale, 0, 0) == (infinite ? 255u : 0u));
        assert(std::fetestexcept(FE_ALL_EXCEPT) == ((infinite ? FE_OVERFLOW : FE_UNDERFLOW) | FE_INEXACT));
    }
}

void arithmeticStatus()
{
    using F = Tile<Location::Vec, float, 1, 32>;
    F a, b, dst;
    TEXPANDS(a, std::numeric_limits<float>::max());
    std::feclearexcept(FE_ALL_EXCEPT);
    TADD(dst, a, a);
    assert(linx_cpu::readBits(dst, 0, 0) == 0x7f800000);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == (FE_OVERFLOW | FE_INEXACT));
    Tile<Location::Vec, int64_t, 1, 16> minimum, absolute;
    TEXPANDS(minimum, INT64_MIN);
    std::feclearexcept(FE_ALL_EXCEPT);
    TABS(absolute, minimum);
    assert(linx_cpu::readBits(absolute, 0, 0) == uint64_t{1} << 63);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == 0);
    TEXPANDS(a, std::numeric_limits<float>::min());
    TEXPANDS(b, 0.5f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TMUL(dst, a, b);
    assert(linx_cpu::readBits(dst, 0, 0) == 0x400000);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == 0);
    TEXPANDS(b, 0.1f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TMUL(dst, a, b);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == (FE_UNDERFLOW | FE_INEXACT));
    for (auto raw : {0x7f800001u, 0x7fc00001u}) {
        TEXPANDS(a, std::bit_cast<float>(raw));
        std::feclearexcept(FE_ALL_EXCEPT);
        TADD(dst, a, b);
        assert(linx_cpu::readBits(dst, 0, 0) == 0x7fc00000);
        assert(std::fetestexcept(FE_ALL_EXCEPT) == (raw == 0x7f800001u ? FE_INVALID : 0));
    }
    Tile<Location::Vec, __half, 1, 64> half, halfOut;
    TEXPANDS(half, linx_cpu::fromBits<__half>(0x7bff));
    std::feclearexcept(FE_ALL_EXCEPT);
    TADD(halfOut, half, half);
    assert(linx_cpu::readBits(halfOut, 0, 0) == 0x7c00);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == (FE_OVERFLOW | FE_INEXACT));
    Tile<Location::Vec, double, 1, 16> x, y, z;
    TEXPANDS(x, 1.0);
    TEXPANDS(y, 0x1.8p-53);
    const auto rounding = std::fegetround();
    for (const auto mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        std::feclearexcept(FE_ALL_EXCEPT);
        TADD(z, x, y);
        assert(linx_cpu::readBits(z, 0, 0) == 0x3ff0000000000001ULL);
        assert(std::fetestexcept(FE_ALL_EXCEPT) == FE_INEXACT);
        assert(std::fegetround() == mode);
    }
    std::fesetround(rounding);
    TEXPANDS(a, std::bit_cast<float>(0x7f800001u));
    std::feclearexcept(FE_ALL_EXCEPT);
    TSQRT(dst, a);
    assert(linx_cpu::readBits(dst, 0, 0) == 0x7fc00000);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == FE_INVALID);
    TEXPANDS(a, 0.f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TRECIP(dst, a);
    assert(linx_cpu::readBits(dst, 0, 0) == 0x7f800000);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == FE_DIVBYZERO);
    TEXPANDS(a, 100.f);
    std::feclearexcept(FE_ALL_EXCEPT);
    TEXP(dst, a);
    assert(linx_cpu::readBits(dst, 0, 0) == 0x7f800000);
    assert(std::fetestexcept(FE_ALL_EXCEPT) == (FE_OVERFLOW | FE_INEXACT));
}

void sharedLifetime()
{
    using P = Tile<Location::Vec, float, 4, 8>;
    P source, result;
    std::weak_ptr<linx_cpu::SharedStorage> old;
    {
        SharedTile<P> tile;
        TEXPANDS(source, 1.f);
        TMOV<8>(tile, source);
        old = tile.cpuStorage();
        {
            auto alias = tile;
            TEXPANDS(source, 2.f);
            TMOV<8>(tile, source);
            assert(!old.expired());
            TMOV(result, alias);
            assert(linx_cpu::read(result, 0, 0) == 1.f);
        }
        assert(old.expired());
        TMOV(result, tile);
        assert(linx_cpu::read(result, 0, 0) == 2.f);
        old = tile.cpuStorage();
    }
    assert(old.expired());
    std::array<SharedTile<P>, 4> escaped;
    linx_cpu::runCore([&] {
        const auto pe = get_thread_idx();
        if (pe == 1)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        for (unsigned iteration = 0; iteration < 128; ++iteration) {
            std::weak_ptr<linx_cpu::SharedStorage> live;
            {
                P src, dst;
                TEXPANDS(src, float(iteration));
                SharedTile<P> tile;
                TMOV<8>(tile, src);
                live = tile.cpuStorage();
                TMOV(dst, tile);
                assert(linx_cpu::read(dst, 0, 0) == float(iteration));
            }
            assert(live.expired());
        }
        linx_cpu::syncCore();
        if (pe == 0)
            assert(linx_cpu::currentCore->sharedExchanges.empty());
        linx_cpu::syncCore();
        P src;
        TEXPANDS(src, 17.f);
        SharedTile<P> tile;
        TMOV<8>(tile, src);
        escaped[pe] = tile; // The masked-out PEs have not resolved their payload yet.
    });
    for (auto& tile : escaped) {
        TMOV(result, tile);
        assert(linx_cpu::read(result, 0, 0) == 17.f);
    }
    rejects([&] {
        linx_cpu::runCore(
            [&] {
                SharedTile<P> tile;
                TMOV<1>(tile, source); // PE3 is absent in a one-PE launch.
            },
            {1, {}});
    });
}

void packedIndexed()
{
    using P = Tile<Location::Vec, __uint4x2, 1, 64>;
    using I = Tile<Location::Vec, int32_t, 1, 32>;
    using Mask = Tile<Location::Vec, uint8_t, 1, 32>;
    std::array<__uint4x2, 32> input{}, output{};
    std::array<int32_t, 32> indices{};
    std::array<uint8_t, 32> active{};
    for (int c = 0; c < 32; ++c) {
        input[c] = linx_cpu::fromBits<__uint4x2>(c + 64);
        indices[c] = 31 - c;
        active[c] = c % 2;
    }
    I ix;
    P values;
    Mask mask;
    global_tensor<int32_t, RowMajor<1, 32>> gi(indices.data());
    global_tensor<uint8_t, RowMajor<1, 32>> gp(active.data());
    global_tensor<__uint4x2, RowMajor<1, 64>> gm(input.data()), out(output.data());
    TLOAD(ix, gi);
    TLOAD(mask, gp);
    MGATHER(values, gm, ix);
    TSTORE(out, values);
    for (int c = 0; c < 32; ++c)
        assert(linx_cpu::scalarBits(output[c]) == uint64_t(95 - c));
    MSCATTER(out, values, ix);
    for (int c = 0; c < 32; ++c)
        assert(linx_cpu::scalarBits(output[c]) == linx_cpu::scalarBits(input[c]));
    // Disabled pairs must not generate addresses, including invalid indices.
    for (int c = 0; c < 32; c += 2)
        indices[c] = INT32_MAX;
    TLOAD(ix, gi);
    MGATHER_MASK(values, gm, ix, mask, IndexedByteRange{0, 31});
    TSTORE(out, values);
    for (int c = 0; c < 32; ++c)
        assert(linx_cpu::scalarBits(output[c]) == uint64_t(c % 2 ? 95 - c : 0));
    for (auto& value : output)
        value = linx_cpu::fromBits<__uint4x2>(0xee);
    MSCATTER_MASK(out, values, ix, mask, IndexedByteRange{0, 31});
    for (int c = 0; c < 32; ++c)
        assert(linx_cpu::scalarBits(output[c]) == uint64_t(c % 2 ? 0xee : c + 64));
}

void indexedMappedBounds()
{
    Tile<Location::Vec, float, 1, 32> padded;
    Tile<Location::Vec, int32_t, 1, 32, BLayout::RowMajor, 1, 1> single;
    TEXPANDS(single, 0);
    float one = 1.f;
    global_tensor<float, RowMajor<1, 1>> source(&one);
    MGATHER<decltype(padded)&, decltype(single)&, decltype(source), TmaPadValue::Max>(padded, source, single);
    assert(linx_cpu::readBits(padded, 0, 0) == 0x3f800000);
    for (unsigned c = 1; c < 32; ++c)
        assert(linx_cpu::readBits(padded, 0, c) == 0x7f7fffff);
    using V = Tile<Location::Vec, uint32_t, 1, 32>;
    using I = Tile<Location::Vec, int32_t, 1, 32>;
    std::array<std::byte, 128> storage{};
    constexpr uintptr_t base = 0x4000000000ULL;
    std::array<linx_cpu::MemoryRegion, 1> mappings{{{base, storage}}};
    linx_cpu::runCore(
        [&] {
            V value;
            I offsets;
            TEXPANDS(value, 9u);
            global_tensor<uint32_t, RowMajor<1, 32>> gm(reinterpret_cast<uint32_t*>(base));
            for (int off : {-4, 128, 1}) {
                TEXPANDS(offsets, off);
                rejects([&] { MGATHER(value, gm, offsets); });
                rejects([&] { MSCATTER(gm, value, offsets); });
                assert(linx_cpu::read(value, 0, 0) == 9u);
            }
        },
        {1, mappings});
    for (auto byte : storage)
        assert(byte == std::byte{});
}

void integerSequences()
{
    Tile<Location::Vec, uint64_t, 1, 16> seq;
    TCI(seq, UINT64_MAX);
    for (unsigned c = 0; c < 16; ++c)
        assert(linx_cpu::readBits(seq, 0, c) == UINT64_MAX + uint64_t(c));
}

void atomicDimensionsAndPreflight()
{
    using U = Tile<Location::Vec, uint32_t, 1, 32>;
    using I = Tile<Location::Vec, int32_t, 1, 32>;
    U value, old;
    I index;
    std::array<uint32_t, 32> memory{};
    TEXPANDS(value, 1u);
    TEXPANDS(index, 0);
    // Static axes come from the type, even when conflicting runtime arguments are supplied.
    MGATHER_ADD(old, reinterpret_cast<uint64_t>(memory.data()), index, value, 1, 0);
    assert(memory[0] == 32);
    MSCATTER_POPC(reinterpret_cast<uint64_t>(memory.data()), index, 0, 0);
    assert(memory[0] == 64);
    // CAS additionally supports U16; output static axes select the active domain.
    Tile<Location::Vec, uint16_t, 1, 64, BLayout::RowMajor, 1, 32> old16;
    Tile<Location::Vec, uint16_t, 1, 64, BLayout::RowMajor, 1, DYNAMIC> expected16(32), replacement16(32);
    std::array<uint16_t, 32> memory16{};
    TEXPANDS(expected16, uint16_t{0});
    TEXPANDS(replacement16, uint16_t{7});
    for (unsigned c = 0; c < 32; ++c)
        linx_cpu::writeBits(index, 0, c, 2 * c);
    MGATHER_CAS(old16, reinterpret_cast<uint64_t>(memory16.data()), index, expected16, replacement16, 1, 0);
    for (unsigned c = 0; c < 32; ++c) {
        assert(memory16[c] == 7);
        assert(linx_cpu::readBits(old16, 0, c) == 0);
    }
    using DU = Tile<Location::Vec, uint32_t, 1, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
    using DI = Tile<Location::Vec, int32_t, 1, 32, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
    DU dynamicValue(1, 32), dynamicOld(1, 32);
    DI dynamicIndex(1, 32);
    TEXPANDS(dynamicValue, 1u);
    TEXPANDS(dynamicOld, 99u);
    TEXPANDS(dynamicIndex, 0);
    MGATHER_ADD(dynamicOld, reinterpret_cast<uint64_t>(memory.data()), dynamicIndex, dynamicValue, 2, 1);
    assert(memory[0] == 66);
    for (unsigned c = 2; c < 32; ++c)
        assert(linx_cpu::readBits(dynamicOld, 0, c) == 0);
    // Neither stores nor atomics may commit early lanes before a later address faults.
    constexpr uintptr_t base = 0x4000000000ULL;
    std::array<std::byte, 124> storage{};
    std::array<linx_cpu::MemoryRegion, 1> mappings{{{base, storage}}};
    linx_cpu::runCore(
        [&] {
            for (int c = 0; c < 32; ++c)
                linx_cpu::writeBits(index, 0, c, 4 * c);
            TEXPANDS(old, 99u);
            global_tensor<uint32_t, RowMajor<1, 32>> gm(reinterpret_cast<uint32_t*>(base));
            rejects([&] { TSTORE(gm, value); });
            rejects([&] { MGATHER_ADD(old, base, index, value, 32); });
            for (unsigned c = 0; c < 32; ++c)
                assert(linx_cpu::readBits(old, 0, c) == 99);
        },
        {1, mappings});
    for (auto byte : storage)
        assert(byte == std::byte{});
    global_tensor<uint32_t, RowMajor<1, 16>> small(memory.data());
    rejects([&] { TSTORE(small, value); });
    Tile<Location::Vec, float, 1, 32> fp;
    TEXPANDS(fp, 1.f);
    rejects([&] { MSCATTER_AND(reinterpret_cast<uint64_t>(memory.data()), index, fp, 32); });
    // Floating atomics use RNE internally and do not publish numerical flags.
    std::array<float, 32> floats{};
    floats.fill(std::numeric_limits<float>::max());
    TEXPANDS(fp, std::numeric_limits<float>::max());
    const auto rounding = std::fegetround();
    std::fesetround(FE_DOWNWARD);
    std::feclearexcept(FE_ALL_EXCEPT);
    std::feraiseexcept(FE_DIVBYZERO);
    MSCATTER_ADD(reinterpret_cast<uint64_t>(floats.data()), index, fp, 32);
    assert(std::isinf(floats[0]));
    assert(std::fetestexcept(FE_ALL_EXCEPT) == FE_DIVBYZERO);
    assert(std::fegetround() == FE_DOWNWARD);
    std::fesetround(rounding);
}

void localIndexPreflight()
{
    using V = Tile<Location::Vec, uint32_t, 2, 32>;
    using I = Tile<Location::Vec, int64_t, 2, 32>;
    V input, output;
    I indices;
    TEXPANDS(input, 17u);
    TEXPANDS(output, 99u);
    TEXPANDS(indices, int64_t{0});
    rejects([&] { TSCATTER(output, input, indices); });
    assert(linx_cpu::readBits(output, 0, 0) == 99);
    for (int64_t invalid : std::array<int64_t, 3>{-1, 2, INT64_MAX}) {
        linx_cpu::writeBits(indices, 1, 31, uint64_t(invalid));
        rejects([&] { TGATHER(output, input, indices); });
        rejects([&] { TSCATTER(output, input, indices); });
        assert(linx_cpu::readBits(output, 0, 0) == 99);
    }
    using Partial = Tile<Location::Vec, uint32_t, 4, 32, BLayout::RowMajor, 4, 16>;
    using Source = Tile<Location::Vec, uint32_t, 2, 32, BLayout::RowMajor, 2, 16>;
    Partial padded;
    Source values, positions;
    std::memset(linx_cpu::bytes(padded), 0xff, linx_cpu::capacity<Partial>());
    TEXPANDS(values, 17u);
    for (unsigned r = 0; r < 2; ++r)
        for (unsigned c = 0; c < 16; ++c)
            linx_cpu::writeBits(positions, r, c, r + 2);
    TSCATTER(padded, values, positions);
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 32; ++c)
            assert(linx_cpu::readBits(padded, r, c) == (r >= 2 && c < 16 ? 17 : 0));
}
int main()
{
    collectivePreflight();
    conversionStatus();
    arithmeticStatus();
    sharedLifetime();
    packedIndexed();
    indexedMappedBounds();
    integerSequences();
    atomicDimensionsAndPreflight();
    localIndexPreflight();
}
