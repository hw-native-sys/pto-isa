/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <stdexcept>

#include "bridge/benchmark_ptoc.hpp"

using namespace pto;

namespace {
struct MockCarrier {
    uint16_t data;
};
} // namespace

int main()
{
    static_assert(bench_ptoc::storageBits(MockCarrier{0x1234u}) == 0x1234u);
    assert(bench_ptoc::storageBits(__fp8_e4m3(1.5f)) == std::bit_cast<uint8_t>(__fp8_e4m3(1.5f)));
    assert(bench_ptoc::storageBits(__bf16(-2.0f)) == std::bit_cast<uint16_t>(__bf16(-2.0f)));
    assert(bench_ptoc::storageBits(_Float16(0.5f)) == std::bit_cast<uint16_t>(_Float16(0.5f)));
    assert(bench_ptoc::storageBits(3.25f) == std::bit_cast<uint32_t>(3.25f));

    std::array<float, 128> input{}, output{};
    for (unsigned i = 0; i < input.size(); ++i)
        input[i] = float(i);
    auto dynView = bench_ptoc::memory<global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>>>(input.data(), 4, 32);
    assert(dynView.GetShape(3) == 4 && dynView.GetShape(4) == 32 && dynView.GetStride(3) == 32);
    const float* constInput = input.data();
    auto constView = bench_ptoc::memory<global_tensor<float, RowMajor<4, 32>>>(constInput);
    static_assert(std::is_same_v<typename decltype(constView)::DType, const float>);

    Tile<Location::Vec, uint32_t, 1, 32, pto::BankDistribution::Contiguous, BLayout::RowMajor, 1, 4> indices;
    Tile<Location::Vec, float, 4, 32, pto::BankDistribution::Contiguous> gathered;
    for (unsigned r = 0; r < 4; ++r)
        linx_cpu::writeBits(indices, 0, r, 3 - r);
    global_tensor<float, RowMajor<4, 32>> table(input.data());
    bench_ptoc::gatherRows(gathered, table, indices);
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 32; ++c)
            assert(linx_cpu::read(gathered, r, c) == input[(3 - r) * 32 + c]);

    Tile<Location::Vec, uint16_t, 4, 32, pto::BankDistribution::Contiguous> bytes;
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 32; ++c)
            linx_cpu::writeBits(bytes, r, c, 4 * ((3 - r) * 32 + c));
    global_tensor<float, RowMajor<4, 32>> destination(output.data());
    bench_ptoc::scatterNarrow(destination, gathered, bytes);
    assert(input == output);

    auto raw = bench_ptoc::bits_copy<uint32_t>(gathered);
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 32; ++c)
            assert(linx_cpu::read(raw, r, c) == std::bit_cast<uint32_t>(linx_cpu::read(gathered, r, c)));

    using Row = Tile<Location::Vec, float, 1, 32, pto::BankDistribution::Contiguous>;
    Row a, b, cmpOut, selected;
    for (unsigned c = 0; c < 32; ++c) {
        linx_cpu::writeBits(a, 0, c, std::bit_cast<uint32_t>(float(c)));
        linx_cpu::writeBits(b, 0, c, std::bit_cast<uint32_t>(16.0f));
        linx_cpu::writeBits(selected, 0, c, std::bit_cast<uint32_t>(-1.0f));
    }
    bench_ptoc::compare<CmpMode::LT>(cmpOut, a, b);
    bench_ptoc::select(selected, cmpOut, a);
    for (unsigned c = 0; c < 32; ++c)
        assert(linx_cpu::read(selected, 0, c) == (c < 16 ? float(c) : -1.0f));

    bench_ptoc::select_scalar(selected, cmpOut, -2.0f, b);
    for (unsigned c = 0; c < 32; ++c)
        assert(linx_cpu::read(selected, 0, c) == (c < 16 ? 16.0f : -2.0f));

    bench_ptoc::compare<CmpMode::GE>(cmpOut, a, 24.0f);
    for (unsigned c = 0; c < 32; ++c)
        assert(linx_cpu::read(cmpOut, 0, c) == (c >= 24 ? 1.0f : 0.0f));

    std::array<float, 32> casBuf{};
    for (unsigned c = 0; c < 32; ++c)
        casBuf[c] = float(c * 2);
    Tile<Location::Vec, uint32_t, 1, 32, pto::BankDistribution::Contiguous> casOffsets;
    Row casExpected, casReplacement, casObserved;
    for (unsigned c = 0; c < 32; ++c) {
        linx_cpu::writeBits(casOffsets, 0, c, c * sizeof(float));
        linx_cpu::writeBits(casExpected, 0, c, std::bit_cast<uint32_t>(c % 2 == 0 ? float(c * 2) : -99.0f));
        linx_cpu::writeBits(casReplacement, 0, c, std::bit_cast<uint32_t>(float(1000 + c)));
    }
    bench_ptoc::casBits(
        casObserved, reinterpret_cast<uint64_t>(casBuf.data()), casOffsets, casExpected, casReplacement, 32, 1);
    for (unsigned c = 0; c < 32; ++c) {
        assert(linx_cpu::read(casObserved, 0, c) == float(c * 2));
        assert(casBuf[c] == (c % 2 == 0 ? float(1000 + c) : float(c * 2)));
    }

    using Pair = Tile<Location::Vec, float, 2, 32, pto::BankDistribution::Contiguous>;
    TileWriter<Pair> writer;
    TADDS(bench_ptoc::slot<Row, 2>(writer, 0), a, 1.0f);
    TADDS(bench_ptoc::slot<Row, 2>(writer, 1), b, 2.0f);
    auto combined = writer.finish();
    Row head;
    TMOV(head, bench_ptoc::prefix<Row>(combined));
    for (unsigned c = 0; c < 32; ++c)
        assert(linx_cpu::read(head, 0, c) == float(c) + 1.0f);

    std::array<uint8_t, 128> encoded{};
    global_tensor<uint8_t, RowMajor<DYNAMIC, DYNAMIC>> rawView(encoded.data(), 1, 128, 128);
    bench_ptoc::storeEncoded(rawView, head);
    for (unsigned c = 0; c < 32; ++c)
        assert(reinterpret_cast<const float*>(encoded.data())[c] == float(c) + 1.0f);

    ElementTile<int32_t, 64> snapshot;
    for (int i = 0; i < 64; ++i)
        snapshot.data()[i] = i * 3;
    std::array<int32_t, 40> logicalOut{};
    bench_ptoc::storeLogical32(logicalOut.data(), snapshot, 40);
    for (int i = 0; i < 40; ++i)
        assert(logicalOut[i] == i * 3);

    bench_ptoc::writeFinisher(0x5555u);
    bool caught = false;
    try {
        bench_ptoc::writeFinisher(0xdeadbeefu);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    assert(caught);
    return 0;
}
