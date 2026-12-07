# Linx PTO-C CPU simulator

Run Linx Tile kernels on a host CPU with a C++20 GNU toolchain and threads. Include `<pto/pto-inst.hpp>`, use the `pto` namespace and define both `__CPU_SIM` and `PTO_CPU_SIM_TARGET_LINX`. The PTO-C reference specifies instruction signatures, element types and layouts. [PTO-C](https://linxisa.github.io/PTO-C/)

The public instruction API contains the 119 base operations in PTO-C `reference/encoding.tsv`, with 239 overloads. Use `TCI` for sequences, `TLOAD` for CUBE loads, `TSTORE` for Shared stores, `TMOV` for Local/Shared transfers, and `MGATHER_*` and `MSCATTER_*` for indexed atomics.

## Run a kernel

Save the following program as `tile.cpp`. It adds two to each of two 128-byte row fragments, assembles the result and checks all 64 output elements.

```cpp
#include <array>
#include <pto/pto-inst.hpp>

int main()
{
    using namespace pto;
    using Block = Tile<Location::Vec, float, 2, 32>;
    using Row = Tile<Location::Vec, float, 1, 32>;
    std::array<float, 64> input{}, output{};
    input.fill(3.0f);

    global_tensor<const float, RowMajor<2, 32>> src(input.data());
    global_tensor<float, RowMajor<2, 32>> dst(output.data());
    Block x;
    TLOAD(x, src);
    TileReader reader(x);
    TileWriter<Block> writer;
    TADDS(writer.first<Row>(0), reader.read<Row>(0), 2.0f);
    TADDS(writer.last<Row>(1), reader.read<Row>(1), 2.0f);
    auto result = writer.finish();
    TSTORE(dst, result);
    for (float value : output)
        if (value != 5.0f) return 1;
    return 0;
}
```

```sh
g++-15 -std=c++20 -pthread -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -I include tile.cpp -o tile
./tile
```

## Data and execution

- A `global_tensor` borrows its buffer. Dimensions, row pitch and subview coordinates count logical elements. Use a const element type for read-only input.
- A Reader borrows a live parent Tile. Offsets count 128-byte CELLs. A Writer accepts one `single` or a sequence of `first/middle/last` descriptors. Consume each descriptor once and call `finish()` to retrieve the result.
- Comparisons produce a `PredicateTile`. `TSEL` takes the predicate and both alternatives explicitly. `reinterpret_tile<T>` returns a read-only view of the same bit width.
- Run a cooperative kernel inside `pto::linx_cpu::runCore([&] { ... });` to launch four PEs. Each PE reads its index using `get_thread_idx()`. Consumers receive Shared results according to the instruction’s PE mask, coverage and publication stage.
- Copying a `SharedTile` keeps its current generation alive. A later producer replaces only the destination's generation; the old payload is released after its last owner and pending consumer release it.

## E4M3 rounding

`__fp8_e4m3` uses E4M3FN encoding. For default and explicit RNE conversion, finite magnitudes in `(448, 464]` round to the signed maximum finite value, 448, and raise inexact (NX). The midpoint 464 rounds to even. Finite magnitudes above 464 produce canonical NaN `0x7f` and raise overflow and inexact (OF and NX). Internal saturating conversions return the signed maximum finite value with the same flags. Exception flags accumulate without clearing the caller's existing flags.

## Verification

Run the instruction fixtures from the repository root. The second command selects the public overload ledger and examples using the base encoding table and checks that public definitions contain only base operations.

```sh
python3 tests/run_cpu.py --testcase linx_native --cxx g++-15 --cc gcc-15
python3 tests/cpu/test_linx_spec.py --spec /path/to/PTO-C --compiler g++-15
```

The native suite includes compile-failure cases and a multi-translation-unit link check. To also detect memory errors and undefined behavior:

```sh
python3 tests/cpu/test_linx_native.py --compiler g++-15 --sanitize --output-dir /tmp/linx-sanitized
```
