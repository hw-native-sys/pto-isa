# Linx PTO-C CPU simulator

Run Linx Tile kernels on a host CPU with a C++20 GNU toolchain and threads. Include `<common/pto_tileop.hpp>`, use the `pto` namespace and define both `__CPU_SIM` and `PTO_CPU_SIM_TARGET_LINX`. The PTO-C reference specifies instruction signatures, element types and layouts. [PTO-C](https://linxisa.github.io/PTO-C/)

## Run a kernel

Save the following program as `tile.cpp`. It adds two to each of two 128-byte row fragments, assembles the result and checks all 64 output elements.

```cpp
#include <array>
#include <common/pto_tileop.hpp>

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

## Verification

Run the instruction fixtures from the repository root. The second command checks the public overload ledger and examples from a PTO-C checkout.

```sh
python3 tests/run_cpu.py --testcase linx_native --cxx g++-15 --cc gcc-15
python3 tests/cpu/test_linx_spec.py --spec /path/to/PTO-C --compiler g++-15
```

The SuperNPUBench comparison requires NumPy, CPU PyTorch, `ml_dtypes`, a Linx cross toolchain and a working `bin/gfrun`. This command builds native ELFs and host programs from the same manifest and supplies identical input and reference files. For QLI and sparse MLA, the runner embeds the generated tensors in each executable and reads the output from the benchmark's GM address.

```sh
python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark /path/to/SuperNPUBench --upstream /path/to/Linx-TileOP-API \
  --toolchain /path/to/linx-sdk --model /path/to/SuperScalarModel \
  --compiler g++-15 --routes cpu,upstream --output-dir /tmp/linx-ab
```

Use an empty output directory. Supply `--musl-libs` to select a matching target library directory. The per-configuration build, execution and comparison records are in `results.json`. `NUMERIC_PASS` records a passed golden check. `RUN_OK_UNCHECKED` records normal program completion without an external numerical comparison. The host source migration is recorded in `host/SuperNPUBench/benchmark/host-adapter.patch`.

For a model using the musl worker entry convention, pass the matching startup assembly with `--worker-entry /path/to/start.s`. This mode checks the model termination marker and the R2 return value.
