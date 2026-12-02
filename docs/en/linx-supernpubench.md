# SuperNPUBench PTO-C CPU-SIM Validation Harness

This guide describes the end-to-end validation harness and source migration adapter that execute `SuperNPUBench` (`benchmark/one-level-arch`) workloads on the Linx PTO-C CPU simulator (`PTO_CPU_SIM_TARGET_LINX`), with optional paired A/B comparison against the native Linx toolchain and `SuperScalarModel` (`gfrun`).

## Components

| Path | Role |
| --- | --- |
| `tests/cpu/test_linx_supernpubench.py` | Manifest runner for building, executing, and numerically checking all 612 `one-level-arch` configurations on `cpu` and/or `upstream` routes |
| `tests/cpu/test_linx_runners.py` | Unit tests for result classification, source migration rules, CLI validation, and C++ `bench_ptoc` bridge helpers |
| `tests/cpu/linx_supernpubench/cases.json` | Pinned 612-case manifest covering 42 active `kernel/` and `solution/` test suites, PE counts, and numerical tolerances |
| `tests/cpu/linx_supernpubench/host_adapter.py` | Deterministic source adapter that migrates legacy device-API constructs to `<pto/pto-inst.hpp>` and emits `host-adapter.patch` |
| `tests/cpu/linx_supernpubench/bridge/benchmark_ptoc.hpp` | Host C++20/23 bridge helpers (`bench_ptoc::*`) built strictly on `<pto/pto-inst.hpp>` |
| `tests/cpu/linx_supernpubench/bridge/common/pto_tileop.hpp` | Compatibility include forwarding `#include <common/pto_tileop.hpp>` in unmodified benchmark headers to `<pto/pto-inst.hpp>` |
| `tests/cpu/linx_supernpubench/cxx.py` | Compiler wrapper invoking `LINX_HOST_CXX` and redefining `main` to `supernpubench_main` via `objcopy` so unmodified benchmark `main()` functions can be called from the multi-PE host launcher |
| `tests/cpu/linx_supernpubench/launcher.cpp` | Multi-PE host entry mapping simulated global memory regions, launching `supernpubench_main()` across `PES` cooperative threads via `pto::linx_cpu::runCore`, and optionally dumping mapped output regions |
| `tests/cpu/linx_supernpubench/benchmark_oracles.py` | Input generators, embedded-symbol assemblers, and PyTorch/NumPy golden checkers |
| `tests/cpu/linx_supernpubench/results.py` | Per-case and paired A/B status evaluation (`NUMERIC_PASS`, `RUN_OK_UNCHECKED`, `BUILD_FAIL`, `NUMERIC_FAIL`, etc.) |
| `tests/cpu/linx_supernpubench/benchmark_adapter.cpp` | Standalone C++ unit test exercising `bench_ptoc` bridge primitives |

## Source Migration and Bridge Design

Upstream `SuperNPUBench` kernels remain untouched on disk. When `--routes cpu` is selected, `host_adapter.py` copies `benchmark/one-level-arch` into `<output-dir>/host/` and records every source edit in `<output-dir>/host/SuperNPUBench/benchmark/host-adapter.patch`:

- **Public Header Entry**: Rewrites `#include <common/pto_tileop.hpp>` to `#include <pto/pto-inst.hpp>` (`-D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX`).
- **Tile Partitioning & Assembly**: Rewrites legacy `TPARTVIEW` / `TileArray` / `TASSEMBLY` idioms to `pto::TileReader`, `pto::TileWriter`, and `bench_ptoc::slot` / `bench_ptoc::prefix`.
- **Predicates & Selections**: Maps value-mask `TCMP` / `TCMPS` / `TSEL` / `TSELS` calls onto `pto::PredicateTile` via `bench_ptoc::compare`, `bench_ptoc::select`, and `bench_ptoc::select_scalar`.
- **Writable Bit Reinterpretation**: Converts writable `reinterpret_tile` aliases into `bench_ptoc::bits_copy` read-modify-write sequences backed by `pto::TMOV`.
- **Gather / Scatter / Atomic CAS**: Adapts row-index `MGATHER` (`bench_ptoc::gatherRows`), `uint16_t`-offset `MSCATTER` (`bench_ptoc::scatterNarrow`), and `FP32` bitwise `MGATHER_CAS` (`bench_ptoc::casBits`).
- **Scalar Bit Carriers & Traits**: Maps legacy `__*_STORAGE(x)` macros to `bench_ptoc::storageBits(x)` (`std::bit_cast`-backed for builtin `__bf16`/`_Float16`) and qualifies `pto::linx_cpu::type_traits` / `pto::linx_cpu::tile_type_traits`.
- **Hosted Synchronization & Finishers**: Maps `__builtin_linx_sync_core()` to `pto::linx_cpu::syncCore()` and validates MMIO finisher writes via `bench_ptoc::writeFinisher`.

## Prerequisites

- **Compiler**: GCC 14+ or Clang with C++20/C++23, `_Float16`, and `__bf16` support (for example `g++-15`).
- **Python 3.10+**: `numpy`, `ml_dtypes`, and `torch` (CPU) for golden generation and numerical verification.
- **Linx CPU-SIM Headers**: Either present in the current `pto-isa` checkout (`include/pto/cpu/linx/pto_instr.hpp`) or supplied via `--pto-isa /path/to/pto-isa` (or `PTO_ISA_ROOT`).

## Running Unit Tests

Run the harness unit test suite (`results.py`, `host_adapter.py`, CLI checks, and `benchmark_adapter.cpp`):

```bash
python3 tests/cpu/test_linx_runners.py -v
```

If the current checkout does not yet contain `include/pto/cpu/linx/`, point `PTO_ISA_ROOT` at a checkout that provides the Linx CPU-SIM headers to include the C++ bridge test (`benchmark_adapter.cpp`):

```bash
PTO_ISA_ROOT=/path/to/pto-isa LINX_HOST_CXX=g++-15 python3 tests/cpu/test_linx_runners.py -v
```

## Running SuperNPUBench on CPU-SIM

Run selected cases on CPU-SIM:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0

python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark /path/to/SuperNPUBench \
  --pto-isa /path/to/pto-isa \
  --routes cpu \
  --compiler g++-15 \
  --ids N0001,N0006,P0001,P0009 \
  --jobs 8 \
  --output-dir /tmp/linx-snb-smoke
```

Run the full 612-case manifest on CPU-SIM (optionally reusing frozen inputs via `--input-dir` or enabling AddressSanitizer + UndefinedBehaviorSanitizer via `--sanitize`):

```bash
python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark /path/to/SuperNPUBench \
  --pto-isa /path/to/pto-isa \
  --routes cpu \
  --compiler g++-15 \
  --jobs 16 \
  --timeout 240 \
  --output-dir /tmp/linx-snb-full
```

## Output Artifacts

Each run populates `--output-dir` with:

- `provenance.json`: Git revisions and SHA-256 digests of benchmark sources, `pto-isa` headers, harness scripts, and compilers.
- `host/SuperNPUBench/benchmark/host-adapter.patch`: Unified diff of all host-portability source transformations.
- `inputs/<ID>/`: Generated or reused binary inputs and `golden.npy` reference arrays.
- `results/<ID>/<route>/`: `build.log`, `run.log`, compiled `.elf`, and `result.json` (command lines, return codes, input hashes, max absolute/relative error, and final status).
- `results.json`: Aggregate status counts, provenance metadata, and the full list of per-case records.
