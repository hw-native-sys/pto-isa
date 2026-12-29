# Comparing Linx results on SuperNPUBench

The suite covers `benchmark/one-level-arch`. The default manifest in `tests/cpu/linx_supernpubench/cases.json` lists 642 configurations with build settings and reference checks. The standalone QLI driver adds three configurations.

## Setup and sample run

Run from the repository root. Install Python 3.10 or later, NumPy, PyTorch, GNU Make and a GNU compiler with C++20, FP16 and BF16 support. Set `PTO_ISA_ROOT` to a Linx CPU-SIM source tree containing `include/common/pto_tileop.hpp`. Device runs also need the TileOP headers, a toolchain with `bin/clang` and a model with `bin/gfrun`. Choose a fresh output directory for each run.

```sh
export PTO_ISA_ROOT=/path/to/pto-isa
export BENCH=/path/to/SuperNPUBench
export TILEOP=/path/to/Linx-TileOP-API
export SDK=/path/to/compiler
export MODEL=/path/to/model
runner=tests/cpu/test_linx_supernpubench.py
python3 tests/cpu/test_linx_runners.py -v
python3 "$runner" --benchmark "$BENCH" --compiler g++-15 --routes cpu \
    --ids C0001,Q0014 --output-dir build/linx-sample
```

The CPU route copies the examples under `host` in the output directory and records edits in `host-adapter.patch`. The adapter supplies explicit bank distributions, retains the shape for loads returning a Shared object, and uses typed predicates and fragments. Test helpers handle device-specific arithmetic and register operations. The device route builds the original examples. Both routes use the same inputs, reference results and tolerances.

## Full comparison

```sh
python3 "$runner" --benchmark "$BENCH" --compiler g++-15 \
    --upstream "$TILEOP" --toolchain "$SDK" --model "$MODEL" \
    --timeout 600 --jobs 8 --require-native-passes --output-dir build/linx-pair

python3 "$runner" --benchmark "$BENCH" --compiler g++-15 --suite qli \
    --toolchain "$SDK" --model "$MODEL" --timeout 600 \
    --require-native-passes --output-dir build/linx-qli
```

Standalone QLI uses the toolchain headers and the example's own input generator and verifier. Use `--routes cpu` or `--routes upstream` for a single route and `--ids` for a comma-separated subset. For another device run, reuse data with `--input-dir build/linx-pair/inputs` and write results to `build/linx-extra`. Check the union of passing device results with the following command.

```sh
python3 tests/cpu/linx_supernpubench/results.py \
    --cpu build/linx-pair/results.json \
    --native build/linx-pair/results.json build/linx-extra/results.json
```

## Reading the results

- `results.json` contains case definitions, source digests, commands and statuses. See `results/<id>/<route>/` for individual logs.
- `NUMERIC_PASS` indicates a successful numerical check. `RUN_OK_UNCHECKED` confirms execution only. Build errors, execution failures, timeouts and numerical failures have separate statuses.
- `--require-native-passes` requires CPU coverage of every passing device case, including its numerical checks. The comparison verifies source digests, case definitions and input hashes. Missing records, an empty passing set and downgrades to execution-only status fail the check. Inspect the full table or run the CPU route separately for failures outside the passing set.
