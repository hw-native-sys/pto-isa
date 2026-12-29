# SuperNPUBench on Linx CPU simulation

Run the commands below from the pto-isa root with a clean checkout of
[SuperNPUBench](https://github.com/PTO-ISA/SuperNPUBench/tree/af13a329e114bccc72548983ebcb64d934dc267e).
Set `BENCH` to the checkout root. The host uses a C++20 or newer compiler with
`_Float16` and `__bf16` support, GNU Make, objcopy, Python 3, NumPy and the
Python dependencies of the benchmark reference scripts. Local testing used
GCC 15. Each invocation needs a fresh output directory.

The CPU route uses a checkout with `linx_cpu::runSmt0` and `runBlock`
([the Linx execution model](https://gitcode.com/cann/pto-isa/pull/2429)).
If this repository lacks `include/pto/cpu/linx/block_runtime.hpp`, set
`PTO_ISA_ROOT` to that checkout or supply `--pto-isa /path/to/checkout`.
The upstream route can run independently of these headers.

## Run the CPU examples

```sh
python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark "$BENCH" --compiler g++-15 --routes cpu \
  --ids C0001,S0014,N0008,Q0028 --output-dir /tmp/linx-cpu-examples
```

Each case runs the benchmark driver after adapting its source in an isolated
copy. Inspect `host-adapter.patch` under the output tree to see the exact
changes. The original benchmark tree and its reference tolerances stay intact.

| Suite | Workloads at the linked revision |
| --- | --- |
| `--suite one-level` (default) | 642 configurations in `cases.json`, including 30 Algorithm D and D2 variants in R0001–R0030 |
| `--suite micro` | 454 active entries from `microbenchmark/coverage.json`, built with `res_check=on` |
| `--suite qli` | Standalone QLI with (tokens, k, seed) equal to (128, 8, 41021), (257, 17, 41021) and (640, 512, 41022) |

Omit `--ids` to run every case in a suite. Use `--jobs` to limit parallel
builds and `--timeout 600` for large configurations. Supply
`--input-dir /path/to/previous/inputs` to reuse frozen one-level fixtures.

## Check coverage against gfrun

Set `TILEOP` to the native TileOp API root, `SDK` to the Linx SDK containing
`bin/clang`, and `MODEL` to the model directory containing `bin/gfrun`.
The hosted ABI starts four native threads. A standalone QLI build uses its
own startup code and can omit `--upstream`.

```sh
python3 tests/cpu/test_linx_supernpubench.py \
  --benchmark "$BENCH" --compiler g++-15 --routes cpu,upstream \
  --upstream "$TILEOP" --toolchain "$SDK" --model "$MODEL" \
  --require-native-passes --ids C0001,C0099,Q0018,S0014 \
  --timeout 600 --output-dir /tmp/linx-paired
```

By default the runner requires all requested CPU cases to pass, including
configurations rejected by native build guards. With `--require-native-passes`
it runs both routes and requires every successful native case in that run
to pass on CPU. It also fails on incomplete records, mismatched numerical
fixtures or an empty native baseline. For the separate worker ABI supply
`--worker-entry` with the matching bare program startup assembly and
`--musl-libs` as needed.

To reuse a CPU run across SDKs, run `--routes upstream` for each SDK with
the same benchmark source and frozen inputs. Compare one suite at a time.
The CPU report must include all requested IDs. The native reports may
cover subsets as long as their union covers the CPU inventory. A later
failure cannot erase an earlier pass. Any numerical pass requires the
corresponding CPU check and matching inputs.

```sh
python3 tests/cpu/linx_supernpubench/results.py \
  --cpu /tmp/linx-cpu/results.json \
  --native /tmp/linx-hosted/results.json /tmp/linx-worker/results.json
```

`results.json` contains per-case statuses, launch modes, input hashes, commands
and logs. `provenance.json` records source and compiler information.
`NUMERIC_PASS` requires the benchmark's embedded check or comparison against
its reference output. `RUN_OK_UNCHECKED` records successful execution only,
including microbenchmark GMOV and TPREFETCH. The single-worker GMOV example
uses a local move. The 1×1 identity TIMG2COL microbenchmark uses a load of
the corresponding row slice. Neither exercises the original assembly opcode.

## Host launch modes

| Record | Mapping |
| --- | --- |
| `smt0` | One full-width worker via `runSmt0`. A four-bank column reduction stores its partial rows through private STREG before the final reduction. |
| `lxt1-4` | `runBlock(0x1e, ...)` maps physical slots 1–4 to ranks 0–3. The matrix and attention drivers partition M, offset the corresponding scales and replicate right operands in private STREG. |
| `block` | `runBlock(0x0f, ...)` preserves ranks 0–3 for cooperating scalar and vector kernels. All selected workers synchronize through `linx_cpu::syncCore()`. |
| `core4` | Compatibility launch for drivers relying on the older four-PE sharing or register geometry. These results are reported separately from SMT/LXT launches. |

The remaining four-worker drivers use `runCore` explicitly. The runner chooses
the launch before building each driver and never retries a failed block on
the compatibility path.

| Compatibility workloads | Legacy behavior retained |
| --- | --- |
| Kernel and solution conv2d, matmul reuse-A, solution matmul and quantized batch matmul, quantized sparse flash MLA | Cooperative shared operands, CUBE row partitioning or four-PE data exchange |
| FA lowp, reciprocal, MXFP4 opt and the dynamic, opt and lowp-ltile FA probes | Shared matrix generations and the original PE layout |
| Solution QLI, RMS norm and non-tail dynamic MX quantization | Register geometry, reduction destinations and PE-local capacity assumptions |
| Solution gather-v2, view-copy and MoE combine/dispatch | Driver-specific four-PE completion and synchronization protocols |

Run `python3 tests/cpu/test_linx_runners.py -v` to test the source adapter,
bridge, and result checks without a benchmark checkout.
