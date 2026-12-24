# Sparse FlashMLA on Ascend A5

Sparse FlashMLA uses BF16 queries and output, a packed FP4 KV cache with FP8
scales, and FP32 matrix-product accumulation. It supports 64 or 128 query
heads with 512 features per head and processes 128 selected tokens per tile.

## Tensor contract

| Tensor | Type and layout |
| --- | --- |
| Query `q` | BF16 `[B,Q,H,512]` |
| Main or extra KV cache | Bytes `[pages,page_size,288]` for each cache |
| Main or extra sparse indices | INT32 `[B,Q,topK]` or `[B,Q,extraTopK]` |
| Optional main or extra prefix lengths | INT32 `[B]`, between zero and the corresponding list width |
| Optional attention sink | FP32 `[H]`, shared across batch items and queries |
| Attention output | BF16 `[B,Q,H,512]` |
| Log-sum-exp `lse` | FP32 `[B,Q,H]` in natural-log units |

Each cache record contains 256 packed E2M1 bytes followed by 32 E4M3 scale
bytes. The low nibble stores the even feature and each finite signed or zero
scale covers 16 adjacent features. This layout covers all 512 features,
including RoPE. Dequantization produces the exact BF16 product of each FP4
value and its scale. The resulting vector serves as both K and V.

All heads of a query share its sparse selection. A missing length selects the
full list. Within the active prefix, `-1` masks an entry and every other index
must address a physical token in `[0, pages * page_size)`. Each cache has its
own index space. The extra selection follows the main selection and uses the
same softmax denominator. Duplicate indices contribute once per occurrence.

For each head, let $s_j$ be the dot product of the query and selected vector
$c_j$, scaled by `softmaxScale` (default $1/\sqrt{512}$). For a nonempty
selection, the mathematical result is

$$
Z=\sum_j \exp(s_j),\qquad
O=\frac{\sum_j \exp(s_j)c_j}{Z+\exp(a)},\qquad
\operatorname{LSE}=\log Z,
$$

where $a$ is the head's sink logit. Omitting the sink gives $a=-\infty$.
A sink of $+\infty$ gives zero output. An empty selection returns zero
output and $+\infty$ LSE. The device forms the PV operand from BF16
exponentials while retaining FP32 row sums and running output. See the
[conditional-rescale recurrence](docs/design_en.md#conditional-rescaling).

Pass the output and LSE buffers as the first two arguments of
[`LaunchFlashMLABf16`](flash_mla_api.h). LSE is physically contiguous in
`[B,Q,H]` order at every query length. A caller that consumes `[B,H,Q]` can
swap the last two axes as a strided view with element strides `[Q*H,1,H]`.
Direct callers validate active indices, prefix lengths and finite Q/cache
data, and bound `launchCount` to the available physical AICs. Intermediate
scores must be finite.

## Build and verify

The simulator and hardware builds target Ascend A5 (Ascend950). Use the
Ascend950 CANN toolkit and Python with NumPy and `ml_dtypes`. Set
`ASCEND_HOME_PATH` to the toolkit root containing `set_env.sh` if the toolkit
is outside the default Ascend installation paths.

From the repository root, build and run two query jobs on the simulator with
one physical AIC and two AIVs.

```bash
cd kernels/manual/a5/sparseFlashMLA
bash build_and_run.sh --run-mode sim
```

For hardware, use NPU mode. The compiler targets `dav-c310` for all
supported Ascend950 variants.

```bash
bash build_and_run.sh --run-mode npu --build-dir build/npu
```

Both modes record `--soc-version` (default `Ascend950PR_9599`) in
`manifest.json`. Simulator runs also use it to locate the simulator
libraries. If you run `compile.sh` and `run.sh` separately, use the same
value for both.

The combined script builds the kernel, generates a golden fixture and runs
verification against both the mathematical and device-arithmetic references.
Use `--case NAME` to select a named fixture listed by
`python3 golden/gen_validation.py --help`. Shape arguments select a custom
fixture. For example, this case uses two independent, page-aligned KV pools
with each item's queries sharing its pool.

```bash
bash build_and_run.sh --run-mode sim --batch-size 2 --query-length 2 \
  --num-heads 128 --top-k 128 --kv-length 512 --page-size 32
```

- **Decode** uses a separate KV pool per request (`--kv-pool per-batch`,
  the default). Single-token decode uses `Q=1`. The multi-token decode
  benchmark uses `Q=4`.
- **Prefill** uses one sequence (`B=1`) with `Q` prompt tokens sharing a KV
  pool. For causal attention, callers must exclude future tokens from each
  query's sparse list.

`--kv-pool shared` lets batch items address one pool. In either pool mode,
`--kv-length` specifies the logical tokens per pool before page padding.

`--sim-cores` sets the simulator's physical AIC count and `--core-limit`
bounds the launch. `--validate-only` validates the fixture on the host.
Run `bash build_and_run.sh --help` for the full interface.

To build and run separately and check the Python reference suite, run these
commands from the kernel directory.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s host_tests -v
python3 golden/gen_validation.py --case topk1024_jobs2
bash compile.sh --run-mode sim
bash run.sh --run-mode sim --core-limit 1
```

Golden fixtures live under `BUILD_DIR/golden/`. Use `--golden-dir` with
`run.sh` to select a different fixture. The runner records logs and
`manifest.json` in a fresh directory under `BUILD_DIR/runs/`. It writes the
physical LSE layout to `output_lse.bin`. After a device run, check for
`Implementation correctness: PASS` in `stdout.log`.

For focused checks at job and cache boundaries, use
[`golden/gen_skip_validation.py`](golden/gen_skip_validation.py).
To inspect a run, use
[`python3 tools/summarize_run.py RUN_DIR`](tools/summarize_run.py).
The summary includes correctness and any available simulator timing,
vector-function and matrix queue records.

### Migrate callers and fixtures

**Breaking changes.** The `LaunchFlashMLABf16` symbol and signature stay
the same, but the physical LSE order changes from `[B,H,Q]` to `[B,Q,H]`.
For `Q>1`, update indexing or use the strided view in the
[tensor contract](#tensor-contract). For `Q=1` the bytes have the same order.

N64 support has been removed. Kernels and references now use N128.
The build scripts and golden generators accept `--tile-n 128` for command
line compatibility. Update older N64 invocations and regenerate their golden
references. `golden/gen_data.py` and `golden/gen_validation.py` also accept
`--p-scale 1` for compatibility with existing commands.

Use the following command on an existing FP4 fixture to preserve its input
bytes and regenerate both references with N128 tiles and contiguous BQH LSE.
Rebuild any N64 binary with `bash compile.sh` before running the new fixture.

```bash
python3 golden/gen_data.py --reuse-inputs OLD_DIR --output NEW_DIR
```

## Onboard benchmark

An NPU build also produces `flash_mla_bf16_bench`. It runs the kernel over
repeated launches and checks the final outputs against both references. Its
defaults are `--warmup 2`, `--samples 5`, `--flush-bytes 8000000000` and
`--core-limit 0`. Before each launch, the benchmark zeros the flush buffer
to attempt L2 eviction. Set `--flush-bytes 0` to disable that step. With
`--core-limit 0`, the launch uses up to the device's available AICs, bounded
by the fixture's job count. The run log reports both counts.

The following multi-query fixture puts 512 jobs in one launch so the
scheduler has work for the available AICs. It draws a separate sparse list
per query from one 16,384-token pool. Tokens can recur within and across
lists.

```bash
bash compile.sh --run-mode npu --build-dir build/npu
python3 golden/gen_data.py --output build/npu/golden/benchmark \
  --batch-size 1 --query-length 512 --num-heads 64 --kv-pool shared \
  --top-k 1024 --kv-length 16384 --page-size 64
```

Use `msprof` task timing to measure the device execution. Keep each run's
reports and outputs together.

```bash
source tools/setup_cann.sh
export LD_LIBRARY_PATH="$PWD/build/npu/lib:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"
kernel_dir="$PWD"
fixture_dir="$PWD/build/npu/golden/benchmark"
mkdir -p build/npu/profiles
profile_dir=$(mktemp -d "$PWD/build/npu/profiles/run.XXXXXX")
(
  set -o pipefail
  cd "$profile_dir"
  msprof --task-time=on --output=./profile \
    --application="\"${kernel_dir}/build/npu/flash_mla_bf16_bench\" --golden-dir \"${fixture_dir}\"" \
    2>&1 | tee stdout.log
)
```

After verification passes, summarize the `op_summary_*.csv` for the run.
With the benchmark defaults, the tool skips the first two device tasks and
reports durations for the five measured tasks.

```bash
python3 tools/summarize_profile.py /path/to/op_summary_FILE.csv --warmup 2 --samples 5
```

### Measured performance

On Ascend950PR (957b, 28 active AICs, CANN 9.2.2), the kernel reached
**87.1% of BF16 Cube peak for decode** and **97.4% for prefill** at 0%
rescale. At 100% rescale the same workloads reached **74.2%** and **84.7%**,
respectively.

![Share of BF16 Cube peak at five conditional rescale rates for decode and prefill](docs/cube_utilization.svg)

Both workloads used BF16 queries, one KV head and a prepacked FP4 cache.
Timing includes dequantization inside the kernel and excludes the initial
cache quantization and packing.

- **Decode** ran 511 requests with four queries per request. Each request
  had its own 2,048-token KV pool, for a total allocation of 287.4 MiB.
- **Prefill** ran 4,088 queries against one 4,096-token pool (1.125 MiB)
  without a causal mask.

Each of two runs used `--warmup 2 --samples 10 --flush-bytes 0`. Disabling
the default eviction step allows KV reuse between launches. The shared
prefill pool fits in the 112 MiB L2 listed in the CANN profile for the
957b. The sweep did not measure L2 hit rates.

The sweep used a separate generator (seed 17). Each query sampled 512
distinct tokens from its pool, and both 64-head jobs shared that list.
The [controlled fixture below](#controlled-rescale-fixtures) reuses one
local index list and therefore produces a different workload.

The generator varied scores across jobs while keeping KV data, indices
and sink fixed. With four N128 tiles, each job has three opportunities for
a conditional PV export. The rescale rate is the fraction that triggered
in the device model, excluding the mandatory final export.

The median and p95 pool 20 measured `msprof` task durations. Throughput
uses the unrounded median and counts `4 × B × Q × 128 × 512 × 512` FLOPs
for QK and PV. Utilization divides throughput by the theoretical BF16
Cube peak of **378.47 TFLOP/s** (28 AICs × 4,096 FMAs per cycle × 2 FLOPs
per FMA × 1.65 GHz). It does not measure Cube busy cycles.

*28 AICs · H=128 · D=512 · top-k=512 · FP4 KV with sink · 2 × 10 warm samples*

| Workload | B × Q | Jobs/AIC | Rescale | Median (µs) | p95 (µs) | TFLOP/s | % of peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode | 511 × 4 | 146 | 0% | 832.4 | 847.4 | 329.59 | 87.1% |
| Decode | 511 × 4 | 146 | 25% | 842.8 | 850.7 | 325.52 | 86.0% |
| Decode | 511 × 4 | 146 | 50% | 861.5 | 869.9 | 318.43 | 84.1% |
| Decode | 511 × 4 | 146 | 75% | 900.1 | 914.4 | 304.78 | 80.5% |
| Decode | 511 × 4 | 146 | 100% | 976.9 | 1,001.9 | 280.83 | 74.2% |
| Prefill | 1 × 4,088 | 292 | 0% | 1,487.9 | 1,488.6 | 368.77 | 97.4% |
| Prefill | 1 × 4,088 | 292 | 25% | 1,534.1 | 1,535.2 | 357.65 | 94.5% |
| Prefill | 1 × 4,088 | 292 | 50% | 1,593.6 | 1,596.1 | 344.31 | 91.0% |
| Prefill | 1 × 4,088 | 292 | 75% | 1,650.2 | 1,652.3 | 332.48 | 87.8% |
| Prefill | 1 × 4,088 | 292 | 100% | 1,711.4 | 1,712.7 | 320.60 | 84.7% |

### Controlled rescale fixtures

Use `--rescale-rate` to request a percentage of conditional PV exports from
0 to 100. This mode reuses the same ordered local index list for every
query. With one shared KV pool, all queries also reuse the same physical
indices. Use the random generator above for independently sampled lists.

```bash
python3 golden/gen_data.py --output build/golden/rescale_example \
  --query-length 2 --kv-pool shared --top-k 512 --kv-length 512 --rescale-rate 50
```

The generator requires positive top-k and softmax scale and a KV length at
least as large as top-k. It records the achieved reference rate in
`fixture.json`, after rounding the target to a whole number of decisions.
Each tile after the first is eligible to trigger a conditional export in its
64-head job. A decision counts once when either AIV requests the export.
The mandatory final export is outside the rate. Random fixtures also record
their reference rate.

See the [pipeline design](docs/design_en.md) for scheduling and memory
ownership and the [instruction guide](docs/instructions_en.md) for the tile
interfaces.
