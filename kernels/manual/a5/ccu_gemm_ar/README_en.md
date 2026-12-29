# Explicit CCU GEMM AllReduce Fused Operator Example

## Overview

This example demonstrates how to build a multi-card fused **GEMM + AllReduce** operator on Ascend A5 using the PTO **Explicit CCU (Collective Communication Unit) Fusion** programming model. It coordinates a three-way pipeline across a **Cube Compute Stream**, a single-core **AIV Submission Stream**, and the hardware **CCU Collective Engine**: Cube cores write GEMM tiles into contiguous packed group slots, a single AIV core polls per-group readiness counters and rings the CCU entry CKE doorbell with a work descriptor, and the CCU hardware executes cross-rank `TREDUCE` and `TBROADCAST` independently to overlap computation and collective communication.

## Supported AI Processors and Software Environment

- **Processor Architecture**: Ascend A5 (e.g., `Ascend950DT_9582`; Cube arch `dav-c310-cube`, Vector arch `dav-c310-vec`)
- **CANN Version**: CANN 9.3.0
- **Supported Ranks**: 1–16 ranks (`kCcuProgramMaxRanks = 16`; `run.sh` supports 1–8 cards out of the box, and peer channels on each rank must bind to a single CCU die)

## Directory Structure

```text
kernels/manual/a5/ccu_gemm_ar/
├── CMakeLists.txt           # Build rules (Cube kernel, CCU-extracted AIV kernel, Host executable)
├── run.sh                   # One-step fixture generation, build, and multi-card launch script
├── config.h                 # Matrix dimensions, tile sizes, group sizing (G0/GMID/GTAIL), and snake swizzle
├── ccu_gemm_ar.hpp          # Shared Host/Device structs (ComputeArgs, ProgressArgs) and launcher declarations
├── ccu_group_table.hpp      # Mapping tables from linear tile index to group ID and packed tile slot
├── compute.cpp              # Cube GEMM kernel (snake-scan dispatch + packed output store + atomic groupDone)
├── gemm_k_iteration.hpp     # K-loop template (L1 stepK=4 batch TLOAD + L0A/L0B double buffering)
├── aiv_kernel.cpp           # AIV submitter kernel & explicit __ccu__ collective definition (2-stage TREDUCE + TBROADCAST)
├── inline_aiv_kernel.cpp    # Separate AIV kernel with inline CCU collectives
├── main.cpp                 # Host driver: MPI/ACL/CCU setup, Mission registration/reuse, benchmark & verify
├── comm_mpi.h               # Dynamic MPI loader wrapper (dlopen/dlsym, no link-time MPI dependency)
├── gen_data.py              # Input & FP32 golden generator for arbitrary rank counts
├── verify_output.hpp        # Packed-to-logical layout reconstruction and FP16-vs-FP32 accuracy checker
├── verify_output_test.cpp   # Unit test for output verification (CTest)
└── input/                   # Pre-generated and generated binary fixtures & golden data (R2/R4/R8)
```

## Operator Description

### Mathematical Function

Each rank computes a full local GEMM and participates in a cross-rank sum AllReduce:

$$
C_{\text{final}} = \sum_{i=0}^{\text{nranks}-1} A_i \times B
$$

where:

- `A_i` has shape `M × K` (independent per rank)
- `B` has shape `K × N` (shared across ranks, stored in `DN` layout, i.e., `N × K` row-major)
- `partial[i]` holds rank `i`'s local GEMM result `C_i = A_i × B` in group-packed tile layout
- `output[i]` holds the final AllReduce sum `C_final` in the same group-packed tile layout

### Specification

| Item | Value |
| --- | --- |
| OpType | `GEMM + Explicit CCU AllReduce` |
| Inputs | `A_i`: `M × K`, `float16`, `ND` (per rank); `B`: `K × N`, `float16`, `DN` (shared) |
| Output | `C_final`: `M × N`, `float16`, Packed Tile layout (AllReduce sum) |
| Compute Kernel | `gemm_ar_cube` (`dav-c310-cube`) |
| Submitter Kernel | `gemm_ar_aiv` (`dav-c310-vec`, launched with `<<<1>>>` block) |
| CCU Function | `__ccu__ CcuEvent AllReduce(ParallelGroup<Gm>& input, ParallelGroup<Gm>& output)` |

## Tiling and Communication Group Parameters

`config.h` targets the reference shape `M=5416, K=6144, N=1408` and pads `M` and `N` to multiples of the base tile dimensions:

| Parameter | Default | Description |
| --- | --- | --- |
| `G_ORIG_M` / `G_M` | `5416` / `5504` | Original and `128`-aligned M dimension (`43` M-tiles) |
| `G_ORIG_K` / `G_K` | `6144` / `6144` | K dimension (must be divisible by `G_BASE_K × kStepK = 256`) |
| `G_ORIG_N` / `G_N` | `1408` / `1536` | Original and `256`-aligned N dimension (`6` N-tiles) |
| `G_BASE_M` × `G_BASE_K` × `G_BASE_N` | `128 × 64 × 256` | Base Cube tile; each FP16 output tile is `64 KiB` |
| `kStepK` | `4` | Number of K-slices loaded per L1 `TLOAD` |
| `G_NUM_TILES` | `258` (`43 × 6`) | Total output tiles |
| `COMPUTE_BLOCK_NUM` | `32` | Default AIC block count (overridable via `--aic=N`) |
| `CONFIG_COMM_GROUP_TILES` | `26` | Default tiles per communication group (`G0=26, GMID=26, GTAIL=0`) |
| `G_NUM_GROUPS` | `10` | Pipelined group count (`9` groups of `26` tiles + `1` tail group of `24` tiles) |
| `kMaxGroups` | `16` | Maximum group requests reserved per registered Mission |

## Overall Architecture

Unlike `gemm_ar`—which uses many AIV cores to poll per-core queues and issue RDMA operations—`ccu_gemm_ar` offloads cross-rank reduction and broadcast entirely to the **CCU hardware engine**. Only **one AIV block** is used per rank as a lightweight group scheduler and doorbell submitter, minimizing HBM contention with Cube cores:

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  Cube Stream (32 AIC)              AIV Stream (1 AIV)            CCU Engine (Hardware) │
│                                                                                        │
│  gemm_ar_cube:                     gemm_ar_aiv:                  Explicit AllReduce:   │
│  ┌─────────────────────────┐       ┌──────────────────────────┐  ┌───────────────────┐ │
│  │ for linear in snake:    │       │ for group in 0..groups-1:│  │ 1. Consume CKE    │ │
│  │   L1→L0→Cube K-loop     │       │   poll groupDone[group]  │  │ 2. Read GM/XN desc│ │
│  │   lookup & store packed:│       │     == tilesInGroup      │  │ 3. TREDUCE (Sum)  │ │
│  │   partial[packedSlot]   │       │   bind rank's own shard: │  │    ↓ (MS Handoff) │ │
│  │   dsb(DSB_DDR)          │──────▶│   BindShard(root = self) │─▶│ 4. TBROADCAST     │ │
│  │   st_atomic(+1)         │ group │   write GM row / XN regs │CKE│ 5. Advance counter│ │
│  │     → groupDone[group]  │ Done  │   set entry CKE          │  │    completedVA++  │ │
│  └─────────────────────────┘       │   TWAIT(recordVA >= seq) │◀─┴───────────────────┘ │
│                                    └──────────────────────────┘    Completion Signal   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## Core Mechanisms

### 1. Compute Kernel and Packed Group Layout

CCU collectives (`TREDUCE` and `TBROADCAST`) operate on **contiguous GM shards of equal byte length**. Meanwhile, the Cube kernel traverses tiles in snake-scan order for L1 cache locality, and a group's tile count may not be an exact multiple of `ranks`. `CcuGroupTileMap` bridges these two layouts:

1. **Snake-Scan Tile Dispatch**: `CcuGgSwizzleTileIndex()` maps each linear dispatch slot `linear` to logical grid coordinates `(mi, ni)`—left-to-right on even M-rows and right-to-left on odd M-rows—improving L1 reuse of `B` tiles across consecutive steps.
2. **Three-Stage Double-Buffered K-Loop**: `ProcessKIteration()` loads `kStepK = 4` K-slices into ping/pong L1 buffers via `TLOAD`, extracts individual slices into ping/pong L0A/L0B tiles via `TEXTRACT`, and accumulates in FP32 in L0C.
3. **Packed Contiguous Output Slots**: On the Host, `BuildGroupPlan()` partitions the `258` tiles into groups. For group `g` with `take` valid tiles:
   - Each rank's shard size is `shardTiles[g] = CeilDiv(take, ranks)` tiles;
   - Group `g` occupies `ranks × shardTiles[g]` contiguous tile slots in the packed buffer (leaving up to `ranks - 1` padding slots at the end of the group);
   - After finishing tile `linear`, Cube stores the FP16 result directly into `partial[self]` at `packedOfLinear[linear]`.
4. **Atomic Group Readiness Counter**: After `TSTORE`, Cube executes `pipe_barrier(PIPE_ALL)` and `dsb(DSB_DDR)`, then atomically increments `groupDone[group * kReadyStride]` (64-byte cache-line isolated) via `dcci` + `st_atomic<int32_t>(1)`. Once the counter reaches `tilesInGroup[g]`, the entire group is ready in GM.

```text
Packed layout of Group g (example: 4 ranks, take = 26 tiles, shardTiles = CeilDiv(26, 4) = 7):
┌──────────────────┬──────────────────┬──────────────────┬──────────────────────────┐
│ Rank 0 Shard     │ Rank 1 Shard     │ Rank 2 Shard     │ Rank 3 Shard             │
│ (7 tiles: 0..6)  │ (7 tiles: 7..13) │ (7 tiles: 14..20)│ (5 valid + 2 pad tiles)  │
└──────────────────┴──────────────────┴──────────────────┴──────────────────────────┘
|<─────────────────────────── 4 × 7 = 28 contiguous tiles ─────────────────────────>|
```

### 2. Explicit CCU Collective and Concurrent Sharded AllReduce

`aiv_kernel.cpp` defines the two-stage collective chain:

```cpp
__ccu__ CcuEvent AllReduce(ParallelGroup<Gm>& input, ParallelGroup<Gm>& output)
{
    auto scratch = ccu::ScratchLike(input[0]);
    auto reduceCtx = ccu::GetContext();
    auto broadcastCtx = ccu::GetContext();
    auto reduced = TREDUCE<CollEngine::CCU>(input, scratch, ReduceOp::Sum, reduceCtx);
    return TBROADCAST<CollEngine::CCU>(output, scratch, broadcastCtx, reduced);
}
```

Key execution behaviors of this program:

- **Concurrent Per-Rank Rooted Shards (`root = self`)**:
  A single `TREDUCE + TBROADCAST` chain reduces onto one `root` rank and broadcasts from that `root`. In `aiv_kernel.cpp`, `BindShard()` sets `root = self` on every rank `r` and binds all peer views to **shard `r`** of the current group (`packedTile + self * shardTiles`, spanning `shardTiles` tiles). Across `N` ranks, all `N` CCU engines concurrently reduce and broadcast their respective `1/N` shards—together completing a full AllReduce for the group.
- **MS Handoff (Zero-GM Intermediate Scratch)**:
  Because the private `scratch` result produced by `TREDUCE` has `TBROADCAST` as its sole consumer, `RegisterCcu` keeps `scratch` inside CCU **MS** memory (`mission.UsesMsHandoff() == true`) whenever it fits the MS budget, avoiding both GM allocation and extra HBM read/write traffic. Setting `PTO_CCU_FUSION_FORCE_GM=1` on every rank forces `scratch` onto the GM path for testing.
- **Independent Input and Output Offsets**:
  Each AIV submission validates that peer views share a uniform relative input offset (`inOff`) and a uniform relative output offset (`outOff`) within their registered ranges, while allowing `inOff != outOff`. `main.cpp` shifts `args.output[rank]` by one tile (`outputShiftBytes = G_TILE_BYTES`) past its registered base `peerOutput[rank]` specifically to exercise distinct input and output offsets.

### 3. Build-Time Extraction and Runtime Lifecycle

#### Build-Time Code Generation (`extract_ccu_fusion.py`)

`CMakeLists.txt` enables `PTO_AUTO_CCU` on the explicit variant's device target and includes `cmake/pto_ccu_fusion.cmake`. External users can load the module with `find_package(pto-isa REQUIRED)`. The build runs `tools/ccu/extract_ccu_fusion.py` on device targets that define `__ccu__` entries after Bisheng preprocessing to emit:

- **Host header `aiv_kernel.hpp`**: declares the compile-time program descriptor `pto_ccu_generated::gemm_ar_aiv`;
- **Lowered AIV source**: strips the `__ccu__` definition, lowers `AllReduce(in, out)` into descriptor submission, and appends `pto::comm::CcuExecContext` to the AIV kernel launch ABI.

#### Runtime Lifecycle and Parameter Publishing (GM Row vs. Mapped XN)

1. **Register (`RegisterCcu`)**: Binds peer channels onto a compatible CCU die and reserves a CCU entry, trigger CKE, and completion counter. A single registration can be reused across multiple launches and group plans (see `--reuse-group-tiles`).
2. **Launch (`LaunchCcu`)**: Supplies per-rank allocation bases, `MemToken`s, buffer capacities, and `workItemCount = args.groups` for the current run, resetting the GM completion counter to zero.
3. **AIV Submission & Completion Wait**:
   - One AIV submitter per rank issues one in-flight call at a time until all `workItemCount` items are submitted.
   - **GM Descriptor Row (Default)**: Publishes the 8 64-bit descriptor words (including independent `inOff`, `bytes`, chunk loop parameters, and `outOff`) through a cache-flushed GM row before ringing the entry CKE.
   - **Mapped XN Registers (Optional)**: Setting `PTO_CCU_GEMM_AR_USE_XN=1` reserves eight mapped `XN` registers and writes parameters via ordered scalar MMIO stores before setting the entry CKE, using the exact same call interface and completion record.
   - CCU consumes the CKE before reading the descriptor, waits for the broadcast to finish across ranks, and advances the GM completion counter (`event.recordVA`).
   - AIV constructs a `Signal` from `event.recordVA` and waits with `TWAIT(signal, static_cast<int32_t>(event.seq), WaitCmp::GE)`.
4. **Drain & Synchronize (`Synchronize`)**: After the AIV stream drains, call `registered->Mission().Synchronize(timeoutMs)` to wait for the CCU Mission to retire. Launching again resets the same completion counter to zero—finish reading old events and save any results before relaunching or destroying `CcuDevice`.

## Memory Layout and MemToken Registration

Memory accessed remotely by CCU must be covered by a `MemToken` and exchanged across ranks via `CommMpiAllgather`. `main.cpp` packs all CCU-referenced regions into a single contiguous `payload` allocation:

| Buffer | Size | Remote Access / Token | Purpose |
| --- | --- | --- | --- |
| `partial` | `bufferCapacityBytes` | **Yes (covered by `payload` Token)** | Cube packed GEMM output; read across ranks by CCU `TREDUCE` |
| `output` | `bufferCapacityBytes + outputShiftBytes` | **Yes (covered by `payload` Token)** | Written across ranks by CCU `TBROADCAST` (views shifted by `+1` tile) |
| `scratch` | `bufferCapacityBytes` (`0` with MS handoff) | **GM path only (in `payload` Token)** | Holds intermediate `TREDUCE` output when MS handoff is disabled |
| `ready` (`groupDone`) | `kMaxGroups × 16 × 4B` | No (local only) | Per-group atomic tile completion counters |
| `groupMap` | `sizeof(CcuGroupTileMap)` | No (local only) | Lookup table mapping `linear → (group, packedSlot)` |
| `deviceArgs` | `sizeof(ProgressArgs)` | No (local only) | Group spans and peer bases uploaded to AIV |
| `lhs` / `rhs` | `G_M×G_K×2B` / `G_N×G_K×2B` | No (local only) | Local GEMM input matrices `A_i` and `B` |

`bufferCapacityBytes = (G_NUM_TILES + (ranks - 1) * kMaxGroups) * G_TILE_BYTES` reserves worst-case per-group alignment padding across up to `kMaxGroups` groups so any group plan fits within the same registration.

## Measured Performance (Reference)

Collected on **4-card `Ascend950DT_9582` with CANN 9.3.0** (devices 4–7, `ASCEND_GLOBAL_LOG_LEVEL=3`, `HCCL_OP_EXPANSION_MODE=CCU_MS`, `HCCL_PTO_GATE_DIE_ID=1`). Shape: `M=5416, K=6144, N=1408` (padded to `5504 × 1536`, `258` tiles), `compute_blocks=32`. Every rank passed golden verification (`maxDiff=0.117859, err=0`):

| Metric | Value |
| --- | --- |
| Compute-only | `319.942 us` (`292881 GFLOPS`) |
| Sequential | `527.851 us` (compute `312.296 us` + comm `215.555 us @ 109.9 GB/s`) |
| Pipelined | **`390.237 us`** (compute done `302.636 us`, comm done `390.237 us @ 60.7 GB/s`) |
| Speedup | `1.353x` |
| Time saved | `137.6 us` (`26.1%`) |
| Overlap eff | `63.8%` |
| Throughput | `960493 GFLOPS` (4-card total) |

### Methodology and Metric Definitions

Each mode publishes its group plan, runs 5 warmup iterations, and records 5 samples (`Compute-only`) or 10 samples (`Sequential` and `Pipelined`). Each sample records the slowest rank; the table reports sample means. `A` and `B` are uploaded once outside the loop. Buffer clearing, `LaunchCcu`, and argument uploads run before the cross-rank synchronization barrier; `t0` is taken immediately after that barrier returns, keeping registration and verification outside the timed window.

- **Compute-only**: Pure GEMM host time from `t0` until the Cube stream returns, with no AIV or CCU launched (`2 * M * K * N` FLOPs per rank).
- **Sequential**: 1 group covering all `258` tiles. The Cube stream finishes before AIV is launched, so compute (`312.296 us`) and communication (`215.555 us`) do not overlap.
- **Pipelined**: 10 groups (`9 × 26` tiles + `24` tiles), submitted group-by-group while Cube is running. `compute done` is the Cube stream ACL event elapsed time (`302.636 us`); `comm done` is the end-to-end host window from `t0` until Cube, AIV, and CCU have all completed (`390.237 us`).
- **Speedup / Time saved / Overlap eff**: `Speedup = Sequential / Pipelined`; `Overlap eff = Time saved / min(Sequential compute, Sequential comm) = 137.6 / 215.555 = 63.8%`.
- **Bandwidth accounting**: Uses the same remote reduce + broadcast byte formula as `gemm_ar`: `(258 - 65) + 65 × 3` tiles of `128 × 256` FP16 (`64 KiB`) per rank on 4 cards.

## Build and Run

### Option 1: Standalone Build & Run in This Directory (Recommended)

`run.sh` automatically generates missing input fixtures via `gen_data.py` and launches the multi-rank run with `mpirun` (set `ASCEND_RT_VISIBLE_DEVICES` to select specific physical NPU cards):

```bash
cd kernels/manual/a5/ccu_gemm_ar

# Build and run on 4 cards
./run.sh -n 4

# Build & generate inputs only / Reuse an existing build
./run.sh -n 4 --build-only
./run.sh -n 4 --run-only --build-dir ./build

# Override AIC block count and test Mission reuse with a second 128-tile group plan
./run.sh -n 4 --aic=28 --reuse-group-tiles=128
```

### Option 2: Select the Inline CCU Kernel with CMake

`inline_aiv_kernel.cpp` defines `gemm_ar_inline_aiv` with a CCU instruction chain inside the group loop.

```cpp
auto scratch = ccu::ScratchLike(in[0]);
auto reduced = TREDUCE<CollEngine::CCU>(in, scratch, ReduceOp::Sum);
const auto event = TBROADCAST<CollEngine::CCU>(out, scratch, reduced);
```

Set the general option `PTO_CCU_INSTRUCTION_FUSION=ON` at configure time. This example uses the option to select the inline AIV kernel. Both variants share the Cube kernel, input data, and output verification. Source the CANN environment and run these commands from the example directory.

```bash
cmake -S . -B build-inline -DPTO_CCU_INSTRUCTION_FUSION=ON
cmake --build build-inline --target ccu_gemm_ar
python3 gen_data.py --ranks 2
./run.sh --run-only --build-dir build-inline -n 2
```

### Enable Instruction-Level CCU Fusion on Another Operator

Set the target property on an existing A5 AIV device target. You can also enable `PTO_CCU_INSTRUCTION_FUSION` for an entire CMake directory.

```cmake
find_package(pto-isa REQUIRED)
set_property(TARGET my_aiv PROPERTY PTO_CCU_INSTRUCTION_FUSION ON)
```

List literal device source paths on the inline fusion target. Each file supports one AIV entry. The extractor partitions one straight-line block according to its dependencies. Put explicit `__ccu__` sources in a separate device target. Setting its `PTO_AUTO_CCU` property to `ON` overrides the directory default for inline fusion. The extractor diagnoses configuration generator expressions, preprocessor directives inside the entry and control flow that can skip a mission.

For `my_kernel.cpp`, the build emits `my_kernel.ccu.hpp` and `aiv/inline/my_kernel.aiv.cpp` under `generated/my_aiv/`. The device target compiles the generated AIV source. Link it into the host target and pass `pto_ccu_generated::target_my_aiv::source_my_kernel::<AIV entry name>` to `RegisterCcu`. Bind runtime arguments with `LaunchCcu` and pass `mission.Context()` when launching the AIV entry.

Bind each `TREDUCE`, `TBROADCAST`, `TGATHER`, `TSCATTER`, `TGET_ASYNC` or `TPUT_ASYNC` event with `auto` or `const auto`. Within a mission, each subsequent stage must either depend on the preceding event or read a value uniquely defined by the preceding stage. The extractor builds a dependency graph of CCU stages and intervening AIV statements. It tracks data, events and the order of accesses to shared storage. It prefers edges eligible for MS handoff and rejects merges that would create cycles. The AIV submits missions serially in topological order and keeps its other statements in their original relative order.

```cpp
auto got = TGET_ASYNC<CollEngine::CCU>(tmp, src, fromPeer);
auto sent = TPUT_ASYNC<CollEngine::CCU>(dst, tmp, toPeer, got);
if (!sent.Wait()) { trap(); }
```

In [relay.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/relay.cpp), both transfers share one submission and `tmp` remains in local GM. Use named tensors or `ParallelGroup` elements, with names or nonnegative decimal integers for peers and indices. Omit the context in inline calls. On the host, set `maxPayloadBytes` and supply per-rank payload windows and tokens covering the transfers via `LaunchArgs::peerWindows`. P2P-only tensors do not take `buffers` slots. Transfers stay in source order. Waiting and modifying `tmp` between transfers splits the chain into two missions, as in [relay_bias.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/relay_bias.cpp).

- [interleaved.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/interleaved.cpp) interleaves two independent chains as `Reduce₁, Reduce₂, Broadcast₁, Broadcast₂`. The extractor forms two missions, `Reduce₁ → Broadcast₁` and `Reduce₂ → Broadcast₂`, with one trigger each. Both broadcasts can consume their private temporaries through MS. The host still binds `[in1, in2, out1, out2, tmp1, tmp2]` in source order. If reordered accesses involve a write and their buffers overlap on any rank, such as `out1` and `in2`, `LaunchCcu` returns `CCU_E_PARA` before enqueueing.
- In [independent.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/independent.cpp), an independent `TADD` runs between Reduce and Broadcast. Both collectives share one mission and one entry CKE trigger per work item. Only a private temporary with a single compatible consumer can use MS. A named GM result can remain in one mission with GM writeback.
- In [materialized.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/materialized.cpp), AIV modifies the Reduce result through a reference. Generated code submits and waits for the first mission, executes the AIV code, then issues memory barriers before the next submission. The caller waits for the final event. Each mission publishes one descriptor and triggers its own CKE per work item. Waits, unknown effects and accesses that cannot be proven independent also split the chain. Each mission retains its own MS optimizations.
- Make GM views available before their mission submits. Bind `LaunchArgs::buffers` in order of first GM view use, then reserve temporary slots in declaration order. Provide GM storage for temporaries shared across missions, accessed by AIV or required by a GM fallback. A temporary takes its shape from `ScratchLike` and its root from constraints across missions.
- Before AIV indexes a temporary group dynamically or passes the entire group, the extractor must be able to prove that all ranks are initialized. For example, a `TREDUCE` rooted at rank 0 writes only `tmp[0]`, so access `tmp[0]` on rank 0. Even an ordinary function can retain an element reference or a derived view. After a call receives the group or an element, later writes to that group go to GM.
- Before partitioning, a chain can use up to 32 stages and 8 external GM views. Each mission supports up to 8 views including materialized temporary groups. The partitioned path supports up to 4 missions and requires mapped XN to be disabled. Registration checks device resources. The extractor does not repartition based on hardware budgets.
- The host uploads all mission arguments before launch. CCU waits for AIV doorbells only after all missions on that rank have been enqueued. If an enqueue fails, the host cancels the attempted missions and waits up to 5 seconds per stream. Skip AIV submission, release those resources and register again. Ranks still need to coordinate launch results.

#### Roots, buffer slots and submission order

- In this example each rank owns a different shard. An unannotated group uses the local rank as root, so its `rootIdx` must match that rank. To broadcast the same shard from a fixed root, use the same `rootIdx` and explicit root on every rank, for example `auto e = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(out), in);`. Setting only `rootIdx` to 0 can cause non-root ranks to reject submission while the root waits for its peers. Check all ranks before launch.
- On the general path, reserve one slot per `ScratchLike` in declaration order after the GM views. For views `in, mid, out` and temporaries `a, b`, bind `[in, mid, out, {}, b]` when only `a` stays in MS. `UsesMsHandoff()` means at least one edge uses MS. If unsure, provide sufficient GM storage for every temporary. The compact two-stage example uses a separate `CcuLaunchArgs` layout.
- Remove `submitterBlockId` from old calls and rebuild both host and device code. Serialize submissions sharing a context. Once the previous collective completes, another AIV block can submit the next item.

### Environment Variables

| Variable | Purpose | Default Behavior |
| --- | --- | --- |
| `ASCEND_CANN_PATH` | Path to CANN `set_env.sh` | Auto-detects `ASCEND_HOME_PATH/set_env.sh` or latest `/usr/local/Ascend/cann-*/set_env.sh` |
| `MPI_HOME` | MPICH installation prefix (if outside `PATH`) | Searches `PATH` for `mpirun.mpich` or `mpirun` |
| `GEMM_AR_DIR` | Case directory containing `input/` | Defaults to this example directory |
| `HCCL_OP_EXPANSION_MODE` | HCCL expansion mode | Set to `CCU_MS` by `run.sh` |
| `HCCL_PTO_GATE_DIE_ID` | Target CCU Gate Die ID | Set per hardware topology (e.g., `1`) |
| `PTO_CCU_GEMM_AR_USE_XN` | Set to `1` to publish parameters via 8 mapped `XN` registers | Disabled by default (publishes via a GM row) |
| `PTO_CCU_FUSION_FORCE_GM` | Set to `1` on all ranks to disable MS handoff and force GM scratch | Disabled by default (uses MS handoff when eligible) |
| `PTO_CCU_GEMM_AR_PRINT_SAMPLES` | Print per-iteration `[BENCH_SAMPLE]` lines when set | Prints `[BENCH_SUMMARY]` averages only |

## Troubleshooting

| Symptom | Cause and Resolution |
| --- | --- |
| `RegisterCcu` fails or logs `failed to plan kernel ... on die` | Peer channels cannot bind to a single CCU die on every rank, or MS/XN/CKE resources are unavailable. Check card topology, `HCCL_OP_EXPANSION_MODE=CCU_MS`, and `HCCL_PTO_GATE_DIE_ID`. |
| `missing .../input/M5416_K6144_N1408_R<N>_A.bin` | Rank count does not match prepared fixtures. Run without `--run-only` or execute `python3 gen_data.py --ranks <N>`. |
| AIV hits `trap()` (`!event.valid()`) | Device-side submission check failed: verify that the caller serializes submissions per context, prior event completion (`TWAIT`), exact `workItemCount` submissions, matching relative offsets across ranks, and full `MemToken` coverage. |
| Hang or counter mismatch on relaunch | Ensure `mission.Synchronize()` finished before calling `LaunchCcu` again, and ensure `PTO_CCU_FUSION_FORCE_GM` matches across all ranks. |

## Appendix: General Explicit `__ccu__` Capabilities

Beyond the two-stage `TREDUCE + TBROADCAST` shown here, explicit CCU extraction supports:

1. **Linear Collective Chains (up to 32 stages, subject to resource limits)**:
   - Compose `TREDUCE`, `TBROADCAST`, `TGATHER`, and `TSCATTER` in a linear chain. Each stage binds its own `ccu::GetContext()` and consumes the previous stage's event. Stage masks and CCU resources bound the chain length.
   - Function arguments are `ParallelGroup` views of contiguous FP16 GM with equal shard lengths. Pass `group` directly to use the local rank as root, or `ccu::WithRoot<0>(group)` for a fixed root. `TGATHER` outputs and `TSCATTER` inputs are rank-indexed shards resident on the root.
   - For general multi-view plans, `LaunchArgs::buffers` binds rank bases and capacities in function argument order, followed by one slot per `ScratchLike` in declaration order. Leave MS-only slots empty without shifting subsequent GM slots.
2. **Point-to-Point (P2P) Operations and Signals**:
   - Linear `__ccu__` chains can also include synchronous/asynchronous Put/Get, `TPUT_ASYNC_NOTIFY`, `TNOTIFY`, `TWAIT`, and `TTEST` (submitted once per chain by AIV).
   - Bind communicator-wide windows via `LaunchArgs::peerWindows` and pass the target `peer` at the AIV call. Signals support `Set`, `EQ`, and `NE`; `TTEST` can return a final boolean result. Place blocking signal waits after the last collective stage and ensure the signal producer progresses independently. AIV kernels may also bind a separate P2P context directly.
3. **Multiple `__ccu__` Entries in One Target**:
   - Pair `<name>.cpp` (containing `__ccu__` definitions) with `<name>_aiv.cpp` in the same A5 kernel target (if a target has only one CCU source and one AIV source, any AIV filename is accepted).
   - The build rule generates `<name>.hpp` and appends AIV kernel context parameters in `__ccu__` definition order. Every rank must register and launch entries in that same order. Concurrently launched entries require independent CCU instances, streams, trigger CKEs, completion counters, and channel notify slots (`RegisterCcu` returns empty if resources cannot be reserved). Each launch must submit the exact `workItemCount` it declared.
