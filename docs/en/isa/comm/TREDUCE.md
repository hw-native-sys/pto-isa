# TREDUCE

## Product Support<a name="section73648168211"></a>

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->


## Tile Operation Diagram

![TREDUCE all-to-root reduction in the collective communication family](../../../figures/isa/comm_collective.svg)

TREDUCE is the reduce quadrant of the collective family diagram above: all ranks send to root R0, which combines them with an operator (sum/max/...).

## Introduction

Reduce operation: gather data from multiple remote NPUs and perform element-wise reduction locally.


With `CollEngine::AIV`, only the root calls `TREDUCE`; non-root ranks make their source buffers ready and keep them valid throughout the operation.

**Large Tile Support**: When the GlobalTensor exceeds the UB tile capacity in rows and/or columns, the reduction is automatically chunked via 2D sliding.

## Math Interpretation

For each element `(i, j)` in the valid region:

$$ \mathrm{dst}^{\mathrm{local}}_{i,j} = \bigoplus_{r=0}^{N-1} \mathrm{src}^{(r)}_{i,j} $$

where $N$ is the number of ranks and $\oplus$ is the reduction operation (sum, max, min, etc.).

## Template Parameter

- `engine`:
    - `CollEngine::AIV` (default)
    - `CollEngine::CCU` (Ascend950 hardware, NPU_ARCH 3510; also supported in CPU_SIM)

## C++ Intrinsic

Declared in `include/pto/comm/pto_comm_inst.hpp`:

```cpp
// Basic reduce (accumulator + receive tile)
template <CollEngine engine = CollEngine::AIV,
          typename ParallelGroupType, typename GlobalDstData, typename TileData, typename... Args>
PTO_INST RecordEvent TREDUCE(ParallelGroupType &parallelGroup, GlobalDstData &dstGlobalData,
                              TileData &accTileData, TileData &recvTileData, ReduceOp op, Args&... args);

// Ping-pong reduce (accumulator + ping + pong tiles for double buffering)
template <CollEngine engine = CollEngine::AIV,
          typename ParallelGroupType, typename GlobalDstData, typename TileData, typename... Args>
PTO_INST RecordEvent TREDUCE(ParallelGroupType &parallelGroup, GlobalDstData &dstGlobalData,
                              TileData &accTileData, TileData &pingTileData, TileData &pongTileData,
                              ReduceOp op, Args&... args);
```

### CCU

```cpp
template <CollEngine Engine, typename Gm, typename... Events>
PTO_INST CcuEvent TREDUCE(
    ParallelGroup<Gm>& input, ParallelGroup<Gm>& output, ReduceOp op, CcuExecContext& ctx, Events&... events);
```

Use `<CollEngine::CCU>` with `CcuExecContext` for the asynchronous A5 overload. Register `ccu::CcuReduceKernel<HCCL_REDUCE_SUM, Root>` on the host. Tile overloads take `CcuTriggerContext` as the first variadic argument. See [A5 CCU setup](#a5-ccu).

## Constraints

- **CPU_SIM engine support**: With `CollEngine::CCU`, `HostManaged` uses pre-filled inputs and only the root calls. With `AivStored`, all ranks publish once, and the last publisher completes the reduction into the root's destination. This applies to both buffering overloads; see the [CPU_SIM guide](../../coding/cpu_sim.md) for group and buffer lifetime requirements.

- **Type constraints**:
    - `ParallelGroup::value_type::RawDType` must equal `GlobalDstData::RawDType`.
    - `TileData::DType` must equal `GlobalDstData::RawDType`.
- **Memory constraints**:
    - `dstGlobalData` must point to local address (on current NPU).
    - `accTileData`, `recvTileData` (or `accTileData`, `pingTileData`, `pongTileData`) must be pre-allocated UB tiles.
- **ParallelGroup constraints**:
    - `parallelGroup.tensors[r]` must refer to rank `r`'s source buffer (remote GM as seen by the root).
    - `parallelGroup.GetRootIdx()` identifies the reduce root.
    - All source tensors are assumed to have the same shape and strides.
- **Chunked mode constraints** (when data exceeds a single UB tile):
    - If `TileData` has static `ValidRow`, `GetShape(DIM_3)` must be divisible by `ValidRow`. Use a Tile with `DYNAMIC` ValidRow for partial row support.
    - If `TileData` has static `ValidCol`, `GetShape(DIM_4)` must be divisible by `ValidCol`. Use a Tile with `DYNAMIC` ValidCol for partial column support.

## Examples

### A5 CCU

Pass `mission.Context()` from the host launch as `ctx`.

```cpp
auto event = TREDUCE<CollEngine::CCU>(input, output, ReduceOp::Sum, ctx);
```

Use the same call order on each rank and set `workItemCount` to its number of calls. See the [A5 CCU test](../../../../tests/npu/a5/comm/st/testcase/treduce_ccu/) for host setup.

### Basic Reduce Sum

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

template <typename T, int SIZE, int NRANKS>
void reduce_sum(__gm__ T* group_addrs[NRANKS], __gm__ T* result, int my_rank) {
    using TileT = Tile<TileType::Vec, T, 1, SIZE>;
    using GTensor = GlobalTensor<T, Shape<1,1,1,1,SIZE>,
                                 BaseShape2D<T, 1, SIZE, Layout::ND>, Layout::ND>;

    // Stack-allocated tensors
    GTensor tensors[NRANKS];
    for (int i = 0; i < NRANKS; ++i) {
        tensors[i] = GTensor(group_addrs[i]);
    }

    comm::ParallelGroup<GTensor> group(tensors, NRANKS, my_rank);
    GTensor dstG(result);
    TileT accTile, recvTile;

    comm::TREDUCE(group, dstG, accTile, recvTile, comm::ReduceOp::Sum);
}
```

### Max Reduce

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

template <typename T, int SIZE, int NRANKS>
void reduce_max(__gm__ T* group_addrs[NRANKS], __gm__ T* result, int my_rank) {
    using TileT = Tile<TileType::Vec, T, 1, SIZE>;
    using GTensor = GlobalTensor<T, Shape<1,1,1,1,SIZE>,
                                 BaseShape2D<T, 1, SIZE, Layout::ND>, Layout::ND>;

    GTensor tensors[NRANKS];
    for (int i = 0; i < NRANKS; ++i) {
        tensors[i] = GTensor(group_addrs[i]);
    }

    comm::ParallelGroup<GTensor> group(tensors, NRANKS, my_rank);
    GTensor dstG(result);
    TileT accTile, recvTile;

    comm::TREDUCE(group, dstG, accTile, recvTile, comm::ReduceOp::Max);
}
```
