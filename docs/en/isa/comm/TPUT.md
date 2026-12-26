# TPUT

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

![TPUT synchronous remote write in the point-to-point communication family](../../../figures/isa/comm_p2p_sync.svg)

TPUT is the synchronous remote-write path in the point-to-point family diagram above: local GM -> UB staging tile -> remote GM.

## Introduction

Remote write operation: write local data to remote NPU's memory. Data is transferred via a UB tile as intermediate staging buffer.

When the GlobalTensor exceeds the UB tile capacity, TPUT automatically performs **2D sliding** — chunking rows (DIM_3) and columns (DIM_4) to fit each chunk into the tile, iterating over all outer dimensions (DIM_0, DIM_1, DIM_2).

## Math Interpretation

For each element `(i, j)` in the valid region:

$$ \mathrm{dst}^{\mathrm{remote}}_{i,j} = \mathrm{src}^{\mathrm{local}}_{i,j} $$

Data flow: `srcGlobalData (local GM)` → `stagingTileData (UB)` → `dstGlobalData (remote GM)`

## C++ Intrinsic

Declared in `include/pto/comm/pto_comm_inst.hpp`

### Single-tile (auto-chunking)

```cpp
template <AtomicType atomicType = AtomicType::AtomicNone,
          typename GlobalDstData, typename GlobalSrcData, typename TileData, typename... WaitEvents>
PTO_INST RecordEvent TPUT(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                          TileData &stagingTileData, WaitEvents&... events);
```

### Ping-pong double buffering

Uses two staging tiles to overlap TLOAD and TSTORE for adjacent chunks, hiding one DMA transfer behind the other.

```cpp
template <AtomicType atomicType = AtomicType::AtomicNone,
          typename GlobalDstData, typename GlobalSrcData, typename TileData, typename... WaitEvents>
PTO_INST RecordEvent TPUT(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                          TileData &pingTile, TileData &pongTile, WaitEvents&... events);
```

### Runtime atomic type

```cpp
template <typename GlobalDstData, typename GlobalSrcData, typename TileData, typename... WaitEvents>
PTO_INST RecordEvent TPUT(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                          TileData &stagingTileData, AtomicType atomicType, WaitEvents&... events);
```

### CCU

```cpp
template <CollEngine Engine, typename Dst, typename Src, typename... Events>
PTO_INST RecordEvent TPUT(Dst& dst, Src& src, CcuExecContext& ctx, uint32_t peer, Events&... events);
```

On A5, `TPUT<CollEngine::CCU>` writes local `src` to `dst` on `peer` and waits before returning. A failure raises a device error. See [CCU transfer requirements](TPUT_ASYNC.md#ccu).

## Constraints

- **Type constraints**:
    - `GlobalSrcData::RawDType` must equal `GlobalDstData::RawDType`.
    - `TileData::DType` must equal `GlobalSrcData::RawDType`.
    - `GlobalSrcData::layout` must equal `GlobalDstData::layout`.
- **Memory constraints**:
    - `dstGlobalData` must point to remote address (on target NPU).
    - `srcGlobalData` must point to local address (on current NPU).
    - `stagingTileData` / `pingTile` / `pongTile` must be pre-allocated in Unified Buffer.
- **Valid region**:
    - Transfer size is determined by `GlobalTensor` shape (auto-chunked to fit tile).
- **Atomic operation**:
    - `atomicType` supports `AtomicNone` and `AtomicAdd`.
- **Ping-pong**:
    - `pingTile` and `pongTile` must have the same type and dimensions.
    - Must reside at non-overlapping UB offsets.

## Examples

### Basic Usage

```cpp
#include <pto/comm/pto_comm_inst.hpp>
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
void example_tput(__gm__ T* local_data, __gm__ T* remote_addr) {
    using TileT = Tile<TileType::Vec, T, 16, 16>;
    using GShape = Shape<1, 1, 1, 16, 16>;
    using GStride = BaseShape2D<T, 16, 16, Layout::ND>;
    /*
    If the globalTensor is larger than UB Tile, TPUT will perform 2D sliding automatically.
    using GShape = Shape<1, 1, 1, 4096, 4096>;
    using GStride = BaseShape2D<T, 4096, 4096, Layout::ND>;
    */
    using GTensor = GlobalTensor<T, GShape, GStride, Layout::ND>;

    GTensor srcG(local_data);
    GTensor dstG(remote_addr);
    TileT stagingTile;
    TASSIGN(stagingTile, 0);

    // Basic remote write
    comm::TPUT(dstG, srcG, stagingTile);

    // Remote write with atomic add
    comm::TPUT<AtomicType::AtomicAdd>(dstG, srcG, stagingTile);
}
```

### Ping-pong Double Buffering

```cpp
// The (rows, cols) constructor requires DYNAMIC ValidRow/ValidCol
using PingPongTileT = Tile<TileType::Vec, T, 64, 64, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
constexpr size_t tileUBBytes = ((64 * 64 * sizeof(T) + 1023) / 1024) * 1024;
PingPongTileT pingTile(64, 64);
PingPongTileT pongTile(64, 64);
TASSIGN(pingTile, 0);
TASSIGN(pongTile, tileUBBytes);  // Non-overlapping UB region

// Overlaps TLOAD[i+1] with TSTORE[i] for better pipeline utilization
comm::TPUT(dstG, srcG, pingTile, pongTile);
```

### Runtime Atomic Type

```cpp
// Select atomic type at runtime instead of compile-time template parameter
comm::TPUT(dstG, srcG, stagingTile, AtomicType::AtomicAdd);
```
