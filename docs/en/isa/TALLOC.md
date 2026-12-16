# TALLOC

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

> No `TALLOC.svg` is provided. `TALLOC` is a **FIFO control-plane** primitive; it allocates a producer slot in a `TPipe` and exposes it as a `GlobalTensor` view. Its meaning is "reserve the next producer slot and bind it to the caller's `GlobalData` handle".

## Introduction

Allocate a producer FIFO slot from a `TPipe` and expose it as a `GlobalTensor` view.

`TALLOC` is used by the `GlobalData` split interface. It lets the producer get the current FIFO slot address, write data into that slot with normal memory instructions such as `TSTORE`, and then commit the slot with `TPUSH(Pipe&, GlobalData&)`.

On A5, A6, and A6R2 NPUs, `TALLOC` can also bind a [local slot view](#local-slot-views) in UB or L1.

## Operation Semantics

For the GlobalData flow:

1. `TALLOC(Pipe&, GlobalData&)` allocates a producer FIFO slot from a `TPipe` and exposes it as a `GlobalTensor` view. The producer can write data into the slot using instructions such as `TSTORE`.
2. `TPUSH(Pipe&, GlobalData&)` records data-ready synchronization for the slot allocated by `TALLOC`, committing the FIFO slot to the consumer. It does not store tile data itself.
3. `TPOP(Pipe&, GlobalData&)` waits for data-ready, assigns `gmTensor` to the current FIFO slot address, and increments the consumer tile index. It does not load data into a local tile or release the slot. The consumer can read data from the slot using instructions such as `TLOAD`.
4. `TFREE(Pipe&, GlobalData&)` releases the FIFO slot view returned by `TPOP(Pipe&, GlobalData&)`, notifying the producer that the slot space is free.

`TALLOC` performs three steps:

1. Wait for FIFO free space when `pipe.prod.getAllocateStatus()` and `Pipe::shouldWaitFree(pipe.prod.tileIndex)` are both true.
2. Compute the current FIFO slot address from `pipe.prod.tileIndex`.
3. Assign `gmTensor` to the FIFO slot address and increment the producer tile index.

`TALLOC` does not write any data and does not notify the consumer. The producer must write the slot contents before calling `TPUSH(Pipe&, GlobalData&)`.

### Local slot views

Local slot views require manual mode. `TALLOC<Pipe, SlotTile, Split>(pipe, slot)` waits for producer-side credits as needed, binds the tile view, and advances the producer index once. The entry offset must be nonnegative, and `entryOffset + SlotTile::StorageBytes` must fit within `SlotSize`, including layout padding. To bind the same view on both sides, use the same byte offset for `pipe.prod.setEntryOffset` and `pipe.cons.setEntryOffset`.

- `DIR_C2V` uses a `TileType::Vec` view of the consumer UB slot. In split mode, each participating AIV has its own slot at the same local address. The Cube producer writes each AIV's part through FIXP.
- `DIR_V2C` uses a `TileType::Mat` view of the whole shared L1 slot. In split mode, each participating AIV uses an MTE3 transfer such as `TINSERT` to write its own non-overlapping region.

Use the same `Split` for both endpoints and all operations on the pipe. On A5, set `IsNoSplit = true` for `TILE_NO_SPLIT` and `false` for a split pipe. In no-split mode, only AIV0 participates on the vector side. After writing the slot, call `TPUSH` once per reservation in FIFO order. See [Local slot commit](TPUSH.md#local-slot-commit) for consumer synchronization.

Use local reservation and commit when the producer assembles a slot with several transfers or selects the phase of each FIXP write. An ordinary local C2V accumulator `TPUSH` performs the reservation, transfer and commit itself. See [Local C2V accumulator unit flags](TPUSH.md#local-c2v-accumulator-unit-flags).

## C++ Intrinsic

Declared in `include/pto/common/pto_instr.hpp`:

```cpp
template <typename Pipe, typename GlobalData, TileSplitAxis Split,
          std::enable_if_t<is_global_data_v<GlobalData>, int> = 0, typename... WaitEvents>
PTO_INST RecordEvent TALLOC(Pipe &pipe, GlobalData &gmTensor, WaitEvents &... events);

template <typename Pipe, typename SlotTile, TileSplitAxis Split,
          std::enable_if_t<is_tile_data_v<SlotTile>, int> = 0, typename... WaitEvents>
PTO_INST RecordEvent TALLOC(Pipe &pipe, SlotTile &tile, WaitEvents &... events);
```

`Pipe` is typically a `TPipe` declared in `include/pto/npu/a2a3/TPush.hpp` or `include/pto/npu/a5/TPush.hpp`:

```cpp
template <uint8_t FlagID, uint8_t DirType, uint32_t SlotSize, uint32_t SlotNum,
          uint32_t LocalSlotNum = 2, bool IsNoSplit = false, bool EN_UNIT_FLAG = false>
struct TPipe;
```

## Constraints

- **CPU_SIM limitation**:
    - `TALLOC(Pipe&, GlobalData&)` is not currently implemented by CPU_SIM.
    - The host FIFO model supports the TileData push/pop/free flow, and `TPUSH<Pipe, TileData, TConfig>(pipe, tile)` also has a
      CPU fixpipe path. The GlobalData slot-view flow requires an NPU backend.
- **A2A3 GlobalData producer**:
    - `GlobalData` must satisfy `is_global_data_v<GlobalData>`.
    - `Direction::DIR_C2V`: the producer sees the whole FIFO slot.
    - `Direction::DIR_BOTH`: the Cube producer sees the whole FIFO slot; the Vector producer may apply split offsets according to `Split`.
    - `Direction::DIR_V2C`: split offsets may be applied for vector subblocks according to `Split`.
- **A5 GlobalData producer**:
    - `GlobalData` must satisfy `is_global_data_v<GlobalData>`.
    - `Direction::DIR_C2V_GM`: the producer sees the whole FIFO slot.
    - `Direction::DIR_V2C_GM`: split offsets may be applied for vector subblocks according to `Split`.
- **FIFO slot**:
    - `SlotSize` must be large enough for one logical FIFO entry.
    - `SlotNum >= 1`.
    - `Pipe::SyncPeriod` is derived from `SlotNum`: `(SlotNum <= 2) ? SlotNum : SlotNum / 2`.
    - On A5, A6, and A6R2, this formula gives the default period. Use the [`SyncPeriod_` template parameter](TPUSH.md#data-fifo-release-credits) to override it.
- **Split behavior**:
    - `TileSplitAxis::TILE_NO_SPLIT`: no sub-vector offset is applied.
    - `TileSplitAxis::TILE_UP_DOWN`: vector subblocks map to row halves.
    - `TileSplitAxis::TILE_LEFT_RIGHT`: vector subblocks map to column halves.
- **A6 split behavior**:
    - Only `TileSplitAxis::TILE_NO_SPLIT` is supported, because A6 hardware allows one AIC to communicate with one AIV.
- **Synchronization**:
    - Free-space waits are sparse and controlled by `Pipe::SyncPeriod`.
    - `TALLOC` does not record data-ready; use `TPUSH(Pipe&, GlobalData&)` after writing the slot.

## Examples

### Allocate, Store, Commit

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_talloc(__gm__ void *fifoMem)
{
    constexpr uint32_t M = 128;
    constexpr uint32_t N = 128;
    constexpr uint32_t FlagID = 0;
    constexpr uint32_t FifoDepth = 2;

    using Pipe = TPipe<FlagID, Direction::DIR_C2V, M * N * sizeof(T), FifoDepth>;
    using SlotGlobal = GlobalTensor<T, Shape<1, 1, 1, M, N>, Stride<1, 1, 1, N, 1>>;
    using VecTile = Tile<TileType::Vec, T, M, N, BLayout::RowMajor, M, N>;

    Pipe pipe(fifoMem, 0x0, 0x0);
    SlotGlobal slot;
    VecTile tile;
    TASSIGN(tile, 0x0);

    TALLOC<Pipe, SlotGlobal, TileSplitAxis::TILE_NO_SPLIT>(pipe, slot);
    TSTORE(slot, tile);
    TPUSH<Pipe, SlotGlobal, TileSplitAxis::TILE_NO_SPLIT>(pipe, slot);
}
```

### V2C Split Allocation

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_v2c_split(__gm__ void *fifoMem)
{
    constexpr uint32_t M = 64;
    constexpr uint32_t N = 128;
    constexpr uint32_t FullM = M * 2;
    constexpr uint32_t FlagID = 0;
    constexpr uint32_t FifoDepth = 2;

    using Pipe = TPipe<FlagID, Direction::DIR_V2C, FullM * N * sizeof(T), FifoDepth>;
    using SlotGlobal = GlobalTensor<T, Shape<1, 1, 1, M, N>, Stride<1, 1, 1, N, 1>>;
    using VecTile = Tile<TileType::Vec, T, M, N, BLayout::RowMajor, M, N>;

    Pipe pipe(fifoMem, 0x0, 0x0);
    SlotGlobal slot;
    VecTile tile;
    TASSIGN(tile, 0x0);

    TALLOC<Pipe, SlotGlobal, TileSplitAxis::TILE_UP_DOWN>(pipe, slot);
    TSTORE(slot, tile);
    TPUSH<Pipe, SlotGlobal, TileSplitAxis::TILE_UP_DOWN>(pipe, slot);
}
```
