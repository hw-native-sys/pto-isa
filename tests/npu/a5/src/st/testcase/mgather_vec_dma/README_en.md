# A5 MGATHER vector DMA tests

This system test gathers records from global memory (GM) into the unified buffer (UB). It exercises the four
DMA modes in manual and auto mode. The [MGATHER ISA guide](../../../../../../../docs/en/isa/MGATHER.md#a5-dma)
defines the tensor shapes, alignments and descriptor encodings.

| Mode | Third argument | Fourth argument | Destination order |
| --- | --- | --- | --- |
| `DmaScalar` | Valid physical `int32_t` or `uint32_t` row IDs in GM or UB | | Selection order |
| `DmaVector` | Valid physical `int32_t` or `uint32_t` row IDs in UB | UB scratch tile of `int64_t` byte offsets | Selection order |
| `DmaOffsets` | Valid `int64_t` byte offsets in UB | | Selection order |
| `DmaPaired` | Two-row `uint64_t` UB tile of byte offsets and DMA controls | | Order described by the metadata |

All four calls use `MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::…>`. The first three
modes copy records directly into selection order. They use one DMA for a nondecreasing pair when
the pitches fit the paired instruction, and two single transfers for descending pairs or pitches
that do not fit. A duplicate can use paired DMA with zero source pitch. An odd final selection uses
one single transfer.

## Stage row IDs in UB

`DmaVector` computes the offsets with a vector function and orders the scratch writes before they are
read on the scalar pipe. Choose enough physical columns for 32-byte alignment in each tile. The valid
length in both tiles is the number of records to gather. For example, three row IDs use eight physical
`int32_t` columns and the corresponding scratch tile uses four physical `int64_t` columns.

```cpp
using IdTile = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 3>;
using OffsetTile = Tile<TileType::Vec, int64_t, 1, 4, BLayout::RowMajor, 1, 3>;
IdTile ids;
OffsetTile tmp;
// In manual mode, assign UB addresses to ids, tmp and dst before use.
Event<Op::TLOAD, Op::VECTOR> ready = TLOAD(ids, gmIds);
MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaVector>(dst, table, ids, tmp, ready);
```

Finish any prior use of `tmp` before the vector function overwrites it. The timed manual cases
use the default `EVENT_ID0` for one V → S set and wait. If a V → S event is already outstanding
on slot 0, pass a free ID as the fourth template argument. `NativeFp4DmaVectorLiveEvent`
keeps the caller's event 0 live while the gather uses `EVENT_ID6`.

Use MTE2 → S after loading IDs or metadata for the other modes. Follow a DMA gather with MTE2 → V
before a vector consumer, or MTE2 → MTE3 before `TSTORE`. In auto mode, express these dependencies
using the tiles passed to the PTO operations and omit the event ID. The auto tests reuse tiles
across iterations in all four modes. `AutoLiveScalar` keeps a separate `TLOAD` → `GetValue`
dependency live across each gather.

## Prepare paired descriptors

The `VfPaired` tests use [gather_metadata.h](gather_metadata.h) to construct metadata in a vector
function. Order the ID load before the vector function with MTE2 → V, and order the metadata writes
before `DmaPaired` with V → S. The direct `DmaPaired` cases load the same metadata prepared by the
Python fixture.

For a pair `[62, 4]` with 288-byte records, the example records base offset `4 × 288 = 1152`
and source pitch `(62 − 4) × 288 = 16704`. The control includes the destination pitch and
`GATHER_PAIR_ACTIVE` and `GATHER_PAIR_REVERSED`. These descriptors emit `[4, 62]`. The reversal
bit is available to a downstream consumer. The first three modes emit `[62, 4]` directly.

The example VF duplicates a lone valid row in a complete pair and clears the active bit when neither
selection is valid. The inactive pair leaves the destination unchanged. An active odd final selection
writes one record. The fourth template argument enables `AllActive` when every descriptor is active.

### Reuse a kernel metadata bank

When a VF writes separate offset and control arrays in UB, a manual kernel can reuse them
directly. Set the metadata tile's physical row pitch to the distance between the arrays
in `uint64_t` words. A slice of 32 records has 16 valid columns in each row.

In this example, the control array starts 512 bytes (64 words) after the offset array.
The tile view selects one slice from both arrays.

```cpp
using PairSlice = Tile<TileType::Vec, uint64_t, 2, 64, BLayout::RowMajor, 2, 16>;
PairSlice meta;
TASSIGN(meta, offsetsUbAddress + slice * 16 * sizeof(uint64_t));
MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired>(dst, table, meta);
```

In manual mode, complete V → S once before the first scalar read of the prepared bank.
Subsequent `DmaPaired` or `DmaOffsets` calls on the same ready data need no additional V → S
event. Order each destination's reuse and consumption separately.

## Resolve paged row IDs upstream

The `ScalarGm` tests pass a contiguous GM slice of physical row IDs to `DmaScalar`. The paged
variant launches `runResolvePages` first to translate logical IDs into physical IDs in the requested
order. Both variants then gather and compare the same 1,024 records directly.

The optional `prefetchScalarMetadata` helper issues D-cache hints for read-only GM metadata.
Use a positive multiple of 64 bytes for the slice size. Pass a 64-byte-aligned pointer and the
number of bytes remaining in the array. The helper skips hints with less than 256 bytes of backing
storage and provides no synchronization.

## Run and interpret the tests

Set up CANN with the A5 simulator, GTest and NumPy. From the repository root, run both suites or use
the `ScalarGm` filter to run the scalar cases.

```bash
python3 tests/script/run_st.py -r sim -v a5 -t mgather_vec_dma
python3 tests/script/run_st.py -r sim -v a5 -a -t mgather_vec_dma
python3 tests/script/run_st.py -r sim -v a5 -t mgather_vec_dma -g 'MGATHERVECDMATest.*ScalarGm*'
```

When testing synchronization, also check the simulator log for `already has same set_flag`.
The simulator can report a duplicate event even when the output matches and GoogleTest passes.
The `AutoReuseDmaVector` loop exercises both the offset read and the next iteration's ID load.

The suites check packed FP4 and BF16 byte-for-byte against the Python reference, with ascending,
descending and repeated IDs, odd tails and guards. The `NativeFp4Padded*` cases use the native
`float4_e2m1x2_t` type to verify a 96-byte GM row pitch, a 64-byte UB row pitch and untouched
destination padding across all four modes. The unsigned `DmaVector` cases cover a full 64-ID vector,
65 IDs with a one-ID tail, and 160 IDs with two full vectors followed by 32 IDs. Each group of 32 IDs
selects different rows so the output check detects repeated chunks. The column cases read contiguous
`[R, 1]` IDs in GM and column-major UB tiles. The manual suite also runs a SIMT comparison against
the same ordered reference.

Manual tests report device `SYS_CNT` ticks. `MGATHER_VEC_DMA_CSV` measures input preparation and gather
completion. `VfPaired` issues its validation descriptor store inside the interval without waiting
for it to complete. The payload store follows the end timestamp.
`MGATHER_SCALAR_GM_CSV` measures 1,024 rows from before the prefetch hints through the final
output store. Upstream page resolution is outside the scalar timing window.
