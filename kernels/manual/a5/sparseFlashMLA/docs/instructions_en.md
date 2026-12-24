# Tile instruction interfaces

The AIC and AIV scheduler binds tile views and uses the A5 PTO instructions
for transfers and synchronization. The local vector instructions prepare
metadata, dequantize the FP4 cache and compute the attention updates.

## Vector instructions

Local instruction entries use `PTO_INST`, accept optional wait events and
return `RecordEvent`. The caller owns UB allocation and pipe handoffs.

| Instruction | Tile contract |
| --- | --- |
| [`TGatherMetaData`](../custom/TGatherMetaData.hpp) | Converts a batch of up to 256 indices into validity masks, paired byte offsets, DMA controls and valid counts for up to two attention tiles. |
| [`TDequantKey`](../custom/TDequantKey.hpp) | Reads packed FP4 records and pair controls, restores logical token order and writes one padded 32 × 512 BF16 NZ panel. |
| [`TSoftMaxRow`](../custom/TSoftMaxRow.hpp) | Updates FP32 row maxima and held bases from scores and masks. After the first tile it also writes alpha and the rescale predicate. |
| [`TSoftMaxProb`](../custom/TSoftMaxProb.hpp) | Updates FP32 row sums and packs the BF16 exponentials into a padded NZ probability tile. |
| [`TGlobalUpdate`](../custom/TGlobalUpdate.hpp) | Updates running FP32 output from a pair of 128-column fragments, sharing one alpha load. The final update processes one fragment at a time, applies the row multiplier and packs BF16 output. |
| [`TOutputNormalize`](../custom/TOutputNormalize.hpp) | Computes FP32 LSE from the held bases and row sums. It incorporates the optional attention sink into the output multipliers. |

Separate softmax row and probability instructions let an AIV consume a
previous PV export between the two vector functions. The first update of
each job uses registers initialized to zero for its running output.

## Gather and stores

[`TLOAD`](../../../../../docs/en/isa/TLOAD.md) loads query slices, sink
values and active index batches. The scheduler waits for the metadata VF
before issuing
`MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired>`.
Each 32-record slice binds a `uint64_t` descriptor tile with two rows of 16
valid entries and a 128-word row pitch. Row 0 holds byte offsets from the
cache base. Row 1 holds DMA controls with source and destination strides.
The gather duplicates a lone valid partner and skips pairs with both entries
masked. `TDequantKey` uses the controls to restore the original logical
order and softmax consumes the validity masks. When all 128 selection
positions in a tile are valid, the kernel sets the fourth template argument
`AllActive=true` to skip the per-pair activity test. See the
[MGATHER instruction](../../../../../docs/en/isa/MGATHER.md#a5-dma).

`TSTORE` writes each 128-column BF16 output fragment with a 2,048-byte UB
row pitch and a 1,024-byte GM row pitch. Each AIV stores 32 contiguous FP32
LSE values in a single 128-byte transfer. For an empty job, `TEXPANDS` fills
zero output and positive-infinity LSE, and each AIV stores its entire
512-column slice of the output at once. See the
[TSTORE instruction](../../../../../docs/en/isa/TSTORE.md) and
[TEXPANDS instruction](../../../../../docs/en/isa/TEXPANDS.md).

## Data and control pipes

The data transfers use the native local A5 `TPipe` FIFOs with `TILE_UP_DOWN`
for the two AIV endpoints. `TPUSH` publishes a slot, `TPOP` waits and binds
the consumer tile, and `TFREE` retires a slot after the consumer's final
read. See [TPUSH](../../../../../docs/en/isa/TPUSH.md),
[TPOP](../../../../../docs/en/isa/TPOP.md) and
[TFREE](../../../../../docs/en/isa/TFREE.md).

AIC uses [`TRESHAPE`](../../../../../docs/en/isa/TRESHAPE.md) to bind a V
view to the KV bytes read as K. Score pushes use a split final-phase FIX
transfer. For PV, AIC uses [`TALLOC`](../../../../../docs/en/isa/TALLOC.md)
to reserve a slot, then publishes it after writing both AIV destinations.

The two rescale control pipes carry `uint32_t` payloads. After the first tile, the row VF signals
V-to-S readiness before the AIV publishes its UB predicate with V2C `TPUSH`.
AIC uses `CtrlMergeMode::OR` in `TPOP` and broadcasts the merged result by C2V
`TPUSH`. Each AIV consumes the reply before sending its next request,
protecting reuse of the depth-one mailbox. Pipe aliases are in
[flash_mla_common.h](../flash_mla_common.h). See the
[design reference](design_en.md#pipeline-and-memory-ownership) for FIFO
capacity, ownership and [event IDs](design_en.md#event-ids).
