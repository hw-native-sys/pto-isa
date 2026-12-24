# Sparse FlashMLA numerical and pipeline design

The A5 kernel computes 64 query heads per job over 128-token tiles. One
AIC handles QK and PV for each job, and two AIVs handle 32 heads each during
softmax and output. See the [tensor contract](../README_en.md#tensor-contract)
and [instruction interfaces](instructions_en.md).

## Conditional rescaling

Q, decoded K/V and P use BF16. QK and PV accumulate in FP32, and the row
state and running output use FP32. For each row, the true maximum `m` tracks
all valid scaled scores seen so far, while a held basis `b` sets the range
of the exponentials. The first tile initializes the state. On later tiles,
an AIV updates its 32 bases when any row's maximum increase over its basis
exceeds `ln(256)`.

```text
m_new = max(m_old, max(valid scaled scores))
local_trigger = not first_tile and max_rows(m_new - b_old) > ln(256)
b_new = m_new if first_tile or local_trigger else b_old
alpha = exp(b_old - b_new)                        # zero for previously unseen rows
p = exp(score - b_new)                           # zero at masked positions
l_new = alpha * l_old + sum(p)                    # sum before BF16 conversion
if either AIV triggers:
    saved_O = (saved_O + pending_L0C) * alpha     # before the current PV
    pending_L0C = 0
pending_L0C += BF16(p) @ BF16(V)
```

The threshold gives the basis slack of eight in base-2 score units described
in [FlashAttention-4, section 3.1.4](https://arxiv.org/html/2603.05451v1#S3.SS1.SSS4).
The AIV that retains its basis uses alpha one for rows with prior mass. The
merged decision controls export of the common PV segment. AIC retains the
four FP32 PV fragments in L0C across skipped exports. The last tile always
exports the remaining segment, including when it triggers a conditional export
of the preceding segment.

For a nonempty row, the final LSE is `b + log(l)`. The output multiplier is
`1 / l` without a sink, or `sigmoid(LSE - sink) / l` with one. This applies
the sink weight without modifying the reported LSE. Holding the basis can
produce exponentials greater than one. BF16 rounding and FP32 accumulation
order govern the device-arithmetic reference. See the
[reference implementation](../golden/reference.py).

## Pipeline and memory ownership

Each physical AIC and its two AIVs process a persistent stream of jobs.
Jobs are ordered by flattened `(batch, query, head group)`, with one head group
for H64 and two for H128. Physical block `i` takes jobs `i`, `i + launchCount`
and so on. At steady-state stream position `t`, Cube submits PV for `t-2`,
publishes the score for `t-1`, then submits QK for `t`. The AIVs prepare KV
for `t` and softmax for `t-2`, and finalize output for `t-3` when that
position completes a job. The stream crosses empty jobs and job boundaries.
Priming starts the stream, and the drain completes its remaining stages.

The 128 selection positions form two 64-token KV regions, each split into
32-token gather slices. MTE3 places each AIV's decoded panel at the
corresponding row offset in a compact 64 × 512 L1 region slot.

| KV region | Selection positions | AIV0 slice and L1 row | AIV1 slice and L1 row |
| --- | --- | --- | --- |
| 0 | 0–63 | Slice 0, row 0 | Slice 1, row 32 |
| 1 | 64–127 | Slice 2, row 0 | Slice 3, row 32 |

AIVs gather 288-byte cache records into raw UB slots and dequantize into
padded NZ panels. AIC binds K and V views to the same L1 region bytes.
In L0A, P overwrites Q at byte ranges `[16,24)` and `[48,56)` KiB.
MTE1 restores these ranges for the next tile only after an intervening PV.
It can load the untouched ranges of the next query while PV consumes P. The L1 query halves have independent readiness and release
events. An alternate upper half lets the next job preload part of Q.

| Storage | Producer | Release |
| --- | --- | --- |
| Three metadata banks | MTE2 loads indices and V writes descriptors and masks | Last softmax mask read of the bank's batch |
| Two raw UB slots per AIV | MTE2 paired gather | Dequantization reads the slot |
| Two decoded NZ panels per AIV | Dequantization VF | MTE3 inserts the panel into L1 |
| Three KV slots per 64-token region | AIV MTE3 via V2C `TPUSH` | AIC `TFREE` after the final V extraction from the region |
| Two L1 probability slots | AIV MTE3 via V2C `TPUSH` | AIC `TFREE` after the last P extraction, with reuse credit posted every two slots |
| One UB score slot per AIV | AIC FIX via split C2V `TPUSH` | AIV `TFREE` after the probability VF reads the score |
| Four UB PV fragment slots per AIV | AIC FIX via C2V `TPUSH` | AIV `TFREE` after the corresponding output update reads the fragment |
| Packed output and LSE per AIV | Final output VFs or empty-job fill | MTE3 posts the output-reuse credit after the LSE store |

Each metadata bank covers up to 256 indices from one cache in one job. A
bank contains both gather descriptors and the softmax masks. The cursor
advances the bank only when the batch ends. The data FIFOs advance on their
own handoffs and keep their credits across job boundaries. L1 holds 96 KiB
for Q and its alternate upper half, 384 KiB for KV and 32 KiB for P.

Each AIV reserves 260,416 bytes (254.3125 KiB of 256 KiB) in UB. Each
row-state slot spans a full 256-byte register, including the inactive
lanes of a 32-row load. Each metadata bank covers the physical extent of
the final paired gather view. See the [logical tile and ring sizes](../flash_mla_config.h),
[job cursor](../flash_mla_cursor.h) and [A5 memory layout](../flash_mla_layout.h).

## Event IDs

Cross-core IDs below are for AIV0. AIV1 uses each listed ID plus 16.
Directions distinguish publications from returned credits.

| Resource | Ready | Release or reply |
| --- | --- | --- |
| KV region 0 | 0 AIV → AIC | 1 AIC → AIV |
| KV region 1 | 2 AIV → AIC | 3 AIC → AIV |
| QK score | 4 AIC → AIV | 5 AIV → AIC |
| Rescale decision | 7 AIV → AIC | 7 AIC → AIV |
| Probability P | 8 AIV → AIC | 9 AIC → AIV |
| PV fragment | 10 AIC → AIV | 11 AIV → AIC |

Local events are scoped to a pipe pair. On each AIV, V ↔ MTE2 IDs 1–3,
4–5 and 6–7 protect metadata, raw gather slots and optional sink values,
respectively. V → S uses 1–3 for gather descriptors and 4 for the rescale
predicate. V ↔ MTE3 uses 1 for P and 2–3 for decoded KV. V → MTE3 uses
4–7 for final output fragments, and MTE3 → V uses 4 for output reuse.
On AIC, MTE1 ↔ MTE2 uses 6 and 7 for the two Q halves and 5 for the
alternate upper half. MTE1 ↔ M uses 2–3 for L0A and 4–7 for L0B.
M ↔ FIX uses 2–3 for QK accumulators and 4–7 for PV fragments. Local
fences use ID 0. See the [cross-core pipe aliases](../flash_mla_common.h),
[AIC events](../flash_mla_aic.h) and [AIV events](../flash_mla_aiv.h).

## PV export and output completion

After the first tile, the row softmax VF writes a local rescale predicate
before the probability VF packs P. A native V2C control pipe merges the two AIV predicates on AIC.
The C2V reply communicates the shared export decision. AIC can issue the
initial PV operand loads before waiting for that decision. The four PV FIFO
slots hold one full conditional export, leaving FIX free to publish the next
score. Each AIV consumes conditional exports in two pairs of fragments,
using one alpha load for both fragments in each pair.

The final update adds the last PV segment and stores O in four 128-column
fragments. It reads FP32 and packs BF16 in increasing column order, allowing
both views to share UB storage. The row-state slot can return after the
update because the normalization VF has packed LSE into separate UB storage.
At a job boundary, the scheduler queues the successor's initial P transfer
before the previous final update when available. It stores the previous LSE
on the next step, after the successor's KV and P transfers for that step.
The drain also completes the last job's LSE store. Each AIV writes 32
consecutive FP32 heads at `job * 64 + subblock * 32`, giving contiguous
`[B,Q,H]` storage.

## Diagnostic stamps

[flash_mla_profile.h](../flash_mla_profile.h) defines stage stamps for jobs,
query loads, dequantization, QK, softmax, PV, global output updates and
output stores. The `FLASH_MLA_MARK_STAMP_COMPUTE_PIPE` and
`FLASH_MLA_MARK_STAMP_DATA_PIPE` build definitions enable the respective
stamps in an NPU build. The simulator requires both definitions to be zero.
Use stamp-free builds for timing because MTE data stamps add same-pipe
barriers.

- `Q_LOAD` parts 0 and 1 follow the lower and upper query-half transfers.
  A prefetched half can appear before its job-start stamp.
- `DEQUANT` uses global slice numbers 0–3. QK operand part numbers are
  `region * 4 + depth_slice`, and PV operand part numbers are
  `fragment * 2 + region`.
- Conditional output updates mark parts 0 and 2. Final updates and O stores
  mark parts 0–3, and part 4 marks LSE completion and output reuse.

Logical ordinals wrap modulo 50. Follow the event order and job markers
across wraps.
