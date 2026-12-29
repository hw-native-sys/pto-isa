# TQUANT DN — Axis-0 Grouped Quantization and DN→ZZ

> **Page type:** algorithm topic page for the DN (axis-0 grouped) quantization path and the DN→ZZ layout transformation consumed by Cube. The general `TQUANT` instruction reference lives in [TQUANT.md](TQUANT.md); this page documents the DN grouping contract, the DN→ZZ transformation, and the `TMOV` interface used to drive Cube directly from packed FP4 codes.

## Tile Operation Diagram

![TQUANT tile operation](../../figures/isa/TQUANT.svg)

## Introduction

**ND** ("normal direction") is the default MX grouping: groups of 32 along **axis 1**
(columns). **DN** denotes the transposed-style grouping along **axis 0** (rows) — groups
of 32 consecutive rows. Both modes produce RowMajor tiles; "DN"/"ND" refers only to the
*grouping axis*, not the storage layout. DN is used in FlashAttention where the softmax
output (P matrix) has its natural grouping along the M (row) dimension.

After DN quantization, the FP8 data is converted to NZ via the stock `TMOV(ND→NZ)` and
the E8M0 exponents are converted to ZZ via the new `TMOV<grp_axis=0>(DN→ZZ)`.

## C++ Intrinsic

The existing `<grp_axis, mx_alg>` interface is retained unchanged and keeps the
non-interleaved behavior. A bool-template overload enables interleaving:

```cpp
template <int grp_axis, auto mx_alg, typename TileDataOut = void, typename TileDataSrc = void,
          typename TileDataExp = void, typename TileDataMax = void, typename TileDataScaling = void,
          typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                           TileDataScaling *scaling, WaitEvents &...events);

template <int grp_axis, auto mx_alg, bool interleave, typename TileDataOut = void, typename TileDataSrc = void,
          typename TileDataExp = void, typename TileDataMax = void, typename TileDataScaling = void,
          typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &... events);
```

### Parameters

| Parameter | Description |
|-----------|-------------|
| `grp_axis` | **0** = DN (groups on axis 0 / rows); **1** = ND (groups on axis 1 / columns, default) |
| `mx_alg` | Combined destination-format + scale-algorithm tag (`MxQuantAlg` enum) |
| `interleave` | DN only: write E8M0 as adjacent row-group pairs in flattened `[ceil(M/64), align32(2*N)]` tile form (valid shape `[ceil(ValidM/64), 2*ValidN]`) |
| `dst` | Output FP8/FP4 tile (RowMajor, same shape as `src`) |
| `src` | Input fp32/bf16/fp16 tile (RowMajor `M×N`) |
| `exp` | Output E8M0 exponent tile: shape `M̂×N` for DN, `M×Γ` for ND |
| `max` | Scratch per-group abs-max tile |
| `scaling` | Scratch per-group scaling tile |

### `MxQuantAlg` values

```cpp
enum class MxQuantAlg {
    OcpMxFp8E4M3 = 0, // MXFP8 E4M3 + OCP scale
    NvMxFp8E4M3  = 1, // MXFP8 E4M3 + NV scale
    OcpMxFp4E2M1 = 2, // MXFP4 E2M1 + OCP scale
    NvMxFp4E2M1 = 3,  // MXFP4 E2M1 + NV scale
};
```

For DN (`grp_axis=0`), MXFP8 supports `fp16`, `bf16`, and `fp32` input, while
MXFP4 supports `fp16` and `bf16`. Both the ordinary E8M0 layout and the optional
interleaved layout are supported:

| Quantized format | Scale algorithm | Input types | `interleave` |
|------------------|-----------------|-------------|--------------|
| MXFP8 E4M3 | OCP | fp16 / bf16 / fp32 | `false` (default) / `true` |
| MXFP8 E4M3 | NV | fp16 / bf16 / fp32 | `false` (default) / `true` |
| MXFP4 E2M1 | OCP | fp16 / bf16 | `false` (default) / `true` |
| MXFP4 E2M1 | NV | fp16 / bf16 | `false` (default) / `true` |

Omitting the bool template argument is equivalent to `interleave=false`, so
existing callers retain the original exponent layout.

> **Backward compatibility:** the old `TQUANT<QuantType::MXFP8, ...>` interface is
> retained unchanged. The `<grp_axis, mx_alg>` form is the preferred interface going
> forward; nothing is removed.

## DN Output Shapes

For a source tile `M×N` with `M̂ = M/32`, `Γ = N/32`:

| Output | ND (`grp_axis=1`) | DN (`grp_axis=0`) |
|--------|-------------------|-------------------|
| FP8/FP4 data | `M×N` RowMajor | `M×N` RowMajor (identical) |
| E8M0 exponent | `M×Γ` | `M̂×N` |
| Max / Scaling | `M×Γ` | `M̂×N` |

The **data tile is identical** between ND and DN (same `(r,c)` addresses); only the
exponent/max/scaling tile shapes differ. Therefore `TMOV(ND→NZ)` on the data is
reused unchanged. Only the exponent needs a new transform: **DN→ZZ**.

When `interleave=true`, the E8M0 bytes are written in the non-tail-axis
`aclnnDynamicMxQuant` order. PTO flattens its last two logical axes:

```text
E_OUT[p, c, 0] = E_DN[2p, c]
E_OUT[p, c, 1] = E_DN[2p + 1, c]

E_FLAT[p, 2c]     = E_OUT[p, c, 0]
E_FLAT[p, 2c + 1] = E_OUT[p, c, 1]
```

The physical byte sequence is therefore `row0_col0, row1_col0, row0_col1,
row1_col1, ...`. The default is `false`, preserving the original RowMajor
`M_hat x N` exponent output. The interleaved Tile shape and valid shape are:

```text
TileShape  = [ceil(TileM / 64), align32(2 * TileN)]
ValidShape = [ceil(ValidM / 64), 2 * ValidN]
```

PyPTO can restore the public `[..., ceil(M/64), N, 2]` shape with a zero-copy
reshape. This flag changes only the exponent output; quantized
data, max, and reciprocal scaling retain their existing layouts.

Tile rows and valid rows must be 64-aligned. DN tiling must also start each tile
at a 64-row-aligned source offset so group pairs are not split between tiles.
Tile and valid columns have no additional DN-interleave alignment constraint.
These requirements apply only when `interleave=true`.

`TMOV<0>(DN->ZZ)` continues to consume the original non-interleaved `M_hat x N`
layout. Callers requesting `interleave=true` must not pass that exponent tile to
the existing DN->ZZ transform without first deinterleaving it.

## Cube Consumption Contract

Verified from A5 sim logs (`LOAD_2Dv2` + `LOAD_MX_2Dv2` + `MMAD_MX`):

```
FP8 data   → L0A/L0B  as NZ fractal   (LOAD_2Dv2  Dtype:B8)
E8M0 scale → L0AMX/L0BMX as ZZ fractal (LOAD_MX_2Dv2 Dtype:B16)
MMAD_MX pairs them by fractal byte position.
```

The cube always wants data in NZ and scale in ZZ, regardless of the quantization group
axis. The only difference for DN-quantized operands is the exponent tile shape
(`M̂×N` vs `M×Γ`) and the transform applied (`DN→ZZ` vs `ND→ZZ`).

## DN→ZZ Transformation

### Mathematical Proof

For DN exponent tile `E_DN[hat_r][c]` of shape `M̂×N` (RowMajor, flat `hat_r·N + c`):

**Theorem (DN→ZZ = transpose ⊕ ND→ZZ):**

$$E_{ZZ}[c_b, p, q, \delta] = E_{DN}^T[16c_b + q][2p + \delta] = E_{DN}[2p + \delta][16c_b + q]$$

with `c_b ∈ [0, N/16)`, `p ∈ [0, M̂/2)`, `q ∈ [0,16)`, `δ ∈ {0,1}`.

**Corollary (direct source index):**

$$\text{src\_idx}(c_b, p, q, \delta) = (2p + \delta) \cdot N + 16c_b + q$$

**Corollary (no gather needed):** For fixed `(c_b, p)`, the 32 bytes of the ZZ box are
sourced from two contiguous 16-byte runs: `E_DN[2p][16c_b:16c_b+16]` and
`E_DN[2p+1][16c_b:16c_b+16]`. Zipping them via `vintlv` yields the `qδ`-interleaved
order the ZZ fractal requires. Hence DN→ZZ is cheaper than ND→ZZ (contiguous loads, no
`vgather2`/`BLK`/`E2B`).

### Alignment Constraints

- `N mod 16 = 0` (always satisfied since `N mod 32 = 0`).
- `M̂ mod 2 = 0`, i.e. **`M mod 64 = 0`** (for δ-pairing). Stricter than ND→ZZ's `M mod 16 = 0`.
- `M = 32` (`M̂ = 1`): degenerate identity (no pairs).

### Relationship to vshls+vor

The FA fused softmax macro's `vshls+vor` byte-pack is, *at `M̂=4, N=64` only*,
mathematically identical to the transpose step of this recipe. It cannot generalize
(requires `M̂≤4` to fit a B32 word, and `N≤64` for single-VL). `TMovDnTo2Zz` is the
general replacement.

### Implementation notes

`TMovDnTo2Zz` uses `vlds + vintlv + vsstb` (block-strided scatter, `blockStride = numPairs`)
with `CreatePredicate` auto-decrement for the tail — no scalar computation, no branching, no
static predicates. The `vsstb` **5-arg POST_UPDATE** form is required; the 4-arg form
interprets `offset` as a source-register offset, not the stride config. See
`include/pto/npu/a5/TMov.hpp` (`GenerateB8IndicesDN2ZZToUB`).

## TMOV Interface

### DN→ZZ (new)

```cpp
template <int grp_axis, typename DstTileData, typename SrcTileData, typename TmpTileData, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData &dst, SrcTileData &src, TmpTileData &tmp, WaitEvents &... events);
```

`TMOV<0>(zzTile, e8DnTile, tmpTile)` selects `TMovDnTo2Zz`. The stock
`TMOV(zzTile, e8Tile, tmpTile)` (without `<grp_axis>`) remains ND→ZZ (`grp_axis` defaults to 1).

### ND→NZ (data, unchanged)

```cpp
TMOV(fp8NZTile, fp8Tile);   // stock 2-arg ND→NZ; correct for DN data (RowMajor, identical addresses)
```

## Pipeline (full DN flow)

```
src[M×N] (fp32)
  ──TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>──▶ fp8[M×N] + e8[M̂×N] (DN exponent)
  ──TMOV(ND→NZ)──────────────────────────▶ fp8NZ
  ──TMOV<0>(DN→ZZ)───────────────────────▶ e8ZZ
  ──feed to cube MMAD_MX──────────────────▶ C[M×N]
```

## Ascend 950PR (A5) Algorithmic Techniques

The A5 DN path optimizes all three quantization stages for the 2-EXU vector pipeline while preserving the exact RowMajor data and `M̂ × N` (or interleaved) exponent contracts:

- **Stage 1 (4-accumulator peeled axis-0 abs-max):** Reduces 32-row groups strictly vertically using four independent vector accumulators (`vmax` on dual-issuable ADD units, zero SLIDE instructions). Iteration 0 initializes the four accumulators directly from the first four rows (peeled initialization), and the remaining 7 iterations run in a zero-start `RV_VLOOPv2` hardware loop.
- **Stage 2 (batched exponent and scale extraction):** Runs the vectorized OCP/NV bit-manipulation extractors across full column VLs using hoisted static predicates, handling the optional `interleave=true` pair layout directly during store.
- **Stage 3 (paired stores & alignment-aware FP4 emission):**
  - **FP32→MXFP8:** Pairs consecutive full column VLs (128 floats) with `DINTLV_B32` + `PART_P0`/`PART_P1` + `vor` + a single `PK_B32` store (128 B/store), avoiding the `PK4_B32` store bottleneck.
  - **BF16→MXFP4 (128-column tiles):** Pairs two consecutive rows with `DINTLV_B32`, splits the group's BF16 scale once per 32-row group via `vdintlv`, and writes 128 packed bytes per `PK_B32` store.
  - **FP16→MXFP4:** Widens the group's BF16 scale to FP32 once per 32-row group and uses exact ALU Round-to-Odd FP32→BF16 + native hardware `bf16 → f4e2m1x2` conversion. When `(StaticCols / 2) mod 32 = 16`, even rows remain 32 B aligned and emit direct `PK4_B32` stores while only odd rows use byte-compacted unaligned streaming stores (`vselr` + `vstus`/`vstas`), cutting unaligned store overhead in half.

## Examples

```cpp
// DN quantize (groups on axis 0)
TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>(fp8Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);
// Data ND→NZ (stock)
TMOV(fp8NZTile, fp8Tile);
// Exponent DN→ZZ (new)
TMOV<0>(e8ZzTile, e8DnTile, tmpTile);
```

See `tests/npu/a5/src/st/testcase/tquant_dn/` for a complete ST example (Stages 1–3).

## Appendix: A5 DN Implementation Details

### A.1 4-Accumulator Vertical Abs-Max Reduction

Each axis-0 group spans 32 consecutive rows along the same column VL. Stage 1 processes 4 rows per step into 4 independent vector accumulators (`vmax0..vmax3`) so sign-bit clear (`vabs` for FP32, `vand(..., 0x7FFF)` for 16-bit floats) and `vmax` dual-issue on both ADD units with no cross-lane dependency:

```text
  step 0 (peeled): rows 0, 1, 2, 3  ──abs──► init vmax0, vmax1, vmax2, vmax3
  steps 1..7     : rows 4k..4k+3    ──abs──► vmax0..3 = vmax(vmax0..3, abs0..3)
  tree merge     : vmax(vmax(vmax0, vmax1), vmax(vmax2, vmax3)) ──► max[grp, colVL]
```

Full 32-row groups run with compile-time constant inner bounds, and any unaligned trailing group (`validRows mod 32 != 0`) executes in a dedicated tail pass with zero branches inside the group loops.

### A.2 Paired-Column FP32→MXFP8 and Paired-Row BF16→MXFP4

- **FP32→MXFP8 (`DINTLV_B32 + PK_B32`):** Pairs two adjacent column VLs (128 FP32 elements) per row, converting even/odd lanes into `PART_P0`/`PART_P1`, merging via `vor`, and writing 128 contiguous FP8 bytes in a single `PK_B32` store.
- **BF16→MXFP4 (128-column tiles):** Pairs consecutive rows `2p` and `2p+1` within the same 32-row group so both rows share the same scale vector (deinterleaved once per 32-row group via `vdintlv`), writing 128 packed FP4 bytes per `PK_B32` store.

### A.3 Alignment-Aware Even/Odd Row Stores for FP16→MXFP4

When `(StaticCols / 2) mod 32 == 16` (for example `StaticCols = 480`, packed row stride = `240 B = 16 mod 32`), consecutive packed output rows alternate between 32 B-aligned and 16 B-aligned addresses:

```text
  row 2p   (offset  0 mod 32): vcvt(PART_P0) ──► direct vsts(..., PK4_B32)    [fast path]
  row 2p+1 (offset 16 mod 32): vcvt(PART_P0) ──► vselr compact ──► vstus+vstas [unaligned safe]
```

Processing rows in `(even, odd)` pairs allows half of all rows to bypass `vselr` and unaligned streaming stores with zero runtime branch checks.

### A.4 Interleaved E8M0 Output (`interleave=true`)

When `interleave=true`, two consecutive 32-row groups (`g0 = 2p`, `g1 = 2p+1`) are combined directly during Stage 2 (B16) or in a compact post-pass (FP32) into the `[groupPair, col, groupInPair]` byte order expected by Cube `MMAD_MX`:

```text
  group 2p   E8M0: [e0(c0), e0(c1), e0(c2), ...]
  group 2p+1 E8M0: [e1(c0), e1(c1), e1(c2), ...]
                      │
              vshls(e1, 8) + vor(e0, e1) ──► NORM_B16 / PK_B32
                      ▼
  exp[p] bytes   : [e0(c0), e1(c0), e0(c1), e1(c1), e0(c2), e1(c2), ...]
```
