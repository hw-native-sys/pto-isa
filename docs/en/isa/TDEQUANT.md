# TDEQUANT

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

![TDEQUANT tile operation](../../figures/isa/TDEQUANT.svg)

## Introduction

`TDEQUANT` supports two dequantization families:

- **Affine integer dequantization (A2/A3/A5):** Dequantize a quantized integer tile (`S8` / `S16`) into `FP32` using per-row FP32 `scale` and `offset`:

  $$ \mathrm{dst}_{i,j} = (\mathrm{src}_{i,j} - \mathrm{offset}_{i}) \cdot \mathrm{scale}_{i} $$

- **Microscaling (MX / NV) block dequantization (Ascend 950PR / A5 and CPU sim):** Dequantize `MXFP8` (`e4m3fn`) or packed `MXFP4_E2M1` (`uint8_t` or `float4_e2m1x2_t`) into `FP32` or `BF16` using per-32-element `E8M0` shared exponents (group size $G = 32$ along the last dimension):

  $$ \mathrm{dst}_{r,c} = \mathrm{decode}(\mathrm{src}_{r,c}) \cdot \mathrm{scale}_{\mathrm{E8M0}}(e_{r,\lfloor c/32 \rfloor}) $$

## Math Interpretation

### Affine Integer Dequantization

Conceptually, for each element `(i, j)` in the valid region:

$$ \mathrm{dst}_{i,j} = \bigl(\mathrm{src}_{i,j} - \mathrm{offset}_{i}\bigr) \cdot \mathrm{scale}_{i} $$

- `src`: the quantized integer code (`S8` or `S16`).
- `scale`, `offset`: per-row FP32 dequantization parameters (parameter group selected by row index `i`, broadcast along the column axis to the entire row); `scale` valid-column count is `paraCols = max(1, scale.GetValidCol())` with parameter column index `paraCol = min(j, paraCols - 1)` used only to clamp the read column within the parameter tile when it has multiple columns (typical usage is one scalar per row, `paraCols = 1`); the parameter group itself is determined by row `i`.
- Inverse of `TQUANT` integer affine quantization: `TQUANT` has $q = \mathrm{round}(x / \mathrm{scale}) + \mathrm{offset}$, hence $x = (q - \mathrm{offset}) \cdot \mathrm{scale}$.

### Microscaling (MX / NV) Dequantization

For each group $g = (r, \lfloor c / 32 \rfloor)$ with 8-bit `E8M0` exponent byte $e_g \in [0, 255]$, scale decoding follows OCP MX v1.0 (compatible with both OCP MX and NV E8M0):

| `E8M0` byte $e_g$ | Decoded scale value | FP32 bits | BF16 bits |
|-------------------|---------------------|-----------|-----------|
| `0x00` | $2^{-127}$ (smallest subnormal scale) | `0x00400000` | `0x0040` |
| `0x01`..`0xFE` | $2^{e_g - 127}$ | `(e_g << 23)` | `(e_g << 7)` |
| `0xFF` | `qNaN` sentinel | `0x7FC00000` | `0x7FC0` |

- `MXFP8` decodes IEEE/OCP `float8_e4m3fn` codes (`0x7F`/`0xFF` are `NaN`), multiplies by the FP32 group scale, and outputs `FP32` or RNE-rounded `BF16`.
- `MXFP4_E2M1` unpacks 2 codes per byte (low nibble = even column, high nibble = odd column) into exact `BF16` E2M1 values, multiplies by the `BF16` group scale (exact for all powers of 2), and outputs `BF16` or widened `FP32`.

> Unless otherwise specified, semantics are defined over the valid region and target-dependent behavior is marked as implementation-defined. `scale` and `offset` are ISA-visible tile operands; `scratch` in the MX overloads is caller-provided UB scratch memory.

## C++ Intrinsics

Declared in `include/pto/common/pto_instr.hpp`.

### Affine Integer Dequantization (`S8` / `S16` → `FP32`)

```cpp
template <typename TileDataDst, typename TileDataSrc, typename TileDataPara, typename... WaitEvents>
PTO_INST RecordEvent TDEQUANT(TileDataDst &dst, TileDataSrc &src, TileDataPara &scale, TileDataPara &offset,
                              WaitEvents &...events);
```

| Parameter | Direction | Meaning |
|-----------|-----------|---------|
| `dst` | output | Dequantized result tile, `FP32`, row-major |
| `src` | input | Quantized source tile, `S8` or `S16`, row-major, same valid shape as `dst` |
| `scale` | input | Per-row inverse scale, `FP32`, broadcast across columns |
| `offset` | input | Per-row zero-point, `FP32`, broadcast across columns |
| `events...` | input | Wait events (`WaitEvents`); an implicit event synchronization precedes the op |

`scale` and `offset` must share a type (`TileDataPara`) whose dtype matches `dst` (all `FP32`).

### Microscaling Dequantization (`MXFP8` / `MXFP4_E2M1`, A5 & CPU sim)

```cpp
template <auto quant_type, typename TileDataDst, typename TileDataSrc, typename TileDataExp,
          typename TileDataScratch, typename... WaitEvents>
PTO_INST RecordEvent TDEQUANT(TileDataDst &dst, TileDataSrc &src, TileDataExp &exp, TileDataScratch &scratch,
                              WaitEvents &...events);
```

| Parameter | Direction | Meaning |
|-----------|-----------|---------|
| `quant_type` | template | `QuantType::MXFP8` or `QuantType::MXFP4_E2M1` |
| `dst` | output | Dequantized `FP32` or `BF16` RowMajor tile of valid shape $M \times N$ |
| `src` | input | For `MXFP8`: `uint8_t` / `int8_t` ($M \times N$). For `MXFP4_E2M1`: `float4_e2m1x2_t` (logical $M \times N$, physical row stride $N/2$ B) or packed `uint8_t` ($M \times \lceil N/2 \rceil$) |
| `exp` | input | `uint8_t` E8M0 shared exponents: flat 1D `[1, G_total]` or 2D `[M, expColStride]` with valid shape `[M, ceil(N/32)]` |
| `scratch` | scratch | Caller-provided 32 B-aligned UB scratch tile meeting the minimum byte capacity below |
| `events...` | input | Wait events (`WaitEvents`) |

## Tile Sizes, Scratch Budget & Data Types

### Affine Integer (`S8` / `S16` → `FP32`)

For a source/destination valid tile shape of $M \times N$:

| Tile | dtype | Valid shape | Layout | Notes |
|------|-------|-------------|--------|-------|
| `dst` | `float32_t` | $M \times N$ | RowMajor | Dequantized result |
| `src` | `int8_t` or `int16_t` | $M \times N$ | RowMajor | Quantized integer code; dtype selects the unpack path |
| `scale` | `float32_t` | $M \times 1$ (per row) | ColMajor / row broadcast | Broadcast across columns (`BRC_B32`) |
| `offset` | `float32_t` | $M \times 1$ (per row) | ColMajor / row broadcast | Broadcast across columns (`BRC_B32`) |

> `scale`/`offset` valid rows must equal `dst` valid rows; typical usage is one scalar per row (shape $M \times 1$).

### Microscaling (`MXFP8` / `MXFP4_E2M1`, A5 UB = 256 KB)

Let $G_{\text{row}} = \lceil N / 32 \rceil$ and $G_{\text{total}} = M \cdot G_{\text{row}}$. The minimum required `scratch` capacity (enforced at compile time via `PTO_STATIC_ASSERT` for static valid tiles and at runtime via `PTO_ASSERT`) is:

| Mode | `src` dtype | `dst` dtype | Minimum `scratch` capacity | `src` physical row bytes |
|------|-------------|-------------|----------------------------|--------------------------|
| `MXFP8` → `FP32` | `uint8_t` / `int8_t` | `float` | `8 * G_total` B (2× FP32 scales) | `TileDataSrc::Cols` |
| `MXFP8` → `BF16` | `uint8_t` / `int8_t` | `bfloat16_t` | `8 * G_total` B (2× FP32 scales) | `TileDataSrc::Cols` |
| `MXFP4_E2M1` → `BF16` | `uint8_t` or `float4_e2m1x2_t` | `bfloat16_t` | `2 * G_total` B (1× BF16 scales) | `Cols / kPackedElementsPerByte` |
| `MXFP4_E2M1` → `FP32` | `uint8_t` or `float4_e2m1x2_t` | `float` | `4 * G_total` B (2× BF16 scales) | `Cols / kPackedElementsPerByte` |

- All tile allocations (`src`, `exp`, `scratch`, `dst`) must fit within the 256 KB Unified Buffer on Ascend 950PR (A5) and start on 32 B-aligned offsets.
- When `exp` is a 2D strided tile (`expColStride > G_row`), `TDEQUANT` compacts the exponents into an aligned sub-region of `scratch` automatically without needing a second scratch buffer.

## Supported Input Dtypes

| Path | Source dtype | Destination dtype | Parameter / scale dtype | Notes |
|------|--------------|-------------------|-------------------------|-------|
| Affine integer | `S8` (`int8_t`) | `FP32` | `FP32` (`scale`, `offset`) | A2/A3/A5; no `scratch` needed |
| Affine integer | `S16` (`int16_t`) | `FP32` | `FP32` (`scale`, `offset`) | A2/A3/A5; no `scratch` needed |
| `MXFP8` *(A5 & CPU)* | `uint8_t` / `int8_t` | `FP32` / `BF16` | `uint8_t` (`E8M0`) + `scratch` | Single-VF fused scale decode + dequant |
| `MXFP4_E2M1` *(A5 & CPU)* | `uint8_t` / `float4_e2m1x2_t` | `BF16` / `FP32` | `uint8_t` (`E8M0`) + `scratch` | 2 packed E2M1 codes per byte |

## Algorithmic Techniques (Ascend 950PR / A5)

All `TDEQUANT` paths run inside a single `__VEC_SCOPE__` on `PIPE_V` with no `POST_UPDATE` inside regular load/store inner loops (preserving compiler fusion eligibility):

- **Affine integer (`S8` / `S16` → `FP32`):**
  - Hoists `PAT_ALL` and the single dynamic column-tail predicate once outside the row loop, eliminating per-iteration `PLT` instructions.
  - For single-VL rows (`validCols <= 64`), flattens the row loop into a 2-row unrolled `RV_VLOOPv2` loop (eliminating 1-trip inner loops and saturating dual-issue EXU0/EXU1).
  - For wider rows (`validCols >= 128`), processes 128-element chunks via `UNPK_B8` + `PART_P0`/`PART_P2` (`S8`) or full-VL `NORM` + `PART_EVEN`/`PART_ODD` (`S16`) followed by an `INTLV_B32` store, halving load count relative to 64-element unpacking.
- **MXFP8 → FP32 / BF16:**
  - Decodes 64 E8M0 bytes per iteration via `UNPK4_B8` + bit shift + OCP `0x00`/`0xFF` fixup and writes 2×-duplicated FP32 scales in one `INTLV_B32` LSU store (using bounded `vintlv` + predicated `NORM_B32` on partial tails, since hardware `INTLV_B32` ignores predicates).
  - Main data loop uses the `UNPK_B8` intermediate working layout (`128 B` zero-extended to 16-bit lanes, halving 1/cyc special-mode loads) + `PART_P0`/`PART_P2` even/odd widening + `E2B_B32` scale broadcast, finishing with `INTLV_B32` stores (`FP32`) or `PART_EVEN`/`PART_ODD` + `vor` + `NORM_B16` (`BF16`).
- **MXFP4_E2M1 → BF16 / FP32:**
  - Decodes 128 E8M0 bytes per iteration via `US_B8` into compact (`BF16` out) or 2×-duplicated (`FP32` out) BF16 scales.
  - **BF16 output:** Uses `UNPK_B8` (256 FP4 values per load) + `PART_P0`/`PART_P2` pair streams + `E2B_B16` + `INTLV_B32` store.
  - **FP32 output:** Uses a 2×-unrolled `UNPK4_B8` + `E2B_B16` + `PART_EVEN`/`PART_ODD` + `INTLV_B32` main loop (10 live VREGs, avoiding register-pressure stalls from 4× unrolling).
  - **Unaligned FP4 tails & 2D strided rows:** Odd-group FP4 byte offsets (`16 mod 32`) are loaded via 32 B-aligned `NORM` reads (`byteOff & ~31`) plus `vselr` gather, guaranteeing zero vector misalignment traps, and partial tails store through bounded predicated `NORM` writes.
  - **2D strided E8M0 compaction:** Flattens strided 2D E8M0 rows into a 32 B-aligned scratch offset using a zero-start `RV_VLOOPv2` loop before decoding.

## Encoding

TDEQUANT (affine integer) is a TEPL (Tile Elementwise Pipeline) complex-transform instruction:

| Field | Value |
|-------|-------|
| Mode | 3 (complex transform) |
| Function | 11 |
| TileOp | `0x6B` |
| Operands (`B.IOT`) | `dst, src, scale, offset` |

## Constraints

| Constraint | Applies to | Reason |
|------------|------------|--------|
| `dst` and `src` must be RowMajor | all targets | per-row / per-group sequential layout |
| `dst` and `src` share logical valid shape ($M \times N$) | affine & typed MX | one-to-one element mapping (`uint8_t` packed FP4 uses `M × ceil(N/2)`) |
| `scale` and `offset` valid rows == `dst` valid rows | affine integer | one parameter group per row |
| `dst`/`scale`/`offset` dtypes must match and be `FP32` | affine integer | affine dequantization output precision |
| `scratch` size >= `8 * G_total` B (MXFP8), `4 * G_total` B (MXFP4→FP32), `2 * G_total` B (MXFP4→BF16) | MX (A5 & CPU) | prevents UB overwrite past scratch; checked by static/runtime assert |
| `validCols` even for packed FP4 | MXFP4_E2M1 | 2 FP4 values packed per byte |

## Examples

```cpp
// Affine integer dequantization (int8/int16 -> FP32)
TDEQUANT(dstTile, srcTile, scaleTile, offsetTile);

// MXFP8 dequantization (uint8 E4M3 + uint8 E8M0 -> FP32 or BF16)
TDEQUANT<pto::QuantType::MXFP8>(dstTile, srcFp8Tile, expTile, scratchTile);

// MXFP4 E2M1 dequantization (uint8 or float4_e2m1x2_t + uint8 E8M0 -> BF16 or FP32)
TDEQUANT<pto::QuantType::MXFP4_E2M1>(dstTile, srcFp4Tile, expTile, scratchTile);
```

See `tests/npu/a5/src/st/testcase/tdequant/` (A5), `tests/npu/a2a3/src/st/testcase/tdequant/` (A2/A3), and `tests/cpu/st/testcase/tdequant/` (CPU reference) for complete ST examples.

## Appendix: A5 Dequantization Implementation Details

### A.1 Branchless E8M0 Decode (`0x00` and `0xFF` Handling)

Every E8M0 byte `e` represents `2^(e - 127)` (`0x00 -> 2^-127` subnormal, `0xFF -> NaN`). Rather than branching per group, A5 decodes 64 (FP32) or 128 (BF16) exponents per vector iteration:

```text
  E8M0 byte e (0..255)
    ├── BF16 path: w = (e << 7) & 0x7FFF     # clears bit 15 (0x00 -> 0x0000, 0xFF -> 0x7F80)
    │              if (w - 0x0080) >= 0x7F00: w |= 0x0040   # 0x00 -> 0x0040 (2^-127), 0xFF -> 0x7FC0 (NaN)
    └── FP32 path: w = (e << 23)
                   if (w - 0x00800000) >= 0x7F000000: w |= 0x00400000  # 0x00 -> 2^-127, 0xFF -> NaN
```

### A.2 2D Exponent Gathering and Scratch Memory Layout

When `exp` has a 2D row stride (`ExpCols > groupsPerRow`), rows are first compacted into a **32 B-aligned** tail offset inside `scratch` before flat decoding so the decoded scale table never overwrites unread E8M0 bytes:

```text
  scratch buffer (total >= K * G bytes; K = 8 for MXFP8, 4 for MXFP4->FP32, 2 for MXFP4->BF16):
  +----------------------------------------------------+----------------------+
  | Decoded scales written forward (0 .. K*G - 1)      | Compact E8M0 (G B)   |
  |   MXFP8: doubled FP32 (8 B/grp, INTLV_B32)         | placed at 32B-aligned|
  |   MXFP4->FP32: doubled BF16 (4 B/grp, INTLV_B16)   | offset inside tail   |
  |   MXFP4->BF16: compact BF16 (2 B/grp, NORM_B16)    | (read before write)  |
  +----------------------------------------------------+----------------------+
```

Because `INTLV_B32` / `INTLV_B16` writes 2 copies per group (enabling `E2B_B32` / `E2B_B16` expansion in Stage 2 without SLIDE), `scratch` must provide the full `K * G` bytes so the expanded scale write never overruns the buffer.

### A.3 32 B-Aligned MXFP4 Tail Loading

Each MXFP4 group occupies 16 packed bytes (`32` elements), so odd group indices sit at `16 mod 32` — which would fault `UNPK4_B8` (requires 32 B alignment). In the MXFP4→FP32 tail pass, odd-group loads round the base pointer down by 16 B to the preceding 32 B boundary and extract the upper half (`PART_ODD` / shifted lane window), ensuring zero misaligned vector loads.

### A.4 Legacy Affine (`S8` / `S16 → FP32`) Vectorization

- **`validCols <= 64` (1 VL/row):** Hoists row predicates once and unrolls 2 contiguous rows per iteration (for flat layouts) so two independent `vlds -> vcvt -> vadd -> vmul -> vsts` streams saturate both EXUs.
- **`validCols >= 128`:** Loads 128 elements per step (`UNPK_B8` for `S8`, `NORM` for `S16`), splits even/odd halves to two FP32 VLs, applies hoisted per-row offset and scale, and writes 512 B per store via `INTLV_B32`.
