# TQUANT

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

![TQUANT tile operation](../../figures/isa/TQUANT.svg)

## Introduction

Quantize a higher-precision tile (`FP32` / `BF16` / `FP16`) into a lower-precision format, producing the quantized data tile plus auxiliary per-group exponent / max / scaling tiles. The destination format, scale algorithm, and group axis are compile-time template parameters.

| Destination family | Formats | Grouping | Scale algorithm |
|--------------------|---------|----------|-----------------|
| **Microscaling (MX)** | MXFP8 (e4m3), MXFP4 (e2m1) | 32 elements per shared-exponent group | OCP, NV |
| **Integer** | INT8 (symmetric / asymmetric) | per-tile scale (+ optional offset) | affine |

## Quantization Process

### MX formats (3 stages, group size G = 32)

For a tile $x \in \mathbb{R}^{M \times N}$ grouped along axis `grp_axis` (ND: axis-1/columns, DN: axis-0/rows):

| Stage | Operation | Output |
|-------|-----------|--------|
| **1. Group max** | $m_g = \max_{i \in g} \|x_i\|$ | `max` (scratch, FP) |
| **2. Exponent + scale** | $s_g = \mathrm{biasedExp}(m_g) - e_{\max}$; $\alpha_g = 2^{254 - s_g}$ | `exp` (E8M0, 1 B/group), `scaling` (scratch, FP) |
| **3. Scale + cast** | $q_i = \mathrm{clip}_{[-V_{\max},V_{\max}]}(x_i \cdot \alpha_g) \to$ dest format | `dst` (FP8 / packed FP4) |

- $e_{\max}$ = max destination exponent (8 for e4m3, 1 for e2m1).
- $V_{\max}$ = destination MAX_NORM (448 for e4m3, 6 for e2m1).
- Stages 1–2 use exact IEEE-754 bit manipulation (no FP `log`/`floor`); stage 3 uses hardware cast with stochastic rounding (`SPR.CTRL[50]=1`).
- **ND** ("normal direction", `grp_axis=1`): groups of 32 consecutive **columns** — the default/standard grouping. **DN** (`grp_axis=0`): groups of 32 consecutive **rows** — a transposed-style grouping along axis-0; exponent tile shape `M̂×N`, `M̂ = M/32`.
- **A6R2**: when the producer pushes the source tile through `TPUSH` with `FixpipeParams<..., MaxTrack<abs_en=true, groupmax_en=true, ..., group_num=32>>`, the FIXP unit already computes stage 1 (abs + group max on the fixpipe-converted stream). The A6R2 MaxTrack `TQUANT` overload below then runs **stages 2–3 only**, consuming the popped `gMaxTile` as the stage-1 result.

### Integer INT8 (affine, 5-stage cast)

- **INT8_SYM:** $q_i = \mathrm{clip}(\mathrm{round}(x_i \cdot \mathrm{scale}), -128, 127)$.
- **INT8_ASYM:** $q_i = \mathrm{clip}(\mathrm{round}(x_i \cdot \mathrm{scale}) + \mathrm{offset}, 0, 255)$.

No group structure; `scale` is a per-tile FP32 multiplier (normally the reciprocal of the quantization step), and asymmetric `offset` is a per-tile FP32 scalar/vector. To avoid double-rounding on A2/A3, the cast chain is `FP32 → S32 → FP16 → INT8`; A5 uses native broadcast + cast (no `tmp`). Input must be **FP32**. On A2/A3 every intermediate — the scale/offset broadcast, the scaled FP32 block and the cast chain — lives in `tmp`; `src` is never written, so the caller is free to reuse it (see the INT8 `tmp` budget below).

For example, with `x = 2` and `scale = 0.5`, the symmetric result before clipping is `round(2 * 0.5) = 1`; `scale` is not a divisor.

## C++ Intrinsics

Declared in `include/pto/common/pto_instr.hpp`.

### MX — grouped (`grp_axis` + `MxQuantAlg`) — recommended

```cpp
template <int grp_axis, auto mx_alg, typename TileDataOut, typename TileDataSrc,
          typename TileDataExp, typename TileDataMax, typename TileDataScaling, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &...events);
```

| Template param | Values | Meaning |
|----------------|--------|---------|
| `grp_axis` | `0` = DN (axis-0 groups), `1` = ND (axis-1 groups) | Quantization group axis |
| `mx_alg` | `MxQuantAlg::OcpMxFp8E4M3`, `NvMxFp8E4M3`, `OcpMxFp4E2M1`, `NvMxFp4E2M1` | Format + scale algorithm |

### A6R2 MX — group max from the FIXP (`MxMaxSource::FixpGMax`)

```cpp
template <int grp_axis, auto mx_alg, MxMaxSource maxSrc, typename TileDataOut, typename TileDataSrc,
          typename TileDataExp, typename TileDataMax, typename TileDataScaling, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &...events);
```

Available only when `PTO_NPU_ARCH_A6R2` is defined. `maxSrc = MxMaxSource::FixpGMax` selects the MaxTrack path: `max` is the **popped `gMaxTile`** from `TPOP(pipe, vecTile, gMaxTile)` (an input, not scratch), so stage 1 is skipped and only stages 2–3 run. The third explicit template argument is a scoped-enum value, so it never captures the `bool interleave` or type parameters of the other overloads — existing call sites are unaffected. Implementation lives in `include/pto/npu/a6r2/TQuant.hpp`.

Contract:

- `mx_alg` ∈ {`OcpMxFp8E4M3`, `NvMxFp8E4M3`} (MXFP8 only), `grp_axis == 1` (ND), `src` RowMajor — the NZ2ND pop tile.
- `max` (gMax) dtype == `src` dtype (`float` / `half` / `bfloat16_t` — the fixpipe consumer dtype), Rows == src Rows, storage `Cols == MaxTrackGMaxStorageCols<T>(srcCols / 32)` (the 32-B-padded FIXP gMax row; group size 32 pinned), valid shape `[srcValidRow, srcValidCol / 32]`.
- `exp` uint8; 2D `[srcRows, stride]` or flat `[1, srcRows * stride]` with `stride >= srcCols / 32` and `stride % 32 == 0` — stage 2 stores each row's exponents with one 32-B-aligned packed VST, so a packed `srcCols / 32` stride is rejected. Stride lanes past `srcCols / 32` are never written (zero-init them to store/check padded rows).
- `scaling` scratch; same shape rule with `stride * sizeof(T) % 32 == 0`. Stride lanes past `srcCols / 32` are never read by stage 3.
- `dst` RowMajor with `RowStride == srcCols` (or 1-row flat); `srcCols` a multiple of 32.

End-to-end reference: `tests/npu/a6r2/src/st/testcase/tquant_gmax` (BF16 matmul → `TPUSH` MaxTrack g32 → `TPOP` → `TQUANT<1, OcpMxFp8E4M3, FixpGMax>` → stores of fp8 / exp / vec / padded gMax, bit-exact against the numpy golden).

### MX — ND legacy (`QuantType` + `QuantScaleAlg`)

```cpp
template <auto quant_type, typename ...Tiles, auto scale_alg = QuantScaleAlg::OCP, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &...events);

// with explicit ZZ exponent store-mode
template <auto quant_type, auto store_mode, typename ...Tiles, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, TileDataExp *exp_zz, WaitEvents &...events);
```

| `quant_type` | Format | `scale_alg` |
|--------------|--------|-------------|
| `QuantType::MXFP8` | e4m3 + E8M0 | OCP / NV |
| `QuantType::MXFP4_E2M1` | e2m1 + E8M0 | OCP / NV |

### Integer INT8

```cpp
// symmetric
template <auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataPara &scale,
                            TileDataPara *offset = nullptr, WaitEvents &...events);
// with explicit scratch (A2/A3)
template <auto quant_type, typename ...Tiles, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataPara &scale, TileDataTmp &tmp,
                            TileDataPara *offset = nullptr, WaitEvents &...events);
```

| `quant_type` | `offset` | `dst` dtype | Mode |
|--------------|----------|-----------|------|
| `QuantType::INT8_SYM` | `nullptr` | `int8_t` | symmetric ($q = \mathrm{round}(x/\mathrm{scale})$) |
| `QuantType::INT8_ASYM` | provided | `uint8_t` | asymmetric ($q = \mathrm{round}(x/\mathrm{scale}) + \mathrm{offset}$) |

> The `tmp`-aware overload (`dst, src, scale, tmp, offset`) exists for A2/A3 interface parity. On A5 `tmp` is unused; on A2/A3 it must satisfy the INT8 scratch budget below (`src`/`scale`/`offset` are not written).

## Tile Sizes & Data Types

For an input tile of shape $M \times N$ elements (dtype $T \in \{\mathrm{FP32}, \mathrm{BF16}, \mathrm{FP16}\}$), group size $G = 32$:

### MXFP8 (e4m3)

| Tile | dtype | Shape (ND) | Shape (DN) | Bytes |
|------|-------|------------|------------|-------|
| `src` | $T$ | $M \times N$ | $M \times N$ | $M \cdot N \cdot \mathrm{sizeof}(T)$ |
| `dst` | `int8_t` (e4m3 alias) | $M \times N$ | $M \times N$ | $M \cdot N$ |
| `exp` | `uint8_t` (E8M0) | $M \times N/32$ | $M/32 \times N$ | $M \cdot N / 32$ |
| `max` (scratch) | $T$ | $M \times N/32$ | $M/32 \times N$ | $M \cdot N / 32 \cdot \mathrm{sizeof}(T)$ |
| `scaling` (scratch) | $T$ | $M \times N/32$ | $M/32 \times N$ | $M \cdot N / 32 \cdot \mathrm{sizeof}(T)$ |

### MXFP4 (e2m1)

Same as MXFP8 except:
| Tile | dtype | Bytes |
|------|-------|-------|
| `dst` | `float4_e2m1x2_t` (2 e2m1 codes packed per byte) | $M \cdot N / 2$ |

> **Input restriction:** MXFP4 accepts **FP16/BF16 only** (not FP32).

### INT8

| Tile | dtype | Shape | Bytes |
|------|-------|-------|-------|
| `src` | `float32_t` | $M \times N$ | $M \cdot N \cdot 4$ |
| `dst` (SYM) | `int8_t` | $M \times N$ | $M \cdot N$ |
| `dst` (ASYM) | `uint8_t` | $M \times N$ | $M \cdot N$ |
| `scale` | FP32 scalar/vector | per-tile | — |
| `offset` (ASYM) | FP32 scalar/vector | per-tile | — |
| `tmp` (A2/A3 only) | FP32 | flat region | $4\,\mathit{tmpFloats}(M,N)$ (below) |

> **`tmp` tile (A2/A3 only):** `src` is not written (the ST suite verifies it bitwise after every call, including the UB tile contents), so the caller is free to reuse the input; all intermediates — the scale/offset broadcast, the scaled FP32 block, the S32 cast and the FP16 view — live in `tmp`. With $C = \lceil N/8 \rceil \cdot 8$ (the FP32 tile width):
>
> $$\mathit{tmpFloats}(M,N) \;=\; \max\bigl(\lceil \min(M,256)/8 \rceil\,64,\; M C\bigr) \;+\; M C$$
>
> FP32 elements — any tile shape providing that many contiguous FP32 elements works (auto mode keeps the whole-tile flow and requires $\mathit{tmpFloats} = MC$). A5 accepts the same `tmp` argument for interface parity but **does not use it** (A5 broadcasts scale/offset natively via `vlds BRC_B32`).
>
> **Supported tile sizes (A2/A3 INT8):** with `scale`/`offset` DN vectors padded to $\lceil M/8 \rceil \cdot 8$ rows and `dst` rows padded to 32-byte blocks, the single-core Unified-Buffer budget is
>
> $$4MC \;+\; M \lceil N/32 \rceil 32 \;+\; 64\lceil M/8 \rceil \;+\; 4\,\mathit{tmpFloats}(M,N) \;\le\; 196608\ \mathrm{B}$$
>
> widest per-row-count `N`:
>
> | M | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
> |---|---|---|---|---|----|----|----|-----|-----|
> | max N | 15112 | 7552 | 3776 | 1888 | 936 | 464 | 232 | 112 | 56 |
>
> Wider tiles must be split into multiple calls.

## Constraints

| Constraint | Applies to | Reason |
|------------|------------|--------|
| $M \bmod 16 = 0$ | ND MX (ZZ layout) | 16-row ZZ blocks |
| $M \bmod 32 = 0$ | DN MX | axis-0 group divisibility |
| $M \bmod 64 = 0$ | DN MX + ZZ conversion | δ-pairing ($\hat M / 2$ integer) |
| $N \bmod 32 = 0$ | all MX | group size $G = 32$ |
| $N \bmod 64 = 0$ | ND MX + ZZ conversion | even number of exponent groups |
| $R \cdot C \le 59461$ | MX (UB 256KB) | buffer budget with reuse |
| BF16/FP16: `validCols % 32 != 0` → zero-padded to `StaticCols` | MX B16 path | group alignment |

## Output Layout & Layout Conversion

TQUANT writes **ND** (row-major) output by default. The Cube Unit consumes two fractal layouts, produced by separate `TMOV` instructions:

| Output | Native (TQUANT) | Cube layout | Conversion |
|--------|-----------------|-------------|------------|
| FP8 / FP4 data | ND | NZ (ColMajor+RowMajor fractal) | `TMOV(dstNZ, dst)` (2-arg) |
| E8M0 exponents (ND groups) | ND | ZZ (zigzag, `[16,2]` boxes) | `TMOV(e8Zz, e8, tmp)` (3-arg) |
| E8M0 exponents (DN groups) | DN | ZZ | `TMOV<0>(e8Zz, e8Dn, tmp)` (3-arg, `grp_axis=0`) |

DN data FP8 mantissas share the same physical addresses as ND (the `(r,c)` element is identical), so the 2-arg `TMOV` ND→NZ is correct for DN data unchanged. Only the **exponent** path differs (DN→ZZ via `TMOV<0>`). See `TQUANT_DN.md` for the DN→ZZ transform.

## Supported Input Dtypes

| Format | Accepted input dtypes | Notes |
|--------|----------------------|-------|
| MXFP8 *(A5 only)* | FP32, BF16, FP16 | FP32: in-place FP8 output (4:1). BF16/FP16: source zero-padded to `StaticCols`; upcast to FP32 before cast (no direct b16→e4m3). |
| MXFP4 (e2m1) *(A5 only)* | **FP16, BF16 only** (not FP32) | output `float4_e2m1x2_t` (packed). |
| INT8 (sym/asym) | **FP32 only** | SYM→`int8_t`, ASYM→`uint8_t`. A2/A3 need the INT8 `tmp` budget (inputs read-only). |

> Microscaling (MXFP8/MXFP4) is supported on **A5 only**; A2/A3 support the **INT8** path only (FP32 input).

## Math Interpretation

Unless otherwise specified, semantics are defined over the valid region and target-dependent behavior is marked as implementation-defined.

## Ascend 950PR (A5) Algorithmic Techniques

On Ascend 950PR (256 KB Unified Buffer, 2 EXUs with SLIDE on EXQ0 only), `TQUANT` keeps all three MX stages inside a single fused vector function (`__VEC_SCOPE__`) while maintaining the existing 1x tile contracts:

- **Stage-2 FP16→BF16 abs-max promotion (MXFP8/MXFP4 OCP):** Because `abs(f16→bf16)` is monotonic in raw unsigned FP16 magnitude bits, Stage 1 reduces raw FP16 abs bits via `DINTLV_B16` + `vmax` + `vcgmax` and Stage 2 converts only the reduced group maxima (32× fewer conversions) while preserving `Inf` (`0x7C00 → 0x7F80`) and `NaN` (`> 0x7C00 → 0x7FC0`).
- **Exact Round-to-Odd (RTO) FP16→MXFP4:** Scales in FP32, rounds FP32 pairs to BF16 using a branch-free sticky-bit Round-to-Odd sequence, then executes the native `bf16 → f4e2m1x2` hardware cast (`ROUND_R`) in pair layout (`DINTLV_B32` load + `PK_B32` store). RTO eliminates double rounding without software bit-field mantissa encoding and uses zero SLIDE instructions.
- **Pair-layout BF16→MXFP4 and split-doubled BF16→MXFP8:** BF16→MXFP4 consumes 256-element pair streams directly (`DINTLV_B32` + `E2B_B16` scale broadcast + `PK_B32` store, zero `vintlv`). For contiguous BF16→MXFP8 tiles whose group count is a multiple of 256 (OCP) or 128 (NV) with distinct `max` and `scaling` tiles, Stage 2 writes 2×-duplicated BF16 scales across `scaling` (first half) and the already-consumed `max` scratch (second half) via self-interleaving (`INTLV_B16` for OCP, bit-shift merge for NV), allowing Stage 3 to run a 2-`vor` `PK_B32` pair leaf with zero extra scratch bytes.
- **2D padded tiles (non-contiguous rows & wide exponent rows):**
  - 2D abs-max reduction uses a static all-lanes predicate for all full 256-element windows and a single dynamic tail predicate hoisted once outside the row loop, avoiding per-iteration `PLT` instructions.
  - 2D exponent scatter vectorizes power-of-2 row strides (32/64/128 B) without touching padding bytes, and chunks general rows wider than 256 B into 256 B full-VL transfers plus a predicated tail.
  - When a padded 2D row has a partial final window (group count not divisible by 8), row scales are aligned into scratch once per row (one `VST_VLD` barrier per row) rather than per 8-group window.
- **A5 INT8 SYM/ASYM:** Broadcasts per-row FP32 scale (and offset) via `BRC_B32`, uses hardware FP32→FP16 Round-to-Odd (`ROUND_O`) to avoid double rounding without the FP32→S32→FP32 round-trip, and pairs 128-element chunks via `DINTLV_B32` + `PK_B16` store (with 2-row unrolling for 128-column tiles).

## Examples

```cpp
// MXFP8, DN grouping (axis-0 groups), OCP scale
TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>(fp8Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);

// MXFP8, ND grouping (legacy)
TQUANT<QuantType::MXFP8>(fp8Tile, srcTile, &e8NdTile, &maxTile, &scalingTile);

// MXFP4 E2M1, DN, NV scale
TQUANT<0, MxQuantAlg::NvMxFp4E2M1>(fp4Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);

// INT8 symmetric
TQUANT<QuantType::INT8_SYM>(int8Tile, srcTile, scale);

// Full MXFP8 DN pipeline: quantize + layout convert for cube
TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>(fp8Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);
TMOV(fp8NZTile, fp8Tile);                  // data  ND→NZ
TMOV<0>(e8ZzTile, e8DnTile, tmpTile);      // exp   DN→ZZ
```

See `TQUANT_DN.md` for the DN→ZZ transform details and `tests/npu/a5/src/st/testcase/tquant_dn/` for a complete ST example.

## Appendix: A5 Algorithm and Implementation Details

### A.1 Three-Stage Fused Pipeline and FP16 Stage-2 Promotion

All three MX stages execute inside one fused vector block so `max` and `scaling` remain hot in Unified Buffer:

```text
  src (UB) ──► [Stage 1: AbsReduceMax] ──► max (1 per 32 elems)
                                              │
  exp (UB) ◄── [Stage 2: Exp & Scale ] ◄──────┘  (FP16->BF16 max cast runs here: 32x fewer elems)
                                              │
  dst (UB) ◄── [Stage 3: Quantize    ] ◄──────┴── scaling + src
```

For OCP FP16 inputs, `abs(fp16_to_bf16(x))` is monotonically non-decreasing in the raw 15-bit magnitude of `x`. Stage 1 therefore clears bit 15 via bitwise `vand(..., 0x7FFF)` (preserving FP16/BF16 Inf and NaN bit patterns, which `vabs.f16` would alter), reduces raw magnitudes (`DINTLV_B16` + `vmax` + `vcgmax`), and Stage 2 converts only the reduced group maxima to BF16 while preserving `Inf` (`0x7C00 -> 0x7F80`) and `NaN` (`> 0x7C00 -> 0x7FC0`).

### A.2 2D Exponent Scatter (`CopyExponentRows`)

When the caller passes a 2D `exp` tile with `expColStride > validGroupsPerRow`, Stage 2 still extracts all groups flat across rows (128 groups/VL for OCP, 64 groups/VL for NV) and temporarily writes the 1 B/group packed E8M0 stream into the already-consumed 2 B/group `max` buffer. A dedicated scatter pass then writes each row into `exp` without touching padding columns `[validGroupsPerRow, expColStride)`:

```text
  Packed E8M0 in max scratch (1 B/group, tightly contiguous):
  +--------+--------+--------+--------+
  | row 0  | row 1  | row 2  | row 3  | ...   (each = validGroupsPerRow bytes)
  +--------+--------+--------+--------+
       │
       ├── expColStride == 32, validGroupsPerRow in {2, 4}, rows >= 8:
       │     E2B_B16 / E2B_B32 loads 8 rows per VL, masked NORM store writes col 0..g-1 only
       │
       ├── expColStride in {32, 64, 128} and validGroupsPerRow < expColStride:
       │     vselr scatters (256 / expColStride) rows per 256 B VL, preg_valid masks pad bytes
       │
       └── General stride or wide rows (> 256 B/row):
             per-row chunks of 256 B (full VLs) + 1 predicated tail (<= 255 B)
       ▼
  2D exp tile in UB (row stride = expColStride, pad bytes untouched):
  +--------+------------+--------+------------+
  | row 0  | pad (kept) | row 1  | pad (kept) | ...
  +--------+------------+--------+------------+
```

### A.3 Split-Doubled BF16→MXFP8 Scales (Zero Extra UB)

For contiguous BF16→MXFP8 tiles where total group count is a multiple of 256 (OCP) or 128 (NV) and `max` and `scaling` are distinct tiles, Stage 2 emits 2×-duplicated BF16 reciprocal scales without enlarging `scaling`:

```text
  Stage 2 reads max[0 .. G-1] (2 B/group):
    First  G/2 groups ──► doubled (4 B/group) ──► scaling[0 .. G-1]
                          ── mem_bar(VLD_VST) ──
    Second G/2 groups ──► doubled (4 B/group) ──► max[0 .. G-1]   (strictly behind read cursor)

  Stage 3 (pair leaf, 256 elems / iter):
    E2B_B16 expands 8 doubled scales -> 32 lanes/group -> vmul -> vcvt(P0/P1) -> 2x vor -> PK_B32
```

Because `max` is consumed before the second half overwrites it, the first half peels iteration 0 so its loop trip count differs from the second half, preventing unsafe compiler loop fusion across the read-before-write boundary.

### A.4 Exact Round-to-Odd (RTO) FP16→MXFP4 and Pair-Layout `PK_B32`

Direct `FP32 -> BF16 (round-to-nearest) -> FP4 (round-to-nearest)` can double-round midpoint values. Instead, Stage 3 converts each scaled FP32 pair to BF16 using Round-to-Odd (setting bit 16 whenever any discarded low 16 bit is non-zero), which is provably free of double rounding before the native hardware `bf16 -> f4e2m1x2` (`ROUND_R`) instruction:

```text
  src (256 FP16/BF16 elems) ──DINTLV_B32──► pair_even (128) + pair_odd (128)
                                                 │                  │
                                        [scale + RTO if FP16]  [scale + RTO if FP16]
                                                 │                  │
                                        vcvt(ROUND_R, PART_P0) vcvt(ROUND_R, PART_P1)
                                                 └────► vor ◄───────┘
                                                         │
                                              vsts(..., PK_B32) -> 128 B packed FP4
```

For aligned destinations (all flat 1D tiles and 32 B-aligned 2D rows), trailing `1..7` group tails reuse the exact same single-shot `DINTLV_B32 + PK_B32` window with masked predicates instead of a per-group `vselr + vstus` loop.

### A.5 Per-Row Scale Staging and Loop Unswitching

On padded 2D tiles whose valid group count per row is not a multiple of 8, `E2B_B16` requires 16 B-aligned scale addresses. Rather than copying scales and issuing a `VST_VLD` barrier for every 8-group window, Stage 3 stages the full row's scales once per row into aligned scratch (1 barrier per row), and hoists tail/padding mode checks once outside the row loop so every inner vector loop runs branch-free.
