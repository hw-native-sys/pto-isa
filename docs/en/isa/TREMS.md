# TREMS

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

![TREMS tile operation](../../figures/isa/TREMS.svg)

## Introduction

Elementwise remainder with a scalar. For a nonzero scalar divisor, a nonzero result has the same sign as the divisor.
`RemSAlgorithm::HIGH_PRECISION` selects a high precision FP32 algorithm (see [High Precision Algorithm](#high-precision-algorithm)).

## Math Interpretation

For each element `(i, j)` in the valid region with a nonzero divisor:

$$\mathrm{dst}_{i,j} = \mathrm{src}_{i,j} - \mathrm{floor}(\frac{\mathrm{src}_{i,j}}{\mathrm{scalar}}) \times \mathrm{scalar}$$

For a nonzero `scalar`, a nonzero result has the same sign as `scalar`; exact division gives zero.
For example, `remainder(-7, 3) = 2`, `remainder(7, -3) = -2`, and `remainder(-6, 3) = 0`.
On A5, `int64_t` follows this floor-based definition, with the same remainder semantics as `int32_t` for nonzero divisors.

## C++ Intrinsic

Declared in `include/pto/common/pto_instr.hpp`:

```cpp
template <auto PrecisionType = RemSAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc, typename TileDataTmp,
          typename... WaitEvents>
PTO_INST RecordEvent TREMS(TileDataDst &dst, TileDataSrc &src, typename TileDataSrc::DType scalar, TileDataTmp &tmp,
                           WaitEvents &...events);
```

`PrecisionType` has the following values available:

* `RemSAlgorithm::DEFAULT`: Normal algorithm, faster but with lower precision.
* `RemSAlgorithm::HIGH_PRECISION`: High precision algorithm, but slower, only supports `float` type.

## Default Algorithm (A5)

`RemSAlgorithm::DEFAULT` handles the scalar exactly like the tensor divisor of TREM: it computes the quotient in `float`, rounds it down, and forms the residual $x - \lfloor x / s \rfloor \cdot s$ in one fused operation; one divisor is added back where the residual has the sign opposite to the scalar. `half` operands are widened to `float`. With $q = |\mathrm{src} / \mathrm{scalar}|$:

| element type | quotient range | result |
|---|---|---|
| `half` | any | exact: the exact remainder of two `half` values is representable in `half`, nothing is rounded |
| `float` | $q < 2^{24}$, `scalar` normal | correctly rounded floored remainder |
| `float` | $q \ge 2^{24}$ | not exact: `float` has no fractional digits left in the quotient, so the remainder is resolved to the last place of `src` only; the result is often 0, otherwise a multiple of that last place, and it need not lie in $[0, \lvert s \rvert)$ |
| integer types | any | exact |

"Correctly rounded" means the exact remainder rounded to nearest even.

Special values of the default algorithm on A5:

| x | scalar | `half` | `float` |
|---|---|---|---|
| $\pm\infty$ | finite | NaN | NaN |
| finite | $\pm\infty$ | x when x and the scalar have the same sign, else an infinity with the sign of the scalar | NaN |
| $\pm 0$ | finite, $\mathrm{scalar} \ne 0$ | $+0$ | 0, sign not specified |
| exact multiple of the scalar | $\mathrm{scalar} \ne 0$ | $+0$ | $+0$ |
| any | $\pm 0$ | NaN | NaN |
| NaN | any | NaN | NaN |
| any | NaN | NaN | NaN |

Limits of the default algorithm on A5:

- `float`, subnormal scalar ($0 < |\mathrm{scalar}| < 2^{-126}$): the result is NaN.
- `float`, infinite scalar: the result is NaN. The floored remainder is x when x and the scalar have the same sign, and an infinity with the sign of the scalar otherwise.
- `float`, $q \ge 2^{24}$: the result is not exact. The add-back of one divisor runs below $2^{24}$ only, so the result can also carry the wrong sign.
- A zero result is `+0` where NumPy gives a zero with the sign of the divisor.
- The payload of a NaN result is not specified.

`RemSAlgorithm::HIGH_PRECISION` covers quotients from $2^{24}$ on and infinite divisors, and lifts subnormal divisors by $2^{24}$; its divisor domain is described in [TREM](TREM.md#high-precision-algorithm-trem).

## High Precision Algorithm

The high precision mode computes the same floored remainder, but resolves it to full `float32` precision instead of degrading once $|x/s| > 2^{24}$ (the one-shot $q \cdot s$ product of the default path rounds at the magnitude of $x$, and the subtraction cancels catastrophically, leaving $\pm(1\ldots 2)\,\mathrm{ulp}(x)$ — or $\pm\infty$ at the `FLT_MAX` boundary). Special values follow IEEE (`x % s` in numpy semantics):

| x | s | result |
|---|---|--------|
| $\pm\infty$ | finite | NaN |
| finite | $\pm\infty$ | x if $\operatorname{sign}(x) = \operatorname{sign}(s)$, else an infinity with the sign of s |
| $\pm 0$ | $s \ne 0$ | $\pm 0$ (sign of x) |
| NaN | any | NaN |

The algorithm is base-$2^{24}$ digit-peeling long division. Work on $\mathit{state} = |x|$ and $\mathit{div} = |s|$; the f32 quotient range spans $\sim 2^{276}$, and the exponent gap is peeled from the top in ~24-bit chunks by 11 iterations ($\lceil 276/24 \rceil = 11$):

| iteration (runs high→low) | divisor scale $\mathit{div} \cdot 2^{e}$ |
|---|---|
| 11 | $2^{240}$ |
| 10 | $2^{216}$ |
| 9 | $2^{192}$ |
| 8 | $2^{168}$ |
| 7 | $2^{144}$ |
| 6 | $2^{120}$ |
| 5 | $2^{96}$ |
| 4 | $2^{72}$ |
| 3 | $2^{48}$ |
| 2 | $2^{24}$ |
| 1 | $2^{0}$ (unscaled) + subnormal regime |

$$
\begin{aligned}
b &= \mathit{div} \cdot 2^{e(i)} \\[2pt]
k &= \begin{cases} \lfloor \mathit{state}/b \rfloor & \text{remainder (\texttt{ROUND\_F}}) \\[2pt]
      \operatorname{trunc}(\mathit{state}/b) & \text{fmod (\texttt{ROUND\_Z}}) \end{cases} \\[2pt]
\mathit{state} &\leftarrow \mathit{state} - k \cdot b
\end{aligned}
$$

$b$ is an exact power-of-two scaling of the divisor, applied in two steps of at most $2^{120}$ each so that a rung whose scaled divisor would overflow simply yields $k = 0$; $k$ is an integer and therefore exact in f32 (the int32 conversion saturates, a free quotient clamp at extreme exponent gaps). Iterations 11 to 7 are no-ops whenever $|x| < |s| \cdot 2^{144}(1 - 2^{-25})$ — in particular for every finite $x$ when $|s| \ge 2^{-16}$. For $|s| < 2^{-16}$ and a quotient below $2^{145}$, rung 7 subtracts its divisor $|s| \cdot 2^{144}$ once or twice, exactly, and leaves a nonnegative state; beyond that the plain rungs take the rounded product $k \cdot b$, which cancels the top ~24 bits of the gap with at most 1 ulp of rounding at the chunk's magnitude (never at $|x|$'s) and leaves $|x/s| < 2^{145}$. Iterations 6 to 1 carry the whole result: each subtracts the **exact** product $k \cdot b$ ([exact rungs](#exact-rungs-iterations-6-to-1)), so the state after iteration 1 is the exact remainder whenever iteration 6 was entered with $|x/s| < 2^{145}$. Iteration 1 additionally lifts divisor and state by $2^{24}$ when $|s| \le \mathit{minNormal}$ (the post pass rescales by $2^{-24}$), takes the final unscaled $k = \lfloor \mathit{state}/|s| \rfloor$, and applies a subnormal-scale sign fix. The post pass restores the dividend sign, applies the exception fixups above, and corrects the remainder sign when it differs from the sign of $s$ ($\mathit{state} \leftarrow \mathit{state} + s$, probed on the signs; A.6).

A rigorous mathematical specification of the algorithm is in the [appendix](#section_hp_appendix).

Two execution organizations exist: the **per-vector** path runs all active iterations and post-processing on one 64-element vector at a time (used for small tiles, aliased tiles, and row tails), while the **staged** path keeps intermediate state in `dst` and processes full vectors across each row in batched repeat instructions. Staging engages when `validRows * (validCols / 64) >= TREM_HP_STAGED_MIN_VECS` (48) and the `dst` tile does not alias the input; `validCols / 64 <= 255` (8-bit repeat count) always applies — split wider tiles into multiple calls.

### Choosing between `DEFAULT` and `HIGH_PRECISION` (A2/A3)

*(A5 has its own register-based implementation using hardware FMA and does not use `tmp`; the table below describes the A2/A3 implementation unless noted.)*

| Aspect | `DEFAULT` | `HIGH_PRECISION` |
|---|---|---|
| **Algorithm (A2/A3)** | Single-pass `x - floor(x / s) * s` with sign adjustment | Base-$2^{24}$ digit-peeling with exact Dekker products (rungs 6..1), range-adaptive rung skipping, and sign comparison |
| **Correctness guarantee** | Accurate for small/moderate quotients (loses precision as `q * s` rounds; unreliable once $\lvert x/s \rvert \ge 2^{24}$); on A5, subnormal or $\pm\infty$ scalars return NaN | **A2/A3:** **Bit-exact** floored remainder matching NumPy `float32 %` for all finite $x$ and finite $s \ne 0$ with $\lvert x/s \rvert < 2^{145}$ (every finite $x$ when $\lvert s \rvert \ge 1$), plus floored $\pm\infty$ and lifted subnormal support |
| **Typical SIMD cost vs `DEFAULT` (A2/A3)** | 1× (baseline) | Roughly **~2–3×** on normal-range tiles ($\lvert x/s \rvert < 2^{23}$, where upper rungs are skipped), up to **~4–6×** on extreme-quotient tiles that activate multiple rungs |
| **UB memory budget** | **A2/A3 (192 KB):** `2` data tiles + small `tmp` (`R + maskF + 8`). **A5 (256 KB):** `2` data tiles (`tmp` unused). | **A2/A3 (192 KB):** `2` data tiles + larger `tmp` (see [High Precision Tiling Budget](#high-precision-tiling-budget)). **A5 (256 KB):** `2` data tiles (`tmp` unused). |

Use `DEFAULT` when quotients stay small and maximum throughput matters. Use `HIGH_PRECISION` when quotients can approach or exceed $2^{24}$, when dividends and divisors span wide dynamic ranges, or when bit-exact parity with NumPy `float32 %` is required.

### Exact rungs (iterations 6 to 1)

A plain rounded product `RN(k * b)` is only exact while the quotient digit has at most ~12 significant bits; beyond that, product rounding error lands directly in the remainder. The ladder is therefore split:

- **Iterations 11 to 7 (plain).** `state -= RN(k * RN(div * scale))` as before. Their digits are 0 whenever $|x| < |s| \cdot 2^{144}(1 - 2^{-25})$, so for $|s| \ge 2^{-16}$ and any finite $x$ these rungs are no-ops. They only act for $|s| < 2^{-16}$ with a quotient above $2^{144}$: inside the result contract (quotient below $2^{145}$) rung 7 then subtracts $b_7$ or $2\,b_7$, both exactly, and leaves a nonnegative state (A.2); beyond the contract they keep their old accuracy.
- **Iterations 6 to 1 (exact, `FMOD_HP_EXACT_RUNGS_A2A3` = 6).** The product $k \cdot b$ is formed exactly with Dekker's error-free transformation and subtracted with a single rounding. The remainder of two f32 values is always representable, so that rounding is exact and the state after iteration 1 is the true remainder (appendix A.3). The only assumption is that `vdiv`, `vmul`, `vadd`, `vsub` and `vmins` round to nearest even. The step needs seven 64-lane temp vectors and one split mask per vector of the batch, so the staged passes batch $\min(C, 16)$ vectors per call (`TREM_HP_FUSED_CHUNK_A2A3`; the scratch window scales with the chunk).

**Result contract.** For finite $x$ and finite $s \ne 0$ with $|x/s| < 2^{145}$ the result is the exact floored remainder, bit for bit including the sign of a zero result, the same value numpy's `\%` returns for `float32`. This covers every finite $x$ when $|s| \ge 1$. The remainder sign correction of the post pass used to probe $r \cdot s$; for a small divisor that product underflows to zero and the lane kept the sign of $x$ (inherited from A5). It compares signs now (A.6).

A digit is the floor of a rounded quotient and can sit one above the true floor. For a state of $\text{FLT\_MAX}$ that overshoot can push $k \cdot b$ past $\text{FLT\_MAX}$ (about 15% of the divisors in some binades, for example $s = 256.22974$), so the rounded product is clamped to $\text{FLT\_MAX}/\mathit{scale}$ before its error is formed; the step stays exact (A.3, lemma 4).

This is what makes results such as $4580025 \bmod -7.25$ exact ($-3.0$, not $-3.25$), keeps $\text{FLT\_MAX} \bmod \text{FLT\_MAX}/2^{23}$ exact ($0$), and gives the true remainder for rich-mantissa divisors of any magnitude.

Infinite divisors follow floored semantics (numpy `\%`): a finite $x$ with $\operatorname{sign}(x) = \operatorname{sign}(y)$ returns $x$, with opposite signs it returns $\operatorname{copysign}(\infty, y)$, $x = \pm\infty$ returns NaN, and $x = \pm 0$ keeps $x$.

## High Precision Tiling Budget

### tmp tile layout

The HP scratch is a capacity-sized window over the `tmp` tile, $C = \max(\lfloor N/64 \rfloor, 1)$ vectors wide ($N$ = valid columns). Buffers with disjoint lifetimes share storage:

| region | floats | lifetime |
|---|---|---|
| `bTmp` | `[0, 64C)` | within one iteration — scaled divisor, `vector_dup`'d per iteration from host-computed scalars |
| `k` | `[64C, 128C)` | quotient; after the product `vmul` also the general temp (sign factor, select operands, probe, correction candidate) |
| `cmpMask` | `[128C, +maskF)` | packed compare bitmask, from `vcmp` until the `vsel` that consumes it |
| `addrBuf` | `+8` | the full 64-bit `cmpMask` address, around each `set_cmpmask` |
| `state` | `+64`, only when $C = 1$ | per-vector fallback state across the 11 iterations |
| `comp` | `+512\,\min(C,16)` | exact rungs (`HpSplit12`, `HpExactSub`), batched over $\min(C,16)$ vectors per call: the 12/12 split mask and seven temp vectors per batched vector (quotient split, rounded product, one partial product, and in the staged path the broadcast divisor with its split) |

The quotient/temp sharing is safe because `k` dies at the `vmul` that reads it, and the post-pass probe is consumed by `vcmp` before the candidate write — every handoff is separated by a `pipe_barrier` (in-place `dst == src0` ops are the established A2/A3 idiom). The staged path keeps state in `dst`, so `state` never scales with $C$.

### tmp occupancy

$$
\mathit{tmpCols}(N)=
\begin{cases}
208+512, & \text{TREMS},\ C=1 \\[2pt]
128C+8\lceil C/4\rceil+8+512\min(C,16), & \text{TREMS},\ C\ge 2 \\[2pt]
272+512, & \text{TREM},\ C=1 \\[2pt]
192C+8\lceil C/4\rceil+8+512\min(C,16), & \text{TREM},\ C\ge 2
\end{cases}
\qquad
C=\max\Bigl(\Bigl\lfloor \frac{N}{64}\Bigr\rfloor,\ 1\Bigr)
$$

The $8\lceil C/4\rceil$ term is the packed compare mask (32-byte padded); the constant $C=1$ branch folds in the 64-float per-vector state buffer, and the $+512\min(C,16)$ term is the exact-step window of iterations 6 to 1 (`TREM_HP_FUSED_CHUNK_A2A3` = 16; define `TREM_HP_FUSED_CHUNK_A2A3_OVERRIDE` as 10 to keep the window, and with it the widest rows, at their previous size). TREM carries one more region than TREMS — the unscaled `|src1|` row must persist across a pass's iterations as the rescaling source (it cannot live in `bTmp`, which iteration 1 overwrites, nor in `k`, which the quotient overwrites mid-iteration).

### Per-tile occupancy and maximum tiling

With $n_{\text{tiles}} = 2$ (TREMS) or 3 (TREM) data tiles of $M \times N$:

$$
\mathit{UBUF}(M,N) \;=\;
\underbrace{n_{\text{tiles}}\cdot 4MN}_{\text{data tiles}} \;+\;
\underbrace{4\,\mathit{tmpCols}(N)}_{\text{tmp}}
\;\le\; 196608\ \mathrm{B}, \qquad C \le 255
$$

Worked examples — byte size of each tile:

| tile $[M, N]$ | dst | src | tmp | total UBUF | of 196608 B | dispatch ($M \cdot C$ vs 48) |
|---|---|---|---|---|---|---|
| $[1, 64]$ | 256 | 256 | 2880 | 3392 | 2% | per-vector (1) |
| $[32, 64]$ | 8192 | 8192 | 2880 | 19264 | 10% | per-vector (32) |
| $[12, 256]$ | 12288 | 12288 | 10304 | 34880 | 18% | staged (48) |
| $[8, 448]$ | 14336 | 14336 | 18016 | 46688 | 24% | staged (56) |
| $[2, 2048]$ | 16384 | 16384 | 49440 | 82208 | 42% | staged (64) |
| $[1, 8192]$ | 32768 | 32768 | 99360 | 164896 | 84% | staged (128) |
| $[8, 2240]$ | 71680 | 71680 | 51008 | 194368 | 99% | staged (280) |
| $[1, 10112]$ | 40448 | 40448 | 114976 | 195872 | 100% | staged (158) |

Largest packed `W` per row count (TREMS; rule of thumb $W \lesssim 20000/(R+1)$):

| rows R | 1 | 2 | 3 | 4 | 7 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| max W | 10112 | 6784 | 5056 | 4032 | 2496 | 2240 | 1536 | 1152 | 640 |

For TREM ($W \lesssim 13200/(R+1)$): max W = 6784 / 4480 / 3392 / 2688 / 1664 / 1472 / 1024 / 832 / 448 for the same row counts; the widest legal single row is `[1, 6784]` (196480 B).

Design checklist:
- Pick the working width $N$ first — it alone fixes the tmp size; then bound the rows by $M \le (196608 - 4\,\mathit{tmpCols}(N))\,/\,(4N \cdot n_{\text{tiles}})$.
- $C \le 255$ and $M \cdot C \ge 48$ if you want the staged path.
- Column-block anything larger: each call processes one tile.
- The DEFAULT path's tmp contract is much smaller (`dstRowStride + maskF + 8` floats), so a tile can be legal for DEFAULT and illegal for HIGH_PRECISION; check the budget for the precision mode you dispatch.

## Supported Tile Sizes (A2/A3)

The DEFAULT `tmp` width, with $R$ the dst row stride in elements and $\mathit{maskF} = 8\lceil R/256\rceil$ (the int path keeps its float-domain dividend and quotient chain in `tmp` — input tiles are read-only):

$$
\mathit{tmpCols}_{\text{DEFAULT}}(N)=
\begin{cases}
R+8\lceil R/256\rceil+8, & \texttt{float} \\[2pt]
2R+8\lceil R/256\rceil+8, & \texttt{int32\_t}
\end{cases}
$$

The HIGH_PRECISION path needs the larger contract from the [tiling budget](#high-precision-tiling-budget) above. On **A2/A3 (192 KB UB)** with `validCols/64 <= 255` (8-bit repeat count), the widest valid `N` per row count is:

| rows | TREMS float | TREMS int32 | TREMS HP |
|---|---|---|---|
| 1 | 16192 | 12160 | 10112 |
| 2 | 9728 | 8128 | 6784 |
| 4 | 5440 | 4864 | 4032 |
| 8 | 2880 | 2688 | 2240 |
| 16 | 1472 | 1408 | 1152 |
| 32 | 704 | 704 | 640 |

Rule of thumb (A2/A3): `N \lesssim 23500/(rows+1)` (float), `N \lesssim 17500/(rows+1)` (int32), and the staged-HP caps from the budget section. On **A5 (256 KB UB)**, `tmp` is unused, so the UB limit is simply `2 * sizeof(T) * rows * cols <= 262144` bytes (up to 32,768 `float` elements per tile). Wider tiles must be split into multiple calls. In-place `dst == src` is supported in both precision modes.

## Constraints

- **Implementation Checks (A2A3)**:
    - `dst` and `src` must use the same element type.
    - Supported element types: `float` and `int32_t`.
    - `dst` and `src` must be vector tiles.
    - `dst` and `src` must be row-major.
    - Runtime: `dst.GetValidRow() == src.GetValidRow() > 0` and `dst.GetValidCol() == src.GetValidCol() > 0`.
    - In-place operation (`dst` assigned over `src`) is supported in both precision modes.
    - **tmp Buffer Requirements**:
      - `tmp.GetValidCol() >= dstRowStride + maskF + 8` for `float`, or `>= 2*dstRowStride + maskF + 8` for `int32_t` (the int path keeps its float-domain dividend and quotient chain in `tmp`; input tiles are read-only), where `maskF = 8*ceil(dstRowStride/256)`
      - `tmp.GetValidRow() >= 1` (at least 1 row)
      - Data type must match `TileDataDst::DType`.
      - The HIGH_PRECISION path needs the larger scratch contract from the [High Precision Tiling Budget](#high-precision-tiling-budget) section.
- **Implementation Checks (A5)**:
    - `dst` and `src` must use the same element type.
    - Supported element types: `float`, `int32_t`, `uint32_t`, `int64_t`, `uint64_t`, `half`, `int16_t`, and `uint16_t`.
    - `dst` and `src` must be vector tiles.
    - Static valid bounds: `ValidRow <= Rows` and `ValidCol <= Cols` for both tiles.
    - Runtime: `dst.GetValidRow() == src.GetValidRow()` and `dst.GetValidCol() == src.GetValidCol()`.
    - Note: tmp parameter is accepted but not validated or used on A5.
    - The float limits are listed under [Default Algorithm (A5)](#default-algorithm-a5).
- **Division by Zero**:
    - On A5, `int64_t` returns `-1` and `uint64_t` returns `UINT64_MAX` (all 64 bits set) when `scalar` is zero.
    - Behavior is target-defined; the CPU simulator asserts in debug builds.
- **Valid Region**:
    - The op uses `dst.GetValidRow()` / `dst.GetValidCol()` as the iteration domain.
- **For `int32_t` Inputs (A2A3 Only)**: Both `src` elements and `scalar` must be in the range `[-2^24, 2^24]` (i.e., `[-16777216, 16777216]`) to ensure exact conversion to float32 during computation.
- **High Precision Algorithm**:
    - Available on A5 and A2/A3 for `float` only; see [High Precision Algorithm](#high-precision-algorithm).
    - Staged execution requires `validRows * (validCols / 64) >= 48` and a `dst` tile disjoint from the input; smaller or aliased tiles use the per-vector fallback.
    - `validCols / 64 <= 255` (one row-batch repeat instruction covers at most 255 full vectors); split wider tiles into multiple calls.

## Examples

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example() {
  using TileT = Tile<TileType::Vec, float, 16, 16>;
  TileT x, out;
  Tile<TileType::Vec, float, 16, 16> tmp;
  TREMS(out, x, 3.0f, tmp);

  // High precision: 8x448 tile, tmp sized per the High Precision Tiling Budget
  // (C = 448/64 = 7, tmpCols = 128*7 + 8*ceil(7/4) + 8 + 512*7 = 4504)
  using HpTmpT = Tile<TileType::Vec, float, 1, 4504>;
  Tile<TileType::Vec, float, 8, 448> hpOut, hpSrc;
  HpTmpT hpTmp;
  TREMS<RemSAlgorithm::HIGH_PRECISION>(hpOut, hpSrc, 7.5f, hpTmp);
}
```

## Appendix: High-Precision Algorithm Specification (A2/A3)<a name="section_hp_appendix"></a>

This appendix is the mathematical specification of the A2/A3 `HIGH_PRECISION` implementation. Let $\mathrm{RN}$ denote `float32` round-to-nearest-even (24-bit significand, $\mathit{minNormal} = 2^{-126}$, $\mathit{FLT\_MAX} = (2 - 2^{-23})\,2^{127}$), $\operatorname{ulp}(v)$ the unit in the last place of $v$, and $u \oplus v$, $u \otimes v$ the rounded sum and product. `vdiv`, `vmul`, `vadd`, `vsub` and `vmins` implement exactly these operations; that is the only hardware assumption of every lemma below. Every lemma argues on magnitudes only, so it holds for a negative state and a negative digit as well; $d$, $d_H$ and $d_L$ are positive.

### A.1 Semantics and domain

For finite $y \ne 0$ the result is the floored remainder

$$
r \;=\; x - \lfloor x/y \rfloor\, y, \qquad r\,\operatorname{sign}(y) \in [\,0,\ |y|\,), \qquad \operatorname{sign}(r) = \operatorname{sign}(y)\ \text{for}\ r \ne 0,
$$

and it is **computed exactly**: for finite $x$ and finite $y \ne 0$ with $|x/y| < 2^{145}$ the returned value equals $r$ bit for bit (A.2–A.6); a zero result keeps the sign of $x$, as numpy's `\%` does. Since $|x| < 2^{128}$ this holds for every finite $x$ when $|y| \ge 1$. Contract: $y \ne 0$ and $y \ne \mathrm{NaN}$. Guaranteed envelope: $|y| \ge 1$ or $y = \pm\infty$. Special values:

| $x$ | $y$ | result |
|---|---|---|
| NaN | any | NaN |
| $\pm\infty$ | any | NaN |
| $\pm 0$ | $y \ne 0$ | $x$ (keeps the sign of $x$) |
| finite | $\pm\infty$ | $x$ if $\operatorname{sign}(x) = \operatorname{sign}(y)$, else $\operatorname{copysign}(\infty, y) = x + y$ |

### A.2 Digit peeling

The core reduces $\mathit{state} = |x|$ against $\mathit{div} = |y|$ one 24-bit digit at a time. Iterations $i = 11, \dots, 1$ use the scale ladder $e(i) = 24(i-1)$:

$$
b_i \;=\; \mathit{div}\cdot 2^{e(i)}, \qquad
k_i \;=\; \begin{cases} \lfloor \mathrm{RN}(\mathit{state}/b_i) \rfloor & \text{remainder} \\ \operatorname{trunc}(\mathrm{RN}(\mathit{state}/b_i)) & \text{fmod} \end{cases} \qquad
\mathit{state} \;\leftarrow\; \mathit{state} - k_i\, b_i .
$$

Properties of each step as implemented:

- **Scaled divisor.** $b_i$ is an exact power-of-two scaling of $\mathit{div}$, applied in two exact steps of at most $2^{120}$ each (TREMS folds them into host constants, TREM applies them on the unit). A rung whose $b_i$ exceeds $\mathit{FLT\_MAX}$ has $b_i = +\infty$, quotient 0 and digit 0, so its update is a no-op.
- **Quotient digit.** $k_i$ is the floor of the rounded quotient, taken directly in float32 via `vconv_f322f32f` (or `vconv_f322f32z` for fmod) in one vector instruction. Rounding can lift the quotient to the next integer, so $k_i$ is either $\lfloor \mathit{state}/b_i \rfloor$ or one above it, and $|k_i b_i| \le |\mathit{state}|(1 + 2^{-24})$.
- **Range-adaptive rung skipping (`HpComputeStartRung`).** Before entering the ladder, `vmax`/`vcmax` over $|x|$ (and `vmin`/`vcmin` over $|y|$ in TREM; scalar $|y|$ in TREMS) bounds the maximum quotient in the tile or vector. Any upper rung $i \ge 2$ whose scaled divisor $b_i = \min(|y|) \cdot 2^{e(i)}$ overflows to $+\infty$ or satisfies $\max(|x|) < \tfrac{1}{2} b_i$ is guaranteed to produce $k_i = 0$ on every finite lane (and leaves NaN lanes untouched), so those rungs are skipped cleanly without changing any bit of the result.
- **Plain rungs, $i \ge 7$.** $\mathit{state} \leftarrow \mathit{state} \ominus \bigl(k_i \otimes \min(b_i, \mathit{FLT\_MAX})\bigr)$: the product rounds at the chunk's magnitude. Such a rung has a nonzero digit only when $|\mathit{state}| \ge b_7 (1 - 2^{-25})$. Within the contract of A.1, $|x| < 2\,b_7$, so rungs 11 to 8 are no-ops and rung 7 takes the digit 0, 1 or 2. Its update is then exact ($k_7 b_7$ is a float and $|x|$ lies within a factor of two of it) and leaves a **nonnegative** state. *Proof.* Suppose $|x| < k_7 b_7$. Then $|x| \ge k_7 b_7 (1 - 2^{-25})$ lies in the binade of $k_7 b_7$, or is the top float below it when $k_7 b_7$ is a power of two. In the first case $k_7 b_7 - |x|$ is a positive multiple of $\operatorname{ulp}(k_7 b_7)$, and $\operatorname{ulp}(k_7 b_7)/b_7 = 2^{-23} k_7/m$ with $m < 2$ the significand of $k_7 b_7$: more than half an ulp of the quotient $|x|/b_7$ (its ulp is $2^{-23}$ in $[1, 2)$ and $2^{-24}$ just below 1), so the rounded quotient is below $k_7$. In the second case the quotient is $k_7 (1 - 2^{-24})$, itself a float, whose floor is $k_7 - 1$. Either way the digit is below $k_7$. ∎ Outside the contract the higher plain rungs act as well and round their products.
- **Exact rungs, $i \le 6$.** $\mathit{state} \leftarrow \mathit{state} - k_i b_i$ exactly (A.3), whatever the signs: A.3 argues on magnitudes only. Whether $k_i$ is the true floor or one above it, the new state satisfies $|\mathit{state}| < b_i (1 + 2^{-23})$, so the next quotient stays below $2^{24}$ and its digit is again an exact integer. The new state may be negative (overshoot); it is then below $b_i/2$ in magnitude.
- **Sign lemma.** A negative state left by rung $i$ is a nonzero multiple of $\operatorname{ulp}(b_i)$, because both operands of its subtraction are: a state with a nonzero digit lies in the binade of $k_i b_i$, or is the top float below it, where the digit is 0 (argument of the plain-rung bullet). Hence $|\mathit{state}| \ge \operatorname{ulp}(b_i) = 2^{e_i - 23} > b_{i-1} = b_i \, 2^{-24}$ for $b_i = m \, 2^{e_i}$, $m < 2$. A negative state therefore never enters a rung below that rung's divisor: its digit is at most $-1$ and the estimates $|s|/b < |k| + 1$, $|k b| \le |s|(1 + 2^{-24})$ of A.3 hold for it. Its magnitude is below half of the divisor of the rung that left it, and that divisor is at most $\mathit{FLT\_MAX}/(1 - 2^{-25})$, so $|\mathit{state}| < 2^{127}$.
- **Iteration 1** uses the unscaled divisor, lifts both operands by $2^{24}$ in the subnormal regime (A.5), and ends with the guard $\mathit{state} < 0 \Rightarrow \mathit{state} \leftarrow \mathit{state} + b_1$.

**Proposition.** If iteration 6 is entered with a nonnegative state below $\mathit{div} \cdot 2^{145}$, the state after iteration 1 is the exact remainder of that state by $\mathit{div}$ (by $\mathit{div}\,2^{24}$ in the lifted regime).

*Proof.* The state is below $b_7$, so rung 6 is the first one whose digit can be nonzero, and because the state is also below $2^{128}$ its quotient is below $2^{24}$. By A.3 every exact rung then computes $\mathit{state} - k_i b_i$ exactly and leaves $|\mathit{state}| < b_i (1 + 2^{-23})$, possibly negative; the sign lemma keeps the hypothesis of A.3 for the next rung, which repeats the argument down to rung 1. After the guard of rung 1 the state lies in $[0, b_1)$ and differs from the entry state by a multiple of $b_1$: it is the remainder. ∎

With $\mathit{state} = |x| < 2^{128}$ the entry condition is $|x/y| < 2^{145}$; it is implied by $|y| \ge 1$. The entry state is also nonnegative whenever rung 7 peeled, by the plain-rung bullet.

### A.3 One exact rung (`HpSplit12`, `HpExactSub`)

One exact rung takes the state $s$ (an f32 value, $|s| \le \mathit{FLT\_MAX}$), the divisor $d > 0$ (an f32 value), the rung's scale $2^{\sigma}$ with $b = d\,2^{\sigma}$, and the digit $k$, an integer with $|k| \le 2^{24}$ and $|k b| \le |s|(1 + 2^{-24})$, and computes $s - k\,d\,2^{\sigma}$:

$$
\begin{aligned}
p &= \mathrm{RN}(k d), \qquad p \leftarrow \min\bigl(p,\ \mathit{FLT\_MAX} \cdot 2^{-\sigma}\bigr) \\
k_H &= \text{the significand of } k \text{ with its low 12 mantissa bits cleared}, \qquad k_L = k - k_H \\
d_H &= \text{the significand of } d \text{ with its low 12 mantissa bits cleared}, \qquad d_L = d - d_H \\
A &= k_H d_H, \quad B = k_H d_L, \quad C = k_L d_H, \quad D = k_L d_L \\
e &= \bigl((A - p) + B + C\bigr) + D \\
s' &= \bigl(s - p\,2^{\sigma}\bigr) - e\,2^{\sigma}
\end{aligned}
$$

with one vector instruction per operation. Write $k = m_k\, U_k$ and $d = m_d\, U_d$ with 24-bit integers $m_k, m_d$ and their ulps, and $u = U_k U_d$. Then

$$
A = a h\, 2^{24} u, \quad B = a\ell\, 2^{12} u, \quad C = b h\, 2^{12} u, \quad D = b\ell\, u, \qquad a, b, h, \ell < 2^{12},
$$

integers $a, h$ being the top 12 bits of $m_k, m_d$ and $b, \ell$ their low 12 bits.

**Lemma 1 (split).** $k_H + k_L = k$ and $d_H + d_L = d$ exactly; $k_H$, $d_H$ have at most 12 significant bits, and so have $k_L$, $d_L$. *Proof.* Clearing mantissa bits 11..0 keeps the leading 1 and mantissa bits 22..12. The low part is the value of the cleared bits, an integer multiple of $\operatorname{ulp}(v)$ below $2^{12}\operatorname{ulp}(v)$: a float, so the subtraction that forms it is exact. ∎

**Lemma 2 (partial products).** $A$, $B$, $C$, $D$ are computed exactly and are finite. *Proof.* Products of two numbers of at most 12 significant bits have at most 24 and are floats. $|A| \le |k d| \le |s|(1 + 2^{-24})\,2^{-\sigma} \le \mathit{FLT\_MAX}\,2^{-\sigma}$, and $B$, $C$, $D$ are smaller. ∎

**Lemma 3 (error of the product).** $e = k d - p$ exactly, with $p$ the clamped value. *Proof.* $k d = (m_k m_d) u$ and $k d - p$ is below $2^{24} u$ (unclamped: $p$ is within half an ulp of $k d$; clamped: $|k d - p| \le 2^{103-\sigma}$ with $u \le 2^{82-\sigma}$, see lemma 4). $A$ and $p$ are multiples of $\operatorname{ulp}(p) = 2^{23} u$ or $2^{24} u$, so $A - p$ is a multiple of $\operatorname{ulp}(p)$ of magnitude below $2^{15}\operatorname{ulp}(p)$: exact. The three partial sums $(A - p) + B$, $(A - p) + B + C$ and $e$ equal $k d - p - C - D$, $k d - p - D$ and $k d - p$; each is an integer multiple of $2^{12} u$ of magnitude below $2^{36} u$, that is a float with at most 24 significant bits, so each addition is exact. ∎

**Lemma 4 (the clamp).** A negative digit gives $p < 0$, which the clamp leaves alone, and $p$ is finite: a negative state is below $2^{127}$ (sign lemma), so $|k d| \le |s|(1 + 2^{-24}) < 2^{128} - 2^{103}$. For the rest $k \ge 0$. $p$ exceeds $\mathit{FLT\_MAX}\cdot 2^{-\sigma}$ only when $k b \ge 2^{128} - 2^{103} > \mathit{FLT\_MAX} \ge s$. Then $k$ is one above the true floor, $k d - p \in [2^{103-\sigma}, 2^{104-\sigma})$, $k d \in [2^{128-\sigma} - 2^{103-\sigma},\, 2^{128-\sigma} + 2^{103-\sigma})$, hence $u \le 2^{82-\sigma}$ and $p$ (now $\mathit{FLT\_MAX}\cdot 2^{-\sigma} = (2^{24}-1)\,2^{104-\sigma}$) is an integer multiple of $2^{12} u$: the bounds used in lemmas 2 and 3 hold with the clamped value. *Proof of the first claim.* $p$ is the only f32 value above $\mathit{FLT\_MAX}\cdot 2^{-\sigma}$, namely $2^{128-\sigma}$, or $+\infty$, and $\mathrm{RN}(k d) \ge 2^{128-\sigma}$ iff $k d \ge 2^{128-\sigma} - 2^{103-\sigma}$. ∎

**Lemma 5 (the two subtractions).** $s \ominus p\,2^{\sigma} = s - p\,2^{\sigma}$, and $s' = s - k\,b$ exactly. *Proof.* For $k = 0$ both are trivial. Otherwise $p\,2^{\sigma} = \mathrm{RN}(k b)$ or $\mathit{FLT\_MAX}$, $|k b| \le |s|(1 + 2^{-24})$, and from $|s|/b < |k| + 1$ also $|k b| \ge |s|\,\frac{|k|}{|k|+1}(1 - 2^{-24}) \ge |s|/2$: the two operands lie within a factor of two of each other, so the first subtraction is exact by Sterbenz' lemma. For the second one, $k b$ is an integer multiple of $U_k U_d 2^{\sigma}$ by construction and so is $s$, because $|s| \ge |k b|(1 - 2^{-24})$ puts the exponent of $s$ at most one below that of $k d$, which makes its ulp a multiple of $U_k U_d$. Their difference is at most the half-ulp of the rounded quotient times $b$, so its magnitude is below $2^{24} U_k U_d 2^{\sigma}$: an f32 value with at most 24 significant bits, which the subtraction returns exactly. $e\,2^{\sigma}$ is exact as a power-of-two scaling of a value below $2^{104}$. ∎

**Corollary.** $s' = s - k\,b$ exactly, also when the rounded quotient pushed $k$ one past the true floor and $k b$ is not representable.

**The old final iteration (before issue #968).** The port used to make only iteration 1 exact, with a Veltkamp split of $b$ by $257$ and a TwoSum cascade, and a finiteness guard that fell back to the plain two-op result. Both are gone: rungs 6 to 1 use the step above and no fallback remains.

### A.4 Cost

Per batched vector the exact Dekker step is 17 vector instructions at rung 1 and 19 at rungs 6 to 2 (the two extra ones scale $p$ and $e$; the clamp is one in both), plus the division (1) and single-op floor conversion (`vconv_f322f32f`, 1). Independent instructions inside `HpExactSub` / `HpExactSubS` are paired across 10 `pipe_barrier(PIPE_V)` stages (9 at rung 1) instead of one barrier per op. In TREMS, `HpExactSubS` uses scalar `vmuls` with host-split $d, d_H, d_L$, eliminating all per-chunk divisor broadcasts and hoisting `s.bTmp` once per rung; in staged TREM, the exact-rung loop is inverted (`row -> chunk -> rung 6..1`) so `vabs(|src1|)` runs once per row and `HpSplit12` once per chunk. `s.addrBuf` is initialized once in `HpScratchInitWindow`, removing per-select V↔S pipeline syncs, and range-adaptive rung skipping (`HpComputeStartRung`) bypasses all dead upper rungs. The DEFAULT algorithm is unchanged.

### A.5 Subnormal-divisor regime

When $|y| \le \mathit{minNormal}$ (decided on the host for TREMS, per element via packed-mask compare+select for TREM), iteration 1 lifts both operands by $2^{24}$ before taking $b_1 = |y|\,2^{24}$: the divisor lift is exact (power-of-two scaling of a subnormal), and the state lift is exact while $|x|\,2^{24} \le \mathit{FLT\_MAX}$. The post pass rescales exactly those lanes by $2^{-24}$; the rescale is exact because it maps the lifted remainder onto the remainder of the unlifted operands, which is a float. This regime lies outside the guaranteed envelope of A.1 and follows the A5 iteration arithmetic.

### A.6 Post pass

Ordered select chain, applied to the magnitude-domain state (vector form; the TREMS scalar form resolves the divisor-dependent branches on the host):

1. **Sign restore**: $x < 0 \Rightarrow \mathit{state} \leftarrow -\mathit{state}$. Negative subnormals compare correctly; $-0$ reads as $0$ and is overwritten by step 4.
2. **Subnormal rescale**: $\mathit{state} \leftarrow \mathit{state}\cdot 2^{-24}$ on the lifted lanes (A.5).
3. **Infinite divisor** ($|y| = \pm\infty$): floored semantics of A.1 — same-sign $x$ keeps $x$; opposite-sign $x$ takes $x + y = \operatorname{copysign}(\infty, y)$; $x = \pm\infty$ becomes NaN (re-applied after the same-sign select, which would otherwise leave the dividend in place). The sign probes multiply by the divisor and $\pm 0 \cdot \pm\infty = \mathrm{NaN}$, so zero lanes keep $x$. In the scalar (TREMS) form an infinite divisor short-circuits the whole iteration chain (the per-iteration divisor broadcasts and the sign probe both misbehave at $\pm\infty$); in the vector (TREM) form the lanes flow through the chain and the floored-inf select runs after step 5, followed only by the NaN re-application.
4. **Zero dividend**: $x = \pm 0$ with an in-domain divisor $\Rightarrow x$ (sign of $x$).
5. **Remainder sign correction**: $\mathit{state} \ne 0$ and $\mathit{state}$, $y$ of opposite signs $\Rightarrow \mathit{state} \leftarrow \mathit{state} + y$. The probe is $\mathit{state} \cdot \operatorname{sign}(y)$: TREMS multiplies by the host-side sign of the scalar (same instruction count as before), TREM forms $\operatorname{sign}(y) \cdot \mathit{state}$ per lane with one compare and one select ($y < 0$ picks $-\mathit{state}$: two more vector instructions in the post pass). The addition is one rounded operation on exactly the operands numpy uses (`fmod(x, y)` then `+ y`), so the lane equals numpy's `\%` whether or not the exact value $y - |\mathit{state}|$ is representable. **Why not the product.** A5 and this port until issue #968 probed the rounded product $\mathit{state} \cdot y$. It underflows to zero once $|\mathit{state} \cdot y| < 2^{-150}$, which needs $|y| < 1$ and holds for every nonzero remainder once $|y| < 2^{-75}$; the correction was then skipped and the lane kept the sign of $x$, wrong by $|y|$. The sign probe cannot underflow or overflow. Skipped in the scalar form for an infinite $y$; in the vector form it runs before step 3's select overwrites the infinite-divisor lanes (a zero divisor adds zero).

### A.7 Execution organizations

Two schedules evaluate the identical per-lane dataflow graph of A.2–A.6: the **per-vector** path (all active iterations + post on one 64-element vector; used for small tiles, aliased tiles, and row tails) and the **staged** path (one iteration per pass over all full vectors of a row with the state staged in `dst`; iterations 11 to 7 run as one repeat instruction per op, iterations 6 to 1 in chunks of $\min(C, 16)$ vectors per op, `TREM_HP_FUSED_CHUNK_A2A3`). Batching reorders operations *across* lanes only; within a lane the RN dag is unchanged, so both schedules — and any chunking of the staged passes — produce bitwise-identical per-lane results.
