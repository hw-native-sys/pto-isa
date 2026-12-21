# TREM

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

![TREM tile operation](../../figures/isa/TREM.svg)

## Introduction

Elementwise remainder of two tiles. For a nonzero divisor, a nonzero result has the same sign as the divisor.

## Math Interpretation

For each element `(i, j)` in the valid region with a nonzero divisor:

$$\mathrm{dst}_{i,j} = \mathrm{remainder}(\mathrm{src0}_{i,j}, \mathrm{src1}_{i,j}) = \mathrm{src0}_{i,j} - \mathrm{floor}(\frac{\mathrm{src0}_{i,j}}{\mathrm{src1}_{i,j}}) \times \mathrm{src1}_{i,j}$$

For a nonzero divisor (`src1`), a nonzero result has the same sign as the divisor; exact division gives zero.
For example, `remainder(-7, 3) = 2`, `remainder(7, -3) = -2`, and `remainder(-6, 3) = 0`.
On A5, `int64_t` follows this floor-based definition, with the same remainder semantics as `int32_t` for nonzero divisors.

**Note**: This differs from `TFMOD` where the result sign follows the dividend (`src0`).

## C++ Intrinsic

Declared in `include/pto/common/pto_instr.hpp`:

```cpp
template <auto PrecisionType = RemAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc0,
          typename TileDataSrc1, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TREM(TileDataDst &dst, TileDataSrc0 &src0, TileDataSrc1 &src1, TileDataTmp &tmp, WaitEvents &... events);
```

`PrecisionType` has the following values available:

* `RemAlgorithm::DEFAULT`: Normal algorithm, faster but with lower precision.
* `RemAlgorithm::HIGH_PRECISION`: High precision algorithm, only supports `float` type.

## Default Algorithm (A5)

`RemAlgorithm::DEFAULT` computes the quotient in `float`, rounds it down, and forms the residual $x - \lfloor x / y \rfloor \cdot y$ in one fused operation; one divisor is added back where the residual has the sign opposite to the divisor. `half` operands are widened to `float`. With $q = |\mathrm{src0} / \mathrm{src1}|$:

| element type | quotient range | result |
|---|---|---|
| `half` | any | exact: the exact remainder of two `half` values is representable in `half`, nothing is rounded |
| `float` | $q < 2^{24}$, `src1` normal | correctly rounded floored remainder |
| `float` | $q \ge 2^{24}$ | not exact: `float` has no fractional digits left in the quotient, so the remainder is resolved to the last place of `src0` only; the result is often 0, otherwise a multiple of that last place, and it need not lie in $[0, \lvert y \rvert)$ |
| integer types | any | exact |

"Correctly rounded" means the exact remainder rounded to nearest even.

Special values of the default algorithm on A5:

| x | y | `half` | `float` |
|---|---|---|---|
| $\pm\infty$ | finite | NaN | NaN |
| finite | $\pm\infty$ | x when x and y have the same sign, else an infinity with the sign of y | NaN |
| $\pm 0$ | finite, $y \ne 0$ | $+0$ | 0, sign not specified |
| exact multiple of y | $y \ne 0$ | $+0$ | $+0$ |
| any | $\pm 0$ | NaN | NaN |
| NaN | any | NaN | NaN |
| any | NaN | NaN | NaN |

Limits of the default algorithm on A5:

- `float`, subnormal divisor ($0 < |y| < 2^{-126}$): the result is NaN.
- `float`, infinite divisor: the result is NaN. The floored remainder is x when x and y have the same sign, and an infinity with the sign of y otherwise.
- `float`, $q \ge 2^{24}$: the result is not exact.
- A zero result is `+0` where NumPy gives a zero with the sign of the divisor.
- The payload of a NaN result is not specified.

`RemAlgorithm::HIGH_PRECISION` covers quotients from $2^{24}$ on and infinite divisors, and lifts subnormal divisors by $2^{24}$; its divisor domain is described in the next section.

## High Precision Algorithm (TREM)

`RemAlgorithm::HIGH_PRECISION` runs the same 11-iteration base-$2^{24}$ digit-peeling and the same staged loop inversion as TREMS (see the [TREMS high precision section](TREMS.md#high-precision-algorithm) for the algorithm and the shared tiling budget). The differences all come from the divisor being a tensor (specified in the [appendix](#section_trem_appendix)):

- **Per-pass divisor reload**: each pass re-reads `|src1|` from the original tile (`vabs` into the scratch `div` region), because a scaled divisor must not feed the next pass.
- **Per-element subnormal regime**: with a scalar divisor, "is the divisor subnormal" is a host-side constant; here iteration 1 decides per element — where `|src1| <= minNormal`, divisor and state are lifted by $2^{24}$ (packed-mask compare + selects) and the post pass rescales exactly those lanes by $2^{-24}$.
- **Exception fixups are per-element selects**: `src1 = ±inf → src0`; then (after it) `src0 = ±inf ∧ src1 = ±inf → NaN`; then `src0 = ±0` with an in-domain divisor `→ src0`.
- **One more scratch region**: the unscaled `|src1|` row persists across a pass's iterations, so TREM's tmp is $192C$-based (784 floats at $C=1$, including the 512-float exact-step window; it grows with $\min(C,16)$ for wider rows) versus TREMS's $128C$ — see the `tmpCols` cases equation in [TREMS](TREMS.md#tmp-occupancy).

**Choosing between `DEFAULT` and `HIGH_PRECISION` (A2/A3)**: *(A5 uses a separate register-based implementation with hardware FMA and no `tmp` tile.)* On A2/A3, `DEFAULT` runs a single `x - floor(x/y) * y` pass and is fastest when quotients stay small/moderate (it loses precision as `q * y` rounds and is unreliable once `|x/y| >= 2^24`). `HIGH_PRECISION` guarantees **bit-exact** floored remainder matching NumPy `float32 %` for finite $x$ and finite $y \ne 0$ with $|x/y| < 2^{145}$ (every finite $x$ when $|y| \ge 1$), plus floored $\pm\infty$ and lifted subnormal support. With range-adaptive rung skipping, normal-range tiles (`|x/y| < 2^23`) cost roughly **~3–4×** the SIMD cycles of `DEFAULT`, scaling up to roughly **~6–8×** when tiles contain extreme quotients activating all rungs.

**Divisor domain**: `src1` elements must be nonzero and not NaN. $\pm\infty$ is fine (floored semantics; see the special-value table in [TREMS](TREMS.md#high-precision-algorithm)). The guaranteed domain is $|y| \ge 1$ (or $\pm\infty$), and smaller nonzero divisors are exact as well within $|x/y| < 2^{145}$ because the post pass compares the signs of $r$ and $y$ directly rather than probing the product $r \cdot y$.

## Supported Tile Sizes (A2/A3 & A5)

On **A2/A3 (192 KB UB)**, TREM carries one more `tmp` region than TREMS (the unscaled `|src1|` row), and the int DEFAULT path routes all float-domain conversions through `tmp` (both input tiles read-only). The `tmp` width per mode, with $R$ the dst row stride in elements, $\mathit{maskF} = 8\lceil R/256\rceil$ and $C = \max(\lfloor N/64 \rfloor, 1)$:

$$
\mathit{tmpCols}(N)=
\begin{cases}
R+8\lceil R/256\rceil+8, & \text{DEFAULT},\ \texttt{float} \\[2pt]
3R+8\lceil R/256\rceil+8, & \text{DEFAULT},\ \texttt{int32\_t} \\[2pt]
272+512, & \text{HIGH\_PRECISION},\ C=1 \\[2pt]
192C+8\lceil C/4\rceil+8+512\min(C,16), & \text{HIGH\_PRECISION},\ C\ge 2
\end{cases}
$$

The $C=1$ HIGH_PRECISION branch folds in the 64-float per-vector state buffer; the $512\min(C,16)$ term is the scratch window of the exact rungs 6 to 1 (seven temp vectors and a split mask per batched vector; see TREMS.md for the full description). Widest valid `N` per row count under the 192 KB budget and `validCols/64 <= 255`:

| rows | TREM float | TREM int32 | TREM HP |
|---|---|---|---|
| 1 | 12160 | 8128 | 6784 |
| 2 | 6976 | 5440 | 4480 |
| 4 | 3712 | 3264 | 2688 |
| 8 | 1920 | 1792 | 1472 |
| 16 | 960 | 960 | 832 |
| 32 | 448 | 448 | 448 |

On **A5 (256 KB UB)**, `tmp` is unused, so the UB limit is simply `3 * sizeof(T) * rows * cols <= 262144` bytes (up to ~21,845 `float` elements per tile). Wider tiles must be split into multiple calls. In-place `dst == src0` is supported in both precision modes (`src1` must remain disjoint).

## Constraints

- **Implementation checks (A2A3)**:
    - `TileData::DType` must be one of: `float`, `float32_t`, `int32_t`.
    - Tile layout must be row-major (`TileData::isRowMajor`).
    - Tile location must be vector (`TileData::Loc == TileType::Vec`).
    - Runtime: `src0`, `src1` and `dst` tiles should have the same `validRow/validCol`.
    - In-place operation (`dst` assigned over `src0`) is supported in both precision modes; `src1` must stay disjoint from `dst`.
    - `tmp` must have at least 1 valid row and `TileDataDst::RowStride + 8 * ceil(TileDataDst::RowStride / 256) + 8` valid columns for `float` (intermediate results, a packed comparison mask aligned to 32 bytes, and a 32-byte address buffer), or `3 * TileDataDst::RowStride + 8 * ceil(TileDataDst::RowStride / 256) + 8` for `int32_t` (the int path routes its float-domain dividend, divisor and quotient chain through `tmp`; both input tiles are read-only). The HIGH_PRECISION path needs the larger $192C$ scratch contract from the [TREMS tiling budget](TREMS.md#high-precision-tiling-budget).
- **Implementation checks (A5)**:
    - `TileData::DType` must be one of: `half`, `float`, `int16_t`, `uint16_t`, `int32_t`, `uint32_t`, `int64_t`, `uint64_t`.
    - Tile layout must be row-major (`TileData::isRowMajor`).
    - Tile location must be vector (`TileData::Loc == TileType::Vec`).
    - Runtime: `src0`, `src1` and `dst` tiles should have the same `validRow/validCol`.
    - Note: `tmp` parameter is accepted but not used on A5.
    - The float limits are listed under [Default Algorithm (A5)](#default-algorithm-a5).
- **Valid region**:
    - The op uses `dst.GetValidRow()` / `dst.GetValidCol()` as the iteration domain.
- **Division-by-zero**:
    - On A5, `int64_t` returns `-1` and `uint64_t` returns `UINT64_MAX` (all 64 bits set) when the divisor is zero.
    - Behavior is target-defined; the CPU simulator asserts in debug builds.
- **High Precision Algorithm**:
    - Available on A5 and A2/A3 for `float` only; staged execution requires `validRows * (validCols / 64) >= 48` and a `dst` tile disjoint from both inputs, with `validCols / 64 <= 255` (split wider tiles).
    - Divisors must be nonzero and not NaN; the guaranteed domain is `|src1| >= 1` or `±inf` (see [High Precision Algorithm (TREM)](#high-precision-algorithm-trem)).

## Examples

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example() {
  using TileT = Tile<TileType::Vec, float, 16, 16>;
  using TmpT = Tile<TileType::Vec, float, 1, 32>;
  TileT dst, src0, src1;
  TmpT tmp;
  TREM(dst, src0, src1, tmp);

  // High precision (float only): tmp sized per the TREMS tiling budget,
  // e.g. 8x448 tiles -> C = 7, tmpCols = 192*7 + 8*ceil(7/4) + 8 + 512*7 = 4952
  Tile<TileType::Vec, float, 8, 448> hpDst, hpSrc0, hpSrc1;
  Tile<TileType::Vec, float, 1, 4952> hpTmp;
  TREM<RemAlgorithm::HIGH_PRECISION>(hpDst, hpSrc0, hpSrc1, hpTmp);
}
```

## Appendix: TREM under a Vector Divisor (A2/A3)<a name="section_trem_appendix"></a>

The mathematical specification of the shared high-precision core — semantics and domain, the base-$2^{24}$ digit-peeling ladder with its plain rungs 11 to 7 and exact rungs 6 to 1, range-adaptive rung skipping, the subnormal regime and the post pass — is given in the [TREMS appendix](TREMS.md#section_hp_appendix) and is not repeated here. This appendix specifies what changes when the divisor is a tensor.

- **Per-row divisor reload and loop-inverted exact rungs.** Every plain pass re-reads the divisor from the *original* tile (`vabs` into the scratch `div` region) and forms $b_i = \mathit{div} \cdot 2^{e(i)}$ from it by power-of-two scalings, never from the previous pass's scaled buffer. For the exact rungs 6 to 1, the staged loop is inverted (`row -> chunk -> rung 6..1`) so `vabs` runs once per row and `HpSplit12` runs once per chunk across rungs 6 to 2. The unscaled $|\mathit{src1}|$ row stays live across a pass, which is the one extra scratch region behind TREM's $192C$ tmp base (versus TREMS's $128C$).

- **Per-element subnormal regime.** Whether the divisor is subnormal is a per-lane property here, not a host constant: iteration 1 applies the $2^{24}$ lift of the TREMS appendix (A.5) only on lanes with $|\mathit{src1}| \le \mathit{minNormal}$, via packed-mask compare + select, and the post pass rescales exactly those lanes by $2^{-24}$.

- **Post-pass order.** The chain of the TREMS appendix (A.6) runs per element with the divisor read from $\mathit{src1}$: sign restore → subnormal rescale → $x = \pm 0$ selects $x$ → remainder sign correction ($r \ne 0$ and $r$, $y$ of opposite signs $\Rightarrow r + y$; the probe is $\operatorname{sign}(y) \cdot r$, the sign of $y$ formed by one compare and one select, where TREMS takes it from the host scalar) → floored-inf select on $|y| = \pm\infty$ lanes ($x$ same-sign, $x + y$ opposite-sign, $\pm 0$ keeps $x$) → NaN applied on $|x| = \pm\infty$. The NaN select runs last because the floored-inf select would otherwise overwrite the both-inf NaN lanes with the dividend.

- **Lane-wise equivalence.** As in the TREMS appendix (A.7), the per-vector, staged, and chunked schedules evaluate the same per-lane round-to-nearest dataflow graph, so all organizations produce bitwise-identical per-lane results.
