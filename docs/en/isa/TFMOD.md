# TFMOD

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

![TFMOD tile operation](../../figures/isa/TFMOD.svg)

## Introduction

Elementwise remainder of two tiles, with the remainder having the same sign as the dividend.

## Math Interpretation

For each element `(i, j)` in the valid region:

$$\mathrm{dst}_{i,j} = \mathrm{fmod}(\mathrm{src0}_{i,j}, \mathrm{src1}_{i,j})$$

## Assembly Syntax

Synchronous form:

```text
%dst = tfmod %src0, %src1 : !pto.tile<...>
```

### AS Level 1 (SSA)

```text
%dst = pto.tfmod %src0, %src1 : !pto.tile<...>
```

### AS Level 2 (DPS)

```text
pto.tfmod ins(%src0, %src1 : !pto.tile_buf<...>) outs(%dst : !pto.tile_buf<...>)
```
## C++ Intrinsic

Declared in `include/pto/common/pto_instr.hpp`:

```cpp
template <auto PrecisionType = FmodAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1,
          typename... WaitEvents>
PTO_INST RecordEvent TFMOD(TileDataDst &dst, TileDataSrc0 &src0, TileDataSrc1 &src1, WaitEvents &... events);
```

`PrecisionType` has the following values available:

* `FmodAlgorithm::DEFAULT`: Normal algorithm, faster but with lower precision.
* `FmodAlgorithm::HIGH_PRECISION`: High precision algorithm, but slower, only supports `float` type.

## Default Algorithm (A5)

`FmodAlgorithm::DEFAULT` takes the magnitudes of both operands, peels the quotient in digits truncated toward zero, and restores the sign of the dividend at the end. `half` operands are widened to `float` for the digits. The precision depends on the element type and on the quotient $q = |\mathrm{src0} / \mathrm{src1}|$:

| element type | quotient range | result |
|---|---|---|
| `half` | any | exact: the exact remainder of two `half` values is representable in `half`, nothing is rounded |
| `float` | $q < 2^{48}$, `src1` normal | correctly rounded `fmod` |
| `float` | $q \ge 2^{48}$ | not exact: the second quotient digit can no longer absorb the overshoot of the first |
| `int16_t`, `uint16_t`, `int32_t`, `uint32_t` | any | exact |

"Correctly rounded" means the exact remainder rounded to nearest even.

Special values of the default algorithm on A5, for `half` and `float` alike:

| x | y | result |
|---|---|---|
| $\pm\infty$ | any | NaN |
| finite | $\pm\infty$ | x |
| $\pm 0$ | $y \ne 0$ | $\pm 0$ (sign of x) |
| any | $\pm 0$ | NaN |
| NaN | any | NaN |
| any | NaN | NaN |

Limits of the default algorithm on A5:

- `float`, subnormal divisor ($0 < |y| < 2^{-126}$): the result is NaN.
- `float`, quotient that overflows `float`: the result is NaN.
- `float`, $q \ge 2^{48}$: the result is not exact and can be far from the true remainder.
- The payload of a NaN result is not specified.

`FmodAlgorithm::HIGH_PRECISION` covers large and overflowing quotients and lifts subnormal divisors; its divisor domain is the one of [high-precision TREM](TREM.md#high-precision-algorithm-trem).

## High Precision Algorithm (TFMOD)

`FmodAlgorithm::HIGH_PRECISION` is available on A5 for `float` only; `PrecisionType` is ignored on A2/A3. It runs the same digit-peeling core as the [high-precision TREM](TREM.md#high-precision-algorithm-trem), with the quotient truncated toward zero instead of rounded down, so the divisor domain of that section applies here too.

## Constraints

- The op iterates over `dst.GetValidRow()` / `dst.GetValidCol()`.
- **Implementation checks (A5)**:
    - `TileData::DType` must be one of: `half`, `float`, `int16_t`, `uint16_t`, `int32_t`, `uint32_t`.
    - Tile layout must be row-major (`TileData::isRowMajor`).
    - Runtime: `src0`, `src1` and `dst` tiles should have the same `validRow/validCol`.
    - The float limits are listed under [Default Algorithm (A5)](#default-algorithm-a5).
- Division-by-zero behavior is target-defined; the CPU simulator asserts in debug builds.

## Examples

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example() {
  using TileT = Tile<TileType::Vec, int32_t, 16, 16>;
  TileT out, a, b;
  TFMOD(out, a, b);
}
```

## ASM Form Examples

### Auto Mode

```text
# Auto mode: compiler/runtime-managed placement and scheduling.
%dst = pto.tfmod %src0, %src1 : !pto.tile<...>
```

### Manual Mode

```text
# Manual mode: resources must be bound explicitly before issuing the instruction.
# Optional for tile operands:
# pto.tassign %arg0, @tile(0x1000)
# pto.tassign %arg1, @tile(0x2000)
%dst = pto.tfmod %src0, %src1 : !pto.tile<...>
```

### PTO Assembly Form

```text
%dst = tfmod %src0, %src1 : !pto.tile<...>
# AS Level 2 (DPS)
pto.tfmod ins(%src0, %src1 : !pto.tile_buf<...>) outs(%dst : !pto.tile_buf<...>)
```
