# TFMODS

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

![TFMODS tile operation](../../figures/isa/TFMODS.svg)

## Introduction

Elementwise remainder with a scalar: `fmod(src, scalar)`, with the remainder having the same sign as the dividend.

## Math Interpretation

For each element `(i, j)` in the valid region:

$$\mathrm{dst}_{i,j} = \mathrm{fmod}(\mathrm{src}_{i,j}, \mathrm{scalar})$$

## Assembly Syntax

Synchronous form:

```text
%dst = tfmods %src, %scalar : !pto.tile<...>, f32
```

### AS Level 1 (SSA)

```text
%dst = pto.tfmods %src, %scalar : !pto.tile<...>, f32
```

### AS Level 2 (DPS)

```text
pto.tfmods ins(%src, %scalar : !pto.tile_buf<...>, f32) outs(%dst : !pto.tile_buf<...>)
```
## C++ Intrinsic

Declared in `include/pto/common/pto_instr.hpp`:

```cpp
template <auto PrecisionType = FmodSAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc,
          typename... WaitEvents>
PTO_INST RecordEvent TFMODS(TileDataDst &dst, TileDataSrc &src, typename TileDataSrc::DType scalar,
                            WaitEvents &...events);
```

`PrecisionType` has the following values available:

* `FmodSAlgorithm::DEFAULT`: Normal algorithm, faster but with lower precision.
* `FmodSAlgorithm::HIGH_PRECISION`: High precision algorithm, but slower, only supports `float` type.

## Default Algorithm (A5)

`FmodSAlgorithm::DEFAULT` handles the scalar exactly like the tensor divisor of TFMOD: it takes the magnitudes of both operands, peels the quotient in digits truncated toward zero, and restores the sign of the dividend at the end. `half` operands are widened to `float` for the digits. The precision depends on the element type and on the quotient $q = |\mathrm{src} / \mathrm{scalar}|$:

| element type | quotient range | result |
|---|---|---|
| `half` | any | exact: the exact remainder of two `half` values is representable in `half`, nothing is rounded |
| `float` | $q < 2^{48}$, `scalar` normal | correctly rounded `fmod` |
| `float` | $q \ge 2^{48}$ | not exact: the second quotient digit can no longer absorb the overshoot of the first |
| integer types | any | exact |

"Correctly rounded" means the exact remainder rounded to nearest even.

Special values of the default algorithm on A5, for `half` and `float` alike:

| x | scalar | result |
|---|---|---|
| $\pm\infty$ | any | NaN |
| finite | $\pm\infty$ | x |
| $\pm 0$ | $\mathrm{scalar} \ne 0$ | $\pm 0$ (sign of x) |
| any | $\pm 0$ | NaN |
| NaN | any | NaN |
| any | NaN | NaN |

Limits of the default algorithm on A5:

- `float`, subnormal scalar ($0 < |\mathrm{scalar}| < 2^{-126}$): the result is NaN.
- `float`, quotient that overflows `float`: the result is NaN.
- `float`, $q \ge 2^{48}$: the result is not exact and can be far from the true remainder.
- The payload of a NaN result is not specified.

`FmodSAlgorithm::HIGH_PRECISION` covers large and overflowing quotients and lifts subnormal divisors; its divisor domain is the one of [high-precision TREM](TREM.md#high-precision-algorithm-trem).

## Constraints

- **Implementation checks (A2A3)**:
    - `dst` and `src` must use the same element type.
    - Supported element types are `float` and `float32_t`.
    - `dst` and `src` must be vector tiles.
    - `dst` and `src` must be row-major.
    - Runtime: `dst.GetValidRow() == src.GetValidRow() > 0` and `dst.GetValidCol() == src.GetValidCol() > 0`.
- **Implementation checks (A5)**:
    - `dst` and `src` must use the same element type.
    - Supported element types are 2-byte or 4-byte types supported by the target implementation (including `half` and `float`).
    - `dst` and `src` must be vector tiles.
    - Static valid bounds must satisfy `ValidRow <= Rows` and `ValidCol <= Cols` for both tiles.
    - Runtime: `dst.GetValidRow() == src.GetValidRow()` and `dst.GetValidCol() == src.GetValidCol()`.
    - The float limits are listed under [Default Algorithm (A5)](#default-algorithm-a5).
- **Division-by-zero**:
    - Behavior is target-defined; the CPU simulator asserts in debug builds.
- **Valid region**:
    - The op uses `dst.GetValidRow()` / `dst.GetValidCol()` as the iteration domain.
- **High Precision Algorithm**
    - Only available on A5, `PrecisionType` option is ignored on A3.

## Examples

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example() {
  using TileT = Tile<TileType::Vec, float, 16, 16>;
  TileT x, out;
  TFMODS(out, x, 3.0f);
}
```

## ASM Form Examples

### Auto Mode

```text
# Auto mode: compiler/runtime-managed placement and scheduling.
%dst = pto.tfmods %src, %scalar : !pto.tile<...>, f32
```

### Manual Mode

```text
# Manual mode: resources must be bound explicitly before issuing the instruction.
# Optional for tile operands:
# pto.tassign %arg0, @tile(0x1000)
# pto.tassign %arg1, @tile(0x2000)
%dst = pto.tfmods %src, %scalar : !pto.tile<...>, f32
```

### PTO Assembly Form

```text
%dst = tfmods %src, %scalar : !pto.tile<...>, f32
# AS Level 2 (DPS)
pto.tfmods ins(%src, %scalar : !pto.tile_buf<...>, f32) outs(%dst : !pto.tile_buf<...>)
```
