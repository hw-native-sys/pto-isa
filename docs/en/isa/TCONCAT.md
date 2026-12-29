# TCONCAT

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

### Basic Form (3 arguments)

![TCONCAT basic form](../../figures/isa/TCONCAT.svg)

### Indexed Form (5-6 arguments)

![TCONCAT indexed form](../../figures/isa/TCONCAT_idx.svg)

## Introduction

Concatenate two source tiles (`src0` and `src1`) horizontally into a destination tile (`dst`) along the column dimension. Each row of `dst` contains the concatenation of corresponding rows from `src0` and `src1`.

`TCONCAT` is used for:

- Concatenating two tiles along the column axis (horizontal concatenation)
- Joining tiles in attention and transformer architectures (e.g., concatenating KV cache entries)
- Combining partial results from split operations

## Math Interpretation

For each row `i` in the valid region:

$$ \mathrm{dst}_{i, j} = \begin{cases} \mathrm{src0}_{i, j} & \text{if } 0 \le j < \mathrm{validCols0} \\ \mathrm{src1}_{i, j - \mathrm{validCols0}} & \text{if } \mathrm{validCols0} \le j < \mathrm{validCols0} + \mathrm{validCols1} \end{cases} $$

Where `validCols0 = src0.GetValidCol()` and `validCols1 = src1.GetValidCol()`.

## C++ Intrinsic

Declared in `include/pto/common/pto_instr.hpp`:

```cpp
template <typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1, typename... WaitEvents>
PTO_INST RecordEvent TCONCAT(TileDataDst &dst, TileDataSrc0 &src0, TileDataSrc1 &src1, WaitEvents &... events);

template <typename DstTile, typename Src0Tile, typename Src1Tile, typename Src0IdxTile, typename Src1IdxTile, typename... WaitEvents>
PTO_INST RecordEvent TCONCAT(DstTile &dst, Src0Tile &src0, Src1Tile &src1, Src0IdxTile &src0Idx, Src1IdxTile &src1Idx, WaitEvents &... events);

template <typename DstTile, typename Src0Tile, typename Src1Tile, typename DstIdxTile, typename Src0IdxTile, typename Src1IdxTile, typename... WaitEvents>
PTO_INST RecordEvent TCONCAT(DstTile &dst, Src0Tile &src0, Src1Tile &src1, DstIdxTile &dstIdx, Src0IdxTile &src0Idx, Src1IdxTile &src1Idx, WaitEvents &... events);
```

## Constraints

### General constraints / checks

- `TCONCAT` has three overload variants:
    - basic form: `TCONCAT(dst, src0, src1)` - concatenates full valid regions
    - indexed form (5 args): `TCONCAT(dst, src0, src1, src0Idx, src1Idx)` - uses per-row index tiles to specify dynamic byte counts
    - indexed form (6 args): `TCONCAT(dst, src0, src1, dstIdx, src0Idx, src1Idx)` - also outputs the concatenated byte count per row
- All tiles must have `TileType::Vec` (vector tiles)
- All tiles must use row-major layout (`isRowMajor == true`)

### Shape constraints

- Basic form:
    - `dst.GetValidRow() == src0.GetValidRow() == src1.GetValidRow()`
    - A2A3: `src0.GetValidCol() + src1.GetValidCol() <= TileDataDst::Cols` (total columns must not exceed dst physical capacity)
    - A5: `dst.GetValidCol() == src0.GetValidCol() + src1.GetValidCol()` (total columns must equal dst valid columns)
- Indexed form:
    - Same row count constraints as basic form
    - For each row, the first index element is a byte count. The implementation divides it by the index element size to obtain the source column count, then clips the concatenated result to `dst.GetValidCol()`.
    - `dstIdx.GetValidCol() == 1` for the 6-argument form. Each output element stores the clipped concatenated column count in bytes.

### A2/A3 indexed-form implementation behavior

- Full vector repeats and the remaining masked tail are copied separately.
- Full-repeat `vcopy` transfers exceeding the hardware `REPEAT_MAX` (255) limit are automatically split into chunks of at most 255 repeats.
- When a source count is smaller than one vector repeat, the row is copied entirely by the masked-tail path.
- A full-repeat `vcopy` is issued only when its repeat count is greater than zero; a zero full-repeat count is skipped.

### Data type constraints

- Supported element types: `int8_t`, `uint8_t`, `int16_t`, `uint16_t`, `int32_t`, `uint32_t`, `half`, `bfloat16_t`, `float`
- Source and destination tiles must have identical element type
- Index tiles must use integer types (`int8_t`, `uint8_t`, `int16_t`, `uint16_t`, `int32_t`, `uint32_t`)

### A5 implementation checks

- All tiles must be `TileType::Vec`
- All tiles must be row-major layout
- `validRows` must not exceed the physical tile rows for any operand
- Index tiles (if provided) must satisfy type compatibility checks

## Examples

### Auto Mode

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_auto() {
    using TileT = Tile<TileType::Vec, float, 16, 32>;
    TileT src0(16, 16);
    TileT src1(16, 16);
    TileT dst(16, 32);

    TCONCAT(dst, src0, src1);
}
```

### Manual Mode

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_manual() {
    using TileT = Tile<TileType::Vec, half, 16, 64, BLayout::RowMajor, 16, 64>;
    TileT src0, src1, dst;

    TASSIGN(src0, 0x1000);
    TASSIGN(src1, 0x2000);
    TASSIGN(dst, 0x3000);

    src0.SetValidRegion(16, 32);
    src1.SetValidRegion(16, 32);

    TCONCAT(dst, src0, src1);
}
```

### Indexed Form Example

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_indexed() {
    using TileT = Tile<TileType::Vec, float, 16, 64>;
    using IdxTileT = Tile<TileType::Vec, int32_t, 16, 1>;

    TileT src0(16, 32);
    TileT src1(16, 32);
    TileT dst(16, 64);
    IdxTileT src0Idx, src1Idx;

    TCONCAT(dst, src0, src1, src0Idx, src1Idx);
}
```

## Related Instructions

- [TINSERT](TINSERT.md) - Insert a sub-tile into a destination tile at specified offset
- [TEXTRACT](TEXTRACT.md) - Extract a sub-tile from a source tile
- [TRESHAPE](TRESHAPE.md) - Reinterpret a tile as another tile type/shape
