# SET_QUANT_VECTOR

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

![SET_QUANT_VECTOR tile operation](../../figures/isa/SET_QUANT_VECTOR.svg)

## Introduction

Set the vector quantization parameter for subsequent `TPUSH` operations by configuring the hardware FPC register from a Scaling-type tile's address. The tile address is converted to the quantization parameter address format and written to the hardware quantization configuration.

## Math Interpretation

The instruction binds the scale vector held in `fpTile` (a Scaling-type tile) to the quantization configuration consumed by the following `TPUSH`. Unlike `SET_QUANT_SCALAR`, the parameters are **not per-tensor**: the tile carries per-column (per-channel) scales — the CPU ST uses a `Tile<TileType::Scaling, uint64_t, 1, N, ...>` (1×N row-major tile; element `c` corresponds to column `c`). How a tile element maps to a scale entry (row broadcast, layout) and the exact address encoding written to the FPC register are implementation-defined and target-dependent.

## C++ Intrinsic

Declared in `include/pto/common/pto_instr.hpp`:

```cpp
template <typename FpTileData, typename... WaitEvents>
PTO_INST RecordEvent SET_QUANT_VECTOR(FpTileData &fpTile, WaitEvents &...events);
```

## Constraints

- `FpTileData::Loc` must be `TileType::Scaling`. Only Scaling-type tiles are supported as input.
- This instruction must be called before the `TPUSH` instruction that consumes this configuration.
- The tile address encoding into the hardware FPC register is implementation-defined.

## Examples

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_set_quant_vector()
{
    using ScalingTile = Tile<TileType::Scaling, T, 1, 128, BLayout::RowMajor, 1, 128>;
    ScalingTile fpTile;
    TASSIGN(fpTile, 0x0);

    SET_QUANT_VECTOR(fpTile);
}
```

## ASM Form Examples

The current public assembly reference does not define a stable PTO-AS spelling for `SET_QUANT_VECTOR`. Use the C++ intrinsic form for quantization configuration.
