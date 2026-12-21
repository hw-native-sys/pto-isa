# SET_QUANT_VECTOR

## 产品支持情况<a name="section73648168211"></a>

<!-- npu="950" id1 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3系列产品：支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2系列产品：支持
<!-- end id3 -->


## 指令示意图

![SET_QUANT_VECTOR tile operation](../../figures/isa/SET_QUANT_VECTOR.svg)

## 简介

设置向量量化参数，用于后续 `TPUSH` 操作。通过将 Scaling 类型 Tile 的地址转换为量化参数地址格式并写入硬件 FPC 寄存器，完成量化配置。

## 数学语义

本指令把 `fpTile`（Scaling 类型 Tile）中保存的缩放向量绑定到后续 `TPUSH` 使用的量化配置上。与 `SET_QUANT_SCALAR` 不同，参数**不是逐 Tensor**的：Tile 携带逐列（逐通道）的缩放值——CPU ST 使用的是 `Tile<TileType::Scaling, uint64_t, 1, N, ...>`（1×N 行主序 Tile，第 `c` 个元素对应第 `c` 列）。Tile 元素到缩放项的具体映射（行广播、布局）以及写入 FPC 寄存器的地址编码方式，由实现和目标平台定义。

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <typename FpTileData, typename... WaitEvents>
PTO_INST RecordEvent SET_QUANT_VECTOR(FpTileData &fpTile, WaitEvents &...events);
```

## 约束

- `FpTileData::Loc` 必须为 `TileType::Scaling`。仅支持 Scaling 类型的 Tile 作为输入。
- 该指令必须在消费此配置的 `TPUSH` 指令之前调用。
- Tile 地址编码到硬件 FPC 寄存器的具体方式属于实现定义行为。

## 示例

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

## 汇编示例（ASM）

当前公开的汇编参考尚未为 `SET_QUANT_VECTOR` 定义稳定的 PTO-AS 写法。设置量化配置时请使用 C++ intrinsic 形式。
