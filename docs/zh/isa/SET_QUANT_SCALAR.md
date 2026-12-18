# SET_QUANT_SCALAR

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

![SET_QUANT_SCALAR tile operation](../../figures/isa/SET_QUANT_SCALAR.svg)

## 简介

设置标量量化参数（pre-quantization scale），用于后续 `TPUSH` 操作。标量值根据输出数据类型编码到硬件量化配置寄存器中。

对于 8位输出类型（`int8_t` 或 `uint8_t`），符号位会自动编码到配置值的第 46位。

## 数学语义

本指令把一个 FP32 标量 $s$ = `preQuantScalar` 绑定到后续 `TPUSH` 使用的量化配置上。该配置是**逐 Tensor**的：同一个 $s$ 作用于下一次 `TPUSH` 推入的整个 Tile。$s$ 与元素 $x$ 的具体结合方式（缩放方向、舍入、饱和以及寄存器编码）由实现和目标平台定义；8 位输出时符号位位于配置值第 46 位。

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <typename OutType, typename... WaitEvents>
PTO_INST RecordEvent SET_QUANT_SCALAR(float preQuantScalar, WaitEvents &...events);
```

## 约束

- `OutType` 必须是支持的量化输出类型（如 `int8_t`、`uint8_t`、`int16_t`、`bfloat16_t`、`half`）。
- `preQuantScalar` 是一个 FP32 标量值，用于指定预量化缩放因子。
- 该指令必须在消费此配置的 `TPUSH` 指令之前调用。
- 标量值编码到硬件寄存器的具体方式属于实现定义行为。

## 示例

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
AICORE void example_set_quant_scalar()
{
    float preQuantScale = 0.5f;
    SET_QUANT_SCALAR<int8_t>(preQuantScale);
}
```

## 汇编示例（ASM）

当前公开的汇编参考尚未为 `SET_QUANT_SCALAR` 定义稳定的 PTO-AS 写法。设置量化配置时请使用 C++ intrinsic 形式。
