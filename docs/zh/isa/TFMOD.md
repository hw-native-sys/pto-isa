# TFMOD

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

![TFMOD tile operation](../../figures/isa/TFMOD.svg)

## 简介

两个 Tile 的逐元素余数，余数符号与被除数相同。

## 数学语义

对每个元素 `(i, j)` 在有效区域内：

$$\mathrm{dst}_{i,j} = \mathrm{fmod}(\mathrm{src0}_{i,j}, \mathrm{src1}_{i,j})$$

## 汇编语法

同步形式：

```text
%dst = tfmod %src0, %src1 : !pto.tile<...>
```

### AS Level 1（SSA）

```text
%dst = pto.tfmod %src0, %src1 : !pto.tile<...>
```

### AS Level 2（DPS）

```text
pto.tfmod ins(%src0, %src1 : !pto.tile_buf<...>) outs(%dst : !pto.tile_buf<...>)
```

## C++ 内建接口

声明于 `include/pto/common/pto_instr.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <auto PrecisionType = FmodAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc0, typename TileDataSrc1,
          typename... WaitEvents>
PTO_INST RecordEvent TFMOD(TileDataDst &dst, TileDataSrc0 &src0, TileDataSrc1 &src1, WaitEvents &... events);
```

`PrecisionType`可指定以下值：

* `FmodAlgorithm::DEFAULT`：普通算法，速度快但精度较低。
* `FmodAlgorithm::HIGH_PRECISION`：高精度算法，速度较慢，仅支持`float`类型。

## 默认算法（A5）

`FmodAlgorithm::DEFAULT` 对两个操作数取绝对值，用向零截断的数字逐位剥离商，最后恢复被除数的符号。`half` 操作数在求各位数字时扩展为 `float`。精度取决于元素类型和商 $q = |\mathrm{src0} / \mathrm{src1}|$：

| 元素类型 | 商的范围 | 结果 |
|---|---|---|
| `half` | 任意 | 精确：两个 `half` 值的精确余数可由 `half` 表示，不做任何舍入 |
| `float` | $q < 2^{48}$，`src1` 为正规数 | 正确舍入的 `fmod` |
| `float` | $q \ge 2^{48}$ | 不精确：第二个商数字已无法吸收第一个数字的过冲 |
| `int16_t`、`uint16_t`、`int32_t`、`uint32_t` | 任意 | 精确 |

“正确舍入”指精确余数按就近偶数舍入。

默认算法在 A5 上的特殊值（`half` 与 `float` 相同）：

| x | y | 结果 |
|---|---|---|
| $\pm\infty$ | 任意 | NaN |
| 有限值 | $\pm\infty$ | x |
| $\pm 0$ | $y \ne 0$ | $\pm 0$（符号同 x） |
| 任意 | $\pm 0$ | NaN |
| NaN | 任意 | NaN |
| 任意 | NaN | NaN |

默认算法在 A5 上的限制：

- `float`，次正规除数（$0 < |y| < 2^{-126}$）：结果为 NaN。
- `float`，商溢出 `float`：结果为 NaN。
- `float`，$q \ge 2^{48}$：结果不精确，可能远离真实余数。
- NaN 结果的载荷未作规定。

`FmodAlgorithm::HIGH_PRECISION` 覆盖大商与溢出的商，并对次正规除数做提升；其除数域与 [TREM 高精度算法](TREM.md#高精度算法trem) 相同。

## 高精度算法（TFMOD）

`FmodAlgorithm::HIGH_PRECISION` 仅在 A5 上对 `float` 有效；A2/A3 忽略 `PrecisionType`。它运行与 [TREM 高精度算法](TREM.md#高精度算法trem) 相同的逐位剥离核心，只是商向零截断而非向下取整，因此该章节的除数域在此同样适用。

## 约束

- 该操作在 `dst.GetValidRow()` / `dst.GetValidCol()` 上迭代。
- **实现检查 (A5)**:
    - `TileData::DType` 必须是以下之一：`half`，`float`，`int16_t`，`uint16_t`，`int32_t`，`uint32_t`。
    - Tile布局必须是行主序（`TileData::isRowMajor`）。
    - 运行时：`src0`、`src1` 和 `dst` tiles应具有相同的 `validRow/validCol`。
    - `float` 的限制见[默认算法（A5）](#默认算法a5)。
- 除零行为由目标定义；CPU 模拟器在调试构建中会断言。

## 示例

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example() {
  using TileT = Tile<TileType::Vec, int32_t, 16, 16>;
  TileT out, a, b;
  TFMOD(out, a, b);
}
```

## 汇编示例（ASM）

### 自动模式

```text
# 自动模式：由编译器/运行时负责资源放置与调度。
%dst = pto.tfmod %src0, %src1 : !pto.tile<...>
```

### 手动模式

```text
# 手动模式：先显式绑定资源，再发射指令。
# 可选（当该指令包含 tile 操作数时）：
# pto.tassign %arg0, @tile(0x1000)
# pto.tassign %arg1, @tile(0x2000)
%dst = pto.tfmod %src0, %src1 : !pto.tile<...>
```

### PTO 汇编形式

```text
%dst = tfmod %src0, %src1 : !pto.tile<...>
# AS Level 2 (DPS)
pto.tfmod ins(%src0, %src1 : !pto.tile_buf<...>) outs(%dst : !pto.tile_buf<...>)
```
