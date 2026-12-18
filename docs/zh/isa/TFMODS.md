# TFMODS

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

![TFMODS tile operation](../../figures/isa/TFMODS.svg)

## 简介

与标量的逐元素余数：`fmod(src, scalar)`。

## 数学语义

对每个元素 `(i, j)` 在有效区域内：

$$\mathrm{dst}_{i,j} = \mathrm{fmod}(\mathrm{src}_{i,j}, \mathrm{scalar})$$

## 汇编语法

同步形式：

```text
%dst = tfmods %src, %scalar : !pto.tile<...>, f32
```

### AS Level 1（SSA）

```text
%dst = pto.tfmods %src, %scalar : !pto.tile<...>, f32
```

### AS Level 2（DPS）

```text
pto.tfmods ins(%src, %scalar : !pto.tile_buf<...>, f32) outs(%dst : !pto.tile_buf<...>)
```

## C++ 内建接口

声明于 `include/pto/common/pto_instr.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <auto PrecisionType = FmodSAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc,
          typename... WaitEvents>
PTO_INST RecordEvent TFMODS(TileDataDst &dst, TileDataSrc &src, typename TileDataSrc::DType scalar,
                            WaitEvents &...events);
```

`PrecisionType`可指定以下值：

* `FmodSAlgorithm::DEFAULT`：普通算法，速度快但精度较低。
* `FmodSAlgorithm::HIGH_PRECISION`：高精度算法，速度较慢，仅支持`float`类型。

## 默认算法（A5）

`FmodSAlgorithm::DEFAULT` 对标量的处理与 TFMOD 对张量除数的处理完全相同：对两个操作数取绝对值，用向零截断的数字逐位剥离商，最后恢复被除数的符号。`half` 操作数在求各位数字时扩展为 `float`。精度取决于元素类型和商 $q = |\mathrm{src} / \mathrm{scalar}|$：

| 元素类型 | 商的范围 | 结果 |
|---|---|---|
| `half` | 任意 | 精确：两个 `half` 值的精确余数可由 `half` 表示，不做任何舍入 |
| `float` | $q < 2^{48}$，`scalar` 为正规数 | 正确舍入的 `fmod` |
| `float` | $q \ge 2^{48}$ | 不精确：第二个商数字已无法吸收第一个数字的过冲 |
| 整数类型 | 任意 | 精确 |

“正确舍入”指精确余数按就近偶数舍入。

默认算法在 A5 上的特殊值（`half` 与 `float` 相同）：

| x | scalar | 结果 |
|---|---|---|
| $\pm\infty$ | 任意 | NaN |
| 有限值 | $\pm\infty$ | x |
| $\pm 0$ | $\mathrm{scalar} \ne 0$ | $\pm 0$（符号同 x） |
| 任意 | $\pm 0$ | NaN |
| NaN | 任意 | NaN |
| 任意 | NaN | NaN |

默认算法在 A5 上的限制：

- `float`，次正规标量（$0 < |\mathrm{scalar}| < 2^{-126}$）：结果为 NaN。
- `float`，商溢出 `float`：结果为 NaN。
- `float`，$q \ge 2^{48}$：结果不精确，可能远离真实余数。
- NaN 结果的载荷未作规定。

`FmodSAlgorithm::HIGH_PRECISION` 覆盖大商与溢出的商，并对次正规除数做提升；其除数域与 [TREM 高精度算法](TREM.md#高精度算法trem) 相同。

## 约束

- **实现检查 (A2A3)**:
    - `dst` 和 `src` 必须使用相同的元素类型。
    - 支持的元素类型为 `float` 和 `float32_t`。
    - `dst` 和 `src` 必须是向量 Tile。
    - `dst` 和 `src` 必须是行主序。
    - 运行时：`dst.GetValidRow() == src.GetValidRow() > 0` 且 `dst.GetValidCol() == src.GetValidCol() > 0`。
- **实现检查 (A5)**:
    - `dst` 和 `src` 必须使用相同的元素类型。
    - 支持的元素类型为目标实现支持的 2字节或 4字节类型（包括 `half` 和 `float`）。
    - `dst` 和 `src` 必须是向量 Tile。
    - 两个 Tile 的静态有效边界都必须满足 `ValidRow <= Rows` 且 `ValidCol <= Cols`。
    - 运行时：`dst.GetValidRow() == src.GetValidRow()` 且 `dst.GetValidCol() == src.GetValidCol()`。
    - `float` 的限制见[默认算法（A5）](#默认算法a5)。
- **除零**:
    - 行为由目标定义；CPU 模拟器在调试构建中会断言。
- **有效区域**:
    - 该操作使用 `dst.GetValidRow()` / `dst.GetValidCol()` 作为迭代域。
- **高精度算法**
    - 仅在A5上有效，`PrecisionType`选项A3上将被忽略。

## 示例

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example() {
  using TileT = Tile<TileType::Vec, float, 16, 16>;
  TileT x, out;
  TFMODS(out, x, 3.0f);
}
```

## 汇编示例（ASM）

### 自动模式

```text
# 自动模式：由编译器/运行时负责资源放置与调度。
%dst = pto.tfmods %src, %scalar : !pto.tile<...>, f32
```

### 手动模式

```text
# 手动模式：先显式绑定资源，再发射指令。
# 可选（当该指令包含 tile 操作数时）：
# pto.tassign %arg0, @tile(0x1000)
# pto.tassign %arg1, @tile(0x2000)
%dst = pto.tfmods %src, %scalar : !pto.tile<...>, f32
```

### PTO 汇编形式

```text
%dst = tfmods %src, %scalar : !pto.tile<...>, f32
# AS Level 2 (DPS)
pto.tfmods ins(%src, %scalar : !pto.tile_buf<...>, f32) outs(%dst : !pto.tile_buf<...>)
```
