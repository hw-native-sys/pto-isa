# TSTORE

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

![TSTORE tile operation](../../figures/isa/TSTORE.svg)

## 简介

将Tile中的数据存储到GlobalTensor (GM)，可选使用原子写入或量化参数。

## 数学语义

符号表示取决于 `GlobalTensor` 的形状/步长和 `Tile` 的布局。概念上（二维视图，带基础偏移量）：

$$ \mathrm{dst}_{r_0 + i,\; c_0 + j} = \mathrm{src}_{i,j} $$

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp` 和 `include/pto/common/constants.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <typename TileData, typename GlobalData, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events);

template <typename TileData, typename GlobalData, AtomicType atomicType, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events);

template <typename TileData, typename GlobalData, AtomicType atomicType = AtomicType::AtomicNone,
          ReluPreMode reluPreMode, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, WaitEvents&... events);

template <typename TileData, typename GlobalData, AtomicType atomicType = AtomicType::AtomicNone,
          ReluPreMode reluPreMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, uint64_t preQuantScalar, WaitEvents&... events);

template <typename TileData, typename GlobalData, typename FpTileData, AtomicType atomicType = AtomicType::AtomicNone,
          ReluPreMode reluPreMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TSTORE(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events);

template <typename TileData, typename GlobalData, typename FpTileData, AtomicType atomicType = AtomicType::AtomicNone,
          ReluPreMode reluPreMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TSTORE_FP(GlobalData& dst, TileData& src, FpTileData& fp, WaitEvents&... events);
```

`TSTORE_FP(...)` 为历史 fp 量化形式保留源码兼容入口，并直接映射到 `TSTORE_IMPL(dst, src, fp)`。
规范同名 `TSTORE(..., fp, ...)` 重载仅在 `FpTileData::Loc == TileType::Scaling` 时参与匹配；
后端实现仍可继续检查额外合法性。

搬出侧 `STPhase` 的取值规则与累加侧不对称：产生该 L0C 结果的 `TMATMUL` 必须已经是
`AccPhase::Final`，即数据已就绪；`STPhase::Final` 用于最后一次搬出并释放 unit flag；
`STPhase::Partial` 只用于同一块 L0C 分多次搬出时的非末次那几条，它不释放 unit flag。
把 `STPhase::Partial` 与 `AccPhase::Partial` 配对会让 fixpipe 等待一个不会到来的标志而挂死。

该规则已在 L0C→L1、L0C→UB、L0C→GM 三条搬出路径上于 Ascend 950PR 仿真测试确认，
其中 `TSTORE` 走的是 L0C→GM 的 `copy_matrix_cc_to_gm`（unit flag 写在 Xt 寄存器而非位置参数），
由 `tstore_acc2gm` 的 `case_vector_quant_uf_multi_drain` 覆盖。

在 Ascend 950PR 板机、CANN 9.2.0 环境下，`tstore_acc2gm` 的 3 个定向用例
（`case38`、`case_vector_quant_uf_final`、`case_vector_quant_uf_multi_drain`）全部通过，max diff 均为 0，
覆盖 per-channel 量化基线、`Final` 和 `Partial` 后接 `Final`。
连同 TEXTRACT、TINSERT 和 TMOV，本轮 24 个定向搬出用例全部上板通过；
该结果仅覆盖所选用例，不代表完整 A5 ST 测试集。

向量量化 `STPhase` 形式仅在存在对应后端实现的目标上暴露
（A2A3、A5、kirin9030、kirin9050 和 CPU 模拟器）。

## L2 cache hint

可选首模板参数 `TStoreL2Hint l2Control`（默认 `NormalFirstVictim`）：

```cpp
TSTORE(dst, src);
TSTORE<TStoreL2Hint::NotAllocClean>(dst, src);
TSTORE<TStoreL2Hint::NotAllocClean, TileData, GlobalData, AtomicType::AtomicAdd>(dst, src);
```

与 `AtomicType` / `STPhase` / `ReluPreMode` 组合时，`TStoreL2Hint` 放在最前。不要在旧重载集的 `TileData` 前插入默认 hint。

支持的 `TStoreL2Hint`：

| 枚举 | 值 | A2/A3 | A5 |
| --- | --- | --- | --- |
| NormalFirstVictim | 0 | 无效果 | 支持 |
| NormalLastVictim | 1 | 无效果 | 支持 |
| NormalPersistent | 2 | 无效果 | 支持 |
| NotAllocClean | 4 | 无效果 | 支持 |

A2/A3 上 L2 hint **无效果**（所有取值均为 no-op；无 store L2 控制）。A5 上表内取值透传给 DMA。CPU / costmodel 忽略。

## 单行 UB 数据写入多行 GM

在 A5 和 A6 上，`TSTORE(dst, src)` 可通过一条 DMA 指令，将 UB 中一行连续的数据
写入形状为 `R × W` 的 ND 目标。每组 `W` 个连续元素写入目标的一行，映射关系为
`dst[i, j] = src[0, i * W + j]`，目标行间的填充区域保持不变。

例如，`src` 包含 32 个连续的 FP32 元素，`output` 指向 GM 中的 8 × 16 矩阵。
在手动和自动模式下，以下操作均写入每行的前 4 列，其余 12 列保持不变。

```cpp
using Source = Tile<TileType::Vec, float, 1, 32>;
using Destination = GlobalTensor<float, Shape<1, 1, 1, 8, 4>, pto::Stride<128, 128, 128, 16, 1>>;

AICORE inline void storeRows(__gm__ float* output, Source& src)
{
    Destination dst(output);
    TSTORE(dst, src);
}
```

- 行数或行宽为零时不发出 DMA。
- 非空目标只有一行时（包括运行时确定行数为 1 的情况），传输宽度为 `src.GetValidCol()`。
  调试版本会检查该值是否等于 `W`。
- 拆分单行时，源 tile 必须是未分形的行主序 `TileType::Vec`，物理行数和静态有效行数均为 1。
  源和目标必须使用相同的、可按字节寻址的元素类型。拆分单行时不支持
  `float4_e1m2x2_t`、`float4_e2m1x2_t` 等打包的 4 位元素类型。UB 物理行的字节数必须是 32 的倍数，
  每组 `W` 个元素占用的空间可以少于 32 字节。
- 写入多行时，目标的前三个维度大小和最后一维的步长均须静态为 1。
  行数、行宽和行步长可以是动态值。
- 非空的多行传输要求 `R * W` 等于 `src.GetValidCol()` 且不超过源的物理列数。
  目标行步长不得小于 `W` 个元素。
  行数和每组的字节数均须在 21 位无符号整数范围内，目标行步长的字节数须在 40 位无符号整数范围内。
- 运行时检测到无效的多行传输时，调试版本触发断言，发布版本跳过 DMA。

## 约束

- **实现检查 （Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品）**:
    - 源tile位置必须是以下之一：`TileType::Vec`、`TileType::Mat`、`TileType::Acc`。
    - 运行时：所有 `dst.GetShape(dim)` 值和 `src.GetValidRow()/GetValidCol()` 必须 `> 0`。
    - 对于源tile位置为 `TileType::Vec` / `TileType::Mat`：
        - `TileData::DType` 必须是以下之一：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、`int64_t`、`uint64_t`、`half`、`bfloat16_t`、`float`。
        - 选择 `AtomicType::AtomicAdd` 时，`GlobalData::DType` 仅支持 `int8_t`、`int16_t`、`int32_t`、`half`、`bfloat16_t` 或 `float`，范围小于上述普通存储 dtype 列表。
        - `sizeof(TileData::DType) == sizeof(GlobalData::DType)`。
        - 布局必须匹配ND/DN/NZ（或特殊情况：`TileData::Rows == 1` 或 `TileData::Cols == 1`）。
      该特殊情况下遍历方式取自 Tile 布局而非 `GlobalTensor` 布局：向量按一次连续搬运写入，不使用另一维的跨距。
      因此 ColMajor 的 `[N, 1]` Tile 经 ND `GlobalTensor` 落盘时占用 `N` 个连续元素，而不是每行跨距一个元素。
        - 对于 `int64_t/uint64_t`，仅支持ND->ND或DN->DN。
    - 对于源tile位置为`TileType::Acc`（包括带量化参数的调用形式和原子写入变体）：
        - 支持的布局转换：NZ2ND、NZ2NZ、NZ2NC1HWC0、NZ2NDC1HWC0。不支持NZ2DN。
        - 目标布局必须是ND、NZ、NC1HWC0或NDC1HWC0。
        - 源数据类型必须是 `int32_t` 或 `float`。
        - 不使用量化时，目标数据类型必须是 `int32_t/float/half/bfloat16_t`。
        - ACC到GM的数据类型支持取决于调用形式：

          | 调用形式 | 源数据类型 | 支持的目标数据类型 |
          | --- | --- | --- |
          | `TSTORE(dst, acc)` | `float` | `float`、`half`、`bfloat16_t` |
          | `TSTORE(dst, acc)` | `int32_t` | `int32_t` |
          | `TSTORE(dst, acc, preQuantScalar)` / `TSTORE(dst, acc, fp)` / `TSTORE_FP(dst, acc, fp)` | `float` | `int8_t`、`uint8_t` |
          | `TSTORE(dst, acc, preQuantScalar)` / `TSTORE(dst, acc, fp)` / `TSTORE_FP(dst, acc, fp)` | `int32_t` | `int8_t`、`uint8_t`、`half` |

          其它未列出的跨类型组合不属于支持范围。

        - 静态形状约束：`1 <= TileData::Cols <= 4095`；如果是ND则 `1 <= TileData::Rows <= 8192`；如果是NZ、NC1HWC0或NDC1HWC0则 `1 <= TileData::Rows <= 65535` 且 `TileData::Cols % 16 == 0`。
        - 运行时：`1 <= src.GetValidCol() <= 4095`。
- **实现检查 (Ascend 950PR/Ascend 950DT)**:
    - 源tile位置必须是 `TileType::Vec` 或 `TileType::Acc`（此目标不支持 `Mat` 存储）。
    - 对于源tile位置为 `TileType::Vec`：
        - `sizeof(TileData::DType) == sizeof(GlobalData::DType)`。
        - `TileData::DType` 必须是以下之一：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、`int64_t`、`uint64_t`、`half`、`bfloat16_t`、`float`、`float8_e4m3_t`、`float8_e5m2_t`、`hifloat8_t`、`float8_e8m0_t`、`float4_e1m2x2_t`、`float4_e2m1x2_t`。
        - 布局必须匹配ND/DN/NZ（或特殊情况：`TileData::Rows == 1` 或 `TileData::Cols == 1`）。
      除上述单行 UB 数据写入多行 GM 的情形外，向量按 Tile 布局一次连续写入，不使用另一维的跨距。
      因此 ColMajor 的 `[N, 1]` Tile 经 ND `GlobalTensor` 落盘时占用 `N` 个连续元素，而不是每行跨距一个元素。
        - 强制执行额外的对齐约束（例如，对于ND，行主序宽度（以字节为单位）必须是32的倍数；对于DN，列主序高度（以字节为单位）必须是32的倍数，但有特殊情况例外）。
    - 对于源tile位置为`TileType::Acc`（包括带量化参数的调用形式和原子写入变体）：
        - 支持的布局转换：NZ2ND、NZ2NZ、NZ2NHWC、NZ2NCHW、NZ2NCDHW。不支持NZ2DN。
        - 目标布局必须是ND、NZ、NHWC、NCHW或NCDHW；源数据类型必须是 `int32_t` 或 `float`。
        - 不使用量化时，目标数据类型必须是 `int32_t/float/half/bfloat16_t`。
        - ACC到GM的数据类型支持取决于调用形式：

          | 调用形式 | 源数据类型 | 支持的目标数据类型 |
          | --- | --- | --- |
          | `TSTORE(dst, acc)` | `float` | `float`、`half`、`bfloat16_t` |
          | `TSTORE(dst, acc)` | `int32_t` | `int32_t` |
          | `TSTORE(dst, acc, preQuantScalar)` / `TSTORE(dst, acc, fp)` / `TSTORE_FP(dst, acc, fp)` | `float` | `int8_t`、`uint8_t`、`half`、`bfloat16_t`、`hifloat8_t`、`float8_e4m3_t`、`float` |
          | `TSTORE(dst, acc, preQuantScalar)` / `TSTORE(dst, acc, fp)` / `TSTORE_FP(dst, acc, fp)` | `int32_t` | `int8_t`、`uint8_t`、`half`、`bfloat16_t` |

          其它未列出的跨类型组合不属于支持范围。

        - 静态形状约束与Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品对于行/列的约束相同；`AtomicAdd` 额外限制目标数据类型为支持的原子类型。
        - A5 `TileType::Vec` 存储的有效区域必须与目标视图匹配：标准 ND 映射要求 `validRow == Shape0 * Shape1 * Shape2 * Shape3` 且 `validCol == Shape4`；DN 要求 `validRow == Shape3` 且 `validCol == Shape0 * Shape1 * Shape2 * Shape4`；NZ 要求 `validRow == Shape2 * Shape3` 且 `validCol == Shape0 * Shape1 * Shape4`。
        - A5 通过 `PTO_ASSERT` 检查这些条件，且断言只在定义 `_DEBUG` 时启用。非 debug 构建会直接把有效尺寸传给 DMA，不会按目标视图边界裁剪写入；调用方必须提供尺寸匹配的目标视图。
- **有效区域**:
    - 实现使用 `src.GetValidRow()` / `src.GetValidCol()` 作为传输大小。
    - A2/A3 后端上，`TileType::Vec` 的 ND/DN/NZ 存储保留 64 位 `GlobalTensor` 元素步长。GM gap 单位为字节；
      超过 `UINT32_MAX` 时，使用 64 位目标偏移逐 burst 搬运。构造大步长表达式时须使用 64 位操作数，
      并确保 GM 存储覆盖所有访问地址。

## 示例

### 自动（Auto）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
void example_auto(__gm__ T* out) {
  using TileT = Tile<TileType::Vec, T, 16, 16>;
  using GShape = Shape<1, 1, 1, 16, 16>;
  using GStride = BaseShape2D<T, 16, 16, Layout::ND>;
  using GTensor = GlobalTensor<T, GShape, GStride, Layout::ND>;

  GTensor gout(out);
  TileT t;
  TSTORE(gout, t);
}
```

### 手动（Manual）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
void example_manual(__gm__ T* out) {
  using TileT = Tile<TileType::Vec, T, 16, 16>;
  using GShape = Shape<1, 1, 1, 16, 16>;
  using GStride = BaseShape2D<T, 16, 16, Layout::ND>;
  using GTensor = GlobalTensor<T, GShape, GStride, Layout::ND>;

  GTensor gout(out);
  TileT t;
  TASSIGN(t, 0x1000);
  TSTORE<TileT, GTensor, AtomicType::AtomicAdd>(gout, t);
}
```
