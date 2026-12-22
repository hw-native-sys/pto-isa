# MGATHER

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

![MGATHER tile operation](../../figures/isa/MGATHER.svg)

## 简介

`MGATHER` 从 GM `GlobalTensor` 中收集数据到片上 Tile。操作模式通过 `Coalesce` 模板参数显式选择：

- **`Coalesce::Row`**（默认）——从 `table[idx[r], :]` 收集整行到 `dst[r, :]`。索引tile是1-D形式（`[1, R]` 行主序；Ascend 950PR/Ascend 950DT上也支持 `[R, 1]` 列主序）。允许 `R = 1`。
- **`Coalesce::Elem`** ——通过 `idx[R, C]` 从一维化 `table` 收集元素到 `dst[R, C]`。索引tile必须与目标具有相同的有效形状。允许退化的 `(1, 1)` 情况。

越界处理通过 `GatherOOB` 模板参数选择。`MGATHER` 没有原子或冲突策略：每个目标槽有唯一的源索引，因此不会发生冲突。

目标也可以是 **L1 / cube `TileType::Mat` tile（NZ布局）**（索引以GM tensor形式提供）。此GM → L1路径（支持 `Coalesce::Row` 和 `Coalesce::Elem`，适用于Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品和Ascend 950PR/Ascend 950DT）见下方 [GM → L1 Gather（TileType::Mat目标）](#gm-l1-gather) 章节。

按目标分发摘要：

- **CPU模拟器** ——纯C++参考实现。遍历 `validRow * validCol` 并读取 `table[idx[i, j]]`（Elem语义）；CPU sim没有单独的Row coalesce路径。
- **Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品VEC-CORE** ——标量pipe驱动的单线程 / MTE2遍历。Row模式每行通过 `tablePtr + safeIdx * tableRowStride` 发出一次宽 `copy_gm_to_ubuf_align_b*` DMA；Elem模式每元素执行标量GM→UB拷贝。支持ND-GM与ND-UB以及NZ-GM与NZ-UB tile配对。
- **Ascend 950PR/Ascend 950DT SIMT** ——通过 `cce::async_invoke` 以 `dim3{32, 32}`（1024线程）进行SIMT启动。Row模式使用warp并行通道读取；Elem模式将每个通道映射到一个元素。Row内核将GM table视为打包ND（行步长 = `validCols`）；`MGatherCheck` 在编译时强制 `GlobalTable::staticShape[4] == TileDst::ValidCol`。Ascend 950PR/Ascend 950DT不支持NZ块步长布局。退化的Elem `(1, 1)` 情况绕过SIMT启动，在AIV向量核心上运行 `MGatherScalarImpl`。
- **Ascend 950PR/Ascend 950DT MTE2** ——在手动和自动模式下均可使用[行索引、字节偏移或 DMA 行对元数据](#a5-dma)驱动向量核上的拷贝。

## 数学语义

### Row Coalesce（`Coalesce::Row`）

目标 `dst[R, C]`，索引 `idx[1, R]`（Ascend 950PR/Ascend 950DT上也为 `idx[R, 1]`），表 `table[TableRows, C]`：

$$ \mathrm{dst}_{r, j} = \mathrm{table}_{\mathrm{idx}_{r},\; j} \quad\text{for } 0 \le r < R,\; 0 \le j < C $$

### Element Coalesce（`Coalesce::Elem`）

目标 `dst[R, C]`，索引 `idx[R, C]`（与 `dst` 相同有效形状），一维表长度为 `TableSize`：

$$ \mathrm{dst}_{r, c} = \mathrm{table}[\mathrm{idx}_{r, c}] \quad\text{for } 0 \le r < R,\; 0 \le c < C $$

### 越界行为

```cpp
enum class GatherOOB : uint8_t {
    Undefined = 0,  // 不检查边界；调用者保证索引有效
    Clamp     = 1,  // 将索引限制到 capacity - 1
    Wrap      = 2,  // 索引模 capacity
    Zero      = 3   // OOB 返回零；界内索引正常加载
};
```

[GM → UB DMA 形式](#a5-dma)仅支持 `GatherOOB::Undefined`。

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`（公共分发层）：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

<!-- public-api -->
```cpp
template <typename TileDst, typename GlobalData, typename TileInd, typename... WaitEvents>
PTO_INST RecordEvent MGATHER(TileDst &dst, GlobalData &src, TileInd &indexes, WaitEvents &... events);
```
<!-- end-public-api -->

在内核中调用公共 `MGATHER` 分发接口。各平台的实现入口见[后端实现签名](#后端实现签名)。

- GM → UB 支持 `MGATHER<CMode>` 和 `MGATHER<CMode, Mode>`。Atlas A2/A3 还支持 `MGATHER<CMode, Mode, Sync>`。
- [Ascend 950PR/Ascend 950DT GM → UB DMA](#a5-dma) 使用 `MGATHER<Coalesce::Row, GatherOOB::Undefined, Mode>`，其中 `Mode` 为 `GatherMode` 枚举值。第四个模板参数可选，手动模式下的 `DmaVector` 用它指定 `OffsetSyncEventId`（默认 `EVENT_ID0`），`DmaPaired` 用它指定 `AllActive`（默认 `false`）。
- GM → L1 支持 `MGATHER<CMode>` 和 `MGATHER<CMode, Mode>`。Row 使用三个操作数。Elem 的第四个操作数为 GM 工作区，在 Ascend 950PR/Ascend 950DT 上还支持 `MGATHER<CMode, Mode, Exec>`。

### 参数（公共分发层）

- `dst` — 目标 tile：GM → UB 时为 UB `Tile`（`TileType::Vec`），GM → L1 时为 L1 `Mat` tile。
- `src` — 源 GM `GlobalTensor`。`GlobalTensor::DType` 必须是 `__gm__ T`，与目标元素类型匹配。
- `indexes` — GM → UB 使用 UB 索引 tile，GM → L1 使用 GM 索引张量。
- `idx` — GM → UB DMA 形式的第三个操作数。`DmaScalar` 从 UB 或 GM 读取行索引，`DmaVector` 从 UB 读取行索引。`DmaOffsets` 和 `DmaPaired` 分别从 UB 读取字节偏移和行对描述符。
- `tmp` — `DmaVector` 必需的第四个操作数，使用 `int64_t` 类型的 UB tile 存放计算得到的偏移。
- `scratch` — 仅 GM → L1 Elem 使用的 GM `GlobalTensor` 工作区。
- `events`（`WaitEvents&...`）— GM → UB 可选的依赖事件。用生产者返回的 `RecordEvent` 初始化各个 `Event<SrcOp, DstOp>` 并传给 `MGATHER`。分发器等待这些事件并返回供下游使用的 `RecordEvent`。

### 枚举

```cpp
enum class Coalesce : uint8_t {
    Row  = 0,  // dst[r, :] = table[idx[r], :]   （长度为 R 的 1-D 索引）
    Elem = 1   // dst[i, j] = table[idx[i, j]]   （idx 形状 == dst 形状）
};

enum class GatherOOB : uint8_t {
    Undefined = 0,
    Clamp     = 1,
    Wrap      = 2,
    Zero      = 3
};
```

## 后端实现签名

以下是各后端头文件中的 `PTO_INTERNAL` 入口。它们**不属于公共 API**，可能随实现变化；列出来是为了让上面的行为能追溯到代码。形参使用后端拼写（`table`、`indices`）。

### Atlas A2/A3 形式（`include/pto/npu/a2a3/MGather.hpp`）

```cpp
template <Coalesce Mode = Coalesce::Row, GatherOOB Oob = GatherOOB::Undefined,
          GatherSync Sync = GatherSync::Default,
          typename DstTile, typename GlobalTable, typename IdxTile>
PTO_INTERNAL void MGATHER_IMPL(DstTile& dst, GlobalTable& table, IdxTile& indices);
```

4 操作数重载（Elem 模式、GM → L1）：

```cpp
template <Coalesce Mode = Coalesce::Elem, GatherOOB Oob = GatherOOB::Undefined,
          typename DstTile, typename GlobalTable, typename IdxSrc, typename GlobalScratch>
PTO_INTERNAL void MGATHER_IMPL(DstTile& dst, GlobalTable& table, IdxSrc& indices,
                               GlobalScratch& scratch);
```

### Ascend 950PR/Ascend 950DT形式（`include/pto/npu/a5/MGather.hpp`）

对于 GM → UB，以下签名使用 SIMT 路径。[DMA 形式](#a5-dma)分发到 `MGATHER_DMA_IMPL`。

```cpp
template <Coalesce Mode = Coalesce::Row, GatherOOB Oob = GatherOOB::Undefined,
          typename TileDst, typename GlobalTable, typename TileIdx>
PTO_INTERNAL void MGATHER_IMPL(TileDst& dst, GlobalTable& table, TileIdx& indices);
```

4 操作数重载（Elem 模式、GM → L1）：

```cpp
template <Coalesce Mode = Coalesce::Elem, GatherOOB Oob = GatherOOB::Undefined,
          typename TileDst, typename GlobalTable, typename IdxSrc, typename GlobalScratch>
PTO_INTERNAL void MGATHER_IMPL(TileDst& dst, GlobalTable& table, IdxSrc& indices,
                               GlobalScratch& scratch);

template <Coalesce Mode, GatherOOB Oob, GatherExec Exec,
          typename TileDst, typename GlobalTable, typename IdxSrc, typename GlobalScratch>
PTO_INTERNAL void MGATHER_IMPL(TileDst& dst, GlobalTable& table, IdxSrc& indices,
                               GlobalScratch& scratch);
```

### 参数（后端形式）

- `dst` —UB目标tile（`TileType::Vec`）；形状 `[R, C]`。
- `table` —源GM `GlobalTensor`。`GlobalTensor::DType` 必须是 `__gm__ T`，与目标元素类型匹配。
- `indices` —UB索引tile（`TileType::Vec`）。
- `Mode` — `Coalesce` 值（`Row` 或 `Elem`）。作为第一个模板参数，操作模式在调用点始终显式指定。
- `Oob` — `GatherOOB` 值，用于越界处理。
- `Sync`（仅 Atlas A2/A3）— `GatherSync` 值，指定 pipe 握手模式。

## 约束

### Tile约束（CPU）

**支持的数据类型：**

- `dst` / `src` 元素类型必须是以下之一：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、`half`、`bfloat16_t`、`float`。
- 在AICore目标上（CPU模拟器以 `__CCE_AICORE__` 编译时），还支持 `float8_e4m3_t` 和 `float8_e5m2_t`。
- `indexes` 元素类型必须是 `int32_t` 或 `uint32_t`。

**Tile与内存类型：**

- `dst` 必须是向量Tile（`TileType::Vec`）。
- `indexes` 必须是向量Tile（`TileType::Vec`）。
- `dst` 和 `indexes` 必须使用行主序布局（`BLayout::RowMajor + SLayout::NoneBox`）。
- `src` 必须是位于GM内存中的 `GlobalTensor`。
- `src` 必须使用 `Layout::ND`。

**形状约束：**

- `dst.Rows == indexes.Rows`。
- `indexes` 的形状必须为 `[1, N]`（按行gather）或 `[N, M]`（按元素gather）。
- `dst` 行宽必须满足32字节对齐，即 `dst.Cols * sizeof(T)` 必须是32的倍数。
- `src` 的静态shape必须满足 `Shape<1, 1, 1, TableRows, RowWidth>`。

### Tile约束（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品）

**支持的数据类型：**

- `dst` / `src` 元素类型必须是以下之一：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、`half`、`bfloat16_t`。Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品不支持 `float8_e4m3_t`、`float8_e5m2_t`、`hifloat8_t`。
- `indexes` 元素类型必须是 `int32_t` 或 `uint32_t`。

**Tile与内存类型：**

- `dst` 必须是向量Tile（`TileDst::Loc == TileType::Vec`）。
- `indexes` 必须是向量Tile（`TileIdx::Loc == TileType::Vec`）。
- 索引tile **始终** 是 `BLayout::RowMajor + SLayout::NoneBox`（ND），无论表布局如何。
- `src` 必须是位于GM内存中的 `GlobalTensor`；`GlobalTable::DType == __gm__ T`。
- 目标tile的bulk + sub布局必须与表布局精确配对：
    - `GlobalTable::layout == Layout::ND` ⇒ `TileDst` 是 `BLayout::RowMajor + SLayout::NoneBox`。
    - `GlobalTable::layout == Layout::NZ` ⇒ `TileDst` 是 `BLayout::ColMajor + SLayout::RowMajor + SFractalSize == TileConfig::fractalABSize`（= 512Byte）。

**形状约束：**

- 填充后的 `TileDst::Cols * sizeof(T)` 必须在两种布局中均为32字节对齐。`ValidRow` / `ValidCol` 不受此规则约束。
- 对于 `Coalesce::Row`：`TileIdx::ValidRow == 1` 且 `TileIdx::ValidCol == TileDst::ValidRow`。
- 对于 `Coalesce::Elem`：`TileIdx::ValidRow == TileDst::ValidRow` 且 `TileIdx::ValidCol == TileDst::ValidCol`。
- 两种模式均要求 `TileDst::ValidRow >= 1` 且 `TileDst::ValidCol >= 1`。
- NZ表额外要求 `GlobalTable::staticShape[3] == FRACTAL_NZ_ROW`（= 16）、`GlobalTable::staticShape[4] == C0_SIZE_BYTE / sizeof(T)`（= 32Byte / 元素宽度）、`TileDst::Cols % (C0_SIZE_BYTE / sizeof(T)) == 0` 且 `TileDst::Rows % FRACTAL_NZ_ROW == 0`。

### Tile约束（Ascend 950PR/Ascend 950DT SIMT）

**支持的数据类型：**

- `dst` / `src` 元素类型必须是以下之一：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、`half`、`bfloat16_t`、`float`。在 `__CCE_AICORE__` 构建中还包含 `hifloat8_t`、`float8_e4m3_t`、`float8_e5m2_t`。
- `indexes` 元素类型必须是 `int32_t` 或 `uint32_t`。

**Tile与内存类型：**

- `dst` 必须是向量Tile（`TileDst::Loc == TileType::Vec`）。
- `indexes` 必须是向量Tile（`TileIdx::Loc == TileType::Vec`）。
- SIMT内核对UB tile的布局无感知：每次UB读写均通过 `tile_offset_2d<TileX>(r, c)`，因此 `TileDst` 可以为 `BLayout::RowMajor` 或 `BLayout::ColMajor`（搭配 `SLayout::NoneBox`）。
- `src` 必须是位于GM内存中的 `GlobalTensor`；`GlobalTable::DType == __gm__ T`。
- **GM表布局：仅 `Layout::ND`。** Ascend 950PR/Ascend 950DT SIMT内核将GM寻址为扁平行主序缓冲区，行步长硬编码为 `validCols`；`MGatherCheck` 强制 `GlobalTable::staticShape[4] == TileDst::ValidCol`，因此表不能有任何行间填充。

**形状约束：**

- 填充后的 `TileDst::Cols * sizeof(T)`（RowMajor）或 `TileDst::Rows * sizeof(T)`（ColMajor）必须32字节对齐。
- 对于 `Coalesce::Row`：索引tile的有效形状为 `[1, R]`（`BLayout::RowMajor`）**或** `[R, 1]`（`BLayout::ColMajor`）。
- 对于 `Coalesce::Elem`：`TileIdx::ValidRow == TileDst::ValidRow` 且 `TileIdx::ValidCol == TileDst::ValidCol`。`TileIdx` 的 `BLayout` 与 `TileDst` 无关。
- 两种模式均要求 `TileDst::ValidRow >= 1` 且 `TileDst::ValidCol >= 1`。Elem模式中退化的 `(1, 1)` 形状绕过SIMT启动。

### 动态运行时形状（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品和 Ascend 950PR/Ascend 950DT SIMT）

`MGATHER` 同时接受编译时和运行时动态形状：

- `Tile<…, RowMask, ColMask>` 中 `RowMask == -1` 及/或 `ColMask == -1` 将运行时有效范围存储在tile对象中；实现通过 `dst.GetValidRow()` / `dst.GetValidCol()` 读取。
- `Shape<S0, S1, S2, S3, S4>` / `Stride<…>` 中一个或多个 `-1` 条目使用运行时尺寸构造；实现通过 `table.GetShape(GlobalTensorDim::DIM_*)` 读取。

`MGatherCheck` 中的静态断言以 `if constexpr (DIM > 0)` 为门控，仅对编译时已知维度生效。

示例：

```cpp
constexpr auto kPadCols = 16;
using DstTileT    = Tile<TileType::Vec, float,    1, kPadCols, BLayout::RowMajor, -1, -1>;
using IdxTileT    = Tile<TileType::Vec, int32_t,  1, kPadCols, BLayout::RowMajor, -1, -1>;
using TableShape  = Shape<1, 1, 1, -1, -1>;
using TableStride = Stride<1, 1, 1, -1, -1>;

int64_t validCols = 9, d3 = 3, d4 = 10, srcStride3 = 10;
TableShape  tableShape(d3, d4);
TableStride tableStride(srcStride3, (int64_t)1);
GlobalTensor<float, TableShape, TableStride> tableGM(srcGm, tableShape, tableStride);

DstTileT dstTile(1, validCols);
IdxTileT idxTile(1, validCols);
TASSIGN(dstTile, dstUbOffsetBytes);
TASSIGN(idxTile, idxUbOffsetBytes);

MGATHER<Coalesce::Elem, GatherOOB::Undefined>(dstTile, tableGM, idxTile);
```

## 模式匹配

Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品和Ascend 950PR/Ascend 950DT上模式是**显式的**，不会自动检测。`MGatherCheck` 中的静态断言根据所选的 `Coalesce` 值验证提供的tile形状：

```text
A2/A3:
  Coalesce::Row  : Idx.ValidRow == 1 && Idx.ValidCol == Dst.ValidRow
  Coalesce::Elem : Idx.ValidRow == Dst.ValidRow && Idx.ValidCol == Dst.ValidCol

A5 SIMT:
  Coalesce::Row  : (Idx.ValidRow == 1 && Idx.ValidCol == Dst.ValidRow) ||
                   (Idx.ValidRow == Dst.ValidRow && Idx.ValidCol == 1)
  Coalesce::Elem : (Idx.ValidRow == Dst.ValidRow) && (Idx.ValidCol == Dst.ValidCol)
```

通过 `GatherMode` 模板参数选择 [DMA 行收集](#a5-dma)。

## 布局支持

| Tile / Tensor | CPU | Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品 | Ascend 950PR/Ascend 950DT SIMT |
|---------------|-----|-------|----|
| `TileDst` (UB) —ND | `BLayout::RowMajor + SLayout::NoneBox` only | `BLayout::RowMajor + SLayout::NoneBox` | `BLayout::RowMajor` 或 `ColMajor`，`SLayout::NoneBox` |
| `TileDst` (UB) —NZ | 不支持 | `BLayout::ColMajor + SLayout::RowMajor + SFractalSize == 512` | **不支持** |
| `TileIdx` (UB) —Row | 行主序（Cols必须等于1） | `[1, R]` `BLayout::RowMajor + SLayout::NoneBox` | `[1, R]` `RowMajor` **或** `[R, 1]` `ColMajor` |
| `TileIdx` (UB) —Elem | `BLayout::RowMajor + SLayout::NoneBox` | `[R, C]` `BLayout::RowMajor + SLayout::NoneBox` | 任意 `BLayout`，与 `TileDst` 无关 |
| `GlobalTable` (GM) —ND | `Layout::ND` only | `Layout::ND`（线性连续寻址） | `Layout::ND` only；Row模式硬编码 `tableRowStride = validCols` |
| `GlobalTable` (GM) —NZ | 不支持 | `Layout::NZ`；5-D `Shape<B, BCols, BRows, 16, C0>` | **不支持** |

### NZ布局（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品）

当 `GlobalTable::layout == Layout::NZ` 且 `TileDst` 是匹配的 `BLayout::ColMajor + SLayout::RowMajor + SFractalSize = 512` tile时，`MGATHER`（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品）运行专用的NZ路径（`MGatherRowNzImpl`、`MGatherElemNzImpl`）。

- **常量。** `kC0 = C0_SIZE_BYTE / sizeof(T)`；`kFRow = FRACTAL_NZ_ROW = 16`。每个分形块为 `kFRow × kC0` 元素（= 512Byte）。
- **逻辑形状。** 逻辑行 = `gShape2 * kFRow`。逻辑列 = `gShape0 * gShape1 * kC0`。Row模式的OOB以逻辑行数进行限制/取模；Elem模式以总元素数进行。
- **Row模式。** 对每个逻辑行 `r`，内核将 `idx[r]` 映射到 `(srcBlockRow, srcRowInBlock)`，将 `r` 映射到 `(dstBlockRow, dstRowInBlock)`，然后对每个外层批次发出 **一次多burst MTE2传输**。当 `Oob == GatherOOB::Zero` 时，内核在DMA循环前对整个tile预填 `T(0)` 并跳过OOB行的DMA。
- **Elem模式。** 对每个 `(r, c)`，内核将 `idx` 映射到 `(logicalRow, logicalCol) = (idx / nLogicalCols, idx % nLogicalCols)`，然后通过 `MGatherNZGmOffset` 转换为NZ物理偏移。遍历顺序为**块列 → 行 → 块内列**，确保连续写入目标连续32Byte UB块。

## Pipe / 同步模型

### Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品—显式pipe握手

调用者**不需要插入任何额外屏障**，只需在 `MGATHER` 之前使用标准的 `TLOAD` 后置 `set_flag(PIPE_MTE2, PIPE_V)` / `wait_flag(PIPE_MTE2, PIPE_V)` 对，将索引tile带到向量pipe上的干净状态。

| 阶段 | Pipe转换 | 保护内容 |
|-------|-----------------|----------------|
| 前导 (Row ND + Row NZ) | `V→S`、`MTE3→S` flag链 | 使索引tile对标量读取可见，并冲刷可能在标量循环开始前与UB重叠的任何待处理MTE3写入 |
| 前导 (Elem ND + Elem NZ) | `V→S`、`MTE3→S`、`MTE2→S` flag链 | 与Row相同，额外的 `MTE2→S` flag冲刷标量循环读取 `idxPtr` 前的任何飞行中的MTE2 burst |
| Row后置 (ND + NZ) | `S→MTE2`、`MTE2→V`、`MTE2→MTE3`、`S→V`、`S→MTE3` flag链 | 确保标量→MTE2竞争解决，然后在下游消费者触摸目标tile前排空MTE2 DMA |
| Elem后置 (ND + NZ) | `S→V`、`S→MTE2`、`S→MTE3` flag链 | 使标量UB写入对V、MTE2和MTE3可见 |

### Ascend 950PR/Ascend 950DT—SIMT启动与V↔S握手

Ascend 950PR/Ascend 950DT实现将几乎整个pipe模型隐藏在 `cce::async_invoke` 之后。唯一显式的内核端握手在标量回退路径（`MGatherScalarImpl`，用于Elem `(1, 1)`）：

| 阶段 | Pipe转换 | 保护内容 |
|-------|-----------------|----------------|
| 前导（标量回退） | `set_flag(PIPE_V, PIPE_S)` / `wait_flag(PIPE_V, PIPE_S)` | 在单元素gather前使索引tile对标量pipe可见 |
| 后置（标量回退） | `set_flag(PIPE_S, PIPE_V)` / `wait_flag(PIPE_S, PIPE_V)` | 将对标量UB的写入释放给下游向量操作 |

## UB内存预算

### Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品

AIV向量核心具有标准的CANN 192KB UB布局。`MGATHER` 不从内核内部分配任何UB scratch—唯一的UB消费者是调用者分配的目标tile和索引tile。

### Ascend 950PR/Ascend 950DT SIMT

Ascend 950PR/Ascend 950DT SIMT内核在AIV向量核心上运行。所有用户tile必须适应AIV的256KB Unified Buffer，加上两个固定的运行时预留：8KB保留区域和Data Cache（最少32KB）。因此最大可用为：

```text
max dynUBufSize = 256 KB - 8 KB - 32 KB - static_memory
                = 216 KB - static_memory
```

当使用 `TASSIGN` 手动放置tile时，编译器看到 `static_memory ≈ 0`，全部 **216KB** 可作为 `dynUBufSize` 使用。当工作集在默认预算下超过128KB时，通过 `kernel_name<<<numBlocks, dynUBufSize, stream>>>(args...)` 显式声明。

## 示例

### 自动（Auto）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_auto() {
  using DstT = Tile<TileType::Vec, float, 16, 16>;
  using IdxT = Tile<TileType::Vec, int32_t, 16, 16>;
  DstT dst;
  IdxT idx;
  // src 是 GM 中的 GlobalTensor
  MGATHER(dst, src, idx);
}
```

### 手动（Manual）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_manual() {
  using DstT = Tile<TileType::Vec, float, 16, 16>;
  using IdxT = Tile<TileType::Vec, int32_t, 16, 16>;
  DstT dst;
  IdxT idx;
  // src 是 GM 中的 GlobalTensor
  TASSIGN(dst, 0x1000);
  TASSIGN(idx, 0x2000);
  MGATHER(dst, src, idx);
}
```

### Row Coalesce—Embedding Lookup（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品或Ascend 950PR/Ascend 950DT）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T, int R, int C, int TableRows>
AICORE void example_embedding_lookup(__gm__ T* tablePtr, __gm__ int32_t* idxPtr, __gm__ T* outPtr)
{
    using DstTile     = Tile<TileType::Vec, T,       R, C, BLayout::RowMajor, R, C>;
    using IdxTile     = Tile<TileType::Vec, int32_t, 1, R, BLayout::RowMajor, 1, R>;
    using TableShape  = Shape<1, 1, 1, TableRows, C>;
    using TableStride = Stride<1, 1, 1, C, 1>;
    using TableTensor = GlobalTensor<T, TableShape, TableStride>;
    using IdxShape    = Shape<1, 1, 1, 1, R>;
    using IdxStride   = Stride<1, 1, 1, R, 1>;
    using IdxTensor   = GlobalTensor<int32_t, IdxShape, IdxStride>;

    TableTensor tableGM(tablePtr);
    IdxTensor   idxGM(idxPtr);
    DstTile dst; TASSIGN(dst, 0x0000);
    IdxTile idx; TASSIGN(idx, 0x1000);

    TLOAD(idx, idxGM);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    MGATHER<Coalesce::Row, GatherOOB::Clamp>(dst, tableGM, idx);
}
```

### Element Coalesce—2-D随机访问

```cpp
AICORE void example_elem_2d(__gm__ float* tablePtr, __gm__ int32_t* idxPtr)
{
    constexpr int R = 8, C = 32, TableSize = 256;

    using DstTile     = Tile<TileType::Vec, float,   R, C, BLayout::RowMajor, R, C>;
    using IdxTile     = Tile<TileType::Vec, int32_t, R, C, BLayout::RowMajor, R, C>;
    using TableShape  = Shape<1, 1, 1, 1, TableSize>;
    using TableStride = Stride<1, 1, 1, TableSize, 1>;
    using TableTensor = GlobalTensor<float, TableShape, TableStride>;

    TableTensor tableGM(tablePtr);
    DstTile dst; TASSIGN(dst, 0x0000);
    IdxTile idx; TASSIGN(idx, 0x0800);

    MGATHER<Coalesce::Elem, GatherOOB::Wrap>(dst, tableGM, idx);
}
```

### Row Coalesce— `[R, 1]` ColMajor索引（Ascend 950PR/Ascend 950DT only）

```cpp
AICORE void example_row_colidx(__gm__ half* tablePtr, __gm__ int32_t* idxPtr)
{
    constexpr int R = 8, C = 64, TableRows = 64;

    using DstTile     = Tile<TileType::Vec, half,    R, C, BLayout::RowMajor, R, C>;
    using IdxTile     = Tile<TileType::Vec, int32_t, R, 1, BLayout::ColMajor, R, 1>;
    using TableShape  = Shape<1, 1, 1, TableRows, C>;
    using TableStride = Stride<1, 1, 1, C, 1>;
    using TableTensor = GlobalTensor<half, TableShape, TableStride>;
    using IdxShape    = Shape<1, 1, 1, R, 1>;
    using IdxStride   = Stride<1, 1, 1, 1, 1>;
    using IdxTensor   = GlobalTensor<int32_t, IdxShape, IdxStride, Layout::DN>;

    TableTensor tableGM(tablePtr);
    IdxTensor   idxGM(idxPtr);
    DstTile dst; TASSIGN(dst, 0x0000);
    IdxTile idx; TASSIGN(idx, 0x1000);

    TLOAD(idx, idxGM);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    MGATHER<Coalesce::Row, GatherOOB::Undefined>(dst, tableGM, idx);
}
```

### Element Coalesce— `(1, 1)` 退化情况

```cpp
AICORE void example_scalar(__gm__ float* tablePtr, __gm__ int32_t* idxPtr)
{
    constexpr int TableSize = 32;

    using DstTile     = Tile<TileType::Vec, float,   1, 8, BLayout::RowMajor, 1, 1>;
    using IdxTile     = Tile<TileType::Vec, int32_t, 1, 8, BLayout::RowMajor, 1, 1>;
    using TableShape  = Shape<1, 1, 1, 1, TableSize>;
    using TableStride = Stride<1, 1, 1, TableSize, 1>;
    using TableTensor = GlobalTensor<float, TableShape, TableStride>;

    TableTensor tableGM(tablePtr);
    DstTile dst; TASSIGN(dst, 0x0000);
    IdxTile idx; TASSIGN(idx, 0x0080);

    MGATHER<Coalesce::Elem>(dst, tableGM, idx);
}
```

## Ascend 950PR/Ascend 950DT GM → UB DMA Gather <a id="a5-dma"></a>

在 Ascend 950PR/Ascend 950DT 向量核上，通过 `GatherMode` 选择模式，由 MTE2 搬运完整的
物理行。DMA 形式要求使用 `Coalesce::Row` 和 `GatherOOB::Undefined`。

```cpp
enum class GatherMode : uint8_t { DmaScalar, DmaVector, DmaOffsets, DmaPaired };
```

| 模式 | 调用形式（可附加等待事件） |
| --- | --- |
| 标量读取行索引 | `MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaScalar>(dst, table, idx, events...)` |
| 向量转换行索引 | `MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaVector>(dst, table, idxUb, tmpUb, events...)` |
| 预计算字节偏移 | `MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaOffsets>(dst, table, offsetsUb, events...)` |
| 预计算 DMA 行对 | `MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired>(dst, table, metaUb, events...)` |

### DMA 源表和 Tile 要求

源表为 ND 布局，形状为 `[1, 1, 1, tableRows, recordCols]`，内层步长为 1。
行数可以是动态值。记录宽度和源行步长为静态值，行间可留有填充空间。源表和目标 Tile
的元素类型相同。张量步长和 Tile 宽度以逻辑元素为单位，DMA 长度和步长以打包后的字节数
为单位。例如，对于 `float4_e2m1x2_t`，包含 64 个逻辑元素的记录占 32 字节，192 个逻辑
元素的 GM 行步长对应 96 字节。

记录长度为小于 2¹⁷ 字节的正的 32 字节倍数。GM 基地址、源行步长、
UB 基地址和目标行步长必须 32 字节对齐。源行步长不得小于记录长度，目标行步长必须可用
21 位表示。

目标为行主序且无分形的 `TileType::Vec`，有效维度为静态值。目标 Tile 的有效列数等于
`recordCols` 时，每个有效行存放一条记录，物理行的尾部可留有填充空间。单行 Tile 的有效
列数为 `recordCols` 的倍数时，也可连续存放多条记录。以下用 `R` 表示目标记录总数。
UB 输入和临时空间必须 32 字节对齐，且不得与 `dst` 重叠。`tmpUb` 也不得与 `idxUb` 重叠。
目标 Tile 在编译时确定 `R`。只要 Tile 容量足够，`R` 可以是任意正整数，包括奇数。
例如，收集 65 条记录时，UB 至少需要 72 个 32 位索引存储位置和 68 个 64 位临时偏移
存储位置，两者的有效长度均为 65。

### 行索引和字节偏移

- `DmaScalar` 通过标量流水线从标准 ND GM `GlobalTensor` 或无分形 UB `TileType::Vec`
  读取有效的物理行索引。索引类型为 `int32_t` 或 `uint32_t`，采用连续的 `[1, R]`
  或 `[R, 1]` 形状。对应的 UB Tile 分别使用行主序和列主序。
- `DmaVector` 从 `idxUb` 读取同样的行索引。向量函数将行索引乘以源表的物理行字节步长，
  得到字节偏移。调用者提供有效形状为 `[1, R]`、行主序且无分形的 `int64_t` UB 向量 Tile
  `tmpUb` 来存放偏移。转换得到的每个偏移必须可用 `int64_t` 表示。
- `DmaOffsets` 使用有效形状为 `[1, R]`、行主序且无分形的 `int64_t` UB 向量 Tile
  `offsetsUb`。每个偏移均相对于 `table.data()`，必须为物理行字节步长的非负整数倍，
  并指向源表范围内的行首。偏移零选中首行。

这三种模式均按请求顺序拷贝每个条目，允许重复。依次将相邻请求固定配对为
`(0, 1), (2, 3), …`。若源地址非递减，且两地址之间的字节距离可用 40 位表示，则发出
一次双 Burst DMA。其余行对使用两次单 Burst 拷贝。末尾未配对的记录使用一次单 Burst 拷贝。

### 预计算行对

> **行对内的顺序。** `DmaPaired` 按源地址非递减顺序拷贝每个完整行对中的两条记录。
> 例如，请求行号为 `[62, 4]` 时，UB 中的顺序为 `[4, 62]`。MGATHER 不会自动恢复请求顺序。
> 若需保留请求顺序，元数据生产者应为每个顺序颠倒的行对设置 `GATHER_PAIR_REVERSED`
> （第 62 位），供消费者据此交换两条记录。
>
> **手动模式下的同步。** 若向量函数将描述符写入 UB，调用者必须在标量流水线首次读取
> 描述符前完成 V→S 同步。`DmaPaired` 不会在内部执行此同步。在向量函数重新写入描述符前，
> 后续调用可复用同一组描述符，无需重复执行 V→S 同步。

`DmaPaired` 从行主序且无分形的 `uint64_t` UB 向量 Tile `metaUb` 读取元数据，
其有效形状为 `[2, ceil(R / 2)]`。列 `i` 描述目标记录 `2 * i` 和 `2 * i + 1`。
第一行存放首条源记录相对于 `table.data()` 的字节偏移。第二行存放相应的 DMA 控制字。
两行起始地址之间的间距以 `uint64_t` 为单位，等于 Tile 的物理列数。
将物理列数设为已有偏移数组与控制字数组之间的间距，即可直接使用其中的切片，无需重新打包。

| 位 | 字段 |
| --- | --- |
| 0–39 | 到第二条源记录的非负字节距离。值为零时，重复拷贝首条记录。 |
| 40–60 | 目标字节步长。对于完整行对，必须等于目标记录步长。 |
| 61 | 保留。 |
| 62 | `GATHER_PAIR_REVERSED`，供生产者和消费者记录逻辑顺序。 |
| 63 | `GATHER_PAIR_ACTIVE`，启用描述符。 |

已启用描述符的首条偏移必须指向源表范围内的行首。对于完整行对，首条偏移与字节距离
之和也必须指向表内行首。未启用的描述符保留对应的目标记录。若 `R` 为奇数，
最后一个描述符在启用时只拷贝首条源记录。若所有描述符均已启用（包括奇数尾项），可在
`MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaPaired, true>` 中传入第四个
模板参数 `true`，跳过启用状态检查。该参数默认为 `false`，仅适用于 `DmaPaired`。

启用 `_DEBUG` 后，MGATHER 在发起第一次数据搬运前，根据模式检查所有标量行索引、
计算或传入的字节偏移，或已启用的行对描述符。检查失败时，指令触发断言并停止本次收集。

### 同步

手动模式下，调用者通过事件或等效的流水线同步来安排输入就绪、目标复用和下游读取。
对于 `DmaScalar`、`DmaOffsets` 和 `DmaPaired`，行索引或元数据的就绪事件以
`Op::SCALAR` 为目标操作。若多次调用复用同一组预计算的偏移或行对描述符，只需在首次
读取前与生产者同步一次。在该组元数据被覆写前，后续调用均可直接复用。

对于 `DmaVector`，调用者需在向量函数读取 `idxUb` 前完成索引加载的 MTE2→V 同步，
并在向量函数写入 `tmpUb` 前确保此前对该空间的访问已完成。一次向量函数调用即可
转换全部 `R` 个索引，包括不足一个向量的尾项。手动模式下，指令在标量流水线读取偏移前
设置并等待一次 V→S 事件，默认使用 `EVENT_ID0`。

调用期间，当前向量核上的其他 V→S 同步（包括 PTO 事件和直接设置的标志）不得占用所选
事件 ID。若已有未完成的 V→S 事件占用 `EVENT_ID0`，可将空闲的事件 ID 作为第四个
模板参数传入。下例使用 `EVENT_ID6`。连续调用可复用同一 ID。

`Op::MGATHER_VEC_DMA` 对应 MTE2，可作为收集完成事件的源操作，也可作为目标复用事件的
目标操作。使用 Burst 拷贝路径与直接发出的 GM 到 UB DMA 混用时，确保 DMA 循环次数为 1。

```cpp
Event<Op::TLOAD, Op::VECTOR> idxReady = TLOAD(idxUb, gmIdx);
Event<Op::MGATHER_VEC_DMA, Op::TSTORE_VEC> gatherDone =
    MGATHER<Coalesce::Row, GatherOOB::Undefined, GatherMode::DmaVector, EVENT_ID6>(
        dst, table, idxUb, tmpUb, idxReady);
TSTORE(output, dst, gatherDone);
```

自动模式下，由编译器分配 Tile 时可省略 `TASSIGN`，也无需传入手动同步事件 ID。
`DmaVector` 需传入独立的 `tmpUb`。使用 UB 索引的 `DmaScalar`、读取 `tmpUb` 的
`DmaVector`、`DmaOffsets` 和 `DmaPaired` 在标量流水线读取 UB 输入前执行一次
`PIPE_ALL` 屏障。直接读取 GM 索引的 `DmaScalar` 跳过该元数据屏障。

## GM → L1 Gather（TileType::Mat目标） <a id="gm-l1-gather"></a>

除上述GM → UB gather外，`MGATHER` 还支持直接收集索引选择的数据到 **L1 / cube `TileType::Mat` tile（NZ fractal布局）** 中。当 `TileDst::Loc == TileType::Mat` 时，自动选择GM → L1路径。

### 索引来源—GM

GM → L1变体沿用同一个公共分发器和同名形参（`dst`、`src`、`indexes`）；索引以 GM `GlobalTensor` 提供，目标为 `Mat` tile 时路由到 L1 DMA 路径。该形式不接受尾部 `WaitEvents&...` 包（发起 L1 DMA 的 cube 核心不参与 AIV 事件流水）。GM 上 `src` / `indexes` 的生产者必须用显式 barrier 或 `dcci`/`dsb` 排序。Elem 模式还需要第四个参数 `scratch`（GM workspace），因此使用 4 操作数重载：

<!-- public-api -->
```cpp
template <Coalesce CMode, typename TileDst, typename GlobalData, typename GlobalIdx, typename GlobalScratch>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, GlobalIdx& indexes, GlobalScratch& scratch);
```
<!-- end-public-api -->

其它 `CMode` / `GatherOOB` 组合的形参列表相同，见 `include/pto/common/pto_instr.hpp`。

### 约束（`MGatherCheckGm2L1`，Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品和Ascend 950PR/Ascend 950DT）

- **Dtypes。** Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品：`int8/uint8/int16/uint16/int32/uint32/half/bfloat16/float`。Ascend 950PR/Ascend 950DT额外支持 `hifloat8/float8_e4m3/float8_e5m2`。Row模式进一步要求 `sizeof(T) <= 4`。
- **索引。** `idx` 必须是GM `GlobalTensor`，类型为 `int32_t` 或 `uint32_t`。
- **表。** `GlobalTable::DType == __gm__ T`，`GlobalTable::layout == Layout::ND`。
- **Scratch（仅Elem）。** `GlobalScratch::DType == __gm__ T`。
- **目标。** `TileDst::Loc == TileType::Mat`，NZ形式（`!isRowMajor && SFractal == SLayout::RowMajor && SFractalSize == 512`），`TileDst::Cols % (C0_SIZE_BYTE / sizeof(T)) == 0`，`TileDst::Rows % FRACTAL_NZ_ROW (16) == 0`。

### 示例—Row gather到L1 NZ tile

```cpp
template <typename T, int R, int C, int TableRows>
AICORE void example_gm2l1_row(__gm__ T* tablePtr, __gm__ int32_t* idxPtr)
{
    using TableShape  = Shape<1, 1, 1, TableRows, C>;
    using TableStride = Stride<1, 1, 1, C, 1>;
    using IdxShape    = Shape<1, 1, 1, 1, R>;
    using IdxStride   = Stride<1, 1, 1, R, 1>;
    GlobalTensor<T, TableShape, TableStride, Layout::ND> tableGM(tablePtr);
    GlobalTensor<int32_t, IdxShape, IdxStride, Layout::ND> idxGM(idxPtr);

    using DstTile = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
    DstTile dst; TASSIGN(dst, 0x0);

    MGATHER<Coalesce::Row, GatherOOB::Clamp>(dst, tableGM, idxGM);   // GM (ND) -> L1 (NZ)
}
```

### 示例—Elem gather到L1 NZ tile（含GM scratch）

```cpp
template <typename T, int R, int C, int TableSize>
AICORE void example_gm2l1_elem(__gm__ T* tablePtr, __gm__ int32_t* idxPtr, __gm__ T* scratchPtr)
{
    using TableShape   = Shape<1, 1, 1, 1, TableSize>;
    using TableStride  = Stride<1, 1, 1, TableSize, 1>;
    using IdxShape     = Shape<1, 1, 1, R, C>;
    using IdxStride    = Stride<1, 1, 1, C, 1>;
    using ScratchShape = Shape<1, 1, 1, 1, R * C>;
    using ScratchStride= Stride<1, 1, 1, R * C, 1>;
    GlobalTensor<T, TableShape, TableStride, Layout::ND> tableGM(tablePtr);
    GlobalTensor<int32_t, IdxShape, IdxStride, Layout::ND> idxGM(idxPtr);
    GlobalTensor<T, ScratchShape, ScratchStride, Layout::ND> scratchGM(scratchPtr);

    using DstTile = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
    DstTile dst; TASSIGN(dst, 0x0);

    MGATHER<Coalesce::Elem, GatherOOB::Zero>(dst, tableGM, idxGM, scratchGM);
}
```

### Ascend 950PR/Ascend 950DT only—SIMT executor for Elem GM → L1 (`GatherExec::Simt`)

Ascend 950PR/Ascend 950DT上Elem GM → L1路径有两个executor，通过第三个模板参数 `GatherExec` 选择：

```cpp
enum class GatherExec : uint8_t { Scalar = 0, Simt = 1 };
```

- **`GatherExec::Scalar`**（四参数形式的默认值）——cube核心通过标量加载遍历索引。
- **`GatherExec::Simt`** —— **AIV向量核心**通过SIMT内核并行化gather。

<!-- public-api -->
```cpp
template <Coalesce CMode, GatherOOB Mode, GatherExec Exec, typename TileDst,
          typename GlobalData, typename GlobalIdx, typename GlobalScratch>
PTO_INST RecordEvent MGATHER(TileDst& dst, GlobalData& src, GlobalIdx& indexes,
                             GlobalScratch& scratch);
```
<!-- end-public-api -->

```cpp
template <typename T, int R, int C, int TableSize>
AICORE void example_gm2l1_elem_simt(__gm__ T* tablePtr, __gm__ int32_t* idxPtr, __gm__ T* scratchPtr)
{
    using TableShape   = Shape<1, 1, 1, 1, TableSize>;
    using TableStride  = Stride<1, 1, 1, TableSize, 1>;
    using IdxShape     = Shape<1, 1, 1, R, C>;
    using IdxStride    = Stride<1, 1, 1, C, 1>;
    using ScratchShape = Shape<1, 1, 1, 1, R * C>;
    using ScratchStride= Stride<1, 1, 1, R * C, 1>;
    GlobalTensor<T, TableShape, TableStride, Layout::ND> tableGM(tablePtr);
    GlobalTensor<int32_t, IdxShape, IdxStride, Layout::ND> idxGM(idxPtr);
    GlobalTensor<T, ScratchShape, ScratchStride, Layout::ND> scratchGM(scratchPtr);

    using DstTile = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
    DstTile dst; TASSIGN(dst, 0x0);

    MGATHER<Coalesce::Elem, GatherOOB::Zero, GatherExec::Simt>(dst, tableGM, idxGM, scratchGM);
}
```

## 性能考量

### Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品

1. **Row vs. Elem。** Row coalesce实现最佳聚合带宽。Elem coalesce每个活跃通道发出一条标量GM读取 + UB写入。
2. **顺序标量循环（Elem）。** Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品以单线程顺序遍历 `validRow * validCol` 个通道。
3. **DMA成本（Row）。** ND：每行一次 `copy_gm_to_ubuf_align_b*` 调用。NZ：每个（逻辑行，批次）对一次调用。
4. **OOB成本。** `Undefined` 免费；`Clamp`/`Wrap` 每通道增加一次算术remap；`Zero` 写入 `T(0)` 内联（Elem）或预零tile并跳过OOB行的DMA（Row）。

### Ascend 950PR/Ascend 950DT SIMT

1. **形状自适应启动。** SIMT网格大小根据解析的 `validRows`/`validCols` 确定。
2. **OOB策略成本。** `Undefined`：零开销。`Clamp`/`Wrap`：每通道一次算术remap。`Zero`：每通道一次比较和选择。
3. **模式/OOB无线程分支。** 所有决策均为 `if constexpr`。
4. **Row vs. Elem带宽。** Row coalesce实现最佳聚合带宽；Elem coalesce每通道执行一次标量GM加载。

## 相关指令

- [`TLOAD`](TLOAD.md)：连续块传输GM → Tile。
- [`MSCATTER`](MSCATTER.md)：索引散射Tile → GM（逆操作）。
- [`TGATHER`](TGATHER.md)：基于索引的Tile内部gather（同vec-core上的UB-to-UB）。
