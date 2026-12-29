# TEXTRACT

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

![TEXTRACT tile operation](../../figures/isa/TEXTRACT.svg)

## 简介

从较大的源Tile中提取较小的子Tile。

## 数学语义

概念上从较大的 `src` Tile中，以 `(indexRow, indexCol)` 为起点复制一个较小窗口到 `dst`。确切的映射取决于tile布局。

设 `R = dst.GetValidRow()` 和 `C = dst.GetValidCol()`。对于 `0 <= i < R` 和 `0 <= j < C`：

$$ \mathrm{dst}_{i,j} = \mathrm{src}_{\mathrm{indexRow}+i,\; \mathrm{indexCol}+j} $$

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, uint16_t indexRow = 0, uint16_t indexCol = 0, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, AccToVecMode mode,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
          typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, uint64_t preQuantScalar, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, AccToVecMode mode,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, uint64_t preQuantScalar, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
          typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, FpTileData &fp, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, typename FpTileData, AccToVecMode mode,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, FpTileData &fp,
                              uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, typename FpTileData, ReluPreMode reluMode = ReluPreMode::NoRelu,
          typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT_FP(DstTileData &dst, SrcTileData &src, FpTileData &fp, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT_FP(DstTileData &dst, SrcTileData &src, FpTileData &fp, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename Dst0TileData, typename Dst1TileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(Dst0TileData &dst0, Dst1TileData &dst1, SrcTileData &src,
                              uint16_t indexRow0 = 0, uint16_t indexCol0 = 0,
                              uint16_t indexRow1 = 0, uint16_t indexCol1 = 0, WaitEvents &... events);

template <STPhase Phase, typename DstTileData, typename SrcTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <STPhase Phase, typename DstTileData, typename SrcTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, uint64_t preQuantScalar, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TEXTRACT(DstTileData &dst, SrcTileData &src, FpTileData &fp, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);
```

`STPhase` 重载把 unit flag（单元标志）写入 L0C 搬出指令，用于与 `TMATMUL<AccPhase>` 配对完成
Cube 到 Fixpipe 的硬件同步，从而省去显式的 `set_flag`/`wait_flag`。
仅在存在对应后端实现的目标上暴露（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品、
Ascend 950PR/Ascend 950DT 和 CPU 模拟器），适用范围与配对规则见下方实现检查。

`TEXTRACT_FP(...)` 为历史 fp 量化形式保留源码兼容入口，并直接映射到无 `mode` 的
`TEXTRACT_IMPL(dst, src, fp, indexRow, indexCol)` 路径。规范同名 `TEXTRACT(..., fp, ...)`
重载仅在 `FpTileData::Loc == TileType::Scaling` 时参与匹配。
规范接口还提供显式 `AccToVecMode` 形式，用于目标支持的 Acc-to-Vec 路由。
`TEXTRACT_FP` 同样提供 `STPhase` 版本，与 `TMOV_FP` / `TSTORE_FP` 对齐，语义与规范接口一致。

## 约束

### 通用约束或检查

- `STPhase` 重载（unit flag）仅支持 `TileType::Acc -> TileType::Mat`（L0C→L1）路径；
  目标为 `TileType::Vec` 时编译期报错。该重载在
  Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品、Ascend 950PR/Ascend 950DT 与 CPU 模拟器上暴露。
- 搬出侧的取值规则与累加侧不同，不是简单对应关系：
  产生该 L0C 结果的 `TMATMUL` 必须已经是 `AccPhase::Final`，即数据已就绪；
  `STPhase::Final` 用于最后一次搬出并释放 unit flag；
  `STPhase::Partial` 只用于同一块 L0C 分多次搬出时的非末次那几条，它不释放 unit flag。
  把 `STPhase::Partial` 与 `AccPhase::Partial` 配对会让 fixpipe 等待一个不会到来的标志而挂死，
  该现象已在 Ascend 950PR 仿真器上复现。
- Acc→Mat 搬出已通过 A3 上板测试，`tmov_acc2mat` 覆盖了 `STPhase::Final` 和
  `STPhase::Partial` 后接 `STPhase::Final` 的场景。
  Ascend 950PR 仿真测试已通过；在 Ascend 950PR 板机、CANN 9.2.0 环境下，
  `textract` 的 7 个定向用例（`case1`、`case21`–`case26`）全部通过，max diff 均为 0，
  覆盖 NZ512/NZ1024、`Final`、`Partial` 后接 `Final`、`Unspecified` 和 K 切分累加。
- 对于同 dtype 抽取/布局路径，`DstTileData::DType` 必须等于 `SrcTileData::DType`。
  Acc 转换和量化路径使用下述后端特定 dtype 组合。
- A2A3 原有 Mat/Acc 提取路径检查以下物理矩形边界（下述小 M Mat→Left 路径改为分别检查有效窗口和完整分形读取范围）：
    - `indexRow + DstTileData::Rows <= SrcTileData::Rows`
    - `indexCol + DstTileData::Cols <= SrcTileData::Cols`

### Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品实现检查

对于 Mat→Left/Right 布局提取：

- 支持的元素类型：`int8_t`、`half`、`bfloat16_t`、`float`。
- 源布局必须满足以下已检查到的Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品提取布局之一：
    - `(SFractal == ColMajor && isRowMajor)`，或
    - `(SFractal == RowMajor && !isRowMajor)`。
- 在以 `TileType::Left` 为目标的GEMV场景中，已检查到的源布局还允许 `(SrcTileData::Rows == 1 && SrcTileData::isRowMajor)`（要求 `SrcCols`、`DstCols` 与 `indexCol` 按 512 字节对齐）。
- 目标必须是 `TileType::Left` 或 `TileType::Right`，并具有目标支持的布局配置。
- `ConvTile → Right`（`FRACTAL_Z` / `FRACTAL_Z_3D` → ZN）支持 `int8_t`、`half`、`bfloat16_t`、`float`，要求源与目标元素宽度一致（不支持转置）。

对于 `TileType::Acc → TileType::Mat` 提取：

- 源必须为 NZ（`!isRowMajor, SFractal: RowMajor`）；目标必须为 NZ512（`!isRowMajor, SFractal: RowMajor, SFractalSize == 512`），且 `DstCols * sizeof(DstDType)` 为非零 32 字节倍数。
- **普通 / ReLU**（非量化）：仅支持 `float` Acc → `half`、`bfloat16_t`（`float → float` 和 `int32_t → int32_t` 在编译期拒绝）。
- **标量量化 / 向量量化**（`preQuantScalar` / 含 `TileType::Scaling` 的 `fp`）：`float` Acc → `int8_t`；`int32_t` Acc → `int8_t`、`uint8_t`、`half`、`int16_t`。支持 `STPhase`。

### Ascend 950PR/Ascend 950DT实现检查

- `Mat → Left/Right` 和 `Vec → Mat` 支持的元素类型：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、`hifloat8_t`、`float8_e5m2_t`、`float8_e4m3_t`、`half`、`bfloat16_t`、`float`、`float4_e2m1x2_t`、`float4_e1m2x2_t`。`Mat → ScaleLeft/ScaleRight` 仅支持 `float8_e8m0_t`。
- 源布局必须满足以下已检查到的Ascend 950PR/Ascend 950DT提取布局之一：
    - 对于 `Left` / `Right`：`(SFractal == ColMajor && isRowMajor)` 或 `(SFractal == RowMajor && !isRowMajor)`
    - 对于 `ScaleLeft`：`(SFractal == RowMajor && isRowMajor)`
    - 对于 `ScaleRight`：`(SFractal == ColMajor && !isRowMajor)`
- 在以 `Left` 为目标的GEMV场景中，已检查到的源布局还允许 `(SrcTileData::Rows == 1 && SrcTileData::isRowMajor)`。
- 目标支持 `TileType::Mat → TileType::Left/Right/ScaleLeft/ScaleRight`、`TileType::Acc → TileType::Mat`（ReLU 和量化形式受 dtype、布局限制，见下方 Acc→Mat NZ 约束）、`TileType::Acc → TileType::Vec`（常规 `Tile` 与 5D `ConvTile`），以及 `TileType::Vec → TileType::Mat`。
- 对于 `TileType::Acc → TileType::Mat` 与 `TileType::Acc → TileType::Vec`：
    - **非量化**：`float` Acc → `half`、`bfloat16_t`、`float`；`int32_t` Acc → `int32_t`。
    - **标量量化 / 向量量化**：`float` Acc → `int8_t`、`uint8_t`、`hifloat8_t`、`half`、`bfloat16_t`、`float8_e4m3_t`、`float`；`int32_t` Acc → `int8_t`、`uint8_t`、`half`、`bfloat16_t`。
    - 规范向量量化 `TEXTRACT(..., fp, ...)` 形式要求提供 `FpTileData` Scaling 操作数（`TileType::Scaling`）；`TEXTRACT_FP(...)` 仍作为源码兼容历史 alias 保留。
    - `AccToVecMode` 选择 `SingleModeVec0`、`SingleModeVec1`、`DualModeSplitM` 或 `DualModeSplitN`。双目标模式（`DualModeSplitM`、`DualModeSplitN`）要求 `QuantMode_t::NoQuant` 且 `ReluPreMode::NoRelu`（因此量化路径与 `float → half/bfloat16_t` 转换路径仅支持单目标模式），且不支持 DN 目标；A6/A6R2 上 `Acc → Vec` 仅支持 `SingleModeVec0`。
    - 向量量化 `fp + AccToVecMode` 重载在 A5、A6/A6R2、kirin9030、kirinX90 和 CPU 模拟器上暴露。
    - `Acc → ConvTile`（`TileType::Vec`、5D `NCHW`/`NCDHW`、`CompactMode::Null`）通过 `AccToVecMode` 重载进入（支持 `SingleModeVec0`/`SingleModeVec1`，A6/A6R2 仅支持 `SingleModeVec0`），要求 `dstStride * sizeof(dstType)` 为非零 32 字节倍数。
- 对于 `TileType::Vec → TileType::Mat`：支持上述 14 种 `Mat` 元素类型的同布局 ND → ND 与 NZ → NZ 提取；FP4 按逻辑元素计数（每字节 2 个元素）；ND 要求 `indexCol`、`dstValidCol` 及行间隙按 32 字节对齐；动态零有效维度直接返回。

### A5 和 CPU 模拟器的 ConvTile 提取路径

A5 和 CPU 模拟器支持下表中的 ConvTile 到矩阵计算 Tile 的提取路径。

| 目的 | 源布局 | 目的布局检查 | 说明 |
| --- | --- | --- | --- |
| `Left` / L0A | `NC1HWC0` | CPU-SIM 要求 `Nz`（`SFractal == RowMajor`、`BLayout == ColMajor`）；A5 仅检查 `SFractal == RowMajor` | 源按 `[N,C1,H,W,C0]` 解释，行跨度取 `H*W` |
| `Right` / L0B | `FRACTAL_Z` | CPU-SIM：两种方向均要求 `Zn`（`SFractal == ColMajor`、`BLayout == RowMajor`）；A5 布局检查接受 `Zn` 和 `Nz` | 4D 源按 `[C1HW,N/16,16,C0]` 解释 |
| `Right` / L0B | `FRACTAL_Z_3D` | 同上 | 5D 源按 `[C1,H,W,N,C0]` 解释 |

在 A5 硬件上，已验证从 `FRACTAL_Z` 到 L0B 提取 `32 × 32` 的 `half` 窗口时，两种方向均以 `Zn` 格式写入。
此情形应使用 `Zn`。

该路径支持 `int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、
`half`、`bfloat16_t`、`float`，并要求源、目的元素宽度相同。
4D `FRACTAL_Z` 源的最后两个静态维度必须为 `[16, 32 / sizeof(DType)]`。

调用 `src.SetTranspose(true)` 可将提取窗口转置后写入目的 Tile。两种模式的 `indexRow` 和 `indexCol`
均使用源坐标。对于 `NC1HWC0`，两个轴分别为空间位置和输入通道。对于卷积核布局，两个轴分别为展平的卷积核输入和输出通道。
调用方需选择与结果方向匹配的目的布局和有效形状，并确保窗口落在源 ConvTile 存储范围内。
CPU 模拟器在目的 Tile 的有效区域内模拟转置结果，并按 A5 物理布局计算面板跨度：

| 目的路径 | 物理面板跨度 |
| --- | --- |
| Left（NZ），`H*W` 是 16 的倍数 | `ceil(validRow/16)*16` 行 |
| Left（NZ），`H*W` 不是 16 的倍数（IMG2COL） | `floor(Rows/16)*16` 行，使用目的 Tile 声明的 `Rows` |
| Right（Zn），两种源布局 | `ceil(validCol/16)*16` 列 |

动态有效形状仅影响基于 `validRow` 或 `validCol` 计算的跨度。当物理跨度与声明尺寸不同时，应使用跨度匹配的视图读取结果。
如果目的面板会重叠，或写入会超出目的 Tile 存储范围，CPU 模拟器会拒绝该 Left 提取操作。

对于 `NC1HWC0` 到 `Left` 的提取，CPU 模拟器在两种方向下均要求 `indexCol` 是 `C0` 的倍数。
由于已测试的 A5 物理配置会对未对齐通道起点报错，模拟器会在复制前拒绝此类起点。`H*W` 不是 `16` 的倍数时，空间起点直接使用 `indexRow`。

在 A5 上，当 ConvTile→L0A 路径的源 `H*W` 不是 `16` 的整数倍时，实现会改用特殊的 `1x1` IMG2COL 搬运。
该路径会改写 A 侧 `fmatrix` / `l3d_rpt` / `padding` 寄存器。若后续 `TIMG2COL` 使用 A 侧
`SetFmatrixMode::FMATRIX_A_MANUAL` 配置，则必须重新调用 `SETFMATRIX` / `SET_IMG2COL_RPT` /
`SET_IMG2COL_PADDING` 设置所需寄存器值；`H*W` 为 `16` 的整数倍时不触发该副作用。

### A5 Acc→Mat NZ 布局转换

以下路径的目标为 NZ 布局（`BLayout::ColMajor`、`SLayout::RowMajor`）：

| 源 → 目标类型 | 目标布局 | 支持的操作 |
| --- | --- | --- |
| `float → half/bfloat16_t` | NZ1024，每组 32 列 | 普通转换，可选 `NoRelu` 或 `NormalRelu`；标量/向量量化在编译期拒绝 |
| `int32_t → int32_t` | NZ512，每组 8 列 | `NoQuant`、`NoRelu` 下保持位模式的搬运；ReLU 在编译期拒绝 |

普通 `TEXTRACT(dst, src, row, col)` 与显式 `STPhase` 形式均可进入上述路径。
普通形式使用 `STPhase::Unspecified`，须显式同步 Cube 与 Fixpipe。
ReLU 需选择显式指定 `ReluPreMode` 模板实参的重载。

half/bfloat16 路径按每组最多 32 列执行 Fixpipe NZ→ND。组内目标行跨度为 32 个元素，
各组起始偏移为 `group * DstTileData::Rows * 32` 个元素；末组只有 16 个有效列时仅写这 16 列。
int32 路径通过 float 指令重载的 channel split 生成 8 列分组，不进行数值类型转换或浮点运算。

调用方须满足以下存储要求：

- 源使用常规 16 列 L0C 布局，物理跨度取 `SrcTileData::Rows`；
  此路径不会根据源有效行数推导 compact 跨度。
- L0C 源窗口起始地址须 64 字节对齐（对于基址已对齐的常规 L0C tile，`indexCol` 为 16 的倍数）；
  L1 目标地址须 32 字节对齐。
- 有效行列数须为正且不超过目标物理形状，完整源窗口须落在源已分配的存储范围内。
- half/bfloat16 NZ1024 有效列数须为 16 的倍数。辅助函数使用 `PTO_ASSERT` 检查这一条件和
  源存储边界，仅在定义 `_DEBUG` 时生效；这不是无条件的运行时检查，也不检查源有效形状。
- int32 NZ512 指令将有效列数向上补齐到 8 的倍数。补齐后的窗口须位于源和目标存储范围内，
  最后一个块内的额外列可能被写入。此分支未新增运行时边界检查；
  要求列 padding 保持不变的测试使用 8 的倍数作为有效列数。

half/bfloat16 NZ1024 各条指令的 flag 随外层 phase 设置：

| 外层 phase | 非末组 | 末组 |
| --- | --- | --- |
| `Final` | `Partial` | `Final` |
| `Partial` | `Partial` | `Partial` |
| `Unspecified` | `Unspecified` | `Unspecified` |

因此外层为 `Partial` 时，调用方仍须对同一累加器执行后续 `Final` 提取。
int32 路径只发出一条指令，原样传递外层 phase。

`textract_acc2mat_layout` 覆盖原生 NZ 布局对照、phase 配对、K 切分累加、偏移、
部分有效形状、padding、输出保护区及代表性的 int32 特殊位模式。
case22–23 覆盖 half/bfloat16 ReLU；case24–26 覆盖 int32/half/bfloat16 的普通重载。

在 CPU 模拟中，若通过 `TMATMUL` 将 FP8/HIF8 输入计算到源 Acc Tile，应在绑定 Tile 前选择 A5。
输入类型和精度约束遵循 [TMATMUL](TMATMUL.md)；源 Acc Tile 的元素类型为 `float`，不是 FP8/HIF8。
架构配置见 [选择模拟目标架构](../coding/cpu_sim.md)。

### 小 M Mat→Left 提取（A2A3 和 A5）

A2A3 和 A5 上，普通 `TEXTRACT(dst, src, indexRow, indexCol, events...)` 重载在以下条件下自动
选择 `load_cbuf_to_ca`（L1→L0A 搬运，也称 load2d）。无需新增模式或公共重载，原有事件接口不变。
应使用不带 `ReluPreMode` 模板实参的重载。即使显式指定 `ReluPreMode::NoRelu`，
在 A2A3 上也会选中 Acc→Mat 重载，该重载不支持此 Mat→Left 路径。

| 属性 | 要求 |
| --- | --- |
| 元素类型 | 源与目标均为 `half`，或均为 `bfloat16_t` |
| 源 | `TileType::Mat`，NZ512：`BLayout::ColMajor`、`SLayout::RowMajor`、分形大小 512 |
| 源物理形状 | 行数、列数均为 16 的倍数 |
| A2A3 目标 | `TileType::Left`，ZZ512：`BLayout::RowMajor`、`SLayout::RowMajor`、分形大小 512 |
| A5 目标 | `TileType::Left`，NZ512：`BLayout::ColMajor`、`SLayout::RowMajor`、分形大小 512 |
| 目标物理形状 | 恰好 16 行，列数为 16 的倍数 |
| 目标 Compact 模式 | `CompactMode::Null`（普通 `TileLeft`）或 `CompactMode::Normal`（`TileLeftCompact`） |
| 有效形状 | 支持静态或动态形状；此 load2d 路径处理 1～15 个有效行 |

令 `M = dst.GetValidRow()`、`K = dst.GetValidCol()`、`r = indexRow`、`c = indexCol`。
两个索引均为无符号类型 `uint16_t`。动态有效行列数须在调用前设置；`TEXTRACT` 使用已有有效形状，
不会根据索引自动推导或更新有效形状。小 M 路径要求：

```text
1 <= M <= 15
1 <= K <= DstTileData::Cols
r + M <= src.GetValidRow()
c + K <= src.GetValidCol()
c % 16 == 0
```

`r` 无需按 4 或 16 对齐。只要满足这些边界及下述存储边界，有效窗口可以跨越源内部的 16 行分形边界。
源有效行列数也可以是动态值。动态目标在运行时 `M = 16` 时使用原有普通/Compact 实现，
仍要求行、列索引按 16 对齐。A2A3 还保留上述物理矩形边界；A5 保留 Compact 按对齐后有效宽度搬运的原有规则。
静态完整 M、转置、Right、GEMV、其他数据类型以及 A2A3/A5 以外的架构路径保持原有行为。本次扩展不增加空有效形状、超出物理容量的有效形状，
以及 Mat→Left 的 ReLU、量化或 `STPhase` 变体支持。

**物理读写范围。** 每个 repeat 仍搬运完整的 512B 分形，减小有效 M 不会减少搬运字节数。
使用整数除法定义 `ceil16(K) = ((K + 15) / 16) * 16`，实际搬运宽度为：

```text
copyCols = DstTileData::Cols         // 普通 TileLeft
copyCols = ceil16(K)                // TileLeftCompact
```

还须满足以下边界，其中 `srcEndBytes` 是相对源 tile 基址的读取末尾（字节，右开区间）：

```text
c + copyCols <= SrcTileData::Cols
copyCols <= DstTileData::Cols
srcEndBytes = (c + copyCols - 16) * SrcTileData::Rows * 2 + r * 32 + 512
srcEndBytes <= SrcTileData::Numel * 2
```

因此，Compact 目标的物理列数可以大于源，只要对齐后的有效搬运宽度满足边界；普通目标则必须容纳
完整物理宽度的搬运。在 A2A3 上，该放宽仅适用于小 M：动态 `M = 16` 时，
即便是 Compact tile，仍要求 `c + DstTileData::Cols <= SrcTileData::Cols`。
A5 动态 `M = 16` 保留 Compact 按对齐后有效宽度搬运的规则，不增加上述 A2A3 限制。

两个后端均将源指针偏移 `(c / 16) * SrcTileData::Rows * 16 + r * 16` 个元素，但 load2d 参数格式不同：

| 后端 | 小 M 搬运参数 |
| --- | --- |
| A2A3 `pto_load_cbuf_to_ca` | `baseIdx = 0`、`repeat = copyCols / 16`、`srcStride = SrcTileData::Rows / 16`、目标 gap 为 0 |
| A5 `load_cbuf_to_ca` | `mStart = 0`、`kStart = 0`、`mStep = 1`、`kStep = copyCols / 16`、`srcStride = SrcTileData::Rows / 16`、`dstStride = 1`、transpose 为 0 |

相邻源分形起点相距 `srcStride * 512` 字节，目标分形连续排列。
实际读取和写入的数据量均为 `copyCols * 32` 字节；`srcStride > 1` 时，这一数据量可以小于源地址跨度。
repeat/kStep 超过 255 时会分段并相应推进源、目标指针；
这不放宽平台原有的 L1/L0A 容量限制。

**源 padding 与同步。** 当 `c = 0` 时，复用 K 为 16 倍数的 16×K 源，从行 4/8/12 提取四行直至最后一个 K 分形时，
会分别超出紧凑分配的 16×K tile 末尾 128/256/384B。可将物理列数声明为 `K + 16`、有效列数保留为 `K`，
显式拥有额外 512B 存储。对于尾 K，源物理列数取 `ceil16(K) + 16`、目标物理列数取 `ceil16(K)`，
也可得到同样安全的安排。ND→NZ `TLOAD` 仍可只加载一次 16×K GlobalTensor，NZ 行跨度不变。
列起点非零时，源有效列数至少为 `c + K`，物理读取末尾也必须计入 `c`。
其他形状应按读取末尾公式计算：现有容量可能已经足够，且增加 16 列占用 `SrcTileData::Rows * 32` 字节，
只有物理行数为 16 时才是 512B。

整个源分配（包括 padding）必须保持可读，在 MTE1 读取完成前不能被覆盖或复用。
padding 无需初始化为零。目标有效窗口以外的元素未定义，不得作为有效结果使用。
手动模式下，`TLOAD` 后需 MTE2→MTE1 同步，`TMATMUL` 前需 MTE1→M 同步，
覆盖仍被 Cube 使用的 Left tile 前需 M→MTE1 同步。自动模式通过 tile 操作数跟踪这些依赖。
`STPhase` 用于 Acc→Mat 搬出，不能替代这些依赖。分配和同步需覆盖整个物理 tile，
有效形状用于定义结果，不能用它代替物理分配大小。运行时检查使用 `PTO_ASSERT`，由 `_DEBUG` 启用；
所有构建模式下调用方都必须满足约束。

以下片段在 A2A3 或 A5 设备编译上下文（`__CCE_AICORE__`）中使用 `<pto/pto-inst.hpp>` 和
`using namespace pto;`；Left 别名会选择对应架构的布局。假定已分配完整 tile、已加载源的 16×64 有效窗口，且调用方或自动模式负责必要同步：

```cpp
using Mat = Tile<TileType::Mat, half, 16, 80, BLayout::ColMajor, 16, 64, SLayout::RowMajor, 512>;
using Left = TileLeft<half, 16, 64, 4, 64>;
AICORE void ExtractFourRows(Left &left, Mat &mat)
{
    TEXTRACT(left, mat, /*indexRow=*/12, /*indexCol=*/0);
}
```

也可以改用动态 M/K 的 Compact 目标，传入 `m = 4, k = 63` 时，物理列数为 128 仍只读取 64 列。
辅助函数显式设置有效形状。对于此源和行起点，合法参数为 `1 <= m <= 4`、`1 <= k <= 64`；
调用方需先分配目标：

```cpp
using CompactLeft = TileLeftCompact<half, 16, 128, DYNAMIC, DYNAMIC>;
AICORE void ExtractCompactRows(CompactLeft &left, Mat &mat, uint32_t m, uint32_t k)
{
    left.SetValidShape(m, k);
    TEXTRACT(left, mat, /*indexRow=*/12, /*indexCol=*/0);
}
```

参见 [A2A3 实现](../../../include/pto/npu/a2a3/TExtract.hpp)与
[A5 实现](../../../include/pto/npu/a5/TExtract.hpp)、
[A2A3 数值 ST](../../../tests/npu/a2a3/src/st/testcase/textract_small_m/textract_small_m_kernel.cpp)与
[A5 数值 ST](../../../tests/npu/a5/src/st/testcase/textract_small_m/textract_small_m_kernel.cpp)，以及
[A2A3 指令与边界测试](../../../tests/costmodel/st/testcase/textract_small_m/main.cpp)与
[A5 指令与边界测试](../../../tests/cpu/st/testcase/textract_small_m_a5/main.cpp)。
A5 主机测试模拟底层搬运指令并执行真实 A5 后端分发入口及 helper；NPU ST 对完整指令序列进行数值验证。

### Vec → Vec 抽取路径

除上述 `Mat/Acc -> ...` 路径外，`TEXTRACT` 还支持 `TileType::Vec -> TileType::Vec` 抽取路径（ND 与 NZ 布局）。A2A3 使用 `CheckTExtractVecToVecCommon`，A5 在 `TEXTRACT_IMPL` 中单独检查：

- `DstTileData::DType` 必须等于 `SrcTileData::DType`。
- A2A3 元素类型：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`int32_t`、`uint32_t`、`half`、`bfloat16_t`、`float`。
- A5 元素类型：`int8_t`、`int32_t`、`half`、`bfloat16_t`、`float`、`hifloat8_t`、`float8_e4m3_t`、`float8_e5m2_t`、`float8_e8m0_t`、`float4_e2m1x2_t`、`float4_e1m2x2_t`。A5 不支持此路径的 `uint8_t`、`int16_t`、`uint16_t`、`uint32_t` 或 64 位整数。
- A5 ND fp4 路径以打包元素（每个 1 字节包含两个 fp4 值）计数；行步长、静态有效列字节数以及列偏移字节数须 32 字节对齐。A5 NZ fp4 路径以逻辑元素计数（`CeilDivision(validCol, 2)`、`indexCol / 2`）。
- ND 路径：`Dst` 行/列不得超过 `Src`。A2A3 要求源/目标行步长按 32 字节对齐、非 `1×1` 的 `ValidCol` 字节数按 2 字节对齐以及 `indexCol` 字节数按 32 字节对齐（NZ 要求 `Rows`/`indexRow` 按 16 对齐、`Cols`/`indexCol` 按 `c0` 对齐且非 `1×1` 的 `ValidCol` 字节数按 2 字节对齐）。在 A5 非 fp4 ND 路径上，未对齐的行步长或 `indexCol` 会回退至 `vldas`/`vldus`/`vsts` 路径。
- A5 ND Vec→Vec 路径先检查 `indexRow + dst.GetValidRow() <= SrcTileData::Rows` 和 `indexCol + dst.GetValidCol() <= SrcTileData::Cols`；通过检查后，目标有效行数或列数为 0 时直接返回，不读取源或写入目标。对齐与非对齐列偏移均遵循此规则；这不扩展该路径的类型支持，仍不支持 int64。

### ND → 2×NZ 抽取路径

双目标 `TEXTRACT` 重载在一次调用中从单个 ND 源 Tile 抽取两个独立的 ND 子窗口，并分别写入两个 NZ 目标 Tile。该路径完全通过向量前端内建指令实现（不经过 MTE 搬运）。

此重载由 A2A3、A5/A6 和 CPU_SIM 后端实现（Kirin 后端未实现）。CPU 模拟行为见 [CPU_SIM](../coding/cpu_sim.md)。

- 源 Tile 必须为 `TileType::Vec` ND 布局（`BLayout::RowMajor`，`SLayout::NoneBox`）；两个目标 Tile 均须为 `TileType::Vec` NZ 布局（`BLayout::ColMajor`，`SLayout::RowMajor`）。
- `DstTileData::DType` 必须等于 `SrcTileData::DType`。
- 每个窗口由各自的 `(indexRow, indexCol)` 定位，按窗口 `k` 执行运行时越界检查：
    - `indexRow_k + dst_k.GetValidRow() <= SrcTileData::Rows`
    - `indexCol_k + dst_k.GetValidCol() <= SrcTileData::Cols`
- 结构约束（与 Vec → Vec 路径一致）：目标 `Cols` 须按 `c0` 对齐（NZ 分形宽度），源行步长字节数须 32 字节对齐。
- 支持的元素类型：
    - A5：`int8_t`、`half`、`bfloat16_t`、`float`、`int32_t`、`hifloat8_t`、`float8_e4m3_t`、`float8_e5m2_t`、`float8_e8m0_t`、`float4_e2m1x2_t`、`float4_e1m2x2_t`。
    - A2A3：`int8_t`、`half`、`bfloat16_t`、`float`、`int32_t`。
- 输出紧凑模式：
    - A5 支持普通 NZ（默认）以及 NZ+1 bank-conflict 优化（`CompactMode::RowPlusOne`）。
    - A2A3 仅支持普通 NZ。
- 索引对齐（窗口源基址为 `srcStart = src + indexRow*rowStride + indexCol`）：
    - A5（SIMD）通过逐元素精确的非对齐加载/存储路径支持非 `c0` 对齐的 `indexCol`（子 `c0` 列起点）；`c0` 对齐窗口走更快的分块路径。
    - A2A3（vec-core）向量引擎要求操作数基址 32 字节对齐，且 `dav-c220-vec` 无非对齐向量加载（`vlds`/`vsts` 不可用）。因此仅当窗口源基址满足 32 字节对齐（即 `indexCol * sizeof(T)` 为 32 的倍数）时走向量路径；不满足该对齐条件的窗口（以及 `1×1` 窗口）回退到逐元素标量拷贝，无对齐限制。
- A2A3 向量路径（32 字节对齐源基址）：`vcopy` 以 16-bit 粒度重解释数据（其最小元素宽度，无 8-bit `vcopy`）。2/4 字节类型及偶数 `validCol` 的 `int8` 直接通过 `vcopy` 映射；奇数 `validCol`（奇数字节数）的 `int8` 使用全向量拓宽路径——经 `vconv_s82f16`（int8→half）写入临时缓冲、在 `half` 上完成 ND→NZ 重排，再经 `vconv_f162s8z`（half→int8）写回 NZ 目标（全部 `int8` 取值经 `half` 往返无损）。

| 架构 | 模式 | 实现 |
|------|------|------|
| A5 / A2A3 | `1×1` | 标量拷贝 |
| A5 (SIMD) | `c0` 对齐 `indexCol` | `vlds` + `vsstb` |
| A5 (SIMD) | 非 `c0` 对齐 `indexCol` | `vldas` + `vldus` + `vsts` |
| A2A3 (vec-core) | 源基址未 32 字节对齐（`indexCol*sizeof(T) % 32 != 0`） | 标量拷贝 |
| A2A3 (vec-core) | 对齐基址，2/4 字节类型或偶数 `validCol` 的 `int8` | 16-bit 重解释 `vcopy` |
| A2A3 (vec-core) | 对齐基址，奇数 `validCol` 的 `int8` | `vconv_s82f16` + `vconv_f162s8z` 拓宽路径 |

## 示例

### 自动（Auto）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_auto() {
  using SrcT = Tile<TileType::Mat, float, 16, 16, BLayout::RowMajor, 16, 16, SLayout::ColMajor>;
  using DstT = TileLeft<float, 16, 16>;
  SrcT src;
  DstT dst;
  TEXTRACT(dst, src, /*indexRow=*/0, /*indexCol=*/0);
}
```

### 手动（Manual）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_manual() {
  using SrcT = Tile<TileType::Mat, float, 16, 16, BLayout::RowMajor, 16, 16, SLayout::ColMajor>;
  using DstT = TileLeft<float, 16, 16>;
  SrcT src;
  DstT dst;
  TASSIGN(src, 0x1000);
  TASSIGN(dst, 0x2000);
  TEXTRACT(dst, src, /*indexRow=*/0, /*indexCol=*/0);
}
```

带 unit flag 的 L0C→L1 搬出（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品、Ascend 950PR/Ascend 950DT）：

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example_unit_flag() {
  TileLeft<half, 32, 32> a;
  TileRight<half, 32, 32> b;
  TileAcc<float, 32, 32> c;
  // A2A3 非量化 float Acc -> Mat 要求目标为 half 或 bfloat16_t；A5 同时支持 float。
  Tile<TileType::Mat, float, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor> l1;
  TASSIGN(a, 0x0);
  TASSIGN(b, 0x0);
  TASSIGN(c, 0x0);
  TASSIGN(l1, 0x2000);
  // 数据就绪后再搬出：两条指令之间不需要显式 set_flag/wait_flag
  TMATMUL<AccPhase::Final>(c, a, b);
  TEXTRACT<STPhase::Final>(l1, c, /*indexRow=*/0, /*indexCol=*/0);

  // 同一块 L0C 分多次搬出时，非末次用 Partial 不释放 unit flag，末次用 Final 释放
  // TEXTRACT<STPhase::Partial>(l1, c, /*indexRow=*/0, /*indexCol=*/0);
  // TEXTRACT<STPhase::Final>(l1, c, /*indexRow=*/0, /*indexCol=*/0);
}
```
