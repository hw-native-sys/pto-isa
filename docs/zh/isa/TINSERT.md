# TINSERT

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

![TINSERT tile operation](../../figures/isa/TINSERT.svg)

## 简介

在 `(indexRow, indexCol)` 偏移处将源子Tile插入目标Tile。概念上是 `TEXTRACT` 的逆操作。

`TINSERT` 用于：

- Acc → Mat插入（含可选的relu、标量量化或向量量化）
- Acc → Vec插入（含可选的 `AccToVecMode`、relu、标量量化或向量量化） *(Ascend 950PR/Ascend 950DT)*
- Vec → Mat插入（ND、NZ和ZN布局） *(Ascend 950PR/Ascend 950DT)*
- Vec → Vec插入（ND和NZ布局）
- NZ split 插入（`SPLIT2`、`SPLIT4`），CPU 模拟器也提供此接口

## 数学语义

设 `R = src.GetValidRow()` 和 `C = src.GetValidCol()`。对于 `0 <= i < R` 和 `0 <= j < C`：

$$
\mathrm{dst}_{\mathrm{indexRow}+i,\;\mathrm{indexCol}+j} = \mathrm{src}_{i,j}
$$

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <typename DstTileData, typename SrcTileData, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, ReluPreMode reluMode,
          typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, AccToVecMode mode,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <typename DstTileData, typename SrcTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint64_t preQuantScalar,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, AccToVecMode mode,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint64_t preQuantScalar,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, typename FpTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT_FP(DstTileData &dst, SrcTileData &src,
                                FpTileData &fp,
                                uint16_t indexRow, uint16_t indexCol,
                                WaitEvents &... events);

template <STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT_FP(DstTileData &dst, SrcTileData &src, FpTileData &fp, uint16_t indexRow, uint16_t indexCol, WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, typename FpTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             FpTileData &fp,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <typename DstTileData, typename SrcTileData, typename FpTileData,
          AccToVecMode mode, ReluPreMode reluMode = ReluPreMode::NoRelu,
          typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             FpTileData &fp,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

#if defined(PTO_NPU_ARCH_A5) || defined(PTO_NPU_ARCH_A6) || defined(PTO_NPU_ARCH_KIRIN9030) || \
    defined(PTO_NPU_ARCH_KIRINX90) || defined(PTO_NPU_ARCH_KIRIN9050) || defined(__CPU_SIM)
template <TInsertMode mode, typename DstTileData, typename SrcTileData,
          typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint16_t indexRow = 0, uint16_t indexCol = 0,
                             WaitEvents &... events);
#endif

template <STPhase Phase, typename DstTileData, typename SrcTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <STPhase Phase, typename DstTileData, typename SrcTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src,
                             uint64_t preQuantScalar,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);

template <STPhase Phase, typename DstTileData, typename SrcTileData, typename FpTileData,
          ReluPreMode reluMode = ReluPreMode::NoRelu, typename... WaitEvents>
PTO_INST RecordEvent TINSERT(DstTileData &dst, SrcTileData &src, FpTileData &fp,
                             uint16_t indexRow, uint16_t indexCol,
                             WaitEvents &... events);
```

`STPhase` 重载把 unit flag（单元标志）写入 L0C 搬出指令，用于与 `TMATMUL<AccPhase>` 配对完成
Cube 到 Fixpipe 的硬件同步，从而省去显式的 `set_flag`/`wait_flag`。
仅在存在对应后端实现的目标上暴露（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品、
Ascend 950PR/Ascend 950DT 和 CPU 模拟器），适用范围与配对规则见下方实现检查。

`TINSERT_FP(...)` 为历史 fp 量化形式保留源码兼容入口，并直接映射到无 `mode` 的
`TINSERT_IMPL(dst, src, fp, indexRow, indexCol)` 路径。规范同名 `TINSERT(..., fp, ...)`
重载仅在 `FpTileData::Loc == TileType::Scaling` 时参与匹配。
`TINSERT_FP` 同样提供 `STPhase` 版本，与 `TMOV_FP` / `TSTORE_FP` 对齐，语义与规范接口一致。

## 约束

### 通用约束 / 检查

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
  `tinsert` 的 4 个定向用例（`TInsertTest.case_acc2mat_*`）全部通过，max diff 均为 0，
  覆盖基线、`Final` 和 `Partial` 后接 `Final`。
- `TINSERT` 有以下重载族：
    - 普通插入：`TINSERT(dst, src, indexRow, indexCol)`
    - relu形式：`TINSERT<..., reluMode>(dst, src, indexRow, indexCol)`
    - 累加器到向量形式：`TINSERT<..., mode, reluMode>(dst, src, indexRow, indexCol)`
    - 标量量化形式：`TINSERT<..., reluMode>(dst, src, preQuantScalar, indexRow, indexCol)` 和 `TINSERT<..., mode, reluMode>(dst, src, preQuantScalar, indexRow, indexCol)`
    - 向量量化形式：`TINSERT<..., FpTileData, reluMode>(dst, src, fp, indexRow, indexCol)`、
      `TINSERT_FP<..., reluMode>(dst, src, fp, indexRow, indexCol)`，以及目标支持的
      `TINSERT<..., FpTileData, mode, reluMode>(dst, src, fp, indexRow, indexCol)` Acc-to-Vec 路由
    - NZ split 形式 *(A5、kirin9030、kirinX90、kirin9050 和 CPU 模拟器)*：`TINSERT<TInsertMode::SPLIT2>(dst, src, indexRow, indexCol)` 或 `TINSERT<TInsertMode::SPLIT4>(...)`
- `reluMode` 取值为 `ReluPreMode::{NoRelu, NormalRelu}`。
- `mode` 取值为 `AccToVecMode::{SingleModeVec0, SingleModeVec1, DualModeSplitM, DualModeSplitN}`。
  向量量化 `fp + mode` 重载仅在存在对应后端实现的目标上暴露
  （A5、kirin9030、kirinX90 和 CPU 模拟器）。
- 运行时边界：`indexRow + src.ValidRow <= dst.Rows` 且 `indexCol + src.ValidCol <= dst.Cols`（在包含边界检查的路径中通过 `PTO_ASSERT` 检查，仅在定义 `_DEBUG` 时生效；A2/A3 Acc → Mat 检查物理维度 `SrcTileData::Rows`/`Cols`）。

### Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品实现检查

- 支持的tile类型对：`TileType::Acc → TileType::Mat` 和 `TileType::Vec → TileType::Vec`。

- **Acc → Mat**（`TileType::Acc → TileType::Mat`）：
    - 源布局必须为 `(BFractal: ColMajor, SFractal: RowMajor)`。
    - 目标布局必须为 `(BFractal: ColMajor, SFractal: RowMajor)`，且 `SFractalSize == 512`。
    - `Dst.Cols * sizeof(DstDType)` 必须是 `32` 字节的倍数且非零。
    - 运行时 `PTO_ASSERT` 检查物理边界 `indexRow + SrcTileData::Rows <= DstTileData::Rows` 与 `indexCol + SrcTileData::Cols <= DstTileData::Cols`。
    - **普通 / relu**（非量化）支持的dtype对：
        - `float` Acc → `half`、`bfloat16_t`
    - **标量量化** 支持的dtype对：
        - `float` Acc → `int8_t`
        - `int32_t` Acc → `int8_t`、`uint8_t`、`half`、`int16_t`
    - **向量量化**（`TINSERT` 含 `FpTileData`；历史 `TINSERT_FP` 别名）支持的dtype对：
        - `float` Acc → `int8_t`
        - `int32_t` Acc → `int8_t`、`uint8_t`、`half`、`int16_t`
    - 规范向量量化重载要求提供 `FpTileData` Scaling 操作数（`TileType::Scaling`）；
      `TINSERT_FP(...)` 保持历史源码兼容，并由所选后端实现继续检查合法性。

- **Vec → Vec**（`TileType::Vec → TileType::Vec`，仅普通重载）：
    - `DstTileData::DType` 必须等于 `SrcTileData::DType`；支持的元素类型：`int8_t`、`uint8_t`、`int16_t`、`uint16_t`、`half`、`bfloat16_t`、`float`、`int32_t`、`uint32_t`。
    - 源和目标布局必须匹配：同为 ND（`isRowMajor, SFractal: NoneBox`）或同为 NZ（`!isRowMajor, SFractal: RowMajor`）。
    - 编译期边界以静态 `ValidRow`/`ValidCol`（`> 0` 时）或物理 `Rows`/`Cols`（`DYNAMIC` 时）与 `DstTileData::Rows`/`Cols` 比较，支持从物理尺寸更大的源 Tile 插入合法静态子视图；动态有效行或列数为 0 时在边界检查后直接返回。
    - ND路径：源和目标的 `RowStride * sizeof(T)` 须 32 字节对齐；非 `1×1` 传输要求 `validCol * sizeof(T)` 按 2 字节对齐且 `indexCol * sizeof(T)` 按 32 字节对齐。按条件分发至 32 字节对齐的 `copy_ubuf_to_ubuf`、`copy_ubuf_to_ubuf` 加 16 位 `vcopy` 尾块处理，或 `1×1` 标量拷贝。
    - NZ路径：非 `1×1` 传输要求 `Rows`/`indexRow` 按 16 对齐、`Cols`/`indexCol` 按 `c0` 对齐且 `validCol * sizeof(T)` 按 2 字节对齐；静态 `1×1` 走标量拷贝。

### Ascend 950PR/Ascend 950DT实现检查

除了Acc → Mat路径外，Ascend 950PR/Ascend 950DT还支持Acc → Vec、Vec → Vec、Vec → Mat和NZ split路径。

- **Acc → Mat**（`TileType::Acc → TileType::Mat`）：
    - 源Acc类型必须是 `float` 或 `int32_t`；源布局必须为 `(BFractal: ColMajor, SFractal: RowMajor)`。
    - 目标布局必须为 `(!isRowMajor, SFractal: RowMajor)`（NZ格式）。
    - **非量化**（普通 / relu）目标类型：
        - `float` Acc → `half`、`bfloat16_t`、`float`
        - `int32_t` Acc → `int32_t`
    - **标量量化** 目标类型：
        - `float` Acc → `int8_t`、`uint8_t`、`hifloat8_t`、`half`、`bfloat16_t`、`float8_e4m3_t`、`float`
        - `int32_t` Acc → `int8_t`、`uint8_t`、`half`、`bfloat16_t`
    - **向量量化**（`TINSERT` 含 `FpTileData`；历史 `TINSERT_FP` 别名）目标类型：与标量量化相同。

- **Acc → Vec**（`TileType::Acc → TileType::Vec`）：
    - 源Acc类型必须是 `float` 或 `int32_t`；源布局必须为 `(BFractal: ColMajor, SFractal: RowMajor)`。
    - **非量化**（普通 / relu）目标类型：
        - `float` Acc → `half`、`bfloat16_t`、`float`
        - `int32_t` Acc → `int32_t`
    - **标量量化** 目标类型：
        - `float` Acc → `int8_t`、`uint8_t`、`hifloat8_t`、`half`、`bfloat16_t`、`float8_e4m3_t`、`float`
        - `int32_t` Acc → `int8_t`、`uint8_t`、`half`、`bfloat16_t`
    - **向量量化**（`TINSERT` 含 `FpTileData`；历史 `TINSERT_FP` 别名）目标类型：与标量量化相同。
    - 目标布局必须为以下之一：NZ-to-NZ（`!isRowMajor, SFractal: RowMajor`）、NZ-to-ND（`isRowMajor, SFractal: NoneBox`）或NZ-to-DN（`!isRowMajor, SFractal: NoneBox`）。
    - `AccToVecMode` 选择 `SingleModeVec0`、`SingleModeVec1`、`DualModeSplitM` 或 `DualModeSplitN`。
    - 双目标模式（`DualModeSplitM`、`DualModeSplitN`）要求 `QuantMode_t::NoQuant` 且 `ReluPreMode::NoRelu`，不支持 NZ-to-DN 路径，并在 A6/A6R2 上编译期拒绝。
    - 对于32位目标类型（`float`/`int32_t`），使用 `DualModeSplitN` 时切分前的 `ValidCol` 必须是 `32` 的整数倍。
    - `Acc → ConvTile`（`TileType::Vec`、5D `NCHW`/`NCDHW`、`CompactMode::Null`、`SingleModeVec0`/`SingleModeVec1`）走 NZ-to-DN 路径，并检查 `dstStride` 非零且 `dstStride * sizeof(dstType)` 为 `32` 字节的倍数。

- **Vec → Vec**（`TileType::Vec → TileType::Vec`）：
    - `DstTileData::DType` 必须等于 `SrcTileData::DType`。
    - 支持的元素类型：`half`、`bfloat16_t`、`float`、`int32_t`、`int8_t`、`hifloat8_t`、`float8_e4m3_t`、`float8_e5m2_t`、`float8_e8m0_t`、`float4_e2m1x2_t`、`float4_e1m2x2_t`。
    - 源和目标布局必须匹配：同为 ND（`isRowMajor, SFractal: NoneBox`）或同为 NZ（`!isRowMajor, SFractal: RowMajor`）。
    - 编译期边界以静态 `ValidRow`/`ValidCol`（`> 0` 时）或物理 `Rows`/`Cols`（`DYNAMIC` 时）与 `DstTileData::Rows`/`Cols` 比较（ND 检查行列，NZ 检查列），支持从物理尺寸更大的源 Tile 插入合法静态子视图并保留父 Tile 的 `RowStride`；动态有效行或列数为 0 时在边界检查后直接返回。
    - ND路径：分发选择 `copy_ubuf_to_ubuf`（stride、`indexCol` 与 `validCol` 均 32 字节对齐）、`vlds`/`vsts`（stride 与 `indexCol` 32 字节对齐、未对齐 `validCol`）、`vlds`/`vstus`/`vstas`（`srcRowStride` 32 字节对齐、未对齐 `dstRowStride` 或 `indexCol`）、`vldas`/`vldus`/`vstus`/`vstas`（未对齐 `srcRowStride`）或标量拷贝（非 FP4 的 `1×1` 元素）。接近 UB 末尾的向量尾块加载会回退至有界 `vgatherb` 以避免 UB 越界。
    - ND FP4（`float4_e2m1x2_t`、`float4_e1m2x2_t`）：按逻辑元素计数（每字节 2 个元素）；`SrcRowStride`、`DstRowStride`、`validCol` 与 `indexCol` 须按 64 元素（32 字节）对齐；仅走 DMA 路径（不进入 `1×1` 标量路径）。
    - NZ路径：使用 `ComputeNZBlockParams`（FP4 使用 `CeilDivision(validCol, 2)` 和 `indexCol / 2`）进行分形块 `copy_ubuf_to_ubuf`。

- **Vec → Mat**（`TileType::Vec → TileType::Mat`，UB → L1）：
    - `DstTileData::DType` 必须等于 `SrcTileData::DType`。
    - 支持的元素类型：`half`、`bfloat16_t`、`float`、`int32_t`、`int8_t`、`hifloat8_t`、`float8_e4m3_t`、`float8_e5m2_t`、`float8_e8m0_t`、`float4_e2m1x2_t`、`float4_e1m2x2_t`。
    - DN 源布局（`!isRowMajor, SFractal: NoneBox`）在编译期拒绝。
    - ND路径：源必须为 `isRowMajor`（且 `SFractal != ColMajor`）；使用 `copy_ubuf_to_cbuf`。按行 burst 要求每行至少 `BLOCK_BYTE_SIZE`（32 字节；精确行步长需 32 字节对齐，更窄行回退为单次 `CeilDivision(totalBytes, 32)` burst）。
    - NZ路径：源必须为 `(!isRowMajor, SFractal: RowMajor)`；使用 `ComputeNZBlockParams` 进行分形块 `copy_ubuf_to_cbuf`。对于 `float4_e2m1x2_t`、`float4_e1m2x2_t`，字节寻址使用 `CeilDivision(validCol, 2)` 和 `indexCol / 2`。
    - ZN路径：源和目标都必须为 `(isRowMajor, SFractal: ColMajor)`；使用 `ComputeZNBlockParams` 进行分形块 `copy_ubuf_to_cbuf`。ZN 是 NZ 的转置对偶：行是分形维度，列是自由维度。`indexRow` 和 `validRow` 必须按分形行宽（`BLOCK_BYTE_SIZE / sizeof(T)`）对齐；`indexCol` 和 `validCol` 不受此对齐要求限制。对于 `float4_e2m1x2_t`、`float4_e1m2x2_t`，`validRow` 和 `indexRow` 在字节寻址时减半。

- **NZ Split**（`TInsertMode::SPLIT2` / `TInsertMode::SPLIT4`，以下为 A5 行为，CPU 也模拟此搬运方式）：
    - 目标必须为 `TileType::Mat`；源必须为 `TileType::Vec`。
    - `DstTileData::DType` 必须等于 `SrcTileData::DType`。
    - 源必须为NZ格式：`(!isRowMajor, SFractal: RowMajor)`。
    - 支持的元素类型：`half`、`bfloat16_t`、`float`、`int32_t`、`int8_t`、`hifloat8_t`、`float8_e4m3_t`、`float8_e5m2_t`、`float8_e8m0_t`、`float4_e2m1x2_t`、`float4_e1m2x2_t`。
    - `validRow` 对齐到 `FRACTAL_NZ_ROW`（16）用于burst计算；动态有效行或列数为 0 时直接返回。
    - 将 `copy_ubuf_to_cbuf` 的总burst拆分为2或4个子传输，前 `SplitCount - 1` 段各处理 `totalBurstNum / SplitCount` 个列块（当 `totalBurstNum < SplitCount` 时跳过零块分段），最后一段处理剩余列块。
    - 实际复制覆盖完整的 32 字节列块和 `ceil16(validRow)` 行，包含逻辑有效窗口之外的行尾、列尾。
      源和目标都必须为这些补齐区域提供存储空间。
    - 源列块的行步长：`CompactMode::Null` 取 `SrcTileData::Rows`，`RowPlusOne` 取
      `ceil16(validRow) + 1`，其他模式（`Normal` 和 `RowAlignedPadding`）取 `ceil16(validRow)`；
      目标取 `DstTileData::Rows`。
      这些行步长乘以 32 即为字节步长。
    - FP4 的列数和列偏移以逻辑元素计数，每两个元素共用一个字节。
    - CPU_SIM 遵循上述类型、布局和数据搬运规则。

## 示例

### 自动（Auto）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

// Vec -> Mat 插入（NZ 布局）
void example_auto() {
  using SrcT = Tile<TileType::Vec, half, 16, 32, BLayout::ColMajor, 16, 32, SLayout::RowMajor>;
  using DstT = Tile<TileType::Mat, half, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor>;
  SrcT src;
  DstT dst(16, 32);
  TINSERT(dst, src, /*indexRow=*/0, /*indexCol=*/0);
}
```

### 手动（Manual）

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

// Vec -> Mat 插入（NZ 布局，手动缓冲分配）
void example_manual() {
  using SrcT = Tile<TileType::Vec, half, 16, 32, BLayout::ColMajor, 16, 32, SLayout::RowMajor>;
  using DstT = Tile<TileType::Mat, half, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor>;
  SrcT src;
  DstT dst(16, 32);
  TASSIGN(src, 0x0);
  TASSIGN(dst, 0x0);
  TINSERT(dst, src, /*indexRow=*/0, /*indexCol=*/0);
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
  Tile<TileType::Mat, float, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor> l1;
  TASSIGN(a, 0x0);
  TASSIGN(b, 0x0);
  TASSIGN(c, 0x0);
  TASSIGN(l1, 0x2000);
  // 数据就绪后再搬出：两条指令之间不需要显式 set_flag/wait_flag
  TMATMUL<AccPhase::Final>(c, a, b);
  TINSERT<STPhase::Final>(l1, c, /*indexRow=*/0, /*indexCol=*/0);

  // 同一块 L0C 分多次搬出时，非末次用 Partial 不释放 unit flag，末次用 Final 释放
  // TINSERT<STPhase::Partial>(l1, c, /*indexRow=*/0, /*indexCol=*/0);
  // TINSERT<STPhase::Final>(l1, c, /*indexRow=*/0, /*indexCol=*/0);
}
```
