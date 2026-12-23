# TDEQUANT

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

![TDEQUANT tile operation](../../figures/isa/TDEQUANT.svg)

## 简介

`TDEQUANT` 支持两类反量化操作：

- **整数仿射反量化（Atlas A2/A3 与 Ascend 950PR/A5）：** 使用每行 FP32 `scale` 与 `offset` 将量化整数 Tile（`S8` / `S16`）反量化为 `FP32`：

  $$ \mathrm{dst}_{i,j} = (\mathrm{src}_{i,j} - \mathrm{offset}_{i}) \cdot \mathrm{scale}_{i} $$

- **微缩（MX / NV）块反量化（Ascend 950PR/A5 与 CPU 仿真）：** 使用每 32 元素共享的 `E8M0` 指数（沿最后一维分组，组大小 $G = 32$），将 `MXFP8`（`e4m3fn`）或打包 `MXFP4_E2M1`（`uint8_t` 或 `float4_e2m1x2_t`）反量化为 `FP32` 或 `BF16`：

  $$ \mathrm{dst}_{r,c} = \mathrm{decode}(\mathrm{src}_{r,c}) \cdot \mathrm{scale}_{\mathrm{E8M0}}(e_{r,\lfloor c/32 \rfloor}) $$

## 数学语义

### 整数仿射反量化

概念上，对于有效区域中的每个元素 `(i, j)`：

$$ \mathrm{dst}_{i,j} = \bigl(\mathrm{src}_{i,j} - \mathrm{offset}_{i}\bigr) \cdot \mathrm{scale}_{i} $$

- `src`：量化后的整数码（`S8` 或 `S16`）。
- `scale`、`offset`：每行的 FP32 反量化参数（按行索引 `i` 选取参数组，沿列方向广播到整行）；`scale` 的有效列数 `paraCols = max(1, scale.GetValidCol())`，参数列下标 `paraCol = min(j, paraCols - 1)` 仅用于在参数 Tile 多列时钳位读取列下标（典型用法每行 1 个标量，`paraCols = 1`），参数组本身由行 `i` 决定。
- 与 `TQUANT` 整数仿射量化互逆：`TQUANT` 中 $q = \mathrm{round}(x / \mathrm{scale}) + \mathrm{offset}$，故 $x = (q - \mathrm{offset}) \cdot \mathrm{scale}$。

### 微缩（MX / NV）块反量化

对于每个分组 $g = (r, \lfloor c / 32 \rfloor)$ 及其 8 位 `E8M0` 指数字节 $e_g \in [0, 255]$，缩放系数解码遵循 OCP MX v1.0（同时兼容 OCP MX 与 NV E8M0）：

| `E8M0` 字节 $e_g$ | 解码后的缩放值 | FP32 位表示 | BF16 位表示 |
|-------------------|----------------|-------------|-------------|
| `0x00` | $2^{-127}$（最小次正规缩放） | `0x00400000` | `0x0040` |
| `0x01`..`0xFE` | $2^{e_g - 127}$ | `(e_g << 23)` | `(e_g << 7)` |
| `0xFF` | `qNaN` 哨兵值 | `0x7FC00000` | `0x7FC0` |

- `MXFP8` 按 IEEE/OCP `float8_e4m3fn` 解码（`0x7F`/`0xFF` 为 `NaN`），乘以 FP32 组缩放系数后输出 `FP32` 或 RNE 舍入的 `BF16`。
- `MXFP4_E2M1` 按每字节打包 2 个编码（低 4 位为偶数列、高 4 位为奇数列）解包为精确 `BF16` E2M1 值，乘以 `BF16` 组缩放系数（对所有 2 的幂次精确）后输出 `BF16` 或上转为 `FP32`。

> 除非另有说明，语义在有效区域内定义，目标相关行为标记为实现定义。`scale` 与 `offset` 均为 ISA 可见的 Tile 操作数；MX 重载中的 `scratch` 为调用方提供的 UB 暂存 Tile。

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`。
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

### 整数仿射反量化（`S8` / `S16` → `FP32`）

```cpp
template <typename TileDataDst, typename TileDataSrc, typename TileDataPara, typename... WaitEvents>
PTO_INST RecordEvent TDEQUANT(TileDataDst &dst, TileDataSrc &src, TileDataPara &scale, TileDataPara &offset,
                              WaitEvents &...events);
```

| 参数 | 方向 | 含义 |
|------|------|------|
| `dst` | 输出 | 反量化结果 Tile，`FP32`，行主序 |
| `src` | 输入 | 量化源 Tile，`S8` 或 `S16`，行主序，有效形状与 `dst` 相同 |
| `scale` | 输入 | 每行反缩放系数，`FP32`，沿列广播 |
| `offset` | 输入 | 每行零点偏移，`FP32`，沿列广播 |
| `events...` | 输入 | 等待事件（`WaitEvents`），指令前隐式 event synchronization |

`scale` 与 `offset` 必须为同一类型（`TileDataPara`），且其 dtype 与 `dst` 一致（均为 `FP32`）。

### 微缩块反量化（`MXFP8` / `MXFP4_E2M1`，A5 与 CPU 仿真）

```cpp
template <auto quant_type, typename TileDataDst, typename TileDataSrc, typename TileDataExp,
          typename TileDataScratch, typename... WaitEvents>
PTO_INST RecordEvent TDEQUANT(TileDataDst &dst, TileDataSrc &src, TileDataExp &exp, TileDataScratch &scratch,
                              WaitEvents &...events);
```

| 参数 | 方向 | 含义 |
|------|------|------|
| `quant_type` | 模板参数 | `QuantType::MXFP8` 或 `QuantType::MXFP4_E2M1` |
| `dst` | 输出 | 反量化后的 `FP32` 或 `BF16` 行主序 Tile，有效形状为 $M \times N$ |
| `src` | 输入 | `MXFP8`：`uint8_t` / `int8_t`（$M \times N$）；`MXFP4_E2M1`：`float4_e2m1x2_t`（逻辑形状 $M \times N$，物理行步长 $N/2$ B）或打包 `uint8_t`（$M \times \lceil N/2 \rceil$） |
| `exp` | 输入 | `uint8_t` E8M0 共享指数：一维平坦 `[1, G_total]` 或二维 `[M, expColStride]`（有效形状 `[M, ceil(N/32)]`） |
| `scratch` | 暂存 | 调用方提供的 32 字节对齐 UB 暂存 Tile，容量需满足下表最小字节要求 |
| `events...` | 输入 | 等待事件（`WaitEvents`） |

## Tile尺寸、Scratch 预算与数据类型

### 整数仿射反量化（`S8` / `S16` → `FP32`）

对于源/目的 Tile 有效形状 $M \times N$：

| Tile | dtype | 有效形状 | 布局 | 说明 |
|------|-------|---------|------|------|
| `dst` | `float32_t` | $M \times N$ | RowMajor | 反量化结果 |
| `src` | `int8_t` 或 `int16_t` | $M \times N$ | RowMajor | 量化整数码；dtype 决定解包路径 |
| `scale` | `float32_t` | $M \times 1$（每行） | ColMajor / 行广播 | 沿列广播（`BRC_B32`） |
| `offset` | `float32_t` | $M \times 1$（每行） | ColMajor / 行广播 | 沿列广播（`BRC_B32`） |

> `scale`/`offset` 的有效行数必须等于 `dst` 的有效行数；典型用法为每行 1 个标量（形状 $M \times 1$）。

### 微缩块反量化（`MXFP8` / `MXFP4_E2M1`，A5 UB = 256 KB）

设 $G_{\text{row}} = \lceil N / 32 \rceil$、$G_{\text{total}} = M \cdot G_{\text{row}}$。`scratch` 所需最小容量（静态有效 Tile 由编译期 `PTO_STATIC_ASSERT` 校验，动态场景由运行时 `PTO_ASSERT` 校验）为：

| 模式 | `src` dtype | `dst` dtype | 最小 `scratch` 容量 | `src` 物理行字节步长 |
|------|-------------|-------------|---------------------|----------------------|
| `MXFP8` → `FP32` | `uint8_t` / `int8_t` | `float` | `8 * G_total` B（2× FP32 缩放表） | `TileDataSrc::Cols` |
| `MXFP8` → `BF16` | `uint8_t` / `int8_t` | `bfloat16_t` | `8 * G_total` B（2× FP32 缩放表） | `TileDataSrc::Cols` |
| `MXFP4_E2M1` → `BF16` | `uint8_t` 或 `float4_e2m1x2_t` | `bfloat16_t` | `2 * G_total` B（1× BF16 缩放表） | `Cols / kPackedElementsPerByte` |
| `MXFP4_E2M1` → `FP32` | `uint8_t` 或 `float4_e2m1x2_t` | `float` | `4 * G_total` B（2× BF16 缩放表） | `Cols / kPackedElementsPerByte` |

- 所有 Tile（`src`、`exp`、`scratch`、`dst`）总占用须在 Ascend 950PR（A5）的 256 KB Unified Buffer 内，且起始偏移按 32 字节对齐。
- 当 `exp` 为二维带步长 Tile（`expColStride > G_row`）时，`TDEQUANT` 自动将其紧凑排布至 `scratch` 中按 32 字节对齐的子区域，无需额外暂存缓冲区。

## 支持的输入dtype

| 路径 | 源 dtype | 目的 dtype | 参数 / 缩放 dtype | 说明 |
|------|----------|------------|-------------------|------|
| 整数仿射 | `S8`（`int8_t`） | `FP32` | `FP32`（`scale`、`offset`） | A2/A3/A5；无需 `scratch` |
| 整数仿射 | `S16`（`int16_t`） | `FP32` | `FP32`（`scale`、`offset`） | A2/A3/A5；无需 `scratch` |
| `MXFP8`（仅 A5 与 CPU） | `uint8_t` / `int8_t` | `FP32` / `BF16` | `uint8_t`（`E8M0`）+ `scratch` | 单 VF 融合缩放解码与反量化 |
| `MXFP4_E2M1`（仅 A5 与 CPU） | `uint8_t` / `float4_e2m1x2_t` | `BF16` / `FP32` | `uint8_t`（`E8M0`）+ `scratch` | 每字节打包 2 个 E2M1 码 |

## Ascend 950PR（A5）算法与优化技术

所有 `TDEQUANT` 路径均在 `PIPE_V` 的单个 `__VEC_SCOPE__` 内完成，且常规加载/存储内循环不使用 `POST_UPDATE`（保留编译器循环融合能力）：

- **整数仿射反量化（`S8` / `S16` → `FP32`）：**
  - 将 `PAT_ALL` 与唯一的列尾部动态谓词提升至行循环外一次生成，消除循环内逐次 `PLT` 开销。
  - 对单 VL 行（`validCols <= 64`）将嵌套循环拍平为 2 行展开的 `RV_VLOOPv2` 硬件循环，消除 1 次迭代内循环并充分饱和双 EXU 发射。
  - 对更宽的行（`validCols >= 128`），按 128 元素成对使用 `UNPK_B8` + `PART_P0`/`PART_P2`（`S8`）或完整 VL `NORM` + `PART_EVEN`/`PART_ODD`（`S16`）并配合 `INTLV_B32` 存储，使加载次数较 64 元素解包减半。
- **MXFP8 → FP32 / BF16：**
  - 缩放解码每次通过 `UNPK4_B8` + 位移 + OCP `0x00`/`0xFF` 修正解码 64 个 E8M0 字节，并以单次自交错 `INTLV_B32` 存储写出 2 倍冗余 FP32 缩放表（由于硬件 `INTLV_B32` 忽略谓词，非完整尾部改用有界 `vintlv` + 谓词化 `NORM_B32` 存储）。
  - 主数据循环采用 `UNPK_B8` 中间工作布局（一次加载 128 B 并零扩展为 16 位通道，将单端口特殊加载减半）+ `PART_P0`/`PART_P2` 奇偶上转 + `E2B_B32` 缩放广播，最终以 `INTLV_B32` 存储输出 `FP32` 或经 `PART_EVEN`/`PART_ODD` + `vor` + `NORM_B16` 输出 `BF16`。
- **MXFP4_E2M1 → BF16 / FP32：**
  - 通过 `US_B8` 每次解码 128 个 E8M0 字节，生成紧凑（输出 `BF16`）或 2 倍冗余（输出 `FP32`）的 BF16 缩放表。
  - **BF16 输出：** 采用 `UNPK_B8`（单次加载 256 个 FP4 值）+ `PART_P0`/`PART_P2` 成对流 + `E2B_B16` + `INTLV_B32` 存储。
  - **FP32 输出：** 采用 2× 展开的 `UNPK4_B8` + `E2B_B16` + `PART_EVEN`/`PART_ODD` + `INTLV_B32` 主循环（仅占 10 个活跃向量寄存器，避免 4× 展开带来的寄存器压力停顿）。
  - **非对齐 FP4 尾部与二维步长行：** 奇数组 FP4 字节偏移（`16 mod 32`）通过按 32 字节向下对齐的 `NORM` 读取（`byteOff & ~31`）与 `vselr` 收集完成，彻底消除向量非对齐异常；所有非完整尾部均通过有界谓词化 `NORM` 存储写回。
  - **二维带步长 E8M0 紧凑化：** 在解码前使用零起始 `RV_VLOOPv2` 循环将二维带步长 E8M0 紧凑收集至 `scratch` 中 32 字节对齐的偏移位置。

## 编码

TDEQUANT（整数仿射）属于 TEPL（Tile Elementwise Pipeline）复合变换类指令：

| 字段 | 取值 |
|------|------|
| Mode | 3（复合变换） |
| Function | 11 |
| TileOp | `0x6B` |
| 操作数（`B.IOT`） | `dst, src, scale, offset` |

## 约束

| 约束 | 适用范围 | 原因 |
|------|---------|------|
| `dst`、`src` 必须行主序 | 所有目标 | 按行 / 按组顺序布局 |
| `dst` 与 `src` 逻辑有效形状相同（$M \times N$） | 仿射与类型化 MX | 逐元素一一对应（`uint8_t` 打包 FP4 使用 `M × ceil(N/2)`） |
| `scale`、`offset` 有效行数 == `dst` 有效行数 | 整数仿射 | 每行一组参数 |
| `dst`/`scale`/`offset` dtype 必须一致且为 `FP32` | 整数仿射 | 仿射反量化输出精度 |
| `scratch` 容量 >= `8 * G_total` B（MXFP8）、`4 * G_total` B（MXFP4→FP32）、`2 * G_total` B（MXFP4→BF16） | MX（A5 与 CPU） | 防止越界覆写 UB 后续区域；由静态/运行时断言强制校验 |
| 打包 FP4 的 `validCols` 须为偶数 | MXFP4_E2M1 | 每字节打包 2 个 FP4 值 |

## 示例

```cpp
// 整数仿射反量化（int8/int16 -> FP32）
TDEQUANT(dstTile, srcTile, scaleTile, offsetTile);

// MXFP8 反量化（uint8 E4M3 + uint8 E8M0 -> FP32 或 BF16）
TDEQUANT<pto::QuantType::MXFP8>(dstTile, srcFp8Tile, expTile, scratchTile);

// MXFP4 E2M1 反量化（uint8 或 float4_e2m1x2_t + uint8 E8M0 -> BF16 或 FP32）
TDEQUANT<pto::QuantType::MXFP4_E2M1>(dstTile, srcFp4Tile, expTile, scratchTile);
```

完整 ST 示例见 `tests/npu/a5/src/st/testcase/tdequant/`（A5）、`tests/npu/a2a3/src/st/testcase/tdequant/`（A2/A3）及 `tests/cpu/st/testcase/tdequant/`（CPU 参考实现）。

## 附录：A5 反量化实现细节

### A.1 无分支 E8M0 解码（`0x00` 与 `0xFF` 处理）

每个 E8M0 字节 `e` 表示 `2^(e - 127)`（`0x00 -> 2^-127` 次正规数，`0xFF -> NaN`）。A5 避免逐组分支，每次向量迭代并行解码 64 个（FP32）或 128 个（BF16）指数：

```text
  E8M0 字节 e (0..255)
    ├── BF16 路径：w = (e << 7) & 0x7FFF     # 清除第 15 位（0x00 -> 0x0000, 0xFF -> 0x7F80）
    │              若 (w - 0x0080) >= 0x7F00：w |= 0x0040   # 0x00 -> 0x0040 (2^-127), 0xFF -> 0x7FC0 (NaN)
    └── FP32 路径：w = (e << 23)
                   若 (w - 0x00800000) >= 0x7F000000：w |= 0x00400000  # 0x00 -> 2^-127, 0xFF -> NaN
```

### A.2 二维指数紧致聚集与 Scratch 内存布局

当 `exp` 带有二维行步长（`ExpCols > groupsPerRow`）时，先将各行有效指数紧致聚集到 `scratch` 尾部一处 **32 字节对齐** 偏移，再执行展平解码，确保前向写出的缩放表不会覆写尚未读取的 E8M0 字节：

```text
  scratch 缓冲区（总容量 >= K * G 字节；MXFP8: K=8，MXFP4->FP32: K=4，MXFP4->BF16: K=2）：
  +----------------------------------------------------+----------------------+
  | 前向写出的解码缩放表 (0 .. K*G - 1)                | 紧致 E8M0（G 字节）   |
  |   MXFP8：倍增 FP32（8 B/组，INTLV_B32）            | 置于尾部 32 B 对齐偏移 |
  |   MXFP4->FP32：倍增 BF16（4 B/组，INTLV_B16）      | （先读后写，不冲突）   |
  |   MXFP4->BF16：紧致 BF16（2 B/组，NORM_B16）       |                      |
  +----------------------------------------------------+----------------------+
```

由于 `INTLV_B32` / `INTLV_B16` 每组写出 2 份副本（使阶段 2 可用 `E2B_B32` / `E2B_B16` 零 SLIDE 广播），`scratch` 必须满足完整 `K * G` 字节容量，避免越界覆写后续 UB 区域。

### A.3 32 字节对齐的 MXFP4 尾部加载

每个 MXFP4 组占 16 字节（32 个元素），奇数编号组位于 `16 mod 32`，直接以 `UNPK4_B8` 加载会触发 32 字节非对齐告警。MXFP4→FP32 尾部路径对奇数组将基址向下对齐 16 字节到前一个 32 字节边界并提取高半段数据，保证全程零非对齐向量访存。

### A.4 传统整数仿射（`S8` / `S16 → FP32`）向量化

- **`validCols <= 64`（每行 1 VL）：** 将行谓词外提至循环外，对连续布局按 2 行展开，使两组独立 `vlds -> vcvt -> vadd -> vmul -> vsts` 流水同时打满双 EXU。
- **`validCols >= 128`：** 每步加载 128 元素（`S8` 用 `UNPK_B8`，`S16` 用 `NORM`），拆分为偶/奇两个 FP32 VL 完成偏置与缩放，并通过 `INTLV_B32` 单次写出 512 字节。
