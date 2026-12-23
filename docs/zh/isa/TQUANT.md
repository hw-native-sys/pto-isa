# TQUANT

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

![TQUANT tile operation](../../figures/isa/TQUANT.svg)

## 简介

将高精度Tile（`FP32` / `BF16` / `FP16`）量化为低精度格式，同时生成量化的数据Tile以及辅助的每组指数 / 最大值 / 缩放Tile。目标格式、缩放算法和分组轴均为编译期模板参数。

| 目标格式族 | 格式 | 分组方式 | 缩放算法 |
|-----------|------|---------|---------|
| **Microscaling (MX)** | MXFP8 (e4m3)、MXFP4 (e2m1) | 每32个元素共享一个指数 | OCP、NV |
| **Integer** | INT8（对称 / 非对称） | 每Tile一个scale（+ 可选offset） | 仿射 |

## 量化流程

### MX格式（3阶段，组大小G = 32）

对于Tile $x \in \mathbb{R}^{M \times N}$，沿 `grp_axis` 分组（ND：axis-1/列；DN：axis-0/行）：

| 阶段 | 操作 | 输出 |
|------|------|------|
| **1. 组内最大值** | $m_g = \max_{i \in g} \|x_i\|$ | `max`（scratch，FP） |
| **2. 指数 + 缩放** | $s_g = \mathrm{biasedExp}(m_g) - e_{\max}$；$\alpha_g = 2^{254 - s_g}$ | `exp`（E8M0，1字节(Byte)/组）、`scaling`（scratch，FP） |
| **3. 缩放 + 类型转换** | $q_i = \mathrm{clip}_{[-V_{\max},V_{\max}]}(x_i \cdot \alpha_g) \to$ 目标格式 | `dst`（FP8 / 打包FP4） |

- $e_{\max}$ = 目标格式最大指数（e4m3为8，e2m1为1）。
- $V_{\max}$ = 目标格式MAX_NORM（e4m3为448，e2m1为6）。
- 阶段1–2使用精确的IEEE-754位操作（无FP `log`/`floor`）；阶段3使用硬件类型转换 + 随机舍入（`SPR.CTRL[50]=1`）。
- **ND**（"normal direction"，`grp_axis=1`）：每32个连续**列**为一组——默认/标准分组方式。**DN**（`grp_axis=0`）：每32个连续**行**为一组——转置式axis-0分组；指数Tile形状 `M̂×N`，`M̂ = M/32`。

### Integer INT8（仿射，5阶段类型转换）

- **INT8_SYM：** $q_i = \mathrm{clip}(\mathrm{round}(x_i \cdot \mathrm{scale}), -128, 127)$。
- **INT8_ASYM：** $q_i = \mathrm{clip}(\mathrm{round}(x_i \cdot \mathrm{scale}) + \mathrm{offset}, 0, 255)$。

无分组结构；`scale` 是每Tile的FP32乘数（通常为量化步长的倒数），非对称模式下的 `offset` 为每Tile的FP32标量/向量。为避免二次舍入，Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品上的类型转换链为 `FP32 → S32 → FP16 → INT8`；Ascend 950PR/Ascend 950DT使用原生广播 + 类型转换（无需 `tmp`）。输入必须为 **FP32**。Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品上全部中间结果 —— scale/offset 广播、缩放后的FP32块与类型转换链 —— 都存放在 `tmp` 中；`src` 不会被写入，调用方可自行决定是否复用输入（见下方 INT8 `tmp` 预算）。

例如，当 `x = 2` 且 `scale = 0.5` 时，对称模式在裁剪前得到 `round(2 * 0.5) = 1`；`scale` 不是除数。

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`。
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

### MX—分组式（`grp_axis` + `MxQuantAlg`）—推荐

```cpp
template <int grp_axis, auto mx_alg, typename TileDataOut, typename TileDataSrc,
          typename TileDataExp, typename TileDataMax, typename TileDataScaling, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &...events);
```

| 模板参数 | 取值 | 含义 |
|---------|------|------|
| `grp_axis` | `0` = DN（axis-0分组）、`1` = ND（axis-1分组） | 量化分组轴 |
| `mx_alg` | `MxQuantAlg::OcpMxFp8E4M3`、`NvMxFp8E4M3`、`OcpMxFp4E2M1`、`NvMxFp4E2M1` | 格式 + 缩放算法 |

### MX—ND旧版（`QuantType` + `QuantScaleAlg`）

```cpp
template <auto quant_type, typename ...Tiles, auto scale_alg = QuantScaleAlg::OCP, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &...events);

// 带显式 ZZ 指数存储模式
template <auto quant_type, auto store_mode, typename ...Tiles, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, TileDataExp *exp_zz, WaitEvents &...events);
```

| `quant_type` | 格式 | `scale_alg` |
|--------------|------|-------------|
| `QuantType::MXFP8` | e4m3 + E8M0 | OCP / NV |
| `QuantType::MXFP4_E2M1` | e2m1 + E8M0 | OCP / NV |

### Integer INT8

```cpp
// 对称
template <auto quant_type, typename TileDataOut, typename TileDataSrc, typename TileDataPara, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataPara &scale,
                            TileDataPara *offset = nullptr, WaitEvents &...events);
// 带 scratch（A2/A3）
template <auto quant_type, typename ...Tiles, typename TileDataTmp, typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataPara &scale, TileDataTmp &tmp,
                            TileDataPara *offset = nullptr, WaitEvents &...events);
```

| `quant_type` | `offset` | `dst` dtype | 模式 |
|--------------|----------|-----------|------|
| `QuantType::INT8_SYM` | `nullptr` | `int8_t` | 对称（$q = \mathrm{round}(x/\mathrm{scale})$） |
| `QuantType::INT8_ASYM` | 提供 | `uint8_t` | 非对称（$q = \mathrm{round}(x/\mathrm{scale}) + \mathrm{offset}$） |

> 带 `tmp` 的重载（`dst, src, scale, tmp, offset`）用于Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品接口对齐。Ascend 950PR/Ascend 950DT不使用 `tmp`；Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品上 `tmp` 须满足下方 INT8 暂存预算（不会写入 `src`/`scale`/`offset`）。

## Tile尺寸与数据类型

对于输入Tile形状 $M \times N$（dtype $T \in \{\mathrm{FP32}, \mathrm{BF16}, \mathrm{FP16}\}$），组大小 $G = 32$：

### MXFP8（e4m3）

| Tile | dtype | 形状（ND） | 形状（DN） | 字节数 |
|------|-------|-----------|-----------|--------|
| `src` | $T$ | $M \times N$ | $M \times N$ | $M \cdot N \cdot \mathrm{sizeof}(T)$ |
| `dst` | `int8_t`（e4m3别名） | $M \times N$ | $M \times N$ | $M \cdot N$ |
| `exp` | `uint8_t`（E8M0） | $M \times N/32$ | $M/32 \times N$ | $M \cdot N / 32$ |
| `max`（scratch） | $T$ | $M \times N/32$ | $M/32 \times N$ | $M \cdot N / 32 \cdot \mathrm{sizeof}(T)$ |
| `scaling`（scratch） | $T$ | $M \times N/32$ | $M/32 \times N$ | $M \cdot N / 32 \cdot \mathrm{sizeof}(T)$ |

### MXFP4（e2m1）

同MXFP8，但：

| Tile | dtype | 字节数 |
|------|-------|--------|
| `dst` | `float4_e2m1x2_t`（每字节打包2个e2m1） | $M \cdot N / 2$ |

> **输入限制：** MXFP4仅接受 **FP16/BF16**（不支持FP32）。

### INT8

| Tile | dtype | 形状 | 字节数 |
|------|-------|------|--------|
| `src` | `float32_t` | $M \times N$ | $M \cdot N \cdot 4$ |
| `dst`（SYM） | `int8_t` | $M \times N$ | $M \cdot N$ |
| `dst`（ASYM） | `uint8_t` | $M \times N$ | $M \cdot N$ |
| `scale` | FP32标量/向量 | 每Tile | — |
| `offset`（ASYM） | FP32标量/向量 | 每Tile | — |
| `tmp`（仅Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品） | FP32 | 平坦区域 | $4\,\mathit{tmpFloats}(M,N)$（见下） |

> **`tmp` Tile（仅Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品）：** `src` 不会被写入（ST 套件在每次调用后按位校验，含 UB Tile 内容），调用方可自行决定是否复用输入；全部中间结果 —— scale/offset 广播、缩放后的FP32块、S32 转换与 FP16 视图 —— 都存放在 `tmp` 中。取 $C = \lceil N/8 \rceil \cdot 8$（FP32 Tile 宽度）：
>
> $$\mathit{tmpFloats}(M,N) \;=\; \max\bigl(\lceil \min(M,256)/8 \rceil\,64,\; M C\bigr) \;+\; M C$$
>
个 FP32 元素 —— 任意能提供这么多连续 FP32 元素的 Tile 形状均可（auto 模式保持整Tile流程，需要 $\mathit{tmpFloats} = MC$）。Ascend 950PR/Ascend 950DT接受同名 `tmp` 参数以保持接口一致，但**不使用它**（原生 `vlds BRC_B32` 广播）。
>
> **支持的 Tile 尺寸（Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品 INT8）：** `scale`/`offset` 为 DN 向量、按 $\lceil M/8 \rceil \cdot 8$ 行对齐，`dst` 行按 32 字节块对齐时，单核 Unified Buffer 预算为
>
> $$4MC \;+\; M \lceil N/32 \rceil 32 \;+\; 64\lceil M/8 \rceil \;+\; 4\,\mathit{tmpFloats}(M,N) \;\le\; 196608\ \mathrm{B}$$
>
> 各行数下最宽 `N`：
>
> | M | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
> |---|---|---|---|---|----|----|----|-----|-----|
> | 最宽 N | 15112 | 7552 | 3776 | 1888 | 936 | 464 | 232 | 112 | 56 |
>
> 更宽的 Tile 须拆分为多次调用。

## 约束

| 约束 | 适用范围 | 原因 |
|------|---------|------|
| $M \bmod 16 = 0$ | ND MX（ZZ布局） | 16行ZZ块 |
| $M \bmod 32 = 0$ | DN MX | axis-0组整除 |
| $M \bmod 64 = 0$ | DN MX + ZZ转换 | δ 配对（$\hat M / 2$ 为整数） |
| $N \bmod 32 = 0$ | 所有MX | 组大小 $G = 32$ |
| $N \bmod 64 = 0$ | ND MX + ZZ转换 | 指数组数为偶数 |
| $M \cdot N \le 59461$ | MX（UB 256KB） | 复用后的缓冲预算 |
| BF16/FP16：`validCols % 32 != 0` → 零填充至 `StaticCols` | MX B16路径 | 组对齐 |

## 输出布局与布局转换

TQUANT默认输出 **ND**（行主序）。Cube Unit消费两种fractal布局，由独立的 `TMOV` 指令生成：

| 输出 | 原生（TQUANT） | Cube布局 | 转换 |
|------|---------------|-----------|------|
| FP8 / FP4数据 | ND | NZ（ColMajor+RowMajor fractal） | `TMOV(dstNZ, dst)`（2参数） |
| E8M0指数（ND分组） | ND | ZZ（zigzag，`[16,2]` 块） | `TMOV(e8Zz, e8, tmp)`（3参数） |
| E8M0指数（DN分组） | DN | ZZ | `TMOV<0>(e8Zz, e8Dn, tmp)`（3参数，`grp_axis=0`） |

DN数据的FP8 mantissa与ND共享相同的物理地址（`(r,c)` 元素完全相同），因此2参数 `TMOV` ND→NZ对DN数据同样适用。仅**指数**路径不同（DN→ZZ通过 `TMOV<0>`）。详见 `TQUANT_DN.md`。

## 支持的输入dtype

| 格式 | 可接受输入dtype | 说明 |
|------|-----------------|------|
| MXFP8（仅 A5） | FP32、BF16、FP16 | FP32：原地FP8输出（4:1）。BF16/FP16：源零填充至 `StaticCols`；类型转换前先上转为FP32（无直接b16→e4m3）。 |
| MXFP4（e2m1）（仅 A5） | **仅FP16、BF16**（不支持FP32） | 输出 `float4_e2m1x2_t`（打包）。 |
| INT8（sym/asym） | **仅FP32** | SYM→`int8_t`，ASYM→`uint8_t`。Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品需满足 INT8 `tmp` 预算（输入只读）。 |

> 微缩（MXFP8/MXFP4）**仅在 A5 上支持**；A2/A3 仅支持 **INT8** 路径（FP32 输入）。

## 数学语义

除另有说明外，语义在有效区域内定义，目标相关行为标记为实现定义。

## Ascend 950PR（A5）算法与优化技术

在 Ascend 950PR（256 KB Unified Buffer、双 EXU 且 SLIDE 仅位于 EXQ0）上，`TQUANT` 将 MX 三个阶段融合在单个向量函数（`__VEC_SCOPE__`）中执行，同时保持既有 1× Tile 契约不变：

- **阶段 2 的 FP16→BF16 最大值提升（MXFP8/MXFP4 OCP）：** 由于 `abs(f16→bf16)` 对无符号 FP16 幅值位单调不减，阶段 1 直接使用 `DINTLV_B16` + `vmax` + `vcgmax` 归约原始 FP16 幅值位，阶段 2 仅对归约后的组最大值做转换（转换量减少 32 倍），同时完整保留 `Inf`（`0x7C00 → 0x7F80`）与 `NaN`（`> 0x7C00 → 0x7FC0`）。
- **精确向奇舍入（Round-to-Odd，RTO）的 FP16→MXFP4：** 在 FP32 精度下完成缩放，通过无分支粘滞位 RTO 序列将 FP32 对转换为 BF16，再在成对布局（`DINTLV_B32` 加载 + `PK_B32` 存储）中调用原生硬件 `bf16 → f4e2m1x2` 转换（`ROUND_R`）。RTO 既避免了二次舍入、又省去了软件尾数位编码，全程零 SLIDE 指令。
- **成对布局的 BF16→MXFP4 与拆分倍增的 BF16→MXFP8：** BF16→MXFP4 直接以 256 元素成对流计算（`DINTLV_B32` + `E2B_B16` 广播缩放 + `PK_B32` 存储，零 `vintlv`）。对于连续的 BF16→MXFP8 Tile（当组数为 256（OCP）或 128（NV）的整数倍且 `max` 与 `scaling` 缓冲区不复用时），阶段 2 通过自交错（OCP 使用 `INTLV_B16`，NV 使用位移合并）将 2 倍冗余的 BF16 缩放表拆分写入 `scaling`（前半）与已消费完毕的 `max` 临时区（后半），使阶段 3 能够以 2 条 `vor` 的 `PK_B32` 成对路径执行，且无需增加任何 scratch 字节。
- **二维带填充 Tile（非连续行与超宽指数行）：**
  - 二维 abs-max 归约对所有完整 256 元素窗口使用静态全通道谓词，并将唯一动态尾部谓词提升至行循环外部一次构造，消除循环内逐次 `PLT` 开销。
  - 二维指数回写对 2 的幂次行步长（32/64/128 B）采用向量化写入而不触碰填充字节；对超过 256 B 的通用宽行按 256 B 完整 VL 分块并配合尾部谓词写回。
  - 当带填充二维行存在非完整尾窗口（每行组数非 8 的倍数）时，每行仅执行一次行级缩放对齐（每行 1 次 `VST_VLD` 屏障），避免在每个 8 组窗口内重复搬运与同步。
- **A5 INT8 对称/非对称量化：** 通过 `BRC_B32` 原生广播每行 FP32 `scale`（及 `offset`），利用硬件 FP32→FP16 向奇舍入（`ROUND_O`）消除二次舍入并省去 `FP32→S32→FP32` 往返，同时按 128 元素成对使用 `DINTLV_B32` + `PK_B16` 存储（对 128 列 Tile 采用 2 行展开）。

## 示例

```cpp
// MXFP8，DN 分组（axis-0），OCP 缩放
TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>(fp8Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);

// MXFP8，ND 分组（旧版）
TQUANT<QuantType::MXFP8>(fp8Tile, srcTile, &e8NdTile, &maxTile, &scalingTile);

// MXFP4 E2M1，DN，NV 缩放
TQUANT<0, MxQuantAlg::NvMxFp4E2M1>(fp4Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);

// INT8 对称
TQUANT<QuantType::INT8_SYM>(int8Tile, srcTile, scale);

// 完整 MXFP8 DN 流水线：量化 + 为 Cube 转换布局
TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>(fp8Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);
TMOV(fp8NZTile, fp8Tile);                  // 数据 ND→NZ
TMOV<0>(e8ZzTile, e8DnTile, tmpTile);      // 指数 DN→ZZ
```

详见 `TQUANT_DN.md`（DN→ZZ转换）和 `tests/npu/a5/src/st/testcase/tquant_dn/`（完整ST示例）。

## 附录：A5 算法与实现细节

### A.1 三阶段融合流水与 FP16 阶段 2 提升

MX 三个阶段融合在同一个向量块中执行，`max` 与 `scaling` 全程驻留在 Unified Buffer 内：

```text
  src (UB) ──► [阶段 1：AbsReduceMax] ──► max（每 32 元素 1 个最大值）
                                             │
  exp (UB) ◄── [阶段 2：指数与缩放  ] ◄──────┘  （OCP FP16->BF16 转换在此执行：元素数减少 32 倍）
                                             │
  dst (UB) ◄── [阶段 3：量化写回    ] ◄──────┴── scaling + src
```

对于 OCP FP16 输入，`abs(fp16_to_bf16(x))` 关于原始 15 位无符号幅值单调不减。因此阶段 1 通过按位 `vand(..., 0x7FFF)` 清除符号位（完整保留 FP16/BF16 的 Inf/NaN 位模式，避免 `vabs.f16` 改写特殊值）并直接归约原始幅值（`DINTLV_B16` + `vmax` + `vcgmax`），阶段 2 仅对归约后的组最大值做 FP16→BF16 转换，同时完整保留 `Inf`（`0x7C00 -> 0x7F80`）与 `NaN`（`> 0x7C00 -> 0x7FC0`）。

### A.2 二维指数回写（`CopyExponentRows`）

当调用方传入二维 `exp` Tile 且 `expColStride > validGroupsPerRow` 时，阶段 2 仍跨行展平提取所有组（OCP 每次 128 组、NV 每次 64 组），并将紧致排列的 1 B/组 E8M0 暂存到已消费的 2 B/组 `max` 缓冲区中；随后由回写阶段按行写入 `exp`，且严格不触碰 `[validGroupsPerRow, expColStride)` 填充列：

```text
  max 缓冲区中紧致排列的 E8M0（每组 1 字节，连续存储）：
  +--------+--------+--------+--------+
  | 第 0 行 | 第 1 行 | 第 2 行 | 第 3 行 | ...   （每行 = validGroupsPerRow 字节）
  +--------+--------+--------+--------+
       │
       ├── expColStride == 32，validGroupsPerRow 为 2 或 4，且行数 >= 8：
       │     E2B_B16 / E2B_B32 每 VL 处理 8 行，掩码 NORM 存储仅写有效列
       │
       ├── expColStride 为 32 / 64 / 128 且 validGroupsPerRow < expColStride：
       │     vselr 每 256 B VL 散布 (256 / expColStride) 行，preg_valid 屏蔽填充字节
       │
       └── 通用步长或超宽行（> 256 B/行）：
             按每行 256 B 完整 VL 分块 + 1 次带谓词尾部写回（<= 255 B）
       ▼
  UB 中的二维 exp Tile（行步长 = expColStride，填充字节保持不变）：
  +--------+------------+--------+------------+
  | 第 0 行 | 填充（保留）| 第 1 行 | 填充（保留）| ...
  +--------+------------+--------+------------+
```

### A.3 拆分倍增的 BF16→MXFP8 缩放表（零额外 UB）

对于连续的 BF16→MXFP8 Tile（总组数为 256（OCP）或 128（NV）的整数倍，且 `max` 与 `scaling` 为独立缓冲区），阶段 2 在不扩大 `scaling` 容量的前提下写出 2 倍冗余的 BF16 缩放值：

```text
  阶段 2 读取 max[0 .. G-1]（每组 2 字节）：
    前半 G/2 组 ──► 倍增（每组 4 字节）──► scaling[0 .. G-1]
                    ── mem_bar(VLD_VST) ──
    后半 G/2 组 ──► 倍增（每组 4 字节）──► max[0 .. G-1]  （写游标严格落后于读游标）

  阶段 3（成对叶子，每次迭代 256 元素）：
    E2B_B16 将 8 个倍增缩放扩展为每组 32 通道 -> vmul -> vcvt(P0/P1) -> 2 次 vor -> PK_B32
```

由于后半段覆写 `max` 之前前半段已消费完毕，前半段剥离了第 0 次迭代以使两段循环次数不同，防止编译器跨先读后写（WAR）边界错误融合循环。

### A.4 精确向奇舍入（RTO）FP16→MXFP4 与成对 `PK_B32` 布局

直接执行 `FP32 -> BF16（就近舍入）-> FP4（就近舍入）` 会在中点值处发生二次舍入。阶段 3 改用向奇舍入（丢弃的低 16 位任一位非零时将第 16 位置 1）将缩放后的 FP32 对转为 BF16，再交由原生硬件 `bf16 -> f4e2m1x2`（`ROUND_R`）指令量化，从而严格消除二次舍入：

```text
  src（256 个 FP16/BF16）──DINTLV_B32──► 偶对 (128) + 奇对 (128)
                                             │            │
                                    [FP16 缩放+RTO] [FP16 缩放+RTO]
                                             │            │
                                    vcvt(ROUND_R,P0) vcvt(ROUND_R,P1)
                                             └───► vor ◄──┘
                                                    │
                                         vsts(..., PK_B32) -> 128 B 打包 FP4
```

对于 32 字节对齐的目标地址（所有 1D 展平 Tile 以及行步长 32 字节对齐的 2D Tile），剩余 `1..7` 个尾组直接复用上述单次掩码 `DINTLV_B32 + PK_B32` 窗口，省去逐组 `vselr + vstus` 循环。

### A.5 按行缩放对齐与循环外提

对于带填充且每行有效组数非 8 倍数的二维 Tile，`E2B_B16` 要求 16 字节对齐的缩放地址。阶段 3 每行仅在行首将整行缩放一次性搬运到对齐临时区（每行仅 1 次 `VST_VLD` 屏障，而非每个 8 组窗口一次），并将尾部/填充模式判断外提至行循环之外，使内层向量循环全程无分支。
