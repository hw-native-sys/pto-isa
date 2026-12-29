# TQUANT DN — Axis-0 分组量化与 DN→ZZ

## 指令示意图

![TQUANT tile operation](../../figures/isa/TQUANT.svg)

## 简介

**ND**（"normal direction"）是默认的 MX 分组方式：沿 **axis 1**（列方向）每 32 个连续元素为一组。**DN** 表示转置式分组，沿 **axis 0**（行方向）每 32 个连续行为一组。两种模式都产生 RowMajor Tile；"DN"/"ND"仅指**分组轴**，而非存储布局。DN 用于 FlashAttention 场景，其中 softmax 输出（P 矩阵）的自然分组沿 M（行）维度。

DN 量化后，FP8 数据通过标准 `TMOV(ND→NZ)` 转换为 NZ 格式，E8M0 指数通过新的 `TMOV<grp_axis=0>(DN→ZZ)` 转换为 ZZ 格式。

## C++内建接口

现有的 `<grp_axis, mx_alg>` 接口保持不变，维持非交错输出行为；新增带 `bool interleave` 模板参数的重载用于开启交错输出：

```cpp
template <int grp_axis, auto mx_alg, typename TileDataOut = void, typename TileDataSrc = void,
          typename TileDataExp = void, typename TileDataMax = void, typename TileDataScaling = void,
          typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &... events);

template <int grp_axis, auto mx_alg, bool interleave, typename TileDataOut = void, typename TileDataSrc = void,
          typename TileDataExp = void, typename TileDataMax = void, typename TileDataScaling = void,
          typename... WaitEvents>
PTO_INST RecordEvent TQUANT(TileDataOut &dst, TileDataSrc &src, TileDataExp *exp, TileDataMax *max,
                            TileDataScaling *scaling, WaitEvents &... events);
```

### 参数

| 参数 | 说明 |
|-----------|-------------|
| `grp_axis` | **0** = DN（axis 0 / 行方向分组）；**1** = ND（axis 1 / 列方向分组，默认） |
| `mx_alg` | 组合的目标格式 + 缩放算法标签（`MxQuantAlg` 枚举） |
| `interleave` | 仅 DN 支持：将 E8M0 指数按相邻行组配对写入展平后的 `[ceil(M/64), align32(2*N)]` Tile 布局（有效形状 `[ceil(ValidM/64), 2*ValidN]`） |
| `dst` | 输出的 FP8/FP4 Tile（RowMajor，形状与 `src` 相同） |
| `src` | 输入的 fp32/bf16/fp16 Tile（RowMajor `M×N`） |
| `exp` | 输出的 E8M0 指数 Tile：DN 时形状为 `M̂×N`，ND 时为 `M×Γ` |
| `max` | Scratch 的每组 abs-max Tile |
| `scaling` | Scratch 的每组缩放 Tile |

### `MxQuantAlg` 取值

```cpp
enum class MxQuantAlg {
    OcpMxFp8E4M3 = 0, // MXFP8 E4M3 + OCP scale
    NvMxFp8E4M3  = 1, // MXFP8 E4M3 + NV scale
    OcpMxFp4E2M1 = 2, // MXFP4 E2M1 + OCP scale
    NvMxFp4E2M1 = 3,  // MXFP4 E2M1 + NV scale
};
```

对于 DN（`grp_axis=0`），MXFP8 支持 `fp16`、`bf16` 和 `fp32` 输入，MXFP4 支持 `fp16` 和 `bf16` 输入。普通 E8M0 布局与可选的交错布局均受支持：

| 量化格式 | 缩放算法 | 输入类型 | `interleave` |
|----------|----------|----------|--------------|
| MXFP8 E4M3 | OCP | fp16 / bf16 / fp32 | `false`（默认）/ `true` |
| MXFP8 E4M3 | NV | fp16 / bf16 / fp32 | `false`（默认）/ `true` |
| MXFP4 E2M1 | OCP | fp16 / bf16 | `false`（默认）/ `true` |
| MXFP4 E2M1 | NV | fp16 / bf16 | `false`（默认）/ `true` |

省略 `bool` 模板参数等价于 `interleave=false`，现有调用方保持原有指数布局不变。

> **向后兼容性：** 旧版 `TQUANT<QuantType::MXFP8, ...>` 接口保持不变。`<grp_axis, mx_alg>` 形式为首选接口，无需移除任何旧接口。

## DN 输出形状

对于源 Tile `M×N`，设 `M̂ = M/32`，`Γ = N/32`：

| 输出 | ND（`grp_axis=1`） | DN（`grp_axis=0`） |
|--------|-------------------|-------------------|
| FP8/FP4 数据 | `M×N` RowMajor | `M×N` RowMajor（相同） |
| E8M0 指数 | `M×Γ` | `M̂×N` |
| Max / Scaling | `M×Γ` | `M̂×N` |

**数据 Tile 在 ND 和 DN 之间完全相同**（相同的 `(r,c)` 地址）；仅指数/max/scaling Tile 形状不同。因此数据的 `TMOV(ND→NZ)` 可以不变复用。只有指数需要新的转换：**DN→ZZ**。

当 `interleave=true` 时，E8M0 字节按 `aclnnDynamicMxQuant` 非尾轴顺序写出，PTO 将其最后两个逻辑轴展平：

```text
E_OUT[p, c, 0] = E_DN[2p, c]
E_OUT[p, c, 1] = E_DN[2p + 1, c]

E_FLAT[p, 2c]     = E_OUT[p, c, 0]
E_FLAT[p, 2c + 1] = E_OUT[p, c, 1]
```

因此物理字节顺序为 `row0_col0, row1_col0, row0_col1, row1_col1, ...`。默认值为 `false`，保留原有 RowMajor `M̂×N` 指数输出。交错模式下的静态 Tile 形状与有效形状为：

```text
TileShape  = [ceil(TileM / 64), align32(2 * TileN)]
ValidShape = [ceil(ValidM / 64), 2 * ValidN]
```

PyPTO 可通过零拷贝 reshape 恢复公开的 `[..., ceil(M/64), N, 2]` 形状。该标志仅改变指数输出；量化数据、max 与倒数 scaling 均保持原有布局。

静态 Tile 行数与有效行数均须按 64 对齐（即每对相邻行组完整成对；外层 `aclnnDynamicMxQuant` 张量约定中尾组缺失补零不适用于单 Tile `TQUANT` 内核）。DN 分块时每个 Tile 也必须从 64 行对齐的源偏移开始，以避免将行组对拆分到不同 Tile 中。交错模式对 Tile 列数和有效列数不引入额外的 DN-interleave 对齐约束。上述约束仅在 `interleave=true` 时生效。

`TMOV<0>(DN→ZZ)` 仍消费原有非交错的 `M̂×N` 布局；使用 `interleave=true` 时，不得未经反交错直接将指数 Tile 传入现有的 DN→ZZ 转换。

## Cube 消费约定

从 A5 sim 日志验证（`LOAD_2Dv2` + `LOAD_MX_2Dv2` + `MMAD_MX`）：

```
FP8 data   → L0A/L0B  作为 NZ fractal（LOAD_2Dv2  Dtype:B8）
E8M0 scale → L0AMX/L0BMX 作为 ZZ fractal（LOAD_MX_2Dv2 Dtype:B16）
MMAD_MX 通过 fractal 字节位置将其配对。
```

Cube 始终要求数据为 NZ 格式、scale 为 ZZ 格式，与量化分组轴无关。DN 量化操作数的唯一区别是指数 Tile 形状（`M̂×N` 而非 `M×Γ`）以及应用的转换（`DN→ZZ` 而非 `ND→ZZ`）。

## DN→ZZ 转换

### 数学证明

对于形状为 `M̂×N` 的 DN 指数 Tile `E_DN[hat_r][c]`（RowMajor，平坦索引为 `hat_r·N + c`）：

**定理（DN→ZZ = 转置 ⊕ ND→ZZ）：**

$$E_{ZZ}[c_b, p, q, \delta] = E_{DN}^T[16c_b + q][2p + \delta] = E_{DN}[2p + \delta][16c_b + q]$$

其中 `c_b ∈ [0, N/16)`，`p ∈ [0, M̂/2)`，`q ∈ [0,16)`，`δ ∈ {0,1}`。

**推论（直接源索引）：**

$$\text{src\_idx}(c_b, p, q, \delta) = (2p + \delta) \cdot N + 16c_b + q$$

**推论（无需 gather）：** 对于固定的 `(c_b, p)`，ZZ 块的 32字节来自两个连续的 16字节运行：`E_DN[2p][16c_b:16c_b+16]` 和 `E_DN[2p+1][16c_b:16c_b+16]`。通过 `vintlv` 将它们交错即可得到 ZZ fractal 所需的 `qδ` 交错顺序。因此 DN→ZZ 比 ND→ZZ 更高效（连续加载，无需 `vgather2`/`BLK`/`E2B`）。

### 对齐约束

- `N mod 16 = 0`（始终满足，因为 `N mod 32 = 0`）。
- `M̂ mod 2 = 0`，即 **`M mod 64 = 0`**（用于 δ 配对）。比 ND→ZZ 的 `M mod 16 = 0` 更严格。
- `M = 32`（`M̂ = 1`）：退化恒等（无配对）。

### 与 vshls+vor 的关系

FA 融合 softmax 宏中的 `vshls+vor` 字节打包在 **仅 `M̂=4, N=64`** 时，其数学结果与此转换的转置步骤相同。它无法泛化（需要 `M̂≤4` 以适配 B32 字，且 `N≤64` 以适配单次 VL）。`TMovDnTo2Zz` 是通用替代方案。

### 实现说明

`TMovDnTo2Zz` 使用 `vlds + vintlv + vsstb`（块步长 scatter，`blockStride = numPairs`）配合 `CreatePredicate` 尾部自动递减 — 无需标量计算、无分支、无静态谓词。必须使用 `vsstb` 的 **5-arg POST_UPDATE** 形式；4-arg 形式将 `offset` 解释为源寄存器偏移而非步长配置。参见 `include/pto/npu/a5/TMov.hpp`（`GenerateB8IndicesDN2ZZToUB`）。

## TMOV 接口

### DN→ZZ（新增）

```cpp
template <int grp_axis, typename DstTileData, typename SrcTileData, typename TmpTileData, typename... WaitEvents>
PTO_INST RecordEvent TMOV(DstTileData &dst, SrcTileData &src, TmpTileData &tmp, WaitEvents &... events);
```

`TMOV<0>(zzTile, e8DnTile, tmpTile)` 选择 `TMovDnTo2Zz`。标准的 `TMOV(zzTile, e8Tile, tmpTile)`（无 `<grp_axis>`）仍为 ND→ZZ（`grp_axis` 默认为 1）。

### ND→NZ（数据，不变）

```cpp
TMOV(fp8NZTile, fp8Tile);   // 标准 2-arg ND→NZ；对 DN 数据同样正确（RowMajor，相同地址）
```

## 流水线（完整 DN 流程）

```
src[M×N] (fp32)
  ──TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>──▶ fp8[M×N] + e8[M̂×N] (DN 指数)
  ──TMOV(ND→NZ)──────────────────────────▶ fp8NZ
  ──TMOV<0>(DN→ZZ)───────────────────────▶ e8ZZ
  ──feed to cube MMAD_MX─────────────────▶ C[M×N]
```

## Ascend 950PR（A5）算法与优化技术

A5 的 DN 路径针对双 EXU 向量流水线对三个量化阶段进行了端到端优化，同时严格保持 RowMajor 数据输出与 `M̂ × N`（或交错）指数输出契约：

- **阶段 1（4 累加器剥离首迭代的 axis-0 最大值归约）：** 使用 4 个独立向量累加器沿列垂直归约 32 行分组（全部在可双发射的 ADD 单元上执行 `vmax`，零 SLIDE 指令）。第 0 次迭代直接以前 4 行数据初始化 4 个累加器，其余 7 次迭代以零起始 `RV_VLOOPv2` 硬件循环执行。
- **阶段 2（批量指数与缩放提取）：** 使用循环外提升的静态谓词在完整列 VL 上执行向量化 OCP/NV 位操作提取，并在存储阶段直接支持可选的 `interleave=true` 相邻行组交错布局。
- **阶段 3（成对存储与对齐感知的 FP4 输出）：**
  - **FP32→MXFP8：** 通过 `DINTLV_B32` + `PART_P0`/`PART_P1` + `vor` + 单次 `PK_B32` 存储（每次 128 B）将相邻两个完整列 VL（128 个 FP32）成对处理，规避 `PK4_B32` 存储瓶颈。
  - **BF16→MXFP4（128 列 Tile）：** 通过 `DINTLV_B32` 将相邻两行成对加载，每 32 行组仅执行一次 `vdintlv` 拆分缩放向量，并以单次 `PK_B32` 存储写出 128 字节打包 FP4。
  - **FP16→MXFP4：** 每 32 行组仅将 BF16 缩放上转为 FP32 一次，缩放后通过精确 ALU 向奇舍入（RTO）FP32→BF16 与原生硬件 `bf16 → f4e2m1x2` 完成编码。当 `(StaticCols / 2) mod 32 = 16` 时，偶数行物理地址仍满足 32 字节对齐并直接执行 `PK4_B32` 存储，仅奇数行使用字节压缩非对齐流式存储（`vselr` + `vstus`/`vstas`），将非对齐存储开销减半。

## 示例

```cpp
// DN 量化（axis 0 分组）
TQUANT<0, MxQuantAlg::OcpMxFp8E4M3>(fp8Tile, srcTile, &e8DnTile, &maxTile, &scalingTile);
// 数据 ND→NZ（标准）
TMOV(fp8NZTile, fp8Tile);
// 指数 DN→ZZ（新增）
TMOV<0>(e8ZzTile, e8DnTile, tmpTile);
```

完整 ST 示例（阶段 1–3）见 `tests/npu/a5/src/st/testcase/tquant_dn/`。

## 附录：A5 DN 实现细节

### A.1 四累加器纵向 Abs-Max 归约

每个 axis-0 组沿同一列 VL 跨越 32 个连续行。阶段 1 每步读取 4 行并归约到 4 个独立向量累加器（`vmax0..vmax3`），使符号位清除（FP32 用 `vabs`，16 位浮点用 `vand(..., 0x7FFF)`）与 `vmax` 可在双 ADD 流水上无跨通道依赖并行发射：

```text
  第 0 步（剥离）：第 0, 1, 2, 3 行 ──abs──► 初始化 vmax0, vmax1, vmax2, vmax3
  第 1..7 步    ：第 4k..4k+3 行   ──abs──► vmax0..3 = vmax(vmax0..3, abs0..3)
  树形合并      ：vmax(vmax(vmax0, vmax1), vmax(vmax2, vmax3)) ──► max[grp, colVL]
```

完整 32 行组采用编译期常量循环次数，非对齐尾组（`validRows mod 32 != 0`）走独立尾段路径，组循环内部全程无分支。

### A.2 成对列 FP32→MXFP8 与成对行 BF16→MXFP4

- **FP32→MXFP8（`DINTLV_B32 + PK_B32`）：** 每行将相邻两个列 VL（128 个 FP32）成对加载，分别通过 `PART_P0`/`PART_P1` 量化并以 `vor` 合并，单次 `PK_B32` 写出 128 字节连续 FP8。
- **BF16→MXFP4（128 列 Tile）：** 在同一 32 行组内将相邻两行 `2p` 与 `2p+1` 成对加载，每 32 行组仅对缩放向量做一次 `vdintlv` 拆分，单次 `PK_B32` 写出 128 字节打包 FP4。

### A.3 FP16→MXFP4 奇偶行对齐感知写回

当 `(StaticCols / 2) mod 32 == 16`（例如 `StaticCols = 480`，打包行步长 `240 B = 16 mod 32`）时，相邻打包输出行在 32 字节对齐与 16 字节对齐之间交替：

```text
  第 2p   行（偏移  0 mod 32）：vcvt(PART_P0) ──► 直接 vsts(..., PK4_B32)    [快速路径]
  第 2p+1 行（偏移 16 mod 32）：vcvt(PART_P0) ──► vselr 压缩 ──► vstus+vstas [非对齐安全]
```

按 `(偶行, 奇行)` 成对处理后，一半输出行可直接绕过 `vselr` 与非对齐流式存储，且循环内零分支判断。

### A.4 交错 E8M0 布局（`interleave=true`）

开启 `interleave=true` 时，相邻两个 32 行组（`2p` 与 `2p+1`）在阶段 2（B16）或紧致后处理（FP32）中直接交错合并为 Cube `MMAD_MX` 所需的 `[groupPair, col, groupInPair]` 字节顺序：

```text
  第 2p   组 E8M0：[e0(c0), e0(c1), e0(c2), ...]
  第 2p+1 组 E8M0：[e1(c0), e1(c1), e1(c2), ...]
                      │
              vshls(e1, 8) + vor(e0, e1) ──► NORM_B16 / PK_B32
                      ▼
  exp[p] 字节序列：[e0(c0), e1(c0), e0(c1), e1(c1), e0(c2), e1(c2), ...]
```
