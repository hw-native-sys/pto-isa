# TREMS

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

![TREMS tile operation](../../figures/isa/TREMS.svg)

## 简介

与标量的逐元素余数：`remainder(src, scalar)`。标量除数非零时，非零结果的符号与除数相同。

## 数学语义

对有效区域内除数非零的每个元素 `(i, j)`：

$$\mathrm{dst}_{i,j} = \mathrm{src}_{i,j} - \mathrm{floor}(\frac{\mathrm{src}_{i,j}}{\mathrm{scalar}}) \times \mathrm{scalar}$$

当 `scalar` 非零时，非零结果的符号与 `scalar` 相同；整除时结果为零。
例如，`remainder(-7, 3) = 2`、`remainder(7, -3) = -2`、`remainder(-6, 3) = 0`。
在Ascend 950PR/Ascend 950DT上，`int64_t` 遵循上述向下取整定义，在除数非零时余数语义与 `int32_t` 一致。

## C++内建接口

声明于 `include/pto/common/pto_instr.hpp`：
> 公共包含头为 `<pto/pto-inst.hpp>`，内部声明位于 `pto/common/pto_instr.hpp`。

```cpp
template <auto PrecisionType = RemSAlgorithm::DEFAULT, typename TileDataDst, typename TileDataSrc, typename TileDataTmp,
          typename... WaitEvents>
PTO_INST RecordEvent TREMS(TileDataDst &dst, TileDataSrc &src, typename TileDataSrc::DType scalar, TileDataTmp &tmp,
                           WaitEvents &...events);
```

`PrecisionType`可指定以下值：

* `RemSAlgorithm::DEFAULT`：普通算法，速度快但精度较低。
* `RemSAlgorithm::HIGH_PRECISION`：高精度算法，速度较慢，仅支持`float`类型。

## 默认算法（A5）

`RemSAlgorithm::DEFAULT` 对标量的处理与 TREM 对张量除数的处理完全相同：在 `float` 中计算商并向下取整，再用一次融合操作形成残差 $x - \lfloor x / s \rfloor \cdot s$；残差与标量符号相反时加回一个除数。`half` 操作数扩展为 `float`。记 $q = |\mathrm{src} / \mathrm{scalar}|$：

| 元素类型 | 商的范围 | 结果 |
|---|---|---|
| `half` | 任意 | 精确：两个 `half` 值的精确余数可由 `half` 表示，不做任何舍入 |
| `float` | $q < 2^{24}$，`scalar` 为正规数 | 正确舍入的向下取整余数 |
| `float` | $q \ge 2^{24}$ | 不精确：`float` 的商已不含小数位，余数只能解析到 `src` 最低位的精度；结果常常为 0，否则是最低位的整数倍，并且未必落在 $[0, \lvert s \rvert)$ 内 |
| 整数类型 | 任意 | 精确 |

“正确舍入”指精确余数按就近偶数舍入。

默认算法在 A5 上的特殊值：

| x | scalar | `half` | `float` |
|---|---|---|---|
| $\pm\infty$ | 有限值 | NaN | NaN |
| 有限值 | $\pm\infty$ | x 与标量同号时为 x，否则为符号同标量的无穷 | NaN |
| $\pm 0$ | 有限值，$\mathrm{scalar} \ne 0$ | $+0$ | 0，符号未作规定 |
| 标量的精确倍数 | $\mathrm{scalar} \ne 0$ | $+0$ | $+0$ |
| 任意 | $\pm 0$ | NaN | NaN |
| NaN | 任意 | NaN | NaN |
| 任意 | NaN | NaN | NaN |

默认算法在 A5 上的限制：

- `float`，次正规标量（$0 < |\mathrm{scalar}| < 2^{-126}$）：结果为 NaN。
- `float`，无穷标量：结果为 NaN。向下取整余数在 x 与标量同号时为 x，否则为符号同标量的无穷。
- `float`，$q \ge 2^{24}$：结果不精确。加回一个除数仅在 $2^{24}$ 以下执行，因此结果还可能带有错误的符号。
- 结果为零时给出 `+0`，而 NumPy 给出带除数符号的零。
- NaN 结果的载荷未作规定。

`RemSAlgorithm::HIGH_PRECISION` 覆盖 $2^{24}$ 及以上的商和无穷除数，并对次正规除数乘以 $2^{24}$ 进行提升；其除数域见 [TREM 高精度算法](TREM.md#高精度算法trem)。

## 高精度算法

高精度模式计算同样的向下取整求余，但把结果解析到完整 `float32` 精度，而不是在 $|x/s| > 2^{24}$ 后退化（默认路径的一次成形乘积 $q \cdot s$ 在 $x$ 的量级上舍入，随后的减法灾难性抵消，只剩 $\pm(1\ldots 2)\,\mathrm{ulp}(x)$ —— 在 `FLT_MAX` 边界附近甚至翻转为 $\pm\infty$）。特殊值遵循 IEEE 语义（即 numpy 的 `x % s`）：

| x | s | 结果 |
|---|---|------|
| $\pm\infty$ | 有限值 | NaN |
| 有限值 | $\pm\infty$ | x 与 s 同号时为 x，否则为符号同 s 的无穷 |
| $\pm 0$ | $s \ne 0$ | $\pm 0$（保留 x 的符号） |
| NaN | 任意 | NaN |

算法为以 $2^{24}$ 为基的逐位剥离长除法。在 $\mathit{state} = |x|$、$\mathit{div} = |s|$ 上工作；f32 商的动态范围可达 $\sim 2^{276}$，11 次迭代（$\lceil 276/24 \rceil = 11$）从高位起按约 24 bit 一段剥离指数差：

| 迭代（自高向低执行） | 除数缩放 $\mathit{div} \cdot 2^{e}$ |
|---|---|
| 11 | $2^{240}$ |
| 10 | $2^{216}$ |
| 9 | $2^{192}$ |
| 8 | $2^{168}$ |
| 7 | $2^{144}$ |
| 6 | $2^{120}$ |
| 5 | $2^{96}$ |
| 4 | $2^{72}$ |
| 3 | $2^{48}$ |
| 2 | $2^{24}$ |
| 1 | $2^{0}$（不缩放）+ 次正规区间 |

$$
\begin{aligned}
b &= \mathit{div} \cdot 2^{e(i)} \\[2pt]
k &= \begin{cases} \lfloor \mathit{state}/b \rfloor & \text{求余 remainder} \\[2pt]
      \operatorname{trunc}(\mathit{state}/b) & \text{fmod} \end{cases} \\[2pt]
\mathit{state} &\leftarrow \mathit{state} - k \cdot b
\end{aligned}
$$

$b$ 是除数的精确 2 的幂缩放，分两步施加（每步至多 $2^{120}$），因此缩放后会溢出的那一级得到的数字为 $k = 0$；$k$ 为整数，在 f32 中精确（int32 转换饱和，相当于极端指数差下免费的商钳制）。只要 $|x| < |s| \cdot 2^{144}(1 - 2^{-25})$，第 11 至 7 次迭代都是空操作 —— 对 $|s| \ge 2^{-16}$ 和任意有限 $x$ 必然如此。当 $|s| < 2^{-16}$ 且商小于 $2^{145}$ 时，第 7 次迭代精确地减去一次或两次它的除数 $|s| \cdot 2^{144}$，并留下非负状态；超出这一范围后，普通梯级使用带舍入乘积 $k \cdot b$，以该 chunk 量级上至多 1 ulp 的舍入（从不在 $|x|$ 的量级上舍入）抵消指数差的最高约 24 bit，并留下 $|x/s| < 2^{145}$。第 6 至 1 次迭代决定全部结果：每一步都减去**精确**乘积 $k \cdot b$（[精确梯级](#精确梯级第-6-至-1-次迭代)），因此只要进入第 6 次迭代时满足 $|x/s| < 2^{145}$，第 1 次迭代之后的状态就是精确余数。第 1 次迭代额外在 $|s| \le \mathit{minNormal}$ 时把除数与状态同乘 $2^{24}$（后处理再乘回 $2^{-24}$），执行最终不缩放的 $k = \lfloor \mathit{state}/|s| \rfloor$，并做次正规尺度的符号修正。后处理恢复被除数符号、应用上表的异常修正，并在余数符号与 $s$ 的符号不同时修正它（$\mathit{state} \leftarrow \mathit{state} + s$，按符号探测；A.6）。

算法的严格数学规范见[附录](#section_hp_appendix)。

存在两种执行组织方式（issue #2 的循环倒置）。逐向量路径一次一个 64 元素向量，在暂存 state 缓冲中跑完全部 11 次迭代 —— 小 tile、重叠 tile 和行尾的回退路径。staged 路径**每个满向量每遍只推进一次迭代**，逐向量状态暂存于 `dst`；在 A2/A3 上每一遍中的每条操作都是一条覆盖该行全部满向量的 repeat 指令：

当 `validRows * (validCols / 64) >= TREM_HP_STAGED_MIN_VECS`（48）且 `dst` tile 不与输入重叠时启用 staged；`validCols / 64 <= 255`（8 bit repeatTimes）始终适用 —— 更宽的 tile 请拆分成多次调用。

### 如何在 `DEFAULT` 与 `HIGH_PRECISION` 之间选择（A2/A3）

*(注：A5 使用独立的寄存器级 FMA 实现且不使用 `tmp`；下表除特别说明外均描述 A2/A3 实现。)*

| 维度 | `DEFAULT` | `HIGH_PRECISION` |
|---|---|---|
| **算法（A2/A3）** | 单遍 `x - floor(x / s) * s` 加符号修正 | 以 $2^{24}$ 为基的逐位剥离 + Dekker 精确乘积（第 6..1 阶）、范围自适应跳阶与符号比较 |
| **正确性保证** | 适用于中小商（`q * s` 舍入会引入误差，$\lvert x/s \rvert \ge 2^{24}$ 后不可靠）；A5 上非规格或 $\pm\infty$ 除数返回 NaN | **A2/A3：**对所有有限 $x$、有限 $s \ne 0$ 且 $\lvert x/s \rvert < 2^{145}$（$\lvert s \rvert \ge 1$ 时覆盖全部有限 $x$）**按位精确**，与 NumPy `float32 %` 一致，并支持 $\pm\infty$ 与非规格除数 |
| **A2/A3 平均 SIMD 开销** | 1×（基准） | 常规范围（$\lvert x/s \rvert < 2^{23}$，跳过高阶）约 **2–3×**；极端大商激活多阶时约 **4–6×** |
| **UB 内存预算** | **A2/A3 (192 KB)：** 2 个数据 tile + 小 `tmp`；**A5 (256 KB)：** 2 个数据 tile（不使用 `tmp`） | **A2/A3 (192 KB)：** 2 个数据 tile + 较大 `tmp`；**A5 (256 KB)：** 2 个数据 tile（不使用 `tmp`） |

当商保持较小且追求最高吞吐时使用 `DEFAULT`；当商可能接近或超过 $2^{24}$、输入跨越大动态范围，或需要与 NumPy `float32 %` 按位一致时使用 `HIGH_PRECISION`。

### 精确梯级（第 6 至 1 次迭代）

在 issue #968 之前，除末次之外的每次迭代减去的都是普通的带舍入乘积 `RN(k * b)`。这只在数字的有效位约为 12 bit 以内时是精确的；再往上，乘积的舍入误差会整个落进余数，精确的末次迭代也无从挽回，因此从约 $2^{34}$ 的商开始所有通道都是错的（$\text{FLT\_MAX} \bmod 65.93$ 返回 0）。梯级因此被拆成两段：

- **第 11 至 7 次迭代（普通）。** 与之前一样 `state -= RN(k * RN(div * scale))`。只要 $|x| < |s| \cdot 2^{144}(1 - 2^{-25})$，这些数字都为 0，所以对 $|s| \ge 2^{-16}$ 和任意有限 $x$ 它们是空操作。只有 $|s| < 2^{-16}$ 且商超过 $2^{144}$ 时才真正生效：在结果契约之内（商小于 $2^{145}$）第 7 次迭代随后减去 $b_7$ 或 $2\,b_7$，二者都精确，并留下非负状态（A.2）；超出契约后它们保持原有的精度。
- **第 6 至 1 次迭代（精确，`FMOD_HP_EXACT_RUNGS_A2A3` = 6）。** 用 Dekker 的无误差变换精确地形成乘积 $k \cdot b$，并以单次舍入减去。两个 f32 值的余数总是可表示的，所以这次舍入是精确的，第 1 次迭代之后的状态就是真实余数（附录 A.3）。唯一的假设是 `vdiv`、`vmul`、`vadd`、`vsub` 与 `vmins` 就近偶舍入。该步骤每个分批向量需要七个 64 lane 临时向量和一个拆分掩码，因此 staged 的各遍按每次调用 $\min(C, 16)$ 个向量分批（`TREM_HP_FUSED_CHUNK_A2A3`；暂存窗口随分批取宽）。

**结果契约。** 对有限的 $x$ 和满足 $|x/s| < 2^{145}$ 的有限 $s \ne 0$，结果是精确的向下取整余数，逐位相同，包括零结果的符号，与 numpy 对 `float32` 的 `\%` 返回的值一致。当 $|s| \ge 1$ 时这覆盖任意有限的 $x$。后处理的余数符号修正过去探测 $r \cdot s$；除数很小时该乘积下溢为零，通道便保留 $x$ 的符号（继承自 A5）。现在改为比较符号（A.6）。

数字是舍入后商的下取整，可能比真实下取整大 1。当状态为 $\text{FLT\_MAX}$ 时，这一超出可能把 $k \cdot b$ 推过 $\text{FLT\_MAX}$（某些二进制区段中约 15% 的除数，例如 $s = 256.22974$），因此先把舍入后的乘积钳制到 $\text{FLT\_MAX}/\mathit{scale}$，再形成它的误差；该步骤保持精确（A.3，引理 4）。

这正是使 $4580025 \bmod -7.25$ 这类结果精确（$-3.0$ 而非 $-3.25$）、使 $\text{FLT\_MAX} \bmod \text{FLT\_MAX}/2^{23}$ 精确（$0$），并对任意量级的稠密尾数除数给出真实余数的原因。

## 高精度切分预算

### tmp tile 布局

高精度暂存是 `tmp` tile 上一个按容量取宽的窗口，$C = \max(\lfloor N/64 \rfloor, 1)$ 个向量（$N$ = 有效列数）。生命周期不相交的缓冲共享存储：

| 区域 | float 偏移 | 生命周期 |
|---|---|---|
| `bTmp` | `[0, 64C)` | 单次迭代内 —— 缩放后的除数，每迭代由宿主侧标量 `vector_dup` |
| `k` | `[64C, 128C)` | 商；乘积 `vmul` 之后兼作通用临时量（符号因子、选择操作数、探测值、修正候选） |
| `cmpMask` | `[128C, +maskF)` | 打包比较位掩码，从 `vcmp` 直到消费它的 `vsel` |
| `addrBuf` | `+8` | `cmpMask` 的完整 64 位地址，伴随每次 `set_cmpmask` |
| `state` | `+64`，仅 $C = 1$ | 逐向量回退跨 11 次迭代的状态 |
| `comp` | `+512\,\min(C,16)` | 精确梯级（`HpSplit12`、`HpExactSub`），按 $\min(C,16)$ 个向量分批：每个分批向量一个 12/12 拆分掩码和七个临时向量（商的拆分、舍入后的乘积、一个部分乘积，staged 路径下还有广播的除数及其拆分） |

商/临时量共用是安全的：`k` 在读取它的 `vmul` 处即死亡，后处理的探测值在被 `vcmp` 消费后才被候选覆盖 —— 每次交接都以 `pipe_barrier` 分隔（原地 `dst == src0` 操作是 A2/A3 的既有习惯）。staged 路径的状态在 `dst` 中，`state` 绝不随 $C$ 增长。

### tmp 占用

$$
\mathit{tmpCols}(N)=
\begin{cases}
208+512, & \text{TREMS},\ C=1 \\[2pt]
128C+8\lceil C/4\rceil+8+512\min(C,16), & \text{TREMS},\ C\ge 2 \\[2pt]
272+512, & \text{TREM},\ C=1 \\[2pt]
192C+8\lceil C/4\rceil+8+512\min(C,16), & \text{TREM},\ C\ge 2
\end{cases}
\qquad
C=\max\Bigl(\Bigl\lfloor \frac{N}{64}\Bigr\rfloor,\ 1\Bigr)
$$

其中 $8\lceil C/4\rceil$ 为打包比较掩码（按 32 字节对齐填充）；$C=1$ 的常量分支折入了 64 个 float 的逐向量 state 缓冲；$+512\min(C,16)$ 项是第 6 至 1 次迭代精确步的暂存窗口（`TREM_HP_FUSED_CHUNK_A2A3` = 16；把 `TREM_HP_FUSED_CHUNK_A2A3_OVERRIDE` 定义为 10 可让该窗口以及最宽的合法行保持原来的大小）。TREM 比 TREMS 多一个区域 —— 未缩放的 `|src1|` 行必须跨该遍的全部迭代存活作为重新缩放的源（它不能放进会被第 1 次迭代覆盖的 `bTmp`，也不能放进会被商中途覆盖的 `k`）。

### 各 tile 占用与最大切分

数据 tile 共 $n_{\text{tiles}} = 2$（TREMS）或 3（TREM）块 $M \times N$：

$$
\mathit{UBUF}(M,N) \;=\;
\underbrace{n_{\text{tiles}}\cdot 4MN}_{\text{数据 tile}} \;+\;
\underbrace{4\,\mathit{tmpCols}(N)}_{\text{tmp}}
\;\le\; 196608\ \mathrm{B}, \qquad C \le 255
$$

算例 —— 每个 tile 的字节大小：

| tile $[M, N]$ | dst | src | tmp | 总 UBUF | 占 196608 B | 分发（$M \cdot C$ 对 48） |
|---|---|---|---|---|---|---|
| $[1, 64]$ | 256 | 256 | 2880 | 3392 | 2% | 逐向量（1） |
| $[32, 64]$ | 8192 | 8192 | 2880 | 19264 | 10% | 逐向量（32） |
| $[12, 256]$ | 12288 | 12288 | 10304 | 34880 | 18% | staged（48） |
| $[8, 448]$ | 14336 | 14336 | 18016 | 46688 | 24% | staged（56） |
| $[2, 2048]$ | 16384 | 16384 | 49440 | 82208 | 42% | staged（64） |
| $[1, 8192]$ | 32768 | 32768 | 99360 | 164896 | 84% | staged（128） |
| $[8, 2240]$ | 71680 | 71680 | 51008 | 194368 | 99% | staged（280） |
| $[1, 10112]$ | 40448 | 40448 | 114976 | 195872 | 100% | staged（158） |

每个行数下最大的打包 $W$（TREMS；经验公式 $W \lesssim 20000/(R+1)$）：

| 行数 R | 1 | 2 | 3 | 4 | 7 | 8 | 12 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| 最大 W | 10112 | 6784 | 5056 | 4032 | 2496 | 2240 | 1536 | 1152 | 640 |

TREM（$W \lesssim 13200/(R+1)$）：相同行数下最大 W 分别为 6784 / 4480 / 3392 / 2688 / 1664 / 1472 / 1024 / 832 / 448；单行合法最大宽度为 `[1, 6784]`（196480 B）。

切分设计清单：

- 先定工作宽度 $N$ —— 它单独决定 tmp 大小；行数再由 $M \le (196608 - 4\,\mathit{tmpCols}(N))\,/\,(4N \cdot n_{\text{tiles}})$ 约束。
- 若需要 staged 路径：$C \le 255$ 且 $M \cdot C \ge 48$。
- 超出预算的按列分块：每次调用处理一个 tile。
- DEFAULT 路径的 tmp 契约小得多（`dstRowStride + maskF + 8` 个 float），同一 tile 可能对 DEFAULT 合法而对 HIGH_PRECISION 非法；请按实际分发的精度模式核对预算。

## 支持的 Tile 尺寸（A2/A3）

DEFAULT 路径的 `tmp` 列数，其中 $R$ 为 dst 行跨度（元素数）、$\mathit{maskF} = 8\lceil R/256\rceil$（int 路径将被除数的 float 域中间量与商链保存在 `tmp` —— 输入 tile 只读）：

$$
\mathit{tmpCols}_{\text{DEFAULT}}(N)=
\begin{cases}
R+8\lceil R/256\rceil+8, & \texttt{float} \\[2pt]
2R+8\lceil R/256\rceil+8, & \texttt{int32\_t}
\end{cases}
$$

HIGH_PRECISION 路径需满足上文[高精度切分预算](#高精度切分预算)中更大的契约。在 192 KB 统一缓冲预算与 `validCols/64 <= 255`（8 位 repeat 计数）限制下，各行数对应的最宽合法 `N`：

| 行数 | TREMS float | TREMS int32 | TREMS HP |
|---|---|---|---|
| 1 | 16192 | 12160 | 10112 |
| 2 | 9728 | 8128 | 6784 |
| 4 | 5440 | 4864 | 4032 |
| 8 | 2880 | 2688 | 2240 |
| 16 | 1472 | 1408 | 1152 |
| 32 | 704 | 704 | 640 |

经验公式：float 约 `N \lesssim 23500/(行数+1)`，int32 约 `N \lesssim 17500/(行数+1)`，staged-HP 上限见预算章节。更宽的 tile 需拆分为多次调用。两种精度模式均支持原地 `dst == src`。

## 约束

- **实现检查 （Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品）**:
    - `dst` 和 `src` 必须使用相同的元素类型。
    - 支持的元素类型：`float` 和 `int32_t`。
    - `dst` 和 `src` 必须是向量Tile。
    - `dst` 和 `src` 必须是行主序。
    - 运行时：`dst.GetValidRow() == src.GetValidRow() > 0` 且 `dst.GetValidCol() == src.GetValidCol() > 0`。
    - 原地操作（`dst` 与 `src` 分配到同一UB区域）在两种精度模式下均支持。
    - **tmp缓冲区要求**：
      - `tmp.GetValidCol() >= dstRowStride + maskF + 8`（float），或 `>= 2*dstRowStride + maskF + 8`（int32_t —— int 路径将被除数的 float 域中间量与商链保存在 `tmp`，输入 tile 只读），其中 `maskF = 8*ceil(dstRowStride/256)`
      - `tmp.GetValidRow() >= 1`（至少1行）
      - 数据类型必须与 `TileDataDst::DType` 匹配。
- **实现检查 (Ascend 950PR/Ascend 950DT)**:
    - `dst` 和 `src` 必须使用相同的元素类型。
    - 支持的元素类型：`float`、`int32_t`、`uint32_t`、`int64_t`、`uint64_t`、`half`、`int16_t` 和 `uint16_t`。
    - `dst` 和 `src` 必须是向量Tile。
    - 两个Tile的静态有效边界都必须满足 `ValidRow <= Rows` 且 `ValidCol <= Cols`。
    - 运行时：`dst.GetValidRow() == src.GetValidRow()` 且 `dst.GetValidCol() == src.GetValidCol()`。
    - 注意：tmp参数在Ascend 950PR/Ascend 950DT上被接受但不进行验证或使用。
    - `float` 的限制见[默认算法（A5）](#默认算法a5)。
- **除零**:
    - 在Ascend 950PR/Ascend 950DT上，`int64_t` 和 `uint64_t` 在 `scalar` 为零时分别返回 `-1` 和 `UINT64_MAX`（64 位全为 1）。
    - 行为由目标定义；CPU模拟器在调试构建中会断言。
- **有效区域**:
    - 该操作使用 `dst.GetValidRow()` / `dst.GetValidCol()` 作为迭代域。
- **对于 `int32_t` 输入（仅Atlas A2/A3 训练系列产品/Atlas A2/A3 推理系列产品）**：`src` 的元素和 `scalar` 必须在 `[-2^24, 2^24]` 范围内（即 `[-16777216, 16777216]`），以确保在计算过程中能精确转换为float32。
- **高精度算法**
    - 仅在Ascend 950PR/Ascend 950DT上有效，`PrecisionType`选项在Atlas A3 训练系列产品/Atlas A3 推理系列产品上将被忽略。

## 示例

```cpp
#include <pto/pto-inst.hpp>

using namespace pto;

void example() {
  using TileT = Tile<TileType::Vec, float, 16, 16>;
  TileT x, out;
  Tile<TileType::Vec, float, 16, 16> tmp;
  TREMS(out, x, 3.0f, tmp);

  // 高精度：8x448 tile，tmp 按高精度切分预算取宽
  // (C = 448/64 = 7, tmpCols = 128*7 + 8*ceil(7/4) + 8 + 512*7 = 4504)
  using HpTmpT = Tile<TileType::Vec, float, 1, 4504>;
  Tile<TileType::Vec, float, 8, 448> hpOut, hpSrc;
  HpTmpT hpTmp;
  TREMS<RemSAlgorithm::HIGH_PRECISION>(hpOut, hpSrc, 7.5f, hpTmp);
}
```

## 附录：高精度算法数学规范（A2/A3）<a name="section_hp_appendix"></a>

本附录给出 A2/A3 `HIGH_PRECISION` 实现的数学规范。记 $\mathrm{RN}$ 为 `float32` 就近偶舍入（24 位有效数字，$\mathit{minNormal} = 2^{-126}$，$\mathit{FLT\_MAX} = (2 - 2^{-23})\,2^{127}$），$\operatorname{ulp}(v)$ 为 $v$ 的最低位单位，$u \oplus v$、$u \otimes v$ 为带舍入的和与积。`vdiv`、`vmul`、`vadd`、`vsub` 与 `vmins` 实现的正是这些运算，这也是下文所有引理唯一的硬件假设。各条引理都只对幅值作论证，因此对负的状态与负的数字同样成立；$d$、$d_H$、$d_L$ 为正。

### A.1 语义与定义域

对有限的 $y \ne 0$，结果为向下取整求余：

$$
r \;=\; x - \lfloor x/y \rfloor\, y, \qquad r\,\operatorname{sign}(y) \in [\,0,\ |y|\,), \qquad \operatorname{sign}(r) = \operatorname{sign}(y)\ \text{（当}\ r \ne 0\text{）},
$$

并且是**精确计算**的：对有限的 $x$ 和满足 $|x/y| < 2^{145}$ 的有限 $y \ne 0$，返回值与 $r$ 逐位相等（A.2–A.6）；零结果保留 $x$ 的符号，与 numpy 的 `\%` 一致。由于 $|x| < 2^{128}$，当 $|y| \ge 1$ 时这对任意有限的 $x$ 都成立。契约：$y \ne 0$ 且 $y \ne \mathrm{NaN}$。保证范围：$|y| \ge 1$ 或 $y = \pm\infty$。特殊值：

| $x$ | $y$ | 结果 |
|---|---|---|
| NaN | 任意 | NaN |
| $\pm\infty$ | 任意 | NaN |
| $\pm 0$ | $y \ne 0$ | $x$（保留 $x$ 的符号） |
| 有限值 | $\pm\infty$ | $\operatorname{sign}(x) = \operatorname{sign}(y)$ 时为 $x$，否则 $\operatorname{copysign}(\infty, y) = x + y$ |

### A.2 数字剥离

核心是对 $\mathit{div} = |y|$ 逐个 24 bit 数字地削减 $\mathit{state} = |x|$。第 $i = 11, \dots, 1$ 次迭代使用缩放阶梯 $e(i) = 24(i-1)$：

$$
b_i \;=\; \mathit{div}\cdot 2^{e(i)}, \qquad
k_i \;=\; \begin{cases} \lfloor \mathrm{RN}(\mathit{state}/b_i) \rfloor & \text{求余 remainder} \\ \operatorname{trunc}(\mathrm{RN}(\mathit{state}/b_i)) & \text{fmod} \end{cases} \qquad
\mathit{state} \;\leftarrow\; \mathit{state} - k_i\, b_i .
$$

每一步在实现中的性质：

- **缩放后的除数。** $b_i$ 是 $\mathit{div}$ 的精确 2 的幂缩放，分两个精确步骤施加，每步至多 $2^{120}$（TREMS 把它们折入宿主常量，TREM 在向量单元上施加）。$b_i$ 超过 $\mathit{FLT\_MAX}$ 的那一级有 $b_i = +\infty$，商为 0、数字为 0，其更新是空操作。
- **商数字。** $k_i$ 是舍入后商的下取整，通过单条向量指令 `vconv_f322f32f`（fmod 为 `vconv_f322f32z`）直接在 float32 内完成。舍入可能将商抬高到下一个整数，故 $k_i$ 等于 $\lfloor \mathit{state}/b_i \rfloor$ 或比其大 1，且 $|k_i b_i| \le |\mathit{state}|(1 + 2^{-24})$。
- **范围自适应跳阶（`HpComputeStartRung`）。** 进入阶梯前，对 $|x|$ 做 `vmax`/`vcmax` 归约（TREM 同时对 $|y|$ 做 `vmin`/`vcmin`，TREMS 直接使用标量 $|y|$）以上界整块的最大商。对任意 $i \ge 2$，若 $b_i = \min(|y|)\cdot 2^{e(i)}$ 溢出为 $+\infty$ 或满足 $\max(|x|) < \tfrac{1}{2} b_i$，则每个有限通道均满足 $k_i = 0$（NaN 通道保持不变），因此直接跳过该阶且结果按位完全一致。
- **普通梯级，$i \ge 7$。** $\mathit{state} \leftarrow \mathit{state} \ominus \bigl(k_i \otimes \min(b_i, \mathit{FLT\_MAX})\bigr)$：乘积在该 chunk 的量级上舍入。这样的梯级只有在 $|\mathit{state}| \ge b_7 (1 - 2^{-25})$ 时数字才非零。在 A.1 的契约之内 $|x| < 2\,b_7$，故第 11 至 8 级是空操作，第 7 级取数字 0、1 或 2。此时它的更新是精确的（$k_7 b_7$ 是 f32 值，且 $|x|$ 与它相差不超过 2 倍），并留下**非负**状态。*证明。* 设 $|x| < k_7 b_7$。则 $|x| \ge k_7 b_7 (1 - 2^{-25})$ 落在 $k_7 b_7$ 所在的二进制区段内，或者，当 $k_7 b_7$ 是 2 的幂时，是它下方的最大 f32 值。第一种情形下 $k_7 b_7 - |x|$ 是 $\operatorname{ulp}(k_7 b_7)$ 的正整数倍，而 $\operatorname{ulp}(k_7 b_7)/b_7 = 2^{-23} k_7/m$（$m < 2$ 为 $k_7 b_7$ 的有效数字），大于商 $|x|/b_7$ 的半 ulp（其 ulp 在 $[1, 2)$ 内为 $2^{-23}$，在 1 以下为 $2^{-24}$），故舍入后的商小于 $k_7$。第二种情形下商为 $k_7 (1 - 2^{-24})$，它本身就是 f32 值，其下取整为 $k_7 - 1$。两种情形下数字都小于 $k_7$。∎ 契约之外，更高的普通梯级也会生效，并对乘积舍入。
- **精确梯级，$i \le 6$。** $\mathit{state} \leftarrow \mathit{state} - k_i b_i$ 精确（A.3），与符号无关：A.3 只对幅值作论证。无论 $k_i$ 是真实下取整还是大 1，新状态都满足 $|\mathit{state}| < b_i (1 + 2^{-23})$，因此下一个商仍小于 $2^{24}$，其数字又是一个精确的整数。新状态可能为负（数字超出）；此时其幅值小于 $b_i/2$。
- **符号引理。** 第 $i$ 级留下的负状态是 $\operatorname{ulp}(b_i)$ 的非零整数倍，因为它的减法的两个操作数都是：数字非零的状态落在 $k_i b_i$ 所在的二进制区段内，或者是它下方的最大 f32 值，而后者处数字为 0（普通梯级一条的论证）。于是对 $b_i = m \, 2^{e_i}$、$m < 2$，有 $|\mathit{state}| \ge \operatorname{ulp}(b_i) = 2^{e_i - 23} > b_{i-1} = b_i \, 2^{-24}$。因此负状态绝不会以小于某一级除数的幅值进入该级：它的数字至多为 $-1$，A.3 中的估计 $|s|/b < |k| + 1$、$|k b| \le |s|(1 + 2^{-24})$ 对它成立。它的幅值小于留下它的那一级除数的一半，而该除数至多为 $\mathit{FLT\_MAX}/(1 - 2^{-25})$，故 $|\mathit{state}| < 2^{127}$。
- **第 1 次迭代**使用未缩放的除数，在次正规区间把两个操作数同乘 $2^{24}$（A.5），并以修正 $\mathit{state} < 0 \Rightarrow \mathit{state} \leftarrow \mathit{state} + b_1$ 结束。

**命题。** 若以一个小于 $\mathit{div} \cdot 2^{145}$ 的非负状态进入第 6 次迭代，则第 1 次迭代之后的状态是该状态对 $\mathit{div}$ 的精确余数（提升区间内是对 $\mathit{div}\,2^{24}$ 的精确余数）。

*证明。* 该状态小于 $b_7$，故第 6 级是数字可能非零的第一级；又因该状态小于 $2^{128}$，其商小于 $2^{24}$。由 A.3，此后每个精确梯级都精确地计算 $\mathit{state} - k_i b_i$ 并留下 $|\mathit{state}| < b_i (1 + 2^{-23})$，可能为负；符号引理使 A.3 的条件对下一级仍然成立，如此重复直至第 1 级。经过第 1 级的修正后状态落在 $[0, b_1)$ 内，且与进入时的状态相差 $b_1$ 的整数倍：它就是余数。∎

取 $\mathit{state} = |x| < 2^{128}$，进入条件即 $|x/y| < 2^{145}$；$|y| \ge 1$ 时它自动成立。第 7 级剥除过时，进入状态也是非负的（见普通梯级一条）。

### A.3 一个精确梯级（`HpSplit12`、`HpExactSub`）

一个精确梯级接收状态 $s$（f32 值，$|s| \le \mathit{FLT\_MAX}$）、除数 $d > 0$（f32 值）、该级的缩放 $2^{\sigma}$（记 $b = d\,2^{\sigma}$）以及数字 $k$（整数，$|k| \le 2^{24}$ 且 $|k b| \le |s|(1 + 2^{-24})$），计算 $s - k\,d\,2^{\sigma}$：

$$
\begin{aligned}
p &= \mathrm{RN}(k d), \qquad p \leftarrow \min\bigl(p,\ \mathit{FLT\_MAX} \cdot 2^{-\sigma}\bigr) \\
k_H &= \text{把 } k \text{ 的尾数低 12 位清零}, \qquad k_L = k - k_H \\
d_H &= \text{把 } d \text{ 的尾数低 12 位清零}, \qquad d_L = d - d_H \\
A &= k_H d_H, \quad B = k_H d_L, \quad C = k_L d_H, \quad D = k_L d_L \\
e &= \bigl((A - p) + B + C\bigr) + D \\
s' &= \bigl(s - p\,2^{\sigma}\bigr) - e\,2^{\sigma}
\end{aligned}
$$

每个运算对应一条向量指令。把 $k$、$d$ 写成 $k = m_k\, U_k$、$d = m_d\, U_d$（$m_k, m_d$ 为 24 位整数，$U_k, U_d$ 为其 ulp），记 $u = U_k U_d$，则

$$
A = a h\, 2^{24} u, \quad B = a\ell\, 2^{12} u, \quad C = b h\, 2^{12} u, \quad D = b\ell\, u, \qquad a, b, h, \ell < 2^{12},
$$

其中整数 $a, h$ 为 $m_k, m_d$ 的高 12 位，$b, \ell$ 为低 12 位。

**引理 1（拆分）。** $k_H + k_L = k$ 且 $d_H + d_L = d$ 精确；$k_H$、$d_H$ 至多 12 位有效数字，$k_L$、$d_L$ 亦然。*证明。* 清掉尾数的第 11..0 位，保留的是前导 1 和尾数第 22..12 位。低位部分是被清掉各位的值，是 $\operatorname{ulp}(v)$ 的整数倍且小于 $2^{12}\operatorname{ulp}(v)$：是一个 f32 值，故形成它的减法精确。∎

**引理 2（部分乘积）。** $A$、$B$、$C$、$D$ 被精确计算且有限。*证明。* 两个至多 12 位有效数字的数之积至多 24 位，是 f32 值。$|A| \le |k d| \le |s|(1 + 2^{-24})\,2^{-\sigma} \le \mathit{FLT\_MAX}\,2^{-\sigma}$，而 $B$、$C$、$D$ 更小。∎

**引理 3（乘积的误差）。** $e = k d - p$ 精确，其中 $p$ 为钳制后的值。*证明。* $k d = (m_k m_d) u$，且 $k d - p$ 小于 $2^{24} u$（未钳制时 $p$ 与 $k d$ 相差不超过半 ulp；钳制时 $|k d - p| \le 2^{103-\sigma}$ 而 $u \le 2^{82-\sigma}$，见引理 4）。$A$ 与 $p$ 都是 $\operatorname{ulp}(p) = 2^{23} u$ 或 $2^{24} u$ 的整数倍，所以 $A - p$ 是 $\operatorname{ulp}(p)$ 的整数倍且幅值小于 $2^{15}\operatorname{ulp}(p)$：精确。三个部分和 $(A - p) + B$、$(A - p) + B + C$ 与 $e$ 分别等于 $k d - p - C - D$、$k d - p - D$ 与 $k d - p$；每个都是 $2^{12} u$ 的整数倍且幅值小于 $2^{36} u$，即至多 24 位有效数字的 f32 值，故每次加法都精确。∎

**引理 4（钳制）。** 数字为负时 $p < 0$，钳制不改变它，且 $p$ 有限：负状态小于 $2^{127}$（符号引理），故 $|k d| \le |s|(1 + 2^{-24}) < 2^{128} - 2^{103}$。以下设 $k \ge 0$。只有当 $k b \ge 2^{128} - 2^{103} > \mathit{FLT\_MAX} \ge s$ 时 $p$ 才会超过 $\mathit{FLT\_MAX}\cdot 2^{-\sigma}$。此时 $k$ 比真实下取整大 1，$k d - p \in [2^{103-\sigma}, 2^{104-\sigma})$，$k d \in [2^{128-\sigma} - 2^{103-\sigma},\, 2^{128-\sigma} + 2^{103-\sigma})$，于是 $u \le 2^{82-\sigma}$，而 $p$（此时为 $\mathit{FLT\_MAX}\cdot 2^{-\sigma} = (2^{24}-1)\,2^{104-\sigma}$）是 $2^{12} u$ 的整数倍：引理 2 与引理 3 所用的界对钳制后的值同样成立。*第一断言的证明。* $p$ 是唯一大于 $\mathit{FLT\_MAX}\cdot 2^{-\sigma}$ 的 f32 值 $2^{128-\sigma}$，或为 $+\infty$；而 $\mathrm{RN}(k d) \ge 2^{128-\sigma}$ 当且仅当 $k d \ge 2^{128-\sigma} - 2^{103-\sigma}$。∎

**引理 5（两次减法）。** $s \ominus p\,2^{\sigma} = s - p\,2^{\sigma}$，且 $s' = s - k\,b$ 精确。*证明。* $k = 0$ 时二者都显然。否则 $p\,2^{\sigma} = \mathrm{RN}(k b)$ 或 $\mathit{FLT\_MAX}$，$|k b| \le |s|(1 + 2^{-24})$，又由 $|s|/b < |k| + 1$ 得 $|k b| \ge |s|\,\frac{|k|}{|k|+1}(1 - 2^{-24}) \ge |s|/2$：两个操作数相差不超过 2 倍，由 Sterbenz 引理，第一次减法精确。对第二次减法，$k b$ 按构造是 $U_k U_d 2^{\sigma}$ 的整数倍，$s$ 亦然，因为 $|s| \ge |k b|(1 - 2^{-24})$ 使 $s$ 的指数至多比 $k d$ 的低 1，从而 $s$ 的 ulp 是 $U_k U_d$ 的整数倍。二者之差至多为舍入后商的半 ulp 乘以 $b$，故幅值小于 $2^{24} U_k U_d 2^{\sigma}$：是至多 24 位有效数字的 f32 值，减法精确地返回它。$e\,2^{\sigma}$ 是对小于 $2^{104}$ 的值做 2 的幂缩放，精确。∎

**推论。** $s' = s - k\,b$ 精确，即使舍入后的商把 $k$ 推到了真实下取整之上、$k b$ 不可表示。

**旧版末次迭代（issue #968 之前）。** 移植版本原先只让第 1 次迭代精确：用常数 $257$ 对 $b$ 做 Veltkamp 拆分加 TwoSum 级联，并带一个回退到普通两操作结果的有限性守卫。二者均已移除：第 6 至 1 次迭代使用上面的步骤，不再有回退。

### A.4 开销

每个批处理向量的 Dekker 精确步在第 1 阶为 17 条向量指令，第 6 至 2 阶为 19 条（多出两条用于缩放 $p$ 和 $e$，限幅各占一条），加上除法（1）和单指令下取整（`vconv_f322f32f`，1）。`HpExactSub` / `HpExactSubS` 内部将无依赖指令配对到 10 个 `pipe_barrier(PIPE_V)` 阶段（第 1 阶为 9 个）；TREMS 中 `HpExactSubS` 直接使用标量 `vmuls`，消除所有分块除数广播并将 `s.bTmp` 广播提升到每阶一次；TREM 分阶段路径将精确阶循环反转为 `row -> chunk -> rung 6..1`，使 `vabs(|src1|)` 每行仅执行一次、`HpSplit12` 每块仅执行一次。`s.addrBuf` 在 `HpScratchInitWindow` 中仅初始化一次，移除每次 `HpSelect` 的 V↔S 同步；范围自适应跳阶（`HpComputeStartRung`）跳过所有无效高阶。DEFAULT 算法保持不变。

### A.5 次正规除数区间

当 $|y| \le \mathit{minNormal}$（TREMS 在宿主判定，TREM 用打包掩码比较+选择逐元素判定）时，第 1 次迭代先同乘 $2^{24}$ 再取 $b_1 = |y|\,2^{24}$：除数提升精确（次正规的 2 的幂缩放），状态提升在 $|x|\,2^{24} \le \mathit{FLT\_MAX}$ 时精确。后处理仅对这些通道乘回 $2^{-24}$；该缩放精确，因为它把提升后的余数映射回未提升操作数的余数，而后者是一个 f32 值。本区间在 A.1 的保证范围之外，沿用 A5 的迭代算术。

### A.6 后处理

按序施加的选择链（向量形式；TREMS 标量形式在宿主侧解决依赖除数的分支）：

1. **符号恢复**：$x < 0 \Rightarrow \mathit{state} \leftarrow -\mathit{state}$。负次正规数可正确比较；$-0$ 读作 $0$，由第 4 步覆盖。
2. **次正规缩回**：提升过的通道上 $\mathit{state} \leftarrow \mathit{state}\cdot 2^{-24}$（A.5）。
3. **无穷除数**（$|y| = \pm\infty$）：A.1 的向下取整语义 —— 同号 $x$ 保持 $x$；异号 $x$ 取 $x + y = \operatorname{copysign}(\infty, y)$；$x = \pm\infty$ 变为 NaN（在同号选择之后重施加，否则该选择会把被除数留在那里）。符号探测要与除数相乘，而 $\pm 0 \cdot \pm\infty = \mathrm{NaN}$，故零通道保持 $x$。标量（TREMS）形式下无穷除数将整个迭代链短路（逐迭代除数广播与符号探测在 $\pm\infty$ 处均失效）；向量（TREM）形式下这些通道走完整条链，向下取整无穷选择在第 5 步之后执行，其后仅剩 NaN 重施加。
4. **零被除数**：定义域内除数下 $x = \pm 0 \Rightarrow x$（保留 $x$ 的符号）。
5. **余数符号修正**：$\mathit{state} \ne 0$ 且 $\mathit{state}$ 与 $y$ 异号 $\Rightarrow \mathit{state} \leftarrow \mathit{state} + y$。探测值为 $\mathit{state} \cdot \operatorname{sign}(y)$：TREMS 乘以主机端的标量符号（指令数与之前相同），TREM 用一次比较和一次选择逐通道形成 $\operatorname{sign}(y) \cdot \mathit{state}$（$y < 0$ 时取 $-\mathit{state}$：后处理多出两条向量指令）。这次加法是对 numpy 所用的完全相同的操作数（`fmod(x, y)` 再 `+ y`）做的一次带舍入运算，因此无论精确值 $y - |\mathit{state}|$ 是否可表示，该通道都与 numpy 的 `\%` 相等。**为何不用乘积。** A5 以及本移植在 issue #968 之前探测带舍入的乘积 $\mathit{state} \cdot y$。一旦 $|\mathit{state} \cdot y| < 2^{-150}$ 它就下溢为零，这要求 $|y| < 1$，并且一旦 $|y| < 2^{-75}$ 对每个非零余数都成立；此时修正被跳过，该通道保留 $x$ 的符号，误差为 $|y|$。符号探测不会下溢或溢出。标量形式对无穷 $y$ 跳过；向量形式在第 3 步的选择覆盖无穷除数通道之前执行（零除数加上零）。

### A.7 执行组织

两种调度求值同一张 A.2–A.6 的逐通道数据流图：**逐向量**路径（一个 64 元素向量跑完全部 11 次迭代 + 后处理；用于小 tile、重叠 tile 与行尾）与 **staged** 路径（每遍对一行全部满向量推进一次迭代，状态暂存于 `dst`；第 11 至 7 次迭代的每条操作是一条 repeat 指令，第 6 至 1 次迭代每条操作按 $\min(C, 16)$ 个向量分批，即 `TREM_HP_FUSED_CHUNK_A2A3`）。分批只重排*跨通道*的操作；单通道内的 RN 数据流不变，故两种调度 —— 以及 staged 各遍的任意分块 —— 产出按位一致的逐通道结果。
