# 显式 CCU GEMM AllReduce 融合算子示例

## 概览

本示例演示如何在 Ascend A5 平台上使用 PTO **显式 CCU（Collective Communication Unit）融合编程模型**实现多卡 GEMM + AllReduce 融合算子。算子采用 **Cube 计算流 + AIV 提交流 + CCU 硬件集合通信引擎** 三方协同流水线：Cube 按组产出连续打包的 GEMM 分块，单核 AIV 轮询组就绪计数并向 CCU 下发任务描述符与入口 CKE 门铃，由 CCU 硬件独立完成跨卡 `TREDUCE` 与 `TBROADCAST`，实现计算与集合通信的高效重叠。

## 支持的 AI 处理器与软件环境

- **处理器架构**：Ascend A5（如 `Ascend950DT_9582`，Cube 架构 `dav-c310-cube` / Vector 架构 `dav-c310-vec`）
- **CANN 版本**：CANN 9.3.0
- **支持卡数**：1～16 rank（`kCcuProgramMaxRanks = 16`；`run.sh` 默认支持 1～8 卡快速运行，各 rank 通信通道须能绑定到同一个 CCU die）

## 目录结构

```text
kernels/manual/a5/ccu_gemm_ar/
├── CMakeLists.txt           # 构建配置（Cube 核、含 CCU 提取的 AIV 核、Host 可执行文件）
├── run.sh                   # 一键数据生成、构建与多卡 MPI 运行脚本
├── config.h                 # 全局矩阵维度、Tile 大小、分组策略（G0/GMID/GTAIL）与蛇形映射
├── ccu_gemm_ar.hpp          # Host/Device 共享参数结构体（ComputeArgs、ProgressArgs）与 Launcher 声明
├── ccu_group_table.hpp      # Tile 线性序号到分组号及连续 Packed 槽位的映射表结构
├── compute.cpp              # GEMM 计算内核（Cube 架构，蛇形遍历 + Packed 写回 + 原子递增 groupDone）
├── gemm_k_iteration.hpp     # K 维迭代模板（L1 stepK=4 批量加载 + L0A/L0B 双缓冲流水）
├── aiv_kernel.cpp           # AIV 提交内核与显式 __ccu__ 通信函数（TREDUCE + TBROADCAST 两阶段融合）
├── inline_aiv_kernel.cpp    # 独立的 AIV 内联 CCU 指令级融合示例
├── main.cpp                 # Host 入口：MPI/ACL/CCU 初始化、Mission 注册与复用、三种模式测速与校验
├── comm_mpi.h               # MPI 动态加载封装（dlopen/dlsym，免编译期硬链接依赖）
├── gen_data.py              # 生成指定卡数的 FP16 输入矩阵与 FP32 Golden 参考数据
├── verify_output.hpp        # Packed 布局还原与 FP16→FP32 精度校验逻辑
├── verify_output_test.cpp   # 校验逻辑单元测试（CTest）
└── input/                   # 预置及生成的测试输入与 Golden 二进制文件（R2/R4/R8）
```

## 算子说明

### 计算功能

本示例实现多卡全量 GEMM + AllReduce 求和：

$$
C_{\text{final}} = \sum_{i=0}^{\text{nranks}-1} A_i \times B
$$

其中：

- `A_i` 为 `M×K`（每 rank 独立输入）
- `B` 为 `K×N`（所有 rank 共享输入，内存中按 `DN` 布局即 `N×K` 行主序存储）
- `partial[i]` 为每 rank 本地 GEMM 中间结果 `C_i = A_i × B`（按分组连续打包存储）
- `output[i]` 为 AllReduce 归约广播后的最终输出 `C_final`（与 `partial` 采用相同的分组打包布局）

### 算子规格

| 项目 | 值 |
| --- | --- |
| OpType | `GEMM + Explicit CCU AllReduce` |
| 输入 | `A_i`: `M×K`, `float16`, `ND`（每 rank 独立）；`B`: `K×N`, `float16`, `DN`（所有 rank 共享） |
| 输出 | `C_final`: `M×N`, `float16`, Packed Tile 布局（AllReduce 求和结果） |
| 计算 Kernel | `gemm_ar_cube`（Cube 架构，`dav-c310-cube`） |
| 提交 Kernel | `gemm_ar_aiv`（Vector 架构，`dav-c310-vec`，固定单 block `<<<1>>>`） |
| 通信函数 | `__ccu__ CcuEvent AllReduce(ParallelGroup<Gm>& input, ParallelGroup<Gm>& output)` |

## Tiling 与通信分组参数

`config.h` 中默认配置以 `M=5416, K=6144, N=1408` 为基准，自动向上对齐到基本分块大小：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `G_ORIG_M` / `G_M` | `5416` / `5504` | 原始 M 维与按 `128` 对齐后的 M 维（`43` 个 M-tile） |
| `G_ORIG_K` / `G_K` | `6144` / `6144` | K 维大小（须为 `G_BASE_K × kStepK = 256` 的整数倍） |
| `G_ORIG_N` / `G_N` | `1408` / `1536` | 原始 N 维与按 `256` 对齐后的 N 维（`6` 个 N-tile） |
| `G_BASE_M` × `G_BASE_K` × `G_BASE_N` | `128 × 64 × 256` | Cube 基本计算分块；单个输出 Tile 占 `64 KiB`（FP16） |
| `kStepK` | `4` | L1 单次 `TLOAD` 连续搬运的 K-slice 数 |
| `G_NUM_TILES` | `258`（`43 × 6`） | 全图总 Tile 数 |
| `COMPUTE_BLOCK_NUM` | `32` | 默认启动的 AIC 核数（可通过 `--aic=N` 下调） |
| `CONFIG_COMM_GROUP_TILES` | `26` | 默认每组包含的 Tile 数（`G0=26, GMID=26, GTAIL=0`） |
| `G_NUM_GROUPS` | `10` | Pipelined 模式下共切分为 10 组（前 9 组各 26 个 Tile，尾组 24 个 Tile） |
| `kMaxGroups` | `16` | 单次 Mission 注册支持的最大分组请求数 |

## 整体架构

与纯 Vector 轮询 RDMA 窗口的 `gemm_ar` 不同，`ccu_gemm_ar` 将跨卡规约与广播完全卸载给片上 **CCU 硬件引擎**，AIV 仅用 **1 个核**充当轻量级“组调度与门铃提交器”，几乎不与 AIC 争抢 HBM 带宽：

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  Cube Stream (32 AIC)              AIV Stream (1 AIV)            CCU Engine (Hardware) │
│                                                                                        │
│  gemm_ar_cube:                     gemm_ar_aiv:                  Explicit AllReduce:   │
│  ┌─────────────────────────┐       ┌──────────────────────────┐  ┌───────────────────┐ │
│  │ for linear in snake:    │       │ for group in 0..groups-1:│  │ 1. 消费入口 CKE   │ │
│  │   L1→L0→Cube K-loop     │       │   轮询 groupDone[group]  │  │ 2. 读取 GM/XN 参数│ │
│  │   查表写连续槽位:       │       │     == tilesInGroup      │  │ 3. TREDUCE (Sum)  │ │
│  │   partial[packedSlot]   │       │   绑定本 rank 负责分片:  │  │    ↓ (MS Handoff) │ │
│  │   dsb(DSB_DDR)          │──────▶│   BindShard(root = self) │─▶│ 4. TBROADCAST     │ │
│  │   st_atomic(+1)         │ group │   写 GM 行 / XN 寄存器   │CKE│ 5. 推进完成计数   │ │
│  │     → groupDone[group]  │ Done  │   置位入口 CKE           │  │    completedVA++  │ │
│  └─────────────────────────┘       │   TWAIT(recordVA >= seq) │◀─┴───────────────────┘ │
│                                    └──────────────────────────┘    Completion Signal   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## 核心机制详解

### 1. 计算内核与 Packed 分组布局（为什么不按原矩阵坐标写回？）

CCU 的 `TREDUCE` 和 `TBROADCAST` 要求每次操作的输入、输出都是**地址连续且各分片等长的 GM 区间**。而 Cube 为了提升 L1 复用，采用的是蛇形（snake-scan）遍历顺序，且每组 Tile 数未必能被 `ranks` 整除。因此，本算子通过 `CcuGroupTileMap` 将计算顺序与连续通信内存解耦：

1. **蛇形分块遍历（Snake-scan）**：`CcuGgSwizzleTileIndex()` 将线性任务号 `linear` 映射为矩阵网格 `(mi, ni)`——偶数 M 行从左往右、奇数 M 行从右往左遍历，使相邻 Tile 共享 B 矩阵分块以提升 L1 命中率。
2. **三级双缓冲 K-loop**：`ProcessKIteration()` 每 `kStepK = 4` 次迭代从 GM 批量 `TLOAD` 数据到 L1（ping/pong），每次迭代 `TEXTRACT` 提取单步 K-slice 到 L0A/L0B（ping/pong），在 L0C 中以 FP32 累加。
3. **Packed 连续槽位写回**：Host 在 `BuildGroupPlan()` 中预先将 `G_NUM_TILES = 258` 划分为若干通信组 `g`。对第 `g` 组（含 `take` 个有效 Tile）：
   - 每个 rank 负责的分片长度为 `shardTiles[g] = CeilDiv(take, ranks)` 个 Tile；
   - 该组在 Packed 缓冲区中占用 `ranks × shardTiles[g]` 个连续 Tile 槽位（末尾不足部分自然留作对齐填充槽位，最多多出 `ranks - 1` 个 Tile）；
   - Cube 完成 `linear` 号 Tile 后，通过 `TSTORE`（FP32→FP16）直接写入 `partial[self]` 的 `packedOfLinear[linear]` 连续槽位。
4. **组就绪原子计数**：`TSTORE` 后执行 `pipe_barrier(PIPE_ALL)` 与 `dsb(DSB_DDR)` 确保数据落盘，随后对 `groupDone[group * kReadyStride]`（每槽间隔 16 个 `int32_t` 即 64B cache line 隔离）做 `dcci` + `st_atomic<int32_t>(1)` 累加。当计数达到 `tilesInGroup[g]` 时，整组连续数据即已完备。

```text
Group g 在 Packed 缓冲区中的连续排布（以 4 卡、take=26 为例，shardTiles = CeilDiv(26, 4) = 7）：
┌──────────────────┬──────────────────┬──────────────────┬──────────────────────────┐
│ Rank 0 负责分片  │ Rank 1 负责分片  │ Rank 2 负责分片  │ Rank 3 负责分片          │
│ (7 tiles: 0..6)  │ (7 tiles: 7..13) │ (7 tiles: 14..20)│ (5 有效 + 2 对齐补齐槽位)│
└──────────────────┴──────────────────┴──────────────────┴──────────────────────────┘
|<─────────────────────────── 共 4 × 7 = 28 个连续 Tile ───────────────────────────>|
```

### 2. 显式 CCU 通信与分片并发 AllReduce

通信逻辑由 `aiv_kernel.cpp` 中的显式 `__ccu__` 函数声明：

```cpp
__ccu__ CcuEvent AllReduce(ParallelGroup<Gm>& input, ParallelGroup<Gm>& output)
{
    auto scratch = ccu::ScratchLike(input[0]);
    auto reduceCtx = ccu::GetContext();
    auto broadcastCtx = ccu::GetContext();
    auto reduced = TREDUCE<CollEngine::CCU>(input, scratch, ReduceOp::Sum, reduceCtx);
    return TBROADCAST<CollEngine::CCU>(output, scratch, broadcastCtx, reduced);
}
```

这段代码在运行时的执行方式有三个非常关键的设计点：

- **各 Rank 并发担任各自分片的 Root（`root = self`）**：
  单次 `TREDUCE + TBROADCAST` 是以某个指定 `root` 为中心的规约与广播。在 `aiv_kernel.cpp` 的 `BindShard()` 中，Rank `r` 以 `root = self` 构造 `ParallelGroup<Gm>`，并将所有 peer 的视图指向当前 Group 内**第 `r` 号分片**（偏移为 `packedTile + self * shardTiles`，长度为 `shardTiles` 个 Tile）。这样在同一个 Group 内，`N` 个 rank 各自的 CCU 同时将属于自己那 `1/N` 分片的跨卡数据规约到自身并广播回全体 rank——**`N` 个并发的 Rooted Reduce+Broadcast 合起来恰好等价于整组数据的 AllReduce**。
- **MS Handoff（片上直连交接，免 GM 中转）**：
  `AllReduce` 中的中间变量 `scratch` 仅被紧随其后的 `TBROADCAST` 消费。只要分片大小满足 CCU 片上资源预算，注册阶段会自动启用 **MS Handoff**（`mission.UsesMsHandoff() == true`），将 `TREDUCE` 结果直接保留在 CCU MS 存储中交接给 `TBROADCAST`，既省去了一份 GM `scratch` 内存分配，又消除了中间读写 HBM 的带宽开销。若需强制走 GM 中转路径进行测试，可在所有 rank 上设置 `PTO_CCU_FUSION_FORCE_GM=1`。
- **独立输入/输出偏移能力验证**：
  AIV 提交器要求同一调用内所有 rank 的输入相对各自注册基址偏移一致（`inOff`）、输出相对各自注册基址偏移一致（`outOff`），但 **`inOff` 与 `outOff` 可以各自独立**。`main.cpp` 特意将 `args.output[rank]` 相对注册基址 `peerOutput[rank]` 向后平移了 1 个 Tile（`outputShiftBytes = G_TILE_BYTES`），用于验证输入与输出偏移不相等的一般场景。

### 3. 编译期提取与运行期提交/同步链路

#### 编译期自动提取（`extract_ccu_fusion.py`）

`CMakeLists.txt` 为显式版本的设备目标开启 `PTO_AUTO_CCU` 并引入 `cmake/pto_ccu_fusion.cmake`。外部安装用户可通过 `find_package(pto-isa REQUIRED)` 自动引入该模块。构建期自动扫描带 `__ccu__` 定义的设备目标并串联以下步骤：

1. 使用 `bisheng` 对 `aiv_kernel.cpp` 执行 CCE 预处理；
2. `tools/ccu/extract_ccu_fusion.py` 解析 `__ccu__` 函数与 `aiv_kernel.cpp` 中的调用点，生成两份产物：
   - **Host 注册头文件 `aiv_kernel.hpp`**：定义编译期通信计划描述符 `pto_ccu_generated::gemm_ar_aiv`；
   - **降级后的 AIV 源码 `aiv_kernel.cpp`（位于构建生成目录）**：剥离 `__ccu__` 定义并将 `AllReduce(in, out)` 替换为底层提交调用，并在 AIV kernel ABI 参数列表末尾自动追加 `pto::comm::CcuExecContext` 上下文参数。

#### 运行期生命周期与双模式参数发布

1. **注册（`RegisterCcu`）**：`RegisterCcu(*ccuDevice, pto_ccu_generated::gemm_ar_aiv, registration)` 绑定通信域通道、选择可容纳所有 peer 通道的 CCU die，并申请 CCU 入口、CKE 门铃与完成计数器。该步骤开销较大，位于计时窗之外，**单次注册可跨多次 Launch 和不同分组计划复用**（见 `--reuse-group-tiles`）。
2. **启动（`LaunchCcu`）**：`LaunchCcu(mission, launchArgs)` 为本轮运行绑定各 rank 的缓冲区基址数组、`MemToken`、最大容量以及声明的工作项数量（`workItemCount = args.groups`），同时将 GM 上的完成计数器归零。
3. **AIV 逐组提交与等待**：
   - 每个 rank 仅启动 1 个 AIV block，最多保持 1 笔在途请求，按序提交全部 `workItemCount` 个分组；
   - **GM 参数路径（默认）**：AIV 将包含 `inOff`、`bytes`、分块迭代参数与 `outOff` 的 8 个 64-bit 描述符字写入 GM 参数行并 `dcci` 刷出，随后触发入口 CKE；
   - **XN 寄存器路径（可选）**：设置 `PTO_CCU_GEMM_AR_USE_XN=1` 时，注册阶段预留 8 个映射的 `XN` 寄存器地址，AIV 在触发入口 CKE 前通过严格保序的标量 MMIO 写（配合 `DcciCke` + `dsb(DSB_DDR)`）直接写入参数，与 GM 路径共享同一套调用接口和完成记录；
   - CCU 先消费入口 CKE，再读取该笔描述符，待跨卡广播在各 rank 完成后推进 GM 完成计数；
   - AIV 从返回事件的 `event.recordVA` 构造 `Signal`，通过 `TWAIT(done, static_cast<int32_t>(event.seq), WaitCmp::GE)` 阻塞等待本组完成。
4. **排空与回收（`Synchronize`）**：AIV 流结束后，Host 必须调用 `mission.Synchronize(timeoutMs)` 等待 CCU Mission 彻底退出。**注意**：再次调用 `LaunchCcu` 会将同一份完成计数器清零，调用方必须在重新 Launch 或释放 `CcuDevice` 前结束所有旧事件查询并保存所需结果。

## 内存布局与 MemToken 注册

CCU 跨卡直接访问的内存必须通过 `CcuDevice::MemToken()` 获取硬件内存访问凭证，并通过 `CommMpiAllgather` 将各 rank 的基址与 `token` 交换给所有对端。`main.cpp` 将需要跨卡访问的张量合并在一次连续 `payload` 分配中统一生成单个 `MemToken`：

| 缓冲区 | 大小 | 跨卡访问 / Token | 用途 |
| --- | --- | --- | --- |
| `partial` | `bufferCapacityBytes` | **是（含在 `payload` Token 内）** | Cube 写入本地 GEMM Packed Tile，CCU `TREDUCE` 跨卡读取 |
| `output` | `bufferCapacityBytes + outputShiftBytes` | **是（含在 `payload` Token 内）** | CCU `TBROADCAST` 跨卡写入最终结果（实际视图从 `+1 Tile` 偏移起） |
| `scratch` | `bufferCapacityBytes`（MS 交接时为 `0`） | **仅 GM 路径分配并纳入 Token** | 当未启用 MS Handoff 时存放 `TREDUCE` 中间结果 |
| `ready` (`groupDone`) | `kMaxGroups × 16 × 4B` | 否（仅本卡访问） | Cube 原子累加、AIV 轮询的每组完成 Tile 计数 |
| `groupMap` | `sizeof(CcuGroupTileMap)` | 否（仅本卡访问） | Cube 查询 `linear → (group, packedSlot)` 的映射表 |
| `deviceArgs` | `sizeof(ProgressArgs)` | 否（仅本卡访问） | Host 上传给 AIV 的分组跨度与 peer 基址参数 |
| `lhs` / `rhs` | `G_M×G_K×2B` / `G_N×G_K×2B` | 否（仅本卡访问） | 本地 GEMM 输入矩阵 `A_i` 与 `B` |

其中 `bufferCapacityBytes = (G_NUM_TILES + (ranks - 1) * kMaxGroups) * G_TILE_BYTES`，预留了最多 `kMaxGroups` 个分组可能产生的对齐填充槽位，保证在同一份注册内存上切换任意分组计划均不会越界。

## 实测性能（参考）

以下数据在 **4 卡 `Ascend950DT_9582`、CANN 9.3.0** 上实测（设备 4–7，`ASCEND_GLOBAL_LOG_LEVEL=3`，`HCCL_OP_EXPANSION_MODE=CCU_MS`，`HCCL_PTO_GATE_DIE_ID=1`）。形状为 `M=5416, K=6144, N=1408`（对齐后 `5504×1536`，共 `258` 个 Tile），`compute_blocks=32`。每 rank 计算完整 GEMM `C_i = A_i × B`，显式 CCU AllReduce 对 4 个 `C_i` 求和，所有 rank 校验通过（`maxDiff=0.117859, err=0`）：

| 指标 | 实测值 |
| --- | --- |
| Compute-only | `319.942 us`（`292881 GFLOPS`） |
| Sequential | `527.851 us`（compute `312.296 us` + comm `215.555 us @ 109.9 GB/s`） |
| Pipelined | **`390.237 us`**（compute done `302.636 us`，comm done `390.237 us @ 60.7 GB/s`） |
| Speedup | `1.353x` |
| Time saved | `137.6 us`（`26.1%`） |
| Overlap eff | `63.8%` |
| Throughput | `960493 GFLOPS`（4 卡总计） |

### 评测口径与指标说明

每种模式各自发布分组计划，先预热 5 次再正式采样（`Compute-only` 采 5 次，`Sequential` 与 `Pipelined` 各采 10 次）。每轮迭代取所有 rank 中的最慢耗时作为该样本值，上表为样本均值。`A`、`B` 在循环外仅上传一次；清零缓冲区、`LaunchCcu` 和参数上传均在全卡同步（`AllRanksOk`）之前完成，计时起点 `t0` 打在同步返回之后，Mission 注册与结果校验均不在计时窗内。

- **Compute-only**：纯 GEMM 耗时，不启动 AIV 和 CCU，记录从 `t0` 到 Cube 流返回的 Host 时间（单卡 GFLOPS 按 `2 * M * K * N` 计算）。
- **Sequential**：单组模式（`1` 个 group 覆盖全部 `258` 个 Tile），等待 Cube 流完全返回后再启动 AIV 提交 CCU，计算与通信完全串行。`compute` 为 Cube 返回耗时，`comm` 为此后直到 AIV 与 CCU 均返回的耗时。
- **Pipelined**：流水重叠模式（`10` 个 group：`9×26 + 24` 个 Tile），Cube 运行的同时 AIV 逐组检测就绪并提交给 CCU。`compute done` 为 Cube 流 ACL Event 测得的设备执行耗时（`302.636 us`），`comm done` 为从 `t0` 到 Cube、AIV、CCU 全部返回的端到端总耗时（`390.237 us`）。
- **Speedup / Time saved / Overlap eff**：`Speedup = Sequential / Pipelined`；`Overlap eff = Time saved / min(Sequential compute, Sequential comm) = 137.6 / 215.555 = 63.8%`。
- **通信带宽计算口径**：与 `gemm_ar` 采用相同的跨卡远端传输字节口径——4 卡下全量 258 个 Tile 按 4 卡分片每卡约负责 `65` 个本地 root Tile，需接收或发送 `(258 - 65)` 个远端 Reduce Tile 加 `65 × 3` 个远端 Broadcast Tile（每个 Tile `128×256×2B = 64 KiB`）。

## 构建与运行

### 方式一：在本目录独立构建并运行（推荐）

进入本示例目录执行 `run.sh`。若缺少对应卡数的输入数据，脚本会自动调用 `gen_data.py` 生成并通过 `mpirun` 启动多卡进程（可通过 `ASCEND_RT_VISIBLE_DEVICES` 指定物理设备列表）：

```bash
cd kernels/manual/a5/ccu_gemm_ar

# 默认构建并在 4 卡上运行
./run.sh -n 4

# 仅构建并准备输入数据 / 仅复用已有构建产物运行
./run.sh -n 4 --build-only
./run.sh -n 4 --run-only --build-dir ./build

# 自定义 AIC 核数，并在同一份 CCU 注册下改用 128 tiles/group 再验证一轮 Mission 复用
./run.sh -n 4 --aic=28 --reuse-group-tiles=128
```

### 方式二：通过 CMake 选择内联 CCU kernel

`inline_aiv_kernel.cpp` 定义 `gemm_ar_inline_aiv`，在分组循环中直接写 CCU 指令链。

```cpp
auto scratch = ccu::ScratchLike(in[0]);
auto reduced = TREDUCE<CollEngine::CCU>(in, scratch, ReduceOp::Sum);
const auto event = TBROADCAST<CollEngine::CCU>(out, scratch, reduced);
```

配置时设置通用选项 `PTO_CCU_INSTRUCTION_FUSION=ON`。本示例用该选项选择内联 AIV kernel，两种配置共用 Cube kernel、输入和结果校验。加载 CANN 环境后，在本示例目录执行以下命令。

```bash
cmake -S . -B build-inline -DPTO_CCU_INSTRUCTION_FUSION=ON
cmake --build build-inline --target ccu_gemm_ar
python3 gen_data.py --ranks 2
./run.sh --run-only --build-dir build-inline -n 2
```

### 在其他算子中启用指令级 CCU 融合

在已有的 A5 AIV 设备目标上设置目标属性。也可以在整个 CMake 目录开启 `PTO_CCU_INSTRUCTION_FUSION`。

```cmake
find_package(pto-isa REQUIRED)
set_property(TARGET my_aiv PROPERTY PTO_CCU_INSTRUCTION_FUSION ON)
```

为内联融合目标直接列出设备源码路径。每个文件支持一个 AIV 入口，在同一语句块内按依赖关系划分 Mission。显式 `__ccu__` 源码使用单独的设备目标并设置目标属性 `PTO_AUTO_CCU ON`，该属性优先于目录的内联默认值。配置生成器表达式、入口内的预处理指令和可能跳过某个 Mission 的控制流会触发诊断。

对 `my_kernel.cpp`，构建会在 `generated/my_aiv/` 下生成 `my_kernel.ccu.hpp` 和 `aiv/inline/my_kernel.aiv.cpp`。设备目标编译生成的 AIV 源码。Host 链接该设备目标，并将 `pto_ccu_generated::target_my_aiv::source_my_kernel::<AIV入口名>` 传给 `RegisterCcu`。用 `LaunchCcu` 绑定运行时参数，启动 AIV 时传入 `mission.Context()`。

支持 `TREDUCE`、`TBROADCAST`、`TGATHER`、`TSCATTER`、`TGET_ASYNC` 和 `TPUT_ASYNC`。用 `auto` 或 `const auto` 绑定事件。同一 Mission 中，每个后继阶段要么显式依赖前一阶段的事件，要么读取前一阶段唯一定义的数据。提取器为 CCU 阶段和中间的 AIV 语句建立统一依赖图，跟踪数据、事件以及对同一存储位置的读写顺序。它优先合并可通过 MS 传递的边。如果合并会引入环，则保留依赖顺序。生成的 Mission 按拓扑顺序串行提交，AIV 语句保持原有相对顺序。

```cpp
auto got = TGET_ASYNC<CollEngine::CCU>(tmp, src, fromPeer);
auto sent = TPUT_ASYNC<CollEngine::CCU>(dst, tmp, toPeer, got);
if (!sent.Wait()) { trap(); }
```

[relay.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/relay.cpp) 中两次传输共用一次提交，`tmp` 仍是本地 GM。使用具名张量或 `ParallelGroup` 元素，rank 和下标使用变量名或非负十进制整数。内联调用不传 context；Host 设置 `maxPayloadBytes`，并通过 `LaunchArgs::peerWindows` 按 rank 提供覆盖传输地址的 payload 窗口和 token。仅用于点对点传输的张量不占 `buffers` 槽。生成器保留传输顺序；如 [relay_bias.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/relay_bias.cpp) 所示，中间等待并修改 `tmp` 时会分成两个 Mission。

- [interleaved.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/interleaved.cpp) 按 `Reduce₁, Reduce₂, Broadcast₁, Broadcast₂` 的顺序写入两条独立链。提取器生成 `Reduce₁ → Broadcast₁` 和 `Reduce₂ → Broadcast₂` 两个 Mission，各触发一次。两个广播分别消费各自的私有临时值，均可使用 MS。Host 仍按源码中的首次使用顺序绑定 `[in1, in2, out1, out2, tmp1, tmp2]`。若重排涉及的读写缓冲区在任一 rank 上重叠，例如 `out1` 与 `in2` 重叠，`LaunchCcu` 会在入队前返回 `CCU_E_PARA`。
- [independent.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/independent.cpp) 在 Reduce 和 Broadcast 间执行独立的 `TADD`。两条通信指令合成一个 Mission，每个工作项只触发一次入口 CKE。只有私有临时值且唯一消费者与生产者兼容时才可走 MS。若还要读取具名 GM 结果，可以保留同一 Mission 并写回 GM。
- [materialized.cpp](../../../../tests/npu/a5/comm/st/testcase/tccu_partition/materialized.cpp) 中的 AIV 通过引用修改 Reduce 结果。生成代码先提交并等待第一段，执行 AIV 操作，完成内存屏障后再触发第二段。调用者等待最后的完成事件。每个工作项的每一段各发布一份描述符、触发一次 CKE。等待、未知副作用和无法证明独立的访问也会导致切分。段内仍可独立启用 MS。
- GM 视图在对应段提交前须可用。`LaunchArgs::buffers` 按 GM 视图首次出现的顺序排列，再按声明顺序为临时值留槽。跨段、AIV 可见或因资源限制回退到 GM 的临时值都需要实际的 GM 空间。临时组的形状来自 `ScratchLike`，根由各段对该组的根约束共同确定。
- AIV 用动态下标访问临时组或传递整个组时，提取器必须能证明所有 rank 已初始化。例如，固定根为 0 的 `TREDUCE` 只写入 `tmp[0]`，此时应在 rank 0 上访问 `tmp[0]`。普通函数也可能保存元素引用或派生视图，因此将临时组或其元素传给函数后，对该组的后续写入会保留在 GM 中。
- 分段前整条链最多 32 个阶段、8 个外部 GM 视图，每段最多 8 个视图（包括物化为视图的临时组）。当前最多 4 个 Mission，分段路径不支持 mapped XN。注册还要满足设备资源限制，提取器不会根据硬件预算自动重新分段。
- Host 在启动前上传全部分段的参数。同一 rank 的所有分段都成功入队后，CCU 才开始等待 AIV 的入口 CKE。若某段入队失败，Host 通知已尝试启动的段退出，并对每条流最多等待 5 秒。此时不要启动 AIV，释放本次注册的资源后重新注册。各 rank 仍需协调启动结果。

#### 根、缓冲区与提交顺序

- 本示例中每个 rank 负责不同分片。未标注的组以本 rank 为根，组的 `rootIdx` 必须等于本 rank。若所有 rank 广播同一分片，请在所有 rank 上使用相同的 `rootIdx` 并显式写出根，例如 `auto e = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(out), in);`。仅把 `rootIdx` 设为 0 会导致非根 rank 拒绝提交，根 rank 可能一直等不到对端。请在启动前核对各 rank 的配置。
- 通用路径的 GM 视图之后，每个 `ScratchLike` 按声明顺序占一个固定槽。假设视图依次为 `in, mid, out`，临时值依次为 `a, b`，只有 `a` 走 MS，则绑定 `[in, mid, out, {}, b]`。`UsesMsHandoff()` 只表示至少一条边走 MS。若不能确认各槽的用途，可为所有临时值绑定足够的 GM 空间。紧凑的两阶段示例使用独立的 `CcuLaunchArgs`。
- 迁移旧调用时，去掉 `submitterBlockId` 并一起重编 Host 和 Device。同一 context 的提交必须串行。上一项集合通信完成后，下一项可由不同 AIV block 提交。

### 环境变量说明

| 环境变量 | 用途 | 默认行为 |
| --- | --- | --- |
| `ASCEND_CANN_PATH` | CANN `set_env.sh` 路径 | 自动查找 `ASCEND_HOME_PATH/set_env.sh` 或最新 `/usr/local/Ascend/cann-*/set_env.sh` |
| `MPI_HOME` | MPICH 安装根目录（未加入 `PATH` 时设置） | 自动在 `PATH` 中查找 `mpirun.mpich` 或 `mpirun` |
| `GEMM_AR_DIR` | 包含 `input/` 测试数据的用例目录 | 默认使用本示例源码目录 |
| `HCCL_OP_EXPANSION_MODE` | HCCL 通信扩展模式 | `run.sh` 默认设为 `CCU_MS` |
| `HCCL_PTO_GATE_DIE_ID` | 指定绑定的 CCU Gate Die ID | 按硬件拓扑按需指定（如 `1`） |
| `PTO_CCU_GEMM_AR_USE_XN` | 设为 `1` 时改用 8 个映射 `XN` 寄存器向 CCU 传参 | 默认未开启（使用 GM 参数行发布） |
| `PTO_CCU_FUSION_FORCE_GM` | 设为 `1` 时禁用 MS Handoff，强制中间 `ScratchLike` 走 GM | 默认未开启（优先使用 MS Handoff，须全 rank 一致设置） |
| `PTO_CCU_GEMM_AR_PRINT_SAMPLES` | 设为任意非空值时打印每一轮采样的详细耗时 | 默认仅打印 `[BENCH_SUMMARY]` 汇总均值 |

## 常见问题

| 现象 | 原因与排查建议 |
| --- | --- |
| `RegisterCcu` 失败或报 `failed to plan kernel ... on die` | 所选多卡之间的通信通道未能汇聚绑定到同一个 CCU die，或请求的 MS/XN/CKE 资源不足。检查设备拓扑、`HCCL_OP_EXPANSION_MODE=CCU_MS` 及 `HCCL_PTO_GATE_DIE_ID` |
| `missing .../input/M5416_K6144_N1408_R<N>_A.bin` | MPI rank 数与已生成的测试文件不匹配。去掉 `--run-only` 让 `run.sh` 自动生成，或手动执行 `python3 gen_data.py --ranks <N>` |
| AIV 触发 `trap()`（`!event.valid()`） | 提交参数未通过设备端校验：检查上层是否已串行化同一 Context 的提交、上一笔请求是否已 `TWAIT` 完成、`workItemCount` 是否与实际提交次数完全一致、各 rank 相对偏移是否对齐且 `MemToken` 覆盖完整范围 |
| 二次运行挂死或计数错乱 | 重新 `LaunchCcu` 前未调用 `mission.Synchronize()` 排空上一轮 Mission，或在全部 rank 均开启/关闭 `PTO_CCU_FUSION_FORCE_GM` 上不一致 |

## 附录：显式 `__ccu__` 编程模型通用扩展说明

除本示例展示的两阶段 `TREDUCE + TBROADCAST` 外，显式 CCU 提取工具链还支持更广泛的算子编写方式：

1. **集合通信直线链**：
   - 支持由 `TREDUCE`、`TBROADCAST`、`TGATHER`、`TSCATTER` 组合的直线链；每个阶段绑定独立的 `ccu::GetContext()` 并消费上一阶段返回的事件。阶段数受同一阶段掩码和资源预算约束。
   - 函数参数为连续 FP16 GM 的 `ParallelGroup` 视图（各分片字节数相同）：直接传 `group` 表示以本 rank 作为 root；写 `ccu::WithRoot<0>(group)` 可指定固定 root（如 rank 0）。`TGATHER` 的输出与 `TSCATTER` 的输入按 rank 索引排布在 root 上。
   - 对于通用多视图计划，`LaunchArgs::buffers` 按函数参数声明顺序绑定各视图的各 rank 基址与容量，随后按声明顺序为每个 `ScratchLike` 保留一个槽位。仅走 MS 的槽位可以留空，后续 GM 槽位的索引保持不变。
2. **点对点（P2P）与信号操作混合**：
   - 显式 `__ccu__` 直线链也可包含同步/异步 Put/Get、`TPUT_ASYNC_NOTIFY`、`TNOTIFY`、`TWAIT` 和 `TTEST`（AIV 同样一次提交整条链）。
   - 通过 `LaunchArgs::peerWindows` 绑定整个通信域窗口，实际目标 `peer` 在 AIV 调用时传入。信号支持 `Set`、`EQ`、`NE`，`TTEST` 可作为末尾阶段返回布尔结果。阻塞式信号等待应排在最后一个集合通信阶段之后，且写信号一方须能独立推进。AIV 也可以另外绑定独立的 P2P context 直接提交点对点操作。
3. **单目标内定义多个 `__ccu__` 入口**：
   - 新增自定义 CCU kernel 时，将含 `__ccu__` 定义的 `<name>.cpp` 与调用它的 `<name>_aiv.cpp` 列入同一个 A5 kernel CMake 目标（若目标内仅有一份 CCU 源码和一份 AIV 源码，AIV 文件名可任意命名）。
   - 构建规则会生成 `<name>.hpp`，并按 `__ccu__` 函数的**定义顺序**在 AIV kernel ABI 中依次注入上下文参数。Host 侧须按相同顺序注册并 Launch 各入口；同时 Launch 的多个入口需要各自独立的 CCU 实例、流、触发 CKE、完成计数与通道通知槽（资源不足时 `RegisterCcu` 返回空值）。每次 Launch 必须精确提交其 `workItemCount` 声明的工作项数量。
