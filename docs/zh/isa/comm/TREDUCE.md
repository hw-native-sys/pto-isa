# TREDUCE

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

![TREDUCE 多对根归约（集合通信族）](../../../figures/isa/comm_collective.svg)

TREDUCE 对应上图集合通信族图中的归约象限：所有 rank 发送到根 R0，由 R0 用算子（求和/求最大值/……）合并。

## 简介

Reduce操作：从多个远端NPU收集数据并在本地执行逐元素归约。

使用 `CollEngine::AIV` 时，只有根节点调用 `TREDUCE`；非根节点须确保源缓冲区已就绪，并在操作期间保持有效。

**大Tile支持**：当GlobalTensor在行和/或列方向超出UB Tile容量时，归约操作将通过二维滑动自动分块。

## 数学语义

对有效区域内每个元素 `(i, j)`：

$$\mathrm{dst}^{\mathrm{local}}_{i,j} = \bigoplus_{r=0}^{N-1} \mathrm{src}^{(r)}_{i,j}$$

其中 $N$ 为rank总数，$\oplus$ 为归约运算（求和、取最大值、取最小值等）。

## 模板参数

- `engine`：
    - `CollEngine::AIV`（默认）
    - `CollEngine::CCU`（Ascend 950PR/Ascend 950DT 硬件，NPU_ARCH 3510；CPU_SIM 也支持）

## C++内建接口

声明于 `include/pto/comm/pto_comm_inst.hpp`：

```cpp
// 基础 reduce（累加 Tile + 接收 Tile）
template <CollEngine engine = CollEngine::AIV,
          typename ParallelGroupType, typename GlobalDstData, typename TileData, typename... Args>
PTO_INST RecordEvent TREDUCE(ParallelGroupType &parallelGroup, GlobalDstData &dstGlobalData,
                              TileData &accTileData, TileData &recvTileData, ReduceOp op, Args&... args);

// 乒乓 reduce（累加 Tile + ping/pong Tile 实现双缓冲）
template <CollEngine engine = CollEngine::AIV,
          typename ParallelGroupType, typename GlobalDstData, typename TileData, typename... Args>
PTO_INST RecordEvent TREDUCE(ParallelGroupType &parallelGroup, GlobalDstData &dstGlobalData,
                              TileData &accTileData, TileData &pingTileData, TileData &pongTileData,
                              ReduceOp op, Args&... args);
```

### CCU

```cpp
template <CollEngine Engine, typename Gm, typename... Events>
PTO_INST CcuEvent TREDUCE(
    ParallelGroup<Gm>& input, ParallelGroup<Gm>& output, ReduceOp op, CcuExecContext& ctx, Events&... events);
```

A5 异步重载使用 `<CollEngine::CCU>` 和 `CcuExecContext`，Host 注册 `ccu::CcuReduceKernel<HCCL_REDUCE_SUM, Root>`。带 Tile 的重载将 `CcuTriggerContext` 作为首个可变参数。见 [A5 CCU 用法](#a5-ccu)。

## 约束

- **CPU_SIM 引擎支持**：使用 `CollEngine::CCU` 时，`HostManaged` 由调用方预填充输入，仅根节点调用；`AivStored` 由各 rank 各发布一次输入，最后发布的 rank 完成归约，将结果写入根节点的目标缓冲区。两种缓冲重载均适用；并行组和缓冲区的生命周期要求见 [CPU_SIM 指南](../../coding/cpu_sim.md)。

- **类型约束**：
    - `ParallelGroup::value_type::RawDType` 必须等于 `GlobalDstData::RawDType`。
    - `TileData::DType` 必须等于 `GlobalDstData::RawDType`。
- **内存约束**：
    - `dstGlobalData` 必须指向本地内存（当前NPU）。
    - `accTileData`、`recvTileData`（或 `accTileData`、`pingTileData`、`pongTileData`）必须为预先分配的UB Tile。
- **ParallelGroup约束**：
    - `parallelGroup.tensors[r]` 必须指向rank `r` 的源缓冲区（从根节点视角看到的远端GM）。
    - `parallelGroup.GetRootIdx()` 标识归约的根节点。
    - 所有源tensor假定具有相同的形状和步幅。
- **分块模式约束**（数据超出单个UB Tile时）：
    - 若 `TileData` 具有静态 `ValidRow`，则 `GetShape(DIM_3)` 必须能被 `ValidRow` 整除。如需支持不足一行的情况，请使用 `DYNAMIC` ValidRow的Tile。
    - 若 `TileData` 具有静态 `ValidCol`，则 `GetShape(DIM_4)` 必须能被 `ValidCol` 整除。如需支持不足一列的情况，请使用 `DYNAMIC` ValidCol的Tile。

## 示例

### A5 CCU

Host 启动后，把 `mission.Context()` 作为 `ctx` 传给 AIV。

```cpp
auto event = TREDUCE<CollEngine::CCU>(input, output, ReduceOp::Sum, ctx);
```

各 rank 按相同顺序调用，`workItemCount` 为每个 rank 的调用次数。Host 用法见 [A5 CCU 用例](../../../../tests/npu/a5/comm/st/testcase/treduce_ccu/)。

### 基础求和归约

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

template <typename T, int SIZE, int NRANKS>
void reduce_sum(__gm__ T* group_addrs[NRANKS], __gm__ T* result, int my_rank) {
    using TileT   = Tile<TileType::Vec, T, 1, SIZE>;
    using GTensor = GlobalTensor<T, Shape<1,1,1,1,SIZE>,
                                 BaseShape2D<T, 1, SIZE, Layout::ND>, Layout::ND>;

    GTensor tensors[NRANKS];
    for (int i = 0; i < NRANKS; ++i) tensors[i] = GTensor(group_addrs[i]);

    comm::ParallelGroup<GTensor> group(tensors, NRANKS, my_rank);
    GTensor dstG(result);
    TileT accTile, recvTile;
    comm::TREDUCE(group, dstG, accTile, recvTile, comm::ReduceOp::Sum);
}
```

### 最大值归约

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

template <typename T, int SIZE, int NRANKS>
void reduce_max(__gm__ T* group_addrs[NRANKS], __gm__ T* result, int my_rank) {
    using TileT   = Tile<TileType::Vec, T, 1, SIZE>;
    using GTensor = GlobalTensor<T, Shape<1,1,1,1,SIZE>,
                                 BaseShape2D<T, 1, SIZE, Layout::ND>, Layout::ND>;

    GTensor tensors[NRANKS];
    for (int i = 0; i < NRANKS; ++i) tensors[i] = GTensor(group_addrs[i]);

    comm::ParallelGroup<GTensor> group(tensors, NRANKS, my_rank);
    GTensor dstG(result);
    TileT accTile, recvTile;
    comm::TREDUCE(group, dstG, accTile, recvTile, comm::ReduceOp::Max);
}
```
