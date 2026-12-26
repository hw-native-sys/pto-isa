# TBROADCAST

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

![TBROADCAST 一对多广播（集合通信族）](../../../figures/isa/comm_collective.svg)

TBROADCAST 对应上图集合通信族图中的广播象限：根 R0 发出相同数据，所有 rank 都接收到该数据。

## 简介

将当前NPU的数据广播到并行组中所有rank。调用方NPU为根节点，其数据将被复制到所有其他NPU。

只有根节点需要执行 `TBROADCAST`。非根节点只需确保在操作期间其目标缓冲区已分配且可写。在非根节点上调用 `TBROADCAST` 属于未定义行为。

**大Tile支持**：当GlobalTensor在行和/或列方向超出UB（统一缓冲区）Tile容量时，传输将通过二维滑动自动分块。

## 数学语义

操作完成后：

$$ \mathrm{dst}^{(k)}_{i,j} = \mathrm{src}^{(\text{root})}_{i,j} \quad \forall k \in [0, N) $$

其中 $N$ 为rank总数，`root` 为调用方NPU。

## 模板参数

- `engine`：
    - `CollEngine::AIV`（默认）
    - `CollEngine::CCU`（Ascend 950PR/Ascend 950DT 硬件，NPU_ARCH 3510；CPU_SIM 也支持）

## C++内建接口

声明于 `include/pto/comm/pto_comm_inst.hpp`：

```cpp
// 基础广播（单暂存 Tile）
template <CollEngine engine = CollEngine::AIV,
          typename ParallelGroupType, typename GlobalSrcData, typename TileData, typename... Args>
PTO_INST RecordEvent TBROADCAST(ParallelGroupType &parallelGroup, GlobalSrcData &srcGlobalData,
                                TileData &stagingTileData, Args&... args);

// 乒乓广播（使用两个暂存 Tile 实现双缓冲）
template <CollEngine engine = CollEngine::AIV,
          typename ParallelGroupType, typename GlobalSrcData, typename TileData, typename... Args>
PTO_INST RecordEvent TBROADCAST(ParallelGroupType &parallelGroup, GlobalSrcData &srcGlobalData,
                                TileData &pingTile, TileData &pongTile, Args&... args);
```

### CCU

```cpp
template <CollEngine Engine, typename Gm, typename... Events>
PTO_INST CcuEvent TBROADCAST(
    ParallelGroup<Gm>& output, ParallelGroup<Gm>& input, CcuExecContext& ctx, Events&... events);
```

A5 异步重载使用 `<CollEngine::CCU>` 和 `CcuExecContext`，Host 注册 `ccu::CcuBroadcastKernel<Root>`。带 Tile 的重载将 `CcuTriggerContext` 作为首个可变参数。见 [A5 CCU 用法](TREDUCE.md#a5-ccu)。

## 约束

- **CPU_SIM 引擎支持**：`CollEngine::CCU` 支持两种缓冲重载。`HostManaged` 模式下，根节点使用预填充的源缓冲区；`AivStored` 模式下，根节点先将暂存 Tile（或 ping Tile）写入 `srcGlobalData`，再执行广播。非根节点只需提供可写的目标缓冲区。详见 [CPU_SIM 指南](../../coding/cpu_sim.md)。

- **类型约束**：
    - `ParallelGroup::value_type::RawDType` 必须等于 `GlobalSrcData::RawDType`。
    - `TileData::DType` 必须等于 `GlobalSrcData::RawDType`。
- **内存约束**：
    - `srcGlobalData` 必须指向本地内存（当前NPU）。
    - `stagingTileData`（或 `pingTile` / `pongTile`）必须预先在UB中分配。
- **ParallelGroup约束**：
    - `parallelGroup.tensors[k]` 必须指向rank `k` 的目标缓冲区（从根节点视角看到的远端GM）。
    - `parallelGroup.GetRootIdx()` 标识调用方NPU为广播根节点。
    - 所有目标tensor假定具有相同的形状和步幅。
- **分块模式约束**（数据超出单个UB Tile时）：
    - 若 `TileData` 具有静态 `ValidRow`，则 `GetShape(DIM_3)` 必须能被 `ValidRow` 整除。如需支持不足一行的情况，请使用 `DYNAMIC` ValidRow的Tile。
    - 若 `TileData` 具有静态 `ValidCol`，则 `GetShape(DIM_4)` 必须能被 `ValidCol` 整除。如需支持不足一列的情况，请使用 `DYNAMIC` ValidCol的Tile。

## 示例

### 基础广播

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

template <typename T, int ROWS, int COLS, int TILE_ROWS, int TILE_COLS, int NRANKS>
void broadcast(__gm__ T* group_addrs[NRANKS], __gm__ T* my_data, int my_rank) {
    // Tile 维度可以与 tensor 维度不同。
    // 二维滑动分块路径会自动在行和列两个方向进行分块。
    using TileT = Tile<TileType::Vec, T, TILE_ROWS, TILE_COLS, BLayout::RowMajor, -1, -1>;
    using GTensor = GlobalTensor<T, Shape<1,1,1,ROWS,COLS>,
                                 BaseShape2D<T, ROWS, COLS, Layout::ND>, Layout::ND>;

    GTensor tensors[NRANKS];
    for (int i = 0; i < NRANKS; ++i) {
        tensors[i] = GTensor(group_addrs[i]);
    }

    comm::ParallelGroup<GTensor> group(tensors, NRANKS, my_rank);
    GTensor srcG(my_data);
    TileT stagingTile(TILE_ROWS, TILE_COLS);

    // 当前 NPU 将自身数据广播到所有其他 NPU
    comm::TBROADCAST(group, srcG, stagingTile);
}
```

### 乒乓广播（双缓冲）

使用两个UB Tile，将下一块的TLOAD与当前块的TSTORE重叠执行。

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

template <typename T, int ROWS, int COLS, int TILE_ROWS, int TILE_COLS, int NRANKS>
void broadcast_pingpong(__gm__ T* group_addrs[NRANKS], __gm__ T* my_data, int my_rank) {

    using TileT = Tile<TileType::Vec, T, TILE_ROWS, TILE_COLS, BLayout::RowMajor, -1, -1>;
    using GPerRank = GlobalTensor<T, Shape<1,1,1,ROWS,COLS>,
                                  BaseShape2D<T, ROWS, COLS, Layout::ND>, Layout::ND>;

    GPerRank tensors[NRANKS];
    for (int i = 0; i < NRANKS; ++i) {
        tensors[i] = GPerRank(group_addrs[i]);
    }

    comm::ParallelGroup<GPerRank> group(tensors, NRANKS, my_rank);
    GPerRank srcG(my_data);
    TileT pingTile(TILE_ROWS, TILE_COLS);
    TileT pongTile(TILE_ROWS, TILE_COLS);

    // 乒乓模式：将 TLOAD 与 TSTORE 重叠执行以提升吞吐量
    comm::TBROADCAST(group, srcG, pingTile, pongTile);
}
```
