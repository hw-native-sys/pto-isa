# TGET_ASYNC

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

![TGET_ASYNC 异步远程读（异步流水族）](../../../figures/isa/comm_async_pipeline.svg)

图中 GET 箭头表示 `TGET_ASYNC` 从远端 GM 读取数据到本地 GM。

## 简介

`TGET_ASYNC` 是异步远程读原语。它启动一次从远端GM到本地GM的传输，并立即返回 `AsyncEvent`。

数据流：

`srcGlobalData（远端 GM）` → DMA引擎 → `dstGlobalData（本地 GM）`

## 数学语义

对于 `N` 个元素的连续传输，`TGET_ASYNC` 将远端源区间逐元素映射到本地目的区间：

$$ \mathrm{dst}^{\mathrm{local}}[i] = \mathrm{src}^{\mathrm{remote}}[i], \quad i \in [0, N) $$

其中 `N` 为源 Tensor 的元素个数。源和目的 Tensor 均须为扁平连续的逻辑一维 Tensor，目的 Tensor 至少能容纳 `N` 个元素。

传输成功完成后，上述映射成立。对于异步传输，须使用发起传输的 session 和覆盖该传输的事件，仅当 `event.Wait(session)` 或 `event.Test(session)` 返回 `true` 时才确认完成。批量提交时，应使用实际提交该批次的调用返回的事件。

- **SDMA**：非空读取完成也意味着同一 session 中此前提交的 SDMA 操作均已完成。
- **URMA**：使用非共享 jetty 时，须按 peer 分别等待。非空 URMA `NoCqe` 事件不支持 `Wait`/`Test`，须等待后续覆盖该操作的 `Final` 事件。
- **RDMA**：须分别等待每个 peer/QP 队列的最后一个事件。

## 模板参数

- `engine`：
    - `DmaEngine::SDMA`（默认）
    - `DmaEngine::URMA`（Ascend 950PR/Ascend 950DT，仅NPU_ARCH 3510）
    - `DmaEngine::RDMA`：当前在 A2/A3 上支持板载 RoCE，在 Ascend950 上支持通过 UB 总线互联的 HNS1825 网卡。

> **注意（布局约束）**
> Tensor 传输要求源和目的均采用扁平、连续的逻辑一维布局。

## C++内建接口

声明于 `include/pto/comm/pto_comm_inst.hpp`：

### 连续 Tensor 重载

```cpp
// 全架构可用。URMA/RDMA 使用 session 中绑定的源rank。
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TGET_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, WaitEvents &... events);

// peer 指定 RDMA/URMA 的源 rank；SDMA 忽略该参数。
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TGET_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, uint32_t peer,
                               WaitEvents &... events);
```

`AsyncSession` 是引擎无关的会话对象。使用 `BuildAsyncSession<engine>()` 构建一次后，传递给所有异步调用和事件等待。模板参数 `engine` 在编译期选择DMA后端。

`events` 为可空的变参列表，每个事件需提供无参 `Wait()`，指令在发起传输前依次等待。`AsyncEvent` 使用 `Wait(session)`，不能作为 `events` 传入。

### CCU

```cpp
template <CollEngine Engine, typename Dst, typename Src, typename... Events>
PTO_INST CcuEvent TGET_ASYNC(Dst& dst, Src& src, CcuExecContext& ctx, uint32_t peer, Events&... events);
```

A5 上用 `TGET_ASYNC<CollEngine::CCU>` 将 `peer` 的 `src` 读到本卡 `dst`。见 [CCU 传输要求](TPUT_ASYNC.md#ccu)。

## AsyncSession构建

使用 `include/pto/comm/async_common/async_event_impl.hpp` 中的 `BuildAsyncSession`，按引擎选择重载。构建失败返回 `false`，只有构建成功的Session才能用于后续调用。

### SDMA构建（默认）

```cpp
template <DmaEngine engine = DmaEngine::SDMA, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(ScratchTile &scratchTile,
                                    __gm__ uint8_t *workspace,
                                    AsyncSession &session,
                                    uint32_t syncId = 0,
                                    const sdma::SdmaBaseConfig &baseConfig = {sdma::kDefaultSdmaBlockBytes, 0, 1},
                                    uint32_t channelGroupIdx = sdma::kAutoChannelGroupIdx);
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `scratchTile` | — | 用于SDMA控制元数据的UB scratch tile（参见 [scratchTile的作用](#scratchtile的作用)）。|
| `workspace` | — | 由调用方分配并传给主机侧 `SdmaWorkspaceManager` 初始化的GM指针。|
| `session` | — | 输出的 `AsyncSession` 对象。|
| `syncId` | `0` | MTE3/MTE2管道同步事件ID（0-7）。若kernel在相同ID上使用了其他管道屏障，则需覆盖此值。|
| `baseConfig` | `{kDefaultSdmaBlockBytes, 0, 1}` | `{block_bytes, comm_block_offset, queue_num}`。适用于大多数单队列传输场景。|
| `channelGroupIdx` | `kAutoChannelGroupIdx` | SDMA通道组索引。默认内部使用 `get_block_idx() * get_subblockdim() + get_subblockid()` 映射到当前AI Core。多block、并发或自定义通道映射场景下需覆盖此值。|

### URMA构建（仅NPU_ARCH 3510）

> URMA（User-level RDMA Memory Access）是Ascend 950PR/Ascend 950DT（NPU_ARCH 3510）上的硬件加速RDMA传输引擎。
> URMA要求CANN Toolkit **>= 9.1.0**。

```cpp
#ifdef PTO_URMA_SUPPORTED
template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U);

// 绑定源rank，配合不带 peer 的指令重载使用。
template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    uint32_t destRankId,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U);
#endif
```

| 参数 | 说明 |
|---|---|
| `workspace` | 由调用方分配并传给主机侧 `UrmaWorkspaceManager` 初始化的GM指针。|
| `destRankId` | 此会话绑定的远端PE rank id。对于 `TGET_ASYNC`，这是数据来源的源rank。|
| `session` | 输出的 `AsyncSession` 对象。|
| `syncId` | 同步事件编号，范围为 0～7。使用 MTE3 时为 S ↔ MTE3 保留该编号。 |

构建时按当前AI Core划分该核可用的URMA队列。`workspace` 无效，或当前block数超出workspace配置的队列容量时，返回 `false`。

### RDMA构建（仅NPU_ARCH 2201和3510）

RDMA 面向跨机 RoCE 通信。当前在 A2/A3 上支持 AIV 直驱板载网卡；在 Ascend950 上支持 AIV 通过 UB 总线直驱 HNS1825 网卡。

```cpp
#ifdef PTO_RDMA_SUPPORTED
// 不绑定peer，配合带 peer 的指令重载使用，一个Session可访问多个远端rank。
template <DmaEngine engine, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(ScratchTile &scratchTile,
                                    __gm__ uint8_t *workspace,
                                    uint32_t myPe,
                                    AsyncSession &session,
                                    uint32_t syncId = 0,
                                    uint32_t qpIdx = 0);

// 绑定源rank，配合不带 peer 的指令重载使用。
template <DmaEngine engine, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(ScratchTile &scratchTile,
                                    __gm__ uint8_t *workspace,
                                    uint32_t destRankId,
                                    uint32_t myPe,
                                    AsyncSession &session,
                                    uint32_t syncId = 0,
                                    uint32_t qpIdx = 0);
#endif
```

| 参数 | 说明 |
|---|---|
| `scratchTile` | 用于 WQE/CQE 控制数据的 UB/Vec tile，至少 64 字节。|
| `workspace` | Host侧 RDMA 初始化流程返回的 GM 指针。|
| `destRankId` | 此会话绑定的远端rank。|
| `myPe` | 本地 rank id，用于选择已注册的本地内存区域。|
| `session` | 输出的 `AsyncSession` 对象。|
| `syncId` | MTE/Scalar 同步事件 ID，取值范围为 0-7。|
| `qpIdx` | 每个peer选用的QP编号，默认0，需小于Host配置的 [`qpNum`](TPUT_ASYNC.md#rdma构建仅npu_arch-2201和3510)。 |

访问多个远端rank时，推荐构建不绑定 peer 的Session，再通过显式 `peer` 参数选择源rank：

```cpp
comm::AsyncSession session;
if (comm::BuildAsyncSession<comm::DmaEngine::RDMA>(scratchTile, rdmaWorkspace, myPe, session, syncId)) {
    auto event = comm::TGET_ASYNC<comm::DmaEngine::RDMA>(dstG, srcG, session, peer);
    (void)event.Wait(session);
}
```

## 约束

连续 Tensor 重载：

- `GlobalSrcData::RawDType == GlobalDstData::RawDType`
- `GlobalSrcData::layout == GlobalDstData::layout`
- 源、目的tensor均须为**扁平连续的逻辑一维**，且目的容量不小于源元素数

通用约束：

- SDMA workspace必须是由调用方分配并传给主机侧 `SdmaWorkspaceManager` 初始化的有效GM指针
- URMA workspace必须是由调用方分配并传给主机侧 `UrmaWorkspaceManager` 初始化的有效GM指针
- URMA 读取的源区间必须位于对端已注册的 MR 内，目的区间可使用本地 MR 外的可写设备 GM
- Session和workspace的生命周期必须覆盖相关Event的完成阶段
- URMA仅在NPU_ARCH 3510（Ascend 950PR/Ascend 950DT）上可用
- URMA要求CANN Toolkit **>= 9.1.0**
- 传给 `UrmaWorkspaceManager::Init()` 的对称数据缓冲区必须由大页内存支撑（使用 `ACL_MEM_MALLOC_HUGE_ONLY` 分配）。底层MR注册要求大页背景；`ACL_MEM_MALLOC_HUGE_FIRST` 在小尺寸分配时可能静默回退到4KB小页，导致注册失败
- RDMA源、目的tensor必须是扁平连续的逻辑一维，且本地和远端完整传输范围必须位于Host初始化阶段注册的内存区域内
- URMA 连续传输使用 `IMMEDIATE` 时，若任一选中 jetty 所需的 SQ 或 CQ 槽位超过该队列总容量，提交返回失败事件。
- 单次RDMA传输不能超过 `0x7fffffff` 字节

违反上述tensor约束时由 `PTO_ASSERT` 拦截。

## scratchTile的作用

URMA 可选用至少 64 字节的 UB/Vec tile 暂存 WQE，再由 MTE3 搬入 SQ。构建重载见 [TPUT_ASYNC](TPUT_ASYNC.md)。

`scratchTile` 不承载传输数据，仅作为SDMA控制元数据和完成标志轮询，以及RDMA WQE/CQE控制数据的临时UB工作区。payload始终沿远端GM → DMA引擎 → 本地GM路径传输。

类型要求：必须是UB/Vec位置的 `pto::Tile`（`ScratchTile::Loc == TileType::Vec`）。SDMA至少8字节，RDMA至少64字节，推荐 `Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>`（256Byte）。

## 批量提交

SDMA 和 RDMA 的 `TGET_ASYNC` 不加入 `AsyncSubmitMode` 批次。URMA `TGET_ASYNC` 与 Gather PUT 的批量提交规则相同，参见 [TPUT_ASYNC 批量提交](TPUT_ASYNC.md#批量提交)。
`Final` 也遵循 `submitMode`，`Wait`/`Test` 不会提交暂存批次。

URMA `TGET_ASYNC` 会先提交占用同一组 jetty 的连续 Tensor PUT 批次。非共享模式下只提交当前 peer 的批次。共享模式下按该 PUT 批次原先的目标 peer 提交。

## 完成语义（Quiet语义）

连续 Tensor 重载：

- **SDMA**：每次非空 `TGET_ASYNC` 都会提交数据传输SQE和用于标记本次操作完成的flag SQE。对其返回的Event调用`Wait`或`Test`时，通过轮询对应flag判断该次`TGET_ASYNC`是否完成；完成后也能保证同一Session中此前提交的所有SDMA操作均已完成。
- **URMA**：完成通知由 `session.cfg.urma.cqePolicy` 控制，默认 `OneCqe`，语义同 [Gather PUT 完成策略](TPUT_ASYNC.md#urma-gather完成策略)。已发布的 `OneCqe` Event 覆盖该 peer 在本次调用时已提交的读取。
- **RDMA**：`TGET_ASYNC` 向 `peer` 选择的队列提交RDMA READ WQE；不同peer/queue分别跟踪完成状态。

URMA 批量读取时，等待提交调用返回的 Event。带负载的 `NoCqe` Event 的 `Wait`/`Test` 返回 `false`，须由后续 `Final` 确认。零长度 Tensor（形状 `(1,1,1,1,0)`，步长 `(0,0,0,0,1)`）可配合 `DEFER_AND_SUBMIT + Final` 显式提交。

`event.Wait(session)` 等待该 Event 覆盖的操作完成。非共享 URMA 涉及不同 peer 时，分别等待各 peer 的 Event。RDMA 涉及不同 peer 或 QP 时，使用发起操作的 Session 分别等待各队列的最后一个 Event。

## SDMA并发与Session所有权

- 同一个Session不能被多个执行流并发使用。
- 共用同一Channel Group的操作必须共享同一个Session。
- 并发Kernel或Kernel内多个独立Session必须使用隔离的Channel Group。
- 重新构建Session或复用Channel Group前，必须先完成此前所有Event。

## 示例

### 单次传输

```cpp
#include <pto/comm/pto_comm_inst.hpp>
#include <pto/common/pto_tile.hpp>

using namespace pto;

template <typename T>
__global__ AICORE void SimpleGet(__gm__ T *localDst, __gm__ T *remoteSrc,
                                 __gm__ uint8_t *sdmaWorkspace)
{
    using ShapeDyn  = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT        = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
    using ScratchTile = Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);
    GT dstG(localDst,  shape, stride);
    GT srcG(remoteSrc, shape, stride);

    ScratchTile scratchTile;
    TASSIGN(scratchTile, 0x0);

    comm::AsyncSession session;
    if (!comm::BuildAsyncSession<comm::DmaEngine::SDMA>(scratchTile, sdmaWorkspace, session)) {
        return;
    }

    auto event = comm::TGET_ASYNC<comm::DmaEngine::SDMA>(dstG, srcG, session);
    (void)event.Wait(session);
}
```

### 连续多次传输（Quiet语义）

```cpp
template <typename T>
__global__ AICORE void BatchGet(__gm__ T *localDstBase, __gm__ T *remoteSrcBase,
                                __gm__ uint8_t *sdmaWorkspace, int nranks)
{
    using ShapeDyn  = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT        = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
    using ScratchTile = Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);

    ScratchTile scratchTile;
    TASSIGN(scratchTile, 0x0);

    comm::AsyncSession session;
    if (!comm::BuildAsyncSession(scratchTile, sdmaWorkspace, session)) {
        return;
    }

    comm::AsyncEvent lastEvent;
    for (int rank = 0; rank < nranks; ++rank) {
        GT dstG(localDstBase + rank * 1024, shape, stride);
        GT srcG(remoteSrcBase + rank * 1024, shape, stride);
        lastEvent = comm::TGET_ASYNC(dstG, srcG, session);
    }
    (void)lastEvent.Wait(session);  // 一次 Wait 等待所有 pending 操作
}
```

### URMA示例（NPU_ARCH 3510）

```cpp
#include <pto/comm/pto_comm_inst.hpp>
#include <pto/common/pto_tile.hpp>

using namespace pto;

template <typename T>
__global__ AICORE void SimpleGetUrma(__gm__ T *localDst, __gm__ T *remoteSrc,
                                     __gm__ uint8_t *urmaWorkspace, uint32_t srcRankId)
{
    using ShapeDyn = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);
    GT dstG(localDst, shape, stride);
    GT srcG(remoteSrc, shape, stride);

    comm::AsyncSession session;
    if (!comm::BuildAsyncSession<comm::DmaEngine::URMA>(urmaWorkspace, srcRankId, session)) {
        return;
    }

    auto event = comm::TGET_ASYNC<comm::DmaEngine::URMA>(dstG, srcG, session);
    (void)event.Wait(session);
}
```
