# TPUT_ASYNC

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

![TPUT_ASYNC 异步远程写（异步流水族）](../../../figures/isa/comm_async_pipeline.svg)

图中 PUT 箭头表示 `TPUT_ASYNC` 将本地 GM 的数据写入远端 GM。

## 简介

`TPUT_ASYNC` 是远程写原语。它发起一次从本地GM到远端GM的传输，并返回 `AsyncEvent` 用于后续等待。

数据流：

`srcGlobalData（本地 GM）` → DMA引擎 → `dstGlobalData（远端 GM）`

## 数学语义

对于 `N` 个元素的连续传输，`TPUT_ASYNC` 将本地源区间逐元素映射到远端目的区间：

$$ \mathrm{dst}^{\mathrm{remote}}[i] = \mathrm{src}^{\mathrm{local}}[i], \quad i \in [0, N) $$

其中 `N` 为源 Tensor 的元素个数。源和目的 Tensor 均须为扁平连续的逻辑一维 Tensor，目的 Tensor 至少能容纳 `N` 个元素。

传输成功完成后，上述映射成立。对于异步传输，须使用发起传输的 session 和覆盖该传输的事件，仅当 `event.Wait(session)` 或 `event.Test(session)` 返回 `true` 时才确认完成。批量提交时，应使用实际提交该批次的调用返回的事件。

- **SDMA**：在 A2/A3 上，非空 SDMA 写入完成也意味着同一 session 中此前提交的 SDMA 操作均已完成。在 Ascend 950 上，SDMA PUT 同步完成，返回的已完成事件不会等待此前的异步读取。
- **URMA**：使用非共享 jetty 时，须按 peer 分别等待。非空 URMA `NoCqe` 事件不支持 `Wait`/`Test`，须等待后续覆盖该操作的 `Final` 事件。
- **RDMA**：须分别等待每个 peer/QP 队列的最后一个事件。

## 模板参数

- `engine`：
    - `DmaEngine::SDMA`（默认）。A2/A3为异步传输；Ascend 950为同步实现，参见 [A5上的SDMA路径](#a5上的sdma路径)
    - `DmaEngine::URMA`（Ascend 950PR/Ascend 950DT，仅NPU_ARCH 3510）
    - `DmaEngine::RDMA`：当前在 A2/A3 上支持板载 RoCE，在 Ascend950 上支持通过 UB 总线互联的 HNS1825 网卡。

> **注意（布局约束）**
> 连续 Tensor 重载目前都**仅支持扁平连续的逻辑一维 tensor**，不支持非一维或非连续布局。URMA Gather 重载的远端仍是一段连续地址，本地源可以是多段。

## C++内建接口

声明于 `include/pto/comm/pto_comm_inst.hpp`：

### 连续Tensor重载

```cpp
// 全架构可用。URMA/RDMA 使用 session 中绑定的目标rank。
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TPUT_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, WaitEvents &... events);

// peer 指定 RDMA/URMA 的目标 rank；SDMA 忽略该参数。
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TPUT_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, uint32_t peer,
                               WaitEvents &... events);
```

### URMA Gather重载

```cpp
template <DmaEngine engine = DmaEngine::URMA, typename... WaitEvents>
PTO_INST AsyncEvent TPUT_ASYNC(
    __gm__ uint8_t *dst,
    __gm__ const GatherSegment *segs,
    uint32_t segCount,
    const AsyncSession &session,
    uint32_t peer,
    WaitEvents &... events);
```

该重载将多个非连续本地GM段聚合后写入一个远端连续区间，仅支持 `DmaEngine::URMA`。参数校验或资源预留失败时返回失败 Event，其 `Wait`/`Test` 返回 `false`。须以 `Wait`/`Test` 的返回值判断结果，不能用 `event.valid()`：失败 Event 与空调用的 `valid()` 均为 `false`；含负载的 `NoCqe` Event 的 `valid()` 为 `true`，但其 `Wait`/`Test` 恒返回 `false`，须由后续 `Final` 调用确认。

`AsyncSession` 是引擎无关的会话对象。使用 `BuildAsyncSession<engine>()` 构建一次后，传递给所有异步调用和事件等待。模板参数 `engine` 在编译期选择DMA后端。

`events` 为可空的变参列表，每个事件需提供无参 `Wait()`，指令在发起传输前依次等待。`AsyncEvent` 使用 `Wait(session)`，不能作为 `events` 传入。

### CCU

```cpp
template <CollEngine Engine, typename Dst, typename Src, typename... Events>
PTO_INST CcuEvent TPUT_ASYNC(Dst& dst, Src& src, CcuExecContext& ctx, uint32_t peer, Events&... events);
```

A5 上用 `TPUT_ASYNC<CollEngine::CCU>` 将本卡 `src` 写到 `peer` 的 `dst`。使用同类型的连续 ND GM 视图，地址和长度按 8 字节对齐。`dst` 须能容纳 `src`，两端缓冲区须保持有效直到完成。

将 `mission.Context()` 传给一个 AIV 提交者。本 rank 的对端通道须归属同一个 CCU die。每轮用 `FinishCcu(ctx)` 收尾，复用完成记录前调用 `mission.Synchronize(timeoutMs)`。Host 用法见 [P2P 用例](../../../../tests/npu/a5/comm/st/testcase/tget_async_ccu/main.cc)。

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
| `scratchTile` | — | UB scratch tile，用途参见 [scratchTile的作用](#scratchtile的作用)。|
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
// 不绑定目标rank，配合带 peer 的指令重载和Gather重载使用。
template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U);

template <DmaEngine engine, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    ScratchTile &scratchTile,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U,
                                    bool gatherUseSimt = false);

// 绑定目标rank，配合不带 peer 的指令重载使用。
template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    uint32_t destRankId,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U);
#endif
```

| 参数 | 说明 |
|---|---|
| `scratchTile` | 可选的 UB/Vec tile，至少 64 字节，用于暂存 WQE。 |
| `workspace` | 由调用方分配并传给主机侧 `UrmaWorkspaceManager` 初始化的GM指针。|
| `destRankId` | 连续Tensor重载使用的远端PE rank id。|
| `session` | 输出的 `AsyncSession` 对象。|
| `syncId` | 同步事件编号，范围为 0～7。使用 MTE3 时为 S ↔ MTE3 保留该编号。启用 SIMT 时还需为 S ↔ V 保留该编号。 |
| `gatherUseSimt` | 仅对 Gather 启用 SIMT，默认关闭。 |

不带 `peer` 的连续 Tensor 重载使用带 `destRankId` 的构建接口。带 `peer` 的连续 Tensor 和 Gather 重载可使用不绑定 rank 的构建接口。

不传 `scratchTile` 时，URMA 以标量直写 SQ 并执行 `dcci`。传入后，可用 MTE3 将暂存的 WQE 搬入 SQ。显式启用 SIMT 时，如果当前编译环境不支持 SIMT 或 tile 小于 `sizeof(urma::UrmaGatherSimtScratch)`，构建返回 `false`。

构建时按当前AI Core划分该核可用的URMA队列。`workspace` 无效，或当前block数超出workspace配置的队列容量时，返回 `false`。

### RDMA构建（仅NPU_ARCH 2201和3510）

RDMA 面向跨机 RoCE 通信。当前在 A2/A3 上支持 AIV 直驱板载网卡；在 Ascend950 上支持 AIV 通过 UB 总线直驱 HNS1825 网卡。

[A2/A3 板载 RoCE 示例](../../../../tests/npu/a2a3/comm/st/testcase/tput_async_rdma/README.md) · [Ascend950 HNS1825 示例](../../../../tests/npu/a5/comm/st/testcase/tput_async_rdma/README.md)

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

// 绑定目标rank，配合不带 peer 的指令重载使用。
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
| `qpIdx` | 每个peer选用的QP编号，默认0，需小于Host配置的 `qpNum`。 |

Host通过 `RdmaTransportConfig::qpNum` 设置每个peer的QP数（默认1，各rank须一致）；直接使用后端管理器时设置
`rdma::WorkspaceConfig::qpNum`。不同QP独立完成，需分别等待其Event。

访问多个远端rank时，推荐构建不绑定 peer 的Session，再通过显式 `peer` 参数选择目标：

```cpp
comm::AsyncSession session;
if (comm::BuildAsyncSession<comm::DmaEngine::RDMA>(scratchTile, rdmaWorkspace, myPe, session, syncId)) {
    auto event = comm::TPUT_ASYNC<comm::DmaEngine::RDMA>(dstG, srcG, session, peer);
    (void)event.Wait(session);
}
```

## URMA Gather描述符与数据映射

描述符类型定义如下：

```cpp
struct GatherSegment {
    __gm__ const uint8_t *addr;  // 本地GM段起始地址
    uint32_t length;             // 字节数
};
```

`segs` 按数组顺序拼进 `dst` 指向的远端连续区间：

```text
dst <- segs[0], segs[1], ..., segs[segCount - 1]
```

远端长度是各段 `length` 之和。目标 rank 只有调用参数里的那一个 `peer`。

## URMA Gather完成策略

提交时机由 `submitMode` 和 `batchSize` 控制，语义同 [批量提交](#批量提交)。完成通知的粒度另由 `session.cfg.urma.cqePolicy` 控制，默认 `OneCqe`。

| `UrmaCqePolicy` | 行为 |
|---|---|
| `OneCqe` | 为本次操作保留完整完成通知，返回的Event可 `Wait`/`Test`。默认值。|
| `Final` | 减少完成通知开销，返回的Event可 `Wait`/`Test`，并覆盖此前尚未确认的 `NoCqe` 操作。非共享模式按当前 peer，共享模式按当前 Session 的共享 jetty。|
| `NoCqe` | 不请求完成通知。含负载调用返回的Event不可 `Wait`/`Test`，必须由后续 `Final` 确认。|

## 约束

连续Tensor重载：

- `GlobalSrcData::RawDType == GlobalDstData::RawDType`
- `GlobalSrcData::layout == GlobalDstData::layout`
- 源、目的tensor均须为**扁平连续的逻辑一维**，且目的容量不小于源元素数

URMA Gather重载：

- `segCount` 非零时，`dst` 和 `segs` 必须非空，且 `segs` 位于 GM
- 每个源段的 `addr` 非空且 `length > 0`
- `peer` 必须小于 Host 配置的 rank 数量
- 使用同一组 jetty 的连续 Tensor PUT 和 Gather PUT 批次须分别提交
- 源段可使用本地 MR 外的可读设备 GM。远端区间 `[dst, dst + sum(length))` 必须位于该 `peer` 的已注册 MR 内，否则返回失败 Event
- 同一个Session不能被多个执行流并发使用，多AIV须各自构建Session
- 描述符数组必须在本次调用读取期间有效，源/目标数据必须存活到相关Event完成

通用约束：

- SDMA workspace必须是由调用方分配并传给主机侧 `SdmaWorkspaceManager` 初始化的有效GM指针
- URMA workspace必须是由调用方分配并传给主机侧 `UrmaWorkspaceManager` 初始化的有效GM指针
- Session和workspace的生命周期必须覆盖相关Event的完成阶段
- URMA仅在NPU_ARCH 3510（Ascend 950PR/Ascend 950DT）上可用
- URMA要求CANN Toolkit **>= 9.1.0**
- 传给 `UrmaWorkspaceManager::Init()` 的对称数据缓冲区必须由大页内存支撑（使用 `ACL_MEM_MALLOC_HUGE_ONLY` 分配）。底层MR注册要求大页背景；`ACL_MEM_MALLOC_HUGE_FIRST` 在小尺寸分配时可能静默回退到4KB小页，导致注册失败
- RDMA源、目的tensor必须是扁平连续的逻辑一维，且本地和远端完整传输范围必须位于Host初始化阶段注册的内存区域内
- URMA 连续传输使用 `IMMEDIATE` 时，若任一选中 jetty 所需的 SQ 或 CQ 槽位超过该队列总容量，提交返回失败事件。
- 单次RDMA传输不能超过 `0x7fffffff` 字节

违反上述tensor约束时由 `PTO_ASSERT` 拦截。

## A5上的SDMA路径

Ascend 950上，`TPUT_ASYNC<DmaEngine::SDMA>` 是保持接口兼容的同步实现：payload经UB分块搬运，调用返回时传输已完成，返回已完成状态的Event，`Wait` 和 `Test` 立即返回 `true`。该路径不支持 [批量提交](#批量提交)。

同平台的 `TGET_ASYNC<DmaEngine::SDMA>` 仍为异步传输。

## scratchTile的作用

| 场景 | 用途 | 最小可用字节 |
|---|---|---|
| A2/A3 SDMA | SDMA控制元数据与完成标志轮询，不承载payload | 8 |
| Ascend 950 SDMA | payload分块暂存，tile大小即分块粒度 | 8 |
| RDMA | WQE/CQE控制数据，不承载payload | 64 |
| URMA | 可选的 MTE3 暂存区 | 64 |

类型要求：必须是UB/Vec位置的 `pto::Tile`（`ScratchTile::Loc == TileType::Vec`）。

推荐 `Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>`（256Byte）。Ascend 950 SDMA路径下传输大块payload时，应按典型payload尺寸放大该tile以减少分块次数。

## 批量提交

`AsyncSession::submitMode` 和 `AsyncSession::batchSize` 控制 `TPUT_ASYNC` 立即提交还是暂存后成批提交。两者在 `BuildAsyncSession` 成功后直接赋值，指令签名不变。默认 `IMMEDIATE` + `UINT32_MAX`，即逐条立即提交。

| `AsyncSubmitMode` | 含义 |
|---|---|
| `IMMEDIATE` | 立即提交本次传输。支持批量的路径按对应队列范围提交暂存项。|
| `DEFER` | 暂存本次传输，暂存数达到 `batchSize` 时自动提交。|
| `DEFER_AND_SUBMIT` | 暂存本次传输并立即提交整个批次。|

- 仅A2/A3的 `TPUT_ASYNC<SDMA>` 和Ascend 950的 `TPUT_ASYNC<URMA>` 支持批量；其余路径忽略 `submitMode`。
- `batchSize` 为0表示禁用批量，此时使用非 `IMMEDIATE` 模式将返回失败Event。
- URMA 连续 Tensor PUT 的同一批次只允许一个 `peer`。A2/A3 SDMA 和 URMA 连续 Tensor PUT 的 `IMMEDIATE` 会先提交对应的暂存批次。
- URMA Gather PUT 在非共享模式下按 peer 跨 jetty 累计并提交。共享模式按 jetty 累计，可暂存不同 peer 的操作。`DEFER_AND_SUBMIT` 提交当前 Session 中所有共享 jetty 的暂存操作。
- URMA 连续 `TGET_ASYNC` 支持自己的批量读取，也会先提交占用同一组 jetty 的连续 Tensor PUT。详见 [TGET_ASYNC 批量提交](TGET_ASYNC.md#批量提交)。`TPUT_ASYNC_NOTIFY` 也会先提交占用同一组 jetty 的连续 Tensor PUT。非共享模式下，其他 peer 的批次继续暂存。
- 应等待提交批次时返回的Event，`DEFER` 阶段返回的中间Event不代表批次已提交。

```cpp
comm::AsyncSession session;
if (!comm::BuildAsyncSession<comm::DmaEngine::SDMA>(scratchTile, sdmaWorkspace, session)) {
    return;
}
session.batchSize = 2U;

session.submitMode = comm::AsyncSubmitMode::DEFER;
(void)comm::TPUT_ASYNC(dst0, src0, session);          // 暂存

session.submitMode = comm::AsyncSubmitMode::DEFER_AND_SUBMIT;
auto event = comm::TPUT_ASYNC(dst1, src1, session);   // 暂存并提交整个批次
(void)event.Wait(session);
```

## 完成语义（Quiet语义）

- **SDMA（A2/A3）**：`Wait` 和 `Test` 通过完成标志判断已提交的写入是否完成。非空写入完成也意味着同一 session 中此前提交的 SDMA 操作均已完成。
- **SDMA（Ascend 950）**：写入在调用返回前已完成，参见 [A5上的SDMA路径](#a5上的sdma路径)。
- **URMA连续Tensor重载**：提交时机由 `submitMode` 控制，`Wait` 等待 Event 覆盖的该 peer 的写入。
- **URMA Gather重载**：提交时机由 `submitMode` 控制，完成语义由 `cqePolicy` 控制。`OneCqe`和`Final`返回的Event可等待；含负载的`NoCqe` Event不可等待，必须由后续`Final`完成确认。
- **RDMA**：`TPUT_ASYNC` 向 `peer` 选择的队列提交RDMA WRITE WQE；不同peer/queue分别跟踪完成状态。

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
__global__ AICORE void SimplePut(__gm__ T *remoteDst, __gm__ T *localSrc,
                                 __gm__ uint8_t *sdmaWorkspace)
{
    using ShapeDyn  = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT        = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
    using ScratchTile = Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);
    GT dstG(remoteDst, shape, stride);
    GT srcG(localSrc,  shape, stride);

    ScratchTile scratchTile;
    TASSIGN(scratchTile, 0x0);

    comm::AsyncSession session;
    if (!comm::BuildAsyncSession<comm::DmaEngine::SDMA>(scratchTile, sdmaWorkspace, session)) {
        return;
    }

    auto event = comm::TPUT_ASYNC<comm::DmaEngine::SDMA>(dstG, srcG, session);
    (void)event.Wait(session);
}
```

### 连续多次传输（Quiet语义）

```cpp
template <typename T>
__global__ AICORE void BatchPut(__gm__ T *remoteDstBase, __gm__ T *localSrc,
                                __gm__ uint8_t *sdmaWorkspace, int nranks)
{
    using ShapeDyn  = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT        = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
    using ScratchTile = Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);
    GT srcG(localSrc, shape, stride);

    ScratchTile scratchTile;
    TASSIGN(scratchTile, 0x0);

    comm::AsyncSession session;
    if (!comm::BuildAsyncSession(scratchTile, sdmaWorkspace, session)) {
        return;
    }

    comm::AsyncEvent lastEvent;
    for (int rank = 0; rank < nranks; ++rank) {
        GT dstG(remoteDstBase + rank * 1024, shape, stride);
        lastEvent = comm::TPUT_ASYNC(dstG, srcG, session);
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
__global__ AICORE void SimplePutUrma(__gm__ T *remoteDst, __gm__ T *localSrc,
                                     __gm__ uint8_t *urmaWorkspace, uint32_t destRankId)
{
    using ShapeDyn = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);
    GT dstG(remoteDst, shape, stride);
    GT srcG(localSrc, shape, stride);

    comm::AsyncSession session;
    if (!comm::BuildAsyncSession<comm::DmaEngine::URMA>(urmaWorkspace, destRankId, session)) {
        return;
    }

    auto event = comm::TPUT_ASYNC<comm::DmaEngine::URMA>(dstG, srcG, session);
    (void)event.Wait(session);
}
```

### URMA Gather示例（NPU_ARCH 3510）

下面的示例把四段本地 GM 按顺序拼进同一个远端连续地址。目标 rank 由 `peer` 指定：

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

__global__ AICORE void GatherPutUrma(
    __gm__ uint8_t *remote,
    __gm__ const uint8_t *local0, __gm__ const uint8_t *local1,
    __gm__ const uint8_t *local2, __gm__ const uint8_t *local3,
    __gm__ comm::GatherSegment *segs,
    __gm__ uint8_t *urmaWorkspace, uint32_t peer)
{
    segs[0] = {local0, 4096};
    segs[1] = {local1, 1024};
    segs[2] = {local2, 2048};
    segs[3] = {local3, 3072};
    comm::urma::DcciCachelines(
        reinterpret_cast<__gm__ uint8_t *>(segs), 4 * sizeof(comm::GatherSegment));
    dsb(DSB_DDR);

    using ScratchTile =
        Tile<TileType::Vec, uint8_t, 1, sizeof(comm::urma::UrmaGatherSimtScratch)>;
    ScratchTile scratchTile;
    TASSIGN(scratchTile, 0x0);
    comm::AsyncSession session;
    if (!comm::BuildAsyncSession<comm::DmaEngine::URMA>(urmaWorkspace, scratchTile, session)) {
        return;
    }
    session.cfg.urma.cqePolicy = comm::urma::UrmaCqePolicy::Final;

    auto event = comm::TPUT_ASYNC<comm::DmaEngine::URMA>(remote, segs, 4, session, peer);
    (void)event.Wait(session);
}
```

完成后，`remote` 依次包含 `local0`、`local1`、`local2` 和 `local3` 的内容。描述符写入后必须由提交该 Session 的执行流执行 cache clean 和 `dsb(DSB_DDR)`，保证 URMA 读取前描述符已对设备可见。

### URMA Gather延迟提交与NoCqe前缀

需要减少提交开销时，可以先使用 `DEFER + NoCqe` 暂存多个调用，最后用一个无负载 `Final` 调用发布并等待整个前缀：

```cpp
session.submitMode = comm::AsyncSubmitMode::DEFER;
session.batchSize = 4;
session.cfg.urma.cqePolicy = comm::urma::UrmaCqePolicy::NoCqe;

auto noCqeEvent = comm::TPUT_ASYNC<comm::DmaEngine::URMA>(dst, segs, 4, session, peer);
// 含负载的NoCqe Event不可Wait/Test。

session.submitMode = comm::AsyncSubmitMode::DEFER_AND_SUBMIT;
session.cfg.urma.cqePolicy = comm::urma::UrmaCqePolicy::Final;
auto finalEvent = comm::TPUT_ASYNC<comm::DmaEngine::URMA>(
    nullptr, nullptr, 0, session, peer);
(void)finalEvent.Wait(session);
```

`batchSize = UINT32_MAX` 可避免按阈值自动提交，再用 `DEFER_AND_SUBMIT` 提交。队列空间不足时仍可能提前发布。
