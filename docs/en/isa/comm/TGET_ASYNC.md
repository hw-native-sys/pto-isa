# TGET_ASYNC

## Product Support<a name="section73648168211"></a>

<!-- npu="950" id1 -->
- Ascend 950PR&950DT products: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 products: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 products: Supported
<!-- end id3 -->


## Tile Operation Diagram

![TGET_ASYNC asynchronous remote read in the async pipeline family](../../../figures/isa/comm_async_pipeline.svg)

The GET arrows show `TGET_ASYNC` reading from remote GM into local GM.

## Introduction

`TGET_ASYNC` is an asynchronous remote read primitive. It starts a transfer from remote GM to local GM and returns an `AsyncEvent` immediately.

Data flow:

`srcGlobalData (remote GM) -> DMA engine -> dstGlobalData (local GM)`

## Math Interpretation

For a contiguous transfer of `N` elements, `TGET_ASYNC` maps the remote source range onto the local destination range element-by-element:

$$ \mathrm{dst}^{\mathrm{local}}[i] = \mathrm{src}^{\mathrm{remote}}[i], \quad i \in [0, N) $$

Here `N` is the source element count. Both tensors must be flat and contiguous, and the destination must hold at least `N` elements.

The mapping holds on successful completion. For asynchronous transfers, use the issuing session and an event that covers the transfer: `event.Wait(session)` or `event.Test(session)` must return `true`. For a batch, use the event from the call that submits it.

- **SDMA**: Completion of a non-empty read also covers earlier SDMA operations submitted in the same session.
- **URMA**: With non-shared jetties, wait separately for each peer. A non-empty URMA `NoCqe` event cannot be waited on or tested; wait on a later `Final` that covers it.
- **RDMA**: Wait for the last event on each peer/QP pair.

## Template Parameter

- `engine`:
    - `DmaEngine::SDMA` (default)
    - `DmaEngine::URMA` (Ascend950, NPU_ARCH 3510 only)
    - `DmaEngine::RDMA`: Currently supports A2/A3 with on-board RoCE and Ascend950 with HNS1825 NICs connected through the UB interconnect.

> **Important (layout constraint)**
> Tensor transfers require flat, contiguous logical 1D layouts for both source and destination.

## C++ Intrinsic

Declared in `include/pto/comm/pto_comm_inst.hpp`.

### Contiguous Tensor Overload

```cpp
// Available on all architectures. URMA/RDMA use the source rank bound in the session.
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TGET_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, WaitEvents &... events);

// peer selects the source rank for RDMA/URMA; SDMA ignores it.
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TGET_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, uint32_t peer,
                               WaitEvents &... events);
```

`AsyncSession` is an engine-agnostic session object. Build once with
`BuildAsyncSession<engine>()`, then pass to all async calls and event waits.
The template `engine` parameter selects the DMA backend at compile time.

`events` is a possibly empty variadic list; each event must expose a no-argument `Wait()`, and the
instruction waits on them in order before issuing the transfer. `AsyncEvent` uses `Wait(session)` and
cannot be passed as one of `events`.

### CCU

```cpp
template <CollEngine Engine, typename Dst, typename Src, typename... Events>
PTO_INST CcuEvent TGET_ASYNC(Dst& dst, Src& src, CcuExecContext& ctx, uint32_t peer, Events&... events);
```

On A5, `TGET_ASYNC<CollEngine::CCU>` reads `src` on `peer` into local `dst`. See [CCU transfer requirements](TPUT_ASYNC.md#ccu).

## AsyncSession Construction

Use `BuildAsyncSession` from `include/pto/comm/async_common/async_event_impl.hpp`, picking the
overload for the engine. It returns `false` on failure; only a successfully built session may be used
in subsequent calls.

### SDMA Construction (default)

```cpp
template <DmaEngine engine = DmaEngine::SDMA, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(ScratchTile &scratchTile,
                                    __gm__ uint8_t *workspace,
                                    AsyncSession &session,
                                    uint32_t syncId = 0,
                                    const sdma::SdmaBaseConfig &baseConfig = {sdma::kDefaultSdmaBlockBytes, 0, 1},
                                    uint32_t channelGroupIdx = sdma::kAutoChannelGroupIdx);
```

| Parameter | Default | Description |
|---|---|---|
| `scratchTile` | — | UB scratch tile for SDMA control metadata (see [scratchTile Role](#scratchtile-role)). |
| `workspace` | — | GM pointer allocated by the caller and initialized by host-side `SdmaWorkspaceManager`. |
| `session` | — | Output `AsyncSession` object. |
| `syncId` | `0` | MTE3/MTE2 pipe sync event id (0-7). Override if kernel uses other pipe barriers on the same id. |
| `baseConfig` | `{kDefaultSdmaBlockBytes, 0, 1}` | `{block_bytes, comm_block_offset, queue_num}`. Suitable for most single-queue transfers. |
| `channelGroupIdx` | `kAutoChannelGroupIdx` | SDMA channel group index. Default uses `get_block_idx() * get_subblockdim() + get_subblockid()` internally, mapping to current AI core. Override for multi-block, concurrent, or custom channel mapping scenarios. |

### URMA Construction (NPU_ARCH 3510 only)

> URMA (User-level RDMA Memory Access) is a hardware-accelerated RDMA transport available on Ascend950 (NPU_ARCH 3510).
> URMA requires CANN Toolkit **>= 9.1.0**.

```cpp
#ifdef PTO_URMA_SUPPORTED
template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U);

// Binds the source rank; use with the instruction overload without `peer`.
template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    uint32_t destRankId,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U);
#endif
```

| Parameter | Description |
|---|---|
| `workspace` | GM pointer allocated by the caller and initialized by host-side `UrmaWorkspaceManager`. |
| `destRankId` | Remote PE rank id bound to this session. For `TGET_ASYNC` this is the source rank. |
| `session` | Output `AsyncSession` object. |
| `syncId` | Event ID from 0 to 7. Reserve it for S ↔ MTE3 when using MTE3. |

Construction divides the URMA queues available to the current AI core. It returns `false` when
`workspace` is invalid, or when the current block count exceeds the queue capacity configured in the
workspace.

### RDMA Construction (NPU_ARCH 2201 and 3510 only)

RDMA supports cross-node communication over RoCE. On A2/A3, AIV can currently drive the on-board NIC directly; on Ascend950, AIV can directly drive an HNS1825 NIC through the UB interconnect.

```cpp
#ifdef PTO_RDMA_SUPPORTED
// No peer bound; use with the instruction overload that takes `peer`, so one session can reach
// multiple remote ranks.
template <DmaEngine engine, typename ScratchTile>
PTO_INTERNAL bool BuildAsyncSession(ScratchTile &scratchTile,
                                    __gm__ uint8_t *workspace,
                                    uint32_t myPe,
                                    AsyncSession &session,
                                    uint32_t syncId = 0,
                                    uint32_t qpIdx = 0);

// Binds the source rank; use with the instruction overload without `peer`.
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

| Parameter | Description |
|---|---|
| `scratchTile` | UB/Vec tile used for WQE/CQE control data; at least 64 bytes. |
| `workspace` | GM pointer returned by the host-side RDMA initialization flow. |
| `destRankId` | Remote rank bound to this session. |
| `myPe` | Local rank id used to select the registered local memory region. |
| `session` | Output `AsyncSession` object. |
| `syncId` | MTE/scalar synchronization event id in the range 0-7. |
| `qpIdx` | QP index for each peer; defaults to 0 and must be less than the host-configured [`qpNum`](TPUT_ASYNC.md#rdma-construction-npu_arch-2201-and-3510-only). |

When reaching multiple remote ranks, prefer building one peer-independent session and selecting the source rank with the explicit `peer` argument:

```cpp
comm::AsyncSession session;
if (comm::BuildAsyncSession<comm::DmaEngine::RDMA>(scratchTile, rdmaWorkspace, myPe, session, syncId)) {
    auto event = comm::TGET_ASYNC<comm::DmaEngine::RDMA>(dstG, srcG, session, peer);
    (void)event.Wait(session);
}
```

## Constraints

Contiguous tensor overloads:

- `GlobalSrcData::RawDType == GlobalDstData::RawDType`
- `GlobalSrcData::layout == GlobalDstData::layout`
- Source and destination tensors must both be **flat contiguous logical 1D**, and the destination capacity must be no smaller than the source element count

General constraints:

- SDMA workspace must be a valid GM pointer allocated by the caller and initialized by host-side `SdmaWorkspaceManager`
- URMA workspace must be a valid GM pointer allocated by the caller and initialized by host-side `UrmaWorkspaceManager`
- The URMA source range must lie within the peer’s registered MR. The destination may use writable device GM outside the local MR
- Keep the session and its workspace alive until all associated events have completed
- URMA is only available on NPU_ARCH 3510 (Ascend950)
- URMA requires CANN Toolkit **>= 9.1.0**
- The symmetric data buffer passed to `UrmaWorkspaceManager::Init()` must be backed by huge-page memory (allocate with `ACL_MEM_MALLOC_HUGE_ONLY`). The underlying MR registration requires huge-page backing; `ACL_MEM_MALLOC_HUGE_FIRST` may silently fall back to 4KB pages for small allocations, causing registration to fail
- RDMA source and destination tensors must be flat contiguous logical 1D, and the complete local and remote ranges must lie within memory regions registered during host initialization
- An `IMMEDIATE` contiguous URMA transfer returns a failed event if it requires more SQ or CQ slots than any selected jetty can hold.
- One RDMA transfer must not exceed `0x7fffffff` bytes

Violations of the tensor constraints above are caught by `PTO_ASSERT`.

## scratchTile Role

URMA can use an optional UB/Vec tile of at least 64 bytes to stage WQEs for MTE3. See [TPUT_ASYNC](TPUT_ASYNC.md) for the builder overload.

`scratchTile` does not carry transferred data. It only serves as temporary UB workspace for SDMA
control metadata and completion flag polling, and RDMA WQE/CQE control data. The
payload always follows the remote GM -> DMA engine -> local GM path.

Type requirement: must be a `pto::Tile` located in UB/Vec (`ScratchTile::Loc == TileType::Vec`). At
least 8 bytes for SDMA and 64 bytes for RDMA; `Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>`
(256Byte) is recommended.

## Batch Submission

SDMA and RDMA `TGET_ASYNC` do not join an `AsyncSubmitMode` batch. URMA `TGET_ASYNC` uses the same batching rules as Gather PUT. See [TPUT_ASYNC Batch Submission](TPUT_ASYNC.md#batch-submission).
`Final` follows `submitMode`. `Wait`/`Test` does not submit a staged batch.

Before reading, URMA `TGET_ASYNC` submits a pending contiguous tensor PUT batch on the same jetties. With non-shared jetties, it submits only the current peer’s batch. With shared jetties, it submits the PUT batch using its original target peer.

## Completion Semantics (Quiet Semantics)

Contiguous tensor overloads:

- **SDMA**: Each non-empty `TGET_ASYNC` submits data-transfer SQEs and flag SQEs that mark completion of that operation. `Wait` or `Test` on its returned event polls the corresponding flags to determine whether that `TGET_ASYNC` has completed; completion also guarantees that all earlier SDMA operations in the same session have completed.
- **URMA**: Completion follows `session.cfg.urma.cqePolicy`, default `OneCqe`. See [Gather PUT completion policies](TPUT_ASYNC.md#urma-gather-completion-policies). A published `OneCqe` event covers that peer’s reads submitted by the time of the call.
- **RDMA**: `TGET_ASYNC` submits an RDMA READ WQE to the queue selected by `peer`. Completion is tracked independently for each peer/queue.

For URMA batch reads, wait on the event from the submitting call. `Wait`/`Test` returns `false` for a non-empty `NoCqe` event. Use a later `Final` to confirm it. Use zero-length tensors (shape `(1,1,1,1,0)`, strides `(0,0,0,0,1)`) with `DEFER_AND_SUBMIT + Final` to submit staged reads explicitly.

`event.Wait(session)` waits for the operations covered by that event. For non-shared URMA, wait on each peer’s event separately. For RDMA operations on different peers or QPs, wait for the last event of each queue using the session that issued it.

## SDMA Concurrency and Session Ownership

- Do not use one session concurrently from multiple execution flows.
- Operations that share a channel group must also share the same session.
- Concurrent kernels, or multiple independent sessions within one kernel, must use isolated channel groups.
- Complete all outstanding events before rebuilding a session or reusing its channel group.

## Example

### Single Transfer

```cpp
#include <pto/comm/pto_comm_inst.hpp>
#include <pto/common/pto_tile.hpp>

using namespace pto;

template <typename T>
__global__ AICORE void SimpleGet(__gm__ T *localDst, __gm__ T *remoteSrc,
                                 __gm__ uint8_t *sdmaWorkspace)
{
    using ShapeDyn = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
    using ScratchTile = Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);
    GT dstG(localDst, shape, stride);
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

### Repeated Transfers (Quiet Semantics)

```cpp
template <typename T>
__global__ AICORE void BatchGet(__gm__ T *localDstBase, __gm__ T *remoteSrcBase,
                                __gm__ uint8_t *sdmaWorkspace, int nranks)
{
    using ShapeDyn = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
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
    (void)lastEvent.Wait(session);  // single Wait drains all pending ops
}
```

### URMA Example (NPU_ARCH 3510)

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
