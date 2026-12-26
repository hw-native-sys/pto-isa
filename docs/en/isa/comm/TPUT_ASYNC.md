# TPUT_ASYNC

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

![TPUT_ASYNC asynchronous remote write in the async pipeline family](../../../figures/isa/comm_async_pipeline.svg)

The PUT arrows show `TPUT_ASYNC` writing from local GM to remote GM.

## Introduction

`TPUT_ASYNC` is a remote write primitive. It issues a transfer from local GM to remote GM and returns an `AsyncEvent` to wait on.

Data flow:

`srcGlobalData (local GM) -> DMA engine -> dstGlobalData (remote GM)`


## Math Interpretation

For a contiguous transfer of `N` elements, `TPUT_ASYNC` maps the local source range onto the remote destination range element-by-element:

$$ \mathrm{dst}^{\mathrm{remote}}[i] = \mathrm{src}^{\mathrm{local}}[i], \quad i \in [0, N) $$

Here `N` is the source element count. Both tensors must be flat and contiguous, and the destination must hold at least `N` elements.

The mapping holds on successful completion. For asynchronous transfers, use the issuing session and an event that covers the transfer: `event.Wait(session)` or `event.Test(session)` must return `true`. For a batch, use the event from the call that submits it.

- **SDMA**: On A2/A3, completion of a non-empty SDMA write also covers earlier SDMA operations submitted in the same session. On Ascend 950, SDMA PUT completes synchronously; its already-complete event does not wait for earlier asynchronous reads.
- **URMA**: With non-shared jetties, wait separately for each peer. A non-empty URMA `NoCqe` event cannot be waited on or tested; wait on a later `Final` that covers it.
- **RDMA**: Wait for the last event on each peer/QP pair.

## Template Parameter

- `engine`:
    - `DmaEngine::SDMA` (default). Asynchronous on A2/A3; a synchronous implementation on Ascend 950, see [SDMA Path on A5](#sdma-path-on-a5)
    - `DmaEngine::URMA` (Ascend950, NPU_ARCH 3510 only)
    - `DmaEngine::RDMA`: Currently supports A2/A3 with on-board RoCE and Ascend950 with HNS1825 NICs connected through the UB interconnect.

> **Important (layout constraint)**
> Contiguous tensor overloads currently support **only flat contiguous logical 1D tensors**; non-1D or non-contiguous layouts are not supported. The URMA Gather overload still writes one contiguous remote address, while its local sources may be multiple segments.


## C++ Intrinsic

Declared in `include/pto/comm/pto_comm_inst.hpp`.

### Contiguous Tensor Overload

```cpp
// Available on all architectures. URMA/RDMA use the destination rank bound in the session.
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TPUT_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, WaitEvents &... events);

// peer selects the destination rank for RDMA/URMA; SDMA ignores it.
template <DmaEngine engine = DmaEngine::SDMA,
          typename GlobalDstData, typename GlobalSrcData, typename... WaitEvents>
PTO_INST AsyncEvent TPUT_ASYNC(GlobalDstData &dstGlobalData, GlobalSrcData &srcGlobalData,
                               const AsyncSession &session, uint32_t peer,
                               WaitEvents &... events);
```

### URMA Gather Overload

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

This overload gathers non-contiguous local GM segments into one contiguous remote range and supports
only `DmaEngine::URMA`. Validation or resource-reservation failure returns a failed event, whose
`Wait` and `Test` return `false`. Judge the outcome by the return value of `Wait` or `Test`, not by
`event.valid()`: a failed event and an empty call both have `valid() == false`, while a non-empty
`NoCqe` event has `valid() == true` but its `Wait` and `Test` always return `false` and it must be
confirmed by a later `Final` call.

`AsyncSession` is an engine-agnostic session object. Build once with
`BuildAsyncSession<engine>()`, then pass to all async calls and event waits.
The template `engine` parameter selects the DMA backend at compile time.

`events` is a possibly empty variadic list; each event must expose a no-argument `Wait()`, and the
instruction waits on them in order before issuing the transfer. `AsyncEvent` uses `Wait(session)` and
cannot be passed as one of `events`.

### CCU

```cpp
template <CollEngine Engine, typename Dst, typename Src, typename... Events>
PTO_INST CcuEvent TPUT_ASYNC(Dst& dst, Src& src, CcuExecContext& ctx, uint32_t peer, Events&... events);
```

On A5, `TPUT_ASYNC<CollEngine::CCU>` writes local `src` to `dst` on `peer`. Use same-type contiguous ND GM views and 8-byte-aligned addresses and transfer size. Size the destination for the source and keep both buffers valid until completion.

Pass `mission.Context()` to one AIV submitter. Peer channels on each rank must share one CCU die. End each launch with `FinishCcu(ctx)` and call `mission.Synchronize(timeoutMs)` before reusing completion records. See the [P2P test](../../../../tests/npu/a5/comm/st/testcase/tget_async_ccu/main.cc) for host setup.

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
| `scratchTile` | — | UB scratch tile; see [scratchTile Role](#scratchtile-role) for its uses. |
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
// No destination rank bound; use with the instruction overload that takes `peer`,
// and with the Gather overload.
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

// Binds the destination rank; use with the instruction overload without `peer`.
template <DmaEngine engine>
PTO_INTERNAL bool BuildAsyncSession(__gm__ uint8_t *workspace,
                                    uint32_t destRankId,
                                    AsyncSession &session,
                                    uint32_t syncId = 0U);
#endif
```

| Parameter | Description |
|---|---|
| `scratchTile` | Optional UB/Vec tile of at least 64 bytes for staging WQEs. |
| `workspace` | GM pointer allocated by the caller and initialized by host-side `UrmaWorkspaceManager`. |
| `destRankId` | Remote PE rank id used by the contiguous-tensor overload. |
| `session` | Output `AsyncSession` object. |
| `syncId` | Event ID from 0 to 7. Reserve it for S ↔ MTE3 when using MTE3. For SIMT, also reserve it for S ↔ V. |
| `gatherUseSimt` | Enables SIMT for Gather only. Off by default. |

The contiguous tensor overload without `peer` uses the builder that takes `destRankId`. The
contiguous tensor and Gather overloads with `peer` can use the rank-independent builder.

Without `scratchTile`, URMA uses scalar stores to the SQ followed by `dcci`. With a tile, URMA can use MTE3 to copy staged WQEs to the SQ. If SIMT is requested, construction returns `false` when the build lacks SIMT support or the tile is smaller than `sizeof(urma::UrmaGatherSimtScratch)`.

Construction divides the URMA queues available to the current AI core. It returns `false` when
`workspace` is invalid, or when the current block count exceeds the queue capacity configured in the
workspace.

### RDMA Construction (NPU_ARCH 2201 and 3510 only)

RDMA supports cross-node communication over RoCE. On A2/A3, AIV can currently drive the on-board NIC directly; on Ascend950, AIV can directly drive an HNS1825 NIC through the UB interconnect.

[On-board RoCE on A2/A3](../../../../tests/npu/a2a3/comm/st/testcase/tput_async_rdma/README_en.md) · [HNS1825 on Ascend950](../../../../tests/npu/a5/comm/st/testcase/tput_async_rdma/README_en.md)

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

// Binds the destination rank; use with the instruction overload without `peer`.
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
| `qpIdx` | QP index for each peer; defaults to 0 and must be less than the host-configured `qpNum`. |

The host sets the QP count per peer with `RdmaTransportConfig::qpNum` (default: 1; identical on all ranks),
or `rdma::WorkspaceConfig::qpNum` when using the backend manager directly. Different QPs complete independently;
wait for the events on each QP.

When reaching multiple remote ranks, prefer building one peer-independent session and selecting the destination with the explicit `peer` argument:

```cpp
comm::AsyncSession session;
if (comm::BuildAsyncSession<comm::DmaEngine::RDMA>(scratchTile, rdmaWorkspace, myPe, session, syncId)) {
    auto event = comm::TPUT_ASYNC<comm::DmaEngine::RDMA>(dstG, srcG, session, peer);
    (void)event.Wait(session);
}
```

## URMA Gather Descriptors and Data Mapping

The descriptor types are:

```cpp
struct GatherSegment {
    __gm__ const uint8_t *addr;  // start of a local GM segment
    uint32_t length;             // length in bytes
};
```

`segs` are concatenated into the contiguous remote range at `dst`, in array order:

```text
dst <- segs[0], segs[1], ..., segs[segCount - 1]
```

The remote length is the sum of the segment `length` fields. The only target rank is the `peer`
argument.

## URMA Gather Completion Policies

Submission timing follows `submitMode` and `batchSize` as described in
[Batch Submission](#batch-submission).
Completion-notification granularity is controlled separately by `session.cfg.urma.cqePolicy`, which
defaults to `OneCqe`.

| `UrmaCqePolicy` | Behavior |
|---|---|
| `OneCqe` | Keep full completion notifications for this operation; the returned event supports `Wait`/`Test`. The default. |
| `Final` | Reduce completion-notification overhead. The returned event supports `Wait`/`Test` and covers preceding unconfirmed `NoCqe` operations for the selected peer on non-shared jetties or across the session’s shared jetties. |
| `NoCqe` | Do not request a completion notification. An event returned by a non-empty call does not support `Wait`/`Test` and must be confirmed by a later `Final`. |

## Constraints

Contiguous tensor overload:

- `GlobalSrcData::RawDType == GlobalDstData::RawDType`
- `GlobalSrcData::layout == GlobalDstData::layout`
- Source and destination tensors must both be **flat contiguous logical 1D**, and the destination capacity must be no smaller than the source element count

URMA Gather overload:

- If `segCount` is nonzero, `dst` and `segs` must be non-null and `segs` must reside in GM
- Each source segment has a non-null `addr` and `length > 0`
- `peer` must be less than the rank count configured by the host
- Finish a contiguous tensor PUT batch before starting a Gather PUT batch on the same jetties
- Source segments may use readable device GM outside the local MR. The remote range `[dst, dst + sum(length))` must lie within the peer’s registered MR, or the call returns a failed event
- Do not use one session concurrently from multiple execution flows; each AIV must build its own session
- Keep the descriptor array valid while the call reads it, and keep source and destination data alive until the associated event completes

General constraints:

- SDMA workspace must be a valid GM pointer allocated by the caller and initialized by host-side `SdmaWorkspaceManager`
- URMA workspace must be a valid GM pointer allocated by the caller and initialized by host-side `UrmaWorkspaceManager`
- Keep the session and its workspace alive until all associated events have completed
- URMA is only available on NPU_ARCH 3510 (Ascend950)
- URMA requires CANN Toolkit **>= 9.1.0**
- The symmetric data buffer passed to `UrmaWorkspaceManager::Init()` must be backed by huge-page memory (allocate with `ACL_MEM_MALLOC_HUGE_ONLY`). The underlying MR registration requires huge-page backing; `ACL_MEM_MALLOC_HUGE_FIRST` may silently fall back to 4KB pages for small allocations, causing registration to fail
- RDMA source and destination tensors must be flat contiguous logical 1D, and the complete local and remote ranges must lie within memory regions registered during host initialization
- An `IMMEDIATE` contiguous URMA transfer returns a failed event if it requires more SQ or CQ slots than any selected jetty can hold.
- One RDMA transfer must not exceed `0x7fffffff` bytes

Violations of the tensor constraints above are caught by `PTO_ASSERT`.

## SDMA Path on A5

On Ascend 950, `TPUT_ASYNC<DmaEngine::SDMA>` is a synchronous implementation that keeps the interface
unchanged: the payload is moved in chunks through UB, the transfer is already complete when the call
returns, and the returned event is already in the completed state, so `Wait` and `Test` return `true`
immediately. This path does not support [batch submission](#batch-submission).

`TGET_ASYNC<DmaEngine::SDMA>` on the same platform remains an asynchronous transfer.

## scratchTile Role

| Scenario | Purpose | Minimum usable bytes |
|---|---|---|
| A2/A3 SDMA | SDMA control metadata and completion flag polling; carries no payload | 8 |
| Ascend 950 SDMA | Payload chunk staging; the tile size is the chunk granularity | 8 |
| RDMA | WQE/CQE control data; carries no payload | 64 |
| URMA | Optional MTE3 staging | 64 |

Type requirement: must be a `pto::Tile` located in UB/Vec (`ScratchTile::Loc == TileType::Vec`).

Recommended: `Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>` (256Byte). On the Ascend 950
SDMA path, enlarge the tile to match the typical payload size when transferring large payloads, so
that fewer chunks are needed.

## Batch Submission

`AsyncSession::submitMode` and `AsyncSession::batchSize` control whether `TPUT_ASYNC` submits
immediately or stages operations into a batch. Both are assigned directly after `BuildAsyncSession`
succeeds; the instruction signature is unchanged. The defaults, `IMMEDIATE` and `UINT32_MAX`, submit
one operation at a time.

| `AsyncSubmitMode` | Meaning |
|---|---|
| `IMMEDIATE` | Submit this transfer immediately. Paths that support batching also submit staged operations for the applicable queues. |
| `DEFER` | Stage this transfer; submit automatically once the staged count reaches `batchSize`. |
| `DEFER_AND_SUBMIT` | Stage this transfer and submit the whole batch immediately. |

- Batching is supported only by `TPUT_ASYNC<SDMA>` on A2/A3 and `TPUT_ASYNC<URMA>` on Ascend 950; other paths ignore `submitMode`.
- `batchSize` of 0 disables batching; using a non-`IMMEDIATE` mode then returns a failed event.
- A contiguous URMA tensor PUT batch targets one `peer`. A2/A3 SDMA and contiguous URMA tensor PUT submit the applicable staged batch first in `IMMEDIATE` mode.
- Gather PUT counts and submits operations across a peer’s non-shared jetties. In shared mode, each jetty counts its own calls and can stage operations for different peers. `DEFER_AND_SUBMIT` submits staged operations on all shared jetties in the session.
- Contiguous URMA `TGET_ASYNC` can batch its reads. It first submits a contiguous tensor PUT batch staged on the same jetties. See [TGET_ASYNC batch submission](TGET_ASYNC.md#batch-submission). `TPUT_ASYNC_NOTIFY` also submits a contiguous tensor PUT batch on the same jetties first. With non-shared jetties, batches for other peers stay staged.
- Wait on the event returned by the submitting call; an intermediate event returned during the `DEFER` stage does not mean the batch has been submitted.

```cpp
comm::AsyncSession session;
if (!comm::BuildAsyncSession<comm::DmaEngine::SDMA>(scratchTile, sdmaWorkspace, session)) {
    return;
}
session.batchSize = 2U;

session.submitMode = comm::AsyncSubmitMode::DEFER;
(void)comm::TPUT_ASYNC(dst0, src0, session);          // staged

session.submitMode = comm::AsyncSubmitMode::DEFER_AND_SUBMIT;
auto event = comm::TPUT_ASYNC(dst1, src1, session);   // staged, then the whole batch is submitted
(void)event.Wait(session);
```

## Completion Semantics (Quiet Semantics)

- **SDMA (A2/A3)**: `Wait` and `Test` check completion flags for the submitted write. Completion of a non-empty write also covers earlier SDMA operations submitted in the same session.
- **SDMA (Ascend 950)**: The write completes before the call returns. See [SDMA Path on A5](#sdma-path-on-a5).
- **URMA contiguous tensor overload**: Submission follows `submitMode`. `Wait` waits for the selected peer’s writes covered by the event.
- **URMA Gather overload**: `submitMode` controls submission, and `cqePolicy` controls completion semantics. Events returned with `OneCqe` or `Final` support waiting. A non-empty `NoCqe` event does not; use a later `Final` to confirm completion.
- **RDMA**: `TPUT_ASYNC` submits an RDMA WRITE WQE to the queue selected by `peer`. Completion is tracked independently for each peer/queue.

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
__global__ AICORE void SimplePut(__gm__ T *remoteDst, __gm__ T *localSrc,
                                 __gm__ uint8_t *sdmaWorkspace)
{
    using ShapeDyn = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
    using ScratchTile = Tile<TileType::Vec, uint8_t, 1, comm::sdma::UB_ALIGN_SIZE>;

    ShapeDyn shape(1, 1, 1, 1, 1024);
    StrideDyn stride(1024, 1024, 1024, 1024, 1);
    GT dstG(remoteDst, shape, stride);
    GT srcG(localSrc, shape, stride);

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

### Repeated Transfers (Quiet Semantics)

```cpp
template <typename T>
__global__ AICORE void BatchPut(__gm__ T *remoteDstBase, __gm__ T *localSrc,
                                __gm__ uint8_t *sdmaWorkspace, int nranks)
{
    using ShapeDyn = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
    using GT = GlobalTensor<T, ShapeDyn, StrideDyn, Layout::ND>;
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
    (void)lastEvent.Wait(session);  // single Wait drains all pending ops
}
```

### URMA Example (NPU_ARCH 3510)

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

### URMA Gather Example (NPU_ARCH 3510)

This example concatenates four local GM segments into one contiguous remote address. `peer` selects
the target rank:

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

On completion, `remote` contains `local0`, `local1`, `local2`, and `local3` in that order. After
writing the descriptors, the execution flow that submits the session must clean their cache lines and
issue `dsb(DSB_DDR)` so they are visible before URMA reads them.

### URMA Gather Deferred Submission with a NoCqe Prefix

To reduce submission overhead, stage calls with `DEFER + NoCqe`, then submit and wait for the entire
prefix through an empty `Final` call:

```cpp
session.submitMode = comm::AsyncSubmitMode::DEFER;
session.batchSize = 4;
session.cfg.urma.cqePolicy = comm::urma::UrmaCqePolicy::NoCqe;

auto noCqeEvent = comm::TPUT_ASYNC<comm::DmaEngine::URMA>(dst, segs, 4, session, peer);
// Do not call Wait/Test on a non-empty NoCqe event.

session.submitMode = comm::AsyncSubmitMode::DEFER_AND_SUBMIT;
session.cfg.urma.cqePolicy = comm::urma::UrmaCqePolicy::Final;
auto finalEvent = comm::TPUT_ASYNC<comm::DmaEngine::URMA>(
    nullptr, nullptr, 0, session, peer);
(void)finalEvent.Wait(session);
```

Set `batchSize` to `UINT32_MAX` to avoid threshold-triggered submission, then use `DEFER_AND_SUBMIT`. Queue pressure can still trigger an earlier submission.
