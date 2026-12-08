# Linx MSGB, GQM, and multi-core collective CPU simulator

PTO-ISA provides TileOP-level inter-core communication interfaces (`pto::PTOSendMessage`, `pto::PTORecvMessage`, `pto::publish`, `pto::subscribe`, `pto::fence`, and `pto::SYNC_CORE`) in the Linx CPU simulator, following a strict **`Block ISA -> C intrinsic -> C++ API`** 3-tier instruction hierarchy identical to the LinxV5 NPU backend. With `-D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX` and `<pto/pto-inst.hpp>` (or `<pto/linx_collective.hpp>` on generic CPU-SIM targets), multi-core `AllGather`, `AllReduce`, and `All-to-All` collective kernels execute directly on a host CPU.

## Three-tier instruction hierarchy and header map

| Tier | MSGB path | GQM publish-subscribe & ordering path | Responsibility |
| --- | --- | --- | --- |
| **1. Block ISA tier** | `<common/detail/linx_msgb_native.h>`, `<pto/cpu/linx/msgb.hpp>` | `<common/detail/linx_gqm_sync_native.h>`, `<pto/cpu/linx/gqm.hpp>` | Native `SSRGET` / `SSRSET`, `BSE`, `BWE`, `GQMST16B` / `GQMLD16B`, `FENCE_D` / `DSB` instructions and CPU-SIM bridge entry points |
| **2. C Intrinsic tier** | `<common/linx_msgb.h>` (`detail/linx_msgb_transport.h`) | `<common/linx_gqm_sync.h>` (`detail/linx_gqm_sync_transport.h`) | MSGB claim/ack/release state machine and GQM sync wire encoding (`sa_op` and `notify_endpoint` stay encapsulated in this C tier) |
| **3. C++ API tier** | `<common/pto_message.hpp>` | `<common/pto_gqm_sync.hpp>`, `<common/pto_gqm.hpp>` | User-facing `pto::` C++ APIs: `PTOSendMessage`, `PTORecvMessage`, `publish`, `subscribe`, `fence`, `SYNC_CORE`, `SaCounter`, `SyncNotifyMessage` |

## C++ API and semantics (`namespace pto`)

| C++ API | Overloads | Semantics |
| --- | --- | --- |
| `pto::PTOSendMessage` | `linx_msgb_result PTOSendMessage(uint32_t destination, const T& payload)` | Packs trivially copyable `payload` (`<= 80B` / `10` 64-bit words, little-endian) and sends to `destination`; automatically spins across `LINX_MSGB_BUSY` backpressure until admitted or a non-`BUSY` status occurs |
| `pto::PTORecvMessage` | `(uint32_t msgb_id, T& payload)`<br>`(uint32_t msgb_id, T& payload, MsgWaitPolicy policy)`<br>`(uint32_t msgb_id, T& payload, Pred&& accept)`<br>`(uint32_t msgb_id, T& payload, Pred&& accept, MsgWaitPolicy policy)` | Claims and unpacks a message from the PE-shared MSGB bank `msgb_id` (`0..1`). Overloads without `policy` perform a single non-blocking attempt; overloads with `MsgWaitPolicy::WaitEvent` (`BWE` on `msgb_id`) or `MsgWaitPolicy::Spin` wait only across `LINX_MSGB_EMPTY` and return non-`EMPTY` errors (including `LINX_MSGB_BAD_COMMAND` when `msgb_id >= 2`) immediately. Verifies optional `T::kMsgTag` and `accept(candidate)` *before* `ACK`, releasing non-matching snapshots via `RXRELEASE` without data loss |
| `pto::VerifyMessageTags<Ts...>()` | `consteval bool VerifyMessageTags()` | Compile-time verifier checking tag existence, width consistency, and uniqueness across multiplexed message types |
| `pto::publish` | `gqm::Status publish(uintptr_t counter)`<br>`gqm::Status publish(T* counter)` | Enqueues a publish event to SA counter instance `counter` via Block ISA `GQMST16B(counter, GQM_PUSH, ...)` without exposing `sa_op` |
| `pto::subscribe` | `gqm::Status subscribe(uintptr_t counter, uint16_t threshold, uint32_t msgb_id = 0)`<br>`gqm::Status subscribe(T* counter, uint16_t threshold, uint32_t msgb_id = 0)` | Subscribes the calling PE's MSGB bank `msgb_id` (`0..1`, default `0`) to SA counter `counter` for `threshold` visible publishes via `GQMST16B`, deriving the target `destination` endpoint internally without exposing `sa_op` or `notify_endpoint` |
| `pto::fence` | `void fence<Pred = 2, Succ = 6>()`<br>`void fence(unsigned pred, unsigned succ)` | Instruction-tier memory ordering wrapper over `FENCE.D` / `DSB` (category bits: `0x1` read, `0x2` write, `0x4` device/GQM); default `pto::fence()` emits `fence.d 2, 6` to order prior `TSTORE` writes before GQM `publish`, while `pto::fence<3, 7>()` emits a full `DSB` |
| `pto::SYNC_CORE` | `void SYNC_CORE()` | Intra-core multi-PE / multi-thread barrier at the same instruction tier as `pto::fence` |
| `pto::SaCounter` | `using SaCounter = SaCounterStorage<64>` | 64B-aligned SA counter instance (pre-initialized 64B `QUEUE_DESC` + 8B request ring) usable directly via `&counter` or dynamically re-initialized via `pto::sa_counter_init` / `pto::sa_counter_destroy` |
| `pto::SyncNotifyMessage` | `struct SyncNotifyMessage { tag, counter, reserved; matches(expected); }` | Unified fixed 3-word (24B) payload `[0x47514d53594e4301, counter, 0]` shared between centralized SA's automatic `pto::PTOSendMessage` and subscribers' `pto::PTORecvMessage` |

## CPU backend mechanisms

1. **PE-shared dual MSGB banks (`msgb_id` in `0..1`, no thread isolation) & Claim-Verify-ACK-Release protocol**: Each PE owns 2 architectural single-slot inbound MSGB banks (`msgb_id` in `0..1`, encoded in endpoint ID `((core * 8 + msgb_id * 4 + pe) * 16 + acr)`) shared without thread isolation across the PE's 2 threads — either thread on a PE can subscribe, claim, read, acknowledge, release, wait, and call `pto::PTORecvMessage` on `msgb_id = 0` or `msgb_id = 1`. Senders spin across `LINX_MSGB_BUSY` inside `pto::PTOSendMessage` while a receiver's queue slot is occupied; receivers validate `kMsgTag` and predicates before committing `MSGB_ACK` and `MSGB_RXRELEASE`.
2. **Centralized Sync Agent (SA) paradigm**: `CollectiveFabric` records every active `subscribe` entry `(core, pe, msgb_id, destination, counter, threshold)` and validates that each producer's `pto::publish(counter)` is preceded by a write-ordering `pto::fence` whenever dirty `TSTORE` writes exist. Once visible publishes bring `counter` to a subscriber's `threshold`, the centralized SA **automatically invokes `pto::PTOSendMessage(destination, SyncNotifyMessage)`** from a dedicated service context targeting the `destination` derived from `pto::subscribe`'s `msgb_id`, without requiring any user-side SA polling call.

## Multi-core collective communication examples

Each example below uses the standard **`TSTORE` + `pto::fence` + `pto::publish` + `pto::subscribe` + `pto::PTORecvMessage`** sequence (compile with `g++-15 -std=c++23 -O2 -pthread -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -I include <file>.cpp -o <bin>`).

### 1. Multi-core `AllGather` (4-core shard gather)

```cpp
#include <array>
#include <cmath>
#include <pto/pto-inst.hpp>

int main()
{
    using namespace pto;
    constexpr unsigned kCores = 4;
    constexpr int kCols = 32;

    alignas(64) std::array<std::array<float, kCols>, kCores> sharedShards{};
    alignas(64) std::array<std::array<std::array<float, kCols>, kCores>, kCores> gathered{};
    SaCounter gatherCounter{};

    linx_collective::MultiCoreConfig cfg;
    cfg.coreCount = kCores;

    linx_collective::runMultiCore(
        [&](unsigned core, unsigned) {
            using RowTile = Tile<Location::Vec, float, 1, kCols>;
            std::array<float, kCols> localShard{};
            localShard.fill(static_cast<float>((core + 1) * 10));

            global_tensor<const float, RowMajor<1, kCols>> src(localShard.data());
            global_tensor<float, RowMajor<1, kCols>> mySharedSlot(sharedShards[core].data());

            RowTile tile;
            TLOAD(tile, src);
            TSTORE(mySharedSlot, tile);

            fence();
            publish(&gatherCounter);
            subscribe(&gatherCounter, kCores, /*msgb_id=*/0);

            SyncNotifyMessage notice{};
            PTORecvMessage(
                0, notice, [&](const SyncNotifyMessage& m) { return m.matches(&gatherCounter); },
                MsgWaitPolicy::WaitEvent);

            for (unsigned peer = 0; peer < kCores; ++peer) {
                RowTile peerTile;
                global_tensor<const float, RowMajor<1, kCols>> peerSrc(sharedShards[peer].data());
                global_tensor<float, RowMajor<1, kCols>> dst(gathered[core][peer].data());
                TLOAD(peerTile, peerSrc);
                TSTORE(dst, peerTile);
            }
        },
        cfg);

    for (unsigned c = 0; c < kCores; ++c)
        for (unsigned p = 0; p < kCores; ++p)
            if (std::fabs(gathered[c][p][0] - static_cast<float>((p + 1) * 10)) > 1e-5f) return 1;
    return 0;
}
```

### 2. Multi-core `AllReduce` (4-core Reduce-Scatter + AllGather)

```cpp
#include <array>
#include <cmath>
#include <pto/pto-inst.hpp>

int main()
{
    using namespace pto;
    constexpr unsigned kCores = 4;
    constexpr int kCols = 32;

    alignas(64) std::array<std::array<std::array<float, kCols>, kCores>, kCores> scatterStage{};
    alignas(64) std::array<std::array<float, kCols>, kCores> reducedShards{};
    alignas(64) std::array<std::array<std::array<float, kCols>, kCores>, kCores> out{};
    std::array<SaCounter, kCores> scatterCounters{};
    SaCounter gatherCounter{};

    linx_collective::MultiCoreConfig cfg;
    cfg.coreCount = kCores;

    linx_collective::runMultiCore(
        [&](unsigned core, unsigned) {
            using RowTile = Tile<Location::Vec, float, 1, kCols>;

            // Phase 1: Scatter partitions to each owner core
            for (unsigned owner = 0; owner < kCores; ++owner) {
                std::array<float, kCols> localPart{};
                localPart.fill(static_cast<float>((core + 1) * 100 + owner));
                RowTile partTile;
                global_tensor<const float, RowMajor<1, kCols>> srcG(localPart.data());
                global_tensor<float, RowMajor<1, kCols>> stageG(scatterStage[owner][core].data());
                TLOAD(partTile, srcG);
                TSTORE(stageG, partTile);
            }
            fence();
            for (unsigned owner = 0; owner < kCores; ++owner) {
                publish(&scatterCounters[owner]);
            }
            subscribe(&scatterCounters[core], kCores, /*msgb_id=*/0);

            SyncNotifyMessage scatterNotice{};
            PTORecvMessage(
                0, scatterNotice, [&](const SyncNotifyMessage& m) { return m.matches(&scatterCounters[core]); },
                MsgWaitPolicy::WaitEvent);

            // Reduce owned partition across all 4 cores
            RowTile acc;
            TLOAD(acc, global_tensor<const float, RowMajor<1, kCols>>(scatterStage[core][0].data()));
            for (unsigned src = 1; src < kCores; ++src) {
                RowTile peerTile;
                TLOAD(peerTile, global_tensor<const float, RowMajor<1, kCols>>(scatterStage[core][src].data()));
                TADD(acc, acc, peerTile);
            }
            global_tensor<float, RowMajor<1, kCols>> reducedDst(reducedShards[core].data());
            TSTORE(reducedDst, acc);

            // Phase 2: AllGather reduced partitions
            fence();
            publish(&gatherCounter);
            subscribe(&gatherCounter, kCores, /*msgb_id=*/1);

            SyncNotifyMessage gatherNotice{};
            PTORecvMessage(
                1, gatherNotice, [&](const SyncNotifyMessage& m) { return m.matches(&gatherCounter); },
                MsgWaitPolicy::WaitEvent);

            for (unsigned part = 0; part < kCores; ++part) {
                RowTile finalTile;
                global_tensor<const float, RowMajor<1, kCols>> reducedSrc(reducedShards[part].data());
                global_tensor<float, RowMajor<1, kCols>> outDst(out[core][part].data());
                TLOAD(finalTile, reducedSrc);
                TSTORE(outDst, finalTile);
            }
        },
        cfg);

    for (unsigned c = 0; c < kCores; ++c)
        for (unsigned part = 0; part < kCores; ++part)
            if (std::fabs(out[c][part][0] - static_cast<float>(1000 + 4 * part)) > 1e-4f) return 1;
    return 0;
}
```

### 3. Multi-core `All-to-All` (4-core personalized transpose exchange)

```cpp
#include <array>
#include <cmath>
#include <pto/pto-inst.hpp>

int main()
{
    using namespace pto;
    constexpr unsigned kCores = 4;
    constexpr int kCols = 32;

    alignas(64) std::array<std::array<std::array<float, kCols>, kCores>, kCores> inbox{};
    alignas(64) std::array<std::array<std::array<float, kCols>, kCores>, kCores> recvOut{};
    std::array<SaCounter, kCores> inboxCounters{};

    linx_collective::MultiCoreConfig cfg;
    cfg.coreCount = kCores;

    linx_collective::runMultiCore(
        [&](unsigned core, unsigned) {
            using RowTile = Tile<Location::Vec, float, 1, kCols>;

            for (unsigned dst = 0; dst < kCores; ++dst) {
                std::array<float, kCols> sendTileData{};
                sendTileData.fill(static_cast<float>(core * 100 + dst * 10));
                RowTile outbound;
                global_tensor<const float, RowMajor<1, kCols>> sendSrc(sendTileData.data());
                global_tensor<float, RowMajor<1, kCols>> inboxDst(inbox[dst][core].data());
                TLOAD(outbound, sendSrc);
                TSTORE(inboxDst, outbound);
            }

            fence();
            for (unsigned dst = 0; dst < kCores; ++dst) {
                publish(&inboxCounters[dst]);
            }
            subscribe(&inboxCounters[core], kCores, /*msgb_id=*/0);

            // Overlap local bias preparation while waiting on SA notification
            std::array<float, kCols> biasData{};
            biasData.fill(1.0f);
            RowTile biasTile;
            TLOAD(biasTile, global_tensor<const float, RowMajor<1, kCols>>(biasData.data()));

            SyncNotifyMessage notice{};
            PTORecvMessage(
                0, notice, [&](const SyncNotifyMessage& m) { return m.matches(&inboxCounters[core]); },
                MsgWaitPolicy::WaitEvent);

            for (unsigned from = 0; from < kCores; ++from) {
                RowTile inbound, combined;
                global_tensor<const float, RowMajor<1, kCols>> inboxSrc(inbox[core][from].data());
                global_tensor<float, RowMajor<1, kCols>> outDst(recvOut[core][from].data());
                TLOAD(inbound, inboxSrc);
                TADD(combined, inbound, biasTile);
                TSTORE(outDst, combined);
            }
        },
        cfg);

    for (unsigned dst = 0; dst < kCores; ++dst)
        for (unsigned src = 0; src < kCores; ++src)
            if (std::fabs(recvOut[dst][src][0] - static_cast<float>(src * 100 + dst * 10 + 1)) > 1e-4f) return 1;
    return 0;
}
```

### 4. 1 PE's 2 threads sharing 2 MSGBs without thread isolation (`msgb_id` cross-bank pub/sub)

Each PE hosts 2 threads (`cfg.threadsPerPe = 2`) that share its 2 MSGB banks (`msgb_id` in `0..1`) without thread isolation. Below, thread `tid` subscribes and receives on the crossed bank `rxBank = 1 - tid`, verifying that centralized SA's `PTOSendMessage(destination, ...)` routes to the `destination` derived from `subscribe(..., rxBank)` and either thread on the PE can receive from either `msgb_id`:

```cpp
#include <array>
#include <cmath>
#include <pto/pto-inst.hpp>

int main()
{
    using namespace pto;
    constexpr int kCols = 32;

    alignas(64) std::array<std::array<std::array<float, kCols>, 2>, 2> inbox{};
    alignas(64) std::array<std::array<std::array<float, kCols>, 2>, 2> out{};
    SaCounter syncCounter{};

    linx_collective::MultiCoreConfig cfg;
    cfg.coreCount = 2;
    cfg.peCount = 1;
    cfg.threadsPerPe = 2;

    linx_collective::runMultiCore(
        [&](unsigned core, unsigned, unsigned tid) {
            using RowTile = Tile<Location::Vec, float, 1, kCols>;
            const unsigned peerCore = 1u - core;
            const uint32_t rxBank = 1u - tid;

            std::array<float, kCols> localData{};
            localData.fill(static_cast<float>((core + 1) * 100 + tid * 10));

            RowTile tile;
            global_tensor<float, RowMajor<1, kCols>> peerDst(inbox[peerCore][tid].data());
            TLOAD(tile, global_tensor<const float, RowMajor<1, kCols>>(localData.data()));
            TSTORE(peerDst, tile);

            fence();
            publish(&syncCounter);
            subscribe(&syncCounter, 4, rxBank);

            SyncNotifyMessage notice{};
            PTORecvMessage(
                rxBank, notice, [&](const SyncNotifyMessage& m) { return m.matches(&syncCounter); },
                MsgWaitPolicy::WaitEvent);

            RowTile peerTile;
            global_tensor<float, RowMajor<1, kCols>> outDst(out[core][tid].data());
            TLOAD(peerTile, global_tensor<const float, RowMajor<1, kCols>>(inbox[core][rxBank].data()));
            TSTORE(outDst, peerTile);
        },
        cfg);

    for (unsigned c = 0; c < 2; ++c)
        for (unsigned t = 0; t < 2; ++t)
            if (std::fabs(out[c][t][0] - static_cast<float>(((1u - c) + 1) * 100 + (1u - t) * 10)) > 1e-4f) return 1;
    return 0;
}
```

## Verification

Run the communication ST suites via `tests/run_cpu.py` or invoke the standalone collective verification script:

```sh
python3 tests/run_cpu.py --testcase linx_msgb --verbose
python3 tests/run_cpu.py --testcase linx_gqm_pubsub --verbose
python3 tests/cpu/test_linx_collective.py --sanitize
```
