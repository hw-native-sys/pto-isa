# Linx MSGB、GQM 与多核集合通信 CPU 仿真

PTO-ISA 在 Linx CPU 仿真后端提供与 TileOP 同指令层级的核间通信接口（`pto::PTOSendMessage`、`pto::PTORecvMessage`、`pto::publish`、`pto::subscribe`、`pto::fence` 与 `pto::SYNC_CORE`），严格遵循 **`Block ISA -> C intrinsic -> C++ API`** 三层指令分层体系，并保持公开 C / C++ 接口与目标 LinxV5 NPU 后端一致。在 `-D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX` 下只需包含 `<pto/pto-inst.hpp>`（或在通用目标下包含 `<pto/linx_collective.hpp>`），即可在主机 CPU 上运行多核 `AllGather`、`AllReduce` 与 `All-to-All` 集合通信内核。

## 三层指令分层与头文件映射

| 层级 | MSGB 通道 | GQM 发布-订阅与访存保序通道 | 职责说明 |
| --- | --- | --- | --- |
| **1. Block ISA 层** | `<common/detail/linx_msgb_native.h>`、`<pto/cpu/linx/msgb.hpp>` | `<common/detail/linx_gqm_sync_native.h>`、`<pto/cpu/linx/gqm.hpp>` | 封装 `SSRGET` / `SSRSET`、`BSE`、`BWE`、`GQMST16B` / `GQMLD16B`、`FENCE_D` / `DSB` 原生指令与 CPU-SIM 桥接入口 |
| **2. C Intrinsic 层** | `<common/linx_msgb.h>`（含 `detail/linx_msgb_transport.h`） | `<common/linx_gqm_sync.h>`（含 `detail/linx_gqm_sync_transport.h`） | 封装 MSGB claim/ack/release 状态机，以及 GQM 发布-订阅底层协议字段（内部封装 `sa_op` 与 `notify_endpoint`，不向 C++ API 用户暴露） |
| **3. C++ API 层** | `<common/pto_message.hpp>` | `<common/pto_gqm_sync.hpp>`、`<common/pto_gqm.hpp>` | 面向内核开发者的 `pto::` 高层接口：`PTOSendMessage`、`PTORecvMessage`、`publish`、`subscribe`、`fence`、`SYNC_CORE`、`SaCounter`、`SyncNotifyMessage` |

## C++ API 与语义说明（`namespace pto`）

| C++ API | 签名形式 | 语义说明 |
| --- | --- | --- |
| `pto::PTOSendMessage` | `linx_msgb_result PTOSendMessage(uint32_t destination, const T& payload)` | 将平凡可复制消息 `payload`（`<= 80B` / `10` 个 64 位字）按小端打包并发送至目标 `destination` endpoint；若目标单槽接收队列暂满（`LINX_MSGB_BUSY`），在发送侧自旋重试直至入队成功或返回非 `BUSY` 错误码 |
| `pto::PTORecvMessage` | `(uint32_t msgb_id, T& payload)`<br>`(uint32_t msgb_id, T& payload, MsgWaitPolicy policy)`<br>`(uint32_t msgb_id, T& payload, Pred&& accept)`<br>`(uint32_t msgb_id, T& payload, Pred&& accept, MsgWaitPolicy policy)` | 从当前 PE 共享的指定 `msgb_id`（取值 `0..1`）接收 bank 认领并解包消息：无 `policy` 重载为单次非阻塞尝试；带 `MsgWaitPolicy::WaitEvent`（在指定 `msgb_id` 上通过 `BWE` 事件睡眠唤醒）或 `MsgWaitPolicy::Spin` 重载仅在 `LINX_MSGB_EMPTY` 时持续等待，非 `EMPTY` 错误（含 `msgb_id >= 2` 返回的 `LINX_MSGB_BAD_COMMAND`）立即返回；在执行 `ACK` 前先校验可选静态标签 `T::kMsgTag` 与谓词 `accept(candidate)`，不匹配时执行 `RXRELEASE` 保留原消息不丢失 |
| `pto::VerifyMessageTags<Ts...>()` | `consteval bool VerifyMessageTags()` | 编译期校验多路复用消息集合的标签成员存在性、宽度一致性与值唯一性 |
| `pto::publish` | `gqm::Status publish(uintptr_t counter)`<br>`gqm::Status publish(T* counter)` | 向 SA 计数器实例地址 `counter` 发起一次发布请求；底层通过 Block ISA 层 `GQMST16B(counter, GQM_PUSH, ...)` 入队，不在用户侧暴露 `sa_op` |
| `pto::subscribe` | `gqm::Status subscribe(uintptr_t counter, uint16_t threshold, uint32_t msgb_id = 0)`<br>`gqm::Status subscribe(T* counter, uint16_t threshold, uint32_t msgb_id = 0)` | 向 SA 计数器实例地址 `counter` 注册当前 PE 上指定 `msgb_id`（`0..1`，默认 `0`）的阈值订阅请求（达到 `threshold` 次可见发布后触发通知）；底层根据当前 PE 与 `msgb_id` 自动推导目标 `destination` endpoint 并经 `GQMST16B` 入队，不在用户侧暴露 `sa_op` 或 `notify_endpoint` |
| `pto::fence` | `void fence<Pred = 2, Succ = 6>()`<br>`void fence(unsigned pred, unsigned succ)` | 与 `SYNC_CORE()` 同指令层级的访存保序接口，内部封装 `FENCE.D` / `DSB`（顺序位：`0x1` 读、`0x2` 写、`0x4` 设备/GQM）；默认 `pto::fence()` 生成 `fence.d 2, 6`，保证前序 `TSTORE` 写入完成后再执行后续 GQM `publish`；`pto::fence<3, 7>()` 等价于完整 `DSB` |
| `pto::SYNC_CORE` | `void SYNC_CORE()` | 核内多 PE / 多线程协同屏障（与 `pto::fence` 同指令层级） |
| `pto::SaCounter` | `using SaCounter = SaCounterStorage<64>` | 64B 对齐的 SA 计数器实例（含预初始化 64B `QUEUE_DESC` 与 8B 请求环），可直接取地址传入 `pto::publish(&counter)` / `pto::subscribe(&counter, threshold, msgb_id)`，亦支持通过 `pto::sa_counter_init` / `pto::sa_counter_destroy` 动态复用 |
| `pto::SyncNotifyMessage` | `struct SyncNotifyMessage { tag, counter, reserved; matches(expected); }` | 中心化 SA 自动调用 `pto::PTOSendMessage` 与订阅端 `pto::PTORecvMessage` 共用的固定 3 字（24B）通知结构体：`[0x47514d53594e4301, counter, 0]` |

## CPU 后端核心机制

1. **单 PE 双线程共享双 MSGB（无线程隔离）与 Claim-Verify-ACK-Release 状态机**：每个 PE 拥有 2 个架构级单槽 MSGB bank（`msgb_id` 取值 `0..1`，endpoint 编码为 `((core * 8 + msgb_id * 4 + pe) * 16 + acr)`），由该 PE 上的 2 个硬件线程无隔离共享——同一 PE 上的任意线程均可对 `msgb_id = 0` 或 `msgb_id = 1` 发起 `subscribe`、`PTORecvMessage` 以及底层 claim / read / ack / release 操作。发送端在目标槽位未释放时收到 `LINX_MSGB_BUSY`，由 `pto::PTOSendMessage` 自动自旋退避；接收端在 `pto::PTORecvMessage(msgb_id, ...)` 中通过 `RXCLAIM` 获取消息快照，完成 `kMsgTag` 与谓词校验后才写入 `MSGB_ACK` 消费消息并执行 `RXRELEASE`，随后唤醒等待队列或触发待投递通知。
2. **中心化 SA（Sync Agent）发布-订阅范式**：CPU 后端 `CollectiveFabric` 维护中心化 SA 状态机，记录所有活跃 `subscribe` 条目 `(core, pe, msgb_id, destination, counter, threshold)`。每次 `pto::publish(counter)` 入队时，SA 先校验生产者是否已通过 `pto::fence` 提交前序 `TSTORE` 写保序凭据（未保序的脏写发布会被拒绝，延迟见序模式下等待写凭据对全局可见后才推进计数）。当 `counter` 计数值达到订阅条目的 `threshold` 时，中心化 SA **自动切换至服务上下文并调用 `pto::PTOSendMessage(destination, SyncNotifyMessage)`**，将通知精确投递至订阅者在 `pto::subscribe(counter, threshold, msgb_id)` 中指定的 `msgb_id` 对应 `destination` endpoint，无需用户手动触发任何 SA 轮询函数。

## 多核集合通信参考示例

以下示例均基于 **`TSTORE` + `pto::fence` + `pto::publish` + `pto::subscribe` + `pto::PTORecvMessage`** 标准时序组合（保存为 `.cpp` 后使用 `g++-15 -std=c++23 -O2 -pthread -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -I include <file>.cpp -o <bin>` 编译运行）。

### 1. 多核 `AllGather`（4 核分片汇聚）

每个核通过 `TSTORE` 将本核 `1 x 32` 分片写入共享汇聚缓冲区对应槽位，执行 `pto::fence()` 后调用 `pto::publish(&gatherCounter)` 与 `pto::subscribe(&gatherCounter, 4, /*msgb_id=*/0)`；中心化 SA 在 4 个分片全部就绪后自动通过 `PTOSendMessage` 向各订阅核指定的 `msgb_id = 0` 发送通知，各核经 `pto::PTORecvMessage(0, ...)` 唤醒后通过 `TLOAD` 读取完整 `[4 x 32]` 张量：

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

### 2. 多核 `AllReduce`（4 核 Reduce-Scatter + AllGather 归约）

每个核持有 `[4 x 32]` 输入张量：第一阶段（Reduce-Scatter）将 4 个分区经 `TSTORE` 写入各分区归属核的暂存槽位，单次 `pto::fence()` 保序后对 4 个分区计数器执行 `pto::publish(&scatterCounters[owner])`，并订阅本核负责的分区计数器 `pto::subscribe(&scatterCounters[core], 4, /*msgb_id=*/0)`，经 `PTORecvMessage(0, ...)` 收到通知后用 `TLOAD` + `TADD` 完成本分区归约；第二阶段（AllGather）将归约后的分区 `TSTORE` 至全局结果区并通过同一 PE 上的第二个共享 MSGB bank（`msgb_id = 1`）完成 `fence` + `publish` + `subscribe(&gatherCounter, 4, /*msgb_id=*/1)` + `PTORecvMessage(1, ...)` 同步：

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

    // Sum of (core + 1) * 100 for core=0..3 is 1000; plus 4 * part
    for (unsigned c = 0; c < kCores; ++c)
        for (unsigned part = 0; part < kCores; ++part)
            if (std::fabs(out[c][part][0] - static_cast<float>(1000 + 4 * part)) > 1e-4f) return 1;
    return 0;
}
```

### 3. 多核 `All-to-All`（4 核个性化全互换）

核 `src` 持有发往核 `dst = 0..3` 的 4 个不同分片，经 `TSTORE` 直接写入目标核收件槽位 `inbox[dst][src]`，单次 `pto::fence()` 保序后对每个目标核的 `inboxCounters[dst]` 调用 `pto::publish`，仅对本核收件计数器 `inboxCounters[src]` 调用 `pto::subscribe(&inboxCounters[src], 4, /*msgb_id=*/0)`，并在等待 `PTORecvMessage(0, ...)` 前重叠本地偏置准备计算：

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

### 4. 单 PE 双线程共享双 MSGB（无线程隔离，`msgb_id` 交叉订阅接收）

每个 PE 拥有 2 个硬件线程（`cfg.threadsPerPe = 2`）并无隔离共享 2 个 MSGB bank（`msgb_id` 取值 `0` 或 `1`）。下例中线程 `tid` 向对端核写入分片后，故意在交叉 bank `rxBank = 1 - tid` 上调用 `pto::subscribe(&syncCounter, 4, rxBank)` 与 `pto::PTORecvMessage(rxBank, ...)`，验证中心化 SA 的 `PTOSendMessage(destination, ...)` 精确投递至 `rxBank` 且任意线程均可接收：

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

## 验证

在仓库根目录通过 `tests/run_cpu.py` 运行集合通信 ST 用例，或直接运行独立验证脚本（同时覆盖常规 CPU-SIM 与 `PTO_CPU_SIM_TARGET_LINX`，并支持 ASan/UBSan 检查）：

```sh
python3 tests/run_cpu.py --testcase linx_msgb --verbose
python3 tests/run_cpu.py --testcase linx_gqm_pubsub --verbose
python3 tests/cpu/test_linx_collective.py --sanitize
```
