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
| `pto::PTORecvMessage` | `(T& payload)`<br>`(T& payload, MsgWaitPolicy policy)`<br>`(T& payload, Pred&& accept)`<br>`(T& payload, Pred&& accept, MsgWaitPolicy policy)` | 从当前 worker 的 MSGB 接收 bank 认领并解包消息：无 `policy` 重载为单次非阻塞尝试；带 `MsgWaitPolicy::WaitEvent`（通过 `BWE` 事件睡眠唤醒）或 `MsgWaitPolicy::Spin` 重载仅在 `LINX_MSGB_EMPTY` 时持续等待，非 `EMPTY` 错误立即返回；在执行 `ACK` 前先校验可选静态标签 `T::kMsgTag` 与谓词 `accept(candidate)`，不匹配时执行 `RXRELEASE` 保留原消息不丢失 |
| `pto::VerifyMessageTags<Ts...>()` | `consteval bool VerifyMessageTags()` | 编译期校验多路复用消息集合的标签成员存在性、宽度一致性与值唯一性 |
| `pto::publish` | `gqm::Status publish(uintptr_t counter)`<br>`gqm::Status publish(T* counter)` | 向 SA 计数器实例地址 `counter` 发起一次发布请求；底层通过 Block ISA 层 `GQMST16B(counter, GQM_PUSH, ...)` 入队，不在用户侧暴露 `sa_op` |
| `pto::subscribe` | `gqm::Status subscribe(uintptr_t counter, uint16_t threshold)`<br>`gqm::Status subscribe(T* counter, uint16_t threshold)` | 向 SA 计数器实例地址 `counter` 注册当前 worker 的阈值订阅请求（达到 `threshold` 次可见发布后触发通知）；底层自动读取本端 `MSGB_ENDPOINT` 并经 `GQMST16B` 入队，不在用户侧暴露 `sa_op` 或 `notify_endpoint` |
| `pto::fence` | `void fence<Pred = 2, Succ = 6>()`<br>`void fence(unsigned pred, unsigned succ)` | 与 `SYNC_CORE()` 同指令层级的访存保序接口，内部封装 `FENCE.D` / `DSB`（顺序位：`0x1` 读、`0x2` 写、`0x4` 设备/GQM）；默认 `pto::fence()` 生成 `fence.d 2, 6`，保证前序 `TSTORE` 写入完成后再执行后续 GQM `publish`；`pto::fence<3, 7>()` 等价于完整 `DSB` |
| `pto::SYNC_CORE` | `void SYNC_CORE()` | 核内多 PE 协同屏障（与 `pto::fence` 同指令层级） |
| `pto::SaCounter` | `using SaCounter = SaCounterStorage<64>` | 64B 对齐的 SA 计数器实例（含预初始化 64B `QUEUE_DESC` 与 8B 请求环），可直接取地址传入 `pto::publish(&counter)` / `pto::subscribe(&counter, threshold)`，亦支持通过 `pto::sa_counter_init` / `pto::sa_counter_destroy` 动态复用 |
| `pto::SyncNotifyMessage` | `struct SyncNotifyMessage { tag, counter, reserved; matches(expected); }` | 中心化 SA 自动调用 `pto::PTOSendMessage` 与订阅端 `pto::PTORecvMessage` 共用的固定 3 字（24B）通知结构体：`[0x47514d53594e4301, counter, 0]` |

## CPU 后端核心机制

1. **MSGB 单槽 Bank 与 Claim-Verify-ACK-Release 状态机**：每个 `(core, pe, acr, slot)` 对应独立的架构级单槽接收队列与快照寄存器组。发送端在目标槽位未释放时收到 `LINX_MSGB_BUSY`，由 `pto::PTOSendMessage` 自动自旋退避；接收端在 `pto::PTORecvMessage` 中通过 `RXCLAIM` 获取消息快照，完成 `kMsgTag` 与谓词校验后才写入 `MSGB_ACK` 消费消息并执行 `RXRELEASE`，随后唤醒等待队列或触发待投递通知。
2. **中心化 SA（Sync Agent）发布-订阅范式**：CPU 后端 `CollectiveFabric` 维护中心化 SA 状态机，记录所有活跃 `subscribe` 条目 `(worker, counter, threshold)`。每次 `pto::publish(counter)` 入队时，SA 先校验生产核是否已通过 `pto::fence` 提交前序 `TSTORE` 写保序凭据（未保序的脏写发布会被拒绝，延迟见序模式下等待写凭据对全局可见后才推进计数）。当 `counter` 计数值达到订阅条目的 `threshold` 时，中心化 SA **自动切换至服务上下文并调用 `pto::PTOSendMessage(subscriber_endpoint, SyncNotifyMessage)`** 向所有达标订阅 worker 发送通知，无需用户手动触发任何 SA 轮询函数。

## 多核集合通信参考示例

以下示例均基于 **`TSTORE` + `pto::fence` + `pto::publish` + `pto::subscribe` + `pto::PTORecvMessage`** 标准时序组合（保存为 `.cpp` 后使用 `g++-15 -std=c++23 -O2 -pthread -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -I include <file>.cpp -o <bin>` 编译运行）。

### 1. 多核 `AllGather`（4 核分片汇聚）

每个核通过 `TSTORE` 将本核 `1 x 32` 分片写入共享汇聚缓冲区对应槽位，执行 `pto::fence()` 后调用 `pto::publish(&gatherCounter)` 与 `pto::subscribe(&gatherCounter, 4)`；中心化 SA 在 4 个分片全部就绪后自动通过 `PTOSendMessage` 广播通知，各核经 `pto::PTORecvMessage` 唤醒后通过 `TLOAD` 读取完整 `[4 x 32]` 张量：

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
            subscribe(&gatherCounter, kCores);

            SyncNotifyMessage notice{};
            PTORecvMessage(
                notice, [&](const SyncNotifyMessage& m) { return m.matches(&gatherCounter); },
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

每个核持有 `[4 x 32]` 输入张量：第一阶段（Reduce-Scatter）将 4 个分区经 `TSTORE` 写入各分区归属核的暂存槽位，单次 `pto::fence()` 保序后对 4 个分区计数器执行 `pto::publish(&scatterCounters[owner])`，并订阅本核负责的分区计数器 `pto::subscribe(&scatterCounters[core], 4)`，经 `PTORecvMessage` 收到通知后用 `TLOAD` + `TADD` 完成本分区归约；第二阶段（AllGather）将归约后的分区 `TSTORE` 至全局结果区并再次通过 `fence` + `publish` + `subscribe` + `PTORecvMessage` 同步：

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
            subscribe(&scatterCounters[core], kCores);

            SyncNotifyMessage scatterNotice{};
            PTORecvMessage(
                scatterNotice, [&](const SyncNotifyMessage& m) { return m.matches(&scatterCounters[core]); },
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
            subscribe(&gatherCounter, kCores);

            SyncNotifyMessage gatherNotice{};
            PTORecvMessage(
                gatherNotice, [&](const SyncNotifyMessage& m) { return m.matches(&gatherCounter); },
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

核 `src` 持有发往核 `dst = 0..3` 的 4 个不同分片，经 `TSTORE` 直接写入目标核收件槽位 `inbox[dst][src]`，单次 `pto::fence()` 保序后对每个目标核的 `inboxCounters[dst]` 调用 `pto::publish`，仅对本核收件计数器 `inboxCounters[src]` 调用 `pto::subscribe(&inboxCounters[src], 4)`，并在等待 `PTORecvMessage` 前重叠本地偏置准备计算：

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
            subscribe(&inboxCounters[core], kCores);

            // Overlap local bias preparation while waiting on SA notification
            std::array<float, kCols> biasData{};
            biasData.fill(1.0f);
            RowTile biasTile;
            TLOAD(biasTile, global_tensor<const float, RowMajor<1, kCols>>(biasData.data()));

            SyncNotifyMessage notice{};
            PTORecvMessage(
                notice, [&](const SyncNotifyMessage& m) { return m.matches(&inboxCounters[core]); },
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

## 验证

在仓库根目录通过 `tests/run_cpu.py` 运行集合通信 ST 用例，或直接运行独立验证脚本（同时覆盖常规 CPU-SIM 与 `PTO_CPU_SIM_TARGET_LINX`，并支持 ASan/UBSan 检查）：

```sh
python3 tests/run_cpu.py --testcase linx_msgb --verbose
python3 tests/run_cpu.py --testcase linx_gqm_pubsub --verbose
python3 tests/cpu/test_linx_collective.py --sanitize
```
