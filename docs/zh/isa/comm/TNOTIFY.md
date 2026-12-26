# TNOTIFY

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

![TNOTIFY 生产者侧标志置位（同步与通知族）](../../../figures/isa/comm_sync_notify.svg)

TNOTIFY 对应上图同步与通知族图中的生产者侧操作：置位 / 递增供 TWAIT 与 TTEST 观测的信号标志。

## 简介

向远端NPU发送标志通知。用于NPU之间的轻量级同步，无需传输大量数据。

## 数学语义

`NotifyOp::Set` 时：

$$\mathrm{signal}^{\mathrm{remote}} = \mathrm{value}$$

`NotifyOp::AtomicAdd` 时：

$$\mathrm{signal}^{\mathrm{remote}} \mathrel{+}= \mathrm{value} \quad (\text{原子操作})$$

## C++内建接口

声明于 `include/pto/comm/pto_comm_inst.hpp`：

```cpp
template <typename GlobalSignalData, typename... WaitEvents>
PTO_INST void TNOTIFY(GlobalSignalData &dstSignalData, int32_t value, NotifyOp op, WaitEvents&... events);
```

### CCU

```cpp
template <CollEngine Engine, typename... Events>
PTO_INST void TNOTIFY(Signal& signal, int32_t value, NotifyOp op, CcuExecContext& ctx, uint32_t peer, Events&... events);
```

A5 上用 `TNOTIFY<CollEngine::CCU>` 写入 `peer` 的信号并等待写入完成。传 `NotifyOp::Set`，写本卡时传本卡 rank。使用独立、已注册且按 8 字节对齐的 HBM 槽，低 32 位保存信号，高 32 位为零。

## 约束

- **类型约束**：
    - `GlobalSignalData::DType` 必须为 `int32_t`（32位信号）。
- **内存约束**：
    - `dstSignalData` 必须指向远端地址（目标NPU）。
    - `dstSignalData` 应4字节对齐。
- **操作语义**：
    - `NotifyOp::Set`：直接存储到远端内存。
    - `NotifyOp::AtomicAdd`：执行硬件原子加。A2/A3 使用 `st_atomic` 指令，Ascend 950 与 A6 使用 `atomicAdd`。

## 示例

### 基础Set通知

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void notify_set(__gm__ int32_t* remote_signal) {
    comm::Signal sig(remote_signal);

    // 将远端信号置为 1
    comm::TNOTIFY(sig, 1, comm::NotifyOp::Set);
}
```

### 原子计数器自增

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void atomic_increment(__gm__ int32_t* remote_counter) {
    comm::Signal counter(remote_counter);

    // 对远端计数器原子加 1
    comm::TNOTIFY(counter, 1, comm::NotifyOp::AtomicAdd);
}
```

### 生产者-消费者模式

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

// 生产者：数据就绪后发送通知
void producer(__gm__ int32_t* remote_flag) {
    // ... 生产数据 ...

    comm::Signal flag(remote_flag);
    comm::TNOTIFY(flag, 1, comm::NotifyOp::Set);
}

// 消费者：等待数据就绪
void consumer(__gm__ int32_t* local_flag) {
    comm::Signal flag(local_flag);
    comm::TWAIT(flag, 1, comm::WaitCmp::EQ);

    // ... 消费数据 ...
}
```
