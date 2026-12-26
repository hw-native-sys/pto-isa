# TWAIT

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

![TWAIT 阻塞式标志等待（同步与通知族）](../../../figures/isa/comm_sync_notify.svg)

TWAIT 对应上图同步与通知族图中的消费者侧操作：阻塞直到信号标志满足预期条件。

## 简介

自旋等待，直到信号满足比较条件。与 `TNOTIFY` 配合使用，实现基于标志的同步。

支持单个信号或多维信号tensor（最高5维，形状由GlobalSignalData决定）。

## 数学语义

自旋等待，直到以下条件满足：

单个信号：

$$\mathrm{signal} \;\mathtt{cmp}\; \mathrm{cmpValue}$$

信号tensor（所有元素均须满足）：

$$\forall d_0, d_1, d_2, d_3, d_4: \mathrm{signal}_{d_0, d_1, d_2, d_3, d_4} \;\mathtt{cmp}\; \mathrm{cmpValue}$$

其中 `cmp` ∈ {`EQ`， `NE`， `GT`， `GE`， `LT`， `LE`}

## C++内建接口

声明于 `include/pto/comm/pto_comm_inst.hpp`：

```cpp
template <typename GlobalSignalData, typename... WaitEvents>
PTO_INST void TWAIT(GlobalSignalData &signalData, int32_t cmpValue, WaitCmp cmp, WaitEvents&... events);
```

### CCU

```cpp
template <CollEngine Engine, typename... Events>
PTO_INST void TWAIT(Signal& signal, int32_t value, WaitCmp cmp, CcuExecContext& ctx, Events&... events);
```

A5 上用 `TWAIT<CollEngine::CCU>` 等待本卡 [信号槽](TNOTIFY.md#ccu)，支持 `WaitCmp::EQ` 和 `WaitCmp::NE`。写信号的操作须能独立推进。提交失败或等待超时会触发设备错误。

## 约束

- **类型约束**：
    - `GlobalSignalData::DType` 必须为 `int32_t`（32位信号）。
- **内存约束**：
    - `signalData` 必须指向当前NPU本地的GM/HBM地址（`__gm__`），远端NPU通过 `TNOTIFY` 写入该地址。"本地"指NPU归属（当前NPU的GM vs远端NPU的GM），而非CCE地址空间修饰符。
- **形状语义**：
    - 单个信号：形状为 `<1,1,1,1,1>`。
    - 信号tensor：形状决定要等待的多维区域（最高5维）。tensor中所有信号必须满足条件。
- **比较运算符**（WaitCmp）：

  | 值 | 条件 |
  |-------|--------|
  | `EQ` | `signal == cmpValue` |
  | `NE` | `signal != cmpValue` |
  | `GT` | `signal > cmpValue` |
  | `GE` | `signal >= cmpValue` |
  | `LT` | `signal < cmpValue` |
  | `LE` | `signal <= cmpValue` |

## 示例

### 等待 CCU 完成信号

提交成功后，用 `event.recordVA` 构造 `Signal`。用 AIV `TWAIT` 等待，或用 AIV `TTEST` 查询。单请求的状态用 `WaitCmp::NE` 比较 `0`。集合完成计数用 `WaitCmp::GE` 比较 `static_cast<int32_t>(event.seq)`，序号须能用正的 `int32_t` 表示。

### 等待单个信号

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void wait_for_ready(__gm__ int32_t* local_signal) {
    comm::Signal sig(local_signal);

    // 等待 signal == 1
    comm::TWAIT(sig, 1, comm::WaitCmp::EQ);
}
```

### 等待信号矩阵

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

// 等待 4x8 网格中所有 worker 的信号就绪
void wait_worker_grid(__gm__ int32_t* signal_matrix) {
    comm::Signal2D<4, 8> grid(signal_matrix);

    // 等待所有 32 个信号均为 1
    comm::TWAIT(grid, 1, comm::WaitCmp::EQ);
}
```

### 等待计数器阈值

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void wait_for_count(__gm__ int32_t* local_counter, int expected_count) {
    comm::Signal counter(local_counter);

    // 等待 counter >= expected_count
    comm::TWAIT(counter, expected_count, comm::WaitCmp::GE);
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
