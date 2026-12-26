# TWAIT

On CPU-SIM, the default wait blocks until every signal satisfies the requested
predicate, matching the instruction's blocking contract. A test supervisor
should bound the complete process when detecting deadlocks.
`PTO_CPU_SIM_TWAIT_MAX_SPINS=0` also selects this behavior. A positive value
opts into a finite polling budget; exhaustion throws `std::runtime_error`
with the marker `PTO_CPU_SIM_TWAIT_TIMEOUT`, even in release builds. It never
returns success with an unsatisfied predicate.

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

![TWAIT blocking flag wait in the synchronization and notification family](../../../figures/isa/comm_sync_notify.svg)

TWAIT is the consumer-side operation in the synchronization family diagram above: it blocks until the signal flag satisfies the expected condition.

## Introduction

Blocking wait until signal(s) meet comparison condition. Used in conjunction with `TNOTIFY` for flag-based synchronization.

Supports single signal or multi-dimensional signal tensor (up to 5-D, shape derived from GlobalTensor).


## Math Interpretation

Wait (spin) until the following condition is satisfied:

Single signal:

$$ \mathrm{signal} \;\mathtt{cmp}\; \mathrm{cmpValue} $$

Signal tensor (all elements must satisfy):

$$ \forall d_0, d_1, d_2, d_3, d_4: \mathrm{signal}_{d_0, d_1, d_2, d_3, d_4} \;\mathtt{cmp}\; \mathrm{cmpValue} $$

where `cmp` ∈ {`EQ`, `NE`, `GT`, `GE`, `LT`, `LE`}

## C++ Intrinsic

Declared in `include/pto/comm/pto_comm_inst.hpp`:

```cpp
template <typename GlobalSignalData, typename... WaitEvents>
PTO_INST void TWAIT(GlobalSignalData &signalData, int32_t cmpValue, WaitCmp cmp, WaitEvents&... events);
```

### CCU

```cpp
template <CollEngine Engine, typename... Events>
PTO_INST void TWAIT(Signal& signal, int32_t value, WaitCmp cmp, CcuExecContext& ctx, Events&... events);
```

On A5, `TWAIT<CollEngine::CCU>` waits on a local [signal slot](TNOTIFY.md#ccu) with `WaitCmp::EQ` or `WaitCmp::NE`. The writer must be able to make progress independently. A rejected submission or timeout raises a device error.

## Constraints

- **Type constraints**:
    - `GlobalSignalData::DType` must be `int32_t` (32-bit signal).
- **Memory constraints**:
    - `signalData` must point to the current NPU's local GM/HBM address (`__gm__`); a remote NPU writes into it via `TNOTIFY`. "Local" refers to NPU ownership (current NPU's GM vs. a remote NPU's GM), not the CCE address-space qualifier.
- **Shape semantics**:
    - For single signal: Shape is `<1,1,1,1,1>`.
    - For signal tensor: Shape determines the multi-dimensional region (up to 5-D) to wait on. All signals in the tensor must satisfy the condition.
- **Comparison operators** (WaitCmp):
  | Value | Condition |
  |-------|-----------|
  | `EQ` | `signal == cmpValue` |
  | `NE` | `signal != cmpValue` |
  | `GT` | `signal > cmpValue` |
  | `GE` | `signal >= cmpValue` |
  | `LT` | `signal < cmpValue` |
  | `LE` | `signal <= cmpValue` |

## Examples

### Wait for a CCU Event

After a successful submission, construct a `Signal` from `event.recordVA`. Use the AIV `TWAIT` to wait or `TTEST` to poll. Compare a per-request status with `0` using `WaitCmp::NE`. Compare a collective counter with `static_cast<int32_t>(event.seq)` using `WaitCmp::GE` when the sequence fits in a positive `int32_t`.

### Wait for Single Signal

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void wait_for_ready(__gm__ int32_t* local_signal) {
    comm::Signal sig(local_signal);

    // Wait until signal == 1
    comm::TWAIT(sig, 1, comm::WaitCmp::EQ);
}
```

### Wait for Signal Matrix

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

// Wait for signals from a 4x8 dense grid of workers
void wait_worker_grid(__gm__ int32_t* signal_matrix) {
    comm::Signal2D<4, 8> grid(signal_matrix);

    // Wait until all 32 signals == 1
    comm::TWAIT(grid, 1, comm::WaitCmp::EQ);
}
```

### Wait for Counter Threshold

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void wait_for_count(__gm__ int32_t* local_counter, int expected_count) {
    comm::Signal counter(local_counter);

    // Wait until counter >= expected_count
    comm::TWAIT(counter, expected_count, comm::WaitCmp::GE);
}
```

### Producer-Consumer Pattern

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

// Producer: notify when data is ready
void producer(__gm__ int32_t* remote_flag) {
    // ... produce data ...

    comm::Signal flag(remote_flag);
    comm::TNOTIFY(flag, 1, comm::NotifyOp::Set);
}

// Consumer: wait for data
void consumer(__gm__ int32_t* local_flag) {
    comm::Signal flag(local_flag);
    comm::TWAIT(flag, 1, comm::WaitCmp::EQ);

    // ... consume data ...
}
```
