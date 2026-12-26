# TTEST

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

![TTEST non-blocking flag probe in the synchronization and notification family](../../../figures/isa/comm_sync_notify.svg)

TTEST is the consumer-side operation in the synchronization family diagram above: it probes the signal flag once and returns its status without blocking.

## Introduction

Non-blocking test if signal(s) meet comparison condition. Returns `true` if condition is satisfied, `false` otherwise. Used for polling-based synchronization with timeout or interleaved work.

Supports single signal or multi-dimensional signal tensor (up to 5-D, shape derived from GlobalTensor). For tensor, returns `true` only if ALL signals meet the condition.

## Math Interpretation

Test and return result:

Single signal:

$$ \mathrm{result} = (\mathrm{signal} \;\mathtt{cmp}\; \mathrm{cmpValue}) $$

Signal tensor (all must satisfy):

$$ \mathrm{result} = \bigwedge_{d_0, d_1, d_2, d_3, d_4} (\mathrm{signal}_{d_0, d_1, d_2, d_3, d_4} \;\mathtt{cmp}\; \mathrm{cmpValue}) $$

where `cmp` ∈ {`EQ`, `NE`, `GT`, `GE`, `LT`, `LE`}

## C++ Intrinsic

Declared in `include/pto/comm/pto_comm_inst.hpp`:

```cpp
template <typename GlobalSignalData, typename... WaitEvents>
PTO_INST bool TTEST(GlobalSignalData &signalData, int32_t cmpValue, WaitCmp cmp, WaitEvents&... events);
```

### CCU

```cpp
template <CollEngine Engine, typename... Events>
PTO_INST bool TTEST(Signal& signal, int32_t value, WaitCmp cmp, CcuExecContext& ctx, Events&... events);
```

On A5, `TTEST<CollEngine::CCU>` samples a local [signal slot](TNOTIFY.md#ccu) once and returns the comparison result. It supports `WaitCmp::EQ` and `WaitCmp::NE`. A failure raises a device error.

## Constraints

- **Type constraints**:
    - `GlobalSignalData::DType` must be `int32_t` (32-bit signal).
- **Memory constraints**:
    - `signalData` must point to local address (on current NPU).
- **Return value**:
    - Returns `true` if condition is satisfied, `false` otherwise.
    - For signal tensor, returns `true` only if ALL signals satisfy the condition.
- **Shape semantics**:
    - For single signal: Shape is `<1,1,1,1,1>`.
    - For signal tensor: Shape determines the multi-dimensional region (up to 5-D) to test.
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

### Basic Test

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

bool check_ready(__gm__ int32_t* local_signal) {
    comm::Signal sig(local_signal);

    // Check if signal == 1
    return comm::TTEST(sig, 1, comm::WaitCmp::EQ);
}
```

### Test Signal Matrix

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

// Test if all signals from a 4x8 dense grid of workers are ready
bool check_worker_grid(__gm__ int32_t* signal_matrix) {
    comm::Signal2D<4, 8> grid(signal_matrix);

    // Returns true only if all 32 signals == 1
    return comm::TTEST(grid, 1, comm::WaitCmp::EQ);
}
```

### Polling with Timeout

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

bool poll_with_timeout(__gm__ int32_t* local_signal, int max_iterations) {
    comm::Signal sig(local_signal);

    for (int i = 0; i < max_iterations; ++i) {
        if (comm::TTEST(sig, 1, comm::WaitCmp::EQ)) {
            return true;  // Signal received
        }
        // Could do other work here between polls
    }
    return false;  // Timeout
}
```

### Progress-Based Polling

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void process_with_progress(__gm__ int32_t* local_counter, int expected_count) {
    comm::Signal counter(local_counter);

    while (!comm::TTEST(counter, expected_count, comm::WaitCmp::GE)) {
        // Do some useful work while waiting
        // ...
    }
    // All expected signals received
}
```

### Compare TWAIT vs TTEST

```cpp
#include <pto/comm/pto_comm_inst.hpp>

using namespace pto;

void compare_wait_test(__gm__ int32_t* local_signal) {
    comm::Signal sig(local_signal);

    // Blocking: spins until signal == 1
    comm::TWAIT(sig, 1, comm::WaitCmp::EQ);

    // Non-blocking: returns immediately with result
    bool ready = comm::TTEST(sig, 1, comm::WaitCmp::EQ);
}
```
