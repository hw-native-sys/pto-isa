/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_COMM_TYPES_HPP
#define PTO_COMM_COMM_TYPES_HPP

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "pto/common/debug.h"
#include "pto/common/type.hpp"
#include "pto/common/pto_tile.hpp"
#include "pto/comm/async/urma/urma_types.hpp"
#include "pto/comm/dma_engine.hpp"
#include "pto/comm/rdma_backend.hpp"

namespace pto {
namespace comm {

// ============================================================================
// ParallelGroup: Groups GlobalTensors participating in collective communication
//
// Notes:
// - This is a lightweight "view" wrapper: no dynamic memory allocation on
//   device side, avoiding unsupported containers like std::vector.
// - Each element in the group typically represents "the GlobalTensor view
//   for that team rank" (usually mapped to world rank via SetRank).
// - `tensors` points to an array of GlobalData objects (not pointers).
// ============================================================================

template <typename GlobalData>
struct ParallelGroup {
    using value_type = GlobalData; // Type alias for type traits

    GlobalData* tensors{nullptr}; // Points to external array of GlobalData objects
    int nranks{0};
    int rootIdx{-1};

    constexpr ParallelGroup() = default;

    // Constructor: takes array of GlobalData objects
    AICORE constexpr ParallelGroup(GlobalData* tensorArray, int size, int root)
        : tensors(tensorArray), nranks(size), rootIdx(root)
    {}

    // Factory function (recommended).
    // rootIdx: the index of the root rank in the group (not the caller's own rank).
    // All ranks in the group must pass the same rootIdx value.
    AICORE static constexpr ParallelGroup Create(GlobalData* tensorArray, int size, int rootIdx)
    {
        return ParallelGroup(tensorArray, size, rootIdx);
    }

    AICORE constexpr int GetRootIdx() const { return rootIdx; }
    AICORE constexpr int GetSize() const { return nranks; }
    AICORE constexpr bool empty() const { return nranks == 0; }

    AICORE constexpr GlobalData& operator[](int teamRank)
    {
        PTO_ASSERT(teamRank >= 0 && teamRank < nranks, "ParallelGroup: teamRank out of bounds");
        return tensors[teamRank];
    }
    AICORE constexpr const GlobalData& operator[](int teamRank) const
    {
        PTO_ASSERT(teamRank >= 0 && teamRank < nranks, "ParallelGroup: teamRank out of bounds");
        return tensors[teamRank];
    }
};

// Type traits: Extract GlobalData type from ParallelGroup<GlobalData>
template <typename T>
struct ParallelGroupTraits {
    static_assert(std::is_same_v<T, void>, "ParallelGroupTraits: T must be ParallelGroup<GlobalData>");
};

template <typename GlobalData>
struct ParallelGroupTraits<ParallelGroup<GlobalData>> {
    using GlobalDataType = GlobalData;
};

// ============================================================================
// NotifyOp: Notification operation type for TNOTIFY
// ============================================================================

enum class NotifyOp : uint8_t {
    AtomicAdd = 0, // Atomic add operation
    Set = 1,       // Direct set operation
};

// Controls whether an asynchronous transfer is published immediately, staged,
// or staged and then published. The mode lives in AsyncSession so instruction
// signatures remain unchanged and future asynchronous GET batching can reuse it.
enum class AsyncSubmitMode : uint8_t {
    IMMEDIATE = 0,
    DEFER = 1,
    DEFER_AND_SUBMIT = 2,
};

// ============================================================================
// WaitCmp: Comparison operators for signal wait/test operations
// ============================================================================

enum class WaitCmp : uint8_t {
    EQ = 0, // Equal
    NE = 1, // Not equal
    GT = 2, // Greater than
    GE = 3, // Greater than or equal to
    LT = 4, // Less than
    LE = 5, // Less than or equal to
};

// ============================================================================
// ReduceOp: Reduction operators for TREDUCE
// ============================================================================

enum class ReduceOp : uint8_t {
    Sum = 0, // Element-wise sum
    Max = 1, // Element-wise maximum
    Min = 2, // Element-wise minimum
};

// ============================================================================
// CollEngine: Backend engine selector for collective instructions
//   AIV  — default tile-based path (TLOAD + compute + TSTORE)
//   CCU  — AIV triggers CKE gate, CCU hardware performs the collective
// ============================================================================

enum class CollEngine : uint8_t {
    AIV = 0,
    CCU = 1,
};

// ============================================================================
// CcuInputSource: Selects who is responsible for writing the CCU input HBM.
//
//   HostManaged — Host (e.g. aclrtMemcpy / a prior op) has already populated
//                 parallelGroup[selfIdx]; the AIV trigger kernel only doorbells
//                 the CKE gate. accTileData / recvTileData are not consumed by
//                 the CCU IMPL. This is the legacy behaviour.
//
//   AivStored  — The AIV trigger kernel carries this rank's partial in
//                accTileData. The CCU IMPL TSTOREs it into
//                parallelGroup[selfIdx] (== host-registered inputAddr VA),
//                pipe_barrier(PIPE_MTE3)s, then doorbells. This enables
//                AIV-fused collectives: previous AIV stage → accTile →
//                CCU reduce → outputAddr, all without host memcpy.
// ============================================================================

enum class CcuInputSource : uint8_t {
    HostManaged = 0,
    AivStored = 1,
};

// ============================================================================
// CcuTriggerContext: Opaque context passed from host to AIV kernel for CCU path.
// Populate the gate address and mask from the descriptor returned by LaunchCcu.
//
// `selfIdx` and `inputSource` are only consulted by the CCU IMPL when
// `inputSource == AivStored`; HostManaged callers may leave them at default.
// ============================================================================

struct CcuTriggerContext {
    uint64_t ckeSlotVA{0};                                   // CKE slot VA from rtGetDevResAddress(dieId, ckeId)
    uint32_t mask{0};                                        // 16-bit CKE trigger mask
    uint32_t selfIdx{0};                                     // This rank's index inside the ParallelGroup
    CcuInputSource inputSource{CcuInputSource::HostManaged}; // Who fills CCU's input HBM
};

// ============================================================================
// AsyncEvent: Returned by TPUT_ASYNC / TGET_ASYNC for asynchronous DMA
// ============================================================================

struct AsyncSession;

// ============================================================================
// Completion records: what a non-AICore consumer reads to decide whether an
// async transfer finished. The producer computes `addr` and `expected` so the
// consumer never re-derives a backend's queue layout; `kind` selects the
// predicate, at NIC granularity because two NICs disagree on CQE layout.
// ============================================================================

enum class CompletionKind : uint32_t {
    SDMA_POST_DONE = 1,   // *(uint64*)addr >= expected
    URMA_CQE_DW0 = 2,     // owner@dw0[2] == expected, status/substatus clear
    RDMA_HNS1825_CQE = 3, // owner@dw0[31] == expected, opcode@dw1[31:27] valid
    RDMA_IN_DIE_CQE = 4,  // owner@dw0[7] == expected, status@dw0[15:8] clear
};

struct AsyncCompletionRecord {
    __gm__ uint8_t* addr{nullptr};
    uint64_t expected{0};
    CompletionKind kind{CompletionKind::SDMA_POST_DONE};
};

// CompletionRecordCount returns this sentinel when a non-zero event handle cannot be
// resolved into a complete set of records. Zero is reserved for an empty event.
constexpr uint32_t kCompletionRecordCountError = UINT32_MAX;

static_assert(std::is_standard_layout_v<AsyncCompletionRecord>);
static_assert(sizeof(AsyncCompletionRecord) == 24U);
static_assert(alignof(AsyncCompletionRecord) == alignof(uint64_t));
static_assert(offsetof(AsyncCompletionRecord, addr) == 0U);
static_assert(offsetof(AsyncCompletionRecord, expected) == 8U);
static_assert(offsetof(AsyncCompletionRecord, kind) == 16U);

struct AsyncEvent {
    uint64_t handle{0};
    DmaEngine engine{DmaEngine::SDMA};
    uint32_t urmaTargetCqe{0};

    uint32_t urmaTargetBbPerJetty[urma::kUrmaMaxJettiesPerCore]{};
    uint32_t urmaTargetCqePerJetty[urma::kUrmaMaxJettiesPerCore]{};
    uint16_t urmaJettyBase{0};
    uint16_t urmaJettyCount{0};
    bool postFailed{false};
#if defined(__COSTMODEL)
    bool costmodelSimulated{false};
#endif
    uint8_t urmaActiveSlotMask{0};
    // Private-JFC completion-record ranges include every CQE in (begin, target], including sequence wrap.
    uint32_t urmaBeginCqePerJetty[urma::kUrmaMaxJettiesPerCore]{};

    AICORE constexpr AsyncEvent() = default;
    AICORE constexpr AsyncEvent(uint64_t h, DmaEngine e, uint32_t targetCqe = 0U)
        : handle(h), engine(e), urmaTargetCqe(targetCqe)
    {}
    AICORE constexpr bool valid() const { return handle != 0U; }

    AICORE static AsyncEvent Failed(DmaEngine e)
    {
        AsyncEvent event{};
        event.engine = e;
        event.postFailed = true;
        return event;
    }

    PTO_INTERNAL bool Wait(const AsyncSession& session) const;
    PTO_INTERNAL bool Test(const AsyncSession& session) const;

    // How many completion records this event publishes, and the idx-th one. A consumer that cannot
    // run device intrinsics reads `addr` and compares against `expected` per `kind`; the producer
    // has already resolved the backend's queue layout, so none is re-derived downstream.
    // CompletionRecordCount returns 0 only for handle == 0. For a non-zero handle, it returns
    // kCompletionRecordCountError if the session, handle, or any record cannot be resolved. A
    // consumer must treat that sentinel as an error rather than as an empty event. CompletionRecordAt
    // returns an empty record (addr == nullptr) when the requested record cannot be resolved.
    // A non-empty shared-JFC URMA event exposes no records: Count returns the error sentinel and At is empty.
    PTO_INTERNAL uint32_t CompletionRecordCount(const AsyncSession& session) const;
    PTO_INTERNAL AsyncCompletionRecord CompletionRecordAt(const AsyncSession& session, uint32_t idx) const;
};

// ============================================================================
// Signal: Scalar signal (1 element, fully static)
//
// Equivalent to:
//   GlobalTensor<int32_t, Shape<1,1,1,1,1>, Stride<1,1,1,1,1>, Layout::ND>
//
// Usage:
//   comm::Signal sig(ptr);
// ============================================================================

using Signal = GlobalTensor<int32_t, Shape<1, 1, 1, 1, 1>, Stride<1, 1, 1, 1, 1>, Layout::ND>;

// GlobalSignal: alias for GlobalTensor, used by signal-related instructions
template <typename Element_, typename Shape_, typename Stride_, Layout Layout_ = Layout::ND>
using GlobalSignal = GlobalTensor<Element_, Shape_, Stride_, Layout_>;

// ============================================================================
// Signal2D: 2D signal matrix with compile-time shape
//
// Dense case:     stride auto-derived from shape (DIM_3 stride = Cols).
// Sub-region:     pass a custom stride for views into a larger signal grid.
//
// Usage:
//   // Dense 4x8 grid (stride auto = 8)
//   comm::Signal2D<4, 8> grid(ptr);
//
//   // Sub-region 4x8 from a 128-col grid (stride = 128)
//   comm::Signal2D<4, 8> sub(ptr + offset, 128);
// ============================================================================

template <int Rows, int Cols>
struct Signal2D : public GlobalTensor<int32_t, Shape<1, 1, 1, Rows, Cols>, Stride<1, 1, 1, DYNAMIC, 1>, Layout::ND> {
private:
    using Base = GlobalTensor<int32_t, Shape<1, 1, 1, Rows, Cols>, Stride<1, 1, 1, DYNAMIC, 1>, Layout::ND>;

public:
    // Dense constructor: stride = Cols (contiguous layout)
    PTO_INTERNAL Signal2D(typename Base::DType* ptr) : Base(ptr, typename Base::Shape{}, typename Base::Stride{Cols}) {}

    // Strided constructor: custom DIM_3 stride for sub-region views
    PTO_INTERNAL Signal2D(typename Base::DType* ptr, int stride)
        : Base(ptr, typename Base::Shape{}, typename Base::Stride{stride})
    {}
};

} // namespace comm
} // namespace pto

#endif // PTO_COMM_COMM_TYPES_HPP
