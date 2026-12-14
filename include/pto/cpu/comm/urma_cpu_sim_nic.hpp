/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_CPU_COMM_URMA_CPU_SIM_NIC_HPP
#define PTO_CPU_COMM_URMA_CPU_SIM_NIC_HPP

// CPU-SIM stand-in for the URMA NIC.
//
// On real hardware a URMA op (put/get/notify) is fire-and-forget: the core
// fills WQEs into a WQ ring, rings the doorbell, and the NIC asynchronously
// reads the WQEs, performs the DMA, and later writes requested CQEs into the
// CQ ring that the shared completion logic (WaitForUrmaCqe / UrmaPollCqAt)
// polls. None of that NIC behaviour exists on CPU-SIM (no device, no DMA
// engine), so the completion logic relies on the simulated NIC to supply CQEs.
//
// This file supplies the missing NIC as a CPU-side simulation. The drain core
// (CpuSimUrmaDrainNIC) lives in urma_queue_access.hpp under __CPU_SIM so the
// shared engine can call it from its AivSelf ring-backpressure points: when a post
// would fill the WQ/CQ ring, the engine lets the simulated NIC consume the
// WQEs committed so far instead of waiting for an asynchronous completion that
// can never arrive. The CPU-side TPut/TGet wrappers additionally call
// CpuSimUrmaDrainPublishedPeer after submission, so any published WQEs still
// queued are drained before Wait/Test can run.
//
// The drain walks exactly the WQEs the core committed, performs the copy the
// NIC would have done (WRITE local->remote, READ remote->local, FAA
// signal-add), and writes a CQE when the SQE requests one, with the owner bit
// flipped to match what the consumer expects.
//
// The simulated NIC is a faithful reader of the shared ring format: it derives
// the SQE/SGE layout, remote address, BB/CQE accounting and owner-bit rule from
// the same urma_types.hpp structures the shared engine uses, so it stays in
// lockstep with the real wire format. This file is CPU-only (#ifdef __CPU_SIM)
// and is NOT compiled on NPU.

// Ring mechanics used below (producer/consumer convention):
//   WQ (send work queue): the CORE is the producer and the NIC is the
//       consumer. WQEs live in a ring of wq->depth slots; each slot is a BB
//       (basic block) of 2^wq->wqeShiftSize bytes. An SQE and its SGEs may span
//       several BBs. The simulated NIC's consumption frontier is
//       cq->simExecutedBb (next BB to execute); the core's published frontier
//       is wq->bbProducer. Draining executes the published region
//       [simExecutedBb, targetBb). Note this is a BB counter, not a WQE counter:
//       an FAA WQE spans 2 BBs but can produce one CQE. SQ slots are reclaimed
//       through the last completed CQE.
//   CQ (completion queue): the NIC is the producer and the CORE is the
//       consumer. CQEs live in a ring of cq->depth slots of
//       2^cq->cqeShiftSize bytes. cq->simProducedCqe is the next CQE sequence
//       to produce. The AivSelf consumer starts at cq->completedCqe and checks
//       each CQE's owner bit. The ready owner bit is 1 for the first cq->depth
//       CQEs, 0 for the next cq->depth, and so on, flipping every wrap of the
//       ring. In ExternalPoller mode the external poller advances both tails
//       and rings the CQ doorbell.

#ifdef __CPU_SIM

#include "pto/comm/async_common/async_types.hpp"
#include "pto/comm/async/urma/urma_types.hpp"
#ifdef PTO_URMA_SUPPORTED
#include "pto/comm/async/urma/urma_async_intrin.hpp"
#endif

namespace pto {
namespace comm {
namespace urma {
namespace detail {

AICORE inline bool CpuSimUrmaDrainPublishedPeer(const AsyncSession& session, uint32_t peer)
{
    if (!ValidateUrmaSession(session, peer)) {
        return true;
    }
    for (uint32_t slot = 0U; slot < session.cfg.urma.qpCount; ++slot) {
        const uint32_t jetty = session.qpIdxBase + slot;
        __gm__ UrmaWQCtx* wq = GetWqContextAt(session, peer, jetty);
        __gm__ UrmaCqCtx* cq = GetCqContextAt(session, peer, jetty);
        if (!CpuSimUrmaDrainNIC(session, peer, jetty, wq, cq, wq->bbProducer)) {
            return false;
        }
    }
    return true;
}

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // __CPU_SIM
#endif // PTO_CPU_COMM_URMA_CPU_SIM_NIC_HPP
