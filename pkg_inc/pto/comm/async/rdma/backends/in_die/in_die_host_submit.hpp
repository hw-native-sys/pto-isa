/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_RDMA_IN_DIE_HOST_SUBMIT_HPP
#define PTO_COMM_RDMA_IN_DIE_HOST_SUBMIT_HPP

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "pto/comm/async/rdma/backends/in_die/in_die_connection.hpp"

#if __has_include(<rdma_lite.h>) && __has_include(<rdma_lite_common.h>) && __has_include(<runtime/rt_external_mem.h>)
#include <rdma_lite.h>
#include <runtime/rt_external_mem.h>
#define PTO_IN_DIE_HAS_LITE_CQ 1
#endif

namespace pto::comm::rdma::in_die {

#ifdef PTO_IN_DIE_HAS_LITE_CQ
struct HostHccpApi {
    decltype(&::RaQpCreateWithAttrs) create = Api().Find<decltype(create)>("RaQpCreateWithAttrs");
    decltype(&::RaRdevGetSupportLite) lite = Api().Find<decltype(lite)>("RaRdevGetSupportLite");
    decltype(&::RaSendNormalWrlist) post = Api().Find<decltype(post)>("RaSendNormalWrlist");
    decltype(&::RaPollCq) poll = Api().Find<decltype(poll)>("RaPollCq");
};

inline const HostHccpApi& HostApi()
{
    static const HostHccpApi api;
    return api;
}
#endif

class HostQueues {
public:
    static bool Available(void* device)
    {
#ifdef PTO_IN_DIE_HAS_LITE_CQ
        int lite = 0;
        return HostApi().create && HostApi().poll && HostApi().post && HostApi().lite && Doorbell() &&
               Checked("RaRdevGetSupportLite", HostApi().lite(device, &lite)) && lite > 0;
#else
        (void)device;
        return false;
#endif
    }

    static bool CreateQp(void* device, Connection& link)
    {
#ifdef PTO_IN_DIE_HAS_LITE_CQ
        QpExtAttrs attrs{};
        attrs.version = 1;
        attrs.qpMode = HCCP_RDMA_OP_MODE_EXT;
        attrs.cqAttr.sendCqDepth = attrs.qpAttr.cap.max_send_wr = 128;
        attrs.cqAttr.recvCqDepth = attrs.qpAttr.cap.max_recv_wr = 128;
        attrs.qpAttr.cap.max_send_sge = attrs.qpAttr.cap.max_recv_sge = 1;
        attrs.qpAttr.qp_type = IBV_QPT_RC;
        if (!Checked("RaQpCreateWithAttrs", HostApi().create(device, &attrs, &link.qp)) || !link.qp) {
            return false;
        }
        QosAttr qos{};
        qos.tc = GetEnvU8("HCCL_RDMA_TC", 132, 255, true);
        qos.sl = GetEnvU8("HCCL_RDMA_SL", 4, 7, false);
        uint64_t unused = 0;
        // An empty send CQ returns zero only on a Lite-mapped QP.
        return Checked("RaSetQpAttrQos", Api().RaSetQpAttrQos(link.qp, &qos)) && PollOne(link.qp, unused) == 0;
#else
        (void)device;
        (void)link;
        return false;
#endif
    }

    bool Init(void* stream, uint32_t rank, const std::vector<Connection>& links, std::vector<RdmaMemInfo> memory)
    {
        const uint32_t count = static_cast<uint32_t>(memory.size());
        if (!stream || rank >= count) {
            return false;
        }
        // Disjoint queue tags reject an event from another communication domain.
        static std::atomic<uint64_t> nextTag{1};
        const uint64_t first = nextTag.fetch_add(count, std::memory_order_relaxed);
        if (first + count > (1ULL << (64 - kSequenceBits))) {
            return false;
        }
        firstTag_ = first;
        rank_ = rank;
        stream_ = stream;
        memory_ = std::move(memory);
        peers_.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            if (i != rank) {
                peers_[i].qp = links[i].qp;
            }
        }
        return true;
    }

    const std::vector<RdmaMemInfo>& Windows() const { return memory_; }

    // Zero bytes are a completed no-op after checking the view and the peer.
    bool Post(uint32_t peer, uint64_t local, uint64_t remote, uint64_t bytes, bool write, uint64_t& handle)
    {
        if (peer >= peers_.size() || peer == rank_ || !Contains(memory_[rank_], local, bytes) ||
            !Contains(memory_[peer], remote, bytes) || bytes > 0x7fffffffU) {
            return false;
        }
        if (bytes == 0) {
            handle = 0;
            return true;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        auto& queue = peers_[peer];
        if (!Progress(peer, queue) || queue.posted == kSequenceMask) {
            return false;
        }
        WrInfo wr{};
        wr.wrId = Token(peer, queue.posted + 1);
        wr.sendFlags = RA_SEND_SIGNALED;
        wr.op = write ? RA_WR_RDMA_WRITE : RA_WR_RDMA_READ;
        wr.memList = {local, static_cast<uint32_t>(bytes), memory_[rank_].lkey};
        wr.dstAddr = remote;
        wr.rkey = memory_[peer].rkey;
        SendWrRsp response{};
#ifdef PTO_IN_DIE_HAS_LITE_CQ
        unsigned posted = 0;
        const int ret = HostApi().post(queue.qp, &wr, &response, 1, &posted);
        if (!Checked("RaSendNormalWrlist", ret) || posted != 1) {
            queue.failed = posted != 0;
            return false;
        }
#else
        return false;
#endif
        ++queue.posted;
        if (!Ring(response, stream_)) {
            // An un-rung WQE must never be exposed by a later doorbell.
            queue.failed = true;
            return false;
        }
        handle = wr.wrId;
        return true;
    }

    bool Complete(uint64_t handle, bool wait)
    {
        const uint64_t tag = handle >> kSequenceBits;
        const uint64_t sequence = handle & kSequenceMask;
        if (tag < firstTag_ || tag - firstTag_ >= peers_.size() || !sequence) {
            return false;
        }
        const uint32_t peer = static_cast<uint32_t>(tag - firstTag_);
        const auto deadline = Clock::now() + kCompletionTimeout;
        do {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                auto& queue = peers_[peer];
                if (sequence > queue.posted) {
                    return false;
                }
                Progress(peer, queue);
                if (sequence <= queue.completed) {
                    return true;
                }
                if (queue.failed || !wait) {
                    return false;
                }
            }
            std::this_thread::yield();
        } while (Clock::now() < deadline);
        PTO_HOST_LOG_ERROR("RDMA", "Host CQ wait timed out for peer " << peer << ", wrId " << handle);
        return false;
    }

    bool SynchronizeDoorbells()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            // Each WR is signaled. Its successful CQE confirms that the doorbell reached the NIC.
            if (std::all_of(peers_.begin(), peers_.end(), [](const Peer& peer) {
                    return !peer.failed && peer.completed == peer.posted;
                })) {
                return true;
            }
        }
        return Checked("aclrtSynchronizeStream", aclrtSynchronizeStream(stream_));
    }

private:
    static constexpr std::chrono::seconds kCompletionTimeout{35};
    static constexpr unsigned kSequenceBits = 40;
    static constexpr uint64_t kSequenceMask = (1ULL << kSequenceBits) - 1;

    struct Peer {
        void* qp{nullptr};
        uint64_t posted{0};
        uint64_t completed{0};
        bool failed{false};
    };

    static bool Contains(const RdmaMemInfo& mr, uint64_t addr, uint64_t bytes)
    {
        return addr >= mr.addr && bytes <= mr.size && addr - mr.addr <= mr.size - bytes;
    }

    uint64_t Token(uint32_t peer, uint64_t sequence) const { return ((firstTag_ + peer) << kSequenceBits) | sequence; }

#ifdef PTO_IN_DIE_HAS_LITE_CQ
    static auto Doorbell() -> decltype(&::rtRDMADBSend)
    {
        static void* runtime = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
        static auto send =
            runtime ? reinterpret_cast<decltype(&::rtRDMADBSend)>(dlsym(runtime, "rtRDMADBSend")) : nullptr;
        return send;
    }
#endif

    static bool Ring(const SendWrRsp& response, void* stream)
    {
#ifdef PTO_IN_DIE_HAS_LITE_CQ
        return Checked("rtRDMADBSend", Doorbell()(response.db.dbIndex, response.db.dbInfo, stream));
#else
        (void)response;
        (void)stream;
        return false;
#endif
    }

    static int PollOne(void* qp, uint64_t& completed)
    {
#ifdef PTO_IN_DIE_HAS_LITE_CQ
        rdma_lite_wc_v2 wc{};
        const int ret = HostApi().poll(qp, true, 1, &wc);
        if (ret == 1 && wc.wc.status == RDMA_LITE_WC_SUCCESS) {
            completed = wc.wc.wr_id;
            return 1;
        }
        if (ret != 0) {
            PTO_HOST_LOG_ERROR(
                "RDMA", "RaPollCq rc " << ret << ", wrId " << wc.wc.wr_id << ", status " << wc.wc.status);
            return -1;
        }
        return 0;
#else
        (void)qp;
        (void)completed;
        return -1;
#endif
    }

    // Every WR is signaled on a private RC SQ. A contiguous completion prefix
    // supports repeated and out-of-order waits without retaining per-event allocations.
    bool Progress(uint32_t peer, Peer& queue)
    {
        while (!queue.failed && queue.completed < queue.posted) {
            uint64_t id = 0;
            const int ret = PollOne(queue.qp, id);
            if (ret == 0) {
                break;
            }
            if (ret > 0 && id != Token(peer, queue.completed + 1)) {
                PTO_HOST_LOG_ERROR(
                    "RDMA", "Unexpected Host CQ wrId " << id << " for peer " << peer << ", expected "
                                                       << Token(peer, queue.completed + 1));
                queue.failed = true;
                break;
            }
            if (ret < 0) {
                queue.failed = true;
                break;
            }
            ++queue.completed;
        }
        return !queue.failed;
    }

    std::mutex mutex_;
    std::vector<Peer> peers_;
    std::vector<RdmaMemInfo> memory_;
    uint64_t firstTag_{0};
    uint32_t rank_{0};
    void* stream_{nullptr};
};

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_RDMA_IN_DIE_HOST_SUBMIT_HPP
