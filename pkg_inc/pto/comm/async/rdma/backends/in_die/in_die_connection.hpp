/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_CONNECTION_HPP
#define PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_CONNECTION_HPP

#include <array>
#include <cstdio>
#include <cstdlib>
#include <securec.h>

#include "pto/comm/async/rdma/backends/in_die/in_die_device.hpp"
#include "pto/comm/async/rdma/backends/in_die/in_die_types.hpp"
#include "pto/comm/async/rdma/rdma_workspace_types.hpp"

namespace pto::comm::rdma::in_die {

using Clock = std::chrono::steady_clock;
constexpr auto kConnectTimeout = std::chrono::seconds(35);

inline uint8_t GetEnvU8(const char* name, uint8_t defaultValue, long maximumValue, bool requireMultipleOf4)
{
    const char* env = std::getenv(name);
    if (env == nullptr) {
        return defaultValue;
    }
    const std::string value(env);
    char* end = nullptr;
    const long parsed = std::strtol(value.c_str(), &end, 10);
    if (end == value.c_str() || *end != '\0' || parsed < 0 || parsed > maximumValue) {
        PTO_HOST_LOG_ERROR(
            "RDMA", "[RoCE] env " << name << "='" << value << "' invalid (expect 0.." << maximumValue
                                  << "); using default " << static_cast<int>(defaultValue));
        return defaultValue;
    }
    if (requireMultipleOf4 && parsed % 4 != 0) {
        PTO_HOST_LOG_ERROR(
            "RDMA", "[RoCE] env " << name << "=" << parsed << " must be a multiple of 4; using default "
                                  << static_cast<int>(defaultValue));
        return defaultValue;
    }
    return static_cast<uint8_t>(parsed);
}

struct Connection {
    SocketWlistInfoT whitelist{};
    SocketInfoT connection{};
    SocketConnectInfoT pending{};
    bool connecting{false};
    void* qp{nullptr};
    std::array<MrInfoT, 2> attachments{};
    bool listed{false};
    size_t attachedCount{0};

    bool Prepare(void* socket, HccpIpAddr remote, uint32_t localRank, uint32_t peer, uint32_t index, uint16_t port)
    {
        const bool server = localRank < peer;
        const auto first = server ? localRank : peer;
        const auto second = server ? peer : localRank;
        connection.socketHandle = socket;
        connection.remoteIp = remote;
        int n = std::snprintf(
            connection.tag, sizeof(connection.tag), "pto-%u-%u-%u-%u", static_cast<unsigned>(port), first, second,
            index);
        if (n < 0 || static_cast<size_t>(n) >= sizeof(connection.tag)) {
            return false;
        }
        if (server) {
            whitelist.remoteIp = remote;
            whitelist.connLimit = 1;
            if (!Checked(
                    "memcpy_s(whitelist tag)",
                    memcpy_s(whitelist.tag, sizeof(whitelist.tag), connection.tag, sizeof(connection.tag)))) {
                return false;
            }
            listed = Checked("RaSocketWhiteListAdd", Api().RaSocketWhiteListAdd(socket, &whitelist, 1));
            return listed;
        }
        return true;
    }

    bool Connect(bool server, uint16_t port)
    {
        if (!server) {
            pending.socketHandle = connection.socketHandle;
            pending.remoteIp = connection.remoteIp;
            pending.port = port;
            if (!Checked(
                    "memcpy_s(connection tag)",
                    memcpy_s(pending.tag, sizeof(pending.tag), connection.tag, sizeof(connection.tag)))) {
                return false;
            }
            connecting = Checked("RaSocketBatchConnect", Api().RaSocketBatchConnect(&pending, 1));
            if (!connecting) {
                return false;
            }
        }
        const auto deadline = Clock::now() + kConnectTimeout;
        do {
            unsigned count = 0;
            if (!Checked("RaGetSockets", Api().RaGetSockets(server ? 0 : 1, &connection, 1, &count))) {
                return false;
            }
            if (count == 1 && connection.fdHandle != nullptr) {
                connecting = false;
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } while (Clock::now() < deadline);
        PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] socket connection timed out");
        return false;
    }

    bool Transfer(void* bytes, size_t size, bool send)
    {
        auto* cursor = static_cast<uint8_t*>(bytes);
        const auto deadline = Clock::now() + kConnectTimeout;
        while (size > 0 && Clock::now() < deadline) {
            unsigned long long done = 0;
            int rc = send ? Api().RaSocketSend(connection.fdHandle, cursor, size, &done) :
                            Api().RaSocketRecv(connection.fdHandle, cursor, size, &done);
            if (rc != 0 && rc != SOCK_EAGAIN) {
                return Checked(send ? "RaSocketSend" : "RaSocketRecv", rc);
            }
            if (done > size) {
                return false;
            }
            if (done == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } else {
                cursor += done;
                size -= done;
            }
        }
        return size == 0;
    }

    bool Exchange(
        uint32_t rank, uint32_t peer, uint32_t ranks, uint32_t qpNum, const RdmaMemInfo& local, uint64_t expectedBase,
        RdmaMemInfo& remote)
    {
        // Fixed-size, network-order record. The local access key never crosses the connection.
        constexpr uint32_t protocol = 0x50544f01;
        std::array<uint32_t, 9> sent{
            protocol,
            rank,
            ranks,
            qpNum,
            uint32_t(local.addr >> 32),
            uint32_t(local.addr),
            uint32_t(local.size >> 32),
            uint32_t(local.size),
            local.rkey};
        for (auto& field : sent) {
            field = htonl(field);
        }
        decltype(sent) received{};
        if (!Transfer(sent.data(), sizeof(sent), true) || !Transfer(received.data(), sizeof(received), false)) {
            return false;
        }
        for (auto& field : received) {
            field = ntohl(field);
        }
        const uint64_t base = (uint64_t(received[4]) << 32) | received[5];
        const uint64_t bytes = (uint64_t(received[6]) << 32) | received[7];
        if (received[0] != protocol || received[1] != peer || received[2] != ranks || received[3] != qpNum ||
            base == 0 || bytes == 0 || bytes > UINT64_MAX - base || expectedBase != base ||
            (remote.size != 0 && (base != remote.addr || bytes != remote.size || received[8] != remote.rkey))) {
            PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] incompatible memory descriptor for rank " << peer);
            return false;
        }
        remote = {bytes, base, 0, received[8]};
        return true;
    }

    bool AttachMr(const MrInfoT& mr)
    {
        auto& attachment = attachments[attachedCount];
        attachment.addr = mr.addr;
        attachment.size = mr.size;
        attachment.access = mr.access;
        if (!Checked("RaMrReg", Api().RaMrReg(qp, &attachment))) {
            return false;
        }
        ++attachedCount;
        return true;
    }

    bool CreateQp(void* device, const MrInfoT& business, const MrInfoT& operands, Queue& output)
    {
        QpExtAttrs attrs{};
        attrs.qpMode = HCCP_RDMA_GDR_TMPL_MODE;
        attrs.version = 1;
        attrs.cqAttr.sendCqDepth = attrs.qpAttr.cap.max_send_wr = 8192;
        attrs.cqAttr.recvCqDepth = attrs.qpAttr.cap.max_recv_wr = 128;
        attrs.qpAttr.cap.max_recv_sge = 1;
        attrs.qpAttr.qp_type = IBV_QPT_RC;
        attrs.dataPlaneFlag.bs.cqCstm = 1;
        AiQpInfo info{};
        if (!Checked("RaAiQpCreate", Api().RaAiQpCreate(device, &attrs, &info, &qp)) || qp == nullptr) {
            return false;
        }
        QosAttr qos{};
        qos.tc = GetEnvU8("HCCL_RDMA_TC", 132, 255, true);
        qos.sl = GetEnvU8("HCCL_RDMA_SL", 4, 7, false);
        if (!Checked("RaSetQpAttrQos", Api().RaSetQpAttrQos(qp, &qos))) {
            return false;
        }
        if (!AttachMr(business) || !AttachMr(operands)) {
            return false;
        }
        const auto& sq = info.dataPlaneInfo.sq;
        const auto& cq = info.dataPlaneInfo.scq;
        output.serviceLevel = qos.sl;
        output.sq = {sq.bufAddr, sq.dbReg, sq.headAddr, sq.tailAddr, sq.wqn, sq.depth, sq.wqebbSize};
        output.cq = {cq.bufAddr, cq.dbReg, cq.headAddr, cq.tailAddr, cq.cqn, cq.depth, cq.cqeSize};
        return sq.bufAddr && sq.dbReg && sq.headAddr && sq.tailAddr && sq.wqebbSize == 64 && sq.depth >= 2 &&
               sq.depth <= 65536 && !(sq.depth & (sq.depth - 1)) && cq.bufAddr && cq.dbReg && cq.tailAddr &&
               cq.cqeSize == 32 && cq.depth >= 2 && !(cq.depth & (cq.depth - 1));
    }

    bool LinkQp()
    {
        if (!Checked("RaQpConnectAsync", Api().RaQpConnectAsync(qp, connection.fdHandle))) {
            return false;
        }
        const auto deadline = Clock::now() + kConnectTimeout;
        do {
            int status = -1;
            if (!Checked("RaGetQpStatus", Api().RaGetQpStatus(qp, &status))) {
                return false;
            }
            if (status == 1) {
                return true;
            }
            if (status != 0 && status != 3) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } while (Clock::now() < deadline);
        PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] QP did not reach the connected state");
        return false;
    }

    bool Close()
    {
        while (attachedCount != 0) {
            if (!Checked("RaMrDereg", Api().RaMrDereg(qp, &attachments[attachedCount - 1]))) {
                return false;
            }
            --attachedCount;
        }
        if (qp != nullptr) {
            if (!Checked("RaQpDestroy", Api().RaQpDestroy(qp))) {
                return false;
            }
            qp = nullptr;
        }
        if (connecting) {
            if (!Checked("RaSocketBatchAbort", Api().RaSocketBatchAbort(&pending, 1))) {
                return false;
            }
            connecting = false;
        }
        if (connection.fdHandle != nullptr) {
            SocketCloseInfoT close{connection.socketHandle, connection.fdHandle, 0};
            if (!Checked("RaSocketBatchClose", Api().RaSocketBatchClose(&close, 1))) {
                return false;
            }
            connection.fdHandle = nullptr;
        }
        if (listed) {
            if (!Checked("RaSocketWhiteListDel", Api().RaSocketWhiteListDel(connection.socketHandle, &whitelist, 1))) {
                return false;
            }
            listed = false;
        }
        return true;
    }
};

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_CONNECTION_HPP
