/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_DEVICE_HPP
#define PTO_COMM_ASYNC_CCU_CCU_DEVICE_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_device.hpp is a host-only header and cannot be included in device code."
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "hccl/hccl.h"
#include "hccl/hccl_rank_graph.h"
#include "hccl/hccl_res.h"
#include "hcomm/ccu/ccu_res.h"
#include "pto/comm/async/ccu/ccu_resources.hpp"

namespace pto::comm::ccu {

class CcuDevice {
public:
    CcuDevice() = default;
    CcuDevice(const CcuDevice&) = delete;
    CcuDevice& operator=(const CcuDevice&) = delete;
    CcuDevice(CcuDevice&& other) noexcept
        : comm_(std::exchange(other.comm_, nullptr)),
          rankId_(other.rankId_),
          rankSize_(other.rankSize_),
          buffers_(std::move(other.buffers_)),
          streams_(std::move(other.streams_)),
          channels_(std::move(other.channels_)),
          channelDie_(other.channelDie_),
          instances_(std::move(other.instances_)),
          nextNotifyIndex_(std::exchange(other.nextNotifyIndex_, 0))
    {}
    CcuDevice& operator=(CcuDevice&&) = delete;

    ~CcuDevice()
    {
        for (aclrtStream stream : streams_) {
            aclrtDestroyStream(stream);
        }
        for (auto instance : instances_) {
            HcommCcuInsDestroy(instance);
        }
        for (void* ptr : buffers_) {
            aclrtFree(ptr);
        }
        if (comm_ != nullptr) {
            HcclCommDestroy(comm_);
        }
    }

    HcclComm Comm() const { return comm_; }
    uint32_t RankId() const { return rankId_; }
    uint32_t RankSize() const { return rankSize_; }
    const std::vector<ChannelHandle>& Channels() const { return channels_; }
    std::optional<uint32_t> ChannelDie() const { return channelDie_; }

    // Use the same registration order on every rank of the communicator.
    bool ReserveNotifyIndex(uint32_t& index)
    {
        if (nextNotifyIndex_ >= kChannelNotifyCount) {
            return false;
        }
        index = nextNotifyIndex_++;
        return true;
    }

    CcuResult CreateInstance(HcommCcuResDescHandle desc, CcuInsHandle& instance)
    {
        const auto result = HcommCcuInsCreate(&desc, 1, &instance);
        if (result == CcuResult::CCU_SUCCESS) {
            instances_.push_back(instance);
        }
        return result;
    }

    CcuResult ReserveProgramInstance(uint32_t index, uint32_t die, CcuInsHandle& instance)
    {
        CcuInsHandle primary = 0;
        auto result = QueryPrimaryCcuIns(comm_, &primary);
        if (result != CcuResult::CCU_SUCCESS) {
            return result;
        }
        if (index == 0) {
            instance = primary;
            return result;
        }

        // Kernels registered in one instance can share its physical mission.
        // A separately armed entry needs distinct mission and data-path resources.
        HcommCcuResDescHandle desc = 0;
        result = HcommCcuInsResDescCreate(die, &desc);
        if (result != CcuResult::CCU_SUCCESS) {
            return result;
        }
        result = HcommCcuInsQueryResDesc(primary, desc);
        if (result == CcuResult::CCU_SUCCESS) {
            result = HcommCcuInsResDescSetNum(desc, HCOMM_CCU_RES_TYPE_CCU_THREAD, 1);
        }
        if (result == CcuResult::CCU_SUCCESS) {
            result = CreateInstance(desc, instance);
        }
        HcommCcuInsResDescDestroy(desc);
        return result;
    }

    bool InitComm(uint32_t ranks, HcclRootInfo& rootInfo, uint32_t self)
    {
        if (comm_ != nullptr) {
            std::fprintf(stderr, "[CCU_FUSION] comm already open\n");
            return false;
        }
        if (ranks == 0 || self >= ranks || HcclCommInitRootInfo(ranks, &rootInfo, self, &comm_) != HCCL_SUCCESS) {
            return false;
        }
        rankId_ = self;
        rankSize_ = ranks;
        return true;
    }

    bool Alloc(uint64_t bytes, uint64_t& address)
    {
        constexpr int kMemoryModuleId = 3;
        aclrtMallocAttrValue value{};
        value.moduleId = kMemoryModuleId;
        aclrtMallocAttribute attr{ACL_RT_MEM_ATTR_MODULE_ID, value};
        aclrtMallocConfig config{&attr, 1};
        void* ptr = nullptr;
        if (aclrtMallocWithCfg(&ptr, bytes, ACL_MEM_TYPE_HIGH_BAND_WIDTH, &config) != ACL_SUCCESS) {
            return false;
        }
        buffers_.push_back(ptr);
        address = reinterpret_cast<uint64_t>(ptr);
        return aclrtMemset(ptr, bytes, 0, bytes) == ACL_SUCCESS;
    }

    bool MemToken(uint64_t base, uint64_t bytes, uint64_t& token)
    {
        return HcommCcuGetMemToken(base, bytes, &token) == 0;
    }

    bool CreateStream(aclrtStream& stream, uint32_t config = ACL_STREAM_FAST_LAUNCH)
    {
        const char* disableFast = std::getenv("PTO_CCU_DISABLE_FAST_LAUNCH");
        const bool fastDisabled = disableFast != nullptr && disableFast[0] == '1' && disableFast[1] == '\0';
        const uint32_t activeConfig = fastDisabled ? 0U : config;
        aclError rc =
            activeConfig != 0U ? aclrtCreateStreamWithConfig(&stream, 0U, activeConfig) : aclrtCreateStream(&stream);
        if (rc != ACL_SUCCESS && activeConfig != 0U) {
            rc = aclrtCreateStream(&stream);
        }
        if (rc != ACL_SUCCESS) {
            return false;
        }
        streams_.push_back(stream);
        return true;
    }

    bool AcquireChannels() { return AcquireChannels(rankId_, rankSize_); }

    bool AcquireChannels(uint32_t self, uint32_t ranks)
    {
        if (comm_ == nullptr || self != rankId_ || ranks != rankSize_) {
            return false;
        }
        if (channels_.size() == ranks - 1) {
            return ranks == 1 || channelDie_.has_value();
        }
        std::vector<HcclChannelDesc> descs;
        if (!BuildChannelDescs(self, ranks, descs)) {
            return false;
        }
        channels_.resize(descs.size());
        if (HcclChannelAcquire(comm_, COMM_ENGINE_CCU, descs.data(), descs.size(), channels_.data()) != HCCL_SUCCESS) {
            std::fprintf(stderr, "[CCU_FUSION] rank=%u HcclChannelAcquire failed\n", self);
            channels_.clear();
            return false;
        }
        const auto status = QueryCcuChannelsDie(channels_, channelDie_);
        if (status != CcuResult::CCU_SUCCESS) {
            std::fprintf(stderr, "[CCU] rank=%u channel die query failed: %d\n", self, static_cast<int>(status));
            return false;
        }
        return true;
    }

private:
    bool BuildChannelDescs(uint32_t self, uint32_t ranks, std::vector<HcclChannelDesc>& descs)
    {
        for (uint32_t peer = 0; peer < ranks; ++peer) {
            if (peer == self) {
                continue;
            }
            uint32_t count = 0;
            CommLink* links = nullptr;
            if (HcclRankGraphGetLinks(comm_, 0, self, peer, &links, &count) != HCCL_SUCCESS) {
                std::fprintf(stderr, "[CCU_FUSION] rank=%u HcclRankGraphGetLinks(%u) failed\n", self, peer);
                return false;
            }
            CommLink* link = nullptr;
            for (uint32_t i = 0; i < count; ++i) {
                if (links[i].linkAttr.linkProtocol == COMM_PROTOCOL_UBC_CTP) {
                    link = links + i;
                    break;
                }
            }
            if (link == nullptr) {
                std::fprintf(stderr, "[CCU_FUSION] rank=%u no UBC_CTP link to %u\n", self, peer);
                return false;
            }
            HcclChannelDesc desc;
            HcclChannelDescInit(&desc, 1);
            desc.remoteRank = peer;
            desc.notifyNum = kChannelNotifyCount;
            desc.channelProtocol = link->linkAttr.linkProtocol;
            desc.localEndpoint = link->srcEndpointDesc;
            desc.remoteEndpoint = link->dstEndpointDesc;
            descs.push_back(desc);
        }
        return true;
    }

    HcclComm comm_{};
    uint32_t rankId_{0};
    uint32_t rankSize_{0};
    std::vector<void*> buffers_;
    std::vector<aclrtStream> streams_;
    static constexpr uint32_t kChannelNotifyCount = 4;
    std::vector<ChannelHandle> channels_;
    std::optional<uint32_t> channelDie_;
    std::vector<CcuInsHandle> instances_;
    uint32_t nextNotifyIndex_{0};
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_DEVICE_HPP
