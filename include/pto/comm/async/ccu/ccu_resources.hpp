/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_RESOURCES_HPP
#define PTO_COMM_ASYNC_CCU_CCU_RESOURCES_HPP

#if defined(__CCE_KT_TEST__)
#error "ccu_resources.hpp is a host-only header and cannot be included in device code."
#endif

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "hccl/hccl_ccu_res.h"
#include "hcomm/ccu/ccu_launch.h"
#include "hcomm/ccu/ccu_primitives.hpp"
#include "hcomm/ccu/ccu_res.h"

#include "pto/comm/async/ccu/ccu_loopgroup.hpp"
#include "pto/comm/async/ccu/ccu_types.hpp"

namespace pto::comm::ccu {

namespace accu = ::AscendC::ccu;

namespace detail {

inline void RequireCcuSuccess(CcuResult result, const char* operation)
{
    if (result != CcuResult::CCU_SUCCESS) {
        throw std::runtime_error(operation);
    }
}

} // namespace detail

inline CcuResult QueryPrimaryCcuIns(HcclComm comm, CcuInsHandle* outIns)
{
    if (outIns == nullptr) {
        return CcuResult::CCU_E_PTR;
    }
    CcuInsHandle handles[8]{};
    uint32_t insNum = 0;
    HcclResult hr = HcclCommQueryCcuIns(comm, handles, &insNum);
    if (hr != HCCL_SUCCESS || insNum == 0) {
        std::fprintf(stderr, "[CCU_FUSION] HcclCommQueryCcuIns failed hr=%d insNum=%u\n", static_cast<int>(hr), insNum);
        return CcuResult::CCU_E_INTERNAL;
    }
    *outIns = handles[0];
    return CcuResult::CCU_SUCCESS;
}

inline constexpr uint32_t kCcuDieProbeCount = 2;

namespace detail {

inline CcuResult ProbeCcuChannel(const ChannelHandle* channel) { return accu::NotifyWait(*channel, 0); }

} // namespace detail

inline CcuResult QueryCcuChannelsDie(const std::vector<ChannelHandle>& channels, std::optional<uint32_t>& channelDie)
{
    channelDie.reset();
    std::optional<uint32_t> commonDie;
    for (ChannelHandle channel : channels) {
        const void* args[] = {&channel};
        std::optional<uint32_t> die;
        for (uint32_t i = 0; i < kCcuDieProbeCount; ++i) {
            HcommCcuResDescHandle desc = 0;
            const auto created = HcommCcuInsResDescCreate(i, &desc);
            if (created != CcuResult::CCU_SUCCESS) {
                return created;
            }
            const auto queried =
                HcommCcuKernelQueryResReq(reinterpret_cast<const void*>(&detail::ProbeCcuChannel), args, 1, desc);
            const auto destroyed = HcommCcuInsResDescDestroy(desc);
            if (destroyed != CcuResult::CCU_SUCCESS) {
                return destroyed;
            }
            if (queried == CcuResult::CCU_SUCCESS) {
                if (die) {
                    return CcuResult::CCU_E_PARA;
                }
                die = i;
            } else if (queried != CcuResult::CCU_E_PARA && queried != CcuResult::CCU_E_UNAVAIL) {
                return queried;
            }
        }
        if (!die) {
            return CcuResult::CCU_E_UNAVAIL;
        }
        if (commonDie && *commonDie != *die) {
            std::fprintf(stderr, "[CCU] peer channels span dies %u and %u in a single Mission\n", *commonDie, *die);
            return CcuResult::CCU_E_PARA;
        }
        commonDie = die;
    }
    channelDie = commonDie;
    return CcuResult::CCU_SUCCESS;
}

struct ProbedCcuDie {
    uint32_t ms{0};
    uint32_t events{0};
};

inline ProbedCcuDie ProbeCcuDieOccupancy(CcuInsHandle ins, uint32_t dieId)
{
    ProbedCcuDie die;
    HcommCcuResDescHandle desc = 0;
    if (HcommCcuInsResDescCreate(dieId, &desc) != CcuResult::CCU_SUCCESS || desc == 0) {
        return die;
    }
    if (HcommCcuInsQueryResDesc(ins, desc) == CcuResult::CCU_SUCCESS) {
        if (HcommCcuInsResDescQueryNum(desc, HCOMM_CCU_RES_TYPE_CCU_BUF, &die.ms) != CcuResult::CCU_SUCCESS) {
            die.ms = 0;
        }
        if (HcommCcuInsResDescQueryNum(desc, HCOMM_CCU_RES_TYPE_EVENT, &die.events) != CcuResult::CCU_SUCCESS) {
            die.events = 0;
        }
    }
    HcommCcuInsResDescDestroy(desc);
    return die;
}

namespace detail {

inline CcuResult QueryFirstEnabledCcuDie(uint32_t& die)
{
    for (uint32_t candidate = 0; candidate < kCcuDieProbeCount; ++candidate) {
        HcommCcuResDescHandle desc = 0;
        const auto created = HcommCcuInsResDescCreate(candidate, &desc);
        if (created != CcuResult::CCU_SUCCESS) {
            return created;
        }
        const auto queried = HcommCcuQueryRemainResDesc(desc);
        const auto destroyed = HcommCcuInsResDescDestroy(desc);
        if (destroyed != CcuResult::CCU_SUCCESS) {
            return destroyed;
        }
        if (queried == CcuResult::CCU_SUCCESS) {
            die = candidate;
            return CcuResult::CCU_SUCCESS;
        }
        if (queried != CcuResult::CCU_E_UNAVAIL) {
            return queried;
        }
    }
    return CcuResult::CCU_E_UNAVAIL;
}

inline CcuResult QueryCcuKernelResources(uint32_t die, const void* synth, const void** args, uint32_t argCount)
{
    HcommCcuResDescHandle desc = 0;
    const auto created = HcommCcuInsResDescCreate(die, &desc);
    if (created != CcuResult::CCU_SUCCESS) {
        return created;
    }
    const auto queried = HcommCcuKernelQueryResReq(synth, args, argCount, desc);
    const auto destroyed = HcommCcuInsResDescDestroy(desc);
    return destroyed == CcuResult::CCU_SUCCESS ? queried : destroyed;
}

template <typename QueryResources>
inline CcuResult ResolveCcuKernelDie(std::optional<uint32_t> channelDie, QueryResources&& queryResources, uint32_t& die)
{
    if (channelDie && *channelDie >= kCcuDieProbeCount) {
        return CcuResult::CCU_E_PARA;
    }
    auto result = QueryFirstEnabledCcuDie(die);
    if (result != CcuResult::CCU_SUCCESS || !channelDie || *channelDie == die) {
        return result;
    }

    // A legacy HCOMM instance falls back to the first enabled die for kernels without channels.
    // A resource query validates the channels emitted by the real kernel against the given die.
    result = queryResources(die);
    if (result != CcuResult::CCU_E_PARA) {
        return result;
    }
    die = *channelDie;
    return queryResources(die);
}

} // namespace detail

inline CcuResult BindActiveCcuInstance(HcclComm comm, uint32_t die)
{
    BoundCcuDieBudgetSlot() = {};
    if (die >= kCcuDieProbeCount) {
        return CcuResult::CCU_E_PARA;
    }
    CcuInsHandle ins = 0;
    const auto status = QueryPrimaryCcuIns(comm, &ins);
    if (status != CcuResult::CCU_SUCCESS) {
        return status;
    }
    const auto budget = ProbeCcuDieOccupancy(ins, die);
    if (budget.ms == 0) {
        std::fprintf(stderr, "[CCU] communicator has no MS on die %u\n", die);
        return CcuResult::CCU_E_UNAVAIL;
    }
    PublishBoundCcuDieBudget(die, budget.ms, budget.events);
    return CcuResult::CCU_SUCCESS;
}

inline CcuResult BindActiveCcuInstance(HcclComm comm, std::optional<uint32_t> channelDie)
{
    if (channelDie) {
        return BindActiveCcuInstance(comm, *channelDie);
    }
    BoundCcuDieBudgetSlot() = {};
    uint32_t die = 0;
    const auto result = detail::QueryFirstEnabledCcuDie(die);
    return result == CcuResult::CCU_SUCCESS ? BindActiveCcuInstance(comm, die) : result;
}

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_RESOURCES_HPP
