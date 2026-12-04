/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_API_HPP
#define PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_API_HPP

#include <dlfcn.h>
#include <hccp.h>
#include <tsd/tsd_client.h>

namespace pto::comm::rdma::in_die {

// Resolve only fixed runtime sonames. A missing provider disables this backend
// without making it a load-time dependency of applications using other engines.
class HccpApi {
public:
    bool available{false};
    decltype(&::RaAiQpCreate) RaAiQpCreate{nullptr};
    decltype(&::RaDeinit) RaDeinit{nullptr};
    decltype(&::RaDeregisterMr) RaDeregisterMr{nullptr};
    decltype(&::RaGetIfaddrs) RaGetIfaddrs{nullptr};
    decltype(&::RaGetIfnum) RaGetIfnum{nullptr};
    decltype(&::RaGetQpStatus) RaGetQpStatus{nullptr};
    decltype(&::RaGetSockets) RaGetSockets{nullptr};
    decltype(&::RaInit) RaInit{nullptr};
    decltype(&::RaMrDereg) RaMrDereg{nullptr};
    decltype(&::RaMrReg) RaMrReg{nullptr};
    decltype(&::RaQpConnectAsync) RaQpConnectAsync{nullptr};
    decltype(&::RaQpDestroy) RaQpDestroy{nullptr};
    decltype(&::RaRdevDeinit) RaRdevDeinit{nullptr};
    decltype(&::RaRdevGetHandle) RaRdevGetHandle{nullptr};
    decltype(&::RaRdevInitV2) RaRdevInitV2{nullptr};
    decltype(&::RaRegisterMr) RaRegisterMr{nullptr};
    decltype(&::RaSetQpAttrQos) RaSetQpAttrQos{nullptr};
    decltype(&::RaSocketBatchAbort) RaSocketBatchAbort{nullptr};
    decltype(&::RaSocketBatchClose) RaSocketBatchClose{nullptr};
    decltype(&::RaSocketBatchConnect) RaSocketBatchConnect{nullptr};
    decltype(&::RaSocketDeinit) RaSocketDeinit{nullptr};
    decltype(&::RaSocketInit) RaSocketInit{nullptr};
    decltype(&::RaSocketListenStart) RaSocketListenStart{nullptr};
    decltype(&::RaSocketListenStop) RaSocketListenStop{nullptr};
    decltype(&::RaSocketRecv) RaSocketRecv{nullptr};
    decltype(&::RaSocketSend) RaSocketSend{nullptr};
    decltype(&::RaSocketWhiteListAdd) RaSocketWhiteListAdd{nullptr};
    decltype(&::RaSocketWhiteListDel) RaSocketWhiteListDel{nullptr};
    decltype(&::TsdCapabilityGet) TsdCapabilityGet{nullptr};
    decltype(&::TsdCloseNetService) TsdCloseNetService{nullptr};
    decltype(&::TsdOpenNetService) TsdOpenNetService{nullptr};

    HccpApi()
    {
        ra_ = dlopen("libra.so", RTLD_NOW | RTLD_LOCAL);
        tsd_ = dlopen("libtsdclient.so", RTLD_NOW | RTLD_LOCAL);
        if (ra_ == nullptr || tsd_ == nullptr) {
            return;
        }
        available = true;
        RaAiQpCreate = reinterpret_cast<decltype(RaAiQpCreate)>(dlsym(ra_, "RaAiQpCreate"));
        available = available && RaAiQpCreate != nullptr;
        RaDeinit = reinterpret_cast<decltype(RaDeinit)>(dlsym(ra_, "RaDeinit"));
        available = available && RaDeinit != nullptr;
        RaDeregisterMr = reinterpret_cast<decltype(RaDeregisterMr)>(dlsym(ra_, "RaDeregisterMr"));
        available = available && RaDeregisterMr != nullptr;
        RaGetIfaddrs = reinterpret_cast<decltype(RaGetIfaddrs)>(dlsym(ra_, "RaGetIfaddrs"));
        RaGetIfnum = reinterpret_cast<decltype(RaGetIfnum)>(dlsym(ra_, "RaGetIfnum"));
        RaGetQpStatus = reinterpret_cast<decltype(RaGetQpStatus)>(dlsym(ra_, "RaGetQpStatus"));
        available = available && RaGetQpStatus != nullptr;
        RaGetSockets = reinterpret_cast<decltype(RaGetSockets)>(dlsym(ra_, "RaGetSockets"));
        available = available && RaGetSockets != nullptr;
        RaInit = reinterpret_cast<decltype(RaInit)>(dlsym(ra_, "RaInit"));
        available = available && RaInit != nullptr;
        RaMrDereg = reinterpret_cast<decltype(RaMrDereg)>(dlsym(ra_, "RaMrDereg"));
        available = available && RaMrDereg != nullptr;
        RaMrReg = reinterpret_cast<decltype(RaMrReg)>(dlsym(ra_, "RaMrReg"));
        available = available && RaMrReg != nullptr;
        RaQpConnectAsync = reinterpret_cast<decltype(RaQpConnectAsync)>(dlsym(ra_, "RaQpConnectAsync"));
        available = available && RaQpConnectAsync != nullptr;
        RaQpDestroy = reinterpret_cast<decltype(RaQpDestroy)>(dlsym(ra_, "RaQpDestroy"));
        available = available && RaQpDestroy != nullptr;
        RaRdevDeinit = reinterpret_cast<decltype(RaRdevDeinit)>(dlsym(ra_, "RaRdevDeinit"));
        available = available && RaRdevDeinit != nullptr;
        RaRdevGetHandle = reinterpret_cast<decltype(RaRdevGetHandle)>(dlsym(ra_, "RaRdevGetHandle"));
        available = available && RaRdevGetHandle != nullptr;
        RaRdevInitV2 = reinterpret_cast<decltype(RaRdevInitV2)>(dlsym(ra_, "RaRdevInitV2"));
        available = available && RaRdevInitV2 != nullptr;
        RaRegisterMr = reinterpret_cast<decltype(RaRegisterMr)>(dlsym(ra_, "RaRegisterMr"));
        available = available && RaRegisterMr != nullptr;
        RaSetQpAttrQos = reinterpret_cast<decltype(RaSetQpAttrQos)>(dlsym(ra_, "RaSetQpAttrQos"));
        available = available && RaSetQpAttrQos != nullptr;
        RaSocketBatchAbort = reinterpret_cast<decltype(RaSocketBatchAbort)>(dlsym(ra_, "RaSocketBatchAbort"));
        available = available && RaSocketBatchAbort != nullptr;
        RaSocketBatchClose = reinterpret_cast<decltype(RaSocketBatchClose)>(dlsym(ra_, "RaSocketBatchClose"));
        available = available && RaSocketBatchClose != nullptr;
        RaSocketBatchConnect = reinterpret_cast<decltype(RaSocketBatchConnect)>(dlsym(ra_, "RaSocketBatchConnect"));
        available = available && RaSocketBatchConnect != nullptr;
        RaSocketDeinit = reinterpret_cast<decltype(RaSocketDeinit)>(dlsym(ra_, "RaSocketDeinit"));
        available = available && RaSocketDeinit != nullptr;
        RaSocketInit = reinterpret_cast<decltype(RaSocketInit)>(dlsym(ra_, "RaSocketInit"));
        available = available && RaSocketInit != nullptr;
        RaSocketListenStart = reinterpret_cast<decltype(RaSocketListenStart)>(dlsym(ra_, "RaSocketListenStart"));
        available = available && RaSocketListenStart != nullptr;
        RaSocketListenStop = reinterpret_cast<decltype(RaSocketListenStop)>(dlsym(ra_, "RaSocketListenStop"));
        available = available && RaSocketListenStop != nullptr;
        RaSocketRecv = reinterpret_cast<decltype(RaSocketRecv)>(dlsym(ra_, "RaSocketRecv"));
        available = available && RaSocketRecv != nullptr;
        RaSocketSend = reinterpret_cast<decltype(RaSocketSend)>(dlsym(ra_, "RaSocketSend"));
        available = available && RaSocketSend != nullptr;
        RaSocketWhiteListAdd = reinterpret_cast<decltype(RaSocketWhiteListAdd)>(dlsym(ra_, "RaSocketWhiteListAdd"));
        available = available && RaSocketWhiteListAdd != nullptr;
        RaSocketWhiteListDel = reinterpret_cast<decltype(RaSocketWhiteListDel)>(dlsym(ra_, "RaSocketWhiteListDel"));
        available = available && RaSocketWhiteListDel != nullptr;
        TsdCapabilityGet = reinterpret_cast<decltype(TsdCapabilityGet)>(dlsym(tsd_, "TsdCapabilityGet"));
        available = available && TsdCapabilityGet != nullptr;
        TsdCloseNetService = reinterpret_cast<decltype(TsdCloseNetService)>(dlsym(tsd_, "TsdCloseNetService"));
        available = available && TsdCloseNetService != nullptr;
        TsdOpenNetService = reinterpret_cast<decltype(TsdOpenNetService)>(dlsym(tsd_, "TsdOpenNetService"));
        available = available && TsdOpenNetService != nullptr;
    }

    // Host submission resolves its optional HCCP operations on first use.
    template <typename Function>
    Function Find(const char* name) const
    {
        return ra_ ? reinterpret_cast<Function>(dlsym(ra_, name)) : nullptr;
    }

    HccpApi(const HccpApi&) = delete;
    HccpApi& operator=(const HccpApi&) = delete;

private:
    // Keep providers loaded for the process lifetime, including borrowed HCCP handles.
    void* ra_{nullptr};
    void* tsd_{nullptr};
};

inline HccpApi& Api()
{
    static HccpApi api;
    return api;
}

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_API_HPP
