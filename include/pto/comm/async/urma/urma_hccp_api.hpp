/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_HCCP_API_HPP
#define PTO_COMM_ASYNC_URMA_HCCP_API_HPP

#include <dlfcn.h>

#include "hccl/hccl.h"

#include "urma_hccp_defs.hpp"
#include "pto/comm/logger/host_log.hpp"

namespace pto::comm::urma::hccp {

class HccpApi {
public:
    RaInitFn RaInit{nullptr};
    RaGetDevEidInfoNumFn RaGetDevEidInfoNum{nullptr};
    RaGetDevEidInfoListFn RaGetDevEidInfoList{nullptr};
    RaCtxInitFn RaCtxInit{nullptr};
    RaCtxDeinitFn RaCtxDeinit{nullptr};
    RaGetDevBaseAttrFn RaGetDevBaseAttr{nullptr};
    RaCtxTokenIdAllocFn RaCtxTokenIdAlloc{nullptr};
    RaCtxTokenIdFreeFn RaCtxTokenIdFree{nullptr};
    RaCtxLmemRegisterFn RaCtxLmemRegister{nullptr};
    RaCtxLmemUnregisterFn RaCtxLmemUnregister{nullptr};
    RaCtxCqCreateFn RaCtxCqCreate{nullptr};
    RaCtxCqDestroyFn RaCtxCqDestroy{nullptr};
    RaCtxQpCreateFn RaCtxQpCreate{nullptr};
    RaCtxQpDestroyFn RaCtxQpDestroy{nullptr};
    RaGetTpInfoListAsyncFn RaGetTpInfoListAsync{nullptr};
    RaGetAsyncReqResultFn RaGetAsyncReqResult{nullptr};
    RaCtxQpImportFn RaCtxQpImport{nullptr};
    RaCtxQpUnimportFn RaCtxQpUnimport{nullptr};
    RtUbDevQueryInfoFn RtUbDevQueryInfo{nullptr};
    RtOpenNetServiceFn RtOpenNetService{nullptr};
    decltype(&::HcclAllGather) HcclAllGather{nullptr};

    HccpApi()
    {
        // Resolve bootstrap independently: missing HCCP/Runtime functions can
        // still be reported through the existing rank agreement when available.
        runtimeLibrary_ = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
        hcclLibrary_ = dlopen("libhccl.so", RTLD_NOW | RTLD_LOCAL);
        RtUbDevQueryInfo = ResolveFunction<RtUbDevQueryInfoFn>(runtimeLibrary_, "rtUbDevQueryInfo");
        RtOpenNetService = ResolveFunction<RtOpenNetServiceFn>(runtimeLibrary_, "rtOpenNetService");
        HcclAllGather = ResolveFunction<decltype(HcclAllGather)>(hcclLibrary_, "HcclAllGather");
        library_ = dlopen("libra.so", RTLD_NOW | RTLD_LOCAL);
        if (library_ == nullptr) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", "dlopen libra.so failed: " << dlerror());
            return;
        }
        bool loaded = LoadFunction("RaInit", RaInit);
        loaded = LoadFunction("RaGetDevEidInfoNum", RaGetDevEidInfoNum) && loaded;
        loaded = LoadFunction("RaGetDevEidInfoList", RaGetDevEidInfoList) && loaded;
        loaded = LoadFunction("RaCtxInit", RaCtxInit) && loaded;
        loaded = LoadFunction("RaCtxDeinit", RaCtxDeinit) && loaded;
        loaded = LoadFunction("RaGetDevBaseAttr", RaGetDevBaseAttr) && loaded;
        loaded = LoadFunction("RaCtxTokenIdAlloc", RaCtxTokenIdAlloc) && loaded;
        loaded = LoadFunction("RaCtxTokenIdFree", RaCtxTokenIdFree) && loaded;
        loaded = LoadFunction("RaCtxLmemRegister", RaCtxLmemRegister) && loaded;
        loaded = LoadFunction("RaCtxLmemUnregister", RaCtxLmemUnregister) && loaded;
        loaded = LoadFunction("RaCtxCqCreate", RaCtxCqCreate) && loaded;
        loaded = LoadFunction("RaCtxCqDestroy", RaCtxCqDestroy) && loaded;
        loaded = LoadFunction("RaCtxQpCreate", RaCtxQpCreate) && loaded;
        loaded = LoadFunction("RaCtxQpDestroy", RaCtxQpDestroy) && loaded;
        loaded = LoadFunction("RaGetTpInfoListAsync", RaGetTpInfoListAsync) && loaded;
        loaded = LoadFunction("RaGetAsyncReqResult", RaGetAsyncReqResult) && loaded;
        loaded = LoadFunction("RaCtxQpImport", RaCtxQpImport) && loaded;
        loaded = LoadFunction("RaCtxQpUnimport", RaCtxQpUnimport) && loaded;
        available_ = loaded ? 1U : 0U;
    }

    bool IsAvailable() const { return available_ != 0U; }

    HccpApi(const HccpApi&) = delete;
    HccpApi& operator=(const HccpApi&) = delete;

private:
    // Match the existing RDMA loader: keep providers mapped for the process
    // lifetime so resource handles and pending requests never outlive their code.
    void* library_{nullptr};
    void* runtimeLibrary_{nullptr};
    void* hcclLibrary_{nullptr};
    uint32_t available_{0U};

    template <typename Function>
    static Function ResolveFunction(void* library, const char* name)
    {
        return library == nullptr ? nullptr : reinterpret_cast<Function>(dlsym(library, name));
    }

    template <typename Function>
    bool LoadFunction(const char* name, Function& function)
    {
        dlerror();
        function = ResolveFunction<Function>(library_, name);
        if (function == nullptr) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", "required CANN function unavailable: " << name << ": " << dlerror());
            return false;
        }
        return true;
    }
};

inline const HccpApi& GetApi()
{
    static const HccpApi api;
    return api;
}

} // namespace pto::comm::urma::hccp

#endif // PTO_COMM_ASYNC_URMA_HCCP_API_HPP
