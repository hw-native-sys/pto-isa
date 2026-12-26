/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Compiled in isolation by test_sdma_workspace.py. Only the runtime boundary is mocked.
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <dlfcn.h>
#include <new>
#include <sstream>
#include <string_view>
#include <vector>

using aclError = int32_t;
using aclrtStream = void*;
constexpr aclError ACL_SUCCESS = 0, ACL_ERROR_FAILURE = 1;
constexpr aclError ACL_ERROR_INVALID_PARAM = 2, ACL_ERROR_FEATURE_UNSUPPORTED = 3;
constexpr int ACL_STREAM_FAST_LAUNCH = 1, ACL_STREAM_FAST_SYNC = 2, ACL_MEMCPY_HOST_TO_DEVICE = 0;
enum aclrtDevAttr { ACL_DEV_ATTR_NPU_ARCH = 1, ACL_DEV_ATTR_VECTOR_CORE_NUM };
enum aclDataType { ACL_UINT64 };
enum aclFormat { ACL_FORMAT_ND };
struct aclTensor {};
struct aclOpExecutor {};

enum class Failure { None, StreamId, Bind, ThrowOnBind, Copy, Query, QueueCount };
static Failure failure;
static int liveStreams;
static int openLibs;

int aclrtGetDevice(int32_t* id)
{
    *id = 0;
    return 0;
}
int aclrtGetDeviceInfo(int32_t, aclrtDevAttr, int64_t* arch)
{
    *arch = 2201;
    return 0;
}
int aclrtCreateStreamWithConfig(aclrtStream* stream, int, int)
{
    *stream = new int(++liveStreams);
    return 0;
}
int aclrtDestroyStream(aclrtStream stream)
{
    delete static_cast<int*>(stream);
    --liveStreams;
    return 0;
}
int aclrtStreamGetId(aclrtStream stream, int32_t* id)
{
    *id = *static_cast<int*>(stream);
    return failure == Failure::StreamId && *id == 3;
}
int aclrtGetCurrentContext(void**) { return 0; }
int aclrtSynchronizeStream(aclrtStream) { return failure == Failure::Query; }
int aclrtMemset(void*, size_t, int, size_t)
{
    if (failure == Failure::ThrowOnBind) {
        throw std::bad_alloc();
    }
    return failure == Failure::Bind;
}
int aclrtMemcpy(void*, size_t, const void*, size_t bytes, int)
{
    return failure == Failure::Copy || (failure == Failure::QueueCount && bytes == sizeof(uint32_t));
}
extern "C" aclTensor* aclCreateTensor(
    const int64_t*, uint64_t, aclDataType, const int64_t*, int64_t, aclFormat, const int64_t*, uint64_t, void*)
{
    return new aclTensor;
}
extern "C" int32_t aclDestroyTensor(const aclTensor* tensor)
{
    delete tensor;
    return 0;
}

void* MockSymbol(void*, std::string_view name)
{
    if (name == "rtStreamGetSqid") {
        return reinterpret_cast<void*>(+[](const void*, uint32_t*) { return 0; });
    }
    if (name == "rtStreamGetCqid") {
        return reinterpret_cast<void*>(+[](const void*, uint32_t*, uint32_t*) { return 0; });
    }
    if (name == "rtGetDeviceInfo") {
        return reinterpret_cast<void*>(+[](uint32_t, int32_t, int32_t, int64_t*) { return 0; });
    }
    if (name == "aclnnShmemSdmaStarsQueryGetWorkspaceSize") {
        return reinterpret_cast<void*>(+[](const aclTensor*, aclTensor*, uint64_t*, aclOpExecutor** exec) {
            static aclOpExecutor executor;
            *exec = &executor;
            return 0;
        });
    }
    if (name == "aclnnShmemSdmaStarsQuery") {
        return reinterpret_cast<void*>(+[](void*, uint64_t, aclOpExecutor*, aclrtStream) { return 0; });
    }
    if (name == "aclSetAclOpExecutorRepeatable" || name == "aclDestroyAclOpExecutor") {
        return reinterpret_cast<void*>(+[](aclOpExecutor*) { return 0; });
    }
    return nullptr;
}

const char* MockDlError() { return "mock loader error"; }

#define PTO_COMM_WORKSPACE_URMA_SUPPORTED 0
#define PTO_COMM_WORKSPACE_RDMA_SUPPORTED 0
#define PTO_HOST_LOG_ERROR(module, args) static_cast<void>(std::ostringstream{} << args)
#define PTO_HOST_LOG_WARN PTO_HOST_LOG_ERROR
#define PTO_HOST_LOG_INFO PTO_HOST_LOG_ERROR
#define dlopen(name, mode) (++openLibs, static_cast<void*>(&openLibs))
#define dlclose(handle) (--openLibs)
#define dlerror MockDlError
#define dlsym MockSymbol
#include "pto/comm/workspace.hpp"
#undef dlsym
#undef dlerror
#undef dlclose
#undef dlopen

using namespace pto::comm;
constexpr int channels = sdma::kSdmaMaxChannelGroups;
static uint8_t workspace[sdma::SdmaWorkspaceLayout(channels).scratchOffset];

void CheckDirectInit()
{
    sdma::SdmaWorkspaceManager manager;
    bool threw = false;
    try {
        assert(!manager.Init(workspace, sizeof(workspace)));
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    assert(threw == (failure == Failure::ThrowOnBind));
    assert(manager.GetWorkspaceAddr() == nullptr && manager.GetWorkspaceSize() == 0);
    assert(liveStreams == 0 && openLibs == 0);

    failure = Failure::None;
    assert(manager.Init(workspace, sizeof(workspace)));
    assert(manager.Init(workspace, sizeof(workspace)));
    assert(!manager.Init(workspace, sizeof(workspace) - 1));
    assert(manager.GetWorkspaceAddr() == workspace && manager.GetWorkspaceSize() == sizeof(workspace));
    assert(liveStreams == channels && openLibs == 2);
}

void CheckFactory()
{
    Workspace ws;
    assert(CreateWorkspace(DmaEngine::SDMA, {}, workspace, sizeof(workspace), &ws) == ACL_ERROR_FAILURE);
    assert(ws.impl == nullptr && ws.addr == nullptr && liveStreams == 0 && openLibs == 0);

    assert(
        CreateWorkspace(DmaEngine::SDMA, {}, workspace, sizeof(workspace), &ws, WorkspaceFailurePolicy::Retain) ==
        ACL_ERROR_FAILURE);
    const int retained = failure == Failure::StreamId ? 3 : channels;
    assert(ws.impl != nullptr && ws.addr == (failure == Failure::StreamId ? nullptr : workspace));
    assert(liveStreams == retained && openLibs == 2);
    // A retry must not silently destroy or overwrite the retained streams.
    failure = Failure::None;
    assert(!static_cast<sdma::SdmaWorkspaceManager*>(ws.impl)->Init(workspace, sizeof(workspace)));
    assert(liveStreams == retained && openLibs == 2);
    DestroyWorkspace(&ws);
    assert(ws.impl == nullptr && ws.addr == nullptr && liveStreams == 0 && openLibs == 0);
}

int main()
{
    for (auto mode :
         {Failure::StreamId, Failure::Bind, Failure::ThrowOnBind, Failure::Copy, Failure::Query, Failure::QueueCount}) {
        failure = mode;
        CheckDirectInit();
        assert(liveStreams == 0 && openLibs == 0);
        failure = mode;
        CheckFactory();
    }
    Workspace ws;
    assert(CreateWorkspace(DmaEngine::SDMA, {}, workspace, sizeof(workspace), &ws) == ACL_SUCCESS);
    assert(ws.impl != nullptr && ws.addr == workspace && ws.bytes == sizeof(workspace));
    DestroyWorkspace(&ws);
    assert(liveStreams == 0 && openLibs == 0);
}
