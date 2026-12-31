/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Compiled in isolation by test_mpi_bootstrap.py.
#include <cassert>
#include <cstring>
#include <dlfcn.h>
#include <sstream>
#include <string_view>

#include "communication/comm_device_context.hpp"
#include "communication/comm_domain_types.hpp"

using aclError = int;
using HcclComm = void*;
using HcclResult = int;
constexpr int ACL_SUCCESS = 0;
constexpr int HCCL_SUCCESS = 0;
constexpr int HCCL_ROOT_INFO_BYTES = 16;
struct HcclRootInfo {
    char internal[HCCL_ROOT_INFO_BYTES];
};

namespace pto::comm::domain {
struct CommContext {
    int deviceId{-1};
    void* stream{};
    Bootstrap bootstrap{};
    HcclComm comm{};
    bool ownsComm{};
    CommDeviceContext winHostCtx{};
    CommDeviceContext* winDevCtx{};
    void* winBase{};
};
} // namespace pto::comm::domain

int aclrtGetDeviceCount(uint32_t*) { return 1; }
int aclrtSetDevice(int) { return 0; }
constexpr int ACL_MEMCPY_DEVICE_TO_HOST = 0, ACL_MEMCPY_HOST_TO_DEVICE = 1;
int aclrtMemcpy(void*, size_t, const void*, size_t, int) { return ACL_SUCCESS; }
int memset_s(void*, size_t, int, size_t) { return 0; }
int strncpy_s(char*, size_t, const char*, size_t) { return 0; }
HcclResult HcclGetCommName(HcclComm, char*) { return HCCL_SUCCESS; }

static int worldRank;
static int roots;
static int inits;
static int hcclRank;
static int broadcasts;
static int barriers;
static int windowAllocs;
static int errors;
static std::string_view fault;
static HcclRootInfo sharedRoot{};

HcclResult HcclGetRootInfo(HcclRootInfo* info)
{
    ++roots;
    assert(worldRank == 0);
    // Only the last byte distinguishes this root from the failure payload.
    if (fault != "empty-root") {
        info->internal[HCCL_ROOT_INFO_BYTES - 1] = 42;
    }
    return fault == "root"; // A failed call may have written partial data.
}

HcclResult HcclCommInitRootInfo(uint32_t size, const HcclRootInfo* info, uint32_t rank, HcclComm* comm)
{
    assert(size == 2 && rank == static_cast<uint32_t>(hcclRank));
    assert(info->internal[HCCL_ROOT_INFO_BYTES - 1] == 42);
    ++inits;
    *comm = &inits;
    return HCCL_SUCCESS;
}

int Rank(int, int* rank)
{
    if (fault == "no-output") {
        return 1;
    }
    *rank = fault == "wrong-output" ? 1 - worldRank : worldRank;
    return fault == "rank-error" || fault == "wrong-output" || fault == "rank-and-bcast";
}

int Broadcast(void* data, int count, int, int root, int)
{
    ++broadcasts;
    assert(root == 0 && count == HCCL_ROOT_INFO_BYTES);
    if (worldRank == 0) {
        std::memcpy(&sharedRoot, data, sizeof(sharedRoot));
    } else {
        std::memcpy(data, &sharedRoot, sizeof(sharedRoot));
    }
    return fault == "bcast-error" || fault == "rank-and-bcast";
}

int Barrier(int)
{
    ++barriers;
    return fault == "barrier-error";
}

void* MockSymbol(void*, std::string_view name)
{
    if (name == "ompi_mpi_comm_world") {
        return fault == "openmpi" ? &worldRank : nullptr;
    }
    if (fault == "empty") {
        return nullptr;
    }
    if (name == "MPI_Barrier") {
        return fault == "barrier" ? nullptr : reinterpret_cast<void*>(Barrier);
    }
    if (name.substr(0, 5) == "PMPI_") {
        name.remove_prefix(1);
    } else if (fault == "profiling") {
        return nullptr;
    }
    if (name == "MPI_Comm_rank") {
        return fault == "rank" ? nullptr : reinterpret_cast<void*>(Rank);
    }
    if (name == "MPI_Bcast") {
        return fault == "bcast" ? nullptr : reinterpret_cast<void*>(Broadcast);
    }
    assert(false && "unexpected MPI dependency");
    return nullptr;
}

#define PTO_HOST_LOG_ERROR(module, args) (++errors, static_cast<void>(std::ostringstream{} << args))
#define PTO_HOST_LOG_WARN(module, args) static_cast<void>(std::ostringstream{} << args)
#define dlopen(name, flags) (fault == "load" ? nullptr : static_cast<void*>(&roots))
#define dlsym MockSymbol
#include "communication/host/detail/bootstrap.hpp"
#undef dlsym
#undef dlopen
#include "communication/host/detail/addressing.hpp"

namespace pto::comm::domain::detail {
extern "C" HcclResult HcomGetL0TopoTypeEx(const char*, CommTopo* topo, uint32_t)
{
    *topo = kCommTopoMesh;
    return HCCL_SUCCESS;
}

extern "C" HcclResult HcomGetCommHandleByGroup(const char*, HcclComm* comm)
{
    *comm = &inits;
    return HCCL_SUCCESS;
}

extern "C" HcclResult HcclAllocComResourceByTiling(HcclComm, void*, void*, void** out)
{
    static CommDeviceContext window{};
    ++windowAllocs;
    *out = &window;
    return HCCL_SUCCESS;
}
} // namespace pto::comm::domain::detail

using namespace pto::comm::domain;

void CheckBootstrap(const CommConfig& cfg, bool success, bool exchange)
{
    CommContext ctx{};
    ctx.bootstrap = cfg.bootstrap;
    hcclRank = cfg.rankId;
    const int before = inits;
    const int sent = broadcasts;
    const int synced = barriers;
    assert(detail::BootstrapMpi(cfg, ctx) == success);
    assert(broadcasts == sent + exchange && barriers == synced + exchange);
    assert(inits == before + success && ctx.ownsComm == success);
    if (success) {
        const int waits = barriers;
        const int allocated = windowAllocs;
        assert(detail::SetupAddressing(cfg, ctx, {}, {}));
        assert(barriers == waits + 1 && windowAllocs == allocated + 1);
    }
}

void CheckPair(std::string_view sender, std::string_view receiver, bool success, int expectedRoots)
{
    CommConfig cfg{};
    cfg.rankNum = 2;
    const int started = roots;
    for (int rank : {0, 1}) {
        worldRank = rank;
        cfg.rankId = 1 - rank; // The MPI sender need not be HCCL rank zero.
        fault = rank == 0 ? sender : receiver;
        const int logged = errors;
        CheckBootstrap(cfg, success, true);
        if (!success || fault == "rank-and-bcast" || fault == "bcast-error" || fault == "barrier-error") {
            assert(errors > logged);
        }
    }
    assert(roots == started + expectedRoots);
}

int main()
{
    CommConfig cfg{};
    cfg.rankId = 0;
    cfg.rankNum = 2;
    for (auto error : {"load", "empty", "openmpi", "bcast", "barrier"}) {
        fault = error;
        const int logged = errors;
        CheckBootstrap(cfg, false, false);
        assert(errors > logged && roots == 0);
    }

    CheckPair("", "", true, 1);
    CheckPair("profiling", "profiling", true, 1);
    // A supplied root skips the exchange and keeps the configured window barrier.
    cfg.rootInfo = &sharedRoot;
    fault = "rank";
    const int started = roots;
    CheckBootstrap(cfg, true, false);
    assert(roots == started);

    // Both ranks finish the exchange even if the sender cannot provide a root.
    for (auto error : {"no-output", "rank", "rank-error", "wrong-output"}) {
        CheckPair(error, "", false, 0);
        CheckPair(error, error, false, 0);
        CheckPair("", error, true, 1);
    }
    CheckPair("root", "", false, 1);
    CheckPair("empty-root", "", false, 1);

    // Local errors reported after delivery must not skip the barrier or create a second root.
    for (auto error : {"bcast-error", "barrier-error", "rank-and-bcast"}) {
        CheckPair("", error, true, 1);
    }
}
