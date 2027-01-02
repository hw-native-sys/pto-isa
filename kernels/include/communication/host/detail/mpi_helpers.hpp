/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_DOMAIN_HOST_DETAIL_MPI_HELPERS_HPP
#define PTO_COMM_DOMAIN_HOST_DETAIL_MPI_HELPERS_HPP

#if defined(__CCE_KT_TEST__)
#error "communication/host/detail/mpi_helpers.hpp is host-only"
#endif

#include <cstdlib>
#include <cstddef>
#include <climits>
#include <dlfcn.h>

#include "pto/comm/logger/host_log.hpp"

namespace pto {
namespace comm {
namespace domain {
namespace detail {

// MPICH ABI only — MPI_COMM_WORLD and MPI_CHAR constants are hard-coded to
// MPICH values. OpenMPI uses a different ABI (pointer-based handles) and is
// NOT supported by this dlopen-based wrapper.
using MpiComm = int;
inline constexpr MpiComm kMpiCommWorld = static_cast<MpiComm>(0x44000000);
using MpiDatatype = int;
inline constexpr MpiDatatype kMpiChar = static_cast<MpiDatatype>(0x4c000101);

using MpiCommRankFn = int (*)(MpiComm, int*);
using MpiCommSizeFn = int (*)(MpiComm, int*);
using MpiBcastFn = int (*)(void*, int, MpiDatatype, int, MpiComm);
using MpiBarrierFn = int (*)(MpiComm);

inline void*& MpiHandle()
{
    static void* handle = nullptr;
    return handle;
}

inline void* LoadMpiLibrary()
{
    void*& h = MpiHandle();
    if (h != nullptr) {
        return h;
    }
    const char* envPath = std::getenv("MPI_LIB_PATH");
    if (envPath != nullptr) {
        h = dlopen(envPath, RTLD_NOW);
        if (h != nullptr) {
            return h;
        }
    }
    static const char* kCandidates[] = {
        "/usr/local/mpich/lib/libmpi.so",
        "/lib/aarch64-linux-gnu/libmpich.so",
        "/lib/x86_64-linux-gnu/libmpich.so",
        "/usr/lib/libmpi.so",
        "libmpi.so",
        "libmpich.so",
        nullptr};
    for (int i = 0; kCandidates[i] != nullptr; ++i) {
        h = dlopen(kCandidates[i], RTLD_NOW);
        if (h != nullptr) {
            return h;
        }
    }
    PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] Cannot find MPI library; set MPI_LIB_PATH");
    return nullptr;
}

template <typename T>
inline T GetMpiFunc(const char* name)
{
    void* h = LoadMpiLibrary();
    if (h == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<T>(dlsym(h, name));
}

// RDMA exchanges must fail explicitly if MPI is absent or uninitialized.
inline bool DomainMpiGroup(int rank, int ranks)
{
    void* library = LoadMpiLibrary();
    if (library == nullptr || dlsym(library, "ompi_mpi_comm_world") != nullptr) {
        return false;
    }
    using Initialized = int (*)(int*);
    auto initialized = GetMpiFunc<Initialized>("MPI_Initialized");
    auto getRank = GetMpiFunc<MpiCommRankFn>("MPI_Comm_rank");
    auto getSize = GetMpiFunc<MpiCommSizeFn>("MPI_Comm_size");
    int ready = 0;
    int actualRank = -1;
    int actualSize = 0;
    return initialized != nullptr && getRank != nullptr && getSize != nullptr && initialized(&ready) == 0 &&
           ready != 0 && getRank(kMpiCommWorld, &actualRank) == 0 && getSize(kMpiCommWorld, &actualSize) == 0 &&
           actualRank == rank && actualSize == ranks;
}

inline bool DomainMpiAllGather(void*, const void* send, size_t bytes, void* receive)
{
    void* library = LoadMpiLibrary();
    if (library == nullptr || dlsym(library, "ompi_mpi_comm_world") != nullptr) {
        return false;
    }
    using AllGather = int (*)(const void*, int, MpiDatatype, void*, int, MpiDatatype, MpiComm);
    auto gather = GetMpiFunc<AllGather>("MPI_Allgather");
    return gather != nullptr && bytes > 0 && bytes <= INT_MAX &&
           gather(send, static_cast<int>(bytes), kMpiChar, receive, static_cast<int>(bytes), kMpiChar, kMpiCommWorld) ==
               0;
}

// The MPICH profiling entry points perform the same operations.
template <typename T>
inline T GetMpiBootstrapFunc(const char* name, const char* profiling)
{
    auto fn = GetMpiFunc<T>(name);
    return fn != nullptr ? fn : GetMpiFunc<T>(profiling);
}

// Resolve the full root exchange before HcclGetRootInfo starts a listener.
inline bool PrepareMpiBroadcast(bool& isRoot, MpiBcastFn& bcast, MpiBarrierFn& barrier)
{
    void* library = LoadMpiLibrary();
    if (library == nullptr) {
        return false;
    }
    if (dlsym(library, "ompi_mpi_comm_world") != nullptr) {
        PTO_HOST_LOG_ERROR("DOMAIN", "[PTO-DOMAIN] MPI bootstrap requires the MPICH ABI");
        return false;
    }
    bcast = GetMpiBootstrapFunc<MpiBcastFn>("MPI_Bcast", "PMPI_Bcast");
    // The window and host barriers also require this entry point.
    barrier = GetMpiFunc<MpiBarrierFn>("MPI_Barrier");
    if (bcast == nullptr || barrier == nullptr) {
        PTO_HOST_LOG_ERROR(
            "DOMAIN", "[PTO-DOMAIN] Missing MPI symbol: " << (bcast == nullptr ? "MPI_Bcast" : "MPI_Barrier"));
        return false;
    }
    // A failed query cannot establish that we are the sender. Still join
    // the broadcast so that all ranks receive the same result from rank 0.
    auto getRank = GetMpiBootstrapFunc<MpiCommRankFn>("MPI_Comm_rank", "PMPI_Comm_rank");
    int rank = -1;
    const bool known = getRank != nullptr && getRank(kMpiCommWorld, &rank) == 0 && rank >= 0;
    isRoot = known && rank == 0;
    if (!known) {
        PTO_HOST_LOG_WARN("DOMAIN", "[PTO-DOMAIN] Cannot query MPI rank, skipping local root creation");
    }
    return true;
}

inline void DomainMpiBarrier()
{
    auto fn = GetMpiFunc<MpiBarrierFn>("MPI_Barrier");
    if (fn != nullptr) {
        fn(kMpiCommWorld);
    }
}

} // namespace detail
} // namespace domain
} // namespace comm
} // namespace pto

#endif // PTO_COMM_DOMAIN_HOST_DETAIL_MPI_HELPERS_HPP
