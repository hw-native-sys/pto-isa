/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include "pto/comm/logger/host_log.hpp"
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <type_traits>
#include <vector>

using MPI_Comm = int;
#define COMM_MPI_COMM_WORLD ((MPI_Comm)0x44000000)
using MPI_Datatype = int;
#define COMM_MPI_CHAR ((MPI_Datatype)0x4c000101)

using MpiInitFunc = int (*)(int*, char***);
using MpiCommSizeFunc = int (*)(MPI_Comm, int*);
using MpiCommRankFunc = int (*)(MPI_Comm, int*);
using MpiBcastFunc = int (*)(void*, int, MPI_Datatype, int, MPI_Comm);
using MpiGatherFunc = int (*)(const void*, int, MPI_Datatype, void*, int, MPI_Datatype, int, MPI_Comm);
using MpiBarrierFunc = int (*)(MPI_Comm);
using MpiFinalizeFunc = int (*)();
using MpiAbortFunc = int (*)(MPI_Comm, int);

inline void*& CommMpiHandle()
{
    static void* handle = nullptr;
    return handle;
}

inline void* CommMpiLoadLibrary()
{
    void*& h = CommMpiHandle();
    if (h) {
        return h;
    }

    const char* envPath = std::getenv("MPI_LIB_PATH");
    if (envPath != nullptr) {
        h = dlopen(envPath, RTLD_NOW);
        if (h != nullptr) {
            return h;
        }
    }

    static const char* candidates[] = {
        "libmpi.so",
        "libmpich.so",
        nullptr,
    };
    for (int i = 0; candidates[i] != nullptr; ++i) {
        h = dlopen(candidates[i], RTLD_NOW);
        if (h != nullptr) {
            return h;
        }
    }

    PTO_HOST_LOG_ERROR("MegaMoE", "[ERROR] Cannot find MPI library. Set MPI_LIB_PATH to libmpi.so path.");
    return nullptr;
}

template <typename T>
inline T CommMpiGetFunc(const char* name)
{
    void* h = CommMpiLoadLibrary();
    if (h == nullptr) {
        return nullptr;
    }
    return reinterpret_cast<T>(dlsym(h, name));
}

[[noreturn]] inline void CommMpiAbort(const char* reason)
{
    PTO_HOST_LOG_ERROR("MegaMoE", "aborting MPI job: " << reason);
    const auto abortFn = CommMpiGetFunc<MpiAbortFunc>("MPI_Abort");
    if (abortFn != nullptr) {
        abortFn(COMM_MPI_COMM_WORLD, EXIT_FAILURE);
    }
    // MPI_Abort should not return. Do not unwind live device resources.
    std::_Exit(EXIT_FAILURE);
}

inline void RequireRankSuccess(int result, const char* operation)
{
    if (result != 0) {
        PTO_HOST_LOG_ERROR("MegaMoE", operation << " failed, ret=" << result);
        CommMpiAbort(operation);
    }
}

template <typename T>
inline T CommMpiRequireFunc(const char* name)
{
    const auto fn = CommMpiGetFunc<T>(name);
    if (fn == nullptr)
        CommMpiAbort(name);
    return fn;
}

inline bool CommMpiInit(int* argc, char*** argv)
{
    // MPI_Abort is only valid after MPI_Init. Reject a missing required
    // entry point before initialization rather than silently skipping it.
    const auto fn = CommMpiGetFunc<MpiInitFunc>("MPI_Init");
    if (fn == nullptr || CommMpiGetFunc<MpiAbortFunc>("MPI_Abort") == nullptr ||
        CommMpiGetFunc<MpiFinalizeFunc>("MPI_Finalize") == nullptr ||
        CommMpiGetFunc<MpiCommRankFunc>("MPI_Comm_rank") == nullptr ||
        CommMpiGetFunc<MpiCommSizeFunc>("MPI_Comm_size") == nullptr ||
        CommMpiGetFunc<MpiBcastFunc>("MPI_Bcast") == nullptr ||
        CommMpiGetFunc<MpiGatherFunc>("MPI_Gather") == nullptr ||
        CommMpiGetFunc<MpiBarrierFunc>("MPI_Barrier") == nullptr) {
        PTO_HOST_LOG_ERROR("MegaMoE", "MPI library is missing required entry points");
        return false;
    }
    return fn(argc, argv) == 0;
}

inline void CommMpiFinalize()
{
    const auto fn = CommMpiGetFunc<MpiFinalizeFunc>("MPI_Finalize");
    if (fn != nullptr)
        fn();

    // The example opens exactly one MPI library, used until finalization.
    void*& handle = CommMpiHandle();
    if (handle != nullptr) {
        dlclose(handle);
        handle = nullptr;
    }
}

inline int CommMpiRank()
{
    int rank = 0;
    static const auto fn = CommMpiRequireFunc<MpiCommRankFunc>("MPI_Comm_rank");
    RequireRankSuccess(fn(COMM_MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    return rank;
}

inline int CommMpiSize()
{
    int size = 0;
    static const auto fn = CommMpiRequireFunc<MpiCommSizeFunc>("MPI_Comm_size");
    RequireRankSuccess(fn(COMM_MPI_COMM_WORLD, &size), "MPI_Comm_size");
    return size;
}

template <typename T>
inline void CommMpiBcast(T& value)
{
    static_assert(std::is_trivially_copyable_v<T>);
    static const auto fn = CommMpiRequireFunc<MpiBcastFunc>("MPI_Bcast");
    RequireRankSuccess(fn(&value, sizeof(T), COMM_MPI_CHAR, 0, COMM_MPI_COMM_WORLD), "MPI_Bcast");
}

template <typename T>
inline std::vector<T> CommMpiGather(const T* local, size_t count, int rank, int ranks)
{
    static_assert(std::is_trivially_copyable_v<T>);
    std::vector<T> gathered(rank == 0 ? count * static_cast<size_t>(ranks) : 0U);
    if (count > static_cast<size_t>(INT32_MAX) / sizeof(T))
        CommMpiAbort("MPI_Gather byte count exceeds INT_MAX");
    const int bytes = static_cast<int>(count * sizeof(T));
    static const auto fn = CommMpiRequireFunc<MpiGatherFunc>("MPI_Gather");
    RequireRankSuccess(
        fn(local, bytes, COMM_MPI_CHAR, gathered.data(), bytes, COMM_MPI_CHAR, 0, COMM_MPI_COMM_WORLD), "MPI_Gather");
    return gathered;
}

inline void CommMpiBarrier()
{
    static const auto fn = CommMpiRequireFunc<MpiBarrierFunc>("MPI_Barrier");
    RequireRankSuccess(fn(COMM_MPI_COMM_WORLD), "MPI_Barrier");
}
