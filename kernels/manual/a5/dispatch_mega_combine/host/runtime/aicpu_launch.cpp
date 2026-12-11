/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "pto/comm/logger/host_log.hpp"
#include "host/runtime/aicpu_launch.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

#include "host/runtime/comm_mpi.h"
#include "common/dispatch_mega_combine_tiling.h"

namespace {

void CheckAcl(aclError error, const char* action)
{
    if (error != ACL_SUCCESS)
        throw std::runtime_error(std::string(action) + " failed, acl error=" + std::to_string(error));
}

bool AllRanksSucceeded(bool local)
{
    const int rank = CommMpiRank();
    const int size = CommMpiSize();
    unsigned char ok = local ? 1 : 0;
    const auto states = CommMpiGather(&ok, 1, rank, size);
    if (rank == 0)
        ok = std::all_of(states.begin(), states.end(), [](unsigned char value) { return value != 0; });
    CommMpiBcast(ok);
    return ok != 0;
}

std::string ExecutableDirectory()
{
    std::unique_ptr<char, decltype(&std::free)> exe(realpath("/proc/self/exe", nullptr), &std::free);
    if (!exe)
        throw std::runtime_error("cannot locate executable for the AICPU operator manifest");
    const std::string path(exe.get());
    return path.substr(0, path.rfind('/'));
}

void SubmitCpu(aclrtFuncHandle function, aclrtStream stream, MegaMoeAicpuArgs& args)
{
    aclrtArgsHandle handle = nullptr;
    aclrtParamHandle param = nullptr;
    CheckAcl(aclrtKernelArgsInit(function, &handle), "initialize AICPU arguments");
    CheckAcl(aclrtKernelArgsAppend(handle, &args, sizeof(args), &param), "append AICPU arguments");
    CheckAcl(aclrtKernelArgsFinalize(handle), "finalize AICPU arguments");
    CheckAcl(aclrtLaunchKernelWithConfig(function, 1, stream, nullptr, handle, nullptr), "submit AICPU controller");
}

} // namespace

MegaMoeAicpuLauncher::~MegaMoeAicpuLauncher()
{
    if (commandStream_)
        aclrtDestroyStream(commandStream_);
    if (producerStream_)
        aclrtDestroyStream(producerStream_);
    if (stageStream_)
        aclrtDestroyStream(stageStream_);
    if (binary_)
        aclrtBinaryUnLoad(binary_);
    if (control_)
        aclrtFree(control_);
    if (host_)
        aclrtFreeHost(host_);
}

void MegaMoeAicpuLauncher::PrepareRuntimeEnvironment()
{
    // TSD reads this process's package configuration during SetDevice. Preload
    // the standard AICPU SO into CP1, where HCCL maps imported peer windows.
    const std::string runtime = ExecutableDirectory() + "/aicpu-runtime";
    const std::string config = runtime + "/conf/ascend_package_load.ini";
    if (access(config.c_str(), R_OK) != 0)
        throw std::runtime_error("missing MegaMoE AICPU preload configuration; rebuild MegaMoE");
    if (setenv("ASCEND_HOME_PATH", runtime.c_str(), 1) != 0)
        throw std::runtime_error("cannot select MegaMoE AICPU preload configuration");
}

void MegaMoeAicpuLauncher::Initialize(aclrtStream compute)
{
    std::string error;
    try {
        aclrtBinaryLoadOption mode{};
        mode.type = ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
        mode.value.cpuKernelMode = 0;
        aclrtBinaryLoadOptions options{&mode, 1};
        const std::string path = ExecutableDirectory() + "/lib/libmega_moe_aicpu.json";
        CheckAcl(aclrtBinaryLoadFromFile(path.c_str(), &options, &binary_), "load AICPU manifest");
        CheckAcl(aclrtBinaryGetFunction(binary_, "MegaMoeStage", &stage_), "resolve MegaMoeStage");
        CheckAcl(aclrtBinaryGetFunction(binary_, "MegaMoeProducer", &producer_), "resolve MegaMoeProducer");
        CheckAcl(aclrtCreateStream(&stageStream_), "create AICPU stage stream");
        CheckAcl(aclrtCreateStream(&producerStream_), "create AICPU producer stream");
        CheckAcl(aclrtCreateStream(&commandStream_), "create launch control DMA stream");
        // Any blocking launch can wait for go before the host has enqueued
        // its partners. Override the environment setting on our own streams.
        for (aclrtStream stream : {stageStream_, producerStream_, compute, commandStream_}) {
            aclrtStreamAttrValue modeValue{};
            modeValue.launchBlockingMode = ACL_STREAM_LAUNCH_BLOCKING_MODE_NON_BLOCKING;
            CheckAcl(
                aclrtSetStreamAttribute(stream, ACL_STREAM_LAUNCH_BLOCKING_MODE, &modeValue),
                "set non-blocking launch mode");
        }
        void* address = nullptr;
        CheckAcl(aclrtMalloc(&address, sizeof(*control_), ACL_MEM_MALLOC_HUGE_FIRST), "allocate AICPU control");
        control_ = static_cast<MegaMoeAicpuControl*>(address);
        address = nullptr;
        CheckAcl(aclrtMallocHost(&address, sizeof(*host_)), "allocate pinned launch state");
        host_ = static_cast<PinnedState*>(address);
    } catch (const std::exception& ex) {
        error = ex.what();
    }
    if (!AllRanksSucceeded(error.empty()))
        throw std::runtime_error(error.empty() ? "AICPU initialization failed on another rank" : error);
}

void MegaMoeAicpuLauncher::Publish(size_t offset)
{
    // The compute and both AICPU streams may be polling. Use a separate DMA
    // stream and a pinned source, kept alive until the command has completed.
    auto* destination = reinterpret_cast<unsigned char*>(control_) + offset;
    CheckAcl(
        aclrtMemcpyAsync(
            destination, sizeof(generation_), &host_->command, sizeof(generation_), ACL_MEMCPY_HOST_TO_DEVICE,
            commandStream_),
        "publish launch generation");
    CheckAcl(aclrtSynchronizeStreamWithTimeout(commandStream_, timeoutMs_), "join launch control DMA");
}

void MegaMoeAicpuLauncher::WaitForAdmission()
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs_);
    do {
        CheckAcl(
            aclrtMemcpyAsync(
                &host_->snapshot, sizeof(host_->snapshot), control_, sizeof(*control_), ACL_MEMCPY_DEVICE_TO_HOST,
                commandStream_),
            "read controller admission");
        CheckAcl(aclrtSynchronizeStreamWithTimeout(commandStream_, timeoutMs_), "join controller admission read");
        if (host_->snapshot.producerDone == generation_ && host_->snapshot.producerStatus != 0U)
            throw std::runtime_error(
                "Producer failed during admission, status=" + std::to_string(host_->snapshot.producerStatus));
        if (host_->snapshot.stagesAdmitted == generation_ && host_->snapshot.producerAdmitted == generation_ &&
            host_->snapshot.kernelReady == generation_)
            return;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    } while (std::chrono::steady_clock::now() < deadline);
    throw std::runtime_error(
        "controllers did not enter concurrently, generation=" + std::to_string(generation_) +
        " stage=" + std::to_string(host_->snapshot.stagesAdmitted) + " producer=" +
        std::to_string(host_->snapshot.producerAdmitted) + " mixed=" + std::to_string(host_->snapshot.kernelReady));
}

void MegaMoeAicpuLauncher::CancelBeforeGo(aclrtStream compute, unsigned submitted)
{
    if (submitted == 0)
        return;
    try {
        Publish(offsetof(MegaMoeAicpuControl, cancel));
        const aclrtStream streams[] = {stageStream_, producerStream_, compute};
        for (unsigned i = 0; i < submitted; ++i) {
            CheckAcl(aclrtSynchronizeStreamWithTimeout(streams[i], timeoutMs_), "join cancelled launch stream");
        }
    } catch (const std::exception& error) {
        CommMpiAbort(error.what());
    }
}

void MegaMoeAicpuLauncher::LaunchAndJoin(const MegaMoeLaunchArgs& launch, aclrtStream compute)
{
    unsigned submitted = 0;
    std::string error;
    ++generation_;
    host_->command = generation_;
    try {
        if (generation_ == 0)
            throw std::runtime_error("exhausted AICPU launch generations");
        CheckAcl(aclrtMemset(control_, sizeof(*control_), 0, sizeof(*control_)), "clear AICPU control");
        MegaMoeAicpuTiling binding{reinterpret_cast<uint64_t>(control_), generation_, 0};
        auto* bindingDevice = static_cast<unsigned char*>(launch.tiling) + offsetof(MegaMoeTilingData, aicpuControl);
        CheckAcl(
            aclrtMemcpy(bindingDevice, sizeof(binding), &binding, sizeof(binding), ACL_MEMCPY_HOST_TO_DEVICE),
            "set AICPU launch generation");
        MegaMoeAicpuArgs args{
            reinterpret_cast<uint64_t>(launch.workspace),
            reinterpret_cast<uint64_t>(launch.tiling),
            binding.controlAddress,
            generation_,
            0U,
            reinterpret_cast<uint64_t>(launch.expert_idx),
            reinterpret_cast<uint64_t>(launch.expert_token_nums)};
        // An enqueue can report an error after work reaches the stream.
        // Include each attempted stream in cancellation before entering ACL.
        submitted = 1;
        SubmitCpu(stage_, stageStream_, args);
        submitted = 2;
        SubmitCpu(producer_, producerStream_, args);
        (void)aclrtGetLastError(ACL_RT_THREAD_LEVEL);
        submitted = 3;
        launchMegaMoe(launch, compute);
        CheckAcl(aclrtGetLastError(ACL_RT_THREAD_LEVEL), "submit mixed MegaMoE kernel");
    } catch (const std::exception& ex) {
        error = ex.what();
    }
    // Mixed kernels wait before any collective. One failed rank must never
    // leave the remaining ranks inside a Front/StartSync exchange.
    bool ready = AllRanksSucceeded(error.empty());
    if (ready) {
        try {
            WaitForAdmission();
        } catch (const std::exception& ex) {
            error = ex.what();
        }
        ready = AllRanksSucceeded(error.empty());
    }
    const bool beforeGo = !ready;
    if (ready) {
        try {
            Publish(offsetof(MegaMoeAicpuControl, go));
        } catch (const std::exception& ex) {
            error = ex.what();
        }
        ready = AllRanksSucceeded(error.empty());
    }
    if (!ready) {
        const char* reason = error.empty() ? "AICPU launch failed on another rank" : error.c_str();
        if (!beforeGo)
            CommMpiAbort(reason);
        CancelBeforeGo(compute, submitted);
        throw std::runtime_error(reason);
    }

    try {
        CheckAcl(aclrtSynchronizeStreamWithTimeout(compute, timeoutMs_), "join mixed MegaMoE kernel");
        CheckAcl(aclrtSynchronizeStreamWithTimeout(stageStream_, timeoutMs_), "join AICPU stage controller");
        CheckAcl(aclrtSynchronizeStreamWithTimeout(producerStream_, timeoutMs_), "join AICPU ticket producer");
        MegaMoeAicpuControl result{};
        CheckAcl(
            aclrtMemcpy(&result, sizeof(result), control_, sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST),
            "read AICPU completion");
        if (result.stagesDone != generation_ || result.producerDone != generation_ || result.stagesStatus != 0 ||
            result.producerStatus != 0) {
            throw std::runtime_error(
                "invalid AICPU completion, generation=" + std::to_string(generation_) + " stage_done=" +
                std::to_string(result.stagesDone) + " stage_status=" + std::to_string(result.stagesStatus) +
                " producer_done=" + std::to_string(result.producerDone) +
                " producer_status=" + std::to_string(result.producerStatus));
        }
    } catch (const std::exception& ex) {
        // Read the last control boundary on the command stream with a
        // bounded wait. Do not free argument buffers after a device fault.
        constexpr int kFailureSnapshotTimeoutMs = 1000;
        if (aclrtMemcpyAsync(
                &host_->snapshot, sizeof(host_->snapshot), control_, sizeof(*control_), ACL_MEMCPY_DEVICE_TO_HOST,
                commandStream_) == ACL_SUCCESS &&
            aclrtSynchronizeStreamWithTimeout(commandStream_, kFailureSnapshotTimeoutMs) == ACL_SUCCESS) {
            const auto& stalled = host_->snapshot;
            PTO_HOST_LOG_ERROR(
                "MegaMoE", "AICPU failure state rank="
                               << CommMpiRank() << " generation=" << generation_ << " kernel=" << stalled.kernelReady
                               << " front=" << stalled.frontEpochReady << " source=" << stalled.sourcePrefixReady
                               << " metadata=" << stalled.metadataComplete << " stage_done=" << stalled.stagesDone
                               << " stage_status=" << stalled.stagesStatus << " producer_done=" << stalled.producerDone
                               << " producer_status=" << stalled.producerStatus
                               << " ready_tail=" << stalled.gmm1ReadyTail);
        }
        CommMpiAbort(ex.what());
    }
    CommMpiBarrier();
}
