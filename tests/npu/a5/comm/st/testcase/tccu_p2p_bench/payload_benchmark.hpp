/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TEST_CCU_P2P_PAYLOAD_BENCHMARK_HPP
#define PTO_TEST_CCU_P2P_PAYLOAD_BENCHMARK_HPP

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <vector>

#include "pto/comm/async/ccu/ccu_register.hpp"
#include "../ccu_test_main.hpp"

extern "C" void launch_p2p_payload_bench(
    void* stream, uint64_t gateVA, uint64_t doneVA, uint64_t samplesVA, uint32_t warmup, uint32_t rounds);

namespace pto::comm::ccu::st {

namespace payload_bench {

struct Config {
    const char* path;
    uint32_t lanes;
    uint32_t chunk;
    uint32_t banks;
};

struct SynthArgs {
    Config config;
    ChannelHandle channel;
    bool put;
    CcuEventHandle gate;
};

constexpr uint32_t kWarmup = 8;
constexpr uint32_t kRounds = 41;
constexpr uint32_t kGuard = 64;
constexpr uint32_t kMaxBytes = 16 * 1024 * 1024;
constexpr std::array<uint32_t, 9> kSizes{64, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, kMaxBytes};
constexpr std::array<Config, 15> kConfigs{{
    {"direct", 0, 0, 0},
    {"ms_serial", 1, 4096, 1},
    {"ms_serial", 1, 32768, 8},
    {"direct_group", 2, 4096, 0},
    {"direct_group", 8, 4096, 0},
    {"direct_group", 16, 4096, 0},
    {"direct_group", 2, 32768, 0},
    {"direct_group", 8, 32768, 0},
    {"direct_group", 16, 32768, 0},
    {"ms_group", 2, 4096, 1},
    {"ms_group", 8, 4096, 1},
    {"ms_group", 16, 4096, 1},
    {"ms_group", 2, 32768, 8},
    {"ms_group", 8, 32768, 8},
    {"ms_group", 16, 32768, 8},
}};

using pto::comm::ccu::detail::RequireCcuSuccess;

inline void MoveChunk(
    const SynthArgs& args, accu::LocalAddr local, accu::RemoteAddr remote, accu::Variable len, accu::Event event,
    const accu::CcuBuffer* ms)
{
    if (ms == nullptr) {
        const auto result = args.put ? accu::Write(args.channel, remote, local, len, event) :
                                       accu::Read(args.channel, local, remote, len, event);
        RequireCcuSuccess(result, "payload bench direct transfer");
    } else {
        const auto intoMs =
            args.put ? accu::LocalCopy(*ms, local, len, event) : accu::Read(args.channel, *ms, remote, len, event);
        RequireCcuSuccess(intoMs, "payload bench inbound transfer");
        RequireCcuSuccess(accu::EventWait(event), "payload bench inbound wait");
        const auto fromMs =
            args.put ? accu::Write(args.channel, remote, *ms, len, event) : accu::LocalCopy(local, *ms, len, event);
        RequireCcuSuccess(fromMs, "payload bench outbound transfer");
    }
    RequireCcuSuccess(accu::EventWait(event), "payload bench transfer wait");
}

inline CcuResult Synth(::CcuKernelArg opaque)
{
    try {
        const auto& args = *static_cast<const SynthArgs*>(opaque);
        accu::Variable localVa, remoteVa, localToken, remoteToken, doneVa, bytes, rounds;
        accu::Variable loopOffset, loopCount, parallel, tail;
        const std::array<accu::Variable, 11> vars{localVa, remoteVa,   localToken, remoteToken, doneVa, bytes,
                                                  rounds,  loopOffset, loopCount,  parallel,    tail};
        for (uint32_t i = 0; i < vars.size(); ++i) {
            RequireCcuSuccess(accu::LoadArg(vars[i], i), "payload bench launch argument");
        }
        auto gate = args.gate == 0 ? accu::Event{} : accu::Event{args.gate};
        accu::Variable completed;
        completed = uint64_t{0};
        accu::Variable one, minusOne;
        one = uint64_t{1};
        minusOne = UINT64_MAX;
        accu::Address localBase, remoteBase;
        localBase = localVa;
        remoteBase = remoteVa;
        const auto& cfg = args.config;
        CCU_DO
        {
            RequireCcuSuccess(accu::EventWait(gate, CCU_GATE_MASK), "payload bench wait for AIV");
            if (cfg.lanes > 1) {
                CcuLoopGroupExecutor executor;
                if (executor.Init(cfg.lanes, cfg.banks, cfg.chunk) != HcclResult::HCCL_SUCCESS) {
                    return CcuResult::CCU_E_PARA;
                }
                accu::LocalAddr local[2];
                accu::RemoteAddr remote[2];
                accu::Variable length[2];
                auto bindChunk = [&](uint32_t slot, accu::Variable offset, accu::Variable len) {
                    OverwriteLoopAddr(local[slot].addr, localBase, offset);
                    OverwriteLoopAddr(remote[slot].addr, remoteBase, offset);
                    local[slot].token = localToken;
                    remote[slot].token = remoteToken;
                    length[slot] = len;
                };
                auto moveChunk = [&](uint32_t slot) {
                    MoveChunk(
                        args, local[slot], remote[slot], length[slot], executor.Event(slot), executor.Buffers(slot));
                };
                executor.Emit(loopOffset, loopCount, parallel, tail, bindChunk, moveChunk);
            } else {
                accu::LocalAddr local;
                accu::RemoteAddr remote;
                local.addr = localBase;
                remote.addr = remoteBase;
                local.token = localToken;
                remote.token = remoteToken;
                accu::Event moved;
                if (cfg.banks == 0) {
                    MoveChunk(args, local, remote, bytes, moved, nullptr);
                } else {
                    accu::Array<accu::CcuBuffer> ms(cfg.banks);
                    accu::Variable count, chunk;
                    count = loopCount;
                    chunk = cfg.chunk;
                    CCU_IF(count != 0)
                    {
                        CCU_DO
                        {
                            MoveChunk(args, local, remote, chunk, moved, &ms[0]);
                            local.addr = local.addr + chunk;
                            remote.addr = remote.addr + chunk;
                            count = count + minusOne;
                        }
                        CCU_WHILE(count != 0);
                    }
                    CCU_IF(tail != 0) { MoveChunk(args, local, remote, tail, moved, &ms[0]); }
                }
            }
            completed = completed + one;
            RequireCcuSuccess(accu::Store(doneVa, completed), "payload bench publish completion");
            rounds = rounds + minusOne;
        }
        CCU_WHILE(rounds != 0);
        return CcuResult::CCU_SUCCESS;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "payload bench synthesis failed: %s\n", ex.what());
        return CcuResult::CCU_E_INTERNAL;
    }
}

class Program {
public:
    Program() = default;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    ~Program()
    {
        if (instance_ != 0) {
            HcommCcuInsDestroy(instance_);
        }
    }

    CcuResult Register(SynthArgs args, uint32_t die)
    {
        HcommCcuResDescHandle desc = 0;
        auto result = HcommCcuInsResDescCreate(die, &desc);
        if (result != CcuResult::CCU_SUCCESS) {
            return result;
        }
        const auto* synth = reinterpret_cast<const void*>(&Synth);
        const void* input[] = {&args};
        const char* stage = "query kernel resources";
        result = HcommCcuKernelQueryResReq(synth, input, 1, desc);
        if (result == CcuResult::CCU_SUCCESS) {
            stage = "set thread count";
            result = HcommCcuInsResDescSetNum(desc, HCOMM_CCU_RES_TYPE_CCU_THREAD, 1);
        }
        if (result == CcuResult::CCU_SUCCESS) {
            stage = "create instance";
            result = HcommCcuInsCreate(&desc, 1, &instance_);
        }
        HcommCcuInsResDescDestroy(desc);
        if (result != CcuResult::CCU_SUCCESS) {
            return ReportRegistration(stage, result);
        }
        result = HcommCcuEventAlloc(instance_, static_cast<uint8_t>(die), 1, &args.gate);
        if (result != CcuResult::CCU_SUCCESS) {
            return ReportRegistration("allocate gate", result);
        }
        result = HcommCcuEventGetAddr(args.gate, 0, &gateVA_);
        if (result != CcuResult::CCU_SUCCESS || gateVA_ == 0) {
            return ReportRegistration("map gate", CcuResult::CCU_E_INTERNAL);
        }
        result = HcommCcuKernelRegisterStart(instance_);
        if (result != CcuResult::CCU_SUCCESS) {
            return ReportRegistration("begin registration", result);
        }
        result = HcommCcuKernelRegister(instance_, die, "pto_p2p_payload_bench", synth, input, 1, &kernel_);
        const auto end = HcommCcuKernelRegisterEnd(instance_);
        if (result != CcuResult::CCU_SUCCESS) {
            return ReportRegistration("register kernel", result);
        }
        return end == CcuResult::CCU_SUCCESS ? end : ReportRegistration("translate kernel", end);
    }

    CcuResult Launch(
        ThreadHandle thread, const Config& config, const CcuP2pWindow& local, const CcuP2pWindow& remote,
        uint64_t doneVA, uint32_t bytes) const
    {
        GoSize size{};
        if (config.lanes > 1) {
            size = CalcGoSize(bytes, GoConfig{config.lanes, config.banks, config.chunk});
        } else if (config.banks != 0) {
            size.loopIterNum = bytes / config.chunk;
            size.residual = bytes % config.chunk;
        }
        const uint64_t args[] = {local.base,   remote.base,       local.token,     remote.token,     doneVA,
                                 bytes,        kWarmup + kRounds, size.addrOffset, size.loopIterNum, size.parallelParam,
                                 size.residual};
        return HcommCcuKernelLaunch(thread, kernel_, args, std::size(args));
    }

    uint64_t GateVA() const { return gateVA_; }

private:
    static CcuResult ReportRegistration(const char* stage, CcuResult result)
    {
        std::fprintf(stderr, "payload bench %s failed: %d\n", stage, static_cast<int>(result));
        return result;
    }

    CcuInsHandle instance_{0};
    CcuKernelHandle kernel_{0};
    uint64_t gateVA_{0};
};

inline uint8_t Pattern(size_t offset, uint32_t salt)
{
    return static_cast<uint8_t>(1 + ((offset * 61 + (offset >> 8) * 7 + (offset >> 16) * 31 + salt) % 251));
}

inline void Run(CcuDevice& device, int rank, bool smoke)
{
    std::array<CcuP2pWindow, 2> windows{};
    auto& local = windows[rank];
    local.bytes = kMaxBytes + kGuard;
    ASSERT_TRUE(device.Alloc(local.bytes, local.base));
    ASSERT_TRUE(device.MemToken(local.base, local.bytes, local.token));
    for (int r = 0; r < 2; ++r) {
        CommMpiBcast(&windows[r], sizeof(CcuP2pWindow), COMM_MPI_CHAR, r);
    }

    aclrtStream aiv = nullptr;
    aclrtStream ccu = nullptr;
    ThreadHandle thread{};
    uint64_t doneVA = 0;
    uint64_t samplesVA = 0;
    std::array<uint64_t, kRounds> samples{};
    if (rank == 0) {
        ASSERT_TRUE(device.CreateStream(aiv));
        ASSERT_TRUE(device.CreateStream(ccu));
        ASSERT_TRUE(device.Alloc(sizeof(samples), samplesVA));
        ASSERT_TRUE(device.Alloc(kGuard, doneVA));
        ASSERT_EQ(HcclThreadAcquireWithStream(device.Comm(), COMM_ENGINE_CCU, ccu, 1, &thread), HCCL_SUCCESS);
        ASSERT_EQ(BindActiveCcuInstance(device.Comm(), device.ChannelDie()), CcuResult::CCU_SUCCESS);
        const char* mode = std::getenv("HCCL_OP_EXPANSION_MODE");
        std::printf(
            "P2P_PAYLOAD_CONFIG mode=%s die=%u banks=%u events=%u samples=%u warmup=%u\n",
            mode != nullptr ? mode : "unset", BoundCcuDieBudgetSlot().dieId, ActiveCcuMsBudget(),
            ActiveCcuEventBudget(), kRounds, kWarmup);
    }

    auto* dev = reinterpret_cast<void*>(local.base);
    std::vector<uint8_t> data(local.bytes);
    std::vector<uint8_t> verify(local.bytes);
    uint32_t salt = 0;
    for (const bool put : {true, false}) {
        for (const auto& cfg : kConfigs) {
            if (smoke && cfg.lanes > 2 && cfg.lanes != 16) {
                continue;
            }
            Program program;
            int ready = 1;
            if (rank == 0) {
                const auto result =
                    program.Register({cfg, device.Channels().front(), put, 0}, BoundCcuDieBudgetSlot().dieId);
                ready = result == CcuResult::CCU_SUCCESS;
                if (!ready) {
                    std::printf(
                        "P2P_PAYLOAD_UNAVAILABLE %s %s %u %u %u status=%d\n", put ? "put" : "get", cfg.path, cfg.lanes,
                        cfg.chunk, cfg.banks, static_cast<int>(result));
                }
            }
            CommMpiBcast(&ready, sizeof(ready), COMM_MPI_CHAR, 0);
            if (!ready) {
                ASSERT_NE(cfg.lanes, 0u);
                continue;
            }
            for (const uint32_t bytes : kSizes) {
                if (smoke && bytes != 64 && bytes != 65536 && bytes != kMaxBytes) {
                    continue;
                }
                ++salt;
                const uint32_t extent = bytes + kGuard;
                const int source = put ? 0 : 1;
                if (rank == source) {
                    for (uint32_t i = 0; i < bytes; ++i) {
                        data[i] = Pattern(i, salt);
                    }
                    ASSERT_EQ(
                        aclrtMemcpy(dev, local.bytes, data.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), ACL_SUCCESS);
                } else {
                    ASSERT_EQ(aclrtMemset(dev, extent, 0, extent), ACL_SUCCESS);
                }
                if (rank == 0) {
                    auto* done = reinterpret_cast<void*>(doneVA);
                    ASSERT_EQ(aclrtMemset(done, kGuard, 0, kGuard), ACL_SUCCESS);
                }
                CommMpiBarrier();

                if (rank == 0) {
                    std::fflush(stdout);
                    ASSERT_EQ(
                        program.Launch(thread, cfg, windows[0], windows[1], doneVA, bytes), CcuResult::CCU_SUCCESS)
                        << cfg.path << " bytes=" << bytes;
                    launch_p2p_payload_bench(aiv, program.GateVA(), doneVA, samplesVA, kWarmup, kRounds);
                    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(aiv, kTestTimeoutMs), ACL_SUCCESS);
                    ASSERT_EQ(aclrtSynchronizeStreamWithTimeout(ccu, kTestTimeoutMs), ACL_SUCCESS)
                        << cfg.path << " bytes=" << bytes;
                    ASSERT_EQ(
                        aclrtMemcpy(
                            samples.data(), sizeof(samples), reinterpret_cast<void*>(samplesVA), sizeof(samples),
                            ACL_MEMCPY_DEVICE_TO_HOST),
                        ACL_SUCCESS);
                    std::sort(samples.begin(), samples.end());
                    ASSERT_GT(samples.front(), 0u);
                }
                CommMpiBarrier();
                int correct = 1;
                if (rank != source) {
                    ASSERT_EQ(
                        aclrtMemcpy(verify.data(), verify.size(), dev, extent, ACL_MEMCPY_DEVICE_TO_HOST), ACL_SUCCESS);
                    for (uint32_t i = 0; i < extent; ++i) {
                        const auto expected = i < bytes ? Pattern(i, salt) : 0;
                        if (verify[i] != expected) {
                            correct = 0;
                            std::fprintf(
                                stderr, "payload bench mismatch at %u in %s %s lanes=%u chunk=%u bytes=%u\n", i,
                                put ? "put" : "get", cfg.path, cfg.lanes, cfg.chunk, bytes);
                            break;
                        }
                    }
                }
                CommMpiBcast(&correct, sizeof(correct), COMM_MPI_CHAR, 1 - source);
                ASSERT_EQ(correct, 1);
                if (rank == 0) {
                    std::printf(
                        "P2P_PAYLOAD %s,%s,%u,%u,%u,%u,%llu,%llu\n", put ? "put" : "get", cfg.path, cfg.lanes,
                        cfg.chunk, cfg.banks * cfg.lanes, bytes,
                        static_cast<unsigned long long>(samples[samples.size() / 2]),
                        static_cast<unsigned long long>(samples[(kRounds * 95 + 99) / 100 - 1]));
                }
            }
        }
    }
}

} // namespace payload_bench
} // namespace pto::comm::ccu::st
#endif
