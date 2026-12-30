/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_IR_HPP
#define PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_IR_HPP

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pto/comm/async/ccu/ccu_go_size.hpp"
#include "pto/comm/async/ccu/ccu_request_types.hpp"

namespace pto::comm::ccu {

inline constexpr uint64_t kCostModelMsSizeBytes = CCU_MS_SIZE;
inline constexpr uint64_t kCostModelMaxLoopIterations = 8192ULL;
inline constexpr uint32_t kCostModelCcuSchedLoopCap = 16U;
inline constexpr uint32_t kCostModelCcuSchedMsPool = 128U;
inline constexpr uint32_t kCostModelCcuMsLoopCap = 128U;
inline constexpr uint32_t kCostModelCcuMsMsPool = 1024U;
inline constexpr uint32_t kCostModelA5CcuaCount = 4U;
inline constexpr uint32_t kCostModelMsPerCcuaGroup = 8U;
inline constexpr uint32_t kCostModelCcuaSampleLimit = 32U;

enum class CcuCostModelMode : uint32_t {
    ClosedFormEnvelope = 0, // O(1) continuous 3-term pipeline envelope (default)
    MultiStageWqeEvent = 1, // Generalized WQE event simulation
};

enum class CcuBranchScheduleMode : uint32_t {
    PureFull = 0,
    PureTail = 1,
    DualFullAndTail = 2,
};

// One parallel stage inside a CCU Loop body, bounded by EventWait barriers.
struct CcuStageDesc {
    uint32_t localMem2Ms{0};       // LocalCopy(CcuBuffer, LocalAddr) [T04]
    uint32_t localMs2Mem{0};       // LocalCopy(LocalAddr, CcuBuffer) [T10]
    uint32_t localMem2Mem{0};      // LocalCopy(LocalAddr, LocalAddr) [T11]
    uint32_t remoteWrite{0};       // Write(ch, RemoteAddr, CcuBuffer/LocalAddr) [T05/T07]
    uint32_t remoteWriteMem{0};    // Subset of remoteWrite sourced directly from LocalAddr HBM [T07]
    uint32_t remoteRead{0};        // Read(ch, CcuBuffer/LocalAddr, RemoteAddr) [T08/T06]
    uint32_t remoteReadMem{0};     // Subset of remoteRead written directly to LocalAddr HBM [T06]
    uint32_t remoteWriteReduce{0}; // WriteReduce(...)
    uint32_t remoteReadReduce{0};  // ReadReduce(...)
    uint32_t localReduceFanin{0};  // Max fan-in of LocalReduce in this stage (0 if none)

    bool Empty() const
    {
        return localMem2Ms == 0 && localMs2Mem == 0 && localMem2Mem == 0 && remoteWrite == 0 && remoteRead == 0 &&
               remoteWriteReduce == 0 && remoteReadReduce == 0 && localReduceFanin == 0;
    }

    bool HasLocalMsCopy() const { return (localMem2Ms + localMs2Mem) > 0; }
    bool HasLocalMemToMem() const { return localMem2Mem > 0; }
    bool HasLocalCopy() const { return (localMem2Ms + localMs2Mem + localMem2Mem) > 0; }
    bool HasRemoteWrite() const { return (remoteWrite + remoteWriteReduce) > 0; }
    bool HasDirectHbmRemoteWrite() const { return remoteWriteMem > 0; }
    bool HasRemoteRead() const { return (remoteRead + remoteReadReduce) > 0; }
    bool HasDirectHbmRemoteRead() const { return remoteReadMem > 0; }
    bool HasReduce() const { return localReduceFanin > 1; }
};

// Op-agnostic structural IR for one logical CCU LoopGroup, derived directly
// from Program::kStages metadata at registration time without runtime tracing.
struct CcuLoopGroupDesc {
    uint32_t groupIndex{0};
    uint32_t rankSize{1};
    uint32_t registeredMaxLoops{0};
    uint32_t msSlotsPerIter{1}; // 0 for direct-HBM stages (Broadcast/Gather/Scatter)
    uint32_t ckePerIter{1};
    bool symmetric{true};
    bool hasCollectiveSync{false};
    bool hasCrossCcuaReduceSlots{false}; // A5 Law #1 violation flag
    std::vector<CcuStageDesc> stages;

    uint32_t NumStages() const { return static_cast<uint32_t>(stages.size()); }
    bool UsesMsBanks() const { return msSlotsPerIter > 0U; }

    uint32_t TotalRemoteWrites() const
    {
        uint32_t total = 0;
        for (const auto& s : stages) {
            total += s.remoteWrite + s.remoteWriteReduce;
        }
        return total;
    }

    uint32_t TotalRemoteReads() const
    {
        uint32_t total = 0;
        for (const auto& s : stages) {
            total += s.remoteRead + s.remoteReadReduce;
        }
        return total;
    }

    uint32_t NetFanout() const { return TotalRemoteWrites() + TotalRemoteReads(); }

    uint32_t TotalLocalMemToMs() const
    {
        uint32_t total = 0;
        for (const auto& s : stages) {
            total += s.localMem2Ms;
        }
        return total;
    }

    uint32_t TotalLocalMsToMem() const
    {
        uint32_t total = 0;
        for (const auto& s : stages) {
            total += s.localMs2Mem;
        }
        return total;
    }

    uint32_t TotalLocalMemToMem() const
    {
        uint32_t total = 0;
        for (const auto& s : stages) {
            total += s.localMem2Mem;
        }
        return total;
    }

    uint32_t TotalLocalMsCopies() const { return TotalLocalMemToMs() + TotalLocalMsToMem(); }
    uint32_t TotalLocalCopies() const { return TotalLocalMsCopies() + TotalLocalMemToMem(); }

    bool HasReduce() const
    {
        for (const auto& s : stages) {
            if (s.HasReduce()) {
                return true;
            }
        }
        return false;
    }

    uint32_t ReduceFanin() const
    {
        uint32_t maxFanin = 0;
        for (const auto& s : stages) {
            maxFanin = std::max(maxFanin, s.localReduceFanin);
        }
        return maxFanin;
    }

    // A5 hardware legality law #1: LocalReduce strips bits[4:3] (ccua_id) from operand
    // MSIDs and executes strictly inside buffers[0]'s CCUA. All operand slots must share
    // ((slot / 8) % 4).
    static bool AreReduceSlotsSameCcua(const uint64_t* bufHandles, uint32_t count)
    {
        if (bufHandles == nullptr || count <= 1U) {
            return true;
        }
        const uint64_t ccua0 = (bufHandles[0] / kCostModelMsPerCcuaGroup) % kCostModelA5CcuaCount;
        for (uint32_t i = 1U; i < count; ++i) {
            if (((bufHandles[i] / kCostModelMsPerCcuaGroup) % kCostModelA5CcuaCount) != ccua0) {
                return false;
            }
        }
        return true;
    }

    // Count distinct A5 CCUAs (4 CCUAs, 8 contiguous MS per group, round-robin every 32 MS).
    static uint32_t CountActiveCcuas(uint64_t activeLoops, uint32_t msStride, uint32_t baseMsIdx = 0U)
    {
        if (activeLoops <= 1ULL || msStride == 0U) {
            return 1U;
        }
        const uint32_t sampleL = static_cast<uint32_t>(std::min<uint64_t>(activeLoops, kCostModelCcuaSampleLimit));
        uint32_t mask = 0U;
        for (uint32_t i = 0U; i < sampleL; ++i) {
            const uint32_t ccua = ((baseMsIdx + i * msStride) / kCostModelMsPerCcuaGroup) % kCostModelA5CcuaCount;
            mask |= (1U << ccua);
        }
        uint32_t count = 0U;
        for (uint32_t b = 0U; b < kCostModelA5CcuaCount; ++b) {
            count += (mask >> b) & 1U;
        }
        return std::max<uint32_t>(1U, count);
    }

    // Smallest odd multiple of 8 >= max(8, msSlotsPerIter * msPerLoop) to avoid 1/2-CCUA aliasing.
    uint32_t EffectiveMsInterleave(uint32_t msPerLoop) const
    {
        const uint32_t needed = std::max<uint32_t>(1U, msSlotsPerIter) * msPerLoop;
        if (needed <= kCostModelMsPerCcuaGroup) {
            return kCostModelMsPerCcuaGroup;
        }
        uint32_t groups = (needed + kCostModelMsPerCcuaGroup - 1U) / kCostModelMsPerCcuaGroup;
        if ((groups % 2U) == 0U) {
            groups += 1U;
        }
        return groups * kCostModelMsPerCcuaGroup;
    }

    // Maximum loop concurrency allowed by loopCap and MS pool.
    // Direct-HBM stages (msSlotsPerIter == 0) consume no MS banks and are only bounded by loopCap.
    uint32_t MaxLegalLoops(uint32_t maxLoopCap, uint32_t maxMsPool, uint32_t msPerLoop, bool pow2Only = true) const
    {
        uint32_t cap = std::min(maxLoopCap, kMaxParallelChunks);
        if (registeredMaxLoops > 0U && registeredMaxLoops < cap) {
            cap = registeredMaxLoops;
        }
        if (UsesMsBanks()) {
            const uint32_t interleave = EffectiveMsInterleave(msPerLoop);
            cap = std::min(cap, maxMsPool / interleave);
        }
        if (cap < kMinLoopCount) {
            return 0U;
        }
        if (!pow2Only) {
            return cap;
        }
        uint32_t pow2 = 1U;
        while (pow2 * 2U <= cap) {
            pow2 *= 2U;
        }
        return pow2 >= kMinLoopCount ? pow2 : 0U;
    }
};

struct CcuAcceleratorCapacity {
    uint32_t maxLoopCap{kCostModelCcuMsLoopCap};
    uint32_t maxMsPool{kCostModelCcuMsMsPool};
    uint32_t maxReduceSlotSpan{kCostModelMsPerCcuaGroup};
    uint32_t maxReduceMsPerLoop{1U};  // A5 Law #2: single LocalReduce instruction caps at 1 MS (4 KiB)
    bool allowUnrolledReduceMs{true}; // PTO unrolls wide Reduce into m separate 4 KiB LocalReduce calls
    std::array<uint32_t, 4> legalMsList{1U, 2U, 4U, 8U};

    static CcuAcceleratorCapacity ForLoopCapacity(uint32_t loopCapacity)
    {
        CcuAcceleratorCapacity cap;
        if (loopCapacity <= kCostModelCcuSchedLoopCap) {
            cap.maxLoopCap = kCostModelCcuSchedLoopCap;
            cap.maxMsPool = kCostModelCcuSchedMsPool;
        } else {
            cap.maxLoopCap = std::min(loopCapacity, kCostModelCcuMsLoopCap);
            cap.maxMsPool = kCostModelCcuMsMsPool;
        }
        return cap;
    }

    static CcuAcceleratorCapacity ForQuotas(
        uint32_t msBudget, uint32_t eventBudget, uint32_t loopCap = kMaxParallelChunks)
    {
        CcuAcceleratorCapacity cap;
        cap.maxMsPool = msBudget;
        cap.maxLoopCap = std::min({eventBudget, loopCap, kMaxParallelChunks});
        return cap;
    }

    bool IsLegalMsPerLoop(const CcuLoopGroupDesc& desc, uint32_t msPerLoop) const
    {
        if (msPerLoop == 0U || msPerLoop > CCU_MS_INTERLEAVE) {
            return false;
        }
        if (!desc.HasReduce()) {
            return true;
        }
        if (maxReduceSlotSpan > 0U && desc.msSlotsPerIter * msPerLoop > maxReduceSlotSpan) {
            return false;
        }
        if (!allowUnrolledReduceMs && maxReduceMsPerLoop > 0U && msPerLoop > maxReduceMsPerLoop) {
            return false;
        }
        return true;
    }
};

// Op-agnostic & rank-agnostic hardware atomic parameters.
// Applicability: calibrated on Ascend 950 (A5) with CANN 9.3.0 across 2/4/8-rank
// local HBM<->MS/HBM->HBM microbenchmarks, Broadcast/Gather/Scatter/Reduce, and
// MS-handoff AllReduce (8 KiB..8 MiB, CCU_SCHED and CCU_MS resource quotas).
struct CcuHardwareAtomicParams {
    double tCtrlKernel{1.4145313};
    double tCtrlSyncBase{2.4103125};
    double tCtrlSyncLogR{0.6890625};

    double tBranchTailBase{0.0};
    double tBranchTailPeer{0.0853125};
    double tBranchSplit{0.0};

    double bwLocalWPerCcua{197905.2};    // Per-CCUA HBM->MS (W) bandwidth (~198 GB/s)
    double bwLocalRPerCcua{149491.58};   // Per-CCUA MS->HBM (R) bandwidth (~150 GB/s)
    double bwLocalDieW{602580.0};        // Die-level HBM read ceiling for W (~603 GB/s)
    double bwLocalDieR{600500.0};        // Die-level HBM write ceiling for R (~601 GB/s)
    double rwOverlapGain{1.10385};       // Full-duplex W+R overlap gain
    double bwLocalMem2Mem{76380.0};      // Direct HBM->HBM bandwidth (T11)
    uint32_t mem2MemQueueDepth{16U};     // T11 hardware descriptor queue depth
    double directHbmM2mContention{0.55}; // Hybrid T06/T07 + T11 HBM DMA contention
    double bwLinkWrite{49846.875};
    double bwLinkRead{50462.5};
    double bwReduceSramPerCcua{225234.375}; // Per-CCUA LocalReduce SRAM R+W bandwidth
    double unidirLinkGain{1.055};           // Unidirectional vs full-duplex link gain (!symmetric)

    double incastBurstThreshKb{78.75};
    double incastWinThreshKb{3072.0};
    double incastWriteBurstDeg{0.000664375};
    double incastWriteWinDeg{6.09375e-07};
    double incastReadBurstDeg{0.0002};
    double incastReadWinDeg{1.5e-06};

    double tIssueLocal{0.0089080879};
    double tIssueRemote{0.0068};
    double tIssueReduce{0.018};

    double tLatLocalW{0.62865};
    double tLatLocalR{0.46551343};
    double tLatLocalMem2Mem{2.10160952};
    double tLatWrite{1.610625};
    double tLatRead{2.126875};
    double tLatDirectHbmWrite{0.41591};
    double tLatDirectHbmRead{0.0702};
    double tLatReduce{0.2546875};
    double tLatReduceFanin{0.0281640625};
    double tStragglerLogR{0.021171875};

    double cgStageLocalW{0.0029285569};
    double cgStageLocalR{0.0061998075};
    double cgStageWriteBase{0.0};
    double cgStageWriteFan{0.00284375};
    double cgStageReadBase{0.0};
    double cgStageReadFan{0.00025};
    double cgStageReduceBase{0.01184375};
    double cgStageReduceFan{0.0};
    double cgDrainScale{3.25};

    double cLLocal{0.012599991};
    double cLNet{0.008234375};
    double cLReduce{0.0};

    double cwLocal{0.0003872};
    double cwNetBase{0.0339375};
    double cwNetFan{0.0037734375};
    double cwKneeKb{34.890625};
    double ccuaLocalQueueScale{0.394921875};

    double tauSwitchLocal{0.0};
    double tauSwitchNet{0.0035};

    bool singleStageIsolation{true};

    static CcuHardwareAtomicParams DefaultCann930() { return CcuHardwareAtomicParams{}; }

    // PTO AIV CKE-trigger profile: CANN 9.3.0 hardware parameters plus measured AIV
    // descriptor row + dcci/dsb + MMIO CKE trigger + TWAIT control delta.
    static CcuHardwareAtomicParams DefaultPtoAivCke()
    {
        constexpr double kPtoAivCtrlKernelDeltaUs = 3.85;
        constexpr double kPtoAivCtrlSyncLogRDeltaUs = 0.90;
        CcuHardwareAtomicParams p = DefaultCann930();
        p.tCtrlKernel += kPtoAivCtrlKernelDeltaUs;
        p.tCtrlSyncLogR += kPtoAivCtrlSyncLogRDeltaUs;
        return p;
    }

    // Pure msprof LoopGroup hardware parameters (excludes host dispatch & sync).
    static CcuHardwareAtomicParams DefaultCann930LoopGroup()
    {
        CcuHardwareAtomicParams p;
        p.tCtrlKernel = 0.002475;
        p.tCtrlSyncBase = 0.0;
        p.tCtrlSyncLogR = 0.0;
        p.tBranchTailBase = 0.0;
        p.tBranchTailPeer = 0.0;
        p.tBranchSplit = 0.0;
        p.bwLinkWrite = 50320.611;
        p.bwLinkRead = 50684.392;
        p.incastBurstThreshKb = 37.021282;
        p.incastWinThreshKb = 11200.079;
        p.incastWriteBurstDeg = 0.00010471751;
        p.incastWriteWinDeg = 2.6075648e-06;
        p.incastReadBurstDeg = 0.0002;
        p.incastReadWinDeg = 5.0e-07;
        p.tIssueRemote = 0.006;
        p.tIssueReduce = 0.015;
        p.tLatWrite = 1.5904009;
        p.tLatRead = 2.0128636;
        p.tStragglerLogR = 0.000325;
        p.cgStageWriteFan = 0.00087004244;
        p.cgStageReadBase = 2.2375e-05;
        p.cgStageReadFan = 7.5260045e-05;
        p.cgStageReduceBase = 0.0019705836;
        p.cgStageReduceFan = 3.125e-06;
        p.cgDrainScale = 6.5267964;
        p.cLNet = 1.825e-05;
        p.cLReduce = 0.00676083;
        p.cwNetBase = 0.043032992;
        p.cwNetFan = 0.0039334347;
        p.cwKneeKb = 28.430786;
        p.tauSwitchLocal = 5.9875e-05;
        p.tauSwitchNet = 0.0114673;
        p.singleStageIsolation = true;
        return p;
    }

    // Parameter-selection profile for PTO LUT synthesis: uses noiseless msprof LoopGroup
    // hardware slopes while retaining TAIL-branch switching cost to prefer exact divisors.
    static CcuHardwareAtomicParams DefaultPtoAutoTune()
    {
        CcuHardwareAtomicParams p = DefaultCann930LoopGroup();
        p.tBranchTailPeer = DefaultCann930().tBranchTailPeer;
        return p;
    }
};

struct CcuStageSpec {
    CcuFusionOpKind op{CcuFusionOpKind::Reduce};
    uint32_t root{kCcuLocalRoot};
    bool privateEdge{false};
};

namespace detail {

inline CcuLoopGroupDesc BuildSingleCollectiveIr(
    CcuFusionOpKind op, uint32_t rankSize, bool symmetric, bool fusedMsBroadcast, bool skipBroadcastSelfCopy,
    uint32_t groupIndex)
{
    CcuLoopGroupDesc desc;
    desc.groupIndex = groupIndex;
    desc.rankSize = rankSize;
    desc.symmetric = symmetric;
    desc.hasCollectiveSync = (groupIndex == 0U);
    const uint32_t peers = rankSize > 1U ? (rankSize - 1U) : 0U;

    if (op == CcuFusionOpKind::Reduce) {
        // Batched reduction (rankSize > 8) reuses an 8-bank CCUA group per iteration.
        desc.msSlotsPerIter = std::min(rankSize, kCostModelMsPerCcuaGroup);
        CcuStageDesc s0;
        s0.localMem2Ms = 1U;
        s0.remoteRead = peers;
        CcuStageDesc s1;
        s1.localReduceFanin = rankSize;
        CcuStageDesc s2;
        s2.localMs2Mem = (fusedMsBroadcast && skipBroadcastSelfCopy) ? 0U : 1U;
        s2.remoteWrite = fusedMsBroadcast ? peers : 0U;
        desc.stages = {s0, s1, s2};
        return desc;
    }

    desc.msSlotsPerIter = 0U;
    CcuStageDesc s0;
    if (op == CcuFusionOpKind::Gather) {
        s0.remoteRead = peers;
        s0.remoteReadMem = peers;
        s0.localMem2Mem = 1U;
    } else if (op == CcuFusionOpKind::Broadcast) {
        s0.remoteWrite = peers;
        s0.remoteWriteMem = peers;
        s0.localMem2Mem = skipBroadcastSelfCopy ? 0U : 1U;
    } else {
        s0.remoteWrite = peers;
        s0.remoteWriteMem = peers;
        s0.localMem2Mem = 1U;
    }
    desc.stages.push_back(s0);
    return desc;
}

} // namespace detail

// Zero-intrusion IR derivation directly from Program::kStages metadata.
inline std::vector<CcuLoopGroupDesc> BuildCcuProgramLoopGroups(
    const CcuStageSpec* stages, size_t stageCount, uint32_t rankSize, uint32_t msEdges, uint32_t fixedRootStages,
    bool skipBroadcastSelfCopy = false)
{
    std::vector<CcuLoopGroupDesc> groups;
    if (stages == nullptr || stageCount == 0 || rankSize == 0) {
        return groups;
    }
    for (size_t i = 0; i < stageCount; ++i) {
        if (IsCcuRoutedStage(stages[i].op)) {
            continue;
        }
        if (i > 0 && (((msEdges >> (i - 1)) & 1U) != 0U)) {
            continue;
        }
        const bool symmetric = (((fixedRootStages >> i) & 1U) == 0U) && (stages[i].root == kCcuLocalRoot);
        const bool fusedMsBroadcast = (stages[i].op == CcuFusionOpKind::Reduce) && (((msEdges >> i) & 1U) != 0U) &&
                                      (i + 1 < stageCount) && (stages[i + 1].op == CcuFusionOpKind::Broadcast);
        groups.push_back(detail::BuildSingleCollectiveIr(
            stages[i].op, rankSize, symmetric, fusedMsBroadcast, skipBroadcastSelfCopy,
            static_cast<uint32_t>(groups.size())));
    }
    return groups;
}

template <typename StageArray>
inline std::vector<CcuLoopGroupDesc> BuildCcuProgramLoopGroups(
    const StageArray& stages, uint32_t rankSize, uint32_t msEdges, uint32_t fixedRootStages,
    bool skipBroadcastSelfCopy = false)
{
    std::vector<CcuStageSpec> specs;
    specs.reserve(stages.size());
    for (const auto& s : stages) {
        specs.push_back(CcuStageSpec{s.op, s.root, s.privateEdge});
    }
    return BuildCcuProgramLoopGroups(
        specs.data(), specs.size(), rankSize, msEdges, fixedRootStages, skipBroadcastSelfCopy);
}

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_IR_HPP
