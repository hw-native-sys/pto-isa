/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_EVAL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_EVAL_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "pto/comm/async/ccu/ccu_cost_model_ir.hpp"

namespace pto::comm::ccu::detail {

inline constexpr double kBytesPerKiB = 1024.0;
inline constexpr double kCostModelInfinity = 1e18;
inline constexpr double kCostModelMinPositiveUs = 1e-6;
inline constexpr double kCostModelTieRoundScale = 10000.0;
inline constexpr double kUnidirDirectHbmContentionScale = 0.25;
inline constexpr double kOuterWaveDrainFactor = 0.5;
inline constexpr double kLocalCopyClFactor = 0.5;
inline constexpr double kExtraStageBarrierScale = 0.5;

inline uint64_t CostCeilDivU64(uint64_t a, uint64_t b)
{
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    return (a + b - 1ULL) / b;
}

struct CostBranchPartition {
    CcuBranchScheduleMode mode{CcuBranchScheduleMode::PureFull};
    uint64_t fullBytes{0};
    uint64_t tailBytes{0};
};

struct CostSegmentEval {
    double bwResourceA{0.0};
    double bwIssueB{0.0};
    double bwCreditC{0.0};
    double bwEffective{0.0};
    double tBaseUs{0.0};
    double tLife1Us{0.0};
    double tLifeLUs{0.0};
    double tIssueIterUs{0.0};
    double cgUsPerKb{0.0};
    double cgDrainUsPerKb{0.0};
    double cLUsPerLoop{0.0};
    double cwUsPerKb{0.0};
    double tauSwitchUs{0.0};
    uint64_t activeContexts{0};
    uint32_t activeCcuas{1};
    double tTailOverheadUs{0.0};
    double tExecUs{0.0};
};

struct CostBandwidthBreakdown {
    double bwResourceA{0.0};
    double bwLocalW{0.0};
    double bwLocalR{0.0};
    double bwReduce{kCostModelInfinity};
    uint32_t fanW{0};
    uint32_t fanR{0};
    uint32_t fan{0};
    bool isHybridDirectM2m{false};
};

inline CostBranchPartition PartitionFullAndTail(uint64_t sliceBytes, uint32_t loopCount, uint64_t grainBytes)
{
    const uint64_t loopSize = static_cast<uint64_t>(loopCount) * grainBytes;
    const uint64_t maxSlice = loopSize * kCostModelMaxLoopIterations;
    const uint64_t fullGroups =
        (sliceBytes == maxSlice) ? (kCostModelMaxLoopIterations - 1ULL) : (sliceBytes / loopSize);
    const uint64_t fullBytes = fullGroups * loopSize;
    const uint64_t tailBytes = sliceBytes - fullBytes;

    CostBranchPartition part;
    part.fullBytes = fullBytes;
    part.tailBytes = tailBytes;
    if (fullBytes > 0 && tailBytes == 0) {
        part.mode = CcuBranchScheduleMode::PureFull;
    } else if (fullBytes == 0) {
        part.mode = CcuBranchScheduleMode::PureTail;
    } else {
        part.mode = CcuBranchScheduleMode::DualFullAndTail;
    }
    return part;
}

inline double ComputeSyncOverheadUs(uint32_t rankSize, const CcuHardwareAtomicParams& hw)
{
    constexpr double kSyncRankDivisor = 2.0;
    const double rankRatio = std::max(1.0, static_cast<double>(rankSize) / kSyncRankDivisor);
    return hw.tCtrlSyncBase + hw.tCtrlSyncLogR * std::log(rankRatio);
}

inline double ComputeControlOverheadUs(const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw)
{
    return hw.tCtrlKernel + (desc.hasCollectiveSync ? ComputeSyncOverheadUs(desc.rankSize, hw) : 0.0);
}

inline double EvaluateDirectionalLinkBw(
    double baseBw, uint32_t dirFan, bool symmetric, bool allDirectHbm, bool isHybridDirectM2m, double gEffKb,
    double wEffKb, double burstDeg, double winDeg, const CcuHardwareAtomicParams& hw)
{
    double bw = baseBw * (symmetric ? 1.0 : hw.unidirLinkGain);
    if (dirFan > 1U && !allDirectHbm) {
        const double burstKb = static_cast<double>(dirFan) * gEffKb;
        const double winKb = static_cast<double>(dirFan) * wEffKb;
        const double deg = burstDeg * std::max(0.0, burstKb - hw.incastBurstThreshKb) +
                           winDeg * std::max(0.0, winKb - hw.incastWinThreshKb);
        bw /= (1.0 + deg);
    }
    if (isHybridDirectM2m && allDirectHbm) {
        const double fanFactor = static_cast<double>(dirFan) / static_cast<double>(dirFan + 1U);
        const double symFactor = symmetric ? 1.0 : kUnidirDirectHbmContentionScale;
        bw /= (1.0 + symFactor * hw.directHbmM2mContention * fanFactor * (bw / hw.bwLocalMem2Mem));
    }
    return bw;
}

inline void ApplyLocalBandwidthLimits(
    const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, CostBandwidthBreakdown& res, double& bwMin,
    bool& hasRes)
{
    const uint32_t totM2B = desc.TotalLocalMemToMs();
    const uint32_t totB2M = desc.TotalLocalMsToMem();
    const uint32_t totM2M = desc.TotalLocalMemToMem();
    if (totM2B + totB2M > 0U) {
        const double bwLoc = (totM2B > 0U && totB2M > 0U) ?
                                 ((res.bwLocalW * res.bwLocalR) / (res.bwLocalW + res.bwLocalR) * hw.rwOverlapGain) :
                                 (totM2B > 0U ? res.bwLocalW : res.bwLocalR);
        bwMin = std::min(bwMin, bwLoc);
        hasRes = true;
    }
    if (totM2M > 0U && !res.isHybridDirectM2m) {
        bwMin = std::min(bwMin, hw.bwLocalMem2Mem);
        hasRes = true;
    }
}

inline CostBandwidthBreakdown EvaluateResourceBandwidth(
    const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, uint32_t nCcua, double gEffKb, double wEffKb)
{
    CostBandwidthBreakdown res;
    uint32_t totRemoteWriteMem = 0;
    uint32_t totRemoteReadMem = 0;
    for (const auto& st : desc.stages) {
        res.fanW = std::max(res.fanW, st.remoteWrite + st.remoteWriteReduce);
        res.fanR = std::max(res.fanR, st.remoteRead + st.remoteReadReduce);
        totRemoteWriteMem += st.remoteWriteMem;
        totRemoteReadMem += st.remoteReadMem;
    }
    res.fan = std::max(res.fanW, res.fanR);
    res.bwLocalW = std::min(static_cast<double>(nCcua) * hw.bwLocalWPerCcua, hw.bwLocalDieW);
    res.bwLocalR = std::min(static_cast<double>(nCcua) * hw.bwLocalRPerCcua, hw.bwLocalDieR);

    const uint32_t totWrites = desc.TotalRemoteWrites();
    const uint32_t totReads = desc.TotalRemoteReads();
    const bool allDirectWrite = (totWrites > 0U) && (totRemoteWriteMem == totWrites);
    const bool allDirectRead = (totReads > 0U) && (totRemoteReadMem == totReads);
    res.isHybridDirectM2m =
        (desc.TotalLocalMemToMem() > 0U) && (allDirectWrite || allDirectRead) && (desc.TotalLocalMsCopies() == 0U);

    double bwMin = kCostModelInfinity;
    bool hasRes = false;
    ApplyLocalBandwidthLimits(desc, hw, res, bwMin, hasRes);

    double bwW = 0.0;
    double bwR = 0.0;
    if (totWrites > 0U) {
        bwW = EvaluateDirectionalLinkBw(
            hw.bwLinkWrite, res.fanW, desc.symmetric, allDirectWrite, res.isHybridDirectM2m, gEffKb, wEffKb,
            hw.incastWriteBurstDeg, hw.incastWriteWinDeg, hw);
        bwMin = std::min(bwMin, bwW);
        hasRes = true;
    }
    if (totReads > 0U) {
        bwR = EvaluateDirectionalLinkBw(
            hw.bwLinkRead, res.fanR, desc.symmetric, allDirectRead, res.isHybridDirectM2m, gEffKb, wEffKb,
            hw.incastReadBurstDeg, hw.incastReadWinDeg, hw);
        bwMin = std::min(bwMin, bwR);
        hasRes = true;
    }
    if (totWrites > 0U && totReads > 0U && desc.symmetric && bwW > 0.0 && bwR > 0.0) {
        bwMin = std::min(bwMin, (bwW * bwR) / (bwW + bwR));
    }
    if (desc.HasReduce()) {
        res.bwReduce =
            (static_cast<double>(nCcua) * hw.bwReduceSramPerCcua) / static_cast<double>(desc.ReduceFanin() + 1U);
        bwMin = std::min(bwMin, res.bwReduce);
        hasRes = true;
    }
    res.bwResourceA = hasRes ? bwMin : res.bwLocalW;
    return res;
}

inline void AccumulateStageLatency(
    const CcuStageDesc& st, const CcuHardwareAtomicParams& hw, double& tBase, double& cg, double& cgDrain)
{
    double stageLat = 0.0;
    double stageCg = 0.0;
    double stageCgDrain = 0.0;
    if (st.localMem2Ms > 0U) {
        stageLat = std::max(stageLat, hw.tLatLocalW);
        stageCg = std::max(stageCg, hw.cgStageLocalW);
    }
    if (st.localMs2Mem > 0U) {
        stageLat = std::max(stageLat, hw.tLatLocalR);
        stageCg = std::max(stageCg, hw.cgStageLocalR);
    }
    if (st.HasLocalMemToMem()) {
        stageLat = std::max(stageLat, hw.tLatLocalMem2Mem);
        stageCg = std::max(stageCg, hw.cgStageLocalW);
    }
    if (st.HasRemoteWrite()) {
        const uint32_t wCnt = std::max<uint32_t>(1U, st.remoteWrite + st.remoteWriteReduce);
        const double wLat = hw.tLatWrite + hw.tStragglerLogR * std::log(static_cast<double>(wCnt)) +
                            (st.HasDirectHbmRemoteWrite() ? hw.tLatDirectHbmWrite : 0.0);
        const double wCg = hw.cgStageWriteBase + hw.cgStageWriteFan * static_cast<double>(wCnt);
        stageLat = std::max(stageLat, wLat);
        stageCg = std::max(stageCg, wCg);
        stageCgDrain = std::max(stageCgDrain, wCg);
    }
    if (st.HasRemoteRead()) {
        const uint32_t rCnt = std::max<uint32_t>(1U, st.remoteRead + st.remoteReadReduce);
        const double rLat = hw.tLatRead + hw.tStragglerLogR * std::log(static_cast<double>(rCnt)) +
                            (st.HasDirectHbmRemoteRead() ? hw.tLatDirectHbmRead : 0.0);
        const double rCg = hw.cgStageReadBase + hw.cgStageReadFan * static_cast<double>(rCnt);
        stageLat = std::max(stageLat, rLat);
        stageCg = std::max(stageCg, rCg);
        stageCgDrain = std::max(stageCgDrain, rCg);
    }
    if (st.HasReduce()) {
        const uint32_t redOps = std::max<uint32_t>(1U, st.localReduceFanin > 1U ? (st.localReduceFanin - 1U) : 1U);
        const double extraFanin = static_cast<double>(st.localReduceFanin > 2U ? (st.localReduceFanin - 2U) : 0U);
        const double redCg = hw.cgStageReduceBase + hw.cgStageReduceFan * static_cast<double>(redOps);
        stageLat = std::max(stageLat, hw.tLatReduce + hw.tLatReduceFanin * extraFanin);
        stageCg = std::max(stageCg, redCg);
        stageCgDrain = std::max(stageCgDrain, redCg);
    }
    tBase += stageLat;
    cg += stageCg;
    cgDrain += stageCgDrain;
}

inline double ComputeWindowQueueUs(
    const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, const CostBandwidthBreakdown& bw, uint32_t nCcua,
    uint32_t netStages, double cw, uint64_t wEffBytes, double wEffKb)
{
    double wQueueUs = (bw.fan > 0U && hw.cwKneeKb > 0.0) ?
                          (static_cast<double>(netStages) * cw * hw.cwKneeKb * std::log(1.0 + wEffKb / hw.cwKneeKb)) :
                          (cw * (wEffKb / static_cast<double>(nCcua)));
    if (bw.fan > 0U && nCcua < kCostModelA5CcuaCount && hw.ccuaLocalQueueScale > 0.0) {
        constexpr double kFullCcuas = static_cast<double>(kCostModelA5CcuaCount);
        double extraLocUs = 0.0;
        if (desc.TotalLocalMemToMs() > 0U) {
            const double bwW4C = std::min(kFullCcuas * hw.bwLocalWPerCcua, hw.bwLocalDieW);
            extraLocUs += static_cast<double>(wEffBytes) * (1.0 / bw.bwLocalW - 1.0 / bwW4C);
        }
        if (desc.TotalLocalMsToMem() > 0U) {
            const double bwR4C = std::min(kFullCcuas * hw.bwLocalRPerCcua, hw.bwLocalDieR);
            extraLocUs += static_cast<double>(wEffBytes) * (1.0 / bw.bwLocalR - 1.0 / bwR4C);
        }
        if (desc.HasReduce()) {
            const double bwRed4C = (kFullCcuas * hw.bwReduceSramPerCcua) / static_cast<double>(desc.ReduceFanin() + 1U);
            extraLocUs += static_cast<double>(wEffBytes) * (1.0 / bw.bwReduce - 1.0 / bwRed4C);
        }
        wQueueUs += hw.ccuaLocalQueueScale * extraLocUs;
    }
    return wQueueUs;
}

inline double ComputeEnvelopeMaxTerm(
    const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, const CostBandwidthBreakdown& bw,
    const CostSegmentEval& seg, uint64_t segBytes, uint64_t numChunks, uint64_t lEff, uint64_t wEffBytes,
    double drainUs)
{
    const double tTermB = static_cast<double>(numChunks - 1ULL) * seg.tIssueIterUs + seg.tLife1Us;
    if (desc.TotalLocalMemToMem() > 0U && bw.fan == 0U && hw.mem2MemQueueDepth > 0U) {
        const uint64_t lM2m = std::min<uint64_t>(lEff, hw.mem2MemQueueDepth);
        const uint64_t wavesM2m = std::max<uint64_t>(1ULL, CostCeilDivU64(numChunks, lM2m));
        const double tTermA = static_cast<double>(wavesM2m) * hw.tLatLocalMem2Mem + drainUs +
                              static_cast<double>(segBytes) / seg.bwResourceA;
        return std::max(tTermA, tTermB);
    }
    if (bw.isHybridDirectM2m && hw.mem2MemQueueDepth > 0U) {
        const uint64_t wavesLoop = std::max<uint64_t>(1ULL, CostCeilDivU64(numChunks, lEff));
        const uint64_t lM2m = std::min<uint64_t>(lEff, hw.mem2MemQueueDepth);
        const uint64_t wavesM2m = std::max<uint64_t>(wavesLoop, CostCeilDivU64(numChunks, lM2m));
        const double tTermA = static_cast<double>(wavesM2m) * hw.tLatLocalMem2Mem +
                              static_cast<double>(wavesLoop - 1ULL) * (kOuterWaveDrainFactor * seg.tBaseUs) + drainUs +
                              static_cast<double>(segBytes) / seg.bwResourceA;
        return std::max(tTermA, tTermB);
    }
    const double tTermA = seg.tBaseUs + drainUs + static_cast<double>(segBytes) / seg.bwResourceA;
    const double waves = std::max(1.0, static_cast<double>(segBytes) / static_cast<double>(wEffBytes));
    const double tLastWave =
        std::max(seg.tLifeLUs, seg.tBaseUs + drainUs + static_cast<double>(wEffBytes) / seg.bwResourceA);
    const double tTermC = (waves - 1.0) * seg.tLifeLUs + tLastWave;
    return std::max(tTermA, std::max(tTermB, tTermC));
}

inline CostSegmentEval EvaluateSegment(
    const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, uint64_t segBytes, uint64_t loopCount,
    uint64_t grainBytes, bool isTailBranch, uint32_t msStride)
{
    CostSegmentEval out;
    if (segBytes == 0ULL || loopCount == 0ULL || grainBytes == 0ULL) {
        return out;
    }
    const uint64_t numChunks = std::max<uint64_t>(1ULL, CostCeilDivU64(segBytes, grainBytes));
    const uint64_t lEff = std::max<uint64_t>(1ULL, std::min<uint64_t>(numChunks, loopCount));
    const uint64_t gEff = std::min<uint64_t>(segBytes, grainBytes);
    const double gEffKb = static_cast<double>(gEff) / kBytesPerKiB;
    const uint64_t wEffBytes = std::min<uint64_t>(segBytes, grainBytes * lEff);
    const double wEffKb = static_cast<double>(wEffBytes) / kBytesPerKiB;

    const uint32_t grainMs =
        static_cast<uint32_t>(std::max<uint64_t>(1ULL, CostCeilDivU64(grainBytes, kCostModelMsSizeBytes)));
    const uint32_t effMsStride = (msStride > 0U) ? msStride : desc.EffectiveMsInterleave(grainMs);
    const bool isMultiStage = (desc.stages.size() > 1U) || (!hw.singleStageIsolation);
    const uint32_t nCcua = CcuLoopGroupDesc::CountActiveCcuas(lEff, effMsStride);
    out.activeCcuas = nCcua;

    const CostBandwidthBreakdown bw = EvaluateResourceBandwidth(desc, hw, nCcua, gEffKb, wEffKb);
    out.bwResourceA = bw.bwResourceA;
    const double tIssue = static_cast<double>(desc.TotalLocalCopies()) * hw.tIssueLocal +
                          static_cast<double>(bw.fan) * hw.tIssueRemote + (desc.HasReduce() ? hw.tIssueReduce : 0.0);
    out.tIssueIterUs = std::max(tIssue, kCostModelMinPositiveUs);
    out.bwIssueB = static_cast<double>(grainBytes) / out.tIssueIterUs;
    for (const auto& st : desc.stages) {
        AccumulateStageLatency(st, hw, out.tBaseUs, out.cgUsPerKb, out.cgDrainUsPerKb);
    }

    const uint32_t netStages = (desc.TotalRemoteWrites() > 0U ? 1U : 0U) + (desc.TotalRemoteReads() > 0U ? 1U : 0U);
    out.cLUsPerLoop = (bw.fan > 0U ? (static_cast<double>(netStages) * hw.cLNet) :
                                     (static_cast<double>(desc.TotalLocalCopies()) * hw.cLLocal * kLocalCopyClFactor)) +
                      (desc.HasReduce() ? hw.cLReduce : 0.0);
    out.cwUsPerKb = (bw.fan > 0U) ? (hw.cwNetBase + hw.cwNetFan * static_cast<double>(bw.fan - 1U)) : hw.cwLocal;

    const double wQueueUs = ComputeWindowQueueUs(desc, hw, bw, nCcua, netStages, out.cwUsPerKb, wEffBytes, wEffKb);
    out.tLife1Us = out.tBaseUs + out.cgUsPerKb * gEffKb;
    const double rawLifeL =
        out.tLife1Us + out.cLUsPerLoop * static_cast<double>(lEff > 0U ? (lEff - 1ULL) : 0ULL) + wQueueUs;
    out.tLifeLUs = std::max(rawLifeL, kCostModelMinPositiveUs);
    out.bwCreditC = static_cast<double>(wEffBytes) / out.tLifeLUs;
    out.bwEffective = std::min(out.bwResourceA, std::min(out.bwIssueB, out.bwCreditC));

    out.tauSwitchUs = isMultiStage ? ((bw.fan > 0U) ? hw.tauSwitchNet : hw.tauSwitchLocal) : 0.0;
    const uint64_t kNat = static_cast<uint64_t>(std::ceil(out.tLifeLUs / out.tIssueIterUs));
    out.activeContexts = std::min<uint64_t>(numChunks, std::min<uint64_t>(loopCount, kNat));

    const double drainUs = isMultiStage ? (hw.cgDrainScale * out.cgDrainUsPerKb * gEffKb) : 0.0;
    const double tMaxTerm = ComputeEnvelopeMaxTerm(desc, hw, bw, out, segBytes, numChunks, lEff, wEffBytes, drainUs);
    const bool hasTailSwitch = isTailBranch && (!bw.isHybridDirectM2m || numChunks > 1ULL);
    out.tTailOverheadUs = hasTailSwitch ? (hw.tBranchTailBase + hw.tBranchTailPeer * static_cast<double>(bw.fan)) : 0.0;
    out.tExecUs = out.tTailOverheadUs + static_cast<double>(out.activeContexts) * out.tauSwitchUs + tMaxTerm;
    return out;
}

inline double SimulateSegmentEventUs(
    const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, uint64_t segBytes, uint64_t loopCount,
    uint64_t grainBytes, bool isTailBranch, uint32_t msStride)
{
    if (segBytes == 0ULL || loopCount == 0ULL || grainBytes == 0ULL) {
        return 0.0;
    }
    constexpr uint64_t kSimWindowWaves = 4ULL;
    constexpr uint64_t kSimWindowPadding = 2ULL;
    const CostSegmentEval seg = EvaluateSegment(desc, hw, segBytes, loopCount, grainBytes, isTailBranch, msStride);
    const uint64_t numChunks = std::max<uint64_t>(1ULL, CostCeilDivU64(segBytes, grainBytes));
    const bool isMultiStage = (desc.stages.size() > 1U) || (!hw.singleStageIsolation);
    const double tFront = kOuterWaveDrainFactor * seg.tBaseUs;
    const double gEffKb = static_cast<double>(std::min<uint64_t>(segBytes, grainBytes)) / kBytesPerKiB;
    const double tRet = (seg.tBaseUs - tFront) + (isMultiStage ? (hw.cgDrainScale * seg.cgDrainUsPerKb * gEffKb) : 0.0);

    const uint64_t effLoopCap = std::max<uint64_t>(
        1ULL, (desc.TotalLocalMemToMem() > 0U && desc.NetFanout() == 0U && hw.mem2MemQueueDepth > 0U) ?
                  std::min<uint64_t>(loopCount, hw.mem2MemQueueDepth) :
                  loopCount);
    const uint64_t simN = std::min<uint64_t>(numChunks, kSimWindowWaves * effLoopCap + kSimWindowPadding);
    std::vector<double> cHist(static_cast<size_t>(simN), 0.0);
    double qPrev = -seg.tIssueIterUs;
    double ePrev = 0.0;

    for (uint64_t i = 0; i < simN; ++i) {
        const uint64_t rem = segBytes - i * grainBytes;
        const uint64_t chunk = (rem >= grainBytes) ? grainBytes : rem;
        const double creditReady = (i >= effLoopCap) ? cHist[static_cast<size_t>(i - effLoopCap)] : 0.0;
        const double qI = std::max(qPrev + seg.tIssueIterUs, creditReady);
        const double bI = std::max(qI + tFront, ePrev);
        const double eI = bI + static_cast<double>(chunk) / seg.bwResourceA;
        cHist[static_cast<size_t>(i)] = std::max(eI + tRet, qI + seg.tLifeLUs);
        qPrev = qI;
        ePrev = eI;
    }

    double cLast = cHist[static_cast<size_t>(simN - 1ULL)];
    if (numChunks <= simN) {
        cLast = cHist[static_cast<size_t>(numChunks - 1ULL)];
    } else {
        const double periodL = cLast - cHist[static_cast<size_t>(simN - 1ULL - effLoopCap)];
        cLast += (static_cast<double>(numChunks - simN) / static_cast<double>(effLoopCap)) * periodL;
    }
    return seg.tTailOverheadUs + static_cast<double>(seg.activeContexts) * seg.tauSwitchUs + cLast;
}

} // namespace pto::comm::ccu::detail

#endif // PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_EVAL_HPP
