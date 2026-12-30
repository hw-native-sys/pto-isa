/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_HPP
#define PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "pto/comm/async/ccu/ccu_cost_model_eval.hpp"

namespace pto::comm::ccu {

struct CcuSynthesizedTerms {
    double bwResourceA{0.0};
    double bwIssueB{0.0};
    double bwCreditC{0.0};
    double bwEffective{0.0};
    double tBaseUs{0.0};
    double tLife1Us{0.0};
    double tLifeLUs{0.0};
    double tIssueIterUs{0.0};
    double tCtrlUs{0.0};
    double cgUsPerKb{0.0};
    double cLUsPerLoop{0.0};
    double cwUsPerKb{0.0};
    double tauSwitchUs{0.0};
    uint64_t activeContexts{0};
    uint32_t activeCcuas{1};
    CcuBranchScheduleMode branchMode{CcuBranchScheduleMode::PureFull};
    uint64_t fullBytes{0};
    uint64_t tailBytes{0};
    double tTailOverheadUs{0.0};
    double tPredUs{0.0};
};

struct CcuPiecewiseLutRule {
    uint64_t maxSliceBytes{0};
    uint32_t loopCount{kMinLoopCount};
    uint32_t msPerLoop{1U};
    double predictedUs{0.0};
};

struct CcuSelectedLutConfig {
    uint32_t loopCount{kMinLoopCount};
    uint32_t msPerLoop{1U};
    uint64_t grainBytes{kCostModelMsSizeBytes};
    uint32_t msInterleave{CCU_MS_INTERLEAVE};
    uint32_t tailMsPerLoop{1U};
    uint64_t tailGrainBytes{kCostModelMsSizeBytes};
    CcuBranchScheduleMode branchMode{CcuBranchScheduleMode::PureFull};
};

namespace detail {

inline void CopyPrimaryTerms(const CostSegmentEval& seg, CcuSynthesizedTerms& out)
{
    out.bwResourceA = seg.bwResourceA;
    out.bwIssueB = seg.bwIssueB;
    out.bwCreditC = seg.bwCreditC;
    out.bwEffective = seg.bwEffective;
    out.tBaseUs = seg.tBaseUs;
    out.tLife1Us = seg.tLife1Us;
    out.tLifeLUs = seg.tLifeLUs;
    out.tIssueIterUs = seg.tIssueIterUs;
    out.cgUsPerKb = seg.cgUsPerKb;
    out.cLUsPerLoop = seg.cLUsPerLoop;
    out.cwUsPerKb = seg.cwUsPerKb;
    out.tauSwitchUs = seg.tauSwitchUs;
    out.activeContexts = seg.activeContexts;
    out.activeCcuas = seg.activeCcuas;
}

} // namespace detail

struct CcuSynthesizedLut {
    CcuLoopGroupDesc desc;
    CcuAcceleratorCapacity capacity;
    CcuHardwareAtomicParams hw;
    CcuCostModelMode mode{CcuCostModelMode::ClosedFormEnvelope};
    std::vector<CcuPiecewiseLutRule> rules;
    uint64_t maxSupportedSliceBytes{0};

    CcuSelectedLutConfig Select(uint64_t sliceBytes) const
    {
        if (sliceBytes == 0 || rules.empty()) {
            return {};
        }
        const CcuPiecewiseLutRule* chosen = &rules.back();
        for (const auto& r : rules) {
            if (sliceBytes <= r.maxSliceBytes) {
                chosen = &r;
                break;
            }
        }
        uint32_t msPerLoop = chosen->msPerLoop;
        if (desc.HasReduce()) {
            while (msPerLoop > 1U && sliceBytes % (static_cast<uint64_t>(msPerLoop) * kCostModelMsSizeBytes) != 0ULL) {
                msPerLoop /= 2U;
            }
        }
        const uint64_t grain = static_cast<uint64_t>(msPerLoop) * kCostModelMsSizeBytes;
        const auto part = detail::PartitionFullAndTail(sliceBytes, chosen->loopCount, grain);
        return {chosen->loopCount, msPerLoop, grain,    desc.EffectiveMsInterleave(msPerLoop),
                msPerLoop,         grain,     part.mode};
    }
};

class CcuCostModelSynthesizer {
public:
    static CcuSynthesizedTerms EvaluateTerms(
        const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, uint64_t sliceBytes, uint32_t loopCount,
        uint64_t grainBytes, uint64_t tailGrainBytes = 0, uint32_t msStride = 0)
    {
        CcuSynthesizedTerms out;
        if (sliceBytes == 0 || loopCount == 0 || grainBytes == 0) {
            return out;
        }
        const uint64_t gTail = (tailGrainBytes == 0) ? grainBytes : tailGrainBytes;
        const auto part = detail::PartitionFullAndTail(sliceBytes, loopCount, grainBytes);
        const double tCtrl = detail::ComputeControlOverheadUs(desc, hw);
        out.tCtrlUs = tCtrl;
        out.branchMode = part.mode;
        out.fullBytes = part.fullBytes;
        out.tailBytes = part.tailBytes;

        if (part.mode == CcuBranchScheduleMode::PureFull) {
            const auto segFull =
                detail::EvaluateSegment(desc, hw, part.fullBytes, loopCount, grainBytes, false, msStride);
            detail::CopyPrimaryTerms(segFull, out);
            out.tPredUs = tCtrl + segFull.tExecUs;
        } else if (part.mode == CcuBranchScheduleMode::PureTail) {
            const uint64_t tailLoops = std::max<uint64_t>(1ULL, detail::CostCeilDivU64(part.tailBytes, gTail));
            const auto segTail = detail::EvaluateSegment(desc, hw, part.tailBytes, tailLoops, gTail, true, msStride);
            detail::CopyPrimaryTerms(segTail, out);
            out.tTailOverheadUs = segTail.tTailOverheadUs;
            out.tPredUs = tCtrl + segTail.tExecUs;
        } else {
            const auto segFull =
                detail::EvaluateSegment(desc, hw, part.fullBytes, loopCount, grainBytes, false, msStride);
            const uint64_t tailLoops = std::max<uint64_t>(1ULL, detail::CostCeilDivU64(part.tailBytes, gTail));
            const auto segTail = detail::EvaluateSegment(desc, hw, part.tailBytes, tailLoops, gTail, true, msStride);
            detail::CopyPrimaryTerms(segFull, out);
            out.tTailOverheadUs = hw.tBranchSplit + segTail.tTailOverheadUs;
            out.tPredUs = tCtrl + hw.tBranchSplit + segFull.tExecUs + segTail.tExecUs;
        }
        return out;
    }

    static double PredictEnvelopeUs(
        const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, uint64_t sliceBytes, uint32_t loopCount,
        uint64_t grainBytes, uint64_t tailGrainBytes = 0, uint32_t msStride = 0)
    {
        return EvaluateTerms(desc, hw, sliceBytes, loopCount, grainBytes, tailGrainBytes, msStride).tPredUs;
    }

    static double PredictEventUs(
        const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, uint64_t sliceBytes, uint32_t loopCount,
        uint64_t grainBytes, uint64_t tailGrainBytes = 0, uint32_t msStride = 0)
    {
        if (sliceBytes == 0 || loopCount == 0 || grainBytes == 0) {
            return 0.0;
        }
        const uint64_t gTail = (tailGrainBytes == 0) ? grainBytes : tailGrainBytes;
        const auto part = detail::PartitionFullAndTail(sliceBytes, loopCount, grainBytes);
        const double tCtrl = detail::ComputeControlOverheadUs(desc, hw);
        if (part.mode == CcuBranchScheduleMode::PureFull) {
            return tCtrl +
                   detail::SimulateSegmentEventUs(desc, hw, part.fullBytes, loopCount, grainBytes, false, msStride);
        }
        const uint64_t tailLoops = std::max<uint64_t>(1ULL, detail::CostCeilDivU64(part.tailBytes, gTail));
        if (part.mode == CcuBranchScheduleMode::PureTail) {
            return tCtrl + detail::SimulateSegmentEventUs(desc, hw, part.tailBytes, tailLoops, gTail, true, msStride);
        }
        return tCtrl + hw.tBranchSplit +
               detail::SimulateSegmentEventUs(desc, hw, part.fullBytes, loopCount, grainBytes, false, msStride) +
               detail::SimulateSegmentEventUs(desc, hw, part.tailBytes, tailLoops, gTail, true, msStride);
    }

    static double PredictUs(
        const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, uint64_t sliceBytes, uint32_t loopCount,
        uint64_t grainBytes, CcuCostModelMode mode = CcuCostModelMode::ClosedFormEnvelope, uint64_t tailGrainBytes = 0,
        uint32_t msStride = 0)
    {
        return mode == CcuCostModelMode::MultiStageWqeEvent ?
                   PredictEventUs(desc, hw, sliceBytes, loopCount, grainBytes, tailGrainBytes, msStride) :
                   PredictEnvelopeUs(desc, hw, sliceBytes, loopCount, grainBytes, tailGrainBytes, msStride);
    }

    // Predict end-to-end latency for a single- or multi-LoopGroup CcuProgram.
    static double PredictProgramUs(
        const std::vector<CcuLoopGroupDesc>& groups, const CcuHardwareAtomicParams& hw, uint64_t sliceBytes,
        uint32_t loopCount, uint64_t grainBytes, CcuCostModelMode mode = CcuCostModelMode::ClosedFormEnvelope)
    {
        if (groups.empty() || sliceBytes == 0 || loopCount == 0 || grainBytes == 0) {
            return 0.0;
        }
        double total = PredictUs(groups[0], hw, sliceBytes, loopCount, grainBytes, mode);
        for (size_t i = 1; i < groups.size(); ++i) {
            const double stageUs = PredictUs(groups[i], hw, sliceBytes, loopCount, grainBytes, mode) - hw.tCtrlKernel;
            const double extraBarrier =
                detail::kExtraStageBarrierScale * detail::ComputeSyncOverheadUs(groups[i].rankSize, hw);
            total += std::max(0.0, stageUs) + extraBarrier;
        }
        return total;
    }

    // Select optimal (L, m) for one payload size, optionally considering exact non-power-of-two
    // divisor loop counts to eliminate TAIL splits.
    static CcuLoopPlan SelectBestPlan(
        const std::vector<CcuLoopGroupDesc>& groups, const CcuHardwareAtomicParams& hw,
        const CcuAcceleratorCapacity& cap, uint64_t sliceBytes, bool allowNonPow2Divisors = true,
        bool requireAlignedWide = true, CcuCostModelMode mode = CcuCostModelMode::ClosedFormEnvelope)
    {
        CcuLoopPlan best{kMinLoopCount, 1U};
        if (groups.empty() || sliceBytes == 0) {
            return best;
        }
        bool found = false;
        double bestRounded = 0.0;
        for (uint32_t m : cap.legalMsList) {
            EvaluateGrainCandidates(
                groups, hw, cap, sliceBytes, m, allowNonPow2Divisors, requireAlignedWide, mode, found, bestRounded,
                best);
        }
        return best;
    }

    static CcuSynthesizedLut SynthesizeLut(
        const CcuLoopGroupDesc& desc, const CcuHardwareAtomicParams& hw, const CcuAcceleratorCapacity& cap,
        CcuCostModelMode mode = CcuCostModelMode::ClosedFormEnvelope)
    {
        CcuSynthesizedLut lut;
        lut.desc = desc;
        lut.capacity = cap;
        lut.hw = hw;
        lut.mode = mode;
        if (desc.hasCrossCcuaReduceSlots) {
            return lut;
        }
        const std::vector<CcuLoopGroupDesc> single{desc};
        uint64_t globalMaxSlice = 0;
        for (uint32_t m : cap.legalMsList) {
            const uint32_t capL = MaxProgramLegalLoops(single, cap, m, /*pow2Only=*/true);
            if (capL >= kMinLoopCount) {
                globalMaxSlice = std::max(
                    globalMaxSlice,
                    static_cast<uint64_t>(capL) * m * kCostModelMsSizeBytes * kCostModelMaxLoopIterations);
            }
        }
        lut.maxSupportedSliceBytes = globalMaxSlice;
        for (uint64_t bytes = kCostModelMsSizeBytes; bytes <= globalMaxSlice; bytes *= 2ULL) {
            const CcuLoopPlan plan = SelectBestPlan(
                single, hw, cap, bytes, /*allowNonPow2Divisors=*/false, /*requireAlignedWide=*/desc.HasReduce(), mode);
            const double predUs = PredictUs(
                desc, hw, bytes, plan.loops, static_cast<uint64_t>(plan.msPerLoop) * kCostModelMsSizeBytes, mode);
            AppendLutRule(lut.rules, bytes, plan, predUs);
            if (bytes > std::numeric_limits<uint64_t>::max() / 2ULL) {
                break;
            }
        }
        return lut;
    }

private:
    static void EvaluateGrainCandidates(
        const std::vector<CcuLoopGroupDesc>& groups, const CcuHardwareAtomicParams& hw,
        const CcuAcceleratorCapacity& cap, uint64_t sliceBytes, uint32_t m, bool allowNonPow2Divisors,
        bool requireAlignedWide, CcuCostModelMode mode, bool& found, double& bestRounded, CcuLoopPlan& best)
    {
        const uint64_t grain = static_cast<uint64_t>(m) * kCostModelMsSizeBytes;
        if (requireAlignedWide && m > 1U && (sliceBytes % grain != 0U)) {
            return;
        }
        const uint32_t capL = MaxProgramLegalLoops(groups, cap, m, /*pow2Only=*/false);
        if (capL < kMinLoopCount) {
            return;
        }
        const uint64_t chunks = detail::CostCeilDivU64(sliceBytes, grain);
        for (uint32_t loops = kMinLoopCount; loops <= capL; ++loops) {
            const bool isPow2 = (loops & (loops - 1U)) == 0U;
            const bool exactDivisor = (sliceBytes % grain == 0U) && (chunks % loops == 0U);
            const uint64_t maxSlice = static_cast<uint64_t>(loops) * grain * kCostModelMaxLoopIterations;
            if ((!isPow2 && !(allowNonPow2Divisors && exactDivisor)) || sliceBytes > maxSlice) {
                continue;
            }
            const double cost = PredictProgramUs(groups, hw, sliceBytes, loops, grain, mode);
            const double rounded = std::round(cost * detail::kCostModelTieRoundScale) / detail::kCostModelTieRoundScale;
            if (IsBetterPlan(found, rounded, loops, m, bestRounded, best)) {
                found = true;
                bestRounded = rounded;
                best = {loops, m};
            }
        }
    }

    static void AppendLutRule(std::vector<CcuPiecewiseLutRule>& rules, uint64_t bytes, CcuLoopPlan plan, double predUs)
    {
        if (!rules.empty() && rules.back().loopCount == plan.loops && rules.back().msPerLoop == plan.msPerLoop) {
            rules.back().maxSliceBytes = bytes;
            rules.back().predictedUs = predUs;
        } else {
            rules.push_back({bytes, plan.loops, plan.msPerLoop, predUs});
        }
    }

    static uint32_t MaxProgramLegalLoops(
        const std::vector<CcuLoopGroupDesc>& groups, const CcuAcceleratorCapacity& cap, uint32_t m, bool pow2Only)
    {
        uint32_t capL = cap.maxLoopCap;
        for (const auto& g : groups) {
            if (g.hasCrossCcuaReduceSlots || !cap.IsLegalMsPerLoop(g, m)) {
                return 0U;
            }
            capL = std::min(capL, g.MaxLegalLoops(cap.maxLoopCap, cap.maxMsPool, m, pow2Only));
        }
        return capL;
    }

    static bool IsBetterPlan(
        bool found, double rounded, uint32_t loops, uint32_t m, double bestRounded, const CcuLoopPlan& best)
    {
        return !found || rounded < bestRounded || (rounded == bestRounded && loops < best.loops) ||
               (rounded == bestRounded && loops == best.loops && m < best.msPerLoop);
    }
};

} // namespace pto::comm::ccu

#endif // PTO_COMM_ASYNC_CCU_CCU_COST_MODEL_HPP
