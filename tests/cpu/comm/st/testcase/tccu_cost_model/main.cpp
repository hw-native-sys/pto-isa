/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "pto/comm/async/ccu/ccu_cost_model.hpp"
#include "pto/comm/async/ccu/ccu_go_size.hpp"
#include "pto/comm/async/ccu/ccu_program_launch_cache.hpp"

namespace {

using pto::comm::CcuFusionOpKind;
using namespace pto::comm::ccu;

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;

TEST(CcuCostModelIr, ZeroIntrusionProgramStageDerivation)
{
    const std::array<CcuStageSpec, 2> msAllReduce{{
        {CcuFusionOpKind::Reduce, kCcuLocalRoot, true},
        {CcuFusionOpKind::Broadcast, kCcuLocalRoot, false},
    }};
    const auto fused = BuildCcuProgramLoopGroups(msAllReduce, 8U, /*msEdges=*/1U, /*fixedRootStages=*/0U);
    ASSERT_EQ(fused.size(), 1U);
    EXPECT_TRUE(fused[0].UsesMsBanks());
    EXPECT_EQ(fused[0].msSlotsPerIter, 8U);
    EXPECT_TRUE(fused[0].symmetric);
    EXPECT_TRUE(fused[0].hasCollectiveSync);
    ASSERT_EQ(fused[0].stages.size(), 3U);
    EXPECT_EQ(fused[0].stages[0].localMem2Ms, 1U);
    EXPECT_EQ(fused[0].stages[0].remoteRead, 7U);
    EXPECT_EQ(fused[0].stages[1].localReduceFanin, 8U);
    EXPECT_EQ(fused[0].stages[2].localMs2Mem, 1U);
    EXPECT_EQ(fused[0].stages[2].remoteWrite, 7U);

    // Without MS edge, Reduce -> Broadcast yields two sequential LoopGroups (AllReduce_GM).
    const auto gm = BuildCcuProgramLoopGroups(msAllReduce, 4U, /*msEdges=*/0U, /*fixedRootStages=*/0U);
    ASSERT_EQ(gm.size(), 2U);
    EXPECT_TRUE(gm[0].UsesMsBanks());
    EXPECT_FALSE(gm[1].UsesMsBanks());
    EXPECT_TRUE(gm[0].hasCollectiveSync);
    EXPECT_FALSE(gm[1].hasCollectiveSync);

    // Fixed-root Broadcast is non-symmetric and 0-MS direct HBM.
    const std::array<CcuStageSpec, 1> fixedBcast{{{CcuFusionOpKind::Broadcast, 0U, false}}};
    const auto bcast = BuildCcuProgramLoopGroups(fixedBcast, 8U, 0U, /*fixedRootStages=*/1U);
    ASSERT_EQ(bcast.size(), 1U);
    EXPECT_FALSE(bcast[0].UsesMsBanks());
    EXPECT_FALSE(bcast[0].symmetric);
    EXPECT_EQ(bcast[0].stages[0].remoteWriteMem, 7U);
    EXPECT_EQ(bcast[0].stages[0].localMem2Mem, 1U);

    // Routed P2P stages are skipped when deriving collective LoopGroups.
    const std::array<CcuStageSpec, 3> mixed{{
        {CcuFusionOpKind::Get, kCcuLocalRoot, false},
        {CcuFusionOpKind::Gather, kCcuLocalRoot, false},
        {CcuFusionOpKind::SignalNotify, kCcuLocalRoot, false},
    }};
    const auto mixedGroups = BuildCcuProgramLoopGroups(mixed, 4U, 0U, 0U);
    ASSERT_EQ(mixedGroups.size(), 1U);
    EXPECT_EQ(mixedGroups[0].stages[0].remoteReadMem, 3U);
}

TEST(CcuCostModelIr, A5HardwareLegalityAndCcuaStride)
{
    const uint64_t sameCcua[] = {0, 1, 7, 32, 39};
    const uint64_t crossCcua[] = {0, 8};
    EXPECT_TRUE(CcuLoopGroupDesc::AreReduceSlotsSameCcua(sameCcua, 5U));
    EXPECT_FALSE(CcuLoopGroupDesc::AreReduceSlotsSameCcua(crossCcua, 2U));

    EXPECT_EQ(CcuLoopGroupDesc::CountActiveCcuas(1U, 8U), 1U);
    EXPECT_EQ(CcuLoopGroupDesc::CountActiveCcuas(4U, 8U), 4U);
    EXPECT_EQ(CcuLoopGroupDesc::CountActiveCcuas(4U, 16U), 2U);
    EXPECT_EQ(CcuLoopGroupDesc::CountActiveCcuas(4U, 32U), 1U);
    EXPECT_EQ(CcuLoopGroupDesc::CountActiveCcuas(4U, 24U), 4U);

    CcuLoopGroupDesc desc;
    desc.msSlotsPerIter = 4U;
    EXPECT_EQ(desc.EffectiveMsInterleave(1U), 8U);
    EXPECT_EQ(desc.EffectiveMsInterleave(2U), 8U);
    EXPECT_EQ(desc.EffectiveMsInterleave(4U), 24U); // Avoids 16-MS 2-CCUA aliasing.

    // 0-MS direct-HBM stages do not consume MS pool capacity.
    CcuLoopGroupDesc directDesc;
    directDesc.msSlotsPerIter = 0U;
    EXPECT_EQ(directDesc.MaxLegalLoops(48U, 128U, 8U, false), 48U);
    EXPECT_EQ(directDesc.MaxLegalLoops(128U, 1024U, 8U, true), 128U);

    // Cross-CCUA reduce slots are rejected during LUT synthesis.
    CcuLoopGroupDesc badDesc;
    badDesc.hasCrossCcuaReduceSlots = true;
    const auto emptyLut = CcuCostModelSynthesizer::SynthesizeLut(
        badDesc, CcuHardwareAtomicParams::DefaultPtoAivCke(), CcuAcceleratorCapacity::ForLoopCapacity(128U));
    EXPECT_TRUE(emptyLut.rules.empty());
}

TEST(CcuCostModelPhysics, DualNetworkStageAllReduceMsContract)
{
    const std::array<CcuStageSpec, 2> msAllReduce{{
        {CcuFusionOpKind::Reduce, kCcuLocalRoot, true},
        {CcuFusionOpKind::Broadcast, kCcuLocalRoot, false},
    }};
    const auto hw = CcuHardwareAtomicParams::DefaultPtoAivCke();

    // 4-rank 2 MiB AllReduce_MS: 2D bidirectional link law (~94.8 us real hardware).
    const auto groups4 = BuildCcuProgramLoopGroups(msAllReduce, 4U, 1U, 0U);
    const double t4r2M = CcuCostModelSynthesizer::PredictEnvelopeUs(groups4[0], hw, 2U * kMiB, 128U, 2U * CCU_MS_SIZE);
    EXPECT_GT(t4r2M, 85.0);
    EXPECT_LT(t4r2M, 108.0);

    // 8-rank 2 MiB AllReduce_MS: 2 serial network stages MVA queueing (real: L=16 ~290.6 us vs L=128 ~111.9 us).
    const auto groups8 = BuildCcuProgramLoopGroups(msAllReduce, 8U, 1U, 0U);
    const double tL16 = CcuCostModelSynthesizer::PredictEnvelopeUs(groups8[0], hw, 2U * kMiB, 16U, CCU_MS_SIZE);
    const double tL128 = CcuCostModelSynthesizer::PredictEnvelopeUs(groups8[0], hw, 2U * kMiB, 128U, CCU_MS_SIZE);
    EXPECT_GT(tL16, 265.0);
    EXPECT_LT(tL16, 315.0);
    EXPECT_GT(tL128, 98.0);
    EXPECT_LT(tL128, 125.0);
    EXPECT_LT(tL128 * 2.0, tL16);

    // Multi-LoopGroup AllReduce_GM exceeds fused AllReduce_MS due to extra GM round-trip and barrier.
    const auto gmGroups4 = BuildCcuProgramLoopGroups(msAllReduce, 4U, 0U, 0U);
    const double tGm4 = CcuCostModelSynthesizer::PredictProgramUs(gmGroups4, hw, 2U * kMiB, 128U, 2U * CCU_MS_SIZE);
    EXPECT_GT(tGm4, t4r2M);
}

TEST(CcuCostModelPhysics, DirectHbmZeroMsUnlocksWideGrain)
{
    const auto hw = CcuHardwareAtomicParams::DefaultPtoAivCke();
    const auto cap = CcuAcceleratorCapacity::ForQuotas(1024U, 128U, 128U);

    // 8-rank 2 MiB TGather (T06+T11) and TScatter (T07+T11) must unlock m > 1 instead of being locked to m=1.
    for (CcuFusionOpKind op : {CcuFusionOpKind::Gather, CcuFusionOpKind::Scatter, CcuFusionOpKind::Broadcast}) {
        const std::array<CcuStageSpec, 1> spec{{{op, kCcuLocalRoot, false}}};
        const auto groups = BuildCcuProgramLoopGroups(spec, 8U, 0U, 0U);
        const auto plan = CcuCostModelSynthesizer::SelectBestPlan(
            groups, hw, cap, 2U * kMiB, /*allowNonPow2Divisors=*/true, /*requireAlignedWide=*/false);
        EXPECT_GE(plan.msPerLoop, 2U);
        const double tLocked = CcuCostModelSynthesizer::PredictProgramUs(groups, hw, 2U * kMiB, 16U, CCU_MS_SIZE);
        const double tTuned = CcuCostModelSynthesizer::PredictProgramUs(
            groups, hw, 2U * kMiB, plan.loops, static_cast<uint64_t>(plan.msPerLoop) * CCU_MS_SIZE);
        EXPECT_LT(tTuned, tLocked * 0.85);
    }

    // Asymmetric single-root Broadcast (!symmetric) has lower local HBM contention than symmetric Broadcast.
    const std::array<CcuStageSpec, 1> symSpec{{{CcuFusionOpKind::Broadcast, kCcuLocalRoot, false}}};
    const std::array<CcuStageSpec, 1> asymSpec{{{CcuFusionOpKind::Broadcast, 0U, false}}};
    const auto symGroups = BuildCcuProgramLoopGroups(symSpec, 8U, 0U, 0U);
    const auto asymGroups = BuildCcuProgramLoopGroups(asymSpec, 8U, 0U, 1U);
    const double tSym = CcuCostModelSynthesizer::PredictEnvelopeUs(symGroups[0], hw, 2U * kMiB, 64U, 4U * CCU_MS_SIZE);
    const double tAsym =
        CcuCostModelSynthesizer::PredictEnvelopeUs(asymGroups[0], hw, 2U * kMiB, 64U, 4U * CCU_MS_SIZE);
    EXPECT_LT(tAsym, tSym);
}

TEST(CcuCostModelPhysics, AutoTuneProfileSelectsOptimalGrains)
{
    const auto hwTune = CcuHardwareAtomicParams::DefaultPtoAutoTune();
    const auto cap = CcuAcceleratorCapacity::ForQuotas(1024U, 128U, 128U);

    // 2/4/8-rank direct-HBM stages unlock wide grain under DefaultPtoAutoTune without per-rank hardcoding.
    const std::array<CcuStageSpec, 1> gatherSpec{{{CcuFusionOpKind::Gather, kCcuLocalRoot, false}}};
    const auto g4 = BuildCcuProgramLoopGroups(gatherSpec, 4U, 0U, 0U);
    const auto g8 = BuildCcuProgramLoopGroups(gatherSpec, 8U, 0U, 0U);
    EXPECT_EQ(CcuCostModelSynthesizer::SelectBestPlan(g4, hwTune, cap, 2U * kMiB, true, false).msPerLoop, 8U);
    EXPECT_EQ(CcuCostModelSynthesizer::SelectBestPlan(g8, hwTune, cap, 2U * kMiB, true, false).msPerLoop, 8U);

    // 2/4-rank AllReduce_MS selects wide m=4 / m=2 under DefaultPtoAutoTune.
    const std::array<CcuStageSpec, 2> arMsSpec{{
        {CcuFusionOpKind::Reduce, kCcuLocalRoot, true},
        {CcuFusionOpKind::Broadcast, kCcuLocalRoot, false},
    }};
    const auto ar2 = BuildCcuProgramLoopGroups(arMsSpec, 2U, 1U, 0U);
    const auto ar4 = BuildCcuProgramLoopGroups(arMsSpec, 4U, 1U, 0U);
    EXPECT_EQ(CcuCostModelSynthesizer::SelectBestPlan(ar2, hwTune, cap, 2U * kMiB, true, true).msPerLoop, 4U);
    EXPECT_EQ(CcuCostModelSynthesizer::SelectBestPlan(ar4, hwTune, cap, 2U * kMiB, true, true).msPerLoop, 2U);
}

TEST(CcuCostModelPhysics, NonPow2ExactDivisorEliminatesTail)
{
    const std::array<CcuStageSpec, 2> msAllReduce{{
        {CcuFusionOpKind::Reduce, kCcuLocalRoot, true},
        {CcuFusionOpKind::Broadcast, kCcuLocalRoot, false},
    }};
    const auto groups = BuildCcuProgramLoopGroups(msAllReduce, 8U, 1U, 0U);
    const auto hw = CcuHardwareAtomicParams::DefaultPtoAivCke();
    const auto cap = CcuAcceleratorCapacity::ForQuotas(1024U, 128U, 128U);

    // 2240 KiB = 560 x 4 KiB: exact divisor L=112 avoids FULL+TAIL split of pow2 L=128/64.
    const auto plan = CcuCostModelSynthesizer::SelectBestPlan(
        groups, hw, cap, 2240U * kKiB, /*allowNonPow2Divisors=*/true, /*requireAlignedWide=*/true);
    const uint64_t grain = static_cast<uint64_t>(plan.msPerLoop) * CCU_MS_SIZE;
    EXPECT_EQ((2240U * kKiB) % (static_cast<uint64_t>(plan.loops) * grain), 0ULL);
    const double tDiv = CcuCostModelSynthesizer::PredictProgramUs(groups, hw, 2240U * kKiB, plan.loops, grain);
    const double tFixed128 = CcuCostModelSynthesizer::PredictProgramUs(groups, hw, 2240U * kKiB, 128U, CCU_MS_SIZE);
    EXPECT_LE(tDiv, tFixed128);
}

TEST(CcuAdaptiveEncoding, PlanPackSelectAndDescriptorWords)
{
    const CcuLoopPlan original{96U, 4U};
    const uint16_t packed = PackCcuLoopPlan(original);
    const CcuLoopPlan unpacked = UnpackCcuLoopPlan(packed);
    EXPECT_EQ(unpacked.loops, 96U);
    EXPECT_EQ(unpacked.msPerLoop, 4U);

    // ReduceMultiLayout falls back to m=1 on partial 4 KiB blocks and uses max aligned m beyond 16 MiB.
    const auto partialRed = SelectCcuLoopPlan(5120U, 64U, 2U, CcuAdaptiveLoopMode::ReduceMultiLayout, packed);
    EXPECT_EQ(partialRed.loops, 64U);
    EXPECT_EQ(partialRed.msPerLoop, 1U);
    const auto largeRed = SelectCcuLoopPlan(20U * kMiB, 64U, 2U, CcuAdaptiveLoopMode::ReduceMultiLayout, 0U);
    EXPECT_EQ(largeRed.loops, 64U);
    EXPECT_EQ(largeRed.msPerLoop, 4U);

    // DirectDynamicGrain accepts non-4KiB sizes via LUT and defaults to 32 KiB beyond 16 MiB.
    const auto nonAlignedDir = SelectCcuLoopPlan(5120U, 64U, 8U, CcuAdaptiveLoopMode::DirectDynamicGrain, packed);
    EXPECT_EQ(nonAlignedDir.loops, 96U);
    EXPECT_EQ(nonAlignedDir.msPerLoop, 4U);
    const auto largeDir = SelectCcuLoopPlan(20U * kMiB, 64U, 8U, CcuAdaptiveLoopMode::DirectDynamicGrain, 0U);
    EXPECT_EQ(largeDir.loops, 64U);
    EXPECT_EQ(largeDir.msPerLoop, CCU_MS_INTERLEAVE);

    // Compact ReduceMultiLayout preserves word0 (inOff) and word7 (outOff) and encodes grain in word5.
    const GoConfig redCfg{16U, CCU_MS_INTERLEAVE, 4U * CCU_MS_SIZE};
    GoSize redGo{};
    ASSERT_TRUE(TryCalcCcuProgramGoSize(256U * kKiB, redCfg, true, redGo));
    uint64_t w0 = 0x1000ULL;
    uint64_t w1 = 0;
    uint64_t w3 = 0;
    uint64_t w5 = 0;
    uint64_t w7 = 0x2000ULL;
    EncodeAdaptiveLoopWords(redGo, 256U * kKiB, redCfg, CcuAdaptiveLoopMode::ReduceMultiLayout, w0, w1, w3, w5, w7);
    EXPECT_EQ(w0, 0x1000ULL);
    EXPECT_EQ(w7, 0x2000ULL);
    EXPECT_EQ(w1, EncodeParallelParam(15U, 0U, 1U));
    EXPECT_EQ(w3, EncodeLoopParam(0U, 16ULL * 4ULL * CCU_MS_SIZE, redGo.loopIterNum));
    EXPECT_EQ(w5, 4U * CCU_MS_SIZE);

    // DirectDynamicGrain encodes dynamic grain in word0 and offsetCfg in word7 while keeping exact residual in word5.
    const GoConfig dirCfg{32U, CCU_MS_INTERLEAVE, 8U * CCU_MS_SIZE};
    GoSize dirGo{};
    ASSERT_TRUE(TryCalcCcuProgramGoSize(1024U * kKiB + 512U, dirCfg, false, dirGo));
    w0 = 0;
    w7 = 0;
    EncodeAdaptiveLoopWords(
        dirGo, 1024U * kKiB + 512U, dirCfg, CcuAdaptiveLoopMode::DirectDynamicGrain, w0, w1, w3, w5, w7);
    EXPECT_EQ(w0, 8U * CCU_MS_SIZE);
    EXPECT_EQ(w1, EncodeParallelParam(31U, 0U, 1U));
    EXPECT_EQ(w5, 512U);
    EXPECT_EQ(w7, EncodeOffsetParam(8U * CCU_MS_SIZE, 0U, 1U));
}

TEST(CcuAdaptiveEncoding, ReduceMultiLayoutWord5Invariant)
{
    const GoConfig redCfg{16U, CCU_MS_INTERLEAVE, 4U * CCU_MS_SIZE};
    GoSize redTailGo{};
    ASSERT_TRUE(TryCalcCcuProgramGoSize(304U * kKiB, redCfg, true, redTailGo));
    EXPECT_NE(redTailGo.parallelParam, 0ULL);
    EXPECT_EQ(redTailGo.residual, 4U * CCU_MS_SIZE);

    uint64_t w0 = 0x1000ULL;
    uint64_t w1 = 0;
    uint64_t w3 = 0;
    uint64_t w5 = 0;
    uint64_t w7 = 0x2000ULL;
    EncodeAdaptiveLoopWords(redTailGo, 304U * kKiB, redCfg, CcuAdaptiveLoopMode::ReduceMultiLayout, w0, w1, w3, w5, w7);
    EXPECT_EQ(w0, 0x1000ULL);
    EXPECT_EQ(w7, 0x2000ULL);
    EXPECT_EQ(w5, 4U * CCU_MS_SIZE);

    const GoConfig narrowCfg{16U, CCU_MS_INTERLEAVE, CCU_MS_SIZE};
    GoSize narrowGo{};
    ASSERT_TRUE(TryCalcCcuProgramGoSize(5U * kKiB, narrowCfg, false, narrowGo));
    EncodeAdaptiveLoopWords(narrowGo, 5U * kKiB, narrowCfg, CcuAdaptiveLoopMode::ReduceMultiLayout, w0, w1, w3, w5, w7);
    EXPECT_LE(w5, CCU_MS_SIZE);
}

TEST(CcuCostModelIr, BatchedReduceOver8RanksAndDegenerateGuards)
{
    const std::array<CcuStageSpec, 1> redSpec{{{CcuFusionOpKind::Reduce, kCcuLocalRoot, false}}};
    const auto groups16 = BuildCcuProgramLoopGroups(redSpec, 16U, 0U, 0U);
    ASSERT_EQ(groups16.size(), 1U);
    EXPECT_EQ(groups16[0].msSlotsPerIter, 8U);

    const auto hwTune = CcuHardwareAtomicParams::DefaultPtoAutoTune();
    const auto cap = CcuAcceleratorCapacity::ForQuotas(1024U, 128U, 128U);
    const auto plan16 = CcuCostModelSynthesizer::SelectBestPlan(groups16, hwTune, cap, 2U * kMiB, true, true);
    EXPECT_EQ(plan16.msPerLoop, 1U);
    EXPECT_GT(plan16.loops, kMinLoopCount);

    // Synthesized LUT Select must downgrade wide Reduce grain when sliceBytes is not aligned.
    const auto groups2 = BuildCcuProgramLoopGroups(redSpec, 2U, 0U, 0U);
    const auto lut2 = CcuCostModelSynthesizer::SynthesizeLut(groups2[0], hwTune, cap);
    const auto aligned20k = lut2.Select(20U * kKiB);
    EXPECT_EQ((20U * kKiB) % aligned20k.grainBytes, 0ULL);
    const auto partial5k = lut2.Select(5U * kKiB);
    EXPECT_EQ(partial5k.msPerLoop, 1U);

    // Degenerate zero inputs must not crash or divide by zero.
    EXPECT_DOUBLE_EQ(detail::EvaluateSegment(groups2[0], hwTune, 0U, 16U, CCU_MS_SIZE, false, 0U).tExecUs, 0.0);
    EXPECT_DOUBLE_EQ(detail::SimulateSegmentEventUs(groups2[0], hwTune, 0U, 16U, CCU_MS_SIZE, false, 0U), 0.0);
    EXPECT_DOUBLE_EQ(detail::SimulateSegmentEventUs(groups2[0], hwTune, 16U * kKiB, 0U, CCU_MS_SIZE, false, 0U), 0.0);
}

TEST(CcuLaunchCache, ValueBasedMatchDetectsInPlaceMutation)
{
    struct BufferView {
        const uint64_t* bases{nullptr};
        uint64_t bytes{0};
    };

    std::array<uint64_t, 2> inBases{0x10000ULL, 0x20000ULL};
    std::array<uint64_t, 2> outBases{0x30000ULL, 0x40000ULL};
    std::array<uint64_t, 2> tokens{0xAAULL, 0xBBULL};
    std::array<BufferView, 2> views{{{inBases.data(), kMiB}, {outBases.data(), kMiB}}};

    detail::CcuProgramLaunchCache<2> cache;
    EXPECT_FALSE(cache.Matches(2U, views, tokens.data(), nullptr));

    cache.Store(2U, views, tokens.data(), nullptr, std::vector<uint64_t>{1ULL, 2ULL, 3ULL});
    EXPECT_TRUE(cache.Matches(2U, views, tokens.data(), nullptr));

    // In-place mutation of the same pointer array must invalidate the match.
    outBases[1] = 0x50000ULL;
    EXPECT_FALSE(cache.Matches(2U, views, tokens.data(), nullptr));
    outBases[1] = 0x40000ULL;
    EXPECT_TRUE(cache.Matches(2U, views, tokens.data(), nullptr));

    CcuProgramLaunchState launch{};
    cache.FillCompactLaunchState(10U, false, launch);
    EXPECT_EQ(launch.issued, 0ULL);
    EXPECT_EQ(launch.workItemCount, 10U);
    EXPECT_EQ(launch.inputBytes, kMiB);
    EXPECT_EQ(launch.outputBytes, kMiB);
    EXPECT_EQ(launch.bases[0].input, 0x10000ULL);
    EXPECT_EQ(launch.bases[1].output, 0x40000ULL);
}

enum class MockFailPoint { None, PeerWindows, PrepareArgs, DispatchState };

struct MockBufferView {
    const uint64_t* bases{nullptr};
    uint64_t bytes{0};
};

int RunMockLaunch(
    detail::CcuProgramLaunchCache<2>& cache, const std::array<MockBufferView, 2>& views,
    const std::array<uint64_t, 2>& tokens, const CcuP2pPeerWindows* wins, MockFailPoint failAt,
    uint64_t& deviceViewBase, uint64_t& devicePeerBase)
{
    if (cache.Matches(2U, views, tokens.data(), wins)) {
        return 0;
    }
    return detail::ExecuteUncachedLaunch(
        cache, 2U, views, tokens.data(), wins, 0, -1,
        [&]() {
            deviceViewBase = views[0].bases[0];
            if (failAt == MockFailPoint::PeerWindows) {
                return false;
            }
            devicePeerBase = wins[0].payload.base;
            return true;
        },
        [&](std::vector<uint64_t>& packed) {
            if (failAt == MockFailPoint::PrepareArgs) {
                return -2;
            }
            packed = {views[0].bases[0], views[1].bases[1]};
            return 0;
        },
        [&](const auto&) { return failAt == MockFailPoint::DispatchState ? -3 : 0; });
}

TEST(CcuLaunchCache, FailureInvalidatesCacheAndPreservesDeviceConsistency)
{
    std::array<uint64_t, 2> basesA{0x100ULL, 0x200ULL};
    std::array<uint64_t, 2> basesB{0x300ULL, 0x400ULL};
    std::array<uint64_t, 2> tokens{0x11ULL, 0x22ULL};
    std::array<CcuP2pPeerWindows, 2> winA{{{{0x100ULL, kMiB, 1ULL}, {}}, {{0x200ULL, kMiB, 2ULL}, {}}}};
    std::array<CcuP2pPeerWindows, 2> winB{{{{0x300ULL, kMiB, 3ULL}, {}}, {{0x400ULL, kMiB, 4ULL}, {}}}};
    std::array<MockBufferView, 2> viewsA{{{basesA.data(), kMiB}, {basesA.data(), kMiB}}};
    std::array<MockBufferView, 2> viewsB{{{basesB.data(), kMiB}, {basesB.data(), kMiB}}};

    detail::CcuProgramLaunchCache<2> cache;
    uint64_t deviceViewBase = 0;
    uint64_t devicePeerBase = 0;

    // First launch fails at state upload: cache must stay invalid until explicit retry succeeds.
    EXPECT_EQ(
        RunMockLaunch(cache, viewsA, tokens, winA.data(), MockFailPoint::DispatchState, deviceViewBase, devicePeerBase),
        -3);
    EXPECT_FALSE(cache.valid);
    EXPECT_EQ(
        RunMockLaunch(cache, viewsA, tokens, winA.data(), MockFailPoint::None, deviceViewBase, devicePeerBase), 0);
    EXPECT_TRUE(cache.valid);

    // Switching to B and failing after overwriting device views must invalidate old cache A.
    for (MockFailPoint point : {MockFailPoint::PeerWindows, MockFailPoint::PrepareArgs, MockFailPoint::DispatchState}) {
        EXPECT_NE(RunMockLaunch(cache, viewsB, tokens, winB.data(), point, deviceViewBase, devicePeerBase), 0);
        EXPECT_FALSE(cache.valid);
        EXPECT_FALSE(cache.Matches(2U, viewsA, tokens.data(), winA.data()));
        EXPECT_FALSE(cache.Matches(2U, viewsB, tokens.data(), winB.data()));
        EXPECT_EQ(
            RunMockLaunch(cache, viewsA, tokens, winA.data(), MockFailPoint::None, deviceViewBase, devicePeerBase), 0);
        EXPECT_TRUE(cache.valid);
        EXPECT_EQ(deviceViewBase, 0x100ULL);
        EXPECT_EQ(devicePeerBase, 0x100ULL);
    }
}

TEST(CcuAdaptiveEncoding, SixteenMiBBoundaryAndOddRankQuotas)
{
    constexpr uint64_t kLutMaxBytes = static_cast<uint64_t>(CcuTuningLut::kEntries) * CCU_MS_SIZE;
    const uint16_t packed = PackCcuLoopPlan({32U, 4U});
    for (uint64_t bytes : std::array<uint64_t, 3>{kLutMaxBytes - 2U, kLutMaxBytes, kLutMaxBytes + 2U}) {
        const auto dirPlan = SelectCcuLoopPlan(bytes, 64U, 8U, CcuAdaptiveLoopMode::DirectDynamicGrain, packed);
        GoSize dirGo{};
        const GoConfig dirCfg{dirPlan.loops, CCU_MS_INTERLEAVE, static_cast<uint64_t>(dirPlan.msPerLoop) * CCU_MS_SIZE};
        EXPECT_TRUE(TryCalcCcuProgramGoSize(bytes, dirCfg, false, dirGo));
        const auto redPlan = SelectCcuLoopPlan(bytes, 64U, 2U, CcuAdaptiveLoopMode::ReduceMultiLayout, packed);
        GoSize redGo{};
        const GoConfig redCfg{redPlan.loops, CCU_MS_INTERLEAVE, static_cast<uint64_t>(redPlan.msPerLoop) * CCU_MS_SIZE};
        EXPECT_TRUE(TryCalcCcuProgramGoSize(bytes, redCfg, redCfg.memSlice > CCU_MS_SIZE, redGo));
    }

    // Odd / non-power-of-two ranks under restricted CCU_SCHED quotas (128 MS, 48 events, L <= 16).
    const auto hwTune = CcuHardwareAtomicParams::DefaultPtoAutoTune();
    const auto schedCap = CcuAcceleratorCapacity::ForQuotas(kCostModelCcuSchedMsPool, 48U, kCostModelCcuSchedLoopCap);
    for (uint32_t ranks : {3U, 5U, 6U, 7U}) {
        const std::array<CcuStageSpec, 1> redSpec{{{CcuFusionOpKind::Reduce, kCcuLocalRoot, false}}};
        const auto redGroups = BuildCcuProgramLoopGroups(redSpec, ranks, 0U, 0U);
        const auto redPlan =
            CcuCostModelSynthesizer::SelectBestPlan(redGroups, hwTune, schedCap, 2U * kMiB, true, true);
        EXPECT_LE(redPlan.loops, kCostModelCcuSchedLoopCap);
        EXPECT_LE(ranks * redPlan.msPerLoop, kCostModelMsPerCcuaGroup);
        EXPECT_LE(redPlan.loops * redGroups[0].EffectiveMsInterleave(redPlan.msPerLoop), kCostModelCcuSchedMsPool);

        const std::array<CcuStageSpec, 1> dirSpec{{{CcuFusionOpKind::Broadcast, kCcuLocalRoot, false}}};
        const auto dirGroups = BuildCcuProgramLoopGroups(dirSpec, ranks, 0U, 0U);
        const auto dirPlan =
            CcuCostModelSynthesizer::SelectBestPlan(dirGroups, hwTune, schedCap, 2U * kMiB, true, false);
        EXPECT_LE(dirPlan.loops, kCostModelCcuSchedLoopCap);
        EXPECT_LE(dirPlan.msPerLoop, CCU_MS_INTERLEAVE);
    }
}

} // namespace
