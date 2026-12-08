/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <pto/linx_collective.hpp>

#include "msgb_c_probe.h"

namespace {

template <std::size_t N>
struct BytePacket {
    unsigned char bytes[N];
};

enum class TaskKind : uint32_t { Start = 1, Stop = 2 };

struct StartTask {
    static constexpr TaskKind kMsgTag = TaskKind::Start;
    TaskKind tag = kMsgTag;
    uint32_t jobId = 0;
    uint64_t address = 0;
};

struct StopTask {
    static constexpr uint32_t kMsgTag = 2;
    uint32_t tag = kMsgTag;
    uint32_t reason = 0;
    uint64_t timestamp = 0;
};

struct QueryTask {
    static constexpr uint32_t kMsgTag = 3;
    uint32_t tag = kMsgTag;
    uint32_t slot = 0;
    uint64_t cookie = 0;
};

struct ShortAck {
    static constexpr uint8_t kMsgTag = 1;
    uint8_t tag = kMsgTag;
    uint8_t status = 0;
};

static_assert(sizeof(StartTask) == 16 && sizeof(StopTask) == 16 && sizeof(QueryTask) == 16 && sizeof(ShortAck) == 2);
static_assert(pto::VerifyMessageTags<StartTask, StopTask, QueryTask, ShortAck>());

struct RoundNotice {
    uint32_t tag;
    uint32_t round;
    uint64_t value;
};

struct RingToken {
    static constexpr uint64_t kMsgTag = UINT64_C(0x52494e47544f4b01);
    uint64_t tag = kMsgTag;
    uint32_t round = 0;
    uint32_t origin = 0;
    uint64_t checksum = 0;
};

template <std::size_t N>
void VerifyTypedRoundTrip(uint32_t msgbId, uint32_t endpoint)
{
    BytePacket<N> input{};
    BytePacket<N> output{};
    for (std::size_t i = 0; i < N; ++i) {
        input.bytes[i] = static_cast<unsigned char>(0xa5u ^ static_cast<unsigned char>(i * 3u));
    }

    // Stage all 1s beforehand to verify PTOSendMessage zeroes trailing padding bytes in the final word.
    for (unsigned w = 0; w < LINX_MSGB_MAX_WORDS; ++w) {
        pto::SSRSET(pto::MSGB_DATA1 + w, UINT64_MAX);
    }

    ASSERT_EQ(pto::PTOSendMessage(endpoint, input), LINX_MSGB_OK);

    linx_msgb_message raw{};
    ASSERT_EQ(linx_msgb_try_claim_on(msgbId, &raw), LINX_MSGB_OK);
    ASSERT_EQ(raw.count, (N + 7u) / 8u);
    for (std::size_t b = 0; b < raw.count * sizeof(uint64_t); ++b) {
        const auto wire = static_cast<unsigned char>(raw.words[b / 8u] >> (8u * (b % 8u)));
        const unsigned char expected = (b < N) ? input.bytes[b] : 0u;
        ASSERT_EQ(wire, expected);
    }
    ASSERT_EQ(linx_msgb_release_on(msgbId, raw.claim), LINX_MSGB_OK);

    ASSERT_EQ(pto::PTORecvMessage(msgbId, output), LINX_MSGB_OK);
    for (std::size_t i = 0; i < N; ++i) {
        ASSERT_EQ(output.bytes[i], input.bytes[i]);
    }
}

} // namespace

TEST(LinxMsgbTest, PureC11TransportAndZeroWordSend)
{
    pto::linx_collective::CollectiveFabric fabric;
    fabric.enableCoreEndpoint(0, 0, 0, 0, 1, 1);
    fabric.enableCoreEndpoint(1, 0, 0, 0, 1, 1);

    const uint32_t ep0 = pto::linx_collective::CollectiveFabric::endpointId(0, 0, 0, 0);
    const uint32_t ep1 = pto::linx_collective::CollectiveFabric::endpointId(1, 0, 0, 0);

    uint64_t words[10]{};
    for (unsigned i = 0; i < 10u; ++i) {
        words[i] = UINT64_C(0x1000200030004000) + i;
    }

    {
        pto::linx_collective::ScopedWorkerContext bind0(fabric, 0, 0, 0, 0, 0, 1, true);
        EXPECT_EQ(linx_msgb_c_local_endpoint(), ep0);
        EXPECT_EQ(linx_msgb_c_send_probe(ep1, words, 11u, nullptr), LINX_MSGB_BAD_COMMAND);
        EXPECT_EQ(linx_msgb_c_send_probe(ep1, nullptr, 1u, nullptr), LINX_MSGB_BAD_COMMAND);

        uint64_t txId0 = 0;
        EXPECT_EQ(linx_msgb_c_send_probe(ep1, nullptr, 0u, &txId0), LINX_MSGB_OK);
        EXPECT_EQ(txId0, 1u);
        EXPECT_EQ(linx_msgb_c_send_probe(ep1, words, 1u, nullptr), LINX_MSGB_BUSY);
    }

    {
        pto::linx_collective::ScopedWorkerContext bind1(fabric, 1, 0, 0, 0, 1, 1, true);
        unsigned count = 99u;
        uint32_t claimedEp = 0;
        uint64_t rxWords[10]{};
        EXPECT_EQ(linx_msgb_c_recv_probe(rxWords, &count, &claimedEp), LINX_MSGB_OK);
        EXPECT_EQ(count, 0u);
        EXPECT_EQ(claimedEp, ep1);
        EXPECT_EQ(linx_msgb_c_recv_probe(rxWords, &count, &claimedEp), LINX_MSGB_EMPTY);
    }

    {
        pto::linx_collective::ScopedWorkerContext bind0(fabric, 0, 0, 0, 0, 0, 1, true);
        uint64_t txId1 = 0;
        EXPECT_EQ(linx_msgb_c_send_probe(ep1, words, 10u, &txId1), LINX_MSGB_OK);
        EXPECT_EQ(txId1, 2u);
    }

    {
        pto::linx_collective::ScopedWorkerContext bind1(fabric, 1, 0, 0, 0, 1, 1, true);
        unsigned count = 0u;
        uint32_t claimedEp = 0;
        uint64_t rxWords[10]{};
        EXPECT_EQ(linx_msgb_c_recv_probe_on(2u, rxWords, &count, &claimedEp), LINX_MSGB_BAD_COMMAND);
        pto::SaCounter cProbeCounter{};
        EXPECT_EQ(linx_msgb_c_subscribe_probe_on(reinterpret_cast<uintptr_t>(&cProbeCounter), 1u, 2u), 2);
        EXPECT_EQ(linx_msgb_c_subscribe_probe_on(reinterpret_cast<uintptr_t>(&cProbeCounter), 1u, 1u), 0);
        EXPECT_EQ(linx_msgb_c_recv_probe(rxWords, &count, &claimedEp), LINX_MSGB_OK);
        ASSERT_EQ(count, 10u);
        EXPECT_EQ(claimedEp, ep1);
        for (unsigned i = 0; i < 10u; ++i) {
            EXPECT_EQ(rxWords[i], words[i]);
        }
    }
}

TEST(LinxMsgbTest, SsrStateMachineNotReadDomainAndReplay)
{
    pto::linx_collective::CollectiveFabric fabric(false);
    fabric.enableCoreEndpoint(0, 0, 0, 0, 7, 1);
    fabric.enableCoreEndpoint(1, 0, 0, 0, 8, 1);
    fabric.beginCoreInvocation(2, 1, 7);
    // Leave Core 2 ACR 1 unconfigured so we can bind its domain and enable it via MSGB_CFGSEL/DOMAIN/CFG SSRs.

    const uint32_t ep0 = pto::linx_collective::CollectiveFabric::endpointId(0, 0, 0, 0);
    const uint32_t ep1 = pto::linx_collective::CollectiveFabric::endpointId(1, 0, 0, 0);
    const uint32_t ep2Acr1 = pto::linx_collective::CollectiveFabric::endpointId(2, 0, 1, 0);

    // Non-kernel context faults on MSGB SSR access.
    {
        pto::linx_collective::ScopedWorkerContext hostBind(fabric, 0, 0, 0, 0, 0, 1, false);
        EXPECT_THROW((void)pto::SSRGET<pto::MSGB_DOMAIN>(), pto::linx_collective::MsgbFault);
        EXPECT_THROW((void)pto::SSRGET<pto::MSGB_ENDPOINT>(), pto::linx_collective::MsgbFault);
    }

    // Cross-domain send (domain 7 -> domain 8) is rejected as MSGB_BAD_COMMAND.
    {
        pto::linx_collective::ScopedWorkerContext bind0(fabric, 0, 0, 0, 0, 0, 1, true);
        EXPECT_EQ(pto::SSRGET<pto::SYS_LXLCID>(), 0u);
        EXPECT_EQ(pto::SSRGET<pto::SYS_PEID>(), 0u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_ENDPOINT>(), ep0);

        pto::SSRSET<pto::MSGB_DATA1>(0x11223344u);
        pto::BSE((UINT64_C(1) << 32u) | ep1);
        const uint64_t txStat = pto::SSRGET<pto::MSGB_TXSTAT>();
        EXPECT_EQ(txStat, 0x100u | static_cast<uint64_t>(LINX_MSGB_BAD_COMMAND));
    }

    // Mutating MSGB_DOMAIN after binding faults; disabling/re-enabling via MSGB_CFGSEL / MSGB_CFG works cleanly.
    {
        pto::linx_collective::ScopedWorkerContext bind1(fabric, 1, 0, 0, 0, 1, 1, true);
        pto::SSRSET<pto::MSGB_CFGSEL>(0u);
        pto::SSRSET<pto::MSGB_CFG>(0u);
        EXPECT_THROW((void)pto::SSRGET<pto::MSGB_ENDPOINT>(), pto::linx_collective::MsgbFault);
        EXPECT_THROW(pto::SSRSET<pto::MSGB_DOMAIN>(7u), pto::linx_collective::MsgbFault);
        constexpr uint64_t kCfgEnableEpoch1 = 1u | (UINT64_C(1) << 16u) | (UINT64_C(1) << 32u);
        pto::SSRSET<pto::MSGB_CFG>(kCfgEnableEpoch1);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_DOMAIN>(), 8u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_CFG>(), kCfgEnableEpoch1);
    }

    // Configure Core 2 ACR 1 via MSGB_CFGSEL=1, advance epochs to 2, and send from Core 0 (domain 7 -> domain 7).
    {
        pto::linx_collective::ScopedWorkerContext bind2Cfg(fabric, 2, 0, 0, 0, 2, 1, true);
        pto::SSRSET<pto::MSGB_CFGSEL>(1u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_CFGSEL>(), 1u);
        pto::SSRSET<pto::MSGB_CFG>(0u);
        constexpr uint64_t kCfgEnableEpoch2 = 1u | (UINT64_C(2) << 16u) | (UINT64_C(2) << 32u);
        pto::SSRSET<pto::MSGB_CFG>(kCfgEnableEpoch2);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_DOMAIN>(), 7u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_CFG>(), kCfgEnableEpoch2);
    }

    // Send a 2-word packet with occurrence key to verify DUPLICATE replay protection and NOT_READ check.
    {
        pto::linx_collective::ScopedWorkerContext bind0(fabric, 0, 0, 0, 0, 0, 1, true);
        auto [fab, ctx0] = pto::linx_collective::currentWorker();
        pto::SSRSET<pto::MSGB_DATA1>(0xaaaa0001u);
        pto::SSRSET<pto::MSGB_DATA2>(0xbbbb0002u);
        const uint64_t ctrl = (UINT64_C(2) << 32u) | ep2Acr1;
        fab->bseSend(ctx0, ctrl, 0x400010u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_TXSTAT>(), 0x100u | static_cast<uint64_t>(LINX_MSGB_OK));
        const uint64_t firstLo = pto::SSRGET<pto::MSGB_TXID_LO>();

        fab->bseSend(ctx0, ctrl, 0x400010u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_TXSTAT>(), 0x100u | static_cast<uint64_t>(LINX_MSGB_DUPLICATE));
        EXPECT_EQ(pto::SSRGET<pto::MSGB_TXID_LO>(), firstLo);
    }

    // Claim on Core 2 ACR 1 and test NOT_READ, BAD_TOKEN, TOKEN_MISMATCH, then complete read + ACK + RELEASE.
    {
        pto::linx_collective::ScopedWorkerContext bind2Acr1(fabric, 2, 0, 1, 0, 2, 1, true);
        pto::SSRSET<pto::MSGB_RXCLAIM>(1u);
        const uint64_t rxState = pto::SSRGET<pto::MSGB_RXSTATE>();
        ASSERT_EQ(rxState & 0xffu, static_cast<uint64_t>(LINX_MSGB_OK));
        const uint64_t token = pto::SSRGET<pto::MSGB_RXTOKEN>();

        // Read only DATA1 (not DATA2): ACK must report LINX_MSGB_NOT_READ.
        EXPECT_EQ(pto::SSRGET<pto::MSGB_DATA1>(), 0xaaaa0001u);
        pto::SSRSET<pto::MSGB_ACK>(token);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_ACKSTAT>() & 0xffu, static_cast<uint64_t>(LINX_MSGB_NOT_READ));

        // Bad token (zero epoch) and mismatched token.
        pto::SSRSET<pto::MSGB_ACK>(0u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_ACKSTAT>() & 0xffu, static_cast<uint64_t>(LINX_MSGB_BAD_TOKEN));
        pto::SSRSET<pto::MSGB_ACK>(token + 1u);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_ACKSTAT>() & 0xffu, static_cast<uint64_t>(LINX_MSGB_TOKEN_MISMATCH));

        // Read DATA2, then ACK, verify idempotent duplicate ACK, and RELEASE.
        EXPECT_EQ(pto::SSRGET<pto::MSGB_DATA2>(), 0xbbbb0002u);
        pto::SSRSET<pto::MSGB_ACK>(token);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_ACKSTAT>() & 0xffu, static_cast<uint64_t>(LINX_MSGB_OK));
        pto::SSRSET<pto::MSGB_ACK>(token);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_ACKSTAT>() & 0xffu, static_cast<uint64_t>(LINX_MSGB_DUPLICATE));

        pto::SSRSET<pto::MSGB_RXRELEASE>(token);
        EXPECT_EQ(pto::SSRGET<pto::MSGB_RXSTATE>() & 0xffu, static_cast<uint64_t>(LINX_MSGB_OK));
    }
}

TEST(LinxMsgbTest, TypedMessagesTagMultiplexPredicatesAndFinalClaimRecovery)
{
    pto::linx_collective::CollectiveFabric fabric;
    fabric.enableCoreEndpoint(0, 0, 0, 0, 1, 1);
    fabric.enableCoreEndpoint(0, 0, 0, 1, 1, 1);
    const uint32_t ep0 = pto::linx_collective::CollectiveFabric::peEndpointId(0, 0, 0, 0);
    const uint32_t ep1 = pto::linx_collective::CollectiveFabric::peEndpointId(0, 0, 1, 0);
    pto::linx_collective::ScopedWorkerContext bind0(fabric, 0, 0, 0, 0, 0, 1, true);

    VerifyTypedRoundTrip<1>(0u, ep0);
    VerifyTypedRoundTrip<7>(0u, ep0);
    VerifyTypedRoundTrip<8>(1u, ep1);
    VerifyTypedRoundTrip<9>(0u, ep0);
    VerifyTypedRoundTrip<63>(1u, ep1);
    VerifyTypedRoundTrip<80>(0u, ep0);

    // Out-of-range msgb_id >= 2 is rejected immediately across all PTORecvMessage overloads.
    StopTask invalidBankStop{};
    EXPECT_EQ(pto::PTORecvMessage(2u, invalidBankStop), LINX_MSGB_BAD_COMMAND);
    EXPECT_EQ(pto::PTORecvMessage(2u, invalidBankStop, pto::MsgWaitPolicy::WaitEvent), LINX_MSGB_BAD_COMMAND);
    EXPECT_EQ(pto::PTORecvMessage(2u, invalidBankStop, pto::MsgWaitPolicy::Spin), LINX_MSGB_BAD_COMMAND);
    EXPECT_EQ(
        pto::PTORecvMessage(
            2u, invalidBankStop, [](const StopTask&) { return true; }, pto::MsgWaitPolicy::Spin),
        LINX_MSGB_BAD_COMMAND);

    // Invalid runtime tag on outbound static-tagged message is rejected before staging/sending.
    StartTask invalidStart{TaskKind::Stop, 10u, 0x1000u};
    EXPECT_EQ(pto::PTOSendMessage(ep0, invalidStart), LINX_MSGB_BAD_COMMAND);

    // Pre-ACK tag demultiplexing across same-size (16B) StartTask, QueryTask, StopTask.
    StopTask sentStop{StopTask::kMsgTag, 7u, UINT64_C(0xdeadbeefcafe)};
    ASSERT_EQ(pto::PTOSendMessage(ep0, sentStop), LINX_MSGB_OK);

    StartTask rxStart{TaskKind::Start, 99u, 0xaaaau};
    QueryTask rxQuery{QueryTask::kMsgTag, 5u, 0xbbbbu};
    EXPECT_EQ(pto::PTORecvMessage(0u, rxStart), LINX_MSGB_BAD_COMMAND);
    EXPECT_EQ(rxStart.jobId, 99u);
    EXPECT_EQ(pto::PTORecvMessage(0u, rxQuery), LINX_MSGB_BAD_COMMAND);
    EXPECT_EQ(rxQuery.cookie, 0xbbbbu);

    StopTask rxStop{};
    ASSERT_EQ(pto::PTORecvMessage(0u, rxStop), LINX_MSGB_OK);
    EXPECT_EQ(rxStop.reason, 7u);
    EXPECT_EQ(rxStop.timestamp, UINT64_C(0xdeadbeefcafe));

    // Predicate filtering before ACK.
    RoundNotice sentNotice{1u, 5u, 0x777u};
    RoundNotice rxNotice{0u, 0u, 0x111u};
    ASSERT_EQ(pto::PTOSendMessage(ep0, sentNotice), LINX_MSGB_OK);
    EXPECT_EQ(
        pto::PTORecvMessage(0u, rxNotice, [](const RoundNotice& m) { return m.tag == 1u && m.round == 4u; }),
        LINX_MSGB_BAD_COMMAND);
    EXPECT_EQ(rxNotice.value, 0x111u);
    EXPECT_EQ(
        pto::PTORecvMessage(0u, rxNotice, [](const RoundNotice& m) { return m.tag == 1u && m.round == 5u; }),
        LINX_MSGB_OK);
    EXPECT_EQ(rxNotice.value, 0x777u);

    // Non-EMPTY errors (e.g., BAD_COMMAND on tag mismatch) return immediately from policy overloads without hanging.
    ASSERT_EQ(pto::PTOSendMessage(ep0, sentStop), LINX_MSGB_OK);
    EXPECT_EQ(pto::PTORecvMessage(0u, rxStart, pto::MsgWaitPolicy::WaitEvent), LINX_MSGB_BAD_COMMAND);
    EXPECT_EQ(pto::PTORecvMessage(0u, rxStart, pto::MsgWaitPolicy::Spin), LINX_MSGB_BAD_COMMAND);
    ASSERT_EQ(pto::PTORecvMessage(0u, rxStop, pto::MsgWaitPolicy::Spin), LINX_MSGB_OK);
    EXPECT_EQ(rxStop.reason, 7u);

    // Final claim sequence (2^48 - 1) retains unacknowledged snapshot on mismatch and recovers on matching reader.
    constexpr uint64_t kFinalSeq = UINT64_C(0xffffffffffff);
    fabric.setClaimSequenceForTest(ep0, kFinalSeq - 1u);
    QueryTask finalQuery{QueryTask::kMsgTag, 11u, UINT64_C(0x123456789abcdef0)};
    ASSERT_EQ(pto::PTOSendMessage(ep0, finalQuery), LINX_MSGB_OK);
    EXPECT_EQ(pto::PTORecvMessage(0u, rxStart), LINX_MSGB_EXHAUSTED);
    EXPECT_EQ(pto::PTORecvMessage(0u, rxStop), LINX_MSGB_EXHAUSTED);
    ASSERT_EQ(pto::PTORecvMessage(0u, rxQuery), LINX_MSGB_OK);
    EXPECT_EQ(rxQuery.slot, 11u);
    EXPECT_EQ(rxQuery.cookie, UINT64_C(0x123456789abcdef0));
}

TEST(LinxMsgbTest, MultiCoreRingAndBackpressureSpinWithFourRecvOverloads)
{
    constexpr unsigned kCores = 4u;
    constexpr unsigned kRounds = 8u;
    std::array<uint64_t, kCores> finalChecksums{};
    std::atomic<unsigned> bweWakeVerified{0u};

    pto::linx_collective::ClusterConfig cfg;
    cfg.coreCount = kCores;
    cfg.peCount = 1u;
    cfg.domain = 1u;

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned pe) {
            ASSERT_EQ(pe, 0u);
            ASSERT_EQ(pto::SSRGET<pto::SYS_LXLCID>(), core);
            const uint32_t nextEp =
                pto::linx_collective::CollectiveFabric::peEndpointId((core + 1u) % kCores, 0u, 0u, 0u);

            uint64_t running = UINT64_C(0x1000) + core;
            for (unsigned r = 0u; r < kRounds; ++r) {
                RingToken outbound{RingToken::kMsgTag, r, core, running};
                // PTOSendMessage spins through LINX_MSGB_BUSY backpressure until the single-slot bank drains.
                ASSERT_EQ(pto::PTOSendMessage(nextEp, outbound), LINX_MSGB_OK);

                RingToken inbound{};
                const pto::MsgWaitPolicy policy =
                    (r % 2u == 0u) ? pto::MsgWaitPolicy::WaitEvent : pto::MsgWaitPolicy::Spin;
                if (r % 4u < 2u) {
                    // 3-argument PTORecvMessage(msgb_id, payload, policy) overload (both lvalue and rvalue policies).
                    const linx_msgb_result res = (r % 2u == 0u) ?
                                                     pto::PTORecvMessage(0u, inbound, policy) :
                                                     pto::PTORecvMessage(0u, inbound, pto::MsgWaitPolicy::Spin);
                    ASSERT_EQ(res, LINX_MSGB_OK);
                    EXPECT_EQ(inbound.round, r);
                } else {
                    // 4-argument PTORecvMessage(msgb_id, payload, accept, policy) overload.
                    ASSERT_EQ(
                        pto::PTORecvMessage(
                            0u, inbound, [r](const RingToken& tok) { return tok.round == r; }, policy),
                        LINX_MSGB_OK);
                }
                EXPECT_EQ(inbound.origin, (core + kCores - 1u) % kCores);
                running = (running * 131u) ^ inbound.checksum ^ r;
            }
            finalChecksums[core] = running;
            bweWakeVerified.fetch_add(1u, std::memory_order_relaxed);
        },
        cfg);

    EXPECT_EQ(bweWakeVerified.load(), kCores);
    for (unsigned c = 0u; c < kCores; ++c) {
        EXPECT_NE(finalChecksums[c], 0u);
    }

    // Backpressure burst: Core 0 sends 6 back-to-back messages to Core 1's single-slot bank via PTOSendMessage.
    pto::linx_collective::ClusterConfig burstCfg;
    burstCfg.coreCount = 2u;
    burstCfg.peCount = 1u;
    burstCfg.domain = 1u;
    std::array<uint64_t, 6> receivedSeq{};
    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned) {
            const uint32_t ep1 = pto::linx_collective::CollectiveFabric::peEndpointId(1u, 0u, 0u, 0u);
            if (core == 0u) {
                for (uint32_t seq = 0u; seq < 6u; ++seq) {
                    RoundNotice msg{77u, seq, UINT64_C(0x9000) + seq};
                    ASSERT_EQ(pto::PTOSendMessage(ep1, msg), LINX_MSGB_OK);
                }
            } else {
                for (uint32_t seq = 0u; seq < 6u; ++seq) {
                    RoundNotice rx{};
                    ASSERT_EQ(pto::PTORecvMessage(0u, rx, pto::MsgWaitPolicy::WaitEvent), LINX_MSGB_OK);
                    EXPECT_EQ(rx.tag, 77u);
                    EXPECT_EQ(rx.round, seq);
                    receivedSeq[seq] = rx.value;
                }
            }
        },
        burstCfg);
    for (uint32_t seq = 0u; seq < 6u; ++seq) {
        EXPECT_EQ(receivedSeq[seq], UINT64_C(0x9000) + seq);
    }
}

TEST(LinxMsgbTest, TwoThreadsOnePeShareTwoMsgbsWithoutThreadIsolation)
{
    pto::linx_collective::CollectiveFabric fabric;
    fabric.beginCoreInvocation(0u, 1u, 1u);

    const uint32_t epBank0 = pto::linx_collective::CollectiveFabric::peEndpointId(0u, 0u, 0u, 0u);
    const uint32_t epBank1 = pto::linx_collective::CollectiveFabric::peEndpointId(0u, 0u, 1u, 0u);
    ASSERT_EQ(epBank0, 0u);
    ASSERT_EQ(epBank1, 64u);

    // 1) Cross-thread claim/read/ack/release handoff on the SAME MSGB bank (msgb_id = 1) + C11 *_on probes.
    {
        pto::linx_collective::ScopedWorkerContext thread1(fabric, 0u, 0u, 0u, 1u, 0u, 1u, true);
        EXPECT_EQ(pto::SSRGET<pto::SYS_PEID>(), 0u);
        EXPECT_EQ(pto::SSRGET<pto::SYS_THREAD_ID>(), 1u);
        EXPECT_EQ(linx_msgb_c_local_endpoint_on(0u), epBank0);
        EXPECT_EQ(linx_msgb_c_local_endpoint_on(1u), epBank1);

        const uint64_t payloadWords[2] = {UINT64_C(0x1111222233334444), UINT64_C(0x5555666677778888)};
        uint64_t sentLo = 0u;
        ASSERT_EQ(linx_msgb_c_send_probe_on(0u, epBank1, payloadWords, 2u, &sentLo), LINX_MSGB_OK);
        EXPECT_EQ(sentLo, 1u);
    }

    linx_msgb_claim sharedClaim{};
    {
        // Thread 0 claims msgb_id = 1 (even though Thread 0's thread slot is 0).
        pto::linx_collective::ScopedWorkerContext thread0(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);
        EXPECT_EQ(pto::SSRGET<pto::SYS_THREAD_ID>(), 0u);
        linx_msgb_message claimed{};
        ASSERT_EQ(linx_msgb_try_claim_on(1u, &claimed), LINX_MSGB_OK);
        ASSERT_EQ(claimed.count, 2u);
        EXPECT_EQ(claimed.claim.endpoint, epBank1);
        EXPECT_EQ(claimed.words[0], UINT64_C(0x1111222233334444));
        EXPECT_EQ(claimed.words[1], UINT64_C(0x5555666677778888));
        sharedClaim = claimed.claim;
    }

    {
        // Thread 1 sees LINX_MSGB_BUSY on a duplicate claim attempt, then reads, ACKs, and releases Thread 0's claim.
        pto::linx_collective::ScopedWorkerContext thread1(fabric, 0u, 0u, 0u, 1u, 0u, 1u, true);
        linx_msgb_message secondClaim{};
        EXPECT_EQ(linx_msgb_try_claim_on(1u, &secondClaim), LINX_MSGB_BUSY);

        // Verify Thread 0's per-thread RXSTATE latch was NOT clobbered by Thread 1's BUSY claim attempt.
        {
            pto::linx_collective::ScopedWorkerContext thread0Check(fabric, 0u, 0u, 0u, 0u, 0u, 1u, true);
            EXPECT_EQ(pto::SSRGET<pto::MSGB_RXSTATE>(1u) & 0xffu, static_cast<uint64_t>(LINX_MSGB_OK));
        }

        linx_msgb_message handoff{};
        ASSERT_EQ(linx_msgb_read_claim_on(1u, &handoff), LINX_MSGB_OK);
        EXPECT_EQ(handoff.claim.token, sharedClaim.token);
        EXPECT_EQ(handoff.acked, 0u);
        ASSERT_EQ(linx_msgb_ack_on(1u, sharedClaim), LINX_MSGB_OK);
        ASSERT_EQ(linx_msgb_release_on(1u, sharedClaim), LINX_MSGB_OK);
    }

    // 2) Live 2-Core x 1-PE x 2-Thread cluster: each thread sends to peer core's msgb_id = tid while receiving on
    //    the CROSSED local MSGB bank rxBank = 1 - tid (Thread 0 receives on msgb_id = 1, Thread 1 on msgb_id = 0).
    constexpr unsigned kRounds = 6u;
    std::array<std::array<uint64_t, 2>, 2> threadDigests{};
    pto::linx_collective::MultiCoreConfig cfg;
    cfg.coreCount = 2u;
    cfg.peCount = 1u;
    cfg.threadsPerPe = 2u;
    cfg.domain = 1u;

    pto::linx_collective::runMultiCore(
        [&](unsigned core, unsigned pe, unsigned tid) {
            ASSERT_EQ(pe, 0u);
            ASSERT_LT(tid, 2u);
            ASSERT_EQ(pto::SSRGET<pto::SYS_PEID>(), 0u);
            ASSERT_EQ(pto::SSRGET<pto::SYS_THREAD_ID>(), tid);

            const unsigned peerCore = 1u - core;
            const uint32_t txDst = pto::linx_collective::CollectiveFabric::peEndpointId(peerCore, 0u, tid, 0u);
            const uint32_t rxBank = 1u - tid;

            uint64_t acc = UINT64_C(0xabcd0000) + core * 16u + tid;
            for (unsigned r = 0u; r < kRounds; ++r) {
                RoundNotice outbound{100u + tid, r, UINT64_C(0x5000) + core * 256u + tid * 32u + r};
                ASSERT_EQ(pto::PTOSendMessage(txDst, outbound), LINX_MSGB_OK);

                RoundNotice inbound{};
                const uint32_t expectedTag = 100u + rxBank;
                if (r % 2u == 0u) {
                    ASSERT_EQ(pto::PTORecvMessage(rxBank, inbound, pto::MsgWaitPolicy::WaitEvent), LINX_MSGB_OK);
                } else {
                    ASSERT_EQ(
                        pto::PTORecvMessage(
                            rxBank, inbound,
                            [expectedTag, r](const RoundNotice& m) { return m.tag == expectedTag && m.round == r; },
                            pto::MsgWaitPolicy::Spin),
                        LINX_MSGB_OK);
                }
                EXPECT_EQ(inbound.tag, expectedTag);
                EXPECT_EQ(inbound.round, r);
                EXPECT_EQ(inbound.value, UINT64_C(0x5000) + peerCore * 256u + rxBank * 32u + r);
                acc = (acc * 257u) ^ inbound.value;
                pto::SYNC_CORE();
            }
            threadDigests[core][tid] = acc;
        },
        cfg);

    for (unsigned c = 0u; c < 2u; ++c) {
        for (unsigned t = 0u; t < 2u; ++t) {
            EXPECT_NE(threadDigests[c][t], 0u);
        }
    }
}
