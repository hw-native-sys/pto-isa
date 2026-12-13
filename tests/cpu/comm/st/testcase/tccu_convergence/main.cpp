/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// CPU-SIM coverage for CCU communication-computing convergence.
//
// The NPU CCU path lets the AIV compute a partial into a tile and publish it to
// the CCU input HBM (CcuInputSource::AivStored) before the collective runs. The
// CPU simulator models that input port in software, so these tests drive the
// CPU CCU implementations directly with plain host buffers and check both the
// published input and the collective result.

#include <algorithm>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "pto/pto-inst.hpp"
#include "pto/comm/comm_types.hpp"

namespace {

using namespace pto;
using namespace pto::comm;

constexpr int kCount = 8;

using ShapeDyn = Shape<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
using StrideDyn = Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC>;
using Global = GlobalTensor<float, ShapeDyn, StrideDyn, Layout::ND>;

Global MakeGlobal(float* base, int rows, int cols)
{
    ShapeDyn shape(1, 1, 1, rows, cols);
    StrideDyn stride(rows * cols, rows * cols, rows * cols, cols, 1);
    return Global(base, shape, stride);
}

template <int Rows, int Cols>
using VecTile = Tile<TileType::Vec, float, Rows, Cols, BLayout::RowMajor>;

template <typename TileT>
void FillTile(TileT& tile, float value)
{
    const int elements = tile.GetValidRow() * tile.GetValidCol();
    for (int i = 0; i < elements; ++i) {
        tile.data()[i] = value;
    }
}

template <typename TileT>
void FillTileSequence(TileT& tile)
{
    const int elements = tile.GetValidRow() * tile.GetValidCol();
    for (int i = 0; i < elements; ++i) {
        tile.data()[i] = static_cast<float>(i);
    }
}

template <bool Reduce, bool PingPong>
void CheckRootFirst()
{
    constexpr int nranks = 3;
    constexpr float unset = -1.0f;
    const int outputRows = Reduce ? 1 : nranks;
    std::vector<float> rankBuf(nranks * kCount, unset);
    std::vector<float> dstBuf(outputRows * kCount, unset);
    Global tensors[nranks];
    for (int r = 0; r < nranks; ++r) {
        tensors[r] = MakeGlobal(rankBuf.data() + r * kCount, 1, kCount);
    }

    // Reuse the same buffers for another invocation to check that readiness resets.
    for (int round = 0; round < 2; ++round) {
        std::fill(dstBuf.begin(), dstBuf.end(), unset);
        for (int r = 0; r < nranks; ++r) {
            // The root's tile and view objects go out of scope before the next rank calls.
            ParallelGroup<Global> pg(tensors, nranks, 0);
            Global dst = r == 0 ? MakeGlobal(dstBuf.data(), outputRows, kCount) : Global{};
            VecTile<1, kCount> tile;
            VecTile<1, kCount> ping;
            VecTile<1, kCount> pong;
            TASSIGN(tile, 0);
            TASSIGN(ping, kCount * sizeof(float));
            TASSIGN(pong, 2 * kCount * sizeof(float));
            const float value = static_cast<float>(round * nranks + r + 1);
            FillTile(tile, value);
            CcuTriggerContext ctx{0, 0, static_cast<uint32_t>(r), CcuInputSource::AivStored};
            if constexpr (Reduce && PingPong) {
                TREDUCE<CollEngine::CCU>(pg, dst, tile, ping, pong, ReduceOp::Sum, ctx);
            } else if constexpr (Reduce) {
                TREDUCE<CollEngine::CCU>(pg, dst, tile, ping, ReduceOp::Sum, ctx);
            } else if constexpr (PingPong) {
                TGATHER<CollEngine::CCU>(pg, dst, tile, ping, ctx);
            } else {
                TGATHER<CollEngine::CCU>(pg, dst, tile, ctx);
            }
            for (int i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(rankBuf[r * kCount + i], value);
            }
            if (r + 1 < nranks) {
                for (float result : dstBuf) {
                    EXPECT_FLOAT_EQ(result, unset);
                }
            }
        }

        for (int row = 0; row < outputRows; ++row) {
            const int base = round * nranks;
            const int expected = Reduce ? nranks * base + nranks * (nranks + 1) / 2 : base + row + 1;
            for (int i = 0; i < kCount; ++i) {
                EXPECT_FLOAT_EQ(dstBuf[row * kCount + i], static_cast<float>(expected));
            }
        }
    }
}

} // namespace

TEST(CcuConvergence, GatherAivStoredRootFirst) { CheckRootFirst<false, false>(); }

TEST(CcuConvergence, GatherAivStoredPingPongRootFirst) { CheckRootFirst<false, true>(); }

TEST(CcuConvergence, ReduceAivStoredRootFirst) { CheckRootFirst<true, false>(); }

TEST(CcuConvergence, ReduceAivStoredPingPongRootFirst) { CheckRootFirst<true, true>(); }

// AivStored: every rank publishes its own partial, then the root gathers.
TEST(CcuConvergence, GatherAivStored)
{
    constexpr int nranks = 2;
    std::vector<float> rankBuf(nranks * kCount, -1.0f);
    std::vector<float> dstBuf(nranks * kCount, -1.0f);

    Global tensors[nranks];
    for (int r = 0; r < nranks; ++r) {
        tensors[r] = MakeGlobal(rankBuf.data() + r * kCount, 1, kCount);
    }
    Global dst = MakeGlobal(dstBuf.data(), nranks, kCount);
    ParallelGroup<Global> pg(tensors, nranks, 0);

    VecTile<1, kCount> tile;
    TASSIGN(tile, 0);

    // Non-root ranks publish first; the root publishes and gathers last.
    for (int r = nranks - 1; r >= 0; --r) {
        FillTile(tile, static_cast<float>(r + 1));
        CcuTriggerContext ctx{0, 0, static_cast<uint32_t>(r), CcuInputSource::AivStored};
        TGATHER<CollEngine::CCU>(pg, dst, tile, ctx);
    }

    for (int r = 0; r < nranks; ++r) {
        for (int i = 0; i < kCount; ++i) {
            EXPECT_FLOAT_EQ(rankBuf[r * kCount + i], static_cast<float>(r + 1));
            EXPECT_FLOAT_EQ(dstBuf[r * kCount + i], static_cast<float>(r + 1));
        }
    }
}

// HostManaged: the caller pre-fills the group and only the root invokes the
// collective. This is the legacy behaviour and must be unchanged.
TEST(CcuConvergence, GatherHostManaged)
{
    constexpr int nranks = 2;
    std::vector<float> rankBuf(nranks * kCount, -1.0f);
    std::vector<float> dstBuf(nranks * kCount, -1.0f);

    Global tensors[nranks];
    for (int r = 0; r < nranks; ++r) {
        for (int i = 0; i < kCount; ++i) {
            rankBuf[r * kCount + i] = static_cast<float>(r + 1);
        }
        tensors[r] = MakeGlobal(rankBuf.data() + r * kCount, 1, kCount);
    }
    Global dst = MakeGlobal(dstBuf.data(), nranks, kCount);
    ParallelGroup<Global> pg(tensors, nranks, 0);

    VecTile<1, kCount> tile;
    TASSIGN(tile, 0);
    CcuTriggerContext ctx{0, 0, 0, CcuInputSource::HostManaged};
    TGATHER<CollEngine::CCU>(pg, dst, tile, ctx);

    for (int r = 0; r < nranks; ++r) {
        for (int i = 0; i < kCount; ++i) {
            EXPECT_FLOAT_EQ(dstBuf[r * kCount + i], static_cast<float>(r + 1));
        }
    }
}

// AivStored: each rank publishes its partial, the root reduces them.
TEST(CcuConvergence, ReduceAivStored)
{
    constexpr int nranks = 2;
    std::vector<float> rankBuf(nranks * kCount, -1.0f);
    std::vector<float> dstBuf(kCount, -1.0f);

    Global tensors[nranks];
    for (int r = 0; r < nranks; ++r) {
        tensors[r] = MakeGlobal(rankBuf.data() + r * kCount, 1, kCount);
    }
    Global dst = MakeGlobal(dstBuf.data(), 1, kCount);
    ParallelGroup<Global> pg(tensors, nranks, 0);

    VecTile<1, kCount> accTile;
    VecTile<1, kCount> recvTile;
    TASSIGN(accTile, 0);
    TASSIGN(recvTile, kCount * static_cast<int>(sizeof(float)));

    for (int r = nranks - 1; r >= 0; --r) {
        FillTile(accTile, static_cast<float>(r + 1));
        CcuTriggerContext ctx{0, 0, static_cast<uint32_t>(r), CcuInputSource::AivStored};
        TREDUCE<CollEngine::CCU>(pg, dst, accTile, recvTile, ReduceOp::Sum, ctx);
    }

    const float expected = static_cast<float>(nranks * (nranks + 1) / 2);
    for (int r = 0; r < nranks; ++r) {
        for (int i = 0; i < kCount; ++i) {
            EXPECT_FLOAT_EQ(rankBuf[r * kCount + i], static_cast<float>(r + 1));
        }
    }
    for (int i = 0; i < kCount; ++i) {
        EXPECT_FLOAT_EQ(dstBuf[i], expected);
    }
}

// AivStored: the root publishes the full source tile, then scatters slices.
TEST(CcuConvergence, ScatterAivStored)
{
    constexpr int nranks = 2;
    std::vector<float> srcBuf(nranks * kCount, -1.0f);
    std::vector<float> dstBuf(nranks * kCount, -1.0f);

    Global src = MakeGlobal(srcBuf.data(), nranks, kCount);
    Global tensors[nranks];
    for (int r = 0; r < nranks; ++r) {
        tensors[r] = MakeGlobal(dstBuf.data() + r * kCount, 1, kCount);
    }
    ParallelGroup<Global> pg(tensors, nranks, 0);

    VecTile<nranks, kCount> tile;
    TASSIGN(tile, 0);
    FillTileSequence(tile);

    CcuTriggerContext ctx{0, 0, 0, CcuInputSource::AivStored};
    TSCATTER<CollEngine::CCU>(pg, src, tile, ctx);

    for (int i = 0; i < nranks * kCount; ++i) {
        EXPECT_FLOAT_EQ(srcBuf[i], static_cast<float>(i));
    }
    for (int r = 0; r < nranks; ++r) {
        for (int i = 0; i < kCount; ++i) {
            EXPECT_FLOAT_EQ(dstBuf[r * kCount + i], static_cast<float>(r * kCount + i));
        }
    }
}

// AivStored: the root publishes its tile, then broadcasts it to every rank.
TEST(CcuConvergence, BroadcastAivStored)
{
    constexpr int nranks = 2;
    std::vector<float> srcBuf(kCount, -1.0f);
    std::vector<float> dstBuf(nranks * kCount, -1.0f);

    Global src = MakeGlobal(srcBuf.data(), 1, kCount);
    Global tensors[nranks];
    for (int r = 0; r < nranks; ++r) {
        tensors[r] = MakeGlobal(dstBuf.data() + r * kCount, 1, kCount);
    }
    ParallelGroup<Global> pg(tensors, nranks, 0);

    VecTile<1, kCount> tile;
    TASSIGN(tile, 0);
    FillTile(tile, 5.0f);

    CcuTriggerContext ctx{0, 0, 0, CcuInputSource::AivStored};
    TBROADCAST<CollEngine::CCU>(pg, src, tile, ctx);

    for (int i = 0; i < kCount; ++i) {
        EXPECT_FLOAT_EQ(srcBuf[i], 5.0f);
    }
    for (int r = 0; r < nranks; ++r) {
        for (int i = 0; i < kCount; ++i) {
            EXPECT_FLOAT_EQ(dstBuf[r * kCount + i], 5.0f);
        }
    }
}
