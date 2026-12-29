/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_TESTS_NPU_A5_COMM_ST_TESTCASE_TCCU_PARTITION_TEST_HPP
#define PTO_TESTS_NPU_A5_COMM_ST_TESTCASE_TCCU_PARTITION_TEST_HPP

#include <pto/pto-inst.hpp>

using namespace pto;
using namespace pto::comm;

using TestShape = Shape<1, 1, 1, 1, -1>;
using TestStride = pto::Stride<-1, -1, -1, -1, 1>;
using Gm = GlobalTensor<half, TestShape, TestStride>;
using AddGm = GlobalTensor<half, Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>>;
using AddTile = Tile<TileType::Vec, half, 1, 128>;

template <int N>
PTO_INTERNAL void BindGroups(Gm (&groups)[N][2], __gm__ uint64_t* bases, int words)
{
    dcci(reinterpret_cast<__gm__ void*>(bases), cache_line_t::SINGLE_CACHE_LINE);
    for (int i = 0; i < N; ++i) {
        for (int rank = 0; rank < 2; ++rank) {
            groups[i][rank] =
                Gm(reinterpret_cast<__gm__ half*>(bases[2 * i + rank]), TestShape(1, 1, 1, 1, words),
                   TestStride(words, words, words, words, 1));
        }
    }
}

PTO_INTERNAL void LoadInputs(Gm& source, __gm__ uint64_t* bases, AddTile& left, AddTile& bias, AddTile& dst)
{
    TASSIGN(left, 0);
    TASSIGN(bias, 256);
    TASSIGN(dst, 512);
    AddGm a(source.data());
    AddGm b(reinterpret_cast<__gm__ half*>(bases[6]));
    TLOAD(left, a);
    TLOAD(bias, b);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

PTO_INTERNAL void StoreResult(__gm__ half* addr, AddTile& dst)
{
    AddGm c(addr);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(c, dst);
    pipe_barrier(PIPE_ALL);
}

PTO_INTERNAL void AddBias(Gm& source, __gm__ uint64_t* bases, __gm__ half* output)
{
    AddTile left, bias, dst;
    LoadInputs(source, bases, left, bias, dst);
    TADD(dst, left, bias);
    StoreResult(output, dst);
}

#endif // PTO_TESTS_NPU_A5_COMM_ST_TESTCASE_TCCU_PARTITION_TEST_HPP
