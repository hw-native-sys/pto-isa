/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <cstdint>
#include <pto/pto-inst.hpp>
#include <pto/common/pto_tile.hpp>

using namespace pto;

using TensorShape = Shape<1, 1, 1, 2, 32>;
using DenseStride = Stride<64, 64, 64, 32, 1>;
using OutputStride = Stride<1, 1, 1, -1, 1>;
using InputTensor = GlobalTensor<uint8_t, TensorShape, DenseStride, Layout::ND>;
using OutputTensor = GlobalTensor<uint8_t, TensorShape, OutputStride, Layout::ND>;
using DataTile = Tile<TileType::Vec, uint8_t, 2, 32, BLayout::RowMajor, -1, -1>;
using DnShape = Shape<1, 1, 1, 32, 2>;
using DnDenseStride = Stride<64, 64, 64, 1, 32>;
using DnOutputStride = Stride<1, 1, 1, 1, -1>;
using DnInputTensor = GlobalTensor<uint8_t, DnShape, DnDenseStride, Layout::DN>;
using DnOutputTensor = GlobalTensor<uint8_t, DnShape, DnOutputStride, Layout::DN>;
using DnDataTile = Tile<TileType::Vec, uint8_t, 32, 2, BLayout::ColMajor, -1, -1>;
using NzShape = Shape<1, 2, 1, 16, 32>;
using NzDenseStride = Stride<1024, 512, 512, 32, 1>;
using NzOutputStride = Stride<1, -1, 512, 32, 1>;
using NzInputTensor = GlobalTensor<uint8_t, NzShape, NzDenseStride, Layout::NZ>;
using NzOutputTensor = GlobalTensor<uint8_t, NzShape, NzOutputStride, Layout::NZ>;
using NzDataTile = Tile<TileType::Vec, uint8_t, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512>;

__global__ AICORE void TStoreLargeStrideKernel(__gm__ uint8_t* out, __gm__ uint8_t* src, int64_t rowStride)
{
    InputTensor input(src);
    OutputTensor output(out, {}, OutputStride(1, 1, 1, rowStride, 1));
    DataTile tile(2, 32);
    TASSIGN(tile, 0x0);
    TLOAD(tile, input);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(output, tile);
}

void LaunchTStoreLargeStride(uint8_t* out, uint8_t* src, int64_t rowStride, void* stream)
{
    TStoreLargeStrideKernel<<<1, nullptr, stream>>>(out, src, rowStride);
}

__global__ AICORE void TStoreLargeStrideDnKernel(__gm__ uint8_t* out, __gm__ uint8_t* src, int64_t colStride)
{
    DnInputTensor input(src);
    DnOutputTensor output(out, {}, DnOutputStride(1, 1, 1, 1, colStride));
    DnDataTile tile(32, 2);
    TASSIGN(tile, 0x0);
    TLOAD(tile, input);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(output, tile);
}

void LaunchTStoreLargeStrideDn(uint8_t* out, uint8_t* src, int64_t colStride, void* stream)
{
    TStoreLargeStrideDnKernel<<<1, nullptr, stream>>>(out, src, colStride);
}

__global__ AICORE void TStoreLargeStrideNzKernel(__gm__ uint8_t* out, __gm__ uint8_t* src, int64_t blockStride)
{
    NzInputTensor input(src);
    NzOutputTensor output(out, {}, NzOutputStride(1, blockStride, 512, 32, 1));
    NzDataTile tile(16, 64);
    TASSIGN(tile, 0x0);
    TLOAD(tile, input);
#ifndef __PTO_AUTO__
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
#endif
    TSTORE(output, tile);
}

void LaunchTStoreLargeStrideNz(uint8_t* out, uint8_t* src, int64_t blockStride, void* stream)
{
    TStoreLargeStrideNzKernel<<<1, nullptr, stream>>>(out, src, blockStride);
}
