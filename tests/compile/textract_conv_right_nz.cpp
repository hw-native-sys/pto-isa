/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the license.
*/

// This must fail to compile with the static assertion in the CPU TEXTRACT implementation:
// g++ -std=c++20 -D__CPU_SIM -Include -fsyntax-only tests/compile/textract_conv_right_nz.cpp
#include <pto/pto-inst.hpp>

using namespace pto;

using Filter =
    ConvTile<TileType::Mat, uint16_t, 32 * 32 * sizeof(uint16_t), Layout::FRACTAL_Z, ConvTileShape<2, 2, 16, 16>>;
using RightNz = Tile<TileType::Right, uint16_t, 32, 32, BLayout::ColMajor, 32, 32, SLayout::RowMajor>;

void extractToRightNz(RightNz& dst, Filter& src) { TEXTRACT(dst, src, 0, 0); }
