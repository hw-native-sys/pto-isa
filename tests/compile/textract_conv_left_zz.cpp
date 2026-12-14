/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

// Must fail with the CPU TEXTRACT Left Nz layout assertion:
// g++ -std=c++20 -D__CPU_SIM -Include -fsyntax-only tests/compile/textract_conv_left_zz.cpp
#include <pto/pto-inst.hpp>

using namespace pto;

using Feature = ConvTile<TileType::Mat, float, 32 * 32 * sizeof(float), Layout::NC1HWC0, ConvTileShape<1, 4, 4, 8, 8>>;
using LeftZz = Tile<TileType::Left, float, 32, 32, BLayout::RowMajor, 32, 32, SLayout::RowMajor>;

void extractToLeftZz(LeftZz& dst, Feature& src) { TEXTRACT(dst, src, 0, 0); }
