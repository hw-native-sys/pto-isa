/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TPIPE_PERIOD_TEST_H_
#define TPIPE_PERIOD_TEST_H_

#include <cstdint>

namespace tpipe_period_test {
constexpr int ROWS = 64;
constexpr int COLS = 64;
constexpr int PANEL_ROWS = ROWS / 2;
constexpr int PANEL_PITCH = PANEL_ROWS + 1;
constexpr int NZ_COLUMNS = 16;
constexpr int PANEL_WORDS = PANEL_PITCH * COLS;
constexpr int TILE_ELEMENTS = ROWS * COLS;
constexpr int GUARD_WORDS = 8;
constexpr int OUTPUT_WORDS = TILE_ELEMENTS + 2 * GUARD_WORDS;
constexpr uint32_t GUARD = 0xdeadbeef;
constexpr int C2V_COLS = 256;
constexpr int C2V_COUNT = 5;
constexpr int C2V_ELEMENTS = ROWS * C2V_COLS;
constexpr int C2V_OUTPUT_WORDS = C2V_ELEMENTS + 2 * GUARD_WORDS;

enum class C2VMode { OrdinaryUpDown, FinalUpDown, FinalNoSplit };

#if defined(__CCE_AICORE__)
AICORE
#endif
constexpr int c2vValidCols(int index) { return (index % 3 + 2) * 64; }

template <uint32_t Period, bool LocalSlot = false>
void launch(void* input, void* identity, void* output, void* ticks, int firstCount, int secondCount, void* stream);
void launchWideC2V(void* input, void* identity, void* output, void* stream);
template <C2VMode Mode>
void launchOrdinaryC2V(void* input, void* identity, void* output, void* stream);
} // namespace tpipe_period_test

#endif
