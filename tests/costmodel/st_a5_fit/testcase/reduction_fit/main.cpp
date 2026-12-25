/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <gtest/gtest.h>

#include <pto/costmodel/lightweight_costmodel.hpp>

#include "a5_cost_check.hpp"

namespace {

using namespace ::pto::mocker::lightweight;

void ExpectCycleNear(const char* name, const CostModelInput& input, double profilingCycles)
{
    constexpr double kRequiredPrecision = 0.90;
    pto::test::ExpectA5CycleNear(name, input, profilingCycles, kRequiredPrecision);
}

TEST(A5ReductionFit, RowSumFp16)
{
    ExpectCycleNear(
        "TROWSUM",
        CostModelInput{
            .op = PtoOpcode::TROWSUM, .dtype = DType::Half, .rows = 128, .cols = 64, .arch = CostModelArch::A5},
        810.5);
    ExpectCycleNear(
        "TROWSUM",
        CostModelInput{
            .op = PtoOpcode::TROWSUM, .dtype = DType::Half, .rows = 12, .cols = 320, .arch = CostModelArch::A5},
        255.0);
}

TEST(A5ReductionFit, RemainingReductionsFp16)
{
    struct ReductionCase {
        PtoOpcode op;
        const char* name;
        int64_t rows;
        int64_t cols;
        double profilingCycles;
    };
    constexpr ReductionCase kCases[] = {
        {PtoOpcode::TROWMAX, "TROWMAX", 7, 1024, 318.0},   {PtoOpcode::TROWMIN, "TROWMIN", 128, 128, 4535.0},
        {PtoOpcode::TROWPROD, "TROWPROD", 33, 128, 907.5}, {PtoOpcode::TCOLSUM, "TCOLSUM", 12, 320, 131.5},
        {PtoOpcode::TCOLMAX, "TCOLMAX", 12, 320, 65.0},    {PtoOpcode::TCOLMIN, "TCOLMIN", 128, 128, 165.0},
        {PtoOpcode::TCOLPROD, "TCOLPROD", 7, 1024, 230.0},
    };
    for (const auto& testCase : kCases) {
        ExpectCycleNear(
            testCase.name,
            CostModelInput{
                .op = testCase.op,
                .dtype = DType::Half,
                .rows = testCase.rows,
                .cols = testCase.cols,
                .arch = CostModelArch::A5},
            testCase.profilingCycles);
    }
}

TEST(A5ReductionFit, RowExtremaOddEvenHardwareProfiles)
{
    // A5 AIV vector cycles per iteration, 4096 iterations at approximately 1650 MHz.
    // The odd-repeat remainder path can cost more than the next even repeat.
    for (const auto op : {PtoOpcode::TROWMAX, PtoOpcode::TROWMIN}) {
        const char* name = op == PtoOpcode::TROWMAX ? "TROWMAX/odd-even" : "TROWMIN/odd-even";
        const double oddCycles = op == PtoOpcode::TROWMAX ? 653.0 : 636.0;
        const double evenCycles = op == PtoOpcode::TROWMAX ? 637.0 : 636.0;
        CostModelInput input{.op = op, .dtype = DType::Half, .rows = 16, .cols = 384, .arch = CostModelArch::A5};
        ExpectCycleNear(name, input, oddCycles);
        input.cols = 512;
        ExpectCycleNear(name, input, evenCycles);
    }
}

TEST(A5ReductionFit, RowExtremaTailPath)
{
    constexpr CostModelInput kTailInput{
        .op = PtoOpcode::TROWMAX,
        .dtype = DType::Half,
        .rows = 209,
        .cols = 208,
        .arch = CostModelArch::A5,
        .valid_rows = 209,
        .valid_cols = 208,
    };
    ExpectCycleNear("TROWMAX", kTailInput, 8829.0);
    auto minInput = kTailInput;
    minInput.op = PtoOpcode::TROWMIN;
    ExpectCycleNear("TROWMIN", minInput, 8618.0);
}

TEST(A5ReductionFit, RowExtremaWideRowAndDualAccumHardwareProfiles)
{
    struct RowCase {
        PtoOpcode op;
        int64_t rows;
        int64_t cols;
        double profilingCycles;
    };
    constexpr RowCase kCases[] = {
        {PtoOpcode::TROWMAX, 1, 1024, 84.0},    {PtoOpcode::TROWMAX, 1, 2048, 92.0},
        {PtoOpcode::TROWMAX, 1, 4096, 134.0},   {PtoOpcode::TROWMAX, 1, 8192, 236.0},
        {PtoOpcode::TROWMAX, 1, 16384, 442.5},  {PtoOpcode::TROWMAX, 1, 32768, 855.5},
        {PtoOpcode::TROWMAX, 1, 43648, 1136.0}, {PtoOpcode::TROWMIN, 1, 43648, 1136.0},
        {PtoOpcode::TROWMAX, 16, 256, 637.0},   {PtoOpcode::TROWMAX, 16, 1024, 669.0},
        {PtoOpcode::TROWMAX, 16, 1536, 733.0},  {PtoOpcode::TROWMAX, 16, 2048, 804.0},
        {PtoOpcode::TROWMAX, 64, 256, 2413.0},  {PtoOpcode::TROWMAX, 64, 384, 2477.0},
    };
    constexpr double kRequiredPrecision = 0.95;
    for (const auto& testCase : kCases) {
        const CostModelInput input{
            .op = testCase.op,
            .dtype = DType::Half,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .valid_rows = testCase.rows,
            .valid_cols = testCase.cols,
        };
        pto::test::ExpectA5CycleNear("TROWMAX/MIN/dual-accum", input, testCase.profilingCycles, kRequiredPrecision);
    }
}

TEST(A5ReductionFit, ColProdRowsAndRepeats)
{
    struct ColProdCase {
        int64_t rows;
        int64_t cols;
        double profilingCycles;
    };
    constexpr ColProdCase kColProdCases[] = {
        {1, 16, 48.0},    {1, 208, 56.0},   {16, 16, 104.0},    {209, 16, 876.0},   {16, 128, 123.0},
        {64, 128, 448.0}, {16, 256, 170.0}, {128, 288, 2178.0}, {295, 288, 5518.0}, {2728, 16, 10952.0},
    };
    constexpr double kRequiredPrecision = 0.95;
    for (const auto& testCase : kColProdCases) {
        const CostModelInput input{
            .op = PtoOpcode::TCOLPROD,
            .dtype = DType::Half,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .valid_rows = testCase.rows,
            .valid_cols = testCase.cols,
        };
        pto::test::ExpectA5CycleNear("TCOLPROD/grid", input, testCase.profilingCycles, kRequiredPrecision);
    }
}

TEST(A5ReductionFit, ColSumRowsAndRepeats)
{
    struct ColSumCase {
        int64_t rows;
        int64_t cols;
        double profilingCycles;
    };
    constexpr ColSumCase kCases[] = {
        {1, 16, 48.0},    {1, 64, 48.0},    {1, 128, 51.5},     {1, 208, 61.5},     {1, 512, 80.0},
        {1, 1024, 116.5}, {2, 64, 48.0},    {2, 256, 66.0},     {4, 64, 49.0},      {4, 256, 75.0},
        {8, 64, 57.0},    {8, 256, 94.0},   {12, 64, 65.0},     {12, 256, 115.5},   {12, 320, 131.5},
        {16, 64, 73.0},   {16, 256, 137.5}, {128, 288, 1166.0}, {295, 288, 2836.0}, {2728, 16, 5497.0},
    };
    constexpr double kRequiredPrecision = 0.95;
    for (const auto& testCase : kCases) {
        const CostModelInput input{
            .op = PtoOpcode::TCOLSUM,
            .dtype = DType::Half,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .valid_rows = testCase.rows,
            .valid_cols = testCase.cols,
        };
        pto::test::ExpectA5CycleNear("TCOLSUM/grid", input, testCase.profilingCycles, kRequiredPrecision);
    }
}

TEST(A5ReductionFit, IndexReductionHardwareProfiles)
{
    struct IndexReductionCase {
        PtoOpcode op;
        const char* name;
        DType dtype;
        int64_t rows;
        int64_t cols;
        double profilingCycles;
    };
    constexpr IndexReductionCase kCases[] = {
        {PtoOpcode::TROWARGMAX, "TROWARGMAX", DType::Half, 8, 256, 237.5},
        {PtoOpcode::TROWARGMIN, "TROWARGMIN", DType::Half, 16, 128, 306.5},
        {PtoOpcode::TROWARGMAX, "TROWARGMAX", DType::Half, 64, 64, 992.0},
        {PtoOpcode::TROWARGMAX, "TROWARGMAX", DType::Half, 1, 512, 139.0},
        {PtoOpcode::TROWARGMAX, "TROWARGMAX", DType::Float, 16, 64, 280.0},
        {PtoOpcode::TROWARGMAX, "TROWARGMAX", DType::Float, 32, 32, 487.0},
        {PtoOpcode::TROWARGMAX, "TROWARGMAX", DType::Float, 64, 64, 906.0},
        {PtoOpcode::TROWARGMAX, "TROWARGMAX", DType::Float, 16, 256, 544.0},
        {PtoOpcode::TROWARGMIN, "TROWARGMIN", DType::Float, 128, 64, 1734.0},
        {PtoOpcode::TCOLARGMAX, "TCOLARGMAX", DType::Half, 8, 256, 96.0},
        {PtoOpcode::TCOLARGMIN, "TCOLARGMIN", DType::Half, 16, 128, 122.0},
    };
    constexpr double kRequiredPrecision = 0.90;
    for (const auto& testCase : kCases) {
        CostModelInput input{
            .op = testCase.op,
            .dtype = testCase.dtype,
            .rows = testCase.rows,
            .cols = testCase.cols,
            .arch = CostModelArch::A5,
            .valid_rows = testCase.rows,
            .valid_cols = testCase.cols,
        };
        pto::test::ExpectA5CycleNear(testCase.name, input, testCase.profilingCycles, kRequiredPrecision);
    }
}

} // namespace
