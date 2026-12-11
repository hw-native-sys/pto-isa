/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "host/tiling/tiling_builder.hpp"

struct RankHostInputs {
    std::vector<uint8_t> x;
    std::vector<uint8_t> weight1;
    std::vector<uint8_t> weight2;
    std::vector<int32_t> expertIdx;
    std::vector<uint8_t> weightScale1;
    std::vector<uint8_t> weightScale2;
    std::vector<uint8_t> probs;
    std::vector<uint16_t> expectedOut;
};

struct AccuracyReport {
    bool pass = false;
    size_t mismatch_count = 0;
    size_t err_threshold = 0;
    size_t nan_or_inf_count = 0;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
};

CaseConfig LoadCaseConfig(const std::string& case_json_path);
RankHostInputs LoadRankHostInputs(const std::string& caseDir, int rank, const CaseConfig& cfg);
void WriteBinaryFile(const std::string& path, const void* data, size_t bytes);
AccuracyReport CompareBf16(
    const std::vector<uint16_t>& expected, const std::vector<uint16_t>& actual, double atol, double rtol);
