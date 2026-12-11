/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "host/data_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "securec.h"

namespace {

std::string GetJsonScalar(const std::string& text, const std::string& key)
{
    const std::string token = "\"" + key + "\":";
    const size_t pos = text.find(token);
    if (pos == std::string::npos) {
        throw std::runtime_error("missing key: " + key);
    }
    size_t begin = pos + token.size();
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    if (begin >= text.size()) {
        throw std::runtime_error("invalid value for key: " + key);
    }
    if (text[begin] == '"') {
        const size_t end = text.find('"', begin + 1);
        if (end == std::string::npos) {
            throw std::runtime_error("unterminated string for key: " + key);
        }
        return text.substr(begin + 1, end - begin - 1);
    }
    const size_t end = text.find_first_of(",}\n", begin);
    return text.substr(begin, end - begin);
}

bool TryGetJsonScalar(const std::string& text, const std::string& key, std::string& value)
{
    if (text.find("\"" + key + "\":") == std::string::npos) {
        return false;
    }
    value = GetJsonScalar(text, key);
    return true;
}

uint32_t ParseJsonUInt(const std::string& text, const std::string& key)
{
    std::string value = GetJsonScalar(text, key);
    const size_t end = value.find_last_not_of(" \t\n\r\v\f");
    if (end == std::string::npos) {
        throw std::runtime_error("empty integer for key: " + key);
    }
    value.resize(end + 1U);
    if (value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::runtime_error("invalid unsigned integer for key: " + key);
    }
    const unsigned long long number = std::stoull(value);
    if (number > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("integer exceeds uint32 for key: " + key);
    }
    return static_cast<uint32_t>(number);
}

double ParseJsonDouble(const std::string& text, const std::string& key, double default_value)
{
    std::string value;
    if (!TryGetJsonScalar(text, key, value)) {
        return default_value;
    }
    size_t parsed = 0U;
    const double number = std::stod(value, &parsed);
    if (value.find_first_not_of(" \t\n\r\v\f", parsed) != std::string::npos || !std::isfinite(number) || number < 0.0) {
        throw std::runtime_error("invalid non-negative finite number for key: " + key);
    }
    return number;
}

float Bf16ToFloat(uint16_t value)
{
    const uint32_t bits = static_cast<uint32_t>(value) << 16U;
    float result = 0.0f;
    if (memcpy_s(&result, sizeof(result), &bits, sizeof(bits)) != EOK) {
        throw std::runtime_error("failed to convert BF16 to float");
    }
    return result;
}

void RequireExactBytes(const char* name, size_t observed, uint64_t expected)
{
    if (expected > SIZE_MAX || observed != static_cast<size_t>(expected)) {
        throw std::runtime_error(
            std::string(name) + " byte size mismatch: observed=" + std::to_string(observed) +
            " expected=" + std::to_string(expected));
    }
}

void ValidateRankHostInputSizes(const CaseConfig& cfg, const RankHostInputs& inputs)
{
    const uint64_t x = CheckedHostMul(cfg.m, cfg.k, "x");
    const uint64_t routes = CheckedHostMul(cfg.m, cfg.topk, "route metadata");
    const uint64_t weight1 = CheckedHostMul(CheckedHostMul(cfg.expert_per_rank, cfg.n, "weight1"), cfg.k, "weight1");
    const uint64_t weight2 =
        CheckedHostMul(CheckedHostMul(cfg.expert_per_rank, cfg.k, "weight2"), cfg.n / 2U, "weight2");
    const uint64_t divisor = cfg.weight_bits == 4U ? 2U : 1U;
    RequireExactBytes("x", inputs.x.size(), CheckedHostMul(x, sizeof(uint16_t), "x"));
    RequireExactBytes("weight1", inputs.weight1.size(), weight1 / divisor);
    RequireExactBytes("weight2", inputs.weight2.size(), weight2 / divisor);
    RequireExactBytes(
        "expert_idx", inputs.expertIdx.size() * sizeof(int32_t), CheckedHostMul(routes, sizeof(int32_t), "expert_idx"));
    RequireExactBytes("weightScale1 E8M0", inputs.weightScale1.size(), weight1 / kMegaMoeMxGroupSize);
    RequireExactBytes("weightScale2 E8M0", inputs.weightScale2.size(), weight2 / kMegaMoeMxGroupSize);
    RequireExactBytes("probs", inputs.probs.size(), CheckedHostMul(routes, sizeof(float), "probs"));
    if (inputs.expectedOut.size() != x)
        throw std::runtime_error("expected_out BF16 element count mismatch");
}

template <typename T = uint8_t>
std::vector<T> ReadBinaryFile(const std::string& path)
{
    // Checked before opening: directories open fine but report a bogus size, and
    // opening a FIFO would block until a writer appears.
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec))
        throw std::runtime_error("not a regular file: " + path);
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("failed to open: " + path);
    }
    const std::streamoff bytes = file.tellg();
    if (!file || bytes < 0) {
        throw std::runtime_error("failed to get size of: " + path);
    }
    if (static_cast<uint64_t>(bytes) % sizeof(T) != 0U) {
        throw std::runtime_error("misaligned file size: " + path);
    }
    file.seekg(0, std::ios::beg);
    std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    if (file.gcount() != static_cast<std::streamsize>(bytes)) {
        throw std::runtime_error("short read: " + path);
    }
    return data;
}

} // namespace

void WriteBinaryFile(const std::string& path, const void* data, size_t bytes)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw std::runtime_error("failed to open for write: " + path);
    }
    file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    // Buffered writes only surface disk errors once the stream is flushed.
    file.close();
    if (!file) {
        throw std::runtime_error("failed to write: " + path);
    }
}

CaseConfig LoadCaseConfig(const std::string& case_json_path)
{
    const std::vector<uint8_t> raw = ReadBinaryFile(case_json_path);
    const std::string text(raw.begin(), raw.end());
    CaseConfig cfg;
    constexpr uint32_t kMxDataCacheVersion = 5U;
    if (ParseJsonUInt(text, "data_cache_version") != kMxDataCacheVersion) {
        throw std::runtime_error("case data cache version does not match the MX contract");
    }
    std::string dataType;
    if (TryGetJsonScalar(text, "data_type", dataType)) {
        if (dataType == "bf16_e4m3_e2m1_zn32_e8m0") {
            cfg.weight_bits = 4U;
        } else if (dataType != "bf16_e4m3_e8m0") {
            throw std::runtime_error("unsupported case data_type: " + dataType);
        }
    }
    cfg.m = ParseJsonUInt(text, "m");
    cfg.k = ParseJsonUInt(text, "k");
    cfg.n = ParseJsonUInt(text, "n");
    cfg.topk = ParseJsonUInt(text, "topk");
    cfg.expert_per_rank = ParseJsonUInt(text, "expert_per_rank");
    cfg.world_size = ParseJsonUInt(text, "world_size");
    cfg.max_output_size = ParseJsonUInt(text, "max_output_size");
    cfg.compare_atol = ParseJsonDouble(text, "compare_atol", 1e-3);
    cfg.compare_rtol = ParseJsonDouble(text, "compare_rtol", 1e-3);
    if (cfg.expert_per_rank != 4U && cfg.expert_per_rank != 8U && cfg.expert_per_rank != 16U &&
        cfg.expert_per_rank != 32U && !(cfg.weight_bits == 4U && cfg.expert_per_rank == 48U)) {
        throw std::runtime_error("expert_per_rank must be 4, 8, 16, 32, or 48 for A8W4");
    }
    return cfg;
}

RankHostInputs LoadRankHostInputs(const std::string& caseDir, int rank, const CaseConfig& cfg)
{
    const std::string prefix = caseDir + "/rank" + std::to_string(rank) + "_";
    RankHostInputs inputs;
    inputs.x = ReadBinaryFile(prefix + "x.bin");
    inputs.weight1 = ReadBinaryFile(prefix + "weight1.bin");
    inputs.weight2 = ReadBinaryFile(prefix + "weight2.bin");
    inputs.expertIdx = ReadBinaryFile<int32_t>(prefix + "expert_idx.bin");
    inputs.weightScale1 = ReadBinaryFile(prefix + "scale1.bin");
    inputs.weightScale2 = ReadBinaryFile(prefix + "scale2.bin");
    inputs.probs = ReadBinaryFile(prefix + "probs.bin");
    inputs.expectedOut = ReadBinaryFile<uint16_t>(prefix + "expected_out.bin");
    ValidateRankHostInputSizes(cfg, inputs);
    return inputs;
}

AccuracyReport CompareBf16(
    const std::vector<uint16_t>& expected, const std::vector<uint16_t>& actual, double atol, double rtol)
{
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0.0 || rtol < 0.0) {
        throw std::invalid_argument("accuracy tolerances must be finite and non-negative");
    }
    AccuracyReport report;
    if (expected.size() != actual.size()) {
        report.mismatch_count = 1;
        return report;
    }
    report.err_threshold =
        rtol >= 1.0 ? expected.size() : static_cast<size_t>(static_cast<double>(expected.size()) * rtol);

    for (size_t i = 0; i < expected.size(); ++i) {
        const float expected_value = Bf16ToFloat(expected[i]);
        const float actual_value = Bf16ToFloat(actual[i]);
        if (!std::isfinite(actual_value) || !std::isfinite(expected_value)) {
            ++report.nan_or_inf_count;
            ++report.mismatch_count;
            continue;
        }
        const double expectedAbs = std::fabs(static_cast<double>(expected_value));
        const double abs_err = std::fabs(static_cast<double>(actual_value) - expected_value);
        if (abs_err > atol + rtol * expectedAbs) {
            ++report.mismatch_count;
        }
        report.max_abs_err = std::max(report.max_abs_err, abs_err);
        report.max_rel_err = std::max(report.max_rel_err, abs_err / std::max(expectedAbs, 1e-7));
    }

    report.pass = (report.mismatch_count <= report.err_threshold) && (report.nan_or_inf_count == 0);
    return report;
}
