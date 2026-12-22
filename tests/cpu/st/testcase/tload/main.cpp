/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include <pto/pto-inst.hpp>
#include <pto/cpu/NPUMemoryModel.hpp>
#include "test_common.h"
#include <gtest/gtest.h>
#include <filesystem>
#include <cstring>

using namespace std;
using namespace PtoTestCommon;

template <int32_t testKey>
void launchTLOAD(uint8_t* out, uint8_t* src, uint64_t* gLog, void* stream);

template <int32_t testKey>
int get_input_golden(uint8_t* input, uint8_t* golden);

class TLOADTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

template <bool RowMajor>
void CheckTLoadDoesNotWriteStdout()
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A2A3);
    using Shape = pto::Shape<1, 1, 1, 8, 32>;
    using Stride = pto::Stride<256, 256, 256, RowMajor ? 32 : 1, RowMajor ? 1 : 8>;
    using Global = pto::GlobalTensor<float, Shape, Stride, RowMajor ? pto::Layout::ND : pto::Layout::DN>;
    using Tile =
        pto::Tile<pto::TileType::Vec, float, 8, 32, RowMajor ? pto::BLayout::RowMajor : pto::BLayout::ColMajor, 8, 32>;
    std::vector<float> input(256);
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 32; ++col) {
            input[RowMajor ? row * 32 + col : col * 8 + row] = row * 32 + col;
        }
    }
    Global src(input.data());
    Tile dst;
    pto::TASSIGN(dst, 0);
    testing::internal::CaptureStdout();
    pto::TLOAD(dst, src);
    const std::string output = testing::internal::GetCapturedStdout();
    EXPECT_TRUE(output.empty()) << output;
    for (int row = 0; row < 8; ++row) {
        for (int col = 0; col < 32; ++col) {
            EXPECT_FLOAT_EQ(dst.GetElement(row, col), row * 32 + col);
        }
    }
}

TEST_F(TLOADTest, NdLoadDoesNotWriteStdout) { CheckTLoadDoesNotWriteStdout<true>(); }

TEST_F(TLOADTest, DnLoadDoesNotWriteStdout) { CheckTLoadDoesNotWriteStdout<false>(); }

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    std::string fullPath = "../" + suiteName + "." + caseName;
    return fullPath;
}

#define LOGSIZE 128
#define PRINTLOG 4
#define MAXBLOCK 64

template <int32_t testKey, typename T, int32_t kBlock>
void tload_test()
{
    pto::NPU_MEMORY_INIT();
    pto::NPU_MEMORY_CLEAR();

    uint32_t M = 1024;
    uint32_t N = 1024;

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    int in_byteSize = M * N * sizeof(float);
    int out_byteSize = M * N * sizeof(float);

    void *dstHost, *srcHost, *goldHost;
    void *dstDevice, *srcDevice;
    void* logDevice;

    aclrtMallocHost((void**)(&srcHost), in_byteSize);
    aclrtMallocHost((void**)(&dstHost), out_byteSize);
    aclrtMallocHost((void**)(&goldHost), out_byteSize);

    aclrtMalloc((void**)&dstDevice, in_byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, out_byteSize, ACL_MEM_MALLOC_HUGE_FIRST);

    int actual_out_byteSize = 0;
    actual_out_byteSize = get_input_golden<testKey>((uint8_t*)srcHost, (uint8_t*)goldHost);
    std::fill((uint8_t*)dstHost, ((uint8_t*)(dstHost)) + out_byteSize, 0);

    aclrtMemcpy(srcDevice, in_byteSize, srcHost, in_byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dstDevice, out_byteSize, dstHost, out_byteSize, ACL_MEMCPY_HOST_TO_DEVICE);

#ifdef DEBUGLOG
    uint64_t logHost[MAXBLOCK][LOGSIZE];
    std::fill((uint8_t*)logHost, ((uint8_t*)(logHost)) + sizeof(logHost), 0);
    aclrtMalloc((void**)&logDevice, sizeof(logHost), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(logDevice, sizeof(logHost), logHost, sizeof(logHost), ACL_MEMCPY_HOST_TO_DEVICE);
#endif

    launchTLOAD<testKey>((uint8_t*)dstDevice, (uint8_t*)srcDevice, (uint64_t*)logDevice, stream);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, out_byteSize, dstDevice, out_byteSize, ACL_MEMCPY_DEVICE_TO_HOST);
#ifdef DEBUGLOG
    aclrtMemcpy(logHost, sizeof(logHost), logDevice, sizeof(logHost), ACL_MEMCPY_DEVICE_TO_HOST);
#endif

    std::filesystem::create_directories(GetGoldenDir());
    std::ofstream inFile(GetGoldenDir() + "/input.bin", std::ios::binary | std::ios::out);
    std::ofstream outFile(GetGoldenDir() + "/output.bin", std::ios::binary | std::ios::out);
    std::ofstream goldFile(GetGoldenDir() + "/golden.bin", std::ios::binary | std::ios::out);
    inFile.write((const char*)srcHost, actual_out_byteSize);
    outFile.write((const char*)dstHost, actual_out_byteSize);
    goldFile.write((const char*)goldHost, actual_out_byteSize);
    inFile.close();
    outFile.close();
    goldFile.close();

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);
#ifdef DEBUGLOG
    aclrtFree(logDevice);
#endif

    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtFreeHost(goldHost);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    using VecType = std::conditional_t<IsTwinType<T>(), uint8_t, T>;
    int elements = actual_out_byteSize / sizeof(T);
    std::vector<VecType> golden(elements);
    std::vector<VecType> devFinal(elements);
    size_t oFileSize = actual_out_byteSize;
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/golden.bin", oFileSize, golden.data(), oFileSize));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/output.bin", oFileSize, devFinal.data(), oFileSize));

    bool ret = ResultCmp(golden, devFinal, 0);

#ifdef DEBUGLOG
    for (int b = 0; b < kBlock; b++) {
        cout << "Block: " << setw(2) << b << " ";
        for (int l = 0; l < sizeof(logHost[0]) / sizeof(logHost[0][0]) && l < PRINTLOG; l++) {
            cout << hex << setfill('0') << setw(16) << logHost[b][l] << " ";
        }
        cout << dec << endl;
    }
#endif

    EXPECT_TRUE(ret);
}

TEST_F(TLOADTest, case_float_GT_128_128_VT_128_128_BLK1) { tload_test<1, float, 1>(); }

TEST_F(TLOADTest, case_float_GT_2_2_2_256_64_VT_256_64_BLK8) { tload_test<2, float, 8>(); }

TEST_F(TLOADTest, case_float_GT_128_127_VT_128_128_BLK1_PADMAX) { tload_test<3, float, 1>(); }

TEST_F(TLOADTest, case_s16_GT_128_127_VT_128_128_BLK1_PADMAX) { tload_test<4, int16_t, 1>(); }

TEST_F(TLOADTest, case_u8_GT_128_127_VT_128_128_BLK1_PADMIN) { tload_test<5, uint8_t, 1>(); }

TEST_F(TLOADTest, case_float_GT_32_64_128_VT_64_128_BLK32_DYN) { tload_test<6, int16_t, 32>(); }

TEST_F(TLOADTest, case_float_GT_32_64_128_VT_64_128_BLK32_STC) { tload_test<7, int16_t, 32>(); }

TEST_F(TLOADTest, case_float_GT_2_2_2_256_60_VT_256_64_BLK8_PADMAX) { tload_test<8, float, 8>(); }

TEST_F(TLOADTest, case_float_GT_32_64_128_VT_64_128_BLK32_DN) { tload_test<9, float, 32>(); }

TEST_F(TLOADTest, case_float_GT_2_2_2_255_60_VT_256_64_BLK8_DN) { tload_test<10, float, 8>(); }

TEST_F(TLOADTest, case_NZ_float_1_1_1_16_8_1_1_2_16_8) { tload_test<11, float, 1>(); }

TEST_F(TLOADTest, case_NZ_int16_t_2_2_2_16_16_5_3_3_16_16) { tload_test<12, int16_t, 1>(); }

TEST_F(TLOADTest, case_NZ_int8_t_1_2_1_16_32_2_4_2_16_32) { tload_test<13, uint8_t, 1>(); }

TEST_F(TLOADTest, case_float4_e2m1x2_GT_128_128_VT_128_128_BLK1) { tload_test<14, float4_e2m1x2_t, 1>(); }

TEST_F(TLOADTest, case_float4_e2m1x2_GT_2_2_2_256_64_VT_256_64_BLK8) { tload_test<15, float4_e2m1x2_t, 8>(); }

TEST_F(TLOADTest, case_float4_e2m1x2_GT_128_127_VT_128_128_BLK1_PADMAX) { tload_test<16, float4_e2m1x2_t, 1>(); }

TEST_F(TLOADTest, case_float4_e1m2x2_GT_128_128_VT_128_128_BLK1) { tload_test<17, float4_e1m2x2_t, 1>(); }

TEST_F(TLOADTest, case_float4_e1m2x2_GT_2_2_2_256_64_VT_256_64_BLK8) { tload_test<18, float4_e1m2x2_t, 8>(); }

TEST_F(TLOADTest, case_float4_e1m2x2_GT_128_127_VT_128_128_BLK1_PADMAX) { tload_test<19, float4_e1m2x2_t, 1>(); }

// HIF4_SCALE_ND stores one hif4_scale element as four raw bytes.
// TLOAD must expand each source element into four uint8_t values
// without changing their representation.
TEST_F(TLOADTest, Hif4ScaleNdExpandsElementsAndRespectsRowStride)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kRows = 16;
    constexpr int kScaleCols = 3;
    constexpr int kBytesPerScale = 4;
    constexpr int kRowStride = 5;
    constexpr int kValidCols = kScaleCols * kBytesPerScale;
    constexpr int kTileCols = 32;

    using SrcShape = pto::Shape<1, 1, 1, kRows, kScaleCols>;
    using SrcStride = pto::Stride<kRows * kRowStride, kRows * kRowStride, kRows * kRowStride, kRowStride, 1>;
    using SrcGlobal = pto::GlobalTensor<pto::hif4_scale, SrcShape, SrcStride, pto::Layout::HIF4_SCALE_ND>;
    using DstTile = pto::Tile<
        pto::TileType::Mat, uint8_t, kRows, kTileCols, pto::BLayout::RowMajor, kRows, kValidCols,
        pto::SLayout::RowMajor, 32>;

    static_assert(sizeof(pto::hif4_scale) == kBytesPerScale);

    // Keep source storage initialized with a recognizable byte pattern.
    std::vector<pto::hif4_scale> src(kRows * kRowStride);

    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kScaleCols; ++col) {
            const uint8_t rawBytes[kBytesPerScale] = {
                static_cast<uint8_t>(row + 1), static_cast<uint8_t>(col + 17), static_cast<uint8_t>(row * 3 + col + 31),
                static_cast<uint8_t>(row * 7 + col + 63)};

            std::memcpy(&src[row * kRowStride + col], rawBytes, kBytesPerScale);
        }
    }

    SrcGlobal srcGlobal(
        src.data(), SrcShape(), SrcStride(kRows * kRowStride, kRows * kRowStride, kRows * kRowStride, kRowStride, 1));
    DstTile dst;
    pto::TASSIGN(dst, 4096);
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < kRows; ++row) {
        for (int scaleCol = 0; scaleCol < kScaleCols; ++scaleCol) {
            const auto* expectedBytes = reinterpret_cast<const uint8_t*>(&src[row * kRowStride + scaleCol]);
            for (int byte = 0; byte < kBytesPerScale; ++byte) {
                const int dstCol = scaleCol * kBytesPerScale + byte;
                EXPECT_EQ(dst.GetElement(row, dstCol), expectedBytes[byte])
                    << "row=" << row << " scaleCol=" << scaleCol << " byte=" << byte;
            }
        }
    }
}

TEST_F(TLOADTest, Hif4ScaleNdLoadsOnlyValidColumns)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kRows = 16;
    constexpr int kScaleCols = 3;
    constexpr int kBytesPerScale = 4;
    constexpr int kRowStride = 5;
    constexpr int kTileCols = 32;
    constexpr int kValidCols = kBytesPerScale;
    constexpr uint8_t kSentinel = 0xEE;

    using SrcShape = pto::Shape<1, 1, 1, kRows, kScaleCols>;
    using SrcStride = pto::Stride<kRows * kRowStride, kRows * kRowStride, kRows * kRowStride, kRowStride, 1>;
    using SrcGlobal = pto::GlobalTensor<pto::hif4_scale, SrcShape, SrcStride, pto::Layout::HIF4_SCALE_ND>;
    using DstTile = pto::Tile<
        pto::TileType::Mat, uint8_t, kRows, kTileCols, pto::BLayout::RowMajor, kRows, kValidCols,
        pto::SLayout::RowMajor, 32>;

    std::vector<pto::hif4_scale> src(kRows * kRowStride);

    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kScaleCols; ++col) {
            const uint8_t rawBytes[kBytesPerScale] = {
                static_cast<uint8_t>(row + 1), static_cast<uint8_t>(col + 17), static_cast<uint8_t>(row * 3 + col + 31),
                static_cast<uint8_t>(row * 7 + col + 63)};

            std::memcpy(&src[row * kRowStride + col], rawBytes, kBytesPerScale);
        }
    }

    SrcGlobal srcGlobal(
        src.data(), SrcShape(), SrcStride(kRows * kRowStride, kRows * kRowStride, kRows * kRowStride, kRowStride, 1));
    DstTile dst;
    pto::TASSIGN(dst, 4096);

    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kTileCols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    pto::TLOAD(dst, srcGlobal);
    for (int row = 0; row < kRows; ++row) {
        const auto* expectedBytes = reinterpret_cast<const uint8_t*>(&src[row * kRowStride]);

        // Only the first hif4_scale element (four bytes) must be loaded.
        for (int byte = 0; byte < kValidCols; ++byte) {
            EXPECT_EQ(dst.GetElement(row, byte), expectedBytes[byte]) << "row=" << row << " byte=" << byte;
        }

        // Everything outside the valid column range must remain unchanged.
        for (int col = kValidCols; col < kTileCols; ++col) {
            EXPECT_EQ(dst.GetElement(row, col), kSentinel) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, MatNzRowViewsPreservePreviouslyLoadedRows)
{
    pto::NPU_MEMORY_INIT();
    pto::NPU_MEMORY_CLEAR();

    constexpr int kRows = 128;
    constexpr int kCols = 512;
    constexpr int kL1Offset = 32 * 1024;
    constexpr int kRowOffsetBytes = 32;

    using ParentTile = pto::Tile<
        pto::TileType::Mat, int16_t, kRows, kCols, pto::BLayout::ColMajor, kRows, kCols, pto::SLayout::RowMajor, 512>;
    using RowView = pto::Tile<
        pto::TileType::Mat, int16_t, kRows, kCols, pto::BLayout::ColMajor, 1, kCols, pto::SLayout::RowMajor, 512>;
    using SrcGlobal =
        pto::GlobalTensor<int16_t, pto::Shape<1, 1, 1, 1, kCols>, pto::Stride<kCols, kCols, kCols, kCols, 1>>;

    ParentTile parentTile;
    pto::TASSIGN(parentTile, kL1Offset);

    std::vector<int16_t> src(kCols);
    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            src[col] = static_cast<int16_t>((row * 17 + col) % 30000 + 1);
        }

        RowView rowView;
        pto::TASSIGN(rowView, kL1Offset + row * kRowOffsetBytes);
        SrcGlobal srcGlobal(src.data());
        pto::TLOAD(rowView, srcGlobal);
    }

    for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < kCols; ++col) {
            const int16_t expected = static_cast<int16_t>((row * 17 + col) % 30000 + 1);
            EXPECT_EQ(parentTile.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, VecNdPreservesFullBlockGapsAndInactiveRows)
{
    pto::NPU_MEMORY_INIT();
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kValidRows = 2;
    constexpr int kValidCols = 17;
    using VecTile = pto::Tile<
        pto::TileType::Vec, int16_t, 4, 48, pto::BLayout::RowMajor, kValidRows, kValidCols, pto::SLayout::NoneBox, 512,
        pto::PadValue::Max>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, 1, kValidRows, kValidCols>,
        pto::Stride<kValidRows * kValidCols, kValidRows * kValidCols, kValidRows * kValidCols, kValidCols, 1>>;

    VecTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kValidRows * kValidCols);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data());
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            int16_t expected = kSentinel;
            if (row < kValidRows && col < kValidCols) {
                expected = src[row * kValidCols + col];
            } else if (row < kValidRows && col < 32) {
                expected = std::numeric_limits<int16_t>::max();
            }
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, VecNullPadPreservesOutsideTransferRegion)
{
    pto::NPU_MEMORY_INIT();
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kValidCols = 17;
    using VecTile = pto::Tile<
        pto::TileType::Vec, int16_t, 2, 32, pto::BLayout::RowMajor, 1, kValidCols, pto::SLayout::NoneBox, 512,
        pto::PadValue::Null>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, 1, 1, kValidCols>, pto::Stride<kValidCols, kValidCols, kValidCols, kValidCols, 1>>;

    VecTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kValidCols);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data());
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            const int16_t expected = row == 0 && col < kValidCols ? src[col] : kSentinel;
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, VecDnPreservesFullBlockGapsAndInactiveCols)
{
    pto::NPU_MEMORY_INIT();
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kValidRows = 17;
    constexpr int kValidCols = 2;
    using VecTile = pto::Tile<
        pto::TileType::Vec, int16_t, 48, 4, pto::BLayout::ColMajor, kValidRows, kValidCols, pto::SLayout::NoneBox, 512,
        pto::PadValue::Min>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, 1, kValidRows, kValidCols>,
        pto::Stride<kValidRows * kValidCols, kValidRows * kValidCols, kValidRows * kValidCols, 1, kValidRows>,
        pto::Layout::DN>;

    VecTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kValidRows * kValidCols);
    for (int col = 0; col < kValidCols; ++col) {
        for (int row = 0; row < kValidRows; ++row) {
            src[col * kValidRows + row] = static_cast<int16_t>(col * 100 + row + 1);
        }
    }
    SrcGlobal srcGlobal(src.data());
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            int16_t expected = kSentinel;
            if (row < kValidRows && col < kValidCols) {
                expected = src[col * kValidRows + row];
            } else if (row < 32 && col < kValidCols) {
                expected = std::numeric_limits<int16_t>::min();
            }
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, VecNzPreservesOutsideTransferRegion)
{
    pto::NPU_MEMORY_INIT();
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kValidRows = 16;
    constexpr int kValidCols = 16;
    using VecTile = pto::Tile<
        pto::TileType::Vec, int16_t, 32, 32, pto::BLayout::ColMajor, kValidRows, kValidCols, pto::SLayout::RowMajor,
        512, pto::PadValue::Max>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, 1, kValidRows, kValidCols>,
        pto::Stride<kValidRows * kValidCols, kValidRows * kValidCols, kValidRows * kValidCols, kValidCols, 1>,
        pto::Layout::NZ>;

    VecTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kValidRows * kValidCols);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data());
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < VecTile::Rows; ++row) {
        for (int col = 0; col < VecTile::Cols; ++col) {
            const int16_t expected = row < kValidRows && col < kValidCols ? src[row * kValidCols + col] : kSentinel;
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, A2A3MatNdPreservesOutsideAlignedTransferRegion)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A2A3);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kValidRows = 2;
    constexpr int kValidCols = 16;
    using MatTile = pto::Tile<
        pto::TileType::Mat, int16_t, 4, 48, pto::BLayout::RowMajor, kValidRows, kValidCols, pto::SLayout::NoneBox, 512,
        pto::PadValue::Max>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, 1, kValidRows, kValidCols>,
        pto::Stride<kValidRows * kValidCols, kValidRows * kValidCols, kValidRows * kValidCols, kValidCols, 1>>;

    MatTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kValidRows * kValidCols);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data());
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            const int16_t expected = row < kValidRows && col < kValidCols ? src[row * kValidCols + col] : kSentinel;
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, A2A3MatNdToNzZeroPadsOnlyFinalC0Tail)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A2A3);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kValidRows = 2;
    constexpr int kValidCols = 17;
    using MatTile = pto::Tile<
        pto::TileType::Mat, int16_t, 16, 48, pto::BLayout::ColMajor, kValidRows, kValidCols, pto::SLayout::RowMajor,
        512, pto::PadValue::Max>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, 1, kValidRows, kValidCols>,
        pto::Stride<kValidRows * kValidCols, kValidRows * kValidCols, kValidRows * kValidCols, kValidCols, 1>>;

    MatTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kValidRows * kValidCols);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data());
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            int16_t expected = kSentinel;
            if (row < kValidRows && col < kValidCols) {
                expected = src[row * kValidCols + col];
            } else if (row < kValidRows && col < 32) {
                expected = 0;
            }
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

TEST_F(TLOADTest, A5MatNdPadsOnlyFinalPartialBlock)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kValidRows = 2;
    constexpr int kValidCols = 17;
    using MatTile = pto::Tile<
        pto::TileType::Mat, int16_t, 4, 48, pto::BLayout::RowMajor, kValidRows, kValidCols, pto::SLayout::NoneBox, 512,
        pto::PadValue::Max>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, 1, kValidRows, kValidCols>,
        pto::Stride<kValidRows * kValidCols, kValidRows * kValidCols, kValidRows * kValidCols, kValidCols, 1>>;

    MatTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kValidRows * kValidCols);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data());
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            int16_t expected = kSentinel;
            if (row < kValidRows && col < kValidCols) {
                expected = src[row * kValidCols + col];
            } else if (row < kValidRows && col < 32) {
                expected = std::numeric_limits<int16_t>::max();
            }
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

// GM holds an attention-style [B, S, N, G, D] tensor. One [S, G, D] slice of a single head is
// loaded into an NZ Mat tile whose rows are the (s, g) pairs, which is the layout matmul wants.
// GlobalTensor DIM_2 (S) is the nd-matrix count and maps onto the hardware ndNum loop.
TEST_F(TLOADTest, A5MatNdToNzMultiNdStacksRows)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kS = 8;  // nd matrix count -> ndNum
    constexpr int kG = 2;  // rows per nd matrix -> nValue
    constexpr int kD = 16; // row length -> dValue, one full C0 for int16_t
    constexpr int kN = 3;  // heads, only head kHead is loaded
    constexpr int kHead = 1;
    constexpr int kValidRows = kS * kG;
    constexpr int kSStride = kN * kG * kD;

    using MatTile = pto::Tile<
        pto::TileType::Mat, int16_t, kValidRows, kD, pto::BLayout::ColMajor, kValidRows, kD, pto::SLayout::RowMajor,
        512>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, kS, kG, kD>, pto::Stride<kS * kSStride, kS * kSStride, kSStride, kD, 1>,
        pto::Layout::ND>;

    MatTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kS * kSStride);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data() + kHead * kG * kD);
    pto::TLOAD(dst, srcGlobal);

    for (int s = 0; s < kS; ++s) {
        for (int g = 0; g < kG; ++g) {
            for (int d = 0; d < kD; ++d) {
                const int16_t expected = src[s * kSStride + kHead * kG * kD + g * kD + d];
                EXPECT_EQ(dst.GetElement(s * kG + g, d), expected) << "s=" << s << " g=" << g << " d=" << d;
            }
        }
    }
}

// Same multi-ND load with a row length that is not a whole C0. Only the final partial C0 block of
// the valid rows is zero filled; rows and full blocks outside the valid area stay untouched.
TEST_F(TLOADTest, A5MatNdToNzMultiNdZeroPadsFinalC0Tail)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kS = 4;
    constexpr int kG = 2;
    constexpr int kD = 20;
    constexpr int kN = 3;
    constexpr int kHead = 2;
    constexpr int kValidRows = kS * kG;
    constexpr int kSStride = kN * kG * kD;
    constexpr int kTileCols = 48;

    using MatTile = pto::Tile<
        pto::TileType::Mat, int16_t, 16, kTileCols, pto::BLayout::ColMajor, kValidRows, kD, pto::SLayout::RowMajor, 512,
        pto::PadValue::Max>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, kS, kG, kD>, pto::Stride<kS * kSStride, kS * kSStride, kSStride, kD, 1>,
        pto::Layout::ND>;

    MatTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kS * kSStride);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data() + kHead * kG * kD);
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            int16_t expected = kSentinel;
            if (row < kValidRows && col < kD) {
                const int s = row / kG;
                const int g = row % kG;
                expected = src[s * kSStride + kHead * kG * kD + g * kD + col];
            } else if (row < kValidRows && col < 32) {
                expected = 0;
            }
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

// Same multi-ND contract on A2/A3, where DIM_2 maps onto the instruction's own ndNum operand
// instead of a config register. The row mapping the simulator must reproduce is identical.
TEST_F(TLOADTest, A2A3MatNdToNzMultiNdStacksRows)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A2A3);
    pto::NPU_MEMORY_CLEAR();

    constexpr int kSentinel = 1234;
    constexpr int kS = 8;
    constexpr int kG = 3;
    constexpr int kD = 20; // not a whole C0 for int16_t, so the C0 tail must be zero filled
    constexpr int kN = 2;
    constexpr int kHead = 1;
    constexpr int kValidRows = kS * kG;
    constexpr int kSStride = kN * kG * kD;
    constexpr int kTileCols = 48;

    using MatTile = pto::Tile<
        pto::TileType::Mat, int16_t, 32, kTileCols, pto::BLayout::ColMajor, kValidRows, kD, pto::SLayout::RowMajor, 512,
        pto::PadValue::Max>;
    using SrcGlobal = pto::GlobalTensor<
        int16_t, pto::Shape<1, 1, kS, kG, kD>, pto::Stride<kS * kSStride, kS * kSStride, kSStride, kD, 1>,
        pto::Layout::ND>;

    MatTile dst;
    pto::TASSIGN(dst, 4096);
    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            dst.SetElement(row, col, kSentinel);
        }
    }

    std::vector<int16_t> src(kS * kSStride);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<int16_t>(i + 1);
    }
    SrcGlobal srcGlobal(src.data() + kHead * kG * kD);
    pto::TLOAD(dst, srcGlobal);

    for (int row = 0; row < MatTile::Rows; ++row) {
        for (int col = 0; col < MatTile::Cols; ++col) {
            int16_t expected = kSentinel;
            if (row < kValidRows && col < kD) {
                const int s = row / kG;
                const int g = row % kG;
                expected = src[s * kSStride + kHead * kG * kD + g * kD + col];
            } else if (row < kValidRows && col < 32) {
                expected = 0;
            }
            EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
        }
    }
}

// Row and matrix strides both include gaps; the source can be taller than the destination tile.
template <typename T, bool DynamicShape>
void CheckA5MultiNdPartialRows()
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();
    constexpr int kC0 = 32 / sizeof(T);
    constexpr int kRows = 32;
    constexpr int kCols = 3 * kC0;
    constexpr int kD = kC0 + 3;
    constexpr int kRowStride = 2 * kC0;
    constexpr int kMatrixStride = 9 * kRowStride;
    using SrcShape = pto::Shape<1, 1, DynamicShape ? -1 : 16, DynamicShape ? -1 : 3, kD>;
    using SrcGlobal = pto::GlobalTensor<
        T, SrcShape, pto::Stride<16 * kMatrixStride, 16 * kMatrixStride, kMatrixStride, kRowStride, 1>,
        pto::Layout::ND>;
    using MatTile =
        pto::Tile<pto::TileType::Mat, T, kRows, kCols, pto::BLayout::ColMajor, -1, kD, pto::SLayout::RowMajor, 512>;
    std::vector<T> src(16 * kMatrixStride);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<T>(i % 97 + 1);
    }
    SrcGlobal srcGlobal(src.data(), SrcShape(1, 1, 16, 3, kD));
    for (int validRows : {1, 2, 3, 4, 8, 15, 16, 31, 32}) {
        SCOPED_TRACE(validRows);
        MatTile dst(validRows);
        pto::TASSIGN(dst, 4096);
        for (int row = 0; row < kRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                dst.SetElement(row, col, static_cast<T>(-7));
            }
        }
        pto::TLOAD(dst, srcGlobal);
        for (int row = 0; row < kRows; ++row) {
            for (int col = 0; col < kCols; ++col) {
                T expected = static_cast<T>(-7);
                if (row < validRows && col < kD) {
                    expected = src[(row / 3) * kMatrixStride + (row % 3) * kRowStride + col];
                } else if (row < validRows && col < 2 * kC0) {
                    expected = static_cast<T>(0);
                }
                EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
            }
        }
    }
}

TEST_F(TLOADTest, A5MatNdToNzMultiNdPartialRowsInt8) { CheckA5MultiNdPartialRows<int8_t, false>(); }

TEST_F(TLOADTest, A5MatNdToNzMultiNdPartialRowsInt16) { CheckA5MultiNdPartialRows<int16_t, false>(); }

TEST_F(TLOADTest, A5MatNdToNzMultiNdPartialRowsFloat) { CheckA5MultiNdPartialRows<float, false>(); }

TEST_F(TLOADTest, A5MatNdToNzMultiNdPartialRowsDynamic) { CheckA5MultiNdPartialRows<int16_t, true>(); }

// DN matrices merge along ZN columns; check both the valid values and untouched storage.
template <typename T, bool DynamicShape>
void CheckA5MultiNdZnPartialCols()
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();
    constexpr int kC0 = 32 / sizeof(T);
    constexpr int kRows = 3 * kC0;
    constexpr int kCols = 32;
    constexpr int kD = kC0 + 3;
    constexpr int kColumnStride = 2 * kC0;
    constexpr int kMatrixStride = 9 * kColumnStride;
    using SrcShape = pto::Shape<1, 1, DynamicShape ? -1 : 16, kD, DynamicShape ? -1 : 3>;
    using SrcStride = pto::Stride<
        16 * kMatrixStride, 16 * kMatrixStride, DynamicShape ? -1 : kMatrixStride, DynamicShape ? -1 : 1,
        DynamicShape ? -1 : kColumnStride>;
    using SrcGlobal = pto::GlobalTensor<T, SrcShape, SrcStride, pto::Layout::DN>;
    using MatTile =
        pto::Tile<pto::TileType::Mat, T, kRows, kCols, pto::BLayout::RowMajor, -1, -1, pto::SLayout::ColMajor, 512>;
    std::vector<T> src(16 * kMatrixStride);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = static_cast<T>(i % 97 + 1);
    }
    for (int matrices : {1, 16}) {
        if (!DynamicShape && matrices == 1) {
            continue;
        }
        SrcGlobal srcGlobal(
            src.data(), SrcShape(1, 1, matrices, kD, 3),
            SrcStride(16 * kMatrixStride, 16 * kMatrixStride, kMatrixStride, 1, kColumnStride));
        for (int validCols : {1, 2, 3, 4, 8, 15, 16, 31, 32}) {
            if (validCols > matrices * 3) {
                continue;
            }
            for (int validRows : {kC0 - 1, kD}) {
                SCOPED_TRACE(
                    testing::Message() << "matrices=" << matrices << " validRows=" << validRows
                                       << " validCols=" << validCols);
                MatTile dst(validRows, validCols);
                pto::TASSIGN(dst, 4096);
                for (int row = 0; row < kRows; ++row) {
                    for (int col = 0; col < kCols; ++col) {
                        dst.SetElement(row, col, static_cast<T>(-7));
                    }
                }
                pto::TLOAD(dst, srcGlobal);
                for (int row = 0; row < kRows; ++row) {
                    for (int col = 0; col < kCols; ++col) {
                        T expected = static_cast<T>(-7);
                        if (col < validCols && row < validRows) {
                            expected = src[(col / 3) * kMatrixStride + (col % 3) * kColumnStride + row];
                        } else if (col < validCols && row < ((validRows + kC0 - 1) / kC0) * kC0) {
                            expected = static_cast<T>(0);
                        }
                        EXPECT_EQ(dst.GetElement(row, col), expected) << "row=" << row << " col=" << col;
                    }
                }
            }
        }
    }
}

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsInt8) { CheckA5MultiNdZnPartialCols<int8_t, false>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsInt16) { CheckA5MultiNdZnPartialCols<int16_t, false>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsFloat) { CheckA5MultiNdZnPartialCols<float, false>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsDynamicInt8) { CheckA5MultiNdZnPartialCols<int8_t, true>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsDynamicInt16) { CheckA5MultiNdZnPartialCols<int16_t, true>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsDynamicFloat) { CheckA5MultiNdZnPartialCols<float, true>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsHalf) { CheckA5MultiNdZnPartialCols<half, false>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsDynamicHalf) { CheckA5MultiNdZnPartialCols<half, true>(); }

#ifndef NDEBUG
TEST_F(TLOADTest, A5MatDnToZnMultiNdRejectsRowMergedRegion)
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();
    using SrcGlobal =
        pto::GlobalTensor<int16_t, pto::Shape<1, 1, 2, 16, 3>, pto::Stride<192, 192, 96, 1, 32>, pto::Layout::DN>;
    using MatTile =
        pto::Tile<pto::TileType::Mat, int16_t, 32, 16, pto::BLayout::RowMajor, -1, -1, pto::SLayout::ColMajor, 512>;
    std::vector<int16_t> src(192, 1);
    SrcGlobal srcGlobal(src.data());
    MatTile dst(32, 3);
    pto::TASSIGN(dst, 4096);
    // DN matrices merge along columns: 32 rows exceed the source matrix's 16 rows.
    EXPECT_DEATH(pto::TLOAD(dst, srcGlobal), "partialMultiNd");
}

template <typename T, int FractalSize = 512, int Shape0 = 1>
void CheckA5MultiDnToZnUnsupportedDescriptor()
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();
    using SrcShape = pto::Shape<Shape0, 1, 2, 16, 3>;
    using SrcGlobal = pto::GlobalTensor<T, SrcShape, pto::Stride<192, 192, 96, 1, 32>, pto::Layout::DN>;
    using MatTile =
        pto::Tile<pto::TileType::Mat, T, 64, 32, pto::BLayout::RowMajor, -1, -1, pto::SLayout::ColMajor, FractalSize>;
    std::vector<T> src(192);
    SrcGlobal srcGlobal(src.data(), SrcShape(1, 1, 2, 16, 3));
    // Unsupported descriptors must also fail when the generic row-merged shape check would pass.
    for (int validRows : {16, 32}) {
        SCOPED_TRACE(testing::Message() << "validRows=" << validRows);
        MatTile dst(validRows, validRows == 16 ? 6 : 3);
        pto::TASSIGN(dst, 4096);
        EXPECT_DEATH(pto::TLOAD(dst, srcGlobal), "partialMultiNd");
    }
}

TEST_F(TLOADTest, A5MatDnToZnMultiNdRejectsFractal1024) { CheckA5MultiDnToZnUnsupportedDescriptor<int16_t, 1024>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdRejectsFp4E2M1) { CheckA5MultiDnToZnUnsupportedDescriptor<float4_e2m1x2_t>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdRejectsFp4E1M2) { CheckA5MultiDnToZnUnsupportedDescriptor<float4_e1m2x2_t>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdRejectsDynamicOuterShape)
{
    CheckA5MultiDnToZnUnsupportedDescriptor<int16_t, 512, -1>();
}

template <bool DynamicStride>
void CheckA5MultiDnToZnNoncontiguousRows()
{
    pto::NPU_MEMORY_INIT(pto::NPUArch::A5);
    pto::NPU_MEMORY_CLEAR();
    using SrcShape = pto::Shape<1, 1, 2, 16, 3>;
    using SrcStride = pto::Stride<192, 192, 96, DynamicStride ? -1 : 2, 32>;
    using SrcGlobal = pto::GlobalTensor<int16_t, SrcShape, SrcStride, pto::Layout::DN>;
    using MatTile =
        pto::Tile<pto::TileType::Mat, int16_t, 64, 32, pto::BLayout::RowMajor, 16, 6, pto::SLayout::ColMajor, 512>;
    std::vector<int16_t> src(192);
    SrcGlobal srcGlobal(src.data(), SrcShape(), SrcStride(192, 192, 96, 2, 32));
    MatTile dst;
    pto::TASSIGN(dst, 4096);
    EXPECT_DEATH(pto::TLOAD(dst, srcGlobal), "partialMultiNd");
}

TEST_F(TLOADTest, A5MatDnToZnMultiNdRejectsNoncontiguousRows)
{
    CheckA5MultiDnToZnNoncontiguousRows<false>();
    CheckA5MultiDnToZnNoncontiguousRows<true>();
}
#endif

#ifdef CPU_SIM_BFLOAT_ENABLED
TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsBfloat16) { CheckA5MultiNdZnPartialCols<bfloat16_t, false>(); }

TEST_F(TLOADTest, A5MatDnToZnMultiNdPartialColsDynamicBfloat16) { CheckA5MultiNdZnPartialCols<bfloat16_t, true>(); }
#endif
