/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
#include "test_common.h"
#include "pto/pto-inst.hpp"
#include <gtest/gtest.h>
#include "cpu_tile_test_utils.h"

using namespace std;
using namespace pto;
using namespace PtoTestCommon;
using namespace pto;

template <
    typename T, size_t c1hw, size_t n1, size_t n0, size_t c0, size_t dst_row, size_t dst_col, size_t idxR, size_t idxC>
AICORE inline void runTEXTRACT_4D(__gm__ T* out, __gm__ T* src)
{
    static_assert(c0 == 32 / sizeof(T));

    constexpr size_t srcElemNum = c1hw * n1 * n0 * c0;
    constexpr size_t srcBufferSize = srcElemNum * sizeof(T);

    constexpr size_t dstElemNum = dst_row * dst_col;
    constexpr size_t dstBufferSize = dstElemNum * sizeof(T);

    using SrcShapeDim5 = Shape<1, 1, 1, 1, srcElemNum>;
    using SrcStrideDim5 = pto::Stride<srcElemNum, srcElemNum, srcElemNum, srcElemNum, 1>;
    using SrcGlobalData = GlobalTensor<T, SrcShapeDim5, SrcStrideDim5>;

    using DstShapeDim5 = Shape<1, 1, 1, 1, dstElemNum>;
    using DstStrideDim5 = pto::Stride<dstElemNum, dstElemNum, dstElemNum, dstElemNum, 1>;
    using DstGlobalData = GlobalTensor<T, DstShapeDim5, DstStrideDim5>;

    using SrcTileData = Tile<TileType::Vec, T, 1, srcElemNum, BLayout::RowMajor, 1, srcElemNum>;
    using DstTileData = Tile<TileType::Vec, T, 1, dstElemNum, BLayout::RowMajor, 1, dstElemNum>;
    SrcTileData src0Tile;
    TASSIGN(src0Tile, 0x0);
    DstTileData dst0Tile;
    TASSIGN(dst0Tile, 0x0 + srcBufferSize);

    using SrcConvTile = ConvTile<TileType::Mat, T, srcBufferSize, Layout::FRACTAL_Z, ConvTileShape<c1hw, n1, n0, c0>>;
    using DstTileFractal =
        Tile<TileType::Right, T, dst_row, dst_col, BLayout::RowMajor, dst_row, dst_col, SLayout::ColMajor>;

    SrcConvTile srcTile;
    static_assert(srcTile.totalDimCount == 4);
    srcTile.data() = src0Tile.data();

    DstTileFractal dstTile;
    dstTile.data() = dst0Tile.data();

    SrcGlobalData srcGlobal(src);
    DstGlobalData dstGlobal(out);

    TLOAD(src0Tile, srcGlobal);
    TEXTRACT(dstTile, srcTile, idxR, idxC);
    TSTORE(dstGlobal, dst0Tile);
}

class TEXTRACTTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

std::string GetGoldenDir()
{
    const testing::TestInfo* testInfo = testing::UnitTest::GetInstance()->current_test_info();
    const std::string caseName = testInfo->name();
    std::string suiteName = testInfo->test_suite_name();
    std::string fullPath = "../" + suiteName + "." + caseName;
    return fullPath;
}

template <
    typename T, size_t c1hw, size_t n1, size_t n0, size_t c0, size_t dst_row, size_t dst_col, size_t idxR, size_t idxC>
void textract_test_4d()
{
    size_t srcFileSize = c1hw * n1 * n0 * c0 * sizeof(T);
    size_t dstFileSize = dst_row * dst_col * sizeof(T);

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    uint8_t *dstHost, *srcHost;
    uint8_t *dstDevice, *srcDevice;

    aclrtMallocHost((void**)(&dstHost), dstFileSize);
    aclrtMallocHost((void**)(&srcHost), srcFileSize);

    aclrtMalloc((void**)&dstDevice, dstFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&srcDevice, srcFileSize, ACL_MEM_MALLOC_HUGE_FIRST);

    size_t inputSize = 0;
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/input.bin", inputSize, srcHost, srcFileSize));
    aclrtMemset(dstDevice, dstFileSize, 0, dstFileSize);

    aclrtMemcpy(srcDevice, srcFileSize, srcHost, srcFileSize, ACL_MEMCPY_HOST_TO_DEVICE);
    runTEXTRACT_4D<T, c1hw, n1, n0, c0, dst_row, dst_col, idxR, idxC>((T*)dstDevice, (T*)srcDevice);

    aclrtSynchronizeStream(stream);
    aclrtMemcpy(dstHost, dstFileSize, dstDevice, dstFileSize, ACL_MEMCPY_DEVICE_TO_HOST);

    WriteFile(GetGoldenDir() + "/output.bin", dstHost, dstFileSize);

    size_t dstElem = dstFileSize / sizeof(T);
    std::vector<T> golden(dstElem);
    std::vector<T> devFinal(dstElem);
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/golden.bin", dstFileSize, golden.data(), dstFileSize));
    CHECK_RESULT_GTEST(ReadFile(GetGoldenDir() + "/output.bin", dstFileSize, devFinal.data(), dstFileSize));

    bool ret = ResultCmp<T>(golden, devFinal, 0.001f);

    aclrtFree(dstDevice);
    aclrtFree(srcDevice);

    aclrtFreeHost(dstHost);
    aclrtFreeHost(srcHost);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    EXPECT_TRUE(ret);
}

template <typename T, size_t N, size_t C, size_t H, size_t W>
void TestAccToConvTileNCHW()
{
    constexpr uint32_t INDEX_ROW = 2;
    constexpr uint32_t INDEX_COL = 1;

    using SrcTile = Tile<TileType::Acc, T, 16, 16, BLayout::ColMajor, DYNAMIC, DYNAMIC, SLayout::RowMajor, 1024>;
    using DstTile = ConvTile<TileType::Vec, T, N * C * H * W * sizeof(T), Layout::NCHW, ConvTileShape<N, C, H, W>>;

    SrcTile src;
    std::vector<T> srcStorage(16 * 16);
    src.data() = srcStorage.data();
    src.SetValidRow(INDEX_ROW + N * H * W);
    src.SetValidCol(INDEX_COL + C);
    DstTile dst;
    std::vector<T> dstStorage(N * C * H * W);
    dst.data() = dstStorage.data();

    for (size_t r = 0; r < 16; ++r) {
        for (size_t c = 0; c < 16; ++c) {
            src.SetElement(r, c, static_cast<T>(r * 100 + c));
        }
    }

    TEXTRACT(dst, src, INDEX_ROW, INDEX_COL);

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            for (size_t h = 0; h < H; ++h) {
                for (size_t w = 0; w < W; ++w) {
                    const size_t srcRow = INDEX_ROW + (n * H + h) * W + w;
                    const size_t srcCol = INDEX_COL + c;
                    const size_t dstOffset = ((n * C + c) * H + h) * W + w;
                    const T expected = src.GetElement(srcRow, srcCol);

                    EXPECT_EQ(dst.data()[dstOffset], expected);
                }
            }
        }
    }
}

template <typename T, size_t N, size_t C, size_t D, size_t H, size_t W>
void TestAccToConvTileNCDHW()
{
    constexpr uint32_t INDEX_ROW = 0;
    constexpr uint32_t INDEX_COL = 2;

    using SrcTile = Tile<TileType::Acc, T, 16, 16, BLayout::ColMajor, DYNAMIC, DYNAMIC, SLayout::RowMajor, 1024>;
    using DstTile =
        ConvTile<TileType::Vec, T, N * C * D * H * W * sizeof(T), Layout::NCDHW, ConvTileShape<N, C, D, H, W>>;

    SrcTile src;
    std::vector<T> srcStorage(16 * 16);
    src.data() = srcStorage.data();
    src.SetValidRow(INDEX_ROW + N * D * H * W);
    src.SetValidCol(INDEX_COL + C);
    DstTile dst;
    std::vector<T> dstStorage(N * C * D * H * W);
    dst.data() = dstStorage.data();

    for (size_t r = 0; r < 16; ++r) {
        for (size_t c = 0; c < 16; ++c) {
            src.SetElement(r, c, static_cast<T>(r * 100 + c));
        }
    }

    TEXTRACT(dst, src, INDEX_ROW, INDEX_COL);

    for (size_t n = 0; n < N; ++n) {
        for (size_t c = 0; c < C; ++c) {
            for (size_t d = 0; d < D; ++d) {
                for (size_t h = 0; h < H; ++h) {
                    for (size_t w = 0; w < W; ++w) {
                        const size_t srcRow = INDEX_ROW + ((n * D + d) * H + h) * W + w;
                        const size_t srcCol = INDEX_COL + c;
                        const size_t dstOffset = (((n * C + c) * D + d) * H + h) * W + w;
                        const T expected = src.GetElement(srcRow, srcCol);

                        EXPECT_EQ(dst.data()[dstOffset], expected);
                    }
                }
            }
        }
    }
}

TEST_F(TEXTRACTTest, case_0) { textract_test_4d<aclFloat16, 4, 3, 16, 16, 3 * 16, 2 * 16, 16, 16>(); }

TEST_F(TEXTRACTTest, case_1) { textract_test_4d<uint16_t, 4, 3, 16, 16, 3 * 16, 2 * 16, 16, 16>(); }

TEST_F(TEXTRACTTest, case_2) { textract_test_4d<float, 4, 3, 16, 8, 3 * 8, 2 * 16, 8, 16>(); }

TEST_F(TEXTRACTTest, case_3) { textract_test_4d<int32_t, 4, 3, 16, 8, 3 * 8, 2 * 16, 8, 16>(); }

TEST_F(TEXTRACTTest, AccToConvTileNCHWFloat) { TestAccToConvTileNCHW<float, 2, 3, 2, 3>(); }

TEST_F(TEXTRACTTest, AccToConvTileNCDHWFloat) { TestAccToConvTileNCDHW<float, 2, 3, 2, 2, 2>(); }

TEST_F(TEXTRACTTest, AccToConvTileNCHWInt32) { TestAccToConvTileNCHW<int32_t, 2, 3, 2, 3>(); }

TEST_F(TEXTRACTTest, AccToConvTileNCDHWInt32) { TestAccToConvTileNCDHW<int32_t, 2, 3, 2, 2, 2>(); }

template <size_t Width, bool Transpose, uint16_t IndexCol = 8>
void CheckLeftConvTileExtract()
{
    constexpr size_t c0 = 8;
    constexpr size_t spatial = 4 * Width;
    constexpr size_t channels = 8 * c0;
    constexpr size_t rowStart = Width == 16 ? 16 : 3;
    using Src = ConvTile<
        TileType::Mat, int32_t, spatial * channels * sizeof(int32_t), Layout::NC1HWC0,
        ConvTileShape<1, 8, 4, Width, c0>>;
    // For IMG2COL, make the declared panel pitch (48) differ from the rounded valid rows (32).
    using Dst = TileLeft<int32_t, Width == 16 ? 32 : 48, 48, 21, 35>;
    std::vector<int32_t> input(spatial * channels);
    std::vector<int32_t> output(Dst::StorageNumel, -1);
    Src src;
    Dst dst;
    src.data() = input.data();
    dst.data() = output.data();
    src.SetTranspose(Transpose);
    for (size_t group = 0; group < 8; ++group) {
        for (size_t m = 0; m < spatial; ++m) {
            for (size_t lane = 0; lane < c0; ++lane) {
                input[(group * spatial + m) * c0 + lane] = 100 * m + group * c0 + lane;
            }
        }
    }

    if constexpr (IndexCol == 5) {
        EXPECT_DEATH(TEXTRACT(dst, src, rowStart, IndexCol), "indexCol must be aligned to C0");
    } else {
        TEXTRACT(dst, src, rowStart, IndexCol);
        for (size_t r = 0; r < dst.GetValidRow(); ++r) {
            for (size_t c = 0; c < dst.GetValidCol(); ++c) {
                const size_t expected =
                    Transpose ? 100 * (rowStart + c) + IndexCol + r : 100 * (rowStart + r) + IndexCol + c;
                ASSERT_EQ(dst.GetElement(r, c), expected) << "at " << r << ", " << c;
            }
        }
        EXPECT_EQ(output[32 * c0 - 1], -1);
        if constexpr (Width != 16) {
            EXPECT_EQ(output[32 * c0], -1);
        }
    }
}

template <Layout SrcLayout>
void CheckRightConvTileTranspose()
{
    constexpr size_t c0 = 16;
    constexpr size_t filters = 64;
    constexpr size_t groups = 4;
    using SrcShape = std::conditional_t<
        SrcLayout == Layout::FRACTAL_Z, ConvTileShape<groups, filters / 16, 16, c0>,
        ConvTileShape<1, 2, 2, filters, c0>>;
    using Src = ConvTile<TileType::Mat, uint16_t, groups * filters * c0 * sizeof(uint16_t), SrcLayout, SrcShape>;
    using Dst = TileRight<uint16_t, 32, 48, 23, 35>;
    std::vector<uint16_t> input(groups * filters * c0);
    std::vector<uint16_t> output(Dst::StorageNumel, 0);
    Src src;
    Dst dst;
    src.data() = input.data();
    dst.data() = output.data();
    src.SetTranspose(true);
    for (size_t group = 0; group < groups; ++group) {
        for (size_t n = 0; n < filters; ++n) {
            for (size_t lane = 0; lane < c0; ++lane) {
                input[(group * filters + n) * c0 + lane] = 100 * n + group * c0 + lane;
            }
        }
    }

    TEXTRACT(dst, src, 16, 32);

    for (size_t r = 0; r < dst.GetValidRow(); ++r) {
        for (size_t c = 0; c < dst.GetValidCol(); ++c) {
            ASSERT_EQ(dst.GetElement(r, c), 100 * (32 + r) + 16 + c) << "at " << r << ", " << c;
        }
    }
}

TEST_F(TEXTRACTTest, NC1HWC0ToLeftTransposeAligned) { CheckLeftConvTileExtract<16, true>(); }
TEST_F(TEXTRACTTest, NC1HWC0ToLeftTransposeUnalignedSpatialExtent) { CheckLeftConvTileExtract<13, true, 8>(); }
TEST_F(TEXTRACTTest, NC1HWC0ToLeftUnalignedSpatialExtent) { CheckLeftConvTileExtract<13, false, 8>(); }
TEST_F(TEXTRACTTest, NC1HWC0ToLeftTransposeRejectsUnalignedIndexCol) { CheckLeftConvTileExtract<13, true, 5>(); }
TEST_F(TEXTRACTTest, NC1HWC0ToLeftRejectsUnalignedIndexCol) { CheckLeftConvTileExtract<13, false, 5>(); }
TEST_F(TEXTRACTTest, NC1HWC0ToLeftRejectsOutOfRangeWindow)
{
    using Src =
        ConvTile<TileType::Mat, int32_t, 52 * 64 * sizeof(int32_t), Layout::NC1HWC0, ConvTileShape<1, 8, 4, 13, 8>>;
    using Dst = TileLeft<int32_t, 32, 48, 21, 35>;
    std::vector<int32_t> input(52 * 64, 1);
    std::vector<int32_t> output(Dst::StorageNumel, -1);
    Src src;
    Dst dst;
    src.data() = input.data();
    dst.data() = output.data();
    src.SetTranspose(true);

    EXPECT_DEATH(TEXTRACT(dst, src, 18, 40), "exceeds the source spatial extent");
    EXPECT_DEATH(TEXTRACT(dst, src, 17, 48), "exceeds the source channel extent");
    TEXTRACT(dst, src, 17, 40);
    EXPECT_EQ(dst.GetElement(20, 34), 1);
}
TEST_F(TEXTRACTTest, FractalZToRightTranspose) { CheckRightConvTileTranspose<Layout::FRACTAL_Z>(); }
TEST_F(TEXTRACTTest, FractalZ3DToRightTranspose) { CheckRightConvTileTranspose<Layout::FRACTAL_Z_3D>(); }

template <bool Left, bool Transpose, bool Dynamic = false>
void CheckConvTilePhysicalPitch()
{
    using Src = std::conditional_t<
        Left, ConvTile<TileType::Mat, half, 2048, Layout::NC1HWC0, ConvTileShape<1, 2, 4, 8, 16>>,
        ConvTile<TileType::Mat, half, 2048, Layout::FRACTAL_Z, ConvTileShape<2, 2, 16, 16>>>;
    constexpr int validRows = Dynamic && Left ? 23 : 32;
    constexpr int validCols = Dynamic && !Left ? 23 : 32;
    constexpr int validExtent = Dynamic ? DYNAMIC : 32;
    using Dst = std::conditional_t<
        Left, TileLeft<half, 64, 32, validExtent, validExtent>, TileRight<half, 32, 64, validExtent, validExtent>>;
    std::vector<half> input(1024);
    std::vector<half> output(2048, half(0));
    for (int i = 0; i < 1024; ++i)
        input[i] = half(i + 1);
    Src src;
    Dst dst;
    if constexpr (Dynamic) {
        dst.SetValidShape(validRows, validCols);
    }
    src.data() = input.data();
    dst.data() = output.data();
    src.SetTranspose(Transpose);
    TEXTRACT(dst, src, 0, 0);
    int mismatches = 0;
    for (int r = 0; r < validRows; ++r) {
        for (int c = 0; c < validCols; ++c) {
            int spatial = Left ? (Transpose ? c : r) : (Transpose ? r : c);
            int channel = Left ? (Transpose ? r : c) : (Transpose ? c : r);
            int source = (channel / 16 * 32 + spatial) * 16 + channel % 16;
            int physical = Left ? (c / 16 * 32 + r) * 16 + c % 16 : (r / 16 * 32 + c) * 16 + r % 16;
            mismatches += output[physical] != input[source];
        }
    }
    EXPECT_EQ(mismatches, 0) << "mismatched physical elements out of " << validRows * validCols;
}

TEST_F(TEXTRACTTest, LeftPhysicalPitch) { CheckConvTilePhysicalPitch<true, false>(); }
TEST_F(TEXTRACTTest, LeftTransposePhysicalPitch) { CheckConvTilePhysicalPitch<true, true>(); }
TEST_F(TEXTRACTTest, RightPhysicalPitch) { CheckConvTilePhysicalPitch<false, false>(); }
TEST_F(TEXTRACTTest, RightTransposePhysicalPitch) { CheckConvTilePhysicalPitch<false, true>(); }
TEST_F(TEXTRACTTest, LeftDynamicPhysicalPitch) { CheckConvTilePhysicalPitch<true, false, true>(); }
TEST_F(TEXTRACTTest, LeftTransposeDynamicPhysicalPitch) { CheckConvTilePhysicalPitch<true, true, true>(); }
TEST_F(TEXTRACTTest, RightDynamicPhysicalPitch) { CheckConvTilePhysicalPitch<false, false, true>(); }
TEST_F(TEXTRACTTest, RightTransposeDynamicPhysicalPitch) { CheckConvTilePhysicalPitch<false, true, true>(); }

TEST_F(TEXTRACTTest, LeftSingleRowDestinationStorage)
{
    using Src = ConvTile<TileType::Mat, uint16_t, 1024, Layout::NC1HWC0, ConvTileShape<1, 2, 4, 4, 16>>;
    std::vector<uint16_t> input(512, 42);
    std::vector<uint16_t> output(16, 0);
    Src src;
    src.data() = input.data();
    TileLeft<uint16_t, 1, 16> singlePanel;
    TileLeft<uint16_t, 1, 32> twoPanels;
    singlePanel.data() = output.data();

    TEXTRACT(singlePanel, src, 0, 0);
    EXPECT_EQ(singlePanel.data()[0], 42);
    EXPECT_DEATH(TEXTRACT(twoPanels, src, 0, 0), "exceeds the destination storage");
}

TEST_F(TEXTRACTTest, LeftImg2colRejectsOverlappingPanels)
{
    using Src = ConvTile<TileType::Mat, uint16_t, 1280, Layout::NC1HWC0, ConvTileShape<1, 2, 4, 5, 16>>;
    std::vector<uint16_t> input(640, 42);
    std::vector<uint16_t> output(16, 0);
    Src src;
    src.data() = input.data();
    TileLeft<uint16_t, 1, 16> singlePanel;
    TileLeft<uint16_t, 1, 32> twoPanels;
    singlePanel.data() = output.data();

    TEXTRACT(singlePanel, src, 0, 0);
    EXPECT_EQ(output[0], 42);
    EXPECT_DEATH(TEXTRACT(twoPanels, src, 0, 0), "destination panels overlap");
}
