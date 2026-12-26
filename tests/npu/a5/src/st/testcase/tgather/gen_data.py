#!/user/bin/python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

import os
import base64

import numpy as np

np.random.seed(19)


P0101 = 1
P1010 = 2
P0001 = 3
P0010 = 4
P0100 = 5
P1000 = 6
P1111 = 7

# should match those in tgather_common.h
HALF_P0101_ROW = 5
HALF_P0101_COL = 128
HALF_P1010_ROW = 7
HALF_P1010_COL = 1024
HALF_P0001_ROW = 3
HALF_P0001_COL = 1056
HALF_P0010_ROW = 4
HALF_P0010_COL = 128
HALF_P0100_ROW = 5
HALF_P0100_COL = 256
HALF_P1000_ROW = 6
HALF_P1000_COL = 288
HALF_P1111_ROW = 7
HALF_P1111_COL = 320

FLOAT_P0101_ROW = 4
FLOAT_P0101_COL = 64
FLOAT_P1010_ROW = 7
FLOAT_P1010_COL = 1024
FLOAT_P0001_ROW = 3
FLOAT_P0001_COL = 1056
FLOAT_P0010_ROW = 4
FLOAT_P0010_COL = 128
FLOAT_P0100_ROW = 5
FLOAT_P0100_COL = 256
FLOAT_P1000_ROW = 6
FLOAT_P1000_COL = 288
FLOAT_P1111_ROW = 7
FLOAT_P1111_COL = 320


class TGatherParamsBase:
    def __init__(self, name):
        self.test_name = name


class ParamMasked(TGatherParamsBase):
    def __init__(self, name, dst_type, src_type, row, col, pattern):
        super().__init__(name)
        self.pattern = pattern
        self.dst_type = dst_type
        self.src_type = src_type
        self.row = row
        self.col = col


def gather(src, indices):
    output = np.zeros_like(indices, dtype=src.dtype)
    for i in range(indices.shape[0]):
        output[i] = src[indices[i]]
    return output



# Exact reporter data from issue #967 ("A5失败.rar" tgather_cmp cases) for regression:
# case2: int8 8x64, K=16, varying uint16 thresholds per row, CmpMode::GT
# case4: half 16x128, K=32, varying uint16 thresholds per row, CmpMode::GT
ISSUE967_CASES = {
    "case23": {
        "src": "SFgmNBcWBg5YChwuLRRfSU5EOxsYMWE1PgM/TTYvBFsBMkAiUgNdQSw2JxJNF1dhWSkrLgwUChwgByotUzNNFQETF1pTEURhKhMrYF9eSjUrFBo1AEgQTlEnEDsyETkVASZbHEMqQmElH0obDD0YCg8VG088SRMsIBMyMjRSF0wARAhCOgtMAE8LCTIaODE7KgIdCBZQWyAlDTccWDlNMl0yHlICNAACIkJNYi0kJChQYVZhUUhdDgsfNVQnPRJVRRoWE0sxX0ErSDw/HUgUH0w0HBcwAAhTH04aT0A5UglTPws1YAYaUT8BFktJABkwHFdFFBYkBw8OKj0BGUIsDDc/Y0pMQkw8NkM1G1ITGgkBEjhOOQQCVyYwIQ1dIEkLERNdShVJExJZRxEQDgtYD0QXQRw3IBAQIlkNGQoJYTYYJh5fVlRgMD9PGyUaRjwRPCNCRjErCR0LUEcHXBEKIwUDURU4LxIoAj0FWCskXTZeHy9ALQEyPlNCPyY8SSNZGVRDAA85SBo7XjcPR14iNkYzWEdTSTIsWFRASTwNOxwbCw4NOwRjTzI4GCMXRw4nHyEfXVwfBlwwEEsdShREFEVRVBEaGR07Ak4IQBhWPwACRh4OMUQwMCcCBwwTWSMPXQIpLwogSj5iCzsmFVhjNF5KXwUGOQYGHwcYCwNQFlk=",
        "src1": "UwBSAFcAVgBSAFMAUgBZAA==",
        "golden": "AQAAAAgAAAAOAAAAFgAAAB8AAAAmAAAALgAAAC8AAAAwAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEMAAABEAAAARwAAAEsAAABMAAAATQAAAGIAAABnAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACWAAAAnAAAAKAAAACrAAAAsQAAALMAAAC2AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAxgAAAOQAAADxAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAIBAAAXAQAAHAEAACIBAAAoAQAALgEAADkBAAA+AQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABDAQAARAEAAEUBAABGAQAAXAEAAGsBAABuAQAAcAEAAH8BAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgQEAAIkBAACNAQAAkgEAAJQBAACYAQAAmQEAAKYBAACzAQAAtAEAALcBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAOABAADoAQAA7gEAAPABAADyAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
    },
    "case24": {
        "src": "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",
        "src1": "WQBSAFUAUwBSAFgAUwBVAFYAVABZAFUAVQBRAFEAVQA=",
        "golden": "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",
    },
}


def write_issue967_data(case_name):
    key = "case23" if "case23" in str(case_name) else "case24"
    blobs = ISSUE967_CASES[key]
    with open("./src.bin", "wb") as f:
        f.write(base64.b64decode(blobs["src"]))
    with open("./src1.bin", "wb") as f:
        f.write(base64.b64decode(blobs["src1"]))
    with open("./golden.bin", "wb") as f:
        f.write(base64.b64decode(blobs["golden"]))


def gen_golden_data(param: TGatherParamsBase):
    if getattr(param, "data_dist", "") == "issue967":
        write_issue967_data(param.test_name)
        os.chdir(original_dir)
        return

    if isinstance(param, TGatherParamsNorm):
        src0_type = param.src0type
        src0_row = param.src0_row
        src0_col = param.src0_col
        src1_type = param.src1type
        src1_row = param.src1_row
        src1_col = param.src1_col

        src_data = np.random.randint(-20, 20, (src0_row * src0_col)).astype(src0_type)
        indices = np.random.randint(0, src0_row * src0_col, (src1_row * src1_col)).astype(src1_type)
        golden = gather(src_data, indices)

        src_data.tofile("./src0.bin")
        indices.tofile("./src1.bin")
        golden.tofile("./golden.bin")
        os.chdir(original_dir)
    elif isinstance(param, ParamMasked):
        src_type = param.src_type
        row = param.row
        col = param.col
        pattern = param.pattern
        x1_gm = np.random.randint(1, 100, [row, col]).astype(src_type)
        x1_gm.tofile("./x1_gm.bin")
        res = np.zeros((row, col))
        if pattern == P0101:
            res = x1_gm[:, 0::2]
        elif pattern == P0001:
            res = x1_gm[:, 0::4]
        elif pattern == P1010:
            res = x1_gm[:, 1::2]
        elif pattern == P0010:
            res = x1_gm[:, 1::4]
        elif pattern == P0100:
            res = x1_gm[:, 2::4]
        elif pattern == P1000:
            res = x1_gm[:, 3::4]
        elif pattern == P1111:
            res = x1_gm[:, :]

        golden = res.flatten()

        golden.tofile("./golden.bin")
        x1_gm.tofile("./x1_gm.bin")
        os.chdir(original_dir)
    else:
        if param.cmpmode == 0 and getattr(param, "data_dist", "int") == "int":
            assert param.kvalue > 50, (
                "k-value is not supposed to be too small to make sure golden will not exceed src data"
            )
        src_type = param.src_type
        dst_type = param.dst_type
        src_row = param.src_row
        src_col = param.src_col
        dst_row = param.src_row
        dst_col = param.k
        kvalue = param.kvalue
        i_offset = param.i_offset
        cmpmode = param.cmpmode
        if getattr(param, "data_dist", "int") == "uniform01":
            src_data = np.random.uniform(0.0, 1.0, [src_row, src_col]).astype(src_type)
        elif getattr(param, "data_dist", "int") == "uniform-11":
            src_data = np.random.uniform(-1.0, 1.0, [src_row, src_col]).astype(src_type)
        elif getattr(param, "data_dist", "int") == "quarter":
            src_data = (np.random.randint(0, 4, [src_row, src_col]).astype(np.float32) * 0.25).astype(src_type)
        elif getattr(param, "data_dist", "int") == "u16full":
            src_data = np.random.randint(0, 65536, [src_row, src_col]).astype(src_type)
        else:
            src_data = np.random.randint(0, 100, [src_row, src_col]).astype(src_type)
        golden = np.zeros((dst_row, dst_col)).astype(dst_type)
        if cmpmode == 0:
            for i in range(src_row):
                k = 0
                for j in range(src_col):
                    idx = i * src_col + j + i_offset
                    if src_data[i, j] > kvalue:
                        golden[i, k] = idx
                        k = k + 1
        elif cmpmode == 1:
            for i in range(src_row):
                k = 0
                for j in range(src_col):
                    idx = i * src_col + j + i_offset
                    if src_data[i, j] == kvalue:
                        golden[i, k] = idx
                        k = k + 1
        else:
            assert False, "not implemented"

        # k-value tile support per-row and use uint as input
        src_data1 = np.array(kvalue).astype(src_type)
        if param.k_encoding == "typed":
            src_data1 = np.tile(src_data1, src_row)
        elif src_type == np.float32 or src_type == np.int32 or src_type == np.uint32:
            src_data1 = np.tile(src_data1, src_row).astype(np.uint32)
        elif src_type == np.half or src_type == np.int16 or src_type == np.uint16:
            src_data1 = np.tile(src_data1, src_row).astype(np.uint16)
        elif src_type == np.int8 or src_type == np.uint8:
            src_data1 = np.tile(src_data1, src_row).astype(np.uint16)
        else:
            assert False, "not implemented"

        src_data.tofile("./src.bin")
        src_data1.tofile("./src1.bin")
        golden.tofile("./golden.bin")
        os.chdir(original_dir)


class TGatherParamsNorm(TGatherParamsBase):
    def __init__(self, name, src0type, src1type, src0_row, src0_col, src1_row, src1_col):
        super().__init__(name)
        self.src0type = src0type
        self.src1type = src1type
        self.src0_row = src0_row
        self.src0_col = src0_col
        self.src1_row = src1_row
        self.src1_col = src1_col


class TGatherParamsCmp(TGatherParamsBase):
    def __init__(
        self,
        name,
        src_type,
        dst_type,
        src_row,
        src_col,
        kvalue,
        i_offset,
        k,
        cmpmode=0,
        k_encoding="value",
        data_dist="int",
    ):
        super().__init__(name)
        self.src_type = src_type
        self.dst_type = dst_type
        self.src_row = src_row
        self.src_col = src_col
        self.kvalue = kvalue
        self.i_offset = i_offset
        self.k = k
        self.cmpmode = cmpmode  # 0 for gt, 1 for eq
        # k_encoding: "value" -> legacy integer-coded K tile (numeric cast, int(0.5) truncates to 0);
        #             "typed" -> K tile uses the src dtype, so non-integer thresholds are expressible
        self.k_encoding = k_encoding
        # data_dist: "int" -> randint(0, 100); "uniform01" -> uniform [0, 1); "uniform-11" -> uniform [-1, 1);
        #            "quarter" -> {0, 0.25, 0.5, 0.75}; "u16full" -> randint(0, 65536) for uint16 full-range
        self.data_dist = data_dist


if __name__ == "__main__":
    case_params_list = [
        TGatherParamsNorm("TGATHERTest.case1_float_32x1024_16x64", np.float32, np.int32, 32, 1024, 16, 64),
        TGatherParamsNorm("TGATHERTest.case2_int32_32x512_16x256", np.int32, np.int32, 32, 512, 16, 256),
        TGatherParamsNorm("TGATHERTest.case3_half_16x1024_16x128", np.half, np.int16, 16, 1024, 16, 128),
        TGatherParamsNorm("TGATHERTest.case4_int16_32x256_32x64", np.int16, np.int16, 32, 256, 32, 64),
        TGatherParamsNorm("TGATHERTest.case5_f8e4m3_i16_16x128_16x64", np.int8, np.int16, 16, 128, 16, 64),
        TGatherParamsNorm("TGATHERTest.case6_f8e5m2_i16_16x128_16x64", np.int8, np.int16, 16, 128, 16, 64),
        TGatherParamsNorm("TGATHERTest.case7_i8_u16_16x128_16x64", np.int8, np.uint16, 16, 128, 16, 64),
        TGatherParamsNorm("TGATHERTest.case8_u8_u16_16x128_16x64", np.uint8, np.uint16, 16, 128, 16, 64),
        TGatherParamsNorm("TGATHERTest.case9_int64_u32_4x16_4x16", np.int64, np.uint32, 4, 16, 4, 16),
        TGatherParamsNorm("TGATHERTest.case10_uint64_u32_4x16_4x16", np.uint64, np.uint32, 4, 16, 4, 16),
        TGatherParamsNorm("TGATHERTest.case11_int64_u32_4x72_4x72", np.int64, np.uint32, 4, 72, 4, 72),
        TGatherParamsNorm("TGATHERTest.case12_uint64_u32_4x72_4x72", np.uint64, np.uint32, 4, 72, 4, 72),
        ParamMasked("TGATHERTest.case1_float_P0101", np.float32, np.float32, FLOAT_P0101_ROW, FLOAT_P0101_COL, P0101),
        ParamMasked("TGATHERTest.case1_float_P1010", np.float32, np.float32, FLOAT_P1010_ROW, FLOAT_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_float_P0001", np.float32, np.float32, FLOAT_P0001_ROW, FLOAT_P0001_COL, P0001),
        ParamMasked("TGATHERTest.case1_float_P0010", np.float32, np.float32, FLOAT_P0010_ROW, FLOAT_P0010_COL, P0010),
        ParamMasked("TGATHERTest.case1_float_P0100", np.float32, np.float32, FLOAT_P0100_ROW, FLOAT_P0100_COL, P0100),
        ParamMasked("TGATHERTest.case1_float_P1000", np.float32, np.float32, FLOAT_P1000_ROW, FLOAT_P1000_COL, P1000),
        ParamMasked("TGATHERTest.case1_float_P1111", np.float32, np.float32, FLOAT_P1111_ROW, FLOAT_P1111_COL, P1111),
        ParamMasked("TGATHERTest.case1_float_int_P1010", np.float32, np.int32, FLOAT_P1010_ROW, FLOAT_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_half_P0101", np.half, np.half, HALF_P0101_ROW, HALF_P0101_COL, P0101),
        ParamMasked("TGATHERTest.case1_half_P1010", np.half, np.half, HALF_P1010_ROW, HALF_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_half_P0001", np.half, np.half, HALF_P0001_ROW, HALF_P0001_COL, P0001),
        ParamMasked("TGATHERTest.case1_half_P0010", np.half, np.half, HALF_P0010_ROW, HALF_P0010_COL, P0010),
        ParamMasked("TGATHERTest.case1_half_P0100", np.half, np.half, HALF_P0100_ROW, HALF_P0100_COL, P0100),
        ParamMasked("TGATHERTest.case1_half_P1000", np.half, np.half, HALF_P1000_ROW, HALF_P1000_COL, P1000),
        ParamMasked("TGATHERTest.case1_half_P1111", np.half, np.half, HALF_P1111_ROW, HALF_P1111_COL, P1111),
        ParamMasked("TGATHERTest.case1_U16_P0101", np.uint16, np.uint16, HALF_P0101_ROW, HALF_P0101_COL, P0101),
        ParamMasked("TGATHERTest.case1_U16_P1010", np.uint16, np.uint16, HALF_P1010_ROW, HALF_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_I16_P0001", np.int16, np.int16, HALF_P0001_ROW, HALF_P0001_COL, P0001),
        ParamMasked("TGATHERTest.case1_I16_P0010", np.int16, np.int16, HALF_P0010_ROW, HALF_P0010_COL, P0010),
        ParamMasked("TGATHERTest.case1_U32_P0100", np.uint32, np.uint32, FLOAT_P0100_ROW, FLOAT_P0100_COL, P0100),
        ParamMasked("TGATHERTest.case1_I32_P1000", np.int32, np.int32, FLOAT_P1000_ROW, FLOAT_P1000_COL, P1000),
        ParamMasked("TGATHERTest.case1_I32_P1111", np.int32, np.int32, FLOAT_P1111_ROW, FLOAT_P1111_COL, P1111),
        ParamMasked("TGATHERTest.case_int64_4x16_P1010", np.int64, np.int64, 4, 16, P1010),
        ParamMasked("TGATHERTest.case_uint64_4x16_P0001", np.uint64, np.uint64, 4, 16, P0001),
        ParamMasked("TGATHERTest.case_int64_4x72_P1010", np.int64, np.int64, 4, 72, P1010),
        ParamMasked("TGATHERTest.case_uint64_4x144_P0001", np.uint64, np.uint64, 4, 144, P0001),
        ParamMasked("TGATHERTest.case_int64_1x16368_P1010", np.int64, np.int64, 1, 16368, P1010),
        ParamMasked("TGATHERTest.case_uint64_1x16368_P1010", np.uint64, np.uint64, 1, 16368, P1010),
        ParamMasked("TGATHERTest.case_int64_dynamic_3x15_static_4x24_P1010", np.int64, np.int64, 3, 15, P1010),
        ParamMasked("TGATHERTest.case_uint64_dynamic_3x15_static_4x24_P1010", np.uint64, np.uint64, 3, 15, P1010),
        ParamMasked("TGATHERTest.case1_b8_P0101", np.int8, np.int8, HALF_P0101_ROW, HALF_P0101_COL, P0101),
        ParamMasked("TGATHERTest.case1_b8_P1010", np.uint8, np.uint8, HALF_P1010_ROW, HALF_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_b8_P0001", np.int8, np.int8, HALF_P0001_ROW, HALF_P0001_COL, P0001),
        ParamMasked("TGATHERTest.case1_b8_P0010", np.uint8, np.uint8, HALF_P0010_ROW, HALF_P0010_COL, P0010),
        ParamMasked("TGATHERTest.case1_b8_P0100", np.int8, np.int8, HALF_P0100_ROW, HALF_P0100_COL, P0100),
        ParamMasked("TGATHERTest.case1_b8_P1000", np.uint8, np.uint8, HALF_P1000_ROW, HALF_P1000_COL, P1000),
        ParamMasked("TGATHERTest.case1_b8_P1111", np.int8, np.int8, HALF_P1111_ROW, HALF_P1111_COL, P1111),
        # fp8 mask-pattern cases (1-byte like b8; host compares raw bytes, kernel uses fp8 device types)
        ParamMasked("TGATHERTest.case1_fp8e4m3_P0101", np.uint8, np.uint8, HALF_P0101_ROW, HALF_P0101_COL, P0101),
        ParamMasked("TGATHERTest.case1_fp8e4m3_P1010", np.uint8, np.uint8, HALF_P1010_ROW, HALF_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_fp8e4m3_P0001", np.uint8, np.uint8, HALF_P0001_ROW, HALF_P0001_COL, P0001),
        ParamMasked("TGATHERTest.case1_fp8e4m3_P0010", np.uint8, np.uint8, HALF_P0010_ROW, HALF_P0010_COL, P0010),
        ParamMasked("TGATHERTest.case1_fp8e4m3_P0100", np.uint8, np.uint8, HALF_P0100_ROW, HALF_P0100_COL, P0100),
        ParamMasked("TGATHERTest.case1_fp8e4m3_P1000", np.uint8, np.uint8, HALF_P1000_ROW, HALF_P1000_COL, P1000),
        ParamMasked("TGATHERTest.case1_fp8e4m3_P1111", np.uint8, np.uint8, HALF_P1111_ROW, HALF_P1111_COL, P1111),
        ParamMasked("TGATHERTest.case1_fp8e5m2_P0101", np.uint8, np.uint8, HALF_P0101_ROW, HALF_P0101_COL, P0101),
        ParamMasked("TGATHERTest.case1_fp8e5m2_P1010", np.uint8, np.uint8, HALF_P1010_ROW, HALF_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_fp8e5m2_P0001", np.uint8, np.uint8, HALF_P0001_ROW, HALF_P0001_COL, P0001),
        ParamMasked("TGATHERTest.case1_fp8e5m2_P0010", np.uint8, np.uint8, HALF_P0010_ROW, HALF_P0010_COL, P0010),
        ParamMasked("TGATHERTest.case1_fp8e5m2_P0100", np.uint8, np.uint8, HALF_P0100_ROW, HALF_P0100_COL, P0100),
        ParamMasked("TGATHERTest.case1_fp8e5m2_P1000", np.uint8, np.uint8, HALF_P1000_ROW, HALF_P1000_COL, P1000),
        ParamMasked("TGATHERTest.case1_fp8e5m2_P1111", np.uint8, np.uint8, HALF_P1111_ROW, HALF_P1111_COL, P1111),
        ParamMasked("TGATHERTest.case1_fp8hif8_P0101", np.uint8, np.uint8, HALF_P0101_ROW, HALF_P0101_COL, P0101),
        ParamMasked("TGATHERTest.case1_fp8hif8_P1010", np.uint8, np.uint8, HALF_P1010_ROW, HALF_P1010_COL, P1010),
        ParamMasked("TGATHERTest.case1_fp8hif8_P0001", np.uint8, np.uint8, HALF_P0001_ROW, HALF_P0001_COL, P0001),
        ParamMasked("TGATHERTest.case1_fp8hif8_P0010", np.uint8, np.uint8, HALF_P0010_ROW, HALF_P0010_COL, P0010),
        ParamMasked("TGATHERTest.case1_fp8hif8_P0100", np.uint8, np.uint8, HALF_P0100_ROW, HALF_P0100_COL, P0100),
        ParamMasked("TGATHERTest.case1_fp8hif8_P1000", np.uint8, np.uint8, HALF_P1000_ROW, HALF_P1000_COL, P1000),
        ParamMasked("TGATHERTest.case1_fp8hif8_P1111", np.uint8, np.uint8, HALF_P1111_ROW, HALF_P1111_COL, P1111),
        TGatherParamsCmp("TGATHERTest.case1_float_topk", np.float32, np.uint32, 16, 64, 80, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case2_u32_topk", np.uint32, np.uint32, 8, 128, 80, 0, 64, 0),
        TGatherParamsCmp("TGATHERTest.case3_float_topk", np.float32, np.uint32, 4, 256, 30, 0, 64, 1),
        TGatherParamsCmp("TGATHERTest.case4_s16_topk", np.int16, np.uint32, 16, 128, 90, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case5_s16_topk", np.int16, np.uint32, 4, 64, 20, 0, 32, 1),
        TGatherParamsCmp("TGATHERTest.case6_half_topk", np.half, np.uint32, 2, 256, 90, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case7_half_topk", np.half, np.uint32, 8, 128, 40, 0, 32, 1),
        TGatherParamsCmp("TGATHERTest.case8_i8_topk", np.int8, np.uint32, 16, 128, 90, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case9_i8_topk", np.int8, np.uint32, 16, 128, 50, 0, 32, 1),
        TGatherParamsCmp("TGATHERTest.case10_u8_topk", np.uint8, np.uint32, 16, 128, 90, 0, 32, 0),
        # uint16 compare-form regression guards (issue #13): TGather_cmp's b16 GT branch used to be
        # gated on int16_t only, so uint16 x GT silently returned the EQ index set. case20 is the GT
        # guard, case21 the EQ control.
        TGatherParamsCmp("TGATHERTest.case20_u16_topk", np.uint16, np.uint32, 16, 128, 90, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case21_u16_topk", np.uint16, np.uint32, 16, 128, 90, 0, 32, 1),
        # uint16 full-range GT: values span 0..65535 with a 40000 threshold, asserting the b16 GT
        # zero-extension and unsigned compare semantics on both sides of the 0x8000 boundary.
        TGatherParamsCmp(
            "TGATHERTest.case22_u16_fullrange_topk", np.uint16, np.uint32, 16, 128, 40000, 0, 96, 0, "value",
            "u16full"),
        # Typed K tile (issue #366): K tile dtype == src dtype, non-integer thresholds expressible.
        TGatherParamsCmp(
            "TGATHERTest.case11_float_gt_frac_typedk",
            np.float32,
            np.uint32,
            16,
            64,
            0.5,
            0,
            64,
            0,
            k_encoding="typed",
            data_dist="uniform01",
        ),
        TGatherParamsCmp(
            "TGATHERTest.case12_half_gt_frac_typedk",
            np.half,
            np.uint32,
            8,
            128,
            0.5,
            0,
            128,
            0,
            k_encoding="typed",
            data_dist="uniform01",
        ),
        TGatherParamsCmp(
            "TGATHERTest.case13_float_gt_frac01_typedk",
            np.float32,
            np.uint32,
            16,
            64,
            0.1,
            0,
            64,
            0,
            k_encoding="typed",
            data_dist="uniform01",
        ),
        TGatherParamsCmp(
            "TGATHERTest.case14_s32_eq_offset_typedk", np.int32, np.uint32, 8, 128, 50, 16, 64, 1, k_encoding="typed"
        ),
        TGatherParamsCmp(
            "TGATHERTest.case15_float_gt_frac_offset_typedk",
            np.float32,
            np.uint32,
            16,
            64,
            0.5,
            100,
            64,
            0,
            k_encoding="typed",
            data_dist="uniform01",
        ),
        TGatherParamsCmp(
            "TGATHERTest.case16_float_gt_neg_typedk",
            np.float32,
            np.uint32,
            16,
            64,
            -0.5,
            0,
            64,
            0,
            k_encoding="typed",
            data_dist="uniform-11",
        ),
        TGatherParamsCmp(
            "TGATHERTest.case17_float_gt_none_typedk",
            np.float32,
            np.uint32,
            16,
            64,
            2.0,
            0,
            64,
            0,
            k_encoding="typed",
            data_dist="uniform01",
        ),
        TGatherParamsCmp(
            "TGATHERTest.case18_float_eq_quarter_typedk",
            np.float32,
            np.uint32,
            16,
            64,
            0.25,
            0,
            64,
            1,
            k_encoding="typed",
            data_dist="quarter",
        ),
        TGatherParamsCmp(
            "TGATHERTest.case19_half_eq_quarter_typedk",
            np.half,
            np.uint32,
            8,
            128,
            0.25,
            0,
            128,
            1,
            k_encoding="typed",
            data_dist="quarter",
        ),
        TGatherParamsCmp("TGATHERTest.case23_i8_8x64_topk", np.int8, np.uint32, 8, 64, 0, 0, 16, 0, "value", "issue967"),
        TGatherParamsCmp("TGATHERTest.case24_half_16x128_topk", np.half, np.uint32, 16, 128, 0, 0, 32, 0, "value", "issue967"),
        TGatherParamsCmp("TGATHERTest.case30_i8_16x64_k16", np.int8, np.uint32, 16, 64, 90, 0, 16, 0),
        TGatherParamsCmp("TGATHERTest.case31_i8_8x128_k32", np.int8, np.uint32, 8, 128, 90, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case32_i8_8x64_k32", np.int8, np.uint32, 8, 64, 90, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case33_i8_16x64_k32", np.int8, np.uint32, 16, 64, 90, 0, 32, 0),
        TGatherParamsCmp("TGATHERTest.case25_half_eq_8x96_quarter_typedk", np.half, np.uint32, 8, 96, 0.25, 0, 32, 1,
            k_encoding="typed", data_dist="quarter"),
    ]

    for _, case in enumerate(case_params_list):
        if not os.path.exists(case.test_name):
            os.makedirs(case.test_name)
        original_dir = os.getcwd()
        os.chdir(case.test_name)
        gen_golden_data(case)
        os.chdir(original_dir)
