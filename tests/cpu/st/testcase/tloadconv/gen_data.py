#!/usr/bin/python3
# coding=utf-8
# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------
import os
import numpy as np
from utils import NumExt

ENABLE_BF16 = os.environ.get("PTO_CPU_SIM_ENABLE_BF16") == "1"


def generate_cpu_test_suite(prefix, cases):
    """
    Generates a structured test suite for NPU TLoad testing.
    
    Args:
        prefix: Folder prefix (e.g., 'TLoadConvTest')
        cases: List of tuples (suffix, shape, dtype_str)
    """
    type_map = {
        'float16': (np.float16, 2),
        'half': (np.float16, 2),
        'bf16': (NumExt.bf16, 2),
        'float32': (np.float32, 4),
        'float': (np.float32, 4),
        'int8': (np.int8, 1),
        'int32': (np.int32, 4)
    }

    for suffix, gm_shape, dtype_str, *dyn in cases:
        # Create Folder Name: TLoadConvTest.suffix
        folder_name = f"{prefix}.{suffix}"
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)

        # 1. Type Resolution
        np_type, type_size = type_map.get(dtype_str.lower(), (np.float16, 2))
        
        # 2. Data Generation
        # Sequential values mod 256 to track memory alignment easily
        total_elements = np.prod(gm_shape)
        data = NumExt.astype((np.arange(total_elements) % 256).reshape(gm_shape), np_type)

        # 3. Save Binaries
        input_path = os.path.join(folder_name, "input.bin")
        golden_path = os.path.join(folder_name, "golden.bin")
        
        # Dynamic cases load only the leading [0:n] sub-block, the tile tail stays zero
        golden = data
        if dyn:
            golden = NumExt.astype(np.zeros(total_elements).reshape(gm_shape), np_type)
            golden[:dyn[0]] = data[:dyn[0]]

        NumExt.write_array(input_path, data, np_type)
        NumExt.write_array(golden_path, golden, np_type)
        
        print(f"Generated: {folder_name}")
        print(f"  -> Shape: {gm_shape} | DType: {dtype_str} | File Size: {os.path.getsize(input_path)}B")

# --- TEST CONFIGURATION ---
test_cases = [
    ("case_5HD_fused_fp16", (1, 2, 4, 4, 16), "float16"),
    ("case_5HD_cropped_fp32", (1, 4, 10, 10, 8), "float32"),
    ("case_FracZ_4D_fp16", (16, 2, 1, 18, 16), "float16"),
    ("case_FracZ_5D_small_int8", (4, 2, 6, 16, 32), "int8"),
    ("case_5HD_unaligned_fp16", (3, 3, 5, 3, 16), "float16"),
    ("case_5HD_unaligned_int8", (3, 5, 3, 3, 32), "int8"),
    ("case_ND_5HD_fp16", (2, 3, 2, 4, 5, 16), "float16"),
    ("case_5HD_dynN_fp16", (4, 2, 4, 4, 16), "float16", 2),
    ("case_5HD_dynNGlobal_fp32", (4, 2, 3, 5, 8), "float32", 3)
]

if ENABLE_BF16:
    test_cases.append(("case_5HD_fused_bf16", (1, 2, 4, 4, 16), "bf16"))


VALID_SENTINEL = -7

# (suffix, raw_shape, dtype, valid_shape): the kernel must leave everything outside the
# valid box untouched, so the golden starts from the sentinel and only fills the box.
valid_test_cases = [
    ("case_5HD_valid_static_fp16", (2, 3, 4, 5, 16), "float16", (1, 2, 3, 4, 16)),
    ("case_5HD_valid_dynamic_fp32", (2, 3, 4, 5, 8), "float32", (1, 2, 3, 4, 8)),
    ("case_ND_5HD_valid_static_fp16", (2, 3, 2, 4, 5, 16), "float16", (1, 2, 1, 3, 4, 16)),
    ("case_FracZ_4D_valid_static_fp16", (8, 2, 16, 16), "float16", (6, 1, 10, 16)),
    ("case_FracZ_5D_valid_static_int8", (4, 2, 6, 16, 32), "int8", (3, 1, 4, 10, 32)),
    ("case_FracZ_5D_valid_dynamic_int8", (2, 3, 4, 8, 32), "int8", (1, 2, 3, 6, 32)),
]

if ENABLE_BF16:
    valid_test_cases.append(("case_5HD_valid_bf16", (1, 2, 4, 4, 16), "bf16", (1, 1, 3, 3, 16)))


def generate_cpu_valid_suite(prefix, cases):
    type_map = {
        "float16": np.float16,
        "half": np.float16,
        "float32": np.float32,
        "float": np.float32,
        "bf16": NumExt.bf16,
        "int8": np.int8,
        "int32": np.int32,
    }

    for suffix, raw_shape, dtype_str, valid_shape in cases:
        folder_name = f"{prefix}.{suffix}"
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)

        np_type = type_map[dtype_str.lower()]
        total_elements = int(np.prod(raw_shape))
        data = NumExt.astype((np.arange(total_elements) % 100).reshape(raw_shape), np_type)

        golden_dtype = np.float32 if NumExt.is_bf16(np_type) else np_type
        golden = np.full(raw_shape, VALID_SENTINEL, dtype=golden_dtype)
        valid_slice = tuple(slice(0, int(v)) for v in valid_shape)
        golden[valid_slice] = data[valid_slice]

        input_path = os.path.join(folder_name, "input.bin")
        golden_path = os.path.join(folder_name, "golden.bin")
        NumExt.write_array(input_path, data, np_type)
        NumExt.write_array(golden_path, golden, np_type)

        print(f"Generated: {folder_name}")
        print(f"  -> Shape: {raw_shape} | Valid: {valid_shape} | DType: {dtype_str}")


def ncdhw_to_dc1hw_n16_16_c0(ncdhw_tensor, c0):
    n_ori, c_ori, d, h, w = ncdhw_tensor.shape
    n_pad = ((n_ori + 15) // 16) * 16
    c_pad = ((c_ori + c0 - 1) // c0) * c0
    c1 = c_pad // c0
    pad_width = ((0, n_pad - n_ori), (0, c_pad - c_ori), (0, 0), (0, 0), (0, 0))
    ncdhw_padded = np.pad(ncdhw_tensor, pad_width, mode="constant", constant_values=0)
    nc1c0dhw = ncdhw_padded.reshape(n_pad, c1, c0, d, h, w)
    n16_c1c0dhw = nc1c0dhw.reshape(n_pad // 16, 16, c1, c0, d, h, w)
    # (N1, 16, C1, C0, D, H, W) -> (D, C1, H, W, N1, 16, C0), matching the A5 TLoad reference.
    transposed = np.transpose(n16_c1c0dhw, axes=(4, 2, 5, 6, 0, 1, 3))
    return transposed.reshape(d * c1 * h * w, n_pad // 16, 16, c0)


# (suffix, src_shape, dtype, valid_shape): src is NCDHW, dst is FRACTAL_Z_3D [DC1HW, N1, 16, C0].
ncdhw_fz3d_cases = [
    ("case_NCDHW_FZ3D_padding_int8", (5, 45, 2, 2, 2), "int8", None),
    ("case_NCDHW_FZ3D_multi_fp32", (17, 17, 2, 2, 2), "float32", None),
    ("case_NCDHW_FZ3D_fp16", (3, 17, 2, 3, 4), "float16", None),
    ("case_NCDHW_FZ3D_valid_fp16", (3, 17, 2, 3, 4), "float16", (40, 1, 10, 16)),
]


def generate_cpu_ncdhw_fz3d_suite(prefix, cases):
    type_map = {
        "float16": (np.float16, 2),
        "half": (np.float16, 2),
        "float32": (np.float32, 4),
        "float": (np.float32, 4),
        "int8": (np.int8, 1),
    }

    for suffix, src_shape, dtype_str, valid_shape in cases:
        folder_name = f"{prefix}.{suffix}"
        if not os.path.exists(folder_name):
            os.makedirs(folder_name)

        np_type, type_size = type_map[dtype_str.lower()]
        c0 = 32 // type_size
        total_elements = int(np.prod(src_shape))
        data = NumExt.astype((np.arange(total_elements) % 256).reshape(src_shape), np_type)
        golden_full = ncdhw_to_dc1hw_n16_16_c0(data, c0=c0)

        if valid_shape is None:
            golden = golden_full
        else:
            golden = np.full(golden_full.shape, VALID_SENTINEL, dtype=golden_full.dtype)
            valid_slice = tuple(slice(0, int(v)) for v in valid_shape)
            golden[valid_slice] = golden_full[valid_slice]

        input_path = os.path.join(folder_name, "input.bin")
        golden_path = os.path.join(folder_name, "golden.bin")
        NumExt.write_array(input_path, data, np_type)
        NumExt.write_array(golden_path, golden, np_type)

        print(f"Generated: {folder_name}")
        print(f"  -> Src Shape: {src_shape} | Dst Shape: {golden_full.shape} | DType: {dtype_str}")


if __name__ == "__main__":
    generate_cpu_test_suite("TLoadConvTest", test_cases)
    generate_cpu_valid_suite("TLoadConvTest", valid_test_cases)
    generate_cpu_ncdhw_fz3d_suite("TLoadConvTest", ncdhw_fz3d_cases)
