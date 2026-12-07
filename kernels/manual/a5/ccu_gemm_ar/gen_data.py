# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
from pathlib import Path

import numpy as np

M = 5416
K = 6144
N = 1408
PAD_M = (M + 127) // 128 * 128
PAD_N = (N + 255) // 256 * 256


def generate_case(output_dir: Path, ranks: int) -> None:
    rng = np.random.default_rng(42)
    scale = np.float32(np.sqrt(65000.0 / (K * ranks * 4)))
    lhs = np.zeros((PAD_M, K), dtype=np.float16)
    rhs = np.zeros((PAD_N, K), dtype=np.float16)
    rhs_valid = (rng.random((N, K), dtype=np.float32) * 2 - 1) * scale
    rhs[:N] = rhs_valid

    golden = np.zeros((PAD_M, PAD_N), dtype=np.float32)
    prefix = f"M{M}_K{K}_N{N}_R{ranks}"
    with (output_dir / f"{prefix}_A.bin").open("wb") as lhs_file:
        for _ in range(ranks):
            lhs_valid = (rng.random((M, K), dtype=np.float32) * 2 - 1) * scale
            lhs[:M] = lhs_valid
            lhs.tofile(lhs_file)
            golden[:M, :N] += lhs_valid @ rhs_valid.T
    rhs.tofile(output_dir / f"{prefix}_B.bin")
    golden.tofile(output_dir / f"{prefix}_golden.bin")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate fixtures for the explicit CCU GEMM AllReduce example.")
    parser.add_argument("--ranks", type=int, nargs="+", default=(2, 4))
    parser.add_argument("--case-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if any(ranks < 1 for ranks in args.ranks):
        parser.error("--ranks requires positive rank counts")

    output_dir = args.case_dir / "input"
    output_dir.mkdir(parents=True, exist_ok=True)
    for ranks in args.ranks:
        generate_case(output_dir, ranks)


if __name__ == "__main__":
    main()
