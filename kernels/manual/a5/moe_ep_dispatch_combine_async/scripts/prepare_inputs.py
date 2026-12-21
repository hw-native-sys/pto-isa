#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prepare EP8 routing inputs and verify the host manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def generate_inputs(torch, rank, world_size, num_tokens, hidden, topk, num_experts, seed, device):
    if (
        world_size <= 0
        or not 0 <= rank < world_size
        or num_tokens <= 0
        or hidden <= 0
        or num_experts % world_size
        or hidden % 128
        or not 1 <= topk <= num_experts
    ):
        raise ValueError("Invalid input shape")
    torch.manual_seed(seed + rank)
    m = max(1, num_tokens - rank)
    epr = num_experts // world_size
    scores = torch.empty((m, num_experts), dtype=torch.float32, device=device)
    # Sample scores for local and remote experts before selecting TopK.
    for region in (scores[:, :epr], scores[:, epr:]):
        region.uniform_(0.0, 1.0)
    weights, ids = scores.topk(topk, dim=-1, largest=True, sorted=False)
    del scores
    x = torch.randn((m, hidden), device=device, dtype=torch.bfloat16)
    groups = x.reshape(m, -1, 128)
    maximum = groups.abs().float().amax(dim=-1).clamp_min(1e-4)
    x = (groups * (448.0 / maximum[..., None])).to(torch.float8_e4m3fn)
    x = x.reshape(m, hidden).contiguous()
    scales = maximum / 448.0
    return dict(x=x, scales=scales, topk_idx=ids.to(torch.int64), weights=weights)


def finalize_fixture(case):
    cfg = json.loads((case / "case.json").read_text())
    cap, h, k = cfg["capacity"], cfg["hidden"], cfg["topk"]
    if (
        cfg["world_size"] != 8
        or cfg["experts"] != 256
        or cfg["dtype"] != "fp8"
        or k != 6
        or not 1 <= cap <= 16384
        or not 1 <= h <= 8192
        or h % 128
        or len(cfg["ranks"]) != 8
    ):
        raise ValueError("Unsupported input shape")
    expected = [0] * 8
    tokens = []
    for r, entry in enumerate(cfg["ranks"]):
        token_count = max(1, cap - r)
        if entry["rank"] != r or entry["tokens"] != token_count:
            raise ValueError("Invalid input rank or token count")
        tokens.append(token_count)

        def verified_file(field, shape, dtypes):
            info = entry["files"][field]
            if info["shape"] != list(shape) or info["dtype"] not in dtypes:
                raise ValueError(f"Invalid input tensor {field} on rank {r}")
            raw = (case / info["file"]).read_bytes()
            dtype = dtypes[info["dtype"]]
            if (
                len(raw) != info["bytes"]
                or len(raw) != int(np.prod(shape)) * np.dtype(dtype).itemsize
                or hashlib.sha256(raw).hexdigest() != info["sha256"]
            ):
                raise ValueError(f"Invalid input file {field} on rank {r}")
            return np.frombuffer(raw, dtype=dtype).reshape(shape)

        ids = verified_file("topk_idx", (token_count, k), {"torch.int64": "<i8", "torch.int32": "<i4"})
        if not np.all((ids >= 0) & (ids < 256)):
            raise ValueError("Expert index out of range")
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
            raise ValueError("Repeated expert indices in TopK")
        for peer in range(8):
            expected[peer] += int(np.count_nonzero(ids // 32 == peer))
        verified_file("x", (token_count, h), {"torch.float8_e4m3fn": "u1"})
        verified_file("scales", (token_count, h // 128), {"torch.float32": "<f4"})
        verified_file("weights", (token_count, k), {"torch.float32": "<f4"})
    text = "PTO_EP_DISPATCH_FP8_V1 8 {} {} {} {}\n".format(cap, h, k, cfg["experts"])
    text += "tokens " + " ".join(map(str, tokens)) + "\n"
    text += "expanded " + " ".join(map(str, expected)) + "\n"
    manifest = case / "host_manifest.txt"
    temporary = case / "host_manifest.tmp"
    temporary.write_text(text)
    temporary.replace(manifest)
    print(f"Prepared EP8 inputs for M={cap}, H={h}, K={k}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", type=int, default=16384)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--experts", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if not (0 < a.m <= 16384 and 0 < a.hidden <= 8192 and a.hidden % 128 == 0 and a.topk == 6 and a.experts == 256):
        p.error("Dispatch requires EP8, M1..16384, H a positive multiple of 128 up to 8192, TopK6, E256 and FP8")
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import torch

    dst = Path(__file__).resolve().parents[1] / "build" / "fixture"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "host_manifest.txt").unlink(missing_ok=True)
    record = {
        "schema": "pto-ep-dispatch-input-v1",
        "generator": "PTO scripts/prepare_inputs.py",
        "world_size": 8,
        "capacity": a.m,
        "hidden": a.hidden,
        "topk": a.topk,
        "experts": a.experts,
        "seed": a.seed,
        "dtype": "fp8",
        "ranks": [],
    }
    for r in range(8):
        tensors = generate_inputs(torch, r, 8, a.m, a.hidden, a.topk, a.experts, a.seed, torch.device("cpu"))
        entry = {"rank": r, "tokens": max(1, a.m - r), "files": {}}
        for key in ("x", "scales", "topk_idx", "weights"):
            ten = tensors[key]
            # Read the underlying bytes so FP8 values keep their original bit patterns.
            raw = ten.contiguous().view(torch.uint8).numpy().tobytes()
            file = f"rank{r}_{key}.bin"
            (dst / file).write_bytes(raw)
            entry["files"][key] = {
                "file": file,
                "bytes": len(raw),
                "shape": list(ten.shape),
                "dtype": str(ten.dtype),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        record["ranks"].append(entry)
    (dst / "case.json").write_text(json.dumps(record, indent=2) + "\n")
    finalize_fixture(dst)


if __name__ == "__main__":
    main()
