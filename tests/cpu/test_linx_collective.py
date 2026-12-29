#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile and run Linx MSGB, GQM, and multi-core collective CPU-SIM checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
from cpu_bfloat16 import derive_cc_from_cxx, detect_bfloat16_cxx  # noqa: E402


_LINX_TARGET_COLLECTIVE_SOURCE = r"""
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <pto/pto-inst.hpp>

int main()
{
    using namespace pto;
    constexpr int kRows = 2;
    constexpr int kCols = 32;
    constexpr std::size_t kElems = kRows * kCols;

    alignas(64) std::array<std::array<float, kElems>, 2> sramCore0Inbox{};
    alignas(64) std::array<std::array<float, kElems>, 2> sramCore1Inbox{};
    alignas(64) std::array<std::array<std::array<float, kElems>, 2>, 2> coreOutputs{};
    SaCounter counter{};

    linx_collective::MultiCoreConfig cfg;
    cfg.coreCount = 2u;
    cfg.peCount = 1u;
    cfg.threadsPerPe = 2u;

    linx_collective::runMultiCore(
        [&](unsigned core, unsigned, unsigned tid) {
            using Block = Tile<Location::Vec, float, kRows, kCols>;
            std::array<float, kElems> localInput{};
            localInput.fill((core == 0u ? 3.5f : 7.25f) + static_cast<float>(tid));

            const uint32_t msgbId = 1u - tid;
            float* peerInbox = (core == 0u) ? sramCore1Inbox[tid].data() : sramCore0Inbox[tid].data();
            float* myInbox = (core == 0u) ? sramCore0Inbox[msgbId].data() : sramCore1Inbox[msgbId].data();

            global_tensor<const float, RowMajor<kRows, kCols>> src(localInput.data());
            global_tensor<float, RowMajor<kRows, kCols>> peerDst(peerInbox);
            global_tensor<const float, RowMajor<kRows, kCols>> peerSrc(myInbox);
            global_tensor<float, RowMajor<kRows, kCols>> finalDst(coreOutputs[core][tid].data());

            Block localTile;
            Block scaledTile;
            Block exec1Tile;
            Block peerTile;
            Block outTile;

            TLOAD(localTile, src);
            TADDS(scaledTile, localTile, 1.0f);
            TSTORE(peerDst, scaledTile);

            fence();
            if (!publish(&counter).ok() || !subscribe(&counter, 4u, msgbId).ok()) {
                throw std::runtime_error("publish/subscribe failed");
            }

            TADDS(exec1Tile, scaledTile, 2.0f);
            SyncNotifyMessage notice{};
            if (PTORecvMessage(
                    msgbId, notice, [&](const SyncNotifyMessage& m) { return m.matches(&counter); },
                    MsgWaitPolicy::WaitEvent) != LINX_MSGB_OK) {
                throw std::runtime_error("PTORecvMessage failed");
            }

            TLOAD(peerTile, peerSrc);
            TADD(outTile, exec1Tile, peerTile);
            TSTORE(finalDst, outTile);
        },
        cfg);

    // For either core and either tid in {0, 1}, local + peerTid (= 1 - tid) sums to:
    // (3.5 + 1 + 2) + (7.25 + 1) + tid + (1 - tid) = 15.75
    for (unsigned c = 0u; c < 2u; ++c) {
        for (unsigned t = 0u; t < 2u; ++t) {
            for (float v : coreOutputs[c][t]) {
                if (std::fabs(v - 15.75f) > 1e-5f) {
                    return 1;
                }
            }
        }
    }
    return 0;
}
"""


def _run_checked(cmd: list[str], log_path: Path, timeout: int = 180) -> bool:
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        return proc.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default=None, help="C++20/23 compiler (auto-detected if omitted)")
    parser.add_argument("--cc", default=None, help="C11 compiler (derived from --compiler if omitted)")
    parser.add_argument("--output-dir", default=None, type=Path, help="Build/output directory")
    parser.add_argument(
        "--sanitize", action="store_true", help="Enable AddressSanitizer and UndefinedBehaviorSanitizer"
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    cxx = args.compiler or detect_bfloat16_cxx()
    if not cxx:
        print("No suitable C++20/23 compiler found", file=sys.stderr)
        return 1
    cc = args.cc or derive_cc_from_cxx(cxx) or "gcc"

    temp_ctx = None
    if args.output_dir is not None:
        out_dir = args.output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="linx_collective_")
        out_dir = Path(temp_ctx.name)

    try:
        cmake_dir = out_dir / "st_build"
        cmake_log = out_dir / "st_build.log"
        cmake_cmd = [
            "cmake",
            "-S",
            str(root / "tests" / "cpu" / "st"),
            "-B",
            str(cmake_dir),
            f"-DCMAKE_CXX_COMPILER={cxx}",
            f"-DCMAKE_C_COMPILER={cc}",
            "-DCMAKE_BUILD_TYPE=Release",
        ]
        if args.sanitize:
            san_flags = "-O1 -g1 -fsanitize=address,undefined -fno-omit-frame-pointer"
            cmake_cmd.extend(
                [
                    f"-DCMAKE_CXX_FLAGS={san_flags}",
                    f"-DCMAKE_C_FLAGS={san_flags}",
                    "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined",
                ]
            )

        checks: list[dict[str, object]] = []

        ok_cfg = _run_checked(cmake_cmd, cmake_log)
        ok_build = ok_cfg and _run_checked(
            ["cmake", "--build", str(cmake_dir), "--target", "linx_msgb", "linx_gqm_pubsub", "-j", "8"], cmake_log
        )
        if not ok_build:
            print(cmake_log.read_text(errors="replace")[-3000:], flush=True)
            return 1

        for target in ("linx_msgb", "linx_gqm_pubsub"):
            run_log = out_dir / f"{target}.log"
            passed = _run_checked([str(cmake_dir / "bin" / target)], run_log, timeout=90)
            if not passed:
                print(run_log.read_text(errors="replace")[-2000:], flush=True)
            print(target, "PASS" if passed else "FAIL", flush=True)
            checks.append({"name": target, "passed": passed})

        # If PR #2202's Linx PTO-C headers are present, also validate PTO_CPU_SIM_TARGET_LINX directly.
        has_linx_target = (root / "include" / "pto" / "cpu" / "linx" / "pto_tile.hpp").exists()
        if has_linx_target:
            probe_cpp = out_dir / "linx_target_collective_probe.cpp"
            probe_bin = out_dir / "linx_target_collective_probe"
            probe_log = out_dir / "linx_target_collective_probe.log"
            probe_cpp.write_text(_LINX_TARGET_COLLECTIVE_SOURCE, encoding="utf-8")

            compile_cmd = [
                cxx,
                "-std=c++23",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-D__CPU_SIM",
                "-DPTO_CPU_SIM_TARGET_LINX",
                f"-I{root / 'include'}",
                f"-I{root / 'include' / 'common'}",
            ]
            if args.sanitize:
                compile_cmd.extend(["-O1", "-g1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"])
            compile_cmd.extend([str(probe_cpp), "-o", str(probe_bin)])

            passed = _run_checked(compile_cmd, probe_log) and _run_checked([str(probe_bin)], probe_log, timeout=90)
            if not passed:
                print(probe_log.read_text(errors="replace")[-2000:], flush=True)
            print("linx_target_collective_probe", "PASS" if passed else "FAIL", flush=True)
            checks.append({"name": "linx_target_collective_probe", "passed": passed})

        overall = all(bool(item["passed"]) for item in checks)
        if args.output_dir is not None:
            (out_dir / "result.json").write_text(
                json.dumps(
                    {"passed": overall, "has_linx_target": has_linx_target, "cxx": cxx, "cc": cc, "checks": checks},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return 0 if overall else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
