#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile and run the Linx PTO-C host contract fixtures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
from standalone_compiler import assess_compiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--aggregate-context", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    assessment = assess_compiler(args.compiler, output, root)

    def save(status, reason, checks):
        (output / "result.json").write_text(
            json.dumps(
                dict(status=status, passed=status == "passed", reason=reason, checks=checks, compiler=assessment),
                indent=2,
            )
            + "\n"
        )

    if assessment["status"] != "supported":
        skip = args.aggregate_context and assessment["status"] == "unsupported"
        save("skipped" if skip else "failed", assessment["reason"], [])
        return 0 if skip else 1
    flags = [
        args.compiler,
        "-std=c++20",
        "-O2",
        "-ffp-contract=off",
        "-pthread",
        "-D__CPU_SIM",
        "-DPTO_CPU_SIM_TARGET_LINX",
        "-I" + str(root / "include"),
    ]
    sources = Path(__file__).parent / "linx"

    def check(item):
        source, negative = item
        name = source.stem + (str(negative) if negative else "")
        cmd = [*flags, str(source)]
        cmd.extend(["-fsyntax-only", f"-DLINX_NEGATIVE={negative}"] if negative else ["-o", str(output / name)])
        with (output / (name + ".log")).open("w") as log:
            build = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
            passed = build.returncode == 1 if negative else build.returncode == 0
            if passed and not negative:
                passed = (
                    subprocess.run([output / name], stdout=log, stderr=subprocess.STDOUT, timeout=45).returncode == 0
                )
        if not passed:
            print((output / (name + ".log")).read_text(errors="replace")[-2000:], flush=True)
        print(name, "PASS" if passed else "FAIL", flush=True)
        return dict(name=name, passed=passed, argv=cmd)

    items = [(p, 0) for p in sorted(sources.glob("*.cpp")) if p.stem != "negative"] + [
        (sources / "negative.cpp", i) for i in range(1, 10)
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        checks = list(pool.map(check, items))
    ok = all(item["passed"] for item in checks)
    save("passed" if ok else "failed", "", checks)
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
