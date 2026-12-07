#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Audit the Linx base instruction API and compile its published PTO-C examples."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path, help="PTO-C source checkout")
    parser.add_argument("--compiler", default="g++")
    args = parser.parse_args()
    docs = args.spec / "reference"
    ledger = json.loads((docs / "TileOpContractLedger.json").read_text())["overloads"]
    operations = {line.split("\t")[0] for line in (docs / "encoding.tsv").read_text().splitlines() if line}
    overloads = [row for row in ledger if row["op"] in operations]
    include = Path(__file__).resolve().parents[2] / "include"
    defs = "".join(
        (include / "pto/cpu/linx" / f"{family}.hpp").read_text() for family in ("matrix", "vector", "memory")
    )
    defs = re.sub(r"/\*.*?\*/|//[^\n]*", "", defs, flags=re.S)
    compact = re.sub(r"\s+", "", defs)
    expected = Counter(row["op"] for row in overloads)
    if set(expected) != operations:
        raise ValueError("The base encoding table and public overload ledger disagree")
    for name in sorted({row["op"] for row in ledger}):
        count = expected[name]
        definitions = len(re.findall(r"\b" + name + r"\s*\(", defs))
        if definitions != count:
            raise ValueError(f"{name}: expected {count} definitions, found {definitions}")
    for row in overloads:
        signature = re.sub(r"\s+", "", row["signature"]).removesuffix(";")
        if signature + "{" not in compact:
            raise ValueError(f"missing signature {row['signature']}")
    examples = []
    unsupported = {row["op"] for row in ledger} - operations
    for page in sorted((docs / "TileOpReference").glob("*.md")):
        if page.stem in unsupported:
            continue
        for ordinal, code in enumerate(re.findall(r"```cpp\n(.*?)```", page.read_text(), re.S)):
            if "{" not in code or (
                "#include <common/pto_tileop.hpp>" not in code and not re.search(r"(?:void|int)\s+[a-z_]\w*\s*\(", code)
            ):
                continue
            body = re.sub(r"^#include[^\n]*", "", code, flags=re.M)
            examples.append(
                f'namespace example_{page.stem}_{ordinal} {{\n#line 1 "{page.stem}_{ordinal}.cpp"\n{body}\n}}\n'
            )
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "examples.cpp"
        source.write_text("#include <pto/pto-inst.hpp>\nusing namespace pto;\n" + "".join(examples))
        subprocess.run(
            [
                args.compiler,
                "-std=c++20",
                "-pthread",
                "-D__CPU_SIM",
                "-DPTO_CPU_SIM_TARGET_LINX",
                "-I" + str(include),
                "-fsyntax-only",
                str(source),
            ],
            check=True,
        )
    print(f"{len(expected)} operations, {len(overloads)} overloads, {len(examples)} example blocks compiled")


if __name__ == "__main__":
    main()
