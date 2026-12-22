# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CLI regression tests for the ISA consistency check's manifest selection."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOLS = Path(__file__).resolve().parents[1]


class ManifestSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="isa check ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for directory in ("docs/tools", "docs/isa", "docs/figures/isa", "include/pto/common"):
            (self.root / directory).mkdir(parents=True)
        for name in ("check_isa_consistency.py", "gen_isa_indexes.py"):
            shutil.copyfile(TOOLS / name, self.root / "docs/tools" / name)
        self.default_manifest = self.root / "docs/isa/manifest.yaml"
        self.custom_manifest = self.root / "custom manifest.json"
        self.write_manifest(self.default_manifest, "TADD")
        self.write_manifest(self.custom_manifest, "TADD")
        (self.root / "include/pto/common/pto_instr.hpp").write_text("PTO_INST void TADD();\n", encoding="utf-8")
        page = "../figures/isa/TADD.svg\n### IR Level 1 (SSA)\n### IR Level 2 (DPS)\n"
        (self.root / "docs/isa/TADD.md").write_text(page, encoding="utf-8")
        (self.root / "docs/isa/TADD_zh.md").write_text(page, encoding="utf-8")
        (self.root / "docs/figures/isa/TADD.svg").write_text("<svg/>\n", encoding="utf-8")

    @staticmethod
    def write_manifest(path, name):
        entry = {"instruction": name, "category": "Elementwise (Tile-Tile)", "summary_en": name, "summary_zh": name}
        path.write_text(json.dumps({"instructions": [entry]}), encoding="utf-8")

    def run_tool(self, name, *args):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        return subprocess.run(
            [sys.executable, str(self.root / "docs/tools" / name), *map(str, args)],
            cwd=self.root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            check=False,
        )

    def generate_index(self, manifest=None):
        args = ("--manifest", manifest) if manifest else ()
        result = self.run_tool("gen_isa_indexes.py", *args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_default_manifest_succeeds(self):
        self.generate_index()
        result = self.run_tool("check_isa_consistency.py")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ISA consistency check passed", result.stdout)

    def test_custom_manifest_with_spaces_checks_its_own_indexes(self):
        self.write_manifest(self.default_manifest, "TABS")
        self.generate_index(self.custom_manifest)
        result = self.run_tool("check_isa_consistency.py", "--manifest", self.custom_manifest)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_custom_manifest_rejects_default_manifest_indexes(self):
        self.write_manifest(self.default_manifest, "TABS")
        self.generate_index()
        result = self.run_tool("check_isa_consistency.py", "--manifest", self.custom_manifest)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("index check failed", result.stdout)
        self.assertIn("out of date", result.stdout)

    def test_index_subprocess_failure_is_reported(self):
        self.generate_index()
        (self.root / "docs/tools/gen_isa_indexes.py").unlink()
        result = self.run_tool("check_isa_consistency.py", "--manifest", self.custom_manifest)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("index check failed", result.stdout)


if __name__ == "__main__":
    unittest.main()
