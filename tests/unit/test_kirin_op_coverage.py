# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

"""Exercise the coverage validator with actual supported-platform files."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "validate_op_coverage.py"
SPEC = importlib.util.spec_from_file_location("op_coverage_kirin", SOURCE)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)

KIRIN_PLATFORMS = ["kirinX90", "kirin9050"]
EXISTING_PLATFORMS = [("a3", "a2a3"), ("a5", "a5"), ("kirin9030", "kirin9030")]


class KirinOpCoverageTest(unittest.TestCase):
    def new_project(self):
        original = os.getcwd()
        temporary = tempfile.TemporaryDirectory(prefix="pto-op-coverage-")
        self.addCleanup(temporary.cleanup)
        self.addCleanup(os.chdir, original)
        self.root = Path(temporary.name)
        os.chdir(self.root)

    def create_case(self, platform, operation):
        directory = self.root / "tests/npu" / platform / "src/st/testcase" / operation
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")

    def create_script(self, platform, operation):
        path = self.root / "tests/run_st.sh"
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"python3 tests/script/run_st.py -w -v {platform} -t {operation}\n", encoding="utf-8")
        return path

    def test_missing_supported_kirin_operation_is_reported(self):
        for platform in KIRIN_PLATFORMS:
            with self.subTest(platform=platform):
                self.new_project()
                self.create_case(platform, "tmissing")
                script = self.create_script(platform, "tcovered")
                self.assertEqual(validator.check_missing_ops(str(script)), {platform: ["tmissing"]})

    def test_covered_supported_kirin_operation_is_accepted(self):
        for platform in KIRIN_PLATFORMS:
            with self.subTest(platform=platform):
                self.new_project()
                self.create_case(platform, "tcovered")
                script = self.create_script(platform, "tcovered")
                self.assertEqual(validator.check_missing_ops(str(script)), {})

    def test_existing_platform_coverage_is_preserved(self):
        for platform, directory in EXISTING_PLATFORMS:
            with self.subTest(platform=platform):
                self.new_project()
                self.create_case(directory, "tmissing")
                script = self.create_script(platform, "tcovered")
                self.assertEqual(validator.check_missing_ops(str(script)), {platform: ["tmissing"]})

    def test_cli_exit_matches_supported_kirin_coverage(self):
        for platform in KIRIN_PLATFORMS:
            for covered in (True, False):
                with self.subTest(platform=platform, covered=covered):
                    self.new_project()
                    self.create_case(platform, "tcovered" if covered else "tmissing")
                    self.create_script(platform, "tcovered")
                    # Execute the complete current production script in a real project fixture.
                    script = self.root / "tests/validate_op_coverage.py"
                    shutil.copyfile(SOURCE, script)
                    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 0 if covered else 1, result.stdout + result.stderr)
                    self.assertEqual("All operations are covered!" in result.stdout, covered)
                    if not covered:
                        self.assertIn(platform.upper(), result.stdout)
                        self.assertIn("tmissing", result.stdout)


if __name__ == "__main__":
    unittest.main()
