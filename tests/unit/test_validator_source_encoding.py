# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run source validators under a non-UTF-8 default file encoding."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SOURCE_DIR = Path(__file__).resolve().parents[1]


class TestValidatorSourceEncoding(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pto-validator-encoding-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tests = self.root / "tests"
        self.tests.mkdir()
        for name in ("validate_op_coverage.py", "validate_testcase_names.py"):
            self.write_text(self.tests / name, (SOURCE_DIR / name).read_text(encoding="utf-8"))
        self.testcase = self.tests / "npu" / "a2a3" / "src" / "st" / "testcase" / "tadd"
        self.testcase.mkdir(parents=True)
        self.env = os.environ.copy()
        self.env.update(PYTHONUTF8="0", PYTHONCOERCECLOCALE="0", LC_ALL="C", LANG="C", PYTHONIOENCODING="utf-8")
        probe = subprocess.run(
            [sys.executable, "-c", "import locale; print(locale.getpreferredencoding(False))"],
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        if probe.stdout.strip().lower().replace("-", "") == "utf8":
            self.skipTest("This interpreter cannot select a non-UTF-8 default encoding")

    @staticmethod
    def write_text(path, content):
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)

    def write_inputs(self, shell_comment=False, cpp_comment=False, case="case1", include_command=True):
        shell = "#!/bin/sh\n" + ("# 所有测试\n" if shell_comment else "")
        if include_command:
            shell += f"python3 tests/script/run_st.py -v a3 -t tadd -g TADDTest.{case}\n"
        cpp = ("// 所有测试\n" if cpp_comment else "") + "TEST_F(TADDTest, case1) {}\n"
        self.write_text(self.tests / "run_st.sh", shell)
        self.write_text(self.testcase / "main.cpp", cpp)

    def run_cli(self, name):
        result = subprocess.run(
            [sys.executable, str(self.tests / name)],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
            check=False,
        )
        self.assertEqual(result.stderr, "", result.stderr)
        return result

    def test_coverage_accepts_utf8_shell_comments(self):
        self.write_inputs(shell_comment=True)
        result = self.run_cli("validate_op_coverage.py")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("All operations are covered!", result.stdout)

    def test_case_validator_accepts_utf8_shell_comments(self):
        self.write_inputs(shell_comment=True)
        result = self.run_cli("validate_testcase_names.py")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("All test cases are valid!", result.stdout)

    def test_case_validator_accepts_utf8_cpp_comments(self):
        self.write_inputs(cpp_comment=True)
        result = self.run_cli("validate_testcase_names.py")
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("All test cases are valid!", result.stdout)

    def test_coverage_still_rejects_missing_operations(self):
        self.write_inputs(shell_comment=True, include_command=False)
        result = self.run_cli("validate_op_coverage.py")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("Found 1 missing operations", result.stdout)

    def test_case_validator_still_rejects_missing_cases(self):
        self.write_inputs(shell_comment=True, cpp_comment=True, case="missing")
        result = self.run_cli("validate_testcase_names.py")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("Total issues found: 1", result.stdout)


if __name__ == "__main__":
    unittest.main()
