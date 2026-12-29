#!/usr/bin/env python3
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

"""Host checks for ambiguous correctness records in a single run."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from summarize_run import parse_correctness


class RunVerdictTests(unittest.TestCase):
    def test_single_verdict(self):
        passed = "Implementation correctness: PASS (mathematical and device references)"
        failed = "Implementation correctness: FAIL"
        cases = [
            (passed, True),
            (failed, False),
            (passed + "\n" + failed, False),
            (failed + "\n" + passed, False),
            (passed + "\n" + passed, False),
            ("expected " + passed, False),
            ("Implementation correctness: PASSED", False),
            ("Implementation correctness:\nPASS", False),
            ("", False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for text, expected in cases:
                with self.subTest(log=text):
                    (root / "stdout.log").write_text(text + "\n", encoding="utf-8")
                    summary = parse_correctness(root, None)
                    self.assertEqual(summary["implementation_pass"], expected)


if __name__ == "__main__":
    unittest.main()
