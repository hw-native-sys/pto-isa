# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

"""Check that commented-out commands are not counted as operation coverage."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "validate_op_coverage.py"
SPEC = importlib.util.spec_from_file_location("op_coverage_comments", SOURCE)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


class CommentedOpCoverageTest(unittest.TestCase):
    def detect(self, text: str):  # noqa: ANN201 - test helper
        with tempfile.TemporaryDirectory(prefix="pto-op-coverage-") as temporary:
            script = Path(temporary) / "run_st.sh"
            script.write_text(text, encoding="utf-8")
            return validator.get_ops_in_script(str(script), "a3")

    def test_full_line_comment_is_ignored(self):
        ops = self.detect(
            "# python3 tests/script/run_st.py -w -v a3 -t tdisabled\n"
            "python3 tests/script/run_st.py -w -v a3 -t tactive\n"
        )
        self.assertEqual(ops, {"tactive"})

    def test_indented_and_tab_comments_are_ignored(self):
        ops = self.detect(
            "    # python3 tests/script/run_st.py -w -v a3 -t tspaces\n"
            "\t# python3 tests/script/run_st.py -w -v a3 -t ttab\n"
            "python3 tests/script/run_st.py -w -v a3 -t tactive\n"
        )
        self.assertEqual(ops, {"tactive"})

    def test_active_commands_for_other_versions_are_not_mixed_in(self):
        ops = self.detect(
            "# python3 tests/script/run_st.py -w -v a3 -t tdisabled\n"
            "python3 tests/script/run_st.py -w -v a3 -t tactive\n"
            "python3 tests/script/run_st.py -w -v a5 -t tother\n"
        )
        self.assertEqual(ops, {"tactive"})


if __name__ == "__main__":
    unittest.main()
