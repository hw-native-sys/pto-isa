# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

"""Validate literal and batched shell references without building NPU tests."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "validate_testcase_names.py"
SPEC = importlib.util.spec_from_file_location("testcase_names_batch", SOURCE)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)

HELPER = """_batch_run() {
    _tc="$1"; _slot="$2"; _filter="$3"
    python3 tests/script/run_st.py $ARGS -w -v a5 -t ${_tc} -g "${_filter}"
}
"""


class BatchReferenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pto-testcase-names-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        testcase = self.root / "testcase" / "tneg"
        testcase.mkdir(parents=True)
        (testcase / "main.cpp").write_text(
            "TEST_F(TNEGTest, case_ok) {}\nTEST_F(TNEGTest, case_second) {}\n",
            encoding="utf-8",
        )
        mapping = mock.patch.dict(validator.VERSION_PATHS, {"a5": str(self.root / "testcase")})
        mapping.start()
        self.addCleanup(mapping.stop)
        self.script = self.root / "run_st.sh"

    def check(self, text):
        self.script.write_text(text, encoding="utf-8")
        return validator.check_script(str(self.script))

    def test_literal_reference_still_passes(self):
        self.assertEqual(self.check("python3 run_st.py -v a5 -t tneg -g TNEGTest.case_ok\n"), [])

    def test_missing_literal_reference_still_fails(self):
        issues = self.check("python3 run_st.py -v a5 -t tneg -g TNEGTest.missing\n")
        self.assertEqual([issue["testcase"] for issue in issues], ["TNEGTest.missing"])

    def test_batch_checks_each_colon_separated_case(self):
        text = HELPER + (
            "_batch_run tneg $((_batch_idx % _SLOTS)) \\\n"
            '    "TNEGTest.case_ok:TNEGTest.case_second" &\n'
        )
        self.assertEqual(self.check(text), [])
        refs = validator.extract_test_refs_from_script(str(self.script))
        self.assertEqual({ref[2] for ref in refs}, {"TNEGTest.case_ok", "TNEGTest.case_second"})

    def test_missing_batch_reference_is_reported(self):
        issues = self.check(HELPER + '_batch_run tneg 0 "TNEGTest.case_ok:TNEGTest.missing" &\n')
        self.assertEqual([issue["testcase"] for issue in issues], ["TNEGTest.missing"])

    def test_unexpandable_invocation_keeps_placeholder(self):
        text = HELPER + (
            '_batch_run tneg 0 "TNEGTest.case_ok" &\n'
            "_batch_run tneg 1 $unknown_filter &\n"
        )
        issues = self.check(text)
        self.assertEqual([issue["testname"] for issue in issues], ["${_tc}"])

    def test_real_script_expands_all_batch_calls(self):
        refs = validator.extract_test_refs_from_script(str(SOURCE.parent / "run_st.sh"))
        self.assertNotIn(("a5", "${_tc}", '"${_filter}"'), refs)
        self.assertFalse([ref for ref in refs if ref[1].startswith("${")])
        self.assertGreater(len(refs), 80)


if __name__ == "__main__":
    unittest.main()
