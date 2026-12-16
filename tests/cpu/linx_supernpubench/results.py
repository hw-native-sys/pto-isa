#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


def failed_results(cases, records, routes):
    """Require complete results and validate every requested CPU configuration."""
    by_key = {(record["case"], record["route"]): record["status"] for record in records}
    failures = []
    for case in cases:
        good = {"NUMERIC_PASS"} if case.get("numeric") else {"RUN_OK_UNCHECKED", "NUMERIC_PASS"}
        for route in routes:
            status = by_key.get((case["id"], route))
            # A paired run records known upstream failures for comparison, but
            # they never exempt CPU failures. Standalone upstream runs are strict.
            if status is None or ((route == "cpu" or routes == ["upstream"]) and status not in good):
                failures.append(f"{case['id']} {route}: {status or 'MISSING'}")
    return failures
