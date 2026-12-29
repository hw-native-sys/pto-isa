#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
from collections import defaultdict
import json
from pathlib import Path


def needs_check(case):
    return bool(case.get("numeric") or case.get("embedded") or case.get("suite") == "kernel/QLI")


def native_coverage(cases, records):
    """Check a complete paired run without treating an empty gfrun baseline as success."""
    upstream = defaultdict(list)
    cpu = {}
    required, failures = [], []
    for record in records:
        key = record["case"]
        if record["route"] == "upstream":
            upstream[key].append(record)
        elif key in cpu:
            failures.append(f"{key}: DUPLICATE_CPU")
        else:
            cpu[key] = record
    for case in cases:
        key = case["id"]
        if key not in cpu or key not in upstream:
            failures.append(f"{key}: MISSING")
            continue
        # A later failure or run-only result cannot weaken an earlier numeric pass.
        passed = [r for r in upstream[key] if r["status"] in {"NUMERIC_PASS", "RUN_OK_UNCHECKED"}]
        if not passed:
            continue
        required.append(key)
        status = cpu[key]["status"]
        checked = [r for r in passed if r["status"] == "NUMERIC_PASS"]
        if status != "NUMERIC_PASS" and (needs_check(case) or checked or status != "RUN_OK_UNCHECKED"):
            failures.append(f"{key} cpu: {status}")
        elif not case.get("embedded") and any(
            not r.get("input_hashes") or cpu[key].get("input_hashes") != r["input_hashes"] for r in checked
        ):
            failures.append(f"{key}: INPUT_MISMATCH")
    if not required:
        failures.append("No passing native configurations")
    return required, failures


def compare_reports(cpu, baselines):
    """Match a CPU report against one or more gfrun runs of the same suite."""
    cases = {case["id"]: case for case in cpu["cases"]}
    source = cpu["provenance"]["benchmark_source_sha256"]

    def select(report, route):
        if not source or source != report["provenance"]["benchmark_source_sha256"]:
            raise ValueError("Benchmark source mismatch")
        declared = report["cases"]
        for case in declared:
            if cases.get(case["id"]) != case:
                raise ValueError(f"Case definition mismatch: {case['id']}")
        records = [record for record in report["records"] if record["route"] == route]
        if sorted(record["case"] for record in records) != sorted(case["id"] for case in declared):
            raise ValueError(f"Incomplete or duplicate {route} records")
        return records

    records = select(cpu, "cpu")
    for baseline in baselines:
        records.extend(select(baseline, "upstream"))
    return native_coverage(cpu["cases"], records)


def failed_results(cases, records, routes):
    """Require complete results and validate every requested CPU configuration."""
    by_key = {(record["case"], record["route"]): record["status"] for record in records}
    failures = []
    for case in cases:
        good = {"NUMERIC_PASS"} if needs_check(case) else {"RUN_OK_UNCHECKED", "NUMERIC_PASS"}
        for route in routes:
            status = by_key.get((case["id"], route))
            # A paired run records known upstream failures for comparison, but
            # they never exempt CPU failures. Standalone upstream runs are strict.
            if status is None or ((route == "cpu" or routes == ["upstream"]) and status not in good):
                failures.append(f"{case['id']} {route}: {status or 'MISSING'}")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the union of gfrun passes for a single suite")
    parser.add_argument("--cpu", type=Path, required=True, help="CPU results.json")
    parser.add_argument("--native", type=Path, nargs="+", required=True, help="One or more upstream results.json files")
    args = parser.parse_args()
    try:
        required, failures = compare_reports(
            json.loads(args.cpu.read_text()), (json.loads(path.read_text()) for path in args.native)
        )
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(count=len(required), required=required, failures=failures), indent=2))
    raise SystemExit(int(bool(failures)))
