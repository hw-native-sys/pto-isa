#!/usr/bin/env python3
# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------
"""Generate CCU fusion plans and lower explicit AIV call sites."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import List, NamedTuple

OPS = {"TREDUCE": "Reduce", "TBROADCAST": "Broadcast", "TGATHER": "Gather", "TSCATTER": "Scatter"}
P2P_OPS = {
    name: name
    for name in ("TPUT", "TGET", "TPUT_ASYNC", "TGET_ASYNC", "TPUT_ASYNC_NOTIFY", "TNOTIFY", "TWAIT", "TTEST")
}
CCU_OPS = {**OPS, **P2P_OPS}
CCU_ENGINE = r"(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)*CollEngine\s*::\s*CCU"
CCU_TEMPLATE = re.compile(rf"<\s*{CCU_ENGINE}\s*[,>]")
NO_UPSTREAM = "pto::comm::kCcuNoUpstreamEvent"
WRAPPERS = {"CcuFusionEdge"}
CCU_ANNOTATE = re.compile(r'\[\[\s*clang\s*::\s*annotate\s*\(\s*"pto_ccu"\s*\)\s*\]\]')
AICORE_QUALIFIER = r"(?:__aicore__|AICORE|__attribute__\s*\(\s*\(\s*cce_aicore\s*\)\s*\)|\[\s*aicore\s*\])"
CCU_DECLARATION = re.compile(
    rf"(?:\b__ccu__|{CCU_ANNOTATE.pattern})(?:\s+{AICORE_QUALIFIER})*\s+"
    rf"(?:(?:::)?pto::(?:comm::)?)?(CcuEvent|RecordEvent|bool|void)\s+(?P<name>[A-Za-z_]\w*)\s*\("
)
AIV_DECLARATION = re.compile(rf"\b__global__\s+{AICORE_QUALIFIER}\s+void\s+(?P<name>[A-Za-z_]\w*)\s*\(")
LINE_MARKER = re.compile(r'^#\s*(?:line\s+)?(\d+)\s+"((?:\\.|[^"\\])*)"')
GET_CONTEXT = r"(?<![\w:])(?:(?:::)?pto\s*::\s*comm\s*::\s*)?ccu\s*::\s*GetContext\s*\(\s*\)"


class ExplicitProgram(NamedTuple):
    name: str
    nodes: List[dict]
    views: list
    temporary_count: int
    compact: bool
    params: tuple = ()
    result: str = "CcuEvent"
    bounds: tuple = ()


class ExtractError(RuntimeError):
    pass


def preprocess(compiler, source, args, cwd):
    cmd = [compiler, *args, "-DPTO_CCU_EXTRACTING", "-E", str(source)]
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise ExtractError(f"{compiler} -xcce -E failed ({proc.returncode})")
    return proc.stdout


def _marker_path(match, cwd):
    raw = match[2].replace(r"\\", "\\").replace(r"\"", '"')
    if not raw or raw.startswith("<"):
        return None
    return raw if os.path.isabs(raw) else os.path.join(cwd, raw)


def write_depfile(depfile_path, target_output, preprocessed_texts, cwd):
    deps = set()
    for text in preprocessed_texts:
        for line in (text or "").splitlines():
            match = LINE_MARKER.match(line)
            path = _marker_path(match, cwd) if match else None
            if path and os.path.isfile(path):
                deps.add(os.path.realpath(path))

    def escape_depfile_path(path):
        return path.replace("$", "$$").replace(" ", r"\ ")

    body = "".join(f" \\\n  {escape_depfile_path(dep)}" for dep in sorted(deps))
    Path(depfile_path).parent.mkdir(parents=True, exist_ok=True)
    Path(depfile_path).write_text(f"{escape_depfile_path(str(target_output))}:{body}\n")


def active_source_lines(preprocessed, source_path, cwd):
    target = os.path.realpath(source_path)
    in_source = False
    lineno = 1
    active = set()
    for line in preprocessed.splitlines():
        match = LINE_MARKER.match(line)
        if match:
            lineno = int(match[1])
            path = _marker_path(match, cwd)
            in_source = bool(path) and os.path.realpath(path) == target
            continue
        if in_source and line.strip():
            active.add(lineno)
        lineno += 1
    return active


def strip_line_markers(text):
    lines = []
    for line in text.splitlines(True):
        if line.startswith("#"):
            lines.append("\n" if line.endswith("\n") else "")
        else:
            lines.append(line)
    return "".join(lines)


def _skip_string(text, i):
    quote = text[i]
    i += 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == quote:
            return i + 1
        i += 1
    raise ExtractError("unterminated string in AIV function")


def _match_span(text, open_at, open_ch, close_ch, angle=False):
    depth = 0
    i = open_at
    while i < len(text):
        ch = text[i]
        if ch in "'\"":
            i = _skip_string(text, i)
            continue
        if angle and ch == ">" and i > 0 and text[i - 1] == "-":
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ExtractError(f"unbalanced '{open_ch}' in AIV function")


def function_bodies(text, name):
    bodies = []
    declaration = re.compile(rf"\b{re.escape(name)}\s*\(")
    start = 0
    while match := declaration.search(text, start):
        paren = match.end() - 1
        close_paren = _match_span(text, paren, "(", ")")
        k = close_paren + 1
        while k < len(text) and text[k].isspace():
            k += 1
        if k >= len(text) or text[k] != "{":
            start = match.end()
            continue
        close_brace = _match_span(text, k, "{", "}")
        bodies.append(text[k : close_brace + 1])
        start = close_brace + 1
    return bodies


def _binding_name(text, call_at):
    i = call_at
    while i > 0 and text[i - 1].isspace():
        i -= 1
    if i >= 2 and text[i - 2 : i] == "::":
        i -= 2
        while i > 0 and (text[i - 1].isalnum() or text[i - 1] in "_:"):
            i -= 1
        while i > 0 and text[i - 1].isspace():
            i -= 1
    if i > 0 and text[i - 1] in "({":
        i -= 1
        while i > 0 and text[i - 1].isspace():
            i -= 1
        end = i
        while i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"):
            i -= 1
        if text[i:end] not in WRAPPERS:
            return None
        while i > 0 and text[i - 1].isspace():
            i -= 1
    if i == 0 or text[i - 1] != "=":
        return None
    i -= 1
    while i > 0 and text[i - 1].isspace():
        i -= 1
    end = i
    while i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_"):
        i -= 1
    name = text[i:end]
    if not name or name in {"auto", "const"}:
        return None
    return name


def _split_args(arg_text):
    args = []
    start = 0
    paren = bracket = brace = angle = 0
    i = 0
    while i < len(arg_text):
        ch = arg_text[i]
        if ch in "'\"":
            i = _skip_string(arg_text, i)
            continue
        if ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        elif ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
        elif ch == "<":
            angle += 1
        elif ch == ">":
            if i == 0 or arg_text[i - 1] != "-":
                angle = max(0, angle - 1)
        elif ch == "," and paren == bracket == brace == angle == 0:
            args.append(arg_text[start:i].strip())
            start = i + 1
        i += 1
    tail = arg_text[start:].strip()
    if tail:
        args.append(tail)
    return args


_PATH = r"[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*"


def _event_paths(expr):
    expr = "".join(expr.split())
    if not expr or not re.fullmatch(_PATH, expr):
        return []
    paths = [expr]
    if expr.endswith(".event"):
        paths.append(expr[: -len(".event")])
    else:
        paths.append(expr + ".event")
    return paths


def _calls_in(body):
    calls = []
    i = 0
    while i < len(body):
        if body[i] in "'\"":
            i = _skip_string(body, i)
            continue
        if not (body[i].isalpha() or body[i] == "_"):
            i += 1
            continue
        j = i + 1
        while j < len(body) and (body[j].isalnum() or body[j] == "_"):
            j += 1
        name = body[i:j]
        if not re.fullmatch(r"T[A-Z][A-Z0-9_]*", name) or (i > 0 and (body[i - 1].isalnum() or body[i - 1] == "_")):
            i = j
            continue
        k = j
        while k < len(body) and body[k].isspace():
            k += 1
        if not CCU_TEMPLATE.match(body, k):
            i = j
            continue
        close_angle = _match_span(body, k, "<", ">", angle=True)
        p = close_angle + 1
        while p < len(body) and body[p].isspace():
            p += 1
        if p >= len(body) or body[p] != "(":
            i = j
            continue
        if name not in CCU_OPS:
            raise ExtractError(f"unsupported CCU instruction {name}")
        close_paren = _match_span(body, p, "(", ")")
        arg_text = body[p + 1 : close_paren]
        calls.append({"op": CCU_OPS[name], "bind": _binding_name(body, i), "args": _split_args(arg_text), "at": i})
        i = close_paren + 1
    return calls


def _assignments(body):
    """Field copies and brace captures, e.g. state.ready = state.reduce and state.reduce = {event, ...}."""
    import re

    found = []
    i = 0
    paren = 0
    while i < len(body):
        if body[i] in "'\"":
            i = _skip_string(body, i)
            continue
        if body[i] == "(":
            paren += 1
        elif body[i] == ")" and paren:
            paren -= 1
        elif (
            paren == 0
            and body[i] == "="
            and (i == 0 or body[i - 1] not in "!<>=&|+-")
            and (i + 1 >= len(body) or body[i + 1] != "=")
        ):
            left = i - 1
            while left >= 0 and body[left].isspace():
                left -= 1
            end = left + 1
            while left >= 0 and (body[left].isalnum() or body[left] in "_."):
                left -= 1
            lhs = body[left + 1 : end]
            right = i + 1
            while right < len(body) and body[right].isspace():
                right += 1
            if re.fullmatch(_PATH, lhs) and right < len(body):
                if body[right] == "{":
                    close = _match_span(body, right, "{", "}")
                    inner = _split_args(body[right + 1 : close])
                    if inner and re.fullmatch(r"[A-Za-z_][\w]*", inner[0].strip()):
                        found.append({"at": i, "dst": lhs, "src": inner[0].strip(), "kind": "brace"})
                    i = close + 1
                    continue
                match = re.match(_PATH, body[right:])
                if match:
                    found.append({"at": i, "dst": lhs, "src": match.group(0), "kind": "copy"})
        i += 1
    return found


def _remember(aliases, path, node):
    aliases[path] = node
    if path.endswith(".event"):
        aliases[path[: -len(".event")]] = node
    else:
        aliases[path + ".event"] = node


def _lookup(aliases, expr):
    for path in _event_paths(expr):
        if path in aliases:
            return aliases[path]
    return None


def _order_nodes(nodes):
    count = len(nodes)
    indegree = [0] * count
    succ = [[] for _ in nodes]
    for index, node in enumerate(nodes):
        src = node["event_in"]
        if src is None:
            continue
        if src < 0 or src >= count:
            raise ExtractError("dangling event")
        succ[src].append(index)
        indegree[index] += 1
    ready = [index for index in range(count) if indegree[index] == 0]
    ordered = []
    while ready:
        ready.sort()
        node = ready.pop(0)
        ordered.append(node)
        for consumer in succ[node]:
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
    if len(ordered) != count:
        raise ExtractError("cycle")
    remap = {old: new for new, old in enumerate(ordered)}
    result = []
    for old in ordered:
        node = dict(nodes[old])
        if node["event_in"] is not None:
            node["event_in"] = remap[node["event_in"]]
        result.append(node)
    return result


def schedule_from_calls(body):
    calls = _calls_in(body)
    if not calls:
        raise ExtractError("function has no TXX<CollEngine::CCU> call")
    for call in calls:
        if call["op"] in P2P_OPS:
            raise ExtractError(f"{call['op']}<CollEngine::CCU> requires a point-to-point mission")
    items = [("call", call) for call in calls] + [("assign", item) for item in _assignments(body)]
    items.sort(key=lambda item: item[1]["at"])

    aliases = {}
    nodes = []
    bind_node = {}
    copies = []
    placed = {}

    for kind, item in items:
        if kind == "assign":
            source = _lookup(aliases, item["src"])
            if item["kind"] == "copy":
                copies.append((item["dst"], item["src"]))
            if source is not None:
                _remember(aliases, item["dst"], source)
            continue
        producers = []
        for arg in item["args"]:
            source = _lookup(aliases, arg)
            if source is not None:
                producers.append(source)
        producers = list(dict.fromkeys(producers))
        if item["bind"] and item["bind"] in bind_node and not producers:
            previous = nodes[bind_node[item["bind"]]]
            if previous["op"] != item["op"]:
                pass
            else:
                placed[id(item)] = bind_node[item["bind"]]
                continue
        if len(producers) > 1:
            raise ExtractError(f"{item['op']} consumes {len(producers)} upstream events")
        node = {
            "op": item["op"],
            "bind": item["bind"],
            "args": item["args"],
            "event_in": producers[0] if producers else None,
        }
        index = len(nodes)
        nodes.append(node)
        placed[id(item)] = index
        if item["bind"]:
            if node["event_in"] == index:
                raise ExtractError(f"{item['op']} consumes its own event")
            bind_node[item["bind"]] = index
            _remember(aliases, item["bind"], index)

    changed = True
    while changed:
        changed = False
        for dst, src in copies:
            source = _lookup(aliases, src)
            if source is not None and _lookup(aliases, dst) != source:
                _remember(aliases, dst, source)
                changed = True

    for call in calls:
        index = placed.get(id(call))
        if index is None:
            continue
        producers = []
        for arg in call["args"]:
            source = _lookup(aliases, arg)
            if source is not None and source != index:
                producers.append(source)
        producers = list(dict.fromkeys(producers))
        if len(producers) > 1:
            raise ExtractError(f"{call['op']} consumes {len(producers)} upstream events")
        if producers:
            nodes[index]["event_in"] = producers[0]
    return _order_nodes(nodes)


def extract_schedule(preprocessed, function):
    text = strip_line_markers(preprocessed)
    bodies = function_bodies(text, function)
    if not bodies:
        raise ExtractError(f"preprocessed kernel has no definition of {function}")
    schedules = [schedule_from_calls(body) for body in bodies]
    first = [(node["op"], node["event_in"]) for node in schedules[0]]
    for other in schedules[1:]:
        if [(node["op"], node["event_in"]) for node in other] != first:
            raise ExtractError(f"-xcce -E produced two different copies of {function}")
    return schedules[0]


STAGE_TYPE = {
    "Reduce": "CcuReduceStage",
    "Broadcast": "CcuBroadcastStage",
    "Gather": "CcuGatherStage",
    "Scatter": "CcuScatterStage",
}


def cpp_function_name(function):
    """overlap_aiv -> OverlapAivCcuFunction"""
    parts = [p for p in function.replace("-", "_").split("_") if p]
    if not parts:
        return "DiscoveredCcuFunction"
    return "".join(p[:1].upper() + p[1:] for p in parts) + "CcuFunction"


def render_stage_types(nodes):
    stage_types = []
    for node in nodes:
        if "route" in node:
            stage_types.append(f"pto::comm::ccu::CcuRoutedStage<pto::comm::CcuFusionOpKind::{node['op']}>")
            continue
        if node["op"] not in STAGE_TYPE:
            raise ExtractError(f"no default CcuFusion stage for {node['op']}")
        stage_types.append(f"pto::comm::ccu::{STAGE_TYPE[node['op']]}")
    return ",\n    ".join(stage_types)


def render_explicit_programs(programs, caller, has_p2p):
    declarations = []
    for program in programs:
        function = program.name
        nodes = program.nodes
        views = program.views
        temporary_count = program.temporary_count
        compact = program.compact
        stages = render_stage_types(nodes)
        rows = []
        for node in nodes:
            op = f"pto::comm::CcuFusionOpKind::{node['op']}"
            root = "pto::comm::ccu::kCcuLocalRoot" if node["root"] is None else f"{node['root']}u"
            event = NO_UPSTREAM if node["event_in"] is None else f"{node['event_in']}u"
            data = NO_UPSTREAM if node["data_in"] is None else f"{node['data_in']}u"
            rows.append(
                f"        {{{op}, {node['src']}u, {node['dst']}u, {root}, "
                f"{event}, {data}, HCCL_REDUCE_{node['reduce'].upper()}, {str(node['ms']).lower()}}},"
            )
        body = "\n".join(rows)
        declarations.append(f"""struct {cpp_function_name(function)} {{
    using Fusion = pto::comm::ccu::CcuFusion<
    {stages}>;
    inline static constexpr std::array<pto::comm::ccu::CcuProgramStage, {len(nodes)}> kStages{{{{
{body}
    }}}};
    static constexpr uint32_t kViewCount = {len(views)}u;
    static constexpr uint32_t kTemporaryCount = {temporary_count}u;
    static constexpr bool kCompact = {str(compact).lower()};
    static constexpr const char* kKernelName = "{function}";
}};""")
    body = "\n\n".join(declarations)
    missions = [f"pto::comm::ccu::detail::CcuCollectiveMission<{cpp_function_name(p.name)}>" for p in programs]
    if has_p2p:
        missions.append("pto::comm::ccu::detail::CcuP2pMission")
    mission_types = ",\n    ".join(missions)
    return f"""// Generated by tools/ccu/extract_ccu_fusion.py from Bisheng -E output.
#pragma once

#include "pto/comm/async/ccu/ccu_register.hpp"

namespace pto_ccu_generated {{
{body}

inline constexpr pto::comm::ccu::CcuKernel<
    {mission_types}> {caller}{{}};
}} // namespace pto_ccu_generated
"""


def render_header(function, nodes):
    stages = render_stage_types(nodes)
    rows = []
    for index, node in enumerate(nodes):
        event_in = NO_UPSTREAM if node["event_in"] is None else f"{node['event_in']}u"
        rows.append(f"    {{pto::comm::CcuFusionOpKind::{node['op']}, {index}u, {event_in}}},")
    body = "\n".join(rows)
    fn = cpp_function_name(function)
    return f"""/**
 * Generated from `{function}` by tools/ccu/extract_ccu_fusion.py.
 * Input is the -xcce preprocess of that function, taken before device codegen.
 *
 * Do not edit.
 */
#ifndef CCU_FUSION_SCHEDULE_HPP
#define CCU_FUSION_SCHEDULE_HPP

#include <cstddef>
#include <cstdint>
#include <utility>

#include "pto/comm/async/ccu/ccu_register.hpp"

struct CcuFusionCall {{
    pto::comm::CcuFusionOpKind op;
    uint32_t eventOut;
    uint32_t eventIn;
}};

inline constexpr CcuFusionCall kCcuFusionCalls[] = {{
{body}
}};

inline constexpr std::size_t kCcuFusionCallCount =
    sizeof(kCcuFusionCalls) / sizeof(kCcuFusionCalls[0]);

static_assert(kCcuFusionCallCount == {len(nodes)}u, "generated fusion schedule length");

using CcuDiscoveredFusion = pto::comm::ccu::CcuFusion<
    {stages}>;

using {fn} = CcuDiscoveredFusion;

#endif // CCU_FUSION_SCHEDULE_HPP
"""


def parse_header(text):
    nodes = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if "CcuFusionOpKind::" not in line:
            continue
        op = line.split("CcuFusionOpKind::", 1)[1].split(",", 1)[0].strip()
        event_in = None if "kCcuNoUpstreamEvent" in line else int(line.split(",")[-1].strip().rstrip("u}"))
        nodes.append({"op": op, "event_in": event_in})
    if not nodes:
        raise ExtractError("generated schedule has no calls")
    return nodes


def discover(nodes):
    if any(node["event_in"] == index for index, node in enumerate(nodes)):
        raise ExtractError("cycle")
    indegree = [0] * len(nodes)
    outdegree = [0] * len(nodes)
    succ = [[] for _ in nodes]
    for index, node in enumerate(nodes):
        if node["event_in"] is None:
            continue
        src = node["event_in"]
        if src < 0 or src >= len(nodes):
            raise ExtractError("dangling event")
        succ[src].append(index)
        indegree[index] += 1
        outdegree[src] += 1
    if any(indegree[i] > 1 or outdegree[i] > 1 for i in range(len(nodes))):
        raise ExtractError("fusion graph is not a chain")
    seen = [False] * len(nodes)
    missions = []
    for start in range(len(nodes)):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        component = []
        while stack:
            node = stack.pop()
            component.append(node)
            for other in range(len(nodes)):
                if seen[other]:
                    continue
                if other in succ[node] or node in succ[other]:
                    seen[other] = True
                    stack.append(other)
        component.sort()
        ready = [node for node in component if indegree[node] == 0]
        stages = []
        remaining = indegree[:]
        while ready:
            node = min(ready)
            ready.remove(node)
            stages.append(nodes[node]["op"])
            for consumer in succ[node]:
                remaining[consumer] -= 1
                if remaining[consumer] == 0:
                    ready.append(consumer)
        if len(stages) != len(component):
            raise ExtractError("cycle")
        missions.append(stages)
    return missions


def check_stages(nodes, expected):
    missions = discover(nodes)
    if expected is None:
        return missions
    if missions != [expected]:
        raise ExtractError(f"discovered {missions}, expected [{', '.join(expected)}]")
    return missions


EXPLICIT_OPS = {
    "Reduce": (0, 1, 3, 2),
    "Broadcast": (1, 0, 2, None),
    "Gather": (0, 1, 2, None),
    "Scatter": (1, 0, 2, None),
}
IDENTIFIER = r"[A-Za-z_]\w*"
MAX_EXPLICIT_STAGES = 4
MAX_EXPLICIT_VIEWS = 8


def explicit_views(text, declaration):
    start = declaration.end() - 1
    end = _match_span(text, start, "(", ")")
    views = []
    for arg in _split_args(text[start + 1 : end]):
        match = re.fullmatch(rf"(?:::)?(?:pto::comm::)?ParallelGroup\s*<.+>\s*&\s*({IDENTIFIER})", arg.strip())
        if not match or match[1] in views:
            raise ExtractError("explicit CCU parameters must be distinct ParallelGroup references")
        views.append(match[1])
    if not 1 <= len(views) <= MAX_EXPLICIT_VIEWS:
        raise ExtractError(f"explicit CCU requires 1 to {MAX_EXPLICIT_VIEWS} GM views")
    return views


RANK_INDEX = r"(?:0|[1-9][0-9]{0,9})"


def parse_rank_index(text):
    rank = int(text)
    if rank >= 2**31:
        raise ExtractError(f"rank index {rank} is out of range")
    return rank


def explicit_body(function, body, views):
    contexts = set()
    used_contexts = set()
    temporaries = []
    values = {name: i for i, name in enumerate(views)}
    last_writer = {}
    used_views = set()
    group_roots = {}
    owners = {}
    nodes = []
    previous_event = None
    statements = [statement.strip() for statement in body[1:-1].split(";") if statement.strip()]
    for i, statement in enumerate(statements):
        where = f"{function}, statement {i + 1}"
        binding = re.fullmatch(rf"auto\s+({IDENTIFIER})\s*=\s*ccu::GetContext\s*\(\s*\)", statement)
        scratch = re.fullmatch(
            rf"auto\s+({IDENTIFIER})\s*=\s*ccu::ScratchLike\s*\(\s*({IDENTIFIER})\s*\[\s*0\s*\]\s*\)", statement
        )
        if binding or scratch:
            name = (binding or scratch)[1]
            if name in contexts or name in values or nodes:
                raise ExtractError(f"{where}: declare each context and temporary once before the stages")
            if binding:
                contexts.add(name)
            else:
                if scratch[2] not in views:
                    raise ExtractError(f"{where}: ScratchLike must refer to a function GM view")
                values[name] = len(values)
                temporaries.append(values[name])
            continue
        match = re.fullmatch(
            rf"(?:(?:auto\s+({IDENTIFIER})\s*=\s*)|(return\s+))(?:::)?(?:pto::comm::)?"
            rf"({'|'.join(OPS)})\s*<\s*{CCU_ENGINE}\s*>\s*\((.*)\)",
            statement,
            re.S,
        )
        if not match or bool(match[2]) != (i == len(statements) - 1):
            raise ExtractError(f"{where}: use a CCU instruction and return the final stage event")
        event, _, instruction, arg_text = match.groups()
        op = OPS[instruction]
        src_index, dst_index, ctx_index, reduce_index = EXPLICIT_OPS[op]
        args = _split_args(arg_text)
        if len(args) != ctx_index + 1 + bool(nodes):
            raise ExtractError(f"{where}: invalid {instruction} operands or missing previous stage event")
        if nodes and args[-1] != previous_event:
            raise ExtractError(f"{where}: {instruction} must consume the immediately preceding event")
        context = args[ctx_index]
        if context not in contexts or context in used_contexts:
            raise ExtractError(f"{where}: {instruction} requires its own local CCU context")
        used_contexts.add(context)
        if event is not None and (event in contexts or event in values or any(event == n["bind"] for n in nodes)):
            raise ExtractError(f"{where}: each stage event needs a distinct name")
        group = args[0]
        rooted = re.fullmatch(rf"ccu::WithRoot\s*<\s*({RANK_INDEX})\s*>\s*\(\s*({IDENTIFIER})\s*\)", group)
        root = None
        if rooted:
            root, group = parse_rank_index(rooted[1]), rooted[2]
        if group not in values:
            raise ExtractError(f"{where}: expected a rank-indexed view for {instruction}")
        if group in group_roots and group_roots[group] != root:
            raise ExtractError(f"{where}: incompatible roots for view {group}")
        group_roots[group] = root
        args[0] = group
        rooted_operand = re.fullmatch(rf"ccu::WithRoot\s*<\s*({RANK_INDEX})\s*>\s*\(\s*({IDENTIFIER})\s*\)", args[1])
        if rooted_operand:
            if op in ("Gather", "Scatter") or parse_rank_index(rooted_operand[1]) != root:
                raise ExtractError(f"{where}: a rooted operand requires the matching fixed root")
            args[1] = rooted_operand[2]
        if args[1] not in values:
            raise ExtractError(f"{where}: expected a function view or ScratchLike operand")
        src, dst = values[args[src_index]], values[args[dst_index]]
        if src == dst or (src in temporaries and src not in last_writer):
            raise ExtractError(f"{where}: operands must be distinct and temporary inputs initialized")
        for view, root_owned in ((src, op == "Scatter"), (dst, op == "Gather")):
            owner = ("root", root) if root_owned else ("rank", None)
            if view in owners and owners[view] != owner:
                raise ExtractError(
                    f"{where}: incompatible rank layout for {args[src_index if view == src else dst_index]}"
                )
            owners[view] = owner
        if src in temporaries:
            producer = nodes[last_writer[src]]
            producer_root = producer["root"]
            if (
                producer["op"] == "Reduce"
                and producer_root is not None
                and (op != "Broadcast" or producer_root != root)
            ):
                raise ExtractError(f"{where}: the private Reduce result is initialized only on its root")
        used_views.update((src, dst))
        reduce_op = "Sum"
        if reduce_index is not None:
            reduction = re.fullmatch(r"(?:::)?(?:pto::comm::)?ReduceOp::(Sum|Min|Max)", args[reduce_index])
            if not reduction:
                raise ExtractError(f"{where}: TREDUCE requires Sum, Min, or Max")
            reduce_op = reduction[1]
        stage = len(nodes)
        nodes.append(
            {
                "op": op,
                "src": src,
                "dst": dst,
                "bind": event,
                "root": root,
                "event_in": stage - 1 if stage else None,
                "data_in": last_writer.get(src),
                "reduce": reduce_op,
                "ms": False,
            }
        )
        last_writer[dst] = stage
        previous_event = event
    if not 1 <= len(nodes) <= MAX_EXPLICIT_STAGES or previous_event is not None:
        raise ExtractError(f"{function}: return a chain of 1 to {MAX_EXPLICIT_STAGES} CCU stages")
    if used_contexts != contexts or used_views != set(values.values()):
        raise ExtractError(f"{function}: each declared view, temporary, and context must be used")

    for i, (producer, consumer) in enumerate(zip(nodes, nodes[1:])):
        value = producer["dst"]
        uses = sum(value == stage[field] for stage in nodes for field in ("src", "dst"))
        producer["ms"] = (
            consumer["data_in"] == i and value in temporaries and uses == 2 and producer["root"] == consumer["root"]
        )

    compact = (
        len(nodes) == 2
        and len(views) == 2
        and len(temporaries) == 1
        and nodes[0]["ms"]
        and nodes[0]["src"] == 0
        and nodes[1]["dst"] == 1
        and nodes[0]["root"] is None
    )
    return ExplicitProgram(function, nodes, views, len(temporaries), compact)


ROUTED_STAGES = {
    "TPUT": ("Put", ("tensor", "tensor"), ("peer",), "RecordEvent"),
    "TPUT_ASYNC": ("Put", ("tensor", "tensor"), ("peer",), "CcuEvent"),
    "TGET": ("Get", ("tensor", "tensor"), ("peer",), "RecordEvent"),
    "TGET_ASYNC": ("Get", ("tensor", "tensor"), ("peer",), "CcuEvent"),
    "TPUT_ASYNC_NOTIFY": ("PutNotify", ("tensor", "tensor", "signal", "value", "notify"), ("peer",), "CcuEvent"),
    "TNOTIFY": ("SignalNotify", ("signal", "value", "notify"), ("peer",), "void"),
    "TWAIT": ("SignalWait", ("signal", "value", "compare"), (), "void"),
    "TTEST": ("SignalTest", ("signal", "value", "compare"), (), "bool"),
}
SCALAR_PARAMS = {"uint32_t": "peer", "int32_t": "value", "NotifyOp": "notify", "WaitCmp": "compare"}


def routed_signature(text, declaration):
    start = declaration.end() - 1
    end = _match_span(text, start, "(", ")")
    parameters = {}
    for operand in _split_args(text[start + 1 : end]):
        match = re.fullmatch(rf"(.+?)(?:\s*(&)\s*|\s+)({IDENTIFIER})", operand.strip())
        if not match or match[3] in parameters:
            raise ExtractError("CCU parameters must be distinct named GM views, signals, or scalars")
        typename = re.sub(r"^(?:::)?(?:pto::comm::|std::)", "", match[1])
        if match[2]:
            if typename == "Signal":
                kind = "signal"
            elif re.fullmatch(r"ParallelGroup\s*<.+>", typename):
                kind = "group"
            else:
                kind = "tensor"
        else:
            kind = SCALAR_PARAMS.get(typename)
        if not kind:
            raise ExtractError(f"unsupported CCU parameter type {typename}")
        parameters[match[3]] = kind
    return parameters


def check_routed_operand(operand, kind, parameters, bounds):
    if parameters.get(operand) == kind:
        return
    if kind == "tensor":
        indexed = re.fullmatch(rf"({IDENTIFIER})\s*\[\s*({IDENTIFIER}|{RANK_INDEX})\s*\]", operand)
        if (
            indexed
            and parameters.get(indexed[1]) == "group"
            and (indexed[2].isdigit() or parameters.get(indexed[2]) == "peer")
        ):
            if indexed[2].isdigit():
                parse_rank_index(indexed[2])
            bounds.add((indexed[1], indexed[2]))
            return
    enums = {"notify": r"(?:::)?(?:pto::comm::)?NotifyOp::Set", "compare": r"(?:::)?(?:pto::comm::)?WaitCmp::(?:EQ|NE)"}
    if kind in enums and re.fullmatch(enums[kind], operand):
        return
    if kind in ("peer", "value") and re.fullmatch(r"-?[0-9]+", operand):
        n = int(operand)
        if (kind == "peer" and 0 <= n < 2**32) or (kind == "value" and -(2**31) <= n < 2**31):
            return
    raise ExtractError(f"invalid {kind} operand {operand}")


def routed_call(op, operands, suffix, index):
    work = f"@work@, {index}u, "
    if op == "PutNotify":
        dst, src, signal, value, notify = operands
        return (
            f"BindCcuRoutedTransfer<CcuP2pOp::PutNotify>({work}{dst}, {src}, {suffix[0]}, &{signal}, {value}, {notify})"
        )
    if op in ("Put", "Get"):
        dst, src = operands
        return f"BindCcuRoutedTransfer<CcuP2pOp::{op}>({work}{dst}, {src}, {suffix[0]}, nullptr, 0, NotifyOp::Set)"
    if op == "SignalNotify":
        return f"BindCcuRoutedNotify({work}{', '.join(operands + suffix)})"
    test = str(op == "SignalTest").lower()
    return f"BindCcuRoutedWait<{test}>({work}{', '.join(operands)})"


def routed_body(function, body, parameters, result):
    views = [name for name, kind in parameters.items() if kind == "group"]
    values = {name: i for i, name in enumerate(views)}
    temporary = set()
    contexts = set()
    events = set()
    last_writer = {}
    owners = {}
    roots = {}
    bounds = set()
    nodes = []
    returned = False
    may_timeout = False
    opcodes = "|".join(CCU_OPS)
    statements = [part.strip() for part in body[1:-1].split(";") if part.strip()]
    for statement_index, statement in enumerate(statements):
        where = f"{function}, statement {statement_index + 1}"
        try:
            ctx = re.fullmatch(rf"auto\s+({IDENTIFIER})\s*=\s*ccu::GetContext\s*\(\s*\)", statement)
            scratch = re.fullmatch(
                rf"auto\s+({IDENTIFIER})\s*=\s*ccu::ScratchLike\s*\(\s*({IDENTIFIER})\s*\[\s*0\s*\]\s*\)", statement
            )
            if ctx or scratch:
                name = (ctx or scratch)[1]
                if nodes or name in parameters or name in values or name in contexts:
                    raise ExtractError("declare fresh contexts and scratch views before the stages")
                if ctx:
                    contexts.add(name)
                elif scratch[2] in views:
                    values[name] = len(values)
                    temporary.add(values[name])
                else:
                    raise ExtractError("ScratchLike must name an external ParallelGroup")
                continue
            match = re.fullmatch(
                rf"(?:(?:auto\s+({IDENTIFIER})\s*=\s*)|(return\s+))?(?:::)?(?:pto::comm::)?"
                rf"({opcodes})\s*<\s*{CCU_ENGINE}\s*>\s*\((.*)\)",
                statement,
                re.S,
            )
            if not match:
                raise ExtractError("expected a CCU primitive in a straight-line sequence")
            bind, is_return, opcode, text = match.groups()
            args = _split_args(text)
            rooted = None
            src = dst = MAX_EXPLICIT_VIEWS
            input_slot = output_slot = None
            reduce = "Sum"
            route = None
            stage = len(nodes)
            if opcode in ROUTED_STAGES:
                op, before_ctx, after_ctx, stage_result = ROUTED_STAGES[opcode]
                ctx_index = len(before_ctx)
                required = ctx_index + 1 + len(after_ctx)
                if len(args) < required:
                    raise ExtractError(f"missing {opcode} operands")
                route_args, suffix = args[:ctx_index], args[ctx_index + 1 : required]
                for operand, kind in zip(route_args + suffix, before_ctx + after_ctx):
                    check_routed_operand(operand, kind, parameters, bounds)
                route = routed_call(op, route_args, suffix, stage)
                may_timeout |= op == "SignalWait"
                payload = {"Put": (1, 0), "Get": (1, 0), "PutNotify": (1, 0)}.get(op)
                if payload is not None:
                    input_slot, output_slot = (route_args[i].split("[", 1)[0].strip() for i in payload)
                elif op == "SignalNotify":
                    output_slot = route_args[0]
                else:
                    input_slot = route_args[0]
            else:
                if may_timeout:
                    raise ExtractError("a bounded signal wait must follow the final collective stage")
                op = OPS[opcode]
                src_index, dst_index, ctx_index, reduce_index = EXPLICIT_OPS[op]
                required = ctx_index + 1
                stage_result = "CcuEvent"
                if len(args) < required:
                    raise ExtractError(f"missing {opcode} operands")
                root_view = re.fullmatch(rf"ccu::WithRoot\s*<\s*({RANK_INDEX})\s*>\s*\(\s*({IDENTIFIER})\s*\)", args[0])
                if root_view:
                    rooted, args[0] = parse_rank_index(root_view[1]), root_view[2]
                rooted_operand = re.fullmatch(
                    rf"ccu::WithRoot\s*<\s*({RANK_INDEX})\s*>\s*\(\s*({IDENTIFIER})\s*\)", args[1]
                )
                if rooted_operand:
                    if op in ("Gather", "Scatter") or parse_rank_index(rooted_operand[1]) != rooted:
                        raise ExtractError("rooted collective operand requires the matching fixed root")
                    args[1] = rooted_operand[2]
                if args[0] not in values or args[1] not in values or args[0] == args[1]:
                    raise ExtractError("collective operands must be distinct rank-indexed views")
                src, dst = values[args[src_index]], values[args[dst_index]]
                input_slot, output_slot = args[src_index], args[dst_index]
                group = args[0]
                if group in roots and roots[group] != rooted:
                    raise ExtractError(f"incompatible roots for view {group}")
                roots[group] = rooted
                for slot, root_owned in ((input_slot, op == "Scatter"), (output_slot, op == "Gather")):
                    owner = ("root", rooted) if root_owned else ("rank", None)
                    if slot in owners and owners[slot] != owner:
                        raise ExtractError(f"incompatible rank layout for view {slot}")
                    owners[slot] = owner
                if src in temporary:
                    if input_slot not in last_writer:
                        raise ExtractError("uninitialized temporary")
                    previous = nodes[last_writer[input_slot]]
                    if (
                        previous["op"] == "Reduce"
                        and previous["root"] is not None
                        and (op != "Broadcast" or previous["root"] != rooted)
                    ):
                        raise ExtractError("the private Reduce result is initialized only on its root")
                if reduce_index is not None:
                    match_reduce = re.fullmatch(r"(?:::)?(?:pto::comm::)?ReduceOp::(Sum|Min|Max)", args[reduce_index])
                    if not match_reduce:
                        raise ExtractError("TREDUCE requires Sum, Min, or Max")
                    reduce = match_reduce[1]
            if args[ctx_index] not in contexts or any(dependency not in events for dependency in args[required:]):
                raise ExtractError(f"{opcode} requires a local context and earlier event dependencies")
            if is_return:
                if statement_index != len(statements) - 1 or stage_result != result:
                    raise ExtractError(f"{opcode} must match the final result type {result}")
                returned = True
            if stage_result == "bool" and not is_return:
                raise ExtractError("the straight-line compiler exposes a signal TTEST as the final bool result")
            if bind:
                if stage_result == "void" or bind in parameters or bind in contexts or bind in values or bind in events:
                    raise ExtractError("expected a distinct event binding")
                events.add(bind)
            nodes.append(
                {
                    "op": op,
                    "src": src,
                    "dst": dst,
                    "root": rooted,
                    "reduce": reduce,
                    "ms": False,
                    "event_in": stage - 1 if stage else None,
                    "data_in": last_writer.get(input_slot),
                }
            )
            if route is not None:
                nodes[-1]["route"] = route
            if output_slot is not None:
                last_writer[output_slot] = stage
        except ExtractError as exc:
            raise ExtractError(f"{where}: {exc}") from exc
    if not 1 <= len(nodes) <= MAX_EXPLICIT_STAGES or (result != "void" and not returned):
        raise ExtractError(f"{function}: expected 1 to {MAX_EXPLICIT_STAGES} stages and a {result} result")
    used = {node[side] for node in nodes if "route" not in node for side in ("src", "dst")}
    views = [name for name in views if values[name] in used]
    temporary &= used
    if len(views) > MAX_EXPLICIT_VIEWS:
        raise ExtractError(f"{function}: too many collective views")
    slots = {old: index for index, old in enumerate([values[name] for name in views] + sorted(temporary))}
    temporary = {slots[old] for old in temporary}
    for node in nodes:
        if "route" not in node:
            node["src"] = slots[node["src"]]
            node["dst"] = slots[node["dst"]]
    for index, (producer, consumer) in enumerate(zip(nodes, nodes[1:])):
        value = producer["dst"]
        uses = sum(value == stage[field] for stage in nodes if "route" not in stage for field in ("src", "dst"))
        producer["ms"] = (
            "route" not in producer
            and "route" not in consumer
            and value in temporary
            and consumer["data_in"] == index
            and uses == 2
            and producer["root"] == consumer["root"]
        )
    return ExplicitProgram(
        function, nodes, views, len(temporary), False, tuple(parameters.items()), result, tuple(sorted(bounds))
    )


def render_routed_submit(program):
    names = {name for name, _ in program.params}
    ctx_name = "ptoCcuContext"
    work_name = "ptoCcuWork"
    while ctx_name in names:
        ctx_name += "_"
    while work_name in names:
        work_name += "_"
    template_params = []
    params = []
    for index, (name, kind) in enumerate(program.params):
        if kind in ("tensor", "group"):
            template_params.append(f"typename A{index}")
            params.append(f"A{index}& {name}")
        else:
            typename = {
                "signal": "::pto::comm::Signal&",
                "peer": "uint32_t",
                "value": "int32_t",
                "notify": "::pto::comm::NotifyOp",
                "compare": "::pto::comm::WaitCmp",
            }[kind]
            params.append(f"{typename} {name}")
    mask = sum(1 << index for index, node in enumerate(program.nodes) if "route" in node)
    checks = [f"BeginCcuRoutedWork({ctx_name}, {mask}u, {work_name})"]
    for name, index in program.bounds:
        checks.append(
            f"{name}.tensors != nullptr && {name}.GetSize() > 0 && "
            f"static_cast<uint32_t>({index}) < static_cast<uint32_t>({name}.GetSize())"
        )
    checks.extend(f"BindCcuRoutedView({work_name}, {index}u, {name})" for index, name in enumerate(program.views))
    checks.extend(node["route"].replace("@work@", work_name) for node in program.nodes if "route" in node)
    body = "\n".join(f"    if (!({check})) {{ return {{}}; }}" for check in checks)
    slots = ", ".join(f"{node[field]}u" for node in program.nodes for field in ("src", "dst"))
    template = f"template <{', '.join(template_params)}>\n" if template_params else ""
    return f"""namespace pto::comm::ccu::detail {{
{template}PTO_INTERNAL CcuEvent SubmitRouted_{program.name}(CcuExecContext {ctx_name}, {", ".join(params)})
{{
    CcuRoutedWork<{len(program.nodes)}u, {len(program.views)}u> {work_name};
{body}
    return PublishCcuRoutedWork<{slots}>({work_name});
}}
}}
"""


def declaration_body(text, match):
    paren = match.end() - 1
    close_paren = _match_span(text, paren, "(", ")")
    k = close_paren + 1
    while k < len(text) and text[k].isspace():
        k += 1
    if k >= len(text) or text[k] != "{":
        return None
    return text[k : _match_span(text, k, "{", "}") + 1]


def extract_explicit_schedule(preprocessed, function):
    text = strip_line_markers(preprocessed)
    text = re.sub(r"/\*[\s\S]*?\*/|//[^\n]*", " ", text)
    matched = []
    for match in CCU_DECLARATION.finditer(text):
        if match["name"] == function:
            body = declaration_body(text, match)
            if body is not None:
                matched.append((match, body))
    if not matched:
        raise ExtractError(f"missing __ccu__ definition of {function}")
    declarations = [match for match, _ in matched]
    bodies = [body for _, body in matched]
    if any(node["op"] in P2P_OPS for node in _calls_in(bodies[0])):
        parameters = routed_signature(text, declarations[0])
        result = declarations[0][1]
        if any(routed_signature(text, d) != parameters or d[1] != result for d in declarations[1:]):
            raise ExtractError(f"Bisheng preprocessing produced different parameters or result for {function}")
        plan = routed_body(function, bodies[0], parameters, result)
        if any(routed_body(function, body, parameters, result) != plan for body in bodies[1:]):
            raise ExtractError(f"Bisheng preprocessing produced different operands for {function}")
        return plan
    if any(d[1] != "CcuEvent" for d in declarations):
        raise ExtractError(f"{function}: a collective function must return CcuEvent")
    views = explicit_views(text, declarations[0])
    if any(explicit_views(text, definition) != views for definition in declarations[1:]):
        raise ExtractError(f"Bisheng preprocessing produced different parameters for {function}")
    program = explicit_body(function, bodies[0], views)
    if any(explicit_body(function, body, views) != program for body in bodies[1:]):
        raise ExtractError(f"Bisheng preprocessing produced different operands for {function}")
    return program


def mask_cpp_source(source, active_lines=None):
    # Preserve offsets while ignoring braces and call-like text in comments and literals.
    quoted_or_comment = r'/\*[\s\S]*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
    scan = re.sub(quoted_or_comment, lambda m: re.sub(r"[^\n]", " ", m.group()), source)
    if active_lines is None:
        return scan
    lines = scan.split("\n")
    open_parens = 0
    for i, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            open_parens = 0
        if i + 1 in active_lines or open_parens:
            open_parens = max(0, open_parens + line.count("(") - line.count(")"))
        else:
            lines[i] = " " * len(line)
    return "\n".join(lines)


def function_definitions(scan, declaration):
    for entry in declaration.finditer(scan):
        args_begin = entry.end() - 1
        args_end = _match_span(scan, args_begin, "(", ")")
        body_begin = args_end + 1
        while body_begin < len(scan) and scan[body_begin].isspace():
            body_begin += 1
        if body_begin < len(scan) and scan[body_begin] == "{":
            yield entry["name"], args_begin, args_end, body_begin, _match_span(scan, body_begin, "{", "}")


def ccu_source_scan(source):
    # Replace [[clang::annotate("pto_ccu")]] with an equal-length __ccu__ before masking string literals.
    cleaned = CCU_ANNOTATE.sub(lambda m: "__ccu__" + " " * (len(m.group()) - len("__ccu__")), source)
    return mask_cpp_source(cleaned)


def ccu_definitions(source):
    return function_definitions(ccu_source_scan(strip_line_markers(source)), CCU_DECLARATION)


def ccu_call_pattern(functions):
    names = "|".join(re.escape(name) for name in functions)
    return rf"(?<![\w:.])(?P<function>{names})\s*\("


def explicit_entries(scan, functions, caller=None):
    call = re.compile(ccu_call_pattern(functions)) if functions else None
    for name, _, _, begin, end in function_definitions(scan, AIV_DECLARATION):
        if caller and name != caller:
            continue
        body = scan[begin + 1 : end]
        called = {match["function"] for match in call.finditer(body)} if call else set()
        if called or re.search(GET_CONTEXT, body):
            yield name, [function for function in functions if function in called]


def classify_ccu_source(source, companion=None):
    scan = ccu_source_scan(source)
    functions = [name for name, *_ in function_definitions(scan, CCU_DECLARATION)]
    if not functions:
        return None
    if companion is not None and any(explicit_entries(mask_cpp_source(companion), functions)):
        return "SPLIT"
    return "SINGLE" if any(explicit_entries(scan, functions)) else "SPLIT"


def classify_ccu_sources(candidates, target_sources):
    definitions = {}
    for path in candidates:
        text = Path(path).read_text()
        if next(ccu_definitions(text), None):
            definitions[path] = text
    others = {Path(os.path.abspath(path)) for path in target_sources or candidates if path not in definitions}
    for path, text in definitions.items():
        stem = Path(os.path.abspath(path)).with_suffix("")
        companion = stem.with_name(stem.name + "_aiv.cpp")
        if len(definitions) == len(others) == 1:
            companion = next(iter(others))
        peer = companion.read_text() if companion in others else None
        print(f"{classify_ccu_source(text, peer)}:{path}")


def select_explicit_entry(preprocessed, candidates, functions, caller):
    if not functions:
        # Bisheng can emit each definition more than once. Keep declaration order for the context ABI.
        functions = list(dict.fromkeys(name for name, *_ in ccu_definitions(preprocessed)))
    entries = []
    for index, (source, active_lines) in enumerate(candidates):
        scan = mask_cpp_source(source, active_lines)
        for name, called in explicit_entries(scan, functions, caller):
            entries.append((name, called, index))
    if not entries:
        raise ExtractError("no AIV entry calls a marked __ccu__ function or binds a P2P context")
    if len(entries) != 1:
        names = ", ".join(entry[0] for entry in entries)
        raise ExtractError(f"multiple AIV entries use CCU in one source pair: {names}")
    return entries[0]


def discover_explicit_entry(preprocessed, source, functions, caller, active_lines=None):
    return select_explicit_entry(preprocessed, [(source, active_lines)], functions, caller)[:2]


def strip_ccu_definitions(source):
    scan = ccu_source_scan(source)
    spans = []
    for entry in CCU_DECLARATION.finditer(scan):
        args_begin = entry.end() - 1
        args_end = _match_span(scan, args_begin, "(", ")")
        body_begin = args_end + 1
        while body_begin < len(scan) and scan[body_begin].isspace():
            body_begin += 1
        if body_begin < len(scan) and scan[body_begin] == "{":
            spans.append((entry.start(), _match_span(scan, body_begin, "{", "}") + 1))
    if not spans:
        return source
    pieces = []
    cursor = 0
    for start, end in spans:
        pieces.append(source[cursor:start])
        # Keep line breaks intact so source line numbers stay aligned with preprocessor markers.
        pieces.append("\n" * source.count("\n", start, end))
        cursor = end
    pieces.append(source[cursor:])
    return "".join(pieces)


def paired_outputs(candidates, selected, lowered):
    (aiv_source, _), (ccu_source, _) = candidates
    if selected == 0:
        return lowered, strip_ccu_definitions(ccu_source)
    return aiv_source, lowered


def lower_explicit_calls(source, caller, programs, active_lines=None):
    source = strip_ccu_definitions(source)
    scan = mask_cpp_source(source, active_lines)
    declarations = [entry for entry in function_definitions(scan, AIV_DECLARATION) if entry[0] == caller]
    if len(declarations) != 1:
        raise ExtractError(f"expected one AIV definition of {caller}")
    _, args_begin, args_end, body_begin, body_end = declarations[0]
    contexts = {program.name: f"ptoCcuContext_{program.name}" for program in programs}
    by_name = {program.name: program for program in programs}
    body = scan[body_begin + 1 : body_end]
    p2p_bindings = list(re.finditer(rf"\bauto\s+\w+\s*=\s*({GET_CONTEXT})\s*;", body))
    if len(p2p_bindings) > 1 or len(p2p_bindings) != len(re.findall(GET_CONTEXT, body)):
        raise ExtractError(f"{caller} must bind its P2P context once using auto ctx = ccu::GetContext()")
    p2p_context = "ptoCcuContext_P2p"
    params = list(contexts.values()) + ([p2p_context] if p2p_bindings else [])
    if not params:
        raise ExtractError(f"{caller} has no CCU missions")
    for context in params:
        if re.search(rf"\b{context}\b", scan):
            raise ExtractError(f"generated parameter {context} collides with an existing name")

    patterns = [ccu_call_pattern(by_name)] if by_name else []
    if p2p_bindings:
        patterns.append(GET_CONTEXT)
    calls = re.compile("|".join(patterns))
    seen = set()

    def lower_range(start, end):
        pieces = []
        cursor = start
        while call := calls.search(scan, cursor, end):
            pieces.append(source[cursor : call.start()])
            function = call.groupdict().get("function")
            if function is None:
                pieces.append(p2p_context)
                cursor = call.end()
                continue
            seen.add(function)
            program = by_name[function]
            context = contexts[function]
            args_start = call.end()
            close = _match_span(scan, args_start - 1, "(", ")")
            operand_count = len(program.params or program.views)
            if len(_split_args(scan[args_start:close])) != operand_count:
                raise ExtractError(f"{function} expects {operand_count} arguments")
            operands = lower_range(args_start, close)
            if program.params:
                replacement = f"pto::comm::ccu::detail::SubmitRouted_{function}({context}, {operands})"
                wrap = {
                    "bool": "pto::comm::ccu::TestCcuRoutedSample",
                    "RecordEvent": "pto::comm::ccu::WaitCcuRoutedRecord",
                }.get(program.result)
                if wrap:
                    replacement = f"{wrap}({replacement})"
                elif program.result == "void":
                    replacement = f"({replacement}.Wait() ? static_cast<void>(0) : trap())"
            elif program.compact:
                replacement = f"pto::comm::ccu::SubmitCcuProgram({operands}, {context})"
            else:
                slots = ", ".join(f"{node[field]}u" for node in program.nodes for field in ("src", "dst"))
                replacement = f"pto::comm::ccu::SubmitCcuProgramViews<{slots}>({context}, {operands})"
            pieces.append(replacement)
            cursor = close + 1
        pieces.append(source[cursor:end])
        return "".join(pieces)

    lowered_body = lower_range(body_begin + 1, body_end)
    for function in by_name:
        if function not in seen:
            raise ExtractError(f"expected a call to {function} in {caller}")
    separator = ", " if scan[args_begin + 1 : args_end].strip() else ""
    declaration = ", ".join(f"pto::comm::CcuExecContext {context}" for context in params)
    source = (
        source[:args_end]
        + separator
        + declaration
        + source[args_end : body_begin + 1]
        + lowered_body
        + source[body_end:]
    )
    includes = '#include <pto/pto-inst.hpp>\n#include "pto/comm/async/ccu/ccu_program_submit.hpp"\n'
    routed = [render_routed_submit(program) for program in programs if program.params]
    return includes + "\n".join(routed) + source, bool(p2p_bindings)


def write_schedule(path, function, nodes, expected):
    missions = check_stages(nodes, expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_header(function, nodes))
    stage_text = " -> ".join(missions[0]) if len(missions) == 1 else str(missions)
    print(f"[ccu-fusion] before -xcce: {function}: {stage_text}", file=sys.stderr)
    return missions


def load_args(path):
    args = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            args.append(line)
    return args


def self_test():
    sharded = """
    void ccu_gemm_ar_aiv_sharded_kernel(CcuShardedCommArgs args)
    {
        auto reduced = pto::comm::TREDUCE<pto::comm::CollEngine::CCU>(
            inputs, rootTmp, pto::comm::ReduceOp::Sum, args.reduce[root], computeReady);
        last = pto::comm::TBROADCAST<pto::comm::CollEngine::CCU>(
            outputs, rootTmp, args.broadcast[root], reduced);
    }
    """
    nodes = extract_schedule(sharded, "ccu_gemm_ar_aiv_sharded_kernel")
    check_stages(nodes, ["Reduce", "Broadcast"])
    if nodes[1]["event_in"] != 0:
        raise ExtractError("sharded broadcast did not consume reduce")

    branched = """
    void ccu_gemm_ar_aiv_fused_kernel(CcuGemmArAivLaunchArgs args)
    {
        CcuFusionEdge reduced;
        if (args.topology.useAivStored != 0) {
            reduced = CcuFusionEdge(pto::comm::TREDUCE<pto::comm::CollEngine::CCU>(
                reduceGroup, reduceDstGm, accTile, recvTile, pto::comm::ReduceOp::Sum, reduceCtx));
        } else {
            reduced = CcuFusionEdge(pto::comm::TREDUCE<pto::comm::CollEngine::CCU>(
                reduceGroup, reduceDstGm, accTile, recvTile, pto::comm::ReduceOp::Sum, reduceCtx));
        }
        pto::comm::TBROADCAST<pto::comm::CollEngine::CCU>(
            bcastGroup, bcastSrcGm, accTile, bcastCtx, reduced);
    }
    """
    nodes = extract_schedule(branched + branched, "ccu_gemm_ar_aiv_fused_kernel")
    check_stages(nodes, ["Reduce", "Broadcast"])

    forked = """
    void fork_kernel(int args)
    {
        auto reduced = pto::comm::TREDUCE<pto::comm::CollEngine::CCU>(inputs, dst, op, ctx, ready);
        pto::comm::TBROADCAST<pto::comm::CollEngine::CCU>(outputs, src, ctx, reduced);
        pto::comm::TGATHER<pto::comm::CollEngine::CCU>(outputs, src, ctx, reduced);
    }
    """
    try:
        check_stages(extract_schedule(forked, "fork_kernel"), None)
    except ExtractError as exc:
        if "not a chain" not in str(exc):
            raise
    else:
        raise ExtractError("fork was accepted")

    # Loop-carried event stored in a struct.
    progress = """
    void overlap_advance(ProgressArgs& args, uint32_t root, RootProgress& state, uint32_t& retired)
    {
        if (state.reduce.active && !state.ready.active) {
            state.ready = state.reduce;
            state.reduce.active = false;
        }
        if (state.ready.active && !state.broadcast.active) {
            auto event = TBROADCAST<CollEngine::CCU>(group, views.temporary, state.broadcastCtx, state.ready.event);
            state.broadcast = {event, shard, true};
            state.ready.active = false;
        }
        if (!state.reduce.active && LocalReady(args, state.next)) {
            auto event = TREDUCE<CollEngine::CCU>(group, views.temporary, ReduceOp::Sum, state.reduceCtx);
            state.reduce = {event, shard, true};
        }
    }
    """
    nodes = extract_schedule(progress, "overlap_advance")
    check_stages(nodes, ["Reduce", "Broadcast"])
    if nodes[1]["event_in"] != 0:
        raise ExtractError("progress-style broadcast did not consume reduce")
    explicit = """
    __ccu__ CcuEvent AllReduce(ParallelGroup<Gm>& in, ParallelGroup<Gm>& out)
    {
        auto scratch = ccu::ScratchLike(in[0]);
        auto reduceCtx = ccu::GetContext();
        auto broadcastCtx = ccu::GetContext();
        auto reduced = TREDUCE<CollEngine::CCU>(in, scratch, ReduceOp::Sum, reduceCtx);
        return TBROADCAST<CollEngine::CCU>(out, scratch, broadcastCtx, reduced);
    }
    """
    mentions_only = """
    // __ccu__ void CommentedOut() {}
    /* __ccu__ void BlockComment() {} */
    const char* text = "__ccu__ void InString() {}";
    __ccu__ void Declaration();
    """
    if next(ccu_definitions(mentions_only), None) is not None:
        raise ExtractError("source discovery matched a comment, string, or forward declaration")
    first = extract_explicit_schedule(explicit, "AllReduce")
    entries = [first]
    programs = render_explicit_programs(entries, "Compute", True)
    if not first.compact or not first.nodes[0]["ms"]:
        raise ExtractError("the private Reduce-to-Broadcast value did not select MS handoff")
    for op, args in (
        ("TREDUCE", "in, out, ReduceOp::Max, ctx"),
        ("TBROADCAST", "out, in, ctx"),
        ("TGATHER", "in, out, ctx"),
        ("TSCATTER", "out, in, ctx"),
    ):
        single = f"""__ccu__ CcuEvent Single(ParallelGroup<Gm>& in, ParallelGroup<Gm>& out)
        {{
            auto ctx = ccu::GetContext();
            return {op}<CollEngine::CCU>({args});
        }}
        """
        program = extract_explicit_schedule(single, "Single")
        assert not program.compact and len(program.nodes) == 1 and program.nodes[0]["op"] == OPS[op]

    alternate = """
    __ccu__ CcuEvent Other(ParallelGroup<Gm>& in, ParallelGroup<Gm>& mid, ParallelGroup<Gm>& out)
    {
        auto broadcast = ccu::GetContext();
        auto reduce = ccu::GetContext();
        auto sent = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(mid), ccu::WithRoot<0>(in), broadcast);
        return TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(mid), ccu::WithRoot<0>(out), ReduceOp::Min, reduce, sent);
    }
    """
    other = extract_explicit_schedule(alternate, "Other")
    assert not other.compact and [node["op"] for node in other.nodes] == ["Broadcast", "Reduce"]
    assert [node["root"] for node in other.nodes] == [0, 0]
    assert [node["ms"] for node in other.nodes] == [False, False]
    assert other.nodes[1]["event_in"] == other.nodes[1]["data_in"] == 0
    source = "__global__ __aicore__ void OtherAiv() { if (!Other(in, mid, out).Wait()) trap(); }"
    lowered, _ = lower_explicit_calls(source, "OtherAiv", [other])
    assert "SubmitCcuProgramViews<0u, 1u, 1u, 2u>(ptoCcuContext_Other, in, mid, out)" in lowered
    event_only = alternate.replace(
        "TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(mid),", "TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(in),"
    )
    program = extract_explicit_schedule(event_only, "Other")
    assert program.nodes[1]["event_in"] == 0 and program.nodes[1]["data_in"] is None

    routed_root = """
    __ccu__ CcuEvent RoutedRoot(ParallelGroup<Gm>& in, ParallelGroup<Gm>& out, Gm& dst, uint32_t peer)
    {
        auto ctx = ccu::GetContext();
        auto sent = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(out), ccu::WithRoot<0>(in), ctx);
        return TPUT_ASYNC<CollEngine::CCU>(dst, out[0], ctx, peer, sent);
    }
    """
    for rank in (4, 7, 15):
        direct = extract_explicit_schedule(alternate.replace("<0>", f"<{rank}>").replace("[0]", f"[{rank}]"), "Other")
        assert [node["root"] for node in direct.nodes] == [rank, rank]
        routed = extract_explicit_schedule(
            routed_root.replace("<0>", f"<{rank}>").replace("[0]", f"[{rank}]"), "RoutedRoot"
        )
        assert routed.nodes[0]["root"] == rank and routed.bounds == (("out", str(rank)),)
    for operand_root, error in (("3", "matching fixed root"), ("4294967295", "out of range")):
        code = alternate.replace("<0>(mid)", "<4>(mid)")
        code = code.replace("<0>(in)", f"<{operand_root}>(in)").replace("<0>(out)", f"<{operand_root}>(out)")
        try:
            extract_explicit_schedule(code, "Other")
        except ExtractError as exc:
            assert error in str(exc)
        else:
            raise ExtractError(f"accepted invalid fixed root operand {operand_root}")

    sample = """
    __ccu__ bool SampleSignal(Signal& local, int32_t expected, WaitCmp cmp)
    {
        auto ctx = ccu::GetContext();
        return TTEST<CollEngine::CCU>(local, expected, cmp, ctx);
    }
    """
    source = """
    __global__ __aicore__ void Probe() {
        bool ok = SampleSignal(local, SampleSignal(local, 0, WaitCmp::EQ) ? 1 : 0, WaitCmp::EQ);
    }
    """
    lowered, _ = lower_explicit_calls(source, "Probe", [extract_explicit_schedule(sample, "SampleSignal")])
    submit = "pto::comm::ccu::detail::SubmitRouted_SampleSignal"
    test = "pto::comm::ccu::TestCcuRoutedSample"
    inner = f"{test}({submit}(ptoCcuContext_SampleSignal, local, 0, WaitCmp::EQ))"
    outer = f"{test}({submit}(ptoCcuContext_SampleSignal, local, {inner} ? 1 : 0, WaitCmp::EQ))"
    assert f"bool ok = {outer};" in lowered

    different_source = explicit.replace("(out, scratch,", "(out, in[0],")
    observed_scratch = explicit.replace("return TBROADCAST", "ObserveInGm(scratch); return TBROADCAST")
    for unsupported in (different_source, observed_scratch, explicit + different_source):
        try:
            extract_explicit_schedule(unsupported, "AllReduce")
        except ExtractError:
            pass
        else:
            raise ExtractError("accepted a schedule without a proven private Reduce-to-Broadcast handoff")
    aiv = """
    __global__ __aicore__ void Compute(Input input) {
        // AllReduce(x, y); } is a comment
        if (!AllReduce(in, out).Wait()) trap();
        ObserveInAiv(out);
        auto p2p = pto::comm::ccu::GetContext(/* bind P2P */);
        if (!TPUT_ASYNC<CollEngine::CCU>(dst, src, p2p, peer).Wait()) trap();
        FinishCcu(p2p);
    }
    """
    # Call order differs from declaration order. A forward declaration and comments must not select an entry.
    discovery_source = "__global__ __aicore__ void Compute(Input input);\n" + aiv.replace(
        "        if (!AllReduce", "        Other(in, mid, out);\n        if (!AllReduce"
    )
    discovery_source += """
    __global__ __aicore__ void Unrelated() { /* AllReduce(in, out).Wait(); */ }
    """
    caller, functions = discover_explicit_entry(explicit + alternate + explicit, discovery_source, [], None)
    if (caller, functions) != ("Compute", ["AllReduce", "Other"]):
        raise ExtractError("discovery did not preserve the CCU context order")
    try:
        discover_explicit_entry(explicit, aiv + "__global__ __aicore__ void Extra() { AllReduce(in, out); }", [], None)
    except ExtractError as exc:
        if "multiple AIV entries" not in str(exc):
            raise
    else:
        raise ExtractError("discovery silently selected one of two AIV entries")

    lowered, has_p2p = lower_explicit_calls(aiv, "Compute", entries)
    if not has_p2p or "CcuP2pMission> Compute" not in programs:
        raise ExtractError("the kernel descriptor missed the P2P mission")
    for fragment in (
        "SubmitCcuProgram(in, out, ptoCcuContext_AllReduce).Wait()",
        "ObserveInAiv(out)",
        "auto p2p = ptoCcuContext_P2p",
        "TPUT_ASYNC<CollEngine::CCU>(dst, src, p2p, peer)",
    ):
        if fragment not in lowered:
            raise ExtractError(f"multi-entry lowering lost {fragment}")
    p2p_only = """
    __global__ __aicore__ void Copy() {
        auto ctx = ccu::GetContext();
        if (!TGET_ASYNC<CollEngine::CCU>(dst, src, ctx, peer).Wait()) trap();
        FinishCcu(ctx);
    }
    """
    lowered, has_p2p = lower_explicit_calls(p2p_only, "Copy", [])
    if not has_p2p or "auto ctx = ptoCcuContext_P2p;" not in lowered:
        raise ExtractError("P2P-only lowering lost its context")
    engine_calls = """
    void MixedEngines() {
        TPUT_ASYNC<DmaEngine::URMA>(dst, src, session, peer);
        TPUT(dst, src, tile);
        auto ccu = TPUT_ASYNC<::pto::comm::CollEngine :: CCU>(dst, src, ctx, peer);
        if (!ccu.Wait()) trap();
        TWAIT<CollEngine::CCU>(signal, 0, WaitCmp::EQ, ctx);
    }
    """
    calls = _calls_in(function_bodies(engine_calls, "MixedEngines")[0])
    if [call["op"] for call in calls] != ["TPUT_ASYNC", "TWAIT"]:
        raise ExtractError("wrong engine recognition in a mixed AIV kernel")
    annotated = explicit.replace("__ccu__", '[[clang::annotate("pto_ccu")]] __attribute__((cce_aicore))')
    if [name for name, *_ in ccu_definitions(annotated)] != ["AllReduce"]:
        raise ExtractError("ccu_definitions missed annotated __ccu__ expansion")
    annotated_program = extract_explicit_schedule(annotated, "AllReduce")
    if annotated_program != extract_explicit_schedule(explicit, "AllReduce"):
        raise ExtractError("annotated __ccu__ expansion produced a different program")
    combined = (
        explicit
        + """
    __global__ __aicore__ void Combined(ParallelGroup<Gm>& in, ParallelGroup<Gm>& out)
    {
        auto event = AllReduce(in, out);
        event.Wait();
    }
    """
    )
    combined_caller, combined_fns = discover_explicit_entry(combined, combined, [], None)
    if combined_caller != "Combined" or combined_fns != ["AllReduce"]:
        raise ExtractError("single-file discovery failed")
    combined_lowered, _ = lower_explicit_calls(combined, "Combined", [annotated_program])
    if "__ccu__" in combined_lowered or "SubmitCcuProgram(in, out, ptoCcuContext_AllReduce)" not in combined_lowered:
        raise ExtractError("single-file lowering failed to strip __ccu__ or lower call")
    for qualifier in ("__aicore__", "AICORE", "[aicore]", "__attribute__((cce_aicore))"):
        variant = combined.replace("__global__ __aicore__", f"__global__ {qualifier}")
        unrelated = f"__global__ {qualifier} void Unused() {{ /* AllReduce(in, out); */ }}\n"
        if classify_ccu_source(explicit + unrelated) != "SPLIT":
            raise ExtractError(f"unrelated {qualifier} kernel masked the separate AIV caller")
        if classify_ccu_source(variant, unrelated) != "SINGLE":
            raise ExtractError(f"unrelated source masked the single-file caller with {qualifier}")
        disabled = f"#if 0\n__global__ {qualifier} void Dead() {{ AllReduce(in, out); }}\n#endif\n"
        if classify_ccu_source(explicit + "\n" + disabled, aiv) != "SPLIT":
            raise ExtractError(f"disabled {qualifier} kernel masked the separate AIV caller")
        if classify_ccu_source(variant) != "SINGLE":
            raise ExtractError(f"missed single-file caller with {qualifier}")
        if discover_explicit_entry(annotated, variant, [], None) != ("Combined", ["AllReduce"]):
            raise ExtractError(f"missed AIV entry with {qualifier}")
        lowered_variant, _ = lower_explicit_calls(variant, "Combined", [annotated_program])
        if lowered_variant != combined_lowered.replace("__global__ __aicore__", f"__global__ {qualifier}"):
            raise ExtractError(f"inconsistent AIV lowering with {qualifier}")
    if classify_ccu_source(explicit + p2p_only) != "SINGLE":
        raise ExtractError("missed single-file P2P context binding")
    dead_call = "__global__ AICORE void Unused() {\n#if ENABLED\nAllReduce(in, out);\n#endif\n}\n"
    candidates = [(dead_call, {1, 5}), (aiv, None)]
    if select_explicit_entry(explicit, candidates, [], None)[:2] != ("Compute", ["AllReduce"]):
        raise ExtractError("inactive call in an active AIV kernel masked the separate caller")
    conditional = dead_call.replace("AllReduce(in, out);", "AllReduce(disabled);").replace(
        "#endif", "#else\nAllReduce(in, out);\n#endif"
    )
    lowered, _ = lower_explicit_calls(conditional, "Unused", [annotated_program], {1, 5, 7})
    if "AllReduce(disabled);" not in lowered or "SubmitCcuProgram(in, out, ptoCcuContext_AllReduce)" not in lowered:
        raise ExtractError("lowering must only rewrite active calls")
    wrapped = "__global__ AICORE void Wrapped() {\nDROP(AllReduce(unused))\nCHECK_EVENT(\n    AllReduce(in, out)\n);\n}"
    live = {1, 3, 6}
    caller, functions = discover_explicit_entry(explicit, wrapped, [], None, live)
    lowered, _ = lower_explicit_calls(wrapped, caller, [annotated_program], live)
    if functions != ["AllReduce"] or "CHECK_EVENT(\n    pto::comm::ccu::SubmitCcuProgram(in, out," not in lowered:
        raise ExtractError("multiline macro argument lost its active CCU call")
    helper = 'extern "C" int companion_probe() { return 42; }\n'
    inactive = helper + dead_call
    if classify_ccu_source(combined, inactive) != "SPLIT":
        raise ExtractError("conditional companion was not retained")
    pair = [(inactive, {1, 2, 6}), (combined, None)]
    _, _, selected = select_explicit_entry(explicit, pair, [], None)
    if paired_outputs(pair, selected, combined_lowered) != (inactive, combined_lowered):
        raise ExtractError("lowering dropped or duplicated the companion's helper")
    pair = [(aiv, None), (helper + explicit, None)]
    _, _, selected = select_explicit_entry(explicit, pair, [], None)
    lowered_aiv, _ = lower_explicit_calls(aiv, "Compute", [annotated_program])
    outputs = paired_outputs(pair, selected, lowered_aiv)
    if outputs != (lowered_aiv, helper + strip_ccu_definitions(explicit)):
        raise ExtractError("lowering dropped or duplicated the CCU source's helper")
    colliding = "namespace unrelated { void AllReduce(int x) { (void)x; } }\n" + explicit
    if extract_explicit_schedule(colliding, "AllReduce") != annotated_program:
        raise ExtractError("unrelated same-named function collided with __ccu__ body extraction")
    commented_global = "// invoked from __global__ __aicore__ void Fake()\n" + explicit
    if next(function_definitions(mask_cpp_source(commented_global), AIV_DECLARATION), None) is not None:
        raise ExtractError("commented __global__ falsely matched as AIV entry")
    disabled_aiv = (
        explicit + "\n#if 0\n__global__ __aicore__ void Dead(ParallelGroup<Gm>& in, ParallelGroup<Gm>& out)"
        " { AllReduce(in, out).Wait(); }\n#endif\n"
        + "__global__ __aicore__ void Live(ParallelGroup<Gm>& in, ParallelGroup<Gm>& out)"
        " { AllReduce(in, out).Wait(); }\n"
    )
    live_line = (
        disabled_aiv.splitlines().index(
            "__global__ __aicore__ void Live(ParallelGroup<Gm>& in, ParallelGroup<Gm>& out) { AllReduce(in, out).Wait(); }"
        )
        + 1
    )
    active_lines = active_source_lines(f'# {live_line} "/v/aiv.cpp" 2\nvoid Live() {{}}\n', "/v/aiv.cpp", "/")
    if discover_explicit_entry(disabled_aiv, disabled_aiv, [], None, active_lines) != ("Live", ["AllReduce"]):
        raise ExtractError("disabled AIV entry was not filtered out by active_source_lines")
    lowered_live, _ = lower_explicit_calls(disabled_aiv, "Live", [annotated_program], active_lines)
    if lowered_live.count("SubmitCcuProgram(in, out, ptoCcuContext_AllReduce)") != 1:
        raise ExtractError("disabled AIV branch was erroneously lowered")
    try:
        extract_schedule(engine_calls, "MixedEngines")
    except ExtractError as exc:
        if "requires a point-to-point mission" not in str(exc):
            raise
    else:
        raise ExtractError("P2P was silently omitted by the collective schedule generator")
    print("[ccu-fusion] extractor self-test passed", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--find-ccu-sources", nargs="+", help="List source files that define an explicit CCU function")
    parser.add_argument(
        "--classify-ccu-sources",
        nargs="+",
        help="Print SINGLE or SPLIT followed by the path of each explicit CCU source",
    )
    parser.add_argument("--target-sources", nargs="+", default=[], help="Regular C++ sources in this CMake target")
    parser.add_argument("--compiler")
    parser.add_argument("--source")
    parser.add_argument("--args-file")
    parser.add_argument("--preprocessed")
    parser.add_argument("--explicit-ccu", action="store_true")
    parser.add_argument("--aiv-source")
    parser.add_argument("--aiv-output")
    parser.add_argument("--ccu-output", help="Separate translation unit for a CCU source that may also be the caller")
    parser.add_argument("--aiv-function")
    parser.add_argument("--function", action="append", help="CCU function to extract; repeat for explicit entries")
    parser.add_argument("--output")
    parser.add_argument("--depfile", help="Write Makefile-format header dependencies discovered by preprocessing")
    parser.add_argument("--depfile-target", help="Target path recorded on the left-hand side of --depfile")
    parser.add_argument("--expect-stages", help="Comma-separated single mission, e.g. Reduce,Broadcast")
    parser.add_argument("--verify", help="Check an already generated header after -xcce")
    args = parser.parse_args()
    expected = args.expect_stages.split(",") if args.expect_stages else None

    if args.self_test:
        self_test()
        return 0
    if args.find_ccu_sources:
        for source in args.find_ccu_sources:
            if next(ccu_definitions(Path(source).read_text()), None) is not None:
                print(source)
        return 0
    if args.classify_ccu_sources:
        classify_ccu_sources(args.classify_ccu_sources, args.target_sources)
        return 0
    if args.verify:
        nodes = parse_header(Path(args.verify).read_text())
        missions = check_stages(nodes, expected)
        stage_text = " -> ".join(missions[0]) if len(missions) == 1 else str(missions)
        print(f"[ccu-fusion] after -xcce: {stage_text}", file=sys.stderr)
        return 0
    functions = args.function or []
    if not args.output or (not args.explicit_ccu and len(functions) != 1):
        parser.error("--output is required; the implicit extractor requires exactly one --function")
    if args.explicit_ccu and not (args.aiv_source and args.aiv_output):
        parser.error("explicit CCU requires --aiv-source and --aiv-output")
    if args.ccu_output and not (args.explicit_ccu and args.source and args.compiler and args.args_file):
        parser.error("--ccu-output requires explicit CCU with compiler preprocessing")
    if args.explicit_ccu and args.aiv_function and not re.fullmatch(r"[A-Za-z_]\w*", args.aiv_function):
        parser.error("--aiv-function must be a C++ identifier")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    text = ""
    aiv_text = None
    out_dir = str(Path(args.output).parent)
    preprocess_args = None
    if functions or (args.explicit_ccu and (args.preprocessed or args.source)):
        if args.preprocessed:
            text = Path(args.preprocessed).read_text(errors="replace")
        else:
            if not args.compiler or not args.source or not args.args_file:
                parser.error("--compiler, --source, and --args-file are required")
            preprocess_args = load_args(args.args_file)
            text = preprocess(args.compiler, args.source, preprocess_args, out_dir)
    if args.explicit_ccu:
        source = Path(args.aiv_source).read_text()
        active_lines = None
        same_file = args.source and os.path.realpath(args.source) == os.path.realpath(args.aiv_source)
        if args.ccu_output and (same_file or args.aiv_function):
            parser.error("--ccu-output requires two sources and automatic caller discovery")
        if args.compiler and args.args_file:
            if same_file:
                aiv_text = text
            else:
                preprocess_args = preprocess_args or load_args(args.args_file)
                aiv_text = preprocess(args.compiler, args.aiv_source, preprocess_args, out_dir)
            active_lines = active_source_lines(aiv_text, args.aiv_source, out_dir)
        caller = args.aiv_function
        if not caller or (not functions and text):
            candidates = [(source, active_lines)]
            if active_lines is not None and args.source and not same_file and not caller:
                ccu_lines = active_source_lines(text, args.source, out_dir)
                candidates.append((Path(args.source).read_text(), ccu_lines))
            caller, inferred, selected = select_explicit_entry(text, candidates, functions, caller)
            source, active_lines = candidates[selected]
            functions = functions or inferred
        names = [cpp_function_name(function) for function in functions]
        if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z_]\w*", f) for f in functions):
            parser.error("explicit functions must be distinct C++ identifiers with distinct generated names")
        programs = [extract_explicit_schedule(text, function) for function in functions]
        lowered, has_p2p = lower_explicit_calls(source, caller, programs, active_lines)
        if args.ccu_output:
            lowered, ccu_source = paired_outputs(candidates, selected, lowered)
            Path(args.ccu_output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.ccu_output).write_text(ccu_source)
        Path(args.output).write_text(render_explicit_programs(programs, caller, has_p2p))
        Path(args.aiv_output).write_text(lowered)
        if args.depfile:
            write_depfile(args.depfile, args.depfile_target or args.output, [text, aiv_text], out_dir)
        for program in programs:
            stages = " -> ".join(node["op"] for node in program.nodes)
            handoff = [str(i) for i, node in enumerate(program.nodes) if node["ms"]]
            suffix = f", MS candidates: {', '.join(handoff)}" if handoff else ", GM"
            print(f"[ccu-fusion] {program.name}: {stages}{suffix}", file=sys.stderr)
        return 0
    function = functions[0]
    nodes = extract_schedule(text, function)
    write_schedule(Path(args.output), function, nodes, expected)
    if args.depfile:
        write_depfile(args.depfile, args.depfile_target or args.output, [text], out_dir)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ExtractError, OSError) as exc:
        print(f"[ccu-fusion] {exc}", file=sys.stderr)
        sys.exit(1)
