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
"""Generate CCU fusion plans and lower AIV call sites.

Collect instructions and logical operands in source order, then resolve each
read against reaching definitions before assigning launch buffer slots.
An explicit event orders stages even if they share no data. A unique direct
producer can also order two stages without an explicit event. Only a
private value with a single compatible consumer may bypass GM.

Inline lowering contracts compatible chains in the combined AIV/CCU dependency
graph. A stable topological order preserves synchronization, side effects and
the original launch buffer layout. Control flow that can skip a mission and
unrepresentable bindings are rejected.
"""

import argparse
import heapq
import os
import re
import shlex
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
    temporary_names: tuple
    compact: bool
    params: tuple = ()
    result: str = "CcuEvent"
    bounds: tuple = ()
    parts: tuple = ()
    global_slots: tuple = ()

    @property
    def temporary_count(self):
        return len(self.temporary_names)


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
        return path.replace("$", "$$").replace("#", r"\#").replace(" ", r"\ ")

    body = "".join(f" \\\n  {escape_depfile_path(dep)}" for dep in sorted(deps))
    Path(depfile_path).parent.mkdir(parents=True, exist_ok=True)
    Path(depfile_path).write_text(f"{escape_depfile_path(str(target_output))}:{body}\n")


def active_source_lines(preprocessed, source_path, cwd):
    target = os.path.realpath(source_path)
    in_source = False
    found_source = False
    lineno = 1
    active = set()
    for line in preprocessed.splitlines():
        match = LINE_MARKER.match(line)
        if match:
            lineno = int(match[1])
            path = _marker_path(match, cwd)
            in_source = bool(path) and os.path.realpath(path) == target
            found_source = found_source or in_source
            continue
        if in_source and line.strip():
            active.add(lineno)
        lineno += 1
    return active if found_source else None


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
        if CCU_TEMPLATE.search(arg_text) and _calls_in(arg_text):
            raise ExtractError("bind nested CCU instructions to separate stage events")
        calls.append(
            {
                "op": CCU_OPS[name],
                "bind": _binding_name(body, i),
                "args": _split_args(arg_text),
                "at": i,
                "end": close_paren + 1,
            }
        )
        i = close_paren + 1
    return calls


def _assignments(body):
    """Field copies and brace captures, e.g. state.ready = state.reduce and state.reduce = {event, ...}."""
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
                    source = inner[0] if inner and re.fullmatch(_PATH, inner[0]) else ""
                    found.append({"at": i, "dst": lhs, "src": source})
                    i = close + 1
                    continue
                match = re.match(rf"{_PATH}(?=\s*;)", body[right:])
                if match:
                    found.append({"at": i, "dst": lhs, "src": match.group(0)})
                elif not re.match(r"(?:CcuFusionEdge\s*\(\s*)?[\w:]*T[A-Z_]+\s*<", body[right:]):
                    found.append({"at": i, "dst": lhs, "src": ""})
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
    """Inspect legacy AIV calls. This mode describes events and never rewrites AIV code."""
    body = mask_cpp_source(body)
    calls = _calls_in(body)
    if not calls:
        raise ExtractError("function has no TXX<CollEngine::CCU> call")
    items = sorted(calls + _assignments(body), key=lambda item: item["at"])
    aliases = {}
    nodes = []
    pending = []
    field_copies = {}
    for item in items:
        if "op" not in item:
            dst, src = item["dst"], item["src"]
            producer = _lookup(aliases, src)
            _remember(aliases, dst, producer)
            if "." in dst:
                field_copies.setdefault(dst, set()).add(producer if producer is not None else src)
            continue
        if item["op"] in P2P_OPS:
            raise ExtractError(f"{item['op']}<CollEngine::CCU> requires a point-to-point mission")
        if len(item["args"]) < 2:
            raise ExtractError(f"missing operands for {item['op']}")
        # Preserve the event version at this use. Later reassignments must
        # never retroactively change it. Only struct fields may be loop-carried.
        producers = set()
        unresolved = []
        for arg in item["args"][2:]:
            source = _lookup(aliases, arg)
            if source is not None:
                producers.add(source)
            elif arg.endswith(".event"):
                unresolved.append(arg)
        bind = item["bind"]
        if bind and nodes and nodes[-1]["bind"] == bind and not producers:
            # The legacy inspector accepts identical alternatives of an if/else.
            previous = nodes[-1]
            gap = body[previous["end"] : item["at"]]
            if (previous["op"], previous["args"]) == (item["op"], item["args"]) and re.fullmatch(
                rf"\s*\)?\s*;\s*\}}\s*else\s*\{{\s*{re.escape(bind)}\s*=\s*(?:CcuFusionEdge\s*\(\s*)?[\w:]*", gap
            ):
                _remember(aliases, bind, len(nodes) - 1)
                continue
        if bind:
            _remember(aliases, bind, len(nodes))
        pending.append((producers, unresolved))
        nodes.append(dict(item))

    def loop_source(path, seen):
        for field in _event_paths(path):
            if field in field_copies:
                choices = field_copies[field]
                if field in seen or len(choices) != 1:
                    raise ExtractError(f"ambiguous loop-carried event {field}")
                source = next(iter(choices))
                return source if isinstance(source, int) else loop_source(source, seen | {field})
        return None

    for node, (producers, unresolved) in zip(nodes, pending):
        for path in unresolved:
            source = loop_source(path, set())
            if source is not None:
                producers.add(source)
        if len(producers) > 1:
            raise ExtractError(f"{node['op']} consumes {len(producers)} upstream events")
        node["event_in"] = next(iter(producers), None)
        del node["end"], node["at"]
    nodes = _order_nodes(nodes)
    accesses = []
    for node in nodes:
        src, dst, *_ = EXPLICIT_OPS[node["op"]]
        operands = ["".join(arg.split()) for arg in node["args"][:2]]
        source = operands[src] if re.fullmatch(_PATH, operands[src]) else ""
        outputs = (operands[dst],) if re.fullmatch(_PATH, operands[dst]) else ()
        events = () if node["event_in"] is None else (node["event_in"],)
        accesses.append(StageAccess(source, outputs, events))
    link_def_use(nodes, accesses)
    return nodes


def extract_schedule(preprocessed, function):
    text = mask_cpp_source(strip_line_markers(preprocessed))
    bodies = function_bodies(text, function)
    if not bodies:
        raise ExtractError(f"preprocessed kernel has no definition of {function}")
    schedules = [schedule_from_calls(body) for body in bodies]
    for other in schedules[1:]:
        if other != schedules[0]:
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


def registration_namespace(target, source):
    def component(name):
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_]*", name) and "__" not in name and not name.startswith("encoded_"):
            return name
        return "encoded_" + name.encode("utf-8").hex()

    return f"pto_ccu_generated::target_{component(target)}::source_{component(Path(source).stem)}"


def reordered_buffer_pairs(program):
    """Check runtime aliases only for accesses whose relative order changed."""
    source = {node["bind"]: i for i, node in enumerate(program.nodes)}
    order = [source[node["bind"]] for part in program.parts for node in part.nodes]
    pairs = set()
    for pos, i in enumerate(order):
        for j in order[:pos]:
            if j > i:
                a, b = program.nodes[i], program.nodes[j]
                for first, second in ((a["dst"], b["src"]), (a["src"], b["dst"]), (a["dst"], b["dst"])):
                    pairs.add(tuple(sorted((first, second))))
    return sorted(pairs)


def render_explicit_programs(programs, caller, has_p2p, namespace="pto_ccu_generated"):
    partitioned = len(programs) == 1 and programs[0].parts
    header = "ccu_register"
    if partitioned:
        parent = programs[0]
        programs = parent.parts
        header = "ccu_partition_register"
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
        slots = ""
        if program.temporary_names and not compact:
            names = [*views, *program.temporary_names]
            slots = "    // LaunchArgs::buffers " + ", ".join(f"[{i}] {name}" for i, name in enumerate(names)) + "\n"
        if partitioned:
            indices = ", ".join(f"{i}u" for i in program.global_slots)
            slots = f"    inline static constexpr std::array<uint32_t, {len(program.global_slots)}> kGlobalSlots{{{indices}}};\n"
            if program is programs[0]:
                pairs = reordered_buffer_pairs(parent)
                entries = ", ".join(f"{{{a}u, {b}u}}" for a, b in pairs)
                slots += (
                    f"    inline static constexpr std::array<std::array<uint32_t, 2>, {len(pairs)}> "
                    f"kDisjointSlots{{{{{entries}}}}};\n"
                )
        declarations.append(f"""struct {cpp_function_name(function)} {{
{slots}    using Fusion = pto::comm::ccu::CcuFusion<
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
    if partitioned:
        names = [*parent.views, *parent.temporary_names]
        if not parent.compact:
            body += "\n// LaunchArgs::buffers " + ", ".join(f"[{i}] {name}" for i, name in enumerate(names))
        types = ", ".join(cpp_function_name(p.name) for p in programs)
        missions = [
            f"pto::comm::ccu::detail::CcuPartitionedMission<{str(parent.compact).lower()}, {len(names)}u, {types}>"
        ]
    mission_types = ",\n    ".join(missions)
    return f"""// Generated by tools/ccu/extract_ccu_fusion.py from Bisheng -E output.
#pragma once

#include "pto/comm/async/ccu/{header}.hpp"

namespace {namespace} {{
{body}

inline constexpr pto::comm::ccu::CcuKernel<
    {mission_types}> {caller}{{}};
}} // namespace {namespace}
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
INLINE_ARITY = {opcode: EXPLICIT_OPS[op][2] for opcode, op in OPS.items()}
INLINE_ARITY.update(TGET_ASYNC=3, TPUT_ASYNC=3)
INLINE_CALL = (
    rf"(?<![\w:.])(?:::)?(?:pto::comm::)?(?P<instruction>{'|'.join(INLINE_ARITY)})\s*<\s*{CCU_ENGINE}\s*>\s*\("
)
SCRATCH_BINDING = rf"auto\s+({IDENTIFIER})\s*=\s*ccu::ScratchLike\s*\(\s*({IDENTIFIER})\s*\[\s*0\s*\]\s*\)"
INLINE_BINDING = re.compile(
    rf"(?<=[;{{}}])\s*(?P<binding>(?:const\s+)?auto\s+(?P<event>{IDENTIFIER}))\s*=\s*{INLINE_CALL}"
)
ALIAS_BINDING = (
    rf"(?:const\s+)?auto(?:\s+|\s*(?P<reference>&)\s*)(?P<alias>{IDENTIFIER})\s*=\s*(?P<target>{IDENTIFIER})"
)
INLINE_LOCAL = re.compile(rf"(?<=[;{{}}])\s*((?P<scratch>{SCRATCH_BINDING})|{ALIAS_BINDING})\s*;")
LOCAL_EVENT_BINDING = re.compile(
    rf"(?<![\w:])(?:(?:const|volatile|static|constexpr)\s+|\[\[[^\]]*\]\]\s*)*"
    rf"(?:auto|(?:::)?(?:pto::comm::)?(?:CcuEvent|CcuExecContext))"
    rf"(?:\s+|\s*[&*]+\s*)(?P<name>{IDENTIFIER})(?=\s*[;=({{])"
)
UNBRACED_BODY = re.compile(rf"(?:\)|\b(?:else|do))(?:\s*{IDENTIFIER}\s*:(?!:))*\s*$")
MAX_PROGRAM_STAGES = 32  # CcuWorkItemPolicy uses uint32_t stage masks.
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


ROOTED_VIEW = rf"ccu::WithRoot\s*<\s*({RANK_INDEX})\s*>\s*\(\s*({IDENTIFIER})\s*\)"


def parse_rank_index(text):
    rank = int(text)
    if rank >= 2**31:
        raise ExtractError(f"rank index {rank} is out of range")
    return rank


class StageAccess(NamedTuple):
    """Logical operands before ABI slot remapping. A put-notify defines two values."""

    source: str
    outputs: tuple
    events: tuple


def access_location(operand, node, *, write):
    """Return the group and optional rank touched by this access."""
    name, _, rank = operand.rstrip("]").partition("[")
    if node.get("root") is not None and node["op"] == ("Reduce" if write else "Broadcast"):
        rank = str(node["root"])
    return name, rank


def reaching_definitions(writes, rank):
    """Walk writes backwards to the last covering write, retaining possible indexed aliases."""
    reaching = []
    covered = set()
    for writer, part in reversed(writes):
        if not part or rank == part:
            reaching.append(writer)
            break
        if part in covered:
            continue
        covered.add(part)
        if rank.isdigit() and part.isdigit():
            continue
        # A dynamic subscript may alias a different subscript. A partial
        # write alone cannot define an entire group.
        reaching.append(writer)
    else:
        reaching.append(None)  # External input or an uninitialized private value.
    return tuple(reaching)


def link_def_use(nodes, accesses):
    """Build both directions of the data and event graph before selecting any handoff."""
    definitions = {}
    for i, (node, access) in enumerate(zip(nodes, accesses)):
        name, rank = access_location(access.source, node, write=False)
        inputs = reaching_definitions(definitions.get(name, ()), rank) if name else ()
        node["data_defs"] = inputs
        node["data_in"] = inputs[0] if len(inputs) == 1 else None
        node["data_uses"] = []
        node["event_uses"] = []
        for producer in inputs:
            if producer is not None:
                nodes[producer]["data_uses"].append(i)
        for producer in access.events:
            nodes[producer]["event_uses"].append(i)
        for output in access.outputs:
            name, rank = access_location(output, node, write=True)
            if rank:
                definitions.setdefault(name, []).append((i, rank))
            else:
                definitions[name] = [(i, "")]


def analyze_def_use(function, nodes, accesses, private, *, routed=False, inline=False):
    link_def_use(nodes, accesses)
    for i, (node, access) in enumerate(zip(nodes, accesses)):
        where = f"{function}, stage {i + 1} ({node['op']})"
        producer = node["data_in"]
        if access.source in private and producer is None:
            raise ExtractError(f"{where}: uninitialized temporary {access.source} on the requested root or rank")

        # Explicit programs already describe one linear mission. Inline
        # stages get their execution predecessors after graph partitioning.
        if i and not routed and not inline and i - 1 not in access.events and producer != i - 1:
            raise ExtractError(f"{where}: no event or reaching data definition from the preceding stage")
        node["event_in"] = i - 1 if i and (routed or i - 1 in access.events or producer == i - 1) else None
        node["ms"] = False
        if producer is not None and (inline or producer == i - 1) and access.source in private:
            previous = nodes[producer]
            # These are the EmitExporting / MakeMsChunkSink implementations.
            # Registration still checks the hardware budget and FORCE_GM.
            previous["ms"] = (
                previous["op"] == "Reduce"
                and node["op"] == "Broadcast"
                and previous["root"] == node["root"]
                and previous["data_uses"] == [i]
            )


def explicit_body(function, body, views):
    return parse_program(function, body, dict.fromkeys(views, "group"), "CcuEvent", routed=False)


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


def routed_call(op, operands, suffix, index, work_name):
    work = f"{work_name}, {index}u, "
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
    return parse_program(function, body, parameters, result, routed=True)


class ProgramBindings:
    """Names visible at one program point in the supported straight-line CCU dialect."""

    def __init__(self, parameters, inline):
        self.inline = inline
        self.references = {name for name, kind in parameters.items() if kind in ("signal", "tensor")}
        self.views = [name for name, kind in parameters.items() if kind == "group"]
        self.scratch = {}
        self.declared = set(parameters)
        self.aliases = {}
        self.contexts = set()
        self.events = {}
        self.roots = {}
        self.owners = {}

    def declare(self, name):
        if name in self.declared:
            raise ExtractError(f"duplicate declaration of {name}")
        self.declared.add(name)

    def local(self, statement, started):
        ctx = re.fullmatch(rf"auto\s+({IDENTIFIER})\s*=\s*ccu::GetContext\s*\(\s*\)", statement)
        scratch = re.fullmatch(SCRATCH_BINDING, statement)
        alias = re.fullmatch(ALIAS_BINDING, statement)
        if ctx:
            if self.inline or started:
                raise ExtractError("declare contexts before explicit stages")
            self.declare(ctx[1])
            self.contexts.add(ctx[1])
        elif scratch:
            self.declare(scratch[1])
            self.scratch[scratch[1]] = self.aliases.get(scratch[2], scratch[2])
        elif alias:
            name, target = alias["alias"], alias["target"]
            self.declare(name)
            target = self.aliases.get(target, target)
            if target in self.events:
                self.events[name] = self.events[target]
            elif alias["reference"] and (target in self.views or target in self.scratch or target in self.references):
                self.aliases[name] = target
            else:
                raise ExtractError(f"cannot prove a view reference or event copy for {name}")
        else:
            return False
        return True

    def routed_operand(self, arg):
        name, bracket, index = arg.partition("[")
        name = name.strip()
        return self.aliases.get(name, name) + bracket + index

    def inline_transfer(self, operands, peer):
        """Infer only named tensors, ParallelGroup elements and scalar ranks."""
        params = {}

        def bind(name, kind):
            if name in self.scratch or name in self.events or name in self.aliases:
                raise ExtractError(f"invalid inline {kind} operand {name}")
            if params.setdefault(name, kind) != kind:
                raise ExtractError(f"inconsistent inline operand {name}")

        for operand in operands:
            match = re.fullmatch(rf"({IDENTIFIER})(?:\s*\[\s*({IDENTIFIER}|{RANK_INDEX})\s*\])?", operand)
            if not match:
                raise ExtractError(f"invalid tensor operand {operand}")
            name, index = match.groups()
            bind(name, "group" if index else "tensor")
            self.references.add(name)
            if index and not index.isdigit():
                bind(index, "peer")
        if re.fullmatch(IDENTIFIER, peer):
            bind(peer, "peer")
        return params

    def collective(self, op, args):
        src, dst, _, reduce_index = EXPLICIT_OPS[op]
        root_view = re.fullmatch(ROOTED_VIEW, args[0])
        root = parse_rank_index(root_view[1]) if root_view else None
        rooted_operand = re.fullmatch(ROOTED_VIEW, args[1])
        if rooted_operand and (op in ("Gather", "Scatter") or parse_rank_index(rooted_operand[1]) != root):
            raise ExtractError("rooted collective operand requires the matching fixed root")
        names = []
        for arg, rooted in zip(args, (root_view, rooted_operand)):
            name = rooted[2] if rooted else arg
            name = self.aliases.get(name, name)
            if name not in self.views and name not in self.scratch:
                if not self.inline or not re.fullmatch(IDENTIFIER, name):
                    raise ExtractError("expected a named GM view or ScratchLike value")
                self.declare(name)
                self.views.append(name)
            names.append(name)
        if names[src] == names[dst]:
            raise ExtractError("collective operands must be distinct rank-indexed views")
        if self.roots.setdefault(names[0], root) != root:
            raise ExtractError(f"incompatible roots for view {names[0]}")
        for name, root_owned in ((names[src], op == "Scatter"), (names[dst], op == "Gather")):
            owner = ("root", root) if root_owned else ("rank", None)
            if self.owners.setdefault(name, owner) != owner:
                raise ExtractError(f"incompatible rank layout for view {name}")
        reduce = "Sum"
        if reduce_index is not None:
            reduction = re.fullmatch(r"(?:::)?(?:pto::comm::)?ReduceOp::(Sum|Min|Max)", args[reduce_index])
            if not reduction:
                raise ExtractError("TREDUCE requires Sum, Min, or Max")
            reduce = reduction[1]
        return names[src], names[dst], root, reduce


def assign_slots(function, bindings, nodes, accesses, routed):
    """Convert names to ABI slots only after all reads have been resolved."""
    used = set()
    for node, access in zip(nodes, accesses):
        if "route" not in node:
            used.add(access.source)
            used.update(access.outputs)
    if not set(bindings.scratch.values()).issubset(bindings.views):
        raise ExtractError(f"{function}: ScratchLike must name an external ParallelGroup")
    if (bindings.inline or not routed) and used != set(bindings.views) | set(bindings.scratch):
        raise ExtractError(f"{function}: each declared view and temporary must be used")
    views = [name for name in bindings.views if name in used]
    temporary_names = tuple(name for name in bindings.scratch if name in used)
    if len(views) > MAX_EXPLICIT_VIEWS or (not routed and not views):
        raise ExtractError(f"{function}: expected 1 to {MAX_EXPLICIT_VIEWS} collective views")
    slots = {name: i for i, name in enumerate([*views, *temporary_names])}
    for node, access in zip(nodes, accesses):
        if "route" in node:
            node["src"] = node["dst"] = MAX_EXPLICIT_VIEWS
        else:
            node["src"] = slots[access.source]
            node["dst"] = slots[access.outputs[0]]
    return views, temporary_names


def parse_program(function, body, parameters, result, *, routed, inline=False):
    bindings = ProgramBindings(parameters, inline)
    used_contexts = set()
    accesses = []
    bounds = set()
    nodes = []
    returned = False
    may_timeout = False
    opcodes = "|".join(CCU_OPS)
    statements = [part.strip() for part in body[1:-1].split(";") if part.strip()]
    for statement_index, statement in enumerate(statements):
        where = f"{function}, statement {statement_index + 1}"
        try:
            if bindings.local(statement, bool(nodes)):
                continue
            match = re.fullmatch(
                rf"(?:(?:(?:const\s+)?auto\s+({IDENTIFIER})\s*=\s*)|(return\s+))?(?:::)?(?:pto::comm::)?"
                rf"({opcodes})\s*<\s*{CCU_ENGINE}\s*>\s*\((.*)\)",
                statement,
                re.S,
            )
            if not match:
                if inline:
                    raise ExtractError("expected a standalone inline CCU instruction")
                raise ExtractError("expected a CCU primitive in a straight-line sequence")
            bind, is_return, opcode, text = match.groups()
            args = _split_args(text)
            rooted = None
            input_slot = ""
            outputs = ()
            reduce = "Sum"
            route = None
            stage = len(nodes)
            if opcode in ROUTED_STAGES:
                if not routed or (inline and opcode not in INLINE_ARITY):
                    raise ExtractError("expected a collective instruction")
                op, before_ctx, after_ctx, stage_result = ROUTED_STAGES[opcode]
                ctx_index = len(before_ctx)
                suffix_start = ctx_index if inline else ctx_index + 1
                required = suffix_start + len(after_ctx)
                if len(args) < required:
                    raise ExtractError(f"missing {opcode} operands")
                route_args = [bindings.routed_operand(arg) for arg in args[:ctx_index]]
                suffix = args[suffix_start:required]
                route_params = bindings.inline_transfer(route_args, suffix[0]) if inline else parameters
                route_bounds = set() if inline else bounds
                for operand, kind in zip(route_args + suffix, before_ctx + after_ctx):
                    check_routed_operand(operand, kind, route_params, route_bounds)
                # Keep operands symbolic until partitioning assigns local stage indices.
                route = (route_args, suffix)
                may_timeout |= op == "SignalWait"
                if op in ("Put", "Get", "PutNotify"):
                    dst_operand, input_slot = ("".join(arg.split()) for arg in route_args[:2])
                    outputs = (dst_operand, route_args[2]) if op == "PutNotify" else (dst_operand,)
                elif op == "SignalNotify":
                    outputs = (route_args[0],)
                else:
                    input_slot = route_args[0]
            else:
                if may_timeout:
                    raise ExtractError("a bounded signal wait must follow the final collective stage")
                op = OPS[opcode]
                ctx_index = EXPLICIT_OPS[op][2]
                required = ctx_index if inline else ctx_index + 1
                stage_result = "CcuEvent"
                if len(args) < required:
                    raise ExtractError(f"missing {opcode} operands")
                input_slot, output_slot, rooted, reduce = bindings.collective(op, args)
                outputs = (output_slot,)
            if (not inline and args[ctx_index] not in bindings.contexts) or any(
                dependency not in bindings.events for dependency in args[required:]
            ):
                raise ExtractError(f"{opcode} requires a local context and earlier event dependencies")
            if inline or not routed:
                if not inline:
                    if args[ctx_index] in used_contexts:
                        raise ExtractError(f"{opcode} requires its own local CCU context")
                    used_contexts.add(args[ctx_index])
                elif not bind:
                    raise ExtractError("bind inline CCU instructions with [const] auto")
                if not (bind or is_return) or len(args) > required + 1:
                    raise ExtractError(f"bind each {opcode} event and return the final stage event")
            dependencies = tuple(bindings.events[name] for name in args[required:])
            if is_return:
                if statement_index != len(statements) - 1 or stage_result != result:
                    raise ExtractError(f"{opcode} must match the final result type {result}")
                returned = True
            if stage_result == "bool" and not is_return:
                raise ExtractError("the straight-line compiler exposes a signal TTEST as the final bool result")
            if bind:
                if stage_result == "void":
                    raise ExtractError("expected a distinct event binding")
                bindings.declare(bind)
                bindings.events[bind] = stage
            accesses.append(StageAccess(input_slot, outputs, dependencies))
            nodes.append({"op": op, "root": rooted, "reduce": reduce, "bind": bind})
            if route is not None:
                nodes[-1]["route"] = route
                if inline:
                    nodes[-1]["params"] = route_params
                    nodes[-1]["bounds"] = tuple(sorted(route_bounds))
        except ExtractError as exc:
            raise ExtractError(f"{where}: {exc}") from exc
    if not 1 <= len(nodes) <= MAX_PROGRAM_STAGES or (not inline and result != "void" and not returned):
        raise ExtractError(f"{function}: expected 1 to {MAX_PROGRAM_STAGES} stages and a {result} result")
    if not routed and used_contexts != bindings.contexts:
        raise ExtractError(f"{function}: each declared context must be used")
    analyze_def_use(function, nodes, accesses, bindings.scratch, routed=routed, inline=inline)
    views, temporary_names = assign_slots(function, bindings, nodes, accesses, routed)
    if inline and routed:
        return inline_mission(ExplicitProgram(function, nodes, views, temporary_names, False))
    if not routed:
        compact = (
            len(nodes) == 2
            and len(views) == 2
            and len(temporary_names) == 1
            and nodes[0]["ms"]
            and nodes[0]["src"] == 0
            and nodes[1]["dst"] == 1
            and nodes[0]["root"] is None
        )
        return ExplicitProgram(function, nodes, views, temporary_names, compact)
    return ExplicitProgram(
        function, nodes, views, temporary_names, False, tuple(parameters.items()), result, tuple(sorted(bounds))
    )


def inline_mission(program):
    """A partition captures only the views, tensors and ranks it uses."""
    if not any("route" in node for node in program.nodes):
        return program
    params = dict.fromkeys(program.views, "group")
    bounds = set()
    for node in program.nodes:
        if "route" not in node:
            continue
        for name, kind in node["params"].items():
            if params.setdefault(name, kind) != kind:
                raise ExtractError(f"{program.name}: inconsistent inline operand {name}")
        bounds.update(node["bounds"])
    if set(params) & ({n["bind"] for n in program.nodes} | set(program.temporary_names)):
        raise ExtractError(f"{program.name}: inline transfer references an event or private temporary")
    return program._replace(params=tuple(params.items()), bounds=tuple(sorted(bounds)))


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
    checks.extend(
        routed_call(node["op"], *node["route"], index, work_name)
        for index, node in enumerate(program.nodes)
        if "route" in node
    )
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


def inline_starts(scan):
    # Only a context-free first stage opts in. Direct instructions supply a context.
    for call in re.finditer(INLINE_CALL, scan):
        close = _match_span(scan, call.end() - 1, "(", ")")
        if len(_split_args(scan[call.end() : close])) == INLINE_ARITY[call["instruction"]]:
            yield call.start()


def inline_entries(scan):
    starts = set(inline_starts(scan))
    if not starts:
        return
    for name, _, _, begin, end in function_definitions(scan, AIV_DECLARATION):
        inside = [pos for pos in starts if begin < pos < end]
        if inside:
            yield name, begin, end
            starts.difference_update(inside)
    if starts:
        raise ExtractError(
            "context-free CCU call outside a recognized __global__ __aicore__ or __global__ AICORE entry"
        )


def inline_stage_calls(function, body):
    bindings = {stage.start("instruction"): stage for stage in INLINE_BINDING.finditer(body)}
    calls = {call.start(): call for call in re.finditer(INLINE_CALL, body)}
    locals_by_position = {match.start("name"): match for match in LOCAL_EVENT_BINDING.finditer(body)}
    aliases = {m.start("alias"): m["target"] for m in INLINE_LOCAL.finditer(body) if m["alias"]}
    events_by_block = {}
    for position, nesting in inline_scopes(body, sorted(calls.keys() | locals_by_position.keys())):
        blocks = [offset for token, offset in nesting if token == "{"]

        def is_event(name):
            visible = (events_by_block.get(block, {}) for block in reversed(blocks))
            return next((events[name] for events in visible if name in events), False)

        if position in locals_by_position:
            local = locals_by_position[position]
            # A declaration used as an unbraced substatement ends at its own semicolon.
            if nesting[-1][0] == "{" and not UNBRACED_BODY.search(body, 0, local.start()):
                events_by_block.setdefault(blocks[-1], {})[local["name"]] = is_event(aliases.get(position))
            continue
        call = calls[position]
        close = _match_span(body, call.end() - 1, "(", ")")
        args = _split_args(body[call.end() : close])
        arity = INLINE_ARITY[call["instruction"]]
        if len(args) != arity:
            if len(args) != arity + 1:
                continue
            if not is_event(args[-1]):
                continue
        stage = bindings.get(call.start("instruction"))
        if stage is None:
            raise ExtractError(
                f"{function}: bind inline CCU instructions with [const] auto in a braced statement block"
            )
        events_by_block.setdefault(blocks[-1], {})[stage["event"]] = True
        yield stage, args, close


def inline_scopes(body, positions):
    nesting = []
    tokens = iter(re.finditer(r"[{}()\[\]]", body))
    token = next(tokens, None)
    for position in positions:
        while token and token.start() < position:
            if token[0] in "{([":
                nesting.append((token[0], token.start()))
            elif nesting:
                nesting.pop()
            token = next(tokens, None)
        yield position, nesting


def inline_stage_block(function, body, stages):
    block = None
    for _, nesting in inline_scopes(body, [stage.start("binding") for stage in stages]):
        if not nesting or nesting[-1][0] != "{" or (block is not None and nesting[-1][1] != block):
            raise ExtractError(f"{function}: inline CCU stages must execute in the same braced block")
        block = nesting[-1][1]
    return block


def referenced_intermediates(tail, removed):
    # Track block-local redeclarations after the chain, using the same brace
    # offsets as stage discovery. A member or qualified name is never the local.
    declarations = {
        match.start("name")
        for match in re.finditer(
            rf"(?<=[{{}};])\s*(?:(?:const|constexpr|static|volatile)\s+)*"
            rf"(?:auto|bool|int|unsigned|u?int\d+_t|size_t|(?:pto::comm::)?Ccu(?:Event|ExecContext))"
            rf"(?:\s+|\s*[&*]+\s*)(?P<name>{IDENTIFIER})(?=\s*[;=({{])",
            tail,
        )
    }
    uses = {m.start(): m[0] for m in re.finditer(IDENTIFIER, tail) if m[0] in removed}
    shadowed = {}
    for position, nesting in inline_scopes(tail, uses):
        name = uses[position]
        if tail[:position].rstrip().endswith((".", "->", "::")):
            continue
        if position in declarations and nesting and nesting[-1][0] == "{":
            shadowed.setdefault(nesting[-1][1], set()).add(name)
        if not any(name in shadowed.get(offset, ()) for _, offset in nesting):
            yield name


# Only local arithmetic with known effects may be crossed. In particular, a
# wait-event overload, GM transfer or opaque call is a scheduling barrier.
TILE_ARITY = {"TABS": 2, "TNEG": 2, "TADD": 3, "TSUB": 3, "TMUL": 3, "TMAX": 3, "TMIN": 3}
TILE_ARITHMETIC = re.compile(
    rf"(?:(?:const\s+)?auto\s+({IDENTIFIER})\s*=\s*)?(?:::)?(?:pto::)?({'|'.join(TILE_ARITY)})\s*\(([^()]*)\)"
)
SCALAR_TYPE = r"(?:auto|bool|float|double|int|unsigned(?:\s+int)?|(?:std::)?(?:u?int\d+_t|size_t))"
SCALAR_ASSIGN = re.compile(rf"(?:(?:const\s+)?{SCALAR_TYPE}\s+)?({IDENTIFIER})\s*([+*\-^|&]?=)\s*(.+)", re.S)
SCALAR_ATOM = rf"(?:{IDENTIFIER}|(?:0[xX][\da-fA-F]+|\d+)[uUlL]*)"
SCALAR_EXPR = re.compile(rf"{SCALAR_ATOM}(?:\s*(?:[+*\-^|&]|<<|>>)\s*{SCALAR_ATOM})*")


class AivAccess(NamedTuple):
    writes: frozenset
    reads: frozenset


def local_scalars(prefix):
    """Only trust single builtin declarations in the innermost straight-line scope."""
    names = set()
    # Do not reuse a declaration from a completed inner block.
    start = max(prefix.rfind("{"), prefix.rfind("}")) + 1
    for statement in prefix[start:].split(";"):
        match = re.fullmatch(
            rf"\s*(?:const\s+)?{SCALAR_TYPE}\s+({IDENTIFIER})\s*(?:=\s*({SCALAR_EXPR.pattern}))?\s*", statement
        )
        if match and (not re.search(r"\bauto\b", statement) or (match[2] and scalar_reads(match[2]) <= names)):
            names.add(match[1])
    return names


def scalar_reads(expr):
    return set(re.findall(rf"\b{IDENTIFIER}", expr))


def aiv_access(statement, scalars):
    tile = TILE_ARITHMETIC.fullmatch(statement)
    if tile:
        event, opcode, operands = tile.groups()
        args = [arg.strip() for arg in operands.split(",")]
        if len(args) == TILE_ARITY[opcode] and all(re.fullmatch(IDENTIFIER, arg) for arg in args):
            outputs = [args[0], event] if event else [args[0]]
            return AivAccess(frozenset(outputs), frozenset(args[1:]))
    scalar = SCALAR_ASSIGN.fullmatch(statement)
    if scalar and SCALAR_EXPR.fullmatch(scalar[3]):
        dst, op, expr = scalar.groups()
        reads = scalar_reads(expr)
        if op != "=":
            reads.add(dst)
        declaration = scalar.start(1) > 0
        if declaration:
            scalars.discard(dst)
        if reads <= scalars and (declaration or dst in scalars):
            scalars.add(dst)
            return AivAccess(frozenset([dst]), frozenset(reads))
    return None


def observe_scratch(where, statement, spelling, stage, writes, nodes):
    """Resolve AIV uses using the same rank coverage and kill rules as CCU reads."""
    prior = [(i, r) for i, r in writes if i < stage]
    for match in re.finditer(rf"\b{re.escape(spelling)}\b(?:\s*\[\s*(0|[1-9]\d*)[uU]?\s*\])?", statement):
        # A dynamic subscript or an entire group may expose any rank.
        rank = match[1] or ""
        reaching = reaching_definitions(prior, rank)
        if None in reaching:
            required = f"rank {rank}" if rank else "all ranks"
            raise ExtractError(f"{where}: uninitialized temporary {spelling}: need prior writes covering {required}")
        for producer in reaching:
            nodes[producer]["ms"] = False

    # Even a plain call can retain a pointer or derived view. Keep later
    # writes to this allocation visible through any such alias.
    for writer, _ in writes:
        if writer >= stage:
            nodes[writer]["ms"] = False


def scratch_binding(program, name):
    """A later mission may be the first one to constrain the group's root."""
    fallback = None
    for i, part in enumerate(program.parts):
        if name not in part.views:
            continue
        slot = part.views.index(name)
        if fallback is None:
            fallback = (i, slot)
        for node in part.nodes:
            rooted = "src" if node["op"] in ("Reduce", "Gather") else "dst"
            if node[rooted] == slot:
                return i, slot
    return fallback


class DependencyGraph:
    """CCU stages use source indices. AIV statements occupy the remaining vertices."""

    def __init__(self, nodes):
        self.count = len(nodes)
        self.predecessors = [set() for _ in nodes]
        self.writers = {}
        self.readers = {}
        for index, node in enumerate(nodes):
            self.predecessors[index].update(d for d in node["data_defs"] if d is not None)
            for consumer in node["event_uses"]:
                self.predecessors[consumer].add(index)
            if "route" in node:
                # Dynamic peer windows may alias other operands and are not
                # covered by the host's disjoint-buffer checks. Preserve order
                # across each transfer without manufacturing a fusion edge.
                self.predecessors[index].update(range(index))
                for later in range(index + 1, self.count):
                    self.predecessors[later].add(index)
        # The caller waits on the last event for the entire entry.
        self.predecessors[-1].update(range(self.count - 1))

    def access(self, vertex, reads, writes):
        """Add RAW, WAR and WAW edges in source order, including AIV accesses."""
        dependencies = self.predecessors[vertex]
        for name in reads | writes:
            if name in self.writers:
                dependencies.add(self.writers[name])
        for name in writes:
            dependencies.update(self.readers.pop(name, ()))
            self.writers[name] = vertex
        for name in reads - writes:
            self.readers.setdefault(name, set()).add(vertex)

    def aiv(self, stage, barrier):
        vertex = len(self.predecessors)
        # Source edits never permute AIV statements relative to each other.
        self.predecessors.append({vertex - 1} if vertex > self.count else set())
        if barrier:
            self.predecessors[vertex].update(range(stage))
            for i in range(stage, self.count):
                self.predecessors[i].add(vertex)
        return vertex

    def topological_order(self, chains):
        """Contract CCU chains, rejecting cycles through another chain or an AIV vertex."""
        owner = {stage: chain[0] for chain in chains for stage in chain}
        pending = {}
        for vertex, edges in enumerate(self.predecessors):
            target = owner.get(vertex, vertex)
            deps = pending.setdefault(target, set())
            deps.update(owner.get(src, src) for src in edges)
            deps.discard(target)
        successors = {i: [] for i in pending}
        for i, deps in pending.items():
            for src in deps:
                successors[src].append(i)
        ready = [i for i, deps in pending.items() if not deps]
        heapq.heapify(ready)
        result = []
        while ready:
            vertex = heapq.heappop(ready)
            if vertex < self.count:
                result.append(vertex)
            del pending[vertex]
            for dst in successors[vertex]:
                pending[dst].remove(vertex)
                if not pending[dst]:
                    heapq.heappush(ready, dst)
        return None if pending else result

    def missions(self, nodes, exposed):
        # The device executes a linear chain. Join a tail to a head only on
        # a real data/event edge, never on a WAR, WAW or scheduling fence.
        candidates = []
        for i, node in enumerate(nodes):
            if node["bind"] in exposed:
                continue
            uses = set(node["event_uses"])
            uses.update(j for j in node["data_uses"] if nodes[j]["data_in"] == i)
            for j in uses:
                handoff = node["ms"] and nodes[j]["data_in"] == i
                candidates.append((not handoff, j - i, i, j))
        chains = {i: (i,) for i in range(self.count)}
        for _, _, i, j in sorted(candidates):
            start = next((k for k, chain in chains.items() if chain[-1] == i), None)
            if start is None or j not in chains:
                continue
            trial = chains.copy()
            trial[start] += trial.pop(j)
            if self.topological_order(trial.values()) is not None:
                chains = trial
        order = self.topological_order(chains.values())
        if order is None:
            raise ExtractError("cyclic AIV/CCU dependencies")
        return [chains[i] for i in order]


def schedule_inline_program(function, prefix, program, removed, gaps, aliases):
    graph = DependencyGraph(program.nodes)
    observed = set()
    slots = [*program.views, *program.temporary_names]
    accesses = []
    for node in program.nodes:
        if "route" in node:
            (dst, src), _ = node["route"]
            indices = {name for name, kind in node["params"].items() if kind == "peer"}
            accesses.append(({src.partition("[")[0].strip()} | indices, dst.partition("[")[0].strip()))
        else:
            accesses.append(({slots[node["src"]]}, slots[node["dst"]]))
    reads = set().union(*(sources for sources, _ in accesses))
    writes = {dst for _, dst in accesses} | {n["bind"] for n in program.nodes} | removed
    # Track simple aliases in scope on entry, including a view that is itself
    # a reference. Treat either spelling as the same storage.
    outer_aliases = [m for m in INLINE_LOCAL.finditer(prefix) if m["alias"]]
    # A bare name can also stand for a volatile access or an indirect
    # reference. Do not move a submit across such a load or store.
    indirect = set(
        re.findall(
            rf"\b(?:volatile\s+(?:{SCALAR_TYPE}\s+)?|{SCALAR_TYPE}\s+(?:volatile\s+)|{SCALAR_TYPE}\s*&\s*)"
            rf"({IDENTIFIER})\b",
            prefix,
        )
    )
    for names in (reads, writes, indirect):
        for match in reversed(outer_aliases):
            if match["alias"] in names:
                names.add(match["target"])
        for match in outer_aliases:
            if match["target"] in names:
                names.add(match["alias"])

    events = {n["bind"]: i for i, n in enumerate(program.nodes)}
    definitions = {}
    for i, (node, (_, dst)) in enumerate(zip(program.nodes, accesses)):
        name, rank = access_location(dst, node, write=True)
        definitions.setdefault(name, []).append((i, rank))
    scalars = local_scalars(prefix)
    effects = []
    storage = {m["alias"]: m["target"] for m in outer_aliases}
    storage.update(aliases)

    def canonical(name):
        seen = set()
        while name in storage:
            if name in seen:
                raise ExtractError(f"{function}: cyclic alias for {name}")
            seen.add(name)
            name = storage[name]
        return name

    cursor = 0
    for stage, statement in [*gaps, (len(program.nodes), None)]:
        while cursor < stage:
            node = program.nodes[cursor]
            sources, dst = accesses[cursor]
            graph.access(cursor, {canonical(name) for name in sources}, {canonical(dst), node["bind"]})
            cursor += 1
        if statement is None:
            break
        where = f"{function}: AIV statement after CCU stage {stage}"
        if re.search(r"\b(?:return|break|continue|goto|throw|co_return)\b|[{}]", statement):
            raise ExtractError(f"{where} may bypass a CCU mission")
        effect = aiv_access(statement, scalars)
        names = set(re.findall(IDENTIFIER, statement))
        conflict = set()
        if effect is not None:
            conflict = (effect.writes & (reads | writes)) | (effect.reads & writes)
        barrier = effect is None or bool(conflict or names & indirect)
        vertex = graph.aiv(stage, barrier)
        if effect is not None:
            graph.access(vertex, {canonical(n) for n in effect.reads}, {canonical(n) for n in effect.writes})
        if barrier:
            for spelling in names & (reads | writes):
                name = spelling
                while name in aliases:
                    observed.add(name)
                    name = aliases[name]
                observed.add(name)
                if name in program.temporary_names:
                    observe_scratch(where, statement, spelling, stage, definitions[name], program.nodes)
                if name in events:
                    if events[name] >= stage:
                        raise ExtractError(f"{where} has a CCU dependency on {name} before its definition")
                    graph.predecessors[vertex].add(events[name])
            assignment = SCALAR_ASSIGN.fullmatch(statement)
            if assignment and assignment[1] in reads | writes:
                raise ExtractError(f"{where} has a CCU dependency on {assignment[1]} that changes its binding")
        effects.append((stage, effect, frozenset(names & (reads | writes))))
    chains = graph.missions(program.nodes, observed)
    return chains, observed, tuple(effects)


def partition_inline_program(program, chains, observed):
    """Rebase both the data-flow graph and the buffer ABI independently for each mission."""
    if len(chains) > 4:
        raise ExtractError(f"{program.name}: more than 4 missions require additional channel notifications")
    names = [*program.views, *program.temporary_names]
    parts = []
    for chain in chains:
        stages = [program.nodes[i] for i in chain]
        remap = {src: dst for dst, src in enumerate(chain)}
        for i, stage in enumerate(stages):
            stage["event_in"] = chain[i - 1] if i else None
            # Global use counts and AIV visibility were checked before partitioning.
            if i + 1 == len(chain) or stages[i + 1]["data_in"] != chain[i]:
                stage["ms"] = False
        if len(chains) == 1:
            return program
        collectives = [n for n in stages if "route" not in n]
        used = sorted({n[key] for n in collectives for key in ("src", "dst")})
        gm_slots = {n["dst"] for n in collectives if not n["ms"]}
        gm_slots.update(n["src"] for j, n in enumerate(collectives) if not j or not collectives[j - 1]["ms"])
        views = [i for i in used if i < len(program.views) or (names[i] in observed and i in gm_slots)]
        if collectives and not views:
            # A mission between two private boundaries still needs a shape.
            views = [min(gm_slots)]
            observed.add(names[views[0]])
        temps = [i for i in used if i not in views]
        if len(views) > MAX_EXPLICIT_VIEWS:
            raise ExtractError(f"{program.name}: each mission needs 1 to {MAX_EXPLICIT_VIEWS} GM views")
        slots = views + temps
        nodes = []
        for stage in stages:
            node = dict(stage)
            if "route" not in stage:
                node.update(src=slots.index(stage["src"]), dst=slots.index(stage["dst"]))
            for key in ("event_in", "data_in"):
                node[key] = remap.get(stage[key])
            node["data_defs"] = tuple(remap.get(d) for d in stage["data_defs"])
            for key in ("event_uses", "data_uses"):
                node[key] = [remap[d] for d in stage[key] if d in remap]
            nodes.append(node)
        parts.append(
            ExplicitProgram(
                f"{program.name}_M{len(parts)}",
                nodes,
                [names[i] for i in views],
                tuple(names[i] for i in temps),
                False,
                global_slots=tuple(slots),
            )
        )
    return program._replace(parts=tuple(inline_mission(part) for part in parts))


def partition_edits(program, stages, spans, body, observed):
    replacements = {}
    edits = []
    ends = dict(spans)
    first_use = {}
    by_event = {s["event"]: s for s in stages}
    submitted_at = {}
    start = 0
    for part in program.parts or (program,):
        stop = start + len(part.nodes)
        last = by_event[part.nodes[-1]["bind"]]
        operands = [name for name, _ in part.params] if part.params else part.views
        submit = f"{last['binding']} = {part.name}({', '.join(operands)});"
        if start:
            submit = "pipe_barrier(PIPE_ALL); dsb(DSB_DDR);\n" + submit
        if stop < len(stages):
            # Replace an immediate explicit wait with the checked wait, once.
            end = ends[last.start("binding")]
            wait = re.match(rf"\s*{last['event']}\s*\.\s*Wait\s*\(\s*\)\s*;", body[end:])
            if wait:
                edits.append((end, end + wait.end(), ""))
            submit += f"\nif (!{last['event']}.Wait()) trap();"
        # Barriers pin every CCU on either side. Within each such interval
        # the original call slots are interchangeable across local arithmetic.
        position = stages[start].start("binding")
        submitted_at[last["event"]] = position
        replacements[position] = submit
        for view in part.views:
            first_use.setdefault(view, position)
        start = stop

    aliases = {}
    for a, b in spans:
        replacement = replacements.get(a, "")
        # Declarations used only by the CCU disappear. Restore AIV-visible
        # aliases in their original scope and materialize observed scratch.
        for local in INLINE_LOCAL.finditer("{" + body[a:b]):
            if local["alias"]:
                aliases[local["alias"]] = aliases.get(local["target"], local["target"])
                if local["alias"] in observed:
                    # The defining submit may move past the original alias.
                    position = submitted_at.get(aliases[local["alias"]], a)
                    if position > a:
                        replacements[position] += "\n" + local[1] + ";"
                    else:
                        replacement += local[1] + ";\n"
            elif local["scratch"]:
                name, like = re.fullmatch(SCRATCH_BINDING, local["scratch"]).groups()
                if name not in observed:
                    continue
                index, slot = scratch_binding(program, name)
                storage = f"{program.name}_storage_{name}"
                like = aliases.get(like, like)
                declaration = (
                    f"typename std::remove_reference_t<decltype({like})>::value_type {storage}[pto::comm::ccu::kCcuProgramMaxRanks];\n"
                    f"auto {name} = pto::comm::ccu::PartitionScratch(ptoCcuContext_{program.name}, {index}u, {slot}u, {like}, {storage});\n"
                )
                # A later stage can move to the beginning of this mission.
                # Keep its newly materialized argument in scope at the submit.
                if first_use[name] < a:
                    edits.append((first_use[name], first_use[name], declaration))
                else:
                    replacement += declaration
        edits.append((a, b, replacement))
    return sorted(edits)


def inline_region(function, body, calls, start):
    """Collect the CCU-only program and exact edit spans. Leave AIV source text untouched."""
    first = calls[0][0].start("binding")
    statements = [body[start:first]]
    spans = [(start, first)] if start < first else []
    names = {stage["event"] for stage, _, _ in calls}
    for _, args, _ in calls:
        for arg in args[:2]:
            rooted = re.fullmatch(ROOTED_VIEW, arg)
            names.add(rooted[2] if rooted else arg.partition("[")[0].strip())
    aliases = {m["alias"]: m["target"] for m in INLINE_LOCAL.finditer("{" + body[start:first]) if m["alias"]}
    names.update(aliases)
    gaps = []
    end = first
    for index, (stage, _, close) in enumerate(calls):
        begin = stage.start("binding")
        for part in re.finditer(r"[^\s;][^;]*(?:;|$)", body[end:begin]):
            text = part[0]
            if not text.endswith(";"):
                raise ExtractError(f"{function}: incomplete statement between inline CCU stages")
            statement = text[:-1].rstrip()
            scratch = re.fullmatch(SCRATCH_BINDING, statement)
            alias = re.fullmatch(ALIAS_BINDING, statement)
            if scratch:
                names.add(scratch[1])
            elif alias and (alias["target"] in names or alias["alias"] in names):
                names.add(alias["alias"])
                aliases[alias["alias"]] = alias["target"]
            else:
                gaps.append((index, statement))
                continue
            statements.append(text)
            spans.append((end + part.start(), end + part.end()))
        semicolon = re.match(r"\s*;", body[close + 1 :])
        if not semicolon:
            raise ExtractError(f"{function}: an inline CCU instruction must be the whole initializer")
        end = close + 1 + semicolon.end()
        statements.append(body[begin:end])
        spans.append((begin, end))
    return " ".join(statements), spans, aliases, gaps


def parse_inline_program(function, body, program_name):
    calls = list(inline_stage_calls(function, body))
    if not calls:
        raise ExtractError(f"{function}: no inline CCU instruction chain found")
    stages = [stage for stage, _, _ in calls]
    block = inline_stage_block(function, body, stages)
    first = stages[0].start("binding")
    start = cursor = first
    # Only remove declarations belonging to this range. A declaration
    # before the first ScratchLike remains part of the AIV program.
    for match in reversed(list(INLINE_LOCAL.finditer(body, block, first))):
        if body[match.end() : cursor].strip():
            break
        cursor = match.start(1)
        if match["scratch"]:
            start = cursor

    region, spans, aliases, gaps = inline_region(function, body, calls, start)
    end = spans[-1][1]
    routed = any(stage["instruction"] in ROUTED_STAGES for stage in stages)
    program = parse_program(program_name, "{" + region + "}", {}, "CcuEvent", routed=routed, inline=True)
    if len(program.nodes) != len(calls):
        raise ExtractError(f"{function}: ambiguous inline CCU instruction or context")
    if re.search(r"\bccu::ScratchLike\s*\(", body[:start] + body[end:]):
        raise ExtractError(f"{function}: declare ScratchLike values immediately before the inline CCU stages")
    removed = set(program.temporary_names) | {stage["event"] for stage in stages[:-1]}
    removed.update(aliases)
    chains, observed, effects = schedule_inline_program(function, body[:start], program, removed, gaps, aliases)
    program = partition_inline_program(program, chains, observed)
    # A terminal event of an earlier mission remains bound to its checked submit.
    removed.difference_update(part.nodes[-1]["bind"] for part in program.parts)
    block_end = _match_span(body, block, "{", "}")
    if escaped := sorted(set(referenced_intermediates(body[end:block_end], removed))):
        raise ExtractError(f"{function}: inline CCU intermediate escapes its instruction chain: {', '.join(escaped)}")
    edits = partition_edits(program, stages, spans, body, observed)
    return program, (effects, removed), edits


def lower_inline_program(source, preprocessed, active_lines=None):
    scan = mask_cpp_source(source)
    active_scan = mask_cpp_source(source, active_lines)
    if next(ccu_definitions(source), None):
        raise ExtractError("use separate sources and targets for inline and explicit CCU fusion")
    if re.search(r"^[ \t]*#[ \t]*(?:line\b|\d)", scan, re.MULTILINE):
        raise ExtractError("cannot match inline CCU source locations through a #line directive")
    entries = list(inline_entries(active_scan))
    if not entries and active_lines is not None:
        # All candidate entries were removed by file-level conditionals.
        return None, None, source
    if len(entries) != 1:
        raise ExtractError("expected inline CCU instructions in one AIV entry")
    caller, begin, end = entries[0]
    if sum(name == caller for name, *_ in function_definitions(active_scan, AIV_DECLARATION)) != 1:
        raise ExtractError(f"{caller}: inline CCU requires a single source definition of the AIV entry")
    name = f"ptoCcuInline_{caller}"
    if re.search(rf"\b{re.escape(name)}\b", scan):
        raise ExtractError(f"{caller}: generated name {name} collides with an existing name")
    body = scan[begin : end + 1]
    if re.search(r"^[ \t]*#", body, re.MULTILINE):
        raise ExtractError(f"{caller}: preprocessor directives inside an inline CCU entry are unsupported")
    program, effects, edits = parse_inline_program(caller, body, name)
    copies = function_bodies(mask_cpp_source(strip_line_markers(preprocessed)), caller)
    if not copies or any(parse_inline_program(caller, copy, name)[:2] != (program, effects) for copy in copies):
        raise ExtractError(f"{caller}: inline CCU stages or operands changed during preprocessing")
    if program.parts and re.search(rf"\b(?:ptoCcuContext_{name}|{name}_\w+)\b", scan):
        raise ExtractError(f"{caller}: generated mission name collides with an existing name")
    outlined = source
    for start, stop, replacement in reversed(edits):
        outlined = outlined[: begin + start] + replacement + outlined[begin + stop :]
    if re.search(GET_CONTEXT, scan[begin:end]):
        raise ExtractError(f"{caller}: inline CCU and a P2P context require separate entries")
    if active_lines is not None:
        # Waits and partition fences change line numbers. The entry itself
        # cannot contain directives, so its entire rewritten body is active.
        first = source.count("\n", 0, begin) + 1
        last = source.count("\n", 0, end) + 1
        delta = outlined.count("\n") - source.count("\n")
        active_lines = {line if line < first else line + delta for line in active_lines if line < first or line > last}
        active_lines.update(range(first, last + delta + 1))
    lowered, _ = lower_explicit_calls(outlined, caller, [program], active_lines)
    return caller, program, lowered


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
    parts = programs[0].parts if len(programs) == 1 else ()
    if parts:
        by_name = {part.name: part for part in parts}
        contexts = {part.name: f"pto::comm::ccu::PartitionContext({params[0]}, {i}u)" for i, part in enumerate(parts)}
    for context in params:
        if not parts and re.search(rf"\b{context}\b", scan):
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
    if parts:
        includes += '#include "pto/comm/async/ccu/ccu_partition_submit.hpp"\n'
    routed = [render_routed_submit(program) for program in by_name.values() if program.params]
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
        if line.startswith("SHELL:"):
            args.extend(shlex.split(line.partition(":")[2]))
        elif line and not line.startswith("#"):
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
    stages = [f"auto e{i} = TBROADCAST<CollEngine::CCU>(out, in{', e' + str(i - 1) if i else ''});" for i in range(5)]
    inline = "__global__ __aicore__ void Inline() {\n" + "\n".join(stages) + "\ne4.Wait();\n}"
    _, program, lowered = lower_inline_program(inline, inline)
    if len(program.nodes) != 5 or lowered.count("SubmitCcuProgramViews<") != 1 or "e4.Wait();" not in lowered:
        raise ExtractError("adjacent inline stages must generate one submit with the final event")
    with_gap = inline.replace(stages[1], "ComputeOnAiv();\n" + stages[1])
    _, split, _ = lower_inline_program(with_gap, with_gap)
    if [len(p.nodes) for p in split.parts] != [1, 4]:
        raise ExtractError("inline CCU crossed an opaque AIV call")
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--explicit-ccu", action="store_true")
    modes.add_argument("--instruction-ccu", action="store_true")
    parser.add_argument("--registration-target")
    parser.add_argument("--aiv-source")
    parser.add_argument("--aiv-args-file")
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
        if args.instruction_ccu:
            for source in args.classify_ccu_sources:
                text = Path(source).read_text()
                scan = mask_cpp_source(text)
                if next(inline_starts(scan), None) is not None:
                    print(f"INLINE:{source}")
                elif next(ccu_definitions(text), None):
                    raise ExtractError(f"{source}: use separate targets for inline and explicit CCU fusion")
        else:
            classify_ccu_sources(args.classify_ccu_sources, args.target_sources)
        return 0
    if args.verify:
        nodes = parse_header(Path(args.verify).read_text())
        missions = check_stages(nodes, expected)
        stage_text = " -> ".join(missions[0]) if len(missions) == 1 else str(missions)
        print(f"[ccu-fusion] after -xcce: {stage_text}", file=sys.stderr)
        return 0
    functions = args.function or []
    rewrite_aiv = args.explicit_ccu or args.instruction_ccu
    if not args.output or (not rewrite_aiv and len(functions) != 1):
        parser.error("--output is required; the implicit extractor requires exactly one --function")
    if rewrite_aiv and not (args.aiv_source and args.aiv_output):
        parser.error("CCU fusion requires --aiv-source and --aiv-output")
    if args.ccu_output and not (args.explicit_ccu and args.source and args.compiler and args.args_file):
        parser.error("--ccu-output requires explicit CCU with compiler preprocessing")
    if args.instruction_ccu and (not args.source or Path(args.source) != Path(args.aiv_source)):
        parser.error("inline CCU requires one source for extraction and lowering")
    if args.instruction_ccu and (functions or args.aiv_function):
        parser.error("inline CCU discovers its AIV entry from the source")
    if args.explicit_ccu and args.aiv_function and not re.fullmatch(r"[A-Za-z_]\w*", args.aiv_function):
        parser.error("--aiv-function must be a C++ identifier")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    text = ""
    aiv_text = None
    out_dir = str(Path(args.output).parent)
    preprocess_args = None
    if functions or (rewrite_aiv and (args.preprocessed or args.source)):
        if args.preprocessed:
            text = Path(args.preprocessed).read_text(errors="replace")
        else:
            if not args.compiler or not args.source or not args.args_file:
                parser.error("--compiler, --source, and --args-file are required")
            preprocess_args = load_args(args.args_file)
            if args.instruction_ccu and not any(arg.startswith("--cce-aicore-arch=") for arg in preprocess_args):
                raise ExtractError(
                    f"{args.source}: inline CCU requires --cce-aicore-arch in the target compile options"
                )
            if args.depfile or rewrite_aiv:
                preprocess_args = [arg for arg in preprocess_args if arg != "-P"]
            text = preprocess(args.compiler, args.source, preprocess_args, out_dir)
    if args.instruction_ccu:
        active_lines = active_source_lines(text, args.aiv_source, out_dir)
        caller, program, lowered = lower_inline_program(Path(args.aiv_source).read_text(), text, active_lines)
        Path(args.aiv_output).write_text(lowered)
        if args.depfile:
            write_depfile(args.depfile, args.depfile_target or args.output, [text], out_dir)
        if program is None:
            Path(args.output).write_text("// No active inline CCU entry.\n")
            return 0
        namespace = (
            registration_namespace(args.registration_target, args.source)
            if args.registration_target
            else "pto_ccu_generated"
        )
        Path(args.output).write_text(render_explicit_programs([program], caller, False, namespace))
        stages = " | ".join(" -> ".join(node["op"] for node in part.nodes) for part in program.parts or (program,))
        print(f"[ccu-fusion] {program.name}: {stages}", file=sys.stderr)
        if not program.compact and any(node["root"] is None and "route" not in node for node in program.nodes):
            print(
                f"[ccu-fusion] {caller}: unannotated groups use rootIdx = local rank. "
                "Use ccu::WithRoot<N>(group) on all ranks for a fixed root.",
                file=sys.stderr,
            )
        return 0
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
                aiv_args = load_args(args.aiv_args_file or args.args_file)
                aiv_text = preprocess(args.compiler, args.aiv_source, [arg for arg in aiv_args if arg != "-P"], out_dir)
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
