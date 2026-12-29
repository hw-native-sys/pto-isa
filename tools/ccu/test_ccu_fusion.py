# --------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------
"""Host-only regression tests for the CCU extractor and CMake integration."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import extract_ccu_fusion as fusion

ENTRY = """__global__ __aicore__ void Live() {
    auto scratch = ccu::ScratchLike(in[0]);
    auto groups = TREDUCE<CollEngine::CCU>(in, scratch, ReduceOp::Sum);
    auto event = TBROADCAST<CollEngine::CCU>(out, scratch, groups);
    event.Wait();
}
"""


def lower(source, active_lines=None):
    return fusion.lower_inline_program(source, source, active_lines)[1:]


def kernel(body):
    return lower("__global__ AICORE void Kernel() {" + body + "}")


class InlineTest(unittest.TestCase):
    def test_members_and_shadowing(self):
        for expr in ("args->groups", "args . groups", "cfg::groups", "args->scratch"):
            source = ENTRY.replace("event.Wait();", f"event.Wait(); {{ int groups = 1; use(groups); }} use({expr});")
            self.assertIn(f"use({expr})", lower(source)[1])
        for expr in ("groups", "scratch", "args->groups + groups"):
            source = ENTRY.replace("event.Wait();", f"{{ auto groups = 1; }} use({expr});")
            with self.assertRaisesRegex(fusion.ExtractError, "intermediate escapes"):
                lower(source)

    def test_file_conditionals(self):
        inactive = f"#if 0\n{ENTRY}#endif\n"
        source = inactive + ENTRY
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "entry.cpp"
            path.write_text(source)
            text = subprocess.check_output(["c++", "-E", str(path)], text=True)
            active = fusion.active_source_lines(text, path, tmp)
        _, _, code = fusion.lower_inline_program(source, text, active)
        self.assertIn(inactive, code)
        self.assertEqual(code.count("SubmitCcuProgram("), 1)
        self.assertEqual(lower(source, set()), (None, source))
        with self.assertRaisesRegex(fusion.ExtractError, "one AIV entry"):
            lower(ENTRY + ENTRY)
        with self.assertRaisesRegex(fusion.ExtractError, "outside a recognized"):
            lower(ENTRY.replace("__aicore__", "OTHER"))

    def test_fixed_roots_and_slots(self):
        plan, _ = kernel("""
            auto a = ccu::ScratchLike(in[0]);
            auto b = ccu::ScratchLike(in[0]);
            auto r = TREDUCE<CollEngine::CCU>(ccu::WithRoot<1>(in), a, ReduceOp::Sum);
            auto x = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<1>(mid), a, r);
            auto y = TGATHER<CollEngine::CCU>(ccu::WithRoot<1>(mid), b, x);
            auto z = TSCATTER<CollEngine::CCU>(ccu::WithRoot<1>(out), b, y);
        """)
        self.assertEqual([n["root"] for n in plan.nodes], [1] * 4)
        self.assertEqual([(n["src"], n["dst"]) for n in plan.nodes], [(0, 3), (3, 1), (1, 4), (4, 2)])
        self.assertEqual([n["ms"] for n in plan.nodes], [True, False, False, False])
        self.assertIn("[3] a, [4] b", fusion.render_explicit_programs([plan], "Kernel", False))


class InlineTransferTest(unittest.TestCase):
    relay = """__global__ AICORE void Relay() {
        const auto got = TGET_ASYNC<CollEngine::CCU>(tmp, src, fromPeer);
        auto sent = TPUT_ASYNC<CollEngine::CCU>(dst, tmp, toPeer, got);
        sent.Wait();
    }"""

    def test_single_publish_with_event_or_data_dependency(self):
        alias = self.relay.replace("auto sent", "auto& ref = tmp; auto saved = got; auto sent")
        alias = alias.replace("tmp, toPeer, got", "ref, toPeer, saved")
        for source in (self.relay, self.relay.replace(", got", ""), alias):
            with self.subTest(source=source):
                plan, code = lower(source)
                self.assertFalse(plan.parts)
                self.assertEqual(plan.nodes[1]["data_in"], 0)
                self.assertEqual(plan.nodes[1]["event_in"], 0)
                self.assertFalse(any(node["ms"] for node in plan.nodes))
                self.assertIn("1u, dst, tmp, toPeer", code)
                self.assertEqual(code.count("PublishCcuRoutedWork"), 1)
                self.assertIn("sent.Wait();", code)

    def test_indexed_mixed_chain(self):
        plan, code = kernel("""
            auto a = TGET_ASYNC<CollEngine::CCU>(in[self], src, p);
            auto b = TREDUCE<CollEngine::CCU>(in, out, ReduceOp::Sum, a);
            auto c = TPUT_ASYNC<CollEngine::CCU>(dst, out[self], 1, b);
            c.Wait();
        """)
        self.assertFalse(plan.parts)
        self.assertEqual(plan.bounds, (("in", "self"), ("out", "self")))
        self.assertIn("PublishCcuRoutedWork<8u, 8u, 0u, 1u, 8u, 8u>", code)
        self.assertLess(code.index("in.GetSize()"), code.index("in[self]"))

    def test_partition_rebases_routes_and_active_lines(self):
        src = self.relay.replace("auto sent", "got.Wait();\n        Modify(tmp);\n        auto sent")
        active = set(range(1, len(src.splitlines()) + 1))
        plan, code = lower(src, active)
        self.assertEqual([p.global_slots for p in plan.parts], [(), ()])
        self.assertIn("CcuPartitionedMission<false, 0u", fusion.render_explicit_programs([plan], "Relay", False))
        self.assertEqual(code.count("PublishCcuRoutedWork"), 2)
        self.assertEqual(code.count("got.Wait()"), 1)
        self.assertIn("0u, dst, tmp, toPeer", code)
        self.assertLess(code.index("got.Wait()"), code.index("Modify(tmp)"))
        self.assertLess(code.index("Modify(tmp)"), code.index("auto sent"))

    def test_collective_and_routed_partitions_have_separate_slots(self):
        plan, code = kernel("""
            auto a = TREDUCE<CollEngine::CCU>(in, out, ReduceOp::Sum);
            a.Wait();
            auto b = TPUT_ASYNC<CollEngine::CCU>(dst, out[self], peer);
            auto c = TGET_ASYNC<CollEngine::CCU>(tmp, dst, peer, b);
            c.Wait();
        """)
        self.assertEqual([p.global_slots for p in plan.parts], [(0, 1), ()])
        self.assertEqual([n["data_in"] for n in plan.parts[1].nodes], [None, 0])
        self.assertNotIn("BindCcuRoutedView", code)

    def test_no_reorder_across_unknown_peer_storage(self):
        src = self.relay.replace("auto sent", "auto other = TPUT_ASYNC<CollEngine::CCU>(x, y, peer); auto sent")
        plan, _ = lower(src)
        self.assertEqual([[n["bind"] for n in p.nodes] for p in plan.parts], [["got"], ["other"], ["sent"]])

    def test_context_and_other_engines_not_selected(self):
        direct = self.relay.replace("fromPeer", "ctx, fromPeer").replace("toPeer", "ctx, toPeer")
        for source in (direct, self.relay.replace("CollEngine::CCU", "DmaEngine::URMA")):
            self.assertFalse(list(fusion.inline_starts(source)))

    def test_invalid_operands_and_peer_mutation(self):
        for src in (
            self.relay.replace("fromPeer", "peer++"),
            self.relay.replace("toPeer", "-1"),
            self.relay.replace("src,", "src[i++],"),
            self.relay.replace("toPeer", "dst"),
            self.relay.replace("auto sent", "toPeer = 1; auto sent"),
        ):
            with self.subTest(src=src), self.assertRaises(fusion.ExtractError):
                lower(src)


class DefUseTest(unittest.TestCase):
    def test_each_write_has_its_own_consumers(self):
        program, code = kernel("""
            auto tmp = ccu::ScratchLike(src[0]);
            auto a = TREDUCE<CollEngine::CCU>(src, tmp, ReduceOp::Sum);
            auto& ref = tmp;
            TADD(z, x, y);
            auto b = TBROADCAST<CollEngine::CCU>(mid, ref);
            auto vec = TABS(w, z);
            auto c = TREDUCE<CollEngine::CCU>(mid, tmp, ReduceOp::Max);
            auto done = TBROADCAST<CollEngine::CCU>(dst, tmp);
            vec.Wait();
            done.Wait();
        """)
        self.assertEqual([n["data_in"] for n in program.nodes], [None, 0, 1, 2])
        self.assertEqual([n["data_uses"] for n in program.nodes], [[1], [2], [3], []])
        self.assertEqual([n["ms"] for n in program.nodes], [True, False, True, False])
        self.assertLess(code.index("TADD("), code.index("TABS("))
        self.assertLess(code.index("vec.Wait()"), code.index("done.Wait()"))

    def test_fanout_requires_materialization(self):
        program, _ = kernel("""
            auto tmp = ccu::ScratchLike(src[0]);
            auto a = TREDUCE<CollEngine::CCU>(src, tmp, ReduceOp::Sum);
            auto b = TBROADCAST<CollEngine::CCU>(mid, tmp, a);
            const auto ready = b;
            auto &again = tmp;
            auto done = TBROADCAST<CollEngine::CCU>(dst, again, ready);
        """)
        self.assertEqual(program.nodes[0]["data_uses"], [1, 2])
        self.assertEqual(program.nodes[2]["data_in"], 0)
        self.assertEqual(program.nodes[2]["event_in"], 1)
        self.assertFalse(any(n["ms"] for n in program.nodes))

    def test_invalid_paths_are_not_fused(self):
        prefix = """auto tmp = ccu::ScratchLike(src[0]);
                    auto a = TREDUCE<CollEngine::CCU>(src, tmp, ReduceOp::Sum);"""
        last = "auto done = TBROADCAST<CollEngine::CCU>(dst, tmp);"
        for statements, reason in (
            ("auto tmp = ccu::ScratchLike(dst[0]);" + last, "uninitialized temporary"),
            (prefix.replace("auto a =", "auto& ref = tmp; Observe(ref); auto a =") + last, "declare ScratchLike"),
            (prefix + "if (flag) {" + last + "}", "same braced block"),
            (prefix + "auto &ref = tmp;" + last + "use(ref);", "intermediate escapes"),
            (prefix + "auto copy = tmp;" + last, "cannot prove"),
            (prefix + "auto &ref = tmp; ref = src;" + last, "CCU dependency"),
            (prefix.replace("(src, tmp", "(ccu::WithRoot<0>(src), tmp") + last, "uninitialized temporary"),
        ):
            with self.subTest(statements=statements), self.assertRaisesRegex(fusion.ExtractError, reason):
                kernel(statements)

    def test_explicit_and_inline_share_analysis(self):
        body = """auto scratch = ccu::ScratchLike(src[0]);
                  auto first = TREDUCE<CollEngine::CCU>(src, scratch, ReduceOp::Sum);
                  auto& ref = scratch;
                  auto done = TBROADCAST<CollEngine::CCU>(dst, ref);"""
        program, code = kernel(body)
        self.assertTrue(program.compact)
        self.assertEqual(program.nodes[1]["data_in"], 0)
        self.assertNotIn("ref", code)
        explicit = (
            body.replace("Sum)", "Sum, c0)").replace("auto done =", "return").replace("dst, ref)", "dst, ref, c1)")
        )
        parsed = fusion.explicit_body(
            "Fn", "{ auto c0 = ccu::GetContext(); auto c1 = ccu::GetContext();" + explicit + "}", ["src", "dst"]
        )
        self.assertTrue(parsed.compact)
        for key in ("src", "dst", "data_in", "data_uses", "event_in", "ms"):
            self.assertEqual([n[key] for n in program.nodes], [n[key] for n in parsed.nodes])

    def test_routed_indexed_writes_and_notification(self):
        source = """
        __ccu__ bool Mixed(ParallelGroup<Gm>& x, Gm& src, Gm& dst, Signal& sig, uint32_t peer) {
            auto c = ccu::GetContext();
            auto a = TGET_ASYNC<CollEngine::CCU>(x[0], src, c, peer);
            auto b = TGET_ASYNC<CollEngine::CCU>(x[1], src, c, peer, a);
            auto d = TPUT_ASYNC_NOTIFY<CollEngine::CCU>(dst, x[0], sig, 1, NotifyOp::Set, c, peer, b);
            return TTEST<CollEngine::CCU>(sig, 1, WaitCmp::EQ, c, d);
        }"""
        nodes = fusion.extract_explicit_schedule(source, "Mixed").nodes
        self.assertEqual([n["data_in"] for n in nodes], [None, None, 0, 2])
        self.assertEqual(nodes[1]["event_uses"], [2])
        self.assertFalse(any(n["ms"] for n in nodes))
        dynamic = fusion.extract_explicit_schedule(source.replace("x[1]", "x[peer]"), "Mixed").nodes
        self.assertEqual(dynamic[2]["data_defs"], (1, 0))
        self.assertIsNone(dynamic[2]["data_in"])

    def test_killed_definition_and_alias_of_event(self):
        program, _ = kernel("""
            auto tmp = ccu::ScratchLike(src[0]);
            auto a = TREDUCE<CollEngine::CCU>(src, tmp, ReduceOp::Sum);
            auto e = a;
            auto b = TREDUCE<CollEngine::CCU>(other, tmp, ReduceOp::Min, e);
            auto done = TBROADCAST<CollEngine::CCU>(dst, tmp);
        """)
        self.assertEqual([n["data_uses"] for n in program.nodes], [[], [2], []])
        self.assertEqual([n["ms"] for n in program.nodes], [False, True, False])
        self.assertEqual(program.nodes[2]["data_in"], 1)

    def test_mixed_program_preserves_non_adjacent_dependency(self):
        source = """
        __ccu__ CcuEvent Mixed(ParallelGroup<Gm>& x, ParallelGroup<Gm>& y, Gm& src, Gm& dst, uint32_t peer) {
            auto c = ccu::GetContext();
            auto t = ccu::ScratchLike(x[0]);
            auto a = TREDUCE<CollEngine::CCU>(x, t, ReduceOp::Sum, c);
            auto b = TPUT_ASYNC<CollEngine::CCU>(dst, src, c, peer, a);
            return TBROADCAST<CollEngine::CCU>(y, t, c, b);
        }"""
        program = fusion.extract_explicit_schedule(source, "Mixed")
        self.assertEqual(program.nodes[0]["data_uses"], [2])
        self.assertEqual(program.nodes[2]["data_in"], 0)
        self.assertEqual(program.nodes[2]["event_in"], 1)
        self.assertFalse(program.nodes[0]["ms"])

    def test_schedule_tracks_event_reassignment(self):
        source = """void Entry() {
            e = TBROADCAST<CollEngine::CCU>(mid, src, ctx);
            e = TBROADCAST<CollEngine::CCU>(mid, src, ctx);
            ready = e;
            auto r = TREDUCE<CollEngine::CCU>(mid, tmp, ReduceOp::Sum, ctx, ready);
            ready = OtherEvent();
            auto b = TBROADCAST<CollEngine::CCU>(dst, tmp, ctx, ready);
        }"""
        nodes = fusion.extract_schedule(source, "Entry")
        self.assertEqual([n["event_in"] for n in nodes], [None, None, 1, None])
        self.assertEqual([n["data_in"] for n in nodes], [None, None, 1, 2])

    def test_nested_calls_and_ambiguous_field_copies_are_rejected(self):
        with self.assertRaisesRegex(fusion.ExtractError, "nested CCU"):
            fusion.schedule_from_calls("""{
                TBROADCAST<CollEngine::CCU>(dst, tmp, ctx, TREDUCE<CollEngine::CCU>(src, tmp, op, ctx));
            }""")
        with self.assertRaisesRegex(fusion.ExtractError, "ambiguous loop-carried"):
            fusion.schedule_from_calls("""{
                state.a = state.b;
                state.b = state.a;
                TBROADCAST<CollEngine::CCU>(dst, tmp, ctx, state.a.event);
            }""")


class InlineGraphTest(unittest.TestCase):
    source = """__global__ AICORE void Test() {
        auto t = ccu::ScratchLike(x[0]);
        auto u = ccu::ScratchLike(y[0]);
        auto a = TREDUCE<CollEngine::CCU>(x, t, ReduceOp::Sum);
        auto b = TREDUCE<CollEngine::CCU>(y, u, ReduceOp::Sum);
        auto c = TBROADCAST<CollEngine::CCU>(p, t);
        auto d = TBROADCAST<CollEngine::CCU>(q, u);
        d.Wait();
    }"""

    def schedule(self, source, expected):
        plan, lowered = lower(source)
        self.assertEqual(["".join(n["bind"] for n in p.nodes) for p in plan.parts], expected)
        self.assertEqual(lowered.count("SubmitCcuProgramViews<"), len(expected))
        return plan, lowered

    def test_interleaved(self):
        # One chain has an explicit event; the other is inferred from data.
        plan, code = self.schedule(self.source.replace("p, t)", "p, t, a)"), ["ac", "bd"])
        self.assertEqual([p.global_slots for p in plan.parts], [(0, 2, 4), (1, 3, 5)])
        self.assertEqual(fusion.reordered_buffer_pairs(plan), [(1, 2), (2, 5), (4, 5)])
        self.assertEqual([p.nodes[0]["event_uses"] for p in plan.parts], [[1], []])
        for part in plan.parts:
            self.assertTrue(part.nodes[0]["ms"])
            self.assertEqual(part.nodes[1]["data_in"], 0)
            self.assertEqual(part.nodes[1]["event_in"], 0)
        self.assertLess(code.index("c.Wait()"), code.index("auto d ="))

    def test_reverse_consumers_and_tail_events(self):
        source = self.source.replace("p, t)", "p, u)").replace("q, u)", "q, t)")
        _, code = self.schedule(source.replace("d.Wait();", "c.Wait(); d.Wait();"), ["bc", "ad"])
        self.assertEqual(code.count("d.Wait()"), 1)
        # Conflicting writes to p must retain their original order even without a wait.
        plan, _ = self.schedule(source.replace("q, t)", "p, t)"), ["bc", "ad"])
        self.assertEqual([part.views for part in plan.parts], [["y", "p"], ["x", "p"]])

    def test_reordered_event_alias_stays_in_scope(self):
        source = self.source.replace("auto c =", "auto ready = b; auto copy = ready; auto c =")
        source = source.replace("auto d =", "copy.Wait(); auto d =")
        _, code = self.schedule(source, ["ac", "b", "d"])
        positions = [code.index(token) for token in ("auto b =", "auto ready = b", "auto copy = ready", "copy.Wait()")]
        self.assertEqual(positions, sorted(positions))

    def test_anti_dependency_and_event_join(self):
        # b reads y before c overwrites it, or c explicitly waits on b.
        for src in (self.source.replace("p, t)", "y, t)"), self.source.replace("p, t)", "p, t, b)")):
            plan, code = self.schedule(src, ["b", "ac", "d"])
            self.assertLess(code.index("b.Wait()"), code.index("auto c ="))
            self.assertTrue(plan.parts[1].nodes[0]["ms"])
            self.assertFalse(plan.parts[0].nodes[0]["ms"])
            self.assertIsNone(plan.parts[-1].nodes[0]["data_in"])

    def test_external_consumer_preserves_gm(self):
        source = self.source.replace("d.Wait();", "auto e = TBROADCAST<CollEngine::CCU>(r, t); e.Wait();")
        plan, _ = self.schedule(source, ["ac", "bd", "e"])
        self.assertFalse(plan.parts[0].nodes[0]["ms"])
        self.assertTrue(plan.parts[1].nodes[0]["ms"])
        self.assertEqual(plan.nodes[0]["data_uses"], [2, 4])

    def test_opaque_barrier_and_partial_fusion(self):
        source = self.source.replace("auto b =", "Opaque(); auto b =")
        plan, _ = self.schedule(source, ["a", "c", "bd"])
        self.assertFalse(plan.parts[0].nodes[0]["ms"])
        self.assertTrue(plan.parts[-1].nodes[0]["ms"])

    def test_event_orders_different_roots_without_a_data_edge(self):
        for event in ("", ", a"):
            plan, _ = kernel(f"""
                auto a = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(src), tmp, ReduceOp::Sum);
                auto b = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<1>(dst), tmp{event});
            """)
            self.assertEqual(len(plan.parts), 0 if event else 2)
            self.assertIsNone(plan.nodes[1]["data_in"])


class NonAdjacentTest(unittest.TestCase):
    @staticmethod
    def source(gap):
        return ENTRY.replace("auto event =", f"{gap}\n    auto event =")

    def test_independent_aiv_is_preserved_at_first_submit(self):
        gap = "int x = 1; auto y = x * 2; pto::TADD(dst, left, right);"
        plan, code = lower(self.source(gap))
        self.assertEqual(plan, lower(ENTRY)[0])
        self.assertTrue(plan.compact and plan.nodes[0]["ms"])
        self.assertEqual(code.count(gap), 1)
        self.assertLess(code.index("SubmitCcuProgram("), code.index(gap))
        self.assertLess(code.index(gap), code.index("event.Wait()"))

    def assert_split(self, source):
        plan, lowered = lower(source)
        self.assertEqual(len(plan.parts), 2)
        self.assertFalse(plan.parts[0].nodes[-1]["ms"])
        self.assertIsNone(plan.parts[1].nodes[0]["event_in"])
        self.assertIsNone(plan.parts[1].nodes[0]["data_in"])
        self.assertLess(lowered.index("SubmitCcuProgramViews"), lowered.index(".Wait()"))
        self.assertLess(lowered.index(".Wait()"), lowered.index("dsb(DSB_DDR)"))
        self.assertLess(lowered.index("dsb(DSB_DDR)"), lowered.rindex("SubmitCcuProgramViews"))
        return plan, lowered

    def test_hazards_and_side_effects_split_missions(self):
        for gap in (
            "TLOAD(tile, scratch[0]);",
            "TSTORE(out[0], tile);",
            "groups.Wait();",
            "TADD(z, x, y, groups);",
            "TADD(in, x, y);",
            "TADD(z, out, y);",
            "auto& ref = scratch; TADD(z, ref, y);",
            "auto ready = groups; ready.Wait();",
            "pipe_barrier(PIPE_V);",
            "if (flag) TADD(z, x, y);",
            "int x = *ptr;",
        ):
            with self.subTest(gap=gap):
                plan, lowered = self.assert_split(self.source(gap))
                self.assertEqual([p.global_slots for p in plan.parts], [(0, 2), (1, 2)])
                self.assertEqual("PartitionScratch" in lowered, "scratch" in gap)
                self.assertEqual(lowered.count(gap.split(";")[0]), 1)

    def test_invalid_bindings_or_control_flow(self):
        for gap in ("int out = a + b;", "int x = event + 1;", "if (flag) return;", "break;"):
            with self.subTest(gap=gap), self.assertRaises(fusion.ExtractError):
                lower(self.source(gap))

    def test_alias_before_chain_and_future_operand(self):
        self.assert_split(self.source("TADD(z, ref, y);").replace("auto scratch", "auto& ref = out; auto scratch"))
        source = self.source("TADD(late, x, y);").replace(
            "event.Wait();", "auto last = TREDUCE<CollEngine::CCU>(late, dst, ReduceOp::Max, event); last.Wait();"
        )
        plan, _ = self.assert_split(source)
        self.assertEqual([len(part.nodes) for part in plan.parts], [1, 2])

    def test_scratch_escape_across_writes(self):
        second = """
            auto sum = TREDUCE<CollEngine::CCU>(out, scratch, ReduceOp::Sum);
            auto done = TBROADCAST<CollEngine::CCU>(final, scratch);
            done.Wait();"""
        for gap in (
            "AddBias(out);",  # Neither reduction escapes.
            "Save(scratch);",
            "Save(scratch[0]);",
            "auto& ref = scratch; ns::Save(ref[i], saved);",
            "auto& saved = scratch[0];",
            "auto saved = scratch[0].data();",
            "View saved(scratch[i]);",
        ):
            with self.subTest(gap=gap):
                plan, code = self.assert_split(ENTRY.replace("event.Wait();", gap + second))
                escaped = "scratch" in gap
                for part in plan.parts:
                    self.assertEqual(part.nodes[0]["ms"], not escaped)
                    self.assertEqual("scratch" in part.views, escaped)
                self.assertEqual("PartitionScratch(" in code, escaped)

    def test_materialized_declaration_moves_with_submit(self):
        source = """__global__ AICORE void Kernel() {
            auto a = TBROADCAST<CollEngine::CCU>(mid, src);
            auto tmp = ccu::ScratchLike(mid[0]);
            auto r = TREDUCE<CollEngine::CCU>(mid, tmp, ReduceOp::Sum);
            Observe(tmp);
            auto done = TBROADCAST<CollEngine::CCU>(dst, tmp);
            done.Wait();
        }"""
        _, lowered = self.assert_split(source)
        self.assertLess(lowered.index("auto tmp ="), lowered.index("SubmitCcuProgramViews"))

    def test_public_result_remains_visible(self):
        source = ENTRY.replace("auto scratch = ccu::ScratchLike(in[0]);", "")
        plan, lowered = lower(source.replace("event.Wait();", "event.Wait(); TLOAD(tile, scratch[0]);"))
        self.assertFalse(plan.parts)
        self.assertFalse(plan.nodes[0]["ms"])
        self.assertIn("TLOAD(tile, scratch[0]);", lowered)

    def test_notification_budget(self):
        stages = [f"auto e{i} = TBROADCAST<CollEngine::CCU>(out, in);" for i in range(5)]
        self.assertEqual(len(kernel("Sync();".join(stages[:4]))[0].parts), 4)
        with self.assertRaisesRegex(fusion.ExtractError, "more than 4 missions"):
            kernel("Sync();".join(stages))

    def test_only_in_scope_local_scalars_can_cross_a_submit(self):
        for prefix in ("int flag = 0;", "{ int flag = 0; }", "volatile int flag = 0;", "auto& flag = *ptr;", ""):
            for gap in ("flag += 1;", "int y = flag + 1;"):
                with self.subTest(prefix=prefix, gap=gap):
                    source = self.source(gap).replace("auto scratch", prefix + " auto scratch")
                    plan, _ = lower(source if prefix else source.replace("Live()", "Live(int& flag)"))
                    self.assertEqual(len(plan.parts), 0 if prefix == "int flag = 0;" else 2)

    def test_preprocessing_cannot_hide_a_dependency(self):
        source = self.source("TADD(z, x, y);")
        with self.assertRaisesRegex(fusion.ExtractError, "changed during preprocessing"):
            fusion.lower_inline_program(source, source.replace("z, x", "z, out"))
        with self.assertRaisesRegex(fusion.ExtractError, "changed during preprocessing"):
            fusion.lower_inline_program(source, source.replace("TADD(z, x, y);", ""))


class ScratchTest(unittest.TestCase):
    def test_rank_specific_observer(self):
        for access, first_ms in (("tmp[0]", False), ("tmp[1]", True), ("ref[0]", False)):
            with self.subTest(access=access):
                plan, _ = kernel(f"""
                    auto tmp = ccu::ScratchLike(src[0]);
                    auto a = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(src), tmp, ReduceOp::Sum);
                    auto b = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(mid), tmp, a);
                    auto c = TREDUCE<CollEngine::CCU>(ccu::WithRoot<1>(src1), tmp, ReduceOp::Sum, b);
                    auto& ref = tmp;
                    Observe({access});
                    auto d = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<1>(dst), tmp, c);
                    d.Wait();""")
                self.assertEqual([n["ms"] for n in plan.nodes], [first_ms, False, False, False])

    def test_partial_write_does_not_initialize_arbitrary_rank(self):
        for access in ("tmp[1]", "tmp[i]", "ref[peer + 1]", "tmp"):
            with self.subTest(access=access), self.assertRaisesRegex(fusion.ExtractError, "uninitialized temporary"):
                kernel(f"""
                    auto tmp = ccu::ScratchLike(src[0]);
                    auto a = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(src), tmp, ReduceOp::Sum);
                    auto& ref = tmp;
                    Observe({access});
                    auto b = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(dst), tmp, a);
                    b.Wait();""")

    def test_dynamic_rank_after_full_and_partial_writes(self):
        plan, _ = kernel("""
            auto tmp = ccu::ScratchLike(src[0]);
            auto a = TBROADCAST<CollEngine::CCU>(tmp, src);
            auto b = TREDUCE<CollEngine::CCU>(ccu::WithRoot<0>(other), tmp, ReduceOp::Sum, a);
            auto c = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<0>(mid), tmp, b);
            Observe(tmp[i]);
            auto d = TBROADCAST<CollEngine::CCU>(dst, mid, c);
            d.Wait();""")
        self.assertFalse(plan.nodes[1]["ms"])

    def test_scratch_root_may_be_bound_by_later_part(self):
        producers = (
            "auto b = TBROADCAST<CollEngine::CCU>(ccu::WithRoot<1>(tmp), src);",
            "auto r = TREDUCE<CollEngine::CCU>(src, tmp, ReduceOp::Sum);",
        )
        for root_part, first in enumerate(producers):
            plan, code = kernel(f"""
                auto tmp = ccu::ScratchLike(src[0]);
                {first}
                Observe(tmp[0]);
                auto d = TREDUCE<CollEngine::CCU>(ccu::WithRoot<1>(tmp), dst, ReduceOp::Sum);
                d.Wait();""")
            slot = plan.parts[root_part].views.index("tmp")
            self.assertIn(f"PartitionScratch(ptoCcuContext_{plan.name}, {root_part}u, {slot}u,", code)


class CMakeTest(unittest.TestCase):
    def test_target_modes_and_source_properties(self):
        module = Path(__file__).resolve().parents[2] / "cmake/pto_ccu_fusion.cmake"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            out = src / "build"
            (src / "inline.cpp").write_text(ENTRY)
            (src / "host.cpp").write_text("void foo() {}")
            (src / "program.cpp").write_text("__ccu__ CcuEvent Plan() {}")
            (src / "program_aiv.cpp").write_text("__global__ AICORE void Run() { Plan(); }")
            (src / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.19)
project(test CXX)
set(PTO_CCU_INSTRUCTION_FUSION ON)
include("{module.as_posix()}")
add_library(host OBJECT "$<$<BOOL:1>:host.cpp>")
add_library(inline OBJECT inline.cpp)
add_library(explicit OBJECT program.cpp program_aiv.cpp)
set_property(TARGET explicit PROPERTY PTO_AUTO_CCU ON)
foreach(t inline explicit)
    target_compile_options(${{t}} PRIVATE --cce-aicore-arch=dav-c310-vec)
endforeach()
set_source_files_properties(inline.cpp program_aiv.cpp PROPERTIES
    COMPILE_DEFINITIONS SHARD_COUNT=4
    COMPILE_OPTIONS "$<$<BOOL:1>:-DLOCAL_OPT>;$<$<BOOL:0>:-DSKIP_OPT>"
    INCLUDE_DIRECTORIES "${{CMAKE_CURRENT_SOURCE_DIR}}/extra")
set_source_files_properties(program.cpp PROPERTIES COMPILE_DEFINITIONS PLAN_ONLY)
""")
            subprocess.run(["cmake", "-S", tmp, "-B", str(out), "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"], check=True)
            commands = {
                Path(row["file"]).name: row["command"]
                for row in json.loads((out / "compile_commands.json").read_text())
            }
            gen = out / "generated"
            for name, args in (
                ("inline.aiv.cpp", "inline/inline.ccu.hpp.args"),
                ("program.cpp", "explicit/program.cpp.args"),
            ):
                for flags in (commands[name], (gen / args).read_text()):
                    for flag in ("-DSHARD_COUNT=4", "-DLOCAL_OPT", "/extra"):
                        self.assertIn(flag, flags)
                    self.assertNotIn("PLAN_ONLY", flags)
                    self.assertNotIn("SKIP_OPT", flags)
            definition = (gen / "explicit/program.hpp.args").read_text()
            self.assertIn("-DPLAN_ONLY", definition)
            self.assertNotIn("SHARD_COUNT", definition)
            self.assertIn("host.cpp", commands)


if __name__ == "__main__":
    unittest.main()
