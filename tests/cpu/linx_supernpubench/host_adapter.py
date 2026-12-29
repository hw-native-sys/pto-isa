# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Explicit source-portability adaptations for the pinned SuperNPUBench tree.

This is a build adapter, not a benchmark implementation. Every replacement is
recorded in a patch; numerical kernels and golden checks remain in upstream.
"""

from pathlib import Path
import difflib
import re
import shutil
import sys


def mask(s):
    return re.sub(
        r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', lambda m: re.sub(r"[^\n]", " ", m[0]), s
    )


def match(s, i, left="(", right=")"):
    d = 1
    j = i + 1
    while d and j < len(s):
        d += (s[j] == left) - (s[j] == right)
        j += 1
    return j


def scopes(s):
    m = mask(s)
    functions = []
    macros = []
    for x in re.finditer(r"^[ \t]*#define\s+(\w+)", s, re.M):
        e = s.find("\n", x.end())
        while e > 0 and s[e - 1] == "\\":
            e = s.find("\n", e + 1)
        macros.append(dict(name=x[1], start=x.start(), end=e, kind="macro"))
    for x in re.finditer(r"\b(?:void|auto|uint64_t|uint32_t|bool|int|float)\s+([\w:]+)\s*\(", m):
        i = m.index("(", x.start())
        j = match(m, i)
        k = j
        while k < len(m) and (m[k].isspace() or m[k] == "\\"):
            k += 1
        if k == len(m) or m[k] != "{":
            continue
        e = match(m, k, "{", "}")
        functions.append(dict(name=x[1], start=x.start(), body=k, end=e, kind="function", signature=s[x.start() : k]))
    asm = []
    for x in re.finditer(r"\basm\s*(?:volatile\s*)?\(", m):
        i = m.index("(", x.start())
        j = match(m, i)
        owners = [o for o in macros + functions if o["start"] < x.start() < o["end"]]
        o = min(owners, key=lambda o: o["end"] - o["start"]) if owners else None
        # Macro functions are nested within their defining macro; use the macro owner.
        mo = [o for o in macros if o["start"] < x.start() < o["end"]]
        if mo:
            o = mo[0]
        asm.append(dict(start=x.start(), end=j, owner=o))
    return asm, functions, macros


def arguments(source, opening):
    """Split a benchmark call while preserving nested constructors and casts."""
    depth, begin, pieces = 1, opening + 1, []
    for pos in range(begin, len(source)):
        c = source[pos]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if depth == 0 or (depth == 1 and c == ","):
            pieces.append(source[begin:pos].strip())
            if depth == 0:
                return pieces, pos + 1
            begin = pos + 1
    raise ValueError("unterminated benchmark call")


def migrate(text):
    text = re.sub(r'#include\s*[<"]common/pto_tileop\.hpp[>"]', "#include <pto/pto-inst.hpp>", text)
    text = text.replace("__builtin_linx_sync_core()", "bench_ptoc::synchronize()")
    text = re.sub(r"\b__[A-Za-z0-9_]+_STORAGE\s*\(", "bench_ptoc::storageBits(", text)
    text = re.sub(r"(?<![\w:])(tile_type_traits|type_traits)\s*<", r"pto::linx_cpu::\1<", text)

    # Packed global view extents count logical elements. Pointer increments in
    # the benchmark still count the original two-lane storage carriers.
    def logical_gm(match):
        layout = match[0]
        for stored, logical in (("kStoredQD", "qD"), ("kStoredVD", "vD"), ("kStoredSkv", "Skv"), ("kStoredTk", "kTk")):
            layout = re.sub(r"\b" + stored + r"\b", logical, layout)
        return re.sub(r"\b([qv]D)\s*/\s*(?:kPackedFactor|2)\b", r"\1", layout)

    text = re.sub(r"global_tensor<[^,<>]+,\s*RowMajor<[^<>]+>>", logical_gm, text)
    text = re.sub(r"\b(TSTORE|TLOAD)_CUBE\b", r"\1", text)
    text = re.sub(r"\bTLOAD<\s*\w+\s*,\s*(\d+)\s*>\s*\(([^,;()]+),", r"TLOAD<\1>(\2,", text)
    text = re.sub(r"(TCI(?:_2D)?)<([\w:]+)\s*,", r"\1<\2&,", text)
    text = re.sub(r"(?:pto::)?TREDUCEPREFIXVIEW<([^>]+)>\((\w+)\)", r"bench_ptoc::prefix<\1>(\2)", text)
    text = re.sub(r"\bTPARTELEMENT\((\w+)\)", r"\1.data()", text)
    text = re.sub(
        r"MGATHER_MASK<Values, ByteOffsets, Mask, GM,", "MGATHER_MASK<Values&, ByteOffsets&, Mask&, GM,", text
    )
    text = text.replace("region::TileArray<", "pto::TileArray<")
    text = text.replace(
        "auto as = range::assemble_init_last(d, 0);", "pto::TileWriter<Dst> writer; auto as=writer.single<Dst>(0);"
    ).replace("TLOAD(as, gm);", "TLOAD(as,gm); d=writer.finish();")
    text = text.replace("TPARTVIEW<CubeTileM32<float, M, N>, 1, 1>(parent)", "pto::TileReader(parent)").replace(
        "auto slot = tpv[0][0]", "auto slot=tpv.read<CubeTileM32<float,M,N>>(0)"
    )
    text = text.replace("TIMG2COLParams{", "bench_ptoc::ImageParams{")
    text = text.replace("TCI_ROW(", "bench_ptoc::axisIndex<true>(").replace("TCI_COL(", "bench_ptoc::axisIndex<false>(")
    # Convert the compiler's TileArray idiom to named reader and writer parents.
    for m in list(re.finditer(r"auto\s+(\w+)\s*=\s*(?:pto::)?TPARTVIEW<(\w+),\s*1,\s*[^>]+>\((\w+)\);", text)):
        variable, part, parent = m.groups()
        text = text.replace(m[0], f"auto {variable} = pto::TileReader({parent});")
        text = re.sub(
            r"\b" + variable + r"\[0\]\[([^\]]+)\]",
            rf"{variable}.template read<{part}>((\1)*{part}::LogicalTileBytes/128)",
            text,
        )
    for m in list(re.finditer(r"(?:pto::)?TileArray<(\w+),\s*1,\s*([^>]+)>\s+(\w+)\s*;", text)):
        part, count, variable = m.groups()
        finish = re.search(r"TASSEMBLY<(\w+)>\(std::move\(" + variable + r"\)\)", text)
        if finish:
            text = text.replace(m[0], f"pto::TileWriter<{finish[1]}> {variable};")
            text = text.replace(finish[0], f"{variable}.finish()")
            text = re.sub(
                r"\b" + variable + r"\[0\]\[([^\]]+)\]", rf"bench_ptoc::slot<{part},{count}>({variable},\1)", text
            )
    # Each result of a writable bit cast is a separately owned tile. Copy its
    # bit pattern back after each write so later reads of the parent see it.
    aliases = {
        m[1]: (m[2], m[3])
        for m in re.finditer(r"auto\s+(\w+)\s*=\s*(?:pto::)?reinterpret_tile<([\w:]+)>\((\w+)\)", mask(text))
    }
    edits = []
    for m in re.finditer(r"(?<![\w:])(?:pto::)?(T[A-Z_0-9]+)\s*(<[^;(){}]*?>)?\s*\(", mask(text)):
        op, template = m[1], m[2] or ""
        args, end = arguments(text, m.end() - 1)
        if not args:
            continue
        original = text[m.start() : end]
        call = original
        if op in ("TCMP", "TCMPS") and len(args) == 3:
            call = "bench_ptoc::compare" + template + "(" + ", ".join(args) + ")"
        elif op == "TSEL" and len(args) == 3:
            call = "bench_ptoc::select(" + ", ".join(args) + ")"
        elif op == "TSELS" and len(args) == 4:
            call = "bench_ptoc::select_scalar(" + ", ".join(args) + ")"
        elif op in ("TMATMUL_ACC", "TMATMUL_MX_ACC", "TGEMV_ACC", "TGEMV_MX_ACC") and len(args) >= 4:
            call = (
                "[&]{auto previous="
                + args[1]
                + "; "
                + op
                + template
                + "("
                + ", ".join([args[0], "previous", *args[2:]])
                + ");}()"
            )
        elif op == "TIMG2COL_SPART" and len(args) == 4:
            pe = re.sub(r"/\*.*?\*/", "", args[-1]).strip()
            call = "bench_ptoc::imageToColumn" + template[:-1] + "," + pe + ">(" + ", ".join(args[:-1]) + ")"
        dst = args[0]
        if dst in aliases and op not in ("TSTORE",):
            element, parent = aliases[dst]
            call = (
                "[&]{"
                + call
                + "; pto::TMOV("
                + parent
                + ",pto::reinterpret_tile<typename std::remove_cvref_t<decltype("
                + parent
                + ")>::DType>("
                + dst
                + "));}()"
            )
        if call != original:
            edits.append((m.start(), end, call))
    for start, end, value in reversed(edits):
        text = text[:start] + value + text[end:]
    for name, (element, parent) in aliases.items():
        # A fresh copy at the declaration is equivalent for read-only aliases
        # and supplies writable storage for explicit read/modify/write kernels.
        text = re.sub(
            r"(auto\s+" + re.escape(name) + r"\s*=\s*)(?:pto::)?reinterpret_tile", r"\1bench_ptoc::bits_copy", text
        )
    text = text.replace("pto_matmul_detail::NoScaleOperand", "pto::NoOperand").replace("PTO_SHARED_INLINE", "inline")
    text = re.sub(r"using\s+Bf16GroupMaxCellView\s*=\s*region::SubTileView<[^;]+;", "", text)
    text = re.sub(
        r"Bf16GroupMaxCellView\s+(\w+)\(\s*(\w+),\s*0,\s*(\w+),\s*\w+\)",
        r"auto \1=pto::TileReader(\2).template read<Bf16GroupMaxCellTile>(\3)",
        text,
    )
    # The broadcast selector survives the migration. Both the four- and
    # five-type spellings describe operands now deduced from Reader fragments.
    text = re.sub(r"(TROWEXPAND\w*)<\s*(?:\w+\s*,\s*){4,5}([^;<>]+)>", r"\1<\2>", text)
    # Static views inherit constness from their pointer. Dynamic matrix aliases
    # from shared benchmark headers take an explicit logical row pitch.
    views = set(re.findall(r"using\s+(\w+)\s*=\s*(?:pto::)?global_tensor\s*<", mask(text))) | {
        "GFlat",
        "GFloat",
        "gm_h",
        "gm_f",
    }
    types = r"(?:pto::)?global_tensor\s*<[^;{}\n]+?>" + "|" + "|".join(sorted(views, key=len, reverse=True))
    edits = []
    for m in re.finditer(r"(?<![\w:])(" + types + r")\s+(\w+)\s*\(", mask(text)):
        vals, end = arguments(text, m.end() - 1)
        if vals and vals[0] and not re.match(r"(?:const |typename |struct )", vals[0]):
            ty = m[1]
            decl = "auto " + m[2] + "=bench_ptoc::memory<" + ty + ">(" + ", ".join(vals) + ")"
            while follow := re.match(r"\s*,\s*(\w+)\s*\(", text[end:]):
                vals, end = arguments(text, end + follow.end() - 1)
                decl += "; auto " + follow[1] + "=bench_ptoc::memory<" + ty + ">(" + ", ".join(vals) + ")"
            edits.append((m.start(), end, decl))
    for start, end, value in reversed(edits):
        text = text[:start] + value + text[end:]
    return text


def prepare(source, destination):
    shutil.copytree(source, destination, dirs_exist_ok=True)
    changes = []
    for path in sorted(destination.rglob("*")):
        simt_makefile = path.relative_to(destination).as_posix() == "test/solution/transpose/Makefile"
        if path.suffix not in (".cpp", ".hpp", ".h") and not simt_makefile:
            continue
        original = path.read_text()
        text = original
        if path.relative_to(destination).as_posix() == "test/solution/tileop-test/tlsu/src/mgather_cas.cpp":
            text = re.sub(r"\bMGATHER_CAS\(", "bench_ptoc::casBits(", text)
        if path.relative_to(destination).as_posix() == "kernels/basic_op/gather/detail/gather.hpp":
            # This benchmark uses the older row-coalesced interface. PTO-C's
            # MGATHER takes one byte displacement per output element.
            text = re.sub(r"\bMGATHER\(", "bench_ptoc::gatherRows(", text)
        if (
            "uint16_t, 1, tM" in text
            and path.relative_to(destination).as_posix() == "kernels/basic_op/concat/detail/concat_scatter.hpp"
        ):
            # Keep the benchmark's U16 arithmetic and widen only its final byte
            # displacements to the S/U32 or S/U64 indexed-memory interface.
            text = re.sub(r"\bMSCATTER\(", "bench_ptoc::scatterNarrow(", text)
        if path.stem in ("matmul_shared", "matmul_lowp", "matmul_shared_lowp", "matmul_hif4_l1_quantize"):
            # Map the old cooperative M group to four private, single-bank
            # workers in LXT1..4. Each loads its own A, ScaleA and full B.
            text = text.replace("get_thread_idx()", "bench_ptoc::matrixRank()")
        if path.name in ("matmul_shared.hpp", "matmul_shared_lowp.hpp"):
            text = text.replace("kTileRows, tK, kValidRowM, tK", "32, tK, kPeM, tK")
            text = re.sub(r"kTileRows, kPaddedScaleK,\s*kValidRowM, kScaleK", "32, kPaddedScaleK, kPeM, kScaleK", text)
            text = text.replace("itA gIterA(a_ptr);", "itA gIterA(a_ptr + tid * kPeM * gK);")
            text = text.replace("gIterA(i,", "gIterA(i * (kGroupM / 32),")
            text = text.replace("a_ptr + i * kGroupM * kStoredGK", "a_ptr + (i * kGroupM + tid * kPeM) * kStoredGK")
            text = text.replace("a_scale_ptr + i * kGroupM *", "a_scale_ptr + (i * kGroupM + tid * kPeM) *")
            text = text.replace(
                "std::conditional_t<(kPeM <= 16), tileCM16, tileCM32>", "CubeAccumulatorM32<float, 32, tN, kPeM, tN>"
            )
            text = text.replace("itC gIterC(c_ptr);", "itC gIterC(c_ptr + tid * kPeM * gN);")
            text = text.replace("gIterC(i * kPeNum + tid, j)", "gIterC(i * (kGroupM / 32), j)")
        if path.stem in ("fa_2d_unroll_gmma", "fa_fixpipe", "fa_gmma_kchains"):
            # Both QK and PV operate on the LXT's own rows. Global iterators
            # use logical rows even for packed HIF4 input.
            text = text.replace("get_thread_idx()", "bench_ptoc::matrixRank()")
            text = re.sub(r"kTileRows, qD,\s*kGroupM, qD", "kPeTm, qD, kPeTm, qD", text)
            text = text.replace("gIterQ(i, 0)", "gIterQ(i * kPeNum + tid, 0)")
            text = re.sub(r",\s*kGroupM\);", ", kPeTm);", text)
            # Retire the last K generation before reserving a large V.
            text = text.replace("auto gV = gIterV", "tK = {}; auto gV = gIterV")
        if path.stem == "fa_hif4":
            text = text.replace("get_thread_idx()", "bench_ptoc::matrixRank()")
            text = text.replace("__fp4_hif4x2,128,QChunk", "__fp4_hif4x2,32,QChunk")
            text = text.replace("uint32_t,128,32,128,QChunk", "uint32_t,32,32,32,QChunk")
            text = text.replace("RowMajor<128,QD", "RowMajor<32,QD")
            text = text.replace("qb*128*(QD", "(qb*128+pe*32)*(QD")
            text = text.replace("fixp::keep_acc(),128)", "fixp::keep_acc(),32)")
        if path.stem in ("fa_lowp_algC_final", "fa_lowp_algD", "fa_lowp_algD2"):
            # Each narrow LXT advances the private Q and scale views by
            # 32 rows. K/V are replicated and PV consumes a local M32.
            text = text.replace("get_thread_idx()", "bench_ptoc::matrixRank()")
            text = text.replace("MatrixType, 128, kPhysicalD, 128, qD", "MatrixType, 32, kPhysicalD, 32, qD")
            text = text.replace("__fp8_e8m0, 128, kPaddedQScaleCols, 128,", "__fp8_e8m0, 32, kPaddedQScaleCols, 32,")
            text = text.replace("qb * kGroupM * kStoredQD", "(qb * kGroupM + tid * kPeM) * kStoredQD")
            text = text.replace("qScaleIter(qb, 0)", "qScaleIter(qb * kPeNum + tid, 0)")
            text = text.replace(", kGroupM);", ", kPeM);")
        if path.name == "fa_lowp_algC_final.hpp":
            # Algorithm C packs each Q row into qD/2 bytes. V prime is a
            # private, per-worker all-ones operand for the denominator.
            text = text.replace("RowMajor<kGroupM, qD / kPackedFactor>", "RowMajor<kPeM, qD / kPackedFactor>")
            text = text.replace("__fp4_e2m1x2, 128, qD, 128, qD", "__fp4_e2m1x2, kPeM, qD, kPeM, qD")
            text = text.replace(
                "qb * kGroupM * (qD / kPackedFactor)", "(qb * kGroupM + tid * kPeM) * (qD / kPackedFactor)"
            )
            text = text.replace("static __bf16 kVPrimeOnes", "__bf16 kVPrimeOnes")
        if path.name == "fa_lowp_algD2.hpp":
            # One BF16 pair is packed into one 128-byte CUBE_M32 cell.
            text = text.replace(
                "PackedBf16GroupSums packedGroupSums;",
                "using PackedPair = VecTileM32<uint16_t, kPeM, 2>; pto::TileWriter<PackedBf16GroupSums> packedWriter;",
            )
            text = re.sub(
                r"auto dst = range::assemble(?:_last|_middle)?<1, (?:0|Pair)>\(packedGroupSums\);",
                "auto dst = bench_ptoc::slot<PackedPair,kPScaleCols/2>(packedWriter, Pair);",
                text,
            )
            text = text.replace("TPACK_ASS(", "TPACK(").replace(
                "auto packedBf16 =", "auto packedGroupSums = packedWriter.finish(); auto packedBf16 ="
            )
        if path.name == "qli_partitioned.hpp":
            # Each LXT loads the 32-token K slice it owns. Q is
            # replicated in private Right STREG and scores join at SA1.
            text = text.replace("SharedMatrixLeft<__fp4_e2m1x2, 128, 128>", "SharedMatrixLeft<__fp4_e2m1x2, 32, 128>")
            text = text.replace(
                "SharedMatrixLeft<__fp8_e8m0, 128, 32, 128, 4>", "SharedMatrixLeft<__fp8_e8m0, 32, 32, 32, 4>"
            )
            text = text.replace("const int local = offset;", "const int local = offset + pe * 32;")
            # Preserve the original TFMA with both CellReg subviews.
            text = re.sub(
                r"asm volatile\(.*?Pair::TilesizeCode\)\);",
                "TFMA(acc, pto::TileReader(scores).template read<Pair>(cell), "
                "pto::TileReader(weights).template read<Pair>(cell), acc);",
                text,
                flags=re.S,
            )
        if path.name == "qli.cpp" and path.parent.parent.name == "QLI":
            # Match SSM startup, including a single PE0 file service.
            text = text.replace('#include "compat.h"', "#include <cstdio>")
            text = text.replace("hosted_sync()", "bench_ptoc::synchronize()")
            text = re.sub(
                r"long file_call\(.*?\n\} // namespace",
                "int transfer(const char* path, void* buffer, long length, bool write) {"
                'auto *fp = std::fopen(path, write ? "wb" : "rb"); if (!fp) return -1;'
                "size_t n = write ? std::fwrite(buffer, 1, length, fp) : std::fread(buffer, 1, length, fp);"
                "return std::fclose(fp) || n != static_cast<size_t>(length) ? -1 : 0; } } // namespace",
                text,
                flags=re.S,
            )
            text += (
                '\nextern "C" int main(){auto pe=bench_ptoc::matrixRank(); if(!pe) __ssm_pto_invocation_initialize(nullptr); '
                "bench_ptoc::synchronize(); return __linx_group_pe_main(pe, nullptr); }\n"
            )
        if path.name == "argmaxv2_rsplit.hpp":
            # Two partial row-major stage tiles retain their logical
            # lengths. Reserve a full M32 backing register on LXT1..4.
            text = text.replace(
                "kOuter, kPad, BLayout::RowMajor, -1,", "(kOuter == 16 ? 32 : kOuter), kPad, BLayout::RowMajor, -1,"
            )
            text = text.replace("std::uint32_t, kOuter, kPad,", "std::uint32_t, (kOuter == 16 ? 32 : kOuter), kPad,")
        if path.name == "mt_barrier.hpp":
            text = re.sub(
                r"(inline void mt_barrier\([^)]*\)\s*\{).*?\n\}", r"\1 bench_ptoc::synchronize(); }", text, flags=re.S
            )
        if path.name in ("reducemax_rowvec.hpp", "reduceprod_rowvec.hpp", "reducesum_rowvec.hpp"):
            # A narrow LXT loads physical M32. Keep the original M16
            # iterator and valid rows for the final, partially filled tile.
            text = text.replace(
                "tile_shapeData dataTile;", "Tile<Location::Vec, dtype, 32, tN, BLayout::RowMajor, tM, tN> dataTile;"
            )
        if path.name == "gmov.cpp":
            text = text.replace("GMOV<15>(tC, /*peer_tid=*/0, tA);", "TMOV(tC, tA);")
        if path.name == "tcolmax_boxcol.cpp":
            text = text.replace("TCOLMAX(tC, tA)", "bench_ptoc::columnReduction<true>(tC,tA)")
        if path.name == "fixp_tmatmul.cpp":
            text = text.replace("get_thread_idx()", "bench_ptoc::matrixRank()")
            text = text.replace("SharedMatrixLeft<__half, 4 * kM, kK>", "SharedMatrixLeft<__half, kM, kK>")
            text = text.replace(
                "SharedMatrixLeft<__half, kARows, kACols>",
                "SharedMatrixLeft<__half, TransA ? kK : TM, TransA ? TM : kK>",
            )
            text = re.sub(
                r"(void run_matmul_shared(?:_nostore)?\(.*?gm_a gA\()a_ptr",
                r"\1a_ptr + bench_ptoc::matrixRank() * kM * kK",
                text,
                flags=re.S,
            )
            text = re.sub(
                r"(void run_matmul_shared_transpose\(.*?gm_a gA\()a_ptr",
                r"\1a_ptr + bench_ptoc::matrixRank() * TM * (TransA ? 1 : kK)",
                text,
                flags=re.S,
            )
            text = text.replace("static volatile int g_numeric_failure", "static thread_local int g_numeric_failure")
        if re.fullmatch(r"tcol(sum|max)_\w+_16x16.cpp", path.name):
            text = text.replace("TCOLSUM(dst,s)", "bench_ptoc::columnReduction<false>(dst,s)")
            text = text.replace("TCOLMAX(dst,s)", "bench_ptoc::columnReduction<true>(dst,s)")
        if path.name == "memory_bench.hpp":
            # The retired peer instruction names the sole worker as
            # both sender and receiver in this microbenchmark.
            text = text.replace("GMOV(tC, 0, tA);", "TMOV(tC, tA);")
            # The only inline-assembly TIMG2COL workload is the 1x1 identity
            # reshape. Load the same 16-row slice on each worker.
            text = text.replace('#include "timg2col_tileop.hpp"', "")
            text = re.sub(
                r"constexpr uint64_t param0 = microbench::PackTIMG2COLParam0.*?microbench::TIMG2COL_ASM<GroupM>[^;]+;",
                "GMOut input(a + pe * LocalM * C0); TLOAD(tC, input);",
                text,
                flags=re.S,
            )
        if path.name.startswith("timg2col_") and path.suffix == ".cpp":
            text = text.replace(
                "for (int i=0;i<M*N;++i) a[i]", "if (get_thread_idx()==0) { for (int i=0;i<M*N;++i) a[i]"
            )
            text = text.replace("BENCHSTART;", "} bench_ptoc::synchronize(); BENCHSTART;")
            text = text.replace("BENCHEND;", "BENCHEND; bench_ptoc::synchronize();")
        if simt_makefile:
            text = text.replace("override CC_OPTS += -mllvm -linxv5-enable-generic-element=true", "")
        if path.name == "range_subview.cpp":
            text = text.replace("range::subview(s)", "pto::TileReader(s).read<Src>(0)")
        if path.name == "quant_sparse_flash_mla.hpp":
            # PE0's masked Shared load reads all four GM probability shards.
            # Host PE threads must all finish their local TSTORE before this read.
            text = text.replace(
                "TSTORE(gProbShard, tPShard);", "TSTORE(gProbShard, tPShard); bench_ptoc::synchronize();"
            )
        if path.name == "quant_sparse_flash_mla.cpp":
            text = text.replace(
                "(odttype*)MAP_MEM_BASE",
                "reinterpret_cast<odttype*>(pto::linx_cpu::globalAddress(reinterpret_cast<void*>(MAP_MEM_BASE),0,1))",
            )
            text = re.sub(
                r"reinterpret_cast<(\w+\*)>\((\w+_addr)\)",
                r"reinterpret_cast<\1>(pto::linx_cpu::globalAddress(reinterpret_cast<void*>(\2),0,1))",
                text,
            )
            text = re.sub(
                r"volatile uint32_t\* finisher\s*=\s*reinterpret_cast<volatile uint32_t\*>\(0x10009000ULL\);\s*\*finisher = 0x5555;",
                "bench_ptoc::writeFinisher(0x5555);",
                text,
            )
        if path.name == "transpose_nd_simt_elementif.hpp":
            # A logical32 leaf is one physical M32 CELL. Preserve the scalar
            # gather loop, including its predicate, and store each valid prefix.
            text = text.replace("auto &vals = pto::TPARTELEMENT(leaf)", "auto &vals = leaf.data()")
            text = re.sub(r"pto::ElementTile<DType, TileElements> layout;\s*auto parts = [^;]+;", "", text)
            text = text.replace("parts.logical_index(part, e)", "(part * kLeaf + e)")
            text = text.replace(
                "pto::TileArray<pto::ElementTile<DType, kLeaf>, 1, kParts> gathered;",
                "using Leaf = pto::ElementTile<DType,kLeaf>; pto::TileWriter<pto::ElementTile<DType,TileElements>> gathered;",
            )
            text = text.replace("gathered[0][part]", "bench_ptoc::slot<Leaf,kParts>(gathered,part)")
            text = text.replace(
                "pto::TASSEMBLY<pto::ElementTile<DType, TileElements>>(std::move(gathered))", "gathered.finish()"
            )
            text = text.replace(
                "TSTORE(output + base, snapshot, TileElements);",
                "bench_ptoc::storeLogical32(output + base, snapshot, TileElements);",
            )
            text = re.sub(
                r"auto out_parts = pto::TPARTVIEW<kLeaf>\(snapshot, kTail\);\s*for \(int part[^{}]*\) \{[^{}]+?\}",
                "bench_ptoc::storeLogical32(output + base, snapshot, kTail);",
                text,
            )
            text = text.replace("parts.valid_size(part)", "std::clamp(kTail - part * kLeaf, 0, kLeaf)")
        if path.name in ("fa_2d_unroll_gmma.hpp", "fa_fixpipe.hpp", "fa_gmma_kchains.hpp"):
            # PTO-C Shared and local FP4 tiles describe individual lanes. Only
            # buffer offsets still use the benchmark's packed carrier counts.
            def logical_tile(m):
                return m[0].replace("kStoredQD", "qD").replace("kStoredTk", "kTk").replace("kPVStoredChunk", "kTk")

            text = re.sub(r"(?:SharedMatrix(?:Left|Right)|CubeTileM(?:16|32))<[^;<>]+>", logical_tile, text)
        # GCC does not implement GNU C range designators in C++. Initialize the
        # same raw array, before main, without changing its layout or contents.
        pattern = r"(static uint16_t xbits\[[^]\n]+\][^;\n]+?)= \{\[0 \.\.\. [^]\n]+\] = (0x[0-9a-fA-F]+)\};"
        text = re.sub(
            pattern,
            lambda m: m[1] + "= {};\nstatic const bool xbits_initialized = [] {\n"
            "    for (auto &x : xbits) x = " + m[2] + ";\n    return true;\n}();",
            text,
        )
        if path.name in ("hashtable_lookup.cpp", "hashtable_lookup_dataset.cpp"):
            # libstdc++'s thread headers expose POSIX ::sync, which collides
            # with the benchmark's unqualified anonymous-namespace variable.
            text = re.sub(r"\bsync\b", "lookup_sync", text)
        if path.name in ("moe_dispatch_mt.hpp", "moe_dispatch_mt_dyn.hpp"):
            # The native volatile/cache barrier is a four-PE rendezvous. Use
            # the host launcher's cancellable barrier for every phase.
            text = re.sub(
                r"(static inline void mtBarrier\(uint32_t phase\)\s*\{).*?\n\}",
                r"\1\n    (void)phase; bench_ptoc::synchronize();\n}",
                text,
                count=1,
                flags=re.S,
            )
        if path.name == "moe_dispatch_v2.cpp":
            text = text.replace("windowState[16]", "windowState[4 + kTileW]")
        if path.name in ("moe_dispatch_v2.hpp", "moe_dispatch_mt.hpp"):
            # A GM address is the payload address. Construct a view at that
            # address instead of type-punning the payload into a C++ descriptor.
            text = text.replace(
                "auto gs = reinterpret_cast<gm_st*>(windowState + 4);",
                "gm_st gs(reinterpret_cast<float*>(windowState + 4));",
            )
            text = text.replace("TSTORE(*gs,", "TSTORE(gs,").replace("TLOAD(readFlag, *gs)", "TLOAD(readFlag, gs)")
        if path.name == "group_token_vec_mt_dyn.hpp":
            text = text.replace("G4x1 gOffW(", "G1x4 gOffW(").replace("G4x1 gOffR(", "G1x4 gOffR(")
        if path.name == "mxquant.hpp":
            # OCP MX E4M3 quantization saturates at +/-448. PTO-C TCVT
            # defaults to Sat=0. Make the algorithm's clipping explicit.
            text = text.replace(
                "TCVT(quant, scaled);",
                "TMAXS(scaled,scaled,__bf16(-448)); TMINS(scaled,scaled,__bf16(448)); TCVT(quant, scaled);",
            )
        if path.name == "linx_print.h":
            # The host console implements the benchmark's single-byte UART.
            text = "#include <stdio.h>\n" + re.sub(
                r"(static inline void linxi_putc\(char c\)\s*\{).*?\n\}",
                r"\1\n    putchar((unsigned char)c);\n}",
                text,
                count=1,
                flags=re.S,
            )
        replacements = {}
        if "fa_tcvt_packed_x2" in text or "fa_kchains_tcvt_packed_x2" in text:
            _, functions, _ = scopes(text)
            for item in reversed(functions):
                if item["name"].endswith("tcvt_packed_x2"):
                    text = text[: item["body"]] + "{ pto::TCVT(dst,src); }" + text[item["end"] :]
        text = re.sub(
            r"TLOAD\(keys,\s*(reinterpret_cast<const uint64_t\s*\*>\(queries\s*\+\s*base\)),\s*32u\)",
            r"TLOAD(keys,pto::global_tensor<const uint64_t,pto::RowMajor<32,1>>(\1))",
            text,
        )
        if path.name == "histogram_cumsum_m32.hpp":
            replacements = {
                "group_tmuls_cell": "auto view = pto::TileReader(parent).read<I32Tile>(cell); TMULS(dst, view, scalar);",
                "group_tadd_cell_pair": "pto::TileReader reader(parent); TADD(dst, reader.read<I32Tile>(cell0), reader.read<I32Tile>(cell1));",
                "group_tadd_cell_tail": "TADD(dst, pto::TileReader(parent).read<I32Tile>(cell0), addend);",
                "tstore_i32_strided": "global_tensor<int32_t, RowMajor<-1, -1>> memory(base, kLane, 1, strideBytes / sizeof(int32_t)); TSTORE(memory, src);",
            }
        if path.name in ("mega_moe_sim.cpp", "mega_moe_sim_mt.cpp", "mega_moe_sim_mt_dyn.cpp"):
            # The model's test-finisher MMIO carries the kernel verdict. Verify
            # the same value on the host and keep every worker's main exit code.
            text = text.replace(
                "volatile uint32_t* finisher = reinterpret_cast<volatile uint32_t*>(0x10009000ULL);", ""
            )
            text = re.sub(r"\*finisher = ([^;]+);", r"bench_ptoc::writeFinisher(\1);", text)
            # The fixture's zero-fill loop uses a weight payload length for its
            # much smaller E8M0 arrays. Initialise precisely the declared bytes.
            text = re.sub(r"(g_mmWeightScales[12])\[i\] = 0x00;", r"if (i < sizeof(\1)) \1[i] = 0x00;", text)
        if path.name == "region_tilearray.cpp":
            # TileArray placed narrow rectangles side by side. PTO-C Writer
            # offsets count contiguous physical CELLs. Scatter the four compact
            # Reader fragments into their original logical GM column windows.
            text = text.replace(
                "TSTORE(go0, result);",
                """pto::TileReader reader(result);
    for (unsigned part = 0; part < NF; ++part) {
        pto::global_tensor<float, pto::RowMajor<PM, FN>> columns(gout + part*FN, PM, FN, PN);
        TSTORE(columns, reader.read<Fragment>(part * Fragment::LogicalTileBytes / 128));
    }""",
            )
        if path.name == "topk_tiled.hpp":
            # The old CUBE atomic encoded the M32 height implicitly.
            text = text.replace(
                "static_cast<uint32_t>(I32Tile::ValidCol));",
                "static_cast<uint32_t>(I32Tile::ValidCol), I32Tile::ValidRow);",
            )
        if path.name == "mxquant.hpp":
            replacements = {
                "tcvt_e8m0_ocp": "ScaleTile exponent; TCVT<LINX_RDN>(exponent,src); TMOV(amax_e8m0,pto::reinterpret_tile<uint8_t>(exponent));",
                "tcvt_e8m0_code_to_bf16": "TCVT(dst,pto::reinterpret_tile<__fp8_e8m0>(src));",
            }
        if path.name in ("qli_pto_opt_dynamic.hpp", "qli_pto_opt_simple.hpp"):
            replacements = {"TCOLSUMX": "TCOLSUM(dst, src);"}
        if path.name.startswith("hashtable_lookup_tileop_"):
            replacements = {
                "gather_masked": "pto::linx_cpu::gatherGpr(dst, base, offset, exec_mask);",
                "select_i32": "pto::linx_cpu::selectGpr(dst, mask, yes, no);",
                "equal_keys": "mask = pto::linx_cpu::compareGpr<CmpMode::EQ>(a, b);",
                "empty_keys": "pto::linx_cpu::assignCompareGpr<CmpMode::EQ, false>(mask, a, UINT64_MAX);",
            }
            assembly, _, _ = scopes(text)
            for item in reversed(assembly):
                owner = item["owner"]
                if not owner or owner["name"] != "lookup":
                    continue
                body = text[item["start"] : item["end"]]
                if "MGATHER" in body:
                    replacement = "pto::linx_cpu::gatherGpr(values, reinterpret_cast<const char*>(table) + 8, result, ~uint64_t{0});"
                elif "TSTORE" in body:
                    replacement = "global_tensor<int32_t, RowMajor<32, 1>> memory(dst); TSTORE(memory, result);"
                else:
                    raise ValueError(f"Unrecognized hash emitter: {body}")
                text = text[: item["start"]] + replacement + text[item["end"] :]
        if replacements:
            assembly, _, _ = scopes(text)
            seen = set()
            for item in reversed(assembly):
                owner = item["owner"]
                if owner and owner["name"] in replacements:
                    text = text[: item["start"]] + replacements[owner["name"]] + text[item["end"] :]
                    seen.add(owner["name"])
            if seen != replacements.keys():
                raise ValueError(f"Unrecognized native emitter in {path}: {seen}")
        if path.name in ("conv2d_img2col_dyn.hpp", "conv2d_img2col.hpp"):
            # Empty =Sr asm represents compiler-assigned Shared registers. Name
            # those two slots explicitly for a host compiler without S registers.
            text = text.replace(
                "      } else {\n        // The two Shared handles",
                "        pto::linx_cpu::publishSlot<0, 8>(tA);\n"
                "        pto::linx_cpu::publishSlot<1, 8>(tW);\n"
                "      } else {\n        // The two Shared handles",
            )
            text = text.replace('asm volatile("" : "=Sr"(tA.handle_ref()));', "pto::linx_cpu::acquireSlot<0>(tA);")
            text = text.replace('asm volatile("" : "=Sr"(tW.handle_ref()));', "pto::linx_cpu::acquireSlot<1>(tW);")
        if path.name in ("qli_check_opt_dynamic.cpp", "qli_check_opt.cpp"):
            text = text.replace('__asm__ __volatile__("B.HINT TRACE.begin\\n" : : :);', "(void)0;")
            text = text.replace('__asm__ __volatile__("B.HINT TRACE.end\\n" : : :);', "(void)0;")
            # Scalar as well as Tile accesses use the explicitly supplied GM map.
            for address in (
                "SRCQ_ADDR",
                "SRCK_ADDR",
                "SRCW_ADDR",
                "SRCSQ_ADDR",
                "SRCSK_ADDR",
                "OUT_SCORES",
                "OUT_INDICES",
                "KEY_SCRATCH",
            ):
                text = re.sub(
                    r"reinterpret_cast<([^>]+)>\(" + address + r"\)",
                    lambda m: "reinterpret_cast<"
                    + m[1]
                    + ">(pto::linx_cpu::globalAddress(reinterpret_cast<void*>("
                    + address
                    + "), 0, 1))",
                    text,
                )
        if path.name == "qli_check_opt.cpp":
            # Publish the K transpose from every host thread before PE0 enters QLI.
            text = re.sub(
                r'__asm__ volatile\("" : : : "memory"\);\s*ktt_ready\[tid\] = 1;.*?__asm__ volatile\("" : : : "memory"\);',
                "bench_ptoc::synchronize(); if (tid != 0) return 0;",
                text,
                flags=re.S,
            )
        if path.name == "moe_combine_mt_dyn.cpp":
            # Publish all PEs' reset/input writes before PE0 toggles windowState.
            # The upstream test relies on a lockstep startup and otherwise races.
            text = text.replace("        BENCHSTART;", "        bench_ptoc::synchronize();\n        BENCHSTART;")
        text = migrate(text)
        if path.name.startswith("dynamic_mx_quant_"):
            text = re.sub(r"(?<![\w:])TSTORE\(", "bench_ptoc::storeEncoded(", text)
        if text != original:
            path.write_text(text)
            rel = str(path.relative_to(destination))
            changes.extend(
                difflib.unified_diff(original.splitlines(True), text.splitlines(True), "a/" + rel, "b/" + rel)
            )
    (destination.parent / "host-adapter.patch").write_text("".join(changes))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
