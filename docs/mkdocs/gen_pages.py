# -*- coding: utf-8 -*-
# --------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# --------------------------------------------------------------------------------

"""
MkDocs build-time generator for PTO Tile Lib.

We intentionally keep MkDocs config under `docs/mkdocs/` and generate a *mirror*
of repository markdown into `docs/mkdocs/src/` so the site can browse markdown
across the entire repo (README files under kernels/, tests/, scripts/, etc.).

Key property:
- Generated pages preserve original repository paths, so existing repo-relative
  links like `docs/...` or `kernels/...` keep working in the site.
"""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass
from pathlib import Path

import mkdocs_gen_files


REPO_ROOT = Path(__file__).resolve().parents[2]

SKIP_PREFIXES = (
    ".git/",
    ".github/",
    ".gitcode/",
    ".venv/",
    ".venv-mkdocs/",
    "site/",
    "site_zh/",
    "build/",
    "build_tests/",
    ".idea/",
    ".vscode/",
)

SKIP_CONTAINS = ("/__pycache__/", "/CMakeFiles/")

ASSET_EXTS = {".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bnf"}

# Directory names whose README is the canonical index page.
# Used by _en_url_to_zh_url to map e.g. /docs/isa/ -> /docs/isa/README_zh/.
README_DIRS = {
    "coding",
    "isa",
    "machine",
    "assembly",
    "docs",
    "kernels",
    "tests",
    "demos",
    "scripts",
    "include",
    "cmake",
    "reference",
    "tutorials",
    "script",
    "package",
    "custom",
    "baseline",
    "add",
    "gemm_basic",
    "flash_atten",
    "gemm_performance",
    "a2a3",
    "a5",
    "kirin9030",
    "npu",
    "pto",
    "comm",
}


def _should_skip(rel_posix: str) -> bool:
    if rel_posix.startswith("docs/mkdocs/"):
        return True
    if rel_posix.endswith("/mkdocs.yml"):
        return True
    if rel_posix in ("docs/en/menu_ops_development.md", "docs/zh/menu_ops_development.md"):
        return True
    if rel_posix == "README.md":
        # The repo-root README maps to the site root URL and collides with the
        # curated homepage index.md (mkdocs drops it with a warning). Skip it
        # explicitly; inbound links to it are redirected to the homepage by
        # _rewrite_root_readme_links.
        return True
    if rel_posix.startswith(".venv"):
        return True
    if "site-packages/" in rel_posix:
        return True
    if any(rel_posix.startswith(p) for p in SKIP_PREFIXES):
        return True
    if any(s in rel_posix for s in SKIP_CONTAINS):
        return True
    if rel_posix.endswith((".pyc",)):
        return True
    return False


ABS_LINK_RE = re.compile(r"\]\(/((?!http)[^)]+)\)")
REL_IMG_RE = re.compile(r'(<img\b[^>]*\bsrc=["\'])((?!http|/|data:)[^"\'>]+)(["\'])')


def _rewrite_rel_imgs_for_build(text: str, src_rel: str) -> str:
    """Rewrite relative <img src="..."> paths so they resolve correctly from
    the MkDocs virtual page URL.

    MkDocs serves foo/bar.md at /foo/bar/, so a relative image path that
    works when browsing the repo (relative to foo/) needs to be adjusted
    to be relative to /foo/bar/ instead.  A README.md or index.md is served
    as its directory index, so foo/README.md maps to /foo/ rather than
    /foo/README/.

    Example:
      src_rel = "docs/en/getting-started.md"
      img_path = "figures/pto_logo.svg"  (relative to docs/)
      resolved repo path = docs/figures/pto_logo.svg
      MkDocs page URL   = /docs/getting-started/
      correct rel path  = ../figures/pto_logo.svg
    """
    # Directory containing the source file (repo-relative, posix).
    src_dir = Path(src_rel).parent.as_posix()  # e.g. "docs"

    # Virtual page directory (where MkDocs serves the page).
    # Derive it from MkDocs's own URL conversion so README.md/index.md are
    # treated as their directory index: foo/bar.md -> "foo/bar", but
    # foo/README.md -> "foo" (not "foo/README").
    page_dir = _md_to_url(src_rel).strip("/")

    def replace(m: re.Match) -> str:
        prefix, img_path, suffix = m.group(1), m.group(2), m.group(3)
        # Resolve image to repo-relative path.
        repo_img = (src_dir + "/" + img_path) if (src_dir and src_dir != ".") else img_path
        # Normalize (handle any ../ in original img_path).
        repo_img = posixpath.normpath(repo_img)
        # Compute relative path from page_dir to repo_img.
        rel = posixpath.relpath(repo_img, page_dir)  # e.g. ../figures/pto_logo.svg
        return f"{prefix}{rel}{suffix}"

    return REL_IMG_RE.sub(replace, text)


# Matches a relative markdown link that starts with one or more "../" components.
# Group 1: the full "../" prefix (every leading "../"), Group 2: the rest of the
# target.  The prefix must capture *all* leading "../" segments so the depth can
# be counted correctly; matching only the first one mis-counts deep links such as
# "../../../../docs/zh/isa/README.md" (4 levels) as a single level.
REL_LINK_RE = re.compile(r"\]\(((?:\.\./)+)([^)]+)\)")

# Matches repo-relative links into docs/mkdocs/src/ (e.g. mkdocs/src/manual/foo.md).
# These appear in repo-level docs so they resolve correctly during static browsing,
# but must be rewritten to root-absolute paths at MkDocs build time.
MKDOCS_SRC_LINK_RE = re.compile(r"\]\(mkdocs/src/([^)]+)\)")

# Strip stale "<!-- Generated from ... -->" header lines that accumulate on
# repeated builds when docs_dir is the same directory as the source files.
_GENERATED_HEADER_RE = re.compile(r"^(?:<!-- Generated from `[^`]*` -->\s*\n\n?)+", re.MULTILINE)


def _strip_generated_header(text: str) -> str:
    """Remove any leading '<!-- Generated from ... -->' comment blocks."""
    return _GENERATED_HEADER_RE.sub("", text)


def _rewrite_links_for_build(text: str, virtual_path: str) -> str:
    """Rewrite links in a hand-written docs/mkdocs/src/ file so they resolve
    correctly from the MkDocs virtual page URL.

    Two kinds of links are rewritten:

    1. Root-absolute links like /docs/en/isa/TADD.md  ->  ../docs/en/isa/TADD.md
       These are written with a leading '/' so they work when browsing the
       repo on GitHub/Gitee; at build time they need to be relative.

    2. Relative links whose "../" depth is wrong for the virtual path.
       Example: hand-written file lives at
         docs/mkdocs/src/manual/appendix-d.md  (repo path)
       so the author wrote  ../../docs/en/isa/TADD.md  (2 levels up from
       docs/mkdocs/src/manual/ to reach the repo root docs/).
       But the virtual path is  manual/appendix-d.md  (depth=1), so
       MkDocs needs  ../docs/en/isa/TADD.md  (only 1 level up).

       The hand-written source sits at depth
         src_depth = len(Path("docs/mkdocs/src") / virtual_path).parent.parts
                   = len(("docs","mkdocs","src","manual")) = 4
       and the virtual path sits at depth
         virt_depth = len(Path(virtual_path).parent.parts)
                    = len(("manual",)) = 1
       so each "../" in the original link corresponds to climbing one level
       in the repo tree.  After stripping the src prefix the correct number
       of "../" is virt_depth.

    Args:
        text:         Markdown source text.
        virtual_path: Virtual path of the file (relative to docs_dir), e.g.
                      "manual/appendix-d-instruction-family-matrix.md".
    """
    # Depth of virtual page's parent directory.
    virt_depth = len(Path(virtual_path).parent.parts)  # e.g. 1 for "manual/foo.md"

    # Depth of the source file inside docs/mkdocs/src/.
    src_depth = len((Path("docs") / "mkdocs" / "src" / virtual_path).parent.parts)

    # --- Pass 1: root-absolute links /foo/bar  ->  (../)*virt_depth foo/bar ---
    prefix_abs = "../" * virt_depth if virt_depth else ""

    def replace_abs(m: re.Match) -> str:
        return f"]({prefix_abs}{m.group(1)})"

    text = ABS_LINK_RE.sub(replace_abs, text)

    # --- Pass 2: relative links with wrong ../ depth ---
    # The author wrote the link relative to the *repo* source file location
    # (src_depth levels deep).  We need it relative to the virtual page
    # (virt_depth levels deep).  We only touch links whose leading "../"
    # count equals src_depth (exactly what the author would write to reach
    # the repo root from the source file).
    if src_depth != virt_depth:
        new_ups = "../" * virt_depth if virt_depth else ""

        def replace_rel(m: re.Match) -> str:
            ups, rest = m.group(1), m.group(2)
            if ups.count("../") == src_depth:
                return f"]({new_ups}{rest})"
            return m.group(0)  # leave unchanged

        text = REL_LINK_RE.sub(replace_rel, text)

    return text


# ---------------------------------------------------------------------------
# Nav order from mkdocs.yml (used for prev/next generation)
# ---------------------------------------------------------------------------

NAV_PAGES_EN = [
    "index_en.md",
    "docs/en/getting-started.md",
    "docs/en/PTO-Virtual-ISA-Manual.md",
    "docs/en/manual/index.md",
    "docs/en/manual/01-overview.md",
    "docs/en/manual/02-machine-model.md",
    "docs/en/manual/03-state-and-types.md",
    "docs/en/manual/04-tiles-and-globaltensor.md",
    "docs/en/manual/05-synchronization.md",
    "docs/en/manual/06-instructions.md",
    "docs/en/manual/07-programming.md",
    "docs/en/manual/08-virtual-isa-and-ir.md",
    "docs/en/manual/09-bytecode-and-toolchain.md",
    "docs/en/manual/10-memory-ordering-and-consistency.md",
    "docs/en/manual/11-backend-profiles-and-conformance.md",
    "docs/en/manual/appendix-a-glossary.md",
    "docs/en/manual/appendix-b-instruction-contract-template.md",
    "docs/en/manual/appendix-c-diagnostics-taxonomy.md",
    "docs/en/manual/appendix-d-instruction-family-matrix.md",
    "docs/en/coding/README.md",
    "docs/en/coding/ProgrammingModel.md",
    "docs/en/coding/Tile.md",
    "docs/en/coding/GlobalTensor.md",
    "docs/en/coding/Scalar.md",
    "docs/en/coding/Event.md",
    "docs/en/coding/tutorial.md",
    "docs/en/coding/tutorials/README.md",
    "docs/en/coding/tutorials/vec-add.md",
    "docs/en/coding/tutorials/row-softmax.md",
    "docs/en/coding/tutorials/gemm.md",
    "docs/en/coding/opt.md",
    "docs/en/coding/debug.md",
    "docs/en/machine/abstract-machine.md",
    "docs/en/machine/README.md",
    "docs/en/isa/README.md",
    "docs/en/isa/conventions.md",
    "docs/en/PTOISA.md",
    "docs/en/isa/TASSIGN.md",
    "docs/en/isa/SETFMATRIX.md",
    "docs/en/isa/SET_IMG2COL_RPT.md",
    "docs/en/isa/SET_IMG2COL_PADDING.md",
    "docs/en/isa/TADD.md",
    "docs/en/isa/TABS.md",
    "docs/en/isa/TAND.md",
    "docs/en/isa/TOR.md",
    "docs/en/isa/TSUB.md",
    "docs/en/isa/TMUL.md",
    "docs/en/isa/TMADD.md",
    "docs/en/isa/TMIN.md",
    "docs/en/isa/TMAX.md",
    "docs/en/isa/TCMP.md",
    "docs/en/isa/TDIV.md",
    "docs/en/isa/TSHL.md",
    "docs/en/isa/TSHR.md",
    "docs/en/isa/TXOR.md",
    "docs/en/isa/TLOG.md",
    "docs/en/isa/TRECIP.md",
    "docs/en/isa/TPRELU.md",
    "docs/en/isa/TMULA.md",
    "docs/en/isa/TCVT.md",
    "docs/en/isa/TSEL.md",
    "docs/en/isa/TRSQRT.md",
    "docs/en/isa/TSQRT.md",
    "docs/en/isa/TEXP.md",
    "docs/en/isa/TNOT.md",
    "docs/en/isa/TRELU.md",
    "docs/en/isa/TNEG.md",
    "docs/en/isa/TREM.md",
    "docs/en/isa/TFMOD.md",
    "docs/en/isa/TEXPANDS.md",
    "docs/en/isa/TCMPS.md",
    "docs/en/isa/TSELS.md",
    "docs/en/isa/TMINS.md",
    "docs/en/isa/TADDS.md",
    "docs/en/isa/TSUBS.md",
    "docs/en/isa/TDIVS.md",
    "docs/en/isa/TMULS.md",
    "docs/en/isa/TFMODS.md",
    "docs/en/isa/TREMS.md",
    "docs/en/isa/TMAXS.md",
    "docs/en/isa/TANDS.md",
    "docs/en/isa/TORS.md",
    "docs/en/isa/TSHLS.md",
    "docs/en/isa/TSHRS.md",
    "docs/en/isa/TXORS.md",
    "docs/en/isa/TLRELU.md",
    "docs/en/isa/TROWSUM.md",
    "docs/en/isa/TROWPROD.md",
    "docs/en/isa/TCOLSUM.md",
    "docs/en/isa/TCOLPROD.md",
    "docs/en/isa/TCOLMAX.md",
    "docs/en/isa/TROWMAX.md",
    "docs/en/isa/TROWMIN.md",
    "docs/en/isa/TCOLMIN.md",
    "docs/en/isa/TROWEXPAND.md",
    "docs/en/isa/TROWEXPANDDIV.md",
    "docs/en/isa/TROWEXPANDMUL.md",
    "docs/en/isa/TROWEXPANDSUB.md",
    "docs/en/isa/TROWEXPANDADD.md",
    "docs/en/isa/TROWEXPANDMAX.md",
    "docs/en/isa/TROWEXPANDMIN.md",
    "docs/en/isa/TROWEXPANDEXPDIF.md",
    "docs/en/isa/TCOLEXPAND.md",
    "docs/en/isa/TCOLEXPANDDIV.md",
    "docs/en/isa/TCOLEXPANDMUL.md",
    "docs/en/isa/TCOLEXPANDADD.md",
    "docs/en/isa/TCOLEXPANDMAX.md",
    "docs/en/isa/TCOLEXPANDMIN.md",
    "docs/en/isa/TCOLEXPANDSUB.md",
    "docs/en/isa/TCOLEXPANDEXPDIF.md",
    "docs/en/isa/TLOAD.md",
    "docs/en/isa/TPREFETCH.md",
    "docs/en/isa/TSTORE.md",
    "docs/en/isa/TSTORE_FP.md",
    "docs/en/isa/MGATHER.md",
    "docs/en/isa/MSCATTER.md",
    "docs/en/isa/TMATMUL.md",
    "docs/en/isa/TMATMUL_ACC.md",
    "docs/en/isa/TMATMUL_BIAS.md",
    "docs/en/isa/TMATMUL_MX.md",
    "docs/en/isa/TGEMV.md",
    "docs/en/isa/TGEMV_ACC.md",
    "docs/en/isa/TGEMV_BIAS.md",
    "docs/en/isa/TGEMV_MX.md",
    "docs/en/isa/TMOV.md",
    "docs/en/isa/TMOV_FP.md",
    "docs/en/isa/TEXTRACT.md",
    "docs/en/isa/TEXTRACT_FP.md",
    "docs/en/isa/TINSERT.md",
    "docs/en/isa/TINSERT_FP.md",
    "docs/en/isa/TFILLPAD.md",
    "docs/en/isa/TFILLPAD_INPLACE.md",
    "docs/en/isa/TFILLPAD_EXPAND.md",
    "docs/en/isa/TRESHAPE.md",
    "docs/en/isa/TTRANS.md",
    "docs/en/isa/TIMG2COL.md",
    "docs/en/isa/TGATHER.md",
    "docs/en/isa/TGATHERB.md",
    "docs/en/isa/TSCATTER.md",
    "docs/en/isa/TCI.md",
    "docs/en/isa/TTRI.md",
    "docs/en/isa/TPARTADD.md",
    "docs/en/isa/TPARTMUL.md",
    "docs/en/isa/TPARTMAX.md",
    "docs/en/isa/TPARTMIN.md",
    "docs/en/isa/TSORT32.md",
    "docs/en/isa/TMRGSORT.md",
    "docs/en/isa/TQUANT.md",
    "docs/en/isa/TPRINT.md",
    "docs/en/isa/comm/README.md",
    "docs/en/isa/comm/TPUT.md",
    "docs/en/isa/comm/TGET.md",
    "docs/en/isa/comm/TPUT_ASYNC.md",
    "docs/en/isa/comm/TPUT_ASYNC_NOTIFY.md",
    "docs/en/isa/comm/TGET_ASYNC.md",
    "docs/en/isa/comm/TNOTIFY.md",
    "docs/en/isa/comm/TWAIT.md",
    "docs/en/isa/comm/TTEST.md",
    "docs/en/isa/comm/TGATHER.md",
    "docs/en/isa/comm/TSCATTER.md",
    "docs/en/isa/comm/TREDUCE.md",
    "docs/en/isa/comm/TBROADCAST.md",
    "docs/en/reference/pto-intrinsics-header.md",
    "docs/en/isa-reference.md",
    # Examples & Kernels
    "kernels/README_en.md",
    "kernels/manual/a2a3/gemm_performance/README_en.md",
    "kernels/manual/common/flash_atten/README_en.md",
    "demos/baseline/add/README_en.md",
    "demos/baseline/gemm_basic/README_en.md",
    "tests/README_en.md",
    "tests/script/README_en.md",
    # Documentation
    "docs/en/README.md",
    "docs/en/website.md",
    # Full index
    "all-pages.md",
]


def _md_to_url(md_path: str) -> str:
    """Convert a virtual .md path to the MkDocs site URL path.

    MkDocs converts:
      - ``foo/index.md``  -> ``/foo/``
      - ``foo/README.md`` -> ``/foo/``   (README treated as directory index)
      - ``index.md``      -> ``/``
      - ``README.md``     -> ``/``
      - ``foo/bar.md``    -> ``/foo/bar/``
    """
    p = Path(md_path)
    if p.name in ("index.md", "README.md"):
        parent = p.parent.as_posix().lstrip("./")
        url = "/" + parent + "/" if parent else "/"
    else:
        url = "/" + p.with_suffix("").as_posix().lstrip("./") + "/"
    # normalise double-slash at root
    if url == "//":
        url = "/"
    return url


def _en_url_to_zh_url(en_url: str) -> str | None:
    """Best-effort mapping: English URL -> Chinese URL.

    Returns None if we cannot determine the zh counterpart.
    """
    # English homepage: /index_en/ -> / (Chinese homepage is the default).
    if en_url == "/index_en/":
        return "/"
    # Generated full index: /all-pages/ -> /all-pages_zh/ (still uses _zh suffix).
    if en_url == "/all-pages/":
        return "/all-pages_zh/"
    # English content lives under /docs/en/, Chinese under /docs/zh/.
    if "/docs/en/" in en_url:
        return en_url.replace("/docs/en/", "/docs/zh/")
    # Outside docs/: English files carry the _en suffix, Chinese are the default.
    if en_url.endswith("/README_en/"):
        return en_url[: -len("README_en/")]
    if en_url.endswith("_en/"):
        return en_url[: -len("_en/")] + "/"
    return en_url


def _generate_lang_map(nav_pages: list[str]) -> dict:
    """Build a mapping dict for use by the language switcher JS.

    Structure::

        {
          "en_to_zh": { "/manual/01-overview/": "/manual/01-overview_zh/", ... },
          "zh_to_en": { "/manual/01-overview_zh/": "/manual/01-overview/", ... },
          "nav": [
            { "en": "/manual/01-overview/", "zh": "/manual/01-overview_zh/",
              "prev_en": "/manual/", "prev_zh": "/manual/index_zh/",
              "next_en": "/manual/02-machine-model/",
              "next_zh": "/manual/02-machine-model_zh/" },
            ...
          ]
        }
    """
    en_urls = [_md_to_url(p) for p in nav_pages]
    en_to_zh: dict[str, str] = {}
    zh_to_en: dict[str, str] = {}

    for en in en_urls:
        zh = _en_url_to_zh_url(en)
        if zh:
            en_to_zh[en] = zh
            zh_to_en[zh] = en

    nav_entries = []
    for i, en in enumerate(en_urls):
        zh = en_to_zh.get(en)
        prev_en = en_urls[i - 1] if i > 0 else None
        next_en = en_urls[i + 1] if i < len(en_urls) - 1 else None
        entry = {
            "en": en,
            "zh": zh,
            "prev_en": prev_en,
            "prev_zh": en_to_zh.get(prev_en) if prev_en else None,
            "next_en": next_en,
            "next_zh": en_to_zh.get(next_en) if next_en else None,
        }
        nav_entries.append(entry)

    return {"en_to_zh": en_to_zh, "zh_to_en": zh_to_en, "nav": nav_entries}


# ---------------------------------------------------------------------------
# Helpers used by main()
# ---------------------------------------------------------------------------


def _extract_first_heading(md_path: Path) -> str:
    """Return the text of the first Markdown heading in *md_path*, or the stem."""
    try:
        text = md_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return md_path.stem
    for line in text.splitlines():
        if line.startswith("#"):
            return line.lstrip("#").strip()
    return md_path.stem


@dataclass
class IsaReferenceIndexConfig:
    """Configuration for generating an ISA reference index page."""

    out_path: str
    isa_pages: list[tuple[str, str]]
    heading: str
    preamble: str
    section_heading: str
    empty_msg: str


def _write_isa_reference_index(config: IsaReferenceIndexConfig) -> None:
    """Write a generated ISA reference index page to *config.out_path*."""
    with mkdocs_gen_files.open(config.out_path, "w") as f:
        f.write(f"{config.heading}\n\n")
        f.write(config.preamble)
        if not config.isa_pages:
            f.write(config.empty_msg)
        else:
            f.write(f"{config.section_heading}\n\n")
            for instr, _ in config.isa_pages:
                link = f"isa/{instr}.md"
                display = instr.split("/")[-1]
                f.write(f"- [{display}]({link})\n")
            f.write("\n")


def _format_section_entry(rel: str, top: str) -> str:
    """Return a markdown list entry for a single page in a section."""
    label = rel if top == "(root)" else rel[len(top) + 1 :]
    return f"- [{label}]({rel})\n"


def _write_sections(f, sections: dict[str, list[str]]) -> None:
    """Write all section headings and page entries to an open file handle."""
    for top in sorted(sections.keys()):
        f.write(f"## {top}\n\n")
        for rel in sections[top]:
            f.write(_format_section_entry(rel, top))
        f.write("\n")


def _write_all_pages_index(
    out_path: str, sections: dict[str, list[str]], heading: str, preamble: str, empty_msg: str
) -> None:
    """Write a generated all-pages index to *out_path*."""
    with mkdocs_gen_files.open(out_path, "w") as f:
        f.write(f"{heading}\n\n")
        f.write(preamble)
        if not sections:
            f.write(empty_msg)
        else:
            _write_sections(f, sections)


_HOMEPAGE_ZH = [
    ("手册入口页面", "docs/zh/PTO-Virtual-ISA-Manual.md"),
    ("手册前言和阅读顺序", "docs/zh/manual/index.md"),
    ("指令参考（每条指令一页）", "docs/zh/isa/README.md"),
    ("编程模型（Tiles/GlobalTensor/Events）", "docs/zh/coding/ProgrammingModel.md"),
    ("抽象机器模型", "docs/zh/machine/abstract-machine.md"),
    ("虚拟 ISA / AS 章节", "docs/zh/manual/08-virtual-isa-and-ir.md"),
    ("字节码 / 工具链章节", "docs/zh/manual/09-bytecode-and-toolchain.md"),
    ("内存排序 / 一致性章节", "docs/zh/manual/10-memory-ordering-and-consistency.md"),
    ("后端配置 / 一致性章节", "docs/zh/manual/11-backend-profiles-and-conformance.md"),
]

_HOMEPAGE_EN = [
    ("Manual entry page", "docs/en/PTO-Virtual-ISA-Manual.md"),
    ("Manual preface and reading order", "docs/en/manual/index.md"),
    ("Instruction reference (one page per instruction)", "docs/en/isa/README.md"),
    ("Programming model (Tiles/GlobalTensor/Events)", "docs/en/coding/ProgrammingModel.md"),
    ("Abstract machine model", "docs/en/machine/abstract-machine.md"),
    ("Virtual ISA / AS chapter", "docs/en/manual/08-virtual-isa-and-ir.md"),
    ("Bytecode / toolchain chapter", "docs/en/manual/09-bytecode-and-toolchain.md"),
    ("Memory ordering / consistency chapter", "docs/en/manual/10-memory-ordering-and-consistency.md"),
    ("Backend profiles / conformance chapter", "docs/en/manual/11-backend-profiles-and-conformance.md"),
]


def _write_homepage() -> None:
    """Write the generated zh/en homepage landing pages.

    The homepages used to be hand-written under docs/mkdocs/src/, but their
    site-relative links (docs/zh/..., docs/en/...) do not resolve when the
    link checker scans the repo source tree (the mirrored docs/en|zh/ tree only
    exists at build time).  Generating them here keeps the built site identical
    while leaving nothing in the source tree for the checker to flag.
    """
    zh = [
        "# PTO 虚拟 ISA 架构手册",
        "",
        "本站点是 **PTO 虚拟 ISA 架构手册**，采用 PTX/Tile-IR 风格组织：简洁的契约、稳定的术语和明确的架构边界。",
        "",
        "## 从这里开始",
        "",
    ]
    for label, link in _HOMEPAGE_ZH:
        zh.append(f"- [{label}]({link})")
    zh += [
        "",
        "## 仓库 Markdown 浏览",
        "",
        "如果你想浏览 *所有内容*，请使用：",
        "",
        "- [完整索引](all-pages_zh.md)",
        "",
    ]
    with mkdocs_gen_files.open("index.md", "w") as f:
        f.write("\n".join(zh))

    en = [
        "# PTO Virtual ISA Architectural Manual",
        "",
        "This site is the **PTO Virtual ISA Architectural Manual**, organized in a PTX/Tile-IR-inspired style: concise contracts, stable terminology, and explicit architecture boundaries.",
        "",
        "## Start here",
        "",
    ]
    for label, link in _HOMEPAGE_EN:
        en.append(f"- [{label}]({link})")
    en += [
        "",
        "## Repository markdown browsing",
        "",
        "If you want to browse *everything*, use:",
        "",
        "- [Full index](all-pages.md)",
        "",
    ]
    with mkdocs_gen_files.open("index_en.md", "w") as f:
        f.write("\n".join(en))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

# Matches a markdown link target: group1 "](", group2 the target, group3 ")".
_MD_LINK_TARGET_RE = re.compile(r"(\]\()([^)]+)(\))")


def _rewrite_root_readme_links(text: str, rel: str) -> str:
    """Rewrite links that resolve to the repo-root ``README.md`` so they point
    at the site homepage (``index.md``).

    The repo-root README is not a site page -- it collides with the curated
    homepage ``index.md`` and is skipped (see ``_should_skip``).  Repo docs that
    link to it (e.g. "Project Overview" -> ``../../README.md``) would otherwise
    dangle on the site.  This runs at *build time* on the mirrored copy only, so
    the repo source keeps its repo-relative link and plain repo browsing (where
    the root README does exist) still works.
    """
    src_dir = posixpath.dirname(rel)
    depth = len([p for p in src_dir.split("/") if p])
    home = ("../" * depth) + "index.md" if depth else "index.md"

    def repl(m: "re.Match[str]") -> str:
        target = m.group(2)
        url = target.split("#", 1)[0]
        anchor = target[len(url) :]
        if not url or url.startswith(("http://", "https://", "mailto:")):
            return m.group(0)
        if url.startswith("/"):
            resolved = url.lstrip("/")
        elif src_dir:
            resolved = posixpath.normpath(posixpath.join(src_dir, url))
        else:
            resolved = posixpath.normpath(url)
        if resolved == "README.md":
            return f"{m.group(1)}{home}{anchor}{m.group(3)}"
        return m.group(0)

    return _MD_LINK_TARGET_RE.sub(repl, text)


def main() -> None:
    copied_md: list[str] = []

    _write_homepage()

    mkdocs_src = REPO_ROOT / "docs" / "mkdocs" / "src"

    # Step 1: Process any hand-written files still under docs/mkdocs/src/.
    # The homepage (index.md / index_en.md) used to live here but is now
    # generated by _write_homepage() so its site-relative links are not
    # flagged by the repo link checker.
    #
    # IMPORTANT: We must NOT recurse into docs/mkdocs/src/docs/mkdocs/src/
    # (stale nested copies from previous builds). We skip any path that,
    # relative to mkdocs_src, starts with "docs/mkdocs/" to avoid that.
    for src in mkdocs_src.rglob("*.md"):
        virtual_path = src.relative_to(mkdocs_src).as_posix()  # e.g. manual/01-overview.md
        # Skip stale nested docs/mkdocs/src/ directories that may exist on disk
        # from previous builds (mkdocs_gen_files writes to a temp dir, but the
        # docs_dir itself may have leftover files if docs_dir == src/).
        if virtual_path.startswith("docs/mkdocs/"):
            continue
        text = src.read_text(encoding="utf-8-sig", errors="replace")
        # Strip any stale "Generated from" header left by a previous build.
        text = _strip_generated_header(text)
        text = _rewrite_rel_imgs_for_build(text, virtual_path)
        text = _rewrite_links_for_build(text, virtual_path)
        with mkdocs_gen_files.open(virtual_path, "w") as f:
            # Do not add a generated header for hand-written files under
            # docs/mkdocs/src/manual/ or the root index pages — those are
            # source files, not build artefacts, and the comment would
            # pollute the originals.
            if not virtual_path.startswith("manual/") and virtual_path not in ("index.md", "index_en.md"):
                f.write(f"<!-- Generated from `docs/mkdocs/src/{virtual_path}` -->\n\n")
            f.write(text)
        copied_md.append(virtual_path)

    # Step 2: Mirror all other repo markdown files preserving their paths.
    for src in REPO_ROOT.rglob("*.md"):
        rel = src.relative_to(REPO_ROOT).as_posix()
        if _should_skip(rel):
            continue
        # Use utf-8-sig to automatically remove BOM if present
        text = src.read_text(encoding="utf-8-sig", errors="replace")
        # Rewrite relative <img src="..."> paths for all mirrored files.
        text = _rewrite_rel_imgs_for_build(text, rel)
        # Rewrite mkdocs/src/... links to root-absolute /... links, then
        # let _rewrite_links_for_build convert them to correct relative paths.
        if MKDOCS_SRC_LINK_RE.search(text):
            text = MKDOCS_SRC_LINK_RE.sub(r"](/\1)", text)
            text = _rewrite_links_for_build(text, rel)
        # Redirect links to the repo-root README (skipped from the site) to the
        # homepage, so they resolve on the site without touching repo source.
        text = _rewrite_root_readme_links(text, rel)
        with mkdocs_gen_files.open(rel, "w") as f:
            f.write(f"<!-- Generated from `{rel}` -->\n\n")
            f.write(text)
        copied_md.append(rel)

    # Generate per-instruction reference indexes for the en/zh ISA directories.
    isa_pages_en: list[tuple[str, str]] = []
    isa_pages_zh: list[tuple[str, str]] = []

    for lang, out in (("en", isa_pages_en), ("zh", isa_pages_zh)):
        isa_dir = REPO_ROOT / "docs" / lang / "isa"
        if not isa_dir.exists():
            continue
        for p in sorted(isa_dir.glob("*.md")):
            if p.name in ("README.md", "conventions.md"):
                continue
            out.append((p.stem, _extract_first_heading(p)))
        # Also include comm sub-directory instructions
        comm_dir = isa_dir / "comm"
        if comm_dir.exists():
            for p in sorted(comm_dir.glob("*.md")):
                if p.name == "README.md":
                    continue
                out.append(("comm/" + p.stem, _extract_first_heading(p)))

    _write_isa_reference_index(
        IsaReferenceIndexConfig(
            out_path="docs/en/isa-reference.md",
            isa_pages=isa_pages_en,
            heading="# Instruction Reference Pages",
            preamble=(
                "This page is generated at build time.\n\n"
                "- Instruction index: `docs/en/isa/README.md`\n"
                "- ISA conventions: `docs/en/isa/conventions.md`\n\n"
            ),
            section_heading="## All instructions",
            empty_msg="No English instruction pages were found under `docs/en/isa/`.\n",
        )
    )

    _write_isa_reference_index(
        IsaReferenceIndexConfig(
            out_path="docs/zh/isa-reference.md",
            isa_pages=isa_pages_zh,
            heading="# 指令参考页面（全量）",
            preamble=(
                "本页在构建站点时自动生成。\n\n"
                "- 指令索引：`docs/zh/isa/README.md`\n"
                "- ISA 通用约定：`docs/zh/isa/conventions.md`\n\n"
            ),
            section_heading="## 全部指令",
            empty_msg="未在 `docs/zh/isa/` 下发现中文指令页面。\n",
        )
    )

    # Generate a simple index page that links to all mirrored markdown.
    all_md = sorted(set(copied_md))
    all_md_set = set(all_md)
    sections: dict[str, list[str]] = {}
    sections_zh: dict[str, list[str]] = {}

    for rel in all_md:
        top = rel.split("/", 1)[0] if "/" in rel else "(root)"
        sections.setdefault(top, []).append(rel)
        is_zh = "/zh/" in rel or rel == "index.md"
        if (
            not is_zh
            and not rel.startswith("docs/")
            and rel.endswith(".md")
            and not rel.endswith("_en.md")
            and rel[: -len(".md")] + "_en.md" in all_md_set
        ):
            is_zh = True
        if is_zh:
            sections_zh.setdefault(top, []).append(rel)

    _write_all_pages_index(
        out_path="all-pages.md",
        sections=sections,
        heading="# All Markdown Pages",
        preamble="This page is generated at build time and lists markdown files mirrored into the site.\n\n",
        empty_msg="",
    )

    _write_all_pages_index(
        out_path="all-pages_zh.md",
        sections=sections_zh,
        heading="# 所有 Markdown 页面",
        preamble="本页面在构建时自动生成，列出了站点中镜像的所有中文 markdown 文件。\n\n",
        empty_msg="未找到中文页面。\n",
    )

    # Generate lang-map.json for zero-latency language switching.
    lang_map = _generate_lang_map(NAV_PAGES_EN)
    with mkdocs_gen_files.open("lang-map.json", "w") as f:
        json.dump(lang_map, f, ensure_ascii=False, separators=(",", ":"))

    # Mirror commonly referenced doc assets (images) so docs render cleanly.
    for src in REPO_ROOT.rglob("*"):
        if not src.is_file():
            continue
        if src.suffix.lower() not in ASSET_EXTS:
            continue
        rel = src.relative_to(REPO_ROOT).as_posix()
        if _should_skip(rel):
            continue
        with mkdocs_gen_files.open(rel, "wb") as f:
            f.write(src.read_bytes())


main()
