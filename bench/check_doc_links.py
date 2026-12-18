#!/usr/bin/env python
"""Fail when a doc points at a file or line that is not there any more.

Two kinds of pointer rot, both of which happened here:

**Markdown links between docs.** On 2026-08-16 `docs/sol_engine_reference.md`
was renamed to `docs/attention/sol_upstream.md`. `CLAUDE.md:41` went stale instantly, and
it went stale inside an hour of a wholesale CLAUDE.md rewrite whose entire
purpose was removing stale references. Nothing said so. A peer session noticed
by eye.

**Code citations of the form `path:line`.** There were 19 of these across
`docs/` when this check was written. All 19 were accurate that day, which is the
only reason this check is preventive rather than a cleanup: `vendor/` had not
changed since the commit `docs/archive/morton.md` pins its line numbers at. The next
edit to any cited file silently invalidates them, and the failure is invisible
-- a reader follows `sol_attn_route.cu:18` to whatever line 18 says today and
believes it.

**Symbol references of the form `path::Symbol`.** Added hours after the first
two, when a peer session found six of them invisible here.

Five were `nodes.py::LoadImage.INPUT_TYPES`, written that same day: `LoadImage`
exists only in ComfyUI's 2595-line `nodes.py`, ours is 194 lines and has no such
class, so it is exactly the ambiguity `ambiguous_roots` was written for, in the
repo whose named trap is "`import nodes` resolves to ours", by someone who had
just read that trap.

**The sixth was nobody's mistake that day, and it is the better advertisement.**
`docs/core/h3_geometry_and_nodes.md` cited a diffusers path with no root prefix,
resolving nowhere. It was introduced in `6375763` on **2026-08-06** and had been
dead for ten days, in a doc that had been read and edited repeatedly since. So
one pass caught new work and a stale committed defect together -- and only the
new work had a second reader watching for it. That is the case for a mechanical
check over careful reading: careful reading was happening, and it had not found
this in ten days.

**The gap was invisible from a green run, which is the lesson.** The grammar
was `path:line`; a `::symbol` reference has no line number, so it was not a
citation as far as this file was concerned, and the whole-repo run said 34
citations and green. `docs/image/h3_image_editing.md` contributed zero while
containing two ambiguous references. **"Not covered" and "correctly absent"
look identical from the outside** unless the check reports what it examined,
which is why `parses_the_corpus` prints its counts rather than just passing.

Claims, i.e. what breaks if a case is deleted:

- `parses_the_corpus`  -- a run that finds no files, or files but no references
                          of either grammar, FAILS. This check must not go green
                          by looking at nothing. CLAUDE.md's rule: a check whose
                          input already satisfies the expected outcome cannot
                          fail.
- `doc_links_resolve`  -- every relative markdown link to a repo file exists.
                          This is the rename case above.
- `citations_resolve`  -- every `path:line` citation and every `path::symbol`
                          reference resolves to a real file.
- `citations_in_range` -- the cited line or range is inside that file.
- `symbols_exist`      -- the symbol named after `::` appears in the file named
                          before it. Only the leading dotted component is
                          checked: `LoadImage.INPUT_TYPES` verifies `LoadImage`,
                          because `INPUT_TYPES` may be inherited rather than
                          written there, and a case that fails on correct input
                          is worse than no case.
- `no_bare_basenames`  -- a citation with no directory part that does not sit
                          at the repo root is refused. `sol_layout.cuh:81` is
                          not a path; it is a hint that happens to be unique
                          today. Cite `coderef/<repo>/path/to/sol_layout.cuh`.
- `no_venv_citations`  -- a link, citation or symbol reference into a venv's
                          installed packages FAILS, even when it resolves. That
                          path moves with every venv rebuild and Python
                          version: the t2va trace's citations into ComfyUI's
                          venv broke when it was recreated on 2026-09-11, and
                          were repointed at the tagged source in `606c984`.
                          Cite the source at a tag, a `coderef/` checkout.
- `declared_absent_still_absent` -- WARNS when a declared-absent path comes
                          back. Same reasoning as `check_retraction_consumers`'s
                          `stale_allowlist`: it means someone restored
                          something, and failing would punish the restore.

## Where the data lives

`docs/ops/checks/doc_link_absent.md`, in a fenced ```doc-link-absent block (split from
`docs/ops/checks.md` on 2026-11-25 so the router stays under the 45 KB cap) -- with the index of
checks it belongs to, so the enumeration cannot drift from the check that reads
it. Same pattern as the `retraction-consumers` block in `docs/ops/evidence.md`, and
the same reason: nothing gets a second copy.

Entries are paths that are cited on purpose and cannot resolve, the deleted
Triton pack being the whole of it today.

## What it does not defend

**It cannot tell whether a cited line still says what the citation claims.**
`morton_perm` moving from line 150 to line 90 while something else lands on 150
passes every case here. Only a human reading both settles that, which is why
`docs/archive/morton.md` pins a commit as well.

**It sweeps only backticked `path:line` and `path::symbol`, not every path
mentioned in prose.** A bare `nodes.py` in a sentence is legitimate English and
flagging it would be a false red, which CLAUDE.md rates worse than no check at
all. The cost of that choice is real: an ambiguous path written without either
marker is still invisible here.

**Ordering hazard for whoever edits this.** The symbol pass appends into the
same `bare` / `unresolved` / `ambiguous` lists the citation pass uses, so it
MUST run before the reporting section. It did not, on first writing: symbol
refs were classified into lists that had already been printed, and the check
reported green over a path that resolves nowhere. It said `symbols_exist ok`
while `citations_resolve` had already been decided without them.

**It does not scan `CHANGELOG.md`, `changelog.d/` entry files, `bench/results/`,
or `docs/archive/`, deliberately.** Changelogs, historical experiment records,
and read-only archives record what was true when they were written (`CHANGELOG.md:455`
correctly names `docs/sol_engine_reference.md` as the file 0.18.0 added), and
demanding they be rewritten would falsify history rather than maintain live docs.

**It resolves against the filesystem, not against git.** `workflows/image/` was
untracked but present when this was written, and a `git ls-files` corpus would
have reported every citation into it as missing -- a red on correct, brand-new
work.

**Paths under `coderef/`, `data/`, `bench/results/`, and absent `app/` checkouts are advisory.**
`coderef/` holds gitignored symlinks to sister checkouts, `data/` and `bench/results/`
hold local untracked experiment data/records, and `app/` is optional (`app/` is advisory
only when `app/` is absent on disk). A machine that has not cloned diffusers or `app/`,
or does not keep local experiment records in git, is not broken, so an unresolvable
pointer into those trees is advisory and does not fail.

Takes paths on the command line; with none under `.git`, `iter_corpus()`
enumerates every non-gitignored `.md` via `git ls-files --cached --others
--exclude-standard -- '*.md'` (falling back to `REPO.rglob("*.md")` in
`.git`-less copies such as `bench/break_checks.py`) rather than globbing a
fixed directory list. A link checker that can only see the directories its
author anticipated has the same hole that let `workflows/image/` go ungoverned
by two prompt checks until 2026-08-16.

Needs no ComfyUI, no CUDA, no model. Runs in well under a second.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMFY = REPO.parents[1]
LEDGER = REPO / "docs" / "ops" / "checks" / "doc_link_absent.md"

SKIP_DIRS = {".git", ".venv", ".agents", ".claude", "app", "contact_sheets", "internal", "__pycache__", "coderef", "vendor", "archive"}  # .claude: harness worktrees live there

# A changelog is a historical record; see the docstring.
SKIP_FILES = {"CHANGELOG.md"}
# The changelog's entries, one file each since 2026-10-05, for the same reason
# as the changelog itself; the folder's README is a live doc and is scanned.
CHANGELOG_FRAGMENTS = "changelog.d"

# An index generated by `bench/build_index.py` quotes each file's own words
# verbatim. A docstring is written from inside its directory, where a bare
# sibling name is a correct pointer, so the quote trips `no_bare_basenames` on
# text nobody wrote here (2026-10-05, the first build). The indexes' own links
# are built from `git ls-files`, and `build_index.py --check` is what says
# they are current and link nothing untracked. Pure-generated files open with
# `GENERATED_MARKER` in their first lines; hybrid files (e.g. root `README.md`)
# fence their generated section between `EMBEDDED_INDEX_BEGIN` and
# `EMBEDDED_INDEX_END` so the hand-written prose is still checked.
GENERATED_MARKER = "Generated by `bench/build_index.py`"
GENERATED_HEAD_LINES = 5
EMBEDDED_INDEX_BEGIN = "<!-- BEGIN:generated-index -->"
EMBEDDED_INDEX_END = "<!-- END:generated-index -->"

# `path.ext:12` or `path.ext:12-34`, inside backticks. The extension must
# carry at least one ASCII letter so IPv4 literals (`127.0.0.1:8188`) never match.
CITATION = re.compile(
    r"`([A-Za-z0-9_./-]+\.(?=[0-9]*[A-Za-z])[A-Za-z0-9]{1,5}):(\d+)(?:-(\d+))?`"
)
# `path.ext::Symbol` or `path.ext::Class.method`. Added 2026-08-16 after a peer
# session found six of these invisible to the check: five were
# `nodes.py::LoadImage.INPUT_TYPES`, which is the SAME ambiguity
# `ambiguous_roots` exists for -- LoadImage lives only in ComfyUI's 2595-line
# nodes.py, ours is 194 lines and has no such class -- written by someone who
# had just read the trap, in the repo whose named trap it is.
#
# Only the `::` form is swept, not every backticked path. A bare `nodes.py`
# mention in prose is legitimate and flagging it would be a false red, which
# CLAUDE.md rates worse than no check. `::` is an explicit citation intent.
SYMBOL_REF = re.compile(
    r"`([A-Za-z0-9_./-]+\.(?=[0-9]*[A-Za-z])[A-Za-z0-9]{1,5})::([A-Za-z0-9_.]+)`"
)
# [text](target) where target is a relative path, not a URL or an anchor.
DOC_LINK = re.compile(r"\[[^\]]*\]\((?!https?:|mailto:|#)([^)#]+)(?:#[^)]*)?\)")
# A path into a venv's installed packages (`.venv/`, `.venv314/`,
# `site-packages/`). It moves with every rebuild and Python version, so it is
# refused even when it resolves today.
VENV_PART = re.compile(r"(?:^|/)\.venv[^/]*/|site-packages/")


def iter_corpus(argv):
    """The files to scan: CLI paths, else every non-gitignored .md in the repo."""
    if argv:
        for arg in argv:
            path = Path(arg)
            if not path.is_absolute():
                path = REPO / path
            yield path.resolve()
        return
    if (REPO / ".git").exists():
        done = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.md"],
            cwd=str(REPO), capture_output=True, text=True, check=True,
        )
        candidates = [REPO / ln for ln in sorted(set(done.stdout.splitlines())) if ln]
    else:
        candidates = sorted(REPO.rglob("*.md"))
    for path in candidates:
        if not path.is_file():
            continue
        rel = path.relative_to(REPO)
        if SKIP_DIRS & set(rel.parts) or rel.name in SKIP_FILES:
            continue
        if rel.parts[0] == ".gemini" and rel.parts[1:2] != ("skills",):
            continue
        if rel.parts[0] == "data" and rel.parts != ("data", "AGENTS.md"):
            continue
        if rel.parts[0] == CHANGELOG_FRAGMENTS and rel.name != "README.md":
            continue
        if rel.parts[:2] in (("bench", "results"), ("docs", "archive")):
            continue
        with path.open(encoding="utf-8", errors="replace") as fh:
            head = [fh.readline() for _ in range(GENERATED_HEAD_LINES)]
        if any(GENERATED_MARKER in line for line in head):
            continue
        yield path


def parse_ledger(text):
    """Pull the fenced doc-link-absent block into {path: why}."""
    m = re.search(r"```doc-link-absent\n(.*?)```", text, re.S)
    if not m:
        raise SystemExit(
            "FAIL parses_the_corpus: no ```doc-link-absent block in "
            f"{LEDGER.relative_to(REPO)}. An absent ledger is not an empty "
            "one -- this check cannot know what is deliberately unresolvable."
        )
    absent, cur = {}, None
    for line in m.group(1).splitlines():
        if line.startswith("PATH:"):
            cur = line.split(":", 1)[1].strip()
            absent[cur] = ""
        elif line.startswith("WHY:"):
            if cur is None:
                raise SystemExit("FAIL parses_the_corpus: WHY before PATH")
            absent[cur] = line.split(":", 1)[1].strip()
    for path, why in absent.items():
        if not why:
            raise SystemExit(
                f"FAIL parses_the_corpus: {path!r} is declared absent with no "
                "WHY. An unexplained exemption is how a real break hides."
            )
    return absent


def resolve(cited):
    """Every existing file a citation could mean, most-specific root first.

    `COMFY.parent` is a root so that a citation into ComfyUI's own tree can be
    written `ComfyUI/nodes.py` and mean it. That is not decoration: `nodes.py`
    exists in BOTH roots, and a `nodes.py:2245-2250` citation once carried in
    `CLAUDE.md` -- in the very section warning that `import nodes` resolves to
    ours -- silently resolved
    to our 194-line file instead of ComfyUI's 2595-line one. Found by
    `ambiguous_roots` on this check's first run.
    """
    hits = []
    for root in (REPO, COMFY, COMFY.parent):
        candidate = root / cited
        if candidate.is_file() and candidate not in hits:
            hits.append(candidate)
    # `coderef/...` needs no special case: it is under REPO and the loop above
    # already found it. An explicit second branch here appended every coderef
    # hit twice and made 12 correct citations look ambiguous against
    # themselves -- caught on this check's second run, by the case that exists
    # to catch exactly this shape of duplicate.
    return hits


def _advisory_absent(rel_path: str) -> bool:
    """Return True when a missing target lives in an optional/untracked tree."""
    if rel_path in ("coderef", "data", "bench/results") or rel_path.startswith(
        ("coderef/", "data/", "bench/results/")
    ):
        return True
    if rel_path == "app" or rel_path.startswith("app/"):
        return not (REPO / "app").is_dir()
    if rel_path == "internal" or rel_path.startswith("internal/"):
        return not (REPO / "internal").is_dir()
    return False


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("-")]
    absent = parse_ledger(LEDGER.read_text(encoding="utf-8"))

    files = [p for p in iter_corpus(argv) if p.is_file()]
    if not files:
        print("FAIL parses_the_corpus: no files to scan")
        return 1

    citations, links, symbols = [], [], []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = path.relative_to(REPO) if REPO in path.parents else path
        in_generated_index = False
        for n, line in enumerate(text.splitlines(), 1):
            if EMBEDDED_INDEX_BEGIN in line:
                in_generated_index = True
                continue
            if EMBEDDED_INDEX_END in line:
                in_generated_index = False
                continue
            if in_generated_index:
                continue
            for m in CITATION.finditer(line):
                citations.append((str(rel), n, m.group(1), int(m.group(2)),
                                  int(m.group(3) or m.group(2))))
            for m in SYMBOL_REF.finditer(line):
                symbols.append((str(rel), n, m.group(1), m.group(2)))
            link_line = re.sub(r"``.*?``|`[^`]*`", lambda cm: " " * len(cm.group(0)), line)
            for m in DOC_LINK.finditer(link_line):
                links.append((str(rel), n, m.group(1), path.parent))

    if not citations and not symbols:
        print(f"FAIL parses_the_corpus: {len(files)} file(s) scanned, zero "
              "`path:line` citations and zero `path::symbol` references found. "
              "Either the corpus is wrong or the citation format changed; this "
              "check will not pass on silence.")
        return 1
    print(f"  ok    parses_the_corpus   {len(files)} file(s), "
          f"{len(citations)} citation(s), {len(symbols)} symbol ref(s), "
          f"{len(links)} doc link(s)")

    fails, warns = [], []

    # --- doc_links_resolve -------------------------------------------------
    # THE LEDGER APPLIES HERE TOO, and until 2026-09-01 it did not.
    # `doc-link-absent` says an entry "asserts that someone looked and the
    # target is deliberately gone" -- a property of the TARGET, not of the
    # syntax that reaches it. Honouring it for `path:line` citations and not
    # for markdown links meant a deliberately-removed file could be declared
    # absent only if docs happened to cite it with a line number. Found when
    # the owner removed a gitignored set that two research documents LINK.
    venv_cited = []
    bad_links = []
    for src, n, target, base in links:
        if VENV_PART.search(target):
            venv_cited.append((src, n, target))
            continue
        if (base / target).exists() or (REPO / target).exists():
            continue
        try:
            rel_t = (base / target).resolve().relative_to(REPO).as_posix()
        except (ValueError, OSError):
            rel_t = ""
        if _advisory_absent(rel_t):
            continue
        if rel_t in absent or Path(target).name in absent:
            continue
        bad_links.append((src, n, target))
    for src, n, target in bad_links:
        fails.append(f"  FAIL  doc_links_resolve   {src}:{n} -> {target} does not exist")
    if not bad_links:
        print(f"  ok    doc_links_resolve   all {len(links)} resolve")

    # --- no_bare_basenames / citations_resolve / citations_in_range --------
    bare, unresolved, out_of_range, coderef_missing, absent_returned = [], [], [], [], []
    ambiguous = []
    for src, n, cited, start, end in citations:
        if VENV_PART.search(cited):
            venv_cited.append((src, n, cited))
            continue
        if cited in absent:
            if resolve(cited):
                absent_returned.append((src, n, cited))
            continue
        hits = resolve(cited)
        if "/" not in cited and not hits:
            bare.append((src, n, cited))
            continue
        if not hits:
            if _advisory_absent(cited):
                coderef_missing.append((src, n, cited))
            else:
                unresolved.append((src, n, cited))
            continue
        if len(hits) > 1:
            ambiguous.append((src, n, cited, hits))
            continue
        target = hits[0]
        nlines = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
        if not (1 <= start <= end <= nlines):
            out_of_range.append((src, n, cited, start, end, nlines))

    missing_symbol = []
    for src, n, cited, symbol in symbols:
        if VENV_PART.search(cited):
            venv_cited.append((src, n, cited))
            continue
        if cited in absent:
            continue
        hits = resolve(cited)
        if "/" not in cited and not hits:
            bare.append((src, n, cited))
            continue
        if not hits:
            (coderef_missing if _advisory_absent(cited) else unresolved
             ).append((src, n, cited))
            continue
        if len(hits) > 1:
            ambiguous.append((src, n, cited, hits))
            continue
        body = hits[0].read_text(encoding="utf-8", errors="replace")
        # The leading component is the class or function. Checking every dotted
        # part would fail on `LoadImage.INPUT_TYPES` where INPUT_TYPES is
        # inherited rather than written in that file.
        head = symbol.split(".")[0]
        if not re.search(rf"\b{re.escape(head)}\b", body):
            missing_symbol.append((src, n, cited, symbol, head))

    for src, n, cited, symbol, head in missing_symbol:
        fails.append(
            f"  FAIL  symbols_exist      {src}:{n} -> {cited}::{symbol} but "
            f"{head!r} does not appear in that file")
    if not missing_symbol:
        print(f"  ok    symbols_exist      {len(symbols)} symbol ref(s) found "
              "in the file they name")
    for src, n, cited in bare:
        fails.append(
            f"  FAIL  no_bare_basenames   {src}:{n} cites `{cited}` with no "
            f"directory part and no file of that name at the repo root. Cite a "
            f"path relative to the repo or to ComfyUI, or declare it absent.")
    if not bare:
        print("  ok    no_bare_basenames   every citation is a path")

    for src, n, cited in unresolved:
        fails.append(f"  FAIL  citations_resolve  {src}:{n} -> {cited} does not exist")
    if not unresolved:
        print(f"  ok    citations_resolve  {len(citations)} citation(s) resolve")

    # --- symbol refs: same path cases, plus does the symbol exist ----------

    for src, n, cited, hits in ambiguous:
        where = " and ".join(str(h.relative_to(COMFY.parent)) for h in hits)
        fails.append(
            f"  FAIL  ambiguous_roots    {src}:{n} cites `{cited}`, which "
            f"exists as {where}. Say which: prefix ComfyUI's tree with "
            f"`ComfyUI/`.")
    if not ambiguous:
        print("  ok    ambiguous_roots    no citation resolves in two roots")

    for src, n, cited, start, end, nlines in out_of_range:
        span = f"{start}-{end}" if start != end else str(start)
        fails.append(
            f"  FAIL  citations_in_range {src}:{n} -> {cited}:{span} but that "
            f"file has {nlines} lines")
    if not out_of_range:
        print("  ok    citations_in_range every cited line exists")

    for src, n, cited in venv_cited:
        fails.append(
            f"  FAIL  no_venv_citations  {src}:{n} -> {cited} points into a "
            "venv's installed packages, which move with every rebuild; cite the "
            "source at a tag (a `coderef/` checkout) instead")
    if not venv_cited:
        print("  ok    no_venv_citations  no pointer into a venv")

    for src, n, cited in absent_returned:
        warns.append(
            f"  warn  declared_absent_still_absent  {cited} is declared absent "
            f"in docs/ops/checks/doc_link_absent.md but resolves now ({src}:{n}) -- drop the entry")
    if not absent_returned:
        print(f"  ok    declared_absent_still_absent  {len(absent)} declared, "
              "still absent")

    for src, n, cited in coderef_missing:
        if cited.startswith(("data/", "bench/results/")):
            warns.append(
                f"  warn  advisory_absent    {src}:{n} -> {cited}; local/untracked "
                "path not present. Not a failure -- see this file's docstring")
        else:
            warns.append(
                f"  warn  coderef_absent     {src}:{n} -> {cited}; sister checkout "
                "not present. Not a failure -- see this file's docstring")

    for line in warns:
        print(line)
    if fails:
        print()
        for line in fails:
            print(line)
        print(
            f"\n{len(fails)} broken pointer(s). A doc that points at a file or "
            "line\nthat is not there teaches the next reader something false, "
            "and it is\nthe cheapest class of error in this repo to prevent.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
