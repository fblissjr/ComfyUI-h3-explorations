#!/usr/bin/env python3
"""Guard the one rule that matters, against a baseline the schema cannot move.

`docs/ops/comfy_notes.md` states it: **never rename a node's `node_id=`, and never
insert an input or output anywhere but the end.** (It lived in `CLAUDE.md` until
`ce41e3f`, 2026-08-17, which moved it there.) Saved graphs store `type` as that
string and match `widgets_values` by index, so a rename or an insertion breaks
every graph built before it -- this repo's `workflows/*.json` and, the part no
check can see, the owner's live graphs outside it.

## Why nothing caught this before

**Every existing guard derives its expectation from the thing it is checking.**
`workflows/build_workflows.py` regenerates every graph from the schema and
validates each against a live `/object_info`; both come from the schema. So renaming a `node_id` and
regenerating leaves every artifact internally consistent, every fast check
green, and only the owner's external graphs broken -- silently, which is the
exact failure mode `docs/ops/comfy_notes.md` describes.

A control whose input is derived from the thing it is checking cannot fail.
That is the same family as `verify_adjacency` running on the one input where a
Hilbert curve cannot jump; see `docs/ops/checks.md`. The fix is the only thing that
fixes that family: **an independent baseline**, committed, that a schema change
cannot rewrite.

## What the manifest is

`bench/node_id_manifest.json` records, per registered node, the `node_id` and
the ordered input and output names -- the whole of what a saved graph addresses
positionally. It is committed, and updating it is a deliberate act. That is the
point: a diff to this file in a pull request is the review prompt.

**If this check goes red, the default answer is to revert the rename, not to
update the manifest.** Update it only when adding a node, or appending an input
or output at the END, which are the two changes `docs/ops/comfy_notes.md` permits,
or when the owner has accepted re-making their saved graphs of a node whose
inputs are removed or regrouped (the same section, since shipped graphs went
API-only on 2026-09-14).

## Running it

    python bench/check_node_ids.py            # verify
    python bench/check_node_ids.py --write    # regenerate after a PERMITTED change

Needs ComfyUI importable for `comfy_api`; no server, no GPU, no model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "bench" / "node_id_manifest.json"


def _load_node_classes():
    import asyncio
    import importlib.util
    import types

    if str(REPO.parent.parent) not in sys.path:
        sys.path.insert(0, str(REPO.parent.parent))   # ComfyUI root, for comfy_api
    # Schema collection is a CPU-only operation. On this install importing
    # Comfy's model management otherwise selects the CUDA device even though
    # no node is executed, which makes this nominally GPU-free guard contend
    # with a running render for no reason.
    import comfy.cli_args
    comfy.cli_args.args.cpu = True

    if "_h3pack.nodes" not in sys.modules:
        pkg = types.ModuleType("_h3pack")
        pkg.__path__ = [str(REPO)]
        sys.modules["_h3pack"] = pkg
        spec = importlib.util.spec_from_file_location("_h3pack.nodes", REPO / "nodes.py")
        _pack = importlib.util.module_from_spec(spec)
        sys.modules["_h3pack.nodes"] = _pack
        spec.loader.exec_module(_pack)
    else:
        _pack = sys.modules["_h3pack.nodes"]

    ext = _pack.H3ExplorationsExtension()
    return asyncio.run(ext.get_node_list())


def _walk_schema_inputs(inputs, prefix=""):
    for inp in inputs or ():
        name = getattr(inp, "id", getattr(inp, "name", "?"))
        full = f"{prefix}.{name}" if prefix else str(name)
        yield full, inp
        for opt in getattr(inp, "options", None) or ():
            sub_inputs = getattr(opt, "inputs", None)
            if sub_inputs:
                opt_key = getattr(opt, "key", getattr(opt, "id", "?"))
                yield from _walk_schema_inputs(sub_inputs, prefix=f"{full}[{opt_key}]")


def check_no_advanced_inputs(classes) -> list[str]:
    """AGENTS.md Rule 5: forbid `advanced=True` hiding active node inputs."""
    errs = []
    for cls in classes:
        schema = cls.define_schema()
        if getattr(schema, "is_deprecated", False):
            continue
        for path, inp in _walk_schema_inputs(schema.inputs):
            if getattr(inp, "advanced", False):
                errs.append(
                    f"{cls.__name__} ({schema.node_id}): input `{path}` sets advanced=True "
                    "(forbidden by AGENTS.md Rule 5)."
                )
    return errs


def collect():
    """{class name: {node_id, inputs, outputs}} straight from the schemas.

    Read from the extension's own node list rather than from a saved graph or
    from `/object_info`, because both of those are downstream of the schema and
    would agree with any rename.
    """
    classes = _load_node_classes()

    out = {}
    for cls in classes:
        schema = cls.define_schema()
        out[cls.__name__] = {
            "node_id": schema.node_id,
            "inputs": [getattr(i, "id", getattr(i, "name", "?"))
                       for i in (schema.inputs or [])],
            "outputs": [getattr(o, "id", None) or getattr(o, "display_name", None)
                        or type(o).__name__ for o in (schema.outputs or [])],
        }
    return out


def compare(actual: dict, manifest: dict) -> list[str]:
    """Every way a saved graph can be broken, as separate messages.

    Kept a pure function of two dicts so the red-demonstration harness can feed
    it a mutated mapping without touching the source it guards.
    """
    errs = []
    for name, want in manifest.items():
        got = actual.get(name)
        if got is None:
            errs.append(f"{name}: registered node is GONE. Every saved graph "
                        f"using `{want['node_id']}` breaks.")
            continue
        if got["node_id"] != want["node_id"]:
            errs.append(f"{name}: node_id RENAMED {want['node_id']!r} -> "
                        f"{got['node_id']!r}. Every saved graph with the old "
                        f"`type` breaks, with no error in the UI. Revert it.")
        if got["inputs"][:len(want["inputs"])] != want["inputs"]:
            errs.append(f"{name}: inputs REORDERED or renamed.\n"
                        f"      was {want['inputs']}\n"
                        f"      now {got['inputs']}\n"
                        f"      `widgets_values` is matched by index, so every "
                        f"later value in every existing graph re-points.")
        elif len(got["inputs"]) > len(want["inputs"]):
            errs.append(f"{name}: inputs APPENDED "
                        f"{got['inputs'][len(want['inputs']):]} -- permitted, but "
                        f"the manifest must be updated deliberately (--write).")
        if got["outputs"][:len(want["outputs"])] != want["outputs"]:
            errs.append(f"{name}: outputs REORDERED. Links are integer slots.")
        elif len(got["outputs"]) > len(want["outputs"]):
            # The inputs had this branch and the outputs did not, so an
            # appended output passed in silence and the closing line said
            # every output position was unchanged while the manifest was one
            # short: `MiniMaxH3SubjectTrack` gained `shot_table` in 448b60c8
            # and this check stayed green (seen by mrorange, 2026-10-05).
            errs.append(f"{name}: outputs APPENDED "
                        f"{got['outputs'][len(want['outputs']):]} -- permitted, but "
                        f"the manifest must be updated deliberately (--write).")
    for name in actual.keys() - manifest.keys():
        errs.append(f"{name}: NEW node not in the manifest -- permitted, but run "
                    f"--write so the baseline is a deliberate record.")
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write", action="store_true",
                    help="regenerate the manifest. Only after a PERMITTED change: "
                         "a new node, or an input/output appended at the end.")
    args = ap.parse_args()

    classes = _load_node_classes()
    actual = collect()
    if args.write:
        MANIFEST.write_text(json.dumps(actual, indent=2, sort_keys=True) + "\n")
        print(f"wrote {MANIFEST.relative_to(REPO)} with {len(actual)} nodes")
        return 0

    if not MANIFEST.exists():
        print(f"FAIL  {MANIFEST.relative_to(REPO)} is missing. Run --write once "
              f"to record the current schema as the baseline.")
        return 1

    manifest = json.loads(MANIFEST.read_text())
    errs = compare(actual, manifest)
    adv_errs = check_no_advanced_inputs(classes)
    print(f"node ids and positional contract, {len(actual)} registered node(s), "
          f"against a committed baseline")
    if not adv_errs:
        print("  ok    no active registered node sets advanced=True on any input")
    else:
        errs.extend(adv_errs)
    if not errs:
        print("  ok    every node_id and every input/output position is unchanged")
        return 0
    for e in errs:
        print(f"  FAIL  {e}")
    print(f"\n{len(errs)} failure(s). Default action is to REVERT, not to --write.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
