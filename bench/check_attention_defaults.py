#!/usr/bin/env python3
"""Check every shipped graph carries the attention configuration `h3_config` declares.

## What was uncontrolled, and what this replaces

`docs/ops/checks.md`'s standing audit carried this row: *"Sol-Attn is on by default
in every shipped video workflow"* — enforced by **one graph, by accident**.
`check_bench_matches_shipped.py` compared the bench harness against
`h3_probe_sol_on_api.json` (retired 2026-09-14), so stripping Sol from that one
file turned it red while stripping it from any other went unnoticed. That was measured by
deliberate violation on 2026-08-17, not inferred.

It does **not** replace `check_bench_matches_shipped.py`, and the distinction is
the whole reason both exist. That check's subject is the **bench harness** —
whether `bench_e2e_h3.py`'s hardcoded arms still describe what the graphs ship.
This check's subject is the **graphs**, against `h3_config`. Neither implies the
other: on 2026-08-13 the config and the graphs moved together while the bench
stayed behind, which is the failure that check was written for; the failure
*this* one is written for is a graph drifting from the config the generator
reads.

## Why values and not just presence

Presence was the stated rule, but a graph with Sol wired at the wrong `tau` or
sage at the wrong mode is a silently different experiment, and on 2026-08-18 the
sage mode changed in every graph at once. Nothing verified that the rewrite
took everywhere; the verification was an ad-hoc script run by hand, which is the
shape this repo keeps finding after the fact.

## Reachability, not presence

`docs/ops/evidence.md` records a capture provenance field that asked whether a Sol
node **existed** when the question was whether it **ran**, and reported the
situation backwards. ComfyUI seeds execution from output nodes and walks
backwards, so a node nothing consumes never executes. An ACTIVE
`SolAttnMiniMax` whose MODEL output feeds nothing renders dense and looks
entirely normal — measured on 2026-08-18 at a real cost, in
`bench/results/2026-08-18_attention_defaults.json`.

The shipped graphs are API form, where a node that is off is simply absent, so
omission is how a graph disables Sol **deliberately**, and is not a defect. Only
a present-but-unreachable node is.

## Why the exemption list cannot rot

Several kinds of graph legitimately ship without Sol -- `SOL_EXEMPT_STEMS`
is the list and counting them here would be a second copy that goes stale the
next time one is added, which is what happened when the PDD arms landed. A
hand-written list of
exempt filenames is the shape that goes stale silently, which is the objection
`docs/ops/checks.md` raised against this check existing at all. So:

  * the single-frame class is taken from `h3_config.GRAPH_DIRS`, not from
    filenames — it is whatever the generator routes to a subdirectory. That
    class is **empty while the single-frame lane is parked** (2026-08-27), and
    the run says so on its own line rather than leaving it to be inferred from
    an exemption nothing printed: correctly-empty and never-computed have to
    look different from a green run;
  * every exemption is asserted **necessary**. If an exempt graph turns out to
    have live Sol, that is a failure, not a pass. So an exemption that stops
    being true goes red instead of quietly covering a graph nobody checks.

## Spark on Sol's node, since 2026-12-15

The owner put Spark-Attn on `MiniMaxH3Sol` (`selection` spark-attn at
`h3_config.SOL_SPARK`) wherever `h3_config.spark_replaces_sol` admits a graph,
and kept the tau recipe everywhere else. This check calls that resolver rather
than restating it: a graph it admits must carry exactly one live Sol node, on
spark-attn at SOL_SPARK's values; every other graph's Sol is graded against the
tau recipe, and Sol on spark-attn there fails. One control does not go through
the resolver: a graph with core's `BlockSparseAttention` live on spark-attn
fails if it carries one of our nodes whose module installs the attention hook
(`optimized_attention_override`, a double_block patch), because core's sparse
producer replaces the block's attention and never calls that hook, so such a
node would silently not act. Core's node on spark-attn in any shipped graph
fails too: Spark runs on our node.

## The dense floor, since 2026-09-15

Sol chains onto whatever attention override is already installed, so the
kernel under it is part of the configuration too. Until 2026-09-15 that was
sage on every graph; since then the default is ComfyUI core's
`ModelAttentionBackend` at `h3_config.DENSE_BACKEND_NODE`. Each graph's floor
is read from its live nodes (sage, backend, or neither for stock attention),
the backend's values are graded, and a graph off the default must be named in
`FLOOR_STEMS` with a mechanism, held to the same necessity rule as the
exemptions: a graph that keeps sage without saying why fails, and so does a
declaration the graph no longer needs.

`workflows/bench/*_stamped_api.json`, the dense baselines, are outside
`graph_paths()` entirely and so outside this check's scope. That is stated
rather than exempted, because an exemption implies coverage.

## Shown red

2026-08-18, four ways, each reverted: an `SolAttnMiniMax` re-pointed so its
output feeds nothing (`no_orphans`); Sol's `tau` edited in one graph
(`sol_values`); a sage `mode` edited in one graph (`sage_values`); and Sol
wired into a graph on the exemption list (`exemptions_necessary`).
2026-12-15, three ways, in-process with no file edited: `MiniMaxH3QueryRouter`
slipped into `h3_config.SPARK_NODES` and wired into a Spark graph
(`spark_no_hooks` named it and `steering/query_router.py`); the pre-switch Sol
graph served for an admitted stem (`spark_slot`); Spark's `keep_percent`
edited in one graph (`spark_slot` values). Those three ran against core's node
in the slot, which our node replaced the same day; against our node, four ways,
in-process through `load`: the tau recipe on an admitted graph (`spark_slot`
and the SOL_SPARK values), SOL_SPARK on a graph the rule keeps on tau, core's
node in a QueryRouter graph's slot (`spark_no_hooks`), and keep_percent 20 on
one Spark graph. Since 2026-12-23 `h3_config.spark_recipe` sets
`h3_config.SPARK_PER_GRAPH_KEYS` per graph, so a wrong value on one of those
fails as a value: it went red on every graph the change moved before they were
regenerated.

    python bench/check_attention_defaults.py

No CUDA, no server, no model. Reads graphs and `h3_config` only.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "workflows"))

import h3_config  # noqa: E402

WORKFLOWS = _REPO / "workflows"
# Ours since 2026-08-30, replacing the vendored `SolAttnMiniMax`. One name,
# because this check grades what the SHIPPED graphs carry and the generator
# emits exactly one node id -- a graph on the old id is a stale regeneration,
# which is a finding for this check rather than a second case to accept.
SOL = "MiniMaxH3Sol"
SAGE = "MiniMaxH3SageAttention"
# ComfyUI core's node, the dense kernel under Sol since 2026-09-15; graded
# against h3_config.DENSE_BACKEND_NODE.
BACKEND = "ModelAttentionBackend"
# ComfyUI core's block-sparse node. On spark-attn it replaces H3's block
# attention on sparse steps, past the attention hook; Spark runs on our node.
CORE_SPARSE = h3_config.SOL_CORE_NODE
SPARK_SELECTION = h3_config.SOL_SPARK["selection"]

OUTPUT_TYPES = {"VHS_VideoCombine", "SaveImage", "PreviewImage", "SaveAudio",
                "SaveAnimatedWEBP", "SaveWEBM", "SaveVideo", "PreviewAny",
                # this pack's own file writer, an output node by declaration
                "MiniMaxH3AudioFreezeSong"}

#: {graph stem: (node fields, reason)}. A per-graph deviation that is the point
#: of the graph. `node fields` is a tuple of widget names on the sage or Sol
#: node (the names do not collide); each named field is skipped when that
#: graph is graded against h3_config, and asserted to actually deviate, so a
#: declaration cannot outlive the graph it describes. A reason naming a file
#: rather than a mechanism is not a reason.
DEVIATIONS = {
    "h3_probe_t2v_exact_tail": (("quantizer", "dense_blocks"),
                                "the scored ceiling arm of the sage chain (2026-09-15, "
                                "bench/results/2026-09-15_block49_*): kept as it rendered, "
                                "so Sol's quantizer stays plain (no qk_balance); the "
                                "switch predates the recipe's"),
    "h3_probe_t2v_sage_rotate": (("mode", "quantizer"),
                                 "the sage chain with every lever plus Sol rotate (2026-09-15 "
                                 "night); the mode and the quantizer ARE the arm"),
}

#: Graphs that legitimately ship without live Sol, by MECHANISM. The
#: single-frame class is not listed here -- it is derived from GRAPH_DIRS below.
def _dense_tail_constants_agree() -> list[str]:
    """The node's `dense_blocks` and `sink_conditioning` defaults and the
    recipe's are one value each, held in two places (the node must not import
    the generator's config)."""
    sys.path.insert(0, str(_REPO.parent)); sys.path.insert(0, str(_REPO.parents[1]))
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    try:
        node = __import__(f"{_REPO.name}.sol_attn_h3", fromlist=["SOL_DENSE_TAIL"])
    except Exception as exc:                       # pragma: no cover
        return [f"cannot import sol_attn_h3 to compare SOL_DENSE_TAIL: {exc!r}"]
    if node.SOL_DENSE_TAIL != h3_config.SOL_DENSE_TAIL:
        return [f"sol_attn_h3.SOL_DENSE_TAIL {node.SOL_DENSE_TAIL!r} != "
                f"h3_config.SOL_DENSE_TAIL {h3_config.SOL_DENSE_TAIL!r}"]
    if node.SOL_SINK_DEFAULT != h3_config.SOL_SINK_DEFAULT:
        return [f"sol_attn_h3.SOL_SINK_DEFAULT {node.SOL_SINK_DEFAULT!r} != "
                f"h3_config.SOL_SINK_DEFAULT {h3_config.SOL_SINK_DEFAULT!r}"]
    return []


SOL_EXEMPT_STEMS = {
    "h3_probe_capture_ref3":
        "activation capture: h3_capture.py records the attention inputs a dense "
        "baseline is measured from, and Sol gives sage only the steps outside "
        "its sigma window, so a capture taken through Sol is a different "
        "trajectory than the analysis assumes",
    "h3_probe_capture_ref3_fl2va":
        "the same capture on the fl2va checkpoint with no LoRA, the control "
        "for whether block 49's input structure is a property of the released "
        "weights rather than of ref2va; Sol off for the same reason as its twin",
}
#: {graph stem: (floor, reason)} for graphs whose dense attention kernel is NOT
#: `h3_config.DENSE_BACKEND_NODE` (core's ModelAttentionBackend on kitchen
#: int8), the default chain since 2026-09-15. `floor` is what the graph must
#: carry: "sage" (a live MiniMaxH3SageAttention) or "stock" (neither node, so
#: ComfyUI's own attention). Held to the same two rules as the lists above: a
#: graph off the default floor that is not listed fails, and a listed graph
#: that is back on the default fails. The PDD reference-replication arms are
#: derived, not listed, by the same mechanism as their Sol exemption.
FLOOR_STEMS = {
    # Graphs where the sage node is part of the mechanism.
    "h3_probe_capture_ref3":
        ("sage", "h3_capture.py records from inside the sage forward, so a "
                 "capture target needs the sage node"),
    "h3_probe_capture_ref3_fl2va":
        ("sage", "the capture twin on fl2va; the same reason"),
    # Block-49 arms on the sage chain, scored or still being scored there.
    "h3_probe_t2v_sage_rotate":
        ("sage", "the sage chain with every lever plus Sol rotate, against the "
                 "kitchen chain (2026-09-15 night)"),
    "h3_probe_t2v_exact_tail":
        ("sage", "the scored ceiling arm of the sage chain, kept as it rendered"),
    # Sol over ComfyUI's own attention.
    "h3_probe_t2v_sol_nosage":
        ("stock", "the just-Sol arm of 2026-09-04 (bench/arms/sol_nosage_arms.json): "
                  "Sol over stock attention, which is not the kitchen chain"),
    "h3_candidate_t2v_sol_only":
        ("stock", "the just-Sol candidate blinded as sol_nosage_2026-09-04: "
                  "stock attention on the step Sol leaves"),
}


def load(path):
    return json.loads(path.read_text())


def reachable(g):
    """Node ids that feed an output node."""
    nodes = {i: n for i, n in g.items() if isinstance(n, dict)}
    edges = {}
    for i, n in nodes.items():
        for val in (n.get("inputs") or {}).values():
            if isinstance(val, list) and len(val) == 2:
                edges.setdefault(i, set()).add(str(val[0]))
    seeds = [i for i, n in nodes.items() if n.get("class_type") in OUTPUT_TYPES]
    seen, stack = set(), list(seeds)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(edges.get(cur, ()))
    return seen


def attn_nodes(g, want):
    """[(node_id, values_by_name, state)] for every `want` node in `g`.

    state is `live` or `orphaned` (present and unreachable -- the defect). A
    node that is off is absent from an API graph, so it never appears here.
    """
    live = reachable(g)
    out = []
    for i, n in g.items():
        if not isinstance(n, dict) or n.get("class_type") != want:
            continue
        vals = {k: v for k, v in (n.get("inputs") or {}).items()
                if not isinstance(v, list)}
        out.append((i, vals, "live" if i in live else "orphaned"))
    return out


def single_frame_dirs():
    """The image class, from the generator's own routing rather than filenames.

    Empty while the single-frame lane is parked, which is the CORRECT answer
    and not a broken derivation: no image directory is in `GRAPH_DIRS`, so
    nothing is exempted on this ground. `distill_experiments/` is video. `main` prints the
    size either way; an exemption class that silently covers nothing is the
    shape this file's header argues against.
    """
    # Only the image use case is single-frame. `distill_experiments` (added
    # 2026-09-27) is video, held to the same Sol rule as the root; reading
    # every non-root dir as single-frame exempted it wholesale.
    # By name since 2026-10-03: "every folder but the root and
    # distill_experiments" exempted `daily/` wholesale the day it was added,
    # which this check's own stale-exemption rule caught.
    return {d for d in h3_config.GRAPH_DIRS if d == h3_config.SINGLE_FRAME_DIR}


def wires_dense_kernel(graph) -> bool:
    """Whether this graph has a dense attention node at all, sage or backend.

    The discriminator between the two PDD classes: a reference-replication arm
    runs stock attention and carries no attention node; a canonical arm runs
    the repo default and carries a dense node and Sol. It read the sage node
    alone until 2026-09-15, when the default floor moved to the backend node
    and every canonical PDD arm would have read as a reference arm.
    """
    return any(isinstance(n, dict) and n.get("class_type") in (SAGE, BACKEND)
               for n in graph.values())


def _steps_of(graph):
    """The graph's step count, or None.

    Delegates to `h3_config.graph_schedule` rather than reading
    `BasicScheduler` itself. A PDD graph has not carried one since 0.83.0 --
    the PDD node emits the schedule -- and the local reader this replaced
    returned None on every one of them. That read here as "no step count", took
    `SOL_END_PERCENT_BY_STEPS` to its 0.9 default, and reported eleven
    correctly-wired graphs as wrong.
    """
    return h3_config.graph_schedule(graph)[0]


#: Where this pack's node classes are defined; nothing under these is a node.
_NOT_NODES = {"archive", "vendor", "app", "coderef", "bench", "data", "docs",
              "workflows", "tests", "node_modules", "h3-audio-explorations",
              "vendor_config", "vendor_guides", "prompt_bank"}
#: Any use of the hook's key in a string, or a call that patches a block or the
#: hook. Broad on purpose: `exact_blocks.py` strips the key to force a block
#: exact and puts its own back as a dict literal, which an assignment-only
#: pattern missed on 2026-12-15. A false hit costs a graph Spark; a miss costs
#: a node silently not acting.
_INSTALLS_HOOK = re.compile(
    r"""["']optimized_attention_override["']|set_model_patch_replace\(|"""
    r"""set_model_attention_override\(""")


def hooking_classes() -> dict[str, str]:
    """{class name: module} for every class this pack defines in a module that
    installs ComfyUI's attention hook. Read from source, not imported."""
    out = {}
    # The pack root and its packages (a directory with __init__.py): where
    # ComfyUI imports this pack's nodes from. Not a recursive walk of the
    # checkout, which holds untracked trees with dangling links.
    roots = [_REPO] + sorted(d for d in _REPO.iterdir()
                             if d.is_dir() and (d / "__init__.py").is_file()
                             and d.name not in _NOT_NODES and not d.name.startswith("."))
    paths = sorted({p for r in roots for p in (r.glob("*.py") if r == _REPO else r.rglob("*.py"))})
    for path in paths:
        rel = path.relative_to(_REPO)
        if not path.is_file():
            continue
        src = path.read_text(encoding="utf-8", errors="replace")
        if not _INSTALLS_HOOK.search(src):
            continue
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                out.setdefault(node.name, str(rel))
    return out


def main() -> int:
    # API form only: this reads `class_type`/`inputs`, and a graph in another
    # form would read as one with no Sol at all.
    paths = h3_config.graph_paths(WORKFLOWS, "*_api.json")
    img_dirs = single_frame_dirs()
    problems, checked = [], {"sol": 0, "sage": 0, "backend": 0, "graphs": 0,
                             "single_frame": 0, "spark": 0}
    hooking = hooking_classes()
    problems += _dense_tail_constants_agree()
    exempt_seen = {k: False for k in SOL_EXEMPT_STEMS}
    dev_seen = {k: False for k in DEVIATIONS}
    floor_seen = {k: False for k in FLOOR_STEMS}
    floors = {"ck": 0, "sage": 0, "stock": 0}

    no_dit = []
    for p in paths:
        g = load(p)
        stem = p.stem[:-4] if p.stem.endswith("_api") else p.stem
        # A graph that loads no diffusion model runs no DiT attention, so
        # there is nothing here to default (h3_decode_saved_latent decodes a
        # saved latent and samples nothing). Derived from the graph, not
        # listed, and printed below so the class cannot grow unseen.
        if not any(n.get("class_type") == "UNETLoader" for n in g.values()):
            no_dit.append(stem)
            continue
        in_image = p.parent.name in img_dirs
        # A `_savelat` twin (build_workflows.py, the 2026-09-26 distill run) is
        # its source graph plus latent saving, so it inherits the source's
        # declarations. Derived, not listed; the source's `seen` flag is set.
        stem = stem.removesuffix("_savelat")
        exempt_reason = SOL_EXEMPT_STEMS.get(stem)
        if exempt_reason:
            exempt_seen[stem] = True
        checked["graphs"] += 1
        checked["single_frame"] += int(in_image)

        sol = attn_nodes(g, SOL)
        sage = attn_nodes(g, SAGE)
        backend = attn_nodes(g, BACKEND)
        core_spark = [n for n in attn_nodes(g, CORE_SPARSE)
                      if n[1].get("selection") == SPARK_SELECTION]
        checked["sol"] += len(sol)
        checked["spark"] += sum(1 for n in sol
                                if n[2] == "live" and n[1].get("selection") == SPARK_SELECTION)
        checked["sage"] += len(sage)
        checked["backend"] += len(backend)

        # --- dense_floor ----------------------------------------------------
        # Which dense kernel the graph runs under Sol, read from its live
        # nodes, against FLOOR_STEMS or the default. Since 2026-09-15 the
        # default is the backend node; a graph that quietly kept sage, or lost
        # its dense node and fell to stock attention, is a different
        # experiment wearing the shipped name.
        live_sage = [n for n in sage if n[2] == "live"]
        live_backend = [n for n in backend if n[2] == "live"]
        floor = ("both" if live_sage and live_backend else "sage" if live_sage
                 else "ck" if live_backend else "stock")
        declared = FLOOR_STEMS.get(stem)
        if declared is not None:
            floor_seen[stem] = True
        if floor == "both":
            problems.append(
                f"{p.relative_to(_REPO)}: carries a live {SAGE} AND a live "
                f"{BACKEND}; each installs the attention override, so one of "
                f"them silently decides the kernel. Wire one.")
        elif declared is not None and floor != declared[0]:
            problems.append(
                f"{p.relative_to(_REPO)}: FLOOR_STEMS declares {declared[0]!r} "
                f"but the graph runs {floor!r}. The declaration is stale -- "
                f"remove it or restore the arm.")
        elif declared is None and floor != "ck" and not in_image:
            problems.append(
                f"{p.relative_to(_REPO)}: dense floor is {floor!r}, the default "
                f"is {BACKEND} at h3_config.DENSE_BACKEND_NODE. If this graph "
                f"is a new exception, add it to FLOOR_STEMS with a mechanism.")
        if floor in floors:
            floors[floor] += 1
        for nid, vals, _state in live_backend:
            for k, want in h3_config.DENSE_BACKEND_NODE.items():
                if vals.get(k) != want:
                    problems.append(
                        f"{p.relative_to(_REPO)}: node {nid} {BACKEND}.{k} is "
                        f"{vals.get(k)!r}, h3_config.DENSE_BACKEND_NODE says {want!r}")

        # --- no_orphans: applies to EVERY graph, exempt or not -------------
        for nid, _vals, state in sol + sage + backend + core_spark:
            if state == "orphaned":
                problems.append(
                    f"{p.relative_to(_REPO)}: node {nid} is present but its MODEL "
                    f"output nothing consumes. ComfyUI walks backwards from the "
                    f"output nodes, so it never executes. To disable it on "
                    f"purpose, leave it out of the graph.")

        live_sol = [n for n in sol if n[2] == "live"]
        live_core_spark = [n for n in core_spark if n[2] == "live"]
        live_on_spark = [n for n in live_sol if n[1].get("selection") == SPARK_SELECTION]

        # --- spark_no_hooks: core's node, independent of the resolver -------
        if live_core_spark:
            types = {n.get("class_type") for n in g.values() if isinstance(n, dict)}
            for t in sorted(types & set(hooking)):
                problems.append(
                    f"{p.relative_to(_REPO)}: runs core's {CORE_SPARSE} on spark-attn and "
                    f"carries {t}, defined in {hooking[t]}, which installs the attention "
                    f"hook. Core's sparse producer never calls that hook, so {t} would not "
                    f"act on Spark's sparse steps. Use {SOL} on spark-attn (h3_config.SOL_SPARK).")
            if not exempt_reason:
                problems.append(
                    f"{p.relative_to(_REPO)}: carries core's {CORE_SPARSE} on spark-attn; "
                    f"Spark runs on {SOL} (h3_config.SOL_SPARK). Regenerate.")

        # --- spark_slot: the resolver's answer -----------------------------
        wants_spark = (not in_image and not exempt_reason
                       and h3_config.spark_replaces_sol(g, stem))
        if wants_spark and (len(live_sol) != 1 or len(live_on_spark) != 1):
            problems.append(
                f"{p.relative_to(_REPO)}: h3_config.spark_replaces_sol puts Spark on "
                f"{SOL} here; the graph has {len(live_sol)} live {SOL}, "
                f"{len(live_on_spark)} on {SPARK_SELECTION!r}, wants 1 and 1. Regenerate.")
        elif not wants_spark and live_on_spark:
            problems.append(
                f"{p.relative_to(_REPO)}: carries {SOL} on {SPARK_SELECTION!r}, but "
                f"h3_config.spark_replaces_sol keeps the tau recipe on this graph.")

        # --- sol_reachable / exemptions_necessary --------------------------
        if in_image or exempt_reason:
            if live_sol:
                why = "single-frame (from GRAPH_DIRS)" if in_image else exempt_reason
                problems.append(
                    f"{p.relative_to(_REPO)}: exempted from the Sol-on rule "
                    f"({why}) but has LIVE Sol. The exemption is stale -- remove "
                    f"it or the graph, do not leave both.")
        elif not live_sol:
            problems.append(
                f"{p.relative_to(_REPO)}: no reachable {SOL}: block-sparse attention "
                f"is on by default in every shipped video workflow. If this graph is "
                f"a new exception, add it to SOL_EXEMPT_STEMS with a mechanism.")

        # --- sol_values ----------------------------------------------------
        # Two things make the expected config vary per graph, and BOTH are
        # resolved by `h3_config.sol_for_graph` rather than restated here.
        # That is deliberate: this block used to re-derive the `end_percent`
        # lookup, which is a second copy of the generator's rule, and a check
        # that computes its own expectation grades itself (CLAUDE.md, prefer
        # a control the check compares against).
        #
        #   step count   the window used to move with the count so the last
        #                step stayed dense (h3_config.SOL_END_PERCENT_BY_STEPS).
        #                Empty since 2026-09-11, so every count expects
        #                SOL_RECOMMENDED_CUDA's 1.0; the lookup stays in the
        #                resolver.
        #   PDD          a distilled arm takes h3_config.SOL_PDD_CUDA whole,
        #                owner decision 2026-08-29, at every step count.
        #                Decided per Sol node by `sol_model_loads_pdd` (the
        #                model that node patches carries a PDD LoRA), the
        #                generator's rule, so a new PDD arm is graded on the
        #                right recipe the moment it exists.
        graph_steps = _steps_of(g)
        dev_fields, _dev_why = DEVIATIONS.get(stem, ((), None))
        deviated = set()
        for nid, vals, state in sol:
            if state != "live":
                continue
            # A Spark graph's Sol is graded on the recipe spark_recipe gives it
            # (SOL_SPARK, or SOL_SPARK_PICTURE_REFS on picture or video ref2va),
            # every other on the tau recipe the resolver gives for its steps.
            expected = (h3_config.spark_recipe(g) if wants_spark
                        else h3_config.sol_for_graph(graph_steps))
            recipe = "spark_recipe" if wants_spark else "SOL_RECOMMENDED_CUDA"
            for k, want in expected.items():
                if k in dev_fields:
                    if k in vals and vals[k] != want:
                        deviated.add(k)
                    continue
                if k in vals and vals[k] != want:
                    problems.append(
                        f"{p.relative_to(_REPO)}: node {nid} {SOL}.{k} is "
                        f"{vals[k]!r}, h3_config.{recipe} says {want!r}"
                        + (f" at {graph_steps} steps" if k == "end_percent" else ""))

        # --- sage_values ---------------------------------------------------
        for nid, vals, state in sage:
            if state != "live":
                continue
            for k, want in h3_config.SAGE_NODE.items():
                if k in dev_fields:
                    if k in vals and vals[k] != want:
                        deviated.add(k)
                    continue
                if k in vals and vals[k] != want:
                    problems.append(
                        f"{p.relative_to(_REPO)}: node {nid} {SAGE}.{k} is "
                        f"{vals[k]!r}, h3_config.SAGE_NODE says {want!r}")

        # A declared deviation must deviate, or the declaration has outlived
        # the graph it described and would hide a real drift on that field.
        if stem in DEVIATIONS:
            dev_seen[stem] = True
            stale = sorted(set(dev_fields) - deviated)
            if stale:
                problems.append(
                    f"{p.relative_to(_REPO)}: DEVIATIONS declares {stale} for this "
                    f"graph but the widget carries the recipe's own value; remove "
                    f"the field from the declaration or restore the arm")

    # A declared exemption for a graph that does not exist is also rot.
    for stem, seen in exempt_seen.items():
        if not seen:
            problems.append(
                f"SOL_EXEMPT_STEMS names {stem!r}, which matches no graph under "
                f"graph_paths(). Remove the entry.")
    for stem, seen in dev_seen.items():
        if not seen:
            problems.append(
                f"DEVIATIONS names {stem!r}, which matches no graph under "
                f"graph_paths(). Remove the entry.")
    for stem, seen in floor_seen.items():
        if not seen:
            problems.append(
                f"FLOOR_STEMS names {stem!r}, which matches no graph under "
                f"graph_paths(). Remove the entry.")

    print(f"  {checked['graphs']} graphs, {checked['sol']} {SOL}, "
          f"{checked['spark']} of them on {SPARK_SELECTION}, "
          f"{checked['backend']} {BACKEND} and {checked['sage']} {SAGE} node(s)")
    print(f"  dense floor: {floors['ck']} on {BACKEND} "
          f"{h3_config.DENSE_BACKEND_NODE['attention']!r} (the default), "
          f"{floors['sage']} on sage and {floors['stock']} on stock attention; "
          f"{len(FLOOR_STEMS)} declared in FLOOR_STEMS")
    print(f"  declared: sage mode {h3_config.SAGE_NODE['mode']!r}, "
          f"sol tau {h3_config.SOL_RECOMMENDED_CUDA['tau']}, "
          f"min_tokens {h3_config.SOL_RECOMMENDED_CUDA['min_tokens']}")
    print("  single-frame class: "
          + (f"{checked['single_frame']} graph(s) from GRAPH_DIRS "
             f"{sorted(img_dirs)}" if img_dirs else
             "EMPTY -- h3_config.GRAPH_DIRS routes no graph to a "
             "subdirectory, so nothing is exempted on single-frame grounds "
             "(the lane is parked; docs/image/h3_image_editing.md)"))
    print(f"  no DiT, so no attention to grade: {', '.join(no_dit) or 'none'}")
    print(f"  out of scope: workflows/bench/*_stamped_api.json are the dense "
          f"baselines and are outside graph_paths()")
    if problems:
        print(f"\n  FAIL  {len(problems)} problem(s):")
        for pr in problems:
            print(f"    - {pr}")
        return 1
    print(f"  {len(hooking)} class(es) defined in modules that install the attention "
          f"hook, none of them in a graph on core's {CORE_SPARSE}")
    print("  ok    every live node matches h3_config, Sol or Spark as "
          "h3_config.spark_replaces_sol says, every exemption is necessary, no orphans")
    return 0


if __name__ == "__main__":
    sys.exit(main())
