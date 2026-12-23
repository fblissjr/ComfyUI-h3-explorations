#!/usr/bin/env python3
"""Grade a graph's prompt and price its sequence, BEFORE you press Queue.

    python bench/preflight_graph.py internal/refs/test.json
    python bench/preflight_graph.py workflows/*_api.json workflows/distill_experiments/*_api.json

**One glob per graph directory, and that is not a style choice.**
`workflows/*_api.json` is non-recursive, so it prices exactly the graphs sitting
directly in `workflows/` and silently skips any subdirectory. It missed the image
graphs for the eleven days `workflows/image/` existed (until 2026-08-27), and it
has missed every graph in `workflows/distill_experiments/` since that directory
joined `h3_config.GRAPH_DIRS` (2026-09-27): a one-directory invocation prices a
subset with no error, no warning, just a smaller number nobody had a prior for.
Pass one glob per entry of `GRAPH_DIRS`, as in the usage above, or the paths
explicitly.

This script takes paths from `sys.argv` and never globs on its own, so it is
explicit rather than blind. If it ever grows a default corpus, route that
through `h3_config.graph_paths()` rather than a literal glob -- the existing
check that graphs are discoverable verifies `GRAPH_DIRS` covers what is on
disk, and does NOT verify that a given walker uses it.

Why this exists. Everything expensive that went wrong on 2026-08-16 was an
unvalidated INPUT, not a bad measurement: a prompt telling the model a mountain
landscape has "architecture", a 15-second clip carrying three seconds of
instruction, a reference budget nobody priced. All of it was decidable before
the render and none of it was decided.

Two surfaces already exist and neither closes this:

  MiniMaxH3Resolution  computes `video_tokens` and three siblings, and those
                       outputs are wired to NOTHING in any graph
                       `h3_config.graph_paths()` returns.
                       It also only knows canvas x length -- it cannot see
                       references, which is where the cost actually is.
  MiniMaxH3Preflight   counts the real packed layout including references, but
                       it is a node: it runs at execution, after you have
                       committed, and it only prints. Better than nothing (the
                       number lands seconds in, not 40 minutes in) and still
                       not "know before you run".

So this is static. No CUDA, no model, no server. Reads the graph, resolves the
reference images on disk, and reports.

**It reports; it does not refuse.** A tool that blocks you in your own
tinkering repo gets disabled, and then it protects nothing. Exit is 0 unless
the file cannot be read.

## What the numbers are worth

Token counts are EXACT where they are derived and marked `~` where they are
not. Video and image-reference rows are arithmetic on the graph, so they are
exact. The text segment is measured with ComfyUI's own tokenizer when it can be
imported, and the conditioner's vision blocks are estimated from the measured
rule that text lands 75-160 rows above the reference segment
(`docs/core/h3_references.md`), because computing them properly needs the vision
encoder.

**Peak VRAM is deliberately NOT predicted.** Peak is not a function of token
count: a longer sequence has peaked lower than a shorter one on this box, and
one graph has OOMed once and succeeded once on the same card depending on
what was resident before it. `h3_config.py` records why (process peak tracks
ComfyUI's dynamic allocator against free memory, not what the model holds),
and `data/results/2026-08-28_pdd_ref2va_memory_marginality.json` is the
dated record, including its note on the anchors this report prints. A
formula here would be wrong in both directions, so the report prints the
recorded anchors and lets you judge.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "bench"))
sys.path.insert(0, str(_REPO / "workflows"))

import h3_audio_rules  # noqa: E402
import h3_config  # noqa: E402
import h3_env  # noqa: E402
import h3_rules  # noqa: E402
import prompts  # noqa: E402  -- workflows/prompts.py: which nodes carry prompt text
import vendor_config  # noqa: E402

h3_env.load()

# The ordinal rule lives in the label check and must not have a second copy
# here -- a soundtrack's <Audio j> is emitted before its own <Video k>, and a
# duplicated version of that would drift silently.
from check_ref_prompt_labels import wired_labels  # noqa: E402

# Both waivers are imported, never restated. `_audio_sections_optional` reads
# the GRAPH for an audio decoder rather than matching a name, and
# `_STRUCTURE_PROBES` names the two graphs that are unstructured on purpose. A
# second copy of either would drift, and the first run of this file without
# them reported FAIL on 7 of 8 image graphs for sections that structurally
# cannot apply -- a checker going red while the state is correct, which is the
# one thing docs/ops/checks.md says is worse than no checker.
from check_prompt_guide_conformance import (  # noqa: E402
    BASE_GUIDE, _STRUCTURE_PROBES, _audio_sections_optional)


def _core_minimax_cpu():
    """Import the installed H3 arithmetic with Comfy forced to CPU mode.

    Preflight is explicitly a no-GPU tool. Merely importing Comfy's model
    management otherwise selects the CUDA device on this install, even though
    the only functions read here are scalar geometry helpers.
    """
    import importlib
    comfy_root = str(Path.home() / "ComfyUI")
    if sys.path[0] != comfy_root:
        sys.path.insert(0, comfy_root)
    import comfy.cli_args
    comfy.cli_args.args.cpu = True
    return importlib.import_module("comfy_extras.nodes_minimax_h3")

# Every node that carries a prompt into the encoder, from the one registry
# (`h3_config.PROMPT_INPUTS`). A list kept here went stale twice: it knew only
# core's node until 2026-08-21 and reported "nothing to grade" over every graph
# the repo then shipped, and it never learned the song node, so a song graph
# read the same way until 2026-10-01. A pass that cannot look reads as clean.
PROMPT_NODES = tuple(h3_config.PROMPT_INPUTS)
LOAD_IMAGE = "LoadImage"

# THE RELEASE SHIPS TWO PROMPT GUIDES AND THEY DO NOT SHARE A SECTION LIST.
# Grading every prompt against the six-section one is how a correct t2v prompt
# came back `sections absent: subject_definitions, summary, retention_analysis,
# detailed_description` -- four failures for obeying the guide that applies.
#
#   vendor_guides/base_en.md:39-48  T2VA / I2VA / FL2VA / L2VA -- "the three core fields"
#   vendor_guides/ref_en.md:12-22   full-reference mode -- "six sections in the following
#                      order"
#
# Which one applies is READ OFF THE GRAPH, never off a filename: full-reference
# mode is the mode that wires reference labels, so a graph with any `ref_*`
# socket is graded against ref-en and everything else against base-en. That
# derivation was checked against every shipped graph before it was written
# here, and disagreed with none of them.
BASE_SECTIONS = ["integrated_multimodal_description", "overall_soundscape",
                 "non_diegetic_music"]
REF_SECTIONS = ["subject_definitions", "summary", "retention_analysis",
                "detailed_description", "overall_soundscape",
                "non_diegetic_music"]

# The field the shot, cut-timing and dialogue rules read. vendor_guides/ref_en.md:229 names
# the pair outright: "Main field | integrated_multimodal_description |
# detailed_description".
MAIN_FIELD = {"base": "integrated_multimodal_description",
              "ref": "detailed_description"}

REF_SOCKET_PREFIXES = ("ref_images.", "ref_videos.", "ref_audios.",
                       "ref_video_audios.")
KEYFRAME_SOCKETS = ("first_frame", "last_frame")


def _base_alignment_templates() -> dict[str, str]:
    """The three keyframe instructions, parsed from the release guide.

    The strings differ in punctuation and bracket use as well as wording. A
    local copy would turn the check into a comparison against ourselves, so
    the guide is the baseline and a missing/unparseable guide is a loud error.
    """
    text = BASE_GUIDE.read_text()
    out = {}
    for mode in ("I2VA", "FL2VA", "L2VA"):
        match = re.search(
            rf"\*\*{mode}\*\* always uses:\s*```text\s*(.*?)\s*```",
            text, re.S)
        if match is None:
            raise RuntimeError(
                f"could not parse {mode}'s alignment instruction from "
                f"{BASE_GUIDE}")
        out[mode] = match.group(1).strip()
    return out


BASE_ALIGNMENT = _base_alignment_templates()

# THE FIVE MARKERS NEITHER OFFICIAL GUIDE DOCUMENTS.
#
# The release declares seven special tokens. Both prompt guides describe only
# `<d>` / `</d>`; `<|cutoff|>`, `<|lyrics_start|>`, `<|lyrics_end|>`,
# `<|caption_start|>` and `<|caption_end|>` appear in neither. So the rules
# below cannot be parsed out of the guide the way
# `check_prompt_guide_conformance.py` parses its vocabulary -- they are house
# pattern, taken from the worked examples in `workflows/build_workflows.py`
# (`T2V_SCENES`, `REF_SCENE_SHOTS`) and `bench/audit_h3_marker_tokenization.py`.
# That is also why they live here and not in the conformance checker: that file
# refuses to assert anything the guide does not state, and it is right to.
#
# The escaped instance, which is what earns a new check at all
# (`docs/ops/checks.md`: a new check needs one). On 2026-08-22 a prompt written
# elsewhere came through with three caption pairs on their own lines, one
# padded with spaces, one spoken line split across two adjacent pairs, and a
# trailing space inside a `<d>`. Run through this file as it stood, it scored
# exactly one WARN, for word count. Every marker defect was invisible, because
# nothing here looked at a marker other than `<d>`.
#
# The nesting and balance cases below did NOT escape -- no instance of either
# has been seen. They are here because the same day
# `internal/PROMPTING.md` (retired 2026-09-01, migrated into
# `docs/prompting/prompting.md`) gained a "must" stating the nesting rule, and
# the rule in `docs/archive/rules_history.md` is that a "must" with no assertion behind
# it is an uncontrolled requirement. This is that assertion.
#
# What these deliberately do NOT decide: whether a caption is on the RIGHT
# content. A caption is burned-in on-screen text, so its string may legitimately
# differ from the dialogue -- a subtitle is the case in point -- and no
# mechanical rule can tell an intended subtitle from a stray transcript. Only
# reading it finds that.
MARKER_PAIRS = (("<|lyrics_start|>", "<|lyrics_end|>"),
                ("<|caption_start|>", "<|caption_end|>"))
LYRICS, CAPTION = MARKER_PAIRS
ALL_MARKERS = tuple(m for pair in MARKER_PAIRS for m in pair) + ("<|cutoff|>",)

# One shot header and the text up to the NEXT header, which is what makes this
# safe on a base-mode prompt where every shot shares a line. A greedy
# `[^\n]*` swallows later headers and reports the final shot as 1, and the
# consequence is not a missed diagnostic: `_expected_base_alignment` resolves
# `Shot N` from it, so a wrong parse tells an author to write a guide-violating
# Part One line. Named here because `grade_prompt_text.py` prints the same
# expectation and had drifted to the pre-fix copy while its comment claimed
# they matched.
SHOT_HEADER_RE = r"\[Shot (\d+)\]((?:(?!\[Shot \d+\])[^\n])*)"

# The patterns that read a prompt's shots, speaker ids and times, defined ONCE
# here. The catalogue and the bank's facts import them. They kept copies until
# 2026-10-01 and the copies disagreed: one counted a shot on a malformed header
# that this file silently dropped, one read only a single speaker id, one wanted
# decimals in a time and one did not. `loop_plan.CUT_TIME` is the runtime's copy
# of CLOCK_STAMP, and `bench/check_prompt_lists.py` pins it.
SHOT_TOKEN_RE = re.compile(r"\[Shot\b[^\]\n]*\]")       # any `[Shot ...]`, well formed or not
CLOCK_STAMP = re.compile(r"\bAt (\d+):(\d{2}(?:\.\d+)?)")  # `At MM:SS` or `At MM:SS.mmm`
HEADER_CLOCK = re.compile(r"\b\d{1,2}:\d{2}\.\d+")        # a MM:SS.mmm; a time of day like 4:30 has no decimals
SPEAKER_ID = re.compile(r"\(S\d+(?:,S\d+)*\)")           # `(S1)` or the compound `(S1,S2)`


def speaker_numbers(text: str) -> list[int]:
    """The distinct speaker numbers a prompt uses, a compound id counted per speaker."""
    return sorted({int(n) for m in SPEAKER_ID.findall(text) for n in re.findall(r"S(\d+)", m)})


def header_problems(main_body: str) -> list[str]:
    """What is wrong with the shot headers of a main field, as messages.

    Three things the owner's rule (2026-09-18: shot headers carry no timestamps,
    a time only splits action inside one shot) needs decided, and an earlier
    version decided only the first spelling:

    - a header that is not `[Shot N]` at all (`[Shot 2, 00:05.200]`). It used to
      match nothing, which emptied the shot list and switched off every rule that
      reads shots, with no message.
    - a shot whose body opens with `At <digit>` in any case.
    - a MM:SS.mmm anywhere in the shot's opening sentence, outside double quotes
      (a clock on a sign is on-screen text and stays). A time in a LATER sentence
      is the mid-shot time the rule allows. Decimals are required, so a time of
      day such as "4:30" is not read as a cut time.
    """
    out = []
    bad = [t for t in SHOT_TOKEN_RE.findall(main_body) if not re.fullmatch(r"\[Shot \d+\]", t)]
    if bad:
        out.append(f"{bad[0]} is not a shot header: the form is `[Shot N]` with nothing inside "
                   "the brackets, and every rule that reads shots sees none here")
    for n, body in re.findall(SHOT_HEADER_RE, main_body):
        opening = re.split(r"(?<=[.!?])\s+", body.strip(), maxsplit=1)[0]
        opening = re.sub(r'"[^"]*"', "", opening)
        if re.match(r"\s*at\s+\d", body, re.I) or HEADER_CLOCK.search(opening):
            out.append(f"[Shot {n}] carries a time in its header; shot headers carry none "
                       "(owner rule 2026-09-18): write `[Shot N] The shot cuts to ...`, "
                       "and use a time only to split action inside one shot")
            break
    return out


def marker_rules(prompt: str, main_body: str) -> list[tuple[str, str]]:
    """Structure of the five undocumented markers. Decidable from the text."""
    out = []
    for op, cl in MARKER_PAIRS:
        if prompt.count(op) != prompt.count(cl):
            out.append(("FAIL", f"{op} appears {prompt.count(op)}x against "
                                f"{prompt.count(cl)}x for {cl}"))
    for op, cl in MARKER_PAIRS:
        for m in re.finditer(re.escape(op) + r"(.*?)" + re.escape(cl),
                             prompt, re.S):
            body = m.group(1)
            has_d = "<d>" in body or "</d>" in body
            if has_d and (op, cl) == CAPTION:
                out.append(("FAIL", "a <d> block sits inside a caption pair; "
                                    "captions are a SIBLING of <d>, never a "
                                    "wrapper. Only the lyrics pair wraps <d>"))
            if not has_d and (op, cl) == LYRICS:
                out.append(("FAIL", "a lyrics pair wraps no <d> block, so it "
                                    "marks nothing as sung"))
            if any(o in body for o, _ in MARKER_PAIRS):
                out.append(("FAIL", f"{op} contains another marker pair"))
            if (op, cl) == CAPTION and body != body.strip():
                out.append(("WARN", f"caption content {body!r} is padded with "
                                    f"whitespace; the padding is part of the "
                                    f"string"))
    for m in re.finditer(r"<d>(.*?)</d>", prompt, re.S):
        if any(x in m.group(1) for x in ALL_MARKERS):
            out.append(("FAIL", "a marker pair sits inside a <d> block; <d> "
                                "carries a language tag and the words, and "
                                "nothing else"))
        if m.group(1) != m.group(1).rstrip():
            out.append(("WARN", "a <d> block has whitespace before </d>; "
                                "MiniMax's own examples close tight against "
                                "the last character"))
    # A house-format warning, not tokenizer compatibility logic. The
    # `hard_cut` audit stressor legitimately triggers it, so this reports and
    # never refuses the graph.
    for m in re.finditer(r"(.)<\|cutoff\|>", prompt):
        if m.group(1) == ".":
            out.append(("WARN", "a full stop sits directly before <|cutoff|>"))
    for line in main_body.splitlines():
        stripped = line.lstrip()
        for mk in ALL_MARKERS + ("<d>",):
            if stripped.startswith(mk):
                out.append(("WARN", f"a line opens with {mk}; markers ride "
                                    f"inline in the shot prose, and only "
                                    f"[Shot N] starts a line"))
                break
    for _ in re.finditer(re.escape(CAPTION[1]) + r"\s*" + re.escape(CAPTION[0]),
                         prompt):
        out.append(("WARN", "two caption pairs are adjacent with only "
                            "whitespace between them; one on-screen line is "
                            "one pair"))
    return out


def speaker_id_rules(main_body: str, guide: str) -> list[tuple[str, str]]:
    """Is every vocal event attributed to a speaker id?

    vendor_guides/ref_en.md:278 (ref 5.4) STATES it: "Assign `(Sx)` once according to the
    order of actual vocal events in the target video. Reuse the corresponding
    ID at every actual vocal event in `detailed_description`." The same
    paragraph states the one exemption, and states it as a prohibition: verbal
    content that is "only a cue within a directly reused BGM or complete
    soundtrack", produced by no person, character or narrator, takes
    `<Audio N>` as its audible source and you "do not invent an additional
    `(Sx)`".

    base-en STATES NEITHER. Its 4.4 requires a vocalising subject to HAVE a
    stable id and to keep it across shots, and says nothing about repeating
    that id at each vocal event; its two worked examples carry one per line,
    but an example is not a rule (prompting.md, "Four layers"). So this is a
    FAIL on ref2va and a note on the base modes. The asymmetry is the guides',
    not ours, and prompting.md section 12 records it.

    Scoped per shot, not per `<d>`: an id earlier in the same shot satisfies
    the rule. That is what makes a sung passage of consecutive `<d>` lines
    under one attribution pass, and it is deliberately conservative -- two
    speakers alternating inside one shot where only the first is attributed
    reads clean here. It catches the case that shipped: a vocal event whose
    shot names no speaker at all.
    """
    out = []
    if not main_body:
        return out
    bounds = [m.start() for m in re.finditer(r"\[Shot \d+\]", main_body)]
    segments = ([main_body] if not bounds else
                [main_body[a:b] for a, b in
                 zip([0] + bounds, bounds + [len(main_body)])])
    for seg in segments:
        prev_end = 0
        for d in re.finditer(r"<d>", seg):
            before = seg[:d.start()]
            if SPEAKER_ID.search(before):
                prev_end = d.end()
                continue
            # the guide's exemption, scoped to this line's own attribution
            # window so a soundtrack cue elsewhere in the shot cannot excuse
            # an unattributed speaker
            if re.search(r"<Audio \d+>", seg[prev_end:d.start()]):
                prev_end = d.end()
                continue
            head = " ".join(before.split())[-60:]
            if guide == "ref":
                out.append(("FAIL", f"a <d> block has no (Sx) earlier in its "
                                    f"shot, and cites no <Audio N> as its "
                                    f"source: reuse the id at every vocal "
                                    f"event (vendor_guides/ref_en.md:278) ...{head}"))
            else:
                out.append(("note", f"a <d> block has no (Sx) earlier in its "
                                    f"shot. base-en states the id and its "
                                    f"stability, not its reuse per line, so "
                                    f"this is reported and not graded "
                                    f"...{head}"))
            prev_end = d.end()
    return out


def guide_for(inputs: dict) -> str:
    """"ref" when the node wires reference labels, else "base".

    `encoded_references` is the prompt half of the two-node reference path
    (`MiniMaxH3PromptOnReferences`): its references are one link up, and it takes the same format."""
    return "ref" if ("references" in inputs or "encoded_references" in inputs or
                     any(k.startswith(REF_SOCKET_PREFIXES) for k in inputs)) \
        else "base"


def _reference_media(inputs: dict, graph: dict):
    """Socket-shaped media view plus per-image sizing for either surface.

    The typed chain remains the source of order and ownership; this adapter is
    only for older pricing/reporting code whose natural unit is a media link.
    Chain traversal comes from ``reference_order`` so a malformed chain cannot
    be priced as a shorter, apparently valid one.

    The per-image entry is the WHOLE stage-one decision -- policy, upscale and
    short edge together -- because that is where all three now live. This file
    read `size_policy` and never read `allow_upscale`, which was not an
    oversight: `allow_upscale` lived on a node the chain model could not see,
    so it had to be recovered by walking upstream and guessing the shape. It
    is a field on the append node now.
    """
    if "references" not in inputs:
        return inputs, {}, False
    from reference_order import resolve_chain_entries
    link = inputs.get("references")
    if not (isinstance(link, list) and len(link) == 2):
        # `wired_labels` will report the precise chain error during grading.
        return {}, {}, True
    media, image_policies = {}, {}
    counts = {"image": 0, "video": 0, "audio": 0}
    for _nid, append, kind in resolve_chain_entries(graph, str(link[0])):
        append_inputs = append.get("inputs", {})
        index = counts[kind]
        counts[kind] += 1
        if kind == "image":
            key = f"ref_images.ref_image_{index}"
            media[key] = append_inputs.get("image")
            # A widget converted to an input socket carries `[node_id, slot]`,
            # not a value. `int([...])` raised TypeError and killed the whole
            # report, and `bool([...])` is True for any non-empty list -- so a
            # converted `allow_upscale` was silently priced as upscaling, a 4x
            # error with no marker. Widget-to-input conversion is an ordinary
            # frontend action, so both are graphs a user can build. Unresolved
            # values become None and the caller says so.
            absent = []

            def _value(name, default, group=None):
                """Read a widget spelled flat OR as a DynamicCombo member.

                `size_policy` became a DynamicCombo on 2026-08-27, so its
                members are `size_policy.short_edge` and
                `size_policy.allow_upscale` in API form. This read the flat
                names only, so `allow_upscale` fell to its default False and
                every shipped reference graph was priced as though it did not
                upscale -- 2,368 DiT rows against the 9,408 a render packs,
                on the tool whose job is to say whether a graph will fit.

                Missing under BOTH spellings is RECORDED rather than
                defaulted. A silent default is what hid the rename, and this
                file already treats an unreadable value as "not priced"
                rather than as a guess.
                """
                # `dit_short_edge` was `short_edge` until 2026-08-28. An old
                # hand-built graph still carries the old spelling, and pricing
                # it wrong is worse than pricing it -- so the previous name is
                # tried too. `absent` still reports the CURRENT name, because
                # that is what a reader has to go and write.
                aliases = {"dit_short_edge": ("short_edge",)}
                names = (name,) + aliases.get(name, ())
                cands = []
                for nm in names:
                    cands += [f"{group}.{nm}", nm] if group else [nm]
                for candidate in cands:
                    if candidate in append_inputs:
                        raw = append_inputs[candidate]
                        return None if isinstance(raw, list) else raw
                absent.append(name)
                return default

            # The defaults are the node's own since 2026-11-15 (`max`, the
            # release short edge, upscale OFF per sglang #47907, separate 512
            # Qwen view); `allow_upscale` had been True from 2026-09-13 until
            # 2026-11-15.
            size_policy = _value("size_policy", "max")
            if size_policy in ("match", "tiered") and "size_policy" not in absent:
                allow_upscale = size_policy == "tiered"
                short_edge = 2048
            else:
                allow_upscale = _value("allow_upscale", False, group="size_policy")
                # Renamed on the node 2026-08-28; the internal dict key below
                # stays `short_edge` because it is preflight's own.
                short_edge = _value("dit_short_edge", 2048, group="size_policy")
            # `qwen_view` is a DynamicCombo since 2026-08-31, replacing a flat
            # `qwen_short_edge` Int whose 0 meant "shared view". Same rename
            # shape as `size_policy` above, and this reader refused to price
            # rather than default when it hit it -- which is the behaviour the
            # docstring above argues for, working.
            #
            # `shared` carries no size member at all, so reading it as absent
            # would report a defect on a correct graph. It maps to 0, which is
            # still preflight's internal spelling for one shared view.
            qwen_view = _value("qwen_view", None)
            if qwen_view == "shared":
                if "qwen_view" in absent:
                    absent.remove("qwen_view")
                qwen_short_edge = 0
            elif qwen_view is not None:
                # A `separate` view always carries a size, so the schema
                # default is the right fallback rather than None.
                # 512 is `h3_config.REF_QWEN_SHORT_EDGE` and the node's schema
                # default, written as a literal because this reader is
                # deliberately standalone -- same as the 2048 above, which is
                # `REF_IMAGE_SHORT_EDGE`. Inherited, not measured: it rests on
                # one render at one seed.
                qwen_short_edge = _value("qwen_short_edge", 512,
                                         group="qwen_view")
            else:
                # Neither spelling: a hand-built graph that omits the input,
                # or an older one on the flat Int. An omitted `qwen_view` gets
                # the node's default, which since 2026-10-03 is `separate` at
                # 512 (0, one shared view, from 2026-09-13 until then); a flat
                # `qwen_short_edge` still present is read as written.
                #
                # **The default must not be None here.** `_value` returns None
                # for a value WIRED to another node, and `linked` below is
                # computed from exactly that -- so a None default reports an
                # absent input as linked, which is a different defect entirely.
                qwen_short_edge = _value("qwen_short_edge", 512)
            image_policies[key] = {
                "size_policy": size_policy,
                "allow_upscale": (None if allow_upscale is None
                                  else bool(allow_upscale)),
                "short_edge": None if short_edge is None else int(short_edge),
                "qwen_short_edge": (None if qwen_short_edge is None
                                    else int(qwen_short_edge)),
                "linked": [n for n, v in (("size_policy", size_policy),
                                          ("allow_upscale", allow_upscale),
                                          ("short_edge", short_edge),
                                          ("qwen_short_edge", qwen_short_edge))
                           if v is None],
                "absent": absent,
                # The append node's own VAE switch (2026-10-03). Read without
                # `_value`: every graph built before it lacks the key, and
                # absent means on. A wired value cannot be read off the graph
                # and is priced as on.
                "use_vae": (append_inputs.get("use_vae", True)
                            if not isinstance(append_inputs.get("use_vae"), list) else True),
            }
        elif kind == "video":
            if append.get("class_type") in ("MiniMaxH3AppendSpriteTrajectory", "MiniMaxH3AppendCameraTrajectory", "MiniMaxH3SurfelStage"):
                media[f"ref_videos.ref_video_{index}"] = [str(_nid), 1]
            else:
                media[f"ref_videos.ref_video_{index}"] = append_inputs.get("frames")
                soundtrack = append_inputs.get("soundtrack")
                if soundtrack is not None:
                    media[f"ref_video_audios.ref_video_audio_{index}"] = soundtrack
        else:
            media[f"ref_audios.ref_audio_{index}"] = append_inputs.get("audio")
    return media, image_policies, True

VISUAL_MARKERS = {"fully_preserved", "partially_preserved",
                  "attribute_transfer", "weak_reference"}
AUDIO_MARKERS = {"fully_copy", "partially_copy", "reference", "weak_reference"}

# Where ComfyUI actually looks for reference images. Read from start.sh rather
# than assumed: this install runs --input-directory on a share, so the stock
# ComfyUI/input path is empty and a naive resolver reports every reference
# missing.
def _dedupe_paths(dirs: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    out: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def _input_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_in = os.environ.get("H3_INPUT_DIR")
    if env_in:
        dirs.append(Path(env_in).expanduser())
    start = Path.home() / "ComfyUI" / "start.sh"
    if start.exists():
        # findall, not search, and require a path: the flag is documented in a
        # comment block above the real invocation, so the first match is the
        # word "where" from the help text.
        for cand in re.findall(r"--input-directory\s+(\S+)", start.read_text()):
            if cand.startswith(("/", "~", "$")):
                dirs.append(Path(cand).expanduser())
    dirs.append(Path.home() / "ComfyUI" / "input")
    return _dedupe_paths(dirs)


def _output_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_out = os.environ.get("H3_OUTPUT_DIR")
    if env_out:
        dirs.append(Path(env_out).expanduser())
    start = Path.home() / "ComfyUI" / "start.sh"
    if start.exists():
        for cand in re.findall(r"--output-directory\s+(\S+)", start.read_text()):
            if cand.startswith(("/", "~", "$")):
                dirs.append(Path(cand).expanduser())
    dirs.append(Path.home() / "ComfyUI" / "output")
    return _dedupe_paths(dirs)


def resolve_image(name: str) -> Path | None:
    # Mirror ComfyUI folder_paths.annotated_filepath ("<rel> [output]",
    # "<rel> [input]", "<rel> [temp]") so graphs referencing output-dir
    # artifacts directly resolve without copying into the input directory.
    if name.endswith(" [output]"):
        rel = name[:-9]
        search_dirs = _output_dirs()
    elif name.endswith(" [input]"):
        rel = name[:-8]
        search_dirs = _input_dirs()
    elif name.endswith(" [temp]"):
        rel = name[:-7]
        search_dirs = [Path.home() / "ComfyUI" / "temp"]
    else:
        rel = name
        search_dirs = _input_dirs()
    for d in search_dirs:
        p = d / rel
        if p.exists():
            return p
    return None


# ComfyUI resolves `embedding:name` in an H3 prompt through the ordinary
# SD1Tokenizer path (`MiniMaxH3Tokenizer` passes `embedding_size=5120,
# embedding_key="qwen3vl_32b"`, merged upstream in PR #15697). What it does
# with one it cannot find is the reason this grader exists:
# `comfy/sd1_clip.py` logs `warning, embedding:<name> does not exist, ignoring`
# and renders anyway. The render completes, the prompt is quietly missing a
# concept, and nothing in a queued job's output says so.
_EMBEDDING_DIRS: list[Path] | None = None
H3_EMBEDDING_KEY = "qwen3vl_32b"
# The DiffSynth exports name their tensor `weight`; core reads that shape too
# (`bundled_embed` / the `embed_key` fallback), so a file carrying it is
# loadable and must not be reported as broken.
H3_EMBEDDING_ALT_KEY = "weight"
H3_HIDDEN_SIZE = 5120
_EMBEDDING_REF = re.compile(r"embedding:([^\s,.;:!?)\]}\"']+)")


def _embedding_dirs() -> list[Path]:
    """Where ComfyUI would look, deduped and order-preserving.

    `folder_paths` is the authority (it honours extra_model_paths.yaml); the
    literal is the fallback for running this with no ComfyUI on the path, which
    is the state most of this file already tolerates.

    Resolved once and cached. This is called per `embedding:` reference, and an
    earlier version inserted into `sys.path` on every call -- five references
    left five duplicate entries, unbounded across a sweep of every graph.
    """
    global _EMBEDDING_DIRS
    if _EMBEDDING_DIRS is not None:
        return _EMBEDDING_DIRS
    dirs = []
    try:
        comfy_root = str(Path.home() / "ComfyUI")
        if comfy_root not in sys.path:
            sys.path.insert(0, comfy_root)
        import folder_paths
        dirs += [Path(d) for d in folder_paths.get_folder_paths("embeddings")]
    except Exception:
        pass
    dirs.append(Path.home() / "ComfyUI" / "models" / "embeddings")
    seen, out = set(), []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    _EMBEDDING_DIRS = out
    return out


def resolve_embedding(name: str) -> tuple[str, str, int]:
    """(state, detail, token rows) for one `embedding:` reference. Never raises.

    The row count is RETURNED, not recovered from `detail` by regex. It was, and
    that coupled pricing to the wording of a human-readable sentence: reword
    "7 token(s)" and the sequence total silently drops those rows while still
    reporting a number, which is the shape of under-report this file exists to
    stop.

    States are `ok`, `missing`, and `unreadable` -- three, not two, because a
    file that is present but whose header cannot be parsed is a different
    problem from one that is absent, and reporting either as the other sends
    the reader to the wrong place. Core accepts several extensions; the
    reference may also carry a subfolder (`embedding:h3/name`).
    """
    stem = name.strip()
    cands = []
    for d in _embedding_dirs():
        for ext in ("", ".safetensors", ".pt", ".bin"):
            cands.append(d / f"{stem}{ext}")
    hit = next((p for p in cands if p.is_file()), None)
    if hit is None:
        return "missing", (
            f"no file for `embedding:{stem}` under "
            f"{', '.join(str(d) for d in _embedding_dirs())}"), 0
    if hit.suffix != ".safetensors":
        # Only the safetensors header is cheap to read without torch.
        return "unreadable", f"{hit.name} is not safetensors; header not read", 0
    try:
        from safetensors import safe_open
        with safe_open(hit, framework="pt") as f:
            keys = list(f.keys())
            key = next((k for k in (H3_EMBEDDING_KEY, H3_EMBEDDING_ALT_KEY)
                        if k in keys), None)
            if key is None:
                return "unreadable", (
                    f"{hit.name} holds {keys}, neither "
                    f"`{H3_EMBEDDING_KEY}` nor `{H3_EMBEDDING_ALT_KEY}`"), 0
            shape = list(f.get_slice(key).get_shape())
    except Exception as exc:
        return "unreadable", f"{hit.name}: {type(exc).__name__}: {exc}", 0
    if len(shape) != 2 or shape[-1] != H3_HIDDEN_SIZE:
        return "unreadable", (
            f"{hit.name} key `{key}` is {shape}, not "
            f"[tokens, {H3_HIDDEN_SIZE}]"), 0
    return "ok", f"{hit.name} `{key}` {shape[0]} token(s)", int(shape[0])


def embedding_notes(prompt: str) -> list[tuple[str, str]]:
    """Findings for every `embedding:` reference in a prompt."""
    out = []
    for name in _EMBEDDING_REF.findall(prompt or ""):
        state, detail, _rows = resolve_embedding(name)
        if state == "ok":
            out.append(("note", f"embedding:{name} resolves -- {detail}"))
        elif state == "missing":
            # WARN, not FAIL: core does not refuse either, and this file
            # reports rather than blocking. The point is that the render will
            # silently proceed WITHOUT it.
            out.append(("WARN", f"embedding:{name} does not resolve, and "
                                f"ComfyUI will render without it rather than "
                                f"refuse -- {detail}"))
        else:
            out.append(("WARN", f"embedding:{name} present but not gradeable "
                                f"-- {detail}"))
    return out


def embedding_tokens(prompt: str) -> tuple[int, int]:
    """(rows contributed by resolved embeddings, count that did NOT resolve).

    The second half is why this returns a pair: an unresolved reference costs
    zero rows AND drops a concept, and a price that quietly omits both reads as
    a graph that is cheaper than it is.
    """
    rows = unresolved = 0
    for name in _EMBEDDING_REF.findall(prompt or ""):
        state, _detail, got = resolve_embedding(name)
        if state != "ok":
            unresolved += 1
            continue
        rows += got
    return rows, unresolved


def _audio_source(graph: dict, val) -> tuple[dict | None, float | None]:
    """Walk back from a ref-audio socket to the node holding the media.

    Returns (source node, trim duration in seconds). The trim is `None` when
    the socket is fed directly, which is the state this whole grader exists
    to report.
    """
    trim = None
    seen = set()
    while isinstance(val, list) and val and str(val[0]) in graph:
        nid = str(val[0])
        if nid in seen:
            return None, trim          # a cycle cannot ship, but do not hang on one
        seen.add(nid)
        node = graph[nid]
        if node.get("class_type") == "TrimAudioDuration":
            trim = node["inputs"].get("duration")
            val = node["inputs"].get("audio")
            continue
        return node, trim
    return None, trim


def audio_channels(path: Path) -> int | None:
    """Channel count of a media file's first audio stream, via ffprobe.

    Returns None when ffprobe is absent or the file has no audio stream --
    both of which are "cannot tell", not "stereo". The caller must not treat
    a None as a pass.
    """
    import shutil
    import subprocess
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=channels", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=20)
    except Exception:
        return None
    first = out.stdout.strip().splitlines()
    try:
        return int(first[0])
    except (IndexError, ValueError):
        return None


def video_probe(path: Path) -> tuple[int, int] | None:
    """(width, height) of a media file's first video stream, via ffprobe."""
    import shutil
    import subprocess
    exe = shutil.which("ffprobe")
    if exe is None:
        return None
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
            capture_output=True, text=True, timeout=20)
        w, h = out.stdout.strip().splitlines()[0].split("x")
        return int(w), int(h)
    except Exception:
        return None


def _release_qwen_grid(n_raw: int, w: int, h: int):
    """The release's Qwen video grid and rows per temporal block.

    From `reference_geometry.qwen_video_smart_resize`, the function a
    `video_policy="release"` render resizes with, under the bounds in
    `vendor_config/video_preprocessor_config.json`. Until 2026-12-23 this ran
    the installed `transformers` processor instead, and its odd-count rule
    changed upstream (huggingface/transformers #51155) while the versions H3's
    serving pipelines pin kept the old one, so the report drifted from both the
    release and our renders. `check_reference_runtime.py` holds our function to
    `transformers` on even counts, where every version agrees. Returns None
    when it cannot run; the caller then prints "not calculated".

    **`n_raw` is the RAW sampled count, not the repeat-padded one**, and the
    difference is not cosmetic: at 1344x768, 31 gives [16,42,74] (1184x672)
    and 32 gives [16,40,72] (1152x640). Both are 16 temporal blocks; the
    pixel budget divides by the frame count it was handed. ComfyUI's pad-to-
    even happens after sampling and the release never sees it, so passing the
    padded count reproduces a number that is wrong by 8%.
    """
    try:
        cfg = json.loads((_REPO / "vendor_config"
                          / "video_preprocessor_config.json").read_text(encoding="utf-8"))
        _core_minimax_cpu()   # reference_geometry imports comfy_extras
        from reference_geometry import qwen_video_smart_resize
        patch, merge, temporal = (int(cfg[k]) for k in
                                  ("patch_size", "merge_size", "temporal_patch_size"))
        out_h, out_w = qwen_video_smart_resize(
            n_raw, h, w, temporal_factor=temporal, factor=patch * merge,
            min_pixels=int(cfg["size"]["shortest_edge"]),
            max_pixels=int(cfg["size"]["longest_edge"]))
        g = [-(-n_raw // temporal), out_h // patch, out_w // patch]
        return g, g[1] * g[2] // merge ** 2
    except Exception:
        return None


def _encoder_contract_for(ins: dict, graph: dict):
    """The bounds the loaded encoder's own processor will apply, off the graph.

    The preflight sees a graph, not a loaded CLIP, so it walks the `clip`
    link to the loader node. The guarded `MiniMaxH3EncoderLoader` records
    what CORE's own preprocessing will do (`native_encoder_contract`, read
    out of core by introspection), and the pricer uses those bounds for the
    still and video Qwen views. Core's `CLIPLoader` declares nothing and
    comes back `None` with the reason; the pricer then reads the same core
    defaults from source (`_comfy_image_bounds`), so the two paths price
    alike and differ only in what they can say about where the bounds came
    from. The AWQ adapter's loader, which declared an artifact's own
    contract, was deleted with its lane on 2026-09-13.
    """
    link = ins.get("clip")
    if not (isinstance(link, list) and link and str(link[0]) in graph):
        return None, "clip input is not linked, so no encoder contract"
    src = graph[str(link[0])]
    kind = src.get("class_type")
    if kind == "MiniMaxH3EncoderLoader":
        # The static answer is the loader's own derivation, not a restatement
        # of it -- so the preflight prices the same encoder the render uses.
        _core_minimax_cpu()
        import h3_encoder_loader
        contract = h3_encoder_loader.native_encoder_contract()
        return contract, f"encoder contract from ComfyUI's own H3 path ({contract['source']})"
    return None, f"{kind} declares no processor contract; core's defaults apply"


def _comfy_pair_grid(w: int, h: int, max_pixels: int = 12845056):
    """Rows per two-frame block under ComfyUI's per-pair policy.

    Mirrors `process_video_block` (`comfy/text_encoders/minimax.py:35`): round
    to the patch*merge factor, clamp only if over its own per-PAIR max_pixels,
    then merge 2x2. No clip-wide budget exists on this path.
    """
    factor = 16 * 2
    hb = round(h / factor) * factor
    wb = round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        hb = max(factor, math.floor(h / beta / factor) * factor)
        wb = max(factor, math.floor(w / beta / factor) * factor)
    return (wb, hb), (hb // 16) * (wb // 16) // 4


def reference_video_report(
    ins: dict, graph: dict, length, video_policy: str = "native-comfy",
    contract: dict | None = None,
) -> list[str]:
    """Both towers, both policies, per reference video.

    **Why both stages.** A reference video is sized twice and the two sizings
    diverge from the release independently: ComfyUI declines to upscale it for
    the VAE (gap 6), and hands Qwen the same array per two-frame pair where
    the release runs a clip-wide pixel budget over the sampled view. Reporting
    one without the other invites closing the upscale alone, which OVERSHOOTS
    the release rather than matching it -- the `gap-6 only` row exists to make
    that visible before anyone builds it.

    Reports, never refuses, and never guesses: an unreachable source or
    processor prints what could not be computed.
    """
    out = []
    for key, val in sorted(ins.items()):
        if not key.startswith("ref_videos.") or val is None:
            continue
        label = key.split(".")[-1]
        src = graph[str(val[0])] if isinstance(val, list) else None
        src_cls = (src or {}).get("class_type")
        is_synthetic = src_cls in ("MiniMaxH3AppendSpriteTrajectory", "MiniMaxH3AppendCameraTrajectory", "MiniMaxH3SurfelStage")
        syn_len: int | None = None
        syn_use_vae = True
        syn_render_mode: str | None = None
        if is_synthetic:
            s_ins = src.get("inputs", {})
            def_w, def_h = (448, 256) if src_cls in ("MiniMaxH3AppendCameraTrajectory", "MiniMaxH3SurfelStage") else (384, 224)
            cw_raw = s_ins.get("canvas_width", def_w)
            ch_raw = s_ins.get("canvas_height", def_h)
            dims = (
                (max(128, (int(cw_raw) // 32) * 32), max(128, (int(ch_raw) // 32) * 32))
                if not isinstance(cw_raw, list) and not isinstance(ch_raw, list)
                else None
            )
            if src_cls == "MiniMaxH3SurfelStage":
                rm_raw = s_ins.get("render_mode", h3_rules.SURFEL_STAGE_DEFAULTS["render_mode"])
                syn_render_mode = "<linked>" if isinstance(rm_raw, list) else str(rm_raw)
                def_len = int(h3_rules.SURFEL_STAGE_DEFAULTS["length"])
            elif src_cls == "MiniMaxH3AppendCameraTrajectory":
                rm_raw = s_ins.get("render_mode", h3_rules.CAMERA_TRAJECTORY_DEFAULTS["render_mode"])
                syn_render_mode = "<linked>" if isinstance(rm_raw, list) else str(rm_raw)
                def_len = int(h3_rules.CAMERA_TRAJECTORY_DEFAULTS["length"])
            else:
                def_len = int(h3_rules.SPRITE_TRAJECTORY_DEFAULTS["length"])
            raw_len = s_ins.get("length")
            if isinstance(raw_len, int) and not isinstance(raw_len, bool):
                syn_len = int(raw_len)
            elif isinstance(raw_len, list) and len(raw_len) == 2:
                syn_len = _resolved_length(src, graph)
            elif raw_len is None:
                syn_len = def_len
            if s_ins.get("use_vae", True) is False:
                syn_use_vae = False
            mode_tag = f", render_mode={syn_render_mode}" if syn_render_mode is not None else ""
            vae_tag = ", use_vae=False" if not syn_use_vae else ""
            name = f"<{src_cls} node {val[0]}{mode_tag}{vae_tag}>"
        else:
            name = (src or {}).get("inputs", {}).get("video")
            path = resolve_image(name) if isinstance(name, str) else None
            dims = video_probe(path) if path else None
        if dims is None:
            out.append(f"  {label}: source {name!r} not resolved on this box, "
                       f"so neither tower's geometry was calculated")
            continue
        adapt_canvas = _core_minimax_cpu().adapt_canvas
        w, h = dims
        cw, ch = adapt_canvas(w, h)
        comfy_vae = (cw, ch)
        if w * h < cw * ch:                       # gap 6: never upscales
            comfy_vae = (max(32, round(w / 32) * 32), max(32, round(h / 32) * 32))
        rel_vae = comfy_vae if is_synthetic else (cw, ch)

        target_len = int(length) if (isinstance(length, int) and not isinstance(length, bool)) else None
        if is_synthetic and syn_len is not None:
            n = min(syn_len, target_len) if target_len is not None else syn_len
        else:
            n = target_len if target_len is not None else 0
        if n >= 5:
            while n % 17 != 5:
                n -= 1
        else:
            n = 0
        raw = len(range(0, n, 12))
        padded = raw + (raw % 2)
        blocks = padded // 2

        # Core's per-pair budget, read off the guarded loader's contract when
        # the graph wires one (the same introspection the runtime records)
        # and off this file's literal otherwise. Both are core's number; the
        # contract is the one that tracks core.
        pair_kwargs = ({"max_pixels": contract["video_bounds"][1]}
                       if contract and contract.get("video_bounds") else {})
        c_grid, c_per = _comfy_pair_grid(*comfy_vae, **pair_kwargs)
        hyb_grid, hyb_per = _comfy_pair_grid(*rel_vae, **pair_kwargs)
        rel = _release_qwen_grid(raw, *rel_vae) if raw > 0 else None

        out.append(f"  {label}: {name}")
        out.append(f"      source                {w}x{h}")
        if is_synthetic and syn_render_mode is not None:
            out.append(f"      render_mode           {syn_render_mode}")
        if is_synthetic and syn_len is not None and target_len is not None and syn_len != target_len:
            out.append(f"      synthetic length      {syn_len}f (target {target_len}f -> {n}f prepared)")
        comfy_active = video_policy in ("comfy", "native-comfy")
        active_kind = ("native core" if video_policy == "native-comfy"
                       else "local typed policy")
        if is_synthetic and not syn_use_vae:
            out.append("      VAE-prepared          SKIPPED (use_vae=False: encoder only, 0 DiT ref_img rows)")
        else:
            out.append(f"      VAE-prepared, comfy   {comfy_vae[0]}x{comfy_vae[1]}"
                       f"{'   (gap 6: not upscaled)' if comfy_vae != rel_vae else ''}"
                       f"{'   <- ACTIVE (' + active_kind + ')' if comfy_active else ''}")
            out.append(f"      VAE-prepared, release {rel_vae[0]}x{rel_vae[1]}"
                       f"{'   <- ACTIVE (local typed policy)' if video_policy == 'release' else ''}")
        out.append(f"      sampled at 2 fps      {raw} raw -> {padded} emitted "
                   f"({blocks} temporal blocks) from {n} frames")
        out.append(f"      Qwen, comfy           {c_grid[0]}x{c_grid[1]}  "
                   f"{c_per * blocks:>7,} rows"
                   f"{'   <- ACTIVE (' + active_kind + ')' if comfy_active else ''}")
        if rel is None:
            out.append(f"      Qwen, release         NOT CALCULATED -- the release "
                       f"processor or its config could not be reached. No local "
                       f"substitute is offered; the arithmetic was wrong twice.")
        else:
            g, per = rel
            out.append(f"      Qwen, release         {g[2] * 16}x{g[1] * 16}  "
                       f"{per * g[0]:>7,} rows"
                       f"{'   <- ACTIVE (local typed policy)' if video_policy == 'release' else ''}")
        out.append(f"      Qwen, gap-6 only      {hyb_grid[0]}x{hyb_grid[1]}  "
                   f"{hyb_per * blocks:>7,} rows   <- upscale WITHOUT the "
                   f"clip-wide budget")
    return out


def audio_reference_notes(ins: dict, graph: dict, length,
                          typed_boundary: bool = False) -> list[str]:
    """Grade every wired reference-audio socket: trimmed, matched, stereo."""
    out = []
    fps = float(h3_audio_rules.VIDEO_FPS)
    want = (length / fps) if isinstance(length, (int, float)) else None
    for key, val in sorted(ins.items()):
        if not (key.startswith("ref_video_audios.")
                or key.startswith("ref_audios.")) or val is None:
            continue
        label = key.split(".")[-1]
        src, trim = _audio_source(graph, val)
        if typed_boundary:
            duration = f"{want:.2f}s" if want is not None else "the aligned target"
            out.append(
                f"  {label}: typed boundary caps audio to {duration} and "
                f"normalizes mono to stereo before the audio VAE")
        elif trim is None:
            out.append(f"  {label}: WARN reaches the node untrimmed. The "
                       f"reference pipeline caps every reference soundtrack "
                       f"at the generated duration and ComfyUI caps none, at "
                       f"80 rows per second of excess on every step. Wire "
                       f"TrimAudioDuration.")
        elif want is not None and abs(trim - want) > 0.01:
            out.append(f"  {label}: WARN trimmed to {trim:.2f}s but the render "
                       f"is {want:.2f}s ({length} frames at {fps:g} fps). The "
                       f"trim is a baked widget; patching `length` alone "
                       f"leaves it stale.")
        else:
            out.append(f"  {label}: trimmed to {trim:.2f}s, matching the render")

        # The media itself, when it can be reached.
        name = None
        if src is not None:
            si = src.get("inputs", {})
            name = si.get("audio") or si.get("video")
        path = resolve_image(name) if isinstance(name, str) else None
        if path is None:
            out.append(f"  {label}: source not resolved on this box, so its "
                       f"channel count and length were NOT checked")
            continue
        ch = audio_channels(path)
        if ch is None:
            out.append(f"  {label}: {name} -- channel count unreadable "
                       f"(no ffprobe, or no audio stream). NOT a pass.")
        else:
            ch_finding = h3_audio_rules.validate_role_channels(
                ch, label, mode=("typed" if typed_boundary else "native")
            )
            if ch_finding.level == "FAIL":
                out.append(f"  {label}: FAIL {name} -- {ch_finding.message}")
            elif ch_finding.level == "WARN":
                out.append(f"  {label}: WARN {name} -- {ch_finding.message}")
            else:
                out.append(f"  {label}: {name} is {ch}-channel ({ch_finding.message})")
    return out


def image_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def rows(w: int, h: int) -> int:
    """DiT rows for a w x h pixel area: VAE /16, then the DiT's 2x2 patch.

    Kept as a thin local name for the callers that price a canvas rather than a
    reference; it is `reference_geometry.latent_rows` and must stay so. The
    sibling `fit()` was deleted on 2026-08-24 once the reference path stopped
    using it -- a dead copy of shared arithmetic is exactly how the fourth copy
    comes back.
    """
    return (w // 32) * (h // 32)


def split_sections(prompt: str, sections: list[str]) -> dict[str, str]:
    idx = []
    for name in sections:
        m = re.search(rf"^{re.escape(name)}:", prompt, re.M)
        if m:
            idx.append((m.start(), m.end(), name))
    idx.sort()
    out = {}
    for i, (_s, e, name) in enumerate(idx):
        end = idx[i + 1][0] if i + 1 < len(idx) else len(prompt)
        out[name] = prompt[e:end].strip()
    return out


def _resolved_prompt(node: dict, graph: dict) -> str | None:
    """Return an inline prompt or follow a frontend string primitive once.

    ComfyUI's public Ref2VA workflow keeps its prompt in a
    `PrimitiveStringMultiline` node. The API graph therefore hands the
    conditioner a link, not a string. Treating that two-item link as text used
    to crash `split_sections`, so the exact HF workflow could not be
    preflighted even though ComfyUI executes it.
    """
    value = node.get("inputs", {}).get("prompt", "")
    if isinstance(value, list):
        # One follower for every tool: `workflows/prompts.py::_follow` knows a string primitive, a
        # Masked Prompt node and an edit node (whose text is its `original` with its `edits` applied).
        # This function kept its own loop until 2026-11-09 and knew only the first.
        text, _source = prompts._follow(value, graph)
        return text
    return value if isinstance(value, str) else None


def _carrier_inputs(node: dict, graph: dict) -> dict:
    """The inputs a prompt carrier is priced and graded on.

    The prompt half of the two-node reference path (`MiniMaxH3PromptOnReferences`) has only a prompt and a
    link: the references, the canvas, the length and the policies are on the encode node one link up. This
    returns that node's inputs with the carrier's own laid over them, so the rest of this tool reads one
    shape. A link that does not resolve leaves the carrier's inputs as they are.
    """
    ins = node.get("inputs", {}) or {}
    link = ins.get("encoded_references")
    if isinstance(link, list) and len(link) == 2:
        up = graph.get(str(link[0]))
        if isinstance(up, dict) and isinstance(up.get("inputs"), dict):
            return {**up["inputs"], **ins}
    return ins


def text_tokens(prompt: str) -> tuple[int, str]:
    """Token count from ComfyUI's own tokenizer, or an estimate if absent.

    **The special tokens are added, and that is not cosmetic.** The runtime
    tokenizer is `MiniMaxQwenSDTokenizer`, which registers the release's
    `additional_special_tokens` before tokenizing, so each H3 marker is ONE id.
    A plain load of the same directory splits them into pieces instead, and
    this function reported "exact" while being wrong by one token per marker
    part -- 786 against the runtime's 784 on the market ref2va prompt, which
    carries `<d>` and `</d>`.

    Small, and it was still worth fixing: the label said exact, the error is
    silent, and it grows with exactly the prompts this repo is most interested
    in, since a marker scene is mostly markers. Read the list from
    `vendor_config`, never retyped -- it is the release's own declaration.
    """
    try:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(
            Path.home() / "ComfyUI" / "comfy" / "text_encoders" / "qwen25_tokenizer")
        try:
            sys.path.insert(0, str(_REPO))
            import vendor_config
            extra = [t for t in vendor_config.additional_special_tokens()
                     if t not in tk.get_vocab()]
            if extra:
                tk.add_special_tokens({"additional_special_tokens": extra})
        except Exception:
            # Without the release on disk the count is still far better than
            # the word estimate; say so rather than silently claiming exact.
            return len(tk(prompt)["input_ids"]), "exact-, no marker list"
        return len(tk(prompt)["input_ids"]), "exact"
    except Exception:
        return int(len(prompt.split()) * 1.35), "~est"


def _single_frame(node: dict, graph: dict) -> bool:
    """True when this graph renders one frame. Read off the graph, never a name.

    `length` is usually LINKED rather than a literal (the parked image graphs
    carried `['27', 2]`), so a literal-only read misses the graphs that matter.
    Also true when a downstream `MiniMaxH3GuideLatent` node sets `single_frame=True`.
    """
    for n in graph.values():
        if (isinstance(n, dict)
                and n.get("class_type") == "MiniMaxH3GuideLatent"
                and n.get("inputs", {}).get("single_frame") is True):
            return True
    val = node["inputs"].get("length")
    if isinstance(val, int):
        return val == 1
    if isinstance(val, list) and val and str(val[0]) in graph:
        return graph[str(val[0])].get("inputs", {}).get("length") == 1
    return False


def _resolved_length(node: dict, graph: dict) -> int | None:
    """Follow the conditioner's length link to a literal, when observable."""
    value = node.get("inputs", {}).get("length")
    seen = set()
    while isinstance(value, list) and len(value) == 2:
        source_id = str(value[0])
        if source_id in seen or source_id not in graph:
            return None
        seen.add(source_id)
        source = graph[source_id]
        source_inputs = source.get("inputs", {})
        if source.get("class_type") == "ComfyMathExpression":
            # The official H3 frontend workflows convert a duration primitive
            # with this exact public snap expression and link the INT output.
            # Resolve that graph shape without evaluating arbitrary text.
            expression = source_inputs.get("expression", "")
            duration_link = source_inputs.get("values.a")
            if expression != (
                "max(5, round(a * 24)) + "
                "(5 - (max(5, round(a * 24)) % 17)) % 17"
            ) or not (isinstance(duration_link, list) and len(duration_link) == 2):
                return None
            duration_node = graph.get(str(duration_link[0]), {})
            seconds = duration_node.get("inputs", {}).get("value")
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
                return None
            frames = max(5, round(seconds * 24))
            value = frames + (5 - frames % 17) % 17
        else:
            value = source_inputs.get("length")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return h3_rules.snap_length(value)


def _expected_base_alignment(node: dict, graph: dict,
                             shots: list[tuple[str, str]]) -> tuple[str | None, str]:
    """Expected Part One from sockets, final shot, and effective duration."""
    ins = node.get("inputs", {})
    first = ins.get("first_frame") is not None
    last = ins.get("last_frame") is not None
    if not first and not last:
        return "", "T2VA"
    if first and not last:
        return BASE_ALIGNMENT["I2VA"], "I2VA"

    mode = "FL2VA" if first else "L2VA"
    if not shots:
        return None, f"{mode}: no [Shot N] exists to resolve the final shot"
    length = _resolved_length(node, graph)
    if length is None:
        return None, f"{mode}: graph length could not be resolved"
    final_shot = int(shots[-1][0])
    seconds = h3_rules.duration_of(length)
    expected = (BASE_ALIGNMENT[mode]
                .replace("Shot N", f"Shot {final_shot}")
                .replace("S.SS", f"{seconds:.2f}"))
    return expected, mode


def grade(node: dict, graph: dict, stem: str = "") -> list[tuple[str, str]]:
    """Mechanical rules only. Every one is decidable from the prompt + sockets."""
    out = []
    ins = _carrier_inputs(node, graph)
    prompt = _resolved_prompt(node, graph)
    if prompt is None:
        return [("FAIL", "prompt is linked but its string source could not be resolved")]
    guide = guide_for(ins)
    sections = REF_SECTIONS if guide == "ref" else BASE_SECTIONS
    main_field = MAIN_FIELD[guide]
    sec = split_sections(prompt, sections)
    # the graph rides along: an ordered graph keeps its plan in the append
    # chain, where this node's inputs cannot see it
    expected = wired_labels(ins, graph)
    if guide == "base":
        out.append(("note", "graded against base-en (T2VA/I2VA/FL2VA/L2VA): "
                            "three core fields, not ref-en's six"))

    required = list(sections)
    if _audio_sections_optional(graph):
        required = [s for s in required
                    if s not in ("overall_soundscape", "non_diegetic_music")]
        out.append(("note", "no VAEDecodeAudio: the two audio sections are "
                            "not required of this graph"))
    if stem in _STRUCTURE_PROBES:
        out.append(("note", f"{stem} is a structure probe, unstructured on "
                            f"purpose: section rules waived, everything else "
                            f"still graded"))
        required = []
    missing = [s for s in required if s not in sec]
    if missing:
        out.append(("FAIL", f"sections absent: {', '.join(missing)}"))
    else:
        order = [s for s in sections if s in sec]
        pos = [prompt.index(s + ":") for s in order]
        if pos != sorted(pos):
            out.append(("FAIL", "sections are out of the guide's order"))

    named = set(re.findall(r"<(?:Picture|Video|Audio) \d+>", prompt))

    # FL2VA NAMES ITS PICTURES WITHOUT BRACKETS, AND THE GUIDE IS EXPLICIT.
    # `base_en.md:14-31` gives one alignment sentence per task and FL2VA's is
    # the only one of the three that carries no angle brackets and no square
    # brackets: "Picture 1 (from Shot 1) ... Picture 2 (from Shot N)". I2VA and
    # L2VA both bracket, so a rule that demands `<Picture N>` is correct for
    # every keyframe graph EXCEPT the two-frame one.
    #
    # This is the one-implementation trap (`docs/archive/rules_history.md`), caught by a second
    # implementation rather than by reasoning: the rule was written when i2v was
    # the only keyframe graph in the repo, it was right about that graph, and it
    # would have failed the first correct fl2va prompt anybody wrote -- pushing
    # them to bracket the labels and diverge from the string the guide says the
    # mode "always uses".
    #
    # Deliberately narrow. The bare form satisfies the requirement ONLY on a
    # graph wiring BOTH keyframe sockets, and only for `Picture`; `named` is
    # unchanged, so the reverse check below still fails a prompt that mentions a
    # label no socket wires.
    satisfied = set(named)
    if all(ins.get(k) is not None for k in KEYFRAME_SOCKETS):
        satisfied |= {f"<Picture {n}>"
                      for n in re.findall(r"(?<![<\w])Picture (\d+)", prompt)}
    for lab in expected:
        if lab not in satisfied:
            out.append(("FAIL", f"{lab} is wired but the prompt never names it"))
    for lab in sorted(named):
        if lab not in expected:
            out.append(("FAIL", f"prompt names {lab}, which no socket wires"))

    defined = re.findall(r"^(<Subject \d+>|<Audio \d+>|<Video \d+>)",
                         sec.get("subject_definitions", ""), re.M)
    retention = sec.get("retention_analysis", "")
    for lab in defined:
        if lab not in retention:
            out.append(("FAIL", f"{lab} is defined but has no retention line"))
    if SPEAKER_ID.search(retention):
        out.append(("FAIL", "(Sx) speaker id in retention_analysis (vendor_guides/ref_en.md:278)"))

    dd = sec.get(main_field, "")
    for lab in defined:
        if lab.startswith("<Subject") and lab not in dd:
            out.append(("WARN", f"{lab} never cited in {main_field} "
                                f"(vendor_guides/ref_en.md:231)"))

    for m in re.finditer(r"<d>(.*?)</d>", prompt, re.S):
        if not re.match(r"\s*\[[A-Z][a-z]+\]", m.group(1)):
            out.append(("FAIL", "a <d> block has no [Language] tag"))
    for s, body in sec.items():
        if s != main_field and "<d>" in body:
            out.append(("FAIL", f"<d> appears in {s}; it belongs only in "
                                f"{main_field}"))
    out.extend(speaker_id_rules(dd, guide))
    out.extend(marker_rules(prompt, dd))
    out.extend(embedding_notes(prompt))

    # STOP EACH SHOT'S BODY AT THE NEXT SHOT HEADER, not at end of line. The
    # guides put the whole description in ONE unbroken paragraph with
    # `[Shot 2]` running inline (base-en's own worked examples do this), so a
    # greedy `[^\n]*` swallowed every later header and `findall` returned a
    # SINGLE pair for a multi-shot prompt. `shots[-1][0]` was then "1" whatever
    # the prompt actually ended on, and `_expected_base_alignment` demanded
    # `from Shot 1` -- telling an author to write a guide-violating line.
    #
    # It bit nothing shipped because every shipped fl2va and l2va prompt is one
    # shot, and the t2va path returns before reading `shots` at all. Found
    # 2026-09-01 writing the first multi-shot keyframe examples.
    shots = re.findall(SHOT_HEADER_RE, dd)
    # OWNER RULE since 2026-09-18: NO shot header carries a timestamp; a time is
    # written only to split action INSIDE one shot. `header_problems` decides it
    # (and a malformed header). The rules below still run on whatever stamps a
    # prompt has, so they guard the mid-shot times.
    for msg in header_problems(dd):
        out.append(("FAIL", msg))
    stamps = [int(a) * 60 + float(b) for a, b in CLOCK_STAMP.findall(dd)]
    if stamps != sorted(stamps):
        out.append(("FAIL", "cut timestamps are not strictly increasing"))
    length = node["inputs"].get("length")
    if isinstance(length, int) and stamps:
        dur = h3_rules.duration_of(h3_rules.snap_length(length))
        late = [s for s in stamps if s >= dur]
        if late:
            out.append(("FAIL", f"cut at {late[0]:.3f}s is past the clip's "
                                f"{dur:.3f}s"))

    for line in retention.splitlines():
        mk = re.findall(r"\b(" + "|".join(VISUAL_MARKERS | AUDIO_MARKERS) + r")\b", line)
        is_audio = line.startswith("<Audio")
        for k in mk:
            if is_audio and k not in AUDIO_MARKERS:
                out.append(("FAIL", f"visual marker '{k}' on an audio label"))
            if not is_audio and k not in VISUAL_MARKERS:
                out.append(("FAIL", f"audio marker '{k}' on a visual label"))

    # The 350-500 budget is vendor_guides/ref_en.md:242 and has no counterpart in base-en,
    # so it is NOT applied to a base-format prompt. Applying it there would be
    # inventing a rule -- the mirror image of inventing an exemption, and the
    # same defect. Within ref_en.md:242 itself, two exemptions are stated explicitly:
    # (1) video-editing descriptions scale with source complexity (exempt from the full
    # range), and (2) dialogue- or lyric-bearing (<d>...</d>) content prioritizes fitting
    # the complete spoken/sung timeline rather than mechanically reaching the 350-word
    # floor (the > 500 bloat ceiling still applies).
    if dd and guide == "ref":
        n = len(dd.split())
        editing = "video editing" in sec.get("summary", "").lower()
        has_dialogue = bool(re.search(r"<d>.*?</d>", dd, re.S))
        if not editing and ((n < 350 and not has_dialogue) or n > 500):
            if n < 350:
                out.append(("WARN", f"detailed_description is {n} words; the guide "
                                    f"asks 350-500 for generation tasks "
                                    f"(non-dialogue, vendor_guides/ref_en.md:242)"))
            else:
                out.append(("WARN", f"detailed_description is {n} words (> 500 ceiling); "
                                    f"the guide asks 350-500 for generation tasks "
                                    f"(vendor_guides/ref_en.md:242)"))
            # A single frame deviates from that deliberately, and the warning
            # STAYS -- annotated, not suppressed. The distinction matters and
            # is worth keeping straight: the audio sections are exempted above
            # because they are structurally impossible (no decoder, nothing to
            # describe), whereas a word budget is perfectly possible on a still
            # and has simply been judged wrong for it. The guide exempts
            # editing tasks and dialogue-dense timelines, and says nothing about
            # stills, so silencing this on stills would be inventing an exemption
            # -- the exact move this repo criticised the third-party prompt pack
            # for. Annotating keeps the signal honest without crying wolf.
            if _single_frame(node, graph):
                out.append(("note", "single frame: the image path deviates "
                                    "here on purpose (a still has no shot "
                                    "timing, camera-over-time or chronology "
                                    "to describe) -- deliberate, not an "
                                    "oversight. That path is PARKED and ships "
                                    "no graphs; see docs/image/h3_image_editing.md"))

    # base-en's Part One. The exact instruction is parsed from the guide, then
    # its N and S.SS placeholders are resolved from this graph. Presence alone
    # was not a control: an FL2VA graph carrying I2VA's sentence still named a
    # Picture and passed. That wrong sentence existed in `scene_prompt()` on
    # 2026-08-23, staged for the first caller that would have used it (the
    # function never had one and was deleted on 2026-10-01).
    if guide == "base" and main_field in sec:
        preamble = prompt[:prompt.index(main_field + ":")].strip()
        kf = [k for k in KEYFRAME_SOCKETS if ins.get(k) is not None]
        if kf and not preamble:
            out.append(("FAIL", f"{'/'.join(kf)} wired but the prompt has no "
                                f"alignment instruction before "
                                f"{main_field} (vendor_guides/base_en.md:19-31)"))
        elif kf and "Picture" not in preamble:
            out.append(("FAIL", "the opening instruction names no Picture "
                                "(vendor_guides/base_en.md:19-31)"))
        elif not kf and preamble:
            out.append(("FAIL", "T2VA begins directly with the core fields, "
                                "but this prompt opens with "
                                f"{preamble.splitlines()[0][:60]!r} "
                                "(vendor_guides/base_en.md:14)"))
        else:
            expected_alignment, mode = _expected_base_alignment(
                node, graph, shots)
            if expected_alignment is None:
                out.append(("FAIL", mode))
            elif preamble != expected_alignment:
                out.append(("FAIL", f"{mode} alignment instruction differs "
                                    "from the release guide after resolving "
                                    "Shot N and S.SS"))
    return out


def reference_rows_reach_the_dit(inputs: dict) -> bool:
    """Whether the conditioner will build reference-latent rows at all.

    Both conditioners take `vae` as optional -- core's since ComfyUI PR
    16065, ours since 0.99.33 -- and a graph that names no `vae` presents
    every still and video to the text encoder only, building no block.
    Read off the graph, the way the node reads it: an absent key, not a
    null. `audio_vae` gates audio blocks alone, and this file prices no
    audio reference rows, so it is not consulted here.
    """
    return "vae" in inputs


def price(node: dict, graph: dict) -> list[str]:
    ins = _carrier_inputs(node, graph)
    media_ins, image_policies, typed_references = _reference_media(ins, graph)
    rows_reach_dit = reference_rows_reach_the_dit(ins)
    # Stage two is a property of the conditioner, not of any one reference.
    image_policy = ins.get("image_policy", "comfy") if typed_references else "comfy"
    if isinstance(image_policy, list):
        image_policy = "comfy"
    w, h = ins.get("width"), ins.get("height")
    length = ins.get("length")
    lines = []
    # The bounds the loaded encoder's own processor applies to the Qwen
    # views, and the graph says which loader that is. Resolved once here and
    # used for both the still and the video stage. Printed only when a
    # loader declares them, so a core `CLIPLoader` graph reads as before.
    contract, contract_note = (_encoder_contract_for(ins, graph)
                               if typed_references else (None, None))
    if contract is not None:
        lines.append(f"  qwen views priced under the {contract_note}")
    # An input that is LINKED carries a list, not a literal, and the link is
    # what executes. Follow it to the source node rather than guessing which
    # node feeds it: assuming MiniMaxH3Resolution AND assuming its `wide` shape
    # made every 1024x768 video-reference arm silently unpriceable -- the most
    # OOM-prone graphs in the repo, reporting "cannot price" instead of a
    # number. Read the shape widget to pick the resolution key.
    def follow(val):
        if isinstance(val, int):
            return val, None
        if isinstance(val, list) and val and str(val[0]) in graph:
            return None, graph[str(val[0])]
        return None, None

    srcs = {}
    for field in ("width", "height", "length"):
        lit, src = follow(ins.get(field))
        if lit is None and src is not None:
            srcs[field] = src
    if srcs:
        src = next(iter(srcs.values()))
        si = src.get("inputs", {})
        shape = si.get("shape")
        res = si.get(f"shape.{shape}_resolution") if shape else None
        m = re.match(r"(\d+)x(\d+)", (res or "").strip())
        if m:
            w, h = int(m.group(1)), int(m.group(2))
        if not isinstance(length, int):
            length = si.get("length", length)
        lines.append(f"  (canvas/length followed to "
                     f"{src.get('class_type')}, shape={shape})")
    if not all(isinstance(v, int) for v in (w, h, length)):
        return ["  cannot price: canvas or length not resolvable statically"]

    is_single_frame = _single_frame(node, graph)
    if is_single_frame:
        length = 1
    snapped = 1 if is_single_frame else h3_rules.snap_length(length)
    # frames -> latent frames. Reproduced from `video_latent_t` at
    # `comfy_extras/nodes_minimax_h3.py:40`, cited because the intuitive guess
    # is wrong in the dangerous direction: assuming 4x temporal compression
    # gives 91 latent steps at 362 frames against the real 107, an 18%
    # under-count that makes an OOM-prone arm look affordable.
    #
    # **The `<= 1` branch is NOT core's.** Core returns 2 for any frame_count
    # <= 5, because it clamps to a 5-frame floor and never sees 1. The pack's
    # shim lifted that floor and asserted `video_latent_t(1) == 1` as its own
    # retirement condition; it is parked (`archive/single_frame.py`,
    # 2026-08-27) along with the length=1 graphs it served, so no SHIPPED graph
    # reaches this branch today. It stays because this tool reads whatever path
    # it is handed -- an archived graph, a hand-built one, a patched core --
    # and copying core's function verbatim would price a one-frame graph at
    # double.
    latent_t = 1 if snapped <= 1 else (snapped - 5) // 17 * 5 + 2
    per_frame = rows(w, h)
    video = latent_t * per_frame
    lines.append(f"  video     {video:>8,}  ({latent_t} latent frames x "
                 f"{per_frame:,}/frame at {w}x{h}, {snapped} frames)")

    ref_total = 0
    qwen_total = 0
    qwen_priced = qwen_refs = 0
    for key, link in media_ins.items():
        if not key.startswith("ref_images.") or not isinstance(link, list):
            continue
        policy = image_policies.get(key)
        src = graph.get(link[0], {})
        # Core sizes an unmanaged reference on its own, and it clamps with
        # min(1.0, ...) in BOTH modes (comfy_extras/nodes_minimax_h3.py:297-301),
        # so it never enlarges. Defaulting upscale True here priced a
        # hand-built graph as if a small reference were raised to 2048, which
        # over-counts its rows by the square of the scale it never gets. Found
        # 2026-08-21 against the core source.
        upscale, short_edge = False, 2048
        if policy is None:
            size_mode = ins.get("ref_image_size", "match")
        else:
            if policy["linked"]:
                lines.append(
                    f"  {key}: {', '.join(policy['linked'])} is wired to an "
                    f"input socket, so its value is not in the graph. This "
                    f"reference was NOT priced.")
                continue
            if policy.get("absent"):
                lines.append(
                    f"  {key}: {', '.join(policy['absent'])} is on neither the "
                    f"flat nor the size_policy.* spelling, so this node's "
                    f"schema is not one this reader knows. This reference was "
                    f"NOT priced -- pricing it against a default is how the "
                    f"DynamicCombo rename went unnoticed.")
                continue
            # The typed append owns all three since the fit fold.
            size_mode = policy["size_policy"]
            upscale = policy["allow_upscale"]
            short_edge = policy["short_edge"]
        fname = src.get("inputs", {}).get("image")
        if not fname:
            lines.append(f"  {key}: source not statically resolvable")
            continue
        p = resolve_image(fname)
        if p is None:
            lines.append(f"  {key}: {fname} NOT FOUND in the input dirs")
            continue
        wh = image_size(p)
        if wh is None:
            lines.append(f"  {key}: {fname} unreadable")
            continue
        iw, ih = wh
        # The shared implementation, not a fourth copy of the arithmetic. This
        # file carried its own until 2026-08-24, which is precisely where a
        # divergence would mislead: preflight exists to price what you are
        # about to render, so a copy that disagrees with the node reports a
        # sequence length nobody will get. Imported lazily, the same way this
        # file already reaches `reference_order` and core.
        _core_minimax_cpu()   # puts ComfyUI on sys.path, CPU-forced
        from reference_geometry import (fit_reference_image, latent_rows,
                                        qwen_image_size)
        tw, th = fit_reference_image(
            iw, ih, size_policy=size_mode, short_edge=short_edge,
            allow_upscale=upscale, canvas_w=w, canvas_h=h)
        # The Qwen view. 0 (or an unmanaged/legacy reference) means the
        # encoder sees the VAE tensor; N means a separate view of the SOURCE
        # at an N short edge for the encoder alone, the VAE keeping stage one.
        qwen_edge = (policy or {}).get("qwen_short_edge") or 0
        qwen_w, qwen_h = (tw, th)
        # Stage two. With no Qwen view of its own, the conditioner applies the
        # selected still policy BEFORE the VAE, so under `release` the
        # geometry the DiT gets is not the role size. Omitting this
        # over-priced a stage-two graph by more than 10x (under the since
        # closed `encoder` policy), on the tool whose job is to price the
        # sequence. With a Qwen view the VAE keeps the role size and stage
        # two shapes the Qwen view only.
        if qwen_edge:
            qwen_w, qwen_h = _qwen_view_size(iw, ih, qwen_edge)
        if image_policy != "comfy":
            try:
                if qwen_edge:
                    qwen_w, qwen_h = qwen_image_size(qwen_w, qwen_h, image_policy)
                else:
                    tw, th = qwen_image_size(tw, th, image_policy)
                    qwen_w, qwen_h = tw, th
            except Exception as exc:
                lines.append(f"  {key}: could not apply image_policy="
                             f"{image_policy!r} ({exc}); priced at the role size")
        scale = tw / iw
        # Priced at the VAE view even when no VAE is wired, so the line still
        # says what the still WOULD cost; the count is what the DiT gets.
        still_uses_vae = bool((policy or {}).get("use_vae", True))
        r = latent_rows(tw, th) if rows_reach_dit and still_uses_vae else 0
        ref_total += r
        bound_notes = (_vision_bound_warnings(key, tw, th)
                       if image_policy == "comfy" and not qwen_edge else [])
        if policy is None:
            note = "  (unmanaged: core clamps, never upscales)"
        elif scale == 1.0:
            note = "  (sizing was a no-op)"
        else:
            note = ""
        if image_policy != "comfy":
            note += f"  (image_policy={image_policy})"
        if not rows_reach_dit:
            note += (f"  (encoder only: no video VAE wired, "
                     f"{latent_rows(tw, th):,} rows NOT built)")
        lines.append(f"  ref image {r:>8,}  {fname} {iw}x{ih} -> {tw}x{th}"
                     f"{note}")
        # The encoder's own processor applies its bounds to whatever it is
        # handed, so the Qwen rows are priced under the loaded encoder's
        # contract when the graph declares one and under Comfy's defaults
        # otherwise -- for every image_policy, `comfy` included.
        qwen_refs += 1
        priced = _qwen_tokens(qwen_w, qwen_h, contract)
        if priced is None:
            lines.append(f"      qwen view {qwen_w}x{qwen_h}: tokens NOT CALCULATED "
                         f"(the stage-two bounds could not be read)")
        else:
            pw, ph, tokens, owner = priced
            qwen_total += tokens
            qwen_priced += 1
            clamp = (f"  <- clamped by the {owner} bounds"
                     if (pw, ph) != (qwen_w, qwen_h) else "")
            view = (f"qwen_short_edge={qwen_edge}" if qwen_edge
                    else "same tensor as the VAE view")
            lines.append(f"      qwen view {qwen_w}x{qwen_h} -> {pw}x{ph}  "
                         f"{tokens:>7,} tokens  ({view}){clamp}")
        lines.extend(bound_notes)
    if ref_total:
        lines.append(f"  refs      {ref_total:>8,}  total DiT reference rows")
    elif media_ins and not rows_reach_dit:
        lines.append("  refs             0  total DiT reference rows "
                     "(encoder only: no video VAE wired)")
    if qwen_total:
        lines.append(f"  qwen      {qwen_total:>8,}  total reference tokens in the "
                     f"text segment, before the prompt")

    # Say what is NOT counted, loudly. A reference video is the most expensive
    # input in the model -- 52,020 rows for one 960x544 clip at 345 frames,
    # measured -- and it arrives as an IMAGE batch whose frame count is not
    # knowable from the graph. Omitting it silently would make a number that
    # reads as clearance, which is the failure mode this whole file exists for.
    unpriced = []
    for kind_, prefix in (("video", "ref_videos."),
                          ("video soundtrack", "ref_video_audios."),
                          ("audio", "ref_audios.")):
        n = sum(1 for k, v in media_ins.items()
                if k.startswith(prefix) and v is not None)
        if n:
            unpriced.append(f"{n} {kind_}")
    if unpriced:
        lines.append(f"  NOT COUNTED: {', '.join(unpriced)} reference(s). A "
                     f"video reference alone measured 52,020 rows at 960x544 / "
                     f"345f, so the total below is a FLOOR, not a budget.")
    video_policy = (ins.get("video_policy", "comfy") if typed_references
                    else "native-comfy")
    if isinstance(video_policy, list):
        video_policy = "comfy"
    lines.extend(reference_video_report(
        media_ins, graph, length, video_policy=video_policy,
        contract=contract))
    lines.extend(audio_reference_notes(
        media_ins, graph, length, typed_boundary=typed_references))

    # Resolved, not read raw: a prompt linked from another node is a two-item list here, and a pattern
    # run over a list is a crash. An unresolvable link prices as an empty text, and `grade` has already
    # reported it.
    prompt = _resolved_prompt(node, graph) or ""
    # The `embedding:name` literal is REPLACED by the embedding's rows, not
    # tokenized alongside them (`comfy/sd1_clip.py` drops the reference and
    # splices the tensor in its place). Counting the raw prompt and then adding
    # the rows charges for both, contradicting the citation below. Strip the
    # literals first, then add the rows they stand for.
    tt, kind = text_tokens(_EMBEDDING_REF.sub("", prompt))
    # The vision blocks in the TEXT segment are the QWEN view, not the DiT
    # reference rows. Those two are equal only while `qwen_short_edge` is 0 --
    # which was every graph ever shipped, because under the v1 encoder's
    # snapshot bounds the knob could not do anything. v2 (2026-08-27) made it
    # live, and this line still read `ref_total`, so the `qwen` line above
    # honoured the knob while the TOTAL ignored it: at a 512 short edge on two
    # upscaled references they differ by 8,816 tokens and the total did not
    # move. A pricing tool that cannot see the one input that reduces the
    # segment is worse than none, because it reads as evidence the knob is inert.
    #
    # Falls back to `ref_total` only when a reference could not be priced at
    # all, and says so rather than quietly reporting a smaller number.
    qwen_incomplete = qwen_refs and qwen_priced < qwen_refs
    twin = (ref_total if qwen_incomplete else qwen_total)
    twin = twin + 100 if twin else 0
    lines.append(f"  text      {tt:>8,}  prompt tokens ({kind})"
                 + (f" + ~{twin:,} vision blocks" if twin else "")
                 + ("  (vision blocks fell back to the DiT row count: a "
                    "reference could not be priced)" if qwen_incomplete else ""))

    # A resolved `embedding:` reference is expanded into the sequence one row
    # per token by `comfy/sd1_clip.py` (`emb.view(1, -1, D)`, then
    # `index += emb_shape - 1`), so it is real width, not a single token
    # standing in for a file.
    emb_rows, emb_unresolved = embedding_tokens(prompt)
    if emb_rows:
        lines.append(f"  embed     {emb_rows:>8,}  rows from resolved "
                     f"`embedding:` reference(s)")
    if emb_unresolved:
        lines.append(f"  NOT COUNTED: {emb_unresolved} `embedding:` "
                     f"reference(s) did not resolve. ComfyUI drops them and "
                     f"renders, so the total below is the price of a prompt "
                     f"missing them -- see the WARN above.")

    # Target audio, omitted entirely until 2026-08-16 and worth 1,206 rows at
    # 362 frames. `PackedLayout` appends it unconditionally between the
    # references and the video -- "target audio then target video, always the
    # last two segments" (`comfy/ldm/minimax/model.py:390-391`) -- so every
    # graph carries it whether or not a soundtrack is wired.
    #
    # Measured against the real layout via `bench/count_packed_rows.py`: this
    # file reported 97,394 for h3_probe_capture_ref3 where the sequence is
    # 98,524. The 1,130 gap is this segment (-1,206) net of the vision-block
    # estimate running 76 high. **The omission ran in the under-pricing
    # direction**, which is the one that matters for a tool whose output is
    # read as headroom before an OOM-prone render.
    # `snapped` is the resolved frame count, the same one the video line
    # prints. Deriving audio from it rather than from the raw `length` input
    # matters: `length` is often a link, and the snap to the 17k+5 grid is what
    # the model actually runs.
    # Imported when ComfyUI is reachable, and NOT restated when it is not.
    # This file's whole premise is that it runs with no CUDA, no model and no
    # server, so ComfyUI's root is not on its path by default -- the import is
    # attempted with the root added, and a failure downgrades the total rather
    # than inventing a rule. `latent_t` above is restated inline and carries a
    # comment defending it; a second inlined rule is a second thing to drift.
    audio_rows = 0
    try:
        # insert(0), not append: `comfy_extras.nodes_minimax_h3` does a bare
        # `import nodes`, and this repo's own `nodes.py` is already on the path
        # at position 0 (line 73). Appending leaves ours winning and the import
        # dies on a relative import -- which is exactly what happened on the
        # first attempt here. Safe to put ComfyUI first: every module this file
        # imports from the repo is already bound by now.
        if is_single_frame:
            audio_rows = 4
        else:
            audio_rows = _core_minimax_cpu().temporal_shape(snapped)[2] * 2
    except Exception:
        lines.append("  NOT COUNTED: target audio rows -- ComfyUI is not "
                     "importable from here, so `temporal_shape` could not be "
                     "read. That segment is ~1,206 rows at 362 frames and is "
                     "always present, so the total below is short by about "
                     "that much.")
    if audio_rows:
        lines.append(f"  audio     {audio_rows:>8,}  target audio rows "
                     f"(always present, soundtrack or not)")

    total = video + ref_total + tt + twin + audio_rows + emb_rows
    lines.append(f"  TOTAL    ~{total:>8,}  packed sequence")
    lines.append("")
    # These three rows used to sit here under "for judgement not prediction",
    # directly beneath the computed TOTAL, and the layout defeated the label.
    # On 2026-08-28 a 117,770-token arm was read against them as comfortable --
    # below the only OOM row, just under a LARGER row that had used 17.8 GiB --
    # and it OOMed. The rows are also non-monotonic (78k cost MORE than 124k),
    # so there was never a curve to interpolate; three ascending token counts
    # with a trailing OOM merely looked like one.
    lines.append("  peak memory is NOT a function of sequence length, so this")
    lines.append("  section predicts NOTHING about the graph above:")
    lines.append("    78,019 tok (2 img refs + 1 video ref, 124f)  ->  21,938 MiB")
    lines.append("   ~124,000 tok (2 img refs upscaled, 362f)      ->  17,840 MiB")
    lines.append("   182,092 tok (imgs at max + video ref, 345f)   ->  OOM")
    lines.append("    117,770 tok (1 img ref upscaled, 362f)       ->  BOTH:")
    lines.append("      OOMed applying a PDD LoRA onto a model loaded without")
    lines.append("      one, then succeeded on retry once one was resident.")
    lines.append("  Note rows 1 and 2: MORE tokens, LESS memory. What actually")
    lines.append("  moves the peak is resident weights and what ran before --")
    lines.append("  a PDD LoRA adds ~1.0 GiB, and applying it is a transition")
    lines.append("  cost the steady state does not show.")
    lines.append("  data/results/2026-08-28_pdd_ref2va_memory_marginality.json")
    return lines


# --- attention chain ------------------------------------------------------
#
# This is the ONE section that runs on a UI-format graph too, and the reason is
# the defect it was written for. On 2026-08-18 a hand-built r2v graph carried an
# ACTIVE `SolAttnMiniMax` whose MODEL output went nowhere: `SageChainAssert`
# took its model straight from the sage node, so ComfyUI -- which seeds
# execution from output nodes and walks backwards -- never ran the Sol node at
# all. The render was dense and looked entirely normal. Measured against the
# same graph with the chain closed, the orphan cost 1.54x on the sampler.
#
# Nothing could have caught it. Every graph-walking check goes through
# `graph_paths()`, which covers only what `GRAPH_DIRS` names; the graph lived
# outside it. And no *node* can see it either: an orphaned node is
# never executed, so there is no runtime moment at which to complain. It is a
# graph-topology defect and a static reader is the only thing that can see it.
#
# The discriminator is `mode`, not presence. Disabling Sol deliberately is done
# by bypassing it (`mode=4`), which is what `build_workflows.py` emits for the
# capture probe and what the UI writes when you press Ctrl-B. An ACTIVE node
# wired to nothing is not a decision anyone makes on purpose, so that is the
# only state reported as a defect. Muted and bypassed are reported as-is.
# `MiniMaxH3SolAttn` is ours since 2026-08-30 and was ABSENT here until
# 2026-08-31, so the active-but-unwired report could not fire on the node
# every shipped graph now carries. The vendored id stays: saved graphs
# predating the switch still wire it.
# `MiniMaxH3Sol` since the redesign (2026-09-27). Core's `BlockSparseAttention`
# since 2026-12-15, when Spark-Attn took Sol's slot on the graphs
# `h3_config.spark_replaces_sol` admits: without it here an unwired Spark node
# could not be reported, the gap the 2026-08-31 line above records for Sol.
ATTN_NODES = ("MiniMaxH3SageAttention", "SolAttnMiniMax", "MiniMaxH3SolAttn", "MiniMaxH3Sol",
              "BlockSparseAttention")
_OUTPUT_TYPES = {"VHS_VideoCombine", "SaveImage", "PreviewImage", "SaveAudio",
                 "SaveAnimatedWEBP", "SaveWEBM", "SaveVideo", "PreviewAny"}


def _reachable_from_outputs(graph):
    """Node ids that feed an output node, for either graph format.

    Reachability, not presence. `docs/ops/evidence.md` records a capture whose
    provenance field reported Sol-free by asking whether the node existed; the
    node existed and was orphaned, so the field read the situation backwards.
    """
    if isinstance(graph.get("nodes"), list):
        nodes = {n["id"]: n for n in graph["nodes"]}
        edges = {}
        for link in graph.get("links", []):
            if isinstance(link, list) and len(link) >= 5:
                edges.setdefault(link[3], set()).add(link[1])
        seeds = [i for i, n in nodes.items() if n.get("type") in _OUTPUT_TYPES]
    else:
        nodes = {i: n for i, n in graph.items() if isinstance(n, dict)}
        edges = {}
        for i, n in nodes.items():
            for val in (n.get("inputs") or {}).values():
                if isinstance(val, list) and len(val) == 2:
                    edges.setdefault(i, set()).add(str(val[0]))
        seeds = [i for i, n in nodes.items()
                 if n.get("class_type") in _OUTPUT_TYPES]
    seen, stack = set(), list(seeds)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(edges.get(cur, ()))
    return seen


def attention_chain(graph):
    """`[(node_type, state, detail)]` for each attention node in the graph.

    States: `live`, `orphaned`, `bypassed`, `muted`, `absent`.
    """
    live_ids = _reachable_from_outputs(graph)
    is_ui = isinstance(graph.get("nodes"), list)
    if is_ui:
        found = {}
        for n in graph["nodes"]:
            found.setdefault(n.get("type"), []).append(n)
    else:
        found = {}
        for i, n in graph.items():
            if isinstance(n, dict):
                found.setdefault(n.get("class_type"), []).append((i, n))

    out = []
    for want in ATTN_NODES:
        got = found.get(want, [])
        if not got:
            out.append((want, "absent", ""))
            continue
        for item in got:
            if is_ui:
                nid, mode = item["id"], item.get("mode", 0)
                if mode == 4:
                    out.append((want, "bypassed", f"node {nid}, mode=4"))
                elif mode == 2:
                    out.append((want, "muted", f"node {nid}, mode=2"))
                elif nid in live_ids:
                    out.append((want, "live", f"node {nid}"))
                else:
                    out.append((want, "orphaned", f"node {nid}"))
            else:
                nid, _node = item
                out.append((want, "live" if nid in live_ids else "orphaned",
                            f"node {nid}"))
    return out


def report_attention_chain(graph):
    lines = ["  attention chain:"]
    defect = False
    for name, state, detail in attention_chain(graph):
        suffix = f"  ({detail})" if detail else ""
        if state == "orphaned":
            defect = True
            lines.append(
                f"    DEFECT  {name} is ACTIVE but nothing consumes its "
                f"MODEL output{suffix}. ComfyUI walks backwards from the "
                f"output nodes, so this node never executes and its patch "
                f"never reaches the sampler. To disable it on purpose, "
                f"bypass it (Ctrl-B) instead -- that is what the shipped "
                f"graphs do.")
        else:
            lines.append(f"    {state:<9}{name}{suffix}")
    if not defect:
        pass
    return lines



# ComfyUI's smart-resize bounds, read from source rather than restated, so this
# goes stale loudly if the shared helper's defaults ever move. They are the
# signature defaults of `process_qwen2vl_images` and of `process_video_block`;
# nothing in the H3 path overrides them. `docs/core/h3_references.md` owns the
# comparison against what the release declares.
_COMFY_BOUND_RE = re.compile(
    r"min_pixels\s*[:=]\s*int\s*=\s*(\d+)|min_pixels\s*=\s*(\d+)")


def _comfy_image_bounds():
    """(min_pixels, max_pixels) as ComfyUI's shared helper defaults them.

    Returns None when the source cannot be read. A caller that treats that as
    "no problem found" would be reporting silence as clearance, which is the
    failure this whole file exists to avoid, so the caller says so instead.
    """
    for rel in ("comfy/text_encoders/qwen_vl.py",):
        # Same root the prompt-guide reader below resolves, and computed rather
        # than written down: this file is committed and a machine's layout is
        # not a property of the project.
        path = Path.home() / "ComfyUI" / rel
        if not path.exists():
            continue
        text = path.read_text()
        lo = re.search(r"min_pixels:\s*int\s*=\s*(\d+)", text)
        hi = re.search(r"max_pixels:\s*int\s*=\s*(\d+)", text)
        if lo and hi:
            return int(lo.group(1)), int(hi.group(1))
    return None


def _qwen_view_size(source_w: int, source_h: int, qwen_short_edge: int):
    """The conditioner's own view: the shared implementation, imported."""
    _core_minimax_cpu()
    from reference_geometry import snap_to_multiple
    scale = qwen_short_edge / min(source_w, source_h)
    return snap_to_multiple(source_w, scale), snap_to_multiple(source_h, scale)


def _qwen_tokens(w: int, h: int, contract):
    """`(w, h, merged_tokens, owner)` after the encoder's own bounds, or None.

    The encoder's processor applies its bounds to whatever it is handed, for
    every `image_policy`. Under a contract the graph's loader declares
    (`_encoder_contract_for`) those are its `image_bounds` and
    `image_geometry`; with none, Comfy's shared helper defaults read from
    source, which is what a core-loaded CLIP applies. Executed through the
    processor's own `smart_resize` -- the same call `reference_geometry
    .qwen_image_size` makes for the `release` policy -- not modelled. A
    contract whose ceiling is under the Qwen view is where a large view
    collapses back, which is the loud caveat on the `qwen_short_edge` knob;
    `check_reference_runtime.py::preflight_prices_the_two_views` drives it
    with a synthetic narrow contract, since no shipped encoder declares one.
    """
    _core_minimax_cpu()
    if contract is not None:
        effective, owner = contract, f"encoder contract ({contract['source']})"
    else:
        bounds = _comfy_image_bounds()
        if bounds is None:
            return None
        effective = {"image_bounds": bounds,
                     "image_geometry": vendor_config.patch_geometry()}
        owner = "native ComfyUI"
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
        (min_pixels, max_pixels) = effective["image_bounds"]
        geometry = effective["image_geometry"]
        factor = int(geometry["patch_size"]) * int(geometry["merge_size"])
        ph, pw = smart_resize(height=h, width=w, factor=factor,
                              min_pixels=min_pixels, max_pixels=max_pixels)
        pw, ph = int(pw), int(ph)
    except Exception:
        return None
    return pw, ph, (pw // 32) * (ph // 32), owner


def _vision_bound_warnings(key, tw, th):
    """Warn when a reference will hit a bound ComfyUI and the release disagree on.

    Neither bound binds on any graph this repo ships -- the append node puts
    every reference at a 2048 short edge, which is above the release's floor and
    below ComfyUI's ceiling until roughly 3:1. This exists to say WHEN that
    stops being true.

    **Only meaningful under `image_policy='comfy'`.** The two warnings below
    describe what happens when the conditioner hands the still on untouched and
    lets whatever processor the CLIP carries resize it. Under `release`
    the conditioner has already applied that policy's own floor and
    ceiling before the VAE, so both sentences would be false and the caller
    does not ask.
    """
    out = []
    pixels = tw * th
    rel_lo, rel_hi = vendor_config.image_pixel_bounds()
    comfy = _comfy_image_bounds()
    if comfy is None:
        return [f"  {key}: could not read ComfyUI's pixel bounds; the "
                f"release/ComfyUI comparison was NOT made for this reference"]
    c_lo, c_hi = comfy
    if pixels > c_hi >= 0 and c_hi < rel_hi:
        out.append(
            f"  {key}: WARN {tw}x{th} is {pixels:,} px, above ComfyUI's "
            f"{c_hi:,} ceiling but inside the release's {rel_hi:,}. The "
            f"conditioner will shrink it; the released pipeline would not.")
    if pixels < rel_lo and pixels >= c_lo:
        out.append(
            f"  {key}: WARN {tw}x{th} is {pixels:,} px, under the release's "
            f"{rel_lo:,} floor but above ComfyUI's {c_lo:,}. The released "
            f"pipeline would enlarge it to the floor; the conditioner will not.")
    return out

def grade_template(car, graph: dict, stem: str = "") -> list[str]:
    """Grade a template carrier (the song node) the way it is read: every text its
    Prompt Lists expand to, as a base-format prompt of one window's length.

    A stand-in conditioner node carries each text, because `grade` reads a
    conditioner's sockets; the graph rides along unchanged. Three things are
    said rather than skipped silently: a wired `references` input (the
    reference format is not modelled for the song node), a placeholder with no
    typed values (a wildcard-file list is not resolvable offline, so its token
    stays in the text), and pricing (not modelled for this node).
    """
    out = [f"  {car.cls} {car.node_id}: a prompt template, read as {len(car.texts)} text(s)"]
    node = graph[car.node_id]
    if car.note:
        return out + [f"  FAIL  {car.note}"]
    if node.get("inputs", {}).get("references") is not None:
        return out + ["  note  references are wired, so the prompt follows the reference "
                      "format; grading that format through the song node is not modelled"]
    bad = 0
    for name in car.missing:
        bad += 1
        out.append(f"  FAIL  __{name}__ is in the prompt and no Prompt List named {name!r} "
                   f"is chained into `lists`; the node refuses it at run time")
    for name in car.unused:
        bad += 1
        out.append(f"  FAIL  the list {name!r} is chained into `lists` and no text uses "
                   f"__{name}__; the node refuses it at run time")
    for name in car.unresolved:
        out.append(f"  note  __{name}__ has no typed values (a wildcard-file list, or none "
                   f"chained); its token is left in the text")
    for i, text in enumerate(car.texts, 1):
        stand_in = {"class_type": "MiniMaxH3Conditioning",
                    "inputs": {"prompt": text, "length": car.window_frames}}
        for level, msg in grade(stand_in, graph, stem):
            if level == "note":
                continue
            bad += level == "FAIL"
            out.append(f"  {level:<4}  text {i}: {msg}")
    if not bad:
        out.append("  prompt: all mechanical rules pass over every text")
    out.append("  note  pricing is not modelled for the song node")
    out.append("")
    return out


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print(__doc__.strip().splitlines()[0])
        print("\nusage: python bench/preflight_graph.py <graph.json> [...]")
        return 0
    for path in paths:
        print(f"\n=== {path}")
        try:
            graph = json.loads(path.read_text())
        except Exception as exc:
            print(f"  cannot read: {exc}")
            return 1
        for line in report_attention_chain(graph):
            print(line)
        print("")
        if isinstance(graph.get("nodes"), list):
            print("  UI-format graph; the PRICING half reads the API form "
                  "(links are resolved there). Skipped. The attention chain "
                  "above was read from the UI form and is complete.")
            continue
        carried = prompts.carriers(graph)
        if not carried:
            print(f"  no {' or '.join(PROMPT_NODES)}; nothing to grade")
            continue
        for car in carried:
            if car.template:
                for line in grade_template(car, graph, path.stem):
                    print(line)
                continue
            node = graph[car.node_id]
            findings = grade(node, graph, path.stem)
            if not findings:
                print("  prompt: all mechanical rules pass")
            for level, msg in findings:
                print(f"  {level:<4}  {msg}")
            print("")
            for line in price(node, graph):
                print(line)
        try:
            import preflight_transform  # noqa: E402

            print("")
            print(preflight_transform.format_transform_report(preflight_transform.inspect_graph(graph, label=str(path))))
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
