#!/usr/bin/env python3
"""Check every shipped ref prompt against the OFFICIAL guide, not against us.

`check_ref_prompt_labels.py` already rebuilds every prompt `_ref_prompt` can
produce and asserts each shipped graph carries one verbatim. That guards
hand-edits, and it is worth having, but it cannot catch a generator that is
confidently wrong: the drift guard compares the generator to itself, so when
`_ref_prompt` emitted a hardcoded `[reference generation]` on all fourteen
arms -- including the two edits and the continuation -- it passed clean. The
axis those arms exist to vary had collapsed and every check was green.

So this one takes its vocabulary from
`vendor_guides/ref_en.md` by parsing the guide's own
tables. When the guide and the generator disagree, the guide wins, and no
number in here is computed by this file.

Claims, i.e. what breaks if a case is deleted:
  guide parsed        the four tables were actually found. Without this the
                      whole file degrades into asserting membership in empty
                      sets, which passes for everything
  six sections        every section the guide requires OF THAT GRAPH appears,
                      in the guide's order, with no invented ones. A rewrite
                      missing a section is not a ref2va prompt, whatever else
                      it says.
                      Two qualifications, both narrower than they sound.
                      (1) `overall_soundscape` and `non_diegetic_music` are
                      not required of a graph with no `VAEDecodeAudio`,
                      because they describe a track that structurally cannot
                      exist there. Read off the graph, not off a list of
                      names -- which is why the rule survives its only
                      population (the single-frame image path) being parked
                      on 2026-08-27. No shipped graph claims it today and the
                      run prints that.
                      (2) ORDER is now actually checked. Until 2026-08-16 the
                      case was named "in order" and compared against a list
                      built by iterating the guide's own sections, so it could
                      only ever detect a missing one
  legal task types    the `[...]` prefix uses only types from ref section 3's
                      table, combined with ` + `, with no type repeated --
                      the guide states both rules explicitly
  keyframe type       `keyframe completion` appears only in a graph that can
                      honour it. It is legal vocabulary that used to be
                      structurally inert: MiniMaxH3ReferenceToVideo has no
                      keyframe socket, and the reference's `select_block`
                      returns "ref2va" whenever references are present and
                      silently DROPS image / last_image.
                      **That reasoning expired on 2026-08-13.** ComfyUI added
                      `MiniMaxH3AddGuide`, a separate conditioning-stage node
                      that appends to `minimax_keyframes`, and
                      `comfy/model_base.py` merges those with `minimax_refs`
                      additively rather than choosing between them. So the
                      mechanism now exists and the guide's combined
                      `[video continuation + keyframe completion]` is
                      buildable. The case therefore checks the GRAPH, not the
                      vocabulary: claiming the task type without wiring a node
                      that can deliver it is still asking for nothing
  markers stay in set visual labels take only 4.1's markers and <Audio N>
                      takes only 4.2's. The two sets share `weak_reference`
                      and nothing else, so a crossed marker is otherwise a
                      plausible-looking string that means nothing
  dialogue placement  `<d>` appears only inside detailed_description. Guide
                      section 6: "Write complete dialogue and lyrics only
                      inside `<d>` in `detailed_description`; do not repeat
                      them in these two sections." The voice arm put its only
                      spoken line in overall_soundscape, where nothing
                      anchors it in time

What this does NOT catch, stated so nobody reads a green run as more than it
is: whether a legal marker is on the RIGHT entity. `attribute_transfer` on
the recipient of a transfer instead of its source is set-legal and backwards,
and only reading the sentence finds it.

Reads the shipped API graphs and the guide. No CUDA, no model, no ComfyUI
import. Exits 2 when the guide is absent, so a skip cannot be mistaken for a
pass.

    python bench/check_prompt_guide_conformance.py
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / "workflows"
GUIDE = (REPO / "vendor_guides"
         / "ref_en.md")

# THE SECOND GUIDE. The release ships two and they do not share a section list;
# this file graded every prompt against the six-section one and reached only the
# graphs wiring `MiniMaxH3ReferenceToVideo`, so the base-format population was
# not wrong -- it was invisible.
BASE_GUIDE = (REPO / "vendor_guides"
              / "base_en.md")

# Non-recursive `WORKFLOWS.glob` would have stopped seeing the image graphs
# when they moved to `workflows/image/` on 2026-08-16, and this file's counts
# would still have printed a plausible number. See h3_config.GRAPH_DIRS.
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "workflows"))
import prompts  # noqa: E402  -- workflows/prompts.py: the one follower of a linked prompt
from h3_config import (  # noqa: E402
    AUDIO_DECODING_CARRIERS, PROMPT_INPUTS, REF_FORMAT_CARRIERS, graph_paths,
    resolve_link)
from ph3_image_nodes import (  # noqa: E402
    format_edit_prompt,
    is_edit_prompt,
    resolve_ph3_image_geometry,
    size_in_area_range,
)

# Both come from the one registry in `h3_config`. `MiniMaxH3AudioFreezeSong`
# conditions each window itself; its guide follows its `references` input
# like any node's (2026-09-14).
REF_NODES = REF_FORMAT_CARRIERS
PROMPT_NODES = tuple(PROMPT_INPUTS)

# Full-reference mode is the mode that wires reference labels, so the guide a
# graph is graded against is read off its sockets, never off its filename.
REF_SOCKET_PREFIXES = ("ref_images.", "ref_videos.", "ref_audios.",
                       "ref_video_audios.")


def guide_of(inputs: dict) -> str:
    # `encoded_references`: the prompt half of the two-node reference path
    # (`MiniMaxH3PromptOnReferences`), whose references are one link up.
    return "ref" if ("references" in inputs or "encoded_references" in inputs or
                     any(k.startswith(REF_SOCKET_PREFIXES) for k in inputs)) \
        else "base"

# The node that decodes the audio half of the packed AV latent. A graph
# without it has no audio track at all. The single-frame image path used to be
# the case that mattered -- one frame is 0.04s of nothing to decode -- and it
# is parked (2026-08-27), so this currently exempts nothing. Kept because it is
# read off the graph rather than off a name: a video graph that lost its audio
# decoder is the same situation and would still be handled.
AUDIO_DECODE_NODE = "VAEDecodeAudio"
AUDIO_DECODE_NODES = ("VAEDecodeAudio", "MiniMaxH3DecodeAudio")

# The two of the guide's six sections that describe the audio track. Spelled
# out rather than sliced off the end of the parsed table, so a guide that
# reorders its sections cannot silently make this exempt something else.
_AUDIO_SECTIONS = {"overall_soundscape", "non_diegetic_music"}

# The nodes that make `keyframe completion` real. `MiniMaxH3AddGuide` was added
# to ComfyUI on 2026-08-13; `MiniMaxH3GuideLatent` (`guide_latent.py`) adds
# single-frame (`t=1`) and mask guide keyframe conditioning.
GUIDE_NODE = "MiniMaxH3AddGuide"
GUIDE_NODES = ("MiniMaxH3AddGuide", "MiniMaxH3GuideLatent")

# Graphs whose prompt is UNSTRUCTURED ON PURPOSE, and only those.
#
# h3_ref_video_swap_concise is the twin of h3_ref_video_swap: identical clip,
# image, seed, canvas and length, differing in nothing but whether the prompt
# is six sections or one paragraph. It exists to measure whether the format
# earns its tokens, so failing it for lacking the format would delete the
# experiment.
#
# The waiver is deliberately narrow. It suppresses ONLY the two structural
# cases -- section presence/order, and the task-type prefix. Marker sets,
# dialogue placement and (in check_ref_prompt_labels) label agreement still
# apply, because none of those are what the probe is varying: an
# unstructured prompt still may not name a reference the graph does not wire.
#
# Every run prints what it waived. An exemption nobody sees is an exemption
# that grows.
#
# **Two members since 2026-11-10.** `h3_probe_pika_image_guide_edit_api` (and
# its `_control_vector` twin) is a one-frame edit of a guide picture, and its
# prompt is one plain sentence: the edit and then what stays. It was added in
# the form a guide edit LoRA was trained on, opening with `vfx_edit:`; on
# 2026-11-11 the owner took the LoRA and the opening out and kept the sentence
# (`docs/image/h3_image_editing.md`, "A one-frame edit on Pika"). The waiver now
# rests on that word, not on a LoRA's training form: whether this graph's
# prompt should be in the reference guide's sections is not settled: the
# sentence was rendered without the LoRA that day, the sections were not.
# The set was empty
# from 2026-08-27, when the single-frame lane was parked and
# `h3_image_probe_format_flat_api` went with it; `h3_ref_video_swap_concise`
# was retired before that. The run prints what it waived, because "waived
# nothing" and "forgot to waive" are the pair this file exists to keep apart.
#
# An entry naming a graph that no longer ships is rot, not a safe leftover: it
# waives nothing while reading as coverage. The "every structure probe still
# ships" case below asserts that, so restoring one and then dropping its graph goes red.
_STRUCTURE_PROBES: set[str] = {
    "h3_probe_pika_image_guide_edit_api",
    "h3_probe_pika_image_guide_edit_control_vector_api",
}


def _audio_sections_optional(wf: dict) -> bool:
    """True when a graph has no audio track for the audio sections to describe.

    `overall_soundscape` and `non_diegetic_music` are two of the guide's six
    required sections, and on a graph with no `VAEDecodeAudio` they describe
    something that structurally cannot exist: there is no audio output to
    condition. Requiring them would mean writing a soundscape for a still image
    to satisfy a checker, which is worse than not conforming. The single-frame
    image path was the population; it is parked, so this returns False for
    every shipped graph today.

    **Read off the GRAPH, not off a list of graph names**, because "has an
    audio decoder" is the actual reason and a name is a proxy for it that goes
    stale. A video graph that somehow lost its audio decoder would be granted
    this too -- and would deserve the question that raises.

    The other four sections are still required of these graphs. They are not
    audio-specific and a still frame has subjects, a summary, retention and a
    description exactly like a clip does.
    """
    return not any(n.get("class_type") in AUDIO_DECODE_NODES
                   or n.get("class_type") in AUDIO_DECODING_CARRIERS
                   for n in wf.values())

# A markdown row of the form `| `value` | prose |`, which is how every table
# in the guide names its vocabulary.
_ROW = re.compile(r"^\|\s*`([^`]+)`\s*\|")


def _table_after(lines: list[str], anchor: str) -> list[str]:
    """The `value` column of the first markdown table at/after `anchor`."""
    for i, line in enumerate(lines):
        if anchor in line:
            out = []
            for row in lines[i:]:
                m = _ROW.match(row)
                if m:
                    out.append(m.group(1))
                elif out:
                    break          # table ended
            return out
    return []


def parse_base_guide(text: str) -> list[str]:
    """base-en's three core fields, in order, parsed TWO independent ways.

    The base guide carries no markdown table, so `_table_after` finds nothing
    in it. The fields are read from the fenced example block under "Three Core
    Fields" and, separately, from the bulleted definitions beneath it. Both
    must agree: a guide reformatted so that only one of them still matches
    would otherwise silently narrow this check's vocabulary, and an empty or
    short list fails open the same way case 0 exists to prevent.
    """
    lines = text.splitlines()
    fenced: list[str] = []
    for i, line in enumerate(lines):
        if "Three Core Fields" not in line:
            continue
        for row in lines[i:]:
            m = re.match(r"^([a-z_]+):", row)
            if m:
                fenced.append(m.group(1))
            elif fenced and row.strip().startswith("```"):
                break
        break
    bullets = re.findall(r"^- \*\*([a-z_]+)\*\*:", text, re.M)
    return fenced if fenced and fenced == bullets[:len(fenced)] else []


def parse_guide(text: str):
    lines = text.splitlines()
    return {
        "sections": _table_after(lines, "| Section | Purpose |"),
        "task_types": _table_after(lines, "| Task type | When to use it |"),
        "visual": _table_after(
            lines, "`<Subject N>`, `<Picture N>`, and `<Video N>` use the following"),
        "audio": _table_after(lines, "`<Audio N>` uses the following"),
    }


def graphs_with_guide() -> set:
    """Graph stems that wire a keyframe-guide node, or edit their own reference at one frame.

    Read per graph rather than assumed globally: the point of the case is that
    a prompt may claim `keyframe completion` only when its own graph can
    deliver it, and a repo-wide "the node exists now" would answer a different
    question.
    """
    out = set()
    for path in graph_paths(WORKFLOWS, "*_api.json"):
        wf = json.loads(path.read_text())
        if any(n.get("class_type") in GUIDE_NODES for n in wf.values()) or _edits_its_reference(wf):
            out.add(path.stem)
    return out


def _edits_its_reference(wf: dict) -> bool:
    """A reference conditioning node with `single_frame` on.

    The graph renders one frame, and that frame is the reference picture with the prompt's change
    made: the vendor guide's `edited keyframe`, which is a `keyframe completion` (ref_en section 3).
    No guide node pins the picture, so this is held to what was rendered rather than to a mechanism:
    on 2026-11-10 that form kept the picture's framing and made the edit
    (`docs/image/h3_image_editing.md`, "Plain H3 prompting at one frame").
    """
    return any(
        isinstance(n, dict)
        and n.get("class_type") in ("MiniMaxH3ReferenceConditioning", "MiniMaxH3EncodeReferences")
        and (n.get("inputs") or {}).get("single_frame") is True
        for n in wf.values()
    )


def graphs_without_audio() -> set:
    """Graph stems with no audio decoder, so no audio layer to describe."""
    out = set()
    for path in graph_paths(WORKFLOWS, "*_api.json"):
        if _audio_sections_optional(json.loads(path.read_text())):
            out.add(path.stem)
    return out


def ref_prompts() -> dict[str, tuple[str, str]]:
    """{graph name: (baked prompt, guide)} for every shipped API graph.

    Was ref-node-only, and returned a bare prompt. Both widened 2026-08-21: the
    graphs this repo ships now carry their prompt on a node this file did not
    look for, and which guide applies is a property of the graph that the
    caller cannot recover from the prompt text alone.
    """
    out = {}
    for path in graph_paths(WORKFLOWS, "*_api.json"):
        wf = json.loads(path.read_text())
        if not any(n.get("class_type") in PROMPT_NODES for n in wf.values()):
            continue
        # Taken from the reference node's own `prompt`, NOT by sniffing for
        # "subject_definitions:" in any string. Content sniffing looks more
        # robust and is the opposite: the one graph that matters most here --
        # the deliberately unstructured probe -- has no section headers at
        # all, so a content match skipped it silently and reported a clean
        # pass over a graph it never read.
        for nid, node in wf.items():
            if node.get("class_type") not in PROMPT_NODES:
                continue
            ins = node.get("inputs") or {}
            value = ins.get("prompt")
            if _linked_from_text_or_edit(value, wf):
                # A prompt written on a text node, or made by an edit node, is read through the link
                # with the one follower every tool shares. Until 2026-11-09 a prompt that was not
                # written on the carrier itself was skipped here without a word, so the two
                # edit-guidance graphs were counted as clean having never been read. One that does not
                # resolve is kept as an empty text, which fails the section case loudly.
                value = prompts._follow(value, wf)[0] or ""
            if isinstance(value, str):
                # One graph can carry two prompts (the one as written and its edited copy): the
                # second is keyed with its node so neither replaces the other.
                key = path.stem if path.stem not in out else f"{path.stem} (node {nid})"
                out[key] = (value, guide_of(ins))
    return out


#: The link sources this check reads a prompt through: a text node, and the edit node. Other linked
#: prompts (a Masked Prompt node, a filled template) are graded by their own cases.
LINKED_TEXT_SOURCES = ("PrimitiveStringMultiline", "PrimitiveString", "MiniMaxH3PromptEdit")


#: Link sources whose prompts another case or another check grades, and which.
GRADED_ELSEWHERE = {
    "MiniMaxH3MaskedPrompt": "a masked-lane text, assembled from plan data; bench/check_masked_prompt.py",
    "MiniMaxH3AutoEditPrompt": "runtime heylook-rewritten edited prompt (original is graded on original node; runtime slot graded by bench/check_auto_edit_prompt.py)",
    "MiniMaxH3PromptExpander": "runtime heylook-expanded 1x video prompt via h3_prompt_contract; graded by bench/check_auto_edit_prompt.py",
}


def unread_linked_prompts(graph_files) -> list[str]:
    """Carriers whose prompt is a link this check neither reads nor knows to be graded elsewhere.

    The guard on the reader above: a prompt that is not written on its carrier is read through the link
    when the link is from a text node or an edit node, and is somebody else's when its source is named in
    `GRADED_ELSEWHERE`. Anything else would be passed over without a word, which is what happened to the
    two edit-guidance graphs for one commit on 2026-11-09. So anything else fails here, by name.
    """
    bad = []
    for path in graph_files:
        if not path.name.endswith("_api.json"):
            continue
        wf = json.loads(path.read_text())
        graded = ref_prompts_of(path, wf)
        for nid, node in wf.items():
            if not isinstance(node, dict) or node.get("class_type") not in PROMPT_INPUTS:
                continue
            value = (node.get("inputs") or {}).get(PROMPT_INPUTS[node["class_type"]])
            if not (isinstance(value, list) and len(value) == 2):
                continue
            source = wf.get(str(value[0])) or {}
            cls = source.get("class_type")
            if cls in GRADED_ELSEWHERE:
                continue
            if cls in LINKED_TEXT_SOURCES and nid in graded:
                continue
            bad.append(f"{path.stem}: node {nid} ({node['class_type']}) takes its prompt from node "
                       f"{value[0]} ({cls}), which this check does not read and no entry of "
                       f"GRADED_ELSEWHERE names")
    return bad


def ref_prompts_of(path, wf: dict) -> set[str]:
    """The ids of the nodes of one graph whose prompt `ref_prompts` reads as text."""
    out = set()
    for nid, node in wf.items():
        if not isinstance(node, dict) or node.get("class_type") not in PROMPT_NODES:
            continue
        value = (node.get("inputs") or {}).get("prompt")
        if isinstance(value, str) or (_linked_from_text_or_edit(value, wf)
                                      and isinstance(prompts._follow(value, wf)[0], str)):
            out.add(nid)
    return out


def _linked_from_text_or_edit(value, wf: dict) -> bool:
    if not (isinstance(value, list) and len(value) == 2):
        return False
    source = wf.get(str(value[0]))
    return isinstance(source, dict) and source.get("class_type") in LINKED_TEXT_SOURCES


#: Classes with a `prompt` string input that are not encoder carriers, and why.
NOT_CARRIERS = {
    "MiniMaxH3FillPromptLists": "outputs the filled text; the carrier it feeds is the one graded",
    "MiniMaxH3PH3ImagePromptUpsampler": "outputs the P-H3-Image prompt; the MiniMaxH3PH3ImageConditioning carrier it feeds is graded by ph3_image_prompts_conform",
    "MiniMaxH3ImagePromptExpander": "outputs the expanded MiniMax-H3-Image caption via a local heylook server; graded by bench/check_h3_image.py rather than the video section guides",
    "MiniMaxH3PromptExpander": "outputs the expanded 1x H3 video prompt via a local heylook server and h3_prompt_contract; graded by bench/check_auto_edit_prompt.py",
    "MiniMaxH3PH3ImageConditioning": "single-frame P-H3-Image carrier (pure visual prose or <Picture i> edit instructions, graded by ph3_image_prompts_conform rather than the video section guides)",
    "MiniMaxH3ImageConditioning": "MiniMax-H3-Image carrier: one finished description in the form the vendor's own prompt expander writes (vendor_guides/h3_image/), not the video section guides; the shipped graphs carry the release's two worked examples, read from the vendored files",
    "MiniMaxH3PromptOnImageReferences": "prompt half of the two-node MiniMax-H3-Image reference path (reference_encode.py); carries MiniMax-H3-Image caption prose rather than the video section guides",
    "PH3ImageConditioning": "single-frame P-H3-Image carrier (pure visual prose or <Picture i> edit instructions, graded by ph3_image_prompts_conform rather than the video section guides)",
}


def ph3_image_prompts_conform(graph_files) -> list[str]:
    """Grade every shipped `MiniMaxH3PH3ImageConditioning` / `PH3ImageConditioning`
    graph against the P-H3-Image prompt contract (`docs/prompting/17_p_h3_image_prompting.md`
    and `ph3_image_nodes.py::MiniMaxH3PH3ImageConditioning`).

    - T2I (no `images.image_*` sockets wired): must be non-empty single-frame
      visual prose with zero H3 video section headers (`integrated_multimodal_description:`,
      `overall_soundscape:`, `non_diegetic_music:`, `subject_definitions:`,
      `retention_analysis:`, `detailed_description:`), zero `<d>` speech tags,
      zero `[Shot N]` timeline markers, and zero `<Picture i>` references.
    - Edit (`images.image_1..k` wired): must reference the exact 1-indexed set
      `{f"<Picture {i}>" for i in range(1, k + 1)}` and satisfy either
      `ph3_image_nodes.is_edit_prompt` or `MiniMaxH3PH3ImageConditioning`'s automatic
      `"Edit <Picture 1>. "` prefixing rule, with zero `<d>` tags or `[Shot N]`
      markers.
    """
    video_headers = (
        "integrated_multimodal_description:",
        "overall_soundscape:",
        "non_diegetic_music:",
        "subject_definitions:",
        "retention_analysis:",
        "detailed_description:",
    )
    problems: list[str] = []
    seen = 0
    for path in graph_files:
        try:
            wf = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(wf, dict) or isinstance(wf.get("nodes"), list):
            continue
        for nid, n in wf.items():
            if not isinstance(n, dict) or n.get("class_type") not in ("MiniMaxH3PH3ImageConditioning", "PH3ImageConditioning"):
                continue
            seen += 1
            ins = n.get("inputs") or {}
            got = resolve_link(wf, ins.get("prompt"))
            if not got.ok or not isinstance(got.value, str) or not got.value.strip():
                problems.append(f"{path.stem}: node {nid} ({n.get('class_type')}) prompt did not resolve to a non-empty string ({got})")
                continue
            text = got.value
            if "<d>" in text or "</d>" in text:
                problems.append(f"{path.stem}: P-H3-Image prompt contains `<d>` video speech tags")
            if re.search(r"\[Shot\s*\d+\]", text):
                problems.append(f"{path.stem}: P-H3-Image prompt contains `[Shot N]` video timeline markers")
            wired_indices = sorted(
                int(k.rsplit("_", 1)[-1])
                for k in ins
                if k.startswith("images.image_") and ins[k] is not None
            )
            cited = sorted({int(m) for m in re.findall(r"<Picture\s+(\d+)>", text)})
            if not wired_indices:
                for hdr in video_headers:
                    if hdr in text:
                        problems.append(f"{path.stem}: T2I P-H3-Image prompt contains H3 video section header {hdr!r}")
                if cited:
                    problems.append(f"{path.stem}: T2I P-H3-Image prompt cites <Picture {cited}> with no images wired")
            else:
                if cited != wired_indices:
                    problems.append(
                        f"{path.stem}: Edit P-H3-Image prompt cites <Picture {cited}>, "
                        f"but {n.get('class_type')} wires images {wired_indices}"
                    )
                effective = format_edit_prompt(text)
                if not is_edit_prompt(effective):
                    problems.append(f"{path.stem}: Edit P-H3-Image prompt does not form a valid edit instruction")
    # P-H3-Image workflows were retired 2026-12-04 on the owner's word; any
    # graph still wiring MiniMaxH3PH3ImageConditioning continues to be graded above.
    return problems


def ph3_image_conditioning_geometry_conforms() -> list[str]:
    """Verify `MiniMaxH3PH3ImageConditioning`'s geometry helpers against `diffusers` `before_encoder.py`."""
    problems: list[str] = []
    # 1. Under canvas="auto", a 1024x1024 image_1 is scaled up to 2048x2048 (4 MP floor),
    #    while a 512x512 image_2 is scaled up to 1024x1024 (1 MP floor).
    canvas_sz, ref_sz, vis_sz = resolve_ph3_image_geometry(
        [(1024, 1024), (512, 512)], width=2912, height=2912, canvas="auto"
    )
    if canvas_sz != (2048, 2048):
        problems.append(f"canvas='auto' on 1024x1024 image_1 gave canvas {canvas_sz}, expected (2048, 2048)")
    if ref_sz != [(2048, 2048), (1024, 1024)]:
        problems.append(f"canvas='auto' on [(1024, 1024), (512, 512)] gave ref_sizes {ref_sz}, expected [(2048, 2048), (1024, 1024)]")
    if vis_sz != [(1024, 1024), (992, 992)]:
        problems.append(f"vision_sizes on [(1024, 1024), (512, 512)] gave {vis_sz}, expected [(1024, 1024), (992, 992)]")
    # 2. Strict clamping without 20% tolerance leak: 1920x1920 (< 4 MP) scales up to 2048x2048
    #    and 3072x3072 (> 8 MP) scales down to 2912x2912 under [4 MP, 8 MP].
    if size_in_area_range(1920, 1920, 4 * 1024**2, 8 * 1024**2) != (2048, 2048):
        problems.append("size_in_area_range(1920, 1920, 4MP, 8MP) failed to clamp up to (2048, 2048)")
    if size_in_area_range(3072, 3072, 4 * 1024**2, 8 * 1024**2) != (2912, 2912):
        problems.append("size_in_area_range(3072, 3072, 4MP, 8MP) failed to clamp down to (2912, 2912)")
    # 3. Under canvas="explicit", explicit width/height sets canvas_size only, keeping
    #    reference_sizes in [1 MP, 8 MP] (decoupled from width*height).
    canvas_exp, ref_exp, _ = resolve_ph3_image_geometry(
        [(2048, 2048)], width=1344, height=768, canvas="explicit"
    )
    if canvas_exp != (1344, 768) or ref_exp != [(2048, 2048)]:
        problems.append(
            f"canvas='explicit' coupled reference size to explicit canvas: canvas={canvas_exp}, ref={ref_exp}"
        )
    # 4. T2I (no images) rounds canvas to multiples of 32.
    canvas_t2i, ref_t2i, vis_t2i = resolve_ph3_image_geometry([], width=2912, height=2912, canvas="auto")
    if canvas_t2i != (2912, 2912) or ref_t2i or vis_t2i:
        problems.append(f"T2I resolve_ph3_image_geometry returned {(canvas_t2i, ref_t2i, vis_t2i)}")
    # 5. size_in_area_range keeps in-range multiples of 32 untouched.
    if size_in_area_range(1536, 1536) != (1536, 1536):
        problems.append("size_in_area_range altered an in-range 1536x1536 image")
    return problems


def carrier_gaps(registry, graph_files, source_files) -> list[str]:
    """Every node that carries a `prompt` string and is not in `registry`.

    Two reads, because either alone misses a case: the shipped graphs (a class
    that ships with a prompt and was never registered) and the pack's node
    source (a node class that declares a `prompt` input and no graph uses yet).
    This is the escape the registry exists to stop: a list that misses a
    carrier reads "nothing to grade" as a pass.
    """
    gaps: set[str] = set()
    for path in graph_files:
        try:
            wf = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(wf, dict) or isinstance(wf.get("nodes"), list):
            continue
        for nid, n in wf.items():
            if not isinstance(n, dict):
                continue
            cls = n.get("class_type")
            if (isinstance((n.get("inputs") or {}).get("prompt"), str)
                    and cls not in registry and cls not in NOT_CARRIERS):
                gaps.add(f"{path.stem}: node {nid} ({cls}) carries a `prompt` string "
                         f"and is not in h3_config.PROMPT_INPUTS")
    for src in source_files:
        try:
            tree = ast.parse(src.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for cls_node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            node_id = None
            has_prompt = False
            for call in (c for c in ast.walk(cls_node) if isinstance(c, ast.Call)):
                for kw in call.keywords:
                    if kw.arg == "node_id" and isinstance(kw.value, ast.Constant):
                        node_id = kw.value.value
                if (isinstance(call.func, ast.Attribute) and call.func.attr == "Input"
                        and call.args and isinstance(call.args[0], ast.Constant)
                        and call.args[0].value == "prompt"):
                    has_prompt = True
            if (has_prompt and node_id and node_id not in registry
                    and node_id not in NOT_CARRIERS):
                gaps.add(f"{src.name}: {node_id} declares a `prompt` input and is not in "
                         f"h3_config.PROMPT_INPUTS")
    return sorted(gaps)


def split_sections(prompt: str, names: list[str]) -> dict[str, str]:
    """{section: body}, splitting on the `name:` headers the guide defines."""
    idx = []
    for name in names:
        m = re.search(rf"^{re.escape(name)}:", prompt, re.M)
        if m:
            idx.append((m.start(), m.end(), name))
    idx.sort()
    body = {}
    for i, (_s, e, name) in enumerate(idx):
        end = idx[i + 1][0] if i + 1 < len(idx) else len(prompt)
        body[name] = prompt[e:end].strip()
    return body


def main() -> int:
    if not GUIDE.exists():
        print(f"SKIP: official guide not found at {GUIDE}")
        print("      This check has no opinion of its own -- its vocabulary IS")
        print("      the guide -- so without it there is nothing to assert.")
        return 2

    g = parse_guide(GUIDE.read_text())
    base_sections = (parse_base_guide(BASE_GUIDE.read_text())
                     if BASE_GUIDE.exists() else [])
    prompts = ref_prompts()
    fails: list[str] = []

    def ok(label, bad):
        if bad:
            fails.append(label)
            print(f"  FAIL  {label}")
            for b in bad[:8]:
                print(f"          {b}")
        else:
            print(f"  ok    {label}")

    n_base = sum(1 for _p, gu in prompts.values() if gu == "base")
    print(f"shipped prompts against {GUIDE.name} and {BASE_GUIDE.name}")
    print(f"        ({len(prompts) - n_base} full-reference graph(s) on "
          f"ref-en's {len(g['sections'])} sections, {n_base} on base-en's "
          f"{len(base_sections)}, {len(g['task_types'])} task types, "
          f"{len(g['visual'])} visual / {len(g['audio'])} audio markers)")

    # 0. The guide actually parsed. Everything below is set membership, and
    #    membership in an empty set fails open, so this case is what stops a
    #    reformatted guide from turning the whole file into a no-op.
    missing = [f"empty table: {k}" for k, v in g.items() if not v]
    if not base_sections:
        missing.append(
            "base-en's core fields did not parse -- either the file is absent "
            "or its two extractions disagreed, and an empty vocabulary would "
            "grade every base prompt as conforming")
    ok("both guides parsed", missing)
    if missing or not prompts:
        if not prompts:
            fails.append("ref graphs found")
            print("  FAIL  ref graphs found\n          no ref graph carried a prompt")
        return 1

    sections_for = {"ref": g["sections"], "base": base_sections}
    # vendor_guides/ref_en.md:229 names the pair: "Main field |
    # integrated_multimodal_description | detailed_description".
    main_field = {"ref": "detailed_description",
                  "base": base_sections[0]}
    types_ok, visual_ok, audio_ok = (set(g["task_types"]), set(g["visual"]),
                                     set(g["audio"]))

    bad_sections, bad_types, bad_keyframe = [], [], []
    bad_marker, bad_dialogue = [], []

    with_guide = graphs_with_guide()
    no_audio = graphs_without_audio()
    waived = sorted(_STRUCTURE_PROBES & set(prompts))
    base_skipped = []
    for name, (prompt, guide) in sorted(prompts.items()):
        sections = sections_for[guide]
        body = split_sections(prompt, sections)
        structural = name not in _STRUCTURE_PROBES
        has_guide = name in with_guide
        if guide == "base":
            # Cases 2 and 3 read `summary` and `retention_analysis`, which are
            # ref-en constructs a base prompt correctly does not have. Skipping
            # them is recorded and printed, never silent: an exemption nobody
            # sees is an exemption that grows.
            base_skipped.append(name)

        # 1. Every section the guide requires OF THIS GRAPH, in guide order.
        #
        # `split_sections` keys its result by where each header actually
        # appears, so `list(body)` is the prompt's own order. Comparing
        # against a list built by iterating `sections` -- which the earlier
        # version did -- could only ever detect a MISSING section, never a
        # misordered one, while the case was named "in order". It now checks
        # both.
        required = [s for s in sections
                    if not (name in no_audio and s in _AUDIO_SECTIONS)]
        present = list(body)
        if structural:
            missing = [s for s in required if s not in present]
            if missing:
                bad_sections.append(f"{name}: missing {missing}")
            elif present != [s for s in sections if s in present]:
                bad_sections.append(f"{name}: out of guide order -- {present}")

        # 2. The `[...]` task-type prefix.
        if guide == "base":
            # No `summary` section exists to carry one, and no marker table
            # applies. Case 4 below still runs, against this guide's own main
            # field.
            for sec, text in body.items():
                if "<d>" in text and sec != main_field[guide]:
                    bad_dialogue.append(f"{name}: <d> in {sec}")
            continue
        m = re.match(r"\s*\[([^\]]*)\]", body.get("summary", ""))
        if not m:
            if structural:
                bad_types.append(f"{name}: summary has no [task type] prefix")
        else:
            declared = [t.strip() for t in m.group(1).split("+")]
            for t in declared:
                if t not in types_ok:
                    bad_types.append(f"{name}: {t!r} is not a guide task type")
            if len(declared) != len(set(declared)):
                bad_types.append(f"{name}: repeats a type -- {m.group(1)!r}")
            if "keyframe completion" in declared and not has_guide:
                bad_keyframe.append(
                    f"{name}: claims `keyframe completion` but wires no "
                    f"{GUIDE_NODE}. The reference node alone cannot honour it, "
                    "so the prompt asks for something the graph cannot do")

        # 3. Markers never cross their set.
        for line in body.get("retention_analysis", "").splitlines():
            lm = re.match(r"\s*<(Subject|Picture|Video|Audio)\s*\d+>[^:]*:\s*(\w+)", line)
            if not lm:
                continue
            kind, marker = lm.group(1), lm.group(2)
            allowed = audio_ok if kind == "Audio" else visual_ok
            if marker not in allowed:
                which = "audio" if kind == "Audio" else "visual"
                bad_marker.append(f"{name}: <{kind}> takes {marker!r}, not a {which} marker")

        # 4. Dialogue lives in the guide's main field and nowhere else.
        for sec, text in body.items():
            if "<d>" in text and sec != main_field[guide]:
                bad_dialogue.append(f"{name}: <d> in {sec}")

    # Name the waiver on every run, pass or fail, INCLUDING when it is empty.
    # A silent exemption is how a check quietly stops covering the thing it was
    # written for, and an exemption printed only when non-empty makes "nothing
    # waived" indistinguishable from "the waiver list was never consulted".
    note = (f"  ({len(waived)} structure probe waived: {', '.join(waived)})"
            if waived else "  (no structure probe waived)")
    audio_note = (f"  ({len(no_audio)} graph(s) with no audio decoder: the "
                  f"two audio sections are not required of them)" if no_audio
                  else "  (every shipped graph decodes audio: no section waived)")
    stale = sorted(_STRUCTURE_PROBES - set(prompts))
    ok("every structure probe still ships",
       [f"_STRUCTURE_PROBES names {s!r}, which matches no shipped prompt -- "
        f"remove the entry, it waives nothing while reading as coverage"
        for s in stale])
    base_note = (f"  ({len(base_skipped)} base-format graph(s) exempt: the "
                 f"section does not exist in base-en)" if base_skipped else "")
    ok("each prompt has its guide's sections, in order" + note + audio_note,
       bad_sections)
    ok("legal task types" + note + base_note, bad_types)
    ok("keyframe completion only where a guide node is wired" + base_note,
       bad_keyframe)
    ok("markers stay in their set" + base_note, bad_marker)
    ok("dialogue only in the guide's main field", bad_dialogue)

    # 5. Every node that carries a prompt is in the one registry. A list that
    #    misses a carrier reads "nothing to grade" as a pass, which is how the
    #    song node's prompts went ungraded, uncatalogued and unnamed.
    graph_files = list(graph_paths(WORKFLOWS, "*.json", include_bench=True))
    source_files = sorted(REPO.glob("*.py"))
    ok("every prompt-carrying node is in h3_config.PROMPT_INPUTS",
       carrier_gaps(PROMPT_INPUTS, graph_files, source_files))
    ok("no prompt reaches a carrier through a link this check cannot read",
       unread_linked_prompts(graph_files))
    ok("every P-H3-Image single-frame prompt conforms to the P-H3-Image contract",
       ph3_image_prompts_conform(graph_files))
    ok("MiniMaxH3PH3ImageConditioning geometry helpers match diffusers before_encoder.py",
       ph3_image_conditioning_geometry_conforms())
    #    The control: the same case on a registry missing the song node must
    #    fail, or a case that scans nothing would pass for ever.
    reduced = {k: v for k, v in PROMPT_INPUTS.items() if k != "MiniMaxH3AudioFreezeSong"}
    ok("that case fails on a registry that lacks the song node (control)",
       [] if carrier_gaps(reduced, graph_files, source_files)
       else ["carrier_gaps found nothing missing from a registry without the song node"])
    #    A song node decodes its own audio, so its graph has no VAEDecodeAudio
    #    and must still be asked for the two audio sections.
    ok("a graph with a song node requires the audio sections (control)",
       [] if not _audio_sections_optional({"1": {"class_type": "MiniMaxH3AudioFreezeSong"}})
       else ["_audio_sections_optional called a song graph's audio sections optional"])

    print()
    if fails:
        print(f"FAIL -- {len(fails)} case(s): {', '.join(fails)}")
        return 1
    print("all ok -- every shipped prompt conforms to the guide that applies "
          "to its graph")
    return 0


if __name__ == "__main__":
    sys.exit(main())
