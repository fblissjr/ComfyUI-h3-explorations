#!/usr/bin/env python3
"""Generate the MiniMax H3 test workflows, in API format.

Why a generator instead of hand-edited JSON: the three bundled ComfyUI
templates are not equally editable. `video_minimax_h3_r2v` is a flat graph,
but t2v and i2v hide the entire sampler stack inside a subgraph named
"Image to Video (MiniMax H3)". Editing a subgraph by hand -- or converting
one to API format by hand -- is how you end up measuring a graph that is
subtly not the one you meant to run. Building them all from one description
keeps them identical everywhere they should be identical, and makes the
things that differ (which conditioning node, which checkpoint, whether a LoRA
is applied) obvious.

The sage node goes between `UNETLoader` and the sampler stack. Note that
MODEL forks to *two* consumers -- `BasicScheduler.model` and
`BasicGuider.model`. Rewiring only the guider leaves the scheduler reading
sigmas off the unpatched model; the render still succeeds, which is why the
mistake survives. Every graph here is generated from a single `model_src`
variable so the fork cannot drift.

Run it to regenerate:

    <comfy-venv-python> build_workflows.py

It writes the JSON next to itself and validates every API graph against a
live ComfyUI's /object_info (or a cached copy passed with --object-info).
Validation is static -- nothing is submitted and no model loads. Building does
import ComfyUI core, which opens a CUDA context when a card is visible; while
another process renders, run it as `CUDA_VISIBLE_DEVICES= <comfy-venv-python>
build_workflows.py` and core takes its CPU path (`_core_cpu_when_no_card`,
`docs/ops/checks.md` "While a render is on the card").

**Generation is byte-deterministic, and checking that the shipped graphs are
current costs about twelve seconds and needs no server:**

    build_workflows.py --out "$TMP" --no-validate && diff -rq "$TMP" workflows

Zero differing files means the tree matches this file. Measured 2026-08-31 by
two sessions independently, at 11.4s, 11.6s and 12.1s, no diff each time.
Nobody knew this was cheap, which is why the rule above ("nothing is true of a
graph until it is rebuilt") had been enforced by remembering to run it.

The file COUNT is deliberately not quoted here. The first version said 157,
which is neither the 156 at the top level nor the 159 including `bench/`, and
no reader's next action changes on the number -- the command's own output is
the answer. The rule (`docs/ops/prose_measurements.md`): substitute a different plausible
value, and if nothing changes, the number is decorative.

Deliberately NOT a check in `bench/`. The state it catches -- generator edited,
graphs not rebuilt -- is real, and it happened on 2026-08-31 when this file
emitted `head_strength -1.0` while all 20 shipped graphs still carried 1.0. But
that divergence lived under an hour and was caught by reading `git status`
inside the session that made it, so it is not an escape. And a gate asserting
freshness is CORRECTLY red for most of any session that touches this file,
which is the shape people learn to run last. Freshness matters at COMMIT: if
this is ever wanted as a gate, it belongs in the pre-commit hook, where it
fires once at the moment the answer matters. What would change that: a
divergence that actually ships, i.e. survives the session that made it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

# Registry id from pyproject's [tool.comfy], and the nodes this pack owns.
# Kept beside each other so a node added to one and not the other is visible.
_CNR_ID = "comfyui-h3-explorations"
_OUR_NODES = {
    "MiniMaxH3SageAttention",
    "MiniMaxH3Resolution", "MiniMaxH3Preflight",
    "MiniMaxH3ProvenanceStamp", "MiniMaxH3FreezeAudio", "MiniMaxH3FreezeAudioWindow",
    "MiniMaxH3EncodeTrack", "MiniMaxH3AudioAttentionGain",
    "MiniMaxH3AudioFreezeSong", "MiniMaxH3PromptList",
    "MiniMaxH3GuideLatent",
    "MiniMaxH3SoundCues", "MiniMaxH3AppendSpriteTrajectory",
    "MiniMaxH3AppendCameraTrajectory", "MiniMaxH3ExtractCameraTrajectory",
    "MiniMaxH3ImageSize", "MiniMaxH3ImageDownscale", "MiniMaxH3ImagePromptExpander",
    "MiniMaxH3EncodeImageReferences", "MiniMaxH3PromptOnImageReferences",
    "MiniMaxH3EncoderLens", "MiniMaxH3HiddenPreamble", "MiniMaxH3LensBlend", "MiniMaxH3EmptyLatent",
    "MiniMaxH3SpatialDirector", "MiniMaxH3DirectorHUD", "MiniMaxH3DepthBeatMask",
    "MiniMaxH3AutoEditPrompt", "MiniMaxH3PromptExpander",
    "MiniMaxH3QueryRouter", "MiniMaxH3SpatialQueryRouter", "MiniMaxH3SelfMaskRouter",
    "MiniMaxH3ClauseVolume", "MiniMaxH3ArticulationRouter",
    "MiniMaxH3AudioRefRouter", "MiniMaxH3AudioRefineMask",
    "MiniMaxH3FreezeAudioChannel", "MiniMaxH3UnfreezeAudioChannel",
    "MiniMaxH3DecodeAudio",
}

# Model names, sampler settings, canvas geometry and the SolAttn knobs all
# used to live here in duplicate with the bench. Single source is
# h3_config.py -- see its docstring for why that matters.
# Every shipped prompt is a prompt_bank/ entry, loaded by id; the constant
# names stay because the bench and the catalogue import them. Adopted
# 2026-09-03 (owner): one source of truth for prompt text.
from prompts import text as _bank_prompt  # noqa: E402
import prompts as _prompts  # noqa: E402
from h3_config import (  # noqa: E402
    DAILY_DIR, DAILY_GRAPHS, SINGLE_FRAME_DIR,
    CORE_LOADED_ENCODERS, DRAFT_VAE,
    CANVAS, FPS, LENGTH, LONG_LENGTH, LONG_WINDOW, MODELS,
    SAMPLING, SAGE_NODE, DENSE_BACKEND_NODE, DENSE_CHAINS, DEFAULT_DENSE_CHAIN, SEED, SIGMA_SHIFT, SOL_CORE_NODE, SOL_CORE_DEFAULTS,
    REF_VIDEO_LOADER, REF_QWEN_SHORT_EDGE, SEGMENTER, SUBJECT_TRACK, MASKED_SOURCE,
    MASKED_MOTION_STEPS, MASKED_MOTION_SOURCE, MASKED_PROMPT, MASKED_PROMPT_NODE,
    SAPIENS2, SUBJECT_PARTS, MASKED_PARTS_SOURCE, MASKED_PARTS_PROMPT,
    MASKED_UPPER_PARTS, MASKED_UPPER_SOURCE, MASKED_UPPER_PROMPT,
    CACHE_NODE, CACHE_NODE_CLASS,
    DISTILL_SAMPLING,
    REF_VIDEO_BUDGET,
    CAPTURE_REF_IMAGES,
    DIALOGUE_REF_IMAGES, REFVIEW2_SCENES,
    sol_for_graph,
    AUDIO_REFINE, LORA_BRANCH_NODE,
    PIKA_FL2VA_LORA, PIKA_FL2VA_SVD995_LORA, PIKA_REF2VA_LORA, PIKA_REF2VA_SVD995_LORA,
    PIKA_STRENGTH, PIKA_STEPS, PIKA_SAMPLER, PIKA_REF_SIZE_POLICY, PIKA_REF_UPSCALE,
    PIKA_MANUAL_SIGMAS, PIKA_MOTION_TRANSFER_IMAGES, PIKA_MOTION_TRANSFER_VIDEO,
    IMAGE_GRAPH_VAE,
    H3_IMAGE_UNET, H3_IMAGE_UNET_BF16, H3_IMAGE_ENCODER, H3_IMAGE_REFERENCES, H3_IMAGE_VAE, H3_IMAGE_SAMPLER, H3_IMAGE_MANUAL_SIGMAS,
    H3_IMAGE_MEGAPIXELS, H3_IMAGE_DELIVER_MEGAPIXELS, H3_IMAGE_MIN_GENERATION_MEGAPIXELS, H3_IMAGE_ASPECT_OF_PICTURE,
    GUIDE_LATENT_NODE, GUIDE_CHARACTER_SWAP_LORA, GUIDE_TASK_LORAS,
    SOUND_GUIDE_ISLANDS, SOUND_GUIDE_AUDIO_RELEASE_END, SOUND_GUIDE_EDIT_GUIDANCE,
    SOUND_CUES_NODE, SOUND_CUES_DEFAULTS, SPRITE_TRAJECTORY_NODE, SPRITE_TRAJECTORY_DEFAULTS,
    CAMERA_TRAJECTORY_NODE, CAMERA_TRAJECTORY_DEFAULTS,
    EXTRACT_CAMERA_TRAJECTORY_NODE, EXTRACT_CAMERA_TRAJECTORY_DEFAULTS,
    CAMERA_SPLAT_REF_IMAGES, CAMERA_SPLAT_VIDEO_RELEASE_END,
    DPAD_SOUND_REF_IMAGES, DPAD_SOUND_CUES, DPAD_VIDEO_RELEASE_END,
    SPATIAL_DIRECTOR_NODE, DEPTH_BEAT_MASK_NODE, SPATIAL_DIRECTOR_DEFAULTS,
    DIRECTOR_HUD_NODE, DIRECTOR_HUD_DEFAULTS,
    SPATIAL_PORTAL_REF_IMAGES, SPATIAL_PORTAL_EDIT_GUIDANCE, WORLD_TARGETS_EDIT_GUIDANCE,
    CONTROL_VECTOR_NODE, CONTROL_VECTOR_DEFAULTS, CONTROL_VECTOR_OPTIONAL_DEFAULTS, LAYER_NORM_MATCH_NODE,
    STEER_NODE, STEER_DEFAULTS, QUERY_ROUTER_NODE, SPATIAL_QUERY_ROUTER_NODE, SELF_MASK_ROUTER_NODE,
    RELEASE_REFERENCES_NODE, RELEASE_REFERENCES_DEFAULTS,
    WORD_VECTOR_NODE, WORD_VECTOR_DEFAULTS, LOAD_CONTROL_VECTOR_NODE,
    EDIT_GUIDANCE_STREAMS, EDIT_GUIDANCE_DEFAULTS,
    DUAL_CHANNEL_COVER_DEFAULTS, THREE_REF_COVER_DEFAULTS,
    refine_scheduler_ids,
)


def _composed_from_bank(composed: str) -> str:
    """The bank's copy of a COMPOSED prompt, refusing one that is not in it.

    `_ref_prompt` builds a ref2va prompt from the role tables rather than
    from one literal, so before 2026-09-03 its output was the one class of
    shipped prompt with no home outside the graphs: `prompt_catalogue.md`
    named those scenes `derived:<graph>` because no constant held them and
    nothing could name them. The composition is still what decides the text
    -- the role tables are the reason a prompt declares exactly the labels
    its arm wires -- so this does not replace it. It joins it to the bank:
    compose, look the result up by its own text, and ship the bank's copy.

    So the invariant `prompts.py` states holds for composed prompts too: a
    prompt that is not in the bank cannot ship. A new reference combination
    fails the build here, naming the file to write, rather than emitting a
    graph carrying text no record can identify.
    """
    from prompts import identify  # local: keeps the module import list flat
    pid = identify(composed)
    if pid is None:
        raise SystemExit(
            "a composed prompt is not in the bank. Write it to "
            "prompt_bank/<id>.txt, add its manifest entry (mode ref2va needs "
            "a donor), run bench/build_prompt_bank.py, then rebuild:\n\n"
            + composed)
    return _bank_prompt(pid)


def _retimed_from_bank(prompt_id: str, alignment, length: int) -> str:
    """A keyframe prompt from the bank with its Part One line re-resolved.

    The two keyframe defaults are the one place a shipped prompt is
    genuinely parametric: `base_en.md:14-31` puts the effective duration in
    the alignment sentence to two decimals, so the text a graph carries is a
    function of its frame count. Typing the duration into the bank file and
    stopping there would make the bank right for one length and silently
    wrong for every other -- the defect `fl2v_prompt` was written as a
    function to avoid.

    So the bank holds the whole prompt at the frame count its manifest entry
    declares, which is what `--check` grades and what a reader sees, and this
    swaps the first paragraph for the same sentence resolved at `length`.
    The equality assertion is the join: the template and the bank must agree
    at the declared count, so editing either alone fails the build.
    """
    from prompts import entry as _bank_entry
    text = _bank_prompt(prompt_id)
    head, sep, rest = text.partition("\n\n")
    declared = _bank_entry(prompt_id)["frames"]
    want = alignment(duration_of(snap_length(declared)))
    if head != want:
        raise SystemExit(
            f"prompt_bank/{prompt_id}.txt's Part One line is not the one this "
            f"generator resolves at its declared {declared} frames.\n"
            f"  bank:      {head}\n  generator: {want}")
    return alignment(duration_of(snap_length(length))) + sep + rest


# The Sol-Attn node every graph wires. Fourth node in this slot: kijai's Triton
# pack (`SolAttnPatch`) until 2026-08-14, the vendored upstream CUDA node
# (`SolAttnMiniMax`), ours (`MiniMaxH3SolAttn`) from 2026-08-30, and
# `MiniMaxH3Sol` from the redesign (2026-09-27,
# `docs/archive/2026-09-27_sol_node_redesign.md`). A new node id rather than
# an edit, because editor-saved graphs match `widgets_values` by position;
# `MiniMaxH3SolAttn` is deleted once every graph here is regenerated.
SOL_NODE = "MiniMaxH3Sol"

# `token_routing` is a DynamicCombo: its `custom` option brings a `blocks`
# input, which the API form keys under the combo's id with a dot,
# `token_routing.blocks`, and ComfyUI regroups into the dict the node receives
# (`comfy_api/latest/_io.py::build_nested_inputs`).
SOL_ROUTING_NESTED = {"custom": ("blocks",)}
# The node's widgets in declared order (`model` is a socket).
SOL_WIDGETS = ("tau", "quantizer", "dense_blocks", "sink_conditioning", "token_routing",
               "start_percent", "end_percent", "min_tokens", "verbose")
# The optional `rows` DynamicCombo (`sol_attn_h3.py::ROWS_PER_SEGMENT`), which a
# recipe carries as `rows` plus `rows.<input>` keys, the way `token_routing`
# carries `token_routing.blocks`. No shipped recipe sets it yet; a recipe
# without it emits no `rows` key and the node runs `as sink_conditioning`.
SOL_ROWS_NESTED = {"per segment": ("text_rows", "reference_rows", "audio_rows",
                                   "video_reference_rows")}


def _distill(lora, key):
    """Sampler/scheduler default for one graph, from whether it carries a distill.

    Owner decision 2026-08-27: every arm running a distillation LoRA samples on
    `DISTILL_SAMPLING` -- euler/simple -- and everything else keeps `SAMPLING`.
    Derived from what the graph IS rather than retyped per call site. Passing
    `sampler_name=` at a call site still wins, so a deliberate deviation stays
    possible and stays visible.
    """
    if lora:
        return DISTILL_SAMPLING["sampler" if key == "sampler" else "scheduler"]
    return SAMPLING[key]


def sol_api_inputs(sol):
    """API-form inputs for the Sol node from a recipe dict (SOL_RECOMMENDED_CUDA
    and its overrides). A custom token-routing list travels as
    `token_routing.blocks`, per-segment rows as `rows.<input>`; a key the
    node does not declare is refused here rather than at queue time."""
    nested = SOL_ROUTING_NESTED.get(sol.get("token_routing"), ())
    known = set(SOL_WIDGETS) | {f"token_routing.{k}" for k in nested}
    if "rows" in sol:
        known |= {"rows"} | {f"rows.{k}" for k in SOL_ROWS_NESTED.get(sol["rows"], ())}
    unknown = sorted(set(sol) - known)
    if unknown:
        raise KeyError(f"Sol config carries {unknown}, which {SOL_NODE} does not declare "
                       f"(token_routing {sol.get('token_routing')!r})")
    return dict(sol)


# Prompts for the long presets (362 frames, 15.083s). A 15s request needs a
# shot timeline, not one continuous beat -- numbered shots (the guide's format
# puts a time on every later shot header; the house writes none, `docs/prompting/prompting.md`
# section 3.1), and a 15s request against a 6s prompt leaves the model twelve
# seconds it was never told about.
#
# Laid out per the owner's v6 t2v conditioning format (2026-08-20): each field
# name alone on its line, content on the next, one empty line between fields,
# `N/A` for an empty field.
#
# **Rewritten 2026-08-22, and this is a content change, not a reformat.** The
# previous prompt ran four shots of a cyclist in heavy rain and had NO dialogue.
# Two things were wrong with it:
#
#   No speech. H3 generates dialogue, the guide devotes section 4.4 to asking
#   for it, and nothing shipped here exercised that path. All three below use
#   two speakers: the identifying phrase, the (S1)/(S2) id, the action and the
#   delivery sit OUTSIDE `<d>`, only the language tag and verbatim words sit
#   inside, and each block is followed by the speaker's lips closing.
#
#   Its soundscape asked for continuous texture -- "steady heavy rain on
#   asphalt and metal, tyre hiss through standing water" -- and the 4-step
#   students render that as a TONE. Measured 2026-08-22
#   (`data/results/2026-08-22_audio_hum.json`): a 400 Hz peak 16-25 dB above
#   its own noise floor under a turbo LoRA, 5.7 dB on base, against 0.3 dB in
#   clips asking for "natural ambient atmosphere". The soundscapes below are
#   EVENT-driven -- crates, coins, a drawer latching -- not continuous hiss.
#
# **The default carries `<d>` and nothing else, deliberately.** The other five
# markers are undocumented in the guide and their encoder rows are UNTRAINED
# (`bench/audit_h3_token_embeddings.py`), so what they do is unmeasured -- and if
# `<|caption_start|>` burns text into the frame, a default carrying one would
# put text in every shipped t2v render. They live in the two opt-in scenes
# instead, where a test can reach them without contaminating the default.
#
# **Changing this makes every prior t2v render a different sample**, which is a
# non-event for comparisons wholly before or wholly after, but means a number
# from before today cannot sit beside one from after without saying so.
#
# Marker coverage across the set is all seven: `<d>`/`</d>` everywhere,
# `<|lyrics_start|>`/`<|lyrics_end|>` in the rehearsal scene wrapping the sung
# `<d>` blocks, `<|caption_start|>`/`<|caption_end|>` and `<|cutoff|>` in the
# clinic scene. Patterns follow `bench/audit_h3_marker_tokenization.py`'s
# scenes, which are the only worked examples of the five the guide omits.
# `t2va_covered_market` is the long preset's scene. An earlier text of it broke
# the guide's camera vocabulary and its identity-at-first-appearance rule and
# graded GREEN, because nothing then checked them; the rules, and which
# readings of the guide are NOT rules, are `docs/prompting/prompting.md` sections 4, 5.2
# and 8, and the escape that led to `bench/check_camera_vocabulary.py` is the
# row in `docs/ops/checks.md`. The owner disqualified that text as a SAMPLE on
# 2026-08-27 (`docs/research/pdd/queued_arms.md`): a render of it is evidence
# about that text only, and clips of this scene rendered before 2026-08-28 are
# not matched-seed comparable with later ones. This block used to restate the
# rules item by item and was a second copy of the manual.

LONG_T2V_PROMPT = _bank_prompt("t2va_covered_market")
SOUND_GUIDE_T2V_PROMPT = _bank_prompt("t2va_offpath_tortoise_sound_guide")
DPAD_SOUND_REF2V_PROMPT = _bank_prompt("ref2va_dpad_tortoise_sound_cues")
CAMERA_SPLAT_REF2V_PROMPT = _bank_prompt("ref2va_camera_splat_study_room")
SPATIAL_PORTAL_T2V_PROMPT = _bank_prompt("t2va_spatial_reality_portal")
SPATIAL_PORTAL_REF2V_PROMPT = _bank_prompt("ref2va_spatial_reality_portal")
SPATIAL_PORTAL_I2V_PROMPT = _bank_prompt("i2va_spatial_reality_portal")
WORLD_TARGETS_REF2V_PROMPT = _bank_prompt("ref2va_genie_world_targets")
DUAL_CHANNEL_COVER_REF2V_PROMPT = _bank_prompt("ref2va_dual_channel_cover")
THREE_REF_COVER_PASS1_PROMPT = _bank_prompt("ref2va_3ref_cover_pass1")
THREE_REF_COVER_REF2V_PROMPT = _bank_prompt("ref2va_3ref_cover_2pass")

_BINAURAL_SHARED_DIALOGUE_TURNS = (
    "The woman, with a low measured voice (S1), says clearly: <d>[English] You said tomorrow.</d> "
    "The man, with a low gravelly baritone (S2), answers at once: <d>[English] It moved.</d> "
    "She presses: <d>[English] To when?</d> "
    "He replies: <d>[English] Tonight.</d>"
)
SPATIAL_BINAURAL_STAIRWELL_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, handheld on 35mm, a medium two-shot frames "
    "a woman with dark shoulder-length hair in a charcoal wool coat facing a man with a close-cropped beard in a "
    f"navy jacket on a poured concrete stairwell landing, lit hard from a caged bulb overhead. {_BINAURAL_SHARED_DIALOGUE_TURNS} "
    "The camera shakes slightly with the operator's breathing.\n\n"
    "overall_soundscape: Close dry handheld room tone inside a poured-concrete stairwell with subtle acoustic decay "
    "and a faint 60 Hz electrical hum from the caged bulb overhead.\n\n"
    "non_diegetic_music: N/A"
)
SELF_MASK_CONTRASTIVE_COURTYARD_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, locked-off wide static camera on 35mm tripod "
    "framing a quiet sunlit European limestone cloister courtyard with weathered stone arches, terracotta tile roofs, "
    "and empty cobbled flagstones. A woman in a long crimson wool coat enters from the far left edge of the frame and "
    "walks briskly and steadily across the wide cobbled courtyard from left to right in full-body profile. At the same "
    "moment a man in a bright yellow raincoat enters from the far right edge of the frame and walks briskly and steadily "
    "across the courtyard from right to left in full-body profile. They pass each other in the middle of the courtyard "
    "without stopping and continue toward the opposite archways, each casting a crisp shadow across the sunlit stones.\n\n"
    "overall_soundscape: Two sets of steady footsteps, crisp leather heels and soft rubber soles, crossing dry cobbled "
    "flagstones in opposite directions in an open stone courtyard, accompanied by gentle afternoon breeze and distant "
    "birdsong.\n\n"
    "non_diegetic_music: N/A"
)
SPATIAL_BINAURAL_FERRY_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, handheld on 35mm, a medium two-shot frames "
    "a woman with dark shoulder-length hair in a charcoal cashmere coat facing a man with a close-cropped beard in "
    "a navy trench coat at the wet stern rail of a night commuter ferry, deck lamps throwing hazy halos through heavy "
    f"harbor fog. {_BINAURAL_SHARED_DIALOGUE_TURNS} Wind flutters their heavy coat lapels.\n\n"
    "overall_soundscape: Deep marine diesel engine rumble vibrates through steel deck plating beneath rushing ferry "
    "wake water, cold harbor wind, creaking wet steel cables, and a distant foghorn moaning across dark water.\n\n"
    "non_diegetic_music: N/A"
)
MV_VIOLIN_FREEZE_BASE_PROMPT = (
    "integrated_multimodal_description:\n"
    "Live-action, warm 35mm film grain, medium tracking shot along a sunlit rustic European cobblestone alley at golden hour, "
    "warm limestone walls, terraced café shutters, and ivy balconies framing a focused street violinist wearing a dark olive wool coat "
    "playing an aged honey-spruce violin vigorously in crisp synchronized rhythm with a driving instrumental groove, his bow arm "
    "drawing swift rhythmic strokes across the strings while warm dust motes glint in slanted sunlight. He keeps his lips closed.\n\n"
    "overall_soundscape:\nDriving percussive acoustic groove with crisp bowed violin rhythm.\n\nnon_diegetic_music:\nN/A"
)
MV_VIOLIN_BEATDROP_PROMPT = (
    "integrated_multimodal_description:\n"
    "Midnight rain-drenched cyberpunk neon rooftop concert overlooking towering holographic skyscrapers, wet reflective black concrete floor splashed "
    "with pulsing crimson, cyan, and violet rim-lighting and sparkling rain mist around an electric neon street violinist wearing a sleek black iridescent jacket "
    "playing an illuminated crystal violin aggressively on the downbeat, glowing laser beams sweeping behind him.\n\n"
    "overall_soundscape:\nMassive reverberant stadium electronic rock drop with crisp violin lead.\n\nnon_diegetic_music:\nN/A"
)
MV_REF2V_FREEZE_BASE_PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the person shown in <Picture 1>, wearing a tailored dark olive wool coat and playing an aged honey-spruce violin.\n\n"
    "summary:\n"
    "[reference generation] In one continuous medium tracking shot along a sunlit cobblestone alley at golden hour, "
    "<Subject 1> plays an antique violin in crisp synchronized rhythm with the frozen groove track.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1]): partially_preserved - facial identity, hair, and build from <Picture 1>; "
    "wardrobe adapted to the wool coat and violin performance.\n\n"
    "detailed_description:\n"
    "[Shot 1] Live-action, warm 35mm film grain, a medium tracking shot along a sunlit rustic European cobblestone alley at golden hour "
    "frames <Subject 1> playing an aged honey-spruce violin in crisp synchronized rhythm with a driving instrumental groove, his bow arm "
    "drawing swift rhythmic strokes across the strings while warm dust motes glint in slanted sunlight. He keeps his lips closed and produces no vocal sound.\n\n"
    "overall_soundscape: Driving percussive acoustic groove with crisp bowed violin rhythm in open cobblestone alley air.\n\n"
    "non_diegetic_music: N/A"
)
MV_REF2V_BEATDROP_PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the exact same person shown in <Picture 1>, wearing a sleek black iridescent jacket and playing a honey-spruce violin on a midnight neon rooftop.\n\n"
    "summary:\n"
    "[reference generation] In a dramatic sweeping rooftop shot at midnight, <Subject 1> plays violin intensely through neon-lit rain mist on the musical drop.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1]): partially_preserved - facial identity, hair, and build from <Picture 1>; "
    "lighting and setting replaced by the rain-drenched midnight neon rooftop.\n\n"
    "detailed_description:\n"
    "[Shot 1] Live-action, anamorphic 35mm cinema, a sweeping low-angle shot on a rain-drenched midnight neon rooftop overlooking glowing skyscrapers "
    "frames <Subject 1> playing the violin aggressively on a massive downbeat as pulsing cyan and violet rim light cuts through sparkling rain mist "
    "and wet concrete reflections. The camera arcs swiftly around him. He keeps his lips closed and produces no vocal sound.\n\n"
    "overall_soundscape: Massive reverberant electronic-orchestral drop with soaring violin lead and rushing midnight rooftop rain.\n\n"
    "non_diegetic_music: N/A"
)
MIDAS_WALK_WINTER_REF2V_PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the tortoise carrying a single lit white birthday candle on its domed shell from <Picture 1>, "
    "following the continuous left-to-right stride path across the courtyard floor from <Video 1>.\n"
    "<Video 1> provides only the steady left-to-right horizontal trajectory across the ground; its flat grey background is ignored.\n\n"
    "summary:\n"
    "[reference generation] In one continuous static wide shot inside an antique limestone abbey cloister courtyard, "
    "<Subject 1> walks steadily from left to right across frost-covered frozen flagstones under pale overcast winter gloom.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1]): fully_preserved - patterned scuted shell, scaly legs, and upright lit white birthday candle.\n"
    "<Video 1> (motion source): attribute_transfer - left-to-right walk progression only.\n\n"
    "detailed_description:\n"
    "[Shot 1] Live-action, static wide camera angle inside a silent snow-dusted monochrome stone cloister courtyard in deep winter freeze. "
    "Pale hoarfrost coats bare dormant rose brambles, dry grey flagstone arches, and dead winter moss in muted desaturated winter slate light. "
    "<Subject 1> strides steadily from left to right across the frosty cobblestones following the path from <Video 1>, its candle flame glowing softly against the cold air.\n\n"
    "overall_soundscape: Cold hushed winter wind sighs softly across frozen flagstones under delicate crunchy footsteps on frost.\n\n"
    "non_diegetic_music: Sparse, cold frozen glass celesta notes."
)
MIDAS_WALK_SPRING_REF2V_PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the tortoise carrying a single lit white birthday candle on its domed shell from <Picture 1>, "
    "following the continuous left-to-right stride path across the courtyard floor from <Video 1>.\n"
    "<Video 1> provides only the steady left-to-right horizontal trajectory across the ground; its flat grey background is ignored.\n\n"
    "summary:\n"
    "[reference generation] In one continuous static wide shot inside the exact same antique limestone abbey cloister courtyard, "
    "<Subject 1> walks steadily from left to right as lush emerald spring wildflowers, golden sunbeams, climbing roses, and vivid green moss bloom across the stones.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1]): fully_preserved - patterned scuted shell, scaly legs, and upright lit white birthday candle.\n"
    "<Video 1> (motion source): attribute_transfer - left-to-right walk progression only.\n\n"
    "detailed_description:\n"
    "[Shot 1] Live-action, static wide camera angle inside the exact same sunlit limestone abbey cloister courtyard bursting into vibrant golden spring bloom. "
    "Warm amber morning sunlight streams over moss-covered flagstones sprouted with golden buttercups, violet clover, lush ivy arches, and cascading pink wildflowers while pollen drifts through sunlit air. "
    "<Subject 1> strides steadily from left to right across the flower-strewn sunlit stones following the exact trajectory from <Video 1>.\n\n"
    "overall_soundscape: Cheerful spring songbirds chirp vibrantly around cascading courtyard fountain water, soft warm leaves rustle, and claws click against warm stone.\n\n"
    "non_diegetic_music: Warm lyrical blooming harp arpeggios and gentle bright strings."
)
AUDIO_TRANSIENTS_STUDY_BASE_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Live-action, warm 35mm medium shot inside a quiet candlelit "
    "mahogany study at night as an archivist in tweed turns parchment pages beneath a brass desk lamp; at <1.8 seconds>, "
    "a sudden deafening thunderclap explodes right outside the tall rain-lashed window.\n\n"
    "overall_soundscape: Quiet turning parchment pages and soft steady rain, shattered at 1.8 seconds by an explosive "
    "close-range thunderbolt crack and rumbling echo.\n\n"
    "non_diegetic_music: N/A"
)
AUDIO_TRANSIENTS_STUDY_REGION_PROMPT = (
    "integrated_multimodal_description: [Shot 1] Blinding electric-cyan plasma lightning storm flooding the entire "
    "mahogany study in stark cobalt-white UV arc flashes, glowing ozone sparks, and razor-sharp violet window mullions "
    "as parchment papers flutter in shockwave light.\n\n"
    "overall_soundscape: Explosive close-range thunderbolt crack and crackling electric ozone.\n\n"
    "non_diegetic_music: N/A"
)
PORTAL_TEAR_ROOM_BASE_I2V_PROMPT = (
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, holding the exact framing, lighting, layout, and composition "
    "established in <Picture 1>, a static medium-wide shot inside a sunlit mid-century study with a cognac leather armchair and oak coffee "
    "table grounded in the foreground before a clean cream plaster back wall and closed oak doorway. Dust motes drift gently in calm afternoon "
    "light while foreground furniture stays rock steady on a locked tripod.\n\n"
    "overall_soundscape: Calm indoor study room tone with faint afternoon air currents and a sharp heavy structural thud at 0.5 seconds.\n\n"
    "non_diegetic_music: N/A"
)
PORTAL_TEAR_ROOM_RIFT_I2V_PROMPT = (
    "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n\n"
    "integrated_multimodal_description: [Shot 1] Live-action, cinematic, holding the exact camera framing and foreground oak coffee table "
    "and cognac leather armchair from <Picture 1>, the distant cream plaster back wall violently ruptures into a roaring jagged dimensional portal "
    "of swirling molten-orange volcanic lava, obsidian rock shards, and blazing electric-cyan plasma arcs whose intense radiant firelight and cyan "
    "rim glow spill forward across the solid foreground furniture on a locked tripod.\n\n"
    "overall_soundscape: Massive tectonic crack at 0.5 seconds erupting into a deep sub-bass dimensional rift roar, crackling plasma arcs, and swirling embers.\n\n"
    "non_diegetic_music: Deep ominous low-end sub-bass drone."
)
_DUAL_REF_SPLIT_DIALOGUE = (
    "On the left half, <Subject 1>, with a gravelly aged baritone (S1), speaks calmly across the walnut table: "
    "<d>[English] The package crossed borders.</d> "
    "On the right half, <Subject 2>, with a crisp bright contralto (S2), replies without blinking: "
    "<d>[English] Then open the gate.</d>"
)
DUAL_REF_SPLIT_LEFT_PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the weathered older man wearing a dark peaked uniform cap and frayed coat with a red talisman seal on his cheek from <Picture 1>, "
    "seated clearly on the left half of the frame.\n"
    "<Subject 2> is the young blonde woman with long wavy golden hair and dark knit sweater from <Picture 2>, seated across the table on the right half.\n\n"
    "summary:\n"
    "[reference generation] In one continuous static medium two-shot across a shared foreground walnut table, <Subject 1> sits on the left half "
    "in a warm amber candlelit 1940s wood-paneled detective study while <Subject 2> sits on the right half.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1]): fully_preserved - dark peaked uniform cap, weathered face, talisman seal, and frayed collar from <Picture 1>.\n"
    "<Subject 2> (appears in [Shot 1]): fully_preserved - wavy blonde hair, blue eyes, and dark knit sweater from <Picture 2>.\n\n"
    "detailed_description:\n"
    "[Shot 1] Live-action, cinematic 35mm medium two-shot on a locked tripod spanning two halves joined across one shared continuous dark walnut foreground table. "
    "On the left half inside a warm amber tungsten and candlelit 1940s mahogany detective study with venetian blinds and rain droplets on warm brass lamps, "
    "<Subject 1> from <Picture 1> sits angled rightward toward <Subject 2> from <Picture 2> on the right half. "
    f"{_DUAL_REF_SPLIT_DIALOGUE} "
    "Neither rises from the table as subtle natural breathing and warm candle flicker animate the left study.\n\n"
    "overall_soundscape: Warm dry vintage walnut study tone, soft mantelpiece clock ticking, and muffled warm rain on glass.\n\n"
    "non_diegetic_music: N/A"
)
DUAL_REF_SPLIT_RIGHT_PROMPT = (
    "subject_definitions:\n"
    "<Subject 1> is the weathered older man wearing a dark peaked uniform cap and frayed coat from <Picture 1>, seated on the left half.\n"
    "<Subject 2> is the young blonde woman with long wavy golden hair, bright blue eyes, and dark charcoal knit sweater from <Picture 2>, "
    "seated clearly on the right half of the frame.\n\n"
    "summary:\n"
    "[reference generation] In one continuous static medium two-shot across a shared foreground walnut table, <Subject 2> sits on the right half "
    "inside a midnight neon cyberpunk Tokyo rain cafe beside glowing cyan and magenta holographic windows while <Subject 1> sits on the left half.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1]): fully_preserved - dark peaked uniform cap, weathered face, and frayed coat from <Picture 1>.\n"
    "<Subject 2> (appears in [Shot 1]): fully_preserved - wavy blonde hair, freckles, blue eyes, and dark charcoal knit sweater from <Picture 2>.\n\n"
    "detailed_description:\n"
    "[Shot 1] Live-action, cinematic 35mm medium two-shot on a locked tripod spanning two halves joined across one shared continuous dark walnut foreground table. "
    "On the right half inside a midnight neon-cyan and hot-magenta rain-streaked Tokyo cyberpunk window booth with glowing holographic rain reflections across dark glass, "
    "<Subject 2> from <Picture 2> sits angled leftward toward <Subject 1> from <Picture 1> on the left half. "
    f"{_DUAL_REF_SPLIT_DIALOGUE} "
    "Neon reflections shimmer softly across the polished walnut edge as <Subject 2> listens calmly.\n\n"
    "overall_soundscape: Wet midnight neon transformer hum, heavy sidewalk downpour against rain-streaked glass, and crisp urban static.\n\n"
    "non_diegetic_music: N/A"
)
# The bench pair's scene (see the bench block near the end of main).
BENCH_T2V_PROMPT = _bank_prompt("t2va_frontier_standoff")

# Sung lines: the lyrics markers WRAP one or more `<d>` blocks rather than
# replacing them.
T2V_REHEARSAL_PROMPT = _bank_prompt("t2va_rehearsal_room")

# On-screen text and a line truncated by the end of the clip. `<|cutoff|>` sits
# directly against the closing `</d>` with no full stop between -- a full stop
# before it is dragged into `.<` by BPE on an unpatched tokenizer, so the
# spacing is load-bearing (`docs/archive/comfyui_vendor_gaps.md`).
T2V_CLINIC_PROMPT = _bank_prompt("t2va_clinic_corridor")


#: **The baseline t2v scene set (owner decision, 2026-08-22).** Future tests
#: draw from this rather than from one scene: three settings, three sound
#: worlds, three speaker pairs, so a result that only holds in a market aisle
#: is visible as such. It replaced a single cyclist-in-rain prompt that every
#: t2v measurement in this repo had been taken on.
#:
#: `market` is also the shipped graph default, and is the only one carrying no
#: marker beyond `<d>` -- see the note above the prompts for why the untested
#: five stay out of a default.
#:
#: Ordered, and the order is the sweep order. Keep it stable: a scene set that
#: reorders makes "scene 2" mean different things in two records.
# **The stress scenes, added 2026-08-22.** The three above are each one thing
# done properly; these two are everything at once, which is a different test.
# Fast two-person exchanges overlapping, singing over the top, high motion and
# fast reframing, and burned-in text, all inside 15.083s. Four shots each, so
# the cut rate is roughly one every 3.5 seconds.
#
# The point is that the scenes above cannot fail in an interesting way. A
# single speaker in a quiet room either works or does not; it will not show
# speaker identity bleeding between two voices under motion, or singing
# collapsing into speech, or a caption surviving a whip pan. **These are for
# finding the failure, not for judging quality** -- read them as briefs met.
T2V_SUBWAY_PROMPT = _bank_prompt("t2va_subway_platform")

T2V_KITCHEN_PROMPT = _bank_prompt("t2va_restaurant_kitchen")


T2V_SCENES = {
    "market": LONG_T2V_PROMPT,
    "rehearsal": T2V_REHEARSAL_PROMPT,
    "clinic": T2V_CLINIC_PROMPT,
    "subway": T2V_SUBWAY_PROMPT,
    "kitchen": T2V_KITCHEN_PROMPT,
}


# h264-mp4 rather than h265 or an nvenc variant: software x264 at crf 19 is
# the most portable mp4 there is, and the nvenc paths trade quality per bit
# for encode speed on a file that takes seconds to write next to a render
# that takes minutes. Switch to video/h265-mp4 if size matters more than
# playing everywhere.
VIDEO_FORMAT = "video/h264-mp4"

# Placeholder input filenames. These are whatever the local install happens
# to have; swap them for your own before running an i2v or r2v graph.
# A reference VIDEO is an IMAGE batch, not a VIDEO: `ref_videos.ref_video_0`
# takes frames. A VHS loader (`h3_config.REF_VIDEO_LOADER` says which) because
# VHS's loaders expose `force_rate`, and force_rate=24 is not optional here.
# ComfyUI's node has no fps input at all and assumes 24 twice over -- for the DiT's temporal clock
# and for the `<T.T seconds>` labels the conditioner reads -- while the
# reference pipeline resamples onto 24 from the rate the container reports.
# A 30 fps source left at force_rate=0 is conditioned at the wrong speed,
# silently, and diffusers' own docstring flags exactly this.
# 960x544, 25 fps, 14.4s, WITH an audio track. Three properties earn it: 25 fps
# so force_rate=24 has visible work to do, a soundtrack so the paired <Audio 1>
# path is exercised rather than skipped, and a length that MATCHES the render.
#
# **Trimmed from a 19.56s original on 2026-08-22, and the trim is the point.**
# The model tops out at 362 frames / 15.083s -- `MiniMaxH3Resolution`'s tooltip
# and `h3_rules.MAX_LENGTH` -- so 4.46s of that source, 23% of a continuous
# monologue, was cut wherever 362 frames happened to land. The reference kept
# talking past the end of the render and the last third of every render
# drifted; the owner heard it before any measure showed it, and
# `data/results/2026-08-22_swap_prompt_verdict_362.json` has the per-third
# numbers. The cut is at 14.375s, inside a 0.3s silence at -56 dB, so the
# utterance ENDS rather than being interrupted -- and 14.375 * 24 is a whole
# `17n+5` count, the one `REF_VIDEO_LENGTH` renders at (`h3_config.REF_CLIP_SECONDS`).
#
# **Still 25 fps on purpose.** Trimming to 24 would have made `force_rate=24` a
# no-op and quietly retired the fps hazard this clip exists to exercise. The
# problem was the length, so only the length changed.
#
# The 19.56s original stays in the input root, referenced by nothing.
# In the input ROOT, not `h3_refs/`: the VHS loader's `video` widget is a combo
# of root filenames and lists no subfolder paths, so a graph naming one fails
# the served-schema validation. Found by that validation, which is what it is
# for. The `h3ref_` prefix keeps it grouped with the fps probe clips instead.
PLACEHOLDER_VIDEO = "h3ref_diner_monologue_25fps_14s.mp4"
# Kept in the input directory but used by NO shipped graph. They exist to make
# the force_rate hazard reproducible: three 6.00-second clips trimmed to differ
# only in frame rate, so the 0% / +4.2% / +25.0% timeline errors in the note
# below can be re-derived rather than trusted. Built with
#   ffmpeg -ss 2 -t 6 -i <src> -c:v libx264 -crf 18 -c:a aac <dst>
# from LTX-2_00010-audio1.mp4 (24), 20260601_172336_00001-audio.mp4 (25) and
# The_Pavement_Turns_To_Carpet.mp4 (30). Safe to delete; nothing references them.
_FPS_PROBE_CLIPS = ("h3ref_24fps_6s.mp4", "h3ref_25fps_6s.mp4",
                    "h3ref_30fps_6s.mp4")
# Silent, for the video-only arm. **VHS RAISES when its audio output is wired
# on a clip with no audio stream** -- "VHS failed to extract audio from ..." --
# so a video-only graph has to leave that socket unwired rather than lean on
# the downstream node treating it as optional. Found by running it, not by
# reading: the graph validated fine and died at execution.
PLACEHOLDER_VIDEO_SILENT = "LTX-2_00065.mp4"
# Standalone audio reference. The reference refuses one that is not paired
# with at least one image or video, so it never appears alone here.
PLACEHOLDER_AUDIO = "4th-ninja-Breathless_Heights.mp3"
REF_VIDEO_FORCE_RATE = 24.0

# Verified present in ComfyUI's ACTUAL input directory, which on this install
# is not under the ComfyUI tree -- `folder_paths.get_input_directory()` is
# authoritative and a bare `ls ComfyUI/input` is not. Getting that wrong on
# 2026-08-13 produced a "29 of 30 combo entries are stale" conclusion that was
# entirely an artifact of looking in the wrong place.
PLACEHOLDER_IMAGE_A = "1-man.png"
PLACEHOLDER_IMAGE_B = "2-mountain_landscape.png"

# The LoadImage id of each reference slot, in socket order.
#
# **Fixed per slot rather than allocated in a loop.** `bench_e2e_h3.py` addresses
# the first slot as "15" by name, so a renumbering would silently point a bench
# at the wrong node. Slot 3 takes 34 because 26-33 and 40-43 are already spoken
# for in this graph.
#
# Slots 4-6 were added 2026-08-18 for the workload-grid count ladder. Typed
# append ids are allocated separately below, so these remain only the stable
# loader ids benches address. Slots 4-6 take 36, 38 and 45: 26-33 and 40-43 are
# spoken for (reference loaders, split path, plain chain), and 44 is the cache
# node. Each slot also reserved the next id for a `MiniMaxH3ReferenceFit`
# (24, 25, 35, 37, 39, 46), retired in 0.173.0 and no longer emitted.
_REF_IMAGE_NODES = ("15", "16", "34", "36", "38", "45")
# MiniMax-H3-Image accepts up to 16 reference stills (`MiniMaxH3ImagePromptExpander` /
# `MiniMaxH3EncodeImageReferences`); keep `_REF_IMAGE_NODES` at 6 so video `ref2va` and Studio's
# 6-slot tray contract stay unchanged, and allocate 201-210 for slots 7-16.
_H3_IMAGE_REF_NODES = _REF_IMAGE_NODES + tuple(str(i) for i in range(201, 211))

# Typed reference append nodes, in presentation order. The six image slots
# above plus one video and one standalone audio reference can consume all
# eight. These ids are outside the long-standing 1-47 API graph allocation so
# the migration does not renumber nodes that benches address directly.
_REF_APPEND_NODES = tuple(str(i) for i in range(50, 58))

# Prompt List ids on the song graphs, in chain order; nothing else here uses 90-97.
_PROMPT_LIST_NODES = tuple(str(i) for i in range(90, 98))

# The lists of the shipped prompt-list example (the owner asked for one,
# 2026-09-14; the values are the session's), as (name, values one per line,
# order, shuffle). The second shot of `prompt_bank/t2va_song_flicker_lists.txt`
# reads "a medium shot of her __place__, __motion__," and each value finishes
# that clause. Different lengths and orders, so the two turn over at
# different sections.
_SONG_FLICKER_LISTS = (
    ("place", "\n".join((
        "standing at the rain-streaked window of a bare concrete apartment",
        "leaning on the rail of a brutalist high-rise balcony above the city",
        "sitting alone by the window of an empty late-night train carriage as city lights slide past",
        "walking slowly down a wet, empty side street under a flickering sodium lamp",
        "sitting on a stairwell landing beneath a flickering fluorescent tube",
    )), "shuffled", 0),
    ("motion", "\n".join((
        "swaying slowly on the laid-back beat, eyes half closed",
        "tilting her head on each soft backbeat, arms folded against the cold",
        "turning slowly away from the camera, then glancing back over her shoulder",
        "pulling her sleeves down over her hands and nodding gently in time",
    )), "in_order", 0),
)

# The example's timeline: the section starts of `just-a-flicker.mp3` from the
# analysis the owner supplied (2026-09-14), so the place changes where the
# song changes section rather than where a window ends.
_SONG_FLICKER_TIMELINE = "\n".join((
    "00:00 intro", "00:10 verse", "00:32 chorus", "00:53 verse",
    "01:14 chorus", "01:35 bridge", "01:57 chorus", "02:18 outro",
))


#: The named attention modes an entry's `dense_attn` may carry. A mode gets a
#: name, never a number (bench/check_literal_widgets.py's rule, applied to the
#: generator's own extras).
# "ck" (2026-09-15): the community chain. ComfyUI core's Model Attention
# Backend node at h3_config.DENSE_BACKEND_NODE (kitchen's int8_attention, which
# rotates q/k before INT8 and is immune to the loud-channel mechanism) as the
# dense kernel, our Sol node on top, sage ABSENT. Added that morning to measure
# the block-49 effect on the chain most people run
# (data/results/2026-09-15_ck_int8_attention_block49.json); **the default
# since that evening, owner decision**, so an entry that names no mode gets it.
# "sage_sol" (2026-09-15): the chain every video graph shipped until then, sage
# under Sol, for the arms that must stay on it;
# bench/check_attention_defaults.py::FLOOR_STEMS says which and why.
_DENSE_ATTN_MODES = ("none", "sage", "sol", "ck", "sage_sol")


def _sol_with_overrides(extra: dict) -> dict:
    """The Sol config a GRAPHS entry carries: `h3_config.sol_for_graph` for
    its PDD state and step count, with the entry's `sol_overrides` laid over
    it. Overrides exist for the candidate graphs (2026-09-05): a window, a
    sink mode or a tau that the shipped recipe does not carry, baked into the
    widget so the owner can open the graph and render their own prompt on
    it. Every overridden field is a declared deviation in
    `bench/check_attention_defaults.py::DEVIATIONS`, which also asserts the
    deviation is real; an override that matches the recipe is refused here
    so a stale one cannot ride along as a no-op."""
    base = sol_for_graph(extra.get("steps", SAMPLING["steps"]))
    over = extra.get("sol_overrides") or {}
    unknown = sorted(set(over) - set(base))
    if unknown:
        raise SystemExit(f"sol_overrides names fields the recipe lacks: {unknown}")
    same = sorted(k for k, v in over.items() if base[k] == v)
    if same:
        raise SystemExit(f"sol_overrides restates the recipe's own value for {same}; "
                         "drop it or change it")
    return dict(base, **over)


def _attention_plan(extra: dict) -> tuple[bool, bool, str | None]:
    """(sage, sol_on, dense_mode) from one GRAPHS entry's extras.

    Default, since 2026-09-15 (owner): "ck", core's Model Attention Backend
    at h3_config.DENSE_BACKEND_NODE as the dense kernel and Sol on top, no
    sage. Until then the default was sage AND Sol, which is "sage_sol" now.
    The owner's standing direction (2026-08-17) is unchanged: Sol-Attn is on
    by default on every video workflow; `sol_on=False` bypasses it for a
    named test and leaves the dense kernel alone.

    `dense_attn` names the dense kernel, and it is a named mode rather than a
    flag because there are five:

      "ck"            the default: the kitchen backend node, Sol on unless
                      `sol_on=False`.
      "sage_sol"      sage with Sol on top, the chain every video graph
                      shipped until 2026-09-15, for the arms that must stay
                      on it (bench/check_attention_defaults.py::FLOOR_STEMS).
      True or "none"  neither a dense node nor Sol: whatever kernel ComfyUI
                      resolves on its own. For probes whose subject is a
                      numerical mechanism elsewhere in the model, since every
                      attention node changes numerics; and the PDD reference
                      arms, which replicate the vendor's Diffusers path.
      "sage"          sage with Sol ABSENT. Absent rather than bypassed, for
                      PDD: Sol skips attention adaptively per step, which is
                      incoherent against a fixed fused block schedule, and a
                      bypassed node in the graph is an invitation to switch
                      it on.
      "sol"           Sol with no dense node (2026-09-04, the owner's "maybe
                      it's better to try without sage at all"): Sol as
                      shipped over ComfyUI's stock attention, so the steps
                      outside Sol's window and Sol's own fallback run stock.
                      On an armed server the probe's counterfactual becomes
                      stock attention.

    An image (single-frame) arm runs dense on the kitchen backend with no Sol
    and no sage: one frame is far below Sol's token floor. Until 2026-11-10 an
    image arm without a guide carried sage alone, as the archived graphs did.
    """
    is_image = bool(extra.get("single_frame", False))
    dense = extra.get("dense_attn", False)
    dense_mode = ("none" if dense is True else dense) or None
    if dense_mode is not None and dense_mode not in _DENSE_ATTN_MODES:
        raise SystemExit(f"dense_attn={dense!r} is not one of {_DENSE_ATTN_MODES}")
    if dense_mode is None:
        if is_image:
            return False, False, "ck"
        dense_mode = DENSE_CHAINS[DEFAULT_DENSE_CHAIN]["dense_attn"]
    if dense_mode in ("sol", "ck", "sage_sol"):
        if is_image:
            raise SystemExit(f"dense_attn={dense_mode!r} names a Sol-over-dense video arm; "
                             "it cannot be an image arm")
        return dense_mode == "sage_sol", bool(extra.get("sol_on", True)), dense_mode
    return dense_mode == "sage", False, dense_mode


def _takes_default_chain(extra: dict) -> bool:
    """True for a GRAPHS entry whose dense kernel is the default's to choose:
    a video entry that names no `dense_attn`. Everything
    else is an arm about a particular chain and stays on it under `--chain`."""
    return (not extra.get("single_frame", False)
            and not extra.get("dense_attn", False))


def _on_chain(extra: dict, chain: str) -> dict:
    """A default-taking entry's extras, moved onto `chain`.

    The chain's keys from `h3_config.DENSE_CHAINS` are laid under the entry's
    own, so an entry that already names a `sage_mode` keeps it."""
    return {**DENSE_CHAINS[chain], **extra}


def _suffix_output_prefixes(wf: dict, chain: str) -> None:
    """Append `_<chain>` to every `filename_prefix` in a built graph, in place,
    so a clip from the alternate set cannot land on top of the shipped
    graph's. Done on the built graph because the builder derives a default
    prefix per task when the entry names none."""
    for node in wf.values():
        prefix = node.get("inputs", {}).get("filename_prefix")
        if isinstance(prefix, str):
            node["inputs"]["filename_prefix"] = f"{prefix}_{chain}"


def _is_distill_experiment(fname: str, extra: dict) -> bool:
    """A graph from the distill experiments (2026-09-25 on), not a shipped pick.

    Derived like the image split was: every `_savelat` or `_x0` twin (the
    experiments' instrumentation), and every `h3_probe_*` graph that runs a
    distill, whether a PDD or Pika LoRA or an audio refine pass.
    Entries that are experiments without being probes say so with
    `distill_experiment=True`. The shipped distill graphs
    (`h3_text_to_video_pdd`, the PDD ref and fl2v graphs) stay at the root.
    The FlashGen and FastH3 graphs this also matched were retired on
    2026-11-04 (`docs/ops/roadmap.md`, "Closed lanes"). The owner, 2026-09-27: "you and fastdude's modified/new
    workflows can go into a new subfolder called distill_experiments".
    """
    stem = fname.removesuffix(".json")
    if extra.get("distill_experiment") or stem.endswith(("_savelat", "_x0")):
        return True
    if not stem.startswith("h3_probe_"):
        return False
    lora = str((extra.get("lora") or ("",))[0]).lower()
    return bool("pika" in lora or extra.get("audio_refine"))


def _graph_dir(out, extra: dict, fname: str = ""):
    """Which directory under `workflows/` a graph is written to.

    **Derived from `single_frame`, never declared per graph.** The split is by
    use case -- video at the root, the experimental image gen/edit path in
    `image/` -- and "renders one frame" is exactly what makes a graph an image
    graph. A separate `image=True` flag would be a second source of truth for
    one fact, and the two would eventually disagree; the failure would be a
    graph in the wrong folder, which is invisible until a check that walks one
    folder stops seeing it.

    `h3_config.GRAPH_DIRS` is the matching list on the reading side. If a third
    use case ever appears, both have to learn about it.
    """
    if extra.get("single_frame"):
        return out / SINGLE_FRAME_DIR
    if extra.get("daily"):
        # What the owner renders with (`h3_config.DAILY_GRAPHS`): the one
        # folder that is declared, since use cannot be derived from a graph.
        return out / DAILY_DIR
    return out / "distill_experiments" if _is_distill_experiment(fname, extra) else out


def _ref_image_slots(ref_images_on: bool, ref_image_count: int,
                     ref_images: tuple[str, ...] | None):
    """[(load_id, filename)] for the reference images a graph wires.

    `ref_images` names the files explicitly and sets the count from its own
    length, which is what the image graphs use -- a scene's references are part
    of what the scene IS, not a separate knob to keep in sync. Without it the
    count comes from `ref_image_count` and the files are the two placeholders,
    which is what every video graph has always done.
    """
    if not ref_images_on:
        return []
    placeholders = [PLACEHOLDER_IMAGE_A, PLACEHOLDER_IMAGE_B]
    if ref_images is None and ref_image_count > len(placeholders):
        # `[A, B][:3]` is 2 files, not an error, so without this a graph asking
        # for 3 placeholder references silently wires 2. That lands as a
        # check_ref_prompt_labels failure much later, naming the prompt rather
        # than the count that caused it. Ask for explicit `ref_images` instead:
        # a third placeholder would have to be chosen here, sight unseen, and
        # the role prose in _IMAGE_ROLE_PROSE is the caller's to declare.
        raise SystemExit(
            f"ref_image_count={ref_image_count} but only {len(placeholders)} "
            "placeholder images exist. Pass `ref_images=(...)` naming the "
            "files, so the graph declares what it wires.")
    files = (list(ref_images) if ref_images is not None
             else placeholders[:ref_image_count])
    if not 1 <= len(files) <= len(_REF_IMAGE_NODES):
        raise SystemExit(
            f"{len(files)} reference images: the generator reserves "
            f"{len(_REF_IMAGE_NODES)} stable loader slots and the same "
            "number of image positions in its typed append-id budget.")
    return list(zip(_REF_IMAGE_NODES, files))


def _append_image_inputs(load_id: str, chain, ref_upscale: bool, ref_qwen_short_edge: int,
                         size_policy: str = "max",
                         ref_short_edge: int | None = None) -> dict:
    """API inputs of one `MiniMaxH3AppendRefImage`: its loader, the chain so far, its sizing.

    One spelling for every graph that appends a still -- the reference graphs
    and the song graph with references -- so the two cannot drift.

    `size_policy` is a DynamicCombo since 2026-08-27, so its members are
    spelled DOTTED in the API form -- `size_policy.dit_short_edge`, never the
    flat `short_edge`, which the executor rejects. Same rule as
    `MiniMaxH3Resolution`'s `shape.wide_resolution`. They exist only under
    `max`; nothing emits them for `match`.

    `qwen_view` is a DynamicCombo since 2026-08-31, replacing an Int whose 0
    meant "no separate view". Dotted members again, and the size exists only
    under `separate` -- emitting it under `shared` is what the old flat form
    did and is exactly the unreachable-input state the combo removes. The
    SELECTION is always written: any shared-view arm must state its choice
    rather than inherit a node default that can move underneath it and
    silently retune a comparison.
    """
    if size_policy not in ("max", "match", "tiered"):
        raise SystemExit(f"size_policy={size_policy!r} is not one of max, match, tiered")
    inputs = {"image": [load_id, 0], "size_policy": size_policy}
    if chain is not None:
        inputs["references"] = chain
    if size_policy == "max":
        inputs["size_policy.dit_short_edge"] = (
            _ref_short_edge() if ref_short_edge is None else int(ref_short_edge)
        )
        inputs["size_policy.allow_upscale"] = ref_upscale
    if ref_qwen_short_edge:
        inputs["qwen_view"] = "separate"
        inputs["qwen_view.qwen_short_edge"] = ref_qwen_short_edge
    else:
        inputs["qwen_view"] = "shared"
    return inputs


T2V_PROMPT = _bank_prompt("t2va_lighthouse")

I2V_PROMPT = _bank_prompt("i2va_lighthouse_keyframe")

#: The fl2va graphs' configured canvas. 3:2 at the 768 short edge the 4-step
#: turbo LoRA is named for, and `h3_config`'s `fast` row -- 864 tokens a frame
#: against 1008 for 16:9. It is a FALLBACK: under `from_keyframe` the canvas
#: comes from the loaded first frame and this governs only under `explicit`.
FL2V_CANVAS = dict(width=1152, height=768)

#: The final shot index the fl2va alignment sentence names. One, because the
#: body below is one continuous shot; raise it with the body, never alone.
FL2V_FINAL_SHOT = 1


def fl2v_prompt(length: int) -> str:
    """The fl2va prompt, with the alignment line resolved against `length`.

    **A function, not a constant, because the FL2VA alignment sentence carries
    two placeholders the other two modes do not.** `base_en.md:25` gives the
    string with `Shot N` and `S.SS` in it; N is the index of the actual final
    shot and S.SS is the effective duration to exactly two decimals. Typing a
    duration here would be a number that silently disagrees with the graph the
    moment `length` changes, so it is derived from the snapped frame count --
    the same grid `MiniMaxH3Conditioning` applies.

    **Note the punctuation.** FL2VA is the one alignment sentence of the three
    that carries no angle brackets and no square brackets: `Picture 1 (from
    Shot 1)`, not `<Picture 1> (from [Shot 1])`. I2VA and L2VA both bracket.
    `base_en.md:14-31` gives all three and this differs from its neighbours by
    exactly that, which is how a writer borrowing the I2VA form gets it wrong
    and nothing goes red -- preflight checks that the preamble names a Picture,
    not that it is the right sentence for the mode.

    One shot, deliberately. `base_en.md:62` says FL2VA "generally favors a
    single shot so the model can interpolate continuously from the first frame
    to the last", and that multiple shots are for when they are explicitly
    specified. So N is 1 here, and stays 1 unless the body grows a cut.

    **The body lives in `prompt_bank/fl2va_interior_converge.txt` since
    2026-09-03**, with the alignment line in it resolved at the frame count
    the manifest declares; only the sentence below is still built here, and
    `_retimed_from_bank` asserts the two agree at that count.
    """
    return _retimed_from_bank(FL2V_PROMPT_ID, _fl2v_alignment, length)


FL2V_PROMPT_ID = "fl2va_interior_converge"


def _fl2v_alignment(seconds: float) -> str:
    return (
        "How the reference pictures align with the target video \u2014 Picture 1 "
        "(from Shot 1) aligns with the 0.00-second mark of the target video; "
        f"Picture 2 (from Shot {FL2V_FINAL_SHOT}) aligns with the {seconds:.2f}-second "
        "mark of the target video.")



#: The final shot index the L2VA alignment sentence names. One, for the same
#: reason `FL2V_FINAL_SHOT` is one: a single continuous shot is what lets the
#: model converge on the closing frame.
L2V_FINAL_SHOT = 1


def l2v_prompt(length: int) -> str:
    """The l2va prompt, with the alignment line resolved against `length`.

    **L2VA is the mode with no coverage until now**, and its alignment sentence
    is the third of base_en's three. It is NOT the fl2va one with a field
    removed: `base_en.md:31` brackets BOTH the label and the shot --
    `<Picture 1> (from [Shot N])` -- where fl2va brackets neither. Getting that
    wrong is not cosmetic, because `preflight_graph._expected_base_alignment`
    compares the preamble to the guide's own template by exact string.

    `Shot N` and `S.SS` are placeholders and are resolved here, for the same
    reason `fl2v_prompt` resolves them: a duration typed in as a literal
    disagrees with the graph the moment `length` moves.

    One shot, and the body converges rather than interpolating between two
    endpoints -- there is only one endpoint. The opening is unconstrained,
    which is the whole difference from fl2va, so the body must not imply a
    starting frame the model was never given.

    **The body lives in `prompt_bank/l2va_interior_converge.txt` since
    2026-09-03**, on the same terms as its fl2va twin above.
    """
    return _retimed_from_bank(L2V_PROMPT_ID, _l2v_alignment, length)


L2V_PROMPT_ID = "l2va_interior_converge"


def _l2v_alignment(seconds: float) -> str:
    return (
        "How the reference pictures align with the target video \u2014 "
        f"<Picture 1> (from [Shot {L2V_FINAL_SHOT}]) aligns with the "
        f"{seconds:.2f}-second mark of the target video.")

#: The market scene as a ref2va task: the same three shots and the same two
#: speakers, with the stallholder's appearance carried from a reference image.
#:
#: **This is not `LONG_T2V_PROMPT` with sections bolted on.** ref_en's format
#: differs from base_en's in four ways (ref 5.2) and three of them apply here:
#: the main field is `detailed_description`, the style opening sits BEFORE
#: `[Shot 1]` rather than after it, and the reference labels are inserted at
#: first appearance and where their roles apply.
#:
#: `<Picture 1>` is cited INSIDE the `<Subject 1>` definition and gets no
#: standalone entry, per ref 2.2: the image defines a character, it is not a
#: keyframe or composition anchor. `docs/prompting/prompting.md` 9.3 calls this the
#: single most-violated ref2va rule in this repo's shipped prompts.
#:
#: Camera motion is base 4.3 vocabulary, the same repair the t2v version got in
#: `d5be353` -- `trucks left`, `holds a static shot`, and no amplitude or speed
#: phrase at all, because the guide writes medium and normal by omitting them.
#: The porter's identity is given in [Shot 1] where he first appears (4.4).
#: The reference the market ref2va arms carry. One image, one subject.
def graph_length(extra: dict) -> int:
    """The frame count the build loops give a graph.

    Both loops spell this `{"length": LONG_LENGTH, **rest}` -- the shipped
    default is LONG, not `build_api`'s signature default, and an entry naming
    its own `length` wins. Factored out because `--dump-prompts` has to
    resolve it identically: `l2v_prompt`/`fl2v_prompt` bake the alignment
    TIMESTAMP from it, so a length resolved one way here and another way there
    yields two prompts differing only in a number -- exactly the silent
    disagreement the check that consumes it exists to detect.

    The bench stamped copies pass `length=` directly and are not built from a
    GRAPHS entry; they are outside `graph_paths` and so outside that check.
    """
    return extra.get("length", LONG_LENGTH)


def resolve_default_prompt(task: str, prompt: str | None, *,
                           length: int, last_frame: bool,
                           first_frame: bool) -> str:
    """The prompt a graph gets when its GRAPHS entry declares none.

    **THE DEFAULT PROMPT FOLLOWS THE SOCKETS, NOT THE TASK STRING.** `i2v`
    covers both keyframe modes -- one wired frame or two -- and they take
    DIFFERENT alignment sentences (`base_en.md:14-31`), so keying this on
    `task` alone hands an fl2va graph the I2VA line. Nothing downstream would
    catch it: preflight checks that the preamble names a Picture, not that it
    is the right sentence for the mode.

    **One copy, called from three places.** It stood as an identical
    five-line expression in `build_api` and `build_ui` until 2026-08-28, when
    `--dump-prompts` needed the same answer and would have made a third.
    `bench/check_ref_prompt_labels.py` compares shipped graphs against what
    this returns, so a fourth copy would be a check grading a graph against a
    restatement of the rule rather than against the rule.
    """
    if prompt is not None:
        return prompt
    if task == "i2v" and last_frame and not first_frame:
        return l2v_prompt(length)
    if task == "i2v" and last_frame:
        return fl2v_prompt(length)
    return {"t2v": T2V_PROMPT, "i2v": I2V_PROMPT, "r2v": R2V_PROMPT}[task]



#: The demand pair (`T2V_AISLE_SHORT`, `T2V_AISLE_LONG`), its second scene
#: (`T2V_SORTLINE_SHORT`, `T2V_SORTLINE_LONG`) and the predictability pair
#: (`T2V_RAIL_LONG`, `T2V_CHURN_LONG`) were here, pre-registered 2026-08-28
#: with the design notes that went with them. Their graphs ran on PDD at 4
#: steps and were retired with PDD's primary use on 2026-11-04, so nothing
#: read the constants any more; constants and notes are in git. The scenes
#: stay in the prompt bank (`t2va_hardware_aisle_*`, `t2va_sortline_*`,
#: `t2va_rail_dolly_long`, `t2va_crowd_churn_long`).

MARKET_REF_IMAGES = ("dirk_runway2.jpeg",)

MARKET_REF2V_PROMPT = _bank_prompt("ref2va_market_stallholder")

PIKA_MOTION_TRANSFER_PROMPT = _bank_prompt("ref2va_pika_motion_transfer")
PIKA_BALCONY_ORBIT_PROMPT = _bank_prompt("t2va_pika_balcony_orbit")


R2V_PROMPT = _bank_prompt("ref2va_image_ref_default")


# --------------------------------------------------------------------------
# API format
# --------------------------------------------------------------------------

sys.path.insert(0, str(HERE.parent))
from h3_rules import (  # noqa: E402
    aspect_in_range, describe_aspect_range, describe_length,
    duration_in_range, duration_of, is_single_frame, max_legal_length,
    min_legal_length, snap_length,
)


def _core_cpu_when_no_card():
    """With no CUDA device visible, put ComfyUI core on its CPU path before anything imports it.

    Importing `comfy_extras.nodes_minimax_h3` pulls `comfy.model_management`,
    which picks a torch device at import and raises "No CUDA GPUs are
    available" when `CUDA_VISIBLE_DEVICES=` hides the card. Masking is how this
    script runs while another process renders (`docs/ops/checks.md`, "While a
    render is on the card"; on 2026-09-04 the context creation failed against
    a busy card). The switch lived inside `_ref_short_edge` alone until
    2026-09-14, but `_resolution_widgets` reaches core first, through
    `resolution.py`, so a masked build raised there (seen at `1345791` and at
    the head of that day). Call this before every path into core, with
    ComfyUI's root already on `sys.path`; with a card visible it changes
    nothing.
    """
    import torch
    if not torch.cuda.is_available():
        import comfy.cli_args
        comfy.cli_args.args.cpu = True


def _song_frames_read(seconds: float, window_frames: int, context_frames: int, timeline: str = "") -> int:
    """How many frames of its track the song node reads for an extent of `seconds`.

    The node's own count, from the node's own planner (`loop_plan.frames_read`), with the
    total it derives from the extent (`audio_freeze_song.py::execute`, `total_frames`): a
    source loader's cap is set from it, so the graph loads what the plan reads and the mask's
    tracker works on nothing else. `loop_plan.py` is loaded by path as `resolution.py` is
    below, and for the same reason; its one import outside the standard library is core's
    frame rate.
    """
    import importlib.util

    for extra in (HERE.parent.parent.parent, HERE.parent):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    _core_cpu_when_no_card()
    spec = importlib.util.spec_from_file_location("_h3_loop_plan_for_build", HERE.parent / "loop_plan.py")
    plan = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plan       # its dataclasses look their module up by name
    spec.loader.exec_module(plan)
    return plan.frames_read(int(math.ceil(float(seconds) * FPS)), int(window_frames), int(context_frames), timeline)


#: `MiniMaxH3Resolution`'s shape option for the wired picture's shape (`resolution.py::SAME_AS_PICTURE`).
RESOLUTION_SAME_AS_PICTURE = "same as the picture"


def _resolution_widgets(width, height, length):
    """The Resolution node's inputs for an explicit width/height.

    Reverse of what the node does: find which band holds this resolution and
    which option label names it, so a graph asking for 1344x768 selects the
    entry that says what it costs rather than typing two numbers that say
    nothing. Falls back to `custom` for anything outside the trained family,
    which the node then reports as outside rather than refusing.
    """
    # Load resolution.py by path rather than as a package member: importing
    # the package runs its __init__ and nodes.py, which need comfy_api. The
    # module's own imports need ComfyUI's root (comfy_api) and this repo's
    # root (h3_rules), both of which this script otherwise runs without.
    import importlib.util

    for extra in (HERE.parent.parent.parent, HERE.parent):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))
    # resolution.py imports core to sweep the canvases: the first path into it
    _core_cpu_when_no_card()
    spec = importlib.util.spec_from_file_location(
        "_h3_resolution_for_build", HERE.parent / "resolution.py")
    res = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(res)

    # DynamicCombo members are addressed by their DOTTED path in the API form:
    # `shape.wide_resolution`, not `wide_resolution`. The flat spelling was
    # what this emitted until 2026-08-13, and ComfyUI's executor rejects it
    # with `required_input_missing` naming `shape.wide_resolution` -- so every
    # API graph in this repo was unsubmittable, which is the form the benches
    # drive. Our own `validate_api` accepted it, which is why nobody noticed:
    # it was checking a shape ComfyUI does not use. Found by running
    # `bench/smoke_h3.py` against a live server, not by any check.
    #
    # Both spellings were tried against a running ComfyUI before this changed;
    # dotted is accepted and flat is refused, for the band case and the custom
    # case alike.
    for band, entries in res._resolutions().items():
        if (width, height) in entries:
            return {"shape": band,
                    f"shape.{band}_resolution": res._label(width, height),
                    "length": length}
    return {"shape": "custom", "shape.width": width, "shape.height": height,
            "length": length}


def _require_core_encoder(name: str) -> str:
    """Refuse an encoder file no loader in this pack can open.

    `h3_config.CORE_LOADED_ENCODERS` is the set core's `CLIPLoader` (and so
    `MiniMaxH3EncoderLoader`) loads. Anything else appears in core's menu by
    filesystem discovery and fails at load; the adapter that once opened
    compressed-tensors artifacts was deleted with its lane on 2026-09-13.
    """
    if name not in CORE_LOADED_ENCODERS:
        raise SystemExit(
            f"{name!r} is not a ComfyUI-native H3 encoder "
            f"(h3_config.CORE_LOADED_ENCODERS); no loader in this pack opens it")
    return name


def _ref_short_edge():
    """The pack's reference VAE short edge (`h3_rules.REF_DIT_SHORT_EDGE`), read rather than repeated.

    `MiniMaxH3AppendRefImage` defaults `dit_short_edge` to `h3_rules.REF_DIT_SHORT_EDGE`
    (1024 since 2026-12-08; 512 for fast drafts). Reading the constant here keeps
    the node schema and every generated workflow locked to one source of truth.
    """
    import h3_rules as _h3_rules

    return _h3_rules.REF_DIT_SHORT_EDGE


def _check_single_frame(single_frame, length, *, guide_image: bool = False):
    """A still is `single_frame=True` at a video length; a length of 1 is refused.

    The one frame is made inside the graph, by the conditioning node's own
    `single_frame` input or, on `guide_image=True`, by
    `MiniMaxH3GuideLatent(single_frame=True)`. `MiniMaxH3Resolution` and the
    `length` it hands on stay on the video grid, so stock ComfyUI accepts the
    graph with no core shim. Until 2026-11-10 a still without a guide was
    `length=1`, which `MiniMaxH3Resolution` refuses on a core whose nodes floor
    at five frames (`archive/single_frame.py`); that path is gone from here.
    """
    if guide_image and not single_frame:
        raise SystemExit("guide_image=True requires single_frame=True")
    if is_single_frame(length):
        raise SystemExit(
            f"length={length}: a still is single_frame=True at a video length. "
            "The conditioning node's single_frame input (or the guide node) "
            "makes the one frame; a length of 1 is the parked core-patch path.")


def _check_geometry(length, canvas):
    """Refuse to emit a graph the reference would reject.

    **Scope note, since 2026-08-13.** `canvas_mode` now defaults to
    `match_keyframe`, under which `MiniMaxH3KeyframeCanvas` derives the canvas
    from the loaded keyframe and the width/height in the graph are inert. So
    for an i2v graph the aspect assertion below validates the *configured*
    fallback, not what will render: swap in a 3:4 still and the graph renders
    768x1344, the most expensive canvas on the area cap, having passed a check
    that looked at 1344x768.

    That is not a hole, but it is a relocation worth naming. The aspect
    guarantee moves from build time to run time, where the node enforces it on
    the *source image* and raises -- which is where the reference enforces it
    too (`resolve_canvas_size`, called on `keyframes[0].size`). The check here
    still earns its place because the fallback matters the moment someone
    switches the mode back.

    This config shipped 362 frames for a week. It is on the 17n+5 grid, it is
    inside ComfyUI's own 3600 limit, and it renders -- it is just 15.083s
    against a 15s ceiling the reference enforces and ComfyUI does not. Nothing
    in the pipeline said so, which is exactly the failure this repo exists to
    make loud, so the generator now holds the rule rather than a comment.
    """
    cv = dict(CANVAS, **canvas)
    # length=1 is the single-image edit mode, not a very short video, so the
    # duration window does not apply and refusing it here would block the one
    # graph that wants it. The aspect rule below still applies -- that one is
    # about the canvas, which a single frame has exactly like a clip does.
    if not is_single_frame(length) and not duration_in_range(length):
        raise SystemExit(
            f"length {describe_length(length)} is outside MiniMax H3's 5-15s "
            f"window; legal counts are {min_legal_length()}-{max_legal_length()} "
            f"on the 17n+5 grid. Fix LONG_LENGTH/LENGTH in h3_config.py."
        )
    if not aspect_in_range(cv["width"], cv["height"]):
        raise SystemExit(
            f"canvas {cv['width']}x{cv['height']} is aspect "
            f"{cv['width'] / cv['height']:.3g}, outside H3's trained "
            f"{describe_aspect_range()} range."
        )


def _plain_model_chain(g, *, sage, sol, shift, head_chunks, dense_backend=None):
    """A second model path off the same UNETLoader, WITHOUT the LoRA.

    The two-stage split runs a different model on each half, so it needs two
    chains. This mirrors the primary chain built inline in `build_api` -- see
    the comments there for why each node sits where it does -- with ids in the
    40s and one difference: no `LoraLoaderModelOnly`.

    **The shift must be identical on both.** Both halves read sigmas from one
    `BasicScheduler`, and the shift is what that schedule is built from; two
    different shifts would mean the two halves are integrating different
    curves and the handoff is meaningless.
    """
    src = ["1", 0]
    g["40"] = {"class_type": "MiniMaxH3SigmaShift",
               "inputs": {"model": src,
                          **(shift if shift is not None else SIGMA_SHIFT)}}
    src = ["40", 0]
    if dense_backend is not None:
        # The primary chain's backend node (id 58) mirrored, so both halves of
        # a split run the same dense kernel. Node id 59.
        g["59"] = {"class_type": "ModelAttentionBackend",
                   "inputs": {"model": src, "attention": dense_backend}}
        src = ["59", 0]
    if sage:
        g["41"] = {"class_type": "MiniMaxH3SageAttention",
                   "inputs": {"model": src, **dict(
                       SAGE_NODE,
                       **({} if head_chunks is None
                          else {"head_chunks": head_chunks}))}}
        src = ["41", 0]
    if sol is not None:
        g["42"] = {"class_type": SOL_NODE,
                   "inputs": {"model": src, **sol_api_inputs(sol)}}
        src = ["42", 0]
    return src


def _control_vector_fields_input(fields: Any) -> dict[str, list[str]] | None:
    """A `fields` selection as `MiniMaxH3Steer` takes it in an API graph, or None when
    nothing is selected (the input is then left off and `target` applies).

    The node's `fields` is a multi-select. In an API-format graph a multi-select's value is written
    `{"__value__": [...]}`: a plain two-item list is read as a link to another node and the prompt is
    refused. The fields are written in prompt order (`h3_spans.PROMPT_FIELDS`), which is the order the
    node itself names a selection in, so two graphs with the same fields ticked are the same graph."""
    if fields is None or fields == "" or fields == []:
        return None
    if isinstance(fields, dict) and set(fields) == {"__value__"}:
        fields = fields["__value__"]
    chosen = [fields] if isinstance(fields, str) else list(fields)
    if not chosen:
        return None
    import h3_spans  # here, not at the top: it loads torch, which no other part of the builder needs

    try:
        named = h3_spans.fields_mask(chosen)
    except ValueError as exc:
        raise SystemExit(f"control_vector fields: {exc}") from exc
    return {"__value__": named.split(h3_spans.FIELDS_JOIN)}


def _canonical_vector_stem(name: str, *, cv_dir: Path | None = None) -> str:
    """Collapse `<stem>__(fl2va|ref2va)*.safetensors` filenames to bare `<stem>` for `MiniMaxH3Steer`,
    unless multiple `<stem>__<family>*.safetensors` variants exist on disk for that `(stem, family)`."""
    raw = str(name or "").strip()
    if not raw or raw == "none":
        return "none"
    for fam_tag in ("__fl2va", "__ref2va"):
        if fam_tag in raw:
            stem = raw.split(fam_tag, 1)[0]
            if raw.lower().endswith(".safetensors"):
                d = cv_dir if cv_dir is not None else (HERE.parents[2] / "models" / "control_vectors")
                if (d / raw).is_file():
                    siblings = [p.name for p in d.glob(f"{stem}{fam_tag}*.safetensors") if p.is_file()]
                    if len(siblings) > 1:
                        return raw
            return stem
    return raw


_LEGACY_SINGLE_FIELD_MASKS = frozenset({
    "subject_definitions",
    "summary",
    "retention_analysis",
    "overall_soundscape",
    "non_diegetic_music",
})


def _parse_control_vector_entries(
    control_vector: Any,
) -> tuple[list[dict[str, Any]], dict[str, float] | None]:
    """Parse `control_vector` into per-node `MiniMaxH3Steer` bundles + optional `MiniMaxH3ReleaseReferences` inputs."""
    allowed_keys = (
        set(STEER_DEFAULTS)
        | set(CONTROL_VECTOR_DEFAULTS)
        | set(CONTROL_VECTOR_OPTIONAL_DEFAULTS)
        | {"fields", "release_references", "hold_vector", "edit_pass"}
    )
    release_candidates: list[tuple[float, float]] = []

    def _entries_for(spec: Any) -> list[dict[str, Any]]:
        if isinstance(spec, tuple):
            if len(spec) != 2 or not isinstance(spec[0], str):
                raise SystemExit(
                    f"control_vector tuple must be (vector, strength), got {spec!r}"
                )
            return [
                {
                    "steer_inputs": dict(
                        STEER_DEFAULTS,
                        vector=_canonical_vector_stem(spec[0]),
                        strength=float(spec[1]),
                    ),
                    "word_inputs": None,
                    "hold_vector_stem": None,
                }
            ]
        if isinstance(spec, dict):
            unknown = sorted(set(spec) - allowed_keys)
            if unknown:
                raise SystemExit(
                    f"control_vector dict has unknown keys {unknown}; "
                    f"expected a subset of {sorted(allowed_keys)}"
                )
            raw_vec = spec.get("vector", spec.get("vector_name", STEER_DEFAULTS["vector"]))
            canon_vec = _canonical_vector_stem(str(raw_vec))
            raw_target = str(spec.get("target", spec.get("mask", STEER_DEFAULTS["target"]))).strip()
            raw_fields = spec.get("fields")
            if raw_target in _LEGACY_SINGLE_FIELD_MASKS and not raw_fields:
                raw_fields = [raw_target]
                raw_target = STEER_DEFAULTS["target"]
            elif raw_target == "description" and not raw_fields:
                raw_fields = ["description"]
                raw_target = STEER_DEFAULTS["target"]

            if "streams" in spec:
                streams = str(spec["streams"]).strip()
            elif "video_scale" in spec or "audio_scale" in spec:
                vs = float(spec.get("video_scale", 1.0))
                as_ = float(spec.get("audio_scale", 1.0))
                if vs != 0.0 and as_ == 0.0:
                    streams = "video_only"
                elif vs == 0.0 and as_ != 0.0:
                    streams = "audio_only"
                else:
                    streams = "both"
            else:
                streams = STEER_DEFAULTS["streams"]

            steer_inputs: dict[str, Any] = {
                "vector": canon_vec,
                "strength": float(spec.get("strength", STEER_DEFAULTS["strength"])),
                "mode": str(spec.get("mode", STEER_DEFAULTS["mode"])),
                "target": raw_target,
                "start_percent": float(spec.get("start_percent", STEER_DEFAULTS["start_percent"])),
                "end_percent": float(spec.get("end_percent", STEER_DEFAULTS["end_percent"])),
                "streams": streams,
                "hold_words": str(spec.get("hold_words", STEER_DEFAULTS["hold_words"])),
                "hold_alpha": float(spec.get("hold_alpha", STEER_DEFAULTS["hold_alpha"])),
                "allow_recipe_mismatch": bool(
                    spec.get("allow_recipe_mismatch", STEER_DEFAULTS["allow_recipe_mismatch"])
                ),
            }
            fields_input = _control_vector_fields_input(raw_fields)
            if fields_input is not None:
                steer_inputs["fields"] = fields_input
            raw_edit_pass = str(spec.get("edit_pass") or "").strip()
            if raw_edit_pass and raw_edit_pass != "both":
                if raw_edit_pass not in ("edited_only", "original_only"):
                    raise SystemExit(
                        f"control_vector edit_pass must be 'both', 'edited_only', or 'original_only', got {raw_edit_pass!r}"
                    )
                steer_inputs["edit_pass"] = raw_edit_pass

            words_text = str(spec.get("words") or "").strip()
            word_inputs: dict[str, Any] | None = None
            if words_text:
                word_inputs = dict(
                    WORD_VECTOR_DEFAULTS,
                    words=words_text,
                    against_words=str(spec.get("against_words") or "").strip(),
                )

            hold_vec_raw = str(spec.get("hold_vector") or "").strip()
            hold_vec_stem = (
                _canonical_vector_stem(hold_vec_raw)
                if hold_vec_raw and hold_vec_raw.lower() != "none"
                else None
            )

            rel_spec = spec.get("release_references")
            if rel_spec is True:
                release_candidates.append(
                    (
                        float(RELEASE_REFERENCES_DEFAULTS["end_percent"]),
                        float(RELEASE_REFERENCES_DEFAULTS["clean_level"]),
                        float(RELEASE_REFERENCES_DEFAULTS["audio_end_percent"]),
                        float(RELEASE_REFERENCES_DEFAULTS["audio_clean_level"]),
                        float(RELEASE_REFERENCES_DEFAULTS["video_end_percent"]),
                        False,
                        False,
                    )
                )
            elif isinstance(rel_spec, dict):
                bad_rel = sorted(set(rel_spec) - set(RELEASE_REFERENCES_DEFAULTS))
                if bad_rel:
                    raise SystemExit(
                        f"release_references dict has unknown keys {bad_rel}; "
                        f"expected {sorted(RELEASE_REFERENCES_DEFAULTS)}"
                    )
                release_candidates.append(
                    (
                        float(rel_spec.get("end_percent", RELEASE_REFERENCES_DEFAULTS["end_percent"])),
                        float(rel_spec.get("clean_level", RELEASE_REFERENCES_DEFAULTS["clean_level"])),
                        float(rel_spec.get("audio_end_percent", RELEASE_REFERENCES_DEFAULTS["audio_end_percent"])),
                        float(rel_spec.get("audio_clean_level", RELEASE_REFERENCES_DEFAULTS["audio_clean_level"])),
                        float(rel_spec.get("video_end_percent", RELEASE_REFERENCES_DEFAULTS["video_end_percent"])),
                        bool("audio_end_percent" in rel_spec or "audio_clean_level" in rel_spec),
                        bool("video_end_percent" in rel_spec),
                    )
                )
            elif "ref_vae_end_percent" in spec or "ref_vae_aug" in spec:
                release_candidates.append(
                    (
                        float(spec.get("ref_vae_end_percent", RELEASE_REFERENCES_DEFAULTS["end_percent"])),
                        float(spec.get("ref_vae_aug", RELEASE_REFERENCES_DEFAULTS["clean_level"])),
                        float(RELEASE_REFERENCES_DEFAULTS["audio_end_percent"]),
                        float(RELEASE_REFERENCES_DEFAULTS["audio_clean_level"]),
                        float(RELEASE_REFERENCES_DEFAULTS["video_end_percent"]),
                        False,
                        False,
                    )
                )

            # `MiniMaxH3Steer` refuses both `vector != 'none'` and `custom_vector` on one node so
            # leftover dropdown selections never stack by accident. When a single dict carries both a
            # saved vector and `words`, split it into two chained `MiniMaxH3Steer` entries (`115` -> `125`).
            if canon_vec != "none" and word_inputs is not None:
                return [
                    {
                        "steer_inputs": dict(steer_inputs, vector=canon_vec),
                        "word_inputs": None,
                        "hold_vector_stem": hold_vec_stem,
                    },
                    {
                        "steer_inputs": dict(steer_inputs, vector="none"),
                        "word_inputs": word_inputs,
                        "hold_vector_stem": hold_vec_stem,
                    },
                ]
            return [
                {
                    "steer_inputs": steer_inputs,
                    "word_inputs": word_inputs,
                    "hold_vector_stem": hold_vec_stem,
                }
            ]
        raise SystemExit(
            f"control_vector spec must be a (vector, strength) tuple or dict, got {spec!r}"
        )

    entries: list[dict[str, Any]] = []
    if isinstance(control_vector, list) or (
        isinstance(control_vector, tuple)
        and control_vector
        and isinstance(control_vector[0], (tuple, dict))
    ):
        if not control_vector:
            raise SystemExit("control_vector sequence must not be empty")
        for s in control_vector:
            entries.extend(_entries_for(s))
    else:
        entries.extend(_entries_for(control_vector))

    release_inputs: dict[str, float] | None = None
    if release_candidates:
        min_aep = min(aep for _ep, _cl, aep, _acl, _vep, _ex, _vex in release_candidates)
        min_acl = min(acl for _ep, _cl, _aep, acl, _vep, _ex, _vex in release_candidates)
        min_vep = min(vep for _ep, _cl, _aep, _acl, vep, _ex, _vex in release_candidates)
        explicit_aud = any(ex for _ep, _cl, _aep, _acl, _vep, ex, _vex in release_candidates)
        explicit_vid = any(vex for _ep, _cl, _aep, _acl, _vep, _ex, vex in release_candidates)
        release_inputs = {
            "end_percent": min(ep for ep, _cl, _aep, _acl, _vep, _ex, _vex in release_candidates),
            "clean_level": min(cl for _ep, cl, _aep, _acl, _vep, _ex, _vex in release_candidates),
        }
        if explicit_aud or min_aep < 1.0 or min_acl < 1.0:
            release_inputs["audio_end_percent"] = min_aep
            release_inputs["audio_clean_level"] = min_acl
        if explicit_vid or min_vep < 1.0:
            release_inputs["video_end_percent"] = min_vep
    return entries, release_inputs


def _normalize_control_vector_specs(control_vector: Any) -> list[dict[str, Any]]:
    """Normalize a `control_vector` spec (tuple, dict, or sequence) into `MiniMaxH3Steer` input dicts."""
    entries, _release = _parse_control_vector_entries(control_vector)
    return [dict(e["steer_inputs"]) for e in entries]


def _wire_control_vectors(g: dict[str, Any], model_src: list[Any], control_vector: Any) -> list[Any]:
    """Wire `MiniMaxH3Steer` (`"115"`, `"125"`+) plus optional `MiniMaxH3WordVector` (`"136"`+),
    `MiniMaxH3LoadControlVector` (`"140"`+), and `MiniMaxH3ReleaseReferences` (`"135"`) onto `model_src`."""
    entries, release_inputs = _parse_control_vector_entries(control_vector)
    word_seq = 0
    hold_seq = 0
    hold_nids: dict[str, str] = {}
    for cv_idx, entry in enumerate(entries):
        cv_nid = "115" if cv_idx == 0 else str(125 + cv_idx - 1)
        steer_in = dict(entry["steer_inputs"])
        if entry["word_inputs"] is not None:
            word_nid = str(136 + word_seq)
            word_seq += 1
            g[word_nid] = {
                "class_type": WORD_VECTOR_NODE,
                "inputs": dict(entry["word_inputs"]),
            }
            steer_in["custom_vector"] = [word_nid, 0]
        hold_stem = entry["hold_vector_stem"]
        if hold_stem is not None:
            hold_nid = hold_nids.get(hold_stem)
            if hold_nid is None:
                hold_nid = str(140 + hold_seq)
                hold_seq += 1
                hold_nids[hold_stem] = hold_nid
                g[hold_nid] = {
                    "class_type": LOAD_CONTROL_VECTOR_NODE,
                    "inputs": {
                        "vector": hold_stem,
                        "hold_words": "",
                        "hold_alpha": 1.0,
                    },
                }
            steer_in["hold_vector"] = [hold_nid, 0]
        g[cv_nid] = {
            "class_type": STEER_NODE,
            "inputs": {"model": model_src, **steer_in},
        }
        model_src = [cv_nid, 0]
    if release_inputs is not None:
        g["135"] = {
            "class_type": RELEASE_REFERENCES_NODE,
            "inputs": {"model": model_src, **release_inputs},
        }
        model_src = ["135", 0]
    return model_src


def build_api(task: str, *, sage: bool = True, prompt: str | None = None,
              length: int = LENGTH, seed: int = SEED,
              sol: dict | None = None, sol_impl: str = "ours",
              canvas_mode: str = "match_keyframe",
              last_frame: bool = False,
              first_frame: bool = True,
              first_frame_image: str = PLACEHOLDER_IMAGE_A,
              stamp: bool = False, unet: str | None = None,
              lora: tuple[str, float] | None = None,
              # Apply `lora` at the call (lora_branch.py) instead of merging
              # it into the int8 weight, where a sub-step delta is lost. On by
              # default since 0.154.0 (owner, 2026-09-26: every small LoRA on
              # int8 goes through our branch); False only on a merge control.
              lora_branch: bool = True,
              # MiniMaxH3LoRABranch's `blocks`: "all", or a range like "34-49".
              lora_blocks: str = "all",
              steps: int | None = None, shift: dict | None = None,
              sampler_name: str | None = None, scheduler_name: str | None = None,
              head_chunks: int | None = None,
              # Block-49 probes (docs/attention/h3_block49_quant_error.md, 2026-09-15).
              # sage_mode overrides SAGE_NODE's mode ("fp8++ balanced" turns
              # on the fork's qk_balance); channel_balance is
              # MiniMaxH3ChannelBalance's combo value, placed before the
              # attention nodes since it only patches norm weights;
              # exact_blocks is MiniMaxH3ExactBlocks' list, placed after the
              # attention nodes (its forward survives either order).
              sage_mode: str | None = None,
              channel_balance: str | None = None,
              exact_blocks: str | None = None,
              # dense_backend: ComfyUI core's ModelAttentionBackend value, put
              # where the Sage node would sit (dense_attn="ck").
              dense_backend: str | None = None,
              # Owner decision 2026-11-15: False, matching the node's own
              # default (`MiniMaxH3AppendRefImage.allow_upscale`), sglang's
              # `max` default since #47907 (2026-11-05), vllm-omni, and core
              # ComfyUI (`docs/upstream/topics/reference_sizing.md`).
              # Historical byte-pinned instruments (`_savelat`, `_x0`,
              # `_stamped`), `h3_probe_refview2_*`, `h3_probe_reference_upscale`,
              # and masked-song head-crop graphs explicitly pass
              # `ref_upscale=True, ref_short_edge=2048` to hold their 2048 baseline.
              ref_upscale: bool = False,
              ref_short_edge: int | None = None,
              manual_sigmas: str | None = None,
              ref_video_policy: str = "comfy",
              ref_image_policy: str = "comfy",
              # A size selects `qwen_view = separate` at that short edge: the
              # node default and the owner's choice since 2026-10-03. 0 is
              # `shared`, one copy for both towers, the serving
              # implementations' behaviour and the default from 2026-09-13;
              # the instruments pass it (h3_config.REF_QWEN_SHORT_EDGE says
              # which).
              ref_qwen_short_edge: int = REF_QWEN_SHORT_EDGE,
              ref_video: bool = False, ref_video_audio: bool = True,
              ref_video_file: str | None = None,
              ref_images_on: bool = True, ref_image_count: int = 2,
              ref_images: tuple[str, ...] | None = None,
              # `MiniMaxH3AppendRefImage`'s size policy for every still: `max` (the node's
              # default), `match` (never larger than the output) or `tiered`.
              ref_size_policy: str = "max",
              ref_audio: bool = False,
              split_at: int | None = None,
              split_base_last: bool = True,
              single_frame: bool = False,
              cache: dict | None = None,
              vae_encoder: str | None = None,
              clip: str | None = None,
              # Reference pathway knobs, 2026-09-03. `ref_latents=False`
              # leaves both VAE sockets of the reference conditioner
              # unwired, which since ComfyUI PR 16065 (core) and 0.99.33
              # (ours) means every reference conditions the text encoder
              # only and adds no rows to the DiT. `native_ref=True` emits
              # core's MiniMaxH3ReferenceToVideo in place of the typed chain,
              # for the A/B against our conditioner; stills only, API only.
              ref_latents: bool = True,
              native_ref: bool = False,
              # The audio-freeze lane (docs/core/h3_audio_freeze.md): a known track
              # written into the target audio rows and frozen with a nested
              # noise_mask, between the preflight and the sampler. The muxer
              # takes the node's own slice of the track; the audio decoder is
              # removed because the frozen latent is a control signal and its
              # round trip is lossy. `freeze_mask` 0 is the hard freeze.
              freeze_audio: bool = False, freeze_start: float = 0.0,
              freeze_mask: float = 0.0, freeze_track: str = PLACEHOLDER_AUDIO,
              # The loop's first seam, API only: two windows of the track,
              # the second taking the first's sampled latent as frozen
              # context (docs/core/h3_audio_freeze.md section 4 step 6).
              freeze_windows: int = 0, freeze_context: int = 39,
              # Guide audio on top of the freeze (docs/core/h3_audio_freeze.md
              # idea 6 as the fl2va-base hybrid): core's MiniMaxH3AddGuide
              # anchors the same track as conditioning rows at frame 0, so
              # the track sits in the sequence twice, frozen in register and
              # as a reference-style block. Needs freeze_audio.
              freeze_guide: bool = False,
              # The audio attention gain node in front of the guider, inert at
              # (1.0, 1.0) so a bench arm can patch its values. API only.
              freeze_gain: bool = False,
              # The whole-track node in place of the conditioner, sampler,
              # decoders and muxer: windows planned from the track. The
              # shipped graph caps the plan at `freeze_song_seconds` so a
              # first run is a quick look; None covers the whole track.
              freeze_song: bool = False, freeze_song_seconds: float | None = 30.0,
              # `mm:ss label` lines the song node lines its windows up with;
              # "" is no timeline.
              freeze_song_timeline: str = "",
              # Reference stills for the song node, one Append Ref Image each,
              # in <Picture N> order.
              freeze_song_refs: tuple[str, ...] | None = None,
              freeze_song_lists: tuple[tuple[str, str, str, int], ...] | None = None,
              # Masked video-to-video on the song node (`video_mask.py`): the
              # track comes from a source video, the Subject Track node finds
              # one subject across the clip's cuts from a phrase and one pick
              # (`subject_track.py`), and each window keeps the source outside
              # that mask. The loader's frame cap is the song's extent plus
              # one window, which is as far past the track as the plan can
              # reach.
              freeze_song_source: bool = False,
              # The Masked Source's widget values when `freeze_song_source` is
              # on; None is `h3_config.MASKED_SOURCE` (the shipped render with
              # no motion reference), `MASKED_MOTION_SOURCE` the ref2va motion
              # graph's. One dict, so a graph cannot half-override the node.
              masked_source: dict | None = None,
              # The Masked Prompt node's widget values (`masked_prompt.py`,
              # `h3_config.MASKED_PROMPT`): the song node's prompt is then that
              # node's output, and `prompt` must be the text it writes for this
              # graph, so the bank holds a copy of what every shipped graph
              # renders. None leaves the prompt typed into the song node.
              masked_prompt: dict | None = None,
              # Sapiens2's part mask into the Masked Source's `parts`
              # (`sapiens2_parts.py`, `h3_config.SAPIENS2` and
              # `SUBJECT_PARTS`); `masked_source` then has to choose
              # `the wired parts`. True is the part node at `SUBJECT_PARTS`;
              # a dict is its widget values whole (`MASKED_UPPER_PARTS`).
              masked_parts: bool | dict = False,
              # The look before a render: the song node on `preview`, which
              # samples nothing and loads no model, with the tracker's tiles
              # and shot table saved and the Masked Source's preview shown.
              # The mask it tracks is kept, so the render graphs reuse it.
              masked_review: bool = False,
              # Audio-only refinement after the pass (audio_refine.py,
              # h3_config.AUDIO_REFINE): the sampled latent's video frozen and
              # its audio reopened, then a partial-denoise pass on the model
              # from BEFORE the LoRA, on its own copy of the base chain.
              audio_refine: bool = False,
              dual_channel_cover: bool | dict = False,
              three_ref_cover: bool | dict = False,
              # Core's BlockSparseAttention at these API inputs, in Sol's slot
              # (node 21). For a checkpoint trained with VSA whose upstream
              # recipe is core's node. No shipped graph sets it since the
              # FastH3 graphs were retired on 2026-11-04.
              core_vsa: dict | None = None,
              # Scouting: the video decoded by h3_config.DRAFT_VAE, and the
              # latent the decoders read saved in two halves (video, audio) so
              # a keeper is decoded for real by h3_decode_saved_latent_api.json.
              # Audio decodes on the real audio VAE either way. Nodes 100-103
              # (90-97 are the prompt lists).
              draft_decode: bool = False,
              # Save the latent the decoders read, in two halves (video,
              # audio), without changing the decode: the `_savelat` probe twins
              # of the 2026-09-26 distill run. Never on a shipped graph (every
              # render would write ~40 MB). Nodes 101-103.
              save_latents: bool = False,
              # The frozen-row test (docs/archive/2026-09-26_distill_routing.md,
              # "The frozen-row test"): on an audio_refine graph, observe the
              # denoise mask the refine pass uses (MiniMaxH3DenoiseMaskProbe)
              # and save pass 1's latent and the refine pass's denoised output
              # beside the final one, all in one execution. Nodes 106-112.
              probe_frozen_rows: bool = False,
              # The step switch (this call's own PDD chain as pass 1, then a
              # second sampler from where it left the latent) was retired with
              # PDD's primary use on 2026-11-04; its routes are in git.
              # Save every step's x0 prediction (MiniMaxH3StepX0Observer, node
              # 113) on the main pass's model, for finding the step where a
              # moving person first appears twice (docs/core/h3_distills.md). About
              # 40 MB a step: probe twins only.
              probe_step_x0: bool = False,
              # Capture on core's sparse producer path (MiniMaxH3CoreSparseCapture,
              # node 114, after the attention node): inert unless H3_CAPTURE is set
              # with pre=; built for open_experiments #45 on FastH3's contract
              # graph, which was retired on 2026-11-04.
              probe_core_sparse_capture: bool = False,
              # Apply one or more post-refiner control vectors on the DiT
              # (MiniMaxH3ApplyControlVectors, node 115 for the first and 125+
              # when chaining multiple vectors in series): either a single
              # (vector_name, strength) tuple / dict of CONTROL_VECTOR_DEFAULTS
              # overrides, or a list/tuple of such specs.
              control_vector: tuple[str, float] | dict | list | None = None,
              query_router: dict | None = None,
              spatial_query_router: dict | None = None,
              self_mask_router: dict | None = None,
              clause_volume: dict | None = None,
              articulation_router: dict | None = None,
              # Steer with an edited copy of the prompt (`edit_guidance.py`): a dict of
              # `edits` (the lines `MiniMaxH3PromptEdit` takes), `scale` and `first_step`.
              # Adds the edit node (130), a second prompt on the same encoder, references
              # and canvas (131), and puts `MiniMaxH3EditGuider` where `BasicGuider` was (9).
              # With references, they are encoded once (132) and each prompt goes on top.
              edit_guidance: dict | None = None,
              # Expand a short idea (and/or concept preset) into a full guide-verified H3 video
              # prompt via `MiniMaxH3PromptExpander` (node 14) on a standard 1x `BasicGuider` graph.
              prompt_expander: dict | None = None,
              # Guide-latent conditioning (`guide_latent.py`) and optional second
              # chained `MiniMaxH3LoRABranch` (`task_lora`, node 72) for Ref2VA
              # control LoRAs (`h3_config.GUIDE_TASK_LORAS`). `guide_video=True`
              # loads `PLACEHOLDER_VIDEO_SILENT` at 24 fps (`node 71`) and anchors
              # it via `MiniMaxH3GuideLatent(single_frame=False)` (`node 70`);
              # `guide_image=True` (with `single_frame=True`) loads
              # `PLACEHOLDER_IMAGE_B` (`node 16`) and anchors it via
              # `MiniMaxH3GuideLatent(single_frame=True)` (`node 70`), collapsing
              # the AV latent to 1 frame (`t=1`) for P-H3-Image still editing.
              # `guide_file` names the picture node 16 loads in place of the
              # placeholder. With `native_ref=True` a guide graph may wire no
              # reference at all: the guide is then the only picture
              # (`PIKA_STILL_EDIT_PROMPT`). `task_lora` is optional, and no
              # shipped row passes one: the owner took the edit LoRA out of
              # the guide graphs on 2026-11-11.
              guide_video: bool = False,
              guide_image: bool = False,
              guide_file: str | None = None,
              guide_audio: tuple[tuple[int, str], ...] | None = None,
              mid_guides: tuple[tuple[int, str], ...] | None = None,
              sound_cues: str | dict | None = None,
              sprite_trajectory: bool | str | dict | None = None,
              camera_trajectory: bool | str | dict | None = None,
              extract_camera_video: bool | str | dict | None = None,
              guide_first_ref_frame: bool = False,
              spatial_director: bool | dict | None = None,
              director_hud: bool | dict | None = None,
              ab_baseline_control_vector: dict | None = None,
              media_control_vector: dict | None = None,
              release_references: bool | dict | None = None,
              split_references: bool = False,
              task_lora: tuple[str, float] | None = None,
              hidden_preamble: dict | None = None,
              out_prefix: str | None = None, **canvas) -> dict:
    """API-format graph, submittable as {"prompt": <this>} to POST /prompt.

    Node ids match `bench/bench_e2e_h3.py` so a timing run and a hand-edited
    graph can be compared node-for-node; "10" is the sampler in every graph.

    `unet` overrides the checkpoint the task would otherwise pick, for the
    probes that need a model source no task name describes. `lora` is
    (name, strength) and inserts `MiniMaxH3LoRABranch`, or LoraLoaderModelOnly
    on a merge control (`lora_branch=False`).
    """
    if task not in ("t2v", "i2v", "r2v"):
        raise ValueError(task)
    if ref_video_policy not in ("comfy", "release", "encoder"):
        raise ValueError(
            f"unknown ref_video_policy {ref_video_policy!r}; "
            "expected 'comfy', 'release', or 'encoder'"
        )
    if ref_image_policy not in ("comfy", "release", "encoder"):
        raise ValueError(
            f"unknown ref_image_policy {ref_image_policy!r}; "
            "expected 'comfy', 'release', or 'encoder'"
        )
    _check_single_frame(single_frame, length, guide_image=guide_image)
    if single_frame and (stamp or split_at):
        # Both reach for node 12, which the single-frame path deletes. Not
        # reachable from GRAPHS, but `build_api` is a public entry the benches
        # drive, and the failure would otherwise be a bare KeyError from a
        # dict literal rather than a sentence naming the combination.
        raise SystemExit(
            "single_frame does not compose with stamp or split_at: both wire "
            "the audio decoder (node 12), which the one-frame path removes "
            "because a single frame's audio is 0.04s of nothing.")
    _check_geometry(length, canvas)
    ref = task == "r2v"
    cv = dict(CANVAS, **canvas)
    prompt = resolve_default_prompt(task, prompt, length=length,
                                    last_frame=last_frame,
                                    first_frame=first_frame)

    _encoder = clip or MODELS["clip"]
    # Resolved once. `_resolved_steps` reaches BasicScheduler AND, on a PDD
    # graph, MiniMaxH3PDDLoRA's own `steps` -- the two must never be able to
    # disagree, which is exactly the class of bug this rewiring exists to make
    # unexpressible.
    _resolved_steps = steps if steps is not None else SAMPLING["steps"]
    g = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": unet or MODELS["unet_ref2va" if ref else "unet_fl2va"],
                         "weight_dtype": "default"}},
        # Every encoder goes through `MiniMaxH3EncoderLoader`: core's own
        # load plus the two checks core does not do -- the checkpoint must
        # exactly populate the model, and the tokenizer must realise the
        # released special-token ids. Preprocessing is bit-for-bit what plain
        # `CLIPLoader` gives. The AWQ adapter branch that used to sit here
        # went with its lane on 2026-09-13; `_require_core_encoder` is what
        # refuses a file core cannot open, since no loader here opens it now.
        # `device` is core's `CLIPLoader` input, appended to our loader on
        # 2026-09-19 (CHANGELOG 0.131.0): "default" is ComfyUI's own
        # text-encoder device, which is the GPU whenever dynamic VRAM is on
        # (`comfy/model_management.py::text_encoder_device`). Written out so
        # a render record carries the placement rather than implying it.
        "2": {"class_type": "MiniMaxH3EncoderLoader",
              "inputs": {"encoder_name": _require_core_encoder(_encoder),
                         "device": "default"}},
        # The image VAE ONLY on the single-frame path. See h3_config: same
        # frozen encoder, decoder retrained for one temporal latent, and its
        # own README says it regresses multi-frame reconstruction -- so this
        # swap must never be reachable from a graph that renders a clip.
        "3": {"class_type": "VAELoader",
              "inputs": {"vae_name": (IMAGE_GRAPH_VAE if single_frame
                                      else MODELS["video_vae"])}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": MODELS["audio_vae"]}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "7": {"class_type": "KSamplerSelect",
              "inputs": {"sampler_name": sampler_name or _distill(lora, "sampler")}},
        "8": {"class_type": "BasicScheduler",
              "inputs": {"model": None,
                         "scheduler": scheduler_name or _distill(lora, "scheduler"),
                         "steps": _resolved_steps,
                         "denoise": SAMPLING["denoise"]}},
        "9": {"class_type": "BasicGuider",
              "inputs": {"model": None, "conditioning": ["5", 0]}},
        "10": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["6", 0], "guider": ["9", 0], "sampler": ["7", 0],
                          "sigmas": None, "latent_image": ["5", 1]}},
        # Both decoders read the same packed AV latent and each pulls out its
        # own half; this is not a mistake in the wiring.
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "MiniMaxH3DecodeAudio",
               "inputs": {"audio_vae": ["4", 0], "samples": ["10", 0], "level": "clip_guard"}},
        # VHS_VideoCombine instead of CreateVideo -> SaveVideo: one node, and
        # it muxes the audio itself. Node id 13; 14 is retired with SaveVideo.
        # The format sub-widgets (pix_fmt/crf/save_metadata/trim_to_audio) are
        # h264-mp4's own, and they are keyed here exactly as they are named in
        # /object_info's format spec -- VHS reads them by name, not position.
        # trim_to_audio stays False: H3 generates the pair jointly, so trimming
        # video to the audio track can only lose frames it meant to keep.
        "13": {"class_type": "VHS_VideoCombine",
               "inputs": {"images": ["11", 0], "audio": ["12", 0],
                          "frame_rate": FPS, "loop_count": 0,
                          "filename_prefix": out_prefix or f"Video/h3_{task}",
                          "format": VIDEO_FORMAT, "pix_fmt": "yuv420p",
                          "crf": 19, "save_metadata": True,
                          "trim_to_audio": False,
                          "pingpong": False, "save_output": True}},
    }

    if single_frame:
        # One frame out, so the video muxer has nothing to do and the audio
        # decoder has 0.04s of nothing to decode -- `temporal_shape(1)` gives
        # 2 audio latent steps because the streams share a clock, not because
        # there is a soundtrack. Node 12 is REMOVED rather than left dangling:
        # an unconsumed output never executes, so leaving it would be dead
        # weight in the graph that reads as an intentional wiring.
        #
        # The audio VAE loader (node 4) stays. Both the native reference node
        # and this repo's typed reference conditioner require `audio_vae`,
        # whether or not any audio is anchored.
        del g["12"]
        g["13"] = {"class_type": "PreviewImage",
                   "inputs": {"images": ["11", 0]}}

    spatial_director_on = spatial_director is not None and spatial_director is not False
    # Resolution decides the geometry for every task except plain i2v, where the
    # keyframe decides it (MiniMaxH3Conditioning). When spatial_director is active
    # on i2v, emit Resolution ('27') from Picture 1 so both conditioning ('5')
    # and MiniMaxH3SpatialDirector ('160') share the exact trained canvas size.
    if task != "i2v":
        g["27"] = {"class_type": "MiniMaxH3Resolution",
                   "inputs": _resolution_widgets(cv["width"], cv["height"], length)}
    elif spatial_director_on:
        if single_frame or not first_frame:
            raise SystemExit("i2v with spatial_director requires non-single-frame first_frame=True ('15')")
        g["27"] = {"class_type": "MiniMaxH3Resolution",
                   "inputs": {"shape": RESOLUTION_SAME_AS_PICTURE,
                              "length": length, "picture": ["15", 0]}}
    elif canvas_mode == "explicit":
        g["27"] = {"class_type": "MiniMaxH3Resolution",
                   "inputs": _resolution_widgets(cv["width"], cv["height"], length)}

    # The video VAE's ENCODE half, optionally promoted. Only the conditioning
    # node is rebound: it is the consumer that encodes references, keyframes and
    # input frames, and `VAEDecode` stays on the raw loader so the graph says
    # literally what it does -- encoder moved, decoder untouched. Both paths
    # stay correct because `MiniMaxH3VAEPrecision` normalises at the module
    # boundary rather than at the wrapper.
    #
    # NOT a shipped default, and it must not become one by drift: whether fp32
    # encode is BETTER is unmeasured, and a rendered pair cannot measure it
    # (CLAUDE.md -- the trajectory diverges completely from any numerical
    # perturbation). These arms exist to price it and to prove it runs.
    # `bench/grade_vae_encoder_precision.py` is the comparison that is
    # controlled by construction.
    vae_enc = ["3", 0]
    if vae_encoder:
        g["47"] = {"class_type": "MiniMaxH3VAEPrecision",
                   "inputs": {"vae": ["3", 0], "encoder": vae_encoder,
                              "decoder": "unchanged"}}
        vae_enc = ["47", 0]

    if ref:
        slots = _ref_image_slots(ref_images_on, ref_image_count, ref_images)
        has_sprite = sprite_trajectory is not None and sprite_trajectory is not False
        has_camera = camera_trajectory is not None and camera_trajectory is not False
        if sum(bool(x) for x in (ref_video, has_sprite, has_camera)) > 1:
            raise SystemExit("ref_video, sprite_trajectory, and camera_trajectory are mutually exclusive in make_graph")
        n_audio_refs = 3 if (ref_audio and three_ref_cover) else int(ref_audio)
        n_refs = len(slots) + int(ref_video) + int(has_sprite) + int(has_camera) + n_audio_refs
        # A guide graph on `unet_ref2va` may carry no reference: the guide is
        # the picture/clip being edited, so node 5 conditions on the prompt
        # alone via `MiniMaxH3Conditioning` (or core's `MiniMaxH3ReferenceToVideo`
        # when `native_ref=True`).
        guide_only = bool(guide_video or guide_image)
        if not n_refs and not guide_only:
            raise SystemExit("r2v graph has no references to condition on")
        if n_refs > len(_REF_APPEND_NODES):
            raise SystemExit(
                f"r2v graph needs {n_refs} typed append nodes, but only "
                f"{len(_REF_APPEND_NODES)} ids are reserved")
        terminal_ref = _REF_APPEND_NODES[n_refs - 1] if n_refs else None
        # Absent rather than null when `ref_latents` is off: an optional
        # socket the graph does not name is what the executor passes as
        # None, and a `null` literal is what it rejects.
        cond_vaes = ({"vae": vae_enc, "audio_vae": ["4", 0]}
                     if ref_latents else {})
        if native_ref and (ref_video or has_sprite or has_camera or ref_audio):
            raise SystemExit(
                "native_ref emits core's still sockets only; wire a video or "
                "audio reference through the typed chain")
        if native_ref:
            # Core's node, sized by its own `match` rule (each still scaled
            # down to the generation's pixel area, one tensor for both the
            # VAE and Qwen). Not the typed path's sizing, and the arm notes
            # say so: this is the A/B against our conditioner, not a
            # same-footing twin of it.
            g["5"] = {"class_type": "MiniMaxH3ReferenceToVideo",
                      "inputs": {"clip": ["2", 0], **cond_vaes,
                                 "prompt": prompt,
                                 "width": ["27", 0], "height": ["27", 1],
                                 "length": ["27", 2],
                                 "ref_image_size": "match",
                                 # Autogrow sockets are dotted and count
                                 # from zero; `bench/check_reference_order.py`
                                 # drives core with the same spelling.
                                 **{f"ref_images.ref_image_{i}": [load_id, 0]
                                    for i, (load_id, _name)
                                    in enumerate(slots)}}}
        elif not n_refs:
            g["5"] = {"class_type": "MiniMaxH3Conditioning",
                      "inputs": {"clip": ["2", 0], "vae": vae_enc,
                                 "prompt": prompt,
                                 "width": ["27", 0], "height": ["27", 1],
                                 "length": ["27", 2], "canvas": "explicit",
                                 **({"single_frame": True} if single_frame else {})}}
        else:
            g["5"] = {"class_type": "MiniMaxH3ReferenceConditioning",
                      "inputs": {"clip": ["2", 0], **cond_vaes,
                                 "references": [terminal_ref, 0],
                                 "prompt": prompt,
                                 "width": ["27", 0], "height": ["27", 1],
                                 # Wired to Resolution so duration and geometry
                                 # continue to move together in API sweeps.
                                 "length": ["27", 2],
                                 "video_policy": ref_video_policy,
                                 "image_policy": ref_image_policy}}
        if single_frame and not guide_image:
            if native_ref:
                raise SystemExit(
                    "a still on core's reference node needs a guide (guide_image=True): "
                    "core's node has no single_frame input and floors at five frames")
            g["5"]["inputs"]["single_frame"] = True
        # No fit node. `MiniMaxH3AppendRefImage` carries `allow_upscale` and
        # `short_edge` itself and the conditioner performs ONE resize with the
        # canvas in scope, so the loader wires straight to the append. Before
        # that fold every reference paid a second full lanczos pass and a
        # second float32 -> uint8 -> float32 quantization, because the sizing
        # decision and its consumer were two nodes apart.
        #
        # `slots` still carries a fit id per reference and it is deliberately
        # left unallocated: reusing the loader and append ids keeps every
        # existing graph's node numbering, so the regeneration diff is the fold
        # and nothing else.
        for load_id, fname in slots:
            g[load_id] = {"class_type": "LoadImage", "inputs": {"image": fname}}
        chain = None
        append_ids = iter(_REF_APPEND_NODES)
        # Under `native_ref` the loaders feed core's sockets directly and no
        # typed chain exists, so the append loop runs over nothing.
        for load_id, _fname in ([] if native_ref else slots):
            append_id = next(append_ids)
            g[append_id] = {"class_type": "MiniMaxH3AppendRefImage",
                            "inputs": _append_image_inputs(load_id, chain, ref_upscale,
                                                           ref_qwen_short_edge,
                                                           size_policy=ref_size_policy,
                                                           ref_short_edge=ref_short_edge)}
            chain = [append_id, 0]
        pic_chain = chain
        if ref_video:
            # There is NO fit node on this path, deliberately. The image path
            # has one because ComfyUI clamps reference images with
            # min(1.0, 2048/short_edge) where the reference does not. The video
            # path has the SAME class of divergence -- ComfyUI refuses to
            # upscale a reference video, the reference puts it on the full
            # canvas rule -- but closing it is expensive in a way the image one
            # is not: a 5s reference at full canvas is +32,256 rows, against
            # +7,168 for a `max` image reference. So the divergence is
            # documented and left open until the cost is known to buy anything.
            #
            # The typed append owns both media streams and the loader metadata.
            # The compiler emits its soundtrack immediately before its video,
            # preserving legacy labels while making ownership structural.
            # `start_time` 0 is the ffmpeg loader's form of the cv2 one's
            # skip_first_frames 0 / select_every_nth 1; it has no nth input.
            g["28"] = {"class_type": REF_VIDEO_LOADER,
                       "inputs": {"video": PLACEHOLDER_VIDEO,
                                  "force_rate": REF_VIDEO_FORCE_RATE,
                                  "custom_width": 0, "custom_height": 0,
                                  "frame_load_cap": length,
                                  "start_time": 0.0, "format": "AnimateDiff"}}
            g["28"]["inputs"]["video"] = (
                ref_video_file if ref_video_file is not None
                else PLACEHOLDER_VIDEO if ref_video_audio
                else PLACEHOLDER_VIDEO_SILENT)
            append_id = next(append_ids)
            append_inputs = {"frames": ["28", 0], "video_info": ["28", 3]}
            if ref_video_audio:
                append_inputs["soundtrack"] = ["28", 2]
            if chain is not None:
                append_inputs["references"] = chain
            g[append_id] = {"class_type": "MiniMaxH3AppendRefVideo",
                            "inputs": append_inputs}
            chain = [append_id, 0]
        if has_sprite:
            if not slots:
                raise SystemExit("sprite_trajectory requires at least one reference image slot (<Picture 1>)")
            sprite_cfg = dict(SPRITE_TRAJECTORY_DEFAULTS)
            if sprite_trajectory == "from_director":
                if not spatial_director:
                    raise SystemExit("sprite_trajectory='from_director' requires spatial_director=True or dict")
            elif isinstance(sprite_trajectory, str):
                sprite_cfg["keyframes"] = sprite_trajectory
            elif isinstance(sprite_trajectory, dict):
                bad_sp = sorted(set(sprite_trajectory) - set(SPRITE_TRAJECTORY_DEFAULTS))
                if bad_sp:
                    raise SystemExit(
                        f"sprite_trajectory dict has unknown keys {bad_sp}; "
                        f"expected {sorted(SPRITE_TRAJECTORY_DEFAULTS)}"
                    )
                sprite_cfg.update(sprite_trajectory)
            elif sprite_trajectory is not True:
                raise SystemExit(
                    f"sprite_trajectory must be bool, keyframes str, or dict; got {sprite_trajectory!r}"
                )
            append_id = next(append_ids)
            sprite_inputs: dict[str, Any] = {
                "image": [slots[0][0], 0],
                "length": ["27", 2],
                "keyframes": (
                    ["160", 2]
                    if sprite_trajectory == "from_director"
                    else str(sprite_cfg["keyframes"])
                ),
                "canvas_width": int(sprite_cfg["canvas_width"]),
                "canvas_height": int(sprite_cfg["canvas_height"]),
                "sprite_scale": float(sprite_cfg["sprite_scale"]),
                "use_vae": bool(sprite_cfg["use_vae"]),
            }
            if chain is not None:
                sprite_inputs["references"] = chain
            g[append_id] = {
                "class_type": SPRITE_TRAJECTORY_NODE,
                "inputs": sprite_inputs,
            }
            chain = [append_id, 0]
        if has_camera:
            if not slots:
                raise SystemExit("camera_trajectory requires at least one reference image slot (<Picture 1>)")
            cam_cfg = dict(CAMERA_TRAJECTORY_DEFAULTS)
            if isinstance(camera_trajectory, str):
                cam_cfg["preset"] = camera_trajectory
            elif isinstance(camera_trajectory, dict):
                bad_cm = sorted(set(camera_trajectory) - set(CAMERA_TRAJECTORY_DEFAULTS))
                if bad_cm:
                    raise SystemExit(
                        f"camera_trajectory dict has unknown keys {bad_cm}; "
                        f"expected {sorted(CAMERA_TRAJECTORY_DEFAULTS)}"
                    )
                cam_cfg.update(camera_trajectory)
            elif camera_trajectory is not True:
                raise SystemExit(
                    f"camera_trajectory must be bool, preset str, or dict; got {camera_trajectory!r}"
                )
            append_id = next(append_ids)
            has_extract_cam = extract_camera_video is not None and extract_camera_video is not False
            if has_extract_cam:
                ext_cfg = dict(EXTRACT_CAMERA_TRAJECTORY_DEFAULTS)
                ext_video_file = PLACEHOLDER_VIDEO_SILENT
                if isinstance(extract_camera_video, str):
                    ext_video_file = extract_camera_video
                elif isinstance(extract_camera_video, dict):
                    ext_video_file = str(extract_camera_video.get("video", PLACEHOLDER_VIDEO_SILENT))
                    for ek, ev in extract_camera_video.items():
                        if ek == "video":
                            continue
                        if ek not in EXTRACT_CAMERA_TRAJECTORY_DEFAULTS:
                            raise SystemExit(
                                f"extract_camera_video dict has unknown key {ek!r}; "
                                f"expected ['video', *{sorted(EXTRACT_CAMERA_TRAJECTORY_DEFAULTS)}]"
                            )
                        ext_cfg[ek] = ev
                elif extract_camera_video is not True:
                    raise SystemExit(
                        f"extract_camera_video must be bool, video path str, or dict; got {extract_camera_video!r}"
                    )
                g["28"] = {
                    "class_type": REF_VIDEO_LOADER,
                    "inputs": {
                        "video": ext_video_file,
                        "force_rate": REF_VIDEO_FORCE_RATE,
                        "custom_width": 0,
                        "custom_height": 0,
                        "frame_load_cap": length,
                        "start_time": 0.0,
                        "format": "AnimateDiff",
                    },
                }
                g["214"] = {
                    "class_type": EXTRACT_CAMERA_TRAJECTORY_NODE,
                    "inputs": {
                        "images": ["28", 0],
                        "num_keyframes": int(ext_cfg["num_keyframes"]),
                        "target_length": ["27", 2],
                        "fov_mode": str(ext_cfg["fov_mode"]),
                        "fov_x_deg": float(ext_cfg["fov_x_deg"]),
                        "smoothing": float(ext_cfg["smoothing"]),
                        "score_consistency": bool(ext_cfg["score_consistency"]),
                    },
                }
            cam_inputs: dict[str, Any] = {
                "image": [slots[0][0], 0],
                "length": ["27", 2],
                "preset": "custom_keyframes" if has_extract_cam else str(cam_cfg["preset"]),
                "strength": float(cam_cfg["strength"]),
                "keyframes": ["214", 0] if has_extract_cam else str(cam_cfg["keyframes"]),
                "fov_mode": "custom" if has_extract_cam else str(cam_cfg["fov_mode"]),
                "fov_x_deg": ["214", 1] if has_extract_cam else float(cam_cfg["fov_x_deg"]),
                "void_fill": str(cam_cfg["void_fill"]),
                "canvas_width": int(cam_cfg["canvas_width"]),
                "canvas_height": int(cam_cfg["canvas_height"]),
                "beat_speed_gain": float(cam_cfg["beat_speed_gain"]),
                "use_vae": bool(cam_cfg["use_vae"]),
            }
            if chain is not None:
                cam_inputs["references"] = chain
            g[append_id] = {
                "class_type": CAMERA_TRAJECTORY_NODE,
                "inputs": cam_inputs,
            }
            chain = [append_id, 0]
        if ref_audio:
            # Standalone audio is appended after visual references, matching
            # the legacy conditioner's presentation order. The typed compiler
            # performs the generation-duration cap internally.
            if three_ref_cover:
                tr_cfg = dict(THREE_REF_COVER_DEFAULTS)
                if isinstance(three_ref_cover, dict):
                    tr_cfg.update(three_ref_cover)
                ref_audio_specs = (
                    ("33", "204", str(tr_cfg.get("ref1_audio", PLACEHOLDER_AUDIO)),
                     float(tr_cfg["ref1_start_s"]), float(tr_cfg["ref1_dur_s"])),
                    ("205", "206", str(tr_cfg.get("ref2_audio", PLACEHOLDER_AUDIO)),
                     float(tr_cfg["ref2_start_s"]), float(tr_cfg["ref2_dur_s"])),
                    ("207", "208", str(tr_cfg.get("ref3_audio", PLACEHOLDER_AUDIO)),
                     float(tr_cfg["ref3_start_s"]), float(tr_cfg["ref3_dur_s"])),
                )
                for load_aid, trim_aid, audio_file, start_s, dur_s in ref_audio_specs:
                    g[load_aid] = {"class_type": "LoadAudio",
                                   "inputs": {"audio": audio_file}}
                    g[trim_aid] = {"class_type": "TrimAudioDuration",
                                   "inputs": {"audio": [load_aid, 0],
                                              "start_index": start_s,
                                              "duration": dur_s}}
                    append_id = next(append_ids)
                    append_inputs = {"audio": [trim_aid, 0]}
                    if chain is not None:
                        append_inputs["references"] = chain
                    g[append_id] = {"class_type": "MiniMaxH3AppendRefAudio",
                                    "inputs": append_inputs}
                    chain = [append_id, 0]
            else:
                g["33"] = {"class_type": "LoadAudio",
                           "inputs": {"audio": PLACEHOLDER_AUDIO}}
                append_id = next(append_ids)
                append_inputs = {"audio": ["33", 0]}
                if chain is not None:
                    append_inputs["references"] = chain
                g[append_id] = {"class_type": "MiniMaxH3AppendRefAudio",
                                "inputs": append_inputs}
                chain = [append_id, 0]
        if not native_ref and n_refs and chain != [terminal_ref, 0]:
            raise AssertionError(
                f"typed reference chain ended at {chain}, expected "
                f"{[terminal_ref, 0]}")
    else:
        # i2v takes its geometry from the keyframe node (below); every other
        # task takes it from Resolution, so the cost of the choice is visible
        # on the node where the choice is made.
        #
        # `MiniMaxH3Conditioning`, not core's `MiniMaxH3ImageToVideo`. It owns
        # the canvas itself, so the separate `MiniMaxH3KeyframeCanvas` that
        # used to sit at node 17 and hand sizes forward is gone -- one geometry
        # owner rather than two in series. Current ComfyUI owns the H3 special
        # tokens in its native tokenizer; the ignored legacy schema slot is
        # omitted from new API workflows.
        inputs = {"clip": ["2", 0], "vae": vae_enc, "prompt": prompt}
        if task == "i2v":
            if spatial_director_on or canvas_mode == "explicit":
                inputs |= {"width": ["27", 0], "height": ["27", 1],
                           "length": ["27", 2], "canvas": "explicit"}
            else:
                # `canvas` carries what node 17's `mode` used to: derive the canvas
                # from the keyframe, or hold the geometry the caller typed. The
                # length window and the aspect refusal ride along inside the node,
                # so a graph edited in the UI afterwards keeps both.
                inputs |= {"width": cv["width"], "height": cv["height"],
                           "length": length,
                           "canvas": ("from_keyframe"
                                      if canvas_mode == "match_keyframe"
                                      else "explicit")}
            # first_frame only. Wiring `last_frame` from a second LoadImage
            # turns this into the fl2va task the checkpoint is named for; every
            # other node stays the same. Unlike core, wiring ONLY `last_frame`
            # is now also a valid graph -- the lone frame anchors the canvas
            # instead of being cropped into one chosen elsewhere.
            if first_frame:
                g["15"] = {"class_type": "LoadImage",
                           "inputs": {"image": first_frame_image}}
                inputs["first_frame"] = ["15", 0]
            if last_frame:
                # The second LoadImage is the whole difference between
                # i2va and fl2va. The canvas still comes from the FIRST
                # frame under `from_keyframe` -- the release resolves it
                # on `keyframes[0]` and the closing frame cover-crops to
                # match -- so wiring this does not move the geometry
                # owner, and both placeholders are square, which keeps
                # the crop a no-op until somebody loads real stills.
                g["16"] = {"class_type": "LoadImage",
                           "inputs": {"image": PLACEHOLDER_IMAGE_B}}
                inputs["last_frame"] = ["16", 0]
        else:
            # No keyframe, so there is nothing to derive a canvas from and
            # Resolution owns it. `canvas` is inert on this path and is stated
            # rather than left to the default, so the graph says which rule it
            # is under.
            inputs |= {"width": ["27", 0], "height": ["27", 1],
                       "length": ["27", 2], "canvas": "explicit"}
        g["5"] = {"class_type": "MiniMaxH3Conditioning", "inputs": inputs}
        if hidden_preamble is not None:
            if task != "t2v" or single_frame:
                raise SystemExit("hidden_preamble in build_api is wired on plain t2v video graphs")
            g["5"] = {
                "class_type": "MiniMaxH3HiddenPreamble",
                "inputs": {
                    "clip": ["2", 0],
                    "preamble": str(hidden_preamble.get("preamble", "")),
                    "prompt": prompt,
                    "layer": int(hidden_preamble.get("layer", 50)),
                    "norm": str(hidden_preamble.get("norm", "body_keep_first")),
                    "drop_row0": bool(hidden_preamble.get("drop_row0", False)),
                },
            }
            g["61"] = {
                "class_type": "MiniMaxH3EmptyLatent",
                "inputs": {
                    "mode": "av",
                    "width": ["27", 0],
                    "height": ["27", 1],
                    "length": ["27", 2],
                },
            }
        elif single_frame and not guide_image:
            if task == "i2v":
                raise SystemExit(
                    "single_frame is text to image on MiniMaxH3Conditioning: with one "
                    "frame a keyframe would be the whole picture")
            g["5"]["inputs"]["single_frame"] = True

    model_src = ["1", 0]
    if lora is not None:
        # Before the attention patches, not after. Either order renders -- a
        # LoRA patches weights and our node patches an attention function, so
        # they touch different surfaces -- but applying the LoRA clones the
        # ModelPatcher, and keeping that clone upstream of both attention
        # nodes avoids inserting it between the two that have to compose.
        # The load-bearing ordering constraint is sage-then-Sol (see
        # docs/attention/SOLATTN.md's Ordering section). A LoRA in front of both is
        # orthogonal to it and does not belong in that constraint.
        # Node id 18; 20/21/22 are already spoken for.
        # The turbo pack's loader is not a drop-in for LoraLoaderModelOnly and
        # substituting one for the other is a silent-wrong, not an error: our
        # base is PRUNED, and this LoRA's time conditioning has to be
        # re-injected at run time from a grid the pack ships. The stock loader
        # applies the weights, skips that, and reports nothing.
        # A third loader, and it is not interchangeable with either of the
        # others. A PDD file reaches the model on three surfaces and only one
        # of them is a weight patch: the adaln update is a runtime injection
        # on our pruned base, and the per-interval output heads are not a
        # delta at all. `LoraLoaderModelOnly` would apply the 208 backbone
        # modules, skip the rest with a log line, and render -- the same
        # silent-partial shape the pack note above describes.
        if lora_branch:
            # The granular inputs are written at their defaults, so a graph says
            # what it does and a runner patch can reach them (0.152.0).
            g["18"] = {"class_type": LORA_BRANCH_NODE,
                       "inputs": {"model": model_src, "lora_name": lora[0],
                                  "strength": lora[1], "modules": "all", "blocks": lora_blocks,
                                  "start_percent": 0.0, "end_percent": 1.0}}
        else:
            g["18"] = {"class_type": "LoraLoaderModelOnly",
                       "inputs": {"model": model_src, "lora_name": lora[0],
                                  "strength_model": lora[1]}}
        model_src = ["18", 0]
    if task_lora is not None:
        g["72"] = {"class_type": LORA_BRANCH_NODE,
                   "inputs": {"model": model_src, "lora_name": task_lora[0],
                              "strength": task_lora[1], "modules": "all",
                              "blocks": "all", "start_percent": 0.0,
                              "end_percent": 1.0}}
        model_src = ["72", 0]
    if channel_balance is not None:
        # Weight patches on q_norm/k_norm of the lopsided blocks; no runtime
        # cost, so its position only needs to precede the attention nodes.
        # Node id 50: 47-49 are taken by the VAE-precision and freeze arms.
        g["50"] = {"class_type": "MiniMaxH3ChannelBalance",
                   "inputs": {"model": model_src, "balance": channel_balance,
                              "blocks": "49", "alpha": 0.5, "loud_share": 0.15}}
        model_src = ["50", 0]
    sh = shift if shift is not None else SIGMA_SHIFT
    g["19"] = {"class_type": "MiniMaxH3SigmaShift",
               "inputs": {"model": model_src, **sh}}
    model_src = ["19", 0]
    if dense_backend is not None:
        # Core's node: `set_model_optimized_attention`, which is the function
        # our Sol node's dense fallback calls, so Sol composes on top of it
        # exactly as core's own block-sparse node would. Node id 58. It was 60
        # for the three probes that carried it on 2026-09-15, which is also
        # ManualSigmas' id below: harmless while no probe set both, a silent
        # overwrite once every graph carried the backend. 50-57 are the typed
        # reference appends (`_REF_APPEND_NODES`).
        g["58"] = {"class_type": "ModelAttentionBackend",
                   "inputs": {"model": model_src, "attention": dense_backend}}
        model_src = ["58", 0]
    if sage:
        g["20"] = {"class_type": "MiniMaxH3SageAttention",
                   "inputs": {"model": model_src, **dict(
                       SAGE_NODE,
                       **({} if head_chunks is None
                          else {"head_chunks": head_chunks}),
                       **({} if sage_mode is None else {"mode": sage_mode}))}}
        model_src = ["20", 0]
    if core_vsa is not None:
        if sol is not None:
            raise SystemExit("core_vsa takes Sol's slot and replaces the block attention; "
                             "pass it with sol=None")
        g["21"] = {"class_type": SOL_CORE_NODE,
                   "inputs": {"model": model_src, **core_vsa}}
        model_src = ["21", 0]
    if sol is not None and sol_impl == "core":
        # ComfyUI core's own Sol node in our node's slot, at ITS OWN schema
        # defaults (h3_config.SOL_CORE_DEFAULTS, inherited and re-read against
        # /object_info on every validating build). Also after sage: core puts
        # its override on top of whatever override is already on the hook and
        # sends every call it declines to that one, so sage stays the floor.
        # The `sol` recipe is ignored here on purpose -- this arm exists to
        # render core's node as core ships it.
        g["21"] = {"class_type": SOL_CORE_NODE,
                   "inputs": {"model": model_src, **SOL_CORE_DEFAULTS}}
        model_src = ["21", 0]
    elif sol is not None:
        if sol_impl != "ours":
            raise SystemExit(f"sol_impl={sol_impl!r} is not 'ours' or 'core'")
        # After sage, never before -- SolAttn composes with the attention
        # patches it finds, and reversed it overwrites ours and you silently
        # get sage only. Node id 21 matches `bench/bench_e2e_h3.py`.
        g["21"] = {"class_type": SOL_NODE,
                   "inputs": {"model": model_src, **sol_api_inputs(sol)}}
        model_src = ["21", 0]
    # `SageChainAssert` (node 23, and 43 on the split chain) stood here until
    # 2026-09-17, when the owner took it out of every generated graph. On the
    # default chain it could only confirm that no sage kernel ran, and its
    # flags, fixed at generation time, went stale the moment a graph was
    # edited in the editor. `bench/check_attention_defaults.py` grades the
    # wiring, and Sol logs its own composition. The node was deleted in 0.173.0
    # (owner, 2026-09-29); ids 23 and 43 stay reserved.
    if exact_blocks is not None:
        # After the attention nodes; exact blocks wrap on top (the node's
        # forward survives either order).
        g["51"] = {"class_type": "MiniMaxH3ExactBlocks",
                   "inputs": {"model": model_src, "blocks": exact_blocks}}
        model_src = ["51", 0]

    pre_cv_model_src = list(model_src)
    if media_control_vector is not None:
        if control_vector is not None:
            raise SystemExit("media_control_vector and control_vector are mutually exclusive")
        mcv = dict(media_control_vector)
        g["180"] = {"class_type": "LoadImage", "inputs": {"image": mcv.get("image_a", PLACEHOLDER_IMAGE_A)}}
        g["181"] = {"class_type": "LoadImage", "inputs": {"image": mcv.get("image_b", PLACEHOLDER_IMAGE_B)}}
        g["182"] = {
            "class_type": "MiniMaxH3MakeMediaControlVector",
            "inputs": {
                "model": list(pre_cv_model_src),
                "clip": ["2", 0],
                "image_a": ["180", 0],
                "image_b": ["181", 0],
                "output_name": str(mcv.get("output_name", "media_contrast")),
                "pooling": str(mcv.get("pooling", "scene_text")),
                "short_edge": int(mcv.get("short_edge", 512)),
                "scene_prompt": str(mcv.get("scene_prompt", prompt)),
                "overwrite": bool(mcv.get("overwrite", True)),
            },
        }
        steer_mcv_in: dict[str, Any] = dict(
            STEER_DEFAULTS,
            model=list(pre_cv_model_src),
            vector="none",
            strength=float(mcv.get("strength", 1.45)),
            mode=str(mcv.get("mode", STEER_DEFAULTS["mode"])),
            target=str(mcv.get("target", "description_only")),
            custom_vector=["182", 2],
        )
        g["115"] = {"class_type": STEER_NODE, "inputs": steer_mcv_in}
        model_src = ["115", 0]
        if mcv.get("release_references"):
            rel_mcv = mcv["release_references"]
            rel_in_mcv = (
                {
                    "end_percent": float(RELEASE_REFERENCES_DEFAULTS["end_percent"]),
                    "clean_level": float(RELEASE_REFERENCES_DEFAULTS["clean_level"]),
                }
                if rel_mcv is True
                else dict(rel_mcv)
            )
            g["135"] = {"class_type": RELEASE_REFERENCES_NODE, "inputs": {"model": model_src, **rel_in_mcv}}
            model_src = ["135", 0]
    elif control_vector is not None:
        # Post-refiner control-vector steering (MiniMaxH3Steer at node 115 and
        # 125+ for chained vectors, plus MiniMaxH3ReleaseReferences at 135 when
        # reference hold/release is configured): wraps DIFFUSION_MODEL before any
        # step cache so computed steps apply the vector(s) and cached steps reuse
        # the cached output.
        if release_references is not None:
            raise SystemExit("pass release_references inside control_vector when both are set")
        model_src = _wire_control_vectors(g, model_src, control_vector)
    elif release_references is not None and release_references is not False:
        if release_references is True:
            rel_in = {
                "end_percent": float(RELEASE_REFERENCES_DEFAULTS["end_percent"]),
                "clean_level": float(RELEASE_REFERENCES_DEFAULTS["clean_level"]),
            }
        elif isinstance(release_references, dict):
            bad_rel = sorted(set(release_references) - set(RELEASE_REFERENCES_DEFAULTS))
            if bad_rel:
                raise SystemExit(
                    f"release_references dict has unknown keys {bad_rel}; "
                    f"expected {sorted(RELEASE_REFERENCES_DEFAULTS)}"
                )
            rel_in = {
                "end_percent": float(release_references.get("end_percent", RELEASE_REFERENCES_DEFAULTS["end_percent"])),
                "clean_level": float(release_references.get("clean_level", RELEASE_REFERENCES_DEFAULTS["clean_level"])),
            }
            aep = float(release_references.get("audio_end_percent", RELEASE_REFERENCES_DEFAULTS["audio_end_percent"]))
            acl = float(release_references.get("audio_clean_level", RELEASE_REFERENCES_DEFAULTS["audio_clean_level"]))
            vep = float(release_references.get("video_end_percent", RELEASE_REFERENCES_DEFAULTS["video_end_percent"]))
            gep = float(release_references.get("guide_end_percent", RELEASE_REFERENCES_DEFAULTS["guide_end_percent"]))
            if "audio_end_percent" in release_references or "audio_clean_level" in release_references or aep < 1.0 or acl < 1.0:
                rel_in["audio_end_percent"] = aep
                rel_in["audio_clean_level"] = acl
            if "video_end_percent" in release_references or vep < 1.0:
                rel_in["video_end_percent"] = vep
            if "guide_end_percent" in release_references or gep < 1.0:
                rel_in["guide_end_percent"] = gep
        else:
            raise SystemExit(f"release_references must be bool or dict, got {release_references!r}")
        g["135"] = {"class_type": RELEASE_REFERENCES_NODE, "inputs": {"model": model_src, **rel_in}}
        model_src = ["135", 0]

    if query_router is not None:
        # Cross-modal 1x attention routing (MiniMaxH3QueryRouter at node 145, with
        # optional cloned conditioning prompts at 146=audio and 147=video).
        qr_in: dict[str, Any] = {
            "model": model_src,
            "section_split": str(query_router.get("section_split", "off")),
            "video_block_band": str(query_router.get("video_block_band", "all")),
            "audio_block_band": str(query_router.get("audio_block_band", "all")),
            "start_percent": float(query_router.get("start_percent", 0.0)),
            "end_percent": float(query_router.get("end_percent", 1.0)),
        }
        if "audio_prompt" in query_router:
            a_in = dict(g["5"]["inputs"], prompt=query_router["audio_prompt"])
            g["146"] = {"class_type": g["5"]["class_type"], "inputs": a_in}
            qr_in["audio_conditioning"] = ["146", 0]
        if "video_prompt" in query_router:
            v_in = dict(g["5"]["inputs"], prompt=query_router["video_prompt"])
            g["147"] = {"class_type": g["5"]["class_type"], "inputs": v_in}
            qr_in["video_conditioning"] = ["147", 0]
        for opt_key in (
            "aud_to_vid_gain",
            "aud_to_vid_mode",
            "audio_channel",
            "audio_time_start",
            "audio_time_end",
            "ref_img_gain",
            "ref_img_block_band",
            "ref_audio_stream",
        ):
            if opt_key in query_router:
                qr_in[opt_key] = query_router[opt_key]
        g["145"] = {"class_type": QUERY_ROUTER_NODE, "inputs": qr_in}
        model_src = ["145", 0]

    if spatial_query_router is not None:
        # Spatial 1x visual routing (MiniMaxH3SpatialQueryRouter at node 149, with
        # optional cloned region prompt conditioning at node 148, procedural
        # split_mask at nodes 190..197, or wired SpatialDirector mask at 160).
        same_prompt = bool(spatial_query_router.get("same_prompt", False))
        if same_prompt:
            region_cond_src = ["5", 0]
        else:
            r_prompt = spatial_query_router["region_prompt"]
            r_in = dict(g["5"]["inputs"], prompt=r_prompt)
            g["148"] = {"class_type": g["5"]["class_type"], "inputs": r_in}
            region_cond_src = ["148", 0]
        sqr_in: dict[str, Any] = {
            "model": model_src,
            "region_conditioning": region_cond_src,
            "x_start": float(spatial_query_router.get("x_start", 0.5)),
            "x_end": float(spatial_query_router.get("x_end", 1.0)),
            "y_start": float(spatial_query_router.get("y_start", 0.0)),
            "y_end": float(spatial_query_router.get("y_end", 1.0)),
            "invert": bool(spatial_query_router.get("invert", False)),
            "isolation": str(spatial_query_router.get("isolation", "early_0_24")),
            "audio_zone": str(spatial_query_router.get("audio_zone", "base")),
            "start_percent": float(spatial_query_router.get("start_percent", 0.0)),
            "end_percent": float(spatial_query_router.get("end_percent", 1.0)),
        }
        split_mask = spatial_query_router.get("split_mask")
        if split_mask is not None:
            sm_w = int(split_mask.get("width", cv["width"]))
            sm_h = int(split_mask.get("height", cv["height"]))
            sm_split = int(split_mask["split_frame"])
            sm_total = int(split_mask.get("total_frames", length))
            if not 0 < sm_split < sm_total:
                raise SystemExit(f"spatial_query_router split_mask split_frame={sm_split} invalid for total_frames={sm_total}")
            g["190"] = {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": sm_w, "height": sm_h}}
            g["191"] = {"class_type": "MaskToImage", "inputs": {"mask": ["190", 0]}}
            g["192"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["191", 0], "amount": sm_split}}
            g["193"] = {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": sm_w, "height": sm_h}}
            g["194"] = {"class_type": "MaskToImage", "inputs": {"mask": ["193", 0]}}
            g["195"] = {"class_type": "RepeatImageBatch", "inputs": {"image": ["194", 0], "amount": sm_total - sm_split}}
            g["196"] = {"class_type": "ImageBatch", "inputs": {"image1": ["192", 0], "image2": ["195", 0]}}
            g["197"] = {"class_type": "ImageToMask", "inputs": {"image": ["196", 0], "channel": "red"}}
            sqr_in["mask"] = ["197", 0]
        elif spatial_query_router.get("mask_from_director"):
            if not spatial_director_on:
                raise SystemExit("spatial_query_router mask_from_director=True requires spatial_director=True or dict")
            sqr_in["mask"] = ["160", 0]
        elif spatial_query_router.get("depth_beat_mask"):
            dbm = dict(spatial_query_router["depth_beat_mask"])
            use_res_wires = not (task == "i2v" and not spatial_director_on and canvas_mode != "explicit")
            dbm_in: dict[str, Any] = {
                "mode": str(dbm.get("mode", "depth_band")),
                "beat_timing": str(dbm.get("beat_timing", "auto_from_audio")),
                "length": ["27", 2] if use_res_wires else length,
                "width": ["27", 0] if use_res_wires else cv["width"],
                "height": ["27", 1] if use_res_wires else cv["height"],
                "near_quantile": float(dbm.get("near_quantile", 0.65)),
                "far_quantile": float(dbm.get("far_quantile", 1.0)),
                "feather": float(dbm.get("feather", 0.08)),
                "cut_frame": int(dbm.get("cut_frame", 85)),
                "pulse_decay_frames": int(dbm.get("pulse_decay_frames", 12)),
                "invert": bool(dbm.get("invert", False)),
            }
            if task == "i2v" and first_frame:
                dbm_in["image"] = ["15", 0]
            if dbm.get("audio_from_freeze"):
                if not freeze_audio:
                    raise SystemExit("depth_beat_mask audio_from_freeze=True requires freeze_audio=True")
                dbm_in["audio"] = ["48", 0]
            g["198"] = {"class_type": DEPTH_BEAT_MASK_NODE, "inputs": dbm_in}
            sqr_in["mask"] = ["198", 0]
        g["149"] = {"class_type": SPATIAL_QUERY_ROUTER_NODE, "inputs": sqr_in}
        model_src = ["149", 0]

    if self_mask_router is not None:
        model_src = _wire_self_mask_router(g, model_src, prompt, self_mask_router)

    if clause_volume is not None:
        cv_prompt_ref = g["5"]["inputs"]["prompt"]
        if isinstance(cv_prompt_ref, str):
            g["133"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": cv_prompt_ref}}
            g["5"]["inputs"]["prompt"] = ["133", 0]
            cv_prompt_ref = ["133", 0]
        g["151"] = {
            "class_type": "MiniMaxH3ClauseVolume",
            "inputs": {
                "model": model_src,
                "clip": ["2", 0],
                "prompt": cv_prompt_ref,
                "target_phrases": str(clause_volume.get("target_phrases", "")),
                "video_gain": float(clause_volume.get("video_gain", 1.0)),
                "audio_gain": float(clause_volume.get("audio_gain", 1.0)),
                "enable_temporal_ramp": bool(clause_volume.get("enable_temporal_ramp", False)),
                "ramp_end_gain": float(clause_volume.get("ramp_end_gain", 8.0)),
                "backend": str(clause_volume.get("backend", "auto")),
                "seal_ramp_qtxt": bool(clause_volume.get("seal_ramp_qtxt", False)),
            },
        }
        model_src = ["151", 0]

    if articulation_router is not None:
        g["152"] = {
            "class_type": "MiniMaxH3ArticulationRouter",
            "inputs": {
                "model": model_src,
                "mode": str(articulation_router.get("mode", "mute_articulation")),
                "articulation_gain": float(articulation_router.get("articulation_gain", 1.0)),
                "seal_txt_to_aud": bool(articulation_router.get("seal_txt_to_aud", True)),
                "backend": str(articulation_router.get("backend", "auto")),
            },
        }
        model_src = ["152", 0]

    if cache is not None:
        # Step caching, after the attention nodes: the cache is a
        # forward-skipping wrapper on top of the attention composition, not
        # part of it. On a reused step nothing downstream of the
        # wrapper runs -- sage and Sol included -- which is the mechanism, not
        # a conflict. See CACHE_NODE in h3_config.py for why this arm exists
        # and its re-noising-sampler caveat. Node id 44: 28-33 are the reference loaders
        # and split path, 34-39 the reference image slots, 40-43 the plain
        # chain `split_at` builds.
        g["44"] = {"class_type": CACHE_NODE_CLASS,
                   "inputs": {"model": model_src, **cache}}
        model_src = ["44", 0]

    # Reports what the assembled conditioning actually costs, before the
    # sampler runs. Pass-through, so it cannot change the render.
    _preflight_samples = ["61", 0] if "61" in g else ["5", 1]
    g["26"] = {"class_type": "MiniMaxH3Preflight",
               "inputs": {"conditioning": ["5", 0], "samples": _preflight_samples}}

    # Where the sampler's sigmas come from, and it is the whole point of the
    # PDD rewiring.
    #
    # Every knob that can put a distilled render off its own grid --
    # `scheduler`, `steps` -- lives on BasicScheduler, which sits DOWNSTREAM of
    # every model-patch node. So the PDD node could only ever observe the
    # schedule after the fact and report on it, and three separate footguns
    # followed from that: a scheduler that is not `simple`, a step count that
    # does not tile the 32-point grid, and evaluation off the block boundaries
    # entirely. Each was caught, if at all, by a static check over SHIPPED
    # graphs -- so a hand-edited or hand-built graph had nothing.
    #
    # Emitting the schedule from the PDD node inverts the dependency. The
    # sampler steps at exactly the boundaries the heads were fused for, there
    # is no scheduler widget to get wrong, and off-grid is not expressible.
    # `ComfyUI-UtilsCollection` reached the same design from the other end --
    # its off-grid error tells you to use its SIGMAS output; this makes that
    # the wiring rather than the advice.
    #
    # Numerically inert on every shipped PDD graph: the node emits
    # `1 - pdd_time_grid`, which IS the plain shifted schedule for the block
    # count, and that is bit-identical to `BasicScheduler(simple, N)` at 2, 4
    # and 8 steps. Graded by `bench/check_pdd_sigmas.py` against ComfyUI's own
    # `calculate_sigmas` rather than against a value computed here.
    #
    # A split graph keeps BasicScheduler: `SplitSigmas` wants one schedule fed
    # to both halves and that combination has never shipped with PDD, so it
    # keeps the old path rather than inheriting an untested one.
    if manual_sigmas:
        g["60"] = {"class_type": "ManualSigmas",
                   "inputs": {"sigmas": manual_sigmas}}
    _sigma_src = ["60", 0] if manual_sigmas else ["8", 0]
    g["10"]["inputs"]["sigmas"] = _sigma_src
    if _sigma_src == ["8", 0]:
        g["8"]["inputs"]["model"] = model_src
    else:
        del g["8"]

    # The guider, from the same variable the sigma source above used.
    g["9"]["inputs"]["model"] = model_src
    g["9"]["inputs"]["conditioning"] = ["26", 0]
    g["10"]["inputs"]["latent_image"] = ["26", 1]

    if split_at:
        # Two-stage split. ONE BasicScheduler feeds SplitSigmas, so both halves
        # sample the same curve -- that shared schedule is the whole
        # precondition, and it is why both stages must also share a shift.
        #
        # Built on SamplerCustomAdvanced rather than KSamplerAdvanced. Krea 2's
        # version of this uses KSamplerAdvanced, and KSamplerAdvanced with
        # add_noise disabled was BROKEN on nested latents until core 27bca654
        # (2026-08-12): it called torch.zeros(latent.size()) on a NestedTensor,
        # which is what H3's AV latent is. The custom-sampler route was never
        # broken.
        #
        # `split_at` counts steps of the shared schedule, so at 8 steps
        # split_at=1 means stage 1 runs step 0 alone. H3's schedule is far more
        # front-loaded than Krea 2's -- at shift 12 seven of eight evals sit at
        # sigma >= 0.8 and the final interval covers the bottom 63% of the
        # range -- so the useful boundary is much lower here. Sweep from 1.
        if not lora:
            raise SystemExit(
                "split_at needs a `lora`: the point of the split is that the "
                "two stages run different models. Without one both halves are "
                "the same model and the split is an expensive no-op.")
        g["29"] = {"class_type": "SplitSigmas",
                   "inputs": {"sigmas": ["8", 0], "step": split_at}}
        g["30"] = {"class_type": "DisableNoise", "inputs": {}}

        # `model_src` carries the LoRA. The second chain is the plain model.
        plain_src = _plain_model_chain(g, sage=sage, sol=sol, shift=shift,
                                       head_chunks=head_chunks,
                                       dense_backend=dense_backend)
        # base_last: distilled student takes the high-noise majority, the plain
        #   base model finishes. This is the ordering for ref2v -- the
        #   student's measured deficit is high-frequency detail, resolved at
        #   low sigma, and high-frequency identity is what a reference is for,
        #   so the intuitive ordering puts its weakness where demand is highest.
        # base_first: the Krea 2 ordering, base for composition then a fast
        #   distilled finish. Right when the finish is about sharpness.
        stage1, stage2 = ((model_src, plain_src) if split_base_last
                          else (plain_src, model_src))
        g["8"]["inputs"]["model"] = stage1
        g["9"]["inputs"]["model"] = stage1
        g["31"] = {"class_type": "BasicGuider",
                   "inputs": {"model": stage2, "conditioning": ["26", 0]}}
        g["32"] = {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["30", 0], "guider": ["31", 0],
                              "sampler": ["7", 0], "sigmas": ["29", 1],
                              "latent_image": ["10", 0]}}
        # Stage 1 takes the high half and hands its leftover-noise latent on.
        # `add_noise` is not a knob here: stage 2's noise source is
        # DisableNoise, which is the custom-sampler spelling of it.
        g["10"]["inputs"]["sigmas"] = ["29", 0]
        g["11"]["inputs"]["samples"] = ["32", 0]
        g["12"]["inputs"]["samples"] = ["32", 0]
        if stamp:
            raise SystemExit("stamp and split_at are not wired together")

    if stamp:
        # Bench only. Sits inline between the sampler and both decoders so it
        # has a real data dependency on the sampler's output -- ComfyUI orders
        # by dependency, not graph position, and a stamp with no such edge can
        # legally run BEFORE sampling and record pre-render state. It also
        # needs SIGMAS: n_sparse is the sigma window intersected with the
        # schedule and is readable from nothing else.
        g["22"] = {"class_type": "MiniMaxH3ProvenanceStamp",
                   "inputs": {"latent": ["10", 0], "model": model_src,
                              "sigmas": _sigma_src, "note": f"bench {task}"}}
        g["11"]["inputs"]["samples"] = ["22", 0]
        g["12"]["inputs"]["samples"] = ["22", 0]

    if freeze_audio:
        if single_frame or split_at or stamp:
            raise SystemExit(
                "freeze_audio does not compose with single_frame, split_at or "
                "stamp: each rewires the sampler's latent or the audio decoder")
        # Node ids 48 and 49 were free (45 too). The node takes the preflight's
        # latent so the report still describes the graph that runs, and hands
        # the sampler the same latent with the track written in and the mask
        # attached. Node 12 goes: nothing may consume the decoded audio stream
        # on this graph, and an unconsumed node reads as intentional wiring.
        g["48"] = {"class_type": "LoadAudio", "inputs": {"audio": freeze_track}}
        g["49"] = {"class_type": "MiniMaxH3FreezeAudio",
                   "inputs": {"latent": ["26", 1], "audio_vae": ["4", 0],
                              "audio": ["48", 0],
                              "start_seconds": freeze_start,
                              "audio_mask": freeze_mask, "level": "clip_guard"}}
        g["10"]["inputs"]["latent_image"] = ["49", 0]
        g["13"]["inputs"]["audio"] = ["49", 1]
        del g["12"]
        if freeze_guide:
            # Between the conditioner and the preflight on the positive path,
            # so the preflight prices the rows the guide adds. Node id 70.
            g["70"] = {"class_type": "MiniMaxH3AddGuide",
                       "inputs": {"positive": ["5", 0], "audio_vae": ["4", 0],
                                  "latent": ["5", 1], "audio": ["48", 0],
                                  "frame_idx": 0}}
            g["26"]["inputs"]["conditioning"] = ["70", 0]
    elif freeze_guide:
        raise SystemExit("freeze_guide needs freeze_audio")

    if guide_video or guide_image or guide_audio or sound_cues or guide_first_ref_frame:
        if sum(bool(x) for x in (guide_video, guide_image, guide_audio, sound_cues, guide_first_ref_frame)) > 1:
            raise SystemExit("guide_video, guide_image, guide_audio, sound_cues and guide_first_ref_frame are mutually exclusive")
        if freeze_guide or freeze_song:
            raise SystemExit("guide_video/guide_image/guide_audio/sound_cues/guide_first_ref_frame do not compose with freeze_guide or freeze_song")
        if guide_first_ref_frame:
            if not ref or not slots:
                raise SystemExit("guide_first_ref_frame requires an r2v graph with at least one reference image (<Picture 1>)")
            if single_frame:
                raise SystemExit("guide_first_ref_frame requires single_frame=False")
            g["70"] = {
                "class_type": GUIDE_LATENT_NODE,
                "inputs": {
                    "positive": ["5", 0],
                    "vae": vae_enc,
                    "latent": ["5", 1],
                    "guide": [slots[0][0], 0],
                    "frame_idx": 0,
                    "single_frame": False,
                },
            }
            g["26"]["inputs"]["conditioning"] = ["70", 0]
            g["26"]["inputs"]["samples"] = ["70", 1]
        elif guide_video:
            g["71"] = {"class_type": REF_VIDEO_LOADER,
                       "inputs": {"video": PLACEHOLDER_VIDEO_SILENT,
                                  "force_rate": REF_VIDEO_FORCE_RATE,
                                  "custom_width": 0, "custom_height": 0,
                                  "frame_load_cap": length,
                                  "start_time": 0.0, "format": "AnimateDiff"}}
            g["70"] = {"class_type": GUIDE_LATENT_NODE,
                       "inputs": {"positive": ["5", 0], "vae": vae_enc,
                                  "latent": ["5", 1], "guide": ["71", 0],
                                  "frame_idx": 0, "single_frame": False}}
            g["26"]["inputs"]["conditioning"] = ["70", 0]
            g["26"]["inputs"]["samples"] = ["70", 1]
        elif guide_image:
            if "16" in g:
                raise SystemExit("guide_image uses LoadImage slot 16; pass ref_image_count=1")
            g["16"] = {"class_type": "LoadImage",
                       "inputs": {"image": guide_file or PLACEHOLDER_IMAGE_B}}
            g["70"] = {"class_type": GUIDE_LATENT_NODE,
                       "inputs": {"positive": ["5", 0], "vae": vae_enc,
                                  "latent": ["5", 1], "guide": ["16", 0],
                                  "frame_idx": 0, "single_frame": True}}
            g["26"]["inputs"]["conditioning"] = ["70", 0]
            g["26"]["inputs"]["samples"] = ["70", 1]
        elif sound_cues:
            if single_frame:
                raise SystemExit("sound_cues requires single_frame=False")
            sc_cfg = dict(SOUND_CUES_DEFAULTS)
            if sound_cues == "from_director":
                if not spatial_director:
                    raise SystemExit("sound_cues='from_director' requires spatial_director=True or dict")
            elif isinstance(sound_cues, str):
                sc_cfg["cues"] = sound_cues
            elif isinstance(sound_cues, dict):
                bad_sc = sorted(set(sound_cues) - set(SOUND_CUES_DEFAULTS))
                if bad_sc:
                    raise SystemExit(
                        f"sound_cues dict has unknown keys {bad_sc}; "
                        f"expected {sorted(SOUND_CUES_DEFAULTS)}"
                    )
                sc_cfg.update(sound_cues)
            else:
                raise SystemExit(f"sound_cues must be cues str or dict; got {sound_cues!r}")
            g["70"] = {
                "class_type": SOUND_CUES_NODE,
                "inputs": {
                    "positive": ["5", 0],
                    "latent": ["5", 1],
                    "audio_vae": ["4", 0],
                    "cues": (
                        ["160", 1]
                        if sound_cues == "from_director"
                        else str(sc_cfg["cues"])
                    ),
                    "snap_to_3f": bool(sc_cfg["snap_to_3f"]),
                    "floor_dbfs": float(sc_cfg["floor_dbfs"]),
                    "seed": int(sc_cfg["seed"]),
                },
            }
            g["26"]["inputs"]["conditioning"] = ["70", 0]
            g["26"]["inputs"]["samples"] = ["70", 1]
        else:
            if single_frame:
                raise SystemExit("guide_audio requires single_frame=False")
            assert guide_audio
            if len(guide_audio) > 11:
                raise SystemExit(f"at most 11 guide_audio islands (ids 70 and 150-159); got {len(guide_audio)}")
            audio_loader_nids: dict[str, str] = {}
            cur_cond: list[Any] = ["5", 0]
            cur_lat: list[Any] = ["5", 1]
            for idx, (f_idx, aud_name) in enumerate(guide_audio):
                load_nid = audio_loader_nids.get(aud_name)
                if load_nid is None:
                    if len(audio_loader_nids) >= 5:
                        raise SystemExit("at most 5 distinct guide_audio files (LoadAudio ids 145-149)")
                    load_nid = str(145 + len(audio_loader_nids))
                    audio_loader_nids[aud_name] = load_nid
                    g[load_nid] = {"class_type": "LoadAudio", "inputs": {"audio": aud_name}}
                guide_nid = "70" if idx == 0 else str(150 + idx - 1)
                g[guide_nid] = {
                    "class_type": GUIDE_LATENT_NODE,
                    "inputs": {
                        "positive": cur_cond,
                        "latent": cur_lat,
                        "frame_idx": int(f_idx),
                        "single_frame": False,
                        "audio": [load_nid, 0],
                        "audio_vae": ["4", 0],
                    },
                }
                cur_cond = [guide_nid, 0]
                cur_lat = [guide_nid, 1]
            g["26"]["inputs"]["conditioning"] = cur_cond
            g["26"]["inputs"]["samples"] = cur_lat

    if mid_guides:
        if single_frame:
            raise SystemExit("mid_guides requires single_frame=False")
        if guide_video or guide_image or guide_audio or sound_cues:
            raise SystemExit("mid_guides does not compose with guide_video/guide_image/guide_audio/sound_cues here")
        if len(mid_guides) > 6:
            raise SystemExit(f"at most 6 mid_guides supported here (ids 70 and 150-154); got {len(mid_guides)}")
        cur_cond = list(g["26"]["inputs"]["conditioning"])
        cur_lat = list(g["26"]["inputs"]["samples"])
        for idx, (f_idx, img_name) in enumerate(mid_guides):
            f_int = int(f_idx)
            if f_int < 0 or f_int >= length - 1 or (f_int % 17) != 0:
                raise SystemExit(
                    f"mid_guides[{idx}] frame_idx={f_int} must be a 17*m anchor inside [0, {length - 1})"
                )
            load_nid = str(185 + idx)
            guide_nid = "70" if idx == 0 else str(150 + idx - 1)
            g[load_nid] = {"class_type": "LoadImage", "inputs": {"image": str(img_name)}}
            g[guide_nid] = {
                "class_type": GUIDE_LATENT_NODE,
                "inputs": {
                    "positive": cur_cond,
                    "vae": vae_enc,
                    "latent": cur_lat,
                    "guide": [load_nid, 0],
                    "frame_idx": f_int,
                    "single_frame": False,
                },
            }
            cur_cond = [guide_nid, 0]
            cur_lat = [guide_nid, 1]
        g["26"]["inputs"]["conditioning"] = cur_cond
        g["26"]["inputs"]["samples"] = cur_lat

    if freeze_windows:
        if freeze_audio or single_frame or split_at or stamp:
            raise SystemExit("freeze_windows composes with none of freeze_audio, single_frame, split_at, stamp")
        if freeze_windows != 2:
            raise SystemExit("freeze_windows: only the two-window seam is built here; a loop needs TensorLoop")
        # Window 0: the window node in the freeze node's place. Window 1: a
        # second window node fed the first sampler's output, its own noise
        # (seed + 1), its own guider and sampler on the same model, sigmas
        # and conditioning; decoded separately, its context frames dropped,
        # the two image batches joined, and the muxer on the span audio.
        # Node ids 48 (LoadAudio), 62-69 (free).
        g["48"] = {"class_type": "LoadAudio", "inputs": {"audio": freeze_track}}
        g["62"] = {"class_type": "MiniMaxH3FreezeAudioWindow",
                   "inputs": {"latent": ["26", 1], "audio_vae": ["4", 0], "audio": ["48", 0],
                              "start_seconds": 0.0, "context_frames": freeze_context,
                              "audio_mask": freeze_mask, "level": "clip_guard"}}
        g["10"]["inputs"]["latent_image"] = ["62", 0]
        g["63"] = {"class_type": "MiniMaxH3FreezeAudioWindow",
                   "inputs": {"latent": ["26", 1], "audio_vae": ["4", 0], "audio": ["48", 0],
                              # the first window's next_start_seconds, wired
                              "start_seconds": ["62", 4], "context_frames": freeze_context,
                              "previous": ["10", 0],
                              "audio_mask": freeze_mask, "level": "clip_guard"}}
        g["64"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed + 1}}
        g["65"] = {"class_type": "BasicGuider",
                   "inputs": {"model": g["9"]["inputs"]["model"], "conditioning": ["26", 0]}}
        g["66"] = {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["64", 0], "guider": ["65", 0], "sampler": ["7", 0],
                              "sigmas": g["10"]["inputs"]["sigmas"], "latent_image": ["63", 0]}}
        g["67"] = {"class_type": "VAEDecode", "inputs": {"samples": ["66", 0], "vae": ["3", 0]}}
        g["68"] = {"class_type": "ImageFromBatch",
                   "inputs": {"image": ["67", 0], "batch_index": freeze_context,
                              "length": length - freeze_context}}
        g["69"] = {"class_type": "ImageBatch", "inputs": {"image1": ["11", 0], "image2": ["68", 0]}}
        g["13"]["inputs"]["images"] = ["69", 0]
        g["13"]["inputs"]["audio"] = ["63", 2]
        del g["12"]

    if freeze_gain:
        # Node id 73, between the model chain and the guider (and the
        # scheduler, which reads the same model object).
        g["73"] = {"class_type": "MiniMaxH3AudioAttentionGain",
                   "inputs": {"model": g["9"]["inputs"]["model"], "key_gain": 1.0, "value_gain": 1.0,
                              "start_percent": 0.0, "end_percent": 1.0, "blocks": "all",
                              "include_reference_rows": False}}
        g["9"]["inputs"]["model"] = ["73", 0]

    if freeze_song:
        if freeze_audio or freeze_windows or single_frame or split_at or stamp or ref or task == "i2v":
            raise SystemExit("freeze_song is a t2v chain and composes with no other latent-side knob")
        _sig = g["10"]["inputs"]["sigmas"]
        _model = g["9"]["inputs"]["model"]
        for nid in ("5", "6", "9", "10", "11", "12", "13", "26"):
            g.pop(nid, None)
        g["48"] = {"class_type": "LoadAudio", "inputs": {"audio": freeze_track}}
        if freeze_song_source and freeze_song_seconds is None:
            raise SystemExit("freeze_song_source needs freeze_song_seconds: the loader holds every frame "
                             "it loads, so the graph says how much of the video it takes")
        g["74"] = {"class_type": "MiniMaxH3AudioFreezeSong",
                   "inputs": {"model": _model, "clip": ["2", 0], "vae": vae_enc, "audio_vae": ["4", 0],
                              "audio": ["48", 0], "sampler": ["7", 0], "sigmas": _sig,
                              "prompt": prompt, "width": cv["width"], "height": cv["height"],
                              "window_frames": length, "context_frames": freeze_context,
                              # `extent` is a DynamicCombo (2026-09-13): dotted
                              # member in the API form, as `size_policy` is.
                              # `freeze_song_seconds=None` is the whole track.
                              **({"extent": "first_seconds", "extent.seconds": freeze_song_seconds}
                                 if freeze_song_seconds is not None else {"extent": "whole"}),
                              "seed": seed,
                              "audio_mask": freeze_mask, "level": "clip_guard",
                              "filename_prefix": out_prefix or "Video/h3_song", "crf": 19,
                              "timeline": freeze_song_timeline, "preview": False,
                              "save_metadata_png": True, "keep_windows": True}}
        # The node's report on a Preview as Text, so the plan a `preview` run
        # prints shows on the canvas in the editor.
        g["75"] = {"class_type": "PreviewAny", "inputs": {"source": ["74", 1]}}
        if freeze_song_refs:
            # The song node compiles its references itself, once per distinct
            # prompt, so only the conditioner differs from a reference graph:
            # the loaders and appends are theirs, same ids and same inputs.
            chain = None
            append_ids = iter(_REF_APPEND_NODES)
            for load_id, fname in _ref_image_slots(True, len(freeze_song_refs), freeze_song_refs):
                g[load_id] = {"class_type": "LoadImage", "inputs": {"image": fname}}
                append_id = next(append_ids)
                g[append_id] = {"class_type": "MiniMaxH3AppendRefImage",
                                "inputs": _append_image_inputs(load_id, chain, ref_upscale,
                                                               ref_qwen_short_edge,
                                                               size_policy=ref_size_policy,
                                                               ref_short_edge=ref_short_edge)}
                chain = [append_id, 0]
            g["74"]["inputs"]["references"] = chain
        if freeze_song_lists:
            # typed lists, chained in order into the song node's `lists`
            if len(freeze_song_lists) > len(_PROMPT_LIST_NODES):
                raise SystemExit(f"at most {len(_PROMPT_LIST_NODES)} prompt lists")
            chain = None
            for list_id, (name, values, order, shuffle) in zip(_PROMPT_LIST_NODES, freeze_song_lists):
                g[list_id] = {"class_type": "MiniMaxH3PromptList",
                              "inputs": {"name": name, "source": "typed", "source.values": values,
                                         "order": order, "shuffle": shuffle,
                                         **({"lists": chain} if chain is not None else {})}}
                chain = [list_id, 0]
            g["74"]["inputs"]["lists"] = chain
        if freeze_song_source:
            # The video is the track: its frames at 24 fps and AT THE CANVAS
            # (the loader holds them all, so not at the file's own size), its
            # audio in place of LoadAudio. Ids 100-105, used by nothing else.
            # Width AND height since 2026-10-07: given both, the loader crops to
            # the canvas's shape and scales in the one ffmpeg pass that sets the
            # rate, and `video_mask.fit_frames` then has nothing to do. With the
            # width alone (until then) a 16:9 file was scaled by the loader and
            # cropped and scaled again by the fit, bilinear: measured on one
            # clip, about a fifth of its fine detail (decisions.md, that date).
            # sglang decodes a reference video the same way, in one pass
            # (`reference_encoding.py`, `minimax_h3_decode_reference_video_frames`).
            # A canvas changed on the song node and not here brings the second
            # resize back; nothing breaks.
            # The cap is the count the song node's plan reads for this extent, no more:
            # until 2026-10-06 it was the extent plus a whole window, and the tracker
            # worked on every frame of that (`bench/results/2026-10-06_masked_render_time_breakdown.md`).
            g.pop("48")
            g["28"] = {"class_type": REF_VIDEO_LOADER,
                       "inputs": {"video": PLACEHOLDER_VIDEO, "force_rate": REF_VIDEO_FORCE_RATE,
                                  "custom_width": cv["width"], "custom_height": cv["height"],
                                  "frame_load_cap": _song_frames_read(freeze_song_seconds, length, freeze_context,
                                                                      freeze_song_timeline),
                                  "start_time": 0.0, "format": "AnimateDiff"}}
            g["74"]["inputs"]["audio"] = ["28", 2]
            g["100"] = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SEGMENTER}}
            # Subject, then what happens to them: two nodes on purpose (owner,
            # 2026-10-04), so a change to the margin or the composite never
            # runs the tracker again. Its `preview` and `report` outputs stay
            # unwired: a consumer would run it on every queue and defeat the
            # kept mask. Id 105; 101-103 were core's tracker chain until then.
            g["105"] = {"class_type": "MiniMaxH3SubjectTrack",
                        "inputs": {"frames": ["28", 0], "segmenter": ["100", 0], "segmenter_clip": ["100", 1],
                                   **SUBJECT_TRACK}}
            g["104"] = {"class_type": "MiniMaxH3MaskedSource",
                        # the segmenter is wired whether or not `replace` reads it, so
                        # changing that one choice needs no rewiring
                        # `shot_table` is the tracker's fourth output: lazy with the mask and
                        # kept with it, so it does not run the tracker on a hit either, and the
                        # song node writes it beside the video (`shot_table.py`, 2026-10-05).
                        "inputs": {"frames": ["28", 0], "mask": ["105", 0], **(masked_source or MASKED_SOURCE),
                                   "segmenter": ["100", 0], "segmenter_clip": ["100", 1],
                                   "shot_table": ["105", 3]}}
            g["74"]["inputs"]["source"] = ["104", 0]
            # the render stacked over what was regenerated, beside the render (2026-10-06, at the
            # owner's ask). Written only here: the input does nothing without a source.
            g["74"]["inputs"]["save_mask_review"] = True
            if masked_parts:
                # ids 107 and 108. The part node runs on the tracker's mask and
                # only when the Masked Source asks for `parts`, which it does
                # not when a kept mask matches.
                if g["104"]["inputs"]["replace"] != "the wired parts":
                    raise SystemExit("masked_parts needs a masked_source whose replace is `the wired parts`")
                g["107"] = {"class_type": "MiniMaxH3Sapiens2Loader", "inputs": dict(SAPIENS2)}
                g["108"] = {"class_type": "MiniMaxH3SubjectParts",
                            "inputs": {"sapiens2": ["107", 0], "frames": ["28", 0], "subject_mask": ["105", 0],
                                       **(SUBJECT_PARTS if masked_parts is True else masked_parts)}}
                g["104"]["inputs"]["parts"] = ["108", 0]
            if masked_review:
                # ids 109 and 110, in a review graph only: a consumer of the
                # tracker's tiles runs the tracker on every queue.
                g["74"]["inputs"]["preview"] = True
                g["109"] = {"class_type": "MiniMaxH3SaveShotTable",
                            "inputs": {"shot_table": ["105", 3], "preview": ["105", 1],
                                       "filename_prefix": (out_prefix or "Video/h3_song") + "_shots"}}
                g["110"] = {"class_type": "PreviewImage", "inputs": {"images": ["104", 2]}}
            if masked_prompt is not None:
                # The prompt is written by the node from what the Masked Source
                # does, and shown on it; id 106.
                g["106"] = {"class_type": MASKED_PROMPT_NODE,
                            "inputs": {**masked_prompt, "source": ["104", 0]}}
                g["74"]["inputs"]["prompt"] = ["106", 0]
                written = _prompts.carriers(g)
                written = [c.text for c in written if c.node_id == "74"]
                if written != [prompt]:
                    raise SystemExit("masked_prompt: the Masked Prompt node would not write this graph's bank "
                                     "text; rebuild the bank copy with bench/check_masked_prompt.py --write")
        elif masked_prompt is not None:
            raise SystemExit("masked_prompt needs freeze_song_source")
    elif freeze_song_refs or freeze_song_lists or freeze_song_source:
        raise SystemExit("freeze_song_refs, freeze_song_lists, and freeze_song_source need freeze_song")

    if audio_refine:
        # ComfyUI-H3-AudioRefine's design (coderef/ComfyUI-H3-AudioRefine,
        # MIT): pass 1 runs the distill, pass 2 runs a few undistilled steps on
        # the audio only. The refine model starts at the UNETLoader, BEFORE
        # the LoRA, and gets its own copy of the base chain -- base shift,
        # the dense backend node if the graph has one, and Sol at the base
        # recipe -- so every sampling path carries the attention the graph
        # declares. Node ids 80-87.
        if lora is None or freeze_audio or freeze_windows or freeze_song or split_at or single_frame:
            raise SystemExit("audio_refine needs a distill LoRA and composes with none of "
                             "freeze_audio, freeze_windows, freeze_song, split_at, single_frame")
        rsrc = ["1", 0]
        g["80"] = {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": rsrc, **SIGMA_SHIFT}}
        rsrc = ["80", 0]
        if "58" in g:
            g["81"] = {"class_type": "ModelAttentionBackend",
                       "inputs": {"model": rsrc, "attention": g["58"]["inputs"]["attention"]}}
            rsrc = ["81", 0]
        if sol is not None:
            g["82"] = {"class_type": SOL_NODE,
                       "inputs": {"model": rsrc,
                                  **sol_api_inputs(sol_for_graph(SAMPLING["steps"]))}}
            rsrc = ["82", 0]
        g["83"] = {"class_type": "MiniMaxH3AudioRefineMask",
                   "inputs": {"latent": ["10", 0],
                              "video_mask": AUDIO_REFINE["video_mask"],
                              "audio_mask": AUDIO_REFINE["audio_mask"]}}
        g["84"] = {"class_type": "BasicScheduler",
                   "inputs": {"model": rsrc, "scheduler": AUDIO_REFINE["scheduler"],
                              "steps": AUDIO_REFINE["steps"], "denoise": AUDIO_REFINE["denoise"]}}
        g["85"] = {"class_type": "KSamplerSelect",
                   "inputs": {"sampler_name": AUDIO_REFINE["sampler"]}}
        g["86"] = {"class_type": "BasicGuider",
                   "inputs": {"model": rsrc, "conditioning": ["26", 0]}}
        g["87"] = {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["6", 0], "guider": ["86", 0], "sampler": ["85", 0],
                              "sigmas": ["84", 0], "latent_image": ["83", 0]}}
        g["11"]["inputs"]["samples"] = ["87", 0]
        g["12"]["inputs"]["samples"] = ["87", 0]

    if dual_channel_cover:
        # 1-pass dual-channel audio unfreeze (`dual_channel_cover.py`): Stage 1
        # freezes one audio channel on the guide track up to `unfreeze_step`
        # while synthesizing video and the open channel against <Picture 1..N>,
        # <Audio 1>, and <d> lyrics; Stage 2 splices Stage-1 open-channel x0
        # + selective noise onto the previously frozen channel and finishes in
        # full stereo. Free integer node ids 76-79, 88-89.
        if single_frame or split_at or stamp or freeze_audio or freeze_windows or freeze_song or audio_refine:
            raise SystemExit(
                "dual_channel_cover composes with none of single_frame, split_at, stamp, "
                "freeze_audio, freeze_windows, freeze_song, audio_refine"
            )
        dc_cfg = dict(DUAL_CHANNEL_COVER_DEFAULTS)
        if isinstance(dual_channel_cover, dict):
            dc_cfg.update(dual_channel_cover)
        unfreeze_step = int(dc_cfg["unfreeze_step"])
        g["76"] = {"class_type": "LoadAudio", "inputs": {"audio": str(dc_cfg.get("audio", PLACEHOLDER_AUDIO))}}
        g["77"] = {
            "class_type": "MiniMaxH3FreezeAudioChannel",
            "inputs": {
                "latent": ["26", 1],
                "audio_vae": ["4", 0],
                "audio": ["76", 0],
                "start_seconds": float(dc_cfg.get("start_seconds", 0.0)),
                "frozen_channel": str(dc_cfg.get("frozen_channel", "left")),
                "gain_db": float(dc_cfg.get("gain_db", -10.0)),
                "mono_mix": bool(dc_cfg.get("mono_mix", True)),
                "level": str(dc_cfg.get("level", "clip_guard")),
            },
        }
        g["78"] = {"class_type": "SplitSigmas", "inputs": {"sigmas": ["8", 0], "step": unfreeze_step}}
        g["10"]["inputs"]["sigmas"] = ["78", 0]
        g["10"]["inputs"]["latent_image"] = ["77", 0]
        g["79"] = {
            "class_type": "MiniMaxH3UnfreezeAudioChannel",
            "inputs": {
                "samples": ["10", 0],
                "denoised": ["10", 1],
                "noise_seed": int(dc_cfg.get("unfreeze_seed", seed + 1009)),
                "channel": "from_mask",
            },
        }
        g["88"] = {"class_type": "BasicGuider", "inputs": {"model": g["9"]["inputs"]["model"], "conditioning": ["26", 0]}}
        g["89"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["79", 1],
                "guider": ["88", 0],
                "sampler": ["7", 0],
                "sigmas": ["78", 1],
                "latent_image": ["79", 0],
            },
        }
        g["11"]["inputs"]["samples"] = ["89", 0]
        g["12"] = {
            "class_type": "MiniMaxH3DecodeAudio",
            "inputs": {"audio_vae": ["4", 0], "samples": ["89", 0], "level": "clip_guard"},
        }

    if three_ref_cover:
        # 2-pass 3-audio-ref full-stereo cover (`audio_ref_router.py`,
        # `audio_refine.py`, `audio_freeze.py`, `h3_audio_vae.py`):
        # - Pass 1 (nodes 200-203 -> sampler 10 -> VAEDecode 11): freezes the
        #   isolated source vocal stem with <Picture 1..2> + verbatim <d> lyrics
        #   to generate lip-synced video kinematics.
        # - Pass 2 (node 5 <Picture 1..2> + <Audio 1..3> -> AudioRefineMask 209
        #   + AudioRefRouter 210 -> sampler 213 -> MiniMaxH3DecodeAudio 12):
        #   freezes Pass-1 video (`video_mask=0, audio_mask=1`) and denoises
        #   stereo audio from scratch (`denoise=1.0`), dropping ONLY <Audio 2>
        #   at 40% while keeping <Audio 1> (vocal timbre) and <Audio 3>
        #   (instrumental backing bed) intact with exact 3D MM-RoPE through
        #   the final step. Free integer node ids 200-213.
        if (single_frame or split_at or stamp or freeze_audio or freeze_windows
                or freeze_song or audio_refine or dual_channel_cover):
            raise SystemExit(
                "three_ref_cover composes with none of single_frame, split_at, stamp, "
                "freeze_audio, freeze_windows, freeze_song, audio_refine, dual_channel_cover"
            )
        if not (ref and ref_audio and pic_chain is not None):
            raise SystemExit("three_ref_cover requires ref=True, ref_audio=True, and reference image(s)")
        tr_cfg = dict(THREE_REF_COVER_DEFAULTS)
        if isinstance(three_ref_cover, dict):
            tr_cfg.update(three_ref_cover)
        pass1_prompt = str(tr_cfg.get("pass1_prompt") or THREE_REF_COVER_PASS1_PROMPT)
        # Pass 1: visual references only (<Picture 1..2>) + frozen source vocal stem
        p1_cond_inputs = dict(g["5"]["inputs"])
        p1_cond_inputs["references"] = pic_chain
        p1_cond_inputs["prompt"] = pass1_prompt
        g["200"] = {"class_type": "MiniMaxH3ReferenceConditioning", "inputs": p1_cond_inputs}
        g["201"] = {"class_type": "MiniMaxH3Preflight",
                    "inputs": {"conditioning": ["200", 0], "samples": ["200", 1]}}
        g["202"] = {"class_type": "LoadAudio",
                    "inputs": {"audio": str(tr_cfg.get("freeze_audio", PLACEHOLDER_AUDIO))}}
        g["203"] = {
            "class_type": "MiniMaxH3FreezeAudio",
            "inputs": {
                "latent": ["201", 1],
                "audio_vae": ["4", 0],
                "audio": ["202", 0],
                "start_seconds": float(tr_cfg.get("freeze_start_s", 0.0)),
                "audio_mask": 0.0,
                "level": "clip_guard",
            },
        }
        g["9"]["inputs"]["conditioning"] = ["201", 0]
        g["10"]["inputs"]["latent_image"] = ["203", 0]
        # Pass 2: freeze Pass-1 video, reopen stereo audio, route 3 audio refs
        g["209"] = {
            "class_type": "MiniMaxH3AudioRefineMask",
            "inputs": {
                "latent": ["10", 0],
                "video_mask": 0.0,
                "audio_mask": 1.0,
            },
        }
        g["210"] = {
            "class_type": "MiniMaxH3AudioRefRouter",
            "inputs": {
                "model": g["9"]["inputs"]["model"],
                "melody_source": "ref_audio_2",
                "split_block": int(tr_cfg["split_block"]),
                "melody_gain_early": float(tr_cfg["melody_gain_early"]),
                "melody_gain_late": float(tr_cfg["melody_gain_late"]),
                "timbre_gain_early": float(tr_cfg["timbre_gain_early"]),
                "timbre_gain_late": float(tr_cfg["timbre_gain_late"]),
                "melody_end_percent": float(tr_cfg["melody_end_percent"]),
                "melody_clean_level": float(tr_cfg["melody_clean_level"]),
                "start_percent": float(tr_cfg["start_percent"]),
                "end_percent": float(tr_cfg["end_percent"]),
            },
        }
        g["211"] = {
            "class_type": "BasicScheduler",
            "inputs": {
                "model": ["210", 0],
                "scheduler": g["8"]["inputs"]["scheduler"],
                "steps": g["8"]["inputs"]["steps"],
                "denoise": 1.0,
            },
        }
        g["212"] = {
            "class_type": "BasicGuider",
            "inputs": {
                "model": ["210", 0],
                "conditioning": ["26", 0],
            },
        }
        g["213"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["6", 0],
                "guider": ["212", 0],
                "sampler": ["7", 0],
                "sigmas": ["211", 0],
                "latent_image": ["209", 0],
            },
        }
        # Node 11 (VAEDecode) already reads Pass-1 ["10", 0]; Node 12 decodes Pass-2 ["213", 0].
        g["12"] = {
            "class_type": "MiniMaxH3DecodeAudio",
            "inputs": {"audio_vae": ["4", 0], "samples": ["213", 0], "level": "clip_guard"},
        }

    def _save_av(src, tag, ids):
        split, vid, aud = ids
        prefix = g["13"]["inputs"]["filename_prefix"].removeprefix("Video/")
        g[split] = {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": src}}
        g[vid] = {"class_type": "SaveLatent",
                  "inputs": {"samples": [split, 0], "filename_prefix": f"latents/{prefix}{tag}_video"}}
        g[aud] = {"class_type": "SaveLatent",
                  "inputs": {"samples": [split, 1], "filename_prefix": f"latents/{prefix}{tag}_audio"}}

    if probe_step_x0:
        src = g["9"]["inputs"]["model"]
        prefix = g["13"]["inputs"]["filename_prefix"].removeprefix("Video/")
        g["113"] = {"class_type": "MiniMaxH3StepX0Observer",
                    "inputs": {"model": src, "filename_prefix": f"latents/{prefix}_x0",
                               "save_audio": False}}
        g["9"]["inputs"]["model"] = ["113", 0]
        if "8" in g and g["8"]["inputs"].get("model") == src:
            g["8"]["inputs"]["model"] = ["113", 0]

    if probe_core_sparse_capture:
        src = g["9"]["inputs"]["model"]
        if g.get(src[0], {}).get("class_type") != "BlockSparseAttention":
            raise SystemExit("probe_core_sparse_capture wraps core's BlockSparseAttention; "
                             f"the guider's model comes from {g.get(src[0], {}).get('class_type')}")
        g["114"] = {"class_type": "MiniMaxH3CoreSparseCapture", "inputs": {"model": src}}
        g["9"]["inputs"]["model"] = ["114", 0]
        if "8" in g and g["8"]["inputs"].get("model") == src:
            g["8"]["inputs"]["model"] = ["114", 0]

    if probe_frozen_rows:
        if not audio_refine:
            raise SystemExit("probe_frozen_rows needs audio_refine: it observes the refine pass")
        g["106"] = {"class_type": "MiniMaxH3DenoiseMaskProbe",
                    "inputs": {"model": g["86"]["inputs"]["model"]}}
        g["86"]["inputs"]["model"] = ["106", 0]
        # The scheduler reads the same model as the guider, which the refine
        # validator requires; the probe only observes, so the sigmas are unchanged.
        g["84"]["inputs"]["model"] = ["106", 0]
        _save_av(["10", 0], "_pass1", ("107", "108", "109"))
        _save_av(["87", 1], "_refine_denoised", ("110", "111", "112"))

    if draft_decode:
        # Last, so it saves whatever latent the decoders read after every
        # other option has rewired them (the refine pass moves them to 87).
        # SaveLatent writes `samples` as one tensor and H3's latent is a
        # nested video/audio pair, so core's AV splitter goes first. The
        # prefixes share the clip's, so a draft's latents sort beside it.
        if single_frame or "12" not in g:
            raise SystemExit("draft_decode needs a clip with both decoders (nodes 11 and 12)")
        g["100"] = {"class_type": "VAELoader", "inputs": {"vae_name": DRAFT_VAE}}
        g["11"]["inputs"]["vae"] = ["100", 0]
    if draft_decode or save_latents:
        if single_frame or "12" not in g:
            raise SystemExit("save_latents needs a clip with both decoders (nodes 11 and 12)")
        _save_av(g["11"]["inputs"]["samples"], "", ("101", "102", "103"))

    if single_frame and not any(v == ["4", 0] for n in g.values() for v in n["inputs"].values()):
        # On a text-to-image still the audio decoder was the audio VAE loader's
        # only reader, so the loader goes with it rather than sit unconsumed.
        # Checked here, once every node that could read it has been built.
        del g["4"]

    if spatial_director is not None and spatial_director is not False:
        if single_frame or "27" not in g:
            raise SystemExit("spatial_director requires a non-single-frame graph with MiniMaxH3Resolution ('27')")
        sd_allowed = ("mode", "feather", "invert_mask", "events_json")
        sd_cfg = {k: SPATIAL_DIRECTOR_DEFAULTS[k] for k in sd_allowed}
        if isinstance(spatial_director, dict):
            bad_sd = sorted(set(spatial_director) - set(sd_allowed))
            if bad_sd:
                raise SystemExit(f"spatial_director dict has unknown keys {bad_sd}; expected {sorted(sd_allowed)}")
            sd_cfg.update(spatial_director)
        elif spatial_director is not True:
            raise SystemExit(f"spatial_director must be bool or dict; got {spatial_director!r}")
        g["160"] = {
            "class_type": SPATIAL_DIRECTOR_NODE,
            "inputs": {
                "mode": str(sd_cfg["mode"]),
                "width": ["27", 0],
                "height": ["27", 1],
                "length": ["27", 2],
                "feather": float(sd_cfg["feather"]),
                "invert_mask": bool(sd_cfg["invert_mask"]),
                "events_json": str(sd_cfg["events_json"]),
            },
        }
    elif director_hud is not None and director_hud is not False:
        raise SystemExit("director_hud requires spatial_director=True or dict")

    if director_hud is not None and director_hud is not False:
        hud_cfg = dict(DIRECTOR_HUD_DEFAULTS)
        if isinstance(director_hud, dict):
            bad_hud = sorted(set(director_hud) - set(hud_cfg))
            if bad_hud:
                raise SystemExit(f"director_hud dict has unknown keys {bad_hud}; expected {sorted(hud_cfg)}")
            hud_cfg.update(director_hud)
        elif director_hud is not True:
            raise SystemExit(f"director_hud must be bool or dict; got {director_hud!r}")
        if single_frame or "13" not in g or "160" not in g:
            raise SystemExit("director_hud requires non-single-frame video output ('13') and spatial_director ('160')")
        clean_images = list(g["13"]["inputs"]["images"])
        vhs_inputs = dict(g["13"]["inputs"])
        g["161"] = {
            "class_type": DIRECTOR_HUD_NODE,
            "inputs": {
                "images": clean_images,
                "director_plan": ["160", 3],
                "hud_layout": str(hud_cfg["hud_layout"]),
                "title": str(hud_cfg["title"]),
                "subtitle": str(hud_cfg["subtitle"]),
                "ring_opacity": float(hud_cfg["ring_opacity"]),
            },
        }
        g["13"]["inputs"]["images"] = ["161", 0]
        g["162"] = {
            "class_type": g["13"]["class_type"],
            "inputs": dict(
                vhs_inputs,
                images=clean_images,
                filename_prefix=f"{vhs_inputs['filename_prefix']}_clean",
            ),
        }

    if ab_baseline_control_vector is not None:
        if director_hud is not None or spatial_director is not None or single_frame or "13" not in g:
            raise SystemExit(
                "ab_baseline_control_vector requires a standard video graph ('13') without spatial_director/director_hud"
            )
        ab_cfg = dict(ab_baseline_control_vector)
        base_steer_in: dict[str, Any] = dict(
            STEER_DEFAULTS,
            model=list(pre_cv_model_src),
            vector=str(ab_cfg["vector"]),
            strength=float(ab_cfg.get("strength", 1.55)),
            mode=str(ab_cfg.get("mode", "add_norm_matched")),
            target=str(ab_cfg.get("target", "scene_only")),
        )
        g["170"] = {"class_type": STEER_NODE, "inputs": base_steer_in}
        g["171"] = {
            "class_type": "BasicGuider",
            "inputs": {"model": ["170", 0], "conditioning": list(g["9"]["inputs"]["conditioning"])},
        }
        g["172"] = {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": list(g["10"]["inputs"]["noise"]),
                "guider": ["171", 0],
                "sampler": list(g["10"]["inputs"]["sampler"]),
                "sigmas": list(g["10"]["inputs"]["sigmas"]),
                "latent_image": list(g["10"]["inputs"]["latent_image"]),
            },
        }
        g["173"] = {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["172", 0], "vae": list(g["11"]["inputs"]["vae"])},
        }
        g["161"] = {
            "class_type": DIRECTOR_HUD_NODE,
            "inputs": {
                "images": list(g["13"]["inputs"]["images"]),
                "director_plan": "",
                "hud_layout": "split_ab_card",
                "title": str(ab_cfg.get("title", "SAME-SEED A/B · 1D vs POLE-A ERASURE")),
                "subtitle": str(
                    ab_cfg.get(
                        "subtitle",
                        "Left: 1D add_norm_matched | Right: add_norm_matched_erasure (shared noise & sigmas)",
                    )
                ),
                "ring_opacity": float(DIRECTOR_HUD_DEFAULTS["ring_opacity"]),
                "baseline_images": ["173", 0],
            },
        }
        g["13"]["inputs"]["images"] = ["161", 0]

    if split_references:
        _split_h3_video_references(g)

    if prompt_expander is not None:
        if edit_guidance is not None:
            raise SystemExit("prompt_expander and edit_guidance are mutually exclusive")
        _wire_prompt_expander(g, prompt, prompt_expander)

    if edit_guidance is not None:
        _wire_edit_guidance(g, prompt, edit_guidance)

    # A one-frame edit takes the edited picture's shape (owner, 2026-11-14): Resolution's "same as the
    # picture" picks the trained resolution nearest it, the picture being the guide (slot 16) or the first
    # reference image. Video graphs keep the resolution they ask for.
    if single_frame and "27" in g:
        picture = None
        if guide_image:
            picture = ["16", 0]
        else:
            firsts = [n for n in g.values()
                      if n["class_type"] == "MiniMaxH3AppendRefImage" and "references" not in n["inputs"]]
            if firsts:
                picture = firsts[0]["inputs"]["image"]
        if picture is not None:
            g["27"]["inputs"] = {"shape": RESOLUTION_SAME_AS_PICTURE,
                                 "length": g["27"]["inputs"]["length"], "picture": picture}

    return g


def _edit_guidance_text(name: str) -> str:
    """The edit lines of one shipped edit-guidance graph: data in `prompt_bank/edit_guidance/`."""
    return (Path(__file__).resolve().parent.parent / "prompt_bank" / "edit_guidance" / f"{name}.txt").read_text(
        encoding="utf-8").strip()


def _split_h3_image_references(g: dict) -> None:
    """Node 5, core's `MiniMaxH3ImageConditioning` with pictures, becomes this pack's two nodes.

    Node 132 (`MiniMaxH3EncodeImageReferences`) takes node 5's encoder, VAE, canvas and pictures
    (core's `0`-based `images.image_0..N-1` renumbered onto the node's `1`-based names) with
    `H3_IMAGE_REFERENCES` written out, and gives the empty latent; node 5
    (`MiniMaxH3PromptOnImageReferences`) puts the prompt on top and reads the seed from the
    graph's `RandomNoise`, so a reference's latent follows the render's seed. Consumers of
    `[5, 1]` read `[132, 1]`.
    """
    cond = g["5"]
    img_keys = sorted((k for k in cond["inputs"] if k.startswith("images.")),
                      key=lambda k: int(k.rsplit("_", 1)[-1]))
    if cond["class_type"] != "MiniMaxH3ImageConditioning" or not img_keys:
        raise SystemExit("_split_h3_image_references needs MiniMaxH3ImageConditioning with pictures at node 5")
    noise = [nid for nid, node in g.items() if node["class_type"] == "RandomNoise"]
    if len(noise) != 1:
        raise SystemExit(f"_split_h3_image_references reads the seed from one RandomNoise; this graph has {len(noise)}")
    enc_inputs: dict[str, Any] = {
        k: v for k, v in cond["inputs"].items()
        if k != "prompt" and not k.startswith("images.")
    }
    enc_inputs["canvas"] = "explicit"
    enc_inputs.update(H3_IMAGE_REFERENCES)
    for idx, k in enumerate(img_keys, start=1):
        enc_inputs[f"images.image_{idx}"] = cond["inputs"][k]
    g["132"] = {"class_type": "MiniMaxH3EncodeImageReferences", "inputs": enc_inputs}
    g["5"] = {"class_type": "MiniMaxH3PromptOnImageReferences",
              "inputs": {"encoded_references": ["132", 0], "prompt": cond["inputs"]["prompt"],
                         "noise": [noise[0], 0]}}
    for node in g.values():
        for key, val in node["inputs"].items():
            if val == ["5", 1]:
                node["inputs"][key] = ["132", 1]


def _split_h3_video_references(g: dict) -> None:
    """Node 5 (`MiniMaxH3ReferenceConditioning`) becomes `132=MiniMaxH3EncodeReferences` + `5=MiniMaxH3PromptOnReferences`."""
    cond = g["5"]
    if cond["class_type"] == "MiniMaxH3PromptOnReferences":
        return
    if cond["class_type"] != "MiniMaxH3ReferenceConditioning":
        raise SystemExit(
            f"_split_h3_video_references needs MiniMaxH3ReferenceConditioning at node 5, got {cond['class_type']!r}"
        )
    shared_refs = cond["inputs"].get("references")
    g["132"] = {
        "class_type": "MiniMaxH3EncodeReferences",
        "inputs": {k: v for k, v in cond["inputs"].items() if k != "prompt"},
    }
    g["5"] = {
        "class_type": "MiniMaxH3PromptOnReferences",
        "inputs": {"encoded_references": ["132", 0], "prompt": cond["inputs"]["prompt"]},
    }
    for sec_id in ("146", "147", "148"):
        sec = g.get(sec_id)
        if (
            isinstance(sec, dict)
            and sec.get("class_type") == "MiniMaxH3ReferenceConditioning"
            and sec.get("inputs", {}).get("references") == shared_refs
        ):
            g[sec_id] = {
                "class_type": "MiniMaxH3PromptOnReferences",
                "inputs": {"encoded_references": ["132", 0], "prompt": sec["inputs"]["prompt"]},
            }
    for node in g.values():
        for key, val in node["inputs"].items():
            if val == ["5", 1]:
                node["inputs"][key] = ["132", 1]


def _wire_kj_preview_override(g: dict[str, Any], *, single_frame: bool) -> None:
    """Attach KJNodes `ModelPreviewOverrideKJ` (`165`) + `GetPreviewOverrideFramesKJ` (`166`) +
    `PreviewImage` (`167`) onto interactive preview workflows, leaving `vae`/`audio_vae` unwired."""
    guider = g.get("9")
    sampler = g.get("10")
    if not isinstance(guider, dict) or not isinstance(sampler, dict):
        raise SystemExit("preview override wiring requires guider '9' and sampler '10'")
    model_src = guider["inputs"]["model"]
    tiny_vae = "taeh3_image.safetensors" if single_frame else "taeh3.safetensors"
    preview_frames = 1 if single_frame else 8
    g["165"] = {
        "class_type": "ModelPreviewOverrideKJ",
        "inputs": {
            "model": model_src,
            "tiny_vae": tiny_vae,
            "max_resolution": 672,
            "jpeg_quality": 80,
            "suppress_default_preview": True,
            "preview_frames": preview_frames,
            "preview_fps": 12,
        },
    }
    guider["inputs"]["model"] = ["165", 0]
    g["166"] = {
        "class_type": "GetPreviewOverrideFramesKJ",
        "inputs": {
            "model": ["165", 0],
            "after_sample": ["10", 0],
        },
    }
    g["167"] = {
        "class_type": "PreviewImage",
        "inputs": {
            "images": ["166", 0],
        },
    }


def _collect_auto_edit_ref_images(g: dict, cond: dict) -> list[list]:
    """Collect up to 4 upstream IMAGE links attached to a reference conditioning node."""
    links: list[list] = []
    cur = None
    if cond["class_type"] == "MiniMaxH3ReferenceConditioning":
        cur = cond["inputs"].get("references")
    elif cond["class_type"] == "MiniMaxH3PromptOnReferences":
        enc_ref = cond["inputs"].get("encoded_references")
        if isinstance(enc_ref, list) and len(enc_ref) >= 1 and str(enc_ref[0]) in g:
            cur = (g[str(enc_ref[0])].get("inputs") or {}).get("references")
    if cur is not None:
        seen: set[str] = set()
        while isinstance(cur, list) and len(cur) >= 1:
            nid = str(cur[0])
            if nid in seen or nid not in g:
                break
            seen.add(nid)
            node = g[nid]
            if node.get("class_type") == "MiniMaxH3AppendRefImage":
                img_link = node.get("inputs", {}).get("image")
                if isinstance(img_link, list):
                    links.append(list(img_link))
            cur = node.get("inputs", {}).get("references")
        links.reverse()
    elif cond["class_type"] == "MiniMaxH3PromptOnImageReferences":
        enc_ref = cond["inputs"].get("encoded_references")
        if isinstance(enc_ref, list) and len(enc_ref) >= 1 and str(enc_ref[0]) in g:
            enc_ins = g[str(enc_ref[0])].get("inputs", {})
            for idx in range(1, 5):
                val = enc_ins.get(f"images.image_{idx}")
                if isinstance(val, list):
                    links.append(list(val))
    return links[:4]


def _wire_prompt_expander(g: dict, prompt: str, spec: dict) -> None:
    """Wire `MiniMaxH3PromptExpander` (node 14) ahead of conditioning on a standard 1x `BasicGuider` graph."""
    if not isinstance(spec, dict):
        raise SystemExit(f"prompt_expander must be a dict, got {spec!r}")
    allowed = {
        "prompt",
        "concept",
        "mode",
        "length",
        "enabled",
        "base_url",
        "model",
        "thinking",
        "reasoning_effort",
        "seed",
        "preset",
        "sampler_mode",
        "temperature",
        "max_tokens",
        "custom_system_prompt",
    }
    bad = sorted(set(spec) - allowed)
    if bad:
        raise SystemExit(f"unknown prompt_expander keys {bad}")
    cond = g["5"]
    exp_inputs: dict[str, Any] = {
        "prompt": str(spec.get("prompt", prompt)),
        "concept": str(spec.get("concept", "none")),
        "mode": str(spec.get("mode", "auto")),
        "length": spec["length"] if "length" in spec else cond["inputs"].get("length", LENGTH),
        "enabled": bool(spec.get("enabled", True)),
        "base_url": str(spec.get("base_url", "")),
        "model": str(spec.get("model", "")),
        "thinking": str(spec.get("thinking", "on")),
        "reasoning_effort": str(spec.get("reasoning_effort", "medium")),
        "seed": int(spec.get("seed", 0)),
    }
    for opt_k in (
        "preset",
        "sampler_mode",
        "temperature",
        "max_tokens",
        "custom_system_prompt",
    ):
        if opt_k in spec:
            exp_inputs[opt_k] = spec[opt_k]
    if cond["class_type"] == "MiniMaxH3ReferenceConditioning":
        if "references" in cond["inputs"]:
            exp_inputs["references"] = cond["inputs"]["references"]
        # Split into MiniMaxH3EncodeReferences (132) + MiniMaxH3PromptOnReferences (5) so
        # Qwen3-VL vision/KV prefixes and VAE reference latents stay cached across prompt tweaks.
        _split_h3_video_references(g)
        g["5"]["inputs"]["prompt"] = ["14", 0]
    elif cond["class_type"] == "MiniMaxH3PromptOnReferences":
        enc_ref = cond["inputs"].get("encoded_references")
        if isinstance(enc_ref, list) and len(enc_ref) >= 1 and str(enc_ref[0]) in g:
            enc_ins = g[str(enc_ref[0])].get("inputs", {})
            if "references" in enc_ins:
                exp_inputs["references"] = enc_ins["references"]
        cond["inputs"]["prompt"] = ["14", 0]
    elif cond["class_type"] == "MiniMaxH3Conditioning":
        if "first_frame" in cond["inputs"]:
            exp_inputs["first_frame"] = cond["inputs"]["first_frame"]
        if "last_frame" in cond["inputs"]:
            exp_inputs["last_frame"] = cond["inputs"]["last_frame"]
        # When no MiniMaxH3Resolution node feeds `length` (e.g. fl2v `canvas="from_keyframe"`),
        # share one `PrimitiveInt` (134) between conditioning and expander so Part One S.SS never drifts.
        if isinstance(cond["inputs"].get("length"), int) and "length" not in spec:
            g["134"] = {"class_type": "PrimitiveInt", "inputs": {"value": int(cond["inputs"]["length"])}}
            cond["inputs"]["length"] = ["134", 0]
            exp_inputs["length"] = ["134", 0]
        cond["inputs"]["prompt"] = ["14", 0]
    else:
        cond["inputs"]["prompt"] = ["14", 0]
    g["14"] = {"class_type": "MiniMaxH3PromptExpander", "inputs": exp_inputs}
    # Surface the expanded prompt on the canvas via core's `PreviewAny` (75) so it can be read/copied.
    g["75"] = {"class_type": "PreviewAny", "inputs": {"source": ["14", 0]}}
    if "135" in g and g["135"]["class_type"] == RELEASE_REFERENCES_NODE:
        g["135"]["inputs"]["video_end_percent"] = ["14", 1]
        g["135"]["inputs"]["end_percent"] = ["14", 4]


def _wire_self_mask_router(
    g: dict,
    model_src: list[Any],
    base_prompt_text: str,
    spec: dict,
) -> list[Any]:
    """Attach `MiniMaxH3SelfMaskRouter` (node 149) and optional cloned `region_conditioning` (node 148)."""
    smr_in: dict[str, Any] = {
        "model": model_src,
        "mask_source": str(spec.get("mask_source", "text_phrase")),
        "target_phrase": str(spec.get("target_phrase", "")),
        "threshold_z": float(spec.get("threshold_z", 1.35)),
        "softness": float(spec.get("softness", 0.25)),
        "dilation_passes": int(spec.get("dilation_passes", 0)),
        "isolation": str(spec.get("isolation", "early_0_24_shield")),
        "audio_zone": str(spec.get("audio_zone", "base")),
        "invert": bool(spec.get("invert", False)),
        "start_percent": float(spec.get("start_percent", 0.0)),
        "end_percent": float(spec.get("end_percent", 1.0)),
        "replay_step0": bool(spec.get("replay_step0", False)),
        "step0_critic": bool(spec.get("step0_critic", False)),
        "contrast_phrase": str(spec.get("contrast_phrase", "")),
        "head_preset": str(spec.get("head_preset", "auto")),
    }
    if "region_prompt" in spec and spec["region_prompt"] is not None:
        if bool(spec.get("same_prompt", False)):
            smr_in["region_conditioning"] = ["5", 0]
        else:
            r_in = dict(g["5"]["inputs"], prompt=spec["region_prompt"])
            g["148"] = {"class_type": g["5"]["class_type"], "inputs": r_in}
            smr_in["region_conditioning"] = ["148", 0]
    if smr_in["mask_source"] == "text_phrase":
        smr_in["clip"] = ["2", 0]
        p5 = g["5"]["inputs"].get("prompt")
        if isinstance(p5, list):
            smr_in["base_prompt"] = p5
        elif base_prompt_text:
            g["133"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": str(base_prompt_text)}}
            g["5"]["inputs"]["prompt"] = ["133", 0]
            smr_in["base_prompt"] = ["133", 0]
    g["149"] = {"class_type": SELF_MASK_ROUTER_NODE, "inputs": smr_in}
    return ["149", 0]


def _wire_edit_guidance(g: dict, prompt: str, spec: dict) -> None:
    """Turn a one-prompt graph into an edit-guidance graph, in place.

    The prompt is written once, on a text node (133, core's `PrimitiveStringMultiline`). Node 5, still the
    carrier of the prompt as written, reads it from there, and so does the edit node (130), which makes the
    edited prompt; node 131 encodes that exactly as node 5 is encoded; node 9 becomes the edit guider.
    Preflight (26) goes on reading the original. The walkers follow a prompt linked from a text node
    (`workflows/prompts.py::_follow`), as they do for core's own reference workflow.

    With `MiniMaxH3ReferenceConditioning` at node 5 the references are encoded once: node 132 takes node
    5's encoder, VAEs, reference chain, canvas and policies, node 5 and node 131 each put a prompt on top,
    and the empty latent comes from node 132. A MiniMax-H3-Image edit (`h3_image_edit`) arrives already split
    that way by `_split_h3_image_references`: node 132 is `MiniMaxH3EncodeImageReferences`, node 5 is
    `MiniMaxH3PromptOnImageReferences`, and node 131 is node 5 again with the edited prompt, on the same
    pictures and the same seed. When `MiniMaxH3ImageConditioning` has no pictures (`h3_image_t2i`), node 5 is
    duplicated onto node 131 with the edited prompt.
    """
    unknown = sorted(
        set(spec)
        - {
            "edits",
            "auto_edit",
            "scale",
            "first_step",
            "last_step",
            "streams",
            "audio_scale",
            "keyframe_differential",
            "spatial_mask",
            "same_prompt",
        }
    )
    kf_diff = bool(spec.get("keyframe_differential", False))
    same_prompt = bool(spec.get("same_prompt", False))
    has_auto_edit = "auto_edit" in spec
    n_modes = int(kf_diff) + int(same_prompt) + int("edits" in spec) + int(has_auto_edit)
    if unknown or n_modes != 1:
        raise SystemExit(
            "edit_guidance takes exactly one of (edits | auto_edit | keyframe_differential=True | same_prompt=True) "
            f"plus scale, first_step, last_step, streams, audio_scale, and spatial_mask; got {sorted(spec)}"
        )
    streams = str(spec.get("streams", EDIT_GUIDANCE_DEFAULTS["streams"]))
    if streams not in EDIT_GUIDANCE_STREAMS:
        raise SystemExit(f"edit_guidance streams must be one of {EDIT_GUIDANCE_STREAMS}; got {streams!r}")
    guider = g["9"]
    if guider["class_type"] != "BasicGuider":
        raise SystemExit(f"edit_guidance replaces BasicGuider at node 9; this graph has {guider['class_type']}")
    spatial_mask_on = bool(spec.get("spatial_mask", False))
    if spatial_mask_on and "160" not in g:
        raise SystemExit("spatial_mask=True in edit_guidance requires spatial_director ('160')")
    if kf_diff:
        if "70" not in g or g["70"]["class_type"] not in (GUIDE_LATENT_NODE, SOUND_CUES_NODE) or "26" not in g:
            raise SystemExit("keyframe_differential edit_guidance requires a MiniMaxH3GuideLatent or MiniMaxH3SoundCues chain")
        edited_src = list(g["26"]["inputs"]["conditioning"])
        if edited_src == ["5", 0]:
            raise SystemExit("keyframe_differential edit_guidance expected node 26 conditioning to carry guides")
        g["26"]["inputs"]["conditioning"] = ["5", 0]
        g["26"]["inputs"]["edited_conditioning"] = edited_src
        kf_inputs = {
            "model": guider["inputs"]["model"],
            "original": ["26", 0],
            "edited": edited_src,
            "scale": float(spec.get("scale", EDIT_GUIDANCE_DEFAULTS["scale"])),
            "first_step": int(spec.get("first_step", EDIT_GUIDANCE_DEFAULTS["first_step"])),
            "align_positions": EDIT_GUIDANCE_DEFAULTS["align_positions"],
            "last_step": int(spec.get("last_step", EDIT_GUIDANCE_DEFAULTS["last_step"])),
            "streams": streams,
            "audio_scale": float(spec.get("audio_scale", EDIT_GUIDANCE_DEFAULTS["audio_scale"])),
        }
        if spatial_mask_on:
            kf_inputs["mask"] = ["160", 0]
        g["9"] = {"class_type": "MiniMaxH3EditGuider", "inputs": kf_inputs}
        return
    cond = g["5"]
    ref_img_links = _collect_auto_edit_ref_images(g, cond) if has_auto_edit else []
    if isinstance(cond["inputs"].get("prompt"), list):
        written = list(cond["inputs"]["prompt"])
    else:
        g["133"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": prompt}}
        written = ["133", 0]
    if "149" in g and g["149"].get("class_type") == SELF_MASK_ROUTER_NODE and "base_prompt" in g["149"]["inputs"]:
        g["149"]["inputs"]["base_prompt"] = list(written)
    if same_prompt:
        edited_prompt_src = list(written)
    elif has_auto_edit:
        ae_spec = spec["auto_edit"]
        if not isinstance(ae_spec, dict):
            raise SystemExit(f"edit_guidance['auto_edit'] must be a dict, got {ae_spec!r}")
        bad_ae = sorted(
            set(ae_spec)
            - {
                "concept",
                "edit_intent",
                "take_mode",
                "timing",
                "enabled",
                "base_url",
                "model",
                "thinking",
                "reasoning_effort",
                "seed",
                "target_scope",
                "rewrite_mode",
                "allow_retention_relax",
                "exemplar_count",
                "preset",
                "sampler_mode",
                "temperature",
                "max_tokens",
                "custom_system_prompt",
            }
        )
        if bad_ae:
            raise SystemExit(f"unknown auto_edit keys {bad_ae}")
        ae_inputs: dict[str, Any] = {
            "original": written,
            "concept": str(ae_spec.get("concept", "none")),
            "edit_intent": str(ae_spec.get("edit_intent", "")),
            "take_mode": str(ae_spec.get("take_mode", "auto")),
            "timing": str(ae_spec.get("timing", "auto")),
            "enabled": bool(ae_spec.get("enabled", True)),
            "base_url": str(ae_spec.get("base_url", "")),
            "model": str(ae_spec.get("model", "")),
            "thinking": str(ae_spec.get("thinking", "on")),
            "reasoning_effort": str(ae_spec.get("reasoning_effort", "medium")),
            "seed": int(ae_spec.get("seed", 0)),
        }
        for opt_k in (
            "target_scope",
            "rewrite_mode",
            "allow_retention_relax",
            "exemplar_count",
            "preset",
            "sampler_mode",
            "temperature",
            "max_tokens",
            "custom_system_prompt",
        ):
            if opt_k in ae_spec:
                ae_inputs[opt_k] = ae_spec[opt_k]
        for idx, img_link in enumerate(ref_img_links, start=1):
            ae_inputs[f"images.image_{idx}"] = img_link
        g["130"] = {"class_type": "MiniMaxH3AutoEditPrompt", "inputs": ae_inputs}
        orig_prompt_src = ["130", 0]
        edited_prompt_src = ["130", 1]
    else:
        g["130"] = {
            "class_type": "MiniMaxH3PromptEdit",
            "inputs": {
                "original": written,
                "edits": spec["edits"],
            },
        }
        orig_prompt_src = list(written)
        edited_prompt_src = ["130", 0]
    if same_prompt:
        orig_prompt_src = list(written)
    if cond["class_type"] == "MiniMaxH3ReferenceConditioning":
        _split_h3_video_references(g)
        cond = g["5"]
    if cond["class_type"] == "MiniMaxH3PromptOnReferences":
        g["131"] = {"class_type": "MiniMaxH3PromptOnReferences",
                    "inputs": dict(cond["inputs"], prompt=edited_prompt_src)}
        cond["inputs"]["prompt"] = orig_prompt_src
    elif cond["class_type"] in ("MiniMaxH3ImageConditioning", "MiniMaxH3PromptOnImageReferences"):
        if any(k.startswith("images.") for k in cond["inputs"]):
            # a graph that still carries core's node with pictures: encode them once, as the edit graphs do
            _split_h3_image_references(g)
            cond = g["5"]
        # the edited prompt is encoded exactly as the written one: same node, same inputs, on the same pictures
        g["131"] = {"class_type": cond["class_type"], "inputs": dict(cond["inputs"], prompt=edited_prompt_src)}
        cond["inputs"]["prompt"] = orig_prompt_src
    elif cond["class_type"] in ("MiniMaxH3Conditioning", "MiniMaxH3ReferenceToVideo", "MiniMaxH3PH3ImageConditioning"):
        g["131"] = {"class_type": cond["class_type"], "inputs": dict(cond["inputs"], prompt=edited_prompt_src)}
        cond["inputs"]["prompt"] = orig_prompt_src
    else:
        raise SystemExit(f"edit_guidance does not know how to add a second prompt to {cond['class_type']}")
    edited_src = ["131", 0]
    if "70" in g and g["70"]["class_type"] in (GUIDE_LATENT_NODE, SOUND_CUES_NODE):
        for gnid in ("70", *(str(i) for i in range(150, 160))):
            if gnid in g and g[gnid]["class_type"] in (GUIDE_LATENT_NODE, SOUND_CUES_NODE):
                g[gnid]["inputs"]["edited_positive"] = edited_src
                edited_src = [gnid, 2]
    elif "70" in g and g["70"]["class_type"] == "MiniMaxH3AddGuide":
        g["134"] = {"class_type": g["70"]["class_type"],
                    "inputs": dict(g["70"]["inputs"], positive=edited_src)}
        edited_src = ["134", 0]
    original_src = guider["inputs"]["conditioning"]
    if "26" in g and g["26"]["class_type"] == "MiniMaxH3Preflight":
        if has_auto_edit:
            # Route Preflight through `edited` (node 131) instead of `original` (node 5) so
            # MiniMaxH3EditGuider.original (lazy=True) genuinely skips evaluating node 5 on
            # 1x fast_1x / auto_fast_1x runs (avoiding a wasted 32B Qwen3-VL encode).
            orig_before_pf = g["26"]["inputs"]["conditioning"]
            g["26"]["inputs"]["conditioning"] = edited_src
            g["26"]["inputs"].pop("edited_conditioning", None)
            if g["26"]["inputs"].get("samples") == ["5", 1]:
                g["26"]["inputs"]["samples"] = ["131", 1]
            if original_src == ["26", 0]:
                original_src = orig_before_pf
            edited_src = ["26", 0]
        else:
            g["26"]["inputs"]["edited_conditioning"] = edited_src
    guider_inputs = {
        "model": guider["inputs"]["model"],
        "original": original_src,
        "edited": edited_src,
        "scale": float(spec.get("scale", EDIT_GUIDANCE_DEFAULTS["scale"])),
        "first_step": int(spec.get("first_step", EDIT_GUIDANCE_DEFAULTS["first_step"])),
        "align_positions": EDIT_GUIDANCE_DEFAULTS["align_positions"],
        "last_step": int(spec.get("last_step", EDIT_GUIDANCE_DEFAULTS["last_step"])),
        "streams": streams,
        "audio_scale": float(spec.get("audio_scale", EDIT_GUIDANCE_DEFAULTS["audio_scale"])),
    }
    if spatial_mask_on:
        guider_inputs["mask"] = ["160", 0]
    if has_auto_edit:
        guider_inputs["edit_plan"] = ["130", 2]
        if "135" in g and g["135"].get("class_type") == RELEASE_REFERENCES_NODE:
            g["135"]["inputs"]["edit_plan"] = ["130", 2]
    g["9"] = {
        "class_type": "MiniMaxH3EditGuider",
        "inputs": guider_inputs,
    }


def build_decode_saved_latent(video_latent: str, audio_latent: str, *,
                              out_prefix: str = "Video/h3_decode_saved_latent") -> dict:
    """The real decode of a draft's saved latents, with no sampling.

    `LoadLatent` resolves an annotated path, so `latents/<name>.latent [output]`
    reads the file where `SaveLatent` wrote it; nothing is copied to `input/`.
    The video goes through `MODELS["video_vae"]`, the decoder every shipped
    graph uses, and the audio through the audio VAE as the draft did. Node ids
    follow `build_api` where the role is the same.
    """
    return {
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": MODELS["video_vae"]}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": MODELS["audio_vae"]}},
        "104": {"class_type": "LoadLatent", "inputs": {"latent": video_latent}},
        "105": {"class_type": "LoadLatent", "inputs": {"latent": audio_latent}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["104", 0], "vae": ["3", 0]}},
        "12": {"class_type": "MiniMaxH3DecodeAudio",
               "inputs": {"audio_vae": ["4", 0], "samples": ["105", 0], "level": "clip_guard"}},
        "13": {"class_type": "VHS_VideoCombine",
               "inputs": {"images": ["11", 0], "audio": ["12", 0],
                          "frame_rate": FPS, "loop_count": 0,
                          "filename_prefix": out_prefix,
                          "format": VIDEO_FORMAT, "pix_fmt": "yuv420p",
                          "crf": 19, "save_metadata": True,
                          "trim_to_audio": False,
                          "pingpong": False, "save_output": True}},
    }


#: The one-frame guide edit's prompt: one plain sentence that states the edit and then what stays,
#: naming no `<Picture N>` because the graph wires no reference. Until 2026-11-11 it opened with
#: `vfx_edit:`, the trigger of the guide edit LoRA the two graphs loaded; the owner took both the
#: LoRA and the opening out that day (`docs/image/h3_image_editing.md`).
#: Stored in `prompt_bank/guide_edit/man_red_jacket.txt`.
PIKA_STILL_EDIT_PROMPT = _bank_prompt("guide_edit/man_red_jacket")

#: The plain Pika stills' prompts (owner, 2026-11-10): a Pika image is prompted as the video is, in
#: the vendor guides' structure. Text to image takes `vendor_guides/base_en.md`'s three fields on the
#: fl2va checkpoint; an edit takes `vendor_guides/ref_en.md`'s six sections on ref2va, with the
#: picture as `<Picture 1>` and `[keyframe completion]`, the guide's task type for an edited frame.
#: Stored in `prompt_bank/pika_image/`.
PIKA_IMAGE_T2I_PROMPT = _bank_prompt("pika_image/t2i_clockmaker")
PIKA_IMAGE_EDIT_PROMPT = _bank_prompt("pika_image/edit_man_red_jacket")


#: MiniMax-H3-Image's two default prompts are the release's own worked cases, read from the
#: vendor's files rather than retyped (`vendor_guides/h3_image/examples/`): the description
#: MiniMax's prompt expander made from a one-line request for a farm-table photograph, and the
#: one it made for an edit of the release's podcast picture. They are the vendor's statement of
#: what this model is given, which is why they are the defaults and not a house prompt.
_H3_IMAGE_EXAMPLES = HERE.parent / "vendor_guides" / "h3_image" / "examples"
H3_IMAGE_T2I_PROMPT = (_H3_IMAGE_EXAMPLES / "revised_prompt.t2i.txt").read_text(encoding="utf-8").strip()
H3_IMAGE_EDIT_PROMPT = (_H3_IMAGE_EXAMPLES / "revised_prompt.edit.txt").read_text(encoding="utf-8").strip()
#: The short one-line requests the vendor's expander turned into the two captions above.
H3_IMAGE_T2I_INSTRUCTION = (_H3_IMAGE_EXAMPLES / "instruction.t2i.txt").read_text(encoding="utf-8").strip()
H3_IMAGE_EDIT_INSTRUCTION = (_H3_IMAGE_EXAMPLES / "instruction.edit.txt").read_text(encoding="utf-8").strip()
#: The release's `examples/reference1.png`, copied into ComfyUI's input folder under this name.
H3_IMAGE_EDIT_PICTURE = "h3_image_reference1.png"
#: The shape the vendor's expander chose for the text-to-image case (`revised_size.t2i.txt`).
H3_IMAGE_T2I_SHAPE = "4:3"
#: The shipped encoder-lens graph (`h3_image_lens`). The thought describes an object without naming it,
#: and the tail points back at it; the image model is handed the tail's rows and row 0, never the
#: thought's. The tail, layer and norm are `MiniMaxH3EncoderLens`'s own defaults. The size, shape and
#: seed are the ones the lens was measured at: stage b of `bench/encoder_lens.py` drew this thought
#: under this tail at this layer as a giraffe on both of its seeds (an agent's read of the sheets).
H3_IMAGE_LENS_THOUGHT = "Think of the animal with a very long neck that eats leaves from the tops of trees."
H3_IMAGE_LENS = dict(tail="A photograph of it.", layer=50, norm="body_keep_first")
H3_IMAGE_LENS_SEED = 730451892
#: The seeds the release's own scripts send (`request.t2i.json`, `edit.py`), so a render of a
#: default graph can be laid beside the picture on the model card.
H3_IMAGE_T2I_SEED = 42
H3_IMAGE_EDIT_SEED = 1234
H3_IMAGE_VINTAGE_CLOCKMAKER_PROMPT = (
    "A medium three-quarter portrait of an elderly clockmaker seated at a worn walnut workbench inside a sunlit "
    "brass-and-oak workshop. He has silver stubble, deep-set hazel eyes behind round wire-rimmed spectacles, and "
    "wears a faded indigo linen apron over a rolled-sleeve cream cotton shirt. His weathered fingers hold a brass "
    "balance wheel and fine tweezers above an open pocket watch movement surrounded by miniature jeweler's "
    "screwdrivers, coiled mainsprings, and a glass bell jar. Warm late-afternoon directional sunlight streams "
    "through a paned workshop window on the left, casting crisp specular highlights across the polished gears and "
    "soft warm fill across the wood grain, shot on an 85mm prime lens at f/2.8 with shallow depth of field."
)
H3_IMAGE_CYBER_CLOCKMAKER_PROMPT = (
    "A medium three-quarter portrait of a cybernetic clockmaker seated at a brushed chrome-and-obsidian "
    "workbench inside a rain-streaked midnight neon repair bay. He has glowing cyan optic implants behind "
    "wire-rimmed spectacles and wears a dark synthetic apron over a charcoal tech jacket. His articulated "
    "titanium fingers hold a holographic brass balance wheel and fine tweezers above an open neon-lit "
    "chronometer movement surrounded by micro-lasers and glowing fiber optics. Vivid electric-cyan and magenta "
    "neon reflections stream across the polished gears and chrome bench, shot on an 85mm prime lens at f/2.8 "
    "with shallow depth of field."
)
H3_IMAGE_EMERALD_GEODE_PROMPT = (
    "An overhead, top-down photograph of a rustic dark brown wooden table where the central woven basket overflows "
    "with glistening, faceted translucent emerald-green quartz crystal geodes and raw crystalline mineral clusters "
    "glowing softly with internal emerald refractions. Deep moss-emerald crystal prisms catch natural directional "
    "upper-left light while soft green caustic reflections fall across the wicker weave, surrounding wood grain, "
    "plates, cheese board, grapes, and fresh kitchen herbs."
)
H3_IMAGE_HIDDEN_PREAMBLE_BRIEF = (
    "Think of a hand-printed 19th-century Japanese ukiyo-e woodblock print with Prussian blue indigo gradients, "
    "warm mulberry washi paper grain, crisp sumi-e ink outlines, and mineral vermilion accents."
)
H3_IMAGE_HIDDEN_PREAMBLE_PROMPT = (
    "A lone lighthouse perched on a basalt sea stack above rolling ocean swells at twilight, painted in that style."
)
H3_IMAGE_LENS_BLEND_THOUGHT_A = H3_IMAGE_LENS_THOUGHT
H3_IMAGE_LENS_BLEND_THOUGHT_B = (
    "Think of an intricate Venetian stained-glass chandelier made of cobalt blue, amber, and ruby leaded glass."
)
H3_VIDEO_HIDDEN_PREAMBLE_BRIEF = (
    "Think of warm 1970s 16mm Kodak Ektachrome documentary film with soft halation around tungsten lamps, "
    "organic grain, muted amber highlights, and gentle handheld lens breathing."
)


def build_h3_image_api(
    task: str,
    *,
    prompt: str | None = None,
    unet: str = H3_IMAGE_UNET,
    vae: str = IMAGE_GRAPH_VAE,
    encoder: str = H3_IMAGE_ENCODER,
    ref_images: tuple[str, ...] | None = None,
    megapixels: float = H3_IMAGE_DELIVER_MEGAPIXELS,
    generate_megapixels: float = H3_IMAGE_MEGAPIXELS,
    shape: str | None = None,
    seed: int | None = None,
    attention: str | None = DENSE_BACKEND_NODE["attention"],
    vae_encoder: str | None = "fp32",
    heylook: bool = False,
    out_prefix: str | None = None,
    single_frame: bool = True,
    control_vector: dict | Sequence[dict] | None = None,
    edit_guidance: dict | None = None,
    spatial_query_router: dict | None = None,
    self_mask_router: dict | None = None,
    encoder_lens: dict | None = None,
    hidden_preamble: dict | None = None,
    lens_blend: dict | None = None,
) -> dict:
    """Build an API-format workflow for MiniMax-H3-Image: text to image, or an edit of one or more pictures.

    With `encoder_lens` (text to image only), node 5 is `MiniMaxH3EncoderLens` in place of core's
    conditioning node: `prompt` is the thought the encoder reads, and the DiT is handed row 0 and the
    rows of `encoder_lens["tail"]` from `encoder_lens["layer"]`, matched as `encoder_lens["norm"]` says.
    The node gives the same two outputs in the same order, so nothing after it changes.

    The chain is the diffusers pipeline's (`coderef/diffusers/src/diffusers/modular_pipelines/minimax_h3_image/`)
    on core's nodes, and differs from Comfy-Org's shipped templates in four places:

    - **The sampling grid is given as written** (`ManualSigmas`, `H3_IMAGE_MANUAL_SIGMAS`) to
      `SamplerCustomAdvanced` under a `BasicGuider`: six Euler steps, no guidance. The templates
      ask `KSampler` for six `simple` steps, which lands near the grid the output heads were
      distilled on rather than on it.
    - **The size is megapixels and a shape** (`MiniMaxH3ImageSize`): the DiT generates at
      `generate_megapixels` (16 by default, where the model card says it is best) and the graph delivers
      `megapixels` (4 by default, `H3_IMAGE_DELIVER_MEGAPIXELS`, owner decision 2026-11-14), shrunk after `VAEDecode`
      by `MiniMaxH3ImageDownscale` with Lanczos. An edit takes its picture's shape. The vendor's 4.0
      megapixel generation floor still applies.
    - **A picture being edited reaches the conditioning nodes untouched, and they are this
      pack's.** The edit template resamples it to 4 megapixels first; the model reads a reference
      at its own size. An edit's pictures go through `MiniMaxH3EncodeImageReferences` (node 132)
      and `MiniMaxH3PromptOnImageReferences` (node 5) with `H3_IMAGE_REFERENCES` written out
      (`_split_h3_image_references`): core's `MiniMaxH3ImageConditioning` bounds a picture as the
      vendor's servers do but resamples one already inside the bounds and draws its latent at a
      fixed seed, where they crop it and follow the request's seed (`docs/image/h3_image.md`,
      "Edit references, point by point"). Text to image keeps core's node. Core's node names its
      pictures from 0 (`images.image_0..N-1`); this pack's nodes and `MiniMaxH3ImagePromptExpander`
      name them from 1.
    - **The default VAE (`IMAGE_GRAPH_VAE`, P-H3's with an int8 decoder) pairs the identical H3 encoder with P-H3-Image's larger
      36-layer, 32-head (`dim=2048`) still-image decoder.** Both `PH3ImageVAE` and
      `MiniMaxH3ImageVAE` inherit `H3ImageVAE.encode` with bit-for-bit identical fp32 encoder +
      `quant_conv` weights and identical `LATENTS_MEAN`/`LATENTS_STD`, so reference latents and the
      DiT trajectory are unchanged, while the 32-head decoder removes the release 16-head
      (`dim=1024`) decoder's shadow chroma stipple (`+1.56 dB` PSNR on `reference1.png`). Pass
      `vae=H3_IMAGE_VAE` for the release's own decoder.

    Attention is the pack's dense kernel, comfy-kitchen's INT8 attention (`ModelAttentionBackend`,
    `h3_config.DENSE_BACKEND_NODE`), named in the graph so it holds on any file. It is also what
    Comfy-Org's int8 file asks for by itself, per block. `attention=None` wires no node, which on
    a file that asks for nothing (the bf16 conversion) is core's exact attention, the vendor
    pipeline's own.

    An edit encodes its pictures with the VAE's encoder in fp32 (`MiniMaxH3VAEPrecision`,
    `vae_encoder`), the owner's decision of 2026-11-11: MiniMax's own server runs that encode on fp32
    weights and decodes in half precision (`coderef/sglang`, `minimax_h3/keyframe_encoding.py`),
    which ComfyUI's one dtype per VAE cannot express. `comfy/sd.py` casts the loaded VAE to `fp16` on
    load (`max_abs_diff = 2.98e-8` across all 118 encoder tensors), and `MiniMaxH3VAEPrecision` promotes
    the encoder in place to `fp32` for FP32 Conv3d/GroupNorm activation accumulation without loading a
    second VAE file (`docs/image/h3_image.md`). Only the conditioning node is rebound; `VAEDecode` stays on
    the loader, decoder untouched. `vae_encoder=None` wires no node. Text to image encodes nothing and
    gets none.

    The conditioning node takes a finished description: this model has no chat template and no
    negative prompt. By default (`heylook=False`) the graph carries a finished caption directly;
    with `heylook=True` it wires `MiniMaxH3ImagePromptExpander` (`h3_image_nodes.py`) ahead of
    conditioning and `MiniMaxH3ImageSize.shape_from_expander`, expanding a short request against a
    local or LAN `heylookitsanllm` server using `docs/system_prompts/h3_image/`.
    """
    if task not in ("h3img_t2i", "h3img_edit"):
        raise ValueError(f"unknown MiniMax-H3-Image task {task!r}; expected 'h3img_t2i' or 'h3img_edit'")
    if not single_frame:
        raise SystemExit("MiniMax-H3-Image renders one picture (single_frame=True)")
    is_edit = task == "h3img_edit"
    default_prompt = (
        (H3_IMAGE_EDIT_INSTRUCTION if is_edit else H3_IMAGE_T2I_INSTRUCTION)
        if heylook
        else (H3_IMAGE_EDIT_PROMPT if is_edit else H3_IMAGE_T2I_PROMPT)
    )
    resolved_prompt = prompt if prompt is not None else default_prompt
    resolved_shape = shape or (H3_IMAGE_ASPECT_OF_PICTURE if is_edit else H3_IMAGE_T2I_SHAPE)
    resolved_seed = seed if seed is not None else (H3_IMAGE_EDIT_SEED if is_edit else H3_IMAGE_T2I_SEED)
    # `out_prefix` is kept for callers and unused, as in `build_ph3_image_api`: every image graph previews
    # (owner, 2026-11-14), so a run is kept in ComfyUI's temp folder, not saved.

    g: dict[str, Any] = {
        "1": {"class_type": "UNETLoader",
              "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "MiniMaxH3EncoderLoader",
              "inputs": {"encoder_name": _require_core_encoder(encoder),
                         "device": "default"}},
        "3": {"class_type": "VAELoader",
              "inputs": {"vae_name": vae}},
        "4": {"class_type": "MiniMaxH3ImageSize",
              "inputs": {"megapixels": megapixels, "shape": resolved_shape,
                         "generate_megapixels": generate_megapixels}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": resolved_seed}},
        "7": {"class_type": "KSamplerSelect",
              "inputs": {"sampler_name": H3_IMAGE_SAMPLER}},
        "9": {"class_type": "BasicGuider",
              "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "10": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["6", 0], "guider": ["9", 0],
                          "sampler": ["7", 0], "sigmas": ["60", 0],
                          "latent_image": ["5", 1]}},
        "11": {"class_type": "VAEDecode",
               "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "MiniMaxH3ImageDownscale",
               "inputs": {"images": ["11", 0], "target_width": ["4", 2], "target_height": ["4", 3]}},
        "13": {"class_type": "PreviewImage",
               "inputs": {"images": ["12", 0]}},
        "60": {"class_type": "ManualSigmas",
               "inputs": {"sigmas": H3_IMAGE_MANUAL_SIGMAS}},
    }
    cond_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "prompt": resolved_prompt,
        "width": ["4", 0],
        "height": ["4", 1],
    }
    stills: tuple[str, ...] = ()
    if is_edit:
        stills = ref_images if ref_images is not None else (H3_IMAGE_EDIT_PICTURE,)
        if not 1 <= len(stills) <= len(_H3_IMAGE_REF_NODES):
            raise SystemExit(
                f"build_h3_image_api got {len(stills)} pictures; this builder wires 1..{len(_H3_IMAGE_REF_NODES)}")
        for idx, (load_id, img_name) in enumerate(zip(_H3_IMAGE_REF_NODES, stills)):
            g[load_id] = {"class_type": "LoadImage", "inputs": {"image": img_name}}
            cond_inputs[f"images.image_{idx}"] = [load_id, 0]
        # the picture being edited gives the output its shape; only its size is read
        g["4"]["inputs"]["picture"] = [_H3_IMAGE_REF_NODES[0], 0]
        if vae_encoder:
            g["47"] = {"class_type": "MiniMaxH3VAEPrecision",
                       "inputs": {"vae": ["3", 0], "encoder": vae_encoder, "decoder": "unchanged"}}
            cond_inputs["vae"] = ["47", 0]
    elif ref_images:
        raise SystemExit("h3img_t2i takes no pictures; an edit is task 'h3img_edit'")
    if heylook:
        expander_inputs: dict[str, Any] = {
            "prompt": resolved_prompt,
            "enabled": True,
            "base_url": "",
            "mode": "auto",
            "model": "",
            "thinking": "model default",
            "seed": resolved_seed,
            "preset": "",
            "custom_system_prompt": "",
            "sampler_mode": "heylook / preset default",
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "max_tokens": 4096,
            "repetition_penalty": 1.0,
            "presence_penalty": 0.0,
            "reasoning_effort": "",
            "concept": "none",
        }
        for idx, (load_id, _) in enumerate(zip(_H3_IMAGE_REF_NODES, stills), start=1):
            expander_inputs[f"images.image_{idx}"] = [load_id, 0]
        g["14"] = {"class_type": "MiniMaxH3ImagePromptExpander", "inputs": expander_inputs}
        cond_inputs["prompt"] = ["14", 0]
        g["4"]["inputs"]["shape_from_expander"] = ["14", 1]
    g["5"] = {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond_inputs}
    if encoder_lens is not None:
        others = [name for name, value in (("an edit", is_edit), ("heylook", heylook), ("control_vector", control_vector),
                                           ("edit_guidance", edit_guidance), ("spatial_query_router", spatial_query_router),
                                           ("self_mask_router", self_mask_router), ("hidden_preamble", hidden_preamble),
                                           ("lens_blend", lens_blend)) if value]
        if others:
            raise SystemExit(f"encoder_lens is wired alone on text to image; this graph also asks for {others}")
        if set(encoder_lens) != {"tail", "layer", "norm"}:
            raise SystemExit(f"encoder_lens takes tail, layer and norm; got {sorted(encoder_lens)}")
        g["5"] = {"class_type": "MiniMaxH3EncoderLens",
                  "inputs": {"clip": ["2", 0], "thought": resolved_prompt, "tail": encoder_lens["tail"],
                             "width": ["4", 0], "height": ["4", 1],
                             "layer": encoder_lens["layer"], "norm": encoder_lens["norm"]}}
    if hidden_preamble is not None:
        others = [name for name, value in (("an edit", is_edit), ("heylook", heylook), ("encoder_lens", encoder_lens),
                                           ("lens_blend", lens_blend)) if value]
        if others:
            raise SystemExit(f"hidden_preamble is wired on text to image without {others}")
        g["5"] = {
            "class_type": "MiniMaxH3HiddenPreamble",
            "inputs": {
                "clip": ["2", 0],
                "preamble": str(hidden_preamble.get("preamble", "")),
                "prompt": resolved_prompt,
                "layer": int(hidden_preamble.get("layer", 50)),
                "norm": str(hidden_preamble.get("norm", "body_keep_first")),
                "drop_row0": bool(hidden_preamble.get("drop_row0", False)),
            },
        }
        g["61"] = {
            "class_type": "MiniMaxH3EmptyLatent",
            "inputs": {
                "mode": "image",
                "width": ["4", 0],
                "height": ["4", 1],
                "length": 1,
            },
        }
        g["10"]["inputs"]["latent_image"] = ["61", 0]
    if lens_blend is not None:
        others = [name for name, value in (("an edit", is_edit), ("heylook", heylook), ("encoder_lens", encoder_lens),
                                           ("hidden_preamble", hidden_preamble)) if value]
        if others:
            raise SystemExit(f"lens_blend is wired on text to image without {others}")
        tail = str(lens_blend.get("tail", "A photograph of it."))
        layer = int(lens_blend.get("layer", 50))
        norm = str(lens_blend.get("norm", "body_keep_first"))
        g["5"] = {
            "class_type": "MiniMaxH3EncoderLens",
            "inputs": {
                "clip": ["2", 0],
                "thought": resolved_prompt,
                "tail": tail,
                "width": ["4", 0],
                "height": ["4", 1],
                "layer": layer,
                "norm": norm,
            },
        }
        g["62"] = {
            "class_type": "MiniMaxH3EncoderLens",
            "inputs": {
                "clip": ["2", 0],
                "thought": str(lens_blend["thought_b"]),
                "tail": tail,
                "width": ["4", 0],
                "height": ["4", 1],
                "layer": layer,
                "norm": norm,
            },
        }
        g["63"] = {
            "class_type": "MiniMaxH3LensBlend",
            "inputs": {
                "conditioning_a": ["5", 0],
                "conditioning_b": ["62", 0],
                "alpha": float(lens_blend.get("alpha", 0.5)),
                "keep_row0": bool(lens_blend.get("keep_row0", True)),
            },
        }
        g["9"]["inputs"]["conditioning"] = ["63", 0]
    if is_edit:
        # An edit's pictures go through this pack's nodes, prepared as the release's servers prepare
        # them (`H3_IMAGE_REFERENCES`). Text to image has no pictures and keeps core's node.
        _split_h3_image_references(g)
    model_src: list[Any] = ["1", 0]
    if attention is not None:
        g["58"] = {"class_type": "ModelAttentionBackend",
                   "inputs": {"model": model_src, "attention": attention}}
        model_src = ["58", 0]
    if control_vector is not None:
        model_src = _wire_control_vectors(g, model_src, control_vector)
    if spatial_query_router is not None:
        r_prompt = spatial_query_router["region_prompt"]
        r_in = dict(g["5"]["inputs"], prompt=r_prompt)
        g["148"] = {"class_type": g["5"]["class_type"], "inputs": r_in}
        g["149"] = {
            "class_type": SPATIAL_QUERY_ROUTER_NODE,
            "inputs": {
                "model": model_src,
                "region_conditioning": ["148", 0],
                "x_start": float(spatial_query_router.get("x_start", 0.5)),
                "x_end": float(spatial_query_router.get("x_end", 1.0)),
                "y_start": float(spatial_query_router.get("y_start", 0.0)),
                "y_end": float(spatial_query_router.get("y_end", 1.0)),
                "invert": bool(spatial_query_router.get("invert", False)),
                "isolation": str(spatial_query_router.get("isolation", "early_0_24")),
                "audio_zone": str(spatial_query_router.get("audio_zone", "base")),
                "start_percent": float(spatial_query_router.get("start_percent", 0.0)),
                "end_percent": float(spatial_query_router.get("end_percent", 1.0)),
            },
        }
        model_src = ["149", 0]
    if self_mask_router is not None:
        model_src = _wire_self_mask_router(g, model_src, resolved_prompt, self_mask_router)
    g["9"]["inputs"]["model"] = model_src
    if edit_guidance is not None:
        _wire_edit_guidance(g, resolved_prompt, edit_guidance)
    return g


def build_control_vector_arm(
    task: str = "t2v",
    *,
    vector: str | None = None,
    vector_name: str = "film_16mm_1974",
    strength: float = 0.0,
    target: str | None = None,
    mask: str = STEER_DEFAULTS["target"],
    mode: str = STEER_DEFAULTS["mode"],
    start_percent: float = 0.0,
    end_percent: float = 1.0,
    streams: str = STEER_DEFAULTS["streams"],
    allow_recipe_mismatch: bool = STEER_DEFAULTS["allow_recipe_mismatch"],
    prompt: str | None = None,
    length: int = LENGTH,
    seed: int = SEED,
    out_prefix: str | None = None,
    **extra,
) -> dict:
    """Build an API-format control-vector arm on the base H3 recipe.

    By default this uses the paper's §3.1 common setup ("stock attention plus
    Sol as generated, no LoRA, the base step count") and wires
    `MiniMaxH3Steer` at node `"115"` on the model chain.
    """
    cv_cfg = {
        "vector": vector if vector is not None else vector_name,
        "strength": float(strength),
        "target": target if target is not None else mask,
        "mode": mode,
        "start_percent": float(start_percent),
        "end_percent": float(end_percent),
        "streams": streams,
        "allow_recipe_mismatch": bool(allow_recipe_mismatch),
    }
    for opt_k in (*CONTROL_VECTOR_OPTIONAL_DEFAULTS, "fields", "release_references", "hold_vector"):
        if opt_k in extra:
            cv_cfg[opt_k] = extra.pop(opt_k)
    sol_cfg = extra.pop("sol", sol_for_graph(extra.get("steps", SAMPLING["steps"])))
    dense_backend = extra.pop("dense_backend", DENSE_BACKEND_NODE["attention"])
    return build_api(
        task,
        sage=bool(extra.pop("sage", False)),
        sol=sol_cfg,
        dense_backend=dense_backend,
        prompt=prompt,
        length=length,
        seed=seed,
        control_vector=cv_cfg,
        out_prefix=out_prefix or f"Video/h3_{task}_cv",
        **extra,
    )


def build_control_vector_gate_arms(
    task: str = "t2v",
    *,
    vector_name: str = "film_16mm_1974__fl2va.safetensors",
    base_prompt: str | None = None,
    edit_prompt: str | None = None,
    strengths: tuple[tuple[str, float], ...] = (
        ("s0p5", 0.5),
        ("s1", 1.0),
        ("s2", 2.0),
        ("sneg1", -1.0),
    ),
    mask: str = "non_vision",
    mode: str = "add",
    start_percent: float = 0.0,
    end_percent: float = 1.0,
    allow_recipe_mismatch: bool = STEER_DEFAULTS["allow_recipe_mismatch"],
    length: int = LENGTH,
    seed: int = SEED,
    out_prefix_stem: str = "Video/control_vectors/gate",
    **extra,
) -> dict[str, dict]:
    """Build the §2.3 six-arm gate ladder (`base`, `edit`, and `strengths` arms)
    as API-format graphs without touching `GRAPHS`."""
    bp = base_prompt
    ep = edit_prompt if edit_prompt is not None else bp
    arms: dict[str, dict] = {
        "base": build_control_vector_arm(
            task,
            vector_name=vector_name,
            strength=0.0,
            mask=mask,
            mode=mode,
            start_percent=start_percent,
            end_percent=end_percent,
            allow_recipe_mismatch=allow_recipe_mismatch,
            prompt=bp,
            length=length,
            seed=seed,
            out_prefix=f"{out_prefix_stem}_base",
            **extra,
        ),
        "edit": build_control_vector_arm(
            task,
            vector_name=vector_name,
            strength=0.0,
            mask=mask,
            mode=mode,
            start_percent=start_percent,
            end_percent=end_percent,
            allow_recipe_mismatch=allow_recipe_mismatch,
            prompt=ep,
            length=length,
            seed=seed,
            out_prefix=f"{out_prefix_stem}_edit",
            **extra,
        ),
    }
    for label, s_val in strengths:
        arms[label] = build_control_vector_arm(
            task,
            vector_name=vector_name,
            strength=float(s_val),
            mask=mask,
            mode=mode,
            start_percent=start_percent,
            end_percent=end_percent,
            allow_recipe_mismatch=allow_recipe_mismatch,
            prompt=bp,
            length=length,
            seed=seed,
            out_prefix=f"{out_prefix_stem}_{label}",
            **extra,
        )
    return arms


def build_control_vector_probe_arm(
    task: str = "t2v",
    *,
    prompt: str | None = None,
    late_prompt: str | None = None,
    switch_percent: float = 0.5,
    stop_at_clip_layer: int | None = None,
    norm_match: bool = False,
    control_vector: dict | tuple | None = None,
    length: int = LENGTH,
    seed: int = SEED,
    out_prefix: str | None = None,
    **extra,
) -> dict:
    """Build an API-format conditioning-dial probe arm (§4.4 E4.2 / E4.3):

    - `late_prompt` set: wires a second `MiniMaxH3Conditioning` node (`"116"`),
      two `ConditioningSetTimestepRange` nodes (`"117"` `[0.0, switch_percent]`
      and `"118"` `[switch_percent, 1.0]`), and `ConditioningCombine` (`"119"`)
      feeding `BasicGuider` (`"9"`), while `MiniMaxH3Preflight` (`"26"`) inspects
      the primary conditioning (`"5"`).
    - `stop_at_clip_layer` set (e.g., `-6` for layer 45 or `-11` for layer 40 on
      48-layer Qwen3-14B): inserts `CLIPSetLastLayer` (`"120"`) between `CLIPLoader`
      (`"2"`) and `MiniMaxH3Conditioning` (`"5"`). When `norm_match=True`, also
      builds a final-layer `MiniMaxH3Conditioning` (`"121"`) on the unmodified
      `CLIPLoader` (`"2"`) and wires `MiniMaxH3LayerNormMatch` (`"122"`) before
      `MiniMaxH3Preflight` (`"26"`).
    """
    sol_cfg = extra.pop("sol", sol_for_graph(extra.get("steps", SAMPLING["steps"])))
    dense_backend = extra.pop("dense_backend", DENSE_BACKEND_NODE["attention"])
    g = build_api(
        task,
        sage=bool(extra.pop("sage", False)),
        sol=sol_cfg,
        dense_backend=dense_backend,
        prompt=prompt,
        length=length,
        seed=seed,
        control_vector=control_vector,
        out_prefix=out_prefix or f"Video/h3_{task}_probe",
        **extra,
    )

    cond_src: list = ["5", 0]
    if stop_at_clip_layer is not None:
        layer_idx = int(stop_at_clip_layer)
        if layer_idx >= 0:
            raise SystemExit(
                f"stop_at_clip_layer must be negative (CLIPSetLastLayer convention, e.g. -6 for layer 45, -11 for layer 40), got {layer_idx}"
            )
        if norm_match:
            ref_cond_inputs = dict(g["5"]["inputs"])
            ref_cond_inputs["clip"] = ["2", 0]
            g["121"] = {"class_type": "MiniMaxH3Conditioning", "inputs": ref_cond_inputs}
        g["120"] = {
            "class_type": "CLIPSetLastLayer",
            "inputs": {"clip": ["2", 0], "stop_at_clip_layer": layer_idx},
        }
        g["5"]["inputs"]["clip"] = ["120", 0]
        if norm_match:
            g["122"] = {
                "class_type": LAYER_NORM_MATCH_NODE,
                "inputs": {
                    "conditioning": ["5", 0],
                    "reference_conditioning": ["121", 0],
                },
            }
            cond_src = ["122", 0]

    g["26"]["inputs"]["conditioning"] = cond_src

    if late_prompt is not None:
        sw = float(switch_percent)
        if not (0.0 < sw < 1.0):
            raise SystemExit(f"switch_percent must be in (0.0, 1.0), got {sw}")
        late_inputs = dict(g["5"]["inputs"])
        late_inputs["prompt"] = late_prompt
        g["116"] = {"class_type": "MiniMaxH3Conditioning", "inputs": late_inputs}
        late_cond_src: list = ["116", 0]
        if stop_at_clip_layer is not None and norm_match:
            late_ref_inputs = dict(g["121"]["inputs"])
            late_ref_inputs["prompt"] = late_prompt
            g["123"] = {"class_type": "MiniMaxH3Conditioning", "inputs": late_ref_inputs}
            g["124"] = {
                "class_type": LAYER_NORM_MATCH_NODE,
                "inputs": {
                    "conditioning": ["116", 0],
                    "reference_conditioning": ["123", 0],
                },
            }
            late_cond_src = ["124", 0]
        g["117"] = {
            "class_type": "ConditioningSetTimestepRange",
            "inputs": {"conditioning": ["26", 0], "start": 0.0, "end": sw},
        }
        g["118"] = {
            "class_type": "ConditioningSetTimestepRange",
            "inputs": {"conditioning": late_cond_src, "start": sw, "end": 1.0},
        }
        g["119"] = {
            "class_type": "ConditioningCombine",
            "inputs": {"conditioning_1": ["117", 0], "conditioning_2": ["118", 0]},
        }
        g["9"]["inputs"]["conditioning"] = ["119", 0]

    return g



# --------------------------------------------------------------------------
# Reference roles and composed reference prompts
# --------------------------------------------------------------------------

VIDEO_ROLES = ("structure", "edit", "continue", "motion", "swap")
AUDIO_ROLES = ("music", "voice", "copy")


# **Do not put a specific attribute in a generic template.** The environment
# line said "architecture, palette, and lighting" until 2026-08-16, on every
# image-reference arm, for whatever image happened to be wired. Measured that
# day (docs/archive/prompt_length_experiment.md): against a mountain-lake reference
# with no buildings in it, the arm whose detailed_description was silent about
# the environment rendered the man inside a timber veranda with a chalet beside
# it -- the word had nothing to contradict it, so it built one. The arm whose
# description named the actual lake and meadow produced no structure at all.
#
# The generator cannot see the reference, so it must only assert what is true
# of ANY environment. "setting" is; "architecture" is not. Naming the real
# content is the prompt author's job, and it is load-bearing rather than
# decorative -- a label is a bare ordinal and carries no meaning until
# something says what it is.
#: What each image-reference role asks of its picture, as (definition,
#: retention) with `{i}` for the subject/picture ordinal.
#:
#: **A role is declared by the caller, never inferred from the socket.**
#: `_ref_prompt` cannot see the file wired to a socket, so any relationship it
#: states is an assertion about content it has not looked at. This repo has
#: already paid for that: the environment template claimed "architecture" for
#: whatever image happened to be there, and a mountain-lake reference with no
#: buildings produced a timber veranda and a chalet (`1fa5607`,
#: `docs/archive/prompt_length_experiment.md`). The graph author picked the file and is
#: the only one who knows what is in it, so the role travels with the graph.
#:
#: Markers follow guide 4.1. `attribute_transfer` is for a characteristic moved
#: onto a *different* subject, which is why the garment carries it and the
#: character does not.
_IMAGE_ROLE_PROSE = {
    "character": (
        "<Subject {i}> is the main character in <Picture {i}>, whose face, hair, and clothing are carried into the target video.",
        "<Subject {i}> (appears in [Shot 1]): fully_preserved - face, hair, and clothing are retained.",
    ),
    # Scoped to setting and deliberately NOT to occupants: an environment
    # plate may contain people, and a broader line puts them in competition
    # with <Subject 1>'s identity.
    "environment": (
        "<Subject {i}> is the environment in <Picture {i}>, which provides the setting for the target video.",
        "<Subject {i}> (appears in [Shot 1]): fully_preserved - the visual setting is retained.",
    ),
    "garment": (
        "<Subject {i}> is the garment shown in <Picture {i}>, which <Subject 1> wears in the target video.",
        "<Subject {i}> (appears in [Shot 1]): attribute_transfer - the garment from <Picture {i}> is placed on <Subject 1>.",
    ),
    # Last resort, and it asserts only what is true of any image reference.
    # Prefer adding a named role above over reaching for this.
    "subject": (
        "<Subject {i}> is an additional reference subject shown in <Picture {i}>, whose appearance is carried into the target video.",
        "<Subject {i}> (appears in [Shot 1]): fully_preserved - the appearance of <Subject {i}> is retained.",
    ),
}

#: What `images=True` has always meant. Named so the byte-identity of every
#: existing graph is a constant rather than a coincidence of ordering.
_DEFAULT_IMAGE_ROLES = ("character", "environment")

#: Every image role a graph may declare, exported for the same reason
#: `VIDEO_ROLES` is: `bench/check_ref_prompt_labels.py` reproduces every prompt
#: the generator can emit, and a hardcoded copy there stops covering this file
#: the moment a role is added.
#:
#: **Adding a role is not enough to make the check see it.** That check used to
#: enumerate `images` as `(True, False)`, which cannot express a role tuple at
#: all -- so the first graph to declare three roles read as a hand-edited
#: prompt. A new *form* of an argument is invisible to an enumeration written
#: for its old *values*; when the shape of an input changes, the enumerator
#: has to change with it.
IMAGE_ROLES = tuple(_IMAGE_ROLE_PROSE)


def _image_roles(images):
    """Normalise `images=` into a tuple of role names.

    Accepts the three spellings a caller can want, and nothing else:

      False / None          no image references
      True                  the historical pair, ("character", "environment")
      ("character", ...)    an explicit role per socket, in socket order

    An int is deliberately NOT accepted. `images=3` would have to invent roles
    for pictures it cannot see, which is the failure this table exists to
    prevent -- the caller wiring the files is the one who knows what they are.
    """
    if not images:
        return ()
    if images is True:
        return _DEFAULT_IMAGE_ROLES
    roles = tuple(images)
    unknown = [r for r in roles if r not in _IMAGE_ROLE_PROSE]
    if unknown:
        raise SystemExit(
            f"_ref_prompt: unknown image role(s) {unknown}. Known roles are "
            f"{sorted(_IMAGE_ROLE_PROSE)}. Add one to _IMAGE_ROLE_PROSE with "
            "prose written against the official guide rather than passing a "
            "role the table cannot render.")
    if not 1 <= len(roles) <= len(_REF_IMAGE_NODES):
        raise SystemExit(
            f"_ref_prompt: {len(roles)} image roles, but the builder wires "
            f"{len(_REF_IMAGE_NODES)} image sockets. These must match -- "
            "bench/check_ref_prompt_labels.py fails the build when the prompt "
            "names labels the graph does not wire.")
    return roles


def _role_label(image_roles, want):
    """`<Subject N>` for the first socket carrying `want`, or None."""
    for n, role in enumerate(image_roles, start=1):
        if role == want:
            return f"<Subject {n}>"
    return None


def _env_label(image_roles):
    """`<Subject N>` for the environment reference, or None if there isn't one.

    The shot prose has an establishing beat that puts <Subject 1> inside the
    scene, and it hard-coded `<Subject 2>` while that was the only arrangement
    the builder could express. With roles declared per socket the environment
    can sit anywhere, so this resolves it by role. Returns None when no socket
    carries `environment`, and the callers drop the beat rather than naming a
    subject that is not a place.
    """
    return _role_label(image_roles, "environment")


#: Ref-form bodies for the stress scenes: the `detailed_description` a ref2va
#: arm gets instead of the one-shot establishing beat the role tables build.
#:
#: **Written for the six-field layout, not transformed from the t2v text.** A
#: transformer would have to rewrite "a busker in her twenties" into "the
#: subject shown in <Picture 1>" and would produce a prompt asserting both.
#: These say the reference thing once, in the guide's own vocabulary.
#:
#: `{character}` and `{environment}` are filled with the labels the arm
#: actually wires. Every wired `<Subject N>` MUST appear in the result --
#: ref_en.md:231, and `bench/preflight_graph.py` warns when one is defined and
#: never cited -- so a scene that cannot cite a role is refused rather than
#: emitted with the label missing.
#:
#: Speaker ids stay OUT of retention_analysis; a `(Sx)` there is a hard fail
#: (ref_en.md:278). They belong here, in the description.
REF_SCENE_SHOTS = {
    "subway": [
        "[Shot 1] Handheld with fast reframing under cool platform fluorescents. "
        "A wide shot establishes {environment_beat}a crowded underground platform, "
        "tiled columns receding, a train braking into frame from the right, "
        "still moving fast. A tiled platform sign on the nearest column reads "
        "\"NORTHBOUND - PLATFORM 2\" in white capitals on a dark blue "
        "ground. <|caption_start|>NORTHBOUND - PLATFORM 2<|caption_end|> "
        "{character}, with a bright, slightly raw mezzo (S1), stands over an open "
        "guitar case, preserving the face, hair, "
        "wardrobe and build established in the reference, strums once, and sings "
        "into the arriving noise: <|lyrics_start|><d>[English] Nobody waits on the "
        "northbound line.</d><d>[English] Everybody's leaving on time.</d>"
        "<|lyrics_end|> Her lips close on the last word as the headlights wash "
        "across her face and commuters surge past in both directions, one man "
        "breaking into a run.",
        "[Shot 2] The shot cuts to a tight two-shot of two commuters "
        "shouldering fast through the crowd, the camera tracking with them at "
        "large amplitude. A woman in a soaked raincoat with a clipped, urgent "
        "contralto (S2) turns her head without slowing and says: <d>[English] Do "
        "not stop, it is the last one.</d> Her lips close. Her companion, a man in "
        "his thirties with a breathless, higher tenor (S3), answers half a step "
        "behind her: <d>[English] I know, I know, go, go.</d> His lips close and "
        "he shoves his bag under one arm as they cut left around a column, "
        "{character} out of frame behind them, still at her guitar case.",
        "[Shot 3] The camera whip pans to a low wide shot of the "
        "platform edge as the doors open and the crowd compresses inward, an "
        "umbrella knocked from a commuter's hand skidding across the tiles. "
        "{character} (S1) keeps playing "
        "through it, her identity unchanged from the reference, and sings over "
        "the crowd: <|lyrics_start|><d>[English] Hold the door and hold your line."
        "</d><|lyrics_end|> Her lips close. The camera holds wide long enough "
        "to keep the tiled columns, the platform edge markings and the "
        "overhead signage of the reference setting continuously visible behind "
        "her while the crowd moves across the frame in both directions, coats "
        "and bags passing close to the lens without occluding her face.",
        "[Shot 4] The shot changes to a close shot inside the "
        "carriage looking out through the closing doors, the woman in the raincoat "
        "(S2) pressed against the glass, breathing hard, calling back to her companion, "
        "who was cut off by the crowd and is still on the platform outside the "
        "closing doors, {character} small at her guitar case beyond him: "
        "<d>[English] Get the next one and meet me at the"
        "</d><|cutoff|>",
    ],
    "kitchen": [
        "[Shot 1] Handheld, fast reframing, hard practical light off stainless "
        "steel. A medium-wide shot establishes {environment_beat}a restaurant line "
        "mid-service, four burners lit, steam crossing the lens, a ticket rail "
        "loaded above the pass. The ticket closest to camera reads "
        "\"TABLE 12 - 2 COVERS - FIRE\" in narrow black type on white "
        "thermal paper. <|caption_start|>TABLE 12 - 2 COVERS - FIRE"
        "<|caption_end|> {character}, with a hard, carrying baritone (S1), works "
        "the pass, preserving the face, hair, "
        "wardrobe and build established in the reference, slaps the rail and calls "
        "down the line: <d>[English] Two on twelve, fire it now.</d> His lips "
        "close and he snaps the ticket free with two fingers. The camera tracks "
        "right at large amplitude and fast speed past three cooks, one tossing a "
        "pan so the flame climbs above the rim, the youngest working the flat top, "
        "and a runner waiting at the end of the pass.",
        "[Shot 2] The shot cuts to a close shot of the young line cook "
        "with a light, quick soprano (S2) at the flat top, moving fast, who "
        "answers without looking up: <d>[English] Two on twelve, heard.</d> Her "
        "lips close, and she sings along under her breath with a radio on the "
        "shelf behind her: <|lyrics_start|><d>[English] Keep it moving, keep it "
        "hot.</d><|lyrics_end|> Her lips close as she flips two portions in one "
        "motion and the flame flares behind her shoulder.",
        "[Shot 3] The camera pushes in fast with large amplitude on "
        "the pass as two plates land side by side, the hands of {character}, the "
        "young cook and the pan-tossing cook entering frame from three directions, "
        "the young cook's thumb wiping a rim clean. {character} (S1) and the young "
        "cook (S2), leaning in from the flat top, overlap "
        "with no gap between them: <d>[English] Where is my second plate.</d> <d>[English] Behind "
        "you, behind you.</d> Both sets of lips close as {character} spins a plate "
        "into position. The camera stays low across the pass so the stainless "
        "surfaces, the loaded ticket rail and the lit burners of the reference "
        "setting remain continuously visible behind the hands, steam crossing "
        "the lens twice without hiding either face.",
        # Shot 4 ran 50 words against the other three at 81-107, and was
        # missing two of the things ref 5.2 asks every shot to establish:
        # camera movement, and current sound. Filling those took the scene's
        # `detailed_description` from 349 words to inside the guide's 350-500
        # band -- the beat is here because the shot was underspecified, not to
        # clear the number. `Pedestal Up` is base 4.3's table entry for this
        # move; "cranes up" is not in it.
        "[Shot 4] The shot changes to a low shot as the runner lifts "
        "both plates and turns for the door, the kitchen receding behind him in a "
        "blur of steam. The camera pedestals up with small amplitude at slow "
        "speed as he passes, holding the lit burners and the loaded ticket rail "
        "of the reference setting across the top of the frame while the ticket "
        "printer starts another run behind the pass and the pan-tossing cook sets "
        "a pan down hard on the flat top. {character} (S1) calls after him already reading the next "
        "ticket: <d>[English] And tell them the special is</d><|cutoff|>",
    ],
}

#: Soundscape and score per stress scene in ref form -- the same sound world as
#: the t2v version, since the reference changes who is in the shot rather than
#: what the room sounds like.
REF_SCENE_AUDIO = {
    "subway": ("Brake squeal rising and cutting out as a train settles, a dense "
               "crowd shuffling and coats brushing, a single guitar strummed "
               "hard over the noise, an umbrella skittering across tile, a "
               "two-tone door chime, and pneumatic doors sealing with a hard "
               "thump.", "N/A"),
    "kitchen": ("A ticket printer chattering in bursts, a metal rail slapped "
                "flat, pans ringing on a flat top with sharp oil crackle, a gas "
                "burner whumping as it catches, plates set down hard in quick "
                "succession, and a thin radio behind everything.", "N/A"),
}


#: The identity reference each scene arm wires, one `character` picture per
#: scene. Chosen to match what the scene's own text already says about the
#: person, because a reference that contradicts the description is an arm
#: testing two things at once:
#:
#: * `subway` calls the busker "her" in Shot 3 ("keeps playing through it, her
#:   identity unchanged"), and `subject_performer_stage` is a woman performer.
#: * `kitchen` gives the line cook at the flat top a "light, quick soprano
#:   (S2)" and makes `{character}` a DIFFERENT person working the pass, so
#:   this picks a face that cannot be confused with S2.
#:
#: Deliberately `character` only, with no `environment` role. The one kitchen
#: environment asset on the box is papercraft, and these scenes are
#: photorealistic live-action -- wiring it would put a style transfer inside an
#: arm that exists to test markers and description length. Adding an
#: environment arm later is a second entry, not an edit to this one.
SCENE_REF_IMAGES = {
    "subway": ("h3_refs/subject_performer_stage_662x1177.png",),
    "kitchen": ("h3_refs/face_young_man_glasses_1024x1024.png",),
}



def _scene_description(scene: str, image_roles, defs) -> str:
    """A stress scene's `detailed_description`, with the labels this arm wires.

    `{character}` resolves by ROLE, not by ordinal, for the same reason the
    establishing beat does: once roles are declared per socket the character
    can sit anywhere, and an arm whose first socket is a garment would
    otherwise have the busker played by a coat.

    **Refuses rather than under-cites.** Every defined `<Subject N>` has to
    appear in `detailed_description` (ref_en.md:231); a subject that carries a
    retention marker and is never mentioned asks the model to transfer
    something onto nothing, and `bench/preflight_graph.py` warns about it after
    the fact. A scene that cannot cite every role this arm defines is a
    mismatch between the scene and the arm, so it stops the build instead.
    """
    import re as _re
    char = _role_label(image_roles, "character") or "<Subject 1>"
    env = _env_label(image_roles)
    env_beat = f"{env}, which supplies the setting for the target video, and "
    body = "\n".join(sh.format(character=char,
                               environment_beat=(env_beat if env else ""))
                     for sh in REF_SCENE_SHOTS[scene])
    defined = sorted(set(_re.findall(r"<Subject \d+>", " ".join(defs))))
    missing = [lab for lab in defined if lab not in body]
    if missing:
        raise SystemExit(
            f"_ref_prompt: scene {scene!r} never cites {missing}, which this "
            f"arm defines. Either the arm wires a role the scene has no part "
            f"for, or the scene needs a beat for it -- do not ship a defined "
            f"subject the description never mentions.")
    return body


#: **The dialogue probe, and the one arm here built to be JUDGED rather than to
#: look good.** Rendered 2026-08-08 as `marker_arm_vendortokens`
#: (`internal/refs/marker_arm_vendortokens_api.json`, clips under the owner's
#: `Video/20260808-stock-vs-vendortokens/`) and kept because it worked.
#:
#: **It is no longer a verbatim reproduction of what was rendered, and this
#: comment said it was until 2026-08-28.** `d5be353` replaced "the camera
#: drifts a few degrees" with "shakes slightly" here and in the ref2va twin,
#: because the original is not in base guide 4.3's closed camera table --
#: a guide correction, made without the paired render the last line of this
#: comment asks for. Diff this constant against the api json before treating
#: any of it as the rendered configuration.
#:
#: What makes it a good test, as opposed to a good clip:
#:
#: * **Eight short lines instead of two long ones**, across three shots, so the
#:   clip carries seven speaker changes in fifteen seconds. Lip sync has to be
#:   right repeatedly and at speed; a model that drifts is caught on the next
#:   line rather than at the end.
#: * **The pacing is written, not hoped for**, and as of 2026-08-28 it is
#:   written ONLY in the body: "answers immediately" x2 and "says at once" x2,
#:   now joined by "answers at once" on Shot 1's fourth line. Those five cover
#:   all five within-shot line transitions, which is why the change below was
#:   safe to make.
#:
#:   **A soundscape sentence carried this until 2026-08-28** -- "two speaking
#:   voices ... trading short clipped lines with almost no gap between them",
#:   identical here and in the ref2va twin -- and it was dropped from both.
#:   Two reasons, and the first is the operative one. Base guide 4.6 scopes
#:   `overall_soundscape` to ambient sound, physical action sounds and
#:   NON-VERBAL human sounds (breathing, laughter, panting); two speaking
#:   voices is verbal human sound, the category that enumeration excludes by
#:   naming its complement. Ref guide 6 reaches the same place independently.
#:   Second, it was redundant: the ref2va twin says the same thing a third
#:   time in its `summary`, and the fifth body cue closes the one transition
#:   the body had left uncovered.
#:
#:   **What stood here as fact and was not one.** "Remove those and the same
#:   lines come out spaced and unjudgeable" was a belief, not a result -- no
#:   arm has ever been rendered without them, so nothing in `data/results/`
#:   speaks to it either way. It is recorded because it nearly blocked a
#:   guide-correct edit on the strength of sounding measured.
#: * **Every line is `<d>[English] ...</d>`**, which the prompt guide requires
#:   for all dialogue. The marker is the subject: if the tokenizer is not
#:   emitting 151669/151670 the model hears angle brackets and the word
#:   "English" as prose, and the tell is AUDIBLE -- it speaks them or slurs the
#:   line start. Being able to hear that is why this arm exists.
#: * **Two voices described by register** (measured female S1, lower gravelled
#:   male S2), so a swapped or blended speaker is obvious without a spectrogram.
#:
#: Do not "improve" it without rendering the result beside this one. That
#: instruction has now been crossed twice, both times for a guide correction
#: and both times disclosed here rather than quietly: `d5be353` for the camera
#: verb, and the 2026-08-28 soundscape drop above. **The arm has not been
#: re-rendered since either**, so the clips in
#: `Video/20260808-stock-vs-vendortokens/` are the old prompt's output and this
#: constant is not what produced them.
DIALOGUE_T2V_PROMPT = _bank_prompt("t2va_stairwell_dialogue")

#: The ref2va twin. **Same eight lines, same three shots, same cuts, same
#: pacing language** -- the only thing that changes is where the two people come
#: from, which is the axis this arm is for.
#:
#: The format changes with it and that is not cosmetic. t2v takes
#: `integrated_multimodal_description`; ref2va takes subject definitions,
#: retention markers and a shot list, and the external system prompts take
#: OPPOSITE corrections across that boundary -- so this is a rewrite into the
#: ref2va form, not the t2v string with pictures bolted on.
#:
#: The two references are deliberately far apart: an elderly man in a navy suit
#: against a brown studio backdrop, and a woman in a red dress in daylight. A
#: blended or swapped identity shows up in one frame instead of needing a crop.
#: Both `... is not present in the target video` lines are load-bearing -- each
#: still carries a background the stairwell must not inherit.
#:
#: **Subject definitions are BARE -- no `(Sx)` on the definition line.** The
#: speaker id belongs in the description, where the speech happens, and in an
#: `<Audio N>` definition when one maps to a subject. That is the guide's own
#: usage: its definitions read `<Subject 3> is the young blonde woman in
#: <Video 1>` while its description reads `<Subject 2> (S1) turns toward the
#: woman and says` (ref_en guide, lines 103 and 314-316). This prompt carried
#: `(S1)`/`(S2)` on the definition lines until 2026-08-26;
#: `bench/check_ref_prompt_labels.py` caught it, and the guide agreed with the
#: check rather than with the prompt.
DIALOGUE_REF2V_PROMPT = _bank_prompt("ref2va_stairwell_dialogue")


def _ref_prompt(*, images: bool | tuple[str, ...] = True,
                video=False, video_audio=False, audio=False,
                video_role="structure", audio_role="music", scene=None):
    """A ref2va prompt declaring EXACTLY the labels this arm wires, in the
    relationship it actually asks for.

    **The reference combination is mechanical; the relationship is the request.**
    Which records are appended decides which labels the tokenizer emits. What the
    prompt asks those labels to DO is a separate axis, and it is the one that
    changes the output. Every arm here used to be `structure` + `music`, the
    thinnest slice of what the guides describe.

    `video_role`, from official guide section 2.3, which names exactly three
    whole-video relationships plus the subject-sourcing rule in 2.1:

      edit       the source video for an edit. `partially_preserved`: keep the
                 framing, camera and timing, change what the prompt names.
                 **There is no mask socket on this node** -- the edit is
                 whole-frame regeneration conditioned on the source, so what
                 holds it together is `retention_analysis` saying precisely
                 what survives, not a painted region.
      continue   a continuation start point. The target begins where the
                 source ends.
      motion     motion transferred onto a DIFFERENT subject, via 2.1's
                 multi-asset subject ("appearance from <Picture 1>, walking
                 motion from <Video 1>") and the `attribute_transfer` marker.
                 Needs images, since something must receive the motion.
      structure  camera movement, cuts and rhythm only, at `weak_reference`.

    `audio_role`, from section 2.4:

      music      background-music style, at `reference`
      voice      a speaker's timbre and delivery, at `reference`, carrying the
                 `<Subject N> (Sx)` speaker id the guide requires
      copy       the track reused as the target's audio, at `fully_copy`

    Markers never cross sets: visual takes fully_preserved /
    partially_preserved / attribute_transfer / weak_reference (4.1), audio
    takes fully_copy / partially_copy / reference / weak_reference (4.2).

    **The result is returned from the bank, not from here** -- see
    `_composed_from_bank`. Every combination this function can reach that a
    graph actually asks for is a `prompt_bank/` entry, so a composed prompt
    is identifiable in a render record and gradeable by the same tool as
    every other, and a new combination fails the build until it is written
    down. What the composition decides is still what the text SAYS.
    """
    image_roles = _image_roles(images)
    defs, retention, shot = [], [], []
    audio_n = 0
    subject_from_video = video and not images

    if images and video and video_role == "swap":
        # Character replacement: the video is the PLATE and the image is the
        # new identity. Distinct from `edit` above, which keeps the person in
        # <Video 1> and changes what they wear -- here the person is what
        # changes and everything around them is what must not.
        #
        # The negative clauses are the whole technique and they are NOT in the
        # official guide, which never tells a reference what it does not
        # supply. They come from general prompting research, where the
        # reported failure is the model blending the two identities, or
        # dragging the image's lighting and background into the plate. Stated
        # as an untested hypothesis on purpose: this arm exists to find out
        # whether the negatives earn their tokens, and h3_ref_video_image_edit
        # is the twin to read it against.
        defs.append(
            "<Subject 1> is the character whose complete visual identity -- face, facial structure, eyes, skin tone, hair style and colour, body proportions, and overall appearance -- comes exclusively from <Picture 1>. Their body motion, posture, gestures, head movements, timing, and physical performance come from the original character in <Video 1>.")
        defs.append(
            "<Picture 1> supplies subject identity only. It does not supply lighting, exposure, colour grade, background, camera angle, pose, framing, or scene composition.")
        retention.append(
            "<Subject 1> (appears in [Shot 1]): fully_preserved - facial structure, identity, hair, and appearance from <Picture 1> are retained.")
    elif images and video and video_role == "edit":
        # The combination worth starting from for an edit: the VIDEO is the
        # source being altered and the IMAGE is what gets put into it. Without
        # the image the prompt has to describe the insert in words, which is
        # exactly the part a reference image is better at than prose.
        defs.append(
            "<Subject 1> is the person in <Video 1>, whose face, build, and position in frame are kept in the target video.")
        defs.append(
            "<Subject 2> is the garment shown in <Picture 1>, which replaces the one <Subject 1> wears in <Video 1>.")
        defs.append(
            "<Subject 3> is the environment in <Picture 2>, which replaces the background of <Video 1> while the camera move is kept.")
        retention.append(
            "<Subject 1> (appears in [Shot 1]): partially_preserved - face, build, posture, and motion are retained from <Video 1>; the garment and the background change.")
        retention.append(
            "<Subject 2> (appears in [Shot 1]): attribute_transfer - the garment from <Picture 1> replaces the original on <Subject 1>.")
        retention.append(
            "<Subject 3> (appears in [Shot 1]): fully_preserved - the visual setting comes from <Picture 2>.")
    elif images:
        if video and video_role == "motion":
            # 2.1: one subject, two assets, each named for what it provides.
            defs.append(
                "<Subject 1> is the person whose appearance comes from <Picture 1> and whose walking motion comes from <Video 1>.")
            defs.append(
                "<Subject 2> is the environment in <Picture 2>, which provides the setting for the target video.")
            # 4.1: attribute_transfer means "referenced characteristics are
            # transferred to a DIFFERENT identifiable target subject", so it
            # belongs on the source giving the trait away -- <Video 1> below.
            # On the recipient it reads as asking for this subject's own
            # appearance to move onto somebody else, the opposite request.
            retention.append(
                "<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair, and clothing are retained from <Picture 1>.")
            retention.append(
                "<Subject 2> (appears in [Shot 1]): fully_preserved - the visual setting is retained.")
        else:
            # One line per wired socket, in socket order, from the role the
            # graph declared. `images=True` resolves to
            # ("character", "environment"), whose prose is byte-identical to
            # what this branch hard-coded before 2026-08-16 -- so every
            # existing graph regenerates unchanged, which is checked rather
            # than asserted (see the snapshot control in the commit).
            for i, role in enumerate(image_roles, start=1):
                line, ret = _IMAGE_ROLE_PROSE[role]
                defs.append(line.format(i=i))
                retention.append(ret.format(i=i))
    elif subject_from_video:
        if video_role == "edit":
            defs.append(
                "<Subject 1> is the person in <Video 1>, whose face, build, and position in frame are kept in the target video.")
            defs.append(
                "<Subject 2> is a bright red waxed-cotton jacket that replaces the garment <Subject 1> wears in <Video 1>.")
            retention.append(
                "<Subject 1> (appears in [Shot 1]): partially_preserved - face, build, posture, and motion are retained from <Video 1>; the garment changes.")
            retention.append(
                "<Subject 2> (appears in [Shot 1]): attribute_transfer - the red jacket replaces the original garment on <Subject 1>.")
        else:
            defs.append(
                "<Subject 1> is the person in <Video 1>, whose face, hair, and clothing are carried into the target video.")
            retention.append(
                "<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair, and clothing are retained from <Video 1>.")

    if video_audio:
        audio_n += 1
        if audio_role == "copy":
            defs.append(f"<Audio {audio_n}> is the synchronized audio track of <Video 1> and is reused in the target video.")
            retention.append(f"<Audio {audio_n}>: fully_copy - <Audio {audio_n}> is reused 1:1 as the target video's complete final audio track.")
        else:
            defs.append(f"<Audio {audio_n}> is the synchronized audio track of <Video 1> and is reused in the target video.")
            retention.append(f"<Audio {audio_n}>: partially_copy - the ambience of <Audio {audio_n}> is kept under the new scene.")

    if video:
        role_def = {
            "swap": "<Video 1> is the source video for the target video edit. It supplies the camera path, framing, background, environment, lighting, composition, action timing, and the original character's body motion. It does not supply the face or identity.",
            "edit": "<Video 1> is the source video for the target video edit.",
            "continue": "<Video 1> is the source video the target video continues from, beginning at its final frame.",
            "motion": "<Video 1> is the source of the walking motion transferred to <Subject 1>; its own scene is not reused.",
            "structure": "<Video 1> is the source video whose camera movement the target video follows.",  # NOT "cutting rhythm": see role_ret below
        }[video_role]
        role_ret = {
            "swap": "<Video 1> (environment and motion): partially_preserved - the setting, lighting, and camera composition are retained, and the original character's actions are transferred to <Subject 1>.",
            "edit": "<Video 1> (source video for the edit): partially_preserved - framing, camera movement, and shot timing are kept; only what is named above changes.",
            "continue": "<Video 1> (continuation source): partially_preserved - scene, lighting, and subject position continue from its final state.",
            "motion": "<Video 1> (motion source): attribute_transfer - only the gait and its timing are taken; the scene and the person are not.",
            # Was "(cut and pacing structure) ... only the pacing" until
            # 2026-08-16, which asked for something the prompt did not
            # contain: every ref arm is a SINGLE shot whose summary says
            # "a single continuous shot", so a cut-structure reference had
            # no cuts to follow. Five graphs shipped that contradiction.
            # Narrowed to what the arm actually asks for. If these arms ever
            # gain a shot timeline, the cut language can come back with it.
            "structure": "<Video 1> (camera movement): weak_reference - only the path and pacing of the camera move is followed; its scene and cutting are not.",
        }[video_role]
        defs.append(role_def)
        retention.append(role_ret)

    if audio:
        audio_n += 1
        if audio_role == "voice":
            # 2.4 requires the target speaker's global id, not a new number.
            who = "<Subject 1>" if (images or subject_from_video) else "the speaker"
            defs.append(f"<Audio {audio_n}> is the voice-timbre reference for {who} (S1).")
            retention.append(f"<Audio {audio_n}>: reference - only timbre and delivery are referenced, the signal is not copied.")
        elif audio_role == "copy":
            defs.append(f"<Audio {audio_n}> is the audio asset reused as the target video's audio track.")
            retention.append(f"<Audio {audio_n}>: fully_copy - reused 1:1 as the target video's complete final audio track.")
        else:
            defs.append(f"<Audio {audio_n}> is a standalone music reference whose tempo and instrumentation the target video's score follows.")
            retention.append(f"<Audio {audio_n}>: reference - only tempo and instrumentation are referenced, the signal is not copied.")

    # The shot text has to cite each label where its relationship is active
    # (guide 5.3), not merely mention it once in the definitions.
    if video and video_role == "swap":
        # Environment first, then the swap. The ordering is the point: naming
        # the plate before the replacement is what the technique claims keeps
        # the image's own scene from leaking into it.
        shot.append("The scene maintains the exact environmental details, lighting, and composition of <Video 1>.")
        shot.append("Within this space, <Subject 1> performs the exact movements and actions of the original character from <Video 1>, executing every gesture, step, and head turn frame for frame, while the face, hair, and build stay those defined by <Picture 1>.")
    elif video and video_role == "edit":
        shot.append("The shot reproduces <Video 1> frame for frame in framing, camera movement, and timing.")
        if images:
            shot.append("<Subject 1> keeps their face, build, posture, and every step of their motion, but now wears <Subject 2> and moves through <Subject 3> instead of the original background.")
        elif subject_from_video:
            shot.append("<Subject 1> keeps their face, build, posture, and every step of their motion, but now wears <Subject 2>, whose waxed cotton catches the light differently as they turn.")
        else:
            shot.append("<Subject 1> keeps their position and motion while the wardrobe named above changes.")
    elif video and video_role == "continue":
        shot.append("The shot begins exactly where <Video 1> ends, on the same framing and lighting, and carries the motion forward without a cut.")
        shot.append("<Subject 1> continues walking out of frame to the right as the camera holds.")
    elif video and video_role == "motion":
        shot.append("A medium shot establishes <Subject 2>, then <Subject 1> enters from the left, walking with the gait and timing taken from <Video 1>.")
        shot.append("The camera trucks right with small amplitude at slow speed.")
    else:
        if images:
            # The establishing beat needs the ENVIRONMENT subject, which is not
            # always <Subject 2> once roles are declared per socket. Resolving
            # it by role rather than by ordinal is what stops a three-reference
            # arm reading "a medium shot establishes <the garment>".
            # Every DEFINED subject has to be cited in detailed_description --
            # `check_ref_prompt_labels` enforces it, and it is right to: a
            # subject that carries a retention marker and never appears in the
            # shot is asking the model to transfer something onto nothing.
            # The first version of the role work defined a garment, gave it
            # `attribute_transfer`, and never put it in the shot; the check
            # caught it the first time a graph exercised the path.
            env = _env_label(image_roles)
            worn = _role_label(image_roles, "garment")
            enters = (f"<Subject 1> enters from the left{f' wearing {worn}' if worn else ''}"
                      " and stops at the center of the frame.")
            shot.append(f"A medium shot establishes {env}, then {enters}" if env
                        else f"A medium shot frames the scene, then {enters}")
            # Anything with no scripted beat of its own still has to appear.
            for n, role in enumerate(image_roles, start=1):
                if role in ("character", "environment", "garment"):
                    continue
                shot.append(f"<Subject {n}> is visible in the shot.")
        elif subject_from_video:
            shot.append("A medium shot frames <Subject 1>, who enters from the left and stops at the center of the frame.")
        else:
            shot.append("A medium shot establishes a quiet interior, and a figure enters from the left and stops at the center of the frame.")
        shot.append("The camera trucks right with small amplitude at slow speed"
                    + (", holding the unhurried pace of <Video 1>." if video else "."))

    summary = {
        "swap": "The target video is an edited version of <Video 1>, replacing its original character with <Subject 1> from <Picture 1> while preserving the camera movement, environment, and audio",
        "edit": "The target video is an edited version of <Video 1>, keeping its framing and motion while replacing what the retention analysis names",
        "continue": "The target video continues <Video 1> from its final frame, without a cut",
        "motion": "The target video places <Subject 1> inside <Subject 2>, carrying the walking motion of <Video 1>",
        "structure": ((f"The target video places <Subject 1> inside {_env_label(image_roles)} for a single continuous shot"
                       if _env_label(image_roles) else
                       "The target video places <Subject 1> in a single continuous shot")
                      if images else "The target video places <Subject 1> in a single continuous shot"),
    }[video_role if video else "structure"]
    if not video and not images:
        summary = "The target video is a single continuous shot"
    if audio:
        summary += (f", with the voice of <Audio {audio_n}>" if audio_role == "voice"
                    else f", scored after <Audio {audio_n}>")

    # Guide 6: "Write complete dialogue and lyrics only inside `<d>` in
    # `detailed_description`; do not repeat them in these two sections."
    # The line therefore lives in the shot, and `overall_soundscape` states
    # only the relationship for its audible layer (guide 6, same paragraph).
    if audio and audio_role == "voice":
        who = "<Subject 1>" if (images or subject_from_video) else "A figure"
        shot.append(
            f"{who} (S1) turns toward the camera and says, in the clear timbre "
            f"referenced from <Audio {audio_n}>, "
            "<d>[English] I thought you would have gone by now.</d>")

    # one generic line for the pack, held beside the Masked Prompt node's sentences, which write it too
    soundscape = _prompts._masked_text().AMBIENCE
    if video_audio:
        soundscape = "The ambience of <Audio 1> continues under the shot."
    if audio and audio_role == "voice":
        soundscape += (f" The vocal timbre of <Audio {audio_n}> is referenced for the "
                       "speaking voice, and its signal is not copied.")

    music = "N/A"
    if audio and audio_role == "music":
        music = f"A slow instrumental score follows the tempo and instrumentation of <Audio {audio_n}>."

    # ref guide section 3's task-type vocabulary (ref_en has no 3.2; base_en's 3.2 is FL2VA). This is NOT cosmetic: it is the only
    # place the prompt states what relationship the references stand in, and
    # every arm shipped `[reference generation]` regardless of role, which
    # collapsed the exact axis these arms exist to vary.
    #
    # ref section 3 is explicit that presence does not imply a type -- "if a reference
    # video provides only camera movement, cuts, or rhythm, it normally
    # belongs to `reference generation`" -- so motion and structure stay
    # reference generation and only edit/continue get their own type.
    types = []
    if video and video_role in ("edit", "swap"):
        # A character swap IS a direct modification of the source video, so
        # ref section 3 puts it here and not under `reference generation`. Community
        # write-ups of this scenario often stop at a bare `[video editing]`;
        # 3.2 is explicit that reused audible audio adds `audio reuse` too,
        # which the block below supplies.
        types.append("video editing")
    elif video and video_role == "continue":
        types.append("video continuation")
    if images or (video and video_role in ("motion", "structure")):
        types.append("reference generation")
    # 4.2's markers decide the audio type: fully_copy/partially_copy are a
    # reuse of the signal, `reference` is not. Ref section 3: "when editing a source
    # video, use `audio reuse` as well if its original audio remains audible."
    if video_audio or (audio and audio_role == "copy"):
        types.append("audio reuse")
    if audio and audio_role in ("voice", "music"):
        types.append("audio reference")
    if not types:
        types.append("reference generation")

    return _composed_from_bank("\n".join([
        "subject_definitions:", *defs, "",
        "summary:", f"[{' + '.join(types)}] " + summary + ".", "",
        "retention_analysis:", *retention, "",
        "detailed_description:",
        "The target video is in a cinematic live-action style.",
        # A scene replaces the one-shot establishing beat the role tables
        # build, and brings its own sound world with it -- a reference changes
        # WHO is in the shot, not what the room sounds like. The role
        # machinery above still owns subject_definitions, the summary and the
        # retention analysis, which is the half that has to match the sockets.
        (_scene_description(scene, image_roles, defs) if scene
         else "[Shot 1] " + " ".join(shot)), "",
        "overall_soundscape:",
        REF_SCENE_AUDIO[scene][0] if scene else soundscape, "",
        "non_diegetic_music:",
        REF_SCENE_AUDIO[scene][1] if scene else music,
    ]))


# --------------------------------------------------------------------------
_PKG_NAME = Path(__file__).resolve().parent.parent.name

# Static validation against /object_info
# --------------------------------------------------------------------------

def object_info_is_stale(oi: dict, source: str):
    """(verdict, details) for whether the served schema matches the code on disk.

    **Why the generator has to ask this itself.** Its report reads "validated N
    graphs against object_info: ok", and on 2026-08-22 that line printed while
    the running ComfyUI predated a schema change made minutes earlier -- so the
    graphs were validated against a schema that did not include a new input,
    and 34 of them turned out to disagree the moment the server was restarted.
    A green line that cannot distinguish "agrees with the current code" from
    "agrees with a stale server" teaches you to trust the wrong thing.

    Compares the input NAMES `/object_info` serves for each of this pack's
    nodes against the names their `define_schema` declares right now. Names
    only: types and defaults are `bench/check_schema_defaults.py`'s job, and
    this is a staleness signal rather than a second schema validator.

    Four verdicts, and the last two exist because the first version of this
    function had only two. It returned "matches" whenever the pack failed to
    import -- so a syntax error in a node file, which is one of the ways the
    server ends up stale in the first place, produced a clean green line.
    Found 2026-08-22 by a deliberate violation that broke a node's schema:
    the run reported ok because the import raised and the failure was
    swallowed. **Green because it could not look is the failure this repo
    names most often, and it went straight back in.**

      "matches"  compared, the server serves what the code declares
      "stale"    compared, they disagree; details say how
      "skipped"  a cached --object-info file, with no live server behind it,
                 so staleness is not a question that has an answer
      "blind"    the pack could not be imported or exposes no nodes, so
                 NOTHING was compared. Never report this as ok.
    """
    if not source.startswith("http"):
        return "skipped", ["--object-info is a cached file, so there is no "
                           "live server whose staleness could be checked"]
    try:
        import importlib
        # custom_nodes/ on the path so the pack resolves by its directory name,
        # which carries hyphens and is therefore not an importable identifier.
        _parent = str(Path(__file__).resolve().parents[2])
        if _parent not in sys.path:
            sys.path.insert(0, _parent)
        pkg = importlib.import_module(_PKG_NAME)
    except Exception as exc:
        return "blind", [f"could not import {_PKG_NAME}: "
                         f"{type(exc).__name__}: {exc}"]
    ext = getattr(pkg, "comfy_entrypoint", None) or getattr(pkg, "NODES_LIST", None)
    if ext is None:
        return "blind", [f"{_PKG_NAME} exposes neither comfy_entrypoint nor "
                         f"NODES_LIST, so its nodes cannot be enumerated"]
    try:
        import asyncio, inspect
        val = ext() if callable(ext) else ext
        if inspect.iscoroutine(val):
            val = asyncio.run(val)
        nodes = val.get_node_list() if hasattr(val, "get_node_list") else val
        if inspect.iscoroutine(nodes):
            nodes = asyncio.run(nodes)
    except Exception as exc:
        return "blind", [f"could not enumerate this pack's nodes: "
                         f"{type(exc).__name__}: {exc}"]
    if not nodes:
        return "blind", ["this pack registered no nodes, so nothing was "
                         "compared against the server"]

    out = []
    compared = 0
    for node in nodes:
        try:
            schema = node.define_schema()
            nid = schema.node_id
            declared = {i.id for i in schema.inputs}
        except Exception as exc:
            out.append(f"{getattr(node, '__name__', node)}: define_schema "
                       f"raised, so it could not be compared: "
                       f"{type(exc).__name__}: {exc}")
            continue
        compared += 1
        served_entry = oi.get(nid)
        if served_entry is None:
            out.append(f"{nid}: this pack registers it, the server does not "
                       f"serve it -- the server has not loaded this code")
            continue
        served = set()
        for section in ("required", "optional"):
            served |= set((served_entry.get("input") or {}).get(section, {}))
        if declared - served:
            out.append(f"{nid}: code declares {sorted(declared - served)}, "
                       f"the server does not serve them")
        if served - declared:
            out.append(f"{nid}: the server serves {sorted(served - declared)}, "
                       f"the code no longer declares them")
    if compared == 0:
        return "blind", ["no node's schema could be read, so nothing was "
                         "compared"] + out
    if out:
        return "stale", out
    return "matches", [f"{compared} node schema(s) match the served schema"]


def load_object_info(source: str) -> dict:
    if source.startswith("http"):
        with urllib.request.urlopen(source.rstrip("/") + "/object_info", timeout=60) as r:
            return json.loads(r.read())
    return json.loads(Path(source).read_text())


#: Inputs that name a file in the server's input or output folder. Their combo
#: lists are a listing of that folder on the day `/object_info` was read, so
#: they say what is on one box, not whether a graph is right.
_FILE_INPUTS = {("LoadImage", "image"), ("LoadAudio", "audio"),
                ("VHS_LoadVideoFFmpeg", "video"), ("LoadLatent", "latent")}


def _names_a_file(class_type: str, name: str) -> bool:
    """True for an input whose value is a file name, which this validator does not hold to a folder listing.

    **A graph's file inputs are placeholders: which file sits in the input
    folder is the box's state, not the graph's.** Until 2026-11-11 a bare file
    name had to be in the server's combo list. That day the owner cleared the
    old placeholder stills, video and track out of the input folder, and every
    graph that named one failed validation, so the generator wrote nothing, for
    any graph, though no graph had changed. The owner suggested taking file inputs
    out of this check, and that is what this does.

    The rule before it was already half of this one. `LoadImage` fills its
    combo from a non-recursive listing of the input folder
    (`ComfyUI/nodes.py`, `LoadImage.INPUT_TYPES`), so a file in a subfolder
    never appears in `/object_info`, while the node's own `VALIDATE_INPUTS`
    (`folder_paths.exists_annotated_filepath`) accepts it and ComfyUI's
    executor skips its combo check for an input the node validates itself
    (read 2026-08-16). So a value with a subfolder was let through here from
    then on; now every value is.

    What is given up: a mistyped file name in a constant no longer fails the
    build. It fails where a missing file always did, at the server when the
    graph is queued, and `unlisted_input_files` names every file the server
    does not list so the build still says so, as a note. The value still has
    to be a name: a non-empty string (`validate_api`).
    """
    return (class_type, name) in _FILE_INPUTS


def unlisted_input_files(graph: dict, oi: dict) -> list[str]:
    """The file names a graph's file inputs carry that the server's listing does not offer.

    A note for the build's last lines, never an error. A name with a subfolder
    is left out: the listing cannot see into subfolders, so its absence says
    nothing.
    """
    missing = []
    for node in graph.values():
        ct = node.get("class_type")
        spec = oi.get(ct, {}).get("input", {})
        for name, val in node.get("inputs", {}).items():
            if not _names_a_file(ct, name) or not isinstance(val, str) or "/" in val:
                continue
            entry = spec.get("required", {}).get(name) or spec.get("optional", {}).get(name)
            opts = _combo_options(entry) if entry else None
            if opts is not None and val not in opts:
                missing.append(val)
    return missing


def _combo_options(spec):
    """Combo option lists come in two shapes across ComfyUI node versions."""
    t = spec[0]
    if isinstance(t, list):
        return t
    if t == "COMBO":
        return (spec[1] or {}).get("options")
    return None


def core_sol_defaults_drift(oi: dict) -> list[str]:
    """Where `h3_config.SOL_CORE_DEFAULTS` disagrees with core's served defaults.

    The core-node probe renders ComfyUI's `BlockSparseAttention` AS CORE SHIPS
    IT, so its inputs must be the node's own schema defaults. The constant is a
    copy of those, and this is what stops the copy going quiet when a core
    release moves one: every validating build reads the defaults back out of
    /object_info and compares. The DynamicCombo branch's own inputs
    (`selection.tau`) are read from the option the constant selects.
    """
    node = oi.get(SOL_CORE_NODE)
    if node is None:
        return [f"{SOL_CORE_NODE} is not served, so the core-node probe cannot run here"]
    spec = node.get("input") or {}
    inputs = dict(spec.get("required") or {}) | dict(spec.get("optional") or {})
    served: dict = {}
    for name, s in inputs.items():
        meta = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
        if s[0] == "COMFY_DYNAMICCOMBO_V3":
            want = SOL_CORE_DEFAULTS.get(name)
            opt = next((o for o in meta.get("options", []) if o.get("key") == want), None)
            if opt is None:
                continue
            served[name] = want
            branch = opt.get("inputs") or {}
            for sub, ss in (dict(branch.get("required") or {})
                            | dict(branch.get("optional") or {})).items():
                sub_meta = ss[1] if len(ss) > 1 and isinstance(ss[1], dict) else {}
                if "default" in sub_meta:
                    served[f"{name}.{sub}"] = sub_meta["default"]
        elif "default" in meta:
            served[name] = meta["default"]
    missing = object()
    return [f"{SOL_CORE_NODE}.{k}: h3_config.SOL_CORE_DEFAULTS has {v!r}, the server "
            f"serves {served.get(k, '<no default>')!r}"
            for k, v in SOL_CORE_DEFAULTS.items() if served.get(k, missing) != v]


def validate_api(graph: dict, oi: dict, label: str) -> list[str]:
    errs = []

    def e(msg):
        errs.append(f"{label}: {msg}")

    for nid, node in graph.items():
        ct = node["class_type"]
        if ct not in oi:
            e(f"node {nid}: unknown class_type {ct!r}")
            continue
        spec = oi[ct]["input"]
        req = spec.get("required") or {}
        opt = spec.get("optional") or {}
        known = dict(req) | dict(opt)
        # Autogrow inputs are declared once but addressed as
        # "<input>.<prefix><i>" (TemplatePrefix) or "<input>.<name>" (TemplateNames);
        # expand the legal names.
        for name, s in list(known.items()):
            if s[0] != "COMFY_AUTOGROW_V3":
                continue
            tpl = (s[1] or {}).get("template") or {}
            inner = tpl.get("input") or {}
            inner_spec = next(iter((inner.get("required") or inner.get("optional") or {}).values()), None)
            if "names" in tpl:
                for child_name in tpl["names"]:
                    known[f"{name}.{child_name}"] = inner_spec
            else:
                for i in range(tpl.get("max", 0)):
                    known[f"{name}.{tpl['prefix']}{i}"] = inner_spec

        # Format-dependent widgets. VHS_VideoCombine declares `format` as a
        # combo whose spec carries a per-format widget list (pix_fmt, crf,
        # save_metadata, ...), and reads those from **kwargs at run time --
        # `apply_format_widgets` warns and substitutes a default for any it
        # does not find. They are real inputs that /object_info does not
        # declare as inputs, so a plain known-name check calls every one of
        # them unknown. Third false-positive class this validator has had, all
        # the same shape: a node whose input set is not fully static.
        for parent, spec in list(req.items()) + list(opt.items()):
            meta = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            for widgets in (meta.get("formats") or {}).values():
                for w in widgets:
                    if isinstance(w, list) and w and isinstance(w[0], str):
                        known.setdefault(w[0], None)
            # A DynamicCombo declares each option's inputs nested under
            # `options` rather than as top-level inputs, and the API prompt
            # addresses them by their DOTTED path: `shape.wide_resolution`.
            #
            # This registered the BARE name until 2026-08-13, on the belief
            # that "the API prompt carries them flat for ComfyUI to re-nest".
            # It does not. ComfyUI's executor rejects the flat spelling with
            # `required_input_missing` naming `shape.wide_resolution`, so this
            # validator was passing graphs the server refuses -- every API
            # graph in the repo, for as long as the Resolution node has been
            # wired into them. A validator that accepts what the server
            # rejects is worse than no validator: it is a green light for a
            # graph that cannot run. Caught by `bench/smoke_h3.py` against a
            # live server, which is the only thing here that actually submits.
            #
            # A member of the option the graph selects is graded against its
            # own spec, so `extent.seconds` and `size_policy.*` get the type,
            # option and range checks a top-level input gets. Until 2026-09-14
            # every member was registered with no spec and graded on nothing.
            # A member of an option not selected stays known and ungraded.
            chosen = node["inputs"].get(parent)
            for option in (meta.get("options") or []):
                inner = (option.get("inputs") or {}) if isinstance(option, dict) else {}
                selected = isinstance(option, dict) and option.get("key") == chosen
                for section in ("required", "optional"):
                    for name, inner_spec in (inner.get(section) or {}).items():
                        if selected:
                            known[f"{parent}.{name}"] = inner_spec
                        else:
                            known.setdefault(f"{parent}.{name}", None)

        given = node["inputs"]
        # A DynamicCombo member must come after its parent in `inputs`: the
        # editor rebuilds every member when it sets the parent, so a member set
        # first is dropped when the file is loaded. Read from the frontend's
        # `core/graph/widgets/dynamicWidgets.ts` (comfyui_frontend_package
        # 1.52.7), not measured. Autogrow sockets are a different mechanism.
        earlier = set()
        for name in given:
            parent = name.split(".", 1)[0]
            if ("." in name and parent not in earlier
                    and (known.get(parent) or [None])[0] != "COMFY_AUTOGROW_V3"):
                e(f"node {nid} ({ct}): {name!r} comes before its parent {parent!r}, "
                  f"which the editor drops on load")
            earlier.add(name)
        for name in req:
            if req[name][0] == "COMFY_AUTOGROW_V3":
                continue
            if name not in given:
                e(f"node {nid} ({ct}): missing required input {name!r}")
        for name, val in given.items():
            if name not in known:
                e(f"node {nid} ({ct}): unknown input {name!r}")
                continue
            s = known[name]
            if isinstance(val, list):  # a link
                src, slot = val
                if src not in graph:
                    e(f"node {nid} ({ct}).{name}: links to missing node {src!r}")
                    continue
                souts = oi[graph[src]["class_type"]]["output"]
                if slot >= len(souts):
                    e(f"node {nid} ({ct}).{name}: output slot {slot} out of range "
                      f"on node {src} ({graph[src]['class_type']})")
                    continue
                got = souts[slot]
                want = s[0] if s else None
                got_name = got if isinstance(got, str) else "COMBO"
                allowed_wants = {w.strip() for w in want.split(",")} if isinstance(want, str) else set()
                if want and isinstance(want, str) and "*" not in allowed_wants and got_name not in allowed_wants:
                    e(f"node {nid} ({ct}).{name}: type {got_name} from node {src} "
                      f"does not match {want}")
                continue
            if s is None:
                continue
            # The value's type, as the input's widget holds it. The executor
            # casts a `True` into an INT without a word, so only this refuses
            # it. As lenient as the UI validator it replaces: a FLOAT takes an int.
            meta = s[1] if len(s) > 1 and isinstance(s[1], dict) else {}
            want = s[0] if isinstance(s[0], str) else "COMBO"
            opts = _combo_options(s)
            if want == "COMBO" and meta.get("multiselect"):
                # ComfyUI's API executor (`execution.py`) wraps MultiSelect list widgets in
                # `{"__value__": [...]}` because bare `[src, slot]` lists represent node links.
                if not (
                    isinstance(val, dict)
                    and set(val) == {"__value__"}
                    and isinstance(val["__value__"], list)
                    and all(isinstance(v, (str, int, float, bool)) for v in val["__value__"])
                ):
                    e(f"node {nid} ({ct}).{name}: {val!r} is not a multiselect COMBO {{\"__value__\": [...]}} value")
                    continue
                if opts is not None:
                    bad_items = [v for v in val["__value__"] if v not in opts]
                    if bad_items:
                        e(f"node {nid} ({ct}).{name}: {bad_items!r} not in available options")
                continue
            fits = {"BOOLEAN": isinstance(val, bool),
                    "INT": isinstance(val, int) and not isinstance(val, bool),
                    "FLOAT": isinstance(val, (int, float)) and not isinstance(val, bool),
                    "STRING": isinstance(val, str),
                    "COMBO": isinstance(val, (str, int, float, bool))}.get(want, True)
            if not fits:
                e(f"node {nid} ({ct}).{name}: {val!r} is not a {want} value")
                continue
            if _names_a_file(ct, name) and not (isinstance(val, str) and val.strip()):
                e(f"node {nid} ({ct}).{name}: {val!r} is not a file name")
                continue
            if opts is not None and val not in opts and not _names_a_file(ct, name):
                e(f"node {nid} ({ct}).{name}: {val!r} is not an available option")
                continue
            if s[0] in ("INT", "FLOAT") and isinstance(val, (int, float)):
                if "min" in meta and val < meta["min"]:
                    e(f"node {nid} ({ct}).{name}: {val} below min {meta['min']}")
                if "max" in meta and val > meta["max"]:
                    e(f"node {nid} ({ct}).{name}: {val} above max {meta['max']}")

        # H3-specific: frame count is snapped up to 17k+5 by the node, so an
        # off-grid `length` silently renders a different duration than asked.
        if ct in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo",
                  "MiniMaxH3Conditioning", "MiniMaxH3ReferenceConditioning",
                  "EmptyMiniMaxH3LatentAV"):
            ln = given.get("length")
            if isinstance(ln, int) and ln % 17 != 5:
                e(f"node {nid} ({ct}): length {ln} is off the 17k+5 grid; "
                  f"the node will snap it up to {ln + (5 - ln % 17) % 17}")

    # The mistake this whole file exists to prevent.
    #
    # A two-stage split legitimately has TWO model paths -- that is the point
    # of it -- so the invariant becomes: at most one source per stage, and a
    # second source is only allowed when SplitSigmas is actually present. That
    # keeps the check able to fail: without the SplitSigmas condition, adding a
    # stray second model path to an ordinary graph would now pass.
    split_nodes = [nid for nid, n in graph.items()
                   if n["class_type"] == "SplitSigmas"]
    # An audio-only refine pass (audio_refine.py) is a second sampler with its
    # own model path by design. Its scheduler and guider must agree with EACH
    # OTHER, and are taken out of the main pass's pool; anything else reading a
    # third source still fails below.
    refine_ids = set(refine_scheduler_ids(graph))
    for n in graph.values():
        if (n["class_type"] == "SamplerCustomAdvanced"
                and isinstance(n["inputs"].get("sigmas"), list)
                and str(n["inputs"]["sigmas"][0]) in refine_ids):
            sid, gid = str(n["inputs"]["sigmas"][0]), str(n["inputs"]["guider"][0])
            pair = {tuple(graph[x]["inputs"]["model"]) for x in (sid, gid)}
            if len(pair) != 1:
                e(f"refine pass: scheduler {sid} and guider {gid} read MODEL from "
                  f"different sources {pair}")
            refine_ids.add(gid)
    # A step-switch second pass (docs/archive/2026-09-26_distill_routing.md;
    # the generator's route was retired on 2026-11-04, and the exemption stays
    # for a graph built by hand) is also a second sampler on its own model by design. Recognised by structure, not by name, so the
    # exemption stays narrow: no added noise (DisableNoise), its own
    # ManualSigmas, and its latent is another sampler's output.
    for n in graph.values():
        if n["class_type"] != "SamplerCustomAdvanced":
            continue
        noise, li, sig, gd = (n["inputs"].get(k) for k in ("noise", "latent_image", "sigmas", "guider"))
        if (all(isinstance(x, list) for x in (noise, li, sig, gd))
                and graph[str(noise[0])]["class_type"] == "DisableNoise"
                and graph[str(li[0])]["class_type"] == "SamplerCustomAdvanced"
                and graph[str(sig[0])]["class_type"] == "ManualSigmas"):
            refine_ids.add(str(gd[0]))
    # A same-seed side-by-side Split-A/B comparison (`MiniMaxH3DirectorHUD` with
    # `hud_layout == "split_ab_card"` and `baseline_images` fed from a twin
    # `VAEDecode -> SamplerCustomAdvanced` sharing the primary sampler's exact
    # `noise`, `sigmas`, and `latent_image`) legitimately runs a second `BasicGuider`
    # on the baseline steering branch.
    for n in graph.values():
        if n["class_type"] != "MiniMaxH3DirectorHUD":
            continue
        bi = n["inputs"].get("baseline_images")
        if (
            n["inputs"].get("hud_layout") == "split_ab_card"
            and isinstance(bi, list)
            and str(bi[0]) in graph
            and graph[str(bi[0])]["class_type"] == "VAEDecode"
        ):
            bsmp_ref = graph[str(bi[0])]["inputs"].get("samples")
            if (
                isinstance(bsmp_ref, list)
                and str(bsmp_ref[0]) in graph
                and graph[str(bsmp_ref[0])]["class_type"] == "SamplerCustomAdvanced"
                and "10" in graph
            ):
                bsmp = graph[str(bsmp_ref[0])]["inputs"]
                psmp = graph["10"]["inputs"]
                if (
                    bsmp.get("noise") == psmp.get("noise")
                    and bsmp.get("sigmas") == psmp.get("sigmas")
                    and bsmp.get("latent_image") == psmp.get("latent_image")
                    and isinstance(bsmp.get("guider"), list)
                ):
                    refine_ids.add(str(bsmp["guider"][0]))

    consumers = [(nid, n) for nid, n in graph.items()
                 if n["class_type"] in ("BasicScheduler", "BasicGuider")
                 and nid not in refine_ids]
    srcs = {tuple(n["inputs"]["model"]) for _, n in consumers
            if isinstance(n["inputs"].get("model"), list)}
    if split_nodes and len(srcs) == 2:
        # Both halves must still read sigmas from the SAME BasicScheduler --
        # one schedule cut in two is the precondition the whole split rests on.
        sched_ids = {nid for nid, n in graph.items()
                     if n["class_type"] == "BasicScheduler"}
        if len(sched_ids) != 1:
            e(f"split graph has {len(sched_ids)} BasicScheduler nodes; both "
              "stages must read one schedule or they are integrating "
              "different curves")
        for nid in split_nodes:
            src = graph[nid]["inputs"].get("sigmas")
            if not (isinstance(src, list) and src[0] in sched_ids):
                e(f"node {nid} (SplitSigmas): sigmas do not come from the "
                  "graph's BasicScheduler")
        srcs = set()          # two sources are expected here; checked above
    if len(srcs) > 1:
        e(f"BasicScheduler and BasicGuider read MODEL from different sources {srcs}; "
          f"one of them is bypassing a model patch")
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object-info", default="http://127.0.0.1:8188",
                    help="running ComfyUI base URL, or a path to a saved object_info.json")
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--chain", choices=sorted(DENSE_CHAINS), default=DEFAULT_DENSE_CHAIN,
                    help="dense kernel under Sol for every graph that names none "
                         f"(default {DEFAULT_DENSE_CHAIN!r}, h3_config.DEFAULT_DENSE_CHAIN). "
                         "Any other chain writes ONLY those graphs, needs --out "
                         "pointing outside the shipped tree, and skips the bench copies.")
    # Loading the right prompt into the right arm, without opening a JSON.
    # The graphs already ship with theirs baked in; these are for pasting one
    # into a graph you are editing by hand, or reading one without ComfyUI.
    ap.add_argument("--dump-prompts", action="store_true",
                    help="JSON map of shipped api filename -> its prompt, for "
                         "checks that compare a graph against ITS OWN expected "
                         "text rather than against every legal prompt")
    ap.add_argument("--dump-graphs", action="store_true",
                    help="JSON map of shipped api path (relative to workflows/) "
                         "-> {label, task, note}, for the generated workflows "
                         "index; nothing is built")
    ap.add_argument("--list-prompts", action="store_true",
                    help="one line per shipped graph: its name and prompt's first line")
    ap.add_argument("--print-prompt", metavar="GRAPH",
                    help="print one graph's exact prompt to stdout, ready to paste "
                         "(name may omit the h3_ prefix and the .json suffix)")
    ap.add_argument("--print-scene", metavar="NAME",
                    help="print one baseline t2v scene as a JSON string, which is "
                         "what `bench/run_graph_arms.py --set` parses: "
                         "--set \'arm:MiniMaxH3Conditioning.prompt=\'\"$(... --print-scene clinic)\"")
    ap.add_argument("--list-scenes", action="store_true",
                    help="the baseline scene names, in sweep order")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    written = []

    # The ones you actually open in ComfyUI. Named for what they do, not for
    # the task abbreviation the code uses internally.
    # `label` names the graph in the build and has to be unique; `task` is what
    # the builder dispatches on. They are separate because a task can have more
    # than one graph, differing only in model source.
    #
    # `extra` is the whole difference between a graph and the shipped one for
    # its task. Keeping it to one dict, on one line, next to the graph it
    # modifies is the point: graphs meant to be compared have to show what
    # differs in one place. Everything not
    # in `extra` -- seed, prompt, canvas, length, sampler, sage, Sol -- is
    # shared by construction, with ONE exception since 2026-08-13: an i2v
    # graph under the new `match_keyframe` default derives its canvas from the
    # loaded keyframe at run time, so its width/height are inert and it is not
    # canvas-comparable to the t2v and r2v graphs. See `_check_geometry`.
    # shared by construction and cannot drift apart.
    GRAPHS: tuple[tuple[str, str, str, str | None, dict[str, Any], str], ...] = (
        ("h3_text_to_video.json", "t2v", "t2v", LONG_T2V_PROMPT, {},
         "text -> video + audio"),
        # The audio-freeze lane's first graph (docs/core/h3_audio_freeze.md,
        # section 4 step 1). One node between the preflight and the sampler
        # is the whole difference from the graph above, plus the muxer
        # taking the node's own slice of the track in place of the audio
        # decoder. The prompt is the shipped t2v scene for now, which does
        # NOT describe the placeholder track; prompting the audio as it is
        # belongs to step 2 and needs a bank entry.
        ("h3_text_to_video_audio_freeze.json", "t2v-audio-freeze", "t2v",
         LONG_T2V_PROMPT,
         dict(freeze_audio=True, out_prefix="Video/h3_t2v_audio_freeze"),
         "text + a frozen audio track -> video, the track muxed as given"),
        # First-frame twin (plan step 5): the same node on the i2v chain, so
        # a window can be anchored on a frame. Canvas from the keyframe as
        # the shipped i2v graph does.
        ("h3_first_frame_to_video_audio_freeze.json", "i2v-audio-freeze", "i2v", None,
         dict(freeze_audio=True, out_prefix="Video/h3_i2v_audio_freeze"),
         "first frame + text + a frozen audio track -> video"),
        # The whole-track node (owner, 2026-09-12 evening: "if there's a way
        # to make it not manual"). The reframed dancer prompt on every
        # window, a 30-second look by default.
        ("h3_text_to_video_audio_freeze_song.json", "t2v-audio-freeze-song", "t2v",
         _bank_prompt("t2va_studio_dancer_close"),
         dict(freeze_song=True, freeze_song_seconds=30.0,
              freeze_context=39, out_prefix="Video/h3_t2v_audio_freeze_song",
              length=LONG_WINDOW),
         "a whole track from one node: windows planned from the song, one prompt throughout"),
        # The PDD8 song graphs (the whole song, with a reference still, and with
        # prompt lists on the song's sections) and the PDD8 masked render graphs
        # (the whole subject and a part), with their daily copies, were retired
        # with PDD's primary use on 2026-11-04 (`docs/ops/roadmap.md`, "Closed
        # lanes"); they are in git. Since 2026-10-10 every job load is built from
        # `h3_config.MASKED_JOB_BASE_GRAPH`, the ref2va upper-body row below. The
        # candidate PDD8 freeze with the audio attention gain went the same day.
        #
        # The look before a masked render (2026-10-06, the masking board's
        # dry run): the default masked graph with the song node on `preview`,
        # so nothing samples, and with what the render graphs leave unwired:
        # the tracker's numbered tiles and shot table saved, the Masked
        # Source's region shown. The prompt node shows the text. Built on the
        # PDD8 chain until 2026-11-04 and on the lane's own ref2va base since
        # (the model chain of `MASKED_JOB_BASE_GRAPH`, no LoRA), when PDD was
        # retired from primary use and the review kept.
        ("h3_video_to_video_masked_review.json", "v2v-masked-review", "t2v",
         _bank_prompt("ref2va_masked_person_swap"),
         dict(sampler_name="euler", unet=MODELS["unet_ref2va"], steps=MASKED_MOTION_STEPS,
              freeze_song=True, freeze_song_seconds=30.0,
              freeze_song_refs=(PLACEHOLDER_IMAGE_A,), freeze_song_source=True,
              ref_upscale=True, ref_short_edge=2048,
              masked_prompt=MASKED_PROMPT, masked_review=True,
              freeze_mask=0.0, freeze_context=39, length=LONG_WINDOW,
              out_prefix="Video/h3_v2v_masked_review"),
         "masked video to video, the look before a render: who was tracked in each shot, the region and the prompt, nothing sampled"),
        # The same lane on the ref2va base for a shot that needs the original's
        # movement (owner, 2026-10-05, on the masking board): the subject's own
        # frames on grey reach the encoder as <Video 1> and the prompt ties the
        # subject's motion to it. Measured: ref2va carries the turn at
        # MASKED_MOTION_STEPS and loses it at 8, bake or not; fl2va never takes
        # the reference (bench/results/2026-10-05_masked_v2v_motion_arms.md).
        # It cost the step count over the PDD8 graph, the default until that
        # graph was retired on 2026-11-04.
        # The Masked Prompt node writes the <Video 1> lines because the
        # Masked Source's motion reference is on. The measured text said
        # "the man"; this graph holds a placeholder still, so it ships the
        # same text for "the person" (`ref2va_masked_subject_motion` keeps
        # the measured one, and `bench/check_masked_prompt.py` holds the node
        # to it).
        ("h3_video_to_video_masked_song_ref2va_motion.json", "v2v-masked-song-ref2va-motion", "t2v",
         _bank_prompt("ref2va_masked_person_motion"),
         dict(sampler_name="euler", unet=MODELS["unet_ref2va"], steps=MASKED_MOTION_STEPS,
              freeze_song=True, freeze_song_seconds=30.0,
              freeze_song_refs=(PLACEHOLDER_IMAGE_A,), freeze_song_source=True,
              ref_upscale=True, ref_short_edge=2048,
              masked_source=MASKED_MOTION_SOURCE, masked_prompt=MASKED_PROMPT,
              freeze_mask=0.0, freeze_context=39, length=LONG_WINDOW,
              out_prefix="Video/h3_v2v_masked_song_ref2va_motion"),
         "masked video to video on ref2va: the subject replaced from a still and moving as the source's subject moved"),
        # The graph above with the region cut to the head and upper body
        # (2026-10-07): the part node's hair, face and neck, upper clothing
        # and hands, the legs the source's own, and the prompt node told so.
        # It is the one arm the owner called solid on playback, for a still
        # that shows the person from the chest up
        # (bench/results/2026-10-06_masked_v2v_body_window_arms.md). Until
        # this graph that recipe existed only as patches in a run script.
        ("h3_video_to_video_masked_upper_song_ref2va_motion.json", "v2v-masked-upper-song-ref2va-motion", "t2v",
         _bank_prompt("ref2va_masked_person_upper_motion"),
         dict(sampler_name="euler", unet=MODELS["unet_ref2va"], steps=MASKED_MOTION_STEPS,
              freeze_song=True, freeze_song_seconds=30.0,
              freeze_song_refs=(PLACEHOLDER_IMAGE_A,), freeze_song_source=True,
              ref_upscale=True, ref_short_edge=2048,
              masked_source=MASKED_UPPER_SOURCE, masked_parts=MASKED_UPPER_PARTS,
              masked_prompt=MASKED_UPPER_PROMPT,
              freeze_mask=0.0, freeze_context=39, length=LONG_WINDOW,
              out_prefix="Video/h3_v2v_masked_upper_song_ref2va_motion"),
         "masked video to video on ref2va, the head and upper body: found by Sapiens2, replaced from a still, moving as the source's subject moved"),
        # The loop's first seam (plan step 6), API only: two windows of the
        # track, the second window's head frozen to the first window's tail
        # (39 frames, the smallest context on both clocks), decoded
        # separately, the overlap dropped, the two joined, the muxer on the
        # track's span. The seam is the thing to look at.
        ("h3_text_to_video_audio_freeze_2windows.json", "t2v-audio-freeze-2windows", "t2v",
         LONG_T2V_PROMPT,
         dict(freeze_windows=2, freeze_context=39, length=LONG_WINDOW, out_prefix="Video/h3_t2v_audio_freeze_2windows"),
         "text + a frozen audio track -> two windows joined at a 39-frame frozen seam"),
        ("h3_image_ref_plus_text_to_video.json", "r2v", "r2v", _ref_prompt(images=True), {},
         "reference image(s) + text -> video + audio"),
        ("h3_first_frame_to_video.json", "i2v", "i2v", None, {},
         "first frame + text -> video + audio (the conditioner takes its canvas from the keyframe)"),

        # fl2va: the same node, the same task string, one more LoadImage.
        # `last_frame` is what separates them, which is why the task stays
        # "i2v" -- inventing a fourth task value would fork the geometry and
        # canvas logic that both modes share exactly.
        ("h3_first_last_frame_to_video.json", "fl2v", "i2v", None,
         dict(last_frame=True, out_prefix="Video/h3_fl2v", **FL2V_CANVAS),
         "first frame + last frame + text -> video + audio"),

        # l2va: last frame ONLY, and the mode base_en names that this repo had
        # zero coverage of until 2026-08-28. `first_frame=False` is the whole
        # difference from fl2va -- the lone frame anchors the canvas rather
        # than being cropped into one chosen elsewhere, which the keyframe
        # comment in `build_api` already said was valid and which nothing
        # exercised. Task stays "i2v" for the same reason fl2va does: the
        # geometry and canvas logic are shared and a fourth task value would
        # fork them.
        #
        # It also exercises `l2v_prompt`, whose alignment sentence brackets
        # BOTH the label and the shot where fl2va brackets neither. That
        # distinction was carried by an uncalled branch emitting the guide's
        # placeholders literally until the same day.
        ("h3_last_frame_to_video.json", "l2v", "i2v", None,
         dict(last_frame=True, first_frame=False,
              out_prefix="Video/h3_l2v", **FL2V_CANVAS),
         "last frame + text -> video + audio (the closing frame is the anchor)"),

        # **The lightx2v turbo and SLA graphs were here and are retired as of
        # 2026-09-26** (owner: "lightx and turbo stuff irrelevant"); the list is
        # in docs/decisions.md under that date and the entries in git.

        # **The 2026-09-25 audio-recovery probe** (PDD8 then an audio-only refine
        # pass on the undistilled model, `audio_refine.py`) and its `_savelat` twin
        # were retired with PDD's primary use on 2026-11-04; they are in git.

        # First graph in this repo to wire a reference VIDEO. Everything about
        # that path was read off source until 2026-08-13 and never executed.
        # The reference-combination matrix. Five arms, one per shape of
        # ref2va request, each with a prompt that declares EXACTLY the labels
        # its own graph wires -- `bench/check_ref_prompt_labels.py` enforces
        # that agreement, because the tokenizer derives the labels from the
        # sockets and a prompt naming one that is not there fails silently.
        ("h3_ref_video_to_video.json", "r2v-video", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, out_prefix="Video/h3_r2v_video"),
         "images + reference video + its soundtrack -> video + audio"),

        ("h3_ref_video_only.json", "r2v-video-only", "r2v",
         _ref_prompt(images=False, video=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_video_audio=False, ref_images_on=False,
              out_prefix="Video/h3_r2v_video_only"),
         "reference video only, silent clip"),

        ("h3_ref_video_audio.json", "r2v-video-audio", "r2v",
         _ref_prompt(images=False, video=True, video_audio=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_images_on=False,
              out_prefix="Video/h3_r2v_video_audio"),
         "reference video + its soundtrack, no images"),

        ("h3_ref_image_audio.json", "r2v-image-audio", "r2v",
         _ref_prompt(images=True, audio=True),
         dict(ref_audio=True, out_prefix="Video/h3_r2v_image_audio"),
         "reference images + standalone audio"),

        ("h3_ref_image_video_audio.json", "r2v-all", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True, audio=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_audio=True,
              out_prefix="Video/h3_r2v_all"),
         "images + video + its soundtrack + standalone audio"),

        # A CAPTURE target, not a render target. It exists so `h3_capture.py`
        # has a graph to point at, and so the next capture is a re-run rather
        # than archaeology: the 2026-08-15 capture's config survives only as
        # prose in a README on the share, which is why nothing about it could
        # be reproduced from this repo.
        #
        # Sol-Attn is off on this graph, and that is a REQUIREMENT
        # here rather than the usual default. Dense attention is
        # permutation-equivariant, so one capture serves every token ordering
        # at every block; a capture taken with Sol on is a slice of a
        # trajectory that diverged, and only valid for the arm that took it.
        #
        # 362 frames at 1024x768 with native reference sizes is roughly 97k
        # tokens: above the ~60k floor `docs/attention/SOLATTN.md` warns about, and well
        # under the 182,092 that OOMed this card. All three numbers come from
        # REF_VIDEO_BUDGET, so they move with the other reference arms.
        ("h3_probe_capture_ref3.json", "probe-capture-ref3", "r2v",
         _ref_prompt(images=("character", "garment", "environment")),
         # dense_attn="sage" (sol_on=False until 2026-09-15, when the default
         # floor stopped being sage): Sol absent and sage KEPT, because
         # `h3_capture.py` records from inside the sage forward. And this is
         # the ONE graph that earns the exception to the Sol-on-by-default rule: `h3_capture.py` records the activations a
         # dense baseline is measured from, and a Sol arm gives sage only a
         # subset of the sampler's steps, so a capture taken through Sol is a
         # different trajectory than the one the analysis assumes.
         #
         # It was previously done by hand-editing the emitted `_api.json` to
         # route past the Sol node, which CLAUDE.md forbids and which the next
         # regeneration silently reverted -- putting Sol back into the capture
         # chain with nothing going red. Declaring it here survives regeneration.
         dict(**REF_VIDEO_BUDGET, ref_images=CAPTURE_REF_IMAGES,
              dense_attn="sage",
              out_prefix="Video/h3_probe_capture_ref3"),
         "3 references spanning 0.78-4.23 MP; the h3_capture.py target"),

        # The VAE encoder-precision arms. ComfyUI carries ONE dtype per VAE and
        # `--fp32-vae` moves both halves; the release keeps this VAE resident in
        # fp32 *because the same module encodes references and keyframes* and
        # decodes under fp16, which the flag cannot express.
        # `MiniMaxH3VAEPrecision` splits them, and until 2026-08-21 it was wired
        # into zero graphs -- a fix nobody can reach. The node that named this
        # failure mode, `MiniMaxH3VendorTokens`, was removed on 2026-08-27
        # after ComfyUI made it a no-op; the shape it illustrated is what
        # matters, not the example.
        #
        # **These two arms cannot answer which output is better**, and building
        # them as though they could would be the mistake CLAUDE.md records: a
        # rendered clip cannot A/B a numerical change, on any sampler. They
        # price it -- VRAM, time, and that it runs end to end in a real graph --
        # and they give a seed sweep something to sweep if anyone ever wants a
        # distribution. The controlled comparison is at the call, in
        # `bench/grade_vae_encoder_precision.py`.
        *[
            (f"h3_probe_ref_vae_encoder_{tag}.json", f"r2v-vaeenc-{tag}", "r2v",
             _ref_prompt(images=("character", "garment", "environment")),
             dict(**REF_VIDEO_BUDGET, ref_images=CAPTURE_REF_IMAGES,
                  vae_encoder=enc,
                  out_prefix=f"Video/h3_probe_ref_vae_encoder_{tag}"),
             note)
            for tag, enc, note in (
                ("fp16", None,
                 "the stock arm: one dtype for the whole VAE, whatever "
                 "ComfyUI resolved. The baseline the fp32 arm is priced "
                 "against, and it wires no precision node at all"),
                ("fp32", "fp32",
                 "the encoder promoted to fp32, matching the release's "
                 "residency for the half that encodes references. ~0.34 GiB "
                 "on the shipped checkpoint; the decoder is left alone"),
            )
        ],


        # The same capture on the fl2va checkpoint with no LoRA: the control
        # the block-49 attribution was missing. The 2026-08-17 capture was
        # fl2va + the ref LoRA and the 2026-08-18 one ref2va, so "the loud
        # heads are a property of the released weights, not of ref2va" rested
        # on the gains matching between checkpoints rather than on a clean
        # fl2va observation. Same prompt, references, canvas, length and seed
        # as the twin above, so the only thing that differs is the unet. fl2va
        # was not trained on reference rows; that is fine for a capture, whose
        # question is what the attention inputs look like, not whether the
        # clip is good. Sol off for the same reason as the twin.
        ("h3_probe_capture_ref3_fl2va.json", "probe-capture-ref3-fl2va", "r2v",
         _ref_prompt(images=("character", "garment", "environment")),
         dict(**REF_VIDEO_BUDGET, ref_images=CAPTURE_REF_IMAGES,
              dense_attn="sage", unet=MODELS["unet_fl2va"],
              out_prefix="Video/h3_probe_capture_ref3_fl2va"),
         "the capture twin on fl2va with no LoRA; the missing block-49 control"),

        # The reference-view ablation, second edition (2026-09-13). One
        # ref2va graph per scene in `h3_config.REFVIEW2_SCENES`, built at
        # the node defaults -- vendor parity: every still to the 2048 short
        # edge, upscale on, one copy for both towers -- and the arms are
        # widget patches in `bench/refview2_arms.json`, applied by
        # `run_graph_arms.py --manifest`, so five graphs carry thirty arms.
        # Shipped defaults otherwise: Sol on, sage on, the base step count,
        # no PDD. `docs/core/h3_references.md` is why the two copies of a still
        # need not share a geometry and what each arm asks.
        *[
            (f"h3_probe_refview2_{tag}.json", f"r2v-refview2-{tag}", "r2v",
             _bank_prompt(prompt_id),
             dict(length=LONG_LENGTH, ref_image_count=len(stills),
                  ref_images=stills,
                  # Pinned: "as built" is the manifest's `parity` arm, and it
                  # means the 2026-09-13 values, not whatever the node
                  # default is now.
                  ref_upscale=True, ref_short_edge=2048,
                  ref_qwen_short_edge=0,
                  out_prefix=f"Video/h3_probe_refview2_{tag}"),
             f"reference-view ablation scene: {prompt_id}")
            for tag, prompt_id, stills in REFVIEW2_SCENES
        ],

        # Reference pathway ablation, 2026-09-03. ComfyUI PR 16065 (core
        # commit 1aec3a13) made both VAE inputs on MiniMaxH3ReferenceToVideo
        # optional: with no VAE a reference is presented to Qwen3-VL exactly
        # as before (same label, same vision block, the same video-modality
        # tag on its text span) and adds no reference-latent rows to the
        # DiT, so `minimax_refs` is never set and the DiT lays the sequence
        # out as it would for a text-only pass. Our conditioner mirrors that
        # since 0.99.33. Five arms, one prompt, one seed, the capture stills:
        #
        #   typed_both      ours, ref2va, both pathways -- the shipped path
        #   typed_encoder   ours, ref2va, encoder only (no VAE wired)
        #   native_both     core's node, ref2va, both pathways
        #   native_encoder  core's node, ref2va, encoder only
        #   fl2va_encoder   ours, the fl2va checkpoint, encoder only. That
        #                   partition meets <Picture> blocks as keyframes, so
        #                   this asks whether it reads them as identity hints
        #                   when no keyframe rows follow. Off its trained
        #                   structure (three pictures, no keyframe); a bound,
        #                   not a shipped call.
        #
        # typed against native is NOT a same-footing pair: core sizes each
        # still by `ref_image_size=match` and feeds one tensor to both
        # consumers; ours sizes by `size_policy=max` with a separate Qwen
        # view. The controlled comparisons are within a family (both against
        # encoder) and between the two encoder-only arms, where no VAE view
        # exists to differ. `bench/ref_pathway_arms.json` is the manifest.
        *[
            (f"h3_probe_ref_pathway_{tag}.json", f"r2v-pathway-{tag}", "r2v",
             _ref_prompt(images=("character", "garment", "environment")),
             dict(**REF_VIDEO_BUDGET, ref_images=CAPTURE_REF_IMAGES,
                  ref_latents=latents, **more,
                  out_prefix=f"Video/h3_probe_ref_pathway_{tag}"),
             what)
            for tag, latents, more, what, note in (
                ("typed_both", True, {},
                 "reference pathway arm: our conditioner, ref2va, encoder and DiT rows",
                 "Reference pathway ablation. Our conditioner with both VAEs "
                 "wired: every still reaches Qwen3-VL and the DiT gets its "
                 "reference-latent rows. The shipped behaviour, and the "
                 "control for `typed_encoder`."),
                ("typed_encoder", False, {},
                 "reference pathway arm: our conditioner, ref2va, encoder only",
                 "Reference pathway ablation. Our conditioner with neither VAE "
                 "wired: the same stills, labels and Qwen view, and no "
                 "reference rows in the DiT. Judged blind against "
                 "`typed_both` on matched seeds; what survives is what the "
                 "encoder pathway carries on its own."),
                ("native_both", True, dict(native_ref=True),
                 "reference pathway arm: core's node, ref2va, encoder and DiT rows",
                 None),
                ("native_encoder", False, dict(native_ref=True),
                 "reference pathway arm: core's node, ref2va, encoder only",
                 None),
                ("fl2va_encoder", False, dict(unet=MODELS["unet_fl2va"]),
                 "reference pathway arm: our conditioner on fl2va, encoder only",
                 "Reference pathway ablation on the fl2va checkpoint. Neither "
                 "VAE wired, so the stills reach the DiT only through the "
                 "encoder's vision tokens, which is the one form of picture "
                 "this partition was trained to read. Three pictures and no "
                 "keyframe is off its trained structure; read the result as "
                 "a bound on what the encoder pathway can do, not as a "
                 "recipe."),
            )
        ],

        ("h3_ref_video_edit.json", "r2v-edit", "r2v",
         _ref_prompt(images=False, video=True, video_audio=True, video_role="edit"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_images_on=False,
              out_prefix="Video/h3_r2v_edit"),
         "edit a source video -- the closest thing H3 has to inpainting"),

        ("h3_ref_video_image_edit.json", "r2v-edit-combo", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True, video_role="edit"),
         dict(**REF_VIDEO_BUDGET, ref_video=True,
              out_prefix="Video/h3_r2v_edit_combo"),
         "edit a source video, with images supplying what replaces what"),

        # The twin of h3_ref_video_image_edit: same sockets, same budget, a
        # different request. Kept adjacent so the pair reads as the A/B it is.
        ("h3_ref_video_swap.json", "r2v-swap", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True,
                     video_role="swap", audio_role="copy"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_image_count=1,
              out_prefix="Video/h3_r2v_swap"),
         "replace a character in a source video with one from an image"),

        ("h3_ref_video_continue.json", "r2v-continue", "r2v",
         _ref_prompt(images=False, video=True, video_audio=True, video_role="continue"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_images_on=False,
              out_prefix="Video/h3_r2v_continue"),
         "continue from the end of a source video"),

        ("h3_ref_video_motion.json", "r2v-motion", "r2v",
         _ref_prompt(images=True, video=True, video_role="motion"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_video_audio=False,
              out_prefix="Video/h3_r2v_motion"),
         "transfer motion from a video onto a subject from an image"),

        ("h3_ref_audio_voice.json", "r2v-voice", "r2v",
         _ref_prompt(images=True, audio=True, audio_role="voice"),
         dict(ref_audio=True, out_prefix="Video/h3_r2v_voice"),
         "reference a speaker's voice timbre for generated speech"),

        # --- Parallel Decoding Distillation -----------------------------
        # Not a step distillation. The trajectory stays a 32-point grid; the
        # final output head is replicated per interval and each step decodes a
        # block of four as one mean velocity, so 8 evaluations cover it. See
        # docs/h3_pdd.md.
        #
        # The shift does NOT move, and that is the point: the block boundaries
        # are the plain 8-step shifted schedule bit for bit, so these graphs
        # differ from a base ref2va arm in the loader and the step count and in
        # nothing else. Every other accelerator here moves at least two things.
        #
        # EULER. Since 2026-08-27 that is the default for every distilled arm
        # (h3_config.DISTILL_SAMPLING), but PDD required it before the policy
        # existed and would require it if the policy changed: alibaba-pai's own
        # scheduler takes "one Euler (eta = 0)
        # step" and their adapter defines the fused head as "the mean velocity
        # of one block, which an Euler step over the block boundaries
        # consumes". er_sde injects noise and uses a different update rule, so
        # the heads would be consumed by something they were not distilled
        # against.
        #
        # The scheduler stays `simple`, which bench/check_distill_grid.py
        # measures as EXACT at 4 and 8 steps -- it reads the discrete
        # 1,000-entry table and both divide 1,000 -- so these graphs already
        # sample precisely on the boundaries the heads were fused at. That is
        # now graded per graph against pdd_math.block_bounds rather than
        # assumed.
        #
        # NO DiT SELF-ATTENTION PATCHING on any of these: no sage, no Sol.
        # A DiT-side statement only -- the Qwen3-VL encoder resolves its own
        # attention inside its decoder forward and neither node reaches it,
        # since both take io.Model.Input. Both DiT patches change
        # attention numerics, and the subject of every arm here is a numerical
        # mechanism in the output head. Leaving them wired puts two
        # approximations in the path of an experiment about a third, and the
        # head-selection defect of 2026-08-26 is exactly the kind of thing they
        # would have made unattributable. Owner decision, 2026-08-26.
        #
        # It is also what the reference runs: their pipeline is Diffusers'
        # ModularPipeline on stock SDPA, so dense here IS the vendor
        # configuration rather than a handicap. It costs about 2.4x on this
        # workload -- 70.3 s/it against 28.7 -- because at ~90k packed tokens
        # attention is quadratic and dominates. That price is for replication;
        # it is not the configuration to render production clips in.
        #
        # Trained on transformer_ref itself, so docs/archive/h3_ref2v_distillation.md's
        # Fact B -- an fl2v distill aimed at the wrong weights -- does not
        # apply to this one. Facts A and C do not follow from that and are
        # untouched.

        # --- the market scene as ref2va, base and PDD8 -----------------------
        # The t2v market rewrite (d5be353) was rendered at 16 steps on
        # 2026-08-28 and the owner's verdict was that it fixed the scene. These
        # ask the next question: does the SAME scene hold up as a reference
        # task, and does it survive distillation at 8 and at 4 evaluations.
        # (The 4-step arm was retired with PDD's primary use on 2026-11-04.)
        #
        # Matched to the t2v arms deliberately -- same canvas, same length, same
        # seed, same shift -- so the only intended differences are the task, the
        # reference, and the step count. Two differences are NOT free variables
        # and must not be normalised away: PDD requires `euler` (a fused head is
        # the block's mean velocity and one Euler step integrates exactly that),
        # and Sol's `end_percent` was step-aware and derived until
        # 2026-09-11 (1.0 on every graph since).
        #
        # The reference is a runway photograph, deliberately far from the role
        # it is being asked to fill. That is the owner's choice and it makes the
        # arm a harder identity test than a plausible-looking stallholder would.
        #
        # **MEMORY, 2026-08-28. Marginal and ORDER-DEPENDENT, not a ceiling.**
        # `h3_ref2v_market_pdd` OOMed once at 17.5 MiB free and then SUCCEEDED
        # on retry with nothing changed. The full sequence is the evidence:
        #
        #   r2v16     no LoRA                        success
        #   r2v_pdd8  PDD, straight after r2v16      OOM, 17.5 MiB free
        #   r2v_pdd4  PDD, after that OOM            success
        #   r2v_pdd8  PDD, retry                     SUCCESS
        #
        # Same graph, same card. So "PDD ref2va does not fit at this canvas and
        # length" is REFUTED, and an earlier version of this note said it. The
        # tell was there before the retry: short by 17.5 MiB is short by
        # nothing, and the 4-step had already passed at an identical profile.
        #
        # **The mechanism, and it is not the one everybody reaches for.** The
        # failing attempt was the first to apply the PDD LoRA on top of a model
        # loaded WITHOUT it; the passing ones ran when a PDD-patched model was
        # already the resident shape. The peak is in the TRANSITION, not the
        # steady state, which is exactly why it is sensitive to what ran before.
        #
        # And it is not the head bank. The artifact is 1,059 MiB, of which the
        # 32-head bank is 42 MiB (4%) and the backbone rank-64 LoRA A/B pairs
        # are 933 MiB (88%), applied through ComfyUI's native `add_patches`.
        # This note previously blamed "the resident head bank", which was the
        # available explanation rather than the measured one.
        #
        # What survived both corrections: `h3_ref2v_market` succeeded on the
        # same scene, reference and canvas, so whatever this is, it is not the
        # scene and not the reference.
        # **The two scene arms, and the only graphs here that carry a marker
        # other than `<d>`.** `REF_SCENE_SHOTS` and `REF_SCENE_AUDIO` have held
        # both scenes since they were written, `_ref_prompt(scene=...)` renders
        # them, and until 2026-08-28 NO CALL SITE PASSED `scene` -- so
        # `<|caption_start|>`, `<|caption_end|>`, `<|lyrics_start|>` and
        # `<|lyrics_end|>` appeared in this generator and in zero shipped
        # graphs. Wiring them is what makes the marker path reachable at all.
        #
        # They close a second gap at the same time: `docs/prompting/prompting.md` 9.10
        # records the guide's 350-500 word budget for a generation
        # `detailed_description`, and these are written inside it (the current
        # counts are `bench/build_prompt_bank.py`'s, not a number here). They have
        # since been rendered, and `docs/archive/scene_arm_renders.md` reads those renders;
        # the marker coverage is a property of the TEXT and not a claim about what
        # the model does with it.
        *[
            (f"h3_ref2v_scene_{sc}.json", f"r2v-scene-{sc}", "r2v",
             _ref_prompt(images=("character",), scene=sc),
             dict(ref_images=SCENE_REF_IMAGES[sc], ref_image_count=1,
                  out_prefix=f"Video/h3_r2v_scene_{sc}"),
             note)
            for sc, note in (
                ("subway", "a busker on a crowded platform, four shots with "
                           "sung lyrics and a platform sign -- the lyrics and "
                           "caption marker arm"),
                ("kitchen", "a restaurant pass mid-service, four shots with "
                            "overlapping dialogue and a ticket caption -- the "
                            "same markers against speech rather than song"))
        ],

        ("h3_ref2v_market.json", "r2v-market", "r2v", MARKET_REF2V_PROMPT,
         dict(ref_images=MARKET_REF_IMAGES, ref_image_count=1,
              out_prefix="Video/h3_r2v_market"),
         "the market scene as ref2va, base 16 steps"),

        # --- the dialogue probe, t2v and ref2v -----------------------------
        # Eight short lines over three shots with the pacing written in. The
        # pair exists because they differ on exactly one axis: where the two
        # people come from. Everything judgeable -- the lines, the cut times,
        # the speaker order, the soundscape -- is identical, so anything that
        # separates them is the reference conditioning and not the script.
        #
        # 362 frames, which is the longest length H3 was trained on and the
        # last shot needs it.
        # On LONG_LENGTH like everything else (the owner, 2026-10-15: the
        # ceiling is the max). Their shot headers carry no times
        # (`docs/prompting/prompting.md` section 3.1), and the final shot's direction,
        # "holds still until the final frame", names no duration.
        ("h3_text_to_video_dialogue.json", "t2v-dialogue", "t2v",
         DIALOGUE_T2V_PROMPT,
         dict(length=LONG_LENGTH, out_prefix="Video/h3_t2v_dialogue"),
         "two speakers, eight clipped lines, dialogue markers throughout"),

        ("h3_image_ref_plus_text_to_video_dialogue.json", "r2v-dialogue", "r2v",
         DIALOGUE_REF2V_PROMPT,
         dict(length=LONG_LENGTH, ref_image_count=2, ref_images=DIALOGUE_REF_IMAGES,
              out_prefix="Video/h3_r2v_dialogue"),
         "the same exchange, both speakers from reference stills"),
        # The triple, references with dialogue and a distill (the same exchange
        # at 4 steps via PDD), was retired with PDD's primary use on 2026-11-04.

        # The PDD graphs were retired with the PDD lane on 2026-11-04 and
        # 2026-11-06 (`docs/ops/roadmap.md`, "Closed lanes").

        # INVERTED THREE TIMES with the default. 2026-08-28 the default went off
        # and this arm turned upscaling on; 2026-09-13 the default went back
        # on (vendor parity) and this arm turned it OFF; 2026-11-15 the
        # default went off (`sglang` #47907 / `92a6910ef2`) and this arm turns
        # upscaling BACK ON so it continues to probe the non-default choice.
        # `bench/refview2_arms.json` is the ablation that answers it across scenes.
        ("h3_probe_reference_upscale.json", "r2v-upscale", "r2v", _ref_prompt(images=True),
         dict(ref_upscale=True, ref_short_edge=2048, out_prefix="Video/h3_probe_ref_upscale"),
         "same references, WITH the reference pipeline's 2048 short-edge upscale"),

        # TWO graphs turn Sol-Attn ON. Both are probes; everything else ships
        # it bypassed. This one puts references in front of it, and exists
        # because the t2v probe below cannot verify what v2 of the CUDA node
        # changed.
        #
        # v2 narrowed `sink_q` to the target-audio rows, leaving reference
        # queries sparse. The narrowing is `audio_start // 64` blocks, and on
        # t2v `audio_start` IS the text length -- measured 311 rows on the
        # shipped graph, so 4 blocks. Four is a real signal and too thin to
        # trust: an off-by-one in the block arithmetic would be
        # indistinguishable from success, and v2's `audio is None` fallback
        # silently reproduces v1's `(0, N)`. With references the sink is
        # thousands of rows, so the narrowing is tens of blocks and unmissable.
        #
        # Paired with `h3_text_to_video.json` deliberately: same canvas, same
        # length, same seed, same Sol settings, references the only variable.
        # Read the `conditioning sink` line from both.
        #
        # This is a MECHANISM probe, not a speed one, and the distinction is
        # load-bearing after 2026-08-14. Reference rows are pinned exact, so
        # they raise the token count without adding anything Sol can sparsify
        # -- arithmetic over the measured row counts puts a video-reference
        # arm's attention ceiling near 1.58x against t2v's ~8x. Reference-heavy
        # work is where Sol has the LEAST room, not the most, which is the
        # opposite of what this repo assumed for weeks. Do not read a slow
        # result here as Sol underperforming.
        ("h3_probe_sol_on_refs.json", "r2v-sol", "r2v", _ref_prompt(images=True),
         dict(sol_on=True, out_prefix="Video/h3_probe_sol_on_refs"),
         "reference images with Sol-Attn ON -- the sink at reference load"),

        # `h3_probe_sol_on` and `h3_probe_sol_on_i2v` stood here until
        # 2026-09-14 (owner). Sol went on by default after they were written,
        # so each matched `h3_text_to_video` or `h3_first_frame_to_video` in
        # everything but its output name; those two are the text-only and
        # keyframe Sol arms now.

        # Sol WITHOUT sage. The owner, 2026-09-04: "maybe it's better to try
        # without sage at all". Every other Sol graph chains Sol over sage, so
        # the steps outside Sol's window and every call Sol declines run sage;
        # here they run ComfyUI's stock attention. Two uses: a blind arm, and,
        # on an armed server, a probe record whose counterfactual is stock
        # attention rather than sage (bench/read_sol_probe.py), which is the
        # first direct Sol-against-near-exact measurement the repo would hold.
        ("h3_probe_t2v_sol_nosage.json", "t2v-sol-nosage", "t2v", LONG_T2V_PROMPT,
         dict(dense_attn="sol", out_prefix="Video/h3_probe_t2v_sol_nosage"),
         "text -> video + audio, Sol as shipped, no sage: stock attention outside Sol"),

        # `h3_probe_t2v_sol_core` stood here from 2026-09-10 to 2026-09-15:
        # core's `BlockSparseAttention` at its own defaults over sage, driven
        # by the core-versus-ours A/B. Retired with that manifest once the
        # default floor became the kitchen backend, because a re-run would have
        # set ours on kitchen against core's node on sage under the A/B's name.
        # Its clips were rendered and never scored; the record lists them
        # (data/results/2026-09-10_sol_core_ab_outputs.json). `sol_impl="core"`
        # stays for the next such arm, core's node over the backend node.

        # **Block-49 probes, 2026-09-15** (docs/attention/h3_block49_quant_error.md).
        # Same prompt and seed as the shipped t2v graph, so they form
        # same-seed pairs against it. `exact_tail` runs blocks 45, 48 and 49
        # on ComfyUI's own bf16 attention: the ceiling of what any fix at
        # those blocks can do, at a few percent of render time. It, `levers`
        # and `policy` were rendered and scored on the sage chain, the default
        # that morning, so they stay on it ("sage_sol") now that the default
        # is the kitchen chain, and `exact_tail` keeps Sol's balance off as it
        # rendered. `balanced` (the balance node plus sage's qk_balance) stood
        # here until the flip: scored, and superseded by `levers`.
        ("h3_probe_t2v_exact_tail.json", "t2v-exact-tail", "t2v", LONG_T2V_PROMPT,
         dict(dense_attn="sage_sol", sol_overrides={"quantizer": "plain", "dense_blocks": ""},
              exact_blocks="45,48,49", out_prefix="Video/h3_probe_t2v_exact_tail"),
         "text -> video + audio, the sage chain with blocks 45/48/49 on exact bf16 attention"),
        # The sage chain with every lever AND Sol's rotation (2026-09-15 night,
        # owner's ask): the best the sage chain can do against the kitchen
        # chain, same seed as every other market arm.
        ("h3_probe_t2v_sage_rotate.json", "t2v-sage-rotate", "t2v", LONG_T2V_PROMPT,
         dict(dense_attn="sage_sol", channel_balance="loud blocks (from weights)",
              sage_mode="fp8++ balanced", sol_overrides={"quantizer": "balanced+rotated"},
              out_prefix="Video/h3_probe_t2v_sage_rotate"),
         "text -> video + audio, the sage chain with every free lever plus Sol rotate, no exact blocks"),

        # **Candidates on trial, 2026-09-05.** The owner asked for canonical
        # graphs carrying the settings the lane currently thinks are its
        # leaders, to render their own prompts on. The evidence stands as
        # docs/ops/roadmap.md (forward plan 2026-09-04) records it: the shipped
        # h3_text_to_video (sage + Sol) is the leader with a verdict behind
        # it; each candidate below is a configuration blinded but not yet
        # judged, and its note says what it costs and what would settle it.
        # Every overridden Sol field is declared in
        # bench/check_attention_defaults.py::DEVIATIONS.
        ("h3_candidate_t2v_sol_only.json", "t2v-candidate-sol-only", "t2v", LONG_T2V_PROMPT,
         dict(dense_attn="sol",
              out_prefix="Video/h3_candidate_t2v_sol_only"),
         "CANDIDATE text -> video + audio: Sol only, from the recipe's start_percent (its 0.0 override removed 2026-10-05, owner: no 0.0 Sol start anywhere)"),

        # The PDD8 candidates (Sol on two steps, the baked checkpoint, the audio
        # freeze on it with and without guide rows) were retired with PDD's primary
        # use on 2026-11-04 (`docs/ops/roadmap.md`, "Closed lanes"); they are in git.

        # Sol-Attn ON at full reference load: images + a reference video + its
        # soundtrack + standalone audio. This is the heaviest sink the model
        # accepts, and it is the workload the owner actually renders -- the
        # tau/morton/centroid_tail arms moved here from t2v on 2026-08-14 for
        # exactly that reason.
        #
        # It matters for Sol specifically because every reference row is pinned
        # exact as a KEY at any tau, so this is where the sink is largest and
        # where v2's narrowing has the most to do. It is also where Sol has the
        # LEAST headroom: pinned rows raise the token count without adding
        # anything sparsifiable, so read it as a mechanism and quality arm, not
        # a speed one.
        ("h3_probe_sol_on_all_refs.json", "r2v-all-sol", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True, audio=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_audio=True, sol_on=True,
              out_prefix="Video/h3_probe_sol_on_all_refs"),
         "every reference type at once, with Sol-Attn ON"),

        # The step-caching arm. Same references, same Sol config, same budget
        # as h3_probe_sol_on_all_refs -- that graph IS the control; this one
        # adds only the EasyCache node, so a timing pair between the two
        # varies exactly one thing. Threshold sweeps patch the widget at
        # submit time rather than multiplying graphs.
        ("h3_probe_cache_easy.json", "r2v-all-cache", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True, audio=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_audio=True, sol_on=True,
              cache=CACHE_NODE,
              out_prefix="Video/h3_probe_cache_easy"),
         "the all-refs Sol arm plus EasyCache step reuse"),

        # Until 2026-10-05 an "euler pair" followed here (`h3_probe_euler`,
        # `h3_probe_euler_cache`, owner-requested 2026-08-18): the two graphs
        # above with only the sampler changed, because the base then sampled
        # on `er_sde`, which re-noises and reused nothing at the stock cache
        # threshold (data/results/2026-08-18_cache_arms.jsonl). The base
        # runs Euler now (h3_config.SAMPLING), so the pair became those two
        # graphs byte for byte and was retired: `h3_probe_sol_on_all_refs`
        # against `h3_probe_cache_easy` is the deterministic cache pair.

        # --- the single-frame image gen/edit path -------------------------
        #
        # Every graph below renders ONE FRAME and is written to
        # `workflows/image/` rather than beside the video graphs -- the split
        # is by use case, and `_graph_dir` derives it from `single_frame` so
        # there is no second place to keep in sync. Video is the primary case;
        # this one is experimental and moves faster.
        #
        # They come last for the reason they always did: appending is the habit
        # that keeps saved graphs working.
        #
        # `ref_images` names the scene's own references from the documented
        # `h3_refs/` library instead of the two root placeholders, so a result
        # is attributable to a subject somebody can look up in
        # `internal/reference_library.md`.
        # **The single-frame image graphs are parked, 2026-08-27.** Not emitted,
        # not discovered, not graded; the last generated set is
        # `archive/workflows/image/` and the shim they need is
        # `archive/single_frame.py`. Their builder, `_image_graphs()`, left this
        # file with the UI half on 2026-09-14, so restoring the lane starts
        # from the archive and git history. See `docs/image/h3_image_editing.md`.

        # --- Plain 6-step Pika H3 Flex baseline workflows (2026-11-10) ---
        # Standard t2va, fl2va, and ref2va baselines on PIKA_*_SVD995_LORA via
        # MiniMaxH3LoRABranch, 6 steps on lcm with PIKA_MANUAL_SIGMAS, and
        # SOL_CUDA_DEFAULTS (start_percent=0.2, end_percent=1.0).
        ("h3_text_to_video_pika.json", "t2v-pika", "t2v",
         LONG_T2V_PROMPT,
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_t2v_pika"),
         "text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch)"),
        ("h3_first_last_frame_pika.json", "fl2v-pika", "i2v", None,
         dict(last_frame=True, out_prefix="Video/h3_fl2v_pika", **FL2V_CANVAS,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS),
         "first frame + last frame + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch)"),
        ("h3_still_to_video_fl2va_midguide_pika.json", "fl2v-pika-midguide", "i2v", None,
         dict(last_frame=True, length=192, out_prefix="Video/h3_still_to_video_fl2va_midguide_pika", **FL2V_CANVAS,
              mid_guides=((85, PLACEHOLDER_IMAGE_B),),
              release_references=dict(guide_end_percent=0.33),
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS),
         "Still-to-Video FL2VA + 17*m mid-beat waypoint (192f dual-clock, Pika 6-step LCM): first_frame + last_frame + MiniMaxH3GuideLatent(frame_idx=85) + MiniMaxH3ReleaseReferences(guide_end_percent=0.33)"),
        ("h3_image_ref_plus_text_to_video_pika.json", "r2v-pika", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              split_references=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_r2v_pika"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch); references encoded once (MiniMaxH3EncodeReferences) and cached across prompt tweaks (MiniMaxH3PromptOnReferences)"),

        # --- Post-refiner control vectors on Pika H3 Flex 6-step LCM (2026-11-06) ---
        # Single-vector t2va, dual-vector chained t2va (nodes 115 + 125 summed in
        # float64 inside one DIFFUSION_MODEL wrapper pass), and single-vector ref2va,
        # using MiniMaxH3Steer (bare stem auto-resolved to the loaded checkpoint's
        # fl2va/ref2va + LoRA sibling) and MiniMaxH3ReleaseReferences (node 135)
        # where reference or guide VAE latents are present (`docs/steering.md`).
        ("h3_text_to_video_pika_control_vector.json", "t2v-pika-control-vector", "t2v",
         LONG_T2V_PROMPT,
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              control_vector=dict(
                  vector="film_16mm_1974",
                  strength=1.15,
              ),
              out_prefix="Video/h3_t2v_pika_control_vector"),
         "text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3Steer (film_16mm_1974 at +1.15, add_norm_matched_erasure, auto-routed from [routing] -> scene_only / video_only / mid_late_20_49)"),
        ("h3_text_to_video_pika_stacked_erasure.json", "t2v-pika-stacked-erasure", "t2v",
         _bank_prompt("t2va_cooking_show_meltdown"),
         dict(width=1152, height=768, length=192,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              control_vector=[
                  dict(vector="noir", strength=0.90),
                  dict(vector="chaos_panic", strength=0.85),
                  dict(vector="reverb_cathedral", strength=1.00),
              ],
              out_prefix="Video/h3_t2v_pika_stacked_erasure"),
         "TV cooking-show studio (`t2va_cooking_show_meltdown`) -> 192f (8.00s) 1152x768 video + audio on Pika H3 Flex 6-step LCM chaining three RMS-balanced auto-routed MiniMaxH3Steer nodes in one 1x pass (noir +0.90 video_only + chaos_panic +0.85 description_only + reverb_cathedral +1.00 audio_only)"),
        ("h3_text_to_video_pika_query_router.json", "t2v-pika-query-router", "t2v",
         _bank_prompt("t2va_stairwell_dialogue"),
         dict(width=1344, height=768, length=192,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              query_router=dict(
                  section_split="off",
                  video_block_band="all",
                  audio_block_band="all",
                  audio_prompt=_bank_prompt("t2va_stairwell_dialogue").replace(
                      "Close handheld room tone in a hard concrete stairwell with a long reflective tail on every consonant and a faint electrical hum from the caged bulb overhead.",
                      "A violent thunderstorm hammers the building, heavy rain drumming on a metal roof, rolling thunder close overhead, and wind howling up the stairwell.",
                      1,
                  ),
              ),
              out_prefix="Video/h3_t2v_pika_query_router"),
         "two-speaker stairwell (`t2va_stairwell_dialogue`) -> 192f 1x two-prompt MiniMaxH3QueryRouter on Pika H3 Flex 6-step LCM (video reads dry concrete stairwell while audio_conditioning reads thunderstorm soundscape in one pass)"),
        ("h3_text_to_video_pika_query_router_lipsync.json", "t2v-pika-query-router-lipsync", "t2v",
         _bank_prompt("t2va_stairwell_dialogue"),
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              query_router=dict(
                  section_split="off",
                  video_block_band="all",
                  audio_block_band="all",
                  aud_to_vid_gain=0.0,
                  aud_to_vid_mode="preserve_lip_sync",
                  audio_prompt=_bank_prompt("t2va_stairwell_dialogue").replace(
                      "Close handheld room tone in a hard concrete stairwell with a long reflective tail on every consonant and a faint electrical hum from the caged bulb overhead.",
                      "Dead-quiet acoustic vocal booth with zero room reverberation, dry close-mic speech, and complete silence between spoken lines.",
                      1,
                  ),
              ),
              out_prefix="Video/h3_t2v_pika_query_router_lipsync"),
         "1x Track C2 10-head lip-sync firewall (`MiniMaxH3QueryRouter(aud_to_vid_gain=0.0, aud_to_vid_mode='preserve_lip_sync')`) on Pika H3 Flex 6-step LCM: seals 99.64% of visual-ambience heads and 100% of 1-hop shadow text while keeping the 10 verified kinematic lip-sync/foley heads open for dry studio speech"),
        ("h3_text_to_video_pika_hidden_preamble.json", "t2v-pika-hidden-preamble", "t2v",
         _bank_prompt("t2va_stairwell_dialogue"),
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              hidden_preamble=dict(
                  preamble=H3_VIDEO_HIDDEN_PREAMBLE_BRIEF,
                  layer=50,
                  norm="body_keep_first",
                  drop_row0=False,
              ),
              out_prefix="Video/h3_t2v_pika_hidden_preamble"),
         "1x invisible art-direction preamble on Pika H3 Flex 6-step LCM (`MiniMaxH3HiddenPreamble` + `MiniMaxH3EmptyLatent(mode='av')`): Qwen3-VL-32B reads the 16mm film preamble before the video prompt and drops the preamble rows before the DiT"),
        ("h3_text_to_video_pika_spatial_query_router.json", "t2v-pika-spatial-query-router", "t2v",
         _bank_prompt("t2va_spatial_summer_street"),
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_query_router=dict(
                  region_prompt=_bank_prompt("t2va_spatial_cyberpunk_rain"),
                  x_start=0.50,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="early_0_24",
                  audio_zone="base",
              ),
              out_prefix="Video/h3_t2v_pika_spatial_query_router"),
         "sunlit summer street (`t2va_spatial_summer_street`) + midnight cyberpunk rain (`t2va_spatial_cyberpunk_rain`) -> 141f 1x MiniMaxH3SpatialQueryRouter on Pika H3 Flex 6-step LCM (left half summer, right half neon rain, symmetric early_0_24 isolation + seamless 25..49 blend, 100% stock RoPE; change x/y to 0.28..0.72 / 0.18..0.85 for a center dimension portal box)"),
        ("h3_text_to_video_pika_multishot_spatial_cut.json", "t2v-pika-multishot-spatial-cut", "t2v",
         _bank_prompt("t2va_silent_film"),
         dict(width=1344, height=768, length=192,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_query_router=dict(
                  region_prompt=_bank_prompt("t2va_arena_rock_video"),
                  x_start=0.00,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="all_0_49",
                  audio_zone="follow_mask",
                  depth_beat_mask=dict(
                      mode="audio_beat_cut",
                      beat_timing="manual_frame",
                      cut_frame=85,
                  ),
              ),
              out_prefix="Video/h3_t2v_pika_multishot_spatial_cut"),
         "1x temporal multi-shot AV hard cut at f85 (`t2va_silent_film` B&W solo upright piano -> `t2va_arena_rock_video` neon concert + belted vocals) via MiniMaxH3DepthBeatMask(mode='audio_beat_cut', cut_frame=85) + MiniMaxH3SpatialQueryRouter(isolation='all_0_49', audio_zone='follow_mask') on Pika H3 Flex 6-step LCM"),
        ("h3_text_to_video_pika_binaural_dialogue_split.json", "t2v-pika-binaural-dialogue-split", "t2v",
         SPATIAL_BINAURAL_STAIRWELL_PROMPT,
         dict(width=1344, height=768, length=192,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_query_router=dict(
                  region_prompt=SPATIAL_BINAURAL_FERRY_PROMPT,
                  x_start=0.50,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="early_0_24",
                  audio_zone="binaural_split",
              ),
              out_prefix="Video/h3_t2v_pika_binaural_dialogue_split"),
         "1x binaural stereo split-world dialogue (`stairwell` Left | `night ferry deck` Right) with matched 4-turn `<d>` script + MiniMaxH3SpatialQueryRouter(isolation='early_0_24', audio_zone='binaural_split') separating Left/Right visual worlds and binaural ears (`late_30_49`) in one pass on Pika H3 Flex 6-step LCM"),
        ("h3_r2v_midas_walk_spatial_wake_pika.json", "r2v-pika-midas-walk-wake", "r2v",
         MIDAS_WALK_WINTER_REF2V_PROMPT,
         dict(width=1344, height=768, length=141,
              ref_images=DPAD_SOUND_REF_IMAGES, ref_image_count=1,
              split_references=True,
              sprite_trajectory=dict(
                  keyframes="0: x=0.14, y=0.74, face=right\n140: x=0.86, y=0.74, face=right",
                  canvas_width=384,
                  canvas_height=224,
                  sprite_scale=0.25,
                  use_vae=True,
              ),
              sound_cues="0.5s: thud @0.8\n1.5s: thud @0.8\n2.5s: thud @0.8\n3.5s: thud @0.8\n4.5s: thud @0.8",
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              release_references=dict(end_percent=0.33, audio_end_percent=0.33),
              spatial_director=dict(
                  mode="portal_path",
                  feather=0.08,
                  invert_mask=True,
                  events_json=json.dumps({
                      "portal": [
                          {"frame": 0, "x": 0.04, "y": 0.5, "rx": 0.1, "ry": 1.0,
                           "shape": "vertical_split", "label": "SPRING WAKE"},
                          {"frame": 140, "x": 0.92, "y": 0.5, "rx": 0.1, "ry": 1.0,
                           "shape": "vertical_split", "label": "SPRING WAKE"},
                      ],
                  }),
              ),
              spatial_query_router=dict(
                  region_prompt=MIDAS_WALK_SPRING_REF2V_PROMPT,
                  x_start=0.00,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="mid_20_34",
                  audio_zone="follow_mask",
                  mask_from_director=True,
              ),
              out_prefix="Video/h3_r2v_midas_walk_spatial_wake_pika"),
         "1x Midas Walk kinematic wake (`<Picture 1>` tortoise + MiniMaxH3AppendSpriteTrajectory `<Video 1>` released at `end_percent=0.33` + `3f` SoundCues + `MiniMaxH3SpatialDirector` sweeping winter-to-spring wake mask into `MiniMaxH3SpatialQueryRouter(isolation='mid_20_34', audio_zone='follow_mask')`) on Pika H3 Flex 6-step LCM"),
        ("h3_text_to_video_pika_audio_freeze_beat_cut.json", "t2v-pika-audio-freeze-beat-cut", "t2v",
         MV_VIOLIN_FREEZE_BASE_PROMPT,
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              freeze_audio=True,
              freeze_track="h3_trio_groove_20261123.wav",
              spatial_query_router=dict(
                  region_prompt=MV_VIOLIN_BEATDROP_PROMPT,
                  x_start=0.00,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="all_0_49",
                  audio_zone="base",
                  depth_beat_mask=dict(
                      mode="audio_beat_cut",
                      beat_timing="manual_frame",
                      cut_frame=85,
                      audio_from_freeze=True,
                  ),
              ),
              out_prefix="Video/h3_t2v_pika_audio_freeze_beat_cut"),
         "1x beat-drop music-video smash cut at causal f85 (3.54 s downbeat) over a frozen audio track (`MiniMaxH3FreezeAudio` + lossless mux) via `MiniMaxH3DepthBeatMask(mode='audio_beat_cut', cut_frame=85, audio=LoadAudio)` + `MiniMaxH3SpatialQueryRouter(isolation='all_0_49', audio_zone='base')` on Pika H3 Flex 6-step LCM"),
        ("h3_r2v_pika_audio_freeze_beat_cut.json", "r2v-pika-audio-freeze-beat-cut", "r2v",
         MV_REF2V_FREEZE_BASE_PROMPT,
         dict(width=1344, height=768, length=192,
              ref_images=(PLACEHOLDER_IMAGE_A,), ref_image_count=1,
              split_references=True,
              mid_guides=((0, PLACEHOLDER_IMAGE_B),),
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              freeze_audio=True,
              freeze_track="h3_trio_groove_20261123.wav",
              spatial_query_router=dict(
                  region_prompt=MV_REF2V_BEATDROP_PROMPT,
                  x_start=0.00,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="all_0_49",
                  audio_zone="base",
                  depth_beat_mask=dict(
                      mode="audio_beat_cut",
                      beat_timing="manual_frame",
                      cut_frame=85,
                      audio_from_freeze=True,
                  ),
              ),
              out_prefix="Video/h3_r2v_pika_audio_freeze_beat_cut"),
         "1x face-locked Ref2VA beat-drop music-video smash cut (`192f` dual-clock, `<Picture 1>` cast ref at `1024` shared across Base & Region via `MiniMaxH3EncodeReferences` + `MiniMaxH3PromptOnReferences`, `MiniMaxH3GuideLatent(frame_idx=0)` for multi-beat `f191 -> f0` continuity, `MiniMaxH3FreezeAudio`, and `MiniMaxH3DepthBeatMask(cut_frame=85)` -> `MiniMaxH3SpatialQueryRouter(isolation='all_0_49')`) on Pika H3 Flex 6-step LCM"),
        ("h3_text_to_video_pika_audio_freeze_spatial_portal.json", "t2v-pika-audio-freeze-spatial-portal", "t2v",
         MV_VIOLIN_FREEZE_BASE_PROMPT,
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              freeze_audio=True,
              freeze_track="h3_trio_groove_20261123.wav",
              spatial_director=dict(
                  events_json=json.dumps({
                      "portal": [
                          {"frame": 0, "x": 0.22, "y": 0.50, "rx": 0.26, "ry": 0.35,
                           "shape": "circle", "label": "REALITY LENS"},
                          {"frame": 70, "x": 0.50, "y": 0.50, "rx": 0.28, "ry": 0.36,
                           "shape": "circle", "label": "REALITY LENS"},
                          {"frame": 140, "x": 0.78, "y": 0.50, "rx": 0.26, "ry": 0.35,
                           "shape": "circle", "label": "REALITY LENS"},
                      ],
                      "targets": [],
                  }, indent=2),
              ),
              edit_guidance=dict(
                  edits=_edit_guidance_text("t2va_music_video_violin_portal"),
                  scale=1.65,
                  first_step=1,
                  last_step=3,
                  streams="video_only",
                  audio_scale=1.0,
                  spatial_mask=True,
              ),
              out_prefix="Video/h3_t2v_pika_audio_freeze_spatial_portal"),
         "smooth circular L->R Reality Portal over a frozen audio track (`MiniMaxH3FreezeAudio` + lossless mux + `MiniMaxH3SpatialDirector(portal_path)`) via `MiniMaxH3EditGuider(streams='video_only', first_step=1, last_step=3, scale=1.65)` on Pika H3 Flex 6-step LCM"),
        ("h3_text_to_video_pika_clause_volume.json", "t2v-pika-clause-volume", "t2v",
         (
             "integrated_multimodal_description: [Shot 1] Static wide-medium shot at dusk down a narrow historic "
             "Kyoto alley lined with wooden lanterns, warm paper shoji windows, and a glowing red neon sign on the "
             "left wall. A woman in a tan trench coat stands calmly near the center looking down the alley while "
             "heavy pouring rain falls hard and splashes across the cobblestones.\n\n"
             "overall_soundscape: Quiet evening city ambiance with heavy pouring rain splashing steadily on stone.\n\n"
             "non_diegetic_music: N/A"
         ),
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              clause_volume=dict(
                  target_phrases=(
                      "heavy pouring rain falls hard and splashes\n"
                      "with heavy pouring rain splashing steadily on stone"
                  ),
                  video_gain=4.0,
                  audio_gain=4.0,
                  enable_temporal_ramp=False,
                  ramp_end_gain=8.0,
                  backend="auto",
                  seal_ramp_qtxt=False,
              ),
              out_prefix="Video/h3_t2v_pika_clause_volume"),
         "1x zero-rewrite continuous clause volume knob (`MiniMaxH3ClauseVolume`, 0x exact deletion -> 8x calibrated ramp sweet spot, independent video_gain/audio_gain, opt-in `seal_ramp_qtxt=True` Sweep 3 q1 temporal-horizon seal for single-shot storm/ambience ramps, shared PrimitiveStringMultiline prompt) on Pika H3 Flex 6-step LCM"),
        ("h3_text_to_video_pika_audio_freeze_articulation.json", "t2v-pika-audio-freeze-articulation", "t2v",
         MV_VIOLIN_FREEZE_BASE_PROMPT,
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              freeze_audio=True,
              freeze_track="h3_trio_groove_20261123.wav",
              articulation_router=dict(
                  mode="mute_articulation",
                  articulation_gain=1.0,
                  seal_txt_to_aud=True,
                  backend="auto",
              ),
              out_prefix="Video/h3_t2v_pika_audio_freeze_articulation"),
         "1x frozen-audio articulation router (`MiniMaxH3FreezeAudio` + lossless mux + `MiniMaxH3ArticulationRouter(ARTIC_9, 9/2,800 heads)`: verified `mute_articulation` anti-lip-flap for B-roll / off-screen narration or `preserve_articulation` background-bleed seal) on Pika H3 Flex 6-step LCM"),
        ("h3_text_to_video_pika_self_mask_speaker_edit_guider.json", "t2v-pika-self-mask-speaker-edit-guider", "t2v",
         SPATIAL_BINAURAL_STAIRWELL_PROMPT,
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              self_mask_router=dict(
                  mask_source="right_speaker",
                  target_phrase="",
                  threshold_z=1.45,
                  softness=0.25,
                  dilation_passes=1,
                  isolation="early_0_24_shield",
                  audio_zone="base",
                  invert=False,
                  start_percent=0.0,
                  end_percent=1.0,
                  replay_step0=False,
              ),
              edit_guidance=dict(
                  edits=_edit_guidance_text("t2va_stairwell_right_speaker_android"),
                  scale=1.95,
                  first_step=1,
                  last_step=3,
                  streams="video_only",
                  audio_scale=1.0,
              ),
              out_prefix="Video/h3_t2v_pika_self_mask_speaker_edit_guider"),
         "zero-coordinate speaker spotlight -> 2x EditGuider (`SelfMaskRouter(mask_source='right_speaker', dilation_passes=1)` harvests Step-0 Q_vid@K_aud speaker mask and hands it to `MiniMaxH3EditGuider(first_step=1, last_step=3, scale=1.95, streams='video_only')`, transforming the right speaker into a crystal android with locked lip-sync and photoreal left speaker)"),
        ("h3_text_to_video_pika_self_mask_contrastive_edit_guider.json", "t2v-pika-self-mask-contrastive-edit-guider", "t2v",
         SELF_MASK_CONTRASTIVE_COURTYARD_PROMPT,
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              self_mask_router=dict(
                  mask_source="text_phrase",
                  target_phrase="woman, crimson, coat",
                  contrast_phrase="man, yellow, raincoat",
                  threshold_z=1.80,
                  softness=0.25,
                  dilation_passes=1,
                  isolation="early_0_24_shield",
                  audio_zone="base",
                  invert=False,
                  start_percent=0.0,
                  end_percent=1.0,
                  replay_step0=False,
              ),
              edit_guidance=dict(
                  edits=_edit_guidance_text("t2va_courtyard_contrastive_blue_coat"),
                  scale=1.95,
                  first_step=1,
                  last_step=3,
                  streams="video_only",
                  audio_scale=1.0,
              ),
              out_prefix="Video/h3_t2v_pika_self_mask_contrastive_edit_guider"),
         "zero-SAM two-stage contrastive self-mask -> 2x EditGuider (`SelfMaskRouter(head_preset='auto' -> movers_b45_h43 on video, target_phrase='woman, crimson, coat', contrast_phrase='man, yellow, raincoat', threshold_z=1.80, dilation_passes=1)` intersects Step-0 B45 H43 support with B46 H13 / B48 H3,29 / B47 H17 word-binding contrast and feeds `MiniMaxH3EditGuider(first_step=1, last_step=3, scale=1.95, streams='video_only')`, swapping her coat crimson -> royal blue while locking courtyard arches and keeping the passing man untouched)"),
        ("h3_text_to_video_pika_self_mask_audio_transients.json", "t2v-pika-self-mask-audio-transients", "t2v",
         AUDIO_TRANSIENTS_STUDY_BASE_PROMPT,
         dict(width=1344, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              self_mask_router=dict(
                  mask_source="audio_transients",
                  target_phrase="",
                  threshold_z=2.2,
                  softness=0.25,
                  dilation_passes=0,
                  isolation="all_0_49",
                  audio_zone="base",
                  invert=False,
                  start_percent=0.0,
                  end_percent=1.0,
                  replay_step0=False,
                  region_prompt=AUDIO_TRANSIENTS_STUDY_REGION_PROMPT,
              ),
              out_prefix="Video/h3_t2v_pika_self_mask_audio_transients"),
         "zero-WAV emergent lightning trigger (`SelfMaskRouter(mask_source='audio_transients', threshold_z=2.2, isolation='all_0_49')` detects Step-0 `audio_x0` thunderclap peaks with 2-step smoothed exponential release `[1.0, 0.58, 0.28]` and triggers electric-cyan storm bursts in `all_0_49` on Pika H3 Flex 6-step LCM)"),
        ("h3_i2v_pika_moge2_portal_tear.json", "i2v-pika-moge2-portal-tear", "i2v",
         PORTAL_TEAR_ROOM_BASE_I2V_PROMPT,
         dict(width=1344, height=768, length=141, last_frame=False,
              first_frame_image="portal_tear_sunny_study_room.png",
              canvas_mode="explicit",
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              sound_cues="0.5s: slam",
              spatial_query_router=dict(
                  region_prompt=PORTAL_TEAR_ROOM_RIFT_I2V_PROMPT,
                  x_start=0.00,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="early_0_24",
                  audio_zone="follow_mask",
                  depth_beat_mask=dict(
                      mode="depth_band_on_beat",
                      beat_timing="manual_frame",
                      cut_frame=12,
                      near_quantile=0.65,
                      far_quantile=1.0,
                      feather=0.08,
                  ),
              ),
              out_prefix="Video/h3_i2v_pika_moge2_portal_tear"),
         "Real-Room Portal Tear (`MiniMaxH3DepthBeatMask(mode='depth_band_on_beat', beat_timing='manual_frame', cut_frame=12, near_quantile=0.65)` locks Frame-0 foreground furniture at 0.0 pre-slam and opens the far back wall at 0.5s (`0.5s: slam` SoundCue) into a volcanic/cyan rift spilling light across blocks 25..49 in `MiniMaxH3SpatialQueryRouter(early_0_24, follow_mask)`)"),
        ("h3_r2v_dual_ref_spatial_split_pika.json", "r2v-pika-dual-ref-spatial-split", "r2v",
         DUAL_REF_SPLIT_LEFT_PROMPT,
         dict(width=1344, height=768, length=141,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              ref_images=("old_man.jpg", "woman_blonde.jpg"),
              ref_image_count=2,
              split_references=True,
              release_references=dict(end_percent=0.50),
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_query_router=dict(
                  region_prompt=DUAL_REF_SPLIT_RIGHT_PROMPT,
                  x_start=0.50,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="early_0_24",
                  audio_zone="binaural_split",
              ),
              out_prefix="Video/h3_r2v_dual_ref_spatial_split_pika"),
         "2-Photo `<Picture 1> | <Picture 2>` 24 fps `ref2va` Spatial Split (`MiniMaxH3EncodeReferences` shared once across Left 1940s walnut detective study and Right midnight neon cyber-cafe with `<Subject 1>`/`<Subject 2>` seated across one continuous table + `MiniMaxH3SpatialQueryRouter(early_0_24, binaural_split)` and `end_percent=0.50` release on Pika H3 Flex 6-step LCM)"),
        ("h3_first_last_frame_to_video_pika_query_router.json", "fl2v-pika-query-router", "i2v",
         None,
         dict(width=1344, height=768, length=192, last_frame=True,
              canvas_mode="explicit",
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              query_router=dict(
                  section_split="off",
                  video_block_band="all",
                  audio_block_band="all",
                  audio_prompt=fl2v_prompt(192).replace(
                      "Quiet room tone with a low ambient hum continues throughout, joined by soft physical sounds from the subject's movement and a single settling sound as the motion comes to rest.",
                      "A violent thunderstorm hammers the roof outside, heavy rain drumming against the windows and rolling thunder echoing through the room.",
                      1,
                  ),
              ),
              out_prefix="Video/h3_fl2v_pika_query_router"),
         "first frame + last frame + MiniMaxH3Resolution (1344x768, 192f) -> 1x two-prompt MiniMaxH3QueryRouter on Pika H3 Flex 6-step LCM (dual MiniMaxH3Conditioning, audio_conditioning swaps soundscape without visual bleed)"),
        ("h3_image_ref_plus_text_to_video_pika_query_router.json", "r2v-pika-query-router", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              split_references=True,
              width=1344, height=768, length=192,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              query_router=dict(
                  section_split="off",
                  video_block_band="all",
                  audio_block_band="all",
                  audio_prompt=(
                      _ref_prompt(images=("character",), scene="kitchen")
                      .replace("<d>[English] Two on twelve, fire it now.</d>", "<d>[Spanish] Dos en la doce, marcha ya.</d>", 1)
                      .replace("<d>[English] Two on twelve, heard.</d>", "<d>[Spanish] Dos en la doce, oído.</d>", 1)
                      .replace("<d>[English] Keep it moving, keep it hot.</d>", "<d>[Spanish] Que siga el ritmo, que siga caliente.</d>", 1)
                      .replace("<d>[English] Where is my second plate.</d>", "<d>[Spanish] ¿Dónde está mi segundo plato?</d>", 1)
                      .replace("<d>[English] Behind you, behind you.</d>", "<d>[Spanish] Detrás de ti, detrás de ti.</d>", 1)
                      .replace("<d>[English] And tell them the special is</d><|cutoff|>", "<d>[Spanish] Y diles que el especial es</d><|cutoff|>", 1)
                  ),
              ),
              out_prefix="Video/h3_r2v_pika_query_router"),
         "portrait reference + text -> 192f 1344x768 1x two-prompt MiniMaxH3QueryRouter on Pika H3 Flex 6-step LCM (shared MiniMaxH3EncodeReferences '132' -> dual MiniMaxH3PromptOnReferences '5'/'146' for zero-visual-drift Spanish dubbing)"),
        ("h3_first_last_frame_pika_control_vector.json", "fl2v-pika-control-vector", "i2v", None,
         dict(length=141, last_frame=True, out_prefix="Video/h3_fl2v_pika_control_vector", **FL2V_CANVAS,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              control_vector=dict(
                  vector="noir",
                  strength=1.20,
                  release_references=True,
              )),
         "first frame + last frame + text -> 141f video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3Steer (noir +1.20, add_norm_matched_erasure, auto-routed -> scene_only / video_only) + MiniMaxH3ReleaseReferences(end_percent=1.0 default, preserving endpoint keyframes unless lowered for medium swaps)"),
        ("h3_image_ref_plus_text_to_video_pika_control_vector.json", "r2v-pika-control-vector", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              split_references=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              control_vector=dict(
                  vector="film_16mm_1974",
                  strength=1.15,
                  target="description_only",
                  release_references=True,
              ),
              out_prefix="Video/h3_r2v_pika_control_vector"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3Steer (film_16mm_1974 at +1.15, target=description_only so the kitchen grades to 16mm while <Subject 1> stays clean, auto streams/band -> video_only / mid_late_20_49) and MiniMaxH3ReleaseReferences"),
        # --- Edit guidance: steer with an edited copy of the prompt, no control vector
        # (`edit_guidance.py`; the owner passed the hand-wired form on 2026-11-09,
        # `docs/decisions.md`). The edit lines are data in `prompt_bank/edit_guidance/`.
        ("h3_text_to_video_pika_edit_guidance.json", "t2v-pika-edit-guidance", "t2v",
         LONG_T2V_PROMPT,
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              edit_guidance=dict(
                  edits=_edit_guidance_text("t2va_market_claymation"),
              ),
              out_prefix="Video/h3_t2v_pika_edit_guidance"),
         "text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) steered by an edited copy of the prompt (MiniMaxH3PromptEdit + MiniMaxH3EditGuider at the node's default scale, no control vector)"),
        ("h3_image_ref_plus_text_to_video_pika_edit_guidance.json", "r2v-pika-edit-guidance", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              edit_guidance=dict(
                  edits=_edit_guidance_text("ref2va_kitchen_sitcom"),
              ),
              out_prefix="Video/h3_r2v_pika_edit_guidance"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) steered by an edited copy of the prompt; the reference is encoded once (MiniMaxH3EncodeReferences) and each prompt goes on top (MiniMaxH3PromptOnReferences)"),
        # --- heylook 1x Video Prompt Expander Easy-Button workflows (`h3_prompt_expander.py`) ---
        ("h3_text_to_video_pika_prompt_expander.json", "t2v-pika-prompt-expander", "t2v",
         "A moody rain-slicked neon ramen stall at midnight, steam rising from hot broth as a tired cook ladles noodles.",
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=1152, height=768, length=192,
              prompt_expander=dict(),
              out_prefix="Video/h3_t2v_pika_prompt_expander"),
         "short text idea -> MiniMaxH3PromptExpander (heylook 1x video expander, 1152x768 @ 192f / 8.00s) -> MiniMaxH3Conditioning -> BasicGuider on Pika H3 Flex 6-step LCM (SVD995 branch); wire optional first_frame / last_frame for automatic I2VA / FL2VA / L2VA"),
        ("h3_first_last_frame_pika_prompt_expander.json", "fl2v-pika-prompt-expander", "i2v",
         "Transition smoothly from the opening frame of Picture 1 through a cinematic mid-clip cut to the closing vista of Picture 2.",
         dict(last_frame=True,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=1152, height=768, length=192,
              prompt_expander=dict(),
              out_prefix="Video/h3_fl2v_pika_prompt_expander"),
         "first frame + last frame + short idea -> MiniMaxH3PromptExpander (auto FL2VA with deterministic 8.00s Part One) -> MiniMaxH3Conditioning -> BasicGuider on Pika H3 Flex 6-step LCM (SVD995 branch)"),
        ("h3_image_ref_plus_text_to_video_pika_prompt_expander.json", "r2v-pika-prompt-expander", "r2v",
         "The character from Picture 1 cooks in a rain-drenched neon cyberpunk night market kitchen, stirring a glowing wok.",
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=1152, height=768, length=192,
              release_references=True,
              prompt_expander=dict(),
              out_prefix="Video/h3_r2v_pika_prompt_expander"),
         "multimodal references (<Picture>/<Video>/<Audio>) + short idea -> MiniMaxH3PromptExpander (1152x768 @ 192f / 8.00s) + cached MiniMaxH3EncodeReferences/PromptOnReferences -> MiniMaxH3ReleaseReferences -> BasicGuider on Pika H3 Flex 6-step LCM (SVD995 branch)"),
        # --- heylook-driven Auto-Edit Guidance (`auto_edit_prompt.py`: 4-axis EditPlan + EditGuider) ---
        ("h3_text_to_video_pika_auto_edit_guidance.json", "t2v-pika-auto-edit-guidance", "t2v",
         LONG_T2V_PROMPT,
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              edit_guidance=dict(
                  auto_edit=dict(concept="cyberpunk_neon_rain"),
              ),
              out_prefix="Video/h3_t2v_pika_auto_edit_guidance"),
         "text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) steered by MiniMaxH3AutoEditPrompt (heylook LLM rewrite from concept card / intent -> edited prompt + 4-axis edit_plan wired to MiniMaxH3EditGuider)"),
        ("h3_image_ref_plus_text_to_video_pika_auto_edit_guidance.json", "r2v-pika-auto-edit-guidance", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              release_references=True,
              edit_guidance=dict(
                  auto_edit=dict(concept="cyberpunk_neon_rain"),
              ),
              out_prefix="Video/h3_r2v_pika_auto_edit_guidance"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) steered by vision-grounded MiniMaxH3AutoEditPrompt (wiring <Picture 1> + 4-axis edit_plan into MiniMaxH3EditGuider and MiniMaxH3ReleaseReferences)"),
        # --- PrunaAI P-H3-Image single-frame generation & editing (`workflows/image/`) ---
        # Retired 2026-12-04 on the owner's word (the 8 P-H3-Image JSONs and 2 preview twins;
        # `p-h3-image_vae_int8_convrot.safetensors` stays as `IMAGE_GRAPH_VAE` for official
        # `MiniMax-H3-Image`, and `ph3_image_nodes.py` stays registered for saved-graph safety).
        # --- Guide-latent video and single-frame editing (`MiniMaxH3GuideLatent`) ---
        ("h3_guide_video_edit.json", "r2v-guide-edit", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              guide_video=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_guide_video_edit"),
         "reference image + guide video + text -> edited video + audio on Pika H3 Flex 6-step LCM (SVD995 branch), the clip anchored by MiniMaxH3GuideLatent, no edit LoRA"),
        ("h3_text_to_video_pika_sound_guide.json", "t2v-pika-sound-guide", "t2v",
         SOUND_GUIDE_T2V_PROMPT,
         dict(length=124,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              guide_audio=SOUND_GUIDE_ISLANDS,
              release_references=dict(audio_end_percent=SOUND_GUIDE_AUDIO_RELEASE_END),
              edit_guidance=SOUND_GUIDE_EDIT_GUIDANCE,
              out_prefix="Video/h3_t2v_pika_sound_guide"),
         "text + timeline short-sound islands -> video + native foley on Pika H3 Flex 6-step LCM (SVD995 branch): 3 MiniMaxH3GuideLatent cond_audio islands at [24, 54, 96] + MiniMaxH3ReleaseReferences(audio_end_percent=0.6) + 0-vs-3 keyframe-differential MiniMaxH3EditGuider(streams=video_only, scale=1.6, last_step=3)"),
        ("h3_text_to_video_pika_sound_cues_1x.json", "t2v-pika-sound-cues-1x", "t2v",
         _bank_prompt("t2va_freight_elevator"),
         dict(length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              sound_cues="24: thud\n72: click\n114: slam",
              release_references=dict(audio_end_percent=0.33),
              out_prefix="Video/h3_t2v_pika_sound_cues_1x"),
         "industrial freight elevator (`t2va_freight_elevator`) -> 141f 1x BasicGuider video + native foley on Pika H3 Flex 6-step LCM (SVD995 branch) with zero-file 3f-snapped MiniMaxH3SoundCues ('24: thud / 72: click / 114: slam') + MiniMaxH3ReleaseReferences(audio_end_percent=0.33) releasing cues after step 1 (b=0.50) without 2x EditGuider overhead"),
        ("h3_image_ref_dpad_sound_pika.json", "r2v-pika-dpad-sound", "r2v",
         DPAD_SOUND_REF2V_PROMPT,
         dict(length=124,
              ref_images=DPAD_SOUND_REF_IMAGES, ref_image_count=1,
              sprite_trajectory=True,
              sound_cues=DPAD_SOUND_CUES,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              release_references=dict(
                  video_end_percent=DPAD_VIDEO_RELEASE_END,
                  audio_end_percent=SOUND_GUIDE_AUDIO_RELEASE_END,
              ),
              edit_guidance=SOUND_GUIDE_EDIT_GUIDANCE,
              out_prefix="Video/h3_r2v_dpad_sound_pika"),
         "reference image + zero-file 2D sprite kinematic D-pad + touchdown sound cue -> video + native foley on Pika H3 Flex 6-step LCM (SVD995 branch): <Picture 1> held at end_percent=1.0, <Video 1> from MiniMaxH3AppendSpriteTrajectory released at video_end_percent=0.33 (b=0.50 flow midpoint) to unlock articulated backward leg strides, and MiniMaxH3SoundCues('54: hop') + MiniMaxH3EditGuider(streams=video_only, scale=1.6, last_step=3)"),
        ("h3_image_ref_camera_splat_pika.json", "r2v-pika-camera-splat", "r2v",
         CAMERA_SPLAT_REF2V_PROMPT,
         dict(length=141,
              ref_images=CAMERA_SPLAT_REF_IMAGES, ref_image_count=1,
              camera_trajectory=True,
              guide_first_ref_frame=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              release_references=dict(video_end_percent=CAMERA_SPLAT_VIDEO_RELEASE_END),
              out_prefix="Video/h3_r2v_camera_splat_pika"),
         "single still -> zero-file interactive 3D camera trajectory (`MiniMaxH3AppendCameraTrajectory`: HyDen MoGe-2 metric 3D points + letterbox/sky-dome hygiene -> depth-edge-pruned oriented 2D Gaussian surfels -> depth-adaptive `orbit_right`/`orbit_left`/`dolly_in`/`crane_up`/`truck_right`/`truck_left`/`custom_keyframes` + live on-card 2x2 splat preview & animated `splat_hud` output) + Frame-0 `MiniMaxH3GuideLatent` + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` on Pika H3 Flex 6-step LCM"),
        ("h3_video_extract_camera_transfer_pika.json", "r2v-pika-camera-transfer", "r2v",
         CAMERA_SPLAT_REF2V_PROMPT,
         dict(length=141,
              ref_images=CAMERA_SPLAT_REF_IMAGES, ref_image_count=1,
              camera_trajectory=True,
              extract_camera_video=True,
              guide_first_ref_frame=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              release_references=dict(video_end_percent=CAMERA_SPLAT_VIDEO_RELEASE_END),
              out_prefix="Video/h3_r2v_camera_transfer_pika"),
         "steal-and-transfer 3D camera choreography: any reference video (`VHS_LoadVideoFFmpeg`) -> `MiniMaxH3ExtractCameraTrajectory` (single-load MoGe-2 + background-weighted RANSAC PnP + 0..100 3D consistency report) -> `MiniMaxH3AppendCameraTrajectory(preset=custom_keyframes, fov_mode=custom)` on `<Picture 1>` + Frame-0 `MiniMaxH3GuideLatent` + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` on Pika H3 Flex 6-step LCM"),
        ("h3_image_ref_camera_splat_base.json", "r2v-base-camera-splat", "r2v",
         CAMERA_SPLAT_REF2V_PROMPT,
         dict(length=141,
              ref_images=CAMERA_SPLAT_REF_IMAGES, ref_image_count=1,
              camera_trajectory=True,
              guide_first_ref_frame=True,
              release_references=dict(video_end_percent=CAMERA_SPLAT_VIDEO_RELEASE_END),
              out_prefix="Video/h3_r2v_camera_splat_base"),
         "single still -> zero-file interactive 3D camera trajectory (`MiniMaxH3AppendCameraTrajectory`: HyDen MoGe-2 + sky-dome & letterbox hygiene + oriented 2D Gaussian surfels) + Frame-0 `MiniMaxH3GuideLatent` + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` on undistilled Base Ref2VA (16-step `euler`/`simple`, maximum cinema fidelity)"),
        ("h3_spatial_portal_pika.json", "t2v-pika-spatial-portal", "t2v",
         SPATIAL_PORTAL_T2V_PROMPT,
         dict(length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_director=True,
              director_hud=dict(
                  title="DRAGGABLE REALITY PORTAL · [F, H, W] VELOCITY MASK",
                  subtitle="Inside lens: frozen bioluminescent cavern | Outside: sunlit courtyard (0.0 Step-0 leak)",
              ),
              edit_guidance=dict(
                  **SPATIAL_PORTAL_EDIT_GUIDANCE,
                  edits=_edit_guidance_text("t2va_spatial_reality_portal"),
              ),
              out_prefix="Video/h3_spatial_portal_pika"),
         "interactive draggable 2D+time Reality Portal (`MiniMaxH3SpatialDirector`) -> `[F, H, W]` velocity mask on `MiniMaxH3EditGuider(first_step=0, streams='independent', scale=2.0, audio_scale=1.0)` + `MiniMaxH3DirectorHUD` export on Pika H3 Flex 6-step LCM"),
        ("h3_spatial_portal_pika_erasure.json", "t2v-pika-spatial-portal-erasure", "t2v",
         _bank_prompt("t2va_disco_roller_rink"),
         dict(width=1152, height=768, length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_director=dict(
                  events_json=json.dumps({
                      "portal": [
                          {"frame": 0, "x": 0.68, "y": 0.50, "rx": 0.24, "ry": 0.30,
                           "shape": "vertical_split", "label": "NOIR SPLIT WIPE"},
                          {"frame": 70, "x": 0.50, "y": 0.50, "rx": 0.24, "ry": 0.30,
                           "shape": "vertical_split", "label": "NOIR SPLIT WIPE"},
                          {"frame": 140, "x": 0.30, "y": 0.50, "rx": 0.24, "ry": 0.30,
                           "shape": "vertical_split", "label": "NOIR SPLIT WIPE"},
                      ],
                      "targets": [],
                  }, indent=2),
              ),
              director_hud=dict(
                  title="ZERO-REWRITE NOIR WIPE · POLE-A ERASURE",
                  subtitle="Right of wipe: MiniMaxH3Steer(noir +1.25, edited_only) | Left: 1970s disco gold",
              ),
              control_vector=dict(
                  vector="noir",
                  strength=1.25,
                  edit_pass="edited_only",
              ),
              edit_guidance=dict(
                  **{**SPATIAL_PORTAL_EDIT_GUIDANCE, "scale": 2.2},
                  same_prompt=True,
              ),
              out_prefix="Video/h3_spatial_portal_pika_erasure"),
         "1970s disco roller rink (`t2va_disco_roller_rink`) zero-rewrite moving vertical_split Noir Wipe (`MiniMaxH3SpatialDirector`, x = 0.68 -> 0.50 -> 0.30) + `MiniMaxH3Steer(noir at +1.25, add_norm_matched_erasure, auto routing, edit_pass='edited_only')` -> `[F, H, W]` velocity mask on `MiniMaxH3EditGuider(same_prompt=True, first_step=0, streams='independent', scale=2.2, audio_scale=1.0)` + `MiniMaxH3DirectorHUD` export on Pika H3 Flex 6-step LCM"),
        ("h3_world_targets_genie_pika.json", "r2v-pika-world-targets-genie", "r2v",
         WORLD_TARGETS_REF2V_PROMPT,
         dict(length=141,
              ref_images=DPAD_SOUND_REF_IMAGES, ref_image_count=1,
              sprite_trajectory="from_director",
              sound_cues="from_director",
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              release_references=dict(
                  video_end_percent=DPAD_VIDEO_RELEASE_END,
                  audio_end_percent=SOUND_GUIDE_AUDIO_RELEASE_END,
              ),
              spatial_director=dict(mode="point_targets"),
              director_hud=dict(
                  title="GENIE D-PAD + POINT-AND-CLICK WORLD TARGETS",
                  subtitle="Clicked (x, y, t) targets trigger 3f SoundCues + localized crystal eruptions",
              ),
              edit_guidance=dict(
                  **WORLD_TARGETS_EDIT_GUIDANCE,
                  edits=_edit_guidance_text("ref2va_genie_world_targets"),
              ),
              out_prefix="Video/h3_world_targets_genie_pika"),
         "Genie D-Pad sprite + clicked `(x, y, t)` world target discs (`MiniMaxH3SpatialDirector mode='point_targets'`) driving `MiniMaxH3AppendSpriteTrajectory`, `3f`-snapped `MiniMaxH3SoundCues`, `MiniMaxH3EditGuider(mask, first_step=0, streams='video_only', scale=2.0)`, and `MiniMaxH3DirectorHUD` on Pika H3 Flex 6-step LCM"),
        ("h3_r2v_spatial_portal_pika.json", "r2v-pika-spatial-portal", "r2v",
         SPATIAL_PORTAL_REF2V_PROMPT,
         dict(length=141,
              ref_images=SPATIAL_PORTAL_REF_IMAGES, ref_image_count=1,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_director=True,
              director_hud=dict(
                  title="R2V REALITY PORTAL · [F, H, W] VELOCITY MASK",
                  subtitle="Inside lens: frozen bioluminescent cavern | Outside: <Picture 1> courtyard (0.0 Step-0 leak)",
              ),
              edit_guidance=dict(
                  **SPATIAL_PORTAL_EDIT_GUIDANCE,
                  edits=_edit_guidance_text("ref2va_spatial_reality_portal"),
              ),
              out_prefix="Video/h3_r2v_spatial_portal_pika"),
         "reference image + interactive 2D+time Reality Portal (`MiniMaxH3SpatialDirector`) -> `[F, H, W]` velocity mask on `MiniMaxH3EditGuider(first_step=0, streams='independent', scale=2.0, audio_scale=1.0)` + dual HUD/clean `VHS_VideoCombine` export on Pika H3 Flex 6-step LCM (SVD995 branch, `51`/`70` unwired)"),
        ("h3_i2v_spatial_portal_pika.json", "i2v-pika-spatial-portal", "i2v",
         SPATIAL_PORTAL_I2V_PROMPT,
         dict(length=141,
              first_frame=True,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_director=True,
              director_hud=dict(
                  title="I2V REALITY PORTAL · [F, H, W] VELOCITY MASK",
                  subtitle="Inside lens: bioluminescent cavern | Outside: <Picture 1> keyframe world (0.0 Step-0 leak)",
              ),
              edit_guidance=dict(
                  **SPATIAL_PORTAL_EDIT_GUIDANCE,
                  edits=_edit_guidance_text("i2va_spatial_reality_portal"),
              ),
              out_prefix="Video/h3_i2v_spatial_portal_pika"),
         "first frame + interactive 2D+time Reality Portal (`MiniMaxH3SpatialDirector` wired to `MiniMaxH3Resolution` `same as the picture`) -> `[F, H, W]` velocity mask on `MiniMaxH3EditGuider(first_step=0, streams='independent', scale=2.0, audio_scale=1.0)` + dual HUD/clean `VHS_VideoCombine` export on Pika H3 Flex 6-step LCM (SVD995 branch)"),
        ("h3_ref2v_dual_channel_cover.json", "r2v-dual-channel-cover", "r2v",
         DUAL_CHANNEL_COVER_REF2V_PROMPT,
         dict(ref_image_count=2, ref_audio=True,
              width=DUAL_CHANNEL_COVER_DEFAULTS["width"],
              height=DUAL_CHANNEL_COVER_DEFAULTS["height"],
              length=DUAL_CHANNEL_COVER_DEFAULTS["length"],
              steps=DUAL_CHANNEL_COVER_DEFAULTS["steps"],
              dual_channel_cover=True,
              out_prefix="Video/h3_ref2v_dual_channel_cover"),
         "2 reference stills + <Audio 1> voice/accompaniment ref + frozen single-channel guide audio -> 1-pass dual-channel audio unfreeze cover on Pure Base (`MiniMaxH3FreezeAudioChannel` -> `SplitSigmas(step=10)` -> `MiniMaxH3UnfreezeAudioChannel` -> `MiniMaxH3DecodeAudio`; experimental/parked)"),
        ("h3_ref2v_3ref_cover_2pass.json", "r2v-3ref-cover-2pass", "r2v",
         THREE_REF_COVER_REF2V_PROMPT,
         dict(ref_image_count=2, ref_audio=True,
              width=THREE_REF_COVER_DEFAULTS["width"],
              height=THREE_REF_COVER_DEFAULTS["height"],
              length=THREE_REF_COVER_DEFAULTS["length"],
              steps=THREE_REF_COVER_DEFAULTS["steps"],
              three_ref_cover=dict(pass1_prompt=THREE_REF_COVER_PASS1_PROMPT),
              out_prefix="Video/h3_ref2v_3ref_cover_2pass"),
         "2-pass 3-audio-ref full-stereo cover on Pure Base (`192f = 8.000s`, `39+51m`): Pass 1 freezes isolated source vocals (`MiniMaxH3FreezeAudio`) with `<Picture 1..2>` + verbatim `<d>` lyrics for lip-sync; Pass 2 freezes Pass-1 video (`MiniMaxH3AudioRefineMask(v=0,a=1)`) and denoises stereo audio from scratch (`denoise=1.0`) via `MiniMaxH3AudioRefRouter(melody_source='ref_audio_2', all gains=1.0, end=0.40)` over `<Audio 1>` isolated target vocal timbre (`4.50s`, `0->100%`), `<Audio 2>` source vocal melody guide (`8.00s`, dropped at `40%`), and `<Audio 3>` persistent instrumental backing bed (`2.50s`, `0->100%`) = `15.00s <= 15.0s` -> `MiniMaxH3DecodeAudio`"),
        # Plain H3 prompting at one frame on Pika (owner, 2026-11-10): a Pika
        # still is prompted as the video is, with no guide node and no
        # third-party LoRA. The one frame is the conditioning node's own
        # `single_frame` input. Rendered that day (`docs/image/h3_image_editing.md`).
        ("h3_pika_image_t2i.json", "pika-image-t2i", "t2v",
         PIKA_IMAGE_T2I_PROMPT,
         dict(single_frame=True,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              out_prefix="Image/h3_pika_image_t2i"),
         "text -> single-frame image on unet_fl2va + Pika H3 Flex 6-step LCM (SVD995 branch), the prompt in the base guide's three fields (MiniMaxH3Conditioning, single_frame)"),
        ("h3_pika_image_edit.json", "pika-image-edit", "r2v",
         PIKA_IMAGE_EDIT_PROMPT,
         dict(ref_images=(PLACEHOLDER_IMAGE_A,), ref_image_count=1,
              ref_size_policy="match", single_frame=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              out_prefix="Image/h3_pika_image_edit"),
         "picture + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch), the picture as <Picture 1> sized to the output and the prompt in the reference guide's six sections (MiniMaxH3ReferenceConditioning, single_frame)"),
        # The two plain Pika stills with MiniMaxH3Steer, so a vector can
        # be given to the edit form that needs no guide and no third-party
        # LoRA. Our conditioning nodes attach the section map, so every target
        # runs here (`description_only` on the edit still so <Subject 1> keeps
        # its <Picture 1> likeness); the guide graph below takes `non_vision`.
        # MiniMaxH3ReleaseReferences stays at its defaults on the edit still,
        # which never release the picture unless lowered (`docs/image/h3_image_editing.md`).
        ("h3_pika_image_t2i_control_vector.json", "pika-image-t2i-control-vector", "t2v",
         PIKA_IMAGE_T2I_PROMPT,
         dict(single_frame=True,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              control_vector=dict(
                  vector="film_16mm_1974",
                  strength=1.15,
              ),
              out_prefix="Image/h3_pika_image_t2i_control_vector"),
         "text -> single-frame image on unet_fl2va + Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3Steer (film_16mm_1974 at +1.15, add_norm_matched_erasure, auto-routed)"),
        ("h3_pika_image_edit_control_vector.json", "pika-image-edit-control-vector", "r2v",
         PIKA_IMAGE_EDIT_PROMPT,
         dict(ref_images=(PLACEHOLDER_IMAGE_A,), ref_image_count=1,
              ref_size_policy="match", single_frame=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              control_vector=dict(
                  vector="film_16mm_1974",
                  strength=1.15,
                  target="description_only",
                  release_references=True,
              ),
              out_prefix="Image/h3_pika_image_edit_control_vector"),
         "picture + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3Steer (film_16mm_1974 at +1.15, add_norm_matched_erasure, target=description_only, auto streams/band) and MiniMaxH3ReleaseReferences"),
        # A one-frame edit on Pika with no reference picture: the picture to
        # edit is the guide, and the prompt is one plain sentence. No edit LoRA
        # and no `vfx_edit:` opening since 2026-11-11 (owner); the renders of
        # 2026-11-10 in `docs/image/h3_image_editing.md` were made with both.
        # Node 5 is our `MiniMaxH3Conditioning(single_frame=True)` (0 references,
        # native `h3_span_masks`, no unused audio VAE loader).
        ("h3_probe_pika_image_guide_edit.json", "pika-image-guide-edit", "r2v",
         PIKA_STILL_EDIT_PROMPT,
         dict(ref_images_on=False,
              single_frame=True, guide_image=True, guide_file=PLACEHOLDER_IMAGE_A,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              out_prefix="Image/h3_probe_pika_image_guide_edit"),
         "guide image + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch), no edit LoRA and no reference picture (MiniMaxH3Conditioning(single_frame=True), MiniMaxH3GuideLatent(single_frame=True))"),
        ("h3_probe_pika_image_guide_edit_control_vector.json", "pika-image-guide-edit-control-vector", "r2v",
         PIKA_STILL_EDIT_PROMPT,
         dict(ref_images_on=False,
              single_frame=True, guide_image=True, guide_file=PLACEHOLDER_IMAGE_A,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              control_vector=dict(
                  vector="film_16mm_1974",
                  strength=1.15,
                  release_references=True,
              ),
              out_prefix="Image/h3_probe_pika_image_guide_edit_control_vector"),
         "guide image + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch), no edit LoRA, with MiniMaxH3Steer (film_16mm_1974 at +1.15, add_norm_matched_erasure, auto-routed) and MiniMaxH3ReleaseReferences"),
        # --- MiniMax-H3-Image, MiniMax's own still-image model (2026-11-11) ---
        # Our own chain, derived from the diffusers pipeline and the release
        # rather than from Comfy-Org's templates (`build_h3_image_api`). The
        # two defaults carry the release's worked cases at the release's
        # seeds, so each can be laid beside its picture on the model card.
        ("h3_image_t2i.json", "h3-image-t2i", "h3img_t2i", H3_IMAGE_T2I_PROMPT,
         dict(single_frame=True, out_prefix="Image/h3_image_t2i"),
         "text -> 16 MP image on MiniMax-H3-Image (int8 file, the six-step grid as written, size from megapixels and a shape)"),
        ("h3_image_lens.json", "h3-image-lens", "h3img_t2i", H3_IMAGE_LENS_THOUGHT,
         dict(single_frame=True, encoder_lens=H3_IMAGE_LENS, megapixels=H3_IMAGE_MIN_GENERATION_MEGAPIXELS,
              generate_megapixels=H3_IMAGE_MIN_GENERATION_MEGAPIXELS, shape="1:1", seed=H3_IMAGE_LENS_SEED,
              out_prefix="Image/h3_image_lens"),
         "thought + tail -> 4 MP image on MiniMax-H3-Image from row 0 and the tail's rows of one encoder layer (MiniMaxH3EncoderLens; the thought's own rows never reach the DiT)"),
        ("h3_image_hidden_preamble.json", "h3-image-hidden-preamble", "h3img_t2i", H3_IMAGE_HIDDEN_PREAMBLE_PROMPT,
         dict(single_frame=True,
              hidden_preamble=dict(
                  preamble=H3_IMAGE_HIDDEN_PREAMBLE_BRIEF,
                  layer=50,
                  norm="body_keep_first",
                  drop_row0=False,
              ),
              out_prefix="Image/h3_image_hidden_preamble"),
         "invisible art-direction preamble + prompt -> 16 MP (4 MP delivered) image on MiniMax-H3-Image (`MiniMaxH3HiddenPreamble` + `MiniMaxH3EmptyLatent(mode='image')`, dropping preamble rows before the DiT; single Qwen3-VL encode)"),
        ("h3_image_lens_blend.json", "h3-image-lens-blend", "h3img_t2i", H3_IMAGE_LENS_BLEND_THOUGHT_A,
         dict(single_frame=True,
              lens_blend=dict(
                  thought_b=H3_IMAGE_LENS_BLEND_THOUGHT_B,
                  tail="A photograph of it.",
                  layer=50,
                  norm="body_keep_first",
                  alpha=0.5,
                  keep_row0=True,
              ),
              megapixels=H3_IMAGE_MIN_GENERATION_MEGAPIXELS,
              generate_megapixels=H3_IMAGE_MIN_GENERATION_MEGAPIXELS,
              shape="1:1",
              seed=H3_IMAGE_LENS_SEED,
              out_prefix="Image/h3_image_lens_blend"),
         "two thoughts + shared tail -> 4 MP zero-training concept hybrid on MiniMax-H3-Image (2x `MiniMaxH3EncoderLens` -> `MiniMaxH3LensBlend(alpha=0.5, keep_row0=True)` row-wise SLERP)"),
        ("h3_image_edit.json", "h3-image-edit", "h3img_edit", H3_IMAGE_EDIT_PROMPT,
         dict(single_frame=True, out_prefix="Image/h3_image_edit"),
         "picture + text -> 16 MP edited image at the picture's shape on MiniMax-H3-Image (the picture as <Picture 1>, read at its own size)"),
        ("h3_image_t2i_heylook.json", "h3-image-t2i-heylook", "h3img_t2i", H3_IMAGE_T2I_INSTRUCTION,
         dict(single_frame=True, heylook=True, out_prefix="Image/h3_image_t2i_heylook"),
         "short text -> heylook local prompt expander -> 16 MP image on MiniMax-H3-Image (caption and shape from MiniMaxH3ImagePromptExpander)"),
        ("h3_image_edit_heylook.json", "h3-image-edit-heylook", "h3img_edit", H3_IMAGE_EDIT_INSTRUCTION,
         dict(single_frame=True, heylook=True, out_prefix="Image/h3_image_edit_heylook"),
         "picture + short edit instruction -> heylook local VLM prompt expander -> 16 MP edited image on MiniMax-H3-Image (caption and shape from MiniMaxH3ImagePromptExpander)"),
        ("h3_image_t2i_control_vector.json", "h3-image-t2i-control-vector", "h3img_t2i", H3_IMAGE_T2I_PROMPT,
         dict(single_frame=True,
              control_vector=dict(
                  vector="noir",
                  strength=1.15,
              ),
              out_prefix="Image/h3_image_t2i_control_vector"),
         "text -> 16 MP (4 MP delivered) image on MiniMax-H3-Image with native h3_image MiniMaxH3Steer (noir at +1.15, add_norm_matched_erasure, auto-routed)"),
        ("h3_image_edit_control_vector.json", "h3-image-edit-control-vector", "h3img_edit", H3_IMAGE_EDIT_PROMPT,
         dict(single_frame=True,
              control_vector=dict(
                  vector="film_16mm_1974",
                  strength=1.15,
                  release_references=dict(end_percent=0.5, clean_level=0.999),
              ),
              out_prefix="Image/h3_image_edit_control_vector"),
         "picture + text -> edited image at the picture's shape on MiniMax-H3-Image with native h3_image MiniMaxH3Steer (film_16mm_1974 at +1.15, add_norm_matched_erasure, auto-routed) and MiniMaxH3ReleaseReferences(end_percent=0.5, clean_level=0.999)"),
        ("h3_image_t2i_spatial_query_router.json", "h3-image-t2i-spatial-query-router", "h3img_t2i",
         H3_IMAGE_VINTAGE_CLOCKMAKER_PROMPT,
         dict(single_frame=True,
              spatial_query_router=dict(
                  region_prompt=H3_IMAGE_CYBER_CLOCKMAKER_PROMPT,
                  x_start=0.50,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation="early_0_24",
                  audio_zone="base",
              ),
              out_prefix="Image/h3_image_t2i_spatial_query_router"),
         "text -> 16 MP (4 MP delivered) seamless split-world image on MiniMax-H3-Image with MiniMaxH3SpatialQueryRouter(isolation='early_0_24': vintage brass clockmaker Left | cybernetic neon clockmaker Right)"),
        ("h3_image_t2i_self_mask_router.json", "h3-image-t2i-self-mask-router", "h3img_t2i",
         H3_IMAGE_T2I_PROMPT,
         dict(single_frame=True,
              self_mask_router=dict(
                  region_prompt=H3_IMAGE_EMERALD_GEODE_PROMPT,
                  mask_source="text_phrase",
                  target_phrase="bread",
                  threshold_z=1.35,
                  softness=0.25,
                  dilation_passes=0,
                  isolation="mid_20_34_shield",
                  audio_zone="base",
                  invert=False,
                  start_percent=0.0,
                  end_percent=1.0,
                  replay_step0=True,
              ),
              out_prefix="Image/h3_image_t2i_self_mask_router"),
         "text -> 16 MP (4 MP delivered) zero-coordinate noun self-masking on MiniMax-H3-Image: MiniMaxH3SelfMaskRouter(mask_source='text_phrase', target_phrase='bread', isolation='mid_20_34_shield', replay_step0=True) transforms woven-basket bread into emerald quartz crystal geodes while keeping surrounding foods photoreal"),
        # The bf16 arms (the release written whole by `bench/convert_h3_image_dit.py`, with INT8
        # attention and with core's exact attention, for both cases) were rendered on 2026-11-11
        # and their four probe graphs removed the same day with the file, at the owner's word:
        # `bench/results/2026-11-11_h3_image_weights.md` has what they showed. To ask again, write
        # the file and build `build_h3_image_api(task, unet=H3_IMAGE_UNET_BF16, attention=None)`.
    )

    # The 2026-09-26 distill run (owner): `_savelat` probe twins of exactly the
    # graphs the run renders, each saving the latent its decoders read, so
    # later routing experiments reuse these latents without re-rendering. Built
    # from the source entry, so a twin cannot drift from it. The FlashGen and
    # FastH3 twins, and the route 3 step switch (FlashGen, then PDD8), were
    # retired on 2026-11-04; the PDD twins (`_savelat` and `_x0` of the PDD
    # graphs, the refine probe's, and the PDD8 finisher grid's), the PDD
    # schedule tests at 16 and 32 steps, and the PDD8-then-base step switches
    # (open_experiments #37) went the same day with PDD's primary use
    # (`docs/ops/roadmap.md`, "Closed lanes"). They are in git.
    _SAVELAT_OF = ("h3_text_to_video",)
    _by_name = {e[0]: e for e in GRAPHS}
    # The base on Euler over PDD's own 32-point grid, the path its heads were
    # distilled from (docs/core/h3_distills.md, "Tests that would move this
    # section", 2026-09-26).
    _euler32_tests = (
        ("h3_probe_t2v_base_euler32.json", "t2v-base-euler32", "t2v", LONG_T2V_PROMPT,
         dict(sampler_name="euler", steps=32, out_prefix="Video/h3_probe_t2v_base_euler32"),
         "the base on Euler at 32 steps: PDD's teacher path, sharing the distills' starting noise"),
        # The fair base-versus-distill pair (P4 in
        # bench/results/2026-09-26_distill_run_predictions.md) was
        # `h3_probe_t2v_base_euler16`: the base at its own 16 steps, but on
        # Euler, so it shared the distills' starting noise. Since 2026-10-05
        # that is `h3_text_to_video` itself (h3_config.SAMPLING), so the probe
        # and its `_savelat` twin were retired as duplicates of it. FastH3's
        # VSA-off texture probe was retired on 2026-11-04.
    )

    _twins = []
    for fname, label, task, prompt, extra, note in (
            [_by_name[f + ".json"] for f in _SAVELAT_OF] + list(_euler32_tests)):
        stem = fname.removesuffix(".json")
        twin_extra = dict(extra, save_latents=True,
                          out_prefix=extra.get("out_prefix", f"Video/{stem}") + "_savelat")
        if extra.get("audio_refine"):
            twin_extra["probe_frozen_rows"] = True
        _twins.append((f"{stem}_savelat.json", f"{label}-savelat", task, prompt, twin_extra,
                       f"{note}; saves its latents (the 2026-09-26 distill run)"))
    for fname, label, task, prompt, extra, note in _euler32_tests:  # base-Euler-32
        stem = fname.removesuffix(".json")
        _twins.append((f"{stem}_x0.json", f"{label}-x0", task, prompt,
                       dict(extra, save_latents=True, probe_step_x0=True,
                            out_prefix=extra.get("out_prefix", f"Video/{stem}") + "_x0"),
                       f"{note}; saves every step's x0 and the final latent (one or two renders only)"))
    # The daily graphs (h3_config.DAILY_GRAPHS). Derived from the probe or
    # shipped entry, so a daily graph cannot drift from the graph it was
    # promoted from; made after the twins, so it has none. The probes and their `_savelat` twins keep their names
    # and folder: arms files, the reproduction guard and dated records cite
    # them.
    _probes = {e[0]: e for e in GRAPHS}
    _daily = tuple(
        (f"{name}.json", name.removeprefix("h3_").replace("_", "-"), _probes[src][2], _probes[src][3],
         dict(_probes[src][4], daily=True, out_prefix=f"Video/{name}"),
         f"daily: {_probes[src][5]}")
        for name, src in DAILY_GRAPHS.items())
    _PREVIEW_COMPANIONS: tuple[tuple[str, str, bool], ...] = (
        ("h3_preview_pika_t2v", "h3_text_to_video_pika.json", True),
        ("h3_preview_pika_fl2va", "h3_first_last_frame_pika.json", True),
        ("h3_preview_pika_ref2va", "h3_image_ref_plus_text_to_video_pika.json", True),
        ("h3_preview_image_t2i", "h3_image_t2i.json", False),
        ("h3_preview_image_edit", "h3_image_edit.json", False),
        ("h3_preview_pika_image_t2i", "h3_pika_image_t2i.json", False),
        ("h3_preview_pika_image_edit", "h3_pika_image_edit.json", False),
    )
    _previews = tuple(
        (f"{name}.json", name.removeprefix("h3_").replace("_", "-"), _probes[src][2], _probes[src][3],
         dict(
             _probes[src][4],
             preview_override=True,
             **(dict(daily=True, out_prefix=f"Video/{name}") if is_vid else dict(single_frame=True, out_prefix=f"Image/{name}")),
         ),
         f"interactive taeh3{' ' if is_vid else '_image '}preview companion: {_probes[src][5]}")
        for name, src, is_vid in _PREVIEW_COMPANIONS)
    GRAPHS = GRAPHS + _euler32_tests + tuple(_twins) + _daily + _previews

    if args.list_scenes:
        for name, text in T2V_SCENES.items():
            first = next(l for l in text.splitlines() if l and not l.endswith(":"))
            print(f"{name:<12} {first[:64]}")
        return 0

    if args.print_scene:
        if args.print_scene not in T2V_SCENES:
            raise SystemExit(f"no scene named {args.print_scene!r}. "
                             f"Have: {', '.join(T2V_SCENES)}")
        # JSON, not raw: `--set` parses its VALUE as JSON, and these prompts
        # carry newlines and quotes that a raw paste would break on.
        print(json.dumps(T2V_SCENES[args.print_scene]))
        return 0

    if args.dump_prompts:
        # The authoritative `api filename -> prompt` map.
        #
        # Exists so a consumer can compare a shipped graph against ITS OWN
        # expected prompt. `bench/check_ref_prompt_labels.py` used to
        # re-enumerate `_ref_prompt`'s whole argument space and assert set
        # membership, which failed two ways: the enumeration had to be widened
        # by hand every time the signature grew (missed `images` becoming a
        # tuple in 2026-08-16, missed `scene=` until 2026-08-28), and set
        # membership cannot tell two arms apart -- an arm carrying a DIFFERENT
        # arm's prompt was a legal string and passed green. Both classes are
        # gone if the comparison is per graph, and this is the only place that
        # knows which prompt belongs to which graph.
        # `length`/`last_frame`/`first_frame` come from the BUILDER'S OWN
        # signature, not from constants repeated here, so a changed default
        # moves this with it instead of leaving it quietly wrong.
        import inspect as _inspect
        _p = _inspect.signature(build_api).parameters

        def _dump_entry(task, prompt, extra):
            main_p = resolve_default_prompt(
                task, prompt,
                length=graph_length(extra),
                last_frame=extra.get("last_frame", _p["last_frame"].default),
                first_frame=extra.get("first_frame", _p["first_frame"].default),
            )
            qr = extra.get("query_router")
            if isinstance(qr, dict) and ("audio_prompt" in qr or "video_prompt" in qr):
                out_list = [main_p]
                if "audio_prompt" in qr:
                    out_list.append(qr["audio_prompt"])
                if "video_prompt" in qr:
                    out_list.append(qr["video_prompt"])
                return out_list
            sqr = extra.get("spatial_query_router")
            if isinstance(sqr, dict) and "region_prompt" in sqr and not sqr.get("same_prompt"):
                return [main_p, sqr["region_prompt"]]
            smr = extra.get("self_mask_router")
            if isinstance(smr, dict) and "region_prompt" in smr and not smr.get("same_prompt"):
                return [main_p, smr["region_prompt"]]
            trc = extra.get("three_ref_cover")
            if isinstance(trc, dict) and "pass1_prompt" in trc:
                return [main_p, trc["pass1_prompt"]]
            return main_p

        print(json.dumps({
            fname.removesuffix(".json") + "_api.json": _dump_entry(task, prompt, extra)
            for fname, _label, task, prompt, extra, _note in GRAPHS}))
        return 0

    if args.dump_graphs:
        # The authoritative `api path -> what the graph is` map, for
        # `bench/build_index.py`'s workflows index. `GRAPHS` is local to this
        # function and grows after its literal (`_daily`, `_twins`, ...), so
        # no reader outside can see the note any other way. Paths come from
        # `_graph_dir`, the same call the writer makes, so a graph that moves
        # folder moves here with it.
        print(json.dumps({
            str((_graph_dir(out, extra, fname) / fname.replace(".json", "_api.json"))
                .relative_to(out)):
                {"label": label, "task": task, "note": note}
            for fname, label, task, _prompt, extra, note in GRAPHS}))
        return 0

    if args.list_prompts or args.print_prompt:
        want = (args.print_prompt or "").removesuffix(".json").removeprefix("h3_")
        hit = False
        for fname, label, task, prompt, _extra, note in GRAPHS:
            short = fname.removesuffix(".json").removeprefix("h3_")
            text = prompt if prompt is not None else {
                "t2v": T2V_PROMPT, "i2v": I2V_PROMPT, "r2v": R2V_PROMPT}[task]
            if args.list_prompts:
                print(f"{short:<34} {label:<20} {text.splitlines()[0][:44]}")
            elif short == want or label == want:
                print(text)
                hit = True
        if args.print_prompt and not hit:
            raise SystemExit(
                f"no graph named {args.print_prompt!r}. "
                f"Run --list-prompts to see them.")
        return 0

    # SOL IS ALWAYS ON BY DEFAULT in every video workflow (except image workflows).
    # The owner's standing direction (2026-08-17): Sol-Attn is always default set to ON
    # on every workflow we use (except pure image single-frame workflows).
    # If a specific test needs to bypass it, it can be bypassed explicitly with sol_on=False,
    # but the canonical shipped default across all video workflows is ON.
    # Every shipped graph is API format: the editor loads one by input name
    # and arranges it, and every runner drives it over /prompt.
    alt_chain = args.chain != DEFAULT_DENSE_CHAIN
    if alt_chain and Path(args.out).resolve() == HERE.resolve():
        raise SystemExit(
            f"--chain {args.chain} would write over the shipped tree, which every check "
            f"reads as the {DEFAULT_DENSE_CHAIN!r} chain. Give it its own --out, or change "
            "h3_config.DEFAULT_DENSE_CHAIN to move the shipped tree itself.")
    for fname, label, task, prompt, extra, note in GRAPHS:
        if alt_chain and not _takes_default_chain(extra):
            continue
        # Applied on the shipped chain too, so that changing
        # h3_config.DEFAULT_DENSE_CHAIN moves every key of the chain (the
        # sage chain's mode, not only its node) rather than the node alone.
        if _takes_default_chain(extra):
            extra = _on_chain(extra, args.chain)
        sage_on, sol_on, _dense_mode = _attention_plan(extra)
        api_extra = {k: v for k, v in extra.items()
                     if k not in ("sol_on", "dense_attn", "sol_overrides", "distill_experiment", "daily", "preview_override")}
        # The instrumented twins keep the historical shared 2048-upscale still
        # inputs: their renders are compared byte for byte with earlier ones
        # (`h3_config.REF_QWEN_SHORT_EDGE`).
        if fname.removesuffix(".json").endswith(("_savelat", "_x0")):
            api_extra.setdefault("ref_upscale", True)
            api_extra.setdefault("ref_qwen_short_edge", 0)
        if task in ("h3img_t2i", "h3img_edit"):
            wf = build_h3_image_api(task, prompt=prompt, **api_extra)
        else:
            wf = build_api(task, sage=sage_on,
                           prompt=prompt,
                           sol=(_sol_with_overrides(extra) if sol_on else None),
                           **({"dense_backend": DENSE_BACKEND_NODE["attention"]}
                              if _dense_mode == "ck" else {}),
                           **{**api_extra, "length": graph_length(api_extra)})
        if extra.get("preview_override"):
            _wire_kj_preview_override(wf, single_frame=bool(extra.get("single_frame")))
        if alt_chain:
            _suffix_output_prefixes(wf, args.chain)
        p = _graph_dir(out, extra, fname) / fname.replace(".json", "_api.json")
        written.append((label, p, wf))
        print(f"  {p.name}: {note}")

    # Decodes a saved latent pair (`draft_decode` or `save_latents`) with no
    # sampling. Its latent names are placeholders in the shape SaveLatent writes
    # for a `_savelat` twin's first run; set both to the pair a run wrote (the
    # counters advance together). The shipped draft graph was retired on
    # 2026-09-26 (owner: not worth it); the switch and this graph stay.
    if not alt_chain:
        _saved = "latents/text_to_video_flashgen_savelat"
        wf = build_decode_saved_latent(f"{_saved}_video_00001_.latent [output]",
                                       f"{_saved}_audio_00001_.latent [output]")
        p = out / "distill_experiments" / "h3_decode_saved_latent_api.json"
        written.append(("decodesavedlatent", p, wf))
        print(f"  {p.name}: a draft's saved latents through the real video decoder, no sampling")

    # Bench copies carrying MiniMaxH3ProvenanceStamp. Deliberately NOT the
    # shipped graphs: the stamp reads another pack's closure internals, so it
    # breaks when that pack changes, and a bench is where breakage is cheap.
    bench = out / "bench"
    if not alt_chain:
        bench.mkdir(parents=True, exist_ok=True)
    # The t2v bench pair renders BENCH_T2V_PROMPT, a bank scene chosen for
    # its failure surfaces (a figure at distance, a painted sign, dialogue,
    # a silent bystander) and NOT the covered-market scene the shipped t2v
    # graphs carry: until 2026-09-03 every bench and capture number came
    # from that one scene. Owner's call; the pair shares prompt, seed and
    # length so the two are a matched pair.
    #
    # `_dense_stamped` is the TRUE BASELINE: no sage node, no Sol node, no
    # LoRA -- the DiT and encoder every graph loads under ComfyUI's stock
    # attention at the base step count, i.e. the render you would otherwise
    # make on this box. Until 2026-09-17 a SageChainAssert in `require_absent`
    # mode made this render raise if anything patched attention on the model;
    # no generated graph carries that node now, so the baseline is a baseline
    # by its wiring alone. The `_stamped` graph beside it is the repo's older "dense"
    # convention, sage alone; every speedup number before 2026-09-03 was
    # relative to that, not to this. Outside check_attention_defaults'
    # scope like every bench graph.
    # The bench copies name their own kernels and belong to the shipped tree
    # alone; an alternate-chain set is the default-taking graphs and nothing else.
    for fname, task, prompt, sage in () if alt_chain else (
        ("h3_text_to_video_dense_stamped_api.json", "t2v", BENCH_T2V_PROMPT, False),
        ("h3_text_to_video_stamped_api.json", "t2v", BENCH_T2V_PROMPT, True),
        ("h3_image_ref_plus_text_to_video_stamped_api.json", "r2v", None, True),
        ("h3_first_frame_to_video_stamped_api.json", "i2v", None, True),
    ):
        wf = build_api(task, sage=sage, length=LONG_LENGTH,
                       sol=None, prompt=prompt, stamp=True,
                       # A bench graph is an instrument: historical 2048-upscale
                       # shared copy, as every record taken on it was.
                       ref_upscale=True, ref_short_edge=2048,
                       ref_qwen_short_edge=0)
        p = bench / fname
        written.append((f"{task}-stamped", p, wf))

    def flush():
        """Write every graph. Called only once nothing has objected.

        Writes used to happen inline, as each graph was built, and validation
        ran afterwards over what was already on disk. So a red build still
        SHIPPED its graphs and merely reported a nonzero exit -- which is how
        `MiniMaxH3AppendRefImage` corrupted 40 UI graphs on 2026-08-25 and
        stayed corrupted: the failure was printed every time anyone
        regenerated, and the bad files were already written by then.

        Nothing is written now until the validators and the staleness verdict
        have both passed. A failed build leaves the tree
        exactly as it found it.
        """
        for _t, path, doc in written:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
            print(f"wrote {path.name}")

    if args.no_validate:
        flush()
        return 0
    oi = load_object_info(args.object_info)
    errs = []
    for _t, p, wf in written:
        errs += validate_api(wf, oi, p.name)
    # The core-node probe carries core's defaults as a copy; read them back.
    if any(n.get("class_type") == SOL_CORE_NODE
           for _t, _p, wf in written for n in wf.values()):
        errs += core_sol_defaults_drift(oi)
    if errs:
        print("\nvalidation FAILED -- NOTHING WRITTEN, the tree is unchanged:")
        for x in errs:
            print("  " + x)
        return 1
    verdict, details = object_info_is_stale(oi, args.object_info)
    if verdict in ("stale", "blind"):
        if verdict == "stale":
            print("\nREFUSING to report a clean validation: the served schema "
                  "disagrees with this pack's code on disk, so the graphs "
                  "above were checked against a schema that is not the one "
                  "they will run under. Restart ComfyUI and run this again.")
        else:
            print("\nREFUSING to report a clean validation: this pack's own "
                  "schema could not be read, so whether the server is stale "
                  "was never established. The graphs above were checked "
                  "against a schema nothing confirmed.")
        for x in details:
            print("  " + x)
        return 1
    flush()
    unlisted: dict[str, int] = {}
    for _t, _p, wf in written:
        for fname_ in set(unlisted_input_files(wf, oi)):
            unlisted[fname_] = unlisted.get(fname_, 0) + 1
    if unlisted:
        print("\nnote: file inputs the server's input folder does not list (a graph that names one "
              "is refused by the server until the file is there or the input is changed):")
        for fname_, count in sorted(unlisted.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {fname_}: {count} graph(s)")
    note = ("served schema matches this pack's code on disk" if verdict == "matches"
            else details[0])
    print(f"\nvalidated {len(written)} graphs against {args.object_info}: ok "
          f"({note})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
