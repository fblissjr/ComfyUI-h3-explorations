#!/usr/bin/env python3
"""Offline checks for heylook-driven auto-edit guidance (`auto_edit_prompt.py` + `heylook_client.py`).

Exercises concept discovery & `[concept]` / `[vector]` TOML parsing, lossless H3 section
splitting & scope gating, `section_edits` + `edit_lines` invariant enforcement (dialogue `<d>`,
`[Shot N]`, `(S1)`, `<Subject/Picture/Video/Audio N>`, `<|...|>` special tokens, `[task]`,
`<Audio N>` retention lock, hallucinated section & malformed line repairs), 4-axis `EditPlan`
compilation into `MiniMaxH3EditGuider` & `MiniMaxH3ReleaseReferences`, in-process LRU cache
with `mtime_ns` invalidation, URL resolution precedence, capability-gated `reasoning_effort`,
loopback HTTP SSE mock (thinking stream, 1-shot APC repair, 503 retry with fresh `X-Request-ID`,
mid-stream error, interrupt cancel `DELETE`, disabled passthrough), and shipped workflows.

Zero GPU, zero CUDA, and zero LAN network calls.

    CUDA_VISIBLE_DEVICES="" <comfy venv python> bench/check_auto_edit_prompt.py
"""

from __future__ import annotations

import dataclasses
import http.server
import json
import os
from pathlib import Path
import re
import socketserver
import sys
import tempfile
import threading
import time
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _lib  # noqa: E402

_lib.bootstrap()
if str(REPO) not in sys.path:
    sys.path.append(str(REPO))

import torch  # noqa: E402

import auto_edit_prompt as aep  # noqa: E402
import release_references as rel_refs  # noqa: E402
from steering import midlayer as ml  # noqa: E402
import edit_guidance as eg  # noqa: E402
import heylook_client as hlc  # noqa: E402
from workflows import h3_config, prompts as wf_prompts  # noqa: E402


FAILURES: list[str] = []


def ok(cond: bool, label: str, detail: str = "") -> None:
    if cond:
        print(f"  ok    {label}")
    else:
        msg = f"  FAIL  {label}" + (f" -- {detail}" if detail else "")
        print(msg)
        FAILURES.append(label)


def refuses(label: str, fn, needle: str = "") -> None:
    try:
        fn()
    except Exception as exc:
        if needle and needle.lower() not in str(exc).lower():
            print(f"  FAIL  {label} -- wrong error: {exc!r} (expected {needle!r})")
            FAILURES.append(label)
        else:
            print(f"  ok    refuses: {label}")
        return
    print(f"  FAIL  {label} -- did not raise")
    FAILURES.append(label)


SAMPLE_T2VA = (
    "summary:\n"
    "[text to video] A single continuous tracking shot through a busy daylight market.\n\n"
    "detailed_description:\n"
    "The target video is in a cinematic live-action style.\n"
    "[Shot 1] The camera dollies forward along wet stone paving past canvas stalls. "
    "The butcher with a gruff baritone (S1) calls out: <d>[English] Fresh catch today!</d> "
    "A chalkboard sign reads <|caption_start|>FRESH MARKET<|caption_end|> beside hanging lanterns.\n\n"
    "overall_soundscape:\n"
    "Soft footsteps on dry cobblestones, distant harbor gulls, and quiet wooden cart wheels.\n\n"
    "non_diegetic_music:\n"
    "N/A"
)

SAMPLE_REF2VA = (
    "subject_definitions:\n"
    "<Subject 1> is the woman in <Picture 1>, wearing a pale wool coat with a camera strap.\n\n"
    "summary:\n"
    "[reference generation] <Subject 1> stands at a harbor pier in morning fog.\n\n"
    "retention_analysis:\n"
    "<Subject 1> (appears in [Shot 1]): fully_preserved - face, hair, and pale wool coat are retained.\n"
    "<Audio 1>: fully_copy - voice timbre stays identical.\n\n"
    "detailed_description:\n"
    "In <Subject 1>'s harbor scene, <Subject 1> wears the pale wool coat from <Picture 1> and "
    "turns toward the water: <d>[English] Wait for the ferry.</d><|cutoff|>\n\n"
    "overall_soundscape:\n"
    "Gentle harbor waves lapping against wooden pilings.\n\n"
    "non_diegetic_music:\n"
    "N/A"
)


class _DummyDM:
    pass


class _DummyModel:
    def __init__(self) -> None:
        self.model_options: dict[str, Any] = {}
        self.dm = _DummyDM()

    def is_dynamic(self) -> bool:
        return False

    def clone(self):
        cloned = _DummyModel()
        cloned.model_options = dict(self.model_options)
        cloned.dm = self.dm
        return cloned

    def get_model_object(self, name: str):
        if name == "diffusion_model":
            return self.dm
        return None


def check_concepts_and_sections() -> None:
    print("[1/5] concept cards, TOML discovery priority, and lossless H3 section invariants")
    options = aep.list_concept_options()
    ok(options[0] == "none" and "cyberpunk_neon_rain" in options and "reverb_cathedral" in options,
       "list_concept_options includes bank concepts with 'none' first")

    brief_cv = aep.load_concept_brief("cyberpunk_neon_rain", exemplar_count=2)
    ok(brief_cv.source_kind == "control_vector" and len(brief_cv.exemplars) == 2 and brief_cv.title,
       "load_concept_brief reads prompt_bank/control_vectors/*.toml with sampled exemplars")

    # All cataloged concept options (including [vector] TOMLs sitting in data/edit_concepts/) must load cleanly.
    load_failures: list[tuple[str, str]] = []
    for opt in options[1:]:
        try:
            aep.load_concept_brief(opt, exemplar_count=2)
        except Exception as exc:
            load_failures.append((opt, str(exc)))
    ok(len(load_failures) == 0,
       f"all {len(options) - 1} concept options load cleanly (0 failures)",
       f"failures={load_failures[:5]}")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ec_dir = root / "edit_concepts"
        dcv_dir = root / "data_cv"
        bcv_dir = root / "bank_cv"
        for d in (ec_dir, dcv_dir, bcv_dir):
            d.mkdir()
        (bcv_dir / "cyberpunk_neon_rain.toml").write_text(
            '[vector]\nname = "Bank"\nquality = "bank q"\na_side = "a"\nb_side = "b"\n'
            '[[pair]]\na = "sunny alley"\nb = "neon rain alley"\n',
            encoding="utf-8",
        )
        (dcv_dir / "cyberpunk_neon_rain.toml").write_text(
            '[vector]\nname = "DataCV"\nquality = "data q"\na_side = "a"\nb_side = "b"\n'
            '[[pair]]\na = "sunny alley"\nb = "rain alley"\n',
            encoding="utf-8",
        )
        (ec_dir / "cyberpunk_neon_rain.toml").write_text(
            '[concept]\nname = "Custom Cyberpunk"\n'
            'intent = "Shift lighting to soaked neon twilight"\n'
            'notes = "category=lighting_look; 1x prompt preset — black out daylight windows; pair foo + bar"\n'
            'target_scope = "scene_and_soundscape"\n'
            'timing = "ramp_in"\n'
            'visual_changed = true\n'
            'audio_changed = true\n'
            'preserve_step0_layout = true\n'
            'deforms_ref_silhouette = false\n'
            '[[example]]\nsection = "description"\na = "daylight market"\nb = "neon-lit night market"\n',
            encoding="utf-8",
        )
        (ec_dir / "vec_in_concepts.toml").write_text(
            '[vector]\nname = "vec_in_concepts"\nquality = "floodwater"\n'
            'a_side = "dry"\nb_side = "ankle-deep floodwater"\nmode = "t2va"\nframe = "scene"\n'
            '[[pair]]\na = "A quiet dry street." \nb = "Ankle-deep floodwater ripples across the street."\n',
            encoding="utf-8",
        )
        brief_vec_in_ec = aep.load_concept_brief(
            "vec_in_concepts",
            concepts_dir=ec_dir,
            data_cv_dir=dcv_dir,
            bank_cv_dir=bcv_dir,
        )
        ok(brief_vec_in_ec.source_kind == "control_vector" and brief_vec_in_ec.b_side == "ankle-deep floodwater",
           "resolve_concept_path loads [vector] TOMLs placed inside edit_concepts dir without crashing")
        brief_prio = aep.load_concept_brief(
            "cyberpunk_neon_rain",
            concepts_dir=ec_dir,
            data_cv_dir=dcv_dir,
            bank_cv_dir=bcv_dir,
        )
        ok(brief_prio.source_kind == "edit_concept"
           and brief_prio.title == "Custom Cyberpunk"
           and brief_prio.timing_hint == "ramp_in"
           and brief_prio.axis_hints.get("audio_changed") is True,
           "data/edit_concepts/*.toml wins priority over data/control_vectors/ and prompt_bank/control_vectors/")
        usr_prompt_with_hints = aep.build_auto_edit_user_prompt(
            original=SAMPLE_T2VA,
            allowed_sections=("detailed_description", "overall_soundscape"),
            allow_retention_relax=False,
            rewrite_mode="section_edits",
            concept_brief=brief_prio,
            edit_intent="",
            has_images=False,
        )
        ok("MANDATORY CREATIVE CONCEPT" in usr_prompt_with_hints
           and "black out daylight windows" in usr_prompt_with_hints
           and "category=" not in usr_prompt_with_hints
           and "pair foo" not in usr_prompt_with_hints
           and "Concept default axis hints" in usr_prompt_with_hints
           and "Concept default temporal_curve: ramp_in" in usr_prompt_with_hints
           and "Silhouette/medium overhaul active" not in usr_prompt_with_hints
           and "## section:" in usr_prompt_with_hints
           and "JSON" not in usr_prompt_with_hints,
           "build_auto_edit_user_prompt surfaces MANDATORY CONCEPT, cleaned notes, axis_hints, timing_hint, and Markdown task")

        sys_sec = aep._read_system_prompt_file("section_edits")
        sys_el = aep._read_system_prompt_file("edit_lines")
        ok("## section:" in sys_sec and "no JSON" in sys_sec
           and "## edit_lines" in sys_el and "no JSON" in sys_el,
           "auto-edit system prompt files use Markdown output contract without JSON object rules")

        deform_brief = dataclasses.replace(
            brief_prio,
            axis_hints={**brief_prio.axis_hints, "deforms_ref_silhouette": True, "preserve_step0_layout": False},
        )
        usr_prompt_deform = aep.build_auto_edit_user_prompt(
            original=SAMPLE_T2VA,
            allowed_sections=("detailed_description",),
            allow_retention_relax=False,
            rewrite_mode="section_edits",
            concept_brief=deform_brief,
            edit_intent="",
            has_images=True,
        )
        ok("Silhouette/medium overhaul active" in usr_prompt_deform,
           "build_auto_edit_user_prompt emits silhouette/medium overhaul cue when deforms_ref_silhouette=True")

    lead, chunks = aep.parse_h3_sections(SAMPLE_T2VA)
    rebuilt = aep.reassemble_h3_sections(lead, chunks, {c.name: c.body for c in chunks})
    ok(rebuilt == SAMPLE_T2VA, "parse_h3_sections + reassemble_h3_sections round-trips SAMPLE_T2VA bitwise")

    lead_r, chunks_r = aep.parse_h3_sections(SAMPLE_REF2VA)
    rebuilt_r = aep.reassemble_h3_sections(lead_r, chunks_r, {c.name: c.body for c in chunks_r})
    ok(rebuilt_r == SAMPLE_REF2VA, "parse_h3_sections + reassemble_h3_sections round-trips SAMPLE_REF2VA bitwise")

    _sc_snd, allowed_snd = aep.resolve_allowed_sections(
        SAMPLE_T2VA, "soundscape_only", allow_retention_relax=True, concept_brief=None, has_edit_intent=True
    )
    ok(allowed_snd == ("overall_soundscape", "non_diegetic_music"),
       "soundscape_only restricts allowed sections strictly to audio sections")

    _sc_ref, allowed_ref = aep.resolve_allowed_sections(
        SAMPLE_REF2VA, "scene_only", allow_retention_relax=True, concept_brief=None, has_edit_intent=True
    )
    ok("retention_analysis" in allowed_ref and "overall_soundscape" not in allowed_ref,
       "scene_only includes retention_analysis when allow_retention_relax=True and locks soundscape")

    _sc_locked, allowed_locked = aep.resolve_allowed_sections(
        SAMPLE_REF2VA, "description_only", allow_retention_relax=True, concept_brief=None, has_edit_intent=True
    )
    ok("retention_analysis" not in allowed_locked,
       "description_only locks retention_analysis even when allow_retention_relax=True")


def check_validators_and_repair() -> None:
    print("[2/5] section_edits & edit_lines validators + verbatim invariants")
    good_sec_json = json.dumps({
        "section_edits": {
            "summary": "[text to video] A single continuous tracking shot through a neon-drenched night market.",
            "detailed_description": (
                "The target video is in a neon cyberpunk live-action style.\n"
                "[Shot 1] The camera dollies forward along rain-slicked neon paving past glowing stalls. "
                "The butcher with a gruff baritone (S1) calls out: <d>[English] Fresh catch today!</d> "
                "A chalkboard sign reads <|caption_start|>FRESH MARKET<|caption_end|> beside neon lanterns."
            ),
            "overall_soundscape": "Hissing rainfall on neon pavement and muffled market chatter.",
        },
        "axes": {
            "visual_changed": True,
            "audio_changed": True,
            "preserve_step0_layout": True,
            "deforms_ref_silhouette": False,
            "temporal_curve": "whole_clip",
            "reason": "neon weather shift",
        },
    })
    res_sec = aep.apply_section_edits_validated(
        SAMPLE_T2VA,
        f"<think>internal plan</think>\n```json\n{good_sec_json}\n```",
        allowed_sections=("summary", "detailed_description", "overall_soundscape", "non_diegetic_music"),
        allow_audio_retention_edit=False,
    )
    ok(res_sec["changed_sections"] == ("summary", "detailed_description", "overall_soundscape")
       and "non_diegetic_music:\nN/A" in res_sec["edited_prompt"],
       "section_edits rewrites target sections cleanly and leaves untouched non_diegetic_music bitwise")

    # Repeated <Subject 1> mentions in detailed_description are allowed; invented or dropped tags still refuse
    res_rep = aep.apply_section_edits_validated(
        SAMPLE_REF2VA,
        "## section: detailed_description\n"
        "In <Subject 1>'s bright scene, <Subject 1> wears an olive jacket as <Subject 1> "
        "turns toward the water: <d>[English] Wait for the ferry.</d><|cutoff|>\n\n"
        "## axes\nvisual_changed: true\naudio_changed: false\npreserve_step0_layout: false\n"
        "deforms_ref_silhouette: true\ntemporal_curve: whole_clip\nreason: jacket swap\n",
        allowed_sections=("detailed_description",),
        allow_audio_retention_edit=False,
    )
    ok(res_rep["edited_prompt"].count("<Subject 1>") >= 5,
       "section_edits allows repeated <Subject N> mentions in detailed_description and omitting replaced <Picture 1> ref")
    refuses("invented <Subject 9> triggers ValidationRepairError",
            lambda: aep.apply_section_edits_validated(
                SAMPLE_REF2VA,
                "## section: detailed_description\n"
                "<Subject 1> and <Subject 9> turn toward the water: <d>[English] Wait for the ferry.</d><|cutoff|>\n\n"
                "## axes\nvisual_changed: true\naudio_changed: false\npreserve_step0_layout: false\n"
                "deforms_ref_silhouette: true\ntemporal_curve: whole_clip\nreason: test\n",
                allowed_sections=("detailed_description",),
                allow_audio_retention_edit=False,
            ),
            "invented")

    # Locked section edits are safely ignored if another allowed section also changed,
    # or refused if ONLY a locked section changed.
    bad_locked = json.dumps({
        "section_edits": {
            "detailed_description": "Changed only visual."
            " Wait: need valid <d> and shot? Test locked-only refusal next.",
            "summary": "[text to video] A single continuous tracking shot through a neon-lit market.",
        },
        "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
    })
    refuses("dialogue alteration triggers ValidationRepairError",
            lambda: aep.apply_section_edits_validated(
                SAMPLE_T2VA,
                json.dumps({
                    "section_edits": {
                        "detailed_description": (
                            "The target video is in a cinematic live-action style.\n"
                            "[Shot 1] The butcher (S1) says: <d>[English] Altered words!</d> "
                            "<|caption_start|>FRESH MARKET<|caption_end|>"
                        ),
                    },
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
                }),
                allowed_sections=("detailed_description",),
                allow_audio_retention_edit=False,
            ),
            "dialogue")

    refuses("special token <|...|> removal triggers ValidationRepairError",
            lambda: aep.apply_section_edits_validated(
                SAMPLE_T2VA,
                json.dumps({
                    "section_edits": {
                        "detailed_description": (
                            "The target video is in a neon style.\n"
                            "[Shot 1] The camera dollies forward. (S1) says: <d>[English] Fresh catch today!</d> "
                            "FRESH MARKET"
                        ),
                    },
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
                }),
                allowed_sections=("detailed_description",),
                allow_audio_retention_edit=False,
            ),
            "special tokens")

    refuses("hallucinated section key triggers ValidationRepairError",
            lambda: aep.apply_section_edits_validated(
                SAMPLE_T2VA,
                json.dumps({
                    "section_edits": {"lighting_notes": "Neon lights."},
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
                }),
                allowed_sections=("detailed_description",),
                allow_audio_retention_edit=False,
            ),
            "does not exist")

    refuses("modifying <Audio N> retention line triggers ValidationRepairError",
            lambda: aep.apply_section_edits_validated(
                SAMPLE_REF2VA,
                json.dumps({
                    "section_edits": {
                        "retention_analysis": (
                            "<Subject 1> (appears in [Shot 1]): partially_preserved - wardrobe shifted.\n"
                            "<Audio 1>: reference - changed voice."
                        ),
                    },
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
                }),
                allowed_sections=("retention_analysis", "detailed_description"),
                allow_audio_retention_edit=False,
            ),
            "<Audio N>")

    refuses("missing summary [task] bracket triggers ValidationRepairError",
            lambda: aep.apply_section_edits_validated(
                SAMPLE_T2VA,
                json.dumps({
                    "section_edits": {"summary": "A neon night market without bracket."},
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
                }),
                allowed_sections=("summary",),
                allow_audio_retention_edit=False,
            ),
            "bracket")
    assert bad_locked

    # edit_lines path + malformed clause error -> ValidationRepairError
    res_el = aep.apply_edit_lines_validated(
        SAMPLE_T2VA,
        json.dumps({
            "edit_lines": [
                "busy daylight market -> rain-slicked neon night market",
                "soundscape: Soft footsteps on dry cobblestones -> Heavy rainfall on wet cobblestones",
            ],
            "axes": {
                "visual_changed": True,
                "audio_changed": True,
                "preserve_step0_layout": True,
                "deforms_ref_silhouette": False,
                "temporal_curve": "whole_clip",
            },
        }),
        allowed_sections=("summary", "detailed_description", "overall_soundscape"),
        allow_audio_retention_edit=False,
    )
    ok("Heavy rainfall on wet cobblestones" in res_el["edited_prompt"]
       and "rain-slicked neon night market" in res_el["edited_prompt"],
       "apply_edit_lines_validated places summary + soundscape edits accurately")

    refuses("empty/malformed edit_lines triggers ValidationRepairError cleanly",
            lambda: aep.apply_edit_lines_validated(
                SAMPLE_T2VA,
                json.dumps({
                    "edit_lines": ["   ", "->"],
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
                }),
                allowed_sections=("detailed_description",),
                allow_audio_retention_edit=False,
            ))

    # Markdown primary format: ## section: <name>, bare ## <name>, ## edit_lines, and ## axes
    md_sec_reply = (
        "## section: summary\n"
        "[text to video] A single continuous tracking shot through a neon-drenched night market.\n\n"
        "## detailed_description\n"
        "The target video is in a cinematic live-action style.\n"
        '[Shot 1] The camera dollies forward along wet stone paving past "canvas" neon stalls. '
        "The butcher with a gruff baritone (S1) calls out: <d>[English] Fresh catch today!</d> "
        "A chalkboard sign reads <|caption_start|>FRESH MARKET<|caption_end|> beside neon lanterns.\n\n"
        "## non_diegetic_music\n"
        "Hallucinated soundtrack lock test.\n\n"
        "## axes\n"
        "- `visual_changed`: `true`\n"
        "- `audio_changed`: `false`\n"
        "- `preserve_step0_layout`: `true`\n"
        "- `deforms_ref_silhouette`: `false`\n"
        "- `temporal_curve`: `whole_clip`\n"
        "- reason: Unescaped \"quotes\" in prose and tags parse directly without JSON.\n"
    )
    res_md_sec = aep.apply_section_edits_validated(
        SAMPLE_T2VA,
        md_sec_reply,
        allowed_sections=("summary", "detailed_description"),
        allow_audio_retention_edit=False,
    )
    ok("neon-drenched night market" in res_md_sec["edited_prompt"]
       and "non_diegetic_music:\nN/A" in res_md_sec["edited_prompt"]
       and "non_diegetic_music" in res_md_sec["reverted_locked"]
       and res_md_sec["axes"]["visual_changed"] is True
       and res_md_sec["axes"]["temporal_curve"] == "whole_clip",
       "Markdown ## section: + bare ## <name> + ## axes parses cleanly with unescaped quotes and locks untouched sections")

    md_el_reply = (
        "## edit_lines\n"
        "- summary: a busy daylight market -> a rain-slicked neon night market\n"
        "- soundscape: Soft footsteps on dry cobblestones, distant harbor gulls, and quiet wooden cart wheels. -> Heavy rainfall on wet cobblestones.\n\n"
        "## axes\n"
        "visual_changed: true\n"
        "audio_changed: true\n"
        "preserve_step0_layout: true\n"
        "deforms_ref_silhouette: false\n"
        "temporal_curve: whole_clip\n"
        "reason: Rain atmosphere added.\n"
    )
    res_md_el = aep.apply_edit_lines_validated(
        SAMPLE_T2VA,
        md_el_reply,
        allowed_sections=("summary", "detailed_description", "overall_soundscape"),
        allow_audio_retention_edit=False,
    )
    ok("Heavy rainfall on wet cobblestones." in res_md_el["edited_prompt"]
       and "rain-slicked neon night market" in res_md_el["edited_prompt"],
       "Markdown ## edit_lines + ## axes places edits cleanly")

    refuses("Markdown reply missing ## axes triggers ValidationRepairError",
            lambda: aep.apply_section_edits_validated(
                SAMPLE_T2VA,
                "## section: summary\n[text to video] A neon market.\n",
                allowed_sections=("summary",),
                allow_audio_retention_edit=False,
            ))

    # Fresh prompt mode (no dummy original prompt)
    fresh_sys = aep._read_system_prompt_file("fresh")
    ok("## section:" in fresh_sys and "zero JSON" in fresh_sys,
       "fresh_prompt_system_prompt.md loads and uses plain Markdown with zero JSON")
    long_desc = (
        "The target video is in a cinematic live-action style with warm glasshouse sunlight and shallow depth of field.\n"
        "[Shot 1] A medium two-shot frames <Subject 1>, the blonde woman in a champagne silk dress on the left, "
        "and <Subject 2>, the bearded man in an unbuttoned linen shirt on the right, standing beside a wrought-iron "
        "bistro table beneath arching conservatory glass panes draped in trailing jasmine vines. "
        + " ".join(["Warm amber sunbeams catch mist rising from terracotta planters and crystal stems."] * 30)
        + "\n[Shot 2] The camera cuts to an intimate over-the-shoulder close-up as <Subject 1> (S1) raises her flute "
        "and says, <d>[English] To the glasshouse.</d> <Subject 2> produces no vocal sound and smiles while clinking glasses.\n\n"
    )
    fresh_reply = (
        "## section: subject_definitions\n"
        "<Subject 1> is the woman in <Picture 1>, wearing a champagne silk dress.\n"
        "<Subject 2> is the man in <Picture 2>, wearing an unbuttoned linen shirt.\n\n"
        "## section: summary\n"
        "[reference generation] <Subject 1> and <Subject 2> toast inside a sunlit conservatory.\n\n"
        "## section: retention_analysis\n"
        "<Subject 1> (appears in [Shot 1], [Shot 2]): partially_preserved - facial identity retained; wears champagne silk dress.\n"
        "<Subject 2> (appears in [Shot 1], [Shot 2]): partially_preserved - facial identity retained; wears linen shirt.\n\n"
        "## section: detailed_description\n"
        + long_desc
        + "## section: overall_soundscape\n"
        "Clinking crystal glasses and soft greenhouse water drips.\n\n"
        "## section: non_diegetic_music\n"
        "N/A\n\n"
        "## axes\nvisual_changed: true\naudio_changed: true\npreserve_step0_layout: false\n"
        "deforms_ref_silhouette: false\ntemporal_curve: whole_clip\nreason: fresh live-action scene\n"
    )
    res_fresh = aep.validate_fresh_h3_prompt(fresh_reply, n_images=2)
    ok(len(res_fresh["changed_sections"]) == 6
       and res_fresh["axes"]["preserve_step0_layout"] is False
       and res_fresh["axes"]["deforms_ref_silhouette"] is False
       and "[reference generation]" in res_fresh["edited_prompt"],
       "validate_fresh_h3_prompt validates 6-section 350+ word ref2va prompt cleanly")

    # Decorated headers and text around the sections are tidied with a note; the prompt is clean.
    t2va_reply = (
        "integrated_multimodal_description:\n[Shot 1] Live-action, cinematic. A clay mug steams on a cedar "
        "bench at dawn while a hand turns it slowly toward the light.\n\n"
        "overall_soundscape:\nSoft morning breeze, distant birdsong, the faint scrape of clay on wood.\n\n"
        "non_diegetic_music:\nN/A"
    )
    clean_t2va = aep.validate_fresh_h3_prompt(t2va_reply, n_images=0, resolved_mode="t2va", length=192)
    ok(clean_t2va["tidy_notes"] == [], "a clean t2va reply has no tidy notes")
    decorated = {
        "Markdown ## headers": t2va_reply.replace("integrated_multimodal_description:", "## integrated_multimodal_description")
        .replace("overall_soundscape:", "## overall_soundscape").replace("non_diegetic_music:", "## non_diegetic_music"),
        "bold headers": t2va_reply.replace("overall_soundscape:", "**overall_soundscape:**"),
        "a capitalised header": t2va_reply.replace("overall_soundscape:", "Overall_soundscape:"),
        "a closing note": t2va_reply + "\n\nLet me know if you want changes.",
        "text after non_diegetic_music: N/A": t2va_reply + "\n\nThe scene stays quiet.",
        "an intro line and a code fence": "Sure:\n```\n" + t2va_reply + "\n```",
        "a bare code fence": "```\n" + t2va_reply + "\n```",
    }
    for label, raw in decorated.items():
        try:
            got = aep.validate_fresh_h3_prompt(raw, n_images=0, resolved_mode="t2va", length=192)
            ok(got["edited_prompt"] == clean_t2va["edited_prompt"] and bool(got["tidy_notes"]),
               f"t2va reply with {label} validates to the clean prompt, with a note")
        except aep.ValidationRepairError as exc:
            ok(False, f"t2va reply with {label} validates to the clean prompt, with a note", str(exc))
    think_fence = aep.validate_fresh_h3_prompt(
        "<think>maybe wrap it in ``` fences? no.</think>\n" + t2va_reply, n_images=0, resolved_mode="t2va", length=192
    )
    ok(think_fence["tidy_notes"] == [], "a fence mentioned only inside <think> leaves no tidy note")
    try:
        aep.validate_fresh_h3_prompt(
            "## section: summary\nx", n_images=0, resolved_mode="t2va", length=192, expect_native=True
        )
        ok(False, "an old-layout reply to a plain-text request fails as a layout error")
    except aep.ValidationRepairError as exc:
        ok("## axes" not in str(exc) and "plain-text section headers" in str(exc),
           "an old-layout reply to a plain-text request fails as a layout error, without `## axes`")
    short_fresh_reply = fresh_reply.replace(
        long_desc,
        "The target video is in a cinematic live-action style.\n"
        "[Shot 1] A medium two-shot frames <Subject 1> and <Subject 2> raising glasses.\n\n",
    )
    ok(len(aep.validate_fresh_h3_prompt(short_fresh_reply, n_images=2)["changed_sections"]) == 6,
       "default validate_fresh_h3_prompt accepts concise ref2va detailed_description without forcing word-count repair")
    refuses("explicit enforce_min_words=True on short (<350 word) fresh ref2va still raises 350-500 words",
            lambda: aep.validate_fresh_h3_prompt(short_fresh_reply, n_images=2, enforce_min_words=True),
            "350-500 words")
    over_long_reply = fresh_reply.replace(
        long_desc,
        "The target video is in a cinematic live-action style.\n[Shot 1] "
        + " ".join(["<Subject 1> and <Subject 2> walk slowly beneath glass conservatory arches in warm golden mist."] * 40)
        + "\n\n",
    )
    ok(len(aep.validate_fresh_h3_prompt(over_long_reply, n_images=2)["changed_sections"]) == 6,
       "default validate_fresh_h3_prompt accepts detailed (>500 word) ref2va detailed_description without forcing word-count repair")
    refuses("explicit enforce_min_words=True on over-long (>500 word) fresh ref2va still raises > 500 ceiling",
            lambda: aep.validate_fresh_h3_prompt(over_long_reply, n_images=2, enforce_min_words=True),
            "> 500 ceiling")
    ve_short_reply = short_fresh_reply.replace("[reference generation]", "[video editing]")
    ok(len(aep.validate_fresh_h3_prompt(ve_short_reply, n_images=2, enforce_min_words=True)["changed_sections"]) == 6,
       "[video editing] ref2va task is exempt from the 350-500 word generation budget (matching preflight_graph.py)")

    # Concise <d> dialogue/singing ref2va prompt is exempt from the <350 word floor (ref_en.md:242),
    # passes with 0 FAIL / 0 WARN, while >500 words still trips the ceiling and advisory warnings omit "target requires".
    import h3_prompt_contract as _pc_chk
    short_dialogue_reply = fresh_reply.replace(
        long_desc,
        "The target video is in a cinematic live-action style.\n"
        "[Shot 1] A steady medium shot frames <Subject 1> and <Subject 2> at the glasshouse table. "
        "<Subject 1> (S1) sings softly: <d>[English] Hold the lantern through the quiet rain tonight.</d> "
        "Her lips close after the last word.\n\n",
    )
    res_short_dlg = aep.validate_fresh_h3_prompt(short_dialogue_reply, n_images=2, enforce_min_words=True)
    dlg_fails_f, dlg_warns_f = _pc_chk.validate_h3_prompt_mechanics(
        res_short_dlg["edited_prompt"], mode="ref2va", enforce_min_words=False
    )
    dlg_fails_t, dlg_warns_t = _pc_chk.validate_h3_prompt_mechanics(
        res_short_dlg["edited_prompt"], mode="ref2va", enforce_min_words=True
    )
    ok(
        len(res_short_dlg["changed_sections"]) == 6
        and not dlg_fails_f and not dlg_warns_f
        and not dlg_fails_t and not dlg_warns_t,
        "concise <d> dialogue/singing ref2va prompt passes validate_h3_prompt_mechanics & validate_fresh_h3_prompt with 0 FAIL and 0 WARN",
        f"f=({dlg_fails_f}, {dlg_warns_f}) t=({dlg_fails_t}, {dlg_warns_t})",
    )
    over_long_dialogue_reply = fresh_reply.replace(
        long_desc,
        "The target video is in a cinematic live-action style.\n[Shot 1] "
        "<Subject 1> (S1) sings: <d>[English] Hold the lantern through the quiet rain tonight.</d> "
        + " ".join(["<Subject 1> and <Subject 2> walk slowly beneath glass conservatory arches in warm golden mist."] * 40)
        + "\n\n",
    )
    refuses("over-long (>500 word) <d> ref2va with enforce_min_words=True still trips > 500 ceiling",
            lambda: aep.validate_fresh_h3_prompt(over_long_dialogue_reply, n_images=2, enforce_min_words=True),
            "> 500 ceiling")
    short_nd_res = aep.validate_fresh_h3_prompt(short_fresh_reply, n_images=2, enforce_min_words=False)
    nd_fails, nd_warns = _pc_chk.validate_h3_prompt_mechanics(
        short_nd_res["edited_prompt"], mode="ref2va", enforce_min_words=False
    )
    ok(
        not nd_fails and len(nd_warns) == 1 and "target requires" not in nd_warns[0] and "advisory" in nd_warns[0].lower(),
        "enforce_min_words=False emits advisory non-dialogue warning without misleading 'target requires' wording",
        f"fails={nd_fails} warns={nd_warns}",
    )
    empty_dd_fails, empty_dd_warns = _pc_chk.validate_h3_prompt_mechanics(
        "just a loose prompt with no sections", mode="ref2va", enforce_min_words=False
    )
    ok(bool(empty_dd_fails) and not empty_dd_warns,
       "missing detailed_description fails cleanly without a spurious '0 words' warning",
       f"fails={empty_dd_fails} warns={empty_dd_warns}")
    refuses("fresh prompt referencing nonexistent <Picture 3> refuses",
            lambda: aep.validate_fresh_h3_prompt(
                fresh_reply.replace("<Picture 2>", "<Picture 2> and <Picture 3>"),
                n_images=2,
            ),
            "nonexistent <Picture N>")
    frag_brief = aep.ConceptBrief(
        stem="frag_demo",
        source_kind="edit_concept",
        path=Path("/tmp/frag_demo.toml"),
        file_stat=("/tmp/frag_demo.toml", 1, 1),
        title="frag_demo",
        summary="Warm candlelit piano bench.",
        a_side="",
        b_side="",
        avoid="",
        notes="category=lighting_mood; keep warm shadows; pair foo + bar",
        modified_sections=("description", "overall_soundscape"),
        exemplars=(
            ("description", "plain room", "tiny twelve word fragment blurb that should expand into full prose"),
            ("overall_soundscape", "quiet room", "soft acoustic piano resonance"),
        ),
    )
    u_ref = aep.build_fresh_prompt_user_prompt(
        concept_brief=frag_brief,
        edit_intent="Two friends talking at dusk.",
        n_images=1,
        resolved_mode="ref2va",
        length=192,
    )
    u_img = aep.format_concept_brief_block(frag_brief, mode="image")
    ok("8.00s (192 frames)" in u_ref and "2-3 concrete cinematic shots" in u_ref
       and "MANDATORY CREATIVE CONCEPT" in u_ref
       and "Concept visual/action cues (weave into full multi-sentence cinematic prose" in u_ref
       and "tiny twelve word fragment blurb" in u_ref
       and "Concept flavor examples:" not in u_ref
       and "keep warm shadows" in u_ref and "category=" not in u_ref
       and "overall_soundscape" not in u_img and "soft acoustic piano resonance" not in u_img
       and "Concept visual cues" in u_img,
       "build_fresh_prompt_user_prompt passes dur_s + multi-shot pacing, keeps <25w cues under non-stub label, cleans notes, and omits audio in image mode")

    # A lens applied to pictures sent without a `<Picture N>:` label never names that tag
    import h3_image_nodes as _h3img_lens

    u_img_plain = aep.format_concept_brief_block(frag_brief, mode="image", reference_label="reference image")
    ok("<Picture N>" in u_img and "<Picture" not in u_img_plain and "reference image" in u_img_plain,
       "format_concept_brief_block(mode='image') names attached pictures by its reference_label")
    ok("<Picture N>" in _h3img_lens.lens_apply_request("<Picture {idx}>:")
       and "<Picture" not in _h3img_lens.lens_apply_request(None)
       and "reference image(s)" in _h3img_lens.lens_apply_request(None),
       "lens_apply_request names <Picture N> only when pictures are sent with that label")

    # Standalone zero-lore prompts (h3_video + h3_image) and native plain-text fresh validation
    for vm in ("ref2va", "t2va", "i2va", "fl2va", "l2va"):
        vsys = aep.resolve_fresh_system_prompt(vm, has_images=(vm != "t2va"))
        vlow = vsys.lower()
        ok("vendor_guides/" not in vlow and "minimax" not in vlow,
           f"resolve_fresh_system_prompt({vm!r}) loads standalone zero-lore prompt")
    ok("single continuous plain-text" in aep.resolve_fresh_system_prompt("single_frame", has_images=False).lower()
       or "natural, cohesive english paragraph" in aep.resolve_fresh_system_prompt("single_frame", has_images=False).lower(),
       "resolve_fresh_system_prompt('single_frame', has_images=False) loads h3_image T2I prompt")
    ok("<Picture 1>" in aep.resolve_fresh_system_prompt("single_frame", has_images=True),
       "resolve_fresh_system_prompt('single_frame', has_images=True) loads h3_image Edit prompt")

    native_ref_reply = (
        "subject_definitions:\n"
        "<Subject 1> is the woman in <Picture 1>, wearing a champagne silk dress.\n"
        "<Subject 2> is the man in <Picture 2>, wearing an unbuttoned linen shirt.\n\n"
        "summary:\n"
        "[reference generation] <Subject 1> and <Subject 2> toast inside a sunlit conservatory.\n\n"
        "retention_analysis:\n"
        "<Subject 1> (appears in [Shot 1], [Shot 2]): partially_preserved - facial identity retained; wears champagne silk dress.\n"
        "<Subject 2> (appears in [Shot 1], [Shot 2]): partially_preserved - facial identity retained; wears linen shirt.\n\n"
        "detailed_description:\n"
        + long_desc.strip()
        + "\n\noverall_soundscape:\n"
        "Clinking crystal glasses and soft greenhouse water drips.\n\n"
        "non_diegetic_music:\n"
        "N/A"
    )
    nat_ref_res = aep.validate_fresh_h3_prompt(native_ref_reply, n_images=2, resolved_mode="ref2va")
    ok(len(nat_ref_res["changed_sections"]) == 6
       and "subject_definitions:\n" in nat_ref_res["edited_prompt"]
       and "[reference generation]" in nat_ref_res["edited_prompt"],
       "validate_fresh_h3_prompt validates native plain-text 6-section ref2va prompt cleanly")
    absent_reply = (
        "subject_definitions:\n<Subject 1> is the man in <Picture 1>.\n<Subject 2> is the woman in <Picture 1>.\n\n"
        "summary:\n[reference generation] <Subject 2> stands on a pier.\n\n"
        "retention_analysis:\n<Subject 1> (appears in none): fully_preserved - not in this scene.\n"
        "<Subject 2> (appears in [Shot 1]): partially_preserved - face and tan parka are retained.\n\n"
        "detailed_description:\nThe target video is in a cinematic style. [Shot 1] <Subject 2> looks at the water.\n\n"
        "overall_soundscape:\nRain on wood.\n\nnon_diegetic_music:\nN/A"
    )
    absent_res = aep.validate_fresh_h3_prompt(absent_reply, n_images=1, resolved_mode="ref2va")
    ok("the man" not in absent_res["edited_prompt"] and "<Subject 2>" not in absent_res["edited_prompt"]
       and "<Subject 1> is the woman" in absent_res["edited_prompt"]
       and any("appears in no shot" in n for n in absent_res["tidy_notes"]),
       "a subject the reply says appears in no shot is dropped, the rest renumbered, and a note says so")
    two_pic = aep.validate_fresh_h3_prompt(
        absent_reply.replace("the woman in <Picture 1>", "the woman in <Picture 2>"), n_images=2, resolved_mode="ref2va")
    ok("the man in <Picture 1>" in two_pic["edited_prompt"],
       "an absent subject stays when it is the only line that cites an attached picture")
    ok(len(aep.validate_fresh_h3_prompt(
        native_ref_reply.replace(
            long_desc.strip(),
            "The target video is in a cinematic style. [Shot 1] <Subject 1> raises a glass.",
        ),
        n_images=2,
        resolved_mode="ref2va",
    )["changed_sections"]) == 6,
       "default native plain-text ref2va accepts concise detailed_description without word-count repair")
    refuses("native plain-text ref2va < 350 words with enforce_min_words=True triggers repair",
            lambda: aep.validate_fresh_h3_prompt(
                native_ref_reply.replace(
                    long_desc.strip(),
                    "The target video is in a cinematic style. [Shot 1] <Subject 1> raises a glass.",
                ),
                n_images=2,
                resolved_mode="ref2va",
                enforce_min_words=True,
            ),
            "350-500 words")
    refuses("native plain-text ref2va missing (S1) on <d> refuses",
            lambda: aep.validate_fresh_h3_prompt(
                native_ref_reply.replace("<Subject 1> (S1)", "<Subject 1>"),
                n_images=2,
                resolved_mode="ref2va",
            ),
            "(Sx)")
    refuses("native plain-text ref2va with (S1) inside retention_analysis refuses",
            lambda: aep.validate_fresh_h3_prompt(
                native_ref_reply.replace(
                    "<Subject 1> (appears in [Shot 1], [Shot 2]):",
                    "<Subject 1> (S1) (appears in [Shot 1], [Shot 2]):",
                ),
                n_images=2,
                resolved_mode="ref2va",
            ),
            "speaker IDs")

    native_t2va_reply = (
        "integrated_multimodal_description:\n"
        "[Shot 1] Live-action, cinematic, a woman in a wool coat steps off a wet commuter platform into sodium light.\n\n"
        "overall_soundscape:\n"
        "Distant train rumble and soft wet footsteps.\n\n"
        "non_diegetic_music:\n"
        "N/A\n\n"
        "## axes\n"
        "visual_changed: true\naudio_changed: true\npreserve_step0_layout: false\n"
        "deforms_ref_silhouette: false\ntemporal_curve: whole_clip\nreason: native t2va with axes\n"
    )
    nat_t2v = aep.validate_fresh_h3_prompt(native_t2va_reply, n_images=0, resolved_mode="t2va", length=192)
    ok(len(nat_t2v["changed_sections"]) == 3
       and "[Shot 1]" in nat_t2v["edited_prompt"]
       and "## axes" not in nat_t2v["edited_prompt"],
       "validate_fresh_h3_prompt validates native t2va with optional ## axes")

    native_fl2va_reply = (
        "integrated_multimodal_description:\n"
        "[Shot 1] Live-action, cinematic, starting smoothly from Picture 1, the camera pushes in slowly as the lantern swings toward Picture 2.\n\n"
        "overall_soundscape:\n"
        "Soft creaking brass chain and night breeze.\n\n"
        "non_diegetic_music:\n"
        "N/A"
    )
    nat_fl2v = aep.validate_fresh_h3_prompt(native_fl2va_reply, n_images=2, resolved_mode="fl2va", length=192)
    ok("8.00-second mark" in nat_fl2v["edited_prompt"].splitlines()[0]
       and "Picture 1 (from Shot 1)" in nat_fl2v["edited_prompt"].splitlines()[0],
       "validate_fresh_h3_prompt stamps exact Part One onto native FL2VA reply")
    refuses("native FL2VA with <Picture 1> brackets refuses",
            lambda: aep.validate_fresh_h3_prompt(
                native_fl2va_reply.replace("Picture 1", "<Picture 1>"),
                n_images=2,
                resolved_mode="fl2va",
                length=192,
            ),
            "bare 'Picture 1'")

    native_l2va_reply = (
        "integrated_multimodal_description:\n"
        "[Shot 1] Live-action, cinematic, starting from a wide doorway step, the camera tracks inward cleanly onto <Picture 1>.\n\n"
        "overall_soundscape:\n"
        "Quiet wooden floorboards settling under boots.\n\n"
        "non_diegetic_music:\n"
        "N/A"
    )
    nat_l2v = aep.validate_fresh_h3_prompt(native_l2va_reply, n_images=1, resolved_mode="l2va", length=192)
    ok("8.00-second mark" in nat_l2v["edited_prompt"].splitlines()[0]
       and "<Picture 1> (from [Shot 1])" in nat_l2v["edited_prompt"].splitlines()[0],
       "validate_fresh_h3_prompt stamps exact Part One onto native L2VA reply")

    nat_sf = aep.validate_fresh_h3_prompt(
        "A warm candlelit portrait with crisp film grain.\n\naspect_ratio: 3:2",
        n_images=0,
        resolved_mode="single_frame",
        length=1,
    )
    ok(nat_sf["edited_prompt"] == "A warm candlelit portrait with crisp film grain."
       and nat_sf["axes"]["audio_changed"] is False,
       "validate_fresh_h3_prompt validates native plain-text single_frame reply")
    ok(ml.MiniMaxH3SteerEncoder.define_schema().node_id == "MiniMaxH3SteerEncoder"
       and rel_refs.MiniMaxH3ReleaseReferences.validate_inputs(video_end_percent=None, end_percent=None) is True,
       "MiniMaxH3ReleaseReferences validate_inputs tolerates linked None float inputs")


def check_edit_plan_compilation_and_wiring() -> None:
    print("[3/5] 4-axis EditPlan compilation + MiniMaxH3EditGuider & MiniMaxH3ReleaseReferences")
    plan_t2va_aud = aep.compile_edit_plan(
        axes={"visual_changed": False, "audio_changed": True, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "second_half"},
        changed_sections=("overall_soundscape",),
        take_mode="auto",
        timing="auto",
        has_references_or_ref2va=False,
        is_sectioned=True,
    )
    ok(plan_t2va_aud.streams == "audio_only"
       and plan_t2va_aud.first_step == 2
       and plan_t2va_aud.last_step == 4
       and plan_t2va_aud.temporal_curve == "second_half"
       and plan_t2va_aud.ref_end_percent == 1.0,
       "audio-only edit on t2va compiles to streams='audio_only', first_step=2, last_step=4")

    plan_deform = aep.compile_edit_plan(
        axes={"visual_changed": True, "audio_changed": False, "preserve_step0_layout": False, "deforms_ref_silhouette": True, "temporal_curve": "whole_clip"},
        changed_sections=("retention_analysis", "detailed_description"),
        take_mode="auto",
        timing="ramp_in",
        has_references_or_ref2va=True,
        is_sectioned=True,
    )
    ok(plan_deform.first_step == 0
       and plan_deform.streams == "independent"
       and abs(plan_deform.ref_end_percent - 0.33) < 1e-6
       and plan_deform.temporal_curve == "ramp_in"
       and plan_deform.auto_fast_1x is False,
       "deforms_ref_silhouette on ref2va unlocks step 0 and sets ref_end_percent=0.33 + timing override")

    plan_live_overhaul = aep.compile_edit_plan(
        axes={"visual_changed": True, "audio_changed": True, "preserve_step0_layout": False, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
        changed_sections=("subject_definitions", "retention_analysis", "detailed_description", "overall_soundscape"),
        take_mode="auto",
        timing="auto",
        has_references_or_ref2va=True,
        is_sectioned=True,
    )
    ok(plan_live_overhaul.first_step == 0
       and plan_live_overhaul.auto_fast_1x is True
       and plan_live_overhaul.force_scale is None
       and plan_live_overhaul.ref_end_percent == 1.0,
       "live-action whole-clip overhaul sets auto_fast_1x=True while keeping ref_end_percent=1.0")

    plan_fast = aep.compile_edit_plan(
        axes={"visual_changed": True, "audio_changed": True, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "ramp_in"},
        changed_sections=("detailed_description",),
        take_mode="fast_1x",
        timing="ramp_in",
        has_references_or_ref2va=False,
        is_sectioned=True,
    )
    ok(plan_fast.force_scale == 1.0 and plan_fast.first_step == 0 and plan_fast.streams == "both"
       and plan_fast.temporal_curve == "whole_clip",
       "fast_1x sets force_scale=1.0, first_step=0, streams='both', whole_clip")

    # ReleaseReferences wiring test
    orig_attach = rel_refs.attach_release_references
    orig_is_h3 = rel_refs._is_minimax_h3
    seen_attach: list[dict[str, Any]] = []

    def fake_attach(model, **kwargs):
        seen_attach.append(kwargs)
        return model

    rel_refs.attach_release_references = fake_attach
    rel_refs._is_minimax_h3 = lambda _dm: True
    try:
        rel_refs.MiniMaxH3ReleaseReferences.execute(_DummyModel(), end_percent=1.0, edit_plan=plan_deform)
        rel_refs.MiniMaxH3ReleaseReferences.execute(
            _DummyModel(),
            end_percent=0.8,
            edit_plan=aep.compile_edit_plan(
                axes={"visual_changed": True, "audio_changed": False, "preserve_step0_layout": False, "deforms_ref_silhouette": True, "temporal_curve": "whole_clip"},
                changed_sections=("detailed_description",),
                take_mode="manual_widgets",
                timing="auto",
                has_references_or_ref2va=True,
                is_sectioned=True,
            ),
        )
    finally:
        rel_refs.attach_release_references = orig_attach
        rel_refs._is_minimax_h3 = orig_is_h3
    ok(len(seen_attach) == 2
       and abs(seen_attach[0]["end_percent"] - 0.33) < 1e-6
       and abs(seen_attach[1]["end_percent"] - 0.8) < 1e-6,
       "MiniMaxH3ReleaseReferences lowers end_percent to 0.33 on plan_deform and respects manual_widgets=True")

    schema_rr = rel_refs.MiniMaxH3ReleaseReferences.define_schema()
    ok(schema_rr.inputs[-1].id == "edit_plan" and schema_rr.inputs[-1].optional is True,
       "MiniMaxH3ReleaseReferences appends optional edit_plan strictly last")


def check_url_resolution_and_mock_sse() -> None:
    print("[4/5] URL resolution, capability-gated reasoning_effort, mock SSE (repair/503/cancel/cache)")
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / "test.env"
        env_file.write_text("H3_HEYLOOK_URL=http://127.0.0.1:49999/\n", encoding="utf-8")
        old_env_file = os.environ.get("H3_ENV_FILE")
        old_url = os.environ.get("H3_HEYLOOK_URL")
        try:
            os.environ["H3_ENV_FILE"] = str(env_file)
            os.environ.pop("H3_HEYLOOK_URL", None)
            u_file = hlc.resolve_heylook_base_url("")
            os.environ["H3_HEYLOOK_URL"] = "http://127.0.0.1:48888/"
            u_env = hlc.resolve_heylook_base_url("")
            u_arg = hlc.resolve_heylook_base_url("http://127.0.0.1:47777/")
            env_file.write_text("# empty\n", encoding="utf-8")
            os.environ.pop("H3_HEYLOOK_URL", None)
            u_def = hlc.resolve_heylook_base_url("")
            ok(u_file == "http://127.0.0.1:49999"
               and u_env == "http://127.0.0.1:48888"
               and u_arg == "http://127.0.0.1:47777"
               and u_def == "http://127.0.0.1:8000",
               "resolve_heylook_base_url enforces arg > env > h3.env > 127.0.0.1:8000 priority")
        finally:
            if old_env_file is None:
                os.environ.pop("H3_ENV_FILE", None)
            else:
                os.environ["H3_ENV_FILE"] = old_env_file
            if old_url is None:
                os.environ.pop("H3_HEYLOOK_URL", None)
            else:
                os.environ["H3_HEYLOOK_URL"] = old_url

    # Capability gating for Gemma-4 vs Qwen3.8 vs thinking="off"
    gemma_row = {
        "id": "gemma-mock",
        "capabilities": ["chat", "vision", "thinking"],
        "engine": {"thinking": {"switch": "enable_thinking", "depth": None}},
    }
    qwen_row = {
        "id": "qwen-mock",
        "capabilities": ["chat", "vision", "thinking", "reasoning_effort"],
        "engine": {"thinking": {"depth": {"values": ["minimal", "low", "medium", "high", "xhigh"]}}},
    }
    b_gemma = hlc.build_heylook_request_body(
        model_row=gemma_row, system_prompt="sys", user_prompt="usr",
        prepared_images=[], thinking="on", default_reasoning_effort="medium",
    )
    b_qwen = hlc.build_heylook_request_body(
        model_row=qwen_row, system_prompt="sys", user_prompt="usr",
        prepared_images=[], thinking="on", default_reasoning_effort="medium",
    )
    b_qwen_off = hlc.build_heylook_request_body(
        model_row=qwen_row, system_prompt="sys", user_prompt="usr",
        prepared_images=[], thinking="off", sampler_mode="custom", sampler_overrides={"temperature": 0.5},
        reasoning_effort_override="", default_reasoning_effort="",
    )
    ok("reasoning_effort" not in b_gemma and b_gemma.get("thinking") is True
       and b_qwen.get("reasoning_effort") == "medium" and b_qwen.get("thinking") is True
       and "reasoning_effort" not in b_qwen_off and b_qwen_off.get("thinking") is False,
       "reasoning_effort='medium' is capability-gated (sent on Qwen3.8, omitted on Gemma-4 & thinking='off')")

    budget_row = {
        "id": "budget-mock",
        "capabilities": ["chat", "thinking", "thinking_budget", "reasoning_effort"],
        "engine": {"thinking": {"switch": "enable_thinking", "depth": {"values": ["low", "high"]}}},
    }
    b_budget_on = hlc.build_heylook_request_body(
        model_row=budget_row, system_prompt="sys", user_prompt="usr",
        prepared_images=[], thinking="on", thinking_budget=2048,
    )
    b_budget_off = hlc.build_heylook_request_body(
        model_row=budget_row, system_prompt="sys", user_prompt="usr",
        prepared_images=[], thinking="off", thinking_budget=2048,
    )
    b_budget_nocap = hlc.build_heylook_request_body(
        model_row=qwen_row, system_prompt="sys", user_prompt="usr",
        prepared_images=[], thinking="on", thinking_budget=2048,
    )
    ok(
        b_budget_on.get("thinking") == {"budget_tokens": 2048, "type": "enabled"}
        and b_budget_off.get("thinking") is False
        and b_budget_nocap.get("thinking") is True,
        "build_heylook_request_body capability-gates thinking_budget and omits it when thinking='off'",
    )

    # Loopback SSE server tests
    state: dict[str, Any] = {
        "mode": "repair_and_retry",
        "posts": [],
        "deletes": [],
        "req_ids": [],
        "attempt": 0,
        "delete_404_once": False,
        "stalled_headers": False,
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            if self.path == "/v1/models":
                payload = {
                    "data": [{
                        "id": "qwen-mock",
                        "provider": "mlx",
                        "capabilities": ["chat", "vision", "thinking", "reasoning_effort"],
                        "thinking_default": True,
                        "sampler_defaults": {"temperature": 0.7},
                        "engine": {"thinking": {"depth": {"values": ["low", "medium", "high"]}}},
                    }]
                }
            elif self.path == "/v1/system/metrics":
                payload = {"models": {"qwen-mock": {"resident": True}}}
            elif self.path == "/v1/presets":
                payload = {
                    "presets": [
                        {
                            "id": "h3_native_preset",
                            "name": "h3_native_preset",
                            "system_prompt": "CUSTOM PRESET SYSTEM",
                            "params": {"temperature": 0.4},
                        },
                        {
                            "id": "sampler_only_preset",
                            "name": "sampler_only_preset",
                            "system_prompt": "",
                            "params": {"temperature": 0.5},
                        },
                        {
                            "id": "valid_2x_preset",
                            "name": "valid_2x_preset",
                            "system_prompt": "CUSTOM 2X SYSTEM\nOutput ## section: <name> and ## axes.",
                            "params": {"temperature": 0.3},
                        },
                        {
                            "id": "extend_prepend_preset",
                            "name": "extend_prepend_preset",
                            "system_prompt": "@extend:prepend\nLOCAL VOICE PREAMBLE: favor moody natural twilight.",
                            "params": {"temperature": 0.45},
                        },
                        {
                            "id": "extend_append_preset",
                            "name": "extend_append_preset",
                            "system_prompt": "<!-- H3_EXTEND:append -->\nLOCAL ADDENDUM: keep concrete foley crisp.",
                            "params": {"temperature": 0.52},
                        },
                    ]
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_DELETE(self):  # noqa: N802
            state["deletes"].append(self.path)
            gate = state.get("delete_gate")
            if gate is not None:
                # Say it arrived, then hold the answer until the case lets go.
                gate[0].release()
                gate[1].wait(3.0)
            if state.get("delete_404_once"):
                state["delete_404_once"] = False
                self.send_response(404)
                self.end_headers()
                return
            raw = b'{"cancelled": 1}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            state["posts"].append(body)
            state["req_ids"].append(self.headers.get("X-Request-ID"))
            state["attempt"] += 1
            attempt = state["attempt"]
            mode = state["mode"]

            if mode == "503_once" and attempt == 1:
                self.send_response(503)
                self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(b'{"error":"busy"}')
                return

            if mode == "http_400":
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"bad request payload"}}')
                return

            if state.get("stalled_headers"):
                ev = state.get("stalled_ev")
                if ev is not None:
                    ev.wait(timeout=2.0)
                else:
                    time.sleep(0.18)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("X-Request-ID", f"req-{attempt}")
            self.end_headers()

            def _send(ev: str, obj: dict[str, Any]) -> bool:
                msg = f"event: {ev}\ndata: {json.dumps(obj)}\n\n".encode("utf-8")
                try:
                    self.wfile.write(msg)
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return False

            if mode == "midstream_error":
                _send("message_start", {"message": {"id": f"m{attempt}", "usage": {"input_tokens": 50}}})
                _send("error", {"error": {"message": "synthetic stream failure"}})
                return

            if mode == "cancel_on_chunk":
                _send("message_start", {"message": {"id": f"m{attempt}", "usage": {"input_tokens": 50}}})
                _send("content_block_start", {"index": 0, "content_block": {"type": "text"}})
                _send("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "{partial"}})
                time.sleep(0.05)
                return

            # Default good JSON / Markdown (or invalid first -> repaired second)
            if mode == "repair_and_retry" and attempt == 1:
                reply_json = json.dumps({
                    "section_edits": {"bad_hallucinated_section": "nope"},
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "whole_clip"},
                })
            elif mode == "fresh_native_preset":
                reply_json = (
                    "integrated_multimodal_description:\n"
                    "[Shot 1] Live-action, cinematic, a commuter pauses under amber station lamps while rain streaks past.\n\n"
                    "overall_soundscape:\n"
                    "Steady rainfall on concrete platform tiles.\n\n"
                    "non_diegetic_music:\n"
                    "N/A"
                )
            elif mode == "good_md":
                reply_json = (
                    "## section: summary\n"
                    "[text to video] Neon night market pier in pouring rain.\n\n"
                    "## axes\n"
                    "visual_changed: true\n"
                    "audio_changed: false\n"
                    "preserve_step0_layout: true\n"
                    "deforms_ref_silhouette: false\n"
                    "temporal_curve: ramp_in\n"
                    "reason: markdown neon rain\n"
                )
            else:
                reply_json = json.dumps({
                    "section_edits": {"summary": "[text to video] Neon night market pier in pouring rain."},
                    "axes": {"visual_changed": True, "audio_changed": False, "preserve_step0_layout": True, "deforms_ref_silhouette": False, "temporal_curve": "ramp_in", "reason": "neon rain"},
                })

            _send("message_start", {
                "message": {
                    "id": f"m{attempt}",
                    "usage": {"input_tokens": 120, "cache_read_input_tokens": 80 if attempt > 1 else 0},
                }
            })
            _send("content_block_start", {"index": 0, "content_block": {"type": "thinking"}})
            _send("content_block_delta", {"index": 0, "delta": {"type": "thinking_delta", "thinking": f"thought-{attempt}"}})
            _send("content_block_start", {"index": 1, "content_block": {"type": "text"}})
            _send("content_block_delta", {"index": 1, "delta": {"type": "text_delta", "text": reply_json}})
            _send("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 42}})
            _send("performance", {"generation_tps": 64.0, "generation_duration_ms": 250.0})
            _send("message_stop", {})

    class _ReusableTCP(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True
        daemon_threads = True

        def handle_error(self, request, client_address):  # noqa: ANN001
            _, exc, _ = sys.exc_info()
            if isinstance(exc, (BrokenPipeError, ConnectionResetError, OSError)):
                return
            super().handle_error(request, client_address)

    srv = _ReusableTCP(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    srv_url = f"http://127.0.0.1:{port}"
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()

    try:
        aep.clear_rewrite_cache()
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            cfile = cdir / "mock_neon.toml"
            cfile.write_text(
                '[concept]\nname = "Mock Neon"\nintent = "Turn scene into pouring neon rain"\n',
                encoding="utf-8",
            )
            # 1. enabled=False passthrough makes zero HTTP requests
            off_res = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA, concept="none", enabled=False, base_url=srv_url
            )
            ok(len(state["posts"]) == 0
               and off_res["edited_prompt"] == SAMPLE_T2VA
               and off_res["edit_plan"].manual_widgets is True,
               "enabled=False passthrough makes 0 HTTP requests and sets manual_widgets=True")

            # 2. Repair round-trip + thinking_delta capture + APC message prefix preservation
            r1 = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                concept="mock_neon",
                base_url=srv_url,
                concepts_dir=cdir,
            )
            p0, p1 = state["posts"][0], state["posts"][1]
            ok(r1["repair_used"] is True
               and r1["cache_hit"] is False
               and "concept=mock_neon" in r1["report"]
               and "thought-1" in r1["thinking"] and "thought-2" in r1["thinking"]
               and p0["messages"][0] == p1["messages"][0]
               and len(p1["messages"]) == 3
               and p1["messages"][1]["role"] == "assistant"
               and p1["messages"][2]["role"] == "user",
               "1-shot APC repair preserves user turn prefix and captures thinking_delta across both turns")

            # 3. Cache hit on take_mode/timing change makes 0 HTTP posts
            posts_before = len(state["posts"])
            r_fast = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                concept="mock_neon",
                take_mode="fast_1x",
                timing="sudden_midclip",
                base_url=srv_url,
                concepts_dir=cdir,
            )
            ok(len(state["posts"]) == posts_before
               and r_fast["cache_hit"] is True
               and r_fast["edit_plan"].force_scale == 1.0,
               "take_mode/timing toggle hits in-process LRU cache with 0 HTTP calls")

            # 4. Modifying TOML updates (path, mtime_ns, size) -> cache miss + fresh call
            state["mode"] = "good"
            time.sleep(0.01)
            cfile.write_text(
                '[concept]\nname = "Mock Neon V2"\nintent = "Pouring neon rain + magenta glow"\n',
                encoding="utf-8",
            )
            r_inval = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                concept="mock_neon",
                base_url=srv_url,
                concepts_dir=cdir,
            )
            ok(r_inval["cache_hit"] is False and len(state["posts"]) == posts_before + 1,
               "editing concept TOML invalidates LRU cache entry via (path, mtime_ns, size)")

            # 4b. Markdown SSE reply end-to-end via run_auto_edit_rewrite
            state["mode"] = "good_md"
            r_md = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                edit_intent="Pouring neon rain on wet pier.",
                base_url=srv_url,
                use_cache=False,
            )
            ok("Neon night market pier in pouring rain." in r_md["edited_prompt"]
               and r_md["edit_plan"].temporal_curve == "ramp_in"
               and r_md["repair_used"] is False,
               "run_auto_edit_rewrite parses Markdown SSE replies end-to-end with 0 repairs")

            # 4c. Fresh native mode + heylook preset system_prompt preservation
            state["mode"] = "fresh_native_preset"
            r_pres = aep.run_auto_edit_rewrite(
                original="",
                edit_intent="Commuter waiting in amber station rain.",
                preset="h3_native_preset",
                base_url=srv_url,
                use_cache=False,
                length=192,
                prompt_mode="t2va",
            )
            pres_post = state["posts"][-1]
            ok(pres_post.get("system") == "CUSTOM PRESET SYSTEM"
               and "## section:" not in json.dumps(pres_post)
               and "sys=preset:h3_native_preset" in r_pres["report"]
               and r_pres["repair_used"] is False
               and "[Shot 1]" in r_pres["edited_prompt"],
               "run_auto_edit_rewrite fresh native mode preserves preset system_prompt, logs sys=preset, and parses native reply")

            # 4d. 2x Strict fail-fast on non-2x preset with system_prompt (0 /v1/messages POSTs)
            posts_before_strict = len(state["posts"])
            refuses(
                "2x strict fail-fast on non-2x preset system_prompt",
                lambda: aep.run_auto_edit_rewrite(
                    original=SAMPLE_T2VA,
                    edit_intent="Pouring neon rain.",
                    preset="h3_native_preset",
                    base_url=srv_url,
                    use_cache=False,
                ),
                "non-2x system_prompt",
            )
            ok(len(state["posts"]) == posts_before_strict,
               "2x strict fail-fast rejects non-2x preset before calling /v1/messages")

            # 4e. 2x valid 2x preset honors preset system_prompt cleanly even with prompt_layout='user_only'
            state["mode"] = "good_md"
            r_2x_pres = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                edit_intent="Pouring neon rain on wet pier.",
                preset="valid_2x_preset",
                prompt_layout="user_only",
                base_url=srv_url,
                use_cache=False,
            )
            post_2x_pres = state["posts"][-1]
            u_2x_pres = post_2x_pres["messages"][0]["content"]
            ok("CUSTOM 2X SYSTEM" in str(post_2x_pres.get("system", ""))
               and not str(u_2x_pres).startswith("\n\n---\n\n")
               and "sys=preset:valid_2x_preset" in r_2x_pres["report"],
               "2x valid 2x preset preserves preset system_prompt, avoids stray --- on user_only, and logs sys=preset")

            # 4f. 2x sampler-only preset falls through to local .md and logs sys=local
            r_2x_samp = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                edit_intent="Pouring neon rain on wet pier.",
                preset="sampler_only_preset",
                base_url=srv_url,
                use_cache=False,
            )
            post_2x_samp = state["posts"][-1]
            ok(post_2x_samp.get("temperature") == 0.5
               and "sys=local" in r_2x_samp["report"]
               and "## section:" in str(post_2x_samp.get("system", "")),
               "2x sampler-only preset preserves sampler params, falls back to local .md, and logs sys=local")

            # 4g. native_format=True omits '(set deforms_ref_silhouette: true)' axis instruction
            sil_brief = aep.ConceptBrief(
                stem="sil_test",
                source_kind="control_vector",
                path=Path("sil_test.toml"),
                file_stat=("sil_test.toml", 0, 0),
                title="Silhouette Test",
                summary="Turns subject into clay.",
                a_side="",
                b_side="clay stop-motion figure",
                avoid="",
                notes="",
                modified_sections=(),
                exemplars=(),
                axis_hints={"deforms_ref_silhouette": True},
            )
            u_nat = aep.build_fresh_prompt_user_prompt(
                concept_brief=sil_brief, edit_intent="clay figure", n_images=1, resolved_mode="ref2va", native_format=True
            )
            u_leg = aep.build_fresh_prompt_user_prompt(
                concept_brief=sil_brief, edit_intent="clay figure", n_images=1, resolved_mode="ref2va", native_format=False
            )
            ok("set deforms_ref_silhouette" not in u_nat and "set deforms_ref_silhouette: true" in u_leg,
               "build_fresh_prompt_user_prompt omits 'set deforms_ref_silhouette' when native_format=True")

            # 4h. expand_image_prompt defaults prefer_preset_system=True and reports sys=preset:...
            import h3_image_nodes as _h3img_chk
            state["mode"] = "fresh_native_preset"
            r_img_def = _h3img_chk.expand_image_prompt(
                prompt="misty harbor dock",
                base_url=srv_url,
                preset="h3_native_preset",
                mode="auto",
            )
            ok(state["posts"][-1].get("system") == "CUSTOM PRESET SYSTEM"
               and "sys=preset:h3_native_preset" in r_img_def["report"],
               "expand_image_prompt defaults prefer_preset_system=True under Direction A and reports sys=preset")

            # 4i. @extend:prepend & <!-- H3_EXTEND:append --> compose cleanly on 1x fresh and 2x rewrite (even under user_only)
            state["mode"] = "fresh_native_preset"
            r_ext_1x = aep.run_auto_edit_rewrite(
                original="",
                edit_intent="Commuter waiting in amber station rain.",
                preset="extend_prepend_preset",
                base_url=srv_url,
                use_cache=False,
                length=192,
                prompt_mode="t2va",
            )
            ext1_post = state["posts"][-1]
            ext1_sys = str(ext1_post.get("system") or "")
            ok(ext1_sys.startswith("LOCAL VOICE PREAMBLE: favor moody natural twilight.")
               and "@extend:" not in ext1_sys
               and "integrated_multimodal_description:" in ext1_sys
               and ext1_post.get("temperature") == 0.45
               and "sys=local+extend:extend_prepend_preset" in r_ext_1x["report"],
               "1x @extend:prepend composes local .md below overlay preamble, strips directive, applies params, & logs sys=local+extend")

            state["mode"] = "good_md"
            r_ext_2x = aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                edit_intent="Pouring neon rain on wet pier.",
                preset="extend_append_preset",
                prompt_layout="user_only",
                base_url=srv_url,
                use_cache=False,
            )
            ext2_post = state["posts"][-1]
            ext2_user = str(ext2_post["messages"][0]["content"])
            ok(ext2_post.get("system") in (None, "")
               and "H3_EXTEND" not in ext2_user
               and "## section:" in ext2_user
               and "LOCAL ADDENDUM: keep concrete foley crisp." in ext2_user
               and ext2_post.get("temperature") == 0.52
               and "sys=local+extend:extend_append_preset" in r_ext_2x["report"],
               "2x <!-- H3_EXTEND:append --> works safely without triggering non-2x refusal and avoids leaking raw directive under user_only")

        # 5. 503 backoff retry generates distinct X-Request-ID
        state["mode"] = "503_once"
        state["attempt"] = 0
        state["req_ids"].clear()
        r_503 = aep.run_auto_edit_rewrite(
            original=SAMPLE_T2VA,
            edit_intent="Pouring neon rain on wet stones.",
            base_url=srv_url,
            use_cache=False,
        )
        ok(len(state["req_ids"]) == 2
           and state["req_ids"][0] != state["req_ids"][1]
           and r_503["cache_hit"] is False,
           "503 retry issues a fresh X-Request-ID UUID")

        # 6. Mid-stream event: error raises RuntimeError
        state["mode"] = "midstream_error"
        refuses("mid-stream SSE event: error",
                lambda: aep.run_auto_edit_rewrite(
                    original=SAMPLE_T2VA,
                    edit_intent="Error test",
                    base_url=srv_url,
                    use_cache=False,
                ),
                "synthetic stream failure")

        # 7. Cancel DELETE /v1/requests/{id} when interrupt_check raises
        state["mode"] = "cancel_on_chunk"
        state["deletes"].clear()
        calls = 0

        def _abort_after_chunk() -> None:
            nonlocal calls
            calls += 1
            if calls >= 3:
                raise InterruptedError("user cancelled")

        refuses("interrupt fires DELETE /v1/requests/{id}",
                lambda: hlc.stream_heylook_message(
                    srv_url,
                    {"model": "qwen-mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    interrupt_check=_abort_after_chunk,
                ),
                "user cancelled")
        ok(len(state["deletes"]) == 1 and state["deletes"][0].startswith("/v1/requests/"),
           "cancel sends DELETE /v1/requests/{id} cleanly")

        # 8. A stalled stream times out: the read timeout is the model-load bound (heylook pings while streaming)
        with hlc.make_heylook_client(srv_url) as def_c:
            ok(
                def_c.timeout.read == hlc.HEYLOOK_LOAD_TIMEOUT_S
                and def_c.timeout.connect == 10.0
                and def_c.timeout.write == 30.0
                and def_c.timeout.pool == 10.0,
                "make_heylook_client defaults to DEFAULT_STREAM_TIMEOUT (read=HEYLOOK_LOAD_TIMEOUT_S)",
            )

        # 9. Pre-POST interrupt_check prevents POST /v1/messages & DELETE
        state["posts"].clear()
        state["deletes"].clear()
        refuses(
            "pre-POST interrupt_check skips POST",
            lambda: hlc.stream_heylook_message(
                srv_url,
                {"model": "qwen-mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                interrupt_check=lambda: (_ for _ in ()).throw(InterruptedError("pre-post abort")),
            ),
            "pre-post abort",
        )
        ok(len(state["posts"]) == 0 and len(state["deletes"]) == 0,
           "pre-POST abort sends 0 POSTs and 0 DELETEs")

        # 10. HTTP >= 400 (server_rejected) skips redundant DELETE
        state["mode"] = "http_400"
        state["posts"].clear()
        state["deletes"].clear()
        refuses(
            "HTTP 400 skips DELETE /v1/requests/{id}",
            lambda: hlc.stream_heylook_message(
                srv_url,
                {"model": "qwen-mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            ),
            "bad request payload",
        )
        ok(len(state["posts"]) == 1 and len(state["deletes"]) == 0,
           "HTTP >= 400 rejection sends 0 DELETE requests")

        # 11. Pass-1 -> Pass-2 repair interrupt aborts before Pass 2 POST (0 mid-stream DELETEs)
        state["mode"] = "repair_and_retry"
        state["attempt"] = 0
        state["posts"].clear()
        state["deletes"].clear()
        aep.clear_rewrite_cache()

        tok_p2 = hlc.HeylookCancelToken()

        def _abort_pass2_only() -> None:
            # Pass 1 stream keeps tok_p2.active_request_id populated until finally: end_request().
            # At Pass 1 -> Pass 2 boundary (after _run_validator fails), len(posts) == 1 and active_request_id == "".
            if len(state["posts"]) == 1 and tok_p2.active_request_id == "":
                raise InterruptedError("cancelled before repair")

        refuses(
            "auto_edit_prompt checks eff_interrupt() before Pass-2 repair",
            lambda: aep.run_auto_edit_rewrite(
                original=SAMPLE_T2VA,
                concept="none",
                edit_intent="Abort before repair",
                base_url=srv_url,
                use_cache=False,
                interrupt_check=_abort_pass2_only,
                cancel_token=tok_p2,
            ),
            "cancelled before repair",
        )
        ok(
            len(state["posts"]) == 1 and len(state["deletes"]) == 0,
            f"Pass-2 interrupt prevented second POST with 0 mid-stream DELETEs (posts={len(state['posts'])}, deletes={len(state['deletes'])})",
        )

        # 12. HeylookCancelToken: pre-cancelled -> 0 POST/DELETE; 404-then-headers retry -> >=2 DELETEs + socket unblock
        tok_pre = hlc.HeylookCancelToken()
        tok_pre.cancel()
        state["posts"].clear()
        state["deletes"].clear()
        refuses(
            "pre-cancelled HeylookCancelToken aborts before POST",
            lambda: hlc.stream_heylook_message(
                srv_url,
                {"model": "qwen-mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                cancel_token=tok_pre,
            ),
            "cancelled",
        )
        ok(len(state["posts"]) == 0 and len(state["deletes"]) == 0,
           "pre-cancelled HeylookCancelToken makes 0 POSTs and 0 DELETEs")

        state["mode"] = "cancel_on_chunk"
        state["posts"].clear()
        state["deletes"].clear()
        state["delete_404_once"] = True
        state["stalled_headers"] = True
        stalled_ev = threading.Event()
        state["stalled_ev"] = stalled_ev
        tok_race = hlc.HeylookCancelToken()

        def _fire_early_cancel() -> None:
            time.sleep(0.06)
            tok_race.cancel()

        canceller = threading.Thread(target=_fire_early_cancel, daemon=True)
        canceller.start()
        t_stall_start = time.monotonic()
        try:
            refuses(
                "HeylookCancelToken retries DELETE after initial 404 when stalled headers unblock",
                lambda: hlc.stream_heylook_message(
                    srv_url,
                    {"model": "qwen-mock", "messages": [{"role": "user", "content": "hi"}], "stream": True},
                    cancel_token=tok_race,
                ),
                "cancelled",
            )
        finally:
            stalled_ev.set()
            state["stalled_headers"] = False
            state.pop("stalled_ev", None)
            canceller.join(timeout=2.0)
        stall_elapsed = time.monotonic() - t_stall_start
        ok(
            stall_elapsed < 0.8 and len(state["deletes"]) >= 2 and tok_race.active_request_id == "",
            f"404 pre-wire DELETE retried and client close unblocked stalled POST cleanly (elapsed={stall_elapsed:.2f}s, deletes={len(state['deletes'])})",
        )

        # 12b. Two cancel paths at once (the cancel call, the stream's own abort) send one DELETE:
        # the second waits for the first's answer instead of sending the same request beside it.
        state["deletes"].clear()
        del_arrived, del_release = threading.Semaphore(0), threading.Event()
        state["delete_gate"] = (del_arrived, del_release)
        tok_pair = hlc.HeylookCancelToken()
        tok_pair.begin_request(srv_url, "req-two-cancel-paths")
        pair_first: list[Any] = []
        pair_second: list[Any] = []
        t_first = threading.Thread(target=lambda: pair_first.append(tok_pair.cancel()), daemon=True)
        t_second = threading.Thread(target=lambda: pair_second.append(tok_pair.cancel_if_needed()), daemon=True)
        first_arrived = second_arrived = False
        try:
            t_first.start()
            first_arrived = del_arrived.acquire(timeout=2.0)
            t_second.start()
            # A second DELETE, if one is sent, arrives while the first is still held open.
            second_arrived = del_arrived.acquire(timeout=0.4)
        finally:
            del_release.set()
            t_first.join(timeout=4.0)
            t_second.join(timeout=4.0)
            state.pop("delete_gate", None)
        ok(
            first_arrived
            and not second_arrived
            and len(state["deletes"]) == 1
            and bool(pair_first and pair_first[0].get("upstream_cancelled") is True)
            and pair_second == [True],
            "two concurrent cancel paths send one DELETE and both report it confirmed",
            f"deletes={len(state['deletes'])} first={pair_first} second={pair_second}",
        )

        # 13. llm_pairs holistic contract: Auto default (""), H3_HEYLOOK_MODEL stale fallback, thinking/budget forwarding
        from control_vector import llm_pairs
        ok(hlc.DEFAULT_HEYLOOK_MODEL == "", "DEFAULT_HEYLOOK_MODEL is '' Auto (never hardcoded)")
        state["mode"] = "good"
        state["posts"].clear()
        state["deletes"].clear()
        prev_hl_model = os.environ.get("H3_HEYLOOK_MODEL")
        try:
            os.environ["H3_HEYLOOK_MODEL"] = "removed-mac-model"
            lp_fallback = llm_pairs._generate_pairs_with_llm(
                provider="heylook",
                model_spec=hlc.DEFAULT_HEYLOOK_MODEL,
                concept_prompt="Test concept fallback",
                heylook_url=srv_url,
                thinking="off",
                reasoning_effort="high",
                thinking_budget=1024,
            )
            ok(
                len(state["posts"]) == 1
                and lp_fallback["model"] == "qwen-mock"
                and state["posts"][0].get("thinking") is False
                and "reasoning_effort" not in state["posts"][0],
                "stale H3_HEYLOOK_MODEL falls back cleanly to Auto resident and forwards thinking='off'",
            )
        finally:
            if prev_hl_model is None:
                os.environ.pop("H3_HEYLOOK_MODEL", None)
            else:
                os.environ["H3_HEYLOOK_MODEL"] = prev_hl_model
        tok_lp = hlc.HeylookCancelToken()
        tok_lp.cancel()
        state["posts"].clear()
        refuses(
            "llm_pairs respects pre-cancelled HeylookCancelToken",
            lambda: llm_pairs._generate_pairs_with_llm(
                provider="heylook",
                model_spec="",
                concept_prompt="Test cancel",
                heylook_url=srv_url,
                cancel_token=tok_lp,
            ),
            "cancelled",
        )
        ok(len(state["posts"]) == 0, "llm_pairs pre-cancelled token sends 0 POSTs")

        # 14. Heylook v2.0.573 features: off_rejects_depth, depth=None, retired LLM steering & loop_contrast stripped,
        # layer_contrast + top_n_sigma + xtc_* + preserve_thinking, thinking.prefix nested wire_target & 400 guards,
        # dynamic /v1/presets/schema derivation, image-plan estimated vs resident, chat_template provenance,
        # clear_heylook_cache 503 model_overloaded retry & fast-fail, system_media, patch_align_px resize, & video blocks.
        off_row = {
            "id": "qwen4-off-rejects",
            "capabilities": [
                "chat", "vision", "video", "thinking", "thinking_budget",
                "steering", "loop_contrast", "layer_contrast", "preserve_thinking",
            ],
            "engine": {
                "template": {
                    "origin": {"value": "heylook_override"},
                    "path": {"value": "/tmp/host_dir/chat_template.heylook.jinja"},
                    "sha256": {"value": "disksha123"},
                    "running_sha256": {"value": "runsha456"},
                    "prefix_stable": {"value": True},
                },
                "thinking": {
                    "switch": True,
                    "off_rejects_depth": True,
                    "depth": {"values": ["low", "high"], "off": ["none"], "unknown": "verbatim"},
                },
                "vision": {"supports_system_media": True, "supports_video": True, "patch_align_px": 32, "min_pixels": 64 * 64, "max_pixels": 512 * 512},
            },
        }
        b_off = hlc.build_heylook_request_body(
            model_row=off_row,
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            thinking="off",
            sampler_mode="custom",
            reasoning_effort_override="incompatible_depth",
            default_reasoning_effort="high",
            preset_fields={"steering": {"calm": 0.8}, "loop_contrast": 0.3, "thinking_prefix": "Start slow:"},
            sampler_overrides={
                "loop_contrast": 0.4,
                "layer_contrast": 0.25,
                "top_n_sigma": 2.0,
                "xtc_probability": 0.5,
                "xtc_threshold": 0.1,
                "preserve_thinking": False,
                "steering": {"cinematic": -0.5},
            },
        )
        ok(
            b_off.get("thinking") is False
            and "reasoning_effort" not in b_off
            and "steering" not in b_off
            and "loop_contrast" not in b_off
            and b_off.get("layer_contrast") == 0.25
            and b_off.get("top_n_sigma") == 2.0
            and b_off.get("xtc_probability") == 0.5
            and b_off.get("xtc_threshold") == 0.1
            and b_off.get("preserve_thinking") is False,
            "off strips invalid reasoning_effort, retired steering & loop_contrast unconditionally; v2.0.573 fields forward cleanly",
        )
        # thinking_prefix -> thinking.prefix nested wire_target & 400 guards
        cp_on = hlc._compile_preset_body_fields({"name": "pfx", "params": {"thinking_prefix": "Check constraints:"}}, off_row)
        ok(cp_on.get("thinking") == {"prefix": "Check constraints:"}, f"thinking_prefix maps to thinking.prefix: {cp_on}")
        cp_off_d = hlc._compile_preset_body_fields(
            {"name": "pfx-off", "params": {"thinking_prefix": "Check:", "reasoning_effort": "none"}}, off_row
        )
        ok(cp_off_d.get("thinking") is False, f"off reasoning_effort drops thinking_prefix: {cp_off_d}")
        def_off_row = {
            "id": "def-off",
            "capabilities": ["chat", "thinking", "reasoning_effort"],
            "engine": {"thinking": {"switch": True, "depth": {"values": ["none", "low"], "off": ["none"], "default": "none"}}},
        }
        cp_def_off = hlc._compile_preset_body_fields({"name": "pfx-def-off", "params": {"thinking_prefix": "Check:"}}, def_off_row)
        ok("thinking" not in cp_def_off, f"model default off depth drops thinking_prefix: {cp_def_off}")
        b_cont = hlc.build_heylook_request_body(
            model_row=off_row,
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            thinking="on",
            preset_fields={"thinking": {"type": "enabled", "prefix": "Check:"}},
            extra_messages=[{"role": "assistant", "content": "Partial"}],
        )
        ok(b_cont.get("thinking") == {"type": "enabled"}, f"continuation strips thinking.prefix: {b_cont.get('thinking')}")
        # The preset turns thinking off and the request turns it on: the opener and the cap still go.
        b_reopened = hlc.build_heylook_request_body(
            model_row=off_row,
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            thinking="on",
            sampler_mode="custom",
            sampler_overrides={"thinking_prefix": "Check: ", "thinking_budget_tokens": 256},
            preset_fields={"thinking": False},
        )
        ok(
            b_reopened.get("thinking") == {"type": "enabled", "prefix": "Check: ", "budget_tokens": 256},
            f"thinking on over a preset's off keeps the opener and the cap: {b_reopened.get('thinking')}",
        )
        b_still_off = hlc.build_heylook_request_body(
            model_row=off_row,
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            thinking="model default",
            sampler_mode="custom",
            sampler_overrides={"thinking_prefix": "Check: "},
            preset_fields={"thinking": False},
        )
        ok(b_still_off.get("thinking") is False, f"a preset's off stands unless the request turns it on: {b_still_off.get('thinking')}")
        ok(
            hlc.parse_sampler_field("thinking_prefix", "Let me check:\n") == "Let me check:\n"
            and hlc.parse_sampler_field("thinking_prefix", "  \n") is None,
            "a saved thinking opener keeps its own line breaks and spaces, as a preset's does",
        )
        b_def_off = hlc.build_heylook_request_body(
            model_row=def_off_row,
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            thinking="model default",
            preset_fields={"thinking": {"prefix": "Check:"}},
        )
        ok("thinking" not in b_def_off, f"build_heylook_request_body strips thinking.prefix on default off depth: {b_def_off}")
        # Dynamic build_sampler_field_specs from /v1/presets/schema
        dyn_specs = hlc.build_sampler_field_specs({
            "sampler_fields": {
                "temperature": {"type": "number", "min": 0.0, "max": 2.0, "providers": ["mlx"]},
                "loop_contrast": {"type": "number", "min": 0.0, "max": 2.0},
                "thinking_prefix": {"type": "string", "max_length": 4096, "wire_target": "thinking.prefix", "depends_on": {"enable_thinking": True}},
                "preserve_thinking": {"type": "boolean", "capability": "preserve_thinking"},
                "brand_new_knob": {"type": "number", "min": 0.0, "max": 5.0, "wire_target": "brand_new_knob"},
            }
        })
        dyn_names = [s["name"] for s in dyn_specs]
        dyn_by_name = {s["name"]: s for s in dyn_specs}
        tp_spec = dyn_by_name.get("thinking_prefix") or {}
        ok(
            "temperature" in dyn_names
            and "preserve_thinking" in dyn_names
            and "brand_new_knob" in dyn_names
            and "loop_contrast" not in dyn_names
            and "thinking_prefix" in dyn_names
            and tp_spec.get("kind") == "string"
            and tp_spec.get("wire_target") == "thinking.prefix"
            and tp_spec.get("max_length") == 4096
            and tp_spec.get("depends_on") == {"enable_thinking": True}
            and all("providers" not in s for s in dyn_specs),
            f"build_sampler_field_specs derives live fields dynamically (including thinking_prefix) and drops retired/providers: {dyn_names}",
        )
        hlc.invalidate_heylook_discovery_cache()
        # chat_template provenance (prefers running_sha256, strips absolute path)
        ct_prov = hlc.build_heylook_provenance(requested_model="qwen4-off-rejects", model_row=off_row)
        ok(
            ct_prov.get("chat_template") == {
                "origin": "heylook_override",
                "path": "chat_template.heylook.jinja",
                "sha256": "runsha456",
                "prefix_stable": True,
            },
            f"chat_template provenance recorded safely: {ct_prov.get('chat_template')}",
        )
        # plan_heylook_images: estimated: true must NOT set resident=True, and targets still apply
        import httpx as _httpx
        est_calls = {"n": 0}
        def _est_handler(req: _httpx.Request) -> _httpx.Response:
            est_calls["n"] += 1
            return _httpx.Response(
                200,
                json={"model_id": "m", "estimated": True, "images": [{"size": [600, 400], "tokens": 120, "target": [384, 256]}]},
            )
        orig_mk_est = hlc.make_heylook_client
        hlc.make_heylook_client = lambda base, **kw: _httpx.Client(transport=_httpx.MockTransport(_est_handler), trust_env=False)  # type: ignore[assignment]
        try:
            est_plan = hlc.plan_heylook_images("http://127.0.0.1:8000", "m", [(600, 400)])
        finally:
            hlc.make_heylook_client = orig_mk_est
        ok(
            est_plan.get("resident") is False and est_plan.get("estimated") is True and est_plan.get("planned") is True,
            f"unloaded estimated image-plan must not report resident=True: {est_plan}",
        )
        # clear_heylook_cache retries HTTP 503 model_overloaded (+ Retry-After) until 200,
        # and fails fast on 503 auth_misconfigured (even with Retry-After) or generic 503 without Retry-After.
        clear_calls = {"n": 0}
        sleeps: list[float] = []
        def _clear_handler(req: _httpx.Request) -> _httpx.Response:
            clear_calls["n"] += 1
            if clear_calls["n"] == 1:
                return _httpx.Response(
                    503,
                    headers={"Retry-After": "1"},
                    json={"error": {"code": "model_overloaded", "message": "model is busy"}},
                )
            return _httpx.Response(200, json={"deleted_count": 3})
        orig_mk_clr = hlc.make_heylook_client
        hlc.make_heylook_client = lambda base, **kw: _httpx.Client(transport=_httpx.MockTransport(_clear_handler), trust_env=False)  # type: ignore[assignment]
        try:
            clr_res = hlc.clear_heylook_cache("http://127.0.0.1:8000", model_id="m", sleep_fn=sleeps.append)
        finally:
            hlc.make_heylook_client = orig_mk_clr
        ok(
            clear_calls["n"] == 2 and clr_res == {"deleted_count": 3} and sum(sleeps) >= 1.0,
            f"clear_heylook_cache retries 503 model_overloaded until cleared: calls={clear_calls['n']} res={clr_res} sleeps={sleeps}",
        )

        auth_calls = {"n": 0}
        auth_sleeps: list[float] = []
        def _clear_auth_misconfigured(req: _httpx.Request) -> _httpx.Response:
            auth_calls["n"] += 1
            return _httpx.Response(
                503,
                headers={"Retry-After": "1"},
                json={"error": {"code": "auth_misconfigured", "message": "key perms"}},
            )
        hlc.make_heylook_client = lambda base, **kw: _httpx.Client(transport=_httpx.MockTransport(_clear_auth_misconfigured), trust_env=False)  # type: ignore[assignment]
        auth_failed_fast = False
        try:
            hlc.clear_heylook_cache("http://127.0.0.1:8000", model_id="m", sleep_fn=auth_sleeps.append)
        except PermissionError as exc:
            auth_failed_fast = "auth_misconfigured" in str(exc) and auth_calls["n"] == 1 and not auth_sleeps
        finally:
            hlc.make_heylook_client = orig_mk_clr
        ok(auth_failed_fast, f"clear_heylook_cache fails fast on 503 auth_misconfigured: calls={auth_calls['n']} sleeps={auth_sleeps}")

        gen_calls = {"n": 0}
        gen_sleeps: list[float] = []
        def _clear_generic_503(req: _httpx.Request) -> _httpx.Response:
            gen_calls["n"] += 1
            return _httpx.Response(503, json={"error": {"code": "internal_error", "message": "down"}})
        hlc.make_heylook_client = lambda base, **kw: _httpx.Client(transport=_httpx.MockTransport(_clear_generic_503), trust_env=False)  # type: ignore[assignment]
        gen_failed_fast = False
        try:
            hlc.clear_heylook_cache("http://127.0.0.1:8000", model_id="m", sleep_fn=gen_sleeps.append)
        except RuntimeError as exc:
            gen_failed_fast = (
                not isinstance(exc, hlc.HeylookOverloadedError)
                and gen_calls["n"] == 1
                and not gen_sleeps
            )
        finally:
            hlc.make_heylook_client = orig_mk_clr
        ok(gen_failed_fast, f"clear_heylook_cache fails fast on generic 503 without Retry-After: calls={gen_calls['n']} sleeps={gen_sleeps}")
        b_none_fold = hlc.build_heylook_request_body(
            model_row=off_row,
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            thinking="model default",
            sampler_mode="custom",
            reasoning_effort_override="none",
        )
        ok(b_none_fold.get("thinking") is False and "reasoning_effort" not in b_none_fold, "depth.off folds 'none' into thinking=False")
        b_verb = hlc.build_heylook_request_body(
            model_row=off_row,
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            thinking="on",
            sampler_mode="custom",
            reasoning_effort_override="ultra_deep",
            preset_fields={"_system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]},
        )
        ok(
            b_verb.get("reasoning_effort") == "ultra_deep"
            and isinstance(b_verb.get("system"), list)
            and len(b_verb["system"]) == 2
            and b_verb["system"][0]["type"] == "image",
            "depth.unknown=='verbatim' preserves custom depth & _system_media compiles into system blocks",
        )
        b_nocap_sys = hlc.build_heylook_request_body(
            model_row={"id": "plain", "capabilities": ["chat"], "engine": {"thinking": {"depth": None}}},
            system_prompt="base sys",
            user_prompt="usr",
            prepared_images=[],
            preset_fields={"_system_media": [{"type": "image"}], "loop_contrast": 0.5, "layer_contrast": 0.3, "reasoning_effort": "high", "steering": {"calm": 0.5}},
        )
        ok(
            isinstance(b_nocap_sys.get("system"), str)
            and "loop_contrast" not in b_nocap_sys
            and "layer_contrast" not in b_nocap_sys
            and "steering" not in b_nocap_sys
            and "reasoning_effort" not in b_nocap_sys,
            "unsupported system_media, contrast, retired steering, and depth=None fields are stripped cleanly",
        )
        # Patch-aligned resize
        import io as _io
        from PIL import Image as _Image
        im_buf = _io.BytesIO()
        _Image.new("RGB", (601, 403), (80, 90, 100)).save(im_buf, format="PNG")
        _b64_resized, _mt = hlc.prepare_heylook_image(im_buf.getvalue(), vision_meta=off_row["engine"]["vision"])
        import base64 as _b64
        r_img = _Image.open(_io.BytesIO(_b64.b64decode(_b64_resized)))
        ok(r_img.width % 32 == 0 and r_img.height % 32 == 0, f"patch_align_px=32 snapped size to {r_img.size}")
        # Video blocks vs fallback
        vblocks_native = hlc.build_heylook_video_blocks([("AA==", "image/jpeg")], model_row=off_row, fps=2.0)
        vblocks_fallback = hlc.build_heylook_video_blocks([("AA==", "image/jpeg")], model_row={"id": "no-vid", "capabilities": ["chat", "vision"]}, fps=2.0)
        ok(
            len(vblocks_native) == 2
            and vblocks_native[0] == {"type": "text", "text": "<Video 1>:"}
            and vblocks_native[1]["type"] == "video"
            and len(vblocks_fallback) == 2 and vblocks_fallback[0]["type"] == "text" and "keyframe" in vblocks_fallback[0]["text"],
            "build_heylook_video_blocks emits native video block when supported else labeled keyframe fallback",
        )
        # Assistant ThinkingBlock replay on repair
        replay = hlc.assistant_replay_message(hlc.HeylookStreamResult(text="bad", thinking="step 1 reason", model="qwen-mock", stop_reason="end_turn", usage={}))
        ok(
            isinstance(replay.get("content"), list)
            and replay["content"][0] == {"type": "thinking", "thinking": "step 1 reason"}
            and replay["content"][1] == {"type": "text", "text": "bad"},
            "assistant_replay_message preserves ThinkingBlock before text",
        )
        # Catalog probe preserves request_fields=None and detects singular 'embedding'
        cat_mock = hlc.probe_heylook_catalog(srv_url)
        ok(
            cat_mock["reachable"] is True and any(m.get("request_fields") is None for m in cat_mock["models"]),
            f"probe_heylook_catalog preserves request_fields=None: {cat_mock['models']}",
        )
    finally:
        aep.clear_rewrite_cache()
        srv.shutdown()
        srv.server_close()


def check_shipped_workflows() -> None:
    print("[5/5] shipped auto-edit workflows + privacy guard")
    for fname, is_r2v in (
        ("workflows/h3_text_to_video_pika_auto_edit_guidance_api.json", False),
        ("workflows/h3_image_ref_plus_text_to_video_pika_auto_edit_guidance_api.json", True),
    ):
        p = REPO / fname
        raw = p.read_text(encoding="utf-8")
        ok(
            re.search(r"https?://(?:192\.168\.|10\.|172\.(?:1[6-9]|2\d|3[01])\.)", raw) is None,
            f"{fname} contains no private LAN URL",
        )
        g = json.loads(raw)
        n130 = g.get("130") or {}
        n130_in = n130.get("inputs") or {}
        ok(n130.get("class_type") == h3_config.AUTO_EDIT_PROMPT_NODE
           and n130_in.get("base_url") == ""
           and n130_in.get("model") == ""
           and n130_in.get("concept") == "cyberpunk_neon_rain",
           f"{fname} node 130 uses blank base_url/model and worked concept")
        ok((g.get("9") or {}).get("inputs", {}).get("edit_plan") == ["130", 2]
           and (g.get("131") or {}).get("inputs", {}).get("prompt") == ["130", 1]
           and (g.get("5") or {}).get("inputs", {}).get("prompt") == ["130", 0]
           and (g.get("26") or {}).get("inputs", {}).get("conditioning") == ["131", 0]
           and (g.get("9") or {}).get("inputs", {}).get("edited") == ["26", 0]
           and (g.get("9") or {}).get("inputs", {}).get("original") == ["5", 0],
           f"{fname} wires edit_plan -> EditGuider, Preflight on edited (131) so lazy original skips node 5, and node 5 <- 130[0]")
        if is_r2v:
            ok("images.image_1" in n130_in
               and (g.get("135") or {}).get("inputs", {}).get("edit_plan") == ["130", 2],
               f"{fname} forwards <Picture 1> -> node 130 and edit_plan -> ReleaseReferences")
        desc = wf_prompts.describe(g)
        cs = {c.node_id: c for c in wf_prompts.carriers(g)}
        ok(bool(desc.get("prompt_id"))
           and bool(desc.get("prompt_sha256"))
           and "5" in cs and bool(cs["5"].text) and not cs["5"].unresolved
           and "131" in cs and not cs["131"].unresolved,
           f"{fname} carriers & describe() resolve written prompt cleanly")

    # Verify MiniMaxH3EditGuider lazy=True skips 'original' on fast_1x / unmasked auto_fast_1x,
    # and requests 'original' when masked or lock_take.
    plan_auto_1x = aep.EditPlan(
        first_step=0, last_step=3, streams="independent", audio_scale=1.0,
        ref_end_percent=1.0, temporal_curve="whole_clip", force_scale=None,
        manual_widgets=False, visual_changed=True, audio_changed=True,
        preserve_step0_layout=False, deforms_ref_silhouette=False, auto_fast_1x=True,
    )
    plan_lock = aep.EditPlan(
        first_step=1, last_step=3, streams="both", audio_scale=1.0,
        ref_end_percent=1.0, temporal_curve="whole_clip", force_scale=None,
        manual_widgets=False, visual_changed=True, audio_changed=False,
        preserve_step0_layout=True, deforms_ref_silhouette=False, auto_fast_1x=False,
    )
    ok(eg.MiniMaxH3EditGuider.check_lazy_status(original=None, edit_plan=plan_auto_1x, mask=None) == [],
       "MiniMaxH3EditGuider.check_lazy_status skips 'original' on unmasked auto_fast_1x")
    ok(eg.MiniMaxH3EditGuider.check_lazy_status(original=None, edit_plan=plan_auto_1x, mask=torch.ones((1, 8, 8))) == ["original"],
       "MiniMaxH3EditGuider.check_lazy_status requests 'original' when spatial mask is wired")
    ok(eg.MiniMaxH3EditGuider.check_lazy_status(original=None, edit_plan=plan_lock, mask=None) == ["original"],
       "MiniMaxH3EditGuider.check_lazy_status requests 'original' on lock_take (first_step=1)")
    dummy_edited = [[torch.zeros((1, 12, 64)), {"minimax_token_tags": torch.ones((1, 12), dtype=torch.long)}]]
    out_lazy = eg.MiniMaxH3EditGuider.execute(
        _DummyModel(), None, dummy_edited, 1.5, 0, edit_plan=plan_auto_1x
    )
    ok(out_lazy[0].edit_scale == 1.0 and out_lazy[0].first_step == 0,
       "MiniMaxH3EditGuider.execute succeeds with original=None on lazy 1x path")

    # Verify h3_prompt_contract across FL2VA/I2VA/L2VA, multimodal H3References, ref2va speaker binding, & single_frame
    import h3_prompt_contract as pc
    import reference_order as ro

    fl_body = (
        "## section: integrated_multimodal_description\n"
        "[Shot 1] Live-action, cinematic. Picture 1 shows a quiet dock at dawn. "
        "[Shot 2] The shot cuts to Picture 2 as the ferry arrives.\n\n"
        "## section: overall_soundscape\nHarbor waves and ferry horn.\n\n"
        "## section: non_diegetic_music\nN/A\n\n"
        "## axes\nvisual_changed: true\naudio_changed: true\npreserve_step0_layout: false\n"
        "deforms_ref_silhouette: false\ntemporal_curve: whole_clip\nreason: fl2va test\n"
    )
    fl_res = aep.validate_fresh_h3_prompt(fl_body, n_images=2, resolved_mode="fl2va", length=192)
    want_fl_p1 = (
        "How the reference pictures align with the target video \u2014 "
        "Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; "
        "Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video."
    )
    ok(fl_res["edited_prompt"].splitlines()[0] == want_fl_p1,
       "h3_prompt_contract stamps exact FL2VA Part One with bare Picture/Shot and 8.00s duration for 192 frames")
    refreshed_141 = pc.stamp_part_one(fl_res["edited_prompt"], mode="fl2va", length=141)
    ok("5.88-second mark" in refreshed_141.splitlines()[0] and refreshed_141.count("How the reference pictures") == 1,
       "stamp_part_one refreshes FL2VA S.SS cleanly when length changes without duplicating Part One")
    u_fl2v = aep.build_fresh_prompt_user_prompt(
        concept_brief=None,
        edit_intent="Ferry glides into harbor at dawn.",
        n_images=2,
        resolved_mode="fl2va",
        length=192,
    )
    ok("one continuous [Shot 1]" in u_fl2v and "2-3 concrete cinematic shots" not in u_fl2v,
       "build_fresh_prompt_user_prompt prefers one continuous [Shot 1] for fl2va")
    u_t2v = aep.build_fresh_prompt_user_prompt(
        concept_brief=None,
        edit_intent="Ferry glides into harbor at dawn.",
        n_images=0,
        resolved_mode="t2va",
        length=192,
    )
    ok("2-3 concrete cinematic shots" in u_t2v and "unless the user explicitly asks for a single unbroken shot" in u_t2v,
       "build_fresh_prompt_user_prompt allows explicit single-take override on long non-fl2va runs")

    # Multimodal H3References manifest via reference_order.assign_labels: <Audio 1> before <Video 1>, plus synthetic video
    class _FakeImgRef:
        image = None
    class _FakeVidRef:
        frames = None
        soundtrack = object()
        allow_upscale = False
    class _FakeAudRef:
        audio = object()
    mf = pc.describe_references((_FakeImgRef(), _FakeVidRef(), _FakeAudRef()))
    ok(mf.labels == ("<Picture 1>", "<Audio 1>", "<Video 1>", "<Audio 2>")
       and mf.has_synthetic_video is True,
       "describe_references preserves reference_order.assign_labels (<Audio 1> before <Video 1>) and flags synthetic video")
    plan_syn = aep.compile_edit_plan(
        axes={"visual_changed": True, "audio_changed": True, "preserve_step0_layout": False, "deforms_ref_silhouette": False},
        changed_sections=("detailed_description",),
        take_mode="auto",
        timing="auto",
        has_references_or_ref2va=True,
        is_sectioned=True,
        has_synthetic_video=True,
    )
    ok(abs(plan_syn.video_end_percent - 0.33) < 1e-6,
       "compile_edit_plan sets video_end_percent=0.33 when synthetic trajectory video is wired")

    # Ref2VA mechanical validation: refuses missing (Sx) before <d> AND refuses (S1) in retention_analysis
    bad_speech_ref = (
        "## section: subject_definitions\n<Subject 1> from <Picture 1>: woman in linen.\n\n"
        "## section: summary\n[reference generation] <Subject 1> speaks in a courtyard.\n\n"
        "## section: retention_analysis\n<Subject 1> (appears in [Shot 1]): fully_preserved - face retained.\n\n"
        "## section: detailed_description\nLive-action. [Shot 1] <Subject 1> whispers <d>[English] Hello.</d>\n\n"
        "## section: overall_soundscape\nQuiet courtyard breeze.\n\n"
        "## section: non_diegetic_music\nN/A\n\n"
        "## axes\nvisual_changed: true\naudio_changed: true\npreserve_step0_layout: false\n"
        "deforms_ref_silhouette: false\ntemporal_curve: whole_clip\nreason: test\n"
    )
    refuses("ref2va <d> without (Sx) speaker ID triggers ValidationRepairError",
            lambda: aep.validate_fresh_h3_prompt(bad_speech_ref, n_images=1, resolved_mode="ref2va"),
            "(Sx)")
    bad_ret_sx = bad_speech_ref.replace(
        "<Subject 1> (appears in [Shot 1]): fully_preserved - face retained.",
        "<Subject 1> (S1) (appears in [Shot 1]): fully_preserved - face retained.",
    ).replace("<Subject 1> whispers <d>", "<Subject 1> (S1) whispers <d>")
    refuses("ref2va (S1) inside retention_analysis triggers ValidationRepairError",
            lambda: aep.validate_fresh_h3_prompt(bad_ret_sx, n_images=1, resolved_mode="ref2va"),
            "retention_analysis")

    # single_frame sectionless visual prose
    sf_reply = (
        "## section: _unsectioned\nEdit <Picture 1>. Shift the studio lighting to golden hour sunset.\n\n"
        "## axes\nvisual_changed: true\naudio_changed: false\npreserve_step0_layout: false\n"
        "deforms_ref_silhouette: false\ntemporal_curve: whole_clip\nreason: single frame edit\n"
    )
    sf_res = aep.validate_fresh_h3_prompt(sf_reply, n_images=1, resolved_mode="single_frame", length=1)
    ok("overall_soundscape" not in sf_res["edited_prompt"] and sf_res["axes"]["audio_changed"] is False,
       "single_frame mode emits sectionless visual prose with audio_changed=False")

    # Verify MiniMaxH3PromptExpander (dedicated 1x Easy Button) and clean 20-input AutoEditPrompt split
    import h3_prompt_expander as pe

    ae_in_names = [i.id for i in aep.MiniMaxH3AutoEditPrompt.define_schema().inputs]
    ok(len(ae_in_names) == 23 and "references" not in ae_in_names and "prompt_mode" not in ae_in_names,
       f"MiniMaxH3AutoEditPrompt stays focused on 2x edits without bolted-on fresh widgets (inputs={len(ae_in_names)})")
    pe_schema = pe.MiniMaxH3PromptExpander.define_schema()
    pe_in_names = [i.id for i in pe_schema.inputs]
    pe_out_names = [o.display_name for o in pe_schema.outputs]
    ok("prompt" in pe_in_names and "references" in pe_in_names and "first_frame" in pe_in_names
       and "last_frame" in pe_in_names and "length" in pe_in_names
       and pe_out_names == ["prompt", "video_end_percent", "thinking", "report", "ref_end_percent"],
       "MiniMaxH3PromptExpander exposes clean 1x Easy-Button inputs and (prompt, video_end_percent, thinking, report, ref_end_percent) outputs")
    ok(pe.resolve_expander_mode("auto", length=141) == "t2va"
       and pe.resolve_expander_mode("auto", length=1) == "single_frame"
       and pe.resolve_expander_mode("auto", first_frame=object(), length=141) == "i2va"
       and pe.resolve_expander_mode("auto", last_frame=object(), length=141) == "l2va"
       and pe.resolve_expander_mode("auto", first_frame=object(), last_frame=object(), length=141) == "fl2va"
       and pe.resolve_expander_mode("auto", references=(_FakeImgRef(),), length=141) == "ref2va",
       "MiniMaxH3PromptExpander auto mode infers all 6 H3 modes from wired sockets + length")
    pass_res = pe.expand_video_prompt(
        prompt="integrated_multimodal_description:\n[Shot 1] Live-action. Picture 1 opens to Picture 2.\n\noverall_soundscape:\nWind.\n\nnon_diegetic_music:\nN/A",
        enabled=False,
        first_frame=object(),
        last_frame=object(),
        length=192,
    )
    ok("8.00-second mark" in pass_res["prompt"].splitlines()[0]
       and abs(pass_res["video_end_percent"] - 1.0) < 1e-6
       and abs(pass_res["ref_end_percent"] - 1.0) < 1e-6,
       "MiniMaxH3PromptExpander enabled=False passes prompt through offline and stamps exact FL2VA 8.00s Part One")
    syn_pass = pe.expand_video_prompt(
        prompt="subject_definitions:\n<Subject 1> from <Picture 1>.\n",
        enabled=False,
        references=(_FakeImgRef(), _FakeVidRef()),
        length=141,
    )
    ok(abs(syn_pass["video_end_percent"] - 0.33) < 1e-6
       and abs(syn_pass["ref_end_percent"] - 1.0) < 1e-6,
       "MiniMaxH3PromptExpander outputs video_end_percent=0.33 when references contains synthetic trajectory video")

    # Verify all 3 shipped 1x Easy-Button workflows wire MiniMaxH3PromptExpander -> BasicGuider (zero EditGuider)
    for wf_name, mode_kind in (
        ("h3_text_to_video_pika_prompt_expander_api.json", "t2v"),
        ("h3_first_last_frame_pika_prompt_expander_api.json", "fl2v"),
        ("h3_image_ref_plus_text_to_video_pika_prompt_expander_api.json", "r2v"),
    ):
        wf_path = REPO / "workflows" / wf_name
        if not wf_path.is_file():
            FAILURES.append(f"missing shipped 1x expander workflow: {wf_name}")
            continue
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        base_ok = (
            wf.get("14", {}).get("class_type") == "MiniMaxH3PromptExpander"
            and wf.get("5", {}).get("inputs", {}).get("prompt") == ["14", 0]
            and wf.get("75", {}).get("class_type") == "PreviewAny"
            and wf.get("75", {}).get("inputs", {}).get("source") == ["14", 0]
            and wf.get("9", {}).get("class_type") == "BasicGuider"
            and "130" not in wf
            and "131" not in wf
        )
        if mode_kind in ("t2v", "r2v"):
            base_ok = (
                base_ok
                and wf.get("27", {}).get("inputs", {}).get("length") == 192
                and wf.get("27", {}).get("inputs", {}).get("shape") == "wide"
                and "1152x768" in str(wf.get("27", {}).get("inputs", {}).get("shape.wide_resolution", ""))
            )
        else:
            base_ok = (
                base_ok
                and wf.get("134", {}).get("class_type") == "PrimitiveInt"
                and wf.get("134", {}).get("inputs", {}).get("value") == 192
                and wf.get("5", {}).get("inputs", {}).get("length") == ["134", 0]
                and wf.get("14", {}).get("inputs", {}).get("length") == ["134", 0]
                and wf.get("14", {}).get("inputs", {}).get("first_frame") == wf["5"]["inputs"]["first_frame"]
                and wf.get("14", {}).get("inputs", {}).get("last_frame") == wf["5"]["inputs"]["last_frame"]
            )
        ok(base_ok, f"{wf_name} wires 1x MiniMaxH3PromptExpander -> BasicGuider cleanly at 192f (8.00s)")
        if mode_kind == "r2v":
            ok(wf.get("132", {}).get("class_type") == "MiniMaxH3EncodeReferences"
               and wf.get("5", {}).get("class_type") == "MiniMaxH3PromptOnReferences"
               and wf.get("5", {}).get("inputs", {}).get("encoded_references") == ["132", 0]
               and wf.get("135", {}).get("inputs", {}).get("video_end_percent") == ["14", 1]
               and wf.get("135", {}).get("inputs", {}).get("end_percent") == ["14", 4]
               and wf.get("14", {}).get("inputs", {}).get("references") == wf["132"]["inputs"]["references"],
               f"{wf_name} caches references via EncodeReferences/PromptOnReferences and links video_end_percent + ref_end_percent")

    # Verify base desktop Pika r2v workflows now also split-cache EncodeReferences + PromptOnReferences
    for r2v_rel in (
        "workflows/h3_image_ref_plus_text_to_video_pika_api.json",
        "workflows/h3_image_ref_plus_text_to_video_pika_control_vector_api.json",
        "workflows/daily/h3_preview_pika_ref2va_api.json",
    ):
        rwf = json.loads((REPO / r2v_rel).read_text(encoding="utf-8"))
        ok(rwf.get("132", {}).get("class_type") == "MiniMaxH3EncodeReferences"
           and rwf.get("5", {}).get("class_type") == "MiniMaxH3PromptOnReferences"
           and rwf.get("5", {}).get("inputs", {}).get("encoded_references") == ["132", 0]
           and rwf.get("26", {}).get("inputs", {}).get("samples") == ["132", 1]
           and rwf.get("10", {}).get("inputs", {}).get("latent_image") == ["26", 1],
           f"{r2v_rel} split-caches references via 132=MiniMaxH3EncodeReferences + 5=MiniMaxH3PromptOnReferences")
    _ = ro


def check_cache_invalidation_and_custom_extend() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading

    print("[6/6] preset cache invalidation, custom_system_prompt @extend, & interrupt_check")
    state: dict[str, Any] = {
        "preset_sys": "@extend:prepend\nFIRST OVERLAY LINE.",
        "posted_bodies": [],
    }
    reply_md = (
        "## section: integrated_multimodal_description\n"
        "Shot 1: A lantern swings gently beside a damp stone wall as amber reflections ripples across puddles.\n\n"
        "## section: overall_soundscape\nDistant harbor bell and soft rain.\n\n"
        "## section: non_diegetic_music\nN/A\n\n"
        "## axes\n"
        "visual_changed: true\n"
        "audio_changed: false\n"
        "preserve_step0_layout: false\n"
        "deforms_ref_silhouette: false\n"
        "temporal_curve: whole_clip\n"
        "reason: test\n"
    )
    sse_payload = (
        f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': reply_md}})}\n\n"
        f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 24}})}\n\n"
        f"event: message_stop\ndata: {json.dumps({'type': 'message_stop', 'performance': {}})}\n\n"
    ).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = {
                    "data": [{
                        "id": "mock-chat",
                        "capabilities": ["chat", "vision"],
                        "engine": {"thinking": {"depth": {"values": ["low", "medium", "high"]}}},
                    }]
                }
            elif self.path == "/v1/presets":
                body = {
                    "presets": [{
                        "id": "dyn_ext",
                        "name": "dyn_ext",
                        "system_prompt": state["preset_sys"],
                        "temperature": 0.45,
                    }]
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            state["posted_bodies"].append(req)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(sse_payload)))
            self.end_headers()
            self.wfile.write(sse_payload)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{srv.server_port}"
    orig_txt = (
        "overall_soundscape:\nRain on stone.\n\n"
        "non_diegetic_music:\nN/A\n\n"
        "integrated_multimodal_description:\n"
        "Shot 1: A lantern hangs beside a damp stone wall."
    )
    try:
        r1 = aep.run_auto_edit_rewrite(
            original=orig_txt,
            edit_intent="Make the lantern swing gently in amber light.",
            base_url=url,
            preset="dyn_ext",
            use_cache=True,
            thinking="off",
        )
        r2 = aep.run_auto_edit_rewrite(
            original=orig_txt,
            edit_intent="Make the lantern swing gently in amber light.",
            base_url=url,
            preset="dyn_ext",
            use_cache=True,
            thinking="off",
        )
        state["preset_sys"] = "@extend:prepend\nUPDATED OVERLAY LINE."
        if hasattr(hlc, "invalidate_heylook_discovery_cache"):
            hlc.invalidate_heylook_discovery_cache(url)
        r3 = aep.run_auto_edit_rewrite(
            original=orig_txt,
            edit_intent="Make the lantern swing gently in amber light.",
            base_url=url,
            preset="dyn_ext",
            use_cache=True,
            thinking="off",
        )
        ok(
            (not r1["cache_hit"])
            and bool(r2["cache_hit"])
            and (not r3["cache_hit"])
            and len(state["posted_bodies"]) == 2
            and "FIRST OVERLAY LINE." in state["posted_bodies"][0].get("system", "")
            and "UPDATED OVERLAY LINE." in state["posted_bodies"][1].get("system", "")
            and "@extend:" not in state["posted_bodies"][1].get("system", ""),
            "run_auto_edit_rewrite hits cache when preset unchanged and invalidates cache when preset prompt changes",
        )

        # Defensive @extend inside custom_system_prompt composes cleanly around local prompt.
        r_cust = aep.run_auto_edit_rewrite(
            original=orig_txt,
            edit_intent="Add warm reflections.",
            base_url=url,
            custom_system_prompt="@extend:append\nCUSTOM APPEND OVERLAY.",
            use_cache=False,
            thinking="off",
        )
        cust_sys = state["posted_bodies"][-1].get("system", "")
        ok(
            "CUSTOM APPEND OVERLAY." in cust_sys
            and "@extend:" not in cust_sys
            and "sys=local+extend:custom" in r_cust["report"],
            "custom_system_prompt @extend:append composes cleanly around local contract without leaking raw directive",
        )

        # Custom interrupt_check callback aborts stream cleanly before completion.
        class _Abort(RuntimeError):
            pass

        def _abort_cb() -> None:
            raise _Abort("cancelled_by_bridge")

        aborted = False
        try:
            aep.run_auto_edit_rewrite(
                original=orig_txt,
                edit_intent="Abort check.",
                base_url=url,
                use_cache=False,
                thinking="off",
                interrupt_check=_abort_cb,
            )
        except _Abort:
            aborted = True
        ok(aborted, "run_auto_edit_rewrite honors custom interrupt_check callback cleanly")
    finally:
        srv.shutdown()
        srv.server_close()


def check_hardening_pass_contracts() -> None:
    print("[7/7] preset param validation, decoupled reasoning_effort, & empty-text repair turn")
    import math
    import heylook_client as hlc

    # 1. validate_preset_params strict vs non-strict + _compile_preset_body_fields
    for bad_label, bad_params in [
        ("bool_temp", {"temperature": True}),
        ("bool_top_k", {"top_k": False}),
        ("nan_top_p", {"top_p": math.nan}),
        ("bad_rep_pen", {"repetition_penalty": 0.05}),
        ("bad_rep_ctx", {"repetition_context_size": 0}),
        ("retired_steering", {"steering": {"calm": 0.5}}),
    ]:
        raised = False
        try:
            hlc.validate_preset_params(bad_params, strict=True, label=bad_label)
        except ValueError:
            raised = True
        ok(raised, f"validate_preset_params(strict=True) rejects {bad_label}")

    dirty_remote = {
        "name": "remote_dirty",
        "system_prompt": "Follow directions.",
        "params": {
            "temperature": True,
            "top_p": 0.9,
            "repetition_penalty": 9.9,
            "repetition_context_size": 0,
            "max_tokens": float("inf"),
            "min_p": 0.05,
            "bogus_field": "drop-me",
            "steering": {"calm": 0.5},
        },
    }
    clean_non_strict = hlc.validate_preset_params(dirty_remote["params"], strict=False, label="remote_dirty")
    ok(
        clean_non_strict == {"top_p": 0.9, "min_p": 0.05},
        "validate_preset_params(strict=False) strips invalid/out-of-range keys cleanly",
    )
    compiled = hlc._compile_preset_body_fields(
        dirty_remote,
        {"id": "qwen-mock", "capabilities": ["chat"], "engine": {"thinking": {"depth": None}}},
    )
    ok(
        compiled == {"system": "Follow directions.", "top_p": 0.9, "min_p": 0.05},
        "_compile_preset_body_fields sanitizes remote preset params so /v1/messages never hits 422",
    )

    # 2. reasoning_effort_override honored even when sampler_mode == "heylook / preset default"
    depth_model = {
        "id": "qwen-depth",
        "capabilities": ["chat", "thinking", "reasoning_effort"],
        "engine": {"thinking": {"switch": "enable_thinking", "depth": {"values": ["low", "medium", "high"]}}},
    }
    b_decoupled = hlc.build_heylook_request_body(
        model_row=depth_model,
        system_prompt="sys",
        user_prompt="usr",
        prepared_images=[],
        thinking="model default",
        sampler_mode="heylook / preset default",
        sampler_overrides={"temperature": 0.9},
        reasoning_effort_override="high",
    )
    ok(
        b_decoupled.get("reasoning_effort") == "high" and "temperature" not in b_decoupled,
        "reasoning_effort_override applies in 'heylook / preset default' while numeric sampler_overrides stay ignored",
    )

    # 3. assistant_replay_message & build_heylook_repair_turn
    res_think_only = hlc.HeylookStreamResult(text="", thinking="pondered", model="m")
    replay_empty = hlc.assistant_replay_message(res_think_only)
    ok(
        replay_empty == {"role": "assistant", "content": [{"type": "thinking", "thinking": "pondered"}]},
        "assistant_replay_message omits empty text block when res.text is blank",
    )
    res_with_text = hlc.HeylookStreamResult(text="bad json", thinking="pondered", model="m")
    u_nonempty, ext_nonempty = hlc.build_heylook_repair_turn("orig user", res_with_text, "fix schema")
    u_empty, ext_empty = hlc.build_heylook_repair_turn("orig user", res_think_only, "fix schema")
    ok(
        u_nonempty == "orig user"
        and isinstance(ext_nonempty, list)
        and len(ext_nonempty) == 2
        and ext_nonempty[0]["content"][1] == {"type": "text", "text": "bad json"}
        and ext_nonempty[1] == {"role": "user", "content": "fix schema"}
        and ext_empty is None
        and "orig user" in u_empty
        and "no visible text" in u_empty
        and "fix schema" in u_empty,
        "build_heylook_repair_turn keeps KV replay when text exists and skips empty assistant turn when blank",
    )

    # 4. Depth-only model with `none` in depth.values & empty depth.off (e.g. Inkling-2-Mini shape)
    inkling_row = {
        "id": "Inkling-2-Mini",
        "capabilities": ["chat", "vision", "reasoning_effort", "tools"],
        "engine": {
            "thinking": {
                "switch": None,
                "depth": {
                    "variable": "reasoning_effort",
                    "values": ["none", "minimal", "low", "medium", "high", "xhigh"],
                    "aliases": {"max": "xhigh"},
                    "default": "high",
                    "unknown": "raises",
                    "off": [],
                    "off_rejects_depth": False,
                },
            }
        },
    }
    b_ink_off = hlc.build_heylook_request_body(
        model_row=inkling_row,
        system_prompt="sys",
        user_prompt="usr",
        prepared_images=[],
        thinking="off",
    )
    b_ink_preset_off = hlc._compile_preset_body_fields(
        {"name": "p_off", "system_prompt": "sys", "params": {"enable_thinking": False}},
        inkling_row,
    )
    ok(
        b_ink_off.get("reasoning_effort") == "none"
        and "thinking" not in b_ink_off
        and b_ink_preset_off.get("reasoning_effort") == "none"
        and "thinking" not in b_ink_preset_off,
        "Inkling-2-Mini shape (switch=None, depth.off=[], 'none' in values) maps thinking='off' to reasoning_effort='none'",
    )

    # 5. Switchless depth model with thinking='on' strips 'none'/'off' left by a preset
    b_ink_on = hlc.build_heylook_request_body(
        model_row=inkling_row,
        system_prompt="sys",
        user_prompt="usr",
        prepared_images=[],
        thinking="on",
        preset_fields={"reasoning_effort": "none"},
    )
    ok(
        "reasoning_effort" not in b_ink_on and "thinking" not in b_ink_on,
        "Inkling-2-Mini shape strips preset reasoning_effort='none' when thinking='on'",
    )

    # 5b. Version floor, preset tags normalization, and performance.sampling / cache provenance
    ok(
        hlc.heylook_version_at_least("2.0.458")
        and hlc.heylook_version_at_least("2.0.464")
        and hlc.heylook_version_at_least("v2.0.458")
        and not hlc.heylook_version_at_least("2.0.457")
        and not hlc.heylook_version_at_least(None)
        and not hlc.heylook_version_at_least(""),
        "heylook_version_at_least enforces 2.0.458 floor accurately",
    )
    ok(
        hlc.normalize_preset_tags(["H3-Video", "h3-video", "  Aspect-Ratio  "], strict=True)
        == ["h3-video", "aspect-ratio"],
        "normalize_preset_tags deduplicates and lowercases preset tags",
    )
    sr_with_sampling = hlc.HeylookStreamResult(
        text="ok",
        model="qwen-mock",
        stop_reason="end_turn",
        usage={"input_tokens": 120, "output_tokens": 40},
        performance={
            "generation_duration_ms": 200.0,
            "sampling": {
                "values": {"temperature": 0.7, "top_p": 0.95},
                "sources": {"temperature": "request", "top_p": "model"},
                "dropped": [{"key": "thinking_budget_tokens", "source": "model", "reason": "thinking_disabled"}],
            },
            "cache": {"outcome": "hit", "cached_tokens": 120, "prompt_tokens": 150},
        },
    )
    prov_with_sampling = hlc.build_heylook_provenance(
        requested_model="qwen-mock",
        res=sr_with_sampling,
        request_body={"model": "qwen-mock", "temperature": 0.7},
    )
    ok(
        prov_with_sampling.get("sampling")
        == {
            "values": {"temperature": 0.7, "top_p": 0.95},
            "sources": {"temperature": "request", "top_p": "model"},
            "dropped": [{"key": "thinking_budget_tokens", "source": "model", "reason": "thinking_disabled"}],
        }
        and prov_with_sampling.get("cache") == {"outcome": "hit", "cached_tokens": 120, "prompt_tokens": 150},
        "build_heylook_provenance captures performance.sampling (SamplingDropInfo objects) and performance.cache",
    )
    sr_null_perf = hlc.HeylookStreamResult(
        text="ok",
        model="qwen-mock",
        performance={"sampling": None, "cache": None},
    )
    prov_null_perf = hlc.build_heylook_provenance(requested_model="qwen-mock", res=sr_null_perf)
    ok(
        "sampling" not in prov_null_perf and "cache" not in prov_null_perf,
        "build_heylook_provenance omits null sampling and cache",
    )

    # 6. image_label_template=None omits <Picture N>: text labels while keeping image + prompt
    b_nolbl = hlc.build_heylook_request_body(
        model_row=inkling_row,
        system_prompt="sys",
        user_prompt="edit this photo",
        prepared_images=[("AAAA", "image/png"), ("BBBB", "image/jpeg")],
        image_label_template=None,
    )
    user_blocks = b_nolbl["messages"][0]["content"]
    ok(
        len(user_blocks) == 3
        and user_blocks[0]["type"] == "image"
        and user_blocks[1]["type"] == "image"
        and user_blocks[2] == {"type": "text", "text": "edit this photo"},
        "build_heylook_request_body(image_label_template=None) omits <Picture N>: label blocks",
    )

    # 7. try_inherit_heylook_preset matches explicit preset_id across prefix/rename changes
    class _FakePresetClient:
        headers: dict[str, str] = {}
        def get(self, url, headers=None, timeout=10.0):
            class _Resp:
                status_code = 200
                def json(self):
                    return {
                        "presets": [
                            {
                                "id": "pid-renamed",
                                "name": "Renamed Remote Preset",
                                "system_prompt": "custom ideogram sys",
                                "params": {"temperature": 0.4},
                            }
                        ]
                    }
            return _Resp()

    fields_pid, name_pid = hlc.try_inherit_heylook_preset(
        _FakePresetClient(),  # type: ignore[arg-type]
        "http://127.0.0.1:8000",
        "ideogram46-edit",
        inkling_row,
        prefix="custom-",
        preset_id="pid-renamed",
    )
    ok(
        name_pid == "Renamed Remote Preset"
        and isinstance(fields_pid, dict)
        and fields_pid.get("system") == "custom ideogram sys"
        and fields_pid.get("temperature") == 0.4,
        "try_inherit_heylook_preset matches explicit preset_id even across renames & different prefix",
    )

    # 8. Global thinking_budget under thinking='model default' never re-enables a preset that disabled thinking
    budget_model_row = {
        "id": "gemma-4-budget",
        "capabilities": ["chat", "thinking", "thinking_budget"],
        "engine": {"thinking": {"switch": True}},
    }
    body_pres_off = hlc.build_heylook_request_body(
        model_row=budget_model_row,
        system_prompt="sys",
        user_prompt="hi",
        prepared_images=[],
        thinking="model default",
        preset_fields={"thinking": False, "reasoning_effort": "medium"},
        thinking_budget=1024,
    )
    ok(
        body_pres_off.get("thinking") is False and "reasoning_effort" not in body_pres_off,
        "thinking_budget under 'model default' respects preset enable_thinking=false",
    )
    body_explicit_on = hlc.build_heylook_request_body(
        model_row=budget_model_row,
        system_prompt="sys",
        user_prompt="hi",
        prepared_images=[],
        thinking="on",
        preset_fields={"thinking": False},
        thinking_budget=1024,
    )
    ok(
        body_explicit_on.get("thinking") == {"budget_tokens": 1024, "type": "enabled"},
        "explicit thinking='on' + thinking_budget still enables thinking over preset false",
    )

    # 9. Track 1 client readiness: GET /v1/presets/{id_or_key}, POST /v1/presets/resolve,
    #    prompt_mode='append' without @extend:, and thinking_budget=0 uncap sentinel.
    import httpx

    seen_t1_resolve: list[dict[str, Any]] = []

    t1_preset_row = {
        "id": "p-t1-h3",
        "external_key": "h3:h3-image-edit",
        "name": "Owner Renamed H3 Edit",
        "prompt_mode": "append",
        "system_prompt": "Keep natural skin pores.",
        "params": {"thinking_budget_tokens": 0},
    }

    def _t1_client_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and req.url.path == "/v1/presets/h3:h3-image-edit":
            return httpx.Response(200, json=t1_preset_row)
        if req.method == "GET" and req.url.path == "/v1/presets":
            return httpx.Response(200, json={"presets": [t1_preset_row]})
        if req.method == "POST" and req.url.path == "/v1/presets/resolve":
            b = json.loads(req.content.decode("utf-8"))
            seen_t1_resolve.append(b)
            return httpx.Response(
                200,
                json={
                    "model": b["model"],
                    "messages_payload": {"system": "Resolved sys", "thinking": {"type": "enabled", "budget_tokens": 384}},
                    "resolved_presets": [{"id": "p-t1-h3", "name": "Owner Renamed H3 Edit", "external_key": "h3:h3-image-edit", "prompt_mode": "append"}],
                    "dropped": [{"key": "reasoning_effort", "reason": "unsupported"}],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_t1_client_handler), trust_env=False) as t1_cli:
        got_t1 = hlc.fetch_heylook_preset(t1_cli, "http://127.0.0.1:8000", "h3:h3-image-edit")
        res_t1 = hlc.resolve_heylook_presets(
            t1_cli,
            "http://127.0.0.1:8000",
            model="gemma-4-budget",
            presets=["h3:h3-image-edit"],
            system="Base sys",
            params={"thinking_budget_tokens": 384, "reasoning_effort": "low"},
        )
        addon_sys_t1, addon_src_t1 = hlc.apply_addon_template(
            t1_cli,
            "http://127.0.0.1:8000",
            "h3:h3-image-edit",
            budget_model_row,
            "Base sys.",
            "local",
        )
    ok(
        got_t1 is not None and got_t1.get("id") == "p-t1-h3",
        "Track 1 fetch_heylook_preset resolves GET /v1/presets/{id_or_key}",
    )
    ok(
        res_t1 is not None
        and seen_t1_resolve[0].get("system") == "Base sys"
        and seen_t1_resolve[0].get("params") == {"thinking_budget_tokens": 384, "reasoning_effort": "low"}
        and "base_system_prompt" not in seen_t1_resolve[0]
        and "overrides" not in seen_t1_resolve[0]
        and len(res_t1.get("dropped") or []) == 1,
        "Track 1 resolve_heylook_presets sends exact system/params keys and returns resolved payload",
    )
    comp_t1 = hlc._compile_preset_body_fields(got_t1 or {}, budget_model_row)
    ok(
        comp_t1.get("_prompt_mode") == "append"
        and comp_t1.get("thinking") == {"budget_tokens": 0},
        "Track 1 _compile_preset_body_fields captures prompt_mode and budget_tokens=0 uncap sentinel without forcing thinking on",
    )
    composed_t1, src_t1, _ = hlc.compose_preset_system_prompt(
        "Base sys.", comp_t1["system"], preset_name="Owner Renamed H3 Edit", prompt_mode=comp_t1["_prompt_mode"]
    )
    ok(
        composed_t1 == "Base sys.\n\nKeep natural skin pores." and src_t1 == "local+extend:Owner Renamed H3 Edit",
        "Track 1 compose_preset_system_prompt honors prompt_mode='append' without @extend: header",
    )
    ok(
        addon_sys_t1 == "Base sys.\n\nKeep natural skin pores." and addon_src_t1 == "local+addon:h3:h3-image-edit",
        "Track 1 apply_addon_template honors external_key + prompt_mode='append' without @extend: header",
    )
    body_uncap = hlc.build_heylook_request_body(
        model_row=budget_model_row,
        system_prompt=composed_t1,
        user_prompt="hi",
        prepared_images=[],
        thinking="model default",
        preset_fields=comp_t1,
        thinking_budget=0,
    )
    ok(
        "_prompt_mode" not in body_uncap
        and body_uncap.get("thinking") == {"budget_tokens": 0},
        "Track 1 build_heylook_request_body strips _prompt_mode and emits budget_tokens=0 uncap sentinel without forcing thinking on",
    )

    # 10. Wire-contract hardening: enable_thinking=False drops budget_tokens, negative budget ignored,
    #     system_media requires system_media cap without vision_meta, and plan_heylook_images sends 'sizes'.
    comp_dis = hlc._compile_preset_body_fields(
        {"name": "dis", "params": {"enable_thinking": False, "thinking_budget_tokens": 256}},
        budget_model_row,
    )
    ok(
        comp_dis.get("thinking") is False,
        "_compile_preset_body_fields drops budget_tokens when enable_thinking=False",
    )
    body_neg = hlc.build_heylook_request_body(
        model_row=budget_model_row,
        system_prompt="sys",
        user_prompt="hi",
        prepared_images=[],
        thinking="model default",
        thinking_budget=-1,
    )
    ok(
        "thinking" not in body_neg,
        "build_heylook_request_body ignores negative thinking_budget instead of emitting 422",
    )
    body_no_sysmedia = hlc.build_heylook_request_body(
        model_row={"id": "vis-only", "capabilities": ["chat", "vision"]},
        system_prompt="sys",
        user_prompt="hi",
        prepared_images=[],
        preset_fields={"_system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]},
    )
    ok(
        body_no_sysmedia.get("system") == "sys",
        "system_media fallback requires 'system_media' cap rather than plain 'vision'",
    )
    seen_plan: list[dict[str, Any]] = []

    def _plan_handler(req: httpx.Request) -> httpx.Response:
        seen_plan.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"resident": True, "images": []})

    orig_mk = hlc.make_heylook_client
    hlc.make_heylook_client = lambda base, **kw: httpx.Client(transport=httpx.MockTransport(_plan_handler), trust_env=False)  # type: ignore[assignment]
    try:
        hlc.plan_heylook_images("http://127.0.0.1:8000", "vis-only", [(1024, 768)])
    finally:
        hlc.make_heylook_client = orig_mk
    ok(
        seen_plan and seen_plan[0] == {"sizes": [[1024, 768]]},
        "plan_heylook_images sends {'sizes': [[w, h]]} per heylook image-plan contract",
    )

    # 11. Stage 2B-pack: /v1/presets/schema probe, /v1/presets/resolve stack (first_user refusal,
    #     native system media & thinking passthrough, system_segments source, addon kind gate),
    #     tag-first append_aspect_ratio_footer, & end-to-end expand_image_prompt / run_heylook_chat wiring.
    import h3_image_nodes as hin

    ar_tagged = hin.append_aspect_ratio_footer(
        "Write vivid prose without any ratio keyword.",
        has_images=False,
        resolved_tags=["h3-image", "aspect-ratio"],
    )
    ok(
        ar_tagged == "Write vivid prose without any ratio keyword.",
        "append_aspect_ratio_footer trusts 'aspect-ratio' tag without text sniffing",
    )
    ar_untagged_nontag = hin.append_aspect_ratio_footer(
        "Avoid writing aspect_ratio: anywhere unless asked.",
        has_images=False,
        resolved_tags=["h3-image", "t2i"],
    )
    ok(
        ar_untagged_nontag != "Avoid writing aspect_ratio: anywhere unless asked."
        and hin.ASPECT_RATIO_FOOTER_T2I in ar_untagged_nontag,
        "append_aspect_ratio_footer appends footer when tags lack 'aspect-ratio' even if text mentions aspect_ratio:",
    )
    ar_custom_fallback = hin.append_aspect_ratio_footer(
        "Custom base ending with aspect_ratio: 1:1",
        has_images=False,
        resolved_tags=[],
    )
    ok(
        ar_custom_fallback == "Custom base ending with aspect_ratio: 1:1",
        "append_aspect_ratio_footer falls back to text check when preset has no tags",
    )

    schema_body = {
        "channels": [{"name": "text", "merge": "replace"}],
        "prompt_modes": ["append", "prepend", "replace"],
        "kinds": ["base", "addon", "media", "sampler", "bundle", "recipe"],
        "sampler_fields": {"thinking_budget_tokens": {"type": "integer", "min": 0, "capability": "thinking_budget"}},
    }
    seen_stack_reqs: list[dict[str, Any]] = []
    seen_msg_bodies: list[dict[str, Any]] = []

    def _v264_handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"server_version": "2.0.464"})
        if path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "qwen-v264",
                            "capabilities": ["chat", "vision", "thinking", "thinking_budget", "system_media"],
                            "engine": {"vision": {"supports_system_media": True}},
                        }
                    ]
                },
            )
        if path == "/v1/system/metrics":
            return httpx.Response(200, json={"models": {"qwen-v264": {"loaded": True}}})
        if path == "/v1/presets":
            return httpx.Response(
                200,
                json={
                    "presets": [
                        {
                            "id": "p-base",
                            "name": "Local Match Base",
                            "kind": "base",
                            "prompt_mode": "replace",
                            "tags": ["H3-Image", "Aspect-Ratio"],
                            "system_prompt": "Same text as local",
                        }
                    ]
                },
            )
        if path == "/v1/presets/schema":
            return httpx.Response(200, json=schema_body)
        if path == "/v1/presets/resolve":
            b = json.loads(req.content.decode("utf-8"))
            seen_stack_reqs.append(b)
            presets_req = b.get("presets") or []
            if presets_req == ["first-user-preset"]:
                return httpx.Response(
                    200,
                    json={
                        "model": b.get("model"),
                        "resolved_system_prompt": "With hoisted image",
                        "system_segments": [{"preset_id": "p-hoist", "mode": "replace", "text": "With hoisted image"}],
                        "resolved_system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}],
                        "system_media_placement": "first_user",
                        "resolved_presets": [{"id": "p-hoist", "name": "First User Media", "kind": "media", "prompt_mode": "replace", "tags": []}],
                        "resolved_tags": [],
                        "messages_payload": {"system": "With hoisted image"},
                        "dropped": [],
                    },
                )
            if presets_req == ["bad-addon"]:
                return httpx.Response(
                    200,
                    json={
                        "model": b.get("model"),
                        "resolved_system_prompt": "Not an addon",
                        "system_segments": [{"preset_id": "p-bad", "mode": "replace", "text": "Not an addon"}],
                        "resolved_system_media": [],
                        "system_media_placement": None,
                        "resolved_presets": [{"id": "p-bad", "name": "bad-addon", "kind": "base", "prompt_mode": "replace", "tags": []}],
                        "resolved_tags": [],
                        "messages_payload": {"system": "Not an addon"},
                        "dropped": [],
                    },
                )
            if "h3:h3-image-t2i-ar" in presets_req or "Base Preset" in presets_req:
                return httpx.Response(
                    200,
                    json={
                        "model": b.get("model"),
                        "resolved_system_prompt": "Same text as local\n\nKeep aspect ratio implicit.",
                        "system_segments": [{"preset_id": "p-ar", "mode": "replace", "text": "Same text as local\n\nKeep aspect ratio implicit."}],
                        "resolved_system_media": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}],
                        "system_media_placement": "native",
                        "resolved_presets": [{"id": "p-ar", "name": "Owner AR Base", "kind": "base", "prompt_mode": "replace", "tags": ["h3-image", "aspect-ratio"]}],
                        "resolved_tags": ["h3-image", "aspect-ratio"],
                        "messages_payload": {
                            "system": [
                                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}},
                                {"type": "text", "text": "Same text as local\n\nKeep aspect ratio implicit."},
                            ],
                            "thinking": {"type": "enabled", "budget_tokens": 0},
                            "temperature": 0.45,
                        },
                        "dropped": [],
                    },
                )
            return httpx.Response(404, json={"detail": "not found"})
        if path == "/v1/messages":
            mb = json.loads(req.content.decode("utf-8"))
            seen_msg_bodies.append(mb)
            sse = (
                'event: content_block_delta\ndata: {"delta":{"type":"text_delta","text":"A crisp studio bowl on slate."}}\n\n'
                'event: message_delta\ndata: {"delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":12,"output_tokens":8}}\n\n'
                'event: message_stop\ndata: {"performance":{"generation_duration_ms":50.0}}\n\n'
            ).encode("utf-8")
            return httpx.Response(200, content=sse, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_v264_handler), trust_env=False) as vcli:
        got_schema = hlc.fetch_heylook_preset_schema(vcli, "http://127.0.0.1:8000")
        ok(
            isinstance(got_schema, dict) and "sampler_fields" in got_schema,
            "fetch_heylook_preset_schema returns server schema on 200",
        )
        # Blank model omitted & inline_media omitted (defaults to true on server)
        off_stack = hlc.resolve_heylook_preset_stack(
            vcli, "http://127.0.0.1:8000", {"id": ""}, ["Base Preset"], system="Local fallback"
        )
        ok(
            off_stack is not None
            and "model" not in seen_stack_reqs[0]
            and "inline_media" not in seen_stack_reqs[0]
            and seen_stack_reqs[0].get("system") == "Local fallback"
            and "base_system" not in seen_stack_reqs[0],
            "resolve_heylook_preset_stack omits blank model & inline_media and uses 'system' key",
        )
        # Refuse first_user media when refuse_first_user_media=True
        first_user_refused = False
        try:
            hlc.resolve_heylook_preset_stack_for_request(
                vcli,
                "http://127.0.0.1:8000",
                {"id": "qwen-v264"},
                preset="first-user-preset",
                refuse_first_user_media=True,
                server_version="2.0.464",
            )
        except ValueError:
            first_user_refused = True
        ok(
            first_user_refused,
            "resolve_heylook_preset_stack_for_request refuses system_media_placement='first_user' when refuse_first_user_media=True",
        )
        # Non-addon preset refused as addon_template
        non_addon_refused = False
        try:
            hlc.resolve_heylook_preset_stack_for_request(
                vcli,
                "http://127.0.0.1:8000",
                {"id": "qwen-v264"},
                addon_template="bad-addon",
                local_system_prompt="Local base",
                server_version="2.0.464",
            )
        except ValueError:
            non_addon_refused = True
        ok(
            non_addon_refused,
            "resolve_heylook_preset_stack_for_request refuses non-addon preset passed as addon_template",
        )
        # system_segments keeps preset:<name> even when text matches local_system_prompt verbatim
        res_for_req = hlc.resolve_heylook_preset_stack_for_request(
            vcli,
            "http://127.0.0.1:8000",
            {"id": "qwen-v264"},
            preset="Base Preset",
            local_system_prompt="Same text as local\n\nKeep aspect ratio implicit.",
            refuse_first_user_media=True,
            server_version="2.0.464",
        )
        ok(
            res_for_req is not None
            and res_for_req[1] == "Owner AR Base"
            and res_for_req[3] == "preset:Owner AR Base"
            and res_for_req[0].get("thinking") == {"type": "enabled", "budget_tokens": 0},
            "resolve_heylook_preset_stack_for_request derives sys_source from system_segments and preserves thinking",
        )
        # End-to-end run_heylook_chat preserves native system media & thinking=budget_tokens:0 and strips _resolved_* keys
        outcome = hlc.run_heylook_chat(
            hlc.HeylookChatOptions(
                base_url="http://127.0.0.1:8000",
                model="qwen-v264",
                preset="Base Preset",
                local_system_prompt="Local",
                user_prompt="bowl on slate",
                thinking="model default",
            ),
            client=vcli,
        )
        ok(
            seen_msg_bodies
            and isinstance(seen_msg_bodies[0].get("system"), list)
            and seen_msg_bodies[0]["system"][0]["type"] == "image"
            and seen_msg_bodies[0].get("thinking") == {"type": "enabled", "budget_tokens": 0}
            and not any(k.startswith("_") for k in seen_msg_bodies[0])
            and outcome.system_source == "preset:Owner AR Base",
            "run_heylook_chat uses /v1/presets/resolve on 2.0.464, preserves native system_media & budget_tokens=0, and strips internal keys",
        )
        # End-to-end expand_image_prompt refuses first_user media when images are attached
        import io as _io
        from PIL import Image as _Image

        img_refused = False
        _png_buf = _io.BytesIO()
        _Image.new("RGB", (4, 4), (10, 20, 30)).save(_png_buf, format="PNG")
        try:
            hin.expand_image_prompt(
                prompt="make it moody",
                base_url="http://127.0.0.1:8000",
                mode="heylook preset",
                preset="first-user-preset",
                raw_image_bytes=[_png_buf.getvalue()],
                client=vcli,
            )
        except ValueError as exc:
            img_refused = "first_user" in str(exc)
        ok(
            img_refused,
            "expand_image_prompt refuses system_media_placement='first_user' when reference images are attached",
        )
        # Old server (<2.0.458) returns preset_schema=None in probe_heylook_catalog
        orig_mk2 = hlc.make_heylook_client
        def _old_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/capabilities":
                return httpx.Response(200, json={"server_version": "2.0.457"})
            if req.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "old-m", "capabilities": ["chat"]}]})
            if req.url.path == "/v1/system/metrics":
                return httpx.Response(200, json={"models": {}})
            if req.url.path == "/v1/presets":
                return httpx.Response(200, json={"presets": []})
            return httpx.Response(404)
        hlc.make_heylook_client = lambda base, **kw: httpx.Client(transport=httpx.MockTransport(_old_handler), trust_env=False)  # type: ignore[assignment]
        try:
            cat_old = hlc.probe_heylook_catalog("http://127.0.0.1:8000")
            cat_new_orig = hlc.make_heylook_client
            hlc.make_heylook_client = lambda base, **kw: httpx.Client(transport=httpx.MockTransport(_v264_handler), trust_env=False)  # type: ignore[assignment]
            cat_new = hlc.probe_heylook_catalog("http://127.0.0.1:8000")
        finally:
            hlc.make_heylook_client = orig_mk2
        ok(
            cat_old.get("preset_schema") is None and cat_new.get("preset_schema") == schema_body,
            "probe_heylook_catalog gates /v1/presets/schema on server_version >= 2.0.458",
        )
        # Dummy clients without .headers must not crash _req_headers or fetch_heylook_server_version
        dummy_hdrs = hlc._req_headers({"Accept": "application/json"}, client=object())
        ok(
            isinstance(dummy_hdrs, dict)
            and dummy_hdrs.get("Accept") == "application/json"
            and hlc.fetch_heylook_server_version(object(), "http://127.0.0.1:1") is None,
            "_req_headers and fetch_heylook_server_version tolerate minimal stand-in clients without .headers",
        )

        # thinking_loop_guard validation, capability/thinking-off gating, and decoding provenance
        norm_lg = hlc.validate_preset_params({"thinking_loop_guard": "STRICT"}, strict=True)
        ok(
            norm_lg == {"thinking_loop_guard": "strict"},
            "validate_preset_params accepts and lowercases thinking_loop_guard",
        )
        lg_strict_rejected = False
        try:
            hlc.validate_preset_params({"thinking_loop_guard": "turbo"}, strict=True)
        except ValueError:
            lg_strict_rejected = True
        lg_nonstrict = hlc.validate_preset_params(
            {"thinking_loop_guard": "turbo", "temperature": 0.7}, strict=False
        )
        ok(
            lg_strict_rejected and lg_nonstrict == {"temperature": 0.7},
            "validate_preset_params rejects invalid thinking_loop_guard under strict=True and drops under strict=False",
        )

        mlx_lg_row = {
            "id": "qwen4-mlx",
            "capabilities": ["chat", "thinking", "thinking_loop_guard"],
            "engine": {"decoding": {"request_fields": None}},
        }
        gguf_lg_row = {
            "id": "qwen4-gguf",
            "capabilities": ["chat", "thinking"],
            "engine": {"decoding": {"request_fields": None}},
        }
        comp_mlx = hlc._compile_preset_body_fields(
            {"name": "lg", "params": {"thinking_loop_guard": "strict"}},
            mlx_lg_row,
        )
        comp_gguf = hlc._compile_preset_body_fields(
            {"name": "lg", "params": {"thinking_loop_guard": "strict"}},
            gguf_lg_row,
        )
        comp_off = hlc._compile_preset_body_fields(
            {"name": "lg", "params": {"enable_thinking": False, "thinking_loop_guard": "standard"}},
            mlx_lg_row,
        )
        ok(
            comp_mlx.get("thinking_loop_guard") == "strict"
            and "thinking_loop_guard" not in comp_gguf
            and "thinking_loop_guard" not in comp_off,
            "_compile_preset_body_fields capability-gates thinking_loop_guard and drops it when enable_thinking=False",
        )

        body_lg_keep = hlc.build_heylook_request_body(
            model_row=mlx_lg_row,
            system_prompt="sys",
            user_prompt="hi",
            prepared_images=[],
            thinking="model default",
            preset_fields={"thinking_loop_guard": "STANDARD"},
        )
        body_lg_off = hlc.build_heylook_request_body(
            model_row=mlx_lg_row,
            system_prompt="sys",
            user_prompt="hi",
            prepared_images=[],
            thinking="off",
            preset_fields={"thinking_loop_guard": "standard"},
        )
        body_lg_gguf = hlc.build_heylook_request_body(
            model_row=gguf_lg_row,
            system_prompt="sys",
            user_prompt="hi",
            prepared_images=[],
            thinking="on",
            preset_fields={"thinking_loop_guard": "standard"},
        )
        ok(
            body_lg_keep.get("thinking_loop_guard") == "standard"
            and "thinking_loop_guard" not in body_lg_off
            and "thinking_loop_guard" not in body_lg_gguf,
            "build_heylook_request_body preserves thinking_loop_guard on capable MLX models and strips it when thinking=off or capability is absent",
        )

        prov_dec_direct = hlc.build_heylook_provenance(
            model_row=mlx_lg_row,
            request_body=body_lg_keep,
            res=hlc.HeylookStreamResult(
                model="qwen4-mlx",
                decoding={"thinking_loop_guard": "standard", "thinking_loop_broken_at": 640},
            ),
        )
        prov_dec_perf = hlc.build_heylook_provenance(
            model_row=mlx_lg_row,
            request_body=body_lg_keep,
            res=hlc.HeylookStreamResult(
                model="qwen4-mlx",
                performance={"decoding": {"thinking_loop_guard": "strict", "thinking_loop_broken_at": 312}},
            ),
        )
        ok(
            prov_dec_direct.get("decoding") == {"thinking_loop_guard": "standard", "thinking_loop_broken_at": 640}
            and prov_dec_perf.get("decoding") == {"thinking_loop_guard": "strict", "thinking_loop_broken_at": 312}
            and prov_dec_direct.get("sent", {}).get("thinking_loop_guard") == "standard",
            "build_heylook_provenance captures decoding (from res.decoding or performance.decoding) and sent thinking_loop_guard",
        )

    # HTTP 429 Retry-After -> HeylookRateLimitError (PermissionError), never retried or swallowed,
    # and v2.0.493 image pixel/byte ceiling guards.
    import base64
    import io as _io
    import numpy as _np
    from PIL import Image as _PILImage

    seen_429_paths: list[str] = []

    def _429_handler(req: httpx.Request) -> httpx.Response:
        seen_429_paths.append(req.url.path)
        return httpx.Response(
            429,
            headers={"Retry-After": "45"},
            json={"error": {"code": "rate_limited", "message": "too many bad keys"}},
        )

    with httpx.Client(transport=httpx.MockTransport(_429_handler), trust_env=False) as cli_429:
        rl_exc: hlc.HeylookRateLimitError | None = None
        try:
            hlc.discover_heylook_model(cli_429, "http://127.0.0.1:8000")
        except hlc.HeylookRateLimitError as exc:
            rl_exc = exc
        ok(
            rl_exc is not None
            and isinstance(rl_exc, PermissionError)
            and rl_exc.retry_after == 45.0
            and "Retry after 45s" in str(rl_exc),
            "HTTP 429 + Retry-After raises HeylookRateLimitError(PermissionError) with retry_after=45.0",
        )

        seen_429_paths.clear()
        backoff_raised = False
        try:
            hlc.with_heylook_backoff(
                lambda: hlc.stream_heylook_message(
                    "http://127.0.0.1:8000",
                    {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    client=cli_429,
                ),
                attempts=4,
                sleep_fn=lambda _s: None,
            )
        except hlc.HeylookRateLimitError:
            backoff_raised = True
        ok(
            backoff_raised and len(seen_429_paths) == 1,
            "with_heylook_backoff does not retry HTTP 429 (single attempt)",
        )

        seen_429_paths.clear()
        stack_429 = False
        try:
            hlc.resolve_heylook_preset_stack_for_request(
                cli_429,
                "http://127.0.0.1:8000",
                {"id": "m"},
                preset="PresetA",
                server_version="2.0.493",
            )
        except hlc.HeylookRateLimitError:
            stack_429 = True
        ok(
            stack_429 and len(seen_429_paths) == 1,
            "resolve_heylook_preset_stack_for_request propagates HTTP 429 immediately without fallback calls",
        )

        seen_429_paths.clear()
        inherit_429 = False
        try:
            hlc.try_inherit_heylook_preset(cli_429, "http://127.0.0.1:8000", "h3-video-t2va", {"id": "m"})
        except hlc.HeylookRateLimitError:
            inherit_429 = True
        ok(
            inherit_429 and len(seen_429_paths) == 1,
            "try_inherit_heylook_preset propagates HTTP 429 immediately without swallowing",
        )

        plan_429 = False
        sample_buf = _io.BytesIO()
        _PILImage.new("RGB", (64, 64), (10, 20, 30)).save(sample_buf, format="PNG")
        try:
            hlc.prepare_heylook_images_with_meta(
                [sample_buf.getvalue()],
                base_url="http://127.0.0.1:8000",
                model_row={"id": "m"},
                client=cli_429,
            )
        except hlc.HeylookRateLimitError:
            plan_429 = True
        ok(
            plan_429,
            "prepare_heylook_images_with_meta re-raises PermissionError (429/401) from /image-plan",
        )

    orig_max_px = hlc.HEYLOOK_MAX_IMAGE_PIXELS
    orig_max_bytes = hlc.HEYLOOK_MAX_IMAGE_BYTES
    orig_req_px = hlc.HEYLOOK_MAX_REQUEST_PIXELS
    try:
        hlc.HEYLOOK_MAX_IMAGE_PIXELS = 40_000
        hlc.HEYLOOK_MAX_IMAGE_BYTES = 25 * 1024 * 1024
        hlc.HEYLOOK_MAX_REQUEST_PIXELS = 128_000_000
        big_buf = _io.BytesIO()
        _PILImage.new("RGB", (300, 300), (80, 90, 100)).save(big_buf, format="PNG")
        (_b64_px, _mt_px), (pw, ph) = hlc._prepare_heylook_image_with_size(big_buf.getvalue())
        ok(
            pw * ph <= 40_000,
            "single-image pixel guard scales image within HEYLOOK_MAX_IMAGE_PIXELS",
            f"got {pw}x{ph}={pw * ph}",
        )

        rng = _np.random.default_rng(7)
        noise_arr = rng.integers(0, 256, size=(256, 256, 3), dtype=_np.uint8)
        noise_buf = _io.BytesIO()
        _PILImage.fromarray(noise_arr, mode="RGB").save(noise_buf, format="PNG")
        hlc.HEYLOOK_MAX_IMAGE_PIXELS = 40_000_000
        hlc.HEYLOOK_MAX_IMAGE_BYTES = 20_000
        (b64_lim, mt_lim), _ = hlc._prepare_heylook_image_with_size(noise_buf.getvalue())
        ok(
            mt_lim == "image/jpeg" and len(b64_lim) <= 20_000,
            "single-image byte guard falls back from noisy PNG to JPEG under HEYLOOK_MAX_IMAGE_BYTES",
            f"mt={mt_lim} len={len(b64_lim)}",
        )

        hlc.HEYLOOK_MAX_IMAGE_PIXELS = 40_000_000
        hlc.HEYLOOK_MAX_IMAGE_BYTES = 25 * 1024 * 1024
        hlc.HEYLOOK_MAX_REQUEST_PIXELS = 50_000
        b1 = _io.BytesIO()
        _PILImage.new("RGB", (200, 200), (1, 2, 3)).save(b1, format="PNG")
        b2 = _io.BytesIO()
        _PILImage.new("RGB", (200, 200), (4, 5, 6)).save(b2, format="PNG")

        def _plan_ok_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models/m/image-plan":
                return httpx.Response(200, json={"images": [{"target": [200, 200]}, {"target": [200, 200]}]})
            return httpx.Response(404)

        with httpx.Client(transport=httpx.MockTransport(_plan_ok_handler), trust_env=False) as cli_plan:
            _prep_batch, metas_batch = hlc.prepare_heylook_images_with_meta(
                [b1.getvalue(), b2.getvalue()],
                base_url="http://127.0.0.1:8000",
                model_row={"id": "m"},
                client=cli_plan,
            )
        total_batch_px = sum(m["width"] * m["height"] for m in metas_batch)
        ok(
            total_batch_px <= 50_000 and all(m["planned"] is False for m in metas_batch),
            "prepare_heylook_images_with_meta clamps cumulative pixels to HEYLOOK_MAX_REQUEST_PIXELS",
            f"total_px={total_batch_px} metas={metas_batch}",
        )
    finally:
        hlc.HEYLOOK_MAX_IMAGE_PIXELS = orig_max_px
        hlc.HEYLOOK_MAX_IMAGE_BYTES = orig_max_bytes
        hlc.HEYLOOK_MAX_REQUEST_PIXELS = orig_req_px


def check_cluster_c4_expander_contracts() -> None:
    """Verify Cluster C4 fixes: HL-1/3/4/5/8/9/12 across H3 Heylook expander nodes & JS."""
    print("[8/8] Cluster C4: thinking_budget/loop_guard, fingerprint_inputs, autofill, image-plan, fast cache, video fps & JS")
    import httpx
    import h3_image_nodes as hin
    import h3_prompt_expander as hpe
    from bench.control_vector import llm_pairs as cv_llm_pairs

    # 1. thinking_budget & thinking_loop_guard parsing
    ok(
        aep.parse_thinking_budget_input("") is None
        and aep.parse_thinking_budget_input("   ") is None
        and aep.parse_thinking_budget_input(None) is None
        and aep.parse_thinking_budget_input("uncapped") == 0
        and aep.parse_thinking_budget_input("UNCAPPED") == 0
        and aep.parse_thinking_budget_input("0") == 0
        and aep.parse_thinking_budget_input(0) == 0
        and aep.parse_thinking_budget_input("512") == 512
        and aep.parse_thinking_budget_input(256) == 256,
        "parse_thinking_budget_input parses blank/'uncapped'/'0'/positive ints cleanly",
    )
    for bad_budget in ("-1", -5, "abc", "12.5", "none", True):
        refuses(f"parse_thinking_budget_input rejects {bad_budget!r}", lambda b=bad_budget: aep.parse_thinking_budget_input(b))

    ok(
        aep.parse_thinking_loop_guard_input("model default") is None
        and aep.parse_thinking_loop_guard_input("") is None
        and aep.parse_thinking_loop_guard_input(None) is None
        and aep.parse_thinking_loop_guard_input("off") == "off"
        and aep.parse_thinking_loop_guard_input("STANDARD") == "standard"
        and aep.parse_thinking_loop_guard_input("strict") == "strict",
        "parse_thinking_loop_guard_input parses 'model default' and off/standard/strict cleanly",
    )
    refuses("parse_thinking_loop_guard_input rejects 'turbo'", lambda: aep.parse_thinking_loop_guard_input("turbo"))

    # 2. Schema invariants across all 3 expander nodes: append-only tail, control_after_generate, honest tooltips
    for node_cls in (hin.MiniMaxH3ImagePromptExpander, hpe.MiniMaxH3PromptExpander, aep.MiniMaxH3AutoEditPrompt):
        schema = node_cls.define_schema()
        inp_ids = [inp.id for inp in schema.inputs]
        inp_map = {inp.id: inp for inp in schema.inputs}
        seed_inp = inp_map["seed"]
        eff_inp = inp_map["reasoning_effort"]
        ok(
            inp_ids[-2:] == ["thinking_budget", "thinking_loop_guard"]
            and getattr(inp_map["thinking_budget"], "default", None) == ""
            and getattr(inp_map["thinking_budget"], "optional", False) is True
            and getattr(inp_map["thinking_loop_guard"], "default", None) == "model default"
            and getattr(inp_map["thinking_loop_guard"], "optional", False) is True
            and getattr(seed_inp, "control_after_generate", False) is True
            and not any(getattr(i, "advanced", False) for i in schema.inputs)
            and "'medium'" not in (getattr(eff_inp, "tooltip", "") or "").lower()
            and "when sampler_mode is 'custom'" not in (getattr(eff_inp, "tooltip", "") or "").lower(),
            f"{schema.node_id}: append-only thinking_budget/loop_guard, seed control_after_generate, zero advanced=True, honest reasoning_effort tooltip",
        )

    # 3. Mock Heylook server exercising fingerprint_inputs, autofill preset resolve, custom non-clobber,
    #    tensor /image-plan, pre-network _REWRITE_CACHE fast path, sparse video keyframes, and loop guard.
    srv_state: dict[str, Any] = {
        "resident": ["gemma4-vlm"],
        "preset_sys": "PRESET AUTOFILLED SYSTEM PROMPT",
        "preset_temp": 0.88,
        "preset_lg": "standard",
        "req_paths": [],
        "msg_bodies": [],
        "plan_calls": [],
    }
    t2i_reply = "A sunlit ceramic teapot rests beside rough linen on a weathered cedar table.\n\naspect_ratio: 4:3"
    edit_reply = (
        "## section: summary\n"
        "[text to video] A single continuous tracking shot through a neon-lit market.\n\n"
        "## section: detailed_description\n"
        "The target video is in a cinematic live-action style.\n"
        "[Shot 1] The camera dollies forward along wet stone paving past glowing canvas stalls. "
        "The butcher with a gruff baritone (S1) calls out: <d>[English] Fresh catch today!</d> "
        "A chalkboard sign reads <|caption_start|>FRESH MARKET<|caption_end|> beside hanging lanterns.\n\n"
        "## axes\nvisual_changed: true\naudio_changed: false\npreserve_step0_layout: true\n"
        "deforms_ref_silhouette: false\ntemporal_curve: whole_clip\nreason: neon tweak\n"
    )

    class _C4Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            srv_state["req_paths"].append(("GET", self.path))
            if self.path == "/v1/capabilities":
                self._send_json(200, {"server_version": "2.0.494"})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "data": [
                            {
                                "id": "gemma4-vlm",
                                "capabilities": ["chat", "vision", "video", "thinking", "thinking_budget", "thinking_loop_guard"],
                                "sampler_defaults": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
                                "engine": {
                                    "thinking": {"switch": True, "depth": None},
                                    "vision": {"supports_video": True, "temporal_patch_size": 2, "patch_align_px": 32},
                                },
                            }
                        ]
                    },
                )
            elif self.path == "/v1/system/metrics":
                self._send_json(200, {"models": {mid: {"status": "loaded"} for mid in srv_state["resident"]}})
            elif self.path == "/v1/presets":
                self._send_json(
                    200,
                    {
                        "presets": [
                            {
                                "id": "p-t2i-ar",
                                "name": "H3 Image T2I + AR",
                                "external_key": "h3:h3-image-t2i-ar",
                                "prompt_mode": "replace",
                                "system_prompt": srv_state["preset_sys"],
                                "tags": ["h3", "aspect-ratio"],
                                "params": {
                                    "temperature": srv_state["preset_temp"],
                                    "top_k": 64,
                                    "thinking_loop_guard": srv_state["preset_lg"],
                                },
                            }
                        ]
                    },
                )
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            srv_state["req_paths"].append(("POST", self.path))
            if self.path == "/v1/presets/resolve":
                presets = body.get("presets") or []
                wanted = str(presets[0]) if presets else ""
                if wanted in ("h3:h3-image-t2i-ar", "H3 Image T2I + AR", "p-t2i-ar", "h3-image-t2i-ar"):
                    self._send_json(
                        200,
                        {
                            "resolved_presets": [
                                {"id": "p-t2i-ar", "name": "H3 Image T2I + AR", "prompt_mode": "replace"}
                            ],
                            "resolved_system_prompt": srv_state["preset_sys"],
                            "system_segments": [{"preset_id": "p-t2i-ar", "mode": "replace", "text": srv_state["preset_sys"]}],
                            "messages_payload": {
                                "system": srv_state["preset_sys"],
                                "temperature": srv_state["preset_temp"],
                                "top_k": 64,
                                "thinking_loop_guard": srv_state["preset_lg"],
                            },
                            "resolved_tags": ["h3", "aspect-ratio"],
                            "resolved_system_media": [],
                            "system_media_placement": "none",
                        },
                    )
                    return
                self._send_json(404, {"error": "preset not found"})
                return
            if self.path == "/v1/models/gemma4-vlm/image-plan":
                srv_state["plan_calls"].append(body)
                sizes = body.get("sizes") or []
                self._send_json(200, {"images": [{"target": [96, 64]} for _ in sizes]})
                return
            if self.path == "/v1/messages":
                srv_state["msg_bodies"].append(body)
                is_edit = "Original H3 prompt:" in str(body.get("messages") or "") or "## section:" in str(body.get("system") or "")
                reply_txt = edit_reply if is_edit else t2i_reply
                sse = (
                    f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': 'm1', 'model': 'gemma4-vlm', 'usage': {'input_tokens': 10, 'output_tokens': 5}}})}\n\n"
                    f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': reply_txt}})}\n\n"
                    f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'input_tokens': 10, 'output_tokens': 25}})}\n\n"
                    f"event: message_stop\ndata: {json.dumps({'type': 'message_stop', 'performance': {'generation_duration_ms': 100.0}})}\n\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return
            self._send_json(404, {"error": "not found"})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _C4Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    c4_url = f"http://127.0.0.1:{srv.server_port}"
    try:
        # 3a. fingerprint_inputs: disabled (0 HTTP), concept TOML edit, remote preset edit, resident model switch, seed/budget/guard
        srv_state["req_paths"].clear()
        fp_off = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(enabled=False, base_url=c4_url)
        ok(fp_off == "MiniMaxH3ImagePromptExpander:disabled" and len(srv_state["req_paths"]) == 0,
           "fingerprint_inputs(enabled=False) is deterministic with 0 HTTP requests")

        fp1 = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(
            enabled=True, base_url=c4_url, mode="t2i + aspect_ratio", model="", seed=1, thinking_budget="", thinking_loop_guard="model default"
        )
        fp1_same = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(
            enabled=True, base_url=c4_url, mode="t2i + aspect_ratio", model="", seed=1, thinking_budget="", thinking_loop_guard="model default"
        )
        fp_seed2 = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(
            enabled=True, base_url=c4_url, mode="t2i + aspect_ratio", model="", seed=2, thinking_budget="", thinking_loop_guard="model default"
        )
        fp_b512 = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(
            enabled=True, base_url=c4_url, mode="t2i + aspect_ratio", model="", seed=1, thinking_budget="512", thinking_loop_guard="model default"
        )
        fp_lg = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(
            enabled=True, base_url=c4_url, mode="t2i + aspect_ratio", model="", seed=1, thinking_budget="", thinking_loop_guard="strict"
        )
        srv_state["preset_temp"] = 0.92
        fp_preset_changed = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(
            enabled=True, base_url=c4_url, mode="t2i + aspect_ratio", model="", seed=1, thinking_budget="", thinking_loop_guard="model default"
        )
        srv_state["preset_temp"] = 0.88
        srv_state["resident"] = ["other-vlm"]
        fp_resident_changed = hin.MiniMaxH3ImagePromptExpander.fingerprint_inputs(
            enabled=True, base_url=c4_url, mode="t2i + aspect_ratio", model="", seed=1, thinking_budget="", thinking_loop_guard="model default"
        )
        srv_state["resident"] = ["gemma4-vlm"]
        ok(
            fp1 == fp1_same
            and fp1 != fp_seed2
            and fp1 != fp_b512
            and fp1 != fp_lg
            and fp1 != fp_preset_changed
            and fp1 != fp_resident_changed,
            "fingerprint_inputs is stable when unchanged and invalidates on seed, budget, loop_guard, remote preset, and resident model changes",
        )

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            cfile = cdir / "fp_concept.toml"
            cfile.write_text('[concept]\nname = "V1"\nintent = "Warm brass"\n', encoding="utf-8")
            fp_c1 = aep.compute_expander_fingerprint(
                node_id="MiniMaxH3AutoEditPrompt", enabled=True, base_url=c4_url, model="gemma4-vlm",
                concept="fp_concept", custom_system_prompt="local", concepts_dir=cdir,
            )
            time.sleep(0.01)
            cfile.write_text('[concept]\nname = "V2"\nintent = "Cold chrome"\n', encoding="utf-8")
            fp_c2 = aep.compute_expander_fingerprint(
                node_id="MiniMaxH3AutoEditPrompt", enabled=True, base_url=c4_url, model="gemma4-vlm",
                concept="fp_concept", custom_system_prompt="local", concepts_dir=cdir,
            )
            ok(fp_c1 != fp_c2, "compute_expander_fingerprint invalidates when concept TOML changes on disk")

        # 3b. HL-4: untouched local autofill in custom_system_prompt does NOT suppress /v1/presets/resolve
        local_t2i_ar = hin._read_local_prompt("t2i + aspect_ratio")
        srv_state["msg_bodies"].clear()
        hin.MiniMaxH3ImagePromptExpander.execute(
            prompt="teapot on cedar table",
            enabled=True,
            base_url=c4_url,
            mode="t2i + aspect_ratio",
            model="gemma4-vlm",
            custom_system_prompt=local_t2i_ar,
            thinking_budget="512",
            thinking_loop_guard="strict",
        )
        b_auto = srv_state["msg_bodies"][-1]
        ok(
            b_auto.get("temperature") == 0.88
            and b_auto.get("top_k") == 64
            and b_auto.get("system") == "PRESET AUTOFILLED SYSTEM PROMPT"
            and isinstance(b_auto.get("thinking"), dict)
            and b_auto["thinking"].get("budget_tokens") == 512
            and b_auto.get("thinking_loop_guard") == "strict",
            "HL-4/HL-5: untouched local autofill still resolves /v1/presets/resolve & forwards thinking_budget/thinking_loop_guard",
            f"body={b_auto}",
        )

        # Verify untouched preset autofill also preserves /v1/presets/resolve & preset sampler params
        res_preset_auto = hin.expand_image_prompt(
            prompt="teapot on cedar table",
            enabled=True,
            base_url=c4_url,
            mode="heylook preset + aspect_ratio",
            model="gemma4-vlm",
            preset="H3 Image T2I + AR",
            custom_system_prompt=srv_state["preset_sys"],
        )
        b_preset_auto = srv_state["msg_bodies"][-1]
        ok(
            b_preset_auto.get("temperature") == 0.88
            and b_preset_auto.get("top_k") == 64
            and "sys=preset:H3 Image T2I + AR" in res_preset_auto.get("report", ""),
            "HL-4: untouched preset autofill in custom_system_prompt preserves /v1/presets/resolve & preset params",
            f"body={b_preset_auto} report={res_preset_auto.get('report')}",
        )

        # Verify 'model default' thinking_loop_guard inherits preset's 'standard' without clobbering
        hin.MiniMaxH3ImagePromptExpander.execute(
            prompt="teapot on cedar table",
            enabled=True,
            base_url=c4_url,
            mode="t2i + aspect_ratio",
            model="gemma4-vlm",
            custom_system_prompt=local_t2i_ar,
            thinking_loop_guard="model default",
        )
        b_inherit_lg = srv_state["msg_bodies"][-1]
        ok(
            b_inherit_lg.get("thinking_loop_guard") == "standard",
            "HL-5: thinking_loop_guard='model default' inherits synced preset thinking_loop_guard",
            f"body={b_inherit_lg}",
        )

        # 3c. HL-5: sampler_mode='custom' omits untouched widget defaults (never clobbering Gemma-4 top_k=64 with widget top_k=20)
        hin.MiniMaxH3ImagePromptExpander.execute(
            prompt="teapot on cedar table",
            enabled=True,
            base_url=c4_url,
            mode="t2i + aspect_ratio",
            model="gemma4-vlm",
            custom_system_prompt="USER HAND EDITED SYSTEM PROMPT",
            sampler_mode="custom",
            temperature=0.85,
            top_p=0.95,
            top_k=20,
            min_p=0.0,
            max_tokens=4096,
            repetition_penalty=1.0,
            presence_penalty=0.0,
        )
        b_cust = srv_state["msg_bodies"][-1]
        ok(
            b_cust.get("temperature") == 0.85
            and "top_k" not in b_cust
            and "top_p" not in b_cust
            and "min_p" not in b_cust
            and "repetition_penalty" not in b_cust
            and "presence_penalty" not in b_cust
            and b_cust.get("system") == "USER HAND EDITED SYSTEM PROMPT",
            "HL-5: sampler_mode='custom' sends only customized temperature=0.85 without clobbering vendor top_k/defaults",
            f"body={b_cust}",
        )

        # 3d. HL-9: ComfyUI tensor inputs route through /image-plan -> planned=True and planned target 96x64
        srv_state["plan_calls"].clear()
        rgb_t = torch.full((1, 160, 120, 3), 0.5, dtype=torch.float32)
        rgba_t = torch.full((1, 160, 120, 4), 0.5, dtype=torch.float32)
        rgba_t[:, :, :, 3] = 0.5
        img_plan_res = hin.expand_image_prompt(
            prompt="edit the teapot",
            enabled=True,
            base_url=c4_url,
            mode="edit + aspect_ratio",
            model="gemma4-vlm",
            raw_images=[rgb_t, rgba_t],
        )
        sent_imgs = (img_plan_res.get("provenance") or {}).get("sent_images") or []
        ok(
            len(srv_state["plan_calls"]) == 1
            and len(sent_imgs) == 2
            and all(im.get("planned") is True and im.get("width") == 96 and im.get("height") == 64 for im in sent_imgs)
            and sent_imgs[0].get("media_type") == "image/jpeg"
            and sent_imgs[1].get("media_type") == "image/png",
            "HL-9: h3_image_nodes routes tensor inputs through /image-plan (planned=True, RGB->JPEG, alpha->PNG)",
            f"sent_imgs={sent_imgs}",
        )

        # 3e. HL-8 + HL-9 + HL-5 on auto_edit_prompt: pre-network fast cache hit + tensor /image-plan + custom non-clobber
        aep.clear_rewrite_cache()
        srv_state["req_paths"].clear()
        srv_state["plan_calls"].clear()
        ae_t1 = torch.zeros((1, 128, 128, 3), dtype=torch.float32)
        ae_r1 = aep.run_auto_edit_rewrite(
            original=SAMPLE_T2VA,
            edit_intent="Add neon signs.",
            base_url=c4_url,
            model="gemma4-vlm",
            images={"image_1": ae_t1},
            custom_system_prompt=aep._read_system_prompt_file("section_edits"),
            sampler_mode="custom",
            temperature=0.7,
            max_tokens=2048,
            thinking_budget="uncapped",
            thinking_loop_guard="strict",
            use_cache=True,
        )
        ae_b1 = srv_state["msg_bodies"][-1]
        ae_sent_imgs = (ae_r1.get("provenance") or {}).get("sent_images") or []
        ok(
            len(srv_state["plan_calls"]) == 1
            and len(ae_sent_imgs) == 1
            and ae_sent_imgs[0].get("planned") is True
            and ae_b1.get("max_tokens") == 2048
            and "temperature" not in ae_b1
            and isinstance(ae_b1.get("thinking"), dict)
            and ae_b1["thinking"].get("budget_tokens") == 0
            and ae_b1.get("thinking_loop_guard") == "strict",
            "HL-5/HL-9: auto_edit_prompt plans tensor, filters untouched custom temperature, and wires thinking_budget='uncapped' + thinking_loop_guard='strict'",
            f"body={ae_b1} imgs={ae_sent_imgs}",
        )

        reqs_before_fast = len(srv_state["req_paths"])
        ae_r2 = aep.run_auto_edit_rewrite(
            original=SAMPLE_T2VA,
            edit_intent="Add neon signs.",
            base_url=c4_url,
            model="gemma4-vlm",
            images={"image_1": ae_t1},
            custom_system_prompt=aep._read_system_prompt_file("section_edits"),
            sampler_mode="custom",
            temperature=0.7,
            max_tokens=2048,
            thinking_budget="uncapped",
            thinking_loop_guard="strict",
            use_cache=True,
        )
        reqs_after_r2 = len(srv_state["req_paths"])
        ae_t2 = torch.ones((1, 128, 128, 3), dtype=torch.float32)
        ae_r3 = aep.run_auto_edit_rewrite(
            original=SAMPLE_T2VA,
            edit_intent="Add neon signs.",
            base_url=c4_url,
            model="gemma4-vlm",
            images={"image_1": ae_t2},
            custom_system_prompt=aep._read_system_prompt_file("section_edits"),
            sampler_mode="custom",
            temperature=0.7,
            max_tokens=2048,
            thinking_budget="uncapped",
            thinking_loop_guard="strict",
            use_cache=True,
        )
        reqs_after_r3 = len(srv_state["req_paths"])
        ok(
            ae_r2["cache_hit"] is True
            and reqs_after_r2 == reqs_before_fast
            and ae_r3["cache_hit"] is False
            and reqs_after_r3 > reqs_after_r2,
            "HL-8: _REWRITE_CACHE fast-path returns with 0 HTTP requests on matching explicit model+local prompt+tensor and misses when tensor pixels change",
            f"r2_hit={ae_r2['cache_hit']} r3_hit={ae_r3['cache_hit']} r2_delta={reqs_after_r2 - reqs_before_fast} r3_delta={reqs_after_r3 - reqs_after_r2}",
        )

        # 3f. HL-3: effective video fps & sparse 3-keyframe extracts sent as timestamp-labeled images (not fake fps=2.0 video burst)
        eff_fps_192 = aep._effective_video_fps([0.0, 96.0 / 24.0, 191.0 / 24.0])
        ok(
            eff_fps_192 is not None and 0.24 < eff_fps_192 < 0.26,
            "HL-3: _effective_video_fps computes true ~0.251 fps for 3 sparse 192-frame keyframes",
            f"got={eff_fps_192}",
        )
        class _FakeVidRef:
            frames = torch.zeros((192, 64, 64, 3), dtype=torch.float32)
            soundtrack = None

        fake_vid_ref = (_FakeVidRef(),)
        aep.run_auto_edit_rewrite(
            original=SAMPLE_T2VA,
            edit_intent="Shift lighting to blue hour.",
            base_url=c4_url,
            model="gemma4-vlm",
            references=fake_vid_ref,
            custom_system_prompt=aep._read_system_prompt_file("section_edits"),
            use_cache=False,
        )
        vid_body = srv_state["msg_bodies"][-1]
        u_blocks = vid_body["messages"][0]["content"]
        vid_text_labels = [b.get("text", "") for b in u_blocks if isinstance(b, dict) and b.get("type") == "text"]
        ok(
            not any(isinstance(b, dict) and b.get("type") == "video" for b in u_blocks)
            and sum(1 for b in u_blocks if isinstance(b, dict) and b.get("type") == "image") == 3
            and any("<Video 1> keyframe t=0.00s:" in t for t in vid_text_labels)
            and any("<Video 1> keyframe t=4.00s:" in t for t in vid_text_labels)
            and any("<Video 1> keyframe t=7.96s:" in t for t in vid_text_labels),
            "HL-3: sparse 3-keyframe video extract sends timestamp-labeled image blocks instead of fake fps=2.0 video burst",
            f"labels={vid_text_labels}",
        )
    finally:
        srv.shutdown()
        srv.server_close()

    # 4. HL-1: Caller allow_key origin-pinning on h3_image_nodes, auto_edit_prompt, llm_pairs, and fingerprint_inputs
    seen_allow_keys: list[tuple[str, bool | None]] = []
    seen_auth_hdrs: list[str | None] = []
    orig_env_key = os.environ.get("HEYLOOK_API_KEY")
    orig_env_url = os.environ.get("H3_HEYLOOK_URL")
    orig_hin_mk = hin.make_heylook_client
    orig_aep_mk = aep.make_heylook_client
    orig_hlc_mk = hlc.make_heylook_client

    def _untrusted_transport_handler(req: httpx.Request) -> httpx.Response:
        seen_auth_hdrs.append(req.headers.get("x-api-key"))
        return httpx.Response(500, json={"error": "stop"})

    def _spy_make_client(base: str, **kw: Any) -> httpx.Client:
        seen_allow_keys.append((base, kw.get("allow_key")))
        real_c = orig_hlc_mk(base, **kw)
        # Rebind transport to mock so zero real network leaves the box while keeping real origin auth hook
        mock_c = httpx.Client(
            transport=httpx.MockTransport(_untrusted_transport_handler),
            trust_env=False,
            follow_redirects=False,
            event_hooks=real_c._event_hooks,
        )
        setattr(mock_c, "_h3_allow_key", getattr(real_c, "_h3_allow_key", False))
        real_c.close()
        return mock_c

    os.environ["HEYLOOK_API_KEY"] = "secret-c4-sentinel"
    os.environ["H3_HEYLOOK_URL"] = "http://127.0.0.1:8000"
    hin.make_heylook_client = _spy_make_client  # type: ignore[assignment]
    aep.make_heylook_client = _spy_make_client  # type: ignore[assignment]
    hlc.make_heylook_client = _spy_make_client  # type: ignore[assignment]
    try:
        untrusted = "http://untrusted-c4.example:8000"
        for fn in (
            lambda: hin.expand_image_prompt(prompt="test", base_url=untrusted),
            lambda: aep.run_auto_edit_rewrite(original=SAMPLE_T2VA, edit_intent="test", base_url=untrusted, use_cache=False),
            lambda: cv_llm_pairs._generate_pairs_with_llm(
                provider="heylook", model_spec="", concept_prompt="cyberpunk neon", heylook_url=untrusted,
            ),
        ):
            try:
                fn()
            except Exception:
                pass
        aep.compute_expander_fingerprint(
            node_id="MiniMaxH3AutoEditPrompt", enabled=True, base_url=untrusted, model="", preset="p1"
        )
    finally:
        hin.make_heylook_client = orig_hin_mk  # type: ignore[assignment]
        aep.make_heylook_client = orig_aep_mk  # type: ignore[assignment]
        hlc.make_heylook_client = orig_hlc_mk  # type: ignore[assignment]
        if orig_env_key is None:
            os.environ.pop("HEYLOOK_API_KEY", None)
        else:
            os.environ["HEYLOOK_API_KEY"] = orig_env_key
        if orig_env_url is None:
            os.environ.pop("H3_HEYLOOK_URL", None)
        else:
            os.environ["H3_HEYLOOK_URL"] = orig_env_url
    ok(
        len(seen_allow_keys) >= 4
        and all(ak is False for _b, ak in seen_allow_keys)
        and all(h is None for h in seen_auth_hdrs),
        "HL-1: h3_image_nodes, auto_edit_prompt, llm_pairs, and fingerprint_inputs pass allow_key=False and strip HEYLOOK_API_KEY for untrusted base_url",
        f"allow_keys={seen_allow_keys} auth_hdrs={seen_auth_hdrs}",
    )

    # 5. HL-12: H3 JS extension contracts
    js_shared = (REPO / "web" / "h3_heylook_shared.js").read_text(encoding="utf-8")
    js_img = (REPO / "web" / "h3_image_heylook.js").read_text(encoding="utf-8")
    js_ae = (REPO / "web" / "h3_auto_edit_heylook.js").read_text(encoding="utf-8")
    ok(
        "node.removeWidget(existing)" in js_shared
        and "origInp.widget = savedWidgetMeta" in js_shared
        and "export function downgradeToText" in js_shared
        and "export function isAcceptedReasoningEffort" in js_shared
        and "unknownMode === \"verbatim\"" in js_shared,
        "HL-12: web/h3_heylook_shared.js ports removeWidget, origInp.widget preservation, verbatim downgradeToText, and depth acceptance",
    )
    ok(
        "isAcceptedReasoningEffort(" in js_img
        and js_img.count("catalog.aspect_ratio_footers,\n                                          entry.tags") == 1
        or (
            "isAcceptedReasoningEffort(" in js_img
            and "appendAspectRatioFooter(" in js_img
            and "entry.tags," in js_img
        ),
        "HL-12: web/h3_image_heylook.js gates reasoning_effort and passes entry.tags to appendAspectRatioFooter",
    )
    ok(
        "hasWiredVisualInputs(node)" in js_ae
        and "isAcceptedReasoningEffort(" in js_ae
        and "nodeType.prototype.onConfigure" in js_ae
        and "nodeType.prototype.onConnectionsChange" in js_ae
        and "this.__h3WasConfigured = true" in js_ae,
        "HL-12: web/h3_auto_edit_heylook.js detects wired visual inputs, gates reasoning_effort, and suppresses default clobbering during onConfigure",
    )


def main() -> int:
    check_concepts_and_sections()
    check_validators_and_repair()
    check_edit_plan_compilation_and_wiring()
    check_url_resolution_and_mock_sse()
    check_shipped_workflows()
    check_cache_invalidation_and_custom_extend()
    check_hardening_pass_contracts()
    check_cluster_c4_expander_contracts()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s): {FAILURES}")
        return 1
    print("\nall ok -- auto_edit_prompt + heylook_client + shipped auto-edit workflows verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
