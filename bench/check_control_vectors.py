#!/usr/bin/env python3
"""Check the pure math, span masks, pair-file refusals, and vector I/O of H3 control vectors.

Claims, i.e. what breaks if a case is deleted:
- C1 (`check_tokenizer_constants`): `h3_spans.py`'s special token IDs (`VISION_START`,
  `VISION_END`, `IMAGE_PAD`, `<d>`, `</d>`) or the lone-space trailing token of
  `<Picture 1>: `, `<Video 1>: `, and `<Audio 1>: ` could drift from
  `comfy/text_encoders/minimax.py` and Qwen3-VL's tokenizer without failing.
- C2 (`check_spans_partition_and_refusals`): `h3_spans.spans` could leave a token
  uncovered or double-covered, misclassify `<Picture k>:`, `<Video k>:`, or
  `<Audio k>:` in prompt prose (`subject_definitions`, `retention_analysis`,
  `detailed_description`) as a prefix `label`, miss `(S1,S2)` or `(S1, S2)` speaker
  tags, or fail to refuse malformed `<d>...</d>` / `tags` inputs.
- C3 (`check_pair_file_loader_and_refusals`): `control_vectors.load_pairs` could
  accept a pair or hold that changes a second span alongside the quality clause,
  changes whitespace outside the clause, crosses a section or `[Shot N]` header,
  deletes a clause with an empty span on one side, contains an excluded shot,
  ignores an unknown/misspelled TOML key, refuses a short `frame = "bare"` phrase
  that happens to appear inside an excluded shot, or accepts zero/NaN/Inf weights.
- C4 (`check_math_and_synthetic_statistics`): `mean_difference`, `flip_null`,
  `random_null`, `hold_basis`, `project_out`, `mean_pairwise_cosine`,
  `per_pair_cosine`, and `split_half_cosine` could accumulate in float32, leak the
  planted direction into `flip_null` when `n` is odd or weights are unequal,
  return a non-isotropic `random_null`, include the diagonal in `mean_pairwise_cosine`
  or `per_pair_cosine`, overlap halves in `split_half_cosine`, accept near-colinear
  hold groups, or leave residual projection along a held-out direction.
- C5 (`check_vector_io_family_and_compatibility`): `save_vector`/`load_vector`
  could drop or accept malformed metadata or non-float32/non-orthonormal tensors,
  `detect_family` could fail or silently pass a model without `cached_patcher_init`
  or H3 text-path tensors, or `check_vector_compatibility` could allow a cross-family
  or mismatched-checkpoint/LoRA vector or refuse a prefix difference.
- C6 (`check_apply_post_refiner_invariants`): `apply_post_refiner` could alter
  `context` at strength 0, mutate `tags == 0` vision rows under a non-zero
  strength or custom mask, accept non-finite inputs, or change sequence length `L`.
- C7 (`check_runtime_nodes_arm_and_cli`): `control_vector_nodes.py` could fail to
  register `MiniMaxH3MakeControlVector` or `MiniMaxH3ApplyControlVectors`, fail to
  fall back or refuse cleanly on models without `cached_patcher_init`, fail to
  accumulate stacked `MiniMaxH3ApplyControlVectors` wrappers in `float64` while
  keeping `tag == 0` vision rows bitwise unchanged, fail to wire node `"115"` in
  `workflows/build_workflows.py::build_control_vector_arm`, or fail `bench/control_vectors.py inspect`.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parent.parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != (REPO / "bench").resolve()]
sys.path.insert(0, str(REPO / "bench"))
sys.path.insert(0, str(REPO))

from _lib import bootstrap  # noqa: E402

bootstrap(cpu=True)

import control_vectors as cv  # noqa: E402
import h3_pair_compiler as pair_comp  # noqa: E402
import h3_spans  # noqa: E402
import j_lens  # noqa: E402
from comfy.text_encoders.minimax import (  # noqa: E402
    MiniMaxH3Tokenizer,
    VISION_END,
    VISION_START,
    token_tags_from_embeds_info,
)


def _expect_refusal(fn, must_contain: str, label: str) -> list[str]:
    try:
        fn()
    except ValueError as exc:
        msg = str(exc)
        if must_contain.lower() not in msg.lower():
            return [
                f"{label}: refused with ValueError({msg!r}), expected substring {must_contain!r}"
            ]
        return []
    except Exception as exc:
        return [
            f"{label}: raised unexpected {type(exc).__name__}({exc!r}) instead of ValueError"
        ]
    return [f"{label}: expected ValueError containing {must_contain!r}, but call succeeded"]


def check_tokenizer_constants() -> tuple[list[str], MiniMaxH3Tokenizer]:
    errs: list[str] = []
    tok = MiniMaxH3Tokenizer()
    try:
        observed = h3_spans.verify_tokenizer_constants(tok)
        if observed.get("<d>") != 151669 or observed.get("</d>") != 151670:
            errs.append(f"unexpected dialogue token IDs: {observed}")
    except Exception as exc:
        errs.append(f"verify_tokenizer_constants failed: {exc}")

    # Refusal when a mock tokenizer does not end a label with a lone space token
    hf_real = tok.qwen3vl_32b.tokenizer

    class _BadLabelTok:
        def encode(self, s: str, add_special_tokens: bool = False):
            return hf_real.encode(s, add_special_tokens=add_special_tokens)

        def decode(self, ids):
            out = hf_real.decode(ids)
            return "_no_space" if out == " " else out

    errs += _expect_refusal(
        lambda: h3_spans.verify_tokenizer_constants(_BadLabelTok()),
        "did not end in a lone space token",
        "verify_tokenizer_constants refusal when label does not end in lone space",
    )
    return errs, tok


def check_spans_partition_and_refusals(tok: MiniMaxH3Tokenizer) -> list[str]:
    errs: list[str] = []
    hf_tok = tok.qwen3vl_32b.tokenizer
    decode = lambda ids: hf_tok.decode(list(ids))

    ref_items = [
        {"type": "image", "data": torch.zeros((1, 64, 64, 3))},
        {"type": "audio", "data": None},
        {
            "type": "video",
            "data": torch.zeros((4, 64, 64, 3)),
            "timestamps": [0.0, 0.5, 1.0, 1.5],
        },
        {"type": "audio", "data": None},
    ]
    # Includes `<Picture 1>:`, `<Video 1>:`, `<Audio 1>:`, and `<2.5 seconds>` inside prose
    # (`subject_definitions`, `retention_analysis`, `detailed_description`) to verify that
    # only reference-prefix tokens are classed as `label` / `timestamp`.
    prompt = (
        "subject_definitions:\n"
        "<Subject 1> is the baker from <Picture 1>: a woman in a white linen apron.\n"
        "<Subject 2> is the table from <Video 1>: a scarred oak workbench.\n"
        "summary:\n"
        "[reference generation] <Subject 1> kneads dough at <Subject 2> and speaks.\n"
        "retention_analysis:\n"
        "<Subject 1> (appears in [Shot 1]): fully_preserved - apron retained.\n"
        "<Audio 1>: reference - room tone retained.\n"
        "detailed_description:\n"
        "[Shot 1] <Subject 1> (S1), standing at the bench from <Video 1>: oak top dusted with flour, "
        "at <2.5 seconds> in <Picture 1>: <d>[English] Almost ready.</d> "
        "Then (S1,S2) and (S1, S2) laugh together.\n"
        "overall_soundscape:\n"
        "Quiet room tone.\n"
        "non_diegetic_music:\n"
        "N/A"
    )
    entries = tok.tokenize_with_weights(prompt, minimax_ref_items=ref_items)["qwen3vl_32b"][0]

    # Derive `tags` via core's `token_tags_from_embeds_info`, expanding each vision embed to 3 patches.
    embeds_info: list[dict] = []
    expanded_pos = 0
    for item, _w in entries:
        if isinstance(item, dict):
            embeds_info.append({"type": "image", "index": expanded_pos, "size": 3})
            expanded_pos += 3
        else:
            expanded_pos += 1
    tag_tensor = token_tags_from_embeds_info(expanded_pos, embeds_info)
    tags = tag_tensor.tolist()

    token_ids = h3_spans.expand_token_ids(entries, tags)
    masks = h3_spans.spans(token_ids, tags, decode)

    cover = sum(m.to(torch.int64) for m in masks.values())
    if not bool(torch.all(cover == 1)):
        errs.append("spans masks are not mutually exclusive and exhaustive")

    if not torch.equal(masks["vision"], tag_tensor == 0):
        errs.append("vision mask does not match tags == 0")

    def _decoded(cat: str) -> str:
        idxs = masks[cat].nonzero(as_tuple=False).flatten().tolist()
        return "".join(decode([token_ids[k]]) for k in idxs)

    expected_labels = "<Picture 1>: <Audio 1>: <Video 1>: <Audio 2>: "
    if _decoded("label") != expected_labels:
        errs.append(f"label span decoded to {_decoded('label')!r}, expected {expected_labels!r}")
    if _decoded("timestamp") != "<0.2 seconds><1.2 seconds>":
        errs.append(f"timestamp span decoded to {_decoded('timestamp')!r}")
    if _decoded("dialogue") != "<d>[English] Almost ready.</d>":
        errs.append(f"dialogue span decoded to {_decoded('dialogue')!r}")
    speaker_txt = _decoded("speaker")
    if "(S1)" not in speaker_txt or "(S1,S2)" not in speaker_txt or "(S1, S2)" not in speaker_txt:
        errs.append(f"speaker span missed (S1), (S1,S2), or (S1, S2): {speaker_txt!r}")
    scene_txt = _decoded("scene")
    for prose_fragment in (
        "from <Picture 1>: a woman",
        "from <Video 1>: a scarred",
        "<Audio 1>: reference",
        "from <Video 1>: oak top",
        "at <2.5 seconds> in <Picture 1>: ",
    ):
        if prose_fragment not in scene_txt:
            errs.append(f"prose mention {prose_fragment!r} was not kept in scene mask")

    # Apply and pooling mask helpers.
    am = h3_spans.apply_mask(masks)
    if not torch.equal(am, ~masks["vision"]):
        errs.append("default apply_mask does not equal ~vision")
    im_non_vis = h3_spans.inference_mask(masks, "non_vision")
    if not torch.equal(im_non_vis, ~masks["vision"]):
        errs.append("inference_mask('non_vision') does not equal ~vision")
    im_all = h3_spans.inference_mask(masks, "all_rows")
    if not bool(im_all.all()):
        errs.append("inference_mask('all_rows') is not all True")
    im_look = h3_spans.inference_mask(masks, "look_only")
    im_scene = h3_spans.inference_mask(masks, "scene_only")
    im_desc_main = h3_spans.inference_mask(masks, "description_only")
    im_sound_main = h3_spans.inference_mask(masks, "soundscape_only")
    if not torch.equal(im_scene, im_look | im_desc_main):
        errs.append("inference_mask('scene_only') on sectioned prompt does not equal look_only | description_only")
    if bool((im_look & im_desc_main).any()) or bool((im_look & im_sound_main).any()) or bool((im_desc_main & im_sound_main).any()):
        errs.append("look_only, description_only, and soundscape_only are not pairwise disjoint on sectioned prompt")
    if not bool((im_scene <= (masks["scene"] & (~masks["vision"]))).all()):
        errs.append("inference_mask('scene_only') leaked outside masks['scene'] & ~vision")
    if int(im_scene.sum().item()) >= int(masks["scene"].sum().item()):
        errs.append("inference_mask('scene_only') did not mask out non-steerable sections/headers/tags on sectioned prompt")
    im_scene_decoded = "".join(
        decode([token_ids[k]]) for k in im_scene.nonzero(as_tuple=False).flatten().tolist()
    )
    im_sound_decoded = "".join(
        decode([token_ids[k]]) for k in im_sound_main.nonzero(as_tuple=False).flatten().tolist()
    )
    for forbidden_sub in (
        "subject_definitions",
        "summary",
        "retention_analysis",
        "non_diegetic_music",
        "detailed_description",
        "overall_soundscape",
        "[reference generation]",
        "fully_preserved",
        "apron retained",
        "Quiet room tone",
        "room tone retained",
        "N/A",
        "[Shot 1]",
        "<Subject 1>",
        "<Picture 1>",
        "<Video 1>",
        "<Audio 1>",
    ):
        if forbidden_sub in im_scene_decoded:
            errs.append(f"inference_mask('scene_only') leaked structural/retention/audio substring {forbidden_sub!r}: {im_scene_decoded!r}")
    for expected_sub in ("white linen apron", "scarred oak workbench", "kneads dough", "standing at the bench"):
        if expected_sub not in im_scene_decoded:
            errs.append(f"inference_mask('scene_only') omitted steerable visual prose {expected_sub!r}: {im_scene_decoded!r}")
    if "Quiet room tone" not in im_sound_decoded:
        errs.append(f"inference_mask('soundscape_only') omitted audio prose 'Quiet room tone': {im_sound_decoded!r}")
    if "N/A" in im_sound_decoded or "<Audio 1>" in im_sound_decoded or "room tone retained" in im_sound_decoded:
        errs.append(f"inference_mask('soundscape_only') leaked 'N/A', '<Audio 1>', or retention_analysis prose: {im_sound_decoded!r}")
    im_ret_explicit = h3_spans.inference_mask(masks, "retention_analysis")
    im_ret_decoded = "".join(decode([token_ids[k]]) for k in im_ret_explicit.nonzero(as_tuple=False).flatten().tolist())
    if "apron retained" not in im_ret_decoded or "room tone retained" not in im_ret_decoded:
        errs.append(f"inference_mask('retention_analysis') omitted explicit retention prose: {im_ret_decoded!r}")
    if bool((im_scene & masks["dialogue"]).any()):
        errs.append("inference_mask('scene_only') did not mask out <d>...</d> dialogue rows")
    im_after_dlg = h3_spans.inference_mask(masks, "after_dialogue")
    dlg_idx_list = masks["dialogue"].nonzero(as_tuple=False).flatten().tolist()
    if not dlg_idx_list:
        errs.append("expected dialogue rows in masks for after_dialogue test")
    else:
        last_dlg_idx = dlg_idx_list[-1]
        if (
            bool(im_after_dlg[: last_dlg_idx + 1].any())
            or not torch.equal(im_after_dlg[last_dlg_idx + 1 :], masks["scene"][last_dlg_idx + 1 :])
            or not torch.equal(im_after_dlg, (~masks["vision"]) & masks["scene"] & (torch.arange(len(token_ids)) > last_dlg_idx))
        ):
            errs.append("inference_mask('after_dialogue') did not mask rows up through the final </d> token")
    # Also test inference_mask('after_dialogue') when a scene row appears BEFORE dialogue as well as AFTER dialogue
    synth_masks = {
        "vision": torch.tensor([True, False, False, False, False]),
        "scene": torch.tensor([False, True, False, False, True]),
        "dialogue": torch.tensor([False, False, True, True, False]),
    }
    im_synth_after = h3_spans.inference_mask(synth_masks, "after_dialogue")
    if not torch.equal(im_synth_after, torch.tensor([False, False, False, False, True])):
        errs.append(f"inference_mask('after_dialogue') did not mask pre-dialogue scene row: {im_synth_after}")
    errs += _expect_refusal(
        lambda: h3_spans.inference_mask(masks, "bogus_mask_mode"),
        "unknown inference mask mode",
        "inference_mask unknown mode refusal",
    )

    # Verify span_masks_from_prompt with text-only and with prefix offset (using bank prompts)
    noodle_bank_prompt = (REPO / "prompt_bank" / "t2va_noodle_bar.txt").read_text(encoding="utf-8").strip()
    errs += _expect_refusal(
        lambda: h3_spans.span_masks_from_prompt(
            noodle_bank_prompt,
            0,
            tokenizer=tok,
        ),
        "total_length must be >= 1",
        "span_masks_from_prompt total_length=0 refusal",
    )
    raw_entries = tok.tokenize_with_weights(noodle_bank_prompt)["qwen3vl_32b"][0]
    n_text_tok = len(raw_entries)
    prefix_tags = torch.tensor([0, 0, 1] + [1] * n_text_tok, dtype=torch.long)
    sm_prefixed = h3_spans.span_masks_from_prompt(
        noodle_bank_prompt,
        n_text_tok + 3,
        tags=prefix_tags,
        tokenizer=tok,
    )
    if (
        sm_prefixed is None
        or int(sm_prefixed["vision"].sum().item()) != 2
        or not bool(sm_prefixed["dialogue"].any())
        or not bool(sm_prefixed["scene"].any())
    ):
        errs.append(f"span_masks_from_prompt failed on prefixed sequence: {sm_prefixed}")
    else:
        im_look_pref = h3_spans.inference_mask(sm_prefixed, "look_only")
        im_scene_pref = h3_spans.inference_mask(sm_prefixed, "scene_only")
        im_desc_pref = h3_spans.inference_mask(sm_prefixed, "description_only")
        im_sound_pref = h3_spans.inference_mask(sm_prefixed, "soundscape_only")
        if not bool(im_desc_pref.any()) or not bool(im_sound_pref.any()):
            errs.append("description_only or soundscape_only empty on prefixed fl2va prompt")
        if not torch.equal(im_look_pref, im_desc_pref) or not torch.equal(im_scene_pref, im_desc_pref):
            errs.append("look_only or scene_only did not match description_only on 3-field t2va/fl2va prompt")
        if bool((im_desc_pref & im_sound_pref).any()):
            errs.append("description_only and soundscape_only overlapped on prefixed fl2va prompt")
        if bool((im_desc_pref & sm_prefixed["dialogue"]).any()) or bool((im_desc_pref & sm_prefixed["vision"]).any()):
            errs.append("description_only leaked into dialogue or vision rows")

    # Verify span_masks_from_prompt on a prefixed sectionless image-edit prompt preserves _h3_steerable_scene_mask:
    edit_img_prompt = (
        "Keep the woman from <Picture 1> unchanged in pose, expression, and clothing, "
        "and place her on a sunlit alpine stone terrace overlooking snow-dusted peaks under crisp morning light."
    )
    edit_entries = tok.tokenize_with_weights(edit_img_prompt)["qwen3vl_32b"][0]
    n_edit_tok = len(edit_entries)
    edit_prefix_tags = torch.tensor([0, 0, 1] + [1] * n_edit_tok, dtype=torch.long)
    sm_edit_pref = h3_spans.span_masks_from_prompt(
        edit_img_prompt,
        n_edit_tok + 3,
        tags=edit_prefix_tags,
        tokenizer=tok,
    )
    if sm_edit_pref is None:
        errs.append("span_masks_from_prompt returned None on prefixed P-H3-Image-Edit prompt")
    else:
        im_edit_scene = h3_spans.inference_mask(sm_edit_pref, "scene_only")
        if int(im_edit_scene.sum().item()) >= int(sm_edit_pref["scene"].sum().item()):
            errs.append("inference_mask('scene_only') on prefixed P-H3-Image-Edit prompt did not mask out '<Picture N>'")
        if bool((im_edit_scene & sm_edit_pref["vision"]).any()):
            errs.append("inference_mask('scene_only') on prefixed P-H3-Image-Edit prompt leaked into vision rows")

    # Verify attach_span_masks works with a 4B-keyed PH3ImageTokenizer wrapper and sets both cond[i][1]['h3_span_masks'] and tags._h3_span_masks:
    class _Mock4BTokenizer:
        def __init__(self, base_tok):
            self.qwen3vl_4b = base_tok.qwen3vl_32b

        def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
            return {"qwen3vl_4b": self.qwen3vl_4b.tokenize_with_weights(text, return_word_ids, **kwargs)}

    mock_4b_tok = _Mock4BTokenizer(tok)
    cond_4b_tags = torch.ones((n_edit_tok,), dtype=torch.long)
    cond_4b = [[torch.zeros((1, n_edit_tok, 8)), {"minimax_token_tags": cond_4b_tags}]]
    h3_spans.attach_span_masks(cond_4b, mock_4b_tok, mock_4b_tok.tokenize_with_weights(edit_img_prompt))
    if (
        not isinstance(cond_4b[0][1].get("h3_span_masks"), dict)
        or "h3_span_masks" not in (cond_4b[0][1].get("model_conds") or {})
        or getattr(cond_4b_tags, "_h3_span_masks", None) is None
    ):
        errs.append("attach_span_masks with qwen3vl_4b tokenizer did not set cond[0][1]['h3_span_masks'], model_conds['h3_span_masks'], and tags._h3_span_masks")

    # Test 3-lever masks (look_only, scene_only, description_only, soundscape_only) on ref2va prompt structure (including prefixed span_masks_from_prompt)
    ref2va_sample_prompt = (REPO / "prompt_bank" / "ref2va_look_anchor.txt").read_text(encoding="utf-8").strip()
    r2v_entries = tok.tokenize_with_weights(ref2va_sample_prompt)["qwen3vl_32b"][0]
    r2v_ids = [int(e[0]) for e in r2v_entries]
    sm_ref2va = h3_spans.span_masks_from_prompt(
        ref2va_sample_prompt,
        len(r2v_entries),
        tokenizer=tok,
    )
    im_look_r2v = h3_spans.inference_mask(sm_ref2va, "look_only")
    im_scene_r2v = h3_spans.inference_mask(sm_ref2va, "scene_only")
    im_desc_r2v = h3_spans.inference_mask(sm_ref2va, "description_only")
    im_sound_r2v = h3_spans.inference_mask(sm_ref2va, "soundscape_only")
    if not bool(im_look_r2v.any()) or not bool(im_desc_r2v.any()) or not bool(im_sound_r2v.any()):
        errs.append("look_only, description_only, or soundscape_only empty on ref2va prompt")
    if not torch.equal(im_scene_r2v, im_look_r2v | im_desc_r2v):
        errs.append("scene_only != look_only | description_only on ref2va prompt")
    if bool((im_look_r2v & im_desc_r2v).any()) or bool((im_scene_r2v & im_sound_r2v).any()):
        errs.append("look_only, description_only, and soundscape_only overlapped on ref2va prompt")
    sound_r2v_txt = "".join(decode([r2v_ids[k]]) for k in im_sound_r2v.nonzero(as_tuple=False).flatten().tolist())
    if "solo cello" not in sound_r2v_txt or "room tone" not in sound_r2v_txt:
        errs.append(f"soundscape_only did not include both overall_soundscape and non-'N/A' non_diegetic_music on ref2va prompt: {sound_r2v_txt!r}")
    if int(im_scene_r2v.sum().item()) + int(im_sound_r2v.sum().item()) >= int(sm_ref2va["scene"].sum().item()):
        errs.append("scene_only + soundscape_only did not exclude section headers / structural tags on ref2va prompt")
    sm_ref2va_pref = h3_spans.span_masks_from_prompt(
        ref2va_sample_prompt,
        len(r2v_entries) + 3,
        tags=torch.tensor([0, 0, 1] + [1] * len(r2v_entries), dtype=torch.long),
        tokenizer=tok,
    )
    im_look_r2v_pref = h3_spans.inference_mask(sm_ref2va_pref, "look_only")
    im_scene_r2v_pref = h3_spans.inference_mask(sm_ref2va_pref, "scene_only")
    if int(im_look_r2v_pref.sum().item()) != int(im_look_r2v.sum().item()) or bool(im_look_r2v_pref[:3].any()):
        errs.append("span_masks_from_prompt did not prefix-pad _h3_look_mask cleanly on prefixed ref2va prompt")
    if not torch.equal(im_scene_r2v_pref[3:], im_scene_r2v):
        errs.append("span_masks_from_prompt prefixed scene_only suffix mismatch on ref2va prompt")
    # Field masks (`h3_spans.FIELD_MASK_MODES`): one prompt field each, by its header's name.
    r2v_txt = lambda m: "".join(decode([r2v_ids[k]]) for k in m.nonzero(as_tuple=False).flatten().tolist())  # noqa: E731
    fm = {name: h3_spans.inference_mask(sm_ref2va, name) for name in h3_spans.FIELD_MASK_MODES}
    if set(h3_spans.FIELD_MASK_MODES) - set(h3_spans.INFERENCE_MASK_MODES):
        errs.append("FIELD_MASK_MODES are not all in INFERENCE_MASK_MODES")
    if any(not bool(m.any()) for m in fm.values()):
        errs.append(f"a field mask is empty on the ref2va prompt: { {n: int(m.sum()) for n, m in fm.items()} }")
    every_field = list(fm.values()) + [im_desc_r2v]
    if any(bool((a & b).any()) for i, a in enumerate(every_field) for b in every_field[i + 1:]):
        errs.append("two field masks share a row on the ref2va prompt")
    union_fields = torch.zeros_like(im_desc_r2v)
    for m in every_field:
        union_fields = union_fields | m
    if not torch.equal(union_fields, im_look_r2v | im_desc_r2v | im_sound_r2v | fm["retention_analysis"]):
        errs.append("the field masks together are not look_only | description_only | soundscape_only | retention_analysis on the ref2va prompt")
    if bool((im_look_r2v & fm["retention_analysis"]).any()) or bool((im_sound_r2v & fm["retention_analysis"]).any()):
        errs.append("look_only or soundscape_only leaked into retention_analysis on the ref2va prompt")
    if not torch.equal(im_look_r2v, fm["subject_definitions"] | fm["summary"]):
        errs.append("look_only is not subject_definitions | summary")
    if not torch.equal(im_sound_r2v, fm["overall_soundscape"] | fm["non_diegetic_music"]):
        errs.append("soundscape_only is not overall_soundscape | non_diegetic_music")
    # Each field mask lies inside its own section of the text and reaches no other section's body.
    r2v_sections = [(m.group(1), m.end()) for m in h3_spans.SECTION_HEADER_RE.finditer(ref2va_sample_prompt)]
    r2v_bodies = {
        name: ref2va_sample_prompt[start:(r2v_sections[i + 1][1] if i + 1 < len(r2v_sections) else len(ref2va_sample_prompt))]
        for i, (name, start) in enumerate(r2v_sections)
    }
    for name, m in fm.items():
        words = [w for w in r2v_txt(m).split() if len(w) >= 6]
        stray = [w for w in words if w not in r2v_bodies.get(name, "")]
        if not words or stray:
            errs.append(f"field mask {name!r} selected text outside its own section: {stray[:4]!r} (of {len(words)} long words)")
    if "solo cello" not in r2v_txt(fm["non_diegetic_music"]) or "room tone" in r2v_txt(fm["non_diegetic_music"]):
        errs.append(f"non_diegetic_music mask is not the music field alone: {r2v_txt(fm['non_diegetic_music'])!r}")
    if "room tone" not in r2v_txt(fm["overall_soundscape"]) or "solo cello" in r2v_txt(fm["overall_soundscape"]):
        errs.append(f"overall_soundscape mask is not the soundscape field alone: {r2v_txt(fm['overall_soundscape'])!r}")
    for marker in ("fully_preserved", "partially_preserved", "<Subject", "[reference generation]", "subject_definitions:"):
        if any(marker in r2v_txt(m) for m in fm.values()):
            errs.append(f"a field mask selected the structural marker {marker!r}")
    # A selection of fields (`h3_spans.fields_mask`, the node's `fields` input) is the union of its fields.
    sel_name = h3_spans.fields_mask(["summary", "subject_definitions"])
    if sel_name != "subject_definitions+summary":
        errs.append(f"fields_mask did not put a selection in prompt order: {sel_name!r}")
    if not torch.equal(h3_spans.inference_mask(sm_ref2va, sel_name), fm["subject_definitions"] | fm["summary"]):
        errs.append("a two-field selection is not the union of its two field masks")
    if not torch.equal(h3_spans.inference_mask(sm_ref2va, "description"), im_desc_r2v):
        errs.append("the 'description' field is not the description section on the ref2va prompt")
    if not torch.equal(h3_spans.inference_mask(sm_ref2va, h3_spans.fields_mask(h3_spans.PROMPT_FIELDS)), union_fields):
        errs.append("every field selected is not the union of all field masks")
    if h3_spans.split_fields_mask("scene_only") is not None or h3_spans.split_fields_mask("summary+summary") is not None:
        errs.append("split_fields_mask took a lever mask or a repeated field for a field selection")
    if not h3_spans.is_inference_mask("summary+description") or h3_spans.is_inference_mask("summary+scene_only"):
        errs.append("is_inference_mask is wrong about a field selection or a field joined to a lever mask")
    errs += _expect_refusal(lambda: h3_spans.fields_mask([]), "no prompt field selected", "fields_mask empty selection refusal")
    errs += _expect_refusal(lambda: h3_spans.fields_mask(["summary", "plot"]), "unknown prompt field", "fields_mask unknown field refusal")
    errs += _expect_refusal(lambda: h3_spans.inference_mask(sm_ref2va, "summary+plot"), "unknown inference mask mode", "inference_mask unknown selection refusal")
    # Carried across a picture prefix, like the lever masks.
    fm_pref = {name: h3_spans.inference_mask(sm_ref2va_pref, name) for name in h3_spans.FIELD_MASK_MODES}
    if any(bool(fm_pref[n][:3].any()) or not torch.equal(fm_pref[n][3:], fm[n]) for n in fm):
        errs.append("span_masks_from_prompt did not carry the field masks across a prefix")
    # A field the prompt does not have selects nothing, with no fallback to another field (3-field prompt).
    if sm_prefixed is not None:
        for name in ("subject_definitions", "summary", "retention_analysis"):
            if bool(h3_spans.inference_mask(sm_prefixed, name).any()):
                errs.append(f"field mask {name!r} selected rows on a 3-field prompt that has no such field")
        if not bool(h3_spans.inference_mask(sm_prefixed, "overall_soundscape").any()):
            errs.append("field mask 'overall_soundscape' is empty on a 3-field prompt that has a soundscape")
        if bool((h3_spans.inference_mask(sm_prefixed, "overall_soundscape") & h3_spans.inference_mask(sm_prefixed, "description_only")).any()):
            errs.append("field mask 'overall_soundscape' overlaps description_only on the 3-field prompt")
        if not torch.equal(h3_spans.inference_mask(sm_prefixed, "description"), h3_spans.inference_mask(sm_prefixed, "description_only")):
            errs.append("the 'description' field is not integrated_multimodal_description on the 3-field prompt")
    pm_scene = h3_spans.pooling_mask(masks, "scene_text")
    if not torch.equal(pm_scene, masks["scene"]):
        errs.append("pooling_mask('scene_text') does not equal masks['scene']")
    pm_tag1 = h3_spans.pooling_mask(masks, "all_tag1")
    if not torch.equal(pm_tag1, ~masks["vision"]):
        errs.append("pooling_mask('all_tag1') does not equal ~vision")

    ids_b = list(token_ids)
    ids_b[-3] = ids_b[-3] + 1
    fdiff = h3_spans.first_differing_index(token_ids, ids_b)
    if fdiff != len(token_ids) - 3:
        errs.append(f"first_differing_index returned {fdiff}, expected {len(token_ids) - 3}")
    pm_fdiff = h3_spans.pooling_mask(masks, "from_first_diff", first_diff=fdiff)
    if bool(pm_fdiff[:fdiff].any()) or not bool(pm_fdiff[fdiff:].all()):
        errs.append("pooling_mask('from_first_diff') did not mask rows before first_diff")

    # differing_token_bounds and pooling_mask(mode="diff_span"):
    # Mutate two scene tokens mid-prompt while keeping the trailing overall_soundscape / non_diegetic_music suffix identical.
    scene_indices = masks["scene"].nonzero(as_tuple=False).flatten().tolist()
    mid_start = scene_indices[5]
    mid_end_a = mid_start + 2
    ids_b_mid = (
        list(token_ids[:mid_start])
        + [token_ids[mid_start] + 1, token_ids[mid_start + 1] + 1, token_ids[mid_start + 1] + 2]
        + list(token_ids[mid_end_a:])
    )
    fb_start, fb_end_a, fb_end_b = h3_spans.differing_token_bounds(token_ids, ids_b_mid)
    if (fb_start, fb_end_a, fb_end_b) != (mid_start, mid_end_a, mid_start + 3):
        errs.append(
            f"differing_token_bounds returned {(fb_start, fb_end_a, fb_end_b)}, "
            f"expected {(mid_start, mid_end_a, mid_start + 3)}"
        )
    pm_diff_span = h3_spans.pooling_mask(masks, "diff_span", first_diff=fb_start, end_diff=fb_end_a)
    if bool(pm_diff_span[:fb_start].any()) or bool(pm_diff_span[fb_end_a:].any()):
        errs.append("pooling_mask('diff_span') did not mask out shared prefix and trailing shared suffix tokens")
    if not torch.equal(pm_diff_span[fb_start:fb_end_a], masks["scene"][fb_start:fb_end_a]):
        errs.append("pooling_mask('diff_span') did not match masks['scene'] inside [first_diff:end_diff]")

    # Dialogue-only diff fallback in pooling_mask(mode="diff_span"):
    dlg_indices = masks["dialogue"].nonzero(as_tuple=False).flatten().tolist()
    dlg_first, dlg_last = dlg_indices[0], dlg_indices[-1] + 1
    pm_dlg_diff = h3_spans.pooling_mask(masks, "diff_span", first_diff=dlg_first, end_diff=dlg_last)
    if bool(pm_dlg_diff[:dlg_first].any()) or bool(pm_dlg_diff[dlg_last:].any()):
        errs.append("pooling_mask('diff_span') dialogue fallback leaked outside [dlg_first:dlg_last]")
    if not bool(pm_dlg_diff[dlg_first:dlg_last].all()):
        errs.append("pooling_mask('diff_span') dialogue fallback did not select differing dialogue tokens")

    # Multi-span SequenceMatcher differing_token_mask(default min_shared_run=8) and pooling_mask(mode="diff_span") bridge exclusion:
    # Construct two edits separated by 9 unchanged scene tokens (>= 8) so default min_shared_run=8 strips the interior bridge.
    if len(scene_indices) >= 18:
        s_i0 = scene_indices[2]
        s_i1 = s_i0 + 11  # 2 edited tokens + 9 unchanged bridge tokens
        ids_b_multi = list(token_ids)
        ids_b_multi[s_i0] = ids_b_multi[s_i0] + 1
        ids_b_multi[s_i0 + 1] = ids_b_multi[s_i0 + 1] + 1
        ids_b_multi[s_i1] = ids_b_multi[s_i1] + 1
        ids_b_multi[s_i1 + 1] = ids_b_multi[s_i1 + 1] + 1
        dm_a, dm_b = h3_spans.differing_token_mask(token_ids, ids_b_multi)
        if not (bool(dm_a[s_i0 : s_i0 + 2].all()) and bool(dm_a[s_i1 : s_i1 + 2].all())):
            errs.append("differing_token_mask did not mark both edited spans as True")
        if bool(dm_a[s_i0 + 2 : s_i1].any()) or bool(dm_b[s_i0 + 2 : s_i1].any()):
            errs.append("differing_token_mask failed to exclude unchanged interior bridge of 9 tokens (min_shared_run=8)")
        mb_s, mb_ea, _mb_eb = h3_spans.differing_token_bounds(token_ids, ids_b_multi)
        pm_multi = h3_spans.pooling_mask(masks, "diff_span", first_diff=mb_s, end_diff=mb_ea)
        if bool(pm_multi[s_i0 + 2 : s_i1].any()):
            errs.append("pooling_mask('diff_span') did not exclude unchanged interior bridge cached by differing_token_bounds")
        if not (bool(pm_multi[s_i0 : s_i0 + 2].all()) and bool(pm_multi[s_i1 : s_i1 + 2].all())):
            errs.append("pooling_mask('diff_span') lost edited spans when excluding interior bridge")
        # Verify single-span pair with identical outer bounds evicts/replaces the cached multi-span mask:
        ids_b_single_same_bounds = list(token_ids)
        for idx_k in range(s_i0, s_i1 + 2):
            ids_b_single_same_bounds[idx_k] = ids_b_single_same_bounds[idx_k] + 1
        sb_s, sb_ea, _sb_eb = h3_spans.differing_token_bounds(token_ids, ids_b_single_same_bounds)
        pm_single_after = h3_spans.pooling_mask(masks, "diff_span", first_diff=sb_s, end_diff=sb_ea)
        if not torch.equal(pm_single_after[sb_s:sb_ea], masks["scene"][sb_s:sb_ea]):
            errs.append("pooling_mask('diff_span') retained stale multi-span cache after single-span pair with same outer bounds")

    errs += _expect_refusal(
        lambda: h3_spans.differing_token_mask(token_ids, list(token_ids)),
        "are identical; no differing token exists",
        "differing_token_mask identical sequences",
    )
    errs += _expect_refusal(
        lambda: h3_spans.differing_token_bounds(token_ids, list(token_ids)),
        "are identical; no differing token exists",
        "differing_token_bounds identical sequences",
    )
    errs += _expect_refusal(
        lambda: h3_spans.pooling_mask(masks, "diff_span", first_diff=None),
        "requires a non-negative first_diff",
        "pooling_mask('diff_span') missing first_diff",
    )
    errs += _expect_refusal(
        lambda: h3_spans.pooling_mask(masks, "diff_span", first_diff=10, end_diff=10),
        "requires end_diff > first_diff",
        "pooling_mask('diff_span') end_diff <= first_diff",
    )

    # Refusal controls on spans and pooling_mask.
    errs += _expect_refusal(
        lambda: h3_spans.spans(token_ids[:-1], tags, decode),
        "does not match tags length",
        "spans length mismatch",
    )
    errs += _expect_refusal(
        lambda: h3_spans.spans([10, 11], [1, 2], decode),
        "expected 0 (vision) or 1 (text)",
        "spans invalid tag value",
    )
    errs += _expect_refusal(
        lambda: h3_spans.spans([h3_spans.DIALOGUE_START, 10], [1, 1], decode),
        "unclosed <d>",
        "spans unclosed <d>",
    )
    errs += _expect_refusal(
        lambda: h3_spans.spans([10, h3_spans.DIALOGUE_END], [1, 1], decode),
        "unmatched </d>",
        "spans unmatched </d>",
    )
    errs += _expect_refusal(
        lambda: h3_spans.spans(
            [h3_spans.DIALOGUE_START, h3_spans.DIALOGUE_START, h3_spans.DIALOGUE_END],
            [1, 1, 1],
            decode,
        ),
        "nested <d>",
        "spans nested <d>",
    )
    errs += _expect_refusal(
        lambda: h3_spans.spans(
            [h3_spans.DIALOGUE_START, VISION_START, VISION_END, h3_spans.DIALOGUE_END],
            [1, 0, 0, 1],
            decode,
        ),
        "inside an unclosed <d>",
        "spans vision inside <d>",
    )
    errs += _expect_refusal(
        lambda: h3_spans.pooling_mask({"vision": masks["vision"]}, "scene_text"),
        "must contain 'vision' and 'scene'",
        "pooling_mask missing 'scene' key",
    )

    # Verify that after the last vision block, only `<Audio j>: ` is accepted as a prefix-tail
    # label, whereas `<Picture 2>: ` at the start of the prompt prose stays in `scene`.
    tail_prompt = "<Picture 2>: the painting on the wall."
    tail_entries = tok.tokenize_with_weights(
        tail_prompt,
        minimax_ref_items=[{"type": "image", "data": torch.zeros((1, 64, 64, 3))}],
    )["qwen3vl_32b"][0]
    tail_einfo: list[dict] = []
    tail_pos = 0
    for it, _w in tail_entries:
        if isinstance(it, dict):
            tail_einfo.append({"type": "image", "index": tail_pos, "size": 3})
            tail_pos += 3
        else:
            tail_pos += 1
    tail_tags = token_tags_from_embeds_info(tail_pos, tail_einfo).tolist()
    tail_ids = h3_spans.expand_token_ids(tail_entries, tail_tags)
    tail_masks = h3_spans.spans(tail_ids, tail_tags, decode)
    tail_label_str = "".join(
        decode([tail_ids[k]]) for k in tail_masks["label"].nonzero(as_tuple=False).flatten().tolist()
    )
    if tail_label_str != "<Picture 1>: ":
        errs.append(f"tail `<Picture 2>: ` in prose was misclassified as label: {tail_label_str!r}")

    # Verify bare `Picture 1: ` (without angle brackets, emitted by core's MiniMaxH3ImageConditioning)
    # is classified as `label` ONLY when immediately preceding `<|vision_start|>`, while `Picture 2: `
    # in post-vision caption prose stays in `scene`.
    bare_pieces = [
        "Picture ",
        "1",
        ":",
        " ",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "Picture ",
        "2",
        ":",
        " ",
        "bright ",
        "sunlight.",
    ]
    bare_ids = list(range(len(bare_pieces)))
    bare_tags = [1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    bare_masks = h3_spans.spans(
        bare_ids, bare_tags, lambda s_ids: "".join(bare_pieces[i] for i in s_ids)
    )
    if bare_masks["label"].nonzero(as_tuple=False).flatten().tolist() != [0, 1, 2, 3]:
        errs.append(
            f"bare `Picture 1: ` pre-vision vs post-vision `Picture 2: ` label indices wrong: {bare_masks['label'].tolist()}"
        )
    if bare_masks["scene"].nonzero(as_tuple=False).flatten().tolist() != [7, 8, 9, 10, 11, 12]:
        errs.append(
            f"post-vision `Picture 2: bright sunlight.` was not kept wholly in scene: {bare_masks['scene'].tolist()}"
        )

    # Verify before_vision lone-space boundary check (`<Picture 1>: Word` where `" Word"` is a single token,
    # not a lone `" "` token) and before_vision timestamp end-of-segment check (`<0.5 seconds> extra` before vision).
    bv_pieces = [
        "<Picture 1>:",
        " Word ",
        "<0.5 seconds>",
        " extra",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ]
    bv_ids = list(range(len(bv_pieces)))
    bv_tags = [1, 1, 1, 1, 0, 0, 0]
    bv_masks = h3_spans.spans(
        bv_ids, bv_tags, lambda s_ids: "".join(bv_pieces[i] for i in s_ids)
    )
    if bool(bv_masks["label"].any()):
        errs.append("before_vision `<Picture 1>: Word ` without lone space token was misclassified as label")
    if bool(bv_masks["timestamp"].any()):
        errs.append("before_vision `<0.5 seconds> extra` not at end of segment was misclassified as timestamp")
    return errs


def check_pair_file_loader_and_refusals() -> list[str]:
    errs: list[str] = []
    with tempfile.TemporaryDirectory(prefix="h3_cv_pairs_") as tmp:
        tmp_dir = Path(tmp)
        bank_dir = tmp_dir / "prompt_bank"
        bank_dir.mkdir()
        excl_text = (REPO / "prompt_bank" / "t2va_offpath_tortoise.txt").read_text(encoding="utf-8").strip()
        (bank_dir / "t2va_offpath_tortoise.txt").write_text(excl_text, encoding="utf-8")

        spec_typical_txt = (REPO / "prompt_bank" / "t2va_spec_typical.txt").read_text(encoding="utf-8").strip()
        base_a = spec_typical_txt.replace(
            "Live-action, cinematic,",
            "Live-action, cinematic, shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
        )
        base_b = base_a.replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "shot on 16mm colour film in 1974 with heavy grain, faded warm colour and soft blooming highlights,",
        )
        hold_a = base_a.replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "lit by neutral white daylight,",
        )
        hold_b = base_a.replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "lit by warm amber light,",
        )

        good_toml = tmp_dir / "film_16mm_1974.toml"
        good_toml.write_text(
            f"""[vector]
name = "film_16mm_1974"
quality = "16mm colour film in 1974 against modern digital"
a_side = "modern digital: clean neutral colour, crisp detail"
b_side = "16mm 1974: heavy grain, faded warm colour, soft blooming highlights"
mode = "t2va"
frame = "scene"
exclude_shots = ["t2va_offpath_tortoise"]

[[pair]]
weight = 1.5
a = '''{base_a}'''
b = '''{base_b}'''

[[hold]]
group = "warm_tint"
a = '''{hold_a}'''
b = '''{hold_b}'''
""",
            encoding="utf-8",
        )

        pset = cv.load_pairs(good_toml, bank_dir=bank_dir)
        if pset.name != "film_16mm_1974" or len(pset.pairs) != 1 or len(pset.holds) != 1:
            errs.append(f"load_pairs returned unexpected PairSet: {pset}")
        if (
            pset.pairs[0].a_span
            != "a modern digital cinema camera with clean neutral colour and crisp detail,"
        ):
            errs.append(f"unexpected pair[0].a_span: {pset.pairs[0].a_span!r}")
        if (
            pset.pairs[0].b_span
            != "16mm colour film in 1974 with heavy grain, faded warm colour and soft blooming highlights,"
        ):
            errs.append(f"unexpected pair[0].b_span: {pset.pairs[0].b_span!r}")

        def _write_and_load(stem: str, body: str):
            p = tmp_dir / f"{stem}.toml"
            p.write_text(body, encoding="utf-8")
            return cv.load_pairs(p, bank_dir=bank_dir)

        # Bare frame with short phrase that happens to appear inside excluded shot must succeed.
        bare_set = _write_and_load(
            "bare_ok",
            """[vector]
name = "bare_ok"
quality = "colour"
a_side = "grey"
b_side = "green"
mode = "t2va"
frame = "bare"
exclude_shots = ["t2va_offpath_tortoise"]

[[pair]]
a = "a quiet city street"
b = "a busy city street"
""",
        )
        if len(bare_set.pairs) != 1:
            errs.append("bare frame pair was not loaded")

        # 1. Empty `a` and empty `b`
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_empty_a",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_empty_a"')
                .replace(f"a = '''{base_a}'''", "a = '''   '''"),
            ),
            "non-empty strings",
            "pair-file refusal: empty a",
        )
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_empty_b",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_empty_b"')
                .replace(f"b = '''{base_b}'''", "b = '''   '''"),
            ),
            "non-empty strings",
            "pair-file refusal: empty b",
        )
        # 2. Identical `a == b`
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_same",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_same"')
                .replace(f"b = '''{base_b}'''", f"b = '''{base_a}'''"),
            ),
            "identical",
            "pair-file refusal: a == b",
        )
        # 3. Whitespace-only difference in `bare` frame and outside-clause whitespace in `scene` frame
        errs += _expect_refusal(
            lambda: cv.differing_span("heavy grain", "heavy  grain", frame="bare"),
            "differ only in whitespace",
            "differing_span refusal: bare whitespace-only",
        )
        errs += _expect_refusal(
            lambda: cv.differing_span(
                base_a,
                base_b.replace("\n\noverall_soundscape:", "\noverall_soundscape:"),
                frame="scene",
            ),
            "whitespace differences outside the differing clause",
            "differing_span refusal: newline edited outside clause",
        )
        # 4. Multi-span leak (changes quality clause AND camera movement later in the prompt)
        leaked_b = base_b.replace(
            "The camera trucks left with small amplitude at slow speed,",
            "The camera pans rapidly to the right,",
        )
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_multispan",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_multispan"')
                .replace(f"b = '''{base_b}'''", f"b = '''{leaked_b}'''"),
            ),
            "multiple separate spans",
            "pair-file refusal: multi-span camera leak",
        )
        # 5. Section/shot header boundary crossing (with only 2 shared words between edits)
        sec_a = "summary: warm light on bench. retention_analysis: <Subject 1> retained."
        sec_b = "summary: cold light on bench. retention_analysis: <Subject 2> retained."
        errs += _expect_refusal(
            lambda: cv.differing_span(sec_a, sec_b, frame="scene"),
            "section/shot header",
            "differing_span refusal: section header crossed",
        )
        # 6. One-sided empty span (pure deletion without opposite clause)
        errs += _expect_refusal(
            lambda: cv.differing_span(
                base_a,
                base_a.replace(
                    "shot on a modern digital cinema camera with clean neutral colour and crisp detail, ",
                    "",
                ),
                frame="scene",
            ),
            "empty",
            "differing_span refusal: one-sided empty span",
        )
        # 7. Excluded shot exact match AND containment (`excl_norm in norm`)
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_excl_exact",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_excl_exact"')
                .replace(f"a = '''{base_a}'''", f"a = '''{excl_text}'''")
                .replace(
                    f"b = '''{base_b}'''",
                    f"b = '''{excl_text.replace('overcast morning', 'bright afternoon')}'''",
                ),
            ),
            "equals or contains excluded shot",
            "pair-file refusal: excluded shot exact match",
        )
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_excl_contains",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_excl_contains"')
                .replace(f"a = '''{base_a}'''", f"a = '''Prefix text. {excl_text}'''")
                .replace(f"b = '''{base_b}'''", f"b = '''Other text. {excl_text}'''"),
            ),
            "equals or contains excluded shot",
            "pair-file refusal: excluded shot containment",
        )
        # 8. Zero, NaN, and Inf weights
        for bad_w_label, bad_w_lit in (("zero", "0.0"), ("nan", "nan"), ("inf", "inf")):
            errs += _expect_refusal(
                lambda bw=bad_w_lit, bl=bad_w_label: _write_and_load(
                    f"bad_w_{bl}",
                    good_toml.read_text(encoding="utf-8")
                    .replace('name = "film_16mm_1974"', f'name = "bad_w_{bl}"')
                    .replace("weight = 1.5", f"weight = {bw}"),
                ),
                "weight must be finite and non-zero",
                f"pair-file refusal: {bad_w_label} weight",
            )
        # 9. Unknown TOML keys in [vector], [[pair]], and [[hold]]
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_key_vec",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_key_vec"')
                .replace("exclude_shots =", "exclude_shot ="),
            ),
            "unknown key",
            "pair-file refusal: misspelled exclude_shot in [vector]",
        )
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_key_pair",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_key_pair"')
                .replace("weight = 1.5", "wieght = 1.5"),
            ),
            "unknown key",
            "pair-file refusal: misspelled wieght in [[pair]]",
        )
        # 10. Hold refusal (multi-span leak inside [[hold]])
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_hold_span",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_hold_span"')
                .replace(f"b = '''{hold_b}'''", f"b = '''{leaked_b}'''"),
            ),
            "multiple separate spans",
            "pair-file refusal: multi-span leak in [[hold]]",
        )
        # 11. Stem mismatch
        errs += _expect_refusal(
            lambda: _write_and_load("wrong_stem", good_toml.read_text(encoding="utf-8")),
            "does not match file stem",
            "pair-file refusal: stem mismatch",
        )
        # 12. Paragraph break (\n\n) inside differing span, and section/[Shot N] header rename refusals
        errs += _expect_refusal(
            lambda: cv.differing_span(
                base_a,
                base_a.replace("clean neutral colour", "vintage 16mm,\n\nextra paragraph"),
            ),
            "paragraph break",
            "differing_span refusal: paragraph break inside clause",
        )
        for hdr_old, hdr_new in (
            ("overall_soundscape:", "overall_soundscapes:"),
            ("[Shot 1]", "[Shot 2]"),
        ):
            errs += _expect_refusal(
                lambda ho=hdr_old, hn=hdr_new: cv.differing_span(
                    base_a, base_a.replace(ho, hn, 1)
                ),
                "header",
                f"differing_span refusal: header rename {hdr_old!r} -> {hdr_new!r}",
            )
        # 13. Unknown top-level key, unknown [[hold]] key, and non-finite [[hold]] weight
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_top_key",
                'extra_top = 1\n'
                + good_toml.read_text(encoding="utf-8").replace(
                    'name = "film_16mm_1974"', 'name = "bad_top_key"'
                ),
            ),
            "unknown top-level toml key",
            "pair-file refusal: unknown top-level key",
        )
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_hold_key",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_hold_key"')
                .replace('group = "warm_tint"', 'group = "warm_tint"\nextra_hold = 1'),
            ),
            "unknown key",
            "pair-file refusal: unknown [[hold]] key",
        )
        errs += _expect_refusal(
            lambda: _write_and_load(
                "bad_hold_weight",
                good_toml.read_text(encoding="utf-8")
                .replace('name = "film_16mm_1974"', 'name = "bad_hold_weight"')
                .replace('group = "warm_tint"', 'group = "warm_tint"\nweight = nan'),
            ),
            "weight must be finite and non-zero",
            "pair-file refusal: NaN [[hold]] weight",
        )

        # 14. Markdown-to-TOML parser and writer (fenced + raw, auto-mode, auto-sides/quality, and refusals)
        md_test_scene = spec_typical_txt
        md_raw = (
            f"### Test Scene Prompt\n\n{md_test_scene}\n\n"
            f"### Contrastive Pairs (1–2)\n\n"
            f"#### Pair 1\n##### Prompt A (Baseline)\n{base_a}\n\n##### Prompt B (Steered)\n{base_b}\n\n"
            f"#### Pair 2\n##### Prompt A (Baseline)\n{hold_a}\n\n##### Prompt B (Steered)\n{hold_b}\n\n"
            f"### Hold Pairs (Optional)\n\n"
            f"#### Hold 1 (warm_tint)\n##### Prompt A (Baseline)\n{hold_a}\n\n##### Prompt B (Nuisance)\n{hold_b}\n"
        )
        md_fenced = f"```text\n{md_raw}\n```\n"
        parsed_raw = cv.parse_markdown_pairs(md_raw)
        parsed_fenced = cv.parse_markdown_pairs(md_fenced)
        if parsed_raw != parsed_fenced:
            errs.append("parse_markdown_pairs differed between fenced and unfenced markdown")
        if (
            parsed_raw["mode"] != "t2va"
            or len(parsed_raw["pairs"]) != 2
            or len(parsed_raw.get("holds", [])) != 1
            or parsed_raw["holds"][0]["group"] != "warm_tint"
        ):
            errs.append(f"parse_markdown_pairs unexpected mode/pairs/holds: {parsed_raw}")
        if parsed_raw["test_scene_prompt"] != md_test_scene:
            errs.append(f"parse_markdown_pairs test_scene_prompt mismatch: {parsed_raw['test_scene_prompt']!r}")

        ref_md = md_raw.replace(
            "### Test Scene Prompt\n\n",
            "### Test Scene Prompt\n\nsubject_definitions:\n<Subject 1> is the woman in <Picture 1>.\n\n",
        )
        if cv.parse_markdown_pairs(ref_md)["mode"] != "ref2va":
            errs.append("parse_markdown_pairs did not auto-detect ref2va from subject_definitions:")

        md_file = tmp_dir / "from_md_sample.md"
        md_file.write_text(md_fenced, encoding="utf-8")
        tp_out = tmp_dir / "test_scene_out.txt"
        out_toml = cv.write_markdown_to_toml(
            md_file,
            tmp_dir / "from_md_sample.toml",
            test_prompt_out=tp_out,
            bank_dir=bank_dir,
        )
        if not out_toml.is_file() or not tp_out.is_file():
            errs.append("write_markdown_to_toml did not write .toml or test_prompt_out")
        else:
            if tp_out.read_text(encoding="utf-8").strip() != md_test_scene:
                errs.append("write_markdown_to_toml test_prompt_out content mismatch")
            if "# Test Scene Prompt:" not in out_toml.read_text(encoding="utf-8"):
                errs.append("write_markdown_to_toml omitted '# Test Scene Prompt:' comment header")
            loaded_md_ps = cv.load_pairs(out_toml, bank_dir=bank_dir)
            if (
                loaded_md_ps.name != "from_md_sample"
                or loaded_md_ps.mode != "t2va"
                or len(loaded_md_ps.pairs) != 2
                or len(loaded_md_ps.holds) != 1
                or loaded_md_ps.holds[0].group != "warm_tint"
                or loaded_md_ps.a_side != pset.pairs[0].a_span
                or loaded_md_ps.b_side != pset.pairs[0].b_span
                or loaded_md_ps.quality != f"{pset.pairs[0].b_span} vs. {pset.pairs[0].a_span}"
            ):
                errs.append(f"write_markdown_to_toml loaded PairSet mismatch: {loaded_md_ps}")

        errs += _expect_refusal(
            lambda: cv.write_markdown_to_toml(
                md_file, tmp_dir / "from_md_sample.toml", overwrite=False, bank_dir=bank_dir
            ),
            "already exists",
            "write_markdown_to_toml refusal when output .toml already exists and overwrite=False",
        )
        errs += _expect_refusal(
            lambda: cv.parse_markdown_pairs("### Test Scene Prompt\n\nJust a scene prompt without pairs."),
            "no '#### pair n' blocks",
            "parse_markdown_pairs refusal when no Pair blocks exist",
        )
        errs += _expect_refusal(
            lambda: cv.parse_markdown_pairs(
                "#### Pair 1\n##### Prompt A (Baseline)\n" + base_a
            ),
            "missing '##### prompt b'",
            "parse_markdown_pairs refusal when Prompt B is missing",
        )
        errs += _expect_refusal(
            lambda: cv.parse_markdown_pairs(
                "#### Pair 1\n##### Prompt B (Steered)\n" + base_b
            ),
            "missing '##### prompt a'",
            "parse_markdown_pairs refusal when Prompt A is missing",
        )
        errs += _expect_refusal(
            lambda: cv.write_markdown_to_toml(
                f"#### Pair 1\n##### Prompt A\n{base_a}\n\n##### Prompt B\n{leaked_b}\n",
                tmp_dir / "bad_md_multispan.toml",
                bank_dir=bank_dir,
            ),
            "multiple separate spans",
            "write_markdown_to_toml refusal when markdown pair has multiple separate spans",
        )
        if (tmp_dir / "bad_md_multispan.toml").exists():
            errs.append("write_markdown_to_toml left invalid .toml on disk after validation failure")

        # 15. Semantic pair-quality linter (lint_pair_set) checks:
        # Clean pair set with unique spans and N/A music -> 0 warnings
        clean_p1_a = base_a
        clean_p1_b = base_a.replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "recorded on vintage 16mm celluloid stock with heavy grain and halation,",
        )
        clean_lint = cv.lint_pair_set([
            {"a": clean_p1_a, "b": clean_p1_b},
            {"a": hold_a, "b": hold_b},
        ])
        if clean_lint:
            errs.append(f"lint_pair_set produced unexpected warnings on clean pairs: {clean_lint}")

        # Duplicate span, unbracketed <d>, banned rate adverb in b_span, content-noun cancellation, and non-N/A music
        bad_dlg_a = base_a.replace("She produces no vocal sound.", 'She says, <d>Hello there.</d>')
        bad_dlg_b = bad_dlg_a.replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "rapidly recorded on 16mm film with a lantern on the bench,",
        )
        bad_music_a = base_a.replace("non_diegetic_music: N/A", "non_diegetic_music: No non-diegetic music.")
        bad_music_b = clean_p1_b.replace("non_diegetic_music: N/A", "non_diegetic_music: No non-diegetic music.")
        noun_cancel_a = base_a.replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "with a brass lantern glowing on the oak table,",
        )
        noun_cancel_b = base_a.replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "with a silver lantern gleaming on the stone shelf,",
        )
        diff_scene_a = base_a.replace("a woman walking along a beach", "a watchmaker seated at a bench").replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "filmed under neutral studio lighting,",
        )
        diff_scene_dup_b = base_a.replace("a woman walking along a beach", "a watchmaker seated at a bench").replace(
            "shot on a modern digital cinema camera with clean neutral colour and crisp detail,",
            "recorded on vintage 16mm celluloid stock with heavy grain and halation,",
        )
        lint_warns = cv.lint_pair_set([
            {"a": clean_p1_a, "b": clean_p1_b},
            {"a": clean_p1_a, "b": clean_p1_b},  # duplicate a_span / b_span in same scene
            {"a": diff_scene_a, "b": diff_scene_dup_b},  # duplicate b_span across a DIFFERENT scene
            {"a": bad_dlg_a, "b": bad_dlg_b},  # missing [Language] tag + banned rate adverb 'rapidly'
            {"a": bad_music_a, "b": bad_music_b},  # non-N/A music
            {"a": noun_cancel_a, "b": noun_cancel_b},  # content-noun cancellation ('lantern')
        ])
        for expected_substr in (
            "duplicate a_span",
            "Pair 3: duplicate b_span",
            "missing a [Language] tag",
            "rate/onset filler",
            "non_diegetic_music",
            "cancel in B - A",
        ):
            if not any(expected_substr in w for w in lint_warns):
                errs.append(f"lint_pair_set did not flag {expected_substr!r}; got {lint_warns}")

        # Gates A, B, C checks: boundary-append, causal prefix collapse, fixed Pole-A wording
        append_a = "integrated_multimodal_description: [Shot 1] Live-action. Inside an industrial loft, a man stands next to a steel bench. The camera holds a static shot.\n\noverall_soundscape: Faint hum.\n\nnon_diegetic_music: N/A"
        append_b = "integrated_multimodal_description: [Shot 1] Live-action. Inside an industrial loft, a man stands next to a steel bench. The camera holds a static shot, while oxidized turquoise verdigris crust covers the bench.\n\noverall_soundscape: Faint hum.\n\nnon_diegetic_music: N/A"
        gate_a_warns = cv.lint_pair_set([{"a": append_a, "b": append_b}])
        if not any("boundary-append diff" in w for w in gate_a_warns):
            errs.append(f"lint_pair_set Gate A did not flag boundary-append diff; got {gate_a_warns}")

        collapse_pairs = [
            {
                "a": f"integrated_multimodal_description: [Shot 1] Live-action, lit by neutral daylight in scene {k} with a quiet table.\n\noverall_soundscape: Quiet room.\n\nnon_diegetic_music: N/A",
                "b": f"integrated_multimodal_description: [Shot 1] Live-action, lit by crimson darkroom glow in scene {k} with a quiet table.\n\noverall_soundscape: Quiet room.\n\nnon_diegetic_music: N/A",
            }
            for k in range(1, 5)
        ]
        gate_bc_warns = cv.lint_pair_set(collapse_pairs, allow_repeated_spans=False)
        if not any("Causal prefix collapse" in w for w in gate_bc_warns):
            errs.append(f"lint_pair_set Gate B did not flag causal prefix collapse; got {gate_bc_warns}")
        if not any("Fixed Pole-A wording" in w for w in gate_bc_warns):
            errs.append(f"lint_pair_set Gate C did not flag fixed Pole-A wording; got {gate_bc_warns}")

        # Gate D: shared-prefix baseline state word negated by a_span -> b_span (dialogue words exempt)
        gate_d_a = (
            "integrated_multimodal_description: [Shot 1] Live-action. Inside a sunlit courtyard, a baker stacks bread "
            "beside wooden crates in warm sunlit glow.\n\noverall_soundscape: Footsteps on cobbles.\n\nnon_diegetic_music: N/A"
        )
        gate_d_b = gate_d_a.replace("warm sunlit glow.", "pitch-black silver moonlight.")
        gate_d_warns = cv.lint_pair_set([{"a": gate_d_a, "b": gate_d_b}])
        if not any("shared prefix retains Pole-A baseline word(s)" in w and "sunlit" in w for w in gate_d_warns):
            errs.append(f"lint_pair_set Gate D did not flag shared-prefix 'sunlit' contradiction; got {gate_d_warns}")
        gate_d_dlg_a = (
            "integrated_multimodal_description: [Shot 1] Live-action. Inside a stone courtyard, a baker says, "
            "<d>[English] What a sunlit morning.</d> Her apron shifts in warm sunlit glow.\n\n"
            "overall_soundscape: Footsteps on cobbles.\n\nnon_diegetic_music: N/A"
        )
        gate_d_dlg_b = gate_d_dlg_a.replace("warm sunlit glow.", "pitch-black silver moonlight.")
        gate_d_dlg_warns = cv.lint_pair_set([{"a": gate_d_dlg_a, "b": gate_d_dlg_b}])
        if any("shared prefix retains Pole-A baseline word(s)" in w for w in gate_d_dlg_warns):
            errs.append(f"lint_pair_set Gate D falsely flagged spoken <d> dialogue word 'sunlit'; got {gate_d_dlg_warns}")

        # 16. h3_pair_compiler in-place target_prompt contrast compiler checks (canonical_frames.json retired)
        if (REPO / "prompt_bank" / "control_vectors" / "canonical_frames.json").exists():
            errs.append("prompt_bank/control_vectors/canonical_frames.json still exists (must be retired)")
        for retired_sym in ("load_canonical_frames", "CANONICAL_SLOTS", "_PLACEBO_CONTRASTS", "infer_slot_from_words"):
            if hasattr(pair_comp, retired_sym):
                errs.append(f"h3_pair_compiler still defines retired symbol {retired_sym!r}")

        origami_fl2va_txt = (REPO / "prompt_bank" / "fl2va_origami_crane.txt").read_text(encoding="utf-8").strip()
        origami_fl2va_na = origami_fl2va_txt.replace(
            "non_diegetic_music: A music-box figure at a moderate tempo, a bright repeating melody over a plucked bass note, slowing slightly and stopping on the final fold.",
            "non_diegetic_music: N/A",
        )
        diner_ref2va_txt = (REPO / "prompt_bank" / "ref2va_diner_breakup_refs.txt").read_text(encoding="utf-8").strip()
        diner_ref2va_na = diner_ref2va_txt.replace(
            "non_diegetic_music:\nA bittersweet, nostalgic slow dance melody at a slow tempo, featuring a warm hollow-body electric jazz guitar, lush upright bass accompaniment, and a muted vibraphone that gently decrescendos to silence.",
            "non_diegetic_music:\nN/A",
        )
        clockmaker_img_txt = (
            "A photorealistic medium close-up of an elderly clockmaker seated at a worn walnut workbench, "
            "examining a brass pocket watch through a jeweler's loupe under warm amber lamp light."
        )
        mode_target_prompts = {
            "t2va": (spec_typical_txt, "a woman walking along a beach at sunset -> a traveler trudging across a snowfield at dusk"),
            "fl2va": (origami_fl2va_na, "an overhead shot straight down onto a pale wooden tabletop -> a low-angle shot across a dark slate tabletop"),
            "ref2va": (diner_ref2va_na, "Photorealistic live-action, 16:9, cinematic, shallow depth of field -> 1970s 16mm celluloid film with heavy grain and soft halation"),
            "p_h3_image": (clockmaker_img_txt, "an elderly clockmaker seated at a worn walnut workbench -> a young botanist standing beside a mossy stone bench"),
        }
        for mode_k, (tp_mode, clause_mode) in mode_target_prompts.items():
            ps_m = pair_comp.compile_words_to_pairset(
                clause_mode,
                mode=mode_k,
                target_prompt=tp_mode,
            )
            if len(ps_m.pairs) != 1 or ps_m.mode != mode_k or ps_m.frame != "scene":
                errs.append(
                    f"compile_words_to_pairset(mode={mode_k!r}) unexpected pairs/mode/frame: len={len(ps_m.pairs)}, mode={ps_m.mode!r}, frame={ps_m.frame!r}"
                )
            m_lint = cv.lint_pair_set(ps_m)
            if m_lint:
                errs.append(f"compile_words_to_pairset(mode={mode_k!r}) produced lint warnings: {m_lint}")
        errs += _expect_refusal(
            lambda: pair_comp.compile_words_to_pairset(
                "an elderly clockmaker seated at a worn walnut workbench -> an elderly botanist seated at a mossy stone bench; soundscape: quiet room tone -> muffled through-the-wall acoustics",
                mode="p_h3_image",
                target_prompt=clockmaker_img_txt,
            ),
            "single-frame image generation",
            "compile_words_to_pairset refusal on soundscape clause in p_h3_image mode",
        )
        errs += _expect_refusal(
            lambda: pair_comp.compile_words_to_pairset("a woman walking along a beach -> a traveler walking"),
            "target_prompt is required",
            "compile_words_to_pairset refusal when target_prompt is omitted",
        )
        errs += _expect_refusal(
            lambda: pair_comp.compile_words_to_pairset(
                "nonexistent clause in prompt -> another clause",
                target_prompt=spec_typical_txt,
            ),
            "was found as a substring in target_prompt",
            "compile_words_to_pairset refusal when neither pole matches target_prompt",
        )
        # Duplicate pole_a refusal when clause appears more than once in target_prompt:
        errs += _expect_refusal(
            lambda: pair_comp.compile_words_to_pairset(
                "<Subject 1> -> <Subject 9>",
                target_prompt=diner_ref2va_txt,
            ),
            "occurs ",
            "compile_words_to_pairset refusal when pole_a appears multiple times in target_prompt",
        )
        # Semicolon inside prose must not split a single clause:
        ps_semi = pair_comp.compile_words_to_pairset(
            "a woman walking along a beach at sunset -> a woman walking; then pausing along a beach at sunset",
            target_prompt=spec_typical_txt,
        )
        if len(ps_semi.pairs) != 1 or "walking; then pausing" not in ps_semi.pairs[0].b:
            errs.append(f"compile_words_to_pairset split semicolon inside prose: {ps_semi.pairs}")
        # 3-clause Diner ref2va recipe (2 description clauses across detailed_description + 1 soundscape clause) compiles cleanly:
        ps_diner_3c = pair_comp.compile_words_to_pairset(
            "Photorealistic live-action, 16:9, cinematic, shallow depth of field -> 2D hand-drawn cel anime with crisp black ink outlines; "
            "A cup of black coffee sits in front of him -> A glowing hologram sits in front of him; "
            "soundscape: Steady rain taps against glass somewhere behind the camera -> Stylized anime rain patter with dramatic wind",
            name="compiled_diner_3c",
            target_prompt=diner_ref2va_txt,
        )
        if len(ps_diner_3c.pairs) != 1 or ps_diner_3c.pairs[0].b_span.count(" | ") != 2:
            errs.append(f"3-clause Diner ref2va recipe failed multi-span compilation: {ps_diner_3c.pairs[0].b_span!r}")
        compiled_multi_toml = tmp_dir / "compiled_diner_3c.toml"
        pair_comp.write_compiled_toml(ps_diner_3c, compiled_multi_toml, overwrite=True)
        loaded_diner_3c = cv.load_pairs(compiled_multi_toml)
        if len(loaded_diner_3c.pairs) != 1 or loaded_diner_3c.pairs[0].b_span.count(" | ") != 2:
            errs.append("load_pairs failed to round-trip compiled multi-span .toml")

        if pair_comp.infer_compile_mode("auto", target_prompt=diner_ref2va_txt) != "ref2va":
            errs.append("infer_compile_mode did not detect ref2va from subject_definitions:")
        if pair_comp.infer_compile_mode("auto", target_prompt=origami_fl2va_txt) != "fl2va":
            errs.append("infer_compile_mode did not detect fl2va from official base_en.md Part One header")
        if pair_comp.infer_compile_mode("auto", target_prompt=clockmaker_img_txt) != "p_h3_image":
            errs.append("infer_compile_mode did not detect p_h3_image from sectionless image prompt")
        import control_vector_nodes as cv_nodes
        if hasattr(cv_nodes, "DEFAULT_MEDIA_SCENES"):
            errs.append("control_vector_nodes still defines DEFAULT_MEDIA_SCENES (must be removed)")
        # Direct in-place --target-prompt compilation (both when Pole A is in target_prompt and when Pole B is in target_prompt):
        inplace_tp = spec_typical_txt
        ps_inplace_a = pair_comp.compile_words_to_pairset(
            "a medium shot frames a woman walking along a beach at sunset -> a shaky handheld VHS camcorder shot frames a woman walking along a beach at sunset",
            target_prompt=inplace_tp,
        )
        ps_inplace_b = pair_comp.compile_words_to_pairset(
            "a shaky handheld VHS camcorder shot frames a woman walking along a beach at sunset -> a medium shot frames a woman walking along a beach at sunset",
            target_prompt=inplace_tp,
        )
        if len(ps_inplace_a.pairs) != 1 or len(ps_inplace_b.pairs) != 1:
            errs.append(f"direct in-place target_prompt compilation expected 1 pair, got {len(ps_inplace_a.pairs)} and {len(ps_inplace_b.pairs)}")
        if "a shaky handheld VHS camcorder shot" not in ps_inplace_a.pairs[0].b or "a shaky handheld VHS camcorder shot" not in ps_inplace_b.pairs[0].a:
            errs.append("direct in-place target_prompt compilation did not substitute exact clause in place")
        if not ps_inplace_a.name.startswith("shaky_handheld_vhs_camcorder"):
            errs.append(f"compile_words_to_pairset('a -> b') did not derive default name from steered pole B: got {ps_inplace_a.name!r}")

        # Coupled description + overall_soundscape differing_span and inline hold: compilation on target_prompt:
        coupled_b = base_b.replace(
            "overall_soundscape: Gentle waves wash onto the sand and draw back under a soft sea breeze, with the distant cry of gulls.",
            "overall_soundscape: A 16mm film projector clatters with optical crackle and warm motor hum.",
        )
        c_span_a, c_span_b = cv.differing_span(base_a, coupled_b, frame="scene")
        if " | " not in c_span_a or " | " not in c_span_b:
            errs.append(f"differing_span did not join coupled description + soundscape spans with ' | ': {c_span_a!r} vs {c_span_b!r}")
        _, c_sec_name = cv.differing_section_info(base_a, coupled_b, frame="scene")
        if c_sec_name != "integrated_multimodal_description+overall_soundscape":
            errs.append(f"differing_section_info returned {c_sec_name!r}, expected 'integrated_multimodal_description+overall_soundscape'")

        spec_multi = pair_comp.parse_short_contrast_spec(
            "a medium shot frames a woman -> a shaky handheld VHS camcorder shot frames a woman; "
            "soundscape: Gentle waves wash onto the sand -> A 16mm film projector clatters with optical crackle; "
            "hold(camera_shake): walking along a beach -> running along a beach",
            target_prompt=inplace_tp,
            target_weight=2.5,
        )
        ps_multi = spec_multi["pair_set"]
        if len(ps_multi.pairs) != 1 or ps_multi.pairs[0].weight != 2.5 or len(ps_multi.holds) != 1 or ps_multi.holds[0].group != "camera_shake":
            errs.append(f"parse_short_contrast_spec multi-clause/coupled/hold unexpected result: pairs={len(ps_multi.pairs)}, holds={len(ps_multi.holds)}")
        if " | " not in ps_multi.pairs[0].b_span:
            errs.append("parse_short_contrast_spec with coupled soundscape did not produce 'description | soundscape' b_span")
        if cv.lint_pair_set(ps_multi):
            errs.append(f"parse_short_contrast_spec multi-clause PairSet failed lint_pair_set: {cv.lint_pair_set(ps_multi)}")
        # Multi-section summary: + detailed_description: and soundscape: + music: compilation & differing_span:
        ps_r2v_summary_music = pair_comp.compile_words_to_pairset(
            "summary: crossings and rain -> neon cyberpunk rain; "
            "Photorealistic live-action -> Stylized cel-shaded anime; "
            "soundscape: Steady rain taps against glass -> Heavy storm rain hammers glass; "
            "music: N/A -> A tense analog synth pulse underscores the scene",
            target_prompt=diner_ref2va_txt,
        )
        if len(ps_r2v_summary_music.pairs) != 1 or ps_r2v_summary_music.pairs[0].b_span.count(" | ") != 3:
            errs.append(f"4-section summary+desc+soundscape+music compilation unexpected spans: {ps_r2v_summary_music.pairs[0].b_span!r}")
        _, sec_4way = cv.differing_section_info(ps_r2v_summary_music.pairs[0].a, ps_r2v_summary_music.pairs[0].b, frame="scene")
        if sec_4way != "summary+detailed_description+overall_soundscape+non_diegetic_music":
            errs.append(f"differing_section_info 4-way returned {sec_4way!r}")
        # --bank-scenes <K> multi-scene auxiliary prompt_bank expansion (direct + auxiliary splice + holds):
        ps_bank_t2va = pair_comp.compile_words_to_pairset(
            "a medium shot frames a woman -> a shaky handheld VHS camcorder shot frames a woman; hold(camera_shake): walking along a beach -> running along a beach",
            target_prompt=inplace_tp,
            target_weight=2.5,
            bank_scenes=3,
        )
        if len(ps_bank_t2va.pairs) != 4 or ps_bank_t2va.pairs[0].weight != 2.5 or ps_bank_t2va.pairs[1].weight != 1.0:
            errs.append(f"bank_scenes=3 t2va unexpected pairs/weights: len={len(ps_bank_t2va.pairs)}")
        if len(ps_bank_t2va.holds) != 4:
            errs.append(f"bank_scenes=3 t2va holds did not expand across all 4 scenes: got {len(ps_bank_t2va.holds)}")
        if cv.lint_pair_set(ps_bank_t2va):
            errs.append(f"bank_scenes=3 t2va PairSet produced lint warnings: {cv.lint_pair_set(ps_bank_t2va)}")
        ps_bank_r2v = pair_comp.compile_words_to_pairset(
            "Photorealistic live-action -> Stylized cel-shaded anime",
            target_prompt=diner_ref2va_txt,
            bank_scenes=2,
        )
        if len(ps_bank_r2v.pairs) != 3 or ps_bank_r2v.mode != "ref2va":
            errs.append(f"bank_scenes=2 ref2va unexpected result: len={len(ps_bank_r2v.pairs)}, mode={ps_bank_r2v.mode!r}")
        # Verify _select_bank_scenes calls differing_span on both literal (is_direct) and
        # auxiliary-splice (ok_aux) candidates and rejects >= MAX_SHARED_INTERIOR_WORDS (5):
        bad_bank_dir = tmp_dir / "bad_bank_scenes"
        bad_bank_dir.mkdir(parents=True, exist_ok=True)
        (bad_bank_dir / "t2va_01_direct_bad.txt").write_text(
            "integrated_multimodal_description: [Shot 1] A red brick lane in crisp bright noon.\n"
            "overall_soundscape: Quiet street ambience.\n"
            "non_diegetic_music: N/A\n",
            encoding="utf-8",
        )
        (bad_bank_dir / "t2va_02_splice_bad.txt").write_text(
            "integrated_multimodal_description: [Shot 1] A harbour pier at dawn.\n"
            "overall_soundscape: Gentle courtyard breeze.\n"
            "non_diegetic_music: N/A\n",
            encoding="utf-8",
        )
        sel_skip = pair_comp._select_bank_scenes(
            mode="t2va",
            bank_scenes=2,
            existing_scenes=(),
            clauses=(
                pair_comp.ContrastClause(
                    a="red brick lane in crisp bright noon",
                    b="blue brick lane in crisp bright dusk",
                ),
            ),
            bank_dir=bad_bank_dir,
        )
        if sel_skip != []:
            errs.append(
                f"_select_bank_scenes accepted candidate(s) violating MAX_SHARED_INTERIOR_WORDS=5: got {sel_skip!r}"
            )
        # Verify h3_pair_compiler stays pure prompt text (never reading files from disk),
        # while CLI --target-prompt-file resolves file paths and prompt_bank stems explicitly (checked in [C7]).
        porter_path = REPO / "prompt_bank" / "t2va_night_porter.txt"
        errs += _expect_refusal(
            lambda: pair_comp.compile_words_to_pairset(
                "A night porter in scrubs and a fleece -> A NASA astronaut in a bulky white EVA spacesuit",
                target_prompt=str(porter_path),
            ),
            "was found as a substring in target_prompt",
            "compile_words_to_pairset refuses file paths (compiler is pure text)",
        )
        # Literal --target-prompt matching a file stem in prompt_bank/ stays literal text (no silent file substitution):
        ps_literal_collision = pair_comp.compile_words_to_pairset(
            "t2va_night_porter -> bright sunny courtyard",
            target_prompt="t2va_night_porter",
        )
        if ps_literal_collision.pairs[0].a != "t2va_night_porter" or ps_literal_collision.pairs[0].b != "bright sunny courtyard":
            errs.append(f"literal target_prompt matching prompt_bank stem was altered: {ps_literal_collision.pairs[0]!r}")
        # Multi-baseline Pole-A rotation ('a1 | a2 | a3 -> b') across auxiliary bank_scenes:
        ps_rot = pair_comp.compile_words_to_pairset(
            "balanced overcast daylight | soft interior window fill | even fluorescent office illumination -> low-key tungsten chiaroscuro lighting with deep shadows and amber practical lamps",
            bank_scenes=3,
        )
        rot_a_spans = [p.a_span for p in ps_rot.pairs]
        if len(ps_rot.pairs) != 3 or len(set(rot_a_spans)) != 3 or any(p.weight != 1.0 for p in ps_rot.pairs):
            errs.append(f"rotated Pole-A bank_scenes=3 expected 3 distinct weight=1.0 a_spans, got {rot_a_spans!r}")
        if cv.lint_pair_set(ps_rot):
            errs.append(f"rotated Pole-A PairSet produced lint warnings: {cv.lint_pair_set(ps_rot)}")
        # Target-only bank_scenes=5 build with no target_prompt and no '->' rotates DEFAULT_AUX_BASELINES cleanly:
        ps_target_only = pair_comp.compile_words_to_pairset(
            "low-key tungsten chiaroscuro lighting with deep shadows and amber practical lamps",
            bank_scenes=5,
        )
        to_a_spans = [p.a_span for p in ps_target_only.pairs]
        if len(ps_target_only.pairs) != 5 or len(set(to_a_spans)) != 5:
            errs.append(f"target-only bank_scenes=5 expected 5 distinct DEFAULT_AUX_BASELINES a_spans, got {to_a_spans!r}")
        if cv.lint_pair_set(ps_target_only):
            errs.append(f"target-only bank_scenes=5 PairSet produced lint warnings: {cv.lint_pair_set(ps_target_only)}")
        # J-Lens check_b_side_alignment catches Pole-A cancellation/washout and passes clean target survival:
        import j_lens as _jl_chk

        aln_canceled = _jl_chk.check_b_side_alignment(
            {
                "positive_words": [{"word": "harbor", "gain": 1.45}, {"word": "distant", "gain": 1.14}],
                "negative_words": [{"word": "sodium", "gain": 1.25}, {"word": "lantern", "gain": 0.98}],
            },
            "dense sea fog with amber lantern beams and wet timber pilings along a dark harbor",
            a_side="clear evening air with sodium streetlamps and dry asphalt",
        )
        if not aln_canceled["warning"] or "1/" not in aln_canceled["warning"]:
            errs.append(f"check_b_side_alignment missed partial Pole-A cancellation warning: {aln_canceled!r}")
        aln_washout = _jl_chk.check_b_side_alignment(
            {
                "positive_words": [{"word": "abstract", "gain": 1.32}, {"word": "moody", "gain": 1.11}],
                "negative_words": [{"word": "bright", "gain": 1.05}],
            },
            "hand-cranked 16mm celluloid grain with gate weave and halation",
            a_side="clean digital sensor capture",
        )
        if not aln_washout["warning"] or "0/" not in aln_washout["warning"]:
            errs.append(f"check_b_side_alignment missed zero-coverage washout warning: {aln_washout!r}")
        aln_clean = _jl_chk.check_b_side_alignment(
            {
                "positive_words": [{"word": "tungsten", "gain": 1.72}, {"word": "shadows", "gain": 1.58}, {"word": "amber", "gain": 1.48}],
                "negative_words": [{"word": "daylight", "gain": 1.05}],
            },
            "low-key tungsten chiaroscuro lighting with deep shadows and amber practical lamps",
            a_side="rotated neutral scene baselines",
        )
        if aln_clean["warning"]:
            errs.append(f"check_b_side_alignment emitted false warning on surviving target words: {aln_clean!r}")
        if "effective_coverage" not in aln_clean or aln_clean["effective_coverage"] < 0.25:
            errs.append(f"check_b_side_alignment missing calibrated effective_coverage: {aln_clean!r}")
        aln_no_false_inv = _jl_chk.check_b_side_alignment(
            {
                "positive_words": [{"word": "glowing", "gain": 1.45}, {"word": "glass", "gain": 1.32}, {"word": "cathedral", "gain": 1.28}],
                "negative_words": [{"word": "camera", "gain": 1.25}, {"word": "medium", "gain": 1.12}],
            },
            "stained glass cathedral with glowing lead came lines and skeletal cobalt medical plates",
            a_side="natural scene",
        )
        if aln_no_false_inv["inverted_neg"]:
            errs.append(f"check_b_side_alignment false-matched short stem came/camera or medi/medium: {aln_no_false_inv!r}")
        aln_er_rescued = _jl_chk.check_b_side_alignment(
            {
                "positive_words": [{"word": "vintage", "gain": 1.40}] + [{"word": f"extra{i}", "gain": 1.0} for i in range(11)],
                "negative_words": [{"word": "daylight", "gain": 1.1}],
            },
            "stark black monochrome archival film footage with grain and deep shadows",
            a_side="bright daylight color video",
            erasure_readout={
                "mu_d_positive_words": [
                    {"word": "black", "gain": 1.5},
                    {"word": "monochrome", "gain": 1.4},
                    {"word": "grain", "gain": 1.3},
                ]
            },
        )
        if len(aln_er_rescued["matched_pos"]) < 3 or aln_er_rescued["effective_coverage"] < 0.25:
            errs.append(f"check_b_side_alignment did not merge erasure_readout.mu_d_positive_words: {aln_er_rescued!r}")
        with tempfile.TemporaryDirectory() as lex_tmp:
            import json as _json_lex
            from safetensors.torch import save_file as _save_st_lex
            lex_path = Path(lex_tmp) / "test_model2vec_lexicon.safetensors"
            _save_st_lex(
                {
                    "encoder": torch.ones((2, 4), dtype=torch.float32),
                    "post_refiner.fl2va": torch.ones((2, 4), dtype=torch.float32),
                },
                str(lex_path),
                metadata={
                    "format": "h3_model2vec_lexicon_v1",
                    "terms_json": _json_lex.dumps(["zero-gravity", "x-ray"]),
                    "categories_json": _json_lex.dumps(["visual", "lighting"]),
                },
            )
            lex_loaded = _jl_chk.load_model2vec_lexicon(lex_path)
            if (
                not isinstance(lex_loaded, dict)
                or lex_loaded.get("categories") != ["visual", "lighting"]
                or lex_loaded["term_to_idx"].get("zero gravity") != 0
                or lex_loaded["term_to_idx"].get("x ray") != 1
            ):
                errs.append(f"load_model2vec_lexicon categories or hyphen/space normalization failed: {lex_loaded!r}")
        errs += _expect_refusal(
            lambda: pair_comp.compile_words_to_pairset("   ", target_prompt=inplace_tp),
            "non-empty string",
            "compile_words_to_pairset refusal on empty words",
        )
    return errs


def check_math_and_synthetic_statistics() -> list[str]:
    errs: list[str] = []
    d = 128
    # Float64 accumulation precision test: large cancelling pair differences (+1e7 and -1e7)
    # flanking 16 small pair differences (0.0625 each). Float32 sequential accumulation
    # loses the small differences into 1e7; float64 preserves (16 * 0.0625) / 18 = 1.0 / 18.
    n = 18
    a = torch.zeros((n, d), dtype=torch.float32)
    b = torch.full((n, d), 0.0625, dtype=torch.float32)
    b[0] = 1e7
    b[-1] = -1e7
    weights = torch.ones((n,), dtype=torch.float32)
    vec = cv.mean_difference(a, b, weights)
    if vec.dtype != torch.float32 or tuple(vec.shape) != (d,):
        errs.append(f"mean_difference shape/dtype wrong: {vec.shape} {vec.dtype}")
    expected_val = 1.0 / float(n)
    if not torch.allclose(vec, torch.full((d,), expected_val, dtype=torch.float32), atol=1e-7):
        errs.append(
            f"mean_difference failed float64 precision check: {vec[0].item()} vs {expected_val}"
        )

    # Also test float64 difference precision when a and b have a large common offset (16384.0)
    # and small differences in float64 inputs: downcasting a and b to float32 before b - a
    # loses bits below 2^-10.
    a_f64 = torch.full((4, d), 16384.0, dtype=torch.float64)
    b_f64 = a_f64 + 1e-4
    vec_f64 = cv.mean_difference(a_f64, b_f64)
    if abs(float(vec_f64[0].item()) - 1e-4) > 1e-7:
        errs.append(f"mean_difference downcast a/b before subtraction: {vec_f64[0].item()}")

    # Negative weights test: sum(w * (B - A)) / sum(|w|)
    w_signed = torch.tensor([1.0, -1.0], dtype=torch.float32)
    a2 = torch.zeros((2, 4), dtype=torch.float32)
    b2 = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]], dtype=torch.float32)
    v_signed = cv.mean_difference(a2, b2, w_signed)
    expected_signed = torch.tensor([1.0, -2.0, 0.0, 0.0], dtype=torch.float32)
    if not torch.allclose(v_signed, expected_signed, atol=1e-6):
        errs.append(f"signed-weight mean_difference wrong: {v_signed} vs {expected_signed}")

    # unit_mean=True test: pair 0 has norm 2 along e0, pair 1 has norm 10 along e1.
    # Unnormalized mean_difference points mostly along e1 ([1.0, 5.0]); unit_mean=True gives equal
    # directional weight (0.5 * e0 + 0.5 * e1) scaled by mean norm (2 + 10)/2 = 6 -> [3.0, 3.0].
    a_um = torch.zeros((2, 4), dtype=torch.float32)
    b_um = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 10.0, 0.0, 0.0]], dtype=torch.float32)
    v_um = cv.mean_difference(a_um, b_um, unit_mean=True)
    expected_um = torch.tensor([3.0, 3.0, 0.0, 0.0], dtype=torch.float32)
    if not torch.allclose(v_um, expected_um, atol=1e-5):
        errs.append(f"mean_difference(unit_mean=True) wrong: {v_um} vs {expected_um}")

    # Synthetic signal-plus-noise pairs: diffs_i = mu + eps_i, ||mu|| = 1, eps_i ~ N(0, sigma^2 / d I).
    gen = torch.Generator().manual_seed(20261104)
    mu = torch.zeros(d, dtype=torch.float64)
    mu[0] = 1.0
    sigma = 0.5
    noise = torch.randn((32, d), generator=gen, dtype=torch.float64) * (sigma / math.sqrt(d))
    diffs32 = (mu.unsqueeze(0) + noise).to(torch.float32)
    zeros32 = torch.zeros_like(diffs32)

    # Exact algebraic cancellation check for flip_null across even n, odd n, positive unequal weights,
    # and mixed-sign weights: for the same generator seed, adding 5 * sign(w_i) * mu to every pair
    # must leave the direction of flip_null unchanged (cosine == 1.0 within float32 tolerance),
    # and flip_null's norm must equal the norm of mean_difference(a, b, w).
    for case_label, n_sub, w_sub in (
        ("even n=12", 12, None),
        ("odd n=9", 9, None),
        ("odd n=11", 11, None),
        ("unequal weights n=8", 8, torch.tensor([3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)),
        ("unequal weights n=9", 9, torch.tensor([3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 2.0], dtype=torch.float32)),
        ("mixed-sign weights n=8", 8, torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=torch.float32)),
        ("mixed-sign weights n=9", 9, torch.tensor([2.0, -1.0, 3.0, -2.0, 1.0, -1.0, 2.0, -3.0, 1.0], dtype=torch.float32)),
    ):
        sub_noise = noise[:n_sub].to(torch.float32)
        sub_zeros = zeros32[:n_sub]
        signs_w = (
            torch.sign(w_sub).to(dtype=torch.float32)[:, None]
            if w_sub is not None
            else torch.ones((n_sub, 1), dtype=torch.float32)
        )
        sub_planted = sub_noise + 5.0 * signs_w * mu.to(dtype=torch.float32).unsqueeze(0)
        v_sub = cv.mean_difference(sub_zeros, sub_planted, w_sub)
        sub_norm = float(torch.linalg.vector_norm(v_sub.to(torch.float64)).item())
        for draw_idx in range(8):
            seed_val = 1000 + draw_idx
            fn_noise = cv.flip_null(
                sub_zeros,
                sub_noise,
                w_sub,
                generator=torch.Generator().manual_seed(seed_val),
            )
            fn_planted = cv.flip_null(
                sub_zeros,
                sub_planted,
                w_sub,
                generator=torch.Generator().manual_seed(seed_val),
            )
            fn_norm = float(torch.linalg.vector_norm(fn_planted.to(torch.float64)).item())
            if abs(fn_norm - sub_norm) > 1e-5 * sub_norm:
                errs.append(f"flip_null ({case_label}) norm {fn_norm} != {sub_norm}")
                break
            u_noise = fn_noise.to(torch.float64) / torch.linalg.vector_norm(fn_noise.to(torch.float64))
            u_planted = fn_planted.to(torch.float64) / torch.linalg.vector_norm(fn_planted.to(torch.float64))
            cos_invariance = float(torch.dot(u_noise, u_planted).item())
            if abs(cos_invariance - 1.0) > 1e-5:
                errs.append(
                    f"flip_null ({case_label}) leaked planted signal: same-seed invariance cosine = {cos_invariance:.6f} != 1.0"
                )
                break

    # random_null norm and isotropy check across multiple draws (rejects constant vectors like ones(d)).
    v_true = cv.mean_difference(zeros32, diffs32)
    true_norm = float(torch.linalg.vector_norm(v_true.to(torch.float64)).item())
    rnull_a = cv.random_null(true_norm, d, generator=torch.Generator().manual_seed(1))
    rnull_b = cv.random_null(true_norm, d, generator=torch.Generator().manual_seed(2))
    for rn in (rnull_a, rnull_b):
        rn_norm = float(torch.linalg.vector_norm(rn.to(torch.float64)).item())
        if abs(rn_norm - true_norm) > 1e-5 * true_norm:
            errs.append(f"random_null norm {rn_norm} != {true_norm}")
    cos_ab = abs(float(torch.dot(rnull_a, rnull_b).item()) / (true_norm * true_norm))
    if cos_ab > 0.35 or float(rnull_a.std().item()) < 1e-4:
        errs.append(f"random_null is not isotropic: cos_ab={cos_ab:.4f}, std={rnull_a.std().item():.6f}")

    # Off-diagonal mean_pairwise_cosine and per_pair_cosine on orthogonal rows:
    # must both be 0.0 (including the diagonal would make them 1/n or 1/(n-1) > 0).
    ortho4 = torch.eye(4, d, dtype=torch.float32)
    mpc_ortho = cv.mean_pairwise_cosine(ortho4)
    if abs(mpc_ortho) > 1e-7:
        errs.append(f"mean_pairwise_cosine on orthogonal rows is {mpc_ortho}, expected 0.0")
    ppc_ortho = cv.per_pair_cosine(ortho4)
    if max(abs(x) for x in ppc_ortho) > 1e-7:
        errs.append(f"per_pair_cosine on orthogonal rows is {ppc_ortho}, expected all 0.0")

    # Disjointness of split_half_cosine: on 4 orthogonal basis rows, disjoint halves
    # have exact cosine 0.0, whereas overlapping halves have positive cosine.
    sh_ortho = cv.split_half_cosine(ortho4, generator=torch.Generator().manual_seed(7), n_splits=16)
    if abs(sh_ortho) > 1e-7:
        errs.append(f"split_half_cosine on 4 orthogonal rows is {sh_ortho}, expected 0.0 (halves overlapped)")

    # Split-half reliability rises with n on planted-direction pairs.
    sh4 = cv.split_half_cosine(diffs32[:4], generator=torch.Generator().manual_seed(7), n_splits=64)
    sh32 = cv.split_half_cosine(diffs32, generator=torch.Generator().manual_seed(7), n_splits=64)
    if not (0.5 < sh4 < sh32 < 1.0):
        errs.append(
            f"split_half_cosine failed expected ordering 0.5 < sh4 ({sh4:.4f}) < sh32 ({sh32:.4f}) < 1.0"
        )

    # split_half_cosine must honor weights: 2 aligned rows with weight 100 vs 2 orthogonal rows with weight 1.
    w_rows = torch.zeros((4, d), dtype=torch.float32)
    w_rows[0, 0] = 1.0
    w_rows[1, 0] = 1.0
    w_rows[2, 1] = 1.0
    w_rows[3, 2] = 1.0
    sh_weighted = cv.split_half_cosine(
        w_rows, weights=[100.0, 100.0, 1.0, 1.0], generator=torch.Generator().manual_seed(7), n_splits=64
    )
    sh_unweighted = cv.split_half_cosine(
        w_rows, generator=torch.Generator().manual_seed(7), n_splits=64
    )
    if abs(sh_weighted - sh_unweighted) < 0.05:
        errs.append(
            f"split_half_cosine ignored weights: sh_weighted={sh_weighted:.4f}, sh_unweighted={sh_unweighted:.4f}"
        )

    # mean_pairwise_cosine and per_pair_cosine must orient rows by sign(weights).
    # Pairs 0, 2 point +e0 with weight +1; pairs 1, 3 point -e0 with weight -1 -> all 4 orient to +e0 (cos = 1.0).
    signed_rows = torch.zeros((4, d), dtype=torch.float32)
    signed_rows[0, 0] = 1.0
    signed_rows[1, 0] = -1.0
    signed_rows[2, 0] = 1.0
    signed_rows[3, 0] = -1.0
    mpc_signed = cv.mean_pairwise_cosine(signed_rows, weights=[1.0, -1.0, 1.0, -1.0])
    if abs(mpc_signed - 1.0) > 1e-6:
        errs.append(f"mean_pairwise_cosine ignored negative weight orientation: {mpc_signed}, expected 1.0")
    ppc_signed = cv.per_pair_cosine(signed_rows, weights=[1.0, -1.0, 1.0, -1.0])
    if any(abs(x - 1.0) > 1e-6 for x in ppc_signed):
        errs.append(f"per_pair_cosine ignored negative weight orientation: {ppc_signed}, expected all 1.0")

    # Outlier detection via per_pair_cosine: flip pair 0 and verify its per_pair_cosine < 0.
    diffs_outlier = diffs32[:8].clone()
    diffs_outlier[0] = -diffs_outlier[0]
    ppc = cv.per_pair_cosine(diffs_outlier)
    if not (ppc[0] < -0.5 and min(ppc[1:]) > 0.4):
        errs.append(f"per_pair_cosine did not isolate inverted pair 0: {ppc}")

    # hold_basis and project_out: two non-orthogonal hold groups in R^d.
    ha = torch.zeros((3, d), dtype=torch.float32)
    hb = torch.zeros((3, d), dtype=torch.float32)
    hb[0, 1] = 2.0
    hb[1, 1] = 4.0
    hb[2, 1] = 1.0
    hb[2, 2] = 3.0
    basis = cv.hold_basis(ha, hb, ["g1", "g1", "g2"])
    if tuple(basis.shape) != (2, d):
        errs.append(f"hold_basis shape {tuple(basis.shape)} != (2, {d})")
    gram = basis.to(torch.float64) @ basis.to(torch.float64).T
    if not torch.allclose(gram, torch.eye(2, dtype=torch.float64), atol=1e-6):
        errs.append(f"hold_basis is not orthonormal: gram={gram}")

    v_in = torch.zeros(d, dtype=torch.float32)
    v_in[0] = 5.0
    v_in[1] = -3.0
    v_in[2] = 7.0
    v_proj = cv.project_out(v_in, basis)
    residual_dots = basis.to(torch.float64) @ v_proj.to(torch.float64)
    if float(residual_dots.abs().max().item()) > 1e-6:
        errs.append(f"project_out left residual along basis: {residual_dots.tolist()}")
    if abs(float(v_proj[0].item()) - 5.0) > 1e-6:
        errs.append(f"project_out altered orthogonal component v[0]: {v_proj[0].item()}")

    # Colinear and near-colinear hold group refusals, plus project_out shape/NaN refusals.
    errs += _expect_refusal(
        lambda: cv.hold_basis(ha[:2], hb[:2], ["g1", "g2"]),
        "zero or colinear",
        "hold_basis exact colinear group refusal",
    )
    hb_near = torch.zeros((2, d), dtype=torch.float32)
    hb_near[0, :8] = torch.linspace(1.0, 2.0, 8, dtype=torch.float32)
    hb_near[1, :8] = hb_near[0, :8] * 1.0000001
    errs += _expect_refusal(
        lambda: cv.hold_basis(torch.zeros_like(hb_near), hb_near, ["g1", "g2"]),
        "zero or colinear",
        "hold_basis near-colinear float32 group refusal",
    )
    errs += _expect_refusal(
        lambda: cv.project_out(v_in, torch.zeros((0, d + 1), dtype=torch.float32)),
        "basis must have shape",
        "project_out wrong basis width refusal",
    )
    v_nan = v_in.clone()
    v_nan[0] = float("nan")
    errs += _expect_refusal(
        lambda: cv.project_out(v_nan, basis),
        "v and basis must contain only finite values",
        "project_out non-finite v refusal",
    )
    basis_nan = basis.clone()
    basis_nan[0, 0] = float("nan")
    errs += _expect_refusal(
        lambda: cv.project_out(v_in, basis_nan),
        "v and basis must contain only finite values",
        "project_out non-finite basis refusal",
    )
    # 1-pair quality_report must return None for mean_pairwise_cosine and split_half_cosine and [] for per_pair_cosine
    qr_1pair = cv.quality_report(a[:1], b[:1])
    if (
        qr_1pair["mean_pairwise_cosine"] is not None
        or qr_1pair["split_half_cosine"] is not None
        or qr_1pair["per_pair_cosine"] != []
    ):
        errs.append(f"quality_report(n_pairs=1) expected None cosines and [], got {qr_1pair}")

    # The one pair build (`cv.pool_pair_set`), which the node and bench/control_vectors.py's build and make
    # all call. On synthetic rows: each side pooled over its mask in float64, the encoder's rows pooled
    # without row 0 unless nothing else is left, the pair file's holds projected out of both directions,
    # and the per-pair record. Then the callers themselves: none may pool on its own again.
    def _entry(idx: int, first_diff: int, rows: int, seed: int, weight: float = 1.0) -> dict:
        g = torch.Generator().manual_seed(seed)
        none = torch.zeros(rows, dtype=torch.bool)
        sp = {k: none.clone() for k in ("vision", "label", "timestamp", "dialogue", "speaker")}
        sp["scene"] = torch.ones(rows, dtype=torch.bool)
        item = SimpleNamespace(weight=weight, a_span="a", b_span="b", group="g")
        return {
            "idx": idx, "item": item, "h_item": item, "first_diff": first_diff, "end_a": rows, "end_b": rows,
            "enc_a": torch.randn(rows, 6, generator=g), "enc_b": torch.randn(rows, 6, generator=g),
            "ids_a": list(range(rows)), "ids_b": list(range(rows)), "tags_a": torch.ones(rows), "tags_b": torch.ones(rows),
            "spans_a": sp, "spans_b": sp,
            "ref": (torch.randn(rows, 8, generator=g), torch.randn(rows, 8, generator=g)),
        }

    def _m(rows_t: torch.Tensor, start: int) -> torch.Tensor:
        return rows_t.to(dtype=torch.float64)[start:].mean(dim=0).to(dtype=torch.float32)

    e0, e1, eh = _entry(0, 0, 5, 11), _entry(1, 2, 6, 12, weight=2.0), _entry(0, 1, 4, 13)
    pooled = cv.pool_pair_set(
        [e0, e1], [e0["ref"], e1["ref"]], [eh], [eh["ref"]], pooling="from_first_diff", include_encoder=True
    )
    want_a = torch.stack([_m(e0["ref"][0], 0), _m(e1["ref"][0], 2)])
    want_b = torch.stack([_m(e0["ref"][1], 0), _m(e1["ref"][1], 2)])
    want_w = torch.tensor([1.0, 2.0])
    want_raw = cv.mean_difference(want_a, want_b, want_w)
    want_basis = cv.hold_basis(_m(eh["ref"][0], 1)[None], _m(eh["ref"][1], 1)[None], ["g"], torch.tensor([1.0]))
    # the encoder's rows: row 0 left out where the mask reaches it (first_diff 0), unchanged where it does not
    want_enc_raw = cv.mean_difference(
        torch.stack([_m(e0["enc_a"], 1), _m(e1["enc_a"], 2)]), torch.stack([_m(e0["enc_b"], 1), _m(e1["enc_b"], 2)]), want_w
    )
    want_enc = cv.project_out(
        want_enc_raw, cv.hold_basis(_m(eh["enc_a"], 1)[None], _m(eh["enc_b"], 1)[None], ["g"], torch.tensor([1.0]))
    )
    for label, got, want in (
        ("a_mat", pooled.a_mat, want_a), ("b_mat", pooled.b_mat, want_b), ("raw_vec", pooled.raw_vec, want_raw),
        ("hold_basis", pooled.hold_basis, want_basis), ("vector", pooled.vector, cv.project_out(want_raw, want_basis)),
        ("enc_raw_vec", pooled.enc_raw_vec, want_enc),
    ):
        if got is None or not torch.equal(got, want):
            errs.append(f"pool_pair_set {label} differs from the rows pooled by hand")
    if torch.equal(pooled.vector, pooled.raw_vec):
        errs.append("pool_pair_set left the pair file's hold in the vector")
    sp1 = pooled.pair_spans[1]
    if (sp1["index"], sp1["weight"], sp1["first_diff"], sp1["pooled_rows_a"], sp1["pooled_tokens"], sp1["len_a"]) != (1, 2.0, 2, 4, 4, 6):
        errs.append(f"pool_pair_set pair record is wrong: {sp1}")
    no_holds = cv.pool_pair_set([e0, e1], [e0["ref"], e1["ref"]], pooling="from_first_diff", include_encoder=False)
    if no_holds.hold_basis is not None or no_holds.enc_raw_vec is not None or not torch.equal(no_holds.vector, want_raw):
        errs.append("pool_pair_set without holds or the encoder point returned a basis, an encoder direction or a changed vector")
    er_skip = cv.pool_pair_set(
        [e0, e1],
        [e0["ref"], e1["ref"]],
        pooling="from_first_diff",
        include_encoder=False,
        min_erasure_pairs=cv.MIN_ERASURE_PAIRS,
    )
    if er_skip.erasure_vr is not None:
        errs.append("pool_pair_set emitted erasure_vr when len(pairs) < min_erasure_pairs")
    er_force = cv.pool_pair_set(
        [e0, e1],
        [e0["ref"], e1["ref"]],
        pooling="from_first_diff",
        include_encoder=False,
        min_erasure_pairs=1,
    )
    if er_force.erasure_vr is None:
        errs.append("pool_pair_set failed to emit erasure_vr with min_erasure_pairs=1")
    unit, norm = cv.encoder_point(pooled.enc_raw_vec)
    if unit is None or abs(float(torch.linalg.vector_norm(unit.double())) - 1.0) > 1e-6 or norm <= 0.0:
        errs.append(f"encoder_point is not unit length: norm {norm}")
    if cv.encoder_point(torch.zeros(6))[0] is not None:
        errs.append("encoder_point returned a vector for a zero direction")
    errs += _expect_refusal(
        lambda: cv.pool_pair_set([e0], [e0["ref"], e1["ref"]], pooling="from_first_diff"),
        "differ in length", "pool_pair_set mismatched lists refusal",
    )
    import inspect

    import control_vector_nodes as _cvn

    node_src = inspect.getsource(_cvn.make_control_vector_from_pairs)
    for label, src in (
        ("control_vector_nodes.make_control_vector_from_pairs", node_src),
        ("bench/control_vector/build_cmd.py", (REPO / "bench" / "control_vector" / "build_cmd.py").read_text(encoding="utf-8")),
        ("bench/control_vector/make_cmds.py", (REPO / "bench" / "control_vector" / "make_cmds.py").read_text(encoding="utf-8")),
    ):
        if "pool_pair_set(" not in src:
            errs.append(f"{label} does not build through control_vectors.pool_pair_set")
        for own in ("pooling_mask(", "mean_difference(", "hold_basis("):
            if own in src:
                errs.append(f"{label} pools or averages on its own again ({own.rstrip('(')}): the pair build is one function")
    if "encode_pair_set(" not in node_src or "encode_pair_set(" not in (REPO / "bench" / "control_vector" / "helpers.py").read_text(encoding="utf-8"):
        errs.append("the node or the CLI no longer encodes a pair set through control_vector_nodes.encode_pair_set")
    return errs


def check_vector_io_family_and_compatibility() -> list[str]:
    errs: list[str] = []
    with tempfile.TemporaryDirectory(prefix="h3_cv_io_") as tmp:
        tmp_dir = Path(tmp)

        ckpt_path = tmp_dir / "mock_h3_ckpt.safetensors"
        ckpt_tensors = {
            "condition_proj.weight": torch.ones((16, 16), dtype=torch.bfloat16),
            "condition_proj.bias": torch.zeros((16,), dtype=torch.bfloat16),
            "token_refiner.final_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
        }
        save_file(ckpt_tensors, str(ckpt_path))

        fam_file = cv.detect_family(ckpt_path)
        fam_sd = cv.detect_family(ckpt_tensors)
        if not fam_file.startswith("custom:") or fam_file != fam_sd:
            errs.append(f"detect_family mismatch between file ({fam_file!r}) and state_dict ({fam_sd!r})")

        mock_dm = SimpleNamespace(
            condition_proj=SimpleNamespace(
                weight=ckpt_tensors["condition_proj.weight"],
                bias=ckpt_tensors["condition_proj.bias"],
            ),
            token_refiner=SimpleNamespace(
                final_norm=SimpleNamespace(weight=ckpt_tensors["token_refiner.final_norm.weight"])
            ),
        )
        mock_patcher = SimpleNamespace(
            cached_patcher_init=None,
            backup={},
            model=SimpleNamespace(diffusion_model=mock_dm),
        )
        fam_patcher = cv.detect_family(mock_patcher)
        if fam_patcher != fam_file:
            errs.append(
                f"detect_family on patcher without cached_patcher_init returned {fam_patcher!r}, expected {fam_file!r}"
            )

        broken_patcher = SimpleNamespace(
            cached_patcher_init=None,
            backup={},
            model=SimpleNamespace(diffusion_model=SimpleNamespace()),
        )
        errs += _expect_refusal(
            lambda: cv.detect_family(broken_patcher),
            "missing h3 text-path tensor",
            "detect_family refusal on non-H3 model without cached_patcher_init",
        )

        if (
            cv.family_from_tensor_hashes(("af3c58d7f2ad", "701e0673282f", "cf10a56a1137"))
            != "fl2va"
            or cv.family_from_tensor_hashes(("7c5485465531", "529e19c04005", "6ca615e4e3f8"))
            != "ref2va"
            or cv.family_from_tensor_hashes(("d6b17a52eb10", "2d8bca2b367d", "cf10a56a1137"))
            != "fasth3"
            or cv.family_from_tensor_hashes(("0c92b9024acc", "6f9a10f4d0ed", "036c13e58478"))
            != "h3_image"
        ):
            errs.append("KNOWN_FAMILIES table did not map measured hashes to fl2va/ref2va/fasth3/h3_image")

        digest = cv.safetensors_recipe_digest(ckpt_path, extra_tensor_keys=cv.FAMILY_TENSOR_KEYS)
        if len(digest) != 64:
            errs.append(f"safetensors_recipe_digest returned invalid sha256: {digest!r}")
        errs += _expect_refusal(
            lambda: cv.safetensors_recipe_digest(ckpt_path, extra_tensor_keys=("nonexistent.weight",)),
            "missing required tensor key 'nonexistent.weight'",
            "safetensors_recipe_digest missing tensor key refusal",
        )

        # Vector save/load round-trip (with v_post orthogonal to h_post).
        v_post = torch.linspace(-1.0, 1.0, cv.POST_REFINER_DIM, dtype=torch.float32)
        v_post[0] = 0.0
        h_post = torch.zeros((1, cv.POST_REFINER_DIM), dtype=torch.float32)
        h_post[0, 0] = 1.0
        tensors_in = {
            "vector.post_refiner": v_post,
            "holds.post_refiner": h_post,
        }
        recipe_a = {
            "checkpoint": {"file": "minimax_h3_fl2va_int8_convrot.safetensors", "sha256": digest},
            "loras": [],
            "encoder": {"file": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "sha256": "abc123"},
        }
        meta_in = {
            "format": cv.FORMAT_VERSION,
            "name": "film_16mm_1974",
            "quality": "16mm colour film in 1974 against modern digital",
            "pairs": {
                "path": "prompt_bank/control_vectors/film_16mm_1974.toml",
                "sha256": "deadbeef",
                "n_pairs": 12,
                "n_holds": 1,
            },
            "recipe": recipe_a,
            "family": "fl2va",
            "measured_under": {"mode": "t2va", "frame": "scene", "prefix": "none", "pooling": "scene_text"},
            "points": {
                "post_refiner": {
                    "unit": "mean_pair_difference",
                    "raw_norm": float(torch.linalg.vector_norm(v_post).item()),
                    "median_row_norm": 42.5,
                }
            },
            "quality_report": {
                "mean_pairwise_cosine": 0.62,
                "split_half_cosine": 0.88,
                "per_pair_cosine": [0.61, 0.63],
            },
            "provenance": {
                "core_revision": "0123456",
                "pack_commit": "6bb1eaad",
                "created_utc": "2026-11-04T18:00:00Z",
                "made_by": "check_control_vectors",
            },
        }
        vec_path = tmp_dir / "film_16mm_1974__fl2va.safetensors"
        cv.save_vector(vec_path, tensors_in, meta_in)
        tensors_out, meta_out = cv.load_vector(vec_path)

        if "diff_span" not in cv.VALID_POOLING:
            errs.append(f"'diff_span' missing from cv.VALID_POOLING: {cv.VALID_POOLING}")
        diff_span_fname = cv.default_vector_filename("film_16mm_1974", "fl2va", pooling="diff_span")
        if diff_span_fname != "film_16mm_1974__fl2va__diff_span.safetensors":
            errs.append(f"unexpected default_vector_filename for diff_span: {diff_span_fname!r}")

        sidecar_md_path = vec_path.with_suffix(".md")
        if not sidecar_md_path.is_file():
            errs.append(f"save_vector did not write companion .md sidecar at {sidecar_md_path}")
        else:
            sidecar_md_text = sidecar_md_path.read_text(encoding="utf-8")
            for required_snippet in (
                "film_16mm_1974__fl2va.safetensors",
                "scene_text",
                "minimax_h3_fl2va_int8_convrot.safetensors",
                "Recommended ComfyUI `strength` range",
                "mean_pairwise_cosine",
                "split_half_cosine",
                "## How to Read These Scores",
            ):
                if required_snippet not in sidecar_md_text:
                    errs.append(f"sidecar .md missing {required_snippet!r}")

        if set(tensors_out.keys()) != set(tensors_in.keys()):
            errs.append(f"round-trip tensor keys {set(tensors_out.keys())} != {set(tensors_in.keys())}")
        for k in tensors_in:
            if not torch.equal(tensors_in[k], tensors_out[k]):
                errs.append(f"round-trip tensor {k!r} not bitwise equal")
        if meta_out != meta_in:
            errs.append(f"round-trip metadata mismatch: {meta_out} != {meta_in}")

        # Save/load validation refusals:
        # - non-float32 tensor at save and load
        bf16_path = tmp_dir / "bad_bf16.safetensors"
        errs += _expect_refusal(
            lambda: cv.save_vector(
                bf16_path, {"vector.post_refiner": v_post.to(torch.bfloat16)}, meta_in
            ),
            "dtype float32",
            "save_vector refusal: bf16 tensor",
        )
        save_file(
            {"vector.post_refiner": v_post.to(torch.bfloat16)},
            str(bf16_path),
            metadata={k: cv.json.dumps(v) for k, v in meta_in.items()},
        )
        errs += _expect_refusal(
            lambda: cv.load_vector(bf16_path),
            "dtype float32",
            "load_vector refusal: bf16 tensor on disk",
        )
        # - unknown format on load_vector
        bad_fmt_path = tmp_dir / "bad_fmt.safetensors"
        save_file(
            {"vector.post_refiner": v_post},
            str(bad_fmt_path),
            metadata={k: cv.json.dumps(v) for k, v in {**meta_in, "format": "h3-control-vector/99"}.items()},
        )
        errs += _expect_refusal(
            lambda: cv.load_vector(bad_fmt_path),
            "expected 'h3-control-vector/1'",
            "load_vector refusal: unknown format",
        )

        # - metadata sub-dict inner keys, values, and family format validation
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_pairs.safetensors",
                tensors_in,
                {**meta_in, "pairs": {"path": "x.toml"}},
            ),
            "metadata 'pairs' must be a dict with keys",
            "save_vector refusal: missing inner key in pairs",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_measured_keys.safetensors",
                tensors_in,
                {**meta_in, "measured_under": {"mode": "t2va"}},
            ),
            "metadata 'measured_under' must be a dict with keys",
            "save_vector refusal: missing inner key in measured_under",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_pooling.safetensors",
                tensors_in,
                {**meta_in, "measured_under": {**meta_in["measured_under"], "pooling": "bogus"}},
            ),
            "measured_under.pooling",
            "save_vector refusal: invalid measured_under.pooling",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_mode.safetensors",
                tensors_in,
                {**meta_in, "measured_under": {**meta_in["measured_under"], "mode": "zzz"}},
            ),
            "measured_under.mode",
            "save_vector refusal: invalid measured_under.mode",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_points.safetensors",
                tensors_in,
                {**meta_in, "points": {"post_refiner": {}}},
            ),
            "points['post_refiner'] must be a dict with",
            "save_vector refusal: missing inner keys in points.post_refiner",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_qr_nan.safetensors",
                tensors_in,
                {**meta_in, "quality_report": {**meta_in["quality_report"], "mean_pairwise_cosine": float("nan")}},
            ),
            "finite float",
            "save_vector refusal: NaN mean_pairwise_cosine",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_qr_ppc_nan.safetensors",
                tensors_in,
                {**meta_in, "quality_report": {**meta_in["quality_report"], "per_pair_cosine": [float("nan")]}},
            ),
            "finite floats",
            "save_vector refusal: NaN in per_pair_cosine list",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_fam.safetensors",
                tensors_in,
                {**meta_in, "family": "custom:not_hex_12"},
            ),
            "metadata 'family' must be",
            "save_vector refusal: invalid custom family tag",
        )
        # 1-pair vector save/load round-trip with None mean_pairwise_cosine and split_half_cosine
        meta_1pair = {
            **meta_in,
            "name": "single_pair_sample",
            "pairs": {**meta_in["pairs"], "n_pairs": 1, "n_holds": 0},
            "quality_report": {
                "mean_pairwise_cosine": None,
                "split_half_cosine": None,
                "per_pair_cosine": [1.0],
            },
        }
        vec_1pair_path = tmp_dir / "single_pair_sample__fl2va.safetensors"
        cv.save_vector(vec_1pair_path, {"vector.post_refiner": v_post}, meta_1pair)
        _, meta_1pair_out = cv.load_vector(vec_1pair_path)
        if (
            meta_1pair_out["quality_report"]["mean_pairwise_cosine"] is not None
            or meta_1pair_out["quality_report"]["split_half_cosine"] is not None
        ):
            errs.append(f"1-pair save/load round-trip lost None cosines: {meta_1pair_out['quality_report']}")
        if "n/a (1 pair)" not in vec_1pair_path.with_suffix(".md").read_text(encoding="utf-8"):
            errs.append("1-pair sidecar .md did not format None cosines as 'n/a (1 pair)'")
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_2pair_none_cos.safetensors",
                {"vector.post_refiner": v_post},
                {
                    **meta_in,
                    "pairs": {**meta_in["pairs"], "n_pairs": 2, "n_holds": 0},
                    "quality_report": {
                        "mean_pairwise_cosine": None,
                        "split_half_cosine": 0.5,
                        "per_pair_cosine": [1.0, 1.0],
                    },
                },
            ),
            "when n_pairs >= 2",
            "save_vector refusal: None mean_pairwise_cosine when n_pairs >= 2",
        )

        # - tensor validation: non-orthonormal holds, unprojected vector vs holds, unknown key, valid llm.<layer>
        h_not_ortho = torch.zeros((2, cv.POST_REFINER_DIM), dtype=torch.float32)
        h_not_ortho[0, 0] = 2.0
        h_not_ortho[1, 1] = 1.0
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_holds_ortho.safetensors",
                {"vector.post_refiner": v_post, "holds.post_refiner": h_not_ortho},
                meta_in,
            ),
            "not orthonormal",
            "save_vector refusal: non-orthonormal holds.post_refiner",
        )
        v_not_proj = v_post.clone()
        v_not_proj[0] = 1.0  # h_post[0, 0] == 1.0 -> non-zero dot product
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_vec_proj.safetensors",
                {"vector.post_refiner": v_not_proj, "holds.post_refiner": h_post},
                meta_in,
            ),
            "not orthogonal to 'holds.post_refiner'",
            "save_vector refusal: vector.post_refiner not orthogonal to holds.post_refiner",
        )
        vr_orth = torch.zeros((1, cv.POST_REFINER_DIM), dtype=torch.float32)
        vr_orth[0, 1] = 1.0
        vr_leak = torch.zeros((1, cv.POST_REFINER_DIM), dtype=torch.float32)
        vr_leak[0, 0] = 1.0  # aligned with h_post[0, 0] == 1.0
        diag_1 = torch.tensor([0.8], dtype=torch.float32)
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_erasure_vr_hold.safetensors",
                {
                    "vector.post_refiner": v_post,
                    "holds.post_refiner": h_post,
                    "erasure.mu_d": v_post,
                    "erasure.vr": vr_leak,
                    "erasure.diag": diag_1,
                },
                meta_in,
            ),
            "tensor 'erasure.vr' is not orthogonal to 'holds.post_refiner'",
            "save_vector refusal: erasure.vr not orthogonal to holds.post_refiner",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_erasure_mud_hold.safetensors",
                {
                    "vector.post_refiner": v_post,
                    "holds.post_refiner": h_post,
                    "erasure.mu_d": v_not_proj,
                    "erasure.vr": vr_orth,
                    "erasure.diag": diag_1,
                },
                meta_in,
            ),
            "tensor 'erasure.mu_d' is not orthogonal to 'holds.post_refiner'",
            "save_vector refusal: erasure.mu_d not orthogonal to holds.post_refiner",
        )
        errs += _expect_refusal(
            lambda: cv.save_vector(
                tmp_dir / "bad_holds_enc.safetensors",
                {"vector.post_refiner": v_post, "holds.encoder": torch.zeros((1, cv.ENCODER_DIM), dtype=torch.float32)},
                meta_in,
            ),
            "unknown control vector tensor key 'holds.encoder'",
            "save_vector refusal: unknown tensor key holds.encoder",
        )
        llm_path = tmp_dir / "valid_llm.safetensors"
        cv.save_vector(
            llm_path,
            {"vector.post_refiner": v_post, "vector.llm.25": torch.ones((cv.ENCODER_DIM,), dtype=torch.float32)},
            meta_in,
        )
        t_llm, _ = cv.load_vector(llm_path)
        if "vector.llm.25" not in t_llm or tuple(t_llm["vector.llm.25"].shape) != (cv.ENCODER_DIM,):
            errs.append("save_vector/load_vector failed on valid vector.llm.25 (5120-d) key")

        # Compatibility checks:
        # 1. Exact match -> 0 warnings
        warns = cv.check_vector_compatibility(
            meta_out, loaded_family="fl2va", loaded_recipe=recipe_a, loaded_prefix="none"
        )
        if warns:
            errs.append(f"unexpected compatibility warnings on exact match: {warns}")

        # 2. Cross-video {fl2va, ref2va} -> advisory warning even with allow_recipe_mismatch=False;
        # h3_image and fasth3 -> hard refusal even with allow_recipe_mismatch=True.
        warns_cross_video = cv.check_vector_compatibility(
            meta_out,
            loaded_family="ref2va",
            loaded_recipe=recipe_a,
            allow_recipe_mismatch=False,
        )
        if (
            len(warns_cross_video) != 1
            or "video family 'fl2va'" not in warns_cross_video[0]
            or "'ref2va'" not in warns_cross_video[0]
        ):
            errs.append(f"expected 1 cross-video advisory warning (fl2va -> ref2va), got {warns_cross_video}")
        for bad_fam in ("h3_image", "fasth3"):
            errs += _expect_refusal(
                lambda lf=bad_fam: cv.check_vector_compatibility(
                    meta_out,
                    loaded_family=lf,
                    loaded_recipe=recipe_a,
                    allow_recipe_mismatch=True,
                ),
                f"cannot apply to loaded model of family {bad_fam!r}",
                f"compatibility refusal: fl2va vector on loaded_family={bad_fam}",
            )
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                {**meta_out, "family": "h3_image"},
                loaded_family="fl2va",
                loaded_recipe=recipe_a,
                allow_recipe_mismatch=True,
            ),
            "cannot apply to loaded model of family 'fl2va'",
            "compatibility refusal: h3_image vector on loaded_family=fl2va",
        )

        # 3. Checkpoint mismatch -> refuses by default, warns when allow_recipe_mismatch=True
        recipe_ckpt_b = {
            **recipe_a,
            "checkpoint": {"file": "other_fl2va.safetensors", "sha256": "0000"},
        }
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                meta_out, loaded_family="fl2va", loaded_recipe=recipe_ckpt_b, allow_recipe_mismatch=False
            ),
            "recipe checkpoint",
            "compatibility refusal: different checkpoint",
        )
        warns_ckpt = cv.check_vector_compatibility(
            meta_out, loaded_family="fl2va", loaded_recipe=recipe_ckpt_b, allow_recipe_mismatch=True
        )
        if len(warns_ckpt) != 1 or "recipe checkpoint" not in warns_ckpt[0].lower():
            errs.append(f"expected 1 checkpoint warning when allow_recipe_mismatch=True, got {warns_ckpt}")

        # 4. LoRA mismatch -> refuses by default, warns when allow_recipe_mismatch=True
        recipe_lora_b = {
            **recipe_a,
            "loras": [{"file": "pika.safetensors", "sha256": "111", "strength": 1.0, "applied": "branch"}],
        }
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                meta_out, loaded_family="fl2va", loaded_recipe=recipe_lora_b, allow_recipe_mismatch=False
            ),
            "recipe lora set",
            "compatibility refusal: different LoRA set",
        )
        warns_lora = cv.check_vector_compatibility(
            meta_out, loaded_family="fl2va", loaded_recipe=recipe_lora_b, allow_recipe_mismatch=True
        )
        if len(warns_lora) != 1 or "lora set" not in warns_lora[0].lower():
            errs.append(f"expected 1 LoRA warning when allow_recipe_mismatch=True, got {warns_lora}")

        # 4b. Same-family Pika H3 Flex LoRA variants (e.g. svd995_bf16 vs comfy_bf16 at same strength)
        # emit an advisory warning instead of a hard refusal when allow_recipe_mismatch=False.
        meta_pika_svd = {
            **meta_out,
            "recipe": {
                **recipe_a,
                "loras": [
                    {
                        "file": "pika_h3_flex_fl2va_svd995_bf16.safetensors",
                        "sha256": "aaaa",
                        "strength": 1.0,
                        "applied": "branch",
                    }
                ],
            },
        }
        recipe_pika_comfy = {
            **recipe_a,
            "loras": [
                {
                    "file": "pika_h3_flex_fl2va_comfy_bf16.safetensors",
                    "sha256": "bbbb",
                    "strength": 1.0,
                    "applied": "branch",
                }
            ],
        }
        warns_pika_variant = cv.check_vector_compatibility(
            meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_pika_comfy, allow_recipe_mismatch=False
        )
        if len(warns_pika_variant) != 1 or "lora set" not in warns_pika_variant[0].lower():
            errs.append(
                f"expected 1 same-family Pika variant advisory warning when allow_recipe_mismatch=False, got {warns_pika_variant}"
            )
        # Verify Kijai's actual v1_avg_rank_*_bf16 filename and full-refiner branch:... applied string pass,
        # while partial applied strings that exclude token_refiner (blocks=0-24 or modules=mlp only) refuse.
        recipe_pika_kijai_windowed = {
            **recipe_a,
            "loras": [
                {
                    "file": "pika_h3_flex_fl2va_v1_avg_rank_56_bf16.safetensors",
                    "sha256": "cccc",
                    "strength": 1.0,
                    "applied": "branch:modules=no adaln,blocks=refiner,0-24,window=0-0.8",
                }
            ],
        }
        warns_pika_kijai = cv.check_vector_compatibility(
            meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_pika_kijai_windowed, allow_recipe_mismatch=False
        )
        if len(warns_pika_kijai) != 1 or "lora set" not in warns_pika_kijai[0].lower():
            errs.append(
                f"expected Kijai v1_avg_rank_56_bf16 with blocks=refiner,0-24 to pass as same-family variant, got {warns_pika_kijai}"
            )
        recipe_pika_no_refiner = {
            **recipe_a,
            "loras": [
                {
                    "file": "pika_h3_flex_fl2va_svd995_bf16.safetensors",
                    "sha256": "aaaa",
                    "strength": 1.0,
                    "applied": "branch:modules=all,blocks=0-24,window=0-1",
                }
            ],
        }
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_pika_no_refiner, allow_recipe_mismatch=False
            ),
            "recipe lora set",
            "compatibility refusal: Pika LoRA applied with blocks=0-24 (excluding token_refiner)",
        )
        recipe_pika_mlp_only = {
            **recipe_a,
            "loras": [
                {
                    "file": "pika_h3_flex_fl2va_svd995_bf16.safetensors",
                    "sha256": "aaaa",
                    "strength": 1.0,
                    "applied": "branch:modules=mlp only,blocks=all,window=0-1",
                }
            ],
        }
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_pika_mlp_only, allow_recipe_mismatch=False
            ),
            "recipe lora set",
            "compatibility refusal: Pika LoRA applied with modules=mlp only (partial token_refiner)",
        )

        # 4c. Same-family J-Lens synthesized vector (provenance.made_by == "j_lens.words") applied to a
        # different LoRA set emits an advisory warning (and never raises NameError on cur_family).
        meta_jlens = {
            **meta_out,
            "provenance": {
                **meta_out.get("provenance", {}),
                "made_by": "j_lens.words",
            },
        }
        warns_jlens_lora = cv.check_vector_compatibility(
            meta_jlens, loaded_family="fl2va", loaded_recipe=recipe_lora_b, allow_recipe_mismatch=False
        )
        if len(warns_jlens_lora) != 1 or "lora set" not in warns_jlens_lora[0].lower():
            errs.append(
                f"expected 1 advisory warning for same-family j_lens.words vector on different LoRA set, got {warns_jlens_lora}"
            )

        # 4d. Same-family fl2va vector applied to PrunaAI P-H3-Image (standalone p-h3-image_int8_convrot.safetensors
        # or unet_fl2va + p-h3-image_lora_bf16.safetensors) emits an advisory warning when allow_recipe_mismatch=False,
        # while a partial P-H3-Image LoRA that excludes token_refiner still refuses.
        recipe_ph3_standalone = {
            **recipe_a,
            "checkpoint": {"file": "p-h3-image_int8_convrot.safetensors", "sha256": "dddd"},
            "loras": [],
        }
        warns_ph3_ckpt = cv.check_vector_compatibility(
            meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_ph3_standalone, allow_recipe_mismatch=False
        )
        if not warns_ph3_ckpt or not any("recipe checkpoint" in w.lower() for w in warns_ph3_ckpt):
            errs.append(
                f"expected advisory warning when applying fl2va vector to p-h3-image_int8_convrot.safetensors, got {warns_ph3_ckpt}"
            )
        recipe_ph3_lora = {
            **recipe_a,
            "loras": [
                {
                    "file": "p-h3-image_lora_bf16.safetensors",
                    "sha256": "eeee",
                    "strength": 1.0,
                    "applied": "branch:modules=all,blocks=all,window=0-1",
                }
            ],
        }
        warns_ph3_lora = cv.check_vector_compatibility(
            meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_ph3_lora, allow_recipe_mismatch=False
        )
        if len(warns_ph3_lora) != 1 or "lora set" not in warns_ph3_lora[0].lower():
            errs.append(
                f"expected 1 advisory warning when applying fl2va vector to p-h3-image_lora_bf16.safetensors, got {warns_ph3_lora}"
            )
        recipe_ph3_lora_no_refiner = {
            **recipe_a,
            "loras": [
                {
                    "file": "p-h3-image_lora_bf16.safetensors",
                    "sha256": "eeee",
                    "strength": 1.0,
                    "applied": "branch:modules=all,blocks=0-24,window=0-1",
                }
            ],
        }
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_ph3_lora_no_refiner, allow_recipe_mismatch=False
            ),
            "recipe lora set",
            "compatibility refusal: p-h3-image_lora_bf16 applied with blocks=0-24 (excluding token_refiner)",
        )

        # 4e. Same-family video recipe compatibility: base (loras=[]) <-> Pika H3 Flex (fl2va & ref2va)
        # <-> ref2va Guide Video Edit (pika_ref2va + minimax_h3_vfx_edit_v1.0_r128_ffp.safetensors),
        # and same-family checkpoint quantization variants (pruned_int8_convrot vs bf16), while
        # non-unit LoRA strength (0.5) still refuses when allow_recipe_mismatch=False.
        warns_pika_on_base = cv.check_vector_compatibility(
            meta_pika_svd, loaded_family="fl2va", loaded_recipe=recipe_a, allow_recipe_mismatch=False
        )
        if len(warns_pika_on_base) != 1 or "lora set" not in warns_pika_on_base[0].lower():
            errs.append(
                f"expected 1 advisory warning when applying Pika fl2va vector to base fl2va model (loras=[]), got {warns_pika_on_base}"
            )
        warns_base_on_pika = cv.check_vector_compatibility(
            meta_out, loaded_family="fl2va", loaded_recipe=recipe_pika_comfy, allow_recipe_mismatch=False
        )
        if len(warns_base_on_pika) != 1 or "lora set" not in warns_base_on_pika[0].lower():
            errs.append(
                f"expected 1 advisory warning when applying base fl2va vector (loras=[]) to Pika fl2va model, got {warns_base_on_pika}"
            )
        meta_ref2va_pika = {
            **meta_out,
            "family": "ref2va",
            "recipe": {
                **recipe_a,
                "checkpoint": {"file": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "sha256": "r111"},
                "loras": [
                    {
                        "file": "pika_h3_flex_ref2va_svd995_bf16.safetensors",
                        "sha256": "r222",
                        "strength": 1.0,
                        "applied": "branch",
                    }
                ],
            },
        }
        recipe_ref2va_guide_edit = {
            **recipe_a,
            "checkpoint": {"file": "minimax_h3_ref2va_bf16.safetensors", "sha256": "r333"},
            "loras": [
                {
                    "file": "pika_h3_flex_ref2va_svd995_bf16.safetensors",
                    "sha256": "r222",
                    "strength": 1.0,
                    "applied": "branch:modules=all,blocks=all,window=0-1",
                },
                {
                    "file": "minimax_h3_vfx_edit_v1.0_r128_ffp.safetensors",
                    "sha256": "r444",
                    "strength": 1.0,
                    "applied": "branch:modules=all,blocks=all,window=0-1",
                },
            ],
        }
        warns_ref2va_guide = cv.check_vector_compatibility(
            meta_ref2va_pika, loaded_family="ref2va", loaded_recipe=recipe_ref2va_guide_edit, allow_recipe_mismatch=False
        )
        if len(warns_ref2va_guide) != 2 or not any("checkpoint" in w.lower() for w in warns_ref2va_guide) or not any("lora set" in w.lower() for w in warns_ref2va_guide):
            errs.append(
                f"expected 2 advisory warnings (checkpoint + LoRA set) for ref2va Pika vector on ref2va Guide Video Edit model, got {warns_ref2va_guide}"
            )
        recipe_pika_half_strength = {
            **recipe_a,
            "loras": [
                {
                    "file": "pika_h3_flex_fl2va_svd995_bf16.safetensors",
                    "sha256": "aaaa",
                    "strength": 0.5,
                    "applied": "branch",
                }
            ],
        }
        # Cross-video standard Pika recipes (fl2va vector <-> ref2va model) warn without refusing,
        # while a partial-refiner LoRA across {fl2va, ref2va} still refuses when allow_recipe_mismatch=False.
        meta_fl2va_pika = {
            **meta_pika_svd,
            "family": "fl2va",
            "recipe": {
                **recipe_a,
                "checkpoint": {"file": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "sha256": "f111"},
                "loras": meta_pika_svd["recipe"]["loras"],
            },
        }
        recipe_ref2va_pika = {
            **recipe_a,
            "checkpoint": {"file": "minimax_h3_ref2va_pruned_int8_convrot.safetensors", "sha256": "r111"},
            "loras": meta_ref2va_pika["recipe"]["loras"],
        }
        warns_cross_pika = cv.check_vector_compatibility(
            meta_fl2va_pika, loaded_family="ref2va", loaded_recipe=recipe_ref2va_pika, allow_recipe_mismatch=False
        )
        if (
            len(warns_cross_pika) != 3
            or not any("video family 'fl2va'" in w for w in warns_cross_pika)
            or not any("checkpoint" in w.lower() for w in warns_cross_pika)
            or not any("lora set" in w.lower() for w in warns_cross_pika)
        ):
            errs.append(
                f"expected 3 advisory warnings (family + checkpoint + LoRA set) for cross-video Pika fl2va -> ref2va, got {warns_cross_pika}"
            )
        recipe_ref2va_partial_pika = {
            **recipe_ref2va_pika,
            "loras": [
                {
                    "file": "pika_h3_flex_ref2va_svd995_bf16.safetensors",
                    "sha256": "r222",
                    "strength": 1.0,
                    "applied": "branch:modules=all,blocks=0-24,window=0-1",
                }
            ],
        }
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                meta_fl2va_pika, loaded_family="ref2va", loaded_recipe=recipe_ref2va_partial_pika, allow_recipe_mismatch=False
            ),
            "recipe checkpoint",
            "compatibility refusal: cross-video fl2va -> ref2va Pika LoRA excluding token_refiner blocks checkpoint+recipe parity",
        )
        warns_half_strength = cv.check_vector_compatibility(
            meta_out, loaded_family="fl2va", loaded_recipe=recipe_pika_half_strength, allow_recipe_mismatch=False
        )
        if len(warns_half_strength) != 1 or "lora set" not in warns_half_strength[0].lower():
            errs.append(
                f"expected 1 advisory warning for non-unit strength (0.5) Pika LoRA vs base model, got {warns_half_strength}"
            )

        # 5. Prefix mismatch -> reported in warnings, never refused
        warns_prefix = cv.check_vector_compatibility(
            meta_out,
            loaded_family="fl2va",
            loaded_recipe=recipe_a,
            loaded_prefix={"references_sha256": "9999"},
        )
        if len(warns_prefix) != 1 or "measured under prefix" not in warns_prefix[0].lower():
            errs.append(f"expected 1 prefix warning, got {warns_prefix}")

        # 6. Unknown format refusal, non-Mapping loaded_recipe refusal, and loaded_recipe=None refusal
        bad_meta = {**meta_out, "format": "h3-control-vector/99"}
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(bad_meta, loaded_family="fl2va"),
            "expected 'h3-control-vector/1'",
            "compatibility refusal: unknown format",
        )
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(meta_out, loaded_family="fl2va", loaded_recipe=["bad"]),  # type: ignore[arg-type]
            "loaded_recipe must be a mapping",
            "compatibility refusal: non-Mapping loaded_recipe",
        )
        errs += _expect_refusal(
            lambda: cv.check_vector_compatibility(
                meta_out, loaded_family="fl2va", loaded_recipe=None, allow_recipe_mismatch=False
            ),
            "loaded_recipe is required",
            "compatibility refusal: loaded_recipe=None when allow_recipe_mismatch=False",
        )
    return errs


def check_apply_post_refiner_invariants() -> list[str]:
    errs: list[str] = []
    B, L, D = 1, 12, cv.POST_REFINER_DIM
    gen = torch.Generator().manual_seed(42)
    context = torch.randn((B, L, D), generator=gen, dtype=torch.bfloat16)
    tags = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    vec = torch.ones((D,), dtype=torch.float32) * 0.5

    # 1. Strength 0 reproduces unhooked context bitwise (even when context contains NaN).
    out_zero = cv.apply_post_refiner(context, tags, [(vec, 0.0)])
    if not torch.equal(out_zero, context):
        errs.append("apply_post_refiner at strength 0 did not reproduce context bitwise")
    ctx_nan = context.clone()
    ctx_nan[0, 5, 0] = float("nan")
    out_zero_nan = cv.apply_post_refiner(ctx_nan, tags, [(vec, 0.0)])
    if out_zero_nan.data_ptr() != ctx_nan.data_ptr():
        errs.append("apply_post_refiner at strength 0 did not return context unchanged when context had NaN")

    # 2. Non-zero strength leaves masked-off (tag 0 vision) rows bitwise unchanged and preserves L.
    out_pos = cv.apply_post_refiner(context, tags, [(vec, 1.5), (vec, -0.5)])
    if out_pos.shape != (B, L, D):
        errs.append(f"apply_post_refiner changed shape from {(B, L, D)} to {tuple(out_pos.shape)}")
    if not torch.equal(out_pos[:, :4, :], context[:, :4, :]):
        errs.append("apply_post_refiner mutated tag==0 vision rows")
    expected_text = context[:, 4:, :] + vec.to(dtype=context.dtype)
    if not torch.equal(out_pos[:, 4:, :], expected_text):
        errs.append("apply_post_refiner did not add expected shift on tag==1 rows")

    # 3. Custom span mask (even if True on vision index 0) leaves vision rows and unmasked text rows bitwise unchanged.
    custom_mask = torch.zeros(L, dtype=torch.bool)
    custom_mask[0] = True
    custom_mask[6:9] = True
    out_custom = cv.apply_post_refiner(context, tags, [(vec, 2.0)], mask=custom_mask)
    expected_unmodified = torch.ones(L, dtype=torch.bool)
    expected_unmodified[6:9] = False
    if not torch.equal(out_custom[:, expected_unmodified, :], context[:, expected_unmodified, :]):
        errs.append("apply_post_refiner mutated vision row 0 or unmasked rows under custom_mask")

    # 4. Refusals on wrong mask shape, non-finite vector, and non-finite steered context rows (while unsteered vision NaN is allowed).
    errs += _expect_refusal(
        lambda: cv.apply_post_refiner(context, tags, [(vec, 1.0)], mask=torch.ones(L - 1, dtype=torch.bool)),
        "mask shape",
        "apply_post_refiner refusal: wrong mask shape",
    )
    bad_vec = vec.clone()
    bad_vec[0] = float("nan")
    errs += _expect_refusal(
        lambda: cv.apply_post_refiner(context, tags, [(bad_vec, 1.0)]),
        "non-finite",
        "apply_post_refiner refusal: NaN vector",
    )
    errs += _expect_refusal(
        lambda: cv.apply_post_refiner(ctx_nan, tags, [(vec, 1.0)]),
        "context contains non-finite values in steered rows",
        "apply_post_refiner refusal: NaN in steered text row at strength 1.0",
    )
    ctx_vis_nan = context.clone()
    ctx_vis_nan[0, 0, 0] = float("nan")
    out_vis_nan = cv.apply_post_refiner(ctx_vis_nan, tags, [(vec, 1.0)])
    if not torch.isnan(out_vis_nan[0, 0, 0]) or not torch.equal(out_vis_nan[:, 4:, :], context[:, 4:, :] + vec.to(dtype=context.dtype)):
        errs.append("apply_post_refiner failed when NaN was only in unsteered tag==0 vision row")

    # 5. mask_vision=False (MAINodes-style unmasked ablation) shifts vision rows too.
    out_unmasked = cv.apply_post_refiner(context, tags, [(vec, 1.0)], mask_vision=False)
    expected_all = context + vec.to(dtype=context.dtype)
    if not torch.equal(out_unmasked, expected_all):
        errs.append("apply_post_refiner(mask_vision=False) did not shift all rows")

    # 6. row_norm_census, channel_census, and meter_score invariants.
    rc = cv.row_norm_census(context[0], tags[0])
    if rc["row0_to_median_ratio"] <= 0 or rc["median_row_norm"] <= 0:
        errs.append(f"unexpected row_norm_census: {rc}")
    cc = cv.channel_census(vec)
    if abs(cc["top1_energy_share"] - (1.0 / D)) > 1e-5:
        errs.append(f"unexpected uniform channel_census top1_energy_share: {cc}")
    ms = cv.meter_score(context[0], vec, mask=(tags[0] == 1))
    req_ms_keys = {
        "projection_units",
        "z_score",
        "signed_projection",
        "cosine",
        "mean_cosine",
        "max_token_cosine",
        "p90_token_cosine",
        "p90_cosine",
        "per_token_cosines",
        "top_coupled_tokens",
    }
    if not req_ms_keys.issubset(ms.keys()) or len(ms["per_token_cosines"]) != L:
        errs.append(f"unexpected meter_score output or missing per-token keys: {ms.keys()}")
    errs += _expect_refusal(
        lambda: cv._apply_holds_to_shift64(
            vec.to(dtype=torch.float64),
            [(vec, 2.5)],
            device=vec.device,
        ),
        "hold alpha must be finite and in [0.0, 2.0]",
        "_apply_holds_to_shift64 refusal on hold_alpha > 2.0",
    )

    # 7. Apply-time modes: project_out and amplify exact algebra on float32 synthetic tensors.
    v_dir = torch.zeros(D, dtype=torch.float32)
    v_dir[0] = 3.0
    v_dir[1] = 4.0  # ||v_dir|| = 5.0, v_hat = (0.6, 0.8, 0, ...)
    v_hat = v_dir / 5.0
    ortho = torch.zeros(D, dtype=torch.float32)
    ortho[2] = 7.0
    ctx_f32 = torch.zeros((1, L, D), dtype=torch.float32)
    ctx_f32[0, :4, :] = 9.0  # vision rows
    ctx_f32[0, 4:, :] = 2.0 * v_dir + ortho  # projection along v_hat is 2.0 * 5.0 = 10.0

    # project_out at s=1.0 removes the component along v_dir completely and leaves ortho untouched
    out_proj1 = cv.apply_post_refiner(ctx_f32, tags, [(v_dir, 1.0, "project_out")])
    if not torch.equal(out_proj1[:, :4, :], ctx_f32[:, :4, :]):
        errs.append("apply_post_refiner(mode='project_out') mutated vision rows")
    residual_dot = float((out_proj1[0, 4:, :].to(torch.float64) @ v_hat.to(torch.float64)).abs().max().item())
    if residual_dot > 1e-6:
        errs.append(f"apply_post_refiner(mode='project_out', s=1.0) left component along v: max_dot={residual_dot}")
    if not torch.allclose(out_proj1[0, 4:, :], ortho.unsqueeze(0).expand(L - 4, D), atol=1e-6):
        errs.append("apply_post_refiner(mode='project_out', s=1.0) altered orthogonal component")

    # amplify at s=0.5 scales only the existing component along v_dir by (1 + 0.5) = 1.5
    out_amp = cv.apply_post_refiner(ctx_f32, tags, [(v_dir, 0.5, "amplify")])
    if not torch.equal(out_amp[:, :4, :], ctx_f32[:, :4, :]):
        errs.append("apply_post_refiner(mode='amplify') mutated vision rows")
    expected_amp = 3.0 * v_dir + ortho
    if not torch.allclose(out_amp[0, 4:, :], expected_amp.unsqueeze(0).expand(L - 4, D), atol=1e-6):
        errs.append("apply_post_refiner(mode='amplify', s=0.5) did not scale component along v by 1.5 while preserving ortho")

    # strength 0 is still bitwise identity for project_out and amplify
    for m_name in ("project_out", "amplify", "add_norm_matched"):
        out_m0 = cv.apply_post_refiner(ctx_f32, tags, [(v_dir, 0.0, m_name)])
        if out_m0.data_ptr() != ctx_f32.data_ptr():
            errs.append(f"apply_post_refiner(mode={m_name!r}, s=0.0) did not return context unchanged")

    # 8. Norm-matched mode ('add_norm_matched' or scale_mode='norm_matched'):
    # v_dir has norm 5.0; in norm_matched mode, s=1.0 adds (67.5 / 5.0) * v_dir = 13.5 * v_dir.
    ctx_zeros = torch.zeros((1, L, D), dtype=torch.float32)
    out_nm_mode = cv.apply_post_refiner(ctx_zeros, tags, [(v_dir, 1.0, "add_norm_matched")])
    out_nm_scale = cv.apply_post_refiner(ctx_zeros, tags, [(v_dir, 1.0, "add")], scale_mode="norm_matched")
    expected_nm_row = (67.5 / 5.0) * v_dir
    if not torch.allclose(out_nm_mode, out_nm_scale, atol=1e-6):
        errs.append("apply_post_refiner mode='add_norm_matched' and scale_mode='norm_matched' differed")
    if not torch.allclose(out_nm_mode[0, 4:, :], expected_nm_row.unsqueeze(0).expand(L - 4, D), atol=1e-5):
        errs.append("apply_post_refiner norm_matched did not scale vector to NORM_MATCHED_TARGET (67.5)")

    # 9. Soft ridge hold projection project_out(..., alpha) and apply_post_refiner(mode='hold') + vector_interactions:
    v_steer = 2.0 * v_dir + ortho  # component along v_hat is 10.0, orthogonal component is ortho
    v_proj_half = cv.project_out(v_steer, v_dir.unsqueeze(0), alpha=0.5)
    if not torch.allclose(v_proj_half, 1.0 * v_dir + ortho, atol=1e-6):
        errs.append(f"project_out(alpha=0.5) did not attenuate component along basis by 50%: {v_proj_half[:4]}")
    v_proj_over = cv.project_out(v_steer, v_dir.unsqueeze(0), alpha=1.5)
    if not torch.allclose(v_proj_over, -1.0 * v_dir + ortho, atol=1e-6):
        errs.append(f"project_out(alpha=1.5) did not over-project component along basis: {v_proj_over[:4]}")
    errs += _expect_refusal(
        lambda: cv.project_out(v_steer, v_dir.unsqueeze(0), alpha=2.5),
        "alpha must be finite and in [0.0, 2.0]",
        "project_out refusal: alpha > 2.0",
    )

    # Standalone mode='hold' with no additive vector must leave context bitwise untouched (unlike 'project_out')
    out_hold_only = cv.apply_post_refiner(ctx_f32, tags, [(v_dir, 1.0, "hold")])
    if not torch.equal(out_hold_only, ctx_f32):
        errs.append("apply_post_refiner(mode='hold') with no 'add' vector modified base context")

    # Stacked ('add', v_steer, 1.0) + ('hold', v_dir, 1.0) adds only ortho to context, leaving ctx_f32's own v_dir component intact!
    out_add_plus_hold = cv.apply_post_refiner(
        ctx_f32,
        tags,
        [(v_steer, 1.0, "add"), (v_dir, 1.0, "hold")],
    )
    expected_add_hold = ctx_f32.clone()
    expected_add_hold[0, 4:, :] = ctx_f32[0, 4:, :] + ortho
    if not torch.allclose(out_add_plus_hold, expected_add_hold, atol=1e-6):
        errs.append("apply_post_refiner([('add', v_steer, 1.0), ('hold', v_dir, 1.0)]) did not project v_dir out of shift only")

    # Soft hold ('hold', v_dir, 0.5) removes 50% of v_dir from v_steer shift
    out_add_soft_hold = cv.apply_post_refiner(
        ctx_zeros,
        tags,
        [(v_steer, 1.0, "add"), (v_dir, 0.5, "hold")],
    )
    if not torch.allclose(
        out_add_soft_hold[0, 4:, :],
        (1.0 * v_dir + ortho).unsqueeze(0).expand(L - 4, D),
        atol=1e-6,
    ):
        errs.append("apply_post_refiner soft hold (s=0.5) did not remove 50% of hold component from additive shift")

    inter_stats = cv.vector_interactions([("v_steer", v_steer, 1.0), ("v_dir", v_dir, 1.0)])
    expected_inter_sq = 2.0 * float(torch.dot(v_steer, v_dir).item())
    if abs(inter_stats["total_interaction_sq"] - expected_inter_sq) > 1e-4 or len(inter_stats["pairs"]) != 1:
        errs.append(f"vector_interactions mismatch: {inter_stats} vs expected {expected_inter_sq}")

    errs += _expect_refusal(
        lambda: cv.apply_post_refiner(ctx_f32, tags, [(v_dir, 1.0, "bogus_mode")]),
        "mode must be one of",
        "apply_post_refiner refusal: unknown mode",
    )

    return errs


def check_runtime_nodes_arm_and_cli() -> list[str]:
    errs: list[str] = []
    import importlib.util
    import comfy.ldm.minimax.model as mm_mod
    from comfy.patcher_extension import WrappersMP
    import json
    import control_vector_nodes as cv_nodes
    if str(REPO / "workflows") not in sys.path:
        sys.path.insert(0, str(REPO / "workflows"))
    from workflows import build_workflows as bw

    spec_bcv = importlib.util.spec_from_file_location(
        "bench_control_vectors", REPO / "bench" / "control_vectors.py"
    )
    assert spec_bcv is not None and spec_bcv.loader is not None
    bench_cv = importlib.util.module_from_spec(spec_bcv)
    spec_bcv.loader.exec_module(bench_cv)

    # 1. Node schemas and registration in nodes.py + bench/node_id_manifest.json
    nodes_src = (REPO / "nodes.py").read_text(encoding="utf-8")
    manifest_data = json.loads((REPO / "bench" / "node_id_manifest.json").read_text(encoding="utf-8"))
    for cls, expected_id in (
        (cv_nodes.MiniMaxH3MakeControlVector, "MiniMaxH3MakeControlVector"),
        (cv_nodes.MiniMaxH3MakeMediaControlVector, "MiniMaxH3MakeMediaControlVector"),
        (cv_nodes.MiniMaxH3ApplyControlVectors, "MiniMaxH3ApplyControlVectors"),
        (cv_nodes.MiniMaxH3LayerNormMatch, "MiniMaxH3LayerNormMatch"),
        (cv_nodes.MiniMaxH3LoadControlVector, "MiniMaxH3LoadControlVector"),
        (cv_nodes.MiniMaxH3WordVector, "MiniMaxH3WordVector"),
        (cv_nodes.MiniMaxH3Steer, "MiniMaxH3Steer"),
        (cv_nodes.MiniMaxH3ReleaseReferences, "MiniMaxH3ReleaseReferences"),
    ):
        schema = cls.define_schema()
        if schema.node_id != expected_id:
            errs.append(f"schema.node_id={schema.node_id!r}, expected {expected_id!r}")
        if expected_id not in nodes_src or expected_id not in manifest_data:
            errs.append(f"{expected_id} missing from nodes.py or bench/node_id_manifest.json")
    apply_schema = cv_nodes.MiniMaxH3ApplyControlVectors.define_schema()
    if not apply_schema.is_deprecated or len(apply_schema.inputs) != 18:
        errs.append(
            f"MiniMaxH3ApplyControlVectors must be is_deprecated=True with 18 preserved inputs, "
            f"got is_deprecated={apply_schema.is_deprecated!r}, len(inputs)={len(apply_schema.inputs)}"
        )
    for new_cls in (
        cv_nodes.MiniMaxH3LoadControlVector,
        cv_nodes.MiniMaxH3WordVector,
        cv_nodes.MiniMaxH3Steer,
        cv_nodes.MiniMaxH3ReleaseReferences,
    ):
        if new_cls.define_schema().is_deprecated:
            errs.append(f"{new_cls.define_schema().node_id} should not be marked deprecated")

    # 2. Shipped prompt_bank/control_vectors/*.toml validation (when present)
    cv_bank_dir = REPO / "prompt_bank" / "control_vectors"
    if cv_bank_dir.is_dir():
        for toml_path in sorted(cv_bank_dir.glob("*.toml")):
            try:
                pf = cv.load_pairs(toml_path, bank_dir=REPO / "prompt_bank")
                if len(pf.pairs) < 4:
                    errs.append(f"{toml_path.name}: expected >= 4 pairs, got {len(pf.pairs)}")
            except Exception as exc:
                errs.append(f"{toml_path.name} failed load_pairs: {exc}")

    # 3. Mock ModelPatcher & DIFFUSION_MODEL runtime wrapper + recipe extraction
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_path = tmp / "mock_fl2va.safetensors"
        gen = torch.Generator().manual_seed(7)
        sd_tensors = {
            "condition_proj.weight": torch.randn(
                (cv.POST_REFINER_DIM, cv.ENCODER_DIM), generator=gen, dtype=torch.bfloat16
            ),
            "condition_proj.bias": torch.randn(
                (cv.POST_REFINER_DIM,), generator=gen, dtype=torch.bfloat16
            ),
            "token_refiner.final_norm.weight": torch.randn(
                (cv.POST_REFINER_DIM,), generator=gen, dtype=torch.bfloat16
            ),
        }
        save_file(sd_tensors, str(ckpt_path))
        fam = cv.detect_family(ckpt_path)

        class _MockDiffusionModel(mm_mod.MiniMaxH3Model):
            def __init__(self, with_tensors: bool = True):
                torch.nn.Module.__init__(self)
                if with_tensors:
                    self.condition_proj = SimpleNamespace(
                        weight=sd_tensors["condition_proj.weight"],
                        bias=sd_tensors["condition_proj.bias"],
                    )
                    self.token_refiner = SimpleNamespace(
                        final_norm=SimpleNamespace(
                            weight=sd_tensors["token_refiner.final_norm.weight"]
                        )
                    )
                self.last_context: torch.Tensor | None = None

            def run_step(self, x, timestep, context, transformer_options={}, **kwargs):
                self.last_context = context.clone()
                return x + context.mean()

        class _MockPatcher:
            def __init__(self, dm: _MockDiffusionModel, ckpt: Path | None):
                self.model = SimpleNamespace(diffusion_model=dm)
                self.cached_patcher_init = (
                    (None, (str(ckpt),), {}) if ckpt is not None else None
                )
                self.backup: dict[str, object] = {}
                self.model_options: dict[str, Any] = {"transformer_options": {}}
                self.wrappers: dict[Any, dict[str, list[Any]]] = {}

            def clone(self) -> "_MockPatcher":
                c = _MockPatcher(self.model.diffusion_model, None)
                c.cached_patcher_init = self.cached_patcher_init
                c.backup = dict(self.backup)
                c.model_options = {
                    "transformer_options": dict(
                        self.model_options.get("transformer_options", {})
                    )
                }
                c.wrappers = {
                    k: {wk: list(wv) for wk, wv in v.items()}
                    for k, v in self.wrappers.items()
                }
                return c

            def get_model_object(self, name: str) -> object:
                if name == "diffusion_model":
                    return self.model.diffusion_model
                raise KeyError(name)

            def invoke_diffusion_model(
                self, x, timestep, context, transformer_options={}, **kwargs
            ):
                dm_obj = self.model.diffusion_model
                w_list = [
                    fn
                    for fns in self.wrappers.get(WrappersMP.DIFFUSION_MODEL, {}).values()
                    for fn in fns
                ]
                if not w_list:
                    return dm_obj.run_step(x, timestep, context, transformer_options, **kwargs)

                def _call(idx: int, cx, ct, cctx, ctopts, **ckw):
                    if idx >= len(w_list):
                        return dm_obj.run_step(cx, ct, cctx, ctopts, **ckw)
                    return w_list[idx](
                        lambda nx, nt, nctx, ntopts, **nkw: _call(
                            idx + 1, nx, nt, nctx, ntopts, **nkw
                        ),
                        cx,
                        ct,
                        cctx,
                        ctopts,
                        **ckw,
                    )

                return _call(0, x, timestep, context, transformer_options, **kwargs)

        dm = _MockDiffusionModel(with_tensors=True)
        patcher_with_init = _MockPatcher(dm, ckpt_path)
        rec1 = cv_nodes.extract_model_recipe(patcher_with_init)
        if rec1["checkpoint"]["file"] != "mock_fl2va.safetensors":
            errs.append(f"unexpected extract_model_recipe with cached_patcher_init: {rec1}")

        # Fallback when cached_patcher_init is None (in-memory tensor hash fallback)
        patcher_no_init = _MockPatcher(dm, None)
        rec2 = cv_nodes.extract_model_recipe(patcher_no_init)
        if rec2["checkpoint"]["file"] != f"in_memory:{fam}":
            errs.append(f"unexpected extract_model_recipe fallback without cached_patcher_init: {rec2}")
        dm_alt = _MockDiffusionModel(with_tensors=True)
        dm_alt.condition_proj = SimpleNamespace(
            weight=dm.condition_proj.weight + 1.0,
            bias=dm.condition_proj.bias,
        )
        patcher_no_init_alt = _MockPatcher(dm_alt, None)
        rec2_alt = cv_nodes.extract_model_recipe(patcher_no_init_alt)
        if rec2_alt["checkpoint"]["sha256"] == rec2["checkpoint"]["sha256"]:
            errs.append("extract_model_recipe in-memory hash ignored tensor bytes")

        # Refusal when cached_patcher_init is None AND model lacks the 3 defining tensors
        empty_dm = _MockDiffusionModel(with_tensors=False)
        patcher_empty = _MockPatcher(empty_dm, None)
        errs += _expect_refusal(
            lambda: cv_nodes.extract_model_recipe(patcher_empty),
            "has no checkpoint path and is missing H3 text-path tensor",
            "extract_model_recipe refusal when both cached_patcher_init and tensors are absent",
        )

        # Save two valid post-refiner control vectors matching rec1 (0.75 + 0.75 = 1.5 tests bf16 rounding at 256.0)
        v_dir1 = torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32) * 0.75
        v_dir2 = torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32) * 0.75
        meta1: dict[str, Any] = {
            "format": cv.FORMAT_VERSION,
            "name": "test_v1",
            "quality": "test vector 1",
            "family": fam,
            "pairs": {
                "path": "prompt_bank/control_vectors/film_16mm_1974.toml",
                "sha256": "a" * 64,
                "n_pairs": 4,
                "n_holds": 0,
            },
            "recipe": rec1,
            "measured_under": {
                "mode": "t2va",
                "frame": "scene",
                "prefix": "none",
                "pooling": "scene_text",
            },
            "points": {
                "post_refiner": {
                    "unit": "mean_pair_difference",
                    "raw_norm": float(torch.linalg.vector_norm(v_dir1).item()),
                    "median_row_norm": 1.0,
                }
            },
            "quality_report": {
                "mean_pairwise_cosine": 0.9,
                "split_half_cosine": 0.92,
                "per_pair_cosine": [0.9, 0.9, 0.9, 0.9],
            },
            "provenance": {
                "core_revision": "test",
                "pack_commit": "test",
                "created_utc": "2026-11-04T00:00:00Z",
                "made_by": "check_control_vectors.py",
            },
        }
        v1_path = cv.save_vector(
            tmp / "test_v1.safetensors", {"vector.post_refiner": v_dir1}, meta1
        )
        meta2 = {**meta1, "name": "test_v2"}
        v2_path = cv.save_vector(
            tmp / "test_v2.safetensors", {"vector.post_refiner": v_dir2}, meta2
        )

        # Attach with strength 0 -> exact reproduction
        p_zero = cv_nodes.attach_control_vector(patcher_with_init, v1_path, strength=0.0)
        ctx_in = torch.randn((1, 6, cv.POST_REFINER_DIM), generator=gen, dtype=torch.bfloat16)
        ctx_in[0, 2, 0] = torch.tensor(256.0, dtype=torch.bfloat16)
        tags = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
        x_in = torch.zeros((1, 4), dtype=torch.bfloat16)
        t_in = torch.ones((1,), dtype=torch.bfloat16)
        import logging as _logging

        orig_propagate = cv_nodes.logger.propagate
        orig_level = cv_nodes.logger.level
        cv_nodes.logger.propagate = False
        cv_nodes.logger.setLevel(_logging.ERROR)
        p_zero.invoke_diffusion_model(
            x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
        )
        if not torch.equal(dm.last_context, ctx_in):
            errs.append("attach_control_vector at strength 0 altered refined context")

        # Stacking two attach_control_vector calls accumulates in float64 and preserves tag==0 vision rows
        p_stack1 = cv_nodes.attach_control_vector(
            patcher_with_init, v1_path, strength=1.0, mask="non_vision"
        )
        p_stack2 = cv_nodes.attach_control_vector(
            p_stack1, v2_path, strength=1.0, mask="non_vision"
        )
        p_stack2.invoke_diffusion_model(
            x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
        )
        got_ctx = dm.last_context
        if got_ctx is None or not torch.equal(got_ctx[:, :2, :], ctx_in[:, :2, :]):
            errs.append("stacked attach_control_vector mutated tag==0 vision rows")
        expected_shifted = cv.apply_post_refiner(
            ctx_in, tags, [(v_dir1, 1.0), (v_dir2, 1.0)], mask_vision=True
        )
        if got_ctx is None or not torch.equal(got_ctx, expected_shifted):
            errs.append("stacked attach_control_vector did not match single float64 accumulation")

        # Unmasked mode ('all_rows') shifts tag==0 vision rows too (E2.3 / MAINodes ablation),
        # and when minimax_payload has no text_token_tags, fallback tags are 1s (no false prefix warning).
        p_all = cv_nodes.attach_control_vector(
            patcher_with_init, v1_path, strength=1.0, mask="all_rows"
        )
        p_all.invoke_diffusion_model(
            x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
        )
        expected_all_rows = cv.apply_post_refiner(
            ctx_in, tags, [(v_dir1, 1.0)], mask_vision=False
        )
        if dm.last_context is None or not torch.equal(dm.last_context, expected_all_rows):
            errs.append("attach_control_vector(mask='all_rows') did not shift all rows")

        # Dialogue-aware inference masks ('scene_only' and 'after_dialogue') via _h3_span_masks on text_token_tags
        # rows 0..1 = vision, 2..3 = scene, 4..5 = dialogue (<d>...</d>) -> scene_only shifts only rows 2..3;
        # if row 5 is scene after dialogue (rows 0..1 vision, 2 scene, 3..4 dialogue, 5 scene), after_dialogue shifts only row 5.
        tags_dlg = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
        tags_dlg._h3_span_masks = {
            "vision": torch.tensor([True, True, False, False, False, False]),
            "label": torch.zeros(6, dtype=torch.bool),
            "timestamp": torch.zeros(6, dtype=torch.bool),
            "dialogue": torch.tensor([False, False, False, True, True, False]),
            "scene": torch.tensor([False, False, True, False, False, True]),
        }
        p_scene_only = cv_nodes.attach_control_vector(
            patcher_with_init, v1_path, strength=1.0, mask="scene_only"
        )
        p_scene_only.invoke_diffusion_model(
            x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags_dlg}
        )
        if (
            dm.last_context is None
            or not torch.equal(dm.last_context[:, [0, 1, 3, 4], :], ctx_in[:, [0, 1, 3, 4], :])
            or torch.equal(dm.last_context[:, [2, 5], :], ctx_in[:, [2, 5], :])
        ):
            errs.append("attach_control_vector(mask='scene_only') did not protect <d>...</d> dialogue rows 3..4 while steering scene rows 2, 5")

        # Verify mask='scene_only' works via explicit minimax_payload['h3_span_masks'] or model_conds kwarg h3_span_masks (even without tags._h3_span_masks)
        tags_bare = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
        p_scene_only.invoke_diffusion_model(
            x_in,
            t_in,
            ctx_in,
            minimax_payload={"text_token_tags": tags_bare},
            h3_span_masks=tags_dlg._h3_span_masks,
        )
        if (
            dm.last_context is None
            or not torch.equal(dm.last_context[:, [0, 1, 3, 4], :], ctx_in[:, [0, 1, 3, 4], :])
            or torch.equal(dm.last_context[:, [2, 5], :], ctx_in[:, [2, 5], :])
        ):
            errs.append("attach_control_vector(mask='scene_only') did not read model_conds kwarg h3_span_masks")

        # Verify mask='scene_only' refuses when neither h3_span_masks/_h3_span_masks nor prompt is present
        errs += _expect_refusal(
            lambda: p_scene_only.invoke_diffusion_model(
                x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags_bare}
            ),
            "uses mask='scene_only', which requires conditioning",
            "attach_control_vector(mask='scene_only') refusal when span masks and prompt are absent",
        )

        p_after_dlg = cv_nodes.attach_control_vector(
            patcher_with_init, v1_path, strength=1.0, mask="after_dialogue"
        )
        p_after_dlg.invoke_diffusion_model(
            x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags_dlg}
        )
        if (
            dm.last_context is None
            or not torch.equal(dm.last_context[:, :5, :], ctx_in[:, :5, :])
            or torch.equal(dm.last_context[:, 5:, :], ctx_in[:, 5:, :])
        ):
            errs.append("attach_control_vector(mask='after_dialogue') did not protect rows 0..4 up through final </d> while steering row 5")

        warn_msgs: list[str] = []

        class _WarnCapture(_logging.Handler):
            def emit(self, record):
                if record.levelno >= _logging.WARNING:
                    warn_msgs.append(record.getMessage())

        p_all_notag = cv_nodes.attach_control_vector(
            patcher_with_init, v1_path, strength=1.0, mask="all_rows"
        )
        wh = _WarnCapture()
        cv_nodes.logger.setLevel(_logging.WARNING)
        cv_nodes.logger.addHandler(wh)
        try:
            p_all_notag.invoke_diffusion_model(x_in, t_in, ctx_in, minimax_payload={})
        finally:
            cv_nodes.logger.removeHandler(wh)
            cv_nodes.logger.setLevel(_logging.ERROR)
        if warn_msgs:
            errs.append(f"mask='all_rows' no-tag fallback logged unexpected warning(s): {warn_msgs}")

        # Attach refusals: non-H3 model, bad mask, non-finite strength, missing post_refiner tensor,
        # 'none' returns a clone, validate_inputs rejects missing file, fingerprint_inputs & is_output_node
        non_h3_patcher = _MockPatcher(SimpleNamespace(), ckpt_path)
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(non_h3_patcher, "none"),
            "MiniMaxH3ApplyControlVectors requires a MiniMax H3 diffusion model",
            "attach_control_vector refusal on non-H3 diffusion model",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(patcher_with_init, v1_path, mask="bogus"),
            "mask must be one of",
            "attach_control_vector refusal on invalid mask",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(patcher_with_init, v1_path, strength=float("nan")),
            "strength must be finite",
            "attach_control_vector refusal on non-finite strength",
        )
        enc_only_dir = torch.zeros((cv.ENCODER_DIM,), dtype=torch.float32)
        enc_only_dir[0] = 1.0
        enc_only_meta = {
            **meta1,
            "name": "enc_only",
            "points": {
                "encoder": {
                    "unit": "median_row_norm",
                    "raw_norm": 1.0,
                    "median_row_norm": 1.0,
                    "row0_excluded": True,
                }
            },
        }
        enc_only_path = cv.save_vector(
            tmp / "enc_only.safetensors", {"vector.encoder": enc_only_dir}, enc_only_meta
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(patcher_with_init, enc_only_path),
            "has no 'vector.post_refiner' tensor",
            "attach_control_vector refusal when vector.post_refiner is absent",
        )
        p_none = cv_nodes.attach_control_vector(patcher_with_init, "none")
        if p_none is patcher_with_init:
            errs.append("attach_control_vector('none') returned input model instead of clone")
        val_missing = cv_nodes.MiniMaxH3ApplyControlVectors.validate_inputs(
            vector_name="missing_does_not_exist.safetensors"
        )
        if val_missing is True or "not found" not in str(val_missing):
            errs.append(f"MiniMaxH3ApplyControlVectors.validate_inputs accepted missing file: {val_missing!r}")
        if not cv_nodes.MiniMaxH3MakeControlVector.define_schema().is_output_node:
            errs.append("MiniMaxH3MakeControlVector schema must set is_output_node=True")
        fp_apply = cv_nodes.MiniMaxH3ApplyControlVectors.fingerprint_inputs(vector_name=str(v1_path))
        if not isinstance(fp_apply, tuple) or len(fp_apply) != 3:
            errs.append(f"MiniMaxH3ApplyControlVectors.fingerprint_inputs unexpected return: {fp_apply!r}")

        # Refusal on family mismatch in attach_control_vector (custom synthetic model rejects ref2va/h3_image),
        # while loaded video family 'fl2va' accepts 'ref2va' with an advisory warning and still rejects 'h3_image'.
        ref_meta = {**meta1, "family": "ref2va"}
        ref_v_path = cv.save_vector(
            tmp / "ref_fam.safetensors", {"vector.post_refiner": v_dir1}, ref_meta
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(patcher_with_init, ref_v_path, strength=1.0),
            "cannot apply to loaded model of family",
            "attach_control_vector refusal on custom family mismatch",
        )
        bad_meta = {**meta1, "family": "h3_image"}
        bad_v_path = cv.save_vector(
            tmp / "bad_fam.safetensors", {"vector.post_refiner": v_dir1}, bad_meta
        )
        orig_detect_family = cv_nodes._cv.detect_family
        cv_nodes._cv.detect_family = lambda _src: "fl2va"
        try:
            p_cross_video = cv_nodes.attach_control_vector(patcher_with_init, ref_v_path, strength=1.0)
            if not isinstance(p_cross_video, _MockPatcher):
                errs.append(f"attach_control_vector failed cross-video ref2va on fl2va: {type(p_cross_video)}")
            errs += _expect_refusal(
                lambda: cv_nodes.attach_control_vector(patcher_with_init, bad_v_path, strength=1.0),
                "cannot apply to loaded model of family 'fl2va'",
                "attach_control_vector refusal on non-video family mismatch (h3_image on fl2va)",
            )
        finally:
            cv_nodes._cv.detect_family = orig_detect_family

        # MiniMaxH3ApplyControlVectors.execute chained (explicit mode='add' matches expected_shifted)
        (p_node_1,) = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
            model=patcher_with_init,
            vector_name=str(v1_path),
            strength=1.0,
            mode="add",
            mask="non_vision",
            allow_recipe_mismatch=False,
        )
        (p_node_2,) = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
            model=p_node_1,
            vector_name=str(v2_path),
            strength=1.0,
            mode="add",
            mask="non_vision",
            allow_recipe_mismatch=False,
        )
        p_node_2.invoke_diffusion_model(
            x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
        )
        if dm.last_context is None or not torch.equal(dm.last_context, expected_shifted):
            errs.append("chained MiniMaxH3ApplyControlVectors.execute did not produce expected shifted context")

        # Verify stacked-norm warning fires once on overlapping rows >= STACK_SHIFT_WARN_NORM
        # and stays silent on disjoint masks (e.g., look_only vs description_only on ref2va)
        stack_warn_msgs: list[str] = []

        class _StackWarnCapture(_logging.Handler):
            def emit(self, record):
                msg = record.getMessage()
                if record.levelno >= _logging.WARNING and "stacked control vectors" in msg:
                    stack_warn_msgs.append(msg)

        tags_ref_stack = torch.tensor([[0, 1, 1, 1]], dtype=torch.long)
        look_m = torch.tensor([[False, True, False, False]])
        desc_m = torch.tensor([[False, False, True, True]])
        scene_m = look_m | desc_m
        tags_ref_stack._h3_span_masks = {  # type: ignore[attr-defined]
            "vision": torch.tensor([[True, False, False, False]]),
            "scene": torch.tensor([[False, True, True, True]]),
        }
        tags_ref_stack._h3_span_masks["scene"]._h3_look_mask = look_m  # type: ignore[attr-defined]
        tags_ref_stack._h3_span_masks["scene"]._h3_description_mask = desc_m  # type: ignore[attr-defined]
        tags_ref_stack._h3_span_masks["scene"]._h3_has_sections = True  # type: ignore[attr-defined]
        ctx_stack_in = torch.ones((1, 4, cv.POST_REFINER_DIM), dtype=torch.float32)

        sw_h = _StackWarnCapture()
        cv_nodes.logger.setLevel(_logging.WARNING)
        cv_nodes.logger.addHandler(sw_h)
        try:
            # Disjoint description_only + look_only at s=1.0 -> peak shift = 67.5 < STACK_SHIFT_WARN_NORM -> 0 warnings
            p_disjoint = cv_nodes.attach_control_vector(
                patcher_with_init, v1_path, strength=1.0, mode="add_norm_matched", mask="description_only"
            )
            p_disjoint = cv_nodes.attach_control_vector(
                p_disjoint, v2_path, strength=1.0, mode="add_norm_matched", mask="look_only"
            )
            p_disjoint.invoke_diffusion_model(
                x_in, t_in, ctx_stack_in, minimax_payload={"text_token_tags": tags_ref_stack}
            )
            if stack_warn_msgs:
                errs.append(f"disjoint description_only + look_only stack logged unexpected warning(s): {stack_warn_msgs}")

            # Overlapping scene_only + look_only at s=1.1 -> peak shift > STACK_SHIFT_WARN_NORM -> 1 warning (deduplicated)
            _ = scene_m
            stack_warn_msgs.clear()
            p_overlap = cv_nodes.attach_control_vector(
                patcher_with_init, v1_path, strength=1.1, mode="add_norm_matched", mask="scene_only"
            )
            p_overlap = cv_nodes.attach_control_vector(
                p_overlap, v2_path, strength=1.1, mode="add_norm_matched", mask="look_only"
            )
            p_overlap.invoke_diffusion_model(
                x_in, t_in, ctx_stack_in, minimax_payload={"text_token_tags": tags_ref_stack}
            )
            p_overlap.invoke_diffusion_model(
                x_in, t_in, ctx_stack_in, minimax_payload={"text_token_tags": tags_ref_stack}
            )
            if len(stack_warn_msgs) != 1 or "stacked control vectors" not in stack_warn_msgs[0]:
                errs.append(f"overlapping scene_only + look_only stack expected 1 deduplicated warning, got {stack_warn_msgs}")
        finally:
            cv_nodes.logger.removeHandler(sw_h)
            cv_nodes.logger.setLevel(_logging.ERROR)

        # Refusal when minimax_payload lacks text_token_tags and mask == 'non_vision'
        errs += _expect_refusal(
            lambda: p_node_1.invoke_diffusion_model(
                x_in, t_in, ctx_in, minimax_payload={}
            ),
            "missing 'text_token_tags'",
            "wrapper refusal when minimax_payload is missing text_token_tags under mask='non_vision'",
        )
        # Refusal when hold_words is passed with vector_name='none' and empty words:
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_init, "none", hold_words="warm, golden"
            ),
            "hold_words requires",
            "attach_control_vector refusal when hold_words is set with no vector_name or words",
        )
        val_hold_only = cv_nodes.MiniMaxH3ApplyControlVectors.validate_inputs(
            vector_name="none", words="", hold_words="warm, golden"
        )
        if not isinstance(val_hold_only, str) or "hold_words requires" not in val_hold_only:
            errs.append(f"validate_inputs did not refuse hold_words alone: {val_hold_only!r}")
        # Refusal when a mode='hold' node has a different mask than the preceding additive node:
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                p_node_1, str(v2_path), strength=1.0, mode="hold", mask="all_rows"
            ),
            "must share the same mask",
            "attach_control_vector refusal when mode='hold' has a different mask from preceding add node",
        )

        # In-memory model.patches (LoraLoaderModelOnly) and object_patches (MiniMaxH3LoRABranch) recipe detection
        patcher_with_lora = patcher_with_init.clone()
        patcher_with_lora.patches = {
            "diffusion_model.blocks.0.attn.weight": [(0.75, torch.ones((2, 2)))],
            "diffusion_model.blocks.1.attn.weight": [(0.50, torch.ones((2, 2)))],
        }
        rec_lora = cv_nodes.extract_model_recipe(patcher_with_lora)
        if not rec_lora["loras"] or rec_lora["loras"][0]["applied"] != "merged":
            errs.append(f"extract_model_recipe did not record model.patches LoRAs as 'merged': {rec_lora}")
        patcher_with_lora_s2 = patcher_with_init.clone()
        patcher_with_lora_s2.patches = {
            "diffusion_model.blocks.0.attn.weight": [(0.75, torch.ones((2, 2)))],
            "diffusion_model.blocks.1.attn.weight": [(0.25, torch.ones((2, 2)))],
        }
        rec_lora_s2 = cv_nodes.extract_model_recipe(patcher_with_lora_s2)
        if rec_lora_s2["loras"][0]["sha256"] == rec_lora["loras"][0]["sha256"]:
            errs.append("extract_model_recipe LoRA hash ignored patch entry strength")
        patcher_with_branch = patcher_with_init.clone()
        patcher_with_branch.object_patches = {
            "diffusion_model.blocks.0.attn1.to_q": SimpleNamespace(
                a=torch.ones((4, 8), dtype=torch.float32),
                b=torch.ones((8, 4), dtype=torch.float32),
                scale=1.0,
            )
        }
        rec_branch = cv_nodes.extract_model_recipe(patcher_with_branch)
        if not rec_branch["loras"] or rec_branch["loras"][0]["applied"] != "branch":
            errs.append(f"extract_model_recipe did not record object_patches LoRABranch as 'branch': {rec_branch}")
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_lora, v1_path, strength=1.0, allow_recipe_mismatch=False
            ),
            "recipe lora set",
            "attach_control_vector refusal when model.patches has an unrecorded LoRA",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_branch, v1_path, strength=1.0, allow_recipe_mismatch=False
            ),
            "recipe lora set",
            "attach_control_vector refusal when model.object_patches has an unrecorded LoRABranch",
        )

        # End-to-end encode_prompt_for_vector (t2va + ref2va), make_control_vector_from_pairs,
        # MiniMaxH3MakeControlVector.execute, and bench/control_vectors.py (make, inspect --meter, grade)
        import comfy.text_encoders.minimax as mm_te

        real_mm_tok = mm_te.MiniMaxH3Tokenizer()

        class _MockClip:
            def __init__(self, ckpt: Path):
                self.tokenizer = SimpleNamespace(minimax=real_mm_tok)
                self.cond_stage_model = SimpleNamespace(clip_name="qwen3vl_32b")
                self.patcher = SimpleNamespace(
                    cached_patcher_init=(None, (str(ckpt),), {})
                )

            def tokenize(self, text: str, **kwargs):
                return real_mm_tok.tokenize_with_weights(text, **kwargs)

            def encode_from_tokens_scheduled(self, tokens):
                entries = tokens["qwen3vl_32b"][0]
                row_list: list[torch.Tensor] = []
                tag_list: list[int] = []
                vis_shift = 0.0
                i_ent = 0
                while i_ent < len(entries):
                    item0 = entries[i_ent][0]
                    if (
                        item0 == h3_spans.VISION_START
                        and i_ent + 2 < len(entries)
                        and isinstance(entries[i_ent + 1][0], dict)
                        and entries[i_ent + 2][0] == h3_spans.VISION_END
                    ):
                        img_t = entries[i_ent + 1][0]["data"]
                        n_vis = max(4, (int(img_t.shape[1]) // 32) + (int(img_t.shape[2]) // 32))
                        vis_shift = float(img_t.mean().item())
                        for v_i in range(n_vis):
                            g = torch.Generator().manual_seed(2000 + v_i)
                            row_list.append(torch.randn((cv.ENCODER_DIM,), generator=g) + vis_shift)
                            tag_list.append(0)
                        i_ent += 3
                    else:
                        tid = int(item0) if not isinstance(item0, dict) else 0
                        g = torch.Generator().manual_seed(1000 + tid + i_ent)
                        row_list.append(torch.randn((cv.ENCODER_DIM,), generator=g) + vis_shift * 0.5)
                        tag_list.append(1)
                        i_ent += 1
                rows = torch.stack(row_list, dim=0).unsqueeze(0)
                tags_1d = torch.tensor(tag_list, dtype=torch.long)
                return [[rows, {"pooled_output": None, "minimax_token_tags": tags_1d}]]

        mock_clip = _MockClip(ckpt_path)
        rec_with_clip = cv_nodes.extract_model_recipe(patcher_with_init, clip=mock_clip)
        if rec_with_clip["encoder"]["file"] != ckpt_path.name or len(rec_with_clip["encoder"]["sha256"]) != 64:
            errs.append(f"extract_model_recipe ignored encoder path from clip.patcher: {rec_with_clip['encoder']}")

        # Modify dm so build_refiner_runner(patcher_with_init) checks bf16 cast and float64 pooling precision
        proj_w = sd_tensors["condition_proj.weight"].to(dtype=torch.float32)
        proj_b = sd_tensors["condition_proj.bias"].to(dtype=torch.float32)
        dm.condition_proj = torch.nn.Linear(cv.ENCODER_DIM, cv.POST_REFINER_DIM, dtype=torch.bfloat16)
        with torch.no_grad():
            dm.condition_proj.weight.copy_(sd_tensors["condition_proj.weight"])
            dm.condition_proj.bias.copy_(sd_tensors["condition_proj.bias"])

        def _mock_preprocess(x_3d):
            if x_3d.dtype != dm.condition_proj.weight.dtype:
                raise TypeError(
                    f"preprocess_text_embeds expected {dm.condition_proj.weight.dtype}, got {x_3d.dtype}"
                )
            out = torch.nn.functional.linear(x_3d.to(dtype=torch.float32), proj_w, proj_b)
            if out.shape[1] >= 4:
                out = out.clone()
                # Cancelling +/- 2^24 at the first and last row swallows intermediate rows in float32 .mean(dim=0)
                # while float64 .mean(dim=0) preserves them.
                out[:, 0, 0] = 16777216.0
                out[:, -1, 0] = -16777216.0
            return out

        dm.preprocess_text_embeds = _mock_preprocess
        patcher_for_make = patcher_with_init.clone()
        patcher_for_make.cached_patcher_init = None

        # Verify build_refiner_runner(patcher_with_lora) uses the in-memory model rather than reloading ckpt_path
        runner_lora = cv_nodes.build_refiner_runner(patcher_with_lora)
        lora_ref_out = runner_lora(torch.ones((6, cv.ENCODER_DIM), dtype=torch.float32))
        if float(lora_ref_out[0, 0].item()) != 16777216.0:
            errs.append("build_refiner_runner with LoRA patches used unpatched file runner instead of in-memory model")

        # Test encode_prompt_for_vector on t2va
        sample_prompt = (REPO / "prompt_bank" / "t2va_spec_typical.txt").read_text(encoding="utf-8").strip()
        enc_rows, enc_tags, enc_ids, dec_fn = cv_nodes.encode_prompt_for_vector(
            mock_clip, sample_prompt
        )
        if enc_rows.shape != (len(enc_ids), cv.ENCODER_DIM) or int(enc_tags.shape[0]) != len(enc_ids):
            errs.append(
                f"encode_prompt_for_vector shape mismatch: rows={tuple(enc_rows.shape)}, len(ids)={len(enc_ids)}"
            )

        # Test encode_prompt_for_vector on ref2va with mock EncodedReferences
        ref_enc_mod = cv_nodes._repo("reference_encode")

        orig_cond_prompt = ref_enc_mod.condition_prompt
        try:
            dummy_img = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
            ref_items = [{"type": "image", "data": dummy_img}]
            prefix_entries = mock_clip.tokenize("", minimax_ref_items=ref_items)["qwen3vl_32b"][0]
            # Prefix has `<Picture 1>: ` (5 tokens) + VISION_START + dict + VISION_END -> expand dict to 4 image pads (total 6 vision rows)
            n_label_toks = len(prefix_entries) - 3
            n_vis_rows = 6
            prefix_len = n_label_toks + n_vis_rows
            prefix_rows = torch.ones((1, prefix_len, cv.ENCODER_DIM), dtype=torch.float32) * 0.5

            def _mock_condition_prompt(encoded_obj, clean_txt):
                p_cond = mock_clip.encode_from_tokens_scheduled(mock_clip.tokenize(clean_txt))
                p_rows = p_cond[0][0]
                full_rows = torch.cat([prefix_rows, p_rows], dim=1)
                full_tags = torch.ones((full_rows.shape[1],), dtype=torch.long)
                full_tags[n_label_toks : n_label_toks + n_vis_rows] = 0
                return [[full_rows, {"pooled_output": None, "minimax_token_tags": full_tags}]]

            ref_enc_mod.condition_prompt = _mock_condition_prompt
            mock_encoded_refs = SimpleNamespace(
                ref_items=ref_items,
                ref_blocks=[],
                spans=[SimpleNamespace(rows=prefix_rows)],
            )
            r_rows, r_tags, r_ids, r_dec = cv_nodes.encode_prompt_for_vector(
                mock_clip, sample_prompt, encoded_references=mock_encoded_refs
            )
            r_spans = h3_spans.spans(r_ids, r_tags.tolist(), r_dec)
            if int(r_spans["vision"].sum().item()) != n_vis_rows or int(r_spans["label"].sum().item()) != n_label_toks:
                errs.append(
                    f"encode_prompt_for_vector ref2va span counts wrong: vision={int(r_spans['vision'].sum())}, label={int(r_spans['label'].sum())}"
                )

            # Write a 4-pair + 2-hold TOML file with unequal weights and test make_control_vector_from_pairs
            pair_a_clauses = (
                "clean neutral modern digital color",
                "flat modern digital video render",
                "crisp modern digital camera capture",
                "clinical modern digital sensor output",
            )
            pair_b_clauses = (
                "1974 16mm color reversal stock with halation",
                "1974 16mm celluloid film with heavy grain",
                "1974 16mm vintage reversal emulsion",
                "1974 16mm analog stock with gate weave",
            )
            pair_toml = tmp / "unit_pair.toml"
            pair_toml.write_text(
                '[vector]\n'
                'name = "unit_pair"\n'
                'quality = "16mm grain vs modern digital"\n'
                'a_side = "clean modern digital"\n'
                'b_side = "16mm 1974 grain"\n'
                'mode = "t2va"\n'
                'frame = "scene"\n'
                'exclude_shots = []\n\n'
                + "\n".join(
                    f'[[pair]]\nweight = {float(i * i * i)}\n'
                    f'a = """integrated_multimodal_description: [Shot 1] Scene {i} filmed with {pair_a_clauses[i - 1]}.\n\noverall_soundscape: Quiet room tone."""\n'
                    f'b = """integrated_multimodal_description: [Shot 1] Scene {i} filmed on {pair_b_clauses[i - 1]}.\n\noverall_soundscape: Quiet room tone."""\n'
                    for i in range(1, 5)
                )
                + "\n"
                + "\n".join(
                    f'[[hold]]\ngroup = "warm_tint"\nweight = 1.0\n'
                    f'a = """integrated_multimodal_description: [Shot 1] Hold {i} under neutral daylight balance.\n\noverall_soundscape: Quiet room tone."""\n'
                    f'b = """integrated_multimodal_description: [Shot 1] Hold {i} under warm amber tungsten cast.\n\noverall_soundscape: Quiet room tone."""\n'
                    for i in range(1, 3)
                ),
                encoding="utf-8",
            )

            for pool_mode in ("scene_text", "all_tag1", "from_first_diff", "diff_span"):
                saved_v, rep_v = cv_nodes.make_control_vector_from_pairs(
                    pair_path=pair_toml,
                    model=patcher_for_make,
                    clip=mock_clip,
                    pooling=pool_mode,
                    apply_holds=True,
                    output_name=f"unit_{pool_mode}",
                    output_dir=tmp,
                    encoded_references=mock_encoded_refs if pool_mode == "scene_text" else None,
                )
                loaded_t, loaded_m = cv.load_vector(saved_v)
                if "vector.post_refiner" not in loaded_t or "holds.post_refiner" not in loaded_t:
                    errs.append(f"make_control_vector_from_pairs({pool_mode}) missing expected tensors")
                if loaded_m["measured_under"]["pooling"] != pool_mode:
                    errs.append(f"make_control_vector_from_pairs pooling metadata mismatch: {loaded_m}")
                if not saved_v.with_suffix(".md").is_file():
                    errs.append(f"make_control_vector_from_pairs({pool_mode}) did not write companion .md sidecar")
                if not loaded_m.get("pairs", {}).get("pair_spans"):
                    errs.append(f"make_control_vector_from_pairs({pool_mode}) metadata['pairs'] missing pair_spans")

            # Verify float64 pooling precision on channel 0 and weighted quality_report on all_tag1 (noholds)
            saved_nh, rep_nh = cv_nodes.make_control_vector_from_pairs(
                pair_path=pair_toml,
                model=patcher_for_make,
                clip=mock_clip,
                pooling="all_tag1",
                apply_holds=False,
                output_name="unit_all_tag1_noholds",
                output_dir=tmp,
            )
            t_nh, m_nh = cv.load_vector(saved_nh)
            ps_check = cv.load_pairs(pair_toml)
            a_f64_list, b_f64_list, a_f32_list, b_f32_list = [], [], [], []
            for p_it in ps_check.pairs:
                ea, _, _, _ = cv_nodes.encode_prompt_for_vector(mock_clip, p_it.a)
                eb, _, _, _ = cv_nodes.encode_prompt_for_vector(mock_clip, p_it.b)
                ra = _mock_preprocess(ea.unsqueeze(0).to(dtype=torch.bfloat16))[0]
                rb = _mock_preprocess(eb.unsqueeze(0).to(dtype=torch.bfloat16))[0]
                a_f64_list.append(ra.to(dtype=torch.float64).mean(dim=0).to(dtype=torch.float32))
                b_f64_list.append(rb.to(dtype=torch.float64).mean(dim=0).to(dtype=torch.float32))
                a_f32_list.append(ra.mean(dim=0))
                b_f32_list.append(rb.mean(dim=0))
            w_check = torch.tensor([p.weight for p in ps_check.pairs], dtype=torch.float64)
            expected_f64_vec = cv.mean_difference(
                torch.stack(a_f64_list), torch.stack(b_f64_list), w_check
            )
            wrong_f32_vec = cv.mean_difference(
                torch.stack(a_f32_list), torch.stack(b_f32_list), w_check
            )
            if torch.allclose(expected_f64_vec, wrong_f32_vec, atol=1e-5) or not torch.allclose(
                t_nh["vector.post_refiner"], expected_f64_vec, atol=1e-6
            ):
                errs.append("make_control_vector_from_pairs pooled in float32 instead of float64")
            unweighted_qr = cv.quality_report(
                torch.stack(a_f64_list),
                torch.stack(b_f64_list),
                None,
                generator=torch.Generator(device="cpu").manual_seed(0),
            )
            weighted_qr = cv.quality_report(
                torch.stack(a_f64_list),
                torch.stack(b_f64_list),
                w_check,
                generator=torch.Generator(device="cpu").manual_seed(0),
            )
            if (
                m_nh["quality_report"]["split_half_cosine"] == unweighted_qr["split_half_cosine"]
                or m_nh["quality_report"]["split_half_cosine"] != weighted_qr["split_half_cosine"]
            ):
                errs.append("make_control_vector_from_pairs quality_report ignored pair weights")

            orig_cv_paths = cv_nodes.folder_paths.folder_names_and_paths.get(
                cv_nodes.CONTROL_VECTORS_FOLDER
            )
            try:
                cv_nodes.folder_paths.folder_names_and_paths[cv_nodes.CONTROL_VECTORS_FOLDER] = (
                    [str(tmp)],
                    {".safetensors"},
                )
                node_out = cv_nodes.MiniMaxH3MakeControlVector.execute(
                    pair_file=str(pair_toml),
                    model=patcher_for_make,
                    clip=mock_clip,
                    pooling="scene_text",
                    apply_holds=True,
                    output_name="unit_from_node",
                    overwrite=False,
                    encoded_references=None,
                )
                # Overwrite refusal check: running again with identical recipe and overwrite=False must refuse
                errs += _expect_refusal(
                    lambda: cv_nodes.MiniMaxH3MakeControlVector.execute(
                        pair_file=str(pair_toml),
                        model=patcher_for_make,
                        clip=mock_clip,
                        pooling="scene_text",
                        apply_holds=True,
                        output_name="unit_from_node",
                        overwrite=False,
                        encoded_references=None,
                    ),
                    "already exists",
                    "MiniMaxH3MakeControlVector refusal when file exists and overwrite=False",
                )
                # Different pooling writes a distinct filename without overwriting the first
                node_out_diff = cv_nodes.MiniMaxH3MakeControlVector.execute(
                    pair_file=str(pair_toml),
                    model=patcher_for_make,
                    clip=mock_clip,
                    pooling="from_first_diff",
                    apply_holds=True,
                    output_name="unit_from_node",
                    overwrite=False,
                    encoded_references=None,
                )
                if node_out_diff[0] == node_out[0] or not node_out_diff[0].endswith("__from_first_diff.safetensors"):
                    errs.append(
                        f"different pooling did not disambiguate filename: {node_out[0]!r} vs {node_out_diff[0]!r}"
                    )
                if not (tmp / node_out[0]).is_file() or not (tmp / node_out_diff[0]).is_file():
                    errs.append("both scene_text and from_first_diff vector files should coexist in tmp")
                # Zero-.toml in-place target_prompt node execution check
                node_out_words = cv_nodes.MiniMaxH3MakeControlVector.execute(
                    pair_file="",
                    model=patcher_for_make,
                    clip=mock_clip,
                    pooling="diff_span",
                    apply_holds=True,
                    output_name="",
                    overwrite=False,
                    encoded_references=None,
                    words="a medium shot frames a woman -> an erratic handheld camera shake frames a woman",
                    mode="auto",
                    target_prompt=sample_prompt,
                )
                if not node_out_words[0].startswith("erratic_handheld_shake") or not (tmp / node_out_words[0]).is_file():
                    errs.append(f"MiniMaxH3MakeControlVector(words=...) failed: {node_out_words[0]!r}")
                # Zero-target_prompt node execution check (compiles across 5 rotated prompt_bank scenes)
                node_out_bank_only = cv_nodes.MiniMaxH3MakeControlVector.execute(
                    pair_file="",
                    model=patcher_for_make,
                    clip=mock_clip,
                    pooling="diff_span",
                    apply_holds=True,
                    output_name="tungsten_bank_unit",
                    overwrite=False,
                    encoded_references=None,
                    words="low-key tungsten chiaroscuro lighting with deep shadows and amber practical lamps",
                    mode="t2va",
                    target_prompt="",
                )
                rep_bank_only = json.loads(node_out_bank_only[1])
                if (
                    not node_out_bank_only[0].startswith("tungsten_bank_unit__")
                    or rep_bank_only["metadata"]["pairs"]["n_pairs"] != 5
                    or len(rep_bank_only["pair_spans"]) != 5
                ):
                    errs.append(f"MiniMaxH3MakeControlVector(words=..., target_prompt='') expected 5 bank pairs, got {rep_bank_only['metadata']['pairs']}")
            finally:
                if orig_cv_paths is not None:
                    cv_nodes.folder_paths.folder_names_and_paths[
                        cv_nodes.CONTROL_VECTORS_FOLDER
                    ] = orig_cv_paths
            if (
                not isinstance(node_out[0], str)
                or not node_out[0].startswith("unit_from_node__")
                or ":" in node_out[0]
            ):
                errs.append(f"MiniMaxH3MakeControlVector.execute returned unexpected output: {node_out[0]!r}")
            if not (tmp / node_out[0]).is_file():
                errs.append(f"MiniMaxH3MakeControlVector.execute did not write to redirected folder: {node_out[0]!r}")
            if not isinstance(node_out[2], cv_nodes.H3VectorSpec) or node_out[2].vector_name != node_out[0]:
                errs.append(f"MiniMaxH3MakeControlVector slot 2 expected H3VectorSpec({node_out[0]!r}), got {node_out[2]!r}")

            # Test _build_padding_prompt and cmd_grade (with mock _dit_runner)
            edit_prompt_txt = tmp / "unit_edit.txt"
            edit_prompt_txt.write_text(
                sample_prompt.replace(
                    "Live-action, cinematic,",
                    "Live-action, cinematic, recorded on 1974 16mm color reversal film stock with heavy celluloid grain and halation,",
                ),
                encoding="utf-8",
            )
            base_prompt_txt = tmp / "unit_base.txt"
            base_prompt_txt.write_text(sample_prompt, encoding="utf-8")

            pad_built = bench_cv._build_padding_prompt(sample_prompt, 12, mock_clip)
            len_base_tok = bench_cv._prompt_token_count(mock_clip, sample_prompt)
            len_pad_tok = bench_cv._prompt_token_count(mock_clip, pad_built)
            if len_pad_tok != len_base_tok + 12:
                errs.append(f"_build_padding_prompt expected {len_base_tok + 12} tokens, got {len_pad_tok}")

            import contextlib
            import io
            import os
            import subprocess

            # Standalone CLI --help check (verifies sys.path bootstrap when run directly as a script)
            proc_help = subprocess.run(
                [sys.executable, "-B", str(REPO / "bench" / "control_vectors.py"), "--help"],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc_help.returncode != 0:
                errs.append(
                    f"bench/control_vectors.py --help failed with rc={proc_help.returncode}: {proc_help.stderr!r}"
                )

            orig_load_clip = bench_cv._load_clip
            orig_build_ref = cv_nodes.build_refiner_runner
            orig_get_full = bench_cv.folder_paths.get_full_path_or_raise
            try:
                bench_cv._load_clip = lambda enc_name, device="default": mock_clip
                cv_nodes.build_refiner_runner = lambda src, **kw: (
                    lambda x_2d: torch.nn.functional.linear(x_2d.to(dtype=torch.float32), proj_w, proj_b)
                )
                bench_cv.folder_paths.get_full_path_or_raise = lambda folder, name: str(ckpt_path)

                # Test cmd_make (--include-encoder)
                cli_made_v = tmp / "cli_made.safetensors"
                buf_mk_out, buf_mk_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_mk_out), contextlib.redirect_stderr(buf_mk_err):
                    rc_mk = bench_cv.main(
                        [
                            "make",
                            str(pair_toml),
                            "--include-encoder",
                            "--out",
                            str(cli_made_v),
                        ]
                    )
                if rc_mk != 0 or not cli_made_v.is_file():
                    errs.append(f"cmd_make failed: rc={rc_mk}, err={buf_mk_err.getvalue()!r}")
                else:
                    mk_t, mk_m = cv.load_vector(cli_made_v)
                    if "vector.encoder" not in mk_t or mk_m["points"]["encoder"]["unit"] != "median_row_norm":
                        errs.append(f"cmd_make --include-encoder missing vector.encoder or wrong unit: {mk_m['points']}")
                    enc_v_norm = float(torch.linalg.vector_norm(mk_t["vector.encoder"].to(torch.float64)).item())
                    if abs(enc_v_norm - 1.0) > 1e-4:
                        errs.append(f"cmd_make vector.encoder is not unit-normalized: norm={enc_v_norm}")

                # Verify cmd_make refuses when --target-prompt is combined with a .toml file without --words
                buf_bad_tp_out, buf_bad_tp_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_bad_tp_out), contextlib.redirect_stderr(buf_bad_tp_err):
                    rc_bad_tp = bench_cv.main(
                        [
                            "make",
                            str(pair_toml),
                            "--target-prompt",
                            sample_prompt,
                            "--out",
                            str(tmp / "bad_splice.safetensors"),
                        ]
                    )
                if rc_bad_tp != 2 or "--target-prompt requires --words" not in buf_bad_tp_err.getvalue():
                    errs.append(
                        f"cmd_make with .toml + --target-prompt expected rc=2 refusal, got rc={rc_bad_tp}, err={buf_bad_tp_err.getvalue()!r}"
                    )

                # Test cmd_make with --lora, default_vector_filename(loras=...), and h3_lora_branches recipe parity
                mock_lora_path = tmp / "mock_pika_lora.safetensors"
                save_file(
                    {
                        "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_A.weight": torch.ones((2, 8), dtype=torch.bfloat16),
                        "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_B.weight": torch.ones((8, 2), dtype=torch.bfloat16),
                        "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.alpha": torch.tensor(2.0),
                    },
                    str(mock_lora_path),
                )
                cli_made_lora_v = tmp / "cli_made_lora.safetensors"
                buf_mkl_out, buf_mkl_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_mkl_out), contextlib.redirect_stderr(buf_mkl_err):
                    rc_mkl = bench_cv.main(
                        [
                            "make",
                            str(pair_toml),
                            "--pooling",
                            "diff_span",
                            "--lora",
                            f"{mock_lora_path}:1.0",
                            "--out",
                            str(cli_made_lora_v),
                        ]
                    )
                if rc_mkl != 0 or not cli_made_lora_v.is_file():
                    errs.append(f"cmd_make --lora failed: rc={rc_mkl}, err={buf_mkl_err.getvalue()!r}")
                else:
                    _, mkl_m = cv.load_vector(cli_made_lora_v)
                    if mkl_m["measured_under"]["pooling"] != "diff_span":
                        errs.append(f"cmd_make --pooling diff_span metadata mismatch: {mkl_m['measured_under']}")
                    if not cli_made_lora_v.with_suffix(".md").is_file():
                        errs.append("cmd_make did not write companion .md sidecar")
                    elif "Per-Pair Token Spans" not in cli_made_lora_v.with_suffix(".md").read_text(encoding="utf-8"):
                        errs.append("cmd_make companion .md sidecar missing Per-Pair Token Spans section")
                    patcher_with_rec_branch = patcher_with_init.clone()
                    patcher_with_rec_branch.model_options["transformer_options"]["h3_lora_branches"] = (
                        {
                            "path": str(mock_lora_path),
                            "file": mock_lora_path.name,
                            "strength": 1.0,
                            "modules": "all",
                            "blocks": "all",
                            "start_percent": 0.0,
                            "end_percent": 1.0,
                        },
                    )
                    rec_from_node_branch = cv_nodes.extract_model_recipe(patcher_with_rec_branch)
                    if mkl_m["recipe"]["loras"] != rec_from_node_branch["loras"]:
                        errs.append(
                            f"cmd_make --lora recipe {mkl_m['recipe']['loras']} != h3_lora_branches recipe {rec_from_node_branch['loras']}"
                        )
                    fn_base = cv.default_vector_filename("film", "fl2va")
                    fn_lora = cv.default_vector_filename("film", "fl2va", loras=mkl_m["recipe"]["loras"])
                    if fn_base == fn_lora or "__lora_" not in fn_lora:
                        errs.append(f"default_vector_filename did not disambiguate LoRA recipe: {fn_base!r} vs {fn_lora!r}")

                # Test one-shot cmd_build from a Markdown (.md) file (generating .toml, _test_prompt.txt, and multi-pooling .safetensors)
                build_md_path = tmp / "oneshot_build.md"
                build_md_path.write_text(
                    "### Test Scene Prompt\n\n"
                    "integrated_multimodal_description: [Shot 1] Wide shot as (S1) says, <d>Hello.</d>\n\n"
                    "overall_soundscape: Wind.\n\nnon_diegetic_music: N/A\n\n"
                    "### Contrastive Pairs (1–2)\n\n"
                    "#### Pair 1\n##### Prompt A (Baseline)\n"
                    "integrated_multimodal_description: [Shot 1] Scene 1 filmed with clean neutral modern digital color.\n\noverall_soundscape: Quiet room tone.\n\n"
                    "##### Prompt B (Steered)\n"
                    "integrated_multimodal_description: [Shot 1] Scene 1 filmed with 1974 16mm color reversal stock.\n\noverall_soundscape: Quiet room tone.\n\n"
                    "#### Pair 2\n##### Prompt A (Baseline)\n"
                    "integrated_multimodal_description: [Shot 1] Scene 2 filmed with flat modern digital video render.\n\noverall_soundscape: Quiet room tone.\n\n"
                    "##### Prompt B (Steered)\n"
                    "integrated_multimodal_description: [Shot 1] Scene 2 filmed with 1974 16mm celluloid film grain.\n\noverall_soundscape: Quiet room tone.\n",
                    encoding="utf-8",
                )
                build_toml_dir = tmp / "build_toml_dir"
                build_vec_dir = tmp / "build_vec_dir"
                buf_bld_out, buf_bld_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_bld_out), contextlib.redirect_stderr(buf_bld_err):
                    rc_bld = bench_cv.main(
                        [
                            "build",
                            str(build_md_path),
                            "--families",
                            "fl2va",
                            "--pooling",
                            "diff_span,from_first_diff",
                            "--lora",
                            f"{mock_lora_path}:1.0",
                            "--toml-out",
                            str(build_toml_dir),
                            "--out-dir",
                            str(build_vec_dir),
                        ]
                    )
                if rc_bld != 0:
                    errs.append(f"cmd_build failed: rc={rc_bld}, err={buf_bld_err.getvalue()!r}")
                else:
                    if not (build_toml_dir / "oneshot_build.toml").is_file():
                        errs.append("cmd_build did not write oneshot_build.toml")
                    if not (build_toml_dir / "oneshot_build_test_prompt.txt").is_file():
                        errs.append("cmd_build did not write oneshot_build_test_prompt.txt")
                    built_sfs = sorted(build_vec_dir.glob("*.safetensors"))
                    if len(built_sfs) != 2:
                        errs.append(f"cmd_build expected 2 .safetensors files, got {[p.name for p in built_sfs]}")
                    else:
                        _, built_meta = cv.load_vector(built_sfs[0])
                        jl_built = built_meta.get("quality_report", {}).get("j_lens_readout")
                        if isinstance(jl_built, dict) and jl_built.get("readiness", {}).get("refiner_transmission") is None:
                            errs.append(f"cmd_build saved j_lens_readout with refiner_transmission=None despite vector.encoder: {jl_built.get('readiness')}")
                    # Running build again with identical .md and overwrite=False must refuse on existing .safetensors
                    buf_bld2_out, buf_bld2_err = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(buf_bld2_out), contextlib.redirect_stderr(buf_bld2_err):
                        rc_bld2 = bench_cv.main(
                            [
                                "build",
                                str(build_md_path),
                                "--families",
                                "fl2va",
                                "--pooling",
                                "diff_span",
                                "--lora",
                                f"{mock_lora_path}:1.0",
                                "--toml-out",
                                str(build_toml_dir),
                                "--out-dir",
                                str(build_vec_dir),
                            ]
                        )
                    if rc_bld2 != 2 or "already exists" not in buf_bld2_err.getvalue():
                        errs.append(
                            f"cmd_build duplicate without --overwrite expected rc=2 and 'already exists', got rc={rc_bld2}, err={buf_bld2_err.getvalue()!r}"
                        )

                # Verify CLI parser and family resolution
                for img_alias in ("image", "p-h3-image", "t2i", "image_edit"):
                    if bench_cv._resolve_requested_families(img_alias) != ["fl2va"]:
                        errs.append(f"_resolve_requested_families({img_alias!r}) did not resolve to ['fl2va']")

                # Verify explicit CLI method subcommands (from-prompt, from-toml, from-words, from-images, build-j-lens)
                cli_parser = bench_cv.build_parser()
                for sub_argv, exp_cmd in (
                    (["from-prompt", "--target-prompt", "p", "--words", "a -> b"], "from-prompt"),
                    (["from-prompt", "--target-prompt-file", "t2va_night_porter", "--words", "a -> b"], "from-prompt"),
                    (["from-toml", "film_16mm_1974"], "from-toml"),
                    (["from-words", "blizzard, snow"], "from-words"),
                    (["from-images", "--image-a", "a.png", "--image-b", "b.png"], "from-images"),
                    (["build-j-lens", "--verify-only"], "build-j-lens"),
                ):
                    ns = cli_parser.parse_args(sub_argv)
                    if ns.cmd != exp_cmd:
                        errs.append(f"CLI subcommand {sub_argv[0]!r} parsed to {ns.cmd!r}, expected {exp_cmd!r}")
                porter_cli_path = REPO / "prompt_bank" / "t2va_night_porter.txt"
                ns_tp_file = cli_parser.parse_args(
                    ["from-prompt", "--target-prompt-file", str(porter_cli_path), "--words", "a -> b"]
                )
                resolved_tp_file = bench_cv._resolve_cli_target_prompt(ns_tp_file)
                if pair_comp.infer_compile_mode(None, target_prompt=resolved_tp_file) != "t2va":
                    errs.append("infer_compile_mode on resolved --target-prompt-file failed to infer 't2va'")
                ns_tp_stem = cli_parser.parse_args(
                    ["from-prompt", "--target-prompt-file", "ref2va_woman_blonde_street", "--words", "a -> b"]
                )
                resolved_tp_stem = bench_cv._resolve_cli_target_prompt(ns_tp_stem)
                if pair_comp.infer_compile_mode(None, target_prompt=resolved_tp_stem) != "ref2va":
                    errs.append("infer_compile_mode on resolved prompt_bank --target-prompt-file stem failed to infer 'ref2va'")
                ps_from_path = bench_cv._compile_words_or_spec_to_pairset(
                    "A night porter in scrubs and a fleece -> A NASA astronaut in a bulky white EVA spacesuit",
                    mode=pair_comp.infer_compile_mode(None, target_prompt=resolved_tp_file),
                    target_prompt=resolved_tp_file,
                    bank_scenes=2,
                )
                if ps_from_path.mode != "t2va" or len(ps_from_path.pairs) != 3:
                    errs.append(
                        f"CLI --target-prompt-file + bank_scenes=2 failed: "
                        f"mode={ps_from_path.mode!r}, n_pairs={len(ps_from_path.pairs)}"
                    )
                if j_lens.bundle_available():
                    buf_jl_out, buf_jl_err = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(buf_jl_out), contextlib.redirect_stderr(buf_jl_err):
                        rc_jl = bench_cv.main(["build-j-lens", "--verify-only"])
                    if rc_jl != 0:
                        errs.append(f"build-j-lens --verify-only failed with rc={rc_jl}: {buf_jl_err.getvalue()!r}")

                words_vec_dir = tmp / "words_vec_dir"
                tortoise_txt = (REPO / "prompt_bank" / "t2va_offpath_tortoise.txt").read_text(encoding="utf-8").strip()
                tp_two_scenes = (
                    sample_prompt.replace("five-second take", "short take")
                    + "\n---\n"
                    + tortoise_txt.replace("five-second take", "short take")
                )
                buf_wb_out, buf_wb_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_wb_out), contextlib.redirect_stderr(buf_wb_err):
                    rc_wb = bench_cv.main(
                        [
                            "from-prompt",
                            "--target-prompt",
                            tp_two_scenes,
                            "--words",
                            "short take -> blizzard snowdrift indoors",
                            "--families",
                            "fl2va",
                            "--pooling",
                            "diff_span",
                            "--dit",
                            ckpt_path.name,
                            "--no-lora",
                            "--out-dir",
                            str(words_vec_dir),
                        ]
                    )
                if rc_wb != 0:
                    errs.append(f"cmd_build --target-prompt --words failed: rc_wb={rc_wb}, err={buf_wb_err.getvalue()!r}")
                elif len(list(words_vec_dir.glob("*.safetensors"))) != 1:
                    errs.append(f"cmd_build --target-prompt --words expected 1 .safetensors file, got {list(words_vec_dir.glob('*.safetensors'))}")
                else:
                    # Verify non-TOML compiled --words vector stores pairs_ab/words_spec and rebuilds identically
                    wb_st = next(words_vec_dir.glob("*.safetensors"))
                    wb_stem = wb_st.name.split("__")[0]
                    wb_t_orig, wb_m_orig = cv.load_vector(wb_st)
                    if "erasure.vr" in wb_t_orig:
                        errs.append("from-prompt with 2 pairs (< 6) emitted erasure.vr without --force-low-pair-erasure")
                    if "skipping Pole-A subspace erasure on low-pair compiled build" not in buf_wb_err.getvalue():
                        errs.append("from-prompt with 2 pairs did not warn about skipping low-pair erasure")
                    wb_pairs_meta = wb_m_orig.get("pairs") or {}
                    if wb_pairs_meta.get("differing_sections") != ["integrated_multimodal_description"]:
                        errs.append(
                            f"saved vector metadata['pairs']['differing_sections'] expected ['integrated_multimodal_description'], got {wb_pairs_meta.get('differing_sections')!r}"
                        )
                    reverb_ps = cv.load_pairs(REPO / "prompt_bank" / "control_vectors" / "reverb_cathedral.toml")
                    if cv.pair_set_differing_sections(reverb_ps.pairs, frame=reverb_ps.frame) != ["overall_soundscape"]:
                        errs.append(
                            f"pair_set_differing_sections(reverb_cathedral) expected ['overall_soundscape'], got {cv.pair_set_differing_sections(reverb_ps.pairs, frame=reverb_ps.frame)!r}"
                        )
                    if not isinstance(wb_pairs_meta.get("pairs_ab"), list) or len(wb_pairs_meta["pairs_ab"]) != 2:
                        errs.append(f"cmd_build --words did not persist 2 pairs_ab in metadata['pairs']: {wb_pairs_meta.keys()}")
                    with contextlib.redirect_stdout(buf_wb_out), contextlib.redirect_stderr(buf_wb_err):
                        rc_reb_wb = bench_cv.main(
                            [
                                "rebuild",
                                wb_stem,
                                "--dir",
                                str(words_vec_dir),
                                "--toml-dir",
                                str(words_vec_dir),
                                "--families",
                                "fl2va",
                                "--dit",
                                ckpt_path.name,
                                "--no-lora",
                            ]
                        )
                    if rc_reb_wb != 0:
                        errs.append(f"cmd_rebuild on compiled --words vector failed with rc={rc_reb_wb}")
                    else:
                        wb_t_reb, wb_m_reb = cv.load_vector(wb_st)
                        if not torch.allclose(wb_t_orig["vector.post_refiner"], wb_t_reb["vector.post_refiner"], atol=1e-5):
                            errs.append("cmd_rebuild on compiled --words vector did not reproduce identical vector.post_refiner")
                        if wb_m_reb.get("pairs", {}).get("words_spec") != "short take -> blizzard snowdrift indoors":
                            errs.append(f"cmd_rebuild on compiled --words vector lost words_spec: {wb_m_reb.get('pairs', {}).get('words_spec')!r}")
                        # Also verify that mutating pairs_ab[0]['weight'] on disk changes the rebuilt vector (proving pairs_ab reconstruction is used over words_spec recompilation)
                        wb_m_mut = json.loads(json.dumps(wb_m_reb))
                        wb_m_mut["pairs"]["pairs_ab"][0]["weight"] = 9.0
                        cv.save_vector(wb_st, wb_t_reb, wb_m_mut, overwrite=True)
                        with contextlib.redirect_stdout(buf_wb_out), contextlib.redirect_stderr(buf_wb_err):
                            bench_cv.main(
                                [
                                    "rebuild",
                                    wb_stem,
                                    "--dir",
                                    str(words_vec_dir),
                                    "--toml-dir",
                                    str(words_vec_dir),
                                    "--families",
                                    "fl2va",
                                    "--dit",
                                    ckpt_path.name,
                                    "--no-lora",
                                ]
                            )
                        _, wb_m_after_mut = cv.load_vector(wb_st)
                        if float(wb_m_after_mut["pairs"]["pair_spans"][0]["weight"]) != 9.0:
                            errs.append(f"cmd_rebuild did not reconstruct PairSet from pairs_ab (expected pair 0 weight 9.0, got {wb_m_after_mut['pairs']['pair_spans'][0]['weight']})")
                    # --force-low-pair-erasure explicitly builds erasure.* even when n_pairs < 6
                    with contextlib.redirect_stdout(buf_wb_out), contextlib.redirect_stderr(buf_wb_err):
                        rc_wb_force = bench_cv.main(
                            [
                                "from-prompt",
                                "--target-prompt",
                                tp_two_scenes,
                                "--words",
                                "short take -> blizzard snowdrift indoors",
                                "--families",
                                "fl2va",
                                "--pooling",
                                "diff_span",
                                "--dit",
                                ckpt_path.name,
                                "--no-lora",
                                "--out-dir",
                                str(words_vec_dir),
                                "--name",
                                f"{wb_stem}_forced",
                                "--force-low-pair-erasure",
                                "--overwrite",
                            ]
                        )
                    if rc_wb_force != 0:
                        errs.append(f"from-prompt --force-low-pair-erasure failed with rc={rc_wb_force}")
                    else:
                        forced_files = sorted(words_vec_dir.glob(f"{wb_stem}_forced*.safetensors"))
                        if len(forced_files) != 1:
                            errs.append(f"expected 1 forced vector file, got {forced_files}")
                        else:
                            wb_t_force, _ = cv.load_vector(forced_files[0])
                            if "erasure.vr" not in wb_t_force or "erasure.diag" not in wb_t_force:
                                errs.append("from-prompt --force-low-pair-erasure did not emit erasure.{vr,diag}")

                # Verify _attach_refiner_lora_branches matches float32 merged TokenRefiner and refuses duplicate patches
                import copy as _copy
                import comfy.ops as _cops

                tiny_ref = mm_mod.TokenRefiner(
                    2, 32, 2, 16, 48, 1e-6, 1e-6, 1e-6,
                    dtype=torch.float32, device="cpu", operations=_cops.manual_cast,
                )
                with torch.no_grad():
                    g_tr = torch.Generator().manual_seed(19)
                    for p_name, p_val in tiny_ref.named_parameters():
                        p_val.fill_(1.0) if "norm" in p_name else p_val.normal_(0.0, 0.05, generator=g_tr)
                tiny_ref.eval()
                ref_lora_sd: dict[str, torch.Tensor] = {}
                for b_idx in range(2):
                    for kind in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                        sub_p = f"blocks.{b_idx}.{kind}"
                        w_t = tiny_ref.get_submodule(sub_p).weight
                        k_full = f"diffusion_model.token_refiner.{sub_p}"
                        ref_lora_sd[f"{k_full}.lora_A.weight"] = torch.randn((2, w_t.shape[1]), generator=g_tr) * 0.1
                        ref_lora_sd[f"{k_full}.lora_B.weight"] = torch.randn((w_t.shape[0], 2), generator=g_tr) * 0.1
                        ref_lora_sd[f"{k_full}.alpha"] = torch.tensor(3.0)
                ref_lora_sd["h3_pdd.adaln_baked.blocks.0"] = torch.tensor(1.0)
                ref_lora_sd["diffusion_model.blocks.0.attn1.to_q.lora_A.weight"] = torch.ones((2, 8))
                ref_lora_sd["diffusion_model.blocks.0.attn1.to_q.lora_B.weight"] = torch.ones((8, 2))
                tiny_lora_file = tmp / "tiny_ref_lora.safetensors"
                save_file(ref_lora_sd, str(tiny_lora_file))
                tiny_ref_merged = _copy.deepcopy(tiny_ref)
                with torch.no_grad():
                    for b_idx in range(2):
                        for kind in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                            sub_p = f"blocks.{b_idx}.{kind}"
                            k_full = f"diffusion_model.token_refiner.{sub_p}"
                            tiny_ref_merged.get_submodule(sub_p).weight += (
                                0.75 * (3.0 / 2.0) * (ref_lora_sd[f"{k_full}.lora_B.weight"] @ ref_lora_sd[f"{k_full}.lora_A.weight"])
                            )
                tiny_x = torch.randn((5, 32), generator=g_tr, dtype=torch.float32)
                with torch.no_grad():
                    out_unpatched = tiny_ref(tiny_x).clone()
                    out_merged_ref = tiny_ref_merged(tiny_x).clone()
                cv_nodes._attach_refiner_lora_branches(
                    tiny_ref, [{"path": str(tiny_lora_file), "file": tiny_lora_file.name, "strength": 0.75}]
                )
                with torch.no_grad():
                    out_branched_ref = tiny_ref(tiny_x).clone()
                ref_branch_err = float((out_branched_ref - out_merged_ref).norm() / out_merged_ref.norm())
                ref_move = float((out_merged_ref - out_unpatched).norm() / out_unpatched.norm())
                if ref_move < 1e-3 or ref_branch_err > 1e-5:
                    errs.append(
                        f"_attach_refiner_lora_branches mismatch vs merged TokenRefiner: move={ref_move:.3g}, err={ref_branch_err:.3g}"
                    )
                errs += _expect_refusal(
                    lambda: cv_nodes._attach_refiner_lora_branches(
                        tiny_ref, [{"path": str(tiny_lora_file), "file": tiny_lora_file.name, "strength": 0.75}]
                    ),
                    "already taken",
                    "_attach_refiner_lora_branches refusal when patching already-patched TokenRefiner",
                )
                # Verify _attach_refiner_lora_branches chains two LoRAs within a single loras list (Trap 1A)
                tiny_lora_file2 = tmp / "tiny_ref_lora2.safetensors"
                ref_lora_sd2 = {
                    k: (v * 0.4 if k.endswith("lora_B.weight") else v)
                    for k, v in ref_lora_sd.items()
                }
                save_file(ref_lora_sd2, str(tiny_lora_file2))
                tiny_ref_dual_merged = _copy.deepcopy(tiny_ref_merged)
                with torch.no_grad():
                    for b_idx in range(2):
                        for kind in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                            sub_p = f"blocks.{b_idx}.{kind}"
                            k_full = f"diffusion_model.token_refiner.{sub_p}"
                            tiny_ref_dual_merged.get_submodule(sub_p).weight += (
                                0.5 * (3.0 / 2.0) * (ref_lora_sd2[f"{k_full}.lora_B.weight"] @ ref_lora_sd2[f"{k_full}.lora_A.weight"])
                            )
                    out_dual_merged_ref = tiny_ref_dual_merged(tiny_x).clone()
                tiny_ref_fresh = mm_mod.TokenRefiner(
                    2, 32, 2, 16, 48, 1e-6, 1e-6, 1e-6,
                    dtype=torch.float32, device="cpu", operations=_cops.manual_cast,
                )
                tiny_ref_fresh.load_state_dict(
                    {k: v for k, v in tiny_ref_merged.state_dict().items()}
                )
                tiny_ref_fresh.eval()
                # Reset weights to unpatched tiny_ref base weights before attaching both branches
                with torch.no_grad():
                    for b_idx in range(2):
                        for kind in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
                            sub_p = f"blocks.{b_idx}.{kind}"
                            k_full = f"diffusion_model.token_refiner.{sub_p}"
                            tiny_ref_fresh.get_submodule(sub_p).weight -= (
                                0.75 * (3.0 / 2.0) * (ref_lora_sd[f"{k_full}.lora_B.weight"] @ ref_lora_sd[f"{k_full}.lora_A.weight"])
                            )
                cv_nodes._attach_refiner_lora_branches(
                    tiny_ref_fresh,
                    [
                        {"path": str(tiny_lora_file), "file": tiny_lora_file.name, "strength": 0.75},
                        {"path": str(tiny_lora_file2), "file": tiny_lora_file2.name, "strength": 0.5},
                    ],
                )
                with torch.no_grad():
                    out_dual_branched_ref = tiny_ref_fresh(tiny_x).clone()
                dual_branch_err = float((out_dual_branched_ref - out_dual_merged_ref).norm() / out_dual_merged_ref.norm())
                dual_vs_single = float((out_dual_branched_ref - out_merged_ref).norm() / out_merged_ref.norm())
                if dual_vs_single < 1e-4 or dual_branch_err > 1e-5:
                    errs.append(
                        f"_attach_refiner_lora_branches dual-LoRA chain mismatch: vs_single={dual_vs_single:.3g}, err={dual_branch_err:.3g}"
                    )

                # Test inspect --check-dit (and legacy --check-unet alias) compatibility check and --meter
                buf_ic_out, buf_ic_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_ic_out), contextlib.redirect_stderr(buf_ic_err):
                    rc_ic = bench_cv.main(["inspect", str(v1_path), "--check-dit", ckpt_path.name])
                    rc_ic_legacy = bench_cv.main(["inspect", str(v1_path), "--check-unet", ckpt_path.name])
                if rc_ic != 0 or rc_ic_legacy != 0 or "compatibility   : ok" not in buf_ic_out.getvalue():
                    errs.append(
                        f"inspect --check-dit/--check-unet compatibility failed: rc={rc_ic}/{rc_ic_legacy}, out={buf_ic_out.getvalue()!r}, err={buf_ic_err.getvalue()!r}"
                    )

                buf_m_out, buf_m_err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(buf_m_out), contextlib.redirect_stderr(buf_m_err):
                    rc_meter = bench_cv.main(
                        ["inspect", str(v1_path), "--meter", str(base_prompt_txt), "--meter", str(edit_prompt_txt)]
                    )
                if rc_meter != 0 or "Meter Projection" not in buf_m_out.getvalue():
                    errs.append(f"inspect --meter failed: rc={rc_meter}, out={buf_m_out.getvalue()!r}, err={buf_m_err.getvalue()!r}")
                # With no --mask the meter scores the rows the node steers at its default mask (as grade and the
                # studio's meter do): the same lines as naming that mask, and not the lines of another mask.
                def _meter_rows(*extra: str) -> list[str]:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                        bench_cv.main(["inspect", str(v1_path), "--meter", str(base_prompt_txt), "--meter", str(edit_prompt_txt), *extra])
                    return [ln for ln in buf.getvalue().splitlines() if "units=" in ln]

                import h3_rules as _rules

                rows_default = [ln for ln in buf_m_out.getvalue().splitlines() if "units=" in ln]
                rows_named = _meter_rows("--mask", _rules.CONTROL_VECTOR_DEFAULTS["mask"])
                if not rows_default or rows_default != rows_named or "the node default" not in buf_m_out.getvalue():
                    errs.append(f"inspect --meter with no --mask does not score the node's default rows: {rows_default} vs {rows_named}")
                if rows_default == _meter_rows("--mask", "all_rows"):
                    errs.append("inspect --meter gives the same lines for the node's default mask and for all_rows: the case cannot tell them apart")

                # Test cmd_grade with mock DiT runner (including vision tags on rows 0..1 and distinct channel weights)
                ch_weights = torch.linspace(0.2, 1.8, cv.POST_REFINER_DIM, dtype=torch.float32)

                def _mock_dit_runner(m_obj, cond_obj, step_idx):
                    c_rows = cond_obj[0][0].to(dtype=torch.float32)
                    c_tags = cond_obj[0][1]["minimax_token_tags"].clone()
                    if c_tags.numel() >= 2:
                        c_tags[:2] = 0
                    ref_ctx = torch.nn.functional.linear(c_rows, proj_w, proj_b)
                    m_obj.invoke_diffusion_model(
                        torch.zeros((1, 4), dtype=torch.float32),
                        torch.tensor([float(step_idx)]),
                        ref_ctx,
                        minimax_payload={"text_token_tags": c_tags},
                    )
                    steered = dm.last_context[0].to(dtype=torch.float32) * ch_weights.unsqueeze(0)
                    vid_pred = steered.mean(dim=0)[:64] + 1.0
                    aud_pred = steered.mean(dim=0)[64:128] + 2.0
                    return 0.5, {"video": vid_pred, "audio": aud_pred}

                grade_json = tmp / "grade_out.json"
                grade_args = bench_cv.build_parser().parse_args(
                    [
                        "grade",
                        "--vector",
                        str(v1_path),
                        "--prompt",
                        str(base_prompt_txt),
                        "--edit-prompt",
                        str(edit_prompt_txt),
                        "--pairs",
                        str(pair_toml),
                        "--strengths",
                        "0,1.0,-1.0",
                        "--probe-steps",
                        "0",
                        "--compare-unmasked",
                        "--out",
                        str(grade_json),
                    ]
                )
                grade_args._dit_runner = _mock_dit_runner
                grade_args._base_model = patcher_with_init
                buf_g_out = io.StringIO()
                with contextlib.redirect_stdout(buf_g_out):
                    rc_grade = bench_cv.cmd_grade(grade_args)
                if rc_grade != 0 or not grade_json.is_file():
                    errs.append(f"cmd_grade failed: rc={rc_grade}")
                else:
                    g_data = json.loads(grade_json.read_text(encoding="utf-8"))
                    dit_step0 = g_data["dit_prediction_movement"][0]
                    if (
                        "flip_null" not in dit_step0["arms"]
                        or "random_null" not in dit_step0["arms"]
                        or "vector_s1" not in dit_step0["arms"]
                        or "masked_vs_unmasked_s1" not in dit_step0["arms"]
                        or "delta_cosine_with_edit" not in dit_step0["arms"]["vector_s1"]["video"]
                        or dit_step0.get("matched_strength_video") is None
                        or "provenance" not in g_data
                    ):
                        errs.append(f"cmd_grade JSON missing expected DiT fields: {dit_step0}")
                    else:
                        if float(dit_step0["arms"]["masked_vs_unmasked_s1"]["video"]["relative_l2"]) <= 0.0:
                            errs.append(
                                f"cmd_grade masked_vs_unmasked_s1 did not differ despite vision rows: {dit_step0['arms']['masked_vs_unmasked_s1']}"
                            )
                        flip_cos = float(dit_step0["arms"]["flip_null"]["video"]["delta_cosine_with_edit"])
                        vec_cos = float(dit_step0["arms"]["vector_s1"]["video"]["delta_cosine_with_edit"])
                        if abs(flip_cos - vec_cos) < 1e-5:
                            errs.append(
                                f"cmd_grade flip_null arm produced identical cosine to vector_s1 ({flip_cos} == {vec_cos})"
                            )
                        ed_v = float(dit_step0["arms"]["edit_prompt"]["video"]["relative_l2"])
                        s1_v = float(dit_step0["arms"]["vector_s1"]["video"]["relative_l2"])
                        if abs(ed_v - s1_v) < 1e-4 or abs(float(dit_step0["matched_strength_video"]) - (ed_v / s1_v)) > 1e-5:
                            errs.append(
                                f"cmd_grade matched_strength_video={dit_step0['matched_strength_video']} != ed_v/s1_v ({ed_v}/{s1_v})"
                            )
                        if g_data.get("provenance", {}).get("mask") != "scene_only":
                            errs.append(f"cmd_grade default provenance.mask expected 'scene_only', got {g_data.get('provenance')}")
                        # grade's default mode is MiniMaxH3Steer's (`add_norm_matched_erasure`). In it the nulls keep their own
                        # length against the vector's (flip_null is the sign-flipped mean: its length IS the
                        # test), and the matched strength is in the mode's unit. Held against the same grade in
                        # `add`: the flip arm moves the context by the same share of the vector's move in both.
                        cm = g_data["context_movement"]
                        add_json = tmp / "grade_add_out.json"
                        add_args = bench_cv.build_parser().parse_args(
                            ["grade", "--vector", str(v1_path), "--prompt", str(base_prompt_txt), "--edit-prompt",
                             str(edit_prompt_txt), "--pairs", str(pair_toml), "--strengths", "0,1.0", "--probe-steps", "0",
                             "--mode", "add", "--out", str(add_json)]
                        )
                        add_args._dit_runner = _mock_dit_runner
                        add_args._base_model = patcher_with_init
                        with contextlib.redirect_stdout(io.StringIO()):
                            rc_add = bench_cv.cmd_grade(add_args)
                        cm_add = json.loads(add_json.read_text(encoding="utf-8"))["context_movement"] if rc_add == 0 else None
                        if cm.get("mode") != "add_norm_matched_erasure" or cm_add is None or cm_add.get("mode") != "add":
                            errs.append(f"cmd_grade modes: default {cm.get('mode')!r}, --mode add rc={rc_add}")
                        else:
                            share = cm["arms"]["flip_null"]["seq_rel_l2"] / cm["arms"]["vector_s1"]["seq_rel_l2"]
                            share_add = cm_add["arms"]["flip_null"]["seq_rel_l2"] / cm_add["arms"]["vector_s1"]["seq_rel_l2"]
                            ratio = cm["arms"]["flip_null"]["norm_ratio_to_v"]
                            if abs(share - share_add) > 1e-3 * max(share_add, 1e-9) or abs(share - ratio) > 1e-3 * max(ratio, 1e-9):
                                errs.append(
                                    f"cmd_grade flip_null lost its length under add_norm_matched: moved {share:.6f} of the "
                                    f"vector's move, {share_add:.6f} in add, norm ratio {ratio:.6f}"
                                )
                            ms = cm["arms"]["edit_prompt"]["context_matched_strength"] * cv.NORM_MATCHED_TARGET
                            ms_add = cm_add["arms"]["edit_prompt"]["context_matched_strength"] * cm_add["vector_raw_norm"]
                            if cm["norm_per_unit_strength"] != cv.NORM_MATCHED_TARGET or abs(ms - ms_add) > 1e-6 * max(ms_add, 1e-9):
                                errs.append(f"cmd_grade context_matched_strength is not in the mode's unit: {ms} vs {ms_add}")

                # Also test cmd_grade --mask look_only
                grade_look_json = tmp / "grade_look_out.json"
                grade_look_args = bench_cv.build_parser().parse_args(
                    [
                        "grade",
                        "--vector",
                        str(v1_path),
                        "--prompt",
                        str(base_prompt_txt),
                        "--mask",
                        "look_only",
                        "--strengths",
                        "0,1.0",
                        "--probe-steps",
                        "0",
                        "--out",
                        str(grade_look_json),
                    ]
                )
                grade_look_args._dit_runner = _mock_dit_runner
                grade_look_args._base_model = patcher_with_init
                with contextlib.redirect_stdout(io.StringIO()):
                    rc_grade_look = bench_cv.cmd_grade(grade_look_args)
                if rc_grade_look != 0 or not grade_look_json.is_file():
                    errs.append(f"cmd_grade --mask look_only failed: rc={rc_grade_look}")

                # Verify cmd_grade refuses if strength=0.0 null check fails
                call_counter = [0]

                def _broken_zero_dit_runner(m_obj, cond_obj, step_idx):
                    call_counter[0] += 1
                    sig_val, preds = _mock_dit_runner(m_obj, cond_obj, step_idx)
                    if call_counter[0] == 2:
                        preds = {"video": preds["video"] + 0.5, "audio": preds["audio"]}
                    return sig_val, preds

                bad_grade_args = bench_cv.build_parser().parse_args(
                    ["grade", "--vector", str(v1_path), "--prompt", str(base_prompt_txt), "--probe-steps", "0"]
                )
                bad_grade_args._dit_runner = _broken_zero_dit_runner
                bad_grade_args._base_model = patcher_with_init
                def _run_bad_grade():
                    with contextlib.redirect_stdout(io.StringIO()):
                        return bench_cv.cmd_grade(bad_grade_args)

                errs += _expect_refusal(
                    _run_bad_grade,
                    "strength=0.0 null check failed",
                    "cmd_grade refusal when strength=0.0 output differs from base",
                )
            finally:
                bench_cv._load_clip = orig_load_clip
                cv_nodes.build_refiner_runner = orig_build_ref
                bench_cv.folder_paths.get_full_path_or_raise = orig_get_full
        finally:
            ref_enc_mod.condition_prompt = orig_cond_prompt

        # CLI inspect subcommand check
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc_ok = bench_cv.main(["inspect", str(v1_path)])
        if rc_ok != 0 or "channel_census" not in buf_out.getvalue():
            errs.append(f"bench/control_vectors.py inspect returned {rc_ok}, out={buf_out.getvalue()!r}")
        bad_safetensors = tmp / "bad.safetensors"
        save_file({"wrong": torch.zeros((4,), dtype=torch.float32)}, str(bad_safetensors))
        buf_out2, buf_err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out2), contextlib.redirect_stderr(buf_err2):
            rc_bad = bench_cv.main(["inspect", str(bad_safetensors)])
        if rc_bad != 2 or "missing required key 'format'" not in buf_err2.getvalue():
            errs.append(f"bench/control_vectors.py inspect on bad file returned {rc_bad}, err={buf_err2.getvalue()!r}")

        # CLI from-md / import-md subcommand check (file path --out, directory --out, and malformed refusal)
        cli_md = tmp / "cli_md_vec.md"
        cli_md.write_text(
            "### Test Scene Prompt\n\n"
            "integrated_multimodal_description: [Shot 1] Wide shot as (S1) says, <d>Hello.</d>\n\n"
            "overall_soundscape: Wind.\n\nnon_diegetic_music: N/A\n\n"
            "### Contrastive Pairs (1–2)\n\n"
            "#### Pair 1\n##### Prompt A (Baseline)\n"
            "integrated_multimodal_description: [Shot 1] Scene 1 filmed with clean neutral modern digital color.\n\noverall_soundscape: Quiet room tone.\n\n"
            "##### Prompt B (Steered)\n"
            "integrated_multimodal_description: [Shot 1] Scene 1 filmed with 1974 16mm color reversal stock.\n\noverall_soundscape: Quiet room tone.\n\n"
            "#### Pair 2\n##### Prompt A (Baseline)\n"
            "integrated_multimodal_description: [Shot 1] Scene 2 filmed with flat modern digital video render.\n\noverall_soundscape: Quiet room tone.\n\n"
            "##### Prompt B (Steered)\n"
            "integrated_multimodal_description: [Shot 1] Scene 2 filmed with 1974 16mm celluloid film grain.\n\noverall_soundscape: Quiet room tone.\n",
            encoding="utf-8",
        )
        cli_toml_out = tmp / "cli_md_vec.toml"
        buf_fm_out, buf_fm_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_fm_out), contextlib.redirect_stderr(buf_fm_err):
            rc_fm = bench_cv.main(["from-md", str(cli_md), "--out", str(cli_toml_out)])
        if rc_fm != 0 or not cli_toml_out.is_file() or "Control Vector From-MD: cli_md_vec" not in buf_fm_out.getvalue():
            errs.append(
                f"bench/control_vectors.py from-md failed: rc={rc_fm}, out={buf_fm_out.getvalue()!r}, err={buf_fm_err.getvalue()!r}"
            )
        cli_dir_out = tmp / "md_out_dir"
        buf_im_out, buf_im_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_im_out), contextlib.redirect_stderr(buf_im_err):
            rc_im = bench_cv.main(
                ["import-md", str(cli_md), "--out", str(cli_dir_out), "--name", "custom_stem"]
            )
        if rc_im != 0 or not (cli_dir_out / "custom_stem.toml").is_file():
            errs.append(
                f"bench/control_vectors.py import-md --out <dir> --name failed: rc={rc_im}, err={buf_im_err.getvalue()!r}"
            )
        bad_cli_md = tmp / "bad_cli.md"
        bad_cli_md.write_text("#### Pair 1\n##### Prompt A\nOnly side A.\n", encoding="utf-8")
        buf_bfm_out, buf_bfm_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_bfm_out), contextlib.redirect_stderr(buf_bfm_err):
            rc_bfm = bench_cv.main(["from-md", str(bad_cli_md), "--out", str(tmp / "bad_cli.toml")])
        if rc_bfm != 2 or "missing '##### prompt b'" not in buf_bfm_err.getvalue().lower():
            errs.append(
                f"bench/control_vectors.py from-md on malformed markdown returned {rc_bfm}, err={buf_bfm_err.getvalue()!r}"
            )

        # Step schedule window check on _make_control_vector_wrapper ([0.25, 0.75) on a 4-step schedule)
        sched_sigmas = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0], dtype=torch.float32)
        dm_sched = _MockDiffusionModel(with_tensors=False)
        patcher_sched = _MockPatcher(dm_sched, None)
        spec_sched = cv_nodes._AppliedVectorSpec(
            vector_name="sched_test",
            vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
            strength=1.0,
            mask="non_vision",
            mode="add",
            start_percent=0.25,
            end_percent=0.75,
            metadata={"measured_under": {"prefix": "none"}},
            advisories=(),
        )
        patcher_sched.wrappers.setdefault(WrappersMP.DIFFUSION_MODEL, {})[cv_nodes.WRAPPER_KEY] = [
            cv_nodes._make_control_vector_wrapper((spec_sched,))
        ]
        ctx_sched = torch.zeros((1, 4, cv.POST_REFINER_DIM), dtype=torch.float32)
        tags_sched = torch.tensor([[0, 1, 1, 1]], dtype=torch.long)
        for step_i, expected_active in ((0, False), (1, True), (2, True), (3, False)):
            patcher_sched.invoke_diffusion_model(
                torch.zeros((1, 4)),
                sched_sigmas[step_i : step_i + 1],
                ctx_sched,
                minimax_payload={"text_token_tags": tags_sched},
                transformer_options={"sample_sigmas": sched_sigmas},
            )
            got_shift = float(dm_sched.last_context[0, 1, 0].item())
            if expected_active and abs(got_shift - 1.0) > 1e-6:
                errs.append(f"step {step_i} inside [0.25, 0.75) was not steered: got {got_shift}")
            if not expected_active and got_shift != 0.0:
                errs.append(f"step {step_i} outside [0.25, 0.75) was steered: got {got_shift}")

        # The reference-gate default is core's own value, so the node leaves that road alone at its
        # defaults. It is written as a number in `h3_rules`; this is what notices core moving it.
        import comfy.ldm.minimax.model as _core_model
        import h3_rules as _h3_rules

        _aug_default = _h3_rules.CONTROL_VECTOR_OPTIONAL_DEFAULTS["ref_vae_aug"]
        if _aug_default != _core_model.VISUAL_COND_TIMESTEP:
            errs.append(
                f"h3_rules ref_vae_aug default {_aug_default} is not core's VISUAL_COND_TIMESTEP "
                f"{_core_model.VISUAL_COND_TIMESTEP}"
            )

        # Wave 2: video_scale / audio_scale / split_end_percent + ref_vae_end_percent / ref_vae_aug checks
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_init, v1_path, strength=1.0, video_scale=float("nan")
            ),
            "video_scale must be finite",
            "attach_control_vector refusal on non-finite video_scale",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_init, v1_path, strength=1.0, audio_scale=float("inf")
            ),
            "audio_scale must be finite",
            "attach_control_vector refusal on non-finite audio_scale",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_init, v1_path, strength=1.0, split_end_percent=1.5
            ),
            "split_end_percent must be <= 1.0",
            "attach_control_vector refusal on split_end_percent > 1.0",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_init, v1_path, strength=1.0, ref_vae_end_percent=-0.1
            ),
            "ref_vae_end_percent must be >= 0.0",
            "attach_control_vector refusal on ref_vae_end_percent < 0.0",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.attach_control_vector(
                patcher_with_init, v1_path, strength=1.0, ref_vae_aug=1.2
            ),
            "ref_vae_aug must be <= 1.0",
            "attach_control_vector refusal on ref_vae_aug > 1.0",
        )

        class _MockAVDiffusionModel(mm_mod.MiniMaxH3Model):
            def __init__(self):
                torch.nn.Module.__init__(self)
                self.condition_proj = SimpleNamespace(
                    weight=sd_tensors["condition_proj.weight"],
                    bias=sd_tensors["condition_proj.bias"],
                )
                self.token_refiner = SimpleNamespace(
                    final_norm=SimpleNamespace(
                        weight=sd_tensors["token_refiner.final_norm.weight"]
                    )
                )
                self.contexts_seen: list[torch.Tensor] = []
                self.payloads_seen: list[dict[str, Any]] = []

            def run_step(self, x, timestep, context, transformer_options={}, **kwargs):
                self.contexts_seen.append(context.clone())
                self.payloads_seen.append(dict(kwargs.get("minimax_payload") or {}))
                c_val = context[:, 1:, 0].to(dtype=torch.float32).mean()
                return [x[0] + c_val, x[1] + c_val * 2.0]

        dm_av = _MockAVDiffusionModel()
        patcher_av = _MockPatcher(dm_av, ckpt_path)
        p_split = cv_nodes.attach_control_vector(
            patcher_av,
            v1_path,
            strength=1.0,
            mask="non_vision",
            video_scale=1.0,
            audio_scale=0.0,
            split_end_percent=0.5,
            ref_vae_end_percent=0.5,
            ref_vae_aug=0.875,
        )
        av_x = [torch.zeros((1, 2), dtype=torch.float32), torch.zeros((1, 2), dtype=torch.float32)]
        av_ctx = torch.zeros((1, 4, cv.POST_REFINER_DIM), dtype=torch.float32)
        av_tags = torch.tensor([[0, 1, 1, 1]], dtype=torch.long)
        orig_cond_lat = torch.ones((1, 16, 2, 4, 4), dtype=torch.float32)
        sentinel_refs = [{"type": "image"}]
        sentinel_layout = {"seq_len": 128}
        caller_payload = {
            "text_token_tags": av_tags,
            "cond_video_latents": [orig_cond_lat],
            "visual_cond_noise_aug": 0.999,
            "refs": sentinel_refs,
            "layout": sentinel_layout,
        }
        # Step 0 (pct = 0.0 < 0.5): inside split_end_percent and inside ref_vae_end_percent -> 2 calls, ref latents intact
        dm_av.contexts_seen.clear()
        dm_av.payloads_seen.clear()
        # The weight is read against the stream's time, which core takes from the timestep as
        # `1 - timestep / 1000` (`comfy/ldm/minimax/model.py::_forward`), so this call passes the
        # timestep as the sampler does: `sigma * 1000`, with the sigma itself in `sigmas`.
        out_step0 = p_split.invoke_diffusion_model(
            av_x,
            sched_sigmas[0:1] * 1000.0,
            av_ctx,
            minimax_payload=caller_payload,
            transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[0:1]},
        )
        if len(dm_av.contexts_seen) != 2:
            errs.append(f"split video_scale=1.0, audio_scale=0.0 at step 0 expected 2 DiT calls, got {len(dm_av.contexts_seen)}")
        if abs(float(out_step0[0].mean().item()) - 0.75) > 1e-5 or abs(float(out_step0[1].mean().item()) - 0.0) > 1e-5:
            errs.append(f"split video_scale=1.0, audio_scale=0.0 at step 0 wrong output streams: {out_step0}")
        if (
            float(dm_av.payloads_seen[0]["visual_cond_noise_aug"]) != 0.875
            or float(dm_av.payloads_seen[0]["cond_video_latents"][0].abs().sum().item()) == 0.0
        ):
            errs.append(f"ref_vae_end_percent at step 0 (inside window) did not preserve cond_video_latents or set ref_vae_aug: {dm_av.payloads_seen[0]}")

        # Step 2 (pct = 0.5 >= 0.5): outside split_end_percent and outside ref_vae_end_percent -> 1 call, visual cond latents/refs dropped, aug untouched
        dm_av.contexts_seen.clear()
        dm_av.payloads_seen.clear()
        out_step2 = p_split.invoke_diffusion_model(
            av_x,
            sched_sigmas[2:3],
            av_ctx,
            minimax_payload=caller_payload,
            transformer_options={"sample_sigmas": sched_sigmas},
        )
        if len(dm_av.contexts_seen) != 1:
            errs.append(f"outside split_end_percent at step 2 expected 1 DiT call, got {len(dm_av.contexts_seen)}")
        if (
            float(dm_av.payloads_seen[0]["visual_cond_noise_aug"]) != 0.999
            or dm_av.payloads_seen[0]["cond_video_latents"] != []
            or "refs" in dm_av.payloads_seen[0]
            or dm_av.payloads_seen[0]["layout"] is not sentinel_layout
        ):
            errs.append(f"ref_vae_end_percent at step 2 (outside window) did not drop visual cond latents/refs cleanly: {dm_av.payloads_seen[0]}")
        if (
            float(caller_payload["cond_video_latents"][0].abs().sum().item()) == 0.0
            or caller_payload["visual_cond_noise_aug"] != 0.999
            or caller_payload.get("refs") is not sentinel_refs
        ):
            errs.append("ref_vae_end_percent mutated caller's minimax_payload dict in place")

        # Real MiniMaxH3Model + PackedLayout equivalence & RoPE-preservation check:
        # Option A (dropping 'ref_img'/'cond' rows while preserving surviving 3D RoPE position_ids)
        # must match Option B (full packed sequence with -inf attention mask on 'ref_img'/'cond' K/V columns)
        # to fp32 precision, preserve audio/speaker refs ('ref_audio'/'cond_audio') and EditGuider offsets,
        # and publish a layout whose seq_len matches tokens for MiniMaxH3Sol.
        with torch.no_grad():
            from comfy.ldm.minimax.model import MiniMaxH3Model, PackedLayout
            import comfy.ops
            import torch.nn.functional as F

            h3_layout_mod = cv_nodes._repo("h3_layout")
            sol_attn_mod = cv_nodes._repo("sol_attn_h3")
            mini_dit = MiniMaxH3Model(
                hidden_size=256,
                num_layers=2,
                token_refiner_num_layers=1,
                num_attention_heads=2,
                attention_head_dim=128,
                ffn_hidden_size=512,
                latents_dim=8,
                audio_latents_dim=8,
                text_dim=128,
                timestep_input_dim=64,
                time_embed_hidden_size=128,
                time_embed_dim=128,
                dtype=torch.float32,
                device="cpu",
                operations=comfy.ops.manual_cast,
            ).requires_grad_(False)
            mini_dit.rope.inv_freq.copy_(torch.exp(-torch.arange(16, dtype=torch.float32) * 0.2))
            for p_param in mini_dit.parameters():
                p_param.copy_(torch.randn(p_param.shape, generator=gen, dtype=p_param.dtype) * 0.05)

            mini_x = [
                torch.randn((1, 8, 2, 4, 4), generator=gen, dtype=torch.float32),
                torch.randn((1, 8, 2, 3), generator=gen, dtype=torch.float32),
            ]
            mini_ctx = torch.randn((1, 6, 256), generator=gen, dtype=torch.float32)
            mini_tags = torch.tensor([[0, 0, 1, 1, 1, 1]], dtype=torch.long)
            mini_ref_img = torch.randn((1, 8, 1, 4, 4), generator=gen, dtype=torch.float32)
            mini_ref_aud = torch.randn((1, 8, 2, 2), generator=gen, dtype=torch.float32)
            mini_refs = [
                {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": mini_ref_img},
                {"kind": "audio", "ref_audio_t": 2, "audio_latent": mini_ref_aud},
            ]
            mini_layout = PackedLayout(6, 2, 4, 4, 3, refs=mini_refs)
            # Simulate EditGuider.align_positions shift (+3.0 on non-text rows) to ensure wrapper preserves it
            mini_layout.position_ids = mini_layout.position_ids.clone()
            mini_layout.position_ids[6:, 0] += 3.0
            mini_payload = {
                "cond_video_latents": [mini_ref_img],
                "cond_audio_latents": [mini_ref_aud],
                "refs": mini_refs,
                "layout": mini_layout,
                "text_token_tags": mini_tags,
            }

            ref_img_a, ref_img_b, _ = next(s for s in mini_layout.segments if s[2] == "ref_img")
            mini_mask = torch.zeros((1, 1, mini_layout.seq_len, mini_layout.seq_len), dtype=torch.float32)
            mini_mask[:, :, :, ref_img_a:ref_img_b] = float("-inf")

            def _masked_opt_attn(func, q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kw):
                qt, kt, vt = q.take(), k.take(), v.take()
                out_m = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mini_mask)
                return out_m if skip_output_reshape else out_m.transpose(1, 2).reshape(qt.shape[0], -1, heads * qt.shape[-1])

            _masked_opt_attn.container_function = lambda q, k, v, heads, **kw: _masked_opt_attn(None, q, k, v, heads, **kw)
            out_opt_b = mini_dit._forward(
                mini_x,
                torch.tensor([250.0]),
                mini_ctx,
                {"optimized_attention_override": _masked_opt_attn},
                minimax_payload=dict(mini_payload),
            )

            mini_spec = cv_nodes._AppliedVectorSpec(
                vector_name="none",
                vector=torch.zeros(256),
                strength=0.0,
                mode="add",
                mask="scene_only",
                start_percent=0.0,
                end_percent=1.0,
                metadata={},
                advisories=(),
                ref_vae_end_percent=0.5,
            )
            mini_wrap = cv_nodes._make_control_vector_wrapper((mini_spec,))
            mini_topts: dict[str, Any] = {
                "sample_sigmas": sched_sigmas,
                "sigmas": sched_sigmas[2:3],
            }
            out_opt_a = mini_wrap(
                mini_dit._forward,
                mini_x,
                torch.tensor([250.0]),
                mini_ctx,
                mini_topts,
                minimax_payload=mini_payload,
            )
            rel_layout = mini_topts.get("minimax_h3_layout")
            v_err = float((out_opt_a[0] - out_opt_b[0]).abs().max().item())
            a_err = float((out_opt_a[1] - out_opt_b[1]).abs().max().item())
            if v_err > 1e-5 or a_err > 1e-5:
                errs.append(
                    f"Option A (released PackedLayout row drop) diverged from Option B (dense -inf mask): video_err={v_err:.3e}, audio_err={a_err:.3e}"
                )
            if rel_layout is None or [s[2] for s in rel_layout.segments] != ["text", "ref_audio", "audio", "video"]:
                errs.append(f"released PackedLayout failed to drop ref_img while preserving ref_audio: {getattr(rel_layout, 'segments', None)}")
            else:
                sol_segs = h3_layout_mod.segments(mini_topts, rel_layout.seq_len)
                sink_kv, _, _ = sol_attn_mod.row_plan(sol_segs, rel_layout.seq_len, "exact_kv", None)
                if sol_segs is None or sink_kv == (0, 0):
                    errs.append(f"released PackedLayout did not satisfy h3_layout / MiniMaxH3Sol row_plan: segs={sol_segs}, sink={sink_kv}")
        if cv_nodes._rules.CONTROL_VECTOR_OPTIONAL_DEFAULTS["ref_vae_end_percent"] != 1.0:
            errs.append(
                f"CONTROL_VECTOR_OPTIONAL_DEFAULTS['ref_vae_end_percent'] must be 1.0, got {cv_nodes._rules.CONTROL_VECTOR_OPTIONAL_DEFAULTS['ref_vae_end_percent']}"
            )
        p_disabled = cv_nodes.attach_control_vector(
            patcher_av,
            v1_path,
            strength=0.0,
            ref_vae_end_percent=0.5,
            ref_vae_aug=0.5,
        )
        dm_av.contexts_seen.clear()
        dm_av.payloads_seen.clear()
        p_disabled.invoke_diffusion_model(
            av_x,
            sched_sigmas[2:3],
            av_ctx,
            minimax_payload=caller_payload,
            transformer_options={"sample_sigmas": sched_sigmas},
        )
        if (
            float(dm_av.payloads_seen[0]["visual_cond_noise_aug"]) != 0.999
            or float(dm_av.payloads_seen[0]["cond_video_latents"][0].abs().sum().item()) == 0.0
        ):
            errs.append(
                f"strength=0.0 named vector still gated cond_video_latents or modified visual_cond_noise_aug: {dm_av.payloads_seen[0]}"
            )

        # The picture's weight never leaves its rows noisier than their label. Core mixes a condition row
        # as `aug` of the picture and the rest noise and labels it `max(t_v, aug)`; the wrapper sends
        # `max(t_v, weight)`, so on every step the share core mixes and the label core writes are equal.
        from comfy.ldm.minimax.model import VISUAL_COND_TIMESTEP as _core_cond_t

        w_weight = 0.3
        p_weight = cv_nodes.attach_control_vector(patcher_av, v1_path, strength=1.0, mask="non_vision", ref_vae_aug=w_weight)
        sent: list[tuple[float, float]] = []
        for k in range(int(sched_sigmas.numel()) - 1):
            dm_av.contexts_seen.clear()
            dm_av.payloads_seen.clear()
            p_weight.invoke_diffusion_model(
                av_x,
                sched_sigmas[k : k + 1] * 1000.0,
                av_ctx,
                minimax_payload=caller_payload,
                transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[k : k + 1]},
            )
            t_v = 1.0 - float(sched_sigmas[k])
            sent.append((t_v, float(dm_av.payloads_seen[0]["visual_cond_noise_aug"])))
        for t_v, aug_sent in sent:
            label = max(t_v, aug_sent)  # core's seg_t for 'cond' and 'ref_img'
            if abs(aug_sent - max(t_v, w_weight)) > 1e-6 or abs(label - aug_sent) > 1e-6:
                errs.append(f"ref_vae_aug={w_weight}: at stream time {t_v:.3f} the wrapper sent {aug_sent:.3f}; core would label the rows {label:.3f}")
        if not any(abs(a - w_weight) < 1e-6 for _t, a in sent) or not any(a > w_weight + 1e-6 for _t, a in sent):
            errs.append(f"ref_vae_aug={w_weight}: the schedule should hold the weight early and follow the stream late, sent {sent}")
        if caller_payload["visual_cond_noise_aug"] != 0.999:
            errs.append("ref_vae_aug mutated the caller's minimax_payload in place")
        # The default is core's own, and at it the wrapper leaves the payload alone.
        p_default = cv_nodes.attach_control_vector(patcher_av, v1_path, strength=1.0, mask="non_vision")
        dm_av.payloads_seen.clear()
        p_default.invoke_diffusion_model(
            av_x,
            sched_sigmas[2:3] * 1000.0,
            av_ctx,
            minimax_payload=caller_payload,
            transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[2:3]},
        )
        if (
            dm_av.payloads_seen[0].get("visual_cond_noise_aug") != caller_payload["visual_cond_noise_aug"]
            or cv_nodes._rules.CONTROL_VECTOR_OPTIONAL_DEFAULTS["ref_vae_aug"] != _core_cond_t
        ):
            errs.append(f"default ref_vae_aug changed the payload's visual_cond_noise_aug: {dm_av.payloads_seen[0].get('visual_cond_noise_aug')}")

        # Composable node suite: MiniMaxH3LoadControlVector, MiniMaxH3WordVector,
        # MiniMaxH3Steer, MiniMaxH3ReleaseReferences, and stem deduplication
        orig_cv_paths_comp = cv_nodes.folder_paths.folder_names_and_paths.get(
            cv_nodes.CONTROL_VECTORS_FOLDER
        )
        try:
            stem_dir = tmp / "stem_lib"
            stem_dir.mkdir(exist_ok=True)
            cv.save_vector(
                stem_dir / "pair_demo__fl2va__diff_span.safetensors",
                {"vector.post_refiner": v_dir1},
                meta1,
            )
            cv.save_vector(
                stem_dir / "pair_demo__ref2va__diff_span.safetensors",
                {"vector.post_refiner": v_dir1},
                {**meta1, "family": "ref2va"},
            )
            cv.save_vector(
                stem_dir / "ref_only_demo__ref2va__diff_span.safetensors",
                {"vector.post_refiner": v_dir2},
                {**meta2, "family": "ref2va"},
            )
            cv.save_vector(
                stem_dir / "fasth3_only_demo__fasth3__diff_span.safetensors",
                {"vector.post_refiner": v_dir2},
                {**meta2, "family": "fasth3"},
            )
            cv_nodes.folder_paths.folder_names_and_paths[cv_nodes.CONTROL_VECTORS_FOLDER] = (
                [str(stem_dir)],
                {".safetensors"},
            )
            stem_opts = cv_nodes._vector_stem_options(include_none=True)
            if stem_opts != ["none", "fasth3_only_demo", "pair_demo", "ref_only_demo"]:
                errs.append(f"unexpected _vector_stem_options deduplication: {stem_opts!r}")
            # Single-family bare stem resolves to existing ref2va file (refused on synthetic custom model,
            # accepted with advisory warning on loaded video family 'fl2va'), while fasth3 refuses on 'fl2va'.
            errs += _expect_refusal(
                lambda: cv_nodes.MiniMaxH3Steer.execute(
                    model=patcher_with_init, vector="ref_only_demo", strength=1.0
                ),
                "cannot apply to loaded model of family",
                "MiniMaxH3Steer bare stem family mismatch refusal on custom synthetic model",
            )
            orig_detect_family = cv_nodes._cv.detect_family
            cv_nodes._cv.detect_family = lambda _src: "fl2va"
            try:
                (p_steer_cross,) = cv_nodes.MiniMaxH3Steer.execute(
                    model=patcher_with_init, vector="ref_only_demo", strength=1.0
                )
                if not isinstance(p_steer_cross, _MockPatcher):
                    errs.append(f"MiniMaxH3Steer cross-video ref2va stem did not return model: {type(p_steer_cross)}")
                errs += _expect_refusal(
                    lambda: cv_nodes.MiniMaxH3Steer.execute(
                        model=patcher_with_init, vector="fasth3_only_demo", strength=1.0
                    ),
                    "cannot apply to loaded model of family 'fl2va'",
                    "MiniMaxH3Steer bare stem family mismatch refusal on non-compatible fasth3 vector",
                )
            finally:
                cv_nodes._cv.detect_family = orig_detect_family
            # Standalone + chained MiniMaxH3Steer bitwise equivalence with MiniMaxH3ApplyControlVectors
            (p_steer_1,) = cv_nodes.MiniMaxH3Steer.execute(
                model=patcher_with_init,
                vector="pair_demo",
                strength=1.0,
                mode="add",
                target="non_vision",
            )
            (loaded_v2_spec,) = cv_nodes.MiniMaxH3LoadControlVector.execute(
                vector=str(v2_path)
            )
            (p_steer_2,) = cv_nodes.MiniMaxH3Steer.execute(
                model=p_steer_1,
                vector="none",
                strength=1.0,
                mode="add",
                target="non_vision",
                custom_vector=loaded_v2_spec,
            )
            p_steer_2.invoke_diffusion_model(
                x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
            )
            if dm.last_context is None or not torch.equal(dm.last_context, expected_shifted):
                errs.append("chained MiniMaxH3Steer did not match MiniMaxH3ApplyControlVectors bitwise")

            # Hold wire bitwise equivalence: Steer(vector='pair_demo', hold_vector=loaded_v2_spec)
            # vs ApplyControlVectors(v1, add) -> ApplyControlVectors(v2, hold)
            (p_steer_hold,) = cv_nodes.MiniMaxH3Steer.execute(
                model=patcher_with_init,
                vector="pair_demo",
                strength=1.25,
                mode="add_norm_matched",
                target="non_vision",
                hold_alpha=0.85,
                hold_vector=loaded_v2_spec,
            )
            p_steer_hold.invoke_diffusion_model(
                x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
            )
            ctx_from_steer_hold = dm.last_context.clone()
            (p_leg_add,) = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
                model=patcher_with_init,
                vector_name=str(v1_path),
                strength=1.25,
                mode="add_norm_matched",
                mask="non_vision",
            )
            (p_leg_hold,) = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
                model=p_leg_add,
                vector_name=str(v2_path),
                strength=0.85,
                mode="hold",
                mask="non_vision",
            )
            p_leg_hold.invoke_diffusion_model(
                x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
            )
            if not torch.equal(ctx_from_steer_hold, dm.last_context):
                errs.append("MiniMaxH3Steer(hold_vector=...) did not match 2-node mode='hold' bitwise")

            # Muted Steer (strength=0.0) with hold_vector after a Steer on a different target must be a clean no-op
            (p_sound,) = cv_nodes.MiniMaxH3Steer.execute(
                model=patcher_with_init,
                vector="pair_demo",
                strength=1.0,
                target="non_vision",
            )
            (p_muted_second,) = cv_nodes.MiniMaxH3Steer.execute(
                model=p_sound,
                vector="pair_demo",
                strength=0.0,
                target="scene_only",
                hold_vector=loaded_v2_spec,
            )
            if p_muted_second is p_sound:
                errs.append("MiniMaxH3Steer(strength=0.0) must still return a cloned model")

            # Refusals on MiniMaxH3Steer, MiniMaxH3LoadControlVector, MiniMaxH3WordVector
            errs += _expect_refusal(
                lambda: cv_nodes.MiniMaxH3Steer.execute(
                    model=patcher_with_init,
                    vector="pair_demo",
                    custom_vector=loaded_v2_spec,
                ),
                "received both custom_vector and vector=",
                "MiniMaxH3Steer refusal when both custom_vector and vector != 'none' are passed",
            )
            errs += _expect_refusal(
                lambda: cv_nodes.MiniMaxH3Steer.execute(
                    model=patcher_with_init,
                    vector="pair_demo",
                    mode="project_out",
                    hold_vector=loaded_v2_spec,
                ),
                "hold_vector only applies to additive modes",
                "MiniMaxH3Steer refusal when hold_vector is wired with mode='project_out'",
            )
            errs += _expect_refusal(
                lambda: cv_nodes.MiniMaxH3LoadControlVector.execute(vector="none"),
                "requires selecting a control vector",
                "MiniMaxH3LoadControlVector refusal on vector='none'",
            )
            errs += _expect_refusal(
                lambda: cv_nodes.MiniMaxH3WordVector.execute(words="   "),
                "requires non-empty 'words'",
                "MiniMaxH3WordVector refusal on empty words",
            )
            if cv_nodes._j_lens.bundle_available():
                (w_spec,) = cv_nodes.MiniMaxH3WordVector.execute(
                    words="snow, blizzard",
                    hold_words="dark",
                    hold_alpha=0.75,
                )
                (p_w_steer,) = cv_nodes.MiniMaxH3Steer.execute(
                    model=patcher_with_init,
                    vector="none",
                    strength=1.5,
                    target="non_vision",
                    custom_vector=w_spec,
                )
                p_w_steer.invoke_diffusion_model(
                    x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
                )
                ctx_w_steer = dm.last_context.clone()
                (p_w_leg,) = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
                    model=patcher_with_init,
                    vector_name="none",
                    strength=1.5,
                    mask="non_vision",
                    words="snow, blizzard",
                    hold_words="dark",
                    hold_alpha=0.75,
                )
                p_w_leg.invoke_diffusion_model(
                    x_in, t_in, ctx_in, minimax_payload={"text_token_tags": tags}
                )
                if not torch.equal(ctx_w_steer, dm.last_context):
                    errs.append("MiniMaxH3WordVector -> MiniMaxH3Steer did not match inline words bitwise")

            # Stream isolation on MiniMaxH3Steer: 'video_only' keeps audio unsteered even on late steps
            (p_vid_only,) = cv_nodes.MiniMaxH3Steer.execute(
                model=patcher_av,
                vector="pair_demo",
                strength=1.0,
                mode="add",
                target="non_vision",
                streams="video_only",
            )
            dm_av.contexts_seen.clear()
            out_vo = p_vid_only.invoke_diffusion_model(
                av_x,
                sched_sigmas[3:4],
                av_ctx,
                minimax_payload=caller_payload,
                transformer_options={"sample_sigmas": sched_sigmas},
            )
            if (
                len(dm_av.contexts_seen) != 2
                or torch.equal(dm_av.contexts_seen[0], av_ctx)
                or not torch.equal(dm_av.contexts_seen[1], av_ctx)
                or float(out_vo[1].abs().sum().item()) != 0.0
            ):
                errs.append(f"MiniMaxH3Steer(streams='video_only') failed late-step audio isolation: calls={len(dm_av.contexts_seen)}, out={out_vo}")

            # MiniMaxH3ReleaseReferences standalone (no control vector)
            (p_rel_ref,) = cv_nodes.MiniMaxH3ReleaseReferences.execute(
                model=patcher_av,
                end_percent=0.5,
                clean_level=0.65,
            )
            dm_av.payloads_seen.clear()
            p_rel_ref.invoke_diffusion_model(
                av_x,
                sched_sigmas[0:1] * 1000.0,
                av_ctx,
                minimax_payload=caller_payload,
                transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[0:1]},
            )
            if abs(float(dm_av.payloads_seen[0]["visual_cond_noise_aug"]) - 0.65) > 1e-6:
                errs.append(f"MiniMaxH3ReleaseReferences early step expected visual_cond_noise_aug=0.65, got {dm_av.payloads_seen[0]['visual_cond_noise_aug']}")
            dm_av.payloads_seen.clear()
            p_rel_ref.invoke_diffusion_model(
                av_x,
                sched_sigmas[3:4] * 1000.0,
                av_ctx,
                minimax_payload=caller_payload,
                transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[3:4]},
            )
            if len(dm_av.payloads_seen[0].get("cond_video_latents", [])) != 0:
                errs.append(f"MiniMaxH3ReleaseReferences late step did not drop cond_video_latents: {dm_av.payloads_seen[0]}")

            # MiniMaxH3ReleaseReferences audio-guide release + shifted audio_clean_level (preserving ref_audio)
            from comfy.ldm.minimax.model import PackedLayout
            kf_aud_lat = torch.ones((1, 32, 2, 4), dtype=torch.float32) * 2.0
            ref_aud_lat = torch.ones((1, 32, 2, 6), dtype=torch.float32) * 3.0
            aud_kf_list = [{"resolved_frame_index": 0, "audio_latent": kf_aud_lat}]
            aud_ref_list = [{"kind": "audio", "ref_audio_t": 6, "audio_latent": ref_aud_lat}]
            aud_layout = PackedLayout(
                int(av_ctx.shape[1]),
                2,
                4,
                4,
                8,
                keyframes=aud_kf_list,
                refs=aud_ref_list,
            )
            aud_caller_payload = {
                "keyframes": aud_kf_list,
                "refs": aud_ref_list,
                "cond_audio_latents": [kf_aud_lat, ref_aud_lat],
                "layout": aud_layout,
                "minimax_token_tags": torch.ones((1, int(av_ctx.shape[1])), dtype=torch.long),
            }
            (p_rel_aud,) = cv_nodes.MiniMaxH3ReleaseReferences.execute(
                model=patcher_av,
                end_percent=1.0,
                clean_level=0.999,
                audio_end_percent=0.5,
                audio_clean_level=0.40,
            )
            # Early step (step 0, sigma_v=1.0 -> sigma_a=1.0 -> t_a=0.0): max(0.40, 0.0) = 0.40, both audio latents held
            dm_av.payloads_seen.clear()
            p_rel_aud.invoke_diffusion_model(
                av_x,
                torch.tensor([1000.0]),
                av_ctx,
                minimax_payload=aud_caller_payload,
                transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[0:1]},
            )
            p0_aud = dm_av.payloads_seen[0]
            if abs(float(p0_aud.get("audio_cond_noise_aug", -1.0)) - 0.40) > 1e-6 or len(p0_aud.get("cond_audio_latents", ())) != 2:
                errs.append(f"MiniMaxH3ReleaseReferences step 0 audio_clean_level failed: {p0_aud}")
            # Step 1 at sigma_v=0.80 -> under shift_v=12, shift_a=3, sigma_a=0.50 -> t_a=0.50 -> max(0.40, 0.50) = 0.50
            dm_av.payloads_seen.clear()
            p_rel_aud.invoke_diffusion_model(
                av_x,
                torch.tensor([800.0]),
                av_ctx,
                minimax_payload=aud_caller_payload,
                transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[1:2]},
            )
            p1_aud = dm_av.payloads_seen[0]
            if abs(float(p1_aud.get("audio_cond_noise_aug", -1.0)) - 0.50) > 1e-6:
                errs.append(f"MiniMaxH3ReleaseReferences shifted audio_stream_time clamp expected 0.50 at sigma_v=0.80, got {p1_aud.get('audio_cond_noise_aug')}")
            # Late step (step 3, pct=0.75 >= 0.50): cond_audio dropped (seq_len reduced by 8), ref_audio preserved!
            dm_av.payloads_seen.clear()
            p_rel_aud.invoke_diffusion_model(
                av_x,
                sched_sigmas[3:4] * 1000.0,
                av_ctx,
                minimax_payload=aud_caller_payload,
                transformer_options={"sample_sigmas": sched_sigmas, "sigmas": sched_sigmas[3:4]},
            )
            p3_aud = dm_av.payloads_seen[0]
            rel_aud_lats = p3_aud.get("cond_audio_latents", [])
            rel_aud_kinds = [k for _a, _b, k in p3_aud["layout"].segments]
            if (
                len(rel_aud_lats) != 1
                or not torch.equal(rel_aud_lats[0], ref_aud_lat)
                or "cond_audio" in rel_aud_kinds
                or "ref_audio" not in rel_aud_kinds
                or p3_aud["layout"].seq_len != aud_layout.seq_len - 8
                or "keyframes" in p3_aud
            ):
                errs.append(f"MiniMaxH3ReleaseReferences late step did not drop cond_audio cleanly while preserving ref_audio: kinds={rel_aud_kinds}, lats={len(rel_aud_lats)}")
        finally:
            if orig_cv_paths_comp is not None:
                cv_nodes.folder_paths.folder_names_and_paths[
                    cv_nodes.CONTROL_VECTORS_FOLDER
                ] = orig_cv_paths_comp
            cv_nodes.folder_paths.filename_list_cache.pop(cv_nodes.CONTROL_VECTORS_FOLDER, None)
            cv_nodes.folder_paths.cache_helper.clear()

        # Wave 2: match_media_pair_geometry, make_control_vector_from_media_pairs, MiniMaxH3MakeMediaControlVector, and CLI make-media
        img_a_raw = torch.rand((2, 90, 160, 3), generator=gen, dtype=torch.float32) * 0.4 + 0.6
        img_b_raw = torch.rand((2, 140, 100, 3), generator=gen, dtype=torch.float32) * 0.4
        matched_a, matched_b, (tw, th) = cv_nodes.match_media_pair_geometry(
            img_a_raw, img_b_raw, short_edge=224
        )
        if (
            matched_a.shape != matched_b.shape
            or matched_a.shape != (2, th, tw, 3)
            or tw % 32 != 0
            or th % 32 != 0
            or min(tw, th) != 224
        ):
            errs.append(
                f"match_media_pair_geometry failed: a={tuple(matched_a.shape)}, b={tuple(matched_b.shape)}, target=({tw}, {th})"
            )
        errs += _expect_refusal(
            lambda: cv_nodes.match_media_pair_geometry(
                img_a_raw[:1], img_b_raw, short_edge=224
            ),
            "same frame/batch count",
            "match_media_pair_geometry refusal on mismatched batch count",
        )
        errs += _expect_refusal(
            lambda: cv_nodes.match_media_pair_geometry(
                img_a_raw, img_b_raw, short_edge=16
            ),
            "short_edge must be >= 32",
            "match_media_pair_geometry refusal on short_edge < 32",
        )

        # End-to-end make_control_vector_from_media_pairs & MiniMaxH3MakeMediaControlVector.execute
        orig_cv_paths_m = cv_nodes.folder_paths.folder_names_and_paths.get(
            cv_nodes.CONTROL_VECTORS_FOLDER
        )
        try:
            cv_nodes.folder_paths.folder_names_and_paths[cv_nodes.CONTROL_VECTORS_FOLDER] = (
                [str(tmp)],
                {".safetensors"},
            )
            media_scene_txt = (
                "Keep the woman from <Picture 1> unchanged in pose, expression, and clothing, "
                "and place her on a sunlit alpine stone terrace overlooking snow-dusted peaks under crisp morning light."
            )
            for m_pool in ("scene_text", "vision_tokens", "all_rows"):
                m_out = cv_nodes.MiniMaxH3MakeMediaControlVector.execute(
                    model=patcher_for_make,
                    clip=mock_clip,
                    image_a=img_a_raw[:1] if m_pool == "scene_text" else img_a_raw,
                    image_b=img_b_raw[:1] if m_pool == "scene_text" else img_b_raw,
                    output_name=f"unit_media_{m_pool}",
                    pooling=m_pool,
                    short_edge=224,
                    scene_prompt=media_scene_txt,
                    overwrite=True,
                )
                m_sf = tmp / m_out[0]
                if not isinstance(m_out[2], cv_nodes.H3VectorSpec) or m_out[2].vector_name != m_out[0]:
                    errs.append(f"MiniMaxH3MakeMediaControlVector slot 2 expected H3VectorSpec({m_out[0]!r}), got {m_out[2]!r}")
                if not m_sf.is_file() or not m_sf.with_suffix(".md").is_file():
                    errs.append(f"MiniMaxH3MakeMediaControlVector({m_pool}) did not write .safetensors and .md")
                else:
                    mt, mm = cv.load_vector(m_sf)
                    if "vector.post_refiner" not in mt or mm["measured_under"]["pooling"] != m_pool:
                        errs.append(f"MiniMaxH3MakeMediaControlVector({m_pool}) metadata/tensor mismatch: {mm}")
                    if (
                        mm["measured_under"].get("prefix") != {"media_contrast_grid": f"{tw}x{th}"}
                        or mm["pairs"]["pair_spans"][0].get("qwen_view_size") != [tw, th]
                    ):
                        errs.append(f"MiniMaxH3MakeMediaControlVector({m_pool}) missing media_contrast_grid provenance: {mm}")
                    if "erasure.vr" in mt or "erasure.mu_a" in mt:
                        errs.append(
                            f"MiniMaxH3MakeMediaControlVector({m_pool}) with {img_a_raw.shape[0]} pairs (< MIN_ERASURE_PAIRS={cv.MIN_ERASURE_PAIRS}) "
                            f"unexpectedly attached erasure tensors: {sorted(mt.keys())}"
                        )
            media_vis_p, _ = cv_nodes.make_control_vector_from_media_pairs(
                image_a=img_a_raw,
                image_b=img_b_raw,
                model=patcher_for_make,
                clip=mock_clip,
                output_name="unit_media_vis_explicit",
                pooling="vision_tokens",
                short_edge=224,
                scene_prompt=media_scene_txt,
                overwrite=True,
                min_erasure_pairs=2,
            )
            mt_vis, mm_vis = cv.load_vector(media_vis_p)
            if "erasure.vr" not in mt_vis or "erasure.mu_a" not in mt_vis:
                errs.append(f"make_control_vector_from_media_pairs(min_erasure_pairs=2) missing erasure.vr/mu_a: {sorted(mt_vis.keys())}")
            media_per_pair_p, media_per_pair_rep = cv_nodes.make_control_vector_from_media_pairs(
                image_a=img_a_raw,
                image_b=img_b_raw,
                model=patcher_for_make,
                clip=mock_clip,
                output_name="unit_media_per_pair_prompts",
                pooling="scene_text",
                short_edge=224,
                scene_prompts=[
                    "A rainy stone alley glowing under warm streetlamps.",
                    "A sunlit wooden pier overlooking calm blue harbor water at noon.",
                ],
                overwrite=True,
                min_erasure_pairs=99,
            )
            pp_spans = media_per_pair_rep["pair_spans"]
            if len(pp_spans) != 2 or pp_spans[0]["len_a"] == pp_spans[1]["len_a"]:
                errs.append(f"make_control_vector_from_media_pairs(scene_prompts) did not encode distinct per-pair prompts: {pp_spans!r}")
            errs += _expect_refusal(
                lambda: cv_nodes.make_control_vector_from_media_pairs(
                    image_a=img_a_raw,
                    image_b=img_b_raw,
                    model=patcher_for_make,
                    clip=mock_clip,
                    output_name="bad_media_prompts_len",
                    pooling="scene_text",
                    scene_prompts=["only one prompt"],
                    output_dir=tmp,
                ),
                "must match media pair count",
                "make_control_vector_from_media_pairs refusal on mismatched scene_prompts length",
            )
            errs += _expect_refusal(
                lambda: cv_nodes.make_control_vector_from_media_pairs(
                    image_a=img_a_raw,
                    image_b=img_b_raw,
                    model=patcher_for_make,
                    clip=mock_clip,
                    output_name="bad_media_empty_scene",
                    pooling="vision_tokens",
                    scene_prompt="",
                    output_dir=tmp,
                ),
                "scene_prompt is required",
                "make_control_vector_from_media_pairs refusal on empty scene_prompt",
            )
            errs += _expect_refusal(
                lambda: cv_nodes.make_control_vector_from_media_pairs(
                    image_a=img_a_raw,
                    image_b=img_b_raw,
                    model=patcher_for_make,
                    clip=mock_clip,
                    output_name="bad_media_pool",
                    pooling="diff_span",
                    scene_prompt=media_scene_txt,
                    output_dir=tmp,
                ),
                "pooling must be one of",
                "make_control_vector_from_media_pairs refusal on invalid pooling",
            )
            # CLI cmd_make_media --hold scrubs both vector.post_refiner and erasure.{mu_d,vr,diag}:
            import argparse as _argparse_mm
            import copy as _copy_mm
            from unittest import mock as _mock_mm
            from bench.control_vector import helpers as _cv_helpers, make_cmds as _cv_make_cmds
            hold_vec = torch.zeros(cv.POST_REFINER_DIM, dtype=torch.float32)
            hold_vec[0] = 1.0
            hold_sf = tmp / "unit_media_hold__ref2va.safetensors"
            hold_meta = _copy_mm.deepcopy(mm_vis)
            hold_meta["name"] = "unit_media_hold"
            cv.save_vector(
                hold_sf,
                {"vector.post_refiner": hold_vec},
                hold_meta,
                overwrite=True,
            )
            seed_tensors = {
                "vector.post_refiner": torch.cat([torch.tensor([3.0, 4.0]), torch.zeros(cv.POST_REFINER_DIM - 2)]),
                "erasure.mu_d": torch.cat([torch.tensor([3.0, 4.0]), torch.zeros(cv.POST_REFINER_DIM - 2)]),
                "erasure.vr": hold_vec.unsqueeze(0).clone(),
                "erasure.diag": torch.tensor([0.9], dtype=torch.float32),
            }
            seed_meta = _copy_mm.deepcopy(mm_vis)
            seed_meta["name"] = "unit_cli_media_erasure_hold"
            cli_out_sf = tmp / "unit_cli_media_erasure_hold__ref2va.safetensors"
            cv.save_vector(cli_out_sf, seed_tensors, seed_meta, overwrite=True)
            mm_args = _argparse_mm.Namespace(
                pooling="vision_tokens",
                image_a=["a0.png", "a1.png"],
                image_b=["b0.png", "b1.png"],
                short_edge=224,
                dit="dummy_dit.safetensors",
                unet=None,
                families=None,
                encoder="dummy_enc.safetensors",
                lora=None,
                device="cpu",
                refiner_device="cpu",
                out_dir=str(tmp),
                output_name="unit_cli_media_erasure_hold",
                scene_prompt=media_scene_txt,
                overwrite=True,
                hold=[str(hold_sf)],
                hold_words="",
                hold_alpha=1.0,
                no_lora=True,
                _clip_override=mock_clip,
                _model_override=patcher_for_make,
            )
            fake_rep = {
                "qwen_view_size": [224, 224],
                "metadata": seed_meta,
            }
            with (
                _mock_mm.patch.object(_cv_make_cmds, "_load_image_tensor_list", return_value=[img_a_raw[:1], img_a_raw[1:2]]),
                _mock_mm.patch.object(_cv_helpers.folder_paths, "get_full_path_or_raise", return_value=str(cli_out_sf)),
                _mock_mm.patch.object(cv, "detect_family", return_value="ref2va"),
                _mock_mm.patch.object(cv_nodes, "make_control_vector_from_media_pairs", return_value=(cli_out_sf, fake_rep)),
            ):
                _cv_make_cmds.cmd_make_media(mm_args)
            held_t, held_m = cv.load_vector(cli_out_sf)
            if abs(float(held_t["vector.post_refiner"][0].item())) > 1e-5:
                errs.append(f"cmd_make_media --hold did not scrub vector.post_refiner[0]: {held_t['vector.post_refiner'][0].item()}")
            if "erasure.mu_d" in held_t and abs(float(held_t["erasure.mu_d"][0].item())) > 1e-5:
                errs.append(f"cmd_make_media --hold did not scrub erasure.mu_d[0]: {held_t['erasure.mu_d'][0].item()}")
            if "erasure.vr" in held_t:
                errs.append(f"cmd_make_media --hold did not drop/orthogonalize parallel erasure.vr: {held_t['erasure.vr'].shape}")
            if not held_m.get("provenance", {}).get("applied_holds", {}).get("holds"):
                errs.append(f"cmd_make_media --hold missing provenance.applied_holds: {held_m.get('provenance')}")

            # CLI make-media --scene-prompts (repeatable flag, JSON array file, newline @file) & count check:
            from bench.control_vector import cli as _cv_cli_mm
            ns_mm = _cv_cli_mm.build_parser().parse_args(
                [
                    "make-media",
                    "--image-a",
                    "a0.png,a1.png",
                    "--image-b",
                    "b0.png,b1.png",
                    "--scene-prompts",
                    "p1",
                    "--scene-prompts",
                    "p2",
                ]
            )
            if getattr(ns_mm, "scene_prompts", None) != ["p1", "p2"]:
                errs.append(f"make-media --scene-prompts CLI parse failed: {getattr(ns_mm, 'scene_prompts', None)!r}")
            json_sp_path = tmp / "scene_prompts.json"
            txt_sp_path = tmp / "scene_prompts.txt"
            import json as _json_sp
            json_sp_path.write_text(_json_sp.dumps(["first scene prompt", "second scene prompt"]), encoding="utf-8")
            txt_sp_path.write_text("first line prompt\n\nsecond line prompt\n", encoding="utf-8")
            if _cv_make_cmds._resolve_scene_prompts_arg([str(json_sp_path)]) != ["first scene prompt", "second scene prompt"]:
                errs.append("_resolve_scene_prompts_arg failed JSON array file load")
            if _cv_make_cmds._resolve_scene_prompts_arg([f"@{txt_sp_path}"]) != ["first line prompt", "second line prompt"]:
                errs.append("_resolve_scene_prompts_arg failed @newline file load")
            captured_mm_kwargs: dict[str, Any] = {}
            def _capture_make_media(**kw: Any):
                captured_mm_kwargs.update(kw)
                return cli_out_sf, fake_rep
            mm_sp_args = _copy_mm.copy(mm_args)
            mm_sp_args.hold = None
            mm_sp_args.hold_words = ""
            mm_sp_args.scene_prompts = ["prompt one", "prompt two"]
            with (
                _mock_mm.patch.object(_cv_make_cmds, "_load_image_tensor_list", return_value=[img_a_raw[:1], img_a_raw[1:2]]),
                _mock_mm.patch.object(_cv_helpers.folder_paths, "get_full_path_or_raise", return_value=str(cli_out_sf)),
                _mock_mm.patch.object(cv, "detect_family", return_value="ref2va"),
                _mock_mm.patch.object(cv_nodes, "make_control_vector_from_media_pairs", side_effect=_capture_make_media),
            ):
                _cv_make_cmds.cmd_make_media(mm_sp_args)
            if captured_mm_kwargs.get("scene_prompts") != ["prompt one", "prompt two"]:
                errs.append(f"cmd_make_media did not forward scene_prompts: {captured_mm_kwargs.get('scene_prompts')!r}")
            mm_sp_bad = _copy_mm.copy(mm_sp_args)
            mm_sp_bad.scene_prompts = ["only one prompt"]
            try:
                with (
                    _mock_mm.patch.object(_cv_make_cmds, "_load_image_tensor_list", return_value=[img_a_raw[:1], img_a_raw[1:2]]),
                    _mock_mm.patch.object(_cv_helpers.folder_paths, "get_full_path_or_raise", return_value=str(cli_out_sf)),
                    _mock_mm.patch.object(cv, "detect_family", return_value="ref2va"),
                ):
                    _cv_make_cmds.cmd_make_media(mm_sp_bad)
                errs.append("cmd_make_media did not refuse --scene-prompts count mismatch")
            except ValueError as _exc_mm_cnt:
                if "must match media pair count" not in str(_exc_mm_cnt):
                    errs.append(f"cmd_make_media mismatch message unexpected: {_exc_mm_cnt}")
        finally:
            if orig_cv_paths_m is not None:
                cv_nodes.folder_paths.folder_names_and_paths[
                    cv_nodes.CONTROL_VECTORS_FOLDER
                ] = orig_cv_paths_m
            cv_nodes.folder_paths.filename_list_cache.pop(cv_nodes.CONTROL_VECTORS_FOLDER, None)
            cv_nodes.folder_paths.cache_helper.clear()

    # 4. Generated workflow arm check (build_control_vector_arm, gate arms, probe arms, LayerNormMatch)
    arm = bw.build_control_vector_arm(
        "t2v", vector_name="film_16mm_1974__fl2va.safetensors", strength=0.75
    )
    arm_words_only = bw.build_api(
        "t2v",
        control_vector=dict(
            words="neon, rain",
            against_words="daylight",
            strength=1.5,
        ),
    )
    if (
        arm_words_only.get("115", {}).get("class_type") != "MiniMaxH3Steer"
        or arm_words_only["115"]["inputs"].get("vector") != "none"
        or arm_words_only["115"]["inputs"].get("custom_vector") != ["136", 0]
        or "125" in arm_words_only
        or arm_words_only.get("136", {}).get("class_type") != "MiniMaxH3WordVector"
        or arm_words_only["9"]["inputs"].get("model") != ["115", 0]
    ):
        errs.append(f"build_api(words-only) did not wire single node 115 + WordVector 136: {arm_words_only.get('115')}")

    arm_wave2 = bw.build_api(
        "t2v",
        control_vector=dict(
            vector_name="film_16mm_1974__fl2va.safetensors",
            strength=1.5,
            video_scale=1.0,
            audio_scale=0.0,
            ref_vae_end_percent=0.5,
            ref_vae_aug=0.95,
            words="neon, rain",
            against_words="daylight",
            hold_vector="chaos_panic",
        ),
    )
    if (
        arm_wave2.get("115", {}).get("class_type") != "MiniMaxH3Steer"
        or arm_wave2["115"]["inputs"].get("streams") != "video_only"
        or arm_wave2["115"]["inputs"].get("vector") != "film_16mm_1974"
        or "custom_vector" in arm_wave2["115"]["inputs"]
        or arm_wave2["115"]["inputs"].get("hold_vector") != ["140", 0]
        or arm_wave2.get("125", {}).get("class_type") != "MiniMaxH3Steer"
        or arm_wave2["125"]["inputs"].get("model") != ["115", 0]
        or arm_wave2["125"]["inputs"].get("vector") != "none"
        or arm_wave2["125"]["inputs"].get("custom_vector") != ["136", 0]
        or arm_wave2["125"]["inputs"].get("hold_vector") != ["140", 0]
        or arm_wave2.get("136", {}).get("class_type") != "MiniMaxH3WordVector"
        or arm_wave2["136"]["inputs"].get("words") != "neon, rain"
        or arm_wave2["136"]["inputs"].get("against_words") != "daylight"
        or arm_wave2.get("140", {}).get("class_type") != "MiniMaxH3LoadControlVector"
        or arm_wave2["140"]["inputs"].get("vector") != "chaos_panic"
        or arm_wave2.get("135", {}).get("class_type") != "MiniMaxH3ReleaseReferences"
        or arm_wave2["135"]["inputs"].get("model") != ["125", 0]
        or arm_wave2["135"]["inputs"].get("end_percent") != 0.5
        or arm_wave2["135"]["inputs"].get("clean_level") != 0.95
        or arm_wave2["9"]["inputs"].get("model") != ["135", 0]
    ):
        errs.append(
            f"build_api(vector+words) did not split 115 -> 125 + WordVector 136 + LoadControlVector 140 + ReleaseReferences 135: "
            f"115={arm_wave2.get('115')}, 125={arm_wave2.get('125')}, 135={arm_wave2.get('135')}, 136={arm_wave2.get('136')}, 140={arm_wave2.get('140')}"
        )
    if "115" not in arm or arm["115"]["class_type"] != "MiniMaxH3Steer":
        errs.append("build_control_vector_arm did not emit node 115 MiniMaxH3Steer")
    if arm["9"]["inputs"]["model"] != ["115", 0]:
        errs.append(f"BasicGuider model input is {arm['9']['inputs']['model']}, expected ['115', 0]")
    if (
        arm["115"]["inputs"]["vector"] != "film_16mm_1974"
        or arm["115"]["inputs"]["strength"] != 0.75
        or arm["115"]["inputs"]["target"] != "scene_only"
        or arm["115"]["inputs"]["mode"] != "add_norm_matched_erasure"
        or arm["115"]["inputs"]["start_percent"] != 0.0
        or arm["115"]["inputs"]["end_percent"] != 1.0
        or arm["115"]["inputs"]["streams"] != "both"
    ):
        errs.append(f"unexpected node 115 inputs: {arm['115']['inputs']}")
    if "MiniMaxH3SageAttention" in {n["class_type"] for n in arm.values()}:
        errs.append("build_control_vector_arm enabled SageAttention in the base arm")

    dual_arm = bw.build_api(
        "t2v",
        control_vector=[
            ("film_16mm_1974__fl2va.safetensors", 1.8),
            ("chaos_panic__fl2va.safetensors", 2.2),
        ],
    )
    if (
        dual_arm.get("115", {}).get("class_type") != "MiniMaxH3Steer"
        or dual_arm.get("125", {}).get("class_type") != "MiniMaxH3Steer"
        or dual_arm["115"]["inputs"]["vector"] != "film_16mm_1974"
        or dual_arm["125"]["inputs"]["vector"] != "chaos_panic"
        or dual_arm["125"]["inputs"]["model"] != ["115", 0]
        or dual_arm["9"]["inputs"]["model"] != ["125", 0]
        or dual_arm["115"]["inputs"]["strength"] != 1.8
        or dual_arm["125"]["inputs"]["strength"] != 2.2
    ):
        errs.append("build_api with 2-element control_vector list did not chain nodes 115 -> 125 -> BasicGuider (9)")

    h3img_cv_arm = bw.build_h3_image_api(
        "h3img_edit",
        control_vector=dict(
            vector_name="film_16mm_1974__fl2va__diff_span__lora_2a8c2b52.safetensors",
            strength=1.15,
            ref_vae_end_percent=1.0,
            ref_vae_aug=0.999,
        ),
    )
    if (
        h3img_cv_arm.get("115", {}).get("class_type") != "MiniMaxH3Steer"
        or h3img_cv_arm["115"]["inputs"].get("vector") != "film_16mm_1974"
        or h3img_cv_arm["115"]["inputs"].get("model") != ["58", 0]
        or h3img_cv_arm.get("135", {}).get("class_type") != "MiniMaxH3ReleaseReferences"
        or h3img_cv_arm["135"]["inputs"].get("model") != ["115", 0]
        or h3img_cv_arm["9"]["inputs"].get("model") != ["135", 0]
        or h3img_cv_arm["115"]["inputs"].get("strength") != 1.15
    ):
        errs.append(f"build_h3_image_api(control_vector=...) did not wire 58 -> 115 -> 135 -> BasicGuider (9): {h3img_cv_arm.get('115')}")
    if "fields" in h3img_cv_arm["115"]["inputs"]:
        errs.append("a control_vector spec with no fields wrote a fields input onto node 115")

    # A `fields` selection in a spec: written as the node's multi-select takes it in an API graph
    # (`{"__value__": [...]}`; a plain list would be read as a link and refused), in prompt order
    # whatever order it was given in; left off when empty; refused when a field is unknown.
    cv_spec = dict(vector="film_16mm_1974", strength=1.15)
    for given, want in (
        (["summary", "subject_definitions"], {"__value__": ["subject_definitions", "summary"]}),
        ("description", {"__value__": ["description"]}),
        ({"__value__": ["overall_soundscape"]}, {"__value__": ["overall_soundscape"]}),
        ([], None),
        (None, None),
    ):
        got = bw.build_h3_image_api("h3img_edit", control_vector=dict(cv_spec, fields=given))["115"]["inputs"].get("fields")
        if got != want:
            errs.append(f"control_vector fields={given!r} wrote {got!r} onto node 115, expected {want!r}")
    arm_fields = bw.build_control_vector_arm("t2v", vector_name="film_16mm_1974__fl2va.safetensors", strength=1.0, fields=["description"])
    if arm_fields["115"]["inputs"].get("fields") != {"__value__": ["description"]} or arm_fields["115"]["inputs"].get("target") != "scene_only":
        errs.append(f"build_control_vector_arm(fields=...) did not write the selection beside target: {arm_fields['115']['inputs']}")
    try:
        bw.build_h3_image_api("h3img_edit", control_vector=dict(cv_spec, fields=["wardrobe"]))
        errs.append("control_vector fields with an unknown field was not refused")
    except SystemExit as exc:
        if "unknown prompt field" not in str(exc):
            errs.append(f"control_vector fields with an unknown field was refused for another reason: {exc}")

    gate_arms = bw.build_control_vector_gate_arms(
        "t2v",
        vector_name="film_16mm_1974__fl2va.safetensors",
    )
    if set(gate_arms) != {"base", "edit", "s0p5", "s1", "s2", "sneg1"}:
        errs.append(f"build_control_vector_gate_arms keys mismatch: {sorted(gate_arms)}")
    if gate_arms["base"]["115"]["inputs"]["strength"] != 0.0 or gate_arms["s2"]["115"]["inputs"]["strength"] != 2.0:
        errs.append("build_control_vector_gate_arms strengths mismatch")

    probe_e42 = bw.build_control_vector_probe_arm(
        "t2v",
        late_prompt="integrated_multimodal_description: [Shot 1] Close shot.\n\noverall_soundscape: Wind.",
        switch_percent=0.5,
    )
    if (
        probe_e42.get("117", {}).get("class_type") != "ConditioningSetTimestepRange"
        or probe_e42.get("118", {}).get("class_type") != "ConditioningSetTimestepRange"
        or probe_e42.get("119", {}).get("class_type") != "ConditioningCombine"
        or probe_e42["9"]["inputs"]["conditioning"] != ["119", 0]
    ):
        errs.append("build_control_vector_probe_arm (E4.2) did not wire ConditioningSetTimestepRange + ConditioningCombine")

    probe_e43 = bw.build_control_vector_probe_arm(
        "t2v",
        stop_at_clip_layer=-6,
        norm_match=True,
    )
    if (
        probe_e43.get("120", {}).get("class_type") != "CLIPSetLastLayer"
        or probe_e43["120"]["inputs"]["stop_at_clip_layer"] != -6
        or probe_e43.get("122", {}).get("class_type") != "MiniMaxH3LayerNormMatch"
        or probe_e43["26"]["inputs"]["conditioning"] != ["122", 0]
    ):
        errs.append("build_control_vector_probe_arm (E4.3) did not wire CLIPSetLastLayer + MiniMaxH3LayerNormMatch")

    # MiniMaxH3LayerNormMatch unit check
    cond_early_t = torch.ones((1, 5, cv.ENCODER_DIM), dtype=torch.float32) * 2.0
    cond_ref_t = torch.ones((1, 5, cv.ENCODER_DIM), dtype=torch.float32) * 6.0
    cond_tags = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long)
    cond_early = [[cond_early_t, {"minimax_token_tags": cond_tags}]]
    cond_ref = [[cond_ref_t, {"minimax_token_tags": cond_tags}]]
    matched_cond = cv_nodes.MiniMaxH3LayerNormMatch.execute(
        conditioning=cond_early,
        reference_conditioning=cond_ref,
    )[0]
    matched_t = matched_cond[0][0]
    if not torch.equal(matched_t[:, :2, :], cond_early_t[:, :2, :]):
        errs.append("MiniMaxH3LayerNormMatch modified tag==0 vision rows")
    if not torch.allclose(matched_t[:, 2:, :], cond_ref_t[:, 2:, :], atol=1e-5):
        errs.append("MiniMaxH3LayerNormMatch did not scale tag==1 rows to reference median norm")

    # 5. j_lens unit and synthetic-bundle round-trip checks
    v_test = torch.zeros(cv.POST_REFINER_DIM, dtype=torch.float32)
    v_test[0] = 3.0
    v_test[1] = 4.0
    h_test = torch.zeros(cv.POST_REFINER_DIM, dtype=torch.float32)
    h_test[0] = 1.0
    v_h0 = j_lens.apply_soft_holds(v_test, [h_test], alpha=0.0)
    v_h05 = j_lens.apply_soft_holds(v_test, [h_test], alpha=0.5)
    v_h1 = j_lens.apply_soft_holds(v_test, [h_test], alpha=1.0)
    v_h15 = j_lens.apply_soft_holds(v_test, [h_test], alpha=1.5)
    if not torch.equal(v_h0, v_test):
        errs.append("j_lens.apply_soft_holds(alpha=0.0) altered vector")
    if abs(float(v_h05[0].item()) - 1.5) > 1e-6 or abs(float(v_h1[0].item())) > 1e-6 or abs(float(v_h15[0].item()) - (-1.5)) > 1e-6:
        errs.append(f"j_lens.apply_soft_holds incorrect projection across alpha: {v_h05[0]}, {v_h1[0]}, {v_h15[0]}")
    errs += _expect_refusal(
        lambda: j_lens.apply_soft_holds(v_test, [h_test], alpha=2.5),
        "alpha must be in [0.0, 2.0]",
        "j_lens.apply_soft_holds refusal on alpha > 2.0",
    )

    # Synthetic mini bundle check (fast, deterministic, zero disk dependency)
    synth_words = ["underwater", "submerged", "aquatic", "natural", "normal", "standard", "realistic", "consistent", "ordinary", "typical", "steady", "shaky"]
    g_jl = torch.Generator().manual_seed(1042)
    m_u = torch.randn((len(synth_words), cv.ENCODER_DIM), generator=g_jl, dtype=torch.float32)
    m_c = torch.nn.functional.normalize(m_u - m_u.mean(dim=0, keepdim=True), dim=-1)
    j_ref_mini = torch.randn((cv.POST_REFINER_DIM, cv.ENCODER_DIM), generator=g_jl, dtype=torch.float32) * 0.02
    j_w_mini = j_ref_mini.T
    mini_bundle = {
        "path": "synthetic",
        "words": synth_words,
        "word_to_idxs": {w: [i] for i, w in enumerate(synth_words)},
        "M_union": m_u,
        "M_centered": m_c,
        "Sigma_49_p030": torch.eye(cv.ENCODER_DIM, dtype=torch.float32),
        "cloze_base_union": torch.zeros((7, len(synth_words)), dtype=torch.float32),
        "valid_pos_in_union": torch.arange(len(synth_words), dtype=torch.long),
        "valid_idx": torch.arange(len(synth_words), dtype=torch.long),
        "union_idx": torch.arange(len(synth_words), dtype=torch.long),
        "J_49_to_63": torch.eye(cv.ENCODER_DIM, dtype=torch.float32),
        "J_ref_ref2va": j_ref_mini,
        "J_ref_fl2va": j_ref_mini,
        "J_wiener_ref2va": j_w_mini,
        "J_wiener_fl2va": j_w_mini,
    }
    synth_res = j_lens.synthesize_from_words(
        "underwater, submerged, aquatic",
        family="fl2va",
        hold_words="shaky",
        alpha=1.0,
        bundle=mini_bundle,
    )
    if tuple(synth_res["vector.post_refiner"].shape) != (cv.POST_REFINER_DIM,) or tuple(synth_res["vector.encoder"].shape) != (cv.ENCODER_DIM,):
        errs.append("j_lens.synthesize_from_words returned wrong tensor shapes")
    with tempfile.TemporaryDirectory() as jl_tmp:
        jl_out = j_lens.save_synthesized_vector(Path(jl_tmp) / "underwater_test.safetensors", synth_res)
        loaded_t, loaded_m = cv.load_vector(jl_out)
        if "vector.post_refiner" not in loaded_t or "vector.encoder" not in loaded_t or loaded_m["name"] != "underwater_test":
            errs.append("j_lens.save_synthesized_vector output failed cv.load_vector round-trip")
    errs += _expect_refusal(
        lambda: j_lens.synthesize_from_words("nonexistent_word_xyz", bundle=mini_bundle),
        "matched the 24,912-word j-lens vocabulary",
        "j_lens.synthesize_from_words refusal on unmatched word",
    )
    errs += _expect_refusal(
        lambda: j_lens.synthesize_from_words("underwater", hold_words="shaky", alpha=-0.5, bundle=mini_bundle),
        "alpha must be in [0.0, 2.0]",
        "j_lens.synthesize_from_words refusal on negative alpha",
    )
    errs += _expect_refusal(
        lambda: j_lens.synthesize_from_words("underwater", hold_words="underwater", alpha=1.0, bundle=mini_bundle),
        "completely cancelled pos_words",
        "j_lens.synthesize_from_words refusal when hold_words cancels pos_words",
    )

    # Compound, acronym, hyphenated, and stem-stripped word resolution check
    comp_w2i = {w: [i] for i, w in enumerate(["pixel", "arcade", "console", "cartridge", "neon", "glowing", "matrix", "laser", "steam", "punk", "clock", "work", "brass", "gear", "gears", "copper", "mechanical", "antique", "pitched", "whistle", "piercing", "rubbing", "rubber"])}
    comp_ids, comp_matched, comp_unmatched = j_lens._resolve_word_indices(
        ["8-bit", "led", "steampunk", "clockwork", "squeaking", "pixelated"],
        comp_w2i,
    )
    if comp_unmatched or len(comp_matched) != 6 or not comp_ids:
        errs.append(f"j_lens._resolve_word_indices failed compound/acronym/stem check: matched={comp_matched}, unmatched={comp_unmatched}")

    # Verify assess_steering_readiness (objective metrics, no fuzzy 'tier', refiner_transmission None without v_enc)
    arrow_synth = j_lens.synthesize_from_words("shaky -> underwater, submerged", bundle=mini_bundle)
    if arrow_synth["pos_words_matched"] != ["underwater", "submerged"] or arrow_synth["neg_words_matched"] != ["shaky"]:
        errs.append(f"j_lens.synthesize_from_words '->' contrast split failed: {arrow_synth}")
    rd_pr_only = j_lens.assess_steering_readiness(synth_res["vector.post_refiner"], v_enc=None, bundle=mini_bundle)
    if (
        "tier" in rd_pr_only
        or rd_pr_only.get("refiner_transmission") is not None
        or rd_pr_only.get("basis") != "post_refiner"
        or "Contextual 50-layer" not in str(rd_pr_only.get("basis_note", ""))
    ):
        errs.append(f"assess_steering_readiness with v_enc=None should have no 'tier', basis='post_refiner', and refiner_transmission=None: {rd_pr_only}")
    rd_with_enc = synth_res["readiness"]
    if (
        "tier" in rd_with_enc
        or rd_with_enc.get("basis") != "unigram_synthesis"
        or "In-subspace M_union" not in str(rd_with_enc.get("basis_note", ""))
        or rd_with_enc.get("refiner_transmission") is None
        or not isinstance(rd_with_enc.get("top1_gain"), float)
    ):
        errs.append(f"assess_steering_readiness with v_enc failed: {rd_with_enc}")
    dec_with_enc = j_lens.decode_vector(
        synth_res["vector.post_refiner"],
        v_enc=synth_res["vector.encoder"],
        space="post_refiner",
        family="fl2va",
        bundle=mini_bundle,
    )
    if dec_with_enc["readiness"].get("refiner_transmission") != rd_with_enc.get("refiner_transmission"):
        errs.append(
            f"decode_vector(..., v_enc=...) refiner_transmission mismatch: {dec_with_enc['readiness']} vs {rd_with_enc}"
        )
    errs += _expect_refusal(
        lambda: j_lens.decode_vector(synth_res["vector.post_refiner"], v_enc=torch.zeros(12), bundle=mini_bundle),
        "v_enc must have length 5120",
        "j_lens.decode_vector refusal on wrong v_enc length",
    )

    # Verify analyze_prompt_coupling token_heatmap and save_composed_recipe_vector
    pc_hm = j_lens.analyze_prompt_coupling(
        synth_res["vector.post_refiner"],
        "integrated_multimodal_description:\n[Shot 1] Live-action medium shot of a male customer under underwater coral.\noverall_soundscape:\nQuiet hum.",
        pos_words=["underwater", "coral"],
        bundle=mini_bundle,
    )
    hm_list = pc_hm.get("token_heatmap")
    if not isinstance(hm_list, list) or not hm_list or not any(x.get("role") in ("receptor", "subject") for x in hm_list):
        errs.append(f"j_lens.analyze_prompt_coupling token_heatmap failed: {pc_hm}")

    with tempfile.TemporaryDirectory() as comp_tmp:
        comp_res = j_lens.save_composed_recipe_vector(
            Path(comp_tmp) / "composed_test.safetensors",
            [
                {"vector": synth_res["vector.post_refiner"], "mode": "add_norm_matched", "strength": 1.15},
            ],
            family="fl2va",
            name="composed_test",
            hold_words="shaky",
            alpha=0.8,
            bundle=mini_bundle,
            write_sidecar_md=False,
        )
        comp_path = comp_res.get("path")
        if not isinstance(comp_path, Path) or not comp_path.is_file():
            errs.append(f"j_lens.save_composed_recipe_vector failed to write file: {comp_res}")
        else:
            c_t, c_m = cv.load_vector(comp_path)
            if "vector.post_refiner" not in c_t or "vector.encoder" not in c_t or c_m.get("name") != "composed_test":
                errs.append(f"j_lens.save_composed_recipe_vector round-trip failed: {c_m}")

    # Verify real J-Lens bundle _SHORT_WORD_FALLBACKS & AGAINST_PRESETS vocabulary coverage if bundle exists on disk
    if j_lens.bundle_available():
        real_b = j_lens.load_j_lens_bundle()
        real_w2i = real_b["word_to_idxs"]
        dead_fbs = [
            (k, fb)
            for k, vals in j_lens._SHORT_WORD_FALLBACKS.items()
            for fb in vals
            if fb not in real_w2i
        ]
        if dead_fbs:
            errs.append(f"j_lens._SHORT_WORD_FALLBACKS has words missing from 24,912-word bundle: {dead_fbs}")
        for p_name, p_words in j_lens.AGAINST_PRESETS.items():
            _, _, p_unm = j_lens._resolve_word_indices(p_words, real_w2i)
            if p_unm:
                errs.append(f"j_lens.AGAINST_PRESETS[{p_name!r}] has unmatched words: {p_unm}")
        rep_synth = j_lens.synthesize_from_words(
            "skeleton, translucent, bones, skull",
            neg_words="@replace_human",
            family="fl2va",
            bundle=real_b,
        )
        if not rep_synth["readiness"]["is_replacement_concept"] or rep_synth["readiness"]["refiner_transmission"] < 0.48:
            errs.append(f"@replace_human skeleton synthesis readiness unexpected: {rep_synth['readiness']}")

    # Verify resolve_vector_file_path bare-stem, cross-family sibling swap, and __lora_ preference
    with tempfile.TemporaryDirectory() as sib_tmp:
        sib_dir = Path(sib_tmp)
        base_fl = sib_dir / "test_sib__fl2va__diff_span.safetensors"
        lora_fl = sib_dir / "test_sib__fl2va__diff_span__lora_2a8c2b52.safetensors"
        base_rf = sib_dir / "test_sib__ref2va__diff_span.safetensors"
        lora_rf = sib_dir / "test_sib__ref2va__diff_span__lora_865ee189.safetensors"
        for p_f in (base_fl, lora_fl, base_rf, lora_rf):
            p_f.write_bytes(b"stub")
        # 1. Cross-family swap from __fl2va__lora -> __ref2va__lora (must prefer __lora_ over base .safetensors)
        swapped_rf = cv_nodes.resolve_vector_file_path(lora_fl, preferred_family="ref2va")
        if swapped_rf.name != lora_rf.name:
            errs.append(f"resolve_vector_file_path cross-family lora swap picked {swapped_rf.name}, expected {lora_rf.name}")
        # 2. Cross-family swap from base __fl2va -> base __ref2va
        swapped_base = cv_nodes.resolve_vector_file_path(base_fl, preferred_family="ref2va")
        if swapped_base.name != base_rf.name:
            errs.append(f"resolve_vector_file_path cross-family base swap picked {swapped_base.name}, expected {base_rf.name}")
        # 3. Bare stem lookup prefers __lora_ by default
        matched_stem = cv_nodes._match_sibling_or_stem_in_dir(sib_dir, "test_sib", "fl2va", "diff_span")
        if matched_stem is None or matched_stem.name != lora_fl.name:
            errs.append(f"_match_sibling_or_stem_in_dir bare stem picked {matched_stem}, expected {lora_fl.name}")
        # 4. fingerprint_inputs hashes both siblings without emitting false auto-resolved swap logs
        log_records: list[str] = []

        class _ListHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                log_records.append(record.getMessage())

        lh = _ListHandler(level=logging.INFO)
        cv_nodes.logger.addHandler(lh)
        prev_lvl = cv_nodes.logger.level
        cv_nodes.logger.setLevel(logging.INFO)
        try:
            fp_val = cv_nodes.MiniMaxH3ApplyControlVectors.fingerprint_inputs(vector_name=str(lora_fl))
            if not isinstance(fp_val, tuple) or len(fp_val) != 2:
                errs.append(f"fingerprint_inputs expected 2-sibling stat tuple, got {fp_val!r}")
            if any("auto-resolved sibling control vector" in m for m in log_records):
                errs.append(f"fingerprint_inputs emitted false swap log: {log_records}")
            log_records.clear()
            _ = cv_nodes.resolve_vector_file_path(lora_fl, preferred_family="ref2va")
            if not any("auto-resolved sibling control vector" in m for m in log_records):
                errs.append("resolve_vector_file_path(log_swap=True) did not log sibling swap")

            # 5. Chained description_only + soundscape_only logs exact steered row counts once per spec
            log_records.clear()
            porter_txt = (REPO / "prompt_bank" / "t2va_night_porter.txt").read_text(encoding="utf-8").strip()
            porter_spans = h3_spans.span_masks_from_prompt(porter_txt, 241)
            porter_tags = torch.ones((1, 241), dtype=torch.long)
            spec_desc = cv_nodes._AppliedVectorSpec(
                vector_name="pyro_test",
                vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
                strength=1.4,
                mode="add_norm_matched",
                mask="description_only",
                start_percent=0.0,
                end_percent=1.0,
                metadata={"family": "fl2va", "measured_under": {"prefix": "none"}},
                advisories=(),
            )
            spec_snd = dataclasses.replace(spec_desc, mask="soundscape_only")
            wrap_fn = cv_nodes._make_control_vector_wrapper((spec_desc, spec_snd))
            ctx_in = torch.zeros((1, 241, cv.POST_REFINER_DIM), dtype=torch.float32)
            for _step_i in range(3):
                _ = wrap_fn(
                    lambda x, ts, ctx, topts, **kw: ctx,
                    None,
                    torch.tensor([0.9]),
                    ctx_in,
                    {},
                    minimax_payload={"text_token_tags": porter_tags, "h3_span_masks": porter_spans},
                )
            steered_msgs = [m for m in log_records if "steered " in m and "context rows" in m]
            if steered_msgs != [
                "[h3] control vector (pyro_test) steered 151/241 context rows (mask=description_only)",
                "[h3] control vector (pyro_test) steered 45/241 context rows (mask=soundscape_only)",
            ]:
                errs.append(f"unexpected steered-row log lines across 3 steps: {steered_msgs!r}")
        finally:
            cv_nodes.logger.removeHandler(lh)
            cv_nodes.logger.setLevel(prev_lvl)

    # Verify inline words on MiniMaxH3ApplyControlVectors when bundle is available
    if j_lens.bundle_available():
        m_inline = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
            model=patcher_with_init,
            vector_name="none",
            strength=1.15,
            mode="add_norm_matched",
            mask="non_vision",
            words="blizzard, freezing, snow",
            against_words="@neutral",
        )[0]
        inline_specs = m_inline.model_options.get("transformer_options", {}).get(cv_nodes.WRAPPER_KEY, ())
        if len(inline_specs) != 1 or not inline_specs[0].vector_name.startswith("words:"):
            errs.append(f"MiniMaxH3ApplyControlVectors inline words did not attach spec: {inline_specs}")
        errs += _expect_refusal(
            lambda: cv_nodes.MiniMaxH3ApplyControlVectors.execute(
                model=patcher_with_init,
                vector_name="none",
                words="nonexistent_word_xyz",
            ),
            "matched the 24,912-word j-lens vocabulary",
            "MiniMaxH3ApplyControlVectors refusal on unmatched inline words",
        )
        wv_spec = cv_nodes.MiniMaxH3WordVector.execute(
            words="noir, monochrome",
            against_words="@replace_digital, sunlit, warm",
            hold_words="coat",
            hold_alpha=0.5,
        ).args[0]
        steered_wv = cv_nodes.MiniMaxH3Steer.execute(
            model=patcher_with_init,
            vector="none",
            strength=1.4,
            mode="add_norm_matched_erasure",
            custom_vector=wv_spec,
        ).args[0]
        wv_attached = steered_wv.model_options.get("transformer_options", {}).get(cv_nodes.WRAPPER_KEY, ())
        if not wv_attached or wv_attached[-1].erasure_vr is None:
            errs.append("MiniMaxH3WordVector -> MiniMaxH3Steer did not attach erasure_vr")

        # Verify extract_prompt_subject_words and analyze_prompt_coupling (Token-Wise Prompt Receptor Scan)
        noodle_subj = j_lens.extract_prompt_subject_words(REPO / "prompt_bank" / "t2va_noodle_bar.txt")
        if noodle_subj != ["live-action", "male", "customer", "cook"]:
            errs.append(f"extract_prompt_subject_words(t2va_noodle_bar.txt) returned {noodle_subj}, expected ['live-action', 'male', 'customer', 'cook']")
        subway_subj = j_lens.extract_prompt_subject_words(REPO / "prompt_bank" / "t2va_subway_platform.txt")
        if "woman" not in subway_subj or "busker" not in subway_subj:
            errs.append(f"extract_prompt_subject_words(t2va_subway_platform.txt) missed (S2) speaker clause: {subway_subj}")
        balloon_synth = j_lens.synthesize_from_words(
            "inflatable, balloon, glossy, latex",
            neg_words="@prompt_subject",
            prompt=REPO / "prompt_bank" / "t2va_noodle_bar.txt",
            family="fl2va",
            bundle=real_b,
        )
        pc = balloon_synth.get("prompt_coupling") or {}
        top_rec_words = [r["word"] for r in pc.get("top_receptors", ())[:2]]
        if top_rec_words != ["plastic", "bulb"]:
            errs.append(f"analyze_prompt_coupling top receptors for balloon on noodle_bar got {top_rec_words}, expected ['plastic', 'bulb']")
        bliz_synth = j_lens.synthesize_from_words(
            "blizzard, snowdrift, freezing, snow",
            family="fl2va",
            bundle=real_b,
        )
        bliz_rd = (bliz_synth.get("readout") or {}).get("readiness") or {}
        if bliz_rd.get("off_target_words") != [] or float(bliz_rd.get("echo_ratio") or 0.0) < 0.99:
            errs.append(f"semantic echo_ratio failed on blizzard synonyms: {bliz_rd}")
        op_ids, _op_m, _op_u = j_lens._resolve_word_indices(["operatic"], real_b["word_to_idxs"])
        if op_ids != real_b["word_to_idxs"]["opera"]:
            errs.append(f"_resolve_word_indices(['operatic']) did not resolve to 'opera' indices: {op_ids}")
        pr_ids, _pr_m, _pr_u = j_lens._resolve_word_indices(["pressurized"], real_b["word_to_idxs"])
        if pr_ids != real_b["word_to_idxs"]["pressure"]:
            errs.append(f"_resolve_word_indices(['pressurized']) did not resolve to 'pressure' indices: {pr_ids}")

        # Verify universal hold_words on a pre-built .safetensors vector (with words="")
        with tempfile.TemporaryDirectory() as uhold_tmp:
            uhold_vec_path = Path(uhold_tmp) / "uhold_test.safetensors"
            uhold_meta = {**meta1, "name": "uhold_test"}
            cv.save_vector(uhold_vec_path, {"vector.post_refiner": balloon_synth["vector.post_refiner"]}, uhold_meta)
            m_no_hold = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
                model=patcher_with_init,
                vector_name=str(uhold_vec_path),
                strength=1.0,
                words="",
                hold_words="",
                allow_recipe_mismatch=True,
            )[0]
            m_with_hold = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
                model=patcher_with_init,
                vector_name=str(uhold_vec_path),
                strength=1.0,
                words="",
                hold_words="shaky, blur",
                hold_alpha=1.0,
                allow_recipe_mismatch=True,
            )[0]
            v_nh = m_no_hold.model_options["transformer_options"][cv_nodes.WRAPPER_KEY][0].vector
            v_wh = m_with_hold.model_options["transformer_options"][cv_nodes.WRAPPER_KEY][0].vector
            if torch.allclose(v_nh, v_wh, atol=1e-4):
                errs.append("Universal hold_words on pre-built .safetensors vector (words='') did not modify vector")
            if float(torch.linalg.vector_norm(v_wh)) >= float(torch.linalg.vector_norm(v_nh)):
                errs.append("Universal hold_words on pre-built .safetensors vector did not reduce L2 norm after orthogonal scrub (Invariant 2)")

        # Verify Step-0 _h3_tail_text resolution when against_words='@prompt_subject' is attached without prompt at node time
        m_deferred = cv_nodes.MiniMaxH3ApplyControlVectors.execute(
            model=patcher_with_init,
            vector_name="none",
            strength=1.25,
            mode="add_norm_matched",
            mask="non_vision",
            words="inflatable, balloon, glossy, latex",
            against_words="@prompt_subject",
        )[0]
        def_spec = m_deferred.model_options["transformer_options"][cv_nodes.WRAPPER_KEY][0]
        if not def_spec.metadata.get("deferred_against_prompt"):
            errs.append("MiniMaxH3ApplyControlVectors with against_words='@prompt_subject' did not set deferred_against_prompt=True")
        vec_before_step0 = def_spec.vector.clone()
        noodle_txt = (REPO / "prompt_bank" / "t2va_noodle_bar.txt").read_text(encoding="utf-8")
        fake_ctx = torch.zeros((1, 8, cv.POST_REFINER_DIM), dtype=torch.float32)
        fake_tags = torch.ones((1, 8), dtype=torch.long)
        scene_m = torch.ones((8,), dtype=torch.bool)
        setattr(scene_m, "_h3_tail_text", noodle_txt)
        setattr(fake_tags, "_h3_span_masks", {"scene": scene_m})
        m_deferred.invoke_diffusion_model(
            torch.zeros((1, 4), dtype=torch.float32),
            torch.tensor([1.0]),
            fake_ctx,
            minimax_payload={"text_token_tags": fake_tags},
        )
        if dm.last_context is None:
            errs.append("Step-0 _h3_tail_text wrapper test did not populate dm.last_context")
        else:
            applied_shift = dm.last_context[0, 0] / 1.25
            if torch.allclose(applied_shift, vec_before_step0, atol=1e-3):
                errs.append("Step-0 _h3_tail_text did not re-synthesize @prompt_subject vector from scene prompt")
            if not torch.allclose(applied_shift, balloon_synth["vector.post_refiner"], atol=1e-4):
                errs.append("Step-0 _h3_tail_text @prompt_subject vector did not match direct synthesize_from_words(prompt=t2va_noodle_bar.txt)")

        # Verify `rebuild` CLI command in both single-vector mode and folder mode (and refusal on unknown stem)
        reb_dir = sib_dir / "rebuild_test_dir"
        reb_dir.mkdir(parents=True, exist_ok=True)
        buf_reb_out, buf_reb_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_reb_out), contextlib.redirect_stderr(buf_reb_err):
            rc_w = bench_cv.main(
                [
                    "words",
                    "blizzard, snowdrift, frost",
                    "--name",
                    "reb_word_sample",
                    "--families",
                    "fl2va",
                    "--out-dir",
                    str(reb_dir),
                ]
            )
            if rc_w != 0:
                errs.append(f"CLI words setup for rebuild test failed with exit code {rc_w}")
            else:
                reb_st_file = next(reb_dir.glob("reb_word_sample__fl2va__*.safetensors"))
                t_orig, _ = cv.load_vector(reb_st_file)
                rc_reb_single = bench_cv.main(
                    [
                        "rebuild",
                        "reb_word_sample",
                        "--dir",
                        str(reb_dir),
                        "--toml-dir",
                        str(reb_dir),
                        "--families",
                        "fl2va",
                    ]
                )
                if rc_reb_single != 0:
                    errs.append(f"CLI rebuild single vector failed with exit code {rc_reb_single}")
                t_reb1, _ = cv.load_vector(reb_st_file)
                if not torch.allclose(t_orig["vector.post_refiner"], t_reb1["vector.post_refiner"], atol=1e-5):
                    errs.append("CLI rebuild single vector altered J-Lens synthesized vector.post_refiner")
                rc_reb_folder = bench_cv.main(
                    [
                        "rebuild",
                        str(reb_dir),
                        "--toml-dir",
                        str(reb_dir),
                    ]
                )
                if rc_reb_folder != 0:
                    errs.append(f"CLI rebuild folder mode failed with exit code {rc_reb_folder}")
                rc_reb_missing = bench_cv.main(
                    [
                        "rebuild",
                        "nonexistent_vector_stem_xyz",
                        "--dir",
                        str(reb_dir),
                        "--toml-dir",
                        str(reb_dir),
                    ]
                )
                if rc_reb_missing != 2:
                    errs.append(f"CLI rebuild on nonexistent stem expected exit code 2, got {rc_reb_missing}")

                # Single-.safetensors rebuild without --families preserves the file's own family (e.g. ref2va),
                # while explicit --families both writes both siblings.
                rc_ref_w = bench_cv.main(
                    [
                        "words",
                        "blizzard, snowdrift, frost",
                        "--name",
                        "reb_ref_sample",
                        "--families",
                        "ref2va",
                        "--out-dir",
                        str(reb_dir),
                    ]
                )
                if rc_ref_w != 0:
                    errs.append(f"CLI words ref2va setup for rebuild test failed with exit code {rc_ref_w}")
                else:
                    ref_st_file = next(reb_dir.glob("reb_ref_sample__ref2va__*.safetensors"))
                    rc_ref_own = bench_cv.main(
                        [
                            "rebuild",
                            str(ref_st_file),
                            "--dir",
                            str(reb_dir),
                            "--toml-dir",
                            str(reb_dir),
                        ]
                    )
                    if rc_ref_own != 0:
                        errs.append(f"CLI rebuild on single ref2va .safetensors failed with exit code {rc_ref_own}")
                    got_after_own = sorted(p.name for p in reb_dir.glob("reb_ref_sample__*.safetensors"))
                    if got_after_own != [ref_st_file.name]:
                        errs.append(
                            f"CLI rebuild on single ref2va .safetensors without --families should preserve only ref2va, got {got_after_own}"
                        )
                    rc_ref_both = bench_cv.main(
                        [
                            "rebuild",
                            str(ref_st_file),
                            "--dir",
                            str(reb_dir),
                            "--toml-dir",
                            str(reb_dir),
                            "--families",
                            "both",
                        ]
                    )
                    if rc_ref_both != 0:
                        errs.append(f"CLI rebuild on single ref2va .safetensors --families both failed with exit code {rc_ref_both}")
                    got_after_both = sorted(p.name for p in reb_dir.glob("reb_ref_sample__*.safetensors"))
                    if not (
                        any("__fl2va__" in n for n in got_after_both)
                        and any("__ref2va__" in n for n in got_after_both)
                    ):
                        errs.append(
                            f"CLI rebuild with explicit --families both should produce fl2va+ref2va siblings, got {got_after_both}"
                        )
                    # Folder-mode rebuild without --families preserves all existing siblings per stem
                    # (reb_ref_sample keeps both fl2va+ref2va; reb_word_sample stays fl2va-only).
                    rc_reb_folder_preserve = bench_cv.main(
                        [
                            "rebuild",
                            str(reb_dir),
                            "--toml-dir",
                            str(reb_dir),
                        ]
                    )
                    if rc_reb_folder_preserve != 0:
                        errs.append(f"CLI folder rebuild without --families failed: rc={rc_reb_folder_preserve}")
                    else:
                        ref_f_after = sorted(p.name for p in reb_dir.glob("reb_ref_sample__*.safetensors"))
                        w_f_after = sorted(p.name for p in reb_dir.glob("reb_word_sample__*.safetensors"))
                        if len(ref_f_after) != 2 or len(w_f_after) != 1:
                            errs.append(
                                f"folder rebuild without --families dropped/added siblings: ref={ref_f_after}, word={w_f_after}"
                            )

                # Folder-mode TOML rebuild without --force detects missing erasure.{vr,diag}, preserves
                # both existing families when --families is omitted, and skips once erasure is present.
                from bench.control_vector import build_cmd as _reb_build_cmd
                er_chk_dir = reb_dir / "toml_erasure_rebuild"
                (er_chk_dir / "toml").mkdir(parents=True, exist_ok=True)
                (er_chk_dir / "vec").mkdir(parents=True, exist_ok=True)
                er_toml_p = er_chk_dir / "toml" / "er_reb.toml"
                er_toml_p.write_text(
                    '[vector]\nname = "er_reb"\nquality = "demo"\na_side = "red"\nb_side = "blue"\n'
                    'mode = "t2va"\nframe = "scene"\n\n[[pair]]\n'
                    'a = \'\'\'integrated_multimodal_description: [Shot 1] Live-action, cinematic, red coat in a quiet hall.\n\n'
                    'overall_soundscape: Quiet hall tone.\n\nnon_diegetic_music: N/A\'\'\'\n'
                    'b = \'\'\'integrated_multimodal_description: [Shot 1] Live-action, cinematic, blue coat in a quiet hall.\n\n'
                    'overall_soundscape: Quiet hall tone.\n\nnon_diegetic_music: N/A\'\'\'\n',
                    encoding="utf-8",
                )
                ps_er_reb = cv.load_pairs(er_toml_p)
                er_reb_base_meta = {
                    "format": cv.FORMAT_VERSION,
                    "name": "er_reb",
                    "quality": "demo",
                    "family": "fl2va",
                    "recipe": {
                        "checkpoint": {"file": "mock.safetensors", "sha256": "0" * 64},
                        "encoder": {"file": "enc.safetensors", "sha256": "0" * 64},
                        "loras": [],
                    },
                    "measured_under": {"mode": "t2va", "frame": "scene", "prefix": "s", "pooling": "diff_span"},
                    "points": {"post_refiner": {"unit": "mean_pair_difference", "raw_norm": 10.0, "median_row_norm": 200.0}},
                    "pairs": {
                        "path": str(er_toml_p),
                        "sha256": ps_er_reb.sha256,
                        "n_pairs": 1,
                        "n_holds": 0,
                        "a_side": "red",
                        "b_side": "blue",
                        "differing_sections": ["integrated_multimodal_description"],
                        "pair_spans": [],
                    },
                    "quality_report": {"mean_pairwise_cosine": 0.9, "split_half_cosine": 0.9, "per_pair_cosine": [0.9], "j_lens_readout": {"pos_summary": "blue"}},
                    "provenance": {"core_revision": "0", "pack_commit": "0", "created_utc": "2026-11-20T00:00:00Z", "made_by": "test"},
                }
                base_er_vec = torch.ones(cv.POST_REFINER_DIM, dtype=torch.float32)
                base_er_enc = torch.ones(5120, dtype=torch.float32)
                for fam_r in ("fl2va", "ref2va"):
                    cv.save_vector(
                        er_chk_dir / "vec" / f"er_reb__{fam_r}__diff_span.safetensors",
                        {"vector.post_refiner": base_er_vec, "vector.encoder": base_er_enc},
                        {**er_reb_base_meta, "family": fam_r},
                    )
                recorded_reb_builds: list[tuple[str, str]] = []
                orig_reb_cmd_build = _reb_build_cmd.cmd_build
                _reb_build_cmd.cmd_build = lambda a: recorded_reb_builds.append((Path(str(a.source)).name, str(a.families))) or 0  # type: ignore[assignment]
                try:
                    rc_need_er = bench_cv.main(
                        ["rebuild", str(er_chk_dir / "vec"), "--toml-dir", str(er_chk_dir / "toml")]
                    )
                    if rc_need_er != 0 or recorded_reb_builds != [("er_reb.toml", "both")]:
                        errs.append(
                            f"folder rebuild without --force should trigger both-family rebuild when erasure.* is missing: rc={rc_need_er}, calls={recorded_reb_builds!r}"
                        )
                    q_er_id = torch.zeros((2, cv.POST_REFINER_DIM), dtype=torch.float32)
                    q_er_id[0, 0] = 1.0
                    q_er_id[1, 1] = 1.0
                    d_er_id = torch.tensor([0.5, 0.25], dtype=torch.float32)
                    for fam_r in ("fl2va", "ref2va"):
                        cv.save_vector(
                            er_chk_dir / "vec" / f"er_reb__{fam_r}__diff_span.safetensors",
                            {
                                "vector.post_refiner": base_er_vec.clone(),
                                "vector.encoder": base_er_enc.clone(),
                                "erasure.vr": q_er_id.clone(),
                                "erasure.diag": d_er_id.clone(),
                                "erasure.mu_d": base_er_vec.clone(),
                            },
                            {**er_reb_base_meta, "family": fam_r},
                            overwrite=True,
                        )
                    recorded_reb_builds.clear()
                    rc_have_er = bench_cv.main(
                        ["rebuild", str(er_chk_dir / "vec"), "--toml-dir", str(er_chk_dir / "toml")]
                    )
                    if rc_have_er != 0 or recorded_reb_builds:
                        errs.append(
                            f"folder rebuild should skip cmd_build once erasure.* is present across siblings: rc={rc_have_er}, calls={recorded_reb_builds!r}"
                        )
                finally:
                    _reb_build_cmd.cmd_build = orig_reb_cmd_build  # type: ignore[assignment]

                # Multi-variant `(stem, family)` preservation in `_canonical_vector_stem` + `validate_api` multiselect `__value__`
                mv_dir = reb_dir / "mv_cv"
                mv_dir.mkdir()
                f_single = "solo__fl2va__diff_span.safetensors"
                f_var_a = "multi__fl2va__diff_span.safetensors"
                f_var_b = "multi__fl2va__scene_text.safetensors"
                for fn in (f_single, f_var_a, f_var_b):
                    (mv_dir / fn).write_bytes(b"")
                if bw._canonical_vector_stem(f_single, cv_dir=mv_dir) != "solo":
                    errs.append("single-variant safetensors filename did not collapse to bare stem 'solo'")
                if bw._canonical_vector_stem(f_var_b, cv_dir=mv_dir) != f_var_b:
                    errs.append(f"multi-variant safetensors filename {f_var_b!r} was stripped instead of preserved")
                fake_oi = {
                    "MiniMaxH3Steer": {
                        "input": {
                            "required": {"vector": [["none", "solo"], {}], "strength": ["FLOAT", {}]},
                            "optional": {
                                "fields": [
                                    "COMBO",
                                    {
                                        "multiselect": True,
                                        "options": ["summary", "description"],
                                    },
                                ]
                            },
                        },
                        "output": ["MODEL"],
                    }
                }
                good_ms_graph = {
                    "115": {
                        "class_type": "MiniMaxH3Steer",
                        "inputs": {
                            "vector": "solo",
                            "strength": 1.0,
                            "fields": {"__value__": ["summary", "description"]},
                        },
                    }
                }
                if bw.validate_api(good_ms_graph, fake_oi, "ms_good"):
                    errs.append(f"validate_api rejected valid multiselect fields: {bw.validate_api(good_ms_graph, fake_oi, 'ms_good')}")
                bad_ms_graph = {
                    "115": {
                        "class_type": "MiniMaxH3Steer",
                        "inputs": {
                            "vector": "solo",
                            "strength": 1.0,
                            "fields": {"__value__": ["not_a_field"]},
                        },
                    }
                }
                if not bw.validate_api(bad_ms_graph, fake_oi, "ms_bad"):
                    errs.append("validate_api accepted invalid multiselect field 'not_a_field'")

                # MiniMaxH3ImageModel (5D x, no audio stream):
                # 1) refuses clean_level < 0.999 on MiniMaxH3ReleaseReferences
                # 2) releases visual cond rows on 5D x when end_percent < 1.0
                # 3) runs executor 1x (never 2x) when streams="video_only" on 5D x
                from comfy.ldm.minimax.model import MiniMaxH3ImageModel

                class _FakeImageDM(MiniMaxH3ImageModel):
                    def __init__(self):
                        torch.nn.Module.__init__(self)
                        self.condition_proj = dm.condition_proj
                        self.token_refiner = dm.token_refiner
                        self.last_context = None
                        self.calls_5d: list[dict] = []

                    def run_step(self, x, timestep, context, transformer_options={}, **kwargs):
                        self.last_context = context.clone()
                        self.calls_5d.append(dict(kwargs))
                        return x

                img_dm = _FakeImageDM()
                img_patcher = _MockPatcher(img_dm, ckpt_path)
                try:
                    cv_nodes.MiniMaxH3ReleaseReferences.execute(
                        img_patcher, end_percent=0.5, clean_level=0.8
                    )
                    errs.append("MiniMaxH3ReleaseReferences failed to refuse clean_level < 0.999 on MiniMaxH3ImageModel")
                except ValueError as exc:
                    if "0.999" not in str(exc):
                        errs.append(f"unexpected MiniMaxH3ImageModel clean_level refusal: {exc}")
                try:
                    cv_nodes.MiniMaxH3ReleaseReferences.execute(
                        img_patcher, end_percent=0.5, clean_level=0.999, audio_end_percent=0.5
                    )
                    errs.append("MiniMaxH3ReleaseReferences failed to refuse audio_end_percent < 1.0 on MiniMaxH3ImageModel")
                except ValueError as exc:
                    if "audio_end_percent" not in str(exc):
                        errs.append(f"unexpected MiniMaxH3ImageModel audio_end_percent refusal: {exc}")
                try:
                    cv_nodes.MiniMaxH3ReleaseReferences.execute(
                        img_patcher, end_percent=1.0, clean_level=0.999, video_end_percent=0.5
                    )
                    errs.append("MiniMaxH3ReleaseReferences failed to refuse video_end_percent < 1.0 on MiniMaxH3ImageModel")
                except ValueError as exc:
                    if "video_end_percent" not in str(exc):
                        errs.append(f"unexpected MiniMaxH3ImageModel video_end_percent refusal: {exc}")
                try:
                    cv_nodes.MiniMaxH3ReleaseReferences.execute(
                        img_patcher, end_percent=1.0, clean_level=0.999, guide_end_percent=0.5
                    )
                    errs.append("MiniMaxH3ReleaseReferences failed to refuse guide_end_percent < 1.0 on MiniMaxH3ImageModel")
                except ValueError as exc:
                    if "guide_end_percent" not in str(exc):
                        errs.append(f"unexpected MiniMaxH3ImageModel guide_end_percent refusal: {exc}")
                v_bad_guide = cv_nodes.MiniMaxH3ReleaseReferences.validate_inputs(guide_end_percent=1.5)
                if not isinstance(v_bad_guide, str) or "guide_end_percent" not in v_bad_guide:
                    errs.append(f"MiniMaxH3ReleaseReferences.validate_inputs failed on out-of-range guide_end_percent: {v_bad_guide!r}")

                img_rel = cv_nodes.MiniMaxH3ReleaseReferences.execute(
                    img_patcher, end_percent=0.5, clean_level=0.999
                ).args[0]
                img_vec_path = cv.save_vector(
                    reb_dir / "img5d_test.safetensors",
                    {"vector.post_refiner": v_dir1},
                    {**meta1, "name": "img5d_test"},
                )
                img_steered = cv_nodes.attach_control_vector(
                    img_rel,
                    img_vec_path,
                    strength=1.0,
                    mask="non_vision",
                    video_scale=1.0,
                    audio_scale=0.0,
                    allow_recipe_mismatch=True,
                )

                x_5d = torch.zeros((1, 24, 1, 8, 8), dtype=torch.float32)
                ctx_5d = torch.ones((1, 6, cv.POST_REFINER_DIM), dtype=torch.float32)
                tags_5d = torch.ones((1, 6), dtype=torch.long)
                ref_lat = torch.zeros((1, 24, 1, 8, 8), dtype=torch.float32)
                img_steered.invoke_diffusion_model(
                    x_5d,
                    torch.tensor([200.0]),
                    ctx_5d,
                    {"sample_sigmas": torch.tensor([1.0, 0.5, 0.2, 0.0]), "sigmas": torch.tensor([0.2])},
                    minimax_payload={
                        "refs": [{"kind": "image", "latent_t": 1, "latent_h": 8, "latent_w": 8, "latent": ref_lat}],
                        "cond_video_latents": [ref_lat],
                        "text_token_tags": tags_5d,
                    },
                )
                if len(img_dm.calls_5d) != 1:
                    errs.append(f"5D MiniMaxH3ImageModel ran executor {len(img_dm.calls_5d)} times under streams='video_only' (expected 1)")
                else:
                    rel_pay = img_dm.calls_5d[0]["minimax_payload"]
                    if rel_pay.get("cond_video_latents") != [] or rel_pay.get("refs") is not None:
                        errs.append(f"5D MiniMaxH3ImageModel did not strip visual cond at step >= end_percent: {rel_pay}")
                    if getattr(rel_pay.get("layout"), "seq_len", None) != 6 + 16:
                        errs.append(
                            f"5D MiniMaxH3ImageModel released layout seq_len={getattr(rel_pay.get('layout'), 'seq_len', None)} != 22"
                        )

                # MiniMaxH3ImageModel without h3_span_masks (core MiniMaxH3ImageConditioning):
                # 1) mask='scene_only' steers ONLY post-vision caption rows (leaving pre-vision label & vision untouched)
                # 2) cross-family fl2va vector with vector.encoder auto-projects into h3_image post-refiner space
                orig_detect_family = cv.detect_family
                cv.detect_family = lambda _m: "h3_image"
                try:
                    img_xfamily = cv_nodes.attach_control_vector(
                        img_patcher,
                        reb_st_file,
                        strength=1.0,
                        mask="scene_only",
                        video_scale=1.0,
                        audio_scale=0.0,
                        allow_recipe_mismatch=False,
                    )
                finally:
                    cv.detect_family = orig_detect_family
                ctx_h3img = torch.zeros((1, 6, cv.POST_REFINER_DIM), dtype=torch.float32)
                # rows 0..1: pre-vision `Picture 1: ` (tag=1), rows 2..3: vision (tag=0), rows 4..5: caption (tag=1)
                tags_h3img = torch.tensor([[1, 1, 0, 0, 1, 1]], dtype=torch.long)
                img_dm.last_context = None
                img_xfamily.invoke_diffusion_model(
                    x_5d,
                    torch.tensor([200.0]),
                    ctx_h3img,
                    minimax_payload={"text_token_tags": tags_h3img},
                )
                if img_dm.last_context is None:
                    errs.append("MiniMaxH3ImageModel cross-family scene_only run did not populate last_context")
                else:
                    if not torch.equal(img_dm.last_context[:, :4, :], ctx_h3img[:, :4, :]):
                        errs.append(
                            "MiniMaxH3ImageModel scene_only fallback modified pre-vision label or vision rows"
                        )
                    if torch.equal(img_dm.last_context[:, 4:, :], ctx_h3img[:, 4:, :]):
                        errs.append(
                            "MiniMaxH3ImageModel scene_only fallback failed to steer post-vision caption rows"
                        )

                # TokenRefiner fallback in `_project_encoder_vector_to_h3_image` (when j_lens bundle is absent)
                # must pass unbatched 2D `(s, d)` tensors matching upstream `comfy/ldm/minimax/model.py::Attention.forward`.
                class _Strict2DRefinerDM:
                    def __init__(self) -> None:
                        self.condition_proj = torch.nn.Linear(cv.ENCODER_DIM, cv.POST_REFINER_DIM, bias=False)
                        torch.nn.init.eye_(self.condition_proj.weight[:cv.ENCODER_DIM, :cv.ENCODER_DIM])
                        self.seen_ndims: list[int] = []

                    def token_refiner(self, x: torch.Tensor) -> torch.Tensor:
                        self.seen_ndims.append(x.ndim)
                        if x.ndim != 2:
                            raise RuntimeError(f"TokenRefiner expected 2D (s, d), got {tuple(x.shape)}")
                        return x

                strict_dm = _Strict2DRefinerDM()
                orig_bundle_avail = cv_nodes._j_lens.bundle_available
                cv_nodes._j_lens.bundle_available = lambda: False
                try:
                    proj_fb = cv_nodes._project_encoder_vector_to_h3_image(
                        torch.ones(cv.ENCODER_DIM, dtype=torch.float32),
                        strict_dm,
                    )
                finally:
                    cv_nodes._j_lens.bundle_available = orig_bundle_avail
                if strict_dm.seen_ndims != [2, 2] or proj_fb.shape != (cv.POST_REFINER_DIM,):
                    errs.append(
                        f"_project_encoder_vector_to_h3_image TokenRefiner fallback failed: ndims={strict_dm.seen_ndims}, shape={tuple(proj_fb.shape)}"
                    )

                # Cross-family `fl2va` / `ref2va` -> `h3_image` rank-r `erasure.vr` transport via
                # `J_ref_h3_image @ J_wiener_<src>` + sign-preserving reduced QR, plus clean 1D fallbacks
                # on `fasth3`, affine `vision_tokens` `erasure.mu_a`, and absent `j_lens` bundle:
                g_xf = torch.Generator().manual_seed(20261201)
                r_xf = 4
                vr_raw_xf = torch.randn((r_xf, cv.POST_REFINER_DIM), generator=g_xf, dtype=torch.float64)
                q_src_xf, _ = torch.linalg.qr(vr_raw_xf.T, mode="reduced")
                vr_src_xf = q_src_xf.T.to(dtype=torch.float32).contiguous()
                diag_src_xf = torch.tensor([0.92, 0.80, 0.65, 0.50], dtype=torch.float32)
                mu_src_xf = torch.randn((cv.POST_REFINER_DIM,), generator=g_xf, dtype=torch.float32) * 12.0
                enc_src_xf = torch.randn((cv.ENCODER_DIM,), generator=g_xf, dtype=torch.float32) * 8.0

                # Build strongly non-orthogonal synthetic `J_ref_h3_image` [5376, 5120] & `J_wiener_*` [5120, 5376]
                # so un-reorthogonalized `(vr_src @ J_wiener^T) @ J_ref^T` has high defect (> 0.5).
                j_ref_syn = torch.zeros((cv.POST_REFINER_DIM, cv.ENCODER_DIM), dtype=torch.float32)
                j_ref_syn[: cv.ENCODER_DIM, : cv.ENCODER_DIM] = torch.diag(
                    torch.linspace(1.8, 0.4, cv.ENCODER_DIM, dtype=torch.float32)
                )
                j_win_lora = torch.zeros((cv.ENCODER_DIM, cv.POST_REFINER_DIM), dtype=torch.float32)
                j_win_lora[:, : cv.ENCODER_DIM] = torch.diag(
                    torch.linspace(0.9, 0.2, cv.ENCODER_DIM, dtype=torch.float32)
                )
                j_win_lora[0, 1] = 0.75
                j_win_base = j_win_lora * 1.1
                j_win_ref = j_win_lora * 0.9
                syn_bundle = {
                    "J_ref_h3_image": j_ref_syn,
                    "J_wiener_fl2va": j_win_lora,
                    "J_wiener_fl2va_base": j_win_base,
                    "J_wiener_ref2va": j_win_ref,
                }

                xf_lora_meta = {
                    **meta1,
                    "name": "xf_erasure_lora",
                    "family": "fl2va",
                    "recipe": {
                        **meta1["recipe"],
                        "loras": [{"file": "pika_test.safetensors", "strength_model": 1.0, "sha256_12": "b" * 12}],
                    },
                }
                xf_lora_path = cv.save_vector(
                    reb_dir / "xf_erasure_lora.safetensors",
                    {
                        "vector.post_refiner": mu_src_xf,
                        "vector.encoder": enc_src_xf,
                        "erasure.vr": vr_src_xf,
                        "erasure.diag": diag_src_xf,
                        "erasure.mu_d": mu_src_xf.clone(),
                    },
                    xf_lora_meta,
                )

                orig_ba_xf = cv_nodes._j_lens.bundle_available
                orig_lb_xf = cv_nodes._j_lens.load_j_lens_bundle
                orig_df_xf = cv.detect_family
                try:
                    cv_nodes._j_lens.bundle_available = lambda *a, **kw: True
                    cv_nodes._j_lens.load_j_lens_bundle = lambda *a, **kw: syn_bundle
                    cv.detect_family = lambda _m: "h3_image"

                    # Case 1: LoRA `fl2va -> h3_image` transports orthonormal `erasure.vr` + `mu_d` and erases rows
                    p_xf_er = cv_nodes.attach_control_vector(
                        img_patcher,
                        xf_lora_path,
                        strength=1.0,
                        mode="add_norm_matched_erasure",
                        mask="scene_only",
                        video_scale=1.0,
                        audio_scale=0.0,
                        allow_recipe_mismatch=False,
                    )
                    p_xf_1d = cv_nodes.attach_control_vector(
                        img_patcher,
                        xf_lora_path,
                        strength=1.0,
                        mode="add_norm_matched",
                        mask="scene_only",
                        video_scale=1.0,
                        audio_scale=0.0,
                        allow_recipe_mismatch=False,
                    )
                    sp_xf = p_xf_er.model_options["transformer_options"][cv_nodes.WRAPPER_KEY][-1]
                    if sp_xf.erasure_vr is None or sp_xf.erasure_diag is None or sp_xf.erasure_mu_d is None:
                        errs.append(f"cross-family fl2va->h3_image dropped erasure tensors despite j_lens bundle: {sp_xf.advisories}")
                    else:
                        vr_got64 = sp_xf.erasure_vr.to(dtype=torch.float64)
                        gram_err = float(
                            torch.linalg.matrix_norm(
                                vr_got64 @ vr_got64.T - torch.eye(r_xf, dtype=torch.float64), ord="fro"
                            ).item()
                        )
                        if sp_xf.erasure_vr.shape != (r_xf, cv.POST_REFINER_DIM) or gram_err >= 1e-5:
                            errs.append(
                                f"cross-family h3_image erasure.vr lost orthonormality: shape={tuple(sp_xf.erasure_vr.shape)}, gram_err={gram_err:.3e}"
                            )
                        if not any("J_wiener_fl2va + QR" in adv for adv in sp_xf.advisories):
                            errs.append(f"expected J_wiener_fl2va + QR advisory, got {sp_xf.advisories}")
                        # Verify active subspace erasure changes caption rows differently from 1D `add_norm_matched`
                        ctx_xf = torch.zeros((1, 6, cv.POST_REFINER_DIM), dtype=torch.float32)
                        ctx_xf[0, 4, :] = sp_xf.erasure_vr[0] * 40.0
                        ctx_xf[0, 5, :] = -sp_xf.erasure_vr[0] * 40.0
                        img_dm.last_context = None
                        p_xf_er.invoke_diffusion_model(
                            x_5d,
                            torch.tensor([200.0]),
                            ctx_xf,
                            minimax_payload={"text_token_tags": tags_h3img},
                        )
                        out_xf_er = img_dm.last_context.clone()
                        img_dm.last_context = None
                        p_xf_1d.invoke_diffusion_model(
                            x_5d,
                            torch.tensor([200.0]),
                            ctx_xf,
                            minimax_payload={"text_token_tags": tags_h3img},
                        )
                        out_xf_1d = img_dm.last_context.clone()
                        if torch.allclose(out_xf_er[:, 4:, :], out_xf_1d[:, 4:, :], atol=1e-3):
                            errs.append("cross-family h3_image transported erasure.vr produced identical output to 1D add_norm_matched")

                    # Case 2: Base `fl2va` (`loras=[]`) selects `J_wiener_fl2va_base` and `ref2va` selects `J_wiener_ref2va`
                    t_xf_disk, m_xf_disk = cv.load_vector(xf_lora_path)
                    tr_base = cv_nodes._transport_erasure_to_h3_image(
                        t_xf_disk,
                        {**m_xf_disk, "recipe": {**m_xf_disk["recipe"], "loras": []}},
                        vec_family="fl2va",
                        target_norm=67.5,
                    )
                    tr_ref = cv_nodes._transport_erasure_to_h3_image(
                        t_xf_disk,
                        {**m_xf_disk, "family": "ref2va"},
                        vec_family="ref2va",
                        target_norm=67.5,
                    )
                    if tr_base is None or tr_base[3] != "J_wiener_fl2va_base":
                        errs.append(f"expected J_wiener_fl2va_base on LoRA-free fl2va, got {None if tr_base is None else tr_base[3]!r}")
                    if tr_ref is None or tr_ref[3] != "J_wiener_ref2va":
                        errs.append(f"expected J_wiener_ref2va on ref2va, got {None if tr_ref is None else tr_ref[3]!r}")

                    # Case 3 & 4: `fasth3` (no `J_wiener_fasth3`) and `vision_tokens` (`erasure.mu_a` present) return None
                    if (
                        cv_nodes._transport_erasure_to_h3_image(
                            t_xf_disk, m_xf_disk, vec_family="fasth3", target_norm=67.5
                        )
                        is not None
                    ):
                        errs.append("_transport_erasure_to_h3_image did not decline partial-refiner 'fasth3' vector")
                    if (
                        cv_nodes._transport_erasure_to_h3_image(
                            {**t_xf_disk, "erasure.mu_a": mu_src_xf},
                            m_xf_disk,
                            vec_family="fl2va",
                            target_norm=67.5,
                        )
                        is not None
                    ):
                        errs.append("_transport_erasure_to_h3_image did not decline affine vision_tokens 'erasure.mu_a' vector")

                    # Case 5: Absent `j_lens` bundle falls back cleanly to 1D projection + skip advisory
                    cv_nodes._j_lens.bundle_available = lambda *a, **kw: False
                    p_xf_nobundle = cv_nodes.attach_control_vector(
                        img_patcher,
                        xf_lora_path,
                        strength=1.0,
                        mode="add_norm_matched_erasure",
                        mask="scene_only",
                        video_scale=1.0,
                        audio_scale=0.0,
                        allow_recipe_mismatch=False,
                    )
                    sp_xf_nb = p_xf_nobundle.model_options["transformer_options"][cv_nodes.WRAPPER_KEY][-1]
                    if sp_xf_nb.erasure_vr is not None or not any("skipping 'fl2va' post-refiner erasure.vr" in a for a in sp_xf_nb.advisories):
                        errs.append(f"absent j_lens bundle did not fall back to 1D skip advisory: {sp_xf_nb.advisories}")
                finally:
                    cv_nodes._j_lens.bundle_available = orig_ba_xf
                    cv_nodes._j_lens.load_j_lens_bundle = orig_lb_xf
                    cv.detect_family = orig_df_xf

                # Selective `<Video N>` release (`video_end_percent=0.50` while `end_percent=1.0`):
                # Keeps `<Picture N>` (`kind="image"`), visual `cond` keyframes, `<Audio N>`, and
                # `<Video+Audio N>`'s `ref_audio` active while dropping only `<Video N>` / `<Video+Audio N>`
                # `ref_img` segments and their exact `cond_video_latents` entries without shifting 3D RoPE.
                from comfy.ldm.minimax.model import PackedLayout

                class _CaptureAVDM(dm.__class__):
                    def __init__(self):
                        torch.nn.Module.__init__(self)
                        self.condition_proj = dm.condition_proj
                        self.token_refiner = dm.token_refiner
                        self.seen_payloads: list[dict] = []

                    def run_step(self, x, timestep, context, transformer_options={}, **kwargs):
                        self.seen_payloads.append(dict(kwargs.get("minimax_payload") or {}))
                        return x

                cap_dm = _CaptureAVDM()
                cap_patcher = _MockPatcher(cap_dm, ckpt_path)
                vid_rel_patcher = cv_nodes.MiniMaxH3ReleaseReferences.execute(
                    cap_patcher,
                    end_percent=1.0,
                    clean_level=0.999,
                    audio_end_percent=0.50,
                    audio_clean_level=1.0,
                    video_end_percent=0.50,
                ).args[0]

                kf_vis_lat = torch.full((1, 24, 1, 4, 4), 11.0)
                kf_aud_lat = torch.full((1, 32, 2, 6), 12.0)
                pic1_lat = torch.full((1, 24, 1, 4, 4), 21.0)
                vid1_lat = torch.full((1, 24, 3, 4, 4), 31.0)
                va2_lat = torch.full((1, 24, 2, 4, 4), 41.0)
                va2_aud = torch.full((1, 32, 2, 5), 42.0)
                aud1_lat = torch.full((1, 32, 2, 4), 51.0)
                pic2_lat = torch.full((1, 24, 1, 4, 4), 61.0)

                mixed_kfs = [
                    {"resolved_frame_index": 0, "latent": kf_vis_lat},
                    {"resolved_frame_index": 12, "audio_latent": kf_aud_lat},
                ]
                mixed_refs = [
                    {"kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 4, "latent": pic1_lat},
                    {"kind": "audio", "ref_audio_t": 4, "audio_latent": aud1_lat},
                    {"kind": "video", "latent_t": 3, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0, "latent": vid1_lat},
                    {
                        "kind": "video_audio",
                        "latent_t": 2,
                        "latent_h": 4,
                        "latent_w": 4,
                        "ref_audio_t": 5,
                        "latent": va2_lat,
                        "audio_latent": va2_aud,
                    },
                    {"kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 4, "latent": pic2_lat},
                ]
                orig_lay = PackedLayout(6, 4, 4, 4, 10, keyframes=mixed_kfs, refs=mixed_refs)
                base_mixed_payload = {
                    "keyframes": mixed_kfs,
                    "refs": mixed_refs,
                    "cond_video_latents": [kf_vis_lat, pic1_lat, vid1_lat, va2_lat, pic2_lat],
                    "cond_audio_latents": [kf_aud_lat, aud1_lat, va2_aud],
                    "layout": orig_lay,
                    "text_token_tags": torch.ones((1, 6), dtype=torch.long),
                }
                x_av_vid = torch.zeros((1, 24, 4, 4, 4), dtype=torch.float32)
                x_av_aud = torch.zeros((1, 32, 2, 10), dtype=torch.float32)
                ctx_av = torch.ones((1, 6, cv.POST_REFINER_DIM), dtype=torch.float32)
                sched6 = torch.tensor([1.0, 0.97, 0.92, 0.80, 0.57, 0.33, 0.0], dtype=torch.float32)

                # Step 1 (frac = 1/6 < 0.50): nothing released
                vid_rel_patcher.invoke_diffusion_model(
                    [x_av_vid, x_av_aud],
                    torch.tensor([970.0]),
                    ctx_av,
                    {"sample_sigmas": sched6, "sigmas": torch.tensor([0.97])},
                    minimax_payload=base_mixed_payload,
                )
                # Step 3 (frac = 3/6 = 0.50 >= 0.50): <Video 1>, <Video+Audio 2> ref_img, and cond_audio dropped; <Picture 1/2> + cond + ref_audio kept!
                vid_rel_patcher.invoke_diffusion_model(
                    [x_av_vid, x_av_aud],
                    torch.tensor([800.0]),
                    ctx_av,
                    {"sample_sigmas": sched6, "sigmas": torch.tensor([0.80])},
                    minimax_payload=base_mixed_payload,
                )
                if len(cap_dm.seen_payloads) != 2:
                    errs.append(f"expected 2 captured AV payloads, got {len(cap_dm.seen_payloads)}")
                else:
                    p_early, p_late = cap_dm.seen_payloads
                    if len(p_early.get("cond_video_latents") or ()) != 5:
                        errs.append(f"step 1 unexpectedly altered cond_video_latents len={len(p_early.get('cond_video_latents') or ())}")
                    late_vlats = p_late.get("cond_video_latents") or []
                    if len(late_vlats) != 3 or not (
                        late_vlats[0] is kf_vis_lat and late_vlats[1] is pic1_lat and late_vlats[2] is pic2_lat
                    ):
                        errs.append(f"step 3 selective video_end_percent sliced wrong cond_video_latents: {[float(t.flatten()[0]) for t in late_vlats]}")
                    late_alats = p_late.get("cond_audio_latents") or []
                    if len(late_alats) != 2 or not (late_alats[0] is aud1_lat and late_alats[1] is va2_aud):
                        errs.append(f"step 3 selective release sliced wrong cond_audio_latents: {[float(t.flatten()[0]) for t in late_alats]}")
                    late_refs = p_late.get("refs") or []
                    if [r.get("kind") for r in late_refs] != ["image", "audio", "audio", "image"]:
                        errs.append(f"step 3 kept_refs kinds mismatch: {[r.get('kind') for r in late_refs]}")
                    late_lay = p_late.get("layout")
                    # Dropped rows: cond_audio (6*2=12) + vid1 ref_img (3*4=12) + va2 ref_img (2*4=8) = 32 rows
                    if getattr(late_lay, "seq_len", None) != orig_lay.seq_len - 32:
                        errs.append(
                            f"step 3 selective layout seq_len={getattr(late_lay, 'seq_len', None)} != expected {orig_lay.seq_len - 32}"
                        )
                    if getattr(late_lay, "signature", None) != orig_lay.signature:
                        errs.append("step 3 selective layout changed signature")
                    # Target video segment is last in both layouts and MUST keep identical 3D RoPE position_ids
                    orig_vid_seg = orig_lay.segments[-1]
                    late_vid_seg = late_lay.segments[-1]
                    if not torch.equal(
                        orig_lay.position_ids[orig_vid_seg[0] : orig_vid_seg[1]],
                        late_lay.position_ids[late_vid_seg[0] : late_vid_seg[1]],
                    ):
                        errs.append("step 3 video_end_percent shifted target video 3D RoPE position_ids")

                # Phase 1: Mid-clip `guide_end_percent` release (90 frames => latent_t = 27).
                # Preserves first_frame (0), last_frame (89), audio-only keyframes (15),
                # and <Picture 1>/<Video 1> refs while dropping paired guide + mask mid-clip
                # entries (34) after guide_end_percent, isolating released_layout_cache on
                # drop_guide, and handling simultaneous video_end_percent + guide_end_percent.
                cap_guide_dm = _CaptureAVDM()
                cap_guide_patcher = _MockPatcher(cap_guide_dm, ckpt_path)
                g_only_patcher = cv_nodes.MiniMaxH3ReleaseReferences.execute(
                    cap_guide_patcher,
                    end_percent=1.0,
                    clean_level=0.999,
                    audio_end_percent=1.0,
                    audio_clean_level=1.0,
                    video_end_percent=1.0,
                    guide_end_percent=0.50,
                ).args[0]
                g_and_v_patcher = cv_nodes.MiniMaxH3ReleaseReferences.execute(
                    cap_guide_patcher,
                    end_percent=1.0,
                    clean_level=0.999,
                    audio_end_percent=1.0,
                    audio_clean_level=1.0,
                    video_end_percent=0.50,
                    guide_end_percent=0.50,
                ).args[0]

                kf_first_lat = torch.full((1, 24, 1, 4, 4), 101.0)
                kf_aud90_lat = torch.full((1, 32, 2, 5), 102.0)
                kf_mid_lat = torch.full((1, 24, 1, 4, 4), 103.0)
                kf_mask_lat = torch.full((1, 24, 1, 4, 4), 104.0)
                kf_last_lat = torch.full((1, 24, 1, 4, 4), 105.0)
                pic90_lat = torch.full((1, 24, 1, 4, 4), 201.0)
                vid90_lat = torch.full((1, 24, 2, 4, 4), 202.0)

                kfs_90 = [
                    {"resolved_frame_index": 0, "latent": kf_first_lat},
                    {"resolved_frame_index": 15, "audio_latent": kf_aud90_lat},
                    {"resolved_frame_index": 34, "latent": kf_mid_lat},
                    {"resolved_frame_index": 34, "latent": kf_mask_lat},
                    {"resolved_frame_index": 89, "latent": kf_last_lat},
                ]
                refs_90 = [
                    {"kind": "image", "latent_t": 1, "latent_h": 4, "latent_w": 4, "latent": pic90_lat},
                    {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 4, "ref_audio_t": 0, "latent": vid90_lat},
                ]
                lay_90 = PackedLayout(6, 27, 4, 4, 150, keyframes=kfs_90, refs=refs_90)
                payload_90 = {
                    "keyframes": kfs_90,
                    "refs": refs_90,
                    "cond_video_latents": [kf_first_lat, kf_mid_lat, kf_mask_lat, kf_last_lat, pic90_lat, vid90_lat],
                    "cond_audio_latents": [kf_aud90_lat],
                    "layout": lay_90,
                    "text_token_tags": torch.ones((1, 6), dtype=torch.long),
                }
                x90_vid = torch.zeros((1, 24, 27, 4, 4), dtype=torch.float32)
                x90_aud = torch.zeros((1, 32, 2, 150), dtype=torch.float32)

                # Step 0 (early): nothing dropped
                g_only_patcher.invoke_diffusion_model(
                    [x90_vid, x90_aud],
                    torch.tensor([1000.0]),
                    ctx_av,
                    {"sample_sigmas": sched6, "sigmas": torch.tensor([1.0])},
                    minimax_payload=payload_90,
                )
                # Step 4 (late): only mid-clip guide + mask (frame 34) dropped; endpoints, audio keyframe & all refs survive
                g_only_patcher.invoke_diffusion_model(
                    [x90_vid, x90_aud],
                    torch.tensor([570.0]),
                    ctx_av,
                    {"sample_sigmas": sched6, "sigmas": torch.tensor([0.57])},
                    minimax_payload=payload_90,
                )
                # Step 5 (late repeat): hits 5-tuple released_layout_cache for identical drop_guide layout
                g_only_patcher.invoke_diffusion_model(
                    [x90_vid, x90_aud],
                    torch.tensor([330.0]),
                    ctx_av,
                    {"sample_sigmas": sched6, "sigmas": torch.tensor([0.33])},
                    minimax_payload=payload_90,
                )
                # Simultaneous guide_end_percent + video_end_percent at step 4
                g_and_v_patcher.invoke_diffusion_model(
                    [x90_vid, x90_aud],
                    torch.tensor([570.0]),
                    ctx_av,
                    {"sample_sigmas": sched6, "sigmas": torch.tensor([0.57])},
                    minimax_payload=payload_90,
                )
                if len(cap_guide_dm.seen_payloads) != 4:
                    errs.append(f"expected 4 captured guide_end_percent payloads, got {len(cap_guide_dm.seen_payloads)}")
                else:
                    pg_early, pg_late1, pg_late2, pg_both = cap_guide_dm.seen_payloads
                    if len(pg_early.get("cond_video_latents") or ()) != 6:
                        errs.append(f"guide_end_percent early step altered cond_video_latents: {len(pg_early.get('cond_video_latents') or ())}")
                    g_vlats = pg_late1.get("cond_video_latents") or []
                    if g_vlats != [kf_first_lat, kf_last_lat, pic90_lat, vid90_lat]:
                        errs.append(f"guide_end_percent late step sliced wrong cond_video_latents: {[float(t.flatten()[0]) for t in g_vlats]}")
                    g_kfs = pg_late1.get("keyframes") or []
                    if [int(k["resolved_frame_index"]) for k in g_kfs] != [0, 15, 89]:
                        errs.append(f"guide_end_percent late step kept wrong keyframe indices: {g_kfs}")
                    g_lay = pg_late1.get("layout")
                    # Dropped 2 mid-clip cond segments * (1 * 4 rows each) = 8 rows
                    if getattr(g_lay, "seq_len", None) != lay_90.seq_len - 8:
                        errs.append(f"guide_end_percent seq_len={getattr(g_lay, 'seq_len', None)} != {lay_90.seq_len - 8}")
                    if sum(1 for _a, _b, k in g_lay.segments if k == "cond") != 2:
                        errs.append(f"expected 2 surviving endpoint cond segments (first+last), got {g_lay.segments}")
                    if pg_late2.get("layout") is not g_lay:
                        errs.append("guide_end_percent late step repeat did not hit released_layout_cache")
                    # Preserve 3D RoPE position_ids on final target video & audio segments
                    if not torch.equal(
                        lay_90.position_ids[lay_90.segments[-1][0] : lay_90.segments[-1][1]],
                        g_lay.position_ids[g_lay.segments[-1][0] : g_lay.segments[-1][1]],
                    ) or not torch.equal(
                        lay_90.position_ids[lay_90.segments[-2][0] : lay_90.segments[-2][1]],
                        g_lay.position_ids[g_lay.segments[-2][0] : g_lay.segments[-2][1]],
                    ):
                        errs.append("guide_end_percent shifted target video/audio 3D RoPE position_ids")
                    # Simultaneous guide_end_percent + video_end_percent keeps [first_frame, last_frame, Picture 1]
                    b_vlats = pg_both.get("cond_video_latents") or []
                    if b_vlats != [kf_first_lat, kf_last_lat, pic90_lat] or [r.get("kind") for r in (pg_both.get("refs") or ())] != ["image"]:
                        errs.append(f"simultaneous guide+video release failed: vlats={len(b_vlats)}, refs={pg_both.get('refs')}")
                    # WeakKeyDictionary GC regression: both non-trivial drop and no-op drop (released is orig) must release orig_layout
                    import gc as _gc
                    import weakref as _weakref
                    cap_gc_dm = _CaptureAVDM()
                    gc_patcher = cv_nodes.MiniMaxH3ReleaseReferences.execute(
                        _MockPatcher(cap_gc_dm, ckpt_path),
                        end_percent=0.50,
                        clean_level=0.999,
                        audio_end_percent=1.0,
                        audio_clean_level=1.0,
                        video_end_percent=1.0,
                        guide_end_percent=0.50,
                    ).args[0]
                    gc_refs: list[_weakref.ReferenceType[Any]] = []
                    for _noop_case in (False, True):
                        if _noop_case:
                            _tmp_lay = PackedLayout(6, 1, 4, 4, 2)
                            _tmp_payload = {"keyframes": [{"resolved_frame_index": 0, "latent": kf_first_lat}], "cond_video_latents": [kf_first_lat], "layout": _tmp_lay}
                        else:
                            _tmp_lay = PackedLayout(6, 27, 4, 4, 150, keyframes=kfs_90, refs=refs_90)
                            _tmp_payload = {"keyframes": kfs_90, "refs": refs_90, "cond_video_latents": [kf_first_lat, kf_mid_lat, kf_mask_lat, kf_last_lat, pic90_lat, vid90_lat], "layout": _tmp_lay}
                        gc_refs.append(_weakref.ref(_tmp_lay))
                        gc_patcher.invoke_diffusion_model(
                            [x90_vid, x90_aud],
                            torch.tensor([570.0]),
                            ctx_av,
                            {"sample_sigmas": sched6, "sigmas": torch.tensor([0.57])},
                            minimax_payload=_tmp_payload,
                        )
                        cap_gc_dm.seen_payloads.clear()
                        del _tmp_payload, _tmp_lay
                    _gc.collect()
                    if any(r() is not None for r in gc_refs):
                        errs.append("released_layout_cache retained strong reference to orig_layout after render (non-trivial or no-op drop)")
                    # Paired single-frame endpoint guard: total_frames=1 keyframe at idx=0 never drops
                    sf_kfs = [{"resolved_frame_index": 0, "latent": kf_first_lat}]
                    sf_lay = PackedLayout(6, 1, 4, 4, 2, keyframes=sf_kfs)
                    sf_payload = {
                        "keyframes": sf_kfs,
                        "cond_video_latents": [kf_first_lat],
                        "layout": sf_lay,
                        "text_token_tags": torch.ones((1, 6), dtype=torch.long),
                    }
                    cap_guide_dm.seen_payloads.clear()
                    g_only_patcher.invoke_diffusion_model(
                        [torch.zeros((1, 24, 1, 4, 4)), torch.zeros((1, 32, 2, 2))],
                        torch.tensor([570.0]),
                        ctx_av,
                        {"sample_sigmas": sched6, "sigmas": torch.tensor([0.57])},
                        minimax_payload=sf_payload,
                    )
                    if len(cap_guide_dm.seen_payloads[0].get("cond_video_latents") or ()) != 1:
                        errs.append("guide_end_percent unexpectedly dropped t=1 single-frame keyframe")

    errs.extend(_check_nov15_steer_prose_and_ph3_family())
    return errs


def _check_nov15_steer_prose_and_ph3_family() -> list[str]:
    """Verify P-H3-Image family routing, sectionless prose field masks, and MiniMaxH3Steer.edit_pass."""
    import comfy.ldm.minimax.model as mm_mod
    import control_vector_nodes as cv_nodes
    import h3_spans
    import j_lens

    errs: list[str] = []

    # 1. P-H3-Image / un-LoRA'd fl2va routing never collides with "h3_image"
    for alias, expected_fam in (
        ("ph3_image", "fl2va_base"),
        ("p_h3_image", "fl2va_base"),
        ("fl2va_base", "fl2va_base"),
        ("h3_image", "h3_image"),
    ):
        got = j_lens._canonical_synth_family(alias)
        if got != expected_fam:
            errs.append(f"j_lens._canonical_synth_family({alias!r}) returned {got!r}, expected {expected_fam!r}")

    # 2. Sectionless prose (single-paragraph image/edit prompt): fields=['description'] must steer,
    # while soundscape_only and fields=['overall_soundscape'] must remain all-False.
    prose_txt = "A brass lantern glows on a rainy cobblestone street."
    seq_len = 32
    prose_spans = h3_spans.span_masks_from_prompt(prose_txt, seq_len)
    prose_tags = torch.ones((1, seq_len), dtype=torch.long)
    prose_tags_raw = [1] * seq_len
    prose_payload = {"text_token_tags": prose_tags, "h3_span_masks": prose_spans}

    def _prose_spec(mask_sel: str) -> cv_nodes._AppliedVectorSpec:
        return cv_nodes._AppliedVectorSpec(
            vector_name="prose_test",
            vector=torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32),
            strength=1.0,
            mode="add",
            mask=mask_sel,
            start_percent=0.0,
            end_percent=1.0,
            metadata={"family": "fl2va", "measured_under": {"prefix": "none"}},
            advisories=(),
        )

    m_desc = cv_nodes._resolve_custom_inference_mask(
        _prose_spec(h3_spans.fields_mask(["description"])),
        tags_raw=prose_tags_raw,
        tags_2d=prose_tags,
        payload=prose_payload,
        L=seq_len,
        device=torch.device("cpu"),
    )
    if m_desc is None or int(m_desc.sum().item()) <= 0:
        errs.append(f"sectionless prose fields=['description'] mask expected non-empty, got {m_desc}")
    for empty_label, empty_sel in (
        ("soundscape_only", "soundscape_only"),
        ("fields=['overall_soundscape']", h3_spans.fields_mask(["overall_soundscape"])),
    ):
        m_empty = cv_nodes._resolve_custom_inference_mask(
            _prose_spec(empty_sel),
            tags_raw=prose_tags_raw,
            tags_2d=prose_tags,
            payload=prose_payload,
            L=seq_len,
            device=torch.device("cpu"),
        )
        if m_empty is None or int(m_empty.sum().item()) != 0:
            errs.append(
                f"sectionless prose {empty_label} expected all-False mask, got "
                f"sum={None if m_empty is None else int(m_empty.sum().item())}"
            )

    # 3. MiniMaxH3Steer.edit_pass filtering in _make_control_vector_wrapper and MiniMaxH3Steer.execute
    v_both = torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32) * 1.0
    v_orig = torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32) * 2.0
    v_edit = torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32) * 4.0
    base_meta = {"family": "fl2va", "measured_under": {"prefix": "none"}}
    specs_ep = tuple(
        cv_nodes._AppliedVectorSpec(
            vector_name=f"ep_{ep}",
            vector=vec,
            strength=1.0,
            mode="add",
            mask="non_vision",
            start_percent=0.0,
            end_percent=1.0,
            metadata=base_meta,
            advisories=(),
            edit_pass=ep,
        )
        for ep, vec in (("both", v_both), ("original_only", v_orig), ("edited_only", v_edit))
    )
    wrap_ep = cv_nodes._make_control_vector_wrapper(specs_ep)
    ctx_zero = torch.zeros((1, seq_len, cv.POST_REFINER_DIM), dtype=torch.float32)
    for pass_label, payload_in, expected_val in (
        ("original", {"text_token_tags": prose_tags, "h3_edit_pass": "original"}, 3.0),
        ("edited", {"text_token_tags": prose_tags, "h3_edit_pass": "edited"}, 5.0),
        ("absent (1-pass BasicGuider)", {"text_token_tags": prose_tags}, 1.0),
    ):
        ctx_out = wrap_ep(
            lambda x, ts, ctx, topts, **kw: ctx,
            None,
            torch.tensor([0.9]),
            ctx_zero,
            {},
            minimax_payload=payload_in,
        )
        expected_ctx = torch.full_like(ctx_zero, expected_val)
        if not torch.allclose(ctx_out, expected_ctx, atol=1e-6):
            errs.append(
                f"_make_control_vector_wrapper edit_pass={pass_label}: expected {expected_val}, "
                f"got {float(ctx_out[0, 0, 0].item())}"
            )

    class _MiniDM(mm_mod.MiniMaxH3Model):
        def __init__(self):
            torch.nn.Module.__init__(self)
            gen_ep = torch.Generator().manual_seed(17)
            self.condition_proj = SimpleNamespace(
                weight=torch.randn((cv.POST_REFINER_DIM, cv.ENCODER_DIM), generator=gen_ep, dtype=torch.bfloat16),
                bias=torch.randn((cv.POST_REFINER_DIM,), generator=gen_ep, dtype=torch.bfloat16),
            )
            self.token_refiner = SimpleNamespace(
                final_norm=SimpleNamespace(
                    weight=torch.randn((cv.POST_REFINER_DIM,), generator=gen_ep, dtype=torch.bfloat16)
                )
            )

    class _MiniPatcher:
        def __init__(self, dm=None):
            self.model = SimpleNamespace(diffusion_model=dm or _MiniDM())
            self.cached_patcher_init = None
            self.backup = {}
            self.model_options = {"transformer_options": {}}
            self.wrappers = {}

        def clone(self):
            c = _MiniPatcher(self.model.diffusion_model)
            c.model_options = {"transformer_options": dict(self.model_options["transformer_options"])}
            c.wrappers = {k: {wk: list(wv) for wk, wv in v.items()} for k, v in self.wrappers.items()}
            return c

        def get_model_object(self, name: str):
            if name == "diffusion_model":
                return self.model.diffusion_model
            raise KeyError(name)

    with tempfile.TemporaryDirectory() as ep_tmp:
        mini_patcher = _MiniPatcher()
        ep_path = Path(ep_tmp) / "ep_test__fl2va__diff_span.safetensors"
        ep_meta = {
            "format": cv.FORMAT_VERSION,
            "name": "ep_test",
            "quality": "edit_pass test",
            "pairs": {"path": "test.toml", "sha256": "0", "n_pairs": 1, "n_holds": 0},
            "recipe": {"checkpoint": {"file": "mock.safetensors", "sha256": "0"}, "loras": [], "encoder": {"file": "mock.safetensors", "sha256": "0"}},
            "family": cv.detect_family(mini_patcher),
            "measured_under": {"mode": "t2va", "frame": "scene", "prefix": "none", "pooling": "scene_text"},
            "points": {"post_refiner": {"unit": "mean_pair_difference", "raw_norm": float(torch.linalg.vector_norm(v_both).item()), "median_row_norm": 42.0}},
            "quality_report": {"mean_pairwise_cosine": 0.6, "split_half_cosine": 0.8, "per_pair_cosine": [0.6]},
            "provenance": {"core_revision": "0", "pack_commit": "0", "created_utc": "2026-11-15T00:00:00Z", "made_by": "check_control_vectors"},
        }
        cv.save_vector(ep_path, {"vector.post_refiner": v_both}, ep_meta)
        (loaded_ep,) = cv_nodes.MiniMaxH3LoadControlVector.execute(vector=str(ep_path))
        (p_ep,) = cv_nodes.MiniMaxH3Steer.execute(
            model=mini_patcher,
            vector="none",
            strength=1.0,
            mode="add",
            target="non_vision",
            allow_recipe_mismatch=True,
            custom_vector=loaded_ep,
            edit_pass="edited_only",
        )
        attached = p_ep.model_options.get("transformer_options", {}).get(cv_nodes.WRAPPER_KEY, ())
        if len(attached) != 1 or getattr(attached[0], "edit_pass", None) != "edited_only":
            errs.append(f"MiniMaxH3Steer.execute(edit_pass='edited_only') attached unexpected specs: {attached}")
        errs.extend(
            _expect_refusal(
                lambda: cv_nodes.MiniMaxH3Steer.execute(
                    model=mini_patcher,
                    vector="none",
                    allow_recipe_mismatch=True,
                    custom_vector=loaded_ep,
                    edit_pass="bogus",
                ),
                "edit_pass must be one of",
                "MiniMaxH3Steer refusal on unknown edit_pass",
            )
        )

        # CLI status: defaults unit_mean=False on --rebuild-stale (matching build_cmd L444),
        # honors --unit-mean / --no-unit-mean, and computes advisories without mutating stale_stems.
        from bench.control_vector import build_cmd as _build_cmd, cli as _cv_cli

        ns_def = _cv_cli.build_parser().parse_args(["status"])
        ns_on = _cv_cli.build_parser().parse_args(["status", "--unit-mean"])
        ns_off = _cv_cli.build_parser().parse_args(["status", "--no-unit-mean"])
        if bool(ns_def.unit_mean) or not bool(ns_on.unit_mean) or bool(ns_off.unit_mean):
            errs.append(
                f"CLI status unit_mean parse mismatch: def={ns_def.unit_mean!r}, "
                f"on={ns_on.unit_mean!r}, off={ns_off.unit_mean!r}"
            )

        st_tmp = Path(ep_tmp) / "status_unit_mean"
        (st_tmp / "toml").mkdir(parents=True, exist_ok=True)
        (st_tmp / "vec").mkdir(parents=True, exist_ok=True)
        (st_tmp / "toml" / "demo_card.toml").write_text(
            '[vector]\nname = "demo_card"\nquality = "demo"\na_side = "red"\nb_side = "blue"\n'
            'mode = "t2va"\nframe = "scene"\n\n[[pair]]\n'
            'a = \'\'\'integrated_multimodal_description: [Shot 1] Live-action, cinematic, red coat in a quiet room.\n\n'
            'overall_soundscape: Quiet room tone.\n\nnon_diegetic_music: N/A\'\'\'\n'
            'b = \'\'\'integrated_multimodal_description: [Shot 1] Live-action, cinematic, blue coat in a quiet room.\n\n'
            'overall_soundscape: Quiet room tone.\n\nnon_diegetic_music: N/A\'\'\'\n',
            encoding="utf-8",
        )
        seen_um: list[bool] = []
        seen_fams: list[Any] = []
        orig_cmd_rebuild = _build_cmd.cmd_rebuild
        orig_bundle_inspect = _build_cmd._inspect_bundle_status
        _build_cmd.cmd_rebuild = lambda a: (seen_um.append(bool(a.unit_mean)), seen_fams.append(a.families)) and 0  # type: ignore[assignment]
        _build_cmd._inspect_bundle_status = lambda _p: ([], [], {"has_fl2va_base": True, "has_h3_image": True, "recipe_hashes": {}})  # type: ignore[assignment]
        try:
            _build_cmd.cmd_status(
                _cv_cli.build_parser().parse_args([
                    "status", "--rebuild-stale", "--bundle", str(st_tmp / "missing.safetensors"),
                    "--dir", str(st_tmp / "vec"), "--toml-dir", str(st_tmp / "toml"),
                ])
            )
            _build_cmd.cmd_status(
                _cv_cli.build_parser().parse_args([
                    "status", "--rebuild-stale", "--unit-mean", "--families", "both", "--bundle", str(st_tmp / "missing.safetensors"),
                    "--dir", str(st_tmp / "vec"), "--toml-dir", str(st_tmp / "toml"),
                ])
            )
        finally:
            _build_cmd.cmd_rebuild = orig_cmd_rebuild  # type: ignore[assignment]
            _build_cmd._inspect_bundle_status = orig_bundle_inspect  # type: ignore[assignment]
        if seen_um != [False, True]:
            errs.append(f"cmd_status --rebuild-stale forwarded unit_mean={seen_um!r}, expected [False, True]")
        if seen_fams != [None, "both"]:
            errs.append(f"cmd_status --rebuild-stale forwarded families={seen_fams!r}, expected [None, 'both']")
        import h3_rules
        if not h3_rules.STEER_DEFAULTS["allow_recipe_mismatch"] or not h3_rules.CONTROL_VECTOR_DEFAULTS["allow_recipe_mismatch"]:
            errs.append("STEER_DEFAULTS and CONTROL_VECTOR_DEFAULTS allow_recipe_mismatch should default to True")
        warns_default_mm = cv.check_vector_compatibility(
            {
                "format": cv.FORMAT_VERSION,
                "name": "mm_default",
                "quality": "q",
                "family": "fl2va",
                "recipe": {
                    "checkpoint": {"file": "other_ckpt.safetensors", "sha256": "a" * 64},
                    "encoder": {"file": "enc.safetensors", "sha256": "b" * 64},
                    "loras": [{"file": "custom_lora.safetensors", "sha256": "c" * 64, "strength": 1.0, "applied": "branch"}],
                },
                "measured_under": {"mode": "t2va", "frame": "scene", "prefix": "s", "pooling": "diff_span"},
                "points": {"post_refiner": {"unit": "mean_pair_difference", "raw_norm": 1.0, "median_row_norm": 164.0}},
                "pairs": {"path": "x.toml", "sha256": "d" * 64, "n_pairs": 1, "n_holds": 0, "a_side": "a", "b_side": "b", "differing_sections": ["integrated_multimodal_description"], "pair_spans": []},
                "quality_report": {"mean_pairwise_cosine": None, "split_half_cosine": None, "per_pair_cosine": [], "j_lens_readout": {}},
                "provenance": {"core_revision": "test", "pack_commit": "test", "created_utc": "2026-11-20T00:00:00Z", "made_by": "test"},
            },
            loaded_family="ref2va",
            loaded_recipe={"checkpoint": {"file": "cur.safetensors", "sha256": "1" * 64}, "loras": [], "encoder": {"file": "enc.safetensors", "sha256": "b" * 64}},
        )
        if not warns_default_mm:
            errs.append("check_vector_compatibility default should warn and apply across checkpoint/LoRA mismatch")
        ns_stat = _cv_cli.build_parser().parse_args(["status"])
        if getattr(ns_stat, "families", "sentinel") is not None:
            errs.append(f"CLI status --families default expected None (checks fl2va, preserves existing siblings on --rebuild-stale), got {getattr(ns_stat, 'families', None)!r}")
        for sub_act in getattr(_cv_cli.build_parser(), "_subparsers")._group_actions:
            insp_p = (getattr(sub_act, "choices", None) or {}).get("inspect")
            if insp_p is not None and any("--allow-recipe-mismatch" in a.option_strings for a in insp_p._actions):
                errs.append("CLI inspect must not expose --allow-recipe-mismatch")

        # --- Default add_norm_matched_erasure: schema, payload contract, runtime math, stacked warning, sculpt composition ---
        if h3_rules.STEER_DEFAULTS["mode"] != "add_norm_matched_erasure":
            errs.append(f"STEER_DEFAULTS['mode'] must be 'add_norm_matched_erasure', got {h3_rules.STEER_DEFAULTS['mode']!r}")
        if cv_nodes.STEER_MODES[0] != "add_norm_matched_erasure":
            errs.append(f"MiniMaxH3Steer STEER_MODES[0] must be 'add_norm_matched_erasure', got {cv_nodes.STEER_MODES!r}")
        if not cv.is_additive_mode("add_norm_matched_erasure") or not cv.is_norm_matched_mode("add_norm_matched_erasure"):
            errs.append("is_additive_mode/is_norm_matched_mode must return True for 'add_norm_matched_erasure'")
        from bench.control_vector import helpers as _h_cv
        if _h_cv._resolve_requested_families("h3_image") != ["h3_image"]:
            errs.append(f"_resolve_requested_families('h3_image') != ['h3_image']: {_h_cv._resolve_requested_families('h3_image')!r}")
        if _h_cv._resolve_requested_families("both") != ["fl2va", "ref2va"]:
            errs.append(f"_resolve_requested_families('both') must remain ['fl2va', 'ref2va'], got {_h_cv._resolve_requested_families('both')!r}")

        # --- Every vector command's encoder load takes the shared GPU job lock first (`helpers._load_clip`) ---
        import os as _os_lock

        from _lib import gpu_gate as _gate

        _loads: list[str] = []

        class _LoaderStandIn:
            @staticmethod
            def execute(encoder_name, device):
                _loads.append(device)
                return (SimpleNamespace(),)

        _saved_lock = (_os_lock.environ.get(_gate.LOCK_ENV), torch.cuda.is_available, _h_cv._free_idle_comfy_vram, _h_cv.cv_nodes._repo)
        with tempfile.TemporaryDirectory(prefix="h3_cv_lock_") as _lock_tmp:
            _lock_a, _lock_b = Path(_lock_tmp) / "a.lock", Path(_lock_tmp) / "b.lock"
            try:
                _os_lock.environ[_gate.LOCK_ENV] = str(_lock_a)
                torch.cuda.is_available = lambda: True
                _h_cv._free_idle_comfy_vram = lambda *a, **k: False
                _h_cv.cv_nodes._repo = lambda name: SimpleNamespace(MiniMaxH3EncoderLoader=_LoaderStandIn)
                with _gate.job_lock("another job", path=_lock_a):
                    try:
                        _h_cv._load_clip("enc", device="default")
                        errs.append("_load_clip on the card loaded the encoder while another GPU job held the lock")
                    except _gate.Refused as _exc:
                        if "another GPU job" not in str(_exc):
                            errs.append(f"_load_clip's refusal does not say another job holds the lock: {_exc}")
                    if _loads:
                        errs.append(f"_load_clip loaded the encoder before it was refused: {_loads}")
                    _h_cv._load_clip("enc", device="cpu")
                    if _loads != ["cpu"]:
                        errs.append(f"_load_clip(device='cpu') must load without the GPU lock, got {_loads}")
                _h_cv._load_clip("enc", device="default")
                if _loads[-1:] != ["default"] or _lock_a.absolute() not in _gate._held:
                    errs.append("_load_clip on the card must hold the GPU job lock once it has loaded")
                try:
                    _gate.job_lock("second", path=_lock_a).__enter__()
                    errs.append("a second job took the GPU lock while a vector command held it")
                except _gate.Refused:
                    pass
                _os_lock.environ[_gate.LOCK_ENV] = str(_lock_b)
                torch.cuda.is_available = lambda: False
                _h_cv._load_clip("enc", device="default")
                if _lock_b.absolute() in _gate._held:
                    errs.append("_load_clip took the GPU job lock on a machine with no card")
            finally:
                for _p in (_lock_a, _lock_b):
                    _holder = _gate._held.pop(_p.absolute(), None)
                    if _holder is not None:
                        _holder.__exit__(None, None, None)
                torch.cuda.is_available, _h_cv._free_idle_comfy_vram, _h_cv.cv_nodes._repo = _saved_lock[1:]
                if _saved_lock[0] is None:
                    _os_lock.environ.pop(_gate.LOCK_ENV, None)
                else:
                    _os_lock.environ[_gate.LOCK_ENV] = _saved_lock[0]

        g_er = torch.Generator(device="cpu").manual_seed(20261120)
        a_sp1 = torch.randn((12, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32)
        b_sp1 = a_sp1[:10] + 2.0 * torch.randn((1, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32)
        b_sp1 = torch.cat([b_sp1, torch.randn((4, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32) * 3.0], dim=0)
        a_sp2 = torch.randn((10, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32)
        b_sp2 = a_sp2 + 1.5 * torch.randn((1, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32)
        h_raw = torch.randn((2, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float64)
        q_h, _ = torch.linalg.qr(h_raw.T, mode="reduced")
        hold_b = q_h.T.to(dtype=torch.float32).contiguous()

        built_er = cv.build_pole_a_erasure([a_sp1, a_sp2], [b_sp1, b_sp2], [1.0, 1.0], hold_basis=hold_b)
        if built_er is None:
            errs.append("build_pole_a_erasure returned None on valid 22-row Pole-A spans")
        else:
            er_mu, er_vr, er_diag = built_er
            if er_mu.dtype != torch.float32 or er_vr.dtype != torch.float32 or er_diag.dtype != torch.float32:
                errs.append("build_pole_a_erasure must return float32 tensors")
            if er_vr.shape != (8, cv.POST_REFINER_DIM) or er_diag.shape != (8,):
                errs.append(f"unexpected erasure shapes: vr={tuple(er_vr.shape)}, diag={tuple(er_diag.shape)}")
            # Verify hold_basis orthogonalization on BOTH erasure.mu_d and erasure.vr
            mu_h_dot = float((er_mu.to(torch.float64) @ hold_b.to(torch.float64).T).abs().max().item())
            vr_h_dot = float((er_vr.to(torch.float64) @ hold_b.to(torch.float64).T).abs().max().item())
            if mu_h_dot > 1e-4 or vr_h_dot > 1e-4:
                errs.append(f"build_pole_a_erasure did not orthogonalize hold_basis: mu_dot={mu_h_dot}, vr_dot={vr_h_dot}")

            # Payload validation & safetensors round-trip
            er_meta = {
                "format": cv.FORMAT_VERSION,
                "name": "er_test",
                "quality": "q",
                "family": "fl2va",
                "recipe": {
                    "checkpoint": {"file": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "sha256": "0" * 64},
                    "encoder": {"file": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "sha256": "0" * 64},
                    "loras": [],
                },
                "measured_under": {"mode": "t2va", "frame": "scene", "prefix": "none", "pooling": "diff_span"},
                "points": {"post_refiner": {"unit": "mean_pair_difference", "raw_norm": float(torch.linalg.vector_norm(er_mu).item()), "median_row_norm": 265.0}},
                "pairs": {"path": "x.toml", "sha256": "d" * 64, "n_pairs": 2, "n_holds": 1, "a_side": "a", "b_side": "b", "differing_sections": ["integrated_multimodal_description"], "pair_spans": []},
                "quality_report": {"mean_pairwise_cosine": 0.65, "split_half_cosine": 0.65, "per_pair_cosine": [0.65, 0.65]},
                "provenance": {"core_revision": "test", "pack_commit": "test", "created_utc": "2026-11-20T00:00:00Z", "made_by": "test"},
            }
            er_v1d = er_mu.clone()
            er_enc = torch.randn((cv.ENCODER_DIM,), generator=g_er, dtype=torch.float32)
            er_enc = er_enc / torch.linalg.vector_norm(er_enc)
            er_path = st_tmp / "vec" / "er_test__fl2va__diff_span.safetensors"
            cv.save_vector(
                er_path,
                {
                    "vector.post_refiner": er_v1d,
                    "vector.encoder": er_enc,
                    "holds.post_refiner": hold_b,
                    "erasure.mu_d": er_mu,
                    "erasure.vr": er_vr,
                    "erasure.diag": er_diag,
                },
                er_meta,
            )
            rt_t, _ = cv.load_vector(er_path)
            if not ("erasure.vr" in rt_t and "erasure.diag" in rt_t and "erasure.mu_d" in rt_t):
                errs.append("erasure tensors did not round-trip through save_vector/load_vector")
            # Refusal checks on malformed erasure payloads
            for bad_name, bad_tensors in (
                ("missing diag", {"vector.post_refiner": er_v1d, "erasure.vr": er_vr}),
                ("mu_d without vr", {"vector.post_refiner": er_v1d, "erasure.mu_d": er_mu}),
                ("mu_a without vr", {"vector.post_refiner": er_v1d, "erasure.mu_a": er_mu}),
                ("rank mismatch", {"vector.post_refiner": er_v1d, "erasure.vr": er_vr, "erasure.diag": er_diag[:3]}),
                ("diag > 1", {"vector.post_refiner": er_v1d, "erasure.vr": er_vr, "erasure.diag": er_diag + 2.0}),
                ("non-orthonormal vr", {"vector.post_refiner": er_v1d, "erasure.vr": er_vr * 2.0, "erasure.diag": er_diag}),
            ):
                try:
                    cv._validate_vector_payload(bad_tensors, er_meta)
                    errs.append(f"_validate_vector_payload accepted invalid erasure payload ({bad_name})")
                except ValueError:
                    pass

            # Same-modality 1:1 spatial vision erasure (erasure.mu_a): exact 1:1 diff + uniform-cast erasure
            vis_shift_dir = torch.randn((cv.POST_REFINER_DIM,), generator=g_er, dtype=torch.float64) * 0.5
            a_v1 = torch.randn((12, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32)
            a_v2 = torch.randn((12, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32) + 2.0 * er_vr[0]
            b_v1 = a_v1 + vis_shift_dir.to(dtype=torch.float32)
            b_v2 = a_v2 + vis_shift_dir.to(dtype=torch.float32)
            sp_vis_er = cv.build_spatial_vision_erasure([a_v1, a_v2], [b_v1, b_v2])
            if sp_vis_er is None:
                errs.append("build_spatial_vision_erasure returned None on registered 12-patch pairs")
            else:
                v_mud, v_vr, v_diag, v_mua = sp_vis_er
                if not torch.allclose(v_mud.to(torch.float64), vis_shift_dir, atol=1e-4):
                    errs.append("build_spatial_vision_erasure 1:1 mu_d deviated from exact B - A")
                vis_er_path = st_tmp / "vec" / "vis_er_chk__ref2va__vision_tokens.safetensors"
                cv.save_vector(
                    vis_er_path,
                    {
                        "vector.post_refiner": v_mud.clone(),
                        "erasure.mu_d": v_mud,
                        "erasure.vr": v_vr,
                        "erasure.diag": v_diag,
                        "erasure.mu_a": v_mua,
                    },
                    {**er_meta, "name": "vis_er_chk", "family": "ref2va"},
                )
                rt_vis_t, _ = cv.load_vector(vis_er_path)
                if "erasure.mu_a" not in rt_vis_t:
                    errs.append("save_vector/load_vector dropped erasure.mu_a")
                # Identical patch rows shifted off mu_a: with mu_a centering, erasure activates; without mu_a, centered == 0!
                uni_rows = (v_mua.to(torch.float64) + 5.0 * v_vr[0].to(torch.float64)).unsqueeze(0).expand(4, -1).clone().to(torch.float32).unsqueeze(0)
                tags_uni = torch.zeros((1, 4), dtype=torch.long)
                out_uni_nomua = cv.apply_post_refiner(
                    uni_rows, tags_uni, [(v_mud, 1.0, "add_norm_matched_erasure")],
                    mask_vision=False, erasure_specs=[(v_vr, v_diag, v_mud)],
                )
                out_uni_with_mua = cv.apply_post_refiner(
                    uni_rows, tags_uni, [(v_mud, 1.0, "add_norm_matched_erasure")],
                    mask_vision=False, erasure_specs=[(v_vr, v_diag, v_mud, (), v_mua)],
                )
                if torch.allclose(out_uni_nomua, out_uni_with_mua, atol=1e-3):
                    errs.append("erasure.mu_a dataset centering did not preserve uniform-cast vision erasure vs single-image mean centering")

            # Runtime math: s=0 identity, s<0 matches 1D, RMS match at s=1.5, M=1 guard, per-row hold scrubbing
            ctx_er = torch.randn((1, 10, cv.POST_REFINER_DIM), generator=g_er, dtype=torch.float32) * 5.0
            tags_er = torch.ones((1, 10), dtype=torch.long)
            e_spec_list = [(er_vr, er_diag, er_mu)]
            out_s0 = cv.apply_post_refiner(ctx_er, tags_er, [(er_v1d, 0.0, "add_norm_matched_erasure")], erasure_specs=e_spec_list)
            if not torch.equal(out_s0, ctx_er):
                errs.append("add_norm_matched_erasure at s=0.0 was not bitwise identity")
            out_neg = cv.apply_post_refiner(ctx_er, tags_er, [(er_v1d, -1.0, "add_norm_matched_erasure")], erasure_specs=e_spec_list)
            out_neg_1d = cv.apply_post_refiner(ctx_er, tags_er, [(er_v1d, -1.0, "add_norm_matched")])
            if not torch.allclose(out_neg, out_neg_1d, atol=1e-5):
                errs.append("add_norm_matched_erasure at s=-1.0 did not match 1D add_norm_matched")
            # Direct Python API: s < 0 with 4-tuple per_spec_holds still honors per_spec_holds
            neg_hold_dir = torch.randn((cv.POST_REFINER_DIM,), generator=g_er, dtype=torch.float32)
            neg_hold_u = neg_hold_dir.to(torch.float64) / torch.linalg.vector_norm(neg_hold_dir.to(torch.float64))
            out_neg_held = cv.apply_post_refiner(
                ctx_er,
                tags_er,
                [(er_v1d, -1.0, "add_norm_matched_erasure")],
                erasure_specs=[(er_vr, er_diag, er_mu, ((neg_hold_dir, 1.0),))],
            )
            neg_hold_leak = float(((out_neg_held[0] - ctx_er[0]).to(torch.float64) @ neg_hold_u).abs().max().item())
            if neg_hold_leak > 1e-3:
                errs.append(f"apply_post_refiner s=-1.0 + 4-tuple per_spec_holds leaked {neg_hold_leak:.6f}")
            out_pos = cv.apply_post_refiner(ctx_er, tags_er, [(er_v1d, 1.5, "add_norm_matched_erasure")], erasure_specs=e_spec_list)
            diff_pos = (out_pos[0] - ctx_er[0]).to(torch.float64)
            got_rms = float(torch.sqrt((diff_pos ** 2).sum(dim=-1).mean()).item())
            if abs(got_rms - 1.5 * cv.NORM_MATCHED_TARGET) > 1e-2:
                errs.append(f"add_norm_matched_erasure s=1.5 RMS={got_rms:.4f} != {1.5 * cv.NORM_MATCHED_TARGET:.4f}")
            # M=1 single-row mask guard
            m_one = torch.zeros((10,), dtype=torch.bool)
            m_one[3] = True
            out_m1 = cv.apply_post_refiner(ctx_er, tags_er, [(er_v1d, 1.5, "add_norm_matched_erasure")], mask=m_one, erasure_specs=e_spec_list)
            if not bool(torch.isfinite(out_m1).all()):
                errs.append("add_norm_matched_erasure produced non-finite output on M=1 mask")
            # Per-row hold scrubbing: -e must NOT bypass a chained hold
            hold_dir = torch.randn((cv.POST_REFINER_DIM,), generator=g_er, dtype=torch.float32)
            hold_u = hold_dir.to(torch.float64) / torch.linalg.vector_norm(hold_dir.to(torch.float64))
            out_held = cv.apply_post_refiner(
                ctx_er,
                tags_er,
                [(er_v1d, 1.5, "add_norm_matched_erasure"), (hold_dir, 1.0, "hold")],
                erasure_specs=[(er_vr, er_diag, er_mu), None],
            )
            max_hold_leak = float(((out_held[0] - ctx_er[0]).to(torch.float64) @ hold_u).abs().max().item())
            if max_hold_leak > 1e-3:
                errs.append(f"add_norm_matched_erasure + hold leaked {max_hold_leak:.6f} along held direction")

            # Node-level checks: chained hold passes without refusal, streams="video_only" leaves audio untouched,
            # and cross-family h3_image transports erasure.vr via J_wiener + QR (or skips cleanly when j_lens is absent)
            er_patcher = _MiniPatcher()
            orig_det_fam_er = cv.detect_family
            cv.detect_family = lambda _m: "fl2va"  # type: ignore[assignment]
            try:
                er_m1 = cv_nodes.attach_control_vector(
                    er_patcher, er_path, strength=1.5, mode="add_norm_matched_erasure", mask="non_vision", video_scale=1.0, audio_scale=0.0
                )
                er_m2 = cv_nodes.attach_control_vector(er_m1, er_path, strength=1.0, mode="hold", mask="non_vision")
                er_specs = er_m2.model_options["transformer_options"][cv_nodes.WRAPPER_KEY]
                er_wrap = cv_nodes._make_control_vector_wrapper(er_specs)
                # Invoke wrapper on 2-stream AV x=[vid, aud]: pass 1 (video) is steered, pass 2 (audio, sj=0) is bitwise unchanged
                seen_stream_ctxs: list[torch.Tensor] = []
                def _cap_av_exec(x_in, ts_in, ctx_in, topts_in, **kw_in):
                    seen_stream_ctxs.append(ctx_in)
                    return x_in
                er_wrap(
                    _cap_av_exec,
                    [torch.zeros((1, 24, 1, 4, 4)), torch.zeros((1, 32, 2, 5))],
                    torch.tensor([1000.0]),
                    ctx_er,
                    {"sample_sigmas": torch.tensor([1.0, 0.0]), "sigmas": torch.tensor([1.0])},
                    minimax_payload={"text_token_tags": tags_er},
                )
                if len(seen_stream_ctxs) != 2:
                    errs.append(f"expected 2 stream-split calls for video_scale=1.0/audio_scale=0.0, got {len(seen_stream_ctxs)}")
                else:
                    if torch.equal(seen_stream_ctxs[0], ctx_er):
                        errs.append("add_norm_matched_erasure with video_scale=1.0 did not steer video stream")
                    if not torch.equal(seen_stream_ctxs[1], ctx_er):
                        errs.append("add_norm_matched_erasure with audio_scale=0.0 mutated audio stream context")
            finally:
                cv.detect_family = orig_det_fam_er  # type: ignore[assignment]
            # Cross-family h3_image auto-projection transports fl2va erasure.vr via J_ref_h3_image @ J_wiener + QR
            # when j_lens_h3 is available on disk, and falls back to None (1D) when j_lens_h3 is absent.
            h3img_dm = _MiniDM()
            h3img_dm.is_h3_image = True  # type: ignore[attr-defined]
            orig_is_h3img = cv_nodes._is_minimax_h3_image
            orig_det_fam = cv.detect_family
            orig_ba_er = cv_nodes._j_lens.bundle_available
            cv_nodes._is_minimax_h3_image = lambda d: getattr(d, "is_h3_image", False)  # type: ignore[assignment]
            cv.detect_family = lambda _m: "h3_image"  # type: ignore[assignment]
            try:
                h3img_patcher = _MiniPatcher(h3img_dm)
                h3img_attached = cv_nodes.attach_control_vector(
                    h3img_patcher, er_path, strength=1.5, mode="add_norm_matched_erasure"
                )
                h3img_specs = h3img_attached.model_options["transformer_options"][cv_nodes.WRAPPER_KEY]
                if orig_ba_er():
                    if h3img_specs[0].erasure_vr is None:
                        errs.append("cross-family h3_image auto-projection dropped fl2va erasure.vr despite live j_lens_h3")
                    else:
                        vr_live64 = h3img_specs[0].erasure_vr.to(dtype=torch.float64)
                        gram_live_err = float(
                            torch.linalg.matrix_norm(
                                vr_live64 @ vr_live64.T - torch.eye(vr_live64.shape[0], dtype=torch.float64), ord="fro"
                            ).item()
                        )
                        if gram_live_err >= 1e-5:
                            errs.append(f"live j_lens_h3 transported erasure.vr lost orthonormality: gram_err={gram_live_err:.3e}")
                else:
                    if h3img_specs[0].erasure_vr is not None:
                        errs.append("cross-family h3_image auto-projection must skip fl2va erasure.vr when j_lens_h3 is absent")
                cv_nodes._j_lens.bundle_available = lambda *a, **kw: False  # type: ignore[assignment]
                h3img_fb = cv_nodes.attach_control_vector(
                    h3img_patcher, er_path, strength=1.5, mode="add_norm_matched_erasure"
                )
                if h3img_fb.model_options["transformer_options"][cv_nodes.WRAPPER_KEY][0].erasure_vr is not None:
                    errs.append("cross-family h3_image auto-projection must skip fl2va erasure.vr when j_lens_h3 is absent")
            finally:
                cv_nodes._is_minimax_h3_image = orig_is_h3img  # type: ignore[assignment]
                cv.detect_family = orig_det_fam  # type: ignore[assignment]
                cv_nodes._j_lens.bundle_available = orig_ba_er  # type: ignore[assignment]

            # orthogonalize_erasure_against_holds preserves orthonormality & removes held direction from Vr
            orth_res = cv.orthogonalize_erasure_against_holds(er_vr, er_diag, [hold_dir])
            if orth_res is None:
                errs.append("orthogonalize_erasure_against_holds unexpectedly returned None")
            else:
                vr_o, diag_o = orth_res
                orth_leak = float((vr_o.to(torch.float64) @ hold_u).abs().max().item())
                gram_o = vr_o.to(torch.float64) @ vr_o.to(torch.float64).T
                if orth_leak > 1e-4 or not torch.allclose(gram_o, torch.eye(vr_o.shape[0], dtype=torch.float64), atol=1e-4):
                    errs.append(f"orthogonalize_erasure_against_holds failed: leak={orth_leak}")

            # orthogonalize_erasure_against_holds(..., alpha=0.5) scales hold energy by (1 - 0.5)^2 = 0.25
            orth_half = cv.orthogonalize_erasure_against_holds(er_vr, er_diag, [hold_dir], alpha=0.5)
            if orth_half is None:
                errs.append("orthogonalize_erasure_against_holds(alpha=0.5) unexpectedly returned None")
            else:
                vr_h, diag_h = orth_half
                if float(diag_h.min().item()) < -1e-6 or float(diag_h.max().item()) > 1.0 + 1e-6:
                    errs.append(f"orthogonalize_erasure_against_holds(alpha=0.5) diag out of [0,1]: {diag_h}")
                p_orig = er_vr.to(torch.float64).T @ (er_diag.to(torch.float64).unsqueeze(-1) * er_vr.to(torch.float64))
                p_half = vr_h.to(torch.float64).T @ (diag_h.to(torch.float64).unsqueeze(-1) * vr_h.to(torch.float64))
                e_orig = float((hold_u @ p_orig @ hold_u).item())
                e_half = float((hold_u @ p_half @ hold_u).item())
                if abs(e_half - 0.25 * e_orig) > 1e-4 * max(1.0, e_orig):
                    errs.append(f"soft orthogonalize(alpha=0.5) energy {e_half:.6f} != 0.25 * {e_orig:.6f}")

            # _apply_erasure_holds scrubs BOTH erasure.mu_a and erasure.mu_d and attenuates Vr at hold_alpha=0.5 and 1.0
            from bench.control_vector import helpers as _cv_h_er
            orth_raw = torch.randn((cv.POST_REFINER_DIM,), generator=g_er, dtype=torch.float64)
            orth_u = orth_raw - torch.dot(orth_raw, hold_u) * hold_u
            orth_u = orth_u / torch.linalg.vector_norm(orth_u)
            with tempfile.TemporaryDirectory() as tmp_soft_er:
                hold_file_sf = Path(tmp_soft_er) / "unit_soft_hold__fl2va.safetensors"
                cv.save_vector(
                    hold_file_sf,
                    {"vector.post_refiner": hold_u.to(torch.float32)},
                    {**er_meta, "name": "unit_soft_hold", "family": "fl2va"},
                    overwrite=True,
                )
                er_vr_mix = torch.stack(
                    [((hold_u + orth_u) / math.sqrt(2.0)).to(torch.float32)],
                    dim=0,
                )
                er_diag_mix = torch.tensor([0.8], dtype=torch.float32)
                for test_alpha, expected_scale in ((0.5, 0.25), (1.0, 0.0)):
                    t_map = {
                        "erasure.mu_d": (2.0 * hold_u + 3.0 * orth_u).to(torch.float32),
                        "erasure.mu_a": (4.0 * hold_u + 1.0 * orth_u).to(torch.float32),
                        "erasure.vr": er_vr_mix.clone(),
                        "erasure.diag": er_diag_mix.clone(),
                    }
                    _cv_h_er._apply_erasure_holds(
                        t_map,
                        family="fl2va",
                        hold_specs=[str(hold_file_sf)],
                        hold_alpha=test_alpha,
                        extra_dir=Path(tmp_soft_er),
                    )
                    got_d_h = float(torch.dot(t_map["erasure.mu_d"].to(torch.float64), hold_u).item())
                    got_a_h = float(torch.dot(t_map["erasure.mu_a"].to(torch.float64), hold_u).item())
                    exp_d_h = 2.0 * (1.0 - test_alpha)
                    exp_a_h = 4.0 * (1.0 - test_alpha)
                    if abs(got_d_h - exp_d_h) > 1e-4 or abs(got_a_h - exp_a_h) > 1e-4:
                        errs.append(f"_apply_erasure_holds(alpha={test_alpha}) mu scrub failed: mu_d={got_d_h} (exp {exp_d_h}), mu_a={got_a_h} (exp {exp_a_h})")
                    vr_a = t_map["erasure.vr"].to(torch.float64)
                    diag_a = t_map["erasure.diag"].to(torch.float64)
                    e_before = float((hold_u @ (er_vr_mix.to(torch.float64).T @ (er_diag_mix.to(torch.float64).unsqueeze(-1) * er_vr_mix.to(torch.float64))) @ hold_u).item())
                    e_after = float((hold_u @ (vr_a.T @ (diag_a.unsqueeze(-1) * vr_a)) @ hold_u).item())
                    if abs(e_after - expected_scale * e_before) > 1e-4:
                        errs.append(f"_apply_erasure_holds(alpha={test_alpha}) Vr energy {e_after:.6f} != {expected_scale * e_before:.6f}")

            # MiniMaxH3Steer / attach_control_vector(..., mode="add_norm_matched_erasure", hold_words=...) scrubs full [M, D] shift (<= 1e-3 leak)
            orig_synth_fn = cv_nodes._j_lens.synthesize_from_words
            orig_det_hw = cv.detect_family
            cv.detect_family = lambda _m: "fl2va"  # type: ignore[assignment]
            cv_nodes._j_lens.synthesize_from_words = (  # type: ignore[assignment]
                lambda *a, **kw: {"vector.post_refiner": hold_dir, "readout": {"pos_summary": "hold", "neg_summary": ""}}
            )
            try:
                hw_attached = cv_nodes.attach_control_vector(
                    _MiniPatcher(),
                    er_path,
                    strength=1.5,
                    mode="add_norm_matched_erasure",
                    mask="non_vision",
                    hold_words="nuisance",
                    hold_alpha=1.0,
                )
                hw_specs = hw_attached.model_options["transformer_options"][cv_nodes.WRAPPER_KEY]
                hw_wrap = cv_nodes._make_control_vector_wrapper(hw_specs)
                ctx_hw_out = hw_wrap(
                    lambda x, ts, ctx, topts, **kw: ctx,
                    None,
                    torch.tensor([1000.0]),
                    ctx_er,
                    {"sample_sigmas": torch.tensor([1.0, 0.0]), "sigmas": torch.tensor([1.0])},
                    minimax_payload={"text_token_tags": tags_er},
                )
                hw_leak = float(((ctx_hw_out[0] - ctx_er[0]).to(torch.float64) @ hold_u).abs().max().item())
                if hw_leak > 1e-3:
                    errs.append(f"attach_control_vector add_norm_matched_erasure + hold_words leaked {hw_leak:.6f}")

                # Stacked Node 1 (erasure + hold_words, s=1.5 -> 101.25 RMS) + Node 2 (1D along hold_dir, s=1.0 -> 67.5 RMS):
                # Node 1's hold_words MUST NOT scrub Node 2's additive shift, while the Stage-1 smooth knee
                # scales the orthogonal 121.69 RMS combined shift uniformly to soft_cap_stacked_rms(121.69) (~98.5).
                node2_path = st_tmp / "vec" / "er_node2__fl2va__diff_span.safetensors"
                cv.save_vector(
                    node2_path,
                    {"vector.post_refiner": hold_dir.clone()},
                    {**er_meta, "name": "er_node2"},
                )
                stacked_m = cv_nodes.attach_control_vector(
                    hw_attached,
                    node2_path,
                    strength=1.0,
                    mode="add_norm_matched",
                    mask="non_vision",
                )
                st_specs = stacked_m.model_options["transformer_options"][cv_nodes.WRAPPER_KEY]
                st_wrap = cv_nodes._make_control_vector_wrapper(st_specs)
                ctx_st_out = st_wrap(
                    lambda x, ts, ctx, topts, **kw: ctx,
                    None,
                    torch.tensor([1000.0]),
                    ctx_er,
                    {"sample_sigmas": torch.tensor([1.0, 0.0]), "sigmas": torch.tensor([1.0])},
                    minimax_payload={"text_token_tags": tags_er},
                )
                raw_n1_rms = float(
                    torch.linalg.vector_norm((ctx_hw_out[0] - ctx_er[0]).to(torch.float64), dim=-1)
                    .pow(2)
                    .mean()
                    .sqrt()
                    .item()
                )
                raw_comb_rms = math.hypot(raw_n1_rms, cv.NORM_MATCHED_TARGET)
                expected_n2_proj = cv.NORM_MATCHED_TARGET * (
                    cv.soft_cap_stacked_rms(raw_comb_rms) / raw_comb_rms
                )
                node2_proj = ((ctx_st_out[0] - ctx_er[0]).to(torch.float64) @ hold_u)
                max_node2_err = float((node2_proj - expected_n2_proj).abs().max().item())
                if max_node2_err > 5e-2:
                    errs.append(
                        f"Node 1 erasure hold_words contaminated stacked Node 2 shift: max_err={max_node2_err:.4f} (expected {expected_n2_proj:.4f})"
                    )
                # Below-knee stack (s=0.8 + s=1.0 -> ~86.4 RMS < 95.5) keeps Node 2 at exact NORM_MATCHED_TARGET (67.5)
                hw_attached_low = cv_nodes.attach_control_vector(
                    _MiniPatcher(),
                    er_path,
                    strength=0.8,
                    mode="add_norm_matched_erasure",
                    mask="non_vision",
                    hold_words="nuisance",
                    hold_alpha=1.0,
                )
                stacked_low = cv_nodes.attach_control_vector(
                    hw_attached_low,
                    node2_path,
                    strength=1.0,
                    mode="add_norm_matched",
                    mask="non_vision",
                )
                ctx_st_low = cv_nodes._make_control_vector_wrapper(
                    stacked_low.model_options["transformer_options"][cv_nodes.WRAPPER_KEY]
                )(
                    lambda x, ts, ctx, topts, **kw: ctx,
                    None,
                    torch.tensor([1000.0]),
                    ctx_er,
                    {"sample_sigmas": torch.tensor([1.0, 0.0]), "sigmas": torch.tensor([1.0])},
                    minimax_payload={"text_token_tags": tags_er},
                )
                low_err = float((((ctx_st_low[0] - ctx_er[0]).to(torch.float64) @ hold_u) - cv.NORM_MATCHED_TARGET).abs().max().item())
                if low_err > 5e-2:
                    errs.append(f"Below-knee stacked Node 1 hold_words contaminated Node 2 shift: max_err={low_err:.4f}")

                # Zero-cancellation guard must still fire on MiniMaxH3Steer(mode='add_norm_matched_erasure', hold_words=...)
                cv_nodes._j_lens.synthesize_from_words = (  # type: ignore[assignment]
                    lambda *a, **kw: {"vector.post_refiner": er_v1d, "readout": {"pos_summary": "self", "neg_summary": ""}}
                )
                errs.extend(
                    _expect_refusal(
                        lambda: cv_nodes.MiniMaxH3Steer.execute(
                            model=_MiniPatcher(),
                            vector="none",
                            custom_vector=cv_nodes.H3VectorSpec(kind="file", vector_name=str(er_path)),
                            strength=1.0,
                            mode="add_norm_matched_erasure",
                            hold_words="cancel_all",
                            hold_alpha=1.0,
                        ),
                        "completely cancelled",
                        "MiniMaxH3Steer add_norm_matched_erasure zero-cancellation refusal",
                    )
                )
            finally:
                cv_nodes._j_lens.synthesize_from_words = orig_synth_fn  # type: ignore[assignment]
                cv.detect_family = orig_det_hw  # type: ignore[assignment]

            # _inspect_vectors_status detects missing_erasure on 1D-only files and clears once erasure.{vr,diag} exist
            st_er_dir = st_tmp / "status_erasure_check"
            (st_er_dir / "toml").mkdir(parents=True, exist_ok=True)
            (st_er_dir / "vec").mkdir(parents=True, exist_ok=True)
            (st_er_dir / "toml" / "demo_card.toml").write_text(
                (st_tmp / "toml" / "demo_card.toml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            ps_st_er = cv.load_pairs(st_er_dir / "toml" / "demo_card.toml")
            st_er_meta = {
                **er_meta,
                "name": "demo_card",
                "pairs": {**er_meta["pairs"], "path": "demo_card.toml", "sha256": ps_st_er.sha256},
                "quality_report": {**er_meta["quality_report"], "j_lens_readout": {}},
            }
            st_er_path = st_er_dir / "vec" / "demo_card__fl2va__diff_span.safetensors"
            cv.save_vector(st_er_path, {"vector.post_refiner": er_v1d.clone(), "vector.encoder": er_enc.clone()}, st_er_meta)
            stale_1d, _ = _build_cmd._inspect_vectors_status(st_er_dir / "toml", st_er_dir / "vec", {"fl2va"})
            if not stale_1d or "missing_erasure" not in stale_1d[0]:
                errs.append(f"_inspect_vectors_status did not flag missing_erasure on 1D-only vector: {stale_1d!r}")
            cv.save_vector(
                st_er_path,
                {
                    "vector.post_refiner": er_v1d.clone(),
                    "vector.encoder": er_enc.clone(),
                    "erasure.mu_d": er_mu.clone(),
                    "erasure.vr": er_vr.clone(),
                    "erasure.diag": er_diag.clone(),
                },
                st_er_meta,
                overwrite=True,
            )
            stale_er, _ = _build_cmd._inspect_vectors_status(st_er_dir / "toml", st_er_dir / "vec", {"fl2va"})
            if stale_er:
                errs.append(f"_inspect_vectors_status unexpectedly flagged vector with erasure as stale: {stale_er!r}")

            # j_lens.decode_recipe accepts mode="add_norm_matched_erasure"
            if cv_nodes._j_lens.bundle_available():
                rec_eval = cv_nodes._j_lens.decode_recipe(
                    [{"vector": str(er_path), "mode": "add_norm_matched_erasure", "strength": 1.0}],
                    family="fl2va",
                )
                if not rec_eval or "readout" not in rec_eval:
                    errs.append(f"j_lens.decode_recipe failed on mode='add_norm_matched_erasure': {list(rec_eval.keys()) if isinstance(rec_eval, dict) else rec_eval}")

            # compose_erasure_payload K=1 exactness, K=2 union, hold orthogonality, & sculpt/save_composed preservation
            c1 = cv.compose_erasure_payload([(er_v1d, 1.0, "add_norm_matched_erasure", er_mu, er_vr, er_diag)])
            if c1 is None:
                errs.append("compose_erasure_payload returned None for K=1")
            else:
                c1_mu, c1_vr, c1_diag = c1
                proj1_orig = er_vr.to(torch.float64).T @ torch.diag(er_diag.to(torch.float64)) @ er_vr.to(torch.float64)
                proj1_comp = c1_vr.to(torch.float64).T @ torch.diag(c1_diag.to(torch.float64)) @ c1_vr.to(torch.float64)
                max_p_err = float((proj1_orig - proj1_comp).abs().max().item())
                if max_p_err > 1e-4:
                    errs.append(f"compose_erasure_payload K=1 quadratic form mismatch: {max_p_err:.6g}")

            er2_mu = torch.randn(cv.POST_REFINER_DIM, generator=g_er, dtype=torch.float32)
            er2_q, _ = torch.linalg.qr(torch.randn((cv.POST_REFINER_DIM, 4), generator=g_er, dtype=torch.float64), mode="reduced")
            er2_vr = er2_q.T.to(dtype=torch.float32).contiguous()
            er2_diag = torch.tensor([0.95, 0.75, 0.50, 0.25], dtype=torch.float32)
            hold_comp = hold_b[0]
            c2 = cv.compose_erasure_payload(
                [
                    (er_v1d, 1.0, "add_norm_matched_erasure", er_mu, er_vr, er_diag),
                    (er2_mu, 0.8, "add_norm_matched_erasure", er2_mu, er2_vr, er2_diag),
                ],
                holds=[(hold_comp, 1.0)],
            )
            if c2 is None:
                errs.append("compose_erasure_payload returned None for K=2 + hold")
            else:
                c2_mu, c2_vr, c2_diag = c2
                if cv.COMPOSED_ERASURE_MAX_RANK != 16:
                    errs.append(f"expected COMPOSED_ERASURE_MAX_RANK == 16, got {cv.COMPOSED_ERASURE_MAX_RANK}")
                if float(c2_diag.min().item()) < 0.0 or float(c2_diag.max().item()) > 1.0:
                    errs.append(f"compose_erasure_payload diag out of [0,1]: {c2_diag.tolist()}")
                gram_err = float((c2_vr.to(torch.float64) @ c2_vr.to(torch.float64).T - torch.eye(c2_vr.shape[0], dtype=torch.float64)).abs().max().item())
                if gram_err > 1e-4:
                    errs.append(f"compose_erasure_payload vr not orthonormal: gram_err={gram_err:.6g}")
                c2_hold_leak = max(
                    float((c2_mu.to(torch.float64) @ hold_comp.to(torch.float64)).abs().item()),
                    float((c2_vr.to(torch.float64) @ hold_comp.to(torch.float64)).abs().max().item()),
                )
                if c2_hold_leak > 1e-4:
                    errs.append(f"compose_erasure_payload leaked hold: {c2_hold_leak:.6g}")

            # K=2 distinct rank-8 bases preserve full rank-16 union (1.000 trace retention)
            er_a_q, _ = torch.linalg.qr(torch.randn((cv.POST_REFINER_DIM, 8), generator=g_er, dtype=torch.float64), mode="reduced")
            er_b_q, _ = torch.linalg.qr(torch.randn((cv.POST_REFINER_DIM, 8), generator=g_er, dtype=torch.float64), mode="reduced")
            er_a_vr = er_a_q.T.to(dtype=torch.float32).contiguous()
            er_b_vr = er_b_q.T.to(dtype=torch.float32).contiguous()
            er_a_d = torch.linspace(0.95, 0.55, 8, dtype=torch.float32)
            er_b_d = torch.linspace(0.90, 0.45, 8, dtype=torch.float32)
            c16 = cv.compose_erasure_payload(
                [
                    (er_v1d, 1.0, "add_norm_matched_erasure", er_mu, er_a_vr, er_a_d),
                    (er2_mu, 1.0, "add_norm_matched_erasure", er2_mu, er_b_vr, er_b_d),
                ],
                peer_ros=False,
            )
            if c16 is None:
                errs.append("compose_erasure_payload returned None for K=2 rank-8 union")
            else:
                _c16_mu, c16_vr, c16_diag = c16
                if int(c16_vr.shape[0]) != 16:
                    errs.append(f"expected rank-16 union from two rank-8 bases, got rank {int(c16_vr.shape[0])}")
                p_union_ref = (
                    (er_a_vr.to(torch.float64).T * er_a_d.to(torch.float64).unsqueeze(0)) @ er_a_vr.to(torch.float64)
                    + (er_b_vr.to(torch.float64).T * er_b_d.to(torch.float64).unsqueeze(0)) @ er_b_vr.to(torch.float64)
                )
                p_union_got = (
                    (c16_vr.to(torch.float64).T * c16_diag.to(torch.float64).unsqueeze(0)) @ c16_vr.to(torch.float64)
                )
                union_err = float((p_union_ref - p_union_got).abs().max().item())
                if union_err > 1e-4:
                    errs.append(f"compose_erasure_payload rank-16 union operator mismatch: {union_err:.6g}")

            # 7-tuple mu_a preservation when return_mu_a=True (default stays 3-tuple)
            mu_a1 = torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32) * 2.0
            mu_a2 = torch.ones((cv.POST_REFINER_DIM,), dtype=torch.float32) * 5.0
            c_ma = cv.compose_erasure_payload(
                [
                    (er_v1d, 1.0, "add_norm_matched_erasure", er_mu, er_a_vr, er_a_d, mu_a1),
                    (er2_mu, 2.0, "add_norm_matched_erasure", er2_mu, er_b_vr, er_b_d, mu_a2),
                ],
                return_mu_a=True,
            )
            if c_ma is None or len(c_ma) != 4 or c_ma[3] is None or float((c_ma[3] - 4.0).abs().max().item()) > 1e-5:
                errs.append(f"compose_erasure_payload(return_mu_a=True) weighted mu_a mismatch: {None if c_ma is None else (len(c_ma), c_ma[3])}")

            # Stacked runtime clamped-union invariants: 0.5+0.5 split continuity & opposing boost -e
            out_sp1 = cv.apply_post_refiner(ctx_er, tags_er, [(er_v1d, 1.0, "add_norm_matched_erasure")], erasure_specs=[(er_vr, er_diag, er_mu)])
            out_sp2 = cv.apply_post_refiner(
                ctx_er,
                tags_er,
                [(er_v1d, 0.5, "add_norm_matched_erasure"), (er_v1d, 0.5, "add_norm_matched_erasure")],
                erasure_specs=[(er_vr, er_diag, er_mu), (er_vr, er_diag, er_mu)],
                warn_if_stacked_norm=False,
            )
            if float((out_sp1 - out_sp2).abs().max().item()) > 1e-4:
                errs.append("apply_post_refiner 0.5+0.5 split continuity failed")
            sh_opp = cv._stacked_erasure_block_shift64(
                ctx_er[0, 2:].double(),
                [(er_v1d, 1.0, (er_vr, er_diag, er_mu)), (-er_v1d, 1.0, (er_vr, er_diag, -er_mu))],
            )
            opp_rms_v = cv._rms_row_norm64(sh_opp)
            if opp_rms_v <= 1e-4 or opp_rms_v > cv.NORM_MATCHED_TARGET + 1e-4:
                errs.append(f"opposing-boost runtime clamped union unexpected RMS={opp_rms_v}")

            # sculpt preserves erasure.{mu_d,vr,diag} on disk (both j_lens & fallback paths)
            from bench.control_vector import sculpt as _sculpt_mod
            er2_path = Path(ep_tmp) / "er2_src__fl2va__diff_span.safetensors"
            cv.save_vector(
                er2_path,
                {"vector.post_refiner": er2_mu, "vector.encoder": er_enc.clone(), "erasure.mu_d": er2_mu.clone(), "erasure.vr": er2_vr, "erasure.diag": er2_diag},
                {**er_meta, "name": "er2_src"},
            )
            sculpt_dir = st_tmp / "sculpt_er_out"
            sc_res = _sculpt_mod._compose_and_save_sculpted_vector(
                [
                    {"vector": str(er_path), "mode": "add_norm_matched_erasure", "strength": 1.0},
                    {"vector": str(er2_path), "mode": "add_norm_matched_erasure", "strength": 0.7},
                ],
                name="sculpted_er_pair",
                family="fl2va",
                out_dir=sculpt_dir,
            )
            sc_tensors, _ = cv.load_vector(sc_res["path"])
            if "erasure.mu_d" not in sc_tensors or "erasure.vr" not in sc_tensors or "erasure.diag" not in sc_tensors:
                errs.append(f"sculpt did not preserve composed erasure.* keys: {sorted(sc_tensors.keys())}")
            if "preserved" not in str(sc_res.get("erasure_note", "")):
                errs.append(f"sculpt unexpected erasure_note: {sc_res.get('erasure_note')!r}")

            # Cross-family `sculpt(..., family='h3_image')` transports `fl2va` step `post_refiner` + `erasure.vr`
            # into `h3_image` space via `J_ref_h3_image @ J_wiener` + QR (never stamping raw `fl2va` `erasure.vr`),
            # and strips foreign `erasure.vr` cleanly when `j_lens` bundle is unavailable.
            if cv_nodes._j_lens.bundle_available():
                sc_img_res = _sculpt_mod._compose_and_save_sculpted_vector(
                    [{"vector": str(er_path), "mode": "add_norm_matched_erasure", "strength": 1.0}],
                    name="sculpted_xf_h3img",
                    family="h3_image",
                    out_dir=sculpt_dir,
                )
                sc_img_t, sc_img_m = cv.load_vector(sc_img_res["path"])
                if sc_img_m.get("family") != "h3_image":
                    errs.append(f"sculpt(family='h3_image') saved wrong family: {sc_img_m.get('family')!r}")
                if "erasure.vr" not in sc_img_t or "erasure.mu_d" not in sc_img_t:
                    errs.append(f"sculpt(family='h3_image') dropped transported erasure.* despite live j_lens: {sorted(sc_img_t.keys())}")
                else:
                    vr_sc64 = sc_img_t["erasure.vr"].to(dtype=torch.float64)
                    g_sc_err = float(
                        torch.linalg.matrix_norm(
                            vr_sc64 @ vr_sc64.T - torch.eye(vr_sc64.shape[0], dtype=torch.float64), ord="fro"
                        ).item()
                    )
                    if g_sc_err >= 1e-4:
                        errs.append(f"sculpt(family='h3_image') erasure.vr not orthonormal: {g_sc_err:.3e}")
                    if torch.allclose(sc_img_t["erasure.vr"], er_vr, atol=1e-3):
                        errs.append("sculpt(family='h3_image') saved raw untransported fl2va erasure.vr instead of QR-transported basis")
                    if torch.allclose(
                        torch.nn.functional.normalize(sc_img_t["vector.post_refiner"], dim=0),
                        torch.nn.functional.normalize(er_v1d, dim=0),
                        atol=1e-3,
                    ):
                        errs.append("sculpt(family='h3_image') saved raw untransported fl2va vector.post_refiner")
            orig_ba_sc = _sculpt_mod.j_lens.bundle_available
            _sculpt_mod.j_lens.bundle_available = lambda *a, **kw: False  # type: ignore[assignment]
            try:
                sc_fb_res = _sculpt_mod._compose_and_save_sculpted_vector(
                    [{"vector": str(er_path), "mode": "add_norm_matched_erasure", "strength": 1.0}],
                    name="sculpted_xf_h3img_nobundle",
                    family="h3_image",
                    out_dir=sculpt_dir,
                )
                sc_fb_t, _ = cv.load_vector(sc_fb_res["path"])
                if "erasure.vr" in sc_fb_t:
                    errs.append("sculpt(family='h3_image') fallback without j_lens leaked foreign fl2va erasure.vr")
            finally:
                _sculpt_mod.j_lens.bundle_available = orig_ba_sc  # type: ignore[assignment]

            # `bench/control_vectors.py talisman --dry-run` (0 GB VRAM CPU self-test + target resolution)
            from bench.control_vector import cli as _cv_cli_mod
            tal_json_vec = st_tmp / "talisman_dry_vec.json"
            rc_tal_vec = _cv_cli_mod.main(
                ["talisman", str(er_path), "--dry-run", "--size", "512", "--json-out", str(tal_json_vec)]
            )
            if rc_tal_vec != 0 or not tal_json_vec.is_file():
                errs.append(f"talisman --dry-run on vector file failed: rc={rc_tal_vec}")
            else:
                import json as _tal_j
                tal_rep = _tal_j.loads(tal_json_vec.read_text(encoding="utf-8"))
                if not tal_rep.get("cpu_self_test", {}).get("fourier_grad_ok") or not tal_rep.get("targets"):
                    errs.append(f"talisman --dry-run unexpected report: {tal_rep!r}")
            if cv_nodes._j_lens.bundle_available():
                tal_json_w = st_tmp / "talisman_dry_words.json"
                rc_tal_w = _cv_cli_mod.main(
                    [
                        "talisman",
                        "--words",
                        "noir, monochrome",
                        "--against-words",
                        "@replace_digital",
                        "--dry-run",
                        "--json-out",
                        str(tal_json_w),
                    ]
                )
                if rc_tal_w != 0 or not tal_json_w.is_file():
                    errs.append(f"talisman --dry-run --words failed: rc={rc_tal_w}")
            rc_tal_bad = _cv_cli_mod.main(["talisman", str(er_path), "--dry-run", "--size", "100"])
            if rc_tal_bad != 2:
                errs.append(f"talisman non-32-grid --size=100 expected exit code 2, got {rc_tal_bad}")

            # STACK_SHIFT_WARN_NORM warning fires on stacked add_norm_matched_erasure
            import logging
            warn_recs: list[str] = []
            class _CapWarn(logging.Handler):
                def emit(self, record):
                    warn_recs.append(record.getMessage())
            _cap_h = _CapWarn(level=logging.WARNING)
            cv_logger = cv._logger
            cv_logger.addHandler(_cap_h)
            try:
                cv.apply_post_refiner(
                    ctx_er,
                    tags_er,
                    [(er_v1d, 1.0, "add_norm_matched_erasure"), (er_v1d, 1.0, "add_norm_matched_erasure")],
                    erasure_specs=[(er_vr, er_diag, er_mu), (er_vr, er_diag, er_mu)],
                    warn_if_stacked_norm=True,
                )
            finally:
                cv_logger.removeHandler(_cap_h)
            if not any("stacked 2 additive vectors" in m for m in warn_recs):
                errs.append(f"apply_post_refiner did not emit STACK_SHIFT_WARN_NORM warning for stacked add_norm_matched_erasure: {warn_recs!r}")

            # Stage 1 regressions: per-slider ROS, vision mu_a clamped union, & resolved-mask non-consecutive grouping
            g_s1 = torch.Generator(device="cpu").manual_seed(717)
            q_s1, _ = torch.linalg.qr(torch.randn((cv.POST_REFINER_DIM, 5), generator=g_s1, dtype=torch.float64), mode="reduced")
            u_a, u_b, u_c, u_d, u_e = [q_s1[:, k].float() for k in range(5)]
            vr_1 = torch.stack([u_a, u_b, u_c], dim=0)
            vr_2 = torch.stack([u_a, u_d], dim=0)
            d_1 = torch.tensor([0.92, 0.88, 0.80], dtype=torch.float32)
            d_2 = torch.tensor([0.90, 0.85], dtype=torch.float32)
            # Slider 2's V_r contains u_a (peer target), Slider 1's V_r contains u_a (self) + u_b (peer target):
            # Per-slider ROS projects u_b out of vr_1 and u_a out of vr_2, leaving a clean residual in vr_1 along u_a while clearing u_c + u_d.
            rows_probe = torch.stack([u_a * 12.0 + u_c * 15.0 + u_d * 10.0, -u_a * 12.0 - u_c * 15.0 - u_d * 10.0], dim=0).double()
            sh_ros = cv._stacked_erasure_block_shift64(
                rows_probe,
                [(u_a, 1.0, (vr_1, d_1, u_a)), (u_b, 1.0, (vr_2, d_2, u_b))],
                peer_ros=True,
            )
            sh_no_ros = cv._stacked_erasure_block_shift64(
                rows_probe,
                [(u_a, 1.0, (vr_1, d_1, u_a)), (u_b, 1.0, (vr_2, d_2, u_b))],
                peer_ros=False,
            )
            if float((sh_ros - sh_no_ros).abs().max().item()) <= 1e-4:
                errs.append("per-slider ROS produced identical shift to peer_ros=False despite overlapping peer targets")

            # Vision mu_a clamped union preserves M=1 & M=4 split identity
            vis_mu_a = (u_e * 2.5).contiguous()
            vis_tags = torch.zeros((1, 1), dtype=torch.long)
            vis_ctx = (vis_mu_a + 4.0 * u_c).view(1, 1, cv.POST_REFINER_DIM)
            out_vis_1 = cv.apply_post_refiner(
                vis_ctx, vis_tags, [(u_a, 1.0, "add_norm_matched_erasure")], mask_vision=False,
                erasure_specs=[(vr_1, d_1, u_a, (), vis_mu_a)],
            )
            out_vis_2 = cv.apply_post_refiner(
                vis_ctx, vis_tags, [(u_a, 0.5, "add_norm_matched_erasure"), (u_a, 0.5, "add_norm_matched_erasure")], mask_vision=False,
                erasure_specs=[(vr_1, d_1, u_a, (), vis_mu_a), (vr_1, d_1, u_a, (), vis_mu_a)],
                warn_if_stacked_norm=False,
            )
            if float((out_vis_1 - out_vis_2).abs().max().item()) > 1e-4:
                errs.append("apply_post_refiner vision mu_a 0.5+0.5 split failed")

            # Resolved-mask non-consecutive grouping & 3-field alias merging
            porter_txt_g = (REPO / "prompt_bank" / "t2va_night_porter.txt").read_text(encoding="utf-8").strip()
            p_spans_g = h3_spans.span_masks_from_prompt(porter_txt_g, 241)
            p_tags_g = torch.ones((1, 241), dtype=torch.long)
            ctx_grp_in = torch.randn((1, 241, cv.POST_REFINER_DIM), generator=g_s1, dtype=torch.float32)
            sp_sc1 = cv_nodes._AppliedVectorSpec(
                vector_name="g1", vector=u_a, strength=1.1, mode="add_norm_matched_erasure", mask="scene_only",
                start_percent=0.0, end_percent=1.0, metadata={"family": "fl2va", "measured_under": {"prefix": "none"}},
                advisories=(), erasure_vr=vr_1, erasure_diag=d_1, erasure_mu_d=u_a,
            )
            sp_sc2 = dataclasses.replace(sp_sc1, vector_name="g2", vector=u_b, erasure_vr=vr_2, erasure_diag=d_2, erasure_mu_d=u_b)
            sp_snd = dataclasses.replace(sp_sc1, vector_name="gsnd", vector=u_e, mask="soundscape_only", erasure_vr=None, erasure_diag=None, erasure_mu_d=None)
            w_adj = cv_nodes._make_control_vector_wrapper((sp_sc1, sp_sc2, sp_snd))
            w_inter = cv_nodes._make_control_vector_wrapper((sp_sc1, sp_snd, sp_sc2))
            ctx_adj = w_adj(lambda x, ts, ctx, topts, **kw: ctx, None, torch.tensor([0.9]), ctx_grp_in, {}, minimax_payload={"text_token_tags": p_tags_g, "h3_span_masks": p_spans_g})
            ctx_inter = w_inter(lambda x, ts, ctx, topts, **kw: ctx, None, torch.tensor([0.9]), ctx_grp_in, {}, minimax_payload={"text_token_tags": p_tags_g, "h3_span_masks": p_spans_g})
            if float((ctx_adj - ctx_inter).abs().max().item()) > 1e-6:
                errs.append(f"non-consecutive grouping scene->sound->scene != scene->scene->sound: diff={float((ctx_adj - ctx_inter).abs().max().item()):.6g}")
            sp_look3 = dataclasses.replace(sp_sc1, mask="look_only")
            sp_desc3 = dataclasses.replace(sp_sc2, mask="description_only")
            w_alias = cv_nodes._make_control_vector_wrapper((sp_look3, sp_snd, sp_desc3))
            ctx_alias = w_alias(lambda x, ts, ctx, topts, **kw: ctx, None, torch.tensor([0.9]), ctx_grp_in, {}, minimax_payload={"text_token_tags": p_tags_g, "h3_span_masks": p_spans_g})
            if float((ctx_adj - ctx_alias).abs().max().item()) > 1e-6:
                errs.append(f"3-field look_only/description_only alias grouping did not match scene_only+scene_only: diff={float((ctx_adj - ctx_alias).abs().max().item()):.6g}")

            # 6-section ref2va look_only & description_only stay disjoint; project_out barrier prevents invalid reorder
            woman_txt_g = (REPO / "prompt_bank" / "ref2va_woman_blonde_street.txt").read_text(encoding="utf-8").strip()
            w_spans_g = h3_spans.span_masks_from_prompt(woman_txt_g, 720)
            if bool((h3_spans.inference_mask(w_spans_g, "look_only") & h3_spans.inference_mask(w_spans_g, "description_only")).any().item()):
                errs.append("6-section ref2va look_only and description_only overlapped unexpectedly")
            sp_proj = dataclasses.replace(sp_sc1, vector_name="gproj", vector=u_c, mode="project_out", strength=0.8, erasure_vr=None, erasure_diag=None, erasure_mu_d=None)
            w_bar = cv_nodes._make_control_vector_wrapper((sp_sc1, sp_proj, sp_sc2))
            w_nobar = cv_nodes._make_control_vector_wrapper((sp_sc1, sp_sc2, sp_proj))
            ctx_bar = w_bar(lambda x, ts, ctx, topts, **kw: ctx, None, torch.tensor([0.9]), ctx_grp_in, {}, minimax_payload={"text_token_tags": p_tags_g, "h3_span_masks": p_spans_g})
            ctx_nobar = w_nobar(lambda x, ts, ctx, topts, **kw: ctx, None, torch.tensor([0.9]), ctx_grp_in, {}, minimax_payload={"text_token_tags": p_tags_g, "h3_span_masks": p_spans_g})
            if float((ctx_bar - ctx_nobar).abs().max().item()) <= 1e-4:
                errs.append("project_out barrier incorrectly merged flanking additive specs")

            # Distinct K=3 erasure stack smoothly caps net shift RMS <= 98.5 by default, while max_stacked_rms=None uncapped
            sp_sc3 = dataclasses.replace(sp_sc1, vector_name="g3", vector=u_d, erasure_vr=u_e.unsqueeze(0), erasure_diag=d_1[:1], erasure_mu_d=u_d)
            rows3_mask = h3_spans.inference_mask(p_spans_g, "scene_only").unsqueeze(0)
            ctx3_smooth = cv.apply_post_refiner(
                ctx_grp_in,
                p_tags_g,
                [
                    (u_a, 1.0, "add_norm_matched_erasure"),
                    (u_b, 1.0, "add_norm_matched_erasure"),
                    (u_d, 1.0, "add_norm_matched_erasure"),
                ],
                mask=rows3_mask,
                erasure_specs=[(vr_1, d_1, u_a), (vr_2, d_2, u_b), (u_e.unsqueeze(0), d_1[:1], u_d)],
                warn_if_stacked_norm=False,
            )
            ctx3_uncap = cv.apply_post_refiner(
                ctx_grp_in,
                p_tags_g,
                [
                    (u_a, 1.0, "add_norm_matched_erasure"),
                    (u_b, 1.0, "add_norm_matched_erasure"),
                    (u_d, 1.0, "add_norm_matched_erasure"),
                ],
                mask=rows3_mask,
                erasure_specs=[(vr_1, d_1, u_a), (vr_2, d_2, u_b), (u_e.unsqueeze(0), d_1[:1], u_d)],
                warn_if_stacked_norm=False,
                max_stacked_rms=None,
            )
            rms3_smooth = cv._rms_row_norm64((ctx3_smooth - ctx_grp_in)[0, rows3_mask[0]].double())
            rms3_uncap = cv._rms_row_norm64((ctx3_uncap - ctx_grp_in)[0, rows3_mask[0]].double())
            if not (cv.STACK_SMOOTH_KNEE_NORM < rms3_smooth <= cv.STACK_SMOOTH_CEIL_NORM + 1e-2):
                errs.append(f"apply_post_refiner default smooth K=3 RMS={rms3_smooth:.4f} outside (95.5, 98.5]")
            if rms3_uncap <= cv.NORM_MATCHED_TARGET * 1.65:
                errs.append(f"apply_post_refiner max_stacked_rms=None expected > 111.4, got {rms3_uncap:.4f}")
            _ = sp_sc3

        # Build a synthetic saved vector with legacy encoder + null refiner_transmission to test advisories
        legacy_vec_path = st_tmp / "vec" / "demo_card__fl2va__diff_span__lora_deadbeef.safetensors"
        ps_demo = cv.load_pairs(st_tmp / "toml" / "demo_card.toml")
        legacy_meta = {
            "format": cv.FORMAT_VERSION,
            "name": "demo_card",
            "quality": "demo",
            "family": "fl2va",
            "recipe": {
                "checkpoint": {"file": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "sha256": "0" * 64},
                "encoder": {"file": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "sha256": "0" * 64},
                "loras": [],
            },
            "measured_under": {"mode": "t2va", "frame": "scene", "prefix": "s", "pooling": "diff_span"},
            "points": {"post_refiner": {"unit": "mean_pair_difference", "raw_norm": 1.0, "median_row_norm": 164.0}},
            "pairs": {
                "path": "demo_card.toml",
                "sha256": ps_demo.sha256,
                "n_pairs": 1,
                "n_holds": 0,
                "a_side": "a",
                "b_side": "b",
                "differing_sections": ["integrated_multimodal_description"],
                "pair_spans": [],
            },
            "quality_report": {"mean_pairwise_cosine": None, "split_half_cosine": None, "per_pair_cosine": [], "j_lens_readout": {}},
            "provenance": {"core_revision": "test", "pack_commit": "test", "created_utc": "2026-11-19T00:00:00Z", "made_by": "test"},
        }
        cv.save_vector(
            legacy_vec_path,
            {"vector.post_refiner": torch.ones(cv.POST_REFINER_DIM, dtype=torch.float32), "vector.encoder": torch.ones(5120, dtype=torch.float32)},
            legacy_meta,
        )
        legacy_n, null_rt_n = _build_cmd._inspect_vector_advisories(st_tmp / "toml", st_tmp / "vec", {"fl2va"})
        if (legacy_n, null_rt_n) != (1, 1):
            errs.append(f"_inspect_vector_advisories returned {(legacy_n, null_rt_n)}, expected (1, 1)")

        # Vector built with current default encoder + readiness.refiner_transmission clears both advisories
        fresh_meta = {
            **legacy_meta,
            "recipe": {
                **legacy_meta["recipe"],
                "encoder": {"file": Path(str(_build_cmd.h3_config.MODELS["clip"])).name, "sha256": "0" * 64},
            },
            "quality_report": {
                **legacy_meta["quality_report"],
                "j_lens_readout": {"readiness": {"refiner_transmission": 0.85}},
            },
        }
        cv.save_vector(
            legacy_vec_path,
            {"vector.post_refiner": torch.ones(cv.POST_REFINER_DIM, dtype=torch.float32), "vector.encoder": torch.ones(5120, dtype=torch.float32)},
            fresh_meta,
            overwrite=True,
        )
        fresh_enc_n, fresh_rt_n = _build_cmd._inspect_vector_advisories(st_tmp / "toml", st_tmp / "vec", {"fl2va"})
        if (fresh_enc_n, fresh_rt_n) != (0, 0):
            errs.append(f"_inspect_vector_advisories returned {(fresh_enc_n, fresh_rt_n)}, expected (0, 0)")

        # Recursive subfolder organization: _vector_stem_options, resolve_vector_file_path,
        # _inspect_vectors_status, _inspect_vector_advisories, and UI listing all support subdirs
        # while keeping bare stem names working and flat root priority intact.
        sub_root = Path(ep_tmp) / "sub_lib"
        (sub_root / "group_a").mkdir(parents=True, exist_ok=True)
        (sub_root / "group_b").mkdir(parents=True, exist_ok=True)
        (sub_root / "j_lens").mkdir(parents=True, exist_ok=True)
        cv.save_vector(
            sub_root / "group_a" / "sub_pair__fl2va__diff_span.safetensors",
            {"vector.post_refiner": v_both, "vector.encoder": torch.ones(5120, dtype=torch.float32)},
            {**ep_meta, "name": "sub_pair", "family": "fl2va"},
        )
        cv.save_vector(
            sub_root / "group_a" / "sub_pair__ref2va__diff_span.safetensors",
            {"vector.post_refiner": v_both, "vector.encoder": torch.ones(5120, dtype=torch.float32)},
            {**ep_meta, "name": "sub_pair", "family": "ref2va"},
        )
        cv.save_vector(
            sub_root / "group_b" / "custom_untagged.safetensors",
            {"vector.post_refiner": -v_both},
            {**ep_meta, "name": "custom_untagged", "family": "fl2va"},
        )
        cv.save_vector(
            sub_root / "j_lens" / "j_lens_h3.safetensors",
            {"vector.post_refiner": -v_both},
            {**ep_meta, "name": "j_lens_h3", "family": "fl2va"},
        )
        orig_cv_paths_sub = cv_nodes.folder_paths.folder_names_and_paths.get(
            cv_nodes.CONTROL_VECTORS_FOLDER
        )
        try:
            cv_nodes.folder_paths.filename_list_cache.pop(cv_nodes.CONTROL_VECTORS_FOLDER, None)
            cv_nodes.folder_paths.cache_helper.clear()
            cv_nodes.folder_paths.folder_names_and_paths[cv_nodes.CONTROL_VECTORS_FOLDER] = (
                [str(sub_root)],
                {".safetensors"},
            )
            sub_opts = cv_nodes._vector_stem_options(include_none=True)
            if sub_opts != ["none", "group_b/custom_untagged.safetensors", "sub_pair"]:
                errs.append(f"subfolder _vector_stem_options mismatch: {sub_opts!r}")
            r_bare = cv_nodes.resolve_vector_file_path("sub_pair", preferred_family="ref2va", log_swap=False)
            r_rel = cv_nodes.resolve_vector_file_path("group_a/sub_pair", preferred_family="fl2va", log_swap=False)
            if r_bare.name != "sub_pair__ref2va__diff_span.safetensors" or r_rel.name != "sub_pair__fl2va__diff_span.safetensors":
                errs.append(f"subfolder resolve mismatch: bare={r_bare}, rel={r_rel}")
            # Root override wins over subfolder when a bare stem exists at root too
            cv.save_vector(
                sub_root / "sub_pair__fl2va__diff_span.safetensors",
                {"vector.post_refiner": v_both},
                {**ep_meta, "name": "sub_pair", "family": "fl2va"},
            )
            r_prio = cv_nodes.resolve_vector_file_path("sub_pair", preferred_family="fl2va", log_swap=False)
            if r_prio.parent.resolve() != sub_root.resolve():
                errs.append(f"expected root vector priority over subfolder, got {r_prio}")
            sub_toml_dir = Path(ep_tmp) / "sub_tomls"
            sub_toml_dir.mkdir(parents=True, exist_ok=True)
            (sub_toml_dir / "sub_pair.toml").write_text(
                (st_tmp / "toml" / "demo_card.toml").read_text(encoding="utf-8").replace("demo_card", "sub_pair"),
                encoding="utf-8",
            )
            sub_stale, _ = _build_cmd._inspect_vectors_status(sub_toml_dir, sub_root, {"fl2va", "ref2va"})
            if not sub_stale or "(missing)" in sub_stale[0] or "sha256_mismatch" not in sub_stale[0]:
                errs.append(f"expected subfolder status sha256_mismatch (not (missing)), got {sub_stale!r}")
        finally:
            if orig_cv_paths_sub is not None:
                cv_nodes.folder_paths.folder_names_and_paths[cv_nodes.CONTROL_VECTORS_FOLDER] = orig_cv_paths_sub
            cv_nodes.folder_paths.filename_list_cache.pop(cv_nodes.CONTROL_VECTORS_FOLDER, None)
            cv_nodes.folder_paths.cache_helper.clear()

        # Pass 3: aimed per-token steering (`token_focus` in (0, 1])
        D_pr = cv.POST_REFINER_DIM
        v_aim = torch.zeros(D_pr, dtype=torch.float32)
        v_aim[0] = 1.0
        ctx_aim = torch.zeros((1, 10, D_pr), dtype=torch.float32)
        # Vision rows 0..1 carry huge component along v_aim -> must stay bitwise untouched
        ctx_aim[0, 0, 0] = 50.0
        ctx_aim[0, 1, 0] = -50.0
        # Text rows 2..9 (8 rows): rows 3 (+0.9) and 6 (-0.8) lie on the A<->B axis, others orthogonal on dim 1
        for r_i in range(2, 10):
            ctx_aim[0, r_i, 1] = 1.0
        ctx_aim[0, 3, 0] = 5.0   # strong Pole-B cosine
        ctx_aim[0, 6, 0] = -4.0  # strong Pole-A cosine
        tags_aim = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

        # token_focus=1.0 matches default bitwise
        out_full_def = cv.apply_post_refiner(ctx_aim, tags_aim, [(v_aim, 2.0, "add")])
        out_full_1 = cv.apply_post_refiner(ctx_aim, tags_aim, [(v_aim, 2.0, "add")], token_focus=1.0)
        if not torch.equal(out_full_def, out_full_1):
            errs.append("apply_post_refiner token_focus=1.0 differed from default")

        # token_focus=0.25 over 8 text rows -> ceil(8 * 0.25) = 2 rows (rows 3 and 6 only!)
        out_foc = cv.apply_post_refiner(ctx_aim, tags_aim, [(v_aim, 2.0, "add")], token_focus=0.25)
        diff_rows = (out_foc[0] - ctx_aim[0]).abs().max(dim=-1).values > 0.0
        got_idx = diff_rows.nonzero(as_tuple=False).flatten().tolist()
        if got_idx != [3, 6]:
            errs.append(f"token_focus=0.25 steered rows {got_idx}, expected [3, 6] (both +cos and -cos axis rows)")
        if not torch.equal(out_foc[0, 0:2], ctx_aim[0, 0:2]):
            errs.append("token_focus=0.25 modified vision rows")
        for r_unch in (2, 4, 5, 7, 8, 9):
            if not torch.equal(out_foc[0, r_unch], ctx_aim[0, r_unch]):
                errs.append(f"token_focus=0.25 modified non-focused row {r_unch}")
        if abs(float((out_foc[0, 3, 0] - ctx_aim[0, 3, 0]).item()) - 2.0) > 1e-5:
            errs.append("token_focus=0.25 did not apply full shift to selected row 3")

        # Refusals on invalid token_focus
        errs += _expect_refusal(
            lambda: cv.apply_post_refiner(ctx_aim, tags_aim, [(v_aim, 1.0, "add")], token_focus=0.0),
            "token_focus",
            "apply_post_refiner refusal on token_focus=0.0",
        )
        errs += _expect_refusal(
            lambda: cv.apply_post_refiner(ctx_aim, tags_aim, [(v_aim, 1.0, "add")], token_focus=1.5),
            "token_focus",
            "apply_post_refiner refusal on token_focus=1.5",
        )
        steer_schema = cv_nodes.MiniMaxH3Steer.define_schema()
        tail_ids = tuple(i.id for i in steer_schema.inputs[-5:])
        if tail_ids != ("block_band", "split_backend", "target_phrases", "exclude_phrases", "prompt"):
            errs.append(
                f"MiniMaxH3Steer trailing inputs must be ('block_band', 'split_backend', 'target_phrases', 'exclude_phrases', 'prompt'), got {tail_ids!r}"
            )
        if cv_nodes.MiniMaxH3Steer.validate_inputs(token_focus=0.25, block_band="mid_late_20_49", split_backend="auto_1x_kv") is not True:
            errs.append("MiniMaxH3Steer.validate_inputs rejected valid token_focus/block_band/split_backend")
        if cv_nodes.MiniMaxH3Steer.validate_inputs(token_focus=0.0) is True:
            errs.append("MiniMaxH3Steer.validate_inputs accepted invalid token_focus=0.0")
        if cv_nodes.MiniMaxH3Steer.validate_inputs(block_band="9-2") is True:
            errs.append("MiniMaxH3Steer.validate_inputs accepted invalid block_band='9-2'")
        if cv_nodes.MiniMaxH3Steer.validate_inputs(split_backend="invalid_backend") is True:
            errs.append("MiniMaxH3Steer.validate_inputs accepted invalid split_backend='invalid_backend'")

        # Subspace X-Ray, per_token_erasure_profile, erasure_spectral_summary, and WordVector against-SVD erasure
        vr_prof = torch.zeros((2, cv.POST_REFINER_DIM), dtype=torch.float32)
        vr_prof[0, 0] = 1.0
        vr_prof[1, 1] = 1.0
        diag_prof = torch.tensor([1.0, 0.5], dtype=torch.float32)
        rows_prof = torch.zeros((4, cv.POST_REFINER_DIM), dtype=torch.float32)
        rows_prof[0, 0] = 4.0
        rows_prof[1, 0] = -4.0
        mask_prof = torch.tensor([True, True, True, True])
        prof_res = cv.per_token_erasure_profile(rows_prof, mask_prof, vr_prof, diag_prof)
        if len(prof_res["erasure_norms"]) != 4 or prof_res["erasure_norms"][0] <= prof_res["erasure_norms"][2]:
            errs.append(f"per_token_erasure_profile did not rank Pole-A row 0 above neutral row 2: {prof_res}")
        prof_1row = cv.per_token_erasure_profile(
            rows_prof[:1], mask_prof[:1], vr_prof, diag_prof, mu_a=torch.zeros_like(rows_prof[0])
        )
        if len(prof_1row["erasure_norms"]) != 1 or abs(prof_1row["erasure_norms"][0] - 4.0) > 1e-4:
            errs.append(f"per_token_erasure_profile(mu_a=...) failed 1-row centering: {prof_1row}")
        spec_sum = cv.erasure_spectral_summary(
            [rows_prof[:2], rows_prof[2:]],
            [rows_prof[:2] + 2.0, rows_prof[2:] + 2.0],
            mu_d=v_aim,
            v_1d=v_aim,
            vr=vr_prof,
            diag=diag_prof,
        )
        if spec_sum.get("erasure_rank") != 2 or spec_sum.get("cos_mu_d_v1d") != 1.0:
            errs.append(f"erasure_spectral_summary unexpected output: {spec_sum}")

        if j_lens.bundle_available():
            synth_er = j_lens.synthesize_from_words(
                "noir, monochrome, 35mm",
                "@replace_digital, sunlit, warm",
                hold_words="rain",
                alpha=0.5,
                family="fl2va",
            )
            if "erasure.vr" not in synth_er or "erasure.diag" not in synth_er or "erasure.mu_d" not in synth_er:
                errs.append("synthesize_from_words with explicit against_words did not emit erasure.{mu_d,vr,diag}")
            elif synth_er["erasure.vr"].ndim != 2 or synth_er["erasure.vr"].shape[1] != cv.POST_REFINER_DIM:
                errs.append(f"synthesize_from_words erasure.vr bad shape: {tuple(synth_er['erasure.vr'].shape)}")
            if not synth_er.get("erasure_readout") or not synth_er["erasure_readout"].get("vr_axes"):
                errs.append("synthesize_from_words did not populate erasure_readout.vr_axes")
            with tempfile.TemporaryDirectory() as td_we:
                we_p = j_lens.save_synthesized_vector(Path(td_we) / "wv_er.safetensors", synth_er)
                we_t, _we_m = cv.load_vector(we_p)
                if "erasure.vr" not in we_t:
                    errs.append("save_synthesized_vector dropped erasure.vr on round-trip")

        # Stage 2: Unified Compiler-Safe Attention Hook CPU Verification (Modes 0–3, clone isolation, 4 seams)
        with tempfile.TemporaryDirectory() as s2_tmp:
            from comfy.ldm.minimax.model import MiniMaxH3Model, PackedLayout
            import comfy.model_patcher
            import comfy.ops
            import types

            steer_hooks = cv_nodes._repo("steer_attention_hooks")
            exact_mod = cv_nodes._repo("exact_blocks")
            attn_mod = cv_nodes._repo("attention")

            gen_s2 = torch.Generator(device="cpu").manual_seed(4242)
            s2_dit = MiniMaxH3Model(
                hidden_size=cv.POST_REFINER_DIM,
                num_layers=2,
                token_refiner_num_layers=1,
                num_attention_heads=2,
                attention_head_dim=128,
                ffn_hidden_size=128,
                latents_dim=8,
                audio_latents_dim=8,
                text_dim=64,
                timestep_input_dim=64,
                time_embed_hidden_size=128,
                time_embed_dim=128,
                dtype=torch.float32,
                device="cpu",
                operations=comfy.ops.manual_cast,
            ).requires_grad_(False)
            with torch.no_grad():
                s2_dit.rope.inv_freq.copy_(torch.exp(-torch.arange(16, dtype=torch.float32) * 0.2))
                for p_s2 in s2_dit.parameters():
                    p_s2.copy_(torch.randn(p_s2.shape, generator=gen_s2, dtype=p_s2.dtype) * 0.04)

            class _S2Holder(torch.nn.Module):
                def __init__(self, dm_inner):
                    super().__init__()
                    self.diffusion_model = dm_inner
                    self.model_config = SimpleNamespace(unet_config={})

            s2_holder = _S2Holder(s2_dit)
            s2_base_patcher = comfy.model_patcher.ModelPatcher(
                s2_holder, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
            )
            s2_vec_dir = Path(s2_tmp) / "vec_s2"
            s2_vec_dir.mkdir(parents=True, exist_ok=True)
            s2_vec_p = s2_vec_dir / "s2_er__fl2va__diff_span.safetensors"
            s2_q, _ = torch.linalg.qr(torch.randn((cv.POST_REFINER_DIM, 4), generator=gen_s2, dtype=torch.float64), mode="reduced")
            s2_mu = s2_q[:, 0].float()
            s2_vr = s2_q[:, :3].T.float().contiguous()
            s2_diag = torch.tensor([0.9, 0.85, 0.8], dtype=torch.float32)
            s2_meta = {
                "format": cv.FORMAT_VERSION,
                "name": "s2_er",
                "quality": "demo",
                "family": "fl2va",
                "recipe": {
                    "checkpoint": {"file": "in_memory:fl2va", "sha256": "0" * 64},
                    "encoder": {"file": "enc.safetensors", "sha256": "0" * 64},
                    "loras": [],
                },
                "measured_under": {"mode": "t2va", "frame": "scene", "prefix": "none", "pooling": "diff_span"},
                "points": {"post_refiner": {"unit": "mean_pair_difference", "raw_norm": 1.0, "median_row_norm": 164.0}},
                "pairs": {"path": "s2.toml", "sha256": "a" * 64, "n_pairs": 1, "n_holds": 0, "a_side": "a", "b_side": "b", "differing_sections": ["integrated_multimodal_description"], "pair_spans": []},
                "quality_report": {"mean_pairwise_cosine": None, "split_half_cosine": None, "per_pair_cosine": [], "j_lens_readout": {"readiness": {"refiner_transmission": 0.9}}},
                "provenance": {"core_revision": "test", "pack_commit": "test", "created_utc": "2026-11-22T00:00:00Z", "made_by": "test"},
            }
            cv.save_vector(
                s2_vec_p,
                {"vector.post_refiner": s2_mu, "erasure.mu_d": s2_mu.clone(), "erasure.vr": s2_vr, "erasure.diag": s2_diag},
                s2_meta,
            )
            orig_det_s2 = cv.detect_family
            cv.detect_family = lambda _m: "fl2va"  # type: ignore[assignment]
            try:
                s2_x = [
                    torch.randn((1, 8, 2, 4, 4), generator=gen_s2, dtype=torch.float32),
                    torch.randn((1, 8, 2, 3), generator=gen_s2, dtype=torch.float32),
                ]
                s2_ctx = torch.randn((1, 8, cv.POST_REFINER_DIM), generator=gen_s2, dtype=torch.float32) * 10.0
                s2_tags = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
                s2_layout = PackedLayout(8, 2, 4, 4, 3)
                s2_payload = {"layout": s2_layout, "text_token_tags": s2_tags}
                s2_ts = torch.tensor([500.0])

                def _run_patcher(p_obj, *, extra_topts=None):
                    call_cnt = [0]
                    sink: list[dict[str, Any]] = []
                    to_call = dict(p_obj.model_options.get("transformer_options", {}))
                    to_call["_h3_steer_stats_sink"] = sink
                    if extra_topts:
                        to_call.update(extra_topts)
                    wraps = p_obj.wrappers.get(cv_nodes.WrappersMP.DIFFUSION_MODEL, {}).get(cv_nodes.WRAPPER_KEY, [])
                    def _base_exec(cx, ct, cctx, ctopts, **ckw):
                        call_cnt[0] += 1
                        return s2_dit.forward(cx, ct, cctx, transformer_options=ctopts, **ckw)
                    with torch.no_grad():
                        if wraps:
                            out_r = wraps[0](_base_exec, s2_x, s2_ts, s2_ctx, to_call, minimax_payload=dict(s2_payload))
                        else:
                            out_r = _base_exec(s2_x, s2_ts, s2_ctx, to_call, minimax_payload=dict(s2_payload))
                    return out_r, call_cnt[0], sink

                out_unsteered, c_u, _ = _run_patcher(s2_base_patcher)
                if c_u != 1:
                    errs.append(f"unsteered baseline calls={c_u}")

                # 1. Empty band ('none') matches unsteered baseline bit-exact (0.0 diff)
                m_empty = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", block_band="none", allow_recipe_mismatch=True,
                )
                out_empty, c_em, sink_em = _run_patcher(m_empty)
                empty_diff = max(
                    float((out_empty[0] - out_unsteered[0]).abs().max().item()),
                    float((out_empty[1] - out_unsteered[1]).abs().max().item()),
                )
                if c_em != 1 or empty_diff > 0.0 or not sink_em or sink_em[0]["kv_swaps"] != 0:
                    errs.append(f"Stage 2 empty-band bit-exact check failed: diff={empty_diff}, sink={sink_em}")

                # 2. Multi-clone isolation: base patcher still has 0 dit patches & unchanged output
                if s2_base_patcher.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit"):
                    errs.append("attach_control_vector mutated base patcher patches_replace['dit']")
                out_unsteered_2, _, _ = _run_patcher(s2_base_patcher)
                if not torch.equal(out_unsteered[0], out_unsteered_2[0]) or not torch.equal(out_unsteered[1], out_unsteered_2[1]):
                    errs.append("base patcher output drifted after cloning block_band branch")

                # 3. Mode 0 (all) vs Mode 1 suffix ('1-1') vs Mode 1 prefix ('0-0')
                m_all = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", block_band="all", allow_recipe_mismatch=True,
                )
                out_all, _, _ = _run_patcher(m_all)
                m_suf = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", block_band="1-1", allow_recipe_mismatch=True,
                )
                out_suf, _, sink_suf = _run_patcher(m_suf)
                m_pref = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", block_band="0-0", allow_recipe_mismatch=True,
                )
                out_pref, _, sink_pref = _run_patcher(m_pref)
                if (
                    not sink_suf or sink_suf[0]["mode"] != 1 or sink_suf[0]["kv_swaps"] != 1
                    or float((out_suf[0] - out_unsteered[0]).abs().max().item()) <= 1e-6
                    or float((out_suf[0] - out_all[0]).abs().max().item()) <= 1e-6
                ):
                    errs.append(f"Stage 2 Mode 1 suffix failed: sink={sink_suf}")
                if (
                    not sink_pref or sink_pref[0]["mode"] != 1 or sink_pref[0]["kv_swaps"] != 1
                    or float((out_pref[0] - out_unsteered[0]).abs().max().item()) <= 1e-6
                ):
                    errs.append(f"Stage 2 Mode 1 prefix failed: sink={sink_pref}")

                # 4. Mode 2 (video_only 1x & audio_only 1x vs legacy_2x_pass)
                m_vo_1x = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", video_scale=1.0, audio_scale=0.0, split_backend="auto_1x_kv", allow_recipe_mismatch=True,
                )
                out_vo_1x, c_vo1x, sink_vo1x = _run_patcher(m_vo_1x)
                m_vo_2x = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", video_scale=1.0, audio_scale=0.0, split_backend="legacy_2x_pass", allow_recipe_mismatch=True,
                )
                out_vo_2x, c_vo2x, _ = _run_patcher(m_vo_2x)
                m_ao_1x = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", video_scale=0.0, audio_scale=1.0, split_backend="auto_1x_kv", allow_recipe_mismatch=True,
                )
                out_ao_1x, c_ao1x, sink_ao1x = _run_patcher(m_ao_1x)
                if c_vo1x != 1 or c_vo2x != 2 or not sink_vo1x or sink_vo1x[0]["mode"] != 2 or sink_vo1x[0]["aud_splices"] != 2:
                    errs.append(f"Stage 2 Mode 2 video_only 1x check failed: c1={c_vo1x}, c2={c_vo2x}, sink={sink_vo1x}")
                if float((out_vo_1x[1] - out_unsteered[1]).abs().max().item()) >= float((out_all[1] - out_unsteered[1]).abs().max().item()):
                    errs.append("Stage 2 Mode 2 video_only 1x audio stayed closer to all-steered than unsteered")
                if not torch.allclose(out_vo_1x[0], out_vo_2x[0], atol=1e-4):
                    errs.append(f"Stage 2 Mode 2 video_only video stream deviated from pass-1: max_diff={float((out_vo_1x[0] - out_vo_2x[0]).abs().max().item())}")
                if c_ao1x != 1 or not sink_ao1x or sink_ao1x[0]["mode"] != 2 or sink_ao1x[0]["aud_splices"] != 2:
                    errs.append(f"Stage 2 Mode 2 audio_only 1x check failed: c={c_ao1x}, sink={sink_ao1x}")

                # 5. Mode 3 (combined block_band='1-1' + video_only 1x)
                m_m3 = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="non_vision", video_scale=1.0, audio_scale=0.0, block_band="1-1", split_backend="auto_1x_kv", allow_recipe_mismatch=True,
                )
                out_m3, c_m3, sink_m3 = _run_patcher(m_m3)
                if c_m3 != 1 or not sink_m3 or sink_m3[0]["mode"] != 3 or sink_m3[0]["kv_swaps"] != 1 or sink_m3[0]["aud_splices"] != 1:
                    errs.append(f"Stage 2 Mode 3 check failed: calls={c_m3}, sink={sink_m3}")
                if not (torch.isfinite(out_m3[0]).all() and torch.isfinite(out_m3[1]).all()):
                    errs.append("Stage 2 Mode 3 returned non-finite tensors")

                # 6. ExactBlocks seam preserves H3Steer runtime when active and strips when absent
                exact_stripped_sentinel = [False]
                orig_blk1_fwd = s2_dit.blocks[1].attn.forward
                try:
                    s2_dit.blocks[1].attn.forward = types.MethodType(exact_mod._exact_forward, s2_dit.blocks[1].attn)
                    _, _, sink_ex = _run_patcher(m_m3)
                    if not sink_ex or sink_ex[0]["kv_swaps"] != 1 or sink_ex[0]["aud_splices"] != 1 or 1 not in sink_ex[0]["blocks_touched"]:
                        errs.append(f"Stage 2 ExactBlocks seam bypassed H3Steer: sink={sink_ex}")
                    # Verify non-steered still strips foreign override
                    called_foreign = [0]
                    def _foreign_ov(fn, q, k, v, heads, **kw):
                        called_foreign[0] += 1
                        return fn(q, k, v, heads, **kw)
                    _run_patcher(s2_base_patcher, extra_topts={"optimized_attention_override": _foreign_ov})
                    if called_foreign[0] != 1:  # block 0 only, stripped on block 1
                        errs.append(f"Stage 2 ExactBlocks non-steered override strip expected 1 foreign call, got {called_foreign[0]}")

                    # 7. Standalone Sage forward seam (`via_optimized_attention=False`)
                    def _mock_sage_nhd(qkv_list, **kw):
                        q_nh, k_nh, v_nh = qkv_list
                        return torch.nn.functional.scaled_dot_product_attention(
                            q_nh.transpose(1, 2), k_nh.transpose(1, 2), v_nh.transpose(1, 2)
                        ).transpose(1, 2)
                    sage_fwd_1 = attn_mod.make_minimax_attn_forward(_mock_sage_nhd, {}, head_chunks=1, clone_v=False, via_optimized_attention=False)
                    s2_dit.blocks[1].attn.forward = types.MethodType(sage_fwd_1, s2_dit.blocks[1].attn)
                    _, _, sink_sg = _run_patcher(m_vo_1x)
                    if not sink_sg or sink_sg[0]["aud_splices"] != 2 or 1 not in sink_sg[0]["blocks_touched"]:
                        errs.append(f"Stage 2 standalone Sage seam bypassed H3Steer: sink={sink_sg}")
                finally:
                    s2_dit.blocks[1].attn.forward = orig_blk1_fwd
                    _ = exact_stripped_sentinel

                # 8. H3SteerBlockPatch chains over FunControl proxy & does not double-wrap chained Steer nodes
                prev_calls = [0]
                m_fc_proxy = s2_base_patcher.clone()
                def _fc_blk(args, extra_args):
                    prev_calls[0] += 1
                    return extra_args["original_block"](args)
                for bi in range(2):
                    m_fc_proxy.set_model_patch_replace(_fc_blk, "dit", "double_block", bi)
                m_fc_1 = cv_nodes.attach_control_vector(
                    m_fc_proxy, s2_vec_p, strength=1.0, mode="add_norm_matched_erasure",
                    mask="non_vision", block_band="1-1", allow_recipe_mismatch=True,
                )
                m_fc_2 = cv_nodes.attach_control_vector(
                    m_fc_1, s2_vec_p, strength=0.5, mode="add_norm_matched_erasure",
                    mask="non_vision", block_band="1-1", allow_recipe_mismatch=True,
                )
                _, _, sink_fc = _run_patcher(m_fc_2)
                p_b0 = m_fc_2.model_options["transformer_options"]["patches_replace"]["dit"][("double_block", 0)]
                if prev_calls[0] != 2 or not sink_fc or sink_fc[0]["kv_swaps"] != 1 or isinstance(p_b0.previous, steer_hooks.H3SteerBlockPatch):
                    errs.append(f"Stage 2 H3SteerBlockPatch chaining/no-double-wrap failed: prev_calls={prev_calls[0]}, prev={p_b0.previous}, sink={sink_fc}")

                # 9. Mutual-exclusion & conflicting band refusals
                m_fvc = s2_base_patcher.clone()
                m_fvc._h3_frozen_video_cache = object()
                errs += _expect_refusal(
                    lambda: cv_nodes.attach_control_vector(m_fvc, s2_vec_p, strength=1.0, block_band="1-1", allow_recipe_mismatch=True),
                    "MiniMaxH3FrozenVideoCache",
                    "Stage 2 refusal with MiniMaxH3FrozenVideoCache",
                )
                m_nsa = s2_base_patcher.clone()
                def make_h3_block_patch(a, e):
                    return e["original_block"](a)
                m_nsa.set_model_patch_replace(make_h3_block_patch, "dit", "double_block", 0)
                errs += _expect_refusal(
                    lambda: cv_nodes.attach_control_vector(m_nsa, s2_vec_p, strength=1.0, block_band="1-1", allow_recipe_mismatch=True),
                    "BlockSparseAttention",
                    "Stage 2 refusal with core BlockSparseAttention",
                )
                m_conf = cv_nodes.attach_control_vector(
                    m_pref, s2_vec_p, strength=1.0, mode="add_norm_matched_erasure",
                    mask="non_vision", block_band="1-1", allow_recipe_mismatch=True,
                )
                errs += _expect_refusal(
                    lambda: _run_patcher(m_conf),
                    "distinct non-'all' block_band",
                    "Stage 2 conflicting distinct block_band refusal",
                )
                m_vis_tok = cv_nodes.attach_control_vector(
                    s2_base_patcher, s2_vec_p, strength=1.5, mode="add_norm_matched_erasure",
                    mask="vision_tokens", allow_recipe_mismatch=True,
                )
                out_vis_tok, c_vt, _ = _run_patcher(m_vis_tok)
                if c_vt != 1 or not (torch.isfinite(out_vis_tok[0]).all() and torch.isfinite(out_vis_tok[1]).all()):
                    errs.append(f"attach_control_vector(mask='vision_tokens') execution check failed: calls={c_vt}")
                elif float((out_vis_tok[0] - out_unsteered[0]).abs().max().item()) <= 1e-6:
                    errs.append("attach_control_vector(mask='vision_tokens') had zero effect on tag-0 vision model output")
            finally:
                cv.detect_family = orig_det_s2  # type: ignore[assignment]

        # 10. j_lens._LEXICON_CACHE auto-reloads on (mtime_ns, size) change and evicts on delete
        import json as _json_lex
        from safetensors.torch import save_file as _st_save_lex
        with tempfile.TemporaryDirectory(prefix="h3_lex_cache_") as lex_td:
            lex_p = Path(lex_td) / "model2vec_h3_lexicon.safetensors"
            _st_save_lex(
                {"encoder": torch.zeros((1, 4), dtype=torch.float32)},
                str(lex_p),
                metadata={
                    "format": "h3_model2vec_lexicon_v1",
                    "terms_json": _json_lex.dumps(["noir"]),
                    "categories_json": _json_lex.dumps(["visual"]),
                },
            )
            l1 = cv_nodes._j_lens.load_model2vec_lexicon(lex_p)
            if not l1 or l1.get("terms") != ["noir"] or l1.get("categories") != ["visual"]:
                errs.append(f"j_lens lexicon initial load mismatch: {l1!r}")
            _st_save_lex(
                {"encoder": torch.ones((2, 4), dtype=torch.float32)},
                str(lex_p),
                metadata={
                    "format": "h3_model2vec_lexicon_v1",
                    "terms_json": _json_lex.dumps(["noir", "x-ray"]),
                    "categories_json": _json_lex.dumps(["visual", "lighting"]),
                },
            )
            l2 = cv_nodes._j_lens.load_model2vec_lexicon(lex_p)
            if not l2 or l2.get("terms") != ["noir", "x-ray"] or "x ray" not in (l2.get("term_to_idx") or {}):
                errs.append(f"j_lens lexicon did not auto-reload on file update: {l2!r}")
            lex_p.unlink()
            l3 = cv_nodes._j_lens.load_model2vec_lexicon(lex_p)
            if l3 is not None or lex_p.resolve() in cv_nodes._j_lens._LEXICON_CACHE:
                errs.append(f"j_lens lexicon did not evict deleted file from cache: {l3!r}")

        # 11. STEER_TARGETS & h3_spans include "vision_tokens" at the end and route only tag-0 rows
        if cv_nodes.STEER_TARGETS[-1] != "vision_tokens":
            errs.append(f"STEER_TARGETS[-1] expected 'vision_tokens', got {cv_nodes.STEER_TARGETS!r}")
        else:
            tags_vt = torch.tensor([[0, 0, 0, 1, 1, 1]], dtype=torch.long)
            if not h3_spans.is_inference_mask("vision_tokens"):
                errs.append("h3_spans.is_inference_mask('vision_tokens') returned False")
            sm_vt = {"vision": tags_vt[0] == 0, "scene": tags_vt[0] != 0}
            im_vt = h3_spans.inference_mask(sm_vt, "vision_tokens")
            if not torch.equal(im_vt, sm_vt["vision"]):
                errs.append(f"h3_spans.inference_mask(..., 'vision_tokens') mismatch: {im_vt!r}")
            sp_vt = cv_nodes._AppliedVectorSpec(
                vector_name="vt_test",
                vector=torch.zeros((cv.POST_REFINER_DIM,), dtype=torch.float32),
                strength=1.0,
                mode="add_norm_matched_erasure",
                mask="vision_tokens",
                start_percent=0.0,
                end_percent=1.0,
                metadata={},
                advisories=(),
            )
            cm_vt = cv_nodes._resolve_custom_inference_mask(
                sp_vt,
                tags_raw=tags_vt[0],
                tags_2d=tags_vt,
                payload={},
                L=6,
                device=torch.device("cpu"),
            )
            if cm_vt is None or not torch.equal(cm_vt, torch.tensor([True, True, True, False, False, False])):
                errs.append(f"_resolve_custom_inference_mask('vision_tokens') returned unexpected mask: {cm_vt!r}")
            g_vt = torch.Generator().manual_seed(20261123)
            mu_a_vt = torch.randn((cv.POST_REFINER_DIM,), generator=g_vt, dtype=torch.float32) * 0.25
            mu_d_vt = torch.randn((cv.POST_REFINER_DIM,), generator=g_vt, dtype=torch.float32)
            vr_vt = torch.linalg.qr(torch.randn((cv.POST_REFINER_DIM, 2), generator=g_vt, dtype=torch.float64))[0].T.to(torch.float32)
            diag_vt = torch.tensor([0.9, 0.5], dtype=torch.float32)
            ctx_vt = torch.randn((1, 6, cv.POST_REFINER_DIM), generator=g_vt, dtype=torch.float32) * 3.0
            ctx_vt[0, :3] = mu_a_vt.unsqueeze(0) + 4.0 * vr_vt[0].unsqueeze(0)
            out_vt = cv.apply_post_refiner(
                ctx_vt,
                tags_vt,
                [(mu_d_vt, 1.0, "add_norm_matched_erasure")],
                mask=cm_vt,
                mask_vision=False,
                erasure_specs=[(vr_vt, diag_vt, mu_d_vt, (), mu_a_vt)],
            )
            if not torch.equal(out_vt[:, 3:], ctx_vt[:, 3:]):
                errs.append("vision_tokens target modified tag-1 text rows")
            if torch.allclose(out_vt[:, :3], ctx_vt[:, :3], atol=1e-3):
                errs.append("vision_tokens target with mask_vision=False failed to modify tag-0 vision rows")

    return errs


def main() -> int:
    all_errs: list[str] = []

    # The cases below run vector commands in this process, and a command's encoder load takes the GPU
    # job lock (`bench/control_vector/helpers.py::_load_clip`). None of them encodes on the card, so
    # the check keeps a lock file of its own: it is not refused while a real job holds the machine's
    # lock, and it does not hold that lock against one.
    import os

    from _lib import gpu_gate

    own_lock = tempfile.TemporaryDirectory(prefix="h3_cv_check_lock_")
    os.environ[gpu_gate.LOCK_ENV] = str(Path(own_lock.name) / "job.lock")

    try:
        c1_errs, tok = check_tokenizer_constants()
    except Exception as exc:
        c1_errs, tok = [f"unexpected {type(exc).__name__}: {exc}"], None
    if c1_errs:
        for e in c1_errs:
            print(f"  FAIL  [C1] {e}")
        all_errs.extend(c1_errs)
    else:
        print("  ok    [C1] h3_spans special token IDs and label space tokens match comfy.text_encoders.minimax")

    for code, name, fn in (
        (
            "C2",
            "h3_spans partition, prose-colon immunity, pooling masks, and malformed-input refusals",
            lambda: check_spans_partition_and_refusals(tok),
        ),
        (
            "C3",
            "load_pairs single-clause diff extraction, unknown-key refusals, and section-1 refusals",
            check_pair_file_loader_and_refusals,
        ),
        (
            "C4",
            "float64 control-vector math, odd-n/weighted flip_null, orthonormal holds, and reliability statistics",
            check_math_and_synthetic_statistics,
        ),
        (
            "C5",
            "safetensors round-trip, family detection (with and without cached_patcher_init), and recipe refusals",
            check_vector_io_family_and_compatibility,
        ),
        (
            "C6",
            "apply_post_refiner strength-0 exactness, bitwise vision-row preservation, and L invariance",
            check_apply_post_refiner_invariants,
        ),
        (
            "C7",
            "runtime DIFFUSION_MODEL wrapper, stacked float64 accumulation, state_dict fallback/refusal, arm wiring, and CLI inspect",
            check_runtime_nodes_arm_and_cli,
        ),
    ):
        try:
            errs = fn()
        except (Exception, SystemExit) as exc:
            errs = [f"unexpected {type(exc).__name__}: {exc}"]
        if errs:
            for e in errs:
                print(f"  FAIL  [{code}] {e}")
            all_errs.extend(errs)
        else:
            print(f"  ok    [{code}] {name}")

    if all_errs:
        print(f"\nFAIL: {len(all_errs)} control-vector check error(s)")
        return 1
    print("\nok: all 7 control-vector check groups passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
