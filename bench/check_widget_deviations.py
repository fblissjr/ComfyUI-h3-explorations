#!/usr/bin/env python3
"""Every shipped widget value that differs from its node's own default is declared.

**The escaped instance this exists for.** `MiniMaxH3PDDLoRA.head_strength`
shipped at a literal `1.0` in all 20 PDD graphs while the node's schema default
was `-1.0`, the sentinel meaning "follow `strength`". Identical behaviour at
`strength` 1.0 and silently divergent the moment anyone edited it -- a shipped
graph and a freshly dragged-in node disagreeing. Every existing gate was green:
`check_literal_widgets.py` and `check_pdd_head_selection.py` read the NODE,
`check_pdd_sigmas.py`'s ui/api case compared the STEP COUNT only, and nothing
compared a graph's widget values against the node's own defaults. Two sessions
found it by hand, on the owner's rule that a workflow's values should not differ
from the node's without a reason.

**Why this shape and not a resolver.** The obvious design was to generalise
`h3_config.sol_for_graph` -- take what a graph IS, return what it should carry,
per widget. Measured before building: across all 80 API graphs, 34 (class,
widget) pairs match the node default everywhere, **25 deviate**, 23 have no
declared default. Of the 25, **eighteen take exactly one value in every graph**;
only four vary by graph, two of those are identity, and the fourth is
the Sol node's `end_percent`, which `sol_for_graph` already resolves. (Counts
from 2026-08-31, when the node was `MiniMaxH3SolAttn`.) And
`head_strength` was single-valued -- so a resolver keyed on graph kind returns
the same wrong value for every kind and catches nothing. The failure was an
UNDECLARED DEVIATION, so declaration is what is graded.

**The allowlist carries the judgement, exactly as `check_literal_widgets.py`'s
`LITERAL_ZERO`/`SENTINELS` do**, and for the same reason: no predicate can tell
a deliberate house value from a mistake. A row cannot be added without saying
which KIND of deviation it is and why. Rows whose reason this repo does not
actually record say `UNRECORDED` rather than carrying an invented one, and the
count of those is printed -- a reason nobody wrote is a gap, not a formatting
slip.

**It goes red six ways.** An undeclared deviation; a `HOUSE` value moved off
its pinned value (including moved BACK to the node default, which stops being a
deviation and would otherwise be silently fine); a `HOUSE` row with no pinned
value; a declared row that no longer deviates anywhere (the fix landed and the
row is now a lie); and a stem naming a step count the graph does not run.

**It reads `*_api.json`, which since 2026-09-14 is every shipped graph.** Until
then UI twins shipped beside the API graphs, and a deviation present only in a
UI twin was invisible here (an independent red proof on 2026-08-31 put the
`head_strength` defect in the UI form only and got green). The twins went with
the API-only conversion, so that boundary went with them. What it still does
not catch is the generator edited without a rebuild -- an instance of which
occurred on 2026-08-31, when `build_workflows.py` emitted `head_strength: -1.0`
while the shipped graphs still carried `1.0`.

    python bench/check_widget_deviations.py
    python bench/check_widget_deviations.py --object-info /tmp/oi.json

Exit codes follow the three-verdict convention, and the distinction
is the point:

    0   graphs were checked and every deviation is declared
    1   a real finding -- undeclared deviation, stale row, or stem mismatch
    2   this check DID NOT RUN and nothing was validated (no reachable
        /object_info, no graphs found, or a class the graphs wire that the
        schema does not know)

**Node defaults come from the live schema, never from a mirror kept here.**
`h3_config` cannot hold them: it imports without torch by design and node
modules do not. A mirror would also inherit the failure
`bench/check_sol_kernel.py` exists to catch -- `SOL_CUDA_DEFAULTS` drifted from
the node's own defaults on three keys with nothing asserting either.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "workflows"))

import h3_config  # noqa: E402

#: Inputs that name WHICH render this is rather than how it behaves: a scene, a
#: file, a seed, an output name. A defaults table has no business owning these
#: and they are excluded by rule rather than by ending up in the table with a
#: reason like "it is the prompt". Kept explicit -- an input added here stops
#: being graded, so it is a judgement and reads as one.
IDENTITY = {
    "filename_prefix", "prompt", "text", "image", "video", "audio", "latent", "audio_prompt",
    "unet_name", "lora_name", "vae_name", "clip_name", "type",
    "seed", "noise_seed", "value",
}

#: Declared deviations: `(class, widget) -> (kind, reason)`.
#:
#: `kind` is the part that cannot be omitted, and it is the whole discipline:
#:   HOUSE      a deliberate house value, the SAME in every graph that carries
#:              the widget. A HOUSE row MUST carry that value as a third
#:              element, and every graph is asserted against it -- see
#:              `case: a HOUSE widget silently moved` below.
#:   ARM        set per experimental arm, so it differs by design across graphs
#:   RESOLVED   another authority already owns and grades it; the reason names it
#:   UNRECORDED it deviates and this repo does not record why. Not a pass --
#:              a disclosed gap, counted and printed on every run.
#:
#: **Both rows that were UNRECORDED at first turned out to be recorded, in
#: files the author had not searched** -- `head_chunks` in
#: `docs/core/h3_geometry_and_nodes.md` and a timing table in `h3_config.py`,
#: `video_policy` in `docs/core/h3_references.md`. So treat an UNRECORDED row as a
#: prompt to look harder before treating it as a gap in the repo; twice out of
#: twice it was a gap in the search.
#: **Why HOUSE rows pin a value and the others do not.** Grading "is this
#: deviation declared" leaves a hole that is the mirror image of the escape
#: this check was built for: a graph moved BACK to the node's default stops
#: deviating, so it is silently fine. Found by a red proof that expected a
#: graph pushed off the trained canvas to go red and got green -- correctly,
#: since 41 other graphs still deviated and the row was not stale. A HOUSE
#: value is single by definition, so pinning it closes the hole. ARM values
#: vary by graph on purpose and RESOLVED values belong to another authority, so
#: neither can be pinned here without becoming a second copy.
#:
#: **HOUSE grades EVERY graph carrying the widget, not only the deviating
#: ones**, which is what lets it catch a value moved back to the node default.
#: The price is that HOUSE is only available where the default never
#: legitimately appears. `head_chunks` deviates in one graph and sits at the
#: default in 76, so it cannot be HOUSE, and a change from 4 to 8 on its probe
#: is NOT caught -- the row asserts that a deviation is declared, not which
#: value it takes. Establishing that would need per-graph intent, which is the
#: resolver this check exists instead of.
#:
#: **The rule has caught four of this table's own misclassifications**, which
#: is the argument for keeping it: `strength_model`, `shape` and
#: `shape.wide_resolution` were written HOUSE and take more than one value;
#: `head_chunks` was then written HOUSE on the reasoning that it takes exactly
#: one, and 76 graphs at the default went red. The KIND claim is graded, not
#: trusted, and it caught its author four times in one sitting.
DECLARED: dict[tuple[str, str], tuple] = {
    ("MiniMaxH3MaskedSource", "replace"):
        ("ARM", "'the wired parts' on "
                "`h3_video_to_video_masked_upper_song_ref2va_motion` and its "
                "daily copy (2026-10-07), against the node default 'whole "
                "subject': the region is the mask MiniMaxH3SubjectParts makes "
                "from Sapiens2's labels, and it rendered on 2026-10-06 "
                "(bench/results/2026-10-06_masked_v2v_body_window_arms.md). "
                "Every other masked graph is at the default. The PDD8 parts "
                "graph that also carried it was retired on 2026-11-04."),
    ("MiniMaxH3SubjectParts", "upper_clothing"):
        ("ARM", "True on `h3_video_to_video_masked_upper_song_ref2va_motion` "
                "and its daily copy, against the node default False: the "
                "region is the head and upper body, the one the owner called "
                "solid on playback "
                "(bench/results/2026-10-06_masked_v2v_body_window_arms.md). "
                "`h3_config.MASKED_UPPER_PARTS` says so."),
    ("MiniMaxH3SubjectParts", "hands"):
        ("ARM", "True on the same graph and for the same reason as "
                "upper_clothing above: the hands go with the upper body, "
                "`h3_config.MASKED_UPPER_PARTS`."),
    ("MiniMaxH3MaskedPrompt", "picture_gives"):
        ("ARM", "'the head and upper body' on "
                "`h3_video_to_video_masked_upper_song_ref2va_motion`, against "
                "the node default, which reads it off the Masked Source: `the "
                "wired parts` can be any part, so the node refuses to guess "
                "and the graph says what its part node ticks (hair, face and "
                "neck, upper clothing and hands) make the still provide "
                "(`h3_config.MASKED_UPPER_PROMPT`). The PDD8 parts graph's "
                "'the head and hair' was retired with it on 2026-11-04."),
    ("MiniMaxH3AudioFreezeSong", "preview"):
        ("ARM", "True on the review graphs "
                "(`h3_video_to_video_masked_review` and its daily copy), "
                "against the node default False: the graph is the look "
                "before a render, so the song node plans and stops, nothing "
                "samples and no model loads. Every graph that renders is at "
                "the default. On the lane's ref2va base since 2026-11-04."),
    ("MiniMaxH3MaskedSource", "motion_reference"):
        ("ARM", "'subject only' on the ref2va motion graphs "
                "(`h3_video_to_video_masked_song_ref2va_motion` and its daily "
                "copy), against the node default 'none': the subject's own "
                "frames reach the encoder as <Video 1> so the replaced subject "
                "moves as the original moved. Measured 2026-10-05 "
                "(bench/results/2026-10-05_masked_v2v_motion_arms.md): the "
                "reference carries the band clip's turn on ref2va at "
                "`h3_config.MASKED_MOTION_STEPS` and the no-reference control "
                "does not; `h3_config.MASKED_MOTION_SOURCE` says so. The "
                "upper-body graph on the same base, "
                "`h3_video_to_video_masked_upper_song_ref2va_motion`, carries "
                "it too (`h3_config.MASKED_UPPER_SOURCE`)."),
    ("MiniMaxH3AppendRefImage", "qwen_view"):
        ("ARM", "'shared' on the instruments, against the node default "
                "'separate' (2026-10-03): the `_savelat` and `_x0` twins and "
                "the bench graphs, whose renders are compared byte for byte "
                "with earlier ones, the `h3_probe_refview2_*` scenes, "
                "whose manifest's `parity` arm is the graph as built at the "
                "2026-09-13 values, and the Pika H3 Flex showcase reproduction "
                "arms (`h3_probe_r2v_pika_motion_transfer_6step*`), whose "
                "reference pipeline feeds one shared 2048-short-edge tensor to "
                "both DiT and Qwen. `h3_config.REF_QWEN_SHORT_EDGE` says so; "
                "the generator passes `ref_qwen_short_edge=0` for them."),
    ("ImageFromBatch", "batch_index"):
        ("ARM", "the window splice on the audio-freeze chains: each window's "
                "decode drops its frozen context frames (the generator's "
                "`freeze_context`, wired to MiniMaxH3FreezeAudioWindow."
                "context_frames on the same graph) so the join carries new "
                "frames only. docs/core/h3_audio_freeze.md section 4 step 6."),
    ("ImageFromBatch", "length"):
        ("ARM", "the window's frames minus its frozen context, the companion "
                "of batch_index above; both derive from the same two generator "
                "knobs per window."),
    ("MiniMaxH3AudioFreezeSong", "extent"):
        ("ARM", "'first_seconds' on the shipped song graph, a quick look at "
                "the seams; the node default 'whole' plans every window to the "
                "end of the track. Generator knob `freeze_song_seconds`."),
    ("BasicScheduler", "steps"):
        ("ARM", "the arm's evaluation count; graded against the LoRA it loads "
                "by bench/check_distill_settings.py"),
    ("MiniMaxH3Resolution", "length"):
        ("ARM", "the arm's frame count; h3_config.LENGTH / LONG_LENGTH"),
    ("MiniMaxH3Resolution", "shape"):
        ("ARM", "the arm's aspect: 'wide' on 41, 'standard' on 27, and one "
                "each of tall/ultrawide/square/custom. The node's first option "
                "is 'ultrawide'. docs/core/h3_resolutions.md owns the list."),
    ("MiniMaxH3Resolution", "shape.wide_resolution"):
        ("ARM", "1344x768 in 39 graphs -- a trained canvas, and what anything "
                "informing a shipped decision is measured at -- against "
                "1152x768 on two cheaper probe arms. Classified HOUSE first; "
                "the pinned-value rule caught that it takes two values. "
                "docs/core/h3_resolutions.md owns the list. NOTE: this is why a "
                "graph moved off 1344x768 does NOT go red here and is what anything informing "
                  "a shipped decision is measured at; the node's first option "
                "."),
    ("MiniMaxH3Resolution", "shape.standard_resolution"):
        ("HOUSE", "1024x768 on every 4:3 arm, cheaper per frame than the "
                  "node's first option. docs/h3_resolutions.md.",
         "1024x768  4/3  768 tok/frame  0.58x"),
    ("MiniMaxH3AppendRefImage", "size_policy.allow_upscale"):
        ("ARM", "True on the 13 Pika ref2va video graphs (h3_config.PIKA_REF_UPSCALE, "
                "enlarging small <1024 stills to 1024), on h3_probe_reference_upscale "
                "(probing 2048 upscale), on h3_probe_refview2_* ('parity' arm), "
                "masked-song head-crop graphs, and byte-pinned _savelat/_x0/_stamped "
                "instruments. The node default is False since 2026-11-15 (owner decision "
                "following sglang #47907)."),
    ("MiniMaxH3AppendRefImage", "size_policy.dit_short_edge"):
        ("ARM", "2048 on the 13 byte-pinned historical instruments (_stamped), "
                "h3_probe_reference_upscale, h3_probe_refview2_*, and masked-song "
                "head-crop graphs, against the local node default 1024 "
                "(h3_rules.REF_DIT_SHORT_EDGE, 2026-12-08) so earlier matched-seed "
                "comparisons remain unchanged."),
    ("ManualSigmas", "sigmas"):
        ("RESOLVED", "h3_config.PIKA_MANUAL_SIGMAS on the Pika H3 Flex graphs, its "
                     "six shift-12 sigmas; bench/check_distill_settings.py's Pika "
                     "block asserts the graph carries exactly that vector. Until "
                     "2026-11-04 the row named h3_config.PDD_MANUAL_SIGMAS, whose "
                     "manual-sigma PDD graph was retired with PDD's primary use"),
    ("MiniMaxH3Conditioning", "canvas"):
        ("ARM", "'explicit' where the arm pins width/height rather than taking "
                "the resolution node's shape"),
    ("MiniMaxH3EncodeImageReferences", "canvas"):
        ("HOUSE", "'explicit' on every MiniMax-H3-Image edit graph: the canvas is "
                  "MiniMaxH3ImageSize's (megapixels and a shape, with the vendor's "
                  "generation floor), wired into width and height, where the node's "
                  "default takes the first picture's size "
                  "(build_workflows._split_h3_image_references)",
         "explicit"),
    ("MiniMaxH3Conditioning", "width"):
        ("ARM", "the arm's canvas, set with canvas='explicit'"),
    ("MiniMaxH3Conditioning", "length"):
        ("ARM", "the arm's frame count, set with canvas='explicit'"),
    ("VHS_VideoCombine", "frame_rate"):
        ("HOUSE", "h3_config.FPS -- the rate H3 renders at, not the node's",
         24.0),
    ("VHS_VideoCombine", "format"):
        ("HOUSE", "h264-mp4 so clips play in the blind-scoring app",
         "video/h264-mp4"),
    (h3_config.REF_VIDEO_LOADER, "force_rate"):
        ("HOUSE", "h3_config.FPS, so a reference video is resampled to the "
                  "rate the model works at", 24.0),
    (h3_config.REF_VIDEO_LOADER, "frame_load_cap"):
        ("ARM", "the arm's frame count; h3_config.REF_VIDEO_LENGTH. On the masked "
                "video-to-video graphs, the frames the song node's plan reads for "
                "the graph's extent (loop_plan.frames_read; build_workflows.py, "
                "freeze_song_source)"),
    (h3_config.REF_VIDEO_LOADER, "custom_width"):
        ("ARM", "the canvas width on the masked video-to-video graph, where the "
                "loader holds every frame of the source it loads, so they are "
                "held at render size and not at the file's "
                "(build_workflows.py, freeze_song_source). The reference graphs "
                "leave it at the node default: the reference compiler fits a clip."),
    (h3_config.REF_VIDEO_LOADER, "custom_height"):
        ("ARM", "the canvas height on the masked video-to-video graph, with the "
                "width above: given both, the loader crops to the canvas's shape "
                "and scales in its one ffmpeg pass, so the source reaches the "
                "canvas through one resize and not two (build_workflows.py, "
                "freeze_song_source; decisions.md, 2026-10-07)."),
    ("CheckpointLoaderSimple", "ckpt_name"):
        ("HOUSE", "h3_config.SEGMENTER, the SAM 3.1 checkpoint core's SAM3 nodes "
                  "track the masked subject with; the only checkpoint-loader "
                  "this pack's graphs carry", h3_config.SEGMENTER),
    # LoraLoaderModelOnly.strength_model's row moved to MiniMaxH3LoRABranch
    # in 0.154.0; that row (`blocks` '34-49' on the FlashGen late-blocks
    # graphs) went with the FlashGen lane on 2026-11-04, when the last graph
    # carrying the branch node was retired.
    ("EasyCache", "verbose"):
        ("HOUSE", "h3_config.CACHE_NODE['verbose'] -- the cache logs what it "
                  "skipped, which is the only way to see it worked", True),
    # SageChainAssert's five rows went when the node left every generated
    # graph (2026-09-17); a row for a widget no graph carries is stale.
    ("MiniMaxH3ImageSize", "generate_megapixels"):
        ("ARM", "the generation size per graph: the node default (`H3_IMAGE_MEGAPIXELS`) on every "
                "MiniMax-H3-Image graph but the encoder lens (`h3_image_lens`), which generates at "
                "`H3_IMAGE_MIN_GENERATION_MEGAPIXELS` and keeps that size, the size every lens stage of "
                "`bench/encoder_lens.py` was drawn at (`stage_megapixels`). The row was added 2026-11-14 "
                "for P-H3-Image's own size, which left with its graphs (520a5c7a, 2026-12-04)."),
    ("MiniMaxH3ImageSize", "shape"):
        ("ARM", "the shape of the picture each MiniMax-H3-Image graph makes, against "
                "the node default '1:1': 'same as the picture' on the edit graphs, "
                "where the output takes the shape of the picture being edited "
                "(`workflows/build_workflows.py::build_h3_image_api`), and '4:3' on "
                "the text-to-image graphs, the shape the vendor's prompt expander "
                "chose for the worked case they render "
                "(`vendor_guides/h3_image/examples/revised_size.t2i.txt`, "
                "`H3_IMAGE_T2I_SHAPE`). Added 2026-11-11 with the node."),
    ("ModelAttentionBackend", "attention"):
        ("HOUSE", "h3_config.DENSE_BACKEND_NODE: kitchen's int8_attention as the "
                  "dense kernel under Sol, the default chain since 2026-09-15 "
                  "(owner); bench/check_attention_defaults.py grades which graphs "
                  "carry the node", h3_config.DENSE_BACKEND_NODE["attention"]),
    ("MiniMaxH3Sol", "quantizer"):
        ("ARM", "'plain' (no qk_balance) on h3_probe_t2v_ck and "
                "h3_probe_t2v_exact_tail, which keep the chain as most people run "
                "it and the arm as it rendered; 'balanced+rotated' on "
                "h3_probe_t2v_rotate (the Tier 2 witness) and "
                "h3_probe_t2v_sage_rotate (the sage chain with every lever), Sol's "
                "Hadamard rotation of q/k before INT8 (2026-09-15, "
                "docs/attention/h3_quant_policy.md); 'plain' on every graph on "
                "selection spark-attn (h3_config.SOL_SPARK), since the kernel takes "
                "no rotation with key grouping. The node default 'rotated' "
                "(sol_attn_h3.SOL_QUANTIZER_DEFAULT) everywhere else. Replaced the "
                "qk_balance and rotate rows with the 2026-09-27 node redesign; "
                "the per-graph value is graded by "
                "bench/check_attention_defaults.py::DEVIATIONS"),
    ("MiniMaxH3Sol", "rows"):
        ("ARM", "'per segment' on every Sol graph on tau (owner, 2026-11-17): with "
                "h3_config.SOL_ROWS_VIDEO_REFERENCES_ROUTED it routes video-reference "
                "rows and keeps every other conditioning row exact; the A/B looked the "
                "same to the owner on playback and routed sampled faster "
                "(bench/results/2026-11-17_sol_video_reference_rows_ab.md). The node "
                "default 'as sink_conditioning' on every graph on spark-attn "
                "(h3_config.SOL_SPARK), since per-segment rows can need a tau map the "
                "kernel takes no top-k with. Graded per graph by "
                "bench/check_attention_defaults.py against the two recipes"),
    ("MiniMaxH3Sol", "rows.video_reference_rows"):
        ("HOUSE", "'routed' on every Sol graph (owner, 2026-11-17), the half of "
                  "h3_config.SOL_ROWS_VIDEO_REFERENCES_ROUTED that differs from the "
                  "node default; same record as the 'rows' row",
         h3_config.SOL_ROWS_VIDEO_REFERENCES_ROUTED["rows.video_reference_rows"]),
    ("MiniMaxH3Sol", "dense_blocks"):
        ("ARM", "'' (every block on Sol) on h3_probe_t2v_no_dense_tail, the control "
                "for the 2026-09-25 dense-tail default, and on h3_probe_t2v_ck and "
                "h3_probe_t2v_exact_tail, which keep the chain as most people run "
                "it and the arm as it rendered. The node default is "
                "sol_attn_h3.SOL_DENSE_TAIL."),
    ("MiniMaxH3Sol", "selection"):
        ("HOUSE", "'spark-attn' on every graph h3_config.spark_replaces_sol admits "
                  "(owner, 2026-12-15), against the node default 'tau': Spark-Attn at "
                  "keep 10 sampled faster per step than tau and the owner could not "
                  "tell them apart (data/results/2026-12-15_spark_pika_t2v_pair.md). "
                  "Its keep_percent is the node default; quantizer 'plain' is on the "
                  "quantizer row", h3_config.SOL_SPARK["selection"]),
    ("MiniMaxH3Sol", "selection.reference_rows"):
        ("ARM", "'sparse' on still-picture ref2va graphs on spark-attn "
                "(h3_config.SOL_SPARK_PICTURE_REFS, owner 2026-12-15): reference "
                "pictures join the sparse part, as core's text_and_audio; it sampled "
                "faster and the owner saw the face hold "
                "(data/results/2026-12-15_spark_pika_t2v_pair.md). The node default "
                "'exact' on every other spark-attn graph (h3_config.SOL_SPARK), where "
                "fl2va keyframes would also move. Picked by h3_config.spark_recipe and "
                "graded per graph by bench/check_attention_defaults.py"),
    ("MiniMaxH3SageAttention", "mode"):
        ("ARM", "'fp8++ balanced' on the block-49 sage-chain arms "
                "h3_probe_t2v_levers and h3_probe_t2v_policy: the fork's per-head "
                "q/k rebalancing, the arms' subject (2026-09-15)"),
    ("MiniMaxH3ChannelBalance", "balance"):
        ("ARM", "'loud blocks (from weights)' on h3_probe_t2v_levers and "
                "h3_probe_t2v_policy, the weights fold on the lopsided blocks "
                "(2026-09-15, docs/attention/h3_block49_quant_error.md)"),
    ("MiniMaxH3ExactBlocks", "blocks"):
        ("ARM", "'45,48,49' on h3_probe_t2v_exact_tail and h3_probe_t2v_policy, "
                "the bf16 ceiling at the three lopsided blocks (2026-09-15)"),
    ("MiniMaxH3Steer", "vector"):
        ("ARM", "the bare post-refiner control-vector stem ('film_16mm_1974', plus "
                "'noir'/'chaos_panic'/'reverb_cathedral' on h3_text_to_video_pika_stacked_erasure, "
                "and 'noir' on h3_first_last_frame_pika_control_vector, "
                "h3_spatial_portal_pika_erasure, and h3_image_t2i_control_vector, "
                "auto-resolved at run time to the loaded fl2va/ref2va/h3_image + LoRA sibling) applied on "
                "h3_text_to_video_pika_control_vector, "
                "h3_text_to_video_pika_stacked_erasure, "
                "h3_first_last_frame_pika_control_vector, "
                "h3_image_ref_plus_text_to_video_pika_control_vector, "
                "h3_spatial_portal_pika_erasure, "
                "h3_image_t2i_control_vector, "
                "h3_image_edit_control_vector, "
                "h3_pika_image_t2i_control_vector, "
                "h3_pika_image_edit_control_vector, and "
                "h3_probe_pika_image_guide_edit_control_vector, against the node default 'none' "
                "(2026-11-11, 2026-12-07, docs/steering.md)"),
    ("MiniMaxH3Steer", "strength"):
        ("ARM", "the arm's post-refiner control-vector multiplier in add_norm_matched_erasure "
                "units (+1.15 on film_16mm_1974 across the t2va, ref2va, H3-Image, Pika image, "
                "and Pika guide-edit arms and on noir in h3_image_t2i_control_vector; "
                "+0.90 on noir and +0.85 on chaos_panic in RMS-balanced "
                "h3_text_to_video_pika_stacked_erasure; +1.20 on noir in "
                "h3_first_last_frame_pika_control_vector; and +1.25 on noir in "
                "h3_spatial_portal_pika_erasure), "
                "against the node default 1.0 (2026-11-11, 2026-12-07, docs/steering.md)"),
    ("MiniMaxH3Steer", "target"):
        ("ARM", "task-specific prompt-row target overrides against the node default 'auto': "
                "'description_only' on h3_image_ref_plus_text_to_video_pika_control_vector and "
                "h3_pika_image_edit_control_vector so film_16mm_1974 grades the room/lighting "
                "while leaving <Subject 1>'s <Picture 1> definition clean "
                "(2026-11-11, 2026-12-07, docs/steering.md)"),
    ("MiniMaxH3Steer", "edit_pass"):
        ("ARM", "'edited_only' on h3_spatial_portal_pika_erasure against the node default 'both': "
                "applies Pole-A erasure noir steering exclusively inside the MiniMaxH3EditGuider "
                "edited branch while leaving the original branch unsteered under same_prompt=True "
                "(2026-11-21, docs/steering/how_pole_a_erasure_works.md)"),
    ("MiniMaxH3PromptEdit", "edits"):
        ("ARM", "the graph's edit lines, data from prompt_bank/edit_guidance/, on "
                "h3_text_to_video_pika_edit_guidance and "
                "h3_image_ref_plus_text_to_video_pika_edit_guidance, against the node's empty default "
                "(2026-11-09, workflows/build_workflows.py::_wire_edit_guidance)"),
    ("MiniMaxH3GuideLatent", "single_frame"):
        ("ARM", "True on the h3_probe_pika_image_guide_edit graphs, where MiniMaxH3GuideLatent "
                "collapses the AV latent to 1 frame (t=1) and anchors guide[:1] at frame 0 for "
                "a one-frame guide-latent edit, against the node default False on video "
                "guide-latent graphs (h3_guide_video_edit). Until 2026-11-10 the row named "
                "h3_p_h3_image_guide_edit, retired that day."),
    ("MiniMaxH3Conditioning", "single_frame"):
        ("ARM", "True on h3_pika_image_t2i and h3_probe_pika_image_guide_edit (and their "
                "_control_vector twins), single-frame stills on fl2va/ref2va: "
                "the node hands the sampler (or guide node) a one-frame latent (2026-11-11). "
                "False, the node default, on every video graph."),
    ("MiniMaxH3ReferenceConditioning", "single_frame"):
        ("ARM", "True on h3_pika_image_edit, a still edited from its reference picture on "
                "the ref2va checkpoint: the node hands the sampler a one-frame latent "
                "(2026-11-10). False, the node default, on every video graph."),
    ("MiniMaxH3AppendRefImage", "size_policy"):
        ("ARM", "'match' on h3_pika_image_edit, against the node default 'max' "
                "(2026-11-10): the picture is sized to the output it is edited into. "
                "That is the size the render that showed the edit landing used; 'max' "
                "was not rendered on this graph (docs/image/h3_image_editing.md). The "
                "generator passes ref_size_policy='match' for it. "
                "All Pika and Base ref2va video graphs use the node default 'max' at "
                "h3_rules.REF_DIT_SHORT_EDGE = 1024 (local speed default 2026-12-08; "
                "Pika sets allow_upscale=True, and 13 byte-pinned probes/instruments/"
                "masked crops hold dit_short_edge=2048)."),
    ("MiniMaxH3GuideLatent", "frame_idx"):
        ("ARM", "24, 54, and 96 across the three chained audio-guide islands on "
                "h3_text_to_video_pika_sound_guide (h3_config.SOUND_GUIDE_ISLANDS), "
                "and 17*m mid-beat anchor 85 on h3_still_to_video_fl2va_midguide_pika, "
                "against the node default 0 on the frame-0 visual guide graphs "
                "(2026-11-12, 2026-12-08)."),
    ("MiniMaxH3ReleaseReferences", "guide_end_percent"):
        ("ARM", "0.33 on h3_still_to_video_fl2va_midguide_pika, against the node default 1.0: "
                "releases mid-clip 17*m visual guide waypoints after step 1 (b = 0.50) "
                "so composition locks early without freezing motion (2026-11-23, 2026-12-08)."),
    ("MiniMaxH3ReleaseReferences", "end_percent"):
        ("ARM", "0.50 on h3_image_edit_control_vector and h3_r2v_dual_ref_spatial_split_pika, "
                "against the node default 1.0: "
                "releases <Picture N> VAE reference locks mid-denoise "
                "so style/world routing blends naturally while preserving framing and "
                "early subject identity (2026-11-21, 2026-11-26, 2026-12-07)."),
    ("MiniMaxH3ReleaseReferences", "audio_end_percent"):
        ("ARM", "0.60 (h3_config.SOUND_GUIDE_AUDIO_RELEASE_END) on "
                "h3_text_to_video_pika_sound_guide and h3_image_ref_dpad_sound_pika, and "
                "0.33 on 1x BasicGuider h3_text_to_video_pika_sound_cues_1x, "
                "against the node default 1.0: releases the timeline cond_audio islands "
                "mid-denoise so foley timing locks without muting inter-event ambience (2026-11-12, "
                "docs/steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md)."),
    ("MiniMaxH3ReleaseReferences", "video_end_percent"):
        ("ARM", "0.33 (h3_config.DPAD_VIDEO_RELEASE_END / CAMERA_SPLAT_VIDEO_RELEASE_END) on "
                "h3_image_ref_dpad_sound_pika and h3_image_ref_camera_splat_pika, "
                "against the node default 1.0: releases the synthetic <Video 1> "
                "(2D cutout from MiniMaxH3AppendSpriteTrajectory or 2D-Gaussian-splat 3D camera "
                "trajectory from MiniMaxH3AppendCameraTrajectory) after step 1 (the exact b = 0.50 "
                "base flow-time midpoint, sigma_v = 0.9231) while holding <Picture 1> at "
                "end_percent = 1.0 across all 6 steps, unlocking articulated motion and crisp "
                "disocclusion inpainting on steps 2..5 (2026-11-12, 2026-12-09)."),
    ("MiniMaxH3SoundCues", "cues"):
        ("ARM", "'54: hop' (h3_config.DPAD_SOUND_CUES) on h3_image_ref_dpad_sound_pika, "
                "'0.5s: slam' on h3_i2v_pika_moge2_portal_tear, and "
                "'24: thud\\n72: click\\n114: slam' on 1x h3_text_to_video_pika_sound_cues_1x, "
                "anchoring 3f-snapped foley cues on freight elevator / sprite / portal beats, "
                "against the node default 3-event beat sheet ('24: hop\\n54: snap\\n57: slam\\n96: hop') "
                "(2026-11-12, 2026-11-26)."),
    ("MiniMaxH3EditGuider", "scale"):
        ("ARM", "1.6 (h3_config.SOUND_GUIDE_EDIT_GUIDANCE['scale']) on "
                "h3_text_to_video_pika_sound_guide and h3_image_ref_dpad_sound_pika "
                "so the cond_audio keyframe differential locks exact jump/yank timestamps, "
                "1.65 on h3_text_to_video_pika_audio_freeze_spatial_portal for circular "
                "reality-portal replacement over frozen audio, "
                "1.95 on h3_text_to_video_pika_self_mask_speaker_edit_guider for "
                "speaker-spotlight android transformation, "
                "2.0 (h3_config.SPATIAL_PORTAL_EDIT_GUIDANCE['scale']) on the Reality Portal "
                "arms, and 2.2 on h3_spatial_portal_pika_erasure against the node default 1.5 "
                "on the prompt-edit graphs (2026-11-12, 2026-11-26)."),
    ("MiniMaxH3EditGuider", "first_step"):
        ("ARM", "1 on h3_text_to_video_pika_audio_freeze_spatial_portal and "
                "h3_text_to_video_pika_self_mask_speaker_edit_guider so Step 0 establishes "
                "shared choreography and harvests SelfMaskRouter attention maps before "
                "2-pass guidance on steps 1..3, against the node default 0 (2026-11-26)."),
    ("MiniMaxH3EditGuider", "last_step"):
        ("ARM", "3 (h3_config.SOUND_GUIDE_EDIT_GUIDANCE['last_step']) on "
                "h3_text_to_video_pika_sound_guide, h3_image_ref_dpad_sound_pika, "
                "h3_text_to_video_pika_audio_freeze_spatial_portal, and "
                "h3_text_to_video_pika_self_mask_speaker_edit_guider, "
                "matching audio_end_percent = 0.60 on 6-step Pika LCM (steps 0..3 run "
                "2-pass guidance; steps 4..5 run 1-pass [original] for 10 total DiT calls "
                "instead of 12, or 9 calls when first_step=1), against the node default 1000 "
                "on the prompt-edit graphs (2026-11-12, 2026-11-26)."),
    ("MiniMaxH3EditGuider", "streams"):
        ("ARM", "'video_only' (h3_config.SOUND_GUIDE_EDIT_GUIDANCE['streams']) on "
                "h3_text_to_video_pika_sound_guide, h3_image_ref_dpad_sound_pika, "
                "h3_world_targets_genie_pika, h3_text_to_video_pika_audio_freeze_spatial_portal, "
                "and h3_text_to_video_pika_self_mask_speaker_edit_guider, "
                "plus 'independent' on h3_spatial_portal_pika and h3_spatial_portal_pika_erasure, "
                "against the node default 'both': 'video_only' extrapolates the timing/portal delta "
                "into x_video while pinning x_audio strictly to [original] (preserving frozen "
                "audio or native foley without synthetic .wav bleed) (2026-11-12, 2026-11-26, "
                "docs/edit_guidance.md); 'independent' pairs with audio_scale=1.0 "
                "to keep edited audio clean without CFG > 0 dBFS clipping when "
                "visual scale=1.5..2.0."),
    ("MiniMaxH3SpatialDirector", "mode"):
        ("ARM", "'point_targets' on h3_world_targets_genie_pika, against the node "
                "default 'portal_path': switches the Spatial World Director from "
                "interpolated Reality Lens sweeps to clicked (x, y, t) target zones "
                "synchronized with 3f SoundCues and Genie D-Pad sprites (2026-11-15)."),
    ("MiniMaxH3SpatialDirector", "events_json"):
        ("ARM", "3-keyframe 'vertical_split' Noir Split-World Wipe (x = 0.68 -> 0.50 -> 0.30) on "
                "h3_spatial_portal_pika_erasure and custom L->R circular Reality Lens sweep "
                "(x = 0.22 -> 0.50 -> 0.78) on h3_text_to_video_pika_audio_freeze_spatial_portal "
                "against DEFAULT_DIRECTOR_EVENTS_JSON (2026-11-21, 2026-11-26)."),
    ("MiniMaxH3DirectorHUD", "title"):
        ("ARM", "Scene-specific HUD header title on h3_spatial_portal_pika, "
                "h3_spatial_portal_pika_erasure, "
                "h3_world_targets_genie_pika, h3_r2v_spatial_portal_pika, and "
                "h3_i2v_spatial_portal_pika, against the node default "
                "'SPATIAL WORLD DIRECTOR · 2D VELOCITY STEERING' (2026-11-15)."),
    ("MiniMaxH3DirectorHUD", "subtitle"):
        ("ARM", "Scene-specific HUD subtitle pill explaining inside-vs-outside "
                "mask behavior on h3_spatial_portal_pika, "
                "h3_spatial_portal_pika_erasure, "
                "h3_world_targets_genie_pika, h3_r2v_spatial_portal_pika, and "
                "h3_i2v_spatial_portal_pika, against the empty default (2026-11-15)."),
    ("ModelPreviewOverrideKJ", "max_resolution"):
        ("HOUSE", "672 px cap on every h3_preview_* interactive companion graph so step "
                  "previews decode fast via taeh3/taeh3_image without saturating WS payloads, "
                  "against node default 1024 (2026-11-17).", 672),
    ("ModelPreviewOverrideKJ", "tiny_vae"):
        ("ARM", "'taeh3.safetensors' on the 3 daily video preview companions and "
                "'taeh3_image.safetensors' on the 6 still-image preview companions, against "
                "node default 'none' (2026-11-17)."),
    ("ModelPreviewOverrideKJ", "preview_frames"):
        ("ARM", "8 decoded frames per step on the 3 daily video preview companions (vs node "
                "default 1 kept on the 6 still-image companions) so multi-frame motion and cuts "
                "appear mid-sampling (2026-11-17)."),
    ("MiniMaxH3AutoEditPrompt", "concept"):
        ("ARM", "Selects the worked concept card ('cyberpunk_neon_rain') on the two "
                "shipped auto-edit guidance graphs against the node default 'none' (2026-11-19)."),
    ("MiniMaxH3SpatialQueryRouter", "isolation"):
        ("ARM", "Per-arm block-band isolation schedule: 'all_0_49' on "
                "h3_text_to_video_pika_multishot_spatial_cut, "
                "h3_text_to_video_pika_audio_freeze_beat_cut, and "
                "h3_r2v_pika_audio_freeze_beat_cut for zero-bleed 1-frame hard cuts, "
                "and 'mid_20_34' on h3_r2v_midas_walk_spatial_wake_pika so winter/spring geometry "
                "stays grounded while trailing blooms emerge, against default 'early_0_24' (2026-11-26, 2026-12-08)."),
    ("MiniMaxH3SpatialQueryRouter", "audio_zone"):
        ("ARM", "Per-arm 40 Hz audio routing: 'follow_mask' on "
                "h3_text_to_video_pika_multishot_spatial_cut, h3_r2v_midas_walk_spatial_wake_pika, "
                "and h3_i2v_pika_moge2_portal_tear, and "
                "'binaural_split' on h3_text_to_video_pika_binaural_dialogue_split and "
                "h3_r2v_dual_ref_spatial_split_pika, against default 'base' (2026-11-26, 2026-12-07)."),
    ("MiniMaxH3SpatialQueryRouter", "x_start"):
        ("ARM", "0.0 on mask-driven full-canvas spatial workflows "
                "(h3_text_to_video_pika_multishot_spatial_cut, "
                "h3_text_to_video_pika_audio_freeze_beat_cut, "
                "h3_r2v_pika_audio_freeze_beat_cut, "
                "h3_r2v_midas_walk_spatial_wake_pika, and "
                "h3_i2v_pika_moge2_portal_tear) "
                "where connected MASK overrides box bounds, against default 0.5 (2026-11-26, 2026-12-08)."),
    ("MiniMaxH3SpatialDirector", "invert_mask"):
        ("ARM", "True on h3_r2v_midas_walk_spatial_wake_pika so left-of-wipe pixels (the "
                "tortoise's trailing wake) activate Region Spring Bloom (1.0) while ahead-of-wipe "
                "pixels stay in Base Winter (0.0), against default False (2026-11-26)."),
    ("MiniMaxH3AppendSpriteTrajectory", "keyframes"):
        ("ARM", "Continuous 141f left-to-right walk ('0: x=0.14, y=0.74 -> 140: x=0.86, y=0.74') "
                "on h3_r2v_midas_walk_spatial_wake_pika against the hop-backtrack node default (2026-11-26)."),
    ("MiniMaxH3AppendSpriteTrajectory", "sprite_scale"):
        ("ARM", "0.25 foreground tortoise framing scale on h3_r2v_midas_walk_spatial_wake_pika "
                "against node default 0.31 (2026-11-26)."),
    ("MiniMaxH3SelfMaskRouter", "mask_source"):
        ("ARM", "'right_speaker' on h3_text_to_video_pika_self_mask_speaker_edit_guider "
                "and 'audio_transients' on h3_text_to_video_pika_self_mask_audio_transients "
                "against node default 'text_phrase' (2026-11-26)."),
    ("MiniMaxH3SelfMaskRouter", "target_phrase"):
        ("ARM", "'bread' on workflows/image/h3_image_t2i_self_mask_router for zero-coordinate "
                "centerpiece self-masking, against empty default (2026-11-26)."),
    ("MiniMaxH3SelfMaskRouter", "threshold_z"):
        ("ARM", "1.45 on h3_text_to_video_pika_self_mask_speaker_edit_guider to focus speaker "
                "attribution before dilation, and 2.2 on h3_text_to_video_pika_self_mask_audio_transients "
                "for thunderclap onset bursts, against node default 1.35 (2026-11-27)."),
    ("MiniMaxH3SelfMaskRouter", "dilation_passes"):
        ("ARM", "1 on h3_text_to_video_pika_self_mask_speaker_edit_guider so the SelfMask -> "
                "2x EditGuider mask includes head/collar silhouette margin, against node default 0 (2026-11-26)."),
    ("MiniMaxH3SelfMaskRouter", "isolation"):
        ("ARM", "'mid_20_34_shield' on workflows/image/h3_image_t2i_self_mask_router and "
                "'all_0_49' on h3_text_to_video_pika_self_mask_audio_transients so "
                "emerald crystal replacement and thunderclap lightning bursts stay surgical, "
                "against node default 'early_0_24_shield' (2026-11-26)."),
    ("MiniMaxH3SelfMaskRouter", "replay_step0"):
        ("ARM", "True (1.17x mode) on workflows/image/h3_image_t2i_self_mask_router so dominant "
                "bread loaves crystallize completely into emerald quartz geodes on Step 0, "
                "against node default False (2026-11-26)."),
    ("MiniMaxH3SelfMaskRouter", "contrast_phrase"):
        ("ARM", "'man, yellow, raincoat' on h3_text_to_video_pika_self_mask_contrastive_edit_guider "
                "for two-stage bystander exclusion, against empty default (2026-12-01)."),
    ("MiniMaxH3QueryRouter", "aud_to_vid_gain"):
        ("ARM", "0.0 on h3_text_to_video_pika_query_router_lipsync to seal visual ambience bleed "
                "under Track C2 preserve_lip_sync firewall, against node default 1.0 (2026-12-06)."),
    ("MiniMaxH3QueryRouter", "aud_to_vid_mode"):
        ("ARM", "'preserve_lip_sync' on h3_text_to_video_pika_query_router_lipsync to keep the 10 "
                "verified kinematic lip-sync/foley heads open, against node default 'uniform' (2026-12-06)."),
    ("MiniMaxH3ClauseVolume", "target_phrases"):
        ("ARM", "Kyoto rain clause lines on h3_text_to_video_pika_clause_volume against empty default (2026-12-01)."),
    ("MiniMaxH3ClauseVolume", "video_gain"):
        ("ARM", "4.0 on h3_text_to_video_pika_clause_volume to intensify rain visually, against node default 1.0 (2026-12-01)."),
    ("MiniMaxH3ClauseVolume", "audio_gain"):
        ("ARM", "4.0 on h3_text_to_video_pika_clause_volume to intensify rain acoustically, against node default 1.0 (2026-12-01)."),
    ("MiniMaxH3ArticulationRouter", "mode"):
        ("ARM", "'mute_articulation' on h3_text_to_video_pika_audio_freeze_articulation "
                "(verified anti-lip-flap mode; boost_articulation parked 2026-12-05), against node default 'preserve_articulation' (2026-12-06)."),
    ("MiniMaxH3HiddenPreamble", "preamble"):
        ("ARM", "Invisible art-direction brief on h3_image_hidden_preamble and "
                "h3_text_to_video_pika_hidden_preamble, against empty default (2026-12-06)."),
    ("MiniMaxH3EmptyLatent", "mode"):
        ("ARM", "'av' on h3_text_to_video_pika_hidden_preamble for joint audio-video latent, "
                "against node default 'image' (2026-12-06)."),
    ("MiniMaxH3EmptyLatent", "length"):
        ("ARM", "1 on h3_image_hidden_preamble (ignored in mode='image'), against node default 90 (2026-12-06)."),
    ("MiniMaxH3DepthBeatMask", "mode"):
        ("ARM", "'depth_band_on_beat' on h3_i2v_pika_moge2_portal_tear to mask the far wall depth "
                "band starting at the 0.5s portal-tear beat, and 'audio_beat_cut' on "
                "h3_text_to_video_pika_multishot_spatial_cut, h3_text_to_video_pika_audio_freeze_beat_cut, "
                "and h3_r2v_pika_audio_freeze_beat_cut for resolution-linked hard cuts at f85, "
                "against node default 'depth_band' (2026-11-27, 2026-12-08)."),
    ("MiniMaxH3DepthBeatMask", "beat_timing"):
        ("ARM", "'manual_frame' on h3_i2v_pika_moge2_portal_tear (cut_frame=12 matching 0.5s slam), "
                "h3_text_to_video_pika_multishot_spatial_cut (cut_frame=85), "
                "h3_text_to_video_pika_audio_freeze_beat_cut, and h3_r2v_pika_audio_freeze_beat_cut "
                "(deterministic f85 downbeat with audio wired for 1-click auto_from_audio), "
                "against node default 'auto_from_audio' (2026-11-27, 2026-12-08)."),
    ("MiniMaxH3DepthBeatMask", "cut_frame"):
        ("ARM", "12 (0.50 s at 24 fps) on h3_i2v_pika_moge2_portal_tear matching the `0.5s: slam` "
                "SoundCue, against node default 85 (2026-11-26)."),
    ("SplitSigmas", "step"):
        ("ARM", "the Stage-1 -> Stage-2 unfreeze step (h3_config.DUAL_CHANNEL_COVER_DEFAULTS['unfreeze_step']) "
                "on h3_ref2v_dual_channel_cover, against the node default 0 (2026-12-02)."),
    ("MiniMaxH3DecodeAudio", "level"):
        ("HOUSE", "'clip_guard' on shipped graphs carrying MiniMaxH3DecodeAudio so peaks above 0 dBFS "
                  "are attenuated cleanly at unity gain without altering well-formed audio, against "
                  "the node default 'raw' (2026-12-02).",
         "clip_guard"),
    ("TrimAudioDuration", "duration"):
        ("ARM", "per-slot five-clock reference durations (4.5s <Audio 1>, 8.0s <Audio 2>, 2.5s <Audio 3> = "
                "15.0s <= 15.0s budget, each <= target 8.0s) on h3_ref2v_3ref_cover_2pass, against node "
                "default 60.0 (2026-12-03)."),
    ("MiniMaxH3AudioRefRouter", "melody_source"):
        ("ARM", "'ref_audio_2' (<Audio 2> native t<0 melody scaffold) on h3_ref2v_3ref_cover_2pass, "
                "against node default 'cond_audio' (2026-12-03)."),
    ("MiniMaxH3AudioRefRouter", "split_block"):
        ("ARM", "38 (h3_config.THREE_REF_COVER_DEFAULTS['split_block'], matching Regime B split boundary "
                "if gains are later raised off 1.0) on h3_ref2v_3ref_cover_2pass, against node default 24 (2026-12-03)."),
    ("MiniMaxH3AudioRefRouter", "melody_gain_late"):
        ("ARM", "1.0 (Regime A release-only identity gain on isolated vocal <Audio 2>) on "
                "h3_ref2v_3ref_cover_2pass, against node default 0.0 (2026-12-03)."),
    ("MiniMaxH3AudioRefRouter", "timbre_gain_late"):
        ("ARM", "1.0 (Regime A release-only identity gain so <Audio 1> does not over-boost) on "
                "h3_ref2v_3ref_cover_2pass, against node default 2.0 (2026-12-03)."),
    ("MiniMaxH3AudioRefRouter", "melody_end_percent"):
        ("ARM", "0.40 (midpoint scaffold release dropping only <Audio 2> while keeping <Audio 1> and "
                "<Audio 3> through step 28) on h3_ref2v_3ref_cover_2pass, against node default 0.50 (2026-12-03)."),
    ("MiniMaxH3AudioRefRouter", "end_percent"):
        ("ARM", "0.40 (Regime A release-only window matching melody_end_percent) on "
                "h3_ref2v_3ref_cover_2pass, against node default 1.0 (2026-12-03)."),
    ("MiniMaxH3SteerEncoder", "vector"):
        ("ARM", "the bank vector each mid-layer steer graph demonstrates, against the node "
                "default 'none', which passes the encoder through unchanged: a steer graph has "
                "to name one vector to steer at all. 'claymation_stopmotion' on the t2v and "
                "image t2i graphs, 'cyberpunk_neon_rain' on the ref+text graph, each named by "
                "its catalog entry (`midlayer_steer=dict(vector=...)`, d542972a, 2026-12-09)."),
    ("MiniMaxH3AppendCameraTrajectory", "preset"):
        ("ARM", "'custom_keyframes' on `h3_video_extract_camera_transfer_pika`, against the node "
                "default 'orbit_right': the graph wires the keyframes MiniMaxH3ExtractCameraTrajectory "
                "recovers from the source video into `keyframes`, and only this preset reads them "
                "(`build_workflows.py`, `has_extract_cam`, 350c11c0, 2026-12-09)."),
    ("MiniMaxH3AppendCameraTrajectory", "fov_mode"):
        ("ARM", "'custom' on the same graph, against the node default 'cinema_50': `fov_x_deg` is "
                "wired from the extractor's recovered field of view, and only 'custom' reads it."),
    ("MiniMaxH3PromptExpander", "thinking"):
        ("HOUSE", "'on' on the three prompt-expander graphs, against the node default 'model "
                  "default': the owner's call (2026-12-12) is that these graphs send thinking, and "
                  "take the effort from the selected heylook preset (`reasoning_effort` stays at "
                  "the node default '', so it is not a deviation). "
                  "`build_workflows.py::_wire_prompt_expander`.",
         "on"),
    ("MiniMaxH3AutoEditPrompt", "thinking"):
        ("HOUSE", "'on' on the two auto-edit guidance graphs, same call and same split as the "
                  "prompt expander above: thinking sent, effort from the heylook preset.",
         "on"),
    ("MiniMaxH3EncodeImageReferences", "codec_pruning"):
        ("ARM", "'default' on `h3_image_edit_pruned`, against node default 'off': "
                "opt-in training-free CodecOPSD pruning graph (`build_workflows.py`, "
                "1ff3aeeb, 2026-12-16)."),
    ("MiniMaxH3ReferenceConditioning", "codec_pruning"):
        ("ARM", "'default' on `h3_ref_video_motion_pruned`, against node default 'off': "
                "opt-in training-free CodecOPSD pruning graph (`build_workflows.py`, "
                "1ff3aeeb, 2026-12-16)."),
}

#: **There is deliberately no exception table here.** One was written on
#: 2026-08-31 holding the two `turbo_4step_768p` stems, whose `_4step` named
#: the LoRA file while the graphs ran `TURBO_768P_STEPS` = 6. The owner
#: refused it: a stem saying `_Nstep` names the evaluations the graph
#: denoises, full stop, and the two graphs were removed instead.
#:
#: The history is worth keeping because it shows the exception would have
#: been a lie. Those stems were ACCURATE when written --
#: `bench/results/2026-08-20_power_limit_pair_verdict.json` describes that
#: graph as "4 steps" -- and went stale on 2026-08-23 when the recipe moved
#: to six. So the rationale the table would have carried ("the 4step names
#: the LoRA") was a post-hoc reading of ordinary drift. An exception
#: mechanism here would have made every future rename optional.

_STEP_NODES = ("BasicScheduler",)


def object_info(url: str | None, cached: str | None) -> dict | None:
    if cached:
        return json.loads(Path(cached).read_text())
    try:
        with urllib.request.urlopen(f"{url}/object_info", timeout=60) as fh:
            return json.load(fh)
    except Exception:
        return None


def _entry(spec: dict, key: str):
    """One input declaration out of a node spec OR a DynamicCombo option.

    **Both spellings, and that is not defensive padding.** A node spec nests
    its sections under `"input"`; a DynamicCombo option nests its own under
    `"inputs"`. A first version read only `"input"`, so every sub-input
    resolved to "no declared default" and dropped silently into the ungradeable
    bucket -- the check reported them in its count and graded none of them.
    Found by a red proof that expected `dit_short_edge` 2048 -> 512 to go red
    and got green; nothing about the output said anything was wrong.
    """
    for holder in ("input", "inputs"):
        section_map = spec.get(holder)
        if not isinstance(section_map, dict):
            continue
        for section in ("required", "optional"):
            entry = (section_map.get(section) or {}).get(key)
            if entry is not None:
                return entry
    return None


def _default_of_entry(entry):
    """`(True, value)` for a plain input declaration.

    A combo's first option IS its default -- ComfyUI selects it when a prompt
    omits the key -- so it counts, which is what makes `format` and
    `video_policy` gradeable at all.
    """
    if isinstance(entry, list) and len(entry) > 1 and isinstance(entry[1], dict) \
            and "default" in entry[1]:
        return (True, entry[1]["default"])
    if isinstance(entry, list) and entry and isinstance(entry[0], list):
        return (True, entry[0][0] if entry[0] else None)
    return (False, None)


def declared_default(oi: dict, cls: str, key: str, node_inputs: dict | None = None):
    """`(True, value)` when the node declares a default for this input.

    **DynamicCombo inputs are resolved, not skipped, and that is the whole
    reason this function is not three lines.** A `COMFY_DYNAMICCOMBO_V3` input
    carries its options inline and each option brings its own sub-inputs, which
    a graph writes as `parent.child`. A first version treated both as
    "no declared default" and reported 23 ungradeable inputs -- and they were
    not a random 23. They were `qwen_view`/`qwen_short_edge`,
    `size_policy`/`allow_upscale`/`dit_short_edge`, `MiniMaxH3Resolution.shape`
    and the old Sol node's `selection`/`tau`: precisely the knobs `CLAUDE.md`
    spends the most words warning about. A check blind to exactly the inputs
    with the worst history is worse than no check, because its green reads as
    coverage.

    The parent's default is its FIRST option's key. A sub-input's default comes
    from the option the graph actually CHOSE, which is why `node_inputs` is
    needed: `dit_short_edge` exists only under `max`, and grading it against
    `match`'s (absent) declaration would be grading a different input.
    """
    spec = oi.get(cls)
    if not spec:
        return (False, None)

    if "." in key:
        parent, child = key.split(".", 1)
        pentry = _entry(spec, parent)
        if not (isinstance(pentry, list) and pentry and pentry[0] == "COMFY_DYNAMICCOMBO_V3"):
            return (False, None)
        options = (pentry[1] or {}).get("options") or []
        chosen = (node_inputs or {}).get(parent)
        if chosen is None and options:
            chosen = options[0].get("key")
        for opt in options:
            if opt.get("key") != chosen:
                continue
            centry = _entry(opt, child)
            return _default_of_entry(centry) if centry is not None else (False, None)
        return (False, None)

    entry = _entry(spec, key)
    if entry is None:
        return (False, None)
    if isinstance(entry, list) and entry and entry[0] == "COMFY_DYNAMICCOMBO_V3":
        options = (entry[1] or {}).get("options") or []
        return (True, options[0].get("key")) if options else (False, None)
    return _default_of_entry(entry)


def graph_step_count(graph: dict):
    """Evaluations this graph runs, resolved through a PrimitiveInt link."""
    prim = {nid: n.get("inputs", {}).get("value")
            for nid, n in graph.items() if n.get("class_type") == "PrimitiveInt"}
    # An audio-only refine pass's scheduler counts extra audio steps, not the
    # evaluations the stem names (h3_config.refine_scheduler_ids).
    skip = h3_config.refine_scheduler_ids(graph)
    for nid, node in graph.items():
        if nid in skip or node.get("class_type") not in _STEP_NODES:
            continue
        raw = node.get("inputs", {}).get("steps")
        val = prim.get(raw[0]) if isinstance(raw, list) else raw
        if val:
            return int(val)
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--object-info", help="cached /object_info JSON instead of --url")
    args = ap.parse_args(argv)

    oi = object_info(args.url, args.object_info)
    if oi is None:
        print("DID NOT RUN: no reachable /object_info. Start ComfyUI, or pass\n"
              "--object-info with a saved copy. Nothing was validated, which is\n"
              "not the same as passing.")
        return 2

    paths = [p for p in h3_config.graph_paths(_REPO / "workflows")
             if str(p).endswith("_api.json")]
    if not paths:
        print("DID NOT RUN: no API graphs found through h3_config.graph_paths.")
        return 2

    undeclared: dict[tuple[str, str], list] = {}
    seen_deviating: set[tuple[str, str]] = set()
    stem_bad: list[str] = []
    house_bad: list[str] = []
    no_default: set[tuple[str, str]] = set()
    unknown_classes: dict[str, str] = {}
    checked = 0

    for path in paths:
        graph = json.loads(Path(path).read_text())
        stem = Path(path).name[: -len("_api.json")]

        m = re.search(r"_(\d+)step", stem)
        if m:
            got = graph_step_count(graph)
            if got is not None and got != int(m.group(1)):
                stem_bad.append(f"{stem}: stem says {m.group(1)} step(s), graph runs {got}")

        for node in graph.values():
            cls = node.get("class_type", "")
            if cls not in oi:
                unknown_classes.setdefault(cls, stem)
            for key, val in node.get("inputs", {}).items():
                if isinstance(val, list) or key in IDENTITY:
                    continue
                has, default = declared_default(oi, cls, key,
                                                node.get("inputs", {}))
                if not has:
                    no_default.add((cls, key))
                    continue
                checked += 1
                if val == default:
                    continue
                seen_deviating.add((cls, key))
                if (cls, key) not in DECLARED:
                    undeclared.setdefault((cls, key), []).append((stem, val, default))

    # A HOUSE widget is single-valued by declaration, so every graph carrying
    # it is graded against the pinned value -- including graphs where it equals
    # the node default and therefore never entered `seen_deviating`.
    for path in paths:
        graph = json.loads(Path(path).read_text())
        stem = Path(path).name[: -len("_api.json")]
        for node in graph.values():
            cls = node.get("class_type", "")
            for key, val in node.get("inputs", {}).items():
                if isinstance(val, list) or key in IDENTITY:
                    continue
                row = DECLARED.get((cls, key))
                if not row or row[0] != "HOUSE" or len(row) < 3:
                    continue
                if val != row[2]:
                    house_bad.append(
                        f"{stem}: {cls}.{key} is {val!r}, the declared house "
                        f"value is {row[2]!r}")

    # **A class the schema does not know grades nothing, silently**: every one
    # of its widgets lands in "no declared default". That is what a server
    # running older code than the graphs looks like (the Sol node's rename to
    # MiniMaxH3Sol on 2026-09-27 against a server still loading
    # MiniMaxH3SolAttn), so it is reported as not run, never as a pass.
    if unknown_classes:
        print("DID NOT RUN: the schema source does not know "
              f"{len(unknown_classes)} class(es) the graphs wire, so none of their "
              "widgets were graded. Is the server running this checkout's code?")
        for cls, stem in sorted(unknown_classes.items()):
            print(f"      {cls} (e.g. {stem})")
        return 2

    missing_value = sorted(k for k, r in DECLARED.items()
                           if r[0] == "HOUSE" and len(r) < 3)
    stale = sorted(set(DECLARED) - seen_deviating)
    unrecorded = sorted(k for k, row in DECLARED.items() if row[0] == "UNRECORDED")

    print(f"{len(paths)} API graph(s), {checked} gradeable widget value(s) against "
          f"the live schema")
    print(f"  declared deviations exercised : {len(seen_deviating & set(DECLARED))}"
          f" of {len(DECLARED)}")
    print(f"  inputs the node declares no default for (ungradeable): {len(no_default)}")
    if unrecorded:
        print(f"  UNRECORDED reasons, disclosed rather than invented: {len(unrecorded)}")
        for cls, key in unrecorded:
            print(f"      {cls}.{key} -- {DECLARED[(cls, key)][1]}")

    if not undeclared and not stale and not stem_bad and not house_bad \
            and not missing_value:
        print("\nok -- every deviation from a node default is declared with a reason")
        return 0

    for (cls, key), rows in sorted(undeclared.items()):
        stems = sorted({r[0] for r in rows})
        val, default = rows[0][1], rows[0][2]
        print(f"\nFAIL  undeclared deviation: {cls}.{key}")
        print(f"      graphs carry {val!r}, the node's default is {default!r}")
        print(f"      {len(stems)} graph(s), e.g. {stems[0]}")
        print(f"      Add a row to DECLARED naming the KIND and why, or change "
              f"the generator so the graphs stop deviating.")
    for cls, key in stale:
        print(f"\nFAIL  stale DECLARED row: {cls}.{key} no longer deviates in any "
              f"graph.\n      The row now claims a deviation that is not there. "
              f"Delete it.")
    for line in house_bad:
        print(f"\nFAIL  HOUSE value moved: {line}\n      A HOUSE row pins one "
              f"value for every graph. Change it back, or if the graph is right, "
              f"the row is wrong.")
    for cls, key in missing_value:
        print(f"\nFAIL  HOUSE row without a pinned value: {cls}.{key}\n      "
              f"A HOUSE deviation is single-valued by declaration, so the row "
              f"must carry it as a third element. Use ARM if it legitimately "
              f"varies.")
    for line in stem_bad:
        print(f"\nFAIL  stem/step mismatch: {line}\n      Rename the graph so the "
              f"stem names the evaluations it denoises, or remove it. There is no "
              f"exception table; see the note above _STEP_NODES for why.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
