"""Declarative catalog of shipped H3 ComfyUI API workflows for `workflows/build_workflows.py`."""

from __future__ import annotations

import json
from typing import Any


def build_catalog(bw: Any) -> tuple[tuple[str, str, str, str | None, dict[str, Any], str], ...]:
    """Return the complete ordered tuple of `(fname, label, task, prompt, extra, note)` specs."""
    AUDIO_TRANSIENTS_ISOLATION = bw.AUDIO_TRANSIENTS_ISOLATION
    AUDIO_TRANSIENTS_STUDY_BASE_PROMPT = bw.AUDIO_TRANSIENTS_STUDY_BASE_PROMPT
    AUDIO_TRANSIENTS_STUDY_REGION_PROMPT = bw.AUDIO_TRANSIENTS_STUDY_REGION_PROMPT
    BEAT_CUT_ISOLATION = bw.BEAT_CUT_ISOLATION
    ACTIONMESH_4D_ORBIT_PROMPT = bw.ACTIONMESH_4D_ORBIT_PROMPT
    CACHE_NODE = bw.CACHE_NODE
    FORECAST_CACHE_NODE = bw.FORECAST_CACHE_NODE
    CAMERA_SPLAT_REF2V_PROMPT = bw.CAMERA_SPLAT_REF2V_PROMPT
    CAMERA_SPLAT_REF_IMAGES = bw.CAMERA_SPLAT_REF_IMAGES
    CAMERA_SPLAT_VIDEO_RELEASE_END = bw.CAMERA_SPLAT_VIDEO_RELEASE_END
    CAPTURE_REF_IMAGES = bw.CAPTURE_REF_IMAGES
    DAILY_GRAPHS = bw.DAILY_GRAPHS
    DIALOGUE_REF2V_PROMPT = bw.DIALOGUE_REF2V_PROMPT
    DIALOGUE_REF_IMAGES = bw.DIALOGUE_REF_IMAGES
    DIALOGUE_T2V_PROMPT = bw.DIALOGUE_T2V_PROMPT
    DPAD_SOUND_CUES = bw.DPAD_SOUND_CUES
    DPAD_SOUND_REF2V_PROMPT = bw.DPAD_SOUND_REF2V_PROMPT
    DPAD_SOUND_REF_IMAGES = bw.DPAD_SOUND_REF_IMAGES
    DPAD_VIDEO_RELEASE_END = bw.DPAD_VIDEO_RELEASE_END
    DUAL_CHANNEL_COVER_DEFAULTS = bw.DUAL_CHANNEL_COVER_DEFAULTS
    DUAL_CHANNEL_COVER_REF2V_PROMPT = bw.DUAL_CHANNEL_COVER_REF2V_PROMPT
    DUAL_REF_SPLIT_LEFT_PROMPT = bw.DUAL_REF_SPLIT_LEFT_PROMPT
    DUAL_REF_SPLIT_RIGHT_PROMPT = bw.DUAL_REF_SPLIT_RIGHT_PROMPT
    FL2V_CANVAS = bw.FL2V_CANVAS
    H3_IMAGE_CYBER_CLOCKMAKER_PROMPT = bw.H3_IMAGE_CYBER_CLOCKMAKER_PROMPT
    H3_IMAGE_EDIT_INSTRUCTION = bw.H3_IMAGE_EDIT_INSTRUCTION
    H3_IMAGE_EDIT_PROMPT = bw.H3_IMAGE_EDIT_PROMPT
    H3_IMAGE_EMERALD_GEODE_PROMPT = bw.H3_IMAGE_EMERALD_GEODE_PROMPT
    H3_IMAGE_HIDDEN_PREAMBLE_BRIEF = bw.H3_IMAGE_HIDDEN_PREAMBLE_BRIEF
    H3_IMAGE_HIDDEN_PREAMBLE_PROMPT = bw.H3_IMAGE_HIDDEN_PREAMBLE_PROMPT
    H3_IMAGE_LENS = bw.H3_IMAGE_LENS
    H3_IMAGE_LENS_BLEND_THOUGHT_A = bw.H3_IMAGE_LENS_BLEND_THOUGHT_A
    H3_IMAGE_LENS_BLEND_THOUGHT_B = bw.H3_IMAGE_LENS_BLEND_THOUGHT_B
    H3_IMAGE_LENS_SEED = bw.H3_IMAGE_LENS_SEED
    H3_IMAGE_LENS_THOUGHT = bw.H3_IMAGE_LENS_THOUGHT
    H3_IMAGE_MIN_GENERATION_MEGAPIXELS = bw.H3_IMAGE_MIN_GENERATION_MEGAPIXELS
    H3_IMAGE_T2I_INSTRUCTION = bw.H3_IMAGE_T2I_INSTRUCTION
    H3_IMAGE_T2I_PROMPT = bw.H3_IMAGE_T2I_PROMPT
    H3_IMAGE_VINTAGE_CLOCKMAKER_PROMPT = bw.H3_IMAGE_VINTAGE_CLOCKMAKER_PROMPT
    H3_VIDEO_HIDDEN_PREAMBLE_BRIEF = bw.H3_VIDEO_HIDDEN_PREAMBLE_BRIEF
    LONG_LENGTH = bw.LONG_LENGTH
    LONG_T2V_PROMPT = bw.LONG_T2V_PROMPT
    LONG_WINDOW = bw.LONG_WINDOW
    MARKET_REF2V_PROMPT = bw.MARKET_REF2V_PROMPT
    MARKET_REF_IMAGES = bw.MARKET_REF_IMAGES
    MASKED_MOTION_SOURCE = bw.MASKED_MOTION_SOURCE
    MASKED_MOTION_STEPS = bw.MASKED_MOTION_STEPS
    MASKED_PROMPT = bw.MASKED_PROMPT
    MASKED_UPPER_PARTS = bw.MASKED_UPPER_PARTS
    MASKED_UPPER_PROMPT = bw.MASKED_UPPER_PROMPT
    MASKED_UPPER_SOURCE = bw.MASKED_UPPER_SOURCE
    MIDAS_WALK_SPRING_REF2V_PROMPT = bw.MIDAS_WALK_SPRING_REF2V_PROMPT
    MIDAS_WALK_WINTER_REF2V_PROMPT = bw.MIDAS_WALK_WINTER_REF2V_PROMPT
    MID_GUIDE_RELEASE_END = bw.MID_GUIDE_RELEASE_END
    MODELS = bw.MODELS
    MV_REF2V_BEATDROP_PROMPT = bw.MV_REF2V_BEATDROP_PROMPT
    MV_REF2V_FREEZE_BASE_PROMPT = bw.MV_REF2V_FREEZE_BASE_PROMPT
    MV_VIOLIN_BEATDROP_PROMPT = bw.MV_VIOLIN_BEATDROP_PROMPT
    MV_VIOLIN_FREEZE_BASE_PROMPT = bw.MV_VIOLIN_FREEZE_BASE_PROMPT
    PIKA_FL2VA_SVD995_LORA = bw.PIKA_FL2VA_SVD995_LORA
    PIKA_IMAGE_EDIT_PROMPT = bw.PIKA_IMAGE_EDIT_PROMPT
    PIKA_IMAGE_T2I_PROMPT = bw.PIKA_IMAGE_T2I_PROMPT
    PIKA_MANUAL_SIGMAS = bw.PIKA_MANUAL_SIGMAS
    PIKA_REF2VA_SVD995_LORA = bw.PIKA_REF2VA_SVD995_LORA
    PIKA_REF_SIZE_POLICY = bw.PIKA_REF_SIZE_POLICY
    PIKA_REF_UPSCALE = bw.PIKA_REF_UPSCALE
    PIKA_SAMPLER = bw.PIKA_SAMPLER
    PIKA_STEPS = bw.PIKA_STEPS
    PIKA_STILL_EDIT_PROMPT = bw.PIKA_STILL_EDIT_PROMPT
    PIKA_STRENGTH = bw.PIKA_STRENGTH
    PIKA_DEFAULTS = dict(steps=PIKA_STEPS, sampler_name=PIKA_SAMPLER)
    PLACEHOLDER_IMAGE_A = bw.PLACEHOLDER_IMAGE_A
    PLACEHOLDER_IMAGE_B = bw.PLACEHOLDER_IMAGE_B
    PORTAL_TEAR_ROOM_BASE_I2V_PROMPT = bw.PORTAL_TEAR_ROOM_BASE_I2V_PROMPT
    PORTAL_TEAR_ROOM_RIFT_I2V_PROMPT = bw.PORTAL_TEAR_ROOM_RIFT_I2V_PROMPT
    REFVIEW2_SCENES = bw.REFVIEW2_SCENES
    REF_VIDEO_BUDGET = bw.REF_VIDEO_BUDGET
    SCENE_REF_IMAGES = bw.SCENE_REF_IMAGES
    SELF_MASK_CONTRASTIVE_COURTYARD_PROMPT = bw.SELF_MASK_CONTRASTIVE_COURTYARD_PROMPT
    SELF_MASK_REPLAY_ISOLATION = bw.SELF_MASK_REPLAY_ISOLATION
    SOUND_CUES_AUDIO_RELEASE_END = bw.SOUND_CUES_AUDIO_RELEASE_END
    SOUND_GUIDE_AUDIO_RELEASE_END = bw.SOUND_GUIDE_AUDIO_RELEASE_END
    SOUND_GUIDE_EDIT_GUIDANCE = bw.SOUND_GUIDE_EDIT_GUIDANCE
    SOUND_GUIDE_ISLANDS = bw.SOUND_GUIDE_ISLANDS
    SOUND_GUIDE_T2V_PROMPT = bw.SOUND_GUIDE_T2V_PROMPT
    SPATIAL_BINAURAL_FERRY_PROMPT = bw.SPATIAL_BINAURAL_FERRY_PROMPT
    SPATIAL_BINAURAL_STAIRWELL_PROMPT = bw.SPATIAL_BINAURAL_STAIRWELL_PROMPT
    SPATIAL_PORTAL_EDIT_GUIDANCE = bw.SPATIAL_PORTAL_EDIT_GUIDANCE
    SPATIAL_PORTAL_I2V_PROMPT = bw.SPATIAL_PORTAL_I2V_PROMPT
    SPATIAL_PORTAL_REF2V_PROMPT = bw.SPATIAL_PORTAL_REF2V_PROMPT
    SPATIAL_PORTAL_REF_IMAGES = bw.SPATIAL_PORTAL_REF_IMAGES
    SPATIAL_PORTAL_T2V_PROMPT = bw.SPATIAL_PORTAL_T2V_PROMPT
    THREE_REF_COVER_DEFAULTS = bw.THREE_REF_COVER_DEFAULTS
    THREE_REF_COVER_PASS1_PROMPT = bw.THREE_REF_COVER_PASS1_PROMPT
    THREE_REF_COVER_REF2V_PROMPT = bw.THREE_REF_COVER_REF2V_PROMPT
    WORLD_TARGETS_EDIT_GUIDANCE = bw.WORLD_TARGETS_EDIT_GUIDANCE
    WORLD_TARGETS_REF2V_PROMPT = bw.WORLD_TARGETS_REF2V_PROMPT
    _bank_prompt = bw._bank_prompt
    _edit_guidance_text = bw._edit_guidance_text
    _ref_prompt = bw._ref_prompt
    fl2v_prompt = bw.fl2v_prompt
    _CODEC_PRUNE_VIDEO = dict(mode="default", vlm_drop=True, prune_backend="pytorch")
    _CODEC_PRUNE_IMAGE = dict(mode="default", vlm_drop=True, prune_backend="pytorch", keep_slots="")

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
        ("h3_text_to_video.json", "t2v", "t2v", LONG_T2V_PROMPT,
         dict(forecast_cache=FORECAST_CACHE_NODE),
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
         dict(freeze_audio=True, length=LONG_WINDOW, out_prefix="Video/h3_t2v_audio_freeze"),
         "text + a frozen audio track -> video, the track muxed as given"),
        # First-frame twin (plan step 5): the same node on the i2v chain, so
        # a window can be anchored on a frame. Canvas from the keyframe as
        # the shipped i2v graph does.
        ("h3_first_frame_to_video_audio_freeze.json", "i2v-audio-freeze", "i2v", None,
         dict(freeze_audio=True, length=LONG_WINDOW, out_prefix="Video/h3_i2v_audio_freeze"),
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
        ("h3_image_ref_plus_text_to_video.json", "r2v", "r2v", _ref_prompt(images=True),
         dict(forecast_cache=FORECAST_CACHE_NODE),
         "reference image(s) + text -> video + audio"),
        ("h3_first_frame_to_video.json", "i2v", "i2v", None,
         dict(forecast_cache=FORECAST_CACHE_NODE),
         "first frame + text -> video + audio (the conditioner takes its canvas from the keyframe)"),

        # fl2va: the same node, the same task string, one more LoadImage.
        # `last_frame` is what separates them, which is why the task stays
        # "i2v" -- inventing a fourth task value would fork the geometry and
        # canvas logic that both modes share exactly.
        ("h3_first_last_frame_to_video.json", "fl2v", "i2v", None,
         dict(last_frame=True, forecast_cache=FORECAST_CACHE_NODE, out_prefix="Video/h3_fl2v", **FL2V_CANVAS),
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
         dict(last_frame=True, first_frame=False, forecast_cache=FORECAST_CACHE_NODE,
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
         dict(**REF_VIDEO_BUDGET, ref_video=True, codec_pruning=_CODEC_PRUNE_VIDEO,
              forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_video"),
         "images + reference video + its soundtrack -> video + audio (training-free CodecOPSD pruning)"),

        ("h3_ref_video_only.json", "r2v-video-only", "r2v",
         _ref_prompt(images=False, video=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_video_audio=False, ref_images_on=False,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_video_only"),
         "reference video only, silent clip (training-free CodecOPSD pruning)"),

        ("h3_ref_video_audio.json", "r2v-video-audio", "r2v",
         _ref_prompt(images=False, video=True, video_audio=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_images_on=False,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_video_audio"),
         "reference video + its soundtrack, no images (training-free CodecOPSD pruning)"),

        ("h3_ref_image_audio.json", "r2v-image-audio", "r2v",
         _ref_prompt(images=True, audio=True),
         dict(ref_audio=True, length=LONG_WINDOW, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_image_audio"),
         "reference images + standalone audio"),

        ("h3_ref_image_video_audio.json", "r2v-all", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True, audio=True),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_audio=True,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_all"),
         "images + video + its soundtrack + standalone audio (training-free CodecOPSD pruning)"),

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
         # Every block dense on the kitchen backend, with the Sol node there to
         # record: `h3_capture.seam_begin` takes each call Sol's override
         # receives, so a graph with no Sol node captures nothing. Dense
         # throughout, because the analysis assumes a dense trajectory and a
         # sparse step would change it. On the sage node until 2026-12-23,
         # when the owner had stopped using SageAttention. The `pre=` and
         # `final=1` captures still live in the sage node alone, so this graph
         # does not write them.
         #
         # It was previously done by hand-editing the emitted `_api.json` to
         # route past the Sol node, which CLAUDE.md forbids and which the next
         # regeneration silently reverted -- putting Sol back into the capture
         # chain with nothing going red. Declaring it here survives regeneration.
         dict(**REF_VIDEO_BUDGET, ref_images=CAPTURE_REF_IMAGES,
              dense_attn="ck", sol_overrides={"dense_blocks": "0-49"},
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
        # clip is good. Every block dense for the same reason as the twin.
        ("h3_probe_capture_ref3_fl2va.json", "probe-capture-ref3-fl2va", "r2v",
         _ref_prompt(images=("character", "garment", "environment")),
         dict(**REF_VIDEO_BUDGET, ref_images=CAPTURE_REF_IMAGES,
              dense_attn="ck", sol_overrides={"dense_blocks": "0-49"},
              unet=MODELS["unet_fl2va"],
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
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_edit"),
         "edit a source video with training-free CodecOPSD pruning -- the closest thing H3 has to inpainting"),

        ("h3_ref_video_image_edit.json", "r2v-edit-combo", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True, video_role="edit"),
         dict(**REF_VIDEO_BUDGET, ref_video=True,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_edit_combo"),
         "edit a source video with training-free CodecOPSD pruning, with images supplying what replaces what"),

        # The twin of h3_ref_video_image_edit: same sockets, same budget, a
        # different request. Kept adjacent so the pair reads as the A/B it is.
        ("h3_ref_video_swap.json", "r2v-swap", "r2v",
         _ref_prompt(images=True, video=True, video_audio=True,
                     video_role="swap", audio_role="copy"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_image_count=1,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_swap"),
         "replace a character in a source video with one from an image (training-free CodecOPSD pruning)"),

        ("h3_ref_video_continue.json", "r2v-continue", "r2v",
         _ref_prompt(images=False, video=True, video_audio=True, video_role="continue"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_images_on=False,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_continue"),
         "continue from the end of a source video (training-free CodecOPSD pruning)"),

        ("h3_ref_video_motion.json", "r2v-motion", "r2v",
         _ref_prompt(images=True, video=True, video_role="motion"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_video_audio=False,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_motion"),
         "transfer motion from a video onto a subject from an image (training-free CodecOPSD pruning)"),

        ("h3_ref_video_motion_pruned.json", "r2v-motion-pruned", "r2v",
         _ref_prompt(images=True, video=True, video_role="motion"),
         dict(**REF_VIDEO_BUDGET, ref_video=True, ref_video_audio=False,
              codec_pruning=_CODEC_PRUNE_VIDEO, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_motion_pruned"),
         "transfer motion from a video onto a subject from an image (training-free CodecOPSD pruning)"),

        ("h3_ref_video_motion_pika.json", "r2v-motion-pika", "r2v",
         _ref_prompt(images=True, video=True, video_role="motion"),
         dict(**{**REF_VIDEO_BUDGET, "ref_upscale": PIKA_REF_UPSCALE},
              ref_size_policy=PIKA_REF_SIZE_POLICY,
              ref_video=True, ref_video_audio=False,
              split_references=True,
              codec_pruning=_CODEC_PRUNE_VIDEO,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_r2v_motion_pika"),
         "transfer motion from a video onto a subject from an image on Pika H3 Flex 6-step LCM (SVD995 branch) with training-free CodecOPSD pruning; references encoded once (MiniMaxH3EncodeReferences) and cached across prompt tweaks (MiniMaxH3PromptOnReferences)"),

        ("h3_ref_video_4d_orbit.json", "r2v-4d-orbit", "r2v",
         ACTIONMESH_4D_ORBIT_PROMPT,
         dict(**{**REF_VIDEO_BUDGET, "length": 141}, ref_video=True, ref_video_audio=False,
              codec_pruning=_CODEC_PRUNE_VIDEO,
              release_references=dict(video_end_percent=CAMERA_SPLAT_VIDEO_RELEASE_END),
              out_prefix="Video/h3_r2v_4d_orbit"),
         "4D moving-subject camera orbit: ActionMeshV2 clay `<Video 1>` (`bench/actionmesh_4d.py`) + `<Picture 1>` subject + `<Picture 2>` room + training-free CodecOPSD pruning + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` on Base Ref2VA (16-step `euler`/`simple`)"),

        ("h3_ref_video_4d_orbit_pika.json", "r2v-4d-orbit-pika", "r2v",
         ACTIONMESH_4D_ORBIT_PROMPT,
         dict(**{**REF_VIDEO_BUDGET, "length": 141, "ref_upscale": PIKA_REF_UPSCALE},
              ref_size_policy=PIKA_REF_SIZE_POLICY,
              ref_video=True, ref_video_audio=False,
              split_references=True,
              codec_pruning=_CODEC_PRUNE_VIDEO,
              release_references=dict(video_end_percent=CAMERA_SPLAT_VIDEO_RELEASE_END),
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_r2v_4d_orbit_pika"),
         "4D moving-subject camera orbit: ActionMeshV2 clay `<Video 1>` (`bench/actionmesh_4d.py`) + `<Picture 1>` subject + `<Picture 2>` room + training-free CodecOPSD pruning + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` on Pika H3 Flex 6-step LCM (SVD995 branch); references encoded once (MiniMaxH3EncodeReferences) and cached across prompt tweaks (MiniMaxH3PromptOnReferences)"),

        ("h3_ref_audio_voice.json", "r2v-voice", "r2v",
         _ref_prompt(images=True, audio=True, audio_role="voice"),
         dict(ref_audio=True, length=LONG_WINDOW, forecast_cache=FORECAST_CACHE_NODE,
              out_prefix="Video/h3_r2v_voice"),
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
                  forecast_cache=FORECAST_CACHE_NODE,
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
              forecast_cache=FORECAST_CACHE_NODE,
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
         dict(length=LONG_LENGTH, forecast_cache=FORECAST_CACHE_NODE, out_prefix="Video/h3_t2v_dialogue"),
         "two speakers, eight clipped lines, dialogue markers throughout"),

        ("h3_image_ref_plus_text_to_video_dialogue.json", "r2v-dialogue", "r2v",
         DIALOGUE_REF2V_PROMPT,
         dict(length=LONG_LENGTH, ref_image_count=2, ref_images=DIALOGUE_REF_IMAGES,
              forecast_cache=FORECAST_CACHE_NODE,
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

        # The block-49 probes on the sage chain (`h3_probe_t2v_exact_tail`,
        # `h3_probe_t2v_sage_rotate`, 2026-09-15) stood here until 2026-12-23,
        # retired with SageAttention, which the owner no longer uses. What they
        # showed is in docs/attention/h3_block49_quant_error.md.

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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_t2v_pika"),
         "text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch)"),
        ("h3_first_last_frame_pika.json", "fl2v-pika", "i2v", None,
         dict(last_frame=True, out_prefix="Video/h3_fl2v_pika", **FL2V_CANVAS,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS),
         "first frame + last frame + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch)"),
        ("h3_still_to_video_fl2va_midguide_pika.json", "fl2v-pika-midguide", "i2v", None,
         dict(last_frame=True, length=192, out_prefix="Video/h3_still_to_video_fl2va_midguide_pika", **FL2V_CANVAS,
              mid_guides=((85, PLACEHOLDER_IMAGE_B),),
              release_references=dict(guide_end_percent=MID_GUIDE_RELEASE_END),
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS),
         "Still-to-Video FL2VA + 17*m mid-beat waypoint (192f dual-clock, Pika 6-step LCM): first_frame + last_frame + MiniMaxH3GuideLatent(frame_idx=85) + MiniMaxH3ReleaseReferences(guide_end_percent=0.33)"),
        ("h3_image_ref_plus_text_to_video_pika.json", "r2v-pika", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              split_references=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_r2v_pika"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch); references encoded once (MiniMaxH3EncodeReferences) and cached across prompt tweaks (MiniMaxH3PromptOnReferences)"),

        # --- Universal v3 mid-layer control vectors on Pika H3 Flex 6-step LCM ---
        # Single-vector t2va, dual-vector chained t2va (nodes 220+ on CLIP), and
        # single-vector ref2va, using MiniMaxH3SteerEncoder and
        # MiniMaxH3ReleaseReferences (node 135) where reference or guide VAE
        # latents are present (`docs/steering.md`).
        ("h3_text_to_video_pika_control_vector.json", "t2v-pika-control-vector", "t2v",
         LONG_T2V_PROMPT,
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              midlayer_steer=dict(
                  vector="film_16mm_1974",
                  strength=1.0,
              ),
              out_prefix="Video/h3_t2v_pika_control_vector"),
         "text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3SteerEncoder (film_16mm_1974 at +1.0, L15..L36, Row-0 0.0x, <d> protected)"),
        ("h3_text_to_video_pika_midlayer_steer.json", "t2v-pika-midlayer-steer", "t2v",
         LONG_T2V_PROMPT,
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              midlayer_steer=dict(
                  vector="claymation_stopmotion",
                  strength=1.0,
              ),
              out_prefix="Video/h3_t2v_pika_midlayer_steer"),
         "text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with universal Qwen3-VL mid-layer MiniMaxH3SteerEncoder (claymation_stopmotion at +1.0, L15..L36, Row-0 0.0x, <d> protected)"),
        ("h3_text_to_video_pika_stacked_erasure.json", "t2v-pika-stacked-erasure", "t2v",
         _bank_prompt("t2va_cooking_show_meltdown"),
         dict(width=1152, height=768, length=192,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              midlayer_steer=[
                  dict(vector="noir", strength=0.90),
                  dict(vector="chaos_panic", strength=0.85),
                  dict(vector="reverb_cathedral", strength=1.00),
              ],
              out_prefix="Video/h3_t2v_pika_stacked_erasure"),
         "TV cooking-show studio (`t2va_cooking_show_meltdown`) -> 192f (8.00s) 1152x768 video + audio on Pika H3 Flex 6-step LCM chaining three auto-routed MiniMaxH3SteerEncoder nodes in one 1x pass (noir +0.90 + chaos_panic +0.85 + reverb_cathedral +1.00)"),
        ("h3_text_to_video_pika_query_router.json", "t2v-pika-query-router", "t2v",
         _bank_prompt("t2va_stairwell_dialogue"),
         dict(width=1344, height=768, length=192,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              spatial_query_router=dict(
                  region_prompt=_bank_prompt("t2va_arena_rock_video"),
                  x_start=0.00,
                  x_end=1.00,
                  y_start=0.00,
                  y_end=1.00,
                  invert=False,
                  isolation=BEAT_CUT_ISOLATION,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
                  isolation=BEAT_CUT_ISOLATION,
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
              **PIKA_DEFAULTS,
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
                  isolation=BEAT_CUT_ISOLATION,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              self_mask_router=dict(
                  mask_source="audio_transients",
                  target_phrase="",
                  threshold_z=2.2,
                  softness=0.25,
                  dilation_passes=0,
                  isolation=AUDIO_TRANSIENTS_ISOLATION,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              midlayer_steer=dict(
                  vector="noir",
                  strength=1.0,
              ),
              release_references=dict(end_percent=1.0, clean_level=0.999)),
         "first frame + last frame + text -> 141f video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3SteerEncoder (noir +1.0, L15..L36) + MiniMaxH3ReleaseReferences(end_percent=1.0 default, preserving endpoint keyframes unless lowered for medium swaps)"),
        ("h3_image_ref_plus_text_to_video_pika_control_vector.json", "r2v-pika-control-vector", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              split_references=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              midlayer_steer=dict(
                  vector="film_16mm_1974",
                  strength=1.0,
                  target="description_only",
              ),
              release_references=dict(end_percent=1.0, clean_level=0.999),
              out_prefix="Video/h3_r2v_pika_control_vector"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3SteerEncoder (film_16mm_1974 at +1.0, target=description_only so the kitchen grades to 16mm while <Subject 1> stays clean) and MiniMaxH3ReleaseReferences"),
        ("h3_image_ref_plus_text_to_video_pika_midlayer_steer.json", "r2v-pika-midlayer-steer", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              split_references=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              midlayer_steer=dict(
                  vector="cyberpunk_neon_rain",
                  strength=1.0,
              ),
              out_prefix="Video/h3_r2v_pika_midlayer_steer"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) with universal Qwen3-VL mid-layer MiniMaxH3SteerEncoder (cyberpunk_neon_rain at +1.0, L15..L36, <Picture 1> KV prefix and <d> dialogue bitwise protected)"),
        # --- Edit guidance: steer with an edited copy of the prompt, no control vector
        # (`edit_guidance.py`; the owner passed the hand-wired form on 2026-11-09,
        # `docs/decisions.md`). The edit lines are data in `prompt_bank/edit_guidance/`.
        ("h3_text_to_video_pika_edit_guidance.json", "t2v-pika-edit-guidance", "t2v",
         LONG_T2V_PROMPT,
         dict(lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=1152, height=768, length=192,
              prompt_expander=dict(),
              out_prefix="Video/h3_t2v_pika_prompt_expander"),
         "short text idea -> MiniMaxH3PromptExpander (heylook 1x video expander, 1152x768 @ 192f / 8.00s) -> MiniMaxH3Conditioning -> BasicGuider on Pika H3 Flex 6-step LCM (SVD995 branch); wire optional first_frame / last_frame for automatic I2VA / FL2VA / L2VA"),
        ("h3_first_last_frame_pika_prompt_expander.json", "fl2v-pika-prompt-expander", "i2v",
         "Transition smoothly from the opening frame of Picture 1 through a cinematic mid-clip cut to the closing vista of Picture 2.",
         dict(last_frame=True,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              release_references=True,
              edit_guidance=dict(
                  auto_edit=dict(concept="cyberpunk_neon_rain"),
              ),
              out_prefix="Video/h3_r2v_pika_auto_edit_guidance"),
         "reference image + text -> video + audio on Pika H3 Flex 6-step LCM (SVD995 branch) steered by vision-grounded MiniMaxH3AutoEditPrompt (wiring <Picture 1> + 4-axis edit_plan into MiniMaxH3EditGuider and MiniMaxH3ReleaseReferences)"),
        # --- PrunaAI P-H3-Image single-frame generation & editing (`workflows/image/`) ---
        # Retired 2026-12-04 on the owner's word (the 8 P-H3-Image JSONs and 2 preview twins;
        # `ph3_image_nodes.py` stays registered for saved-graph safety). Its VAE stayed as
        # `IMAGE_GRAPH_VAE` until 2026-12-12, when the owner moved every image graph to the
        # release's own fp32 VAE.
        # --- Guide-latent video and single-frame editing (`MiniMaxH3GuideLatent`) ---
        ("h3_guide_video_edit.json", "r2v-guide-edit", "r2v",
         _ref_prompt(images=("character",), scene="kitchen"),
         dict(ref_images=SCENE_REF_IMAGES["kitchen"], ref_image_count=1,
              guide_video=True,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              out_prefix="Video/h3_guide_video_edit"),
         "reference image + guide video + text -> edited video + audio on Pika H3 Flex 6-step LCM (SVD995 branch), the clip anchored by MiniMaxH3GuideLatent, no edit LoRA"),
        ("h3_text_to_video_pika_sound_guide.json", "t2v-pika-sound-guide", "t2v",
         SOUND_GUIDE_T2V_PROMPT,
         dict(length=141,
              lora=(PIKA_FL2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              sound_cues="24: thud\n72: click\n114: slam",
              release_references=dict(audio_end_percent=SOUND_CUES_AUDIO_RELEASE_END),
              out_prefix="Video/h3_t2v_pika_sound_cues_1x"),
         "industrial freight elevator (`t2va_freight_elevator`) -> 141f 1x BasicGuider video + native foley on Pika H3 Flex 6-step LCM (SVD995 branch) with zero-file 3f-snapped MiniMaxH3SoundCues ('24: thud / 72: click / 114: slam') + MiniMaxH3ReleaseReferences(audio_end_percent=0.33) releasing cues after step 1 (b=0.50) without 2x EditGuider overhead"),
        ("h3_image_ref_dpad_sound_pika.json", "r2v-pika-dpad-sound", "r2v",
         DPAD_SOUND_REF2V_PROMPT,
         dict(length=141,
              ref_images=DPAD_SOUND_REF_IMAGES, ref_image_count=1,
              sprite_trajectory=True,
              sound_cues=DPAD_SOUND_CUES,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
                  subtitle="Right of wipe: MiniMaxH3SteerEncoder(noir +1.15) | Left: 1970s disco gold",
              ),
              midlayer_steer=dict(
                  vector="noir",
                  strength=1.15,
                  edit_pass="edited_only",
              ),
              edit_guidance=dict(
                  **{**SPATIAL_PORTAL_EDIT_GUIDANCE, "scale": 2.2},
                  same_prompt=True,
              ),
              out_prefix="Video/h3_spatial_portal_pika_erasure"),
         "1970s disco roller rink (`t2va_disco_roller_rink`) zero-rewrite moving vertical_split Noir Wipe (`MiniMaxH3SpatialDirector`, x = 0.68 -> 0.50 -> 0.30) + `MiniMaxH3SteerEncoder(noir at +1.15, edit_pass='edited_only')` -> `[F, H, W]` velocity mask on `MiniMaxH3EditGuider(same_prompt=True, first_step=0, streams='independent', scale=2.2, audio_scale=1.0)` + `MiniMaxH3DirectorHUD` export on Pika H3 Flex 6-step LCM"),
        ("h3_world_targets_genie_pika.json", "r2v-pika-world-targets-genie", "r2v",
         WORLD_TARGETS_REF2V_PROMPT,
         dict(length=141,
              ref_images=DPAD_SOUND_REF_IMAGES, ref_image_count=1,
              sprite_trajectory="from_director",
              sound_cues="from_director",
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              ref_size_policy=PIKA_REF_SIZE_POLICY, ref_upscale=PIKA_REF_UPSCALE,
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              out_prefix="Image/h3_pika_image_t2i"),
         "text -> single-frame image on unet_fl2va + Pika H3 Flex 6-step LCM (SVD995 branch), the prompt in the base guide's three fields (MiniMaxH3Conditioning, single_frame)"),
        ("h3_pika_image_edit.json", "pika-image-edit", "r2v",
         PIKA_IMAGE_EDIT_PROMPT,
         dict(ref_images=(PLACEHOLDER_IMAGE_A,), ref_image_count=1,
              ref_size_policy="match", single_frame=True,
              codec_pruning=_CODEC_PRUNE_VIDEO,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              out_prefix="Image/h3_pika_image_edit"),
         "picture + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch) with training-free CodecOPSD pruning, the picture as <Picture 1> sized to the output and the prompt in the reference guide's six sections (MiniMaxH3ReferenceConditioning, single_frame)"),
        # The two plain Pika stills with MiniMaxH3SteerEncoder, so a vector can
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              midlayer_steer=dict(
                  vector="film_16mm_1974",
                  strength=1.0,
              ),
              out_prefix="Image/h3_pika_image_t2i_control_vector"),
         "text -> single-frame image on unet_fl2va + Pika H3 Flex 6-step LCM (SVD995 branch) with MiniMaxH3SteerEncoder (film_16mm_1974 at +1.0, L15..L36)"),
        ("h3_pika_image_edit_control_vector.json", "pika-image-edit-control-vector", "r2v",
         PIKA_IMAGE_EDIT_PROMPT,
         dict(ref_images=(PLACEHOLDER_IMAGE_A,), ref_image_count=1,
              ref_size_policy="match", single_frame=True,
              codec_pruning=_CODEC_PRUNE_VIDEO,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              midlayer_steer=dict(
                  vector="film_16mm_1974",
                  strength=1.0,
                  target="description_only",
              ),
              release_references=dict(end_percent=1.0, clean_level=0.999),
              out_prefix="Image/h3_pika_image_edit_control_vector"),
         "picture + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch) with training-free CodecOPSD pruning, MiniMaxH3SteerEncoder (film_16mm_1974 at +1.0, target=description_only) and MiniMaxH3ReleaseReferences"),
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
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              out_prefix="Image/h3_probe_pika_image_guide_edit"),
         "guide image + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch), no edit LoRA and no reference picture (MiniMaxH3Conditioning(single_frame=True), MiniMaxH3GuideLatent(single_frame=True))"),
        ("h3_probe_pika_image_guide_edit_control_vector.json", "pika-image-guide-edit-control-vector", "r2v",
         PIKA_STILL_EDIT_PROMPT,
         dict(ref_images_on=False,
              single_frame=True, guide_image=True, guide_file=PLACEHOLDER_IMAGE_A,
              lora=(PIKA_REF2VA_SVD995_LORA, PIKA_STRENGTH), lora_branch=True,
              **PIKA_DEFAULTS,
              manual_sigmas=PIKA_MANUAL_SIGMAS,
              width=768, height=768,
              midlayer_steer=dict(
                  vector="film_16mm_1974",
                  strength=1.0,
              ),
              release_references=dict(end_percent=1.0, clean_level=0.999),
              out_prefix="Image/h3_probe_pika_image_guide_edit_control_vector"),
         "guide image + text -> single-frame edited image on unet_ref2va + Pika H3 Flex 6-step LCM (SVD995 branch), no edit LoRA, with MiniMaxH3SteerEncoder (film_16mm_1974 at +1.0, L15..L36) and MiniMaxH3ReleaseReferences"),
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
         dict(single_frame=True, codec_pruning=_CODEC_PRUNE_IMAGE, out_prefix="Image/h3_image_edit"),
         "picture + text -> 16 MP edited image at the picture's shape on MiniMax-H3-Image with training-free CodecOPSD pruning (the picture as <Picture 1>, read at its own size)"),
        ("h3_image_edit_pruned.json", "h3-image-edit-pruned", "h3img_edit", H3_IMAGE_EDIT_PROMPT,
         dict(single_frame=True,
              codec_pruning=_CODEC_PRUNE_IMAGE,
              out_prefix="Image/h3_image_edit_pruned"),
         "picture + text -> edited image on MiniMax-H3-Image with training-free CodecOPSD pruning"),
        ("h3_image_t2i_heylook.json", "h3-image-t2i-heylook", "h3img_t2i", H3_IMAGE_T2I_INSTRUCTION,
         dict(single_frame=True, heylook=True, out_prefix="Image/h3_image_t2i_heylook"),
         "short text -> heylook local prompt expander -> 16 MP image on MiniMax-H3-Image (caption and shape from MiniMaxH3ImagePromptExpander)"),
        ("h3_image_edit_heylook.json", "h3-image-edit-heylook", "h3img_edit", H3_IMAGE_EDIT_INSTRUCTION,
         dict(single_frame=True, heylook=True, codec_pruning=_CODEC_PRUNE_IMAGE, out_prefix="Image/h3_image_edit_heylook"),
         "picture + short edit instruction -> heylook local VLM prompt expander -> 16 MP edited image on MiniMax-H3-Image with training-free CodecOPSD pruning (caption and shape from MiniMaxH3ImagePromptExpander)"),
        ("h3_image_t2i_control_vector.json", "h3-image-t2i-control-vector", "h3img_t2i", H3_IMAGE_T2I_PROMPT,
         dict(single_frame=True,
              midlayer_steer=dict(
                  vector="noir",
                  strength=1.0,
              ),
              out_prefix="Image/h3_image_t2i_control_vector"),
         "text -> 16 MP (4 MP delivered) image on MiniMax-H3-Image with MiniMaxH3SteerEncoder (noir at +1.0, L15..L36)"),
        ("h3_image_t2i_midlayer_steer.json", "h3-image-t2i-midlayer-steer", "h3img_t2i", H3_IMAGE_T2I_PROMPT,
         dict(single_frame=True,
              midlayer_steer=dict(
                  vector="claymation_stopmotion",
                  strength=1.0,
              ),
              out_prefix="Image/h3_image_t2i_midlayer_steer"),
         "text -> 16 MP (4 MP delivered) image on MiniMax-H3-Image with universal Qwen3-VL mid-layer MiniMaxH3SteerEncoder (claymation_stopmotion at +1.0, L15..L36, Row-0 0.0x)"),
        ("h3_image_edit_control_vector.json", "h3-image-edit-control-vector", "h3img_edit", H3_IMAGE_EDIT_PROMPT,
         dict(single_frame=True,
              codec_pruning=_CODEC_PRUNE_IMAGE,
              midlayer_steer=dict(
                  vector="film_16mm_1974",
                  strength=1.0,
              ),
              release_references=dict(end_percent=0.5, clean_level=0.999),
              out_prefix="Image/h3_image_edit_control_vector"),
         "picture + text -> edited image at the picture's shape on MiniMax-H3-Image with training-free CodecOPSD pruning, MiniMaxH3SteerEncoder (film_16mm_1974 at +1.0, L15..L36) and MiniMaxH3ReleaseReferences(end_percent=0.5, clean_level=0.999)"),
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
                  isolation=SELF_MASK_REPLAY_ISOLATION,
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
        twin_extra = dict(extra, save_latents=True, forecast_cache=None,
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
    # Sol probe twins (owner, 2026-12-15). Spark-Attn (h3_config.SOL_SPARK) runs
    # on these six baselines (h3_config.spark_replaces_sol); each twin is its
    # baseline with MiniMaxH3Sol kept on tau, so a matched-seed tau arm
    # stays one graph away while the one open slip is watched (a ref2va speaker
    # swap on one seed, data/results/2026-12-15_spark_pika_t2v_pair.md). Built
    # from the baseline entry, so prompt, seed, canvas, LoRA and schedule cannot
    # drift; a probe stem, so the resolver leaves Sol in it.
    _SOL_TWIN_OF = ("h3_text_to_video", "h3_first_last_frame_to_video",
                    "h3_image_ref_plus_text_to_video", "h3_text_to_video_pika",
                    "h3_first_last_frame_pika", "h3_image_ref_plus_text_to_video_pika")
    for src in _SOL_TWIN_OF:
        _f, label, task, prompt, extra, note = _by_name[src + ".json"]
        stem = "h3_probe_sol_" + src.removeprefix("h3_")
        _twins.append((f"{stem}.json", f"sol-{label}", task, prompt,
                       dict(extra, forecast_cache=None, out_prefix=f"Video/{stem}"),
                       f"Sol twin of {src}, which runs Spark-Attn in Sol's slot: {note}"))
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
    return GRAPHS
