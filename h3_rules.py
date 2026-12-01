"""The reference pipeline's input rules, in one place.

MiniMax H3 has hard limits that ComfyUI does not enforce. Each one is a
render that succeeds and is wrong -- the failure mode this repo exists to
convert into something visible. They live here rather than inline so the
constants cannot drift between the nodes, the bench and the workflow
generator, which is the same reason `workflows/h3_config.py` exists.

Sources, all in `coderef/diffusers` (the reference implementation):

  aspect    modular_pipelines/minimax_h3/modular_pipeline.py defines
            MINIMAX_H3_MIN/MAX_ASPECT_RATIO; resolve_canvas_size raises
            outside them.
  duration  the FLOOR only, modular_pipelines/minimax_h3/before_denoise.py.
            The ceiling here is the model's, not the reference's -- see below.
  grid      align_num_frames, modular_pipeline.py -- frames must be
            17n + 5 for the video VAE to encode them.

ComfyUI enforces only the grid, and only by snapping. Its node accepts
`length` up to 3600 (`comfy_extras/nodes_minimax_h3.py`), i.e. 150 seconds,
with no ceiling at all, and `adapt_canvas` resolves a canvas for any aspect.

**The ceiling is 362 frames, and it is the model's, not the reference
pipeline's. Owner decision, 2026-08-16, and again 2026-10-15** ("362 is the
max"; AGENTS.md, "Settled about H3"): no shorter count is the largest legal one. The
largest count *diffusers* will emit is a fact about diffusers
(`reference_would_emit`), and no cap is taken from it.

`MAX_LENGTH = 362` is the longest length H3 was trained on. Know what that
rests on before quoting it: **one upstream statement recorded on 2026-08-14
(`6e85e48`) with no artifact attached**, plus one third-party config that
ships it (LightX2V's `minimax_h3_t2av.json`, 362 frames). MiniMax's own
README gives a rounded "4-15 seconds", which neither confirms it nor refutes
it -- a product spec is not a training bound -- and the official checkpoint
configs are silent: no max frame count, no `max_position_embeddings`, RoPE is
theta-based. The owner weighed that and chose 362. It is a decision made on
thin evidence, recorded as such, rather than a measurement.

The reference pipeline refuses 362 (its `max_duration` is a hard-coded 15.0
and 362 is 15.083s; verified at the source, twice). That is now a
portability note and nothing more: ask `reference_would_emit()` if you care
whether a graph also runs in diffusers, and do not call the answer legality.
"""

from __future__ import annotations

import json
import math

# The aspect range the released checkpoint was trained over.
MIN_ASPECT_RATIO = 1 / 4
MAX_ASPECT_RATIO = 4

# H3 generates at a fixed 24 fps; everything it conditions on is resampled
# onto that, so duration and frame count are the same statement.
FPS = 24
MIN_DURATION = 5.0

# The ceiling, in frames rather than seconds, because the grid is what the
# model actually constrains and seconds are the derived quantity. Deriving
# MAX_DURATION from it is what keeps `duration_in_range(362)` true: no
# on-grid count lands on a round 15.0s, so a seconds-first ceiling always
# excludes its own maximum by 0.083s.
MAX_LENGTH = 362
MAX_DURATION = MAX_LENGTH / FPS  # 15.083s

#: Shorter side, in pixels, of the copy of a still handed to the TEXT ENCODER
#: alone: `MiniMaxH3AppendRefImage.qwen_view = separate`, the node's default
#: since 2026-10-03, at this size.
#:
#: A still is read twice, by the video model and by the text encoder, and only
#: the text encoder's copy sits in the text segment ahead of the prompt. The
#: video model's copy stays at the vendor short edge.
#:
#: History, since it has moved three times. 2026-08-27 to 2026-09-13: the
#: shipped default, on one observation (CHANGELOG 0.82.0). 2026-09-13 to
#: 2026-10-03: only the pre-filled value, the default being `shared` (one
#: prepared copy for both, what sglang, diffusers and DiffSynth do; the owner's
#: vendor-parity decision). Since 2026-10-03: the default again, by the owner's
#: decision on three clips of the current finish graph at one seed, not blind,
#: which they passed and which sampled faster
#: (`bench/results/2026-10-03_sol_output_check.md`, section 5;
#: `docs/decisions.md` has what the evidence does and does not cover,
#: including a louder mix on the one dialogue scene). It departs from the
#: vendor. The reference-view
#: ablation that would test it properly (`bench/refview2_arms.json`) was
#: rendered and never scored.
#:
#: Owned HERE rather than in `workflows/h3_config.py` because the node and the
#: generator have to agree and the node cannot import that file. This module
#: needs no ComfyUI on the path, which is what lets both sides read one value.
#:
#: Decided by the owner's eye and ear on three clips, not measured. Do not
#: cite it as a result.
REF_QWEN_SHORT_EDGE = 512

# diffusers' hard-coded `max_duration`. Kept, and kept SEPARATE, for the one
# question it answers: would a graph exported from here also run in the
# reference pipeline. That is portability, not legality -- see the docstring.
REFERENCE_MAX_DURATION = 15.0

# The video VAE encodes 17 pixel frames per chunk and keeps 5 latents.
FRAME_FACTOR = 17
FRAME_REMAINDER = 5

CANVAS_MULTIPLE = 32

#: H3's audio latent steps a second, against the video's `FPS`: a frame count is whole on the audio clock when
#: `frames * AUDIO_LATENT_RATE / FPS` is whole, that is when it is a multiple of 3. **Inherited**: the arithmetic
#: workflows/h3_config.py recorded on 2026-08-30 (`MAX_LENGTH` gives 603.33 audio steps, so it is not whole), and
#: `loop_plan.check_window_settings`' own test on a context (`c * 5 % 3`) is the same rule.
AUDIO_LATENT_RATE = 40
#: The shortest window a run chains from. **Inherited** from `loop_plan.CHAIN_LENGTHS` as it stood on 2026-10-15,
#: whose first length it was; the shorter lengths on both clocks (39, 90) are the contexts kept between windows.
SHORTEST_CHAINED = 141


def on_both_clocks(length: int) -> bool:
    """A frame count on the video grid (17n+5) and whole on the audio clock: where two windows can meet at a seam."""
    n = int(length)
    return n % FRAME_FACTOR == FRAME_REMAINDER and (n * AUDIO_LATENT_RATE) % FPS == 0


def chain_lengths(ceiling: int = MAX_LENGTH) -> tuple[int, ...]:
    """The lengths a window that meets another may take: every count on both clocks from `SHORTEST_CHAINED` up to the
    ceiling, `MAX_LENGTH`. The longest is whatever the rule gives under it, one grid step short of the ceiling
    because the ceiling is not whole on the audio clock; it is never written down as a number of its own (the
    owner's ruling of 2026-10-15, AGENTS.md, "Settled about H3"). A window that holds its whole track has no seam and
    needs only the video grid, up to `MAX_LENGTH` (`loop_plan.stands_alone`)."""
    return tuple(n for n in range(SHORTEST_CHAINED, int(ceiling) + 1) if on_both_clocks(n))


def dual_clock_lengths(ceiling: int = MAX_LENGTH) -> tuple[int, ...]:
    """All frame counts on both 17n+5 and the 40 Hz audio clock: (39, 90, 141, 192, 243, 294, 345)."""
    return tuple(n for n in range(FRAME_REMAINDER, int(ceiling) + 1) if on_both_clocks(n))

# One frame is the single length that is not a video, and it is the only
# exception to the 17n+5 grid. It exists because H3 is a capable single-image
# edit model at exactly one frame. ComfyUI's own VAE already carries a `t == 1`
# branch (`comfy/ldm/minimax/vae.py`), so this is a mode the stack anticipated,
# not one bolted on here -- which is why these predicates stay correct with the
# lane parked. What is parked is the pack's shim over core's 5-frame FLOOR
# (`archive/single_frame.py`, 2026-08-27) and the graphs that needed it; the
# arithmetic below is core's and is unaffected. See `docs/image/h3_image_editing.md`.
#
# **Every duration rule below is about VIDEO and none of them applies to it.**
# A single frame is 0.042s, so a naive reading of the 5-15s window calls it
# illegal, which is how a correct render ends up with a warning printed over
# it. Ask `is_single_frame()` before asking anything about duration.
SINGLE_FRAME = 1


def is_single_frame(length):
    """True for the one length that is an image rather than a clip."""
    return int(length) <= SINGLE_FRAME


def aspect_in_range(width, height):
    return MIN_ASPECT_RATIO <= (width / height) <= MAX_ASPECT_RATIO


def describe_aspect_range():
    return f"1:{1 / MIN_ASPECT_RATIO:g} to {MAX_ASPECT_RATIO:g}:1"


def snap_length(length):
    """Round a frame count up to the next `17n + 5` the video VAE can encode.

    Written as a loop rather than a closed form on purpose. DiffSynth shipped
    the closed form `(n + f - 1) // f * f + r`, which overshoots by a whole
    17-frame chunk whenever `n % 17` is in 1..4 -- it returns 39 for a request
    of 20 where 22 is correct -- and had to fix it in `0e772dd`. ComfyUI uses
    the loop and is right. The arithmetic saved is not worth re-deriving a bug
    someone else already paid for.
    """
    length = int(length)
    # Matches core exactly, which is the whole contract of this function:
    # `temporal_shape` clamps with `max(1, length)` and `align_frame_count`
    # returns 1 unchanged, so anything at or below 1 is one frame and not a
    # 5-frame clip -- which is what core's own `align_frame_count` does, so
    # this tracks core and not the parked shim.
    if length <= SINGLE_FRAME:
        return SINGLE_FRAME
    if length < FRAME_REMAINDER:
        return FRAME_REMAINDER
    while length % FRAME_FACTOR != FRAME_REMAINDER:
        length += 1
    return length


def duration_of(length):
    return length / FPS


def duration_in_range(length):
    """True if the SNAPPED frame count is inside the trained duration window.

    Takes the raw count and snaps first, because that is the order the
    reference checks in and the order that catches the 346 -> 362 case. A
    caller who checks the request rather than the result gets a pass on a
    length the model will not run.

    **False at length=1 means "not a video", not "illegal".** One frame is
    0.042s and falls outside the window trivially. Callers that refuse or warn
    on a False must ask `is_single_frame()` first, or they report a correct
    single-image render as a problem -- which is worse than not checking.
    """
    return MIN_DURATION <= duration_of(snap_length(length)) <= MAX_DURATION


def max_legal_length():
    """Longest length H3 was trained on: 362 frames, 15.083s.

    Returns `MAX_LENGTH` rather than deriving it, because deriving a frame
    count from a seconds ceiling is what once produced a shorter, wrong
    answer this repo shipped for a week.
    """
    return MAX_LENGTH


def reference_would_emit(length):
    """True if diffusers' pipeline would also emit this length.

    The portability question, and the ONLY thing the reference's 15.0s
    ceiling is evidence about. A False here means a graph exported from this
    repo will not run unmodified in diffusers -- it does not mean the model
    cannot generate it. 362 is the case that separates the two.
    """
    return MIN_DURATION <= duration_of(snap_length(length)) <= REFERENCE_MAX_DURATION


def min_legal_length():
    return snap_length(math.ceil(MIN_DURATION * FPS))


def describe_length(length):
    """One line for a log or an error, showing the snap when there is one."""
    snapped = snap_length(length)
    if is_single_frame(snapped):
        # Never "1 frames (0.042s at 24fps)". That reads as a broken video and
        # sends the reader looking for the bug, when it is the mode they asked
        # for. Say what it is.
        return "1 frame (single image, not a clip)"
    if snapped == length:
        return f"{length} frames ({duration_of(snapped):.3f}s at {FPS}fps)"
    return (f"{length} -> {snapped} frames "
            f"({duration_of(snapped):.3f}s at {FPS}fps)")


def normalize_prompt(prompt: str) -> str:
    """The prompt text our conditioning nodes tokenize: stripped at both ends.

    Core's tokenizer keeps edge whitespace, and a trailing newline is one more
    token (`\\n` is id 198, `\\n\\n` id 271): the encoder is causal, so every
    earlier token's conditioning is unchanged, but the DiT still sees a
    different input and a same-seed render is a different sample (a one-token
    append moves the prediction at least as much as the int8 encoder does,
    `data/results/2026-09-27_encoder_quant_dit.json`, the scale rows). The
    generator already strips every bank prompt (`workflows/prompts.py`), so
    stripping here makes a prompt pasted into the UI tokenize the same as the
    graph that ships it. Interior newlines are kept: they carry the prompt's
    structure. Core's own H3 nodes do not strip, so they can differ from ours
    on a prompt with edge whitespace.
    """
    return prompt.strip()


#: `MiniMaxH3ApplyControlVectors` schema defaults (`control_vector_nodes.py`,
#: `docs/steering/research/2026-11-04_h3_control_vectors.md`).
#: Owned here so `control_vector_nodes.py` and `workflows/h3_config.py` read
#: one copy (`workflows/AGENTS.md`).
CONTROL_VECTOR_DEFAULTS = dict(
    vector_name="none",
    strength=1.0,
    mode="add_norm_matched",
    mask="scene_only",
    start_percent=0.0,
    end_percent=1.0,
    allow_recipe_mismatch=True,
)

#: Valid `streams` choices on `MiniMaxH3EditGuider` (`edit_guidance.py`).
EDIT_GUIDANCE_STREAMS = ("both", "audio_only", "video_only", "independent")

#: `MiniMaxH3EditGuider` schema defaults (`edit_guidance.py`). Owned here so the node and
#: `workflows/h3_config.py` read one copy.
#: `scale`: **Reasoned**: the owner's 2026-11-09 look found 1.5 a touch stronger than the rewritten prompt
#: and 2.5 adding color the edit did not ask for. `first_step`: on from the start, as the arms the owner
#: passed were. `align_positions`: off; one seed on one shot showed no benefit (2026-11-09).
#: `streams`: `"both"` steers video and audio at `scale`; `"audio_only"` holds video at `0.0` (original) and
#: steers audio at `scale`; `"video_only"` steers video at `scale` and holds audio at `0.0` (original);
#: `"independent"` steers video at `scale` and audio at `audio_scale` (`1.0` = edited prompt without CFG
#: overshoot, avoiding > 0 dBFS audio peaks when `scale >= 1.65`).
EDIT_GUIDANCE_DEFAULTS = dict(
    scale=1.5,
    first_step=0,
    last_step=1000,
    align_positions=False,
    streams="both",
    audio_scale=1.0,
)

#: Optional Wave 2 stream-scale, reference-VAE gate, and inline J-Lens word
#: synthesis defaults on legacy `MiniMaxH3ApplyControlVectors` (`control_vector_nodes.py`).
CONTROL_VECTOR_OPTIONAL_DEFAULTS = dict(
    video_scale=1.0,
    audio_scale=1.0,
    split_end_percent=1.0,
    ref_vae_end_percent=1.0,
    ref_vae_aug=0.999,
    words="",
    against_words="",
    hold_words="",
    hold_alpha=1.0,
)

#: `MiniMaxH3Steer` schema defaults (`control_vector_nodes.py`). Owned here so
#: `workflows/h3_config.py` and `workflows/build_workflows.py` read one copy.
STEER_DEFAULTS = dict(
    vector="none",
    strength=1.0,
    mode="add_norm_matched_erasure",
    target="scene_only",
    start_percent=0.0,
    end_percent=1.0,
    streams="both",
    hold_words="",
    hold_alpha=1.0,
    allow_recipe_mismatch=True,
)

#: `MiniMaxH3ReleaseReferences` schema defaults (`control_vector_nodes.py`).
#: `clean_level` matches `VISUAL_COND_TIMESTEP = 0.999` and `audio_clean_level` matches
#: `AUDIO_COND_TIMESTEP = 1.0` in `comfy/ldm/minimax/model.py:34-35`.
RELEASE_REFERENCES_DEFAULTS = dict(
    end_percent=1.0,
    clean_level=0.999,
    audio_end_percent=1.0,
    audio_clean_level=1.0,
    video_end_percent=1.0,
)

#: `MiniMaxH3WordVector` schema defaults (`control_vector_nodes.py`).
WORD_VECTOR_DEFAULTS = dict(
    words="",
    against_words="",
    hold_words="",
    hold_alpha=1.0,
)

#: `MiniMaxH3SoundCues` schema defaults (`sound_cues.py`).
#: Default beat sheet matches `h3_text_to_video_pika_sound_guide_api.json`
#: (`24: hop`, compound `54: snap` + `57: slam` auto-merged into one 13-token
#: buffer so 1D Audio VAE RoPE spans never overlap, and `96: hop`, over a
#: `-28.0 dBFS` ambient rumble floor).
SOUND_CUES_DEFAULTS = dict(
    cues="24: hop\n54: snap\n57: slam\n96: hop",
    snap_to_3f=True,
    floor_dbfs=-28.0,
    seed=20261112,
)

#: `MiniMaxH3AppendSpriteTrajectory` schema defaults (`sprite_trajectory.py`).
#: Default trajectory reproduces the `dpad_mid_reverse` backpedal + mid-crossing
#: hop (`0 -> 48` forward `+x`, `hop 44..54` upward arc landing at `f54`, and
#: `48 -> 92` facing-right `-x` backpedal at `384x224`, `124` frames).
SPRITE_TRAJECTORY_DEFAULTS = dict(
    length=124,
    keyframes=(
        "0: x=0.20, y=0.70, face=right\n"
        "48: x=0.64, y=0.70, face=right\n"
        "92: x=0.26, y=0.70, face=right\n"
        "123: x=0.26, y=0.70, face=right\n"
        "hop 44..54: lift=0.29"
    ),
    canvas_width=384,
    canvas_height=224,
    sprite_scale=0.31,
    use_vae=True,
)

#: Canonical JSON choreography payload and defaults for `MiniMaxH3SpatialDirector`
#: and `MiniMaxH3DirectorHUD` (`spatial_director.py`), kept here as one copy so the
#: nodes, `workflows/h3_config.py`, and `workflows/build_workflows.py` stay aligned.
DEFAULT_DIRECTOR_EVENTS_JSON = json.dumps(
    {
        "portal": [
            {
                "frame": 0,
                "x": 0.18,
                "y": 0.52,
                "rx": 0.24,
                "ry": 0.30,
                "shape": "circle",
                "label": "REALITY LENS",
            },
            {
                "frame": 70,
                "x": 0.50,
                "y": 0.50,
                "rx": 0.26,
                "ry": 0.32,
                "shape": "circle",
                "label": "REALITY LENS",
            },
            {
                "frame": 140,
                "x": 0.82,
                "y": 0.52,
                "rx": 0.24,
                "ry": 0.30,
                "shape": "circle",
                "label": "REALITY LENS",
            },
        ],
        "targets": [
            {
                "id": 1,
                "label": "TARGET A",
                "start": 24,
                "end": 66,
                "ramp": 5,
                "x": 0.24,
                "y": 0.54,
                "radius": 0.19,
                "cue": "slam",
                "gain": 1.20,
            },
            {
                "id": 2,
                "label": "TARGET B",
                "start": 78,
                "end": 126,
                "ramp": 5,
                "x": 0.76,
                "y": 0.54,
                "radius": 0.19,
                "cue": "hop",
                "gain": 1.20,
            },
        ],
        "dpad": {
            "waypoints": [
                {"frame": 0, "x": 0.24, "y": 0.76, "face": "right", "scale": 1.0},
                {"frame": 54, "x": 0.50, "y": 0.76, "face": "right", "scale": 1.0},
                {"frame": 96, "x": 0.68, "y": 0.76, "face": "right", "scale": 1.0},
                {"frame": 140, "x": 0.54, "y": 0.76, "face": "right", "scale": 1.0},
            ],
            "hops": [{"start": 63, "end": 78, "lift": 0.25}],
        },
    },
    indent=2,
)

SPATIAL_DIRECTOR_DEFAULTS = dict(
    mode="portal_path",
    width=1344,
    height=768,
    length=141,
    feather=0.08,
    invert_mask=False,
    events_json=DEFAULT_DIRECTOR_EVENTS_JSON,
    include_sprite_envelope=False,
    sprite_envelope_radius=0.18,
)

DIRECTOR_HUD_DEFAULTS = dict(
    hud_layout="director_card",
    title="SPATIAL WORLD DIRECTOR \u00b7 2D VELOCITY STEERING",
    subtitle="",
    ring_opacity=0.85,
)



