"""Ragged 4-channel modular steering & recipe resolver (`H3Module` -> `ResolvedH3Patch`).

Inspired by `heylook`'s preset resolver (`kind`, `channels`, `composition`,
override-box merging, left-to-right flattening, and explicit `sources` /
`shadowed` / `dropped` observability), generalized across all four portable
creative channels of MiniMax H3:

  1. `language`: `MiniMaxH3HiddenPreamble` + surgical prompt/soundscape clauses
  2. `encoder_steers`: `MiniMaxH3SteerEncoder` (v3 SNR + Pole-A erasure, atoms/slices/concepts)
  3. `rig`: reference lifecycle & noise (`MiniMaxH3ReleaseReferences`, `MiniMaxH3ReferenceNoise`)
  4. `route`: 50-block DiT attention topology (`QueryRouter`, `SelfMaskRouter`, `ArticulationRouter`)

Ragged on input (shallow 2-step recipes, atom-only recipes, nested recipes up to
depth 4, or direct leaf modules), flat and family-fitted on output. Zero GPU
calls; auto-registers `models/control_vectors/midlayer/` vectors as `concept/*`
and `BUILT_IN_MACRO_PRESETS` as `recipe/*`.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any, Mapping, Sequence

from .constants import (
    CANONICAL_FAMILIES,
    NON_H3_IMAGE_STEMS,
    normalize_families,
    normalize_family,
)
from .feature_conflicts import FAST_ARTICULATION_MODES, SLOW_ARTICULATION_LEFT_OUT, settle_conflicts
from .midlayer import (
    list_midlayer_vector_files,
    midlayer_stem_from_path,
    read_midlayer_metadata,
    resolve_midlayer_vector_path,
)
# Built-in macro presets moved directly here from legacy mixer.py for pure-v3 modular resolution.

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPT_RECIPE_DIR = REPO_ROOT / "prompt_bank" / "steering_recipes"
USER_RECIPE_DIR = REPO_ROOT / "data" / "steering_recipes"

MODULE_KINDS: tuple[str, ...] = ("lens", "atom", "concept", "rig", "route", "recipe")
RECIPE_FAMILIES: tuple[str, ...] = CANONICAL_FAMILIES
VIDEO_RECIPE_FAMILIES: tuple[str, ...] = ("video",)
MAX_COMPOSITION_DEPTH: int = 4
MAX_EXPANDED_MODULES: int = 64

_NON_IMAGE_LOWER = frozenset(s.lower() for s in NON_H3_IMAGE_STEMS)


def _load_repo_h3_env() -> None:
    env_mod_path = REPO_ROOT / "workflows" / "h3_env.py"
    if not env_mod_path.is_file():
        return
    try:
        spec = importlib.util.spec_from_file_location("_h3_recipes_env", env_mod_path)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "load"):
                mod.load()
    except Exception:
        pass


def _extra_recipe_dirs() -> tuple[Path, ...]:
    """Parse `H3_EXTRA_RECIPE_DIRS` (`os.pathsep`-delimited) after loading `h3.env`."""
    _load_repo_h3_env()
    raw = str(os.environ.get("H3_EXTRA_RECIPE_DIRS") or "").strip()
    if not raw:
        return ()
    out: list[Path] = []
    seen: set[Path] = set()
    for part in raw.split(os.pathsep):
        s = part.strip()
        if not s:
            continue
        p = Path(s).expanduser()
        if not p.is_absolute():
            p = REPO_ROOT / p
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp.is_dir() and rp not in seen:
            seen.add(rp)
            out.append(rp)
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class EncoderSteerItem:
    """Channel 2: `MiniMaxH3SteerEncoder` (v3) directive."""

    vector: str
    strength: float = 1.0
    layers: tuple[int, int] | None = None
    layer_weighting: str = "snr"
    erasure_strength: float | None = None
    target: str = "auto"
    protect_dialogue: bool = True


@dataclasses.dataclass(frozen=True)
class LanguageChannel:
    """Channel 1: Invisible preamble + surgical prompt/soundscape clauses."""

    hidden_preamble: str | None = None
    preamble_mode: str = "append"  # "replace" | "prepend" | "append"
    prompt_addon: str | None = None
    prompt_addon_target: str = "soundscape"  # "soundscape" | "description" | "music"
    prompt_addon_mode: str = "append"  # "replace" | "prepend" | "append"
    heylook_preset: str | None = None


@dataclasses.dataclass(frozen=True)
class RigChannel:
    """Channel 3: Reference lifecycle & visual conditioning noise."""

    release_end_percent: float | None = None
    release_video_end_percent: float | None = None
    release_audio_end_percent: float | None = None
    visual_cond_noise_aug: float | None = None


@dataclasses.dataclass(frozen=True)
class RouteChannel:
    """Channel 4: 50-block DiT cross-modal & spatial attention topology."""

    query_router_mode: str | None = None  # "off" | "soundscape_to_audio" | "sections_by_modality"
    aud_to_vid_gain: float | None = None
    aud_to_vid_mode: str | None = None  # "uniform" | "preserve_lip_sync"
    audio_world_prompt: str | None = None
    spatial_split: str | None = None  # "keep_subject_warp_world" | "warp_subject_keep_world"
    articulation_mode: str | None = None  # "boost_articulation" | "mute_articulation"
    articulation_gain: float | None = None
    guider_mode: str | None = None  # None | "1x" | "2x_edit"


@dataclasses.dataclass(frozen=True)
class CompositionStep:
    """One child reference inside a ragged `recipe` module."""

    ref: str
    strength_scale: float = 1.0
    layers: tuple[int, int] | None = None
    erasure_strength: float | None = None
    enabled: bool = True


@dataclasses.dataclass(frozen=True)
class H3Module:
    """Uniform module envelope across all granularities (`lens`, `atom`, `concept`, `rig`, `route`, `recipe`)."""

    id: str
    title: str
    description: str
    kind: str
    tags: tuple[str, ...] = ()
    families: tuple[str, ...] = RECIPE_FAMILIES
    language: LanguageChannel | None = None
    encoder_steers: tuple[EncoderSteerItem, ...] = ()
    rig: RigChannel | None = None
    route: RouteChannel | None = None
    composition: tuple[CompositionStep, ...] = ()


@dataclasses.dataclass(frozen=True)
class ResolvedH3Patch:
    """Flattened, family-fitted output produced by `resolve_modules`."""

    family: str
    cost: str  # "1x" | "2x"
    language: LanguageChannel
    encoder_steers: tuple[EncoderSteerItem, ...]
    rig: RigChannel
    route: RouteChannel
    resolved_ids: tuple[str, ...]
    sources: dict[str, str]
    shadowed: tuple[dict[str, Any], ...]
    dropped: tuple[dict[str, Any], ...]
    notes: tuple[dict[str, Any], ...] = ()


def _norm_vec_key(vector_ref: str) -> str:
    stem = midlayer_stem_from_path(vector_ref)
    if stem:
        return stem
    base = str(vector_ref or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if base.endswith(".safetensors"):
        base = base[: -len(".safetensors")]
    return base


def _join_text(prev: str | None, nxt: str, mode: str) -> str:
    clean_nxt = nxt.strip()
    if not clean_nxt:
        return prev or ""
    if mode == "replace" or not prev:
        return clean_nxt
    if clean_nxt.lower() in prev.lower():
        return prev
    if mode == "prepend":
        return f"{clean_nxt}\n\n{prev}"
    return f"{prev}\n\n{clean_nxt}"


def _built_in_modules() -> dict[str, H3Module]:
    mods = (
        H3Module(
            id="lens/deadpan_1989_educational",
            title="1989 Deadpan Educational Film",
            description="Invisible HiddenPreamble lens treating surreal anomalies with stiff bureaucratic normalcy.",
            kind="lens",
            tags=("comedy", "surreal", "preamble"),
            families=RECIPE_FAMILIES,
            language=LanguageChannel(
                hidden_preamble=(
                    "Shot as a deadpan 1989 municipal training film; every participant treats extreme "
                    "physical, acoustic, and material anomalies with calm bureaucratic routine."
                ),
                preamble_mode="append",
            ),
        ),
        H3Module(
            id="lens/found_footage_unflinching",
            title="Unflinching Found Footage",
            description="Invisible HiddenPreamble lens holding steady observational documentation despite chaos.",
            kind="lens",
            tags=("documentary", "uncanny", "preamble"),
            families=RECIPE_FAMILIES,
            language=LanguageChannel(
                hidden_preamble=(
                    "Unscripted raw camcorder observation; figures remain matter-of-fact without pausing "
                    "for the camera while impossible surroundings continue undisturbed."
                ),
                preamble_mode="append",
            ),
        ),
        H3Module(
            id="atom/vhs_sensor_grain_only",
            title="VHS Sensor & Grain Slice (L15–24)",
            description="Early-mid layer sensor texture slice from vhs_1991_camcorder leaving scene physics intact.",
            kind="atom",
            tags=("sensor", "retro", "optics"),
            families=RECIPE_FAMILIES,
            encoder_steers=(
                EncoderSteerItem(
                    vector="vhs_1991_camcorder",
                    strength=0.85,
                    layers=(15, 24),
                    layer_weighting="snr",
                    erasure_strength=0.45,
                    target="scene_only",
                ),
            ),
        ),
        H3Module(
            id="atom/direct_flash_optics_only",
            title="90s Direct Xenon Flash Slice (L15–24)",
            description="Hard on-camera flash optical slice without rewriting props or environment.",
            kind="atom",
            tags=("lighting", "optics"),
            families=RECIPE_FAMILIES,
            encoder_steers=(
                EncoderSteerItem(
                    vector="look_direct_1990s_flash",
                    strength=0.90,
                    layers=(15, 24),
                    layer_weighting="snr",
                    erasure_strength=0.45,
                    target="scene_only",
                ),
            ),
        ),
        H3Module(
            id="atom/strip_studio_gloss",
            title="Strip Synthetic Studio Gloss (Eraser)",
            description="High-erasure utility atom stripping synthetic glossy LLM sheen without imposing a look.",
            kind="atom",
            tags=("utility", "eraser"),
            families=RECIPE_FAMILIES,
            encoder_steers=(
                EncoderSteerItem(
                    vector="de_llm_slop",
                    strength=0.0,
                    layer_weighting="snr",
                    erasure_strength=0.70,
                    target="scene_only",
                ),
            ),
        ),
        H3Module(
            id="rig/dream_loosen",
            title="Dream Loosen Refs (rel @ 0.33 + aug 0.85)",
            description="Drops reference lock after flow midpoint and lowers reference cleanliness so surreal swaps take hold.",
            kind="rig",
            tags=("rig", "surreal"),
            families=VIDEO_RECIPE_FAMILIES,
            rig=RigChannel(
                release_end_percent=0.33,
                visual_cond_noise_aug=0.85,
            ),
        ),
        H3Module(
            id="rig/portrait_lock",
            title="Portrait Lock Refs (rel @ 1.0)",
            description="Holds <Picture N> and frame references pinned all the way to step 0.",
            kind="rig",
            tags=("rig", "lock"),
            families=VIDEO_RECIPE_FAMILIES,
            rig=RigChannel(
                release_end_percent=1.0,
            ),
        ),
        H3Module(
            id="route/keep_subject_warp_world",
            title="1x Split: Keep Subject, Warp World",
            description="SelfMaskRouter isolates foreground subject while background transforms cleanly in 1x.",
            kind="route",
            tags=("route", "spatial", "1x"),
            families=VIDEO_RECIPE_FAMILIES,
            route=RouteChannel(
                spatial_split="keep_subject_warp_world",
            ),
        ),
        H3Module(
            id="route/warp_subject_keep_world",
            title="1x Split: Warp Subject, Keep World",
            description="SelfMaskRouter isolates the foreground subject so subject morphs and wardrobe swaps transform the person while the room and lighting stay intact in 1x.",
            kind="route",
            tags=("route", "spatial", "subject", "1x"),
            families=VIDEO_RECIPE_FAMILIES,
            route=RouteChannel(
                spatial_split="warp_subject_keep_world",
            ),
        ),
        H3Module(
            id="route/cursed_audio_deadpan_faces",
            title="1x Split: Cursed Audio / Deadpan Faces",
            description="Routes soundscape separately from visual prose with aud_to_vid_gain=0.0 and preserved lip sync.",
            kind="route",
            tags=("route", "audio", "1x"),
            families=VIDEO_RECIPE_FAMILIES,
            route=RouteChannel(
                query_router_mode="sections_by_modality",
                aud_to_vid_gain=0.0,
                aud_to_vid_mode="preserve_lip_sync",
            ),
        ),
        H3Module(
            id="route/sound_drives_motion",
            title="ARTIC_9 Sound-Drives-Motion Boost",
            description="Boosts sound-to-sight articulation heads (ARTIC_9) in a single pass.",
            kind="route",
            tags=("route", "articulation", "audio"),
            families=VIDEO_RECIPE_FAMILIES,
            route=RouteChannel(
                articulation_mode="boost_articulation",
                articulation_gain=1.6,
            ),
        ),
    )
    return {m.id: m for m in mods}


def _built_in_recipes() -> dict[str, H3Module]:
    # Every built-in below carries a video-only `route/*`, `rig/*` or audio channel, so none declares
    # `h3_image` (TQ-13). `lens/*` (hidden_preamble, text-only) and `rig/*` (refs only) never run in the
    # same workflow (TQ-11), so each recipe keeps whichever one its title/description is built on.
    recs = (
        H3Module(
            id="recipe/aspic_room_real_person",
            title="Aspic Room + Real Person",
            description="Shallow 2-step recipe: encase the environment in translucent gelatin aspic while keeping the subject intact.",
            kind="recipe",
            tags=("surreal", "look", "route"),
            families=VIDEO_RECIPE_FAMILIES,
            composition=(
                CompositionStep(ref="concept/gelatin_aspic_world", strength_scale=1.0),
                CompositionStep(ref="route/keep_subject_warp_world"),
            ),
        ),
        H3Module(
            id="recipe/haunted_dental_broadcast",
            title="3 AM Haunted Dental Broadcast",
            description="Text-to-video 4-channel recipe: deadpan 1989 training lens + VHS sensor slice + marionette twitch + shortwave numbers station + split audio.",
            kind="recipe",
            tags=("wtf", "surreal", "4channel"),
            families=VIDEO_RECIPE_FAMILIES,
            composition=(
                CompositionStep(ref="lens/deadpan_1989_educational"),
                CompositionStep(ref="atom/vhs_sensor_grain_only"),
                CompositionStep(ref="concept/marionette_string_twitch", strength_scale=1.0),
                CompositionStep(ref="concept/shortwave_numbers_radio", strength_scale=1.1),
                CompositionStep(ref="route/cursed_audio_deadpan_faces"),
            ),
        ),
        H3Module(
            id="recipe/haunted_dental_aspic_locked",
            title="Locked Aspic Dental Broadcast",
            description="Reference-locked Haunted Dental Broadcast: VHS sensor slice + marionette twitch + shortwave numbers station + split audio, plus gelatin aspic and a locked portrait ref (no text-only lens: a ref picture drops it).",
            kind="recipe",
            tags=("wtf", "4channel"),
            families=VIDEO_RECIPE_FAMILIES,
            composition=(
                CompositionStep(ref="atom/vhs_sensor_grain_only"),
                CompositionStep(ref="concept/marionette_string_twitch", strength_scale=1.0),
                CompositionStep(ref="concept/shortwave_numbers_radio", strength_scale=1.1),
                CompositionStep(ref="route/cursed_audio_deadpan_faces"),
                CompositionStep(ref="concept/gelatin_aspic_world", strength_scale=0.75, layers=(25, 36)),
                CompositionStep(ref="rig/portrait_lock"),
            ),
        ),
        H3Module(
            id="recipe/deli_fever_broadcast",
            title="Deli Fever Educational Tape",
            description="Text-to-video: deadpan 1989 film lens + deli-meat architecture + boneless ragdoll folding + rubber-duck cartoon Foley + split audio.",
            kind="recipe",
            tags=("wtf", "4channel"),
            families=VIDEO_RECIPE_FAMILIES,
            composition=(
                CompositionStep(ref="lens/deadpan_1989_educational"),
                CompositionStep(ref="concept/deli_meat_world", strength_scale=0.75),
                CompositionStep(ref="concept/polite_ragdoll_fold", strength_scale=0.75),
                CompositionStep(ref="concept/rubber_duck_cartoon_foley", strength_scale=1.0),
                CompositionStep(ref="route/cursed_audio_deadpan_faces"),
            ),
        ),
        H3Module(
            id="recipe/ps1_cursed_training_tape",
            title="1998 PS1 Dupe Training Tape",
            description="32-bit PS1 vertex jitter + cascading cloned props + dial-up modem screech & phantom laugh track + dream-loosened refs.",
            kind="recipe",
            tags=("wtf", "retro", "3d"),
            families=VIDEO_RECIPE_FAMILIES,
            composition=(
                CompositionStep(ref="concept/ps1_lowpoly_vertex_jitter", strength_scale=0.9),
                CompositionStep(ref="concept/prop_clone_cascade", strength_scale=0.85),
                CompositionStep(ref="concept/modem_screech_laugh_track", strength_scale=1.0),
                CompositionStep(ref="rig/dream_loosen"),
            ),
        ),
        H3Module(
            id="recipe/velvet_eyes_split_audio",
            title="Velvet Eyes Split-Audio Broadcast",
            description="Text-to-video: unflinching found-footage lens + staring taxidermy-velvet room + haunted shortwave radio on isolated split-audio routing.",
            kind="recipe",
            tags=("wtf", "audio", "4channel"),
            families=VIDEO_RECIPE_FAMILIES,
            composition=(
                CompositionStep(ref="lens/found_footage_unflinching"),
                CompositionStep(ref="concept/googly_eye_velvet_taxidermy", strength_scale=1.0),
                CompositionStep(ref="concept/shortwave_numbers_radio", strength_scale=1.0),
                CompositionStep(ref="route/cursed_audio_deadpan_faces"),
            ),
        ),
    )
    return {r.id: r for r in recs}


BUILT_IN_MODULES: dict[str, H3Module] = _built_in_modules()
BUILT_IN_RECIPES: dict[str, H3Module] = _built_in_recipes()


@dataclasses.dataclass(frozen=True)
class ChannelStrip:
    """One fader channel on a macro/mixer preset pointing at a single-bus `.safetensors` stem."""

    vector: str
    strength: float | None = None
    mode: str = "add_norm_matched_erasure"
    bus: str | None = None
    target: str | None = None
    fields: tuple[str, ...] | None = None
    streams: str | None = None
    block_band: str | None = None
    needs_ref_release: bool | None = None
    start_percent: float = 0.0
    end_percent: float = 1.0
    hold_words: str = ""
    hold_alpha: float = 1.0
    allow_recipe_mismatch: bool = True
    edit_pass: str | None = None
    envelope_kind: str = "static"
    layers: tuple[int, int] | None = None


@dataclasses.dataclass(frozen=True)
class MacroChannelPreset:
    """Multi-strip macro preset combining single-bus vectors + optional `prompt_patch`."""

    name: str
    description: str
    strips: tuple[ChannelStrip, ...]
    prompt_patch: str = ""


BUILT_IN_MACRO_PRESETS: dict[str, MacroChannelPreset] = {
    "pyro_action": MacroChannelPreset(
        name="pyro_action",
        description="Pyrotechnic fireball chain explosions (Motion/Look) + klaxon & blast shockwave (Audio).",
        strips=(
            ChannelStrip(vector="pyro_chain_explosions", strength=1.15),
            ChannelStrip(vector="pyro_klaxon_audio", strength=1.10),
        ),
    ),
    "cathedral_opera": MacroChannelPreset(
        name="cathedral_opera",
        description="Full-chest operatic vocal projection (Audio vocal) + vast stone cathedral acoustics (Audio space).",
        strips=(
            ChannelStrip(vector="operatic_bellow", strength=1.15),
            ChannelStrip(vector="reverb_cathedral", strength=1.10),
        ),
    ),
    "blizzard_gale": MacroChannelPreset(
        name="blizzard_gale",
        description="Whiteout snowdrifts (Look) + horizontal hurricane wind gale (Motion).",
        strips=(
            ChannelStrip(vector="heavy_blizzard", strength=1.10),
            ChannelStrip(vector="wind_tunnel_gale", strength=1.05),
        ),
    ),
    "uv_club_rave": MacroChannelPreset(
        name="uv_club_rave",
        description="Ultraviolet fluorescence (Look) + club strobe pulse with optional ambient bass patch.",
        strips=(
            ChannelStrip(vector="blacklight_uv_rave", strength=0.95),
            ChannelStrip(vector="strobe_club_pulse", strength=0.80),
        ),
        prompt_patch="overall_soundscape: Deep muffled club sub-bass thumping beneath crisp room acoustics.",
    ),
    "wool_whisper": MacroChannelPreset(
        name="wool_whisper",
        description="Tactile knitted wool world (Look) + intimate close-mic ASMR foley & whisper (Audio).",
        strips=(
            ChannelStrip(vector="knitted_wool_world", strength=1.05),
            ChannelStrip(vector="whisper_asmr", strength=0.90),
        ),
    ),
    "cyber_downpour": MacroChannelPreset(
        name="cyber_downpour",
        description="Rain-soaked neon metropolis streets (Look + Weather).",
        strips=(
            ChannelStrip(vector="cyberpunk_neon_rain", strength=0.90, layers=(15, 25)),
            ChannelStrip(vector="env_torrential_rain_drench", strength=0.80, layers=(26, 36)),
        ),
    ),
    "abyssal_reef": MacroChannelPreset(
        name="abyssal_reef",
        description="Deep bioluminescent coral ocean world (Look).",
        strips=(
            ChannelStrip(vector="underwater_submerged", strength=0.80, layers=(15, 25)),
            ChannelStrip(vector="bioluminescent_glow", strength=0.75, layers=(15, 25)),
            ChannelStrip(vector="sunken_coral_reef", strength=0.85, layers=(26, 36)),
        ),
    ),
    "clay_chaos": MacroChannelPreset(
        name="clay_chaos",
        description="Frantic handcrafted stop-motion clay mayhem (Look + Motion).",
        strips=(
            ChannelStrip(vector="claymation_stopmotion", strength=1.05),
            ChannelStrip(vector="chaos_panic", strength=0.95),
        ),
    ),
    "docu_blackout": MacroChannelPreset(
        name="docu_blackout",
        description="Emergency flashlight beam + urgent documentary handheld zoom (Look + Motion, Video).",
        strips=(
            ChannelStrip(vector="power_outage_flashlight", strength=1.05),
            ChannelStrip(vector="handheld_documentary_zoom", strength=0.95),
        ),
    ),
    "retro_infomercial": MacroChannelPreset(
        name="retro_infomercial",
        description="1991 late-night VHS infomercial meltdown (Look + Motion + Audio, Video).",
        strips=(
            ChannelStrip(vector="vhs_1991_camcorder", strength=0.85, layers=(15, 25)),
            ChannelStrip(vector="infomercial_fail", strength=0.85),
            ChannelStrip(vector="auctioneer_rapid_patter", strength=0.85, layers=(26, 36)),
        ),
    ),
    "zero_g_chrome": MacroChannelPreset(
        name="zero_g_chrome",
        description="Weightless floating subjects + rippling liquid chrome (Motion + Look).",
        strips=(
            ChannelStrip(vector="zero_gravity", strength=1.00),
            ChannelStrip(vector="mercury_liquid_chrome", strength=1.00),
        ),
    ),
    "candlelit_miniature": MacroChannelPreset(
        name="candlelit_miniature",
        description="Warm flickering candlelight + shallow tilt-shift tabletop diorama (Look).",
        strips=(
            ChannelStrip(vector="look_amber_candlelight", strength=1.00),
            ChannelStrip(vector="miniature_tiltshift", strength=1.00),
        ),
    ),
    "fever_muppet_opera": MacroChannelPreset(
        name="fever_muppet_opera",
        description="Melting Salvador-Dali felt puppet hallucination belting soaring classical opera arias (Look + Audio, Video).",
        strips=(
            ChannelStrip(vector="felt_muppet", strength=0.85),
            ChannelStrip(vector="fever_melt", strength=0.75, layers=(15, 25)),
            ChannelStrip(vector="operatic_bellow", strength=0.90, layers=(26, 36)),
        ),
    ),
    "xray_magnetic_lift": MacroChannelPreset(
        name="xray_magnetic_lift",
        description="Translucent skeletal X-ray fluoroscope view with weightless zero-gravity drift and flying magnetized hardware (Look + Motion).",
        strips=(
            ChannelStrip(vector="x_ray_fluoroscope", strength=0.85),
            ChannelStrip(vector="magnetic_attraction", strength=0.80, layers=(15, 25)),
            ChannelStrip(vector="zero_gravity", strength=0.80, layers=(26, 36)),
        ),
    ),
    "balloon_gale_auction": MacroChannelPreset(
        name="balloon_gale_auction",
        description="Oversized bobbing latex balloon head fighting hurricane wind gusts while rattling breakneck auctioneer patter (Look + Motion + Audio, Video).",
        strips=(
            ChannelStrip(vector="balloon_head_inflate", strength=0.85),
            ChannelStrip(vector="wind_tunnel_gale", strength=0.80, layers=(15, 25)),
            ChannelStrip(vector="auctioneer_rapid_patter", strength=0.85, layers=(26, 36)),
        ),
    ),
    "rubber_hose_liftoff": MacroChannelPreset(
        name="rubber_hose_liftoff",
        description="1930s monochrome ink-and-cel cartoon figures rocketing vertically skyward amid blaring emergency klaxons (Look + Motion + Audio, Video).",
        strips=(
            ChannelStrip(vector="rubber_hose_1930s", strength=1.05),
            ChannelStrip(vector="sudden_takeoff_flight", strength=0.95),
            ChannelStrip(vector="pyro_klaxon_audio", strength=0.95),
        ),
    ),
    "helium_balloon_puppet": MacroChannelPreset(
        name="helium_balloon_puppet",
        description="Glossy inflated latex balloon head yanked on taut overhead marionette strings speaking in a squeaky helium chipmunk voice (Look + Motion + Audio, Video).",
        strips=(
            ChannelStrip(vector="balloon_head_inflate", strength=0.80),
            ChannelStrip(vector="marionette_string_twitch", strength=0.80, layers=(15, 25)),
            ChannelStrip(vector="helium_squeak_voice", strength=0.85, layers=(26, 36)),
        ),
    ),
    "kintsugi_butterfly_swarm": MacroChannelPreset(
        name="kintsugi_butterfly_swarm",
        description="Fractured gold-seamed porcelain figures bursting with fluttering butterflies in weightless zero-gravity drift (Look + Motion).",
        strips=(
            ChannelStrip(vector="cracked_porcelain_kintsugi", strength=0.95),
            ChannelStrip(vector="butterfly_swarm_eruption", strength=0.85, layers=(15, 25)),
            ChannelStrip(vector="zero_gravity", strength=0.80, layers=(26, 36)),
        ),
    ),
    "aspic_numbers_station": MacroChannelPreset(
        name="aspic_numbers_station",
        description="Wobbling translucent gelatin aspic world on grainy security CCTV over haunted shortwave numbers-station radio (Look + Audio, Video).",
        strips=(
            ChannelStrip(vector="gelatin_aspic_world", strength=1.15),
            ChannelStrip(vector="cursed_cctv", strength=0.80, layers=(15, 25)),
            ChannelStrip(vector="shortwave_numbers_radio", strength=1.05),
        ),
    ),
    "mycelium_prism_cathedral": MacroChannelPreset(
        name="mycelium_prism_cathedral",
        description="Lush shelf-mushroom fungal overgrowth fractured through kaleidoscope prism mirrors inside echoing cathedral acoustics (Look + Audio, Video).",
        strips=(
            ChannelStrip(vector="mycelium_fungal_overgrowth", strength=1.05),
            ChannelStrip(vector="prismatic_kaleidoscope_mirrors", strength=0.85),
            ChannelStrip(vector="reverb_cathedral", strength=1.05),
        ),
    ),
    "deli_ragdoll_squeak": MacroChannelPreset(
        name="deli_ragdoll_squeak",
        description="Glistening deli-counter meat architecture (Look) + polite boneless broken-ragdoll folding (Motion) + wet rubber-duck & slide-whistle cartoon Foley (Audio).",
        strips=(
            ChannelStrip(vector="deli_meat_world", strength=1.15),
            ChannelStrip(vector="polite_ragdoll_fold", strength=0.80),
            ChannelStrip(vector="rubber_duck_cartoon_foley", strength=1.05),
        ),
    ),
    "ps1_dupe_glitch": MacroChannelPreset(
        name="ps1_dupe_glitch",
        description="1998 32-bit PS1 low-poly Gouraud vertex jitter (Look) + props splitting open into cascading miniature clone piles (Motion) + 56k dial-up modem screech & phantom sitcom applause (Audio).",
        strips=(
            ChannelStrip(vector="ps1_lowpoly_vertex_jitter", strength=1.10),
            ChannelStrip(vector="prop_clone_cascade", strength=0.90),
            ChannelStrip(vector="modem_screech_laugh_track", strength=1.00),
        ),
    ),
    "velvet_eyes_infomercial": MacroChannelPreset(
        name="velvet_eyes_infomercial",
        description="Damp tufted taxidermy-velvet rooms sprouting staring glass googly eyes (Look) + clumsy slapstick infomercial fumbling (Motion) + dial-up modem screech & phantom sitcom laugh-track (Audio).",
        strips=(
            ChannelStrip(vector="googly_eye_velvet_taxidermy", strength=1.15),
            ChannelStrip(vector="infomercial_fail", strength=0.80),
            ChannelStrip(vector="modem_screech_laugh_track", strength=1.00),
        ),
    ),
    "cutaway_zero_g_squeak": MacroChannelPreset(
        name="cutaway_zero_g_squeak",
        description="1970s educational-film translucent anatomical cutaway overlays (Look) + weightless floating zero-gravity drift (Motion) + wet rubber-duck & slide-whistle cartoon Foley (Audio).",
        strips=(
            ChannelStrip(vector="vintage_anatomical_cutaway", strength=1.10),
            ChannelStrip(vector="zero_gravity", strength=0.85),
            ChannelStrip(vector="rubber_duck_cartoon_foley", strength=1.00),
        ),
    ),
}


def _normalize_families(raw: Any, default: tuple[str, ...] = RECIPE_FAMILIES) -> tuple[str, ...]:
    if not raw:
        return default
    if isinstance(raw, str):
        items = [raw]
    else:
        items = list(raw)
    valid: list[str] = []
    for x in items:
        s = str(x or "").strip()
        if not s:
            continue
        try:
            valid.append(normalize_family(s))
        except ValueError:
            continue
    return normalize_families(valid, default=default) if valid else default


def _module_from_macro(preset: MacroChannelPreset) -> H3Module:
    steers = tuple(
        EncoderSteerItem(
            vector=st.vector,
            strength=float(st.strength if st.strength is not None else 1.0),
            layers=st.layers,
            target=str(st.target or "auto"),
        )
        for st in preset.strips
    )
    patch_txt = str(preset.prompt_patch or "").strip()
    addon_target = "soundscape"
    if patch_txt.lower().startswith("overall_soundscape:"):
        patch_txt = patch_txt.split(":", 1)[1].strip()
    lang = (
        LanguageChannel(prompt_addon=patch_txt, prompt_addon_target=addon_target, prompt_addon_mode="append")
        if patch_txt
        else None
    )
    has_video_only = any(_norm_vec_key(st.vector).lower() in _NON_IMAGE_LOWER for st in preset.strips)
    # A soundscape `prompt_patch` is dropped on h3_image (TQ-13), so a macro carrying one is video-only.
    has_video_only = has_video_only or lang is not None
    fams = VIDEO_RECIPE_FAMILIES if has_video_only else RECIPE_FAMILIES
    return H3Module(
        id=f"recipe/{preset.name}",
        title=preset.name.replace("_", " ").title(),
        description=preset.description,
        kind="recipe",
        tags=("macro",),
        families=fams,
        language=lang,
        encoder_steers=steers,
    )


def _parse_module_toml(path: Path) -> H3Module:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    mod_tbl = data.get("module") if isinstance(data.get("module"), Mapping) else data
    mod_id = str(mod_tbl.get("id") or f"{mod_tbl.get('kind', 'recipe')}/{path.stem}").strip()
    kind = str(mod_tbl.get("kind") or ("recipe" if "composition" in data else "atom")).strip().lower()
    if kind not in MODULE_KINDS:
        raise ValueError(f"{path.name}: invalid module kind {kind!r}; expected one of {MODULE_KINDS}")
    title = str(mod_tbl.get("title") or path.stem.replace("_", " ").title()).strip()
    desc = str(mod_tbl.get("description") or "").strip()
    tags = tuple(str(t).strip() for t in (mod_tbl.get("tags") or ()) if str(t).strip())
    fams = _normalize_families(mod_tbl.get("families"))

    lang_raw = data.get("language")
    language: LanguageChannel | None = None
    if isinstance(lang_raw, Mapping):
        language = LanguageChannel(
            hidden_preamble=(str(lang_raw["hidden_preamble"]) if lang_raw.get("hidden_preamble") else None),
            preamble_mode=str(lang_raw.get("preamble_mode") or "append"),
            prompt_addon=(str(lang_raw["prompt_addon"]) if lang_raw.get("prompt_addon") else None),
            prompt_addon_target=str(lang_raw.get("prompt_addon_target") or "soundscape"),
            prompt_addon_mode=str(lang_raw.get("prompt_addon_mode") or "append"),
            heylook_preset=(str(lang_raw["heylook_preset"]) if lang_raw.get("heylook_preset") else None),
        )

    steers: list[EncoderSteerItem] = []
    for raw_st in data.get("encoder_steers") or ():
        layers_raw = raw_st.get("layers")
        layers_t: tuple[int, int] | None = None
        if isinstance(layers_raw, (list, tuple)) and len(layers_raw) == 2:
            layers_t = (int(layers_raw[0]), int(layers_raw[1]))
        er_raw = raw_st.get("erasure_strength")
        steers.append(
            EncoderSteerItem(
                vector=str(raw_st["vector"]),
                strength=float(raw_st.get("strength", 1.0)),
                layers=layers_t,
                layer_weighting=str(raw_st.get("layer_weighting") or "snr"),
                erasure_strength=(float(er_raw) if er_raw is not None else None),
                target=str(raw_st.get("target") or "auto"),
                protect_dialogue=bool(raw_st.get("protect_dialogue", True)),
            )
        )

    rig_raw = data.get("rig")
    rig: RigChannel | None = None
    if isinstance(rig_raw, Mapping):
        rig = RigChannel(
            release_end_percent=(
                float(rig_raw["release_end_percent"])
                if rig_raw.get("release_end_percent") is not None
                else None
            ),
            release_video_end_percent=(
                float(rig_raw["release_video_end_percent"])
                if rig_raw.get("release_video_end_percent") is not None
                else None
            ),
            release_audio_end_percent=(
                float(rig_raw["release_audio_end_percent"])
                if rig_raw.get("release_audio_end_percent") is not None
                else None
            ),
            visual_cond_noise_aug=(
                float(rig_raw["visual_cond_noise_aug"])
                if rig_raw.get("visual_cond_noise_aug") is not None
                else None
            ),
        )

    route_raw = data.get("route")
    route: RouteChannel | None = None
    if isinstance(route_raw, Mapping):
        route = RouteChannel(
            query_router_mode=(str(route_raw["query_router_mode"]) if route_raw.get("query_router_mode") else None),
            aud_to_vid_gain=(
                float(route_raw["aud_to_vid_gain"])
                if route_raw.get("aud_to_vid_gain") is not None
                else None
            ),
            aud_to_vid_mode=(str(route_raw["aud_to_vid_mode"]) if route_raw.get("aud_to_vid_mode") else None),
            audio_world_prompt=(str(route_raw["audio_world_prompt"]) if route_raw.get("audio_world_prompt") else None),
            spatial_split=(str(route_raw["spatial_split"]) if route_raw.get("spatial_split") else None),
            articulation_mode=(str(route_raw["articulation_mode"]) if route_raw.get("articulation_mode") else None),
            articulation_gain=(
                float(route_raw["articulation_gain"])
                if route_raw.get("articulation_gain") is not None
                else None
            ),
            guider_mode=(str(route_raw["guider_mode"]) if route_raw.get("guider_mode") else None),
        )

    comp: list[CompositionStep] = []
    for raw_c in data.get("composition") or ():
        layers_c = raw_c.get("layers")
        layers_ct = (int(layers_c[0]), int(layers_c[1])) if isinstance(layers_c, (list, tuple)) and len(layers_c) == 2 else None
        er_c = raw_c.get("erasure_strength")
        comp.append(
            CompositionStep(
                ref=str(raw_c["ref"]),
                strength_scale=float(raw_c.get("strength_scale", 1.0)),
                layers=layers_ct,
                erasure_strength=(float(er_c) if er_c is not None else None),
                enabled=bool(raw_c.get("enabled", True)),
            )
        )

    return H3Module(
        id=mod_id,
        title=title,
        description=desc,
        kind=kind,
        tags=tags,
        families=fams,
        language=language,
        encoder_steers=tuple(steers),
        rig=rig,
        route=route,
        composition=tuple(comp),
    )


def load_module_registry(
    *,
    extra_dirs: Sequence[str | Path] = (),
    include_midlayer: bool = True,
    include_macros: bool = True,
) -> dict[str, H3Module]:
    """Load built-in modules, auto-registered `midlayer/` concepts, macro presets, and TOML recipes."""
    reg: dict[str, H3Module] = {}
    reg.update(BUILT_IN_MODULES)

    if include_midlayer:
        for rel in list_midlayer_vector_files():
            stem = midlayer_stem_from_path(rel)
            if not stem:
                continue
            meta: dict[str, Any] = {}
            try:
                p = resolve_midlayer_vector_path(rel)
                meta = read_midlayer_metadata(p)
            except Exception:
                meta = {}
            rt = meta.get("routing") if isinstance(meta.get("routing"), Mapping) else {}
            bus = str(rt.get("bus") or "look").strip().lower()
            target = str(rt.get("target") or "scene_only").strip().lower()
            is_video_only = stem.lower() in _NON_IMAGE_LOWER or bus == "audio" or target == "soundscape_only"
            default_fams = VIDEO_RECIPE_FAMILIES if is_video_only else RECIPE_FAMILIES
            raw_fams = rt.get("families")
            fams = _normalize_families(raw_fams, default=default_fams)
            if is_video_only:
                fams = tuple(f for f in fams if f != "h3_image") or VIDEO_RECIPE_FAMILIES
            raw_des = rt.get("default_erasure_strength")
            des_val = float(raw_des) if raw_des is not None else None
            reg[f"concept/{stem}"] = H3Module(
                id=f"concept/{stem}",
                title=stem.replace("_", " ").title(),
                description=str(meta.get("quality") or f"Universal Qwen3-VL mid-layer concept ({bus})"),
                kind="concept",
                tags=(bus, "midlayer"),
                families=fams,
                encoder_steers=(
                    EncoderSteerItem(
                        vector=rel,
                        strength=float(rt.get("default_strength", 1.0)),
                        layer_weighting="snr",
                        erasure_strength=des_val,
                        target=target,
                    ),
                ),
            )

    if include_macros:
        for slug, preset in BUILT_IN_MACRO_PRESETS.items():
            mod = _module_from_macro(preset)
            reg[mod.id] = mod

    reg.update(BUILT_IN_RECIPES)

    dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for d in (PROMPT_RECIPE_DIR, USER_RECIPE_DIR, *_extra_recipe_dirs(), *(Path(x) for x in extra_dirs)):
        try:
            rd = d.resolve()
        except OSError:
            continue
        if rd.is_dir() and rd not in seen_dirs:
            seen_dirs.add(rd)
            dirs.append(rd)
    for d in dirs:
        for tp in sorted(d.glob("*.toml")):
            if tp.name.startswith((".", "_")):
                continue
            mod = _parse_module_toml(tp)
            reg[mod.id] = mod

    return reg


def _lookup_module(ref: str, registry: Mapping[str, H3Module]) -> H3Module:
    key = str(ref or "").strip()
    if key in registry:
        return registry[key]
    for prefix in ("recipe/", "concept/", "atom/", "lens/", "rig/", "route/"):
        cand = f"{prefix}{key}"
        if cand in registry:
            return registry[cand]
    raise KeyError(f"Unknown H3 module ref: {ref!r}")


def resolve_modules(
    refs: Sequence[str | CompositionStep],
    *,
    family: str = "video",
    registry: Mapping[str, H3Module] | None = None,
    overrides: Mapping[str, Any] | None = None,
    has_picture_ref: bool = False,
    has_video_ref: bool = False,
    has_audio_ref: bool = False,
) -> ResolvedH3Patch:
    """Flatten a ragged list of modules/recipes left-to-right into a family-fitted `ResolvedH3Patch`."""
    fam = normalize_family(family or "video")
    reg = registry if registry is not None else load_module_registry()

    expanded_leaves: list[tuple[H3Module, float, tuple[int, int] | None, float | None]] = []
    expanded_count = 0

    def _visit(
        step: str | CompositionStep,
        depth: int,
        path_stack: tuple[str, ...],
        scale_acc: float,
        layers_ovr: tuple[int, int] | None,
        erasure_ovr: float | None,
    ) -> None:
        nonlocal expanded_count
        if depth > MAX_COMPOSITION_DEPTH:
            raise ValueError(
                f"Module composition exceeded MAX_COMPOSITION_DEPTH={MAX_COMPOSITION_DEPTH}: {' -> '.join(path_stack)}"
            )
        comp = CompositionStep(ref=step) if isinstance(step, str) else step
        if not comp.enabled:
            return
        mod = _lookup_module(comp.ref, reg)
        if mod.id in path_stack:
            raise ValueError(f"Cycle detected in module composition: {' -> '.join((*path_stack, mod.id))}")
        expanded_count += 1
        if expanded_count > MAX_EXPANDED_MODULES:
            raise ValueError(f"Module composition exceeded MAX_EXPANDED_MODULES={MAX_EXPANDED_MODULES}")

        eff_scale = scale_acc * float(comp.strength_scale)
        eff_layers = comp.layers if comp.layers is not None else layers_ovr
        eff_erasure = comp.erasure_strength if comp.erasure_strength is not None else erasure_ovr

        if mod.composition:
            for child in mod.composition:
                _visit(child, depth + 1, (*path_stack, mod.id), eff_scale, eff_layers, eff_erasure)
        has_inline_payload = bool(mod.language or mod.encoder_steers or mod.rig or mod.route)
        if has_inline_payload:
            expanded_leaves.append((mod, eff_scale, eff_layers, eff_erasure))

    for r in refs:
        _visit(r, 1, (), 1.0, None, None)

    sources: dict[str, str] = {}
    shadowed: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    resolved_ids: list[str] = []

    lang_fields: dict[str, Any] = {
        "hidden_preamble": None,
        "preamble_mode": "append",
        "prompt_addon": None,
        "prompt_addon_target": "soundscape",
        "prompt_addon_mode": "append",
        "heylook_preset": None,
    }
    rig_fields: dict[str, Any] = {
        "release_end_percent": None,
        "release_video_end_percent": None,
        "release_audio_end_percent": None,
        "visual_cond_noise_aug": None,
    }
    route_fields: dict[str, Any] = {
        "query_router_mode": None,
        "aud_to_vid_gain": None,
        "aud_to_vid_mode": None,
        "audio_world_prompt": None,
        "spatial_split": None,
        "articulation_mode": None,
        "articulation_gain": None,
        "guider_mode": None,
    }
    steers_by_key: dict[str, EncoderSteerItem] = {}
    steer_order: list[str] = []

    def _set_scalar(
        bag: dict[str, Any],
        prefix: str,
        field: str,
        value: Any,
        src_id: str,
    ) -> None:
        if value is None:
            return
        fq = f"{prefix}.{field}"
        if bag[field] is not None:
            shadowed.append(
                {
                    "field": fq,
                    "old_source": sources.get(fq),
                    "new_source": src_id,
                    "old_value": bag[field],
                    "new_value": value,
                }
            )
        bag[field] = value
        sources[fq] = src_id

    for mod, eff_scale, eff_layers, eff_erasure in expanded_leaves:
        if fam not in mod.families:
            dropped.append(
                {
                    "id": mod.id,
                    "channel": "module",
                    "reason": f"family {fam!r} not in {list(mod.families)}",
                }
            )
            continue

        resolved_ids.append(mod.id)

        if mod.language is not None:
            lg = mod.language
            if lg.hidden_preamble:
                old_pre = lang_fields["hidden_preamble"]
                if old_pre and lg.preamble_mode == "replace":
                    shadowed.append(
                        {
                            "field": "language.hidden_preamble",
                            "old_source": sources.get("language.hidden_preamble"),
                            "new_source": mod.id,
                        }
                    )
                lang_fields["hidden_preamble"] = _join_text(old_pre, lg.hidden_preamble, lg.preamble_mode)
                lang_fields["preamble_mode"] = lg.preamble_mode
                sources["language.hidden_preamble"] = mod.id
            if lg.prompt_addon:
                if fam == "h3_image" and lg.prompt_addon_target in ("soundscape", "music"):
                    dropped.append(
                        {
                            "id": mod.id,
                            "channel": "language.prompt_addon",
                            "reason": f"{lg.prompt_addon_target} prompt_addon incompatible with h3_image",
                        }
                    )
                else:
                    old_add = lang_fields["prompt_addon"]
                    if old_add and lg.prompt_addon_mode == "replace":
                        shadowed.append(
                            {
                                "field": "language.prompt_addon",
                                "old_source": sources.get("language.prompt_addon"),
                                "new_source": mod.id,
                            }
                        )
                    lang_fields["prompt_addon"] = _join_text(old_add, lg.prompt_addon, lg.prompt_addon_mode)
                    lang_fields["prompt_addon_target"] = lg.prompt_addon_target
                    lang_fields["prompt_addon_mode"] = lg.prompt_addon_mode
                    sources["language.prompt_addon"] = mod.id
            if lg.heylook_preset:
                _set_scalar(lang_fields, "language", "heylook_preset", lg.heylook_preset, mod.id)

        for st in mod.encoder_steers:
            vkey = _norm_vec_key(st.vector)
            vkey_low = vkey.lower()
            concept_mod = reg.get(f"concept/{vkey}")
            concept_bus = ""
            concept_target = ""
            if concept_mod is not None:
                for b_cand in ("audio", "motion", "look"):
                    if b_cand in concept_mod.tags:
                        concept_bus = b_cand
                        break
                if concept_mod.encoder_steers:
                    concept_target = str(concept_mod.encoder_steers[0].target or "").strip().lower()
            is_motion_or_camera = (
                concept_bus == "motion"
                or vkey_low == "handheld_documentary_zoom"
                or vkey_low.startswith(("motion_", "cam_", "camera_", "act_"))
            )
            is_audio_only = (
                st.target == "soundscape_only"
                or concept_bus == "audio"
                or concept_target == "soundscape_only"
                or (vkey_low in _NON_IMAGE_LOWER and not is_motion_or_camera)
            )
            is_non_image_vec = (
                is_audio_only
                or vkey_low in _NON_IMAGE_LOWER
                or (concept_mod is not None and "h3_image" not in concept_mod.families)
            )
            if fam == "h3_image" and is_non_image_vec:
                if is_audio_only:
                    drop_reason = "audio/soundscape vector incompatible with h3_image"
                elif is_motion_or_camera:
                    drop_reason = "video-only motion/camera vector incompatible with h3_image"
                else:
                    drop_reason = "video-only vector incompatible with h3_image"
                dropped.append(
                    {
                        "id": mod.id,
                        "channel": f"encoder_steers[{vkey}]",
                        "reason": drop_reason,
                    }
                )
                continue
            item_out = EncoderSteerItem(
                vector=st.vector,
                strength=round(float(st.strength) * eff_scale, 4),
                layers=eff_layers if eff_layers is not None else st.layers,
                layer_weighting=st.layer_weighting,
                erasure_strength=(eff_erasure if eff_erasure is not None else st.erasure_strength),
                target=st.target,
                protect_dialogue=st.protect_dialogue,
            )
            fq_st = f"encoder_steers[{vkey}]"
            if vkey in steers_by_key:
                shadowed.append(
                    {
                        "field": fq_st,
                        "old_source": sources.get(fq_st),
                        "new_source": mod.id,
                        "old_value": dataclasses.asdict(steers_by_key[vkey]),
                        "new_value": dataclasses.asdict(item_out),
                    }
                )
            else:
                steer_order.append(vkey)
            steers_by_key[vkey] = item_out
            sources[fq_st] = mod.id

        if mod.rig is not None:
            if fam == "h3_image":
                dropped.append(
                    {
                        "id": mod.id,
                        "channel": "rig",
                        "reason": "rig reference controls are video-only",
                    }
                )
            else:
                _set_scalar(rig_fields, "rig", "release_end_percent", mod.rig.release_end_percent, mod.id)
                _set_scalar(
                    rig_fields,
                    "rig",
                    "release_video_end_percent",
                    mod.rig.release_video_end_percent,
                    mod.id,
                )
                _set_scalar(
                    rig_fields,
                    "rig",
                    "release_audio_end_percent",
                    mod.rig.release_audio_end_percent,
                    mod.id,
                )
                _set_scalar(
                    rig_fields,
                    "rig",
                    "visual_cond_noise_aug",
                    mod.rig.visual_cond_noise_aug,
                    mod.id,
                )

        if mod.route is not None:
            if fam == "h3_image":
                dropped.append(
                    {
                        "id": mod.id,
                        "channel": "route",
                        "reason": "route attention controls are video-only",
                    }
                )
            else:
                rt = mod.route
                _set_scalar(route_fields, "route", "query_router_mode", rt.query_router_mode, mod.id)
                _set_scalar(route_fields, "route", "aud_to_vid_gain", rt.aud_to_vid_gain, mod.id)
                _set_scalar(route_fields, "route", "aud_to_vid_mode", rt.aud_to_vid_mode, mod.id)
                _set_scalar(route_fields, "route", "audio_world_prompt", rt.audio_world_prompt, mod.id)
                _set_scalar(route_fields, "route", "spatial_split", rt.spatial_split, mod.id)
                _set_scalar(route_fields, "route", "articulation_mode", rt.articulation_mode, mod.id)
                _set_scalar(route_fields, "route", "articulation_gain", rt.articulation_gain, mod.id)
                _set_scalar(route_fields, "route", "guider_mode", rt.guider_mode, mod.id)

    if overrides:
        ovr_lang = overrides.get("language")
        if isinstance(ovr_lang, Mapping):
            for k, v in ovr_lang.items():
                if k in lang_fields and v is not None:
                    _set_scalar(lang_fields, "language", k, v, "<overrides>")
        ovr_rig = overrides.get("rig")
        if isinstance(ovr_rig, Mapping) and fam != "h3_image":
            for k, v in ovr_rig.items():
                if k in rig_fields and v is not None:
                    _set_scalar(rig_fields, "rig", k, v, "<overrides>")
        ovr_route = overrides.get("route")
        if isinstance(ovr_route, Mapping) and fam != "h3_image":
            for k, v in ovr_route.items():
                if k in route_fields and v is not None:
                    _set_scalar(route_fields, "route", k, v, "<overrides>")

    cost = "2x" if route_fields.get("guider_mode") == "2x_edit" else "1x"

    had_hidden_preamble = bool(lang_fields.get("hidden_preamble"))
    preamble_source = sources.get("language.hidden_preamble")

    def _drop_fields(bag: dict[str, Any], prefix: str, fields: Sequence[str], channel: str, reason: str) -> None:
        """Clear `fields` of one channel and record which module asked for them and why they went."""
        dropped.append(
            {
                "id": next((str(sources[f"{prefix}.{f}"]) for f in fields if sources.get(f"{prefix}.{f}")), prefix),
                "channel": channel,
                "reason": reason,
            }
        )
        for f in fields:
            bag[f] = None
            sources.pop(f"{prefix}.{f}", None)

    if lang_fields.get("hidden_preamble") and has_picture_ref:
        _drop_fields(
            lang_fields,
            "language",
            ("hidden_preamble",),
            "language.hidden_preamble",
            "hidden_preamble only supports text-only workflows (dropped with reference pictures)",
        )

    if route_fields.get("articulation_mode") and route_fields["articulation_mode"] not in FAST_ARTICULATION_MODES:
        _drop_fields(
            route_fields,
            "route",
            ("articulation_mode", "articulation_gain"),
            "route.articulation",
            SLOW_ARTICULATION_LEFT_OUT,
        )

    # What one pass cannot run together is `steering/feature_conflicts.py`'s list, the same one the
    # graph builder refuses by, so a resolved patch always builds.
    query_router_fields = ("query_router_mode", "aud_to_vid_gain", "aud_to_vid_mode", "audio_world_prompt")
    active: set[str] = set()
    if route_fields.get("spatial_split"):
        active.add("spatial_router")
    if (
        (route_fields.get("query_router_mode") and route_fields.get("query_router_mode") != "off")
        or (route_fields.get("aud_to_vid_gain") is not None and float(route_fields["aud_to_vid_gain"]) < 1.0)
        or route_fields.get("aud_to_vid_mode")
        or route_fields.get("audio_world_prompt")
    ):
        active.add("query_router")
    if route_fields.get("audio_world_prompt"):
        active.add("separate_av_prompts")
    if route_fields.get("articulation_mode") and route_fields.get("articulation_mode") != "off":
        active.add("articulation")
    if route_fields.get("guider_mode") == "2x_edit":
        active.add("edit_guidance")
    if lang_fields.get("hidden_preamble"):
        active.add("hidden_preamble")
    for row in settle_conflicts(active):
        if row.yields == "query_router":
            _drop_fields(route_fields, "route", query_router_fields, "route.query_router", row.left_out)
        elif row.yields == "articulation":
            _drop_fields(
                route_fields, "route", ("articulation_mode", "articulation_gain"), "route.articulation", row.left_out
            )
        elif row.yields == "hidden_preamble":
            _drop_fields(lang_fields, "language", ("hidden_preamble",), "language.hidden_preamble", row.left_out)

    notes: list[dict[str, Any]] = []
    has_rig = any(v is not None for v in rig_fields.values())
    if fam == "video" and had_hidden_preamble and has_rig:
        rig_source = next(
            (
                sources[f"rig.{rk}"]
                for rk in (
                    "release_end_percent",
                    "release_video_end_percent",
                    "release_audio_end_percent",
                    "visual_cond_noise_aug",
                )
                if f"rig.{rk}" in sources
            ),
            "rig",
        )
        notes.append(
            {
                "channel": "language.hidden_preamble+rig",
                "code": "preamble_rig_mutual_exclusion",
                "severity": "warning",
                "sources": {
                    "hidden_preamble": str(preamble_source or "language"),
                    "rig": str(rig_source),
                },
                "reason": (
                    "mutually exclusive channels: hidden_preamble is text-only (dropped when reference pictures "
                    "are attached) while [rig] reference controls only affect workflows with reference media; "
                    "no workflow executes both simultaneously"
                ),
            }
        )
    if (
        fam == "video"
        and not has_picture_ref
        and not has_video_ref
        and not has_audio_ref
        and has_rig
    ):
        notes.append(
            {
                "channel": "rig",
                "reason": "no reference media attached; MiniMaxH3ReleaseReferences is a no-op on pure text-to-video",
            }
        )

    return ResolvedH3Patch(
        family=fam,
        cost=cost,
        language=LanguageChannel(**lang_fields),
        encoder_steers=tuple(steers_by_key[k] for k in steer_order),
        rig=RigChannel(**rig_fields),
        route=RouteChannel(**route_fields),
        resolved_ids=tuple(resolved_ids),
        sources=sources,
        shadowed=tuple(shadowed),
        dropped=tuple(dropped),
        notes=tuple(notes),
    )


_SAFE_RECIPE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")


def _clean_recipe_slug(raw: Any) -> str:
    s = str(raw or "").strip().lower().replace("/", "_").replace("-", "_").replace(" ", "_")
    s = re.sub(r"_+", "_", s).strip("_")
    if s.startswith("recipe_"):
        s = s[len("recipe_") :]
    if not s or not _SAFE_RECIPE_SLUG_RE.fullmatch(s):
        raise ValueError(f"Recipe slug must match [a-z0-9][a-z0-9_]{{0,63}}, got {raw!r}")
    return s


def _toml_val(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_val(x) for x in val) + "]"
    return json.dumps(str(val), ensure_ascii=False)


def save_user_recipe_toml(
    payload: Mapping[str, Any],
    *,
    user_dir: Path | None = None,
) -> tuple[Path, H3Module]:
    """Serialize a custom modular `recipe` TOML into `data/steering_recipes/` and parse-verify it."""
    if not isinstance(payload, Mapping):
        raise ValueError("Recipe payload must be a JSON object")
    title = str(payload.get("title") or payload.get("name") or payload.get("slug") or "").strip()
    if not title:
        raise ValueError("Recipe title is required")
    slug = _clean_recipe_slug(payload.get("slug") or title)
    mod_id = f"recipe/{slug}"
    desc = str(payload.get("description") or "").strip()
    tags = [str(t).strip().lower() for t in (payload.get("tags") or ("user", "modular")) if str(t).strip()]
    families = list(_normalize_families(payload.get("families"), default=RECIPE_FAMILIES))

    lines: list[str] = [
        "[module]",
        f"id = {_toml_val(mod_id)}",
        f"title = {_toml_val(title)}",
        f"description = {_toml_val(desc or f'Custom modular recipe ({title})')}",
        'kind = "recipe"',
        f"tags = {_toml_val(tags)}",
        f"families = {_toml_val(families)}",
    ]

    lang_in = payload.get("language")
    if isinstance(lang_in, Mapping):
        lang_lines: list[str] = []
        for key in ("hidden_preamble", "preamble_mode", "prompt_addon", "prompt_addon_target", "prompt_addon_mode", "heylook_preset"):
            v = lang_in.get(key)
            if v is not None and str(v).strip():
                lang_lines.append(f"{key} = {_toml_val(str(v).strip())}")
        if lang_lines:
            lines.extend(["", "[language]", *lang_lines])

    def _non_empty_num(v: Any) -> bool:
        return v is not None and not isinstance(v, bool) and str(v).strip() != ""

    def _parse_layers_pair(mapping: Mapping[str, Any]) -> tuple[int, int] | None:
        raw_ly = mapping.get("layers")
        if (
            isinstance(raw_ly, (list, tuple))
            and len(raw_ly) == 2
            and _non_empty_num(raw_ly[0])
            and _non_empty_num(raw_ly[1])
        ):
            return int(raw_ly[0]), int(raw_ly[1])
        if _non_empty_num(mapping.get("start_layer")) and _non_empty_num(mapping.get("end_layer")):
            return int(mapping["start_layer"]), int(mapping["end_layer"])
        return None

    rig_in = payload.get("rig")
    rig_lines: list[str] = []
    if isinstance(rig_in, Mapping):
        for key in ("release_end_percent", "release_video_end_percent", "release_audio_end_percent", "visual_cond_noise_aug"):
            v = rig_in.get(key)
            if _non_empty_num(v):
                rig_lines.append(f"{key} = {_toml_val(float(v))}")
        if rig_lines:
            lines.extend(["", "[rig]", *rig_lines])

    route_in = payload.get("route")
    route_lines: list[str] = []
    if isinstance(route_in, Mapping):
        for key in ("query_router_mode", "aud_to_vid_mode", "audio_world_prompt", "spatial_split", "articulation_mode", "guider_mode"):
            v = route_in.get(key)
            if v is not None and str(v).strip():
                route_lines.append(f"{key} = {_toml_val(str(v).strip())}")
        for key in ("aud_to_vid_gain", "articulation_gain"):
            v = route_in.get(key)
            if _non_empty_num(v):
                route_lines.append(f"{key} = {_toml_val(float(v))}")
        if route_lines:
            lines.extend(["", "[route]", *route_lines])

    raw_steers = payload.get("encoder_steers") or ()
    raw_comp = payload.get("composition") or ()
    emitted_steers = 0
    for item in raw_steers:
        if not isinstance(item, Mapping):
            continue
        vec = str(item.get("vector") or "").strip()
        if not vec or vec.lower() == "none":
            continue
        s_val = float(item["strength"]) if _non_empty_num(item.get("strength")) else 1.0
        pd_val = True if item.get("protect_dialogue") is None else bool(item["protect_dialogue"])
        lines.extend(
            [
                "",
                "[[encoder_steers]]",
                f"vector = {_toml_val(vec)}",
                f"strength = {_toml_val(s_val)}",
                f"layer_weighting = {_toml_val(str(item.get('layer_weighting') or 'snr'))}",
                f"target = {_toml_val(str(item.get('target') or 'auto'))}",
                f"protect_dialogue = {_toml_val(pd_val)}",
            ]
        )
        if _non_empty_num(item.get("erasure_strength")):
            lines.append(f"erasure_strength = {_toml_val(float(item['erasure_strength']))}")
        ly_pair = _parse_layers_pair(item)
        if ly_pair is not None:
            lines.append(f"layers = [{ly_pair[0]}, {ly_pair[1]}]")
        emitted_steers += 1

    emitted_comp = 0
    for step in raw_comp:
        if isinstance(step, str):
            ref = step.strip()
            step_map: Mapping[str, Any] = {"ref": ref}
        elif isinstance(step, Mapping):
            ref = str(step.get("ref") or "").strip()
            step_map = step
        else:
            continue
        if not ref:
            continue
        lines.extend(["", "[[composition]]", f"ref = {_toml_val(ref)}"])
        if _non_empty_num(step_map.get("strength_scale")):
            lines.append(f"strength_scale = {_toml_val(float(step_map['strength_scale']))}")
        if _non_empty_num(step_map.get("erasure_strength")):
            lines.append(f"erasure_strength = {_toml_val(float(step_map['erasure_strength']))}")
        c_ly_pair = _parse_layers_pair(step_map)
        if c_ly_pair is not None:
            lines.append(f"layers = [{c_ly_pair[0]}, {c_ly_pair[1]}]")
        if step_map.get("enabled") is False:
            lines.append("enabled = false")
        emitted_comp += 1

    has_lang_payload = isinstance(lang_in, Mapping) and any(
        bool(lang_in.get(k) and str(lang_in.get(k)).strip())
        for k in ("hidden_preamble", "prompt_addon", "heylook_preset")
    )
    has_rig_payload = bool(rig_lines)
    has_route_payload = bool(route_lines)
    if not emitted_steers and not emitted_comp and not has_lang_payload and not has_rig_payload and not has_route_payload:
        raise ValueError("Recipe requires at least one steer strip, composition step, language, rig, or route directive")

    target_dir = Path(user_dir) if user_dir is not None else USER_RECIPE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = (target_dir / f"{slug}.toml").resolve()
    if not target_path.is_relative_to(target_dir.resolve()):
        raise ValueError(f"Unsafe recipe path {target_path!r}")

    text = "\n".join(lines).rstrip() + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_recipe_", suffix=".toml", dir=str(target_dir))
    os.close(fd)
    try:
        Path(tmp_name).write_text(text, encoding="utf-8")
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, target_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target_path, _parse_module_toml(target_path)


def delete_user_recipe_toml(slug: str, *, user_dir: Path | None = None) -> bool:
    """Remove a user-saved recipe TOML from `data/steering_recipes/` (never deletes built-ins)."""
    clean = _clean_recipe_slug(slug)
    target_dir = (Path(user_dir) if user_dir is not None else USER_RECIPE_DIR).resolve()
    target_path = (target_dir / f"{clean}.toml").resolve()
    if not target_path.is_relative_to(target_dir) or not target_path.is_file():
        return False
    target_path.unlink()
    return True
