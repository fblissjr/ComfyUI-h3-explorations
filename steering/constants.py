"""Canonical dimensions, math constants, bus/regime enums, and checkpoint tables for `steering/`."""

from __future__ import annotations

import importlib
import re
import sys
import types
from pathlib import Path
from typing import Iterable


def import_repo_module(name: str):
    """Import a root pack module (`control_vectors`, `h3_spans`, `h3_rules`, etc.) cleanly
    whether `REPO_ROOT` is on `sys.path` or loaded via ComfyUI's custom-node package,
    without ever colliding with same-named CLI scripts under `bench/`."""
    repo_root = Path(__file__).resolve().parent.parent
    existing = sys.modules.get(name)
    if existing is not None:
        ex_file = getattr(existing, "__file__", None)
        if ex_file and Path(ex_file).resolve().parent == repo_root:
            return existing
    for mod_key, mod_obj in list(sys.modules.items()):
        mod_paths = getattr(mod_obj, "__path__", None)
        if isinstance(mod_paths, (list, tuple)) and any(
            isinstance(p, (str, Path)) and Path(p).resolve() == repo_root for p in mod_paths
        ):
            try:
                return importlib.import_module(f".{name}", mod_key)
            except ImportError:
                pass
    resolved_sys_paths = set()
    for sp in sys.path:
        try:
            resolved_sys_paths.add(Path(sp or ".").resolve())
        except Exception:
            pass
    if repo_root in resolved_sys_paths:
        try:
            return importlib.import_module(name)
        except ImportError:
            pass
    pkg_name = "_h3pack"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(repo_root)]
        sys.modules[pkg_name] = pkg
    return importlib.import_module(f"{pkg_name}.{name}")

FORMAT_VERSION: str = "h3-control-vector/1"

POST_REFINER_DIM: int = 5376
ENCODER_DIM: int = 5120

NORM_SHIFT_WINDOW: tuple[float, float] = (50.0, 85.0)
NORM_MATCHED_TARGET: float = 67.5
assert NORM_MATCHED_TARGET == sum(NORM_SHIFT_WINDOW) / 2.0

STACK_SHIFT_WARN_NORM: float = NORM_MATCHED_TARGET * 1.45
STACK_SMOOTH_KNEE_NORM: float = 95.5
STACK_SMOOTH_CEIL_NORM: float = 98.5

ERASURE_MAX_RANK: int = 8
COMPOSED_ERASURE_MAX_RANK: int = 16
MIN_ERASURE_PAIRS: int = 6
ERASURE_RIDGE_REL: float = 0.15
ERASURE_MATCH_TAU: float = 0.15
DEFAULT_CONTRASTIVE_ALPHA: float = 0.75
DEFAULT_BUS_DESCAFFOLD_RANK: int = 16
HOLD_CONFLICT_NORM_LOSS_PCT: float = 5.0
BANK_ORTHO_WARN_COS: float = 0.55

# Settled 3-bus Sound-Mixer architecture and Day-1 v1 active regime ("a" only).
STEER_BUSES: tuple[str, ...] = ("look", "motion", "audio")
STEER_REGIMES: tuple[str, ...] = ("a", "b")

FADER_MIN: float = -1.5
FADER_MAX: float = 2.0
DEFAULT_RELEASE_END_PERCENT: float = 0.33

NAME_RE = re.compile(r"^[a-z0-9_]+$")
CUSTOM_FAMILY_RE = re.compile(r"^custom:[0-9a-f]{12}$")
LLM_VECTOR_KEY_RE = re.compile(r"^vector\.llm\.\d+$")

VALID_MODES: tuple[str, ...] = ("t2va", "fl2va", "i2va", "l2va", "ref2va", "p_h3_image", "video", "h3_image")
VALID_FRAMES: tuple[str, ...] = ("scene", "bare")
VALID_POOLING: tuple[str, ...] = ("scene_text", "all_tag1", "from_first_diff", "diff_span")
VALID_MEDIA_POOLING: tuple[str, ...] = (
    "scene_text",
    "look_only",
    "description_only",
    "soundscape_only",
    "all_tag1",
    "vision_tokens",
    "all_rows",
)
VALID_ALL_POOLING: tuple[str, ...] = (
    "scene_text",
    "look_only",
    "description_only",
    "soundscape_only",
    "all_tag1",
    "from_first_diff",
    "diff_span",
    "vision_tokens",
    "all_rows",
)

APPLY_MODES: tuple[str, ...] = (
    "add",
    "add_norm_matched",
    "add_norm_matched_erasure",
    "hold",
    "project_out",
    "amplify",
)
SCALE_MODES: tuple[str, ...] = ("raw", "norm_matched")

STEER_MODES: tuple[str, ...] = ("add_norm_matched_erasure", "add_norm_matched", "add", "project_out")
STEER_TARGETS: tuple[str, ...] = (
    "scene_only",
    "description_only",
    "look_only",
    "soundscape_only",
    "after_dialogue",
    "non_vision",
    "all_text",
    "vision_tokens",
)
STEER_STREAMS: tuple[str, ...] = ("both", "video_only", "audio_only")
STEER_EDIT_PASSES: tuple[str, ...] = ("both", "edited_only", "original_only")
STEER_BLOCK_BANDS: tuple[str, ...] = (
    "all",
    "mid_late_20_49",
    "late_30_49",
    "early_0_19",
)
STEER_SPLIT_BACKENDS: tuple[str, ...] = (
    "auto_1x_kv",
    "legacy_2x_pass",
)
CANONICAL_FAMILIES: tuple[str, ...] = ("video", "h3_image")
VIDEO_FAMILY_ALIASES: frozenset[str] = frozenset(
    {"video", "t2v", "t2va", "i2v", "i2va", "fl2v", "fl2va", "l2v", "l2va", "ref2v", "ref2va", "fasth3", "qwen3vl"}
)
IMAGE_FAMILY_ALIASES: frozenset[str] = frozenset({"h3_image", "image", "still"})
ROUTING_FAMILIES: tuple[str, ...] = CANONICAL_FAMILIES


def normalize_family(raw: str) -> str:
    """Normalize a checkpoint/workflow family string to canonical `'video'` or `'h3_image'`."""
    key = str(raw or "").strip().lower()
    if key in VIDEO_FAMILY_ALIASES:
        return "video"
    if key in IMAGE_FAMILY_ALIASES:
        return "h3_image"
    raise ValueError(
        f"unknown family {raw!r}; expected one of {sorted(VIDEO_FAMILY_ALIASES | IMAGE_FAMILY_ALIASES)}"
    )


def normalize_families(
    raw: Iterable[str] | str | None,
    *,
    default: tuple[str, ...] = CANONICAL_FAMILIES,
) -> tuple[str, ...]:
    """Normalize family iterable/string into deduplicated canonical order `('video', 'h3_image')`."""
    if raw is None:
        return default
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, Iterable):
        items = list(raw)
    else:
        raise ValueError(f"families must be an iterable or string, got {raw!r}")
    seen: set[str] = set()
    for item in items:
        s = str(item or "").strip()
        if not s:
            continue
        seen.add(normalize_family(s))
    if not seen:
        return default
    return tuple(f for f in CANONICAL_FAMILIES if f in seen)


def family_matches(declared: Iterable[str] | str | None, target_family: str) -> bool:
    """Return True if `target_family` (normalized) matches `declared` families."""
    return normalize_family(target_family) in normalize_families(declared)

DEFAULT_EXCLUDE_SHOTS: tuple[str, ...] = ("t2va_offpath_tortoise", "ref2va_look_anchor")
COMPILER_EXCLUDE_SHOTS: tuple[str, ...] = (
    "t2va_offpath_tortoise",
    "ref2va_look_anchor",
    "t2va_covered_market",
    "ref2va_market_stallholder",
    "ref2va_woman_blonde_street",
)

NON_H3_IMAGE_STEMS: frozenset[str] = frozenset(
    {
        "auctioneer_rapid_patter",
        "handheld_documentary_zoom",
        "helium_squeak_voice",
        "modem_screech_laugh_track",
        "operatic_bellow",
        "pyro_klaxon_audio",
        "reverb_cathedral",
        "rubber_duck_cartoon_foley",
        "shortwave_numbers_radio",
        "vocal_strain",
        "whisper_asmr",
    }
)

CANONICAL_PROVENANCE_KEYS: tuple[str, ...] = (
    "author_kind",
    "requested_model",
    "resolved_model",
    "preset",
    "system_source",
    "system_prompt_sha256",
    "thinking",
    "reasoning_effort",
    "temperature",
    "seed",
    "repair_used",
    "input_tokens",
    "output_tokens",
    "created_utc",
)

SECTION_HEADER_PREFIXES: tuple[str, ...] = import_repo_module("h3_prompt_contract").SECTION_HEADER_PREFIXES
SECTION_AND_SHOT_MARKERS: tuple[str, ...] = (*SECTION_HEADER_PREFIXES, "[Shot ")
MAX_SHARED_INTERIOR_WORDS: int = 5

FAMILY_TENSOR_KEYS: tuple[str, str, str] = (
    "condition_proj.weight",
    "condition_proj.bias",
    "token_refiner.final_norm.weight",
)

KNOWN_FAMILIES: dict[tuple[str, str, str], str] = {
    ("af3c58d7f2ad", "701e0673282f", "cf10a56a1137"): "fl2va",
    ("7c5485465531", "529e19c04005", "6ca615e4e3f8"): "ref2va",
    ("d6b17a52eb10", "2d8bca2b367d", "cf10a56a1137"): "fasth3",
    ("0c92b9024acc", "6f9a10f4d0ed", "036c13e58478"): "h3_image",
}

VIDEO_H3_FAMILIES: frozenset[str] = frozenset({"fl2va", "ref2va"})

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "format",
    "name",
    "quality",
    "pairs",
    "recipe",
    "family",
    "measured_under",
    "points",
    "quality_report",
    "provenance",
)

PIKA_FLEX_VARIANT_RE = re.compile(
    r"^(?:.*/)?(pika_h3_flex_(?:fl2va|ref2va))_(?:svd\d+_bf16|comfy_bf16|v1_avg_rank_\d+_bf16|kijai_bf16)\.safetensors$"
)

KNOWN_H3_CHECKPOINTS: dict[str, frozenset[str]] = {
    "fl2va": frozenset(
        {
            "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "minimax_h3_fl2va_int8_convrot.safetensors",
            "minimax_h3_fl2va_bf16.safetensors",
            "p-h3-image_int8_convrot.safetensors",
        }
    ),
    "ref2va": frozenset(
        {
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "minimax_h3_ref2va_int8_convrot.safetensors",
            "minimax_h3_ref2va_bf16.safetensors",
        }
    ),
    "h3_image": frozenset(
        {
            "minimax_h3_image_pruned_int8_convrot.safetensors",
            "minimax_h3_image_bf16.safetensors",
        }
    ),
}

KNOWN_REF2VA_GUIDE_LORAS: frozenset[str] = frozenset(
    {
        "minimax_h3_vfx_edit_v1.0_r128_ffp.safetensors",
        "minimax_h3_inpainting_v1.0_r128_ffp.safetensors",
        "minimax_h3_camera_control_v1.0_r128_ffp.safetensors",
        "minimax_h3_motion_transfer_v1.0_r128_ffp.safetensors",
    }
)
