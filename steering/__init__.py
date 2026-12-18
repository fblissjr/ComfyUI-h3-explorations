"""MiniMax H3 Steering v3 package (mid-layer Qwen3-VL encoder steering + recipes + attention routers)."""

from __future__ import annotations

import importlib

from . import constants, data, hooks, math_ops, recipes, xray
from .constants import (
    CANONICAL_FAMILIES,
    CANONICAL_PROVENANCE_KEYS,
    COMPILER_EXCLUDE_SHOTS,
    ENCODER_DIM,
    ERASURE_MATCH_TAU,
    ERASURE_MAX_RANK,
    ERASURE_RIDGE_REL,
    FADER_MAX,
    FADER_MIN,
    FORMAT_VERSION,
    MIN_ERASURE_PAIRS,
    NON_H3_IMAGE_STEMS,
    NORM_MATCHED_TARGET,
    POST_REFINER_DIM,
    STACK_SMOOTH_CEIL_NORM,
    STACK_SMOOTH_KNEE_NORM,
    STEER_BUSES,
    STEER_REGIMES,
)
from .data import (
    HoldItem,
    PairItem,
    PairSet,
    RoutingSpec,
    filter_vectors_for_family,
    infer_routing_from_pairs,
    load_pairs,
    resolve_vector_routing,
    validate_fader_strength,
)
from .math_ops import soft_cap_stacked_rms
from .recipes import BUILT_IN_MACRO_PRESETS, ChannelStrip, MacroChannelPreset

__all__ = [
    "ARTIC_MODES",
    "BUILT_IN_MACRO_PRESETS",
    "CANONICAL_FAMILIES",
    "CANONICAL_PROVENANCE_KEYS",
    "COMPILER_EXCLUDE_SHOTS",
    "ChannelStrip",
    "DEFAULT_ARTIC_9_HEADS",
    "ENCODER_DIM",
    "ERASURE_MATCH_TAU",
    "ERASURE_MAX_RANK",
    "ERASURE_RIDGE_REL",
    "FADER_MAX",
    "FADER_MIN",
    "FORMAT_VERSION",
    "HoldItem",
    "LSE_BACKENDS",
    "MIN_ERASURE_PAIRS",
    "MacroChannelPreset",
    "MiniMaxH3ArticulationRouter",
    "MiniMaxH3ClauseVolume",
    "MiniMaxH3QueryRouter",
    "MiniMaxH3SteerEncoder",
    "NON_H3_IMAGE_STEMS",
    "NORM_MATCHED_TARGET",
    "POST_REFINER_DIM",
    "PairItem",
    "PairSet",
    "RoutingSpec",
    "SECTION_SPLIT_MODES",
    "STACK_SMOOTH_CEIL_NORM",
    "STACK_SMOOTH_KNEE_NORM",
    "STEER_BUSES",
    "STEER_REGIMES",
    "attach_clause_volume_knob",
    "attach_query_router",
    "attach_vid_to_aud_artic_surgery",
    "constants",
    "data",
    "filter_vectors_for_family",
    "hooks",
    "infer_routing_from_pairs",
    "live_policy",
    "load_pairs",
    "lse_surgery",
    "math_ops",
    "midlayer",
    "query_router",
    "recipes",
    "resolve_vector_routing",
    "soft_cap_stacked_rms",
    "spatial_query_router",
    "validate_fader_strength",
    "xray",
]

_LAZY_SUBMODULES = frozenset(
    {"midlayer", "lse_surgery", "query_router", "spatial_query_router", "live_policy"}
)
_LAZY_LSE_ATTRS = frozenset(
    {
        "ARTIC_MODES",
        "DEFAULT_ARTIC_9_HEADS",
        "LSE_BACKENDS",
        "MiniMaxH3ArticulationRouter",
        "MiniMaxH3ClauseVolume",
        "attach_clause_volume_knob",
        "attach_vid_to_aud_artic_surgery",
    }
)
_LAZY_QR_ATTRS = frozenset(
    {"SECTION_SPLIT_MODES", "MiniMaxH3QueryRouter", "attach_query_router"}
)


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    if name == "MiniMaxH3SteerEncoder":
        return getattr(importlib.import_module(".midlayer", __name__), name)
    if name in _LAZY_LSE_ATTRS:
        return getattr(importlib.import_module(".lse_surgery", __name__), name)
    if name in _LAZY_QR_ATTRS:
        return getattr(importlib.import_module(".query_router", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
