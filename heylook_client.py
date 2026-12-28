"""Shared `heylookitsanllm` (`POST /v1/messages`) HTTP/SSE client and capability-gating helpers.

Used by both `MiniMaxH3ImagePromptExpander` (`h3_image_nodes.py`) and
`MiniMaxH3AutoEditPrompt` (`auto_edit_prompt.py`):
- Resolves base URL without leaking host-specific LAN IPs into tracked graphs
  (`explicit > H3_HEYLOOK_URL env / gitignored h3.env > HEYLOOK_DEFAULT_BASE_URL`).
- Discovers model IDs at runtime from `GET /v1/models` (gated on `capabilities`,
  never `modalities`, preferring resident models from `GET /v1/system/metrics`).
- Downscales reference images client-side (`<= 2048 px` longest edge, Lanczos,
  EXIF-aware, PNG kept as PNG and photos encoded as quality-85 RGB JPEG).
- Capability-gates `thinking`, `thinking_budget`, `reasoning_effort`, and
  `engine.decoding.request_fields`.
- Retries HTTP 503 (`model_overloaded`, bare `{"detail": "..."}` Metal OOM) and
  streaming `event: error` (`overloaded_error`) with `Retry-After` / exponential
  backoff, sends a fresh UUID `X-Request-ID` per attempt, cancels via
  `DELETE /v1/requests/{id}` on abort, separates `thinking_delta` from `text_delta`,
  and reports `generation_duration_ms` throughput defensively.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import inspect
import io as _pyio
import json
import logging
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
import uuid
import weakref
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

import httpx
import numpy as np
from PIL import Image, ImageOps

_HERE = Path(__file__).resolve().parent
if str(_HERE / "workflows") not in sys.path:
    sys.path.insert(0, str(_HERE / "workflows"))
from h3_config import HEYLOOK_DEFAULT_BASE_URL  # noqa: E402
import h3_env  # noqa: E402

HEYLOOK_IMAGE_MAX_EDGE = 2048
HEYLOOK_JPEG_QUALITY = 85
HEYLOOK_MAX_IMAGE_BYTES = 25 * 1024 * 1024
HEYLOOK_MAX_IMAGE_PIXELS = 40_000_000
HEYLOOK_MAX_REQUEST_PIXELS = 128_000_000
HEYLOOK_MAX_VIDEO_FRAMES = 64
HEYLOOK_DISCOVERY_CACHE_TTL_S = 60.0
DEFAULT_HEYLOOK_MODEL = ""
HEYLOOK_MIN_V2458_VERSION = "2.0.458"
# `max_tokens` on an image block. An older server ignores it with a 200, so it is never sent there.
HEYLOOK_MIN_IMAGE_BUDGET_VERSION = "2.0.586"
HEYLOOK_IMAGE_BUDGET_RANGE = (16, 16384)
IMAGE_DETAILS: tuple[str, ...] = ("auto", "fast", "detailed")
# What a detail choice sends: by fixed step where the model has `supported_soft_tokens` (Gemma 4),
# by picture size where it does not (Qwen, Muse). `auto` sends nothing.
IMAGE_DETAIL_STEP_TOKENS: dict[str, int] = {"fast": 280, "detailed": 560}
IMAGE_DETAIL_SIZE_TOKENS: dict[str, int] = {"fast": 512, "detailed": 1024}
IMAGE_DETAIL_SIZE_TIERS: tuple[int, ...] = (256, 512, 1024, 2048, 4096, 8192, 16384)
IMAGE_DETAIL_DEFAULT_MAX_TOKENS: int = 4096
# How long a model load may take (`load_heylook_model`), and so how long a stream may be silent:
# heylook loads the model before it starts the stream, then sends a `ping` event whenever it has
# been silent for its `streaming_utils.KEEPALIVE_INTERVAL_S`. A stream quiet for longer has stalled,
# and without a read timeout it would hold its caller, and the studio's one heylook slot, forever.
HEYLOOK_LOAD_TIMEOUT_S = 120.0
HEYLOOK_EXPLICIT_LOAD_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0)
DEFAULT_STREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=HEYLOOK_LOAD_TIMEOUT_S, write=30.0, pool=10.0)
THINKING_MODES: tuple[str, ...] = ("model default", "on", "off")
THINKING_LOOP_GUARD_MODES: tuple[str, ...] = ("off", "standard", "strict")
SAMPLER_MODES: tuple[str, ...] = ("heylook / preset default", "custom")

RETIRED_WIRE_KEYS: tuple[str, ...] = (
    "steering",
    "response_format",
    "vision_tokens",
    "loop_contrast",
)
THINKING_PREFIX_MAX_LENGTH = 4096
_DEDICATED_UI_SCHEMA_FIELDS: frozenset[str] = frozenset(
    {
        "enable_thinking",
        "reasoning_effort",
        "seed",
    }
)
STANDARD_SAMPLER_KEYS: tuple[str, ...] = (
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "top_n_sigma",
    "xtc_probability",
    "xtc_threshold",
    "repetition_penalty",
    "presence_penalty",
)
ADVANCED_DECODING_KEYS: tuple[str, ...] = (
    "repetition_context_size",
    "layer_contrast",
    "preserve_thinking",
)
ALL_OVERRIDE_SAMPLER_KEYS: tuple[str, ...] = STANDARD_SAMPLER_KEYS + ADVANCED_DECODING_KEYS

VALID_PRESET_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "top_n_sigma",
        "xtc_probability",
        "xtc_threshold",
        "max_tokens",
        "repetition_penalty",
        "repetition_context_size",
        "presence_penalty",
        "layer_contrast",
        "enable_thinking",
        "reasoning_effort",
        "preserve_thinking",
        "seed",
        "thinking_budget_tokens",
        "thinking_loop_guard",
        "thinking_prefix",
    }
)

# Fallback specs used only when Heylook is unreachable or older than 2.0.458
# (when GET /v1/presets/schema is unavailable). Aligned to heylookitsanllm v2.0.575.
SAMPLER_FIELD_SPECS: dict[str, dict[str, Any]] = {
    "max_tokens": {"kind": "int", "min": 1, "max": 1048576, "label": "Max tokens", "group": "core"},
    "temperature": {"kind": "float", "min": 0.0, "max": 2.0, "label": "Temperature", "group": "core"},
    "top_p": {"kind": "float", "min": 0.0, "max": 1.0, "label": "Top-p", "group": "core"},
    "top_k": {"kind": "int", "min": 0, "max": 100000, "label": "Top-k", "group": "core"},
    "min_p": {"kind": "float", "min": 0.0, "max": 1.0, "label": "Min-p", "group": "core"},
    "top_n_sigma": {"kind": "float", "min": -1.0, "max": 10.0, "label": "Top-n sigma", "group": "core"},
    "thinking_budget_tokens": {
        "kind": "int",
        "min": 0,
        "max": 1048576,
        "label": "Thinking budget",
        "group": "core",
        "capability": "thinking_budget",
        "depends_on": {"enable_thinking": True},
        "wire_target": "thinking.budget_tokens",
    },
    "repetition_penalty": {"kind": "float", "min": 0.1, "max": 2.0, "label": "Repetition penalty", "group": "core"},
    "presence_penalty": {"kind": "float", "min": 0.0, "max": 2.0, "label": "Presence penalty", "group": "core"},
    "xtc_probability": {"kind": "float", "min": 0.0, "max": 1.0, "label": "XTC probability", "group": "advanced"},
    "xtc_threshold": {
        "kind": "float",
        "min": 0.0,
        "max": 1.0,
        "label": "XTC threshold",
        "group": "advanced",
        "depends_on": {"xtc_probability": ">0"},
    },
    "repetition_context_size": {"kind": "int", "min": 1, "max": 131072, "label": "Repetition window", "group": "advanced"},
    "layer_contrast": {"kind": "float", "min": 0.0, "max": 2.0, "label": "Layer contrast", "group": "advanced", "capability": "layer_contrast"},
    "preserve_thinking": {
        "kind": "bool",
        "min": None,
        "max": None,
        "label": "Preserve thinking",
        "group": "advanced",
        "capability": "preserve_thinking",
        "wire_target": "preserve_thinking",
    },
    "thinking_loop_guard": {
        "kind": "enum",
        "min": None,
        "max": None,
        "choices": list(THINKING_LOOP_GUARD_MODES),
        "label": "Thinking loop guard",
        "group": "advanced",
        "capability": "thinking_loop_guard",
        "depends_on": {"enable_thinking": True},
        "wire_target": "thinking_loop_guard",
    },
    "thinking_prefix": {
        "kind": "string",
        "min": None,
        "max": None,
        "max_length": THINKING_PREFIX_MAX_LENGTH,
        "label": "Thinking opener",
        "group": "advanced",
        "capability": "thinking",
        "depends_on": {"enable_thinking": True},
        "wire_target": "thinking.prefix",
    },
}
SAMPLER_KEY_ALIASES: dict[str, str] = {"thinking_budget": "thinking_budget_tokens"}

_T = TypeVar("_T")

_PRESET_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    name: (float(spec["min"]), float(spec["max"]))
    for name, spec in SAMPLER_FIELD_SPECS.items()
    if spec["kind"] == "float" and spec.get("min") is not None and spec.get("max") is not None
}
_PRESET_INT_BOUNDS: dict[str, tuple[int, int | None]] = {
    "top_k": (0, None),
    "max_tokens": (1, None),
    "repetition_context_size": (1, None),
    "seed": (0, 4294967294),
    "thinking_budget_tokens": (0, None),
}


def canonical_sampler_key(name: str) -> str:
    """Map legacy client sampler names (e.g. `thinking_budget`) to canonical `/v1/presets/schema` keys."""
    return SAMPLER_KEY_ALIASES.get(name, name)


def read_thinking_budget(params: Mapping[str, Any] | None) -> int | None:
    """Extract `thinking_budget_tokens` (or legacy `thinking_budget`) as an integer or None."""
    if not isinstance(params, Mapping):
        return None
    raw = params.get("thinking_budget_tokens")
    if raw in (None, ""):
        raw = params.get("thinking_budget")
    if raw in (None, ""):
        return None
    return int(raw)


def _normalize_schema_field_spec(name: str, srv: Mapping[str, Any], fallback: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Normalize one `GET /v1/presets/schema` `sampler_fields` entry without `providers` hints."""
    fb = fallback or {}
    srv_type = str(srv.get("type") or "").strip().lower()
    raw_enum = srv.get("enum")
    if srv_type == "integer":
        kind = "int"
    elif srv_type == "number":
        kind = "float"
    elif srv_type == "boolean":
        kind = "bool"
    elif srv_type == "string":
        if (isinstance(raw_enum, list) and raw_enum) or name == "thinking_loop_guard":
            kind = "enum"
        else:
            kind = "string"
    else:
        kind = str(fb.get("kind") or "string")

    min_val: int | float | None = None
    max_val: int | float | None = None
    raw_ex_min = srv.get("exclusive_min")
    if kind in ("int", "float"):
        raw_min = srv.get("min")
        if raw_min is not None:
            min_val = int(raw_min) if kind == "int" else float(raw_min)
        elif raw_ex_min is not None:
            min_val = int(raw_ex_min) + 1 if kind == "int" else float(raw_ex_min)
        elif fb.get("min") is not None:
            min_val = fb["min"]
        raw_max = srv.get("max")
        if raw_max is not None:
            max_val = int(raw_max) if kind == "int" else float(raw_max)
        elif fb.get("max") is not None:
            max_val = fb["max"]

    label_default = name.replace("_", " ").capitalize()
    entry: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "min": min_val,
        "max": max_val,
        "label": str(fb.get("label") or label_default),
        "group": str(fb.get("group") or "advanced"),
        "capability": srv["capability"] if "capability" in srv else fb.get("capability"),
    }
    if kind == "enum":
        if isinstance(raw_enum, list) and raw_enum:
            entry["choices"] = [str(x) for x in raw_enum]
        elif fb.get("choices"):
            entry["choices"] = [str(x) for x in fb["choices"]]
        elif name == "thinking_loop_guard":
            entry["choices"] = list(THINKING_LOOP_GUARD_MODES)
    if kind == "string":
        raw_ml = srv.get("max_length")
        if isinstance(raw_ml, int) and not isinstance(raw_ml, bool) and raw_ml >= 1:
            entry["max_length"] = raw_ml
        elif isinstance(fb.get("max_length"), int) and not isinstance(fb.get("max_length"), bool):
            entry["max_length"] = int(fb["max_length"])
    if "depends_on" in srv or "depends_on" in fb:
        dep = srv["depends_on"] if "depends_on" in srv else fb.get("depends_on")
        if isinstance(dep, Mapping):
            entry["depends_on"] = dict(dep)
        elif dep is None:
            entry["depends_on"] = None
    if raw_ex_min is not None:
        entry["exclusive_min"] = float(raw_ex_min)
    wire_t = srv.get("wire_target") if "wire_target" in srv else fb.get("wire_target")
    entry["wire_target"] = str(wire_t) if wire_t else name
    desc = srv.get("description") if isinstance(srv.get("description"), str) else ""
    if desc.strip():
        entry["description"] = desc.strip()
    help_obj = srv.get("help")
    if isinstance(help_obj, Mapping) and help_obj:
        entry["help"] = dict(help_obj)
    return entry


def _fallback_spec_entry(name: str, fb: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_schema_field_spec(name, {}, fb)


def _record_active_schema_specs(specs_list: Sequence[Mapping[str, Any]]) -> None:
    if not specs_list:
        return
    with _DISCOVERY_CACHE_LOCK:
        _ACTIVE_SCHEMA_SPECS.clear()
        for entry in specs_list:
            nm = str(entry.get("name") or "").strip()
            if not nm or nm in RETIRED_WIRE_KEYS or nm in _DEDICATED_UI_SCHEMA_FIELDS:
                continue
            _ACTIVE_SCHEMA_SPECS[nm] = dict(entry)


def _order_sampler_specs(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    known_keys = list(SAMPLER_FIELD_SPECS.keys())
    known_rank = {k: idx for idx, k in enumerate(known_keys)}
    core: list[tuple[int, int, dict[str, Any]]] = []
    adv: list[tuple[int, int, dict[str, Any]]] = []
    unknown: list[tuple[int, dict[str, Any]]] = []
    for pos, entry in enumerate(entries):
        nm = entry["name"]
        if nm in known_rank:
            rank = known_rank[nm]
            if entry.get("group") == "core":
                core.append((rank, pos, entry))
            else:
                adv.append((rank, pos, entry))
        else:
            unknown.append((pos, entry))
    core.sort(key=lambda t: (t[0], t[1]))
    adv.sort(key=lambda t: (t[0], t[1]))
    return [t[2] for t in core] + [t[2] for t in adv] + [t[1] for t in unknown]


def active_sampler_field_specs(
    preset_schema: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return active UI/override sampler specs (fallback overlaid with cached/live `/v1/presets/schema`).

    Never includes retired wire keys (`RETIRED_WIRE_KEYS`) or dedicated UI fields
    (`_DEDICATED_UI_SCHEMA_FIELDS`).
    """
    out: dict[str, dict[str, Any]] = {
        name: _fallback_spec_entry(name, fb)
        for name, fb in SAMPLER_FIELD_SPECS.items()
        if name not in RETIRED_WIRE_KEYS and name not in _DEDICATED_UI_SCHEMA_FIELDS
    }
    with _DISCOVERY_CACHE_LOCK:
        for name, spec in _ACTIVE_SCHEMA_SPECS.items():
            if name not in RETIRED_WIRE_KEYS and name not in _DEDICATED_UI_SCHEMA_FIELDS:
                out[name] = dict(spec)
    raw_fields = preset_schema.get("sampler_fields") if isinstance(preset_schema, Mapping) else None
    if isinstance(raw_fields, Mapping) and raw_fields:
        for raw_name, raw_srv in raw_fields.items():
            name = str(raw_name).strip()
            if not name or name in RETIRED_WIRE_KEYS or name in _DEDICATED_UI_SCHEMA_FIELDS:
                continue
            srv = raw_srv if isinstance(raw_srv, Mapping) else {}
            out[name] = _normalize_schema_field_spec(name, srv, SAMPLER_FIELD_SPECS.get(name))
    return out


def build_sampler_field_specs(preset_schema: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build capability- and `depends_on`-gated sampler specs from `GET /v1/presets/schema`.

    When the server supplies a non-empty `sampler_fields` map, iterates over the server's
    fields directly so newly added fields appear automatically and retired fields disappear.
    Intentionally drops server `providers` hints so frontend controls follow `capability`,
    `depends_on`, and `request_fields` exclusively (single-capability-gate rule).
    """
    raw_fields = preset_schema.get("sampler_fields") if isinstance(preset_schema, Mapping) else None
    if isinstance(raw_fields, Mapping) and raw_fields:
        entries: list[dict[str, Any]] = []
        for raw_name, raw_srv in raw_fields.items():
            name = str(raw_name).strip()
            if not name or name in RETIRED_WIRE_KEYS or name in _DEDICATED_UI_SCHEMA_FIELDS:
                continue
            srv = raw_srv if isinstance(raw_srv, Mapping) else {}
            entries.append(_normalize_schema_field_spec(name, srv, SAMPLER_FIELD_SPECS.get(name)))
        ordered = _order_sampler_specs(entries)
        _record_active_schema_specs(ordered)
        return ordered
    return _order_sampler_specs(
        [
            _fallback_spec_entry(name, fb)
            for name, fb in SAMPLER_FIELD_SPECS.items()
            if name not in RETIRED_WIRE_KEYS and name not in _DEDICATED_UI_SCHEMA_FIELDS
        ]
    )


def _apply_wire_target(body: dict[str, Any], wire_target: str, value: Any) -> None:
    """Assign `value` into `body` along a flat or dotted `wire_target` (e.g. `thinking.prefix`)."""
    wt = str(wire_target or "").strip()
    if not wt:
        return
    if "." not in wt:
        body[wt] = value
        return
    parent, child = wt.split(".", 1)
    if parent == "thinking":
        existing = body.get("thinking")
        if existing is False or (
            isinstance(existing, Mapping) and str(existing.get("type") or "").strip().lower() == "disabled"
        ):
            return
        if isinstance(existing, Mapping):
            think_obj = dict(existing)
        elif existing is True:
            think_obj = {"type": "enabled"}
        else:
            think_obj = {}
        think_obj[child] = value
        body["thinking"] = think_obj
        return
    existing_parent = body.get(parent)
    sub = dict(existing_parent) if isinstance(existing_parent, Mapping) else {}
    sub[child] = value
    body[parent] = sub


def parse_sampler_field(
    name: str,
    raw: Any,
    *,
    specs: Mapping[str, Mapping[str, Any]] | None = None,
) -> int | float | bool | str | None:
    """Validate and parse a single sampler override field against active schema specs."""
    canon = canonical_sampler_key(name)
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip() == "":
        return None
    table = specs if specs is not None else active_sampler_field_specs()
    spec = table[canon]
    kind = str(spec.get("kind") or "float")

    if kind == "bool":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("model default", "default"):
                return None
            if low in ("true", "on", "1", "yes"):
                return True
            if low in ("false", "off", "0", "no"):
                return False
        raise ValueError(f"{canon} must be a boolean, got {raw!r}")

    if kind == "enum":
        if not isinstance(raw, str):
            raise ValueError(f"{canon} must be a string, got {raw!r}")
        low = raw.strip().lower()
        if low in ("", "model default", "default"):
            return None
        choices = [str(c) for c in (spec.get("choices") or ())]
        if choices:
            by_low = {c.lower(): c for c in choices}
            if low not in by_low:
                raise ValueError(f"{canon} must be one of {choices}, got {raw!r}")
            return by_low[low]
        return raw.strip()

    if kind == "string":
        if not isinstance(raw, str):
            raise ValueError(f"{canon} must be a string, got {raw!r}")
        # Kept as typed: a thinking opener's trailing space or line break is part of it.
        val_s = raw
        if not val_s.strip():
            return None
        max_len = spec.get("max_length")
        if isinstance(max_len, int) and not isinstance(max_len, bool) and len(val_s) > max_len:
            raise ValueError(f"{canon} must be at most {max_len} characters, got {len(val_s)}")
        return val_s

    if isinstance(raw, bool):
        raise ValueError(f"{canon} must be a number, got {raw!r}")
    try:
        if kind == "int":
            if isinstance(raw, float):
                if not raw.is_integer():
                    raise ValueError(f"{canon} must be an integer, got {raw!r}")
                val: int | float = int(raw)
            else:
                val = int(str(raw).strip()) if isinstance(raw, str) else int(raw)
        else:
            val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{canon} must be a valid {kind}, got {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{canon} must be finite, got {raw!r}")
    lo = spec.get("min")
    hi = spec.get("max")
    ex_lo = spec.get("exclusive_min")
    if ex_lo is not None and val <= float(ex_lo):
        raise ValueError(f"{canon} must be > {ex_lo}, got {val}")
    if lo is not None and val < lo:
        raise ValueError(f"{canon} must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"{canon} must be <= {hi}, got {val}")
    return val


def raw_sampler_field_from_mapping(raw: Mapping[str, Any], key: str) -> tuple[bool, Any]:
    """Read `(present, value)` for canonical sampler `key`, honoring legacy aliases."""
    if key in raw and raw.get(key) not in (None, ""):
        return True, raw.get(key)
    for alias, target in SAMPLER_KEY_ALIASES.items():
        if target == key and alias in raw and raw.get(alias) not in (None, ""):
            return True, raw.get(alias)
    if key in raw:
        return True, raw.get(key)
    for alias, target in SAMPLER_KEY_ALIASES.items():
        if target == key and alias in raw:
            return True, raw.get(alias)
    return False, None


def parse_sampler_params(
    payload: Mapping[str, Any],
    *,
    strict: bool = True,
) -> dict[str, int | float | bool | str | None]:
    """Parse all active schema sampler entries from a request or profile mapping."""
    specs = active_sampler_field_specs()
    out: dict[str, int | float | bool | str | None] = {}
    for key in specs:
        _present, raw_val = raw_sampler_field_from_mapping(payload, key)
        try:
            out[key] = parse_sampler_field(key, raw_val, specs=specs)
        except ValueError:
            if strict:
                raise
            out[key] = None
    return out


def wire_sampler_overrides_from_params(
    sampler_params: Mapping[str, Any],
    *,
    exclude: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract all active non-None sampler overrides for wire forwarding.

    Excludes retired keys, `thinking_budget_tokens` and `thinking_loop_guard` (which
    callers pass through dedicated parameters), and any caller-supplied `exclude` keys.
    """
    specs = active_sampler_field_specs()
    skip = set(RETIRED_WIRE_KEYS) | {"thinking_budget_tokens", "thinking_loop_guard"} | set(exclude)
    out: dict[str, Any] = {}
    for key, val in sampler_params.items():
        canon = canonical_sampler_key(str(key))
        if val is None or val == "" or canon in skip:
            continue
        if canon in specs or canon in ALL_OVERRIDE_SAMPLER_KEYS:
            out[canon] = val
    return out


def build_sampler_overrides(
    sampler_params: Mapping[str, Any],
    *,
    thinking: str,
    model_row: Mapping[str, Any] | None = None,
    existing_thinking: Any = None,
) -> dict[str, Any]:
    """Build capability-gated wire sampler overrides using ONLY explicitly provided non-null fields."""
    row = model_row or {}
    engine = row.get("engine") or {}
    dec = engine.get("decoding") or {}
    rf_meta = dec.get("request_fields")
    allowed_fields = rf_meta.get("value") if isinstance(rf_meta, Mapping) else None
    allowed_set = set(allowed_fields) if isinstance(allowed_fields, list) else None
    caps = set(row.get("capabilities") or ())
    specs = active_sampler_field_specs()

    overrides: dict[str, Any] = {}
    for key, val in sampler_params.items():
        canon = canonical_sampler_key(str(key))
        if val is None or val == "" or canon in RETIRED_WIRE_KEYS:
            continue
        if canon == "thinking_budget_tokens":
            continue
        if canon == "thinking_prefix":
            continue
        spec = specs.get(canon)
        if spec is None and canon not in ALL_OVERRIDE_SAMPLER_KEYS:
            continue
        cap = spec.get("capability") if spec is not None else None
        if cap and row and cap not in caps:
            continue
        wt = str((spec or {}).get("wire_target") or canon)
        if "." not in wt and allowed_set is not None and wt not in allowed_set:
            continue
        _apply_wire_target(overrides, wt, val)

    for rk in RETIRED_WIRE_KEYS:
        overrides.pop(rk, None)
    if allowed_set is not None:
        for k in list(overrides.keys()):
            if k != "thinking" and k not in allowed_set:
                overrides.pop(k, None)

    budget = read_thinking_budget(sampler_params)
    raw_tp = sampler_params.get("thinking_prefix")
    preset_disabled = existing_thinking is False or (
        isinstance(existing_thinking, Mapping) and existing_thinking.get("type") == "disabled"
    )
    has_switch = (not row) or (
        "thinking" in caps or bool((engine.get("thinking") or {}).get("switch"))
    )
    think_obj: dict[str, Any] = (
        dict(existing_thinking) if isinstance(existing_thinking, Mapping) else {}
    )
    changed_thinking = False
    if (
        budget is not None
        and thinking != "off"
        and (thinking == "on" or not preset_disabled)
        and (not row or "thinking_budget" in caps)
    ):
        think_obj["budget_tokens"] = int(budget)
        changed_thinking = True
    if (
        isinstance(raw_tp, str)
        and 0 < len(raw_tp) <= THINKING_PREFIX_MAX_LENGTH
        and thinking != "off"
        and (thinking == "on" or not preset_disabled)
        and (not row or "thinking" in caps or has_switch)
    ):
        think_obj["prefix"] = raw_tp
        changed_thinking = True
    if changed_thinking:
        if (thinking == "on" or existing_thinking is True) and has_switch:
            think_obj["type"] = "enabled"
        overrides["thinking"] = think_obj
    return overrides


def validate_preset_params(
    params: Mapping[str, Any] | None,
    *,
    strict: bool = True,
    allow_unknown: bool = False,
    label: str = "preset",
) -> dict[str, Any]:
    """Validate and normalize a `heylook` preset `params` mapping.

    When `strict=True`, raises `ValueError` on unknown keys or invalid/out-of-range values.
    When `strict=False`, logs warnings and drops offending keys so remote store entries
    never trigger HTTP 422 on `POST /v1/messages`.
    """
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        if strict:
            raise ValueError(f"{label}: preset params must be a mapping, got {type(params).__name__}")
        logger.warning("Ignoring non-mapping preset params for %s: %r", label, type(params).__name__)
        return {}

    cleaned: dict[str, Any] = {}
    for raw_k, val in params.items():
        key = str(raw_k)
        if key not in VALID_PRESET_PARAM_KEYS:
            msg = f"{label}: unknown preset param {key!r} (allowed: {sorted(VALID_PRESET_PARAM_KEYS)})"
            if strict and not allow_unknown:
                raise ValueError(msg)
            logger.warning("Ignoring %s", msg)
            continue
        if val is None:
            continue

        if key in _PRESET_FLOAT_BOUNDS:
            lo, hi = _PRESET_FLOAT_BOUNDS[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                msg = f"{label}: preset param {key}={val!r} must be a number in [{lo}, {hi}]"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            fval = float(val)
            if not math.isfinite(fval) or fval < lo or fval > hi:
                msg = f"{label}: preset param {key}={val!r} out of range [{lo}, {hi}]"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            cleaned[key] = fval
        elif key in _PRESET_INT_BOUNDS:
            lo_i, hi_i = _PRESET_INT_BOUNDS[key]
            if isinstance(val, bool) or not isinstance(val, int):
                bound_s = f"[{lo_i}, {hi_i}]" if hi_i is not None else f">= {lo_i}"
                msg = f"{label}: preset param {key}={val!r} must be an integer ({bound_s})"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            if val < lo_i or (hi_i is not None and val > hi_i):
                bound_s = f"[{lo_i}, {hi_i}]" if hi_i is not None else f">= {lo_i}"
                msg = f"{label}: preset param {key}={val!r} out of range ({bound_s})"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            cleaned[key] = int(val)
        elif key == "seed":
            if isinstance(val, bool) or not isinstance(val, int):
                msg = f"{label}: preset param seed={val!r} must be an integer"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            cleaned[key] = int(val)
        elif key in ("enable_thinking", "preserve_thinking"):
            if not isinstance(val, bool):
                msg = f"{label}: preset param {key}={val!r} must be a bool"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            cleaned[key] = val
        elif key == "reasoning_effort":
            if not isinstance(val, str) or not val.strip():
                msg = f"{label}: preset param reasoning_effort={val!r} must be a non-empty string"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            cleaned[key] = val.strip()
        elif key == "thinking_loop_guard":
            norm_lg = val.strip().lower() if isinstance(val, str) else ""
            if norm_lg not in THINKING_LOOP_GUARD_MODES:
                msg = (
                    f"{label}: preset param thinking_loop_guard={val!r} must be one of "
                    f"{list(THINKING_LOOP_GUARD_MODES)}"
                )
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            cleaned[key] = norm_lg
        elif key == "thinking_prefix":
            if not isinstance(val, str):
                msg = f"{label}: preset param thinking_prefix={val!r} must be a string"
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            if not val:
                continue
            if len(val) > THINKING_PREFIX_MAX_LENGTH:
                msg = (
                    f"{label}: preset param thinking_prefix length {len(val)} exceeds "
                    f"{THINKING_PREFIX_MAX_LENGTH}"
                )
                if strict:
                    raise ValueError(msg)
                logger.warning("Ignoring %s", msg)
                continue
            cleaned[key] = val

    return cleaned


def _parse_semver_tuple(version: str | None) -> tuple[int, ...]:
    """Parse dotted numeric version strings (e.g. `'v2.0.458'` -> `(2, 0, 458)`)."""
    raw = str(version or "").strip().lstrip("vV")
    if not raw:
        return ()
    parts: list[int] = []
    for seg in raw.split("."):
        m = re.match(r"^(\d+)", seg.strip())
        if not m:
            break
        parts.append(int(m.group(1)))
    return tuple(parts)


def heylook_version_at_least(
    server_version: str | None,
    minimum: str = HEYLOOK_MIN_V2458_VERSION,
) -> bool:
    """Return True when `server_version >= minimum` across dotted numeric tuples."""
    sv = _parse_semver_tuple(server_version)
    mv = _parse_semver_tuple(minimum)
    if not sv or not mv:
        return False
    width = max(len(sv), len(mv))
    sv_pad = sv + (0,) * (width - len(sv))
    mv_pad = mv + (0,) * (width - len(mv))
    return sv_pad >= mv_pad


_DISCOVERY_CACHE_LOCK = threading.Lock()
_CAPABILITIES_CACHE: dict[tuple[str, Any], tuple[float, str | None]] = {}
_PRESETS_INDEX_CACHE: dict[tuple[str, Any], tuple[float, list[dict[str, Any]]]] = {}
_ACTIVE_SCHEMA_SPECS: dict[str, dict[str, Any]] = {}
_DISCOVERY_CACHE_GENERATION: int = 0
_MOCK_SCOPE_COUNTER: int = 0


def _evict_discovery_scope(scope: Any) -> None:
    with _DISCOVERY_CACHE_LOCK:
        for k in [k for k in _CAPABILITIES_CACHE if k[1] == scope]:
            _CAPABILITIES_CACHE.pop(k, None)
        for k in [k for k in _PRESETS_INDEX_CACHE if k[1] == scope]:
            _PRESETS_INDEX_CACHE.pop(k, None)


def _discovery_cache_key(base_url: str, client: httpx.Client | None = None) -> tuple[str, Any]:
    global _MOCK_SCOPE_COUNTER
    norm = normalize_heylook_base_url(base_url)
    tr = getattr(client, "_transport", None) if client is not None else None
    if isinstance(tr, httpx.MockTransport):
        scope = getattr(tr, "_h3_discovery_scope", None)
        if scope is None:
            with _DISCOVERY_CACHE_LOCK:
                _MOCK_SCOPE_COUNTER += 1
                scope = ("mock", _MOCK_SCOPE_COUNTER)
            setattr(tr, "_h3_discovery_scope", scope)
            try:
                weakref.finalize(tr, _evict_discovery_scope, scope)
            except TypeError:
                pass
    else:
        scope = "live"
    return (norm, scope)


def invalidate_heylook_discovery_cache(base_url: str | None = None) -> None:
    """Clear short-TTL `/v1/capabilities` and `/v1/presets` caches (all or for one `base_url`)."""
    global _DISCOVERY_CACHE_GENERATION
    norm: str | None = None
    if base_url is not None and str(base_url).strip():
        try:
            norm = normalize_heylook_base_url(base_url)
        except ValueError:
            norm = str(base_url).strip().rstrip("/")
    with _DISCOVERY_CACHE_LOCK:
        _DISCOVERY_CACHE_GENERATION += 1
        if norm is None:
            _CAPABILITIES_CACHE.clear()
            _PRESETS_INDEX_CACHE.clear()
            _ACTIVE_SCHEMA_SPECS.clear()
        else:
            for k in [k for k in _CAPABILITIES_CACHE if k[0] == norm]:
                _CAPABILITIES_CACHE.pop(k, None)
            for k in [k for k in _PRESETS_INDEX_CACHE if k[0] == norm]:
                _PRESETS_INDEX_CACHE.pop(k, None)


def _get_cached_server_version(base: str, client: httpx.Client | None = None) -> tuple[bool, str | None]:
    key = _discovery_cache_key(base, client)
    now = time.monotonic()
    with _DISCOVERY_CACHE_LOCK:
        entry = _CAPABILITIES_CACHE.get(key)
        if entry is not None and (now - entry[0]) < HEYLOOK_DISCOVERY_CACHE_TTL_S:
            return True, entry[1]
    return False, None


def _set_cached_server_version(base: str, version: str | None, client: httpx.Client | None = None) -> None:
    key = _discovery_cache_key(base, client)
    now = time.monotonic()
    with _DISCOVERY_CACHE_LOCK:
        if len(_CAPABILITIES_CACHE) >= 64:
            _CAPABILITIES_CACHE.clear()
        _CAPABILITIES_CACHE[key] = (now, version)


def _get_cached_presets_index(base: str, client: httpx.Client | None = None) -> list[dict[str, Any]] | None:
    key = _discovery_cache_key(base, client)
    now = time.monotonic()
    with _DISCOVERY_CACHE_LOCK:
        entry = _PRESETS_INDEX_CACHE.get(key)
        if entry is not None and (now - entry[0]) < HEYLOOK_DISCOVERY_CACHE_TTL_S:
            return [dict(p) for p in entry[1]]
    return None


def _set_cached_presets_index(
    base: str, presets: list[dict[str, Any]], client: httpx.Client | None = None
) -> None:
    key = _discovery_cache_key(base, client)
    now = time.monotonic()
    with _DISCOVERY_CACHE_LOCK:
        if len(_PRESETS_INDEX_CACHE) >= 64:
            _PRESETS_INDEX_CACHE.clear()
        _PRESETS_INDEX_CACHE[key] = (now, [dict(p) for p in presets])


def _fetch_presets_index(
    client: httpx.Client,
    base: str,
    *,
    api_key: str | None = None,
    allow_key: bool | None = None,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    if use_cache:
        cached = _get_cached_presets_index(base, client)
        if cached is not None:
            return cached
    eff_allow = _client_allow_key(base, client=client, api_key=api_key, allow_key=allow_key)
    req_hdrs = _req_headers({"Accept": "application/json"}, client=client, api_key=api_key, allow_key=eff_allow)
    r = client.get(f"{base}/v1/presets", headers=req_hdrs, timeout=10.0)
    if r.status_code >= 400:
        raise _http_error(r, base, "/v1/presets", sent_auth=_did_send_auth(r, req_hdrs, client))
    presets = [p for p in (r.json().get("presets") or []) if isinstance(p, dict)]
    _set_cached_presets_index(base, presets, client)
    return presets


def fetch_heylook_server_version(
    client: httpx.Client,
    base_url: str,
    *,
    api_key: str | None = None,
    allow_key: bool | None = None,
    use_cache: bool = True,
) -> str | None:
    """Probe `GET /v1/capabilities` for `server_version` (short-TTL cached), returning None on failure."""
    base = normalize_heylook_base_url(base_url)
    if use_cache:
        hit, cached_ver = _get_cached_server_version(base, client)
        if hit:
            return cached_ver
    eff_allow = _client_allow_key(base, client=client, api_key=api_key, allow_key=allow_key)
    hdrs = _req_headers({"Accept": "application/json"}, client=client, api_key=api_key, allow_key=eff_allow)
    try:
        resp = client.get(f"{base}/v1/capabilities", headers=hdrs, timeout=5.0)
    except Exception:
        return None
    if resp.status_code in (404, 405):
        _set_cached_server_version(base, None, client)
        return None
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    if isinstance(data, Mapping) and data.get("server_version"):
        ver = str(data["server_version"]).strip() or None
        _set_cached_server_version(base, ver, client)
        return ver
    _set_cached_server_version(base, None, client)
    return None


def fetch_heylook_preset_schema(
    client: httpx.Client,
    base_url: str,
    *,
    api_key: str | None = None,
    allow_key: bool | None = None,
) -> dict[str, Any] | None:
    """Fetch `GET /v1/presets/schema` (`2.0.448+`); return `None` on `404`/`405`."""
    base = normalize_heylook_base_url(base_url)
    eff_allow = _client_allow_key(base, client=client, api_key=api_key, allow_key=allow_key)
    hdrs = _req_headers({"Accept": "application/json"}, client=client, api_key=api_key, allow_key=eff_allow)
    r = client.get(f"{base}/v1/presets/schema", headers=hdrs, timeout=10.0)
    if r.status_code in (404, 405):
        return None
    if r.status_code >= 400:
        raise _http_error(r, base, "/v1/presets/schema", sent_auth=_did_send_auth(r, hdrs, client))
    data = r.json()
    if isinstance(data, Mapping):
        out = dict(data)
        build_sampler_field_specs(out)
        return out
    return None


def normalize_preset_tags(
    raw_tags: Any,
    *,
    strict: bool = False,
    label: str = "preset",
) -> list[str]:
    """Normalize preset tags to deduplicated lowercase strings (max 32)."""
    if raw_tags is None:
        return []
    if isinstance(raw_tags, (str, bytes)) or not isinstance(raw_tags, (list, tuple, set)):
        if strict:
            raise ValueError(f"{label}: tags must be a list of non-empty strings")
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_tags:
        if not isinstance(item, str):
            if strict:
                raise ValueError(f"{label}: tag {item!r} must be a string")
            continue
        tag = item.strip().lower()
        if not tag:
            if strict:
                raise ValueError(f"{label}: tags cannot contain empty strings")
            continue
        if tag in seen:
            continue
        seen.add(tag)
        out.append(tag)
        if len(out) >= 32:
            if strict and len(raw_tags) > 32:
                raise ValueError(f"{label}: supports at most 32 unique tags")
            break
    if strict and len(out) == 32:
        unique_total = {str(t).strip().lower() for t in raw_tags if isinstance(t, str) and str(t).strip()}
        if len(unique_total) > 32:
            raise ValueError(f"{label}: supports at most 32 unique tags")
    return out

HEYLOOK_PROVENANCE_KEYS: tuple[str, ...] = (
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

logger = logging.getLogger(__name__)

# Canonical prompt-mode / pipeline keys mapped to `bench/sync_heylook_presets.py` catalog slugs.
CANONICAL_PRESET_SLUGS: dict[str, str] = {
    "t2va": "h3-video-t2va",
    "i2va": "h3-video-i2va",
    "fl2va": "h3-video-fl2va",
    "l2va": "h3-video-l2va",
    "ref2va": "h3-video-ref2va",
    "section_edits": "h3-auto-edit-sections",
    "edit_lines": "h3-auto-edit-lines",
    "t2i": "h3-image-t2i",
    "t2i + aspect_ratio": "h3-image-t2i-ar",
    "t2i_design": "h3-image-t2i-design",
    "t2i_design + aspect_ratio": "h3-image-t2i-design-ar",
    "edit": "h3-image-edit",
    "edit + aspect_ratio": "h3-image-edit-ar",
    "ph3_t2i": "h3-ph3-t2i",
    "ph3_edit": "h3-ph3-edit",
    "pika_edit_structured": "h3-general-image-edit",
    "general_image_edit": "h3-general-image-edit",
    "director_reticle_suggest": "h3-director-reticle-suggest",
    "director_scene_suggest": "h3-director-scene-suggest",
    "director_shot_continue": "h3-director-shot-continue",
    "query_router_dub": "h3-query-router-dub",
    "query_router_soundscape": "h3-query-router-soundscape",
}


class HeylookOverloadedError(RuntimeError):
    """Retryable HTTP 503 (`model_overloaded` / Metal OOM) or SSE `overloaded_error` signal."""

    def __init__(self, message: str = "model_overloaded", retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class HeylookRateLimitError(PermissionError):
    """HTTP 429 rate-limit / auth-throttle signal carrying optional `Retry-After` seconds."""

    def __init__(self, message: str = "rate_limited", retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class HeylookCancelledError(RuntimeError):
    """Raised when an active or queued `heylook` request is cancelled."""


def _force_close_httpx_client(client: httpx.Client) -> None:
    """Shutdown live `httpcore` sockets before closing `client` so blocked `recv()` wakes on Linux."""
    transports = [getattr(client, "_transport", None), *(getattr(client, "_mounts", {}) or {}).values()]
    for tr in transports:
        if tr is None:
            continue
        pool = getattr(tr, "_pool", None)
        if pool is None:
            continue
        try:
            conns = list(getattr(pool, "_connections", ()) or ())
        except Exception:
            continue
        for conn in conns:
            inner = getattr(conn, "_connection", conn)
            stream = getattr(inner, "_network_stream", None)
            if stream is None:
                continue
            sock = None
            get_extra = getattr(stream, "get_extra_info", None)
            if callable(get_extra):
                try:
                    sock = get_extra("socket")
                except Exception:
                    sock = None
            if sock is None:
                sock = getattr(stream, "_sock", None)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
    try:
        client.close()
    except Exception:
        pass


class HeylookCancelToken:
    """Thread-safe cancellation and upstream `DELETE /v1/requests/{id}` coordinator."""

    def __init__(
        self,
        cancel_exc: Callable[[], BaseException] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        # Held across the DELETE itself, so it is separate from `_lock`, which `check()` and the
        # request bookkeeping take and must never wait on the network for.
        self._delete_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._cancel_exc = cancel_exc
        self._base_url: str = ""
        self._request_id: str = ""
        self._api_key: str | None = None
        self._allow_key: bool | None = None
        self._upstream_confirmed: bool = False
        self._active_client: httpx.Client | None = None

    @property
    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def active_request_id(self) -> str:
        with self._lock:
            return self._request_id

    def _make_exc(self, message: str = "heylook request cancelled") -> BaseException:
        if self._cancel_exc is not None:
            return self._cancel_exc()
        return HeylookCancelledError(message)

    def check(self) -> None:
        if self._cancel_event.is_set():
            raise self._make_exc()

    def attach_client(self, client: httpx.Client | None, *, if_unset: bool = False) -> bool:
        """Attach the active `httpx.Client` so `cancel()` can close stalled sockets after `DELETE`."""
        if client is None:
            return False
        cancelled_now = False
        attached = False
        with self._lock:
            if if_unset and self._active_client is not None:
                return False
            self._active_client = client
            attached = True
            cancelled_now = self._cancel_event.is_set()
        if cancelled_now:
            _force_close_httpx_client(client)
            raise self._make_exc()
        return attached

    def detach_client(self, client: httpx.Client | None = None) -> None:
        with self._lock:
            if client is None or self._active_client is client:
                self._active_client = None

    def begin_request(
        self,
        base: str,
        req_id: str,
        *,
        api_key: str | None = None,
        allow_key: bool | None = None,
    ) -> None:
        with self._lock:
            if self._cancel_event.is_set():
                raise self._make_exc()
            self._base_url = base
            self._request_id = str(req_id or "")
            self._api_key = api_key
            self._allow_key = allow_key
            self._upstream_confirmed = False

    def update_request_id(self, req_id: str) -> None:
        rid = str(req_id or "").strip()
        if not rid:
            return
        with self._lock:
            if rid != self._request_id:
                self._request_id = rid
                self._upstream_confirmed = False

    def end_request(self) -> None:
        with self._lock:
            self._base_url = ""
            self._request_id = ""
            self._api_key = None
            self._allow_key = None
            self._upstream_confirmed = False

    def cancel(self) -> dict[str, Any]:
        """Signal local abort, issue `DELETE /v1/requests/{id}`, then close any stalled socket."""
        self._cancel_event.set()
        upstream_ok = self.cancel_if_needed()
        with self._lock:
            rid = self._request_id
            active_c = self._active_client
        if active_c is not None:
            _force_close_httpx_client(active_c)
        return {"cancelled": True, "request_id": rid, "upstream_cancelled": upstream_ok}

    def cancel_if_needed(self) -> bool:
        """Issue `DELETE /v1/requests/{id}` unless upstream already confirmed cancellation.

        One caller at a time. `cancel()` and the stream's own abort path both land here, on two
        threads; the second waits for the first's answer and sends its own DELETE only when the
        first was not confirmed (a 404 before the request reached the wire, or a failed call).
        """
        with self._delete_lock:
            with self._lock:
                base = self._base_url
                rid = self._request_id
                api_key = self._api_key
                allow_key = self._allow_key
                if not base or not rid:
                    return False
                if self._upstream_confirmed:
                    return True
            ok = False
            try:
                ok = bool(
                    cancel_heylook_request(
                        base,
                        rid,
                        client=None,
                        api_key=api_key,
                        allow_key=allow_key,
                    )
                )
            except Exception:
                ok = False
            if ok:
                with self._lock:
                    if self._request_id == rid:
                        self._upstream_confirmed = True
            return ok


@dataclass
class HeylookStreamResult:
    text: str = ""
    thinking: str = ""
    model: str = ""
    request_id: str = ""
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: dict = field(default_factory=dict)
    performance: dict = field(default_factory=dict)
    cache_read_input_tokens: int = 0
    vision_cached_images: int = 0
    decoding: dict[str, Any] = field(default_factory=dict)
    prefill_processed: int = 0
    prefill_total: int = 0


def _extract_inline_thinking(raw_text: str) -> str:
    """Extract leading `<think>...</think>` blocks when an engine emits tags inside `text`."""
    parts: list[str] = []
    s = raw_text.strip()
    while s.startswith("<think>"):
        end = s.find("</think>")
        if end < 0:
            break
        chunk = s[len("<think>"):end].strip()
        if chunk:
            parts.append(chunk)
        s = s[end + len("</think>"):].strip()
    if not parts and "</think>" in s and "<think>" not in s.split("</think>", 1)[0]:
        chunk = s.split("</think>", 1)[0].strip()
        if chunk:
            parts.append(chunk)
    return "\n\n".join(parts)


def normalize_heylook_base_url(base_url: str) -> str:
    raw = (base_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"invalid heylook base_url {base_url!r}; expected http://<host>:<port> or https://<host>"
        )
    return raw


def resolve_heylook_base_url(base_url: str = "") -> str:
    """Resolve `base_url` with priority: explicit widget > `H3_HEYLOOK_URL` (env or `h3.env`) > default."""
    explicit = (base_url or "").strip()
    if explicit:
        return normalize_heylook_base_url(explicit)
    h3_env.load()
    env_url = (os.environ.get("H3_HEYLOOK_URL") or "").strip()
    if env_url:
        return normalize_heylook_base_url(env_url)
    return HEYLOOK_DEFAULT_BASE_URL


def _origin_tuple(url: str) -> tuple[str, str | None, int]:
    p = urllib.parse.urlsplit(url)
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower() or None
    port = p.port or (443 if scheme == "https" else 80)
    return (scheme, host, port)


def is_trusted_heylook_url(url: str, configured_base_url: str | None = None) -> bool:
    """Return True if `url` shares the configured origin or targets loopback (safe for configured API key)."""
    norm = normalize_heylook_base_url(url)
    scheme, host, port = _origin_tuple(norm)
    if configured_base_url:
        try:
            cfg = _origin_tuple(normalize_heylook_base_url(configured_base_url))
            if (scheme, host, port) == cfg:
                return True
        except ValueError:
            pass
    return host in ("127.0.0.1", "localhost", "::1")


def _resolve_allow_key(
    raw_url: str,
    *,
    api_key: str | None = None,
    trust_base_url: bool = False,
) -> bool:
    """Allow ambient API-key injection only when `raw_url` is blank, loopback, or matches configured origin."""
    if trust_base_url or (api_key and api_key.strip()):
        return True
    raw = (raw_url or "").strip()
    if not raw:
        return True
    configured_urls: list[str] = []
    try:
        env_default = resolve_heylook_base_url("")
        if env_default:
            configured_urls.append(env_default)
    except ValueError:
        pass
    alt_env = (os.environ.get("HEYLOOK_URL") or "").strip()
    if alt_env:
        configured_urls.append(alt_env)
    try:
        for cfg_url in configured_urls:
            if is_trusted_heylook_url(raw, configured_base_url=cfg_url):
                return True
        return is_trusted_heylook_url(raw, configured_base_url=None)
    except ValueError:
        return False


def sanitize_heylook_error(message: str, base_url: str) -> str:
    """Scrub non-loopback `base_url` hosts/IPs from error strings returned to UI clients."""
    msg = str(message or "")
    raw_base = str(base_url or "").strip().rstrip("/")
    if not msg or not raw_base:
        return msg
    parsed = urllib.parse.urlsplit(raw_base)
    host = parsed.hostname or ""
    if not host or host in ("127.0.0.1", "localhost", "::1"):
        return msg
    port = f":{parsed.port}" if parsed.port else ""
    masked_host = f"<configured-host>{port}"
    masked_url = f"{parsed.scheme}://{masked_host}"
    msg = msg.replace(raw_base + "/", masked_url + "/").replace(raw_base, masked_url)
    if parsed.netloc:
        msg = msg.replace(parsed.netloc, masked_host)
    if len(host) > 4:
        msg = msg.replace(host, "<configured-host>")
    return msg


def _read_h3_env_key_file() -> str:
    env_file = Path(os.environ.get("H3_ENV_FILE") or h3_env.ENV_FILE)
    try:
        parsed = h3_env.parse(env_file.read_text(encoding="utf-8"))
    except OSError:
        return ""
    return (parsed.get("H3_HEYLOOK_API_KEY_FILE") or "").strip()


def _resolve_heylook_api_key_details(explicit: str | None = None) -> tuple[str | None, str, str | None]:
    """Resolve access-gate key and non-secret source metadata without leaking secrets or mutating `H3_HEYLOOK_URL`."""
    if explicit and explicit.strip():
        return explicit.strip(), "explicit", None
    env_key = os.environ.get("HEYLOOK_API_KEY", "").strip()
    if env_key:
        return env_key, "HEYLOOK_API_KEY", None

    candidate: tuple[Path, str, bool] | None = None
    if "HEYLOOK_API_KEY_FILE" in os.environ:
        raw_path = os.environ["HEYLOOK_API_KEY_FILE"].strip()
        if raw_path:
            candidate = (Path(raw_path).expanduser(), "HEYLOOK_API_KEY_FILE", True)
    else:
        h3_file = os.environ.get("H3_HEYLOOK_API_KEY_FILE", "").strip() or _read_h3_env_key_file()
        if h3_file:
            candidate = (Path(h3_file).expanduser(), "H3_HEYLOOK_API_KEY_FILE", True)
        else:
            candidate = (Path.home() / ".heylook" / "api_key", "~/.heylook/api_key", False)

    if candidate is None:
        return None, "none", None

    p, src, is_explicit = candidate
    try:
        if not p.is_file():
            return None, "none", None
        st = p.stat()
    except OSError:
        return None, "none", None

    if is_explicit:
        if (st.st_mode & 0o027) != 0:
            return (
                None,
                "none",
                f"ignored {src}: must not be group-writable or readable by others (chmod 640 or 600)",
            )
    elif (st.st_mode & 0o077) != 0:
        return None, "none", f"ignored {src}: permissions must be mode 0600 (run chmod 600)"

    try:
        val = p.read_text(encoding="utf-8").strip()
    except OSError:
        return None, "none", None
    if not val:
        return None, "none", f"ignored {src}: file is empty"
    return val, src, None


def resolve_heylook_api_key(explicit: str | None = None) -> tuple[str | None, str]:
    """Resolve `heylook` access-gate key (`(key, source)`): explicit `0640`/`0600` (`0o027`) or auto-discovered `0600` (`0o077`)."""
    key, src, _warn = _resolve_heylook_api_key_details(explicit)
    return key, src


def heylook_auth_headers(api_key: str | None = None) -> dict[str, str]:
    """Return `{\"x-api-key\": key}` when a `heylook` credential is configured, else `{}`."""
    key, _src = resolve_heylook_api_key(api_key)
    return {"x-api-key": key} if key else {}


def _client_allow_key(
    base: str,
    *,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    allow_key: bool | None = None,
) -> bool:
    if allow_key is not None:
        return bool(allow_key)
    if client is not None:
        c_allow = getattr(client, "_h3_allow_key", None)
        if c_allow is not None:
            return bool(c_allow)
    return _resolve_allow_key(base, api_key=api_key)


def _did_send_auth(
    r: httpx.Response,
    headers: Mapping[str, str] | None = None,
    client: httpx.Client | None = None,
) -> bool:
    req = getattr(r, "request", None)
    if req is not None and getattr(req, "headers", None) is not None:
        return bool(req.headers.get("x-api-key") or req.headers.get("authorization"))
    if headers:
        low = {k.lower() for k in headers}
        if "x-api-key" in low or "authorization" in low:
            return True
    if client is not None:
        ch = getattr(client, "headers", None)
        if ch is not None and hasattr(ch, "keys"):
            clow = {k.lower() for k in ch.keys()}
            if "x-api-key" in clow or "authorization" in clow:
                return True
        if getattr(client, "_h3_has_key", False):
            return True
    return False


def _req_headers(
    extra: dict[str, str] | None = None,
    *,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    allow_key: bool | None = True,
) -> dict[str, str]:
    hdrs = dict(extra or {})
    client_allow = getattr(client, "_h3_allow_key", True) if client is not None else True
    eff_allow = True if allow_key is None else bool(allow_key)
    if (not eff_allow or not client_allow) and not (api_key and api_key.strip()):
        return hdrs
    low_keys = {k.lower() for k in hdrs}
    if client is not None:
        client_headers = getattr(client, "headers", None)
        if client_headers is not None and hasattr(client_headers, "keys"):
            low_keys |= {k.lower() for k in client_headers.keys()}
    if "x-api-key" not in low_keys and "authorization" not in low_keys:
        hdrs.update(heylook_auth_headers(api_key))
    return hdrs


def make_heylook_client(
    base: str,
    *,
    timeout: Any = None,
    api_key: str | None = None,
    allow_key: bool | None = None,
    event_hooks: dict[str, list[Any]] | None = None,
) -> httpx.Client:
    """Create a redirect-disabled, origin-scoped `httpx.Client` injecting `x-api-key` only for trusted origins."""
    expected_origin = _origin_tuple(normalize_heylook_base_url(base))
    eff_allow = _resolve_allow_key(base, api_key=api_key) if allow_key is None else bool(allow_key)
    use_key = eff_allow or bool(api_key and api_key.strip())
    key, _src = resolve_heylook_api_key(api_key) if use_key else (None, "none")

    def _auth_origin_hook(request: httpx.Request) -> None:
        if use_key and _origin_tuple(str(request.url)) == expected_origin:
            if key and not ("x-api-key" in request.headers or "authorization" in request.headers):
                request.headers["x-api-key"] = key
        else:
            request.headers.pop("x-api-key", None)
            request.headers.pop("authorization", None)

    merged_hooks: dict[str, list[Any]] = {}
    for hook_name, fn_list in (event_hooks or {}).items():
        merged_hooks[hook_name] = list(fn_list)
    merged_hooks["request"] = [_auth_origin_hook, *merged_hooks.get("request", [])]

    c = httpx.Client(
        trust_env=False,
        follow_redirects=False,
        timeout=timeout if timeout is not None else DEFAULT_STREAM_TIMEOUT,
        event_hooks=merged_hooks,
    )
    setattr(c, "_h3_allow_key", use_key)
    setattr(c, "_h3_has_key", bool(key))
    return c


def _snap_dimensions_to_patch_align(
    orig_w: int,
    orig_h: int,
    *,
    max_edge: int = HEYLOOK_IMAGE_MAX_EDGE,
    patch_align_px: int | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    max_soft_tokens: int | None = None,
) -> tuple[int, int]:
    """Compute target `(w, h)` bounded by `max_edge`/`max_pixels`/`max_soft_tokens` and snapped to `patch_align_px`."""
    w = max(1, int(orig_w))
    h = max(1, int(orig_h))
    if max(w, h) > max_edge:
        scale = float(max_edge) / float(max(w, h))
        w = max(1, int(round(w * scale)))
        h = max(1, int(round(h * scale)))
    align = int(patch_align_px) if patch_align_px and int(patch_align_px) > 1 else 0
    eff_max_pixels = int(max_pixels) if (max_pixels and int(max_pixels) > 0) else 0
    if max_soft_tokens and int(max_soft_tokens) > 0 and align > 0:
        soft_cap = int(max_soft_tokens) * align * align
        eff_max_pixels = min(eff_max_pixels, soft_cap) if eff_max_pixels > 0 else soft_cap
    if eff_max_pixels > 0 and (w * h) > eff_max_pixels:
        scale = math.sqrt(float(eff_max_pixels) / float(w * h))
        w = max(1, int(w * scale))
        h = max(1, int(h * scale))
    if not align:
        return w, h
    tw = max(align, int(round(w / align)) * align)
    th = max(align, int(round(h / align)) * align)
    while max(tw, th) > max_edge and (tw > align or th > align):
        if tw >= th and tw > align:
            tw -= align
        elif th > align:
            th -= align
        else:
            break
    if eff_max_pixels > 0:
        while (tw * th) > eff_max_pixels and (tw > align or th > align):
            if tw >= th and tw > align:
                tw -= align
            elif th > align:
                th -= align
            else:
                break
    if min_pixels and min_pixels > 0:
        min_px = int(min_pixels)
        while (tw * th) < min_px:
            cand_w = tw + align if (tw * orig_h <= th * orig_w) else tw
            cand_h = th if cand_w != tw else (th + align)
            if max(cand_w, cand_h) > max_edge or (eff_max_pixels > 0 and cand_w * cand_h > eff_max_pixels):
                alt_w = tw if cand_w != tw else (tw + align)
                alt_h = th + align if (alt_w == tw) else th
                if max(alt_w, alt_h) > max_edge or (eff_max_pixels > 0 and alt_w * alt_h > eff_max_pixels):
                    break
                tw, th = alt_w, alt_h
            else:
                tw, th = cand_w, cand_h
    return tw, th


def _encode_pil_under_limits(
    img: Image.Image,
    *,
    keep_png: bool,
    jpeg_quality: int = HEYLOOK_JPEG_QUALITY,
    max_pixels: int | None = None,
    max_bytes: int | None = None,
) -> tuple[tuple[str, str], tuple[int, int]]:
    """Encode `img` within single-image pixel (`40 MP`) and wire byte (`25 MB`) ceilings."""
    eff_max_px = HEYLOOK_MAX_IMAGE_PIXELS if max_pixels is None else int(max_pixels)
    eff_max_bytes = HEYLOOK_MAX_IMAGE_BYTES if max_bytes is None else int(max_bytes)

    if eff_max_px > 0 and img.width * img.height > eff_max_px:
        scale = math.sqrt(float(eff_max_px) / float(img.width * img.height))
        tw = max(1, int(img.width * scale))
        th = max(1, int(img.height * scale))
        img = img.resize((tw, th), Image.Resampling.LANCZOS)

    # Keep both decoded bytes and base64 wire payload within `eff_max_bytes`.
    max_raw = max(1, (eff_max_bytes // 4) * 3) if eff_max_bytes > 0 else 0

    buf = _pyio.BytesIO()
    if keep_png:
        img.save(buf, format="PNG", optimize=True)
        media_type = "image/png"
    else:
        img.convert("RGB").save(buf, format="JPEG", quality=int(jpeg_quality))
        media_type = "image/jpeg"
    raw = buf.getvalue()

    if max_raw > 0 and len(raw) > max_raw:
        rgb = img.convert("RGB")
        media_type = "image/jpeg"
        raw_qualities = (int(jpeg_quality), 75, 60) if keep_png else (75, 60)
        qualities: list[int] = []
        for q in sorted(raw_qualities, reverse=True):
            if q not in qualities:
                qualities.append(q)
        for q in qualities:
            q_buf = _pyio.BytesIO()
            rgb.save(q_buf, format="JPEG", quality=q)
            raw = q_buf.getvalue()
            if len(raw) <= max_raw:
                break
        if len(raw) > max_raw:
            for _ in range(6):
                if max(rgb.width, rgb.height) <= 64:
                    break
                rgb = rgb.resize(
                    (max(1, int(rgb.width * 0.75)), max(1, int(rgb.height * 0.75))),
                    Image.Resampling.LANCZOS,
                )
                s_buf = _pyio.BytesIO()
                rgb.save(s_buf, format="JPEG", quality=75)
                raw = s_buf.getvalue()
                if len(raw) <= max_raw:
                    break
        img = rgb

    return (base64.b64encode(raw).decode("ascii"), media_type), (int(img.width), int(img.height))


def _prepare_heylook_image_with_size(
    path_or_bytes: bytes | str | Path,
    *,
    vision_meta: Mapping[str, Any] | None = None,
    max_edge: int | None = None,
    target_size: tuple[int, int] | None = None,
) -> tuple[tuple[str, str], tuple[int, int]]:
    """Downscale a file/bytes image for `heylook` `/v1/messages`, returning `((b64, media_type), (width, height))`."""
    src = _pyio.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    with Image.open(src) as opened:
        keep_png = (opened.format or "").upper() == "PNG"
        img = ImageOps.exif_transpose(opened)
    eff_max = max(32, int(max_edge)) if max_edge is not None else HEYLOOK_IMAGE_MAX_EDGE
    if target_size is not None and len(target_size) == 2 and target_size[0] > 0 and target_size[1] > 0:
        tw, th = int(target_size[0]), int(target_size[1])
        if (tw, th) != (img.width, img.height):
            img = img.resize((tw, th), Image.Resampling.LANCZOS)
    else:
        vmeta = vision_meta if isinstance(vision_meta, Mapping) else {}
        patch_align = vmeta.get("patch_align_px")
        min_px = vmeta.get("min_pixels")
        max_px = vmeta.get("max_pixels")
        max_soft = vmeta.get("max_soft_tokens")
        if patch_align or min_px or max_px or max_soft:
            tw, th = _snap_dimensions_to_patch_align(
                img.width,
                img.height,
                max_edge=eff_max,
                patch_align_px=patch_align,
                min_pixels=min_px,
                max_pixels=max_px,
                max_soft_tokens=max_soft,
            )
            if (tw, th) != (img.width, img.height):
                img = img.resize((tw, th), Image.Resampling.LANCZOS)
        else:
            img.thumbnail((eff_max, eff_max), Image.Resampling.LANCZOS)
    return _encode_pil_under_limits(img, keep_png=keep_png)


def prepare_heylook_image(
    path_or_bytes: bytes | str | Path,
    *,
    vision_meta: Mapping[str, Any] | None = None,
    max_edge: int | None = None,
    target_size: tuple[int, int] | None = None,
) -> tuple[str, str]:
    """Downscale a file/bytes image for `heylook` `/v1/messages` (`(raw_base64, media_type)`).

    Applies EXIF orientation after inspecting `.format`, bounds longest edge at
    `max_edge` (default 2048 px), optionally resizes once to `target_size` (e.g. from
    `POST /v1/models/{id}/image-plan`) or snaps `(w, h)` to `engine.vision.patch_align_px`,
    `>= min_pixels`, and `max_soft_tokens`, keeps PNG as PNG, and encodes everything else
    as quality-85 RGB JPEG.
    """
    encoded, _ = _prepare_heylook_image_with_size(
        path_or_bytes,
        vision_meta=vision_meta,
        max_edge=max_edge,
        target_size=target_size,
    )
    return encoded


def _prepare_heylook_tensor_with_size(
    img_tensor: Any,
    *,
    index: int = 1,
    vision_meta: Mapping[str, Any] | None = None,
    max_edge: int | None = None,
) -> tuple[tuple[str, str], tuple[int, int]]:
    """Downscale a ComfyUI `[1, H, W, C]` float image tensor, returning `((b64, media_type), (width, height))`."""
    shape = tuple(int(d) for d in img_tensor.shape)
    if len(shape) != 4 or shape[0] != 1 or shape[3] not in (3, 4):
        raise ValueError(
            f"image_{index} must be a single still image with shape [1, H, W, 3|4], got {shape}"
        )
    arr = img_tensor[0].detach().cpu().numpy() if hasattr(img_tensor, "detach") else np.asarray(img_tensor[0])
    u8 = np.clip(np.rint(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    has_alpha = u8.shape[2] == 4 and bool(np.any(u8[:, :, 3] < 255))
    pil_mode = "RGBA" if has_alpha else "RGB"
    img = Image.fromarray(u8 if has_alpha else u8[:, :, :3], mode=pil_mode)
    eff_max = max(32, int(max_edge)) if max_edge is not None else HEYLOOK_IMAGE_MAX_EDGE
    vmeta = vision_meta if isinstance(vision_meta, Mapping) else {}
    patch_align = vmeta.get("patch_align_px")
    min_px = vmeta.get("min_pixels")
    max_px = vmeta.get("max_pixels")
    max_soft = vmeta.get("max_soft_tokens")
    if patch_align or min_px or max_px or max_soft:
        tw, th = _snap_dimensions_to_patch_align(
            img.width,
            img.height,
            max_edge=eff_max,
            patch_align_px=patch_align,
            min_pixels=min_px,
            max_pixels=max_px,
            max_soft_tokens=max_soft,
        )
        if (tw, th) != (img.width, img.height):
            img = img.resize((tw, th), Image.Resampling.LANCZOS)
    else:
        img.thumbnail((eff_max, eff_max), Image.Resampling.LANCZOS)
    return _encode_pil_under_limits(img, keep_png=has_alpha)


def prepare_heylook_tensor(
    img_tensor: Any,
    *,
    index: int = 1,
    vision_meta: Mapping[str, Any] | None = None,
    max_edge: int | None = None,
) -> tuple[str, str]:
    """Downscale a ComfyUI `[1, H, W, C]` float image tensor to `(raw_base64, media_type)`."""
    encoded, _ = _prepare_heylook_tensor_with_size(
        img_tensor,
        index=index,
        vision_meta=vision_meta,
        max_edge=max_edge,
    )
    return encoded


def normalize_image_detail(raw: Any) -> str:
    """Normalize a per-picture vision detail choice: `'auto'`, `'fast'`, `'detailed'`, or a whole-number token budget in `HEYLOOK_IMAGE_BUDGET_RANGE`."""
    if raw is None:
        return "auto"
    if isinstance(raw, bool):
        raise ValueError(f"picture detail must be 'auto', 'fast', 'detailed', or an integer in {list(HEYLOOK_IMAGE_BUDGET_RANGE)}, got {raw!r}")
    low, high = HEYLOOK_IMAGE_BUDGET_RANGE
    if isinstance(raw, int):
        if low <= raw <= high:
            return str(raw)
        raise ValueError(f"picture detail token budget must be from {low} to {high}, got {raw!r}")
    if isinstance(raw, str):
        detail = raw.strip().lower()
        if not detail or detail == "auto":
            return "auto"
        if detail in ("fast", "detailed"):
            return detail
        if detail.isascii() and detail.isdigit():
            n = int(detail)
            if low <= n <= high:
                return str(n)
            raise ValueError(f"picture detail token budget must be from {low} to {high}, got {raw!r}")
    raise ValueError(f"picture detail must be 'auto', 'fast', 'detailed', or an integer in {list(HEYLOOK_IMAGE_BUDGET_RANGE)}, got {raw!r}")


def image_detail_budgets(model_row: Mapping[str, Any] | None, server_version: str | None) -> dict[str, Any] | None:
    """The image-block `max_tokens` ladder and presets supported by this `/v1/models` row.

    None where the setting would be ignored: a server before `HEYLOOK_MIN_IMAGE_BUDGET_VERSION`,
    an engine other than MLX, or a model that takes no pictures.
    """
    row = model_row if isinstance(model_row, Mapping) else {}
    engine = row.get("engine") if isinstance(row.get("engine"), Mapping) else {}
    runtime = str(_fact_value(engine, "runtime") or row.get("provider") or "").strip().lower()
    if (
        runtime != "mlx"
        or "vision" not in (row.get("capabilities") or ())
        or not heylook_version_at_least(server_version, HEYLOOK_MIN_IMAGE_BUDGET_VERSION)
    ):
        return None
    vision = engine.get("vision") if isinstance(engine.get("vision"), Mapping) else {}
    low, high = HEYLOOK_IMAGE_BUDGET_RANGE
    raw_steps = vision.get("supported_soft_tokens")
    supported = (
        sorted({int(v) for v in raw_steps if not isinstance(v, bool) and isinstance(v, int) and low <= v <= high})
        if isinstance(raw_steps, (list, tuple))
        else []
    )
    raw_def = vision.get("max_soft_tokens")
    default_tok = (
        int(raw_def)
        if not isinstance(raw_def, bool) and isinstance(raw_def, int) and low <= raw_def <= high
        else None
    )
    if supported:
        options = [t for t in supported if t != default_tok]
        if not options:
            options = list(supported)
        detailed_tok = supported[-1]
        if 280 in options:
            fast_tok = 280
        else:
            below_def = [t for t in options if default_tok is not None and t < default_tok]
            fast_tok = below_def[-1] if below_def else options[0]
        return {
            "fast": fast_tok,
            "detailed": detailed_tok,
            "options": options,
            "default": default_tok,
            "max": supported[-1],
            "stepped": True,
        }
    raw_max_px = vision.get("max_pixels")
    raw_align = vision.get("patch_align_px")
    has_pixel_cap = (
        not isinstance(raw_max_px, bool)
        and isinstance(raw_max_px, int)
        and raw_max_px > 0
        and not isinstance(raw_align, bool)
        and isinstance(raw_align, int)
        and raw_align > 0
    )
    if has_pixel_cap:
        max_cap = min(int(raw_max_px) // (int(raw_align) ** 2), high)
    else:
        max_cap = high
    max_cap = max(low, min(high, max_cap))
    if default_tok is not None:
        options = [t for t in IMAGE_DETAIL_SIZE_TIERS if low <= t < default_tok]
    elif has_pixel_cap:
        options = [t for t in IMAGE_DETAIL_SIZE_TIERS if low <= t <= max_cap]
    else:
        options = [t for t in IMAGE_DETAIL_SIZE_TIERS if low <= t <= IMAGE_DETAIL_DEFAULT_MAX_TOKENS]
    fast_tok = 512 if 512 in options else (options[0] if options else min(512, max_cap))
    detailed_tok = 1024 if 1024 in options else (options[-1] if options else min(1024, max_cap))
    return {
        "fast": fast_tok,
        "detailed": detailed_tok,
        "options": options,
        "default": default_tok,
        "max": max_cap,
        "stepped": False,
    }


def resolve_image_max_tokens(
    client: httpx.Client,
    base_url: str,
    model_row: Mapping[str, Any] | None,
    details: Sequence[str] | None,
    *,
    api_key: str | None = None,
) -> list[int | None] | None:
    """Each picture's `max_tokens` for the model that will read it; None when no picture sends one."""
    wanted = [normalize_image_detail(d) for d in (details or ())]
    if all(d == "auto" for d in wanted):
        return None
    budgets = image_detail_budgets(model_row, fetch_heylook_server_version(client, base_url, api_key=api_key))
    if not budgets:
        return None
    out: list[int | None] = []
    all_steps = (
        sorted(set(budgets["options"]) | ({budgets["default"]} if budgets["default"] is not None else set()))
        if budgets["stepped"]
        else []
    )
    for d in wanted:
        if d == "auto":
            out.append(None)
        elif d in ("fast", "detailed"):
            out.append(int(budgets[d]))
        else:
            n = int(d)
            if budgets["stepped"]:
                le = [s for s in all_steps if s <= n]
                out.append(le[-1] if le else all_steps[0])
            else:
                out.append(min(n, int(budgets["max"])))
    return out


def _image_max_tokens_at(image_max_tokens: Sequence[int | None] | None, idx: int) -> int | None:
    """Picture `idx`'s `max_tokens`, refused here when heylook would answer it with a 422."""
    value = image_max_tokens[idx] if image_max_tokens is not None and idx < len(image_max_tokens) else None
    if value is None:
        return None
    low, high = HEYLOOK_IMAGE_BUDGET_RANGE
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"image max_tokens must be a whole number from {low} to {high}, got {value!r}")
    return value


def build_heylook_video_blocks(
    frames: list[tuple[str, str]],
    *,
    model_row: Mapping[str, Any] | None = None,
    fps: float = 2.0,
    video_label: str = "<Video 1>",
    frame_timestamps_s: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Build native MLX `video` frame-burst content blocks when supported, else labeled keyframes."""
    if not frames:
        return []
    caps = set((model_row or {}).get("capabilities") or ()) if isinstance(model_row, Mapping) else set()
    engine = (model_row or {}).get("engine") if isinstance(model_row, Mapping) else {}
    vmeta = engine.get("vision") if isinstance(engine, Mapping) and isinstance(engine.get("vision"), Mapping) else {}
    if "video" in caps and bool(vmeta.get("supports_video", True)):
        seq = list(frames)
        max_frames = HEYLOOK_MAX_VIDEO_FRAMES
        t_patch = max(1, int(vmeta.get("temporal_patch_size") or 1))
        eff_cap = (max_frames // t_patch) * t_patch if t_patch <= max_frames else max_frames
        if len(seq) > eff_cap:
            if eff_cap <= 1:
                seq = [seq[0]]
            else:
                idxs = [round(i * (len(seq) - 1) / (eff_cap - 1)) for i in range(eff_cap)]
                seq = [seq[i] for i in idxs]
        if t_patch > 1 and len(seq) >= 1 and len(seq) < max_frames:
            rem = len(seq) % t_patch
            if rem != 0:
                pad = min(t_patch - rem, max_frames - len(seq))
                seq.extend([seq[-1]] * pad)
        if len(seq) > max_frames:
            seq = seq[:max_frames]
        return [
            {"type": "text", "text": f"{video_label}:"},
            {
                "type": "video",
                "source": {
                    "type": "frames",
                    "frames": [{"media_type": mt, "data": b64} for b64, mt in seq],
                    "fps": float(fps),
                },
            },
        ]
    blocks: list[dict[str, Any]] = []
    for idx, (b64_data, media_type) in enumerate(frames):
        ts = (
            f" t={frame_timestamps_s[idx]:.2f}s"
            if frame_timestamps_s is not None and idx < len(frame_timestamps_s)
            else f" frame {idx + 1}"
        )
        blocks.append({"type": "text", "text": f"{video_label} keyframe{ts}:"})
        blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64_data,
                },
            }
        )
    return blocks


def _fact_value(node: Any, *keys: str) -> Any:
    cur = node
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur.get("value") if isinstance(cur, dict) else None


def _parse_retry_after(r: httpx.Response) -> float | None:
    raw = (r.headers.get("Retry-After") or "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _http_error(
    r: httpx.Response,
    base: str,
    path: str,
    *,
    sent_auth: bool | None = None,
) -> Exception:
    try:
        payload = r.json()
    except Exception:
        payload = None
    err_obj = payload.get("error") if isinstance(payload, dict) and isinstance(payload.get("error"), dict) else {}
    err_code = err_obj.get("code")
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if detail is None:
        detail = err_obj.get("message")
    if detail is None and payload is not None:
        detail = str(payload)[:240]
    elif detail is None:
        detail = r.text[:240]

    if r.status_code == 503:
        code_low = str(err_code or "").strip().lower()
        type_low = str(err_obj.get("type") or "").strip().lower()
        if code_low == "auth_misconfigured":
            return PermissionError(
                f"{base}{path} answered HTTP 503 (auth_misconfigured): "
                f"{detail or 'access key file is misconfigured'}. "
                "Fix server key-file permissions or ensure the key file is non-empty."
            )
        status_low = str(payload.get("status") or "").strip().lower() if isinstance(payload, dict) else ""
        retry = _parse_retry_after(r)
        raw_retry = (r.headers.get("Retry-After") or "").strip()
        # Non-streaming Metal OOM (heylook v2.0.590+) returns HTTP 503 with bare {"detail": "..."}
        # and no Retry-After header or error.code wrapper; treat as retryable memory pressure while
        # keeping explicit non-overload error.code payloads and /health stalled responses non-retryable.
        bare_detail_503 = (
            not code_low
            and not type_low
            and status_low != "stalled"
            and isinstance(payload, dict)
            and payload.get("detail") is not None
            and bool(str(payload.get("detail")).strip())
        )
        if (
            code_low in ("model_overloaded", "overloaded_error")
            or type_low == "overloaded_error"
            or retry is not None
            or bool(raw_retry)
            or bare_detail_503
        ):
            if err_obj.get("message"):
                label = "overloaded_error" if type_low == "overloaded_error" else "model_overloaded"
                msg = f"{label}: {err_obj['message']}"
            elif detail and detail != "model_overloaded":
                label = (
                    "model_overloaded"
                    if (code_low == "model_overloaded" or retry is not None or bool(raw_retry))
                    else "overloaded_error"
                )
                msg = f"{label}: {detail}"
            else:
                msg = "model_overloaded"
            return HeylookOverloadedError(msg, retry_after=retry)
        return RuntimeError(f"heylook HTTP 503 on {path}: {detail or 'service unavailable'}")
    if r.status_code == 403:
        if err_code == "csrf_rejected":
            return PermissionError(
                f"{base}{path} answered HTTP 403 (csrf_rejected): "
                f"state-changing request failed heylook's Origin/Sec-Fetch-Site check ({detail or 'csrf_rejected'})."
            )
        return PermissionError(
            f"{base}{path} answered HTTP 403 (heylook Host check / DNS-rebinding guard): "
            f"{detail or 'Host not allowed'}. "
            "Address the server by IP or 127.0.0.1, or add the hostname to allowed_hosts in heylook.toml."
        )
    if r.status_code == 401:
        if sent_auth is not None:
            had_key = sent_auth
        else:
            req = getattr(r, "request", None)
            had_key = bool(req and (req.headers.get("x-api-key") or req.headers.get("authorization")))
        if had_key:
            return PermissionError(
                f"{base}{path} answered HTTP 401 (auth_required): the configured heylook API key was rejected. "
                "Check HEYLOOK_API_KEY / key file and target URL."
            )
        _k, _src, key_warn = _resolve_heylook_api_key_details()
        warn_suffix = f" ({key_warn}.)" if key_warn else ""
        return PermissionError(
            f"{base}{path} answered HTTP 401 (auth_required): heylook's access gate requires authentication. "
            f"Set HEYLOOK_API_KEY, point HEYLOOK_API_KEY_FILE / H3_HEYLOOK_API_KEY_FILE at a 0640/0600 key file, or create a mode-0600 ~/.heylook/api_key.{warn_suffix}"
        )
    if r.status_code == 429:
        retry = _parse_retry_after(r)
        raw_retry = (r.headers.get("Retry-After") or "").strip()
        if retry is not None:
            retry_note = f" Retry after {int(math.ceil(retry))}s."
        elif raw_retry:
            retry_note = f" Retry-After: {raw_retry}."
        else:
            retry_note = ""
        code_tag = err_code or "rate_limited"
        return HeylookRateLimitError(
            f"{base}{path} answered HTTP 429 ({code_tag}): {detail or 'too many requests'}.{retry_note} "
            "Do not tight-loop retry; check HEYLOOK_API_KEY / key file if authentication failed.",
            retry_after=retry,
        )
    if r.status_code in (400, 422):
        return ValueError(f"heylook HTTP {r.status_code} on {path}: {detail}")
    return RuntimeError(f"heylook HTTP {r.status_code} on {path}: {detail}")


def resolve_heylook_model(requested_model: str = "") -> tuple[str, bool]:
    """Resolve desired `heylook` model ID: explicit caller > `H3_HEYLOOK_MODEL` env > Auto (`""`)."""
    explicit = (requested_model or "").strip()
    if explicit and explicit.lower() != "auto":
        return explicit, False
    h3_env.load()
    env_model = (os.environ.get("H3_HEYLOOK_MODEL") or "").strip()
    if env_model and env_model.lower() != "auto":
        return env_model, True
    return "", False


def resolve_heylook_preset_prefix(explicit: str = "") -> str:
    """Resolve remote preset prefix (`explicit > H3_HEYLOOK_PRESET_PREFIX > ""`)."""
    exp = (explicit or "").strip()
    if exp:
        return exp
    h3_env.load()
    return (os.environ.get("H3_HEYLOOK_PRESET_PREFIX") or "").strip()


def format_preset_target_name(slug: str, prefix: str = "") -> str:
    """Format a canonical preset slug with an optional remote preset prefix (e.g. `h3app_`)."""
    pfx = (prefix or "").strip()
    if not pfx:
        return slug
    core = slug
    for lead in ("h3-", "h3_"):
        if core.startswith(lead):
            core = core[len(lead):]
            break
    if "_" in pfx:
        core = core.replace("-", "_")
    return f"{pfx}{core}"


def discover_heylook_model(
    client: httpx.Client,
    base: str,
    requested_model: str = "",
    *,
    need: set[str] | frozenset[str] = frozenset({"chat"}),
    api_key: str | None = None,
    fallback_models: tuple[str, ...] | set[str] | frozenset[str] = (),
) -> dict:
    """Resolve and capability-gate a `/v1/models` row at runtime (`capabilities`, never `modalities`)."""
    req_hdrs = _req_headers({"Accept": "application/json"}, client=client, api_key=api_key)
    try:
        r = client.get(f"{base}/v1/models", headers=req_hdrs, timeout=10.0)
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"cannot reach heylook at {base}/v1/models ({type(exc).__name__}: {exc}). "
            "Check that heylook is running and base_url points to its host:port."
        ) from exc
    if r.status_code >= 400:
        raise _http_error(r, base, "/v1/models", sent_auth=_did_send_auth(r, req_hdrs, client))
    try:
        payload = r.json()
    except ValueError as exc:
        raise RuntimeError(f"{base}/v1/models returned non-JSON; is {base} a heylook server?") from exc
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise RuntimeError(f"{base}/v1/models returned no 'data' list; is {base} a heylook server?")
    usable = [row for row in rows if isinstance(row, dict) and row.get("id")]
    req_set = set(need)
    fit = [row for row in usable if req_set <= set(row.get("capabilities") or [])]

    wanted, from_env = resolve_heylook_model(requested_model)
    if wanted:
        chosen = next((row for row in usable if row["id"] == wanted), None)
        if chosen is None:
            if from_env or wanted in fallback_models:
                logger.warning(
                    "[h3] heylook model %r is not served by %s/v1/models; falling back to Auto (prefer resident)",
                    wanted,
                    base,
                )
            else:
                fit_ids = [row["id"] for row in fit]
                raise ValueError(
                    f"model {wanted!r} is not served by {base}/v1/models; "
                    f"models serving {sorted(req_set)}: {fit_ids}"
                )
        else:
            caps = set(chosen.get("capabilities") or [])
            missing = sorted(req_set - caps)
            if missing:
                if from_env or wanted in fallback_models:
                    logger.warning(
                        "[h3] heylook model %r lacks required capabilities %s; falling back to Auto (prefer resident)",
                        wanted,
                        missing,
                    )
                else:
                    fit_ids = [row["id"] for row in fit]
                    raise ValueError(
                        f"model {wanted!r} lacks required capabilities {missing} (has {sorted(caps)}); "
                        f"models serving {sorted(req_set)}: {fit_ids}"
                    )
            else:
                return chosen

    if not fit:
        roster = [(row["id"], row.get("capabilities")) for row in usable]
        raise LookupError(f"no model at {base} serves capabilities {sorted(req_set)}; roster: {roster}")

    resident: set[str] = set()
    try:
        mr = client.get(f"{base}/v1/system/metrics", headers=req_hdrs, timeout=5.0)
        if mr.status_code == 200:
            models_map = mr.json().get("models")
            if isinstance(models_map, dict):
                resident = {
                    k
                    for k, v in models_map.items()
                    if not (isinstance(v, Mapping) and v.get("loaded") is False)
                }
    except Exception:
        pass
    return next((row for row in fit if row["id"] in resident), fit[0])


def _compile_preset_body_fields(preset: dict, model_row: dict) -> dict:
    """Compile capability- and depth-filtered request body defaults from a `/v1/presets` dict."""
    label = str(preset.get("name") or preset.get("id") or "preset")
    params = validate_preset_params(preset.get("params"), strict=False, label=label)
    body: dict = {}
    if preset.get("system_prompt"):
        body["system"] = preset["system_prompt"]
    pmode = str(preset.get("prompt_mode") or "").strip().lower()
    if pmode in ("prepend", "append"):
        body["_prompt_mode"] = pmode
    sys_media = preset.get("system_media")
    if isinstance(sys_media, list) and sys_media:
        body["_system_media"] = list(sys_media)
    tags = normalize_preset_tags(preset.get("tags"), strict=False)
    if tags:
        body["_resolved_tags"] = tags

    caps = set(model_row.get("capabilities") or [])
    thinking_meta = (model_row.get("engine") or {}).get("thinking") or {}
    has_switch = "thinking" in caps or bool(thinking_meta.get("switch"))
    switch = params.pop("enable_thinking", None)
    budget = params.pop("thinking_budget_tokens", None)
    thinking_prefix = params.pop("thinking_prefix", None)
    if switch is False:
        if "thinking" in caps:
            body["thinking"] = False
    elif budget is not None and "thinking_budget" in caps:
        budget_int = int(budget)
        if budget_int >= 0:
            body["thinking"] = {"budget_tokens": budget_int}
            if switch is True and has_switch:
                body["thinking"]["type"] = "enabled"
    elif switch is not None and "thinking" in caps:
        body["thinking"] = bool(switch)

    effort = params.pop("reasoning_effort", None)
    depth = ((model_row.get("engine") or {}).get("thinking") or {}).get("depth")
    thinking_disabled = body.get("thinking") is False or (
        isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled"
    )
    off_set = {str(v).lower() for v in (depth.get("off") or [])} if isinstance(depth, Mapping) else set()
    if isinstance(depth, Mapping) and effort is not None:
        eff_str = str(effort).strip()
        if eff_str and eff_str.lower() in off_set:
            if "thinking" in caps:
                body["thinking"] = False
            elif not body.get("thinking"):
                body["reasoning_effort"] = eff_str
        elif not thinking_disabled and eff_str and (
            str(depth.get("unknown") or "").lower() == "verbatim"
            or eff_str in (depth.get("values") or [])
            or eff_str in (depth.get("aliases") or {})
        ):
            body["reasoning_effort"] = eff_str
    if switch is False and "thinking" not in caps and not body.get("reasoning_effort") and isinstance(depth, Mapping):
        off_list = [str(v) for v in (depth.get("off") or [])]
        vals = [str(v) for v in (depth.get("values") or [])]
        off_tok = off_list[0] if off_list else next((v for v in vals if v.lower() == "none"), "")
        if off_tok:
            body["reasoning_effort"] = off_tok

    thinking_disabled = body.get("thinking") is False or (
        isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled"
    )
    eff_effort_lower = str(body.get("reasoning_effort") or "").strip().lower()
    default_depth_off = (
        isinstance(depth, Mapping)
        and not eff_effort_lower
        and bool(str(depth.get("default") or "").strip())
        and str(depth.get("default") or "").strip().lower() in off_set
    )
    if (
        isinstance(thinking_prefix, str)
        and 0 < len(thinking_prefix) <= THINKING_PREFIX_MAX_LENGTH
        and not thinking_disabled
        and not (eff_effort_lower and eff_effort_lower in off_set)
        and not (default_depth_off and switch is not True)
        and (has_switch or isinstance(depth, Mapping) or not caps)
    ):
        _apply_wire_target(body, "thinking.prefix", thinking_prefix)

    loop_guard = params.pop("thinking_loop_guard", None)
    for removed_key in RETIRED_WIRE_KEYS:
        params.pop(removed_key, None)
    specs = active_sampler_field_specs()
    for k, v in params.items():
        if v is None:
            continue
        spec = specs.get(k)
        cap = spec.get("capability") if spec is not None else None
        if cap and caps and cap not in caps:
            continue
        wt = str((spec or {}).get("wire_target") or k)
        _apply_wire_target(body, wt, v)
    if (
        loop_guard in THINKING_LOOP_GUARD_MODES
        and "thinking_loop_guard" in caps
        and switch is not False
        and not thinking_disabled
    ):
        body["thinking_loop_guard"] = loop_guard
    return body


def _match_preset_row(presets: list[dict], wanted: str) -> dict | None:
    cand = (wanted or "").strip()
    if not cand:
        return None
    preset = next((p for p in presets if p.get("id") == cand), None)
    if preset is None:
        preset = next((p for p in presets if p.get("external_key") == cand), None)
    if preset is None:
        preset = next((p for p in presets if p.get("name") == cand), None)
    if preset is None:
        lowered = cand.lower()
        preset = next((p for p in presets if str(p.get("name") or "").lower() == lowered), None)
    return preset


def fetch_heylook_preset(
    client: httpx.Client,
    base: str,
    id_or_key: str,
    *,
    api_key: str | None = None,
) -> dict | None:
    """Fetch a single preset via Track 1 `GET /v1/presets/{id_or_key}` with list-scan fallback."""
    wanted = (id_or_key or "").strip()
    if not wanted:
        return None
    req_hdrs = _req_headers({"Accept": "application/json"}, client=client, api_key=api_key)
    from urllib.parse import quote

    r = client.get(f"{base}/v1/presets/{quote(wanted, safe='/')}", headers=req_hdrs, timeout=10.0)
    if r.status_code == 200:
        data = r.json()
        return data if isinstance(data, dict) else None
    if r.status_code not in (404, 405):
        raise _http_error(r, base, f"/v1/presets/{wanted}", sent_auth=_did_send_auth(r, req_hdrs, client))
    presets = _fetch_presets_index(client, base, api_key=api_key)
    matched = _match_preset_row(presets, wanted)
    if matched is None:
        presets = _fetch_presets_index(client, base, api_key=api_key, use_cache=False)
        matched = _match_preset_row(presets, wanted)
    return matched


def resolve_heylook_presets(
    client: httpx.Client,
    base: str,
    *,
    model: str | None = None,
    presets: Sequence[str],
    system: str | None = None,
    system_override: str | None = None,
    params: Mapping[str, Any] | None = None,
    inline_media: bool | None = None,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    """Call Track 1 `POST /v1/presets/resolve`; return `None` on `404`/`405`."""
    body: dict[str, Any] = {
        "presets": [str(p).strip() for p in presets if str(p or "").strip()],
    }
    clean_model = str(model or "").strip()
    if clean_model:
        body["model"] = clean_model
    if system is not None:
        body["system"] = system
    if system_override is not None:
        body["system_override"] = system_override
    if params:
        body["params"] = {str(k): v for k, v in params.items() if v is not None}
    if inline_media is not None:
        body["inline_media"] = bool(inline_media)
    req_hdrs = _req_headers(
        {"Accept": "application/json", "Content-Type": "application/json"}, client=client, api_key=api_key
    )
    r = client.post(f"{base}/v1/presets/resolve", headers=req_hdrs, json=body, timeout=10.0)
    if r.status_code in (404, 405):
        return None
    if r.status_code >= 400:
        raise _http_error(r, base, "/v1/presets/resolve", sent_auth=_did_send_auth(r, req_hdrs, client))
    data = r.json()
    return data if isinstance(data, dict) else None


def resolve_heylook_preset_stack(
    client: httpx.Client,
    base: str,
    model_row: Mapping[str, Any],
    presets: Sequence[str],
    *,
    system: str | None = None,
    system_override: str | None = None,
    params: Mapping[str, Any] | None = None,
    refuse_first_user_media: bool = False,
    api_key: str | None = None,
) -> dict[str, Any] | None:
    """Resolve presets server-side via `POST /v1/presets/resolve` into `preset_fields` for `/v1/messages`.

    Returns `None` on `404`/`405` (missing preset or pre-Track-1 server). Uses the `inline_media: true`
    default so `messages_payload` carries inline base64 media ready for stateless `/v1/messages`, refuses
    `system_media_placement == "first_user"` when `refuse_first_user_media=True`, and preserves
    server-translated `messages_payload` fields (including `thinking`) without double-translation.
    """
    data = resolve_heylook_presets(
        client,
        base,
        model=str(model_row.get("id") or "").strip() or None,
        presets=presets,
        system=system,
        system_override=system_override,
        params=params,
        api_key=api_key,
    )
    if data is None:
        return None

    placement_raw = str(data.get("system_media_placement") or "").strip().lower()
    placement: str | None = placement_raw or None
    resolved_sys_media = [
        dict(b) for b in (data.get("resolved_system_media") or []) if isinstance(b, Mapping)
    ]
    if placement == "first_user" and resolved_sys_media and refuse_first_user_media:
        raise ValueError(
            "Selected preset carries system_media that would be hoisted to the first user turn "
            "(system_media_placement='first_user') on this model, shifting <Picture N> numbering."
        )

    payload = data.get("messages_payload")
    out: dict[str, Any] = (
        {str(k): v for k, v in payload.items() if k not in ("model", "messages")}
        if isinstance(payload, Mapping)
        else {}
    )
    for removed_key in ("steering", "response_format", "vision_tokens"):
        out.pop(removed_key, None)
    if placement == "first_user" and resolved_sys_media:
        out["_hoist_first_user_media"] = resolved_sys_media
    out["_resolved_system_prompt"] = str(data.get("resolved_system_prompt") or "")
    out["_resolved_tags"] = normalize_preset_tags(data.get("resolved_tags"), strict=False)
    out["_system_media_placement"] = placement
    out["_dropped"] = list(data.get("dropped") or [])
    out["_resolved_presets"] = list(data.get("resolved_presets") or [])
    out["_system_segments"] = [
        dict(s) for s in (data.get("system_segments") or []) if isinstance(s, Mapping)
    ]
    out["_from_server_resolve"] = True
    return out


def resolve_heylook_preset_stack_for_request(
    client: httpx.Client,
    base: str,
    model_row: Mapping[str, Any],
    *,
    preset: str = "",
    canonical_slug: str = "",
    canonical_preset_id: str = "",
    addon_template: str = "",
    local_system_prompt: str = "",
    system_override: str | None = None,
    refuse_first_user_media: bool = False,
    api_key: str | None = None,
    state_path: Path | None = None,
    server_version: str | None = None,
) -> tuple[dict[str, Any], str, str, str, str | None] | None:
    """Resolve base + optional addon via `POST /v1/presets/resolve` when `server_version >= 2.0.458`.

    Returns `(preset_fields, base_preset_name, resolved_system_prompt, sys_source, extend_mode)`
    or `None` to signal legacy fallback. Raises `ValueError` immediately on `first_user` media
    refusal or when a non-addon preset is supplied as `addon_template`.
    """
    ver = server_version if server_version is not None else fetch_heylook_server_version(client, base, api_key=api_key)
    if not heylook_version_at_least(ver, HEYLOOK_MIN_V2458_VERSION):
        return None

    clean_preset = (preset or "").strip()
    clean_slug = (canonical_slug or "").strip()
    clean_pid = (canonical_preset_id or "").strip()
    clean_addon = (addon_template or "").strip()
    if not (clean_preset or clean_slug or clean_pid or clean_addon):
        return None

    candidates: list[str] = []
    if clean_preset:
        candidates.append(clean_preset)
        prefixes: tuple[str | None, ...] = tuple(dict.fromkeys([resolve_heylook_preset_prefix(), "", None]))
        for pfx in prefixes:
            tid = _lookup_tracked_preset_id(base, clean_preset, prefix=pfx, state_path=state_path)
            if tid and tid not in candidates:
                candidates.append(tid)
    elif clean_slug or clean_pid:
        eff_pfx = resolve_heylook_preset_prefix()
        if clean_slug.startswith(("ideogram46-", "shrug-")):
            slug_ns = "shrugtools"
        else:
            slug_ns = "h3"
        ext_key_cand = (
            (f"{slug_ns}:{eff_pfx}{clean_slug}" if eff_pfx else f"{slug_ns}:{clean_slug}")
            if clean_slug
            else ""
        )
        raw_cands = [
            clean_pid,
            ext_key_cand,
            _lookup_tracked_preset_id(base, clean_slug, prefix=eff_pfx, state_path=state_path) if clean_slug else None,
            format_preset_target_name(clean_slug, eff_pfx) if clean_slug else "",
            clean_slug,
        ]
        for cand in raw_cands:
            c_str = str(cand or "").strip()
            if c_str and c_str not in candidates:
                candidates.append(c_str)

    cached_index = _get_cached_presets_index(base, client)
    if cached_index is not None and candidates and not clean_preset:
        matched_ref: str | None = None
        for cand in candidates:
            row = _match_preset_row(cached_index, cand)
            if row is not None:
                matched_ref = str(row.get("id") or row.get("external_key") or cand).strip() or cand
                break
        candidates = [matched_ref] if matched_ref else []

    sys_arg = local_system_prompt if (local_system_prompt or "").strip() else None
    resolved: dict[str, Any] | None = None
    has_base_preset = False

    if candidates:
        for base_ref in candidates:
            stack = [base_ref, clean_addon] if clean_addon else [base_ref]
            try:
                got = resolve_heylook_preset_stack(
                    client,
                    base,
                    model_row,
                    stack,
                    system=sys_arg,
                    system_override=system_override,
                    refuse_first_user_media=refuse_first_user_media,
                    api_key=api_key,
                )
            except ValueError:
                raise
            except (LookupError, RuntimeError, httpx.HTTPError):
                return None
            if got is not None:
                resolved = got
                has_base_preset = True
                break
        if resolved is None and not clean_preset and clean_addon:
            # Canonical base preset is not on the server yet: resolve the add-on alone over local prompt.
            try:
                resolved = resolve_heylook_preset_stack(
                    client,
                    base,
                    model_row,
                    [clean_addon],
                    system=sys_arg,
                    system_override=system_override,
                    refuse_first_user_media=refuse_first_user_media,
                    api_key=api_key,
                )
            except ValueError:
                raise
            except (LookupError, RuntimeError, httpx.HTTPError):
                return None
    elif clean_addon:
        try:
            resolved = resolve_heylook_preset_stack(
                client,
                base,
                model_row,
                [clean_addon],
                system=sys_arg,
                system_override=system_override,
                refuse_first_user_media=refuse_first_user_media,
                api_key=api_key,
            )
        except ValueError:
            raise
        except (LookupError, RuntimeError, httpx.HTTPError):
            return None

    if resolved is None:
        return None

    meta_list = [p for p in (resolved.get("_resolved_presets") or []) if isinstance(p, Mapping)]
    addon_row: Mapping[str, Any] | None = None
    base_row: Mapping[str, Any] | None = None
    if clean_addon and meta_list:
        addon_row = meta_list[-1]
        addon_kind = str(addon_row.get("kind") or "").strip().lower()
        addon_pm = str(addon_row.get("prompt_mode") or "").strip().lower()
        if addon_kind != "addon" and addon_pm not in ("append", "prepend"):
            raise ValueError(
                f"template {clean_addon!r} is not an add-on: an add-on sets prompt_mode='append'|'prepend' or opens with "
                "'@extend:append' or '@extend:prepend', so it adds to a workflow's template instead of replacing it"
            )
        if has_base_preset and len(meta_list) >= 2:
            base_row = meta_list[0]
    elif has_base_preset and meta_list:
        base_row = meta_list[0]

    base_name = str(base_row.get("name") or base_row.get("id") or clean_preset or "") if base_row is not None else ""
    segments = [s for s in (resolved.get("_system_segments") or []) if isinstance(s, Mapping)]
    addon_id = str(addon_row.get("id") or "") if addon_row is not None else ""
    base_id = str(base_row.get("id") or "") if base_row is not None else ""
    base_segs = [
        s
        for s in segments
        if (base_id and str(s.get("preset_id") or "") == base_id)
        or (not base_id and has_base_preset and s.get("preset_id") and str(s.get("preset_id") or "") != addon_id)
    ]

    extend_mode: str | None = None
    if base_row is not None:
        base_pm = str(base_row.get("prompt_mode") or "").strip().lower()
        seg_modes = [str(s.get("mode") or "").strip().lower() for s in base_segs if str(s.get("text") or "").strip()]
        if "replace" in seg_modes:
            base_src = f"preset:{base_name}" if base_name else "preset"
        elif any(m in ("prepend", "append") for m in seg_modes):
            extend_mode = next(m for m in seg_modes if m in ("prepend", "append"))
            base_src = f"local+extend:{base_name}" if base_name else "local+extend"
        elif base_pm in ("prepend", "append") and base_segs:
            extend_mode = base_pm
            base_src = f"local+extend:{base_name}" if base_name else "local+extend"
        elif not segments and str(resolved.get("_resolved_system_prompt") or "").strip() and not (local_system_prompt or "").strip():
            # Compat fallback if a server mock omitted system_segments on a replace preset.
            base_src = f"preset:{base_name}" if base_name else "preset"
        else:
            base_src = "local"
    else:
        base_src = "local"

    sys_source = f"{base_src}+addon:{clean_addon}" if clean_addon else base_src
    resolved_sys = str(resolved.get("_resolved_system_prompt") or "").strip()
    return resolved, base_name, resolved_sys, sys_source, extend_mode


def _lookup_tracked_preset_id(
    base: str,
    slug: str,
    *,
    prefix: str | None = "",
    state_path: Path | None = None,
) -> str | None:
    """Look up a previously synced remote `preset_id` from `PresetSyncStateStore` so renames survive."""
    try:
        try:
            from . import heylook_presets as _hp
        except ImportError:
            import heylook_presets as _hp

        path = state_path if state_path is not None else _hp.DEFAULT_STATE_PATH
        if not Path(path).is_file():
            return None
        store = _hp.PresetSyncStateStore(path)
        return store.get_preset_id(base, slug, prefix=prefix)
    except Exception:
        return None


def expand_heylook_preset(
    client: httpx.Client,
    base: str,
    preset_id: str,
    model_row: dict,
    *,
    api_key: str | None = None,
    state_path: Path | None = None,
) -> dict:
    """Expand a `/v1/presets` entry client-side with capability & depth filtering."""
    wanted = (preset_id or "").strip()

    def _find_in(presets_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        row = _match_preset_row(presets_rows, wanted)
        if row is None:
            prefixes: tuple[str | None, ...] = tuple(dict.fromkeys([resolve_heylook_preset_prefix(), "", None]))
            for pfx in prefixes:
                tracked_id = _lookup_tracked_preset_id(base, wanted, prefix=pfx, state_path=state_path)
                if tracked_id:
                    row = next((p for p in presets_rows if p.get("id") == tracked_id), None)
                    if row is not None:
                        break
        return row

    had_cache = _get_cached_presets_index(base, client) is not None
    presets = _fetch_presets_index(client, base, api_key=api_key)
    avail = [p.get("name") or p.get("id") for p in presets if p.get("name") or p.get("id")]
    if not wanted:
        raise ValueError(
            f"'preset' is blank; choose a preset from {base}/v1/presets: {avail}"
        )
    preset = _find_in(presets)
    if preset is None and had_cache:
        presets = _fetch_presets_index(client, base, api_key=api_key, use_cache=False)
        avail = [p.get("name") or p.get("id") for p in presets if p.get("name") or p.get("id")]
        preset = _find_in(presets)
    if preset is None:
        raise ValueError(f"heylook preset {wanted!r} not found at {base}/v1/presets; available: {avail}")
    return _compile_preset_body_fields(preset, model_row)


def try_inherit_heylook_preset(
    client: httpx.Client,
    base: str,
    canonical_slug: str,
    model_row: dict,
    *,
    prefix: str = "",
    preset_id: str = "",
    api_key: str | None = None,
    state_path: Path | None = None,
) -> tuple[dict | None, str]:
    """Best-effort lookup of a synced canonical preset on `/v1/presets` for downstream inheritance.

    Checks an explicit ``preset_id`` first, then `PresetSyncStateStore` for a tracked `preset_id`
    (so remote renames keep resolving), before falling back to formatted or raw slug lookup.
    Returns `(expanded_preset_fields, resolved_preset_name)` when present on the server,
    or `(None, "")` when the preset has not been synced or `/v1/presets` is unavailable.
    Auth/host errors (`PermissionError`) still propagate cleanly.
    """
    slug = (canonical_slug or "").strip()
    pid = (preset_id or "").strip()
    if not slug and not pid:
        return None, ""
    eff_prefix = resolve_heylook_preset_prefix(prefix)
    target_name = format_preset_target_name(slug, eff_prefix) if slug else ""
    try:
        presets = _fetch_presets_index(client, base, api_key=api_key)
        preset = next((p for p in presets if pid and p.get("id") == pid), None)
        if preset is None and slug:
            slug_ns = "shrugtools" if slug.startswith(("ideogram46-", "shrug-")) else "h3"
            ext_key = f"{slug_ns}:{eff_prefix}{slug}" if eff_prefix else f"{slug_ns}:{slug}"
            preset = _match_preset_row(presets, ext_key)
        if preset is None and slug:
            tracked_id = _lookup_tracked_preset_id(base, slug, prefix=eff_prefix, state_path=state_path)
            if tracked_id:
                preset = next((p for p in presets if p.get("id") == tracked_id), None)
        if preset is None and target_name:
            preset = _match_preset_row(presets, target_name)
        if preset is not None:
            resolved_name = str(preset.get("name") or target_name or slug or pid)
            return _compile_preset_body_fields(preset, model_row), resolved_name
        return None, ""
    except (ValueError, LookupError, RuntimeError, httpx.HTTPError):
        return None, ""


_EXTEND_TOKENS: tuple[tuple[str, str], ...] = (
    ("@extend:prepend", "prepend"),
    ("@extend:append", "append"),
    ("<!-- h3_extend:prepend -->", "prepend"),
    ("<!-- h3_extend:append -->", "append"),
)


def parse_extend_directive(system_prompt: str) -> tuple[str | None, str]:
    """Parse an optional first-line `@extend:prepend|append` overlay directive from a preset prompt.

    Returns `(mode, body)` where `mode` is `'prepend'`, `'append'`, or `None` when the preset
    is a normal standalone full-override `system_prompt`.
    """
    norm = (system_prompt or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.split("\n")
    first_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip():
            first_idx = idx
            break
    if first_idx is None:
        return None, ""
    head = lines[first_idx].strip().lower()
    for token, mode in _EXTEND_TOKENS:
        if head == token or (len(head) > len(token) and head.startswith(token) and head[len(token)].isspace()):
            inline_rest = lines[first_idx].strip()[len(token):].strip()
            tail = "\n".join(lines[first_idx + 1 :]).strip()
            parts = [p for p in (inline_rest, tail) if p]
            return mode, "\n\n".join(parts)
    return None, norm.strip()


def compose_preset_system_prompt(
    local_system_prompt: str,
    preset_system_prompt: str,
    *,
    preset_name: str = "",
    prompt_mode: str = "",
) -> tuple[str, str, str | None]:
    """Compose a tracked local `.md` prompt with a preset under Direction A + `prompt_mode`/`@extend` rules.

    Returns `(effective_system_prompt, sys_source, extend_mode)`.
    """
    local_clean = (local_system_prompt or "").strip()
    explicit_mode = (prompt_mode or "").strip().lower()
    parsed_mode, body = parse_extend_directive(preset_system_prompt)
    mode = explicit_mode if explicit_mode in ("prepend", "append") else parsed_mode
    pname = (preset_name or "").strip()
    if mode == "prepend":
        parts = [p for p in (body, local_clean) if p]
        src = f"local+extend:{pname}" if pname else "local+extend"
        return "\n\n".join(parts), src, mode
    if mode == "append":
        parts = [p for p in (local_clean, body) if p]
        src = f"local+extend:{pname}" if pname else "local+extend"
        return "\n\n".join(parts), src, mode
    if body:
        src = f"preset:{pname}" if pname else "preset"
        return body, src, None
    return local_clean, "local", None


def apply_addon_template(
    client: httpx.Client,
    base_url: str,
    addon: str,
    model_row: dict,
    base_system_prompt: str,
    system_source: str,
    **kwargs: Any,
) -> tuple[str, str]:
    """Lay an add-on template (`prompt_mode` of `append`/`prepend` or leading `@extend:append|prepend`)
    over a base system prompt that is already settled, whichever template or local prompt that came from.

    Returns `(system_prompt, system_source)`; with no `addon` both come back unchanged. A preset
    that is not an add-on is refused rather than allowed to replace the base.
    """
    name = (addon or "").strip()
    if not name:
        return base_system_prompt, system_source
    fields = expand_heylook_preset(client, base_url, name, model_row, **kwargs)
    addon_sys = str(fields.get("system") or "")
    explicit_mode = str(fields.get("_prompt_mode") or "").strip().lower()
    mode = explicit_mode if explicit_mode in ("prepend", "append") else parse_extend_directive(addon_sys)[0]
    if mode is None:
        raise ValueError(
            f"template {name!r} is not an add-on: an add-on sets prompt_mode='append'|'prepend' or opens with "
            "'@extend:append' or '@extend:prepend', so it adds to a workflow's template instead of replacing it"
        )
    composed, _src, _mode = compose_preset_system_prompt(
        base_system_prompt, addon_sys, preset_name=name, prompt_mode=explicit_mode
    )
    return composed, f"{system_source}+addon:{name}"


def build_heylook_request_body(
    *,
    model_row: dict,
    system_prompt: str,
    user_prompt: str,
    prepared_images: list[tuple[str, str]],
    thinking: str = "model default",
    request_seed: int | None = None,
    preset_fields: dict | None = None,
    sampler_mode: str = "heylook / preset default",
    sampler_overrides: dict | None = None,
    reasoning_effort_override: str = "",
    default_reasoning_effort: str = "",
    thinking_budget: int | None = None,
    extra_user_content: list[dict[str, Any]] | None = None,
    extra_messages: list[dict] | None = None,
    image_label_template: str | None = "<Picture {idx}>:",
    image_max_tokens: Sequence[int | None] | None = None,
) -> dict:
    """Assemble a capability-gated `POST /v1/messages` request body.

    `image_max_tokens` caps the vision tokens of each of `prepared_images`, in order; None leaves
    that picture at the model's default. It is not the request's own `max_tokens`.
    """
    if thinking not in THINKING_MODES:
        raise ValueError(f"unknown thinking setting {thinking!r}; expected one of {list(THINKING_MODES)}")
    if sampler_mode not in SAMPLER_MODES:
        raise ValueError(f"unknown sampler_mode {sampler_mode!r}; expected one of {list(SAMPLER_MODES)}")

    caps = set(model_row.get("capabilities") or [])
    engine = model_row.get("engine") or {}
    allowed_fields = _fact_value(engine, "decoding", "request_fields")
    allowed_set = set(allowed_fields) if isinstance(allowed_fields, list) else None

    body: dict = dict(preset_fields or {})
    preset_sys_media = body.pop("_system_media", None)
    hoist_first_user_media = body.pop("_hoist_first_user_media", None)
    for meta_key in (
        "_prompt_mode",
        "_resolved_system_prompt",
        "_resolved_tags",
        "_system_media_placement",
        "_dropped",
        "_resolved_presets",
        "_system_segments",
        "_from_server_resolve",
    ):
        body.pop(meta_key, None)
    existing_sys = body.get("system")
    if isinstance(existing_sys, list):
        if system_prompt:
            media_blocks = [
                dict(b) for b in existing_sys if isinstance(b, Mapping) and b.get("type") != "text"
            ]
            body["system"] = (
                [*media_blocks, {"type": "text", "text": system_prompt}]
                if media_blocks
                else system_prompt
            )
    elif system_prompt:
        body["system"] = system_prompt

    for removed_key in RETIRED_WIRE_KEYS:
        body.pop(removed_key, None)
    specs = active_sampler_field_specs()
    preset_thinking = body.get("thinking")
    if thinking == "on" and (
        preset_thinking is False
        or (isinstance(preset_thinking, Mapping) and str(preset_thinking.get("type") or "").strip().lower() == "disabled")
    ):
        # The request turns thinking on over a preset's off. Settled before the overrides, or
        # `_apply_wire_target` would drop the opener and the cap as thinking-is-off fields.
        body.pop("thinking")
    if sampler_mode == "custom" and sampler_overrides:
        for k, v in sampler_overrides.items():
            if k in RETIRED_WIRE_KEYS or v is None:
                continue
            if k == "thinking_prefix":
                _apply_wire_target(body, "thinking.prefix", v)
                continue
            spec = specs.get(k)
            wt = str((spec or {}).get("wire_target") or k)
            _apply_wire_target(body, wt, v)
    if "thinking_prefix" in body:
        raw_tp = body.pop("thinking_prefix", None)
        if raw_tp is not None:
            _apply_wire_target(body, "thinking.prefix", raw_tp)
    for removed_key in RETIRED_WIRE_KEYS:
        body.pop(removed_key, None)

    for name, spec in specs.items():
        cap = spec.get("capability")
        wt = str(spec.get("wire_target") or name)
        if cap and model_row and cap not in caps and "." not in wt:
            body.pop(wt, None)
    if body.get("layer_contrast") is not None and "layer_contrast" not in caps:
        body.pop("layer_contrast", None)

    thinking_meta = engine.get("thinking") or {}
    depth_raw = thinking_meta.get("depth")
    depth: dict[str, Any] = dict(depth_raw) if isinstance(depth_raw, Mapping) else {}
    depth_values = [str(v) for v in (depth.get("values") or [])]
    depth_aliases = dict(depth.get("aliases") or {}) if isinstance(depth.get("aliases"), Mapping) else {}
    depth_off = [str(v) for v in (depth.get("off") or [])]
    depth_off_lower = {v.lower() for v in depth_off}
    depth_unknown = str(depth.get("unknown") or "").lower()

    if not depth:
        body.pop("reasoning_effort", None)

    eff = "" if thinking == "off" else (reasoning_effort_override or "").strip()
    if eff and eff.lower() in depth_off_lower and thinking == "model default":
        thinking = "off"
        eff = ""

    if eff:
        if not depth:
            body.pop("reasoning_effort", None)
        elif (
            depth_unknown == "verbatim"
            or eff in depth_values
            or eff in depth_aliases
        ):
            body["reasoning_effort"] = eff
        elif depth_values:
            raise ValueError(
                f"model {model_row['id']!r} does not offer reasoning_effort={eff!r}; "
                f"valid depth values: {depth_values}"
            )
    else:
        def_eff = (default_reasoning_effort or "").strip()
        if (
            def_eff
            and depth
            and thinking != "off"
            and "reasoning_effort" not in body
            and (
                depth_unknown == "verbatim"
                or def_eff in depth_values
                or def_eff in depth_aliases
            )
        ):
            body["reasoning_effort"] = def_eff

    has_switch = "thinking" in caps or bool(thinking_meta.get("switch"))
    if thinking in ("on", "off"):
        want_on = thinking == "on"
        if has_switch:
            existing = body.get("thinking")
            if want_on and isinstance(existing, dict) and ("budget_tokens" in existing or "prefix" in existing):
                body["thinking"] = {**existing, "type": "enabled"}
            else:
                body["thinking"] = want_on
            if not want_on:
                # Avoid HTTP 400 on templates where `off_rejects_depth` is true (e.g. Qwen4).
                body.pop("reasoning_effort", None)
        elif not want_on:
            off_token = depth_off[0] if depth_off else next((v for v in depth_values if v.lower() == "none"), "")
            if off_token:
                body["reasoning_effort"] = off_token
            else:
                body.pop("reasoning_effort", None)
            body.pop("thinking", None)
        else:
            body.pop("thinking", None)
            cur_eff = str(body.get("reasoning_effort") or "").strip().lower()
            if cur_eff and cur_eff in (depth_off_lower | {"none", "off"}):
                body.pop("reasoning_effort", None)
    elif body.get("thinking") is False or (
        isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled"
    ):
        body.pop("reasoning_effort", None)

    if thinking_budget is not None and thinking != "off" and "thinking_budget" in caps:
        existing_t = body.get("thinking")
        preset_disabled = existing_t is False or (
            isinstance(existing_t, dict) and existing_t.get("type") == "disabled"
        )
        budget_int = int(thinking_budget)
        if not preset_disabled and budget_int >= 0:
            think_obj: dict[str, Any] = dict(existing_t) if isinstance(existing_t, dict) else {}
            think_obj["budget_tokens"] = budget_int
            if (thinking == "on" or existing_t is True) and has_switch:
                think_obj["type"] = "enabled"
            body["thinking"] = think_obj

    t_val = body.get("thinking")
    eff_effort_lower = str(body.get("reasoning_effort") or "").strip().lower()
    thinking_disabled = (
        thinking == "off"
        or t_val is False
        or (isinstance(t_val, Mapping) and str(t_val.get("type") or "").strip().lower() == "disabled")
        or (bool(eff_effort_lower) and eff_effort_lower in depth_off_lower)
    )
    if "thinking_loop_guard" in body:
        raw_lg = body.get("thinking_loop_guard")
        lg_norm = raw_lg.strip().lower() if isinstance(raw_lg, str) else ""
        if (
            "thinking_loop_guard" not in caps
            or thinking_disabled
            or lg_norm not in THINKING_LOOP_GUARD_MODES
        ):
            body.pop("thinking_loop_guard", None)
        else:
            body["thinking_loop_guard"] = lg_norm

    if request_seed is not None and (allowed_set is None or "seed" in allowed_set):
        body["seed"] = int(request_seed) & 0x7FFFFFFF

    if allowed_set is not None:
        gate_keys = set(ALL_OVERRIDE_SAMPLER_KEYS) | set(specs.keys()) | {"seed"}
        gate_keys.discard("thinking_budget_tokens")
        gate_keys.discard("thinking_loop_guard")
        gate_keys.discard("thinking_prefix")
        for k in list(gate_keys):
            if k in body and k not in allowed_set:
                del body[k]

    vision_meta = engine.get("vision") if isinstance(engine.get("vision"), Mapping) else None
    supports_sys_media = (
        bool(vision_meta.get("supports_system_media"))
        if (vision_meta is not None and "supports_system_media" in vision_meta)
        else ("system_media" in caps)
    )
    if isinstance(preset_sys_media, list) and preset_sys_media:
        if supports_sys_media:
            sys_blocks = [dict(b) for b in preset_sys_media if isinstance(b, Mapping)]
            eff_sys_str = body.get("system")
            if isinstance(eff_sys_str, str) and eff_sys_str.strip():
                sys_blocks.append({"type": "text", "text": eff_sys_str})
            if sys_blocks:
                body["system"] = sys_blocks
        elif not prepared_images and not hoist_first_user_media:
            hoist_first_user_media = [dict(b) for b in preset_sys_media if isinstance(b, Mapping)]

    hoisted_blocks = (
        [dict(b) for b in hoist_first_user_media if isinstance(b, Mapping)]
        if isinstance(hoist_first_user_media, list)
        else []
    )
    content: list[dict[str, Any]] = list(hoisted_blocks)
    if prepared_images:
        for idx, (b64_data, media_type) in enumerate(prepared_images, start=1):
            if image_label_template:
                content.append({"type": "text", "text": image_label_template.format(idx=idx, index=idx)})
            budget = _image_max_tokens_at(image_max_tokens, idx - 1)
            content.append({
                "type": "image",
                **({"max_tokens": budget} if budget is not None else {}),
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": b64_data,
                },
            })
    if extra_user_content:
        content.extend(extra_user_content)
    if content:
        content.append({"type": "text", "text": user_prompt})
        messages: list[dict] = [{"role": "user", "content": content}]
    else:
        messages = [{"role": "user", "content": user_prompt}]

    if extra_messages:
        messages.extend(extra_messages)

    # Guard thinking.prefix against all HTTP 400 conditions (v2.0.564+/v2.0.565+):
    # thinking off, off reasoning_effort, model default off depth, unsupported model,
    # invalid/empty/overlong prefix, or trailing assistant continuation.
    cur_t = body.get("thinking")
    if isinstance(cur_t, Mapping) and "prefix" in cur_t:
        raw_pfx = cur_t.get("prefix")
        is_continuation = bool(messages) and str(messages[-1].get("role") or "").strip().lower() == "assistant"
        eff_off_depth = bool(eff_effort_lower) and eff_effort_lower in depth_off_lower
        def_depth_raw = str(depth.get("default") or "").strip().lower()
        def_depth_off = (not eff_effort_lower) and bool(def_depth_raw) and def_depth_raw in depth_off_lower and thinking != "on"
        lacks_thinking = bool(caps) and not has_switch and not depth
        bad_prefix = (not isinstance(raw_pfx, str)) or len(raw_pfx) == 0 or len(raw_pfx) > THINKING_PREFIX_MAX_LENGTH
        if thinking_disabled or eff_off_depth or def_depth_off or lacks_thinking or is_continuation or bad_prefix:
            trimmed_t = {k: v for k, v in cur_t.items() if k != "prefix"}
            if trimmed_t:
                body["thinking"] = trimmed_t
            else:
                body.pop("thinking", None)

    for removed_key in RETIRED_WIRE_KEYS:
        body.pop(removed_key, None)
    body["model"] = model_row["id"]
    body["messages"] = messages
    body["stream"] = True
    return body


def _iter_sse(lines: Any, interrupt_check: Callable[[], None] | None = None):
    event: str | None = None
    data_lines: list[str] = []

    def _flush() -> tuple[str, dict[str, Any]] | None:
        nonlocal event, data_lines
        if not data_lines:
            event = None
            return None
        ev = event or "message"
        raw = "\n".join(data_lines).strip()
        event = None
        data_lines = []
        if not raw or raw == "[DONE]":
            return None
        try:
            payload = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        return ev, payload

    for raw_line in lines:
        if interrupt_check is not None:
            interrupt_check()
        line = raw_line.rstrip("\r") if isinstance(raw_line, str) else ""
        if not line:
            item = _flush()
            if item is not None:
                yield item
            continue
        if line.startswith(":"):
            continue
        field_name, sep, value = line.partition(":")
        if not sep:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field_name == "event":
            event = value.strip()
        elif field_name == "data":
            data_lines.append(value)

    item = _flush()
    if item is not None:
        yield item


def cancel_heylook_request(
    base: str,
    request_id: str,
    *,
    client: httpx.Client | None = None,
    api_key: str | None = None,
    allow_key: bool | None = None,
) -> bool:
    """`DELETE /v1/requests/{request_id}`. 404 means already finished (`False`)."""
    encoded = urllib.parse.quote(request_id, safe="")
    url = f"{base}/v1/requests/{encoded}"
    eff_allow = _client_allow_key(base, client=client, api_key=api_key, allow_key=allow_key)
    req_hdrs = _req_headers({}, client=client, api_key=api_key, allow_key=eff_allow)
    used_client = client
    if client is not None:
        r = client.delete(url, headers=req_hdrs, timeout=5.0)
    else:
        with make_heylook_client(base, timeout=5.0, api_key=api_key, allow_key=eff_allow) as c:
            used_client = c
            r = c.delete(url, headers=req_hdrs)
    if r.status_code == 404:
        return False
    if r.status_code >= 400:
        raise _http_error(r, base, f"/v1/requests/{encoded}", sent_auth=_did_send_auth(r, req_hdrs, used_client))
    if r.status_code == 204 or not (r.content or b"").strip():
        return True
    try:
        payload = r.json()
    except ValueError:
        return True
    if isinstance(payload, dict) and "cancelled" in payload:
        return int(payload.get("cancelled") or 0) > 0
    return True


def with_heylook_backoff(
    fn: Callable[[], _T],
    *,
    attempts: int = 5,
    interrupt_check: Callable[[], None] | None = None,
    cancel_token: HeylookCancelToken | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> _T:
    """Retry `HeylookOverloadedError` (HTTP 503 or SSE `overloaded_error`) with `Retry-After` or exponential backoff (1s–30s)."""

    def _check_all() -> None:
        if interrupt_check is not None:
            interrupt_check()
        if cancel_token is not None:
            cancel_token.check()

    for i in range(attempts):
        _check_all()
        try:
            return fn()
        except HeylookOverloadedError as exc:
            if i == attempts - 1:
                raise
            wait_s = float(min(max(exc.retry_after or (2 ** i), 1.0), 30.0))
            remaining = wait_s
            while remaining > 0.0:
                _check_all()
                step = min(remaining, 0.25)
                sleep_fn(step)
                remaining -= step
    raise RuntimeError("unreachable")


def stream_heylook_message(
    base: str,
    body: dict,
    *,
    client: httpx.Client | None = None,
    interrupt_check: Callable[[], None] | None = None,
    cancel_token: HeylookCancelToken | None = None,
    api_key: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> HeylookStreamResult:
    """Stream one `POST /v1/messages` request with a fresh `X-Request-ID` and cancel-on-abort."""
    req_id = str(uuid.uuid4())
    payload = {**body, "stream": True}
    out = HeylookStreamResult(model=str(body.get("model") or ""), request_id=req_id)
    finished = False
    server_rejected = False
    upstream_confirmed = False
    tracked_id = req_id

    def _emit(ev_dict: dict[str, Any]) -> None:
        if on_event is None:
            return
        try:
            on_event(ev_dict)
        except Exception:
            pass

    def _check_abort() -> None:
        if interrupt_check is not None:
            interrupt_check()
        if cancel_token is not None:
            cancel_token.check()

    def _run_with(c: httpx.Client) -> None:
        nonlocal finished, server_rejected, upstream_confirmed, tracked_id
        attached_here = False
        eff_allow = _client_allow_key(base, client=c, api_key=api_key)
        headers = _req_headers(
            {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "X-Request-ID": req_id,
            },
            client=c,
            api_key=api_key,
            allow_key=eff_allow,
        )
        _check_abort()
        if cancel_token is not None:
            attached_here = cancel_token.attach_client(c, if_unset=True)
            cancel_token.begin_request(base, req_id, api_key=api_key, allow_key=eff_allow)
        done_ev = threading.Event()
        watcher: threading.Thread | None = None
        if cancel_token is None and interrupt_check is _comfy_interrupt_check:
            def _comfy_watch() -> None:
                nonlocal upstream_confirmed
                try:
                    import comfy.model_management as mm
                except Exception:
                    return
                while not done_ev.wait(0.25):
                    try:
                        if mm.processing_interrupted():
                            try:
                                if cancel_heylook_request(
                                    base,
                                    tracked_id,
                                    client=None,
                                    api_key=api_key,
                                    allow_key=eff_allow,
                                ):
                                    upstream_confirmed = True
                            except Exception:
                                pass
                            _force_close_httpx_client(c)
                            return
                    except Exception:
                        return

            watcher = threading.Thread(
                target=_comfy_watch,
                name="h3-heylook-comfy-cancel-watch",
                daemon=True,
            )
            watcher.start()

        eff_sse_check = _check_abort if (interrupt_check is not None or cancel_token is not None) else None
        try:
            with c.stream("POST", f"{base}/v1/messages", json=payload, headers=headers) as r:
                tracked_id = r.headers.get("X-Request-ID") or req_id
                out.request_id = tracked_id
                if cancel_token is not None:
                    cancel_token.update_request_id(tracked_id)
                if r.status_code >= 400:
                    server_rejected = True
                    r.read()
                    raise _http_error(r, base, "/v1/messages", sent_auth=_did_send_auth(r, headers, c))
                if cancel_token is not None:
                    cancel_token.check()

                for event, data in _iter_sse(r.iter_lines(), interrupt_check=eff_sse_check):
                    if event == "heylook_progress":
                        prefill = data.get("prefill") if isinstance(data.get("prefill"), Mapping) else data
                        phase = str(data.get("phase") or "prefill").strip()
                        try:
                            proc = int((prefill or {}).get("processed") or 0)
                        except (TypeError, ValueError):
                            proc = 0
                        try:
                            tot = int((prefill or {}).get("total") or 0)
                        except (TypeError, ValueError):
                            tot = 0
                        out.prefill_processed = proc
                        out.prefill_total = tot
                        _emit({
                            "event": "heylook_progress",
                            "phase": phase,
                            "processed": proc,
                            "total": tot,
                            "model": out.model,
                            "request_id": tracked_id,
                        })
                    elif event == "message_start":
                        msg = data.get("message") if isinstance(data.get("message"), dict) else {}
                        srv_model = str(msg.get("model") or "").strip()
                        if srv_model:
                            out.model = srv_model
                        start_usage = msg.get("usage")
                        if isinstance(start_usage, dict):
                            out.usage = {**out.usage, **start_usage}
                            if start_usage.get("cache_read_input_tokens") is not None:
                                out.cache_read_input_tokens = max(
                                    out.cache_read_input_tokens,
                                    int(start_usage.get("cache_read_input_tokens") or 0),
                                )
                        _emit({
                            "event": "message_start",
                            "phase": "prefill",
                            "model": out.model,
                            "request_id": tracked_id,
                        })
                    elif event == "content_block_start":
                        cblock = data.get("content_block") if isinstance(data.get("content_block"), dict) else {}
                        btype = str(cblock.get("type") or "")
                        if btype == "thinking":
                            _emit({"event": "content_block_start", "phase": "thinking", "model": out.model, "request_id": tracked_id})
                        elif btype == "text":
                            _emit({"event": "content_block_start", "phase": "writing", "model": out.model, "request_id": tracked_id})
                    elif event == "content_block_delta":
                        delta = data.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "thinking_delta":
                            out.thinking += delta.get("thinking") or delta.get("text") or ""
                        elif dtype == "text_delta":
                            out.text += delta.get("text") or ""
                    elif event == "message_delta":
                        delta = data.get("delta") or {}
                        out.stop_reason = delta.get("stop_reason")
                        out.stop_sequence = delta.get("stop_sequence")
                        delta_usage = data.get("usage")
                        if isinstance(delta_usage, dict):
                            out.usage = {**out.usage, **delta_usage}
                            if delta_usage.get("cache_read_input_tokens") is not None:
                                out.cache_read_input_tokens = max(
                                    out.cache_read_input_tokens,
                                    int(delta_usage.get("cache_read_input_tokens") or 0),
                                )
                    elif event == "message_stop":
                        perf = data.get("performance") or {}
                        out.performance = perf
                        if isinstance(perf, Mapping):
                            perf_cache = perf.get("cache") if isinstance(perf.get("cache"), Mapping) else None
                            raw_vci = (
                                perf_cache.get("vision_cached_images")
                                if (perf_cache is not None and perf_cache.get("vision_cached_images") is not None)
                                else perf.get("vision_cached_images")
                            )
                            if raw_vci is not None:
                                try:
                                    out.vision_cached_images = int(raw_vci or 0)
                                except (TypeError, ValueError):
                                    pass
                            if isinstance(perf.get("decoding"), Mapping):
                                out.decoding = dict(perf["decoding"])
                        _emit({"event": "message_stop", "phase": "", "model": out.model, "request_id": tracked_id})
                        finished = True
                        break
                    elif event == "error":
                        server_rejected = True
                        err = data.get("error") or {}
                        etype = str(err.get("type") or "error").strip()
                        emsg = err.get("message") or str(data)
                        if etype == "invalid_request_error":
                            raise ValueError(f"heylook invalid_request_error: {emsg}")
                        if etype == "overloaded_error":
                            raise HeylookOverloadedError(f"heylook overloaded_error: {emsg}")
                        raise RuntimeError(f"heylook {etype}: {emsg}")
        except BaseException:
            done_ev.set()
            if not finished and not server_rejected:
                if cancel_token is not None:
                    cancel_token.cancel_if_needed()
                elif not upstream_confirmed:
                    try:
                        # Always use a fresh short-timeout client so a broken stream socket cannot drop DELETE.
                        cancel_heylook_request(
                            base,
                            tracked_id,
                            client=None,
                            api_key=api_key,
                            allow_key=eff_allow,
                        )
                    except Exception:
                        pass
            if cancel_token is not None and cancel_token.is_cancelled:
                cancel_token.check()
            elif cancel_token is None and interrupt_check is _comfy_interrupt_check:
                interrupt_check()
            raise
        finally:
            done_ev.set()
            if watcher is not None:
                watcher.join(timeout=1.0)
            if cancel_token is not None:
                if attached_here:
                    cancel_token.detach_client(c)
                cancel_token.end_request()

    if client is not None:
        _run_with(client)
    else:
        with make_heylook_client(base, api_key=api_key) as owned:
            _run_with(owned)

    if not finished:
        raise RuntimeError("heylook stream ended without message_stop")
    return out


def format_heylook_report(
    res: HeylookStreamResult,
    *,
    resolved_mode: str,
    shape: str | None = None,
    system_source: str | None = None,
    concept: str | None = None,
) -> str:
    """Format telemetry defensively (`generation_duration_ms` as throughput denominator)."""
    parts = [f"model={res.model}", f"mode={resolved_mode}"]
    if system_source:
        parts.append(f"sys={system_source}")
    if concept and str(concept).strip().lower() != "none":
        parts.append(f"concept={str(concept).strip()}")
    if shape:
        parts.append(f"shape={shape}")
    if res.stop_reason:
        parts.append(f"stop={res.stop_reason}")
    usage = res.usage if isinstance(res.usage, dict) else {}
    in_tok = usage.get("input_tokens")
    cached_tok = usage.get("cache_read_input_tokens")
    out_tok = usage.get("output_tokens")
    if in_tok is not None:
        parts.append(f"in={in_tok}" + (f"(+{cached_tok} cached)" if cached_tok is not None else ""))
    if out_tok is not None:
        parts.append(f"out={out_tok}")

    raw_perf = getattr(res, "performance", None)
    perf = raw_perf if isinstance(raw_perf, dict) else {}
    gen_tps = perf.get("generation_tps")
    gen_ms = perf.get("generation_duration_ms")
    if gen_tps is None and out_tok is not None and gen_ms is not None and gen_ms > 0:
        gen_tps = float(out_tok) / (float(gen_ms) / 1000.0)
    if gen_tps is not None:
        parts.append(f"tps={float(gen_tps):.1f}")
    if gen_ms is not None:
        parts.append(f"gen_ms={float(gen_ms):.0f}")
    return " ".join(parts)


def system_prompt_sha256(system_prompt: str) -> str:
    """Return canonical LF-normalized SHA-256 hex digest of `system_prompt` (`""` when empty)."""
    norm = (system_prompt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not norm:
        return ""
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _normalize_thinking_provenance(
    thinking: Any = "model default",
    request_body: Mapping[str, Any] | None = None,
) -> str:
    if isinstance(request_body, Mapping) and "thinking" in request_body:
        raw_t = request_body.get("thinking")
        if isinstance(raw_t, bool):
            return "on" if raw_t else "off"
        if isinstance(raw_t, Mapping):
            ttype = str(raw_t.get("type") or "").strip().lower()
            budget = raw_t.get("budget_tokens")
            if ttype == "disabled":
                return "off"
            if budget is not None:
                return f"budget:{int(budget)}"
            if ttype == "enabled":
                return "on"
    if isinstance(thinking, bool):
        return "on" if thinking else "off"
    label = str(thinking if thinking is not None else "").strip()
    return label or "model default"


def _extract_system_text(raw_system: Any) -> tuple[str, int]:
    """Return `(plain_text, media_block_count)` from a `system` str or list of Anthropic content blocks."""
    if isinstance(raw_system, str):
        return raw_system, 0
    if isinstance(raw_system, list):
        texts: list[str] = []
        media_count = 0
        for item in raw_system:
            if not isinstance(item, Mapping):
                continue
            itype = str(item.get("type") or "").strip().lower()
            if itype == "text" and item.get("text"):
                texts.append(str(item["text"]))
            elif itype in ("image", "video"):
                media_count += 1
        return "\n\n".join(texts), media_count
    return "", 0


def settings_set_fields(
    sampler_overrides: Mapping[str, Any] | None,
    *,
    thinking: Any = "model default",
    reasoning_effort: str = "",
    thinking_budget: int | None = None,
) -> dict[str, bool]:
    """Name the request-body fields that Settings (or the request) set, for `sent_from` in provenance.

    Sampler fields come from the overrides; `thinking` when thinking was forced on or off or a
    budget was given; `reasoning_effort` when one was given.
    """
    out = {str(k): True for k, v in (sampler_overrides or {}).items() if v is not None}
    if str(thinking or "").strip() in ("on", "off") or thinking_budget is not None:
        out["thinking"] = True
    if str(reasoning_effort or "").strip():
        out["reasoning_effort"] = True
    return out


_IMAGE_LABEL_BLOCK_RE = re.compile(r"^(?:<Picture\s+\d+>|Picture\s+\d+|Image\s+\d+):?$", re.I)


def _decode_b64_image_size(b64_data: str) -> tuple[int, int]:
    if not b64_data:
        return 0, 0
    try:
        raw = base64.b64decode(b64_data)
        with Image.open(_pyio.BytesIO(raw)) as im:
            return int(im.width), int(im.height)
    except Exception:
        return 0, 0


def _extract_sent_images(
    blocks: list[Any],
    *,
    image_meta: Sequence[Mapping[str, Any]] | None = None,
    image_kinds: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Derive structural `sent_images` provenance directly from `messages[0].content` wire blocks."""
    out: list[dict[str, Any]] = []
    img_idx = 0
    for b_idx, blk in enumerate(blocks):
        if not isinstance(blk, Mapping) or blk.get("type") != "image":
            continue
        label = "unlabeled"
        if b_idx > 0 and isinstance(blocks[b_idx - 1], Mapping) and blocks[b_idx - 1].get("type") == "text":
            prev_txt = str(blocks[b_idx - 1].get("text") or "").strip()
            if prev_txt and (_IMAGE_LABEL_BLOCK_RE.fullmatch(prev_txt) or (len(prev_txt) <= 32 and prev_txt.endswith(":"))):
                label = prev_txt
        src = blk.get("source") if isinstance(blk.get("source"), Mapping) else {}
        media_type = str(src.get("media_type") or "").strip()
        meta = image_meta[img_idx] if (image_meta is not None and img_idx < len(image_meta) and isinstance(image_meta[img_idx], Mapping)) else {}
        if not media_type:
            media_type = str(meta.get("media_type") or "image/jpeg").strip() or "image/jpeg"
        w = int(meta.get("width") or 0)
        h = int(meta.get("height") or 0)
        if w <= 0 or h <= 0:
            w, h = _decode_b64_image_size(str(src.get("data") or ""))
        planned = bool(meta.get("planned", False))
        raw_kind = (
            str(image_kinds[img_idx]).strip()
            if (image_kinds is not None and img_idx < len(image_kinds) and image_kinds[img_idx])
            else str(meta.get("kind") or "rgb").strip()
        )
        kind = raw_kind if raw_kind in ("rgb", "depth") else "rgb"
        entry = {
            "slot": img_idx + 1,
            "label": label,
            "kind": kind,
            "width": max(0, w),
            "height": max(0, h),
            "media_type": media_type,
            "planned": planned,
        }
        if blk.get("max_tokens") is not None:
            entry["max_tokens"] = int(blk["max_tokens"])
        out.append(entry)
        img_idx += 1
    return out


def _normalize_sent_briefs(sent_briefs: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(sent_briefs, Mapping):
        return {}
    out: dict[str, Any] = {}
    s3d = sent_briefs.get("spatial_3d_slot")
    if isinstance(s3d, int) and not isinstance(s3d, bool) and s3d >= 1:
        out["spatial_3d_slot"] = int(s3d)
    if sent_briefs.get("camera_trajectory") is True:
        out["camera_trajectory"] = True
    raw_lo = sent_briefs.get("layout_only_slots")
    if isinstance(raw_lo, (list, tuple)):
        slots = sorted({int(x) for x in raw_lo if isinstance(x, int) and not isinstance(x, bool) and x >= 1})
        if slots:
            out["layout_only_slots"] = slots
    return out


def _extract_chat_template_info(model_row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract active chat-template metadata from `/v1/models` `engine.template` without leaking host paths."""
    if not isinstance(model_row, Mapping):
        return None
    engine = model_row.get("engine") if isinstance(model_row.get("engine"), Mapping) else {}
    think_meta = engine.get("thinking") if isinstance(engine.get("thinking"), Mapping) else {}
    origin = _fact_value(engine, "template", "origin")
    path = _fact_value(engine, "template", "path") or think_meta.get("template")
    sha = _fact_value(engine, "template", "running_sha256") or _fact_value(engine, "template", "sha256")
    prefix_stable = _fact_value(engine, "template", "prefix_stable")
    out: dict[str, Any] = {}
    if isinstance(origin, str) and origin.strip():
        out["origin"] = origin.strip()
    if isinstance(path, str) and path.strip():
        clean_path = path.strip()
        if os.path.isabs(clean_path) or clean_path.startswith("/") or ("\\" in clean_path):
            clean_path = Path(clean_path.replace("\\", "/")).name
        if clean_path:
            out["path"] = clean_path
    if isinstance(sha, str) and sha.strip():
        out["sha256"] = sha.strip()
    if isinstance(prefix_stable, bool):
        out["prefix_stable"] = prefix_stable
    return out or None


def build_heylook_provenance(
    *,
    requested_model: str = "",
    resolved_model: str = "",
    res: HeylookStreamResult | None = None,
    model_row: Mapping[str, Any] | None = None,
    preset: str = "",
    system_source: str = "local",
    system_prompt: str = "",
    request_body: Mapping[str, Any] | None = None,
    thinking: Any = "model default",
    reasoning_effort: str = "",
    temperature: float | None = None,
    seed: int | None = None,
    repair_used: bool = False,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    extra_usage: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...] = (),
    created_utc: str | None = None,
    template_fields: Mapping[str, Any] | None = None,
    settings_fields: Mapping[str, Any] | None = None,
    repair_reason: str = "",
    thinking_text: str | None = None,
    image_meta: Sequence[Mapping[str, Any]] | None = None,
    image_kinds: Sequence[str] | None = None,
    sent_briefs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical `HeylookProvenance` dict for A/B model and prompt reproducibility.

    Every value is what the request body carried or what heylook returned, never what was only
    asked for: `temperature`, `reasoning_effort` and `thinking` are read from the body, and a field
    the body left out is recorded as not sent (heylook's model default then applies). `temperature`
    and `seed` passed in by a caller that sent them some other way still win.

    The record also carries, each left out when empty:
    - `sent`: every sampler, thinking and seed field in the body; `sent_from` names who set each
      (`settings` when in `settings_fields`, `template` when in `template_fields`, else `app`).
    - `model_defaults`: the model's advertised sampler defaults, for the fields not sent.
    - `system_prompt` and `user_prompt`: the text of the system prompt and the first user turn as
      sent; `images_sent`: how many images went with it.
    - `stop_reason`, `thought_chars` (thinking text returned; `thinking_text` overrides when the
      caller joined several attempts), `timing` (heylook's durations and rates), `repair_reason`.
    """
    eff_resolved = str(
        (res.model if res is not None and res.model else "")
        or resolved_model
        or ((model_row or {}).get("id") if isinstance(model_row, Mapping) else "")
        or ""
    ).strip()
    eff_req = str(requested_model or "").strip()
    body_sys_text, sys_media_count = _extract_system_text(
        (request_body or {}).get("system") if isinstance(request_body, Mapping) else None
    )
    eff_sys = str(system_prompt or body_sys_text or "")
    body_map: Mapping[str, Any] = request_body if isinstance(request_body, Mapping) else {}
    # Only what was sent: an effort or temperature that was asked for and dropped is not recorded.
    del reasoning_effort
    eff_effort = str(body_map.get("reasoning_effort") or "").strip()

    eff_temp: float | None = None
    if temperature is not None:
        eff_temp = float(temperature)
    elif body_map.get("temperature") is not None:
        eff_temp = float(body_map["temperature"])

    eff_seed: int | None = None
    if seed is not None:
        eff_seed = int(seed)
    elif isinstance(request_body, Mapping) and request_body.get("seed") is not None:
        eff_seed = int(request_body["seed"])

    usage_rows: list[Mapping[str, Any]] = []
    if res is not None and isinstance(res.usage, Mapping):
        usage_rows.append(res.usage)
    for extra in extra_usage:
        if isinstance(extra, Mapping):
            usage_rows.append(extra)

    cached_tok = max(
        0,
        sum(int(u.get("cache_read_input_tokens") or 0) for u in usage_rows),
    )
    in_tok = (
        max(0, int(input_tokens))
        if input_tokens is not None
        else max(
            0,
            sum(
                int(u.get("input_tokens") or 0) + int(u.get("cache_read_input_tokens") or 0)
                for u in usage_rows
            ),
        )
    )
    out_tok = (
        max(0, int(output_tokens))
        if output_tokens is not None
        else max(0, sum(int(u.get("output_tokens") or 0) for u in usage_rows))
    )
    ts = (
        str(created_utc).strip()
        if created_utc
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    prov: dict[str, Any] = {
        "author_kind": "heylook",
        "requested_model": eff_req,
        "resolved_model": eff_resolved,
        "preset": str(preset or "").strip(),
        "system_source": str(system_source or "local").strip(),
        "system_prompt_sha256": system_prompt_sha256(eff_sys),
        "thinking": _normalize_thinking_provenance(
            thinking if "thinking" in body_map or not body_map else "model default", request_body
        ),
        "reasoning_effort": eff_effort,
        "temperature": eff_temp,
        "seed": eff_seed,
        "repair_used": bool(repair_used),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "created_utc": ts,
    }
    if cached_tok > 0:
        prov["cache_read_input_tokens"] = cached_tok
    if sys_media_count > 0:
        prov["system_media_count"] = sys_media_count
    chat_tmpl = _extract_chat_template_info(model_row)
    if chat_tmpl:
        prov["chat_template"] = chat_tmpl
    raw_decoding = getattr(res, "decoding", None)
    if not (isinstance(raw_decoding, Mapping) and raw_decoding):
        raw_perf_dec = getattr(res, "performance", None)
        if isinstance(raw_perf_dec, Mapping):
            raw_decoding = raw_perf_dec.get("decoding")
    decoding_info = raw_decoding if isinstance(raw_decoding, Mapping) and raw_decoding else None
    if decoding_info:
        prov["decoding"] = dict(decoding_info)

    sent_keys = list(
        dict.fromkeys(
            [
                *ALL_OVERRIDE_SAMPLER_KEYS,
                *(
                    str(spec.get("wire_target") or name)
                    for name, spec in active_sampler_field_specs().items()
                    if "." not in str(spec.get("wire_target") or name)
                ),
                "thinking",
                "reasoning_effort",
                "thinking_loop_guard",
                "preserve_thinking",
                "seed",
            ]
        )
    )
    sent = {k: body_map[k] for k in sent_keys if k in body_map and k not in RETIRED_WIRE_KEYS}
    if sent:
        prov["sent"] = sent
        tmpl = template_fields or {}
        sett = settings_fields or {}
        prov["sent_from"] = {
            k: ("settings" if k in sett else "template" if k in tmpl else "app") for k in sent
        }
    raw_defaults = (model_row or {}).get("sampler_defaults") if isinstance(model_row, Mapping) else None
    if isinstance(raw_defaults, Mapping):
        defaults = {str(k): v for k, v in raw_defaults.items() if v is not None and k not in sent}
        if defaults:
            prov["model_defaults"] = defaults
    if eff_sys:
        prov["system_prompt"] = eff_sys
    first_user = next(
        (m for m in (body_map.get("messages") or []) if isinstance(m, Mapping) and m.get("role") == "user"),
        None,
    )
    if first_user is not None:
        content = first_user.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]
        user_text = "\n".join(
            str(b.get("text") or "") for b in blocks if isinstance(b, Mapping) and b.get("type") == "text"
        ).strip()
        n_images = sum(1 for b in blocks if isinstance(b, Mapping) and b.get("type") == "image")
        if user_text:
            prov["user_prompt"] = user_text
        if n_images:
            prov["images_sent"] = n_images
            sent_imgs = _extract_sent_images(blocks, image_meta=image_meta, image_kinds=image_kinds)
            if sent_imgs:
                prov["sent_images"] = sent_imgs
    clean_briefs = _normalize_sent_briefs(sent_briefs)
    if clean_briefs:
        prov["sent_briefs"] = clean_briefs
    if res is not None:
        # Read defensively: callers pass stream results and stand-ins with fewer attributes.
        stop = getattr(res, "stop_reason", None)
        if stop:
            prov["stop_reason"] = str(stop)
        thought = (
            thinking_text
            if thinking_text is not None
            else (getattr(res, "thinking", "") or _extract_inline_thinking(str(getattr(res, "text", "") or "")))
        )
        prov["thought_chars"] = len(thought or "")
        raw_perf = getattr(res, "performance", None)
        perf = raw_perf if isinstance(raw_perf, Mapping) else {}
        timing = {
            k: perf[k]
            for k in (
                "request_duration_ms",
                "thinking_duration_ms",
                "content_duration_ms",
                "generation_duration_ms",
                "queue_wait_ms",
                "prompt_tps",
                "generation_tps",
            )
            if isinstance(perf.get(k), (int, float))
        }
        if timing:
            prov["timing"] = timing
        raw_sampling = perf.get("sampling")
        if isinstance(raw_sampling, Mapping):
            s_vals = raw_sampling.get("values")
            s_srcs = raw_sampling.get("sources")
            raw_dropped = raw_sampling.get("dropped")
            norm_dropped: list[dict[str, str]] = []
            if isinstance(raw_dropped, list):
                for item in raw_dropped:
                    if not isinstance(item, Mapping):
                        continue
                    d_key = str(item.get("key") or "").strip()
                    if not d_key:
                        continue
                    norm_dropped.append(
                        {
                            "key": d_key,
                            "source": str(item.get("source") or "").strip(),
                            "reason": str(item.get("reason") or "").strip(),
                        }
                    )
            if isinstance(s_vals, Mapping) or isinstance(s_srcs, Mapping) or norm_dropped:
                sampling_rec: dict[str, Any] = {
                    "values": dict(s_vals) if isinstance(s_vals, Mapping) else {},
                    "sources": (
                        {str(k): str(v) for k, v in s_srcs.items() if v is not None}
                        if isinstance(s_srcs, Mapping)
                        else {}
                    ),
                }
                if norm_dropped:
                    sampling_rec["dropped"] = norm_dropped
                prov["sampling"] = sampling_rec
        raw_cache = perf.get("cache")
        if isinstance(raw_cache, Mapping) and raw_cache:
            prov["cache"] = dict(raw_cache)
    if repair_used and repair_reason:
        prov["repair_reason"] = clip_reply_note(repair_reason, 300)
    return prov


def format_heylook_provenance_toml(provenance: Mapping[str, Any]) -> str:
    """Serialize a `HeylookProvenance` mapping as a valid `[provenance]` TOML table (omitting `None`)."""
    lines = ["[provenance]"]
    for key in HEYLOOK_PROVENANCE_KEYS:
        if key not in provenance:
            continue
        val = provenance[key]
        if val is None:
            continue
        if isinstance(val, bool):
            lines.append(f"{key} = {'true' if val else 'false'}")
        elif isinstance(val, int):
            lines.append(f"{key} = {val}")
        elif isinstance(val, float):
            lines.append(f"{key} = {repr(val)}")
        else:
            lines.append(f"{key} = {json.dumps(str(val), ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def _normalize_catalog_model(r: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one `/v1/models` row into rich client/UI metadata (preserving `request_fields: list | None`)."""
    caps = [str(c) for c in (r.get("capabilities") or [])]
    engine = r.get("engine") if isinstance(r.get("engine"), Mapping) else {}
    t_meta = engine.get("thinking") if isinstance(engine.get("thinking"), Mapping) else {}
    depth_raw = t_meta.get("depth") if isinstance(t_meta.get("depth"), Mapping) else {}
    dec_meta = engine.get("decoding") if isinstance(engine.get("decoding"), Mapping) else {}
    rf_meta = dec_meta.get("request_fields")
    rf_val = rf_meta.get("value") if isinstance(rf_meta, Mapping) else None
    req_fields: list[str] | None = (
        [str(x) for x in rf_val] if isinstance(rf_val, list) else None
    )
    depth_values = [str(v) for v in (depth_raw.get("values") or [])]
    thinking_depth = {
        "values": depth_values,
        "default": str(depth_raw.get("default") or ""),
        "variable": str(depth_raw.get("variable") or ""),
        "aliases": (
            {str(k): str(v) for k, v in depth_raw.get("aliases", {}).items()}
            if isinstance(depth_raw.get("aliases"), Mapping)
            else {}
        ),
        "off": [str(v) for v in (depth_raw.get("off") or [])],
        "unknown": str(depth_raw.get("unknown") or ""),
        "changes_prefix": bool(depth_raw.get("changes_prefix", False)),
        "off_rejects_depth": bool(t_meta.get("off_rejects_depth") or depth_raw.get("off_rejects_depth")),
    }
    raw_vision = engine.get("vision")
    vision_meta = dict(raw_vision) if isinstance(raw_vision, Mapping) else None
    raw_emb = engine.get("embedding")
    emb_meta = dict(raw_emb) if isinstance(raw_emb, Mapping) else None
    return {
        "id": str(r["id"]),
        "provider": str(r.get("provider") or ""),
        "capabilities": caps,
        "thinking_default": r.get("thinking_default"),
        "thinking_switch": bool("thinking" in caps or t_meta.get("switch")),
        "thinking_depth": thinking_depth,
        "depth_values": depth_values,
        "sampler_defaults": dict(r.get("sampler_defaults") or {}),
        "sampler_sources": (
            {str(k): str(v) for k, v in r.get("sampler_sources", {}).items()}
            if isinstance(r.get("sampler_sources"), Mapping)
            else {}
        ),
        "request_fields": req_fields,
        "vision": vision_meta,
        "embedding": emb_meta,
    }


def probe_heylook_catalog(
    base_url: str = "",
    *,
    fallback_env: bool = False,
    api_key: str | None = None,
    timeout: float = 3.0,
    trust_base_url: bool = False,
) -> dict[str, Any]:
    """Canonical probe of `heylook` `/v1/models`, `/v1/system/metrics`, `/v1/presets`, and `/v1/capabilities`.

    Origin-pins credentials: when `base_url` is supplied explicitly and points outside
    the server-configured `H3_HEYLOOK_URL` origin and non-loopback hosts, configured
    `HEYLOOK_API_KEY` is omitted unless `trust_base_url=True` (server-configured host).
    """
    raw_url = (base_url or "").strip()
    allow_key = True
    configured_base: str | None = None
    try:
        configured_base = resolve_heylook_base_url("")
    except ValueError:
        configured_base = None
    if not trust_base_url and raw_url and not (api_key and api_key.strip()):
        try:
            allow_key = is_trusted_heylook_url(raw_url, configured_base)
        except ValueError:
            allow_key = False

    key, key_source = resolve_heylook_api_key(api_key) if allow_key else (None, "none")
    info: dict[str, Any] = {
        "base_url": "",
        "reachable": False,
        "error": None,
        "server_version": None,
        "auth_configured": bool(key),
        "auth_source": str(key_source or "none"),
        "resident_models": [],
        "models": [],
        "embed_models": [],
        "presets": [],
        "preset_schema": None,
        "raw_models": [],
    }
    if not raw_url and not fallback_env:
        return info

    try:
        base = normalize_heylook_base_url(raw_url) if raw_url else resolve_heylook_base_url("")
        info["base_url"] = base if raw_url else ""
        hdrs = _req_headers({"Accept": "application/json"}, api_key=api_key, allow_key=allow_key)
        with make_heylook_client(
            base,
            timeout=httpx.Timeout(timeout, connect=min(2.0, timeout)),
            api_key=api_key,
            allow_key=allow_key,
        ) as client:
            mr = client.get(f"{base}/v1/models", headers=hdrs)
            if mr.status_code >= 400:
                raise _http_error(mr, base, "/v1/models", sent_auth=bool(key))
            rows = [r for r in (mr.json().get("data") or []) if isinstance(r, dict) and r.get("id")]
            info["raw_models"] = rows
            norms = [_normalize_catalog_model(r) for r in rows]
            for norm in norms:
                caps = set(norm["capabilities"])
                if "chat" in caps:
                    info["models"].append(norm)
                if "embedding" in caps or "embeddings" in caps or "embed" in caps:
                    info["embed_models"].append(norm)
            try:
                sr = client.get(f"{base}/v1/system/metrics", headers=hdrs)
                if sr.status_code == 200:
                    mmap = sr.json().get("models")
                    if isinstance(mmap, dict):
                        info["resident_models"] = [
                            k
                            for k, v in mmap.items()
                            if not (isinstance(v, Mapping) and v.get("loaded") is False)
                        ]
            except Exception:
                pass
            try:
                cr = client.get(f"{base}/v1/capabilities", headers=hdrs)
                if cr.status_code == 200:
                    cdata = cr.json()
                    if isinstance(cdata, dict) and cdata.get("server_version"):
                        info["server_version"] = str(cdata["server_version"])
                        _set_cached_server_version(base, info["server_version"], client)
                    else:
                        _set_cached_server_version(base, None, client)
                elif cr.status_code in (404, 405):
                    _set_cached_server_version(base, None, client)
            except Exception:
                pass
            for r, norm in zip(rows, norms):
                norm["image_detail"] = image_detail_budgets(r, info["server_version"])
            if heylook_version_at_least(info.get("server_version"), HEYLOOK_MIN_V2458_VERSION):
                try:
                    info["preset_schema"] = fetch_heylook_preset_schema(
                        client, base, api_key=api_key, allow_key=allow_key
                    )
                except Exception:
                    pass
            try:
                pr = client.get(f"{base}/v1/presets", headers=hdrs)
                if pr.status_code == 200:
                    raw_presets = [p for p in (pr.json().get("presets") or []) if isinstance(p, dict)]
                    _set_cached_presets_index(base, raw_presets, client)
                    presets_list: list[dict[str, Any]] = []
                    for p in raw_presets:
                        if not (p.get("name") or p.get("id")):
                            continue
                        sys_txt = str(p.get("system_prompt") or "")
                        sys_media = p.get("system_media") if isinstance(p.get("system_media"), list) else []
                        presets_list.append(
                            {
                                "id": p.get("id") or "",
                                "name": p.get("name") or p.get("id") or "",
                                "external_key": p.get("external_key"),
                                "prompt_mode": p.get("prompt_mode") or "replace",
                                "kind": (
                                    str(p["kind"]).strip().lower()
                                    if isinstance(p.get("kind"), str) and p["kind"].strip()
                                    else None
                                ),
                                "tags": normalize_preset_tags(p.get("tags"), strict=False),
                                "channels": (
                                    [str(c).strip() for c in (p.get("channels") or []) if isinstance(c, str) and c.strip()]
                                    if isinstance(p.get("channels"), list)
                                    else []
                                ),
                                "namespace": (
                                    str(p["namespace"]).strip()
                                    if isinstance(p.get("namespace"), str) and p["namespace"].strip()
                                    else None
                                ),
                                "prompt_sha256": p.get("prompt_sha256"),
                                "seeded_sha256": p.get("seeded_sha256"),
                                "has_system_prompt": bool(sys_txt.strip()),
                                "system_prompt": sys_txt,
                                "system_media_count": len(sys_media),
                                "params": dict(p.get("params") or {}),
                            }
                        )
                    info["presets"] = presets_list
            except Exception:
                pass
            info["reachable"] = True
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def probe_heylook_server_info(
    base_url: str = "",
    *,
    fallback_env: bool = False,
    api_key: str | None = None,
) -> dict:
    """Probe live `heylook` `/v1/models`, `/v1/system/metrics`, and `/v1/presets` for UI autofill.

    When `fallback_env=True` and `base_url` is blank, resolves via `resolve_heylook_base_url("")`
    server-side while returning `"base_url": ""` so host-specific LAN IPs stay out of client state.
    """
    cat = probe_heylook_catalog(base_url, fallback_env=fallback_env, api_key=api_key)
    return {
        "base_url": cat["base_url"],
        "reachable": cat["reachable"],
        "error": cat["error"],
        "server_version": cat.get("server_version"),
        "auth_configured": cat["auth_configured"],
        "auth_source": cat["auth_source"],
        "resident_models": cat["resident_models"],
        "models": cat["models"],
        "presets": cat["presets"],
        "preset_schema": cat.get("preset_schema"),
    }


def _post_cancellable(
    client: httpx.Client,
    url: str,
    headers: Mapping[str, str],
    body: Any,
    *,
    base: str,
    req_id: str,
    cancel_token: HeylookCancelToken | None,
    api_key: str | None,
    allow_key: bool | None,
) -> httpx.Response:
    """One non-streaming `POST`, registered on `cancel_token` (if any) for socket close + upstream DELETE."""
    if cancel_token is None:
        return client.post(url, headers=dict(headers), json=body)
    cancel_token.check()
    cancel_token.attach_client(client)
    try:
        cancel_token.begin_request(base, req_id, api_key=api_key, allow_key=allow_key)
        return client.post(url, headers=dict(headers), json=body)
    except BaseException:
        # `cancel()` closes the socket mid-request; surface that as the cancel error, not a transport error.
        cancel_token.check()
        raise
    finally:
        cancel_token.detach_client(client)
        cancel_token.end_request()


def load_heylook_model(
    base_url: str,
    model_id: str,
    *,
    warm: bool = True,
    warm_vision: bool = False,
    api_key: str | None = None,
    allow_key: bool | None = None,
    timeout: Any = None,
    cancel_token: HeylookCancelToken | None = None,
) -> dict[str, Any]:
    """Call `POST /v1/models/{id}/load?warm=...&warm_vision=...` to load and optionally warm a model.

    `cancel_token` (optional) lets a caller abort: `cancel()` closes the socket and sends
    `DELETE /v1/requests/{X-Request-ID}` upstream.
    """
    mid = str(model_id or "").strip()
    if not mid:
        raise ValueError("model_id is required to load a Heylook model")
    base = normalize_heylook_base_url(base_url)
    eff_allow = _resolve_allow_key(base, api_key=api_key) if allow_key is None else bool(allow_key)
    eff_timeout = HEYLOOK_EXPLICIT_LOAD_TIMEOUT if timeout is None else timeout
    encoded = urllib.parse.quote(mid, safe="")
    qs = urllib.parse.urlencode(
        {
            "warm": "true" if warm else "false",
            "warm_vision": "true" if warm_vision else "false",
        }
    )
    url = f"{base}/v1/models/{encoded}/load?{qs}"
    req_id = str(uuid.uuid4())
    hdrs = _req_headers({"Accept": "application/json", "X-Request-ID": req_id}, api_key=api_key, allow_key=eff_allow)
    with make_heylook_client(base, timeout=eff_timeout, api_key=api_key, allow_key=eff_allow) as client:
        r = _post_cancellable(
            client, url, hdrs, {}, base=base, req_id=req_id,
            cancel_token=cancel_token, api_key=api_key, allow_key=eff_allow,
        )
    if r.status_code >= 400:
        raise _http_error(r, base, f"/v1/models/{encoded}/load", sent_auth=_did_send_auth(r, hdrs, client))
    try:
        return dict(r.json() or {})
    except ValueError:
        return {"ok": True, "model": mid}


def warm_heylook_cache(
    base_url: str,
    body: Mapping[str, Any],
    *,
    api_key: str | None = None,
    allow_key: bool | None = None,
    timeout: float = 60.0,
    cancel_token: HeylookCancelToken | None = None,
) -> dict[str, Any]:
    """Call `POST /v1/cache/warm` to prefill system/image/conversation prefixes into APC.

    `cancel_token` (optional) lets a caller abort: `cancel()` closes the socket and sends
    `DELETE /v1/requests/{X-Request-ID}` upstream.
    """
    base = normalize_heylook_base_url(base_url)
    eff_allow = _resolve_allow_key(base, api_key=api_key) if allow_key is None else bool(allow_key)
    req_id = str(uuid.uuid4())
    hdrs = _req_headers(
        {"Content-Type": "application/json", "Accept": "application/json", "X-Request-ID": req_id},
        api_key=api_key,
        allow_key=eff_allow,
    )
    with make_heylook_client(base, timeout=timeout, api_key=api_key, allow_key=eff_allow) as client:
        r = _post_cancellable(
            client, f"{base}/v1/cache/warm", hdrs, dict(body), base=base, req_id=req_id,
            cancel_token=cancel_token, api_key=api_key, allow_key=eff_allow,
        )
    if r.status_code >= 400:
        raise _http_error(r, base, "/v1/cache/warm", sent_auth=_did_send_auth(r, hdrs, client))
    try:
        return dict(r.json() or {})
    except ValueError:
        return {"ok": True}


def clear_heylook_cache(
    base_url: str,
    *,
    model_id: str | None = None,
    api_key: str | None = None,
    admin_token: str | None = None,
    allow_key: bool | None = None,
    timeout: float = 15.0,
    attempts: int = 5,
    interrupt_check: Callable[[], None] | None = None,
    cancel_token: HeylookCancelToken | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Call `POST /v1/cache/clear` with backoff retry on HTTP 503 `model_overloaded` (with `Retry-After`)."""
    base = normalize_heylook_base_url(base_url)
    eff_allow = _resolve_allow_key(base, api_key=api_key) if allow_key is None else bool(allow_key)
    payload: dict[str, Any] = {}
    mid = str(model_id or "").strip()
    if mid:
        payload["model"] = mid
    eff_admin = (admin_token if admin_token is not None else os.environ.get("HEYLOOK_ADMIN_TOKEN") or "").strip()

    def _attempt() -> dict[str, Any]:
        req_id = str(uuid.uuid4())
        base_hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Request-ID": req_id,
        }
        if eff_allow and eff_admin:
            base_hdrs["X-Heylook-Admin-Token"] = eff_admin
        hdrs = _req_headers(base_hdrs, api_key=api_key, allow_key=eff_allow)
        with make_heylook_client(base, timeout=timeout, api_key=api_key, allow_key=eff_allow) as client:
            r = _post_cancellable(
                client,
                f"{base}/v1/cache/clear",
                hdrs,
                payload,
                base=base,
                req_id=req_id,
                cancel_token=cancel_token,
                api_key=api_key,
                allow_key=eff_allow,
            )
            if r.status_code >= 400:
                raise _http_error(r, base, "/v1/cache/clear", sent_auth=_did_send_auth(r, hdrs, client))
        try:
            data = r.json()
            return dict(data) if isinstance(data, Mapping) else {"ok": True}
        except ValueError:
            return {"ok": True}

    return with_heylook_backoff(
        _attempt,
        attempts=attempts,
        interrupt_check=interrupt_check,
        cancel_token=cancel_token,
        sleep_fn=sleep_fn,
    )


def end_reasoning_heylook_request(
    base_url: str,
    request_id: str,
    *,
    api_key: str | None = None,
    allow_key: bool | None = None,
) -> dict[str, Any]:
    """Signal Heylook `POST /v1/requests/{id}/reasoning-end` to jump from thinking into answer tokens."""
    rid = str(request_id or "").strip()
    if not rid:
        return {"ok": True, "ended": False, "request_id": ""}
    base = normalize_heylook_base_url(base_url)
    eff_allow = _resolve_allow_key(base, api_key=api_key) if allow_key is None else bool(allow_key)
    encoded = urllib.parse.quote(rid, safe="")
    url = f"{base}/v1/requests/{encoded}/reasoning-end"
    hdrs = _req_headers(
        {"Accept": "application/json", "X-Request-ID": str(uuid.uuid4())},
        api_key=api_key,
        allow_key=eff_allow,
    )
    with make_heylook_client(base, timeout=5.0, api_key=api_key, allow_key=eff_allow) as client:
        r = client.post(url, headers=hdrs, json={})
    if r.status_code == 404:
        return {"ok": True, "ended": False, "request_id": rid}
    if r.status_code >= 400:
        raise _http_error(r, base, f"/v1/requests/{encoded}/reasoning-end", sent_auth=_did_send_auth(r, hdrs, client))
    try:
        data = r.json() if (r.content or b"").strip() else {}
    except ValueError:
        data = {}
    ended = int((data if isinstance(data, Mapping) else {}).get("signalled", 0) or 0) > 0
    return {"ok": True, "ended": ended, "request_id": rid}


def plan_heylook_images(
    base_url: str,
    model_id: str,
    images_dims: list[tuple[int, int]],
    *,
    max_tokens: int | None = None,
    budgets: Sequence[int | None] | None = None,
    api_key: str | None = None,
    client: httpx.Client | None = None,
    allow_key: bool | None = None,
) -> dict[str, Any]:
    """Call `POST /v1/models/{id}/image-plan` (exact when resident; static `estimated: true` when unloaded on v2.0.528+; 409 if static geometry is unavailable).

    `budgets` prices each image with the `max_tokens` its block will carry (None: the model's default).
    """
    base = normalize_heylook_base_url(base_url)
    eff_allow = _client_allow_key(base, client=client, api_key=api_key, allow_key=allow_key)
    encoded = urllib.parse.quote(str(model_id or "").strip(), safe="")
    payload: dict[str, Any] = {
        "sizes": [[int(w), int(h)] for w, h in images_dims],
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if budgets is not None and any(b is not None for b in budgets):
        payload["budgets"] = [_image_max_tokens_at(budgets, i) for i in range(len(images_dims))]
    req_id = str(uuid.uuid4())
    hdrs = _req_headers(
        {"Content-Type": "application/json", "Accept": "application/json", "X-Request-ID": req_id},
        client=client,
        api_key=api_key,
        allow_key=eff_allow,
    )
    used_client = client
    if client is not None:
        r = client.post(f"{base}/v1/models/{encoded}/image-plan", headers=hdrs, json=payload, timeout=10.0)
    else:
        with make_heylook_client(base, timeout=10.0, api_key=api_key, allow_key=eff_allow) as owned_client:
            used_client = owned_client
            r = owned_client.post(f"{base}/v1/models/{encoded}/image-plan", headers=hdrs, json=payload)
    if r.status_code == 409:
        return {"resident": False, "estimated": False, "planned": False, "images": []}
    if r.status_code >= 400:
        raise _http_error(r, base, f"/v1/models/{encoded}/image-plan", sent_auth=_did_send_auth(r, hdrs, used_client))
    data = dict(r.json() or {})
    is_estimated = bool(data.get("estimated"))
    return {"resident": not is_estimated, "estimated": is_estimated, "planned": True, **data}


def prepare_heylook_images_with_meta(
    raw_images: Sequence[bytes | str | Path],
    *,
    base_url: str = "",
    model_row: Mapping[str, Any] | None = None,
    client: httpx.Client | None = None,
    max_edge: int | None = None,
    api_key: str | None = None,
    image_max_tokens: Sequence[int | None] | None = None,
) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    """Resize/encode images for a discovered `heylook` model, returning `(prepared, meta_list)`.

    Pass the same `image_max_tokens` as the request will carry, so a picture is sized for its own
    detail and not for the model's default.
    """
    items = list(raw_images)
    if not items:
        return [], []
    engine = (model_row or {}).get("engine") if isinstance(model_row, Mapping) else {}
    vision_meta = engine.get("vision") if isinstance(engine, Mapping) and isinstance(engine.get("vision"), Mapping) else None
    vmeta_map = vision_meta if isinstance(vision_meta, Mapping) else {}
    patch_align = vmeta_map.get("patch_align_px")
    min_px = vmeta_map.get("min_pixels")
    max_px = vmeta_map.get("max_pixels")
    align_for_edge = int(patch_align) if (patch_align and int(patch_align) > 0) else 32
    # A picture's own `max_tokens` stands in for the model's default, above it as well as below.
    vision_metas: list[Mapping[str, Any]] = []
    budgets_resolved: list[int | None] = []
    for idx in range(len(items)):
        budget = _image_max_tokens_at(image_max_tokens, idx)
        budgets_resolved.append(budget)
        vision_metas.append(vmeta_map if budget is None else {**vmeta_map, "max_soft_tokens": budget})

    item_max_edges: list[int] = []
    capped_sizes: list[tuple[int, int]] = []
    for idx, item in enumerate(items):
        src = _pyio.BytesIO(item) if isinstance(item, bytes) else item
        with Image.open(src) as opened:
            img = ImageOps.exif_transpose(opened)
            orig_w, orig_h = img.size
        budget = budgets_resolved[idx]
        if max_edge is not None:
            eff_max = max(32, int(max_edge))
        elif budget is None:
            eff_max = HEYLOOK_IMAGE_MAX_EDGE
        else:
            ar = float(max(orig_w, orig_h)) / float(max(1, min(orig_w, orig_h)))
            needed = int(math.ceil(math.sqrt(float(budget) * align_for_edge * align_for_edge * ar))) + align_for_edge
            eff_max = min(max(HEYLOOK_IMAGE_MAX_EDGE, needed), 8192)
        item_max_edges.append(eff_max)
        w, h = orig_w, orig_h
        if max(w, h) > eff_max:
            scale = float(eff_max) / float(max(w, h))
            w = max(1, int(round(w * scale)))
            h = max(1, int(round(h * scale)))
        capped_sizes.append((int(w), int(h)))

    planned_targets: list[tuple[int, int] | None] = [None] * len(items)
    model_id = str((model_row or {}).get("id") or "").strip() if isinstance(model_row, Mapping) else ""
    if base_url and model_id and capped_sizes:
        try:
            plan = plan_heylook_images(
                base_url,
                model_id,
                capped_sizes,
                budgets=image_max_tokens,
                api_key=api_key,
                client=client,
            )
            if (plan.get("planned") or plan.get("resident") or plan.get("estimated")) and isinstance(plan.get("images"), list):
                for idx, entry in enumerate(plan["images"][: len(items)]):
                    if isinstance(entry, Mapping) and isinstance(entry.get("target"), (list, tuple)) and len(entry["target"]) == 2:
                        tw, th = int(entry["target"][0]), int(entry["target"][1])
                        if tw > 0 and th > 0 and max(tw, th) <= item_max_edges[idx]:
                            planned_targets[idx] = (tw, th)
        except PermissionError:
            raise
        except Exception:
            planned_targets = [None] * len(items)

    max_single_px = int(HEYLOOK_MAX_IMAGE_PIXELS)
    req_budget = int(HEYLOOK_MAX_REQUEST_PIXELS)

    expected_sizes: list[tuple[int, int]] = []
    for idx, (cw, ch) in enumerate(capped_sizes):
        pt = planned_targets[idx]
        max_soft = vision_metas[idx].get("max_soft_tokens")
        if pt is not None:
            ew, eh = pt
        elif patch_align or min_px or max_px or max_soft:
            ew, eh = _snap_dimensions_to_patch_align(
                cw,
                ch,
                max_edge=item_max_edges[idx],
                patch_align_px=patch_align,
                min_pixels=min_px,
                max_pixels=max_px,
                max_soft_tokens=max_soft,
            )
        else:
            ew, eh = cw, ch
        if max_single_px > 0 and ew * eh > max_single_px:
            s = math.sqrt(float(max_single_px) / float(ew * eh))
            ew = max(1, int(ew * s))
            eh = max(1, int(eh * s))
        expected_sizes.append((ew, eh))

    effective_targets = list(planned_targets)
    budget_clamped = False
    total_px = sum(ew * eh for ew, eh in expected_sizes)
    if req_budget > 0 and total_px > req_budget:
        budget_clamped = True
        scale = math.sqrt(float(req_budget) / float(total_px))
        align = int(patch_align or 0) if patch_align else 0
        for idx, (ew, eh) in enumerate(expected_sizes):
            raw_w = max(1, int(ew * scale))
            raw_h = max(1, int(eh * scale))
            if align > 1:
                snap_w = (raw_w // align) * align
                snap_h = (raw_h // align) * align
                tw, th = (snap_w, snap_h) if (snap_w >= align and snap_h >= align) else (raw_w, raw_h)
            else:
                tw, th = raw_w, raw_h
            effective_targets[idx] = (tw, th)

    prepared: list[tuple[str, str]] = []
    metas: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        encoded, (ow, oh) = _prepare_heylook_image_with_size(
            item,
            vision_meta=vision_metas[idx],
            max_edge=item_max_edges[idx],
            target_size=effective_targets[idx],
        )
        prepared.append(encoded)
        metas.append(
            {
                "width": ow,
                "height": oh,
                "media_type": encoded[1],
                "planned": (planned_targets[idx] is not None) and (not budget_clamped),
            }
        )
    return prepared, metas


def prepare_heylook_images_for_model(
    raw_images: Sequence[bytes | str | Path],
    *,
    base_url: str = "",
    model_row: Mapping[str, Any] | None = None,
    client: httpx.Client | None = None,
    max_edge: int | None = None,
    api_key: str | None = None,
) -> list[tuple[str, str]]:
    """Resize/encode images for a discovered `heylook` model, consulting `/image-plan` when resident."""
    prepared, _ = prepare_heylook_images_with_meta(
        raw_images,
        base_url=base_url,
        model_row=model_row,
        client=client,
        max_edge=max_edge,
        api_key=api_key,
    )
    return prepared


def embed_heylook_items(
    base_url: str,
    model_id: str,
    inputs: str | list[Any],
    *,
    dimensions: int | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Compute embeddings via `POST /v1/embeddings` (supports text and multimodal items)."""
    base = normalize_heylook_base_url(base_url)
    payload: dict[str, Any] = {"model": str(model_id or "").strip(), "input": inputs}
    if dimensions is not None:
        payload["dimensions"] = int(dimensions)
    req_id = str(uuid.uuid4())
    hdrs = _req_headers(
        {"Content-Type": "application/json", "Accept": "application/json", "X-Request-ID": req_id},
        api_key=api_key,
    )
    with make_heylook_client(base, timeout=timeout, api_key=api_key) as client:
        r = client.post(f"{base}/v1/embeddings", headers=hdrs, json=payload)
    if r.status_code >= 400:
        raise _http_error(r, base, "/v1/embeddings", sent_auth=_did_send_auth(r, hdrs, client))
    return dict(r.json() or {})


def assistant_replay_message(res: HeylookStreamResult) -> dict[str, Any]:
    """Build assistant turn for repair/multi-turn keeping `thinking` blocks first so APC prefix matches."""
    has_text = bool((res.text or "").strip())
    if res.thinking:
        blocks: list[dict[str, Any]] = [{"type": "thinking", "thinking": res.thinking}]
        if has_text:
            blocks.append({"type": "text", "text": res.text})
        return {"role": "assistant", "content": blocks}
    if not has_text:
        return {"role": "assistant", "content": []}
    return {"role": "assistant", "content": res.text}


def build_heylook_repair_turn(
    user_prompt: str,
    res: HeylookStreamResult,
    repair_msg: str,
) -> tuple[str, list[dict[str, Any]] | None]:
    """Build `(effective_user_prompt, extra_messages)` for a 1-shot validation repair pass.

    When attempt 1 produced visible text, replays `[assistant_replay_message(res), {"role": "user", "content": repair_msg}]`
    for KV-cache prefix reuse. When attempt 1 returned no visible text, skips the empty assistant
    turn and folds `repair_msg` into the initial user turn instead.
    """
    if (res.text or "").strip():
        return user_prompt, [
            assistant_replay_message(res),
            {"role": "user", "content": repair_msg},
        ]
    base_user = (user_prompt or "").rstrip()
    suffix = f"[Previous attempt returned no visible text.]\n{repair_msg}".strip()
    eff_user = f"{base_user}\n\n{suffix}" if base_user else suffix
    return eff_user, None


# Reply tidying shared by the expander validators. Each helper returns the tidied text and one
# note per change, so a caller can say what it removed: nothing is dropped from a reply silently.
_REPLY_FENCE_LINE_RE = re.compile(r"(?m)^[ \t]*```[^\n`]*$")
_REPLY_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n\s*")
# A closing paragraph that is a divider or the model talking to the user, never prompt content.
_REPLY_SIGNOFF_RE = re.compile(
    r"^(?:[-*_]{3,}\s*$|let me know\b|hope (?:this|that|it)\b|feel free\b|would you like\b|do you want\b"
    r"|want me to\b|shall i\b|happy to\b|i can (?:also|adjust|tweak|make|refine|change)\b"
    r"|i(?:'ve| have) (?:kept|added|made|written|used|focused)\b|if you(?:'d| would)? (?:like|prefer|want)\b"
    r"|notes?\s*:)",
    re.IGNORECASE,
)


def clip_reply_note(text: str, limit: int = 80) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def unwrap_reply_fence(text: str) -> tuple[str, list[str]]:
    """Return the inside of a reply's single fenced block, reporting the fence and any text around it.

    A reply with no fence, or with more than one fenced block, comes back unchanged.
    """
    marks = list(_REPLY_FENCE_LINE_RE.finditer(text))
    if len(marks) != 2:
        return text, []
    inner = text[marks[0].end() : marks[1].start()].strip()
    if not inner:
        return text, []
    outside = f"{text[: marks[0].start()].strip()}\n{text[marks[1].end() :].strip()}".strip()
    notes = ["removed the code fence around the reply"]
    if outside:
        notes.append(f"removed text outside the code fence: {clip_reply_note(outside)!r}")
    return inner, notes


def strip_leading_think(
    raw_text: str,
    *,
    strict: bool = True,
    unclosed_msg: str = "reply contains an unclosed <think> block",
    mid_msg: str = "reply contains an unclosed or mid-output <think> tag",
    error_cls: type[Exception] = ValueError,
) -> str:
    """Strip leading `<think>...</think>` blocks (or prefilled `...</think>`).

    When `strict=True`, raises `error_cls` on unclosed or mid-output `<think>` tags;
    when `strict=False`, returns `""` instead.
    """
    s = raw_text.strip()
    while s.startswith("<think>"):
        end = s.find("</think>")
        if end < 0:
            if strict:
                raise error_cls(unclosed_msg)
            return ""
        s = s[end + len("</think>") :].strip()
    if "</think>" in s and "<think>" not in s.split("</think>", 1)[0]:
        s = s.split("</think>", 1)[1].strip()
    if "<think>" in s:
        if strict:
            raise error_cls(mid_msg)
        return ""
    return s


def strip_simple_fence(text: str) -> str:
    """Unwrap a single outer ```` ```...``` ```` block if it contains no inner backtick fences."""
    s = text.strip()
    if s.startswith("```") and s.endswith("```"):
        first_nl = s.find("\n")
        if first_nl > 0:
            inner = s[first_nl + 1 : -3].strip()
            if "```" not in inner:
                return inner
    return s


_H3_SECTION_INTRO_GUARD = frozenset({
    "summary",
    "subject_definitions",
    "retention_analysis",
    "detailed_description",
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
})


def split_reply_intro(text: str) -> tuple[str, list[str]]:
    """Remove a one-line intro such as 'Here is the caption:' when a blank line and more text follow it."""
    s = text.strip()
    m = _REPLY_PARAGRAPH_BREAK_RE.search(s)
    if m is None:
        return text, []
    first = s[: m.start()].strip()
    if "\n" in first or not first.endswith(":") or len(first.split()) > 12:
        return text, []
    if first[:-1].strip().lower() in _H3_SECTION_INTRO_GUARD:
        return text, []
    return s[m.end() :].strip(), [f"removed an intro line: {clip_reply_note(first)!r}"]


def split_reply_signoff(text: str) -> tuple[str, list[str]]:
    """Remove closing paragraphs that are a divider or the model talking to the user."""
    s = text.rstrip()
    removed: list[str] = []
    while True:
        cut = None
        for cut in _REPLY_PARAGRAPH_BREAK_RE.finditer(s):
            pass
        if cut is None:
            break
        tail = s[cut.end() :].strip()
        if not tail or not _REPLY_SIGNOFF_RE.match(tail):
            break
        removed.insert(0, tail)
        s = s[: cut.start()].rstrip()
    if not removed:
        return text, []
    return s, [f"removed a closing note: {clip_reply_note(' / '.join(removed))!r}"]


@dataclass
class HeylookChatOptions:
    base_url: str = ""
    model: str = ""
    preset: str = ""
    canonical_slug: str = ""
    local_system_prompt: str = ""
    user_prompt: str = ""
    prepared_images: list[tuple[str, str]] = field(default_factory=list)
    raw_images: list[bytes | str | Path] = field(default_factory=list)
    image_max_edge: int | None = None
    image_label_template: str | None = "<Picture {idx}>:"
    canonical_preset_id: str = ""
    extra_user_content: list[dict[str, Any]] | None = None
    need_caps: frozenset[str] = frozenset({"chat"})
    thinking: str = "model default"
    reasoning_effort: str = ""
    default_reasoning_effort: str = ""
    thinking_budget: int | None = None
    sampler_overrides: Mapping[str, Any] | None = None
    sampler_mode: str | None = None
    seed: int | None = None
    fallback_models: tuple[str, ...] = ()
    api_key: str | None = None
    addon_template: str = ""
    image_meta: Sequence[Mapping[str, Any]] | None = None
    image_kinds: Sequence[str] | None = None
    sent_briefs: Mapping[str, Any] | None = None
    # One of `IMAGE_DETAILS` per picture, turned into `max_tokens` once the model is known.
    image_detail: Sequence[str] | None = None


def stream_heylook_with_repair(
    *,
    base_url: str,
    client: httpx.Client,
    model_row: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    prepared_images: list[tuple[str, str]],
    thinking: str = "model default",
    request_seed: int | None = None,
    preset_fields: dict[str, Any] | None = None,
    sampler_mode: str = "heylook / preset default",
    sampler_overrides: dict[str, Any] | None = None,
    reasoning_effort_override: str = "",
    default_reasoning_effort: str = "",
    thinking_budget: int | None = None,
    extra_user_content: list[dict[str, Any]] | None = None,
    image_label_template: str | None = "<Picture {idx}>:",
    image_max_tokens: Sequence[int | None] | None = None,
    api_key: str | None = None,
    interrupt_check: Callable[[], None] | None = None,
    cancel_token: HeylookCancelToken | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    validator: Callable[[str], Any] | None = None,
    repair_prompt_builder: Callable[[Exception, HeylookStreamResult], str] | None = None,
    repair_on_error: bool = True,
    max_tokens_msg: str | Callable[[Exception], str] | None = None,
) -> tuple[
    HeylookStreamResult,
    dict[str, Any],
    list[str],
    list[dict[str, Any]],
    bool,
    str,
    Any,
]:
    """Build `/v1/messages` body, stream with backoff, and run optional 1-shot validation repair."""
    body = build_heylook_request_body(
        model_row=model_row,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        prepared_images=prepared_images,
        thinking=thinking,
        request_seed=request_seed,
        preset_fields=preset_fields,
        sampler_mode=sampler_mode,
        sampler_overrides=sampler_overrides,
        reasoning_effort_override=reasoning_effort_override,
        default_reasoning_effort=default_reasoning_effort,
        thinking_budget=thinking_budget,
        extra_user_content=extra_user_content,
        image_label_template=image_label_template,
        image_max_tokens=image_max_tokens,
    )
    res = with_heylook_backoff(
        lambda: stream_heylook_message(
            base_url,
            body,
            client=client,
            interrupt_check=interrupt_check,
            cancel_token=cancel_token,
            api_key=api_key,
            on_event=on_event,
        ),
        interrupt_check=interrupt_check,
        cancel_token=cancel_token,
    )
    thinking_parts: list[str] = []
    prior_usages: list[dict[str, Any]] = []
    final_body = body
    t1 = res.thinking or _extract_inline_thinking(res.text)
    if t1:
        thinking_parts.append(t1)

    repair_used = False
    repair_reason = ""
    validated: Any = None
    if validator is not None:
        try:
            validated = validator(res.text)
        except Exception as first_err:
            if res.stop_reason == "max_tokens":
                if callable(max_tokens_msg):
                    msg = max_tokens_msg(first_err)
                else:
                    msg = max_tokens_msg or (
                        f"heylook stopped at max_tokens before completing a valid reply ({first_err}). "
                        "Turn thinking off or lower reasoning_effort in Settings."
                    )
                raise RuntimeError(msg) from first_err
            if not repair_on_error or repair_prompt_builder is None:
                raise
            if interrupt_check is not None:
                interrupt_check()
            if cancel_token is not None:
                cancel_token.check()
            repair_used = True
            repair_reason = str(first_err)
            if isinstance(res.usage, Mapping):
                prior_usages.append(dict(res.usage))
            repair_msg = repair_prompt_builder(first_err, res)
            rep_user_prompt, rep_extra_msgs = build_heylook_repair_turn(user_prompt, res, repair_msg)
            repair_seed = ((int(request_seed) + 1) & 0x7FFFFFFF) if request_seed is not None else None
            final_body = build_heylook_request_body(
                model_row=model_row,
                system_prompt=system_prompt,
                user_prompt=rep_user_prompt,
                prepared_images=prepared_images,
                thinking=thinking,
                request_seed=repair_seed,
                preset_fields=preset_fields,
                sampler_mode=sampler_mode,
                sampler_overrides=sampler_overrides,
                reasoning_effort_override=reasoning_effort_override,
                default_reasoning_effort=default_reasoning_effort,
                thinking_budget=thinking_budget,
                extra_user_content=extra_user_content,
                extra_messages=rep_extra_msgs,
                image_label_template=image_label_template,
                image_max_tokens=image_max_tokens,
            )
            res = with_heylook_backoff(
                lambda: stream_heylook_message(
                    base_url,
                    final_body,
                    client=client,
                    interrupt_check=interrupt_check,
                    cancel_token=cancel_token,
                    api_key=api_key,
                    on_event=on_event,
                ),
                interrupt_check=interrupt_check,
                cancel_token=cancel_token,
            )
            t2 = res.thinking or _extract_inline_thinking(res.text)
            if t2:
                thinking_parts.append(t2)
            validated = validator(res.text)
    return res, final_body, thinking_parts, prior_usages, repair_used, repair_reason, validated


@dataclass
class HeylookChatOutcome:
    res: HeylookStreamResult
    model_row: dict[str, Any]
    request_body: dict[str, Any]
    system_source: str
    system_prompt: str
    system_media_count: int
    preset_name: str
    extend_mode: str | None
    thinking_parts: list[str]
    repair_used: bool
    prior_usages: list[dict[str, Any]]
    model_fallback_warning: str
    validated: Any = None
    provenance: dict[str, Any] = field(default_factory=dict)


def run_heylook_chat(
    options: HeylookChatOptions,
    *,
    client: httpx.Client | None = None,
    interrupt_check: Callable[[], None] | None = None,
    cancel_token: HeylookCancelToken | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    build_user_prompt: Callable[[dict[str, Any] | None, str, str | None, str], str] | None = None,
    validator: Callable[[str], Any] | None = None,
    repair_prompt_builder: Callable[[Exception, Any], str] | None = None,
) -> HeylookChatOutcome:
    """Unified Heylook discovery -> preset -> image prep -> stream -> optional 1-shot repair pipeline."""
    base = normalize_heylook_base_url(options.base_url) if (options.base_url or "").strip() else resolve_heylook_base_url("")
    eff_fallbacks = tuple(dict.fromkeys([DEFAULT_HEYLOOK_MODEL, *options.fallback_models]))

    def _run_with(c: httpx.Client) -> HeylookChatOutcome:
        if cancel_token is not None:
            cancel_token.check()
        if interrupt_check is not None:
            interrupt_check()

        key_kw = {"api_key": options.api_key} if options.api_key is not None else {}
        model_row = discover_heylook_model(
            c,
            base,
            options.model,
            need=options.need_caps,
            fallback_models=eff_fallbacks,
            **key_kw,
        )
        resolved_id = str(model_row.get("id") or "")
        if on_event is not None:
            try:
                caps_ev = set(model_row.get("capabilities") or ())
                on_event(
                    {
                        "event": "model_resolved",
                        "model": resolved_id,
                        "supports_thinking_budget": "thinking_budget" in caps_ev,
                    }
                )
            except Exception:
                pass
        fallback_warn = ""
        if options.model and options.model in options.fallback_models and resolved_id and resolved_id != options.model:
            fallback_warn = (
                f"Saved model '{options.model}' is unavailable on Heylook — fell back to Auto ({resolved_id})."
            )

        if cancel_token is not None:
            cancel_token.check()
        if interrupt_check is not None:
            interrupt_check()

        eff_preset_name = (options.preset or "").strip()
        has_user_media = bool(options.prepared_images or options.raw_images or options.extra_user_content)
        resolved_stack = resolve_heylook_preset_stack_for_request(
            c,
            base,
            model_row,
            preset=eff_preset_name,
            canonical_slug="" if eff_preset_name else options.canonical_slug,
            canonical_preset_id="" if eff_preset_name else options.canonical_preset_id,
            addon_template=options.addon_template,
            local_system_prompt=options.local_system_prompt,
            refuse_first_user_media=has_user_media,
            **key_kw,
        )
        if resolved_stack is not None:
            preset_fields, base_name, effective_sys, sys_source, extend_mode = resolved_stack
            if base_name:
                eff_preset_name = base_name
            preset_sys = effective_sys
        else:
            if eff_preset_name:
                preset_fields = expand_heylook_preset(c, base, eff_preset_name, model_row, **key_kw)
            else:
                inherit_kw = dict(key_kw)
                if options.canonical_preset_id:
                    inherit_kw["preset_id"] = options.canonical_preset_id
                preset_fields, inherited_name = try_inherit_heylook_preset(
                    c,
                    base,
                    options.canonical_slug,
                    model_row,
                    **inherit_kw,
                )
                if inherited_name:
                    eff_preset_name = inherited_name

            preset_sys = str((preset_fields or {}).get("system") or "").strip()
            preset_pmode = str((preset_fields or {}).get("_prompt_mode") or "").strip().lower()
            effective_sys, sys_source, extend_mode = compose_preset_system_prompt(
                options.local_system_prompt,
                preset_sys,
                preset_name=eff_preset_name,
                prompt_mode=preset_pmode,
            )
            effective_sys, sys_source = apply_addon_template(
                c,
                base,
                options.addon_template,
                model_row,
                effective_sys or preset_sys,
                sys_source,
                **key_kw,
            )

        prep_imgs = list(options.prepared_images)
        img_meta: list[Mapping[str, Any]] = list(options.image_meta or ())
        img_max_tokens = resolve_image_max_tokens(c, base, model_row, options.image_detail, api_key=options.api_key)
        if not prep_imgs and options.raw_images:
            prep_imgs, img_meta = prepare_heylook_images_with_meta(
                options.raw_images,
                base_url=base,
                model_row=model_row,
                client=c,
                max_edge=options.image_max_edge,
                api_key=options.api_key,
                image_max_tokens=img_max_tokens,
            )

        if build_user_prompt is not None:
            try:
                n_params = len(inspect.signature(build_user_prompt).parameters)
            except (TypeError, ValueError):
                n_params = 4
            if n_params >= 5:
                user_prompt = build_user_prompt(preset_fields, preset_sys, extend_mode, effective_sys, sys_source)
            else:
                user_prompt = build_user_prompt(preset_fields, preset_sys, extend_mode, effective_sys)
        else:
            user_prompt = options.user_prompt

        clean_overrides = (
            {k: v for k, v in options.sampler_overrides.items() if v is not None}
            if isinstance(options.sampler_overrides, Mapping)
            else {}
        )
        req_effort = "" if options.thinking == "off" else (options.reasoning_effort or "").strip()
        req_default_effort = "" if options.thinking == "off" else (options.default_reasoning_effort or "").strip()
        has_budget = options.thinking_budget is not None and options.thinking != "off"
        eff_sampler_mode = options.sampler_mode or (
            "custom" if clean_overrides else "heylook / preset default"
        )

        res, final_body, thinking_parts, prior_usages, repair_used, repair_reason, validated = stream_heylook_with_repair(
            base_url=base,
            client=c,
            model_row=model_row,
            system_prompt=effective_sys,
            user_prompt=user_prompt,
            prepared_images=prep_imgs,
            thinking=options.thinking,
            request_seed=options.seed,
            preset_fields=preset_fields,
            sampler_mode=eff_sampler_mode,
            sampler_overrides=clean_overrides or None,
            reasoning_effort_override=req_effort,
            default_reasoning_effort=req_default_effort,
            thinking_budget=options.thinking_budget if has_budget else None,
            extra_user_content=options.extra_user_content,
            image_label_template=options.image_label_template,
            image_max_tokens=img_max_tokens,
            api_key=options.api_key,
            interrupt_check=interrupt_check,
            cancel_token=cancel_token,
            on_event=on_event,
            validator=validator,
            repair_prompt_builder=repair_prompt_builder,
            repair_on_error=repair_prompt_builder is not None,
        )

        _sys_txt, sys_media_cnt = _extract_system_text(final_body.get("system"))
        prov = build_heylook_provenance(
            requested_model=options.model,
            res=res,
            model_row=model_row,
            preset=eff_preset_name,
            system_source=sys_source,
            system_prompt=effective_sys,
            request_body=final_body,
            thinking=options.thinking,
            reasoning_effort=req_effort or req_default_effort,
            seed=options.seed,
            repair_used=repair_used,
            extra_usage=prior_usages,
            template_fields=preset_fields,
            settings_fields=settings_set_fields(
                clean_overrides,
                thinking=options.thinking,
                reasoning_effort=req_effort,
                thinking_budget=options.thinking_budget if has_budget else None,
            ),
            repair_reason=repair_reason,
            thinking_text="\n\n---\n\n".join(thinking_parts),
            image_meta=img_meta or None,
            image_kinds=options.image_kinds,
            sent_briefs=options.sent_briefs,
        )
        return HeylookChatOutcome(
            res=res,
            model_row=model_row,
            request_body=final_body,
            system_source=sys_source,
            system_prompt=effective_sys,
            system_media_count=sys_media_cnt,
            preset_name=eff_preset_name,
            extend_mode=extend_mode,
            thinking_parts=thinking_parts,
            repair_used=repair_used,
            prior_usages=prior_usages,
            model_fallback_warning=fallback_warn,
            validated=validated,
            provenance=prov,
        )

    if client is not None:
        return _run_with(client)
    allow_key = _resolve_allow_key(options.base_url, api_key=options.api_key)
    with make_heylook_client(base, api_key=options.api_key, allow_key=allow_key) as owned:
        return _run_with(owned)


def _comfy_interrupt_check() -> None:
    try:
        import comfy.model_management as mm
    except Exception:
        return
    mm.throw_exception_if_processing_interrupted()
