"""`heylook`-Driven Auto-Edit Guidance (`MiniMaxH3AutoEditPrompt`) and 4-Axis `EditPlan`.

Translates `(original, concept | edit_intent, optional images)` via a local or LAN
`heylookitsanllm` (`POST /v1/messages`) server into a deterministically validated
`edited_prompt` plus a 4-axis `EditPlan` wire (`MINIMAX_H3_EDIT_PLAN`) that auto-configures
`MiniMaxH3EditGuider` (`first_step`, `last_step`, `streams`, `audio_scale`, `[F, 1, 1]`
temporal curve, `fast_1x` 1-pass override) and `MiniMaxH3ReleaseReferences`
(`end_percent`) while keeping `MiniMaxH3EditGuider.scale` cached as the master intensity dial.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import contextlib
from dataclasses import dataclass
import hashlib
import io as _pyio
import json
import math
import os
from pathlib import Path
import re
import sys
import tomllib
from typing import Any, Callable, Mapping, Sequence

import httpx
import numpy as np
from PIL import Image

_COMFY_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "comfy_api").is_dir()),
    None,
)
if _COMFY_ROOT is not None and str(_COMFY_ROOT) not in sys.path:
    sys.path.append(str(_COMFY_ROOT))

from comfy_api.latest import io  # noqa: E402

try:
    from .steering import data as _cv  # noqa: E402
    from . import h3_prompt_contract as _pc  # noqa: E402
    from . import h3_prompt_edit as _pe  # noqa: E402
    from . import h3_rules as _rules  # noqa: E402
    from . import h3_spans as _spans  # noqa: E402
    from .heylook_client import (  # noqa: E402
        CANONICAL_PRESET_SLUGS,
        DEFAULT_HEYLOOK_MODEL,
        SAMPLER_MODES,
        THINKING_MODES,
        HeylookCancelToken,
        HeylookStreamResult,
        _comfy_interrupt_check,
        _resolve_allow_key,
        _set_cached_presets_index,
        clip_reply_note,
        settings_set_fields,
        split_reply_intro,
        split_reply_signoff,
        strip_leading_think,
        strip_simple_fence,
        unwrap_reply_fence,
        _extract_inline_thinking,
        _extract_system_text,
        assistant_replay_message,
        build_heylook_provenance,
        build_heylook_repair_turn,
        build_heylook_request_body,
        build_heylook_video_blocks,
        compose_preset_system_prompt,
        discover_heylook_model,
        expand_heylook_preset,
        format_heylook_report,
        make_heylook_client,
        parse_extend_directive,
        _prepare_heylook_tensor_with_size,
        prepare_heylook_image,
        prepare_heylook_images_with_meta,
        prepare_heylook_tensor,
        probe_heylook_server_info,
        resolve_heylook_base_url,
        resolve_heylook_model,
        resolve_heylook_preset_prefix,
        resolve_heylook_preset_stack_for_request,
        resolve_image_max_tokens,
        stream_heylook_message,
        stream_heylook_with_repair,
        try_inherit_heylook_preset,
        with_heylook_backoff,
    )
except ImportError:  # run from the repo root by a check or script
    from _steering_shim import ensure_steering_pkg as _ensure_steering_pkg  # noqa: E402

    _ensure_steering_pkg()
    from steering import data as _cv  # noqa: E402
    import h3_prompt_contract as _pc  # noqa: E402
    import h3_prompt_edit as _pe  # noqa: E402
    import h3_rules as _rules  # noqa: E402
    import h3_spans as _spans  # noqa: E402
    from heylook_client import (  # noqa: E402
        CANONICAL_PRESET_SLUGS,
        DEFAULT_HEYLOOK_MODEL,
        SAMPLER_MODES,
        THINKING_MODES,
        HeylookCancelToken,
        HeylookStreamResult,
        _comfy_interrupt_check,
        _resolve_allow_key,
        _set_cached_presets_index,
        clip_reply_note,
        settings_set_fields,
        split_reply_intro,
        split_reply_signoff,
        strip_leading_think,
        strip_simple_fence,
        unwrap_reply_fence,
        _extract_inline_thinking,
        _extract_system_text,
        assistant_replay_message,
        build_heylook_provenance,
        build_heylook_repair_turn,
        build_heylook_request_body,
        build_heylook_video_blocks,
        compose_preset_system_prompt,
        discover_heylook_model,
        expand_heylook_preset,
        format_heylook_report,
        make_heylook_client,
        parse_extend_directive,
        _prepare_heylook_tensor_with_size,
        prepare_heylook_image,
        prepare_heylook_images_with_meta,
        prepare_heylook_tensor,
        probe_heylook_server_info,
        resolve_heylook_base_url,
        resolve_heylook_model,
        resolve_heylook_preset_prefix,
        resolve_heylook_preset_stack_for_request,
        resolve_image_max_tokens,
        stream_heylook_message,
        stream_heylook_with_repair,
        try_inherit_heylook_preset,
        with_heylook_backoff,
    )


_HERE = Path(__file__).resolve().parent
_SYSTEM_PROMPTS_DIR = _HERE / "docs" / "system_prompts" / "h3_auto_edit"
_VIDEO_SYSTEM_PROMPTS_DIR = _HERE / "docs" / "system_prompts" / "h3_video"
_IMAGE_SYSTEM_PROMPTS_DIR = _HERE / "docs" / "system_prompts" / "h3_image"
PROMPT_BANK_CV_DIR = _HERE / "prompt_bank" / "control_vectors"
DATA_CV_DIR = _HERE / "data" / "control_vectors"
DATA_CONCEPTS_DIR = _HERE / "data" / "edit_concepts"

H3EditPlan = io.Custom("MINIMAX_H3_EDIT_PLAN")
H3References = io.Custom("MINIMAX_H3_REFERENCES")

TARGET_SCOPES: tuple[str, ...] = (
    "auto",
    "scene_only",
    "description_only",
    "look_only",
    "soundscape_only",
    "scene_and_soundscape",
    "all_sections",
)
REWRITE_MODES: tuple[str, ...] = ("section_edits", "edit_lines")
TAKE_MODES: tuple[str, ...] = ("auto", "fast_1x", "lock_take", "allow_reshoot", "manual_widgets")
TIMING_MODES: tuple[str, ...] = ("auto", "whole_clip", "ramp_in", "sudden_midclip", "second_half")
TEMPORAL_CURVES: tuple[str, ...] = ("whole_clip", "ramp_in", "sudden_midclip", "second_half")
PROMPT_LAYOUTS: tuple[str, ...] = ("system_and_user", "user_only")
THINKING_LOOP_GUARD_OPTIONS: tuple[str, ...] = ("model default", "off", "standard", "strict")
_AUTO_EDIT_SAMPLER_WIDGET_DEFAULTS: dict[str, int | float] = {
    "temperature": 0.7,
    "max_tokens": 4096,
}
MAX_AUTO_EDIT_IMAGES = 4
_CACHE_MAXSIZE = 32


def parse_thinking_budget_input(raw: Any) -> int | None:
    """Parse a `thinking_budget` node/helper input into `None` (inherit), `0` (uncapped), or `int > 0`."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(
            f"thinking_budget must be blank, 'uncapped', '0', or a positive integer; got {raw!r}"
        )
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(
                f"thinking_budget must be blank, 'uncapped', '0', or a positive integer; got {raw!r}"
            )
        return int(raw)
    if isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer() or raw < 0:
            raise ValueError(
                f"thinking_budget must be blank, 'uncapped', '0', or a positive integer; got {raw!r}"
            )
        return int(raw)
    text = str(raw).strip()
    if not text:
        return None
    low = text.lower()
    if low == "uncapped":
        return 0
    if re.fullmatch(r"\d+", text):
        return int(text)
    raise ValueError(
        f"invalid thinking_budget {raw!r}; expected blank, 'uncapped' (or '0'), or a positive integer"
    )


def parse_thinking_loop_guard_input(raw: Any) -> str | None:
    """Parse a `thinking_loop_guard` node/helper input into `None` ('model default') or `'off'|'standard'|'strict'`."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if not text or text == "model default":
        return None
    if text in ("off", "standard", "strict"):
        return text
    raise ValueError(
        f"invalid thinking_loop_guard {raw!r}; expected one of {list(THINKING_LOOP_GUARD_OPTIONS)}"
    )


def _filter_custom_sampler_widgets(
    values: Mapping[str, int | float],
    *,
    widget_defaults: Mapping[str, int | float],
    model_row: Mapping[str, Any] | None = None,
    preset_fields: Mapping[str, Any] | None = None,
) -> dict[str, int | float]:
    """Keep only custom numeric widget fields that differ from inherited server/preset defaults and untouched widget defaults."""
    model_defaults = (
        model_row.get("sampler_defaults")
        if isinstance(model_row, Mapping) and isinstance(model_row.get("sampler_defaults"), Mapping)
        else {}
    )
    preset_map = preset_fields if isinstance(preset_fields, Mapping) else {}
    out: dict[str, int | float] = {}
    for k, val in values.items():
        if val is None:
            continue
        has_inherited = False
        inherited: Any = None
        if k in preset_map and preset_map[k] is not None:
            has_inherited = True
            inherited = preset_map[k]
        elif k in model_defaults and model_defaults[k] is not None:
            has_inherited = True
            inherited = model_defaults[k]
        if has_inherited:
            if isinstance(val, int) and not isinstance(val, bool) and isinstance(inherited, (int, float)):
                if int(val) == int(inherited):
                    continue
            elif isinstance(val, (int, float)) and isinstance(inherited, (int, float)):
                if math.isclose(float(val), float(inherited), rel_tol=0.0, abs_tol=1e-6):
                    continue
        if k in widget_defaults:
            wdef = widget_defaults[k]
            if isinstance(val, int) and not isinstance(val, bool) and isinstance(wdef, int):
                if int(val) == int(wdef):
                    continue
            elif isinstance(val, (int, float)) and isinstance(wdef, (int, float)):
                if math.isclose(float(val), float(wdef), rel_tol=0.0, abs_tol=1e-6):
                    continue
        out[k] = val
    return out


def _tensor_to_heylook_bytes(img_tensor: Any, *, index: int = 1) -> bytes:
    """Convert a ComfyUI `[1, H, W, 3|4]` float image tensor to lossless bytes for `prepare_heylook_images_with_meta`.

    Alpha tensors encode as PNG (preserving `keep_png=True`); opaque RGB tensors encode as
    lossless BMP so `prepare_heylook_images_with_meta` plans/resizes once and encodes once as
    quality-85 JPEG with zero double-JPEG loss and zero PNG bloat.
    """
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
    buf = _pyio.BytesIO()
    img.save(buf, format="PNG" if has_alpha else "BMP")
    return buf.getvalue()


def _hash_media_inputs(
    raw_blobs: Sequence[bytes],
    vision_tensors: Sequence[Any],
    ref_video_items: Sequence[tuple[int, list[tuple[Any, float]]]],
) -> tuple[str, ...]:
    """Compute fast deterministic content hashes of raw image blobs and tensors without PIL/JPEG encoding."""
    hashes: list[str] = []
    for blob in raw_blobs:
        hashes.append("b:" + hashlib.sha256(blob).hexdigest()[:16])
    for tensor in vision_tensors:
        arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
        h = hashlib.sha256()
        h.update(str(arr.shape).encode("ascii"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
        hashes.append("t:" + h.hexdigest()[:16])
    for vid_idx, frame_pairs in ref_video_items:
        for ft, ts in frame_pairs:
            arr = ft.detach().cpu().numpy() if hasattr(ft, "detach") else np.asarray(ft)
            h = hashlib.sha256()
            h.update(f"v{vid_idx}:{float(ts):.6f}:".encode("ascii"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(str(arr.dtype).encode("ascii"))
            h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
            hashes.append("v:" + h.hexdigest()[:16])
    return tuple(hashes)


def _effective_video_fps(frame_timestamps_s: Sequence[float]) -> float | None:
    """Compute the true average sampling rate `(N - 1) / (t_last - t_first)` for extracted video keyframes."""
    if len(frame_timestamps_s) < 2:
        return None
    span = float(frame_timestamps_s[-1]) - float(frame_timestamps_s[0])
    if not math.isfinite(span) or span <= 0.0:
        return None
    return float(len(frame_timestamps_s) - 1) / span


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    return val


def _probe_remote_fingerprint_state(
    base: str,
    *,
    need_resident: bool,
    need_presets: bool,
    preset_name: str,
) -> dict[str, Any]:
    """Fail-safe lightweight snapshot of Heylook resident models & presets for ComfyUI `fingerprint_inputs`."""
    if not need_resident and not need_presets:
        return {}
    state: dict[str, Any] = {}
    allow_key = _resolve_allow_key(base)
    try:
        with make_heylook_client(
            base,
            timeout=httpx.Timeout(1.5, connect=0.75),
            allow_key=allow_key,
        ) as c:
            hdrs = {"Accept": "application/json"}
            if need_resident:
                try:
                    sr = c.get(f"{base}/v1/system/metrics", headers=hdrs)
                    if sr.status_code == 200:
                        mmap = (sr.json() or {}).get("models")
                        state["resident_models"] = (
                            sorted(str(k) for k in mmap.keys())
                            if isinstance(mmap, Mapping)
                            else []
                        )
                    else:
                        state["resident_status"] = int(sr.status_code)
                except Exception as exc:
                    state["resident_err"] = type(exc).__name__
            if need_presets:
                try:
                    pr = c.get(f"{base}/v1/presets", headers=hdrs)
                    if pr.status_code == 200:
                        rows = [
                            p for p in ((pr.json() or {}).get("presets") or []) if isinstance(p, Mapping)
                        ]
                        # Same rows `execute()` will resolve against: refresh the shared `/v1/presets` index so a
                        # preset synced since the last cache fill is not missed for the rest of its TTL.
                        _set_cached_presets_index(base, [dict(p) for p in rows], c)
                        wanted = (preset_name or "").strip().lower()
                        if wanted:
                            matched = [
                                p
                                for p in rows
                                if str(p.get("id") or "").strip().lower() == wanted
                                or str(p.get("name") or "").strip().lower() == wanted
                                or str(p.get("external_key") or "").strip().lower() == wanted
                            ]
                            target_rows = matched if matched else rows
                        else:
                            target_rows = rows
                        digest_rows = sorted(
                            (
                                str(p.get("id") or ""),
                                str(p.get("name") or ""),
                                str(p.get("external_key") or ""),
                                str(p.get("prompt_mode") or ""),
                                str(p.get("prompt_sha256") or ""),
                                str(p.get("system_prompt") or ""),
                                len(p.get("system_media") or []) if isinstance(p.get("system_media"), list) else 0,
                                json.dumps(
                                    _sanitize_json_value(p.get("params") or {}),
                                    sort_keys=True,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                    default=str,
                                ),
                                json.dumps(
                                    _sanitize_json_value(p.get("tags") or []),
                                    sort_keys=True,
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                    default=str,
                                ),
                            )
                            for p in target_rows
                        )
                        state["presets_sha256"] = hashlib.sha256(
                            json.dumps(digest_rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                        ).hexdigest()[:24]
                    else:
                        state["presets_status"] = int(pr.status_code)
                except Exception as exc:
                    state["presets_err"] = type(exc).__name__
    except Exception as exc:
        state["client_err"] = type(exc).__name__
    return state


def compute_expander_fingerprint(
    *,
    node_id: str,
    enabled: bool = True,
    base_url: str = "",
    model: str = "",
    preset: str = "",
    concept: str = "none",
    custom_system_prompt: str = "",
    need_presets: bool | None = None,
    local_prompt_dirs: Sequence[Path] = (),
    settings: Mapping[str, Any] | None = None,
    concepts_dir: Path | None = None,
    data_cv_dir: Path | None = None,
    bank_cv_dir: Path | None = None,
) -> str:
    """Compute a cache-busting fingerprint covering concept TOML, local prompts, settings, and live Heylook state."""
    if not enabled:
        return f"{node_id}:disabled"
    payload: dict[str, Any] = {
        "node_id": node_id,
        "preset_prefix": resolve_heylook_preset_prefix(),
        "settings": _sanitize_json_value(dict(settings or {})),
    }
    try:
        base = resolve_heylook_base_url(base_url)
        payload["base"] = base
    except Exception as exc:
        base = ""
        payload["base_err"] = f"{type(exc).__name__}:{exc}"

    concept_clean = str(concept or "none").strip() or "none"
    if concept_clean.lower() != "none":
        try:
            _kind, cpath = resolve_concept_path(
                concept_clean,
                concepts_dir=concepts_dir,
                data_cv_dir=data_cv_dir,
                bank_cv_dir=bank_cv_dir,
            )
            st = cpath.stat()
            payload["concept_stat"] = [str(cpath), int(st.st_mtime_ns), int(st.st_size)]
        except Exception as exc:
            payload["concept_err"] = f"{concept_clean}:{type(exc).__name__}"

    local_stats: list[list[Any]] = []
    for pdir in local_prompt_dirs:
        if pdir.is_dir():
            for md in sorted(pdir.glob("*.md")):
                try:
                    st = md.stat()
                    local_stats.append([md.name, int(st.st_mtime_ns), int(st.st_size)])
                except OSError:
                    continue
    if local_stats:
        payload["local_prompts"] = local_stats

    model_clean = str(model or "").strip()
    preset_clean = str(preset or "").strip()
    custom_clean = str(custom_system_prompt or "").strip()
    eff_need_presets = bool(preset_clean or not custom_clean) if need_presets is None else bool(need_presets)
    if base:
        payload["remote"] = _probe_remote_fingerprint_state(
            base,
            need_resident=not bool(model_clean),
            need_presets=eff_need_presets,
            preset_name=preset_clean,
        )

    raw_json = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(raw_json.encode("utf-8")).hexdigest()

_SECTION_LINE_RE = re.compile(
    r"(?m)^[ \t]*(integrated_multimodal_description|subject_definitions|summary|"
    r"retention_analysis|detailed_description|overall_soundscape|non_diegetic_music):"
)
_DIALOGUE_SPAN_RE = re.compile(r"<d>.*?</d>", re.S)
_SHOT_HEADER_RE = re.compile(r"\[Shot\s+\d+\]")
_MEDIA_REF_TAG_RE = re.compile(r"<(?:Subject|Picture|Video|Audio)\s+\d+>")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[a-z_]+\|>")
_TASK_BRACKET_RE = re.compile(r"^\s*(\[[^\]]+\])")
_RETENTION_LINE_RE = re.compile(
    r"^([ \t]*<(Subject|Picture|Video|Audio)\s+\d+>(?:\s*\([^)\n]*\))?\s*:\s*)([a-z_]+)(.*)$"
)
_RETENTION_MODES = _pc.ALL_RETENTION_MARKERS
_UNSECTIONED_ALIASES = frozenset({"_unsectioned", "unsectioned", "prompt", "text", "caption", "body"})
_SECTION_ALIAS_MAP = {
    "subject_definitions": "subject_definitions",
    "subjects": "subject_definitions",
    "summary": "summary",
    "retention_analysis": "retention_analysis",
    "retention": "retention_analysis",
    "detailed_description": "detailed_description",
    "integrated_multimodal_description": "integrated_multimodal_description",
    "overall_soundscape": "overall_soundscape",
    "soundscape": "overall_soundscape",
    "audio": "overall_soundscape",
    "foley": "overall_soundscape",
    "sound": "overall_soundscape",
    "non_diegetic_music": "non_diegetic_music",
    "music": "non_diegetic_music",
    "score": "non_diegetic_music",
}
_VISUAL_SECTIONS = frozenset({
    "_unsectioned",
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "integrated_multimodal_description",
})
_AUDIO_SECTIONS = frozenset({"overall_soundscape", "non_diegetic_music"})
_RETENTION_LOCKED_SCOPES = frozenset({"soundscape_only", "description_only"})


class ValidationRepairError(ValueError):
    """Deterministic post-validation failure eligible for a 1-shot APC-cached repair turn."""


@dataclass(frozen=True)
class EditPlan:
    """4-axis physical edit plan carried on `MINIMAX_H3_EDIT_PLAN` wires."""

    first_step: int
    last_step: int
    streams: str
    audio_scale: float
    ref_end_percent: float
    temporal_curve: str
    force_scale: float | None
    manual_widgets: bool
    visual_changed: bool
    audio_changed: bool
    preserve_step0_layout: bool
    deforms_ref_silhouette: bool
    reason: str = ""
    auto_fast_1x: bool = False
    video_end_percent: float = 1.0


@dataclass(frozen=True)
class SectionChunk:
    name: str
    header_raw: str
    leading_ws: str
    body: str
    trailing_ws: str


@dataclass(frozen=True)
class ConceptBrief:
    stem: str
    source_kind: str  # "edit_concept" | "control_vector"
    path: Path
    file_stat: tuple[str, int, int]
    title: str
    summary: str
    a_side: str
    b_side: str
    avoid: str
    notes: str
    modified_sections: tuple[str, ...]
    exemplars: tuple[tuple[str, str, str], ...]  # (section, a_span, b_span)
    target_scope_hint: str | None = None
    timing_hint: str | None = None
    axis_hints: Mapping[str, Any] = None  # type: ignore[assignment]


_REWRITE_CACHE: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()


def clear_rewrite_cache() -> None:
    """Clear the in-process `MiniMaxH3AutoEditPrompt` rewrite cache."""
    _REWRITE_CACHE.clear()


def _read_system_prompt_file(rewrite_mode: str) -> str:
    if rewrite_mode == "fresh":
        fname = "fresh_prompt_system_prompt.md"
    elif rewrite_mode == "section_edits":
        fname = "section_edits_system_prompt.md"
    else:
        fname = "edit_lines_system_prompt.md"
    return (_SYSTEM_PROMPTS_DIR / fname).read_text(encoding="utf-8").strip()


def resolve_fresh_system_prompt(resolved_mode: str, *, has_images: bool = False) -> str:
    """Return the standalone zero-lore system prompt for a resolved fresh-generation mode."""
    m = str(resolved_mode or "").strip().lower()
    if m in ("ref2va", "t2va", "i2va", "fl2va", "l2va"):
        return (_VIDEO_SYSTEM_PROMPTS_DIR / f"{m}_system_prompt.md").read_text(encoding="utf-8").strip()
    if m == "single_frame":
        fname = "edit_system_prompt.md" if has_images else "t2i_system_prompt.md"
        return (_IMAGE_SYSTEM_PROMPTS_DIR / fname).read_text(encoding="utf-8").strip()
    return _read_system_prompt_file("fresh")


def _concept_search_dirs(
    *,
    concepts_dir: Path | None = None,
    data_cv_dir: Path | None = None,
    bank_cv_dir: Path | None = None,
) -> tuple[tuple[str, Path], ...]:
    return (
        ("edit_concept", concepts_dir or DATA_CONCEPTS_DIR),
        ("control_vector", data_cv_dir or DATA_CV_DIR),
        ("control_vector", bank_cv_dir or PROMPT_BANK_CV_DIR),
    )


def list_concept_options(
    *,
    concepts_dir: Path | None = None,
    data_cv_dir: Path | None = None,
    bank_cv_dir: Path | None = None,
) -> list[str]:
    """Return `['none', *sorted_stems]` across `data/edit_concepts/`, `data/control_vectors/`, and `prompt_bank/control_vectors/`."""
    stems: set[str] = set()
    for _kind, d in _concept_search_dirs(
        concepts_dir=concepts_dir, data_cv_dir=data_cv_dir, bank_cv_dir=bank_cv_dir
    ):
        if d.is_dir():
            for p in d.glob("*.toml"):
                if p.is_file():
                    stems.add(p.stem)
    return ["none", *sorted(stems)]


def resolve_concept_path(
    name: str,
    *,
    concepts_dir: Path | None = None,
    data_cv_dir: Path | None = None,
    bank_cv_dir: Path | None = None,
) -> tuple[str, Path]:
    """Resolve a concept stem or `.toml` filename in priority order."""
    raw = str(name or "").strip()
    if not raw or raw.lower() == "none":
        raise ValueError("concept is 'none'")
    cand = Path(raw)
    if cand.is_file():
        resolved = cand.resolve()
        try:
            doc = tomllib.loads(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"{resolved}: invalid TOML syntax: {exc}") from exc
        kind = "edit_concept" if "concept" in doc else "control_vector"
        return kind, resolved
    fname = raw if raw.endswith(".toml") else f"{raw}.toml"
    for _dir_kind, d in _concept_search_dirs(
        concepts_dir=concepts_dir, data_cv_dir=data_cv_dir, bank_cv_dir=bank_cv_dir
    ):
        p = d / fname
        if p.is_file():
            resolved = p.resolve()
            try:
                doc = tomllib.loads(resolved.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"{resolved}: invalid TOML syntax: {exc}") from exc
            kind = "edit_concept" if "concept" in doc else "control_vector"
            return kind, resolved
    raise ValueError(
        f"concept {name!r} not found under data/edit_concepts/, data/control_vectors/, or prompt_bank/control_vectors/"
    )


def _sample_exemplars(
    pairs: Sequence[_cv.PairItem],
    *,
    frame: str,
    count: int,
) -> tuple[tuple[str, str, str], ...]:
    n = min(max(1, int(count)), len(pairs))
    if n <= 0:
        return ()
    if n >= len(pairs):
        indices = list(range(len(pairs)))
    else:
        step = (len(pairs) - 1) / max(1, n - 1) if n > 1 else 0.0
        indices = []
        for k in range(n):
            idx = round(k * step)
            if idx not in indices:
                indices.append(idx)
        for idx in range(len(pairs)):
            if len(indices) >= n:
                break
            if idx not in indices:
                indices.append(idx)
    out: list[tuple[str, str, str]] = []
    for idx in indices:
        item = pairs[idx]
        _, sec_str = _cv.differing_section_info(item.a, item.b, frame=frame)
        out.append((sec_str, item.a_span, item.b_span))
    return tuple(out)


def load_concept_brief(
    name: str,
    *,
    exemplar_count: int = 3,
    concepts_dir: Path | None = None,
    data_cv_dir: Path | None = None,
    bank_cv_dir: Path | None = None,
) -> ConceptBrief:
    """Load a `[concept]` card (`data/edit_concepts/*.toml`) or a contrastive `[vector]` TOML."""
    kind, resolved = resolve_concept_path(
        name, concepts_dir=concepts_dir, data_cv_dir=data_cv_dir, bank_cv_dir=bank_cv_dir
    )
    st = resolved.stat()
    file_stat = (str(resolved), int(st.st_mtime_ns), int(st.st_size))

    if kind == "edit_concept":
        try:
            doc = tomllib.loads(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"{resolved}: invalid TOML syntax: {exc}") from exc
        c = doc.get("concept")
        if not isinstance(c, dict):
            raise ValueError(f"{resolved}: missing required [concept] table")
        intent = str(c.get("intent") or "").strip()
        if not intent:
            raise ValueError(f"{resolved}: concept.intent must be a non-empty string")
        cname = str(c.get("title") or c.get("name") or resolved.stem).strip() or resolved.stem
        notes = str(c.get("notes") or "").strip()
        avoid = str(c.get("avoid") or "").strip()
        t_scope = str(c.get("target_scope") or "").strip() or None
        if t_scope is not None and t_scope not in TARGET_SCOPES:
            raise ValueError(f"{resolved}: invalid target_scope {t_scope!r}; expected one of {TARGET_SCOPES}")
        timing_hint = str(c.get("timing") or "").strip() or None
        if timing_hint is not None and timing_hint not in TIMING_MODES:
            raise ValueError(f"{resolved}: invalid timing {timing_hint!r}; expected one of {TIMING_MODES}")

        raw_examples = doc.get("example") or doc.get("pair") or []
        exemplars: list[tuple[str, str, str]] = []
        if isinstance(raw_examples, list):
            for ex in raw_examples[: max(1, int(exemplar_count))]:
                if isinstance(ex, dict) and str(ex.get("a") or "").strip() and str(ex.get("b") or "").strip():
                    sec = str(ex.get("section") or "description").strip()
                    exemplars.append((sec, str(ex["a"]).strip(), str(ex["b"]).strip()))

        axis_hints: dict[str, Any] = {}
        for k in ("visual_changed", "audio_changed", "preserve_step0_layout", "deforms_ref_silhouette"):
            if k in c and isinstance(c[k], bool):
                axis_hints[k] = c[k]
        mod_secs: list[str] = []
        if axis_hints.get("visual_changed") is True:
            mod_secs.append("detailed_description")
        if axis_hints.get("audio_changed") is True:
            mod_secs.append("overall_soundscape")
        return ConceptBrief(
            stem=resolved.stem,
            source_kind="edit_concept",
            path=resolved,
            file_stat=file_stat,
            title=cname,
            summary=intent,
            a_side="",
            b_side="",
            avoid=avoid,
            notes=notes,
            modified_sections=tuple(mod_secs),
            exemplars=tuple(exemplars),
            target_scope_hint=t_scope,
            timing_hint=timing_hint,
            axis_hints=axis_hints,
        )

    ps = _cv.load_pairs(resolved)
    mod_secs = tuple(_cv.pair_set_differing_sections(ps.pairs, frame=ps.frame))
    exemplars = _sample_exemplars(ps.pairs, frame=ps.frame, count=exemplar_count)
    return ConceptBrief(
        stem=resolved.stem,
        source_kind="control_vector",
        path=resolved,
        file_stat=file_stat,
        title=ps.name,
        summary=ps.quality,
        a_side=ps.a_side,
        b_side=ps.b_side,
        avoid="",
        notes="",
        modified_sections=mod_secs,
        exemplars=exemplars,
        target_scope_hint=None,
        timing_hint=None,
        axis_hints={},
    )


def parse_h3_sections(text: str) -> tuple[str, list[SectionChunk]]:
    """Split an H3 prompt losslessly into `(leading_prefix, chunks)` preserving exact whitespace."""
    matches = list(_SECTION_LINE_RE.finditer(text))
    if not matches:
        return "", [SectionChunk(name="_unsectioned", header_raw="", leading_ws="", body=text, trailing_ws="")]

    leading_prefix = text[: matches[0].start()]
    chunks: list[SectionChunk] = []
    for idx, m in enumerate(matches):
        name = m.group(1)
        header_raw = text[m.start() : m.end()]
        next_start = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        after_colon = text[m.end() : next_start]
        stripped = after_colon.strip()
        if not stripped:
            leading_ws = after_colon
            body = ""
            trailing_ws = ""
        else:
            b0 = after_colon.find(stripped)
            leading_ws = after_colon[:b0]
            body = stripped
            trailing_ws = after_colon[b0 + len(stripped) :]
        chunks.append(
            SectionChunk(
                name=name,
                header_raw=header_raw,
                leading_ws=leading_ws,
                body=body,
                trailing_ws=trailing_ws,
            )
        )
    return leading_prefix, chunks


def reassemble_h3_sections(
    leading_prefix: str,
    chunks: Sequence[SectionChunk],
    bodies: Mapping[str, str],
) -> str:
    """Reassemble sections losslessly; untouched sections remain byte-for-byte identical."""
    parts = [leading_prefix]
    for c in chunks:
        body = bodies.get(c.name, c.body)
        parts.append(f"{c.header_raw}{c.leading_ws}{body}{c.trailing_ws}")
    return "".join(parts)


def resolve_allowed_sections(
    original: str,
    target_scope: str,
    *,
    allow_retention_relax: bool,
    concept_brief: ConceptBrief | None,
    has_edit_intent: bool,
) -> tuple[str, tuple[str, ...]]:
    """Return `(resolved_scope, allowed_section_names_in_prompt_order)`."""
    if target_scope not in TARGET_SCOPES:
        raise ValueError(f"unknown target_scope {target_scope!r}; expected one of {TARGET_SCOPES}")

    _pfx, chunks = parse_h3_sections(original)
    present = [c.name for c in chunks]
    present_set = set(present)

    if present == ["_unsectioned"]:
        resolved_scope = (
            concept_brief.target_scope_hint
            if target_scope == "auto" and concept_brief and concept_brief.target_scope_hint
            else ("scene_only" if target_scope == "auto" else target_scope)
        )
        return resolved_scope, ("_unsectioned",)

    eff_scope = target_scope
    if eff_scope == "auto":
        if concept_brief and concept_brief.target_scope_hint and not has_edit_intent:
            eff_scope = concept_brief.target_scope_hint
        elif concept_brief and concept_brief.modified_sections and not has_edit_intent:
            mods = set(concept_brief.modified_sections)
            if mods <= _AUDIO_SECTIONS:
                eff_scope = "soundscape_only"
            else:
                eff_scope = "scene_and_soundscape"
        else:
            eff_scope = "scene_and_soundscape"

    desc_names = [s for s in ("detailed_description", "integrated_multimodal_description") if s in present_set]
    look_names = [s for s in ("subject_definitions", "summary") if s in present_set]
    sound_names = [s for s in ("overall_soundscape", "non_diegetic_music") if s in present_set]

    allowed: list[str] = []
    if eff_scope == "look_only":
        allowed.extend(look_names)
    elif eff_scope == "description_only":
        allowed.extend(desc_names)
    elif eff_scope == "scene_only":
        allowed.extend(look_names)
        allowed.extend(desc_names)
    elif eff_scope == "soundscape_only":
        allowed.extend(sound_names)
    elif eff_scope == "scene_and_soundscape":
        allowed.extend(look_names)
        allowed.extend(desc_names)
        allowed.extend(sound_names)
    elif eff_scope == "all_sections":
        allowed.extend(s for s in present if s != "retention_analysis")

    if (
        allow_retention_relax
        and "retention_analysis" in present_set
        and eff_scope not in _RETENTION_LOCKED_SCOPES
        and "retention_analysis" not in allowed
    ):
        allowed.append("retention_analysis")

    ordered = tuple(s for s in present if s in set(allowed))
    if not ordered:
        raise ValueError(
            f"target_scope={eff_scope!r} matched no editable sections in original prompt (sections present: {present})"
        )
    return eff_scope, ordered


def _strip_think_and_fence(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        raise ValueError(f"expected str reply, got {type(raw_text).__name__}")
    s = strip_leading_think(
        raw_text,
        strict=True,
        error_cls=ValidationRepairError,
    )
    s = strip_simple_fence(s)
    if not s:
        raise ValidationRepairError("model returned an empty reply")
    return s


def _extract_balanced_json(text: str) -> dict[str, Any]:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        obj = None
    if isinstance(obj, dict):
        return obj

    start = text.find("{")
    if start >= 0:
        depth = 0
        in_str = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        break
                    break
    raise ValidationRepairError(
        "reply must be a single valid JSON object containing 'section_edits'/'edit_lines' and 'axes'"
    )


def _normalize_axes(raw_axes: Any, *, concept_brief: ConceptBrief | None = None) -> dict[str, Any]:
    if not isinstance(raw_axes, Mapping):
        raise ValidationRepairError("JSON reply is missing required 'axes' object")

    def _as_bool(key: str, default: bool) -> bool:
        val = raw_axes.get(key, default)
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.strip().lower()
            if low in ("true", "yes", "1"):
                return True
            if low in ("false", "no", "0"):
                return False
        raise ValidationRepairError(f"axes.{key} must be a boolean, got {val!r}")

    curve_raw = str(raw_axes.get("temporal_curve") or "whole_clip").strip().lower()
    if curve_raw in ("none", "full", "all"):
        curve_raw = "whole_clip"
    if curve_raw not in TEMPORAL_CURVES:
        raise ValidationRepairError(
            f"axes.temporal_curve must be one of {TEMPORAL_CURVES}, got {curve_raw!r}"
        )

    hints = dict(concept_brief.axis_hints) if (concept_brief and concept_brief.axis_hints) else {}
    vis = _as_bool("visual_changed", bool(hints.get("visual_changed", True)))
    aud = _as_bool("audio_changed", bool(hints.get("audio_changed", False)))
    deforms = _as_bool("deforms_ref_silhouette", bool(hints.get("deforms_ref_silhouette", False)))
    pres_step0 = _as_bool("preserve_step0_layout", bool(hints.get("preserve_step0_layout", not deforms)))
    if deforms and pres_step0:
        # Silhouette-deforming edits cannot keep step-0 layout locked while releasing references early.
        pres_step0 = False
    reason = " ".join(str(raw_axes.get("reason") or "").split()).strip()
    return {
        "visual_changed": vis,
        "audio_changed": aud,
        "preserve_step0_layout": pres_step0,
        "deforms_ref_silhouette": deforms,
        "temporal_curve": curve_raw,
        "reason": reason,
    }


def parse_auto_edit_json(raw_text: str, *, concept_brief: ConceptBrief | None = None) -> dict[str, Any]:
    """Parse and normalize `{section_edits | edit_lines, axes}` from a JSON `heylook` reply."""
    cleaned = _strip_think_and_fence(raw_text)
    obj = _extract_balanced_json(cleaned)
    axes = _normalize_axes(obj.get("axes"), concept_brief=concept_brief)
    return {"obj": obj, "axes": axes}


_MD_CONTAINER_RE = re.compile(r"^#{1,4}\s*section_edits\s*:?\s*$", re.IGNORECASE)
_MD_EDIT_LINES_RE = re.compile(r"^#{1,4}\s*edit_lines\s*:?\s*$", re.IGNORECASE)
_MD_AXES_RE = re.compile(r"^#{1,4}\s*axes\s*:?\s*$", re.IGNORECASE)
_MD_SECTION_RE = re.compile(
    r"^#{1,4}\s*(?:section\s*:\s*(?P<named>[a-zA-Z0-9_ :]+?)|"
    r"(?P<bare>subject_definitions|summary|retention_analysis|detailed_description|"
    r"integrated_multimodal_description|overall_soundscape|non_diegetic_music|_unsectioned))\s*:?\s*$",
    re.IGNORECASE,
)


def _parse_markdown_axes_block(lines: Sequence[str]) -> dict[str, Any]:
    axes: dict[str, Any] = {}
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        s = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", s).strip()
        if ":" not in s:
            continue
        raw_k, raw_v = s.split(":", 1)
        key = raw_k.strip().strip("`*_ ").lower()
        val_s = raw_v.strip()
        if len(val_s) >= 2 and val_s[0] == val_s[-1] and val_s[0] in ("`", '"', "'"):
            val_s = val_s[1:-1].strip()
        if key in ("visual_changed", "audio_changed", "preserve_step0_layout", "deforms_ref_silhouette"):
            low = val_s.lower()
            if low in ("true", "yes", "1"):
                axes[key] = True
            elif low in ("false", "no", "0"):
                axes[key] = False
            else:
                axes[key] = val_s
        elif key in ("temporal_curve", "reason"):
            axes[key] = val_s
    return axes


def _extract_markdown_reply(text: str) -> dict[str, Any] | None:
    """Parse `## section: <name>` / `## edit_lines` + `## axes` Markdown blocks, or return `None`."""
    section_edits: dict[str, str] = {}
    edit_lines: list[str] = []
    axes_lines: list[str] = []
    cur_kind: str | None = None
    cur_name: str = ""
    cur_buf: list[str] = []
    saw_heading = False

    def _flush() -> None:
        nonlocal cur_kind, cur_name, cur_buf
        if cur_kind == "section" and cur_name:
            body = "\n".join(cur_buf).strip()
            if body:
                section_edits[cur_name] = body
        elif cur_kind == "edit_lines":
            for ln in cur_buf:
                cln = _clean_edit_line(ln)
                if cln:
                    edit_lines.append(cln)
        elif cur_kind == "axes":
            axes_lines.extend(cur_buf)
        cur_kind = None
        cur_name = ""
        cur_buf = []

    for line in text.splitlines():
        st = line.strip()
        if _MD_CONTAINER_RE.match(st):
            _flush()
            saw_heading = True
            continue
        if _MD_EDIT_LINES_RE.match(st):
            _flush()
            saw_heading = True
            cur_kind = "edit_lines"
            continue
        if _MD_AXES_RE.match(st):
            _flush()
            saw_heading = True
            cur_kind = "axes"
            continue
        msec = _MD_SECTION_RE.match(st)
        if msec:
            _flush()
            saw_heading = True
            cur_kind = "section"
            cur_name = (msec.group("named") or msec.group("bare") or "").strip()
            continue
        if cur_kind is not None:
            cur_buf.append(line)

    _flush()
    if not saw_heading:
        return None
    obj: dict[str, Any] = {}
    if section_edits:
        obj["section_edits"] = section_edits
    if edit_lines:
        obj["edit_lines"] = edit_lines
    if axes_lines:
        obj["axes"] = _parse_markdown_axes_block(axes_lines)
    return obj


def parse_auto_edit_reply(raw_text: str, *, concept_brief: ConceptBrief | None = None) -> dict[str, Any]:
    """Parse Markdown (`## section:` / `## edit_lines` + `## axes`) or JSON `{..., axes}` from `heylook`."""
    cleaned = _strip_think_and_fence(raw_text)
    if cleaned.lstrip().startswith("{"):
        obj = _extract_balanced_json(cleaned)
        axes = _normalize_axes(obj.get("axes"), concept_brief=concept_brief)
        return {"obj": obj, "axes": axes}
    md_obj = _extract_markdown_reply(cleaned)
    if md_obj is not None:
        if "axes" not in md_obj:
            raise ValidationRepairError("reply is missing required '## axes' block")
        axes = _normalize_axes(md_obj.get("axes"), concept_brief=concept_brief)
        return {"obj": md_obj, "axes": axes}
    if "{" in cleaned and "}" in cleaned:
        obj = _extract_balanced_json(cleaned)
        axes = _normalize_axes(obj.get("axes"), concept_brief=concept_brief)
        return {"obj": obj, "axes": axes}
    raise ValidationRepairError(
        "reply must contain Markdown '## section: <name>' (or '## edit_lines') and '## axes' blocks"
    )


def _resolve_section_key(raw_key: str, original: str, present_names: set[str]) -> str:
    k = str(raw_key or "").strip().rstrip(":").strip().lower()
    if present_names == {"_unsectioned"}:
        if k in _UNSECTIONED_ALIASES:
            return "_unsectioned"
        raise ValidationRepairError(
            f"section {raw_key!r} does not exist in unsectioned prompt; use key '_unsectioned'"
        )
    if k == "description":
        resolved = _pe.resolve_section_name(original, "description")
        if resolved in present_names:
            return resolved
        raise ValidationRepairError(
            f"section {raw_key!r} does not exist in original prompt; valid sections are {sorted(present_names)}"
        )
    mapped = _SECTION_ALIAS_MAP.get(k, k)
    if mapped in present_names:
        return mapped
    raise ValidationRepairError(
        f"section {raw_key!r} does not exist in original prompt; valid sections are {sorted(present_names)}"
    )


def _strip_redundant_section_header(body: str, sec_name: str) -> str:
    s = str(body or "").strip()
    if sec_name != "_unsectioned":
        m = re.match(rf"^\s*{re.escape(sec_name)}\s*:\s*", s, flags=re.IGNORECASE)
        if m:
            s = s[m.end() :].strip()
    return s


def _validate_modified_section_invariants(
    sec_name: str,
    orig_body: str,
    new_body: str,
    *,
    allow_audio_retention_edit: bool,
) -> None:
    if not new_body.strip():
        raise ValidationRepairError(f"section {sec_name!r} was rewritten to an empty string")

    # 1. Exact ordered <d>...</d> dialogue spans
    orig_dlg = _DIALOGUE_SPAN_RE.findall(orig_body)
    new_dlg = _DIALOGUE_SPAN_RE.findall(new_body)
    if orig_dlg != new_dlg:
        raise ValidationRepairError(
            f"section {sec_name!r} altered spoken dialogue <d>...</d>: expected {orig_dlg!r}, got {new_dlg!r}"
        )

    # 2. Exact ordered [Shot N] headers
    orig_shots = _SHOT_HEADER_RE.findall(orig_body)
    new_shots = _SHOT_HEADER_RE.findall(new_body)
    if orig_shots != new_shots:
        raise ValidationRepairError(
            f"section {sec_name!r} altered [Shot N] headers: expected {orig_shots!r}, got {new_shots!r}"
        )

    # 3. Exact ordered (S1)/(S2) speaker IDs
    orig_spk = _spans.SPEAKER_RE.findall(orig_body)
    new_spk = _spans.SPEAKER_RE.findall(new_body)
    if orig_spk != new_spk:
        raise ValidationRepairError(
            f"section {sec_name!r} altered speaker tags: expected {orig_spk!r}, got {new_spk!r}"
        )

    # 4. Media/subject tag set preservation (<Subject N>, <Picture N>, <Video N>, <Audio N>):
    # Never invent nonexistent tags or drop bound subjects/media; allow natural repeated mentions
    # of existing <Subject N> tags in prose sections (summary / detailed_description).
    orig_tag_set = set(_MEDIA_REF_TAG_RE.findall(orig_body))
    new_tag_set = set(_MEDIA_REF_TAG_RE.findall(new_body))
    invented = sorted(new_tag_set - orig_tag_set)
    if invented:
        raise ValidationRepairError(
            f"section {sec_name!r} invented media/subject tag(s): {invented} (allowed: {sorted(orig_tag_set)})"
        )
    if sec_name in ("subject_definitions", "retention_analysis"):
        missing = sorted(orig_tag_set - new_tag_set)
    else:
        # In narrative sections, every <Subject N> / <Video N> / <Audio N> must remain present,
        # while a <Picture N> reference tied to a replaced wardrobe phrase may be omitted.
        required = {t for t in orig_tag_set if not t.startswith("<Picture ")}
        missing = sorted(required - new_tag_set)
    if missing:
        raise ValidationRepairError(
            f"section {sec_name!r} dropped required media/subject tag(s): {missing}"
        )

    # 4b. Exact ordered <|...|> control tags (<|caption_start|>, <|lyrics_start|>, <|cutoff|>, etc.)
    orig_spec = _SPECIAL_TOKEN_RE.findall(orig_body)
    new_spec = _SPECIAL_TOKEN_RE.findall(new_body)
    if orig_spec != new_spec:
        raise ValidationRepairError(
            f"section {sec_name!r} altered special tokens: expected {orig_spec!r}, got {new_spec!r}"
        )

    # 5. Summary leading [task] bracket
    if sec_name == "summary":
        m_o = _TASK_BRACKET_RE.match(orig_body)
        if m_o is not None:
            want = m_o.group(1)
            m_n = _TASK_BRACKET_RE.match(new_body)
            if m_n is None or m_n.group(1) != want:
                raise ValidationRepairError(
                    f"summary must preserve leading task bracket {want!r} verbatim"
                )

    # 6. Retention analysis anchor prefixes, <Audio N> protection, and valid modes
    if sec_name == "retention_analysis":
        orig_lines = [ln.strip() for ln in orig_body.splitlines() if _RETENTION_LINE_RE.match(ln.strip())]
        new_lines = [ln.strip() for ln in new_body.splitlines() if _RETENTION_LINE_RE.match(ln.strip())]
        if len(orig_lines) != len(new_lines):
            raise ValidationRepairError(
                f"retention_analysis line count changed ({len(orig_lines)} -> {len(new_lines)})"
            )
        for o_ln, n_ln in zip(orig_lines, new_lines):
            mo = _RETENTION_LINE_RE.match(o_ln)
            mn = _RETENTION_LINE_RE.match(n_ln)
            assert mo is not None and mn is not None
            if mo.group(1).strip() != mn.group(1).strip():
                raise ValidationRepairError(
                    f"retention_analysis changed anchor prefix {mo.group(1).strip()!r} -> {mn.group(1).strip()!r}"
                )
            if mo.group(2) == "Audio" and not allow_audio_retention_edit and o_ln != n_ln:
                raise ValidationRepairError(
                    f"retention_analysis modified <Audio N> line {o_ln!r}; <Audio N> retention must stay untouched"
                )
            if mn.group(3) not in _RETENTION_MODES:
                raise ValidationRepairError(
                    f"retention_analysis used invalid retention mode {mn.group(3)!r}; "
                    f"expected one of {sorted(_RETENTION_MODES)}"
                )


def _summarize_section_diffs(
    chunks: Sequence[SectionChunk],
    orig_bodies: Mapping[str, str],
    new_bodies: Mapping[str, str],
) -> tuple[list[str], list[str], int, int]:
    """Return `(changed_sections, diff_lines, orig_words, edit_words)`."""
    changed: list[str] = []
    diff_lines: list[str] = []
    orig_w = 0
    edit_w = 0
    for c in chunks:
        ob = orig_bodies[c.name]
        nb = new_bodies[c.name]
        ow = len(ob.split())
        nw = len(nb.split())
        orig_w += ow
        edit_w += nw
        if ob != nb:
            changed.append(c.name)
            diff_lines.append(f"{c.name}: ({ow} -> {nw} words) {ob!r} -> {nb!r}")
    return changed, diff_lines, orig_w, edit_w


def apply_section_edits_validated(
    original: str,
    raw_reply: str,
    *,
    allowed_sections: Sequence[str],
    allow_audio_retention_edit: bool,
    concept_brief: ConceptBrief | None = None,
) -> dict[str, Any]:
    """Validate `section_edits` + `axes` (Markdown or JSON), copy locked sections byte-for-byte, and return result dict."""
    parsed = parse_auto_edit_reply(raw_reply, concept_brief=concept_brief)
    obj = parsed["obj"]
    axes = parsed["axes"]
    raw_edits = obj.get("section_edits")
    if not isinstance(raw_edits, Mapping) or not raw_edits:
        raise ValidationRepairError("reply must include at least one changed '## section: <name>' block")

    leading, chunks = parse_h3_sections(original)
    present_names = {c.name for c in chunks}
    allowed_set = set(allowed_sections)
    orig_bodies = {c.name: c.body for c in chunks}
    new_bodies = dict(orig_bodies)

    reverted_locked: list[str] = []
    for raw_key, raw_val in raw_edits.items():
        if not isinstance(raw_val, str):
            raise ValidationRepairError(f"section_edits[{raw_key!r}] must be a string")
        sec_name = _resolve_section_key(str(raw_key), original, present_names)
        cleaned_body = _strip_redundant_section_header(raw_val, sec_name)
        if sec_name not in allowed_set:
            if cleaned_body != orig_bodies[sec_name]:
                reverted_locked.append(sec_name)
            continue
        if cleaned_body == orig_bodies[sec_name]:
            continue
        _validate_modified_section_invariants(
            sec_name,
            orig_bodies[sec_name],
            cleaned_body,
            allow_audio_retention_edit=allow_audio_retention_edit,
        )
        new_bodies[sec_name] = cleaned_body

    changed_sections, diff_lines, orig_w, edit_w = _summarize_section_diffs(chunks, orig_bodies, new_bodies)
    if not changed_sections:
        if reverted_locked:
            raise ValidationRepairError(
                f"only locked section(s) {reverted_locked} were changed; edit inside allowed sections {list(allowed_sections)}"
            )
        raise ValidationRepairError("section_edits produced no changes compared to original prompt")

    edited_prompt = reassemble_h3_sections(leading, chunks, new_bodies)
    return {
        "edited_prompt": edited_prompt,
        "axes": axes,
        "changed_sections": tuple(changed_sections),
        "edit_lines_text": "\n".join(diff_lines),
        "reverted_locked": tuple(reverted_locked),
        "orig_words": orig_w,
        "edit_words": edit_w,
    }


def _clean_edit_line(raw: str) -> str:
    s = str(raw or "").strip()
    s = re.sub(r"^(?:[-*•]+|\d+[.)])\s+", "", s).strip()
    return s


def _section_at_offset(original: str, offset: int) -> str:
    matches = list(_SECTION_LINE_RE.finditer(original))
    if not matches:
        return "_unsectioned"
    cur = "_unsectioned"
    for m in matches:
        if m.start() <= offset:
            cur = m.group(1)
        else:
            break
    return cur


def apply_edit_lines_validated(
    original: str,
    raw_reply: str,
    *,
    allowed_sections: Sequence[str],
    allow_audio_retention_edit: bool,
    concept_brief: ConceptBrief | None = None,
) -> dict[str, Any]:
    """Validate `edit_lines` + `axes` (Markdown or JSON) through `h3_prompt_edit.apply_edits` with strict scope guards."""
    parsed = parse_auto_edit_reply(raw_reply, concept_brief=concept_brief)
    obj = parsed["obj"]
    axes = parsed["axes"]
    raw_lines = obj.get("edit_lines")
    if isinstance(raw_lines, list):
        cleaned = [_clean_edit_line(ln) for ln in raw_lines if _clean_edit_line(ln)]
    elif isinstance(raw_lines, str):
        cleaned = [_clean_edit_line(ln) for ln in raw_lines.splitlines() if _clean_edit_line(ln)]
    else:
        raise ValidationRepairError("reply must include a non-empty '## edit_lines' block of 'old -> new' lines")

    if not cleaned:
        raise ValidationRepairError("edit_lines list is empty; emit at least one 'old -> new' line")

    leading, chunks = parse_h3_sections(original)
    present_names = {c.name for c in chunks}
    allowed_set = set(allowed_sections)

    for line in cleaned:
        _pfx, sec_name, body = _pe.parse_section_prefix(line)
        try:
            old_part, _new_part = _pe.split_pole_pair(body)
        except ValueError as exc:
            raise ValidationRepairError(str(exc)) from exc
        if sec_name is not None:
            if present_names == {"_unsectioned"}:
                raise ValidationRepairError(
                    f"edit {line!r} specifies section {sec_name!r}, but original prompt has no section headers"
                )
            resolved_sec = _pe.resolve_section_name(original, sec_name)
            if resolved_sec not in present_names:
                raise ValidationRepairError(
                    f"edit {line!r} targets missing section {resolved_sec!r}; valid sections are {sorted(present_names)}"
                )
            if resolved_sec not in allowed_set:
                raise ValidationRepairError(
                    f"edit {line!r} targets locked section {resolved_sec!r}; allowed sections are {list(allowed_sections)}"
                )
        elif present_names != {"_unsectioned"} and old_part and original.count(old_part) == 1:
            idx = original.index(old_part)
            hit_sec = _section_at_offset(original, idx)
            if hit_sec not in allowed_set:
                raise ValidationRepairError(
                    f"edit {line!r} hits locked section {hit_sec!r}; allowed sections are {list(allowed_sections)}"
                )

    try:
        edited_prompt, _records = _pe.apply_edits(original, "\n".join(cleaned))
    except ValueError as exc:
        raise ValidationRepairError(str(exc)) from exc

    if edited_prompt.strip() == original.strip():
        raise ValidationRepairError("edit_lines produced no changes compared to original prompt")

    _lead2, edited_chunks = parse_h3_sections(edited_prompt)
    orig_bodies = {c.name: c.body for c in chunks}
    new_bodies = {c.name: c.body for c in edited_chunks}
    for c in chunks:
        if orig_bodies[c.name] != new_bodies[c.name]:
            if c.name not in allowed_set:
                raise ValidationRepairError(
                    f"edit modified locked section {c.name!r}; allowed sections are {list(allowed_sections)}"
                )
            _validate_modified_section_invariants(
                c.name,
                orig_bodies[c.name],
                new_bodies[c.name],
                allow_audio_retention_edit=allow_audio_retention_edit,
            )

    changed_sections, _diff_lines, orig_w, edit_w = _summarize_section_diffs(chunks, orig_bodies, new_bodies)
    return {
        "edited_prompt": edited_prompt,
        "axes": axes,
        "changed_sections": tuple(changed_sections),
        "edit_lines_text": "\n".join(cleaned),
        "reverted_locked": (),
        "orig_words": orig_w,
        "edit_words": edit_w,
    }


def compile_edit_plan(
    *,
    axes: Mapping[str, Any],
    changed_sections: Sequence[str],
    take_mode: str,
    timing: str,
    has_references_or_ref2va: bool,
    is_sectioned: bool,
    concept_brief: ConceptBrief | None = None,
    has_synthetic_video: bool = False,
) -> EditPlan:
    """Compile validated 4-axis classification + user `take_mode`/`timing` into `EditPlan`."""
    if take_mode not in TAKE_MODES:
        raise ValueError(f"unknown take_mode {take_mode!r}; expected one of {TAKE_MODES}")
    if timing not in TIMING_MODES:
        raise ValueError(f"unknown timing {timing!r}; expected one of {TIMING_MODES}")

    changed_set = set(changed_sections)
    if is_sectioned:
        visual_changed = bool(changed_set & _VISUAL_SECTIONS)
        audio_changed = bool(changed_set & _AUDIO_SECTIONS)
    else:
        visual_changed = bool(axes.get("visual_changed", True))
        audio_changed = bool(axes.get("audio_changed", False))

    deforms = bool(axes.get("deforms_ref_silhouette", False))
    preserve_step0 = bool(axes.get("preserve_step0_layout", not deforms))
    reason = str(axes.get("reason") or "").strip()

    eff_timing = timing
    if eff_timing == "auto":
        if concept_brief and concept_brief.timing_hint and concept_brief.timing_hint != "auto":
            eff_timing = concept_brief.timing_hint
        else:
            eff_timing = str(axes.get("temporal_curve") or "whole_clip")
    if eff_timing not in TEMPORAL_CURVES:
        eff_timing = "whole_clip"

    ref_end_percent = 0.33 if (has_references_or_ref2va and deforms) else 1.0
    video_end_percent = 0.33 if has_synthetic_video else 1.0

    if take_mode == "manual_widgets":
        return EditPlan(
            first_step=0,
            last_step=1000,
            streams="both",
            audio_scale=1.0,
            ref_end_percent=ref_end_percent,
            temporal_curve=eff_timing,
            force_scale=None,
            manual_widgets=True,
            visual_changed=visual_changed,
            audio_changed=audio_changed,
            preserve_step0_layout=preserve_step0,
            deforms_ref_silhouette=deforms,
            reason=reason or "manual widgets override",
            video_end_percent=video_end_percent,
        )

    if take_mode == "fast_1x":
        return EditPlan(
            first_step=0,
            last_step=3,
            streams="both",
            audio_scale=1.0,
            ref_end_percent=ref_end_percent,
            temporal_curve="whole_clip",
            force_scale=1.0,
            manual_widgets=False,
            visual_changed=visual_changed,
            audio_changed=audio_changed,
            preserve_step0_layout=False,
            deforms_ref_silhouette=deforms,
            reason=reason or "fast 1x single-pass rewrite",
            video_end_percent=video_end_percent,
        )

    if not visual_changed and audio_changed:
        streams = "audio_only"
        last_step = 4
    else:
        streams = "independent"
        last_step = 3

    auto_fast_1x = False
    if take_mode == "lock_take":
        first_step = 2 if (streams == "audio_only" and not has_references_or_ref2va) else 1
    elif take_mode == "allow_reshoot":
        first_step = 0
    else:  # "auto"
        if deforms or not preserve_step0:
            first_step = 0
            # Whole-clip visual overhauls (setting/pose/wardrobe/medium) run cleanly in 1 pass
            # when unmasked (EditGuider transparently falls back to 2-pass first_step=0 if a spatial mask is wired).
            if visual_changed and eff_timing == "whole_clip":
                auto_fast_1x = True
        elif streams == "audio_only" and not has_references_or_ref2va:
            first_step = 2
        else:
            first_step = 1

    return EditPlan(
        first_step=first_step,
        last_step=last_step,
        streams=streams,
        audio_scale=1.0,
        ref_end_percent=ref_end_percent,
        temporal_curve=eff_timing,
        force_scale=None,
        manual_widgets=False,
        visual_changed=visual_changed,
        audio_changed=audio_changed,
        preserve_step0_layout=preserve_step0,
        deforms_ref_silhouette=deforms,
        reason=reason,
        auto_fast_1x=auto_fast_1x,
        video_end_percent=video_end_percent,
    )


_INTERNAL_NOTE_CLAUSE_RE = re.compile(
    r"^(?:category\s*=|pair\s+|replaced(?:\s+cleanly)?\s+by\s+|stack(?:able)?\s+with\s+)",
    re.IGNORECASE,
)
_PRESET_NOTE_PREFIX_RE = re.compile(r"^1x\s+prompt\s+preset\s*[—–-]\s*", re.IGNORECASE)
_IMAGE_AUDIO_SKIP_SECTIONS = frozenset({"overall_soundscape", "non_diegetic_music", "soundscape", "music", "audio"})


def clean_concept_notes(notes: str) -> str:
    """Strip internal catalog/pairing metadata from concept notes while preserving actionable cues."""
    kept: list[str] = []
    for chunk in str(notes or "").split(";"):
        part = chunk.strip()
        if not part or _INTERNAL_NOTE_CLAUSE_RE.match(part):
            continue
        part = _PRESET_NOTE_PREFIX_RE.sub("", part).strip()
        if part:
            kept.append(part)
    return "; ".join(kept)


def format_concept_brief_block(
    concept_brief: ConceptBrief,
    *,
    mode: str = "fresh",
    native_format: bool = True,
    reference_label: str = "<Picture N>",
) -> str:
    """Format a `ConceptBrief` consistently across `fresh` video, `edit` (2x), and `image` modes.

    `reference_label` names attached pictures in `image` mode, for an expander whose prompts do not
    use `<Picture N>` labels (Ideogram numbers its reference images instead).
    """
    eff_mode = (mode or "fresh").strip().lower()
    if eff_mode not in ("fresh", "edit", "image"):
        raise ValueError(f"unknown concept formatting mode {mode!r}; expected 'fresh', 'edit', or 'image'")

    notes_clean = clean_concept_notes(concept_brief.notes)
    display_title = (
        concept_brief.title.replace("_", " ").strip()
        if ("_" in concept_brief.title and " " not in concept_brief.title)
        else concept_brief.title
    )
    c_lines: list[str] = [f"MANDATORY CREATIVE CONCEPT ({display_title}): {concept_brief.summary}"]

    if eff_mode == "image":
        c_lines.append(
            "Translate this concept thoroughly into the finished single still frame (lighting, atmosphere, "
            "setting, wardrobe, materials, and visual styling), overriding contradicting baseline defaults "
            f"while keeping the user's subjects and any attached {reference_label} identities intact."
        )
        if concept_brief.a_side and concept_brief.b_side:
            c_lines.append(f"Target visual state: {concept_brief.b_side}")
    elif eff_mode == "fresh":
        c_lines.append(
            "Apply this concept thoroughly across the scene — visibly transforming setting, lighting, "
            "atmosphere, wardrobe, action, and matching soundscape (overriding contradicting baseline "
            "details) while keeping the user's subjects and attached references intact."
        )
        if concept_brief.a_side and concept_brief.b_side:
            c_lines.append(f"Target state: {concept_brief.b_side}")
    else:  # "edit"
        c_lines.append(
            "Apply this concept thoroughly across allowed sections (replacing contradicting lighting, "
            "setting, wardrobe, action, atmosphere, and soundscape details while keeping user subjects "
            "and <Picture N>/<Subject N> identities intact)."
        )
        if concept_brief.a_side and concept_brief.b_side:
            c_lines.append(f"Transition: {concept_brief.a_side} -> {concept_brief.b_side}")

    if notes_clean:
        c_lines.append(f"Notes: {notes_clean}")
    if concept_brief.avoid:
        c_lines.append(f"Avoid: {concept_brief.avoid}")

    if eff_mode == "edit":
        if concept_brief.axis_hints:
            hint_parts = [f"{k}={json.dumps(concept_brief.axis_hints[k])}" for k in sorted(concept_brief.axis_hints)]
            c_lines.append(
                "Concept default axis hints (advisory tie-breaker only — override whenever the concept or "
                "edit instruction changes pose, setting, attire, medium, or silhouette): "
                + ", ".join(hint_parts)
            )
            if concept_brief.axis_hints.get("deforms_ref_silhouette") is True:
                c_lines.append(
                    "Silhouette/medium overhaul active: boldly rewrite contradicting setting, pose, "
                    "wardrobe, lighting, props, and (when a non-photographic medium is requested) "
                    "surface materials and motion cadence across allowed visual sections while keeping "
                    "<Picture N> facial identity."
                )
            elif concept_brief.axis_hints.get("preserve_step0_layout") is False:
                c_lines.append(
                    "Scene/pose/wardrobe overhaul active: boldly rewrite contradicting setting, pose, "
                    "wardrobe, lighting, props, and soundscape across allowed sections while keeping "
                    "<Picture N> facial identity."
                )
        if concept_brief.timing_hint and concept_brief.timing_hint != "auto":
            c_lines.append(f"Concept default temporal_curve: {concept_brief.timing_hint}")
        if concept_brief.exemplars:
            c_lines.append("Reference examples:")
            for idx, (sec, a_ex, b_ex) in enumerate(concept_brief.exemplars, start=1):
                c_lines.append(f"  Example {idx} [{sec}]: {a_ex!r} -> {b_ex!r}")
        return "\n".join(c_lines)

    # Fresh video or still image authoring: retain both >=25w flavor examples and <25w sensory cues
    # (labeled explicitly so short cues expand richly rather than priming stubby drafts).
    if eff_mode == "fresh" and concept_brief.axis_hints and concept_brief.axis_hints.get("deforms_ref_silhouette") is True:
        if native_format:
            c_lines.append("Note: this concept substantially alters medium, age, or silhouette.")
        else:
            c_lines.append(
                "Note: this concept substantially alters medium, age, or silhouette (set deforms_ref_silhouette: true)."
            )

    filtered_ex = [
        (sec, a_ex, b_ex)
        for sec, a_ex, b_ex in (concept_brief.exemplars or ())
        if str(b_ex).strip()
        and not (eff_mode == "image" and str(sec or "").strip().lower() in _IMAGE_AUDIO_SKIP_SECTIONS)
    ]
    long_exemplars = [(sec, b_ex) for sec, _a_ex, b_ex in filtered_ex if len(str(b_ex).split()) >= 25]
    short_cues = [(sec, b_ex) for sec, _a_ex, b_ex in filtered_ex if len(str(b_ex).split()) < 25]
    if long_exemplars:
        c_lines.append("Concept visual examples:" if eff_mode == "image" else "Concept flavor examples:")
        for idx, (sec, b_ex) in enumerate(long_exemplars, start=1):
            c_lines.append(f"  Example {idx} [{sec}]: {b_ex!r}")
    if short_cues:
        if eff_mode == "image":
            c_lines.append(
                "Concept visual cues (expand naturally into cohesive single-frame prose — do NOT copy as a short fragment):"
            )
        else:
            c_lines.append(
                "Concept visual/action cues (weave into full multi-sentence cinematic prose — do NOT copy as a short stub):"
            )
        for idx, (sec, b_ex) in enumerate(short_cues, start=1):
            c_lines.append(f"  Cue {idx} [{sec}]: {b_ex!r}")
    return "\n".join(c_lines)


def build_auto_edit_user_prompt(
    *,
    original: str,
    allowed_sections: Sequence[str],
    allow_retention_relax: bool,
    rewrite_mode: str,
    concept_brief: ConceptBrief | None,
    edit_intent: str,
    has_images: bool,
) -> str:
    """Assemble the APC-friendly user turn (`Original prompt` first, then concept/intent)."""
    _lead, chunks = parse_h3_sections(original)
    present = [c.name for c in chunks]
    parts: list[str] = [
        "Original prompt:\n<<<\n" + original + "\n>>>",
        f"Present sections in original: {', '.join(present)}",
        f"Allowed sections to edit: {', '.join(allowed_sections)}",
        f"Retention relaxation allowed: {'yes' if ('retention_analysis' in allowed_sections and allow_retention_relax) else 'no'}",
    ]
    if has_images:
        parts.append("Reference images attached: inspect <Picture 1>.. accurately for retained vs. replaced details.")

    if concept_brief is not None:
        parts.append(format_concept_brief_block(concept_brief, mode="edit"))

    intent_clean = (edit_intent or "").strip()
    if intent_clean:
        parts.append(f"User edit instruction:\n{intent_clean}")

    if rewrite_mode == "section_edits":
        parts.append(
            "Task: Return ONLY Markdown `## section: <exact_section_name>` blocks for changed allowed sections "
            "followed by `## axes`, keeping all tags, dialogue <d>...</d>, speaker IDs, and [Shot N] headers verbatim."
        )
    else:
        parts.append(
            "Task: Return ONLY a Markdown `## edit_lines` bullet list (`- <section_prefix>: <old> -> <new>`) "
            "followed by `## axes`. Each line must match an exact unique phrase inside an allowed section of original."
        )
    return "\n\n".join(parts)


def build_fresh_prompt_user_prompt(
    *,
    concept_brief: ConceptBrief | None,
    edit_intent: str,
    n_images: int,
    resolved_mode: str | None = None,
    manifest: _pc.MediaManifest | None = None,
    length: int = 141,
    native_format: bool = True,
) -> str:
    """Assemble the user turn for direct fresh H3 prompt generation across all H3 modes."""
    eff_mode = (
        resolved_mode
        if resolved_mode is not None
        else ("ref2va" if (n_images > 0 or (manifest is not None and manifest.has_any)) else "t2va")
    )
    eff_manifest = manifest if manifest is not None else _pc.describe_references(n_extra_images=n_images)
    parts: list[str] = []

    snapped = _rules.snap_length(max(5, int(length)))
    dur_s = _rules.duration_of(snapped)
    if eff_mode == "fl2va":
        pacing_note = (
            f"Target duration: {dur_s:.2f}s ({snapped} frames) — bridge cleanly from start frame to end "
            "frame in one continuous [Shot 1] (or add a justified cut only if the transition clearly "
            "calls for it); never write meta-duration filler like 'across the six-second take'."
        )
    elif dur_s >= 7.5:
        pacing_note = (
            f"Target duration: {dur_s:.2f}s ({snapped} frames) — structure 2-3 concrete cinematic shots "
            "([Shot 1] establishing action/dialogue -> [Shot 2] close-up reaction/payoff) with real motion "
            "unless the user explicitly asks for a single unbroken shot; never write meta-duration filler "
            "like 'across the six-second take'."
        )
    else:
        pacing_note = (
            f"Target duration: {dur_s:.2f}s ({snapped} frames) — concrete continuous action and camera "
            "motion in one unbroken [Shot 1] unless the user asks for a cut, with at most one short spoken "
            "line unless the user supplies the words; never write meta-duration filler like 'across the "
            "six-second take'."
        )

    if eff_mode == "ref2va":
        lines = [
            "Target format: Reference-conditioned video with audio (6 required sections).",
            pacing_note,
        ]
        if eff_manifest.summary_lines:
            lines.append("Attached media references in exact order:")
            lines.extend(
                ln.replace("; released at 0.33", "") for ln in eff_manifest.summary_lines
            )
        if eff_manifest.pictures:
            subjs = ", ".join(f"<Subject {i}>" for i in range(1, eff_manifest.n_pictures + 1))
            lines.append(
                f"Bind {', '.join(eff_manifest.pictures)} to {subjs} in subject_definitions; "
                "inspect every attached image carefully for facial identity, hair, and features."
            )
        if eff_manifest.audios:
            lines.append(
                "In retention_analysis, give every <Audio N> an audio retention marker "
                "(fully_copy/partially_copy/reference/weak_reference) with NO '(appears in ...)' shot scope, "
                "and never write speaker IDs (Sx) inside retention_analysis."
            )
        parts.append("\n".join(lines))
    elif eff_mode in _pc.KEYFRAME_BASE_MODES:
        mode_label = {
            "fl2va": "First-and-last-frame video with audio",
            "i2va": "First-frame-conditioned video with audio",
            "l2va": "Last-frame-conditioned video with audio",
        }.get(eff_mode, "Keyframe-conditioned video with audio")
        kf_note = (
            "Bare `Picture 1` (0.00s start) and bare `Picture 2` (end) ONLY — never `<Picture 1>`!"
            if eff_mode == "fl2va"
            else (
                "Start anchored on `<Picture 1>` at 0.00s."
                if eff_mode == "i2va"
                else "End converging onto `<Picture 1>` at the final beat."
            )
        )
        parts.append(
            f"Target format: {mode_label} (3 required sections; duration {dur_s:.2f}s / {snapped} frames; "
            f"do not write a leading alignment header line — begin directly with integrated_multimodal_description:).\n{kf_note}\n{pacing_note}"
        )
    elif eff_mode == "single_frame":
        pic_note = (
            f" Attached pictures: {', '.join(eff_manifest.pictures)}."
            if eff_manifest.pictures
            else ""
        )
        parts.append(
            f"Target format: Single-frame still image (sectionless visual prose only; zero soundscape/music sections).{pic_note}"
        )
    else:
        if n_images > 0:
            parts.append(
                "Target format: Text-to-video with audio (3 required sections). "
                "Visual reference image(s) are attached for your inspection only — the video generator will NOT receive them. "
                "Draw visual details, subject appearance, lighting, setting, or style from the attached image(s) as fits the user's request, "
                "and write a completely self-contained text-to-video prompt describing every visible detail in words "
                "(do NOT use `<Picture N>` tags or refer to 'the attached image').\n"
                f"{pacing_note}"
            )
        else:
            parts.append(
                f"Target format: Text-to-video with audio (3 required sections; no reference images attached).\n{pacing_note}"
            )

    if concept_brief is not None:
        parts.append(
            format_concept_brief_block(
                concept_brief,
                mode="image" if eff_mode == "single_frame" else "fresh",
                native_format=native_format,
            )
        )

    intent_clean = (edit_intent or "").strip()
    if intent_clean:
        parts.append(f"User scene instruction:\n{intent_clean}")

    if native_format:
        if eff_mode == "ref2va":
            parts.append(
                "Task: Return ONLY the 6 plain-text sections in order: "
                "subject_definitions:, summary:, retention_analysis:, detailed_description:, "
                "overall_soundscape:, non_diegetic_music: (no markdown fences, no commentary). "
                "If anyone speaks via <d>[English] ...</d>, bind <Subject N> (S1) earlier in the shot."
            )
        elif eff_mode == "single_frame":
            parts.append(
                "Task: Return ONLY a single continuous plain-text visual paragraph "
                "(no section headers, no markdown fences, no commentary)."
            )
        else:
            parts.append(
                "Task: Return ONLY the 3 plain-text sections in order: "
                "integrated_multimodal_description:, overall_soundscape:, non_diegetic_music: "
                "(no leading alignment line, no markdown fences, no commentary)."
            )
    elif eff_mode == "ref2va":
        parts.append(
            "Task: Return ONLY Markdown `## section: <name>` blocks for "
            "`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, "
            "`overall_soundscape`, `non_diegetic_music`, followed by `## axes`. "
            "If anyone speaks via `<d>[English] ...</d>`, bind `<Subject N> (S1)` earlier in the shot."
        )
    elif eff_mode == "single_frame":
        parts.append(
            "Task: Return ONLY Markdown `## section: _unsectioned` (one concise paragraph of visual prose) "
            "followed by `## axes` (with `audio_changed: false`)."
        )
    else:
        parts.append(
            "Task: Return ONLY Markdown `## section: <name>` blocks for "
            "`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`, "
            "followed by `## axes`."
        )
    return "\n\n".join(parts)


_FRESH_SECTION_NAMES = tuple(dict.fromkeys((*_pc.REF2VA_SECTIONS, *_pc.BASE_SECTIONS)))
_FRESH_NAMES_ALT = "|".join(_FRESH_SECTION_NAMES)
# A section header the model decorated: a Markdown heading (`## overall_soundscape`), bold
# (`**overall_soundscape:**`), or capitals (`Overall_soundscape:`). Each is rewritten to the plain
# `name:` form the contract parses, so the reply is read as plain text and not as the old
# `## section:` edit layout.
_LOOSE_SECTION_HEADER_RE = re.compile(
    rf"(?im)^[ \t]*(?:"
    rf"\#{{1,4}}[ \t]*(?:\*\*|__)?[ \t]*(?P<h>{_FRESH_NAMES_ALT})[ \t]*(?:\*\*|__)?[ \t]*(?::[ \t]*(?:\*\*|__)?|(?=[ \t]*$))"
    rf"|(?:\*\*|__)[ \t]*(?P<b>{_FRESH_NAMES_ALT})[ \t]*:?[ \t]*(?:\*\*|__)[ \t]*:?"
    rf"|(?P<c>{_FRESH_NAMES_ALT})[ \t]*:"
    rf")[ \t]*"
)
_PLAIN_SECTION_HEADER_RE = re.compile(rf"(?m)^(?:{_FRESH_NAMES_ALT}):")
_NOT_APPLICABLE_RE = re.compile(r"^n/?a\.?$", re.IGNORECASE)


def _normalize_loose_section_headers(text: str) -> tuple[str, int]:
    """Rewrite decorated section headers to plain `name:`; return the text and how many changed."""
    changed = 0

    def _sub(m: re.Match[str]) -> str:
        nonlocal changed
        name = (m.group("h") or m.group("b") or m.group("c")).lower()
        if m.group(0).strip() != f"{name}:":
            changed += 1
        return f"{name}: "

    return _LOOSE_SECTION_HEADER_RE.sub(_sub, text), changed


_ABSENT_SUBJECT_RE = re.compile(
    r"^<Subject (\d+)> \((?:appears in (?:none|no shots?)|does not appear)[^)\n]*\):", re.I
)


def drop_absent_subjects(sections: Mapping[str, str]) -> tuple[dict[str, str], list[str]]:
    """Drop each subject the reply itself says appears in no shot, and renumber the others.

    A subject stays when any other section names it, when it is the only one, or when dropping it
    would leave a picture, video or audio reference uncited.
    """
    out = dict(sections)
    notes: list[str] = []
    ret_lines = out.get("retention_analysis", "").splitlines()
    absent = [int(m.group(1)) for ln in ret_lines if (m := _ABSENT_SUBJECT_RE.match(ln.strip()))]
    label_re = re.compile(r"<(?:Picture|Video|Audio) \d+>")
    for n in sorted(absent, reverse=True):
        tag = f"<Subject {n}>"
        kept: dict[str, str] = {}
        for name, body in out.items():
            if name in ("subject_definitions", "retention_analysis"):
                body = "\n".join(ln for ln in body.splitlines() if not ln.strip().startswith(tag)).strip()
            kept[name] = body
        if any(tag in body for body in kept.values()):
            continue
        if not all(kept.get(s) for s in ("subject_definitions", "retention_analysis")):
            continue
        if set(label_re.findall("\n".join(out.values()))) - set(label_re.findall("\n".join(kept.values()))):
            continue
        out = {
            name: re.sub(
                r"<Subject (\d+)>",
                lambda m: f"<Subject {int(m.group(1)) - 1}>" if int(m.group(1)) > n else m.group(0),
                body,
            )
            for name, body in kept.items()
        }
        notes.append(f"dropped {tag}, which the reply said appears in no shot")
    return out, notes


def validate_fresh_h3_prompt(
    raw_reply: str,
    *,
    n_images: int,
    concept_brief: ConceptBrief | None = None,
    resolved_mode: str | None = None,
    manifest: _pc.MediaManifest | None = None,
    length: int = 141,
    enforce_min_words: bool = False,
    expect_native: bool | None = None,
) -> dict[str, Any]:
    """Parse and validate a fresh Markdown or native plain-text H3 prompt across all H3 modes.

    `expect_native=True` says the model was asked for plain-text section headers: a reply in the
    old `## section:` or JSON layout that fails to parse then fails as a layout error, so the repair
    turn is not told about a `## axes` block it was never asked for.

    The result's `tidy_notes` names each change made to the reply before validation: a code fence
    and text around it, decorated section headers, text before the first section, a closing note
    to the user, text after `non_diegetic_music: N/A`, and a subject the reply says appears in no
    shot. Nothing is removed without a note.
    """
    eff_manifest = manifest if manifest is not None else _pc.describe_references(n_extra_images=n_images)
    eff_mode = (
        resolved_mode
        if resolved_mode is not None
        else ("ref2va" if (n_images > 0 or eff_manifest.has_any) else "t2va")
    )
    cleaned = _strip_think_and_fence(raw_reply)
    tidy_notes: list[str] = []
    cleaned, fence_notes = unwrap_reply_fence(cleaned)
    # Only the visible reply counts: a fence mentioned inside a <think> block wrapped nothing.
    if not fence_notes and "```" in str(raw_reply).rsplit("</think>", 1)[-1] and "```" not in cleaned:
        # `_strip_think_and_fence` already took off a fence that wrapped the whole reply.
        fence_notes = ["removed the code fence around the reply"]
    tidy_notes += fence_notes
    cleaned, n_headers = _normalize_loose_section_headers(cleaned)
    if n_headers:
        tidy_notes.append(f"rewrote {n_headers} section header(s) written as Markdown, bold or capitals as plain `name:`")
    is_legacy = bool(
        re.search(
            r"(?m)^#{1,4}\s*(?:section\s*:|(?:subject_definitions|summary|retention_analysis|detailed_description|integrated_multimodal_description|overall_soundscape|non_diegetic_music)\b)",
            cleaned,
            re.I,
        )
        or cleaned.lstrip().startswith("{")
    )
    if is_legacy:
        try:
            parsed = parse_auto_edit_reply(raw_reply, concept_brief=concept_brief)
        except ValidationRepairError as exc:
            if expect_native:
                raise ValidationRepairError(
                    "reply used the `## section:` Markdown or JSON layout instead of plain-text section headers"
                ) from exc
            raise
        obj = parsed["obj"]
        sec_map = obj.get("section_edits")
        if not isinstance(sec_map, Mapping) or not sec_map:
            raise ValidationRepairError("fresh prompt reply contained no `## section:` blocks")
    else:
        m_axes = re.search(r"(?m)^#{1,4}\s*axes\s*:?\s*$", cleaned, re.I)
        if m_axes:
            body_text = cleaned[: m_axes.start()].strip()
            axes_tail = cleaned[m_axes.start() :]
            md_tail = _extract_markdown_reply(axes_tail)
            raw_axes = (md_tail or {}).get("axes") if isinstance(md_tail, Mapping) else None
            parsed_axes = _normalize_axes(raw_axes, concept_brief=concept_brief)
        else:
            body_text = cleaned.strip()
            parsed_axes = _normalize_axes({}, concept_brief=concept_brief)
        body_text, signoff_notes = split_reply_signoff(body_text)
        tidy_notes += signoff_notes
        if eff_mode == "single_frame":
            body_text, intro_notes = split_reply_intro(body_text)
            tidy_notes += intro_notes
            body_no_ar = re.sub(r"(?im)\n+\s*(?:aspect_ratio|target_aspect_ratio)\s*:.*$", "", body_text).strip()
            if not body_no_ar:
                raise ValidationRepairError("single_frame fresh prompt is empty")
            sec_map = {"_unsectioned": body_no_ar}
        else:
            sec_map = _pc._extract_sections(body_text)
            if not sec_map:
                want_hdrs = (
                    "subject_definitions:, summary:, retention_analysis:, detailed_description:, "
                    "overall_soundscape:, non_diegetic_music:"
                    if eff_mode == "ref2va"
                    else "integrated_multimodal_description:, overall_soundscape:, non_diegetic_music:"
                )
                raise ValidationRepairError(
                    f"fresh prompt missing plain-text section headers ({want_hdrs})"
                )
            body_core = _pc.strip_part_one(body_text)
            first_hdr = _PLAIN_SECTION_HEADER_RE.search(body_core)
            if first_hdr is not None and body_core[: first_hdr.start()].strip():
                tidy_notes.append(
                    f"ignored text before the first section: {clip_reply_note(body_core[: first_hdr.start()])!r}"
                )
            last_name = list(sec_map)[-1]
            last_body = str(sec_map[last_name]).strip()
            m_break = re.search(r"\n[ \t]*\n", last_body)
            if m_break is not None and _NOT_APPLICABLE_RE.match(last_body[: m_break.start()].strip()):
                tidy_notes.append(
                    f"removed text after `{last_name}: N/A`: {clip_reply_note(last_body[m_break.end():])!r}"
                )
                sec_map[last_name] = last_body[: m_break.start()].strip()
        parsed = {"obj": {"section_edits": sec_map}, "axes": parsed_axes}

    if eff_mode == "single_frame":
        body_raw = sec_map.get("_unsectioned")
        if body_raw is None and len(sec_map) == 1:
            body_raw = next(iter(sec_map.values()))
        if not body_raw or not str(body_raw).strip():
            raise ValidationRepairError("single_frame fresh prompt missing `## section: _unsectioned` visual prose")
        assembled = _pc.strip_part_one(str(body_raw).strip())
        required: tuple[str, ...] = ("_unsectioned",)
    else:
        required = _pc.REF2VA_SECTIONS if eff_mode == "ref2va" else _pc.BASE_SECTIONS
        cleaned: dict[str, str] = {}
        missing = [s for s in required if s not in sec_map or not str(sec_map[s]).strip()]
        if missing:
            raise ValidationRepairError(f"fresh prompt missing required section(s): {missing}")
        for s in required:
            cleaned[s] = _strip_redundant_section_header(str(sec_map[s]).strip(), s)
        if eff_mode == "ref2va" and not _TASK_BRACKET_RE.match(cleaned["summary"]):
            cleaned["summary"] = f"[reference generation] {cleaned['summary']}"
        if eff_mode == "ref2va":
            cleaned, absent_notes = drop_absent_subjects(cleaned)
            tidy_notes += absent_notes
        if eff_mode in _pc.KEYFRAME_BASE_MODES:
            cleaned["integrated_multimodal_description"] = _pc.strip_part_one(
                cleaned["integrated_multimodal_description"]
            )
        assembled = "\n\n".join(f"{s}:\n{cleaned[s]}" for s in required)
        if eff_mode in _pc.KEYFRAME_BASE_MODES:
            assembled = _pc.stamp_part_one(assembled, mode=eff_mode, length=length)

    mech_fails, _mech_warns = _pc.validate_h3_prompt_mechanics(
        assembled,
        mode=eff_mode,
        manifest=eff_manifest if eff_mode in ("ref2va", "single_frame") else None,
        length=length,
        enforce_min_words=bool(enforce_min_words and eff_mode == "ref2va"),
    )
    if mech_fails:
        raise ValidationRepairError("; ".join(mech_fails))

    axes = dict(parsed.get("axes") or {})
    axes.setdefault("visual_changed", True)
    if eff_mode == "single_frame":
        axes["audio_changed"] = False
    else:
        axes.setdefault("audio_changed", True)
    axes["preserve_step0_layout"] = False
    if "deforms_ref_silhouette" not in axes and concept_brief and concept_brief.axis_hints:
        axes["deforms_ref_silhouette"] = bool(concept_brief.axis_hints.get("deforms_ref_silhouette", False))
    axes.setdefault("deforms_ref_silhouette", False)
    axes.setdefault("temporal_curve", "whole_clip")

    edit_words = len(assembled.split())
    return {
        "edited_prompt": assembled,
        "tidy_notes": tidy_notes,
        "changed_sections": required,
        "reverted_locked": (),
        "axes": axes,
        "edit_lines_text": "",
        "orig_words": 0,
        "edit_words": edit_words,
    }


def _extract_vision_items_from_references(
    references: Any,
    *,
    max_total_frames: int = 16,
) -> tuple[list[Any], list[tuple[int, list[tuple[Any, float]]]]]:
    """Collect still tensors and `(video_index, [(frame_tensor, timestamp_s), ...])` from `H3References`."""
    if not references or not isinstance(references, (tuple, list)):
        return [], []
    image_tensors: list[Any] = []
    video_items: list[tuple[int, list[tuple[Any, float]]]] = []
    used = 0
    vid_idx = 0
    for item in references:
        if used >= max_total_frames:
            break
        if hasattr(item, "image") and getattr(item, "image", None) is not None:
            image_tensors.append(item.image)
            used += 1
        elif hasattr(item, "frames") and getattr(item, "frames", None) is not None:
            frames = item.frames
            if hasattr(frames, "shape") and len(frames.shape) == 4 and int(frames.shape[0]) > 0:
                vid_idx += 1
                n_f = int(frames.shape[0])
                sample_idxs = sorted({0, n_f // 2, n_f - 1})
                picked: list[tuple[Any, float]] = []
                for s_idx in sample_idxs:
                    if used >= max_total_frames:
                        break
                    picked.append((frames[s_idx : s_idx + 1], float(s_idx) / 24.0))
                    used += 1
                if picked:
                    video_items.append((vid_idx, picked))
    return image_tensors, video_items


_REPAIR_SLUG_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bH3\s+prompt\s+contract\s+violation\b", re.IGNORECASE), "Prompt validation error"),
    (re.compile(r"\bMiniMaxH3\w*\b", re.IGNORECASE), "prompt validator"),
    (re.compile(r"\b(?:MiniMax|Pika|ComfyUI|Qwen3-VL|Qwen|DiT|LoRA|EditGuider|BasicGuider|safetensors|heylookitsanllm|heylook)\b", re.IGNORECASE), ""),
    (re.compile(r"\bref2va\b", re.IGNORECASE), "reference-conditioned video"),
    (re.compile(r"\bfl2va\b", re.IGNORECASE), "first-and-last-frame video"),
    (re.compile(r"\bi2va\b", re.IGNORECASE), "first-frame video"),
    (re.compile(r"\bl2va\b", re.IGNORECASE), "last-frame video"),
    (re.compile(r"\bt2va\b", re.IGNORECASE), "text-to-video"),
    (re.compile(r"\bsingle_frame\b", re.IGNORECASE), "single-frame still image"),
    (re.compile(r"\b(?:h3_image|ph3_image)\b", re.IGNORECASE), "still image"),
    (re.compile(r"\b(?:fast_1x|guided_2x)\b", re.IGNORECASE), "edit mode"),
    (re.compile(r"\bPart\s+One\b"), "opening alignment line"),
    (re.compile(r"\bH3\b"), "target"),
)


def sanitize_repair_feedback(err_text: str) -> str:
    """Translate internal mode slugs and codebase jargon in validator errors into plain English for repair turns."""
    out = str(err_text or "")
    for pat, repl in _REPAIR_SLUG_REPLACEMENTS:
        out = pat.sub(repl, out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def build_repair_user_prompt(
    err_text: str,
    *,
    is_fresh_mode: bool,
    use_native: bool,
    resolved_mode: str,
    allowed_sections: Sequence[str],
    orig_section_names: Sequence[str] = (),
) -> str:
    """Assemble the zero-lore 1-shot validation repair prompt sent to `heylook`."""
    clean_err = sanitize_repair_feedback(err_text)
    valid_headers_note = (
        ", ".join(allowed_sections) if is_fresh_mode else ", ".join(orig_section_names)
    )
    if is_fresh_mode and use_native:
        if resolved_mode == "single_frame":
            return (
                f"Your output failed validation: {clean_err}\n"
                "Fix ONLY this validation error and output ONE plain-text visual paragraph "
                "with no Markdown headings, no code fences, and no commentary."
            )
        headers_csv = ", ".join(f"{s}:" for s in allowed_sections)
        return (
            f"Your output failed validation: {clean_err}\n"
            f"Required plain-text section headers (exact order): {headers_csv}\n"
            "Fix ONLY this validation error — do NOT drop or revert passing sections. "
            "Output ALL required plain-text sections cleanly with no Markdown headings, "
            "no code fences, and no commentary."
        )
    return (
        f"Your output failed validation: {clean_err}\n"
        f"Required/valid section names: {valid_headers_note}\n"
        f"Allowed sections to edit: {', '.join(allowed_sections)}\n"
        "Fix ONLY this validation error — do NOT drop or revert previously written sections. "
        "Output ALL required Markdown sections and the `## axes` block."
    )


def _detect_has_references(original: str, prepared_images: Sequence[tuple[str, str]]) -> bool:
    if prepared_images:
        return True
    if _MEDIA_REF_TAG_RE.search(original):
        return True
    _lead, chunks = parse_h3_sections(original)
    names = {c.name for c in chunks}
    return bool(names & {"subject_definitions", "retention_analysis"})


def run_auto_edit_rewrite(
    *,
    original: str,
    concept: str = "none",
    edit_intent: str = "",
    take_mode: str = "auto",
    timing: str = "auto",
    enabled: bool = True,
    base_url: str = "",
    model: str = "",
    thinking: str = "model default",
    reasoning_effort: str = "",
    seed: int = 0,
    images: Any = None,
    raw_image_bytes: Sequence[bytes] | None = None,
    target_scope: str = "auto",
    rewrite_mode: str = "section_edits",
    allow_retention_relax: bool = True,
    exemplar_count: int = 3,
    preset: str = "",
    sampler_mode: str = "heylook / preset default",
    temperature: float = 0.7,
    max_tokens: int = 4096,
    sampler_overrides: Mapping[str, Any] | None = None,
    thinking_budget: int | str | None = None,
    thinking_loop_guard: str = "model default",
    fallback_models: tuple[str, ...] = (),
    on_event: Callable[[dict[str, Any]], None] | None = None,
    custom_system_prompt: str = "",
    prompt_layout: str = "system_and_user",
    concepts_dir: Path | None = None,
    data_cv_dir: Path | None = None,
    bank_cv_dir: Path | None = None,
    use_cache: bool = True,
    references: Any = None,
    length: int = 141,
    prompt_mode: str = "auto",
    client: httpx.Client | None = None,
    interrupt_check: Callable[[], None] | None = None,
    cancel_token: HeylookCancelToken | None = None,
    image_label_template: str | None = "<Picture {idx}>:",
    image_kinds: Sequence[str] | None = None,
    sent_briefs: Mapping[str, Any] | None = None,
    image_detail: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute or cache-hit one `MiniMaxH3AutoEditPrompt` rewrite (or fresh generation when `original` is blank) and compile its `EditPlan`."""
    orig_norm = _rules.normalize_prompt(original)
    is_fresh_mode = not bool(orig_norm)
    if take_mode not in TAKE_MODES:
        raise ValueError(f"unknown take_mode {take_mode!r}; expected one of {TAKE_MODES}")
    if timing not in TIMING_MODES:
        raise ValueError(f"unknown timing {timing!r}; expected one of {TIMING_MODES}")
    if rewrite_mode not in REWRITE_MODES:
        raise ValueError(f"unknown rewrite_mode {rewrite_mode!r}; expected one of {REWRITE_MODES}")
    if prompt_layout not in PROMPT_LAYOUTS:
        raise ValueError(f"unknown prompt_layout {prompt_layout!r}; expected one of {PROMPT_LAYOUTS}")

    if not enabled:
        if is_fresh_mode:
            raise ValueError("MiniMaxH3AutoEditPrompt: 'original' prompt is empty while enabled=False")
        disabled_plan = EditPlan(
            first_step=0,
            last_step=1000,
            streams="both",
            audio_scale=1.0,
            ref_end_percent=1.0,
            temporal_curve="whole_clip",
            force_scale=None,
            manual_widgets=True,
            visual_changed=False,
            audio_changed=False,
            preserve_step0_layout=True,
            deforms_ref_silhouette=False,
            reason="disabled passthrough",
        )
        return {
            "original_prompt": orig_norm,
            "edited_prompt": orig_norm,
            "edit_plan": disabled_plan,
            "edit_lines": "",
            "thinking": "",
            "report": "auto-edit disabled (passthrough)",
            "cache_hit": False,
            "repair_used": False,
            "resolved_scope": "passthrough",
            "stream_result": None,
            "provenance": None,
        }

    concept_name = (concept or "none").strip() or "none"
    intent_clean = (edit_intent or "").strip()
    if concept_name.lower() == "none" and not intent_clean:
        raise ValueError("MiniMaxH3AutoEditPrompt: choose a 'concept' or enter an 'edit_intent'")

    eff_exemplars = max(1, int(exemplar_count))
    concept_brief = (
        None
        if concept_name.lower() == "none"
        else load_concept_brief(
            concept_name,
            exemplar_count=eff_exemplars,
            concepts_dir=concepts_dir,
            data_cv_dir=data_cv_dir,
            bank_cv_dir=bank_cv_dir,
        )
    )

    raw_blobs = [bytes(b) for b in (raw_image_bytes or ()) if b]
    if raw_blobs and len(raw_blobs) > MAX_AUTO_EDIT_IMAGES:
        raise ValueError(
            f"MiniMaxH3AutoEditPrompt accepts at most {MAX_AUTO_EDIT_IMAGES} images, got {len(raw_blobs)}"
        )
    names = sorted(images or {}, key=lambda nm: int(nm.rsplit("_", 1)[-1]))
    raw_images = [images[nm] for nm in names if images[nm] is not None]
    if len(raw_images) > MAX_AUTO_EDIT_IMAGES:
        raise ValueError(
            f"MiniMaxH3AutoEditPrompt accepts at most {MAX_AUTO_EDIT_IMAGES} images, got {len(raw_images)}"
        )
    ref_img_tensors, ref_video_items = _extract_vision_items_from_references(references)
    vision_tensors = ref_img_tensors if ref_img_tensors else raw_images
    has_any_visual_media = bool(raw_blobs or vision_tensors or ref_video_items)

    eff_length = int(length)
    manifest = _pc.describe_references(references, n_extra_images=max(len(raw_blobs), len(raw_images)))
    resolved_mode = _pc.resolve_prompt_mode(
        prompt_mode,
        original=orig_norm,
        manifest=manifest,
        length=eff_length,
        has_references_wire=bool(references),
    )

    if is_fresh_mode:
        resolved_scope = f"fresh_{resolved_mode}"
        if resolved_mode == "ref2va":
            allowed_sections = _pc.REF2VA_SECTIONS
            is_sectioned = True
        elif resolved_mode == "single_frame":
            allowed_sections = ("_unsectioned",)
            is_sectioned = False
        else:
            allowed_sections = _pc.BASE_SECTIONS
            is_sectioned = True
        has_refs = bool(manifest.has_any or has_any_visual_media or resolved_mode in ("ref2va", "i2va", "fl2va", "l2va"))
        orig_chunks = ()
    else:
        resolved_scope, allowed_sections = resolve_allowed_sections(
            orig_norm,
            target_scope,
            allow_retention_relax=bool(allow_retention_relax),
            concept_brief=concept_brief,
            has_edit_intent=bool(intent_clean),
        )
        has_refs = bool(has_any_visual_media or _MEDIA_REF_TAG_RE.search(orig_norm) or _detect_has_references(orig_norm, [])) or manifest.has_any
        _lead, orig_chunks = parse_h3_sections(orig_norm)
        is_sectioned = not (len(orig_chunks) == 1 and orig_chunks[0].name == "_unsectioned")

    base = resolve_heylook_base_url(base_url)
    preset_name = (preset or "").strip()
    req_seed = int(seed) & 0x7FFFFFFF
    eff_effort = (reasoning_effort or "").strip()
    parsed_budget = parse_thinking_budget_input(thinking_budget)
    eff_loop_guard = parse_thinking_loop_guard_input(thinking_loop_guard)
    explicit_sampler_dict: dict[str, Any] | None = (
        {k: v for k, v in sampler_overrides.items() if v is not None}
        if isinstance(sampler_overrides, Mapping)
        else None
    )
    widget_sampler_values: dict[str, int | float] | None = (
        {"temperature": float(temperature), "max_tokens": int(max_tokens)}
        if explicit_sampler_dict is None and sampler_mode == "custom"
        else None
    )
    eff_budget = parsed_budget if (parsed_budget is not None and thinking != "off") else None
    eff_sampler_mode = sampler_mode
    if explicit_sampler_dict and eff_sampler_mode != "custom":
        eff_sampler_mode = "custom"
    sampler_tuple = tuple(sorted((explicit_sampler_dict if explicit_sampler_dict is not None else (widget_sampler_values or {})).items()))
    eff_model_cache, _ = resolve_heylook_model(model)
    eff_prefix = resolve_heylook_preset_prefix()
    base_cache_key = (
        base,
        eff_model_cache,
        eff_prefix,
        orig_norm,
        concept_brief.file_stat if concept_brief else None,
        intent_clean,
        resolved_scope,
        allowed_sections,
        rewrite_mode,
        bool(allow_retention_relax),
        eff_exemplars,
        thinking,
        eff_effort,
        eff_budget,
        eff_loop_guard,
        req_seed,
        preset_name,
        eff_sampler_mode,
        sampler_tuple,
        (custom_system_prompt or "").strip(),
        prompt_layout,
        resolved_mode,
        eff_length,
        manifest.labels,
        tuple(image_detail or ()),
    )

    def _hit_cached(ck: tuple[Any, ...]) -> dict[str, Any] | None:
        cached = _REWRITE_CACHE.get(ck) if use_cache else None
        if cached is None:
            return None
        _REWRITE_CACHE.move_to_end(ck)
        plan = compile_edit_plan(
            axes=cached["axes"],
            changed_sections=cached["changed_sections"],
            take_mode=take_mode,
            timing=timing,
            has_references_or_ref2va=has_refs,
            is_sectioned=is_sectioned,
            concept_brief=concept_brief,
            has_synthetic_video=manifest.has_synthetic_video,
        )
        if plan.auto_fast_1x:
            cached_report = (
                f"{cached['report_base']} | take={take_mode}(auto_fast_1x,step0={plan.first_step},streams=both,"
                f"rel={plan.ref_end_percent:g},timing={plan.temporal_curve}) [cached]"
            )
        else:
            cached_report = (
                f"{cached['report_base']} | take={take_mode}(step0={plan.first_step},streams={plan.streams},"
                f"rel={plan.ref_end_percent:g},timing={plan.temporal_curve}) [cached]"
            )
        return {
            **cached,
            "edit_plan": plan,
            "cache_hit": True,
            "report": cached_report,
        }

    custom_sys = (custom_system_prompt or "").strip()
    custom_extend_mode, _custom_extend_body = parse_extend_directive(custom_sys) if custom_sys else (None, "")

    def _resolve_prompts_for_request(
        preset_fields: dict[str, Any] | None,
        *,
        active_preset_name: str = "",
    ) -> tuple[str, str, str, bool, dict[str, Any] | None]:
        eff_pname = active_preset_name or preset_name
        preset_sys = str((preset_fields or {}).get("system") or "").strip()
        preset_mode = str((preset_fields or {}).get("_prompt_mode") or "").strip().lower()
        extend_mode = (
            preset_mode
            if preset_mode in ("prepend", "append")
            else (parse_extend_directive(preset_sys)[0] if preset_sys else None)
        )
        eff_preset_fields = preset_fields
        n_imgs_for_prompt = max(len(raw_blobs), len(vision_tensors)) + sum(len(v_fr) for _, v_fr in ref_video_items)
        if is_fresh_mode:
            local_sys = resolve_fresh_system_prompt(
                resolved_mode,
                has_images=has_any_visual_media,
            )
            if custom_sys and custom_extend_mode is not None:
                base_sys_prompt, sys_source, _ = compose_preset_system_prompt(
                    local_sys,
                    custom_sys,
                    preset_name=eff_pname or "custom",
                )
                eff_preset_fields = (
                    {k: v for k, v in (preset_fields or {}).items() if k != "system"}
                    if preset_fields
                    else None
                )
                use_native = "## section:" not in base_sys_prompt
            elif custom_sys:
                base_sys_prompt = custom_sys
                sys_source = "custom"
                use_native = "## section:" not in custom_sys
            elif preset_sys and extend_mode is not None:
                base_sys_prompt, sys_source, _ = compose_preset_system_prompt(
                    local_sys,
                    preset_sys,
                    preset_name=eff_pname,
                    prompt_mode=preset_mode,
                )
                eff_preset_fields = {k: v for k, v in (preset_fields or {}).items() if k != "system"}
                use_native = True
            elif preset_sys:
                base_sys_prompt = ""
                sys_source = f"preset:{eff_pname}"
                use_native = "## section:" not in preset_sys
            else:
                base_sys_prompt = local_sys
                sys_source = "local"
                use_native = True
            user_prompt = build_fresh_prompt_user_prompt(
                concept_brief=concept_brief,
                edit_intent=intent_clean,
                n_images=n_imgs_for_prompt,
                resolved_mode=resolved_mode,
                manifest=manifest,
                length=eff_length,
                native_format=use_native,
            )
        else:
            local_sys = _read_system_prompt_file(rewrite_mode)
            if custom_sys and custom_extend_mode is not None:
                base_sys_prompt, sys_source, _ = compose_preset_system_prompt(
                    local_sys,
                    custom_sys,
                    preset_name=eff_pname or "custom",
                )
                eff_preset_fields = (
                    {k: v for k, v in (preset_fields or {}).items() if k != "system"}
                    if preset_fields
                    else None
                )
            elif custom_sys:
                base_sys_prompt = custom_sys
                sys_source = "custom"
            elif preset_sys and extend_mode is not None:
                base_sys_prompt, sys_source, _ = compose_preset_system_prompt(
                    local_sys,
                    preset_sys,
                    preset_name=eff_pname,
                    prompt_mode=preset_mode,
                )
                eff_preset_fields = {k: v for k, v in (preset_fields or {}).items() if k != "system"}
            elif preset_sys:
                req_marker = "## edit_lines" if rewrite_mode == "edit_lines" else "## section:"
                if req_marker in preset_sys and "## axes" in preset_sys:
                    base_sys_prompt = ""
                    sys_source = f"preset:{eff_pname}"
                else:
                    raise ValueError(
                        f"MiniMaxH3AutoEditPrompt: heylook preset {eff_pname!r} has a non-2x system_prompt "
                        f"(missing {req_marker!r} and '## axes'); clear 'preset', choose a sampler-only preset "
                        "(blank system_prompt), or choose a 2x rewrite preset."
                    )
            else:
                base_sys_prompt = local_sys
                sys_source = "local"
            user_prompt = build_auto_edit_user_prompt(
                original=orig_norm,
                allowed_sections=allowed_sections,
                allow_retention_relax=bool(allow_retention_relax),
                rewrite_mode=rewrite_mode,
                concept_brief=concept_brief,
                edit_intent=intent_clean,
                has_images=has_any_visual_media,
            )
            use_native = False
        if prompt_layout == "user_only" and not custom_sys and base_sys_prompt:
            eff_sys = ""
            eff_user = f"{base_sys_prompt}\n\n---\n\n{user_prompt}"
        else:
            eff_sys = base_sys_prompt
            eff_user = user_prompt
        return eff_sys, eff_user, sys_source, use_native, eff_preset_fields

    sys_prompt = ""
    final_user_prompt = ""
    sys_source = "local"
    use_native = False

    need_caps = frozenset({"chat", "vision"} if has_any_visual_media else {"chat"})
    allow_audio_ret = target_scope == "all_sections"
    prepared_images: list[tuple[str, str]] = []

    def _run_validator(raw_text: str) -> dict[str, Any]:
        if is_fresh_mode:
            return validate_fresh_h3_prompt(
                raw_text,
                n_images=len(prepared_images),
                concept_brief=concept_brief,
                resolved_mode=resolved_mode,
                manifest=manifest,
                length=eff_length,
                expect_native=use_native,
            )
        fn = apply_section_edits_validated if rewrite_mode == "section_edits" else apply_edit_lines_validated
        out_val = fn(
            orig_norm,
            raw_text,
            allowed_sections=allowed_sections,
            allow_audio_retention_edit=allow_audio_ret,
            concept_brief=concept_brief,
        )
        if resolved_mode in _pc.KEYFRAME_BASE_MODES:
            out_val["edited_prompt"] = _pc.stamp_part_one(
                out_val["edited_prompt"],
                mode=resolved_mode,
                length=eff_length,
            )
        orig_mech_fails, _ = _pc.validate_h3_prompt_mechanics(
            orig_norm,
            mode=resolved_mode,
            manifest=manifest if manifest.has_any else None,
            length=eff_length,
        )
        mech_fails, _mech_warns = _pc.validate_h3_prompt_mechanics(
            out_val["edited_prompt"],
            mode=resolved_mode,
            manifest=manifest if manifest.has_any else None,
            length=eff_length,
        )
        new_mech_fails = [f for f in mech_fails if f not in set(orig_mech_fails)]
        if new_mech_fails:
            raise ValidationRepairError(
                f"Prompt validation error introduced by edit: {'; '.join(new_mech_fails)}"
            )
        return out_val

    repair_used = False
    prior_usages: list[Mapping[str, Any]] = []
    thinking_parts: list[str] = []
    eff_preset_name = preset_name
    effective_sys_for_hash = ""
    final_req_body: dict[str, Any] = {}
    model_row: dict[str, Any] = {}
    model_fallback_warning = ""
    cache_key: tuple[Any, ...] = base_cache_key
    req_effort = "" if thinking == "off" else eff_effort
    eff_interrupt = interrupt_check if interrupt_check is not None else _comfy_interrupt_check
    eff_fallbacks = tuple(dict.fromkeys([DEFAULT_HEYLOOK_MODEL, *fallback_models]))

    if is_fresh_mode:
        auto_slug = (
            ("h3-image-edit" if has_any_visual_media else "h3-image-t2i")
            if resolved_mode == "single_frame"
            else CANONICAL_PRESET_SLUGS.get(resolved_mode, "")
        )
    else:
        auto_slug = CANONICAL_PRESET_SLUGS.get(rewrite_mode, "")

    explicit_model_clean = (model or "").strip()
    is_pure_local_prompt = (not preset_name) and (bool(custom_sys) or not auto_slug)
    fast_cache_key: tuple[Any, ...] | None = None
    if use_cache and explicit_model_clean and is_pure_local_prompt:
        local_sys_preview, local_user_preview, _ls, _un, _pf = _resolve_prompts_for_request(
            None,
            active_preset_name="",
        )
        raw_media_hashes = _hash_media_inputs(raw_blobs, vision_tensors, ref_video_items)
        fast_cache_key = (
            ("fast_local",)
            + base_cache_key
            + (
                raw_media_hashes,
                hashlib.sha256(local_sys_preview.encode("utf-8")).hexdigest()[:16],
                hashlib.sha256(local_user_preview.encode("utf-8")).hexdigest()[:16],
            )
        )
        fast_hit = _hit_cached(fast_cache_key)
        if fast_hit is not None:
            return fast_hit

    client_cm = (
        contextlib.nullcontext(client)
        if client is not None
        else make_heylook_client(base, allow_key=_resolve_allow_key(base))
    )
    with client_cm as req_client:
        attached_tok = (
            cancel_token.attach_client(req_client, if_unset=True)
            if cancel_token is not None
            else False
        )
        try:
            model_row = discover_heylook_model(
                req_client,
                base,
                model,
                need=need_caps,
                fallback_models=eff_fallbacks,
            )
            resolved_row_id = str(model_row.get("id") or "")
            if model and model in fallback_models and resolved_row_id and resolved_row_id != model:
                model_fallback_warning = (
                    f"Saved model '{model}' is unavailable on Heylook — fell back to Auto ({resolved_row_id})."
                )
            image_max_tokens = resolve_image_max_tokens(req_client, base, model_row, image_detail)
            img_meta: list[dict[str, Any]] = []
            if raw_blobs:
                prepared_images, img_meta = prepare_heylook_images_with_meta(
                    raw_blobs,
                    base_url=base,
                    model_row=model_row,
                    client=req_client,
                    image_max_tokens=image_max_tokens,
                )
            elif vision_tensors:
                tensor_blobs = [
                    _tensor_to_heylook_bytes(t, index=i)
                    for i, t in enumerate(vision_tensors, start=1)
                ]
                prepared_images, img_meta = prepare_heylook_images_with_meta(
                    tensor_blobs,
                    base_url=base,
                    model_row=model_row,
                    client=req_client,
                    image_max_tokens=image_max_tokens,
                )
            else:
                prepared_images = []

            extra_media_blocks: list[dict[str, Any]] = []
            vid_hashes: list[str] = []
            for vid_idx, frame_pairs in ref_video_items:
                vid_blobs = [
                    _tensor_to_heylook_bytes(ft, index=k)
                    for k, (ft, _ts) in enumerate(frame_pairs, start=1)
                ]
                prep_vid, _vid_meta = prepare_heylook_images_with_meta(
                    vid_blobs,
                    base_url=base,
                    model_row=model_row,
                    client=req_client,
                )
                for vb64, _ in prep_vid:
                    vid_hashes.append(hashlib.sha256(vb64.encode("ascii")).hexdigest()[:16])
                timestamps_s = [float(ts) for _ft, ts in frame_pairs]
                eff_fps = _effective_video_fps(timestamps_s)
                # Sparse extracts (<= 3 keyframes or < 0.5 fps) go as timestamp-labeled image blocks
                # rather than a padded video burst with a fabricated fps=2.0 rate.
                if len(prep_vid) < 4 or eff_fps is None or eff_fps < 0.5:
                    extra_media_blocks.extend(
                        build_heylook_video_blocks(
                            prep_vid,
                            model_row=None,
                            video_label=f"<Video {vid_idx}>",
                            frame_timestamps_s=timestamps_s,
                        )
                    )
                else:
                    extra_media_blocks.extend(
                        build_heylook_video_blocks(
                            prep_vid,
                            model_row=model_row,
                            fps=round(eff_fps, 4),
                            video_label=f"<Video {vid_idx}>",
                            frame_timestamps_s=timestamps_s,
                        )
                    )
            image_hashes = tuple(
                [hashlib.sha256(b64.encode("ascii")).hexdigest()[:16] for b64, _ in prepared_images]
                + vid_hashes
            )

            eff_preset_name = preset_name
            has_media_for_resolve = bool(prepared_images or extra_media_blocks)
            resolved_stack = None
            if not custom_sys and (preset_name or auto_slug):
                local_base = (
                    resolve_fresh_system_prompt(resolved_mode, has_images=has_any_visual_media)
                    if is_fresh_mode
                    else _read_system_prompt_file(rewrite_mode)
                )
                resolved_stack = resolve_heylook_preset_stack_for_request(
                    req_client,
                    base,
                    model_row,
                    preset=preset_name,
                    canonical_slug="" if preset_name else auto_slug,
                    local_system_prompt=local_base,
                    refuse_first_user_media=has_media_for_resolve,
                )

            if resolved_stack is not None:
                raw_preset_fields, base_name, resolved_sys, sys_source, ext_mode = resolved_stack
                if base_name:
                    eff_preset_name = base_name
                eff_interrupt()
                if cancel_token is not None:
                    cancel_token.check()
                if is_fresh_mode:
                    use_native = True if ext_mode is not None else ("## section:" not in resolved_sys)
                    n_imgs_for_prompt = max(len(raw_blobs), len(vision_tensors)) + sum(
                        len(v_fr) for _, v_fr in ref_video_items
                    )
                    user_prompt_built = build_fresh_prompt_user_prompt(
                        concept_brief=concept_brief,
                        edit_intent=intent_clean,
                        n_images=n_imgs_for_prompt,
                        resolved_mode=resolved_mode,
                        manifest=manifest,
                        length=eff_length,
                        native_format=use_native,
                    )
                else:
                    if ext_mode is None and sys_source.startswith("preset:"):
                        req_marker = "## edit_lines" if rewrite_mode == "edit_lines" else "## section:"
                        if req_marker not in resolved_sys or "## axes" not in resolved_sys:
                            raise ValueError(
                                f"MiniMaxH3AutoEditPrompt: heylook preset {eff_preset_name!r} has a non-2x system_prompt "
                                f"(missing {req_marker!r} and '## axes'); clear 'preset', choose a sampler-only preset "
                                "(blank system_prompt), or choose a 2x rewrite preset."
                            )
                    use_native = False
                    user_prompt_built = build_auto_edit_user_prompt(
                        original=orig_norm,
                        allowed_sections=allowed_sections,
                        allow_retention_relax=bool(allow_retention_relax),
                        rewrite_mode=rewrite_mode,
                        concept_brief=concept_brief,
                        edit_intent=intent_clean,
                        has_images=has_any_visual_media,
                    )
                if prompt_layout == "user_only" and resolved_sys and (ext_mode is not None or not sys_source.startswith("preset:")):
                    sys_prompt = ""
                    final_user_prompt = f"{resolved_sys}\n\n---\n\n{user_prompt_built}"
                    preset_fields = {k: v for k, v in raw_preset_fields.items() if k != "system"}
                else:
                    sys_prompt = resolved_sys
                    final_user_prompt = user_prompt_built
                    preset_fields = raw_preset_fields
            else:
                if preset_name:
                    raw_preset_fields = expand_heylook_preset(req_client, base, preset_name, model_row)
                elif not custom_sys and auto_slug:
                    raw_preset_fields, eff_preset_name = try_inherit_heylook_preset(
                        req_client,
                        base,
                        auto_slug,
                        model_row,
                    )
                else:
                    raw_preset_fields = None
                eff_interrupt()
                if cancel_token is not None:
                    cancel_token.check()
                sys_prompt, final_user_prompt, sys_source, use_native, preset_fields = _resolve_prompts_for_request(
                    raw_preset_fields,
                    active_preset_name=eff_preset_name,
                )
            resolved_preset_sig = (
                json.dumps(raw_preset_fields or {}, sort_keys=True, default=str)
                if eff_preset_name
                else ""
            )
            preset_sig_hash = hashlib.sha256(
                f"{resolved_row_id}|{resolved_preset_sig}".encode("utf-8")
            ).hexdigest()[:16]
            cache_key = base_cache_key + (
                image_hashes,
                tuple(image_max_tokens or ()),
                hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()[:16],
                hashlib.sha256(final_user_prompt.encode("utf-8")).hexdigest()[:16],
                preset_sig_hash,
            )
            hit = _hit_cached(cache_key)
            if hit is not None:
                return hit

            if explicit_sampler_dict is not None:
                eff_sampler_overrides: dict[str, Any] | None = dict(explicit_sampler_dict)
            elif widget_sampler_values is not None:
                filtered_widgets = _filter_custom_sampler_widgets(
                    widget_sampler_values,
                    widget_defaults=_AUTO_EDIT_SAMPLER_WIDGET_DEFAULTS,
                    model_row=model_row,
                    preset_fields=preset_fields,
                )
                eff_sampler_overrides = filtered_widgets or None
            else:
                eff_sampler_overrides = None

            req_preset_fields = dict(preset_fields) if isinstance(preset_fields, Mapping) else None
            if eff_loop_guard is not None and not (eff_sampler_overrides and "thinking_loop_guard" in eff_sampler_overrides):
                req_preset_fields = {**(req_preset_fields or {}), "thinking_loop_guard": eff_loop_guard}

            effective_sys_for_hash = str(
                sys_prompt
                or (
                    resolve_fresh_system_prompt(resolved_mode, has_images=has_any_visual_media)
                    if is_fresh_mode
                    else _read_system_prompt_file(rewrite_mode)
                )
            )
            try:
                res, final_req_body, new_thinking, prior_usages, repair_used, _rep_reason, validated = stream_heylook_with_repair(
                    base_url=base,
                    client=req_client,
                    model_row=model_row,
                    system_prompt=sys_prompt,
                    user_prompt=final_user_prompt,
                    prepared_images=prepared_images,
                    thinking=thinking,
                    request_seed=req_seed,
                    preset_fields=req_preset_fields,
                    sampler_mode=eff_sampler_mode,
                    sampler_overrides=eff_sampler_overrides,
                    reasoning_effort_override=req_effort,
                    default_reasoning_effort=req_effort,
                    thinking_budget=eff_budget,
                    extra_user_content=extra_media_blocks or None,
                    image_label_template=image_label_template,
                    image_max_tokens=image_max_tokens,
                    interrupt_check=eff_interrupt,
                    cancel_token=cancel_token,
                    on_event=on_event,
                    validator=_run_validator,
                    repair_prompt_builder=lambda first_err, r: build_repair_user_prompt(
                        str(first_err),
                        is_fresh_mode=is_fresh_mode,
                        use_native=use_native,
                        resolved_mode=resolved_mode,
                        allowed_sections=allowed_sections,
                        orig_section_names=[c.name for c in orig_chunks],
                    ),
                    repair_on_error=True,
                    max_tokens_msg=lambda first_err: (
                        f"heylook stopped at max_tokens before completing a valid rewrite ({first_err}). "
                        "Raise max_tokens or switch thinking to 'off' / lower reasoning_effort."
                    ),
                )
            except ValidationRepairError as second_err:
                raise ValueError(
                    f"MiniMaxH3AutoEditPrompt validation failed after 1 repair attempt: {second_err}"
                ) from second_err
            thinking_parts.extend(new_thinking)
            body_sys_txt, _body_media_cnt = _extract_system_text(final_req_body.get("system"))
            if body_sys_txt:
                effective_sys_for_hash = body_sys_txt
        except BaseException:
            if cancel_token is not None and cancel_token.is_cancelled:
                cancel_token.check()
            raise
        finally:
            if cancel_token is not None and attached_tok:
                cancel_token.detach_client(req_client)

    prov_settings = settings_set_fields(
        eff_sampler_overrides,
        thinking=thinking,
        reasoning_effort=req_effort,
        thinking_budget=eff_budget,
    )
    if eff_loop_guard is not None:
        prov_settings["thinking_loop_guard"] = True
    provenance = build_heylook_provenance(
        requested_model=model,
        res=res,
        model_row=model_row,
        preset=eff_preset_name,
        system_source=sys_source,
        system_prompt=effective_sys_for_hash,
        request_body=final_req_body,
        thinking=thinking,
        reasoning_effort=req_effort,
        repair_used=repair_used,
        extra_usage=prior_usages,
        template_fields=preset_fields,
        settings_fields=prov_settings,
        image_meta=img_meta or None,
        image_kinds=image_kinds,
        sent_briefs=sent_briefs,
    )

    telem = format_heylook_report(
        res,
        resolved_mode=f"{rewrite_mode}/{resolved_scope}",
        system_source=sys_source,
        concept=concept_brief.stem if concept_brief else None,
    )
    delta_words = validated["edit_words"] - validated["orig_words"]
    delta_sign = "+" if delta_words >= 0 else ""
    report_base = (
        f"{telem} words={validated['orig_words']}->{validated['edit_words']}({delta_sign}{delta_words}) "
        f"changed={','.join(validated['changed_sections'])}"
        + (" [repaired]" if repair_used else "")
        + (f" reverted={','.join(validated['reverted_locked'])}" if validated["reverted_locked"] else "")
    )
    think_trace = "\n\n---\n\n".join(thinking_parts)

    cache_entry = {
        "original_prompt": validated["edited_prompt"] if is_fresh_mode else orig_norm,
        "edited_prompt": validated["edited_prompt"],
        "axes": validated["axes"],
        "changed_sections": validated["changed_sections"],
        "edit_lines": validated["edit_lines_text"],
        "thinking": think_trace,
        "report_base": report_base,
        "repair_used": repair_used,
        "resolved_scope": resolved_scope,
        "stream_result": res,
        "orig_words": validated["orig_words"],
        "edit_words": validated["edit_words"],
        "provenance": provenance,
    }
    if use_cache:
        _REWRITE_CACHE[cache_key] = cache_entry
        if (
            fast_cache_key is not None
            and not eff_preset_name
            and str(model_row.get("id") or "") == eff_model_cache
        ):
            _REWRITE_CACHE[fast_cache_key] = cache_entry
        while len(_REWRITE_CACHE) > _CACHE_MAXSIZE:
            _REWRITE_CACHE.popitem(last=False)

    plan = compile_edit_plan(
        axes=validated["axes"],
        changed_sections=validated["changed_sections"],
        take_mode=take_mode,
        timing=timing,
        has_references_or_ref2va=has_refs,
        is_sectioned=is_sectioned,
        concept_brief=concept_brief,
        has_synthetic_video=manifest.has_synthetic_video,
    )
    if plan.auto_fast_1x:
        full_report = (
            f"{report_base} | take={take_mode}(auto_fast_1x,step0={plan.first_step},streams=both,"
            f"rel={plan.ref_end_percent:g},timing={plan.temporal_curve})"
        )
    else:
        full_report = (
            f"{report_base} | take={take_mode}(step0={plan.first_step},streams={plan.streams},"
            f"rel={plan.ref_end_percent:g},timing={plan.temporal_curve})"
        )
    return {
        **cache_entry,
        "edit_plan": plan,
        "cache_hit": False,
        "report": full_report,
        **({"model_fallback_warning": model_fallback_warning} if model_fallback_warning else {}),
    }


class MiniMaxH3AutoEditPrompt(io.ComfyNode):
    """Auto-rewrite an H3 prompt via local/LAN `heylook` and emit a 4-axis `edit_plan` for `EditGuider`."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AutoEditPrompt",
            display_name="MiniMax H3 Auto Edit Prompt (heylook)",
            category="conditioning/minimax",
            description=(
                "Rewrites an H3 video or image prompt from a pre-created concept card (.toml) and/or "
                "free-text edit_intent via a local or LAN heylookitsanllm server (/v1/messages), "
                "enforcing deterministic tag/dialogue/section guardrails and emitting a 4-axis edit_plan "
                "wire for MiniMaxH3EditGuider and MiniMaxH3ReleaseReferences."
            ),
            inputs=[
                io.String.Input(
                    "original",
                    multiline=True,
                    default="",
                    tooltip=(
                        "Base prompt as written. Wire from the same text node feeding the original "
                        "conditioning node so original and edited branches stay synchronized."
                    ),
                ),
                io.Combo.Input(
                    "concept",
                    options=list_concept_options(),
                    default="none",
                    tooltip=(
                        "Optional pre-created concept (.toml under data/edit_concepts/, "
                        "data/control_vectors/, or prompt_bank/control_vectors/). Can be combined "
                        "with edit_intent below, or left 'none' when using edit_intent alone."
                    ),
                ),
                io.String.Input(
                    "edit_intent",
                    multiline=True,
                    default="",
                    tooltip=(
                        "Optional free-text editing instruction (used alone or on top of 'concept')."
                    ),
                ),
                io.Combo.Input(
                    "take_mode",
                    options=list(TAKE_MODES),
                    default="auto",
                    tooltip=(
                        "'auto' lets the 4-axis classifier set first_step, streams, and reference "
                        "release; 'fast_1x' forces a 1-pass (scale=1.0) EditGuider shortcut; "
                        "'lock_take' pins step-0 actor/layout (first_step=1/2); 'allow_reshoot' "
                        "allows full step-0 restaging; 'manual_widgets' ignores edit_plan overrides."
                    ),
                ),
                io.Combo.Input(
                    "timing",
                    options=list(TIMING_MODES),
                    default="auto",
                    tooltip=(
                        "Temporal envelope ([F, 1, 1]) applied inside MiniMaxH3EditGuider: 'auto' uses "
                        "the classified curve ('whole_clip', 'ramp_in', 'sudden_midclip', 'second_half'); "
                        "auto-collapses to no-op on single-frame stills."
                    ),
                ),
                io.Boolean.Input(
                    "enabled",
                    default=True,
                    tooltip=(
                        "Call heylook to rewrite 'original'. Turn off for an offline passthrough with "
                        "zero network I/O."
                    ),
                ),
                io.String.Input(
                    "base_url",
                    default="",
                    tooltip=(
                        "Optional heylook server URL override. Leave blank to read H3_HEYLOOK_URL from "
                        "your environment / gitignored h3.env, falling back to http://127.0.0.1:8000."
                    ),
                ),
                io.String.Input(
                    "model",
                    default="",
                    tooltip=(
                        "Optional model id from GET /v1/models. Leave blank to auto-select a served "
                        "'chat' model (plus 'vision' when images are wired), preferring resident models."
                    ),
                ),
                io.Combo.Input(
                    "thinking",
                    options=list(THINKING_MODES),
                    default="model default",
                    tooltip=(
                        "Thinking switch on models advertising 'thinking'. Thinking blocks are routed "
                        "to the 'thinking' output and never reach H3 conditioning."
                    ),
                ),
                io.String.Input(
                    "reasoning_effort",
                    default="",
                    tooltip=(
                        "Optional model-specific reasoning depth word (from the model's engine.thinking.depth.values). "
                        "Sent whenever non-blank and thinking is not 'off' (independent of sampler_mode), "
                        "capability-gated and omitted on models without depth support (e.g. Gemma-4). "
                        "Leave blank for model/preset default."
                    ),
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Seed forwarded to heylook (when supported) and ComfyUI node caching.",
                ),
                io.Autogrow.Input(
                    "images",
                    optional=True,
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, MAX_AUTO_EDIT_IMAGES + 1)],
                        min=0,
                    ),
                    tooltip=(
                        "Optional reference stills (<Picture 1..4>) for vision-grounded rewrites on "
                        "ref2va/i2va (downscaled client-side to <= 2048 px)."
                    ),
                ),
                io.Combo.Input(
                    "target_scope",
                    options=list(TARGET_SCOPES),
                    default="auto",
                    optional=True,
                    tooltip=(
                        "Which sections heylook may modify; unselected sections are copied "
                        "byte-for-byte from original."
                    ),
                ),
                io.Combo.Input(
                    "rewrite_mode",
                    options=list(REWRITE_MODES),
                    default="section_edits",
                    optional=True,
                    tooltip=(
                        "'section_edits' (default, handles sparse and dense prompts) rewrites only "
                        "changed sections in Markdown (`## section: ...`); 'edit_lines' emits old -> new "
                        "lines validated via MiniMaxH3PromptEdit."
                    ),
                ),
                io.Boolean.Input(
                    "allow_retention_relax",
                    default=True,
                    optional=True,
                    tooltip=(
                        "Allow relaxing retention_analysis from fully_preserved to partially_preserved "
                        "when visual appearance/wardrobe/medium changes on ref2va."
                    ),
                ),
                io.Int.Input(
                    "exemplar_count",
                    default=3,
                    min=1,
                    max=6,
                    optional=True,
                    tooltip="Number of few-shot [[pair]] / [[example]] items included from 'concept'.",
                ),
                io.String.Input(
                    "preset",
                    default="",
                    optional=True,
                    tooltip="Optional preset name or id from GET /v1/presets on heylook.",
                ),
                io.Combo.Input(
                    "sampler_mode",
                    options=list(SAMPLER_MODES),
                    default="heylook / preset default",
                    optional=True,
                    tooltip="'heylook / preset default' uses server cascade; 'custom' sends temperature and max_tokens.",
                ),
                io.Float.Input(
                    "temperature",
                    default=0.7,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    optional=True,
                    tooltip="Sampling temperature sent when sampler_mode is 'custom'.",
                ),
                io.Int.Input(
                    "max_tokens",
                    default=4096,
                    min=64,
                    max=32768,
                    step=64,
                    optional=True,
                    tooltip="Maximum output tokens sent when sampler_mode is 'custom'.",
                ),
                io.String.Input(
                    "custom_system_prompt",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Optional editable override for the auto-edit system prompt.",
                ),
                io.String.Input(
                    "thinking_budget",
                    default="",
                    optional=True,
                    tooltip=(
                        "Blank = model/preset default; 'uncapped' (or '0') = clear server token cap; "
                        "positive integer = token cap."
                    ),
                ),
                io.Combo.Input(
                    "thinking_loop_guard",
                    options=list(THINKING_LOOP_GUARD_OPTIONS),
                    default="model default",
                    optional=True,
                    tooltip="Loop guard for MLX thinking loops ('model default' inherits server/preset).",
                ),
            ],
            outputs=[
                io.String.Output(display_name="original_prompt"),
                io.String.Output(display_name="edited_prompt"),
                H3EditPlan.Output(display_name="edit_plan"),
                io.String.Output(display_name="edit_lines"),
                io.String.Output(display_name="thinking"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
        cls,
        original: str = "",
        concept: str = "none",
        edit_intent: str = "",
        take_mode: str = "auto",
        timing: str = "auto",
        enabled: bool = True,
        base_url: str = "",
        model: str = "",
        thinking: str = "model default",
        reasoning_effort: str = "",
        seed: int = 0,
        images: Any = None,
        target_scope: str = "auto",
        rewrite_mode: str = "section_edits",
        allow_retention_relax: bool = True,
        exemplar_count: int = 3,
        preset: str = "",
        sampler_mode: str = "heylook / preset default",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        custom_system_prompt: str = "",
        thinking_budget: str = "",
        thinking_loop_guard: str = "model default",
        **kwargs: Any,
    ) -> str:
        return compute_expander_fingerprint(
            node_id="MiniMaxH3AutoEditPrompt",
            enabled=bool(enabled),
            base_url=base_url,
            model=model,
            preset=preset,
            concept=concept,
            custom_system_prompt=custom_system_prompt,
            local_prompt_dirs=(_SYSTEM_PROMPTS_DIR, _VIDEO_SYSTEM_PROMPTS_DIR, _IMAGE_SYSTEM_PROMPTS_DIR),
            settings={
                "concept": concept,
                "take_mode": take_mode,
                "timing": timing,
                "model": model,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
                "seed": seed,
                "target_scope": target_scope,
                "rewrite_mode": rewrite_mode,
                "allow_retention_relax": bool(allow_retention_relax),
                "exemplar_count": exemplar_count,
                "preset": preset,
                "sampler_mode": sampler_mode,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "thinking_budget": thinking_budget,
                "thinking_loop_guard": thinking_loop_guard,
            },
        )

    @classmethod
    def execute(
        cls,
        original: str = "",
        concept: str = "none",
        edit_intent: str = "",
        take_mode: str = "auto",
        timing: str = "auto",
        enabled: bool = True,
        base_url: str = "",
        model: str = "",
        thinking: str = "model default",
        reasoning_effort: str = "",
        seed: int = 0,
        images: io.Autogrow.Type = None,
        target_scope: str = "auto",
        rewrite_mode: str = "section_edits",
        allow_retention_relax: bool = True,
        exemplar_count: int = 3,
        preset: str = "",
        sampler_mode: str = "heylook / preset default",
        temperature: float = 0.7,
        max_tokens: int = 4096,
        custom_system_prompt: str = "",
        thinking_budget: str = "",
        thinking_loop_guard: str = "model default",
    ) -> io.NodeOutput:
        res = run_auto_edit_rewrite(
            original=original,
            concept=concept,
            edit_intent=edit_intent,
            take_mode=take_mode,
            timing=timing,
            enabled=enabled,
            base_url=base_url,
            model=model,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            seed=seed,
            images=images,
            target_scope=target_scope,
            rewrite_mode=rewrite_mode,
            allow_retention_relax=allow_retention_relax,
            exemplar_count=exemplar_count,
            preset=preset,
            sampler_mode=sampler_mode,
            temperature=temperature,
            max_tokens=max_tokens,
            custom_system_prompt=custom_system_prompt,
            thinking_budget=thinking_budget,
            thinking_loop_guard=thinking_loop_guard,
        )
        return io.NodeOutput(
            res["original_prompt"],
            res["edited_prompt"],
            res["edit_plan"],
            res["edit_lines"],
            res["thinking"],
            res["report"],
        )


def build_auto_edit_catalog(base_url: str = "") -> dict[str, Any]:
    """Return concept stems plus best-effort live `heylook` models & presets for UI autofill."""
    heylook_info = probe_heylook_server_info(base_url, fallback_env=True)
    try:
        try:
            from . import heylook_presets as _hp
        except ImportError:
            import heylook_presets as _hp
        canonical_presets = _hp.build_canonical_presets_map(base_url, heylook_info)
    except Exception:
        canonical_presets = {}
    return {
        "concepts": list_concept_options(),
        "canonical_presets": canonical_presets,
        "heylook": heylook_info,
    }


def register_auto_edit_routes() -> None:
    """Register `GET /h3_auto_edit/catalog` and shared `/h3_heylook/presets/*` routes on ComfyUI."""
    try:
        try:
            from . import heylook_presets as _hp
        except ImportError:
            import heylook_presets as _hp
        _hp.register_heylook_preset_routes()
    except Exception:
        pass
    try:
        import asyncio
        from aiohttp import web
        from server import PromptServer
    except Exception:
        return
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return

    async def auto_edit_catalog(request: web.Request) -> web.Response:
        base_url = request.query.get("base_url", "")
        payload = await asyncio.to_thread(build_auto_edit_catalog, base_url)
        return web.json_response(payload)

    instance.routes.get("/h3_auto_edit/catalog")(auto_edit_catalog)
