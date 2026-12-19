"""Standalone `MiniMaxH3ReleaseReferences` node and DiT PackedLayout release wrapper.

Independent of control vectors (v3 encoder steering or plain prompts): drops
visual reference/keyframe/guide conditioning rows (`ref_img` / `cond`) and
timeline audio-guide islands (`cond_audio`) after their release step without
disturbing 3D RoPE positions or `<Audio N>` `ref_audio` rows.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import weakref
from typing import Any, Mapping, Sequence

import torch
from comfy.patcher_extension import WrappersMP
from comfy_api.latest import io

try:
    from ._steering_shim import ensure_steering_pkg as _ensure_steering_pkg
except ImportError:
    from _steering_shim import ensure_steering_pkg as _ensure_steering_pkg

_ensure_steering_pkg()

from steering import hooks as _steer_hooks  # noqa: E402
from steering.constants import import_repo_module as _repo  # noqa: E402

_h3_layout = _repo("h3_layout")

logger = logging.getLogger("h3_release_references")

RELEASE_WRAPPER_KEY = "h3_release_references"
H3EditPlan = io.Custom("MINIMAX_H3_EDIT_PLAN")


@dataclasses.dataclass(frozen=True)
class ReleaseReferencesSpec:
    vector_name: str = "none"
    strength: float = 0.0
    ref_vae_end_percent: float = 1.0
    ref_vae_aug: float = 0.999
    audio_cond_end_percent: float = 1.0
    audio_cond_aug: float = 1.0
    video_ref_end_percent: float = 1.0
    guide_cond_end_percent: float = 1.0


def _is_minimax_h3(diffusion_model: Any) -> bool:
    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except ImportError:
        return False
    return isinstance(diffusion_model, MiniMaxH3Model)


def _is_minimax_h3_image(diffusion_model: Any) -> bool:
    try:
        from comfy.ldm.minimax.model import MiniMaxH3ImageModel
    except ImportError:
        return False
    return isinstance(diffusion_model, MiniMaxH3ImageModel)


def _validate_float_bounds(
    name: str,
    val: Any,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if lo is not None and fval < lo:
        raise ValueError(f"{name} must be >= {lo}, got {val!r}")
    if hi is not None and fval > hi:
        raise ValueError(f"{name} must be <= {hi}, got {val!r}")
    return fval


def _stream_time(timestep: Any) -> float | None:
    if timestep is None:
        return None
    if isinstance(timestep, torch.Tensor):
        raw = float(timestep.detach().flatten()[0].item())
    elif isinstance(timestep, (list, tuple)):
        raw = float(timestep[0])
    else:
        raw = float(timestep)
    return 1.0 - max(raw / 1000.0, 1e-6)


def _audio_stream_time(
    timestep: Any,
    transformer_options: Mapping[str, Any] | None = None,
    *,
    default_shift_video: float = 12.0,
    default_shift_audio: float = 3.0,
) -> float | None:
    if timestep is None:
        return None
    if isinstance(timestep, torch.Tensor):
        raw = float(timestep.detach().flatten()[0].item())
    elif isinstance(timestep, (list, tuple)):
        raw = float(timestep[0])
    else:
        raw = float(timestep)
    sigma_v = max(raw / 1000.0, 1e-6)
    t_opts = transformer_options or {}
    shift_v = float(t_opts.get("minimax_h3_sigma_shift_video", default_shift_video))
    shift_a = float(t_opts.get("minimax_h3_sigma_shift_audio", default_shift_audio))
    denom_from = shift_v + sigma_v * (1.0 - shift_v)
    base = sigma_v / denom_from if denom_from != 0.0 else sigma_v
    denom_to = 1.0 + (shift_a - 1.0) * base
    sigma_a = (shift_a * base / denom_to) if denom_to != 0.0 else base
    return 1.0 - sigma_a


def _has_visual_cond(payload: Mapping[str, Any]) -> bool:
    if payload.get("cond_video_latents"):
        return True
    for r in payload.get("refs") or ():
        if isinstance(r, Mapping) and (
            "latent" in r
            or r.get("kind") in ("image", "video", "video_audio")
            or r.get("type") == "image"
        ):
            return True
    for kf in payload.get("keyframes") or ():
        if isinstance(kf, Mapping) and kf.get("latent") is not None:
            return True
    return False


def _has_video_ref_cond(payload: Mapping[str, Any]) -> bool:
    for r in payload.get("refs") or ():
        if isinstance(r, Mapping) and r.get("kind") in ("video", "video_audio"):
            return True
    return False


def _total_frames_for_latent_t(latent_t: int) -> int:
    if latent_t <= 0:
        return 0
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN

    return sum(int(FRAME_PER_TOKEN[k % 5]) for k in range(int(latent_t)))


def _is_midclip_guide_kf(kf: Mapping[str, Any], total_frames: int) -> bool:
    if kf.get("latent") is None or total_frames <= 2:
        return False
    idx = int(kf.get("resolved_frame_index", 0))
    return 0 < idx < (total_frames - 1)


def _has_midclip_guide_cond(payload: Mapping[str, Any], total_frames: int) -> bool:
    for kf in payload.get("keyframes") or ():
        if isinstance(kf, Mapping) and _is_midclip_guide_kf(kf, total_frames):
            return True
    return False


def _cond_keep_mask(
    keyframes: Any, total_frames: int, *, drop_midclip_guide: bool
) -> tuple[bool, ...]:
    return tuple(
        not (drop_midclip_guide and _is_midclip_guide_kf(kf, total_frames))
        for kf in (keyframes or ())
        if isinstance(kf, Mapping) and kf.get("latent") is not None
    )


def _ref_img_segment_kinds(refs: Any) -> list[str]:
    return [
        str(r.get("kind"))
        for r in (refs or ())
        if isinstance(r, Mapping) and r.get("kind") in ("image", "video", "video_audio")
    ]


def _keyframe_audio_count(keyframes: Any) -> int:
    return sum(
        1
        for kf in (keyframes or ())
        if isinstance(kf, Mapping) and kf.get("audio_latent") is not None
    )


def _has_guide_audio_cond(payload: Mapping[str, Any]) -> bool:
    if _keyframe_audio_count(payload.get("keyframes")) > 0:
        return True
    layout = payload.get("layout")
    if hasattr(layout, "segments"):
        return any(kind == "cond_audio" for _a, _b, kind in layout.segments)
    return False


def _has_any_audio_cond(payload: Mapping[str, Any]) -> bool:
    if payload.get("cond_audio_latents") or _has_guide_audio_cond(payload):
        return True
    for r in payload.get("refs") or ():
        if isinstance(r, Mapping) and (
            r.get("audio_latent") is not None or r.get("kind") in ("audio", "video_audio")
        ):
            return True
    return False


def _strip_cond_entries(
    keyframes: Any,
    refs: Any,
    *,
    drop_visual: bool,
    drop_guide_audio: bool,
    drop_video_ref: bool = False,
    drop_midclip_guide: bool = False,
    total_frames: int = 0,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    kept_kf: list[dict[str, Any]] = []
    for kf in keyframes or ():
        if not isinstance(kf, Mapping):
            continue
        drop_this_vis = bool(
            drop_visual or (drop_midclip_guide and _is_midclip_guide_kf(kf, total_frames))
        )
        has_vis = (not drop_this_vis) and (kf.get("latent") is not None)
        has_aud = (not drop_guide_audio) and (kf.get("audio_latent") is not None)
        if has_vis or has_aud:
            entry = dict(kf)
            if drop_this_vis:
                entry.pop("latent", None)
            if drop_guide_audio:
                entry.pop("audio_latent", None)
            kept_kf.append(entry)

    if not drop_visual and not drop_video_ref:
        kept_refs = [dict(blk) for blk in (refs or ()) if isinstance(blk, Mapping)]
        return (kept_kf or None), (kept_refs or None)

    kept_refs = []
    for blk in refs or ():
        if not isinstance(blk, Mapping):
            continue
        kind = blk.get("kind")
        if kind == "audio":
            kept_refs.append(dict(blk))
        elif kind == "image" and not drop_visual:
            kept_refs.append(dict(blk))
        elif (
            kind == "video_audio"
            and int(blk.get("ref_audio_t", 0) or 0) > 0
            and blk.get("audio_latent") is not None
        ):
            audio_only = {
                k: v
                for k, v in blk.items()
                if k not in ("latent", "latent_t", "latent_h", "latent_w")
            }
            audio_only["kind"] = "audio"
            kept_refs.append(audio_only)
        elif not drop_visual and not drop_video_ref:
            kept_refs.append(dict(blk))

    return (kept_kf or None), (kept_refs or None)


def _extract_codec_prune_text_rows(payload: Mapping[str, Any]):
    """Read `codec_prune_text_rows` from top-level `payload` or any ref block before stripping."""
    tr = payload.get("codec_prune_text_rows")
    if tr is not None:
        return tr
    for blk in payload.get("refs") or ():
        if not isinstance(blk, Mapping):
            continue
        tr = blk.get("codec_prune_text_rows")
        if tr is not None:
            return tr
        entry = blk.get("codec_prune")
        if entry is not None:
            etr = getattr(entry, "text_rows", None)
            if etr is not None:
                return etr
    return None


def _drop_cond_from_layout(
    orig_layout: Any,
    *,
    drop_visual: bool,
    drop_guide_audio: bool,
    drop_video_ref: bool = False,
    ref_img_kinds: Sequence[str] | None = None,
    drop_midclip_guide: bool = False,
    cond_keep_mask: Sequence[bool] | None = None,
) -> tuple[Any, int, int]:
    if not (
        hasattr(orig_layout, "segments")
        and hasattr(orig_layout, "position_ids")
        and hasattr(orig_layout, "signature")
    ):
        return orig_layout, 0, 0

    eff_drop_vid_ref = bool(drop_video_ref and not drop_visual)
    eff_drop_guide = bool(drop_midclip_guide and not drop_visual)
    kinds_seq = tuple(ref_img_kinds or ())
    cond_keep = tuple(cond_keep_mask) if cond_keep_mask is not None else ()

    dropped_vis = 0
    dropped_aud = 0
    ref_idx_scan = 0
    cond_idx_scan = 0
    drop_indices: set[int] = set()
    for seg_i, (a, b, kind) in enumerate(orig_layout.segments):
        n = int(b) - int(a)
        if kind == "ref_img":
            rk = kinds_seq[ref_idx_scan] if ref_idx_scan < len(kinds_seq) else None
            ref_idx_scan += 1
            if drop_visual or (eff_drop_vid_ref and rk in ("video", "video_audio")):
                dropped_vis += n
                drop_indices.add(seg_i)
        elif kind == "cond":
            keep_cond = cond_keep[cond_idx_scan] if cond_idx_scan < len(cond_keep) else True
            cond_idx_scan += 1
            if drop_visual or (eff_drop_guide and not keep_cond):
                dropped_vis += n
                drop_indices.add(seg_i)
        elif kind == "cond_audio" and drop_guide_audio:
            dropped_aud += n
            drop_indices.add(seg_i)

    if dropped_vis == 0 and dropped_aud == 0:
        return orig_layout, 0, 0

    released, _ = _h3_layout.drop_layout_segments(orig_layout, drop_indices)
    return released, dropped_vis, dropped_aud


def _make_release_wrapper(
    specs: tuple[ReleaseReferencesSpec, ...],
    *,
    default_shift_video: float = 12.0,
    default_shift_audio: float = 3.0,
):
    logged_ref_notes: set[str] = set()
    released_layout_cache: weakref.WeakKeyDictionary[
        Any,
        dict[tuple[bool, bool, bool, bool], tuple[Any, int, int]],
    ] = weakref.WeakKeyDictionary()

    def wrapper(executor, x, timestep, context, transformer_options={}, **kwargs):
        if not specs:
            return executor(x, timestep, context, transformer_options, **kwargs)

        payload = kwargs.get("minimax_payload") or {}
        call_kwargs = dict(kwargs)
        min_ref_end = min((sp.ref_vae_end_percent for sp in specs), default=1.0)
        min_ref_aug = min((sp.ref_vae_aug for sp in specs), default=0.999)
        min_aud_end = min((sp.audio_cond_end_percent for sp in specs), default=1.0)
        min_aud_aug = min((sp.audio_cond_aug for sp in specs), default=1.0)
        min_vid_ref_end = min((sp.video_ref_end_percent for sp in specs), default=1.0)
        min_guide_end = min((sp.guide_cond_end_percent for sp in specs), default=1.0)

        live_policy = (
            transformer_options.get("_h3_live_policy")
            if isinstance(transformer_options, dict)
            else None
        )
        pol_vid_end = getattr(live_policy, "recommended_video_end_percent", None) if live_policy is not None else None
        is_av_x = isinstance(x, (list, tuple)) and len(x) >= 2
        eff_ref_end = (
            min(min_ref_end, max(0.05, float(pol_vid_end)))
            if (is_av_x and pol_vid_end is not None and float(pol_vid_end) < 0.40)
            else min_ref_end
        )
        eff_vid_end = (
            min(eff_ref_end, min_vid_ref_end, max(0.05, min(1.0, float(pol_vid_end))))
            if pol_vid_end is not None
            else min(eff_ref_end, min_vid_ref_end)
        )
        eff_guide_end = min(eff_ref_end, min_guide_end)

        latent_t = 0
        if is_av_x and torch.is_tensor(x[0]) and x[0].ndim == 5:
            latent_t = int(x[0].shape[2])
        elif torch.is_tensor(x) and x.ndim == 5:
            latent_t = int(x.shape[2])
        else:
            lay_pre = payload.get("layout")
            sig_pre = getattr(lay_pre, "signature", None)
            if sig_pre is not None and len(sig_pre) >= 2:
                latent_t = int(sig_pre[1])
        total_frames = _total_frames_for_latent_t(latent_t) if eff_guide_end < 1.0 else 0

        has_vis_cond = _has_visual_cond(payload) if (eff_ref_end < 1.0 or min_ref_aug < 0.999) else False
        has_vid_ref_cond = _has_video_ref_cond(payload) if eff_vid_end < 1.0 else False
        has_guide_cond = _has_midclip_guide_cond(payload, total_frames) if eff_guide_end < 1.0 else False
        has_guide_aud = _has_guide_audio_cond(payload) if min_aud_end < 1.0 else False
        has_any_aud = _has_any_audio_cond(payload) if min_aud_aug < 1.0 else False

        vis_active = (
            _steer_hooks.step_in_window(transformer_options, timestep, 0.0, eff_ref_end)
            if (has_vis_cond and eff_ref_end < 1.0)
            else True
        )
        drop_vis = bool(has_vis_cond and not vis_active)
        vid_ref_active = (
            _steer_hooks.step_in_window(transformer_options, timestep, 0.0, eff_vid_end)
            if (has_vid_ref_cond and not drop_vis and eff_vid_end < 1.0)
            else True
        )
        guide_active = (
            _steer_hooks.step_in_window(transformer_options, timestep, 0.0, eff_guide_end)
            if (has_guide_cond and not drop_vis and eff_guide_end < 1.0)
            else True
        )
        aud_active = (
            _steer_hooks.step_in_window(transformer_options, timestep, 0.0, min_aud_end)
            if (has_guide_aud and min_aud_end < 1.0)
            else True
        )
        drop_vid_ref = bool(has_vid_ref_cond and not drop_vis and not vid_ref_active)
        drop_guide = bool(has_guide_cond and not drop_vis and not guide_active)
        drop_aud = bool(has_guide_aud and not aud_active)
        want_vis_aug = bool(has_vis_cond and not drop_vis and min_ref_aug < 0.999 and is_av_x)
        want_aud_aug = bool(has_any_aud and min_aud_aug < 1.0 and is_av_x)

        if drop_vis or drop_vid_ref or drop_guide or drop_aud or want_vis_aug or want_aud_aug:
            new_payload = dict(payload)
            if drop_vis or drop_vid_ref or drop_guide or drop_aud:
                orig_layout = _h3_layout.ensure_packed_layout(
                    payload.get("layout"), x, context, payload
                )
                ref_img_kinds = _ref_img_segment_kinds(payload.get("refs")) if drop_vid_ref else ()
                cond_keep = (
                    _cond_keep_mask(
                        payload.get("keyframes"), total_frames, drop_midclip_guide=True
                    )
                    if drop_guide
                    else ()
                )
                flags_key = (drop_vis, drop_vid_ref, drop_guide, drop_aud)
                per_layout = None
                if orig_layout is not None:
                    try:
                        per_layout = released_layout_cache.get(orig_layout)
                    except TypeError:
                        per_layout = None
                cache_entry = per_layout.get(flags_key) if per_layout is not None else None
                if cache_entry is not None:
                    cached_layout, dropped_vis_rows, dropped_aud_rows = cache_entry
                    released_layout = orig_layout if cached_layout is None else cached_layout
                else:
                    released_layout, dropped_vis_rows, dropped_aud_rows = _drop_cond_from_layout(
                        orig_layout,
                        drop_visual=drop_vis,
                        drop_guide_audio=drop_aud,
                        drop_video_ref=drop_vid_ref,
                        ref_img_kinds=ref_img_kinds,
                        drop_midclip_guide=drop_guide,
                        cond_keep_mask=cond_keep,
                    )
                    if orig_layout is not None:
                        try:
                            if per_layout is None:
                                per_layout = {}
                                released_layout_cache[orig_layout] = per_layout
                            cached_layout = None if released_layout is orig_layout else released_layout
                            per_layout[flags_key] = (
                                cached_layout,
                                dropped_vis_rows,
                                dropped_aud_rows,
                            )
                        except TypeError:
                            pass
                prune_text_rows = _extract_codec_prune_text_rows(payload)
                kept_kf, kept_refs = _strip_cond_entries(
                    payload.get("keyframes"),
                    payload.get("refs"),
                    drop_visual=drop_vis,
                    drop_guide_audio=drop_aud,
                    drop_video_ref=drop_vid_ref,
                    drop_midclip_guide=drop_guide,
                    total_frames=total_frames,
                )

                if drop_vis:
                    new_payload["cond_video_latents"] = []
                elif drop_vid_ref or drop_guide:
                    orig_vid_lats = list(payload.get("cond_video_latents") or ())
                    if orig_vid_lats:
                        n_kf_vis = sum(
                            1
                            for kf in (payload.get("keyframes") or ())
                            if isinstance(kf, Mapping) and kf.get("latent") is not None
                        )
                        if n_kf_vis == 0 and orig_layout is not None:
                            n_kf_vis = sum(
                                1
                                for _a, _b, k in getattr(orig_layout, "segments", ())
                                if k == "cond"
                            )
                        kf_lats = orig_vid_lats[:n_kf_vis]
                        if drop_guide:
                            kept_kf_lats = [
                                lat
                                for idx_k, lat in enumerate(kf_lats)
                                if (cond_keep[idx_k] if idx_k < len(cond_keep) else True)
                            ]
                        else:
                            kept_kf_lats = kf_lats
                        ref_lats = orig_vid_lats[n_kf_vis:]
                        if drop_vid_ref:
                            ref_lat_kinds = [
                                str(r.get("kind"))
                                for r in (payload.get("refs") or ())
                                if isinstance(r, Mapping) and "latent" in r
                            ]
                            kept_ref_lats = [
                                lat
                                for lat, rk in zip(ref_lats, ref_lat_kinds)
                                if rk not in ("video", "video_audio")
                            ]
                        else:
                            kept_ref_lats = ref_lats
                        new_payload["cond_video_latents"] = kept_kf_lats + kept_ref_lats
                if drop_aud:
                    n_drop_aud = _keyframe_audio_count(payload.get("keyframes"))
                    if n_drop_aud == 0 and orig_layout is not None:
                        n_drop_aud = sum(
                            1
                            for _a, _b, k in getattr(orig_layout, "segments", ())
                            if k == "cond_audio"
                        )
                    orig_aud_lats = list(payload.get("cond_audio_latents") or ())
                    new_payload["cond_audio_latents"] = (
                        orig_aud_lats[n_drop_aud:] if n_drop_aud > 0 else []
                    )
                if kept_kf is not None:
                    new_payload["keyframes"] = kept_kf
                else:
                    new_payload.pop("keyframes", None)
                if kept_refs is not None:
                    new_payload["refs"] = kept_refs
                else:
                    new_payload.pop("refs", None)
                if prune_text_rows is not None:
                    new_payload["codec_prune_text_rows"] = prune_text_rows
                if orig_layout is not None:
                    new_payload["layout"] = released_layout

                if drop_vis and "ref_gated" not in logged_ref_notes:
                    logged_ref_notes.add("ref_gated")
                    logger.info(
                        "[h3] release_references ref_vae_end_percent=%.2f: released %d visual cond rows (PackedLayout seq_len %s -> %s, 3D RoPE preserved)",
                        min_ref_end,
                        dropped_vis_rows,
                        getattr(orig_layout, "seq_len", None),
                        getattr(released_layout, "seq_len", None),
                    )
                elif not drop_vis:
                    if drop_vid_ref and "vid_ref_gated" not in logged_ref_notes:
                        logged_ref_notes.add("vid_ref_gated")
                        logger.info(
                            "[h3] release_references video_end_percent=%.2f: released %d <Video N> rows while keeping <Picture N> (PackedLayout seq_len %s -> %s)",
                            eff_vid_end,
                            dropped_vis_rows,
                            getattr(orig_layout, "seq_len", None),
                            getattr(released_layout, "seq_len", None),
                        )
                    if drop_guide and "guide_gated" not in logged_ref_notes:
                        logged_ref_notes.add("guide_gated")
                        logger.info(
                            "[h3] release_references guide_end_percent=%.2f: released %d mid-clip guide rows (PackedLayout seq_len %s -> %s)",
                            eff_guide_end,
                            dropped_vis_rows,
                            getattr(orig_layout, "seq_len", None),
                            getattr(released_layout, "seq_len", None),
                        )
                if drop_aud and "aud_gated" not in logged_ref_notes:
                    logged_ref_notes.add("aud_gated")
                    logger.info(
                        "[h3] release_references audio_end_percent=%.2f: released %d guide-audio rows (ref_audio & 3D RoPE preserved)",
                        min_aud_end,
                        dropped_aud_rows,
                    )

            if want_vis_aug and _has_visual_cond(new_payload):
                stream_t = _stream_time(timestep)
                eff_aug = float(min_ref_aug) if stream_t is None else max(float(min_ref_aug), stream_t)
                new_payload["visual_cond_noise_aug"] = eff_aug
                if "ref_aug" not in logged_ref_notes:
                    logged_ref_notes.add("ref_aug")
                    logger.info("[h3] release_references ref_vae_aug=%.3f", min_ref_aug)

            if want_aud_aug and _has_any_audio_cond(new_payload):
                aud_t = _audio_stream_time(
                    timestep,
                    transformer_options,
                    default_shift_video=default_shift_video,
                    default_shift_audio=default_shift_audio,
                )
                eff_aud_aug = float(min_aud_aug) if aud_t is None else max(float(min_aud_aug), aud_t)
                new_payload["audio_cond_noise_aug"] = eff_aud_aug
                if "aud_aug" not in logged_ref_notes:
                    logged_ref_notes.add("aud_aug")
                    logger.info("[h3] release_references audio_clean_level=%.3f", min_aud_aug)

            call_kwargs["minimax_payload"] = new_payload

        return executor(x, timestep, context, transformer_options, **call_kwargs)

    return wrapper


def attach_release_references(
    model: Any,
    *,
    end_percent: float = 1.0,
    clean_level: float = 0.999,
    audio_end_percent: float = 1.0,
    audio_clean_level: float = 1.0,
    video_end_percent: float = 1.0,
    guide_end_percent: float = 1.0,
) -> Any:
    """Attach standalone `MiniMaxH3ReleaseReferences` wrapper on `model`."""
    dm = model.get_model_object("diffusion_model")
    if not _is_minimax_h3(dm):
        raise ValueError("MiniMaxH3ReleaseReferences requires a MiniMax H3 diffusion model")
    is_h3_img = _is_minimax_h3_image(dm)

    rvep_f = _validate_float_bounds("end_percent", end_percent, lo=0.0, hi=1.0)
    rva_f = _validate_float_bounds("clean_level", clean_level, lo=0.0, hi=1.0)
    acep_f = _validate_float_bounds("audio_end_percent", audio_end_percent, lo=0.0, hi=1.0)
    aca_f = _validate_float_bounds("audio_clean_level", audio_clean_level, lo=0.0, hi=1.0)
    vrep_f = _validate_float_bounds("video_end_percent", video_end_percent, lo=0.0, hi=1.0)
    gcep_f = _validate_float_bounds("guide_end_percent", guide_end_percent, lo=0.0, hi=1.0)

    if rva_f < 0.999 and is_h3_img:
        raise ValueError(
            "MiniMax-H3-Image hardcodes reference AdaLN timestep labels to 0.999 in ComfyUI core, "
            "so clean_level / ref_vae_aug < 0.999 would inject noise without updating the timestep "
            "label; use end_percent to release references and keep clean_level at 0.999"
        )
    if (acep_f < 1.0 or aca_f < 1.0) and is_h3_img:
        raise ValueError(
            "MiniMax-H3-Image has no audio stream, so audio_end_percent < 1.0 and "
            "audio_clean_level < 1.0 cannot be applied; keep both at 1.0"
        )
    if vrep_f < 1.0 and is_h3_img:
        raise ValueError(
            "MiniMax-H3-Image only accepts image references (<Picture N>), so "
            "video_end_percent < 1.0 cannot be applied; use end_percent to release "
            "image references and keep video_end_percent at 1.0"
        )
    if gcep_f < 1.0 and is_h3_img:
        raise ValueError(
            "MiniMax-H3-Image has no timeline guide keyframes, so "
            "guide_end_percent < 1.0 cannot be applied; use end_percent to release "
            "image references and keep guide_end_percent at 1.0"
        )

    m = model.clone()
    if rvep_f >= 1.0 and rva_f >= 0.999 and acep_f >= 1.0 and aca_f >= 1.0 and vrep_f >= 1.0 and gcep_f >= 1.0:
        return m

    def_shift_v = float(getattr(dm, "sigma_shift_video", 12.0))
    def_shift_a = float(getattr(dm, "sigma_shift_audio", 3.0))

    t_opts = m.model_options.setdefault("transformer_options", {})
    existing: tuple[ReleaseReferencesSpec, ...] = tuple(t_opts.get(RELEASE_WRAPPER_KEY, ()))
    spec = ReleaseReferencesSpec(
        ref_vae_end_percent=rvep_f,
        ref_vae_aug=rva_f,
        audio_cond_end_percent=acep_f,
        audio_cond_aug=aca_f,
        video_ref_end_percent=vrep_f,
        guide_cond_end_percent=gcep_f,
    )
    updated = existing + (spec,)
    t_opts[RELEASE_WRAPPER_KEY] = updated
    wrappers = m.wrappers.setdefault(WrappersMP.DIFFUSION_MODEL, {})
    wrappers[RELEASE_WRAPPER_KEY] = [
        _make_release_wrapper(
            updated,
            default_shift_video=def_shift_v,
            default_shift_audio=def_shift_a,
        )
    ]
    return m


class MiniMaxH3ReleaseReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReleaseReferences",
            display_name="MiniMax H3 Release References",
            category="model/conditioning/minimax",
            description=(
                "Controls when and how cleanly visual reference, keyframe, or guide-latent "
                "conditioning rows ('ref_img' / 'cond') and timeline audio-guide islands "
                "('cond_audio') hold the render. Independent of control vectors: works on "
                "plain prompts, MiniMaxH3EditGuider, and MiniMaxH3SteerEncoder alike."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input(
                    "end_percent",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "Fraction of steps [0.0, end_percent) where clean 3D Video VAE visual "
                        "conditioning rows ('ref_img' / 'cond') remain packed in the DiT sequence "
                        "(default 1.00 keeps them on every step). Lowering to 0.35-0.50 lets early "
                        "steps lock identity and composition from <Picture 1> while freeing later "
                        "steps to change wardrobe, props, or environment without dropping speaker/audio "
                        "references or shifting 3D RoPE."
                    ),
                ),
                io.Float.Input(
                    "clean_level",
                    default=0.999,
                    min=0.0,
                    max=1.0,
                    step=0.001,
                    optional=True,
                    tooltip=(
                        "Cleanliness share of the reference picture on the steps where it is held "
                        "(core's visual_cond_noise_aug; default 0.999 is an almost clean picture). "
                        "Lower values mix noise into the visual condition rows, clamped at "
                        "max(clean_level, stream_time) so condition rows are never noisier than "
                        "their timestep label. Across chained nodes, the lowest end_percent and "
                        "clean_level win."
                    ),
                ),
                io.Float.Input(
                    "audio_end_percent",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "Fraction of steps [0.0, audio_end_percent) where timeline audio-guide rows "
                        "('cond_audio' from MiniMaxH3GuideLatent) remain packed in the DiT sequence "
                        "(default 1.00 keeps them on every step; <Audio N> speaker/reference rows "
                        "'ref_audio' are always preserved). Lowering to 0.50 on 6-step Pika LCM "
                        "releases short foley islands after step 2 (before shift_audio=3.0 reaches "
                        "sigma_a=0.50) so they lock visual timing without muting inter-event ambience."
                    ),
                ),
                io.Float.Input(
                    "audio_clean_level",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.001,
                    optional=True,
                    tooltip=(
                        "Cleanliness share of audio conditioning rows on the steps where they are held "
                        "(core's audio_cond_noise_aug; default 1.0 matches AUDIO_COND_TIMESTEP). "
                        "Lower values mix noise into audio condition rows, clamped at "
                        "max(audio_clean_level, audio_stream_time) under shift_video/shift_audio so "
                        "rows are never noisier than their seg_t['cond_audio'] label. Core applies "
                        "audio_cond_noise_aug to both guide cond_audio and <Audio N> ref_audio rows, "
                        "so leave at 1.0 when keeping speaker voice references clean."
                    ),
                ),
                io.Float.Input(
                    "video_end_percent",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "Fraction of steps [0.0, min(end_percent, video_end_percent)) where <Video N> "
                        "visual reference rows ('ref_img' from kind in ('video', 'video_audio')) remain "
                        "packed in the DiT sequence (default 1.00 keeps them through end_percent). "
                        "Setting end_percent=1.0 and video_end_percent=0.50 holds <Picture N> subject "
                        "identity on every step while releasing synthetic or motion-transfer <Video N> "
                        "latents halfway through so H3 animates natural limb gait on later steps without "
                        "shifting 3D RoPE positions."
                    ),
                ),
                io.Float.Input(
                    "guide_end_percent",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip=(
                        "Fraction of steps [0.0, min(end_percent, guide_end_percent)) where mid-clip "
                        "visual guide rows ('cond' from MiniMaxH3GuideLatent strictly between frame 0 "
                        "and frame total_frames - 1) remain packed in the DiT sequence (default 1.00 "
                        "keeps them through end_percent). First_frame (0), last_frame (total_frames - 1), "
                        "<Picture N> / <Video N> refs, and timeline audio guides remain untouched, "
                        "allowing coarse mid-clip layout/pose anchoring early without late-step freeze."
                    ),
                ),
                H3EditPlan.Input(
                    "edit_plan",
                    optional=True,
                    tooltip=(
                        "Optional 4-axis EditPlan from MiniMaxH3AutoEditPrompt. Lowers end_percent to "
                        "min(end_percent, edit_plan.ref_end_percent) (for example 0.33 on silhouette-"
                        "deforming edits) unless edit_plan.manual_widgets is True."
                    ),
                ),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def validate_inputs(
        cls,
        end_percent=1.0,
        clean_level=0.999,
        audio_end_percent=1.0,
        audio_clean_level=1.0,
        video_end_percent=1.0,
        guide_end_percent=1.0,
        **kwargs,
    ) -> bool | str:
        try:
            if end_percent is not None:
                _validate_float_bounds("end_percent", end_percent, lo=0.0, hi=1.0)
            if clean_level is not None:
                _validate_float_bounds("clean_level", clean_level, lo=0.0, hi=1.0)
            if audio_end_percent is not None:
                _validate_float_bounds("audio_end_percent", audio_end_percent, lo=0.0, hi=1.0)
            if audio_clean_level is not None:
                _validate_float_bounds("audio_clean_level", audio_clean_level, lo=0.0, hi=1.0)
            if video_end_percent is not None:
                _validate_float_bounds("video_end_percent", video_end_percent, lo=0.0, hi=1.0)
            if guide_end_percent is not None:
                _validate_float_bounds("guide_end_percent", guide_end_percent, lo=0.0, hi=1.0)
        except Exception as exc:
            return str(exc)
        return True

    @classmethod
    def execute(
        cls,
        model,
        end_percent=1.0,
        clean_level=0.999,
        audio_end_percent=1.0,
        audio_clean_level=1.0,
        video_end_percent=1.0,
        guide_end_percent=1.0,
        edit_plan=None,
    ) -> io.NodeOutput:
        ep_f = _validate_float_bounds("end_percent", end_percent, lo=0.0, hi=1.0)
        vep_f = _validate_float_bounds("video_end_percent", video_end_percent, lo=0.0, hi=1.0)
        if edit_plan is not None:
            is_map = isinstance(edit_plan, Mapping)
            manual = bool(edit_plan.get("manual_widgets", False) if is_map else getattr(edit_plan, "manual_widgets", False))
            if not manual:
                plan_ep_raw = edit_plan.get("ref_end_percent", ep_f) if is_map else getattr(edit_plan, "ref_end_percent", ep_f)
                plan_ep = _validate_float_bounds("edit_plan.ref_end_percent", plan_ep_raw, lo=0.0, hi=1.0)
                ep_f = min(ep_f, plan_ep)
                plan_vep_raw = edit_plan.get("video_end_percent", vep_f) if is_map else getattr(edit_plan, "video_end_percent", vep_f)
                if plan_vep_raw is not None:
                    plan_vep = _validate_float_bounds("edit_plan.video_end_percent", plan_vep_raw, lo=0.0, hi=1.0)
                    vep_f = min(vep_f, plan_vep)
        m = attach_release_references(
            model,
            end_percent=ep_f,
            clean_level=_validate_float_bounds("clean_level", clean_level, lo=0.0, hi=1.0),
            audio_end_percent=_validate_float_bounds("audio_end_percent", audio_end_percent, lo=0.0, hi=1.0),
            audio_clean_level=_validate_float_bounds("audio_clean_level", audio_clean_level, lo=0.0, hi=1.0),
            video_end_percent=vep_f,
            guide_end_percent=_validate_float_bounds("guide_end_percent", guide_end_percent, lo=0.0, hi=1.0),
        )
        return io.NodeOutput(m)
