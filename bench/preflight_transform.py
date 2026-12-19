#!/usr/bin/env python3
"""Unified Non-Blocking Any-to-Any Transformation Preflight for MiniMax H3.

Inspects API workflow JSONs and/or raw media files (`SOURCES / REFS -> H3 DiT + Qwen + VAEs -> TARGET`)
and prints actual input/target properties side-by-side against what H3 expects across:
- Video & Image: 24.0 fps clock, causal [1,4,4,4,4] `17n + 5` VAE grid (`5..362f`),
  `39 + 51m` dual-clock lengths `(39, 90, 141, 192, 243, 294, 345)`, `32x32` alignment,
  trained `768` short edge / `1344x768` cap, `t=1` single-frame image mode, keyframe/V2V aspect.
- Latents: pre-sampled `.latent` path & mask freeze/regenerate roles (`MiniMaxH3AudioRefineMask`,
  `MiniMaxH3FreezeAudio*`, `MiniMaxH3MaskedSource`).
- Audio: delegates to `bench/preflight_audio.py` + `h3_audio_rules.py` (`32 kHz / 40 Hz`,
  `0.250 s` 5-clock alignment, `<= 15.0 s` Ref2VA budget, dual-mono stereo, headroom, HF air,
  flatness, and L/R coherence).

Non-blocking by design: reports all `PASS`, `WARN`, `INFO`, and `FAIL` diagnostics and
exits `0` by default (pass `--strict` or `--fail-on-error` for CI/script failure exit codes).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

REPO = Path(__file__).resolve().parent.parent
BENCH = Path(__file__).resolve().parent
for p in (str(REPO), str(BENCH), str(REPO / "workflows")):
    if p not in sys.path:
        sys.path.insert(0, p)

import h3_audio_rules as ar  # noqa: E402
import h3_config  # noqa: E402
import h3_env  # noqa: E402
import h3_rules  # noqa: E402
import preflight_audio as pa  # noqa: E402
import reference_order  # noqa: E402

h3_env.load()

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _as_link(val: Any) -> tuple[str, int] | None:
    if isinstance(val, list) and len(val) == 2 and not isinstance(val[1], bool) and isinstance(val[1], int):
        return str(val[0]), int(val[1])
    return None


def _is_ui_graph(raw: Any) -> bool:
    return isinstance(raw, dict) and isinstance(raw.get("nodes"), list)


def _node_ref_label(node: dict[str, Any], nid: str) -> str:
    return f"{node.get('class_type', '?')}#{nid}"


def _scrub_path_str(text: str) -> str:
    out = str(text)
    for env_key in ("H3_OUTPUT_DIR", "H3_COMFY_OUTPUT", "H3_INPUT_DIR", "H3_COMFY_INPUT", "H3_MODEL_STORE"):
        val = os.environ.get(env_key)
        if val and val in out:
            out = out.replace(val.rstrip("/"), f"${env_key}")
    home = str(Path.home())
    if home and home in out:
        out = out.replace(home, "$HOME")
    return out


def probe_media_file(path: Path) -> dict[str, Any]:
    """Probe disk metadata for an image, video, audio, or `.latent` file without ffmpeg."""
    if not path.is_file():
        return {"kind": "missing", "path": str(path)}
    suffix = path.suffix.lower()
    if suffix == ".latent":
        return {"kind": "latent", "bytes": int(path.stat().st_size)}
    if suffix in _IMAGE_EXTS:
        try:
            from PIL import Image

            with Image.open(path) as im:
                w, h = im.size
                return {"kind": "image", "width": int(w), "height": int(h), "mode": str(im.mode)}
        except Exception as exc:
            return {"kind": "image", "error": str(exc)}

    info: dict[str, Any] = {"kind": "unknown", "video": None, "audio": None}
    try:
        import av

        with av.open(str(path)) as c:
            if c.streams.video:
                vs = c.streams.video[0]
                rate = vs.average_rate or vs.base_rate
                fps = float(rate) if rate and float(rate) > 0 else None
                dur = float(vs.duration * vs.time_base) if (vs.duration and vs.time_base) else (
                    float(c.duration) / 1_000_000.0 if c.duration else None
                )
                nframes = int(vs.frames) if (vs.frames and int(vs.frames) > 0) else (
                    int(round(dur * fps)) if (dur and fps) else None
                )
                info["video"] = {
                    "codec": str(getattr(vs.codec_context, "name", None) or "unknown"),
                    "width": int(vs.width or 0),
                    "height": int(vs.height or 0),
                    "fps": fps,
                    "frames": nframes,
                    "duration_s": dur,
                }
            if c.streams.audio:
                aus = c.streams.audio[0]
                dur_a = float(aus.duration * aus.time_base) if (aus.duration and aus.time_base) else (
                    float(c.duration) / 1_000_000.0 if c.duration else None
                )
                info["audio"] = {
                    "codec": str(getattr(aus.codec_context, "name", None) or "unknown"),
                    "sample_rate": int(aus.rate or 0),
                    "channels": int(aus.channels or 0),
                    "duration_s": dur_a,
                }
        if info["video"] is not None:
            info["kind"] = "video"
        elif info["audio"] is not None:
            info["kind"] = "audio"
        return info
    except Exception as exc:
        info["error"] = str(exc)
        return info


def _resolution_canvas(ins: dict[str, Any]) -> tuple[int, int] | None:
    """(width, height) a `MiniMaxH3Resolution` node puts out, from its inputs as the API graph
    holds them (`resolution.py::MiniMaxH3Resolution.execute`); None when the canvas comes from the
    wired picture or the shape is unreadable."""
    shape = ins.get("shape")
    if shape == "custom":
        w, h = ins.get("shape.width"), ins.get("shape.height")
        if isinstance(w, int) and isinstance(h, int) and not isinstance(w, bool) and not isinstance(h, bool):
            return int(w), int(h)
        return None
    res = ins.get(f"shape.{shape}_resolution") if shape else None
    m = re.match(r"(\d+)x(\d+)", str(res or "").strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def _resolve_int(graph: dict[str, Any], val: Any, seen: set[str] | None = None) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    if isinstance(val, float) and val.is_integer():
        return int(val)
    link = _as_link(val)
    if link is None:
        return None
    nid, slot = link
    seen = set() if seen is None else set(seen)
    if nid in seen or nid not in graph:
        return None
    seen.add(nid)
    node = graph[nid]
    if not isinstance(node, dict):
        return None
    cls = str(node.get("class_type") or "")
    ins = node.get("inputs") or {}
    if cls == "MiniMaxH3Resolution":
        # Outputs by slot: width, height, the length snapped to the 17n + 5 grid. Its inputs hold
        # a length too, so the generic key scan below would read that for the width.
        if slot in (0, 1):
            canvas = _resolution_canvas(ins)
            return None if canvas is None else canvas[slot]
        if slot == 2:
            got = _resolve_int(graph, ins.get("length", 124), seen)
            return None if got is None else h3_rules.snap_length(got)
        return None
    if cls == "MiniMaxH3ImageSize":
        # Outputs by slot: the canvas the DiT generates on (width, height), then the size the decode
        # is shrunk to (target_width, target_height); `h3_config.resolve_canvas_and_target_size` is
        # the node's own math. None when the shape comes from the picture or an expander.
        shape = ins.get("shape")
        if slot not in (0, 1, 2, 3) or _as_link(ins.get("shape_from_expander")) is not None:
            return None
        if not isinstance(shape, str) or shape == h3_config.H3_IMAGE_ASPECT_OF_PICTURE:
            return None
        try:
            mp = ins.get("megapixels", h3_config.H3_IMAGE_DELIVER_MEGAPIXELS)
            gen = ins.get("generate_megapixels", h3_config.H3_IMAGE_MEGAPIXELS)
            if isinstance(mp, bool) or isinstance(gen, bool):
                return None
            sizes = h3_config.resolve_canvas_and_target_size(
                float(mp), shape, None,
                enforce_4mp_floor=bool(ins.get("enforce_4mp_floor", True)),
                generate_megapixels=None if gen is None else float(gen),
            )
        except (TypeError, ValueError):
            return None
        return int(sizes[slot])
    if cls == "ComfyMathExpression":
        expr = ins.get("expression", "")
        a_link = ins.get("values.a")
        if (
            expr == "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17"
            and isinstance(a_link, list)
            and len(a_link) == 2
        ):
            d_node = graph.get(str(a_link[0]), {})
            sec = (d_node.get("inputs") or {}).get("value")
            if isinstance(sec, (int, float)) and not isinstance(sec, bool):
                f = max(5, round(float(sec) * h3_rules.FPS))
                return int(f + (5 - f % 17) % 17)
    for k in ("length", "value", "width", "height", "int"):
        if k in ins:
            got = _resolve_int(graph, ins.get(k), seen)
            if got is not None:
                return got
    return None


#: Nodes only a MiniMax-H3-Image graph carries: core's text-to-image conditioning, this pack's edit
#: encoder, and the size node that feeds them (also the lens and hidden-preamble graphs).
_IMAGE_CONDITIONING = ("MiniMaxH3ImageConditioning", "MiniMaxH3EncodeImageReferences", "MiniMaxH3ImageSize")


def _is_image_node(node: Any) -> bool:
    if not isinstance(node, dict):
        return False
    ins = node.get("inputs") or {}
    return (node.get("class_type") in _IMAGE_CONDITIONING or ins.get("single_frame") is True
            or (node.get("class_type") == "MiniMaxH3EmptyLatent" and ins.get("mode") == "image"))


def _resolve_canvas_and_length(graph: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    priority = (
        "MiniMaxH3EncodeReferences",
        "MiniMaxH3Conditioning",
        "MiniMaxH3ReferenceConditioning",
        "MiniMaxH3ReferenceToVideo",
        "MiniMaxH3ImageToVideo",
        "MiniMaxH3FirstLastFrameToVideo",
        "MiniMaxH3AudioFreezeSong",
        "MiniMaxH3SpatialDirector",
        "EmptyMiniMaxH3LatentVideo",
        "EmptyMiniMaxH3LatentAV",
        "MiniMaxH3Resolution",
        "MiniMaxH3ImageConditioning",
        "MiniMaxH3EncodeImageReferences",
        "MiniMaxH3EncoderLens",
        "MiniMaxH3EmptyLatent",
        "MiniMaxH3ImageSize",
    )
    width: int | None = None
    height: int | None = None
    length: int | None = None

    # `single_frame` makes the latent one frame whatever `length` says: MiniMaxH3Conditioning and
    # MiniMaxH3ReferenceConditioning (the image graphs) and MiniMaxH3GuideLatent all take it.
    # a still is one frame, whatever a `length` input says or when its nodes take none
    if any(_is_image_node(node) for node in graph.values()):
        length = h3_rules.SINGLE_FRAME

    for cls_want in priority:
        for _nid, node in sorted(graph.items()):
            if not isinstance(node, dict) or node.get("class_type") != cls_want:
                continue
            ins = node.get("inputs") or {}
            if cls_want == "MiniMaxH3Resolution":
                canvas = _resolution_canvas(ins)
                if canvas and (width is None or height is None):
                    width, height = canvas
            elif cls_want == "MiniMaxH3ImageSize":
                if width is None:
                    width = _resolve_int(graph, [_nid, 0])
                if height is None:
                    height = _resolve_int(graph, [_nid, 1])
            if width is None and "width" in ins:
                width = _resolve_int(graph, ins.get("width"))
            if height is None and "height" in ins:
                height = _resolve_int(graph, ins.get("height"))
            if length is None and "length" in ins:
                length = _resolve_int(graph, ins.get("length"))
            if width is not None and height is not None and length is not None:
                return width, height, length
    return width, height, length


def _trace_visual_source(graph: dict[str, Any], link: Any) -> dict[str, Any]:
    """Trace image/video socket back to loader, recording intermediate resize/fps."""
    cur = _as_link(link)
    seen: set[tuple[str, int]] = set()
    force_rate: float | None = None
    skip_first: int = 0
    frame_cap: int = 0
    source_name: str | None = None
    source_class: str | None = None
    resize_ops: list[str] = []
    while cur is not None and cur not in seen:
        seen.add(cur)
        nid, _slot = cur
        node = graph.get(nid)
        if not isinstance(node, dict):
            break
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}

        if cls in ("LoadImage", "LoadImageMask"):
            source_class = cls
            source_name = str(ins.get("image") or "")
            break
        if cls in ("VHS_LoadVideo", "VHS_LoadVideoPath", "VHS_LoadVideoFFmpeg", "VHS_LoadVideoFFmpegPath", "LoadVideo"):
            source_class = cls
            source_name = str(ins.get("video") or ins.get("file") or "")
            fr = ins.get("force_rate")
            if isinstance(fr, (int, float)) and not isinstance(fr, bool) and float(fr) > 0:
                force_rate = float(fr)
            else:
                force_rate = 0.0
            skip_first = int(ins.get("skip_first_frames", 0) or 0)
            frame_cap = int(ins.get("frame_load_cap", 0) or 0)
            break
        if cls in ("MiniMaxH3AppendSpriteTrajectory", "MiniMaxH3AppendCameraTrajectory", "MiniMaxH3SurfelStage"):
            source_class = cls
            op_tag = (
                "sprite_traj"
                if cls == "MiniMaxH3AppendSpriteTrajectory"
                else "surfel_stage"
                if cls == "MiniMaxH3SurfelStage"
                else "camera_splat"
            )
            resize_ops.append(op_tag)
            cur = _as_link(ins.get("image"))
            continue
        if cls in ("ImageScale", "ImageScaleBy", "ResizeImageMaskNode", "ImageResizeKJ", "ImageResizeKJv2"):
            resize_ops.append(cls)
            cur = _as_link(ins.get("image") or ins.get("pixels"))
            continue
        for k in ("image", "frames", "images", "pixels", "source", "mask"):
            nxt = _as_link(ins.get(k))
            if nxt is not None:
                cur = nxt
                break
        else:
            source_class = source_class or cls
            break
    return {
        "source_class": source_class,
        "source_name": source_name,
        "force_rate": force_rate,
        "skip_first": skip_first,
        "frame_cap": frame_cap,
        "resize_ops": resize_ops,
    }


def _fit_ref_image_pure(
    sw: int,
    sh: int,
    *,
    size_policy: str = "max",
    short_edge: int = 2048,
    allow_upscale: bool = False,
    canvas_w: int | None = None,
    canvas_h: int | None = None,
) -> tuple[int, int]:
    mult = h3_rules.CANVAS_MULTIPLE
    if size_policy == "match" and canvas_w and canvas_h:
        scale = min(1.0, math.sqrt((canvas_w * canvas_h) / max(1, sw * sh)))
    elif size_policy == "tiered" and canvas_w and canvas_h:
        edge = 1024 if min(canvas_w, canvas_h) <= 544 else 2048
        scale = edge / max(1, min(sw, sh))
    else:
        full = short_edge / max(1, min(sw, sh))
        scale = full if allow_upscale else min(1.0, full)
    return (
        max(mult, round(sw * scale / mult) * mult),
        max(mult, round(sh * scale / mult) * mult),
    )


def _describe_mode_and_unet(graph: dict[str, Any]) -> tuple[str, str]:
    unets: list[str] = []
    tags: list[str] = []
    has_ref = False
    has_kf_first = False
    has_kf_last = False
    has_freeze_audio = False
    has_masked_v2v = False
    is_image = False
    has_image_input = False
    refine_info: str | None = None

    for _nid, node in sorted(graph.items()):
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}
        if _is_image_node(node):
            is_image = True
        if cls == "MiniMaxH3EncodeImageReferences" or cls == "MiniMaxH3GuideLatent" or (
            cls == "MiniMaxH3ImageConditioning" and any(k.startswith("images.") for k in ins)
        ):
            has_image_input = True
        if "UNET" in cls or "DiffusionModel" in cls:
            un = ins.get("unet_name") or ins.get("model_name")
            if isinstance(un, str) and un:
                unets.append(Path(un).name)
        if cls in ("MiniMaxH3EncodeReferences", "MiniMaxH3ReferenceConditioning", "MiniMaxH3ReferenceToVideo"):
            has_ref = True
            if ins.get("first_frame") is not None:
                has_kf_first = True
            if ins.get("last_frame") is not None:
                has_kf_last = True
        elif cls == "MiniMaxH3FirstLastFrameToVideo":
            has_kf_first = ins.get("start_image") is not None
            has_kf_last = ins.get("end_image") is not None
        elif cls == "MiniMaxH3ImageToVideo":
            has_kf_first = True
        elif cls == "MiniMaxH3Conditioning":
            if ins.get("first_frame") is not None:
                has_kf_first = True
            if ins.get("last_frame") is not None:
                has_kf_last = True
        elif cls in ("MiniMaxH3FreezeAudio", "MiniMaxH3FreezeAudioWindow", "MiniMaxH3AudioFreezeSong"):
            has_freeze_audio = True
            am = ins.get("audio_mask")
            fs_raw = ins.get("freeze_spans") if cls == "MiniMaxH3FreezeAudio" else None
            fs_clean = ""
            if isinstance(fs_raw, str):
                fs_parts = [
                    tok.strip()
                    for line in fs_raw.splitlines()
                    for tok in line.split("#", 1)[0].split(",")
                    if tok.strip()
                ]
                fs_clean = ",".join(fs_parts)
            elif isinstance(fs_raw, list):
                fs_clean = "<linked>"
            freeze_parts: list[str] = []
            if isinstance(am, (int, float)) and not isinstance(am, bool):
                freeze_parts.append(f"a_mask={am:g}")
            if fs_clean:
                freeze_parts.append(f"spans={fs_clean}")
            if freeze_parts:
                tags.append(f"FreezeAudio({','.join(freeze_parts)})")
        elif cls == "MiniMaxH3FreezeAudioChannel":
            has_freeze_audio = True
            ch = ins.get("frozen_channel", "left")
            gdb = ins.get("gain_db", -10.0)
            tags.append(f"FreezeAudioChannel(ch={ch},gain={gdb:g}dB)")
        elif cls == "MiniMaxH3MaskedSource":
            has_masked_v2v = True
            tags.append(f"MaskedV2V({ins.get('replace', 'masked')})")
        elif cls == "MiniMaxH3AudioRefineMask":
            vm = ins.get("video_mask", 0.0)
            am = ins.get("audio_mask", 1.0)
            refine_info = f"RefineMask(v={vm:g},a={am:g})"

    base_mode = "T2VA"
    if has_masked_v2v:
        base_mode = "MaskedV2V"
    elif has_ref and has_kf_first and has_kf_last:
        base_mode = "Ref2VA+FL2VA"
    elif has_ref:
        base_mode = "Ref2VA"
    elif has_kf_first and has_kf_last:
        base_mode = "FL2VA"
    elif has_kf_first:
        base_mode = "I2VA"
    if is_image:
        # one frame, no audio: name it as a still, an edit when a picture or guide goes in
        base_mode = "Image edit" if (has_image_input or has_ref or has_kf_first or has_kf_last) else "Image T2I"
    if has_freeze_audio and "FreezeAudio" not in " ".join(tags):
        tags.append("FreezeAudio")
    if refine_info:
        tags.append(refine_info)
    mode_str = " + ".join([base_mode, *tags]) if tags else base_mode
    unet_str = ", ".join(dict.fromkeys(unets)) if unets else "(unknown)"
    return mode_str, unet_str


_LORA_LOADER_CLASSES = frozenset((*h3_config.LORA_LOADER_CLASSES, "LoraLoader", "LoraLoaderBypass"))
_DISTILL_LORA_MARKERS = ("pika", "turbo", "distill", "lcm", "pdd", "flashgen", "pdmd")


def _resolve_float(graph: dict[str, Any], val: Any, default: float | None = None) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    lnk = _as_link(val)
    if lnk and lnk[0] in graph:
        ins = graph[lnk[0]].get("inputs") or {}
        for k in ("value", "float", "number", "val"):
            v = ins.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return default


def _parse_manual_sigmas(raw_sigmas: Any) -> list[float]:
    if not isinstance(raw_sigmas, str):
        return []
    return [float(m) for m in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", raw_sigmas)]


def _trace_sampler_model_chain(graph: dict[str, Any], model_link: Any) -> dict[str, Any]:
    """Walk a single sampler's model chain upstream (never leaking into sibling passes)."""
    queue: list[tuple[str, int]] = []
    start = _as_link(model_link)
    if start is not None:
        queue.append(start)
    seen: set[str] = set()
    distill_loras: list[str] = []
    audio_ref_routers: list[dict[str, Any]] = []
    query_routers: list[dict[str, Any]] = []
    clause_volumes: list[dict[str, Any]] = []
    while queue:
        nid, _slot = queue.pop(0)
        if nid in seen:
            continue
        seen.add(nid)
        node = graph.get(nid)
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}

        if cls in _LORA_LOADER_CLASSES:
            lname = str(ins.get("lora_name") or "")
            strength = _resolve_float(graph, ins.get("strength_model", ins.get("strength")), 1.0)
            low = lname.lower()
            if lname and (strength is None or abs(strength) > 1e-6):
                if any(tok in low for tok in _DISTILL_LORA_MARKERS):
                    distill_loras.append(Path(lname).name)
        elif cls == "MiniMaxH3AudioRefRouter":
            gains = {
                k: _resolve_float(graph, ins.get(k), 1.0)
                for k in ("melody_gain_early", "melody_gain_late", "timbre_gain_early", "timbre_gain_late")
            }
            non_id = any(v is not None and abs(v - 1.0) > 1e-4 for v in gains.values())
            audio_ref_routers.append({"nid": nid, "gains": gains, "any_non_identity_gain": non_id})
        elif cls == "MiniMaxH3QueryRouter":
            a2v = _resolve_float(graph, ins.get("aud_to_vid_gain"), 1.0)
            mode = str(ins.get("aud_to_vid_mode") or "uniform")
            sec_split = str(ins.get("section_split") or "off")
            has_aud_cond = ins.get("audio_conditioning") is not None
            has_vid_cond = ins.get("video_conditioning") is not None
            q_aud_active = (
                (a2v is not None and a2v < 0.999)
                or sec_split != "off"
                or has_aud_cond
                or has_vid_cond
            )
            query_routers.append({
                "nid": nid,
                "aud_to_vid_gain": a2v if a2v is not None else 1.0,
                "aud_to_vid_mode": mode,
                "section_split": sec_split,
                "has_audio_conditioning": has_aud_cond,
                "has_video_conditioning": has_vid_cond,
                "q_aud_active": q_aud_active,
            })
        elif cls == "MiniMaxH3ClauseVolume":
            ag = _resolve_float(graph, ins.get("audio_gain"), 1.0)
            ramp = bool(ins.get("enable_temporal_ramp", False))
            reg = _resolve_float(graph, ins.get("ramp_end_gain"), 8.0)
            ag_val = ag if ag is not None else 1.0
            reg_val = reg if reg is not None else 8.0
            q_aud_active = abs(ag_val - 1.0) > 1e-4 or (ramp and abs(reg_val - 1.0) > 1e-4)
            clause_volumes.append({
                "nid": nid,
                "audio_gain": ag_val,
                "enable_temporal_ramp": ramp,
                "ramp_end_gain": reg_val,
                "q_aud_active": q_aud_active,
            })

        for key in ("model", "base_model", "lora_model", "model_a", "model_b"):
            nxt = _as_link(ins.get(key))
            if nxt is not None and nxt[0] not in seen:
                queue.append(nxt)
    return {
        "distill_loras": distill_loras,
        "audio_ref_routers": audio_ref_routers,
        "query_routers": query_routers,
        "clause_volumes": clause_volumes,
    }


def _trace_sampler_sigmas(graph: dict[str, Any], sigmas_link: Any) -> dict[str, Any]:
    """Trace a sampler's `sigmas` socket to its scheduler (`BasicScheduler` / `ManualSigmas` / `SplitSigmas`)."""
    cur = _as_link(sigmas_link)
    seen: set[tuple[str, int]] = set()
    is_split_continuation = False
    while cur is not None and cur not in seen:
        seen.add(cur)
        nid, slot = cur
        node = graph.get(nid)
        if not isinstance(node, dict):
            break
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}
        if cls in ("SplitSigmas", "SplitSigmasDenoise"):
            if slot == 1:
                is_split_continuation = True
            cur = _as_link(ins.get("sigmas"))
            continue
        if cls == "ManualSigmas":
            vals = _parse_manual_sigmas(ins.get("sigmas"))
            return {
                "kind": cls,
                "nid": nid,
                "denoise": None,
                "sigma_0": vals[0] if vals else None,
                "is_split_continuation": is_split_continuation,
            }
        if cls == "BasicScheduler":
            return {
                "kind": cls,
                "nid": nid,
                "denoise": _resolve_float(graph, ins.get("denoise"), 1.0),
                "sigma_0": None,
                "is_split_continuation": is_split_continuation,
            }
        cur = _as_link(ins.get("sigmas"))
    return {
        "kind": None,
        "nid": None,
        "denoise": None,
        "sigma_0": None,
        "is_split_continuation": is_split_continuation,
    }


def _trace_sampler_latent_lineage(graph: dict[str, Any], latent_link: Any) -> dict[str, Any]:
    """Trace *this* sampler's `latent_image` for cover mask/channel nodes and upstream Stage-1 samplers."""
    queue: list[tuple[str, int]] = []
    start = _as_link(latent_link)
    if start is not None:
        queue.append(start)
    seen: set[str] = set()
    has_refine = False
    has_freeze_channel = False
    has_unfreeze = False
    upstream_sampler_ids: set[str] = set()
    while queue:
        nid, _slot = queue.pop(0)
        if nid in seen:
            continue
        seen.add(nid)
        node = graph.get(nid)
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        if cls == "MiniMaxH3AudioRefineMask":
            has_refine = True
        elif cls == "MiniMaxH3FreezeAudioChannel":
            has_freeze_channel = True
        elif cls == "MiniMaxH3UnfreezeAudioChannel":
            has_unfreeze = True
        # Stop at previous sampler boundary so Pass 1 does not leak into Pass 2 or vice versa,
        # while recording upstream sampler IDs for SplitSigmas continuation & Pass-1->Pass-2 cover checks.
        if cls in ("SamplerCustomAdvanced", "KSampler", "KSamplerAdvanced"):
            upstream_sampler_ids.add(nid)
            continue
        if cls == "LoadLatent":
            continue
        ins = node.get("inputs") or {}
        for key in ("latent", "samples", "av_latent", "latent_image", "video_latent", "audio_latent"):
            nxt = _as_link(ins.get(key))
            if nxt is not None and nxt[0] not in seen:
                queue.append(nxt)
    return {
        "has_refine": has_refine,
        "has_freeze_channel": has_freeze_channel,
        "has_unfreeze": has_unfreeze,
        "has_upstream_sampler": bool(upstream_sampler_ids),
        "upstream_sampler_ids": upstream_sampler_ids,
    }


def _trace_cond_ref_audio_count(graph: dict[str, Any], cond_links: list[Any]) -> int:
    """Count `<Audio N>` reference clips wired into *this* sampler's conditioning chain."""
    queue: list[tuple[str, int]] = []
    for cl in cond_links:
        lnk = _as_link(cl)
        if lnk is not None:
            queue.append(lnk)
    seen: set[str] = set()
    count = 0
    while queue:
        nid, _slot = queue.pop(0)
        if nid in seen:
            continue
        seen.add(nid)
        node = graph.get(nid)
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        ins = node.get("inputs") or {}
        if cls == "MiniMaxH3AppendRefAudio":
            count += 1
        elif cls == "MiniMaxH3ReferenceToVideo":
            count += sum(1 for k, v in ins.items() if k.startswith("ref_audios.") and v is not None)
        for key in (
            "conditioning",
            "positive",
            "negative",
            "edit_conditioning",
            "edit_positive",
            "base_conditioning",
            "encoded_references",
            "references",
        ):
            nxt = _as_link(ins.get(key))
            if nxt is not None and nxt[0] not in seen:
                queue.append(nxt)
    return count


def _audit_samplers(graph: dict[str, Any]) -> list[dict[str, str]]:
    """Per-sampler guards against banned cover Audio SDEdit, cover Pika, truncated Pika sigmas, and router conflicts."""
    findings: list[dict[str, str]] = []
    samplers: list[dict[str, Any]] = []
    for sid, snode in sorted(graph.items()):
        if not isinstance(snode, dict):
            continue
        scls = str(snode.get("class_type") or "")
        sins = snode.get("inputs") or {}
        if scls == "SamplerCustomAdvanced":
            g_lnk = _as_link(sins.get("guider"))
            g_node = graph.get(g_lnk[0]) if (g_lnk and g_lnk[0] in graph) else None
            g_ins = (g_node.get("inputs") or {}) if isinstance(g_node, dict) else {}
            model_link = g_ins.get("model")
            cond_links = [
                g_ins.get(k)
                for k in ("conditioning", "positive", "negative", "edit_conditioning", "edit_positive", "base_conditioning")
                if g_ins.get(k) is not None
            ]
            sig_info = _trace_sampler_sigmas(graph, sins.get("sigmas"))
            latent_link = sins.get("latent_image")
        elif scls in ("KSampler", "KSamplerAdvanced"):
            model_link = sins.get("model")
            cond_links = [sins.get(k) for k in ("positive", "negative") if sins.get(k) is not None]
            sig_info = {
                "kind": scls,
                "nid": sid,
                "denoise": _resolve_float(graph, sins.get("denoise"), 1.0),
                "sigma_0": None,
                "is_split_continuation": False,
            }
            latent_link = sins.get("latent_image")
        else:
            continue

        m_info = _trace_sampler_model_chain(graph, model_link)
        lat_info = _trace_sampler_latent_lineage(graph, latent_link)
        ref_audio_count = _trace_cond_ref_audio_count(graph, cond_links)
        has_ref_audio = ref_audio_count >= 1
        is_direct_cover = (
            bool(m_info["audio_ref_routers"])
            or lat_info["has_freeze_channel"]
            or lat_info["has_unfreeze"]
            or (lat_info["has_refine"] and has_ref_audio)
            or ref_audio_count >= 2
        )
        samplers.append({
            "sid": sid,
            "scls": scls,
            "m_info": m_info,
            "lat_info": lat_info,
            "sig_info": sig_info,
            "ref_audio_count": ref_audio_count,
            "has_ref_audio": has_ref_audio,
            "is_direct_cover": is_direct_cover,
        })

    # Propagate cover membership backwards from Pass-2/Stage-2 cover samplers to any upstream Pass-1 sampler
    # in the same graph (so Pass-1 Pika feeding a Pass-2 cover pass is caught while non-cover Pika stays clean).
    cover_upstream_ids: set[str] = set()
    for s in samplers:
        if s["is_direct_cover"]:
            cover_upstream_ids.update(s["lat_info"]["upstream_sampler_ids"])

    for s in samplers:
        sid = s["sid"]
        scls = s["scls"]
        m_info = s["m_info"]
        lat_info = s["lat_info"]
        sig_info = s["sig_info"]
        has_refine = lat_info["has_refine"]
        has_upstream_sampler = lat_info["has_upstream_sampler"]
        has_ref_audio = s["has_ref_audio"]

        denoise = sig_info["denoise"]
        sigma_0 = sig_info["sigma_0"]
        # SplitSigmas slot 1 is a valid Stage-2 continuation ONLY when fed by an upstream Stage-1 sampler.
        is_split_cont = bool(sig_info["is_split_continuation"]) and has_upstream_sampler
        is_unbacked_split = bool(sig_info["is_split_continuation"]) and not has_upstream_sampler
        is_partial = (not is_split_cont) and (
            is_unbacked_split
            or (denoise is not None and denoise < 0.999)
            or (sigma_0 is not None and sigma_0 < 0.999)
        )
        sched_actual = (
            "SplitSigmas[1] without upstream Stage-1 sampler"
            if is_unbacked_split
            else f"sigma_0={sigma_0:g}" if sigma_0 is not None else f"denoise={denoise:g}" if denoise is not None else "partial"
        )

        # 1a. Distilled / Pika consistency LoRA with truncated sigmas or partial denoise -> FAIL
        if m_info["distill_loras"] and is_partial:
            loras_s = ", ".join(dict.fromkeys(m_info["distill_loras"]))
            findings.append({
                "level": "FAIL",
                "code": "pika_truncated_sigmas",
                "actual": f"{scls}#{sid} ({sched_actual}, lora={loras_s})",
                "expected": "sigma_0=1.0 / denoise=1.0 on distilled consistency LoRA",
                "message": (
                    f"{scls}#{sid}: distilled LoRA ({loras_s}) started mid-trajectory ({sched_actual}); "
                    "consistency-distilled schedules must start at sigma=1.0 (denoise=1.0)"
                ),
            })

        # 1b. Distilled / Pika consistency LoRA on music covers (regardless of sigma_0; non-cover Pika stays allowed) -> FAIL
        is_cover_sampler = s["is_direct_cover"] or (sid in cover_upstream_ids)
        if m_info["distill_loras"] and is_cover_sampler:
            loras_s = ", ".join(dict.fromkeys(m_info["distill_loras"]))
            findings.append({
                "level": "FAIL",
                "code": "pika_banned_on_covers",
                "actual": f"{scls}#{sid} (lora={loras_s})",
                "expected": "Undistilled Base (16-step euler; higher steps optional) on Pure-H3 covers",
                "message": (
                    f"{scls}#{sid}: distilled/Pika LoRA ({loras_s}) is banned on music cover passes "
                    "even at sigma_0=1.0 (docs/core/h3_fundamentals.md §4); use undistilled Base (16-step euler)"
                ),
            })

        # 2. Banned Audio SDEdit on Ref2VA <Audio N> cover pass -> FAIL
        if has_refine and has_ref_audio and is_partial:
            findings.append({
                "level": "FAIL",
                "code": "cover_audio_sdedit_banned",
                "actual": f"{scls}#{sid} (AudioRefineMask + <Audio N> + {sched_actual})",
                "expected": "denoise=1.0 (sigma_0=1.0) on undistilled Base covers",
                "message": (
                    f"{scls}#{sid}: partial-denoise Audio SDEdit ({sched_actual}) on MiniMaxH3AudioRefineMask "
                    "with <Audio N> refs is banned (docs/cross_modal_reinterpretation.md §1); "
                    "use undistilled Base (16-step euler) at denoise=1.0 via MiniMaxH3AudioRefRouter or dual_channel_cover.py"
                ),
            })

        # 3. Any Q_aud-active QueryRouter or ClauseVolume + non-identity AudioRefRouter conflict -> FAIL
        qr_choked = [q for q in m_info["query_routers"] if q["aud_to_vid_gain"] < 0.999]
        qr_qaud_active = [q for q in m_info["query_routers"] if q["q_aud_active"]]
        cv_qaud_active = [c for c in m_info["clause_volumes"] if c["q_aud_active"]]
        arr_non_id = [r for r in m_info["audio_ref_routers"] if r["any_non_identity_gain"]]
        if (qr_qaud_active or cv_qaud_active) and arr_non_id:
            if qr_qaud_active:
                q0 = qr_qaud_active[0]
                culprit = (
                    f"MiniMaxH3QueryRouter#{q0['nid']}(aud_to_vid_gain={q0['aud_to_vid_gain']:g}, "
                    f"section_split={q0['section_split']!r})"
                )
            else:
                c0 = cv_qaud_active[0]
                culprit = f"MiniMaxH3ClauseVolume#{c0['nid']}(audio_gain={c0['audio_gain']:g})"
            findings.append({
                "level": "FAIL",
                "code": "query_router_audio_ref_router_conflict",
                "actual": f"{scls}#{sid} ({culprit} + non-1.0 AudioRefRouter#{arr_non_id[0]['nid']})",
                "expected": "No Q_aud-splicing QueryRouter/ClauseVolume when AudioRefRouter uses gains != 1.0",
                "message": (
                    f"{scls}#{sid}: {culprit} conflicts with non-1.0 MiniMaxH3AudioRefRouter on Q_aud "
                    "side-SDPA (audio_ref_router.py:598-601 overwrites Q_aud attention rows)"
                ),
            })

        # 4. QueryRouter(preserve_lip_sync) on Pass-2 music cover with <Audio N> -> WARN
        qr_pls = [q for q in qr_choked if q["aud_to_vid_mode"] == "preserve_lip_sync"]
        if has_refine and has_ref_audio and qr_pls:
            findings.append({
                "level": "WARN",
                "code": "preserve_lip_sync_with_ref_audio",
                "actual": f"{scls}#{sid} (QueryRouter#{qr_pls[0]['nid']} preserve_lip_sync + <Audio N>)",
                "expected": "QueryRouter OFF on Pass-2 music covers with <Audio N> prefixes",
                "message": (
                    f"{scls}#{sid}: preserve_lip_sync seals 2,790/2,800 Q_aud->K_vid heads (0.88% open mass), "
                    "which <Audio N> music tokens drown out on Pass-2 covers (keep QueryRouter OFF)"
                ),
            })

    return findings


def inspect_graph(raw: dict[str, Any], *, label: str = "<graph>") -> dict[str, Any]:
    """Inspect all video, image, latent, and audio inputs/targets in a ComfyUI API graph."""
    if _is_ui_graph(raw):
        return {
            "target": label,
            "kind": "ui_graph",
            "rules": {
                "video": "24.0 fps | 17n+5 VAE (5..362f) | 39+51m dual-clock | 32x32 px | 768 short-edge (<=1344x768)",
                "audio": f"{ar.AUDIO_SAMPLE_RATE} Hz dual-mono @ {ar.AUDIO_LATENT_FPS} Hz (hop={ar.AUDIO_HOP_LENGTH}) | 0.250s 5-clock | <=15.0s Ref2VA",
            },
            "summary": {"mode": "UI workflow (export API format for deep link tracing)", "unet": "(n/a)"},
            "video_target": {},
            "video_findings": [{"level": "INFO", "code": "ui_graph_format", "actual": "UI nodes list", "expected": "ComfyUI API graph", "message": "UI-format graph cannot resolve links statically; export API format for full AV transform inspection."}],
            "sampling_findings": [],
            "visual_inputs": [],
            "audio_report": None,
        }

    width, height, length = _resolve_canvas_and_length(raw)
    mode_str, unet_str = _describe_mode_and_unet(raw)
    v_findings: list[h3_rules.VideoFinding] = h3_rules.audit_video_target(width, height, length)
    visual_rows: list[dict[str, Any]] = []

    def _add_visual_input(
        *,
        role: str,
        traced: dict[str, Any],
        is_image_still: bool = False,
        resampled_to_24fps: bool = False,
        expected_note: str = "",
        policy: dict[str, Any] | None = None,
    ) -> None:
        sname = traced.get("source_name")
        scls = traced.get("source_class") or "?"
        if not sname:
            visual_rows.append({
                "role": role,
                "source": f"({scls})",
                "disk_actual": "unresolved",
                "h3_transform": expected_note or scls,
                "status": "INFO",
            })
            return
        resolved = pa.resolve_media_path(sname)
        if resolved is None:
            v_findings.append(
                h3_rules.VideoFinding(
                    "WARN",
                    "visual_source_missing",
                    sname,
                    "readable file under H3_INPUT_DIR / H3_OUTPUT_DIR",
                    f"{role}: file {sname!r} not found on disk.",
                )
            )
            visual_rows.append({
                "role": role,
                "source": Path(sname).name,
                "disk_actual": "MISSING",
                "h3_transform": expected_note or "unresolved",
                "status": "WARN",
            })
            return
        meta = probe_media_file(resolved)
        if meta.get("kind") == "image" and meta.get("width"):
            iw, ih = int(meta["width"]), int(meta["height"])
            disk_str = f"{iw}x{ih} ({iw / max(1, ih):.2f}:1)"
            if is_image_still:
                pol = policy or {}
                vw, vh = _fit_ref_image_pure(
                    iw,
                    ih,
                    size_policy=str(pol.get("size_policy", "max")),
                    short_edge=int(pol.get("short_edge", 2048)),
                    allow_upscale=bool(pol.get("allow_upscale", False)),
                    canvas_w=width,
                    canvas_h=height,
                )
                qe = int(pol.get("qwen_short_edge", h3_rules.REF_QWEN_SHORT_EDGE) or 0)
                if qe:
                    sc = qe / min(iw, ih)
                    qw = max(32, round(iw * sc / 32) * 32)
                    qh = max(32, round(ih * sc / 32) * 32)
                    xform_str = f"VAE {vw}x{vh}, Qwen {qw}x{qh}"
                else:
                    xform_str = f"VAE+Qwen {vw}x{vh}"
                in_findings = h3_rules.audit_video_input(
                    role=role, width=iw, height=ih, fps=None, frame_count=None, resampled_to_24fps=True
                )
            else:
                xform_str = f"crop/scale -> {width}x{height}" if (width and height) else "keyframe"
                in_findings = h3_rules.audit_video_input(
                    role=role,
                    width=iw,
                    height=ih,
                    fps=None,
                    frame_count=None,
                    resampled_to_24fps=True,
                    target_width=width,
                    target_height=height,
                )
            v_findings.extend(in_findings)
            st = "WARN" if any(f.level == "WARN" for f in in_findings) else "PASS"
            visual_rows.append({
                "role": role,
                "source": resolved.name,
                "disk_actual": disk_str,
                "h3_transform": expected_note or xform_str,
                "status": st,
            })
        elif meta.get("video"):
            vm = meta["video"]
            vw, vh = int(vm["width"]), int(vm["height"])
            fps = vm.get("fps")
            nf = vm.get("frames")
            fr = traced.get("force_rate")
            will_resample = resampled_to_24fps or (isinstance(fr, (int, float)) and abs(float(fr) - h3_rules.FPS) <= 0.05)
            fps_s = f"{fps:.2f}fps" if fps else "?fps"
            f_s = f"{nf}f" if nf else "?f"
            disk_str = f"{vw}x{vh} @ {fps_s}, {f_s}"
            if expected_note:
                xform_str = expected_note
            elif will_resample:
                xform_str = "-> 24.0fps" + (f" ({traced.get('frame_cap')}f cap)" if traced.get("frame_cap") else "")
            else:
                xform_str = f"KEEPS {fps_s} (expect 24.0fps!)"
            in_findings = h3_rules.audit_video_input(
                role=role,
                width=vw,
                height=vh,
                fps=fps,
                frame_count=nf,
                resampled_to_24fps=will_resample,
                target_width=width,
                target_height=height,
            )
            v_findings.extend(in_findings)
            if any(f.level == "WARN" for f in in_findings):
                st = "WARN"
            elif any(f.level == "INFO" for f in in_findings):
                st = "INFO"
            else:
                st = "PASS"
            visual_rows.append({
                "role": role,
                "source": resolved.name,
                "disk_actual": disk_str,
                "h3_transform": xform_str,
                "status": st,
            })

    # Typed references (`MiniMaxH3EncodeReferences`, `MiniMaxH3ReferenceConditioning`, etc.)
    for _nid, node in sorted(raw.items()):
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type")
        ins = node.get("inputs") or {}
        if cls in ("MiniMaxH3EncodeReferences", "MiniMaxH3ReferenceConditioning", "MiniMaxH3ReferenceToVideo", "MiniMaxH3EncodeImageReferences"):
            ref_lnk = _as_link(ins.get("references"))
            if ref_lnk is not None:
                try:
                    entries = reference_order.resolve_chain_entries(raw, ref_lnk[0])
                except Exception as exc:
                    v_findings.append(
                        h3_rules.VideoFinding(
                            "WARN",
                            "reference_chain_error",
                            str(ref_lnk[0]),
                            "valid reference chain",
                            f"reference chain failed validation: {exc}",
                        )
                    )
                    entries = []
                img_idx = 0
                vid_idx = 0
                for _eid, enode, kind in entries:
                    eins = enode.get("inputs") or {}
                    if kind == "image":
                        img_idx += 1
                        qv_mode = eins.get("qwen_view.qwen_view", eins.get("qwen_view", "separate"))
                        if isinstance(qv_mode, dict):
                            qv_mode = qv_mode.get("qwen_view", "separate")
                        if qv_mode == "shared":
                            qwen_se = 0
                        else:
                            qwen_se = eins.get(
                                "qwen_view.qwen_short_edge",
                                eins.get("qwen_short_edge", h3_rules.REF_QWEN_SHORT_EDGE),
                            )
                        pol = {
                            "size_policy": eins.get("size_policy.size_policy", eins.get("size_policy", "max")),
                            "short_edge": eins.get(
                                "size_policy.dit_short_edge",
                                eins.get("size_policy.short_edge", eins.get("short_edge", 2048)),
                            ),
                            "allow_upscale": eins.get("size_policy.allow_upscale", eins.get("allow_upscale", False)),
                            "qwen_short_edge": qwen_se,
                        }
                        tr = _trace_visual_source(raw, eins.get("image"))
                        _add_visual_input(role=f"<Picture {img_idx}> ref", traced=tr, is_image_still=True, resampled_to_24fps=True, policy=pol)
                    elif kind == "video":
                        vid_idx += 1
                        ecls = enode.get("class_type")
                        if ecls in ("MiniMaxH3AppendSpriteTrajectory", "MiniMaxH3AppendCameraTrajectory", "MiniMaxH3SurfelStage"):
                            tr = _trace_visual_source(raw, eins.get("image"))
                            if ecls == "MiniMaxH3AppendSpriteTrajectory":
                                tag = "sprite"
                                note = "24fps synthetic trajectory"
                            elif ecls == "MiniMaxH3SurfelStage":
                                tag = "surfel_stage"
                                rmode = eins.get("render_mode", h3_rules.SURFEL_STAGE_DEFAULTS["render_mode"])
                                if isinstance(rmode, list):
                                    rmode = "<linked>"
                                vae_off = ", use_vae=off" if eins.get("use_vae", h3_rules.SURFEL_STAGE_DEFAULTS["use_vae"]) is False else ""
                                note = f"24fps surfel_stage (mode={rmode}{vae_off})"
                            else:
                                tag = "camera_splat"
                                rmode = eins.get("render_mode", h3_rules.CAMERA_TRAJECTORY_DEFAULTS["render_mode"])
                                if isinstance(rmode, list):
                                    rmode = "<linked>"
                                vae_off = ", use_vae=off" if eins.get("use_vae", h3_rules.CAMERA_TRAJECTORY_DEFAULTS["use_vae"]) is False else ""
                                note = f"24fps camera_splat (mode={rmode}{vae_off})"
                            _add_visual_input(
                                role=f"<Video {vid_idx}> {tag}",
                                traced=tr,
                                is_image_still=True,
                                resampled_to_24fps=True,
                                expected_note=note,
                            )
                            if ecls == "MiniMaxH3SurfelStage":
                                if eins.get("actor_image") is not None:
                                    _add_visual_input(
                                        role=f"<Video {vid_idx}> actor",
                                        traced=_trace_visual_source(raw, eins.get("actor_image")),
                                        is_image_still=True,
                                        resampled_to_24fps=True,
                                        expected_note="surfel_stage 3D actor card",
                                    )
                                if eins.get("actor_mask") is not None:
                                    _add_visual_input(
                                        role=f"<Video {vid_idx}> actor_mask",
                                        traced=_trace_visual_source(raw, eins.get("actor_mask")),
                                        is_image_still=True,
                                        resampled_to_24fps=True,
                                        expected_note="surfel_stage actor alpha mask",
                                    )
                                    if eins.get("actor_image") is None:
                                        v_findings.append(
                                            h3_rules.VideoFinding(
                                                "WARN",
                                                "surfel_stage_orphan_actor_mask",
                                                "actor_mask wired without actor_image",
                                                "wire actor_image alongside actor_mask",
                                                f"<Video {vid_idx}> surfel_stage#{_eid}: actor_mask is ignored because actor_image is not wired.",
                                            )
                                        )
                                if eins.get("carve_mask") is not None:
                                    _add_visual_input(
                                        role=f"<Video {vid_idx}> carve_mask",
                                        traced=_trace_visual_source(raw, eins.get("carve_mask")),
                                        is_image_still=True,
                                        resampled_to_24fps=True,
                                        expected_note="surfel_stage bg carve mask",
                                    )
                                if eins.get("audio") is not None:
                                    atr = pa._trace_audio_chain(raw, eins.get("audio"))
                                    bgain = _resolve_float(raw, eins.get("beat_speed_gain"), h3_rules.SURFEL_STAGE_DEFAULTS["beat_speed_gain"])
                                    bg_note = f"beat_speed_gain={bgain:g}" if bgain is not None else "beat_speed_gain=<linked>"
                                    sname = atr.get("source_name")
                                    if sname:
                                        resolved_a = pa.resolve_media_path(sname)
                                        if resolved_a is None:
                                            v_findings.append(
                                                h3_rules.VideoFinding(
                                                    "WARN",
                                                    "surfel_stage_audio_missing",
                                                    sname,
                                                    "readable audio file under H3_INPUT_DIR / H3_OUTPUT_DIR",
                                                    f"<Video {vid_idx}> surfel_stage#{_eid}: beat-sync audio file {sname!r} not found on disk.",
                                                )
                                            )
                                            visual_rows.append({
                                                "role": f"<Video {vid_idx}> beat_audio",
                                                "source": Path(sname).name,
                                                "disk_actual": "MISSING",
                                                "h3_transform": f"surfel_stage audio ({bg_note})",
                                                "status": "WARN",
                                            })
                                        else:
                                            visual_rows.append({
                                                "role": f"<Video {vid_idx}> beat_audio",
                                                "source": resolved_a.name,
                                                "disk_actual": "audio resolved",
                                                "h3_transform": f"surfel_stage audio ({bg_note})",
                                                "status": "PASS",
                                            })
                                    else:
                                        visual_rows.append({
                                            "role": f"<Video {vid_idx}> beat_audio",
                                            "source": f"({atr.get('unresolved_node') or 'audio'})",
                                            "disk_actual": "unresolved",
                                            "h3_transform": f"surfel_stage audio ({bg_note})",
                                            "status": "INFO",
                                        })
                        else:
                            tr = _trace_visual_source(raw, eins.get("frames"))
                            _add_visual_input(
                                role=f"<Video {vid_idx}> ref",
                                traced=tr,
                                is_image_still=False,
                                resampled_to_24fps=True,
                                expected_note="node resamples -> 24fps, 17n+5",
                            )
                    elif kind == "sprite_trajectory":
                        vid_idx += 1
                        tr = _trace_visual_source(raw, eins.get("image"))
                        _add_visual_input(role=f"<Video {vid_idx}> sprite", traced=tr, is_image_still=True, resampled_to_24fps=True, expected_note="24fps synthetic trajectory")
            else:
                for k, v in sorted(ins.items()):
                    if k.startswith("ref_images.") and v is not None:
                        _add_visual_input(role=k.split(".")[-1], traced=_trace_visual_source(raw, v), is_image_still=True, resampled_to_24fps=True)
                    elif k.startswith("ref_videos.") and v is not None:
                        _add_visual_input(role=k.split(".")[-1], traced=_trace_visual_source(raw, v), is_image_still=False, resampled_to_24fps=True)
            for kf_sock, krole in (("first_frame", "keyframe_1 (t=0)"), ("last_frame", "keyframe_last")):
                if ins.get(kf_sock) is not None:
                    _add_visual_input(role=krole, traced=_trace_visual_source(raw, ins.get(kf_sock)), is_image_still=False, resampled_to_24fps=True)

        elif cls in ("MiniMaxH3ImageToVideo", "MiniMaxH3FirstLastFrameToVideo", "MiniMaxH3Conditioning"):
            for kf_sock, krole in (("first_frame", "keyframe_1 (t=0)"), ("start_image", "keyframe_1 (t=0)"), ("last_frame", "keyframe_last"), ("end_image", "keyframe_last")):
                if ins.get(kf_sock) is not None:
                    _add_visual_input(role=krole, traced=_trace_visual_source(raw, ins.get(kf_sock)), is_image_still=False, resampled_to_24fps=True)

        elif cls == "MiniMaxH3MaskedSource":
            for sock, srole, is_img in (
                ("frames", "v2v_source", False),
                ("motion_video", "v2v_<Video 1>", False),
                ("motion_video_2", "v2v_<Video 2>", False),
            ):
                if ins.get(sock) is not None:
                    _add_visual_input(role=srole, traced=_trace_visual_source(raw, ins.get(sock)), is_image_still=is_img, resampled_to_24fps=False)

        elif cls == "LoadLatent":
            lat_spec = str(ins.get("latent") or "")
            lat_path = pa.resolve_media_path(lat_spec) if lat_spec else None
            sz_str = f"{lat_path.stat().st_size / 1_048_576:.1f} MiB" if (lat_path and lat_path.is_file()) else ("MISSING" if lat_spec else "unresolved")
            lat_clean = re.sub(r"\s+\[(?:output|input|temp)\]$", "", lat_spec)
            visual_rows.append({
                "role": "latent_in (t>=0)",
                "source": Path(lat_clean).name if lat_clean else "(latent)",
                "disk_actual": sz_str,
                "h3_transform": mode_str,
                "status": "WARN" if sz_str == "MISSING" else "PASS",
            })

    # Per-sampler SDEdit / Pika truncated-sigma / router-conflict guards
    sampling_findings = _audit_samplers(raw)

    # Audio audit via preflight_audio
    audio_report: dict[str, Any] | None = None
    try:
        audio_report = pa.audit_graph_dict(raw, target_label=label)
    except Exception as exc:
        audio_report = {"target": label, "kind": "error", "length": length, "rows": [], "findings": [{"level": "WARN", "code": "audio_audit_error", "message": str(exc)}]}

    lat_t = h3_rules.video_latent_steps(1 if (length is not None and h3_rules.is_single_frame(length)) else h3_rules.snap_length(length)) if length else None
    aud_t = ((h3_rules.snap_length(length) * h3_rules.AUDIO_LATENT_RATE) // h3_rules.FPS) if (length and not h3_rules.is_single_frame(length) and h3_rules.on_both_clocks(h3_rules.snap_length(length))) else None

    return {
        "target": label,
        "kind": "graph",
        "rules": {
            "video": "24.0 fps | 17n+5 VAE [1,4,4,4,4] (5..362f) | 39+51m dual-clock (39,90,141,192,243,294,345f) | 32x32 px | 768 short-edge (<=1344x768)",
            "audio": f"{ar.AUDIO_SAMPLE_RATE} Hz dual-mono L/R @ {ar.AUDIO_LATENT_FPS} Hz (hop={ar.AUDIO_HOP_LENGTH}) | 0.250s 5-clock | sum(<Audio>)<=15.0s | RMS -24..-14 dBFS | Peak <=0.0 dBFS | Crest >=13 dB | 1-4k flat >=0.24 | 3-8k >=-19 dB",
        },
        "summary": {
            "width": width,
            "height": height,
            "length": length,
            "snapped_length": (1 if (length and h3_rules.is_single_frame(length)) else h3_rules.snap_length(length)) if length else None,
            "video_latent_steps": lat_t,
            "audio_latent_steps": aud_t,
            "mode": mode_str,
            "unet": unet_str,
        },
        "video_target": {
            "width": width,
            "height": height,
            "length": length,
            "dual_clock_ok": h3_rules.on_both_clocks(length) if (length and length > 1) else None,
        },
        "video_findings": [asdict(f) for f in v_findings],
        "sampling_findings": sampling_findings,
        "visual_inputs": visual_rows,
        "audio_report": audio_report,
    }


def inspect_media_file(
    path_spec: str,
    *,
    role: str = "output",
    start_s: float = 0.0,
    duration_s: float | None = None,
    length: int | None = None,
    other_ref_durs: list[float] | None = None,
    volume_db: float = 0.0,
) -> dict[str, Any]:
    """Inspect a raw image, video, or audio file against H3 video + audio expectations."""
    resolved = pa.resolve_media_path(path_spec)
    if resolved is None:
        raise pa.PreflightIOError(f"cannot resolve media file: {path_spec!r}")
    meta = probe_media_file(resolved)
    v_findings: list[h3_rules.VideoFinding] = []
    visual_rows: list[dict[str, Any]] = []
    width = height = None
    eff_len = length

    if meta.get("kind") == "image" and meta.get("width"):
        iw, ih = int(meta["width"]), int(meta["height"])
        cw, ch = h3_rules.trained_video_canvas(iw, ih)
        visual_rows.append({
            "role": "image",
            "source": resolved.name,
            "disk_actual": f"{iw}x{ih} ({iw / max(1, ih):.2f}:1)",
            "h3_transform": f"trained video target {cw}x{ch}; Ref VAE <=2048 short-edge",
            "status": "PASS",
        })
    elif meta.get("video"):
        vm = meta["video"]
        width, height = int(vm["width"]), int(vm["height"])
        fps = vm.get("fps")
        nf = vm.get("frames")
        if eff_len is None and role == "output" and nf:
            eff_len = int(nf)
        v_findings.extend(h3_rules.audit_video_target(width, height, eff_len))
        v_findings.extend(
            h3_rules.audit_video_input(
                role=role,
                width=width,
                height=height,
                fps=fps,
                frame_count=nf,
                resampled_to_24fps=False,
            )
        )
        fps_s = f"{fps:.2f}fps" if fps else "?fps"
        nf_s = f"{nf}f" if nf else "?f"
        st = "WARN" if any(f.level == "WARN" for f in v_findings) else "PASS"
        visual_rows.append({
            "role": role,
            "source": resolved.name,
            "disk_actual": f"{width}x{height} @ {fps_s}, {nf_s}",
            "h3_transform": "24.0fps, 39+51m/17n+5, 768 short-edge",
            "status": st,
        })

    audio_report: dict[str, Any] | None = None
    if meta.get("kind") in ("audio",) or meta.get("audio") is not None:
        audio_report = pa.audit_raw_target(
            str(resolved),
            role=role,
            start_s=start_s,
            duration_s=duration_s,
            length=eff_len,
            other_ref_durs=list(other_ref_durs or []),
            volume_db=volume_db,
        )

    return {
        "target": str(resolved),
        "kind": f"media:{meta.get('kind')}",
        "rules": {
            "video": "24.0 fps | 17n+5 VAE [1,4,4,4,4] (5..362f) | 39+51m dual-clock (39,90,141,192,243,294,345f) | 32x32 px | 768 short-edge (<=1344x768)",
            "audio": f"{ar.AUDIO_SAMPLE_RATE} Hz dual-mono L/R @ {ar.AUDIO_LATENT_FPS} Hz (hop={ar.AUDIO_HOP_LENGTH}) | 0.250s 5-clock | sum(<Audio>)<=15.0s | RMS -24..-14 dBFS | Peak <=0.0 dBFS | Crest >=13 dB | 1-4k flat >=0.24 | 3-8k >=-19 dB",
        },
        "summary": {
            "width": width,
            "height": height,
            "length": eff_len,
            "snapped_length": (1 if (eff_len and h3_rules.is_single_frame(eff_len)) else h3_rules.snap_length(eff_len)) if eff_len else None,
            "mode": f"media ({meta.get('kind')})",
            "unet": "(n/a)",
        },
        "video_target": {"width": width, "height": height, "length": eff_len},
        "video_findings": [asdict(f) for f in v_findings],
        "sampling_findings": [],
        "visual_inputs": visual_rows,
        "audio_report": audio_report,
    }


def format_transform_report(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"=== H3 Transformation Preflight: {rep['target']} ===")
    lines.append(f"Video rules : {rep['rules']['video']}")
    lines.append(f"Audio rules : {rep['rules']['audio']}")
    sm = rep.get("summary") or {}
    w, h, length = sm.get("width"), sm.get("height"), sm.get("length")
    snapped = sm.get("snapped_length")
    dim_s = f"{w}x{h}" if (w and h) else "canvas=unknown"
    if length is not None:
        dur_s = f"{snapped / h3_rules.FPS:.3f}s" if snapped else "?"
        len_s = f"{length}f" + (f"->snapped {snapped}f" if (snapped and snapped != length) else "") + f" ({dur_s})"
    else:
        len_s = "length=unknown"
    lines.append(f"Target      : {dim_s} | {len_s} | mode={sm.get('mode', '?')} | unet={sm.get('unet', '?')}")

    for vf in rep.get("video_findings") or []:
        lines.append(f"  [{vf['level']:4}] {vf['code']}: actual={vf['actual']} | expect={vf['expected']} -- {vf['message']}")
    for sf in rep.get("sampling_findings") or []:
        lines.append(f"  [{sf['level']:4}] {sf['code']}: actual={sf['actual']} | expect={sf['expected']} -- {sf['message']}")

    vrows = rep.get("visual_inputs") or []
    if vrows:
        lines.append("Visual/Latent Inputs:")
        lines.append(f"  {'ROLE':18} {'SOURCE':30} {'DISK ACTUAL':28} {'H3 TRANSFORM / EXPECTED':40} {'STATUS':6}")
        for r in vrows:
            lines.append(
                f"  {str(r['role'])[:18]:18} {str(r['source'])[:30]:30} "
                f"{str(r['disk_actual'])[:28]:28} {str(r['h3_transform'])[:40]:40} {str(r['status'])[:6]:6}"
            )

    arep = rep.get("audio_report")
    if arep:
        arows = arep.get("rows") or []
        afindings = arep.get("findings") or []
        if arows:
            lines.append("Audio Inputs/Outputs (32 kHz dual-mono evaluation):")
            lines.append(
                f"  {'ROLE':12} {'SOURCE':26} {'SLICE':15} {'SR/CH':10} "
                f"{'RMS':>6} {'PEAK':>6} {'CREST':>6} {'FLAT1-4':>7} {'3-8k':>6} {'LRm/LRh':>11} {'CLIP':>5} {'VERDICT':>7}"
            )
            for r in arows:
                rms_s = f"{r['rms_dbfs']:6.1f}" if r["rms_dbfs"] is not None else "   n/a"
                pk_s = f"{r['peak_dbfs']:+6.1f}" if r["peak_dbfs"] is not None else "   n/a"
                cr_s = f"{r['crest_db']:5.1f}" if r["crest_db"] is not None else "  n/a"
                fl_s = f"{r['flatness_1k_4k']:6.3f}" if r["flatness_1k_4k"] is not None else "    n/a"
                air_s = f"{r['air_3k_8k_db']:6.1f}" if r["air_3k_8k_db"] is not None else "   n/a"
                lr_s = f"{r['lr_mid']:+.2f}/{r['lr_high']:+.2f}" if r["lr_mid"] is not None else "   n/a     "
                clp_s = f"{r['clipped']:5d}" if r["clipped"] is not None else "  n/a"
                lines.append(
                    f"  {r['role'][:12]:12} {str(r['source'])[:26]:26} {r['slice'][:15]:15} {r['sr_ch']:10} "
                    f"{rms_s:>6} {pk_s:>6} {cr_s:>6} {fl_s:>7} {air_s:>6} {lr_s:>11} {clp_s:>5} {r['verdict']:>7}"
                )
        for af in afindings:
            lines.append(f"  [{af['level']:4}] {af['code']}: {af['message']}")
    return "\n".join(lines)


def scrub_report_paths(rep: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of `rep` with local mount/home paths replaced by `$H3_*` tokens."""
    def _walk(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_walk(v) for v in x]
        if isinstance(x, str):
            return _scrub_path_str(x)
        return x
    return _walk(rep)


def run_transform_preflight(argv: list[str] | None = None) -> tuple[int, list[dict[str, Any]], str]:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*", help="API workflow JSON(s) or raw video/audio/image files")
    ap.add_argument("--graph", action="append", default=[], help="ComfyUI API graph JSON path (repeatable)")
    ap.add_argument("--role", choices=("ref_audio_1", "ref_audio_2", "freeze_audio", "output"), default="output")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--length", type=int, default=None)
    ap.add_argument("--other-ref-dur", action="append", type=float, default=[])
    ap.add_argument("--volume-db", type=float, default=0.0)
    ap.add_argument("--json", dest="json_out", default=None, help="Write unified JSON report (path-scrubbed)")
    ap.add_argument("--strict", action="store_true", help="Exit 1 on any WARN or FAIL (default: exit 0)")
    ap.add_argument("--fail-on-error", action="store_true", help="Exit 1 on FAIL only (default: exit 0)")
    args = ap.parse_args(argv)

    if not args.targets and not args.graph:
        ap.error("provide at least one graph JSON or media file")

    reports: list[dict[str, Any]] = []
    for gspec in args.graph:
        gp = Path(os.path.expandvars(gspec)).expanduser()
        if not gp.is_file():
            raise pa.PreflightIOError(f"graph JSON not found: {gp}")
        raw = json.loads(gp.read_text())
        reports.append(inspect_graph(raw, label=str(gp)))

    for tspec in args.targets:
        tp = Path(os.path.expandvars(tspec)).expanduser()
        if tspec.endswith(".json"):
            if not tp.is_file():
                raise pa.PreflightIOError(f"graph JSON not found: {tp}")
            raw = json.loads(tp.read_text())
            reports.append(inspect_graph(raw, label=str(tp)))
        else:
            reports.append(
                inspect_media_file(
                    tspec,
                    role=args.role,
                    start_s=args.start,
                    duration_s=args.duration,
                    length=args.length,
                    other_ref_durs=list(args.other_ref_dur or []),
                    volume_db=args.volume_db,
                )
            )

    text = "\n\n".join(format_transform_report(r) for r in reports)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"reports": [scrub_report_paths(r) for r in reports]}, indent=2) + "\n")

    rc = 0
    if args.strict or args.fail_on_error:
        for r in reports:
            all_f = (
                list(r.get("video_findings") or [])
                + list(r.get("sampling_findings") or [])
                + list((r.get("audio_report") or {}).get("findings") or [])
            )
            if any(f.get("level") == "FAIL" for f in all_f):
                rc = 1
                break
            if args.strict and any(f.get("level") == "WARN" for f in all_f):
                rc = 1
                break
    return rc, reports, text


def main(argv: list[str] | None = None) -> int:
    try:
        rc, _reports, text = run_transform_preflight(argv)
        print(text)
        return rc
    except pa.PreflightIOError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
