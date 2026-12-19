"""ComfyUI node wrapper (`MiniMaxH3SurfelStage`) for `surfel_stage.py`.

Exposes the multi-layer 2D-Gaussian surfel stage engine directly inside ComfyUI
graphs and H3 Studio (`dolly_zoom` Hitchcock counter-zoom, `clay` / `rgb` /
`inv_depth` / rack-focus `dof_rgb`, `carve_mask` ghost removal, Z-buffered
3D `actor_image` cutouts + contact shadows, directional `light_keyframes`,
camera-space stereo `@pan`/`@gain` `MiniMaxH3SoundCues` strings, and moving
`disocclusion_mask` / `depth_band_mask` outputs).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from comfy_api.latest import io, ui

try:
    from . import camera_trajectory as _cam
    from . import h3_rules as _rules
    from . import sound_cues as _sound_cues
    from . import surfel_stage as _surfel
    from .reference_conditioning import (
        H3References,
        REFERENCES_CHAIN_TOOLTIP,
        RuntimeVideoReference,
        _appended_preview,
        _image_shape,
        _reference_tuple,
    )
except ImportError:  # standalone invocation from repo root
    import camera_trajectory as _cam
    import h3_rules as _rules
    import sound_cues as _sound_cues
    import surfel_stage as _surfel
    from reference_conditioning import (
        H3References,
        REFERENCES_CHAIN_TOOLTIP,
        RuntimeVideoReference,
        _appended_preview,
        _image_shape,
        _reference_tuple,
    )


SURFEL_STAGE_RENDER_MODES: tuple[str, ...] = _rules.SURFEL_STAGE_RENDER_MODES
SURFEL_STAGE_PRESETS: tuple[str, ...] = _rules.SURFEL_STAGE_PRESETS

_LINE_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?s?)\s*:\s*(.+?)\s*$")
_ALLOWED_CAM_KEYS: frozenset[str] = frozenset({
    "yaw", "pitch", "roll", "dolly", "truck", "rise", "fov_x", "focus_z", "aperture"
})
_ALLOWED_LIGHT_KEYS: frozenset[str] = frozenset({"az", "el"})
_ALLOWED_ACTOR_KEYS: frozenset[str] = frozenset({"x", "y", "z", "scale", "yaw", "lift", "flip"})


def _parse_kv_line(line: str, allowed_keys: frozenset[str], *, line_no: int, who: str) -> dict[str, float]:
    vals: dict[str, float] = {}
    for chunk in re.split(r"[,\s]+", line.strip()):
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"{who} line {line_no}: expected `key=value`, got {chunk!r}")
        k, v = chunk.split("=", 1)
        key = k.strip().lower()
        if key not in allowed_keys:
            raise ValueError(f"{who} line {line_no}: unknown key {key!r} (expected one of {sorted(allowed_keys)})")
        if key == "flip":
            raw = v.strip().lower()
            if raw in ("1", "true", "yes"):
                vals[key] = 1.0
            elif raw in ("0", "false", "no"):
                vals[key] = 0.0
            else:
                raise ValueError(f"{who} line {line_no}: invalid `flip={v!r}`")
            continue
        fval = float(v.strip())
        if not math.isfinite(fval):
            raise ValueError(f"{who} line {line_no}: non-finite value for {key!r}")
        vals[key] = fval
    return vals


def parse_stage_camera_keyframes(
    spec: str,
    length: int,
    *,
    default_focus_z_m: float | None = None,
    default_aperture_px: float = 0.0,
) -> tuple[_surfel.CameraRigKeyframe, ...]:
    """Parse multiline camera rig keyframes (6-DOF + `fov_x`, `focus_z`, `aperture`)."""
    n_frames = int(length)
    if n_frames < 5:
        raise ValueError(f"MiniMaxH3SurfelStage requires length >= 5 frames (got {n_frames})")
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("MiniMaxH3SurfelStage: `camera_keyframes` is empty for preset='custom_keyframes'")

    by_frame: dict[int, _surfel.CameraRigKeyframe] = {}
    for line_no, raw_line in enumerate(spec.splitlines(), 1):
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        m = _LINE_RE.match(stripped)
        if not m:
            raise ValueError(
                f"MiniMaxH3SurfelStage camera line {line_no}: expected `<frame_or_s>: key=val, ...`, got {stripped!r}"
            )
        frame = _cam._parse_frame_token(m.group(1), n_frames, line_no=line_no)
        vals = _parse_kv_line(m.group(2), _ALLOWED_CAM_KEYS, line_no=line_no, who="MiniMaxH3SurfelStage camera")
        by_frame[frame] = _surfel.CameraRigKeyframe(
            frame=frame,
            yaw=vals.get("yaw", 0.0),
            pitch=vals.get("pitch", 0.0),
            roll=vals.get("roll", 0.0),
            dolly=vals.get("dolly", 0.0),
            truck=vals.get("truck", 0.0),
            rise=vals.get("rise", 0.0),
            fov_x_deg=vals.get("fov_x"),
            focus_z_m=vals.get("focus_z", default_focus_z_m),
            aperture_px=vals.get("aperture", float(default_aperture_px)),
        )
    if not by_frame:
        raise ValueError("MiniMaxH3SurfelStage: no valid camera keyframes parsed")
    if 0 not in by_frame:
        by_frame[0] = _surfel.CameraRigKeyframe(
            frame=0,
            focus_z_m=default_focus_z_m,
            aperture_px=float(default_aperture_px),
        )
    return tuple(by_frame[k] for k in sorted(by_frame))


def build_stage_preset_keyframes(
    preset: str,
    length: int,
    *,
    strength: float = 1.0,
    depth_ratio: float = 3.2,
    base_fov_x_deg: float = 50.0,
    focus_z_m: float = 2.5,
    aperture_px: float = 6.0,
    use_dof: bool = False,
) -> tuple[_surfel.CameraRigKeyframe, ...]:
    """Build start/end `CameraRigKeyframe` pair for built-in `MiniMaxH3SurfelStage` presets."""
    if preset not in SURFEL_STAGE_PRESETS or preset == "custom_keyframes":
        raise ValueError(f"Unknown stage camera preset {preset!r}")
    end_f = max(1, int(length) - 1)
    ap = float(aperture_px) if use_dof else 0.0
    fz = float(focus_z_m) if use_dof else None

    if preset == "static":
        return (
            _surfel.CameraRigKeyframe(frame=0, focus_z_m=fz, aperture_px=ap),
            _surfel.CameraRigKeyframe(frame=end_f, focus_z_m=fz, aperture_px=ap),
        )
    if preset == "dolly_zoom":
        # Hitchcock counter-zoom: keep pivot subject apparent scale locked (`(1 - dolly) * tan(fov_end/2) = tan(fov_0/2)`).
        s = float(strength)
        dolly_end = max(-0.45, min(0.55, 0.30 * s))
        fov0 = max(20.0, min(110.0, float(base_fov_x_deg)))
        tan_half0 = math.tan(math.radians(fov0 * 0.5))
        scale_r = max(0.35, 1.0 - dolly_end)
        fov_end = max(20.0, min(110.0, math.degrees(2.0 * math.atan(tan_half0 / scale_r))))
        return (
            _surfel.CameraRigKeyframe(frame=0, dolly=0.0, fov_x_deg=fov0, focus_z_m=fz, aperture_px=ap),
            _surfel.CameraRigKeyframe(frame=end_f, dolly=dolly_end, fov_x_deg=fov_end, focus_z_m=fz, aperture_px=ap),
        )

    cam_kfs = _cam.build_preset_keyframes(preset, length, strength=float(strength), depth_ratio=depth_ratio)
    return tuple(
        _surfel.CameraRigKeyframe(
            frame=k.frame,
            yaw=k.yaw,
            pitch=k.pitch,
            roll=0.0,
            dolly=k.dolly,
            truck=k.truck,
            rise=k.rise,
            fov_x_deg=None,
            focus_z_m=fz,
            aperture_px=ap,
        )
        for k in cam_kfs
    )


def parse_light_keyframes(spec: str, length: int) -> tuple[_surfel.LightKeyframe, ...] | None:
    """Parse optional `<frame_or_s>: az=<deg>, el=<deg>` directional light keyframes."""
    if not isinstance(spec, str) or not spec.strip():
        return None
    n_frames = int(length)
    by_frame: dict[int, _surfel.LightKeyframe] = {}
    for line_no, raw_line in enumerate(spec.splitlines(), 1):
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        m = _LINE_RE.match(stripped)
        if not m:
            raise ValueError(
                f"MiniMaxH3SurfelStage light line {line_no}: expected `<frame_or_s>: az=..., el=...`, got {stripped!r}"
            )
        frame = _cam._parse_frame_token(m.group(1), n_frames, line_no=line_no)
        vals = _parse_kv_line(m.group(2), _ALLOWED_LIGHT_KEYS, line_no=line_no, who="MiniMaxH3SurfelStage light")
        by_frame[frame] = _surfel.LightKeyframe(
            frame=frame,
            azimuth_deg=vals.get("az", -25.0),
            elevation_deg=vals.get("el", 35.0),
        )
    if not by_frame:
        return None
    return tuple(by_frame[k] for k in sorted(by_frame))


def _parse_actor_audio_cue(cue_spec: str, length: int) -> tuple[str, tuple[int, ...]]:
    raw = str(cue_spec or "").strip()
    if not raw:
        return "", ()
    parts = raw.split()
    preset = parts[0].strip().lower()
    if preset not in _sound_cues.SOUND_CUE_PRESETS:
        raise ValueError(
            f"MiniMaxH3SurfelStage: unknown actor_audio_cue preset {parts[0]!r} "
            f"(expected one of {sorted(_sound_cues.SOUND_CUE_PRESETS)})"
        )
    frames: list[int] = []
    step = 0
    start_f = 0
    for tok in parts[1:]:
        if tok.startswith("@frames="):
            for f_tok in tok[len("@frames="):].split(","):
                f_tok = f_tok.strip()
                if not f_tok:
                    continue
                f_val = int(f_tok)
                if f_val < 0:
                    f_val = int(length) + f_val
                if 0 <= f_val < int(length):
                    frames.append(f_val)
        elif tok.startswith("@every="):
            step = int(tok[len("@every="):])
            if step <= 0:
                raise ValueError(f"MiniMaxH3SurfelStage: @every must be > 0, got {step}")
        elif tok.startswith("@start="):
            start_f = max(0, int(tok[len("@start="):]))
        else:
            raise ValueError(f"MiniMaxH3SurfelStage: unknown actor_audio_cue token {tok!r}")
    if step > 0:
        frames.extend(range(start_f, int(length), step))
    return preset, tuple(sorted(set(frames)))


def parse_actor_keyframes(spec: str, length: int, audio_cue_spec: str = "") -> _surfel.ActorTrajectory:
    """Parse `<frame_or_s>: x=<m>, y=<m>, z=<m>, scale=<s>, yaw=<deg>, lift=<m>, flip=<0|1>` waypoints."""
    n_frames = int(length)
    raw_spec = spec if isinstance(spec, str) and spec.strip() else _rules.SURFEL_STAGE_DEFAULTS["actor_keyframes"]
    by_frame: dict[int, _surfel.ActorWaypoint] = {}
    for line_no, raw_line in enumerate(raw_spec.splitlines(), 1):
        stripped = raw_line.split("#", 1)[0].strip()
        if not stripped:
            continue
        m = _LINE_RE.match(stripped)
        if not m:
            raise ValueError(
                f"MiniMaxH3SurfelStage actor line {line_no}: expected `<frame_or_s>: x=..., y=..., z=...`, got {stripped!r}"
            )
        frame = _cam._parse_frame_token(m.group(1), n_frames, line_no=line_no)
        vals = _parse_kv_line(m.group(2), _ALLOWED_ACTOR_KEYS, line_no=line_no, who="MiniMaxH3SurfelStage actor")
        by_frame[frame] = _surfel.ActorWaypoint(
            frame=frame,
            x_m=vals.get("x", 0.0),
            y_m=vals.get("y", 0.0),
            z_m=max(0.3, vals.get("z", 2.2)),
            scale=max(0.1, vals.get("scale", 1.0)),
            yaw_deg=vals.get("yaw", 0.0),
            flip_x=bool(vals.get("flip", 0.0) >= 0.5),
            hop_lift_m=vals.get("lift", 0.0),
        )
    if not by_frame:
        raise ValueError("MiniMaxH3SurfelStage: no valid actor_keyframes parsed")
    preset, cue_frames = _parse_actor_audio_cue(audio_cue_spec, n_frames)
    return _surfel.ActorTrajectory(
        waypoints=tuple(by_frame[k] for k in sorted(by_frame)),
        audio_cue_preset=preset,
        audio_cue_frames=cue_frames,
    )


class MiniMaxH3SurfelStage(io.ComfyNode):
    """Unified multi-layer 2D-Gaussian surfel stage returning `<Video N>` + G-buffer masks + `@pan` cues."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        d = _rules.SURFEL_STAGE_DEFAULTS
        return io.Schema(
            node_id="MiniMaxH3SurfelStage",
            display_name="MiniMax H3 3D Surfel Stage",
            category="MiniMaxH3/references",
            description=(
                "Multi-layer metric 2D-Gaussian surfel stage (`surfel_stage.py`): lifts `<Picture 1>` "
                "via HyDen MoGe-2, supports `clay | rgb | inv_depth | dof_rgb` shading, Hitchcock "
                "`dolly_zoom` + 6-DOF presets, `carve_mask` background removal, Z-buffered 3D actor "
                "cutouts + contact shadow decals, directional clay relighting sweeps, rack focus, "
                "`disocclusion_mask` & `depth_band_mask` masks, and camera-space stereo `@pan`/`@gain` "
                "`MiniMaxH3SoundCues` text."
            ),
            inputs=[
                io.Image.Input("image", tooltip="Background scene still (`<Picture 1>` / Frame 0) lifted into metric 3D surfels."),
                io.Int.Input("length", default=d["length"], min=5, max=4097, tooltip="Clip length at 24 fps."),
                io.Combo.Input("preset", options=list(SURFEL_STAGE_PRESETS), default=d["preset"],
                               tooltip="Camera rig trajectory preset (`dolly_zoom` counter-zoom default) or `custom_keyframes`."),
                io.Float.Input("strength", default=d["strength"], min=0.1, max=2.0, step=0.05, optional=True,
                               tooltip="Motion amplitude multiplier for built-in presets."),
                io.Combo.Input("render_mode", options=list(SURFEL_STAGE_RENDER_MODES), default=d["render_mode"],
                               tooltip="`clay` (cleanest structural parallax), `rgb`, `inv_depth`, or rack-focus `dof_rgb`."),
                io.String.Input("camera_keyframes", multiline=True, default=d["camera_keyframes"], optional=True,
                                tooltip="Used when `preset=custom_keyframes` (`<f>: yaw=..., pitch=..., roll=..., dolly=..., truck=..., rise=..., fov_x=..., focus_z=..., aperture=...`)."),
                io.Combo.Input("fov_mode", options=list(_cam.FOV_MODES), default=d["fov_mode"], optional=True),
                io.Float.Input("fov_x_deg", default=d["fov_x_deg"], min=20.0, max=110.0, step=1.0, optional=True),
                io.Combo.Input("void_fill", options=list(_cam.VOID_FILL_MODES), default=d["void_fill"], optional=True),
                io.Int.Input("canvas_width", default=d["canvas_width"], min=128, max=1024, step=32, optional=True),
                io.Int.Input("canvas_height", default=d["canvas_height"], min=128, max=1024, step=32, optional=True),
                io.Mask.Input("carve_mask", optional=True, tooltip="Optional Layer-0 foreground mask to carve out before inserting an independent `actor_image` layer."),
                io.Image.Input("actor_image", optional=True, tooltip="Optional 3D actor/portal card image placed along `actor_keyframes`."),
                io.Mask.Input("actor_mask", optional=True, tooltip="Optional alpha mask for `actor_image` (`opacity > 0.5` occludes cleanly in 3D)."),
                io.String.Input("actor_keyframes", multiline=True, default=d["actor_keyframes"], optional=True,
                                tooltip="3D metric actor waypoints `<frame_or_s>: x=<m>, y=<m>, z=<m>, scale=<s>, yaw=<deg>, lift=<m>`."),
                io.String.Input("actor_audio_cue", default=d["actor_audio_cue"], optional=True,
                                tooltip="Optional spatial sound cue generator e.g. `step @every=24` or `slam @frames=48,96`."),
                io.Boolean.Input("cast_actor_shadow", default=d["cast_actor_shadow"], optional=True,
                                 tooltip="Add a soft non-occluding ground-plane contact shadow beneath `actor_image`."),
                io.String.Input("light_keyframes", multiline=True, default=d["light_keyframes"], optional=True,
                                tooltip="Optional directional clay relighting keyframes (`<frame_or_s>: az=<deg>, el=<deg>`)."),
                io.Float.Input("focus_z_m", default=d["focus_z_m"], min=0.2, max=50.0, step=0.1, optional=True,
                               tooltip="Focal plane depth in meters when `render_mode=dof_rgb`."),
                io.Float.Input("aperture_px", default=d["aperture_px"], min=0.5, max=32.0, step=0.5, optional=True,
                               tooltip="Blur radius in pixels when `render_mode=dof_rgb`."),
                io.Boolean.Input("depth_band_enabled", default=d["depth_band_enabled"], optional=True,
                                 tooltip="Output a live `depth_band_mask` over `[depth_band_near_q, depth_band_far_q]` depth quantiles."),
                io.Float.Input("depth_band_near_q", default=d["depth_band_near_q"], min=0.0, max=0.95, step=0.05, optional=True),
                io.Float.Input("depth_band_far_q", default=d["depth_band_far_q"], min=0.05, max=1.0, step=0.05, optional=True),
                io.Float.Input("depth_band_feather", default=d["depth_band_feather"], min=0.01, max=0.50, step=0.01, optional=True),
                io.Audio.Input("audio", optional=True, tooltip="Optional WAV/audio for musical `beat_speed_gain` progress warping."),
                io.Float.Input("beat_speed_gain", default=d["beat_speed_gain"], min=0.0, max=2.0, step=0.05, optional=True),
                H3References.Input("references", optional=True, tooltip=REFERENCES_CHAIN_TOOLTIP),
                io.Boolean.Input("use_vae", default=d["use_vae"], optional=True),
            ],
            outputs=[
                H3References.Output(display_name="references"),
                io.Image.Output(display_name="preview_frames"),
                io.Mask.Output(display_name="disocclusion_mask"),
                io.Mask.Output(display_name="depth_band_mask"),
                io.String.Output(display_name="sound_cues_text"),
                io.String.Output(display_name="report"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image,
        length: int = _rules.SURFEL_STAGE_DEFAULTS["length"],
        preset: str = _rules.SURFEL_STAGE_DEFAULTS["preset"],
        strength: float = _rules.SURFEL_STAGE_DEFAULTS["strength"],
        render_mode: str = _rules.SURFEL_STAGE_DEFAULTS["render_mode"],
        camera_keyframes: str = _rules.SURFEL_STAGE_DEFAULTS["camera_keyframes"],
        fov_mode: str = _rules.SURFEL_STAGE_DEFAULTS["fov_mode"],
        fov_x_deg: float = _rules.SURFEL_STAGE_DEFAULTS["fov_x_deg"],
        void_fill: str = _rules.SURFEL_STAGE_DEFAULTS["void_fill"],
        canvas_width: int = _rules.SURFEL_STAGE_DEFAULTS["canvas_width"],
        canvas_height: int = _rules.SURFEL_STAGE_DEFAULTS["canvas_height"],
        carve_mask=None,
        actor_image=None,
        actor_mask=None,
        actor_keyframes: str = _rules.SURFEL_STAGE_DEFAULTS["actor_keyframes"],
        actor_audio_cue: str = _rules.SURFEL_STAGE_DEFAULTS["actor_audio_cue"],
        cast_actor_shadow: bool = _rules.SURFEL_STAGE_DEFAULTS["cast_actor_shadow"],
        light_keyframes: str = _rules.SURFEL_STAGE_DEFAULTS["light_keyframes"],
        focus_z_m: float = _rules.SURFEL_STAGE_DEFAULTS["focus_z_m"],
        aperture_px: float = _rules.SURFEL_STAGE_DEFAULTS["aperture_px"],
        depth_band_enabled: bool = _rules.SURFEL_STAGE_DEFAULTS["depth_band_enabled"],
        depth_band_near_q: float = _rules.SURFEL_STAGE_DEFAULTS["depth_band_near_q"],
        depth_band_far_q: float = _rules.SURFEL_STAGE_DEFAULTS["depth_band_far_q"],
        depth_band_feather: float = _rules.SURFEL_STAGE_DEFAULTS["depth_band_feather"],
        audio=None,
        beat_speed_gain: float = _rules.SURFEL_STAGE_DEFAULTS["beat_speed_gain"],
        references=None,
        use_vae: bool = _rules.SURFEL_STAGE_DEFAULTS["use_vae"],
    ) -> io.NodeOutput:
        _image_shape(image, "image")
        n_frames = int(length)
        if n_frames < 5:
            raise ValueError(f"MiniMaxH3SurfelStage requires length >= 5 frames (got {n_frames})")
        if render_mode not in SURFEL_STAGE_RENDER_MODES:
            raise ValueError(f"Unknown render_mode {render_mode!r}; expected one of {SURFEL_STAGE_RENDER_MODES}")
        if void_fill not in _cam.VOID_FILL_MODES:
            raise ValueError(f"Unknown void_fill {void_fill!r}; expected one of {_cam.VOID_FILL_MODES}")

        cw = max(128, (int(canvas_width) // 32) * 32)
        ch = max(128, (int(canvas_height) // 32) * 32)
        nchw = _cam._fit_cover_tensor(image, cw * 2, ch * 2)
        lift = _cam.lift_scene_geometry(
            nchw,
            fov_mode=fov_mode,
            fov_x_deg=float(fov_x_deg),
            apply_border_hygiene=True,
        )
        run_dev = lift.points_hw3.device
        rgb_hw3 = nchw[0].permute(1, 2, 0).to(device=run_dev, dtype=torch.float32)
        sky_dome_z = max(lift.bg_p90_m * 2.8, lift.pivot_z_m * 5.0)
        carve_aligned = (
            _surfel._fit_cover_mask_hw(carve_mask, ch * 2, cw * 2, run_dev)
            if carve_mask is not None
            else None
        )
        scene = _surfel.build_scene_layers_from_lift(
            lift.points_hw3,
            rgb_hw3,
            lift.valid_hw,
            lift.K_3x3,
            sky_hw=lift.sky_hw,
            sky_dome_z=sky_dome_z,
            carve_mask=carve_aligned,
            pivot_z_m=lift.pivot_z_m,
            bg_p90_m=lift.bg_p90_m,
            depth_ratio=lift.depth_ratio,
            fov_xy=lift.fov_xy,
        )

        has_actor = actor_image is not None
        if has_actor:
            _image_shape(actor_image, "actor_image")
            act_img0 = actor_image[0].to(device=run_dev, dtype=torch.float32).clamp(0.0, 1.0)
            ah, aw = int(act_img0.shape[0]), int(act_img0.shape[1])
            act_rgb = act_img0[..., :3]
            if int(act_rgb.shape[-1]) == 1:
                act_rgb = act_rgb.expand(-1, -1, 3)
            if actor_mask is not None:
                am = _surfel._mask_to_hw(actor_mask, run_dev)
                if am.shape != (ah, aw):
                    am = F.interpolate(am[None, None], size=(ah, aw), mode="bilinear", align_corners=False)[0, 0]
                act_alp = am.clamp(0.0, 1.0)
            elif int(act_img0.shape[-1]) >= 4:
                act_alp = act_img0[..., 3].clamp(0.0, 1.0)
            else:
                act_alp = torch.ones((ah, aw), device=run_dev, dtype=torch.float32)

            traj = parse_actor_keyframes(actor_keyframes, n_frames, audio_cue_spec=actor_audio_cue)
            emit_shadow = bool(cast_actor_shadow) and bool((act_alp > 0.08).any())
            if emit_shadow:
                shadow_traj = _surfel.ActorTrajectory(waypoints=traj.waypoints)
                scene = scene.with_layer(
                    _surfel.build_shadow_decal_layer(
                        layer_id=2,
                        trajectory=shadow_traj,
                        device=run_dev,
                    )
                )
            scene = scene.with_layer(
                _surfel.build_planar_card_layer(
                    act_rgb,
                    act_alp,
                    layer_id=3 if emit_shadow else 2,
                    name="actor_card",
                    trajectory=traj,
                )
            )

        use_dof = render_mode == "dof_rgb"
        cam_kfs = (
            parse_stage_camera_keyframes(
                camera_keyframes,
                n_frames,
                default_focus_z_m=float(focus_z_m) if use_dof else None,
                default_aperture_px=float(aperture_px) if use_dof else 0.0,
            )
            if preset == "custom_keyframes"
            else build_stage_preset_keyframes(
                preset,
                n_frames,
                strength=float(strength),
                depth_ratio=lift.depth_ratio,
                base_fov_x_deg=lift.fov_xy[0],
                focus_z_m=float(focus_z_m),
                aperture_px=float(aperture_px),
                use_dof=use_dof,
            )
        )
        light_kfs = parse_light_keyframes(light_keyframes, n_frames)
        q_lo = max(0.0, min(0.95, float(depth_band_near_q)))
        q_hi = max(q_lo + 0.05, min(1.0, float(depth_band_far_q)))
        depth_band = (
            (q_lo, q_hi, max(0.01, float(depth_band_feather)))
            if depth_band_enabled
            else None
        )
        t_curve = _cam.compute_beat_progress_curve(n_frames, audio, float(beat_speed_gain))

        channels = [render_mode, "disocclusion_mask"]
        if depth_band is not None:
            channels.append("depth_band_mask")
        res = _surfel.render_stage_sequence(
            scene,
            cam_kfs,
            n_frames,
            cw,
            ch,
            channels=channels,
            void_fill=void_fill,
            light_kfs=light_kfs,
            depth_band=depth_band,
            t_curve=t_curve,
        )

        rgb_out = getattr(res, render_mode)
        assert rgb_out is not None
        frames_t = torch.from_numpy(rgb_out).contiguous()
        disc_t = torch.from_numpy(res.disocclusion_mask if res.disocclusion_mask is not None else np.zeros((n_frames, ch, cw), dtype=np.float32)).contiguous()
        band_t = torch.from_numpy(res.depth_band_mask if res.depth_band_mask is not None else np.zeros((n_frames, ch, cw), dtype=np.float32)).contiguous()

        records = _reference_tuple(references) + (
            RuntimeVideoReference(
                frames=frames_t,
                loaded_fps=_cam.VIDEO_FPS,
                soundtrack=None,
                use_vae=bool(use_vae),
                allow_upscale=False,
                valid_mask=(1.0 - disc_t).clamp(0.0, 1.0),
            ),
        )
        stats: dict[str, Any] = {
            **res.stats,
            "preset": preset,
            "render_mode": render_mode,
            "strength": round(float(strength), 3),
            "fov_deg": [round(lift.fov_xy[0], 2), round(lift.fov_xy[1], 2)],
            "pivot_z_m": round(lift.pivot_z_m, 3),
            "depth_ratio": round(lift.depth_ratio, 3),
            "has_actor": has_actor,
            "has_carve_mask": carve_mask is not None,
            "audio_cue_events": len(res.spatial_audio_events),
        }
        detail = (
            f"surfel stage ({preset}, {render_mode}), {cw}x{ch}, {n_frames}f "
            f"(layers={res.stats['num_layers']}, surfels={res.stats['num_surfels']:,}, "
            f"max_void={res.stats['void_frac_max']*100:.1f}%, cues={len(res.spatial_audio_events)})"
        )
        text_ui = ui.PreviewText(_appended_preview(records, 1, detail)).as_dict()
        return io.NodeOutput(
            records,
            frames_t,
            disc_t,
            band_t,
            res.sound_cues_text,
            json.dumps(stats, indent=2),
            ui=text_ui,
        )
