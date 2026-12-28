"""Isolated ActionMeshV2 worker (`lift` and `render` subcommands).

Runs under `H3_ACTIONMESH_PYTHON` (mesh-only ActionMeshV2 + TripoSG + diso + Mitsuba 3).
Never uses TripoSplat, Gaussians mode, or DINOv3. Reads all weights from `H3_MODEL_STORE`.
Pure geometry helpers (`upsample_vertices`, `build_floor_disc`, `compute_vertex_normals`)
stay importable without CUDA or Mitsuba initialization for offline unit checks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "bench") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bench"))

from _lib.actionmesh_4d import BUSY_EXIT_CODE, CAMERA_PRESETS, parse_size  # noqa: E402


def step(label: str) -> None:
    """Emit a single-line progress marker for callers such as H3 Studio."""
    print(f"STEP {label}", flush=True)


def upsample_vertices(vertices: np.ndarray, target_frames: int) -> np.ndarray:
    """Smoothly resample `(T, V, 3)` vertices onto `target_frames` via CubicSpline on `[0, 1]`."""
    t_raw = int(vertices.shape[0])
    target_frames = int(target_frames)
    if target_frames <= 0:
        raise ValueError(f"target_frames must be positive, got {target_frames}")
    if target_frames == t_raw:
        return vertices.astype(np.float32, copy=False)
    from scipy.interpolate import CubicSpline

    x_in = np.linspace(0.0, 1.0, t_raw)
    x_out = np.linspace(0.0, 1.0, target_frames)
    flat = vertices.reshape(t_raw, -1).astype(np.float32)
    cs = CubicSpline(x_in, flat, axis=0, bc_type="not-a-knot")
    return cs(x_out).astype(np.float32).reshape(target_frames, vertices.shape[1], 3)


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth vertex normals for `(V, 3)` float32 vertices and `(F, 3)` faces."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    vn = np.zeros_like(vertices, dtype=np.float32)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=-1, keepdims=True)
    vn /= np.maximum(norms, 1e-8)
    return vn


def opencv_to_mitsuba_c2w_matrix(R_w2c: np.ndarray, t_w2c: np.ndarray) -> np.ndarray:
    """Convert OpenCV `(R_w2c, t_w2c)` (`+X right, +Y down, +Z forward`) into a `4x4` Mitsuba `to_world` matrix.

    Mitsuba's perspective camera uses `+X left (u=0), +Y up (v=0), +Z forward`, so
    `p_mi_cam = diag(-1, -1, +1) @ p_cv_cam` (`det == +1`, strictly proper rotation).
    """
    R = np.asarray(R_w2c, dtype=np.float64)
    t = np.asarray(t_w2c, dtype=np.float64).reshape(3)
    origin = -(R.T @ t)
    R_c2w_mi = R.T @ np.diag([-1.0, -1.0, 1.0])
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = R_c2w_mi
    M[:3, 3] = origin
    return M


def place_actor_vertices_opencv(
    verts_raw: np.ndarray,
    anchor_xyz: tuple[float, float, float] | np.ndarray,
    scale: float = 0.78,
) -> np.ndarray:
    """Map Y-up `+Z`-front ActionMeshV2 vertices `(T, V, 3)` into OpenCV world coords grounded at `anchor_xyz`.

    Applies a proper `180°` X-axis rotation `(x, y, z)_yup -> (x, -y, -z)_cv` (`det == +1`) so the
    actor's front faces `-Z` toward the OpenCV camera while feet rest at `anchor_xyz[1]`.
    """
    v = np.asarray(verts_raw, dtype=np.float32)
    anchor = np.asarray(anchor_xyz, dtype=np.float32).reshape(3)
    s = float(scale)
    cx = float(np.median(v[:, :, 0]))
    cz = float(np.median(v[:, :, 2]))
    y_feet = float(np.percentile(v[:, :, 1].min(axis=1), 10))
    out = np.empty_like(v, dtype=np.float32)
    out[:, :, 0] = (v[:, :, 0] - cx) * s + anchor[0]
    out[:, :, 1] = -(v[:, :, 1] - y_feet) * s + anchor[1]
    out[:, :, 2] = -(v[:, :, 2] - cz) * s + anchor[2]
    return out


def build_floor_disc(
    cx: float,
    y_floor: float,
    cz: float,
    radius: float,
    segs: int = 128,
    rings: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """World-fixed turntable stage disc with subtle radial ridges and concentric rings for orbit parallax."""
    r_vals = np.linspace(0.0, float(radius), rings + 1, dtype=np.float32)
    a_vals = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=np.float32)
    rr, aa = np.meshgrid(r_vals, a_vals, indexing="ij")
    r_norm = rr / max(float(radius), 1e-6)
    spoke = np.power(np.maximum(np.cos(12.0 * aa), 0.0), 16.0) * (r_norm > 0.10)
    ring_wave = (
        np.exp(-((r_norm - 0.35) / 0.018) ** 2)
        + np.exp(-((r_norm - 0.68) / 0.018) ** 2)
        + np.exp(-((r_norm - 0.96) / 0.022) ** 2)
    )
    yy = float(y_floor) + 0.016 * spoke + 0.012 * ring_wave
    xx = float(cx) + rr * np.cos(aa)
    zz = float(cz) + rr * np.sin(aa)
    top_v = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    skirt_y = float(y_floor) - 0.045
    skirt_v = np.stack(
        [
            float(cx) + float(radius) * np.cos(a_vals),
            np.full(segs, skirt_y, dtype=np.float32),
            float(cz) + float(radius) * np.sin(a_vals),
        ],
        axis=-1,
    )
    verts = np.concatenate([top_v, skirt_v], axis=0).astype(np.float32)

    faces: list[list[int]] = []
    for ir in range(rings):
        for ia in range(segs):
            ia1 = (ia + 1) % segs
            p00 = ir * segs + ia
            p01 = ir * segs + ia1
            p10 = (ir + 1) * segs + ia
            p11 = (ir + 1) * segs + ia1
            if ir == 0:
                faces.append([p00, p11, p10])
            else:
                faces.append([p00, p01, p11])
                faces.append([p00, p11, p10])
    outer_base = rings * segs
    skirt_base = (rings + 1) * segs
    for ia in range(segs):
        ia1 = (ia + 1) % segs
        faces.append([outer_base + ia, outer_base + ia1, skirt_base + ia1])
        faces.append([outer_base + ia, skirt_base + ia1, skirt_base + ia])
    return verts, np.asarray(faces, dtype=np.uint32)


def _save_mask_sheet(frames: list, out_path: Path, count: int = 8) -> tuple[float, float]:
    """Save 4x2 RGBA silhouette check sheet and return `(fg_min_pct, fg_max_pct)`."""
    from PIL import Image, ImageDraw

    n = len(frames)
    covs = [float((np.asarray(f.getchannel("A"), dtype=np.float32) / 255.0).mean() * 100.0) for f in frames]
    idxs = np.linspace(0, n - 1, min(count, n)).round().astype(int)
    bg_rgb = np.array([28.0, 42.0, 62.0], dtype=np.float32)
    tile = 320
    cols = 4
    rows = (len(idxs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, rows * tile), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    for k, idx in enumerate(idxs):
        rgba = np.asarray(frames[int(idx)].convert("RGBA"), dtype=np.float32)
        alpha = rgba[..., 3:4] / 255.0
        comp = np.clip(rgba[..., :3] * alpha + bg_rgb * (1.0 - alpha), 0, 255).astype(np.uint8)
        im = Image.fromarray(comp)
        im.thumbnail((tile - 8, tile - 24), Image.Resampling.LANCZOS)
        r, c = divmod(k, cols)
        x0 = c * tile + (tile - im.width) // 2
        y0 = r * tile + 20 + (tile - 24 - im.height) // 2
        canvas.paste(im, (x0, y0))
        draw.text((c * tile + 8, r * tile + 4), f"idx {int(idx)}  fg {covs[int(idx)]:.1f}%", fill=(230, 235, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return min(covs), max(covs)


def _apply_mask_video(frames: list, mask_path: Path, start_frame: int, stride: int) -> list:
    """Attach external mask video/PNG-folder luminance or alpha (e.g. SAM 3.1) onto RGBA frames."""
    import cv2
    from PIL import Image

    if mask_path.is_dir():
        files = sorted(p for p in mask_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        selected = files[start_frame::stride][: len(frames)]
        if len(selected) < len(frames):
            raise ValueError(f"Mask folder has {len(selected)} frames after slicing, need {len(frames)}")
        masks = []
        for p in selected:
            im = Image.open(p)
            arr = np.asarray(im.getchannel("A") if "A" in im.getbands() else im.convert("L"), dtype=np.uint8)
            masks.append(arr)
    else:
        cap = cv2.VideoCapture(str(mask_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open mask video: {mask_path}")
        masks = []
        idx = 0
        try:
            while len(masks) < len(frames):
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx >= start_frame and (idx - start_frame) % stride == 0:
                    masks.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                idx += 1
        finally:
            cap.release()
        if len(masks) < len(frames):
            raise ValueError(f"Mask video yielded {len(masks)} frames after slicing, need {len(frames)}")

    out = []
    for frame, m in zip(frames, masks):
        rgba = np.asarray(frame.convert("RGBA"), dtype=np.uint8).copy()
        h, w = rgba.shape[:2]
        if m.shape[:2] != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        rgba[..., 3] = m
        out.append(Image.fromarray(rgba))
    return out


def _take_the_card() -> None:
    from _lib import gpu_gate

    try:
        gpu_gate.hold_job_lock("actionmesh_4d")
        gpu_gate.refuse_if_peers()
        if gpu_gate.refuse_if_server_busy():
            gpu_gate.free_server()
    except gpu_gate.Refused as why:
        print(f"BUSY {why}", flush=True)
        sys.exit(BUSY_EXIT_CODE)


def _model_dirs() -> tuple[Path, Path, Path, Path]:
    store_raw = os.environ.get("H3_MODEL_STORE", "").strip()
    if not store_raw:
        raise RuntimeError("H3_MODEL_STORE is not set")
    store = Path(store_raw)
    paths = (
        store / "facebook_ActionMeshV2",
        store / "facebook_dinov2-large",
        store / "VAST-AI_TripoSG",
        store / "briaai_RMBG-1.4",
    )
    missing = [p.name for p in paths if not p.is_dir()]
    if missing:
        raise RuntimeError(f"Missing ActionMeshV2 mesh weights in H3_MODEL_STORE: {', '.join(missing)}")
    return paths


def _save_sheet(frames: np.ndarray, out_path: Path, count: int = 8, labels: list[str] | None = None) -> None:
    from PIL import Image, ImageDraw

    n = int(frames.shape[0])
    idxs = np.linspace(0, n - 1, min(count, n)).round().astype(int)
    cols = 4
    rows = (len(idxs) + cols - 1) // cols
    tile_w = 384
    h, w = int(frames.shape[1]), int(frames.shape[2])
    tile_h = int(round(tile_w * h / w))
    bar = 22
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + bar)), (14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    for k, idx in enumerate(idxs):
        im = Image.fromarray(frames[int(idx)]).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        r, c = divmod(k, cols)
        x0 = c * tile_w
        y0 = r * (tile_h + bar)
        canvas.paste(im, (x0, y0 + bar))
        txt = labels[k] if labels else f"f{int(idx):03d} ({idx / 24.0:.2f}s)"
        draw.text((x0 + 8, y0 + 4), txt, fill=(230, 235, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def _cmd_lift(args: argparse.Namespace) -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if not args.no_gpu_gate:
        _take_the_card()

    weights, dinov2, triposg, rmbg = _model_dirs()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    try:
        from actionmeshv2.pipeline import ActionMeshV2
        from actionmeshv2.representations.mesh.representation import MeshConfig
        from actionmeshv2.video import BackgroundRemover, load_frames, preprocess_frames
    except ImportError as exc:
        raise RuntimeError(f"ActionMeshV2 lifting requires H3_ACTIONMESH_PYTHON: {exc}") from exc

    t0 = time.perf_counter()
    step("masking")
    frames = load_frames(args.input, args.start_frame, args.stride, args.max_frames)
    if len(frames) < 16:
        raise ValueError(f"ActionMeshV2 requires at least 16 frames, got {len(frames)}")
    if args.mask_video:
        frames = _apply_mask_video(frames, Path(args.mask_video), args.start_frame, args.stride)
    bg_remover = BackgroundRemover("cuda", weights=str(rmbg))
    t_mask = time.perf_counter()
    frames = preprocess_frames(frames, bg_remover, padding=args.padding)
    del bg_remover
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    mask_sec = time.perf_counter() - t_mask
    fg_min, fg_max = _save_mask_sheet(frames, out_dir / "mask_sheet.jpg")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for ActionMeshV2 lifting")
    torch.cuda.reset_peak_memory_stats()

    step("loading models")
    t_load = time.perf_counter()
    amv2 = ActionMeshV2.from_pretrained(
        str(weights),
        representation="mesh",
        dinov2=str(dinov2),
        triposg=str(triposg),
        device="cuda",
        verbose=True,
        seed=args.seed,
        low_vram=True,
        mesh=MeshConfig(face_decimation=args.face_decimation),
    )
    amv2.load_models(generate=args.asset is None)
    load_sec = time.perf_counter() - t_load

    step("lifting 4D mesh")
    t_anim = time.perf_counter()
    animation = amv2.animate(frames, args.asset)
    anim_sec = time.perf_counter() - t_anim

    step("saving mesh")
    save_fps = float(args.fps) / float(args.stride)
    animation.save(str(out_dir), fps=save_fps, glb_format="skinned")
    verts_raw = np.asarray(animation.vertices, dtype=np.float32)
    faces = np.asarray(animation.mesh.faces, dtype=np.int32)
    target_frames = int(args.target_frames) if args.target_frames else int(verts_raw.shape[0])
    verts_out = upsample_vertices(verts_raw, target_frames)

    np.savez_compressed(
        out_dir / "anim_verts.npz",
        vertices=verts_out,
        vertices_raw=verts_raw,
        faces=faces,
        fps=np.float32(args.fps),
    )

    problem = ""
    if fg_min < 1.0:
        problem = "The subject mask dropped nearly empty on part of this clip. Use a cleaner backdrop or pass a SAM 3.1 mask."
    elif fg_max > 90.0:
        problem = "The subject mask filled nearly the whole frame on part of this clip. Check mask_sheet.jpg or pass a SAM 3.1 mask."

    meta = {
        "mode": "video_to_4d" if args.asset is None else "video_plus_3d_to_4d",
        "representation": "mesh",
        "t_raw": int(verts_raw.shape[0]),
        "t_out": int(verts_out.shape[0]),
        "num_vertices": int(verts_raw.shape[1]),
        "num_faces": int(faces.shape[0]),
        "fps": float(args.fps),
        "save_fps_raw": save_fps,
        "seed": int(args.seed),
        "fg_min_pct": round(fg_min, 2),
        "fg_max_pct": round(fg_max, 2),
        "problem": problem,
        "used_external_mask": bool(args.mask_video),
        "mask_sec": round(mask_sec, 2),
        "load_sec": round(load_sec, 2),
        "anim_sec": round(anim_sec, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gb": round(float(torch.cuda.max_memory_allocated() / 1e9), 3),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    step("done")
    return 0


def _make_sensor(mi, eye: np.ndarray, target: np.ndarray, width: int, height: int, fov: float, spp: int):
    to_world = mi.ScalarTransform4f().look_at(
        origin=mi.ScalarPoint3f(float(eye[0]), float(eye[1]), float(eye[2])),
        target=mi.ScalarPoint3f(float(target[0]), float(target[1]), float(target[2])),
        up=mi.ScalarVector3f(0.0, 1.0, 0.0),
    )
    return mi.load_dict(
        {
            "type": "perspective",
            "fov": float(fov),
            "fov_axis": "smaller",
            "to_world": to_world,
            "film": {
                "type": "hdrfilm",
                "width": int(width),
                "height": int(height),
                "pixel_format": "rgba",
                "rfilter": {"type": "gaussian"},
            },
            "sampler": {"type": "independent", "sample_count": int(spp)},
        }
    )


def _cmd_render(args: argparse.Namespace) -> int:
    try:
        import drjit as dr
        import mediapy as media
        import mitsuba as mi
    except ImportError as exc:
        raise RuntimeError(f"ActionMeshV2 clay rendering requires H3_ACTIONMESH_PYTHON: {exc}") from exc

    step("rendering clay")
    mi.set_variant(args.mi_variant)
    if args.preset:
        preset = CAMERA_PRESETS[args.preset]
        az_start, az_end = preset.az_start, preset.az_end
        el_start, el_end = preset.el_start, preset.el_end
    else:
        az_start = 0.0 if args.az_start is None else float(args.az_start)
        az_end = 60.0 if args.az_end is None else float(args.az_end)
        el_start = 10.0 if args.el_start is None else float(args.el_start)
        el_end = 18.0 if args.el_end is None else float(args.el_end)

    data = np.load(args.verts)
    vertices = data["vertices"].astype(np.float32)
    faces = data["faces"].astype(np.uint32)
    fps = float(args.fps) if args.fps is not None else float(data["fps"])
    num_frames = int(vertices.shape[0])
    w, h = parse_size(args.size)
    bg = np.array([float(x) for x in args.bg.split(",")], dtype=np.float32).reshape(1, 1, 3)
    clay = np.array([float(x) for x in args.clay.split(",")], dtype=np.float32).reshape(1, 1, 3)

    vmin = vertices.reshape(-1, 3).min(axis=0)
    vmax = vertices.reshape(-1, 3).max(axis=0)
    center = 0.5 * (vmin + vmax)
    radius = float(np.linalg.norm(vertices.reshape(-1, 3) - center, axis=-1).max())
    dist = radius * float(args.margin) / math.sin(math.radians(float(args.fov) * 0.5))

    normals0 = compute_vertex_normals(vertices[0], faces)
    mesh_props = mi.Properties()
    mesh_props["bsdf"] = mi.load_dict({"type": "twosided", "bsdf": {"type": "diffuse"}})
    mi_mesh = mi.Mesh(mesh_props)
    mi_mesh.from_fields(faces=mi.TensorXu32(faces), positions=mi.TensorXf32(vertices[0]), normals=mi.TensorXf32(normals0))

    scene_dict = {
        "type": "scene",
        "integrator": {"type": "aov", "aovs": "nn:sh_normal"},
        "mesh": mi_mesh,
    }
    if args.floor:
        y_floor = float(vertices[:, :, 1].min()) - 0.015
        max_xz = float(np.linalg.norm(vertices[:, :, [0, 2]] - center[[0, 2]], axis=-1).max())
        disc_r = 1.15 * max_xz
        f_verts, f_faces = build_floor_disc(float(center[0]), y_floor, float(center[2]), disc_r)
        f_norms = compute_vertex_normals(f_verts, f_faces)
        floor_props = mi.Properties()
        floor_props["bsdf"] = mi.load_dict({"type": "twosided", "bsdf": {"type": "diffuse"}})
        floor_mesh = mi.Mesh(floor_props)
        floor_mesh.from_fields(faces=mi.TensorXu32(f_faces), positions=mi.TensorXf32(f_verts), normals=mi.TensorXf32(f_norms))
        scene_dict["floor"] = floor_mesh
        center = center.copy()
        center[1] = float(0.5 * (y_floor - 0.045 + vmax[1]))
        radius = max(radius, float(np.hypot(disc_r, 0.5 * (vmax[1] - (y_floor - 0.045)))) * 0.85)
        dist = radius * float(args.margin) / math.sin(math.radians(float(args.fov) * 0.5))

    scene = mi.load_dict(scene_dict)
    params = mi.traverse(scene)
    az_list = np.linspace(az_start, az_end, num_frames)
    el_list = np.linspace(el_start, el_end, num_frames)
    frames = np.empty((num_frames, h, w, 3), dtype=np.uint8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    with dr.suspend_grad():
        for i in range(num_frames):
            if i > 0:
                params["mesh.positions"] = mi.TensorXf32(vertices[i])
                params["mesh.normals"] = mi.TensorXf32(compute_vertex_normals(vertices[i], faces))
                params.update()
            az = math.radians(float(az_list[i]))
            el = math.radians(float(el_list[i]))
            view = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)], dtype=np.float32)
            eye = center + dist * view
            right = np.cross(world_up, view)
            right /= max(float(np.linalg.norm(right)), 1e-8)
            to_key = view * 0.72 + world_up * 0.55 - right * 0.42
            to_key /= max(float(np.linalg.norm(to_key)), 1e-8)
            to_rim = -view * 0.45 + world_up * 0.45 + right * 0.75
            to_rim /= max(float(np.linalg.norm(to_rim)), 1e-8)

            sensor = _make_sensor(mi, eye, center, w, h, args.fov, args.spp)
            img = np.asarray(mi.render(scene, sensor=sensor, spp=args.spp), dtype=np.float32)
            n_raw = img[..., 4:7]
            n_norm = np.linalg.norm(n_raw, axis=-1, keepdims=True)
            alpha = np.clip(n_norm, 0.0, 1.0)
            n_world = n_raw / np.maximum(n_norm, 1e-6)
            ndv = (n_world * view.reshape(1, 1, 3)).sum(axis=-1, keepdims=True)
            n_world = np.where(ndv < 0.0, -n_world, n_world)
            ndv = np.abs(ndv)
            half_lambert = 0.5 + 0.5 * (n_world * to_key.reshape(1, 1, 3)).sum(axis=-1, keepdims=True)
            rim = np.clip(1.0 - ndv, 0.0, 1.0) ** 2.2 * np.clip(
                0.5 + 0.5 * (n_world * to_rim.reshape(1, 1, 3)).sum(axis=-1, keepdims=True), 0.0, 1.0
            )
            shade = np.clip(0.32 + 0.62 * half_lambert + 0.16 * rim, 0.0, 1.0)
            rgb = np.clip(clay * shade * 1.15, 0.0, 1.0)
            frames[i] = (np.clip(rgb * alpha + bg * (1.0 - alpha), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(out_path), frames, fps=fps, crf=12)
    if args.sheet:
        idxs = np.linspace(0, num_frames - 1, min(8, num_frames)).round().astype(int)
        labels = [f"f{int(i):03d} az={az_list[int(i)]:+.0f}° el={el_list[int(i)]:+.0f}°" for i in idxs]
        _save_sheet(frames, Path(args.sheet), labels=labels)
    print(f"Wrote {out_path} ({num_frames}f {w}x{h} @ {fps:g}fps)", flush=True)
    step("done")
    return 0


def _make_opencv_sensor(mi, R_w2c: np.ndarray, t_w2c: np.ndarray, fov_x_deg: float, width: int, height: int, spp: int):
    M = opencv_to_mitsuba_c2w_matrix(R_w2c, t_w2c)
    return mi.load_dict(
        {
            "type": "perspective",
            "fov": float(fov_x_deg),
            "fov_axis": "x",
            "to_world": mi.ScalarTransform4f(M.tolist()),
            "film": {
                "type": "hdrfilm",
                "width": int(width),
                "height": int(height),
                "pixel_format": "rgba",
                "rfilter": {"type": "box"},
            },
            "sampler": {"type": "independent", "sample_count": int(spp)},
        }
    )


def _verify_opencv_camera_lock(
    mi,
    R_w2c: np.ndarray,
    t_w2c: np.ndarray,
    intr: np.ndarray,
    fov_x_deg: float,
    width: int,
    height: int,
    probe_xyz: np.ndarray,
) -> float:
    fx, fy, cx, cy = [float(x) for x in intr]
    pt = np.asarray(probe_xyz, dtype=np.float64)
    p_cam = np.asarray(R_w2c, dtype=np.float64) @ pt + np.asarray(t_w2c, dtype=np.float64)
    u_cv = fx * p_cam[0] / p_cam[2] + cx
    v_cv = fy * p_cam[1] / p_cam[2] + cy
    probe_scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "aov", "aovs": "pp:position"},
            "probe": {"type": "sphere", "center": pt.tolist(), "radius": 0.04, "bsdf": {"type": "diffuse"}},
        }
    )
    sensor = _make_opencv_sensor(mi, R_w2c, t_w2c, fov_x_deg, width, height, spp=1)
    img = np.asarray(mi.render(probe_scene, sensor=sensor, spp=1), dtype=np.float32)
    hit = np.linalg.norm(img[..., 4:7], axis=-1) > 1e-3
    if not bool(hit.any()):
        raise RuntimeError("Shared-camera verification sphere fell outside sensor view")
    ys, xs = np.nonzero(hit)
    err = math.hypot((float(xs.mean()) + 0.5) - u_cv, (float(ys.mean()) + 0.5) - v_cv)
    if err >= 1.5:
        raise RuntimeError(f"OpenCV/Mitsuba shared-camera mismatch: {err:.2f} px >= 1.5 px")
    return float(err)


def _cmd_composite(args: argparse.Namespace) -> int:
    try:
        import drjit as dr
        import mediapy as media
        import mitsuba as mi
    except ImportError as exc:
        raise RuntimeError(f"ActionMeshV2 Z-compositing requires H3_ACTIONMESH_PYTHON: {exc}") from exc

    t0 = time.perf_counter()
    step("compositing 4d mesh into room surfels")
    mi.set_variant(args.mi_variant)

    gb = np.load(args.gbuffer)
    room_clay = gb["room_clay"]
    room_z = gb["room_z"].astype(np.float32)
    R_all = gb["R_w2c"]
    t_all = gb["t_w2c"]
    intr_all = gb["intrinsics"]
    fov_x_all = gb["fov_x_deg"]
    light_dir = gb["light_dir_cv"].astype(np.float32)
    light_dir /= max(float(np.linalg.norm(light_dir)), 1e-8)
    anchor = gb["actor_anchor"].astype(np.float32)
    fps = float(gb["fps"]) if "fps" in gb else 24.0

    n_frames, h, w, _ = room_clay.shape
    probe_pt = anchor + np.array([0.0, -0.5, 0.0], dtype=np.float32)
    err0 = _verify_opencv_camera_lock(mi, R_all[0], t_all[0], intr_all[0], float(fov_x_all[0]), w, h, probe_pt)
    err1 = _verify_opencv_camera_lock(mi, R_all[-1], t_all[-1], intr_all[-1], float(fov_x_all[-1]), w, h, probe_pt)

    fern = np.load(args.verts)
    verts_raw = fern["vertices"].astype(np.float32)
    faces = fern["faces"].astype(np.uint32)
    if int(verts_raw.shape[0]) != n_frames:
        verts_raw = upsample_vertices(verts_raw, n_frames)
    verts_cv = place_actor_vertices_opencv(verts_raw, anchor, scale=float(args.scale))

    normals0 = compute_vertex_normals(verts_cv[0], faces)
    mesh_props = mi.Properties()
    mesh_props["bsdf"] = mi.load_dict({"type": "twosided", "bsdf": {"type": "diffuse"}})
    mi_mesh = mi.Mesh(mesh_props)
    mi_mesh.from_fields(faces=mi.TensorXu32(faces), positions=mi.TensorXf32(verts_cv[0]), normals=mi.TensorXf32(normals0))
    scene = mi.load_dict(
        {
            "type": "scene",
            "integrator": {"type": "aov", "aovs": "nn:sh_normal,pp:position"},
            "mesh": mi_mesh,
        }
    )
    params = mi.traverse(scene)

    comp_frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    mask_frames = np.empty((n_frames, h, w, 3), dtype=np.uint8) if (args.mask_out or args.sheet) else None
    occ_fracs: list[float] = []
    z_bias = float(args.z_bias)

    with dr.suspend_grad():
        for i in range(n_frames):
            if i > 0:
                params["mesh.positions"] = mi.TensorXf32(verts_cv[i])
                params["mesh.normals"] = mi.TensorXf32(compute_vertex_normals(verts_cv[i], faces))
                params.update()

            R = R_all[i]
            t = t_all[i]
            sensor = _make_opencv_sensor(mi, R, t, float(fov_x_all[i]), w, h, spp=int(args.spp))
            img = np.asarray(mi.render(scene, sensor=sensor, spp=int(args.spp)), dtype=np.float32)
            n_raw = img[..., 4:7]
            p_world = img[..., 7:10]
            n_norm = np.linalg.norm(n_raw, axis=-1)
            hit = n_norm > 0.35

            p_cam_z = p_world[..., 0] * R[2, 0] + p_world[..., 1] * R[2, 1] + p_world[..., 2] * R[2, 2] + t[2]
            vis = hit & (p_cam_z > 0.15) & (p_cam_z < (room_z[i] + z_bias))
            occ_fracs.append(float((hit & (~vis)).sum()) / float(max(int(hit.sum()), 1)))

            cam_pos = -(R.T @ t)
            to_cam = cam_pos.reshape(1, 1, 3) - p_world
            to_cam /= np.maximum(np.linalg.norm(to_cam, axis=-1, keepdims=True), 1e-6)
            n_unit = n_raw / np.maximum(n_norm[..., None], 1e-6)
            ndv = (n_unit * to_cam).sum(axis=-1, keepdims=True)
            n_unit = np.where(ndv < 0.0, -n_unit, n_unit)

            ndotl = (n_unit * light_dir.reshape(1, 1, 3)).sum(axis=-1)
            rim = np.clip(1.0 - np.abs(ndv[..., 0]), 0.0, 1.0) ** 2.5 * 0.10
            shade = np.clip(0.30 + 0.60 * (0.5 + 0.5 * ndotl) + rim, 0.0, 1.0)
            actor_rgb = np.repeat(shade[..., None], 3, axis=-1)
            room_f = room_clay[i].astype(np.float32) / 255.0
            a = np.where(vis, np.clip(n_norm, 0.0, 1.0), 0.0)[..., None]
            comp_frames[i] = (np.clip(actor_rgb * a + room_f * (1.0 - a), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            if mask_frames is not None:
                m_u8 = np.where(vis, 255, 0).astype(np.uint8)
                mask_frames[i] = np.repeat(m_u8[..., None], 3, axis=-1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(out_path), comp_frames, fps=fps, crf=12)
    if args.mask_out and mask_frames is not None:
        mpath = Path(args.mask_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        media.write_video(str(mpath), mask_frames, fps=fps, crf=12)
    if args.sheet and mask_frames is not None:
        from PIL import Image, ImageDraw

        idxs = np.linspace(0, n_frames - 1, min(5, n_frames)).round().astype(int)
        tw, th, bar = 360, int(round(360 * h / w)), 24
        rows = [
            ("Room MoGe-2 Clay Surfels (shared cam)", room_clay),
            ("Z-Composite: Room Surfels + 4D Actor Clay", comp_frames),
            ("Free Zero-SAM Visible-Actor 4D Mask (actor_z < room_z)", mask_frames),
        ]
        sheet_im = Image.new("RGB", (tw * len(idxs), (th + bar) * len(rows)), (14, 16, 20))
        draw = ImageDraw.Draw(sheet_im)
        for r, (lbl, arr) in enumerate(rows):
            y0 = r * (th + bar)
            draw.text((8, y0 + 5), lbl, fill=(235, 240, 250))
            for c, idx in enumerate(idxs):
                im = Image.fromarray(arr[int(idx)]).resize((tw, th), Image.Resampling.LANCZOS)
                sheet_im.paste(im, (c * tw, y0 + bar))
                tag = f"f{int(idx):03d} occ={occ_fracs[int(idx)] * 100:.1f}%" if r == 1 else f"f{int(idx):03d}"
                draw.text((c * tw + 6, y0 + bar + 6), tag, fill=(255, 220, 80))
        sp = Path(args.sheet)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sheet_im.save(sp, quality=92)

    print(
        json.dumps(
            {
                "out": str(out_path),
                "mask_out": str(args.mask_out) if args.mask_out else None,
                "cam_err_f0_px": round(err0, 3),
                "cam_err_last_px": round(err1, 3),
                "actor_occluded_pct_mean": round(float(np.mean(occ_fracs)) * 100.0, 2),
                "actor_occluded_pct_max": round(max(occ_fracs) * 100.0, 2),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    step("done")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    pl = sub.add_parser("lift")
    pl.add_argument("--input", required=True)
    pl.add_argument("--output", required=True)
    pl.add_argument("--asset", default=None)
    pl.add_argument("--mask-video", default=None)
    pl.add_argument("--start-frame", type=int, default=0)
    pl.add_argument("--stride", type=int, default=2)
    pl.add_argument("--max-frames", type=int, default=None)
    pl.add_argument("--target-frames", type=int, default=None)
    pl.add_argument("--fps", type=float, default=24.0)
    pl.add_argument("--seed", type=int, default=42)
    pl.add_argument("--padding", type=float, default=0.1)
    pl.add_argument("--face-decimation", type=int, default=100_000)
    pl.add_argument("--no-gpu-gate", action="store_true")

    pr = sub.add_parser("render")
    pr.add_argument("--verts", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--size", default="1024x768")
    pr.add_argument("--preset", choices=tuple(CAMERA_PRESETS), default=None)
    pr.add_argument("--az-start", type=float, default=None)
    pr.add_argument("--az-end", type=float, default=None)
    pr.add_argument("--el-start", type=float, default=None)
    pr.add_argument("--el-end", type=float, default=None)
    pr.add_argument("--fov", type=float, default=40.0)
    pr.add_argument("--margin", type=float, default=1.05)
    pr.add_argument("--bg", default="0,0,0")
    pr.add_argument("--clay", default="0.62,0.62,0.62")
    pr.add_argument("--spp", type=int, default=4)
    pr.add_argument("--fps", type=float, default=None)
    pr.add_argument("--sheet", default=None)
    pr.add_argument("--mi-variant", default="llvm_ad_rgb")
    pr.add_argument("--floor", action=argparse.BooleanOptionalAction, default=True)

    pc = sub.add_parser("composite")
    pc.add_argument("--gbuffer", required=True)
    pc.add_argument("--verts", required=True)
    pc.add_argument("--out", required=True)
    pc.add_argument("--mask-out", default=None)
    pc.add_argument("--sheet", default=None)
    pc.add_argument("--scale", type=float, default=0.78)
    pc.add_argument("--spp", type=int, default=4)
    pc.add_argument("--z-bias", type=float, default=0.015)
    pc.add_argument("--mi-variant", default="llvm_ad_rgb")

    args = ap.parse_args()
    if args.command == "lift":
        return _cmd_lift(args)
    if args.command == "composite":
        return _cmd_composite(args)
    return _cmd_render(args)


if __name__ == "__main__":
    raise SystemExit(main())
