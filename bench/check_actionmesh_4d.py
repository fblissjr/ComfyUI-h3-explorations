#!/usr/bin/env python3
"""Offline unit check for ActionMeshV2 4D moving-camera helpers and shipped workflow."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH))
sys.path.insert(0, str(REPO))

import h3_audio_rules  # noqa: E402
from _lib import actionmesh_4d as am  # noqa: E402
from _lib import actionmesh_4d_worker as worker  # noqa: E402


def main() -> int:
    # 1. Dual-clock lengths match repo SSOT.
    expected_lengths = tuple(n for n in h3_audio_rules.DUAL_CLOCK_FRAMES if n >= 90)
    assert am.ACTIONMESH_LENGTHS == expected_lengths, (am.ACTIONMESH_LENGTHS, expected_lengths)
    assert 141 in am.ACTIONMESH_LENGTHS

    # 2. All camera presets start at az_start=0.0 for Frame-0 alignment with <Picture 2>.
    assert am.CAMERA_PRESETS, "CAMERA_PRESETS must not be empty"
    for key, preset in am.CAMERA_PRESETS.items():
        assert preset.key == key
        assert preset.az_start == 0.0, f"{key} must start at az=0.0, got {preset.az_start}"
        assert preset.label.strip()
        assert preset.prompt_cue.strip()

    # 3. Command builders stay strictly mesh-only (zero gaussians / TripoSplat / DINOv3).
    lift_cmd = am.build_lift_cmd("/py", input_path="in.mp4", output_dir="out", target_frames=141)
    render_cmd = am.build_render_cmd("/py", verts_path="v.npz", out_mp4="o.mp4", preset="orbit_right_60")
    comp_cmd = am.build_composite_cmd("/py", gbuffer_path="gb.npz", verts_path="v.npz", out_mp4="c.mp4", mask_out="m.mp4")
    joined = " ".join(lift_cmd + render_cmd + comp_cmd).lower()
    for banned in ("gaussians", "triposplat", "dinov3"):
        assert banned not in joined, f"banned token {banned!r} in worker cmd: {joined}"

    # 3b. Shared-camera OpenCV -> Mitsuba matrix stays strictly proper (det=+1, orthonormal) & actor placement grounds feet.
    R_id = np.eye(3, dtype=np.float32)
    t_cam = np.array([0.2, -0.3, 1.5], dtype=np.float32)
    M_mi = worker.opencv_to_mitsuba_c2w_matrix(R_id, t_cam)
    assert M_mi.shape == (4, 4)
    assert abs(float(np.linalg.det(M_mi[:3, :3])) - 1.0) < 1e-6, "Mitsuba c2w rotation must be proper (det=+1)"
    assert np.allclose(M_mi[:3, :3] @ M_mi[:3, :3].T, np.eye(3), atol=1e-6)
    assert np.allclose(M_mi[:3, 3], -t_cam, atol=1e-6)

    dummy_v = np.array([[[0.0, -1.0, 0.0], [1.0, 1.0, 0.5]]], dtype=np.float32)
    placed = worker.place_actor_vertices_opencv(dummy_v, (-0.04, 1.08, 4.18), scale=0.8)
    assert placed.shape == dummy_v.shape and np.isfinite(placed).all()
    # Feet (min y in Y-up -> max y in OpenCV +Y down) sit at anchor_y = 1.08
    assert abs(float(placed[0, :, 1].max()) - 1.08) < 1e-5, placed[0, :, 1]
    assert float(placed[0, 1, 1]) < float(placed[0, 0, 1]), "head must sit above feet (-Y in OpenCV)"

    # 4. Vertex upsampling preserves endpoints and target shape.
    raw = np.stack([np.zeros((4, 3)), np.ones((4, 3)) * 2.0, np.ones((4, 3)) * 4.0], axis=0).astype(np.float32)
    up = worker.upsample_vertices(raw, 9)
    assert up.shape == (9, 4, 3) and up.dtype == np.float32
    assert np.allclose(up[0], raw[0], atol=1e-5)
    assert np.allclose(up[-1], raw[-1], atol=1e-5)

    # 5. Floor stage disc geometry is finite and in-bounds.
    verts, faces = worker.build_floor_disc(0.25, -0.5, 0.1, 1.4, segs=32, rings=6)
    assert np.isfinite(verts).all()
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert int(faces.min()) >= 0 and int(faces.max()) < len(verts)

    # 6. Shipped workflow graph structural contracts (Base + Pika).
    for fname, is_pika in (
        ("h3_ref_video_4d_orbit_api.json", False),
        ("h3_ref_video_4d_orbit_pika_api.json", True),
    ):
        wf_path = REPO / "workflows" / fname
        assert wf_path.is_file(), f"missing workflow: {wf_path}"
        g = json.loads(wf_path.read_text(encoding="utf-8"))
        by_type: dict[str, list[dict]] = {}
        for node in g.values():
            if isinstance(node, dict) and "class_type" in node:
                by_type.setdefault(node["class_type"], []).append(node)
        assert len(by_type.get("MiniMaxH3AppendRefImage", [])) == 2, fname
        assert len(by_type.get("MiniMaxH3AppendRefVideo", [])) == 1, fname
        assert len(by_type.get("MiniMaxH3Sol", [])) == 1, fname
        assert len(by_type.get("MiniMaxH3DecodeAudio", [])) == 1, fname
        rel = by_type.get("MiniMaxH3ReleaseReferences", [])
        assert len(rel) == 1 and float(rel[0]["inputs"]["video_end_percent"]) == 0.33, fname
        res = by_type["MiniMaxH3Resolution"][0]["inputs"]
        assert res["length"] == 141, fname
        assert "1024x768" in res.get("shape.standard_resolution", ""), fname
        prune_ids = [
            nid for nid, node in g.items()
            if isinstance(node, dict) and node.get("class_type") == "MiniMaxH3PruneReferences"
        ]
        assert len(prune_ids) == 1, fname
        assert rel[0]["inputs"]["model"] == [prune_ids[0], 0], (fname, rel[0]["inputs"], prune_ids)
        if is_pika:
            assert len(by_type.get("MiniMaxH3LoRABranch", [])) == 1, fname
            assert len(by_type.get("ManualSigmas", [])) == 1, fname
            assert by_type["KSamplerSelect"][0]["inputs"]["sampler_name"] == "lcm", fname
            assert len(by_type.get("MiniMaxH3EncodeReferences", [])) == 1, fname
            assert len(by_type.get("MiniMaxH3PromptOnReferences", [])) == 1, fname
            enc_in = by_type["MiniMaxH3EncodeReferences"][0]["inputs"]
            assert enc_in.get("codec_pruning") == "default", fname
            assert enc_in.get("codec_pruning.vlm_drop") is True, fname
            assert enc_in.get("codec_pruning.prune_backend") == "pytorch", fname
        else:
            ref_in = by_type["MiniMaxH3ReferenceConditioning"][0]["inputs"]
            assert ref_in.get("codec_pruning") == "default", fname
            assert ref_in.get("codec_pruning.vlm_drop") is True, fname
            assert ref_in.get("codec_pruning.prune_backend") == "pytorch", fname

    print("check_actionmesh_4d: ok (7/7 checks passed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
