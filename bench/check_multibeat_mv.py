#!/usr/bin/env python3
"""Offline checks for bench/run_multibeat_mv.py (fl2va + ref2va beat-cut chaining)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import run_multibeat_mv as mv


def _write_dummy_prompts(d: Path) -> tuple[Path, Path, Path]:
    hero = d / "hero.txt"
    base = d / "base.txt"
    reg = d / "region.txt"
    hero.write_text("A wide cinematic still.", encoding="utf-8")
    base.write_text("Base world prompt.", encoding="utf-8")
    reg.write_text("Region world prompt.", encoding="utf-8")
    return hero, base, reg


def main() -> int:
    print("multi-beat music video runner checks")
    with tempfile.TemporaryDirectory(prefix="h3_mv_check_") as td:
        tmp = Path(td)
        hero, base, reg = _write_dummy_prompts(tmp)
        audio = tmp / "dummy.wav"
        audio.write_bytes(b"RIFF")

        # 1. Valid fl2va storyboard dry-run
        fl_plan = mv.validate_storyboard({
            "title": "Check FL2VA",
            "mode": "fl2va",
            "audio": str(audio),
            "beat_frames": 192,
            "hero_still": {"prompt_file": str(hero), "seed": 42},
            "beats": [
                {"name": "b1", "cut_frame": 85, "base_prompt_file": str(base), "region_prompt_file": str(reg)},
                {"name": "b2", "cut_frame": "auto", "base_prompt_file": str(base), "region_prompt_file": str(reg)},
            ],
        })
        res_fl = mv.run_storyboard(fl_plan, base_url="http://127.0.0.1:8188", dry_run=True, dry_run_dir=tmp / "fl")
        assert len(res_fl["graphs"]) == 3, f"expected hero + 2 beats, got {res_fl}"
        g1 = json.loads((tmp / "fl/b1.json").read_text(encoding="utf-8"))
        assert g1["5"]["inputs"]["first_frame"] == ["15", 0]
        assert g1["198"]["inputs"]["cut_frame"] == 85
        assert g1["198"]["inputs"]["beat_timing"] == "manual_frame"
        assert g1["149"]["inputs"]["isolation"] == "all_0_49"
        assert g1["49"]["inputs"]["start_seconds"] == 0.0
        g2 = json.loads((tmp / "fl/b2.json").read_text(encoding="utf-8"))
        assert g2["198"]["inputs"]["beat_timing"] == "auto_from_audio"
        assert g2["49"]["inputs"]["start_seconds"] == 8.0
        print("  ok    fl2va dry-run wiring (first_frame carry, manual/auto cuts, 8.0s step)")

        # 2. Valid ref2va face-locked storyboard dry-run (+ release_refs_end)
        r2_plan = mv.validate_storyboard({
            "title": "Check Ref2VA",
            "mode": "ref2va",
            "audio": str(audio),
            "beat_frames": 192,
            "hero_still": {"prompt_file": str(hero)},
            "cast_ref": "from_hero_still_crop",
            "release_refs_end": 0.33,
            "beats": [
                {"name": "rb1", "cut_frame": 51, "base_prompt_file": str(base), "region_prompt_file": str(reg)},
            ],
        })
        res_r2 = mv.run_storyboard(r2_plan, base_url="http://127.0.0.1:8188", dry_run=True, dry_run_dir=tmp / "r2")
        assert len(res_r2["graphs"]) == 2
        gr = json.loads((tmp / "r2/rb1.json").read_text(encoding="utf-8"))
        assert gr["1"]["inputs"]["unet_name"] == "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        assert gr["5"]["class_type"] == "MiniMaxH3PromptOnReferences"
        assert gr["148"]["class_type"] == "MiniMaxH3PromptOnReferences"
        assert gr["70"]["class_type"] == "MiniMaxH3GuideLatent"
        assert gr["70"]["inputs"]["frame_idx"] == 0 and gr["70"]["inputs"]["single_frame"] is False
        assert gr["67"]["class_type"] == "MiniMaxH3ReleaseReferences"
        assert gr["67"]["inputs"]["end_percent"] == 0.33
        assert gr["149"]["inputs"]["model"] == ["67", 0]
        assert gr["198"]["inputs"]["cut_frame"] == 51
        print("  ok    ref2va dry-run wiring (<Picture 1>, GuideLatent f0 carry, ReleaseReferences 0.33)")

        # 2b. Ref2VA multi-beat with beat-reactive 3D camera chaining + smash-cut AND continuous non-cut beat
        def _assert_acyclic(graph: dict) -> None:
            adj = {nid: [] for nid in graph}
            indeg = {nid: 0 for nid in graph}
            for nid, node in graph.items():
                for val in (node.get("inputs") or {}).values():
                    if isinstance(val, list) and len(val) == 2 and str(val[0]) in graph:
                        adj[str(val[0])].append(nid)
                        indeg[nid] += 1
            q = [nid for nid, deg in indeg.items() if deg == 0]
            vis = 0
            while q:
                cur = q.pop()
                vis += 1
                for nxt in adj[cur]:
                    indeg[nxt] -= 1
                    if indeg[nxt] == 0:
                        q.append(nxt)
            assert vis == len(graph), "graph contains a cycle"

        cam_plan = mv.validate_storyboard({
            "title": "Check Ref2VA 3D Beat Camera Chain",
            "mode": "ref2va",
            "audio": str(audio),
            "beat_frames": 192,
            "hero_still": {"prompt_file": str(hero)},
            "cast_ref": "from_hero_still_crop",
            "camera": {"beat_speed_gain": 0.9, "video_end_percent": 0.33},
            "beats": [
                {
                    "name": "cam_b1_cut",
                    "cut_frame": 85,
                    "base_prompt_file": str(base),
                    "region_prompt_file": str(reg),
                    "camera": {"preset": "orbit_right", "strength": 1.15},
                },
                {
                    "name": "cam_b2_cont",
                    "cut_frame": "none",
                    "base_prompt_file": str(base),
                    "camera": {
                        "preset": "custom_keyframes",
                        "keyframes": "0: yaw=0, dolly=0\n-1: yaw=14, dolly=0.30, rise=0.05",
                    },
                },
            ],
        })
        res_cam = mv.run_storyboard(cam_plan, base_url="http://127.0.0.1:8188", dry_run=True, dry_run_dir=tmp / "cam")
        assert len(res_cam["graphs"]) == 3

        gc1 = json.loads((tmp / "cam/cam_b1_cut.json").read_text(encoding="utf-8"))
        _assert_acyclic(gc1)
        assert gc1["51"]["class_type"] == "MiniMaxH3AppendCameraTrajectory"
        assert gc1["51"]["inputs"]["image"] == ["185", 0], "camera trajectory must splat beat f0 carry frame (node 185)"
        assert gc1["51"]["inputs"]["references"] == ["50", 0]
        assert gc1["51"]["inputs"]["audio"] == ["48", 0], "Beat 1 (start=0s) wires LoadAudio directly"
        assert gc1["51"]["inputs"]["beat_speed_gain"] == 0.9
        assert gc1["132"]["inputs"]["references"] == ["51", 0]
        assert gc1["67"]["class_type"] == "MiniMaxH3ReleaseReferences"
        assert gc1["67"]["inputs"]["video_end_percent"] == 0.33
        assert gc1["67"]["inputs"]["guide_end_percent"] == 1.0
        assert gc1["149"]["inputs"]["model"] == ["67", 0]
        assert gc1["198"]["inputs"]["cut_frame"] == 85

        gc2 = json.loads((tmp / "cam/cam_b2_cont.json").read_text(encoding="utf-8"))
        _assert_acyclic(gc2)
        assert gc2["51"]["class_type"] == "MiniMaxH3AppendCameraTrajectory"
        assert gc2["51"]["inputs"]["image"] == ["185", 0], "Beat 2 splats Beat 1's f_last carry frame"
        assert gc2["51"]["inputs"]["preset"] == "custom_keyframes"
        assert gc2["212"]["class_type"] == "TrimAudioDuration"
        assert gc2["212"]["inputs"]["start_index"] == 8.0
        assert gc2["212"]["inputs"]["duration"] == 8.0
        assert gc2["51"]["inputs"]["audio"] == ["212", 0], "Beat 2 wires cycle-free TrimAudioDuration"
        assert "149" not in gc2 and "198" not in gc2 and "148" not in gc2, "cut_frame='none' strips beat-cut router"
        assert gc2["9"]["inputs"]["model"] == ["67", 0], "BasicGuider receives ReleaseReferences directly"
        print("  ok    ref2va 3D beat-reactive camera + smash-cut & continuous non-cut chaining")

        # 3. Refusal guards: off-grid beat_frames, off-17*m cut_frame, and invalid camera configs
        for bad_name, bad_patch in [
            ("off-grid beat_frames", {"beat_frames": 124}),
            ("off-17*m cut_frame", {"beats": [{"name": "x", "cut_frame": 80, "base_prompt_file": str(base), "region_prompt_file": str(reg)}]}),
            ("missing cast_ref in ref2va", {"mode": "ref2va"}),
            ("camera on fl2va", {"camera": {"preset": "orbit_right"}}),
            ("invalid camera preset", {"mode": "ref2va", "cast_ref": "from_hero_still_crop", "camera": {"preset": "barrel_roll"}}),
        ]:
            payload = {
                "mode": "fl2va",
                "audio": str(audio),
                "beat_frames": 192,
                "hero_still": {"prompt_file": str(hero)},
                "beats": [{"name": "b1", "cut_frame": 85, "base_prompt_file": str(base), "region_prompt_file": str(reg)}],
            }
            payload.update(bad_patch)
            try:
                mv.validate_storyboard(payload)
            except ValueError:
                print(f"  ok    refused {bad_name}")
            else:
                raise AssertionError(f"expected ValueError for {bad_name}")

    print("\nall ok -- multi-beat MV runner checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
