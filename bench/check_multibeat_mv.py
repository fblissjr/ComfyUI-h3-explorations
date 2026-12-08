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

        # 3. Refusal guards: off-grid beat_frames and off-17*m cut_frame
        for bad_name, bad_patch in [
            ("off-grid beat_frames", {"beat_frames": 124}),
            ("off-17*m cut_frame", {"beats": [{"name": "x", "cut_frame": 80, "base_prompt_file": str(base), "region_prompt_file": str(reg)}]}),
            ("missing cast_ref in ref2va", {"mode": "ref2va"}),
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
