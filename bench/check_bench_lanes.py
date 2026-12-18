#!/usr/bin/env python3
"""Offline checks for `bench/_lib/bench_lanes.py`, `bench/README.md` lanes, and `bench/run_checks.py --lane`.

Guards the domain classification shared between `bench/build_index.py` and
`bench/run_checks.py` so Sol/quantization checks (`grade_channel_balance.py`,
`check_lse_balance.py`) and solo-speech control-vector probes
(`probe_yin_f0_drift.py`) never collide with the `audio` / music-cover lane,
and parked Masked V2V scripts stay isolated in `masked_v2v`.

    <comfy venv python> bench/check_bench_lanes.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH))

from _lib import case, finish  # noqa: E402
from _lib.bench_lanes import (  # noqa: E402
    LANE_BY_SLUG,
    LANE_SLUGS,
    LANES,
    classify_script,
    parse_lanes,
)
import run_checks  # noqa: E402


def lane_definitions_are_unique() -> str:
    slugs = [spec.slug for spec in LANES]
    anchors = [spec.anchor for spec in LANES]
    assert len(slugs) == len(set(slugs)), f"duplicate lane slugs: {slugs}"
    assert len(anchors) == len(set(anchors)), f"duplicate lane anchors: {anchors}"
    assert LANES[-1].slug == "masked_v2v" and LANES[-1].parked, (
        "masked_v2v must be the final, parked lane"
    )
    return f"{len(LANES)} unique lanes, masked_v2v parked last"


def critical_disambiguation_pins() -> str:
    expected = {
        # Historically misread as audio/cover tools — must stay in attention / steering
        "grade_channel_balance.py": "attention",
        "check_channel_balance.py": "attention",
        "check_lse_balance.py": "attention",
        "probe_yin_f0_drift.py": "steering",
        "check_m1_m2_probes.py": "steering",
        # Substring traps (`discovery`, `coverage`, `doc_inventory`)
        "check_graph_discovery.py": "prompting",
        "clip_recipe_coverage.py": "prompting",
        "check_doc_inventory.py": "ops",
        "blind_batch_add_audio.py": "ops",
        # Core audio/cover tools
        "h3_cover.py": "audio",
        "prep_audio.py": "audio",
        "preflight_audio.py": "audio",
        "check_h3_cover.py": "audio",
        "check_dual_channel_cover.py": "audio",
        "check_music_cover_routing.py": "audio",
        "check_audio_rules.py": "audio",
        # Other lanes
        "check_midlayer_steering.py": "steering",
        "check_h3_image.py": "image",
        "check_spatial_director.py": "studio",
        "check_doc_links.py": "ops",
        "masked_job.py": "masked_v2v",
        "check_lane_db.py": "masked_v2v",
    }
    for name, want in expected.items():
        got = classify_script(name)
        assert got == want, f"{name}: expected lane {want!r}, got {got!r}"
    return f"{len(expected)} pinned disambiguation cases match"


def every_tracked_script_classifies() -> str:
    done = subprocess.run(
        ["git", "ls-files", "bench/"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=True,
    )
    scripts = [
        ln
        for ln in done.stdout.splitlines()
        if ln.count("/") == 1 and ln.endswith((".py", ".sh"))
    ]
    assert scripts, "expected tracked top-level bench scripts"
    counts = {slug: 0 for slug in LANE_SLUGS}
    for rel in scripts:
        lane = classify_script(rel)
        assert lane in LANE_BY_SLUG, f"{rel} -> unknown lane {lane!r}"
        counts[lane] += 1
    empty = [slug for slug, n in counts.items() if n == 0]
    assert not empty, f"empty lanes: {empty}"
    return f"{len(scripts)} tracked bench scripts cover all {len(LANES)} lanes"


def parse_lanes_validation() -> str:
    assert parse_lanes(["audio", "steering,ops", "audio"]) == ["audio", "steering", "ops"]
    assert parse_lanes("image, studio") == ["image", "studio"]
    try:
        parse_lanes("audio,not_a_lane")
    except ValueError as exc:
        assert "not_a_lane" in str(exc) and "audio" in str(exc), str(exc)
    else:
        raise AssertionError("parse_lanes did not reject unknown lane")
    return "comma/repeated deduplication passes; unknown lane raises ValueError"


def run_checks_lane_filter_and_list() -> str:
    audio_checks = run_checks.discover(None, ["audio"])
    assert audio_checks, "expected checks in audio lane"
    assert all(classify_script(p.name) == "audio" for p in audio_checks)
    assert any(p.stem == "check_h3_cover" for p in audio_checks)
    assert all(p.stem != "check_lse_balance" for p in audio_checks)
    assert all(p.stem != "check_channel_balance" for p in audio_checks)

    done = subprocess.run(
        [sys.executable, str(BENCH / "run_checks.py"), "--list-lanes"],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=True,
    )
    for slug in LANE_SLUGS:
        assert slug in done.stdout, f"--list-lanes output missing {slug!r}"
    return f"audio lane has {len(audio_checks)} check(s); --list-lanes lists all {len(LANE_SLUGS)} lanes"


def main() -> int:
    case("lane_definitions_are_unique", lane_definitions_are_unique)
    case("critical_disambiguation_pins", critical_disambiguation_pins)
    case("every_tracked_script_classifies", every_tracked_script_classifies)
    case("parse_lanes_validation", parse_lanes_validation)
    case("run_checks_lane_filter_and_list", run_checks_lane_filter_and_list)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
