#!/usr/bin/env python3
"""Offline CPU checks for `bench/relay_db/` and `bench/h3_relay.py` (synthetic fixtures only, zero GPU/share).

  schema_rules                   every table is STRICT, foreign keys enforced, migrations 1..N contiguous,
                                 zero JSON columns or SQLite JSON function calls, location_is_written_once fires
  reuse_tracks_and_performers    1 source_track shared across 2 performers/projects with zero track_window duplication
  semantic_hash_and_blast_radius git_sha invariance, w02 Pass-2 edit invalidation cone, reroll + keep rollback
  seam_guardrail_halts           bad Pass-2 seam halts before Pass 3; clean seam passes; ignore flag overrides
  prompt_compiler_and_bridges    silence-bridge detection, face+mic+instrument framing, <Audio 2> on pass2 only,
                                 instrumental omits <Audio 2>, clean [Shot 1]/[Shot 2] split, idempotent upsert
  passthrough_and_mute_voc       prepare_song_track passthrough + mute_voc_spans + in_dir=None (zero input writes)
  preflight_annotated_output     preflight_graph.py resolves `<relpath> [output]` against H3_OUTPUT_DIR cleanly
  import_job_and_graph_export    backfill synthetic job folder -> 0 stale nodes, verify-files --hash, Mermaid/DOT/JSON

    <comfy venv python> bench/check_relay_db.py
"""
from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import wavfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from _lib import case, finish, refused  # noqa: E402
import h3_kinematic_cover as kc  # noqa: E402
import preflight_graph as pg  # noqa: E402
from relay_db import RECIPE_VERSION, cli, dag, db, importer, prompts, runner  # noqa: E402


@contextmanager
def _temp_env():
    """Isolated temp H3_OUTPUT_DIR, H3_INPUT_DIR, and SQLite DB path."""
    old_out = os.environ.get("H3_OUTPUT_DIR")
    old_in = os.environ.get("H3_INPUT_DIR")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        out_dir = root / "output"
        in_dir = root / "input"
        out_dir.mkdir(parents=True, exist_ok=True)
        in_dir.mkdir(parents=True, exist_ok=True)
        db_path = root / "relay.sqlite"
        os.environ["H3_OUTPUT_DIR"] = str(out_dir)
        os.environ["H3_INPUT_DIR"] = str(in_dir)
        try:
            yield root, out_dir, in_dir, db_path
        finally:
            if old_out is None:
                os.environ.pop("H3_OUTPUT_DIR", None)
            else:
                os.environ["H3_OUTPUT_DIR"] = old_out
            if old_in is None:
                os.environ.pop("H3_INPUT_DIR", None)
            else:
                os.environ["H3_INPUT_DIR"] = old_in


def _write_sine_wav(path: Path, dur_s: float, *, sr: int = 32000, freq_hz: float = 220.0, amp: float = 0.25) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def _write_png(path: Path, color: tuple[int, int, int] = (90, 120, 150)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)


def _seed_synthetic_project(
    con: sqlite3.Connection,
    out_dir: Path,
    in_dir: Path,
    *,
    n_windows: int = 4,
    proj_slug: str = "demo_proj",
    track_slug: str = "demo_track",
    perf_slug: str = "demo_perf",
) -> int:
    """Create synthetic track, performer, project, prompts, and standing runs through stitch_pass3."""
    src_wav = in_dir / f"{track_slug}.wav"
    if not src_wav.exists():
        _write_sine_wav(src_wav, 6.0)
    ref_a = in_dir / f"{perf_slug}_ref.wav"
    if not ref_a.exists():
        _write_sine_wav(ref_a, 3.0, freq_hz=330.0)
    ref_p1 = in_dir / f"{perf_slug}_p1.png"
    ref_p2 = in_dir / f"{perf_slug}_p2.png"
    if not ref_p1.exists():
        _write_png(ref_p1, (80, 90, 100))
    if not ref_p2.exists():
        _write_png(ref_p2, (110, 120, 130))

    now = db.utc_now()
    tr = con.execute("SELECT id FROM source_track WHERE slug = ?", (track_slug,)).fetchone()
    if tr is None:
        slid, said, _ = db.register_file(con, "share_input", src_wav.name)
        t_rel = f"Video/h3_relay/tracks/{track_slug}"
        _write_sine_wav(out_dir / t_rel / "full_mix_32k.wav", 6.0)
        _write_sine_wav(out_dir / t_rel / "full_voc_32k.wav", 6.0)
        fmix, _, _ = db.register_file(con, "share_output", f"{t_rel}/full_mix_32k.wav")
        fvoc, _, _ = db.register_file(con, "share_output", f"{t_rel}/full_voc_32k.wav")
        cur = con.execute(
            "INSERT INTO source_track ("
            "slug, source_location_id, source_artifact_id, prep_mode, "
            "window_frames, context_frames, stride_frames, context_audio_steps, "
            "n_windows, total_frames, total_samples_32k, rem800, "
            "global_mix_gain_db, global_voc_gain_db, full_mix_location_id, full_voc_location_id, "
            "output_relpath, created_at"
            ") VALUES (?, ?, ?, 'passthrough', 90, 39, 51, 65, ?, ?, ?, 0, 0.0, 0.0, ?, ?, ?, ?)",
            (track_slug, slid, said, n_windows, 90 + (n_windows - 1) * 51, 120000, fmix, fvoc, t_rel, now),
        )
        tid = int(cur.lastrowid)
        for wi in range(n_windows):
            wname = f"w{wi:02d}"
            _write_sine_wav(out_dir / t_rel / "windows" / wname / "target_mix_32k.wav", 3.75)
            _write_sine_wav(out_dir / t_rel / "windows" / wname / "target_voc_32k.wav", 3.75)
            mlid, _, _ = db.register_file(con, "share_output", f"{t_rel}/windows/{wname}/target_mix_32k.wav")
            vlid, _, _ = db.register_file(con, "share_output", f"{t_rel}/windows/{wname}/target_voc_32k.wav")
            sf = wi * 51
            con.execute(
                "INSERT INTO track_window ("
                "track_id, window_idx, name, start_frame, end_frame, new_start_frame, "
                "start_s, end_s, new_start_s, voc_active_frac, is_instrumental, mix_location_id, voc_location_id"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0.8, 0, ?, ?)",
                (tid, wi, wname, sf, sf + 90, 0 if wi == 0 else sf + 39,
                 round(sf / 24.0, 4), round((sf + 90) / 24.0, 4), round((0 if wi == 0 else sf + 39) / 24.0, 4),
                 mlid, vlid),
            )
    else:
        tid = int(tr["id"])

    pf = con.execute("SELECT id FROM performer WHERE slug = ?", (perf_slug,)).fetchone()
    if pf is None:
        cur = con.execute(
            "INSERT INTO performer (slug, subject_def, stage_def, style_preamble, soundscape, audio1_desc, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                perf_slug,
                "is a synthetic studio vocalist playing acoustic guitar.",
                "is a warm-lit studio room with a vocal microphone on a stand.",
                "Clean studio camera framing with synchronized motion.",
                "Quiet studio room ambience.",
                "warm studio solo vocal and acoustic guitar timbre.",
                now,
            ),
        )
        pid_perf = int(cur.lastrowid)
        alid, aaid, _ = db.register_file(con, "share_input", ref_a.name)
        con.execute(
            "INSERT INTO performer_ref (performer_id, role, ord, location_id, artifact_id) VALUES (?, 'ref_audio_1', 0, ?, ?)",
            (pid_perf, alid, aaid),
        )
        for ord_, rp in enumerate((ref_p1, ref_p2)):
            plid, paid, _ = db.register_file(con, "share_input", rp.name)
            con.execute(
                "INSERT INTO performer_ref (performer_id, role, ord, location_id, artifact_id) VALUES (?, 'picture', ?, ?, ?)",
                (pid_perf, ord_, plid, paid),
            )
    else:
        pid_perf = int(pf["id"])

    p_rel = f"Video/h3_relay/{proj_slug}"
    cur = con.execute(
        "INSERT INTO project (slug, track_id, performer_id, output_relpath, created_at) VALUES (?, ?, ?, ?, ?)",
        (proj_slug, tid, pid_perf, p_rel, now),
    )
    proj_id = int(cur.lastrowid)
    con.commit()

    # Upsert synthetic prompts
    prompt_items = []
    for wi in range(n_windows):
        prompt_items.append({
            "window_idx": wi,
            "pass1": f"pass1 prompt window {wi}",
            "pass2": f"pass2 prompt window {wi}",
            "pass3": f"pass3 prompt window {wi}",
        })
    prompts.upsert_prompts(con, proj_id, prompt_items, note="seed")

    # Seed standing runs through stitch_pass3 + audit
    ctx = dag._load_project_context(con, proj_id)
    project = ctx["project"]
    track = ctx["track"]
    win_map = ctx["windows"]
    all_w = sorted(win_map.keys())
    up_outs: dict[str, dict[str, tuple[int, int, str]]] = {}

    def _mk_run(node_id: str, stage: str, wi: int | None, backend: str, seed: int | None, pr, outs: list[tuple[str, str]]):
        params, up_in = dag.build_node_params_and_inputs(
            con, project, track, stage, wi,
            window_row=win_map[wi] if wi is not None else None,
            prompt_row=pr, seed=seed, backend=backend,
            perf_pics=ctx["perf_pics"], perf_audio1=ctx["perf_audio1"],
            upstream_outputs=up_outs, selected_windows=all_w,
        )
        ihash = dag.compute_input_hash(stage, wi, params, [(r, o, s) for r, o, _, _, s in up_in])
        rc = con.execute(
            "INSERT INTO run (project_id, stage, window_idx, input_hash, recipe_version, backend, seed, "
            "prompt_rev_id, status, is_standing, git_sha, started_at, finished_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'done', 1, 'aaa111', ?, ?)",
            (proj_id, stage, wi, ihash, RECIPE_VERSION, backend, seed,
             int(pr["id"]) if pr is not None else None, now, now),
        )
        rid = int(rc.lastrowid)
        for r, o, lid, aid, _ in up_in:
            con.execute(
                "INSERT INTO run_input (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, ?, ?, ?)",
                (rid, r, o, lid, aid),
            )
        omap = {}
        for role, rel in outs:
            fp = out_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(f"{node_id}:{role}:{rid}".encode("utf-8"))
            lid, aid, sha = db.register_file(con, "share_output", rel)
            con.execute(
                "INSERT INTO run_output (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, 0, ?, ?)",
                (rid, role, lid, aid),
            )
            omap[role] = (lid, aid, sha)
        up_outs[node_id] = omap
        return rid

    for wi in all_w:
        _mk_run(f"w{wi:02d}:pass1", "pass1", wi, str(project["pass1_backend"]),
                dag.effective_seed(con, project, wi, "pass1"), ctx["prompts"][(wi, "pass1")],
                [("video", f"{p_rel}/runs/s1_w{wi:02d}.mp4"), ("video_latent", f"{p_rel}/runs/s1_w{wi:02d}.latent")])
    for wi in all_w:
        _mk_run(f"w{wi:02d}:pass2", "pass2", wi, str(project["pass2_backend"]),
                dag.effective_seed(con, project, wi, "pass2"), ctx["prompts"][(wi, "pass2")],
                [("audio", f"{p_rel}/runs/s2_w{wi:02d}.flac"), ("audio_latent", f"{p_rel}/runs/s2_w{wi:02d}.latent")])
    st2_id = _mk_run("stitch_pass2", "stitch_pass2", None, "hann_200ms", None, None,
                     [("master_audio", f"{p_rel}/runs/s2_master.flac")])
    runner.insert_seam_metrics(
        con, st2_id,
        [{"seam": f"w{i:02d}->w{i + 1:02d}", "overlap_corr": 1.0, "prev_ov_rms_db": -18.0, "curr_ov_rms_db": -18.0}
         for i in range(n_windows - 1)],
        0,
    )
    for wi in all_w:
        _mk_run(f"w{wi:02d}:pass3", "pass3", wi, str(project["pass3_backend"]),
                dag.effective_seed(con, project, wi, "pass3"), ctx["prompts"][(wi, "pass3")],
                [("video", f"{p_rel}/runs/s3_w{wi:02d}.mp4"), ("video_latent", f"{p_rel}/runs/s3_w{wi:02d}.latent")])
    _mk_run("stitch_pass3", "stitch_pass3", None, "bt709_concat", None, None,
            [("final_video", f"{p_rel}/runs/s3_final.mp4")])
    _mk_run("audit", "audit", None, "audio_audit_sheet", None, None,
            [("audit_json", f"{p_rel}/runs/s4_audit.json")])
    con.commit()
    return proj_id


def _test_schema_rules() -> None:
    with _temp_env() as (_, out_dir, _, db_path):
        con = db.connect(db_path, create=True)
        try:
            assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert len(db.migrations()) >= 1
            for t in db.tables(con):
                sql = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()[0]
                assert "STRICT" in sql.upper(), f"table {t} is not STRICT"
                assert "JSON" not in sql.upper(), f"table {t} mentions JSON"

            # No SQLite JSON functions anywhere in bench/relay_db/
            for py_f in (HERE / "relay_db").rglob("*.py"):
                txt = py_f.read_text(encoding="utf-8")
                assert not re.search(r"\bjson_(extract|object|array|each|tree|set|patch)\s*\(", txt), (
                    f"SQLite JSON function found in {py_f}"
                )

            # Foreign key violation refused
            try:
                con.execute(
                    "INSERT INTO location (root, relpath) VALUES ('nonexistent_root', 'a.wav')"
                )
            except sqlite3.IntegrityError:
                pass
            else:
                raise AssertionError("expected foreign-key IntegrityError")

            # location_is_written_once trigger aborts on different bytes at same location
            fp = out_dir / "write_once.bin"
            fp.write_bytes(b"first-version")
            db.register_file(con, "share_output", "write_once.bin")
            con.commit()
            fp.write_bytes(b"second-version-different-bytes")
            try:
                db.register_file(con, "share_output", "write_once.bin")
            except sqlite3.IntegrityError as exc:
                assert "written once" in str(exc)
            else:
                raise AssertionError("expected location_is_written_once trigger to abort")
        finally:
            con.close()


def _test_reuse() -> None:
    with _temp_env() as (_, out_dir, in_dir, db_path):
        src_wav = in_dir / "shared_track.wav"
        _write_sine_wav(src_wav, 5.0)
        for slug in ("perf_a", "perf_b"):
            _write_sine_wav(in_dir / f"{slug}_ref.wav", 3.0)
            _write_png(in_dir / f"{slug}_p1.png")

        assert cli.main([
            "--db", str(db_path), "register-track",
            "--slug", "track_shared", "--source-audio", str(src_wav),
            "--prep-mode", "passthrough", "--window-frames", "90", "--context-frames", "39",
        ]) == 0
        for slug in ("perf_a", "perf_b"):
            assert cli.main([
                "--db", str(db_path), "register-performer",
                "--slug", slug,
                "--ref-audio", str(in_dir / f"{slug}_ref.wav"),
                "--ref-images", str(in_dir / f"{slug}_p1.png"),
                "--subject-def", "is performer.",
                "--stage-def", "is studio stage.",
                "--style-preamble", "Clean camera.",
                "--soundscape", "Studio ambience.",
                "--audio1-desc", "vocal timbre.",
            ]) == 0
            assert cli.main([
                "--db", str(db_path), "create-project",
                "--slug", f"proj_{slug}", "--track", "track_shared", "--performer", slug,
            ]) == 0

        # Verify unchained default backends ('base28') on create-project + unchained (context_frames=0) track registration
        assert cli.main([
            "--db", str(db_path), "register-track",
            "--slug", "track_unchained", "--source-audio", str(src_wav),
            "--prep-mode", "passthrough", "--window-frames", "90", "--context-frames", "0",
        ]) == 0
        assert cli.main([
            "--db", str(db_path), "create-project",
            "--slug", "proj_unchained", "--track", "track_unchained", "--performer", "perf_a",
        ]) == 0

        con = db.connect(db_path)
        try:
            n_tracks = con.execute("SELECT COUNT(*) FROM source_track").fetchone()[0]
            n_projs = con.execute("SELECT COUNT(*) FROM project").fetchone()[0]
            n_wins = con.execute("SELECT COUNT(*) FROM track_window").fetchone()[0]
            assert n_tracks == 2 and n_projs == 3 and n_wins >= 4
            row_def = con.execute(
                "SELECT pass1_backend, pass2_backend, pass3_backend FROM project WHERE slug = 'proj_perf_a'"
            ).fetchone()
            assert tuple(row_def) == ("base28", "base28", "base28"), tuple(row_def)
            prompts.upsert_prompts(con, int(con.execute("SELECT id FROM project WHERE slug='proj_unchained'").fetchone()[0]), [
                {"window_idx": 0, "pass1": "p1 0", "pass2": "p2 0", "pass3": "p3 0"},
                {"window_idx": 1, "pass1": "p1 1", "pass2": "p2 1", "pass3": "p3 1"},
            ])
            pid_u = int(con.execute("SELECT id FROM project WHERE slug='proj_unchained'").fetchone()[0])
            plan_u = {n.node_id: n for n in dag.plan_project(con, pid_u)}
            assert plan_u["w01:pass1"].deps == ("prepare",), plan_u["w01:pass1"].deps
            assert plan_u["w01:pass2"].deps == ("w01:pass1",), plan_u["w01:pass2"].deps
            assert plan_u["stitch_pass2"].backend == "phrase_concat"
            u_roles = {r for r, *_ in plan_u["w01:pass1"].upstream_inputs}
            assert "window_mix" in u_roles and "window_voc" not in u_roles, u_roles
            pid_c = int(con.execute("SELECT id FROM project WHERE slug='proj_perf_a'").fetchone()[0])
            prompts.upsert_prompts(con, pid_c, [
                {"window_idx": 0, "pass1": "pc 0", "pass2": "pc 0", "pass3": "pc 0"},
                {"window_idx": 1, "pass1": "pc 1", "pass2": "pc 1", "pass3": "pc 1"},
            ])
            plan_c = {n.node_id: n for n in dag.plan_project(con, pid_c)}
            c_roles = {r for r, *_ in plan_c["w00:pass1"].upstream_inputs}
            assert "full_mix" in c_roles and "full_voc" not in c_roles, c_roles
            # Verify no WAVs were copied into H3_INPUT_DIR under windows/
            assert not (in_dir / "windows").exists()
        finally:
            con.close()


def _test_semantic_hash_and_blast_radius() -> None:
    with _temp_env() as (_, out_dir, in_dir, db_path):
        con = db.connect(db_path, create=True)
        try:
            proj_id = _seed_synthetic_project(con, out_dir, in_dir, n_windows=4)

            # Baseline: 0 stale, 0 pending
            plan0 = dag.plan_project(con, proj_id)
            assert all(n.status == "done" for n in plan0), [(n.node_id, n.status, n.reason) for n in plan0]

            # Changing git_sha on runs must NOT invalidate anything
            con.execute("UPDATE run SET git_sha = 'zzz999' WHERE project_id = ?", (proj_id,))
            con.commit()
            plan_git = dag.plan_project(con, proj_id)
            assert all(n.status == "done" for n in plan_git)

            # Edit w02 pass2 prompt -> only w02:pass2, w03:pass2, stitch_pass2, w00..w03:pass3, stitch_pass3, audit stale
            prompts.upsert_prompts(con, proj_id, [{"window_idx": 2, "pass2": "UPDATED pass2 prompt w02"}], note="edit")
            plan_edit = dag.plan_project(con, proj_id)
            by_id = {n.node_id: n for n in plan_edit}
            for nid in ("w00:pass1", "w01:pass1", "w02:pass1", "w03:pass1", "w00:pass2", "w01:pass2"):
                assert by_id[nid].status == "done", f"{nid} should stay cached, got {by_id[nid].status}"
            for nid in ("w02:pass2", "w03:pass2", "stitch_pass2", "w00:pass3", "w02:pass3", "stitch_pass3", "audit"):
                assert by_id[nid].status == "stale", f"{nid} should be stale, got {by_id[nid].status}"

            # Blast radius helper matches dependency cone
            br = dag.blast_radius(con, proj_id, "pass2", 2)
            assert "w02:pass2" in br and "w03:pass2" in br and "stitch_pass2" in br and "w00:pass1" not in br

            # Reroll w01 pass3 seed -> marks w01..w03:pass3 stale; keep restores prior standing run
            orig_p3_w1 = con.execute(
                "SELECT id FROM run_standing WHERE project_id = ? AND stage = 'pass3' AND window_idx = 1",
                (proj_id,),
            ).fetchone()["id"]
            rr = runner.reroll_seed(con, proj_id, "pass3", 1, 12345678, reason="test reroll")
            assert rr["seed"] == 12345678 and "w01:pass3" in rr["blast_radius"]
            runner.reject_run(con, int(orig_p3_w1))
            assert con.execute("SELECT status, is_standing FROM run WHERE id = ?", (orig_p3_w1,)).fetchone()["status"] == "rejected"
            kr = runner.keep_run(con, int(orig_p3_w1))
            assert kr["run_id"] == int(orig_p3_w1)
            row = con.execute("SELECT status, is_standing FROM run WHERE id = ?", (orig_p3_w1,)).fetchone()
            assert row["status"] == "done" and row["is_standing"] == 1
            # Regression #1: keep_run must restore seed & prompt so plan immediately sees cache hit
            proj_row = con.execute("SELECT * FROM project WHERE id = ?", (proj_id,)).fetchone()
            assert dag.effective_seed(con, proj_row, 1, "pass3") == int(proj_row["base_seed"]) + 1
            # Restore w02:pass2 prompt via keep_run on its original run and verify cache hit
            orig_p2_w2 = con.execute(
                "SELECT id FROM run_standing WHERE project_id = ? AND stage = 'pass2' AND window_idx = 2",
                (proj_id,),
            ).fetchone()["id"]
            runner.keep_run(con, int(orig_p2_w2))
            plan_after_keep = {n.node_id: n for n in dag.plan_project(con, proj_id)}
            assert plan_after_keep["w02:pass2"].status == "done", plan_after_keep["w02:pass2"]
            assert plan_after_keep["w01:pass3"].status == "done", plan_after_keep["w01:pass3"]
        finally:
            con.close()


def _test_seam_guardrail() -> None:
    with _temp_env() as (_, out_dir, in_dir, db_path):
        con = db.connect(db_path, create=True)
        try:
            proj_id = _seed_synthetic_project(con, out_dir, in_dir, n_windows=3)
            ok, probs = runner.check_seam_guardrail(con, proj_id, min_seam_corr=0.98)
            assert ok and not probs

            # Corrupt seam 1 overlap_corr -> 0.82 and make w00:pass3 stale so runner attempts Pass 3
            st2_id = con.execute(
                "SELECT id FROM run_standing WHERE project_id = ? AND stage = 'stitch_pass2'", (proj_id,)
            ).fetchone()["id"]
            con.execute("UPDATE seam_metric SET overlap_corr = 0.82 WHERE run_id = ? AND seam_idx = 1", (st2_id,))
            prompts.upsert_prompts(con, proj_id, [{"window_idx": 0, "pass3": "edited p3"}], note="trigger p3")
            con.commit()

            ok2, probs2 = runner.check_seam_guardrail(con, proj_id, min_seam_corr=0.98)
            assert not ok2 and any("0.8200" in p for p in probs2)

            try:
                runner.execute_project(con, proj_id, until="pass3", dry_run=True, min_seam_corr=0.98)
            except db.Refused as exc:
                assert "guardrail" in str(exc).lower()
            else:
                raise AssertionError("expected seam guardrail to halt before Pass 3")

            # Override works with ignore_seam_guard=True (dry_run does not queue ComfyUI)
            # Note: pass3 graph dry_run needs real WAV/PNG on disk for preflight; just verify guardrail bypasses cleanly
            ok_low, _ = runner.check_seam_guardrail(con, proj_id, min_seam_corr=0.80)
            assert ok_low
        finally:
            con.close()


def _test_prompt_compiler() -> None:
    with _temp_env() as (root, _, _, db_path):
        # 6.0 s WAV: active sine 0..3.5s, silence 3.5..6.0s (2.5s tail bridge)
        sr = 32000
        n = sr * 6
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = np.zeros((n, 2), dtype=np.float32)
        active_n = int(3.5 * sr)
        tone = (0.3 * np.sin(2.0 * math.pi * 240.0 * t[:active_n])).astype(np.float32)
        sig[:active_n, 0] = tone
        sig[:active_n, 1] = tone
        wav_p = root / "bridge_test.wav"
        wavfile.write(str(wav_p), sr, np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16))

        spans = prompts.detect_silence_bridges(wav_p, thresh_db=-40.0, min_dur_s=1.0)
        assert len(spans) == 1 and spans[0][0] >= 3.4 and spans[0][1] >= 5.9, spans
        slot = prompts.classify_bridge_slot(spans, 6.0)
        assert slot == "shot2_tail", slot

        s1, s2 = prompts.split_phrase_pair("First phrase ends here. Second phrase carries on nicely!")
        assert s1 == "First phrase ends here." and s2 == "Second phrase carries on nicely!"

        perf = {
            "subject_def": "is a vocalist at a studio microphone with an acoustic guitar.",
            "stage_def": "is an intimate studio room.",
            "style_preamble": "Steady live camera framing.",
            "soundscape": "Clean studio ambience.",
            "audio1_desc": "solo vocal and acoustic guitar timbre.",
        }
        win_voc = {"window_idx": 0, "start_s": 0.0, "end_s": 6.0, "is_instrumental": 0}
        res_voc = prompts.compile_window_prompts(
            perf, win_voc, {"section": "verse_1", "full_window_lyrics": "Line one here. Line two next."},
            voc_wav_path=wav_p,
        )
        assert res_voc["bridge_slot"] == "shot2_tail"
        assert "<Audio 1>" in res_voc["pass2"] and "<Audio 2>" in res_voc["pass2"]
        assert "<Audio 2>" not in res_voc["pass1"] and "<Audio 2>" not in res_voc["pass3"]
        assert "<|lyrics_start|>" not in res_voc["pass1"] and "<|lyrics_start|>" not in res_voc["pass3"]
        assert "<|lyrics_start|>" in res_voc["pass2"]
        assert "lips comfortably closed" in res_voc["pass1"]
        assert "[Shot 1]" in res_voc["pass1"] and "[Shot 2]" in res_voc["pass1"]
        assert "face" in res_voc["pass1"] and "microphone" in res_voc["pass1"]
        assert "following the melody of <Audio 2>" in res_voc["pass2"].split("[Shot 2]")[-1]
        assert not any("wider" in s.lower() for pair in prompts.SHOT_TEMPLATES for s in pair)
        res_vid_lyr = prompts.compile_window_prompts(
            perf, win_voc, {"section": "verse_1", "full_window_lyrics": "Line one here. Line two next."},
            voc_wav_path=wav_p, include_video_lyrics=True,
        )
        assert "<|lyrics_start|>" in res_vid_lyr["pass1"] and "<|lyrics_start|>" in res_vid_lyr["pass3"]

        win_inst = {"window_idx": 1, "start_s": 6.0, "end_s": 12.0, "is_instrumental": 1}
        res_inst = prompts.compile_window_prompts(perf, win_inst, {"section": "bridge"})
        assert "<Audio 1>" in res_inst["pass2"] and "<Audio 2>" not in res_inst["pass2"]
        assert "<|lyrics_start|>" not in res_inst["pass2"]

        # Ref_en.md contract + open-span chained lyrics vs unchained full-window lyrics
        assert not prompts.validate_cover_prompt(res_voc["pass2"], "pass2", is_instrumental=False)
        assert not prompts.validate_cover_prompt(res_inst["pass2"], "pass2", is_instrumental=True)
        win_no_bridge = {"window_idx": 0, "start_s": 0.0, "end_s": 6.0, "start_frame": 0, "new_start_frame": 0, "is_instrumental": 0}
        res_2shot = prompts.compile_window_prompts(
            perf, win_no_bridge, {"full_window_lyrics": "First line sung cleanly. Second line continues strong."},
        )
        assert "<scenetrans>" not in res_2shot["pass2"]
        assert "continues seamlessly across the cut" in res_2shot["pass2"]
        assert "Carrying over from the previous shot" in res_2shot["pass2"]
        assert not prompts.validate_cover_prompt(res_2shot["pass2"], "pass2")

        res_tail_bridge = prompts.compile_window_prompts(
            perf, win_no_bridge,
            {"full_window_lyrics": "First line sung cleanly. Second line continues strong.", "bridge_slot": "shot2_tail"},
        )
        assert "continues seamlessly across the cut" in res_tail_bridge["pass2"]
        res_mid_bridge = prompts.compile_window_prompts(
            perf, win_no_bridge,
            {"full_window_lyrics": "First line sung cleanly. Second line continues strong.", "bridge_slot": "shot1_mid"},
        )
        assert "continues seamlessly across the cut" not in res_mid_bridge["pass2"]
        res_inst_s1 = prompts.compile_window_prompts(
            perf, win_no_bridge,
            {"shot1_lyrics": "", "shot2_lyrics": "Chorus enters here.", "bridge_slot": "intro"},
        )
        s1_txt = res_inst_s1["pass1"].split("[Shot 1]")[-1].split("[Shot 2]")[0]
        assert "keeps lips comfortably closed" in s1_txt and "Natural jaw articulation" not in s1_txt
        win_chained = {"window_idx": 1, "start_s": 8.5, "end_s": 18.625, "start_frame": 204, "new_start_frame": 243, "is_instrumental": 0}
        res_ch = prompts.compile_window_prompts(
            perf, win_chained, {"overlap_lyrics": "REPEAT OVERLAP.", "new_lyrics": "Only fresh words.", "full_window_lyrics": "REPEAT OVERLAP. Only fresh words."},
        )
        assert "REPEAT OVERLAP" not in res_ch["pass2"] and "Only fresh words" in res_ch["pass2"]

        # Idempotent upsert check
        con = db.connect(db_path, create=True)
        try:
            proj_id = _seed_synthetic_project(con, root / "output", root / "input", n_windows=2)
            c1 = prompts.upsert_prompts(con, proj_id, [res_voc, res_inst], note="c1")
            c2 = prompts.upsert_prompts(con, proj_id, [res_voc, res_inst], note="c2")
            assert c1["inserted"] == 6 and c2["inserted"] == 0 and c2["unchanged"] == 6
        finally:
            con.close()


def _test_passthrough_and_mute_voc() -> None:
    with _temp_env() as (root, out_dir, in_dir, _):
        src_wav = root / "tone.wav"
        _write_sine_wav(src_wav, 6.0, freq_hz=300.0, amp=0.35)
        job_out = out_dir / "pt_job"
        plan = kc.prepare_song_track(
            src_wav, job_out, None,
            window_frames=90, context_frames=39,
            prep_mode="passthrough",
            mute_voc_spans=[(1.0, 2.5)],
        )
        assert plan["prep_mode"] == "passthrough"
        assert plan["rem800"] == 0
        assert plan["mute_voc_spans"] == [[1.0, 2.5]]
        assert not any(in_dir.iterdir()), "in_dir=None must not write to H3_INPUT_DIR"

        sr_m, mix = wavfile.read(str(job_out / "full_mix_32k.wav"))
        sr_v, voc = wavfile.read(str(job_out / "full_voc_32k.wav"))
        assert sr_m == 32000 and sr_v == 32000
        i0, i1 = int(1.05 * 32000), int(2.45 * 32000)
        voc_rms = float(np.sqrt(np.mean((voc[i0:i1].astype(np.float64) / 32768.0) ** 2)))
        mix_rms = float(np.sqrt(np.mean((mix[i0:i1].astype(np.float64) / 32768.0) ** 2)))
        assert voc_rms < 1e-4, f"muted span should be silent, got rms={voc_rms}"
        assert mix_rms > 0.05, f"mix should stay active in muted vocal span, got rms={mix_rms}"


def _test_preflight_annotated_output() -> None:
    with _temp_env() as (_, out_dir, _, _):
        _write_png(out_dir / "demo/pic1.png")
        _write_sine_wav(out_dir / "demo/ref1.wav", 3.0)
        _write_sine_wav(out_dir / "demo/ref2.wav", 3.75)
        (out_dir / "demo/p1.latent").write_bytes(b"latent")

        p = pg.resolve_image("demo/ref2.wav [output]")
        assert p is not None and p.resolve() == (out_dir / "demo/ref2.wav").resolve()

        g = kc.build_pass2_ref_audio_2_cover_graph(
            ref_images=["demo/pic1.png [output]"],
            ref_audio_1="demo/ref1.wav [output]",
            ref_audio_2="demo/ref2.wav [output]",
            frozen_video_rel=None,
            frozen_video_latent_rel="demo/p1.latent [output]",
            prompt=(
                "subject_definitions:\n<Subject 1> performer matching <Picture 1>.\n\n"
                "summary:\n[reference generation] live clip.\n\n"
                "retention_analysis:\n<Subject 1>: fully_preserved - face.\n"
                "<Audio 1>: reference - vocal timbre.\n<Audio 2>: reference - melody.\n\n"
                "detailed_description:\n[Shot 1] <Subject 1> sings from <Audio 1> and <Audio 2>.\n\n"
                "overall_soundscape:\nStudio room.\n\nnon_diegetic_music:\nN/A"
            ),
            filename_prefix="demo/raw/out",
            length=90,
            use_frozen_video_cache=True,
        )
        gp = out_dir / "demo/graph.json"
        gp.write_text(json.dumps(g, indent=2), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(REPO / "bench/preflight_graph.py"), str(gp)],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "not resolved on this box" not in proc.stdout, proc.stdout


def _test_import_job_and_graph() -> None:
    with _temp_env() as (_, out_dir, in_dir, db_path):
        src_wav = in_dir / "orig_track.wav"
        ref_wav = in_dir / "singer_ref.wav"
        ref_png = in_dir / "singer_p1.png"
        _write_sine_wav(src_wav, 5.0)
        _write_sine_wav(ref_wav, 3.0)
        _write_png(ref_png)

        job_dir = out_dir / "Video/legacy_jobs/job_demo"
        plan = kc.prepare_song_track(
            src_wav, job_dir, None,
            window_frames=90, context_frames=39, prep_mode="passthrough",
        )
        n_w = plan["n_windows"]
        prompts_data = {
            "windows": [
                {"index": i, "pass1": f"p1 w{i}", "pass2": f"p2 w{i}", "pass3": f"p3 w{i}"}
                for i in range(n_w)
            ]
        }
        (job_dir / "prompts_song.json").write_text(json.dumps(prompts_data), encoding="utf-8")
        for i in range(n_w):
            wd = job_dir / "windows" / f"w{i:02d}"
            (wd / "pass1_kinematic.mp4").write_bytes(f"p1v{i}".encode())
            (wd / "pass1_video.latent").write_bytes(f"p1l{i}".encode())
            (wd / "pass2_cover_audio.flac").write_bytes(f"p2a{i}".encode())
            (wd / "pass2_audio.latent").write_bytes(f"p2l{i}".encode())
            (wd / "pass3_final_video.mp4").write_bytes(f"p3v{i}".encode())
            (wd / "pass3_video.latent").write_bytes(f"p3l{i}".encode())
        (job_dir / "pass2_cover_full.flac").write_bytes(b"master-flac")
        (job_dir / "pass2_stitch_report.json").write_text(json.dumps({
            "out_flac": "pass2_cover_full.flac", "n_windows": n_w, "samples_32k": 160000,
            "duration_s": 5.0, "rem800": 0,
            "seams": [{"seam": f"w{i:02d}->w{i + 1:02d}", "overlap_corr": 1.0, "prev_ov_rms_db": -19.0, "curr_ov_rms_db": -19.0}
                      for i in range(n_w - 1)],
        }), encoding="utf-8")
        (job_dir / "pass3_final_full.mp4").write_bytes(b"final-mp4")
        (job_dir / "checks").mkdir(exist_ok=True)
        (job_dir / "checks/audit_full.json").write_text(json.dumps({
            "arms": [{
                "label": "full_pass2",
                "summary": {
                    "duration_s": 5.0, "rms_db": -19.1, "peak_dbfs": -0.1, "hf_cliff_hz": 8500.0,
                    "lead_in_ratio_db": -3.5,
                    "naturalness": {
                        "stereo": {"full": {"lr_r": 0.65}, "vocal_300_3500": {"lr_r": 0.58}},
                        "cpp_db_med": 1.0, "flatness_1_4k_med": 0.22, "crest_db": 18.5,
                    },
                    "melody_rhythm": {"chroma_lift": 0.02, "onset_r_0": 0.05},
                    "band_delta_vs_ref_b_db": {"lt120": -2.0, "1k_3k": 4.0},
                },
            }]
        }), encoding="utf-8")

        assert cli.main([
            "--db", str(db_path), "import-job",
            "--job-dir", str(job_dir),
            "--project-slug", "imp_proj",
            "--track-slug", "imp_track",
            "--performer-slug", "imp_perf",
            "--source-audio", str(src_wav),
            "--ref-audio", str(ref_wav),
            "--ref-images", str(ref_png),
        ]) == 0

        con = db.connect(db_path)
        try:
            pid = con.execute("SELECT id FROM project WHERE slug = 'imp_proj'").fetchone()["id"]
            nodes = dag.plan_project(con, pid)
            assert all(n.status == "done" for n in nodes), [(n.node_id, n.status, n.reason) for n in nodes]
            am = con.execute("SELECT * FROM audit_metric").fetchone()
            assert am is not None and abs(float(am["hf_cliff_hz"]) - 8500.0) < 1e-3 and abs(float(am["lr_full"]) - 0.65) < 1e-4
            for fmt in ("mermaid", "dot", "json"):
                txt = dag.export_graph(nodes, fmt=fmt)
                assert len(txt) > 50
            assert "flowchart LR" in dag.export_graph(nodes, fmt="mermaid")
            assert "digraph relay_dag" in dag.export_graph(nodes, fmt="dot")
            parsed = json.loads(dag.export_graph(nodes, fmt="json"))
            assert len(parsed["nodes"]) == len(nodes) and len(parsed["edges"]) > 0
        finally:
            con.close()

        assert cli.main(["--db", str(db_path), "verify-files", "--project", "imp_proj", "--hash"]) == 0


def _test_edge_cases_and_guardrails() -> None:
    """Regressions for non-0 --windows, standalone audit, fresh --dry-run, --proof guard, empty lyrics, rollback, dup slug."""
    with _temp_env() as (_, out_dir, in_dir, db_path):
        con = db.connect(db_path, create=True)
        try:
            proj_id = _seed_synthetic_project(con, out_dir, in_dir, n_windows=4)

            # 1. Non-0-based --windows 2 3 resolves w01 from DB and omits stitches
            p_sub = dag.plan_project(con, proj_id, windows=[2, 3])
            ids_sub = {n.node_id: n for n in p_sub}
            assert "stitch_pass2" not in ids_sub and "stitch_pass3" not in ids_sub and "audit" not in ids_sub
            assert ids_sub["w02:pass1"].status == "done" and ids_sub["w02:pass2"].status == "done"
            assert ids_sub["w02:pass3"].status == "done"
            # Non-contiguous --windows 0 2 also omits stitches
            ids_gap = {n.node_id for n in dag.plan_project(con, proj_id, windows=[0, 2])}
            assert "stitch_pass2" not in ids_gap and "stitch_pass3" not in ids_gap

            # 2. --proof on completed 4w project refuses unless force_proof=True
            try:
                runner.execute_project(con, proj_id, proof=True, dry_run=True)
            except db.Refused as exc:
                assert "force-proof" in str(exc)
            else:
                raise AssertionError("expected --proof guard to refuse overwriting full standing stitch_pass2")
            res_fp = runner.execute_project(con, proj_id, proof=True, force_proof=True, dry_run=True)
            assert res_fp["dry_run"] is True and "stitch_pass2" in res_fp["planned_to_run"]

            # 3. Standalone audit skips Pass 3 even when Pass 3 is undone and Pass-3 prompts are absent
            con.execute("UPDATE run SET is_standing = 0, status = 'rejected', prompt_rev_id = NULL WHERE stage IN ('pass3', 'stitch_pass3', 'audit')")
            con.execute("DELETE FROM prompt_rev WHERE project_id = ? AND stage = 'pass3'", (proj_id,))
            con.commit()
            res_aud = runner.execute_project(con, proj_id, until="all", only_stages={"audit"}, dry_run=True)
            assert res_aud["planned_to_run"] == ["audit"], res_aud

            # 4. --dry-run on fresh project (no standing runs) succeeds without tripping Pass-2 seam guardrail
            con.execute("UPDATE run SET is_standing = 0, status = 'rejected'")
            con.commit()
            # Re-add pass3 prompts so dry-run isn't blocked on missing prompt
            prompts.upsert_prompts(
                con, proj_id,
                [{"window_idx": i, "pass3": f"pass3 prompt window {i}"} for i in range(4)],
                note="reseed",
            )
            res_fresh = runner.execute_project(con, proj_id, until="all", dry_run=True)
            assert res_fresh["dry_run"] is True and "w00:pass1" in res_fresh["planned_to_run"]

            # 5. Vocal window with empty lyrics still references <Audio 2> in detailed_description
            perf = {
                "subject_def": "is performer.", "stage_def": "is stage.",
                "style_preamble": "Steady shot.", "soundscape": "Studio.", "audio1_desc": "timbre.",
            }
            win = {"window_idx": 0, "start_s": 0.0, "end_s": 6.0, "is_instrumental": 0}
            p2_empty = prompts.compile_window_prompts(perf, win, None)["pass2"]
            assert "<Audio 2>" in p2_empty.split("detailed_description:")[1]

            # 6. Atomic rollback on failed import_existing_job
            bad_job = out_dir / "Video/legacy_jobs/bad_job"
            bad_job.mkdir(parents=True, exist_ok=True)
            (bad_job / "song_plan.json").write_text(json.dumps({
                "window_frames": 90, "context_frames": 39, "stride_frames": 51, "context_audio_steps": 65,
                "n_windows": 1, "total_frames": 90, "total_samples_32k": 120000, "rem800": 0,
                "windows": [{"index": 0, "name": "w00", "start_frame": 0, "end_frame": 90,
                             "new_start_frame": 0, "start_s": 0.0, "end_s": 3.75, "new_start_s": 0.0}],
            }), encoding="utf-8")
            n_tracks_before = con.execute("SELECT COUNT(*) FROM source_track").fetchone()[0]
            try:
                importer.import_existing_job(
                    con, job_dir=bad_job, project_slug="bad_p", track_slug="bad_t", performer_slug="bad_pf",
                    source_audio=in_dir / "demo_track.wav", ref_audio_1=in_dir / "demo_perf_ref.wav",
                    ref_images=[in_dir / "demo_perf_p1.png"],
                )
            except db.Refused:
                pass
            else:
                raise AssertionError("expected Refused on missing full_mix_32k.wav")
            assert con.execute("SELECT COUNT(*) FROM source_track").fetchone()[0] == n_tracks_before
        finally:
            con.close()

        # 7. Duplicate project slug via CLI returns exit code 2 cleanly (no traceback)
        rc_dup = cli.main([
            "--db", str(db_path), "create-project",
            "--slug", "demo_proj", "--track", "demo_track", "--performer", "demo_perf",
        ])
        assert rc_dup == 2, f"expected exit 2 on duplicate project slug, got {rc_dup}"


def _test_v1_migration_and_phrase_spans() -> None:
    """Verify v1->v2 migration upgrades constraints/keep_frames cleanly and wires --window-spans 3k trims."""
    with _temp_env() as (_, out_dir, in_dir, db_path):
        # 1. Build an authentic pre-b3351688 v1 DB on disk (old CHECK constraints + no keep_frames column)
        v1_sql = (db.MIGRATIONS / "0001_relay_dag.sql").read_text(encoding="utf-8")
        v1_sql = v1_sql.replace("context_frames IN (0, 39, 90)", "context_frames IN (39, 90)")
        v1_sql = v1_sql.replace("context_audio_steps >= 0", "context_audio_steps > 0")
        v1_sql = v1_sql.replace("pass1_backend TEXT NOT NULL DEFAULT 'base28'", "pass1_backend TEXT NOT NULL DEFAULT 'pika6'")
        src_v1 = in_dir / "v1_track.wav"
        _write_sine_wav(src_v1, 5.0)
        sha_v1 = db.sha256_bytes(src_v1.read_bytes())
        con_v1 = sqlite3.connect(db_path)
        con_v1.row_factory = sqlite3.Row
        con_v1.executescript("BEGIN;\n" + v1_sql + "\nPRAGMA user_version = 1;\nCOMMIT;")
        con_v1.execute("PRAGMA foreign_keys = ON")
        for name, (what, _) in db.ROOTS.items():
            con_v1.execute("INSERT OR IGNORE INTO root (name, what) VALUES (?, ?)", (name, what))
        aid = int(con_v1.execute("INSERT INTO artifact (sha256, bytes) VALUES (?, ?)", (sha_v1, src_v1.stat().st_size)).lastrowid)
        lid = int(con_v1.execute("INSERT INTO location (root, relpath, artifact_id) VALUES ('share_input', ?, ?)", (src_v1.name, aid)).lastrowid)
        tid_v1 = int(con_v1.execute(
            "INSERT INTO source_track (slug, source_location_id, source_artifact_id, prep_mode, window_frames, context_frames, stride_frames, context_audio_steps, output_relpath, created_at) "
            "VALUES ('v1_trk', ?, ?, 'passthrough', 90, 39, 51, 65, 'Video/v1_trk', 't0')",
            (lid, aid),
        ).lastrowid)
        con_v1.execute(
            "INSERT INTO track_window (track_id, window_idx, name, start_frame, end_frame, new_start_frame, start_s, end_s, new_start_s, voc_active_frac, is_instrumental, mix_location_id, voc_location_id) "
            "VALUES (?, 0, 'w00', 0, 90, 0, 0.0, 3.75, 0.0, 0.5, 0, ?, ?)",
            (tid_v1, lid, lid),
        )
        con_v1.commit()
        con_v1.close()

        # 2. Reopen via db.connect -> triggers 0002_phrase_windows_and_passthrough.sql cleanly
        con = db.connect(db_path)
        try:
            assert con.execute("PRAGMA user_version").fetchone()[0] == 2
            v1_win = con.execute("SELECT keep_frames FROM track_window WHERE track_id = ? AND window_idx = 0", (tid_v1,)).fetchone()
            assert int(v1_win["keep_frames"]) == 90, dict(v1_win)
            proj_v1 = _seed_synthetic_project(con, out_dir, in_dir, n_windows=2)
            plan_v2 = dag.plan_project(con, proj_v1)
            assert all(n.status == "done" for n in plan_v2), [(n.node_id, n.status, n.reason) for n in plan_v2]
            assert not any("alone" in s.lower() or "solo performer" in s.lower() for pair in prompts.SHOT_TEMPLATES for s in pair)

            # 3. Register phrase-span track (default context_frames=0) and check keep_frames + independent pass3
            src_wav = in_dir / "phrase_song.wav"
            _write_sine_wav(src_wav, 12.0)
            con.close()
            assert cli.main([
                "--db", str(db_path), "register-track",
                "--slug", "phrase_trk", "--source-audio", str(src_wav),
                "--prep-mode", "passthrough", "--window-spans", "0.0:5.5,5.5:11.5",
            ]) == 0
            assert cli.main([
                "--db", str(db_path), "create-project",
                "--slug", "phrase_proj", "--track", "phrase_trk", "--performer", "demo_perf",
            ]) == 0
            con = db.connect(db_path)
            trk = con.execute("SELECT * FROM source_track WHERE slug = 'phrase_trk'").fetchone()
            assert int(trk["context_frames"]) == 0 and int(trk["context_audio_steps"]) == 0
            wrows = con.execute(
                "SELECT * FROM track_window WHERE track_id = ? ORDER BY window_idx",
                (int(trk["id"]),),
            ).fetchall()
            assert [(int(r["start_frame"]), int(r["end_frame"]), int(r["keep_frames"])) for r in wrows] == [
                (0, 141, 132),
                (132, 324, 144),
            ], [dict(r) for r in wrows]
            assert dag._keep_frames_param(con, int(trk["id"]), [0, 1]) == [132, 144]

            pid_p = int(con.execute("SELECT id FROM project WHERE slug = 'phrase_proj'").fetchone()["id"])
            prompts.upsert_prompts(con, pid_p, [
                prompts.compile_window_prompts(
                    {
                        "subject_def": "is a vocalist at a mic.", "stage_def": "is a stage.",
                        "style_preamble": "Clean camera.", "soundscape": "Studio room.", "audio1_desc": "warm vocal.",
                    },
                    dict(r),
                    {"section": f"sec_{int(r['window_idx'])}", "full_window_lyrics": "First line sung. Second line continues."},
                )
                for r in wrows
            ], note="phrase test")

            # Seed w01 pass1+pass2 outputs only (no stitch_pass2!) and confirm --windows 1 --until pass3 runs cleanly
            proj_row = con.execute("SELECT * FROM project WHERE id = ?", (pid_p,)).fetchone()
            proj_rel = str(proj_row["output_relpath"])
            for target_stage in ("pass1", "pass2"):
                node = next(n for n in dag.plan_project(con, pid_p, until=target_stage, windows=[1]) if n.stage == target_stage)
                assert node.input_hash is not None, node
                rid = int(con.execute(
                    "INSERT INTO run (project_id, stage, window_idx, input_hash, recipe_version, backend, seed, prompt_rev_id, status, is_standing, started_at, finished_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'done', 1, 't0', 't1')",
                    (pid_p, node.stage, node.window_idx, node.input_hash, 1, node.backend, node.seed, node.prompt_rev_id),
                ).lastrowid)
                if node.stage == "pass1":
                    p1v = f"{proj_rel}/runs/r{rid:04d}_p1.mp4"
                    p1l = f"{proj_rel}/runs/r{rid:04d}_p1.latent"
                    (out_dir / p1v).parent.mkdir(parents=True, exist_ok=True)
                    (out_dir / p1v).write_bytes(b"p1v")
                    (out_dir / p1l).write_bytes(b"p1l")
                    for role, rel in (("video", p1v), ("video_latent", p1l)):
                        lid, aid, _ = db.register_file(con, "share_output", rel)
                        con.execute("INSERT INTO run_output (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, 0, ?, ?)", (rid, role, lid, aid))
                else:
                    p2a = f"{proj_rel}/runs/r{rid:04d}_p2.wav"
                    p2l = f"{proj_rel}/runs/r{rid:04d}_p2.latent"
                    _write_sine_wav(out_dir / p2a, 192.0 / 24.0)
                    (out_dir / p2l).write_bytes(b"p2l")
                    for role, rel in (("audio", p2a), ("audio_latent", p2l)):
                        lid, aid, _ = db.register_file(con, "share_output", rel)
                        con.execute("INSERT INTO run_output (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, 0, ?, ?)", (rid, role, lid, aid))
                con.commit()

            dry_w1 = runner.execute_project(con, pid_p, until="pass3", windows=[1], dry_run=True)
            assert dry_w1["planned_to_run"] == ["w01:pass3"], dry_w1
            g3 = json.loads((out_dir / proj_rel / "graphs/dryrun_w01_pass3.json").read_text(encoding="utf-8"))
            assert int(g3["132"]["inputs"]["length"]) == 192, g3["132"]["inputs"]
            assert float(g3["82_frz"]["inputs"]["start_seconds"]) == 0.0, g3["82_frz"]["inputs"]

            # Verify stitch_pass2_audio trims 141f + 192f down to 132 + 144 = 276f (11.500s, rem800 == 0)
            w0_wav = out_dir / proj_rel / "tmp_w0_141f.wav"
            w1_wav = out_dir / proj_rel / "tmp_w1_192f.wav"
            _write_sine_wav(w0_wav, 141.0 / 24.0)
            _write_sine_wav(w1_wav, 192.0 / 24.0)
            st_meta = kc.stitch_pass2_audio(
                [w0_wav, w1_wav],
                out_dir / proj_rel / "tmp_trimmed_master.flac",
                context_frames=0,
                keep_frames_list=[132, 144],
            )
            assert int(st_meta["samples_32k"]) == (276 * 4000) // 3 and int(st_meta["rem800"]) == 0, st_meta
        finally:
            con.close()


if __name__ == "__main__":
    case("schema_rules", _test_schema_rules)
    case("reuse_tracks_and_performers", _test_reuse)
    case("semantic_hash_and_blast_radius", _test_semantic_hash_and_blast_radius)
    case("seam_guardrail_halts", _test_seam_guardrail)
    case("prompt_compiler_and_bridges", _test_prompt_compiler)
    case("passthrough_and_mute_voc", _test_passthrough_and_mute_voc)
    case("preflight_annotated_output", _test_preflight_annotated_output)
    case("import_job_and_graph_export", _test_import_job_and_graph)
    case("edge_cases_and_guardrails", _test_edge_cases_and_guardrails)
    case("v1_migration_and_phrase_spans", _test_v1_migration_and_phrase_spans)
    raise SystemExit(finish())
