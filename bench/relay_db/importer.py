"""Generic backfill importer for existing `bench/h3_kinematic_cover.py` job folders.

Hashes existing artifacts in place under their configured roots (zero file copies) and
reconstructs standing runs with canonical `input_hash` values so `plan` starts at 0 stale nodes.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from . import RECIPE_VERSION, dag, db, prompts, runner


def _extract_prompt_defaults(prompts_json: Path | None) -> dict[str, str]:
    defaults = {
        "subject_def": "is the target performer matching the reference images.",
        "stage_def": "is the live performance environment matching the reference images.",
        "style_preamble": "Clean live performance camera framing with synchronized motion and audio.",
        "soundscape": "Clean intimate studio room ambience.",
        "audio1_desc": "target performer vocal and instrument timbre.",
    }
    if prompts_json is None or not prompts_json.is_file():
        return defaults
    try:
        raw = json.loads(prompts_json.read_text(encoding="utf-8"))
        items = raw["windows"] if isinstance(raw, dict) and "windows" in raw else raw
        if not items:
            return defaults
        body = str(items[0].get("pass2") or items[0].get("pass1") or "")
        for line in body.splitlines():
            s = line.strip()
            if s.startswith("<Subject 1>"):
                defaults["subject_def"] = s
            elif s.startswith("<Subject 2>"):
                defaults["stage_def"] = s
            elif s.startswith("<Audio 1>:"):
                defaults["audio1_desc"] = s.split("-", 1)[-1].strip()
        if "overall_soundscape:\n" in body:
            after = body.split("overall_soundscape:\n", 1)[1]
            sc = after.split("\n\n", 1)[0].strip()
            if sc:
                defaults["soundscape"] = sc
    except Exception:
        pass
    return defaults


def _find_audit_json(job_dir: Path) -> tuple[Path | None, Path | None]:
    checks_dir = job_dir / "checks"
    if not checks_dir.is_dir():
        return None, None
    for stem in ("audit_full", "audit_data", "audit"):
        jp = checks_dir / f"{stem}.json"
        if jp.is_file():
            pp = checks_dir / f"{stem}.png"
            return jp, (pp if pp.is_file() else None)
    return None, None


def import_existing_job(
    con: sqlite3.Connection,
    *,
    job_dir: Path,
    project_slug: str,
    track_slug: str,
    performer_slug: str,
    source_audio: Path,
    ref_audio_1: Path,
    ref_images: list[Path],
    prep_mode: str = "passthrough",
    subject_def: str = "",
    stage_def: str = "",
    style_preamble: str = "",
    soundscape: str = "",
    audio1_desc: str = "",
    pass1_backend: str = "base28",
    pass2_backend: str = "base28",
    pass3_backend: str = "base28",
    base_seed: int = 910427311,
    width: int = 1024,
    height: int = 768,
    steps: int = 28,
) -> dict[str, Any]:
    """Backfill an existing `h3_kinematic_cover.py` song-mode job directory into SQLite."""
    job_dir = Path(job_dir).expanduser().resolve()
    plan_path = job_dir / "song_plan.json"
    if not plan_path.is_file():
        raise db.Refused(f"song_plan.json not found in {job_dir}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    job_root, job_rel = db.normalize_to_root(job_dir, ("share_output",))
    assert job_root == "share_output"
    now = db.utc_now()
    git_sha = db.git_head_sha()

    try:
        return _import_existing_job_tx(
            con,
            job_dir=job_dir,
            job_rel=job_rel,
            plan=plan,
            project_slug=project_slug,
            track_slug=track_slug,
            performer_slug=performer_slug,
            source_audio=source_audio,
            ref_audio_1=ref_audio_1,
            ref_images=ref_images,
            prep_mode=prep_mode,
            subject_def=subject_def,
            stage_def=stage_def,
            style_preamble=style_preamble,
            soundscape=soundscape,
            audio1_desc=audio1_desc,
            pass1_backend=pass1_backend,
            pass2_backend=pass2_backend,
            pass3_backend=pass3_backend,
            base_seed=base_seed,
            width=width,
            height=height,
            steps=steps,
            now=now,
            git_sha=git_sha,
        )
    except Exception:
        con.rollback()
        raise


def _import_existing_job_tx(
    con: sqlite3.Connection,
    *,
    job_dir: Path,
    job_rel: str,
    plan: dict[str, Any],
    project_slug: str,
    track_slug: str,
    performer_slug: str,
    source_audio: Path,
    ref_audio_1: Path,
    ref_images: list[Path],
    prep_mode: str,
    subject_def: str,
    stage_def: str,
    style_preamble: str,
    soundscape: str,
    audio1_desc: str,
    pass1_backend: str,
    pass2_backend: str,
    pass3_backend: str,
    base_seed: int,
    width: int,
    height: int,
    steps: int,
    now: str,
    git_sha: str,
) -> dict[str, Any]:

    # 1. Source track (reuse if slug exists)
    track_row = con.execute("SELECT * FROM source_track WHERE slug = ?", (track_slug,)).fetchone()
    if track_row is None:
        src_root, src_rel = db.normalize_to_root(source_audio)
        src_lid, src_aid, _ = db.register_file(con, src_root, src_rel)
        fmix_lid, _, _ = db.register_file(con, "share_output", f"{job_rel}/full_mix_32k.wav")
        fvoc_lid, _, _ = db.register_file(con, "share_output", f"{job_rel}/full_voc_32k.wav")
        cur = con.execute(
            "INSERT INTO source_track ("
            "slug, source_location_id, source_artifact_id, prep_mode, "
            "window_frames, context_frames, stride_frames, context_audio_steps, "
            "n_windows, total_frames, total_samples_32k, rem800, "
            "global_mix_gain_db, global_voc_gain_db, full_mix_location_id, full_voc_location_id, "
            "output_relpath, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                track_slug, src_lid, src_aid, str(plan.get("prep_mode", prep_mode)),
                int(plan["window_frames"]), int(plan["context_frames"]),
                int(plan["stride_frames"]), int(plan["context_audio_steps"]),
                int(plan["n_windows"]), int(plan["total_frames"]),
                int(plan["total_samples_32k"]), int(plan["rem800"]),
                float(plan.get("global_mix_gain_db", 0.0)),
                float(plan.get("global_voc_gain_db", 0.0)),
                fmix_lid, fvoc_lid, job_rel, now,
            ),
        )
        track_id = int(cur.lastrowid)
        ord_i = 0
        for seg in plan.get("segments", []):
            kind = str(seg["kind"])
            if kind == "slice":
                con.execute(
                    "INSERT INTO track_edit (track_id, ord, kind, start_s, end_s) VALUES (?, ?, 'slice', ?, ?)",
                    (track_id, ord_i, float(seg["source_start_s"]), float(seg["source_end_s"])),
                )
            else:
                dur = float(seg["out_end_s"]) - float(seg["out_start_s"])
                if dur > 0:
                    con.execute(
                        "INSERT INTO track_edit (track_id, ord, kind, duration_s) VALUES (?, ?, ?, ?)",
                        (track_id, ord_i, kind, round(dur, 4)),
                    )
            ord_i += 1
        for mspan in plan.get("mute_voc_spans", []):
            con.execute(
                "INSERT INTO track_edit (track_id, ord, kind, start_s, end_s) VALUES (?, ?, 'mute_voc', ?, ?)",
                (track_id, ord_i, float(mspan[0]), float(mspan[1])),
            )
            ord_i += 1
        for w in plan["windows"]:
            wi = int(w["index"])
            wname = str(w["name"])
            mlid, _, _ = db.register_file(con, "share_output", f"{job_rel}/windows/{wname}/target_mix_32k.wav")
            vlid, _, _ = db.register_file(con, "share_output", f"{job_rel}/windows/{wname}/target_voc_32k.wav")
            keep_f = int(w.get("keep_frames", int(w["end_frame"]) - int(w["start_frame"])))
            con.execute(
                "INSERT INTO track_window ("
                "track_id, window_idx, name, start_frame, end_frame, keep_frames, new_start_frame, "
                "start_s, end_s, new_start_s, voc_active_frac, is_instrumental, "
                "mix_location_id, voc_location_id"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    track_id, wi, wname,
                    int(w["start_frame"]), int(w["end_frame"]), keep_f, int(w["new_start_frame"]),
                    float(w["start_s"]), float(w["end_s"]), float(w["new_start_s"]),
                    float(w.get("voc_active_frac", 0.0)), 1 if w.get("is_instrumental") else 0,
                    mlid, vlid,
                ),
            )
    else:
        track_id = int(track_row["id"])

    # 2. Performer (reuse if slug exists)
    prompts_path = job_dir / "prompts_song.json"
    pdef = _extract_prompt_defaults(prompts_path if prompts_path.is_file() else None)
    perf_row = con.execute("SELECT * FROM performer WHERE slug = ?", (performer_slug,)).fetchone()
    if perf_row is None:
        cur = con.execute(
            "INSERT INTO performer (slug, subject_def, stage_def, style_preamble, soundscape, audio1_desc, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                performer_slug,
                subject_def or pdef["subject_def"],
                stage_def or pdef["stage_def"],
                style_preamble or pdef["style_preamble"],
                soundscape or pdef["soundscape"],
                audio1_desc or pdef["audio1_desc"],
                now,
            ),
        )
        perf_id = int(cur.lastrowid)
        a1_root, a1_rel = db.normalize_to_root(ref_audio_1)
        a1_lid, a1_aid, _ = db.register_file(con, a1_root, a1_rel)
        con.execute(
            "INSERT INTO performer_ref (performer_id, role, ord, location_id, artifact_id) VALUES (?, 'ref_audio_1', 0, ?, ?)",
            (perf_id, a1_lid, a1_aid),
        )
        for ord_, img_p in enumerate(ref_images):
            ir, irel = db.normalize_to_root(img_p)
            ilid, iaid, _ = db.register_file(con, ir, irel)
            con.execute(
                "INSERT INTO performer_ref (performer_id, role, ord, location_id, artifact_id) VALUES (?, 'picture', ?, ?, ?)",
                (perf_id, ord_, ilid, iaid),
            )
    else:
        perf_id = int(perf_row["id"])

    # 3. Project
    existing_proj = con.execute("SELECT id FROM project WHERE slug = ?", (project_slug,)).fetchone()
    if existing_proj is not None:
        raise db.Refused(f"project {project_slug!r} already exists in database")
    cur = con.execute(
        "INSERT INTO project ("
        "slug, track_id, performer_id, width, height, base_seed, steps, "
        "pass1_backend, pass2_backend, pass3_backend, output_relpath, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            project_slug, track_id, perf_id, int(width), int(height), int(base_seed), int(steps),
            pass1_backend, pass2_backend, pass3_backend, job_rel, now,
        ),
    )
    project_id = int(cur.lastrowid)

    # 4. Prompts
    prompt_counts = {"inserted": 0, "unchanged": 0}
    if prompts_path.is_file():
        prompt_counts = prompts.import_prompts_json(con, project_id, prompts_path, note="import-job", commit=False)

    # 5. Reconstruct standing runs in topological order with canonical input_hashes
    ctx = dag._load_project_context(con, project_id)
    project = ctx["project"]
    track = ctx["track"]
    win_map = ctx["windows"]
    all_windows = sorted(win_map.keys())
    upstream_outputs: dict[str, dict[str, tuple[int, int, str]]] = {}
    imported_runs = 0

    def _record_run(
        node_id: str,
        stage: str,
        wi: int | None,
        backend: str,
        seed: int | None,
        prompt_row: sqlite3.Row | None,
        out_specs: list[tuple[str, int, str]],
    ) -> int:
        nonlocal imported_runs
        params, up_inputs = dag.build_node_params_and_inputs(
            con, project, track, stage, wi,
            window_row=win_map[wi] if wi is not None else None,
            prompt_row=prompt_row,
            seed=seed,
            backend=backend,
            perf_pics=ctx["perf_pics"],
            perf_audio1=ctx["perf_audio1"],
            upstream_outputs=upstream_outputs,
            selected_windows=all_windows,
        )
        ihash = dag.compute_input_hash(
            stage, wi, params, [(role, ord_, sha) for role, ord_, _, _, sha in up_inputs]
        )
        rcur = con.execute(
            "INSERT INTO run ("
            "project_id, stage, window_idx, input_hash, recipe_version, backend, seed, "
            "prompt_rev_id, status, is_standing, git_sha, started_at, finished_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'done', 1, ?, ?, ?)",
            (
                project_id, stage, wi, ihash, RECIPE_VERSION, backend, seed,
                int(prompt_row["id"]) if prompt_row is not None else None,
                git_sha, now, now,
            ),
        )
        rid = int(rcur.lastrowid)
        for role, ord_, lid, aid, _ in up_inputs:
            con.execute(
                "INSERT INTO run_input (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, ?, ?, ?)",
                (rid, role, ord_, lid, aid),
            )
        outs_map: dict[str, tuple[int, int, str]] = {}
        for role, ord_, rel in out_specs:
            lid, aid, sha = db.register_file(con, "share_output", rel)
            con.execute(
                "INSERT INTO run_output (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, ?, ?, ?)",
                (rid, role, ord_, lid, aid),
            )
            outs_map[role] = (lid, aid, sha)
        upstream_outputs[node_id] = outs_map
        imported_runs += 1
        return rid

    # Pass 1
    for wi in all_windows:
        wname = f"w{wi:02d}"
        mp4_p = job_dir / "windows" / wname / "pass1_kinematic.mp4"
        lat_p = job_dir / "windows" / wname / "pass1_video.latent"
        pr = ctx["prompts"].get((wi, "pass1"))
        if not (mp4_p.is_file() and lat_p.is_file() and pr is not None):
            break
        if wi > 0 and f"w{wi - 1:02d}:pass1" not in upstream_outputs:
            break
        _record_run(
            f"{wname}:pass1", "pass1", wi, pass1_backend,
            dag.effective_seed(con, project, wi, "pass1"), pr,
            [("video", 0, f"{job_rel}/windows/{wname}/pass1_kinematic.mp4"),
             ("video_latent", 0, f"{job_rel}/windows/{wname}/pass1_video.latent")],
        )

    # Pass 2
    for wi in all_windows:
        wname = f"w{wi:02d}"
        flac_p = job_dir / "windows" / wname / "pass2_cover_audio.flac"
        lat_p = job_dir / "windows" / wname / "pass2_audio.latent"
        pr = ctx["prompts"].get((wi, "pass2"))
        if not (flac_p.is_file() and lat_p.is_file() and pr is not None):
            break
        if f"{wname}:pass1" not in upstream_outputs:
            break
        if wi > 0 and f"w{wi - 1:02d}:pass2" not in upstream_outputs:
            break
        _record_run(
            f"{wname}:pass2", "pass2", wi, pass2_backend,
            dag.effective_seed(con, project, wi, "pass2"), pr,
            [("audio", 0, f"{job_rel}/windows/{wname}/pass2_cover_audio.flac"),
             ("audio_latent", 0, f"{job_rel}/windows/{wname}/pass2_audio.latent")],
        )

    # Stitch Pass 2
    master_p2 = job_dir / "pass2_cover_full.flac"
    if master_p2.is_file() and all(f"w{wi:02d}:pass2" in upstream_outputs for wi in all_windows):
        rid = _record_run(
            "stitch_pass2", "stitch_pass2", None, "hann_200ms", None, None,
            [("master_audio", 0, f"{job_rel}/pass2_cover_full.flac")],
        )
        rep_p = job_dir / "pass2_stitch_report.json"
        if rep_p.is_file():
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            runner.insert_seam_metrics(con, rid, rep.get("seams", []), int(rep.get("rem800", 0)))

    # Pass 3
    if "stitch_pass2" in upstream_outputs:
        for wi in all_windows:
            wname = f"w{wi:02d}"
            mp4_p = job_dir / "windows" / wname / "pass3_final_video.mp4"
            lat_p = job_dir / "windows" / wname / "pass3_video.latent"
            pr = ctx["prompts"].get((wi, "pass3"))
            if not (mp4_p.is_file() and lat_p.is_file() and pr is not None):
                break
            if wi > 0 and f"w{wi - 1:02d}:pass3" not in upstream_outputs:
                break
            _record_run(
                f"{wname}:pass3", "pass3", wi, pass3_backend,
                dag.effective_seed(con, project, wi, "pass3"), pr,
                [("video", 0, f"{job_rel}/windows/{wname}/pass3_final_video.mp4"),
                 ("video_latent", 0, f"{job_rel}/windows/{wname}/pass3_video.latent")],
            )

    # Stitch Pass 3
    final_mp4 = job_dir / "pass3_final_full.mp4"
    if (
        final_mp4.is_file()
        and "stitch_pass2" in upstream_outputs
        and all(f"w{wi:02d}:pass3" in upstream_outputs for wi in all_windows)
    ):
        _record_run(
            "stitch_pass3", "stitch_pass3", None, "bt709_concat", None, None,
            [("final_video", 0, f"{job_rel}/pass3_final_full.mp4")],
        )

    # Stage 4 Audit
    aud_json, aud_png = _find_audit_json(job_dir)
    if aud_json is not None and "stitch_pass2" in upstream_outputs:
        aud_outs = [("audit_json", 0, f"{job_rel}/checks/{aud_json.name}")]
        if aud_png is not None:
            aud_outs.append(("audit_png", 0, f"{job_rel}/checks/{aud_png.name}"))
        rid = _record_run("audit", "audit", None, "audio_audit_sheet", None, None, aud_outs)
        runner.insert_audit_metric(con, rid, runner.parse_audit_summary(aud_json))

    con.commit()
    return {
        "project_id": project_id,
        "project_slug": project_slug,
        "track_slug": track_slug,
        "performer_slug": performer_slug,
        "n_windows": len(all_windows),
        "prompts": prompt_counts,
        "imported_runs": imported_runs,
    }
