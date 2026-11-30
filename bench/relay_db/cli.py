"""Command-line interface for the SQLite-backed 3-Pass Cross-Modal AV Relay DAG."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import dag, db, importer, prompts, runner

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import h3_kinematic_cover as kc  # noqa: E402


def _read_text_or_at_file(val: str) -> str:
    if val.startswith("@"):
        return Path(val[1:]).expanduser().read_text(encoding="utf-8").strip()
    return val.strip()


def _parse_mute_spans(raw_spans: list[str] | None) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for item in raw_spans or []:
        if ":" not in item:
            raise db.Refused(f"invalid --mute-voc span {item!r}; expected START:END seconds")
        a, b = item.split(":", 1)
        fa, fb = float(a), float(b)
        if fb <= fa:
            raise db.Refused(f"invalid --mute-voc span {item!r}; end must exceed start")
        out.append((fa, fb))
    return out


def _project_id_by_slug(con: sqlite3.Connection, slug: str) -> int:
    row = con.execute("SELECT id FROM project WHERE slug = ?", (slug,)).fetchone()
    if row is None:
        raise db.Refused(f"project {slug!r} not found")
    return int(row["id"])


def cmd_init(args: argparse.Namespace) -> int:
    con = db.connect(args.db, create=True)
    ver = con.execute("PRAGMA user_version").fetchone()[0]
    con.close()
    print(f"READY relay database at {args.db} (schema v{ver})")
    return 0


def cmd_register_track(args: argparse.Namespace) -> int:
    con = db.connect(args.db, create=True)
    try:
        if con.execute("SELECT 1 FROM source_track WHERE slug = ?", (args.slug,)).fetchone():
            raise db.Refused(f"source_track {args.slug!r} already exists")
        src_path = Path(args.source_audio).expanduser().resolve()
        src_root, src_rel = db.normalize_to_root(src_path)
        src_lid, src_aid, _ = db.register_file(con, src_root, src_rel, src_path)

        out_root = db.root_path("share_output")
        out_rel = (args.out_relpath or f"Video/h3_relay/tracks/{args.slug}").strip("/")
        out_dir = out_root / out_rel
        mute_spans = _parse_mute_spans(args.mute_voc)
        win_spans = kc._parse_window_spans(args.window_spans)

        plan = kc.prepare_song_track(
            src_path,
            out_dir,
            None,
            segments_spec=args.segments,
            window_frames=args.window_frames,
            context_frames=args.context_frames,
            window_spans=win_spans,
            target_rms_db=args.target_rms_db,
            peak_cap=args.peak_cap,
            max_gain_db=args.max_gain_db,
            instrumental_thresh=args.instrumental_thresh,
            fade_ms=args.fade_ms,
            device=args.device,
            prep_mode=args.prep_mode,
            mute_voc_spans=mute_spans or None,
        )

        fmix_lid, _, _ = db.register_file(con, "share_output", f"{out_rel}/full_mix_32k.wav")
        fvoc_lid, _, _ = db.register_file(con, "share_output", f"{out_rel}/full_voc_32k.wav")
        now = db.utc_now()
        cur = con.execute(
            "INSERT INTO source_track ("
            "slug, source_location_id, source_artifact_id, prep_mode, "
            "window_frames, context_frames, stride_frames, context_audio_steps, "
            "target_rms_db, peak_cap, max_gain_db, instrumental_thresh, fade_ms, "
            "n_windows, total_frames, total_samples_32k, rem800, "
            "global_mix_gain_db, global_voc_gain_db, full_mix_location_id, full_voc_location_id, "
            "output_relpath, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                args.slug, src_lid, src_aid, args.prep_mode,
                int(plan["window_frames"]), int(plan["context_frames"]),
                int(plan["stride_frames"]), int(plan["context_audio_steps"]),
                float(args.target_rms_db), float(args.peak_cap), float(args.max_gain_db),
                float(args.instrumental_thresh), float(args.fade_ms),
                int(plan["n_windows"]), int(plan["total_frames"]),
                int(plan["total_samples_32k"]), int(plan["rem800"]),
                float(plan["global_mix_gain_db"]), float(plan["global_voc_gain_db"]),
                fmix_lid, fvoc_lid, out_rel, now,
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
        for a, b in mute_spans:
            con.execute(
                "INSERT INTO track_edit (track_id, ord, kind, start_s, end_s) VALUES (?, ?, 'mute_voc', ?, ?)",
                (track_id, ord_i, a, b),
            )
            ord_i += 1

        for w in plan["windows"]:
            wi = int(w["index"])
            wname = str(w["name"])
            mlid, _, _ = db.register_file(con, "share_output", f"{out_rel}/windows/{wname}/target_mix_32k.wav")
            vlid, _, _ = db.register_file(con, "share_output", f"{out_rel}/windows/{wname}/target_voc_32k.wav")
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
                    float(w["voc_active_frac"]), 1 if w["is_instrumental"] else 0,
                    mlid, vlid,
                ),
            )
        con.commit()
        print(
            f"REGISTERED track={args.slug} id={track_id} mode={args.prep_mode} "
            f"windows={plan['n_windows']} total_frames={plan['total_frames']} rem800={plan['rem800']}"
        )
        return 0
    finally:
        con.close()


def cmd_register_performer(args: argparse.Namespace) -> int:
    con = db.connect(args.db, create=True)
    try:
        if con.execute("SELECT 1 FROM performer WHERE slug = ?", (args.slug,)).fetchone():
            raise db.Refused(f"performer {args.slug!r} already exists")
        now = db.utc_now()
        cur = con.execute(
            "INSERT INTO performer (slug, subject_def, stage_def, style_preamble, soundscape, audio1_desc, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                args.slug,
                _read_text_or_at_file(args.subject_def),
                _read_text_or_at_file(args.stage_def),
                _read_text_or_at_file(args.style_preamble),
                _read_text_or_at_file(args.soundscape),
                _read_text_or_at_file(args.audio1_desc),
                now,
            ),
        )
        perf_id = int(cur.lastrowid)
        a1_root, a1_rel = db.normalize_to_root(args.ref_audio)
        a1_lid, a1_aid, _ = db.register_file(con, a1_root, a1_rel)
        con.execute(
            "INSERT INTO performer_ref (performer_id, role, ord, location_id, artifact_id) "
            "VALUES (?, 'ref_audio_1', 0, ?, ?)",
            (perf_id, a1_lid, a1_aid),
        )
        for ord_, img in enumerate(args.ref_images):
            ir, irel = db.normalize_to_root(img)
            ilid, iaid, _ = db.register_file(con, ir, irel)
            con.execute(
                "INSERT INTO performer_ref (performer_id, role, ord, location_id, artifact_id) "
                "VALUES (?, 'picture', ?, ?, ?)",
                (perf_id, ord_, ilid, iaid),
            )
        con.commit()
        print(f"REGISTERED performer={args.slug} id={perf_id} pictures={len(args.ref_images)}")
        return 0
    finally:
        con.close()


def cmd_create_project(args: argparse.Namespace) -> int:
    con = db.connect(args.db, create=True)
    try:
        tr = con.execute("SELECT id FROM source_track WHERE slug = ?", (args.track,)).fetchone()
        if tr is None:
            raise db.Refused(f"track {args.track!r} not found")
        pf = con.execute("SELECT id FROM performer WHERE slug = ?", (args.performer,)).fetchone()
        if pf is None:
            raise db.Refused(f"performer {args.performer!r} not found")
        out_rel = (args.out_relpath or f"Video/h3_relay/{args.slug}").strip("/")
        if con.execute("SELECT 1 FROM project WHERE slug = ?", (args.slug,)).fetchone():
            raise db.Refused(f"project {args.slug!r} already exists")
        if con.execute("SELECT 1 FROM project WHERE output_relpath = ?", (out_rel,)).fetchone():
            raise db.Refused(f"project output_relpath {out_rel!r} is already used by another project")
        cur = con.execute(
            "INSERT INTO project ("
            "slug, track_id, performer_id, width, height, base_seed, steps, "
            "pass1_backend, pass2_backend, pass2_cache_refresh_every, pass3_backend, "
            "split_block, melody_gain_early, melody_gain_late, timbre_gain_early, timbre_gain_late, "
            "melody_end_percent, melody_clean_level, output_relpath, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                args.slug, int(tr["id"]), int(pf["id"]),
                int(args.width), int(args.height), int(args.seed), int(args.steps),
                args.pass1_backend, args.pass2_backend, int(args.pass2_cache_refresh_every), args.pass3_backend,
                int(args.split_block), float(args.melody_gain_early), float(args.melody_gain_late),
                float(args.timbre_gain_early), float(args.timbre_gain_late),
                float(args.melody_end_percent), float(args.melody_clean_level),
                out_rel, db.utc_now(),
            ),
        )
        con.commit()
        print(
            f"CREATED project={args.slug} id={cur.lastrowid} track={args.track} performer={args.performer} "
            f"backends=({args.pass1_backend}, {args.pass2_backend}, {args.pass3_backend})"
        )
        return 0
    finally:
        con.close()


def cmd_compile_prompts(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        res = prompts.compile_project_prompts(
            con, pid, Path(args.lyrics_json),
            thresh_db=args.thresh_db, min_dur_s=args.min_bridge_s,
            include_video_lyrics=bool(args.include_video_lyrics),
            note=args.note,
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_import_prompts(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        res = prompts.import_prompts_json(con, pid, Path(args.prompts_json), note=args.note)
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_edit_prompt(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        if args.file:
            body = Path(args.file).read_text(encoding="utf-8").strip()
        elif args.text is not None:
            body = args.text.strip()
        else:
            raise db.Refused("provide either --file or --text")
        res = prompts.upsert_prompts(con, pid, [{"window_idx": args.window, args.stage: body}], note=args.note)
        affected = dag.blast_radius(con, pid, args.stage, args.window) if res["inserted"] else []
        print(json.dumps({**res, "blast_radius": affected}, indent=2))
        return 0
    finally:
        con.close()


def cmd_status(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        proj = con.execute("SELECT * FROM project WHERE id = ?", (pid,)).fetchone()
        tr = con.execute("SELECT * FROM source_track WHERE id = ?", (proj["track_id"],)).fetchone()
        pf = con.execute("SELECT * FROM performer WHERE id = ?", (proj["performer_id"],)).fetchone()
        plan = dag.plan_project(con, pid, until="all")
        by_id = {n.node_id: n for n in plan}
        n_win = int(tr["n_windows"] or 0)

        print(
            f"Project: {proj['slug']}  track={tr['slug']} ({n_win}w, {tr['window_frames']}f/{tr['context_frames']}f, {tr['prep_mode']})  "
            f"performer={pf['slug']}  backends=({proj['pass1_backend']}, {proj['pass2_backend']}, {proj['pass3_backend']})"
        )
        print(f"{'WIN':<6} {'PASS1':<12} {'PASS2':<12} {'PASS3':<12}")
        for wi in range(n_win):
            wname = f"w{wi:02d}"
            p1 = by_id.get(f"{wname}:pass1")
            p2 = by_id.get(f"{wname}:pass2")
            p3 = by_id.get(f"{wname}:pass3")
            def _fmt(n: dag.NodeSpec | None) -> str:
                if n is None:
                    return "-"
                rid = f"#r{n.standing_run_id}" if n.standing_run_id else ""
                return f"{n.status.upper()}{rid}"
            print(f"{wname:<6} {_fmt(p1):<12} {_fmt(p2):<12} {_fmt(p3):<12}")

        for st in ("stitch_pass2", "stitch_pass3", "audit"):
            n = by_id.get(st)
            if n:
                rid = f" (run #{n.standing_run_id})" if n.standing_run_id else ""
                print(f"{st:<14}: {n.status.upper()}{rid}  [{n.reason}]")

        st2 = by_id.get("stitch_pass2")
        if st2 and st2.standing_run_id:
            seams = con.execute(
                "SELECT overlap_corr, rem800 FROM seam_metric WHERE run_id = ? ORDER BY seam_idx",
                (st2.standing_run_id,),
            ).fetchall()
            if seams:
                min_c = min(float(r["overlap_corr"]) for r in seams)
                bad_rem = sum(1 for r in seams if int(r["rem800"]) != 0)
                print(f"Seams         : {len(seams)} seams, min_overlap_corr={min_c:.4f}, bad_rem800={bad_rem}")

        aud = by_id.get("audit")
        if aud and aud.standing_run_id:
            am = con.execute("SELECT * FROM audit_metric WHERE run_id = ?", (aud.standing_run_id,)).fetchone()
            if am:
                print(
                    f"Audit KPIs    : dur={am['duration_s']}s rms={am['rms_db']} dB peak={am['peak_dbfs']} dBFS "
                    f"hf_cliff={am['hf_cliff_hz']} Hz L/R={am['lr_full']}/{am['lr_vocal']} "
                    f"cpp={am['cpp_db_med']} flat={am['flatness_1_4k_med']}"
                )
        return 0
    finally:
        con.close()


def cmd_plan(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        nodes = dag.plan_project(con, pid, until=args.until, proof=args.proof, windows=args.windows)
        counts = {"done": 0, "stale": 0, "pending": 0, "blocked": 0}
        for n in nodes:
            counts[n.status] = counts.get(n.status, 0) + 1
            hshort = (n.input_hash or "-")[:10]
            print(f"{n.status.upper():<8} {n.node_id:<14} {n.backend:<16} hash={hshort:<10}  {n.reason}")
        print(
            f"\nSummary: {counts['done']} cached, {counts['stale']} stale, "
            f"{counts['pending']} pending, {counts['blocked']} blocked"
        )
        return 0
    finally:
        con.close()


def cmd_run(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        res = runner.execute_project(
            con, pid,
            until=args.until,
            proof=args.proof,
            force_proof=args.force_proof,
            windows=args.windows,
            dry_run=args.dry_run,
            min_seam_corr=args.min_seam_corr,
            ignore_seam_guard=args.ignore_seam_guard,
            url=args.url,
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_reroll(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        res = runner.reroll_seed(con, pid, args.stage, args.window, args.seed, reason=args.reason)
        if not args.no_run:
            run_res = runner.execute_project(con, pid, until="all", dry_run=args.dry_run, url=args.url)
            res["execution"] = run_res
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_keep(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        res = runner.keep_run(con, args.run_id)
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_reject(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        res = runner.reject_run(con, args.run_id)
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_audit(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        res = runner.execute_project(
            con, pid, until="all", only_stages={"audit"}, dry_run=args.dry_run, url=args.url
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_graph(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        pid = _project_id_by_slug(con, args.project)
        nodes = dag.plan_project(con, pid, until=args.until, proof=args.proof)
        out = dag.export_graph(nodes, fmt=args.format)
        if args.out:
            Path(args.out).write_text(out, encoding="utf-8")
            print(f"WROTE {args.out}")
        else:
            sys.stdout.write(out)
        return 0
    finally:
        con.close()


def cmd_import_job(args: argparse.Namespace) -> int:
    con = db.connect(args.db, create=True)
    try:
        res = importer.import_existing_job(
            con,
            job_dir=Path(args.job_dir),
            project_slug=args.project_slug,
            track_slug=args.track_slug,
            performer_slug=args.performer_slug,
            source_audio=Path(args.source_audio),
            ref_audio_1=Path(args.ref_audio),
            ref_images=[Path(p) for p in args.ref_images],
            prep_mode=args.prep_mode,
            pass1_backend=args.pass1_backend,
            pass2_backend=args.pass2_backend,
            pass3_backend=args.pass3_backend,
            base_seed=args.base_seed,
            width=args.width,
            height=args.height,
            steps=args.steps,
        )
        print(json.dumps(res, indent=2))
        return 0
    finally:
        con.close()


def cmd_verify_files(args: argparse.Namespace) -> int:
    con = db.connect(args.db)
    try:
        loc_ids: list[int] | None = None
        if args.project:
            pid = _project_id_by_slug(con, args.project)
            proj = con.execute("SELECT track_id, performer_id FROM project WHERE id = ?", (pid,)).fetchone()
            ids: set[int] = set()
            tr = con.execute(
                "SELECT source_location_id, full_mix_location_id, full_voc_location_id FROM source_track WHERE id = ?",
                (proj["track_id"],),
            ).fetchone()
            for col in ("source_location_id", "full_mix_location_id", "full_voc_location_id"):
                if tr[col] is not None:
                    ids.add(int(tr[col]))
            for r in con.execute("SELECT mix_location_id, voc_location_id FROM track_window WHERE track_id = ?", (proj["track_id"],)):
                ids.add(int(r["mix_location_id"]))
                ids.add(int(r["voc_location_id"]))
            for r in con.execute("SELECT location_id FROM performer_ref WHERE performer_id = ?", (proj["performer_id"],)):
                ids.add(int(r["location_id"]))
            for r in con.execute(
                "SELECT ro.location_id FROM run_output ro JOIN run rn ON rn.id = ro.run_id WHERE rn.project_id = ?",
                (pid,),
            ):
                ids.add(int(r["location_id"]))
            loc_ids = sorted(ids)
        res = db.verify_locations(con, location_ids=loc_ids, check_hash=args.hash)
        print(json.dumps(res, indent=2))
        return 0 if (not res["missing"] and not res["mismatch"]) else 1
    finally:
        con.close()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SQLite-backed 3-Pass Cross-Modal AV Relay DAG CLI")
    ap.add_argument("--db", type=Path, default=db.DEFAULT_DB, help="Path to SQLite database (default: data/relay.sqlite)")
    ap.add_argument("--url", default=kc.DEFAULT_URL, help="ComfyUI server URL")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="Initialize or migrate the relay SQLite database")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("register-track", help="Prepare and register a reusable source track (Stage 0)")
    p.add_argument("--slug", required=True)
    p.add_argument("--source-audio", required=True)
    p.add_argument("--prep-mode", choices=["roformer_vocal", "passthrough"], default="passthrough")
    p.add_argument("--segments", default=None)
    p.add_argument("--mute-voc", nargs="*", default=None, help="Output-timeline mute spans as START:END")
    p.add_argument("--window-spans", default=None, help="Comma-separated START:END seconds or JSON path for variable 3k phrase windows")
    p.add_argument("--window-frames", type=int, default=243)
    p.add_argument("--context-frames", type=int, default=0)
    p.add_argument("--target-rms-db", type=float, default=-17.0)
    p.add_argument("--peak-cap", type=float, default=0.95)
    p.add_argument("--max-gain-db", type=float, default=12.0)
    p.add_argument("--instrumental-thresh", type=float, default=0.08)
    p.add_argument("--fade-ms", type=float, default=20.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-relpath", default=None)
    p.set_defaults(func=cmd_register_track)

    p = sub.add_parser("register-performer", help="Register a reusable target performer profile")
    p.add_argument("--slug", required=True)
    p.add_argument("--ref-audio", required=True)
    p.add_argument("--ref-images", nargs="+", required=True)
    p.add_argument("--subject-def", required=True)
    p.add_argument("--stage-def", required=True)
    p.add_argument("--style-preamble", required=True)
    p.add_argument("--soundscape", required=True)
    p.add_argument("--audio1-desc", required=True)
    p.set_defaults(func=cmd_register_performer)

    p = sub.add_parser("create-project", help="Create a relay project pairing a track and performer")
    p.add_argument("--slug", required=True)
    p.add_argument("--track", required=True)
    p.add_argument("--performer", required=True)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--seed", type=int, default=910427311)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--pass1-backend", choices=["pika6", "base28"], default="base28")
    p.add_argument("--pass2-backend", choices=["base28", "base28_fvc_fp8", "base28_fvc_int4", "base28_fvc_bf16"], default="base28")
    p.add_argument("--pass2-cache-refresh-every", type=int, default=0)
    p.add_argument("--pass3-backend", choices=["pika6", "base28"], default="base28")
    p.add_argument("--split-block", type=int, default=38)
    p.add_argument("--melody-gain-early", type=float, default=1.6)
    p.add_argument("--melody-gain-late", type=float, default=0.0)
    p.add_argument("--timbre-gain-early", type=float, default=0.25)
    p.add_argument("--timbre-gain-late", type=float, default=2.5)
    p.add_argument("--melody-end-percent", type=float, default=0.40)
    p.add_argument("--melody-clean-level", type=float, default=1.0)
    p.add_argument("--out-relpath", default=None)
    p.set_defaults(func=cmd_create_project)

    p = sub.add_parser("compile-prompts", help="Compile Stage 0.5 prompts with silence-bridge detection")
    p.add_argument("--project", required=True)
    p.add_argument("--lyrics-json", required=True)
    p.add_argument("--thresh-db", type=float, default=-40.0)
    p.add_argument("--min-bridge-s", type=float, default=1.0)
    p.add_argument(
        "--include-video-lyrics",
        action="store_true",
        help="Also emit <|lyrics_start|><d>...</d><|lyrics_end|> on Pass 1/Pass 3 video passes (default: Pass 2 only)",
    )
    p.add_argument("--note", default="compiled")
    p.set_defaults(func=cmd_compile_prompts)

    p = sub.add_parser("import-prompts", help="Import per-window prompts JSON into append-only prompt_rev")
    p.add_argument("--project", required=True)
    p.add_argument("--prompts-json", required=True)
    p.add_argument("--note", default="imported")
    p.set_defaults(func=cmd_import_prompts)

    p = sub.add_parser("edit-prompt", help="Append a new prompt revision for one (window, stage)")
    p.add_argument("--project", required=True)
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--stage", choices=["pass1", "pass2", "pass3"], required=True)
    p.add_argument("--file", default=None)
    p.add_argument("--text", default=None)
    p.add_argument("--note", default="manual edit")
    p.set_defaults(func=cmd_edit_prompt)

    p = sub.add_parser("status", help="Show per-window matrix, seams, and audit KPIs")
    p.add_argument("--project", required=True)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("plan", help="Show topological DAG plan with cache hits and stale reasons")
    p.add_argument("--project", required=True)
    p.add_argument("--until", choices=list(dag.UNTIL_CHOICES), default="all")
    p.add_argument("--proof", action="store_true")
    p.add_argument("--windows", nargs="+", type=int, default=None)
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("run", help="Execute stale/pending DAG nodes with write-once storage and seam guardrails")
    p.add_argument("--project", required=True)
    p.add_argument("--until", choices=list(dag.UNTIL_CHOICES), default="all")
    p.add_argument("--proof", action="store_true")
    p.add_argument("--force-proof", action="store_true", help="Allow --proof even if a full-length standing stitch_pass2 already exists")
    p.add_argument("--windows", nargs="+", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--min-seam-corr", type=float, default=0.98)
    p.add_argument("--ignore-seam-guard", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("reroll", help="Override seed for one (window, stage) and show/execute blast radius")
    p.add_argument("--project", required=True)
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--stage", choices=["pass1", "pass2", "pass3"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--reason", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-run", action="store_true")
    p.set_defaults(func=cmd_reroll)

    p = sub.add_parser("keep", help="Promote an existing completed run to standing (instant A/B rollback)")
    p.add_argument("--run-id", type=int, required=True)
    p.set_defaults(func=cmd_keep)

    p = sub.add_parser("reject", help="Mark a run rejected (preserves history and bytes)")
    p.add_argument("--run-id", type=int, required=True)
    p.set_defaults(func=cmd_reject)

    p = sub.add_parser("audit", help="Run Stage 4 audio audit for a project")
    p.add_argument("--project", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("graph", help="Export the project DAG as Mermaid, DOT, or JSON")
    p.add_argument("--project", required=True)
    p.add_argument("--format", choices=["mermaid", "dot", "json"], default="mermaid")
    p.add_argument("--until", choices=list(dag.UNTIL_CHOICES), default="all")
    p.add_argument("--proof", action="store_true")
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_graph)

    p = sub.add_parser("import-job", help="Backfill an existing h3_kinematic_cover job folder into SQLite")
    p.add_argument("--job-dir", required=True)
    p.add_argument("--project-slug", required=True)
    p.add_argument("--track-slug", required=True)
    p.add_argument("--performer-slug", required=True)
    p.add_argument("--source-audio", required=True)
    p.add_argument("--ref-audio", required=True)
    p.add_argument("--ref-images", nargs="+", required=True)
    p.add_argument("--prep-mode", choices=["roformer_vocal", "passthrough"], default="passthrough")
    p.add_argument("--pass1-backend", choices=["pika6", "base28"], default="base28")
    p.add_argument("--pass2-backend", choices=["base28", "base28_fvc_fp8", "base28_fvc_int4", "base28_fvc_bf16"], default="base28")
    p.add_argument("--pass3-backend", choices=["pika6", "base28"], default="base28")
    p.add_argument("--base-seed", type=int, default=910427311)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--steps", type=int, default=28)
    p.set_defaults(func=cmd_import_job)

    p = sub.add_parser("verify-files", help="Check tracked file locations on disk (size and optional SHA-256)")
    p.add_argument("--project", default=None)
    p.add_argument("--hash", action="store_true")
    p.set_defaults(func=cmd_verify_files)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return int(args.func(args))
    except (db.Refused, sqlite3.IntegrityError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
