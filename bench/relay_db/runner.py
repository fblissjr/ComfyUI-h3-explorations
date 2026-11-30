"""Write-once DAG executor, Pass-2 seam guardrail, A/B seed reroll/keep/reject, and Stage 4 audit."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from . import RECIPE_VERSION, dag, db

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import h3_kinematic_cover as kc  # noqa: E402


def parse_audit_summary(audit_json_path: Path) -> dict[str, Any]:
    """Extract typed KPI scalars from `audio_audit_sheet.py` JSON output."""
    data = json.loads(Path(audit_json_path).read_text(encoding="utf-8"))
    arms = data.get("arms") or []
    if not arms:
        return {}
    s = arms[0].get("summary") or {}
    nat = s.get("naturalness") or {}
    stereo = nat.get("stereo") or {}
    mr = s.get("melody_rhythm") or {}
    bd = s.get("band_delta_vs_ref_b_db") or {}
    return {
        "duration_s": s.get("duration_s"),
        "rms_db": s.get("rms_db"),
        "peak_dbfs": s.get("peak_dbfs"),
        "hf_cliff_hz": s.get("hf_cliff_hz"),
        "lead_in_ratio_db": s.get("lead_in_ratio_db"),
        "lr_full": (stereo.get("full") or {}).get("lr_r"),
        "lr_vocal": (stereo.get("vocal_300_3500") or {}).get("lr_r"),
        "cpp_db_med": nat.get("cpp_db_med"),
        "flatness_1_4k_med": nat.get("flatness_1_4k_med"),
        "crest_db": nat.get("crest_db"),
        "chroma_lift": mr.get("chroma_lift"),
        "onset_r_0": mr.get("onset_r_0"),
        "delta_lt120_db": bd.get("lt120"),
        "delta_1k_3k_db": bd.get("1k_3k"),
    }


def insert_audit_metric(con: sqlite3.Connection, run_id: int, metrics: dict[str, Any]) -> None:
    con.execute(
        "INSERT OR REPLACE INTO audit_metric ("
        "run_id, duration_s, rms_db, peak_dbfs, hf_cliff_hz, lead_in_ratio_db, "
        "lr_full, lr_vocal, cpp_db_med, flatness_1_4k_med, crest_db, "
        "chroma_lift, onset_r_0, delta_lt120_db, delta_1k_3k_db"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            int(run_id),
            metrics.get("duration_s"),
            metrics.get("rms_db"),
            metrics.get("peak_dbfs"),
            metrics.get("hf_cliff_hz"),
            metrics.get("lead_in_ratio_db"),
            metrics.get("lr_full"),
            metrics.get("lr_vocal"),
            metrics.get("cpp_db_med"),
            metrics.get("flatness_1_4k_med"),
            metrics.get("crest_db"),
            metrics.get("chroma_lift"),
            metrics.get("onset_r_0"),
            metrics.get("delta_lt120_db"),
            metrics.get("delta_1k_3k_db"),
        ),
    )


def insert_seam_metrics(
    con: sqlite3.Connection,
    run_id: int,
    seams: list[dict[str, Any]],
    rem800: int,
) -> None:
    for idx, sm in enumerate(seams):
        from_w = idx
        to_w = idx + 1
        label = str(sm.get("seam") or "")
        if "->" in label:
            parts = label.split("->", 1)
            try:
                from_w = int(parts[0].lstrip("wW"))
                to_w = int(parts[1].lstrip("wW"))
            except ValueError:
                pass
        con.execute(
            "INSERT INTO seam_metric "
            "(run_id, seam_idx, from_window, to_window, overlap_corr, prev_ov_rms_db, curr_ov_rms_db, rem800) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                int(run_id),
                idx,
                from_w,
                to_w,
                float(sm["overlap_corr"]),
                float(sm["prev_ov_rms_db"]),
                float(sm["curr_ov_rms_db"]),
                int(rem800),
            ),
        )


def check_seam_guardrail(
    con: sqlite3.Connection,
    project_id: int,
    *,
    min_seam_corr: float = 0.98,
) -> tuple[bool, list[str]]:
    """Verify standing `stitch_pass2` seams meet `overlap_corr >= min_seam_corr` and `rem800 == 0`."""
    st = con.execute(
        "SELECT id FROM run_standing WHERE project_id = ? AND stage = 'stitch_pass2' AND window_idx IS NULL",
        (int(project_id),),
    ).fetchone()
    if st is None:
        return False, ["no standing stitch_pass2 run found"]
    rows = con.execute(
        "SELECT seam_idx, from_window, to_window, overlap_corr, rem800 "
        "FROM seam_metric WHERE run_id = ? ORDER BY seam_idx",
        (int(st["id"]),),
    ).fetchall()
    problems: list[str] = []
    for r in rows:
        if float(r["overlap_corr"]) < float(min_seam_corr):
            problems.append(
                f"seam w{r['from_window']:02d}->w{r['to_window']:02d} "
                f"overlap_corr={r['overlap_corr']:.4f} < {min_seam_corr:.4f}"
            )
        if int(r["rem800"]) != 0:
            problems.append(
                f"seam w{r['from_window']:02d}->w{r['to_window']:02d} rem800={r['rem800']} != 0"
            )

    # Real-waveform QA when rendered FLAC/WAV outputs exist on disk (catching RMS decay, phase collapse, 1-3k spikes).
    out_row = con.execute(
        "SELECT location_id FROM run_output WHERE run_id = ? AND role = 'master_audio'",
        (int(st["id"]),),
    ).fetchone()
    if out_row is not None:
        master_p = db.resolve_location(con, int(out_row["location_id"]))
        if master_p.is_file() and master_p.stat().st_size >= 4:
            with master_p.open("rb") as f:
                hdr = f.read(4)
            if hdr in (b"fLaC", b"RIFF"):
                win_rows = con.execute(
                    "SELECT location_id FROM run_input WHERE run_id = ? AND role = 'window_audio' ORDER BY ord",
                    (int(st["id"]),),
                ).fetchall()
                win_flacs = [db.resolve_location(con, int(wr["location_id"])) for wr in win_rows]
                perf_a1 = con.execute(
                    "SELECT pr.location_id FROM project p JOIN performer_ref pr ON pr.performer_id = p.performer_id "
                    "WHERE p.id = ? AND pr.role = 'ref_audio_1' ORDER BY pr.ord LIMIT 1",
                    (int(project_id),),
                ).fetchone()
                ref1_p = db.resolve_location(con, int(perf_a1["location_id"])) if perf_a1 is not None else None
                if win_flacs and all(p.is_file() for p in win_flacs):
                    _, _, qa_probs = kc.evaluate_cover_audio_qa(
                        win_flacs, master_p, ref_audio_1_wav=ref1_p
                    )
                    problems.extend(qa_probs)

    return len(problems) == 0, problems


def _promote_standing(
    con: sqlite3.Connection,
    project_id: int,
    stage: str,
    window_idx: int | None,
    run_id: int,
) -> None:
    if window_idx is None:
        con.execute(
            "UPDATE run SET is_standing = 0 WHERE project_id = ? AND stage = ? AND window_idx IS NULL AND is_standing = 1",
            (int(project_id), stage),
        )
    else:
        con.execute(
            "UPDATE run SET is_standing = 0 WHERE project_id = ? AND stage = ? AND window_idx = ? AND is_standing = 1",
            (int(project_id), stage, int(window_idx)),
        )
    con.execute("UPDATE run SET status = 'done', is_standing = 1 WHERE id = ?", (int(run_id),))


def reroll_seed(
    con: sqlite3.Connection,
    project_id: int,
    stage: str,
    window_idx: int,
    seed: int,
    *,
    reason: str = "",
) -> dict[str, Any]:
    if stage not in ("pass1", "pass2", "pass3"):
        raise db.Refused(f"reroll stage must be pass1/pass2/pass3, got {stage!r}")
    row = con.execute(
        "SELECT COALESCE(MAX(ord), 0) FROM window_seed WHERE project_id = ? AND window_idx = ? AND stage = ?",
        (int(project_id), int(window_idx), stage),
    ).fetchone()
    next_ord = int(row[0]) + 1
    con.execute(
        "INSERT INTO window_seed (project_id, window_idx, stage, ord, seed, reason, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (int(project_id), int(window_idx), stage, next_ord, int(seed), reason or None, db.utc_now()),
    )
    con.commit()
    affected = dag.blast_radius(con, int(project_id), stage, int(window_idx))
    return {"stage": stage, "window_idx": int(window_idx), "seed": int(seed), "ord": next_ord, "blast_radius": affected}


def keep_run(con: sqlite3.Connection, run_id: int) -> dict[str, Any]:
    row = con.execute("SELECT * FROM run WHERE id = ?", (int(run_id),)).fetchone()
    if row is None:
        raise db.Refused(f"run_id={run_id} not found")
    if row["status"] not in ("done", "rejected"):
        raise db.Refused(f"cannot promote run_id={run_id} with status={row['status']!r}")
    project_id = int(row["project_id"])
    stage = str(row["stage"])
    wi = row["window_idx"]
    with con:
        _promote_standing(con, project_id, stage, wi, int(run_id))
        if stage in ("pass1", "pass2", "pass3") and wi is not None:
            wi_i = int(wi)
            project = con.execute("SELECT * FROM project WHERE id = ?", (project_id,)).fetchone()
            if row["seed"] is not None and dag.effective_seed(con, project, wi_i, stage) != int(row["seed"]):
                ord_row = con.execute(
                    "SELECT COALESCE(MAX(ord), 0) FROM window_seed WHERE project_id = ? AND window_idx = ? AND stage = ?",
                    (project_id, wi_i, stage),
                ).fetchone()
                con.execute(
                    "INSERT INTO window_seed (project_id, window_idx, stage, ord, seed, reason, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (project_id, wi_i, stage, int(ord_row[0]) + 1, int(row["seed"]), f"keep run #{run_id}", db.utc_now()),
                )
            if row["prompt_rev_id"] is not None:
                kept_pr = con.execute(
                    "SELECT body, sha256 FROM prompt_rev WHERE id = ?", (int(row["prompt_rev_id"]),)
                ).fetchone()
                cur_pr = con.execute(
                    "SELECT rev, sha256 FROM prompt_standing WHERE project_id = ? AND window_idx = ? AND stage = ?",
                    (project_id, wi_i, stage),
                ).fetchone()
                if kept_pr is not None and (cur_pr is None or cur_pr["sha256"] != kept_pr["sha256"]):
                    next_rev = 1 if cur_pr is None else int(cur_pr["rev"]) + 1
                    con.execute(
                        "INSERT INTO prompt_rev (project_id, window_idx, stage, rev, body, sha256, note, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (project_id, wi_i, stage, next_rev, kept_pr["body"], kept_pr["sha256"],
                         f"keep run #{run_id}", db.utc_now()),
                    )
    affected = dag.blast_radius(con, project_id, stage, wi)
    return {
        "run_id": int(run_id),
        "project_id": project_id,
        "stage": stage,
        "window_idx": wi,
        "blast_radius": affected,
    }


def reject_run(con: sqlite3.Connection, run_id: int) -> dict[str, Any]:
    row = con.execute("SELECT * FROM run WHERE id = ?", (int(run_id),)).fetchone()
    if row is None:
        raise db.Refused(f"run_id={run_id} not found")
    with con:
        con.execute("UPDATE run SET status = 'rejected', is_standing = 0 WHERE id = ?", (int(run_id),))
    return {"run_id": int(run_id), "status": "rejected"}


def _pass2_backend_flags(backend: str) -> tuple[bool, str]:
    if backend == "base28":
        return False, "fp8"
    if backend == "base28_fvc_fp8":
        return True, "fp8"
    if backend == "base28_fvc_int4":
        return True, "int4"
    if backend == "base28_fvc_bf16":
        return True, "bf16"
    raise db.Refused(f"unsupported pass2_backend {backend!r}")


def _preflight_graph(graph: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
    subprocess.check_call([sys.executable, str(db.REPO / "bench/preflight_graph.py"), str(out_path)])


def _post_free(url: str) -> None:
    data = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/free", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def _build_stage_graph(
    con: sqlite3.Connection,
    project: sqlite3.Row,
    track: sqlite3.Row,
    window_row: sqlite3.Row,
    prompt_body: str,
    stage: str,
    run_tag: str,
    seed: int,
    backend: str,
    inputs_by_role: dict[str, list[int]],
) -> dict[str, Any]:
    proj_rel = str(project["output_relpath"])
    ref_images = [db.comfy_ref(con, lid) for lid in inputs_by_role["picture"]]
    wi = int(window_row["window_idx"])
    track_ctx = int(track["context_frames"])
    is_chained = track_ctx > 0

    if stage == "pass1":
        prev_ids = inputs_by_role.get("prev_video_latent", []) if is_chained else []
        p1_audio_id = inputs_by_role["full_mix"][0] if is_chained else inputs_by_role["window_mix"][0]
        p1_start_s = float(window_row["start_s"]) if is_chained else 0.0
        return kc.build_pass1_kinematic_video_graph(
            ref_images=ref_images,
            freeze_audio_rel=db.comfy_ref(con, p1_audio_id),
            prompt=prompt_body,
            filename_prefix=f"{proj_rel}/raw/{run_tag}_w{wi:02d}_pass1",
            width=int(project["width"]),
            height=int(project["height"]),
            length=int(window_row["end_frame"]) - int(window_row["start_frame"]),
            steps=int(project["steps"]),
            seed=int(seed),
            start_seconds=p1_start_s,
            context_frames=track_ctx,
            previous_video_latent_rel=db.comfy_ref(con, prev_ids[0]) if prev_ids else None,
            save_video_latent_prefix=f"{proj_rel}/raw/{run_tag}_w{wi:02d}_pass1_video",
            encode_full_track=is_chained,
            use_pika=(backend == "pika6"),
        )

    if stage == "pass2":
        use_fvc, prec = _pass2_backend_flags(backend)
        ref2_ids = inputs_by_role.get("ref_audio_2", [])
        prev_ids = inputs_by_role.get("prev_audio_latent", []) if is_chained else []
        use_router = len(ref2_ids) > 0
        ref2_rel: str | None = None
        if use_router:
            ref2_rel = db.comfy_ref(con, ref2_ids[0])
            if is_chained and int(window_row["new_start_frame"]) > int(window_row["start_frame"]):
                open_cand = db.resolve_location(con, ref2_ids[0]).parent / "target_voc_open_32k.wav"
                if open_cand.is_file():
                    rname, rrel = db.normalize_to_root(open_cand, ("share_output", "share_input"))
                    ref2_rel = f"{rrel} [output]" if rname == "share_output" else rrel
        return kc.build_pass2_ref_audio_2_cover_graph(
            ref_images=ref_images,
            ref_audio_1=db.comfy_ref(con, inputs_by_role["ref_audio_1"][0]),
            ref_audio_2=ref2_rel,
            frozen_video_rel=None,
            frozen_video_latent_rel=db.comfy_ref(con, inputs_by_role["frozen_video_latent"][0]),
            prompt=prompt_body,
            filename_prefix=f"{proj_rel}/raw/{run_tag}_w{wi:02d}_pass2",
            width=int(project["width"]),
            height=int(project["height"]),
            length=int(window_row["end_frame"]) - int(window_row["start_frame"]),
            steps=int(project["steps"]),
            seed=int(seed),
            use_router=use_router,
            split_block=int(project["split_block"]),
            melody_gain_early=float(project["melody_gain_early"]),
            melody_gain_late=float(project["melody_gain_late"]),
            timbre_gain_early=float(project["timbre_gain_early"]),
            timbre_gain_late=float(project["timbre_gain_late"]),
            melody_end_percent=float(project["melody_end_percent"]),
            melody_clean_level=float(project["melody_clean_level"]),
            previous_audio_latent_rel=db.comfy_ref(con, prev_ids[0]) if prev_ids else None,
            context_audio_steps=int(track["context_audio_steps"]) if (is_chained and wi > 0) else 0,
            save_audio_latent_prefix=f"{proj_rel}/raw/{run_tag}_w{wi:02d}_pass2_audio",
            use_frozen_video_cache=use_fvc,
            cache_precision=prec,
            cache_refresh_every=int(project["pass2_cache_refresh_every"]),
        )

    if stage == "pass3":
        prev_ids = inputs_by_role.get("prev_video_latent", []) if is_chained else []
        if is_chained:
            win0_sf = int(
                con.execute(
                    "SELECT COALESCE(MIN(start_frame), 0) FROM track_window WHERE track_id = ?",
                    (int(track["id"]),),
                ).fetchone()[0]
            )
            p3_audio_id = inputs_by_role["master_audio"][0]
            p3_start_s = round((int(window_row["start_frame"]) - win0_sf) / kc.VIDEO_FPS, 4)
        else:
            p3_audio_id = inputs_by_role["window_audio"][0]
            p3_start_s = 0.0
        return kc.build_pass3_final_video_graph(
            ref_images=ref_images,
            pass2_audio_rel=db.comfy_ref(con, p3_audio_id),
            prompt=prompt_body,
            filename_prefix=f"{proj_rel}/raw/{run_tag}_w{wi:02d}_pass3",
            width=int(project["width"]),
            height=int(project["height"]),
            length=int(window_row["end_frame"]) - int(window_row["start_frame"]),
            steps=int(project["steps"]),
            seed=int(seed),
            start_seconds=p3_start_s,
            context_frames=track_ctx,
            previous_video_latent_rel=db.comfy_ref(con, prev_ids[0]) if prev_ids else None,
            save_video_latent_prefix=f"{proj_rel}/raw/{run_tag}_w{wi:02d}_pass3_video",
            encode_full_track=is_chained,
            use_pika=(backend == "pika6"),
        )

    raise db.Refused(f"no ComfyUI graph for stage {stage!r}")


def _check_proof_clobber(
    con: sqlite3.Connection,
    project_id: int,
    *,
    proof: bool,
    force_proof: bool,
) -> None:
    if not proof or force_proof:
        return
    st2 = con.execute(
        "SELECT id FROM run_standing WHERE project_id = ? AND stage = 'stitch_pass2' AND window_idx IS NULL",
        (int(project_id),),
    ).fetchone()
    if st2 is None:
        return
    n_in = int(
        con.execute(
            "SELECT COUNT(*) FROM run_input WHERE run_id = ? AND role = 'window_audio'",
            (int(st2["id"]),),
        ).fetchone()[0]
    )
    if n_in > 2:
        raise db.Refused(
            f"project already has a full standing stitch_pass2 covering {n_in} windows; "
            "pass --force-proof to overwrite with a 2-window proof"
        )


def execute_project(
    con: sqlite3.Connection,
    project_id: int,
    *,
    until: str = "all",
    proof: bool = False,
    force_proof: bool = False,
    windows: list[int] | None = None,
    only_stages: set[str] | None = None,
    dry_run: bool = False,
    min_seam_corr: float = 0.98,
    ignore_seam_guard: bool = False,
    audit_roformer: bool = True,
    url: str = kc.DEFAULT_URL,
) -> dict[str, Any]:
    """Execute all stale/pending nodes in topological order with write-once outputs and seam guardrails."""
    executed: list[str] = []
    skipped: list[str] = []
    out_root = db.root_path("share_output")

    while True:
        plan = dag.plan_project(con, project_id, until=until, proof=proof, windows=windows)
        if only_stages == {"audit"}:
            st2 = next((n for n in plan if n.stage == "stitch_pass2"), None)
            if st2 is None or st2.status != "done":
                raise db.Refused("audit requires an up-to-date standing stitch_pass2 run first")
            todo = [n for n in plan if n.stage == "audit" and n.status in ("stale", "pending")]
        else:
            blocked = [n for n in plan if n.status == "blocked"]
            if blocked:
                raise db.Refused(f"cannot run: {blocked[0].node_id} is blocked ({blocked[0].reason})")
            todo = [
                n for n in plan
                if n.status in ("stale", "pending")
                and n.stage != "prepare"
                and (only_stages is None or n.stage in only_stages)
            ]

        if not todo:
            break

        if any(n.stage in ("stitch_pass2", "pass3", "stitch_pass3", "audit") for n in todo):
            _check_proof_clobber(con, project_id, proof=proof, force_proof=force_proof)

        # In dry-run mode, inspect and preflight any ready nodes once and return without mutating DB.
        if dry_run:
            ctx = dag._load_project_context(con, project_id)
            project = ctx["project"]
            track = ctx["track"]
            proj_dir = out_root / str(project["output_relpath"])
            st2_in_todo = any(n.stage == "stitch_pass2" for n in todo)
            for node in todo:
                if (
                    node.stage in ("pass3", "stitch_pass3")
                    and "stitch_pass2" in node.deps
                    and not ignore_seam_guard
                    and not st2_in_todo
                ):
                    ok, probs = check_seam_guardrail(con, project_id, min_seam_corr=min_seam_corr)
                    if not ok:
                        raise db.Refused("Pass-2 seam guardrail halted before Pass 3: " + "; ".join(probs))
                if node.stage in ("pass1", "pass2", "pass3") and node.input_hash is not None:
                    by_role: dict[str, list[int]] = {}
                    for role, _, lid, _, _ in node.upstream_inputs:
                        by_role.setdefault(role, []).append(lid)
                    prompt_body = str(ctx["prompts"][(int(node.window_idx), node.stage)]["body"])
                    g = _build_stage_graph(
                        con, project, track, ctx["windows"][int(node.window_idx)],
                        prompt_body, node.stage, "dryrun", int(node.seed), node.backend, by_role,
                    )
                    _preflight_graph(g, proj_dir / "graphs" / f"dryrun_{node.node_id.replace(':', '_')}.json")
                executed.append(node.node_id)
            return {"dry_run": True, "planned_to_run": executed, "cached": [n.node_id for n in plan if n.status == "done"]}

        node = todo[0]
        if node.input_hash is None:
            raise db.Refused(f"node {node.node_id} has unresolved upstream dependency ({node.reason})")

        if node.stage in ("pass3", "stitch_pass3") and "stitch_pass2" in node.deps and not ignore_seam_guard:
            ok, probs = check_seam_guardrail(con, project_id, min_seam_corr=min_seam_corr)
            if not ok:
                raise db.Refused("Pass-2 seam guardrail halted before Pass 3: " + "; ".join(probs))

        ctx = dag._load_project_context(con, project_id)
        project = ctx["project"]
        track = ctx["track"]
        proj_rel = str(project["output_relpath"])
        proj_dir = out_root / proj_rel
        runs_dir = proj_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)

        cur = con.execute(
            "INSERT INTO run ("
            "project_id, stage, window_idx, input_hash, recipe_version, backend, seed, "
            "prompt_rev_id, status, is_standing, git_sha, started_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'running', 0, ?, ?)",
            (
                int(project_id),
                node.stage,
                node.window_idx,
                node.input_hash,
                RECIPE_VERSION,
                node.backend,
                node.seed,
                node.prompt_rev_id,
                db.git_head_sha(),
                db.utc_now(),
            ),
        )
        run_id = int(cur.lastrowid)
        for role, ord_, lid, aid, _ in node.upstream_inputs:
            con.execute(
                "INSERT INTO run_input (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, ?, ?, ?)",
                (run_id, role, ord_, lid, aid),
            )
        con.commit()

        by_role: dict[str, list[int]] = {}
        for role, _, lid, _, _ in node.upstream_inputs:
            by_role.setdefault(role, []).append(lid)

        run_tag = f"r{run_id:04d}"
        t0 = time.time()
        comfy_pid: str | None = None
        try:
            outputs: list[tuple[str, int, str]] = []  # (role, ord, relpath_under_share_output)
            if node.stage in ("pass1", "pass2", "pass3"):
                wi = int(node.window_idx)
                prompt_body = str(ctx["prompts"][(wi, node.stage)]["body"])
                g = _build_stage_graph(
                    con, project, track, ctx["windows"][wi],
                    prompt_body, node.stage, run_tag, int(node.seed), node.backend, by_role,
                )
                _preflight_graph(g, proj_dir / "graphs" / f"{run_tag}_w{wi:02d}_{node.stage}.json")
                comfy_pid, hist, elapsed = kc.queue_and_wait(g, url=url)

                if node.stage == "pass1":
                    vinfo = hist["outputs"]["92_vhs"]["gifs"][0]
                    src_mp4 = out_root / vinfo.get("subfolder", "") / vinfo["filename"]
                    linfo = hist["outputs"]["93_savev"]["latents"][0]
                    src_lat = out_root / linfo.get("subfolder", "") / linfo["filename"]
                    rel_mp4 = f"{proj_rel}/runs/{run_tag}_w{wi:02d}_pass1_kinematic.mp4"
                    rel_lat = f"{proj_rel}/runs/{run_tag}_w{wi:02d}_pass1_video.latent"
                    shutil.copy2(src_mp4, out_root / rel_mp4)
                    shutil.copy2(src_lat, out_root / rel_lat)
                    outputs = [("video", 0, rel_mp4), ("video_latent", 0, rel_lat)]
                elif node.stage == "pass2":
                    ainfo = hist["outputs"]["96_save"]["audio"][0]
                    src_flac = out_root / ainfo.get("subfolder", "") / ainfo["filename"]
                    linfo = hist["outputs"]["97_savea"]["latents"][0]
                    src_lat = out_root / linfo.get("subfolder", "") / linfo["filename"]
                    rel_flac = f"{proj_rel}/runs/{run_tag}_w{wi:02d}_pass2_cover.flac"
                    rel_lat = f"{proj_rel}/runs/{run_tag}_w{wi:02d}_pass2_audio.latent"
                    shutil.copy2(src_flac, out_root / rel_flac)
                    shutil.copy2(src_lat, out_root / rel_lat)
                    outputs = [("audio", 0, rel_flac), ("audio_latent", 0, rel_lat)]
                else:  # pass3
                    vinfo = hist["outputs"]["92_vhs"]["gifs"][0]
                    src_mp4 = out_root / vinfo.get("subfolder", "") / vinfo["filename"]
                    linfo = hist["outputs"]["93_savev"]["latents"][0]
                    src_lat = out_root / linfo.get("subfolder", "") / linfo["filename"]
                    rel_mp4 = f"{proj_rel}/runs/{run_tag}_w{wi:02d}_pass3_final.mp4"
                    rel_lat = f"{proj_rel}/runs/{run_tag}_w{wi:02d}_pass3_video.latent"
                    shutil.copy2(src_mp4, out_root / rel_mp4)
                    shutil.copy2(src_lat, out_root / rel_lat)
                    outputs = [("video", 0, rel_mp4), ("video_latent", 0, rel_lat)]

            elif node.stage == "stitch_pass2":
                flacs = [db.resolve_location(con, lid) for lid in by_role["window_audio"]]
                keep_list = dag._keep_frames_param(con, int(track["id"]), list(range(len(flacs))))
                rel_master = f"{proj_rel}/runs/{run_tag}_stitch_pass2_master.flac"
                st_meta = kc.stitch_pass2_audio(
                    flacs,
                    out_root / rel_master,
                    context_frames=int(track["context_frames"]),
                    keep_frames_list=keep_list,
                )
                elapsed = time.time() - t0
                outputs = [("master_audio", 0, rel_master)]
                insert_seam_metrics(con, run_id, st_meta["seams"], int(st_meta["rem800"]))

            elif node.stage == "stitch_pass3":
                mp4s = [db.resolve_location(con, lid) for lid in by_role["window_video"]]
                keep_list = dag._keep_frames_param(con, int(track["id"]), list(range(len(mp4s))))
                master_a = db.resolve_location(con, by_role["master_audio"][0])
                rel_vid = f"{proj_rel}/runs/{run_tag}_stitch_pass3_final.mp4"
                kc.stitch_pass3_video(
                    mp4s,
                    master_a,
                    out_root / rel_vid,
                    context_frames=int(track["context_frames"]),
                    keep_frames_list=keep_list,
                )
                elapsed = time.time() - t0
                outputs = [("final_video", 0, rel_vid)]

            elif node.stage == "audit":
                _post_free(url)
                master_a = db.resolve_location(con, by_role["master_audio"][0])
                full_mix = db.resolve_location(con, by_role["full_mix"][0])
                full_voc = db.resolve_location(con, by_role["full_voc"][0])
                ref_b = db.resolve_location(con, by_role["ref_audio_1"][0]) if by_role.get("ref_audio_1") else None

                rel_json = f"{proj_rel}/runs/{run_tag}_audit.json"
                rel_png = f"{proj_rel}/runs/{run_tag}_audit.png"
                cmd = [
                    sys.executable, str(db.REPO / "bench/audio_audit_sheet.py"),
                    "--arms", f"cover={master_a}",
                    "--target-ref", str(full_mix),
                    "--target-vocal-ref", str(full_voc),
                    "--out-json", str(out_root / rel_json),
                    "--out-png", str(out_root / rel_png),
                ]
                if ref_b is not None:
                    cmd += ["--target-b-ref", str(ref_b)]
                outputs = [("audit_json", 0, rel_json), ("audit_png", 0, rel_png)]

                if audit_roformer:
                    import torch
                    from scipy.io import wavfile
                    import h3_stem_sep as stem_sep

                    rel_voc = f"{proj_rel}/runs/{run_tag}_audit_voc_44k.wav"
                    roformer_dev = "cuda" if torch.cuda.is_available() else "cpu"

                    def _sep_to_wav(src_audio: Path, dst_wav: Path, tag: str) -> None:
                        tmp_44 = runs_dir / f"{run_tag}_{tag}_tmp_44k.wav"
                        try:
                            subprocess.check_call([
                                "ffmpeg", "-y", "-v", "error", "-i", str(src_audio),
                                "-ac", "2", "-ar", "44100", "-c:a", "pcm_f32le", str(tmp_44),
                            ])
                            _, w44 = wavfile.read(str(tmp_44))
                            voc_44, _ = stem_sep.separate_vocals_roformer(
                                torch.from_numpy(w44.astype("float32").T), device=roformer_dev,
                            )
                            wavfile.write(str(dst_wav), 44100, voc_44.cpu().numpy().T.astype("float32"))
                        finally:
                            if tmp_44.exists():
                                tmp_44.unlink()

                    _sep_to_wav(master_a, out_root / rel_voc, "cover")
                    cmd += ["--arm-vocals", f"cover={out_root / rel_voc}"]
                    outputs.append(("audit_vocal", 0, rel_voc))
                    if str(track["prep_mode"]) != "roformer_vocal":
                        rel_tgt_voc = f"{proj_rel}/runs/{run_tag}_audit_target_voc_44k.wav"
                        _sep_to_wav(full_mix, out_root / rel_tgt_voc, "target")
                        idx_tv = cmd.index("--target-vocal-ref")
                        cmd[idx_tv + 1] = str(out_root / rel_tgt_voc)
                        outputs.append(("audit_target_vocal", 0, rel_tgt_voc))

                subprocess.check_call(cmd)
                elapsed = time.time() - t0
                insert_audit_metric(con, run_id, parse_audit_summary(out_root / rel_json))

            else:
                raise db.Refused(f"cannot execute stage {node.stage!r}")

            for role, ord_, rel in outputs:
                lid, aid, _ = db.register_file(con, "share_output", rel)
                con.execute(
                    "INSERT INTO run_output (run_id, role, ord, location_id, artifact_id) VALUES (?, ?, ?, ?, ?)",
                    (run_id, role, ord_, lid, aid),
                )
            _promote_standing(con, int(project_id), node.stage, node.window_idx, run_id)
            con.execute(
                "UPDATE run SET comfy_prompt_id = ?, elapsed_s = ?, finished_at = ? WHERE id = ?",
                (comfy_pid, round(float(elapsed), 3), db.utc_now(), run_id),
            )
            con.commit()
            executed.append(node.node_id)
        except Exception as exc:
            con.execute(
                "UPDATE run SET status = 'failed', is_standing = 0, error_text = ?, finished_at = ? WHERE id = ?",
                (str(exc), db.utc_now(), run_id),
            )
            con.commit()
            raise

    final_plan = dag.plan_project(con, project_id, until=until, proof=proof, windows=windows)
    skipped = [n.node_id for n in final_plan if n.status == "done" and n.node_id not in executed]
    return {"dry_run": False, "executed": executed, "cached": skipped}
