"""Content-addressed DAG planner, blast-radius calculator, and Mermaid/DOT/JSON exporter."""
from __future__ import annotations

import json
import sqlite3
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from . import RECIPE_VERSION, db

STAGE_ORDER = ("prepare", "pass1", "pass2", "stitch_pass2", "pass3", "stitch_pass3", "audit")
UNTIL_CHOICES = (*STAGE_ORDER, "all")


@dataclass(frozen=True)
class NodeSpec:
    node_id: str
    stage: str
    window_idx: int | None
    deps: tuple[str, ...]
    input_hash: str | None
    status: str  # done | stale | pending | blocked
    reason: str
    standing_run_id: int | None
    backend: str
    seed: int | None
    prompt_rev_id: int | None
    upstream_inputs: tuple[tuple[str, int, int, int, str], ...] = field(default_factory=tuple)
    # Each entry of upstream_inputs: (role, ord, location_id, artifact_id, sha256)


def compute_input_hash(
    stage: str,
    window_idx: int | None,
    params: dict[str, Any],
    input_hashes: list[tuple[str, int, str]],
    *,
    recipe_version: int = RECIPE_VERSION,
) -> str:
    """Canonical SHA-256 over semantic inputs only (excludes git_sha, run_id, timestamps, host paths)."""
    payload = {
        "recipe_version": int(recipe_version),
        "stage": str(stage),
        "window_idx": None if window_idx is None else int(window_idx),
        "params": params,
        "inputs": sorted([[str(role), int(ord_), str(sha)] for role, ord_, sha in input_hashes]),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return db.sha256_bytes(raw)


def effective_seed(
    con: sqlite3.Connection,
    project: sqlite3.Row,
    window_idx: int,
    stage: str,
) -> int:
    row = con.execute(
        "SELECT seed FROM window_seed_standing WHERE project_id = ? AND window_idx = ? AND stage = ?",
        (project["id"], int(window_idx), stage),
    ).fetchone()
    if row is not None:
        return int(row["seed"])
    return int(project["base_seed"]) + int(window_idx)


def _loc_info(con: sqlite3.Connection, location_id: int) -> tuple[int, int, str]:
    row = con.execute(
        "SELECT l.id, l.artifact_id, a.sha256 FROM location l "
        "JOIN artifact a ON a.id = l.artifact_id WHERE l.id = ?",
        (int(location_id),),
    ).fetchone()
    if row is None:
        raise db.Refused(f"location_id={location_id} missing or unhashed")
    return int(row["id"]), int(row["artifact_id"]), str(row["sha256"])


def _run_outputs_map(con: sqlite3.Connection, run_id: int) -> dict[str, tuple[int, int, str]]:
    rows = con.execute(
        "SELECT ro.role, ro.location_id, ro.artifact_id, a.sha256 "
        "FROM run_output ro JOIN artifact a ON a.id = ro.artifact_id "
        "WHERE ro.run_id = ? ORDER BY ro.role, ro.ord",
        (int(run_id),),
    ).fetchall()
    return {str(r["role"]): (int(r["location_id"]), int(r["artifact_id"]), str(r["sha256"])) for r in rows}


def _standing_run(
    con: sqlite3.Connection,
    project_id: int,
    stage: str,
    window_idx: int | None,
) -> sqlite3.Row | None:
    if window_idx is None:
        return con.execute(
            "SELECT * FROM run_standing WHERE project_id = ? AND stage = ? AND window_idx IS NULL",
            (int(project_id), stage),
        ).fetchone()
    return con.execute(
        "SELECT * FROM run_standing WHERE project_id = ? AND stage = ? AND window_idx = ?",
        (int(project_id), stage, int(window_idx)),
    ).fetchone()


def _explain_staleness(
    standing: sqlite3.Row,
    *,
    backend: str,
    seed: int | None,
    prompt_rev_id: int | None,
) -> str:
    if str(standing["backend"]) != str(backend):
        return f"backend changed ({standing['backend']} -> {backend})"
    if seed is not None and standing["seed"] is not None and int(standing["seed"]) != int(seed):
        return f"seed changed ({standing['seed']} -> {seed})"
    if prompt_rev_id is not None and standing["prompt_rev_id"] != prompt_rev_id:
        return f"prompt changed (rev_id {standing['prompt_rev_id']} -> {prompt_rev_id})"
    if int(standing["recipe_version"]) != RECIPE_VERSION:
        return f"recipe version changed ({standing['recipe_version']} -> {RECIPE_VERSION})"
    return "upstream input or parameter changed"


def _effective_steps(backend: str, project_steps: int) -> int:
    return 6 if backend == "pika6" else int(project_steps)


def _keep_frames_param(
    con: sqlite3.Connection,
    track_id: int,
    selected_windows: list[int],
) -> list[int] | None:
    """Return per-window `keep_frames` list only when any selected window trims tail pad frames."""
    wrows = {
        int(r["window_idx"]): r
        for r in con.execute(
            "SELECT window_idx, start_frame, end_frame, keep_frames FROM track_window WHERE track_id = ?",
            (int(track_id),),
        ).fetchall()
    }
    pairs = [_window_render_and_keep(wrows[wi]) for wi in selected_windows if wi in wrows]
    if any(kf != rf for rf, kf in pairs):
        return [kf for _, kf in pairs]
    return None


def _window_render_and_keep(w: sqlite3.Row | dict[str, Any]) -> tuple[int, int]:
    """Return `(render_frames, keep_frames)` for a `track_window` row or mapping."""
    rf = int(w["end_frame"]) - int(w["start_frame"])
    kf_raw = w.get("keep_frames") if isinstance(w, dict) else (w["keep_frames"] if "keep_frames" in w.keys() else None)
    kf = int(kf_raw) if kf_raw is not None else rf
    return rf, kf


def build_node_params_and_inputs(
    con: sqlite3.Connection,
    project: sqlite3.Row,
    track: sqlite3.Row,
    stage: str,
    window_idx: int | None,
    *,
    window_row: sqlite3.Row | None,
    prompt_row: sqlite3.Row | None,
    seed: int | None,
    backend: str,
    perf_pics: list[tuple[int, int, str]],
    perf_audio1: tuple[int, int, str] | None,
    upstream_outputs: dict[str, dict[str, tuple[int, int, str]]],
    selected_windows: list[int],
) -> tuple[dict[str, Any], list[tuple[str, int, int, int, str]]]:
    """Assemble semantic params dict and ordered `(role, ord, loc_id, art_id, sha)` inputs for one node."""
    inputs: list[tuple[str, int, int, int, str]] = []
    is_chained = int(track["context_frames"]) > 0
    if stage == "pass1":
        assert window_row is not None and prompt_row is not None
        for ord_, (lid, aid, sha) in enumerate(perf_pics):
            inputs.append(("picture", ord_, lid, aid, sha))
        if is_chained:
            fmix = _loc_info(con, int(track["full_mix_location_id"]))
            inputs.append(("full_mix", 0, *fmix))
            if int(window_idx or 0) > 0:
                prev_out = upstream_outputs[f"w{int(window_idx) - 1:02d}:pass1"]["video_latent"]
                inputs.append(("prev_video_latent", 0, *prev_out))
            p1_start_s = float(window_row["start_s"])
        else:
            wmix = _loc_info(con, int(window_row["mix_location_id"]))
            inputs.append(("window_mix", 0, *wmix))
            p1_start_s = 0.0
        params = {
            "width": int(project["width"]),
            "height": int(project["height"]),
            "window_frames": _window_render_and_keep(window_row)[0],
            "context_frames": int(track["context_frames"]),
            "backend": backend,
            "steps": _effective_steps(backend, int(project["steps"])),
            "seed": int(seed),
            "start_s": p1_start_s,
            "prompt_sha256": str(prompt_row["sha256"]),
        }
        return params, inputs

    if stage == "pass2":
        assert window_row is not None and prompt_row is not None
        for ord_, (lid, aid, sha) in enumerate(perf_pics):
            inputs.append(("picture", ord_, lid, aid, sha))
        if perf_audio1 is None:
            raise db.Refused("performer is missing ref_audio_1")
        inputs.append(("ref_audio_1", 0, *perf_audio1))
        is_inst = bool(window_row["is_instrumental"])
        use_router = not is_inst
        if use_router:
            wvoc = _loc_info(con, int(window_row["voc_location_id"]))
            inputs.append(("ref_audio_2", 0, *wvoc))
        vlat = upstream_outputs[f"w{int(window_idx):02d}:pass1"]["video_latent"]
        inputs.append(("frozen_video_latent", 0, *vlat))
        if is_chained and int(window_idx or 0) > 0:
            prev_a = upstream_outputs[f"w{int(window_idx) - 1:02d}:pass2"]["audio_latent"]
            inputs.append(("prev_audio_latent", 0, *prev_a))
        params = {
            "width": int(project["width"]),
            "height": int(project["height"]),
            "window_frames": _window_render_and_keep(window_row)[0],
            "context_audio_steps": int(track["context_audio_steps"]),
            "backend": backend,
            "cache_refresh_every": int(project["pass2_cache_refresh_every"]) if backend != "base28" else 0,
            "steps": int(project["steps"]),
            "seed": int(seed),
            "is_instrumental": is_inst,
            "use_router": use_router,
            "split_block": int(project["split_block"]),
            "melody_gain_early": float(project["melody_gain_early"]),
            "melody_gain_late": float(project["melody_gain_late"]),
            "timbre_gain_early": float(project["timbre_gain_early"]),
            "timbre_gain_late": float(project["timbre_gain_late"]),
            "melody_end_percent": float(project["melody_end_percent"]),
            "melody_clean_level": float(project["melody_clean_level"]),
            "prompt_sha256": str(prompt_row["sha256"]),
        }
        return params, inputs

    if stage == "stitch_pass2":
        for ord_, wi in enumerate(selected_windows):
            aud = upstream_outputs[f"w{wi:02d}:pass2"]["audio"]
            inputs.append(("window_audio", ord_, *aud))
        params: dict[str, Any] = {
            "context_frames": int(track["context_frames"]),
            "xfade_ms": 200.0,
            "windows": list(selected_windows),
        }
        keep_list = _keep_frames_param(con, int(track["id"]), selected_windows)
        if keep_list is not None:
            params["keep_frames"] = keep_list
        return params, inputs

    if stage == "pass3":
        assert window_row is not None and prompt_row is not None
        for ord_, (lid, aid, sha) in enumerate(perf_pics):
            inputs.append(("picture", ord_, lid, aid, sha))
        if is_chained:
            master_a = upstream_outputs["stitch_pass2"]["master_audio"]
            inputs.append(("master_audio", 0, *master_a))
            if int(window_idx or 0) > 0:
                prev_v = upstream_outputs[f"w{int(window_idx) - 1:02d}:pass3"]["video_latent"]
                inputs.append(("prev_video_latent", 0, *prev_v))
            p3_start_s = float(window_row["start_s"])
        else:
            waud = upstream_outputs[f"w{int(window_idx):02d}:pass2"]["audio"]
            inputs.append(("window_audio", 0, *waud))
            p3_start_s = 0.0
        params = {
            "width": int(project["width"]),
            "height": int(project["height"]),
            "window_frames": _window_render_and_keep(window_row)[0],
            "context_frames": int(track["context_frames"]),
            "backend": backend,
            "steps": _effective_steps(backend, int(project["steps"])),
            "seed": int(seed),
            "start_s": p3_start_s,
            "prompt_sha256": str(prompt_row["sha256"]),
        }
        return params, inputs

    if stage == "stitch_pass3":
        master_a = upstream_outputs["stitch_pass2"]["master_audio"]
        inputs.append(("master_audio", 0, *master_a))
        for ord_, wi in enumerate(selected_windows):
            vid = upstream_outputs[f"w{wi:02d}:pass3"]["video"]
            inputs.append(("window_video", ord_, *vid))
        params = {
            "context_frames": int(track["context_frames"]),
            "crf": 19,
            "windows": list(selected_windows),
        }
        keep_list = _keep_frames_param(con, int(track["id"]), selected_windows)
        if keep_list is not None:
            params["keep_frames"] = keep_list
        return params, inputs

    if stage == "audit":
        master_a = upstream_outputs["stitch_pass2"]["master_audio"]
        inputs.append(("master_audio", 0, *master_a))
        inputs.append(("full_mix", 0, *_loc_info(con, int(track["full_mix_location_id"]))))
        inputs.append(("full_voc", 0, *_loc_info(con, int(track["full_voc_location_id"]))))
        if perf_audio1 is not None:
            inputs.append(("ref_audio_1", 0, *perf_audio1))
        params = {"prep_mode": str(track["prep_mode"])}
        return params, inputs

    raise db.Refused(f"unsupported stage {stage!r}")


def _load_project_context(con: sqlite3.Connection, project_id: int) -> dict[str, Any]:
    project = con.execute("SELECT * FROM project WHERE id = ?", (int(project_id),)).fetchone()
    if project is None:
        raise db.Refused(f"project_id={project_id} not found")
    track = con.execute("SELECT * FROM source_track WHERE id = ?", (project["track_id"],)).fetchone()
    windows = {
        int(r["window_idx"]): r
        for r in con.execute(
            "SELECT * FROM track_window WHERE track_id = ? ORDER BY window_idx",
            (track["id"],),
        ).fetchall()
    }
    perf_pics: list[tuple[int, int, str]] = []
    perf_audio1: tuple[int, int, str] | None = None
    for r in con.execute(
        "SELECT pr.role, pr.location_id, pr.artifact_id, a.sha256 "
        "FROM performer_ref pr JOIN artifact a ON a.id = pr.artifact_id "
        "WHERE pr.performer_id = ? ORDER BY pr.role, pr.ord",
        (project["performer_id"],),
    ).fetchall():
        tup = (int(r["location_id"]), int(r["artifact_id"]), str(r["sha256"]))
        if r["role"] == "picture":
            perf_pics.append(tup)
        elif r["role"] == "ref_audio_1" and perf_audio1 is None:
            perf_audio1 = tup
    prompts: dict[tuple[int, str], sqlite3.Row] = {}
    for r in con.execute("SELECT * FROM prompt_standing WHERE project_id = ?", (project["id"],)).fetchall():
        prompts[(int(r["window_idx"]), str(r["stage"]))] = r
    return {
        "project": project,
        "track": track,
        "windows": windows,
        "perf_pics": perf_pics,
        "perf_audio1": perf_audio1,
        "prompts": prompts,
    }


def plan_project(
    con: sqlite3.Connection,
    project_id: int,
    *,
    until: str = "all",
    proof: bool = False,
    windows: list[int] | None = None,
) -> list[NodeSpec]:
    """Compute topologically ordered DAG plan with exact cache-hit / stale / pending / blocked status."""
    if until not in UNTIL_CHOICES:
        raise db.Refused(f"until must be one of {UNTIL_CHOICES}, got {until!r}")
    ctx = _load_project_context(con, project_id)
    project = ctx["project"]
    track = ctx["track"]
    win_map: dict[int, sqlite3.Row] = ctx["windows"]
    n_win = len(win_map)

    max_stage_idx = len(STAGE_ORDER) - 1 if until == "all" else STAGE_ORDER.index(until)

    if proof:
        selected = [i for i in (0, 1) if i < n_win]
    elif windows is not None:
        selected = sorted(set(int(w) for w in windows))
        for wi in selected:
            if wi not in win_map:
                raise db.Refused(f"window {wi} out of range 0..{n_win - 1}")
    else:
        selected = list(range(n_win))

    eval_windows = list(range(max(selected) + 1)) if selected else []
    selected_set = set(selected)
    is_contiguous_prefix = bool(selected) and selected == list(range(len(selected)))

    nodes: list[NodeSpec] = []
    node_status: dict[str, str] = {}
    upstream_outputs: dict[str, dict[str, tuple[int, int, str]]] = {}

    # Stage 0: prepare
    prep_ready = (
        track["n_windows"] is not None
        and n_win > 0
        and track["full_mix_location_id"] is not None
        and track["full_voc_location_id"] is not None
    )
    prep_status = "done" if prep_ready else "pending"
    nodes.append(
        NodeSpec(
            node_id="prepare",
            stage="prepare",
            window_idx=None,
            deps=(),
            input_hash=None,
            status=prep_status,
            reason="prepared" if prep_ready else "track not prepared",
            standing_run_id=None,
            backend=str(track["prep_mode"]),
            seed=None,
            prompt_rev_id=None,
        )
    )
    node_status["prepare"] = prep_status
    if max_stage_idx == 0:
        return nodes

    def _eval_node(
        node_id: str,
        stage: str,
        wi: int | None,
        deps: tuple[str, ...],
        backend: str,
        seed: int | None,
        prompt_row: sqlite3.Row | None,
        needs_prompt: bool,
    ) -> NodeSpec:
        standing = _standing_run(con, int(project["id"]), stage, wi)
        standing_id = int(standing["id"]) if standing is not None else None
        prompt_rev_id = int(prompt_row["id"]) if prompt_row is not None else None

        if needs_prompt and prompt_row is None:
            spec = NodeSpec(
                node_id=node_id,
                stage=stage,
                window_idx=wi,
                deps=deps,
                input_hash=None,
                status="blocked",
                reason="missing standing prompt",
                standing_run_id=standing_id,
                backend=backend,
                seed=seed,
                prompt_rev_id=None,
            )
            node_status[node_id] = "blocked"
            return spec

        bad_deps = [d for d in deps if node_status.get(d) != "done"]
        if bad_deps:
            st = "stale" if standing is not None else "pending"
            spec = NodeSpec(
                node_id=node_id,
                stage=stage,
                window_idx=wi,
                deps=deps,
                input_hash=None,
                status=st,
                reason=f"upstream {bad_deps[0]} {node_status.get(bad_deps[0], 'pending')}",
                standing_run_id=standing_id,
                backend=backend,
                seed=seed,
                prompt_rev_id=prompt_rev_id,
            )
            node_status[node_id] = st
            return spec

        params, up_inputs = build_node_params_and_inputs(
            con,
            project,
            track,
            stage,
            wi,
            window_row=win_map[wi] if wi is not None else None,
            prompt_row=prompt_row,
            seed=seed,
            backend=backend,
            perf_pics=ctx["perf_pics"],
            perf_audio1=ctx["perf_audio1"],
            upstream_outputs=upstream_outputs,
            selected_windows=selected,
        )
        ihash = compute_input_hash(
            stage,
            wi,
            params,
            [(role, ord_, sha) for role, ord_, _, _, sha in up_inputs],
        )
        if standing is not None and str(standing["input_hash"]) == ihash:
            outs = _run_outputs_map(con, int(standing["id"]))
            upstream_outputs[node_id] = outs
            spec = NodeSpec(
                node_id=node_id,
                stage=stage,
                window_idx=wi,
                deps=deps,
                input_hash=ihash,
                status="done",
                reason="cache hit",
                standing_run_id=standing_id,
                backend=backend,
                seed=seed,
                prompt_rev_id=prompt_rev_id,
                upstream_inputs=tuple(up_inputs),
            )
            node_status[node_id] = "done"
            return spec

        if standing is not None:
            reason = _explain_staleness(standing, backend=backend, seed=seed, prompt_rev_id=prompt_rev_id)
            st = "stale"
        else:
            reason = "no standing run"
            st = "pending"
        spec = NodeSpec(
            node_id=node_id,
            stage=stage,
            window_idx=wi,
            deps=deps,
            input_hash=ihash,
            status=st,
            reason=reason,
            standing_run_id=standing_id,
            backend=backend,
            seed=seed,
            prompt_rev_id=prompt_rev_id,
            upstream_inputs=tuple(up_inputs),
        )
        node_status[node_id] = st
        return spec

    is_chained = int(track["context_frames"]) > 0
    # Pass 1 (evaluate full prefix when chained so w{wi-1} standing outputs resolve)
    if max_stage_idx >= 1:
        p1_eval = eval_windows if is_chained else selected
        for wi in p1_eval:
            deps = ("prepare",) if (wi == 0 or not is_chained) else ("prepare", f"w{wi - 1:02d}:pass1")
            spec = _eval_node(
                f"w{wi:02d}:pass1",
                "pass1",
                wi,
                deps,
                str(project["pass1_backend"]),
                effective_seed(con, project, wi, "pass1"),
                ctx["prompts"].get((wi, "pass1")),
                needs_prompt=True,
            )
            if wi in selected_set:
                nodes.append(spec)

    # Pass 2
    if max_stage_idx >= 2:
        p2_eval = eval_windows if is_chained else selected
        for wi in p2_eval:
            deps = (f"w{wi:02d}:pass1",) if (wi == 0 or not is_chained) else (f"w{wi:02d}:pass1", f"w{wi - 1:02d}:pass2")
            spec = _eval_node(
                f"w{wi:02d}:pass2",
                "pass2",
                wi,
                deps,
                str(project["pass2_backend"]),
                effective_seed(con, project, wi, "pass2"),
                ctx["prompts"].get((wi, "pass2")),
                needs_prompt=True,
            )
            if wi in selected_set:
                nodes.append(spec)

    # Stitch Pass 2 (only when selected windows form a contiguous prefix starting at 0)
    if max_stage_idx >= 3 and is_contiguous_prefix:
        deps = tuple(f"w{wi:02d}:pass2" for wi in selected)
        nodes.append(
            _eval_node(
                "stitch_pass2",
                "stitch_pass2",
                None,
                deps,
                "hann_200ms" if is_chained else "phrase_concat",
                None,
                None,
                needs_prompt=False,
            )
        )
    elif max_stage_idx >= 4 and selected and not is_contiguous_prefix:
        st2 = _standing_run(con, int(project["id"]), "stitch_pass2", None)
        if st2 is not None:
            upstream_outputs["stitch_pass2"] = _run_outputs_map(con, int(st2["id"]))
            node_status["stitch_pass2"] = "done"

    # Pass 3
    if max_stage_idx >= 4:
        p3_eval = eval_windows if is_chained else selected
        for wi in p3_eval:
            if not is_chained:
                deps = (f"w{wi:02d}:pass2",)
            elif wi == 0:
                deps = ("stitch_pass2",)
            else:
                deps = ("stitch_pass2", f"w{wi - 1:02d}:pass3")
            spec = _eval_node(
                f"w{wi:02d}:pass3",
                "pass3",
                wi,
                deps,
                str(project["pass3_backend"]),
                effective_seed(con, project, wi, "pass3"),
                ctx["prompts"].get((wi, "pass3")),
                needs_prompt=True,
            )
            if wi in selected_set:
                nodes.append(spec)

    # Stitch Pass 3
    if max_stage_idx >= 5 and is_contiguous_prefix:
        deps = ("stitch_pass2", *(f"w{wi:02d}:pass3" for wi in selected))
        nodes.append(
            _eval_node("stitch_pass3", "stitch_pass3", None, deps, "bt709_concat", None, None, needs_prompt=False)
        )

    # Stage 4: Audit
    if max_stage_idx >= 6 and is_contiguous_prefix:
        nodes.append(
            _eval_node("audit", "audit", None, ("stitch_pass2",), "audio_audit_sheet", None, None, needs_prompt=False)
        )

    return nodes


def blast_radius(
    con: sqlite3.Connection,
    project_id: int,
    stage: str,
    window_idx: int | None,
) -> list[str]:
    """Return ordered downstream node IDs invalidated by changing `(stage, window_idx)`."""
    nodes = plan_project(con, project_id, until="all")
    target_id = stage if window_idx is None else f"w{int(window_idx):02d}:{stage}"
    children: dict[str, list[str]] = {n.node_id: [] for n in nodes}
    for n in nodes:
        for dep in n.deps:
            if dep in children:
                children[dep].append(n.node_id)
    if target_id not in children:
        return []
    seen: set[str] = {target_id}
    q: deque[str] = deque([target_id])
    while q:
        cur = q.popleft()
        for ch in children.get(cur, ()):
            if ch not in seen:
                seen.add(ch)
                q.append(ch)
    return [n.node_id for n in nodes if n.node_id in seen]


def _safe_id(node_id: str) -> str:
    return node_id.replace(":", "_").replace("-", "_")


def export_graph(nodes: list[NodeSpec], fmt: str = "mermaid") -> str:
    """Export a planned DAG as Mermaid (`flowchart LR`), Graphviz DOT, or JSON."""
    if fmt == "json":
        payload = {
            "nodes": [
                {
                    "id": n.node_id,
                    "stage": n.stage,
                    "window_idx": n.window_idx,
                    "status": n.status,
                    "reason": n.reason,
                    "backend": n.backend,
                    "seed": n.seed,
                    "standing_run_id": n.standing_run_id,
                    "input_hash": n.input_hash,
                }
                for n in nodes
            ],
            "edges": [{"from": dep, "to": n.node_id} for n in nodes for dep in n.deps],
        }
        return json.dumps(payload, indent=2) + "\n"

    if fmt == "dot":
        colors = {"done": "#22c55e", "stale": "#f59e0b", "pending": "#64748b", "blocked": "#ef4444"}
        lines = ["digraph relay_dag {", "  rankdir=LR;", '  node [shape=box, style="rounded,filled", fontname="monospace"];']
        for n in nodes:
            col = colors.get(n.status, "#94a3b8")
            lbl = f"{n.node_id}\\n[{n.status}]"
            lines.append(f'  "{_safe_id(n.node_id)}" [label="{lbl}", fillcolor="{col}", fontcolor="white"];')
        for n in nodes:
            for dep in n.deps:
                lines.append(f'  "{_safe_id(dep)}" -> "{_safe_id(n.node_id)}";')
        lines.append("}")
        return "\n".join(lines) + "\n"

    if fmt == "mermaid":
        lines = [
            "flowchart LR",
            "    classDef done fill:#14432a,stroke:#34d399,color:#f8fafc",
            "    classDef stale fill:#7c2d12,stroke:#fb923c,stroke-width:2px,color:#ffedd5",
            "    classDef pending fill:#1e293b,stroke:#94a3b8,color:#e2e8f0",
            "    classDef blocked fill:#7f1d1d,stroke:#f87171,stroke-width:2px,color:#fee2e2",
        ]
        by_stage: dict[str, list[NodeSpec]] = {}
        for n in nodes:
            by_stage.setdefault(n.stage, []).append(n)
        for st in STAGE_ORDER:
            group = by_stage.get(st)
            if not group:
                continue
            lines.append(f'    subgraph SG_{st}["{st}"]')
            for n in group:
                sid = _safe_id(n.node_id)
                lines.append(f'        {sid}["{n.node_id} ({n.status})"]:::{n.status}')
            lines.append("    end")
        for n in nodes:
            for dep in n.deps:
                lines.append(f"    {_safe_id(dep)} --> {_safe_id(n.node_id)}")
        return "\n".join(lines) + "\n"

    raise db.Refused(f"unsupported graph format {fmt!r}; expected 'mermaid', 'dot', or 'json'")
