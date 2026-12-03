#!/usr/bin/env python3
"""Export compact 50x56 H3 DiT head-atlas JSON from untracked Sweep 1B-1D `.npz` arrays.

Reads full-softmax sweep archives in `data/head_atlas_2026-11-27/` (leading axis = `n_steps`:
3 on Sweep 1B/1D, 6 on Sweep 1C; trailing shape `(50, 56)`), builds per-pathway mean grids,
per-scene invariance grids, 8x8 cross-pathway correlations, dominant role map, multimodal
hubs (>= 3 cross-modal pathways in top 5%), and code-derived circuit presets from `steering/`.

Writes `data/head_atlas_2026-11-27/atlas_export.json` (untracked alongside its inputs) so the
Studio `/interpret` Head Atlas view can load it at 0 GB VRAM without touching raw `.npz` files.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

NUM_BLOCKS = 50
NUM_HEADS = 56
TOP5_COUNT = 140
ROLE_PATHWAYS: tuple[str, ...] = ("V->Txt", "V->RefImg", "V->Aud", "A->Vid", "A->Txt")
ROLE_NAMES: tuple[str, ...] = (*ROLE_PATHWAYS, "Self-Stream")
DEFAULT_ATLAS_DIR = REPO_ROOT / "data" / "head_atlas_2026-11-27"
DEFAULT_EXPORT_NAME = "atlas_export.json"
CONNECTOME_JSON_NAME = "cross_atlas_connectome_2800.json"

#: Sweep source files per campaign (each `sc_*` array has shape `(n_steps, 50, 56)`).
SWEEP_SCENES: dict[str, tuple[tuple[str, str], ...]] = {
    "1B": (
        ("r1_old_man_courtyard", "sweep1b_r1_old_man_courtyard.npz"),
        ("r2_woman_blonde_gallery", "sweep1b_r2_woman_blonde_gallery.npz"),
    ),
    "1C": (
        ("c2_s1_warehouse_speech", "sweep1c_c2_s1_warehouse_speech.npz"),
        ("c2_s2_biker_bar", "sweep1c_c2_s2_biker_bar.npz"),
        ("c2_s3_rain_footsteps", "sweep1c_c2_s3_rain_footsteps.npz"),
    ),
    "1D": (
        ("v2a_s1_closeup_speech", "sweep1d_v2a_s1_closeup_speech.npz"),
        ("v2a_s2_drummer_beat", "sweep1d_v2a_s2_drummer_beat.npz"),
        ("v2a_s3_two_speaker_lr", "sweep1d_v2a_s3_two_speaker_lr.npz"),
    ),
}

#: Ordered pathway definitions matching `analyze_4way_connectome.py`.
PATHWAY_SPECS: tuple[dict[str, str], ...] = (
    {
        "id": "V->Txt",
        "label": "Video -> Text",
        "sweep": "1D",
        "npz_key": "sc_txt_mass_mean",
        "record_file": "2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md",
        "doc": "docs/self_attention.md",
    },
    {
        "id": "V->RefImg",
        "label": "Video -> Reference Image",
        "sweep": "1B",
        "npz_key": "sc_ref_mass_mean",
        "record_file": "2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md",
        "doc": "docs/self_attention.md",
    },
    {
        "id": "V->Aud",
        "label": "Video -> Audio (Sound->Sight)",
        "sweep": "1D",
        "npz_key": "sc_aud_mass_mean",
        "record_file": "2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md",
        "doc": "docs/self_attention.md",
    },
    {
        "id": "V->Vid",
        "label": "Video -> Video (Self)",
        "sweep": "1D",
        "npz_key": "sc_vid_mass_mean",
        "record_file": "2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md",
        "doc": "docs/self_attention.md",
    },
    {
        "id": "A->Vid",
        "label": "Audio -> Video (Sight->Sound)",
        "sweep": "1C",
        "npz_key": "sc_vid_mass_mean",
        "record_file": "2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md",
        "doc": "docs/self_attention.md",
    },
    {
        "id": "A->Txt",
        "label": "Audio -> Text",
        "sweep": "1C",
        "npz_key": "sc_txt_mass_mean",
        "record_file": "2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md",
        "doc": "docs/self_attention.md",
    },
    {
        "id": "A->Aud",
        "label": "Audio -> Audio (Self)",
        "sweep": "1C",
        "npz_key": "sc_aud_mass_mean",
        "record_file": "2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md",
        "doc": "docs/self_attention.md",
    },
    {
        "id": "Stereo L<->R",
        "label": "Audio Stereo L<->R Cross",
        "sweep": "1C",
        "npz_key": "sc_aud_lr_cross_frac",
        "record_file": "2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md",
        "doc": "docs/self_attention.md",
    },
)


def _resolve_record_relpath(filename: str) -> str:
    """Resolve a dated record path relative to repo root (`data/results/records/` or `bench/results/`)."""
    for prefix in ("data/results/records", "bench/results"):
        cand = REPO_ROOT / prefix / filename
        if cand.is_file():
            return f"{prefix}/{filename}"
    return f"data/results/records/{filename}"


def canonical_presets() -> list[dict[str, Any]]:
    """Load canonical DiT head-circuit presets directly from the pack's steering code."""
    from _lib import bootstrap

    bootstrap(cpu=True)
    if str(REPO_ROOT) not in sys.path:
        sys.path.append(str(REPO_ROOT))
    from steering.hooks import DEFAULT_LIP_SYNC_HEADS
    from steering.live_policy import DEFAULT_CONTRAST_HEADS
    from steering.lse_surgery import DEFAULT_ARTIC_9_HEADS

    lip_sync = [(int(b), int(h)) for b, h in DEFAULT_LIP_SYNC_HEADS]
    artic_9 = [(int(b), int(h)) for b, h in DEFAULT_ARTIC_9_HEADS]
    bridge = sorted(set(lip_sync) & set(artic_9))
    contrast = [(int(b), int(h)) for b, h in DEFAULT_CONTRAST_HEADS]
    mover = [(45, 43)]

    return [
        {
            "id": "DEFAULT_LIP_SYNC_HEADS",
            "connectome_key": f"DEFAULT_LIP_SYNC_HEADS ({len(lip_sync)})",
            "label": f"Forward Lip-Sync ({len(lip_sync)}h, Q_aud->K_vid)",
            "source": "steering/hooks.py::DEFAULT_LIP_SYNC_HEADS",
            "record": _resolve_record_relpath("2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md"),
            "doc": "docs/self_attention.md",
            "heads": [[b, h] for b, h in lip_sync],
        },
        {
            "id": "ARTIC_9",
            "connectome_key": f"ARTIC_9 ({len(artic_9)})",
            "label": f"Reverse Articulation ARTIC_9 ({len(artic_9)}h, Q_vid->K_aud)",
            "source": "steering/lse_surgery.py::DEFAULT_ARTIC_9_HEADS",
            "record": _resolve_record_relpath("2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md"),
            "doc": "docs/self_attention.md",
            "heads": [[b, h] for b, h in artic_9],
        },
        {
            "id": "B23_H50_bridge",
            "connectome_key": f"B23_H50_bridge ({len(bridge)})",
            "label": f"Bidirectional Sync Hub ({len(bridge)}h)",
            "source": "steering/hooks.py::DEFAULT_LIP_SYNC_HEADS & steering/lse_surgery.py::DEFAULT_ARTIC_9_HEADS",
            "record": _resolve_record_relpath("2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md"),
            "doc": "docs/self_attention.md",
            "heads": [[b, h] for b, h in bridge],
        },
        {
            "id": "DEFAULT_CONTRAST_HEADS",
            "connectome_key": f"DEFAULT_CONTRAST_HEADS ({len(contrast)})",
            "label": f"Contrastive Self-Mask ({len(contrast)}h, Q_vid->K_txt)",
            "source": "steering/live_policy.py::DEFAULT_CONTRAST_HEADS",
            "record": _resolve_record_relpath("2026-11-27_self_mask_harvest_step_and_heads.md"),
            "doc": "docs/self_attention.md",
            "heads": [[b, h] for b, h in contrast],
        },
        {
            "id": "MOVER_B45_H43",
            "connectome_key": f"MOVER_B45_H43 ({len(mover)})",
            "label": "Stage-1 Mover B45 H43 (1h)",
            "source": "steering/live_policy.py::HEAD_PRESETS['movers_b45_h43']",
            "record": _resolve_record_relpath("2026-11-27_self_mask_harvest_step_and_heads.md"),
            "doc": "docs/self_attention.md",
            "heads": [[b, h] for b, h in mover],
        },
    ]


def _load_step_averaged(npz_path: Path, key: str) -> tuple[np.ndarray, int]:
    """Load `(n_steps, 50, 56)` array from `.npz` and collapse axis 0 (sampler steps) -> `(50, 56)`."""
    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing sweep archive: {npz_path}")
    with np.load(npz_path, allow_pickle=False) as z:
        if key not in z.files:
            raise KeyError(f"{npz_path.name} is missing array {key!r}")
        arr = z[key].astype(np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (NUM_BLOCKS, NUM_HEADS):
        raise ValueError(
            f"{npz_path.name}[{key!r}] expected shape (n_steps, {NUM_BLOCKS}, {NUM_HEADS}), got {arr.shape}"
        )
    if arr.shape[0] < 1:
        raise ValueError(f"{npz_path.name}[{key!r}] has empty step axis: {arr.shape}")
    return arr.mean(axis=0), int(arr.shape[0])


def _round_grid(mat: np.ndarray, decimals: int = 4) -> list[list[float]]:
    return np.round(mat, decimals).tolist()


def _pairwise_scene_r(scene_mats: list[np.ndarray]) -> dict[str, float | None]:
    if len(scene_mats) < 2:
        return {"mean": None, "min": None, "max": None}
    rs: list[float] = []
    for i in range(len(scene_mats)):
        vi = scene_mats[i].reshape(-1)
        for j in range(i + 1, len(scene_mats)):
            vj = scene_mats[j].reshape(-1)
            if float(np.std(vi)) < 1e-12 or float(np.std(vj)) < 1e-12:
                rs.append(0.0)
            else:
                rs.append(float(np.corrcoef(vi, vj)[0, 1]))
    return {
        "mean": round(float(np.mean(rs)), 4),
        "min": round(float(np.min(rs)), 4),
        "max": round(float(np.max(rs)), 4),
    }


def _profile_circuit(
    heads: list[list[int]],
    maps: dict[str, np.ndarray],
    pathway_ids: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pid in pathway_ids:
        mat = maps[pid]
        vals = [float(mat[b, h]) for b, h in heads]
        gmean = float(mat.mean())
        mean_val = float(np.mean(vals)) if vals else 0.0
        out[pid] = {
            "mean": round(mean_val, 4),
            "vs_global_x": round(mean_val / max(gmean, 1e-6), 2),
        }
    stereo = maps["Stereo L<->R"]
    out["stereo_lr_cross"] = round(float(np.mean([stereo[b, h] for b, h in heads])), 4) if heads else 0.0
    return out


def build_atlas_payload(
    atlas_dir: Path,
    *,
    presets: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build compact head-atlas JSON payload from sweep `.npz` archives in `atlas_dir`."""
    atlas_dir = Path(atlas_dir)
    preset_list = canonical_presets() if presets is None else [dict(p) for p in presets]

    maps: dict[str, np.ndarray] = {}
    pathway_entries: list[dict[str, Any]] = []
    pathway_ids = [spec["id"] for spec in PATHWAY_SPECS]

    for spec in PATHWAY_SPECS:
        pid = spec["id"]
        sweep = spec["sweep"]
        npz_key = spec["npz_key"]
        scenes = SWEEP_SCENES[sweep]
        per_scene_grids: dict[str, list[list[float]]] = {}
        scene_mats: list[np.ndarray] = []
        step_counts: list[int] = []
        for scene_id, fname in scenes:
            mat, n_steps = _load_step_averaged(atlas_dir / fname, npz_key)
            scene_mats.append(mat)
            step_counts.append(n_steps)
            per_scene_grids[scene_id] = _round_grid(mat)
        mean_mat = np.mean(scene_mats, axis=0)
        maps[pid] = mean_mat
        block_means = mean_mat.mean(axis=1)
        pathway_entries.append(
            {
                "id": pid,
                "label": spec["label"],
                "sweep": sweep,
                "npz_key": npz_key,
                "n_steps": step_counts[0] if len(set(step_counts)) == 1 else step_counts,
                "record": _resolve_record_relpath(spec["record_file"]),
                "doc": spec["doc"],
                "scenes": [sid for sid, _ in scenes],
                "global_mean": round(float(mean_mat.mean()), 4),
                "peak_block": int(block_means.argmax()),
                "peak_mean": round(float(block_means.max()), 4),
                "max_value": round(float(mean_mat.max()), 4),
                "scene_pairwise_r": _pairwise_scene_r(scene_mats),
                "grid": _round_grid(mean_mat),
                "per_scene_grids": per_scene_grids,
            }
        )

    vecs = {pid: maps[pid].reshape(-1) for pid in pathway_ids}
    pearson_r_8x8: dict[str, dict[str, float]] = {}
    for ki in pathway_ids:
        row: dict[str, float] = {}
        vi = vecs[ki]
        for kj in pathway_ids:
            vj = vecs[kj]
            if float(np.std(vi)) < 1e-12 or float(np.std(vj)) < 1e-12:
                r_val = 1.0 if ki == kj else 0.0
            else:
                r_val = float(np.corrcoef(vi, vj)[0, 1])
            row[kj] = round(r_val, 3)
        pearson_r_8x8[ki] = row

    top5_sets: dict[str, set[tuple[int, int]]] = {}
    for pid in ROLE_PATHWAYS:
        idx = np.argsort(-vecs[pid])[:TOP5_COUNT]
        top5_sets[pid] = {(int(i) // NUM_HEADS, int(i) % NUM_HEADS) for i in idx}

    hub_counts: dict[tuple[int, int], list[str]] = {}
    for pid in ROLE_PATHWAYS:
        for bh in top5_sets[pid]:
            hub_counts.setdefault(bh, []).append(pid)
    multimodal_hubs = sorted(
        [
            {"block": b, "head": h, "n_pathways": len(ps), "pathways": ps}
            for (b, h), ps in hub_counts.items()
            if len(ps) >= 3
        ],
        key=lambda x: (-int(x["n_pathways"]), int(x["block"]), int(x["head"])),
    )

    norm_stack = np.stack(
        [maps[pid] / max(float(np.percentile(maps[pid], 99)), 1e-6) for pid in ROLE_PATHWAYS],
        axis=0,
    )
    max_norm = norm_stack.max(axis=0)
    dom_role = norm_stack.argmax(axis=0)
    role_grid = np.where(max_norm >= 0.28, dom_role, len(ROLE_PATHWAYS))
    role_grid_counts = {
        ROLE_NAMES[r]: int((role_grid == r).sum()) for r in range(len(ROLE_NAMES))
    }

    presets_out: list[dict[str, Any]] = []
    for p in preset_list:
        item = dict(p)
        item["profile"] = _profile_circuit(item["heads"], maps, pathway_ids)
        presets_out.append(item)

    return {
        "schema_version": 1,
        "n_blocks": NUM_BLOCKS,
        "n_heads": NUM_HEADS,
        "n_heads_total": NUM_BLOCKS * NUM_HEADS,
        "role_names": list(ROLE_NAMES),
        "role_grid": role_grid.astype(int).tolist(),
        "role_grid_counts": role_grid_counts,
        "pearson_r_8x8": pearson_r_8x8,
        "multimodal_hubs_ge3_pathways": multimodal_hubs,
        "pathways": pathway_entries,
        "presets": presets_out,
    }


def check_connectome_preset_drift(
    atlas: dict[str, Any],
    connectome_path: Path,
    *,
    tol: float = 1e-3,
) -> list[str]:
    """Compare code-derived preset circuit stats against `cross_atlas_connectome_2800.json`.

    Returns a list of human-readable drift messages (empty list means exact parity).
    """
    connectome = json.loads(Path(connectome_path).read_text(encoding="utf-8"))
    ref_circuits = connectome.get("circuits")
    if not isinstance(ref_circuits, dict):
        return [f"{connectome_path.name} has no 'circuits' dict"]

    errs: list[str] = []
    by_conn_key = {p["connectome_key"]: p for p in atlas.get("presets", [])}
    ref_keys = set(ref_circuits.keys())
    code_keys = set(by_conn_key.keys())
    if ref_keys != code_keys:
        errs.append(
            f"Preset circuit key/head-count drift: code={sorted(code_keys)} vs connectome={sorted(ref_keys)}"
        )

    for ckey in sorted(ref_keys & code_keys):
        ref_prof = ref_circuits[ckey]
        code_prof = by_conn_key[ckey]["profile"]
        for pid, ref_stats in ref_prof.items():
            if pid == "stereo_lr_cross":
                diff = abs(float(code_prof.get("stereo_lr_cross", 0.0)) - float(ref_stats))
                if diff > tol:
                    errs.append(f"{ckey}.stereo_lr_cross drift: code={code_prof.get('stereo_lr_cross')} vs json={ref_stats}")
                continue
            if not isinstance(ref_stats, dict) or "mean" not in ref_stats:
                continue
            code_mean = float((code_prof.get(pid) or {}).get("mean", 0.0))
            ref_mean = float(ref_stats["mean"])
            if abs(code_mean - ref_mean) > tol:
                errs.append(f"{ckey}[{pid}].mean drift: code={code_mean} vs json={ref_mean}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Export compact 50x56 H3 DiT head-atlas JSON from Sweep 1B-1D .npz archives (CPU only)."
    )
    ap.add_argument(
        "--atlas-dir",
        type=Path,
        default=DEFAULT_ATLAS_DIR,
        help="Directory holding sweep1b/1c/1d .npz archives (default: data/head_atlas_2026-11-27)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: <atlas-dir>/atlas_export.json)",
    )
    ap.add_argument(
        "--check-connectome",
        action="store_true",
        help="Fail if code-derived preset circuits drift from cross_atlas_connectome_2800.json",
    )
    args = ap.parse_args(argv)

    atlas_dir = args.atlas_dir.resolve()
    out_path = (args.out or (atlas_dir / DEFAULT_EXPORT_NAME)).resolve()

    payload = build_atlas_payload(atlas_dir)
    if args.check_connectome:
        conn_path = atlas_dir / CONNECTOME_JSON_NAME
        if not conn_path.is_file():
            raise SystemExit(f"Missing {conn_path} for --check-connectome")
        drift = check_connectome_preset_drift(payload, conn_path)
        if drift:
            for msg in drift:
                print(f"DRIFT: {msg}", file=sys.stderr)
            return 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"Wrote {out_path.name} ({size_kb:.1f} KB): "
        f"{len(payload['pathways'])} pathways, {len(payload['presets'])} code presets, "
        f"{len(payload['multimodal_hubs_ge3_pathways'])} >=3-way hubs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
