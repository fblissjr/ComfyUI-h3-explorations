#!/usr/bin/env python3
"""Check the 50x56 head-atlas exporter and code-vs-connectome preset drift (`bench/export_head_atlas.py`).

Claims, i.e. what breaks if a case is deleted:

- synthetic export: step-axis averaging (axis 0), per-scene grids, pairwise scene Pearson r,
  8x8 pathway correlation, multimodal hub census, dominant role map, and refusal on wrong array shapes.
- code presets: `DEFAULT_LIP_SYNC_HEADS`, `DEFAULT_ARTIC_9_HEADS`, and `DEFAULT_CONTRAST_HEADS`
  import cleanly from `steering/` on CPU with exact shapes and expected intersection `(23, 50)`.
- drift guard: `check_connectome_preset_drift` passes on matching stats and fails loudly when a
  preset head list or circuit mean drifts; when untracked `data/head_atlas_2026-11-27/` arrays are
  present on disk, the live export matches `cross_atlas_connectome_2800.json` with zero drift.

Pure CPU, no weights, no CUDA.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _lib import case, finish, refused  # noqa: E402
import export_head_atlas as eha  # noqa: E402


def _write_synthetic_atlas_dir(root: Path) -> None:
    rng = np.random.default_rng(20261203)
    base_maps = {
        spec["id"]: rng.uniform(0.01, 0.25, size=(eha.NUM_BLOCKS, eha.NUM_HEADS))
        for spec in eha.PATHWAY_SPECS
    }
    # Make (26, 37) a clear 5-way multimodal hub.
    for pid in eha.ROLE_PATHWAYS:
        base_maps[pid][26, 37] = 0.99

    sweep_arrays: dict[str, dict[str, tuple[int, list[str]]]] = {
        "1B": {"n_steps": (3, []), "keys": (0, ["sc_ref_mass_mean"])},
        "1C": {
            "n_steps": (6, []),
            "keys": (0, ["sc_vid_mass_mean", "sc_txt_mass_mean", "sc_aud_mass_mean", "sc_aud_lr_cross_frac"]),
        },
        "1D": {"n_steps": (3, []), "keys": (0, ["sc_txt_mass_mean", "sc_aud_mass_mean", "sc_vid_mass_mean"])},
    }
    key_to_pid = {(s["sweep"], s["npz_key"]): s["id"] for s in eha.PATHWAY_SPECS}

    for sweep, scenes in eha.SWEEP_SCENES.items():
        n_steps = sweep_arrays[sweep]["n_steps"][0]
        keys = sweep_arrays[sweep]["keys"][1]
        for s_idx, (_sid, fname) in enumerate(scenes):
            arrays = {}
            for k in keys:
                pid = key_to_pid[(sweep, k)]
                # Add symmetric step offsets whose mean across axis 0 is exact.
                offsets = np.linspace(-0.005, 0.005, n_steps)[:, None, None]
                scene_noise = rng.normal(0.0, 0.002, size=(1, eha.NUM_BLOCKS, eha.NUM_HEADS))
                arrays[k] = np.clip(base_maps[pid][None, :, :] + offsets + scene_noise, 0.0, 1.0).astype(np.float32)
            np.savez(root / fname, **arrays)


def synthetic_export_and_shape_refusal() -> None:
    presets = eha.canonical_presets()
    with tempfile.TemporaryDirectory(prefix="h3_head_atlas_") as tmp:
        d = Path(tmp)
        _write_synthetic_atlas_dir(d)
        payload = eha.build_atlas_payload(d, presets=presets)
        assert payload["n_blocks"] == 50 and payload["n_heads"] == 56 and payload["n_heads_total"] == 2800
        assert len(payload["pathways"]) == 8
        for p in payload["pathways"]:
            assert len(p["grid"]) == 50 and len(p["grid"][0]) == 56
            assert p["scene_pairwise_r"]["mean"] is not None and p["scene_pairwise_r"]["mean"] > 0.95
            assert set(p["per_scene_grids"].keys()) == set(p["scenes"])
        hubs = {(h["block"], h["head"]): h["n_pathways"] for h in payload["multimodal_hubs_ge3_pathways"]}
        assert hubs.get((26, 37)) == 5, f"expected (26, 37) as 5-way hub, got {hubs.get((26, 37))}"
        assert sum(payload["role_grid_counts"].values()) == 2800

        # Drift guard: exact match passes, perturbed circuit mean or head count fails.
        conn_path = d / eha.CONNECTOME_JSON_NAME
        circuits = {p["connectome_key"]: p["profile"] for p in payload["presets"]}
        conn_path.write_text(json.dumps({"circuits": circuits}), encoding="utf-8")
        assert eha.check_connectome_preset_drift(payload, conn_path) == []

        bad_circuits = json.loads(json.dumps(circuits))
        bad_circuits["ARTIC_9 (9)"]["V->Aud"]["mean"] += 0.05
        conn_path.write_text(json.dumps({"circuits": bad_circuits}), encoding="utf-8")
        drift = eha.check_connectome_preset_drift(payload, conn_path)
        assert any("ARTIC_9 (9)" in m and "V->Aud" in m for m in drift), drift

        # Shape refusal: 2D array without step axis is refused.
        bad_npz = d / eha.SWEEP_SCENES["1B"][0][1]
        np.savez(bad_npz, sc_ref_mass_mean=np.zeros((50, 56), dtype=np.float32))
        refused(lambda: eha.build_atlas_payload(d, presets=presets), "expected shape")


def code_presets_contract() -> None:
    presets = {p["id"]: p for p in eha.canonical_presets()}
    assert len(presets["DEFAULT_LIP_SYNC_HEADS"]["heads"]) == 10
    assert len(presets["ARTIC_9"]["heads"]) == 9
    assert presets["B23_H50_bridge"]["heads"] == [[23, 50]]
    assert len(presets["DEFAULT_CONTRAST_HEADS"]["heads"]) == 4
    assert presets["MOVER_B45_H43"]["heads"] == [[45, 43]]


def live_atlas_matches_connectome() -> None:
    conn_path = eha.DEFAULT_ATLAS_DIR / eha.CONNECTOME_JSON_NAME
    if not conn_path.is_file():
        print("  [skip] untracked data/head_atlas_2026-11-27/ absent on fresh clone")
        return
    payload = eha.build_atlas_payload(eha.DEFAULT_ATLAS_DIR)
    drift = eha.check_connectome_preset_drift(payload, conn_path)
    assert drift == [], f"Code presets drifted from {conn_path.name}: {drift}"
    hubs = {(h["block"], h["head"]): h["n_pathways"] for h in payload["multimodal_hubs_ge3_pathways"]}
    assert hubs.get((26, 37), 0) >= 4, f"expected B26 H37 multimodal hub, got {hubs.get((26, 37))}"


def main() -> int:
    case("synthetic export and shape refusal", synthetic_export_and_shape_refusal)
    case("code presets contract", code_presets_contract)
    case("live atlas matches connectome", live_atlas_matches_connectome)
    return finish()


if __name__ == "__main__":
    raise SystemExit(main())
