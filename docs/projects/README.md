# Projects & Portfolio Dossiers (`docs/projects/`)

Router for structured multi-track dossiers in `docs/`. Format and invariants live in [`AGENTS.md`](AGENTS.md); master wiki routing lives in [`../README.md`](../README.md).

---

## 0. Active Projects (2026-12-17)

| Project | Status | Where to Open |
| :--- | :--- | :--- |
| **Studio Heylook & Consolidation** | Landed Heylook/media consolidation (`4bd9afe`–`e0cb215` frontend DRY; `fc7ae42`, `8708574`, `0de0c1d` backend DRY; `7971834f`, `804ba6a7`, `12be5ed6` pack DRY) | [`2026-12-16_onion_and_dry_map/README.md`](2026-12-16_onion_and_dry_map/README.md) |
| **Onion & DRY Architecture Map** | Pack Priorities #1–#6 (`b4028541` P5 + `a74d6ce8` encoder Option 1, Sage deprecation, & lazy `steering/__init__.py`) and **all Studio Python Backend Priorities B1–B5** (`091c531` `app/cv_lab.py` split into `app/lab_store.py` / `app/lab_xray.py` / `app/lab_pairs_and_search.py` / `app/lab_jobs.py` / `app/routes_lab.py`, DRY `app/camera_preview.py`, & `app/registry.py::register_cache_invalidator`; B3 closed by `app/payload_schemas.py`) complete; Frontend C1 (`SpecField.tsx` -> `BufferedNumberInput`) landed in `cb1ffb7`; C2–C3 deferred | [`2026-12-16_onion_and_dry_map/README.md`](2026-12-16_onion_and_dry_map/README.md) |
| **3D Sight & Layout-Only Edits** | Shipped in Studio (`+3D Sight`, `Layout only`, `h3-addon-photography`, expression likeness lock) | [`../3d_sight.md`](../3d_sight.md) |
| **Encoder Steering v3 & Modular Recipes** | Code and CPU checks landed `2026-12-17` (`575e518` v3, `ba0f2b2` recipes, `93d5673` 16 packs, `71484d7` recipe contract + X-Ray); no render record tracked in the repo yet | [`../steering/encoder_steering_v3_and_recipes.md`](../steering/encoder_steering_v3_and_recipes.md), [`../../steering/midlayer.py`](../../steering/midlayer.py), [`../../steering/recipes.py`](../../steering/recipes.py) |
| **Self-Attention & Steering** | Living frontier settled (`2026-12-05`; parked optional probes) | [`../self_attention.md`](../self_attention.md), [`../steering.md`](../steering.md) |
| **CodecOPSD Evaluation** | Promoted `spark-attn` (`4b61d772`, `workflows/h3_config.py::SPARK_NODES`) onto `ref_video` & pruned graphs; wired lean Studio pruning (`b8da43d` in `app/`, `app/payload_schemas.py::normalize_codec_pruning_dict`, `app/graph_builder.py::_wire_codec_pruning`, `OverridesDialog.tsx`) with automatic `layout_only` slot protection & `extra_loras[].row_scope` | [`../upstream/sweeps/2026-12-15.md`](../upstream/sweeps/2026-12-15.md), [`../../codec_prune.py`](../../codec_prune.py) |

---

## 1. Dossiers

| Folder / Dossier | Scope | Human & Agent Entry | Machine Ledger | Offline Viewer |
| :--- | :--- | :--- | :--- | :--- |
| `2026-12-16_onion_and_dry_map/` | **Onion & DRY Map (`2026-12-16`)**: Landed Studio Heylook/media consolidation plus prioritized deduplication & file-split roadmap across pack, `app/` backend, and React frontend | [`2026-12-16_onion_and_dry_map/README.md`](2026-12-16_onion_and_dry_map/README.md) | — | — |
| `2026-11-22_stabilization_and_phase2_roadmap/` | **Active Roadmap (`2026-11-22`)**: `6 -> 2` lane consolidation (`61cf9813` `app/.git` + `90e9d2bd` root/GPU), Today's stabilization queue (bugs, `50/50` bank parity, `Model2Vec` lexicon, unified wiki scrub), Tomorrow's Phase 2 showcases & gated engine upgrades, plus full Round 1–3 archive of 6 peer sessions | [`2026-11-22_stabilization_and_phase2_roadmap/README.md`](2026-11-22_stabilization_and_phase2_roadmap/README.md) | [`ledger.json`](2026-11-22_stabilization_and_phase2_roadmap/ledger.json) | — |
| `2026-11-13_repo_audit_and_atlas/` | Full codebase, commit (`Nov 4–13`), `agy` (`16` sessions) + Claude (`11` roots, `51` subagents) transcript audit, 8-track matrix, Top 14 unfinished/forgotten ideas, code-vs-prose truth ledger, `$H3_OUTPUT_DIR` renders, & Phase-2 code reorg plan | [`2026-11-13_repo_audit_and_atlas/README.md`](2026-11-13_repo_audit_and_atlas/README.md) | [`ledger.json`](2026-11-13_repo_audit_and_atlas/ledger.json) | [`report.html`](2026-11-13_repo_audit_and_atlas/report.html) |

---

## 2. Active & Parked Track Hubs (LLM Wiki)

| Track | Status (`2026-11-13`) | Primary Wiki Hub | Key Code Entrypoints |
| :--- | :--- | :--- | :--- |
| **Control Vectors & J-Lens / Chain Lens** | Active (benchmarked blind; `exp2`–`exp5` + `§15` next) | [`../control_vectors.md`](../steering.md) | [`control_vector_nodes.py`](../../control_vector_nodes.py), [`j_lens.py`](../../j_lens.py), [`h3_pair_compiler.py`](../../h3_pair_compiler.py) |
| **Edit Guidance (`MiniMaxH3EditGuider`)** | Active (`e0a5bb35` packed split landed; spatial `MASK` next) | [`../edit_guidance.md`](../edit_guidance.md) | [`edit_guidance.py`](../../edit_guidance.py), [`h3_prompt_edit.py`](../../h3_prompt_edit.py) |
| **Timeline Sound Cues & 2D Sprite D-Pad** | Active (`0.33` release + 2 Pika workflows shipped; UI & 2-subject next) | [`../steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md`](../steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md) | [`sound_cues.py`](../../sound_cues.py), [`sprite_trajectory.py`](../../sprite_trajectory.py), [`control_vector_nodes.py`](../../control_vector_nodes.py) |
| **Single-Frame Image (`MiniMax-H3-Image`)** | Shipped (`4 MP` floor, split KV-prefix refs, `heylook` expander, Encoder Lens / Hidden Preamble / Lens Blend) | [`../image/h3_image.md`](../image/h3_image.md) | [`h3_image_nodes.py`](../../h3_image_nodes.py), [`h3_lens_nodes.py`](../../h3_lens_nodes.py) |
| **Sol Sparse Attention & Quant Precision** | Active (`SOL_DENSE_TAIL="49"` shipped; `MiniMaxH3SolChunked` retired `2026-11-13`, wheel rebuild open) | [`../attention/SOLATTN.md`](../attention/SOLATTN.md) | [`sol_attn_h3.py`](../../sol_attn_h3.py), [`attention.py`](../../attention.py) |
| **Core Conditioning, Frame/Clock Rules & Prompting** | Active (`39+51m` dual-clock & `AGENTS.md` updated) | [`../core/h3_frame_rules.md`](../core/h3_frame_rules.md), [`../prompting/prompting.md`](../prompting/prompting.md) | [`h3_rules.py`](../../h3_rules.py), [`conditioning.py`](../../conditioning.py), [`reference_conditioning.py`](../../reference_conditioning.py) |
| **Audio Freeze & Chained Song Loops** | Stable code, unrendered queue items (`AudioRefineMask`, stem/0.25) | [`../core/h3_audio_freeze.md`](../core/h3_audio_freeze.md) | [`audio_freeze.py`](../../audio_freeze.py), [`audio_freeze_song.py`](../../audio_freeze_song.py) |
| **Masked V2V Pipeline & `lane_db` (`'fun'` parked)** | `'fun'` shot backlog **parked/closed**; SQLite Tier-1 `lane_db` shipped for future `'fun2'` | [`../masked_v2v.md`](../masked_v2v.md) | [`video_mask.py`](../../video_mask.py), [`subject_track.py`](../../subject_track.py), [`bench/lane_db/db.py`](../../bench/lane_db/db.py) |
