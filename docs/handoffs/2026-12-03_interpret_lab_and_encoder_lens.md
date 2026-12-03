# Handoff: Interpret Lab (`/interpret`) & Encoder Lens (`2026-12-03`)

Joint plan: `internal/2026-12-03_interpret_lab_plan.md` (gitignored).
Dated Phase 1 record: `data/results/records/2026-12-03_h3_lens_depth_sweep.md`.

## Where the work stands

### Studio (`app/` repo — clean & pushed at `f3eeaf3`, already restarted)
- **Phase 3.3 (`9ce478f`, `f3eeaf3`):** Per-picture `use_vae` (`VLM + VAE` / `VLM only`) toggle on Compose reference workflows (`h3_image_ref_plus_text_to_video_pika`, `h3_pika_image_edit`).
- **Phase 3.1–3.2 (`98df8d8`):** `POST /api/lab/build` (`method="talisman"`) via `LabJobManager` (`bench/control_vectors.py talisman`, never passes `--allow-shared-gpu`) + safe PNG serving (`GET /api/lab/talismans`, `GET /api/lab/talisman/image/{filename}`).
- **Phase 4.1–4.4 & 5.3–5.4 (`252f14b`):** Second Vite React entry at `/interpret` (`app/web/src/lab/`) with **Talisman Foundry**, **50×56 Head Atlas** (`GET /api/lab/head_atlas`), and an **Encoder Lens** placeholder waiting on Phase 2's live `/object_info` schema. No premature `lab_runs` SQLite migration yet.

### Pack & Phase 1 lens sweeps (parent repo)
- **Phase 0 & shared lock (`d1e2fb04`, `21154988`):** `h3_lens.py`, `bench/_lib/gpu_gate.py` (handles CIFS `EACCES` lock contention), `bench/encoder_lens.py`, `bench/check_h3_lens.py`, `bench/check_gpu_gate.py`.
- **Phase 5.1–5.2 (`65e9e640`, `120b20f2`, `cb39e476`):** `bench/export_head_atlas.py`, `bench/check_head_atlas.py`, `data/head_atlas_2026-11-27/atlas_export.json`, `docs/self_attention.md:501` sync, and redrawn [`../assets/h3_4way_head_atlas_specialization.jpg`](../assets/h3_4way_head_atlas_specialization.jpg) using `steering/hooks.py::DEFAULT_LIP_SYNC_HEADS`.
- **Phase 1 completed on card (`data/h3_lens_2026-12-03/`, `$H3_OUTPUT_DIR/Image/h3_lens_2026-12-03/`):**
  - **Census (`census.json`, `census_b.json`):** Gate G1 settled (`tap_max_abs_diff = 0.0` at L50; `row0` constant in norm and direction `cos = 1.00` across layers; `row0_across_rows <= 5.9e-7`).
  - **Pre-flight (`preflight.json`, `sheets/preflight_sizes.jpg`):** `2048×2048` (`4mp`, `~4.2 s`/tile) draws clean single subjects; `4096×4096` (`16mp`) splits short prompts into 6-panel catalog pages.
  - **Stage A (`a.json`, 155 tiles):** `ok` tail (`" Don't name it or describe it. Just reply OK."`) lettered posters at `L48–L50`; only `bicycle_two_step` drew at `L40–L46` on seed 1 (did not repeat on seed 2 in Stage B).
  - **Stage B (`b.json`, 264 tiles, 4 tails × 2 seeds, `70726220`, `f945a6dd`):**
    - `photo_of_it` (`" A photograph of it."`) won decisively over `photo` (`" A photograph."`, `0` hits), `quiet`, and `ok`.
    - Under `photo_of_it`, all 3 described objects (`bicycle_two_step`, `giraffe_described`, `piano_described`) drew cleanly on both seeds (`L44–L50` / `L46–L50`); bare `bicycle` drew at `L46` on both seeds (missed `L50`); non-visual `hendrix` riddle drew electric guitar bodies at `L44` on both seeds.
    - Open questions left for Stage C: named-vs-described mechanism (visual-part words vs. length vs. non-visual riddles), layers below `L44`, and Gate G2 (`raw` vs. `body_keep_first`) under `photo_of_it`.

## Next steps (in order)

1. **Finish & run Stage C (pack / GPU):** Check Claude's Stage C grid in `bench/encoder_lens.py` (`--stage c --dry-run`), run `render --stage c` + `sheet --stage c` (`photo_of_it` only, prompt variants + layers below `L44` + norm arm check), inspect sheets and update `data/results/records/2026-12-03_h3_lens_depth_sweep.md` to settle Gate G2 and the default tail/layer/norm.
2. **Phase 2 (pack):** Implement the encoder-lens ComfyUI node (`tail`, `layer`, `norm` defaults from Stage C, single-encode multi-layer capture per Gate G5) + `workflows/image/h3_image_lens_api.json`; wire `bench/_lib/gpu_gate.py` job lock into `bench/control_vector/build_cmd.py`; run `comfy restart` (on owner go) and verify `GET /object_info`.
3. **Phase 4.5 (`app/`):** Read the live `/object_info` lens node schema, wire the interactive **Encoder Lens** tab in `app/web/src/lab/` and the single `kind`-discriminated `lab_runs` table in `app/studio_db.py`, run `bun run gen:types && bunx tsc -b && bun test src && bun run build`, `app/test_app.py`, and `pytest app/tests --ignore=app/tests/test_live_gpu.py`, commit, and restart Studio (`comfy app h3-image restart`).
4. **Push check:** `app/` is synced with `origin/main` (`f3eeaf3`). Parent repo has local commits ahead of `origin/main` (owner pushes).
