# Handoff: Self-Attention & LSE Surgery Next Moves (`2026-12-01`)

- **From:** `2026-12-01` evening session (finished Sweep 2 Part 1 + Part 2 causal falsification, `2,800`-head 4-way connectome, H3 Studio 2.0 `ClauseVolume`/`ArticulationRouter` wiring `app/` `136d996`, and Control Vector §15.3 Item 2 hold-neighbor separation).
- **Primary wiki hub (read top living block first):** [`docs/self_attention.md`](../self_attention.md) — **when you act on or close any item below, overwrite/prune the `Living Frontier` box at the top of `docs/self_attention.md` and delete this handoff file in the commit that absorbs it** (never turn it into an append log).

## State on Disk
- **Parent repo (`main`):** Clean, Sweep 2 Part 1 + Part 2 documented with 3 visuals in [`bench/results/2026-12-01_sweep2_temporal_memory_atlas.md`](../../bench/results/2026-12-01_sweep2_temporal_memory_atlas.md) and [`docs/self_attention.md`](../self_attention.md) (§3.7).
- **App repo (`app/` `main`, `136d996`):** `MiniMaxH3ClauseVolume` + `MiniMaxH3ArticulationRouter` wired end-to-end (`OpenAPI 3.1`, backend normalizers/graph builder, React UI disclosures, rebuilt `web/dist/`, `76/76` Bun + `58/58` pytest + Tier 1 offline green). Live Studio service was **not** restarted yet.
- **Raw Sweep 2 data & clips:** `data/head_atlas_2026-11-27/sweep2_temporal_atlas.npz`, `sweep2_causal_ab_results.json`, and 7 MP4s under `$H3_OUTPUT_DIR/Video/sweep2_temporal_ab/`.

## Pick Up Tomorrow (Ordered by Payoff)
1. **Pass-1 `243f` `ref2va` Cover Lip-Inertia A/B (`bench/h3_cover.py`):**
   - Test `MiniMaxH3ArticulationRouter(mode="boost_articulation", articulation_gain=2.5)` on `w01` Pass 1 (`00:00–00:01` `<Picture 2>` closed-lip inertia on `"Now he's"`; coordinate with [`2026-12-01_kurt_espresso_cover_recipe.md`](2026-12-01_kurt_espresso_cover_recipe.md)).
   - Check the `audio_ref_router.py:576-585` `rt.splice_post_attention` overwrite interaction if stacking non-`1.0` `AudioRefRouter` with `MiniMaxH3ClauseVolume` or folding `preserve_lip_sync` into `AudioRefRouter`.
2. **Query-vs-Key Causal Swaps (`load-bearing router` vs. `passive readout gauge`):**
   - Adapt `coderef/sauers/attention_introspection/mechinterp/qk_all.py` to test Q-swap vs. K-swap across our verified sparse circuits (`B45 H43`, `DEFAULT_CONTRAST_HEADS`, `DEFAULT_LIP_SYNC_HEADS`, `ARTIC_9`, `B23 H50`) **plus** the sole 4-way super-hub **`B26 H37`** and top `570×` `17n`-lattice heads (`B03 H29`, `B01 H16`).
3. **True Bone-Dry `f0` → Monsoon `f89` Single-Clip Ramp (Post-Sweep 2A Falsification):**
   - Since `V→V` head-subset causal cuts backfired (Sweep 2A), test whether `17·m`-aligned `SpatialQueryRouter` / `MiniMaxH3GuideLatent` or joint `(Q_vid + Q_aud + 1-hop Q_txt)` causal gating breaks late-to-early storm leakage cleanly.
4. **Live H3 Studio 2.0 Verification (5 min, with owner go):**
   - Restart live Studio (`comfy app h3-image restart`) to serve `app/` `136d996` and run one live browser + `:8188` smoke render toggling `MiniMaxH3ClauseVolume` (`0×` / `4×`) and `MiniMaxH3ArticulationRouter` (`boost_articulation` / `mute_articulation`).
