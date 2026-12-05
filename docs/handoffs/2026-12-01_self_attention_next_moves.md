# Handoff: Self-Attention & LSE Surgery Next Moves (`2026-12-01`)

- **From:** `2026-12-01` evening session (finished **Sweep 2** Part 1+2 temporal memory falsification, **Sweep 3** Part 1+2 `Q_txt` text-scratchpad atlas + zero-ASR aligner `B31 H17` + `+36 dB` temporal-ramp `Q_txt` late-half seal breakthrough, `2,800`-head 4-way connectome, H3 Studio 2.0 `ClauseVolume`/`ArticulationRouter` wiring `app/` `136d996`, and Control Vector §15.3 Item 2 hold-neighbor separation).
- **Primary wiki hub (read top living block first):** [`docs/self_attention.md`](../self_attention.md) — **when you act on or close any item below, overwrite/prune the `Living Frontier` box at the top of `docs/self_attention.md` and delete this handoff file in the commit that absorbs it** (never turn it into an append log).

## State on Disk
- **Parent repo (`main`):** Clean, Sweeps 1A–3 fully documented with verified visuals in [`bench/results/2026-12-01_sweep2_temporal_memory_atlas.md`](../../bench/results/2026-12-01_sweep2_temporal_memory_atlas.md), [`bench/results/2026-12-01_sweep3_qtxt_text_scratchpad.md`](../../bench/results/2026-12-01_sweep3_qtxt_text_scratchpad.md), and [`docs/self_attention.md`](../self_attention.md) (§0, §3.7, §3.8).
- **App repo (`app/` `main`, `136d996`):** `MiniMaxH3ClauseVolume` + `MiniMaxH3ArticulationRouter` wired end-to-end (`OpenAPI 3.1`, backend normalizers/graph builder, React UI disclosures, rebuilt `web/dist/`, `76/76` Bun + `58/58` pytest + Tier 1 offline green). Live Studio service was **not** restarted yet.
- **Raw Sweep 3 data & clips:** `data/head_atlas_2026-11-27/sweep3_qtxt_atlas.npz`, `sweep3_qtxt_deep_analysis.json`, `sweep3_causal_qtxt_ab_results.json`, and 12 MP4s under `$H3_OUTPUT_DIR/Video/sweep3_qtxt_atlas/` and `$H3_OUTPUT_DIR/Video/sweep3_qtxt_causal_ab/`.

## Pick Up Tomorrow (Ordered by Payoff)
*(Completed `2026-12-05`: `q1` `Q_txt` Temporal-Horizon Seal promoted opt-in `seal_ramp_qtxt=False` into `MiniMaxH3ClauseVolume` [`5215e9cd`]; 2-pair `ARTIC_9` gate finished — `mute_articulation` verified on `345f` `prompt_bank/t2va_freight_elevator.txt` Shot-2 off-screen lip-flap, `boost_articulation 2.5×` parked after null lift on `w01` `243f` Pass 1; see `data/results/records/2026-12-05_critic_rescue_and_artic9_gate.md`.)*

1. **Query-vs-Key Causal Swaps & Optional Zero-ASR `B31 H17` Sensor (parked/optional):**
   - Adapt `coderef/sauers/attention_introspection/mechinterp/qk_all.py` across `B45 H43`, `DEFAULT_CONTRAST_HEADS`, `DEFAULT_LIP_SYNC_HEADS`, `ARTIC_9`, `B23 H50`, **`B26 H37`** (now confirmed 5-way super-hub), and the `570×` `17n`-lattice heads (`B03 H29`, `B01 H16`).
   - Optional: wire `B31 H17` (`r = +0.989` spoken / `+0.931` sung) as a `< 1 ms` read-only zero-ASR word-timing sensor in `bench/probe_h3_sensors.py` / `H3LivePolicy` (for word-triggered cuts or `ClauseVolume` cues!).
2. **Live H3 Studio 2.0 Verification (5 min, with owner go):**
   - Restart live Studio (`comfy app h3-image restart`) to serve `app/` `136d996` and run one live browser + `:8188` smoke render toggling `MiniMaxH3ClauseVolume` (`0×` / `4×`) and `MiniMaxH3ArticulationRouter` (`boost_articulation` / `mute_articulation`).
