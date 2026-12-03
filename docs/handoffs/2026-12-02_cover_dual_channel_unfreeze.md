# Handoff: 1-Pass Dual-Channel Unfreeze & 2-Pass Cover Next Moves (`2026-12-02`)

- **Absorbs:** `2026-12-01_kurt_espresso_cover_recipe.md` (deleted).
- **Records & data:** [`bench/results/2026-12-02_dual_channel_cover_unfreeze.md`](../../bench/results/2026-12-02_dual_channel_cover_unfreeze.md), [`bench/results/2026-12-02_cover_one_shot_per_window.md`](../../bench/results/2026-12-02_cover_one_shot_per_window.md), `data/h3_cover_proofs_20261202/dual_channel_cover_summary.json`.
- **Renders & inputs on disk:** `$H3_OUTPUT_DIR/Video/dual_channel_cover_20261202/` (`arm_b2_step20_kurt44_unfreeze_d`, `arm_b2_step17_kurt44_unfreeze_d`, `arm_b2_step17_plus1st_kurt44_unfreeze_d`), `$H3_INPUT_DIR/espresso_plus1st_f32.wav`, `$H3_INPUT_DIR/cover_jobs/ctrl_kurt_v2/ref_pic_01..02.png`, `$H3_INPUT_DIR/unplugged_compressed.mp4`, `$H3_OUTPUT_DIR/Video/kurt_espresso_3win_20261201/w01..w03/`.

## Where Things Stopped (`2026-12-02`)

- Shipped 1-pass dual-channel unfreeze nodes/workflow/CLI ([`dual_channel_cover.py`](../../dual_channel_cover.py), [`workflows/h3_ref2v_dual_channel_cover_api.json`](../../workflows/h3_ref2v_dual_channel_cover_api.json), [`bench/h3_cover.py`](../../bench/h3_cover.py)` --mode dual_channel`).
- With chorus `<Audio 1>` (`44.50 s`, `seed = 420242`), `Step 20 (0 st)` stayed on key with weaker Kurt likeness; `Step 17 (0 st)` brought more Kurt voice but went off-key (`1`-semitone `C` vs `C#` split); shifting **only** the discarded `left` guide `+1 st` (`espresso_plus1st_f32.wav`) fixed the key (`85.5%` `C# major`) and owner judged it *"ok, not wonderful, not bad... better"*.
- F0 audit (`bench/probe_yin_f0_drift.py`): isolated Kurt chorus vocal (`cover_jobs/ctrl_kurt_chorus/ref_vocal_192f.wav`) sits at `median 204.8 Hz` (`176..211 Hz`), not `139.7 Hz` (polyphonic YIN tracks the `C#3 = 138.6 Hz` guitar root). **Do not shift `-11 st` (`~117 Hz` fry), and do not use `YIN` (`bench/probe_yin_f0_drift.py` is retired from covers and now refuses polyphonic mixes with `exit 2`).** Remaining blockers in `Step 17 (+1 st)` are Stage-1 kick/bass bleed baked into `x0_R`, higher tenor register, and closed-lip `"Now"` clipping at `22.75 s`.

## Next Moves (`1` variable at a time, `seed = 420242`)

1. **Bass-strip / vocal-guide + pre-roll at `Step 17`:** Feed `+1 st` (or `-3..-4 st` `~185 Hz`) vocal-filtered guide (`AudioEqualizer3Band` sub-`220 Hz` cut via manual graph splice — not a `bench/h3_cover.py` flag — or isolated vocal stem via `rubberband=pitch=...:channels=together:pitchq=quality`, `pcm_f32le`) with `--source-start-s 22.50` and explicit `--unfreeze-step 17` (`bench/h3_cover.py` defaults to `20`). Note: only the discarded Stage-1 mono guide is key-matched; `<Audio 1>` stays `0.0 st`.
2. **Fractional Stage-1 mask fallback at `Step 20`:** Expose `audio_denoise_mask` (`~0.25–0.35`) on `MiniMaxH3FreezeAudioChannel` (natively labeled by core `model.py`; relax `_resolve_unfreeze_channel` in [`dual_channel_cover.py`](../../dual_channel_cover.py#L77-L105) or pass `channel="left"`).
3. Validate any winner across multiple seeds and a second song/artist pair before folding guide pitch-shift natively into `dual_channel_cover.py`.
