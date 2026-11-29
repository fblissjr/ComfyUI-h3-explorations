# Handoff (`2026-11-28`): Resume Full 16-Window Cross-Modal AV Relay Song Render

- **Context:** The `W0 -> W1` (`18.625 s`) chained 3-pass seam proof passed with `overlap_corr = 1.0000` (`e6ade44e`, [`docs/wiki/cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md)). The full 16-window (`3,303f = 137.625 s`, `243f / 39f` overlap) run was paused cleanly for an overnight shutdown with zero progress lost:
  - `w00..w01`: Pass 1, Pass 2, Pass 3 complete (`checks/w0_w1_pass2.flac`, `checks/w0_w1_pass3.mp4`).
  - `w02..w05`: Pass 1 complete (`pass1_kinematic.mp4` + `pass1_video.latent`).
  - Remaining: Pass 1 `w06..w15` (10 windows), Pass 2 `w02..w15` + 16-window Hann stitch (14 windows), Pass 3 `w02..w15` + 16-window BT.709 video stitch (14 windows), ~4.0 hrs on RTX 4090.
- **How to resume:**
  1. Check `RESUME.md` inside the active job directory under `$H3_OUTPUT_DIR/Video/h3_kinematic_covers/` for the exact one-command `--mode song --skip-existing` loop (`bench/h3_kinematic_cover.py`).
  2. Verify `http://127.0.0.1:8188/queue` is up and empty (`MiniMaxH3AudioRefineMask` optional inputs `previous_audio` and `context_audio_steps` live).
  3. After all 16 windows finish, verify all 15 seam correlations in `pass2_stitch_report.json`, run `MelBand-RoFormer` + `bench/audio_audit_sheet.py` on `pass2_cover_full.flac`, inspect `pass3_final_full.mp4` natively via `read_file`, append generic metrics to [`bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md`](../../../bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md), and delete this handoff file in the commit that absorbs the result.
