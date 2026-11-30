# Handoff: Multi-Window Unchained `passthrough` Cover Verification (`2026-11-29`)

## Current State

- Removed `MelBand-RoFormer` vocal separation from Stage-0 / Pass-1 / Pass-2 generation defaults (`prep_mode="passthrough"` default across [`bench/h3_kinematic_cover.py`](../../../bench/h3_kinematic_cover.py) and [`bench/relay_db/`](../../../bench/relay_db/cli.py)), keeping `MelBand-RoFormer` strictly in offline Stage-4 `audit` (`bench/relay_db/runner.py`, `bench/audio_audit_sheet.py`).
- Pass 1 now always freezes unseparated `full_mix_32k.wav` / `target_mix_32k.wav`, and `bench/relay_db/prompts.py` defaults to `include_video_lyrics=False` (Pass-2-only `<d>` lyrics), ensemble-neutral `SHOT_TEMPLATES`, and `[Shot 2]` `<Audio 2>` anchoring.
- Verified single-window `243f` (`10.125 s`, `context_frames=0`, Pure Base-28) `passthrough` test on `:8188` (`melody_gain_early=1.6, melody_end_percent=0.40` beat `3.0 / 0.48` in side-by-side RoFormer audit and became default; details in [`bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md`](../../../bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md)).
- Upgraded `bench/relay_db/` to schema `v2` ([`0002_phrase_windows_and_passthrough.sql`](../../../bench/relay_db/migrations/0002_phrase_windows_and_passthrough.sql)):
  - Rebuilds `v1` `source_track`, `track_window` (adding `keep_frames` 3k trim column), and `project` constraints/defaults cleanly onto existing `data/relay.sqlite`.
  - Adds `--window-spans` (`START:END` / JSON) and `--context-frames 0` default on `h3_relay.py register-track`, per-window container `length` + `keep_frames_list` trimming across `dag.py` / `runner.py`, and direct `w{wi:02d}:pass2` unchained Pass-3 dependencies (so single-window `--windows K --until pass3` works without stitching).

## Next Step

1. Run a `2+` window unchained (`--context-frames 0`) Pass 1 -> Pass 2 -> QA -> Pass 3 phrase-cut verification via `bench/h3_relay.py` (`register-track --window-spans ...`) or `bench/h3_kinematic_cover.py` (including an intro/sparse window paired with a chorus window) to confirm steady RMS, `3k`-trimmed stitch accuracy, and clean Pass-3 audio-video sync.
2. Visual-steering reference rule for multi-window prompts and stills: keep multi-scale `t < 0` `<Picture 1..2+>` references (close-up face + medium w/ instrument, wardrobe, and stage) rather than dropping `<Picture 2>` or pinning `t >= 0` keyframes (`MiniMaxH3GuideLatent`) on sung bars; ensure `<Picture 1..N>`, `<Subject 2>`, and `<Audio 1>` agree on ensemble (crop or exclude background musicians only when `<Audio 1>` is genuinely solo/drumless and a wide still depicts unwanted instruments).
3. Delete this handoff file in the commit that lands or absorbs multi-window verification.
