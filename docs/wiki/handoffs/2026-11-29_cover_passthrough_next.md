# Handoff: Multi-Window Unchained `passthrough` Cover Verification (`2026-11-29`)

## Current State

- Removed `MelBand-RoFormer` vocal separation from Stage-0 / Pass-1 / Pass-2 generation defaults (`prep_mode="passthrough"` default across [`bench/h3_kinematic_cover.py`](../../../bench/h3_kinematic_cover.py) and [`bench/relay_db/`](../../../bench/relay_db/cli.py)), keeping `MelBand-RoFormer` strictly in offline Stage-4 `audit` (`bench/relay_db/runner.py`, `bench/audio_audit_sheet.py`).
- Pass 1 now always freezes unseparated `full_mix_32k.wav` / `target_mix_32k.wav`, and `bench/relay_db/prompts.py` defaults to `include_video_lyrics=False` (Pass-2-only `<d>` lyrics), solo `SHOT_TEMPLATES`, and `[Shot 2]` `<Audio 2>` anchoring.
- Verified single-window `243f` (`10.125 s`, `context_frames=0`, Pure Base-28) `passthrough` test on `:8188` (`melody_gain_early=1.6, melody_end_percent=0.40` beat `3.0 / 0.48` in side-by-side RoFormer audit and became default; details in [`bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md`](../../../bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md)).

## Next Step

1. Run a `2+` window unchained (`--context-frames 0`) Pass 1 -> Pass 2 -> QA -> Pass 3 phrase-cut verification via `bench/h3_relay.py` or `bench/h3_kinematic_cover.py` (including an intro/sparse window paired with a chorus window) to confirm steady RMS, clean Pass-3 audio-video sync, and whether single-subject `<Picture 1>` (cropped solo without background musicians in `<Picture 2>`) eliminates background bandmate/kit cues in `[Shot 1]`.
2. Delete this handoff file in the commit that lands or absorbs multi-window verification.
