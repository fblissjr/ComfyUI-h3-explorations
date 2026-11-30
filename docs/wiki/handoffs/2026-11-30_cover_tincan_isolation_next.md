# Handoff: Zero-Prep Cover A/B & Tin-Can Audio Isolation (`2026-11-30`)

## State of Repo (`main`)
- Peer `fbcd73ce` already archived `17` legacy stem-sep/pitch-lock/relay cover scripts (`archive/bench/cover_legacy_20261130/`) and reverted Hybrid A.
- `bench/h3_cover.py` & `bench/check_h3_cover.py` now implement zero external preprocessing (`float32` `LoadAudio` -> `TrimAudioDuration` -> `MiniMaxH3EncodeReferences` -> `MiniMaxH3DecodeAudio`), enforce `0.250 s` `source_start_s`, fix Pass-1/Pass-2 shot sync, default Pass 1 to Pure Base (`use_pika=False`, opt-in `--pass1-pika`), default router gains to `1.0` (`end_percent = melody_end_percent = 0.40`), support `--mode {2pass,1pass}`, and expose `--no-sol` and `--attention-backend {"comfy kitchen attention","pytorch attention"}`.
- Full Pair 1 A/B results (`arm0..arm3`), code audits, and metrics are recorded in `bench/results/2026-11-30_zero_prep_cover_ab_and_tincan_isolation.md` and `data/h3_cover_ab_20261130/`.

## What Is Ruled Out vs. Next Queue (`2026-12-01`)
1. **Ruled out:** Pika-6, frozen Pass-1 video, `MiniMaxH3AudioRefRouter`, `<Audio 2>`, `MiniMaxH3QueryRouter`, external `ffmpeg`/`int16`/RMS/`MelBand-RoFormer`, double-resampling, and clipping — all `4` A/B arms including `arm0` (`--no-audio2 --no-router`) and `arm3` (`--mode 1pass` Base-28 Joint AV) showed the same tin-can EQ/stereo collapse (`<120 Hz` `-1.7..-3.1 dB`, `1-3 kHz` `+2.3..+3.3 dB`, `LRh +0.87 -> +0.22..+0.42`).
2. **Step 1 (AudioVAE roundtrip + TF32):** Run an AudioVAE-only encode/decode check on raw `jazz_soul_ref.mp3` and lossless studio FLACs with `cudnn.allow_tf32` toggled (`bench/` one-off) to measure how much of the `LRh` drop and `1-3 kHz` peak comes from `AudioVAE` itself.
3. **Step 2 (Dense PyTorch Base-50 ceiling):** Run `bench/h3_cover.py --no-sol --attention-backend "pytorch attention" --steps 50 --no-audio2 --no-router` (e.g. `--mode 1pass` or 2-pass) to test whether `MiniMaxH3Sol`, `comfy kitchen attention`, or 28 steps caused the midrange/stereo squeeze.
4. **Step 3 (Input & prompt acoustic priors):** Test real lossless non-AI studio audio (`<Audio 1>`) + dry close-mic studio room grounding.
5. **Untouched peer files:** Leave pre-existing modified `bench/check_heylook_prompts.py` and `docs/wiki/system_prompts/*` untouched unless taking over that work.
