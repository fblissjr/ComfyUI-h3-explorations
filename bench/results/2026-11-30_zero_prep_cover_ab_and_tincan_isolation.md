# Zero-Preprocessing Cover A/B & Tin-Can Audio Isolation (`2026-11-30`)

- **lane:** `cover`
- **verdict:** MIXED / TIN-CAN ISOLATED BEYOND ROUTER & PIKA — Legacy preprocessing bloat (`17` scripts, `MelBand-RoFormer`, external `ffmpeg`/RMS/`int16` temp WAVs, `relay_db`) was archived by peer session `fbcd73ce` and replaced with clean zero-preprocessing `bench/h3_cover.py`. Across all `4` controlled Pair 1 A/B arms (`seed=420242`, `243f`, `1024x768`) — **including the Arm 0 `--no-audio2 --no-router` ceiling control and the Arm 3 `--mode 1pass` Pure Base-28 zero-Pika Joint AV arm** — the tin-can / mid-forward compressed signature persisted (`300-1k Hz` `+1.4..+1.9 dB`, `1-3 kHz` `+2.3..+3.3 dB`, `<120 Hz` `-1.7..-3.1 dB`, `8-16 kHz` `-2.1..-3.0 dB`, `LRh` stereo high-band coherence falling from `+0.87` raw to `+0.22..+0.42`). This definitively rules out Pika-6, frozen Pass-1 video, `MiniMaxH3AudioRefRouter`, `<Audio 2>`, `MiniMaxH3QueryRouter`, external DSP, double-resampling, and clipping as the sole root cause, narrowing tomorrow's hunt to `AudioVAE` (`cudnn.allow_tf32`/roundtrip), `MiniMaxH3Sol` / `comfy kitchen attention` vs dense PyTorch at 50 steps, Joint-AV prompt acoustic priors, and AI-sourced `<Audio 1>` input sensitivity. Meanwhile, `1-pass` Base-28 Joint AV (`arm3`) held clean lip-sync and melody adherence without a separate Pass 1, and `bench/h3_cover.py` now defaults to Pure Base (`use_pika=False`) with `--no-sol` and `--attention-backend` toggles.
- **Date:** `2026-11-30`
- **Scripts & Checks:** [`bench/h3_cover.py`](../h3_cover.py), [`bench/check_h3_cover.py`](../check_h3_cover.py), [`audio_ref_router.py`](../../audio_ref_router.py), [`audio_freeze.py`](../../audio_freeze.py), [`reference_conditioning.py`](../../reference_conditioning.py), [`h3_audio_vae.py`](../../h3_audio_vae.py)
- **Non-media A/B Artifacts:** [`data/h3_cover_ab_20261130/ab_summary.json`](../../data/h3_cover_ab_20261130/ab_summary.json) · [`data/h3_cover_ab_20261130/README.md`](../../data/h3_cover_ab_20261130/README.md)
- **Observable Media:** `$H3_OUTPUT_DIR/Video/h3_cover_ab_20261130/{arm0_ceiling_no_a2_no_router,arm1_release_only_stock_attn,arm2_early_only_no_overdrive,arm3_1pass_joint_av}/`

---

## 1. Pre-Render Parity & Edge Audits (Zero Double-Resampling, Zero Pika Lock-In)

Three independent code audits checked the clean `float32` chain before rendering:

1. **Audio resampling & `sglang` parity (zero double-resampling):**
   - `reference_conditioning.py` (`L290-L309`), `audio_freeze.py` (`L213-L220`), and `<comfy>/comfy_extras/nodes_minimax_h3.py` (`L88-L95`) perform **one** bandlimited sinc resample to `32,000 Hz` when native sample rate differs (`if sr != vae_sr` is skipped once already `32 kHz`), duplicate mono to stereo, strip `abs(mean) > 0.01`, peak-clamp at `0.999` only if `peak > 1.0`, and right-pad zeros to `hop = 800`.
   - **Fixed bugs found during audit:** Enforced exact `0.250 s` grid alignment on `source_start_s` in [`bench/h3_cover.py`](../h3_cover.py) so Pass-1 `MiniMaxH3FreezeAudio` (`40 Hz` snap) never drifts `±8.33 ms` against Pass-2 `TrimAudioDuration` on non-`0.250 s` frame offsets; fixed Pass-1 vs Pass-2 shot-count desync; aligned prompt preamble with `vendor_guides/ref_en.md` (`L210-L310`) and removed trailing punctuation directly after `<|lyrics_end|>`.
   - **Open low-level parity items deferred for tomorrow:** `h3_audio_vae.py` (`L101-L107`) has an unreachable 1D OOM chunked fallback because `<comfy>/comfy/sd.py` (`L1408-L1435`) intercepts OOM into `decode_tiled_`; `torch.backends.cudnn.allow_tf32` (`True` vs `sglang`) was identified as a potential subtle precision delta on AudioVAE convs.
2. **`audio_ref_router.py` verification (`MiniMaxH3AudioRefRouter`):**
   - Confirmed bit-exact pass-through (`gain = 1.0`) and K/V immutability on the clean default path (`melody_clean_level = 1.0`, `MiniMaxH3Sol`).
   - Logged non-default edge hazards for future hardening: `_soften_melody_latents` mixes Gaussian noise into `ref_audio_2` while leaving `seg_t["ref_audio"] = 1.0` (AdaLN timestep mismatch) and carries a 64-bit `torch.Generator.manual_seed` overflow risk (`audio_ref_router.py:277-286`); `context is None` guard gap (`:715`); incompatible `QueryRouter`/`SpatialQueryRouter`/`ExactBlocks`/`BlockSparseAttention`/reverse `FrozenVideoCache` combinations; and `video_audio` `+1` shift.
3. **Zero Pika 6-step hardcoding in core audio nodes:**
   - Verified `audio_ref_router.py`, `audio_refine.py`, `audio_freeze.py`, `h3_audio_vae.py`, and `reference_conditioning.py` contain zero Pika-6 hardcoding (`MiniMaxH3ReleaseReferences` / `PIKA_MANUAL_SIGMAS` only run if explicitly wired).
   - Updated [`bench/h3_cover.py`](../h3_cover.py) so Pass 1 now defaults to **Pure Base** (`use_pika=False`, `BasicScheduler`, opt-in `--pass1-pika`) and exposed `--no-sol` and `--attention-backend` (`"comfy kitchen attention"` vs `"pytorch attention"`, `<comfy>/comfy_extras/nodes_model_advanced.py:404-406`).

---

## 2. Controlled Pair 1 A/B Results (`jazz_soul_ref` x `male_folk_blues`)

All `4` arms ran identically on `seed=420242`, `243f` (`10.125 s`, `1024x768`, `28` Base steps), using raw `<Audio 1>` (`jazz_soul_ref.mp3 @ 39.00..43.75 s`) and `<Audio 2>` (`male_folk_blues.mp3 @ 24.75 s`), with `MiniMaxH3Sol(verbose=True)` and `comfy kitchen attention`. Arms `0–2` shared a Pika-6 Pass-1 kinematic scaffold (explicitly tested vs zero-Pika Pure Base-28 Joint AV in Arm `3`):

| Row | Time | RMS | Crest | Dyn | L/R Mid | L/R High | Clip | `<120` | `120-300` | `300-1k` | `1-3k` | `3-8k` | `8-16k` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_jazz_39_4375` (`<Audio 1>`) | - | `-15.6` | `15.4` | `7.1` | `+0.74` | `+0.87` | `0` | `-3.1` | `-8.2` | `-5.3` | `-12.3` | `-21.4` | `-25.7` |
| `old_fresh_25x` (`timbre_late=2.5`) | - | `-16.0` | `15.9` | `9.2` | `+0.61` | `+0.22` | `0` | `-5.8` | `-8.4` | `-3.4` | `-9.3` | `-21.0` | `-28.3` |
| `arm0_ceiling` (`--no-audio2 --no-router`) | `514.4s` | `-15.4` | `15.4` | `10.4` | `+0.71` | `+0.42` | `11` | `-4.8` | `-8.2` | `-3.9` | `-10.0` | `-21.6` | `-28.0` |
| `arm1_rel_only` (`all gains=1.0 @ 0.40`) | `510.3s` | `-15.9` | `15.8` | `10.4` | `+0.68` | `+0.35` | `5` | `-5.9` | `-7.9` | `-3.4` | `-9.6` | `-21.3` | `-27.8` |
| `arm2_early_no25` (`1.6/0.0/0.5/1.0 @ 0.40`) | `510.2s` | `-16.2` | `16.2` | `10.1` | `+0.69` | `+0.24` | `1` | `-5.1` | `-8.5` | `-3.7` | `-9.6` | `-22.0` | `-28.3` |
| `arm3_1pass_av` (Base-28 1-pass Joint AV) | `514.2s` | `-16.1` | `15.8` | `9.5` | `+0.70` | `+0.22` | `0` | `-6.2` | `-7.8` | `-3.4` | `-9.0` | `-21.6` | `-28.7` |

### Direct Listening & Structural Conclusions

1. **Tin-can signature is inside Base H3 / attention / AudioVAE — NOT the cover plumbing:**
   - Even **Arm 0** (vanilla `unet_ref2va`, no `<Audio 2>`, no `MiniMaxH3AudioRefRouter`, no `QueryRouter`) and **Arm 3** (single-pass Base-28 Joint AV, zero Pika, zero frozen Pass-1 video) exhibit the exact same tonal shift relative to raw `<Audio 1>`: sub-bass `-1.7..-3.1 dB`, `300-3k Hz` midrange bump `+1.4..+3.3 dB`, top-octave `8-16 kHz` rolloff `-2.1..-3.0 dB`, and stereo high-frequency decorrelation (`LRh +0.87 -> +0.22..+0.42`).
   - Owner listening confirmed both `arm0..2` (`pass2_cover_audio_00001.flac`) and `arm3` (`cover_1pass_00001-audio.mp4`) carry the same tin-can / compressed sound.
2. **Router logit bias strictly hurts high-band stereo coherence:**
   - Any non-`1.0` `MiniMaxH3AudioRefRouter` gain bias (`arm2` `LRh=+0.24`, prior `2.5x` `LRh=+0.22`) drops high-frequency stereo coherence further below neutral stock attention (`arm1` `LRh=+0.35`, `arm0` `LRh=+0.42`), while neutral `1.0` release-only routing (`arm1`) still tracks the melody cleanly.
3. **1-Pass Base Joint AV works cleanly without Pass 1:**
   - `arm3_1pass_av` kept clean visual lip-sync and rhythmic cadence in a single Base-28 Joint AV pass without Pass-1 video freezing (`cover_1pass_00001-audio.mp4`).

---

## 3. Next Isolation Steps (`2026-12-01`)

Ordered from fastest/cheapest falsifier to slowest:

1. **AudioVAE roundtrip & `cudnn.allow_tf32` parity test (`~10 s`, no DiT):** Encode + decode raw `jazz_soul_ref.mp3` and real studio FLACs directly through `MiniMaxH3EncodeReferences` / `MiniMaxH3DecodeAudio` (`tf32=True` vs `False`), measuring 6-band PSD, `LRh`, and listening directly for whether `AudioVAE` itself introduces the `-2.5 dB` `8-16 kHz` drop and `+0.87 -> +0.42` `LRh` decorrelation.
2. **Pure dense PyTorch Base-50 control (`--no-sol --attention-backend "pytorch attention" --steps 50 --no-audio2 --no-router`):** Eliminate `MiniMaxH3Sol` sparse/quantized routing, `comfy kitchen attention` fp8/scaled kernels, and `28` vs `50` steps in a single `ref2va` render to test whether Sol or Kitchen causes the `1-3 kHz` bump / `LRh` collapse.
3. **Real non-AI studio audio + acoustic-prior prompt control:** Test whether AI-synthesized MP3 references (`jazz_soul_ref` / Lyria) + sparse `"club stage"` prose push H3 toward a small PA/live-room EQ vs a dry lossless studio vocal/instrumental `<Audio 1>` + explicit close-mic dry studio visual/audio grounding.
4. **Deferred code hardening (after audio quality is solved):** Fix `audio_ref_router.py` (`_soften_melody_latents` AdaLN mismatch + seed overflow, `:715` `context is None`, `video_audio` `+1` shift) and clean up unreachable 1D OOM chunking in `h3_audio_vae.py`.
