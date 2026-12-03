# MiniMax H3 Audio Rules & Preflight Specification

> Generated from [h3_audio_rules.py](../../h3_audio_rules.py) by [bench/check_audio_rules.py](../../bench/check_audio_rules.py) (`--write` / `--check`).
> Sibling specification: [MiniMax H3 Frame, Latent-Step, and Audio-Clock Rules](h3_frame_rules.md) (`h3_rules.py`).

Every MiniMax H3 audio lane (`ref2va` `<Audio N>`, `MiniMaxH3FreezeAudio`, `MiniMaxH3FreezeAudioChannel`, `MiniMaxH3UnfreezeAudioChannel`, `MiniMaxH3GuideLatent`, `MiniMaxH3SoundCues`, `MiniMaxH3AudioRefRouter`, `MiniMaxH3DecodeAudio`) obeys one shared physical contract defined in code inside [`h3_audio_rules.py`](../../h3_audio_rules.py). Pre-queue verification runs through the unified any-to-any inspector [`bench/preflight_transform.py`](../../bench/preflight_transform.py) (`h3_rules.py::audit_video_target` + audio checks) and [`bench/preflight_audio.py`](../../bench/preflight_audio.py).

---

## 1. Core AudioVAE & DiT Architecture Contract

| Parameter | Authoritative Value | Code Owner / Ground Truth |
| :--- | :--- | :--- |
| **Waveform sample rate** | **`32,000 Hz`** (`float32` PCM) | `h3_audio_rules.py::AUDIO_SAMPLE_RATE`, `comfy/ldm/minimax/audio_vae.py::MiniMaxH3AudioVAE` |
| **AudioVAE hop size** | **`800` samples** (`encoder_rates = (2, 4, 4, 5, 5)`) | `h3_audio_rules.py::AUDIO_HOP_LENGTH`, `comfy/sd.py::VAE` |
| **Audio latent clock** | **`40 Hz`** (`25 ms` per step; never `25 Hz`) | `h3_audio_rules.py::AUDIO_LATENT_FPS`, `comfy_extras/nodes_minimax_h3.py::AUDIO_LATENT_FPS` |
| **Latent tensor shape** | `[B, 32, 2, T]` stereo channel-major (`T` @ `40 Hz`) | `comfy/ldm/minimax/audio_vae.py::MiniMaxH3AudioVAE` |
| **Mono-VAE + Spatial-RoPE L/R** | VAE encodes/decodes L and R **independently as `[B*2, 1, L]` mono**; DiT `pack_audio` emits `[2*T, 32]` (`L_0..L_{T-1}`, then `R_0..R_{T-1}`) with RoPE `h=0`, `w=w_low` (L) / `w=w_high` (R) | `comfy/ldm/minimax/model.py::MiniMaxH3Model` |
| **AudioVAE posterior** | Deterministic `mean_proj` (posterior mean only; no random reparameterization sample) | `comfy/ldm/minimax/audio_vae.py::MiniMaxH3AudioVAE` |
| **Video / Audio clock ratio** | `FRAME_RESCALE = 5/3` (`40` / `24`; `3` video frames = `5` audio tokens = `125 ms`) | `h3_audio_rules.py::FRAME_RESCALE_EXACT`, `h3_rules.py::AUDIO_LATENT_RATE` |
| **Flow noise shifts** | `shift_video = 12`, `shift_audio = 3` (audio carry scale = `4x`); `AUDIO_COND_TIMESTEP = 1` | `h3_audio_rules.py::VIDEO_SHIFT`, `h3_audio_rules.py::AUDIO_SHIFT` |
| **Unity-gain VAE decode** | Decode via `MiniMaxH3DecodeAudio` (`level='raw'` or `'clip_guard'`); core `VAEDecodeAudio` crushes audio by `std * 5.0` when `std > 0.20` (`> -14 dBFS`) | [`h3_audio_vae.py`](../../h3_audio_vae.py) (`h3_audio_vae.py::MiniMaxH3DecodeAudio`) |

---

## 2. Frame Grids (`39 + 51m` vs. `4+1` `17n + 5`) & Multi-Clock Alignment

For any video generation (`length > 1`), H3 uses a causal Video VAE with `[1, 4, 4, 4, 4]` temporal compression (`17n + 5` frames -> `5n + 2` video latent steps) alongside `40 Hz` audio (`round(frames / 24 * 40)` tokens). The two clocks land on exact integers **only when `frames % 17 == 5` AND `frames % 3 == 0`**, giving **`39 + 51m`**:

- **Dual-clock required (`DUAL_CLOCK_FRAMES`):** all chained loops, `MiniMaxH3AudioFreezeSong`, `masked_v2v`, and `bench/h3_cover.py` (`39, 90, 141, 192, 243, 294, 345`).
- **Off-grid standalone (`17n + 5` up to `362`):** valid **only** for standalone single-window clips with no seam (`frames % 3 != 0` rounds `audio_t` by `±1/3` token = `±8.33 ms` = `±267` samples at `32,000 Hz`).
- **Ref2VA audio reference budget (`REF2VA_MAX_AUDIO_CLIPS = 3`, `REF2VA_MIN_CLIP_SECONDS = 2.0`, `REF2VA_MAX_AUDIO_SECONDS = 15.0`):** At most `3` `<Audio N>` clips (`2–15 s` each) with `sum(ref_audio_durations) <= 15.0 s` (`coderef/MiniMax-H3/README.md`; e.g., `4.50 + 8.00 + 2.50 = 15.00 s` for a 3-ref `192f` split, or `4.750 + 10.125 = 14.875 s` for 2-ref `243f`). Matching SGLang (`max_duration_seconds = frame_count / fps`), `reference_conditioning.py::_prepare_audio` also caps each standalone `<Audio N>` at `frame_count / 24` (`8.000 s` at `192f`) and logs a warning on truncation; `audit_timing` emits `FAIL ref_audio_exceeds_target_duration` on explicit trims and `WARN` on untrimmed sources past target length (skipped on stock core `MiniMaxH3ReferenceToVideo` native sockets, which do not apply that cap).
- **Pre-resample margin (`RESAMPLE_MARGIN_SECONDS`):** non-`32 kHz` sources must pass `target_duration + 0.05 s` into the Hann-windowed sinc resampler (`comfy.audio.resample`) and trim post-resample to `round(duration * 32000)` (`reference_conditioning.py::_encode_ref_audio_aligned`).

### Canonical `39 + 51m` Dual-Clock Table (`h3_audio_rules.py::DUAL_CLOCK_FRAMES`)

| `frames` | Duration (`24 fps`) | `17`-Frame `[1,4,4,4,4]` Clips | Video Latent Steps (`5n + 2`) | Audio Latent Tokens (`40 Hz`) | Exact `32 kHz` Samples | Standard Role |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`39`** | `1.625 s` | `2` + `5f` tail | `12` | `65` | `52,000` | Minimum dual-clock window; short context / short `masked_v2v` shots |
| **`90`** | `3.750 s` | `5` + `5f` tail | `27` | `150` | `120,000` | Standard chained overlap (`workflows/h3_config.py::MASKED_JOB_CONTEXT`) |
| **`141`** | `5.875 s` | `8` + `5f` tail | `42` | `235` | `188,000` | `h3_rules.py::SHORTEST_CHAINED` (`>= 5.0 s` floor on both clocks) |
| **`192`** | `8.000 s` | `11` + `5f` tail | `57` | `320` | `256,000` | Mid-length chain / `8.0 s` window |
| **`243`** | `10.125 s` | `14` + `5f` tail | `72` | `405` | `324,000` | Canonical cover & medium chained window (`10.125 s`) |
| **`294`** | `12.250 s` | `17` + `5f` tail | `87` | `490` | `392,000` | Long chained window (`12.250 s`) |
| **`345`** | `14.375 s` | `20` + `5f` tail | `102` | `575` | `460,000` | `workflows/h3_config.py::LONG_WINDOW` (max chained window; max diffusers `<= 15.0 s` grid) |

### Five-Clock `0.250 s` Grid (`h3_audio_rules.py::FIVE_CLOCK_STEP_SECONDS = 0.250`)

Choosing `source_start_s`, `ref_audio_start_s`, and `ref_audio_dur_s` on **`0.250 s` boundaries** lands on exact integers across all five clocks (`24 fps`, `40 Hz`, `32 kHz`, `44.1 kHz`, `48 kHz`) simultaneously:

| Seconds | `24 fps` Frames | `40 Hz` Audio Tokens | `32 kHz` Samples | `44.1 kHz` Samples | `48 kHz` Samples |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.250 s` | `6` | `10` | `8,000` | `11,025` | `12,000` |
| `0.500 s` | `12` | `20` | `16,000` | `22,050` | `24,000` |
| `1.000 s` | `24` | `40` | `32,000` | `44,100` | `48,000` |
| `4.750 s` | `114` | `190` | `152,000` | `209,475` | `228,000` |

---

## 3. Channel & PCM Normalization Matrix Across Boundaries

| Boundary / Node | `1 ch` (Mono) | `2 ch` (Stereo) | `> 2 ch` (Surround) | DC Removal & Peak Guard |
| :--- | :--- | :--- | :--- | :--- |
| **Typed Ref / Guide** (`reference_conditioning.py`, `guide_latent.py`) | Duplicated `[1,2,L]` (`L == R`) | Native `[1,2,L]` | **Refuses** (`ValueError`) | Subtracts mean if `|dc| > 0.01`; scales by `0.999 / peak` if `peak > 1.0` |
| **FreezeAudio** (`audio_freeze.py`) | Duplicated `[1,2,L]` (`L == R`) | Native `[1,2,L]` | Downmixes (`3/4/5/6/8` ffmpeg coeff or mean) | Subtracts mean if `|dc| > 0.01`; `clip_guard` scales `0.999 / peak` if `peak > 1.0` |
| **Stock Core `VAE.encode`** (`comfy/sd.py`) | Replicated (`pad_channel_value='replicate'`) | Native `[1,2,L]` | **Silently truncates** channels `3..N` | None (also center-crops remainder mod `800` via `vae_encode_crop_pixels`) |
| **Decode (`h3_audio_vae.py::MiniMaxH3DecodeAudio`)** | Outputs `2 ch` | Outputs `[1,2,L]` unity gain | N/A | Optional `clip_guard` at `0.999`; avoids core `VAEDecodeAudio` `std*5.0` crush |

---

## 4. Empirical Input-Health Thresholds (`h3_audio_rules.py::AudioHealthBands`)

Measured across raw, Lyria/AI-MP3, commercially brickwalled `.webm`, acoustic Unplugged, and `AudioVAE`-roundtripped renders ([`bench/results/2026-11-30_zero_prep_cover_ab_and_tincan_isolation.md`](../../bench/results/2026-11-30_zero_prep_cover_ab_and_tincan_isolation.md), [`bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md`](../../bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md), and `data/h3_cover_ab_20261130/ab_summary.json` / `data/h3_cover_proofs_20261201/summary.json`):

| Metric | Healthy / Expected Band | Trigger Threshold (`WARN` / `FAIL`) | Why It Matters in H3 |
| :--- | :--- | :--- | :--- |
| **Integrated RMS** | `-24.0 .. -14.0 dBFS` (nominal `-17.0`) | `WARN` `> -13.5` (`hot_master`) or `< -24.0` (`quiet_input`); `FAIL` `< -45.0` (`silent_audio`) | Commercial `-8..-12 dBFS` masters saturate AudioVAE / bias loudness; quiet refs drag output down. Recommend `AudioAdjustVolume` trim to `-17 dBFS` |
| **Linear Peak / Clipping** | `<= 1.0` (`<= 0 dBFS`), `0` clipped samples | `WARN` `peak > 1.0` (float32 overshoot `peak_over_unity`) or `1..99` clips; `FAIL` `>= 100` flat-topped clips at `peak <= 1.001` | Lossy Opus/AAC inter-sample float32 peaks (`+0.6..+1.4 dBFS`) trigger `clip_guard`; flat-topped `0 dBFS` waveforms embed harsh harmonics |
| **Crest Factor** (`Peak - RMS`) | `>= 13.0 dB` | `WARN` `< 13.0 dB` (`brickwall_crest`) | Squashed masters lack transient headroom before DiT + AudioVAE encode |
| **`3-8 kHz` HF Air** (`10*log10(E_band / E_tot)`) | `>= -19.0 dB` | `WARN` `< -19.0 dB` (`dark_air`; severe `< -21.0 dB`) | Starving `3-8 kHz` (e.g. dark AI MP3 `-21.4 dB`) causes DiT sampling to lift `1-3 kHz` (`+2.3..+3.3 dB`) -> tin-can midrange |
| **`1-4 kHz` Spectral Flatness** | `>= 0.24` | `WARN` `< 0.24` (`boxy_mid_resonance`) | Narrowband mid-frequency spikes / resonant peaks feed through AudioVAE as boxy / honky timbre |
| **DC Offset** | `|mean| <= 0.01` | `WARN` `> 0.01` (`dc_offset`) | Asymmetric DC biases BigVGAN & DAC latent means (auto-removed on typed/freeze boundaries) |
| **Stereo Coherence (`L/R`, `S/M`)** | `LR >= -0.25`, `S/M <= 0.0 dB` | `WARN` `LR < -0.25` (`phase_inverted`) or `S/M > 0.0 dB` (`excess_side_energy`) | Flags phase-swirled stems or anti-phase stereo; note `LR >= 0.995` is safe mono-identical dual-mono |

- **General Multi-`<Audio N>` Spectral, Level & Stereo Laws (`2026-12-01`..`12-03` — applies across all `ref2va` voice, redub, sound-design, and music-cover workflows):**
  - *Late-step (`b: 0.50 -> 0.0`) surviving refs own output openness & balance (`[OBSERVED]`, `n = 1` Base-28 triple, `seed = 420242`, canonical `preflight_audio.py --role output`):* Keeping a full natural mix in `<Audio 1>` gave open acoustics (`Flat 0.470`, `Crest 16.1 dB`, `LR +0.87/+0.75`) but leaked `<Audio 1>`'s groove; dropping full-mix `<Audio 2>` at `40%` to leave **only** a quiet dry vocal in `<Audio 1>` eliminated target-drum bleed but narrowed flatness/crest (`Flat 0.241`, `Crest 14.1 dB`, `3-8 kHz -18.3 dB`, `LR +0.82/+0.41`); and a 3-ref split (`4.50 s` vocal `<Audio 1>` + `8.00 s` vocal `<Audio 2>` dropped @ `40%` + `2.50 s` kept `inst` `<Audio 3>`) recovered openness and air (`Flat 0.321`, `Crest 15.3 dB`, `3-8 kHz -15.3 dB`, `LR +0.77/+0.25`) with zero target-drum bleed, though `10.50 s` of source refs vs. `4.50 s` of `<Audio 1>` pulled styling toward the source. Match sibling `<Audio N>` RMS and performance register within `~1–2 dB`.
  - *Joint stereo (`sigma_a = 1.0 -> 0.0`) vs. parked `dual_channel_cover.py`:* Keep both stereo channels jointly denoised as the reliable default. Note canonical `> 2 kHz` `lr_high` also reaches `+0.25..+0.33` on open full-stereo Base-28 2-pass renders (`kurt_pinky_raw_243f` `+0.29`, `kurt_espresso_raw_243f` `+0.33`, `bjork_stay_b28_2pass_3ref` `+0.25`), so low `lr_high` alone does **not** diagnose tin-can collapse. `dual_channel_cover.py` (bit-exact carry math, but 1-step-stale `x0` + fresh `seed + 1009` noise at unfreeze) is parked after mixed results (Kurt Base-28 `14/28..20/28`: `Flat 0.63..0.74`, `Crest 16.9..19.3 dB`, `LR +0.57..+0.74 / +0.27..+0.42` with late-unfreeze L/R doublet artifacts; `bjork_stay_b16_solo_step8` sounded tin-canny/compressed under 4 confounded variables).
  - *Pure-PyTorch audio prep (`bench/prep_audio.py`, `bench/_lib/audio_prep.py`, vendored `MelBandRoformer`/`BSRoformer`):* General-purpose lossless float32 ingest, stem separation (`inst = mix - vocals`), ITU-R BS.1770 relative active loudness gating, single-resample `32 kHz` `pcm_f32le` five-clock slicing (`ref_audio_1..3` / `freeze_audio`), and honk + breath-valley window ranking.
  - *Explicit `[OPEN]` questions:* (1) confounded root cause of `bjork_stay_b16_solo_step8` tin-can draw (`Base-16` vs. `dual_channel` vs. mid-word truncated isolated vocal `<Audio 1>` vs. solo prompt); (2) unconfounded `Base-16` vs. `Base-28` Euler audio A/B (`workflows/h3_config.py:167-173`); (3) what governs `lr_high` (`+0.25` vs. `+0.75`) across full-stereo renders; (4) recovering `<Audio 1>` likeness in 3-ref without target-drum bleed (`end_percent = 0.35`, `audio_cond_noise_aug < 1.0`, Regime B late boost, or target-artist/neutral `<Audio 3>`) plus cross-song/non-cover generalization; (5) untested zero-fresh-noise `x_L = x_R` `dual_channel` repair.

---

## 5. Non-Blocking Preflight CLIs & Automatic Runner Banners

- **PyAV-first, zero `ffmpeg` `PATH` requirement:** `bench/preflight_audio.py` and `bench/preflight_transform.py` probe and decode `float32` PCM natively via PyAV (`av.open`) and `comfy.audio.resample`, falling back to `ffmpeg`/`ffprobe` only when PyAV/PyTorch are absent.
- **Non-blocking by default (`exit 0`):** Both CLIs print structured `ACTUAL` vs. `H3 EXPECTED` tables (`PASS` / `WARN` / `INFO` / `FAIL`) without blocking exploration or queuing (`--strict` exits `1` on `WARN`/`FAIL`; `--fail-on-error` exits `1` on `FAIL`).
- **Automatic runner visibility (`H3_SKIP_PREFLIGHT=1` opt-out):** `bench/_lib/comfy_client.py::submit_prompt`, `bench/bench_e2e_h3.py`, `bench/preflight_graph.py`, and `bench/h3_cover.py` automatically emit unified Video + Image + Latent + Audio preflight banners to `stderr`/`stdout` (deduplicated per graph SHA-256).

```bash
# Full Any-to-Any Video + Image + Latent + Audio graph & rendered MP4/FLAC inspection
<comfy venv python> bench/preflight_transform.py "$H3_OUTPUT_DIR/Video/cover_proofs_20261201/kurt_espresso_raw_243f/pass2_graph.json" "$H3_OUTPUT_DIR/Video/cover_proofs_20261201/kurt_espresso_raw_243f/cover_muxed.mp4"

# Raw audio slice against Ref2VA / FreezeAudio health bands & multi-clock timing
<comfy venv python> bench/preflight_audio.py "$H3_INPUT_DIR/pinky.webm" --role ref_audio_2 --start 24.0 --duration 10.125 --length 243 --other-ref-dur 4.75
```
