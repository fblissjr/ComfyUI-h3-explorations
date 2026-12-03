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
- **Ref2VA total audio budget (`REF2VA_MAX_AUDIO_SECONDS`):** `sum(ref_audio_durations) <= 15.0 s` (`<= 3` `<Audio>` clips per `coderef/MiniMax-H3/README.md`; for `243f = 10.125 s`, `<Audio 1> <= 4.875 s`, so `4.750 s + 10.125 s = 14.875 s` leaves `0.125 s` headroom). Matching SGLang (`max_duration_seconds = frame_count / fps`), `reference_conditioning.py::_prepare_audio` also caps each standalone `<Audio N>` at `frame_count / 24` (`8.000 s` at `192f`), so preflight fails explicit trims and warns on untrimmed sources longer than the target clip.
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

- **Proven `<Audio 1>` vs. `<Audio 2>` Cover Law (`2026-12-01`..`12-03`):** Under `MiniMaxH3AudioRefRouter` (Regime A `end_percent = 0.40`, or Regime B `split_block = 38`, `melody_end_percent = 0.48` with `<Audio 2>` level-matching/bass-cut for cross-key pop mixes; note `kurt_espresso_raw_243f` was `1` good draw in `4`) or 1-pass `dual_channel_cover`, **`<Audio 1>`'s natural full-mix balance (voice + band together), headroom, crest (`>= 13 dB`), and `3-8 kHz` air (`>= -19 dB`) govern output timbre**. Never place an ultra-dry `-65 dBFS` isolated vocal stem in `<Audio 1>` (dead-booth a cappella trap); clean natural-mix `<Audio 1>` yields open `-19.8..-20.1 dBFS` / `16.9..19.1 dB`-crest acoustic covers even when raw `<Audio 2>` is hot/brickwalled (`-7.6 dBFS` RMS, `+1.41 dBFS` peak, `8-9 dB` crest).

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
