# Zero-Preprocessing Cover A/B & Tin-Can Audio Isolation (`2026-11-30`)

- **lane:** `cover`
- **verdict:** MIXED / TIN-CAN ISOLATED TO DiT — Legacy preprocessing bloat (`17` scripts, `MelBand-RoFormer`, external `ffmpeg`/RMS/`int16` temp WAVs, `relay_db`) was archived by peer session `fbcd73ce` and replaced with zero-preprocessing `bench/h3_cover.py`. Across all `4` controlled Pair 1 A/B arms (`seed=420242`, `243f`, `1024x768`) — **including the Arm 0 `--no-audio2 --no-router` ceiling and Arm 3 `--mode 1pass` Pure Base-28 zero-Pika Joint AV** — the tin-can / mid-compressed signature persisted (`<120 Hz` `-1.7..-3.1 dB`, `300-1k` `+1.4..+1.9 dB`, `1-3 kHz` `+2.3..+3.3 dB`, `8-16 kHz` `-2.1..-3.0 dB`, `LRh` `+0.87 -> +0.22..+0.42`). A subsequent live input-to-`AudioVAE` roundtrip audit ruled out early audio I/O (`LoadAudio` `max_abs_diff = 0.000e+00`, single `32 kHz` sinc resample, exact latent stats, lossless FLAC), `cuDNN`/`TF32` toggles, and `sglang` commit `44a3919` (`#51935`): `MiniMaxH3AudioVAE`'s mono L/R `BigVGAN` explains the baseline `LRh` stereo phase drop (`+0.86 -> +0.47` jazz, `+0.99 -> +0.65` folk) while staying flat `0–3 kHz`, pinning the tin-can EQ hump strictly inside DiT sampling. Metadata verification of `unplugged_covers_fun_2026-11-27` (`u0..u8`) also confirmed those earlier unplugged renders actually ran on `unet_ref2va` (not `unet_fl2va`) with `+8..+10 dB` brighter `3–8 kHz` air (`-11.9..-13.5 dB` vs `-21.6 dB`), focusing `2026-12-01` directly on dense PyTorch Base-50 `--no-sol`, `int8_convrot` vs `fp8_scaled`, `fl2va` vs `ref2va`, and bright non-AI studio audio priors. Meanwhile, `bench/h3_cover.py` now defaults Pass 1 to Pure Base (`use_pika=False`) with `--no-sol` and `--attention-backend` toggles.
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

## 2b. Stage-by-Stage Input → `AudioVAE` → `SaveAudio`, `sglang 44a3919`, & Unplugged Check

After the `arm0..arm3` run, we ran a live stage-by-stage verification from raw MP3s in `$H3_INPUT_DIR` through `LoadAudio`, `TrimAudioDuration`, `comfy.audio.resample`, `minimax_h3_audio_vae_fp32.safetensors`, and `SaveAudio` FLAC:

| Stage / Clip | `<120` | `120-300` | `300-1k` | `1-3k` | `3-8k` | `8-16k` | Dyn | `LRm` | `LRh` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_trimmed_44k1` (`LoadAudio` + `Trim`, `44.1k`) | `-3.4` | `-8.2` | `-4.8` | `-12.5` | `-21.4` | `-25.4` | `7.5` | `+0.74` | `+0.86` |
| `2_comfy_sinc_32k` (`comfy.audio.resample`) | `-3.4` | `-8.2` | `-4.8` | `-12.5` | `-21.4` | `-25.7` | `7.5` | `+0.74` | `+0.86` |
| `3_vae_rt_comfy_default` (`AudioVAE` encode→decode) | `-3.4` | `-8.2` | `-4.8` | `-12.8` | `-22.2` | `-26.8` | `7.4` | `+0.72` | **`+0.47`** |
| `4_vae_rt_sglang_nocudnn` (cuDNN off, TF32 off) | `-3.4` | `-8.2` | `-4.8` | `-12.8` | `-22.2` | `-26.8` | `7.4` | `+0.72` | **`+0.47`** |
| `5_saveaudio_flac_rt` (`32k` stereo `s16` FLAC) | `-3.4` | `-8.2` | `-4.8` | `-12.8` | `-22.2` | `-26.8` | `7.4` | `+0.72` | `+0.47` |
| `6_folk_trimmed_44k1` (`male_folk_blues.mp3`) | `-8.9` | `-7.0` | `-3.5` | `-6.9` | `-19.1` | `-21.7` | `9.6` | `+0.98` | `+0.99` |
| `7_folk_vae_rt` (`AudioVAE` encode→decode) | `-8.7` | `-7.0` | `-3.4` | `-7.2` | `-20.4` | `-23.7` | `9.4` | `+0.96` | **`+0.65`** |
| `u0_ceiling_pika6` (`unplugged_covers_fun_2026-11-27`) | `-9.0` | `-6.2` | `-3.9` | `-8.0` | **`-11.9`** | `-21.6` | - | `+0.76` | `+0.35` |
| `u5_router_raw_pika6` (`unplugged_covers_fun_2026-11-27`) | `-10.0` | `-7.3` | `-3.6` | `-6.9` | **`-12.0`** | `-22.8` | - | `+0.65` | `+0.26` |
| `u8_router_base16_harm` (`unplugged_covers_fun_2026-11-27`) | `-10.2` | `-5.7` | `-3.6` | `-8.3` | **`-13.5`** | `-24.0` | - | `+0.47` | `+0.21` |

1. **Early audio I/O & `AudioVAE` scaling are spotless:**
   - `LoadAudio` (`<comfy>/comfy_extras/nodes_audio.py`) matches `ffmpeg -f f32le` bit-for-bit (`0` sample delta over `6,597,504` samples, `max_abs_diff = 0.000e+00`, zero L/R swap). `comfy.audio.resample` (`44.1k -> 32k`) matches `ffmpeg -ar 32000` within `0.1 dB`.
   - `MiniMaxH3AudioVAE` (`torch.float32`, `<comfy>/comfy/sd.py`) has exact `latents_mean`/`latents_std` parity with upstream `Ref2VA` `audio_vae/config.json`, `MiniMaxH3AV.scale_factor = 1.0`, channel-major `pack_audio`, and `SaveAudio` FLAC `max_abs_diff = 3.05e-05` (`1` LSB, zero channel swap).
2. **Exact split between `AudioVAE` and DiT (cuDNN/TF32 ruled out):**
   - Disabling cuDNN and TF32 (`4_vae_rt_sglang_nocudnn`) gave identical PSD and `LRh` (`z` RMS diff `2.866e-04`, decoded `max_abs = 5.294e-03`).
   - `MiniMaxH3AudioVAE`'s independent mono L/R `BigVGAN` causes the baseline `LRh` stereo phase drop (`+0.86 -> +0.47` jazz, `+0.99 -> +0.65` folk) and `-0.8..-1.1 dB` above `3 kHz`, while staying flat `0–3 kHz`. The tin-can EQ hump (`<120 Hz` `-1.4..-2.8 dB`, `1-3 kHz` `+2.5..+3.5 dB`) enters **strictly inside the DiT**.
3. **`sglang` commit `44a3919` (`#51935`, `2026-11-20`) checked & ruled out:**
   - That commit aligns `Pika-H3-Flex` with (a) `keyframe_fit="source_crop"` (`fl2va` visual-only), (b) `reference_resize_mode="diffusers"` (visual-only, matching our `PIKA_REF_SIZE_POLICY="tiered"`), and (c) `trim_audio_to_video=True` (trims `< 800` trailing samples past `round(num_frames / fps * 32000)` on off-grid frame counts like `124f`). Our `39 + 51m` grid (`243f = 10.125 s`) already hits exact `324,000 = 405 * 800` samples (`0` overrun), and Pure Base `ref2va` without Pika (`arm0`, `arm3`) still produces the tin-can curve.
4. **Early unplugged renders (`$H3_OUTPUT_DIR/Video/unplugged_covers_fun_2026-11-27/`) actually used `unet_ref2va`, not `fl2va`:**
   - Inspected embedded PNG metadata (`u0_ceiling_00001.png`, `u8_router_base16_harm_s24_00001.png`) and [`archive/bench/unplugged_fun_cover.py`](../../archive/bench/unplugged_fun_cover.py): all ran on `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (`unet_ref2va`, `MiniMaxH3Sol`, `u0` Pika-6 LoRA, `u8` Base-16 no LoRA).
   - Their `LRh` (`+0.21..+0.35`) matches today's renders, but their `3–8 kHz` energy (`-11.9..-13.5 dB`) is **`+8..+10 dB` brighter** than today's dark `192 kbps` MP3 `jazz_soul_ref.mp3` runs (`-21.6 dB`).
5. **100% mathematical parity with upstream `sglang` audio pipeline & `AudioVAE` (`reference_encoding.py`, `minimax_h3_audio_vae/audio_vae.py`, `bigvgan.py`, `alias_free.py`):**
   - **Sames:** Native `float32` stereo decode (`max_abs = 0.0` vs `ffmpeg -f f32le`), single Hann sinc resample (`44.1k -> 32k`), right-pad to `hop = 800`, `Encoder` (`d_model=64`, `(2,4,4,5,5)`, `d_latent=2048`, `Snake1d`), `AttnProjection` (8-head causal `SDPA` `fp32`, `[q_bias, zero_k_bias, v_bias]`, `GeGluMlp`, posterior-mean-only `mean_proj`), `(z - latents_mean) / latents_std` + `[2*T, 32]` channel-major packing, and `BigVGAN` (`(5,5,2,2,2,2,2)`, `AMPBlock1`, `SnakeBeta(alpha_logscale=True)`, Kaiser-sinc `Activation1d(k=12)`, `bias=False`, `clamp_(-1, 1)`).
   - **Diffs (none affecting audio quality):** (a) ComfyUI folds `weight_norm` at checkpoint conversion (equivalent in `fp32`); (b) `sglang`'s `_conv1d`/`_depthwise` Triton replicas are ROCm-only (CUDA runs eager convs); (c) `sglang`'s `_AudioVAEDeterminismContext` (`cudnn=False, tf32=False`) gave `z_rms_diff = 2.866e-4` and identical PSD/`LRh`; (d) `reference_conditioning.py` DC (`>0.01`) and `clip_guard` (`>1.0`) did not trigger (`mean = 0.0031, peak = 0.9775/0.9987`); (e) measured `+0.05 s` pre-resample margin + `324,000` post-cap vs `sglang` `-t` pre-trim on `male_folk_blues.mp3` (`24.75..34.875 s`): both `(2, 324000)`, **`323,994 / 324,000` (`99.998%`) bit-identical (`0.000e+00`)**, with only the last `6` samples (`0.1875 ms`, `323994..323999`) differing (`max_abs = 0.0467`) — kept as-is to avoid `+1`-sample overshoot extra hops and tail zero-pad click.

---

## 3. Next Isolation Steps (`2026-12-01`)

`AudioVAE` roundtrip and `cudnn`/`tf32` are now ruled out; start directly inside the DiT:

1. **Dense PyTorch Base-50 & `fp8_scaled` control:** Run `bench/h3_cover.py --no-sol --attention-backend "pytorch attention" --steps 50 --no-audio2 --no-router` (plus compare `int8_convrot` vs `minimax_h3_ref2va_pruned_fp8_scaled.safetensors`) to test whether `MiniMaxH3Sol`, `comfy kitchen attention`, `int8_convrot` quantization, or 28 steps drives the `1–3 kHz` bump and `<120 Hz` cut.
2. **`fl2va` vs `ref2va` + bright non-AI studio audio prior A/B:** Compare `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`T2VA` / `FL2VA` first-frame singing — noting `fl2va` lacks trained `t < 0` `<Audio 1>` conditioning) against `unet_ref2va` (with and without `<Audio 1>`), alongside bright real non-AI lossless studio audio (matching `unplugged_covers_fun_2026-11-27`'s `-12 dB` `3–8 kHz` sparkle vs dark `jazz_soul_ref.mp3`) and dry close-mic studio room grounding.
3. **Deferred code hardening (after DiT audio quality is resolved):** Fix `audio_ref_router.py` (`_soften_melody_latents` AdaLN mismatch + seed overflow, `:715` `context is None`, `video_audio` `+1` shift) and clean up unreachable 1D OOM chunking in `h3_audio_vae.py`.
