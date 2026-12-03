# H3 AudioVAE, Dual-Shift Scheduler, MM-RoPE Stereo & Cross-Modal AV Relay

Standing architectural reference for MiniMax H3's audio stack across upstream `sglang`, `diffusers`, the release repository (`coderef/MiniMax-H3/`), and ComfyUI core (`comfy/ldm/minimax/`).

**Related core pages & pack nodes:**
- [`h3_frame_rules.md`](h3_frame_rules.md): fixed `24 fps` video and `40 Hz` audio clocks (`FRAME_RESCALE = 5/3`), causal `17n + 5` chunks, and `39 + 51m` dual-clock seam grid.
- [`h3_audio_freeze.md`](h3_audio_freeze.md): `audio_freeze.py::MiniMaxH3FreezeAudio` (`NestedTensor` `video = 1`, `audio = 0` mask) and `h3_audio_vae.py::MiniMaxH3DecodeAudio` (`raw` / `clip_guard` unity decode).
- [`h3_references.md`](h3_references.md): typed `<Picture N>` / `<Video N>` / `<Audio N>` references and `reference_noise.py::MiniMaxH3ReferenceNoise`.

---

## 1. `H3-AudioVAE`: Asymmetric `DAC` Encoder + Causal `AttnProjection` + `BigVGAN-v2` Decoder + `VA-VAE`

Unlike symmetric neural codecs (`Descript Audio Codec`, `EnCodec`, or `Oobleck`), `H3-AudioVAE` (`coderef/MiniMax-H3/README.md:144-148`, `coderef/MiniMax-H3/Ref2VA/audio_vae/dac_audio_vae.py:134-214`, `comfy/ldm/minimax/audio_vae.py:374-443`) is a continuous 1D waveform VAE in the `Make-An-Audio 2` / `EzAudio` / `CosyVoice` lineage, paired with `VA-VAE` latent alignment.

### Module & Parameter Layout (`FP32`, `1,087` tensors)

Checkpoint: `$H3_MODEL_STORE/MiniMaxAI_MiniMax-H3/audio_vae/diffusion_pytorch_model.safetensors` (`coderef/MiniMax-H3/audio_vae/config.json:1-125`).

| Module | Trainable params | Architecture & source |
| :--- | :--- | :--- |
| `encoder` | `73,714,816` | `DAC` `WNConv1d` + periodic `Snake1d` (`x + sin^2(alpha * x) / alpha`) `ResidualUnit`s at `dilations = (1, 3, 9)`, `encoder_dim = 64`, `encoder_rates = [2, 4, 4, 5, 5]` (`hop_length = 800`, `32000 / 800 = 40 Hz` / `25 ms`), widening `64 -> 128 -> 256 -> 512 -> 1024 -> 2048` (`coderef/MiniMax-H3/Ref2VA/audio_vae/dac_audio_vae.py:83-131`) |
| `pre_block` | `12,670,304` | `AttnProjection` (`coderef/MiniMax-H3/Ref2VA/audio_vae/dac_attn_proj.py:28-88`): single-layer, `8`-head strictly causal `CausalAttention` (`is_causal = True`, `zero_k_bias`) compressing `2048 -> 32` via head-mean + `adaptive_avg_pool1d` + parallel `Linear(2048, 32)` skip + `GeGluMlp(32, 64)` |
| `mean_proj` / `logs_proj` | `1,056` each | `Conv1d(32, 32, 1)`. `logs_proj` is stored from KL training but unused at inference: `encode` returns the deterministic posterior mean (`comfy/ldm/minimax/audio_vae.py:405-408`) |
| `dec_in_proj` | `67,584` | `Conv1d(32, 2048, 1)` (`comfy/ldm/minimax/audio_vae.py:410`) |
| `decoder` | `64,868,721` (`+ 3,048` FIR buffers) | Asymmetric NVIDIA `BigVGAN-v2` (`decoder_dim = 1024`, `7` upsample stages `[5, 5, 2, 2, 2, 2, 2]` = `800x`, `AMPBlock1` `resblock_kernel_sizes = [3, 7, 11]`, `dilations = [1, 3, 5]`, Kaiser-sinc anti-aliased `Activation1d` + log-scale `SnakeBeta`, `use_tanh_at_final = False`, `use_bias_at_final = False`, clamped to `[-1, 1]`; `comfy/ldm/minimax/audio_vae.py:277-370`) |
| **Total** | **`151,323,537`** | Dual-mono (`audio_channel = 1`), stereo via independent `B * 2` channel batching |

SGLang wraps reference audio encoding in `_AudioVAEDeterminismContext` (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/reference_encoding.py:59-103`), disabling `TF32`, `cuDNN`, and Flash/MemEff SDP so encoded audio latents are deterministic across runs. **Verified parity (`2026-12-01`):** `reference_conditioning.py::_encode_ref_audio_aligned` (`+0.05 s` Kaiser sinc margin -> post-resample cap), `comfy/ldm/minimax/audio_vae.py`, and `h3_audio_vae.py` match `sglang`'s `audio_vae.py` and `bigvgan.py` mathematically (`323,994 / 324,000` samples bit-identical `0.000e+00`, tail `6` samples `max_abs = 0.0467`; see [`bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md`](../../bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md)).

### Speech-Codec `40 Hz` Ancestry vs. `MiniMax-Music-3`

- **`16 kHz` / `32 kHz` `40 Hz` speech heritage:** `DacAudioVAE` (`coderef/MiniMax-H3/Ref2VA/audio_vae/dac_audio_vae.py:177-202`) hardcodes only two valid sample rates: `16000` (`[5, 5, 2, 2, 2, 2]` = `400` hop = `40 Hz`) and `32000` (`[5, 5, 2, 2, 2, 2, 2]` = `800` hop = `40 Hz`). Passing `44100` raises `ValueError`. This reflects a `16 kHz` / `25 ms` speech codec extended by one `2x` BigVGAN stage to `32 kHz` (`16 kHz` Nyquist) for full-band AV soundtracks.
- **Direct contrast with sibling `MiniMax-Music-3`:** `coderef/diffusers/src/diffusers/models/autoencoders/minimax_music3_vocoder.py:71-115` (`MiniMaxMusic3Vocoder`) uses a symmetric `DAC` `Snake1d` + `tanh` Flow-VAE at `44.1 kHz`, `[8, 8, 4, 2]` = `512` hop (`~86.13 Hz`), and `128` channels (`64` per ear, `11,025` floats/s). H3's `2 x 32 x 40 Hz` (`2,560` floats/s, `~4.3x` smaller) keeps a `15 s` stereo track to `1,200` DiT rows.

### `VA-VAE` Anisotropic Channel Spectrum

`coderef/MiniMax-H3/README.md:148` notes that `H3-AudioVAE` follows `VA-VAE` (Yao et al., *LightningDiT*), aligning continuous VAE latents to improve DiT learnability. The stored per-channel statistics in `coderef/MiniMax-H3/audio_vae/config.json:57-125` show a strongly anisotropic PCA-like spectrum:

- `27` channels cluster tightly in `latents_std` `[1.492, 1.958]` (minimum `1.492` on `ch 14`).
- `5` outlier channels carry high variance: `ch 15` (`3.299`), `ch 5` (`2.779`), `ch 1` (`2.763`), `ch 8` (`2.634`), and `ch 10` (`2.506`).

Because `decode` unnormalizes via `z = z_norm * std + mean` (`comfy/ldm/minimax/audio_vae.py:420-422`), any waveform-space gradient `dL/dz_norm` backpropagated through the decoder scales up to `~2.21x` (`(3.299 / 1.492)^2 ~ 4.9x` squared-step weight) stronger on those `5` semantic/energy channels than on `ch 14`.

---

## 2. Dual-Mono Codec + 3D MM-RoPE Stereo Spatialization Inside the `33B` Shared DiT

`H3-AudioVAE` processes Left and Right channels independently with identical weights (`coderef/MiniMax-H3/README.md:146`, `comfy/ldm/minimax/audio_vae.py:419`, `comfy/ldm/minimax/audio_vae.py:436`). All stereo correlation, room width, and visual-to-audio panning are synthesized inside the `H3-Omni-Transformer`.

- **3D MM-RoPE `(t, h, w)` stereo pinning:** In `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py:200-204` and `comfy/ldm/minimax/model.py:124-130`, both stereo channels share `t = cursor + [0 .. audio_t - 1]` and `h = 0`, while:
  - Left-ear rows (`0 .. audio_t - 1`) are pinned to `w = w_grid[0]` (left edge of the video frame).
  - Right-ear rows (`audio_t .. 2 * audio_t - 1`) are pinned to `w = w_grid[-1]` (right edge of the video frame; `<Video N>` refs use `r_w_grid[0]` / `r_w_grid[-1]` at `comfy/ldm/minimax/model.py:461`).
- **Single-stream `33B` shared QKV / FFN trunk:** `H3-Omni-Transformer` (`coderef/MiniMax-H3/README.md:152-158`, `coderef/sglang/python/sglang/multimodal_gen/configs/models/dits/minimax_h3.py:106-137`) has `50` DiT blocks + `2` `TokenRefiner` blocks (`hidden_size = 5376`, `56` heads x `128`, `ffn_hidden_size = 14336`), with `~20B` shared weights and `~13B` in `3`-modality AdaLN branches (`text = 1`, `visual = 0`, `audio = 2`). Attention QKV and SwiGLU FFN contain zero modality-separate parameters, so a visual sound source on screen-left or screen-right sits at small relative horizontal RoPE distance to the corresponding ear's audio tokens.
- **Unreleased `VDN-H3` hybrid/sparse attention:** The native sparse attention noted in `coderef/MiniMax-H3/README.md:158` is implemented in SGLang as `VDN-H3` (`coderef/sglang/python/sglang/multimodal_gen/configs/models/dits/minimax_h3_vdn.py:14-32`, `coderef/sglang/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3_vdn_attention.py:140-168`). It combines chunked window softmax (`chunk = 5` latent frames = `17` pixel frames, `radius = 1`, dense anchor frames `0` and `F - 1`) with a Gated DeltaNet (`vdn_solve`) linear-attention branch **on video rows only**, keeping audio and text tokens in exact dense attention.

---

## 3. `MiniMaxH3Scheduler`: Dual-Shift Rectified Flow (`12.0` vs. `3.0`) & Step-Window Geometry

`coderef/diffusers/src/diffusers/schedulers/scheduling_minimax_h3.py:15-48`, `coderef/diffusers/src/diffusers/schedulers/scheduling_minimax_h3.py:162-224`, and `coderef/MiniMax-H3/audio_scheduler/scheduler_config.json:1-5` define deterministic (`eta = 0`) Rectified Flow Euler with the SD3 exponential log-SNR shift:

```text
sigma' = (s * base) / (1 + (s - 1) * base)
```

Three conventions differ from stock Diffusers `FlowMatchEulerDiscreteScheduler`:
1. **Data-ward velocity:** `v = x0 - eps` (`x0 = x_t + sigma * v`); ComfyUI negates outputs at `comfy/ldm/minimax/model.py:823` to match ComfyUI's noise-ward convention.
2. **Clean-ward AdaLN timestep:** `t = 1 - sigma` in `[0, 1]`, where `t = 1.0` is clean (`AUDIO_COND_TIMESTEP = 1.0`, `VISUAL_COND_TIMESTEP = 0.999`; `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/denoise_loop.py:35-42`, `comfy/ldm/minimax/model.py:34-35`).
3. **Terminal-zero-included `linspace(1, 0, N)`:** `N` knots drive `N - 1` model evaluations (`"blend"` vs. `"velocity"` float32 rounding matters for distilled heads; `stochastic_sampling = True` fresh-noise re-noising is for `DMD` / Pika H3 Flex `6`-step adapters, `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/release_metadata.py:50-68`).

### Dimensionality Shift (`shift_v = 12.0` vs. `shift_a = 3.0`)

Following SD3's dimensionality-shift scaling (`s ~ sqrt(D)`), a `5-15 s` `768p` video target spans `~3M-9.6M` latent floats (`32k-100k` rows x `96`), whereas stereo audio spans `12.8k-38.4k` floats (`400-1,200` rows x `32`, `~250x` smaller). The `4:1` shift ratio creates strongly asynchronous denoising progress across normalized `base` (`1.0 -> 0.0`):

```text
base   step (50-knot)  step (40-knot)  sigma_v (s=12)  sigma_a (s=3)  phase note
----   --------------  --------------  --------------  -------------  --------------------------------------------------
1.00   step 00 / 49    step 00 / 39    1.000           1.000          pure noise start
0.70   step 15 / 49    step 12 / 39    0.966           0.875          end of SGLang Cache-DiT global layout window
0.50   step 25 / 49    step 20 / 39    0.923           0.750          50% of steps; audio already well past layout lock
0.25   step 37 / 49    step 30 / 39    0.800           0.500          75% of steps; sigma_a = 0.50 is NOT halfway
0.08   step 45 / 49    step 36 / 39    0.511           0.207          late acoustic/detail refinement
```

SGLang's Cache-DiT audit (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/constants.py:59-67`) explicitly records that reusing DiT residuals before step `15` (of `50`, `base ~ 0.70`) changes the global layout of the sample. Any audio guidance schedule thresholded on `sigma_a` must account for `shift_a = 3.0`: stopping at `sigma_a = 0.50` steers through `75%` of all steps (`base = 0.25`), whereas a true `50%` early-stop is `sigma_a = 0.75` and a layout-only stop is `sigma_a ~ 0.85-0.88`.

### ComfyUI `ModelSamplingAV` Carry Algebra (`audio_scale = 4.0`)

To drive both streams through a single ComfyUI video-sigma sampler loop, `ModelSamplingAV` (`comfy/model_sampling.py:338-352`) carries the audio stream scaled by `s = audio_scale = shift_v / shift_a = 4.0` as `z_a_carried = (1 - sigma_v) * (s * x_a) + sigma_v * eps_a`. Outside model wrappers, `MiniMaxH3Model.forward` multiplies `x[1]` by `sigma_a / sigma_v` (`comfy/ldm/minimax/model.py:674-685`) so hooks and the DiT see the exact native audio state `(1 - sigma_a) * x_a + sigma_a * eps_a`, while sampler-level `denoised_a` callbacks (`post_cfg_function` and [`step_x0_observer.py`](../../step_x0_observer.py) at `step_x0_observer.py:23-24`) still hold `s * x0_a = 4.0 * x0_a` and **must divide by `audio_scale` (`4.0`)** before passing intermediate audio latents to `MiniMaxH3DecodeAudio` (core `process_latent_out` only divides by `4.0` once at sample completion). See [`h3_audio_rules.md`](h3_audio_rules.md) for the preflighted contract.

---

## 4. Training-Data Clues, `audio_cond_noise_aug`, and the Cross-Modal AV Relay

1. **`Qwen3-VL-32B` is deaf; audio is DiT-only:** `coderef/MiniMax-H3/README.md:120` confirms that `Qwen3-VL-32B` (layer `50`) encodes text and visual inputs only; audio is encoded solely by `H3-AudioVAE` and read inside the DiT. `<Audio N>` is literal text to Qwen, bridged online by MiniMax's hosted `H3-Context-IR` (`coderef/MiniMax-H3/README.md:395-420`), which writes out `<Audio N>` roles (`partially_copy` vs. `reference`), `11`-language `<d>[Lang] ...</d>` dialogue, `overall_soundscape`, and `non_diegetic_music`.
2. **Cinema `24 fps` + broadcast `32 kHz` corpus & admission rules:** `24 fps` video and `40 Hz` audio were co-designed around the exact rational ratio `40 / 24 = 5 / 3` (`_FRAME_RESCALE` in `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py:30-36`, `constants.py` at `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/constants.py:30-40`). In `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py:235-290`, `MINIMAX_H3_TASK_PROFILES` admits `keyframe` (`t >= 0`) for `image` only and `audio` strictly as `role = "reference"` (`t < 0` in `Ref2VA`, plus automatic soundtrack extraction on `<Video N>`). This explains why `t < 0` `ref_audio` is native in-distribution while `t >= 0` `cond_audio` was never trained upstream.
3. **Native `audio_cond_noise_aug` knob already wired in ComfyUI core:** Just as `reference_noise.py::MiniMaxH3ReferenceNoise` (`reference_noise.py:43-55`) sets `payload["visual_cond_noise_aug"]`, ComfyUI core already reads `minimax_audio_cond_noise_aug` into `payload["audio_cond_noise_aug"]` (`comfy/model_base.py:2282-2286`, `comfy/ldm/minimax/model.py:582-593`, `comfy/ldm/minimax/model.py:747-750`), matching SGLang's `audio_cond_noise_aug_for_inference` (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py:140-206`). Lowering `audio_cond_noise_aug` below `1.0` mixes `aug * r + (1 - aug) * noise` (fresh CPU generator seeded `seed + 1` per audio reference block) and sets `ref_audio` AdaLN timestep to `max(t_a, aug)`, providing an upstream-trained lever to soften fine accompaniment or prosody leakage from a reference clip while retaining coarse voiceprint timbre.
4. **2-Pass Cross-Modal AV Relay (`Audio -> Video -> Cover Audio`, with optional Pass 3; see [`../cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md)):** Because all `50` DiT blocks share QKV/FFN weights and steps `0..15` (`base = 1.0 -> 0.70`) lock global layout, pinning one modality near `t = 1.0` steers the other while it is still at `87%-97%` noise:
   - **Pass 1 (`Audio -> Video`):** `audio_freeze.py::MiniMaxH3FreezeAudio` (`audio_freeze.py:1-55`) pins the raw target track at `t = 1.0` alongside `<Picture 1..N>` and plain `<d>[Language] ...</d>` lyrics (because Qwen is audio-deaf) to generate a cadence- and phoneme-locked stage video (`pass1_video.latent`).
   - **Pass 2 (`Video + Dual/Tri <Audio> -> Target Audio`):** Freezing that Pass-1 video via `audio_refine.py::MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0)` at `VISUAL_COND_TIMESTEP = 0.999` lets the subject's frozen lips anchor tempo into pure-noise target audio generation (`<Audio 1>` timbre reference + `<Audio 2>` melody/prosody scaffold released at `end_percent = 0.40` + optional `<Audio 3>` persistent instrumental/ambience bed), then lossless `-c:v copy` muxes Pass-1 video with Pass-2 `.flac` (adding a Pass-3 `Audio -> Video` pass only when visual instrument motions need re-syncing).

---

## 5. Confirmed Runtime Physics, Node Fixes & Open Questions (`2026-12-03`)

Applies across **all** H3 `ref2va` / audio-conditioned tasks (voice cloning, redubbing, sound design, music videos, and music covers), separating **`[CONFIRMED]`** code-verified contracts from **`[OBSERVED]`** finite-sample measurements and **`[OPEN]`** unresolved questions:

### 5.1 `[CONFIRMED]` Code-Verified Contracts & Node Hardening (`f46d12b2`, `9be2dbbb`, `71e86bf4`, `9e0bc1aa`)
- **Standalone `<Audio N>` duration cap (SGLang parity):** `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/audio_encoding.py:147-198` sets `max_duration_seconds = frame_count / fps` on every reference audio, and `reference_conditioning.py::_prepare_audio` mirrors that cap (`8.000 s` at `192f`, `10.125 s` at `243f`), emitting a `logger.warning` whenever truncation occurs. Stock core `comfy_extras/nodes_minimax_h3.py:369-375` (`MiniMaxH3ReferenceToVideo`) does **not** enforce this per-clip cap. `h3_audio_rules.py::audit_timing` + `bench/preflight_audio.py` now emit `FAIL ref_audio_exceeds_target_duration` on explicit trims and `WARN` on untrimmed `LoadAudio` sources exceeding `frame_count / 24` (plus `FAIL ref_audio_clip_count_exceeded` past `REF2VA_MAX_AUDIO_CLIPS = 3`, `WARN` below `REF2VA_MIN_CLIP_SECONDS = 2.0`, and `FAIL budget_exceeded` past `REF2VA_MAX_AUDIO_SECONDS = 15.0`).
- **Unity decode 1D OOM recovery (`h3_audio_vae.py::MiniMaxH3DecodeAudio`):** `MiniMaxH3AudioVAE` leaves `extra_1d_channel = None` in `comfy/sd.py:541`, so on a real CUDA OOM inside `audio_vae.decode`, `comfy/sd.py:1415-1436` swallows the OOM and crashes inside 2D spatial image tiling (`decode_tiled_`) before a plain `OutOfMemoryError` handler can run. `MiniMaxH3DecodeAudio` now catches that 2D tiler failure path so `h3_audio_vae.py::decode_audio_1d_chunked` is actually reachable on VRAM exhaustion.
- **3-ref slot routing & post-release guards (`audio_ref_router.py::H3AudioRefRouterRuntime`):** Under Regime A (`melody_source="ref_audio_2"`, all four gains `1.0`, `end_percent = melody_end_percent = 0.40`), `_drop_melody_from_layout` and `_strip_melody_payload_entries` physically remove only index `1` (`<Audio 2>`) with zero attention-logit modification while preserving `<Audio 1>` (index `0`), `<Audio 3>` (index `2`), and exact 3D MM-RoPE coordinates. `9be2dbbb` fixed `melody_source="ref_audio_1"` post-release routing, and `9e0bc1aa` (`audio_ref_router.py:447-453`) guarded the `ref_audio_2` post-release branch (`self.melody_dropped`) so Regime B leaves shifted `<Audio 3>` at `1.0` gain after `<Audio 2>` drops.
- **General pure-PyTorch audio prep (`bench/_lib/audio_prep.py`, `bench/prep_audio.py`, `vendor/mel_band_roformer/`):** Lossless float32 ingest, auto-detected `MelBandRoformer` / `BSRoformer` separation (`inst = mix - vocals`), ITU-R BS.1770 relative active loudness gating, single `raw_native -> 32 kHz` mix resampling, honk + breath-valley window ranking, and `0.250 s` five-clock slicing (`ref_audio_1..3`, `freeze_audio`) for any H3 audio task without external ComfyUI RoFormer pack dependencies.

### 5.2 `[CONFIRMED / OBSERVED]` Stereo Path Mechanics & Parked `dual_channel_cover.py`
- **Code-verified mechanics:** `dual_channel_cover.py`'s `ModelSamplingAV` carry algebra (`comfy/model_sampling.py:94-101`, `comfy/model_base.py:2405-2429`) and channel-major `audio_denoise_mask` layout (`comfy/ldm/minimax/model.py:66-74,766-775`) are bit-exact. At `unfreeze_step`, however, `MiniMaxH3UnfreezeAudioChannel` keeps the open ear on its Stage-1 ODE while overwriting the frozen ear with a 1-step-stale `x0` (`comfy_extras/nodes_custom_sampler.py:1062-1069`) plus independent fresh Gaussian noise (`seed + 1009`).
- **Why low `lr_high` alone does NOT diagnose `dual_channel` failure (disk-verified canonical `bench/preflight_audio.py --role output`, `> 2 kHz` STFT `LR`):**
  - Open full-stereo Base-28 2-pass renders also span `lr_high = +0.25..+0.33`: `kurt_pinky_raw_243f` (`RMS -19.8`, `Crest 16.9`, `Flat 0.701`, `3-8k -15.0`, `LR +0.69/+0.29`, `PASS`), `kurt_espresso_raw_243f` (`RMS -20.1`, `Crest 19.1`, `Flat 0.639`, `3-8k -13.1`, `LR +0.68/+0.33`, `PASS`), and `bjork_stay_b28_2pass_3ref` (`Flat 0.321`, `Crest 15.3`, `LR +0.77/+0.25`, `PASS`).
  - `2026-12-02` Kurt Base-28 `dual_channel` renders (full-mix `<Audio 1>`) measured high flatness and crest: `arm_b2_unfreeze_d` (`14/28`, `sigma_a = 0.750`: `RMS -20.5`, `Crest 17.5`, `Flat 0.735`, `3-8k -11.1`, `LR +0.57/+0.27`), `arm_b2_step17_plus1st_kurt44_unfreeze_d` (`17/28`: `RMS -17.8`, `Crest 16.9`, `Flat 0.649`, `3-8k -10.9`, `LR +0.67/+0.39`), and `arm_b2_step20_kurt44_unfreeze_d` (`20/28`: `RMS -18.1`, `Crest 18.1`, `Flat 0.686`, `3-8k -11.0`, `LR +0.74/+0.39`), though late unfreeze (`17/28..20/28`) produced audible two-source L/R doublet artifacts.
  - Conversely, `bjork_stay_b16_solo_step8_20261203` (`RMS -20.0`, `Peak -6.0`, `Crest 14.0`, `Flat 0.278`, `3-8k -16.7`, `LR +0.80/+0.23`; owner ear: *"tincan/compressed"*) **confounded 4 variables simultaneously**: `Base-16` Euler vs. `Base-28`, `dual_channel` midpoint re-noise, an isolated vocal `<Audio 1>` silently truncated mid-word (`9.25 -> 8.00 s`), and a solo `N/A` prompt.
- **Operational guidance:** Full-stereo joint denoising (`sigma_a = 1.0 -> 0.0`) is the reliable default; `dual_channel_cover.py` is **parked** while full-stereo 2-pass leads.

### 5.3 `[OBSERVED]` Late-Step Spectral Ownership (`n = 1` Base-28 Suite, `seed = 420242`)
All metrics below come directly from canonical `bench/preflight_audio.py --role output` on the `2026-12-03` `192f` (`1024x768`, `seed = 420242`) `Björk × Stay` runs. The three Base-28 rows share the exact same Pass-1 locked video, Regime A (`all gains = 1.0`, `<Audio 2>` dropped @ `40%`), and `QueryRouter` off; the `Base-16` row is shown solely for context and is 4-way confounded:

| Render (`2026-12-03`, `192f`, `seed = 420242`) | RMS / Peak | Crest | `1–4 kHz` Flat | `3–8 kHz` Air | `LRm / LRh` (`preflight_audio`) | Status & Ear Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base-16 `dual_channel` `8/16`** *(4-way confounded: `16` steps, `dual_channel`, `9.25 -> 8.0 s` chopped vocal `<Audio 1>`, solo `N/A`)* | `-20.0 / -6.0` | `14.0 dB` | `0.278` | `-16.7 dB` | `+0.80 / +0.23` | `PASS` (owner ear: *"tincan/compressed"*; cause confounded across 4 variables). |
| **Base-28 2-pass full-mix `<Audio 1>`** (`15.25 s` mix `4.50 s` + `+1 st` vocal `<Audio 2>` @ `40%`) | `-18.4 / -2.3` | **`16.1 dB`** | **`0.470`** | `-20.0 dB` (`WARN`) | **`+0.87 / +0.75`** | `WARN dark_air` (owner ear: less compressed/tin-canny, but too much `<Audio 1>` beat leaking into backing). |
| **Base-28 2-pass vocal `<Audio 1>`** (`15.25 s` `-23.1 dBFS` vocal `4.50 s` + `0 st` full-mix `<Audio 2>` @ `40%`) | `-17.5 / -3.4` | `14.1 dB` | `0.241` | `-18.3 dB` | `+0.82 / +0.41` | `PASS` (owner ear: *"much better... better direction"*; zero unwanted beat bleed, but narrower flatness & weak voice transfer). |
| **Base-28 2-pass 3-ref split** (`37.50 s` `-20.9 dBFS` vocal `4.50 s` + `0 st` vocal `<Audio 2>` `8.00 s` @ `40%` + `0 st` `inst` `<Audio 3>` `2.50 s` @ `100%`) | `-16.6 / -1.3` | **`15.3 dB`** | **`0.321`** | **`-15.3 dB`** | `+0.77 / +0.25` | `PASS` (owner ear: *"sounds a lot better — not perfect, but seriously 100x better than it's ever been"*; restored bright open acoustics & zero `<Audio 1>` drum bleed, while `10.50 s` source refs vs. `4.50 s` `<Audio 1>` still pulled vocal styling & backing partway toward the source). |

### 5.4 `[OPEN]` Questions & Recommended Next Experiments (Ranked by Leverage)
When revisiting H3 multi-reference audio or covers, run strictly **1-variable matched-seed (`seed = 420242`)** tests off the winning 3-ref Base-28 baseline (`bjork_stay_b28_2pass_3ref_bjork37_stayinst44_20261203`):

1. **Pull `<Audio 1>` voice identity harder in 3-ref without re-introducing target-song drums (Top Priority):** Today's 3-ref win exposed H3 to `10.50 s` of source audio (`8.00 s` `<Audio 2>` vocal + `2.50 s` `<Audio 3>` `inst`) against `4.50 s` of `<Audio 1>` vocal. Test four clean single-variable levers:
   - **Target-artist or neutral atmospheric `<Audio 3>` bed:** Swap the source song's `inst` in `<Audio 3>` for a rhythm-neutral target-artist instrumental (e.g., chords/pads/acoustic texture without a conflicting `110 BPM` drum loop) or neutral acoustic room bed so the persistent `0 -> 100%` spectral anchor pulls acoustics and arrangement *toward* `<Audio 1>`'s world instead of the source track.
   - **Regime B late `<Audio 1>` timbre boost on 3-ref:** Now that `9e0bc1aa` (`audio_ref_router.py:447-453`) guards shifted `<Audio 3>` at `1.0` gain once `<Audio 2>` drops, test `split_block = 38`, `timbre_gain_late = 2.0–2.5`, `melody_end_percent = 0.40`, `end_percent = 1.0` so late acoustic blocks (`38..49`) lean strongly on `<Audio 1>` while `<Audio 3>` stays neutral and open.
   - **Earlier `<Audio 2>` scaffold drop (`0.35` vs. `0.40`) or longer `<Audio 1>` budget share:** Test `end_percent = melody_end_percent = 0.35` (or rebalance the `15.0 s` budget to e.g. `6.00 s` `<Audio 1>` + `6.50 s` `<Audio 2>` + `2.50 s` `<Audio 3>` when a `6 s` melody window suffices) to cut source-singer vocal imprint after pitch contour locks.
   - **Native `audio_cond_noise_aug < 1.0` (`comfy/ldm/minimax/model.py:582-593`):** Wire a small node/knob to test softening fine source-singer vocal grain on `<Audio 2>` while retaining coarse melody/cadence (upstream-trained in `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/condition_noise.py:140-206`).
2. **Unconfounded `Base-16` vs. `Base-28` Euler A/B on the winning 3-ref graph (Speed vs. Quality):** `workflows/h3_config.py:167-173` notes `16` first-order Euler steps has never been ear-judged on undistilled Base. Running `--steps 16` vs. `--steps 28` on the exact same 3-ref graph + seed cleanly answers whether `16` matches `28` (`~1.75x` speedup) or whether `28` should become the Base audio default.
3. **Generalize 3-ref orthogonal audio conditioning beyond `Björk × Stay`:**
   - Validate on a second contrasting song pair (e.g., male rock/grunge or dense vocal phrasing) to ensure the 3-ref openness gain is not song-specific.
   - Validate on a **non-cover `ref2va` scene**: `<Audio 1>` speaker voiceprint (kept `0 -> 100%`) + `<Audio 2>` delivery/prosody guide (dropped @ `0.40`) + `<Audio 3>` persistent room tone, foley world, or ambient score (kept `0 -> 100%`).
4. **Diagnostic / Lower-Priority `[OPEN]` Items:**
   - **What governs `lr_high` (`+0.25` vs. `+0.75`) on full-stereo renders:** Unresolved whether high-band stereo correlation is driven by surviving `<Audio N>` stereo width, room reverb/instrumentation, or sampling path.
   - **Confounded cause of `bjork_stay_b16_solo_step8` tin-can draw:** Never isolated 1-variable-at-a-time (`Base-16` vs. `dual_channel` fresh Left noise vs. mid-word truncated isolated vocal `<Audio 1>` vs. solo `N/A` prompt).
   - **Zero-fresh-noise `dual_channel` repair (`x_L = x_R` copy at unfreeze):** Untested; `dual_channel` remains parked unless 1-pass speed ever outweighs 2-pass quality.
   - **Audio Prep Phase 2 (`--preview-top N`, `--karaoke-ckpt`, isolated-vocal F0 tessitura tie-breaker):** Parked in [`../next_steps.md`](../next_steps.md) until live ear checks hit harmony clutter or auto-pick misses.
