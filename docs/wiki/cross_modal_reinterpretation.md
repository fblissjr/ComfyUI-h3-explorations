# Cross-Modal Reinterpretation in MiniMax H3

Turn a raw source audio track or motion guide into a **fresh audio + video cover/reinterpretation in a new acoustic and visual world** — grounded in the source's melody and cadence, without `1:1` signal cloning, LoRA training, external voice/music generators, stem separation (`MelBand-RoFormer`), external `ffmpeg` audio resampling/`int16` staging, or waveform pitch-shifting (`0.0 st`).

> **Core Rule:** MiniMax H3 succeeds when you treat source material as a **temporary structural scaffold** — anchoring coarse timing, melody, or trajectory during the first half of sampling (`b: 1.0 → 0.500`), then releasing it completely so the second half (`b: 0.500 → 0.0`) generates natively on the target references' manifold (`<Picture 1..N>`, `<Audio 1>`). Feed raw `.mp3`/`.wav`/`.flac` files directly through ComfyUI's `LoadAudio` + stock `TrimAudioDuration` into our `sglang`-aligned `float32` nodes, keep `melody_clean_level = 1.0`, and use minimal `fun`-style prompts.

**Primary Code & Companions:**
- **Block-depth audio router:** [`audio_ref_router.py`](../../audio_ref_router.py) (`audio_ref_router.py::MiniMaxH3AudioRefRouter`, offline check [`bench/check_music_cover_routing.py`](../../bench/check_music_cover_routing.py) `7/7` PASS)
- **Zero-preprocessing 2-pass cover builder:** [`bench/h3_cover.py`](../../bench/h3_cover.py) (`bench/h3_cover.py::build_pass2_graph`, offline check [`bench/check_h3_cover.py`](../../bench/check_h3_cover.py) `3/3` PASS)
- **Audio freeze (Pass 1):** [`audio_freeze.py`](../../audio_freeze.py) (`audio_freeze.py::MiniMaxH3FreezeAudio`)
- **Ref-audio & image alignment (`sglang` parity):** [`reference_conditioning.py`](../../reference_conditioning.py), [`audio_resample.py`](../../audio_resample.py)
- **Latent audio refine mask:** [`audio_refine.py`](../../audio_refine.py) (`audio_refine.py::MiniMaxH3AudioRefineMask`, offline check [`bench/check_audio_refine.py`](../../bench/check_audio_refine.py))
- **Unity-gain audio decode:** [`h3_audio_vae.py`](../../h3_audio_vae.py) (`h3_audio_vae.py::MiniMaxH3DecodeAudio`, offline check [`bench/check_h3_audio_vae.py`](../../bench/check_h3_audio_vae.py))
- **Frozen-video row cache (optional cached runs):** [`frozen_video_cache.py`](../../frozen_video_cache.py) (`frozen_video_cache.py::MiniMaxH3FrozenVideoCache`, offline check [`bench/check_frozen_video_cache.py`](../../bench/check_frozen_video_cache.py))
- **Related deep dives:** [`core/h3_audio_architecture.md`](core/h3_audio_architecture.md) (AudioVAE, dual-shift scheduler, MM-RoPE stereo), [`steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md`](steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md) (`0.33` visual release proof), [`bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md`](../../bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md) (historical metrics), and [`research/postmortems/2026-11-28_span_music-cover-audio-2026-11-27-28.md`](research/postmortems/2026-11-28_span_music-cover-audio-2026-11-27-28.md) §2.D (all 6 falsified `1:1` paths). Legacy `2026-11-27..29` stem-sep/pitch-lock/relay scripts are retired to gitignored `archive/bench/cover_legacy_20261130/`.

---

## 1. Thesis: Grounded Reinterpretation vs. `1:1` Signal Cloning

Every `1:1` frame-matching technique tested on MiniMax H3 hit a hard quality wall when source and target live in different acoustic or physical worlds (for example, upbeat electronic pop or folk-rock reinterpreted as a smoky live jazz lounge performance, or a 2D cutout sprite reinterpreted as a 3D walking subject):

- **Partial-denoise `SDEdit` (`t >= 0`):** High denoise (`denoise >= 0.36`, `sigma_a >= 0.63` under `shift_a = 3.0`) loses melody/key; low denoise (`denoise = 0.29`, `sigma_a = 0.55`) traps source micro-envelopes and formants in the latent, producing compressed, watery phase-vocoder vocals.
- **Velocity-difference OT transport (`EchoEdit+`):** H3 is CFG-distilled (`cfg = 1.0`), and frame-wise `1:1` OT coupling fights cross-timbre vibrato, breath timing, and instrument envelopes.
- **Waveform pitch-shifting & external `int16`/RMS normalization:** Truncates upper air, degrades stereo correlation, or double-quantizes inputs before H3's Audio VAE sees them.
- **Differentiable BigVGAN decoder backprop (`FlowDPS` / `FlowChef`):** Backpropagating spectral losses through `BigVGAN-v2`'s periodic `SnakeBeta` blocks pushes latents off H3's `VA-VAE` manifold (`hf_cliff = 2.5 kHz`).

Cross-Modal Reinterpretation avoids all four traps by keeping **`100%` of sampling on H3's native `1x` rectified-flow ODE (`denoise = 1.0`, `0.0 st` raw audio)** and combining **Midpoint Scaffold Release (`b = 0.500`)** with the **2-Pass Kinematic AV Relay (`A → V → A` + lossless `-c:v copy` mux)**.

---

## 2. Mechanism 1: Midpoint Scaffold Release (`b = 0.500`)

Under `MiniMaxH3Scheduler` (`shift_v = 12.0`, `shift_a = 3.0`, [`workflows/h3_config.py`](../../workflows/h3_config.py)), unshifted flow-matching progress `b ∈ [1.0, 0.0]` maps to shifted noise levels `σ(b, s) = (s · b) / (1 + (s − 1) · b)`. Two independently discovered release rules — one visual (`2026-11-12` on 6-step Pika) and one audio (`2026-11-28` on 28-step Base) — drop the structural scaffold on the **exact same unshifted flow knot (`b = 0.5000`, `σ_v = 12/13 = 0.9231`, `σ_a = 3/4 = 0.7500`)**:

| Proven Domain | Schedule & Node | Structural Scaffold (Dropped) | Target Manifold Anchor (Kept to `1.0`) | Exact First Dropped Step | What Changes When Released at `b = 0.500` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Visual trajectory (`2026-11-12`)** | 6-step Pika (`PIKA_CONTRACT_KNOTS`), `MiniMaxH3ReleaseReferences` (`video_end_percent = 0.33`) | `<Video 1>` 2D sprite cutout path (`MiniMaxH3AppendSpriteTrajectory`) | `<Picture 1>` subject identity (`end_percent = 1.0`) | **Step `2 / 6`** (`frac = 0.333 >= 0.33`, **`b = 0.5000`**, `σ_v = 0.9231`, `σ_a = 0.7500`) | Replaces rigid sliding 2D cutout (`video_end_percent = 1.0`) with articulated 3D backward leg strides, shadows, and natural street foley while keeping the exact reverse path and jump apex (`f51`). |
| **Audio contour & cadence (`2026-11-28..30`)** | 28-step Base `simple`, [`audio_ref_router.py`](../../audio_ref_router.py) (`melody_source="ref_audio_2"`, `split_block = 38`, `melody_end_percent = 0.40..0.48`) | Raw `<Audio 2>` source song (`t < 0` native dual-`<Audio>` slot) | `<Audio 1>` target timbre + `<Picture 1..N>` (`1.0`) | **Step `12..14 / 28`** (`b ≈ 0.57..0.50`) | Anchors melodic intervals, harmonic turns, and syllable phrasing in `blocks.0..37` (`blocks.38..49` firewall `<Audio 2>` at `0.0`), then frees the second half of denoising to synthesize studio-clean acoustics `100%` on `<Audio 1>`'s manifold. |

Direct Tweedie `x0_a` decodes via `MiniMaxH3StepX0Observer` on Pure Base-28 confirm why `b ≈ 0.500` is the natural handoff point: by **step `10` (`σ_a = 0.844`)** H3 has locked global melody, lyrics, and chord progression; by **step `14` (`σ_a = 0.750`, `b = 0.500`)** the scaffold drops cleanly; and by **step `21` (`σ_a = 0.500`)** the track is already `~95%` studio-clean target instrumentation and voice.

---

## 3. Mechanism 2: Zero-Preprocessing 2-Pass Pipeline (`bench/h3_cover.py`)

Because all `50` DiT blocks in MiniMax H3 share full audio-video self-attention, **frozen video steers audio just as strongly as frozen audio steers video** (`AGENTS.md` top rule). [`bench/h3_cover.py`](../../bench/h3_cover.py) turns that coupling into a two-pass pipeline with **zero external audio processing**:

```mermaid
flowchart LR
    classDef src fill:#1e3a5f,stroke:#60a5fa,color:#f8fafc
    classDef node fill:#14432a,stroke:#34d399,color:#f8fafc
    classDef lat fill:#3b1f5e,stroke:#c084fc,color:#f3e8ff
    classDef out fill:#1e3a5f,stroke:#38bdf8,stroke-width:2px,color:#f8fafc

    P0["Raw Picture 1..N (LoadImage)"]:::src
    R1["Raw Audio 1 (.mp3/.wav/.flac, LoadAudio -> TrimAudioDuration 0.250s grid)"]:::src
    S0["Raw Source Audio 2 (.mp3/.wav/.flac, LoadAudio -> TrimAudioDuration)"]:::src

    P1["Pass 1 (Base-28 default or Pika-6): MiniMaxH3FreezeAudio(audio_mask=0.0, NO Audio 1)"]:::node
    L1["pass1_video.latent + pass1_kinematic.mp4 (24 fps)"]:::lat
    P2["Pass 2 (Pure Base): AudioRefineMask(v=0, a=1) + AudioRefRouter(gains=1.0, end=0.40, clean=1.0)"]:::node
    A2["MiniMaxH3DecodeAudio(clip_guard) -> pass2_cover_audio.flac (32 kHz float32)"]:::out
    MUX["ffmpeg -c:v copy -c:a aac 256k -> cover_muxed.mp4"]:::out

    P0 --> P1
    S0 --> P1
    P1 --> L1
    L1 -->|"LoadLatent [output]"| P2
    P0 --> P2
    R1 --> P2
    S0 --> P2
    P2 --> A2
    L1 --> MUX
    A2 --> MUX
```

1. **Zero external DSP — `sglang`-aligned `float32` nodes handle everything natively:**
   - Core `LoadAudio` decodes `.mp3`/`.wav`/`.flac`/`.webm` straight to **32-bit float**, and stock `TrimAudioDuration` slices in memory.
   - [`reference_conditioning.py`](../../reference_conditioning.py) (`MiniMaxH3AppendRefAudio` → `MiniMaxH3EncodeReferences`) and [`audio_freeze.py`](../../audio_freeze.py) (`MiniMaxH3FreezeAudio`) resample **once** in `float32` via `torchaudio` bandlimited sinc to `32,000 Hz`, duplicate mono → stereo, remove DC (`> 0.01`), apply `clip_guard` (clamping `0.999` **only** if `peak > 1.0`), and right-pad zeros to `hop = 800` so core's `vae_encode_crop_pixels` drops zero samples.
   - [`h3_audio_vae.py`](../../h3_audio_vae.py) (`MiniMaxH3DecodeAudio`) decodes at unity gain (avoiding core `VAEDecodeAudio`'s `-6 dB` crush).
   - **5-Clock Exact Grid Rule for `<Audio 1>` (`bench/h3_cover.py::validate_cover_timing`):** Slicing `<Audio 1>` at a multiple of **`0.250 s`** (e.g. `4.750 s` for `243f = 10.125 s`, totaling `14.875 s <= 15.0 s`) hits an exact integer sample/frame count on all 5 clocks (`24 fps`, `40 Hz`, `32 kHz`, `44.1 kHz`, `48 kHz`), avoiding partial-hop zero-padding at the end of `<Audio 1>`.
2. **Pass 1 (`Audio → Video`, Base-28 default or opt-in `--pass1-pika`):**
   - `MiniMaxH3FreezeAudio(audio_mask=0.0, level="clip_guard")` on `0.250 s`-aligned raw `source_audio` + `<Picture 1..N>` ONLY (**no `<Audio 1>`**, no `<d>` lyrics) → saves `pass1_video.latent` (`SaveLatent`) and `pass1_kinematic.mp4` (`24 fps`). (Use `--mode 1pass` to run single-pass Base Joint AV without freezing Pass-1 video.)
3. **Pass 2 (`Video + Dual <Audio> → Cover Audio`, Pure Base):**
   - `LoadLatent(pass1_video.latent [output])` → `MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0)`.
   - `<Picture 1..N>` + trimmed `<Audio 1>` + trimmed `<Audio 2>` (with a `+0.05 s` trim tail before `EncodeReferences` caps `<Audio 2>` at exact `length / 24.0`).
   - [`audio_ref_router.py::MiniMaxH3AudioRefRouter`](../../audio_ref_router.py) defaults to release-only (`melody_source="ref_audio_2"`, `split_block=38`, all gains `1.0`, `melody_end_percent=0.40`, `end_percent=0.40`, **`melody_clean_level=1.0`**) with **no `MiniMaxH3QueryRouter`**, plus `--no-sol` and `--attention-backend` toggles for dense PyTorch A/B tests.
4. **Lossless Stream-Copy Mux (`cover_muxed.mp4`):**
   - `ffmpeg -c:v copy -c:a aac -b:a 256k` pairs `pass1_kinematic.mp4` directly with `pass2_cover_audio.flac` without re-encoding video or running a 3rd diffusion pass (optional manual Pass 3 / `MiniMaxH3FreezeAudio` can still be run later if refined video motion is desired).

---

## 4. Pipeline Hygiene Fixes & Active Tin-Can Isolation (`2026-11-30`)

An end-to-end code audit and 4-arm controlled Pair 1 A/B (`jazz_soul_ref.mp3` covering `male_folk_blues.mp3`, `243f`, `seed=420242`, [`bench/results/2026-11-30_zero_prep_cover_ab_and_tincan_isolation.md`](../../bench/results/2026-11-30_zero_prep_cover_ab_and_tincan_isolation.md), `data/h3_cover_ab_20261130/`) verified four hygiene fixes while isolating the remaining tin-can / mid-compressed artifact **below** the cover plumbing:

1. **AdaLN timestep mismatch (`melody_clean_level < 1.0`):** `audio_ref_router.py` mixed `(1 - clean) * N(0,1)` into `<Audio 2>` across early steps while leaving `seg_t["ref_audio"]` at `1.0` ("100% clean"), inducing boxy AdaLN filtering. Keep **`melody_clean_level = 1.0`** and neutral release-only gains (`all gains = 1.0`, `end_percent = 0.40`); non-`1.0` logit boosts (`1.6/0.0/0.5/1.0` and `2.5x`) further reduced `8-16 kHz` stereo coherence (`LRh +0.35 -> +0.22..+0.24`).
2. **`MiniMaxH3QueryRouter(section_split="sections_by_modality")` on Pass 2:** `LOOK_SECTIONS = {"summary", "subject_definitions"}` in `h3_spans.py` caused `keep_aud = ~scene_only` to strip `<Audio 1>`/`<Audio 2>` definitions out of `Q_aud`. Never wire `sections_by_modality` on Pass 2 covers.
3. **Over-written `overall_soundscape:` prompts & zero double-resampling:** Use `fun`'s minimal contract (`overall_soundscape: Natural ambient atmosphere continues throughout the shot.`, `non_diegetic_music: N/A`). Confirmed zero double-resampling in `reference_conditioning.py` and `audio_freeze.py`, and zero Pika 6-step hardcoding across core audio nodes.
4. **Controlled A/B + input-to-`AudioVAE` verdict (tin-can EQ enters inside DiT):** Both `arm0` (`--no-audio2 --no-router` ceiling) and `arm3` (`--mode 1pass` Pure Base-28 Joint AV, zero Pika) reproduced the `<120 Hz` rolloff (`-1.7..-3.1 dB`), `1-3 kHz` bump (`+2.3..+3.3 dB`), and `LRh` drop (`+0.87 -> +0.22..+0.42`). Live `LoadAudio` → `Trim` → `comfy.audio.resample` → `AudioVAE` → `SaveAudio` roundtrip and `sglang` `44a3919` (`#51935`) checks ruled out early I/O and `cuDNN`/`TF32` toggles: mono L/R `BigVGAN` in `MiniMaxH3AudioVAE` accounts for the baseline `LRh` drop (`+0.86 -> +0.47`) while staying flat `0–3 kHz`, pinning the tin-can EQ hump strictly to DiT sampling. Metadata verification of `unplugged_covers_fun_2026-11-27` (`u0..u8`) confirmed those renders ran on `unet_ref2va` (not `fl2va`) with `+8..+10 dB` brighter `3–8 kHz` air, directing `docs/wiki/next_steps.md` to dense `--no-sol` PyTorch Base-50, `int8_convrot` vs `fp8_scaled`, `unet_fl2va` vs `unet_ref2va`, and bright non-AI studio audio priors.

---

## 5. Hard Guardrails & Current Code Boundaries

1. **Inspect every visual and audio slice via `read_file` before queuing:** Never wire `<Picture N>` or timestamps blind by filename — confirm open, idiomatic vocal singing on `<Audio 1>` and exact lyric wording/frame starts on `<Audio 2>`.
2. **Zero external audio DSP / `0.0 st` raw audio:** Never `ffmpeg` pitch-shift, RMS-normalize, stem-separate, or pre-quantize `<Audio 1>` / `<Audio 2>` to `int16`.
3. **Respect Ref2VA's `<= 15.0 s` total `<Audio>` ceiling and `0.250 s` `<Audio 1>` grid:** Keep `ref_audio_dur_s + (length / 24.0) <= 15.0` and `length` on `39 + 51m` (`39, 90, 141, 192, 243, 294, 345`).
4. **Never route `melody_source="cond_audio"` on `Ref2VA`:** `t >= 0` `cond_audio` was never trained upstream; always use trained `melody_source="ref_audio_2"` (`t < 0`).
5. **Judge by direct ear/eye review (`read_file`) paired with simple spectral/crest checks:** Do not reintroduce YIN or `MelBand-RoFormer` gates.
6. **Current node scope boundary:** [`audio_ref_router.py`](../../audio_ref_router.py) routes block depth on `ref_audio_2` (`Q_aud`), not `<Video 2>` `ref_img` (`Q_vid`); pure visual-trajectory midpoint release uses `MiniMaxH3ReleaseReferences(video_end_percent=0.33)`.
