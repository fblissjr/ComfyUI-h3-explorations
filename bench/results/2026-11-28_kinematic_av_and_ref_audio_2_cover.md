# Pure-Base MiniMax H3 Bidirectional AV + Native Dual-`<Audio>` Cover Breakthrough (`2026-11-28`)

> **Builder:** [`bench/h3_kinematic_cover.py`](../h3_kinematic_cover.py) · **Offline check:** [`bench/check_h3_kinematic_cover.py`](../check_h3_kinematic_cover.py) · **Preprocessing commit:** `6fa5f427`
> **Test pair (generic):** `Source Song A` (upbeat female pop vocal track, zero-memorization) → `Target Performer B` (live unplugged male acoustic singer-guitarist, raspy baritone + bronze acoustic guitar). Job-specific prompts, graphs, and media live alongside the renders under `$H3_OUTPUT_DIR/Video/<job>/`.

---

## 1. The Winning 3-Pass Native Pure-Base H3 Recipe

**Zero LoRA training, zero external voice-conversion or music-cover models, zero `ffmpeg` pitch-shifting (`0.0 st / 1.0×`), zero BigVGAN gradient backprop, and 100% Pure Base-28 H3** (`minimax_h3_ref2va_pruned_int8_convrot.safetensors`, zero Pika LoRA).

### Stage 0 — Clean Unshifted Input Prep (`0.0 st`, `soxr`)
- Slice an exact dual-clock (`39 + 51m`) window (`192f = 8.000 s = 256,000` samples or `243f = 10.125 s = 324,000` samples at `32 kHz`, `rem800 = 0`) with `ffmpeg` `aresample=32000:resampler=soxr:precision=28`, **no pitch or tempo filters**, and pure linear scalar RMS normalization to `-17.0 dBFS` (`peak <= 0.95`).
- Run `MelBand-RoFormer` ([`bench/h3_stem_sep.py`](../h3_stem_sep.py)) at native `0.0 st` purely as a read-only sensor to isolate the clean vocal stem (`target_voc_32k.wav`) so club drums never pollute Pass-1 lip-sync or Pass-2 `<Audio 2>` attention.

### Pass 1 — `Audio → Video` Kinematic Driver (`MiniMaxH3FreezeAudio`)
- **Model chain:** Pure Base-28 `UNETLoader` → `MiniMaxH3SigmaShift(12.0, 3.0)` → `ModelAttentionBackend("comfy kitchen attention")` → `MiniMaxH3Sol` → `MiniMaxH3QueryRouter(section_split="soundscape_to_audio")`.
- **References:** `<Picture 1..2>` of `Target Performer B` ONLY (`size_policy="max"`, `dit_short_edge=2048`, `allow_upscale=False` — drops `10,880 → 3,060` DiT ref rows/step). **No `<Audio 1>`** so the performer's original catalog tempo cannot interfere.
- **Frozen track:** `MiniMaxH3FreezeAudio(audio=target_voc_32k.wav, audio_mask=0.0, level="clip_guard")` on the unshifted `0.0 st` clean vocal stem.
- **Sampling:** `SamplerCustomAdvanced` (`euler` / `simple`, `steps=28`, `denoise=1.0`, `1024x768`, `192f`).
- **Output:** `pass1_kinematic.mp4` — `Target Performer B` on stage with jaw articulation, breaths, and acoustic guitar wrist strumming frame-locked at `t >= 0` to `Source Song A`'s exact syllable cadence.

### Pass 2 — `Video + Dual <Audio> → Cover Audio` (`MiniMaxH3AudioRefRouter`)
- **Frozen video carry:** `LoadVideo(pass1_kinematic.mp4)` → `GetVideoComponents` → `VAEEncode` → `LTXVConcatAVLatent` with preflight audio latent → `MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0)`.
- **References:** `<Picture 1..2>` + **`<Audio 1>`** (`Target Performer B` timbre/guitar ref, `-17 dBFS`) + **`<Audio 2>`** (`target_voc_32k.wav`, `0.0 st` clean vocal stem), with a `[reference generation + audio reuse + audio reference]` prompt assigning `<Audio 1>` to vocal/guitar timbre and `<Audio 2>` to melodic contour/phrasing.
- **Routing (`MiniMaxH3AudioRefRouter`, [`audio_ref_router.py`](../../audio_ref_router.py)):**
  - `melody_source = "ref_audio_2"` (MiniMax H3's **trained** dual-`<Audio>` slot, never previously run on GPU — all prior router runs `s4–s6`, `arm2b/c` hardcoded the untrained `cond_audio` slot).
  - `split_block = 38` (H3's audio stream stays flat through block 25 and wakes up in `blocks.31..47` per [`docs/wiki/h3_steering_and_architecture.md`](../../docs/wiki/h3_steering_and_architecture.md), so `split_block = 38` lets `blocks.31..37` absorb `<Audio 2>`'s melody/chord contour while `blocks.38..49` firewall `<Audio 2>` and render `<Audio 1>`'s timbre).
  - `melody_gain_early = 3.0`, `melody_gain_late = 0.0`, `timbre_gain_early = 0.25`, `timbre_gain_late = 2.5`, `melody_end_percent = 0.48`, `melody_clean_level = 1.0`.
- **Sampling & decode:** `SamplerCustomAdvanced` (`euler` / `simple`, `steps=28`, `denoise=1.0`) → `MiniMaxH3DecodeAudio(level="clip_guard")` → `SaveAudio` (lossless `32 kHz` `.flac`).

### Pass 3 — `Cover Audio → Final Locked Video`
- Freeze Pass-2's studio-clean `.flac` back into `MiniMaxH3FreezeAudio(audio_mask=0.0, level="clip_guard")` + `MiniMaxH3QueryRouter(section_split="soundscape_to_audio")` + `<Picture 1..2>` so final lip-sync and guitar strumming match the finished cover track frame-for-frame.

---

## 2. Round 3 Observed Results (`192f = 8.00 s`, `1024x768`, `seed = 910427311`)

| Stage / Arm | Runtime | Mechanism | Ear Verdict (Direct Listening) |
| :--- | :---: | :--- | :--- |
| **Pass 1 (`kinematic`)** | `351.1 s` | Pure Base-28 `FreezeAudio` on `0.0 st` clean vocal stem | Clean cadence-locked stage video for Pass 2. |
| **`r3_arm0` (Unguided Kinematic Control)** | `333.1 s` | `denoise=1.0`, `<Audio 1>` only, frozen Pass-1 video, `MiniMaxH3StepX0Observer(save_audio=True)` | **Direct proof of Bidirectional AV Coupling:** with zero audio guidance (`eta = 0`), freezing the vocal-driven Kinematic video broke the slow-ballad tempo trap and locked every syllable onset (`0.4 s` downbeat + bouncy phrasing) in studio-clean live acoustic acoustics, using Performer B's own grunge melody. |
| **`r3_arm1` (`AudioRefRouter`, `ref_audio_2`, `split_block=38`)** | `330.1 s` | Native dual-`<Audio>` router (`melody_end_percent=0.48`), frozen Pass-1 video, zero BigVGAN backprop | **Owner + agent ear-verified best cover audio to date:** studio-clean unplugged acoustic guitar + real human voice following `Source Song A`'s actual melody, chord progression, and bouncy phrasing with zero tin-can, buzz, or gating. Vocal tone is slightly brighter/lighter than `r3_arm0` (tuning target below). |
| **`r3_arm2` (Early-Stop `FlowChef`, `steps=40`)** | *in progress* | `eta=0.075, sigma_stop=0.50, w_onset=w_env=0, voc_chroma_weight=1.0` | Pending completion of active GPU run + vocal-stem `audio_audit_sheet.py` + Tweedie `x0_a` decodes. |

---

## 3. Prior Round 1 & Round 2 BigVGAN Backprop Summary & Metric Retirements

Before Round 3, 8 `141f` (`5.875 s`) matched-seed Pure-Base arms tested gradient backprop through `MiniMaxH3AudioVAE`'s BigVGAN `SnakeBeta` blocks (`FlowDPS` / `FlowChef`), measured via [`bench/audio_audit_sheet.py`](../audio_audit_sheet.py):

| Arm | Settings | Mix RMS | Voc − Mix | Crest | HF Cliff | Observable Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `R1 arm0_unguided` | `eta=0.0`, mismatched frozen video | `-20.28 dB` | `-4.22 dB` | `14.91` | `7.6 kHz` | Clean Performer B acoustics; slow mismatched cadence. |
| `R1 arm3_flowchef_e12` | `eta=0.12`, `σ_stop=0.18`, EDM onset on | `-9.32 dB` | **`-18.82 dB`** | `10.04` | `7.1 kHz` | Clipped choppy static/buzz; vocal buried `-18.8 dB`. |
| `R2 arm1_flowchef_e030` | `eta=0.030`, `σ_stop=0.36`, mismatched frozen vid | `-20.12 dB` | `-5.54 dB` | `19.68` | `8.6 kHz` | Clean Performer B acoustics; barely moved off `arm0` cadence. |
| `R2 arm2_flowchef_e055` | `eta=0.055`, `σ_stop=0.36`, mismatched frozen vid | `-19.43 dB` | `-3.99 dB` | `18.00` | `8.3 kHz` | Clean Performer B acoustics; still trapped by slow frozen video. |
| `R2 arm3_flowdps_e50` | `K=3, eta=0.50, stoch=0.35`, mismatched frozen vid | `-15.78 dB` | `-8.80 dB` | `15.81` | `4.8 kHz` | Choppy/muffled; frozen video trapped vocal cadence. |
| `R2 arm4_flowdps_free` | Same as `R2 arm3` with `freeze_video=False` | `-14.75 dB` | **`-11.49 dB`** | `14.01` | `5.2 kHz` | Unfreezing video proved AV coupling, but `K=3` BigVGAN backprop + EDM onset gating shredded/buried the vocal. |

### Metric Retirements (Hard Rule Going Forward)
- **Retired as win gates:** Both **YIN F0 cent-error** and **mean-MFCC `timbre_sim_b`** are formally retired as cover win gates. On `R2 arm4`, YIN reported `12.6 c` and `timbre_sim_b` reported `0.9938` (higher than unguided `arm0`!) on a shredded, buried (`-11.49 dB`) robotic vocal stem.
- **Active gate:** Direct listening on **both full mix and isolated vocal stem** rules, paired with [`bench/audio_audit_sheet.py`](../audio_audit_sheet.py) (`voc - mix dB`, `hf_cliff`, `crest_db`, `peak_dbfs`, `6-band tilt`, multi-band `L/R_r`).

---

## 4. Next Tuning & Scaling Steps

1. Complete `r3_arm2` + `MelBand-RoFormer` vocal separation + `audio_audit_sheet.py` + `MiniMaxH3StepX0Observer` Tweedie `x0_a` decodes (`audio_scale = 4.0`) and append exact metrics here.
2. Dial deeper Performer B vocal gravel into `r3_arm1` without losing melody lock: sweep `split_block` (`34 / 36 / 38`), `melody_end_percent` (`0.36 / 0.42 / 0.48`), and `melody_clean_level` (`0.75 / 0.88 / 1.0`), plus optional per-head `V_ref_audio_2` AdaIN timbre-centering onto `<Audio 1>` in `audio_ref_router.py`.
3. Scale the winning setting to `243f` (`10.125 s`) for full-phrase phrasing and run **Pass 3 (`Audio → Video`)** for the final locked music video.
