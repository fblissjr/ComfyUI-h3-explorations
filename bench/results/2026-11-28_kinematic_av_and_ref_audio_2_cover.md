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

| Stage / Arm | Runtime | Mix RMS | Voc − Mix | Peak / Crest | HF Cliff | `L/R` (full / voc) | Bands `<120 / 120–300 / 300–1k / 1–3k` | Ear Verdict (Full Mix + Isolated Vocal Stem) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pass 1 (`kinematic`)** | `351.1 s` | — | — | — | — | — | — | Clean cadence-locked stage video driven by `0.0 st` clean vocal stem. |
| **`r3_arm0` (Unguided Kinematic Control)** | `333.1 s` | `-18.08 dB` | `-3.70 dB` | `-1.80 / 14.58` | `8.3 kHz` | `0.708 / 0.661` | `-9.5 / -3.7 / -4.5 / -11.9` | **Proof of Bidirectional AV Coupling:** at `eta = 0`, frozen vocal-driven video broke the slow tempo trap and locked every syllable onset in studio-clean live acoustics, using Performer B's own bluesy melody. |
| **`r3_arm1` (`AudioRefRouter`, `ref_audio_2`, `split_block=38`)** | `330.1 s` | `-16.48 dB` | **`-2.08 dB`** | `-0.01 / 16.45` | **`9.3 kHz`** | `0.582 / 0.557` | `-10.4 / -6.5 / -3.4 / -7.8` | **CLEAR WINNER (owner + agent ear-verified):** studio-clean acoustic guitar + unmistakable raw, raspy Performer B vocal on the isolated stem (zero clipping, zero female bleed, zero vocoder artifact, zero EDM bleed), nailing `Source Song A`'s melody, chord progression, and bouncy hook. |
| **`r3_arm2` (Early-Stop `FlowChef`, `steps=40`)** | `444.2 s` | `-12.34 dB` | `-3.17 dB` | `-0.38 / 12.06` | **`2.5 kHz`** | `0.742 / 0.593` | `-8.7 / -0.8 / -15.0 / -23.8` | **Definitive falsification of BigVGAN backprop:** even with Kinematic video, zero EDM `w_onset`/`w_env`, and 10 unguided tail steps (`σ_stop = 0.50`), BigVGAN backprop collapsed `hf_cliff` to `2.5 kHz` (`120–300 Hz` mud boom `-0.8 dB`, `1–3 kHz` crushed `-23.8 dB`), producing a muffled, hollow underwater vocal. |

### `MiniMaxH3StepX0Observer` Tweedie `x0_a` Trajectory (`r3_arm0`, `audio_scale = 4.0`)
Decoding saved audio `x0` predictions (`latent_tensor / 4.0`) at `step 10 (σ_a = 0.844)`, `step 14 (σ_a = 0.750)`, `step 18 (σ_a = 0.626)`, `step 21 (σ_a = 0.500)`, and `step 23 (σ_a = 0.395)` showed:
- **By `step 10 (σ_a = 0.844)`**, Pure Base-28 has already locked the entire melody, lyrics, chord progression, and phrasing (soft reverb texture only).
- **By `step 14 (σ_a = 0.750)`** — right where `r3_arm1`'s `melody_end_percent = 0.48` (`σ_a ≈ 0.765`) drops `<Audio 2>` from `PackedLayout` — melody/chords are locked and the remaining 52% of steps render 100% unguided on `<Audio 1>`'s clean manifold.
- **By `step 21 (σ_a = 0.500)`**, the track is already ~95% studio-clean acoustic guitar + raspy voice.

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

## 4. `192f` Pass 3, `243f` (`10.125 s`) Full 3-Pass Verification, & Full-Song Chaining

### `192f` Pass 3 & `243f` (`10.125 s`, `15.000 s` Ref2VA Audio Budget) Results
Scaling to `243f` (`10.125 s`, trimming `<Audio 1>` to `4.875 s` = `156,000` samples @ `32 kHz` so `<Audio 1> + <Audio 2> == 15.000 s` exact per `coderef/MiniMax-H3/README.md:85`) completed cleanly across all 3 passes on Pure Base-28 (`1024x768`, `~60.7k` packed tokens):

| Clip / Stage | Runtime | Mix RMS | Voc − Mix | Peak / Crest | HF Cliff | `L/R` (full / voc) | Bands `<120 / 120–300 / 300–1k / 1–3k` | Ear & Visual Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`192f` Pass 3 (`pass3_final_video.mp4`)** | — | — | — | — | — | — | — | **Owner-approved:** medium-to-close-up live stage cut with frame-accurate lip sync and acoustic guitar strumming locked to `r3_arm1`'s lossless `.flac`. |
| **`243f` Pass 2 (`pass2_cover_audio.flac`)** | `465.1 s` | `-18.36 dB` | **`-2.81 dB`** | `-0.53 / 15.96` | **`7.7 kHz`** | **`0.696 / 0.669`** | `-10.7 / -4.1 / -4.1 / -9.9` | **Even cleaner than `192f` (main + peer ear-verified on full mix + isolated vocal stem):** close-mic solo acoustic guitar + unmistakable raw Performer B vocal, zero clipping, zero female bleed, full closing phrase landing cleanly on a resonant chord sustain. |
| **`243f` Pass 3 (`pass3_final_video.mp4`)** | `453.1 s` | — | — | — | — | — | — | **Verified:** tight lip sync and strum motion across medium stage shot and close-up vocal mic framing through the final sustained note. |

### Song-Agnostic Multi-Window Chaining Extension (`audio_refine.py` + `bench/h3_kinematic_cover.py`)
1. **Retired `flow_chef.py` / `MiniMaxH3FlowChef` cleanly:** Reverted `nodes.py` and `bench/node_id_manifest.json` back to `73` registered nodes and removed the uncommitted BigVGAN-backprop prototype after `r3_arm2`'s falsification (`hf_cliff = 2.5 kHz`).
2. **Lossless Latent-Tail Audio Chaining (`MiniMaxH3AudioRefineMask`, [`audio_refine.py`](../../audio_refine.py), [`bench/check_audio_refine.py`](../check_audio_refine.py)):** Appended two optional inputs (`previous_audio`, `context_audio_steps=65`) at the end of `MiniMaxH3AudioRefineMask` (preserving 100% schema/widget stability). ComfyUI core (`comfy/ldm/minimax/model.py:766-775`) natively supports per-step temporal `audio_denoise_mask`; copying `prev_audio[..., -65:]` directly in latent space (`SaveLatent` / `LoadLatent`, `scale_factor=1.0`, zero Audio VAE round-trip) and locking all `65` overlap steps (`39f = 1.625 s`) flat at `0.0` (keeping the seam edge bit-identical) allows Pass 2 to chain seamlessly across full-length songs.
3. **Full-Song CLI (`--mode song` in [`bench/h3_kinematic_cover.py`](../h3_kinematic_cover.py), `8/8` checks PASS in [`bench/check_h3_kinematic_cover.py`](../check_h3_kinematic_cover.py)):**
   - Separates the entire source track **once** via `MelBand-RoFormer` (`44.1 kHz` float32, `0.0 st`), resamples **once** via `soxr`, supports generic `--segments` (`start:end`, `gap=sec`, `tail=sec`), applies **one** global active-vocal scalar RMS gain (`max_gain_db=12.0` cap — preventing bleed amplification on silent/instrumental windows), and auto-disables `<Audio 2>` routing (`use_router=False`) on instrumental-only windows (`voc_active_frac < 0.08`).
   - Chains Pass 1 and Pass 3 via `MiniMaxH3EncodeTrack` + `MiniMaxH3FreezeAudioWindow(context_frames=39)` + lossless `SaveLatent`/`LoadLatent`, stitches Pass 2 windows via a `200 ms` equal-amplitude Hann crossfade centered inside the `1.625 s` bit-identical overlap (`stitch_pass2_audio`), and trims/muxes Pass 3 (`stitch_pass3_video`, `256k` AAC, `bt709`).
   - Supports `--windows 0 1` (for 2-window seam proofs before long runs), `--only-window K`, and `--skip-existing` per-window resumability.

---

## 5. Accelerated 3-Pass Full-Song Relay Verification (`16` Windows, `137.625 s`)

Added Pika-6 acceleration for Pass 1 & Pass 3 (`--pass1-pika`, `--pass3-pika`) and `MiniMaxH3FrozenVideoCache(fp8)` + rectangular `Q_live` `AudioRefRouter` acceleration for Pass 2 (`--pass2-frozen-cache`, `--pass2-cache-precision fp8`, commit `6d3993c3`), cutting per-window wall-clock from `~23.6 min` (`Base-28` × 3) to `~7.2 min` (`3.3×` end-to-end speedup) on RTX 4090 (`243f` / `1024x768`, `~60.6k` tokens):

| Stage / Gate | Runtime (per window) | Key Verification Metric | Verdict |
| :--- | :---: | :--- | :--- |
| **Gate A — Pass 1 (`--pass1-pika`)** | `147.1 s` cold / `126.1 s` warm (`3.85×` vs `~485 s`) | Lip-sync & strum timing match on `w06`; `w07..w15` chained cleanly | **PASS** |
| **Gate B — Pass 2 (`FrozenVideoCache(fp8)` + `AudioRefRouter`)** | `189.1 s` matched-seed / `~183 s` warm (`2.43×` vs `445 s`) | Matched-seed `w00`: `L/R = 0.701/0.602` (vs `0.688/0.604`), `cpp_db = 1.036` (vs `0.967`), `flatness = 0.216` (vs `0.266`), `2,311 / 61,057` live rows (`15.30 GiB` RAM) | **PASS** |
| **Gate C — Pass 3 (`--pass3-pika`)** | `132.1 s` cold / `126.1 s` warm (`3.85×` vs `~485 s`) | Seamless Base-28 (`w01`) → Pika-6 (`w02`) visual handoff; `w03..w15` chained cleanly | **PASS** |
| **Full 16-Window Cover #1 (`137.625 s`, `4,404,000` samples, `rem800 = 0`)** | `15/15` seams `overlap_corr = 1.0` | `rms = -19.09 dB`, `peak = -0.01 dBFS`, `crest = 19.13 dB`, `voc - mix = -3.87 dB`, `hf_cliff = 8,549.3 Hz`, `L/R = 0.6221 / 0.5430`, bands `-10.97 / -4.28 / -4.41 / -8.82 dB` | **FULL PASS** |
| **Full 20-Window Cover #2 (`171.625 s`, `5,492,000` samples, `rem800 = 0`)** | `19/19` seams `overlap_corr = 1.0` (`126.1 s` P1/P3, `183.1 s` P2) | `rms = -19.67 dB`, `peak = -5.12 dBFS`, `crest = 13.52 dB`, `hf_cliff = 10,424.7 Hz`, `L/R = 0.7456 / 0.5260`, `cpp_db = 1.016`, `flatness = 0.1655`, `on_r0 = 0.7687`, `ch_lift = +0.0434`, bands `-2.26 / -11.57 / -5.78 / -13.58 dB` | **FULL PASS** |

- **Operational finding (`w00` leading silence in `<Audio 2>`):** Because `ref_audio_2` uses non-causal cross-attention (`t < 0`), leaving `3.5 s` of leading vocal silence in `w00` (`voc_active_frac = 0.683`) caused Pass 2 to pull vocals `~4 s` early against `<Audio 1>`'s immediate onset. Slicing `--segments` to begin right at the vocal pickup (`voc_active_frac = 0.990`) eliminated the early drift completely across all `20` windows (`19/19` seamless transitions and clean outro fade).
