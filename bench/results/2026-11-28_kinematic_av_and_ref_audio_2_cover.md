# Pure-Base MiniMax H3 Bidirectional AV + Native Dual-`<Audio>` Cover Breakthrough (`2026-11-28`)

> **Superseded (`2026-11-30`):** Legacy scripts referenced below (`bench/h3_kinematic_cover.py`, `bench/h3_stem_sep.py`, `bench/audio_audit_sheet.py`, `bench/pitch_lock_metrics.py`, `bench/relay_db/`) were archived to gitignored `archive/bench/cover_legacy_20261130/`. The active zero-preprocessing 2-pass cover pipeline is [`bench/h3_cover.py`](../h3_cover.py) ([`bench/check_h3_cover.py`](../check_h3_cover.py)), documented in [`docs/wiki/cross_modal_reinterpretation.md`](../../docs/wiki/cross_modal_reinterpretation.md).
> **Historical Builder (`2026-11-28..29`):** [`bench/h3_kinematic_cover.py`](../h3_kinematic_cover.py) · **Offline check:** [`bench/check_h3_kinematic_cover.py`](../check_h3_kinematic_cover.py) · **Preprocessing commit:** `6fa5f427`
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

## 5. Multi-Window Acceleration Failures & Retracted `FULL PASS` Claims (`2026-11-29`)

> **RETRACTED:** Earlier entries in this section marked both the `16`-window (`137.625 s`) and `20`-window (`171.625 s`) `FrozenVideoCache(fp8)` + Pika-6 chained runs as **`FULL PASS`** based solely on `overlap_corr = 1.0000` and aggregate averages. Direct ear review and per-window acoustic analysis showed that **both full-song renders failed severe listening and structural checks**, and those `FULL PASS` claims are formally retracted.

### 5.1 What Actually Failed in the `16`-Window & `20`-Window Runs

| Run / Arm | False Metric Claimed | Verified Failure on Disk |
| :--- | :--- | :--- |
| **`FrozenVideoCache(fp8)` single-window A/B (`w00`, Gate B)** | Reported `L/R`, `cpp_db`, and `flatness` close to stock Base-28 | Matched-seed waveform correlation vs uncached stock Base-28 is only **`r = 0.2856`** (`-0.76 dB` RMS drop) because `FrozenVideoCache(fp8)` cached all `50` DiT blocks' frozen audio/context rows at Step `0` (`σ = 1.0`) / Step `14` despite step-varying `Q_live` interactions. |
| **Chained `16`-Window Run #1 (`137.625 s`, `15` hops)** | Reported `15/15` seams `overlap_corr = 1.0` (**`FULL PASS`**) | Chaining `pass2_audio.latent[..., -65:]` 15× under `FrozenVideoCache(fp8)` + Pika-6 + full-window `<Audio 2>` produced a **`+7.9 dB` `1–3 kHz` tin-can resonance spike**, overlapping double-sung seam words, arbitrary `--segments` song excisions (`44.3 s` dropped), and hallucinated drum kits from sonic adjectives in prose. |
| **Chained `20`-Window Run #2 (`171.625 s`, `19` hops)** | Reported `19/19` seams `overlap_corr = 1.0` (**`FULL PASS`**) | Compounded `-7.0 dB` RMS decay (`-17.80 -> -24.79 dB`), `L/R` coherence collapse (`0.881 -> 0.510`), double-sung/out-of-order seam phrases (`w13..w18` zero-lag vocal envelope `r = -0.119 .. +0.062`), and over-prompted eurodance kicks (`<120 Hz = -1.2 dB`) overriding `<Audio 1>`. |

### 5.2 Four Verified Root Causes
1. **Seam double-singing (`overlap_corr = 1.0` vanity gate):** On chained windows (`w01..wN`), `MiniMaxH3AudioRefineMask` froze the `65`-step (`1.625 s`, `39f`) audio prefix (`a_mask[:65] = 0.0`), leaving `8.500 s` (`340` steps) open, while Pass 2 still supplied the full `10.125 s` window vocal stem as `<Audio 2>` (`t < 0` cross-attention) and repeated overlapping words in `<d>`. Because `stitch_pass2_audio` computed `overlap_corr` over the frozen verbatim-copied `0..1.625 s` prefix, it guaranteed `1.0000` even as every chained window re-sang the overlap phrase at `1.625 s+` and pushed later lyrics `~1.6 s` late.
2. **Autoregressive `FrozenVideoCache(fp8)` + Pika-into-Base snowball:** `FrozenVideoCache(fp8)` altered single-window waveform synthesis (`r = 0.2856`), and feeding those modified tails back 16–20× compounded narrowband mid resonance and progressive amplitude/phase collapse.
3. **Deaf Qwen3-VL over-specification & `vendor_guides/ref_en.md` contract bugs:** Qwen3-VL encodes zero audio tokens (`<Audio N>` is bare text to Qwen), so invented drum/production prose in text fought and beat `<Audio 1>`. In addition, `[audio reuse]` was emitted on `reference`-only audio, `<Picture N>` was repeated inside `[Shot N]`, and music prose appeared inside `overall_soundscape` (`vendor_guides/ref_en.md` §2.2, §2.4, §2.8).
4. **Mechanical `8.5 s` strides & mid-song `--segments` cuts:** Cutting fixed `243f / 39f` overlapping windows mid-word forced sequential hops where unchained (`context_frames = 0`) shot-per-window phrase cuts on `39 + 51m` (with `3k`-frame `rem800 = 0` post-decode trims when needed) eliminate overlap drift entirely.

### 5.3 Corrected Pipeline Rules Going Forward
- **Pure Base-28 baseline (`base28` across Pass 1, Pass 2 uncached, Pass 3):** Disable `FrozenVideoCache` and Pika-6 shortcuts by default until any speedup passes matched-seed waveform correlation and multi-window spectral/RMS/phase gates.
- **Ref-first prompting (`ref_en.md`):** Let `<Audio 1>` own timbre and arrangement; use `[reference generation + audio reference]` (never `audio reuse`); cite `<Picture N>` only in `subject_definitions`; keep `overall_soundscape` strictly ambience/room tone; emit open-span `<Audio 2>` + `<d>` lyrics only (explicit cross-cut continuity prose across 2-shot sung spans; `<scenetrans>` is undeclared).
- **Phrase-aligned shot-per-window (`context_frames = 0` at section/breath breaks):** Reset to unchained windows at musical phrase cuts on `39 + 51m` (with optional `3k`-frame `rem800 = 0` trim). When a chained `39f` hop is used mid-phrase, slice Pass-2 `<Audio 2>` strictly to the open span (`target_voc_open_32k.wav`) and emit `new_lyrics` only.

### 5.4 Corrected Unchained Proof & `passthrough` Unseparated-Mix A/B (`2026-11-29`)

1. **`proof2w` (`2` unchained windows, `486f = 20.250 s`, `context_frames = 0`, `MelBand-RoFormer` `<Audio 2>`, `seed = 910427311`):**
   - Clean lyric ordering and zero double-singing across the `10.125 s` window boundary, **halted before Pass 3** by `evaluate_cover_audio_qa`:
   - `MelBand-RoFormer` turned sparse `w00` into `71.4%` silence (`active_frac = 0.286`, `-24.22 dB` vs `-17.33 dB` mix), pausing Pass-1 guitar strumming (`00:01–00:05`) and pulling `w00` Pass 2 down to `-22.36 dB` vs `-16.77 dB` in `w01` (`rms_drift_db = 5.59 dB` > `4.5 dB` gate), plus sample clipping at `23.875 s` and wide `[Shot 1]` framing spawning a stage-right drum kit (`w01` `d1_3k = +9.28 dB` > `+8.5 dB` gate).
2. **Single-window `243f` Chorus-1 `passthrough` A/B (`10.125 s`, Pure Base-28, `prep_mode = "passthrough"`, `include_video_lyrics = False`, `seed = 910427311`):**
   - **Pass 1 (`459.1 s`, unseparated mix frozen, no `<d>` transcript in Pass 1 prompt):** Continuous acoustic guitar strumming and full `10.125 s` lip-sync held cleanly across both `[Shot 1]` and `[Shot 2]` (`00:00–00:09`); `<Picture 2>`'s wide background still introduced a secondary guitarist and static kit in `[Shot 1]` (`00:00–00:05`), while `[Shot 2]` held a clean close portrait.
   - **Pass 2 routing gain/cutoff A/B on unseparated `<Audio 2>` vs prior vocal-stem baselines (`audio_audit_sheet.py`, offline Stage-4 RoFormer):**

| Arm | `<Audio 2>` / Defaults | `RMS / Peak` (`dB`) | `L/R` (`full / voc`) | `cpp_db` med | `flat_1_4k` | `d1_3k` (`dB`) | `ch_lift` (`frac`) | `on_r0` | `t_mgn` | `hf_cliff` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pt_g16_e40` (new default)** | Unseparated mix (`1.6 / 0.40`, `447.2 s`) | `-17.81 / -0.01` (`0` clip) | `0.701 / 0.644` | `1.188` | `0.2076` | `+6.31` | `+0.0280` (`0.850`) | `-0.070` | `+0.0471` | `8549 Hz` |
| **`pt_g30_e48`** | Unseparated mix (`3.0 / 0.48`, `435.1 s`) | `-18.00 / -0.01` (`0` clip) | `0.707 / 0.640` | `1.149` | `0.2414` | `+5.48` | `+0.0187` (`0.650`) | `-0.050` | `+0.0519` | `8549 Hz` |
| **`ctrl_243f`** | RoFormer vocal stem (`3.0 / 0.48`) | `-18.36 / -0.53` | `0.696 / 0.669` | `1.164` | `0.2209` | `+6.85` | `+0.0242` (`0.912`) | `+0.224` | `+0.0496` | `7742 Hz` |
| **`proof2w_w01`** | RoFormer vocal stem (`3.0 / 0.48`) | `-16.77 / -0.49` | `0.676 / 0.644` | `1.071` | `0.2049` | `+9.28` | `+0.0376` (`0.950`) | `+0.188` | `+0.0317` | `8549 Hz` |

   - **Verdict & caveats:** Backing Pass-2 `<Audio 2>` down to **`melody_gain_early = 1.6`, `melody_end_percent = 0.40`** resolved the vocal phase shimmer/recession seen at `3.0 / 0.48`, improved harmonic prominence (`cpp_db_med = 1.188 dB`) and tonal clarity (`flatness = 0.2076`), raised melody lock (`ch_lift = +0.0280`, ahead of `ctrl_243f`), and held `d1_3k` lower than `ctrl_243f` and `proof2w_w01` with `0` clipped samples (`clip_guard`). Remaining trade-offs: unseparated `<Audio 2>` still passes kick/backbeat percussion into the acoustic arrangement (`on_r0 = -0.070` vs `+0.224` on vocal-stem `ctrl_243f`), and multi-window (`2+` windows) unchained passthrough runs remain unverified.
3. **Codebase defaults updated:** `prep_mode = "passthrough"` (`MelBand-RoFormer` kept strictly in Stage-4 offline `audit`), Pass 1 always freezes `full_mix_32k.wav`/`target_mix_32k.wav`, `include_video_lyrics = False` (Pass-2-only `<d>` by default), `melody_gain_early = 1.6`, `melody_end_percent = 0.40`, `VHS_LoadVideoFFmpeg(force_rate=24, format="None")` + `ImageScale`, `clip_guard` decode, and positive solo `SHOT_TEMPLATES`.
