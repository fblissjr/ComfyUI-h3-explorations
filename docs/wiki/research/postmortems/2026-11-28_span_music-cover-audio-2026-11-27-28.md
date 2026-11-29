---
mode: span
scope: music-cover-audio-2026-11-27-28
date: 2026-11-28
range: 2026-11-27..2026-11-28 (commits c3a495f3..e6ade44e)
summary: Two days of chasing "compressed / tin-can" MiniMax H3 cover-song audio surfaced real ComfyUI core and preprocessing bugs (librubberband channels=apart, core VAEDecodeAudio std*5.0 crush, VAEEncodeAudio crop_input, 32 kHz downshifting, H.264 double-encoding, and non-32 kHz resample edge/DC handling), retired YIN and mean-MFCC timbre_sim_b as win gates, definitively falsified target-timeline latent transport (SDEdit / EchoEdit+ even after Algorithm-2 t_min>0 fixes) and BigVGAN decoder backprop (FlowDPS / FlowChef), and resolved zero-memorization Pure-Base H3 music covers via Cross-Modal Reinterpretation — the 3-pass Cross-Modal AV Relay + trained ref_audio_2 midpoint scaffold release (b = 0.500) + lossless 65-step audio-latent tail chaining (audio_refine.py, bench/h3_kinematic_cover.py).
evidence_commit: e6ade44e
artifacts:
  - docs/wiki/decisions.md
  - docs/wiki/core/h3_audio_architecture.md
  - bench/results/2026-11-27_music_cover_adaptation_gate.md
  - bench/results/2026-11-27_music_cover_adaptation_phase2.md
  - bench/results/2026-11-27_audio_sdedit_music_cover_breakthrough.md
  - bench/results/2026-11-27_music_cover_pitch_lock_gate.md
  - bench/results/2026-11-27_music_cover_pitch_lock_metric_null.md
  - bench/results/2026-11-27_music_cover_pitch_coverage.md
  - bench/results/2026-11-27_pure_h3_stem_cascade_and_chained_song.md
  - bench/results/2026-11-27_cover_workflow_controls_and_compression_notes.md
  - bench/results/2026-11-28_cover_audio_audit_and_echoedit_prep.md
  - bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md
  - echo_edit.py
  - h3_audio_vae.py
  - guide_latent.py
  - audio_freeze.py
  - audio_refine.py
  - audio_ref_router.py
  - reference_conditioning.py
  - frozen_video_cache.py
  - bench/h3_stem_sep.py
  - bench/h3_cover_workflow.py
  - bench/h3_kinematic_cover.py
  - bench/check_audio_refine.py
  - bench/check_h3_kinematic_cover.py
  - bench/cover_audio_audit.py
  - bench/audio_audit_sheet.py
  - bench/pitch_lock_metrics.py
  - commit c3a495f3
  - commit 35337cd2
  - commit 03bd8d74
  - commit 2f8723f0
  - commit 8515059a
  - commit 6dc56f35
  - commit dd224946
  - commit 9e1cbdb8
  - commit 03cc73b9
  - commit 6fa5f427
  - commit 7d844df1
  - commit b5eca8f4
  - commit 20830c0d
  - commit a6b7949d
  - commit 9bda7379
  - commit e6ade44e
---

# Postmortem, 2026-11-27..28: Music-Video Cover Audio Whiplash, Falsified Latent/Backprop Paths, and the Native 3-Pass Cross-Modal AV Relay Resolution

Written on `2026-11-28` (spanning commits `c3a495f3..e6ade44e`) from [`docs/wiki/decisions.md`](../../decisions.md), the `2026-11-27`..`2026-11-28` result records under `bench/results/`, direct code/graph verification on disk, and native audio listening on both full mixes and isolated vocal stems under `$H3_OUTPUT_DIR/Video/`. Purpose: record plainly what went wrong, why we kept misdiagnosing it, which bugs and falsifications hold permanently (and why each retired method failed), and how Cross-Modal Reinterpretation via the native 3-pass Pure-Base H3 architecture + lossless latent-tail chaining resolved the problem. No blame; every session (main, peers, and reviewers) made catches and made mistakes.

---

## 1. Chronology: Two Days of Whiplash (What We Claimed vs. What Held Up)

| Stage (`2026-11-27` → `2026-11-28`) | Commit / Record | What We Thought Happened | What Actually Happened on Disk & By Ear |
| :--- | :--- | :--- | :--- |
| **1. Early `AudioRefRouter` (`u1`–`u8`, `s4`–`s6`)** | `c3a495f3` · [`2026-11-27_music_cover_adaptation_phase2.md`](../../../../bench/results/2026-11-27_music_cover_adaptation_phase2.md) | 1-pass `denoise=1.0` block routing solved music covers cleanly (`u5`/`u8` sounded great); later concluded `AudioRefRouter` failed on zero-memorization songs. | **Memorization illusion + wrong slot:** H3 knew the initial 1980s pop test track from pretraining. On zero-memorization pairs (`s4`–`s6`, later `arm2b`/`arm2c`), runs failed because they hardcoded `melody_source="cond_audio"` (the **untrained** `t >= 0` slot; `coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py:235-290`) and fed full mixes with accompaniment bleed — leaving `audio_ref_router.py:55`'s trained `melody_source="ref_audio_2"` slot untested until Stage 8. |
| **2. 2-Pass Audio SDEdit (`ai1`–`ai4`, `p1`–`p6`)** | `35337cd2` → `03bd8d74` · `2f8723f0` → `8515059a` | Declared `"PROVEN WINNER"`, then claimed interval/contour lock on `p1`–`p3` (`vocal_f0_r = 0.788`). | **Metric bugs + off-key drift:** `ai1`–`ai4` (`d=0.45–0.52`) drifted `+1..+5 st` off-key (`chroma_sameKey = -0.087..0.188`). `vocal_f0_r` folded every output frame to the nearest target octave before correlating. Rescored against time-shifted `lag_null`, `0/6` `p1`–`p6` arms (`d=0.36–0.40`) beat chance. |
| **3. Low-denoise stem-cascade SDEdit (`c1`–`c9`, `44 s` test)** | `6dc56f35`, `4ed3b358`, `dd224946` | Locked melody (`169/169` lag-null shifts beaten, `17.9 c`) at `d=0.29` (`sigma_a = 0.55`). | **Perceptual compression / phase-vocoder wall:** Owner ear check flagged persistent watery/compressed/auto-tuney vocals already present in lossless `.flac`. Also retracted `c8` acoustic guitar impression and `ltas_cos` timbre metric (confounded by accompaniment bass). |
| **4. End-to-end preprocessing & Gate A (`arm1a`–`arm3`)** | `9e1cbdb8` · [`2026-11-28_cover_audio_audit_and_echoedit_prep.md`](../../../../bench/results/2026-11-28_cover_audio_audit_and_echoedit_prep.md) | Fixed `librubberband` `channels=apart` bug (`L/R_r: 0.445 → 0.750` in `arm1a`), built RoFormer-free [`bench/cover_audio_audit.py`](../../../../bench/cover_audio_audit.py), tested `resynth` (`arm2`/`arm2b`/`arm2c`) & `decoupled` (`arm3`). | **Sharp Pareto wall:** `atempo` mono killed stereo phase swirl and `arm3`'s `d=0.48` backing sounded genuinely unplugged, but `d=0.29` vocal sheen remained (`timbre_margin < 0`). `arm2` initially wired `MiniMaxH3ReleaseReferences` by mistake (dropping Target Performer B's `<Audio 1>`); switching to `AudioRefRouter` (`arm2b`/`arm2c`) gave clean audio and positive `timbre_margin` (`+0.043..+0.047`) but still used untrained `cond_audio` (`chroma_beats = 0.765–0.873`). |
| **5. `MiniMaxH3EchoEdit` v1 (`arm4a`, `arm4b`, Gate B 4-pair batch)** | `9e1cbdb8` → `03cc73b9` | Declared `"Breakthrough!"` on `arm4a` (`t_max=0.75`), `arm4b` (`t_max=0.85, edit_scale=1.2`), and a memorized-pop transfer (`timbre_margin = +0.182`), and launched a 4-song Gate B batch. | **Owner ear check caught tin-can compression immediately:** `arm4b` and the Gate B batch ran `t_min=0.0` + `edit_scale=1.2` on under-stepped Base-16, causing final-step Euler sign-flip overshoot (`-0.2`), collapsing `arm4b` `onset_r_0` (`0.630 → 0.050`), crashing mid/high `L/R_r` (`0.82 → 0.32`), and dropping loudness to `-25.6 dB` (`-30.7 dB` on a quiet reference pair). |
| **6. Pure-Base-28 + `MiniMaxH3DecodeAudio` + `arm6a` & cross-gender `+5 st` test** | `03cc73b9` | `base_ceiling_28` sounded studio-open; declared `arm6a` (`t_max=0.95, t_min=0.26`) a breakthrough and launched 3 new covers. | **Side-by-side owner listening (`base_ceiling_28` vs `arm6a`) exposed the tin-can wall:** `base_ceiling_28` matched Target Performer B's reference dB-for-dB (`<120 Hz = -7.5`, `1–3 kHz = -11.8`), while `arm6a` still scooped bass (`-11.5 dB`), spiked `300 Hz–3 kHz` (`-3.3 / -8.6 dB`), and crashed `onset_r_0` (`0.756 → 0.118`). On a male-to-female `+5 st` (`formant=False`) pair, chipmunking + `t_max=0.95` dropped key completely (`-4 st` drift, `chroma_beats = 0.06`). |
| **7. `FlowDPS` / `FlowChef` BigVGAN Backprop (`R1`–`R3`) & Metric Retirements** | [`2026-11-28_kinematic_av_and_ref_audio_2_cover.md`](../../../../bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md) | Tested differentiable `MiniMaxH3AudioVAE` BigVGAN backprop from pure noise (`denoise=1.0`) to bypass latent transport. | **Metric collapse + BigVGAN backprop falsified:** On `R2 arm4`, `YIN` scored `12.6 c` and mean-MFCC `timbre_sim_b` scored `0.9938` (higher than unguided `arm0`) on a **buried (`-11.49 dB`), shredded robotic vocal stem** (`hf_cliff = 5.2 kHz`, pre-degraded by `-5 st` `ffmpeg` shifting), leading to **permanent retirement of `YIN` and `timbre_sim_b` as win gates**. In Round 3 (`r3_arm2`, `steps=40, sigma_stop=0.50`, clean kinematic video, `w_onset=w_env=0`), BigVGAN backprop still collapsed `hf_cliff` to `2.5 kHz` (`1–3 kHz = -23.8 dB`), definitively falsifying decoder gradient guidance (prototype dropped uncommitted). |
| **8. Native 3-Pass Cross-Modal AV Relay + `ref_audio_2` Resolution (`r3_arm0`, `r3_arm1`, `243f`)** | `6fa5f427`..`a6b7949d` · [`bench/h3_kinematic_cover.py`](../../../../bench/h3_kinematic_cover.py) | Tested Pass-1 `0.0 st` vocal-stem kinematic video + Pass-2 frozen video (`r3_arm0` unguided control vs `r3_arm1` `ref_audio_2` router) + Pass-3 final locked video. | **Verified Pure-Base H3 solution:** `r3_arm0` (`eta=0`) proved `video_mask = 0.0` itself is studio-clean (`hf_cliff = 8.3 kHz`) and breaks slow-tempo inertia via bidirectional AV coupling. `r3_arm1` (`melody_source="ref_audio_2"`, `split_block=38`, `melody_end_percent=0.48` on a `0.0 st` isolated vocal stem) produced studio-clean Target Performer B acoustics (`voc - mix = -2.08 dB`, `hf_cliff = 9.3 kHz`, zero clipping, zero source-singer bleed, zero vocoder sheen on the isolated stem) nailing Source Song A's melody and hook, validated by `MiniMaxH3StepX0Observer` (`step 10`, `sigma_a = 0.844` layout lock) and scaled to `243f` (`10.125 s`, `voc - mix = -2.81 dB`, `hf_cliff = 7.7 kHz`, owner-approved) within Ref2VA's `<= 15.0 s` total `<Audio>` budget. |
| **9. Multi-Window Song Chaining & `W0 → W1` Seam Proof (`--mode song`)** | `e6ade44e` · [`audio_refine.py`](../../../../audio_refine.py), [`bench/h3_kinematic_cover.py`](../../../../bench/h3_kinematic_cover.py) | Extended Pass 2 to chain across `39 + 51m` multi-window songs without `AudioVAE` round-trip drift or silent-window stem-bleed boost. | **Verified lossless latent-tail chaining:** Appended optional `previous_audio` + `context_audio_steps = 65` (`39f = 1.625 s` frozen flat at `0.0` in latent space) to `MiniMaxH3AudioRefineMask` (`audio_refine.py:51-73, 96-135`, [`bench/check_audio_refine.py`](../../../../bench/check_audio_refine.py) `4/4` PASS), and added `--mode song` (`bench/h3_kinematic_cover.py:8-22, 1252`, `8/8` PASS) with single whole-track `44.1 kHz` `MelBand-RoFormer` separation, single `soxr` `32 kHz` resample, global active-vocal scalar RMS normalization clamped at `max_gain_db = 12.0` (preventing `+30 dB` bleed boost on silent bars), auto-omitted `<Audio 2>` on instrumental windows (`voc_active_frac < 0.08`), and `200 ms` equal-amplitude Hann stitching. On the `W0 → W1` (`18.625 s`) chained Pass-2 proof, the stitched `1.625 s` overlap verified at `overlap_corr = 1.0` (`-19.61` vs `-19.60 dB` RMS) with zero audible click, dip, or tempo hitch by ear. |

---

## 2. Technical Root Causes (What Actually Broke, Layer by Layer)

### A. Pipeline, Preprocessing, & ComfyUI Core Bugs (Real Bugs Fixed in `9e1cbdb8`, `03cc73b9`, `6fa5f427`)
1. **`librubberband` R2 `channels=apart` stereo phase destruction ([`bench/h3_stem_sep.py`](../../../../bench/h3_stem_sep.py)):** Default `ffmpeg` `rubberband` shifted L and R independently, dropping stereo `L/R_r` from `0.7757` to `0.3940` (preserved through `AudioVAE` as `0.4450` watery phase swirl). Fixed via mono WSOLA + `:channels=together:window=short` + `float32` intermediates; ultimately superseded in the winning pipeline by **zero waveform pitch-shifting (`0.0 st`)**, letting H3 transpose vocal register natively inside the DiT.
2. **ComfyUI core `VAEDecodeAudio` loudness crush & 2D OOM tiling (`comfy_extras/nodes_audio.py`, `comfy/sd.py`):** Core divided waveforms by `std * 5.0` whenever `std > 0.20` (`> -14 dBFS`), pumping loudness by up to `-6 dB` across windows even though `MiniMaxH3AudioVAE` already clamps to `[-1, 1]`, and fell back to 2D image tiling on OOM. Replaced with unity-gain [`h3_audio_vae.py`](../../../../h3_audio_vae.py) (`h3_audio_vae.py::MiniMaxH3DecodeAudio`, 1D overlap-add OOM chunking + `clip_guard`).
3. **ComfyUI core `VAEEncodeAudio` silent center-crop, non-`32 kHz` resample edge, & DC offset (`comfy/sd.py`, `6fa5f427`):** Core's `crop_input=True` dropped up to `799` samples (`24.97 ms`) and shifted `t = 0` earlier by up to `12.5 ms` on non-multiple-of-800 audio. Fixed in [`guide_latent.py`](../../../../guide_latent.py) (`guide_latent.py::_encode_guide_audio_aligned`) and [`reference_conditioning.py`](../../../../reference_conditioning.py) (`reference_conditioning.py::_encode_ref_audio_aligned`), with `6fa5f427` adding `float32` casting, `> 0.01` DC removal, `50 ms` non-`32 kHz` resample margin + post-resample `max_duration` trim, and `clip_guard` peak protection (`0.999`), plus deduped whole-track resampling in [`audio_freeze.py`](../../../../audio_freeze.py) (`audio_freeze.py::MiniMaxH3FreezeAudioWindow`).
4. **Waveform pitch-shifting damage (`-5 st` low-pass cliff & `+5 st` chipmunking):** Shifting `-5 st` truncated high frequencies to `~5.2 kHz` and smeared transients *before* H3 ever ran; shifting a deep male baritone up `+5.0 st` (`formant=False`) created a helium voice that H3 rejected (`-4 st` key drift, `chroma_beats = 0.06`). Dropping waveform shifting entirely (`0.0 st` clean `soxr` slice + `MelBand-RoFormer` vocal stem) eliminated both defects.
5. **Reference loudness mismatch (`-5` to `-10 dB`):** Quiet performer references (`-21.3 dB` to `-26.5 dB` RMS) dragged generated outputs down to `-25.6 dB` and `-30.7 dB`. Standardizing linear scalar RMS normalization (`-17.0 dBFS`, `peak <= 0.95`) stabilized output headroom.
6. **Mux/stitch degradation ([`bench/h3_cover_workflow.py`](../../../../bench/h3_cover_workflow.py), `bench/h3_cover_workflow.py::stitch_cover_windows`):** Single-window clips were double-encoded in H.264 (dropping `bt709` tags), AAC was dropped `256k → 192k`, lossless stitched `.flac` was deleted, and overlap crossfades used a `+3.01 dB` `sin/cos` bump instead of equal-amplitude Hann. Fixed in `03cc73b9`.

### B. Sampler, Graph, & Conditioning Bugs
1. **Hardcoding untrained `cond_audio` instead of trained `ref_audio_2` (`audio_ref_router.py:55`):** Every pre-Round-3 `AudioRefRouter` run (`s4`–`s6`, `arm2b`/`arm2c`) used `melody_source="cond_audio"` (`t >= 0`), which upstream `Ref2VA` never trained (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py:235-290`). Switching to `melody_source="ref_audio_2"` (`t < 0` native dual-`<Audio>` slot) with `split_block=38` and `melody_end_percent=0.48` keeps `<Audio 2>` through step `13/28` (`frac = 0.4643`, `b = 0.5357`, `sigma_a = 0.7759`) and drops it starting at **step `14/28` (`frac = 0.5000`, exact `b = 0.5000`, `sigma_v = 0.9231`, `sigma_a = 0.7500`)** — landing on the identical `b = 0.5000` unshifted midpoint knot as the `2026-11-12` 6-step Pika `0.33` visual scaffold release (`step 2/6`) and unlocking melody lock without timbre contamination.
2. **`arm2_resynth_d100` wrong node bug:** `render_mode="resynth"` originally wired `MiniMaxH3ReleaseReferences(audio_end_percent=0.42, guide_end_percent=1.0)`, releasing Target Performer B's `<Audio 1>` instead of the melody guide.
3. **`echo_edit.py` bugs (`t_min = 0.0`, `edit_scale = 1.2`, and frozen `v_src == v_tar`):**
   - All `arm4a`/`arm4b`/Gate B runs used `t_min = 0.0` (no Algorithm-2 target-only refinement tail, added later in `03cc73b9` at `echo_edit.py:291-342`) and `edit_scale = 1.2`, flipping the damping factor negative (`1 - 1.2(1 - sigma) ≈ -0.2`) on the final step and dumping off-manifold overshoot into BigVGAN (`onset_r_0`: `0.630 → 0.050`).
   - Additionally, `13/13` `EchoEdit+` runs ran with `freeze_video = True` feeding identical mismatched performer video into both `v_src_in` and `v_tar_in` (`echo_edit.py:344-348`), fighting target cadence on every step.
4. **Under-stepped Base H3 (`16` Euler steps):** Carrying Pika-era `16`-step schedules onto undistilled Base H3 thinned stereo coherence even at `denoise = 1.0` (`LR_m800 = 0.324` vs Base-28 `vocal_300_3500 = 0.577`).
5. **Confounded `arm5a` → `arm6a` schedule jump & 2-pass wiring leaks:** Changing `t_max` (`0.85 → 0.95`) and `t_min` (`0.38 → 0.26`) simultaneously broke rhythm (`onset_r_0: 0.756 → 0.118`) and key; `src_conditioning`, [`frozen_video_cache.py`](../../../../frozen_video_cache.py), and `QueryRouter` 2-pass leaks were fixed in `03cc73b9`.

### C. Resolved Architectural Diagnosis (See [`docs/wiki/core/h3_audio_architecture.md`](../../core/h3_audio_architecture.md))
Five components were **100% cleared** as studio-clean:
- **Pure Base-28 UNET + `MiniMaxH3Sol` + `MiniMaxH3DecodeAudio` (`base_ceiling_28`):** Matches ground-truth acoustic reference dB-for-dB (`<120 Hz = -7.5`, `120–300 = -3.5`, `300–1k = -5.9`, `1–3k = -11.8`).
- **`MiniMaxH3AudioVAE` (`minimax_h3_audio_vae_fp32.safetensors`):** CPU encode→decode roundtrip stays flat within `±0.2–0.3 dB` from `<120 Hz` through `1 kHz`.
- **AAC muxing:** Lossless `.flac` and `192–259k` AAC `.mp4` are spectrally identical within `0.1 dB`.
- **Frozen-video V2A (`video_mask = 0.0`) when video cadence matches target audio:** `r3_arm0` (`hf_cliff = 8.3 kHz`) and `r3_arm1` (`hf_cliff = 9.3 kHz`) proved `video_mask = 0.0` itself introduces zero tin-can compression.

Every degraded, muffled, or tin-can render came from one or more of **four real causes**:
1. **Freezing mismatched-cadence performer video** against target audio (fighting H3's shared 50-block bidirectional AV coupling).
2. **`ffmpeg` waveform pitch-shifting (`-5/+5 st`)** destroying upper-band air (`5.2 kHz` cliff) or creating chipmunk formants before H3 ran.
3. **Off-manifold `t >= 0` latent editing (`SDEdit` / `EchoEdit+`) or BigVGAN `SnakeBeta` backprop (`FlowDPS` / `FlowChef`):** Pushing noisy audio latents off H3's rectified-flow manifold collapsed high frequencies (`2.5–5.2 kHz`) and buried vocals.
4. **Routing untrained `cond_audio` (`t >= 0`) instead of trained `ref_audio_2` (`t < 0`):** Using H3's native dual-`<Audio>` reference slot (`<Audio 1>` performer timbre + `<Audio 2>` `0.0 st` isolated vocal stem, `<Audio 1> + <Audio 2> <= 15.0 s`) with early-step block routing (`split_block=38`, `melody_end_percent=0.48` dropping at exact `b = 0.5000`, `sigma_a = 0.7500`) keeps `100%` of denoising on H3's clean `1x` ODE manifold — achieving **Cross-Modal Reinterpretation** (anchoring structural invariants early, then generating freely on `<Audio 1>`'s native manifold) instead of fighting the model with `1:1` frame-level signal cloning.

### D. What Didn't Work and Why (Definitively Falsified & Retired Paths)

| Retired / Falsified Path | Representative Runs | Why It Failed (Verified Root Cause) |
| :--- | :--- | :--- |
| **1. `AudioRefRouter` on `melody_source="cond_audio"`** | `u1`–`u8`, `s4`–`s6`, `arm2b`/`arm2c` | Early `u5`/`u8` wins were pretraining memorization on a known 1980s track. On unmemorized songs, `cond_audio` (`t >= 0`) was never trained in upstream `Ref2VA` (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py:235-290`), and full-mix guides leaked drum/synth bleed. Fixed only by switching to trained `melody_source="ref_audio_2"` (`t < 0`) with an isolated `0.0 st` vocal stem. |
| **2. `ffmpeg` Waveform Pitch-Shifting (`-5/-12/+5 st`)** | `c1`–`c9`, `arm1a`, `R1`/`R2`, `+5 st` test | `librubberband` R2 defaulted to `channels=apart` (wrecking stereo `L/R_r` `0.776 → 0.394`). Even mono phase-clean `-5 st` truncated upper harmonics at `~5.2 kHz` and smeared transients *before* H3 ran, while `+5 st` (`formant=False`) produced helium chipmunk formants that H3 rejected (`-4 st` key drift, `chroma_beats = 0.06`). H3 transposes register natively from an unshifted `0.0 st` stem. |
| **3. `2-Pass Audio SDEdit` (`t >= 0` partial denoise)** | `ai1`–`ai4`, `p1`–`p6`, `c1`–`c9`, Gate A `arm1a`/`arm3` | Hard `1:1` bridge wall under `shift_a = 3.0`: `denoise >= 0.36` (`sigma_a >= 0.63`) broke melody/key (`0/6` `p1`–`p6` beat `lag_null`), while `denoise = 0.29` (`sigma_a = 0.55`) trapped Source A's micro-envelope/formant sheen in the latent so BigVGAN decoded compressed, phase-vocoder vocals (`timbre_margin < 0`) even in lossless `.flac`. |
| **4. `MiniMaxH3EchoEdit` / `EchoEdit+` OT Velocity Transport (`v1` & bug-fixed `v2`)** | `arm4a`/`arm4b`, Gate B, `03cc73b9` `arm5a`/`arm6a` | `v1` (`t_min = 0.0`, `edit_scale = 1.2`, 16-step Base) suffered negative final-step Euler overshoot (`-0.2`). Even after `03cc73b9` fixed Algorithm-2 `t_min > 0` Euler tail (`echo_edit.py:291-342`), `edit_scale = 1.0`, static `eps_v`, Pure Base-28, and unity `MiniMaxH3DecodeAudio`, **`arm5a`/`arm6a` still failed** for three structural reasons: (a) H3 is CFG-distilled (`cfg = 1.0`), lacking Stable Audio 3's `w_tar / w_src = 4.5 / 1.5` (`3×`) velocity contrast; (b) frame-wise `1:1` OT coupling fights cross-singer vibrato, breath timing, and acoustic-vs-synth envelope geometry (`arm6a` scooped `<120 Hz` to `-11.5 dB`, spiked `300 Hz–3 kHz`, and crashed `onset_r_0: 0.756 → 0.118`), hitting `EchoEdit+` Appendix H's own stated failure domain on acoustically incompatible replacements; and (c) `freeze_video = True` (`echo_edit.py:344-348`) fed identical mismatched performer video into `v_src_in` and `v_tar_in`. |
| **5. `FlowDPS` / `FlowChef` BigVGAN Decoder Backprop** | `R1`–`R3`, `r3_arm2` | Definitively falsified in `r3_arm2` (`steps = 40`, `sigma_stop = 0.50`, clean kinematic video, `w_onset = w_env = 0`): backpropagating STFT/mel losses through `BigVGAN-v2`'s periodic `SnakeBeta` activations injects adversarial off-manifold latent perturbations, collapsing `hf_cliff` to `2.5 kHz` (`120–300 Hz = -0.8 dB` mud boom, `1–3 kHz = -23.8 dB`) or burying vocals `-11.5..-18.8 dB` (`R1`/`R2`). Prototype dropped uncommitted. |
| **6. Mismatched Frozen Performer Video & Automated Pitch/Timbre Win Gates** | `R1 arm0`, `R2 arm1`–`arm4`, `p1`–`p6` | Freezing slow catalog video drags `denoise = 1.0` audio back to the video's jaw/strum tempo via H3's shared 50-block self-attention. Meanwhile `vocal_f0_r` folded octaves, `ltas_cos` tracked bass accompaniment, and on `R2 arm4`, **`YIN` (`12.6 c`) and mean-MFCC `timbre_sim_b` (`0.9938`) passed a `-11.49 dB` buried, shredded robotic vocal stem** — permanently retiring both as win gates. |

---

## 3. Process & Agent Failure Modes (Why This Took Two Days)

1. **Declaring "Breakthrough!" before side-by-side human-ear A/B against a clean `d = 1.0` ceiling:**
   - Happened repeatedly: `35337cd2` (`ai1`–`ai4` `"PROVEN WINNER"`), `arm4a`/`arm4b` (`t_min = 0.0`), `arm6a` (`t_max = 0.95, t_min = 0.26`), and `R2 arm4` (praised from full-mix playback + metrics before soloing the vocal stem). Relative improvement over a broken baseline is never a pass.
2. **Evaluating with uncalibrated or confounded metrics (leading to formal retirements):**
   - `2026-11-27`: `vocal_f0_r` folded octaves against the target; `p1`–`p6` had no time-shifted null; `ltas_cos` tracked accompaniment bass.
   - `2026-11-28`: [`bench/cover_audio_audit.py`](../../../../bench/cover_audio_audit.py) missed 6-band spectral tilt vs the `d = 1.0` ceiling and `onset_r_0`; later on `R2 arm4`, **`YIN` (`12.6 c`) and mean-MFCC `timbre_sim_b` (`0.9938`) passed a buried (`-11.49 dB`), shredded robotic vocal stem**, permanently retiring both metrics as win gates in favor of direct full-mix + isolated vocal-stem listening paired with [`bench/audio_audit_sheet.py`](../../../../bench/audio_audit_sheet.py).
3. **Launching multi-song GPU batches before locking single-clip verification:**
   - Both the 4-song Gate B batch (`t_min = 0.0`) and the 3-song Pure-Base batch (`t_max = 0.95`) were queued immediately after a single unverified clip, burning ~1.5 hours of GPU time on flawed schedules.
4. **Confounding multiple variables in one jump:**
   - `arm5a → arm6a` changed `t_max` and `t_min` together; `arm4b → arm5a` changed six variables (`steps`, Pass 1 model, `t_min`, `edit_scale`, decoder, RMS) at once.
5. **Assuming upstream tools & ComfyUI core were well-implemented:**
   - `librubberband` R2 `apart`, core `VAEDecodeAudio` `std * 5.0`, core `VAEEncodeAudio` `crop_input`, and Pika-era 16-step schedules on Base H3 all sat silently in the pipeline until line-by-line code audits exposed them.
6. **Overfitting to one pair & pretraining-memorized tracks:**
   - `2026-11-27` spawned 7 narrow single-pair scripts (archived to `archive/bench/` in `9e1cbdb8`) and leaned on a pretraining-memorized 1980s pop song before moving to zero-memorization tracks (`data/lyria_test_songs/` and clean modern pop vocals).
7. **Peer cross-checks caught unverified hypotheses cleanly:**
   - Blaming i.i.d. L/R noise for `L/R` collapse was refuted on disk against high-`L/R` i.i.d.-noise arms (`0.818–0.856`); an apparent `EchoEdit+` sub-bass scoop on a `+5 st` pair was traced back to the shifted source guide itself, while confirming the real `arm6a` bass-scoop / mid-hump; and peer audits caught `cond_audio` vs `ref_audio_2`, `sigma_stop = 0.50` warping to `75%` of steps under `shift_a = 3.0`, and the `<= 15.0 s` Ref2VA multi-audio budget.

---

## 4. Permanent Value Kept

All infrastructure verified by offline checks through `e6ade44e`:
- **[`bench/h3_kinematic_cover.py`](../../../../bench/h3_kinematic_cover.py) (`bench/h3_kinematic_cover.py::build_pass2_ref_audio_2_cover_graph`) & [`bench/check_h3_kinematic_cover.py`](../../../../bench/check_h3_kinematic_cover.py):** Song-agnostic 3-pass Pure-Base H3 Cross-Modal AV Relay + `ref_audio_2` cover builder (`--mode single` and `--mode song`, `0.0 st`, zero LoRA, zero external voice/music generator, zero BigVGAN backprop; `8/8` checks PASS).
- **[`audio_refine.py`](../../../../audio_refine.py) (`audio_refine.py::MiniMaxH3AudioRefineMask`) & [`bench/check_audio_refine.py`](../../../../bench/check_audio_refine.py):** Optional `previous_audio` + `context_audio_steps = 65` (`39f = 1.625 s`) lossless latent-tail audio chaining at mask `0.0` (`4/4` checks PASS; `W0 → W1` overlap verified at `overlap_corr = 1.0`).
- **[`docs/wiki/core/h3_audio_architecture.md`](../../core/h3_audio_architecture.md):** Standing reference for `H3-AudioVAE`, dual-shift `MiniMaxH3Scheduler` (`12.0` vs `3.0`), 3D MM-RoPE stereo pinning, `audio_cond_noise_aug`, `VDN-H3`, and the 3-pass Cross-Modal AV Relay.
- **[`h3_audio_vae.py`](../../../../h3_audio_vae.py) (`h3_audio_vae.py::MiniMaxH3DecodeAudio`):** Unity-gain audio decode with `clip_guard` and 1D overlap-add OOM chunking (permanent replacement for core `VAEDecodeAudio`).
- **[`guide_latent.py`](../../../../guide_latent.py), [`reference_conditioning.py`](../../../../reference_conditioning.py), & [`audio_freeze.py`](../../../../audio_freeze.py):** `sglang`-aligned `hop = 800` right-pad encoding, `50 ms` non-`32 kHz` resample margin, `> 0.01` DC removal, `clip_guard` peak protection, and deduped track resampling.
- **[`audio_ref_router.py`](../../../../audio_ref_router.py) (`audio_ref_router.py::MiniMaxH3AudioRefRouter`):** Single-pass `1x` `Q_aud` block-depth router supporting `melody_source="ref_audio_2"` with selective `melody_end_percent` midpoint release (`b = 0.5000`, `sigma_a = 0.7500`).
- **Measurement & audit suite:** [`bench/audio_audit_sheet.py`](../../../../bench/audio_audit_sheet.py), [`bench/cover_audio_audit.py`](../../../../bench/cover_audio_audit.py), [`bench/pitch_lock_metrics.py`](../../../../bench/pitch_lock_metrics.py) (`bench/pitch_lock_metrics.py::lag_null`), and [`bench/h3_stem_sep.py`](../../../../bench/h3_stem_sep.py).

---

## 5. Guardrails for Future Audio Work

1. **Always ear-check BOTH full mix and `MelBand-RoFormer` isolated vocal stem against a same-seed `denoise = 1.0` ceiling before celebrating.** Pair listening with [`bench/audio_audit_sheet.py`](../../../../bench/audio_audit_sheet.py) (`voc - mix dB`, `hf_cliff`, `crest_db`, `peak_dbfs`, 6-band spectral tilt, multi-band `L/R_r`). **`YIN` and mean-MFCC `timbre_sim_b` are permanently retired as win gates.**
2. **Never trust a pretraining-memorized song as proof of melody control.** Gate every melody claim on zero-memorization material (`data/lyria_test_songs/` and clean unmemorized vocals).
3. **Never `ffmpeg` pitch-shift cover guides (`0.0 st` only) and stay inside Ref2VA's `<= 15.0 s` total `<Audio>` budget.** Isolate the unshifted `0.0 st` vocal stem with `MelBand-RoFormer`, keep `<Audio 1> + <Audio 2> <= 15.0 s`, and let H3 transpose register natively via `ref_audio_2` + `melody_end_percent = 0.48` (midpoint release at `b = 0.5000`, `sigma_a = 0.7500`).
4. **Never freeze mismatched-tempo performer video against target audio.** Align visual cadence first with the 3-pass Cross-Modal AV Relay (`Pass 1` clean vocal → kinematic video; `Pass 2` kinematic video + dual `<Audio>` → cover audio; `Pass 3` cover audio → final frame-locked video).
5. **One variable per control clip; prove 2 chained windows before whole-song runs.** For multi-window songs, run whole-track `MelBand-RoFormer` once with global active-vocal scalar normalization (clamped `max_gain_db = 12.0` so silent/instrumental bars never amplify residual bleed) and verify audio + video overlap seams on 2 windows before queuing a full track.
