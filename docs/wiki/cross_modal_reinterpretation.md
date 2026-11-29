# Cross-Modal Reinterpretation in MiniMax H3

Turn a source audio or motion guide into a **fresh audio + video rendition in a new acoustic and visual world** — grounded in the source's melody, timing, or trajectory, without `1:1` signal cloning, LoRA training, external voice/music generators, or waveform pitch-shifting (`0.0 st`).

> **Core Rule:** MiniMax H3 succeeds when you treat source material as a **temporary structural scaffold** — anchoring coarse timing, melody, or trajectory during the first half of sampling (`b: 1.0 → 0.500`), then releasing it completely so the second half (`b: 0.500 → 0.0`) generates natively on the target references' manifold (`<Picture 1..N>`, `<Audio 1>`). The result is *"a transformed thing grounded in data — its own thing, yet clearly the same piece"*, rather than a stiff `1:1` vocal paste or sliding cutout.

**Primary Code & Companions:**
- **Block-depth audio router:** [`audio_ref_router.py`](../../audio_ref_router.py) (`audio_ref_router.py::MiniMaxH3AudioRefRouter`)
- **3-pass single-clip & full-song builder:** [`bench/h3_kinematic_cover.py`](../../bench/h3_kinematic_cover.py) (`bench/h3_kinematic_cover.py::build_pass2_ref_audio_2_cover_graph`, offline check [`bench/check_h3_kinematic_cover.py`](../../bench/check_h3_kinematic_cover.py))
- **Lossless latent-tail audio chaining:** [`audio_refine.py`](../../audio_refine.py) (`audio_refine.py::MiniMaxH3AudioRefineMask`, offline check [`bench/check_audio_refine.py`](../../bench/check_audio_refine.py))
- **Unity-gain audio decode:** [`h3_audio_vae.py`](../../h3_audio_vae.py) (`h3_audio_vae.py::MiniMaxH3DecodeAudio`)
- **Related deep dives:** [`core/h3_audio_architecture.md`](core/h3_audio_architecture.md) (AudioVAE, dual-shift scheduler, MM-RoPE stereo), [`steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md`](steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md) (`0.33` visual release proof), [`bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md`](../../bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md) (observed metrics), and [`research/postmortems/2026-11-28_span_music-cover-audio-2026-11-27-28.md`](research/postmortems/2026-11-28_span_music-cover-audio-2026-11-27-28.md) §2.D (all 6 falsified `1:1` paths and why each failed).

---

## 1. Thesis: Grounded Reinterpretation vs. `1:1` Signal Cloning

Every `1:1` frame-matching technique tested on MiniMax H3 hit a hard quality wall when source and target live in different acoustic or physical worlds (for example, upbeat electronic pop reinterpreted as a live unplugged acoustic band, or a 2D cutout sprite reinterpreted as a 3D walking subject):

- **Partial-denoise `SDEdit` (`t >= 0`):** High denoise (`denoise >= 0.36`, `sigma_a >= 0.63` under `shift_a = 3.0`) loses melody/key; low denoise (`denoise = 0.29`, `sigma_a = 0.55`) traps source micro-envelopes and formants in the latent, producing compressed, watery phase-vocoder vocals.
- **Velocity-difference OT transport (`EchoEdit+`):** Even after fixing Algorithm-2 `t_min > 0` refinement tails and unity decoding (`03cc73b9`), H3 is CFG-distilled (`cfg = 1.0`, lacking `3×` `w_tar / w_src` contrast) and frame-wise `1:1` OT coupling fights cross-timbre vibrato, breath timing, and instrument envelopes (`EchoEdit+` Appendix H's own stated boundary).
- **Waveform pitch-shifting (`ffmpeg` `-5/+5 st`):** Truncates upper air at `~5.2 kHz` or creates chipmunk formants before H3 ever runs.
- **Differentiable BigVGAN decoder backprop (`FlowDPS` / `FlowChef`):** Backpropagating spectral losses through `BigVGAN-v2`'s periodic `SnakeBeta` blocks pushes latents off H3's `VA-VAE` manifold, collapsing `hf_cliff` to `2.5 kHz` (`r3_arm2`) or burying vocals `-11.5..-18.8 dB`.

Cross-Modal Reinterpretation avoids all four traps by keeping **`100%` of sampling on H3's native `1x` rectified-flow ODE (`denoise = 1.0`, `0.0 st` source)** and combining two simple mechanisms: **Midpoint Scaffold Release (`b = 0.500`)** and the **3-Pass Cross-Modal AV Relay (`A → V → A → V`)**.

---

## 2. Mechanism 1: Midpoint Scaffold Release (`b = 0.500`)

Under `MiniMaxH3Scheduler` (`shift_v = 12.0`, `shift_a = 3.0`, [`workflows/h3_config.py`](../../workflows/h3_config.py)), unshifted flow-matching progress `b ∈ [1.0, 0.0]` maps to shifted noise levels `σ(b, s) = (s · b) / (1 + (s − 1) · b)`. Two independently discovered release rules — one visual (`2026-11-12` on 6-step Pika) and one audio (`2026-11-28` on 28-step Base) — drop the structural scaffold on the **exact same unshifted flow knot (`b = 0.5000`, `σ_v = 12/13 = 0.9231`, `σ_a = 3/4 = 0.7500`)**:

| Proven Domain | Schedule & Node | Structural Scaffold (Dropped) | Target Manifold Anchor (Kept to `1.0`) | Exact First Dropped Step | What Changes When Released at `b = 0.500` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Visual trajectory (`2026-11-12`)** | 6-step Pika (`PIKA_CONTRACT_KNOTS`), `MiniMaxH3ReleaseReferences` (`video_end_percent = 0.33`) | `<Video 1>` 2D sprite cutout path (`MiniMaxH3AppendSpriteTrajectory`) | `<Picture 1>` subject identity (`end_percent = 1.0`) | **Step `2 / 6`** (`frac = 0.333 >= 0.33`, **`b = 0.5000`**, `σ_v = 0.9231`, `σ_a = 0.7500`) | Replaces rigid sliding 2D cutout (`video_end_percent = 1.0`) with articulated 3D backward leg strides, shadows, and natural street foley while keeping the exact reverse path and jump apex (`f51`). |
| **Audio contour & cadence (`2026-11-28`)** | 28-step Base `simple`, [`audio_ref_router.py`](../../audio_ref_router.py) (`melody_source="ref_audio_2"`, `split_block = 38`, `melody_end_percent = 0.48`) | `<Audio 2>` clean `0.0 st` isolated vocal stem (`t < 0` native dual-`<Audio>` slot) | `<Audio 1>` target timbre + `<Picture 1..N>` (`1.0`) | **Step `14 / 28`** (`frac = 0.5000 >= 0.48`, **`b = 0.5000`**, `σ_v = 0.9231`, `σ_a = 0.7500`; step `13` runs at `b = 0.5357, σ_a = 0.7759`) | Anchors melodic intervals, harmonic turns, and syllable phrasing in `blocks.0..37` during steps `0..13` (`blocks.38..49` firewall `<Audio 2>` at `0.0`), then frees steps `14..27` (`b: 0.500 → 0.0`) to synthesize idiomatic timbre and room acoustics `100%` on `<Audio 1>`'s manifold. |

Direct Tweedie `x0_a` decodes via `MiniMaxH3StepX0Observer` on Pure Base-28 (`bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md`) confirm why `b = 0.500` is the natural handoff point: by **step `10` (`σ_a = 0.844`)** H3 has already locked global melody, lyrics, and chord progression; at **step `14` (`σ_a = 0.750`, `b = 0.500`)** the scaffold drops cleanly; and by **step `21` (`σ_a = 0.500`)** the track is already `~95%` studio-clean target instrumentation and voice.

---

## 3. Mechanism 2: The 3-Pass Cross-Modal AV Relay (`A → V → A → V`)

Because all `50` DiT blocks in MiniMax H3 share full audio-video self-attention, **frozen video steers audio just as strongly as frozen audio steers video** (`AGENTS.md` top rule). Freezing a slow or mismatched-tempo clip of Target Subject B fights Source Track A's rhythm on every step. The **3-Pass Cross-Modal AV Relay** ([`bench/h3_kinematic_cover.py`](../../bench/h3_kinematic_cover.py)) turns that bidirectional coupling into a clean handoff:

1. **Stage 0 — Clean Unshifted Input Prep (`0.0 st`, `soxr` `32 kHz`):**
   - Slice exact dual-clock (`39 + 51m`) windows (`192f = 8.000 s` or `243f = 10.125 s`, `rem800 == 0`) with `soxr` resampling, **zero pitch or tempo shifting (`0.0 st`)**, and linear scalar RMS normalization (`-17.0 dBFS`, `peak <= 0.95`).
   - Isolate a clean vocal/lead stem via `MelBand-RoFormer` ([`bench/h3_stem_sep.py`](../../bench/h3_stem_sep.py)) purely as a read-only structural sensor so source drums/synths never pollute Pass-1 motion or Pass-2 `<Audio 2>` attention.
2. **Pass 1 — `Audio → Video` Kinematic Driver ([`audio_freeze.py`](../../audio_freeze.py)):**
   - Freeze the `0.0 st` isolated stem at `t >= 0` (`audio_freeze.py::MiniMaxH3FreezeAudio`, `audio_mask = 0.0`, `level = "clip_guard"`) with `<Picture 1..N>` ONLY (**no `<Audio 1>`**, so Target Subject B's catalog tempo cannot drag cadence) and `MiniMaxH3QueryRouter(section_split="soundscape_to_audio")`.
   - Save the lossless Pass-1 video latent (`SaveLatent`) so Pass 2 avoids any video-VAE round-trip.
3. **Pass 2 — `Video + Dual <Audio> → Reinterpreted Audio` ([`audio_ref_router.py`](../../audio_ref_router.py)):**
   - Lock Pass-1's cadence-matched video via `audio_refine.py::MiniMaxH3AudioRefineMask(video_mask=0.0, audio_mask=1.0)`.
   - Attach `<Picture 1..N>` + **`<Audio 1>`** (Target B acoustic/timbre reference) + **`<Audio 2>`** (`0.0 st` clean structural stem) inside Ref2VA's **`<= 15.0 s` total audio-reference budget** (e.g., `4.875 s` `<Audio 1>` + `10.125 s` `<Audio 2>` = `15.000 s` exact for `243f` windows).
   - Route through `audio_ref_router.py::MiniMaxH3AudioRefRouter(melody_source="ref_audio_2", split_block=38, melody_gain_early=3.0, melody_gain_late=0.0, timbre_gain_early=0.25, timbre_gain_late=2.5, melody_end_percent=0.48, melody_clean_level=1.0)` on Pure Base-28 (`euler`/`simple`, `denoise = 1.0`), decode with unity-gain `h3_audio_vae.py::MiniMaxH3DecodeAudio(level="clip_guard")`, and save both lossless `32 kHz` `.flac` and `pass2_audio.latent`.
4. **Pass 3 — `Reinterpreted Audio → Final Locked Video`:**
   - Freeze Pass 2's finished `.flac` back through `MiniMaxH3FreezeAudio` + `MiniMaxH3QueryRouter` + `<Picture 1..N>` so final facial micro-expressions, breaths, and physical motion lock frame-for-frame to the reinterpreted soundtrack.

---

## 4. Multi-Window Chaining Across `39 + 51m` Timelines (`--mode song`)

Longer tracks chain seamlessly on H3's dual-clock `39 + 51m` grid (`window = 243f = 10.125 s`, `context = 39f = 1.625 s`, `stride = 204f = 8.500 s`) via `bench/h3_kinematic_cover.py --mode song` (`bench/h3_kinematic_cover.py:8-22, 1252`, `8/8` checks PASS in [`bench/check_h3_kinematic_cover.py`](../../bench/check_h3_kinematic_cover.py)):

- **Whole-track stem prep (zero bleed boost on quiet bars):** Separate the full source track **once** at `44.1 kHz` float32 (`0.0 st`), resample **once** via `soxr` to `32 kHz`, apply **one** global active-vocal scalar RMS gain clamped at `max_gain_db = 12.0` (so silent/instrumental windows never amplify `-50 dBFS` residual bleed), and automatically bypass `<Audio 2>` routing (`use_router = False`) on instrumental-only windows (`voc_active_frac < 0.08`).
- **Lossless latent-tail chaining in both modalities:**
  - **Pass 1 & Pass 3 (Video):** `SaveLatent` / `LoadLatent` + `MiniMaxH3EncodeTrack` + `audio_freeze.py::MiniMaxH3FreezeAudioWindow(context_frames=39)`.
  - **Pass 2 (Audio):** `audio_refine.py::MiniMaxH3AudioRefineMask(previous_audio=..., context_audio_steps=65)` (`audio_refine.py:51-73, 96-135`, `4/4` checks PASS in [`bench/check_audio_refine.py`](../../bench/check_audio_refine.py)) copies the prior window's trailing `65` `40 Hz` latent steps (`39f = 1.625 s`) directly in latent space (`scale_factor = 1.0`, zero AudioVAE round-trip) and freezes all `65` steps flat at mask `0.0`.
- **Stitching:** Pass 2 `.flac` windows crossfade with a `200 ms` equal-amplitude Hann window centered at `0.8125 s` inside the bit-identical `1.625 s` overlap (`712.5 ms` clear of BigVGAN decode edges); Pass 3 trims `context_frames` overlaps and muxes with `pass2_cover_full.flac` (`256k` AAC, `bt709`).
- **Verified `W0 → W1` (`18.625 s`) seam proof:** `overlap_corr = 1.0000` (`-19.61` vs `-19.60 dB` overlap RMS, `rem800 = 0`), `rms = -19.26 dB`, `peak = -0.01 dBFS`, `crest = 19.15 dB`, `hf_cliff = 8,549 Hz`, `L/R = 0.667` full / `0.595` vocal, bands `-9.27 / -4.50 / -3.97 / -11.06 dB`, with an invisible audio + video seam across `0:08.5–0:10.5` and zero source-singer bleed on the isolated vocal stem.

---

## 5. Proven on Disk vs. Untested Zero-Code Generalizations

Nothing inside [`audio_ref_router.py`](../../audio_ref_router.py) or [`bench/h3_kinematic_cover.py`](../../bench/h3_kinematic_cover.py) is music-specific — both operate purely on a clean `0.0 st` structural audio guide plus target `<Picture 1..N>` and `<Audio 1>` references. Still, keep proven renders strictly separated from untested generalizations:

| Status | Domain / Use Case | Mechanism & Evidence |
| :--- | :--- | :--- |
| **Proven in Renders** | **Musical covers (single-window `192f` / `243f`)** | Pure Base-28 3-pass relay + `ref_audio_2` (`split_block=38, melody_end_percent=0.48`): `r3_arm1` (`192f`, `voc - mix = -2.08 dB`, `hf_cliff = 9.3 kHz`) & `243f` (`10.125 s`, `voc - mix = -2.81 dB`, `hf_cliff = 7.7 kHz`, `L/R = 0.696 / 0.669`, owner + peer ear/eye verified on full mix, isolated vocal stem, and Pass-3 video). |
| **Proven in Renders** | **Multi-window chained audio-video (`W0 → W1`, `18.625 s`)** | `MiniMaxH3AudioRefineMask(previous_audio, context_audio_steps=65)` + `--mode song`: `overlap_corr = 1.0000`, `hf_cliff = 8.5 kHz`, zero audible/visual seam jump across `0:08.5–0:10.5`. |
| **Proven in Renders** | **Non-human visual trajectory reinterpretation (`124f`)** | `2026-11-12` 6-step Pika `MiniMaxH3AppendSpriteTrajectory` + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` (`b = 0.5000`): turned a rigid 2D tortoise cutout into natural 3D backward leg strides (`-378..-434 px`) and timed jump apex (`f51`). |
| **Untested (Zero-Code)** | **Physical / material foley & impact world transfer** | Dry tap/impact rhythm track (`<Audio 2>`) driving Pass-1 physical collisions and Pass-2 material acoustics (`<Audio 1>` + `<Picture 1..N>`), locked in Pass 3. |
| **Untested (Zero-Code)** | **Rough acoustic sketch / humming → full arrangement** | Unshifted `0.0 st` phone hum or sparse scratch demo (`<Audio 2>`) reinterpreted into a full live band or orchestral scene (`<Audio 1>` + `<Picture 1..N>`). |
| **Untested (Zero-Code)** | **Spoken cadence / prosody reinterpretation** | Scratch voice memo (`<Audio 2>`) setting pauses, pitch arcs, and timing while Target Subject B (`<Picture 1..N>` + `<Audio 1>`) delivers the line in their own voice and room acoustics. |

---

## 6. Hard Guardrails & Current Code Boundaries

1. **Always use `0.0 st` unshifted source audio** — never `ffmpeg` pitch-shift `<Audio 2>` or Pass-1 drivers; let H3 transpose register natively inside the DiT.
2. **Respect Ref2VA's `<= 15.0 s` total `<Audio>` reference ceiling** (`coderef/MiniMax-H3/README.md:85`): size `<Audio 1>` + `<Audio 2> <= 15.0 s` (e.g., `4.875 s + 10.125 s` for `243f` windows).
3. **Never route `melody_source="cond_audio"` on `Ref2VA`:** `t >= 0` `cond_audio` was never trained upstream (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py:235-290`); always use trained `melody_source="ref_audio_2"` (`t < 0`).
4. **Ear-check BOTH full mix and isolated vocal/lead stem:** `YIN` F0 cent-error and mean-MFCC `timbre_sim_b` are permanently retired as win gates; judge by direct listening paired with [`bench/audio_audit_sheet.py`](../../bench/audio_audit_sheet.py) (`voc - mix dB`, `hf_cliff`, `crest_db`, `peak_dbfs`, `6`-band tilt, multi-band `L/R_r`).
5. **Current node scope boundary:** [`audio_ref_router.py`](../../audio_ref_router.py) routes block depth on `ref_audio_2` (`Q_aud`), not `<Video 2>` `ref_img` (`Q_vid`); pure visual-trajectory midpoint release currently uses `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` rather than per-block visual reference routing.
