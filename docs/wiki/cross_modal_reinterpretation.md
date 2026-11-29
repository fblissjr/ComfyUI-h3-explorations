# Cross-Modal Reinterpretation in MiniMax H3

Turn a source audio or motion guide into a **fresh audio + video rendition in a new acoustic and visual world** — grounded in the source's melody, timing, or trajectory, without `1:1` signal cloning, LoRA training, external voice/music generators, or waveform pitch-shifting (`0.0 st`).

> **Core Rule:** MiniMax H3 succeeds when you treat source material as a **temporary structural scaffold** — anchoring coarse timing, melody, or trajectory during the first half of sampling (`b: 1.0 → 0.500`), then releasing it completely so the second half (`b: 0.500 → 0.0`) generates natively on the target references' manifold (`<Picture 1..N>`, `<Audio 1>`). The result is *"a transformed thing grounded in data — its own thing, yet clearly the same piece"*, rather than a stiff `1:1` vocal paste or sliding cutout.

**Primary Code & Companions:**
- **Block-depth audio router:** [`audio_ref_router.py`](../../audio_ref_router.py) (`audio_ref_router.py::MiniMaxH3AudioRefRouter`, offline check [`bench/check_music_cover_routing.py`](../../bench/check_music_cover_routing.py) `7/7` PASS)
- **Frozen-video row cache (rectangular `Q_live` composition, `6d3993c3`):** [`frozen_video_cache.py`](../../frozen_video_cache.py) (`frozen_video_cache.py::MiniMaxH3FrozenVideoCache`, offline check [`bench/check_frozen_video_cache.py`](../../bench/check_frozen_video_cache.py))
- **3-pass single-clip & full-song builder:** [`bench/h3_kinematic_cover.py`](../../bench/h3_kinematic_cover.py) (`bench/h3_kinematic_cover.py::build_pass2_ref_audio_2_cover_graph`, offline check [`bench/check_h3_kinematic_cover.py`](../../bench/check_h3_kinematic_cover.py) `9/9` PASS)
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

Longer tracks chain seamlessly on H3's dual-clock `39 + 51m` grid (`window = 243f = 10.125 s`, `context = 39f = 1.625 s`, `stride = 204f = 8.500 s`) via `bench/h3_kinematic_cover.py --mode song` (`9/9` checks PASS in [`bench/check_h3_kinematic_cover.py`](../../bench/check_h3_kinematic_cover.py), with optional `--pass1-pika`, `--pass3-pika`, and `--pass2-frozen-cache` speed flags landed in `6d3993c3`):

- **Whole-track stem prep (zero bleed boost on quiet bars):** Separate the full source track **once** at `44.1 kHz` float32 (`0.0 st`), resample **once** via `soxr` to `32 kHz`, apply **one** global active-vocal scalar RMS gain clamped at `max_gain_db = 12.0` (so silent/instrumental windows never amplify `-50 dBFS` residual bleed), and automatically bypass `<Audio 2>` routing (`use_router = False`) on instrumental-only windows (`voc_active_frac < 0.08`).
- **Lossless latent-tail chaining in both modalities:**
  - **Pass 1 & Pass 3 (Video):** `SaveLatent` / `LoadLatent` + `MiniMaxH3EncodeTrack` + `audio_freeze.py::MiniMaxH3FreezeAudioWindow(context_frames=39)`.
  - **Pass 2 (Audio):** `audio_refine.py::MiniMaxH3AudioRefineMask(previous_audio=..., context_audio_steps=65)` (`audio_refine.py:51-73, 96-135`, `4/4` checks PASS in [`bench/check_audio_refine.py`](../../bench/check_audio_refine.py)) copies the prior window's trailing `65` `40 Hz` latent steps (`39f = 1.625 s`) directly in latent space (`scale_factor = 1.0`, zero AudioVAE round-trip) and freezes all `65` steps flat at mask `0.0`.
- **Stitching:** Pass 2 `.flac` windows crossfade with a `200 ms` equal-amplitude Hann window centered at `0.8125 s` inside the bit-identical `1.625 s` overlap (`712.5 ms` clear of BigVGAN decode edges); Pass 3 trims `context_frames` overlaps and muxes with `pass2_cover_full.flac` (`256k` AAC, `bt709`).
- **Verified `W0 → W1` (`18.625 s`) seam proof:** `overlap_corr = 1.0000` (`-19.61` vs `-19.60 dB` overlap RMS, `rem800 = 0`), `rms = -19.26 dB`, `peak = -0.01 dBFS`, `crest = 19.15 dB`, `hf_cliff = 8,549 Hz`, `L/R = 0.667` full / `0.595` vocal, bands `-9.27 / -4.50 / -3.97 / -11.06 dB`, with an invisible audio + video seam across `0:08.5–0:10.5` and zero source-singer bleed on the isolated vocal stem.

---

## 5. ETL Data-Flow DAG, Window Blast Radius, & Repeatability

### End-to-End ETL Data-Flow DAG

```mermaid
flowchart LR
    classDef src fill:#1e3a5f,stroke:#60a5fa,color:#f8fafc
    classDef auto fill:#14432a,stroke:#34d399,color:#f8fafc
    classDef manual fill:#5c3a0a,stroke:#fbbf24,color:#fef3c7
    classDef lat fill:#3b1f5e,stroke:#c084fc,color:#f3e8ff
    classDef out fill:#1e3a5f,stroke:#38bdf8,stroke-width:2px,color:#f8fafc

    subgraph S["1. Sources (Immutable Inputs)"]
        A0["Source Track A (0.0 st)"]:::src
        P0["Picture 1..N (Target B Stills)"]:::src
        R1["Audio 1 (4.875 s Target B Timbre)"]:::src
        L0["Official Lyrics + Segments Spec"]:::manual
    end

    subgraph E0["2. Stage 0 & 0.5 - Extract & Plan"]
        PREP["prepare_song_track: RoFormer 1x + soxr 32k + Global RMS Norm + 243f/39f Slice"]:::auto
        PLAN["song_plan.json + full_voc_32k.wav + wXX target_voc_32k.wav"]:::lat
        PCOMP["Prompt Compiler: Lyric Alignment + Shot Cuts + Bridge Cues (Manual Gap)"]:::manual
        PJSON["prompts_song.json (pass1 / pass2 / pass3 per window)"]:::lat
    end

    subgraph P1["3. Pass 1 - Audio to Video Driver"]
        G1["FreezeAudioWindow (Pika-6 126 s/win or Base-28 485 s/win, audio_mask=0, NO Audio 1)"]:::auto
        L1["wXX/pass1_video.latent (21 MB lossless) + pass1_kinematic.mp4"]:::lat
    end

    subgraph P2["4. Pass 2 - Dual-Audio Cover Synthesis"]
        G2["AudioRefineMask + AudioRefRouter + FrozenVideoCache fp8 (Base-28 189 s/win, drop Audio 2 at 0.48)"]:::auto
        L2["wXX/pass2_audio.latent (111 KB) + wXX/pass2_cover_audio.flac"]:::lat
        SA["stitch_pass2_audio (200 ms Hann xfade in 1.625 s overlap)"]:::auto
        MA["pass2_cover_full.flac + pass2_stitch_report.json"]:::out
    end

    subgraph P3["5. Pass 3 - Audio to Final Video"]
        G3["FreezeAudioWindow (Base-28 475 s/win or optional Pika-6, audio_mask=0)"]:::auto
        L3["wXX/pass3_video.latent + wXX/pass3_final_video.mp4"]:::lat
        SV["stitch_pass3_video (trim 39f + BT.709 concat + 256k AAC mux)"]:::auto
    end

    subgraph OUT["6. Deliverables & QA"]
        FIN["pass3_final_full.mp4 (1024x768, 24 fps)"]:::out
        QA["RoFormer + audio_audit_sheet.py + Ear/Eye Check (audit_full.png)"]:::manual
    end

    A0 --> PREP
    L0 --> PREP
    L0 --> PCOMP
    PREP --> PLAN
    PLAN --> PCOMP
    PCOMP --> PJSON

    P0 --> G1
    PLAN -->|"full_voc_32k.wav"| G1
    PJSON --> G1
    G1 --> L1

    P0 --> G2
    R1 -->|"Audio 1 (timbre)"| G2
    PLAN -->|"wXX target_voc (Audio 2)"| G2
    L1 -->|"lossless video carry"| G2
    PJSON --> G2
    G2 --> L2
    L2 --> SA
    SA --> MA

    P0 --> G3
    MA -->|"frozen master audio"| G3
    PJSON --> G3
    G3 --> L3
    L3 --> SV
    MA --> SV
    SV --> FIN

    MA --> QA
    R1 --> QA
    FIN --> QA
```

### Temporal Window Chaining & Re-Run Blast Radius (`w00 -> wN-1`)

Because each window inherits a lossless latent tail from window `k - 1` (`39f` video latent in Pass 1/3; `65` `40 Hz` audio steps in Pass 2), each pass forms a sequential chain. Re-seeding or editing window `wK` has a strict, predictable downstream invalidation cone:

```mermaid
flowchart LR
    classDef cached fill:#14432a,stroke:#34d399,color:#f8fafc
    classDef edited fill:#7c2d12,stroke:#fb923c,stroke-width:2px,color:#ffedd5
    classDef rerun fill:#3b1f5e,stroke:#c084fc,color:#f3e8ff

    subgraph P1C["Pass 1 Chain (39f video latent carry)"]
        direction LR
        P1_0["w00..wK-1 (cached)"]:::cached --> P1_K["wK (cached)"]:::cached --> P1_N["wK+1..wN-1 (cached)"]:::cached
    end

    subgraph P2C["Pass 2 Chain (65-step 40 Hz audio latent carry)"]
        direction LR
        P2_0["w00..wK-1 (cached)"]:::cached --> P2_K["wK RE-SEEDED"]:::edited --> P2_N["wK+1..wN-1 (re-run)"]:::rerun
    end

    subgraph P3C["Pass 3 Chain (39f video latent carry)"]
        direction LR
        P3_0["w00..wK-1 (cached)"]:::cached --> P3_K["wK (re-run)"]:::rerun --> P3_N["wK+1..wN-1 (re-run)"]:::rerun
    end

    P1_K --> P2_K
    P1_N --> P2_N
    P2_K --> P3_K
    P2_N --> P3_N
```

- **Re-rolling `wK` in Pass 3** invalidates only Pass 3 `wK..wN-1` + final video stitch (`pass2_cover_full.flac` untouched).
- **Re-rolling `wK` in Pass 2** preserves all of Pass 1 and `w00..wK-1`, invalidating Pass 2 `wK..wN-1` + Hann stitch + Pass 3 `wK..wN-1`.

### ETL Stage Lineage & Measured RTX 4090 Timings (`243f / 39f`, `1024x768`)

| Stage | Primary Transform / Nodes | Artifacts (`$H3_OUTPUT_DIR/Video/h3_kinematic_covers/<job>/`) | Format / Contract | Measured Time (RTX 4090) | Automation Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sources** | User-supplied inputs (`0.0 st` source track, Target B stills, `<= 4.875 s` timbre clip) | `ref_audio_1_4875ms_32k.wav`, `<Picture 1..N>`, source track | WAV / PNG | Static | Manual once per source/performer |
| **Stage 0: Prep** | `prepare_song_track`: `MelBand-RoFormer` (1× full track) → `soxr` 32 kHz → global active-RMS gain → `243f/39f` slice | `song_plan.json`, `full_{mix,voc}_32k.wav`, `windows/wXX/target_{mix,voc}_32k.wav` (mirrored to `$H3_INPUT_DIR`) | `32 kHz` PCM16 WAV (`~1.3 MB/win`), `rem800 == 0` | `~20–30 s` total | **CLI** (`--stage prepare`); `--segments` / chop mutes manual |
| **Stage 0.5: Prompts** | Lyric-to-window alignment, `[Shot 1]`/`[Shot 2]` phrase splits, closed-mouth bridge cues | `lyric_map.json`, `prompts_song.json` | JSON (`{pass1, pass2, pass3}` per window) | `~5–10 min` | **Manual / Agent** *(primary automation gap)* |
| **Pass 1 (`A → V`)** | `build_pass1_kinematic_video_graph`: `MiniMaxH3EncodeTrack` → `MiniMaxH3FreezeAudioWindow(39f, audio_mask=0)` + `MiniMaxH3QueryRouter` | `windows/wXX/pass1_video.latent` (`21 MB`), `pass1_kinematic.mp4` (`~3.7 MB`) | Lossless `.latent` + H.264 preview | **`126.1 s/win`** warm (`147.1 s` cold) with `--pass1-pika` (`2026-11-29`, `w06..w15`) vs `~485 s/win` Base-28 | **CLI** (`--stage pass1 --skip-existing --pass1-pika`) |
| **Pass 2 (`V + 2A → A`)** | `build_pass2_ref_audio_2_cover_graph` + `stitch_pass2_audio`: `MiniMaxH3AudioRefineMask(v=0, a=1, ctx=65)` → Base-28 + `MiniMaxH3AudioRefRouter(ref_audio_2, split=38, drop@0.48)` + `MiniMaxH3FrozenVideoCache(fp8)` (`6d3993c3`) | `windows/wXX/pass2_audio.latent` (`111 KB`), `pass2_cover_audio.flac`, **`pass2_cover_full.flac`**, `pass2_stitch_report.json` | `32 kHz` 24-bit FLAC, `rem800 == 0`, `200 ms` Hann xfade | **`189.1 s/win`** with `--pass2-frozen-cache --pass2-cache-precision fp8` (`2,311 / 61,057` live rows, `15.30 GiB` RAM, matched-seed A/B verified `2026-11-29`: `L/R = 0.701/0.602`, `cpp_db_med = 1.036`, `flatness = 0.216` vs stock `445 s/win`, `L/R = 0.688/0.604`, `cpp_db_med = 0.967`, `flatness = 0.266`) | **CLI** (`--stage pass2 --skip-existing --pass2-frozen-cache`) |
| **Pass 3 (`A → V`)** | `build_pass3_final_video_graph` + `stitch_pass3_video`: `MiniMaxH3EncodeTrack` → `MiniMaxH3FreezeAudioWindow(39f, audio_mask=0)` + `MiniMaxH3QueryRouter` → trim `39f` & BT.709 concat/mux | `windows/wXX/pass3_video.latent`, `pass3_final_video.mp4`, **`pass3_final_full.mp4`** | `1024x768`, `24 fps` BT.709 H.264 + `256k` AAC | `~452–486 s/win` Pure Base-28 (`w00..w01` verified); `--pass3-pika` (`6`-step `lcm`) wired in `6d3993c3` (visual parity pending Gate C A/B) | **CLI** (`--stage pass3 --skip-existing`) |
| **Stage 4: QA / Audit** | `POST /free` → `MelBand-RoFormer` on `pass2_cover_full.flac` → [`bench/audio_audit_sheet.py`](../../bench/audio_audit_sheet.py) | `checks/audit_full.json`, `checks/audit_full.png` | JSON + 4-panel PNG | `~30 s` + direct ear/eye review | Metrics automated; final sign-off human/agent |

### SQLite-Backed DAG CLI (`bench/h3_relay.py` + `bench/relay_db/`)

To turn the 3-pass relay into a repeatable, content-addressed ETL pipeline (modeled on [`bench/lane_db/`](../../bench/lane_db/)), [`bench/h3_relay.py`](../../bench/h3_relay.py) wraps [`bench/h3_kinematic_cover.py`](../../bench/h3_kinematic_cover.py) behind a local SQLite database (`data/relay.sqlite`, gitignored, WAL + `STRICT` tables, zero JSON columns, named runtime roots resolved from `h3.env`):

- **Reusable tracks & performers:** `register-track` (supports `prep_mode = roformer_vocal | passthrough` and typed `mute_voc` spans) and `register-performer` store source tracks and target performer profiles once so multiple projects can share prepared windows without duplicating WAVs.
- **Zero-copy ComfyUI `[output]` paths & write-once runs:** Runs write unique `runs/rNNNN_wXX_<stage>.*` artifacts under `$H3_OUTPUT_DIR` (guarded by `location_is_written_once`) and pass ComfyUI's native `"<relpath> [output]"` paths to `LoadAudio`, `LoadLatent`, and `LoadImage` (validated by [`bench/preflight_graph.py`](../../bench/preflight_graph.py)), eliminating `$H3_INPUT_DIR` copying.
- **Stage 0.5 deterministic prompt compiler:** `compile-prompts` reads a lyrics JSON, detects `-40 dBFS` vocal silences `>= 1.0 s` for closed-mouth acoustic bridge placement, splits `[Shot 1]`/`[Shot 2]` cleanly on phrase boundaries with face + mic + instrument framing, and appends `prompt_rev` rows only when `sha256(body)` changes.
- **Semantic caching, blast-radius planning & seam guardrails:** `plan` / `run` compute canonical `input_hash` keys over semantic inputs (excluding `git_sha`), support `--proof` (`w00..w01`) and `--until <stage>`, auto-halt before Pass 3 if any Pass-2 seam has `overlap_corr < 0.98` or `rem800 != 0`, and support instant A/B seed rollback via `reroll` / `keep` / `reject`.
- **Graph export & legacy backfill:** `graph --format mermaid|dot|json` exports the live DAG with node status, `import-job` backfills existing `h3_kinematic_cover.py` folders in place (`0` copies, `0` stale nodes), and `verify-files --hash` checks disk integrity. Offline CPU tests live in [`bench/check_relay_db.py`](../../bench/check_relay_db.py).

**Remaining optional future work:** Automated forced-alignment lyrics timing (ASR weights are not bundled in v1) and an H3 Studio UI tab.

---

## 6. Proven on Disk vs. Untested Zero-Code Generalizations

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

## 7. Hard Guardrails & Current Code Boundaries

1. **Always use `0.0 st` unshifted source audio** — never `ffmpeg` pitch-shift `<Audio 2>` or Pass-1 drivers; let H3 transpose register natively inside the DiT.
2. **Respect Ref2VA's `<= 15.0 s` total `<Audio>` reference ceiling** (`coderef/MiniMax-H3/README.md:85`): size `<Audio 1>` + `<Audio 2> <= 15.0 s` (e.g., `4.875 s + 10.125 s` for `243f` windows).
3. **Never route `melody_source="cond_audio"` on `Ref2VA`:** `t >= 0` `cond_audio` was never trained upstream (`coderef/sglang/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/task_profiles.py:235-290`); always use trained `melody_source="ref_audio_2"` (`t < 0`).
4. **Ear-check BOTH full mix and isolated vocal/lead stem:** `YIN` F0 cent-error and mean-MFCC `timbre_sim_b` are permanently retired as win gates; judge by direct listening paired with [`bench/audio_audit_sheet.py`](../../bench/audio_audit_sheet.py) (`voc - mix dB`, `hf_cliff`, `crest_db`, `peak_dbfs`, `6`-band tilt, multi-band `L/R_r`).
5. **Current node scope boundary:** [`audio_ref_router.py`](../../audio_ref_router.py) routes block depth on `ref_audio_2` (`Q_aud`), not `<Video 2>` `ref_img` (`Q_vid`); pure visual-trajectory midpoint release currently uses `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` rather than per-block visual reference routing.
