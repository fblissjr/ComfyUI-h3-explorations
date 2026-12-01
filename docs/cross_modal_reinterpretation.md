# Cross-Modal Reinterpretation in MiniMax H3

Turn a raw source audio track or motion guide into a **fresh audio + video cover/reinterpretation in a new acoustic and visual world** — grounded in the source's melody and cadence, without `1:1` signal cloning, LoRA training, external voice/music generators, stem separation (`MelBand-RoFormer`), external `ffmpeg` audio resampling/`int16` staging, or waveform pitch-shifting (`0.0 st`).

> **Core Rule:** MiniMax H3 succeeds when you treat source material as a **temporary structural scaffold** — anchoring coarse timing, melody, or trajectory during the first half of sampling (`b: 1.0 -> 0.500`), then releasing it completely so the second half (`b: 0.500 -> 0.0`) generates natively on the target references' manifold (`<Picture 1..N>`, `<Audio 1>`). Feed raw `.mp3`/`.wav`/`.flac`/`.webm` files directly through ComfyUI's `LoadAudio` + stock `TrimAudioDuration` into our `sglang`-aligned `float32` nodes, keep `melody_clean_level = 1.0`, inspect inputs & outputs with the non-blocking [`bench/preflight_transform.py`](../bench/preflight_transform.py) checker, and put plain `<d>[Language] ...</d>` lyrics in **both** Pass 1 and Pass 2.

**Primary Code & Companions:**
- **Block-depth audio router:** [`audio_ref_router.py`](../audio_ref_router.py) (`audio_ref_router.py::MiniMaxH3AudioRefRouter`, offline check [`bench/check_music_cover_routing.py`](../bench/check_music_cover_routing.py) `6/6` PASS)
- **Zero-preprocessing 2-pass cover builder:** [`bench/h3_cover.py`](../bench/h3_cover.py) (`bench/h3_cover.py::build_pass2_graph`, offline check [`bench/check_h3_cover.py`](../bench/check_h3_cover.py) `3/3` PASS)
- **End-to-end tensor, RoPE, mask & showdown trace (`2026-12-01`):** [`research/2026-12-01_cover_transformation_trace_and_gap_map.md`](research/2026-12-01_cover_transformation_trace_and_gap_map.md) + `data/h3_cover_proofs_20261201/espresso_showdown_summary.json`
- **Unified Any-to-Any & Audio Preflight (`2026-12-01`):** [`bench/preflight_transform.py`](../bench/preflight_transform.py) (`bench/preflight_transform.py::inspect_graph`), [`bench/preflight_audio.py`](../bench/preflight_audio.py), [`h3_rules.py`](../h3_rules.py) (`h3_rules.py::audit_video_target`, `h3_rules.py::audit_video_input`), [`h3_audio_rules.py`](../h3_audio_rules.py), and [`core/h3_audio_rules.md`](core/h3_audio_rules.md) (`bench/check_audio_rules.py` `6/6` ok)
- **Audio freeze (Pass 1):** [`audio_freeze.py`](../audio_freeze.py) (`audio_freeze.py::MiniMaxH3FreezeAudio`)
- **Ref-audio & image alignment (`sglang` parity):** [`reference_conditioning.py`](../reference_conditioning.py), [`audio_resample.py`](../audio_resample.py)
- **Latent audio refine mask:** [`audio_refine.py`](../audio_refine.py) (`audio_refine.py::MiniMaxH3AudioRefineMask`, offline check [`bench/check_audio_refine.py`](../bench/check_audio_refine.py))
- **Unity-gain audio decode:** [`h3_audio_vae.py`](../h3_audio_vae.py) (`h3_audio_vae.py::MiniMaxH3DecodeAudio`, offline check [`bench/check_h3_audio_vae.py`](../bench/check_h3_audio_vae.py))
- **Lip-sync-preserving routers (`2026-12-01`):** Forward `10 / 2,800` `Q_aud -> K_vid` firewall in [`steering/query_router.py`](../steering/query_router.py) (`MiniMaxH3QueryRouter(..., aud_to_vid_gain=0.0, aud_to_vid_mode="preserve_lip_sync")`, [`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](../bench/results/2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md)) and causal reverse `9 / 2,800` `Q_vid -> K_aud` articulation circuit `ARTIC_9` on `MiniMaxH3FreezeAudio` (sharing only `B23 H50`, [`2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md`](../bench/results/2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md), [`self_attention.md`](self_attention.md))
- **Retired & archived (`2026-11-30`..`2026-12-01`):** Legacy stem-sep/pitch-lock/relay scripts live in gitignored `archive/bench/cover_legacy_20261130/`; `MiniMaxH3FrozenVideoCache` (`archive/frozen_video_cache.py`), `MiniMaxH3EchoEdit` (`archive/echo_edit.py`), and `MiniMaxH3AudioRefineMask`'s cover-only tail-chaining inputs (`previous_audio`, `context_audio_steps`) were removed completely on `2026-12-01` (node registry reduced `73 -> 71`).

---

## 1. Thesis: Grounded Reinterpretation vs. `1:1` Signal Cloning

Every `1:1` frame-matching technique tested on MiniMax H3 hit a hard quality wall when source and target live in different acoustic or physical worlds (for example, dense electronic pop reinterpreted as a live acoustic unplugged stage performance, or a 2D cutout sprite reinterpreted as a 3D walking subject):

- **Partial-denoise `SDEdit` (`t >= 0`):** High denoise (`denoise >= 0.36`, `sigma_a >= 0.63` under `shift_a = 3.0`) loses melody/key; low denoise (`denoise = 0.29`, `sigma_a = 0.55`) traps source micro-envelopes and formants in the latent, producing compressed, watery phase-vocoder vocals.
- **Velocity-difference OT transport (`EchoEdit`, retired `2026-12-01`):** H3 is CFG-distilled (`cfg = 1.0`), and frame-wise `1:1` OT coupling fights cross-timbre vibrato, breath timing, and instrument envelopes.
- **`FrozenVideoCache` + autoregressive latent tail chaining (retired `2026-12-01`):** `MiniMaxH3FrozenVideoCache(fp8)` altered single-window synthesis (`r = 0.2856` correlation vs. uncached stock Base-28), and feeding cached latents back across chained windows snowballed into a `+7.9 dB` `1–3 kHz` tin-can spike.
- **Waveform pitch-shifting & external `int16`/RMS normalization:** Truncates upper air, degrades stereo correlation, or double-quantizes inputs before H3's Audio VAE sees them.
- **Differentiable BigVGAN decoder backprop (`FlowDPS` / `FlowChef`):** Backpropagating spectral losses through `BigVGAN-v2`'s periodic `SnakeBeta` blocks pushes latents off H3's `VA-VAE` manifold (`hf_cliff = 2.5 kHz`).

Cross-Modal Reinterpretation avoids all five traps by keeping **`100%` of sampling on H3's native `1x` rectified-flow ODE (`denoise = 1.0`, `0.0 st` raw audio)** and combining **Midpoint Scaffold Release (`b = 0.500`)** with the **2-Pass Kinematic AV Relay (`Frozen Source Audio -> Video`, `Frozen Video -> Cover Audio` + lossless `-c:v copy` mux)**.

---

## 2. Mechanism 1: Midpoint Scaffold Release (`b = 0.500`)

Under `MiniMaxH3Scheduler` (`shift_v = 12.0`, `shift_a = 3.0`, [`workflows/h3_config.py`](../workflows/h3_config.py)), unshifted flow-matching progress `b in [1.0, 0.0]` maps to shifted noise levels `sigma(b, s) = (s * b) / (1 + (s - 1) * b)`. Two independently discovered release rules — one visual (`2026-11-12` on 6-step Pika) and one audio (`2026-11-28..12-01` on 28-step Base) — drop the structural scaffold on the **exact same unshifted flow knot (`b = 0.5000`, `sigma_v = 12/13 = 0.9231`, `sigma_a = 3/4 = 0.7500`)**:

| Proven Domain | Schedule & Node | Structural Scaffold (Dropped) | Target Manifold Anchor (Kept to `1.0`) | Exact First Dropped Step | What Changes When Released at `b = 0.500` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Visual trajectory (`2026-11-12`)** | 6-step Pika (`workflows/h3_config.py::PIKA_MANUAL_SIGMAS`), `MiniMaxH3ReleaseReferences` (`video_end_percent = 0.33`) | `<Video 1>` 2D sprite cutout path (`MiniMaxH3AppendSpriteTrajectory`) | `<Picture 1>` subject identity (`end_percent = 1.0`) | **Step `2 / 6`** (`frac = 0.333 >= 0.33`, **`b = 0.5000`**, `sigma_v = 0.9231`, `sigma_a = 0.7500`) | Replaces rigid sliding 2D cutout (`video_end_percent = 1.0`) with articulated 3D backward leg strides, shadows, and natural street foley while keeping the exact reverse path and jump apex (`f51`). |
| **Audio contour & cadence (`2026-11-28..12-01`)** | 28-step Base `simple`, [`audio_ref_router.py`](../audio_ref_router.py) (`melody_source="ref_audio_2"`, `split_block = 38`, `melody_end_percent = 0.40`, all gains `1.0`, `melody_clean_level = 1.0`) | Raw `<Audio 2>` source song (`t < 0` native dual-`<Audio>` slot) | `<Audio 1>` target timbre + `<Picture 1..N>` + `<d>` lyrics (`1.0`) | **Step `12 / 28`** (`b ~ 0.52..0.50`) | Anchors melodic intervals, harmonic turns, and syllable phrasing early, then physically drops `<Audio 2>` so steps `0.40 -> 1.0` synthesize studio/live acoustics `100%` on `<Audio 1>`'s manifold — even when `<Audio 2>` is a brickwalled pop master. |

Direct Tweedie `x0_a` decodes via [`step_x0_observer.py`](../step_x0_observer.py) on Pure Base-28 ([`bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md`](../bench/results/2026-11-28_kinematic_av_and_ref_audio_2_cover.md)) confirm why `b ~ 0.500` works: by **step `10` (`sigma_a = 0.844`)** H3 has locked global melody and chord progression; by **step `14` (`sigma_a = 0.750`)** `<Audio 2>` has already handed off contour cleanly; and by **step `21` (`sigma_a = 0.500`)** the track is already `~95%` clean target acoustics.

---

## 3. Mechanism 2: Zero-Preprocessing 2-Pass Pipeline (`bench/h3_cover.py`) & `2026-12-01` Proofs

Because all `50` DiT blocks in MiniMax H3 share full audio-video self-attention, **frozen video steers audio just as strongly as frozen audio steers video** ([`AGENTS.md`](../AGENTS.md) top rule). [`bench/h3_cover.py`](../bench/h3_cover.py) uses that coupling in **2 Pure Base-28 passes** with **zero external audio DSP**:

```mermaid
flowchart LR
    classDef src fill:#1e3a5f,stroke:#60a5fa,color:#f8fafc
    classDef node fill:#14432a,stroke:#34d399,color:#f8fafc
    classDef lat fill:#3b1f5e,stroke:#c084fc,color:#f3e8ff
    classDef out fill:#1e3a5f,stroke:#38bdf8,stroke-width:2px,color:#f8fafc

    P0["Raw Picture 1..N (LoadImage)"]:::src
    R1["Raw Audio 1 (0.250s grid, -24..-14 dBFS, Crest >=13 dB, 3-8k >=-19 dB)"]:::src
    S0["Raw Source Audio 2 (.mp3/.wav/.flac/.webm, +0.05s trim margin)"]:::src

    P1["Pass 1 (Base-28): MiniMaxH3FreezeAudio(audio_mask=0.0) + plain <d> lyrics"]:::node
    L1["pass1_video.latent + pass1_kinematic.mp4 (24.0 fps exact)"]:::lat
    P2["Pass 2 (Base-28): AudioRefineMask(v=0, a=1) + AudioRefRouter(gains=1.0, end=0.40, clean=1.0)"]:::node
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

### Verified End-to-End Proofs (`2026-12-01`, Pure Base-28, `1024x768`, `243f = 10.125 s`, `seed = 420242`)

Measured in [`bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md`](../bench/results/2026-12-01_audio_rules_preflight_and_kurt_cover_proofs.md) and `data/h3_cover_proofs_20261201/summary.json` using zero external DSP, zero stem separation, and zero Pika LoRA:

| Run (`$H3_OUTPUT_DIR/Video/cover_proofs_20261201/`) | `<Audio 1>` (`4.750 s`) | Raw `<Audio 2>` Input Metrics | Pass-2 `.flac` Output Metrics (`32 kHz / 2ch`) | Vocal-Band Lag vs. Source | Ear & Visual Verdict (`read_file`) |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`kurt_pinky_raw_243f`** | `unplugged_compressed.mp4` (`-19.7 dBFS`, `17.3 dB` crest, `-15.2 dB` `3-8k`) | `pinky.webm` (`24.000+10.125s`, `-8.2 dBFS` RMS, `8.0 dB` crest, `-20.7 dB` `3-8k`, `0` clips -> `WARN`) | **`-19.8 dBFS`**, Peak `-2.9 dBFS`, **Crest `16.9 dB`**, Flat `0.701`, **`3-8k -15.0 dB`**, LR `+0.69/+0.29`, **`0` clips** (`PASS`) | **`0 ms` (`0.0f`)**, `r = +0.486` | Open acoustic guitar + grunge Kurt vocal singing *Pinky* chorus; **zero tin-can compression**. Mouth lip sync off (Pass-1 lacked `<d>`). |
| **`kurt_espresso_raw_243f`** | `unplugged_compressed.mp4` (`-19.7 dBFS`, `17.3 dB` crest, `-15.2 dB` `3-8k`) | `espresso.webm` (`22.750+10.125s`, `-7.6 dBFS` RMS, **`+1.41 dBFS` peak**, `9.0 dB` crest, **`3467` clips** -> `WARN`) | **`-20.1 dBFS`**, Peak `-0.9 dBFS`, **Crest `19.1 dB`**, Flat `0.639`, **`3-8k -13.1 dB`**, LR `+0.69/+0.33`, **`0` clips** (`PASS`) | **`0 ms` (`0.0f`)**, `r = +0.432` | Open acoustic guitar + Kurt vocal clearly singing *"that's that me espresso"* on `1024x768 @ 24.0 fps`; **zero tin-can artifacts**. Mouth lip sync off (Pass-1 lacked `<d>`). |

**Why the recipe works without external DSP (`sglang` parity verified `2026-12-01`):**
1. **Native float32 path:** `LoadAudio` (`float32`) -> `TrimAudioDuration` -> [`reference_conditioning.py`](../reference_conditioning.py) (`+0.05 s` Hann-windowed sinc margin via `comfy.audio.resample`, bit-identical to `coderef/sglang/.../reference_encoding.py` across `323,994 / 324,000` samples) -> `MiniMaxH3EncodeReferences` -> [`h3_audio_vae.py`](../h3_audio_vae.py) (`MiniMaxH3DecodeAudio`, avoiding core `VAEDecodeAudio`'s `std * 5.0` `-6 dB` crush).
2. **Dual-clock & 5-clock exact alignment:** Video length stays on **`39 + 51m`** (`243f = 10.125 s = 72` video latents / `405` audio tokens @ `40 Hz`), while `<Audio 1>` / `<Audio 2>` starts and `<Audio 1>` duration sit on **`0.250 s`** boundaries (exact integer samples across `24 fps`, `40 Hz`, `32 kHz`, `44.1 kHz`, `48 kHz`), keeping `dur(<Audio 1>) + dur(<Audio 2>) <= 15.0 s`.

---

## 4. What Worked, What Failed (and Why), & Critical Rules (`2026-12-01`)

### 4.1 What Failed & Why (Verified Causes of Tin-Can Audio)
- **Bad `<Audio 1>` timbre inputs (primary tin-can cause):** Because `MiniMaxH3AudioRefRouter` drops `<Audio 2>` at `0.40` (`b ~ 0.50`), **`<Audio 1>` owns output spectral health** during steps `0.40 -> 1.0`. Feeding dark AI-MP3s (`-21.4 dB` `3-8 kHz` air), 2nd-gen H3 re-feeds, or `0 dBFS` flat-topped brickwalled `<Audio 1>` causes DiT sampling to boost `1-3 kHz` (`+2.3..+3.3 dB`), producing boxy/tin-can audio — whereas feeding clean `unplugged_compressed.mp4` (`-19.7 dBFS` RMS, `17.3 dB` crest, `-15.2 dB` `3-8 kHz`) turned even brickwalled raw `pinky.webm` and clipping `espresso.webm` into open `17-19 dB`-crest acoustic covers with **zero stem separation**.
- **AdaLN timestep mismatch (`melody_clean_level < 1.0`) & non-`1.0` router logit boosts:** Mixing `(1 - clean) * N(0, 1)` into `<Audio 2>` while `seg_t["ref_audio"]` stays `1.0` induces boxy AdaLN filtering, and asymmetric early/late logit scaling (`1.6/0.0/0.5/1.0`, `2.5x`) shrinks `8-16 kHz` stereo coherence (`LRh +0.35 -> +0.22..+0.24`). Keep **`melody_clean_level = 1.0` and all router gains `1.0`** (`end_percent = melody_end_percent = 0.40`).
- **`MiniMaxH3QueryRouter(section_split="sections_by_modality")` on Pass 2:** `h3_spans.py::LOOK_SECTIONS` includes `summary` and `subject_definitions`, so hiding `scene_only` rows from `Q_aud` stripped `<Audio 1>`/`<Audio 2>` definitions out of audio text conditioning.
- **`MiniMaxH3FrozenVideoCache`, `EchoEdit`, & `context_audio_steps = 65`:** Removed cleanly on `2026-12-01`; matched-seed correlation (`r = 0.2856`) and multi-window resonance (`+7.9 dB` `1-3 kHz`) made cached tail-chaining net harmful.
- **Reference-reality prompt & shot contradictions (`AGENTS.md` rule):** Inspecting actual Kurt Unplugged inputs (`$H3_INPUT_DIR/cover_jobs/ctrl_kurt_v2/ref_pic_01.png`, `ref_pic_02.png`, and `$H3_INPUT_DIR/unplugged_compressed.mp4 @ 75.50s + 4.75s`) caught earlier prompt templates hallucinating `"warm candlelit acoustic stage"` and cutting mid-clip `[Shot 2]`, contradicting `<Picture 1..2>`'s indigo-violet stage lighting, pink-draped canopy, white lilies, **left-handed** acoustic-electric guitar, silent bandmate behind `<Subject 1>`, dark seated audience, and acoustic guitar + warm bass + brushed percussion in `<Audio 1>`. Background figures must carry **no `(Sx)`** so vocal attribution stays on `<Subject 1> (S1)`, and single-shot medium framing keeps mouth + guitar visible across all `10.125 s`.

### 4.2 Why Lip Sync Missed in `2026-12-01` 2-Pass Proofs (and Why 2 Passes Beat 3 Passes)
- Vocal-band envelope cross-correlation proves Pass-2 audio had **`0 ms` (`0.0` frame) lag** against both `pinky.webm` and `espresso.webm`. **Pass-1's mouth was what missed**, because `bench/h3_cover.py::build_cover_prompt` (`pass_kind="pass1"`) stripped `(S1)` and `<d>[English] ...</d>` out of Pass 1 ([`kurt_espresso_raw_243f/prompts.json`](../bench/h3_cover.py#L200-L205)).
- Because **Qwen3-VL-32B is 100% audio-deaf**, Pass 1 received zero words/phonemes and had to guess mouth shapes solely from a compressed pop mix buried in synths/drums. By contrast, `2026-11-28` `kurt_covers_pinky_243f` *did* include `<d>` in Pass 1 and achieved tight lip sync in Pass 1 (`pass1_kinematic.mp4`) before Pass 2/3 ever ran.
- **Keep 2 passes (`Frozen Audio -> Video`, `Frozen Video -> Cover Audio`):** Putting `<d>` into **both Pass 1 and Pass 2** fixes the Pass-1 mouth clock and lets frozen Pass-1 lips reinforce Pass-2 audio (`~33%` faster than 3 passes). *(Known 2-pass trade-off: Pass 1 still animates hands/guitar against the raw pop drums, whereas an optional Pass 3 over the finished `.flac` can refine acoustic strumming if needed.)*

### 4.3 Lyrics Tags (`<d>`), `"singing"` Placement, Side-SDPA Composition Law, & Joint AV Routers
- **No `<|lyrics_start|>` tags needed & `"sings"` / `"singing"` rules:** Neither `vendor_guides/base_en.md` nor `vendor_guides/ref_en.md` documents `<|lyrics_start|>` / `<|lyrics_end|>` ([`prompting/06_singing_text_markers_and_audio.md`](prompting/06_singing_text_markers_and_audio.md#L12-L39)); plain **`<d>[Language] ...</d>`** with `(S1)` is the entire upstream contract. Writing `"sings"` / `"singing"` in `detailed_description` (`ref2va`) or `integrated_multimodal_description` (`t2va` / `fl2va` / `i2va`) is explicitly valid both **with `<d>`** (`<Subject 1> (S1) sings ...: <d>[English] ...</d>`) and **without `<d>`** (`<Subject 1> (S1) sings earnestly with the vocal line, his lips following every phrase and resting still between phrases...`, verified in [`prompt_bank/t2va_song_flicker_lists.txt`](../prompt_bank/t2va_song_flicker_lists.txt), [`bench/preflight_graph.py`](../bench/preflight_graph.py#L338-L395), and [`h3_prompt_contract.py`](../h3_prompt_contract.py#L381-L393)), and must **never** go inside `<d>...</d>`, `overall_soundscape:`, or `non_diegetic_music:` (`N/A` for diegetic singing/guitar). For automated zero-manual-lyrics covers (and [`bench/measure_dialogue_transcription.py`](../bench/measure_dialogue_transcription.py)), **do NOT use Whisper** (`whisper-base` returned `''` on polyphonic `espresso.webm` due to `[no_speech]` suppression); the target local model for singing mixes is **`Qwen/Qwen3-ASR-1.7B`** (not wired yet).
- **`Q_aud` Side-SDPA Composition Law ([`audio_ref_router.py`](../audio_ref_router.py#L403-L409), [`steering/hooks.py`](../steering/hooks.py#L1505-L1516), [`attention.py`](../attention.py#L1286-L1289)):** Both `MiniMaxH3AudioRefRouter` (whenever any of its `4` gains `!= 1.0`) and `MiniMaxH3QueryRouter(aud_to_vid_gain < 1.0)` splice an independent `Q_aud` side-SDPA into `out_main` via in-place `copy_` (and `attention.py` runs `h3_steer_attn_seam_post` followed by `aud_router_rt.splice_post_attention`). Never stack non-`1.0` `AudioRefRouter` gains (`melody_gain_late = 0.0`) with `QueryRouter` on Pass 2 or one router's `Q_aud` output silently overwrites the other. When `MiniMaxH3AudioRefRouter` runs in **release-only mode (`all 4 gains == 1.0`)**, `compute_pre_attention` returns `False` (`blocks_identity_skipped`) and composes **100% conflict-free** with `MiniMaxH3QueryRouter(aud_to_vid_gain=0.0, aud_to_vid_mode="preserve_lip_sync")`.
- **What attention routers can vs. cannot replace ([`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](../bench/results/2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md), [`2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md`](../bench/results/2026-12-01_causal_v2a_artic9_and_clause_volume_knob.md)):**
  - *Pass 1 (`Q_vid -> K_aud` mouth timing & reverse articulation):* [`MiniMaxH3AudioAttentionGain`](../audio_freeze.py#L762-L878) (`blocks="0-29"`) / `GuideLatent` strengthens whole-band early `Q_vid -> K_aud` coupling ([`core/h3_audio_freeze.md`](core/h3_audio_freeze.md#L226-L228)), while causal Sweep 1D (`2026-12-01`) proved **only `9 / 2,800` heads (`ARTIC_9`: `B22 H22`, `B23 H50`, `B31 H12/48`, `B32 H16/51`, `B34 H53`, `B40 H21`, `B41 H44`)** drive phoneme lip-sync and drumstick strikes on `MiniMaxH3FreezeAudio` — sealing the `43` global broadcasters (`99.68%` of heads) while boosting `ARTIC_9` `+log(3)` sharpened solo-speech sync without `<d>` (`best_corr = +0.400`, vs. muting `ARTIC_9` for voiceover anti-lip-flap; polyphonic full-mix testing on covers remains open).
  - *Pass 2 (`Q_aud -> K_vid` visual firewall):* [`MiniMaxH3QueryRouter(..., aud_to_vid_gain=0.0, aud_to_vid_mode="preserve_lip_sync")`](../steering/query_router.py) seals `99.64%` of visual ambience bleed while leaving the `10 / 2,800` forward mouth-sync/foley heads (`B28 H27`, `B36 H54`, etc.; sharing **only `B23 H50`** with `ARTIC_9`) open, requiring `AudioRefRouter` gains at `1.0`.
  - *Matched-seed `espresso.webm` showdown + unconfounded Pass-2 acid test (`2026-12-01`, `243f`, `1024x768`, `seed = 420242`, [`2026-12-01_cover_transformation_trace_and_gap_map.md`](research/2026-12-01_cover_transformation_trace_and_gap_map.md)):*
    - **`arm1_d_sync_243f` (Canonical winner, with `t=0` pre-roll catch):** Plain `(S1)` + `<d>[English] ...</d>` in **both** Pass 1 and Pass 2 + `--pass1-query-router` + `AudioRefRouter(gains=1.0, end=0.40)` + `preserve_lip_sync` -> `-20.15 dBFS`, `17.87 dB` crest, `-12.87 dB` `3-8k`, `0` clips; open acoustic performance in Kurt's unplugged voice with tight lip sync from `00:01` through the `00:09` lip closure. Because Pass-1 `f0` opens in `<Picture 2>`'s closed-lip pose (`~0..1 s`) while `espresso.webm` starts singing at `t = 0.00 s`, `preserve_lip_sync` obeys `00:00–00:01` closed lips (`~1 s` guitar, swallowing `"Now he"`) before entering tightly on `"...s thinkin' 'bout me..."` — start `source_start_s` `0.50–1.00 s` earlier (or lead with an on-mic `<Picture 1>`).
    - **`arm2a_nolyrics_040_243f` & `arm2b_nolyrics_split36_080_243f` (Confounded `--no-lyrics` runs):** Cloned `75.50+4.75 s` `<Audio 1>` at `r = +0.8749` (`0.40`) and `+0.9462` (`split_block=36, melody_end=0.80`), falsifying `sigma_a = 0.8004` early release, but were confounded by closed-mouth Pass-1 video, `<Audio 1>`'s *"I wish I was like you"* sentence, unbound `<Audio 2>`, and (`arm2b`) `B36–49` `-1e4` masking.
    - **`arm3_unconfounded_nolyrics_243f` (Decisive unconfounded Pass-2 acid test):** Reused `arm1`'s articulated Pass-1 latent + `71.750+4.250 s` `<Audio 1>` (held vowel tail + pure guitar riff, `PASS`) + `<Audio 2>` bound to `<Subject 1> (S1)` + all `50` blocks open (`end=0.40` + `preserve_lip_sync`). Removing all 3 confounds cleanly separated **both** true blockers without `<d>`: across `0..4.25 s`, H3 **still** `1:1`-copied `<Audio 1>` (`r = +0.8885` `32 kHz` PCM); past `4.25 s`, Kurt followed `arm1`'s mouth visemes and *Espresso*'s melody (`0.0 ms` lag) in **pseudo-English simlish** (*"I don't know, cause I feel it, fallin' down, yeah I'm breakin' slow..."*) because `Qwen3-VL` is audio-deaf and `32`-ch DAC entangles unseen consonants with singer timbre.

---

## 5. Any-to-Any Transformation Preflight & Current Boundaries (`2026-12-01`)

1. **Unified non-blocking preflight ([`bench/preflight_transform.py`](../bench/preflight_transform.py), [`h3_rules.py`](../h3_rules.py), [`core/h3_audio_rules.md`](core/h3_audio_rules.md)):** Every submission through `bench/_lib/comfy_client.py::submit_prompt`, `bench/bench_e2e_h3.py`, `bench/preflight_graph.py`, and `bench/h3_cover.py` automatically prints an `ACTUAL` vs. `H3 EXPECTED` transformation banner (without blocking queuing; exit `0`, opt-out `H3_SKIP_PREFLIGHT=1`) covering:
   - **Video/Image/Latent:** `24.0 fps` enforcement & un-resampled `29.97/60 fps` VHS warnings, causal `[1,4,4,4,4]` `17n + 5` snapping (`5..362f`), dual-clock `39 + 51m` alignment, `32x32` px / `768`-short-edge trained canvas bounds, Qwen/VAE image sizes, and frozen/regenerated `LoadLatent` stream masks.
   - **Audio (`32 kHz` float32 PyAV decode):** `0.250 s` 5-clock grid, `sum(refs) <= 15.0 s`, dual-mono channels, RMS `-24..-14 dBFS`, peak overshoot / clipping, crest `>= 13 dB`, `3-8 kHz` air `>= -19 dB`, `1-4 kHz` flatness `>= 0.24`, and `L/R` coherence.
2. **Inspect references & outputs natively via `read_file`:** Confirm `<Audio 1>` is open/clean and verify output MP4/FLAC files by eye and ear alongside metrics.
3. **Current boundaries:** Single-window Ref2VA covers cap `sum(ref_audio) <= 15.0 s` (`~10.125 s` cover + `4.750 s` `<Audio 1>` at `243f`); `MiniMaxH3AudioRefRouter` routes `Q_aud -> ref_audio_2` only (not `<Video 2>` visual trajectories, which use `MiniMaxH3ReleaseReferences(video_end_percent=0.33)`); plain `<d>` in both passes + `<Audio 2>` bound to `(S1)` + `preserve_lip_sync` (with a `0.50–1.00 s` `source_start_s` pre-roll or on-mic `<Picture 1>`) solves cover singing lyrics and vocal lip sync cleanly (`arm1_d_sync_243f`), while local `Qwen/Qwen3-ASR-1.7B` auto-`<d>` (not Whisper) and polyphonic `ARTIC_9` Pass-1 articulation testing remain queued in [`next_steps.md`](next_steps.md).
