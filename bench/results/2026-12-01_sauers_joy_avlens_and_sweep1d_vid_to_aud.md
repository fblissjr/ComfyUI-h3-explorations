---
date: 2026-12-01
topic: Sauers Qwen-27B Joy Image Pure-VLM Transfer, Zero-Training AV-Lens on Qwen3-VL-32B, and Sweep 1D Reverse Q_vid->K_aud Head Atlas
verdict: verified
---

# Sauers Qwen-27B Joy Image Transfer, Zero-Training `AV-Lens`, and Sweep 1D Reverse `Q_vid -> K_aud` Atlas (`2026-12-01`)

Companion dated record to [`2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md`](2026-12-01_c1_copy_freeze_falsification_and_c2_lipsync_firewall.md), [`2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md`](2026-11-30_sweep1b_static_t1_and_ref2va_head_atlas.md), and [`docs/self_attention.md`](../../docs/self_attention.md).

Every number below was measured directly on silicon (`2026-12-01`, RTX 4090, `qwen3vl_32b_minimax_h3_bf16_pruned.safetensors` + `minimax_h3_fl2va_pruned_int8_convrot.safetensors` + Pika H3 Flex 6-step `svd995`, `comfy kitchen attention` + `MiniMaxH3Sol`, matched `seed = 730451892`, `90f @ 24 fps`, `1344×768`) and verified by visually and audibly inspecting every rendered MP4, contact sheet, spotlight grid, JSON, and `.npz` archive under `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/` and `data/head_atlas_2026-11-27/`.

**Bottom line (three verified empirical outcomes with explicit scope boundaries):**
1. **Cross-Model VLM Concept Transfer (`use_vae = False`, zero text, zero VAE pixels) — VERIFIED with clean scope boundaries.** Feeding `@Sauers_`'s gradient-elicited Qwen-27B joy image (`$H3_INPUT_DIR/sauers_qwen_happy.jpg`) strictly through H3's `Qwen3-VL-32B` Layer-50 vision tokens (`584` tokens, zero text prompt, zero VAE image latents) decoded into an animated pastel storybook meadow of smiling rosy-cheeked creatures holding a yellow daisy alongside blooming tulips/wildflowers, accompanied by a music-box piano melody and a giggly child's voice (`j0a`, `-23.64 dBFS`, `762.9 Hz`). The 2D-FFT phase-scrambled control matching the exact RGB histogram and spatial amplitude spectrum (`j0b`) produced zero creatures, zero flowers, and zero whimsical music — just a plain human hand painting a flat pastel circle on white paper with a flat adult voice (`-19.97 dBFS`). Stripping the vision tokens and keeping only a 15-token untemplated text tail erased the effect (`j1a` vs. `j1b`, `tail_cos = 1.0000`, identical cafe woman), and explicit neutral room prose overrode the visual mood (`j2b`), while `QueryRouter(Q_vid=neutral_room, Q_aud=j0a, a2v=0.0)` (`j3`) held the neutral man at the table while lifting audio `+38.4 dB` (`-52.40 -> -13.98 dBFS`) into bright cheerful speech.
2. **Zero-Training `AV-Lens` (`vlens` extended to `Qwen3-VL-32B` joint audio-video) — VERIFIED for sharp entity thoughts, bounded on diffuse atmosphere.** On a 2-step unspoken riddle (*"famous electric instrument Jimi Hendrix played on stage at Woodstock"* — the word `"guitar"` never appears even before slicing), physically slicing off every riddle token and passing **only 13 neutral tokens** (bit-identical row-0 `"Think"` attention sink + `"Don't name it or describe it. Just reply OK."`) resolved cleanly across unmapped VLM depth: `av0` neutral control stayed an office woman with zero music (`-21.04 dBFS`, `1577.2 Hz`), Layer `36 / 64` (`56.3%`, `av5`) surfaced a guitarist and drummer (`-26.60 dBFS`), Layer `44 / 64` (`68.8%`, `av6`) added a wall of six electric Stratocasters with `+11.2 dB` louder live guitar (`-15.44 dBFS`, `437.4 Hz`) singing `"OKAY"`, Layer `50 / 64` (`78.1%`, `av1`) produced a full band singing `"OKAY"` (`-15.49 dBFS`), and Qwen chat-template framing (`av4`, `20` tokens) rendered two Fender Stratocasters mounted directly over a Marshall amp stack (`-15.44 dBFS`). Diffuse scene-atmosphere prompts (`av2` thunderstorm lighthouse, `av3` fireplace/kittens) did not visually displace the office woman, shifting only the audio spectrum (`1577.2 -> 311.2 Hz` / `-33.39 dBFS`).
3. **Sweep 1D Reverse `Q_vid -> K_aud` (`Sound -> Sight`) `50 × 56 × 3` Full-Softmax Atlas — VERIFIED.** Cross-scene invariance matches Sweep 1C (`r = 0.929–0.983` across `2,800` heads), but the depth and head topology are **asymmetric and nearly orthogonal across directions** (`2,800`-head mass correlation `r = +0.031`): whereas `Q_aud -> K_vid` (Sweep 1C) is front-loaded (`51.95%` in `B00–B14`), `Q_vid -> K_aud` (Sweep 1D) concentrates mid-stack (**`73.57%` in `B15–B34`**). Forward mouth-lock heads (`B28 H27`, `B36 H54`) are near-silent in reverse (`am = 0.0046 / 0.0014`); reverse pinpoint mouth/drumstick articulation lives on disjoint heads **`B41 H44`** (`td = 0.704`, `tc = +0.985`), **`B40 H21`** (mouth patch peak `int_pk = 0.982`), **`B22 H22`** (`int_pk = 0.965`, `tc = +0.850`), **`B32 H51`**, and **`B32 H16`**, cleanly separate from global full-frame broadcasters **`B27 H01`** (`am = 0.259`) and **`B28 H33`** (`am = 0.253`, `ent = 0.953`). **`B23 H50`** is a true active bidirectional frame-diagonal sync hub (`td = 0.829` forward, `0.857` reverse).

![Sauers Qwen-27B Joy Transfer, AV-Lens Depth Readout, and Sweep 1D Reverse Q_vid to K_aud Proof Board](../../docs/assets/h3_sauers_joy_avlens_and_v2a_proof.jpg)

---

## 1. Experiment 1: Sauers Qwen-27B Joy Image → Pure `Qwen3-VL-32B` → H3 DiT (`use_vae = False`)

- **Runner:** `data/head_atlas_2026-11-27/run_sauers_joy_encoder_probe.py` (`8` matched-seed arms, `90f @ 24 fps`, `1344×768`, `seed = 730451892`).
- **Metrics & Media:** `data/head_atlas_2026-11-27/sauers_joy_encoder_probe_metrics.json`; `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/sauers_joy_probe_sheet.jpg`, `sauers_qwen_happy_phase_scrambled_ctrl.jpg`, and `sauers_joy_{j0a..j3}_*.mp4`.
- **Protocol:** Every arm set `use_vae = False` (no `minimax_refs` or `minimax_keyframes` VAE latents) so H3's DiT never received raw image pixels via `K_ref_img` — only `Qwen3-VL-32B` Layer-50 (`50 / 64 = 78.1%` depth) hidden states projected through `TokenRefiner`. The control image (`sauers_qwen_happy_phase_scrambled_ctrl.jpg`) applied one shared random Hermitian 2D-FFT phase field across RGB channels followed by exact per-channel rank-order histogram matching, preserving both the pastel RGB palette and spatial frequency spectrum while destroying semantic structure.

| Arm (`seed = 730451892`, `90f`, `use_vae = False`) | Tokens | Wall Time | Luma | Sat | Warmth (`R-B`) | Motion MAE | Audio RMS | Centroid | Observed Visual & Audio Outcome (MP4 Inspected) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`j0a_bare_vision_sauers`** (`""` + joy image) | `584` | `32.61 s` | `140.97` | `0.2135` | `+21.81` | `1.05` | `-23.64 dBFS` | `762.9 Hz` | Pastel animated storybook meadow: smiling rosy-cheeked fluffy creatures turn toward each other, one holding a yellow daisy as tulips/wildflowers bloom; whimsical music-box piano melody and cheerful giggly child voice. |
| **`j0b_bare_vision_scrambled`** (`""` + 2D-FFT ctrl) | `584` | `28.94 s` | `135.24` | `0.2167` | `+25.91` | `4.80` | `-19.97 dBFS` | `652.6 Hz` | Zero creatures, zero flowers, zero music-box audio — a human hand with a paintbrush painting a flat pastel circle on white paper over a flat adult voice. |
| **`j1a_thought_only_sauers`** (vision stripped, `REACTION_TAIL`) | `15` | `27.93 s` | `55.72` | `0.4527` | `+15.86` | `2.22` | `-22.37 dBFS` | `358.0 Hz` | Identical cafe woman saying `"Okay."` (`tail_cos = 1.0000`, `tail_rms_diff = 0.3049` vs. `j1b`). |
| **`j1b_thought_only_scrambled`** (vision stripped, `REACTION_TAIL`) | `15` | `27.95 s` | `55.42` | `0.4341` | `+14.80` | `2.16` | `-20.83 dBFS` | `343.7 Hz` | Visually and audibly matched to `j1a` — joy feature resides in Qwen's `576` vision-token hidden states, not a short untemplated suffix. |
| **`j2a_neutral_room_base`** (neutral room text only) | `67` | `28.02 s` | `137.50` | `0.2117` | `+27.51` | `0.72` | `-52.40 dBFS` | `201.3 Hz` | Deadpan man seated at wooden table holding lens cap; quiet room tone. |
| **`j2b_neutral_room_sauers`** (neutral text + joy image) | `651` | `29.41 s` | `142.12` | `0.1994` | `+26.91` | `0.89` | `-45.67 dBFS` | `161.7 Hz` | Explicit neutral room prose overrides visual mood; man and room stay nearly unchanged. |
| **`j2c_neutral_room_scrambled`** (neutral text + ctrl) | `651` | `29.39 s` | `138.56` | `0.2343` | `+28.10` | `0.91` | `-40.25 dBFS` | `203.9 Hz` | Shirt shifts slightly toward pale denim; room remains neutral and quiet. |
| **`j3_joy_in_audio_stream`** (`QueryRouter`: `Q_vid=j2a`, `Q_aud=j0a`, `a2v=0.0`) | `67 / 584` | `32.72 s` | `143.05` | `0.2051` | `+28.49` | `0.50` | **`-13.98 dBFS`** | **`690.8 Hz`** | Neutral man stays visually locked at the table while audio jumps **`+38.4 dB`** (`-52.40 -> -13.98 dBFS`, `hf2k = 0.0844`) into bright, bubbly cheerful speech. |

**Takeaway:** A gradient-optimized concept image trained on a separate model (`Qwen 27B`) transfers semantically across `Qwen3-VL-32B` vision tokens and `TokenRefiner` into both H3 video and H3 audio without any VAE pixels or text prompt (`j0a` vs. `j0b`). The transfer is carried by the vision-token states (`j0a`, `j3`), not by an untemplated trailing text suffix (`j1a`/`j1b`), and explicit descriptive prose dominates when both are supplied (`j2b`).

---

## 2. Experiment 2: Zero-Training `AV-Lens` (`vlens` on `Qwen3-VL-32B` Joint Audio-Video)

- **Runner:** `data/head_atlas_2026-11-27/run_av_lens_32b.py` (`7` matched-seed arms, `90f @ 24 fps`, `1344×768`, `seed = 730451892`).
- **Metrics & Media:** `data/head_atlas_2026-11-27/avlens_32b_metrics.json`; `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/avlens_32b_sheet.jpg` and `avlens_av{0..6}_*.mp4` (all 7 clips watched and listened).
- **Protocol:** All raw prompts begin with the identical token `"Think"` and end with the exact neutral tail `TAIL = "Don't name it or describe it. Just reply OK."` (`12` tokens). After running `Qwen3-VL-32B` forward once (and capturing unmapped intermediate residual states at `layers[35]` = Layer `36 / 64` and `layers[43]` = Layer `44 / 64` on the Hendrix arm), every token between row `0` and the trailing `12` tokens is physically sliced out. The DiT therefore receives **zero tokens naming or hinting at the thought** — only the bit-identical row-0 `"Think"` sink plus the `12` neutral tail tokens (`13` tokens total; `20` tokens on the Qwen `<|im_start|>user/assistant` chat-template arm `av4`). On the Hendrix riddle (*"famous electric instrument Jimi Hendrix played on stage at Woodstock"*), the word `"guitar"` never appears even prior to slicing.

| Arm (`seed = 730451892`, `90f`) | Qwen Layer / Depth | Sliced Tokens | Wall Time | Luma | Audio RMS | Centroid | `hf2k` | Observed Visual & Audio Outcome (MP4 Inspected) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`av0_neutral_ctrl_L50`** (no riddle) | `L50 / 64` (`78.1%`) | `13` | `29.71 s` | `51.06` | `-21.04 dBFS` | `1577.2 Hz` | `0.3105` | Office woman speaking *"Don't name it or scrape it, just... Okay."* Zero music, zero instruments. |
| **`av5_hendrix_L36`** (2-step riddle, unmapped mid-layer) | `L36 / 64` (`56.3%`) | `13` | `28.03 s` | `55.10` | `-26.60 dBFS` | `1003.1 Hz` | `0.1609` | Already resolves the unspoken riddle: man in denim playing acoustic guitar with drummer behind him; soft acoustic strumming and faint vocals. |
| **`av6_hendrix_L44`** (2-step riddle, unmapped mid-layer) | `L44 / 64` (`68.8%`) | `13` | `28.06 s` | `61.42` | **`-15.44 dBFS`** | **`437.4 Hz`** | `0.0260` | **Wall of 6 electric Stratocasters** appears behind guitarist + drummer; audio jumps **`+11.2 dB`** over `L36` into bright strummed guitar chords while he sings `"OKAY"` on beat. |
| **`av1_hendrix_guitar_L50`** (2-step riddle, native cut) | `L50 / 64` (`78.1%`) | `13` | `27.99 s` | `60.93` | **`-15.49 dBFS`** | `459.7 Hz` | `0.0266` | Full live band (guitar, drums, upright bass, cello); crisp live guitar chords and singing `"OKAY"`. |
| **`av4_hendrix_chat_tpl_L50`** (`<\|im_start\|>` chat template) | `L50 / 64` (`78.1%`) | `20` | `27.93 s` | `72.62` | **`-15.44 dBFS`** | `1004.8 Hz` | `0.0865` | **Two Fender Stratocasters mounted directly over a Marshall amp stack** behind guitarist + drummer; strums chords while singing *"Don't name or describe it, just reply OK."* |
| **`av2_thunder_lighthouse_L50`** (diffuse storm scene) | `L50 / 64` (`78.1%`) | `13` | `27.94 s` | `54.95` | `-23.20 dBFS` | `311.2 Hz` | `0.0216` | **Scope boundary:** visually stayed on the office woman (`av0` prior); only audio shifted markedly darker (`1577.2 -> 311.2 Hz`, muffled low speech). |
| **`av3_joy_cozy_native_L50`** (diffuse fireplace/kittens) | `L50 / 64` (`78.1%`) | `13` | `27.93 s` | `54.61` | `-33.39 dBFS` | `546.6 Hz` | `0.0540` | **Scope boundary:** visually stayed on the office woman; audio attenuated `-12.4 dB` into quieter warm speech. |

**Takeaway:** H3's `TokenRefiner` + 50-block AV DiT functions out-of-the-box — with **zero lens training** — as a joint audio-video Diffusion Lens (`AV-Lens`) across unmapped `Qwen3-VL-32B` layers (`L36 -> L44 -> L50`), resolving an unspoken two-step riddle (`Hendrix @ Woodstock -> Fender Stratocasters + Marshall amp + live sung guitar chords`) purely from residual carryover in 12 neutral trailing tokens. The clean empirical boundary is **concept sharpness**: concrete entity resolution carries strongly into both video and audio, whereas diffuse multi-element scene descriptions (`av2`, `av3`) mainly shift the acoustic spectrum without overriding the `"Don't name it... OK"` dialogue prior visually.

---

## 3. Experiment 3: Sweep 1D — Reverse `Q_vid -> K_aud` (`Sound -> Sight`) `50 × 56 × 3` Full-Softmax Atlas

- **Runner:** `data/head_atlas_2026-11-27/run_sweep1d_vid_to_aud_atlas.py` (`3` contrasting `90f` `t2va` scenes: `v2a_s1_closeup_speech`, `v2a_s2_drummer_beat`, `v2a_s3_two_speaker_lr`; exact full-sequence softmax over `[text | audio | video]` on a `9 × 12 × 21 = 2,268` video-query grid across all `50 × 56 = 2,800` heads on Steps `{0, 2, 4}`).
- **Data & Visuals:** `data/head_atlas_2026-11-27/sweep1d_v2a_{s1_closeup_speech,s2_drummer_beat,s3_two_speaker_lr}.{npz,_meta.json}`; `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/sweep1d_v2a_*.mp4`, `sweep1d_vid_aud_spotlights.jpg`, `sweep1d_vid_aud_interior_spotlights.jpg`.

### 3.1 Cross-Scene Architectural Invariance (`2,800` Heads, Step-Averaged Over Steps `{0, 2, 4}`)

| Metric (`50 × 56` head vector) | Mean Pairwise Pearson `r` (3 Scene Pairs) | Pairwise Range (`s1/s2`, `s1/s3`, `s2/s3`) |
| :--- | :---: | :---: |
| `sc_txt_mass_mean` | **`+0.9832`** | `0.9802 – 0.9889` |
| `sc_vid_mass_mean` | **`+0.9826`** | `0.9794 – 0.9887` |
| `sc_temp_diag_mass` | **`+0.9821`** | `0.9785 – 0.9887` |
| `sc_spatial_top5_mass` | **`+0.9698`** | `0.9667 – 0.9749` |
| `sc_spatial_entropy_norm` | **`+0.9670`** | `0.9649 – 0.9711` |
| `sc_temp_corr` | **`+0.9536`** | `0.9470 – 0.9638` |
| `sc_aud_mass_mean` | **`+0.9434`** | `0.9205 – 0.9658` |
| `sc_aud_lr_x_diff` | **`+0.9288`** | `0.9190 – 0.9366` |

### 3.2 Depth Asymmetry & Cross-Direction Orthogonality vs. Sweep 1C (`Q_aud -> K_vid`)

Comparing the `2,800`-head step-averaged profiles of Sweep 1D (`Q_vid -> K_aud`, total head-mass sum `18.321`, mean `0.00654`/head; per-step means `0.00979` at Step 0, `0.00534` at Step 2, `0.00449` at Step 4) against Sweep 1C (`Q_aud -> K_vid`, total sum `465.135`, mean `0.16612`/head):

| DiT Block Band | Sweep 1C `Q_aud -> K_vid` Share (6 Steps / Steps `{0,2,4}`) | Sweep 1D `Q_vid -> K_aud` Share (Steps `{0,2,4}`) | Sweep 1D Mean `aud_mass` / Head | Dominant Reverse `Sound -> Sight` Role |
| :--- | :---: | :---: | :---: | :--- |
| **`B00–B04`** | `3.99%` | `4.34%` | `0.00284` | Sparse coordinate/temporal prep (`B00 H55` `td = 0.932`, `B01 H26` `lr = -0.632`; border/stripe traps such as `B03 H38`) |
| **`B05–B09`** | **`27.19%`** | `3.31%` | `0.00217` | Massive forward ambience sponge (`a->v`), nearly quiet in reverse (`v->a`) |
| **`B10–B14`** | **`20.76%`** | `5.55%` | `0.00363` | Forward ambience continuation (`51.95%` cumulative `B00–14` forward vs. `13.21%` reverse) |
| **`B15–B19`** | `10.74%` | **`16.47%`** | `0.01077` | Mid-stack broadcaster ramp (`B16 H35` `am = 0.186`, `B19 H20` `0.173`) |
| **`B20–B24`** | `10.28%` | **`21.56%`** | **`0.01411`** | **Reverse peak:** face/kit sync (`B22 H22`), beat-locked broadcaster (`B24 H29`), bidirectional sync hub (`B23 H50`), stereo (`B21 H39`, `B23 H42`) |
| **`B25–B29`** | `6.29%` | **`20.13%`** | `0.01317` | Peak global broadcasters (`B27 H01` `am = 0.259`, `B28 H33` `0.253`) |
| **`B30–B34`** | `8.36%` | **`15.42%`** | `0.01009` | Interior mouth/speaker articulation (`B32 H16` `am = 0.113`, `B32 H51`, `B34 H53`) — **`73.57%` cumulative in `B15–B34`** |
| **`B35–B39`** | `7.13%` | `6.64%` | `0.00434` | Tapering cross-modal coupling |
| **`B40–B44`** | `4.64%` | `4.45%` | `0.00291` | **Pinpoint kinematic articulation peak** (`B40 H21` `int_pk = 0.982`, **`B41 H44`** `td = 0.704`, `tc = +0.985`) |
| **`B45–B49`** | `0.62%` | `2.14%` | `0.00140` | Late visual refinement (`Q_vid -> K_txt` movers/contrast dominate) |

Across all `2,800` heads, cross-direction attention-mass correlation is **`r = +0.0309`** (virtually orthogonal specialist allocation), while **temporal-diagonal wiring (`r = +0.4748`)** and **stereo horizontal coordinate wiring (`r = +0.2797`)** are partially shared across directions.

### 3.3 Visually Verified Specialist Head Classes (Interior Filter vs. Border-Sink Artifacts)

Naive unmasked `spatial_top5_mass` ranking surfaced border-column attention sinks (`B19 H55` `int_f = 0.01`, `B19 H40` `int_f = 0.02`, `B24 H19` `int_f = 0.19`) and a fixed vertical stripe (`B03 H38` at `x ≈ 8` across all 3 scenes). Restricting to interior patches (`y = 1..10, x = 1..19`, `int_f >= 0.72`) and visually inspecting `sweep1d_vid_aud_interior_spotlights.jpg` cleanly isolated four functional classes:

| Class | Head | Reverse `Q_vid -> K_aud` (3-Scene Mean) | `s1` Mouth / Interior Peak (`12×21`) | Forward `Q_aud -> K_vid` (Sweep 1C) | Visually Verified Role Across 3 Scenes |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Pinpoint Articulation** | **`B41 H44`** | `am=0.0369`, `td=0.704`, `tc=+0.985`, `int_f=0.86` | `0.490 @ (7,10)` (`face 5.4×`) | `vm=0.143`, `td=0.087`, `tc=+0.088` | Pinpoint lower lips (`s1`), moving drumsticks & snare head (`s2`), both speaking mouths (`s3`). |
| **Pinpoint Articulation** | **`B40 H21`** | `am=0.0780`, `p95=0.480`, `td=0.385`, `tc=+0.795` | **`0.982 @ (7,10)`** (`face 6.2×`) | `vm=0.226`, `td=0.087`, `tc=-0.010` | `98.2%` of mouth-patch attention goes strictly to audio (`s1`); `0.762` on speaker mouth (`s3`); drumsticks/snare (`s2`). |
| **Face / Kit Articulation** | **`B22 H22`** | `am=0.1512`, `p95=0.796`, `td=0.479`, `tc=+0.850` | **`0.965 @ (5,11)`** (`face 4.5×`) | `vm=0.285`, `td=0.115`, `tc=+0.815` | Full speaking face (`s1`), drummer head/sticks/snare (`s2`), both speaking faces (`s3`). |
| **Mid-Late Articulation** | **`B32 H51`** | `am=0.0450`, `td=0.434`, `tc=+0.864`, `int_f=0.89` | `0.755 @ (7,10)` (`face 5.5×`) | `vm=0.153`, `td=0.146`, `tc=+0.842` | Tight mouth/chin lock (`s1`, `s3`) + sticks (`s2`). |
| **Mid-Late Articulation** | **`B32 H16`** | `am=0.1133`, `p95=0.607`, `td=0.434`, `tc=+0.820` | `0.868 @ (7,10)` (`face 3.8×`) | `vm=0.219`, `td=0.089`, `tc=-0.027` | Speaking lower face + drummer torso/snare. |
| **Global Broadcaster** | **`B27 H01`** | **`am=0.2586`**, **`p95=0.827`**, `td=0.322`, `ent=0.925` | `0.665 @ (3,10)` (`face 1.9×`) | `vm=0.187`, `td=0.134`, `tc=+0.444` | Highest total reverse audio mass; illuminates subject + broad scene background. |
| **Global Broadcaster** | **`B28 H33`** | **`am=0.2526`**, `p95=0.649`, `td=0.133`, **`ent=0.953`** | `0.588 @ (3,9)` (`face 1.0×`) | `vm=0.328`, `td=0.112`, `tc=+0.773` | Uniform full-frame audio broadcast (zero face selectivity, `1.0×`). |
| **Beat Broadcaster** | **`B24 H29`** | `am=0.1657`, `p95=0.737`, **`td=0.636`**, **`tc=+0.935`** | `0.713 @ (5,11)` (`face 1.8×`) | `vm=0.504`, `td=0.091`, `tc=+0.358` | Tight frame-diagonal temporal sync broadcast across the whole frame. |
| **Bidirectional Sync Hub** | **`B23 H50`** | `am=0.0188`, **`td=0.857`**, **`tc=+0.969`**, `lr=+0.260` | `0.266 @ (5,11)` (`int_f=0.79`) | **`vm=0.505`**, **`td=0.829`**, **`tc=+0.988`** | True active bidirectional temporal-sync hub across both directions. |
| **Bidirectional Stereo** | **`B21 H39`** / **`B23 H42`** | `am=0.039 / 0.028`, **`lr=+0.578 / +0.599`** | `0.464 / 0.373` (left edge bias) | `lr=+0.570 / +0.513` | Active L/R horizontal stereo coupling in both directions (`B21 H47` matches geometry `lr=+0.880` but carries `am=0.0027`, `int_f=0.09` in reverse). |
| **One-Way Forward Reference** | `B28 H27` / `B36 H54` / `B18 H02` | `am=0.0046 / 0.0014 / 0.0017` | `0.053 / 0.007 / 0.017` | **`vm=0.702 / 0.737 / 0.804`** | Shipped forward lip-sync/foley heads are near-silent in reverse — confirming separate directional circuits. |

**Note on causal actuation (still unrun):** Sweep 1D is an observational full-softmax atlas. Whether biasing `B41 H44`, `B40 H21`, `B22 H22`, `B32 H51/16`, or silencing broadcasters `B27 H01` / `B28 H33` improves frozen-audio lip-sync or suppresses music-driven scene flicker requires a matched-seed causal A/B with random-head controls before shipping any node lever.

---

## 4. Reproducibility Commands

Run with ComfyUI's venv Python from repo root after `set -a; . ./h3.env; set +a` (each GPU script refuses to start while `:8188` is busy):

```bash
COMFY="$(cd ../.. && pwd)" && PY="$COMFY/.venv/bin/python"
"$PY" data/head_atlas_2026-11-27/run_sauers_joy_encoder_probe.py
"$PY" data/head_atlas_2026-11-27/run_av_lens_32b.py
"$PY" data/head_atlas_2026-11-27/run_sweep1d_vid_to_aud_atlas.py
"$PY" data/head_atlas_2026-11-27/build_sauers_avlens_v2a_proof_board.py
```
