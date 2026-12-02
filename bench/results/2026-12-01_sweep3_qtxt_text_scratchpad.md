# Sweep 3: Full-Softmax `Q_txt` ("Text Scratchpad") Atlas, Zero-ASR Aligner `B31 H17` & Causal Verification (`2026-12-01`)

- **Verdict:**
  1. **Observational Atlas (Part 1, `2.5 min` GPU) — Verified (`r = 0.88–0.97` cross-scene invariance):**
     - **Two-Phase Text Scratchpad:** In **`B00–B19`** (peak `B08`), text tokens put **`79–83%`** of their attention onto **`K_vid`** (`B08 = 93.2%` on Kyoto, `93.1%` on dialogue) and **`6–10%`** onto **`K_aud`** (peak `B02 = 21.2%`), leaving only `~10%` on `K_txt`. In **`B38–B49`** (peak `B47 = 78.2%`), `Q_txt` pulls back into `K_txt` right as `Q_vid` (`B47`) and `Q_aud` (`B44`) read those rewritten text registers back out — completing the `1`-hop cross-modal relay loop.
     - **Zero-ASR Word-to-Audio Aligner Head (`B31 H17`, `1 / 2,800 = 0.036%`):** Out of all `2,800` heads, **only one head (`B31 H17`)** — supported by a tiny `B31–B33` satellite cluster (`B31 H14`, `B32 H15`, `B33 H01`, sitting right inside `ARTIC_9`'s core blocks) — aligns `<d>` words monotonically to `40 Hz` audio timestamps across **both** spoken `fl2va` (`r = +0.9893`, `mass = 41.3%`) and sung `ref2va` over drums (`r = +0.9307`, `mass = 26.9%`, catching the comma pause `0.73 s → 1.61 s`).
     - **Reference Label Binding & `AudioRefRouter` `B38–B49` Band (`s3_ref2va_pic_aud`):** Globally, plain-BPE `<Audio 1>` vs. `<Audio 2>` labels separate weakly (`1.23×`), **but specialist heads split them cleanly** (`B22 H26` `3.0×` selective for `<Audio 2>`, `B01 H32` `3.42×` for `<Audio 1>`, `B12 H36` `75.1%` on `<Picture 1> → K_ref_img`, `B05 H15` `98.5%` mapping Door-1 Qwen vision tokens onto Door-2 `K_ref_img`). **`75%`** of `Q_txt → K_ref_aud` writes occur in `B00–B37` (only `1.0–1.3%` in `B38–B49`), concentrated `4×` higher in `<d>` `spoken_words` (`16.7%` total audio+ref_audio) than `style_lighting_words` (`4.2%`). **`B26 H37`** is revealed as a **5-way super-hub** (`Q_txt → K_aud = 2.89×`, `Q_txt → K_ref_aud = 2.65×`).
  2. **Causal Verification A/B (Part 2, `9 × 90f` matched-seed `730451892`, `~5.5 min` GPU) — Major Win + Crucial Counter-Intuitive Falsification:**
     - **WIN — Temporal-Horizon `Q_txt` Seal Solves Single-Pass `MiniMaxH3ClauseVolume` Ramps (`q1`):** Sealing **only** the second half of video & audio keys from text (`Q_txt → K_vid(t ≥ half)` + `K_aud(t ≥ half)`, `+2.9 s` overhead) solved the backward storm leak that Sweep 2A's `V→V` causal cuts failed on: transforming Kyoto `c5`'s flat `+2.8 dB / +27%` stock ramp into a **silky-smooth, monotonic `+36.0 dB` (`-71.2 → -35.2 dBFS`, `0–1 s` `-60.23 → -35.89 dBFS` `+24.34 dB`) silent-clear-dusk → torrential-monsoon ramp (`+274.1%` raw `d2`, zero midpoint seam)** while keeping the woman, red neon, lanterns, and alley grounded. *(Caveat: `ramp_end_gain = 16.0` is now undiluted and washes the `00:03` sky white — tune `ramp_end_gain = 4.0–8.0` when promoting into `MiniMaxH3ClauseVolume`.)*
     - **CRUCIAL FALSIFICATION — "Immutable Prompt Anchors" (`q2`, `r1`) Does the *Opposite* of Locking:** Blocking `100%` of `Q_txt → K_vid/K_ref` does **not** protect prompt words — it **decouples and erases** them! Freezing the `13` `style_lighting_words` on `s3` (`r1`) **deleted the bright turquoise skylights** (`skylight_cyan_minus_r: +4.06 → -8.61`, `MAE = 37.73`), and freezing `100%` of `Q_txt` on Kyoto (`q2`) broke prompt adherence completely (hallucinating 3 umbrella walkers and loud `-27.6 dBFS` piano music). **Mechanistic law:** The `B00–B19` `Q_txt → K_vid` write wave is how prompt tokens ground themselves into DiT canvas coordinates so `Q_vid` can bind to them in `B35–B49`.
     - **Readout Gauge (`w1`, `w2`) & Minor `1`-Hop Ref-Audio Channel (`r2`):** Muting `Q_txt → K_aud` on the `4`-head `B31 H17` cluster (`w1`) left speech intact (`audio_env_corr = 0.9796`), proving `B31 H17` is a clean **zero-ASR readout gauge** rather than a fragile single point of failure. Muting **100%** of `Q_txt → K_aud` (`w2`, first direct ablation of `ARTIC_9`'s `seal_txt_to_aud=True`) preserved `100%` clear spoken words while shifting delivery cadence/posture (`env_corr = 0.4756`, `MAE = 25.57`). Sealing `100%` of `Q_txt → K_ref_aud1` across `B00–B49` (`r2`) left the `<Audio 2>` beat largely intact (`env_corr = 0.9046`) via direct `Q_aud → K_ref_aud1`.
- **Setup & artifacts:** `data/head_atlas_2026-11-27/sweep3_qtxt_lib.py` (`float64` exactness `4.44e-16` atlas / `8.33e-17` mask), `run_sweep3_qtxt_atlas.py`, `analyze_sweep3_qtxt_atlas.py`, `run_sweep3_causal_qtxt_ab.py`, `sweep3_qtxt_atlas.npz`, `sweep3_qtxt_deep_analysis.json`, `sweep3_causal_qtxt_ab_results.json`; 12 rendered MP4s under `$H3_OUTPUT_DIR/Video/sweep3_qtxt_atlas/` and `$H3_OUTPUT_DIR/Video/sweep3_qtxt_causal_ab/`.
- **Companion figures:** [`docs/assets/h3_sweep3_qtxt_scratchpad_atlas.jpg`](../../docs/assets/h3_sweep3_qtxt_scratchpad_atlas.jpg) · [`docs/assets/h3_sweep3_causal_qtxt_ab_proof.jpg`](../../docs/assets/h3_sweep3_causal_qtxt_ab_proof.jpg) · Wiki hub: [`docs/self_attention.md`](../../docs/self_attention.md) (§0 & §3.8).

![MiniMax H3 Sweep 3 Full-Softmax Q_txt Text Scratchpad Atlas and Zero-ASR Aligner Head B31 H17](../../docs/assets/h3_sweep3_qtxt_scratchpad_atlas.jpg)

---

## 1. Part 1 Observational Atlas: Global Stream Budget, Invariance & Depth Waves

Across `s1_kyoto_rain_t2va` (`fl2va`, `N_txt = 111`), `s2_dialogue_speech_t2va` (`fl2va`, `N_txt = 109`), and `s3_ref2va_pic_aud` (`ref2va`, `old_man.jpg` + `whatevercomes.wav` + `h3_trio_groove_20261123.wav`, `N_txt = 769` = `608` Qwen vision + `159` BPE + `2` vision markers):

| `Q_txt → Key` Stream (BPE Tokens) | Mean Mass | Peak Block (`Mean`) | Cross-Scene Pearson `r` (`s1/s2/s3`) | Concentration (`Top 10 / 28 / 100 / 560`) | `#1` Specialist Head |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`K_vid`** | `0.5551` (`0.633` `s1`) | `B08` (`0.9324` `s1` / `0.9305` `s2`) | `0.8839 – 0.9613` | `0.64% / 1.77% / 6.20% / 32.33%` | `B03 H02` (`0.9916`) |
| **`K_txt_all`** | `0.3671` | `B47` (`0.7821` `s2`) | `0.9069 – 0.9656` | `0.96% / 2.65% / 9.07% / 41.78%` | `B47 H35` (`0.9965`) |
| **`K_aud`** | `0.0491` (`0.066` `s2`) | `B02` (`0.2122` `s2`) | `0.7600 – 0.8898` | `4.86% / 9.87% / 23.10% / 60.33%` | `B49 H53` (`0.9227`) |
| **`K_txt_row0`** *(token-0 sink)* | `0.0425` | — | `0.9377 – 0.9753` | `3.64% / 8.40% / 22.08% / 67.54%` | `B48 H09` (`0.6742`) |
| **`K_ref_img`** *(`s3` only)* | `0.0411` | `B01` (`0.0607`) | — | `2.40% / 5.59% / 14.46% / 48.55%` | `B06 H43` (`0.4038`) |
| **`K_ref_aud0`** *(`<Audio 1>`, `s3`)* | `0.0248` | `B02` (`0.0853`) | — | `4.93% / 10.87% / 26.75% / 66.23%` | `B02 H50` (`0.4579`) |
| **`K_ref_aud1`** *(`<Audio 2>`, `s3`)* | `0.0200` | `B00` (`0.0666`) | — | `4.95% / 10.64% / 26.80% / 67.31%` | `B05 H18` (`0.4058`) |
| **`K_txt_qvis`** *(Door-1 vis, `s3`)* | `0.0712` | `B49` (`0.1659`) | — | `3.39% / 7.56% / 19.61% / 55.14%` | `B08 H40` (`0.9216`) |

**Key structural observations:**
- **Kyoto `s1` non-clause storm write:** Non-clause tokens (`Kyoto alley`, `cobblestones`, `wooden lanterns`, `tan trench coat`) absorb **`64.72%`** `K_vid` uniformly across time (`early 0–8 = 0.2235`, `mid 9–17 = 0.2169`, `late 18–26 = 0.2069`, `late/early = 0.93×`), matching `clause_rain` (`65.13%`).
- **`AudioRefRouter` `B38–B49` check (`s3`):** `K_ref_aud0` drops from `0.0374` (`B00–B09`) and `0.0327` (`B20–B29`) down to `0.0134` (`B38–B49`); `K_ref_aud1` drops from `0.0323` (`B00–B09`) down to `0.0103` (`B38–B49`). `75%` of `Q_txt → K_ref_aud` writes occur **before** `split_block = 38`.
- **Plain-BPE reference label binding (`docs/core/h3_conditioning_end_to_end.md:190-201`):** Globally weak (`<Audio 1>` → `ra0/ra1 = 1.23×`, `<Audio 2>` → `0.84×`), but sharp specialist heads bind them directly (`B22 H26`: `<Audio 2>` `ra1 = 0.377` vs. `ra0 = 0.126` = `3.0×`; `B01 H32`: `<Audio 1>` `ra0 = 0.575` vs. `ra1 = 0.168` = `3.42×`; `B12 H36`: `<Picture 1>` `75.1%` onto `K_ref_img`; `B05 H15`: Qwen vision patches `98.5%` onto `K_ref_img`).
- **`B31 H17` Zero-ASR Word-to-Audio Aligner (`B31–B33` Speech Cortex):** Only `1 / 2,800` head (`B31 H17`) passes `r > 0.80, span > 0.25, mass > 0.01` on both spoken `fl2va` (`s2`: `r = +0.9893`, `mass = 0.413`, `span = +0.632`; exact monotonic staircase `Look 0.43s → closely 0.68s → at 1.01s → the 1.23s → red 1.54s → glass 1.84s → before 2.21s → the 2.44s → fire 2.67s → starts 3.07s`) and sung `ref2va` (`s3`: `r = +0.9307`, `mass = 0.269`, `span = +0.461`: `Whatever 0.45s → comes 0.73s → [comma pause] → whoever 1.61s → he 1.76s → chooses 2.04s → to 2.54s → love 2.79s`), joined by smaller neighbors `B31 H14`, `B32 H15`, and `B33 H01` inside `ARTIC_9`'s exact `B31–B34` block band.

---

## 2. Part 2 Causal Verification A/B (`run_sweep3_causal_qtxt_ab.py`, `9 × 90f`, `seed = 730451892`)

![MiniMax H3 Sweep 3 Part 2 Causal Q_txt Verification Proof Board](../../docs/assets/h3_sweep3_causal_qtxt_ab_proof.jpg)

### 2.1 Exp 1 — Kyoto `c5` (`0× → 16×` Rain Ramp) Text-Scratchpad Seal (`3 × 90f` `fl2va`)

| Arm (`sweep3_<arm>.mp4`) | Intervention on `Q_txt` (`B00–B49`) | Raw `d2` (`0–1 s → 2.75–3.75 s`) | Raw `d2` Ramp | Audio RMS (`0–1 s → 2.75–3.75 s`) | `0.5 s` Audio Bins (`0 → 3.5 s`) | `MAE vs q0` | Wall (`s`) | Observable AV Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `q0_kyoto_ramp_stock` | None (`MiniMaxH3ClauseVolume` baseline) | `1.416 → 1.800` | `+27.1%` | `-39.22 → -36.40 dBFS` (`+2.82 dB`) | `-40.2 → -36.3` (`+3.9 dB`) | `0.00` | `40.71 s` | Already wet & raining at `f04`; mild ramp |
| **`q1_kyoto_ramp_seal_qtxt_late`** | **Seal `Q_txt → K_vid(t ≥ 13)` + `K_aud(t ≥ half)`** | **`1.319 → 4.934`** | **`+274.1%`** | **`-60.23 → -35.89 dBFS` (`+24.34 dB`)** | **`-71.2 → -35.2` (`+36.0 dB`!)** | `40.65` | `43.65 s` (`+2.9 s`) | **WIN:** Dead-silent clear dusk sky at `f04` → smooth wall of torrential monsoon at `f84` (zero midpoint cut; `ramp_end_gain = 4–8×` will tame `f84` white mist) |
| `q2_kyoto_ramp_freeze_qtxt` | Freeze `100%` `Q_txt → K_vid` & `K_aud` | `4.611 → 3.396` | `-26.3%` *(inverted)* | `-27.57 → -30.00 dBFS` (`-2.44 dB`) | `-27.1 → -30.8` | `40.31` | `40.99 s` | **Broken grounding:** Hallucinated 3 umbrella walkers + loud piano music (violating `non_diegetic_music: N/A`) |

### 2.2 Exp 2 — Dialogue `s2` (`B31 H17` Cluster vs. `100%` `Q_txt → K_aud` Mute, `3 × 90f` `fl2va`)

| Arm (`sweep3_<arm>.mp4`) | Intervention on `Q_txt → K_aud` | `frame_mae_vs_w0` | `audio_rms_dbfs` | `audio_env_corr_vs_w0` | Wall (`s`) | Observable AV Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `w0_dialogue_stock` | None | `0.00` | `-15.53 dBFS` | `1.0000` | `35.43 s` | Crisp clear speech + fireplace |
| `w1_dialogue_mute_b31h17_cluster4` | Mute ONLY `4` heads `(31,17), (31,14), (32,15), (33,1)` (`0.14%`) | `9.16` | `-15.39 dBFS` | **`0.9796`** | `35.41 s` | Speech & visual delivery virtually identical → **`B31 H17` is a zero-ASR readout gauge, not a fragile bottleneck** |
| `w2_dialogue_mute_all_qtxt_to_aud` | Mute `100%` of `Q_txt → K_aud` (`50 × 56`) | `25.57` | `-16.11 dBFS` | **`0.4756`** | `43.91 s` | **100% intelligible speech** (confirms `ARTIC_9`'s `seal_txt_to_aud=True` is safe!), while shifting cadence & hand posture |

### 2.3 Exp 3 — Ref2VA `s3` (Immutable Style-Word Lock vs. `Q_txt → K_ref_aud1` Seal, `3 × 90f` `ref2va`)

| Arm (`sweep3_<arm>.mp4`) | Intervention on `Q_txt` (`B00–B49`) | `skylight_cyan_minus_r` | `frame_mae_vs_r0` | `audio_env_corr_vs_r0` | Wall (`s`) | Observable AV Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `r0_ref2va_stock` | None | **`+4.06`** *(bright turquoise)* | `0.00` | `1.0000` | `42.40 s` | Bright turquoise glass skylights + white marble + clear singing & beat |
| `r1_ref2va_lock_style_words` | Freeze `13` `style_lighting_words` (`Q_txt → K_txt_bpe` only) | **`-8.61`** *(cyan erased!)* | `37.73` | `0.9514` | `42.34 s` | **Falsified (inverted!):** Turquoise skylights vanished into plain glass/greenery — isolating a phrase from `K_vid` decouples/erases it rather than locking it |
| `r2_ref2va_seal_txt_to_refaud1` | Seal `100%` `Q_txt → K_ref_aud1` (`<Audio 2>` beat) | `+3.14` | `15.62` | **`0.9046`** | `57.97 s` | `<Audio 2>` beat still carries cleanly via direct `Q_aud → K_ref_aud1` (`1`-hop `Q_txt → K_ref_aud1` is minor) |
