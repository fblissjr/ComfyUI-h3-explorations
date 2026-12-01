---
date: 2026-12-01
topic: Plato's Key Union-Subspace Polar Transport, Bakker 204-Anchor arccos Monitors, DiffKNN vs CKA, and Qwen3-VL Vision-Tower Talisman H3 DiT A/B
verdict: verified
---

# Universal Transformation Engine Benchmarks: *Plato's Key* Subspace Transport, `204`-Anchor `arccos` Monitors, `DiffKNN`, and `Qwen3-VL-32B` Vision-Tower Talismans (`2026-12-01`)

Companion silicon record to [`docs/universal_transformation_engine.md`](../../docs/universal_transformation_engine.md) and [`docs/self_attention.md`](../../docs/self_attention.md), extending [`2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md`](2026-12-01_sauers_joy_avlens_and_sweep1d_vid_to_aud.md).

Every figure below was measured directly on disk (`2026-12-01`: CPU suite in `110.86 s` across `202` control-vector `.safetensors` + `204`-term `model2vec_h3_lexicon.safetensors` + `j_lens_h3.safetensors`; GPU Stage-1 synthesis in `103.47 s` at `2,366.7 MiB` VRAM and Stage-2 `19`-arm matched-seed `730451892` `90f @ 24 fps` `1344×768` Pika 6-step DiT A/B in `825.2 s` on RTX 4090) and verified by visually and audibly inspecting every synthesized talisman PNG, contact sheet, `.1fps.00000-00089.mp4` strip, and `24 fps` `.mp4` under `$H3_OUTPUT_DIR/Video/universal_transform_2026-12-01/`.

**Summary of verified findings and falsified shortcuts:**
1. **`5,172`-D Nullspace Rank Trap & Cross-Family `erasure.vr` Rescue (`P1`, CPU):** Naive dense `5376 × 5376` SVD Procrustes fit on `204` lexicon anchors scrambles the `5,172`-D unanchored nullspace (`W_perp_err = 1.4129`, `8,989.3 ms`), **degrading `fl2va -> h3_image` `cos(mu_d)` from `0.7596` (`a_identity`) down to `0.5830`** and cutting rank-8 `erasure.vr` Grassmann overlap from `0.3974` to `0.1834`. Both **Union-Subspace Polar Procrustes** (`116.58 ms`, `0.0` nullspace drift; `5`-fold CV `cos(mu_d) = 0.8618`, `Top-1 = 100%`, `Grassmann = 0.4144` = `278×` random `0.001488` floor, `EraserCos = 0.4315`) and **zero-data `J_ref_h3_image @ J_wiener_fl2va` + QR** (`c_j_wiener_bridge`: `cos(mu_d) = 0.8522`, `Top-1 = 100%`, `Grassmann = 0.4127`, `EraserCos = 0.4258`, `ortho_defect = 0.0`, subsequently promoted to `steering/xray.py:478-542` and `steering/nodes.py:2351-2372`) rescue `erasure.vr` on `MiniMax-H3-Image` (previously dropped to `0.0000` under 1D-only `J_ref` projection). On `fl2va -> ref2va` (`N = 72`), direct `a_identity` (`cos(mu_d) = 0.9890`, `Grassmann = 0.9234`) beats `J_Wiener` round-trip (`0.9148` / `0.6540`).
2. **Bakker & Louizos (`arXiv:2610.28366v1`) `204`-Anchor `arccos` Monitors & Zero-Coordinate Bridge (`P2`–`P3`, CPU):** `204`-D `arccos` coordinates (`26.4×` compression) achieve **`100.0%` Top-1 zero-shot stem retrieval (`MRR = 1.000`)** across `fl2va -> h3_image` and `fl2va -> ref2va` (`3.124` / `5.408` margin under §C.11 target-anchor norm), lift zero-shot 5-category lexicon probe accuracy on `h3_image` by **`+9.8%` (`93.14%` vs. `83.33%` raw `5376`-D, `Macro AUROC = 0.9959`)**, and transfer zero-shot to **`5120`-D `encoder` (`87.75%` acc, `AUROC = 0.9902`)**. From **only** a `204`-D cosine profile (`0` shared coordinates), `cosine_gram_ridge` reconstructs `5376`-D `h3_image` vectors at **`94.83%` Top-1 (`L49` profile) / `98.28%` Top-1 (`fl2va` profile)** vs. `55.17%` / `68.97%` naive sum. **Falsified (`P3-C`):** aligning raw Layer-0 static `embed_tokens` from `Qwen3.5-9B` (`4096`-D) or `Qwen3-VL-4B` (`2560`-D) fails (`cos = 0.316–0.364`, `Top-1 = 12.75%–19.61%`).
3. **`DiffKNN` (`arXiv:2611.34816v1`) vs. `Linear CKA` Saturation (`P4`, CPU):** Across `fl2va_5376d <-> h3_image_5376d`, unit-row `Linear CKA` saturates at **`0.9758`** (`58` bank stems) / **`0.9222`** (`204` lexicon terms), whereas `DiffKNN` ($k = 10$) exposes **`26.39%` / `41.38%` local neighborhood turnover (`Jaccard@10 = 0.7361 / 0.5862`, `Recall@10 = 0.8414 / 0.7250`)**.
4. **Going the Other Way — `Qwen3-VL-32B` Vision-Tower Talismans & `19`-Arm H3 DiT A/B (`GPU`):** After solving three ComfyUI autograd traps (`comfy/ops.py:502-522` VBAR cast-buffer reuse, `comfy/text_encoders/llama.py:652-668` `comfy_kitchen` RoPE, and `bf16` ULP tolerance), `Row 2` Fourier+jitter talismans (`~12.2 s/image`) suppress Pole-A $V_r$ baseline energy by **`45.3%` (`noir`), `42.4%` (`claymation`), and `52.3%` (`reverb_cathedral`)** (vs. `0.0%` on unregularized `noir_rawpx`). On bare zero-text `fl2va` (`use_vae = False`), `noir` cuts saturation **`4.0×` (`0.2809 -> 0.0714`, `R−B: +11.63 -> +0.25`)**, `claymation` renders tactile terracotta clay relief + flute audio (`lap = 38.62` vs. `18.69`), and `Audio`-bus `reverb_cathedral` decodes a **vaulted Gothic cathedral nave with stained glass & stone arches + reverberant hall pad (`-31.84 dBFS`, `tail = -2.16 dB`)** vs. a studio makeup control (`-13.98 dBFS`). Three honest boundaries are pinned: (i) explicit opposing sunlit cafe prose (`v1`) overrides `tag=0` vision tokens (`sat 0.3652 -> 0.3690`), requiring `MiniMaxH3Steer` Pole-A text erasure; (ii) routing `Q_aud` to a bare zero-text talisman (`v2a`) shifts centroid `1167.9 -> 579.1 Hz` (`tail -30.38 -> -12.17 dB`) but loses `<d>` intelligibility unless `cond_b` retains `<d>`; and (iii) on `<Picture 1>` `ref2va` (`r0..r5`), abstract talismans cause **zero rainbow/Fourier blob paste even at `ep = 1.00`**, cool cafe warmth by **`-6.0` `R−B` (`noir` `+18.2` vs. `sauers` `+24.2`)**, and reach full stylistic transfer at **`use_vae = False` (`0` VAE steps, `~10%` faster)**.

![Plato's Key and 204-Anchor Relative Coordinate Benchmark](../../docs/assets/h3_platos_key_and_anchor_transfer.jpg)

---

## 1. CPU Suite (`P1`–`P4`): *Plato's Key*, `204`-Anchor `arccos` Monitors & `DiffKNN`

- **Runner & Output:** `data/universal_transform_2026-12-01/run_platos_key_and_anchor_probes.py` (`CUDA_VISIBLE_DEVICES=""`, `110.86 s`, `seed = 20261201`, `5` folds) → `data/universal_transform_2026-12-01/platos_key_metrics.json`.

### 1.1 Experiment `P1` — Cross-Family `5376`-D Post-Refiner Subspace Transport (`mu_d` + Rank-8 `erasure.vr`)

| Pair | Method | `cos(mu_d)` | `cos(vec)` | `Top-1` (`mu_d`) | `V_r` Grassmann (`rand = 0.00149`) | Eraser Op `cos` | Ortho Defect |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`fl2va -> h3_image`** (`N = 58`) | `a_identity` | `0.7596` | `0.7593` | `1.0000` | `0.39737` | `0.4114` | `1e-8` |
| **`fl2va -> h3_image`** (`N = 58`) | `b_shipped_j_ref_1d` (pre-promotion `1D` `J_ref` baseline) | `0.8389` | `0.8387` | `1.0000` | **`0.00000`** | **`0.0000`** | `null` |
| **`fl2va -> h3_image`** (`N = 58`) | `naive_204_anchor_procrustes` (`5,172`-D trap, `8,989 ms`) | `0.5830` | `0.5945` | `1.0000` | `0.18337` | `0.1914` | `1e-8` |
| **`fl2va -> h3_image`** (`N = 58`) | `d_platos_key_union_polar` (`204` lex, `116.6 ms`, `m = 406`) | `0.7785` | `0.7837` | `1.0000` | `0.39150` | `0.4060` | `1e-8` |
| **`fl2va -> h3_image`** (`N = 58`) | **`c_j_wiener_bridge`** (shipped `J_ref_img @ J_wiener_fl2va` + QR, `steering/xray.py:478-542`) | **`0.8522`** | **`0.8500`** | **`1.0000`** | **`0.41266`** | **`0.4258`** | **`0.0`** |
| **`fl2va -> h3_image`** (`N = 58`) | `c2_analytical_jref_pinv_qr` (`J_ref_img @ pinv(J_ref_fl2va)` + QR) | `0.8403` | `0.8367` | `1.0000` | `0.38842` | `0.4001` | `0.0` |
| **`fl2va -> h3_image`** (`N = 58`) | **`e_platos_key_kfold`** (`5`-fold held-out stem + lex union polar) | **`0.8618`** | **`0.8644`** | **`1.0000`** | **`0.41438`** | **`0.4315`** | `1e-8` |
| **`fl2va -> h3_image`** (`N = 58`) | `f_ridge_kfold_raw` (unconstrained Ridge) | `0.7626` | `0.7655` | `0.8103` | `0.31716` | `0.3226` | **`2.6930`** |
| **`fl2va -> ref2va`** (`N = 72`) | **`a_identity`** (shipped `S3` direct sharing) | **`0.9890`** | **`0.9886`** | **`1.0000`** | **`0.92339`** | **`0.9303`** | `1e-8` |
| **`fl2va -> ref2va`** (`N = 72`) | `d_platos_key_union_polar` (`204` lex, `113.4 ms`) | `0.9877` | `0.9878` | `1.0000` | `0.91845` | `0.9255` | `1e-8` |
| **`fl2va -> ref2va`** (`N = 72`) | `e_platos_key_kfold` (`5`-fold CV) | `0.9916` | `0.9916` | `1.0000` | `0.91638` | `0.9233` | `1e-8` |
| **`fl2va -> ref2va`** (`N = 72`) | `c_j_wiener_bridge` (`5120`-D bottleneck loss) | `0.9148` | `0.9111` | `1.0000` | `0.65395` | `0.6589` | `0.0` |
| **`fl2va -> ref2va`** (`N = 72`) | `naive_204_anchor_procrustes` (`5,172`-D trap) | `0.6502` | `0.6608` | `1.0000` | `0.28361` | `0.2898` | `1e-8` |

### 1.2 Experiments `P2` & `P3` — Bakker `204`-Anchor `arccos` Monitors, Zero-Coordinate Bridge & Static-Embedding Falsification

- **Zero-shot `204`-D `arccos` stem retrieval (`P2-Test 1`):** `Top-1 = 1.000, Top-3 = 1.000, MRR = 1.000` on both `fl2va -> h3_image` (`N = 58`, §C.11 `-L2` impostor margin `3.1238` vs. `0.2991` raw `5376`-D cosine) and `fl2va -> ref2va` (`N = 72`, margin `5.4077` vs. `0.4003`).
- **Zero-shot 5-category lexicon monitor trained exclusively on `fl2va` (`P2-Test 2a`, `N = 204` across `5` disjoint anchor/eval folds):**
  - `fl2va` source CV: `raw_5376d_linear` `Acc = 0.9608` (`AUROC = 0.9980`); `indra_arccos_target_anchor_norm` (§C.11) `Acc = 0.9412` (`AUROC = 0.9970`).
  - `h3_image` (`5376`-D rotated refiner): `raw_5376d_linear` drops to **`Acc = 0.8333` (`AUROC = 0.9874`)**, whereas `indra_arccos_target_anchor_norm` holds **`Acc = 0.9314` (`AUROC = 0.9959`, `+9.81%` accuracy)** and `anchor_cos_source_norm` reaches **`Acc = 0.9461` (`AUROC = 0.9959`)**.
  - `encoder` (`5120`-D pre-refiner — incompatible with `5376`-D linear probes): `indra_arccos_target_anchor_norm` transfers zero-shot at **`Acc = 0.8775, Macro AUROC = 0.9902`** (`material = 0.9998`, `audio = 0.9998`).
  - `4`-bus bank monitor (`look = 42, motion = 18, audio = 12, hold = 0`): zero-shot `indra_arccos_source_norm` hits **`Macro AUROC = 0.9859` (`Acc = 0.9483`)** on `h3_image` and **`0.9991` (`Acc = 0.9722`)** on `ref2va` (`5`-fold held-out stem CV on `h3_image`: §C.11 `AUROC = 0.8594` vs. `0.8899` raw `5376`-D).
- **Zero-coordinate `204-D -> 5376-D` universal bridge (`P3-B`, `0` shared coordinates):**
  - `external_L49_204d_profile -> h3_image_5376d` (`N = 58`): `cosine_gram_ridge` **`Top-1 = 0.9483, Top-5 = 1.000, MRR = 0.9741, cos(mu_d) = 0.5756`** vs. `naive_anchor_sum` `Top-1 = 0.5517` (`MRR = 0.6837`).
  - `external_fl2va_204d_profile -> h3_image_5376d` (`N = 58`): `cosine_gram_ridge` **`Top-1 = 0.9828, Top-5 = 1.000, MRR = 0.9914, cos(mu_d) = 0.6690`** (`5`-fold supervised anchor ridge: `cos(mu_d) = 0.7674`, `Top-1 = 0.9828`).
  - `external_L63_vocab24912d_204d_profile -> h3_image_5376d` (`N = 58` from `24,912`-D `lm_head` log-odds alone): `cosine_gram_ridge` **`Top-1 = 0.7759, MRR = 0.8337`** vs. `0.3793` naive sum.
- **Falsified Layer-0 static `embed_tokens` shortcut (`P3-C`, `N = 204` lexicon terms):**
  - `Qwen3.5-9B` (`4096`-D `embed_tokens` -> `h3_image_5376d`): `Linear CKA = 0.6148`, `Jaccard@10 = 0.1794`, best `Top-1 = 0.1912` (`cos = 0.3221–0.3995`).
  - `Qwen3-VL-4B` (`2560`-D `embed_tokens` -> `h3_image_5376d`): `Linear CKA = 0.6111`, `Jaccard@10 = 0.1907`, best `Top-1 = 0.1324` (`cos = 0.3637–0.4201`).

### 1.3 Experiment `P4` — `DiffKNN` (`k = 10`) vs. `Linear CKA` Across H3 Conditioning Stages

| Representation Pair | Corpus | `Linear CKA` (unit) | `DiffKNN` Excess BCE | `Top-10` Jaccard | `Top-10` Recall |
| :--- | :-: | :-: | :-: | :-: | :-: |
| `fl2va_base_5376d <-> fl2va_5376d` (Pika LoRA shift) | `204` lex | `0.9990` | `+0.00017` | `0.9424` | `0.9681` |
| `fl2va_5376d <-> ref2va_5376d` | `58` stems / `204` lex | `0.9985` / `0.9940` | `+0.00067` / `+0.00129` | `0.9107` / `0.8517` | `0.9500` / `0.9137` |
| **`fl2va_5376d <-> h3_image_5376d`** | **`58` stems / `204` lex** | **`0.9758` / `0.9222`** | **`+0.01106` / `+0.01795`** | **`0.7361` / `0.5862`** | **`0.8414` / `0.7250`** |
| `L49_5120d <-> fl2va_5376d` (`TokenRefiner` jump) | `58` stems / `204` lex | `0.9402` / `0.8562` | `+0.02602` / `+0.03446` | `0.6202` / `0.4889` | `0.7569` / `0.6392` |
| `L49_5120d <-> L63_hidden_5120d` (Qwen final `22%` collapse) | `58` stems / `204` lex | `0.8655` / `0.7822` | `+0.04336` / `+0.04508` | `0.5090` / `0.4241` | `0.6655` / `0.5745` |

---

## 2. GPU Stage 1 & Stage 2: Vision-Tower Feature Synthesis & `19`-Arm Matched-Seed H3 DiT A/B

![Going the Other Way: Synthesized Vision-Tower Talismans and 19-Arm H3 DiT A/B](../../docs/assets/h3_vision_tower_talismans_and_dit_ab.jpg)

### 2.1 Stage 1 — Differentiable `sdclip.transformer.visual` Talisman Synthesis (`103.47 s`, `2,366.7 MiB` VRAM)

- **Runner & Outputs:** `data/universal_transform_2026-12-01/synthesize_vision_tower_talismans.py` → `data/universal_transform_2026-12-01/talisman_synthesis_metrics.json`, `$H3_OUTPUT_DIR/Video/universal_transform_2026-12-01/talismans/talismans_overview_sheet.png`, and `7` `512×512` PNGs (`rope_pt_vs_ck_max_abs_err = 4.8e-7`, `wrapper_vs_native_merged_rel_diff = 0.00503 < 1 bf16 ULP`).

| Synthesized Image (`512×512`, `120` Steps) | Synth Time | ViT `cos(u)` | `PR5376 cos(mu_d)` (`Δ` vs. Gray) | `PR5376` Pole-A $V_r$ Energy | Pole-A Suppression vs. Gray | Top `J-Lens` Readout Words (`PR5376` vs. Scrambled) |
| :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| **`talisman_noir_smooth.png`** (`Row 2` Fourier+jitter) | `12.32 s` | `+0.1679` | **`+0.1243` (`+0.1056`)** | **`0.02655`** | **`45.27%`** | `head(+1.01), front(+0.89), obvious(+0.77), cameras(+0.72), visible(+0.71)` |
| **`talisman_noir_rawpx.png`** (`Row 1` raw pixels, no reg.) | `12.13 s` | `+0.4235` | `+0.1479` (`+0.1291`) | **`0.05665` (worse than `0.04851` gray)** | **`0.00%`** | `front(+0.86), alarm(+0.83), chop(+0.80), segmented(+0.80), razor(+0.78)` |
| `talisman_noir_scram.png` (`2D`-FFT phase-scrambled ctrl) | — | `+0.0389` | `+0.0354` (`+0.0166`) | `0.03108` | `35.93%` | *(control baseline)* |
| **`talisman_clay_smooth.png`** (`Row 2` Fourier+jitter) | `12.17 s` | `+0.1131` | **`+0.1151` (`+0.1413`)** | **`0.02630`** (gray `0.04564`) | **`42.38%`** | `safe(+1.08), last(+1.06), lonely(+0.99), front(+0.98), round(+0.96), child(+0.95), tiny(+0.92)` |
| `talisman_clay_scram.png` (`2D`-FFT phase-scrambled ctrl) | — | `-0.0285` | `-0.0221` (`+0.0041`) | `0.03234` | `29.14%` | *(control baseline)* |
| **`talisman_reverb_smooth.png`** (`Audio` bus, `Row 2`) | `12.18 s` | `+0.1245` | **`+0.0855` (`+0.1674`)** | **`0.01842`** (gray `0.03860`) | **`52.28%`** | `front(+1.07), foreign(+1.05), elaborate(+0.99), official(+0.96), central(+0.94), tall(+0.92)` |
| `talisman_reverb_scram.png` (`2D`-FFT phase-scrambled ctrl) | — | `-0.0085` | `-0.0820` (`-0.0001`) | `0.02722` | `29.48%` | *(control baseline)* |

### 2.2 Stage 2 — `19`-Arm Matched-Seed (`730451892`, `90f @ 24 fps`, `1344×768`) H3 DiT A/B (`825.2 s`)

- **Runner & Outputs:** `data/universal_transform_2026-12-01/run_vision_tower_dit_ab.py` → `data/universal_transform_2026-12-01/vision_tower_dit_ab_metrics.json`, `$H3_OUTPUT_DIR/Video/universal_transform_2026-12-01/vision_tower_fl2va_sheet.jpg`, `vision_tower_ref2va_sheet.jpg`, `vt_*.mp4`, and `vt_*.1fps.00000-00089.mp4`.

| Arm (`seed = 730451892`, `90f`) | Family / VAE Mode | Tokens | Time | Luma | Sat | `R−B` | `hist ∩` / `χ²` | Audio RMS | Centroid | Tail dB | Observed Visual & Audio Outcome (`read_file` Inspected) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`v0_noir_bare`** | `fl2va` (`use_vae=False`) | `264` | `30.46 s` | `170.79` | **`0.0714`** | **`+0.25`** | `0.635 / 0.209` | `-33.37 dBFS` | `1308.3 Hz` | `-3.01` | Desaturated silver-gray monochrome (`4.0×` lower sat than ctrl) macro silhouettes on wet glass; tense noir strings + rain-like hiss (`hf2k = 0.205`). |
| `v0_noir_scram` | `fl2va` (`use_vae=False`) | `264` | `28.30 s` | `86.56` | `0.2809` | `+11.63` | `0.261 / 0.622` | `-23.73 dBFS` | `733.2 Hz` | `-11.81` | Warm natural-color woman in blue denim speaking close-mic (`ac250 = -0.132`). |
| **`v0_clay_bare`** | `fl2va` (`use_vae=False`) | `264` | `28.61 s` | `176.40` | `0.1359` | `+23.34` | `0.549 / 0.293` | `-19.04 dBFS` | `451.5 Hz` | **`+6.07`** | Matte terracotta/ochre sculpted clay relief creatures crawling on stone (`lap = 38.62` vs. `18.69`); whimsical hollow flute melody (`ac250 = +0.391`). |
| `v0_clay_scram` | `fl2va` (`use_vae=False`) | `264` | `28.65 s` | `106.67` | `0.2359` | `+19.25` | `0.467 / 0.397` | `-16.74 dBFS` | `227.7 Hz` | `-2.46` | Live-action man in glasses and denim jacket strumming acoustic guitar before a drum kit. |
| **`v0_reverb_bare`** | `fl2va` (`use_vae=False`) | `264` | `28.60 s` | `120.59` | `0.2140` | `+16.40` | **`0.747 / 0.111`** | `-31.84 dBFS` | `781.7 Hz` | **`-2.16`** | **Vaulted Gothic cathedral nave** with stained-glass clerestory windows, stone arches, colonnades & purple/gold frescoes; sustained reverberant orchestral/choral hall swell (zero speech). |
| `v0_reverb_scram` | `fl2va` (`use_vae=False`) | `264` | `28.54 s` | `159.94` | `0.1496` | `+16.22` | `0.379 / 0.466` | `-13.98 dBFS` | `558.6 Hz` | `-3.33` | Woman in white studio having makeup powder brushed onto her face over dry pseudo-speech. |
| `v1_warm_cafe_base` | `fl2va` (text only) | `155` | `28.45 s` | `98.72` | `0.3652` | `+31.21` | `0.167 / 0.742` | `-14.18 dBFS` | `1167.9 Hz` | `-30.38` | Golden sunlit cafe, woman in mustard cardigan clearly speaking *"Morning light always makes the coffee taste better."* |
| `v1_warm_cafe_noir_vis` | `fl2va` (`use_vae=False`) | `419` | `29.02 s` | `105.35` | `0.3690` | `+35.68` | `0.128 / 0.787` | `-14.12 dBFS` | `1070.9 Hz` | `-32.63` | **Prose-override boundary:** explicit sunlit/mustard prose overrides `tag=0` noir vision tokens; golden palette and clear English `<d>` speech stay intact. |
| `v1_warm_cafe_noir_rawpx` | `fl2va` (`use_vae=False`) | `419` | `29.04 s` | `99.71` | `0.3656` | `+31.71` | `0.262 / 0.633` | `-14.29 dBFS` | `1348.9 Hz` | `-35.37` | **Prose-override boundary:** explicit sunlit prose likewise overrides raw-pixel noir talisman. |
| `v2a_qr_reverb_in_audio` | `fl2va` (`QR Q_aud`, `a2v=0`) | `155` | `32.01 s` | `97.48` | `0.3667` | `+31.43` | `0.269 / 0.598` | `-15.04 dBFS` | **`579.1 Hz`** | **`-12.17`** | **Transcript boundary:** sunlit cafe woman stays visually locked and audio centroid drops `1168 -> 579 Hz`, **but** bare zero-text `cond_b` lacks `<d>`, turning speech into pseudo-English babble. |
| `v2b_qr_reverb_scram_audio` | `fl2va` (`QR Q_aud`, `a2v=0`) | `155` | `32.02 s` | `99.12` | `0.3660` | `+31.50` | `0.219 / 0.652` | `-13.98 dBFS` | `564.2 Hz` | `-6.22` | Visually locked cafe woman; scrambled zero-text `cond_b` similarly produces pseudo-speech babble without `<d>`. |
| `r0_sauers_ref_ep100` | `ref2va` (`6/6` VAE) | `588` | `32.41 s` | `90.99` | `0.3176` | `+24.18` | `0.131 / 0.795` | `-13.98 dBFS` | `807.4 Hz` | `-34.36` | Warm amber cafe (`+24.2` `R−B`), blue chambray shirt, two mugs on table, window script; clear lip-synced English `<d>` line (zero rainbow blob paste). |
| `r1_sauers_ref_rel033` | `ref2va` (`2/6` VAE, `0.33`) | `588` | `29.70 s` | `90.76` | `0.3165` | `+24.43` | `0.116 / 0.815` | `-13.98 dBFS` | `784.7 Hz` | `-34.25` | Matches `r0` warm amber look and clear English speech at `9%` faster step time. |
| `r1b_sauers_ref_rel015` | `ref2va` (`1/6` VAE, `0.15`) | `588` | `29.45 s` | `90.44` | `0.3189` | `+24.48` | `0.131 / 0.789` | `-13.98 dBFS` | `799.0 Hz` | `-34.39` | Step-0 VAE still retains second foreground mug and window script; clear English speech. |
| **`r2_sauers_vlm_only`** | `ref2va` (`0` VAE, `use_vae=False`) | `588` | `29.24 s` | `87.57` | `0.3091` | `+22.57` | `0.111 / 0.821` | `-13.98 dBFS` | `789.2 Hz` | `-33.85` | Clean single-mug warm cafe frame (`+22.6` `R−B`) driven purely by `Qwen3-VL` `tag=0` tokens (`10%` faster than `r0`). |
| `r3_noir_ref_ep100` | `ref2va` (`6/6` VAE) | `588` | `29.88 s` | `88.95` | **`0.2918`** | **`+18.24`** | `0.283 / 0.584` | `-13.98 dBFS` | `772.1 Hz` | `-34.57` | Cools cafe by **`-5.9` `R−B`** vs. `r0` into overcast slate daylight + pale cream shirt (`hist ∩ = 0.283`); clear English `<d>` line; window script on right pane. |
| `r4_noir_ref_rel033` | `ref2va` (`2/6` VAE, `0.33`) | `588` | `29.44 s` | `89.08` | `0.2898` | `+18.15` | `0.288 / 0.582` | `-13.98 dBFS` | `762.7 Hz` | `-34.42` | Matches `r3` cool slate palette (`+18.1` `R−B`) and clear English `<d>` line. |
| `r4b_noir_ref_rel015` | `ref2va` (`1/6` VAE, `0.15`) | `588` | `29.35 s` | `89.87` | `0.2918` | `+17.77` | `0.299 / 0.580` | `-13.98 dBFS` | `768.2 Hz` | `-33.47` | Coolest slate window light (`+17.8` `R−B`, `hist ∩ = 0.299`); faint window script remains from Step-0 VAE. |
| **`r5_noir_vlm_only`** | `ref2va` (`0` VAE, `use_vae=False`) | `588` | `29.29 s` | `90.86` | **`0.2902`** | **`+19.04`** | `0.292 / 0.579` | `-13.98 dBFS` | `786.1 Hz` | `-32.86` | **Door-1 sufficiency:** preserves the full cool overcast `noir` shift (`sat = 0.290`, `R−B = +19.0`, `hist ∩ = 0.292`) with **clean clear window glass (zero gibberish script)** and zero VAE cost. |

---

## 3. Reproducibility

```bash
set -a; . ./h3.env; set +a
COMFY="$(cd ../.. && pwd)"
CUDA_VISIBLE_DEVICES="" "$COMFY/.venv/bin/python" data/universal_transform_2026-12-01/run_platos_key_and_anchor_probes.py
"$COMFY/.venv/bin/python" data/universal_transform_2026-12-01/synthesize_vision_tower_talismans.py
"$COMFY/.venv/bin/python" data/universal_transform_2026-12-01/run_vision_tower_dit_ab.py
"$COMFY/.venv/bin/python" data/universal_transform_2026-12-01/build_universal_transform_boards.py --all
```
