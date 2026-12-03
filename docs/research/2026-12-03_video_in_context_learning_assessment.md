# Assessment of *Video models are in-context learners* (`arXiv:2611.40122v1`) & Project Page for MiniMax H3

- **Date:** 2026-12-03 (revised after peer code & design audit)
- **Verdict:** **Selective Non-Cover-First Adoption (2 Zero-GPU Utility Adoptions, 2 Redesigned Gated Probes, 1 Parked Behavioral Diagnostic; Cover CRN & Multi-`<Audio>` Cover ICL Declined).**
  - **Adopt directly when applicable (zero GPU risk):**
    1. **Panel statistical hygiene (App. B & E) for multi-query `bench/` sweeps:** Cousineau–Morey within-query clustered bootstrap CIs, IQM (25% trimmed mean) for unbounded metrics (`MAE`, `MSE`, dB) vs. empirical mean for `[0, 1]` scores (`IoU`, `AUROC`, `env_corr`), `e_clamped` survivorship-bias-free tracking error, and convention-aligned vs. unaligned error decomposition — applicable whenever a benchmark actually runs a multi-query / multi-seed panel (not 1-seed checks). Separately, local `1-in-4` seed variance ([`2026-12-02_cover_one_shot_per_window.md`](../../data/results/records/2026-12-02_cover_one_shot_per_window.md)) — consistent with Fig. 11 — motivates `N = 4` kill gates once a recipe passes preflight.
    2. **Project-page frontend A\|B comparison patterns (`script idx=1, 3`):** `synced-pair-split` (decode one side-by-side `pair.mp4` and blit left/right halves onto `<canvas>` for bit-exact frame sync at half the decoders) + `IntersectionObserver` (`80 ms` dwell) off-screen `<video>` auto-pause for [`director/static/js/ab_compare.js`](../../director/static/js/ab_compare.js), [`bench/blind_score_app.py`](../../bench/blind_score_app.py), and H3 Studio `app/`.
  - **Gated GPU probes (after active `encoder_lens.py` preflight & Stage A finish, in execution order):**
    3. **Probe 1 (Run FIRST — `< 2 min` GPU, strictly NON-cover undistilled `unet_fl2va` / `unet_ref2va`, `pdd_steps = 1`):** Known-answer **coarse-mismatch control** for Appendix D CRN flow-matching conditional likelihood scoring (`6` unguided NFEs, CFG=`1.0`, shared `eps_t`, `t ∈ {0.3..0.8}`, dual-shift inversion for audio, `17`-frame VAE split): true `U4` tail vs. another scene's tail ([`docs/next_steps.md#L102`](../next_steps.md#L102)), plus an H3-specific audio extrapolation (matched audio vs. known-offset shifted audio; App. D is video-only). Passing proves **coarse mismatch detection only** — ranking H3's own generated takes is a separate, harder problem vulnerable to mode-seeking ("plainest take") bias.
    4. **Probe 2 (Run SECOND — multi-query panel on the `ref2va` video reference path, `single_frame=True`):** The Door-1 vs. Door-1+2 ablation the paper's authors cannot run on closed APIs. Uses [`MiniMaxH3AppendRefImage`](../../reference_conditioning.py)`(use_vae=...)` -> `MiniMaxH3ReferenceConditioning(single_frame=True)` (as shipped in `workflows/image/h3_pika_image_edit_api.json`) or its split-cached counterpart [`MiniMaxH3EncodeReferences`](../../reference_encode.py)`(single_frame=True)` + `MiniMaxH3PromptOnReferences` (NOT `MiniMax-H3-Image`, whose [`MiniMaxH3EncodeImageReferences`](../../reference_encode.py)`(use_vae=...)` is global and would also strip the query picture's VAE latent) so the **query stays on both doors (`use_vae=True`)** while only the **example card(s)** toggle `use_vae=False` (Qwen Door 1 only) vs. `use_vae=True` (Door 1 + Door 2). Tested across a multi-query panel (`8–16` queries) on **`Chromatic scramble v1`** (computable pixel error anchored by **two** reference points: the unmodified no-op error *and* the ground-truth target's **VAE round-trip floor**), contrasting valid **`[Input | Output]`** against a **mismatched-input control `[Wrong-Input | Same-Output]`** to separate true rule induction from output-only style transfer. *(Note: Qwen always sees every picture at `reference_conditioning.py:676`, so existing nodes cannot isolate Door 2 alone; `encoder_lens.py` / `h3_lens.py` is text-only and unrelated.)*
  - **Parked (behavioral diagnostic only):** Site `#archive` *anorthoscopic slit* & *dot kinetogram* — purely behavioral unless H3 first passes them at baseline **and** they are paired with causal head interventions on `17n`-lattice (`B03 H29` / `B01 H16` / `B10 H18`) or `B26 H37` ([`docs/self_attention.md`](../self_attention.md)).
  - **Declined / non-starters on local H3:** **CRN likelihood scoring for music covers** (reranking cannot raise a capability ceiling when even rank `#1` isn't great, and H3's own prior strongly prefers cloning `<Audio 1>` — `arm3` `r = +0.8885` in [`docs/cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md)); **paired audio-analogy / competing multi-`<Audio>` `(S1)` cover ICL** (`15.0 s` budget collision + [`AGENTS.md`](../../AGENTS.md) single-`(S1)`-reference rule); `k = 4..10` multi-video V2V ICL or `2×3` spatial video grids on 24 GB VRAM; replacing local perception specialists (`MoGe-2`, `SAM 3.1`, `Sapiens2`, `SAM 3D Body`) with video ICL; neon-yellow pixel-inpainting placeholders where H3 has native latent masks; and CRN likelihood scoring on PDD-distilled 6-step checkpoints or `64×64` canvases.
- **Primary sources reviewed:**
  - Paper PDF: Hochlehnert, Wiedemer, Hayes, Kipf, Kim, & Geirhos, *"Video models are in-context learners"*, `arXiv:2611.40122v1` (2026-11-29, 44 pp., Google DeepMind; includes `Fig. 9` in App. E.7 p. 37).
  - Project page: `https://video-in-context-learning.github.io/` (inspected live via Chrome DevTools on `2026-12-03`, covering website-only qualitative demos, interactive Table 1 prompt explorer, single-query `#scaling` Best-of-N visual grid, `#archive` space/time integration demos, and frontend JS patterns).
  - Local codebase & silicon records: `comfy/ldm/minimax/model.py`, `comfy/model_sampling.py`, [`reference_conditioning.py`](../../reference_conditioning.py), [`reference_encode.py`](../../reference_encode.py), [`workflows/h3_config.py`](../../workflows/h3_config.py), [`docs/core/h3_references.md`](../core/h3_references.md), [`docs/image/h3_image_editing.md`](../image/h3_image_editing.md), [`docs/cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md), [`docs/universal_transformation_engine.md`](../universal_transformation_engine.md), [`docs/self_attention.md`](../self_attention.md), [`docs/self_steering.md`](../self_steering.md), [`docs/ops/eval_comparison.md`](../ops/eval_comparison.md), [`data/results/records/2026-12-02_dual_channel_cover_unfreeze.md`](../../data/results/records/2026-12-02_dual_channel_cover_unfreeze.md), and [`data/results/records/2026-12-02_cover_one_shot_per_window.md`](../../data/results/records/2026-12-02_cover_one_shot_per_window.md).
- **Evidence discipline:** All benchmark metrics in Sections 1–2 are **reported by the paper or observed on the project page** (never re-measured here); all H3 architecture statements in Sections 3–4 are **read from source** or cite their dated **measured** silicon record; all proposed H3 experiments in Section 5 are **unmeasured / staged**. Closed-model behavior on Omni 1.1 / Seedance 2.5 never explains a mechanism in H3 — it only motivates falsifiable hypotheses.

---

## 0. At-a-Glance Disposition Matrix

| Mechanism / Finding | Origin | H3 Fit | Disposition |
|---|---|---|---|
| **Panel statistical hygiene (Cousineau–Morey clustered CIs, IQM vs. mean, `e_clamped`, aligned vs. unaligned split)** | Paper App. B & E (pp. 20–22, 28–30) | **High for real multi-query/multi-seed panels** (complements [`docs/ops/eval_comparison.md`](../ops/eval_comparison.md)); N/A on 1-seed spot checks | **Adopt directly (zero GPU)** whenever running multi-query `bench/` panels |
| **Single-video `<canvas>` A\|B wipe (`synced-pair-split`) & viewport `<video>` auto-pause (`80 ms` dwell)** | Site inline JS (`script idx=1, 3`) | **High (UI)** — bit-exact sync at half the decoders & lower Chrome GPU pressure | **Adopt directly (zero GPU)** in [`director/static/js/ab_compare.js`](../../director/static/js/ab_compare.js), [`bench/blind_score_app.py`](../../bench/blind_score_app.py), & H3 Studio `app/` |
| **Flow-matching conditional likelihood scoring with CRN — known-answer NON-cover control** | Paper Sec. 3 (p. 5), App. D (pp. 23–24, `Wan 2.1`, video-only) | **Test as coarse-mismatch detector first** (`U4` tail & extrapolated speech/foley offset); ranking H3's own takes risks mode-seeking ("plainest take") bias; **Declined for music covers** (`<Audio 1>` cloning bias) | **Gated Probe 1 (Run FIRST, `< 2 min` GPU):** known-answer control on undistilled `unet_fl2va` / `unet_ref2va` (`pdd_steps = 1`) |
| **Visual ICL (`Chromatic scramble v1`) & `Door 1` vs. `Door 1 + Door 2` split** | Paper Table 1, Sec. 3–4, Sec. 6; Site `#design-space` | **High scientific leverage on `ref2va` (`single_frame=True`)** — [`MiniMaxH3AppendRefImage`](../../reference_conditioning.py)`(use_vae=...)` keeps the query on both doors while toggling only example cards; cannot be done per-picture on `MiniMax-H3-Image`; must contrast `[In \| Out]` vs. `[Wrong-In \| Same-Out]` across a multi-query panel | **Gated Probe 2 (Run SECOND, multi-query panel):** `8–16` queries on `ref2va` (`single_frame=True`), `Chromatic scramble v1` exact pixel error |
| **Superadditive ICL × Best-of-N scaling & single-query `#scaling` grid (`2.1%` vs. `60.9%`)** | Paper Sec. 5, Fig. 4, 11–12; Site `#scaling` grid | **Caveated analogy** — `#scaling` is 10 draws on 1 query at `k = 10` (does not justify `Scout 4×` as universal practice by itself); consistent with our own `1-in-4` cover variance in [`2026-12-02_cover_one_shot_per_window.md`](../../data/results/records/2026-12-02_cover_one_shot_per_window.md) | **Use `N = 4` kill gates** when checking whether a clean recipe hits a capability ceiling |
| **Asymmetric cross-style transfer (`Fig. 9`) & U-shaped cross-example interference** | Paper Sec. 3–4, App. E.7 Fig. 9 (p. 37) | **Consistent analogy, NOT mechanistic proof** — consistent with grey-plate [`sprite_trajectory.py`](../../sprite_trajectory.py) & stripped vocal guides; pre-stylizing reference stills via `MiniMax-H3-Image` is an **untested hypothesis** | **Keep as prompting hypothesis** (do not overclaim as H3 law) |
| **Space/time integration tasks (*anorthoscopic slit* & *dot kinetogram*)** | Site `#archive` only (absent from PDF) | **Behavioral only** — becomes causal only if H3 passes baseline AND paired with `17n`-lattice / `B26 H37` head interventions | **Parked (optional behavioral diagnostic)** |
| **CRN likelihood for music covers; paired/multi-`<Audio>` `(S1)` cover ICL; `k = 4..10` V2V ICL & `2×3` spatial video grids; perception via ICL; neon-yellow placeholders; PDD / `64×64` CRN** | Paper Table 1, Sec. 4, App. D + local cover records | **Poor / Redundant / Wrong objective** — `<Audio 1>` cloning bias (`r = +0.8885`), `15.0 s` + single-`(S1)` rule, 24 GB VRAM ceiling, spatial grid collapse (`+39.7/+48.2`), superior local specialists, native latent masks, discrete PDD heads | **Declined** |

---

## 1. Findings from the Paper (`arXiv:2611.40122v1`)

### 1.1 Premise, Models, and Three Headline Claims

The paper argues that frontier generative video models follow NLP's three-stage arc — task-specific fine-tuning (GPT-1) → zero-shot prompting (GPT-2 / Veo 3) → **few-shot in-context learning (ICL)** (GPT-3) — with **zero weight updates, adapters, or architectural changes**, adopting Lampinen et al.'s definition of ICL: *"adaptation to properties within a context, yielding lower loss"* (Sec. 1–2, pp. 1–2).

- **Evaluated frontier APIs (App. A, p. 20):** **Gemini Omni 1.1** (Google Cloud Vertex AI, Video Arena reported cost `~$9.64/min`) and **Seedance 2.5** (Replicate API, billed `$58.06/min`, Video Arena `$40.82/min`), both evaluated at `720p` (`1280×720` for 16:9) and `24 fps` during Oct–Nov 2026. Seedance 2.5's editing API requires `>= 4 s` inputs (shorter queries are freeze-padded on their final frame and trimmed before scoring).
- **Evaluated open-weight model (App. D, pp. 5, 23–24):** **Wan 2.1 (`Wan2.1-T2V-1.3B`, Apache 2.0)** for conditional video likelihood scoring.
- **Three main findings (p. 2):**
  1. **Format generality:** One-shot and few-shot in-context examples reduce error over zero-shot across 30+ spatiotemporal prompt formats (Sec. 3).
  2. **Task generality:** Both Omni 1.1 and Seedance 2.5 infer patterns across computer vision and visual reasoning benchmarks (Sec. 4).
  3. **Superadditive test-time scaling:** On a controlled out-of-distribution task, ICL and Best-of-N sampling interact superadditively — more examples steepen the Best-of-N scaling exponent (Sec. 5).

### 1.2 Controlled Anti-Memorization Tasks (`Chromatic scramble v1–v3`, Sec. 2 & E.1, Figs. 1B, 5, 6)

To rule out pretraining familiarity, the authors construct three synthetic per-pixel RGB channel permutations/shifts absent from natural video (`r, g, b ∈ {0, ..., 255}`):

- **`Chromatic scramble v1` (Eq. 1 / Eq. 6):** `r_new = 255 - b`, `g_new = g`, `b_new = (r + 128) mod 256`.
- **`Chromatic scramble v2` (Eq. 7):** `r_new = r`, `g_new = (b + 128) mod 256`, `b_new = 255 - g`.
- **`Chromatic scramble v3` (Eq. 8):** `r_new = (g + 128) mod 256`, `g_new = 255 - r`, `b_new = b`.
- **In-distribution controls (Eq. 9–11):** PIL `Brightness(2.0)`, `Solarize(threshold=80)`, and `Greyscale`.
- **Datasets:** 50 people-free OpenImages nature stills (`1280×720`, presented as static 4 s / 1 s videos for I2I) and 50 DAVIS 2017 clips (`1280×720`, 24 frames / 1 s for V2V), with `k` examples sampled without replacement from the other 49 scenes.
- **Key scaling results on Omni 1.1 (`separate–separate–editing`, Fig. 1B & Fig. 6, p. 27):**
  - The text prompt states the exact mathematical rule identically across all `k ∈ {0, ..., 10}` (`Seconds 0-2: nothing changes. Seconds 3-4: Edit the video as follows: ...`).
  - At `k = 0`, all three chromatic scrambles sit near the `100%` no-op (identity) baseline.
  - Adding examples yields clear power-law error reduction on `v1` (`-5.9%` per `2×` shots, `R² = 0.86`, `p < 0.001`) and `v2` (`-6.6%` per `2×` shots, `R² = 0.58`, `p < 0.001`), milder downward trends on `Brightness` (`-3.2%`, `p = 0.083`), `Solarize` (`-3.2%`, `p = 0.109`), and `v3` (`-1.1%`, `p = 0.194`), and a flat control on `Greyscale` (`-0.7%`, `R² = 0.04`, `p = 0.717`, already low error at 0-shot).

### 1.3 Spatiotemporal Prompt Design Space (Sec. 3, Table 1, App. C, pp. 3–5, 22–23)

Every prompt uses a programmatic **three-paragraph template**: (i) media tags and spatiotemporal layout of examples and query, (ii) target file, spatial cell, or time slice to modify, and (iii) fixed task description. The sweep evaluates **32 feasible formats** across 3 orthogonal axes (`50` queries × `2` attempts per shot count on `Chromatic scramble v1`, evaluated at a common downscaled `316×178` resolution for fairness):

1. **Interaction mode:** `editing` (edit query in-place), `inpainting` (fill a solid neon-yellow target slot placed next to or after the query), `extension` (append a new segment), `generation` (generate from scratch).
2. **Across-example packing:** `separate` (individual `@imageN`/`@videoN` files), `spatial` (`1×2`, `2×2`, `2×3` grid on a fixed `1280×720` canvas with query in bottom-right), `temporal` (concatenated sequence with query last).
3. **Within-example packing:** `output-only` (solution only), `separate` (two files `input -> solution`), `spatial` (side-by-side `[input | solution]`), `temporal` (sequential `[input -> solution]`).

**Key quantitative takeaways from Table 1 (percentage-point error vs. `100%` no-op baseline, Omni 1.1):**

- **I2I (Table 1A):** 0-shot fails across almost all formats (`+2.9` to `+3.9` on editing). **1-shot beats 0-shot in `31/32` formats**, and **4-shot improves further over 1-shot in `28/32` formats**. Passing examples as **separate files** wins decisively across modes:
  - `separate–output-only–inpainting`: `+1.1` (0-shot) → `-10.9` (1-shot) → **`-22.0`** (4-shot)
  - `separate–temporal–extension`: `-1.2` → `-11.1` → **`-21.1`**
  - `separate–spatial–inpainting`: `+3.8` → `-9.8` → **`-20.8`**
  - `separate–separate–generation`: `-2.3` → `-12.6` → **`-19.1`**
  - `separate–separate–editing`: `+3.9` → `-13.4` → **`-18.7`**
  - `separate–spatial–editing`: `+3.1` → `-12.2` → **`-18.2`**
- **V2V (Table 1B):** Harder because transforms must stay consistent across 24 frames, with **`editing`** the most robust mode (`4-shot` beats `1-shot` in `20/32` formats):
  - Best 4-shot V2V formats: `spatial–temporal–editing` (**`-12.7`**), `separate–spatial–editing` (**`-12.1`**, vs. only `-2.1` for `separate–separate–editing`), `temporal–output-only–inpainting` (**`-11.3`**), `temporal–separate–extension` (**`-10.6`**), `separate–temporal–extension` (**`-10.3`**).
  - Best 1-shot V2V format: `temporal–output-only–generation` (**`-14.6`** at 1-shot, rebounding to `-8.4` at 4-shot).
  - **Catastrophic failure mode:** Spatial grid + V2V inpainting blows up (`spatial–spatial–inpainting` **`+39.7`**, `spatial–temporal–inpainting` **`+48.2`** at 4-shot) because tiling `k + 1` videos into a fixed 720p canvas shrinks each cell's pixel/latent token budget and induces severe cross-example scene mixing.
- **Task recognition vs. task learning (pp. 5, 7):** Remarkably, a single **`output-only` example** (`k = 1`) captures much of the gain of a full `input -> output` pair (e.g., `-10.6` vs. `-13.4` on I2I editing; `-3.1` vs. `-0.8` on V2V editing), mirroring LLM *task recognition* (grounding output distribution/conventions). Gradual improvement across `k = 1..5+` on novel rules reflects *task learning*, capped by **U-shaped interference** when models blend layouts/dynamics across too many references.

### 1.4 Four Computer Vision & Four Visual Reasoning Tasks (Sec. 4, Figs. 2–3, Tables 2–3, App. E.2–E.9)

| Task | Dataset & Modality | Prompt Format (Table 3) | Metric | Omni 1.1 Scaling (`k = 0..5`) | Seedance 2.5 Scaling (`k = 0..5`) | Dedicated Specialist Reference |
|---|---|---|---|---|---|---|
| **A. Surface normals** | MPI Sintel (23 clips, V2V) | `separate–output-only–editing` | Mean angular error (% no-op) + Kabsch rotation-aligned | Sharp `0→1` drop + `-2.6% / 2×` (`R²=0.90, p=0.012`); aligned `55.3°→47.0°` at `k=1` then flat (`46.1°` at `k=5`) | Large `0→1` drop + `-10.4% / 2×` (`R²=0.94, p<0.001`); aligned `60.9°→49.3°` (`p=0.009`) | DSINE / fine-tuned priors: `~13°–25°` |
| **B. Monocular depth** | MPI Sintel (23 clips, Viridis, V2V) | `separate–output-only–editing` | Scale/shift-aligned AbsRel (% no-op) | Small `0→1` drop; flat `k≥1` (`+0.2% / 2×, p=0.910`) | Small `0→1` drop; mild uptick (`+1.4% / 2×, p=0.279`) | Depth Anything / Marigold: `0.09–0.25` AbsRel |
| **C. Human pose** | EMDB 1 (85 clips, 12 purple circles, V2V) | `separate–spatial–inpainting` (`[clip \| neon-yellow]`) | Clamped mean joint error `e_clamped` (% no-op) + PCK@0.1 | Sharp `0→1` drop + `-7.9% / 2×` (`p=0.077`); `1-PCK@0.1: 0.62→0.49` | Face-blurred for API safety filter (`449/510` unblurred rejected); huge `0→1` drop + `-19.3% / 2×` (`p=0.003`) | ViTPose / THFM: `<0.10` (`>90%` PCK@0.1) |
| **D. Video object seg.** | DAVIS 2017 val (V2V, `k ∈ {0, 1}`) | `separate–output-only–editing` (1st-frame mask ref) | `1 - J&F` (% no-op) | `-25.5%` (`p<0.001`); raw `83.2% → 61.8%` (beats 1st-frame copy `77.3%`) | `-40.6%` (`p<0.001`); raw `83.5% → 50.8%` (beats Omni 1.1) | Cutie / SAM 2: `~9%–11%` |
| **E. Maze solving** | `9×9` photoreal hedge mazes (50 splits, I2V) | `spatial–output-only–editing` (`1×1..2×3` grid) | `1 - Path IoU` | `-4.8% / 2×` (`p=0.069`, significant vs. 0-shot at `k=5`); `5×5` & `7×7` also minimize at `k>0` (Fig. 7) | Rebounds `+4.7% / 2×` (`p=0.198`) after `k=1` dip (U-shaped interference) | — |
| **F. Physical sim.** | VPCT-blender (`pymunk` 24 fps, 97 scenes, I2V) | `spatial–output-only–editing` | Container classification error | Strong `0→1→2` drop (`~35%→~15%`), then U-shaped rebound at `k=3..5` (`-7.1% / 2×, p=0.284`) | Slight dip at `k=3`, noisy (`-2.6% / 2×, p=0.598`) | — |
| **G. Visual reasoning** | VBVR-Pro (50 tasks, 250 queries, I2V) | Omni: `separate–output-only–inpainting` (`1s query + 2s yellow`); Seedance: `editing` | `1 - task score` (ungated; Fig. 10 adds consistency-gated) | Mild `-2.8% / 2×` (`p=0.044`), CIs still overlap 0-shot at `k=5` | Mild `-2.2% / 2×` (`p=0.270`) | — |
| **H. Cellular automata** | 5 synthetic 2D binary rules (`9×16`, 7 steps × 6f, I2V) | `separate–output-only–editing` | Mean step-wise `1 - IoU` (no-op `0.840`) | Sharp `0→1` drop + `-1.7% / 2×` (`p=0.044`) even with exact rule in prompt | Sharp `0→1` drop, then U-shaped rebound `+1.7% / 2×` (`p=0.040`) | — |

**Critical cross-style finding — Realism Bias & Asymmetric Style Bleed (Sec. 4, App. E.7, Fig. 9, p. 37):**
- Video models exhibit a strong **realism bias**: rendering 2D mazes as photorealistic top-down hedge mazes and VPCT sketches as Blender wooden-plank / glass-bowl scenes substantially helps reasoning.
- Crossing example style vs. query style on VPCT (`Fig. 9`) reveals a stark asymmetry:
  - **Sketch examples → Blender queries:** **reduces error sharply** even at `k = 1` (stronger 1-shot drop than Blender examples!).
  - **Blender examples → Sketch queries:** **destroys accuracy (`+55.2%` error per `2×` shots, `R² = 0.94`, `p < 0.001`)** because photorealistic examples pull Omni 1.1 into rendering Blender aesthetics (including red balls) instead of the target white-on-black sketch style.

### 1.5 Superadditive Scaling: ICL × Best-of-N (Sec. 5, Figs. 4, 11, 12, App. F, pp. 8–9, 42–44)

Evaluating **oracle Best-of-N** (`N ∈ {1, ..., 10}` attempts across `50` queries, `5.5K` videos / `~$3K` per Omni dataset and `2K` videos / `~$8K` for Seedance at `k ∈ {0, 1, 5, 10}`):

- **Superadditive interaction:** Power-law fits of error vs. `N` become **steeper** (more negative exponent) as shot count `k` increases — on Omni 1.1 `Chromatic scramble v1`, the Best-of-N exponent sharpens from roughly **`-0.10` (`k = 0`) → `-0.19` (`k = 1`) → `-0.34` (`k = 10`)** (`Fig. 4`, right).
- **Heatmap extremes (`Fig. 12`, p. 44):**
  - *Omni 1.1 (`v1`):* `0-shot` `N = 1 → 10` moves only `101.5% → 81.0%`; `1-shot` moves `83.1% → 53.6%`; `5-shot` moves `68.8% → 36.2%`; `10-shot` moves `68.7% → 31.5%`.
  - *Seedance 2.5 (`v1`):* `0-shot` `N = 1 → 10` moves `104.9% → 89.6%`; `1-shot` moves `69.9% → 40.0%`; `5-shot` moves `58.2% → 26.7%`; `10-shot` moves `58.0% → 26.0%`.
  - *Omni 1.1 (`v2`):* `0-shot` `94.1% → 76.0%` vs. `6-shot` `68.6% → 33.2%`.
- **Rank-statistics explanation (`Fig. 11`, right column, p. 43):** Across all 3 experiments, the error of the **worst attempt (rank 10/10)** stays roughly constant near `90%–100%` across shot counts, whereas the **best attempts (ranks 1–3)** drop sharply with `k`. More in-context examples therefore widen the productive tail that Best-of-N selection harvests.

### 1.6 Open-Weight Video Likelihood Scoring (`Wan 2.1`, Sec. 3 p. 5, App. D pp. 23–24)

Demonstrating a non-sampling form of ICL on open-weight `Wan2.1-T2V-1.3B`:
1. Resize prefix `X` (last 8 frames) and candidate continuation `Y` (first 8 frames) to `r × r` (`64 × 64` px) and encode `[X || Y]` through the 3D Causal VAE: `Z = [Z_prefix || Z_cont]` (Eq. 3; causal convolutions keep `Z_prefix` independent of `Y`).
2. Hold `Z_prefix` clean and diffuse only `Z_cont` to flow timestep `t ∈ (0, 1)` with Gaussian `eps ~ N(0, I)`:
   $$\tilde{Z} = \big[Z_{\text{prefix}} \;\|\; t Z_{\text{cont}} + (1 - t)\epsilon\big], \qquad u^* = \epsilon - Z_{\text{cont}} \qquad \text{(Eq. 4)}$$
3. Pass a single scalar `t`, zero text embedding, and no CFG; score negative velocity prediction MSE over continuation tokens `Omega_cont` averaged across `T = {0.3, 0.4, 0.5, 0.6, 0.7, 0.8}`:
   $$S(Y \mid X) = -\frac{1}{|\mathcal{T}|\,|\Omega_{\text{cont}}|} \sum_{t \in \mathcal{T}} \big\|\hat{u}_\theta(\tilde{Z}_t, t)_{\text{cont}} - u^*_t\big\|_2^2 \qquad \text{(Eq. 5)}$$
4. **Common Random Numbers (CRN):** Draw **one shared noise tensor `eps_t`** per timestep `t ∈ T` and reuse it across all `K` competing candidates `{Y_1, ..., Y_K}` to cancel Monte Carlo variance in score differences.
5. **Result:** On 198 Physics-IQ scenarios where the exact same physical event is filmed from three matched-timing camera viewpoints (`perspective-left`, `perspective-center`, `perspective-right`), Wan 2.1 scored **`99.49%` (`197/198`, `p < 0.001` vs. `1/3` chance)**.

### 1.7 Statistical & Evaluation Methodology (App. B & E, pp. 20–22, 28–30)

- **Identity (no-op) normalization:** Normalize raw per-scene errors by scoring the unmodified query input (`100%`) so disparate scenes share one scale.
- **IQM vs. Empirical Mean:** Use **25% symmetric trimmed Interquartile Mean (IQM)** for unbounded errors (`MSE`, angular error, `AbsRel`, `e_clamped`) to resist catastrophic single-seed failures and lucky outliers; use **empirical mean** for `[0, 1]`-bounded metrics (`IoU`, `J&F`, binary accuracy) where IQM experiences discrete jumps near bounds.
- **Within-query clustered bootstrap CIs with Cousineau–Morey centering (`9,999` resamples):** Resample the `N` queries jointly across all `C` arms/shot counts, center each replicate's deviation around its cross-arm mean `d_bar`, and apply the `sqrt(C / (C - 1))` small-`C` correction so error bars capture within-scene arm uncertainty rather than between-scene variance.
- **Survivorship-bias-free clamped tracking (`e_clamped`, Eq. 12, p. 30):** Match detections via Hungarian bipartite assignment and assign any unmatched ground-truth keypoint the frame diagonal `d_max`, preventing models from gaming average localization error by dropping hard joints.
- **Convention-aligned vs. unaligned error decomposition (`App. E.2`, pp. 28–29):** Solving closed-form Kabsch `SO(3)` rotation alignment on surface normals proved that Omni 1.1's `0→1` jump mostly resolved the RGB coordinate convention (*task recognition*, flat thereafter `47.0° → 46.1°`), whereas Seedance 2.5 improved underlying geometry across `k = 1..5` (`60.9° → 49.3°`, `p = 0.009`).

---

## 2. Findings Unique to the Project Page (`video-in-context-learning.github.io`, Inspected `2026-12-03`)

Inspecting the live companion site via Chrome DevTools surfaced **five substantial elements absent from `arXiv:2611.40122v1`**:

### 2.1 Minimalist Schematic & Cross-Species / Physical 1-Shot Demos (`#qualitative-examples`)

Four website-only perception demos show that 1-shot references need not resemble the target subject at all — and can even be **pure flat icons** or **different species**:

| Demo (`assets/one-shot/perception/...`) | What `@reference.png` Actually Shows | Query Video | Observed Generated Output |
|---|---|---|---|
| **Tracking: centipede (cross-species)** | **Two lab mice** on white paper with colored spine/body keypoint chains | Two giant centipedes crawling in a terrarium | Generalizes per-animal colored keypoint chains (magenta & lime) onto **every leg** of both centipedes |
| **Pose estimation: skater & chimera (cross-species)** | **Pure flat schematic stick-figure icon** on a solid white background (maroon for skater; cyan for chimera — no photo) | Ice figure skater; underwater crab-legged fish chimera | Maps the maroon stick figure onto the skater, and generalizes the **cyan human stick figure** onto the chimera's fish spine, fin, and multi-jointed crab legs |
| **Hand tracking (cross-species)** | **Human hands** with blue joint dots and white connecting wireframe bones | Swimming/walking **platypus** | Transfers the blue-dot/white-bone wireframe layout onto the **platypus's webbed feet** |
| **Thermal infrared simulation** | Woman holding a steaming white-hot mug with a **vertical `20°C–90°C` Celsius scale bar** on the right edge | Pouring hot coffee from a glass carafe into a ceramic mug (`0:05`) | Transfers **both** the exact right-edge `20°C–80°C` legend bar and physical thermal semantics: white-hot coffee stream & rising steam, warm orange mug wall, cooler reddish-purple handle, dark indigo room |

### 2.2 Exact Visual Symmetry of `Separate · spatial · Editing` (`#design-space`)

Hovering inside the interactive Table 1 explorer reveals a layout detail easy to miss in the PDF: for V2V's strongest separate-file editing format (`Separate · spatial · Editing`, `-12.1 pp` vs. no-op, vs. only `-2.1 pp` for `Separate · separate · Editing`), **the query `@video0` is also packed side-by-side as `[Query | Copy of Query]`**, mirroring the `[Input | Output]` layout of `@video1..@video4`:

> *"Here are side-by-side `[input | solution]` examples: `@video1`, `@video2`, `@video3`, `@video4`. In `@video0`, the left part shows the query input, and the right part is currently a copy of the query input. Edit only the right part of `@video0`, replacing it with the solution for the query input on its left."*

Matching spatial symmetry between example cards and the query canvas gave a `~6×` larger V2V improvement than unaligned separate files.

### 2.3 Bimodal *"Snap vs. Identity No-Op"* Single-Query Proof (`#scaling`)

The website displays actual rendered thumbnails for **Worst (`rank #10/10`) vs. Best (`rank #1/10`)** on a single `Chromatic scramble v1` mountain-pine landscape across `k ∈ {0, 1, 5, 10}`:

| Rank (out of 10 attempts) | `k = 0` | `k = 1` | `k = 5` | `k = 10` | Visual Behavior |
|---|---:|---:|---:|---:|---|
| **Best (`#1/10`)** | `70.9%` | `6.1%` | `2.4%` | **`2.1%`** | Snaps onto the rule at `k = 1` and becomes visually indistinguishable from ground truth by `k = 5..10` |
| **Worst (`#10/10`)** | `118.0%` | `46.0%` | `38.3%` | **`60.9%`** | Even at `k = 10`, visually drops the transformation and falls back to a near-unmodified identity no-op (green trees, pale sky) |

This shows that failed ICL seeds are largely **bimodal rule-drop failures** rather than subtle blur, which directly favors cheap early-step seed pruning.

### 2.4 Space/Time Integration Demos (`#archive`, Absent from the PDF)

Two non-ICL demos at the bottom of the site isolate pure spatiotemporal integration:
1. **Anorthoscopic (split) perception (`space-time/anorthoscopic-perception`, `10 s`):** A winged tiger-elephant chimera moves behind a narrow vertical black slit so **no single frame ever reveals the whole creature**. Prompted *"Edit the video to remove the black areas."*, the model accumulates visual parts over time and reconstructs the complete, coherent 3D creature in a bright studio.
2. **Perceiving hidden patterns: dot kinetogram (`space-time/dot-kinetogram`, `10 s`):** Random white dots on a black field (zero visible contour in any individual frame). Prompted *"After 2s, identify the edges of the hidden shape, these edges define where the dots are moving in different directions. They form a single shape that you should highlight."*, the model draws a crisp glowing cyan inverted triangle directly on the optical-flow boundary.

### 2.5 Frontend Media Engineering Patterns (`script idx=1, 3`)

Two practical UI patterns observed in the site's inline JavaScript:
- **`synced-pair-split`:** Every A\|B comparison wipe decodes a **single side-by-side `pair.mp4`** and blits left/right halves onto a `<canvas>` — guaranteeing bit-exact frame sync with zero dual-`<video>` playback drift and half the hardware video decoders.
- **`Shared Media Lifecycle & Viewport Auto-Pause Manager`:** An `IntersectionObserver` with `80 ms` dwell auto-pauses off-screen `<video>` tags and releases replaced decoders so dozens of embedded clips do not stall Chrome's compositor.

---

## 3. Architectural Mapping & Concrete Applications to `ComfyUI-h3-explorations`

### 3.1 Direct Adoption A (Zero GPU): Multi-Query `bench/` Statistical Hygiene & Local Multi-Seed Scope

Two zero-GPU evaluation habits transfer where they fit:

1. **Four quantitative `bench/` upgrades — for real multi-query / multi-seed panels only (App. B & E, complementing [`docs/ops/eval_comparison.md`](../ops/eval_comparison.md)):**
   - **Within-query clustered bootstrap CIs with Cousineau–Morey centering** when comparing `C` arms across the same `N` scenes/prompts, eliminating between-scene baseline variance. *(Not applicable to 1-seed / few-arm spot checks.)*
   - **IQM (25% trimmed mean)** for unbounded per-seed metrics (`MAE`, `MSE`, dB deltas, `F0`) and **empirical mean** for `[0, 1]`-bounded scores (`IoU`, `AUROC`, `env_corr`, pass rates).
   - **Survivorship-bias-free clamped error (`e_clamped`)** whenever evaluating keypoint, mask, or voiced-frame trackers so missed frames/joints cannot artificially deflate error.
   - **Convention-aligned vs. unaligned error pairs** (analogous to Kabsch-aligned normals) to separate global convention/key fixes from underlying quality gains.
2. **Scoped multi-seed kill gates (motivated by local variance, not over-extrapolated from `#scaling`):**
   - **Caveat on `#scaling`:** The site's `2.1%` vs. `60.9%` grid is `#1/10` vs. `#10/10` on a **single mountain-pine query at `k = 10` examples**, and Fig. 11 covers synthetic chromatic-scramble ICL on closed APIs — neither justifies making H3 Studio's `Scout 4×` (`app/web/src/components/ComposePane.tsx`, `SCOUT_2STEP_SIGMAS = '1.0, 0.972973, 0.0'` in `app/web/src/takeSummary.ts`) universal standing practice by itself.
   - **Where `N = 4` kill gates earn their keep locally:** Our own `2026-12-02` cover record showed `kurt_espresso_raw_243f` was `1` usable draw in `4` (`s11`/`s22`/`s33` were gibberish or off-key; [`data/results/records/2026-12-02_cover_one_shot_per_window.md`](../../data/results/records/2026-12-02_cover_one_shot_per_window.md), owner verdict: *"they all suck, just some worse than others"*), and all `7` dual-channel arms in [`data/results/records/2026-12-02_dual_channel_cover_unfreeze.md`](../../data/results/records/2026-12-02_dual_channel_cover_unfreeze.md) ran at one seed (`420242`). Once a clean recipe passes preflight, running `N = 4` seeds (reusing cached [`reference_encode.py`](../../reference_encode.py) `MiniMaxH3EncodeReferences` when applicable) separates bimodal seed variance from H3's pretrained capability ceiling rather than endlessly tuning single-seed prompt wording.

### 3.2 Direct Adoption B (Zero GPU): Single-Video `<canvas>` A\|B Wipe & Viewport Auto-Pause

From the project page's inline JS (`script idx=1, 3`), adopt two zero-risk frontend patterns in [`director/static/js/ab_compare.js`](../../director/static/js/ab_compare.js), [`bench/blind_score_app.py`](../../bench/blind_score_app.py), and H3 Studio `app/`:
- **`synced-pair-split`:** Decode a single side-by-side `pair.mp4` and blit left/right halves onto a `<canvas>` — eliminating dual-`<video>` playback drift while halving hardware video decoder slots.
- **`IntersectionObserver` (`80 ms` dwell) auto-pause:** Automatically pause off-screen `<video>` tags and release replaced decoders so multi-take review boards do not stall Chrome's compositor.

### 3.3 Gated Probe 1 (Run FIRST): Known-Answer Non-Cover CRN Likelihood Control (`U4` & Audio-Offset Extrapolation)

Checking ComfyUI's MiniMax H3 implementation directly confirms that **MiniMax H3 matches Wan 2.1's flow-matching objective bit-for-bit — and removes Wan's scalar-`t` mismatch** (*read from source*):

1. **Exact velocity-sign match:** `comfy/model_sampling.py::CONST` defines `x_sigma = sigma * noise + (1 - sigma) * x_0` (`noise_scaling`) and `x0_hat = x_sigma - model_output * sigma` (`calculate_denoised`), so `model_output` predicts `u* = noise - x_0` with `t = 1 - sigma`. `comfy/ldm/minimax/model.py::MiniMaxH3Model._forward` computes `t_v = 1.0 - sigma_v`, `t_a = 1.0 - time_shift_sigma(sigma_v, shift_v, shift_a)`, and returns `[-video_out, -audio_out]`.
2. **Native per-row clean timesteps (no scalar-`t` mismatch):** Whereas Wan 2.1 fed one noisy scalar `t` to both clean prefix and diffused continuation tokens, `MiniMaxH3Model._forward` natively pins `cond` / `ref_img` at `comfy/ldm/minimax/model.py::VISUAL_COND_TIMESTEP` (`0.999`), `cond_audio` / `ref_audio` at `comfy/ldm/minimax/model.py::AUDIO_COND_TIMESTEP` (`1.0`), and per-row masked tokens at `1 - m * sigma` via `denoise_mask` / `audio_denoise_mask`.
3. **Clean VAE boundaries for prefix/candidate scoring:** Because H3's Video VAE encodes independent `17`-frame causal clips (`0, 17, 34, ...` carry zero cross-clip memory; [`docs/core/h3_frame_rules.md`](../core/h3_frame_rules.md)), splitting prefix `X` and candidate `Y_k` on a `17`-frame boundary allows encoding `X` once and each `Y_k` independently with zero leakage. Meanwhile, `H3-AudioVAE` is strictly causal (`AttnProjection`), matching Wan's Eq. (3) directly.
4. **Honest scope & two major caveats:**
   - **App. D is video-only:** The paper's `99.49%` result (`Wan 2.1`, `64×64`, 3 camera viewpoints) makes **zero audio claim**. Extending CRN to H3 audio (`S(Audio | Video)` / `S(Video | Audio)`) is our own untested extrapolation.
   - **Coarse mismatch detection ≠ take-quality ranking (mode-seeking risk):** Ranking H3's *own* generated takes for the same prompt is a fundamentally different problem from picking the right scene continuation. Because every generated take is already high-likelihood under H3, raw velocity MSE can plausibly favor the **plainest / lowest-variance / most average take** over a vivid or detailed one. Start strictly with a **known-answer control** — true `U4` tail vs. another scene's tail ([`docs/next_steps.md#L102`](../next_steps.md#L102)) and true audio vs. known-offset shifted audio — and treat passing it as proving **coarse mismatch detection only**, not same-scene take ranking.

**Why CRN likelihood scoring is explicitly DECLINED for music covers (two independent blockers):**
1. *Selection cannot raise a capability ceiling:* Per `2026-12-02` owner listening ([`data/results/records/2026-12-02_cover_one_shot_per_window.md`](../../data/results/records/2026-12-02_cover_one_shot_per_window.md): *"they all suck, just some worse than others"*), a reranker only selects among existing draws and cannot make music covers sound great when even rank `#1` is mediocre.
2. *Objective mismatch (`<Audio 1>` cloning bias):* In the unconfounded Pass-2 acid test (`arm3_unconfounded_nolyrics_243f`, [`docs/cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md#L144)), H3's own prior strongly preferred `1:1`-cloning `<Audio 1>` (`r = +0.8885` `32 kHz` PCM) or drifting back into `<Audio 1>`'s original song/key. Raw conditional likelihood `S(Audio | <Audio 1>, prompt)` therefore actively rewards abandoning the source melody in favor of cloning `<Audio 1>`.

**Three mandatory guardrails (read from source):**
- **Undistilled base checkpoints only (`workflows/h3_config.py::MODELS` `unet_fl2va` / `unet_ref2va`, `pdd_steps = 1`).** Do **not** run CRN likelihood scoring on 6-step Pika Flex or `MiniMax-H3-Image`: `comfy/ldm/minimax/model.py::FinalLayer` routes `pdd_steps > 1` through discrete step-bank heads (`_pdd_head`) bound to `sample_sigmas`, not a calibrated continuous flow-matching velocity field.
- **Invert H3's dual flow shift when scoring audio.** Under `VIDEO_SHIFT = 12.0` vs. `AUDIO_SHIFT = 3.0` (`comfy/model_sampling.py::ModelSamplingAV`), picking uniform `t_v ∈ {0.3..0.8}` bunches `t_a` near one end. To evaluate audio tokens evenly over `t_a ∈ {0.3, 0.4, ..., 0.8}`, pass `sigma_v = time_shift_sigma(1.0 - t_a, 3.0, 12.0)` (`comfy/ldm/minimax/model.py::time_shift_sigma`).
- **Stay on trained `32`-px canvases (never Wan's `64×64`).** H3 uses `16×` VAE × `2×2` patchify (`32 px`) and degrades on tiny untrained canvases ([`docs/core/h3_resolutions.md`](../core/h3_resolutions.md)); score at the candidate's native latent size or a small valid canvas (e.g., `384×224` / `512×320`).

### 3.4 Gated Probe 2 (Run SECOND): `ref2va` (`single_frame=True`) Door-1 vs. Door-1+2 Visual ICL Panel

The paper leaves open (Sec. 6, p. 9): *"What is the mechanism behind these results? ... Would video ICL emerge in a video-only model, or is the multimodal nature of the models we study key?"* H3 is uniquely positioned to run the ablation the authors cannot — **provided we wire it on the right model with the right experimental controls**:

1. **Correct model & node wiring (`ref2va` `single_frame=True`, NOT `MiniMax-H3-Image`):**
   - **Why `MiniMax-H3-Image` cannot run a clean per-picture door split:** [`reference_encode.py`](../../reference_encode.py#L829-L911) (`MiniMaxH3EncodeImageReferences`) exposes one **global** `use_vae` boolean across every picture in `raw_images`. Setting `use_vae=False` strips the VAE latent from the **query** picture too, breaking faithful image editing.
   - **Why the video reference path CAN:** [`reference_conditioning.py`](../../reference_conditioning.py#L899-L1047) (`MiniMaxH3AppendRefImage`) sets `use_vae` **per picture** (`record.use_vae` at `reference_conditioning.py:677`), and feeds `MiniMaxH3ReferenceConditioning(single_frame=True)` (`reference_conditioning.py:1273`, shipped in `workflows/image/h3_pika_image_edit_api.json`, [`docs/image/h3_image_editing.md#L24`](../image/h3_image_editing.md#L24)) — or, when split-caching reference spans across prompt edits, `MiniMaxH3EncodeReferences(single_frame=True)` (`reference_encode.py:496`) + `MiniMaxH3PromptOnReferences`. This keeps the **query picture** on both doors (`use_vae=True`) while toggling **only the example card(s)** between **Door 1 only (`use_vae=False`: `Qwen3-VL-32B` `tag=0` tokens, zero DiT rows)** and **Door 1 + Door 2 (`use_vae=True`: Qwen + `H3-VisualVAE` rows)**.
   - **Exact boundary of what is isolatable:** At `reference_conditioning.py:676`, `ref_items.append({"type": "image", "data": qwen_view})` always runs, so Qwen always sees every picture. Existing nodes therefore test **Door 1 only vs. Door 1 + Door 2** on the examples (not Door 2 alone without Qwen). *(Also note: [`h3_lens.py`](../../h3_lens.py#L44-L46) / [`bench/encoder_lens.py`](../../bench/encoder_lens.py) is strictly text-only and refuses any conditioning carrying pictures, so its census says nothing about visual ICL.)*
2. **Experimental design that actually tests rule induction (not style transfer or an underpowered 1-query check):**
   - **Use `Chromatic scramble v1` with TWO anchor reference points (zero invented scores):** Exact formula `r' = 255 - b, g' = g, b' = (r + 128) mod 256`. Alongside the **unmodified query no-op baseline (`100%`)**, score the **true scrambled answer after a round trip through the same VAE** (`p-h3-image_vae_int8_convrot.safetensors`, node `3` of `h3_pika_image_edit_api.json`). Because `(r + 128) mod 256` introduces hard RGB wrap discontinuities that a VAE cannot reconstruct losslessly, the VAE round-trip error defines the **best achievable ceiling** — without it, a small real gain cannot be separated from the VAE ceiling.
   - **Mandatory mismatched-input control (`[In | Out]` vs. `[Wrong-In | Same-Out]`):** An `output-only` still is just a style/palette reference (which H3 already supports; [`docs/universal_transformation_engine.md`](../universal_transformation_engine.md#L113)). Proving true rule induction requires contrasting a valid `[Input | Output]` pair against a `[Wrong-Input | Same-Output]` control holding the output distribution constant, alongside a `0-shot` baseline.
   - **Real query panel, not `4` seeds on `1` query:** Because the paper's average `0 → 1`-shot gain on `Chromatic scramble v1` is modest (`~10–13 pp` measured over `50` queries × `2` attempts), `4` seeds on `1` query can only see a huge effect and leaves a null result inconclusive. Running `single_frame=True` with split-cached `MiniMaxH3EncodeReferences` makes an **`8–16`-query panel** fast enough to apply App. B's Cousineau–Morey clustered CIs and IQM properly.
3. **Optional white-box H3 follow-ups (only *after* the baseline door-split panel shows signal):**
   - **Symmetric `[Input | Output]` + `[Query | Target]` seam control:** Match `Separate · spatial · Editing` geometry (`-12.1` vs. `-2.1` pp) with [`video_mask.py`](../../video_mask.py) (`MiniMaxH3MaskedSource`) and, if cross-cell pixel bleed appears (the failure mode that blew up Omni 1.1 spatial grids `+39.7/+48.2`), test [`steering/spatial_query_router.py`](../../steering/spatial_query_router.py) (`MiniMaxH3SpatialQueryRouter` `early_0_24_shield` / `mid_20_34_shield`).
   - **`<Picture 1>` visual card + `MiniMaxH3Steer` Pole-A erasure:** If conflicting explicit prompt adjectives override `tag=0` vision tokens (`v1` Prose-Override Law in [`docs/universal_transformation_engine.md#L111`](../universal_transformation_engine.md#L111)), pair the example card with [`steering/nodes.py`](../../steering/nodes.py) (`MiniMaxH3Steer`, `add_norm_matched_erasure`).
   - **Minimalist schematic / cross-subject 1-shot refs & `Fig. 9` analogies (hypotheses, NOT proven H3 laws):** Closed-model Omni 1.1 results (`Fig. 9` and the site's stick-figure / cross-species / thermal-bar demos) are **consistent with** — not mechanistic proof of — our existing grey-plate [`sprite_trajectory.py`](../../sprite_trajectory.py) (`MiniMaxH3AppendSpriteTrajectory`), non-figurative style talismans ([`docs/universal_transformation_engine.md`](../universal_transformation_engine.md)), and stripped vocal guides ([`bench/prep_audio.py`](../../bench/prep_audio.py), [`dual_channel_cover.py`](../../dual_channel_cover.py)). Pre-stylizing photorealistic reference stills via `MiniMax-H3-Image` ([`image/2026-11-14_embedded_image_in_video_plan.md`](image/2026-11-14_embedded_image_in_video_plan.md)) before wiring them into stylized video, or extending `sprite_trajectory.py` to flat schematic blocking guides, remains an **untested hypothesis**.

### 3.5 Parked Behavioral Diagnostic (Optional): Space/Time Integration (*Anorthoscopic Slit* & *Dot Kinetogram*)

The website's `#archive` demos map onto two known physical boundaries of MiniMax H3, **parked as purely behavioral optional diagnostics** (not a standalone priority). They only become causal tests of H3's `17n`-lattice (`B03 H29` / `B01 H16` / `B10 H18`) or `B26 H37` ([`docs/self_attention.md`](../self_attention.md), [`docs/handoffs/2026-12-01_self_attention_next_moves.md`](../handoffs/2026-12-01_self_attention_next_moves.md)) **if** H3 first passes them at baseline *and* they are paired with causal head interventions:
- **Dot kinetogram (`Door 2` optical-flow isolation):** `Qwen3-VL-32B` (`Door 1`) samples `<Video N>` only at **`2 fps`** (`(0, 12), (24, 36)` frame pairs), so sub-12-frame motion is invisible to Qwen and reaches the DiT exclusively through `H3-VisualVAE` (`Door 2`).
- **Anorthoscopic slit perception (cross-`17n`-clip integration):** Because H3's Video VAE resets every `17` frames (`0, 17, 34, ...`), removing black slit occluders across a `>= 90`-frame clip probes whether DiT self-attention accumulates object identity across multiple `17`-frame VAE boundaries.

---

## 4. What Does *Not* Transfer (Explicit Non-Starters)

1. **CRN likelihood scoring for music covers:** A reranker cannot lift H3's music-cover capability ceiling when rank `#1` is still subpar ([`data/results/records/2026-12-02_cover_one_shot_per_window.md`](../../data/results/records/2026-12-02_cover_one_shot_per_window.md)), and H3's own conditional prior biases toward `1:1`-cloning `<Audio 1>` (`arm3` `r = +0.8885`, [`docs/cross_modal_reinterpretation.md`](../cross_modal_reinterpretation.md#L144)) rather than preserving the source melody.
2. **Paired audio-analogy or competing multi-`<Audio>` `(S1)` cover ICL:** Collides with the `15.0 s` audio-reference cap (`h3_audio_rules.py::REF2VA_MAX_AUDIO_SECONDS`) and violates [`AGENTS.md`](../../AGENTS.md)'s rule never to bind `(S1)` to two competing `<Audio N>` references.
3. **`k = 4..10` separate `<Video N>` ICL & `2×3` spatial video grids on 24 GB `ref2va`:** On this box's RTX 4090 (`24 GB`), a single `960×544` `124`-frame `<Video 1>` plus stills already reaches `78,019` tokens (`21.9 GiB` VRAM; [`docs/core/h3_references.md`](../core/h3_references.md)), and `9` upscaled images OOM. Moreover, Table 1B showed spatial grid tiling degrades V2V inpainting by `+39.7` to `+48.2` pp even on Omni 1.1 due to cell resolution shrinkage and scene mixing.
4. **Replacing local perception models with video ICL:** Even frontier Omni 1.1 and Seedance 2.5 remain far behind dedicated vision models (`49%` PCK@0.1 error vs. `<10%`; `51%–62%` VOS error vs. `9%–11%`; `46°–49°` aligned normal error vs. `13°–25°`). Our local `MoGe-2`, `SAM 3.1`, `Sapiens2`, and `SAM 3D Body` stack remains strictly superior and faster.
5. **Neon-yellow placeholder inpainting boxes:** These exist solely because black-box hosted APIs expose no latent noise mask. Local H3 provides exact latent masking via [`video_mask.py`](../../video_mask.py) (`MiniMaxH3MaskedSource`), [`audio_freeze.py`](../../audio_freeze.py) (`MiniMaxH3FreezeAudio`), [`dual_channel_cover.py`](../../dual_channel_cover.py) (`MiniMaxH3FreezeAudioChannel`), and [`steering/spatial_query_router.py`](../../steering/spatial_query_router.py) (`MiniMaxH3SpatialQueryRouter`).
6. **CRN likelihood scoring on distilled PDD checkpoints or `64×64` inputs:** Pika 6-step Flex and `MiniMax-H3-Image` use discrete step-specific output banks (`FinalLayer._pdd_head`), not a continuous flow-matching field, and `64×64` (`2×2` patches) is off-distribution for H3.

---

## 5. Prioritized Staged Falsification Probes (After `encoder_lens.py` Preflight & Stage A)

Per [`VISION.md`](../../VISION.md), direct adoptions (§3.1 panel stats; §3.2 `synced-pair-split` UI) require zero GPU runs; run the two GPU probes in the order below only after the active `encoder_lens.py` preflight & Stage A sweep finishes, and write no node code until proven:

| Priority | Probe | GPU Budget | Target Model & Path | Decisive Test & Pass/Kill Gate |
|:-:|---|:-:|---|---|
| **1 (Run FIRST)** | **Known-Answer Non-Cover CRN Likelihood Control (App. D)** | `< 2 min` | Undistilled `unet_fl2va` / `unet_ref2va` (`pdd_steps = 1`, CFG=`1.0`, `6` NFEs / candidate, `t ∈ {0.3..0.8}`, dual-shift inversion for audio) | Score known-answer **coarse mismatches** only: (a) true `U4` continuation tail vs. another scene's tail across a `17`-frame boundary ([`docs/next_steps.md#L102`](../next_steps.md#L102)); (b) H3 audio extrapolation: true audio vs. known-offset shifted audio. **Strictly excluded:** music covers. **Pass:** clean separation on known coarse mismatches (does *not* yet prove same-scene take ranking against mode-seeking bias). **Kill:** noisy/chance separation → drop without writing a node. |
| **2 (Run SECOND)** | **`ref2va` (`single_frame=True`) Door-1 vs. Door-1+2 Visual ICL Panel** | Multi-query panel (`8–16` queries) | `unet_ref2va` + Pika (`single_frame=True`) via [`MiniMaxH3AppendRefImage`](../../reference_conditioning.py) -> `MiniMaxH3ReferenceConditioning` (shipped in `h3_pika_image_edit_api.json`; or split-cached [`MiniMaxH3EncodeReferences`](../../reference_encode.py)) | Keep the **query** on both doors (`use_vae=True`); toggle **only the example card(s)** between `use_vae=False` (Door 1 Qwen only) and `use_vae=True` (Door 1 + Door 2). Measure exact computable pixel error on **`Chromatic scramble v1`** anchored by **both** the no-op baseline and the true target's **VAE round-trip floor**, across `0-shot`, valid **`[In \| Out]`**, and **mismatched-input `[Wrong-In \| Same-Out]`** (isolating rule induction from style copying), scored with IQM + Cousineau–Morey clustered CIs. **Pass:** valid `[In \| Out]` beats both `0-shot` and `[Wrong-In \| Same-Out]` relative to the VAE round-trip floor, with clean Door-1 vs. Door-1+2 attribution. **Kill:** no separation over `[Wrong-In \| Same-Out]` across the panel → document H3's ICL boundary and stop. |
| **Parked (Optional)** | **Behavioral Space/Time Diagnostic (*Anorthoscopic Slit* & *Dot Kinetogram*)** | `~2 min` baseline | `unet_ref2va` (`[video editing]`) / `MiniMaxH3MaskedSource` | Purely behavioral unless H3 passes at baseline **and** is paired with causal head interventions on `17n`-lattice (`B03 H29` / `B01 H16` / `B10 H18`) or `B26 H37` ([`docs/self_attention.md`](../self_attention.md)). |
