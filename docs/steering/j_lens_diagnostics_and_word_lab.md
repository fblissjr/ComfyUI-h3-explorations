# J-Lens: CPU X-Ray Diagnostics, Side-Effect Scrubbing, and Live Word Lab

Last updated: 2026-12-19 (updated for post-`34e5a7c0` pure-v3 `inspect`, `decode_midlayer_stack`, and `talisman`; legacy 1D `MiniMaxH3WordVector` node and `words`/`build-j-lens` CLI subcommands retired).

> **What to call it.** "J-Lens" is this repo's name for it. In anything written for other people, call it "a Jacobian-lens word readout for H3 control vectors, adapted from Anthropic's Jacobian lens (J-lens)": "the word readout" when it reads or scrubs, "a word target" when it synthesizes from words. Why, and what can be claimed for it, is in [`which_tool_and_what_to_call_it.md`](which_tool_and_what_to_call_it.md). A plain-words walk through the mechanism is in [`how_the_word_readout_works.md`](how_the_word_readout_works.md).

[`steering/xray.py`](../../steering/xray.py) (re-exported via [`j_lens.py`](../../j_lens.py) and backed by `models/j_lens/j_lens_h3.safetensors` plus the optional `Model2Vec`-style contextual multi-token lexicon `models/j_lens/model2vec_h3_lexicon.safetensors`, derivation in [`research/2026-11-06_j_lens_and_refiner_jacobian.md`](research/2026-11-06_j_lens_and_refiner_jacobian.md)) decodes v3 mid-layer `5120`-d `mu50` + stratified erasure layers directly in encoder space (and retains `5376`-d `TokenRefiner` Jacobians for `fl2va`, `fl2va_base`, `ref2va`, and `h3_image` for `talisman` and historical diagnostics) across `24,912` single-token English words + `204` curated multi-token/2-word film, material, optical, and acoustic terms on **CPU in `< 15 ms`** (`0 GB` VRAM).

---

## 1. How J-Lens works under the hood

H3 taps `Qwen3-VL-32B` at `layers.49` (`5120`-d) rather than the final language-model head at `layers.63`, and then passes those tokens through a DiT-specific `condition_proj` + 2-block bidirectional `TokenRefiner` (`5376`-d). You cannot multiply a `5376`-d vector by Qwen's `lm_head` directly.

J-Lens bridges both gaps analytically:

1. **Upper-Qwen Jacobian ($\bar{J}_{49\to 63} \in \mathbb{R}^{5120 \times 5120}$)**:
   - Calibrated over `layers.50..63` + final RMSNorm, excluding token `0` (`||e_0|| = 15,309` vs. `292.3` median) so attention-sink geometry does not distort the linear map.
2. **Per-family broadcast `TokenRefiner` Jacobian ($\bar{J}_{\text{ref}}^{(f)} \in \mathbb{R}^{5376 \times 5120}$ for `fl2va`, `fl2va_base`, `ref2va`, and `h3_image`)**:
   - Because control vectors are **broadcast across a span of tokens** rather than added to a single token in isolation, self-attention inside the 2-block `TokenRefiner` transmits the shared shift through its value/output path ($\beta W_O W_V J_{\text{RMSNorm}}$). Modeling that broadcast attention path raises forward Jacobian cosine from `0.51` to **`0.836`**.
3. **Covariance-weighted Wiener inverse ($J_{\text{Wiener}}^{(f)} \in \mathbb{R}^{5120 \times 5376}$)**:
   - Maps any `5376`-d post-refiner vector back to `layers.49` (`5120`-d) using the empirical token covariance prior rather than isotropic Tikhonov damping (`0.878` downstream cosine vs. `0.782` isotropic).
4. **7 syntactic cloze baselines & `27,407`-token partition union**:
   - Evaluates log-probability shifts ($\Delta \log p$) across 7 cloze contexts (visual medium, lighting/film stock, body proportions, room motion, signage, surface texture, and `overall_soundscape`), normalizing over a `27,407`-token `logsumexp` union that matches full `151,936`-vocab `log_softmax` to `0.0098` nats while running in `~14.5 ms` on CPU.

---

## 2. The three high-leverage jobs J-Lens wins at

### A. Pre-render Subspace X-Ray & stack audit (`inspect`, `decode_safetensors`, `decode_midlayer_stack`)
Run `bench/control_vectors.py inspect` on any built v3 mid-layer stem in `models/control_vectors/midlayer/` to audit `mu50`, per-layer peak SNR, stratified Pole-A erasure layers (`steering/xray.py::decode_erasure_payload`), and prompt receptor coupling on CPU (`0 GB` VRAM):
```bash
CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python bench/control_vectors.py inspect \
  noir --prompt prompt_bank/t2va_sitcom_kitchen.txt
```
- **What the Subspace X-Ray reveals in `< 15 ms` on CPU**:
  - **Adds (`+` / `-` readout on `mu50`):** Audits what direction `u_hat` / `mu50` actually moves toward and away from in `Qwen3-VL` encoder space (`steering/xray.py::decode_vector`, `steering/xray.py::check_b_side_alignment`).
  - **Erases (`erasure_layers` / `erasure_vr`):** Decodes each orthonormal Pole-A singular axis weighted by `erasure_diag` (`steering/xray.py::decode_erasure_payload`).
  - **Prompt Receptor Scan (`--prompt`):** Scores how strongly prompt clauses couple to the vector on CPU before rendering.
  - **Multi-vector stack conflict audit (`steering/xray.py::decode_midlayer_stack`):** Checks pairwise `u_hat` cosines and weighted erasure-vs-peer overlaps across stacked `MiniMaxH3SteerEncoder` concepts on CPU.
  - When `wardrobe_1970s` averaged 6 incompatible 1970s outfits on 2026-11-11, its word readout printed `vintage (+1.82), psychedelic (+1.38), nostalgic (+1.34), disco (+1.20)` with **no clothing words at all**—predicting before any GPU render that it would tint mood without changing `<Subject 1>`'s sweater.

### B. Diagnostic hold preview (`inspect --hold` / `--hold-words`)
`steering/xray.py::apply_soft_holds` projects nuisance words or peer vectors out on CPU in `< 1 ms` (`--hold-alpha` in `[0.0, 2.0]`, default `1.0`):
```bash
CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python bench/control_vectors.py inspect \
  film_16mm_1974 --hold-words "amber, sepia" --hold-alpha 1.0
```
- Use `--hold` / `--hold-words` on `inspect` (and `talisman --words ... --hold-words ...`) to check whether removing a hitchhiking concept cleans up `readiness.off_target_words` before adding a permanent `[[hold]]` block to the concept's `.toml` and rebuilding with `build-midlayer --force`.
- *(Historical 2026-11 1D verification note: `$H3_OUTPUT_DIR/Video/cv_e2e_verify/10_t2va_jlens_words_00001-audio.mp4` demonstrated `hold_words = "coat, parka"` keeping a market vendor's canvas apron intact under a snowstorm word vector via the now-retired `MiniMaxH3WordVector` node.)*

### C. CPU word synthesis & vision-tower talisman (`talisman --words`, `python -m steering.xray`)
`steering/xray.py::synthesize_from_words` (plus `Model2Vec` multi-token lookup and `@neutral` / `@replace_human` / `@replace_live_action` / `@replace_digital` presets) powers two active tools:
1. **Vision-tower talisman inversion (`bench/control_vectors.py talisman`)**:
   ```bash
   /path/to/comfy-venv/bin/python bench/control_vectors.py talisman \
     --words "noir, chiaroscuro, monochrome, silver gelatin, 35mm" \
     --against-words "@replace_digital, sunlit, warm, daylight" \
     --hold-words "rain, coat" --hold-alpha 0.5 --name quick_noir_talisman
   ```
   Pass `--dry-run` for 0 GB VRAM CPU target resolution.
2. **Direct CPU X-Ray CLI (`python -m steering.xray --from-words ...`) & H3 Pocket Console Vibe Search (`POST /api/lab/vibe_search` in [`app/cv_lab.py`](../../app/cv_lab.py))**: inspects word-synthesized targets and ranks built concept vectors against natural-language queries in `< 3 ms` on CPU.

*(Historical note: the runtime `MiniMaxH3WordVector` ComfyUI node and `bench/control_vectors.py words` CLI were retired in `34e5a7c0` alongside 1D post-refiner steering; for render steering, build a reusable 10-pair `.toml` via `generate-pairs` + `build-midlayer` and wire `MiniMaxH3SteerEncoder`.)*

---

## 3. `Model2Vec` Multi-Token Lexicon & Remaining Limits vs. 10-Pair GPU Vectors

Across single-token unigrams alone, CPU word vectors (`synthesize_from_words`) achieved `cos = +0.30` to `+0.52` against 10-pair GPU `.safetensors` vectors. On `2026-11-21`, we closed the biggest vocabulary gap while keeping a clear boundary for full GPU builds:

1. **`Model2Vec`-style contextual multi-token & phrase lexicon + BPE subword fallbacks**:
   - Previously, multi-token domain terms (`origami`, `muppet`, `plasticine`, `halation`, `pyrotechnics`, `kodachrome`, `anamorphic`, `cyanotype`, `monochrome`, `reverb`, `16mm`, `35mm`, `silver gelatin`, `direct flash`, `paper origami`) dropped as `unmatched` because Qwen's BPE splits them into subwords.
   - The `204`-term contextual lexicon (`$H3_MODEL_STORE/j_lens/model2vec_h3_lexicon.safetensors`, loaded via `steering/xray.py::load_model2vec_lexicon`, retaining `categories` metadata and normalized hyphen/space lookups; `decone_pcs=0` at `Top-1 = 0.8298`, `Top-3 = 0.9574`, `MRR = 0.9007` across `47/48` active stems when calibrated on 2026-11-21) covers those multi-token terms. When that optional file is absent, `steering/xray.py` automatically falls back to curated semantic subword decompositions (`_SHORT_WORD_FALLBACKS` + phrase splitting) so core film/material terms never silently drop to `unmatched`.
2. **Static word bag vs. multi-layer sentence physics**:
   - Even with `Model2Vec` contextual lookup (which powers `talisman --words` and H3 Pocket Console's `< 3 ms` CPU Vibe Search via `POST /api/lab/vibe_search` in [`app/cv_lab.py`](../../app/cv_lab.py)), an 8–12 pair `.toml` v3 mid-layer build (`bench/control_vectors.py build-midlayer`) captures full multi-clause Qwen3-VL `L15..L36` activations, per-layer SNR weights, and stratified Pole-A erasure anchors. Use `build-midlayer` for render steering, or [`MiniMaxH3EditGuider`](../edit_guidance.md) for named noun/wardrobe swaps.
3. **`204`-Anchor `arccos` Coordinates, Zero-Coordinate Reconstruction & Cross-Family `erasure.vr` Transport (`2026-12-01`)**:
   - In [`../universal_transformation_engine.md`](../universal_transformation_engine.md) (§2–§3, [`../../bench/results/2026-12-01_universal_transformation_platos_key_and_vision_talismans.md`](../../bench/results/2026-12-01_universal_transformation_platos_key_and_vision_talismans.md)), the same `204` `model2vec_h3_lexicon.safetensors` anchors and `j_lens_h3.safetensors` Jacobians unlock three cross-family capabilities: **(a)** zero-data `J_ref_h3_image @ J_wiener_fl2va` + QR (`Grassmann = 0.4127`, `ortho_defect = 0.0`, `12.6 ms`) and Union-Subspace Polar Procrustes (`0.4144`) avoid the `5,172`-D nullspace rank trap (`0.1834`) to rescue rank-8 `erasure.vr` on `MiniMax-H3-Image`; **(b)** normalized `204`-D `arccos` anchor profiles hit `100%` Top-1 cross-family retrieval, `93.14%` 5-category probe accuracy (`0.9959` AUROC vs. `83.33%` raw `5376`-D) on `h3_image`, and `87.75%` zero-shot transfer (`0.9902` AUROC) to `5120`-D `encoder`; and **(c)** `cosine_gram_ridge` reconstructs `5376`-D post-refiner vectors from `204` scalar cosines alone (`98.3%` Top-1 from `fl2va`, `94.8%` from `L49`).

---

## 4. Verifying the J-Lens bundle on CPU

Check that `models/j_lens/j_lens_h3.safetensors` is installed and readable on CPU (`< 1s`, `0` VRAM):
```bash
CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python -c \
  "from steering import xray; print(xray.bundle_available(), xray.default_bundle_path())"
```
Then run `bench/control_vectors.py inspect <stem>` to verify live v3 mid-layer decoding (`steering/xray.py::decode_safetensors`).
