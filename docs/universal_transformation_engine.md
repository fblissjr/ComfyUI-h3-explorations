# MiniMax H3 as a Universal Multimodal Transformation Engine: Shared `Qwen3-VL-32B` Provenance, *Plato's Key* Subspace Transport, and Vision-Tower Feature Maps

Last updated: 2026-12-01.

MiniMax H3 is not a text-conditioned video diffusion model with audio or reference adapters bolted onto the side. At the weight and sequence level, H3 is a **universal any-to-any multimodal transformation engine**: a frozen **`Qwen3-VL-32B`** multimodal encoder tapped at **Layer `50 / 64` (`78.1%` depth, no final norm)** feeds a **`33B`-parameter (`20B` shared QKV/FFN + `13B` `3`-way AdaLN) `50`-block × `56`-head (`2,800`-head) bidirectional 5-way joint audio-video DiT** (`comfy/ldm/minimax/model.py::PackedLayout`), where text, `Qwen3-VL` vision tokens, `H3-VisualVAE` keyframes/references, `24 fps` video patches, and `40 Hz` stereo audio tokens attend to one another simultaneously at every denoising step.

![MiniMax H3 Universal Multimodal Transformation Engine Architecture](assets/h3_universal_transformation_engine.svg)

Every architectural fact, subspace-transport theorem, and visual/acoustic measurement on this page is verified directly against upstream configs, pack/core `.py` modules, and the dated CPU + RTX 4090 silicon record **[`2026-12-01_universal_transformation_platos_key_and_vision_talismans.md`](../bench/results/2026-12-01_universal_transformation_platos_key_and_vision_talismans.md)**.

**Companion guides:** **[Self-Attention & Head Atlas (`self_attention.md`)](self_attention.md)** · **[Cross-Modal Reinterpretation (`cross_modal_reinterpretation.md`)](cross_modal_reinterpretation.md)** · **[Steering & Subspace Erasure (`h3_steering_and_architecture.md`)](h3_steering_and_architecture.md)** · **[`Qwen3-VL-32B` Upstream Parity (`upstream/topics/qwen3vl_encoder.md`)](upstream/topics/qwen3vl_encoder.md)** · **[End-to-End Conditioning (`core/h3_conditioning_end_to_end.md`)](core/h3_conditioning_end_to_end.md)**

---

## 1. Architecture & Provenance: Was `Qwen3-VL-32B` Trained Jointly With H3, and How Do Vision Tokens Route?

### 1.1 `Qwen3-VL-32B` Was H3's Native Foundation Encoder From Day One (Not an Open-Source Swap)

Four independent artifacts in the released weights and configs settle provenance unambiguously:

1. **Upstream architecture declaration (`coderef/MiniMax-H3/README.md:118-131`):** MiniMax states directly that `H3-Base` encodes text with `H3-Encoder`, encodes visual inputs with **both** `H3-Encoder` and `H3-VisualVAE`, encodes audio solely with `H3-AudioVAE`, and that *"`H3-Encoder` uses the full pretrained weights of `Qwen3-VL-32B` and provides the hidden states from its 50th layer to the `H3-Omni-Transformer`."* What MiniMax kept hosted-only was `H3-Context-IR` (their upstream prompt-rewriter/orchestrator) and the multi-pass `H3-Regenerate-2K` harness — **not** the text/vision encoder.
2. **Pre-allocated vocabulary surgery (`coderef/MiniMax-H3/FL2VA/text_encoder/config.json`, `vendor_config/tokenizer_config.json`):** Rather than training an adapter to bridge a proprietary text model, MiniMax inserted `7` H3 control tokens (`151669..151675`: `<d>`, `</d>`, `<|cutoff|>`, `<|lyrics_start|>`, `<|lyrics_end|>`, `<|caption_start|>`, `<|caption_end|>`) directly inside `Qwen3-VL-32B`'s pre-allocated `151,936`-row embedding table (`bf16`), keeping stock `Qwen3-VL-32B` frozen and truncating `layers.50..63`, `norm`, and `lm_head`.
3. **Independent `~78%`-depth convergence with VLM interpretability (`vlens` ↔ H3):** On `36`-layer `Qwen3-VL-8B`, `@Sauers_` (`SauersML/vlens`) showed that intermediate hidden states decode internal visual/conceptual thoughts cleanest at **layers `28–32 / 36` (`77.8%–88.9%` depth; peak top-1 = `79%` at `77.8%` vs. `54%` at final layer `36`)** because the final ~20% of an autoregressive LM rotates semantic features toward next-token unembedding (`L63_lm_head`). MiniMax's tap at **Layer `50 / 64 = 78.1%`** lands on that exact multimodal semantic plateau (confirmed empirically below by `DiffKNN` showing a sharper neighborhood drop from `L49 -> L63_hidden`, `Jaccard@10 = 0.4241`, than across H3's `TokenRefiner`).
4. **Shared `3`-modality AdaLN inside the `33B` DiT (`coderef/MiniMax-H3/README.md:152-155`, [`upstream/topics/qwen3vl_encoder.md`](upstream/topics/qwen3vl_encoder.md)):** `H3-Omni-Transformer` (`33B`) has no modality-specific QKV or FFN weights (`~20B` shared backbone); all modality specialization lives in input/output projections and **`~13B` parameters across three AdaLN modulation branches (`visual = 0`, `text = 1`, `audio = 2`)**. Crucially, `comfy/text_encoders/minimax.py::token_tags_from_embeds_info` tags `Qwen3-VL` vision blocks (`<|vision_start|> ... <|image_pad|> ... <|vision_end|>`) as **`minimax_token_tags = 0` (`visual` AdaLN)** — the **exact same AdaLN branch as generated video tokens** — while prompt words and `Picture i:` labels take `tag = 1` (`text` AdaLN).

### 1.2 The Two Visual Doors Into H3 (`Door 1` Semantic ViT vs. `Door 2` Pixel-Exact `H3-VisualVAE`)

When an image or reference video enters H3 (`fl2va` or `ref2va`), it does **not** travel a single path. It splits across two parallel doors with fundamentally different inductive biases:

| Property | Door 1: Semantic Vision Tower (`sdclip.transformer.visual` → `Qwen3-VL` `L0..49` → `TokenRefiner`) | Door 2: Pixel-Exact Latent Stream (`H3-VisualVAE` `f16t4d24` → `1×2×2` DiT Patches) |
| :--- | :--- | :--- |
| **Encoder stack** | `27`-layer ViT (`hidden = 1152 -> out = 5120`, `patch_size = 16`, `spatial_merge_size = 2`, `temporal_patch_size = 2`, `deepstack_visual_indexes = [8, 16, 24]`) injected into `Qwen3-VL-32B` `layers.0..49`, then `condition_proj + TokenRefiner` (`5120 -> 5376-D`) | Causal `H3-VisualVAE` (`16×` spatial, `4×` temporal, `24` channels) + `1 × 2 × 2` patchifier (`32×32` px effective spatial stride) |
| **Token tag & RoPE** | `minimax_token_tags = 0` (**`visual` AdaLN**); `2D` spatial mRoPE inside Qwen (`1D` conditioning sequence in DiT, **zero `(t, y, x)` canvas lock**) | `t >= 0` (`minimax_keyframes` via `MiniMaxH3GuideLatent`) or `t < 0` (`minimax_refs` `K_ref_img` via `MiniMaxH3EncodeReferences`) with explicit `3D` MM-RoPE `(t, h, w)` |
| **DiT specialist readers** | Read globally across all `50` blocks alongside `K_txt` (`B20–B49` semantic/atmosphere/audio routing) | **`80` coordinate-copy heads in `B00–B24`** (`B07 H09`, `B13 H16`) + shift-invariant `<Subject N>` identity heads in `B25–B34` ([`self_attention.md`](self_attention.md)) |
| **What it transfers** | Cross-modal mood, chromatic/lighting invariants, tactile medium, entidad/architecture priors, and coupled acoustic hall/foley cues | Exact facial identity, wardrobe texture, background geometry, and pixel-locked `f0` pose |
| **Runtime switch** | Active whenever an image is passed to the encoder (`use_vae = False` isolates Door 1 cleanly at `0` VAE cost) | Active when `use_vae = True`; governed mid-sample by `MiniMaxH3ReleaseReferences(0.33)` (`b = 0.50`) |

---

## 2. *Plato's Key*, `204`-Anchor Relative Coordinates & `DiffKNN` Across H3 Families

Every H3 checkpoint family (`fl2va`, `fl2va_base`, `ref2va`, `MiniMax-H3-Image`) shares the exact same frozen `5120`-D `Qwen3-VL-32B` Layer-50 output (`L49`), but each checkpoint trained its own `condition_proj + 2-layer TokenRefiner` mapping `5120-D -> 5376-D`. Previously, when `MiniMaxH3Steer` loaded an `fl2va` control vector onto `MiniMax-H3-Image`, it projected only the `1D` `vector.encoder` direction via `J_ref_h3_image` and **dropped the rank-8 Pole-A erasure subspace `erasure.vr` (`Grassmann = 0.000`)** because `V_r` is a post-refiner `8 × 5376` orthonormal basis ($V_r V_r^\top = I_8$) that loses orthogonality under non-orthogonal maps (now rescued automatically via `J_ref_h3_image @ J_wiener_<src>` + sign-preserving reduced QR in `steering/nodes.py:2114-2180` and `steering/nodes.py:2399-2420`).

We benchmarked **Vivien Cheng's *Plato's Key*** (orthogonal Procrustes alignment on shared anchors), **Bakker & Louizos (`arXiv:2610.28366v1`)** (`arccos` anchor-relative coordinates for portable white-box monitors), and **Subramaniam et al. (`arXiv:2611.34816v1`, NeurIPS 2026)** (`DiffKNN` neighborhood topology vs. `Linear CKA`) on CPU across all **`202` `.safetensors` bank files** (`72` `fl2va`, `72` `ref2va`, `58` `h3_image`) and the **`204`-term `model2vec_h3_lexicon.safetensors` anchor table** (`82` visual, `35` lighting, `37` material, `22` audio, `28` baseline).

![Plato's Key, Bakker 204-Anchor arccos Coordinates, and DiffKNN Benchmark](assets/h3_platos_key_and_anchor_transfer.jpg)

### 2.1 The `5,172`-D Nullspace Rank Trap — and Two Orthogonal Fixes That Rescue `erasure.vr` on `MiniMax-H3-Image`

A naive implementation of *Plato's Key* fits a dense $5376 \times 5376$ orthogonal Procrustes matrix $Q = U V^\top$ from `svd(A_src.T @ A_tgt)` on `N = 204` lexicon anchors. **On `5376`-D H3 spaces, that naive SVD falls into a severe rank trap:** because $\operatorname{rank}(A_{\text{src}}^\top A_{\text{tgt}}) \le 204 \ll 5376$, the remaining **`5,172` singular values are identically zero**, and `torch.linalg.svd` fills that `5,172`-D nullspace with arbitrary Householder reflections (`out_of_span_scramble_rel_err = 1.4129`, taking `8,989 ms`). Instead of preserving off-anchor components, naive `204`-anchor SVD **scrambles them**, degrading `fl2va -> h3_image` `cos(mu_d)` from `0.7596` (`identity`) **down to `0.5830`** and cutting rank-8 `erasure.vr` Grassmann overlap in half (`0.3974 -> 0.1834`).

Two mathematically exact operators eliminate the nullspace trap while preserving $Q^\top Q = I_{5376}$ (`gram_drift < 1e-12`, `orthonormality_defect = 0.0`):

1. **Union-Subspace Polar Procrustes (`d_platos_key_union_polar` / `e_platos_key_kfold`):** Let $W \in \mathbb{R}^{m \times 5376}$ ($m \le 406$) be an orthonormal QR basis of the active union span $[A_{\text{src}}; A_{\text{tgt}}]$. Solve the stabilized polar factor $Q_m = \operatorname{polar}(A_{s,m}^\top A_{t,m} + \varepsilon I_m) \in O(m)$ exclusively inside $\mathbb{R}^m$ (`116.6 ms` — **`77×` faster** than full SVD) and act as the **exact identity on $W^\perp$**:
   $$x Q := x - (x W^\top) W + \big((x W^\top) Q_m\big) W$$
2. **Zero-Data Analytical Jacobian Bridge (`c_j_wiener_bridge`):** Because both families share `Qwen3-VL-32B` `L49`, pull `(mu_d, V_r)` back to `5120`-D via $J_{\text{wiener,src}}$, push forward into target `5376`-D via $J_{\text{ref,tgt}}$ (`j_lens_h3.safetensors`), and QR re-orthogonalize the mapped `8 × 5376` basis (`pre_qr_defect = 1.052 -> 0.000`).

| Transport Method (`fl2va -> h3_image`, `N = 58` stems) | Fit Data | `cos(mu_d)` | `Top-1` | `V_r` Grassmann (`rand = 0.0015`) | Eraser Op `cos` | `V_r` Ortho Defect |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`a_identity`** (untransformed `fl2va` tensors) | `0` | `0.7596` | `100.0%` | `0.3974` (`267×`) | `0.4114` | `1e-8` |
| **`b_shipped_j_ref_1d`** (pre-promotion `1D` `J_ref` fallback) | `0` (`J_ref`) | `0.8389` | `100.0%` | **`0.0000` (dropped)** | **`0.0000`** | — |
| **`naive_204_anchor_procrustes`** (`5,172`-D nullspace trap) | `204` lex | `0.5830` | `100.0%` | `0.1834` | `0.1914` | `1e-8` |
| **`d_platos_key_union_polar`** (lexicon union polar $Q$) | `204` lex | `0.7785` | `100.0%` | `0.3915` (`263×`) | `0.4060` | `1e-8` |
| **`c_j_wiener_bridge`** (shipped `J_ref_img @ J_wiener_<src>` + QR, `steering/nodes.py:2114-2180`) | **`0` (`J_ref`)** | **`0.8522`** | **`100.0%`** | **`0.4127` (`277×`)** | **`0.4258`** | **`0.0`** |
| **`e_platos_key_kfold`** (`5`-fold held-out stem + lex union $Q$) | `~46` stems + `204` lex | **`0.8618`** | **`100.0%`** | **`0.4144` (`278×`)** | **`0.4315`** | `1e-8` |
| **`f_ridge_kfold_raw`** (unconstrained Ridge, breaks $V_r V_r^\top = I_8$) | `~46` stems + `204` lex | `0.7626` | `81.0%` | `0.3172` | `0.3226` | **`2.693` (broken)** |

- **Actionable takeaway for `fl2va <-> h3_image` vs. `fl2va <-> ref2va`:** On **`fl2va -> h3_image`**, zero-data `c_j_wiener_bridge` (`cos(mu_d) = 0.8522`, `Grassmann = 0.4127`, `EraserCos = 0.4258`, now shipped automatically in `steering/nodes.py:2114-2180` for prompt-centered `fl2va`/`ref2va` vectors) and `e_platos_key_kfold` (`0.8618` / `0.4144`) both rescue `erasure.vr` at `~278×` above the random `8 / 5376 = 0.00149` floor with zero runtime encoder pass. Conversely, on **`fl2va -> ref2va`** (`N = 72`, `Linear CKA = 0.9985`), direct **`a_identity` (`cos(mu_d) = 0.9890`, `Grassmann = 0.9234`, `EraserCos = 0.9303`)** and `d_platos_key_union_polar` (`0.9877` / `0.9185`) decisively beat `c_j_wiener_bridge` (`0.9148` / `0.6540`), because routing through `5120`-D discards shared `5376`-D post-refiner structure. Keep `{fl2va, ref2va}` direct (`S3` warning-only rule) and reserve `J_ref_h3_image @ J_wiener_<src>` + QR for `MiniMax-H3-Image`.

### 2.2 What Transfers vs. What Does Not From Bakker & Louizos (`2610.28366v1`) and Subramaniam et al. (`2611.34816v1`)

1. **Portable `204`-Anchor `arccos` White-Box Monitors (`2610.28366v1` — VERIFIED for read-only classification/retrieval):**
   Mapping any vector $h$ to intrinsic angular coordinates $\theta_i(h) = \arccos(\hat{h} \cdot \hat{a}_i) \in [0, \pi]$ against the `204` lexicon anchors (`26.4×` compression from `5376`-D) gives **`100.0%` Top-1 zero-shot stem retrieval (`MRR = 1.000`)** across `fl2va -> h3_image` (`N = 58`) and `fl2va -> ref2va` (`N = 72`), boosting impostor separation margin from `0.299` (`5376`-D cosine) to **`3.124`** under Bakker §C.11 target-anchor standardization (`indra_204d_arccos_target_anchor_norm_neg_l2`). A 5-category logistic probe trained **exclusively on `fl2va`** drops `-12.8%` accuracy in raw `5376`-D coordinates on `h3_image` (`0.9608 -> 0.8333`) and **cannot run at all** on `5120`-D `encoder`, whereas the `204`-D `arccos` probe (§C.11) holds **`93.14%` accuracy (`Macro AUROC = 0.9959`, `+9.8%` over raw)** on `h3_image` and transfers zero-shot across dimension change to **`5120`-D `encoder` (`87.75%` acc, `AUROC = 0.9902`)**.
2. **Zero-Coordinate `204-D -> 5376-D` Reconstruction vs. Non-Invertibility (`P3-B` & `P3-C` Boundary):**
   Bakker's `arccos` map is a *read-only* sensor, not an invertible steering map. However, solving Gram-whitened ridge reconstruction $y \approx s (A_{\text{tgt}} \hat{A}_{\text{tgt}}^\top + \lambda I)^{-1} \hat{A}_{\text{tgt}}$ (`cosine_gram_ridge`) from **only a `204`-D cosine similarity profile (`0` shared coordinates)** reconstructs `5376`-D `h3_image` directions at **`Top-1 = 94.8%` (`MRR = 0.974`) from `L49` profiles** and **`98.3%` (`MRR = 0.991`) from `fl2va` profiles** (vs. `55.2%` / `69.0%` naive anchor sum). **Falsified shortcut (`P3-C`):** trying to align **static Layer-0 `embed_tokens`** from `Qwen3.5-9B` (`4096`-D) or `Qwen3-VL-4B` (`2560`-D) directly to `5376`-D H3 fails (`CKA = 0.59–0.61`, `Jaccard@10 = 0.16–0.19`, `Top-1 = 12.8%–19.6%`) — Platonic convergence requires contextual mid-to-late transformer layers (`~75–80%` depth), never uncontextualized Layer-0 lookup tables.
3. **`DiffKNN` (`2611.34816v1`) Exposes Neighborhood Turnover Masked by `0.976` `Linear CKA` Saturation (`P4`):**
   Subramaniam et al.'s main pretraining method (*Networks of Theseus*, distilling architectural priors into **randomly initialized** student networks before scratch training) **does not apply** to frozen `33B` H3 inference. However, their representation objective **`DiffKNN`** ($k = 10$) solves a real diagnostic blind spot in H3: across `fl2va_5376d <-> h3_image_5376d`, global `Linear CKA` looks nearly saturated (**`0.9758`** on `58` bank stems; **`0.9222`** on `204` lexicon terms), hiding the **`26.4%`–`41.4%` local `k=10` neighborhood turnover (`Jaccard@10 = 0.7361` bank / `0.5862` lexicon, `Recall@10 = 0.841 / 0.725`)** that causes raw `5376`-D probes to lose `-12.8%` accuracy on `h3_image`.

---

## 3. Going the Other Way: Synthesizing `Qwen3-VL-32B` Vision-Tower Feature Maps & Steering H3's DiT

In `@Sauers_`'s `Qwen` feature-visualization posts (`joy`, `cat`, `"I am Claude"`, self-preservation), gradient ascent optimizes an RGB image through Qwen's vision tower to maximize an internal LLM residual direction — and Sauers' 4-row parameterization chart shows a critical tradeoff:
- **Row 1 (raw pixels optimized directly):** highest internal scalar activation, **but** adversarial high-frequency pixel noise that fails visually as a natural reference.
- **Row 2 (`1/f^alpha` Fourier spectrum + random spatial jitter each step):** coherent multi-scale Dream textures that still cleanly drive Qwen's semantic representations.

Because H3 uses **frozen `Qwen3-VL-32B`**, we inverted our own `5376`-D H3 control vectors (`noir`, `claymation_stopmotion`, and the `Audio`-bus stem `reverb_cathedral`) backward through H3's `27`-layer DeepStack ViT (`sdclip.transformer.visual`) into `512×512` RGB **"talisman" feature maps** (`~12.2 s/image`, `2,367 MiB` VRAM), verified their `5376`-D post-refiner alignment through all `50` Qwen LLM layers + `TokenRefiner`, and ran a **19-arm matched-seed (`730451892`, `90f @ 24 fps`, `1344×768`) H3 DiT A/B** testing both pure Door-1 steering (`use_vae = False`) and Door-1 + Door-2 `<Picture 1>` `ref2va` (`6, 2, 1, 0` VAE steps).

![Going the Other Way: Synthesized Vision-Tower Talismans and 19-Arm H3 DiT A/B](assets/h3_vision_tower_talismans_and_dit_ab.jpg)

### 3.1 Three ComfyUI Core Autograd Traps Solved for Vision-Tower Feature Synthesis

Backpropagating gradients to RGB pixels through ComfyUI's stock `sdclip.transformer.visual` fails silently or crashes unless three core inference optimizations are bypassed (`data/universal_transform_2026-12-01/synthesize_vision_tower_talismans.py`):

1. **Offloaded `CastBiasWeightContext` shared-buffer overwrite (`comfy/ops.py:502-522`):** Under ComfyUI's VBAR / pinned-RAM weight streaming, `CastBiasWeightContext.__exit__` calls `uncast_bias_weight`, recycling the shared GPU cast buffer on the next layer before `.backward()` reads the saved weight tensor. *Fix:* materialize `visual.*` (`27` blocks + patch/merger + `3` DeepStack mergers) into a standalone resident `Qwen3VLVisionModel(..., ops=torch.nn, dtype=torch.float32)` (`2,366.7 MiB` VRAM).
2. **Non-differentiable custom CUDA RoPE (`comfy/text_encoders/llama.py:652-668`):** `qwen35.apply_rope` dispatches to `comfy_kitchen.apply_rope_split_half`, whose C++/CUDA op defines no PyTorch backward formula. *Fix:* replace `apply_rope` on the synthesis module with an out-of-place pure-PyTorch split-half rotation (`max_abs_err = 4.8e-7` vs. `comfy_kitchen`).
3. **`bf16` vs. `fp32` ULP verification tolerance:** Stock `preprocess_embed` runs `visual` in `bf16` (`1 ULP = 7.81e-3`), yielding `rel_diff = 0.00503` (`cos > 0.9999`) against resident `fp32` `visual` (`< 1 bf16 ULP`).

### 3.2 Stage-1 Synthesis: Pole-A Suppression & Acoustic-to-Architectural Hallucination

Pulling each stem's `(mu_d, V_r)` back to `5120`-D via $J_{\text{wiener,fl2va}}$ and maximizing ViT + DeepStack `[8, 16, 24]` cosine alignment while penalizing Pole-A $V_r$ subspace energy (`120` Adam steps, `1/f^1.1` Fourier + `±24 px` jitter + `±4°` rotation) confirmed two structural results after full `50`-layer Qwen + `TokenRefiner` (`5376`-D) evaluation:

- **Why Sauers' Row-2 Fourier prior beats Row-1 raw pixels on Pole-A hygiene:** Unregularized `noir_rawpx` overfits the ViT harder (`vit_cos = +0.4235 -> PR5376 cos(mu_d) = +0.1479`), **but achieves `0.0%` Pole-A suppression** (`pr5376_vis_pole_a_energy` *rises* from `0.0485` gray to `0.0567`, lighting up harsh artifact words `alarm, chop, segmented, razor` in `J-Lens`). Smooth Fourier+jitter `noir_smooth` reaches `PR5376 cos(mu_d) = +0.1243` (vs. `+0.0354` phase-scrambled control) while **cutting Pole-A baseline energy by `45.3%` (`0.0485 -> 0.0266`)** (`42.4%` on `claymation_stopmotion_smooth`, `52.3%` on `reverb_cathedral_smooth`).
- **Cross-modal vision-tower inversion (`Audio` vector → Gothic cathedral geometry):** Even though `reverb_cathedral` is an **acoustic `Audio`-bus control vector**, optimizing an image through `Qwen3-VL-32B`'s vision tower (`PR5376 cos(mu_d) = +0.0855` vs. `-0.0820` gray/scrambled = **`+0.1675` net swing**, `J-Lens`: `front, foreign, elaborate, central, tall`) spontaneously draws **ribbed Gothic stone vaulting, pointed arches, and fresco dome ribs** — visually materializing the physical space that produces long reverberation.

### 3.3 Stage-2 H3 DiT A/B (`19` Arms, `seed = 730451892`): What Pure Vision Tokens Can and Cannot Do

| Regime (`90f @ 24 fps`, `1344×768`, Pika 6-Step) | Key Measured Comparison (MP4 Visually & Audibly Verified) | Empirical Verdict |
| :--- | :--- | :--- |
| **1. Bare Zero-Text `fl2va` (`use_vae = False`, `""` + talisman vs. 2D-FFT phase-scrambled ctrl)** | **`v0_noir_bare` vs. `v0_noir_scram`:** cuts saturation **`4.0×` (`0.2809 -> 0.0714`)** and neutralizes skin-tone warmth (`R−B: +11.63 -> +0.25`), rendering silver-gray monochrome macro silhouettes on wet glass + tense strings/hiss (`hf2k = 0.205`) vs. a warm-lit woman speaking in denim.<br>**`v0_clay_bare` vs. `v0_clay_scram`:** renders matte terracotta clay relief creatures crawling on stone (`lap = 38.62` vs. `18.69`) + hollow flute melody (`451.5 Hz`, `ac250 = +0.391`) vs. a live-action acoustic guitarist.<br>**`v0_reverb_bare` vs. `v0_reverb_scram`:** decodes a **vaulted Gothic cathedral nave with stained-glass windows, arches & purple/gold frescoes (`hist_inter = 0.747`) + reverberant orchestral/choral hall swell (`-31.84 dBFS`, `tail = -2.16 dB`, zero speech)** vs. a white studio makeup brush clip over dry pseudo-speech (`-13.98 dBFS`). | **VERIFIED (`100%` Door-1 cross-modal transfer):** `264` Layer-50 `tag=0` vision tokens steer both `24 fps` scene medium/architecture and `40 Hz` audio with zero text and zero VAE latents. *(Note: without nouns, `noir` dark spots read pareidolically as macro insects rather than a narrative detective.)* |
| **2. Opposing Explicit Prose (`v1_warm_cafe_*`, `use_vae = False`)** | Appending `noir_smooth` (`v1_warm_cafe_noir_vis`) or `noir_rawpx` (`v1_warm_cafe_noir_rawpx`) to `WARM_CAFE_PROMPT` (*"golden afternoon window light, rich honey-oak tables... mustard-yellow knit cardigan"*) leaves the golden sunlit cafe intact (`sat: 0.3652 -> 0.3690 / 0.3656`, `R−B: +31.21 -> +35.68 / +31.71`). | **BOUNDARY (Explicit Prose Overrides `tag=0` Vision Tokens):** Vision tokens sit *beside* `K_txt` without erasing conflicting colour words. Overriding explicit Pole-A prose requires **`MiniMaxH3Steer` Subspace Erasure** (`(I - V_r D V_r^T)`) on the text tokens. |
| **3. Cross-Modal `QueryRouter` (`v2a_qr_reverb_in_audio`, `a2v = 0.0`)** | Routing `Q_vid` to `warm_cafe_base` and `Q_aud` to **bare zero-text** `v0_reverb_bare` locks the sunlit cafe woman (`sat = 0.3667`) and lowers audio centroid (`1167.9 -> 579.1 Hz`, `tail: -30.38 -> -12.17 dB`), **but turns `<d>` English speech into unintelligible babble**. | **BOUNDARY (`cond_b` Must Keep `<d>`):** Routing `Q_aud` away from `cond_a` strips `<d>...</d>` unless `cond_b` also carries the dialogue transcript. |
| **4. `<Picture 1>` `ref2va` VAE Ladder (`r0..r5`: `ep = 1.00`, `0.33`, `0.15`, `use_vae = False`)** | Under `retention_analysis: attribute_transfer` cafe prose, **zero rainbow/Fourier blob pasting occurs even at `ep = 1.00`** (abstract talismans have no human face/pose for `B00–B24` copy heads to lock onto). Switching `<Picture 1>` from `sauers_qwen_happy` (`r0..r2`) to `noir_smooth` (`r3..r5`) **cools cafe warmth by `-6.0` `R−B` (`+24.2 -> +18.2`) and cuts `sat` (`0.318 -> 0.290`)** into overcast slate light with clear English `<d>` speech (`-13.98 dBFS`). Across `6 -> 2 -> 1 -> 0` VAE steps, **`use_vae = False` (`r2`, `r5`) matches `ep = 1.00` (`r0`, `r3`)** (`noir sat 0.290` vs. `0.292`) while running `~10%` faster (`29.2 s` vs. `32.4 s`) and avoiding extra-cup/window-script VAE nudges. | **VERIFIED (`use_vae = False` Door-1 Sufficiency for Abstract Style Maps):** For non-figurative style/mood talismans on `ref2va`, `Qwen3-VL` `tag=0` vision tokens carry the full stylistic shift; `H3-VisualVAE` (`Door 2`) is only needed when copying concrete `<Subject>` geometry or faces. |

### 3.4 Three Additional Lessons From `@Sauers_`'s `Qwen` Studies That Map Directly to H3

1. **Continuous spatial/kinematic coordinate subspaces in `Qwen` (`body` somatotopy → H3 spatial steering):** Sauers showed that frozen `Qwen` Layer-30 activations encode a linear somatotopic body map that generalizes zero-shot to held-out joints (`right knee`, $p < 0.001$ vs. room-map control) and drives a physics-simulated robot arm at `50 Hz`. Because H3 taps `Qwen3-VL-32B` at Layer `50`, spatial/anatomical directions exist linearly inside H3's conditioning stream before `B45 H43` and `DEFAULT_CONTRAST_HEADS` (`self_attention.md`) bind them to `(t, y, x)` video patches.
2. **Soft-token system-prompt veto (`La table.` control → H3 `TokenRefiner` / `MiniMaxH3Steer` scoping):** Even `32` learned soft vectors trained to maximize Qwen's experiential self-reports yield `"La table."` when asked an explicit unrelated task (*"translate 'table' into French"*). That is the exact LLM counterpart of our `v1` / `j2b` Prose-Override Law: context-prefix soft tokens (or `tag=0` vision tokens) act as a **prior**, whereas explicit task/scene prose acts as a **hard likelihood constraint** unless the conflicting text subspace is projected out via `MiniMaxH3Steer`.
3. **Probe hygiene (`"Suffering vs. Happy"` confound → H3 Gate B/D pair hygiene):** Sauers demonstrated that contrasting `"suffering"` prompts against generic neutral prompts mostly learns a `"not-happy / intense prose"` confound rather than a true valence axis — mirroring our `cos = 0.72` shared `"anti-mundane"` Pole-A confound solved by length-matched Gate B (`med_fd >= 10`), Gate D contradiction lint (`h3_pair_compiler.py`), and per-slider `ROS` orthogonalization (`h3_steering_and_architecture.md`).

---

## 4. Practical Decision Matrix: Which Transformation Lever Should You Use?

| Goal | Best H3 Mechanism | Why (Verified on Silicon) |
| :--- | :--- | :--- |
| **Transport `fl2va`/`ref2va` control vectors + rank-8 `erasure.vr` onto `MiniMax-H3-Image`** | Shipped `J_ref_h3_image @ J_wiener_<src>` + QR (`steering/nodes.py:2114-2180`, `c_j_wiener_bridge`) or Union-Subspace Polar $Q$ (`e_platos_key_kfold`) | Preserves exact $V_r V_r^\top = I_8$ (`Grassmann = 0.413–0.414`, `cos(mu_d) = 0.852–0.862`), avoiding both the legacy `1D`-only drop (`0.000`) and naive `204`-anchor SVD's `5,172`-D nullspace scramble (`0.183`). |
| **Share control vectors between `fl2va` and `ref2va`** | Direct identity (`a_identity`, shipped `S3` rule) | `Linear CKA = 0.9985`, `cos(mu_d) = 0.9890`, `Grassmann = 0.9234` — beats `5120`-D round-trip (`0.9148`). |
| **Monitor/classify prompts or vectors across `fl2va`, `ref2va`, `h3_image`, and `5120`-D `encoder` with one lightweight probe** | `204`-Anchor `arccos` coordinates + §C.11 target-anchor norm | `100%` Top-1 cross-family retrieval (`26×` smaller), `0.9959` AUROC (`93.1%` acc) on `h3_image`, and `0.9902` AUROC zero-shot on `5120`-D `encoder`. |
| **Audit whether a LoRA or refiner update altered local concept neighborhoods** | `DiffKNN` (`k = 10` Jaccard/Recall + excess BCE) alongside `Linear CKA` | Catches `26%–41%` local neighborhood turnover where `Linear CKA` saturates at `0.92–0.98`. |
| **Visualize what an H3 control vector (visual or `Audio`-bus) "looks like" to `Qwen3-VL-32B`, or steer zero-text / `attribute_transfer` scenes via an image talisman** | `Row 2` Fourier+jitter synthesis on resident `fp32` `sdclip.visual` + **`use_vae = False` (Door 1 only)** | Suppresses Pole-A baseline energy by `42%–52%` (`~12 s/image`), transfers chromatic/medium/hall priors with zero `H3-VisualVAE` overhead (`~10%` faster), and avoids `use_vae=True` window-text/prop nudges. |
| **Override explicit opposing lighting/color/style words already written in a prompt** | `MiniMaxH3Steer` (`add_norm_matched_erasure`) | Vision tokens (`tag=0`) cannot erase explicit `K_txt` adjectives (`v1` Prose-Override Law); subspace erasure removes Pole-A directly from the text stream. |

---

## 5. Run It Again

From the repo root with ComfyUI's `.venv` Python (`set -a; . ./h3.env; set +a`):

- **CPU *Plato's Key*, Bakker `204`-anchor `arccos` monitors, zero-coordinate bridge & `DiffKNN` (`~111 s`, `CUDA_VISIBLE_DEVICES=""`):**
  `data/universal_transform_2026-12-01/run_platos_key_and_anchor_probes.py` → `data/universal_transform_2026-12-01/platos_key_metrics.json`
- **GPU Stage-1 `Qwen3-VL-32B` vision-tower feature-map ("talisman") synthesis (`~103 s`, `2.4 GB` VRAM):**
  `data/universal_transform_2026-12-01/synthesize_vision_tower_talismans.py` → `data/universal_transform_2026-12-01/talisman_synthesis_metrics.json` + `$H3_OUTPUT_DIR/Video/universal_transform_2026-12-01/talismans/`
- **GPU Stage-2 `19`-arm matched-seed (`730451892`) `fl2va` (`use_vae=False`) & `ref2va` (`<Picture 1>`) DiT A/B (`~825 s`):**
  `data/universal_transform_2026-12-01/run_vision_tower_dit_ab.py` → `data/universal_transform_2026-12-01/vision_tower_dit_ab_metrics.json` + `$H3_OUTPUT_DIR/Video/universal_transform_2026-12-01/`
- **Editorial proof boards (`docs/assets/`):**
  `data/universal_transform_2026-12-01/build_universal_transform_boards.py --all`
