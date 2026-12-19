# Building Pairs and Mid-Layer Control Vectors (Steering v3)

Last updated: 2026-12-19 (updated for post-`34f222de` / `34e5a7c0` pure-v3 `MiniMaxH3SteerEncoder` extraction in `steering/midlayer.py` and shared math in `steering/math_ops.py`; legacy 1D post-refiner build commands and in-graph builder nodes retired).

A MiniMax H3 Steering v3 control vector is a per-layer `Qwen3-VL-32B` mid-layer bundle (`L15..L36`, `5120`-d) extracted from matched contrastive prompt pairs (`Pole B - Pole A`) in `float64`, scrubbed per layer of any declared `[[hold]]` nuisance subspace via SVD/Gram-Schmidt projection, weighted by empirical PairCos SNR, paired with stratified Pole-A Contrastive-PCA erasure anchors, and saved as one universal ~460 KB file in `models/control_vectors/midlayer/<stem>__qwen3vl_l15_36.safetensors` (`format = "h3-midlayer-vector/2"`). One file works identically across `video` (`t2va`, `fl2va`, `ref2va`, Base & Pika) and `h3_image` with zero DiT pass required at build time.

---

## 1. The v3 mid-layer extraction pipeline (`steering/midlayer.py`)

Every `.toml` concept bank passes through one shared encoder-only pipeline:

1. **Pair loading & Gates A–D linting** ([`steering/data.py`](../../steering/data.py)): `steering/data.py::load_pairs` parses `[[pair]]`, optional `[[hold]]`, and `[routing]` (`steering/data.py::parse_routing_table`), and `steering/data.py::lint_pair_set` audits prefix variation, boundary diffs, dialogue tags, and baseline-state leakage. Pair `.toml` banks are discovered across `prompt_bank/control_vectors/` (tracked), `data/control_vectors/` (local untracked), and any `os.pathsep`-delimited directories in `H3_EXTRA_CV_DIRS` (`bench/control_vector/helpers.py::_extra_cv_toml_dirs`).
2. **Encoder-only mid-layer capture (`L15..L36` + `L50`)** ([`steering/midlayer.py::extract_midlayer_vectors_batch`](../../steering/midlayer.py)): encodes every `(a, b)` pair and `[[hold]]` pair through `Qwen3-VL-32B` (`5120`-d) via `h3_lens.py`, holding Row `0` (attention sink) bitwise at `0.0x` and isolating the differing span (`diff_span`) per pair. No DiT checkpoint or LoRA needs to be loaded.
3. **Per-layer holds, SNR weighting, & stratified Pole-A erasure** ([`steering/midlayer.py`](../../steering/midlayer.py), [`steering/math_ops.py`](../../steering/math_ops.py)):
   - Computes mean `B - A` per layer (`steering/math_ops.py::mean_difference`), builds per-layer orthonormal `[[hold]]` bases (`steering/math_ops.py::hold_basis`), and projects holds out of both `u_hat[l]` (`steering/math_ops.py::project_out`) and the Pole-A erasure inputs (`steering/math_ops.py::orthogonalize_erasure_against_holds`).
   - Computes water-filled PairCos SNR layer weights (`steering/midlayer.py::_compute_snr_layer_weights`, `MIDLAYER_SNR_GAMMA = 1.5`, capped at `MIDLAYER_MAX_LAYER_WEIGHT = 2.0`, mean `1.0`) and median extraction `body_norm[l]` so `strength = 1.0` lands at `0.039 * body_norm[l]` (`rel_L50 ~ 0.41-0.44`).
   - Selects up to `MIDLAYER_ERASURE_ANCHOR_COUNT = 6` stratified anchor layers (`steering/midlayer.py::_select_stratified_anchor_layers`) and builds Contrastive-PCA Pole-A erasure subspaces (`steering/midlayer.py::_build_midlayer_layer_erasure`, `steering/math_ops.py::build_pole_a_erasure`, max rank `MIDLAYER_ERASURE_MAX_RANK = 4`) whenever `len(pairs) >= MIDLAYER_ERASURE_MIN_PAIRS (6)` (unless `--no-erasure` is passed).
4. **Saving & staleness tracking** ([`steering/midlayer.py::save_midlayer_vector`](../../steering/midlayer.py), [`bench/control_vector/build_cmd.py`](../../bench/control_vector/build_cmd.py)): writes `models/control_vectors/midlayer/<stem>__qwen3vl_l15_36.safetensors` with `h3_midlayer_json` metadata recording the `.toml` SHA-256, `[routing]`, metrics, and erasure config so `bench/control_vectors.py status` detects stale banks automatically.

---

## 2. Diff-span extraction and Gates A–D pair rules

![Diff-span extraction vs whole-scene dilution](assets/diff_span_extraction.svg)

When a 120-token scene prompt differs only in a 10-token clause (`Pole A` vs. `Pole B`), pooling over the whole scene dilutes the contrast norm by `2x–8x`. Mid-layer extraction isolates the differing span (`[first_diff : end_diff]`) on each pair while keeping Row `0` and dialogue/tag tokens out of the pool.

> **Gates A–D prefix & baseline rules (`steering/data.py::lint_pair_set`):** Because `Qwen3-VL` is causal, keep grammatical lead-in words identical per pair so `first_diff` lands cleanly on the contrasting content words, **vary scene prefixes across pairs** (**Gate B** requires `med_fd >= 10` words ahead of the diff), avoid boundary-append `, while ...` diffs (**Gate A**), and **never leak Pole-A baseline state adjectives (`warm`, `sunny`, `bright`, `glossy`, `steering/data.py::_BASELINE_STATE_WORDS`) into shared non-`<d>` prefixes** (**Gate D**, using `steering/data.py::_DIALOGUE_SPAN_STRIP_RE` so dialogue lines inside `<d>...</d>` do not false-positive).

---

## 3. What makes a vector work vs. wash out

Our renders exposed sharp laws governing contrastive pair design that carry directly into Steering v3:

### Coherent single-mechanism contrasts build strong vectors
When all 8–10 pairs describe the **same physical, optical, acoustic, or material phenomenon** across diverse scenes, scene-specific nouns (`alley`, `kitchen`, `harbor`, `man`, `kettle`) cancel out in the mean while the target mechanism reinforces:
- `film_16mm_1974`: every pair contrasts clean modern digital capture against 1974 16mm celluloid grain, halation, and gate weave -> crisp optical look across any shot.
- `pyro_chain_explosions`: every pair contrasts calm ambient backgrounds against erupting fireball shockwaves, flying embers, and concussive sub-bass -> synchronized explosions + audio across any shot.
- `claymation_stopmotion`: every pair contrasts live-action surfaces against hand-sculpted plasticine clay with thumbprint ridges and 12-fps stepped motion -> full stop-motion material conversion.

### Grab-bag noun averages cancel into vague mood tint (`wardrobe_1970s` lesson)
When pairs average **mutually incompatible concrete targets** under an umbrella label, the concrete nouns cancel each other out:
- On 2026-11-11, `wardrobe_1970s` averaged 6 pairs going from plain modern clothes to **six different 1970s outfits**.
- **J-Lens readout caught the failure immediately**: `vintage (+1.82), psychedelic (+1.38), nostalgic (+1.34), disco (+1.20)`—with **zero garment words** surviving in the top ranks.
- **Rules of thumb**:
  1. Run `bench/control_vectors.py inspect <stem>` after building to audit the J-Lens top `(+)` / `(-)` words on `mu50` (`steering/xray.py::decode_safetensors`, `steering/xray.py::check_b_side_alignment`). If your target words drop out of `(+)` or fixed Pole-A nouns dominate `(-)`, rewrite the pairs or rotate Pole-A baselines before rendering.
  2. **Rotate Pole-A baselines**: repeating one specific baseline noun phrase on Pole A across all pairs bakes those nouns into `(-)` and narrows erasure coverage.
  3. For **exact multi-attribute clothing/prop swaps on a subject**, use [`MiniMaxH3EditGuider`](../edit_guidance.md) instead of pooling a vector.

### The Pole-A Coverage Law (`erasure_vr` needs diverse baselines)
For stratified Pole-A erasure (`MIDLAYER_ERASURE_MIN_PAIRS = 6`, default `8..10` diverse pairs), Pole-A clauses span the baseline subspace that gets softened when a user's prompt contradicts the steered concept:
- **Vary conflicting baseline facets across Pole A:** If you build `noir`, make Pole A span *sunlit daylight*, *warm tungsten lamps*, *golden-hour amber*, *saturated clothing*, and *soft natural skin tones* across 8–12 pairs—not 10 near-identical copies of `"lit by natural light"`.
- Keep surrounding scene settings varied so erasure anchors do not spend rank erasing a single repeated backdrop.

---

## 4. Scrubbing correlated side effects with `[[hold]]`

![Gram-Schmidt orthogonal hold projection](assets/sculpt_and_orthogonal_hold.svg)

Many concepts drag along an unwanted correlate in Qwen3-VL's representation space (e.g., `1974 16mm film` naturally pulls warm amber color cast alongside grain and halation; `cursed CCTV` naturally pulls panicked crowd chaos).

1. **Permanent build-time `[[hold]]` blocks inside the `.toml` pair file** (the canonical v3 path):
   ```toml
   [[hold]]
   name = "warm_colour_cast"
   a = """... neutral daylight color balance ..."""
   b = """... heavy warm amber-yellow tungsten color cast ..."""
   ```
   `extract_midlayer_vectors_batch` builds a per-layer orthonormal `[[hold]]` basis (`steering/math_ops.py::hold_basis`) and projects it out of both `u_hat[l]` (`project_out`) and the stratified Pole-A erasure anchors (`orthogonalize_erasure_against_holds`) before saving. Compare `film_16mm_1974` vs. `film_16mm_1974_neutral` (grain and gate weave stay; amber cast disappears).
2. **CPU diagnostic hold preview before rebuilding (`inspect --hold / --hold-words`)**:
   ```bash
   CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python bench/control_vectors.py inspect \
     film_16mm_1974 --hold-words "amber, sepia" --hold-alpha 1.0
   ```
   Lets you test whether projecting out a word or peer vector cleans up the J-Lens readout on CPU before adding a `[[hold]]` block to the `.toml` and re-running `build-midlayer --force`.
3. **Automatic stacking Peer-ROS at runtime**: when multiple `MiniMaxH3SteerEncoder` nodes are chained on the `CLIP` wire, `steering/midlayer.py::midlayer_steer_context` automatically projects each vector's Pole-A erasure orthogonal to peer vectors' push directions (`u_hat`) without requiring manual hold wires.

---

## 5. Building, auditing, and visualizing v3 vectors (`bench/control_vectors.py`)

### Step 1 — Author or repair a 10-pair `.toml` (`generate-pairs`)
```bash
/path/to/comfy-venv/bin/python bench/control_vectors.py generate-pairs \
  "clean daylight live action -> 1974 16mm celluloid film with halation and gate weave" \
  --name my_16mm_stock --save-toml
```
Defaults to `heylook` (or `--llm-provider transformers|exllamav3`), validates Gates A–D automatically, and supports `--from-concept <toml>` and `--repair <toml>`.

### Step 2 — Build one vector or the entire bank (`build-midlayer`)
```bash
# Single stem or .toml path:
/path/to/comfy-venv/bin/python bench/control_vectors.py build-midlayer film_16mm_1974

# All tracked, local (data/control_vectors/), and H3_EXTRA_CV_DIRS banks (skips up-to-date files):
/path/to/comfy-venv/bin/python bench/control_vectors.py build-midlayer --all
```
Key flags (`bench/control_vector/cli.py`): `--layers 15..36`, `--body-frac 0.039`, `--snr-gamma 1.5`, `--max-layer-weight 2.0`, `--no-erasure`, `--erasure-anchors 6`, `--erasure-rank 4`, `--force`.

### Step 3 — Check staleness and inspect on CPU (`status`, `inspect`)
```bash
CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python bench/control_vectors.py status
CUDA_VISIBLE_DEVICES= /path/to/comfy-venv/bin/python bench/control_vectors.py inspect \
  film_16mm_1974 --prompt prompt_bank/t2va_sitcom_kitchen.txt
```
Pass `status --rebuild-stale` to rebuild any stale or missing vectors and fix `0664` group permissions in one step.

### Step 4 — Optional vision-tower feature-map visualization (`talisman`)
```bash
/path/to/comfy-venv/bin/python bench/control_vectors.py talisman film_16mm_1974 --save-scrambled
```
Synthesizes a `512x512` `Qwen3-VL-32B` vision-tower feature map from any built mid-layer vector (or `--words`) in ~2.4 GB VRAM (or 0 GB with `--dry-run`).

*(Historical note: legacy 1D post-refiner build methods — `build`/`from-toml`, `from-prompt`, `make`, `make-media`, `words`, `sculpt`, `h3_pair_compiler.py`, `steering/encode.py`, `steering/extract.py`, and the in-graph `MiniMaxH3MakeControlVector` / `MiniMaxH3MakeMediaControlVector` nodes — were retired in `34e5a7c0` when the repo standardized on universal v3 mid-layer encoder steering.)*
