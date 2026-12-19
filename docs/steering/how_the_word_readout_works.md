# How the Word Readout Works

Last updated: 2026-12-19 (updated for post-`34e5a7c0` pure-v3 mid-layer `inspect` via `mu50`; legacy 1D post-refiner nodes retired).

> **Direct `mu50` decoding for v3 mid-layer files (`steering/xray.py::decode_safetensors`):** `MiniMaxH3SteerEncoder` vectors (`models/control_vectors/midlayer/<stem>__qwen3vl_l15_36.safetensors`, `format = "h3-midlayer-vector/2"`) store an encoder-cut summary direction `mu50` (`layers.49`, `5120`-d) directly. `bench/control_vectors.py inspect <stem>` decodes `mu50` straight through `J_49_to_63` on CPU and reports the peak layer, pair agreement, and stratified erasure anchors—no `TokenRefiner` inversion needed. See [`encoder_steering_v3_and_recipes.md`](encoder_steering_v3_and_recipes.md), section 2.

The word readout turns a control vector into two short lists of English words: what the vector pushes toward
and what it pushes away from. In this repo it is called the J-Lens. For what to call it elsewhere, and how it
sits beside control vectors and edit guidance, see
[`which_tool_and_what_to_call_it.md`](which_tool_and_what_to_call_it.md).

This page follows one vector, `film_16mm_1974`, through the readout. The math is in
[`research/2026-11-06_j_lens_and_refiner_jacobian.md`](research/2026-11-06_j_lens_and_refiner_jacobian.md)
and is not repeated here.

---

## 1. Try it

From the repo root, with the ComfyUI venv's python. It runs on the CPU and loads no model.

```bash
CUDA_VISIBLE_DEVICES= <comfy-venv-python> bench/control_vectors.py inspect film_16mm_1974
```

You can pass a bare stem (resolved automatically to `models/control_vectors/midlayer/film_16mm_1974__qwen3vl_l15_36.safetensors`) or an explicit `.safetensors` path.

Look for the two X-Ray summary lines in what it prints:

- `(+)`: the words the vector pushes toward (for `film_16mm_1974`, words like `"vintage"`, `"dated"`, and `"faded"`).
- `(-)`: the words it pushes away from (words like `"cinematic"`, `"lighting"`, and `"sleek"`).

That is the whole readout. The rest of this page is how those two lists are made.

---

## 2. The four steps

### Step 1: H3 throws away the layers that speak

H3's text encoder is a language model with its top cut off. H3 takes the encoder's state part of the way up
and hands it to the video model. The layers above that point, and the head that turns a state into words, are
not in the shipped encoder file at all. [`../steering.md`](../steering.md) section 2 describes
the two text stages, and section 10 of
[`research/2026-11-12_chain_lens_digest_and_experiment_plan.md`](research/2026-11-12_chain_lens_digest_and_experiment_plan.md)
has the command that shows which encoder files carry a head.

So there is nothing in the running pipeline that can say what a state means in words.

### Step 2: one matrix stands in for the missing layers

The full encoder does have those layers. Once, ahead of time, it was worked out how a small change at the cut
moves the full encoder's final output, averaged over a set of prompts. The result is one matrix,
`J_49_to_63` in the bundle file `<comfy>/models/j_lens/j_lens_h3.safetensors`.

Multiplying a direction by that matrix gives a fair guess at what the missing layers would have done with it.
It is an average, so it is a guess that holds on the whole and can miss in any one case.

### Step 3: v3 mid-layer vectors sit at the cut (and legacy post-refiner vectors map back)

Because Steering v3 (`MiniMaxH3SteerEncoder`) acts inside `Qwen3-VL-32B` (`L15..L36`) and saves its `layers.49` summary `mu50` (`5120`-d), a v3 vector already sits at the encoder cut and feeds straight into `J_49_to_63`.

*(Historical / cross-space note: the older retired 1D post-refiner node added vectors one stage later, after the `5376`-d `TokenRefiner`. The J-Lens bundle still stores per-family Wiener inverse matrices `J_wiener_fl2va`, `J_wiener_ref2va`, and `J_wiener_h3_image` so `steering/xray.py` can also decode legacy post-refiner `.safetensors` files and blend post-refiner/encoder targets inside `bench/control_vectors.py talisman`.)*

### Step 4: score every word, and keep the top few

The readout has a fixed list of whole single-token English words. For each one it asks how much more likely
the vector makes that word at the end of a few fill-in-the-blank prompts, such as a sentence that stops at
"The lighting, color palette, contrast, and film stock look". It compares against two things: the same prompt
with no vector, and the same prompt with the vector reversed. A word is scored by the smaller of those two
gains, so it has to rise against both. The best few are the "toward" list. Doing the same with the vector
reversed gives the "away" list.

The code is `steering/xray.py::decode_vector`.

---

## 3. Three uses of the same machinery

- **Read.** What section 1 did: `bench/control_vectors.py inspect <stem>` runs `steering/xray.py::decode_safetensors` (and `steering/xray.py::decode_vector`, `steering/xray.py::check_b_side_alignment`) on CPU to audit `mu50`, pair agreement, and stratified erasure anchors.
- **Preview hold scrubs on CPU.** Pass `--hold <peer_stem>` or `--hold-words "amber, sepia"` to `bench/control_vectors.py inspect` (`steering/xray.py::apply_soft_holds`) to test nuisance-word removal before committing a permanent `[[hold]]` block to the concept `.toml` and running `build-midlayer --force`.
- **Synthesize CPU word targets (`talisman` / `steering.xray`).** Run the linear map backward via `steering/xray.py::synthesize_from_words` (exposed via `bench/control_vectors.py talisman --words ...` and `python -m steering.xray --from-words ...`) to inspect or visualize a word list as a `512x512` vision-tower feature map. *(The legacy 1D `MiniMaxH3WordVector` node and `bench/control_vectors.py words` CLI were retired in `34e5a7c0`.)*

[`j_lens_diagnostics_and_word_lab.md`](j_lens_diagnostics_and_word_lab.md) has the settings for each.

---

## 4. What it cannot see

- **Only whole single-token words.** A term the tokenizer splits into pieces is not on the list, so the
  readout cannot say it. [`j_lens_diagnostics_and_word_lab.md`](j_lens_diagnostics_and_word_lab.md) section 3
  names some.
- **No order and no relations.** It gives a bag of words. It cannot say who does what to whom.
- **What the encoder would have said, not what the DiT does.** The video model never runs the missing layers.
  The words are evidence about what the video model is handed. Only a render shows what it makes of it.
- **Close neighbors.** Two vectors that overlap read alike. `film_16mm_1974` is the example: with the bundle
  as it stood before 2026-11-12 its "toward" list included "tape", and blind judges took it for the VHS
  vector.
  [`../../../bench/results/2026-11-12_control_vector_readout_blind_score.md`](../../bench/results/2026-11-12_control_vector_readout_blind_score.md),
  sections 6.4 and 7.3.
- **The words move when the bundle is rebuilt.** The same record, section 8.4. A readout quoted in a document
  is true of the bundle it was read with.
- **Only part of a vector.** A vector built from a vector's own words points at it and is still some way
  from it, and part of every bank vector is a direction the whole bank shares.
  [`../../../bench/results/2026-11-12_control_vector_word_share.md`](../../bench/results/2026-11-12_control_vector_word_share.md),
  sections 3 and 3.1.
