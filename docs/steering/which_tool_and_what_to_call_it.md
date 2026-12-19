# Which Tool Is Which, and What to Call the Word Readout

Last updated: 2026-12-19 (updated for post-`34e5a7c0` pure-v3 `MiniMaxH3SteerEncoder`; legacy 1D post-refiner nodes retired).

> **Pure-v3 stack (`34e5a7c0`):** encoder steering (`MiniMaxH3SteerEncoder`, [`steering/midlayer.py`](../../steering/midlayer.py)) is the sole concept-steering node across `video` and `h3_image`. The legacy 1D post-refiner nodes (`MiniMaxH3Steer`, `MiniMaxH3WordVector`) were retired; reference lifecycle lives in standalone `MiniMaxH3ReleaseReferences` ([`release_references.py`](../../release_references.py)). Where every tool sits along one render: the diagram on [`encoder_steering_v3_and_recipes.md`](encoder_steering_v3_and_recipes.md).

This pack has four prompt/concept tools that get mentioned together: **Prompt Expander**, **Encoder Steering (Control Vectors v3)**, **Edit Guidance**, and the **Word Readout (J-Lens)**. Prompt Expander authors complete `1x` prompts; Encoder Steering and Edit Guidance steer renders; J-Lens reads vectors and synthesizes diagnostic word/talisman targets on CPU.

Read this page first if you are explaining the pack to someone else. For Steering v3 and the 4-channel recipe resolver see [`encoder_steering_v3_and_recipes.md`](encoder_steering_v3_and_recipes.md). For the Pole-A erasure math heritage see [`how_pole_a_erasure_works.md`](how_pole_a_erasure_works.md). For the step-by-step mechanism of the word readout see [`how_the_word_readout_works.md`](how_the_word_readout_works.md). *(Early Q&A examples archived in [`../archive/2026-11-12_control_vector_worked_examples.md`](../archive/2026-11-12_control_vector_worked_examples.md).)*

---

## 1. The four, side by side

| | Video Prompt Expander (`MiniMaxH3PromptExpander`) | Encoder steering v3 (`MiniMaxH3SteerEncoder`) | Edit guidance (`MiniMaxH3EditGuider`) | Word readout (J-Lens) |
|---|---|---|---|---|
| **What it is** | Local `heylook` authoring (`@extend:prepend\|append` overlays, trailing `ref_end_percent`) + Python grammar contract ([`h3_prompt_contract.py`](../../h3_prompt_contract.py)) | Per-layer directions across `L15..L36` with PairCos SNR weights + stratified Pole-A erasure + automatic Peer-ROS | Two prompts compared at every guided step | A CPU translator between a vector and English words |
| **Where it acts** | Before `Qwen3-VL` conditioning (writes the prompt itself) | Inside `Qwen3-VL-32B` (`L15..L36`) on the `CLIP` wire, before `TokenRefiner` and DiT | Inside the DiT's predicted update | Nowhere in the render (CPU diagnostics via `inspect`, plus `talisman` vision inversion) |
| **Built from** | Short scene idea + concept card + wired media/length | Paired contrast prompts (`.toml`) built once via `build-midlayer` (`models/control_vectors/midlayer/`, ~460 KB universal file) | Your `original` prompt and edits (`MiniMaxH3PromptEdit` or `MiniMaxH3AutoEditPrompt`) | The text encoder's weights, once, into `models/j_lens/j_lens_h3.safetensors` |
| **Render cost** | One `Qwen3-VL` + one `1x` `BasicGuider` pass | One model pass (`1x`), the same as no steering | A second model pass on every guided step (`2x`) | None. It runs on the CPU |
| **Good for** | Fresh multi-shot scenes, mutually exclusive lighting looks, wardrobe, blocking, dialogue | Reusable orthogonal film-stock, medium, material, motion, and acoustic dials (`midlayer/`), stackable on one `CLIP` wire across `video` and `h3_image` | Keeping an existing take/seed while tweaking wardrobe/props, `audio_only`, or a `[F, H, W]` mask | Checking a vector's `mu50` words before rendering (`inspect`), previewing `--hold-words` scrubs, or visualizing targets via `talisman` |
| **Cannot do** | Preserve step-0 latent trajectory of an unrelated existing render | Re-choreograph limbs, swap multi-sentence dialogue scripts, or unlock bright `<Picture 1>` garments while `MiniMaxH3ReleaseReferences.end_percent = 1.0` pins VAE color | Be saved and reused across arbitrary scenes | Replace 8–12 pair contextual `.toml` builds (`build-midlayer`) |

Where each lives in the code:

- **Video Prompt Expander (`1x` Easy Button)**: [`h3_prompt_expander.py::MiniMaxH3PromptExpander`](../../h3_prompt_expander.py) with [`h3_prompt_contract.py`](../../h3_prompt_contract.py). Design note: [`heylook_auto_edit_guidance_design.md`](heylook_auto_edit_guidance_design.md).
- **Encoder steering v3**: [`steering/midlayer.py::MiniMaxH3SteerEncoder`](../../steering/midlayer.py) (universal across `video` and `h3_image`, with modular composition in [`steering/recipes.py`](../../steering/recipes.py) and standalone reference release in [`release_references.py::MiniMaxH3ReleaseReferences`](../../release_references.py)). The hub page, [`../steering.md`](../steering.md), explains the full stack.
- **Edit guidance**: [`edit_guidance.py::MiniMaxH3EditGuider`](../../edit_guidance.py) with [`edit_guidance.py::MiniMaxH3PromptEdit`](../../edit_guidance.py) or [`auto_edit_prompt.py::MiniMaxH3AutoEditPrompt`](../../auto_edit_prompt.py). [`../edit_guidance.md`](../edit_guidance.md) has the dials and pass counts.
- **Word readout**: [`steering/xray.py::decode_safetensors`](../../steering/xray.py) / `decode_vector` reads, `steering/xray.py::apply_soft_holds` previews hold scrubs, and `steering/xray.py::synthesize_from_words` builds CPU word targets (used by `bench/control_vectors.py talisman --words`). *(Legacy 1D `MiniMaxH3Steer` and `MiniMaxH3WordVector` nodes were retired in `34e5a7c0`.)*

### How they relate

- Encoder steering (`MiniMaxH3SteerEncoder`) and Edit Guidance (`MiniMaxH3EditGuider`) compose cleanly: wire `MiniMaxH3SteerEncoder` onto only the `edited` `CLIP` branch of `MiniMaxH3EditGuider` to paint a concept inside a spatial/temporal mask (`workflows/h3_spatial_portal_pika_erasure_api.json`).
- Edit guidance uses no vector and no readout unless you wire `MiniMaxH3SteerEncoder` onto one of its `CLIP` inputs. It is a different mechanism with a `2x` pass cost.
- Neither a control vector nor edit guidance on text alone can pin an impact to an exact frame number or make a `<Picture 1>` subject reverse direction mid-shot while keeping its original facing: text tokens carry no frame coordinates. For timed beats and 2D `(x, y, face)` paths, use [`MiniMaxH3SoundCues`](../../sound_cues.py) and [`MiniMaxH3AppendSpriteTrajectory`](../../sprite_trajectory.py) with `0.33` selective release on `MiniMaxH3ReleaseReferences` ([guide](research/2026-11-12_sound_cues_dpad_and_033_release_law.md)).
- The word readout (`bench/control_vectors.py inspect`) is what you use on CPU to audit a built mid-layer vector's `mu50` words and preview `--hold-words` before committing a `[[hold]]` block to its `.toml` bank.

---

## 2. What to call the word readout

Inside the repo it is "J-Lens". In anything written for other people, do not use that name bare.

"J-lens" is the name of a published method from Anthropic, with properties its authors tested. The reading
notes are in
[`research/2026-11-12_chain_lens_refs/jlens_workspace_paper.md`](research/2026-11-12_chain_lens_refs/jlens_workspace_paper.md).
Ours shares its core idea and differs in ways that matter to a reader who knows the paper:

- **It reads steering directions.** The published lens reads a language model's hidden states to see what the
  model is about to say. Ours reads a control vector.
- **It sits in a text encoder inside a video model.** The upper layers it stands in for never run when H3
  makes a video. The video model takes the encoder's state part of the way up and discards the rest.
- **It adds two steps of its own.** One carries a vector back through the token refiner. The other scores
  words against a few fill-in-the-blank prompts.
- **It was fitted on far less data than the published recipe.** Compare section 2 of
  [`research/2026-11-06_j_lens_and_refiner_jacobian.md`](research/2026-11-06_j_lens_and_refiner_jacobian.md)
  with section 1 of the reading notes above.
- **The code that fitted its word half is not in the repo.** Section 17 of
  [`research/2026-11-09_control_vector_simplification_plan.md`](research/2026-11-09_control_vector_simplification_plan.md)
  records that, and rebuilding it is an open item.

### Wording to use

- **In full:** "a Jacobian-lens word readout for H3 control vectors, adapted from Anthropic's Jacobian lens
  (J-lens)".
- **For reading and scrubbing:** "the word readout".
- **For building a vector from words:** "a word vector".

Keep the two uses apart. "The J-Lens" has meant both in this repo, and they answer different questions: what
is this vector about, and make me a vector about this.

### Say plainly

- It is a linear approximation. It is not a trained model.
- It reports what the text encoder would have said next. It does not report what the DiT does with a vector.
- Only a render shows what a vector does.

---

## 3. What can be said with a source

Each of these has a dated record. Give the record with the claim, and do not copy its figures into prose.

- **Its words name most bank vectors, even against their nearest neighbors.** A judge who saw only a vector's
  words picked that vector's concept out of five near concepts for most of the bank. A random direction's
  words were almost never picked.
  [`../../../bench/results/2026-11-12_control_vector_readout_blind_score.md`](../../bench/results/2026-11-12_control_vector_readout_blind_score.md),
  sections 7 and 8.
- **It cannot tell some close neighbors apart.** The misses sit in a few tight groups, such as old video looks.
  The same record, sections 7.3 and 9.2.
- **A vector's own words point back at it, in part.** A word vector built from a vector's own readout is far
  closer to that vector than to any other, and still some way from it.
  [`../../../bench/results/2026-11-12_control_vector_word_share.md`](../../bench/results/2026-11-12_control_vector_word_share.md),
  section 3.
- **Rebuilding the bundle moved the words and not the score.** The blind-score record, sections 8.4 and 9.

### What has no source yet

- **Whether the part the words name is the part the DiT responds to.** Clips exist and wait for the owner's
  eye. The word-share record, section 6.
- **Whether a second judge model agrees.** Every pass so far used one.
