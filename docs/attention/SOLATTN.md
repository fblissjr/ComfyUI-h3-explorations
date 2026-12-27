# Sol-Attn on MiniMax H3

Sol-Attn ([arXiv 2607.24027](https://arxiv.org/abs/2607.24027)) is training-free
block-sparse attention. Each 64-token query block attends a routed subset of key
blocks exactly and covers the rest with one pooled term per block, so the whole
sequence still contributes to the softmax denominator.

## Spark-Attn on Sol's node, since 2026-12-15

Spark-Attn (arXiv 2611.24256, "Spark-H3", written for MiniMax-H3; kitchen #367)
keeps a fixed share of key blocks per query block, chosen after each head's keys
are regrouped by similarity, and summarizes the rest per query row. The owner
moved the shipped graphs to it on `MiniMaxH3Sol` itself: `selection` spark-attn
at `workflows/h3_config.py::SOL_SPARK` (keep 10 percent, Sol's window, block 49
dense, every conditioning row exact, quantizer plain), with the keys in
`SPARK_PER_GRAPH_KEYS` set per graph by `spark_recipe`. Which graphs is one rule,
`workflows/h3_config.py::spark_replaces_sol`; `bench/check_attention_defaults.py`
grades every graph against it and prints the count.

- **The renders behind it, one seed each.** Pika t2va and ref2va and base 16-step
  ref2va: keep 10 sampled faster per step than tau, and the owner saw no
  difference except one ref2va pair split a win each (Spark kept a held plate,
  tau kept the right cook in a later shot). Our node against core's node on the
  plate scene and on the dual-reference router split: same per-step speed, and
  the owner could not tell them apart. Sampler lines and clips:
  `data/results/2026-12-15_spark_pika_t2v_pair.md` (untracked).
- **Why our node and not core's.** Core's `BlockSparseAttention` replaces H3's
  block attention on its sparse steps (`comfy_extras/nodes_sparse_attention.py::h3_sparse_attention`)
  and never calls the attention hook, so our hook nodes (routers, Steer,
  ClauseVolume, SelfMaskRouter) would not act there; several refuse core's node
  outright ("not core chunked BlockSparseAttention" in `steering/hooks.py`,
  `steering/nodes.py`, `steering/spatial_query_router.py`, `steering/live_policy.py`).
  Our node makes the same kernel call from inside the hook:
  `bench/check_sol_node_equivalence.py`, `spark-attn through our override == core's spark-attn override`,
  is bitwise. It is not core's H3 producer path, which reuses the previous
  step's key means and value scales.
- **No rotation, no observer.** The kernel refuses `rotate`, `qk_balance`,
  `blk_cnt` and `tau_map` together with key grouping. `sol_attn_h3.py::spark_conflicts`
  refuses them before sampling, and a check case goes red if a kernel build
  starts accepting one. So Spark runs plain INT8, the setting that had the
  block 45 and 48 outliers rotation fixed (`docs/attention/h3_quant_policy.md`).
- **Reference pictures can go sparse too.** spark-attn's `reference_rows`
  "sparse" (`sol_attn_h3.py::spark_reference_plan`) does what core's
  `text_and_audio` does on its producer path: text and audio rows stay exact,
  and picture, video-reference and fl2va keyframe rows join the target video
  in the key-grouped sparse part. Our node reorders those prefix rows of q, k
  and v in place around the kernel call and puts them back; its row order and
  sinks equal core's plan (`bench/check_sol_node_equivalence.py`). On the
  old-man Pika scene it sampled as fast as core's version and faster than
  pictures exact, and the owner saw the face hold on both
  (`data/results/2026-12-15_spark_pika_t2v_pair.md`). It ships on
  picture and video ref2va (`workflows/h3_config.py::SOL_SPARK_PICTURE_REFS`,
  picked by `spark_recipe`); every other Spark graph states "exact", fl2va
  because its keyframes would move too and no render has covered that. The
  Spark-H3 authors' own node keeps pictures exact and sparsifies only
  reference video (`sparse_scope` joint-video).
- **Reference video keeps more, and base starts sooner (owner, 2026-12-23).**
  A graph with a reference video runs at
  `workflows/h3_config.py::SPARK_VIDEO_KEEP_PERCENT`: on a video edit, keep 10
  tore a banknote in a moving hand that exact rows drew whole. The larger keep
  drew it whole but late; naming the note and its path in the prompt put it on
  the source's timing (`data/results/2026-12-23_spark_video_ref_rows/`,
  untracked). So a video-edit prompt names the small objects that move, not only
  what changes. Graphs with a picture beside the video took the larger keep
  unrendered. A base graph with no reference video starts at
  `SPARK_BASE_START_PERCENT`, one dense step: the owner passed it on the
  stairwell ref2va scene (`data/results/2026-12-23_stairwell_sol_settings/`,
  untracked); t2va and fl2va took it unrendered. Dense blocks 45 and 48 on top
  of 49 looked the same there and cost time, so 49 stays alone. One scene and
  one seed each.
- **Two upstream top-k tests fail on this card.** `coderef/comfy-kitchen/tests/test_sol_attn.py`'s
  `test_topk_ties_over_select` and `test_topk_kernel_budget_excludes_sinks` fail
  with identical values on the stock comfy-kitchen 0.2.44 wheel and on our fork
  build: upstream's, on the top-k path Spark uses.

- **Frozen audio, since 2026-12-23** (owner, asked for without a render): the
  audio-freeze and beat-cut graphs take Spark. The frozen audio is the target
  audio's rows, which stay exact, and a guide picture pinned to a frame keeps
  every reference row exact, as fl2va's keyframes do. Lip sync and beat timing
  under Spark are unjudged.

- **ForecastCache and all non-probe Pika video workflows, since 2026-12-27**
  (owner): `ForecastCache` Base workflows and all non-probe Pika video
  workflows (control vectors, edit guidance, spatial director/HUD, depth beat
  masks, latent guides, sound cues, camera/sprite trajectories, and hidden
  preambles) ship on `MiniMaxH3Sol(selection="spark-attn", quantizer="plain")`.
  Synthetic `<Video N>` trajectory nodes (`MiniMaxH3AppendCameraTrajectory`,
  `MiniMaxH3AppendSpriteTrajectory`) join `SPARK_VIDEO_REF_NODES`, so those
  graphs keep `SPARK_VIDEO_KEEP_PERCENT` and do not lower Base `start_percent`.
  Graphs with `MiniMaxH3GuideLatent` stay on `selection.reference_rows="exact"`
  via `SPARK_KEYFRAME_NODES`.

**Tau stays, and this page stays its authority, wherever a graph carries
`<Audio N>` references/covers, masked V2V sources, `SaveLatent` (`savelat`),
or is a probe/candidate record** (`h3_probe_*`, `h3_candidate_*`, including the
Sol twins `workflows/_catalog.py::_SOL_TWIN_OF`). So the `h3-frontier` fork and
its `rotate` stay required for those workflows.

## Start here: this page, and the two it links to

**This is the Sol-Attn entry point and the authority.** It owns the knobs, the
sink, the ordering rules, and every Sol-Attn number measured on this box. Three
deep dives hang off it, each owning a topic this page deliberately does not:

| page | owns | do not |
|---|---|---|
| [`docs/archive/morton.md`](../archive/morton.md) | token order: block geometry, the curves, the capture analysis, the six-arm ordering sweep, the assumption chain | quote it against this page's config values |
| [`docs/attention/sol_upstream.md`](sol_upstream.md) | what upstream says: the paper, Sol-Engine's per-hardware H3 cells and its newer Sol-H3 packages (Sol-H3, Spark, the RTX 4090 cell), ComfyUI core's own `BlockSparseAttention`, the other ComfyUI packs. What we would adopt from it is this page's section "What Sana's newer H3 packages offer this card" | read any number there as comparable to ours |
| [`docs/research/sglang_h3_pipeline.md`](../research/sglang_h3_pipeline.md) §11 | **a second training-free block-sparse attention for H3**, sglang's SubBlock router, documented 2026-08-30. The nearest comparison target Sol has. It **cannot run on this box** -- its resolver rejects anything that is not compute capability 9.0, 10.0 or 12.0 and fails closed rather than falling back to dense, and this is sm_89 -- so it is a design comparison, not an arm. *Corrected 2026-11-04: SM120 was added by sglang `4e37882a93` (#37332, 2026-09-03; `coderef/sglang/python/sglang/multimodal_gen/runtime/platforms/cuda.py::_SubBlockSparseAttentionBackendResolver`). This line used to say "9.0 or 10.0".* That page owns it; do not restate its claims here |
| [`docs/core/h3_input_impacts.md`](../core/h3_input_impacts.md) | how canvas, frame count and Sol settings interact: the per-canvas Morton `3d` ranking over all 48 legal canvases, the `latent_t % 4` length effect, the token floor crossed with both axes, and block maps | read its geometry tables as a quality ranking |

Dated implementation and capture audit:
[`2026-09-03_sol_exact_pquant_and_base_capture.md`](../archive/2026-09-03_sol_exact_pquant_and_base_capture.md)
records how comfy-kitchen PR #150 relates to the installed kernel, why a
no-Sol Base16 capture is a dense-trajectory control rather than production
evidence, and what still has to be measured before choosing dense blocks.

The rule that keeps them from drifting, after `docs/attention/SOLATTN.md` and
`docs/archive/morton.md` spent a day asserting opposite Morton figures: **a number is
stated once, in the page that owns it, and everywhere else is a one-line verdict
plus a `Canonical:` link.** If this page and a deep dive disagree about
something the deep dive owns, the deep dive is right.

Repo-wide ledgers sit above all three: [`docs/ops/evidence.md`](../ops/evidence.md) for
claims that were measured and should not be relied on,
[`docs/ops/checks.md`](../ops/checks.md) for what is guarded,
[`docs/ops/open_experiments.md`](../ops/open_experiments.md) for what is deliberately not
measured.

## What the published method actually claims

Read 2026-08-16 at the depth recorded in
[`docs/attention/sol_upstream.md`](sol_upstream.md) -- abstract, ablation summary and
HTML, not the full PDF. Four things matter for how this page is read:

- **The contribution is the correction, not the routing.** Unselected blocks
  reuse their proxy scores rather than being dropped, and the paper's ablation
  shows that advantage **widening as sparsity rises**. So `centroid_tail` is the
  method's core claim, not the side knob this page treated it as.
- **`tau` is the paper's `beta`** in `t_i = mu_i + beta * sigma_i`, confirming
  what the CUDA source says it means -- **and the paper never sweeps it.**
  Ours is `workflows/h3_config.py::SOL_RECOMMENDED_CUDA`'s `tau`, the same
  value Sol-Engine defaults to since the 2026-08-20 change. Sana's newer
  packages go further and vary it per step; see "What Sana's newer H3 packages
  offer this card" below. *Corrected 2026-09-10:* this said "Nothing upstream
  adjudicates our 1.3 against Sol-Engine's 1.0", which stopped describing our
  value on 2026-08-20.
- **H3 is not evaluated anywhere in the paper.** The 4090 build, the H3 port and
  Morton are all work sitting on top of the published method.
- **No token reordering appears in it.** See [`docs/archive/morton.md`](../archive/morton.md).

**Two implementations exist and this page covers both.** As of 2026-08-14 the
CUDA one is what every shipped graph wires and what this repo measures against.
The Triton one is what every number older than that date was taken on, and it
was **DELETED on 2026-08-16** (commit `6872dfd`) after its last two
dependencies were removed. It is recoverable from
`github.com/kijai/ComfyUI-SolAttn_triton` at `842c4ea`; nothing in this tree
references it. This page still covers it because pre-2026-08-14 numbers were
taken on it and they are still quoted here. They are not interchangeable and
they do not share a knob vocabulary —
see `SOL_RECOMMENDED_CUDA` in `h3_config.py` for what the migration did and did
not carry over.

Everything here is single-machine (RTX 4090, sm_89), single-workload. The sage
baseline is [SageAttention-ada](https://github.com/fblissjr/SageAttention-ada),
a fork, never measured against stock SageAttention — so every ratio means "on
this fork, this model, this box".

---

## Read this before quoting any number on this page

Status 2026-08-16. The table below was written 2026-08-14, when this page
changed more in one day than in the two weeks before it. Two things have
happened since: **every fp8-vs-fp16 accuracy ratio was withdrawn** (see the
row below and `docs/ops/evidence.md`), and **the Triton backend was deleted**, so
the Triton numbers here are now unreproducible without recovering the pack
from upstream. A large share of what this page says is
labelled rather than deleted. Read this list first.

### "int8" on this page means three different things

Added 2026-08-17, because a row below gives "stacked on int8" as a retraction
reason and does not say which one it means.

| when a claim says int8 | it may mean | how to tell |
|---|---|---|
| **the attention kernel** | the CUDA Sol kernel, which routes in INT8 unconditionally | `cuda-int8` in the log |
| **the DiT and CLIP weights** | the shipped checkpoints, which `workflows/h3_config.py` names `pruned_int8_convrot` | nothing in a log. The loader prints `dtype: torch.float16` for both builds and cannot distinguish int8 storage from a dequantized fallback |
| **the VAE decoder** | a separate `int8_convrot` build | resident allocation, not a log line |

**The Morton retraction below means the attention kernel** — that reading comes
from its Triton and `tau` context, not from the row, which is why this table
exists.

And a standing condition on everything here, not a footnote: the weights are
**pruned, convrot-rotated and int8**, three separate properties, and
`fp8_scaled` and `w4a8_mixed` builds of the same models sit on disk beside them.
`convrot` applies a rotation (`docs/ops/roadmap.md`, established while grading the
ref LoRA), so anything on this page that reasons about q/k geometry — centroid
similarity, block locality, what a token ordering buys — is reasoning about a
rotated, pruned, quantized space. Whether that reaches the ordering is unmeasured
and filed as an open experiment; nothing here should be read as though it were
settled either way.

### Do not rely on

| claim | why not |
|---|---|
| every e2e timing from Run 1, incl. **1.611x** | taken against an **fp8** sage baseline the graphs do not ship, and before it was known that sage runs 5/16 steps in the Sol arm. Wrong on three axes. |
| `centroid_tail` = **2.5%** | the measurement is sound (two runs, 0.1% spread) but it is at 362. Ordering is trustworthy; the magnitude is not pinned to a shipped config. |
| `reuse_qkv_memory` "no VRAM saving" | **uninformative, not negative.** The peak-VRAM column was reporting torch-active bytes, which resolved only the resident-weight plateau. The instrument could not have shown a saving. |
| any fp8-vs-fp16 sage accuracy ratio | **withdrawn entirely 2026-08-16**, not caveated. The figures are removed from this repo; `bench_minimax_attn.py` builds `randn` and nothing here uses captured activations, so no accuracy number measured today would be defensible either. See `docs/ops/evidence.md`. |
| **0.999919** and the other correctness cosines | **implementation fidelity, not accuracy.** Kernel is graded against the reference *at the same tau*, so the sparse approximation is on both sides and cancels. Not comparable to any dense kernel's accuracy number. Also T=512 synthetic. |
| **1.4x** CUDA over Triton e2e | upstream conversation. Never reproduced here. |
| `centroid_tail` **5-10%** e2e | upstream conversation. Ours measured 2.5%. |
| "38 text rows", "sequence 12,264" | from `smoke_h3.py`, which **substitutes both the prompt and the length**. Not a scaled-down version of any shipped graph. Everything derived from it -- that audio dominates the sink, that text is the whole v2 narrowing, that `sink_q` start is 0 -- is a statement about the harness. |
| the reference-load table's **35.1% / 57.9%** | wrong on three axes for what we ship: a **v1** formula (v2 changed the mechanism), at **362**, at **1344x768** where the ref graphs are 1024x768. |
| "with Sol on, sage gets nothing" | **retracted.** Sage runs **5 of 16 steps** -- the sigma window, not just `min_tokens`. |
| bench progress read from its own stdout mid-run | the warmup `print` lacks `flush=True`; under `tee` stdout is block-buffered. A finished render can read as "still in warmup" for 20 minutes. Read ComfyUI's log instead. |
| Morton **"worth 1.16x alone, 94% GPU utilisation"** | **RETRACTED 2026-08-16.** Triton, 362 frames, stacked on int8. On CUDA the permutation is free -- two control pairs disagreeing in sign, both under the noise floor. It had been sitting in this page's Configuration findings and in `h3_config.py` as a live argument |
| the Morton permutation **"costs 0.8 s of 861, or 1.0009x"** | the replacement for the row above, and wrong the same way in miniature: one arm of a two-arm control quoted as the isolated number, while the sparse pair moved 1.2 s the *other* way. Both are under this bench's run-to-run spread on single runs. **Free is the claim; 1.0009x is not a measurement of anything** |
| **any quality A/B on this page, as a like-for-like** | all of it was taken on `res_multistep`. The default sampler is `er_sde` since 2026-08-15, which injects noise every step. A knob that perturbs attention numerics reads as more "reseeded" under it. Timings should carry (both are one eval per step); quality comparisons are owed a re-run. |

### Can rely on

All verified on this box today, by running rather than reading:

- **The CUDA seam works.** Live render, `cuda-int8` in the log, sage's override found and chained, 50 forwards composed.
- **362 is the max length, 345 is where diffusers stops.** `h3_rules.py` (`MAX_LENGTH`) and diffusers `before_denoise.py`, which answer two different questions -- see `reference_would_emit()`.
- **H3's DiT reaches `optimized_attention` from one source line but 52 modules.**
  `comfy/ldm/minimax/model.py`: the 50 `DiTBlock.attn` at the full packed length,
  plus 2 `TokenRefiner` blocks on the text tokens alone (311 rows in the shipped
  graph). This page said "exactly one attention site" until 2026-08-14 — true of
  the line, misleading about the modules, and the refiner pair is exactly what
  keeps `ModelAttentionBackend` from being a no-op. The VAE has its own call
  (`comfy/ldm/minimax/vae.py`) that no override can reach: it passes no
  `transformer_options`, so `wrap_attn` skips the lookup.
- **Sage runs 5 of 16 steps with Sol on** at the shipped window -- verified at both the compose gate and the override, and cross-checked against this page's own 20-step figure of 6 dense steps.
- **The two backends are arithmetically equivalent** at T=512 fidelity, each graded in its own measured `centroid_tail` mode.
- **`reuse_qkv_memory` cannot change output** -- numerically identical to the normal entry, six digits.
- **v1 -> v2 is schema-identical**, so no graph regeneration is needed across that upgrade.
- Every check added today was **shown red** before being trusted.

### Measured 2026-08-14, late: the first shipped-graph segment breakdown

Every segment figure this repo had cited came from `bench/smoke_h3.py`, which
substitutes **both** the prompt and the length. This is `h3_probe_sol_on_api.json`
submitted **as shipped** — 345 frames, 1344x768, the graph's own 216-word prompt
— with only `verbose` changed:

```
sequence length 104,277
  video   102,816   98.6%
  audio     1,150    1.1%
  text        311    0.3%
```

So `video_start = 1,461` and the conditioning region is **23 blocks** of 64.

**This verifies v2's `sink_q` on real geometry**, which is the gap upstream
flagged as exercised only synthetically. Predicted from the layout:
KV `(0, ceil(1461/64)) = (0, 23)`, and v2's query span starting at
`text_len // 64 = 311 // 64 = 4`. Logged:

```
conditioning sink: KV blocks (0, 23) exact, dense query blocks (4, 23)
```

Exact match. KV untouched, query span narrowed by 4 blocks of 23 — v1 would
have read `(0, 23)`. A start of 4 rather than 0 also distinguishes "v2 engaged"
from v2's own silent `audio is None` fallback, which returns the v1 range.

Two things follow. **On t2v the saving is real but small**: 4 blocks of 23 in a
region that is itself 1.4% of the sequence. And **the earlier claim that a
short-prompt t2v graph cannot discriminate v2 was wrong** — it assumed 38 text
rows, which was the smoke harness's substituted prompt. The shipped graph has
311.

The full packed sequence goes through the CUDA kernel at the shipped length:
`sparse (1, 104277, 56, 128) tau=1.3 cuda-int8`.

### Never measured, still

`start_percent` and `end_percent`, at any length, on either backend
(*2026-09-17:* its cost in attention time is now measured, its quality cost is
not; see "Where the call's time goes"). The
segment breakdown of any graph **as shipped**. Sol's accuracy against dense
attention at production sequence length, on real activations.

## Start here

### 1. Pick a backend

| | CUDA | Triton |
|---|---|---|
| node id | `SolAttnMiniMax` | `SolAttnPatch` |
| pack | `custom_nodes/ComfyUI-SolAttn-cuda/` | **deleted 2026-08-16**; upstream `kijai/ComfyUI-SolAttn_triton@842c4ea` |
| needs | a source build of `comfy_kitchen`'s `sol_attn` branch | nothing beyond Triton |
| speed | upstream reports **1.4x over Triton at the same tau, end to end** | baseline |
| accuracy vs the algorithm's reference | 0.999919 | 0.999885 (int8), 0.999995 (bf16) |
| default tail mode | `centroid_tail=True` | per-row, not adjustable |
| status here | **what every shipped graph wires, and what new work measures** | kept for reproducing pre-2026-08-14 numbers |

**Use CUDA.** The backends are arithmetically equivalent (see below), so there
is no accuracy argument for Triton, and CUDA is faster.

**But do not uninstall Triton, and the reason is not sentimental.** It carries
two live dependencies and one historical one; only the third is a benchmark
concern. See "The Triton node" below for the full statement — the short version
is that `bench/check_solattn_correctness.py` **hard-requires** it and
`SolAttnBlockProbe` has no CUDA equivalent.

### 2. Install the CUDA kernel

`comfy_kitchen.sol_attn` **ships in the stock wheel ComfyUI pins**, since
the pin reached `comfy-kitchen==0.2.33` (the tag's `comfy_kitchen/__init__.py`
exports `sol_attn` and `sol_attn_chunked`); the pin is `0.2.34` as of
2026-09-15 and the installed build is `0.2.34+sol.757657f` (the qk_balance
and rotate commits on top of the blk_cnt ones, both installed that day), see below. A local
build is needed here for `blk_cnt`, the route observer's out-parameter,
which upstream does not carry (and, since 2026-09-15, for `qk_balance`, the
in-quantizer channel rebalancing, likewise ours): `bench/check_sol_kernel.py`'s `observable` case
is the one a stock wheel fails (`bench/check_sol_kernel.py:129`). *Corrected
2026-09-10:* this said the kernel "ships on no wheel ComfyUI pins" and that a
local build was the only way to run it, which was true while the pin was
`0.2.31` (PR 117 merged upstream on 2026-08-29).

**ComfyUI moved its pin to `comfy-kitchen==0.2.34` and `h3-build` followed
(2026-09-15).** `v0.2.34` carries PR 162 (`set_allocation_context`, the hook
core calls only when kitchen exports it, `comfy/model_prefetch.py:63-64`),
PR 167 and its HIP port 175 (the MiniMax H3 VAE kernels: fused encoder
pad/norm, fp16-accumulate conv3d and GEMM, int8 residual epilogue), PR 165
(`compress-mode=size` for the CUDA build) and an eager `apply_rope_split_half1`
optimization. The build branch was rebased onto the tag per the script's
recipe, the old tip kept as `archive/h3-build-0.2.33`, and the six `blk_cnt`
commits reapplied clean; that build was `0.2.34+sol.2aff3c5`, superseded the
same evening by `0.2.34+sol.5284cfb` (`data/results/2026-09-15_kitchen_0234_qk_balance_install.json`). Nothing
on kijai's branches was left behind: on the CUDA and sage-attention files every
one of them (`sol_exact_pquant`, `sol_token_aug_main`, `minimax_vae`) is
identical to the tag, their remaining diffs being an older `v0.2.32` base.
The open PRs assessed and not carried are in
[`docs/attention/sol_upstream.md`](sol_upstream.md) under 2026-09-15. Before 2026-09-15
this paragraph said main had moved past `v0.2.33` with no new tag, which was
true on 2026-09-10.

**On this box, use the script.** `vendor/rebuild_kernel.sh [ARCH]` (default 89)
does everything below and three things the manual recipe does not: it derives
the version tag from the checkout's own short sha, it reverts the version-tag
patch on every exit path including a failed build so the borrowed checkout is
left clean, and it runs `bench/check_sol_kernel.py --require` afterwards so a
build that installed but is not usable fails loudly.

```bash
vendor/rebuild_kernel.sh 89        # your arch here
```

The provenance it produces, and where each piece lives:

| what | where |
|---|---|
| source | since 2026-09-01: the owner's fork clone `coderef/comfy-kitchen` (a symlink to the workspace checkout, which is the git authority), since 2026-09-27 on branch `h3-frontier` (upstream main plus our commits), checked out in the clone itself so the installed source is what `coderef/comfy-kitchen` shows; the script finds it by branch name; its "The build branch" header owns the fork's layout. Which commit a build came from, and the upstream main it sits on, are in the installed version (`+sol.<ours>.up.<base>`) and in `comfy_kitchen_build.json` beside the venv. *Corrected 2026-09-27:* this said branch `h3-build`, ComfyUI's pinned tag plus our commits. *Corrected 2026-09-11:* this pointed at `vendor/rebuild_kernel.sh:58` and said the branch was usually checked out in a worktree; it is `h3-build`, in the clone itself. Before 2026-09-01, `coderef/comfy-kitchen-kijai` (kijai's branch clone). *Corrected 2026-09-10:* this named branch `sol-blk-cnt` and said the script still defaulted to kijai's clone; both went stale on the 2026-09-08 rebase |
| the local edit | a sed on `pyproject.toml`'s version line inside `vendor/rebuild_kernel.sh`, made for the build only and reverted on every exit path; the local segment is the built commit's short sha. Until 2026-09-03 this was `vendor/patches/001-local-version-tag.patch`, a diff hardcoded against `0.2.31` that stopped applying the day upstream released 0.2.32 |
| wheel | `<source>/dist/`, one per build, never cleaned |
| installed | the ComfyUI venv's `site-packages`, as a **built wheel and not an editable install** -- the running kernel does not read from the clone, so changing branches there does nothing until the next rebuild |
| which build is live | `comfy_kitchen.__version__` / `uv pip list`, and `bench/check_sol_kernel.py` prints it |

The clone is still required for the `.cu` sources `docs/archive/morton.md` and
`docs/attention/sol_upstream.md` cite by path, which ship in no wheel.

The manual equivalent, for a box without this repo:

```bash
git clone -b sol_attn https://github.com/kijai/comfy-kitchen.git
cd comfy-kitchen
git submodule update --init --depth 1 third_party/flash-attention third_party/cutlass
uv pip install 'nanobind>=2.0.0'
COMFY_CUDA_ARCHS=89 uv build --wheel --no-build-isolation .   # your arch here
uv pip install --force-reinstall --no-deps dist/comfy_kitchen-<version>.whl
```

Four things that will bite:

- **`--no-build-isolation` is required**, or arch detection sees no GPU and
  compiles every target. It also means build deps are not installed for you —
  `nanobind` is the one that is missing.
- **Submodules are not optional.** `flash_decode.cu` includes `flash.h` from
  `third_party/flash-attention`, and a fresh clone fails there.
- **The branch declares version `0.2.31`**, identical to the wheel ComfyUI
  pins. Tag your build (this box uses `0.2.31+sol.23d1a66`) or nothing can
  tell the two apart. PEP 440 still matches a local segment against `==0.2.31`,
  so a plain requirements install stays satisfied and will not clobber it.
- **Install the wheel by exact version, not `comfy_kitchen-*.whl`.** `dist/`
  keeps every build ever made, so that glob matched two wheels the first time
  a second build landed there and uv was handed both.

Requires bf16, head_dim 128, sm_80+.

### 3. Verify it, because failure is silent

If the kernel is swapped out after the fact — a `--force-reinstall`, a Manager
repair, a fresh venv — **nothing errors**. The override declines every call and
falls back to dense. The render succeeds and is merely slower and numerically
different.

```bash
python bench/check_sol_kernel.py --require     # kernel present, right backend, signature intact
python bench/check_solattn_correctness.py      # both kernels against the eager reference
python bench/smoke_h3.py --workflow h3_text_to_video_api.json --log <comfyui.log>
```

The smoke is the only one that submits a prompt. Its three log lines are the
composition check: sage engaged, Sol found sage's override already installed
(the ordering check), and sparse actually ran.

**The CUDA seam is verified as of 2026-08-14**, and it is a different code
path from Triton's — `_apply_patch`, `_compose_module_patch` and
`_install_compose_hooks` are the CUDA node's own. What a passing run looks
like, from the log:

```
[h3-sol] chaining onto an existing attention override
[h3-sol] composed with 50 patched attention forward(s)
[h3-sol] dense (1, 2048, 56, 128): seq 2048 < 4096
[h3-sol] sparse (1, 4608, 56, 128) tau=1.3 cuda-int8
[h3] chain assert: sage routed a 2048-token probe on fp16_cuda and correctly
     did NOT get the 4608-token one, so the sparse gate at 4096 is live
[h3-sol] conditioning sink: KV blocks (0, 3) exact, dense query blocks (0, 3)
```

The prefix is `[h3-sol]` (`sol_attn_h3.py::_log_once`). This block printed
`[sol_attn]` until 2026-09-14; grep the log for the current prefix or every
line reads as missing.

**Check the kernel tag.** `cuda-int8` is the CUDA kernel; the deleted Triton
node logged `int8 pointer`. That string is the difference between the kernel
running and a silent fallback.

### 4. Know where the gains live before you measure

Video tokens are `latent_t * (w/32) * (h/32)`, with
`latent_t = ((n - 5) // 17) * 5 + 2`:

| canvas | 73 frames | 124 | 250 | 300 | 345 | **362** |
|---|---|---|---|---|---|---|
| 1344x768 (1008/frame) | 22,176 | 37,296 | 72,576 | 87,696 | **102,816** | 107,856 |
| 1024x768 (768/frame) | 16,896 | 28,416 | 55,296 | 66,816 | **78,336** | 82,176 |
| 832x768 (624/frame) | 13,728 | 23,088 | 44,928 | 54,288 | **63,648** | 66,768 |

**362 is the column to read.** It is `LONG_LENGTH` as of 2026-08-16, and all
shipped API graphs carry it — verified by reading their `length` widgets, not
assumed. 1344x768 is the t2v and image-reference canvas; 1024x768 is what
every video-reference arm ships (`REF_VIDEO_CANVAS`).

**The 345 column is history, and it is why some numbers here do not compare.**
345 was the default between 2026-08-10 and 2026-08-16, on the argument that
diffusers would also emit it. Measurements taken in that window are at 345;
everything before and after is at 362. The 5% length difference should not
move a ratio, but it was never re-checked in either direction. 345 remains the
answer to "would diffusers emit this" — `h3_rules.reference_would_emit()` —
and nothing more.

Upstream's ~100k model ceiling is the 1344x768 / 362-frame corner. The floor
for seeing anything is ~60k tokens; `bench_e2e_h3.py` warns below it.
**A run under the floor produces a null result that reads as "this knob does
nothing".**

Note this is a *token* floor, not a frame floor — 250 frames is 72,576 tokens
at 1344x768 but only 44,928 at 832x768, on opposite sides of the line. One
shipped graph stays under it even at 362: `h3_probe_square_canvas` (768x768,
58,752 at 345). It does not enable Sol-Attn, and enabling it would measure
nothing. (`h3_probe_turbo_home_canvas`, 960x544, was the second until its
retirement on 2026-09-26.)

---

## The CUDA node

`MiniMaxH3Sol` (`sol_attn_h3.py`), driving `comfy_kitchen.sol_attn`.

*2026-09-27: redesigned* (`docs/archive/2026-09-27_sol_node_redesign.md`,
evidence in `bench/results/2026-09-27_sol_node_compound_audit.md`). It replaced
`MiniMaxH3SolAttn`, which is deleted together with the code only it reached.
This page described that node until then; the history below the options table
is kept where a reader would otherwise trust stale text, and git has the rest.

### Options

**Rows are in widget order, and that is not cosmetic.** An editor-saved graph
stores `widgets_values` as a bare list matched by index; the new node id is
why the redesign could reorder at all. `token_routing` is a **DynamicCombo**:
its `custom` option splices a `blocks` widget in immediately after the
selector, and the API form keys it `token_routing.blocks`.
`workflows/build_workflows.py` owns both spellings; regenerate, do not
hand-edit.

| option | default | what it does |
|---|---|---|
| `tau` | 1.0 | *Corrected 2026-09-10:* this cell said 1.3, the node default before the 2026-08-20 change; the node's `define_schema` is the authority. Routing threshold in sigmas of the proxy row. A key block is exact when its mean score over the query block clears `tau * sqrt(var)`. Higher is sparser. Upstream densities: 1.0 keeps ~16% exact, 1.5 ~7%, 2.0 ~2.7%. |
| `quantizer` NEW 2026-09-27 | `rotated` since 2026-09-27 (owner; `balanced` before) | How Sol's INT8 quantizers treat q and k: `plain`, `balanced` (`qk_balance`), `rotated` (`rotate`), `balanced+rotated`. One choice in place of the two booleans, because they interact: rotation does most of what the balance does (audit, section 4.4). `balanced` is the shipped state inherited from `qk_balance=True`. It is not inert behind the dense tail: it changes every render, because the gate opens on some heads of every block (2026-09-27, `../bench/results/2026-09-27_sol_redesign_test1.md`). Whether it beats `plain` is graded there on captures. On the shipped PDD8 graphs, `rotated` is the better quantizer (lower quantization error on every graded cell, and cheaper than `balanced`), but the choice moves Sol's total error very little. The owner made it the default on 2026-09-27: `../bench/results/2026-09-27_sol_redesign_test2.md`. The history of the balance factor: The kernel's own per-head q/k channel rebalancing inside its INT8 quantizers (`sol_attn(..., qk_balance=True)`, carried on the owner's kitchen fork, `h3-build`, not upstream). Per call and per head it scales q up and k down on the channels where K is loud, which changes no attention score in exact arithmetic and leaves the routing threshold in the unbalanced space; heads whose four loudest K channels hold under a fifth of K's energy are untouched. (Until 2026-09-27 this said "so on ordinary blocks it is inert"; the gate opens on some heads of every captured block, most of all block 0: `../data/results/2026-09-27_qk_balance_gate_on_capture.json`.) Exists for MiniMax H3's last blocks (`docs/attention/h3_block49_quant_error.md`); graded on captures by `bench/grade_channel_balance.py` (its `kernel` row); the shipped graphs carried it on from 2026-09-15 to 2026-09-27 (`h3_config.SOL_RECOMMENDED_CUDA`, owner decision), and the graphs that carry False declare that as a deviation (`bench/check_attention_defaults.py`). Refused at patch time on a kernel build without it. |
| `dense_blocks` | `sol_attn_h3.py::SOL_DENSE_TAIL` (`"49"` since 2026-11-11); read the constant. *Updated 2026-11-11:* moved from `"38,39,40,41,42,49"` (Option C, 2026-10-02 to 2026-11-11; `"45,48,49"` from 2026-09-25 to 2026-10-02) to `"49"` (`../bench/results/2026-11-11_sol_pika_panel.md`) | Blocks routed to the chained dense fallback instead of Sol, e.g. `0-2,-1`; this is not exact torch attention. The fallback was sage on every graph until 2026-09-15; since then it is core's kitchen backend node on the default graphs and sage only on the sage arms. Negative indices count from the end, so `-1` is block 49 on a 50-block DiT (`block_spec.py`). *From 2026-09-02 until 2026-09-25 the node and both shared configs shipped empty; since 2026-09-25 they ship `SOL_DENSE_TAIL` (`sol_attn_h3.py` and `workflows/h3_config.py`).* `0-2,32` shipped from 2026-08-29 until 2026-09-02, but the owner demoted it to an explicit experiment: its propagation record covered only 11/50 blocks, one base-model trajectory at a specially isolated sigma, and no perceptual or set-interaction A/B. See the propagation section and the 2026-09-02 production-geometry route record. *(Re-evaluated 2026-10-02 on rotated INT8 telemetry: Hadamard rotation eliminated tail K outliers, dropping block 48 error to 7.14% and 45 to 9.55%, while routing sparsity spiked on middle blocks 38–43; Option C `"38,39,40,41,42,49"` shipped from 2026-10-02 until 2026-11-11, when a 3-cell / 12-pair blind panel on 6-step Pika `t2va` + `ref2va` confirmed that blocks `38..42` cost 10–13 s per 345-frame render with no distance or playback gain over terminal block `"49"` alone; see [`../bench/results/2026-11-11_sol_pika_panel.md`](../../bench/results/2026-11-11_sol_pika_panel.md), [`../bench/results/2026-10-02_sol_dense_blocks_panel.md`](../../bench/results/2026-10-02_sol_dense_blocks_panel.md), [`research/sparse/sol_dense_blocks_reanalysis.md`](../research/sparse/sol_dense_blocks_reanalysis.md), and [`wiki/decisions.md`](../decisions.md)).* |
| `sink_conditioning` | `sol_attn_h3.py::SOL_SINK_DEFAULT`; read the constant. *Corrected 2026-10-03:* this cell said `exact_kv_and_rows`, the default until the owner's 2026-10-02 decision (`../bench/results/2026-10-02_sol_dense_blocks_panel.md`) | `exact_kv_and_rows` keeps the target audio's queries exact. **NOT the dominant knob at reference load** — that was v1 arithmetic; under the v2 node the swing is ~0.5 points, not 23. See the reference section. **`exact_kv_and_all_rows` added 2026-09-04**: every conditioning query row dense, references included. *(Until 2026-10-03 this said "not the default and no graph ships it"; it has been the node default and `h3_config.SOL_SINK_DEFAULT` since 2026-10-02.)* The kernel takes one dense-query range, so "text and audio dense, references sparse" is not expressible when reference rows sit between them; this is the range that covers both. On t2v the extra cost over the default is the text rows alone; on ref2v with a video reference it is the reference's rows, priced by the recomputed sink-share table. The modes are `sol_attn_h3.py::SINK_CONDITIONING_MODES`; `_sink_blocks` refuses any other string. |
| `token_routing` reworked 2026-09-27 | `off` | `off`, `measured blocks (0, 24, 32, 40)`, `early and middle (all but the last five)`, `all blocks (needs a balanced quantizer)`, `custom` (with its `blocks` list). Budget 64 in every preset. `all blocks` needs the balance on: on the block-49 grade token routing raised the error plain and rotated and lowered it only with the balance (`bench/results/2026-09-15_sol_token_aug_x_options_b49_s15.json`); those balanced rows ran on a kernel whose token stage scored an unbalanced centroid (fixed in kitchen fc32da2, CHANGELOG 0.159.2), and the re-grade is test 3 of the redesign. Asserted by `bench/check_token_routing.py`. **No render has been judged with any preset on.** |
| `start_percent` | 0.2; `SPARK_BASE_START_PERCENT` on Spark base graphs with no reference video | Dense before this point. **Lower on those base graphs since 2026-12-23** (owner; the Spark section at the top of this page). **0.2 everywhere from 2026-10-05** (owner: "0.0 makes no sense to have on. zero dense doesnt make sense"), reversing the 2026-10-01 call that set 0.0 on every PDD graph; the ref2va PDD8 arms of that day ran Sol from step zero and lost the subject's video reference (`bench/results/2026-10-05_masked_v2v_motion_arms.md`). *What the 2026-10-01 panel showed, kept for the record:* on the t2v finish the owner could not tell it from 0.2 in five blind pairs and it was markedly faster (`bench/results/2026-10-01_start_percent_panel.md`). FlashGen graphs kept 0.2 (0.184.1 extended 0.0 to them, unmeasured, and the owner reverted it the same day in 0.184.3) until they and `h3_config.SOL_DISTILL_LORA_OVERRIDES` were retired on 2026-11-04, in git at `358e6199`. Unmeasured on base graphs on tau. *Until 2026-10-01 this row said never measured.* See the step table below, it is badly non-linear. |
| `end_percent` | 1.0 | Dense after this point. **1.0 since 2026-09-11**, adopting upstream: sglang's `sol_attn` backend has no end cutoff and core's `BlockSparseAttention` defaults to 1.0, so Sol runs through the last step. It was 0.9, lowered per step count so the last step stayed dense (`h3_config.SOL_END_PERCENT_BY_STEPS`, now empty). Never measured at either value. |
| `min_tokens` | 12288 | Shorter sequences fall through to whatever override is already installed — on every graph here until 2026-09-15 that was **sage**, not dense torch, so this gate chose Sol against a kernel about 2.7x ahead of torch flash rather than against a naive one. *Since 2026-09-15* the default graphs install core's `ModelAttentionBackend` at `h3_config.DENSE_BACKEND_NODE` (kitchen's `int8_attention`) under Sol instead, sage stays only on the arms `bench/check_attention_defaults.py::FLOOR_STEMS` names, and the crossover against the kitchen kernel is unmeasured. `SOL_RECOMMENDED_CUDA` **adopted 12288 on 2026-08-27**, having pinned 4096 since the CUDA migration; `SOL_CUDA_DEFAULTS` already recorded that upstream puts the crossover near 12k and that 4096 "engages Sol-Attn in the regime where it costs time", and the sage baseline only moves that crossover up. **Neither value has been measured here, and the change alters nothing this repo renders** — DiT calls are 31k-128k tokens, token-refiner calls ~311 rows, so both select identically. It closes one reachable gap: at ~22 frames, S ~ 7,194, 4096 ran Sol at a length nothing has shown it wins. **Corrected 2026-08-27:** this row previously argued both values were no-ops from S = 7,194 being "already above 4096" — 7,194 is below 12288, so they disagreed there, and the no-op claim needs the length qualifier. |
| `verbose` | True | Per-shape dispatch logging, once per distinct shape per server process: sparse or dense and why, the options on the call (`token_aug`, `qk_balance`, `rotate`), the conditioning sink ranges. No synchronisation, no cost. **On by default since 2026-09-17** (owner): a render where Sol silently stayed dense looks exactly like one where it ran. Separately, and not gated on this widget, the node logs one `[h3-sol] on:` line each time it patches a model: the sigma window with the percents behind it, the selection rule, `qk_balance`, `rotate`, how many blocks carry token routing or are kept dense, and what the fallback is. |
| `tau_table` NEW 2026-10-03 | none | A per-head tau file from `sparse_tables/` in place of `tau` on the blocks it lists. No table ships. "A tau per head and a setting per segment" below. |
| `rows` NEW 2026-10-03 | first choice (leave it to `sink_conditioning`) | **`per segment` on every shipped graph since 2026-11-17** (owner), from `h3_config.SOL_ROWS_VIDEO_REFERENCES_ROUTED`: text, reference, audio rows exact, `video_reference_rows` routed. "Landing `video_reference_rows`" below. |

**Retired 2026-09-27, with the code only they reached:** `selection` and
`keep_percent` with top-k (the SLA lane closed), `pooled_tail` (always on:
it is the method), `morton` and `morton_curve` (Morton closed, not refuted:
`docs/archive/morton.md`), `tau_profile` (never wired), and `token_aug_blocks` (now the
`custom` option's `blocks`). Their rows are in git before that date.

### Two shipped configs, not one: PDD arms have their own

**Superseded 2026-09-11: the two configs are the same again.** `end_percent`
is 1.0 in both, `SOL_END_PERCENT_BY_STEPS` and `SOL_PDD_OVERRIDES` are empty,
and the rest of this section is the history of why they differed.

**Since 2026-08-29, which config a graph carries depends on whether it loads a
PDD LoRA.** `h3_config.sol_for_graph(pdd, steps)` is the single resolver, and
the generator and `bench/check_attention_defaults.py` both go through it, so a
graph is graded against the recipe it is supposed to have rather than against
one of them.

| knob | `SOL_RECOMMENDED_CUDA` | `SOL_PDD_CUDA` |
|---|---|---|
| `end_percent` | derived per step count (`SOL_END_PERCENT_BY_STEPS`) | `0.74` at every step count |

**That is the whole of it — one knob.** `SOL_PDD_OVERRIDES` holds `end_percent`
and nothing else; `min_tokens`, `morton_curve` and `dense_blocks` are inherited.

**This table had four rows for most of 2026-08-29 and every one of them is
withdrawn.** It read `min_tokens` 12288/11776, `morton_curve` `3d`/`2d_frame`
and `dense_blocks` `0-1`/`0,1,2,48,49,-1`. The first two were dropped as
provably inert (every PDD graph packs 60,972-113,032 rows, so both `min_tokens`
values select identically; `morton_curve` is unreachable with `morton=False`),
and `dense_blocks` became `0-2,32` in both configs once the propagation
measurement landed. That last promotion was itself withdrawn on 2026-09-02:
the record was an 11-block experiment, not a production-default result, and
both configs now inherit empty. A stale comparison table is the failure this
repo names most often: prose stating a fact the code already knows, with no
invalidation.

Everything else is shared, so a change to `tau`, `start_percent`,
`sink_conditioning`, `morton`, `centroid_tail` or `reuse_qkv_memory` still
reaches both.

**This is an owner decision from watching renders, not a measurement, and the
distinction mattered more than usual while this was four knobs moved together
on one reading** — nothing in that state attributed an effect to any single
knob, which is why three of the four were dropped rather than defended. Recorded
as a decision so a later blind distribution has something to overturn;
`docs/ops/eval_comparison.md` section 3 is what would do that.

What is worth knowing about each, because two of the four are inert today:

- **`end_percent` 0.74 is the only one that changes what a shipped graph
  computes.** It is strictly more conservative than the derivation, never less.
  At 4 steps it is already what the table gives. At 8 steps, shift 12, the band
  floor moves from sigma 0.642 to 0.8083, which takes the second-to-last step
  (sigma 0.8) dense as well as the last one (0.6316) — sparse coverage 5 of 8
  becomes 4 of 8. So it widens the dense tail past the fix that created the
  table rather than undoing it.
- **`dense_blocks` costs five of fifty blocks** on the sparse steps against the
  vendor's two. `-1` resolves to 49 and so is redundant with the literal 49;
  it is kept because it is what was written and what the widget shows.
- **`min_tokens` 11776 selects identically to 12288 on everything this repo
  renders** — DiT calls are 31k-128k tokens, token-refiner calls ~311 rows. On
  the graphs that exist it is a preference, not a behaviour change.
- **`morton_curve` is inert while `morton=False`**, which it is on both
  recipes. It decides which curve someone gets on turning morton on, and
  `docs/archive/morton.md` records that the `3d` pin rests on one canvas.

#### What would replace the eyeballing, knob by knob

The recipe above was set by watching renders, four knobs at once. This section
is what a calculated version would look like, written down 2026-08-29 so the
empirical value does not close the question. **One of the four already has a
derivation and the chosen value sits one widget step off it. One has measured
evidence at our own tau that points somewhere else. Two are inert.**

**Which knob is doing the work is arithmetic, not opinion.** 11 of the 16 PDD
arms run 4 evaluations, and on those `end_percent` 0.74 is exactly what
`SOL_END_PERCENT_BY_STEPS` already gave, `min_tokens` selects identically and
`morton_curve` is unreachable with `morton=False`. **So on the 4-step arms
`dense_blocks` is not merely the dominant change, it is the only one.** On the
4 arms at 8 evaluations both are live, and there `end_percent` is the larger
intervention by compute: it takes a whole sparse step dense (50 blocks) against
`dense_blocks`' 3 extra blocks over 4 sparse steps (12 block-steps).
`h3_text_to_video_pdd_manual_sigmas` ran its own partition and was neither (that graph was retired with PDD's primary use on 2026-11-04).

##### `end_percent`: there is a rule, and 0.74 is the conservative side of it

*Moot since 2026-09-11: PDD graphs run Sol through the last step like every
other graph. Kept as the record of what the dense tail was for.*

At shift 12, `percent_to_sigma(0.75)` is **0.8 exactly** — and 0.8 is index 24
of PDD's 32-point grid, which is where the **final block of the 4-evaluation
partition begins**. So the value chosen by eye is, to within one widget step,
*run dense over the coarsest schedule's last block*. 0.74 gives sigma 0.80829,
a hair above the boundary, which is the side you want it on: the boundary
belongs inside the dense region rather than on its edge.

That is a rule rather than a number, and it is a different rule from the one
`SOL_END_PERCENT_BY_STEPS` encodes:

| | rule | moves with |
|---|---|---|
| `SOL_END_PERCENT_BY_STEPS` | the last SAMPLING STEP runs dense | the step count |
| what 0.74 encodes | a fixed SIGMA floor at the coarsest PDD block boundary | the shift and the grid, not the count |

**The second one explains something the first cannot: why one constant works at
both PDD step counts.** A sigma floor does not move with the discretization. At
8 evaluations the same floor takes the last two evaluations dense (0.8 -> 0.6316
and 0.6316 -> 0), which is the same stretch of trajectory the 4-step arm
protects with one.

**It also makes a prediction nothing has tested, and the recipe is already
betting on it:** at 8 evaluations, 0.87 — that count's own final block, sigma
0.642 — should be WORSE than 0.74 if the mechanism is trajectory-pinned rather
than grid-pinned. Both values are legal, both keep the last step dense, and
they differ only in whether the dense region is defined by the schedule or by
the sigma path. That is a single-axis comparison and it is the cheapest real
test of this whole section.

Written as code it is one expression against `calculate_sigmas` and the PDD
grid, so it would track a shift change instead of going stale as a literal.
**Not built** — writing it is only worth doing once the prediction above has
been run, or the derivation is just a prettier way to spell 0.74.

##### `dense_blocks`: useful experimental evidence, not a validated default

`data/results/2026-08-19_sol_error_per_head_tau1.0.json` is Sol's **sparsity
error** — the algorithm against exact attention, not the kernel against the
algorithm — at tau 1.0, all 56 heads, production S = 98,498, on a ref2va
capture. Relative L2, at steps 3 and 11:

| block | sparsity rel L2 | quant rel L2 |
|---|---|---|
| 0 | 0.089 / 0.093 | 0.024 / 0.032 |
| 8 | 0.100 / 0.127 | 0.024 / 0.031 |
| 16 | 0.123 / 0.146 | 0.032 / 0.039 |
| 24 | 0.136 / 0.161 | 0.031 / 0.036 |
| 32 | 0.143 / 0.176 | 0.041 / 0.046 |
| 40 | **0.196 / 0.224** | 0.049 / 0.047 |
| 49 | 0.165 / 0.143 | **0.135 / 0.135** |

Read straight, that says **block 0 is where Sol is most accurate, not least**,
and **block 40 is where it is worst.** Blocks 1, 2 and 48 have never been
measured, because the captures hold 0, 8, 16, 24, 32, 40 and 49 only.

**But ranking on Sol's error is the wrong ranking, and it took a second look to
see why.** A block named in `dense_blocks` does not run dense attention.
`vendor/sol_attn_minimax.py::make_override`'s `dense()` hands the call to
`previous`, and on every shipped graph `previous` is **sage**. So the knob swaps
Sol's approximation for sage's, and what it buys is the difference, not Sol's
error. (*Since 2026-09-15* `previous` on the default graphs is core's kitchen
backend node, `h3_config.DENSE_BACKEND_NODE`, and sage only on the sage arms;
the ranking below was taken against sage.) `bench/rank_dense_blocks.py` does that subtraction over the two records
this repo already holds (`data/results/2026-08-29_dense_block_ranking.json`):

| block | Sol total | sage | **removed by dense** |
|---|---|---|---|
| 40 | 0.2225 | 0.0137 | **0.2088** |
| 32 | 0.1719 | 0.0101 | 0.1618 |
| 49 | 0.1909 | **0.0306** | 0.1603 |
| 24 | 0.1566 | 0.0094 | 0.1472 |
| 16 | 0.1445 | 0.0095 | 0.1350 |
| 8 | 0.1180 | 0.0097 | 0.1082 |
| 0 | 0.0972 | 0.0046 | **0.0926** |

**Block 49 is a reasonable pick and block 0 is the weakest one in the model.**
49 sits mid-table rather than at the top, and it is the one block where the
correction matters: its sage figure is 6.6x block 0's, so ranking on Sol alone
would have put it second and the honest subtraction puts it third — Sol is only
6.2x sage there against 15-21x everywhere else. Both kernels are worst at block
49, which is why. Sage's `cos_min` at that block goes **negative** (-0.04 to
-0.11 across steps): on some rows the replacement is anti-correlated with the
exact answer. Dense still wins there by a factor of six, so this is a caveat on
the size of the win, not a reason to drop 49.

**Block 40 is the best measured candidate and no config keeps it dense.**
`h3_config.SOL_ARTIFACT_INSURANCE` already encodes that region as
`"33-35,39-42"`, described there as the two highest-error regions. It has never
shipped.

**The counter-reading, which none of the above settles.** Error AT a block is
not impact ON the output. Block 0's error propagates through 49 more blocks and
can be amplified or washed out; block 49's lands on the output head directly,
and under PDD that head is a fused replica, which is a reason to protect the
last blocks that has nothing to do with attention error. Block 0 is also
already the router's own outlier — it keeps 29.8% of blocks exact against ~11%
deeper — so forcing it dense buys the least and costs the most of any block in
the model. **Nothing here measures propagation, and that gap is exactly the
distance between "which block Sol approximates worst" and "which block to keep
dense".** Closing it is one experiment: perturb one block's attention output by
its measured sparsity error and read the change at the output head.

*Note 2026-09-29:* the propagation this paragraph says nothing here measures was measured on 2026-08-29 (the table below): the output moves least for blocks 45, 48 and 49. "Block 49's lands on the output head directly" stands as reasoning only, and the measurement did not cover PDD's fused head.

##### The paper's own dense-layer policy is not evidence about H3

Worth stating before someone reaches for it as corroboration, which is what
happened here on 2026-08-29 and was corrected by the owner within the hour.

The paper says, verbatim: *"for Wan2.1, HunyuanVideo, Bernini, and Ideogram 4,
we use dense attention during the first 20% of denoising steps and in the first
layer"*. That is a **first-layer-only** dense policy and it is where our
`start_percent` 0.2 comes from -- the node's tooltip says as much.

**None of those models is MiniMax-H3, and H3 did not exist when the paper was
submitted** (arXiv 2607.24027, 2026-07-27; no mention of MiniMax, H3, or the
architecture anywhere in it). H3 support for this kernel came later and from a
third party: Comfy-Org/comfy-kitchen#117, opened 2026-08-13 and merged
2026-08-29, which reports its own H3 figures and describes them as additions to
the original method.

So the paper is evidence that a front-loaded dense policy works on five other
diffusion transformers. It is not evidence about this one, and the two H3
sources that ARE architecture-specific disagree with it on the count: NVLabs
ships `0-1` on both their H3 profiles, and the propagation measurement below is
ours. **Cite the paper for the mechanism and for where 0.2 came from, never for
which blocks H3 wants dense.**

**The cost half does not transfer either, and it fails harder than the quality
half.** Those models do not sit in attention the way this one does. H3 packs
109k-113k rows on the graphs here, attention is O(T squared) against the FFN's
O(T), and Sol-Attn is worth **1.896x on the whole sampler** on this box (860.8 s
dense against 454.0 s, 2026-08-16) -- a ratio only reachable when attention is
most of the run. A dense-layer policy is a quality-per-second trade, so a
recipe tuned where attention is a smaller share of the step is answering a
different question even where the architecture is otherwise comparable. Read
the paper's layer count as "what those models needed", never as "what a dense
block is worth".

##### Propagation, measured -- and it reverses the ranking above

**Measured 2026-08-29, and the local ranking loses.**
`bench/probe_block_propagation.py` lets Sol run at exactly ONE block, sage
everywhere else, and reads the output latent against a sage-everywhere
baseline. That folds together how large Sol's error is at that block AND how
much survives to the output, which is the quantity `dense_blocks` should
actually be chosen on. `data/results/2026-08-29_block_propagation.json`:

| block | video rel L2 | audio rel L2 |
|---|---|---|
| 0 | **0.0306** | 0.0412 |
| 32 | 0.0272 | **0.0471** |
| 1 | 0.0272 | 0.0436 |
| 2 | 0.0254 | 0.0405 |
| 24 | 0.0247 | 0.0352 |
| 8 | 0.0243 | 0.0366 |
| 16 | 0.0239 | 0.0378 |
| 40 | 0.0177 | 0.0297 |
| 49 | 0.0128 | 0.0255 |
| 48 | 0.0110 | 0.0232 |
| 45 | 0.0109 | 0.0253 |

**Block 0 is the block Sol approximates BEST and the block whose error matters
MOST at the output. The tail is the reverse, and the last five blocks are the
worst place in the model to spend a dense block.** The two rankings are opposed
because propagation is what separates them: an early block's error is carried
through the rest of the model, block 45's and 49's are not. **So the vendor's
front-loaded `0-1` was right, and the local ranking two sections up was
measuring the wrong thing** -- it is kept above because it is correct about what
it measures, not because it should decide this knob.

**Video and audio independently rank the same four highest** -- 0, 1, 2, 32 --
and **block 32 is a real second peak, replicated at a second seed**: against
block 16 it is +14% and +5% on video, +25% and +31% on audio, where the scatter
among 8/16/24 is about 4%. Block 0's dominance is the most stable thing in the
table (0.0306 and 0.0316 across seeds).

**Cost, measured rather than derived** (`bench/time_dense_blocks.py`,
`data/results/2026-08-29_dense_block_cost.json`): **1.01 s per dense block** at
4 steps, linear from 2 to 8 blocks, against a 0.9 s noise floor and a 150.4 s
baseline. Four blocks is +4.1 s, 2.7%. The per-block cost is UNIFORM, which
refutes the guess that block 0 would be cheapest because the router already
keeps ~29.8% of its blocks exact.

That first timing run was wrong and is worth recording: the warm-up used the
same spec as the first timed arm, so the reference was served from ComfyUI's
cache in 3.0 s and the per-block figure came out at 19.51 s, off by more than an
order of magnitude. The arm times were also quantised to exactly 3.0 s -- the
poll interval, not the effect. The harness now reads the server's own
`execution_start`/`execution_success` span and refuses an arm whose SAMPLER was
cached.

The probe is controlled by construction and its determinism is checked rather
than assumed: two independent baseline renders came back **bit-identical**,
including across a full ComfyUI restart and another session's render in
between, so every delta is caused by the arm. Sol's window is set to contain
only the final step of four, so steps 0-2 are identical across arms and nothing
re-samples after the measured forward -- CLAUDE.md's different-sample rule does
not bite, because no trajectory diverges.

**What it cannot see, and both limits cut the same way -- against the tail
pair.** Its baseline runs sage at block 49 too, so it measures Sol against sage
there and never sage against exact -- and sage is pathological at 49 (`cos_min`
NEGATIVE). And it ran on the BASE model, so PDD's fused output head, the reason
to protect the last blocks at all, was not in the path. Neither is enough to
reinstate 48-49 against a measured ranking that puts them last.

**Where this landed at the time, and why it was later withdrawn as a default.**
`SOL_PDD_CUDA` and `SOL_RECOMMENDED_CUDA` carried `dense_blocks="0-2,32"` from
2026-08-29 through 2026-09-02. Two earlier states were already withdrawn: the owner's
original `0,1,2,48,49`, which spent two of five blocks on the bottom of the
ranking, and the same day's widening to `0-5,48-49`, whose blocks 3-5 were
extrapolated from a three-point decay that turned out to be a plateau.

The 11-block propagation ranking was a good experiment and an insufficient
promotion gate: it did not measure 39 blocks, the PDD head, canonical PDD
active sigmas, multi-block interactions, or watched output. On the owner's
2026-09-02 correction, both configs returned to `dense_blocks=""`; any list is
now an explicit arm until an all-50-block, actual-schedule scan survives a
set-level multi-scene validation. The empty production-geometry PDD8 route
capture measures all 50 router counts but is not itself a quality ranking.

##### Exact at a block: `MiniMaxH3ExactBlocks`, added 2026-08-29

**Nothing in this pack could reach exact attention at a block before this
node.** `dense_blocks` reads as "keep these exact" and does not: `dense()`
hands the call to `previous`, which on every shipped graph is sage. So the knob
has always chosen sage over Sol, never exact, and the widest reading of "dense"
is the trap it sets. (*Since 2026-09-15* `previous` on the default graphs is
core's kitchen backend node rather than sage; still not exact.)

The node runs the blocks it names on ComfyUI's own attention -- the override
stripped from `transformer_options`, so the call lands on whatever backend the
device resolves, the same path a graph with no attention node would take. Not a
reference implementation; this box's unaccelerated answer.

**The measured case for it is the last block.** Sage's error grows with depth
and block 49 is where it breaks down: rel L2 ~0.031 against ~0.005 at block 0,
and `cos_min` **negative** (-0.04 to -0.11), so on some rows sage's output is
anti-correlated with the exact answer
(`data/results/2026-08-18_sage_accuracy_on_capture.json`). That is also the
block a distilled output head reads directly.

*Note 2026-09-29:* these figures are unrotated sage's (the 2026-08-18 capture). Block 49's INT8 problem is specific to unrotated INT8 attention (sage's plain fp8++, stock Sol's per-row K scale). comfy-kitchen's `int8_attention` (the `--use-ck-attention` and Model Attention Backend path) already rotates q and k and was never affected, and the sage fork's rotated mode (`qk_rotate`, the sage node's `auto` since 0.129.0) was added to address it (`docs/attention/h3_block49_quant_error.md`).

**No shipped graph wires it, and what it buys end to end is unmeasured** --
only what it removes at the call. Cost is roughly 1.7x the sage time on the
blocks it names, on every step, so `48,49` is about +7% of attention rather
than the per-step blowup that turning sage off entirely would be. It is a
block-level swap, which is the only shape that makes sense at 4-8 steps.

Ordering: place it AFTER the sage node; either side of Sol works, because both
of Sol's composition sites skip a forward carrying `_uses_optimized_attention`
and this one sets it. **That is a branch on a private attribute of a vendored
module**, so it is asserted rather than trusted --
`bench/check_exact_blocks.py`, proven red three ways.

##### The next measurement, and it needs no render

`2026-08-20_ref3_362f_1024x768_fl2va` survives on disk with blocks 0, 8, 16,
24, 32, 40, 49 at steps 3 and 11, and has only ever been analysed at tau 1.3 on
three of them. It would also let `bench/rank_dense_blocks.py` run within ONE
capture instead of subtracting across two, which is that script's weakest
assumption. Running `bench/analyze_sol_error.py` at **tau 1.0** across all
seven gives the per-block ranking on **fl2va, the partition the t2v PDD arms
actually run**, against a ranking currently taken from ref2va. No render, no
server; it needs the card free and `--heads 0` for all 56, or every row is a
first-n-heads figure. Its calibration gate still runs at t <= 2001 and infers
agreement at production S, which is the weakest link in any number it prints.

**`top-k (SLA)` is not the SLA router, and the difference is the tail.** Under
either selection Sol still adds a pooled term for every block it did not pick,
so nothing leaves the softmax. A hard top-k router — the attention the
Turbo-SLA LoRA was distilled under — drops unpicked blocks outright. (This
named `MiniMaxH3SLARouter`, our implementation of that router. The arm was
retired 2026-08-28 and the node removed 2026-08-31; the contrast it drew is
still the point, so it is stated against the router rather than the node.) Read in the eager
implementation, where `topk_ratio` changes which blocks are marked exact and
leaves the tail branch alone. So Sol at `top-k` is a third attention, not a
cheaper spelling of the router, and no arm here has been rendered under it.

## Where this stands, 2026-08-29

The state a reader needs before anything below, because three things moved on
one day and two of them change what the rest of this page means.

**The kernel is upstream's now.** Sol-Attn merged as
Comfy-Org/comfy-kitchen#117 (`dae00a1`) and the installed build was
`0.2.31+sol.dae00a1` from 2026-08-29 -- not kijai's branch -- until
2026-09-01, when it became `0.2.31+sol.24908e1`: our `sol-blk-cnt` branch,
two commits past upstream main `c1c6751`, adding only the `blk_cnt`
out-parameter ("Live route telemetry" below). Read the dist-info, not this
sentence. The API changed with the merge --
`centroid_tail`, `reuse_qkv_memory` and `max_blocks` are gone; `tail`,
`block_len` and `coarse_gate` arrived -- so the vendored node reads
`sol_attn`'s signature and passes what the build accepts. **Both builds call
themselves 0.2.31**, so read the local version segment, never the version.
Every Sol figure on this page was taken on the branch build and survives:
measured on a matched arm with two controls, the non-Sol baseline is
bit-identical across the swap and the Sol arm differs by rel L2 **7.67e-05**
(`data/results/2026-08-29_sol_kernel_merge_equivalence.json`). What does not
survive is any figure quoted to more than three significant figures across the
two builds.

**`dense_blocks` is empty in both configs as of 2026-09-02.** The former
`0-2,32` setting is retained below as experimental evidence, not a current
default. Sol's error at a block and that error's effect at the output rank
differently; the second is what the knob should be chosen on, and the existing
probe did not cover enough of the model or target schedules to finish that job.

**`centroid_tail` and `reuse_qkv_memory` are now inert widgets.** The kernel
evaluates the pooled tail at the centroid unconditionally, which is what
`True` always did, so nothing about the shipped configuration changed. Asking
for `False` raises rather than being ignored. `docs/archive/bench_plan.md`'s Q2 --
how much of the CUDA advantage is `centroid_tail` -- is CLOSED UNANSWERED as a
result; it named this exact deadline and the deadline arrived.

**kijai's branch and upstream main are the same code, and that was worth
checking rather than assuming -- then re-checking when the METHOD was
challenged.** The `sol_attn` branch moved 34 commits after
the merge (VSA support, a chunked QKV producer, top-k guards), which reads like
a kernel we did not have. It is not: verified 2026-08-30 by a whole-tree
`diff -rq` between the two checkouts, which reports no difference, and by `cmp`
of the four Python entry files against the installed `site-packages`. So
`coderef/comfy-kitchen-kijai` at its tip, `coderef/comfy-kitchen` at `dae00a1`,
and the running kernel are one source. **There was nothing to pull and nothing
to rebuild** -- the whole remaining gap was the node.

**Re-verified by CONTENT HASH later the same day**, after a peer session found
that more than half of `coderef/`'s entries are symlinks and that `find` and
`grep -r` do not follow symlinked directories by default -- so a search over
`coderef/` can answer about a minority of it and look complete.
`comfy-kitchen` is one of the symlinks, which put the method behind this claim
in doubt even though the claim itself survived. Settled the way it should have
been the first time: a sha256 manifest of every `.py`, `.cu` and `.cuh` in both
trees, which is immune to how a tool treats symlinks, plus `cmp` of the four
entry files against `site-packages` through `readlink -f`. The manifests match.
**The finding stands; the original method was weaker than the finding.**

### The node is ours now, and what that changed

*2026-09-27: `MiniMaxH3SolAttn` is deleted; the node is `MiniMaxH3Sol`
("The CUDA node" above). This section is its history.*

**Since 2026-08-30 every shipped graph wires `MiniMaxH3SolAttn`, a node in this
pack, not the vendored `SolAttnMiniMax`.** `sol_attn_h3.py`'s header lists the
four local changes; `vendor/README.md` records why forking was the right call
rather than a fourth in-place edit. The migration is output-neutral at the
shipped settings and that is **measured, not argued**: the two dispatches
produced the same bytes at both selections
(`bench/results/2026-08-30_sol_node_equivalence.json`). Nothing on this page
moves.

**The vendored node is a read-only reference since 2026-08-30**, restored to
the last genuine upstream drop and disabled in `custom_nodes/`. `vendor/README.md`
owns why; the short form is that the property a vendored file exists to provide
-- a disagreement with it is a finding -- was spent when the merged kernel's
API change was absorbed by editing it in place. So the one-time migration
comparison above cannot be re-run, and `bench/check_sol_node_equivalence.py`
was repointed rather than left to skip: it now asserts our dispatch is
**bitwise identical to the kernel call it should be making**, which is a
stronger claim than the tolerance it started with and isolates the layer it is
about. Its first draft graded against the eager algorithm and read as a
marginal failure at cos 0.994-0.998; every bit of that was the kernel's INT8
arithmetic against fp32, which `check_solattn_correctness.py` already owns and
a loosened tolerance here would have absorbed.

`centroid_tail` and `reuse_qkv_memory` are gone from the node rather than
inert. `pooled_tail` is new. **It is not `centroid_tail` renamed**, and the
difference is the whole point: `centroid_tail` asked WHERE the pooled term is
evaluated, `pooled_tail` asks WHETHER there is one.

### What the kernel exposes, and what this pack does with each

Read from the signature and from
`coderef/comfy-kitchen-kijai/comfy_kitchen/constraints.py::sol_attn_common_call_rule`.

| kernel argument | status here | what it does |
|---|---|---|
| `tau` / `topk_ratio` | `tau` exposed; `topk_ratio` always 0 since 2026-09-27 (the SLA lane closed) | threshold selection |
| `scale`, `sink_blocks`, `sink_q` | derived | the conditioning sink |
| `tail` | always on since 2026-09-27 (was `pooled_tail`) | ON, unselected blocks contribute one pooled term each: Sol's own correction |
| `key_bias` | **not exposed, deliberate** | per-key log-space bias, legal only where the biased keys are sink-covered -- on H3 that is the conditioning rows and nothing else. An untrained prompt-adherence knob; documented in `sol_attn_h3.py`, not offered |
| `block_len` | **not exposed, inert here** | live rows per 64-row block, for a caller that PADS. H3's packed sequence is contiguous, so the kernel derives the ragged final block from T. VSA's cube tiling is the one caller that needs it |
| `coarse_gate` | **not exposed, by choice** | VSA's gated coarse branch, a learned projection of the BLOCK INPUT. An override is handed Q/K/V already built, but a pre-hook can stash the block input into `transformer_options` -- the route this node already uses for the block index -- so it IS reachable. It lives in its own node because VSA also needs the cube reorder and padding, and because the two regimes are mutually exclusive at the same 50 blocks |
| `sol_attn_chunked` | **unreachable from `MiniMaxH3Sol`'s override; prototype `MiniMaxH3SolChunked` retired `2026-11-13` (`archive/sol_chunked_h3.py`)** | it exists to never materialise Q/K/V, and by the time an override runs `qkv_proj` has run in full and rope is applied -- so its saving is already spent and feeding it post-rope tensors would apply rope twice. Upstream reports ~5 GB less peak at 113k tokens; the retired prototype omitted `quantizer` forwarding and only ran behind another attention forward patch |
| `blk_cnt` | **ours, passed only when `H3_SOL_OBSERVE` is armed** | an int32 `(B, H, ceil(T/64))` out-parameter the CUDA backend fills from the plan's `cnt` slot after the same launch: how many key blocks each query block attended exactly, forced pairs included. Added on the `sol-blk-cnt` branch (2026-09-01), absent from upstream main. Unarmed, the node passes no such keyword, so an older wheel keeps rendering |
| `qk_balance`, `rotate` | **ours, exposed through `quantizer` since 2026-09-27; `rotated` shipped since that day, `balanced` before** | per-(batch, head, channel) rescale of q by f and k by 1/f inside the INT8 quantizers, f from the call's own channel rms (alpha 0.5, gate on the top-4 K energy share, constants in the kernel's `sol_layout.cuh` and mirrored in kitchen's eager reference). Exact for q.k; the threshold, kmean, kcvar and the coarse branch stay unbalanced. CUDA only; HIP refuses True; `sol_attn_chunked` does not take it (its q/k arrive chunk by chunk, before the sequence's rms exists). Carried on `h3-build` since 2026-09-15 beside `blk_cnt`. |

**Corrected 2026-08-30.** This said both were unreachable and that both "need
the BLOCK forward replaced". Only `sol_attn_chunked` does. `coarse_gate` is
reachable from an override via a pre-hook that stashes the block input, which
is the route `_install_block_index` already uses -- verified by executing the
pattern. It sits in its own node for design reasons (VSA also needs the cube
reorder and padding, and the two regimes are mutually exclusive at the same 50
blocks) and because it needs a checkpoint that carries the gate. A design
choice stated as a constraint is the thing this page warns about elsewhere.

### Dense calls take core's container entry, since 2026-10-03

Core hands attention backends q, k and v in single-owner containers
(`comfy/ldm/modules/attention.py::AttentionTensorContainer`) and calls an
override's `container_function` with them when it has one; kitchen's int8
backend uses that to free the bf16 tensors once it has quantized them. The
node's override had no such entry, so every call reached it as tensors and
its dense calls held them through the kernel. `make_override` now carries the
entry whenever the fallback under it does (core's `ModelAttentionBackend` on
the shipped graphs; not the sage override, and not a graph with nothing under
Sol), and a declined call passes the containers on. Output is unchanged, bit
for bit, per call and on a whole render; the saving is memory on dense calls
only, and a Sol call still sets attention's peak.
`bench/results/2026-10-03_sol_container_protocol.md` is the record,
`bench/measure_sol_container_protocol.py` the tool, and
`bench/check_sol_node_equivalence.py` holds the hand-off.

### A tau per head and a setting per segment, since 2026-10-03

Two optional inputs on `MiniMaxH3Sol`, both off by default, both served by
the kitchen build's `sol_attn(tau_map=...)`
(`bench/results/2026-10-03_kitchen_tau_map.md`). Read their choices and
defaults from the node's `define_schema`.

- **`tau_table`** names a file in `sparse_tables/`: a tau for every head of
  the blocks it lists, in place of the node's one `tau` on those blocks.
  `sparse_table.py` owns the format and refuses a table it does not recognise
  or one calibrated for another model. No table ships yet. Why a table at
  all, and why per block: the day's record, "What a tau per head would buy".
- **`rows`** says which conditioning query rows run exact. Its first choice
  leaves that to `sink_conditioning`, as before. `per segment` sets the text
  rows, the reference rows (keyframe rows included) and the target audio rows
  apart. Where the exact rows form one run they still reach the kernel as
  `sink_q`; text and audio exact with references routed between them is the
  one arrangement that needs the map. Which keys every row attends exactly
  stays with `sink_conditioning`.
- **`video_reference_rows`** (appended 2026-11-16, last in `per segment`)
  sets the picture rows of each video reference apart from the other
  reference rows. Core labels pictures and video references both `ref_img`;
  `h3_layout.video_reference_spans` tells them apart by time, since a
  picture's rows sit at one time position and a clip's span its latent
  steps. A clip's own sound is `ref_audio` and stays with `reference_rows`.
  The default, `as reference_rows`, follows that input, so a graph saved
  before the input existed runs the same. The arrangement it exists for is
  every class exact but video references routed: most of a video-reference
  graph's reference rows go sparse while reference audio stays exact.
  `bench/check_sol_node_equivalence.py` holds it on core's own
  `PackedLayout` and through the kernel.

#### Landing `video_reference_rows` (branch `claude-sol-video-ref-rows`)

**Status, 2026-11-17: landed, all six steps** (`0e43de1d`, the owner's word: the A/B's arms looked the same on
playback, keep the faster). Every shipped Sol graph now carries the routed rows through
`h3_config.SOL_RECOMMENDED_CUDA`. The steps below are kept as the record of how it landed.

Earlier the same day, step 2 was done. The branch is merged (`4f323d81`, the owner's word), and its worktree and
local branch are removed. A rebuild of all graphs on the merged code was byte-identical to the committed graphs.
`bench/check_sol_node_equivalence.py` passed all 11 dispatch cases and both red controls on the card (13 CUDA cases
total) with zero skips once idle VRAM was free. ComfyUI has restarted and `/object_info` serves
`video_reference_rows` (121 graphs validated against live `:8188`). Step 1, the A/B, ran the same day
([`2026-11-17_sol_video_reference_rows_ab.md`](../../bench/results/2026-11-17_sol_video_reference_rows_ab.md)
has the sampler times and the renders).

The branch adds the input and teaches the generator to carry `rows`
(`workflows/build_workflows.py::SOL_ROWS_NESTED`), but until the landing **no shipped graph
used it**: a rebuild on the branch was byte-identical to the graphs on
`main`. Merging is meant to put it in every shipped graph, which takes all
of these steps, in order:

1. **The A/B first.** One ref2va graph with a `<Video N>` reference, the
   same seed, two arms: the shipped Sol settings, and per-segment rows with
   only video references routed. Judged by the owner on playback (picture and
   voice), sampler time from the run's record. Neither arm attaches the
   LSE reference balance (`attention.py::attach_lse_reference_balance`,
   from `main` after this branch was cut): where it is active Sol hands those
   blocks to dense (route `lse_balance`), so both arms would match there and
   the A/B would test the rows only on the other blocks. If routed video
   references lose, stop here: the branch can still land with the input,
   unused.
2. **Merge the branch.** Then restart ComfyUI by the recipe in
   [`../ops/comfy_notes.md`](../ops/comfy_notes.md) (check for an armed
   `H3_*` capture first), so `/object_info` lists `video_reference_rows`.
3. **Put it in the recipe.** In `workflows/h3_config.py`, directly after
   `SOL_RECOMMENDED_CUDA = dict(...)`, add
   `SOL_RECOMMENDED_CUDA.update(SOL_ROWS_VIDEO_REFERENCES_ROUTED)`.
   `h3_config.sol_for_graph` then hands it to every Sol graph.
4. **Regenerate every shipped graph.** From `workflows/`, run
   `<comfy-venv-python> build_workflows.py` (it validates against the
   restarted server's `/object_info`). Every shipped Sol graph gains the five
   `rows` keys. Never hand-edit the JSON.
5. **Checks.** `bench/check_sol_node_equivalence.py` (with the card),
   `bench/check_attention_defaults.py` (it grades every Sol graph against
   `sol_for_graph`, so a graph left unregenerated fails here),
   `bench/check_widget_deviations.py` (once step 3 enables
   `SOL_ROWS_VIDEO_REFERENCES_ROUTED`, declare `("MiniMaxH3Sol", "rows")` and
   `("MiniMaxH3Sol", "rows.video_reference_rows")` in
   `bench/check_widget_deviations.py::DECLARED` — not earlier while unused,
   since stale unexercised rows fail), `bench/check_node_ids.py`,
   `bench/check_literal_widgets.py`, then `bench/build_index.py`.
6. **Record it.** A dated entry in [`../decisions.md`](../decisions.md)
   naming the A/B record, and update this section and the node tooltip if
   the setting became the default.
7. **Clean up.** `git worktree remove` the branch's worktree and delete the
   branch.

What changes on a regenerated graph: only graphs with a video reference
route anything differently. On every other graph (text to video, first and
last frame, picture references, every image graph Sol runs on) the exact
rows form one run and the kernel call is the one `exact_kv_and_all_rows`
makes, with no `tau_map`. The build requirement does not change: the
`tau_map` option is on the same kitchen fork as the shipped `rotated`
quantizer ([`comfy_kitchen.md`](comfy_kitchen.md)).

**With neither chosen the kernel call is the one the node made before**: no
`tau_map` keyword is passed, which `bench/check_sol_node_equivalence.py` holds
by reading the keywords that reach the kernel. The stamp records the table's
name and the hash of its values, and the row setting
(`provenance.py::SOL_CLOSURE_KEYS`).

**Not done:** the route observer still computes its densities from `sink_q`,
so query rows made exact through the map read there as fully routed rows, not
as exact ones; the settings record says which policy ran. Nothing has been
judged or measured at the output with either input.

### The tau sweep, since 2026-10-03

    H3_SOL_SWEEP="dir=/path[,taus=...][,floor=1]" <comfy>/start.sh

The calibration instrument for a tau table. Armed, every attention call under
the sparse node runs the fallback once and Sol at each tau of a grid on the
same q, k and v, and the model gets the fallback's output: one render gives
every head of every block and step at every tau on identical inputs, and it
is not a Sol render (the stamp says so, `provenance.py::_returns_fallback`).
`sol_tau_sweep.py`'s docstring owns the record; `bench/run_tau_sweep.py`
queues the scenes and `bench/calibrate_sparse_table.py` fits a table. What
was measured before it was trusted, and what has not been run:
`../bench/results/2026-10-03_tau_sweep.md`. The node refuses to arm it
together with the observer or the probe.

### Live route telemetry, since 2026-09-01

Every routed-density figure above this line was an offline approximation:
`bench/analyze_routing.py` re-derives the router's decision from the eager
reference on captured activations, in float arithmetic the kernel does not use.
The kernel computes the real thing on every call -- the route stage writes one
int32 per (batch, head, query block) that the exact stage walks -- and the
public API discarded it with the workspace. It no longer does.

    H3_SOL_OBSERVE="dir=/path[,raw=0]" <comfy>/start.sh

Armed, `sol_attn_h3.py` hands the kernel a `blk_cnt` buffer on every Sol call
and `sol_observe.py` writes one JSONL row per override call -- every route, not
only Sol -- plus a uint16 raw sidecar of the full count tensor (183 KiB per
call at the canonical geometry, `raw=0` to skip it). `sol_observe.py`'s
docstring is the schema; the parts that matter when reading a file:

- **Identity is read at call time**, never at patch time, because ComfyUI
  caches the patched model across prompts. `prompt_id` comes from
  `comfy_execution.utils.get_executing_context()` and is the key `/history`
  uses; `executing_node_id` is the node running the forward, normally the
  sampler. The block label is published by a pre-hook and CLEARED by a paired
  post-hook, so a row without one is `scope: unknown`, not "token refiner".
- **Three figures, and the weighting is in the name.** `kernel_density` is
  `cnt / NTB` with the forced sink and diagonal pairs included: the cost.
  `ordering_effect_density` is `sum(cnt - forced) / sum(NTB - forced)` over
  rows outside `sink_q`, PAIR-weighted: the number `analyze_routing.py`
  computes and the one that joins the depth table above. `routed_density` is
  the distribution of the per-query-block fraction, QUERY-weighted, so its
  mean differs from the ratio wherever `forced` varies (sequence edges, a
  sink meeting the diagonal); it is statistics, not the join key. **The first
  revision called the last two "the same density"; Codex's review showed a
  five-block case where they read 0.5667 and 0.5833.** Segment figures carry
  both, overlap-weighted; the full segment table is on the row.
- **A canonical render has calls the override never sees.** Sage's per-block
  forward patch sits under Sol, and Sol's composition gate hands a declined
  call straight to it, so on an outside-window step the 50 DiT calls run on
  Sage without touching `optimized_attention`. Those are recorded from the
  gate as `route: composed_patch` with the verdict leading the reason
  (`outside_range: ...` or `ineligible: ...`), block label and all, no counts.
  The first revision missed them and would have shown a dense step as two
  refiner rows; the same review found it from the source.
- **The producer asserts its own shape** -- floor, ceiling, `sink_q` rows at
  NTB -- and a failure aborts the render rather than thinning the file.
- **Timing from an armed render is not quotable**; the header says so. Each
  Sol call synchronizes once to copy its counts.

- **The record names the workflow it ran under, and whether the process was
  cold.** A `render` row per prompt id carries the running graph's hash
  (hashed as `provenance.py` hashes it), the shipped file it is byte-identical
  to when it is one, a summary (PDD LoRA and step count, UNET, sampler,
  scheduler, canvas, length), and `process_render_index`: 0 is the first
  prompt after a restart, anything higher ran with models and node outputs
  already resident. A restart is a new file with its own header and pid.
  Routed counts are a function of the inputs, so cold and warm renders of
  one graph at one seed must agree bitwise; that is a control, not an
  assumption.

What it cannot say: WHICH key blocks were chosen (`blk_idx` is not recorded)
and what the route cost in error. `bench/check_sol_observe.py` grades the
recorder; the count semantics are pinned upstream in
`tests/test_sol_attn.py` on the branch, as equalities at both tau extremes.
`bench/grade_sol_record.py` grades a live record structurally -- every
forward carries blocks 0-49 once, routes match the window and the dense
list, counts only on `sol` rows, CRCs verify, the prompt id joins `/history`
-- and `bench/sol_observe_report.py` reads one. **First live record
2026-09-01**: the canonical PDD graph as shipped, 400 rows, eight forwards,
four inside the window at 46 `sol` plus the four dense blocks and four
outside as `composed_patch`, graded clean. Two things that record corrected
before anyone quoted it: the shipped t2v graphs hand the sampler
already-projected text, so there are NO sampler-time refiner rows (the
"two per forward" expectation was a source read of a path these graphs do
not take), and the chain assert's probe runs on a fresh thread that did not
inherit the executing context until `assert_chain.py` copied it in.

### Where the call's time goes, measured 2026-09-17

Two instruments, and a record that joins them:
`bench/results/2026-09-17_sol_stage_profile.md`.

`bench/profile_sol_stages.py` replays captured full-length q/k/v through the
kernel with the node's own sink ranges and `SOL_RECOMMENDED_CUDA`, and splits
device time by kernel name into preprocess, vtranspose, route, exact and the
token stage. Each row carries a `coverage` figure, the summed kernel time over
the same call timed with no profiler attached, so a split that does not add up
to the call says so.

`sol_call_timer.py` is the check on the replay. `H3_SOL_TIME=<out.jsonl>` on
the server process records the device time of every attention call the
override handles in a real render, route and block included, from CUDA event
pairs that are only read once complete, so arming adds no synchronisation
point:

    H3_SOL_TIME=/path/to/calls.jsonl <comfy>/start.sh

Its `dense` rows are the chained fallback's live cost on the steps outside
Sol's window, which is what prices `start_percent`.

What they found, in direction only: the exact stage is nearly the whole call
at every captured block and step, and its time follows routed density; routing
and the pooled tail are negligible; `rotate` and token routing each add a
visible fraction, `qk_balance` almost nothing; a call costs the same inside a
render as alone; and on the shipped 16-step graph the dense steps before
`start_percent` cost more attention time than all the Sol steps together.
Whether the exact stage is bound by staging or by compute was answered the
same day without `ncu` (performance counters are admin-only on the owner's
machine): three probe builds of the kernel, stage only, compute only and
neither, timed against the kernel as written
(`data/results/2026-09-17_sol_exact_stage_vs_compute.json`). Compute is the
critical path and the async staging hides behind it, so sharing staged blocks
between query blocks has little to give on this card and no single change to
the stage is large. The levers are `start_percent` and routed density.

### The one silent exception to "Sol is on in every shipped video workflow"

**A masked attention call declines to the fallback backend, and until
2026-08-30 it did so with no log line at all -- not even under `verbose`.** The
render succeeds, runs on sage rather than Sol, and nothing says so. That is the
same shape as the silent dense-fallback this node's patch-time API assertion
exists to prevent, differing only in that this branch is deliberate, which a
reader looking at a finished render cannot see.

It now warns once per process. **Unreachable on every shipped graph today** --
no node here writes `noise_mask`, no shipped graph wires a mask-typed node, and
the only repo-wide `denoise_mask` is `=None` in one bench script -- so nothing
is wrong now; it would arrive quietly the day anyone adopts masked H3. Raised
by a peer session, and worth knowing that `_ineligible`'s own "masked
attention" reason is DEAD from the override path: `_run` is called with `None`,
because `override` has already returned dense. The live handling is the one in
`override`, and it was the silent one.

### `pooled_tail=False` is SLA, and that is the reason it is exposed

*2026-09-27: the SLA lane is closed and `pooled_tail` is retired with it; the
tail is always on. This section is the record of why the switch existed.*

Upstream's own tests call it "the SLA / VSA fine stage". With `top-k (SLA)`
selection it reproduces the routing the lightx2v Turbo-SLA LoRA was distilled
under -- on the CUDA kernel, through `optimized_attention`, which reaches all
52 `Attention` modules rather than the 50 that a `diffusion_model.blocks` object
patch could see. That node is deprecated in part for exactly that gap
(`docs/ops/open_experiments.md` #20), and this closes it, with one caveat: the two
token-refiner calls sit at ~311 rows and `min_tokens` declines them, so
covering them means dropping that threshold deliberately.

**Nothing here has rendered under it.** `pooled_tail=False` on the base model
deletes the published method's own correction and keeps the sparsity, which is
a worse approximation with no compensating training. The arm that would justify
it is a Turbo-SLA LoRA arm. Graded against the algorithm's eager reference at
small shapes, the kernel implements it faithfully
(`bench/check_solattn_correctness.py`, four cases added 2026-08-30 covering
`tail`, `block_len` and `coarse_gate`); that is arithmetic, not quality.


### What has actually been measured on it here

#### Selection: top-k against adaptive tau, 2026-08-22

Upstream's own question (kijai, on PR 117): adaptive tau against top-k, with
and without the SLA LoRA. Six arms, one graph, matched seeds, alternating, two
timed runs each on a freshly started server, at 1344x768 and 362 frames on the
`subway` scene. Kernel build `0.2.31+sol.23d1a66`.

| | vs `adaptive tau` at 1.0 |
|---|---|
| `top-k`, keep 15% | 4.7% faster (SLA), 4.6% (v1.1) |
| `top-k`, keep 10% | 10.3% faster (both) |

**The LoRA makes no difference: the two students land within 0.06s of each
other at every selection.** Top-k's cost is identical across them to 0.04s,
which is what density fixed by construction should look like -- keep 15% of
blocks and the attention work is the same whatever the model does. Adaptive tau
has no such guarantee, and on this workload it happens not to need one.

Record:
[`data/results/2026-08-22_sol_selection_verdict_subway.json`](../../data/results/2026-08-22_sol_selection_verdict_subway.json).

**An earlier run the same day reported the opposite shape and is void** -- a
sign flip of about 20 points that did not replicate after a server restart.
`docs/ops/evidence.md` carries it, and the rule it produced: do not time an arm set
on a long-lived session.

**Quality is not in these numbers and this pair of selections cannot be A/B'd
by watching**, because their trajectories diverge and the clips are different
samples. What the clips DID show is a failure neither selection owns: in 11 of
12, a character introduced after a cut takes over the singing that belonged to
the character before it.
[`data/results/2026-08-22_subway_speaker_bleed.json`](../../data/results/2026-08-22_subway_speaker_bleed.json)
records it, and it is a finding about the model and the prompt rather than
about attention -- it appears under both selections and both LoRAs.

#### End to end, 2026-08-14

First e2e measurement of the CUDA node. 1344x768, **362 frames** (107,856
video tokens, above the ~60k floor), 16 steps, `res_multistep`/`simple`,
2 runs plus a discarded warmup, arms alternating, kernel build
`0.2.31+sol.c04ef20`.

| arm | sampler | vs sage |
|---|---|---|
| sage only | 794.7s | 1.000x |
| **shipped (Sol on)** | **493.4s** | **1.611x** |
| shipped, `centroid_tail=0` | 505.8s | 1.571x |
| shipped, `reuse_qkv_memory=1` | 493.5s | 1.610x |

Run-to-run spread was 0.1% on sage and 0.12% on shipped, so the ordering is
not noise.

**Read the baseline before quoting 1.611x.** That sage arm ran
`mode="auto"` -> `fp8_cuda++`, not the shipped `fp16 (most accurate)`,
because the bench had drifted from `h3_config.py` (see `docs/ops/checks.md`).
fp8 sage is the *fast* kernel, so this ratio **understates** against the
shipped configuration. **The understatement is not clean, though.** This
paragraph used to say that with Sol on sage takes **zero** DiT calls, so the
mode affected the sage-only arm and nothing else. That is the claim retracted
at the top of this page, and it survived here after being fixed in two other
places -- caveat decay, in the exact form `docs/ops/checks.md` describes. Sage
runs 5 of 16 steps in the Sol arm, so the fp8 drift hit **both** arms: 16 of
16 steps in sage-only, 5 of 16 in shipped. Correcting both to fp16 slows
sage-only more, so the direction still understates -- but the magnitude is not
pinned, and a corrected re-baseline is the number to quote.

**`centroid_tail` is worth 2.5%**, not the 5-10% upstream reports e2e
(1.611x against 1.571x). Two consequences: it is not where the CUDA
advantage over Triton comes from, and if upstream makes the toggle
unconditional, little is lost here.

**`reuse_qkv_memory` is unmeasured, not neutral.** It came back identical on
time and VRAM, but the VRAM column at the time was reporting torch-active
bytes rather than device usage and resolved only the resident-weight plateau
-- every arm agreed to the megabyte. The instrument could not have shown a
saving. Re-run pending with a device-level metric.

#### End to end, 2026-08-16: a clean Sol-versus-dense number

**Sol-Attn is worth 1.896x on the sampler**: 860.8 s dense against 454.0 s
sparse, 1344x768, 294 frames, 16 steps, one run per arm.

This is the number to quote instead of the retracted 1.611x, and the reason is
the baseline. Both arms are the **same shipped config with only `dense_blocks`
changed**, so the comparison isolates the sparsity and nothing else. The 1.611x
arm compared against an fp8 sage baseline no graph ships, which is wrong in a
direction nobody has pinned.

It came out of the ordering sweep, whose other five arms are about token order
and live in [`docs/archive/morton.md`](../archive/morton.md) with the method. Two caveats travel
with it: one run per arm, and 294 frames rather than the shipped 362.

**Do not quote peak VRAM from that run.** Morton appeared to save 3.7 GB across
all three sparse curves; the dense control showed it *costing* 2.1 GB. Opposite
signs, so it is an allocator artifact, not an arm effect.

#### End to end, 2026-08-18: sage mode against Sol reachability, and why the shipped sage default changed

**The data is [`bench/results/2026-08-18_attention_defaults.json`](../../bench/results/2026-08-18_attention_defaults.json),
generated by [`bench/make_attention_defaults_json.py`](../../bench/make_attention_defaults_json.py).
Read the ratios there, not here.** They are deliberately not restated in this
prose: a figure copied into a sentence is a second copy, and this page already
carries a retraction table full of numbers that outlived their conditions.

Six arms, one variable each, same graph and seed. The two axes are the sage
kernel mode and whether a `SolAttnMiniMax` node is **reachable from an output
node** — not whether it is present, which is the distinction
[`docs/ops/evidence.md`](../ops/evidence.md) records a capture provenance field getting
backwards. Three things came out of it that change what this repo ships:

- **The shipped sage default moved to `auto`**, set in
  [`workflows/h3_config.py`](../../workflows/h3_config.py)`::SAGE_NODE` and written
  into every graph by [`workflows/build_workflows.py`](../../workflows/build_workflows.py).
  The reason is not the speed, which was always known and always accepted. It is
  that the surviving argument for `fp16 (most accurate)` was a perceptual A/B
  taken at 124 frames with **Sol-Attn absent**, one day before Sol landed. With
  Sol on, sage runs only the steps outside the sigma window, so fp16 was being
  paid for on every step and delivering on a minority of them. The full reasoning
  and what would reverse it are in the `SAGE_NODE` comment.
- **Sol's own per-step cost does not move with the sage mode.** The sparse-step
  figure is the same in both arms, so the entire fp16 difference sits in the
  dense steps. That is why the sigma window and the sage mode interact, and why
  picking the mode first is the right order.
- **An unreachable Sol node is expensive and silent.** A hand-built graph with an
  *active* `SolAttnMiniMax` whose MODEL output feeds nothing renders dense and
  looks entirely normal. `bench/preflight_graph.py` reports this now, on
  UI-format graphs too; see [`docs/ops/checks.md`](../ops/checks.md).

Caveats travel in the data file rather than here, because that is the artifact a
later reader will quote. The load-bearing one: the board power limit was not
stock for this run, so the **ratios** hold and the absolute seconds are not
comparable to anything recorded earlier on this box.

#### Kernel level

On a 4090, `B=1 T=512 H=4 D=128` bf16 at tau 1.3, against the eager reference
the algorithm's author wrote:

- **The two backends' arithmetic is equivalent.** CUDA 0.999919 from the
  reference, Triton INT8 0.999885, Triton bf16 0.999995.
- **They run different tail modes.** CUDA defaults `centroid_tail=True`; Triton
  is per-row and has no such parameter. Measured by grading each against both
  reference modes, not read off the source.
- **`reuse_qkv_memory` is numerically identical** to the normal entry -- cos
  0.999810 against dense SDPA on a fully-exact control, both to six digits. It
  changes where the output lands, not what it is.

#### The exact branch is all-INT8, and that is worth knowing

`sol_attn_exact.cu` runs `mma_s8` for QK into int32 and `mma_u8s8` for PV --
uint8 P, int8 V -- with fp32 output accumulation and bf16 I/O. There is no
fp16/bf16 MMA anywhere in the Sol kernels and no option to enable one, which
is why `int8_qk`/`int8_pv` do not exist on this node: they are unconditional.

This sits oddly beside sage running `fp16 (most accurate)` on the small calls,
but see the note under Quality before drawing the obvious conclusion -- the
accuracy figure that argument rests on is a synthetic-input number.

### `centroid_tail` may stop being a toggle

Upstream is weighing making it unconditional — "probably should even if it's
technically a bit more lossy", on the grounds that there are too many options
for an average user, with model-specific defaults as the alternative. Reported
from conversation, not a shipped change.

**Two things found 2026-08-16 make that likelier, and both raise the stakes on
the A/B.** Sol-Engine's own public entry point has **no toggle at all**
(`coderef/Sana/techniques/sparse_backends/sol_attn/interface.py:413-424`; the copy Sol-H3 vendors has none either), so the reference implementation already treats it as
unconditional. And the paper treats the correction as its core contribution
rather than an optimisation, with an ablation showing its advantage growing as
sparsity rises. A knob this page priced at 2.5% of render time is the thing the
method is *for*. See [`docs/attention/sol_upstream.md`](sol_upstream.md).

If it lands, `centroid_tail=False` disappears and the A/B that separates the
toggle from the kernel becomes unrunnable. **That experiment has a clock on
it.** `SOL_CUDA_DEFAULTS` pins the value, but pinning cannot survive an input
being removed — passing a key the node no longer declares is an error.

---

## The Triton node

`SolAttnPatch`, from [ComfyUI-SolAttn_triton](https://github.com/kijai/ComfyUI-SolAttn_triton).

### Its status: DELETED 2026-08-16, and what that cost

**The pack is gone from this tree.** Not moved — deleted, commit `6872dfd`.
Recoverable from `github.com/kijai/ComfyUI-SolAttn_triton` at `842c4ea`.
`SolAttnPatch` and `SolAttnBlockProbe` are absent from a live `/object_info`;
verified after a restart.

**This section argued for keeping it until an hour before the deletion, and
that argument is left here rather than removed**, because one leg of it was
resolved and the other was accepted as a cost. Deleting the argument would hide
which.

**The runtime case was never in doubt.** `SolAttnMiniMax` (CUDA) is what every
graph wires and what the owner runs in everything. Zero shipped graphs ever
referenced the Triton nodes, and `check_sol_kernel.py`'s `no_triton_graphs`
case fails the build if one drifts back.

**Dependency 1 — RESOLVED, and it had to be before deletion was safe.**
`bench/check_solattn_correctness.py` used to hard-require the pack: it loaded
the Triton kernels up front and returned 2 on failure, *before* its CUDA arm
was reached. So deleting the pack would have turned the only independent
correctness check on the CUDA kernel into a permanent skip — and exit 2 here
reads exactly like a check that passed. That coupling was an accident of
control flow, not of method: the CUDA arm never needed Triton. The check now
grades CUDA only, its red control was shown red against a copy, and it runs
green with the pack absent.

**Dependency 2 — NOT resolved. This is a real cost and it is open.**
`SolAttnBlockProbe` computed every attention call both sparse and dense and
logged per-block relative error worst-first. It was the instrument for choosing
a `dense_blocks` list, it had **no CUDA equivalent**, and it is now gone from
the tree. Consequences, stated plainly so nobody plans against a tool that is
not here:

- `SOL_ARTIFACT_INSURANCE = dict(tau=1.3, dense_blocks="33-35,39-42")` in
  `h3_config.py` is a **guess**, sitting unwired pending a probe run — and that
  run is now blocked on an instrument that does not exist in this tree.
- `dense_blocks` is the stated fix for the object-dissolve artifact under
  Quality. There is currently no way to choose the list from measurement.
- The replacement is scaffolded and **not implemented**: `sol_block_probe.py`
  in this repo, all stubs, port target `842c4ea:__init__.py:323-342`. Until it
  lands, "run the probe" is not an available action.

**Still unverified, and it decides whether the port is even possible:** whether
a probe wrapping `optimized_attention_override` sees the CUDA node's DiT calls
at all. The CUDA node object-patches the 50 DiT forwards; reading
`_compose_module_patch`, it calls `stock()` inside the sigma window, which
should reach the override. That is an inference, and the Ordering section below
documents two nodes that look like they compose and do not. One render settles
it, and it is the first thing the port needs.

**Third role, genuinely only historical:** `--sol-backend triton` reproduced
pre-2026-08-14 numbers and now refuses at argparse. Every number it could have
reproduced already carries this page's "do not rely on" caveats.

### Knobs

Its knob set differs: it has `int8_qk`, `int8_pv` and `use_tma`, and lacks
`centroid_tail`, `routed_cap_percent` and `reuse_qkv_memory`. `SOL_RECOMMENDED`
and `SOL_BASELINE_124F` in `h3_config.py` are both written in this vocabulary.

**`int8_qk` selects a different kernel, it does not toggle a dtype.** Read from
`kijai/ComfyUI-SolAttn_triton@842c4ea:__init__.py:214`: `kernel = _sol_attn_int8_kernel if
int8_qk else _sol_attn_kernel`, logged as `int8` or `bf16` (`:222`). So a
bf16-arm against an int8-arm varies the PV dtype, the QK dtype **and** the
implementation at once, and cannot price any one of them. `int8_pv` is passed
only when `int8_qk` is on (`:213`) and **defaults to `True` on the node**
(`:468`) — `SOL_BASELINE_124F` pins it `False`, which is the only reason the
bench's `sage+sol+int8qk` arm is int8-QK with bf16-PV rather than full int8.

### Where the exact work actually goes, by depth

**Measured 2026-08-16** on the 362-frame 1024x768 three-reference capture,
`tau` 1.3, 4 of 56 heads, via `bench/analyze_routing.py`. This is the most
directly actionable table on this page, because unlike the ordering work it
concerns knobs that ship **on**.

| block | diagonal | sink | routed | total exact | `tau` can address |
|---|---|---|---|---|---|
| 0 | 0.2% | 16.6% | 29.8% | **46.6%** | 64% |
| 8 | 0.2% | 16.6% | 12.3% | 29.1% | 42% |
| 24 | 0.2% | 16.6% | 11.3% | 28.1% | 40% |
| 49 | 0.2% | 16.6% | 10.9% | 27.7% | 39% |

Two consequences, both live:

- **The sink is a floor `tau` cannot reach.** 16.6% of all (query block, key
  block) pairs at every depth — 256 sink blocks of 1,539, exactly the
  conditioning share of the sequence. On reference-heavy work only ~39-42% of
  the exact work is `tau`-addressable at depth. Turning `tau` up past the point
  where quality goes has a hard ceiling on what it can buy, and that ceiling is
  set by reference load rather than by the knob.
- **Block 0 is a 1.7x outlier.** It routes 29.8% against ~11% everywhere
  deeper, which is the same shape as `analyze_capture.py`'s finding that early
  attention is near-uniform and leaves a block-sparse router little to exploit.
  `dense_blocks="0"` would cost roughly 1% of total compute **by arithmetic**
  and remove the depth where sparsity is least effective anyway.

**`tau_profile` and `dense_blocks` both ship empty as of 2026-09-02.** The
former `0-1` and `0-2,32` states remain useful historical arms, not validated
production lists. The `dense_blocks="0"` cost figure below remains derived, not
measured end to end; block 0's high routed density is a cost observation and
does not by itself say that the block should be protected.

**The 16.6% is confirmed, by a second path.** It was derived from `video_start`
when first reported; `bench/count_packed_rows.py` now builds the real
`PackedLayout` and reads the segments off it, which reproduces the whole
sequence exactly — 98,524 rows, zero residual — and gives **256 sink blocks of
1,539, 16.6%**. Two independent routes to the same number, one of them the
object the model itself constructs.

The segment breakdown, since nothing else in this repo has ever printed it:

| segment | rows | span |
|---|---|---|
| text | 7,737 | [0..7,737) |
| ref_img | 777 | [7,737..8,514) |
| ref_img | 2,500 | [8,514..11,014) |
| ref_img | 4,128 | [11,014..15,142) |
| audio | 1,206 | [15,142..16,348) |
| video | 82,176 | [16,348..98,524) |

`text` is the one number not counted here — it needs the text encoder, so it is
recovered as the residual against the capture's real sequence length and marked
as such by the tool rather than guessed.

### The frontier, at 362 frames

Above the token floor, so these hold. Sampler time, same seed, warmup
discarded, arms alternating, 1344x768, 20 steps:

| arm | sampler | vs sage |
|---|---|---|
| sage only | 991.0 s | 1.00x |
| sol, no int8, tau 1.2 | 827.9 s | 1.20x |
| sol + `int8_qk` + `int8_pv`, tau 1.2 | 714.9 s | 1.39x |
| + tau 1.6 | 648.2 s | 1.53x |
| + tau 2.0 | 602.9 s | 1.64x |

Sparsity and int8 are separate levers of comparable size. **Do not read the tau
1.6 and 2.0 rows as recommendations** — both sit above where the artifact under
Quality appears. They are kept because the cost of each quality knob is only
legible against them.

### The frontier, at 124 frames — BELOW THE FLOOR

Kept for the record. 20 steps:

| config | sampler | vs nothing | vs sage |
|---|---|---|---|
| no sage | 342.1 s | 1.00x | — |
| **sage** | **178.7 s** | **1.91x** | 1.00x |
| sage + sol (`int8_qk`) | 155.0 s | 2.21x | 1.15x |

At the time this was read as "15% is a floor, and length is why", with attention
at ~50% of the step at 124 frames rising to ~76% at 362. That reasoning was
right and the 362-frame table confirmed it. But the measurement itself sits at
37,296 tokens, under the ~60k floor, so it should not be used as a baseline for
anything new.

These arms ran against a Sol-Attn build from 2026-08-05 whose commit was not
recorded — see the process note below.

### Where the time goes

Profiled one forward, 50 DiT blocks, device time only:

| | sage dense | sol sparse (`int8_qk`) |
|---|---|---|
| attention kernel, all 50 blocks | 4296 ms | **2668 ms** |
| per block | 85.9 ms | **53.4 ms** |
| sol routing + quant prep | — | 161 ms (2.1%) |
| everything else | 4944 ms | 4935 ms |
| whole forward | 9240 ms | 7603 ms |

**Non-attention time matches to 0.2%**, which is the control: only attention
changed, so the patching surface is clean.

---

## The unit trap: kernel speed is not end-to-end speed

Upstream reports **CUDA at 1.4x over Triton, end to end**, and separately that
**`centroid_tail` is worth ~5–10% end to end**. The `centroid_tail` tooltip's
"~1.4x faster" is the *operation*.

Pairing those two 1.4x figures — as this document did briefly on 2026-08-14 —
is numerology across different denominators. When only the kernel changes, e2e
speedup can never exceed kernel speedup, so a 1.4x *e2e* win demands a kernel
gap considerably larger than 1.4x; a knob worth 1.4x on the op cannot produce
it, and upstream's own 5–10% figure confirms it does not.

**Never quote a number from `bench_minimax_attn.py` against one from
`bench_e2e_h3.py`.** Attention is only part of a step, and Sol runs only inside
the sigma window on top of that.

---

## The sigma window is not a step fraction

`start_percent` and `end_percent` pass through `percent_to_sigma`, which for a
flow model is `time_snr_shift(shift, 1 - percent)`. H3 runs `shift_video=12.0`,
which bends the curve hard. Computed for `simple`:

| start (end=0.9) | 16 steps | 20 steps |
|---|---|---|
| 0.0 | 15/16 sparse (94%) | 19/20 (95%) |
| 0.1 | 13/16 (81%) | 17/20 (85%) |
| **0.2 (shipped)** | **11/16 (69%)** | **14/20 (70%)** |
| 0.3 | 10/16 (62%) | 13/20 (65%) |
| 0.4 | 8/16 (50%) | 11/20 (55%) |

At 20 steps, `0.2 / 0.9` gives 6 dense steps — 5 leading, 1 trailing — which is
exactly the "simple's 6" recorded when `beta57` was dropped for putting 10 steps
dense instead. Independent path to the same number.

The shape that matters: **0.2 → 0.3 costs one step out of 16.** Not linear.
`end_percent` 0.9 → 1.0 buys exactly one step (shipped since 2026-09-11).

This is also why the scheduler is pinned to `simple`: a different scheduler puts
a different number of steps inside the same percent band, so a scheduler A/B
that does not account for it is measuring two things at once.

---

## References are pinned exact, and a video reference dominates

`_sink_blocks` covers rows `[0, video_start)`. From `PackedLayout` that is text,
keyframe `cond`, keyframe `cond_audio`, `ref_img`, `ref_audio` **and the target
audio segment** — every reference type, whatever it is.

**"Pinned exact" is exact for audio and off by one part in a thousand for
visual, and the distinction is worth keeping because this whole argument turns
on those rows being immovable.** The pin is a per-row timestep, not a mask:
`comfy/ldm/minimax/model.py:32-33` sets `VISUAL_COND_TIMESTEP = 0.999` and
`AUDIO_COND_TIMESTEP = 1.0`, applied at `:566-567` as `max(t, aug)` over the
`cond` / `ref_img` and `cond_audio` / `ref_audio` segments. So visual reference
rows carry a deliberate 0.001 of noise augmentation and audio rows are clean.

Verified against a second implementation on 2026-08-16: DiffSynth's H3 pipeline
uses the same formula with the same two constants (`imgvid_cond_noise_aug =
0.999`, `audio_cond_noise_aug = 1.0`, `coderef/DiffSynth-Studio/diffsynth/pipelines/minimax_h3_audio_video.py:38-39`). Two
independent sources agreeing makes this one of the better-supported claims on
this page. It changes nothing about Sol — the rows are still pinned and still
unsparsifiable — it just is not "exact". *Corrected 2026-11-04: the two
constants are unchanged and sit at `:38-39` at DiffSynth origin/main `08fdc0da`.
This line used to cite `coderef/DiffSynth-Studio/diffsynth/pipelines/minimax_h3_audio_video.py:35-36`.*

Row counts differ by two orders of magnitude between types (measured, see
`docs/core/h3_references.md`, at 1344x768):

| reference | DiT rows | also adds to text |
|---|---|---|
| audio, per second | 80 | — |
| image at `match` | ~1,008 | — |
| image at `max`, 1024x1024 | 4,096 | +4,096 |
| image at `max`, 1280x720 | 7,296 | +7,296 |
| video, 960x544, 124 frames | 18,870 | ~+1,700 |
| video, 960x544, 345 frames | **52,020** | +4,667 |

Images and videos pay in **two** segments, and the text segment is inside the
sink as well, so a reference grows the exact region twice.

Share of attention forced exact at a 362-frame 1344x768 target (arithmetic over
those row counts; `S` = sink rows, `T = S + V`, exact work is `T*S` for
`exact_kv` and `2*T*S - S²` for `exact_kv_and_rows`):

| configuration | `exact_kv` | `exact_kv_and_rows` |
|---|---|---|
| t2v, no references | 1.5% | 2.9% |
| 3 images at `match` | 4.1% | 8.1% |
| 3 images at `max` 1280x720 | 29.6% | 50.5% |
| 1 video ref, 124 frames | 17.1% | 31.2% |
| 1 video ref, 345 frames | **35.1%** | **57.9%** |

> ### That `exact_kv_and_rows` column is the v1 formula. Recomputed 2026-08-16.
>
> The retraction of this table has existed since 2026-08-16 (`docs/ops/evidence.md`,
> and the "Do not rely on" row above), but **three claims in the prose below it
> were never updated** and went on asserting the withdrawn numbers. Fixed here.
>
> `2*T*S - S²` assumes dense queries over **all** `S` sink rows. v2 of the node
> runs dense queries over the **target audio segment only** — `_sink_blocks`
> returns `sink_q = (audio_start // 64, video_start // 64)`
> (`vendor/sol_attn_minimax.py:487-494`). With `A` = target audio rows, exact
> work is `T*S + A*T - A*S`, which reduces to the old formula exactly when
> `A = S`.
>
> `A` is **measured**, not assumed: `temporal_shape(362)` gives `audio_t` 603,
> and the segment is `audio_t * 2` = **1,206 rows** (`comfy/ldm/minimax/model.py:391`).
>
> | configuration | `exact_kv` | v1 `_and_rows` | **v2 `_and_rows`** |
> |---|---|---|---|
> | t2v, no references | 1.5% | 2.9% | **2.6%** |
> | 3 images at `match` | 4.1% | 8.1% | **5.1%** |
> | 3 images at `max` 1280x720 | 29.6% | 50.5% | **30.2%** |
> | 1 video ref, 124 frames | 17.1% | 31.2% | **17.9%** |
> | 1 video ref, 345 frames | 35.1% | 57.9% | **35.6%** |
>
> **The control that says the method is right:** recomputing the v1 column from
> the doc's own `2p - p²` reproduces all five published figures to within
> rounding. Only then was the v2 formula applied.
>
> **`S` is not reconstructible, and the conclusion does not need it.**
> Attempted 2026-08-16. `A` is measured, the formulae are read from source, and
> `bench/count_packed_rows.py` now makes video and target audio exact — but
> recomputing `S/T` from those plus `docs/core/h3_references.md`'s measured
> reference costs reproduces the published `exact_kv` column on only **2 of 5**
> rows (1.4% against 1.5%, 29.5% against 29.6%) and misses the video-reference
> rows badly (49.4% against 35.1% at 345 frames). The gap is the text estimate
> at heavy reference load, which needs the encoder. So the `exact_kv` column
> cannot be promoted to measured by arithmetic; that would take a render per
> configuration.
>
> **What makes this survivable is that the finding is insensitive to `p`.** The
> v1 swing is `p - p²` and the v2 swing is `(A/V)(1-p)²` with `A/V` = 0.0112,
> so across the whole plausible range:
>
> | `p` | v1 swing | v2 swing |
> |---|---|---|
> | 17.1% | 14.2 pts | 0.77 pts |
> | 35.1% | 22.8 pts | 0.47 pts |
> | 49.4% | 25.0 pts | 0.29 pts |
>
> **The v2 swing stays under a point wherever `p` actually lands, and shrinks
> as `p` grows** — so if the published column understates `p`, as the
> recomputation suggests, `sink_conditioning` matters *less* than stated here,
> not more. "Not the dominant knob at reference load" holds on any reading.
> Quote the swing; treat the absolute levels as the derived figures they are.

**The mechanism, which is the part worth carrying:** v1 and v2 diverge in
proportion to **how much of the sink is references rather than target audio.**
On t2v the audio segment is most of the sink, so the two agree. At heavy
reference load `A/S` falls to about 2%, the dense-query term nearly vanishes,
and `exact_kv_and_rows` collapses onto `exact_kv`.

**"More context" is not "more sparsity" — but the sink is not what causes it.**
One long video reference forces about **36%** of attention exact, not 58%, and
essentially all of that is the exact-KV side, which `sink_conditioning` cannot
turn off. The reference rows are the cost; running their queries dense was
never the cost.

**`sink_conditioning` is NOT the dominant knob at reference load. Retracted
2026-08-16.** The claim was a 23-point swing at 345 frames. Under v2 the same
swing is **0.5 points** (35.1% to 35.6%), which is smaller than `start_percent`
0.2 → 0.3, smaller than `tau`, and inside any plausible run-to-run spread. The
knob still does what it is for — it keeps the generated audio's queries exact —
but it is a quality knob with a rounding-error price, not a speed lever.

**The v1 path is unreachable on this box. Checked 2026-08-16, having been
guessed at first.** `_sink_blocks` falls back to `sink_q = sink_blocks` when the
layout published no audio span (`vendor/sol_attn_minimax.py:489-491`), and this
page previously said the old column was therefore "stale rather than dead".
That was an inference from reading the fallback, not a check of whether
anything reaches it.

It does not. `PackedLayout` appends the target-audio segment
**unconditionally** — `comfy/ldm/minimax/model.py:390-391`, whose own comment
reads "target audio then target video, always the last two segments" — so
`next(kind == "audio")` always finds one and `audio` is never `None`. Verified
by construction across every shape a shipped graph can take, including
`audio_t=0`, which still yields an `audio` segment of zero rows rather than no
segment:

    t2v 362f            audio_t=603   audio segment present, 1,206 rows
    t2v 124f            audio_t=207   audio segment present,   414 rows
    audio_t forced 0    audio_t=0     audio segment present,     0 rows

So **the v1 column prices nothing that runs here** and the table above is the
whole story for every shipped graph. Two things follow, and the second is why
the fallback should stay:

- The degenerate case is not v1. At `audio_t=0` the audio segment is empty, so
  `sink_q` spans at most one block — `exact_kv_and_rows` collapses onto
  `exact_kv` rather than reverting to the old behaviour. No shipped graph hits
  even this; every one generates audio.
- **The fallback is a guard against an upstream contract change, not dead
  code.** It fires exactly if `PackedLayout` stops appending audio
  unconditionally — which is the class of breakage that hit this repo on
  2026-08-13, when upstream dropped `frame_count` from the same class and every
  graph failed at the Preflight node. Nothing in `bench/` can catch that in
  advance; the fallback is what turns it into degraded pricing instead of a
  crash.

### The sink conflates two things worth separating

`final_layer(h, t_emb, video_seg, audio_seg)` reads out only the target video
and target audio segments. So the sink holds:

- **reference and conditioning rows** — outputs discarded. They matter only as
  keys and values for later layers, so running *their queries* dense is
  second-order.
- **the target audio segment** — decoded output, first-order, and the stated
  reason `exact_kv_and_rows` is on at all.

`exact_kv_and_rows` treats both identically. Target audio is a single contiguous
segment immediately before video, so `sink_q = [audio_start // BLOCK,
video_start // BLOCK]` runs only the audio queries dense.

**Since 2026-09-04 there is a fourth mode, `exact_kv_and_all_rows`, that runs
every conditioning query row dense: `sink_q = sink_blocks`, which is also the
range `exact_kv_and_rows` falls back to when no audio span was published.**
It exists because the standoff probe record
(`data/results/2026-09-03_sol_probe_base16_standoff.json`) has the text
segment disagreeing most in every block and audio least, and audio is least
precisely because its query rows already run dense. The kernel's `sink_q` is
one range, so text cannot be made dense without the rows between text and
audio, which on ref2v are the references. Per mode, the derived pair is
graded on CPU by `bench/check_sol_node_equivalence.py`.

**This was written as a proposal, and it SHIPPED. Corrected 2026-08-16, having
been stale since 2026-08-14.** The paragraph used to end "the node hardcodes
`sink_q = sink_blocks`. A proposal, not a measurement, and upstream's call."
Upstream took the call: commit `1b675c6` installed v2 (`d856ba83` upstream),
schema-identical to v1, and `_sink_blocks` has returned the narrowed span ever
since (`vendor/sol_attn_minimax.py:487-494`). The cost consequence is in the
recomputed table above, and it is large: this is why `sink_conditioning` stopped
being the dominant knob at reference load.

**The span it narrows to is the right one, verified rather than assumed.**
`_patch_packed_layout` takes `next(kind == "audio")`, and a reference
soundtrack cannot match it: reference audio is labelled `ref_audio`
(`comfy/ldm/minimax/model.py:364`, `:377`) while the target segment is appended
as `audio` immediately before `video` (`:391`, `:398`). So the fallback at
`:489-491` fires only when there is no target audio at all.

---

## Quality

**REOPENED.** Everything in this section was judged from still frames, and the
failure mode that matters is temporal. Read the next subsection first.

### There is no usable fp8-vs-fp16 sage accuracy figure, and the ratios are gone

**Withdrawn 2026-08-16 by the owner, as untrusted.** This subsection used to
carry two competing accuracy ratios for sage's fp8 against its fp16 PV -- one
from a synthetic `torch.randn` sweep run here, one smaller figure reported
secondhand from the sage fork's captured activations -- along with the
`mean_rtol` values behind both. Every one of those numbers has been removed
from this repo rather than caveated. What ruled them out:

- The sweep is `torch.randn`, which is not the input distribution H3 has. On
  iid gaussian input softmax is near uniform, so the output is a
  near-cancelling average and an element-wise relative error is dominated by
  cancellation. The instrument answers a different question than the one asked.
- The real-activation figure was **never re-derived here**, and the script
  producing it is not committed in the sage fork -- the numbers lived in prose
  and commit messages. That is an uncommitted ad-hoc run cited across a repo
  boundary, which is the weakest provenance any claim here had.
- Nothing in `bench/` uses captured activations, so a fresh run today would
  reproduce the synthetic instrument, not replace it.

What survives, because it never depended on a ratio:

- **The fp8 and fp16 sage kernels differ in *both* PV operands** -- P is
  unscaled e4m3 against fp16 -- and no sage kernel exists with mixed operands,
  so nothing isolates V from P. Any claim of the form "quantizing V is the
  lever" over-attributes. What differs between those kernels is an 8-bit PV
  matmul against a 16-bit one.
- **INT8-V specifically is unmeasured** on either side. Sage has no int8-V
  kernel at all.
- A cosine and an rtol from different harnesses cannot be compared; they fail
  in opposite directions.

So the honest statement about Sol's INT8 PV is that it is the same *class* as
sage's fp8 arm, that nobody has measured what that class costs on real H3
activations, and that nobody has measured int8-V. **Not** "Sol throws away the
accuracy we pay 1.58x for" -- that sentence was built on the withdrawn figures.

The `2026-08-15_dense_124f_1344x768` capture this pointed at is **no longer on
disk**. What is there is the 2026-08-17 reference-heavy pair at 362 frames
1024x768, captured Sol-bypassed on Sage fp16 -- real q/k/v, a different geometry,
and carrying references. No kernel has been graded against either. Until that runs, this repo has no accuracy figure to quote
and should not acquire one by inference.

### The artifact stills cannot show

At `tau` above roughly 1.5, a small persistent object can dissolve partway
through a clip and be replaced by something else. In frames examined at 24 fps
the transition took about four frames — solid, coming apart, gone — and it never
recovered. Not warping or blurring: the object loses its identity and the model
generates a locally plausible substitute.

**A grid of stills at sampled shot-times cannot catch this**, which is what the
judgements below used. Pick four moments in an eight-second clip and the odds of
landing on both sides of a four-frame transition, on the one small object that
failed, are poor. A gate for this tracks one small persistent object — a hair
ornament, jewellery, on-screen text — frame by frame.

**The fix is to force something dense.** `dense_blocks` exempts the most
approximation-sensitive transformer blocks; `sink_conditioning` does the same
for the packed conditioning rows. Both are cheaper than backing `tau` off far
enough to avoid the problem globally.

`SolAttnBlockProbe` (Triton only) is the instrument for choosing the block list.
Run it at the `tau` you actually intend to use — a profile taken at a gentler
setting is measured where the failure does not occur. `SOL_RECOMMENDED` ships
`dense_blocks=""`. A starting set exists as `SOL_ARTIFACT_INSURANCE`, which is
deliberately not what the graphs wire, pending our own probe run.

### The earlier judgements, at length 124 — below the floor

Treat Sol-Attn as a speed knob. No quality difference held up.

| seed | arm | blind | verdict |
|---|---|---|---|
| 801 | sol+morton+int8qk | no | Sol-Attn better |
| 701 | plain sol | yes | different, neither better |
| 702 | plain sol | yes | nearly identical |
| 1001 | sol+morton+int8qk | no | same |

One positive in four, and it was the first pair looked at. Limits, which are
severe: one observer, one prompt, four pairs; three judgements came late in a
long session, and fatigue pushes toward "these look the same", which is the
direction the nulls point; the prompt is slow-camera, diffuse fog, ambient audio,
where a block-sparse artifact is least likely to surface.

For scale on the noise floor: the same observer called one plain-sage render
"dramatically more interesting" than two others differing only by seed.

### Audio

**RETRACTED: "Sol-Attn renders are consistently louder."** It does not survive
362 frames, where the two mildest configurations measure *quieter* than sage.
What tracks loudness is how aggressive the sparsity is, not whether Sol-Attn is
on. The original was a config effect read as a Sol-Attn effect, from three pairs
at one setting, on an unrecorded build, with morton on — and upstream fixed a
Morton corruption at certain sizes in that window.

What replaces it: audio deviation tracks `tau` (about +1.6 dB mean at 2.0), a
real change nobody has been able to hear. H3's audio rows are ~250–400 in a ~38k
sequence — thin enough to be exactly what a block-sparse router drops first,
the same shape as the object-dissolve artifact. Forcing them dense is the fix,
which is why `sink_conditioning="exact_kv_and_rows"` is the default here and
upstream.

The original measurement, kept for the record:

| pair | seed | mean dB (sage → sol) | peak dB (sage → sol) |
|---|---|---|---|
| 00031/00032 | 1001 | -40.2 → -39.6 (+0.6) | -25.6 → -24.6 (+1.0) |
| 00033/00034 | 1002 | -39.6 → -38.9 (+0.7) | -24.8 → -23.5 (+1.3) |
| 00035/00036 | 1003 | -36.9 → -35.2 (+1.7) | -20.8 → -14.8 (+6.0) |

A mechanism was written to explain that loudness — sparse attention drops
low-weight blocks and renormalizes, so the result leans harder on the strongest
matches. The loudness is the part that did not replicate, so treat the mechanism
as an unsupported story rather than a finding.

Still never checked: accuracy against the sage output rather than loudness. The
files exist, so that is a listening test, not a render.

---

## Inside Sol: sparsity costs more than the kernel's INT8, except at the last block

**Read the scope before the numbers.** Both terms come out of
`bench/analyze_sol_error.py::decompose_single`, which builds all three
references from the SAME captured q, k, v:

    out_dense = dense_reference(q, k, v)           fp, full attention
    out_eager = eager_sol_reference(q, k, v, tau)  fp, Sol's sparsity
    out_cuda  = cuda_sol_kernel(q, k, v, tau)      Sol's CUDA kernel, INT8 inside

    sparsity_l2 = eager vs dense      the sparsity approximation
    quant_l2    = cuda  vs eager      the KERNEL's INT8 arithmetic

The weights are already applied by the time q, k, v exist, so **whatever error
the INT8 checkpoint or the encoder contributes is in all three and cancels out.**
`quant_l2` is Sol's own kernel arithmetic — which SOLATTN records as INT8
unconditionally, with no setting to change. **This file cannot speak to
checkpoint or encoder weight quantisation in either direction.**

An earlier version of this section said "a lane spent on encoder quantisation
fidelity was working the smaller term." That compared two different stages and
is withdrawn — it is `CLAUDE.md`'s carry-a-fact-across-stages case, and it would
have sent someone to stop encoder work on evidence that never measured it.

### The numbers, within that scope

Fourteen (block, step) rows, one capture, tau 1.0:

| block | sparsity_l2 | quant_l2 | ratio |
|---|---|---|---|
| 0, 8, 16, 24, 32, 40 | 0.089 - 0.224 | 0.024 - 0.049 | **2.90 - 4.79** |
| **49, step 3** | 0.1427 | 0.1354 | **1.05** |
| **49, step 11** | 0.1647 | 0.1353 | **1.22** |

Through the trunk, **Sol's sparsity approximation costs three to five times what
its kernel's INT8 arithmetic costs.** At block 49 they are equal.

### Block 49 is the last block, and it inverts

`transformer/config.json` declares 50 layers, so 49 is final — the block whose
error reaches the output with no remaining network to absorb it. Confirmed
scale-invariantly with cosine, so it is not a denominator effect:

    1 - quant_cos    blocks 0-40:   2.1e-4 to 8.3e-4
    1 - quant_cos    block 49:      7.5e-3, 7.7e-3      about 10x

*Note 2026-09-29:* "the block whose error reaches the output with no remaining network to absorb it" is reasoning; the 2026-08-29 propagation table above measured the output moving least for blocks 45, 48 and 49. These cosines are for unrotated INT8. Block 49's INT8 problem is specific to unrotated INT8 attention (sage's plain fp8++, stock Sol's per-row K scale). comfy-kitchen's `int8_attention` (the `--use-ck-attention` and Model Attention Backend path) already rotates q and k and was never affected, and the sage fork's rotated mode (`qk_rotate`, the sage node's `auto` since 0.129.0) was added to address it (`docs/attention/h3_block49_quant_error.md`).

**And sparsity simultaneously gets EASIER there** — `sparsity_cos` 0.9915 at
block 49 against 0.9784 at block 40. The two terms swap which one is hard.

### What this points at, and it is not tau

**`dense_blocks`, and the tooltip is half wrong.** It says "the first and last
blocks are the most approximation-sensitive". The data says **last yes, first
no**: blocks 0 and 8 carry the LOWEST error of anything measured (sparsity
0.089-0.127, quant 0.024-0.032). Any `dense_blocks` of the form `0-2` protects
the blocks that need it least.

**`h3_config.SOL_ARTIFACT_INSURANCE` is `dense_blocks="33-35,39-42"`**, which
covers the sparsity peak — block 40 at 0.2236 — and does not cover 49. Given 49
is where the kernel arithmetic breaks down, that config addresses one peak and
misses the other. **What adding 49 costs or fixes is unmeasured.**

### What it does not license

One capture, one tau, seven blocks at two steps each, an L2 against an oracle
rather than anything perceptual. Block 49 as a kernel hotspot is TWO rows: real,
and not a characterisation of it in general. And none of it says Sol is not
worth its speed — only that within Sol the sparsity term is the larger one
through the trunk.

## Which shipped values have evidence, audited 2026-08-28

Prompted by the owner asking whether the defaults are actually known to be good.
Answer: **one of them is, and it is not the one anybody worries about.**

### tau = 1.0 is measured, and better than the value it replaced

A matched pair exists and had not been read against itself:
`data/results/2026-08-19_sol_error_per_head.json` (tau 1.3) and
`..._per_head_tau1.0.json` (tau 1.0), **same capture, same fourteen
(block, step) pairs**, decomposed against an oracle by
`bench/analyze_sol_error.py`.

| | tau 1.3 | tau 1.0 (ships) |
|---|---|---|
| sparsity_l2, median | 0.168 | **0.143** |
| quant_l2, median | 0.035 | 0.037 |
| total_l2, median | 0.182 | **0.156** (0.86x) |
| sparsity_cos, min | 0.969 | **0.978** |

Two things here matter more than the verdict.

**Sparsity costs about FOUR TIMES what quantisation costs** — 0.143 against
0.037. Sol's sparsity, not INT8, is the dominant fidelity loss in the shipped
stack. A lane spent on encoder quantisation fidelity was working on the smaller
term.

**1.0 is the lowest tau ever measured.** Both tested points say lower tau costs
less error, so the shipped value sits at the EDGE of the tested range, in the
direction that was still improving. That is a different claim from "1.0 is
optimal", and nothing here supports the stronger one.

### What has no measurement at all

Searched `bench/results/` for each. Nothing found for `dense_blocks='0-1'`,
`centroid_tail=True`, `sink_conditioning='exact_kv_and_rows'`, or
`start_percent=0.2`. The 2026-08-22 selection verdict is **speed and density at
one to two runs per arm**, not quality. Morton's speed claim is retracted above,
and 362 frames is the `latent_t % 4 == 3` case `h3_input_impacts.md` says to
avoid, so it is doubly not a candidate.

**This is not an accusation that the values are wrong.** It is a statement about
what is known: they were inherited from a Triton era whose numbers are
unreproducible, and being the shipped value is not evidence.

### The trap in the control file

`2026-08-19_sol_error_control.json` carries `tau: 1.3` in its metadata and its
`rows` is **EMPTY**. Its `controls` hold the DENSE limit (`tau=-1e9`) and the
SPARSE limit (`tau=26`) — the bounds, not a tau arm
(`bench/analyze_sol_error.py:670`). Reading the field name without reading the
producer gives a tau comparison that does not exist, with a sparsity error near
zero that looks like a spectacular result and is just the dense limit.

### What would settle the open half

A tau sweep at 0.7 / 0.85 / 1.0 / 1.15 through `analyze_sol_error.py` on the
existing captures. It is **controlled by construction** — an oracle reference on
recorded activations, so it needs no render and does not meet the different-
sample rule at all. It does use CUDA. Approved by the owner 2026-08-28, to run
when the card is free; unrun at the time of writing.

## Configuration findings

Carried over from the Triton evaluation. Everything marked 124 frames is below
the token floor.

- **`tau`: stay at or below ~1.3.** Above roughly 1.5 the object-dissolve
  artifact appears. Costs 82.3 s against tau 2.0 at 362 frames (712.1 vs
  629.8), and worth it.
- **`int8_qk` and `int8_pv` both on** (Triton only). Worth 1.16x on top of plain
  sparsity at 362 frames. Upstream's tooltip says int8 helps at `tau<=1.5` and
  becomes a net loss at `tau>=2.0`.
- **Morton off**, and the speed argument for that is **RETRACTED 2026-08-16**.
  This bullet used to say the permutation was worth 1.16x alone and cost GPU
  utilisation. That was Triton, at 362 frames, stacked on int8. On the CUDA
  backend the permutation is **free**, measured by a dense control pair that
  varies nothing else: the two pairs disagree in sign (+0.8 s of 861 dense,
  -1.2 s of 454 sparse) and both sit at or under this bench's run-to-run
  spread, so the resolvable cost is zero. Do not quote either delta as a cost;
  that is a mistake `docs/archive/morton.md` made and corrected. The three curves are
  speed-indistinguishable. So there is no longer any speed argument for or
  against Morton, and the case rests entirely on quality, which is unmeasured.
  Upstream defaults it off too, and no H3 profile NVLabs ships reorders at all.
  `Canonical: docs/archive/morton.md`.
- **`sink_conditioning="exact_kv_and_rows"`, on** — but see the reference
  section above, which is where this gets expensive.
- **`dense_blocks`**, which we ship empty and which has two ways to choose a
  list, only one of them currently available. Choosing **our own** needs a
  `SolAttnBlockProbe` run at our own tau, and that instrument went with the
  Triton pack -- see "The Triton node" above; it is not an available action
  today. **Copying a validated list needs no instrument**: every H3 profile
  NVLabs publishes runs `0-1` dense. Costs: seven of fifty blocks was roughly
  54 s on a 362-frame Triton render, and by arithmetic off the 2026-08-16 dense
  pair (860.8 s against 454.0 s over 50 blocks, assuming uniform per-block cost)
  two blocks is about 16 s of 454, or 3.6%. **Corrected 2026-08-29:** this
  said `SOL_RECOMMENDED_CUDA` "still ships it empty" and pointed at
  [`docs/ops/roadmap.md`](../ops/roadmap.md) for a decision that had already been taken --
  the validated list was copied on 2026-08-26 and the config has carried `0-1`
  since. The PDD arms go further on the owner's reading rather than on a
  measurement (`SOL_PDD_CUDA` carried `0-2,32`, four of fifty, from 2026-08-29
until the owner demoted it to an explicit experiment on 2026-09-02; both
configs ship empty). What is still
  open is choosing OUR OWN list, which is what needs the retired probe.

### Record the commit with every measurement

A process finding, not a configuration one. Sol-Attn shipped five commits on
Aug 4 alone, at least two behaviour-changing at long-clip sizes. The timing arms
and audio numbers on this page were taken without recording which build produced
them, which puts an asterisk on all of them. Snapshot the node's commit
alongside torch and triton versions, or the numbers cannot be defended later.

For the CUDA path this is worse, not better: the branch rebases, and the build
declares a version identical to the stock wheel. `check_sol_kernel.py` prints
what is installed — put it in the run log.

---

## Ordering

```
Load Diffusion Model -> Model Attention Backend (kitchen) -> MiniMax H3 Sparse Attention -> BasicGuider
```

Sol must come second: it walks the model's existing object patches and composes
with the attention forwards it finds. Reversed, it overwrites sage's patch and
you silently get sage only. The default dense node since 2026-09-15 is core's
backend node, whose override Sol chains onto the same way; the sage arms wire
our sage node in its place.

*Since 2026-09-17 no generated graph wires `SageChainAssert`* (owner). It came
last because it could only grade patches already installed, and the node stays
registered so saved graphs still load. The diagram above showed our sage node
and the assert until that date.

They **alternate rather than stack.** Inside the sigma window Sol runs sparse
and sage is bypassed; outside it, sage runs dense.

**`ModelAttentionBackend` must not be downstream of either.** ComfyUI's
`set_model_optimized_attention` (`comfy/model_patcher.py`) assigns
`optimized_attention_override` unconditionally and its closure discards the
`func` argument — no chaining. Downstream of Sol it deletes Sol silently; the
graph still renders. Sage partly survives because it also object-patches the 50
attention forwards, a path that never reaches `optimized_attention`.
**Re-verified 2026-08-14 against ComfyUI `55b6a9b1`**, after the comfy-kitchen
attention merge, because that merge touched this exact function.

That merge (`bf4c9a08`, #15479) added a second and stricter bypass. When the
node selects "comfy kitchen attention", `set_model_optimized_attention` copies
the backend's `container_function` onto the override and `wrap_attn` dispatches
straight to it — `func` is not even in that signature. "pytorch attention"
leaves `container_function` None and takes the old path. H3 is on the container
path, not exempt from it: `comfy/ldm/minimax/model.py` wraps q/k/v in
`AttentionTensorContainer` before the call. Our overrides declare no
`container_function`, so `wrap_attn` takes the containers and hands us raw
tensors with `func` first — unchanged and still working, but it forfeits
comfy-kitchen's prequantize entry, which only runs when the containers arrive
intact.

**Against a forward-patching sage node the backend is nearly inert, and that is
its own trap.** KJNodes' node and ours both replace
`diffusion_model.blocks.{i}.attn.forward` and so delete the call site; the
comfy-kitchen override reaches none of the 50 DiT blocks, **in either order**,
because the two nodes use different seams and never contend. What it does reach
is the 2 token-refiner blocks, and nothing else. Selecting it on a sage graph
changes 2 of 52 attention modules, which from the outside is indistinguishable
from the backend being slow.

**Sol is what actually breaks, and the combination is worse than either alone.**
`_compose_module_patch` gates on `transformer_options["sol_compose"]`, which
survives the node's `model.clone()`. So inside the sigma window the composed
forward still fires and calls `stock()` — routing the call away from sage's
patch and into comfy-kitchen int8 rather than into Sol's sparse kernel. No Sol
sparsity, no sage patch, dense comfy-kitchen int8, and no error anywhere. Read
from source 2026-08-14, not rendered.

**KJNodes' `MiniMaxH3MemoryEfficientSageAttentionPatch` silently replaces our
sage node, and no check catches it.** Read from source 2026-08-14, not
rendered. It writes `diffusion_model.blocks.{i}.attn.forward` unconditionally
(`nodes/ltxv_nodes.py`); so does ours (`nodes.py`). Pure
last-node-wins, in both directions, with no marker convention. On sm89 its
forward hardcodes `per_channel_fp8(v)` into
`qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf` — fp8 PV, with no mode
input to change it. That is the opposite of the fp16-PV choice `SAGE_NODE`
exists to pin, arrived at without touching a widget.

`SageChainAssert` reports green through it. `require_forward_patch` only tests
that the key list is non-empty (`assert_chain.py`), and their node
never touches `optimized_attention_override`, so ours survives and
`exercise=True` probes *our* override while every real DiT call runs theirs.

**Turning Sol on does not protect you from it.** This page said the opposite
until 2026-08-14 — "with Sol on, sage gets nothing, so only sage-only graphs
bite" — and that was wrong for a reason worth keeping: it reasoned from
`min_tokens` alone and forgot the sigma window. H3's DiT does route every
`optimized_attention` call through one source line
(`comfy/ldm/minimax/model.py`, verified), but Sol only *takes* those calls
inside its window. `_compose_module_patch` declines
on sigma before delegating (`vendor/sol_attn_minimax.py`), and
`make_override` applies the same gate again. At the shipped `0.2 / 0.9`, 16
steps, `shift_video=12.0`, that is **11 sparse and 5 dense** — the same 11/16
this page's own sigma-window table gives, arrived at independently.

So a Sol graph runs sage on 5 of 16 steps, and with their node downstream
those 5 run fp8. They are steps 0-3 and 15: the warm-up that sets structure
and the final refinement. **Whether those steps are more precision-sensitive
than the middle is an inference, not a measurement** — nobody has measured
`start_percent` at any length, which is the same gap flagged at the top of
this page. The exposure is real either way; its cost is not known.

KJNodes' *other* attention node, `MiniMaxLowVRAMAttention`, yields politely —
`if attn_key in m.object_patches: continue` (`nodes/minimax_nodes.py`).
One of their two composes and one wins; only the polite one is written up in
`docs/ops/checks.md`.

No shipped graph wires it. This is a "do not reach for it for VRAM headroom"
note, and an argument for `SageChainAssert` learning to check that the patch
is *ours* — which is the only thing here that would catch it, since the fp8
swap is silent at every other layer.

Confirmed engaged rather than assumed, from the log:

```
[h3] ... sage routed a 2048-token probe on fp16_cuda
[h3-sol] chaining onto an existing attention override
[h3-sol] sparse (1, 37826, 56, 128) tau=1.3
```

The middle line is the ordering check. `smoke_h3.py --log` checks all three.

---

## Measurement traps hit while producing this

Each one produced a confident, wrong number first.

- **ComfyUI caches node outputs.** Re-submitting an identical graph executes
  nothing and returns in milliseconds. The first e2e bench reused one seed and
  reported a **405x speedup** for a render that never ran.
- **Run 1 of any Triton arm pays autotune.** Comparing a warm arm against a cold
  one made Morton look like it helped by 3 points. It does not.
- **Reasoning from wall-clock is not profiling.** Per-step arithmetic suggested
  routing overhead was eating the benefit. The profile put routing at 2.1% and
  the real answer at Amdahl. The arithmetic was fine and the conclusion wrong.
- **Comparing finished renders numerically measures chaos, not quality.** At 20
  steps of a flow-matching ODE any perturbation diverges the trajectory, so
  same-seed latents differ substantially while both look fine.
- **Synthetic inputs cannot answer questions about input distribution.** A
  `torch.randn` sweep reported `smooth_k` as having no effect, which it would
  have reported whether or not the effect were real.
- **Grading a kernel against the wrong tail mode invents a winner.** Costs about
  1.2e-3 of apparent accuracy — larger than the gap between the backends. See
  `docs/ops/checks.md`.
- **An arm below the token floor produces a null that reads as a finding.**

---

## Reproducing

```bash
# CUDA, above the token floor
python bench/bench_e2e_h3.py --arms sage,sage+sol --runs 2 --length 362

# the centroid_tail A/B — the one experiment with a deadline on it
python bench/bench_e2e_h3.py --sol-backend cuda --length 362 \
    --arms 'sage+sol,sage+sol[centroid_tail=0]' --runs 2

# start_percent, never measured
python bench/bench_e2e_h3.py --length 362 --runs 2 \
    --arms shipped,shipped+start0.0,shipped+start0.1,shipped+start0.3,shipped+start0.4

# reproduce a pre-2026-08-14 number
python bench/bench_e2e_h3.py --sol-backend triton --arms sage,sage+sol+int8 --length 362
```

`--sol-backend` defaults to `cuda`. Named arms are written in the Triton
vocabulary, so ones using `int8_qk`/`int8_pv` refuse under `cuda` rather than
silently dropping the knob and becoming a different arm.

A render at 362 frames is roughly 12 minutes, so a 5-point sweep at 2 runs is
about 2 hours.

---

## What Sana's newer H3 packages offer this card, 2026-09-10

What NVLabs ships is in [`docs/attention/sol_upstream.md`](sol_upstream.md), cited by
file and line; this section is the decision side, for one sm89 card with
24 GB. **Nothing below has been run here.** Each row says what would decide
it under this repo's rules: a numerical knob is graded on captured activations
first, and a perceptual claim needs a blind distribution under
[`docs/ops/eval_comparison.md`](../ops/eval_comparison.md) section 3.

### Upstream H3 policies beside ours

Every upstream cell is cited in `docs/attention/sol_upstream.md`; the sglang column is
read from its `sol_attn` backend on 2026-09-11 and walked in
`docs/research/sglang_h3_pipeline.md`. Our column is a pointer: the values
live in `workflows/h3_config.py::SOL_RECOMMENDED_CUDA`.
*2026-11-04: the sglang column holds at sglang origin/main `8884b4b421`;
`coderef/sglang/python/sglang/multimodal_gen/runtime/layers/attention/backends/sol_attn.py` has no commit since the 2026-09-11 read at `593c7a900d`. What
moved is the step it counts: since `32f34e898b` (#38671, 2026-10-10) a
50-step request is 50 DiT forwards (it was 49), so its first 10 dense steps
are exactly a fifth of the forwards.*

| knob | Sol-Engine per-hardware cells | Sol-H3, T2V / Ref2VA | Spark Ref2VA draft (opt-in) | sglang `sol_attn` (opt-in) | core `BlockSparseAttention` | ours |
|---|---|---|---|---|---|---|
| tau | 1.0 | 1.0 / 1.0 | none, 1.0, 1.25, 1.5 by step | 1.0 | its `define_schema` | `SOL_RECOMMENDED_CUDA` |
| threshold | `exact` on A100/H100, `diag` elsewhere | `diag` | `diag` | `diag` | kitchen's, which is `diag` | kitchen's, `diag` |
| dense at the start | first 10 of 50 steps | first forward / none | step 0 | first `dense_steps` (10), a step count | `start_percent` | `start_percent` |
| dense at the end | none | none | none | none | none at its default `end_percent` | none since 2026-09-11 (`end_percent` 1.0); the last step before that |
| dense layers | first two | two / none | layer 0 | `dense_layers`, 0 and 1 | `dense_blocks`, empty | `dense_blocks`, the tail `SOL_DENSE_TAIL` since 2026-09-25 (every upstream that keeps layers dense keeps the first ones; the tail is this checkpoint's lopsided K-norm blocks) |
| sink | prefix KV exact, prefix query rows dense | same / text and audio exact both ways, references sparse | text and audio exact both ways, references sparse, by permutation | none by default (`sink_tokens` 0, a manual count) | `exact_kv_and_rows` | `sink_conditioning` |
| token routing | absent | absent | absent | absent | on for every block | `token_routing`, off |
| token order | native | native | segment permutation | native | native | `morton`, off |
| cache | FirstBlockCache or TeaCache | none | none | none in the backend | none | none shipped |

**The end of the window is the one knob where sglang and core agree against
what we shipped**, so it was adopted on 2026-09-11 under the owner's rule that
this repo takes upstream's default when those two agree
(`docs/research/sglang_comparison.md`, the 2026-09-11 defaults section). The
start agrees only at 50 steps, because sglang counts steps and core uses a
fraction; every other row has the two disagreeing with each other.

Two corrections, carried over from `docs/attention/sol_upstream.md`, which held a
version of this table until 2026-09-10:

- **The per-hardware cells' sink is not "the same choice" as ours.** That page
  said it matched `exact_kv_and_rows`. Their prefix mode runs every prefix
  query row dense, text included, which is our `exact_kv_and_all_rows`; the
  shipped mode runs only the target-audio query rows dense.
- **"The first two blocks dense, on every profile" is no longer upstream's
  policy**, and that page called closing it "the clearest gap, and the
  cheapest to close". It holds for the per-hardware cells only; see the
  `dense_blocks` row of "What is open".

### What could be adopted, and what would decide it

| technique, and where upstream runs it | runs here | what it would change | decided by | cheapest first test |
|---|---|---|---|---|
| **Per-step tau.** Spark's opt-in Ref2VA draft, four updates. A tau ramp also runs on Spark's and `super_acceleration`'s LTX refiners, which are not H3 | yes; the kernel takes tau per call | `sol_attn_h3.py` has per-block `tau_profile` only; a per-step profile needs the step, which the override can take from the current sigma the way the start and end window already does | captured activations first, then a blind distribution. The only H3 instance is a four-update Ref2VA draft, so whether it transfers to a 16-step base schedule is itself the question | give `bench/measure_sol_exact_variants.py --capture` a tau list (it grades fixed arms today) and read, per captured step, whether the error against exact at a higher tau late is no worse than at the shipped tau early: the premise the ramp rests on |
| **Text and audio exact, references sparse, by permutation.** Spark's Ref2VA Sol draft | yes; an `index_select` on Q/K/V around the kernel call and its inverse on the output, no kernel change | a fourth `sink_conditioning` mode: permute so the text and audio rows are contiguous, pass that range as `sink_blocks` and `sink_q`, permute the output back. It changes block membership at the boundary, so routing moves too, and it has to compose with `morton`, which also permutes | captured activations on a reference capture against exact, beside `exact_kv_and_rows` and `exact_kv_and_all_rows`; then cost, from the route observer | call `ck.sol_attn` directly on permuted Q/K/V from a capture taken with `workflows/h3_probe_capture_ref3_api.json`, all three sink modes against fp32 dense |
| **Dense layers.** Two in the per-hardware cells and Sol-H3 T2V, none in Sol-H3 Ref2VA, layer 0 in Spark | yes; `dense_blocks` exists | a string in `SOL_RECOMMENDED_CUDA` | the open `dense_blocks` row below. Upstream disagrees with itself now, so copying one of them settles nothing | as that row says |
| **An all-routed arithmetic gate.** Sol-H3's `_run_bsa_gate`; the RTX 4090 cell's `tau=-1000` gate against SDPA | already here | nothing | nothing | `bench/check_solattn_correctness.py` calibrates the eager oracle against SDPA with every block exact; `bench/measure_sol_exact_variants.py`'s `exact_all_routed` arm and `bench/read_sol_probe.py:334` run the kernel with every block routed against fp32 dense on captured Q/K/V |
| **Sana's `cute_sm89` kernel.** Sana's shared `sol_attn` package; the RTX 4090 cell imports it | yes; `vendor/build_sana_sol_sm89.sh` builds and runs it here | a second kernel behind the same override. It is BF16 throughout with no INT8 route, so it is better placed as a second, closer-to-exact implementation than as a production path (reasoned, not measured); their API has no `sink_q` | kernel-level grade on captured Q/K/V, both kernels against fp32 dense at the shipped tau with the same KV sink | the open row "comfy-kitchen's 4090 kernel vs NVLabs' own" below, on one Base16 capture cell, KV sink only so both APIs can express it |
| **TeaCache.** The RTX 5090 and RTX 4090 cells | yes; the RTX 4090 cell runs it on this card class | a model-level step cache, orthogonal to Sol and not an attention knob; it changes the trajectory | a blind distribution against the true baseline (`CLAUDE.md`). At few steps a skipped step is a larger share of the schedule, and their thresholds are tuned at 50 (reasoned) | superseded by ComfyUI core `ForecastCache` (`workflows/h3_config.py::FORECAST_CACHE_NODE`, wired on the 22 un-gated Base workflows on `2026-12-27`; old `EasyCache` probe retired the same day) |

**What does not transfer, and why:**

- **MXFP8 compute.** It refuses any device whose major compute capability is
  not 10; sm89's is 8.
- **The multi-GPU exchange** (`relayout.py` and the int8 and FP8 transport).
  It exists only when heads move between GPUs; one card has no exchange.
- **`sol_bsa`, cuDNN block-sparse attention.** Upstream validates it on SM103
  only and declares SM90 and SM120 unvalidated. Nothing says whether the cuDNN
  block-sparse API runs on sm89, and nothing here has tried; not a candidate
  until that is known.
- **The two-stage H3-then-LTX pipelines** (Spark, `super_acceleration`). They
  keep both DiTs resident on a GB10's full memory or across two GB200s; on a
  24 GB card that is offload of two large DiTs, and the LTX refiner is outside
  this repo's H3 scope. The H3-to-LTX latent adapter is a separate question
  from Sol.
- **VSA** (Spark's T2VA and FL2VA drafts). It needs the FastH3 VSA weights; it
  is already probed here (`workflows/h3_probe_vsa_api.json`, exempt from Sol in
  `bench/check_attention_defaults.py::SOL_EXEMPT_STEMS`), and core's
  `BlockSparseAttention` runs it too. *2026-11-04: the VSA probe left in
  `d0b154c2` and the FastH3 graphs on 2026-11-04 (`roadmap.md`, "Closed lanes"),
  so nothing here runs VSA now.*

### Core's `BlockSparseAttention` against ours: the implementation is not a variable (2026-09-10)

*Measured on captured activations*
(`data/results/2026-09-10_sol_impl_capture_grade.json`, graded by
`bench/grade_sol_impl_on_capture.py` on the `pre=` capture recorded in
`data/results/2026-09-10_capture_inventory_sol_impl_courtroom.json`). At
matched knobs (`h3_config.SOL_CORE_DEFAULTS`), core's chunked producer --
q/k-norm and RoPE inside the kernel, K/V statistics carried from the previous
step -- and our node's call on ComfyUI's own normed, roped tensors land the
same distance from exact attention in every cell. Against each other they are
close but not within the floor: the record's `core_fresh.vs_ours` sits above
our all-routed floor (`control_ours_all_routed`) in most cells, and
`core_carried.vs_ours` sits above it in every carried cell. Carrying the
statistics moves core's output away from ours but not its distance from
exact. So at matched knobs the two nodes are equally far from exact and their
defaults (the knob column above) are the larger difference. Against core's
defaults, ours at the policy shipped on 2026-09-10 (the record's
`knobs.shipped`; qk_balance and the dense tail came later) is not uniformly
closer to exact: it loses on all four block-0 cells and on the per-row mean,
and wins the whole-tensor mean because of block 49. The rendered pairs from
that day were never scored. Ours as shipped today (qk_balance on, the kitchen
fallback, `SOL_DENSE_TAIL`) has not been compared with core
(`bench/results/2026-09-27_attention_parity.md`). One capture, one scene,
three blocks, four steps: a statement about these cells, not every layer.

---

## The defaults, re-read against the sage-side error records, 2026-09-14

Written from the sage fork's session, on the owner's request, after the fork
graded `smooth_k` across ten cells of the 2026-09-03 base16 t2v capture and
found the block-depth structure below. Sources are this page's error split
("Inside Sol: sparsity costs more than the kernel's INT8, except at the last
block"), the 2026-08-20 head-magnitude attribution in `docs/ops/roadmap.md`, the
node source (`sol_attn_h3.py`, `block_spec.py`, `workflows/h3_config.py`,
read 2026-09-14), and three records in the sage fork's `CHANGELOG.md`:
the decision-log entries "sm89 q/k quantization" and "`smooth_k` on H3:
graded across the trajectory", and the workload-intel entry "MiniMax H3,
block 49: per-channel K balancing". Their harnesses are
`tests/spikes/spike_h3_real_activations.py` and
`tests/spikes/spike_h3_k_channel_balance.py` in that tree.

**Scope, before any number.** The sage-side instrument measures sage's
dense INT8/FP8 kernel on captured q/k/v against fp32 attention. It never
runs Sol. So it can inform a Sol default only where Sol's error shares a
cause with sage's, and this page's own split says where that is: Sol's
total error is a sparsity term plus an INT8 term, the INT8 term is a
property of the inputs, and at block 49 the two terms are equal. Every
recommendation below is labelled by which term it rests on.

### What the sage records add

**Quantization error is a function of block depth and nothing else.** Ten
cells, blocks 0/24/32/40/49 at two or three steps each: at a given block the
steps agree to within a fraction of a percent, and mean rtol rises about
fivefold from block 0 to block 49. The same shape as this page's
`1 - quant_cos`, about 10x at block 49 against the trunk. Two instruments,
one on Sol's kernel and one on sage's, on different captures, agree that the
INT8 term is a depth profile with no step axis.

**Its cause at block 49 is four K channels, and they can be tamed without
touching the kernel.** The 2026-08-20 attribution named K channels 82, 34,
67, 19 as carrying ~93% of block 49's K energy, at the `k_norm.weight`
peaks. The sage-side spike reproduces that exactly (top-4 by energy across
heads: 34, 82, 67, 19, share 93.2%) and finds no such concentration at
blocks 0, 32 or 40 (top-4 share 5-11%). Sage quantizes K per 64-token block
with one INT8 scale across all 128 channels, so at block 49 four channels
set the scale and the other 124 lose resolution.

For the dot product, `q . k == (q * s) . (k / s)` for any per-(head,
channel) factor `s`, so the channels can be rebalanced before quantization
at no cost to the math. With `s = rms_k^a / rms_q^(1-a)` (SmoothQuant's
form, geometric mean one per head):

| cell | plain fp8++ rtol | balanced, a=0.5 | change |
|---|---|---|---|
| block 0, step 15 | 0.0085 | 0.0088 | +3.5% |
| block 32, step 15 | 0.0293 | 0.0295 | +0.8% |
| block 40, step 15 | 0.0426 | 0.0433 | +1.8% |
| block 49, step 15 | 0.0472 | **0.0381** | **-19.4%** |
| block 49, step 4 | 0.0474 | **0.0367** | **-22.6%** |

Alpha 0.5 is the optimum on the sweep at block 49 (0.35 and 0.65 give about
-12% to -18%; 0.15 hurts; fully equalizing K, a=1.0, is bad everywhere
because Q then carries the whole scale). At block 49 the balanced fp8++
call lands *below* the fp16 kernel's unbalanced error on the same cell,
which no accumulator or PV-width choice has achieved in any H3 measurement.
Where no channel is loud it costs a few percent. It is a per-block lever.

**It folds into the weights, and it does not move Sol's routing.** H3's
RoPE is split-half over channels 0-95, rotating (i, i+48) together, and the
four loud channels are two such pairs (34/82, 19/67). An `s` equal within
each pair commutes with RoPE, so it can be folded into `q_norm.weight` and
`k_norm.weight` for block 49 at load, zero runtime cost, and the pair-equal
form measured within a point of the free form (-19.4% against -20.4%). Sol's
threshold, `tau * sqrt(sum_d c_d^2 * kcvar_d * ...)`, is also invariant
under the paired rescale in exact arithmetic (`c_d` scales by `s_d`, `kcvar_d`
by `1/s_d^2`), so which blocks Sol routes does not change; only the INT8
rounding inside both kernels does.

### Recommendations, knob by knob

**`dense_blocks`: keep it empty, and close the "adopt `0-1`" question as
no.** Two instruments now say the first blocks are where the INT8 term is
smallest (sage: block 0 is the cleanest cell in the set) and this page says
they are where Sol's sparsity term is smallest too. Running them dense
protects the blocks that need it least, for the ~2% the 2026-08-18
transplant measured. Rests on both terms.

Deep-block dense (`SOL_ARTIFACT_INSURANCE`'s `33-35,39-42`, or `-1`) is a
different question, and the sage records say something specific about it:
`dense_blocks` routes to the chained sage fallback (node source, and the
tooltip), which is INT8 too, so at block 49 it removes Sol's sparsity term
and leaves the INT8 term -- the term that is half the error there --
exactly where it was. The K-channel fold is the move at block 49, and it
costs nothing at render time; `-1` in `dense_blocks` costs a dense block
and fixes half. Rests on the split.

*Note 2026-09-29:* written when `dense_blocks` fell back to sage. The default dense kernel under Sol has been comfy-kitchen's rotated `int8_attention` since 2026-09-15, which `bench/results/2026-09-27_sol_redesign_test2.md` measures as more accurate than Sol on the 45, 48 and 49 tail cells, and Sol's quantizer default is `rotated` since 0.166.0. Read this paragraph as describing the sage fallback. *(Note 2026-10-02: Full 50-block telemetry on Ref2VA proved that under `quantizer="rotated"`, block 48 error is only 7.14%, whereas middle blocks 38–43 peak at 25.67% relative $L_2$ error. `dense_blocks="45,48,49"` is under trial for replacement by Option A `"39,41,42,49"` or Option B `"39,40,41,42,49"`; block 49 stays dense because it feeds `final_layer.video_out`).*

**New candidate, the only one here that costs no render time: fold the
block-49 K balancing into the norm weights.** As an EXPERIMENT under this
page's decision standard, not a default. Steps, cheapest first, none of
them a render:

1. ~~Rank all 50 blocks for loud channels from `k_norm.weight` alone.~~
   **Done 2026-09-14**, `bench/check_channel_balance.py` prints it: top-4
   K-norm energy share 70% at block 49, 31% at 45, 25% at 48, 4-6% at every
   other block. 49 is not alone; 45 and 48 were never captured.
2. ~~Fold a pair-equal a=0.5 `s` into the q/k norm weights at load, gated
   per block.~~ **Built 2026-09-14**: `MiniMaxH3ChannelBalance`
   (`channel_balance.py`), combo `balance` off by default, factor from the
   checkpoint's own norm weights so no capture is needed. The per-channel
   (head-shared) factor gets about half the per-head gain measured in the
   sage fork and is exactly neutral on a flat block;
   `docs/attention/h3_block49_quant_error.md` has the table.
   Routing invariance is asserted by `bench/grade_channel_balance.py`
   (eager Sol plain against balanced) before it reports anything.
3. ~~Grade with `bench/grade_channel_balance.py`.~~ **Done 2026-09-14**,
   `bench/results/2026-09-14_channel_balance_{b49_s15,b0_s15}.json`: Sol's
   INT8 term at block 49 falls from 0.0265 to 0.0231 (-12.9%) with the
   weights-derived factor, sage's on the same heads from 0.0487 to 0.0453;
   block 0 is neutral on both; routing is unchanged (the eager reference
   moves by exactly the bf16 re-rounding of the inputs and no more). The
   kernel source agrees (`sol_layout.cuh`, `quant_k_rows`: per key row,
   mean-centred, one scale across the row's channels), see the research
   page. The fold helps every step, dense window and routed alike.
4. Only then the blind multi-scene comparison this page requires of any
   shipped default. No workflow wires the node until then.

What this cannot claim: that a fifth less INT8 error at the last block is
visible. Nothing in the sage records is perceptual.

**`tau` (1.0): no information from the sage side.** Quantization error has
no step axis and does not depend on tau. The tau sweep this page names as
the open half is still the instrument; the sage records neither hurry nor
delay it. Rests on the sparsity term only.

**`start_percent` (0.2) and `end_percent` (1.0): no information.** Both
gates compare sigmas, not steps (`sol_attn_h3.py`, the override gate and
the compose gate), and nothing quantization-shaped varies with sigma, so
the dense window's cost and benefit are entirely the sparsity term's.
`start_percent` remains never measured. Rests on the sparsity term only.

**`min_tokens` (12288): no information**, with one framing note the node
tooltip already carries: below it the call falls to sage, so the gate
chooses Sol against an INT8 kernel, not against dense torch; the sage
records grade that fallback and nothing else.

**`sink_conditioning`, `pooled_tail`, `morton`, `morton_curve`: outside the
sage instrument.** The one cross-link is Morton's: `kcvar` is the per-dim
variance across block centroids, and at block 49 four dims dominate it,
so the routing threshold there is set by the same channels that set the
INT8 scale. That is why block 49 has been the counterexample in every
Morton table on this page (`docs/archive/morton.md`, the 0.136 sigma spread
against 0.022 at block 24): the block's K statistics are degenerate in a
way the other captured blocks' are not. Hypothesis about a mechanism,
consistent with three records; not measured.

**`token_aug_blocks`: same block, same suspicion.** Token routing helped
four captured blocks and hurt block 49, with head 11 losing at every step
(`docs/archive/2026-09-04_sol_token_aug_grade.md`). The loud channels are
a candidate mechanism for a per-head INT8 boundary effect at that block,
which the fold would change. Worth re-grading `token_aug` at block 49
after step 3 above, since the record explicitly leaves head 11's mechanism
open. Hypothesis, not measured.

**`smooth_k` on the sage fallback: leave it off.** Graded on the same ten
cells: slightly harmful at block 0, a few percent helpful at 32-49, a full
bf16 K copy at the frame ceiling, and it inverts this pack's clone-v
choice. The K-channel fold does what `smooth_k` was reaching for at block
49, four times over and for free. Record in the sage fork's decision log.

**Per-thread q/k on sm89: leave it.** Per-warp CUDA quantization measured
slower for the whole call at every length and worse on all ten cells. The
fork's dispatcher comment now says so with the date.

### What would settle it

The four-step experiment above, in that order. Step 1 needs no card and
decides whether this is a one-block fix or a deep-block fix; step 3 is the
only step that can say whether Sol's kernel benefits at all. The capture
set this rests on is kept to 2026-10-31 (moved from 2026-09-20 on 2026-09-18).

## What is open

| question | why it matters | blocker |
|---|---|---|
| ~~`centroid_tail` on/off, e2e~~ | separates the toggle from the kernel | **CLOSED UNANSWERED 2026-08-29 — the deadline arrived.** comfy-kitchen#117 made the centroid form unconditional, so the arm is not a configuration this kernel can run. `docs/archive/bench_plan.md` Q2 has the long form |
| `sink_conditioning` at reference load | **De-prioritised 2026-08-16.** The "23-point swing, biggest lever there is" was v1 arithmetic; recomputed against the v2 node it is ~0.5 points, below the bench's noise floor. Measuring it would now cost a reference-wired bench to resolve a rounding error | still needs reference wiring, but there is no longer a reason to build it for this |
| `start_percent` 0.0–0.4 | zero measurements, ever | none, arms exist |
| `min_tokens` 4096 vs 12288 | our pin is a third of the node's crossover | none |
| re-baseline the frontier above 60k tokens | most numbers here are the wrong regime | GPU hours |
| CUDA e2e vs Triton e2e, ours | we have upstream's 1.4x, not our own | **the Triton pack is deleted**; recover from `kijai/ComfyUI-SolAttn_triton@842c4ea` first |
| **comfy-kitchen's 4090 kernel vs NVLabs' own** | since PR #464 (2026-08-15) there are two independent sm89 implementations; which is faster or more accurate here is unknown, and it is the only external cross-check available on this card. Sana's RTX 4090 cell (added 2026-08-17) is the first published H3 run on theirs, with a real-QKV gate against SDPA and no comparison against kitchen's | one Python dep (`cutlass.cute`) and a seam -- their API has no `sink_q`, so `exact_kv_and_rows`'s query half needs doing at the integration layer. See [`docs/attention/sol_upstream.md`](sol_upstream.md) |
| **Which `dense_blocks`, if any?** | Empty is the honest default as of 2026-09-02. The historical `0-2,32` probe sampled only 11/50 blocks and did not cover the PDD head, actual active sigmas, interactions, or perceptual output. Upstream no longer agrees with itself either (2026-09-10): Sol-Engine's per-hardware cells keep the first two, Sol-H3 keeps two for T2V and none for Ref2VA, Spark's Ref2VA draft keeps layer 0, and sglang's SubBlock measured its layer cutoff inside run-to-run noise ([`docs/attention/sol_upstream.md`](sol_upstream.md)) | all-50-block scans at actual PDD/base schedule states, then a set-level multi-scene A/B; the route observer supplies costs, not sensitivity |
| **Fold block-49 K-channel balancing into the norm weights** | the one lever on this page that costs no render time; cuts sage's INT8 error at block 49 by a fifth on captures, and block 49 is where Sol's INT8 term equals its sparsity term (section "The defaults, re-read against the sage-side error records, 2026-09-14") | whether Sol's kernel shares the channel scale the way sage does: `analyze_sol_error.py` on the balanced q/k, step 3 there *Note 2026-09-29: written for the balance fold on unrotated sage; the sage node's `auto` has been the rotated mode since 0.129.0 and Sol's quantizer default `rotated` since 0.166.0, and this row has not been re-evaluated against them.* |
| **Per-step tau** | the only upstream H3 policy that varies sparsity with the step is Sana Spark's opt-in Ref2VA draft, and it goes sparser as denoising proceeds; our node varies tau per block (`tau_profile`) and never per step | a step-indexed tau in `sol_attn_h3.py`, graded first on captures as "What Sana's newer H3 packages offer this card" above says |
| **Text and audio exact, references sparse** | the sink split the `sink_conditioning` row says our kernel cannot express, because reference rows sit between text and audio; Sana's Spark expresses it with the same kind of contiguous-sink kernel by permuting Q/K/V | a permuting sink mode in `sol_attn_h3.py`, graded on a reference capture first, as the section above says |
| quality at the shipped tau, watched to the end | the artifact is temporal and length-dependent. *Corrected 2026-09-10:* this row named tau 1.3, which stopped being the shipped value on 2026-08-20 | a human watching |
