"""Single source of truth for the H3 node chain and its settings.

Both `workflows/build_workflows.py` (which emits the graphs you open in
ComfyUI) and `bench/bench_e2e_h3.py` (which produces the numbers) import
from here. Before this file existed they each carried their own copy of the
SolAttn settings, and those copies drifted the moment one was updated -- so
a bench arm named "sol" and the workflow you would actually render were
different configurations, and the measurement described something nobody
ran. That is the same failure as quoting a speedup for a config that was
never rendered; keep it structural rather than remembered.

Nothing here is allowed to have a second copy anywhere in the repo.
"""

# The only import in this file, and it stays that way: `h3_config` must be
# importable with nothing else on `sys.path` -- `bench/check_graph_discovery.py`
# imports it with only `workflows/` there, so a check whose own imports are
# broken is still audited.
from dataclasses import dataclass as _dataclass
from pathlib import Path


def _h3_rules():
    """`h3_rules.py`, loaded by its path once: the node pack's rules, which this file reads and never retypes. This file
    cannot import the node package (`bench/check_graph_discovery.py` imports it with nothing else on `sys.path`)."""
    import importlib.util
    import sys as _sys
    got = _sys.modules.get("_h3_rules_const")
    if got is None:
        spec = importlib.util.spec_from_file_location("_h3_rules_const", Path(__file__).resolve().parent.parent / "h3_rules.py")
        got = importlib.util.module_from_spec(spec)
        _sys.modules["_h3_rules_const"] = got
        spec.loader.exec_module(got)
    return got


#: The ComfyUI-native INT8 ConvRot encoder (Comfy-Org's file), shipped on every
#: graph since 2026-08-27 (late) by owner decision. On the 13-row holdout it
#: sits an order of magnitude closer to the BF16 release at layer 50 than
#: either W4A16 AWQ artifact it replaced
#: (`data/results/2026-08-18_to_2026-10-03/2026-08-25_four_encoders_holdout_layer50.json`).
#:
#: **Against the bf16 pruned file on shipped graphs** (the release truncated
#: to the 50 layers H3 reads by `bench/convert_h3_bf16_encoder.py`): text
#: tokens stay close, while image tokens carry a heavy tail that the int8
#: DECODER adds -- the vision tower and embedding table are bf16 in both
#: files -- for seconds of encode time per prompt
#: (`data/results/2026-08-18_to_2026-10-03/2026-09-27_encoder_int8_vs_bf16_conditioning.json`).
#: Whether the DiT responds to that tail is
#: `bench/measure_encoder_quant_dit.py`'s question.
#:
#: **That comparison is about two badly executed artifacts, not about the
#: method** (owner, 2026-09-20): we controlled the calibration, the group size
#: and everything else, did it poorly, and then priorities shifted. It is not
#: evidence that quantising our own encoder is unpromising, and nothing in
#: `bench/results/` establishes that. All four holdout arms also hold the
#: vision tower at BF16, so the record is silent on tower precision. The owner
#: primarily runs the bf16 pruned encoder, so this default is not their
#: working configuration. `docs/decisions.md`, 2026-09-20 and 2026-09-27.
#:
#: It loads through `MiniMaxH3EncoderLoader`, which is core's own `CLIPLoader`
#: plus checks and a stamped preprocessing contract (`h3_encoder_loader.py`'s
#: docstring lists them). Preprocessing is core's: the
#: still-image bounds are `process_qwen2vl_images`' own defaults, read out of
#: core by `h3_encoder_loader.native_encoder_contract`, never typed here.
#:
#: The W4A16 AWQ artifacts (`..._w4a16_awq.safetensors`, `..._v2-comfy`) and
#: the adapter that loaded them (`h3_awq_encoder.py`, `MiniMaxH3AWQEncoderLoader`)
#: were deleted on 2026-09-13 with the lane they served
#: (`docs/ops/roadmap.md` "Closed lanes", `docs/decisions.md`). Their records
#: under `bench/results/` and `docs/research/` stand as history.
ENCODER_INT8 = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
#: The release's encoder in bf16, cut after the layer H3 reads
#: (`bench/convert_h3_bf16_encoder.py`): nothing quantized. Core's `CLIPLoader`
#: opens it as it opens the int8 file. The MiniMax-H3-Image graphs load it
#: (`H3_IMAGE_ENCODER`), and since 2026-11-14 every graph (`MODELS["clip"]`, owner); it is larger than
#: the card, so core places part of it off the card.
ENCODER_BF16 = "qwen3vl_32b_minimax_h3_bf16_pruned.safetensors"

MODELS = dict(
    unet_fl2va="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    unet_ref2va="minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    # The fl2va PDD8 backbone bake (`unet_fl2va_pdd8_baked`, built 2026-09-05 by
    # `bench/bake_pdd_checkpoint.py`) left this table on 2026-11-04 with the
    # last graph that loaded it, when PDD was retired from primary use. The
    # file stays on disk; `docs/archive/pdd_artifacts.md` is the inventory.
    # One fl2va/ref2va hybrid, int8_convrot, fl2va everywhere except the adaln
    # projections: `adaln_all` is built here by `bench/build_hybrid.py` (all
    # 50 blocks plus final_layer). It exists to ask whether an fl2v distill
    # LoRA transfers to reference work better on fl2va's linears than on
    # ref2va's; `docs/ops/roadmap.md`, the regime section. The filename ends
    # `-int8`, not `_int8_convrot`; `substrate.py` tags it. A second hybrid,
    # `unet_hybrid_b30` (the HF release, blocks 30-49), was retired on
    # 2026-10-05: its download was gone from the box and the owner called it
    # long deprecated (`docs/decisions.md`). `build_hybrid.py` once
    # reproduced it byte for byte as its control.
    # `unet_fasth3_v2`, FastVideo's FastH3 8-step V2 checkpoint, was retired
    # with the FlashGen and FastH3 lane on 2026-11-04 (`docs/ops/roadmap.md`,
    # "Closed lanes"); the file stays on disk and its key is in git.
    # `unet_hybrid_adaln_all` (`minimax_h3_hybrid_fl2va_ref2va_adaln_all-int8.safetensors`),
    # built by `bench/build_hybrid.py`, was removed on 2026-11-07 (owner: no
    # shipped graph loads it and the file is no longer in the model store).
    # `unet_vsa`, kijai's experimental FastVideo VSA checkpoint, left with
    # `MiniMaxH3VSAAttention` and its two probe graphs in 0.173.0 (owner,
    # 2026-09-29); `docs/research/vsa/fastvideo_vsa_checkpoint.md` keeps what it was.
    # The text encoder every graph loads. **bf16 for everything, owner decision 2026-11-14** (it had been
    # the int8 file here since 2026-09-26, and bf16 on the MiniMax-H3-Image graphs since 2026-11-13). Larger
    # than the card, so core places part of it off the card. `ENCODER_INT8` stays for an explicit int8 arm.
    clip=ENCODER_BF16,
    # **The INT8 ConvRot build, by owner decision 2026-09-26** ("yes
    # switch"), after the owner could not tell it from fp16 on a 345-frame
    # clip pair. Measured: its decoder is the only quantized half, and its
    # encoder encodes bit-identically to the fp16 file's
    # (`data/results/2026-08-18_to_2026-10-03/2026-09-26_vae_encoder_int8_file.json`), so the switch
    # moves the decode only. That decode is faster, holds less VRAM, and adds
    # no flicker (`bench/results/2026-09-26_vae_decoders_345f.md`).
    #
    # History: it shipped from 2026-08-10, was removed by owner decision on
    # 2026-08-21 in favour of VIDEO_VAE_FP16 (below), and came back on
    # 2026-09-26 when ComfyUI's own templates had moved to it
    # (`docs/attention/sol_upstream.md`). MiniMaxH3VAEPrecision refuses to cast its
    # quantized decoder.
    video_vae="minimax_h3_video_vae_int8_convrot.safetensors",
    audio_vae="minimax_h3_audio_vae_fp32.safetensors",
)

#: The fp16 video VAE: the shipped build until 2026-09-26, and the reference
#: the INT8 build is measured against (`bench/compare_vae_decoders.py`). It is
#: the most faithful build in ComfyUI's format. **Measured 2026-08-21** against
#: the official release's fp32 weights (`MiniMaxAI/MiniMax-H3`,
#: `video_vae/source/model.safetensors`): all 559 shared tensors match in name
#: and shape, median relative delta 2.07e-4 and max 2.48e-4, which is fp16's
#: own rounding floor and no more -- so this file is that fp32 cast down, with
#: `latents_mean` and `latents_std` folded in as tensors. Only the fp32
#: original is more faithful, at twice the size; a bf16 conversion would be
#: less, since fp16 carries three more mantissa bits.
VIDEO_VAE_FP16 = "minimax_h3_video_vae_fp16.safetensors"


#: Encoder files core's own `CLIPLoader` (type `minimax`) loads, and therefore
#: the only files `MiniMaxH3EncoderLoader` (core's load plus guards) can open.
#: The generator refuses any other encoder name, so a graph never names a
#: file its loader cannot open.
CORE_LOADED_ENCODERS = frozenset({
    ENCODER_INT8,
    ENCODER_BF16,
    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
})

# `euler` / `simple`. **Owner decision 2026-10-05: no `er_sde` anywhere; every
# graph that carried it runs Euler.** A default rather than a finding, like the
# one it replaces: `er_sde` was the owner's pick on 2026-08-15 over core's
# base-template `res_multistep` because it "looked more interesting on the
# clips actually rendered". What moved it is that every reference
# implementation steps the base with Euler at eta 0 (sglang, vllm-omni and
# diffusers' `MiniMaxH3Scheduler`; vllm-omni's 2026-10-04 `res_multistep` is
# opt-in and leaves Euler the default), and that a stochastic sampler was the
# standing obstacle to every numeric A/B here. Core's base template still
# ships `res_multistep`, so this is upstreams that disagree: an ordinary
# judgement call, not the adopt-upstream rule.
#
#   euler      One model eval per step, the same cost as `er_sde` and
#              `res_multistep`. Read in `comfy/k_diffusion/sampling.py`.
#              Deterministic: no noise after the initial draw, so the base and
#              the distills now share starting noise at one seed, and the
#              step cache's deterministic-sampler caveat (FORECAST_CACHE_NODE below) no
#              longer applies to the shipped default. First order, where
#              `er_sde` was a third-order multistep: at `steps` below the
#              discretization error is larger per step, and **no render here
#              has judged 16 Euler steps on the base** (the references run
#              their Euler at their own, larger, default step count). Reasoned,
#              not measured; the step count is the knob to revisit if base
#              clips soften.
#
#   simple     Kept, and not by inertia. Sol-Attn's window is a percent band
#              that `percent_to_sigma` resolves off the sigma curve with no
#              knowledge of the scheduler, so the scheduler decides how many
#              steps land inside it. At 16 steps and shift_video 12.0: `simple`
#              gives Sol 11 sparse / 5 dense, `beta` gives 9 / 7. `beta` was
#              tried on 2026-08-15 and reverted for that reason -- two fewer
#              sparse steps, no benefit measured against it. `simple` is also
#              the only scheduler reproducing a distilled LoRA's own sigma
#              grid, which matters at 4 steps where the deviation is most of
#              the schedule. **That sentence was prose and enforced by nothing
#              until 2026-08-23; `bench/check_distill_grid.py` is now its
#              control**, against the grid the vendor publishes in
#              `coderef/Minimax-H3-Turbo/README.md` rather than against a
#              number computed here. Measured there: `simple` is EXACT at 4 and
#              8 steps (it reads the discrete 1,000-entry table, and both
#              divide 1,000), where `beta` is off by 0.10, `normal` by 0.67 and
#              `sgm_uniform` by 0.007. At 16 steps -- this line's own value --
#              `simple` quantizes by ~0.002, which is why the check grades only
#              the graphs that load a distilled LoRA: the base checkpoint was
#              never fitted to a step grid, so the vendor rule does not bind it.
#
#   steps 16   Measured 2026-08-06 at 362 frames: 20 steps 765.4 s, 16 steps
#              669.2 s (-12.6%), 12 steps 508.5 s. 12 was rejected because it
#              stops following the prompt -- the test prompt's third scripted
#              shot at 00:10 never happens. Not smeared, no late-clip artifact,
#              invisible in stills and to a convergence check. Any future step
#              reduction needs prompt adherence as a gate. That judgement was
#              made on `res_multistep` and has not been re-run on `euler`.
#
# Every timing recorded in this repo before 2026-08-15 was taken on
# `res_multistep`, and every base render from then to 2026-10-05 on `er_sde`.
# The three are step-cost-neutral so timings should carry, but they were not
# re-taken; a base clip rendered before the change is not seed-comparable to
# one rendered after it.
SAMPLING = dict(sampler="euler", scheduler="simple", steps=16, denoise=1.0)

# SolAttn knobs, pinned so neither a graph nor a bench arm inherits whatever
# the node currently defaults to. Pinning is load-bearing and has already
# nearly failed once: SolAttn changed `int8_qk`, `int8_pv` and `morton_curve`
# defaults underneath us, so an arm named "sol" would have meant different
# things before and after that release with no visible change on our side.
#
# Revised 2026-08-06 on a 4090 / 24 GB, where render time is the objective
# and VRAM headroom only counts insofar as it converts to render time. It
# mostly does not here: weight streaming is 0.6% of a 362-frame step and the
# trace shows it already hidden behind compute, and phase swapping is 2.0%,
# most of it unavoidable because the text encoder and DiT are 45.9 GB
# together and can never co-reside. So the ceiling on headroom-to-speed is
# ~2.6%, and knobs that trade launches for headroom are not worth it.
#
#   tau 1.3           Below the onset of the moving-content artifact -- see
#                     the two-phenomena note below. Costs 82.3 s of sampler
#                     against tau 2.0, measured same-seed at 362 frames
#                     (712.1 s against 629.8 s), and worth it.
#
#                     **Reframed 2026-08-14 by the algorithm's author, and
#                     this is a correction to what the line above implies.**
#                     Kijai: "tau 1.0 is where it's the default max quality,
#                     any higher further degrades it, but also speeds it up."
#                     So quality is maximal at 1.0 and falls monotonically
#                     from there -- our 1.3 is NOT the quality choice this
#                     note has been presenting it as. It is a speed-for-
#                     quality trade, taken without knowing there was a trade.
#
#                     Both statements are true and they are different
#                     thresholds. Ours is where the object-dissolve artifact
#                     APPEARS (~1.5); his is where quality PEAKS (1.0).
#                     Between them quality degrades gradually with no
#                     dramatic tell, which is exactly the region we sit in
#                     and exactly the region a stills-based judgement cannot
#                     see. Everything we measured about 1.3 was measured
#                     against 2.0, so it says 1.3 beats a worse setting; no
#                     arm here has ever compared 1.3 against 1.0.
#
#                     UNCHANGED pending measurement, deliberately. Moving it
#                     costs sampler time on every render and the quality
#                     claim is upstream's, not ours -- so it is a bench arm
#                     (`sage+sol[tau=1.0]`, the syntax already exists), not
#                     an edit. Do not "fix" this to 1.0 on the strength of
#                     this paragraph.
#
#                     **Moved to 1.0 on 2026-08-20 by owner decision**, in
#                     SOL_RECOMMENDED_CUDA below (this Triton-era dict keeps
#                     1.3 as the record of what was measured). The decision is
#                     the owner's, not a measurement: with the 4-step
#                     distilled LoRAs as the working regime, 1.3 has to earn
#                     its way back by showing no difference from 1.0 across
#                     many seeds judged blind while buying meaningful speed.
#                     The speed half is a `--set SolAttnMiniMax.tau=1.3` bench
#                     patch; the quality half is an 8-seed blind session, not
#                     yet run. Reversal condition, stated: that session finds
#                     the two indistinguishable AND the patch arm's sampler
#                     time is materially lower.
#   dense_blocks ""   Was 33-35,39-42, the two highest-error regions on the
#                     author's per-block sensitivity profile. Dropped: it
#                     does not fix the artifact tau does, and costs 39.2 s.
#   exact_kv_and_rows Runs the packed conditioning query rows dense, which
#                     is what keeps the generated audio intact. Those rows
#                     are ~250-400 in a ~38k sequence, thin enough to be
#                     exactly what a block-sparse router drops first -- the
#                     same shape as the object-dissolve artifact above.
#   morton off        **The 1.16x speed cost below is retracted for the CUDA
#                     backend, measured 2026-08-16.** Isolated properly -- all
#                     50 blocks dense, morton on against morton off, so the
#                     permutation is the only difference -- it came out +0.8 s
#                     of 861. The sparse pair moved 1.2 s of 454 the OTHER way,
#                     i.e. morton-on faster, which it cannot be. Opposite signs,
#                     both at or under this bench's run-to-run spread on one run
#                     per arm. **The permutation is free at 1344x768 / 294
#                     frames on the CUDA kernel**, and neither delta should be
#                     quoted as a cost. The old figure was Triton, 362 frames,
#                     and stacked on int8; it is not wrong for what it measured,
#                     it just does not describe this backend.
#
#                     morton stays OFF anyway, now on a different basis: the
#                     reason is no longer cost, it is that nothing has shown it
#                     changes the output. See docs/morton.md.
#
#                     Do NOT quote peak VRAM from that run. The four arms
#                     spanned 17,326-23,208 MiB with morton saving 3.7 GB in
#                     the sparse arm and costing 2.1 GB in the dense one --
#                     opposite signs, so not a morton effect, and consistent
#                     with the warning above that process peak here tracks the
#                     allocator rather than the arm.
#
#                     **That is a SPEED result and it is the only axis anyone
#                     has measured.** Kijai, 2026-08-14: "morton may or may
#                     not increase quality, that's something to test." So
#                     `morton=False` is settled on speed and silent on
#                     quality -- reordering video tokens so each 64-token
#                     block is a compact 3D neighbourhood is exactly the kind
#                     of change that would alter WHICH blocks the router
#                     keeps, and nobody here has looked. The old form of this
#                     sentence said a quality gain would mean "the 1.16x it
#                     costs buys something" -- caveat decay inside this very
#                     comment, three paragraphs under the retraction. There is
#                     no cost to buy anything with: the permutation is free, so
#                     any quality gain at all would make morton worth turning
#                     on. See docs/archive/morton.md and docs/open_experiments.md.
#   int8_qk/pv on     Worth 1.16x on top of plain sparsity at 362 frames.
#
# Head chunking is deliberately not in this chain, and as of 2026-08-10 that
# is measured rather than inferred. The 1-vs-4 A/B this note used to ask for
# has been run -- 260 frames, 1344x768, 16 steps, 2 runs per arm, paired
# seeds, peak VRAM polled from /system_stats through each render:
#
#   arm                sampler   peak VRAM   vs base   sampler
#   head1/ffn1          395.6s   16702 MiB        +0    1.000x
#   head4/ffn1          396.5s   13475 MiB     -3227    0.998x
#   head1/ffn2          397.1s   17376 MiB      +674    0.996x
#   head4/ffn2          398.2s   18607 MiB     +1904    0.994x
#
# The launches are not free, and the headroom does not convert. Head chunking
# frees 3227 MiB -- three times the ~1070 MiB previously estimated -- and
# costs 0.2%. Both halves of the question are answered separately, which is
# why peak VRAM is measured alongside time: a single column cannot tell "freed
# nothing" from "freed something that did not convert", and those call for
# opposite next steps. Take head chunking only to fit a render that otherwise
# will not fit.
#
# Two cautions on reading the table.
#
# The timing gaps are all under 1%, but the ordering reproduced exactly in
# both runs -- more chunking is monotonically slower, which is what launch
# overhead should look like. Trust the ordering, not the magnitudes.
#
# The VRAM needs a noise floor. Baseline peaked at 17094 and 16310 across its
# two runs, a 784 MiB spread, while every chunked arm was stable to within
# 6 MiB. So head4's -3227 is solid; ffn2's +674 is INSIDE that spread and is
# not evidence of anything; head4/ffn2's +1904 is outside it. That last one is
# the surprise -- the two knobs are antagonistic, not additive, and adding FFN
# chunking on top of head chunking costs ~5 GB relative to head chunking
# alone. No mechanism established. Probably allocator or fragmentation
# behaviour under dynamic VRAM loading, but that is a guess and n=2.
#
# FFN chunking (MiniMaxChunkFeedForward) is likewise not here: at this length
# the attention peak sets the ceiling, so chunking the FFN moves something
# that is not the maximum. It remains a short-clip feature.
#
# **The sigma window stays .2-.9, and widening it is closed.** `.1-.95` is
# tempting -- 687.4 s against 768.2 at 20 steps, ~10%, and it passed every
# gate there including prompt adherence. It does not survive at 16 steps:
# 568.8 s, but the shot timeline drifts (the scripted 00:10 cut lands nearer
# 12-13 s) and the subject's motion stalls. Not smearing, not the late-clip
# artifact -- a fourth failure mode, structural timing.
#
# Worth keeping as a caution rather than a footnote: **both factors passed
# adherence individually and the combination failed.** 20 steps + wide hit
# the cut on time; 16 steps + narrow hit it on time; 16 + wide did not. A
# knob validated at one setting of another knob is not validated, and the
# ten minutes spent confirming that was the cheapest measurement of the day.
SOL_RECOMMENDED = dict(
    tau=1.3, start_percent=0.2, end_percent=0.9, min_tokens=4096,
    int8_qk=True, sink_conditioning="exact_kv_and_rows", morton=False,
    morton_curve="2d_frame", int8_pv=True, verbose=False, use_tma=False,
    dense_blocks="",
)

# Kept for the day someone reproduces the artifact and wants the fix back.
# Not in the shipped config -- see the tau/dense_blocks notes above.
SOL_ARTIFACT_INSURANCE = dict(tau=1.3, dense_blocks="33-35,39-42")

# The settings the 124-frame evaluation in docs/attention/SOLATTN.md ran on. This exists so
# a bench arm can reproduce an old number, and it deliberately differs from
# SOL_RECOMMENDED above -- do not "fix" it to match. Every recorded ratio in
# docs/attention/SOLATTN.md's frontier table was produced with these, so changing them
# silently makes old and new numbers incomparable while both still print.
#
# Keeping the two side by side is the point: before this file existed the
# bench and the workflow builder each had one of these and neither knew the
# other existed, so the difference read as a bug rather than as two things
# doing different jobs.
SOL_BASELINE_124F = dict(
    tau=1.2, start_percent=0.2, end_percent=0.9, min_tokens=4096,
    int8_qk=False, int8_pv=False, sink_conditioning="exact_kv", morton=False,
    morton_curve="3d", verbose=False, use_tma=False, dense_blocks="",
)

# The CUDA node's knob set (`SolAttnMiniMax`, comfy_kitchen.sol_attn). A
# SEPARATE dict rather than overrides on the Triton one, because the two nodes
# do not share a vocabulary: `int8_qk`, `int8_pv` and `use_tma` do not exist
# here (the CUDA kernel routes in INT8 unconditionally), and `centroid_tail`,
# `selection` and `reuse_qkv_memory` do not exist there. Merging them
# would let a Triton-only knob be silently dropped on a CUDA arm, which turns
# `sage+sol+int8` into plain `sol` while it still prints as an int8 result.
#
# Values are the node's own defaults EXCEPT the two noted, so this reproduces
# what a user gets from dropping the node in untouched:
#   min_tokens 12288  the node's default, NOT SOL_BASELINE_124F's 4096.
#                     Upstream puts the dense/sparse crossover near 12k and
#                     the win only appears at high token counts; 4096 engages
#                     Sol-Attn in the regime where it costs time. Which of the
#                     two is right here is unmeasured -- that is the point of
#                     having both spellings visible.
#   verbose False     as everywhere else; the verbose arm opts in by name.
#
# NOT wired into any graph, deliberately: the node id is provisional until
# upstream lands global attention timestep scheduling in core. Bench arms are
# code we can rename, saved graphs are not.
# What the graphs wire as of 2026-08-14: SOL_RECOMMENDED's measured choices,
# translated into the CUDA node's vocabulary. This is the shipped config.
#
# Carried over unchanged, each with its evidence in the SOL_RECOMMENDED block
# above: tau 1.3 (below the artifact onset, costs 82.3 s against 2.0 at 362
# frames), exact_kv_and_rows (keeps generated audio intact), morton off (net
# loss stacked on int8), dense_blocks "" (does not fix what tau fixes, costs
# 39.2 s), start/end 0.2/0.9 (never measured, on either backend).
#
# **This migration is not settings-neutral, and one knob makes that
# unavoidable.** The Triton kernel evaluates the pooled tail per row; the CUDA
# node defaults `centroid_tail=True`, one tail per 64-token query block. There
# is no CUDA spelling of "what Triton did" -- `centroid_tail=False` is the
# closest and is a different code path, not the same one. Measured 2026-08-14,
# the two modes differ by cos 0.9988 against the algorithm's own reference,
# which is a real change to what the model computes. True is chosen because it
# is the node's default and where upstream is heading (it is weighing making it
# unconditional), not because it was measured better here.
#
# Two knobs deliberately left at the node's default rather than tuned, to keep
# this a single-variable change:
#   min_tokens 4096   The Triton-era value. SUPERSEDED 2026-08-27 -- the CUDA
#                     recipe now takes the node's 12288; see its own note.
#
#                     **Corrected 2026-08-28.** This said H3's DiT "has exactly
#                     ONE attention site... the small calls that once suggested
#                     otherwise were SageChainAssert's own probes." That is a
#                     retracted claim (retracted 2026-08-14) and it was wrong
#                     twice over: the refiner calls are model code, not
#                     instrumentation. `docs/attention/SOLATTN.md` owns this and states
#                     it -- one SOURCE LINE
#                     (`comfy/ldm/minimax/model.py`'s single
#                     `optimized_attention` inside `Attention.forward`) but 52
#                     MODULES, because `RefinerBlock` and `DiTBlock` both
#                     instantiate that same `Attention`: 50 DiT blocks at the
#                     full packed length plus 2 token-refiner blocks on the
#                     text span alone.
#
#                     The min_tokens conclusion is unaffected, and now rests on
#                     the right reason: the refiner calls sit at ~311 rows,
#                     below BOTH 4096 and 12288, so the two thresholds select
#                     identically on them. What separates the two values is the
#                     DiT calls, which is the note below.
#
#                     **Corrected 2026-08-27.** This said the two values "select
#                     the same thing at every length anyone renders", reasoning
#                     from S = 7,194 at 22 frames being "already above 4096".
#                     Above 4096 is not the test -- 7,194 is BELOW 12288, so at
#                     that length the two disagree outright: 4096 runs Sol and
#                     12288 keeps it dense. The claim is true only for the
#                     lengths this repo actually renders, which are 31k-128k
#                     tokens and far above both. Say that, not the stronger
#                     thing.
#
#                     So 4096 is a deliberate choice to engage Sol BELOW the
#                     crossover the node's own default encodes, in a regime
#                     nothing here has measured and nothing here renders.
#   reuse_qkv_memory  False. Verified numerically identical to the normal entry
#                     (cos agreeing to six digits), so it cannot change output,
#                     and upstream reports it drops attention's peak below the
#                     FFN's. Left off only because it is a separate question
#                     from the migration. Cheap win when someone measures it.
#: **RETIRED 2026-09-11: empty, so no step count gets a dense last step.**
#: The owner's rule is to take upstream's default where sglang and ComfyUI
#: agree, and both run Sol through the last step: sglang's `sol_attn` backend
#: has no end cutoff and core's `BlockSparseAttention` defaults `end_percent`
#: to 1.0 (`docs/research/sglang_comparison.md`, the 2026-09-11 defaults
#: section). `SOL_RECOMMENDED_CUDA` carries 1.0 now. The name stays because
#: `sol_for_graph` reads it; the history below is why it held
#: `{4: 0.74, 6: 0.83, 8: 0.87}` from 2026-08-26 until then.
#:
#: `end_percent` per sampler step count, so the FINAL step runs dense.
#:
#: **This one is ours, not the vendor's, and it is a fix for something that
#: broke silently.** Sol's window is a sigma band, so which steps land inside
#: it depends on the step count. At 16 steps the last step sits at sigma 0.447,
#: below the band, and sage takes it dense. At 8 steps the last step is 0.632
#: -- still INSIDE the band -- so it runs sparse. Halving the steps for PDD
#: therefore removed the dense tail without anyone choosing to.
#:
#: That is the worst step to lose. At shift 12 the final step covers sigma
#: 0.632 -> 0, the largest jump in the schedule and where high-frequency detail
#: resolves, and it is also where PDD's fused heads deviate most from the base
#: (0.0146 against 0.0047 at the first step). Two approximations were stacking
#: on the one step that can least afford either.
#:
#: Derived by walking `comfy.samplers.calculate_sigmas` at shift 12 and finding
#: the largest `end_percent` whose sigma still exceeds the final step's, so the
#: last step falls outside the band. Costs one sparse step of six at 8, one of
#: three at 4.
#:
#: NVLabs express the same intent as a COUNT (`SOL_ATTN_FIRST_DENSE_STEPS=10`
#: of 50), which does not survive a step-count change either -- ten dense steps
#: of eight is all of them. Neither recipe covers 8 steps, because their
#: reference config runs 50. This restores what 16 steps gave us.
#:
#: **Keyed on step count ALONE, and the three other candidates were checked
#: rather than assumed:**
#:
#:   shift        cancels. `percent_to_sigma` and `calculate_sigmas` apply the
#:                same shift, so both the band floor and the last step's sigma
#:                move together. Verified 2026-08-26: shift 12 and shift 6 both
#:                want 0.87 at 8 steps, 0.83 at 6, 0.74 at 4. 11 shipped graphs
#:                run shift 6 and need no separate row.
#:   length,      no effect. The window is a SIGMA band and sigma is a position
#:   resolution   on the trajectory; it does not know the sequence length. A
#:                5-second 768x1024 clip and a 15-second 1344x768 one at the
#:                same step count have identical sigmas and identical splits.
#:                (`min_tokens` IS length-dependent -- see its note below.)
#:
#: **The node cannot do this itself, which is why it is baked in here.**
#: `vendor/sol_attn_minimax.py:654` calls `percent_to_sigma` at PATCH time and
#: stores fixed sigma thresholds; at run time it only compares the current
#: sigma against them. At patch time the step count is not knowable -- the
#: scheduler is downstream of the Sol node. So `start_percent`/`end_percent`
#: are static widgets and the generator is the only place that can pick the
#: right one per arm.
#:
#: **The consequence, and it is a real edge:** loading a shipped graph and
#: changing `steps` by hand leaves `end_percent` stale, and nothing at run time
#: will say so. `bench/check_attention_defaults.py` catches it for shipped
#: graphs; a hand-edited one is on the person editing it.
SOL_END_PERCENT_BY_STEPS = {}  # retired 2026-09-11; was {4: 0.74, 6: 0.83, 8: 0.87}

#: ComfyUI core's own Sol node (`comfy_extras/nodes_sparse_attention.py`,
#: Comfy-Org/ComfyUI#16072, merged 2026-09-06), for an arm that renders it
#: against ours. No graph carries it since 2026-09-15, when
#: `h3_probe_t2v_sol_core` retired with its sage-floor A/B; the generator's
#: `sol_impl="core"` still builds one.
SOL_CORE_NODE = "BlockSparseAttention"

#: Its inputs at the node's OWN schema defaults, in API form. **Inherited, not
#: chosen:** read from `BlockSparseAttention.define_schema` at core `1f641fd9`
#: on 2026-09-10, and compared against the live server's /object_info by
#: `build_workflows.py` whenever it validates, so a core release that moves a
#: default fails the build rather than leaving this a quiet copy. Its
#: "sol-attn" method is the adaptive-tau selection, the counterpart of our
#: node's "adaptive tau"; `extra_tokens` is kitchen's `token_aug`, applied to
#: every eligible call. Re-read 2026-12-15 at core `f6b4fcb4e`: `start_percent`
#: moved from 0.2 to 0.0 in core `f716c7c88` (2026-12-08, the commit that
#: added the `spark-attn` method); nothing else moved.
SOL_CORE_DEFAULTS = {
    "selection": "sol-attn",
    "selection.tau": 1.3,
    "start_percent": 0.0,
    "end_percent": 1.0,
    "dense_blocks": "",
    "min_tokens": 12288,
    "extra_tokens": 256,
    "sink_conditioning": "exact_kv_and_rows",
    "verbose": False,
}

#: Option A candidate: shields the top 3 worst middle blocks (>24% error) plus
#: the terminal block 49 (which feeds final_layer.video_out). Adopted 2026-10-02.
SOL_DENSE_OPTION_A = "39,41,42,49"

#: Option B candidate: shields the entire 23%–26% middle error plateau plus
#: the terminal block 49.
SOL_DENSE_OPTION_B = "39,40,41,42,49"

#: Option C / Full Ridge Shield: shields blocks 38 through 42 plus
#: the terminal block 49. Discovered in Test 9A to eliminate the Block 38 spike
#: under tau=1.3, reducing peak network error to 17.73% and ref_img error to 19.37%.
SOL_DENSE_OPTION_C = "38,39,40,41,42,49"
SOL_DENSE_RIDGE_SHIELD = SOL_DENSE_OPTION_C

#: Historical 2026-09-25 tail default (from unrotated INT8 K-norm outliers):
SOL_DENSE_HISTORICAL_TAIL = "45,48,49"

#: Terminal block only: block 49 feeds `final_layer.video_out`.
SOL_DENSE_TERMINAL = "49"

#: The Sol node's `dense_blocks` default, SOL_DENSE_TERMINAL ("49"). Adopted
#: 2026-11-11 by owner decision after the 3-cell 6-step Pika `t2va` + `ref2va`
#: blind panel (`bench/results/2026-11-11_sol_pika_panel.md`) confirmed that
#: blocks 38..42 (`SOL_DENSE_OPTION_C`, shipped 2026-10-02 to 2026-11-11) cost
#: 10–13 s per 345-frame render with zero distance or playback benefit, matching
#: `bench/results/2026-10-02_sol_dense_blocks_panel.md`. Mirrors
#: `sol_attn_h3.py::SOL_DENSE_TAIL`; `bench/check_attention_defaults.py`
#: holds the two together.
SOL_DENSE_TAIL = SOL_DENSE_TERMINAL

#: The Sol node's `sink_conditioning` default; mirrors
#: `sol_attn_h3.py::SOL_SINK_DEFAULT`, whose comment carries the evidence
#: (owner decision 2026-10-02, measured; `exact_kv_and_rows` before).
SOL_SINK_DEFAULT = "exact_kv_and_all_rows"

#: Per-segment rows with every conditioning class exact except video
#: references (`sol_attn_h3.py::SEGMENT_CLASSES`, added 2026-11-16 on branch
#: `claude-sol-video-ref-rows`). **In the recipe since 2026-11-17** (owner: the
#: two arms looked the same on playback, keep the faster;
#: `bench/results/2026-11-17_sol_video_reference_rows_ab.md`), merged into
#: `SOL_RECOMMENDED_CUDA` directly below it. On a graph with no video reference
#: it is the same kernel call as `SOL_SINK_DEFAULT` alone
#: (`bench/check_sol_node_equivalence.py`).
SOL_ROWS_VIDEO_REFERENCES_ROUTED = {
    "rows": "per segment",
    "rows.text_rows": "exact",
    "rows.reference_rows": "exact",
    "rows.audio_rows": "exact",
    "rows.video_reference_rows": "routed",
}

SOL_RECOMMENDED_CUDA = dict(
    # Keyed to `MiniMaxH3Sol`'s inputs since the redesign (2026-09-27,
    # `docs/archive/2026-09-27_sol_node_redesign.md`). Retired with the old
    # node: `selection` (the SLA lane closed, so tau is the only selection),
    # `pooled_tail` (always on; it is the method), `morton` and
    # `morton_curve` (Morton closed), `token_aug_blocks` (now inside the
    # `token_routing` combo), and the `qk_balance`/`rotate` booleans (one
    # `quantizer` choice). Their history is in git before that date.
    # 1.0 since 2026-08-20, owner decision; see the tau note above for the
    # reversal condition. 1.3 was the value every Sol number before that date
    # was measured at.
    tau=1.0,
    # **0.2 here; 0.0 on every PDD graph since 2026-10-01** (SOL_PDD_OVERRIDES,
    # owner decision, measured). FlashGen graphs kept 0.2 (0.184.1
    # extended 0.0 to them unmeasured and the owner reverted it the same day)
    # until that lane was retired on 2026-11-04. On the t2v PDD8-to-FlashGen finish the owner
    # could not tell 0.0 from 0.2 in five blind pairs, and 0.0 cut the sampler
    # by roughly a fifth (bench/results/2026-10-01_start_percent_panel.md).
    # Still unmeasured for the base graphs, which keep 0.2: the node's tooltip
    # justifies it only as "the paper uses 0.2". Until 2026-10-01 this said it
    # had never been measured at any value, which was true then.
    #
    # Priced 2026-08-27, arithmetic not measurement: it forces the top of the
    # trajectory dense and that costs a FLAT 25% of evaluations at every step
    # count -- 4 of 16, 2 of 8, 1 of 4. Scale-invariant, because it is a fixed
    # fraction of a schedule that is uniform in base sigma. So it is not a
    # low-step problem; it is a constant quarter of Sol's opportunity.
    #
    # At 0.0 the 4-step arm would go from 2 sparse steps to 3. Whether that is
    # free or harmful is open both ways: the first step's input is pure noise,
    # which argues it is the most redundant place to route sparsely, and it also
    # sets global composition, which argues a routing error there propagates
    # into everything after. The speed half is one bench patch; the quality half
    # is a numerical knob and needs `docs/ops/eval_comparison.md` section 3.
    start_percent=0.2,
    # 1.0 since 2026-09-11, adopting upstream: sglang's `sol_attn` backend has
    # no end cutoff and core's `BlockSparseAttention` defaults to 1.0. It was
    # 0.9, which kept the last step dense at 16 steps; SOL_END_PERCENT_BY_STEPS
    # records why that tail existed. Sol now runs through the last step, and
    # the steps before `start_percent` go to the dense backend under Sol:
    # `DENSE_BACKEND_NODE` on the default graphs, sage only on the arms
    # `bench/check_attention_defaults.py::FLOOR_STEMS` names.
    end_percent=1.0,
    # 4096 against the node's own 12288. Both are no-ops **at the lengths this
    # repo renders** -- every DiT call is at the full packed length, 31k-128k
    # tokens, far above either threshold, and every token-refiner call is ~311
    # rows, far below both.
    #
    # **CLOSED 2026-08-27, raised 2026-08-26.** The question was whether the
    # figure or the reasoning was off, given S = 7,194 at 22 frames sits
    # between the two. The reasoning was: being above 4096 does not make the
    # thresholds agree, being above 12288 does. At 22 frames they genuinely
    # disagree and 4096 is the permissive one. Arithmetic, not a measurement,
    # so it needed no run. Nothing is at risk -- we do not render there -- but
    # the unqualified "both select the same thing" is retired.
    # **12288 since 2026-08-27, adopting the node's own default; 4096 before.**
    #
    # The reason is what this gate actually chooses between, which is not what
    # the name suggests. Below the threshold Sol declines and the call falls
    # through to `previous`, which is a good dense kernel, not dense torch
    # (`vendor/sol_attn_minimax.py::make_override`'s `dense()`, read
    # 2026-08-27). When this was written that was SAGE on every graph. Since
    # 2026-09-15 the default graphs install `DENSE_BACKEND_NODE` below
    # (kitchen's `int8_attention`) under Sol, and sage remains only on the arms
    # `bench/check_attention_defaults.py::FLOOR_STEMS` names. So this is Sol
    # against the kitchen kernel, and the crossover against it is unmeasured.
    #
    # The sage argument moved the crossover UP. `docs/attention/SOLATTN.md` puts sage
    # about 2.7x ahead of torch's flash backend on this shape, so a sparse
    # kernel has to clear a good dense one, not a naive one. `SOL_CUDA_DEFAULTS`
    # below already
    # recorded the direction -- upstream puts the crossover near 12k and "4096
    # engages Sol-Attn in the regime where it costs time" -- and the sage
    # baseline only sharpens it.
    #
    # **Changes nothing this repo renders**, which is why it is safe to make on
    # an argument: every DiT call is 31k-128k tokens and every token-refiner
    # call is ~311 rows, so both values select identically. The reachable gap is
    # ~22 frames / S ~ 7,194, where 4096 handed the call to Sol at a length
    # nobody has shown Sol wins. This removes that.
    #
    # Still unmeasured on this box, and this is deference, not evidence. What
    # overturns it: measuring the actual Sol-against-sage crossover here. That
    # measurement would beat both values, including this one.
    min_tokens=12288,
    # `exact_kv_and_all_rows` since 2026-10-02 (SOL_SINK_DEFAULT above):
    # every conditioning query row exact. The roadmap's 2026-09 plan made
    # this the flip "if all-rows loses on no scene"; on the 2026-10-02 panel
    # it lost on none and was the one Sol arm rated fine on dialogue.
    sink_conditioning=SOL_SINK_DEFAULT,
    verbose=True,
    # Empty again by owner decision on 2026-09-02. `0-2,32` shipped from
    # 2026-08-29 until this correction, but it came from an EXPERIMENT rather
    # than a production-default result: `2026-08-29_block_propagation.json`
    # sampled only 11 of 50 blocks, on one base-model trajectory at a specially
    # isolated sigma, with one output-distance proxy and no perceptual A/B. It
    # did not test the PDD head, canonical PDD active sigmas, a complete block
    # sweep, or interactions among blocks. That is enough to motivate a future
    # arm and not enough to hardcode four bypasses into every workflow.
    #
    # Keep the mechanism: an experiment may still set any block list explicitly.
    # Do not repopulate the shared default until all 50 blocks have been measured
    # on the actual target schedule/model and the resulting set survives a
    # set-level, multi-scene validation. The 2026-09-02 production-geometry
    # route capture deliberately runs with this empty so blocks 0-2 and 32 are
    # observable instead of bypassed.
    #
    # **Updated 2026-11-11 (`SOL_DENSE_TAIL = "49"`, owner decision)**: Under
    # `quantizer="rotated"` (Hadamard rotation), block 48 error dropped to 7.14%
    # and 45 to 9.55%. Option C ("38,39,40,41,42,49") shipped from 2026-10-02 to
    # 2026-11-11 for middle-block routing spikes on the retired PDD8/FlashGen lane,
    # where the 2026-10-02 blind panel already found `dense_blocks` did not move
    # verdicts. Across 3 cells / 12 pairs on 6-step Pika `t2va` + `ref2va`
    # (`bench/results/2026-11-11_sol_pika_panel.md`), keeping only terminal block 49
    # (`final_layer.video_out`) dense saved 10–13 s per 345-frame render at the
    # same distance to dense and zero blind losses. `docs/decisions.md`.
    dense_blocks=SOL_DENSE_TAIL,
    # `quantizer` "balanced" = qk_balance on, rotate off, the shipped state
    # until 2026-09-27; "rotated" since (below).
    # qk_balance: on since 2026-09-15, owner decision; off from its introduction that
    # morning. The kernel's own per-head q/k channel rebalancing inside its
    # INT8 quantizers, carried on the owner's kitchen fork (h3-frontier) and
    # graded on captures by bench/grade_channel_balance.py; exact for every
    # attention score, so what it changes is the INT8 error on the blocks
    # whose K-norm is lopsided (docs/attention/h3_block49_quant_error.md). Measured on
    # captures, not judged blind: it lowers Sol's quantization error on block
    # 49 and is neutral on blocks 0 and 32, where its per-head gate stays shut
    # (bench/results/2026-09-15_channel_balance_kernel_b{49,0,32}_s15.json),
    # at no measurable wall time (bench/results/2026-09-15_block49_diner_batch.md).
    # Adopted with the kitchen dense floor (DENSE_BACKEND_NODE below): with
    # sage out of the default chain, Sol's routed steps are the only unrotated
    # INT8 left on those blocks.
    # rotate: off (2026-09-15, night). Sol's Hadamard rotation of q/k before INT8 (kitchen
    # fork branch h3-sol-rotate): graded on captures at about half of Sol's
    # block-49 quantization term (bench/results/2026-09-15_sol_rotate_*.json);
    # an experiment until a witness render says otherwise.
    # **"rotated" since 2026-09-27** (owner decision, measured): on captures of
    # the shipped PDD8 t2v and ref2va graphs it has the lowest Sol quantization
    # error on all 28 Sol-block cells and costs less than "balanced"; the total
    # error moves little because sparsity dominates
    # (bench/results/2026-09-27_sol_redesign_test2.md). "balanced" before, the
    # history above. Changes every Sol render's output from that date.
    quantizer="rotated",
    # **Token routing OFF everywhere.** One DynamicCombo since the redesign
    # (`sol_attn_h3.py::SOL_ROUTING_CHOICES`); `custom` carries its own list.
    # Comfy-Org/comfy-kitchen #156, released in 0.2.33, kept the same tree as
    # the head this repo graded, so the 2026-09-04 grade transferred without
    # being redone (`data/results/2026-08-18_to_2026-10-03/2026-09-08_kitchen_0233_blk_cnt_rebase.json`).
    #
    # It ships off, and it is per block rather than global, because the grade
    # is per block and mixed: on the captured Base16 cells token routing
    # lowered Sol's error against exact attention on four of the five captured
    # blocks at every captured step, and RAISED it on block 49 at every step.
    # `docs/archive/2026-09-04_sol_token_aug_grade.md` owns the numbers. A
    # global switch can only express the configuration that grade says is
    # wrong.
    #
    # **No render has ever been judged with it on.** The whole case for it is
    # offline error on one capture, which is not the standard anything ships
    # on here; `docs/archive/2026-09-05_token_aug_plan.md` stage 5 is the
    # blind pair that would change that.
    #
    # If it is ever turned on, 64 is the budget: 64, 128 and 256 measured
    # indistinguishable in accuracy AND in isolated kernel time
    # (`data/results/2026-08-18_to_2026-10-03/2026-09-04_sol_exact_random_1128df6_token_aug_timing.json`),
    # so the wider budgets buy nothing while switching it on at all costs.
    token_routing="off",
)
# Video-reference rows routed, every other conditioning row exact (owner,
# 2026-11-17; the note on SOL_ROWS_VIDEO_REFERENCES_ROUTED above).
SOL_RECOMMENDED_CUDA.update(SOL_ROWS_VIDEO_REFERENCES_ROUTED)

#: **Spark-Attn on our node: `MiniMaxH3Sol` with `selection` spark-attn**, the
#: recipe every graph `spark_replaces_sol` admits carries in Sol's slot (owner,
#: 2026-12-15). Spark-Attn (arXiv 2611.24256; kitchen #367) keeps a fixed share
#: of key blocks per query block, chosen after each head's keys are regrouped
#: by similarity, and summarizes the rest per query row.
#:
#: Derived from SOL_RECOMMENDED_CUDA: block 49 dense and the token floor are the
#: recipe's, and so is the window except where `spark_recipe` sets
#: SPARK_BASE_START_PERCENT; a base graph's Sol twin keeps the recipe's window,
#: so there the pair differs in both. What differs, and why:
#:   - `selection` spark-attn at keep 10: on Pika t2va and ref2va at the shipped
#:     seed, 10 sampled faster per step than Sol and 20 slower; the owner judged
#:     ref2va at 10 better than Sol once (a held plate) and could not tell them
#:     apart on the rest. On our node it samples as fast as core's node and the
#:     owner saw no difference on the router pair or the plate scene.
#:   - `quantizer` plain: the kernel takes no rotate or qk_balance with key
#:     grouping (`sol_attn_h3.py::spark_conflicts`).
#:   - `rows` as sink_conditioning: per-segment rows can need a tau map, which
#:     the kernel takes no top-k with; exact_kv_and_all_rows keeps every
#:     conditioning row exact, as core's spark-attn does.
#: Core's own BlockSparseAttention held this slot for the afternoon of
#: 2026-12-15 (3abd689e); on H3 it replaces the block attention on sparse steps,
#: so the attention-hook nodes did not act there. Record:
#: data/results/2026-12-15_spark_pika_t2v_pair.md (untracked).
SOL_SPARK = {
    **{k: v for k, v in SOL_RECOMMENDED_CUDA.items() if k != "rows" and not k.startswith("rows.")},
    "quantizer": "plain",
    "rows": "as sink_conditioning",
    "selection": "spark-attn",
    "selection.keep_percent": 10.0,
    "selection.reference_rows": "exact",
}
#: SOL_SPARK on still-picture ref2va (owner, 2026-12-15): `reference_rows`
#: "sparse" keeps only text and audio rows exact and moves the reference
#: pictures into the key-grouped sparse part (core's `text_and_audio`). On the
#: old-man Pika scene it sampled `6/6 [02:17` against `[02:26` with the
#: pictures exact, and the owner saw the face hold
#: (data/results/2026-12-15_spark_pika_t2v_pair.md). `spark_recipe` picks it.
#: Reference video takes it too, with or without a picture beside it: `<Video N>`
#: rows have been sparse on the tau recipe since 2026-11-17 (`0e43de1d`), and
#: "exact" would put them back in the dense prefix. From 2026-12-16 (`4b61d772`)
#: to 2026-12-23 the graphs with a video and no picture ran "exact" by oversight.
SOL_SPARK_PICTURE_REFS = {**SOL_SPARK, "selection.reference_rows": "sparse"}
#: What gives a graph that recipe in `spark_recipe`: it appends a reference
#: picture or video, and carries neither `MiniMaxH3Conditioning`, the node that
#: takes fl2va's first and last keyframes, nor `MiniMaxH3GuideLatent`, which pins
#: a frame the same way: "sparse" would also move those rows and no render has
#: covered it. A reference video's soundtrack rows stay exact
#: (`sol_attn_h3.SPARK_EXACT_KINDS`); separate audio references never reach
#: Spark (SPARK_NODES leaves `MiniMaxH3AppendRefAudio` out).
SPARK_VISUAL_REF_NODES = frozenset({"MiniMaxH3AppendRefImage", "MiniMaxH3AppendRefVideo"})
SPARK_VIDEO_REF_NODES = frozenset({
    "MiniMaxH3AppendRefVideo",
    "MiniMaxH3AppendCameraTrajectory",
    "MiniMaxH3AppendSpriteTrajectory",
})
SPARK_KEYFRAME_NODES = frozenset({"MiniMaxH3Conditioning", "MiniMaxH3GuideLatent"})
#: `keep_percent` on a Spark graph with a reference video (owner, 2026-12-23).
#: On a video edit, keep 10 tore a small object in
#: a moving hand that exact rows drew whole; at this value it stayed whole, and
#: with the object written into the prompt it also moved on the source's timing.
#: One scene, one seed (data/results/2026-12-23_spark_video_ref_rows/, untracked);
#: graphs with a picture beside the video took it unrendered.
SPARK_VIDEO_KEEP_PERCENT = 20.0
#: `start_percent` on a Spark graph on the base schedule with no reference video
#: (owner, 2026-12-23): one dense step instead of four, never none. The owner
#: passed it against the recipe's value on the stairwell ref2va scene, one seed
#: (data/results/2026-12-23_stairwell_sol_settings/, untracked). Not on a graph
#: with a reference video: a run sparse from step zero lost its video reference
#: (bench/results/2026-10-05_masked_v2v_motion_arms.md). Pika has one dense step
#: at either value, so it keeps the recipe's. t2va and fl2va took it unrendered.
SPARK_BASE_START_PERCENT = 0.05
#: The keys `spark_recipe` sets per graph; the rest of SOL_SPARK is the same on
#: every Spark graph.
SPARK_PER_GRAPH_KEYS = frozenset({"selection.reference_rows", "selection.keep_percent", "start_percent"})

# The Sol config for a PDD arm. **Since 2026-09-11 it is the base recipe
# unchanged**: its one override, the narrower `end_percent` described below,
# went with the dense last step (see SOL_END_PERCENT_BY_STEPS). The notes
# below are the history of that override. `dense_blocks` is inherited empty;
# any protected-block list is an explicit experiment, not a PDD default.
#
#   end_percent   0.74 at EVERY PDD step count, against the step-count
#                 derivation in SOL_END_PERCENT_BY_STEPS, which gives 0.87 at
#                 8. This one is ARITHMETIC, not a measurement, and it is the
#                 only knob here that is: `percent_to_sigma(0.75)` is 0.8
#                 EXACTLY at shift 12, and 0.8 is index 24 of PDD's 32-point
#                 grid -- where the final block of the 4-evaluation partition
#                 begins. So 0.74 is one widget step onto the safe side of
#                 "run dense over the coarsest schedule's last block": a fixed
#                 point on the SIGMA PATH rather than on the step grid, which
#                 is why one constant serves both PDD step counts where the
#                 step table needs a row each. Strictly more conservative than
#                 the derivation, never less -- at 8 steps it takes the
#                 second-to-last evaluation dense as well as the last, so
#                 sparse coverage goes 5 of 8 to 4 of 8.
#                 **Untested prediction it makes:** at 8 evaluations 0.87
#                 should be WORSE than 0.74 if the mechanism is trajectory-
#                 pinned rather than grid-pinned. Nothing has run that.
#
# **Dropped 2026-08-29, all three for the same reason: no evidence, and no
# effect either.** Keeping them made SOL_PDD_CUDA look like a five-knob
# finding when it was one derivation and one measurement.
#   min_tokens 11776   Inert. Every PDD graph packs 60,972 to 113,032 rows
#                      (`bench/preflight_graph.py` over all of them), so 11776
#                      and the inherited 12288 select identically on every one.
#   morton_curve       Inert while `morton=False`, which both configs are. The
#     "2d_frame"       inherited `3d` at least has a centroid-fidelity
#                      measurement behind it.
#   dense_blocks       See above -- the widening to "0-5,48-49" was extrapolated
#     "0-5,48-49"      from a three-point decay and is withdrawn.
#
# Everything else is shared with SOL_RECOMMENDED_CUDA and reaches here through
# it: selection, tau 1.0, sink_conditioning, morton off,
# centroid_tail, reuse_qkv_memory. Spelled as an override dict rather than a
# second full literal, because a full copy is the second copy this file forbids.
#
# **What none of this establishes.** No protected-block list is validated for
# the PDD head or its canonical active sigmas. The base-model propagation probe
# that temporarily installed `0-2,32` did not establish that result either, so
# both configurations inherit the empty default while the instrumentation lane
# gathers the missing all-block evidence.
# Empty again since 2026-10-05: the owner reversed their 2026-10-01 call
# ("0.0 makes no sense to have on. zero dense doesnt make sense"; "no 0.0
# default for sol anywhere"), so PDD graphs take SOL_RECOMMENDED_CUDA's
# start_percent 0.2 like every other graph. The 2026-10-01 panel
# (bench/results/2026-10-01_start_percent_panel.md) had set 0.0 here: on the
# t2v finish the owner could not tell it from 0.2 in five blind pairs and it
# saved two of eight evaluations. What it never tested was a render that
# depends on a reference cue; the ref2va PDD8 arms of 2026-10-05 ran Sol from
# step zero and lost the subject's video reference
# (bench/results/2026-10-05_masked_v2v_motion_arms.md). Was empty from
# 2026-09-11 (retired end_percent=0.74) to 2026-10-01.
# `SOL_PDD_OVERRIDES` and `SOL_PDD_CUDA` went with the PDD lane on 2026-11-06
# (`SOL_DISTILL_LORA_OVERRIDES` and `SOL_DISTILL_LORA_CUDA` went with FlashGen
# on 2026-11-04).


def sol_for_graph(steps, _legacy_steps=None):
    """The Sol config one graph should carry, from its step count.

    The single resolver for both halves of the question, because they were
    two copies before: the generator derived `end_percent` from the step
    count and `bench/check_attention_defaults.py` re-derived the same lookup
    to grade against. Takes `SOL_RECOMMENDED_CUDA` with `end_percent` lowered
    per `SOL_END_PERCENT_BY_STEPS` (empty since 2026-09-11). The `distill_lora`
    and `pdd` branches were retired with their lanes on 2026-11-04 and
    2026-11-06.
    """
    if _legacy_steps is not None:
        steps = _legacy_steps
    end = SOL_END_PERCENT_BY_STEPS.get(steps)
    sol = dict(SOL_RECOMMENDED_CUDA)
    if end is not None:
        sol["end_percent"] = end
    return sol


#: **Where Sol's node runs Spark-Attn (owner, 2026-12-15).** `MiniMaxH3Sol`
#: carries SOL_SPARK in place of the tau recipe on a graph made only of these
#: node types. Two grounds for a type being here:
#:   - Rendered under Spark: the chain of the 2026-12-15 Spark renders (t2va and
#:     ref2va with still pictures, Pika 6-step and base 16-step; fl2va's graphs
#:     use the same types, approved by the owner and not rendered), and
#:     SpatialQueryRouter with ReleaseReferences (the dual-reference split).
#:   - The attention-hook nodes, on mechanism: each installs above Sol on
#:     `optimized_attention_override` (or wraps the block) and calls through to
#:     it for its base output, and tau and spark differ only in the arguments of
#:     Sol's one kernel call, so the chain around that call is unchanged.
#:     `bench/check_sol_node_equivalence.py` drives the steering chain into a
#:     spark call on CPU. QueryRouter, ClauseVolume, Steer, SelfMaskRouter,
#:     ArticulationRouter and AudioRefRouter have not rendered under Spark.
#:   - Video-ref + pruned Ref2VA (`MiniMaxH3AppendRefVideo`, `VHS_LoadVideoFFmpeg`,
#:     `MiniMaxH3PruneReferences`), rendered 2026-12-16: `base16_prune_spark`
#:     ran `325.2s` vs `369.5s` Sol (`base16_prune_sol`); owner found it looked
#:     and sounded good.
#:   - Frozen audio (owner, 2026-12-23, asked for without a render): the freeze
#:     nodes, the beat mask that drives SpatialQueryRouter, and the latent guide
#:     the ref2va beat-cut graph pins. Frozen audio rows are the target audio's
#:     rows, which spark-attn keeps exact.
#:   - `ForecastCache` and Pika feature nodes (owner, 2026-12-27): restores
#:     Spark-Attn alongside `ForecastCache` on the un-gated 16-step Base graphs
#:     (where `b9faf86a` dropped them back to tau by omission) and moves all
#:     non-probe Pika video workflows onto Spark-Attn (steering/control vectors,
#:     edit guidance, spatial director/HUD, depth beat masks, latent guides,
#:     sound cues, `LoadAudio`, camera/sprite trajectories, empty latents, and
#:     hidden preambles). `MiniMaxH3AppendRefAudio`, `MiniMaxH3MaskedSource`, and
#:     `SaveLatent` stay out so `<Audio N>` ref/cover, masked V2V, and savelat
#:     graphs keep tau + rotated.
#: Plus nodes that only preview or produce prompt text. Every other graph keeps
#: tau: `<Audio N>` ref/cover, masked V2V, savelat, and probe/candidate records.
#: An allowlist, so a new node keeps tau until admitted;
#: `bench/check_attention_defaults.py` grades every graph against
#: `spark_replaces_sol`.
SPARK_NODES = frozenset({
    # the chain the Spark renders ran
    "UNETLoader", "VAELoader", "MiniMaxH3EncoderLoader", "MiniMaxH3LoRABranch",
    "MiniMaxH3SigmaShift", "ModelAttentionBackend", "MiniMaxH3Resolution",
    "MiniMaxH3Preflight", "MiniMaxH3Conditioning", "MiniMaxH3ReferenceConditioning",
    "MiniMaxH3PromptOnReferences", "MiniMaxH3EncodeReferences",
    "MiniMaxH3AppendRefImage", "MiniMaxH3AppendRefVideo", "MiniMaxH3PruneReferences",
    "LoadImage", "VHS_LoadVideoFFmpeg", "RandomNoise", "KSamplerSelect",
    "BasicScheduler", "ManualSigmas", "BasicGuider", "SamplerCustomAdvanced",
    "VAEDecode", "MiniMaxH3DecodeAudio", "VHS_VideoCombine", "ForecastCache",
    # preview only (KJ's override is a sampler preview callback)
    "ModelPreviewOverrideKJ", "GetPreviewOverrideFramesKJ", "PreviewImage", "PreviewAny",
    # prompt text and values only
    "MiniMaxH3PromptExpander", "PrimitiveInt", "PrimitiveStringMultiline",
    # rendered under Spark on our node (the dual-reference split, 2026-12-15)
    "MiniMaxH3SpatialQueryRouter", "MiniMaxH3ReleaseReferences",
    # the attention-hook nodes, on mechanism (the note above)
    "MiniMaxH3QueryRouter", "MiniMaxH3ClauseVolume",
    "MiniMaxH3SelfMaskRouter", "MiniMaxH3ArticulationRouter", "MiniMaxH3AudioRefRouter",
    # Pika feature, director, guide, trajectory, steering, and preamble nodes (2026-12-27)
    "MiniMaxH3SteerEncoder",
    "MiniMaxH3EditGuider", "MiniMaxH3PromptEdit", "MiniMaxH3AutoEditPrompt",
    "MiniMaxH3SpatialDirector", "MiniMaxH3DirectorHUD", "MiniMaxH3DepthBeatMask",
    "MiniMaxH3GuideLatent", "MiniMaxH3SoundCues", "LoadAudio",
    "MiniMaxH3AppendCameraTrajectory", "MiniMaxH3ExtractCameraTrajectory",
    "MiniMaxH3AppendSpriteTrajectory",
    "MiniMaxH3EmptyLatent", "MiniMaxH3HiddenPreamble",
})

#: The nodes that freeze a target's audio (not rendered under Spark; the note
#: above), and what Spark admits only beside one of them. ImageBatch and
#: ImageFromBatch join the two-window graph's decoded frames (`LoadAudio`,
#: `MiniMaxH3DepthBeatMask`, and `MiniMaxH3GuideLatent` are in SPARK_NODES).
SPARK_FREEZE_NODES = frozenset({
    "MiniMaxH3FreezeAudio", "MiniMaxH3FreezeAudioWindow", "MiniMaxH3AudioFreezeSong"})
SPARK_WITH_FROZEN_AUDIO = SPARK_FREEZE_NODES | {"ImageBatch", "ImageFromBatch"}


def spark_replaces_sol(graph: dict, stem: str) -> bool:
    """Whether this graph's `MiniMaxH3Sol` runs SOL_SPARK rather than the tau
    recipe: the one rule the generator applies and
    `bench/check_attention_defaults.py` grades against.

    True when every node is in SPARK_NODES (or is the Sol node, or beside frozen
    audio is in SPARK_WITH_FROZEN_AUDIO), the dense
    floor is the kitchen backend Spark was rendered over, every Sol node
    carries one of the two recipes (SOL_RECOMMENDED_CUDA, or SOL_SPARK whatever
    its SPARK_PER_GRAPH_KEYS say, so the answer is the same on the generator's
    tau build and on the shipped graph)
    and not an arm's own values, and the graph is not a probe or candidate:
    those are records of what they rendered and keep it.
    """
    if stem.startswith(("h3_probe_", "h3_candidate_")):
        return False
    types = {n.get("class_type") for n in graph.values() if isinstance(n, dict)}
    if "ModelAttentionBackend" not in types or "MiniMaxH3Sol" not in types:
        return False
    allowed = SPARK_NODES | (SPARK_WITH_FROZEN_AUDIO if types & SPARK_FREEZE_NODES else frozenset())
    if types - allowed - {"MiniMaxH3Sol"}:
        return False

    spark_common = {k: v for k, v in SOL_SPARK.items() if k not in SPARK_PER_GRAPH_KEYS}

    def carries(vals, recipe):
        return all(vals.get(k) == v for k, v in recipe.items())
    for n in graph.values():
        if isinstance(n, dict) and n.get("class_type") == "MiniMaxH3Sol":
            vals = n.get("inputs", {})
            if not (carries(vals, SOL_RECOMMENDED_CUDA) or carries(vals, spark_common)):
                return False
    return True


def spark_recipe(graph: dict) -> dict:
    """The Spark recipe for a graph `spark_replaces_sol` admits:
    SOL_SPARK_PICTURE_REFS where it appends reference pictures or video and takes
    no keyframes (SPARK_VISUAL_REF_NODES, SPARK_KEYFRAME_NODES), SOL_SPARK
    everywhere else; then SPARK_VIDEO_KEEP_PERCENT with a reference video, and
    SPARK_BASE_START_PERCENT on the base schedule without one. The generator applies it and `bench/check_attention_defaults.py`
    grades against it."""
    types = {n.get("class_type") for n in graph.values() if isinstance(n, dict)}
    recipe = dict(SOL_SPARK_PICTURE_REFS
                  if types & SPARK_VISUAL_REF_NODES and not types & SPARK_KEYFRAME_NODES
                  else SOL_SPARK)
    if types & SPARK_VIDEO_REF_NODES:
        recipe["selection.keep_percent"] = SPARK_VIDEO_KEEP_PERCENT
    elif "BasicScheduler" in types:
        recipe["start_percent"] = SPARK_BASE_START_PERCENT
    return recipe

# **What `MiniMaxH3Sol` gives you untouched**: its `define_schema` defaults,
# for an arm that wants the node's own answer rather than the recipe's. Since
# the redesign (2026-09-27) the node's defaults ARE the recipe
# (SOL_RECOMMENDED_CUDA): `quantizer` defaults to "rotated" in the node, so
# the two no longer disagree on the balance the way `MiniMaxH3SolAttn`'s
# `qk_balance` default did. `bench/check_sol_kernel.py`'s schema case grades
# every key here against what the node declares.
SOL_CUDA_DEFAULTS = dict(
    tau=1.0, quantizer="rotated", dense_blocks=SOL_DENSE_TAIL,
    sink_conditioning=SOL_SINK_DEFAULT, token_routing="off",
    start_percent=0.2, end_percent=1.0, min_tokens=12288, verbose=True,
)

# Our own node. `auto`, which resolves to fp8_cuda++ on sm89.
#
# **Changed to `auto` on 2026-08-18, reversing the 2026-08-13 flip to fp16.**
# Measured, not argued: `bench/results/2026-08-18_attention_defaults.json` is
# the record -- a 2x2 of sage mode against Sol reachability, one variable per
# arm, same graph and seed, generated by the script beside it. Read the ratios
# there rather than here; a number copied into this comment is a second copy.
#
# The reason is not that `auto` is faster, which was always true and was
# always the accepted cost. It is that the argument for fp16 was measured in
# a configuration this repo no longer ships. The perceptual A/B was taken at
# 124 frames with **Sol-Attn absent** -- it landed the next day -- so sage ran
# every step. Today Sol takes the steps inside its sigma window and sage keeps
# the rest, so fp16 buys accuracy on a minority of steps while being paid for
# on all of them. The arms show the whole fp16 difference living in exactly
# those dense steps, because Sol's own kernel cost does not move with the sage
# mode. That is caveat decay of the kind `docs/ops/evidence.md` exists to catch:
# the verdict was sound for what it measured and was carried somewhere else.
#
# **What would reverse this**: a blind paired judgement at the SHIPPED config
# (Sol on), not dense. The clips for it are rendered -- same seed, one variable
# -- and named in the data file. If fp16 wins there, flip this back and say so.
#
# The 2026-08-13 history is kept below because the withdrawal is the lesson.
#
# It rested on two legs; one was withdrawn, and the other did not transfer.
#
#   Perceptual, and this is now the whole argument. Same seed, same prompt,
#   124 frames, fp8++ against this: the owner judged fp16 clearer, with better
#   motion and less drift. That is the half no rtol answers, and it is the half
#   that has held.
#
#   Numeric -- **WITHDRAWN 2026-08-16 by the owner, as untrusted.** This block
#   used to carry an fp8-vs-fp16 accuracy ratio, the `mean_rtol` sweep behind
#   it, and a smaller ratio reported secondhand from the sage fork's captured
#   activations. All of it is removed rather than caveated, because the
#   provenance could not be defended: the sweep is `torch.randn`, which is not
#   the input distribution H3 has; the real-activation figure was never
#   re-derived here and the script producing it is not committed in the fork;
#   and nothing in `bench/` uses captured activations, so every accuracy number
#   this repo could print inherits the synthetic instrument. See
#   `docs/ops/evidence.md`. **Do not reintroduce a ratio here.**
#
#   **The decision does not change and never depended on the withdrawn leg.**
#
#   **Captures exist, but not the one this comment named.** The dense 124-frame
#   1344x768 render at blocks 0/24/49 is no longer on disk; what is there is the
#   2026-08-17 reference-heavy pair at 362 frames 1024x768. Both were made for a
#   different question. **This said no sage kernel had been graded against
#   either and that there was no number to quote. Both were false when written:**
#   `data/results/2026-08-18_to_2026-10-03/2026-08-18_sage_accuracy_on_capture.json` grades sage against
#   the 2026-08-17 capture named here, with a float64 reference, produced by
#   `bench/grade_sage_on_capture.py`. Read the number there rather than this
#   comment.
#
# fp16's other cost, unchanged and now not paid: it is the one mode with no
# `sageattn_consume` entry point, so it holds the float q/k/v for the whole
# call instead of releasing them at quantization. `mode_releases_qkv` reads
# this correctly and disables the v-clone, which would be a flat loss on a
# non-releasing kernel. Selecting `auto` restores both the release and the
# clone, so this is a memory improvement as well as a wall-clock one.
#
# `fp16 (most accurate)` remains available and is what the probe arms bisect
# against.
#
# token_refiner runs over the text span only, which is a few hundred rows
# against a hundred thousand -- this said "~2k rows against ~42k" and both
# halves were wrong; `docs/attention/SOLATTN.md` has the measured breakdown off a shipped
# graph, and this file's own numbers elsewhere say a few hundred. So
# patching it is worth well under 1% of attention time.
# head_chunks 1 = off. It trades ~4x the attention launches for headroom that
# converts to wall-clock at the ~2.6% ceiling measured above, so it is for
# fitting a render that otherwise will not fit. Keep the key ordered as the
# node declares its inputs: the owner's editor-saved graphs map widget values
# positionally.
SAGE_NODE = dict(mode="auto", patch_token_refiner=False, head_chunks=1)

# The dense attention kernel under Sol, on ComfyUI core's `ModelAttentionBackend`
# node (`comfy_extras/nodes_model_advanced.py`). **The default chain since
# 2026-09-15, owner decision, replacing `MiniMaxH3SageAttention`**, which now
# appears only on graphs that declare why (bench/check_attention_defaults.py
# `FLOOR_STEMS`). "comfy kitchen attention" is kitchen's `int8_attention`: it
# rotates q and k before INT8, so no loud channel can own a shared scale, and
# on the block-49 capture it is the most accurate INT8 attention this repo has
# graded (data/results/2026-08-18_to_2026-10-03/2026-09-15_ck_int8_attention_block49.json, measured).
# Wall time against the sage chain: one market render per arm, same prompt and
# seed (bench/results/2026-09-15_block49_community_chain.md, measured once).
# The node rather than `--use-ck-attention`: the flag is server-global and
# reaches every model, the node travels with the graph. It installs an
# attention override, and Sol chains onto it, so this kernel also takes every
# call Sol declines and every step outside Sol's window.
DENSE_BACKEND_NODE = dict(attention="comfy kitchen attention")

#: The dense kernel a video graph gets when its GRAPHS entry names none, and
#: what each choice means in `build_workflows._attention_plan`'s vocabulary.
#: Two chains, both Sol on top, and the owner's standing position (2026-09-17)
#: is that neither has won: they are good in different ways and both move.
#:
#:   "kitchen"  core's Model Attention Backend node (kitchen's rotated int8
#:              attention). Needs nothing else: the kernel rotates q/k itself.
#:   "sage"     the sage node in its ROTATED mode (since 2026-09-19, the owner;
#:              balanced until then), which rotates q/k by a fixed Hadamard
#:              matrix inside its own quantizer: the most accurate INT8 arm on
#:              every captured H3 block for about one percent of the call
#:              (data/results/2026-08-18_to_2026-10-03/2026-09-17_sage_qk_rotate_kernel.json), and the
#:              same matrix kitchen's dense kernel uses, so the two chains now
#:              treat the loud channels the same way. Named explicitly rather
#:              than as `auto`, so a graph and its records say what ran. No
#:              MiniMaxH3ChannelBalance node and no balanced mode on top:
#:              under rotation the balance factor finds nothing to do, and the
#:              weights fold re-rounds q/k for nothing
#:              (data/results/2026-08-18_to_2026-10-03/2026-09-17_channel_balance_vs_sage_balanced_b49_s15.json).
#:
#: `DEFAULT_DENSE_CHAIN` is what the shipped tree is generated on. The other
#: chain's set is one command, written OUTSIDE the shipped tree because every
#: check here reads that tree as one chain:
#:
#:   python workflows/build_workflows.py --chain sage --out <some dir>
DENSE_CHAINS = {
    "kitchen": dict(dense_attn="ck"),
    "sage": dict(dense_attn="sage_sol", sage_mode="fp8++ rotated"),
}
DEFAULT_DENSE_CHAIN = "kitchen"

# Step caching, on ComfyUI core's EasyCache node (comfy_extras/
# nodes_easycache.py). Added 2026-08-18. The node thresholds the relative
# change of the model's input between adjacent steps and, under threshold,
# skips the whole transformer forward and reuses a cached residual -- on a
# cached step neither sage nor Sol runs, so this composes with the attention
# chain by bypassing it rather than by negotiating with it.
#
# Why it is worth a probe arm at all: NVLabs' MiniMax-H3 RTX 4090 runtime
# (Sana repo, sol-engine branch, PR #466, read 2026-08-18) attributes 3.18x of
# its 4.44x end-to-end speedup to TeaCache-family step caching and only 1.22x
# to Sol-Attn -- measured at 50 steps against a same-card dense baseline, one
# warm sample, no quality metric. At this repo's 16 steps the ceiling is far
# lower: with the first ~15% and last ~5% of steps forced dense by
# start/end_percent below, at most 12 of 16 forwards are even skippable.
#
# EasyCache handles H3's [video, audio] dual latent: it slices per-stream on
# latent channels, and MiniMaxH3AV declares latent_channels=32 precisely so
# such slices keep both streams whole (comfy/latent_formats.py). That is a
# source read, not an H3 test -- the probe arm is the test.
#
# `verbose=True` because the node's hit/miss log lines in the server log are
# the only record of how many steps a run actually reused; a timing without
# that count is uninterpretable.
#
# Two cautions, written while the base sampler was `er_sde` (it is `euler`
# since 2026-10-05, `SAMPLING` above, so neither binds the shipped default
# now): a sampler that re-noises every step inflates adjacent-step input
# deltas and can suppress reuse -- a null result on one is a sampler artifact
# until reproduced on a deterministic sampler; and any cache-on/off quality
# judgement is a numeric-perturbation A/B, which must run on a deterministic
# sampler. Keep the key order matching the node's declared inputs: the
# owner's editor-saved graphs map widget values positionally.
#
# Measured 2026-08-18 (data/results/2026-08-18_to_2026-10-03/2026-08-18_cache_arms.jsonl, all-refs
# workload, 362f 1024x768, Sol on, 450 W stock): on er_sde at this 0.2
# threshold the cache skips NOTHING (change rates 0.20-0.30, all just above
# threshold) and costs nothing -- sampler 1489 s vs control 1491 s, output
# pixel-identical. At 0.3 on er_sde it skips ~4 steps for 1.31x. On
# res_multistep at 0.2 it skips 7 of 16 for **1.74x on the sampler**, the
# largest single-lever ratio measured on this box, stacked on Sol. The
# er_sde null was the predicted sampler artifact. Quality of the 1.74x arm
# vs its seed-matched control -- committed records, not prose:
# data/results/2026-08-18_to_2026-10-03/2026-08-18_cache_rm_quality.json (res_multistep pair) and
# data/results/2026-08-18_to_2026-10-03/2026-08-18_euler_quality.json (euler pair, the better
# behaved of the two) -- ranked by bench/quality_metrics.py, judged by
# nobody yet. Whether to change the shipped sampler or threshold is an
# owner decision gated on watching those pairs.
#
# VERDICT 2026-08-20, owner decision: NOT canonical. Barely tested, and a
# 16-step lever -- the 1.74x is 7 of 16 steps skipped, and the distilled
# 4-step students the owner is moving to have nothing to skip. Stays a probe.
#
# Uncontrolled edge, disclosed: MiniMaxH3ProvenanceStamp records the Sol
# keys and versions and knows nothing about this node, so a stamped render
# with cached steps carries a provenance record indistinguishable from a
# dense one. No shipped graph wires both today; a bench patching the cache
# into a stamped graph would. Enforced by nothing.
# EasyCache (`CACHE_NODE_CLASS`, `CACHE_NODE`, `h3_probe_cache_easy`) was retired
# on 2026-12-27 in favor of ComfyUI core ForecastCache below (ComfyUI #18492
# reported EasyCache corrupts H3 from frame 1 on v0.49.1+).
#
# ComfyUI core ForecastCache (#18626, `comfy_extras/nodes_easycache.py`):
# forecasts both video and audio streams separately on 16-step Base graphs.
# Validated 2026-12-27 on RTX 4090 (90f 1024x768, euler/simple 16 steps, no LoRA):
# - calm boardwalk (`data/results/2026-12-27_forecast_cache_base_ab.json`):
#   6/16 calls forecasted, 1.60x speedup (95.81s -> 60.06s), PSNR 31.984, SSIM 0.96217
# - fast-motion + vocal/dialogue (`data/results/2026-12-27_forecast_cache_stress_ab.json`):
#   4/16 calls forecasted, 1.33x speedup (96.83s -> 73.18s), PSNR 32.477, SSIM 0.97239
# Owner eye & ear cleared both pairs; wired onto the 22 un-gated shipped Base
# graphs only (leaving 6-step Pika, H3-Image, music covers, audio-freeze,
# release-ref, and probe graphs untouched).
FORECAST_CACHE_NODE_CLASS = "ForecastCache"
FORECAST_CACHE_NODE = dict(reuse_threshold=0.2, start_percent=0.15, end_percent=0.9,
                           max_skip=2)

# Flow shifts, on `MiniMaxH3SigmaShift` (display name ModelSamplingMiniMaxH3).
# 12/3 are the base checkpoint's training shifts and the node's own defaults,
# so these values change nothing on their own. The node is in the graph so the
# shift is *visible and switchable*, because a distill runs at its trainer's
# shift, not the base model's: PDD at these. The lightx2v turbo LoRAs and
# their 6/3 rows were retired 2026-09-26, and FlashGen (12/3) and FastH3
# (10/3) on 2026-11-04 (docs/decisions.md); their constants are in git.
#
# **2.22 is not a trained shift here, and it will be offered to you.** DiffSynth's H3
# pipeline defaults to flow shift 2.22 and applies it to video and audio alike
# (`coderef/DiffSynth-Studio/diffsynth/diffusion/flow_match.py::set_timesteps_minimax_h3`
# -- a source read, not a build). ComfyUI uses 12/3. The disagreement is only
# the CONSTANT: DiffSynth builds `linspace(1, 0, N+1)[:-1]`, then applies the
# same shift algebra, so both agree on the rule. Nothing in this repo runs at 2.22, and a port that adopted it as
# "the MiniMax default" was reverted on 2026-08-23; it also carries a Gaussian
# center-weighted LOSS weight (`set_training_weight`) with no inference
# analogue at all. If a schedule here ever reads 2.22, it came from that path
# and not from anything we sample.
#
SIGMA_SHIFT = dict(shift_video=12.0, shift_audio=3.0)

# The sampler for every distilled arm (inherited: the lightx2v turbo vendor
# shipped it on both its graphs, since retired), against `SAMPLING`'s
# res_multistep which came from core's base template. **Since 2026-10-05 the
# base runs Euler too (`SAMPLING`), so this constant and that one agree; it
# stays separate because it is the distills' contract, which a later change
# to the base default must not move.** The history below is as written. A distilled model is
# trained so one Euler step from sigma_i lands at sigma_i+1, so a multistep
# integrator corrects a discretization error that is not the dominant error
# here. That was an argument rather than a measurement, which is why it was a
# probe pair and not a change to the defaults -- until the decision below.
# **Owner decision 2026-08-27: every distilled arm now runs this, and `simple`
# with it.** The note above kept `er_sde` as the default because the Euler
# argument was an argument rather than a measurement, and made euler a probe
# pair instead. The owner's call reverses that: at 4 and 8 evaluations the
# final step covers the largest jump in the schedule, and a sampler that
# re-noises has no step left to recover from it. The two `_euler` probes that
# existed to name the difference were retired the same day, because with the
# defaults moved they no longer named one.
#
# **PDD does not merely prefer this, it requires it.** A fused head IS the
# block's mean velocity and the paper's Algorithm 1 defines an Euler step as
# its consumer; `er_sde` would consume the heads with an update rule they were
# never distilled against. Every PDD graph already carried euler before this
# change.
#
# Applied by `DISTILL_SAMPLING` below rather than by each call site
# remembering, which is how the turbo arms ended up split across two samplers
# in the first place. Named `TURBO_SAMPLER` until 2026-09-26.
DISTILL_SAMPLER = "euler"

#: Sampler and scheduler for any arm carrying a distillation LoRA. The builder
#: applies these whenever one is wired, so a new distilled arm cannot forget
#: and a `sampler_name=` at the call site is only needed to DEVIATE. Same shape
#: as `SOL_END_PERCENT_BY_STEPS`: a value the generator derives from what the
#: graph is, not one a person retypes per graph.
DISTILL_SAMPLING = dict(sampler=DISTILL_SAMPLER, scheduler="simple")

# Parallel Decoding Distillation (alibaba-pai), the acceleration LoRA that is
# not a step distillation. The trajectory stays a 32-point grid; what changes
# is that the final output head is replicated per interval and each sampling
# step decodes a block of four of them as one mean velocity, so 8 transformer
# evaluations cover a 32-step trajectory.
#
# **The block boundaries ARE the plain 8-step shifted schedule.** Not close to
# it -- bit-identical, because `linspace(1, 0, 33)[::4]` is `linspace(1, 0, 9)`
# and the shift is pointwise. So this is the only accelerator here that moves
# nothing but the step count: shift stays at the base 12/3, scheduler stays
# where it is, and `MiniMaxH3SigmaShift` does not budge.
#
# **The published files do not load.** Their keys are diffusers-side with bare
# `lora_down`/`lora_up` suffixes, which no ComfyUI weight adapter matches, so
# all 728 tensors are skipped with a log line and the render comes out as an
# undistilled 8-step pass that looks like the LoRA is bad. These names are the
# CONVERTED files from `bench/convert_pdd_lora.py`, loaded by
# `MiniMaxH3PDDLoRA` -- `LoraLoaderModelOnly` cannot carry them either, because
# two of the three mechanisms are not weight patches.
#
# Strength 1.0 is the vendor's own default and what their published comparison
# clips were rendered at (README, "LoRA weight of 1.0 at both 4 and 8 NFE").
# Unlike the plain LoRA path, 0.0 IS a valid control here: the node falls the
# output heads back to the checkpoint's own rather than merely zeroing a delta.
#: Every node class that loads a LoRA onto the model. ONE list: three copies
#: existed as of 2026-08-26 (two in check_distill_settings.py, one in
#: generate_capture_manifest.py) with nothing red when they diverged, and the
#: manifest's copy was already a class behind -- it recorded `loras: []` for
#: every graph running one of ours.
#:
#: A class-name list is the weaker of the two shapes available. `substrate.py`
#: matches on the VALUE looking like a weight filename instead, which cannot go
#: quietly incomplete when a new loader appears. This list is used where the
#: node's other inputs are needed too, which that approach does not give.
#: `bench/check_distill_settings.py` asserts every node of ours with a
#: `lora_name` input is here, since 2026-09-26, when `MiniMaxH3LoRABranch`
#: was missing and its graph read as a base graph.
LORA_LOADER_CLASSES = ("LoraLoaderModelOnly", "MiniMaxH3TurboLoRA",
                       "MiniMaxH3LoRABranch")

# `PDD_FL2VA_LORA`, `PDD_REF2VA_LORA`, `PDD_STEPS`, `PDD_STRENGTH`, `PDD_SHIFT`,
# and `MiniMaxH3PDDLoRA` were retired with the PDD lane on 2026-11-06
# (`docs/ops/roadmap.md`, "Closed lanes").

# ---- Audio-only refinement after a distilled pass ----------------------------
#: The refine pass's schedule: `steps` run at the tail of a `steps / denoise`
#: long `simple` schedule on Euler, with the video frozen and the audio
#: reopened (`audio_refine.py::MiniMaxH3AudioRefineMask`), on the model from
#: BEFORE the distill LoRA. **Inherited:** these are ComfyUI-H3-AudioRefine's
#: own node defaults (`coderef/ComfyUI-H3-AudioRefine/nodes.py`,
#: `H3AudioRefineSampler`: steps 6, euler, simple, audio_denoise 0.5), which its
#: README shows after a 4-step Turbo pass. Nothing here has tuned them; the
#: first pair is the 2026-09-25 C1 session (`docs/next_steps.md`).
AUDIO_REFINE = dict(steps=6, sampler="euler", scheduler="simple", denoise=0.5,
                    video_mask=0.0, audio_mask=1.0)

#: 1-pass dual-channel audio unfreeze cover defaults (`dual_channel_cover.py`).
#: Stage 1 freezes one channel on the source guide up to `unfreeze_step` while
#: the open channel and video synthesize jointly against `<Audio 1>` + `<d>`;
#: Stage 2 unfreezes at `unfreeze_step` for native stereo finishing.
DUAL_CHANNEL_COVER_DEFAULTS = dict(steps=SAMPLING["steps"], unfreeze_step=10,
                                   length=243, width=1024, height=768)

#: 2-pass 3-audio-ref full-stereo cover defaults (`audio_ref_router.py`,
#: `audio_refine.py`, `audio_freeze.py`, `h3_audio_vae.py`). Pass 1 freezes
#: the isolated source vocal stem for lip-synced kinematics; Pass 2 freezes
#: Pass-1 video (`video_mask=0, audio_mask=1`) and denoises stereo audio from
#: scratch (`denoise=1.0`) against `<Audio 1>` (isolated target vocal timbre,
#: `4.50 s`, `0 -> 100%`), `<Audio 2>` (isolated source vocal melody guide,
#: `8.00 s`, dropped at `40%`), and `<Audio 3>` (persistent instrumental bed,
#: `2.50 s`, `0 -> 100%`) = `15.00 s <= 15.0 s` across `<= 3` clips (`192f = 8.000 s`).
THREE_REF_COVER_DEFAULTS = dict(
    steps=SAMPLING["steps"],
    length=192,
    width=1024,
    height=768,
    ref1_start_s=0.0,
    ref1_dur_s=4.50,
    ref2_start_s=0.0,
    ref2_dur_s=8.00,
    ref3_start_s=0.0,
    ref3_dur_s=2.50,
    split_block=38,
    melody_gain_early=1.0,
    melody_gain_late=1.0,
    timbre_gain_early=1.0,
    timbre_gain_late=1.0,
    melody_end_percent=0.40,
    melody_clean_level=1.0,
    start_percent=0.0,
    end_percent=0.40,
)

#: Steering & attention-router nodes (`MiniMaxH3SteerEncoder`, `MiniMaxH3ReleaseReferences`,
#: `MiniMaxH3QueryRouter`, `MiniMaxH3SpatialQueryRouter`, `MiniMaxH3SelfMaskRouter`)
#: node ids and schema defaults (`steering/midlayer.py`, `release_references.py`, `h3_rules.py`).
MIDLAYER_STEER_NODE = "MiniMaxH3SteerEncoder"
MIDLAYER_STEER_DEFAULTS = dict(_h3_rules().MIDLAYER_STEER_DEFAULTS)
QUERY_ROUTER_NODE = "MiniMaxH3QueryRouter"
SPATIAL_QUERY_ROUTER_NODE = "MiniMaxH3SpatialQueryRouter"
SELF_MASK_ROUTER_NODE = "MiniMaxH3SelfMaskRouter"
RELEASE_REFERENCES_NODE = "MiniMaxH3ReleaseReferences"
RELEASE_REFERENCES_DEFAULTS = dict(_h3_rules().RELEASE_REFERENCES_DEFAULTS)
#: The node that hands on a prompt with edits applied (`edit_guidance.py`); a prompt linked from it is
#: resolved by `workflows/prompts.py::_follow` with `h3_prompt_edit.apply_edits`.
PROMPT_EDIT_NODE = "MiniMaxH3PromptEdit"
#: `MiniMaxH3AutoEditPrompt` (`auto_edit_prompt.py`) passes original text out on slot 0 and
#: produces its `heylook`-rewritten edited prompt on slot 1 at runtime.
AUTO_EDIT_PROMPT_NODE = "MiniMaxH3AutoEditPrompt"
#: `MiniMaxH3EditGuider` stream choices and schema defaults, read from `h3_rules.py`.
EDIT_GUIDANCE_STREAMS = tuple(_h3_rules().EDIT_GUIDANCE_STREAMS)
EDIT_GUIDANCE_DEFAULTS = dict(_h3_rules().EDIT_GUIDANCE_DEFAULTS)

# ---- Masked video-to-video on the song node ----------------------------------
#: The segmenter core's SAM3 nodes take from CheckpointLoaderSimple: Meta's
#: `sam3.1_multiplex.pt` repacked by `bench/convert_sam3_checkpoint.py`, which
#: changes no weight and checks that on readback. From the original rather
#: than a repackage so the conversion is ours (owner, 2026-10-04).
SEGMENTER = "sam3.1_multiplex_fp32.safetensors"
#: `MiniMaxH3SubjectTrack`'s inputs, equal to the node's defaults
#: (`subject_track.py`, which says where each comes from). The node replaced
#: core's tracker chain in the shipped graph on 2026-10-04 (owner: "Lets make
#: that the shipped workflow"): core's tracker spends a cap on every person
#: and splits one subject into several objects across cuts, which had to be
#: selected by typed index (`bench/results/2026-10-04_masked_v2v_band.md`).
#: `corrections` is written at its empty default since 2026-10-06 so that a
#: graph shows the one input a clip with many cuts needs, and a runner can
#: patch it: on the first clip with a crowd the match carried the subject
#: across one cut in six and every other shot took a typed line.
#: `pick` is `most central` since 2026-10-07, the owner's decision on a
#: measured difference: on the lane's crowd clip `largest` and `most central`
#: are different people on all three test windows, `largest` a figure at the
#: frame's edge and `most central` the person meant
#: (`bench/results/2026-10-07_subject_track_under_nudge.md`). It was
#: `largest`; an arm recorded before that date was picked with `largest`.
#: `track_head` is `True` since 2026-10-19 (the owner, C198/C199,
#: `docs/decisions.md`, 2026-10-19, measured on the kitchen lead 751-785
#: mask test; replaces `False` and the capture's un-tracked `sam31_head_tube`
#: fallback; tested on one shot so far).
SUBJECT_TRACK = dict(subject_phrase="person", pick="most central", pick_on="automatic", match="automatic",
                     cuts="automatic", detection_threshold=0.5, max_people=16, head_phrase="head",
                     corrections="", track_head=True)
#: `MiniMaxH3MaskedSource`'s inputs, equal to the node's defaults
#: (`video_mask.py`). `grow_pixels` and `composite` are the owner's choice on
#: the band clip, 2026-10-04: the wider margin "preserved identity better"
#: than one DiT token of canvas, which was the first, reasoned value, and
#: "only what changed" is the composite of the render they called the best.
#: One clip and one seed each; the feather is reasoned and unjudged.
#: `replace` and `paint_out` are at the values that worked: head and hair
#: gave an oversized head on a long-haired original, and painting out was
#: judged worse. `reuse_mask` was here until 2026-10-10 (off since
#: 2026-10-07): the kept-mask store went under the owner's rule that
#: nothing an earlier run made is reused by a key.
#: `motion_reference` and its two settings (2026-10-05) are the shipped render
#: as it was: no motion reference. `subject only` with `motion_vae` off is the
#: masking board's route 1, rendered as an arm before any default moves.
#: `grow_by` (2026-10-08) is the margin as it was, `grow_pixels` on every
#: frame: the node's other choice, a margin taken from the subject's size, is
#: **reasoned**. It has rendered (two runs of one clip on 2026-10-08, and a
#: trial on 2026-10-09, `bench/results/2026-10-09_masked_one_window_why.md`)
#: and has not been judged against the fixed margin as a pair, so no graph
#: ships it.
MASKED_SOURCE = dict(grow_pixels=64, grow_by="a fixed margin", feather_pixels=8, replace="whole subject", paint_out=False,
                     part_phrases="hair, head", part_threshold=0.5, part_margin=8,
                     composite="only what changed", change_threshold=0.05,
                     motion_reference="none", motion_short_edge=384, motion_vae=False,
                     start_from="noise", start_top=0.3, start_blur=16, start_knots=1)
#: **Measured** 2026-10-05 (`bench/results/2026-10-05_masked_v2v_motion_arms.md`):
#: with the subject's own frames as an encoder-only video reference, ref2va
#: carries the original's turn at 12 and 16 steps and loses it at 8 with or
#: without its PDD bake, and fl2va never takes it at any count. 12 is the
#: lowest count seen to carry it, one seed on that ladder. The fl2va PDD8
#: masked graph that was then the default for shots needing no movement from
#: the source was retired on 2026-11-04; every load of the lane is built from
#: `MASKED_JOB_BASE_GRAPH`, which runs this count on the ref2va base.
#: **Judged 2026-10-07, the owner, one pair on one masked window and seed:
#: twelve and sixteen steps look the same, an artifact near five seconds
#: included** (`bench/results/2026-10-07_masked_switch_keep_prompt_verdicts.md`,
#: "Twelve against sixteen steps"). It was set to the base count for a few
#: hours that evening, before the pair had been watched, and set back on that
#: verdict. So twelve is no longer only the lowest count seen to carry the
#: movement: it is the count a sixteen-step render was not told apart from.
MASKED_MOTION_STEPS = 12
#: The Masked Source as the ref2va motion graph ships it: the subject's own
#: frames on grey as the encoder-only motion reference (the masking board's
#: route 1, measured above), every other value `MASKED_SOURCE`'s.
MASKED_MOTION_SOURCE = dict(MASKED_SOURCE, motion_reference="subject only")
#: `MiniMaxH3MaskedPrompt` (`masked_prompt.py`), which writes the masked
#: graphs' prompt from these choices and from the Masked Source wired into
#: it. Equal to the node's defaults: a reference still of anybody (`subject`
#: is the user's own words for who it shows), who is the voice on the track, with what the still provides read off the Masked
#: Source's `replace`. **Reasoned**: a shipped graph holds a placeholder
#: still, so its text cannot assume a man or a woman. **Measured** once,
#: 2026-10-06 (`bench/results/2026-10-06_masked_v2v_person_text.md`): on the
#: motion graph "a person" carried the band clip's turn and started it later
#: than "man" at the same seed, so a user sets `subject` to match their
#: still. The sentences and what each has rendered on are in
#: `masked_prompt_text.py`.
MASKED_PROMPT_NODE = "MiniMaxH3MaskedPrompt"
#: The Sapiens2 route to a part of the subject (`sapiens2_parts.py`): the
#: loader's two folders under `models/sapiens2/`, and `MiniMaxH3SubjectParts`
#: at its own defaults, which tick hair and face-and-neck, the region the
#: Masked Source's `head and hair` asks SAM 3 for. No matting model: the
#: Masked Source reads the `parts` mask, not the matte, so loading one would
#: cost a pass per frame for nothing. **Measured** on one shot of one clip
#: (`bench/results/2026-10-05_sapiens2_first_frame.md`): hair found on every
#: frame, where the SAM phrase landed on a neighbour on a few.
SAPIENS2 = dict(segmentation="facebook_sapiens2-seg-1b", matting="none")
SUBJECT_PARTS = dict(hair=True, face_and_neck=True, upper_clothing=False, lower_clothing=False,
                     hands=False, mouth=False, other_classes="", crop_margin=32, subject_margin=8,
                     matte_reach=8, hold_missing=True)
#: The Sapiens2 pose model, the one that names 308 points a frame: its folder
#: name in the owner's model store. `bench/pose_along_shot.py` is told where
#: that store is; nothing here knows a path. **Inherited**: the folder the
#: first run loaded (`bench/results/2026-10-11_sapiens2_pose_first_frames.md`).
POSE_MODEL = "facebook_sapiens2-pose-1b"
#: How far the figures read off those points (`bench/_lib/face_points.py`)
#: are trusted. Every line is a STARTING VALUE from one or two clips of one
#: video: a tool prints the clip's own figures beside it and says when they
#: sit elsewhere, and none of these is a rule for another video.
#: `eyes_shut_under`, `eyes_open_over`: the two ends of the eye opening that
#: a person looking at every frame agreed with. Between them the figure is not
#: readable: smiling, blurred eyes and open ones read alike. **Measured** by
#: eye on one close-up, a face far larger than most in a shot (same record).
#: `lip_score_at_least`: under it the lip gap jumped or wandered on a steady
#: mouth. **Measured** on that close-up. It does not make the lip gap an
#: opening: a shut mouth scored near one and read a third open.
#: `lid_gap_px_to_draw`: under it the lash lines are too close on the canvas
#: for a mark to be drawn from them. **Reasoned**: between the median of the
#: one shot whose marks carried and those of shots whose lids are under a
#: pixel apart (the tables under `data/2026-10-11_sapiens2_pose_consecutive/`).
#: `eye_ring_score_at_least`: under it an iris or a pupil ring is not drawn
#: (`bench/draw_face_points.py`), taken at the median over the ring's points.
#: **Reasoned**, from one shot (the second subject's short kitchen shot,
#: source frames 1039 to 1060): the pupil points scored 0.20 to 0.28 a frame
#: and lay hundreds of pixels off her face, the iris points scored 0.93 to
#: 0.96 and lay on her eyes, and the line is put between. Meta's own demo
#: drops a point under 0.3 (`coderef/sapiens2`, `pose_render_utils.py`,
#: `kpt_thr`), which sits at the top of the bad group on that shot and was
#: not taken.
POSE_READING = dict(eyes_shut_under=0.020, eyes_open_over=0.045, lip_score_at_least=0.8, lid_gap_px_to_draw=1.6,
                    eye_ring_score_at_least=0.5)
#: The eye marks `bench/draw_lid_marks.py` draws on a body-model video: each
#: eye's outline is grown about its own centre by `face_px` over the shot's
#: median face height, so a frontal face's marks come out one size whatever
#: the face's. **Measured** on the one shot whose marks carried
#: (`bench/results/2026-10-11_kitchen_shot_lid_marks_on_the_body_model.md`);
#: a starting value. A rule by the marks' own width was tried first and
#: failed on a face in profile, whose far eye is narrow.
LID_MARKS = dict(face_px=318.0, fill=(255, 255, 255), edge=(0, 0, 0))
#: The face lines `bench/draw_face_points.py` draws on a body-model video, at
#: the face's true size: a line is the shot's median face height over
#: `face_over_width` wide and never under `least_px`, with a black edge of
#: `edge_px` on each side. **Reasoned**, and a starting value: no render has
#: been made with these lines. The width is the lead's brief for a first
#: drawing (a line that scales with the face); `least_px` is where a line
#: stops leaving any white the tool can read back; the colours are the lid
#: marks'. The tool and its check are in progress when this is committed.
FACE_POINTS = dict(face_over_width=60.0, least_px=1.0, edge_px=0.5, line=(255, 255, 255), edge=(0, 0, 0))
#: The parts graph's Masked Source and prompt: the region is the part node's
#: mask, and since that can be any part, the prompt node is told what the
#: still provides (`masked_prompt_text.resolve_gives` refuses to guess).
MASKED_PARTS_SOURCE = dict(MASKED_SOURCE, replace="the wired parts")
MASKED_PARTS_PROMPT = dict(subject="person", voice="the main voice on the track",
                           picture_gives="the head and hair", add_to_shot="")
MASKED_PROMPT = dict(subject="person", voice="the main voice on the track",
                     picture_gives="what the Masked Source replaces", add_to_shot="")
#: The head and upper body on the ref2va motion graph: the part node's hair,
#: face and neck, upper clothing and hands as the region, the legs kept from
#: the source, the subject's own frames as the motion reference, and the
#: prompt node told the still gives the head and upper body. **Measured**,
#: by the owner's eye on playback: the one arm called solid on a window of a
#: fourth clip at both window lengths, and better at a smaller margin on a
#: fifth where the subject is small
#: (`bench/results/2026-10-06_masked_v2v_body_window_arms.md`). One seed
#: each. The same region on the fast chain was called broken there, which is
#: why no fast graph ticks these parts. `grow_pixels` stays the Masked
#: Source's default: the margin that held on a close subject.
MASKED_UPPER_PARTS = dict(SUBJECT_PARTS, upper_clothing=True, hands=True)
MASKED_UPPER_SOURCE = dict(MASKED_MOTION_SOURCE, replace="the wired parts")
MASKED_UPPER_PROMPT = dict(subject="person", voice="the main voice on the track",
                           picture_gives="the head and upper body", add_to_shot="")

# ---- A masked job: several subjects, a preview first -------------------------
# What `workflows/masked_job_graph.py` writes into a job's graphs where the
# value is the job's and not the shipped masked row's. A job is one clip with
# any number of subjects, run as a no-sampling preview, then one load per
# subject per shot (the masking board, `guide-order-of-operations-masked-job`).
# `bench/check_masked_job.py` holds each dict that says it equals a node's
# defaults to that node's schema.
#: The loader that reads a file by its path. A job's source is the every-frame
#: 24 fps copy of the clip, which lives outside ComfyUI's input folder, and
#: its saved masks live under `data/`. **Inherited** from
#: `bench/patch_render_window.py` (`LOADER`), 2026-10-08.
MASKED_JOB_LOADER = "VHS_LoadVideoFFmpegPath"
#: The loader's rate for a job: the file's own. The copy is already at the
#: model's rate with no frame dropped, and a forced rate drops or repeats
#: frames of a file that is not. **Measured** on one clip, 2026-10-08
#: (`docs/core/h3_references.md`, the note dated 2026-10-10 under the loader's
#: rate table).
MASKED_JOB_FORCE_RATE = 0.0
#: How far before a frame, in frames, a loader is asked to start so that the
#: frame is the first it yields. **Inherited** from
#: `bench/patch_render_window.py` (`SEEK_BACK`), which gives it as reasoned (a
#: time between two frames cannot land one off) and measured once on
#: 2026-10-08. `masked_job_graph.seek` is the one place it is used.
MASKED_JOB_SEEK_BACK = 0.4
#: `MiniMaxH3SAM31Corrections`, every correction on, equal to the node's
#: defaults, between the SAM loader and everything that takes the segmenter.
#: The image range and the text activation: **measured** on one stretch of one
#: clip, a first read (`bench/results/2026-10-10_sam31_corrections_on_one_stretch.md`).
#: `memory_selection`: **measured** on three `fun` scenes and a group dance with
#: SAM 3.1, 2026-10-17, no arm worse with it on
#: (`data/2026-10-17_sam_memory_selection/`), and on at the owner's word that day
#: (`docs/decisions.md`). A preview job turns it off only with a person's
#: reason (`sam_memory_selection` in the job block, `masked_job_graph.check_job`).
MASKED_JOB_SAM_CORRECTIONS = dict(correct_image_range=True, correct_text_activation=True, memory_selection=True)
#: The part node in a job's preview: `SUBJECT_PARTS` with the node's own fill
#: of a doubted frame off. **Reasoned**: the capture offers that fill itself
#: and grades it against the class map (`bench/capture_masked_run.py`,
#: `grade_holds`), and a part filled before the capture reads it cannot be
#: graded. The ticks are a subject's own when the job names them.
MASKED_JOB_PARTS = dict(SUBJECT_PARTS, hold_missing=False)
#: The body model a job's pose pass loads, from `models/detection/`: the
#: release the pose check runs against Meta's reference
#: (`bench/check_body_pose.py`).
MASKED_JOB_BODY_MODEL = "sam_3d_body_dinov3.safetensors"
#: `MiniMaxH3SubjectBoxes` in a job. `margin` is **inherited** from the
#: session builder every render of 2026-10-10 came from; nothing has judged it
#: against the node's own default. `smallest_mask` equals the node's default
#: (`subject_boxes.SMALLEST_MASK_PX`, which has its provenance).
MASKED_JOB_BOXES = dict(margin=16, smallest_mask=2048)
#: `MiniMaxH3BodyPose` in a job, equal to the node's defaults. `subject`,
#: `first_source_frame` and `table_prefix` come from the job file, and the
#: graph wires the subject's own track to `subject_mask`, so that a box
#: holding two people poses the one tracked. Wired, the node gives the model
#: its mask prompt (**inherited**: Meta's estimator and ComfyUI's own node
#: both do when a track exists) and shows it the person alone (**measured**
#: on one shot, and ours: `body_pose.py`, the module's note on
#: `subject_mask`).
MASKED_JOB_BODY_POSE = dict(hand_refinement=True, camera="image diagonal", fov_degrees=55.0, batch_size=64)
#: The mesh a job's preview draws for each subject: the plain lit body, at the
#: canvas's width and height, which the graph adds. `marked` is committed and
#: had not been rendered when this was written (`docs/masked_v2v/state_signals.md`,
#: "How a signal reaches the model").
MASKED_JOB_MESH = dict(style="mesh", size="width and height")
#: How a job's preview saves a mask or a class map: lossless, no chroma step,
#: so a class index survives as a grey level. **Inherited** from the session
#: builder of 2026-10-10; `bench/capture_masked_run.py files` reads exactly
#: these files.
MASKED_JOB_LOSSLESS = dict(format="video/ffv1-mkv", level="3", coder="1", context="1", gop_size=1,
                           slices="16", slicecrc="1", pix_fmt="bgra", loop_count=0, save_metadata=False,
                           pingpong=False, save_output=True)
#: How a job's preview saves a picture meant for a person to look at (the
#: mesh). **Inherited** from the same builder.
MASKED_JOB_PICTURE = dict(format="video/h264-mp4", pix_fmt="yuv420p", crf=14, loop_count=0,
                          save_metadata=False, trim_to_audio=False, pingpong=False, save_output=True)
#: The shipped graph a job's loads start from, under `workflows/`: the generator's own output for the masked
#: upper-body row on ref2va. A load takes its model, sampler, steps, shift, attention and reference still from
#: that file as it stands, so a default moved in the generator moves a job's loads at the next rebuild.
#: **Measured** 2026-10-10: the graph every render of that day and the 2026-10-08 final were patched from
#: differs from this file in seven inputs and no node, and each of the seven is a value below or a value of
#: the job file.
MASKED_JOB_BASE_GRAPH = "h3_video_to_video_masked_upper_song_ref2va_motion_api.json"
#: The frames a later window keeps from the one before, in a job. **Inherited** from the 2026-10-08 final and
#: every render of 2026-10-10; the shipped row keeps fewer. What the kept frames do to a window is argued in
#: `docs/masked_v2v/window_context.md`.
MASKED_JOB_CONTEXT = 90
#: How clean a load that continues another is shown the frames it keeps (the song node's `context_noise`),
#: set by default only when a load has a `continue_from`. A load of several chained windows takes a value of its
#: own for its inner windows on a person's word (`shot_to_load job --context-noise`), and this is not its default:
#: the lead's ruling of 2026-10-15, until a render of such a load says more (`docs/masked_v2v/window_context.md`). **Measured** on one stretch of one clip, one seed
#: (`docs/masked_v2v/window_context.md`, "Results, dated"; the records are `data/2026-10-10_fun_pose/kitchen_cn_*`):
#: at this level a continuation followed its motion video through a head turn that the same continuation
#: with clean kept frames did not make. A lower level was still to be read when this was written and may
#: move it. One clip: a starting value for another, which a load's own `context_noise` replaces.
MASKED_JOB_CONTEXT_NOISE = 0.8
#: Sol-Attn's sink in this lane. **Decided** by the owner, 2026-10-10, for the masked lane; the node's own
#: default is another decision of theirs, on generated dialogue audio (2026-10-02), and is not moved by this.
#: `bench/results/2026-10-10_kept_frames_against_the_mesh.md` has the two sinks side by side on two shots.
MASKED_JOB_SOL_SINK = "exact_kv_and_rows"
#: The Masked Source's choices a load sets by name. A body mesh saved by the preview is a video the builder
#: wires. A motion video goes in at the canvas's short edge, which the
#: graph works out: the vendor rule for a reference video (`docs/core/h3_references.md`, "Video references"),
#: adopted and not shown to be a gain (the node's own default, `video_mask.MOTION_SHORT_EDGE`, is smaller). A
#: load's own `motion_edge` replaces it.
MASKED_JOB_MOTION = dict(none="none", wired="a video I wire")
#: A band left open under a head-and-hair part, for a still whose hair falls past the original's jaw
#: (`bench/masked_job.py::hair_band`; a load asks for it with `hair_band`, a share of the part's height, and
#: there is no default: a load that does not ask has none). The fault it answers: below the part every cell is
#: a keep-out's to give back to the source, and the clothing mask's pieces change frame to frame, so the
#: region's lower edge moved and the drawn hair was cut where it moved (the long kitchen shot, source frames
#: 693 to 703, on playback). `cuts`: the keep-out the band is taken out of, by its label in a load's `others`.
#: `wider`: how far the band reaches past the part's box on each side: "margin", the load's own margin in px
#: (`margin`, what the region reaches past the part). **Measured**, 2026-10-14: as 0.1 of the box's width, on
#: second_hfp_0484b the clothes keep-out handed back a column of margin cells at each shoulder beside the neck, just
#: outside the band and inside the 64 px margin, where the new long hair falls; the owner saw her hair come and go
#: there (frame 488). With the band the margin's width each side, no clothes cell beside her head was handed back on
#: 484b (516 before) and 362 on 0604_b (7436), and nothing new was drawn over a held thing, the hands or the other
#: subject on either (internal/claude/2026-10-14_mrdrill_hair_read.md). A share of the width stays allowed (a number).
#: `smooth_frames`: the box is the median of the boxes this many frames either side, so the band's edge does
#: not move with one frame's mask. `most`: the deepest band a load may ask for, in part heights.
#: **Reasoned**, `cuts`, `smooth_frames` and `most` (and `wider` until 2026-10-14): the lead's design of 2026-10-12, built that day. No render had been made with a
#: band when this was written, and none of these was measured on one; the first face-and-hair load that
#: carries a band is read by a session that did not build it.
#: `starts`: where the band begins, "top" (the part box's top: the cut keep-out is emptied beside the head as well
#: as under it) or "bottom" (under the part only, as built on 2026-10-12). **Measured** "top", 2026-10-14: on
#: second_hf_0604_b (604-948) the clothes keep-out's track had a strip down the original woman's hair edge, and
#: the cells it touched were handed back to the source beside her head on 90 frames, stepping every latent step
#: (internal/claude/2026-10-14_mrtwo_scripts/hair_0604/findings.md); a band from the box's bottom never reaches
#: there. What "top" did to that load's planned region is in the commit that set it.
MASKED_JOB_HAIR_BAND = dict(cuts="clothes", wider="margin", smooth_frames=4, most=2.0, starts="top")
#: THE STRANGERS KEEP-OUT (`bench/strangers.py`): every person the part model (`SAPIENS2["segmentation"]`) finds on
#: the whole frame, less each of the preview's subjects' tracks grown by `grow_px`; and a load whose plan names it
#: has its part held to its own subject's track grown by the same (`bench/shot_to_load.py`). The grow is there
#: because the part model reaches past the tracker's edge on the subject's own body. **Measured** 8 px as a
#: starting value, 2026-10-14, on two close groups (the lead's 3167-3213 and 3240-3276; read in
#: internal/claude/2026-10-14_mrdrill_stranger_read.md), against 0, 4 and 16: at 8 the region took back 812 of
#: 7546 cells on 3167 and 293 of 4464 on 3240, with fewer frames holding an enclosed hole than at 0, and on 3240
#: every hole left there is there with no keep-out at all. (That no cell of her part inside her track is lost is
#: so by the rule, a cell holding her part is never given back, not a measure.) Faces about 109 px tall on 3167;
#: a face of another size may want another.
#: `hold_frames`: how far an empty frame of a track is held to the nearest frame with one (`strangers.held_track`).
#: **Reasoned** 4, one latent step of the video model: a tracker that drops its subject for a step is holding the
#: same person; a track empty for longer is a subject who left, and holding them there would keep a newcomer to that
#: spot out of the strangers file (a blind reader, 2026-10-14). Nothing measured it; the records list every frame held
#: and every frame left empty. The same reach holds another person's detection to the frames either side
#: (`strangers.held_others`, 2026-10-23), by the same reasoning: a detector that drops a person for a step is still
#: looking at them.
#: `subject_share`: a person SAM 3.1 found on a frame (the preview's people file, `strangers.py people`) with more than
#: this share of its pixels on a subject's track is that subject; every other is another person, and a piece touching a
#: subject is a stranger only where it lies on one (the owner's rule, 2026-10-23). **Inherited** 0.5 from
#: `subject_track.ON_OTHERS`, the tracker's own line for a detection another tracker holds, measured there on 2026-10-10
#: (one person held by two trackers lay 1.000 on the other's mask; two people, heads close and one passing behind the
#: other, never more than 0.039).
MASKED_STRANGERS = dict(grow_px=8, hold_frames=4, subject_share=0.5)
#: A look's `hairline` room (`bench/look_rooms.py`): for a subject whose hair is kept and whose region is the face,
#: his hair over his face and a band of his hair at the hairline, regenerated, so the region's edge sits in his curls
#: and holds still. `hold_frames`: a pixel is in the room on a frame when the class map has it so on any frame this
#: many either side. `band_px`: how far into his hair from Face_Neck the band reaches, in px of the canvas.
#: **Measured** both, 2026-10-14, on third_fp_1222b's masks (the region re-made as the node makes one, zoomed 2x as
#: the remake would be; internal/claude/2026-10-14_mrpre/figures/hairline_ab_1222b_zoomed2x.json): his hair switching
#: between regenerated and kept fell from 263 cells on 24 frames (his part alone) to 46 on 14, with 4 notch cells
#: against 37, at the cost of the region reaching 42-54 px above his hairline instead of 16-26; a 24 px band gave 33
#: on 13. Ruled by the lead that day (arm A, 16 px). One shot, one face of about 58 px: a starting value for others.
LOOK_HAIRLINE = dict(hold_frames=4, band_px=16)
#: What the text encoder is shown of a load's still: the video model's own copy, not a smaller one of its
#: own. **Decided** by the owner, 2026-10-08, for the reference stills of this lane (the largest size, enlarged
#: to it, one copy for both models); the 2026-10-08 final and every render of 2026-10-10 ran so. The shipped
#: row gives the encoder its own copy (`REF_QWEN_SHORT_EDGE`), and is not moved by this.
MASKED_JOB_STILL_VIEW = "shared"
#: The song node's encode for a job's render. **Inherited** from the session builder of 2026-10-10, which
#: took it from `bench/patch_render_window.py` (`PATCH_CRF`): a pass is encoded again at delivery.
MASKED_JOB_CRF = 12
#: The capture's word for a region's edge against the Masked Source's (`bench/capture_masked_run.py --plan`,
#: `edge=`): a loads file is written in the capture's words.
MASKED_JOB_EDGE = dict(cells="latent cells", tokens="whole tokens")
#: What a load's job file is given in its `defaults` when a tool writes the file (`bench/shot_to_load.py`), so the
#: file stands alone and no load types them. **Inherited**, every one, from the job files of the loads of
#: 2026-10-12 and 2026-10-13, where each was typed into every file with this value; none was measured for this
#: list, and a load's own key replaces any of them. The seed a job file is given is `SEED`.
MASKED_LOAD_DEFAULTS = dict(carried="held", motion="mesh", feather=8, edge="cells", motion_edge=768)
#: The margin of a part load, by what is replaced (the plan's region for the subject). **Inherited** the same
#: way: the value on every face load and on every face-and-hair load of those two days. There is none for
#: `whole`: that tool makes no whole-person load.
MASKED_LOAD_MARGIN = {"face": 16, "face and hair": 64}
#: The composite every load is built with (`workflows/masked_job_graph.py`), in place of the Masked Source's own
#: default ("only what changed"). **The owner's decision, 2026-10-16** ("The simplification wins. Make sure this never
#: happens again"), after a code trace (`internal/gemini/2026-10-16_holes_trace.md`) found "only what changed" restored
#: 19% of the mom's regenerated pixels to the source on second_hfp_0014d, as holes stepping every 4 frames, and the
#: one-knob trial second_hfp_0014f. A load may still name another, and its build record says so.
MASKED_LOAD_COMPOSITE = "whole region"
#: The part model's parts (`sapiens2_parts.PARTS`) no part is read with the largest-piece rule on: a load whose part holds
#: any of their classes on any frame is refused, at the job (`bench/shot_to_load.py`) and at the capture
#: (`bench/capture_masked_run.py refuse_pieces_on_a_head`, on the class map). **The owner's decision, 2026-10-16**
#: (docs/decisions.md, e6993b5e: "make sure this never happens again"). **Measured**: the rule dropped pieces of the
#: mom's face and hair on 146 of 154 frames of second_hfp_0014d (`internal/gemini/2026-10-16_holes_trace.md`) and of the
#: lead's face on 180 of 362 frames of lead_fp_0613c, up to 9333 px on 772 (the lead, mrtony). OPEN: the case the rule was
#: set for, enclosed holes where scraps of her part on an arm, grown by the margin, wrap a cell of her own shoulder
#: (3262-3265, mrtwo, 2026-10-14), is to be met by closing a hole the region encloses, never by dropping a piece; not built.
NO_PIECES_ON = ("hair", "face_and_neck")
#: The canvas a job is made on when a tool writes its file. **Inherited**: every job file of this lane since
#: 2026-10-10 names it; `docs/core/h3_resolutions.md` lists it (its 4:3 row).
MASKED_JOB_CANVAS = (1024, 768)

# ---- FlashGen and FastH3, retired 2026-11-04 ----------------------------------
# The FastH3 8-step V2 constants (`FASTH3_*`, the template and the contract),
# the FlashGen 4-step LoRA files and their sampling (`FLASHGEN_*`,
# `SOL_DISTILL_LORA_FILES`), and every step switch with either as a pass
# (`STEP_SWITCH_PASS1_SIGMAS`, `STEP_SWITCH_PASS2_SIGMAS`, `STEP_SWITCH_REV`,
# `STEP_SWITCH_FASTH3`, and `STEP_SWITCH_PAIRS` below) were retired with their
# graphs on 2026-11-04, by the owner's word that no fast or turbo distill is
# in use (`docs/ops/roadmap.md`, "Closed lanes"). They are in git before that
# commit. The model files stay on disk.

#: The node that applies a LoRA at the call instead of merging it (`lora_branch.py`).
LORA_BRANCH_NODE = "MiniMaxH3LoRABranch"

#: `MiniMaxH3LoRABranch.first_step_mean_scale` on every graph's distill LoRA
#: (node 18). 1.0 is the node's default and installs nothing; it is written
#: into each graph so the graph says what it does and a runner patch
#: (`bench/run_graph_arms.py --set <arm>:18.first_step_mean_scale=...`) or the app
#: can reach it. **Not judged.** The value its source uses is 0.25
#: (ComfyUI-MAINodes' experimental branch, `dials/turbo_unclamp.py`); the one
#: matched render of 1.0 against 0.25 here is
#: data/results/2026-12-15_first_step_mean_scale/ (untracked, four seeds).
#: Change this one number to move every graph, after the owner has looked.
LORA_FIRST_STEP_MEAN_SCALE = 1.0

# `PDD8_SIGMAS` and `STEP_SWITCH_BASE`, PDD8 cut at a handoff and the
# undistilled base finishing on Euler (`docs/ops/open_experiments.md` #37), were
# retired on 2026-11-04 with the step-switch graphs, when PDD was retired
# from primary use. They are in git before that commit.

#: Pika H3 Flex Early Access 6-step LCM LoRAs (`docs/research/2026-11-04_pika_h3_flex_weights_and_loras.md`,
#: `docs/research/2026-11-04_pika_h3_flex_plan.md`).
#: **Inherited** from `fl2va/manifest.json`, `ref2va/manifest.json`, `comfy/README.md`,
#: and `coderef/Pika-H3-Flex/src/pika_h3/core/schedules.py`: rank-128 PEFT LoRAs
#: over 312 linear modules across all 52 blocks (50 DiT blocks plus 2 token-refiner
#: blocks; `lora_alpha == r == 128`, unit scale `alpha / r = 1.0`, zero `adaln_single`
#: keys), fused into 208 ComfyUI `diffusion_model.*` modules (`attn.qkv_proj` at rank 384,
#: `attn.out_proj`, `mlp.fc1`, `mlp.fc2` at rank 128).
#: - `pika_h3_flex_{fl2va,ref2va}_comfy_bf16.safetensors`: Pika's own `comfy/loras/`
#:   files (**Inherited**).
#: - `pika_h3_flex_{fl2va,ref2va}_svd{995,99}_bf16.safetensors`: per-component FP64
#:   QR-SVD truncations (`to_q`, `to_k`, `to_v`, `to_out.0`, `ff.net.0.proj`, `ff.net.2`)
#:   before `qkv_proj` fusion, built by `bench/convert_pika_lora.py` (**Measured**).
#: - `pika_h3_flex_{fl2va_v1_avg_rank_56,ref2va_v1_avg_rank_55}_bf16.safetensors`:
#:   Kijai's post-fusion dynamic-resize controls (**Inherited**).
PIKA_FL2VA_LORA = "h3/pika_h3_flex_fl2va_comfy_bf16.safetensors"
PIKA_REF2VA_LORA = "h3/pika_h3_flex_ref2va_comfy_bf16.safetensors"
PIKA_FL2VA_SVD995_LORA = "h3/pika_h3_flex_fl2va_svd995_bf16.safetensors"
PIKA_REF2VA_SVD995_LORA = "h3/pika_h3_flex_ref2va_svd995_bf16.safetensors"
PIKA_FL2VA_SVD99_LORA = "h3/pika_h3_flex_fl2va_svd99_bf16.safetensors"
PIKA_REF2VA_SVD99_LORA = "h3/pika_h3_flex_ref2va_svd99_bf16.safetensors"
PIKA_FL2VA_KIJAI_LORA = "h3/pika_h3_flex_fl2va_v1_avg_rank_56_bf16.safetensors"
PIKA_REF2VA_KIJAI_LORA = "h3/pika_h3_flex_ref2va_v1_avg_rank_55_bf16.safetensors"
#: **Inherited** (`fl2va/manifest.json`, `ref2va/manifest.json`, `comfy/README.md`):
#: strength 1.0, 6 steps, `lcm` sampler, and unshifted knots `[1000, 750, 500, 250, 100, 40, 0]`
#: passed through `time_shift(t, 12.0)` (`12 * u / (1 + 11 * u)` where `u = k / 1000`),
#: while ComfyUI core shifts the audio stream from the model's `shift=12` to `audio_shift=3`
#: automatically (`comfy/ldm/minimax/model.py:time_shift_sigma`).
PIKA_STRENGTH = 1.0
PIKA_STEPS = 6
PIKA_SAMPLER = "lcm"
PIKA_CONTRACT_KNOTS = (1000, 750, 500, 250, 100, 40, 0)
PIKA_MANUAL_SIGMAS = ", ".join(
    "1.0" if k == 1000 else "0.0" if k == 0 else
    f"{12.0 * (k / 1000.0) / (1.0 + 11.0 * (k / 1000.0)):.6f}".rstrip("0").rstrip(".")
    for k in PIKA_CONTRACT_KNOTS
)
assert PIKA_MANUAL_SIGMAS == "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
#: H3 Studio's 2-step Pika scout preview: the first Pika step, then straight to 0. No shipped
#: graph uses it; the Studio writes it into a Pika graph's `ManualSigmas` for a quick look.
PIKA_SCOUT_SIGMAS = ", ".join([*PIKA_MANUAL_SIGMAS.split(", ")[:2], "0.0"])
assert PIKA_SCOUT_SIGMAS == "1.0, 0.972973, 0.0"
#: How `MiniMaxH3AppendRefImage` sizes a still on a Pika H3 Flex ref2va video graph:
#: `max` at `dit_short_edge = h3_rules.REF_DIT_SHORT_EDGE = 1024` with `allow_upscale = True`
#: (`PIKA_REF_UPSCALE`). Switched from `"tiered"` (which enlarged to 2048 on 768p canvases,
#: adding +5.5k..+9.7k DiT ref tokens) on 2026-12-08 after 1-seed live timing showed
#: 1.36x-1.60x faster sampling at 1024 across two high-res portraits (90f Pika); keeping
#: `allow_upscale = True` at 1024 preserves Pika's small-still enlargement to Pika's own lower
#: tier (`1024`, `reference_geometry.py::tier_short_edge`). Single-frame Pika edits keep `match`.
PIKA_REF_SIZE_POLICY = "max"
PIKA_REF_UPSCALE = True

#: MiniMax-H3-Image, MiniMax's own still-image model (released 2026-11-11):
#: text to image and edits of one or more pictures on one checkpoint, six
#: steps, no guidance. `docs/image/h3_image.md` is the page; the record of what the
#: files hold is `bench/results/2026-11-11_h3_image_weights.md`.
#:
#: - `H3_IMAGE_UNET` is Comfy-Org's int8 file. **Measured 2026-11-11**
#:   (`bench/measure_h3_image_weights.py`): its int8 codes are what
#:   comfy-kitchen's own quantizer gives from the release's weights, and every
#:   tensor it does not quantize is the release's bytes, the AdaLN table aside.
#: - `H3_IMAGE_UNET_BF16` is the name of the release written whole by
#:   `bench/convert_h3_image_dit.py`: nothing quantized, nothing pruned, the
#:   reference arm. The file was written, rendered and removed on 2026-11-11
#:   (owner); no graph loads it, and the tool writes it again from the release.
#: - `H3_IMAGE_VAE` is Comfy-Org's fp16 copy of the release's fp32 VAE, a plain
#:   cast (same record); `H3_IMAGE_VAE_FP32` is the release's own file.
#: - The text encoder is H3's, unchanged. **Owner decision 2026-11-13:** these
#:   graphs load it unquantized (`H3_IMAGE_ENCODER`, the bf16 file); since 2026-11-14 every other graph
#:   does too (`MODELS["clip"]`, owner). What is on record is
#:   H3 video's: the int8 file's error sits mostly on picture tokens, and on
#:   the int8 video DiT it moved the prediction no more than matched noise
#:   (`docs/decisions/2026-09-25_to_2026-09-29.md`,
#:   `docs/ops/open_experiments.md` item 47). Nothing has measured it on
#:   this model.
#: - `H3_IMAGE_MANUAL_SIGMAS` is **inherited** from the release's
#:   `pdd_config.json` (the same grid is in both files' metadata). The six
#:   output heads were distilled one per interval of this grid, so the graphs
#:   hand it to the sampler as written instead of asking a scheduler for six
#:   steps: core's `simple` scheduler lands near the grid, not on it.
#: - `H3_IMAGE_ASPECTS` is **inherited**: the ten ratios the vendor's
#:   text-to-image prompt may choose
#:   (`vendor_guides/h3_image/prompt/t2i/request_params.json`).
#: - `H3_IMAGE_MEGAPIXELS` is **inherited** from the model card: the model
#:   works from about 4 to 20 megapixels and is best near 16.
#:   `h3_image_size` is the vendor's rule for turning a ratio into a size
#:   (`size_for` in the release's `examples/context_ir.py`).
H3_IMAGE_UNET = "minimax_h3_image_pruned_int8_convrot.safetensors"
H3_IMAGE_UNET_BF16 = "minimax_h3_image_bf16.safetensors"
H3_IMAGE_ENCODER = ENCODER_BF16
#: How an edit's pictures are prepared (`reference_encode.py::MiniMaxH3EncodeImageReferences`).
#: **Inherited** from the release's two servers, sglang and vllm-omni, which agree
#: (`docs/image/h3_image.md`, "Edit references, point by point"): a picture already inside
#: the size bounds is cropped to the grid, not resampled, and its latent is drawn from the
#: render's seed and rounded to fp16. Owner decision 2026-11-13: the edit graphs follow the
#: servers here, where core's node resamples and draws at a fixed seed. These are also the
#: node's own defaults; the graphs write them out so a graph says what it runs.
H3_IMAGE_REFERENCES = {"in_bounds_align": "crop_32", "reference_latent": "release"}
H3_IMAGE_VAE = "minimax_h3_image_vae_fp16.safetensors"
H3_IMAGE_VAE_FP32 = "minimax_h3_image_vae_fp32.safetensors"

#: The still-image VAE every image graph loads (MiniMax-H3-Image and Pika one-frame): the
#: release's own fp32 VAE, its 16-head decoder with the H3 encoder and `quant_conv`.
#: **Owner decision 2026-12-12**, replacing P-H3-Image's int8 32-head decoder
#: (`p-h3-image_vae_int8_convrot.safetensors`, the owner's pick of 2026-11-14). The
#: encoders are bit-identical, so reference latents and the DiT trajectory are unchanged and
#: the switch is a pure decoder swap. What the 2026-11-14 comparison saw between the two
#: decoders on real latents (the release's crisper with fine grain, P-H3's softer) is in
#: `docs/research/image/2026-11-14_h3_image_vae_inspection.md` section 9; no new measurement
#: backs this switch.
IMAGE_GRAPH_VAE = H3_IMAGE_VAE_FP32
H3_IMAGE_SAMPLER = "euler"
H3_IMAGE_MANUAL_SIGMAS = ("1.0, 0.9675236940383911, 0.8875485062599182, 0.75, "
                          "0.5327739119529724, 0.23200887441635132, 0.0")
H3_IMAGE_ASPECTS = ("1:1", "5:4", "4:3", "3:2", "16:9", "21:9", "4:5", "3:4", "2:3", "9:16")
H3_IMAGE_ASPECT_OF_PICTURE = "same as the picture"
H3_IMAGE_MEGAPIXELS = 16.0
#: The size a MiniMax-H3-Image graph DELIVERS: the DiT generates at `H3_IMAGE_MEGAPIXELS` and the decode is
#: shrunk to this with Lanczos (`MiniMaxH3ImageSize.generate_megapixels` / `megapixels`,
#: `MiniMaxH3ImageDownscale`). **Owner decision 2026-11-14**, on a test of 14 cases (6 t2i, 8 edits) generated at
#: 16 MP and shrunk against generated at the delivered size (`data/size_test_2026-11-14/`,
#: `docs/research/image/2026-11-14_h3_image_generate_big_deliver_small.md`): no difference at phone width,
#: clearly better from 16 MP on a desktop, fewer content slips (misspelled plaques, an extra object), at the time a
#: 16 MP render already took and a quarter of its PNG size.
H3_IMAGE_DELIVER_MEGAPIXELS = 4.0
H3_IMAGE_MEGAPIXELS_RANGE = (4.0, 20.0)
H3_IMAGE_MIN_GENERATION_MEGAPIXELS = 4.0
H3_IMAGE_SIZE_MULTIPLE = 32
#: Generic loopback placeholder for `MiniMaxH3ImagePromptExpander` (`h3_image_nodes.py`).
#: Never a host-specific IP or model id: `heylookitsanllm` model ids are resolved at
#: runtime from `GET /v1/models`.
HEYLOOK_DEFAULT_BASE_URL = "http://127.0.0.1:8000"


def h3_image_size(megapixels: float, x: float, y: float) -> tuple[int, int]:
    """`(width, height)` of about `megapixels` at the ratio `x:y`, both sides a multiple of 32.

    A megapixel is 1024 x 1024 pixels here, as in the vendor's rule, so 16 at
    1:1 is 4096 x 4096.
    """
    area = megapixels * 1024 * 1024
    m = H3_IMAGE_SIZE_MULTIPLE
    return (max(m, round((area * x / y) ** 0.5 / m) * m),
            max(m, round((area * y / x) ** 0.5 / m) * m))


def resolve_size(megapixels: float, shape: str, picture_size: tuple[int, int] | None) -> tuple[int, int]:
    """`(width, height)` for a shape choice; `picture_size` is `(width, height)` of the wired picture, if any."""
    if shape == H3_IMAGE_ASPECT_OF_PICTURE:
        if picture_size is None:
            raise ValueError(
                f"shape is '{H3_IMAGE_ASPECT_OF_PICTURE}' but no picture is wired into this node. "
                "Wire the picture being edited into 'picture', or choose a ratio.")
        x, y = picture_size
    else:
        x, y = (int(v) for v in shape.split(":"))
    return h3_image_size(megapixels, x, y)


def resolve_canvas_and_target_size(
    megapixels: float,
    shape: str,
    picture_size: tuple[int, int] | None,
    *,
    enforce_4mp_floor: bool = True,
    generate_megapixels: float | None = None,
) -> tuple[int, int, int, int]:
    """`(canvas_width, canvas_height, target_width, target_height)`.

    The target is `megapixels` at the shape. The canvas the DiT generates on is the largest of `megapixels`,
    `generate_megapixels` (when given) and, with `enforce_4mp_floor`, 4.0 MP, at the target's shape and on the
    32 px grid; `MiniMaxH3ImageDownscale` shrinks the decode from canvas to target. The canvas is never smaller
    than the target, so nothing is upscaled. `generate_megapixels=None` keeps the behaviour from before it existed.

    Matches `coderef/sglang` (`minimax_h3_image_generation_canvas`) and
    `coderef/vllm-omni` (`pipeline_minimax_h3_image.py`): when `megapixels < 4.0`
    and `enforce_4mp_floor` is enabled, the DiT generates on a 4.0 MP (`2048x2048`
    area) canvas of the same aspect ratio and `MiniMaxH3ImageDownscale` resizes
    the decoded image to `(target_width, target_height)` via 8-bit PIL Lanczos.
    Without `generate_megapixels`, at `megapixels >= 4.0` canvas and target dimensions are identical.
    """
    target_w, target_h = resolve_size(megapixels, shape, picture_size)
    sizes = [float(megapixels)]
    if enforce_4mp_floor:
        sizes.append(H3_IMAGE_MIN_GENERATION_MEGAPIXELS)
    if generate_megapixels is not None:
        sizes.append(float(generate_megapixels))
    canvas_mp = max(sizes)
    if canvas_mp > megapixels:
        min_area = canvas_mp * 1024 * 1024
        scale = max(1.0, (min_area / (target_w * target_h)) ** 0.5)
        m = H3_IMAGE_SIZE_MULTIPLE
        canvas_w = max(m, int(round(target_w * scale / m)) * m)
        canvas_h = max(m, int(round(target_h * scale / m)) * m)
        return canvas_w, canvas_h, target_w, target_h
    return target_w, target_h, target_w, target_h


#: Guide-latent conditioning node (`guide_latent.py`) and Ref2VA task/control
#: LoRAs (`models/loras/h3/alissonerdx/`).
#:
#: **Measured from the safetensors headers, 2026-11-07:**
#: Each file is a PEFT LoRA targeting the 50 DiT blocks (`blocks.0..49`
#: `attn.{to_q,to_k,to_v,to_out.0}` and `ff.net.{0.proj,2}`, with zero
#: `audio_*` or `adaln_single` keys), trained on `MODELS["unet_ref2va"]` to
#: consume a reference image (`<Picture 1>` in `minimax_refs`) alongside a
#: full-clip or single-frame guide tensor in `minimax_keyframes` (`cond`
#: segment at `VISUAL_COND_TIMESTEP = 0.999`, `img_update = False`).
#: Chained after `PIKA_REF2VA_SVD995_LORA` (video) or `PH3_IMAGE_LORA`
#: (single-frame still edit on `unet_ref2va`) via a second `MiniMaxH3LoRABranch`.
GUIDE_LATENT_NODE = "MiniMaxH3GuideLatent"
#: Timeline short-sound (`cond_audio`) islands for `h3_text_to_video_pika_sound_guide_api.json`,
#: synthesized into `$H3_INPUT_DIR` by `bench/make_sound_guide_wavs.py` (`docs/research/2026-11-12_guide_sound_islands_and_kinematic_dpad.md`).
#: Measured 2026-11-12 (`exp2`, `seed = 730451892`, `124` frames on `PIKA_FL2VA_SVD995_LORA`):
#: - Exact integer 40 Hz Audio VAE RoPE positions (`frame_idx * 5 / 3 = [40, 90, 160]`), baking the
#:   mid-air leather snap (`t = 0 ms`) + slammed shell impact (`t = +125 ms`, `+3` frames -> `f57`) into
#:   one `300 ms` (`12`-token) `.wav` so two islands never share duplicate RoPE positions.
#: - `audio_end_percent = 0.60` holds `'cond_audio'` across steps `0..3` (`frac <= 0.50 < 0.60`) and
#:   releases it on steps `4..5`; paired with `0`-vs-`3` keyframe-differential
#:   `MiniMaxH3EditGuider(scale=1.6, first_step=0, last_step=3, streams="video_only")` (`10` DiT calls),
#:   this steers exact video jump/yank timestamps while isolating `x_audio` from synthetic `.wav` bleed
#:   (`r = -0.0812` vs `+0.8414`) so H3's joint AV blocks synthesize organic landing foley at `[24, 57, 96]`.
SOUND_GUIDE_HOP_AUDIO = "h3_guide_hop_200ms.wav"
SOUND_GUIDE_YANK_AUDIO = "h3_guide_yank_slam_300ms.wav"
SOUND_GUIDE_ISLANDS: tuple[tuple[int, str], ...] = (
    (24, SOUND_GUIDE_HOP_AUDIO),
    (54, SOUND_GUIDE_YANK_AUDIO),
    (96, SOUND_GUIDE_HOP_AUDIO),
)
SOUND_GUIDE_AUDIO_RELEASE_END = 0.60
SOUND_GUIDE_EDIT_GUIDANCE = dict(
    scale=1.6,
    first_step=0,
    last_step=3,
    streams="video_only",
    keyframe_differential=True,
)
#: Zero-file procedural sound-island node (`sound_cues.py`) and 2D cutout kinematic
#: D-pad trajectory append node (`sprite_trajectory.py`), plus the hybrid `ref2va`
#: recipe (`h3_image_ref_dpad_sound_pika_api.json`, Gate 2b 2026-11-12;
#: `docs/steering/research/2026-11-12_sound_cues_dpad_and_033_release_law.md`):
#: `<Picture 1>` stays active across all 6 Pika LCM steps (`end_percent = 1.0`),
#: `<Video 1>` (`MiniMaxH3AppendSpriteTrajectory` at `384x224`) releases at the
#: `b = 0.50` flow-time midpoint (`video_end_percent = 0.33`, after step 1) so steps
#: `2..5` synthesize articulated backward leg strides instead of a static cutout glide,
#: and `MiniMaxH3SoundCues(cues="54: hop")` + `SOUND_GUIDE_EDIT_GUIDANCE` locks
#: touchdown at frame 54 without synthetic `.wav` bleed.
SOUND_CUES_NODE = "MiniMaxH3SoundCues"
SOUND_CUES_DEFAULTS = dict(_h3_rules().SOUND_CUES_DEFAULTS)
SPRITE_TRAJECTORY_NODE = "MiniMaxH3AppendSpriteTrajectory"
SPRITE_TRAJECTORY_DEFAULTS = dict(_h3_rules().SPRITE_TRAJECTORY_DEFAULTS)
CAMERA_TRAJECTORY_NODE = "MiniMaxH3AppendCameraTrajectory"
CAMERA_TRAJECTORY_DEFAULTS = dict(_h3_rules().CAMERA_TRAJECTORY_DEFAULTS)
EXTRACT_CAMERA_TRAJECTORY_NODE = "MiniMaxH3ExtractCameraTrajectory"
EXTRACT_CAMERA_TRAJECTORY_DEFAULTS = dict(_h3_rules().EXTRACT_CAMERA_TRAJECTORY_DEFAULTS)
CAMERA_SPLAT_REF_IMAGES = ("portal_tear_sunny_study_room.png",)
CAMERA_SPLAT_VIDEO_RELEASE_END = 0.33
DPAD_SOUND_REF_IMAGES = ("ref_signal/tortoise_pic1.png",)
SPATIAL_PORTAL_REF_IMAGES = DPAD_SOUND_REF_IMAGES
#: H3 Studio's two MiniMaxH3SpatialDirector masks. No shipped graph uses them; the Studio
#: reads them here so it holds no geometry of its own. The Studio fills in what depends on
#: the clip: width, height and length, the last frame, and the timeline's start/end/ramp.
#: `SPATIAL_WIPE_LR` is the "L->R Wipe" shape: a vertical split travelling from `start`
#: at frame 0 to `end` at the clip's last frame.
SPATIAL_WIPE_LR = dict(
    mode="portal_path", feather=0.08, invert_mask=True,
    start=dict(x=0.04, y=0.5, rx=0.1, ry=1.0, shape="vertical_split", label="WIPE"),
    end=dict(x=0.92, y=0.5, rx=0.1, ry=1.0, shape="vertical_split", label="WIPE"),
)
#: The mixer timeline's per-frame envelope on `MiniMaxH3EditGuider`: one point target on
#: a 64x64 canvas, gated in time by the timeline's start, end and ramp.
SPATIAL_TIMELINE_ENVELOPE = dict(
    mode="point_targets", width=64, height=64, feather=0.0, invert_mask=False,
    target=dict(id=1, label="MixerTimeline", x=0.5, y=0.5, radius=2.0, cue="none", gain=0.0, weight=1.0),
)
DPAD_SOUND_CUES = "54: hop"
DPAD_VIDEO_RELEASE_END = 0.33
#: The same `b = 0.50` midpoint release, after step 1 of 6: the FL2VA mid-beat guide graph's
#: `guide_end_percent` and the 1x sound-cue graph's `audio_end_percent`.
MID_GUIDE_RELEASE_END = 0.33
SOUND_CUES_AUDIO_RELEASE_END = 0.33
#: The most mid-beat guides the FL2VA builder wires (node ids 70 and 150-154).
MAX_MID_GUIDES = 6
#: Router isolation per shape mode where the shipped graphs set one other than the node's
#: default: a beat cut and an audio-transient trigger use `all_0_49`, and a self-mask that
#: replays step 0 uses `mid_20_34_shield`.
BEAT_CUT_ISOLATION = "all_0_49"
AUDIO_TRANSIENTS_ISOLATION = "all_0_49"
SELF_MASK_REPLAY_ISOLATION = "mid_20_34_shield"
SPATIAL_DIRECTOR_NODE = "MiniMaxH3SpatialDirector"
DEPTH_BEAT_MASK_NODE = "MiniMaxH3DepthBeatMask"
SPATIAL_DIRECTOR_DEFAULTS = dict(_h3_rules().SPATIAL_DIRECTOR_DEFAULTS)
DIRECTOR_HUD_NODE = "MiniMaxH3DirectorHUD"
DIRECTOR_HUD_DEFAULTS = dict(_h3_rules().DIRECTOR_HUD_DEFAULTS)
SPATIAL_PORTAL_EDIT_GUIDANCE = dict(
    scale=2.0,
    first_step=0,
    last_step=1000,
    streams="independent",
    audio_scale=1.0,
    spatial_mask=True,
)
WORLD_TARGETS_EDIT_GUIDANCE = dict(
    scale=2.0,
    first_step=0,
    last_step=1000,
    streams="video_only",
    audio_scale=1.0,
    spatial_mask=True,
)
GUIDE_VFX_EDIT_FFP_LORA = "h3/alissonerdx/minimax_h3_vfx_edit_v1.0_r128_ffp.safetensors"
GUIDE_VFX_EDIT_LORA = "h3/alissonerdx/minimax_h3_vfx_edit_v1.0_r128.safetensors"
GUIDE_CHARACTER_SWAP_LORA = "h3/alissonerdx/minimax_h3_character_swap_v1.1_ref2va_fro.safetensors"
GUIDE_MOTION_TRANSFER_FFP_LORA = "h3/alissonerdx/minimax_h3_motion_transfer_ffp_v1.0_ref2va.safetensors"
GUIDE_MOTION_TRANSFER_LORA = "h3/alissonerdx/minimax_h3_motion_transfer_v1.0_ref2va.safetensors"
GUIDE_STYLE_TRANSFER_LORA = "h3/alissonerdx/minimax_h3_style_transfer_v1.0_r64.safetensors"
GUIDE_LMS_LORA = "h3/alissonerdx/minimax_h3_lms_v1.0_r64.safetensors"
GUIDE_TASK_LORAS = frozenset({
    GUIDE_VFX_EDIT_FFP_LORA,
    GUIDE_VFX_EDIT_LORA,
    GUIDE_CHARACTER_SWAP_LORA,
    GUIDE_MOTION_TRANSFER_FFP_LORA,
    GUIDE_MOTION_TRANSFER_LORA,
    GUIDE_STYLE_TRANSFER_LORA,
    GUIDE_LMS_LORA,
})

# `CHAIN` was here and is gone as of 2026-08-14. It listed the node order --
# Load Diffusion Model, MiniMax H3 SageAttention, SolAttnMiniMax -- and nothing
# imported it. Node order IS load-bearing (Sol composes with the attention
# patches it finds, so it must come after ours; reversed it overwrites the
# patch and you silently get sage only), which is exactly why a copy of it
# that no code reads is worse than none: when the graphs moved to
# `SolAttnMiniMax` on 2026-08-14 this list stayed on the Triton node id and
# nothing could notice, because there was nothing to notice with.
#
# The order now lives in one place that a reader reaches, docs/attention/SOLATTN.md's
# Ordering section, and in one place a machine checks -- every graph's actual
# wiring, graded by `bench/check_attention_defaults.py`. (`SageChainAssert`,
# the runtime gate that failed a render whose chain was not composed as
# intended, left every generated graph on 2026-09-17.) A constant is not a
# check.
#
# If this is ever wanted back, bring it back with a check that reads it.

# The single-image edit path. Everything in this block exists only for
# `length=1`, and every one of these values is wrong for a video.
#
# **The VAE is not optional and not interchangeable.** It is the same H3 VAE
# with a decoder fine-tuned to reconstruct one image from a single temporal
# latent. Verified from the safetensors rather than from its README, 2026-08-15:
# of 562 tensors, 121 are byte-identical to Comfy-Org's video VAE -- all 116
# encoder tensors, `quant_conv`, and `latents_mean`/`latents_std` -- and the 441
# that differ are 439 decoder tensors plus both `post_quant_conv`. So the
# ENCODER IS FROZEN and the latent space is untouched: a seed produces the same
# latent either way and swapping VAEs is a pure decoder swap. Its metadata
# declares `h3_t1_direct: true` and `h3_t1_output_slice: 3`, and core reads
# both: such a file decodes a single latent alone and keeps frame 3 of its
# `vae_ratio_t == 4` frames (`comfy/sd.py`, VAE init, `still_frame`;
# `comfy/ldm/minimax/vae.py::MiniMaxH3VideoVAE.decode`). Since core `ec1537de6`
# (#16881) a file without that metadata decodes a single latent as a clip of
# `tokens_chunk_size` copies and keeps the frame at `frame_pre_padding` (also
# index 3 at the defaults) of that longer decode, so the stock video VAE's
# one-latent decode differs from this file's in what it decodes, not in the
# index; this file's is unchanged and there is no off-by-one to chase.
#
# **Never wire it into a video graph.** Its own README: the image-specialised
# decoder materially regresses multi-frame reconstruction and can introduce
# patch-grid ghosting and cross-frame mixing. It is a one-frame decoder.
#
# Source: huggingface.co/Mamad8/MiniMax-H3-Image-VAE (experimental, step 1597).
IMAGE_VAE = "minimax_h3_t1_image_vae_step1597.safetensors"

# The draft decoder for scouting renders: core's tiny autoencoder for H3, which
# stock `VAELoader` offers from `models/vae_approx/` and loads as a whole VAE
# (`comfy/sd.py`, the `decoder.22.bias` branch with 24 latent channels; its
# frame count follows the same 17k+5 rule as the real decoder). Inherited from
# core (`comfy/latent_formats.py::MiniMaxH3Video.taesd_decoder_name`).
#
# **Retired as a shipped graph 2026-09-26** (owner: "not worth it"; the INT8
# VAE left a draft about 15 s cheaper per discarded seed, and taeh3 ghosts). Kept
# for `bench/compare_vae_decoders.py` and the `draft_decode` switch.
#
# **A draft clip is for choosing which seed to keep, never for judging.** It
# is an approximation of the real decoder, and a graph with `draft_decode`
# saves the sampled latent so a keeper gets the real decode from
# `h3_decode_saved_latent_api.json` without sampling again. What a draft
# costs against the real decode, and whether a keep decision made on it
# survives the real decode, is `docs/ops/open_experiments.md` #31.
DRAFT_VAE = "taeh3.safetensors"

# 2:3 portrait, and INSIDE the trained family -- `adapt_canvas(2, 3)` returns
# exactly this. Worth stating because the community workflow this path follows
# renders 1024x1536 (1.57 MP), which is 52% over H3's 768*1344 area cap and
# outside the family; it works, and it costs 1.78x the TOKENS per frame -- so
# about 3.2x the attention, which goes as their square, a distinction this line
# got wrong until 2026-08-28 while the tier table three blocks down had it
# right -- for
# a canvas the checkpoint never trained on. Ours is the conservative default,
# not a claim that the bigger one is wrong -- the Resolution node's `custom`
# option reaches it and says which side of the family you are on.
IMAGE_EDIT_CANVAS = dict(width=768, height=1152)

# What every single-frame image graph spends, in one place.
#
# **`ref_upscale=False` on image graphs (since 2026-08-16), and on video graphs
# since 2026-11-15 (`sglang` #47907).** Upscaling takes a small still's short edge to 2048; on this path that is
# the single largest cost.
#
# **Confirmed here 2026-08-16 rather than inherited.** `h3_image_style`, the
# two-reference graphite scene, rendered both ways at the same seed with
# nothing else changed:
#
#   allow_upscale=True    89.1s
#   allow_upscale=False   18.1s     <- ships here
#
# 4.9x the wall clock. The two images were compared side by side and against
# the source reference: same identity, same freckle pattern, same head angle,
# same expression, same hairstyle, and the graphite medium transferred in both
# without the style reference dragging its cottage along. If anything the
# cheaper one has crisper hair strands.
#
# That reproduces the earlier 84s/18s ladder (`open_experiments` #16e) on a
# second occasion, which is why the default moved here where #16e declined to
# move it: that entry rested on ONE subject at one seed and said so. This is
# still a small n -- two subjects, two seeds -- but the renders are seconds, so
# the cost of being wrong is a re-render rather than an afternoon.
#
# **History:** video graphs kept `ref_upscale=True` from 2026-09-13 through
# 2026-11-14 for parity with `sglang`'s old `diffusers` default; on
# 2026-11-15 `ref_upscale` flipped to `False` on video too after `sglang` #47907
# (`92a6910ef2`) made `max` (shrink-only) default (`docs/upstream/topics/reference_sizing.md`).
# `REF_VIDEO_BUDGET` keeps `ref_upscale=False` explicitly to bound VRAM on
# video-reference renders.
#
# **`steps` stays at 16 on this path, and that was tested, not assumed.** The
# obvious companion optimisation is fewer steps, and on the easy scenes it
# looks free: `h3_image_edit` (one reference, a camera move) renders at 16 in
# 13.0s and at 8 in 4.0s, and the two are near-indistinguishable -- same man,
# same suit, same tie, same three-quarter view. `h3_image_style` at 8 keeps its
# freckling and its medium too.
#
# **`h3_image_multiperson` is where it breaks, and it is the scene that
# matters.** Three references, 16 steps 25.0s against 8 steps 10.0s: at 8 the
# woman's freckling is largely gone and her pendant has disappeared, and
# freckling is precisely the identity marker that scene's `partially_preserved`
# entry names. So the saving is ~15s on the one graph where the detail is the
# whole point.
#
# The lesson is about the test, not the number: measured only on the
# one-reference portrait, 8 steps looks free everywhere. **A check whose input
# already satisfies the expected outcome cannot fail**, and a single portrait
# is that input for step count. One paired render per scene, consistent with
# the expected mechanism (fewer steps, less fine detail) -- not a sweep, and
# not enough to justify a per-scene step count.
#
# **`ref_image_size` stays `max` and is still a no-op**, but for a NEW reason,
# and the old one is now wrong. It used to be a no-op because the fit node had
# already reached 2048 so core's `min(1.0, 2048/short_edge)` was 1.0. With the
# fit node no longer upscaling, a sub-2048 source hits `min(1.0, >1.0)` = 1.0
# and is left at native size. Same outcome, different mechanism -- and for a
# source ABOVE 2048 the two diverge, so do not simplify this away.
IMAGE_EDIT_BUDGET = dict(**IMAGE_EDIT_CANVAS, ref_upscale=False)

# The default canvas, chosen by TIER rather than typed, so "render this
# cheaper" is one edit instead of a hunt through GRAPHS.
#
# **The structural fact that makes this worth having**, measured against
# `adapt_canvas` on 2026-08-16 by enumerating the whole legal family:
#
#   Going wider is free, and buys no speed. **Not "every ratio at or above
#   1.75 costs the same" -- that was this line until 2026-08-28 and it is
#   false across the band; the four canvases named were selected, not
#   representative.** What is true is that the area cap binds, so widening
#   trades width for height at about the same cost. These four are exactly
#   equal: 1344x768, 1536x672,
#   1792x576 and 2016x512 are all 1008 tokens/frame, because the area cap
#   binds and simply trades width for height. **Going wider is free and buys
#   no speed.** The only cheap direction is toward square, and it is a smooth
#   32px ramp -- 20 legal landscape canvases between 1:1 and 16:9, each about
#   0.04 apart in ratio. Attention goes as the SQUARE of tokens, so small
#   width steps move the cost a lot.
#
# All four tiers are legal `adapt_canvas` outputs and inside the trained
# family. Three of them hit a common ratio exactly, which 1344x768 does not --
# it is 1.75, and true 16:9 (1376x768, 1.79) is not only absent from the
# family below the cap but costs MORE.
#
#   tier    canvas      ratio           tok/f  attention
#   full    1344x768    1.75            1008   1.00x   <- ships
#   near    1280x768    1.67 exact 5:3   960   0.91x
#   fast    1152x768    1.50 exact 3:2   864   0.73x
#   draft   1024x768    1.33 exact 4:3   768   0.58x
#
# **Which tier to use.** `fast` is the iteration canvas: exact 3:2, 27% off
# attention, and only 0.25 of ratio from what ships, so framing reads the
# same. `near` when a comparison has to stay visually close to the shipped
# canvas. `draft` changes the framing enough that it is for "does the pipeline
# run", not "does this look right".
#
# **The trap, and it is specific to Sol-Attn.** Sol needs roughly 60k tokens
# before it shows anything; below that a null result reads as "this knob does
# nothing". At 243 frames: `full` is 72,576 tokens, `fast` is 62,208 (just
# above), `draft` is 55,296 -- BELOW the floor. So a Sol measurement may use
# `fast` and must not use `draft`. Non-Sol work has no such constraint.
CANVAS_TIER = "full"

CANVAS_TIERS = {
    "full":  dict(width=1344, height=768),
    "near":  dict(width=1280, height=768),
    "fast":  dict(width=1152, height=768),
    "draft": dict(width=1024, height=768),
}

CANVAS = dict(CANVAS_TIERS[CANVAS_TIER])
FPS = 24.0

# Frame counts snap to a 17k+5 grid. The ceiling, the longest length H3 was trained on, is `h3_rules.MAX_LENGTH`:
# read here, never retyped. The owner, 2026-10-15: it is the max, and no shorter count stands in for it
# (AGENTS.md, "Settled about H3").
LENGTH = 124
#: The model's ceiling on a length, `h3_rules.MAX_LENGTH`, read here for the tools that cannot import the node pack.
MAX_LENGTH = _h3_rules().MAX_LENGTH
#: What a long render is: the ceiling.
LONG_LENGTH = MAX_LENGTH
#: The longest window a run of several windows may take: the longest length on both clocks under the ceiling
#: (`h3_rules.chain_lengths`, the seam rule; worked out, never typed). A graph whose `length` is the song node's
#: `window_frames` takes this; a window that holds its whole track may go to `LONG_LENGTH`.
LONG_WINDOW = max(_h3_rules().chain_lengths())

# Fixed rather than randomised, and deliberately not 1. Every graph and
# bench arm shares it, which is what makes any two of them comparable: the
# probe graphs below are pairs differing in exactly one setting, and a seed
# that moved between them would put the difference you are looking for
# underneath the difference you are not. Change it if you want a different
# draw, but change it in one place and regenerate everything.
SEED = 730451892

# `adapt_canvas` imposes short edge 768 and a hard area cap of 768*1344 =
# 1,032,192 px, each axis rounded to 32. That cap is why this is a list of
# aspect ratios rather than resolutions -- there is no higher one to pick.
# 21:9, 16:9 and 9:16 all land on the cap and cost the same; a square never
# reaches it, so 1:1 is a third of the attention cost of 16:9 at equal frame
# count. Landscape and portrait of a ratio are exactly equal in cost, since
# packed rows are (h//32)*(w//32).
ASPECTS = {
    "16x9":  (1344, 768),
    "9x16":  (768, 1344),
    "4x3":   (1024, 768),
    "3x4":   (768, 1024),
    "1x1":   (768, 768),
}


# **`REF_VIDEO_LENGTH` was deleted on 2026-08-16, REINTRODUCED on 2026-08-22
# (`f9d63c59`), and is defined about a hundred lines below with its own
# justification. 28 shipped graphs render at it.** The prohibition below stood
# here unqualified until 2026-08-28 while the constant it forbids lived in the
# same file, which is the failure this file is most prone to: a decision
# recorded as a rule, reversed, and the rule left standing.
#
# The reasoning is kept because it is still the right question to ask of any
# length constant -- read it as an argument, not as a prohibition: a safe length for a reference
# arm is not a constant. It depends on how many references are wired, their
# kinds, their durations, the canvas, and whether they are upscaled -- so a
# single number can only be right for the one configuration it was measured
# on, and wrong-but-silent everywhere else. A test or a bench should render
# the duration that test calls for. The video-bearing arms now take
# `LONG_LENGTH` like everything else.
#
# The measurement that number came from is kept, because it is data and the
# ceiling it describes is real. **At 345 frames, 1024x768, references not
# upscaled, the reference arm peaked at 22,735 MiB of 24,564 and took 34.3
# minutes end to end** (2026-08-13). That is 1,829 MiB of headroom, and it was
# the *best* case -- the same arm at 1344x768 with references upscaled built a
# 182,092-token sequence and OOMed at step 4 of 16, after Sol-Attn, sage and
# ComfyUI's own SDPA each fell back correctly and still found no room.
#
#   345 frames -> 182,092 tokens   (OOM on 24 GB at 1344x768, refs upscaled)
#   209 frames -> 120,918
#   124 frames ->  82,686
#
# **So expect these arms to sit at or over the edge at 362.** That is ~5% more
# tokens against 1,829 MiB, and a reference video is the most expensive input
# in the model -- truncated to the GENERATED frame count, so this length costs
# twice over, once for the video rows and once for the reference rows. Read
# preflight before running one, and if it OOMs, shorten THAT run rather than
# reaching for a new constant.
#
# One thing not to relearn: shortening the render is the wrong lever for
# fitting a reference arm. The reference is truncated to the generated frame
# count, so cutting the render cuts the reference too -- the 124-frame arms
# this repo once shipped were testing a 5.2-second reference, and a reference
# arm that cannot carry a long reference is not testing the expensive case at
# all. Canvas and reference-image detail are the incidental costs to give up
# first; reference duration is the whole point.

# The canvas and reference-image policy that measurement bought. 1024x768 is
# 4:3 rather than the 1344x768 the rest of the repo defaults to -- a real
# change in what these arms look like, taken deliberately so the reference
# stays full length. `ref_upscale=False` leaves reference images at their
# native size instead of taking them to 2048 on the short edge (`build_api`
# kept `ref_upscale=True` from 2026-09-13 to 2026-11-15 before flipping `False`
# alongside `sglang` #47907; keeping it explicit here prevents regression on a
# 24 GB card with long reference videos).
#
# Spread into every video-bearing reference arm so the three numbers have one
# home. Editing them here moves all eight arms together, which is the point.
#: The size pre-filled under `MiniMaxH3AppendRefImage.qwen_view = separate`,
#: the text encoder's own copy of a still. Read from `h3_rules`, never
#: retyped: the NODE's pre-filled value and the generator's must be one number.
#:
#: **Not the default view since 2026-09-13.** The node and every generated
#: graph default to `shared`: one prepared copy feeds both the video VAE and
#: Qwen3-VL, which is what sglang, diffusers and DiffSynth do (owner decision,
#: `docs/decisions.md`). `separate` at this size was the shipped default
#: from 2026-08-27 to 2026-09-13 on the strength of one render whose dialogue
#: bound to the wrong speaker when two 2048 references sat ahead of the
#: prompt; that observation is recorded in the CHANGELOG under 0.82.0 and was
#: never re-measured. The reference-view ablation
#: (`bench/refview2_arms.json`) is the arm that tests it.
#: --- Paths. One resolver, because counting `..` by hand has cost real time. ---
#:
#: The bug this closes, twice over. `bench/grade_pdd_partitions.py` resolved its
#: output directory as `Path(__file__).resolve().parents[2] / "output"`, which
#: from `bench/` is `custom_nodes/output` -- not an output directory on any
#: install. Seven arms rendered, then every one was thrown away undecoded.
#:
#: The reason it is easy to get wrong is that TWO conventions are in use here
#: and they differ by one:
#:
#:     Path(__file__).resolve().parents[2]   # from the FILE:      custom_nodes
#:     HERE.parents[2]                       # HERE = the DIR:     ComfyUI root
#:
#: Both appear across `bench/`. Neither is wrong; reading one while writing the
#: other is. So do not count levels -- ask for the thing by name.
REPO_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = REPO_ROOT.parent.parent


def output_dir() -> Path:
    """Where the server writes renders.

    `H3_OUTPUT_DIR` wins, because this box starts ComfyUI with
    `--output-directory` pointing at a share and nothing in the HTTP API
    reports it back -- so a script CANNOT derive the real location and must be
    told. The stock path is the fallback, not the assumption.

    Raises rather than returning a path that does not exist. A missing output
    directory is only ever discovered when something tries to read a render
    back, which is after the GPU time has been spent; failing here moves that
    to before it.
    """
    import os
    import importlib.util
    # this machine's h3.env (gitignored) fills H3_OUTPUT_DIR when the environment lacks it; read here,
    # on call, rather than at import, so a process that only imports the constants is untouched
    spec = importlib.util.spec_from_file_location("h3_env", Path(__file__).with_name("h3_env.py"))
    if spec is not None and spec.loader is not None:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.load()
    named = os.environ.get("H3_OUTPUT_DIR")
    out = Path(named) if named else COMFY_ROOT / "output"
    if not out.is_dir():
        raise SystemExit(
            f"output directory {out} does not exist"
            + (" (from H3_OUTPUT_DIR)" if named else
               f" (stock location under {COMFY_ROOT}; this box overrides it "
               f"with --output-directory, see start.sh)")
            + ". Set H3_OUTPUT_DIR and re-run. Checked up front so no render "
              "is queued against a path its results cannot be read from.")
    if named:
        return out
    # **An EXISTING stock directory is not evidence it is the right one, and
    # this is the escaped instance the first version of this function walked
    # straight into.** On this box `<comfy>/output` exists holding ComfyUI's
    # `_output_images_will_be_put_here` placeholder and nothing else, because
    # the server writes to a share via `--output-directory`. So the
    # existence check above passes and the caller gets a real, empty, WRONG
    # directory -- which is worse than a missing one, because it reads as
    # success. A peer session lost time to exactly this: their analysis found
    # an empty `pddref/` and reported no renders rather than a bad path.
    #
    # `check_output_dir_resolution.py`'s own docstring named this case -- "a
    # script can honour it and still fall back to a wrong stock path when it is
    # unset" -- and the guard could not fire, because it only ever raised on
    # absence. So the fallback now has to EARN its use by containing renders.
    media = {".png", ".mp4", ".flac", ".webm", ".webp"}
    for i, entry in enumerate(out.iterdir()):
        if entry.suffix.lower() in media:
            return out
        if i > 512:          # bounded: a real output dir shows one immediately
            break
    raise SystemExit(
        f"output directory {out} exists but holds no renders, so it is almost "
        f"certainly not where this server writes -- the stock path is only a "
        f"fallback, and this box starts ComfyUI with --output-directory (see "
        f"start.sh). Set H3_OUTPUT_DIR to the real location. Raising rather "
        f"than returning it, because an empty-but-present directory reads as "
        f"success and produces 'no results' instead of 'wrong path'.")


def _ref_qwen_short_edge() -> int:
    return int(_h3_rules().REF_QWEN_SHORT_EDGE)


def _ref_dit_short_edge() -> int:
    return int(_h3_rules().REF_DIT_SHORT_EDGE)


#: Default video-model short-edge ceiling for `MiniMaxH3AppendRefImage` (`size_policy = "max"`,
#: `allow_upscale = False`) across shipped Base and Pika `ref2va` graphs (1024 since 2026-12-08;
#: read from `h3_rules.REF_DIT_SHORT_EDGE` so the node and generator share one constant).
REF_DIT_SHORT_EDGE = _ref_dit_short_edge()


#: The encoder's own view of a still, as a short edge: the append node's
#: default (`qwen_view = separate` at this size) and what the generator writes
#: on every still's append node since 2026-10-03. Read from `h3_rules.py`,
#: which owns the value and its history; the node cannot import this file.
#:
#: **Pinned to `shared` instead (the generator passes 0) on the instruments:**
#: the `_savelat` and `_x0` twins and the `bench/` graphs, whose renders are
#: compared byte for byte with earlier ones, the `h3_probe_refview2_*`
#: scenes, whose manifest (`bench/refview2_arms.json`) defines its `parity` arm
#: as "the graph as built" at the 2026-09-13 values, and the Pika H3 Flex
#: showcase reproduction arms (`h3_probe_r2v_pika_motion_transfer_6step*`),
#: whose reference pipeline (`coderef/Pika-H3-Flex/src/pika_h3/core/references.py:92-104`)
#: feeds one shared 2048-short-edge tensor to both the DiT VAE and Qwen. The
#: generator always writes the selection, so none of these inherits the node default.
REF_QWEN_SHORT_EDGE = _ref_qwen_short_edge()

REF_VIDEO_CANVAS = dict(width=1024, height=768)
# Reference-video graphs render at the length of the reference CLIP, not at
# `LONG_LENGTH`. Since 2026-08-22 the shared clip is trimmed to end in a 0.3s
# silence, and its frame count is the length that lands exactly there.
# Matching them is the point: the untrimmed 19.56s source was cut
# mid-delivery by a 15.083s render, the reference kept talking past the end,
# and the last third of every render drifted --
# `data/results/2026-08-18_to_2026-10-03/2026-08-22_swap_prompt_verdict_362.json` has the per-third
# numbers. A `LONG_LENGTH` render against this clip would fail the other way,
# ending 0.7s after the reference runs out. Only the graphs wired to this clip
# take it, because only they have a clip to match; it is no ceiling.
#: The shared reference clip's own length in seconds. **Measured** (2026-08-22, the trimmed clip).
REF_CLIP_SECONDS = 14.375
#: Its frame count at `FPS`, on the 17n+5 grid: the clip's, worked out from its measured length.
REF_VIDEO_LENGTH = int(round(REF_CLIP_SECONDS * FPS))

# The VHS loader every generated reference-video graph uses: the ffmpeg one,
# not the cv2 `VHS_LoadVideo`. Owner's choice (2026-09-23), for decode
# accuracy. The two are not interchangeable, and each difference was measured
# rather than assumed, in `data/results/2026-08-18_to_2026-10-03/2026-09-23_vhs_loader_comparison.json`
# (`bench/compare_vhs_loaders.py` re-derives it). At `force_rate` 24 on a 25 or
# 30 fps source they keep different frames: cv2's run late against the 24 fps
# grid and ffmpeg's land on the nearest frame, so renders from before the
# switch are not substrate-comparable with renders after it. cv2's decode is
# also biased dark against an accurate bt709 reference, and ffmpeg's is not.
# Output slot 1 is a MASK here, where cv2's is an INT frame count; no
# generated graph wires slot 1.
REF_VIDEO_LOADER = "VHS_LoadVideoFFmpeg"

REF_VIDEO_BUDGET = dict(length=REF_VIDEO_LENGTH, **REF_VIDEO_CANVAS,
                        ref_upscale=False)


# The three references `h3_probe_capture_ref3` wires, in socket order:
# character, garment, environment. Chosen for the MEASUREMENT rather than the
# picture, from `internal/reference_library.md`, which records every row cost
# below.
#
#   777 rows  0.56 ar  0.78 MP   the only asset that cannot fill a 2048 short
#                                edge from real pixels -- the undersized case
# 2,500 rows  1.00 ar  2.56 MP   legible text and a logo; the library calls it
#                                the probe for whether sparse attention drops
#                                high-frequency detail, which is the failure
#                                mode a routing study is about
# 4,128 rows  1.79 ar  4.23 MP   the size ladder's top end
#
# 5.3x span in DiT rows and aspects 0.56 / 1.00 / 1.79, deliberately, because
# a capture that varies neither cannot say whether reference load or reference
# SHAPE moves the router.
#
# **The environment reference contains two people.** The generated prompt scopes
# it to "setting, palette, and lighting", which steers away from them; widening
# that line makes this asset the wrong choice rather than a merely awkward one.
#
# `product_soccer_jersey` carries real brand marks. Internal capture artifact
# only -- see the flags section of `internal/reference_library.md`.
#: The two stills the dialogue ref2v arm wires, in the order its prompt names
#: them: <Picture 1> is the man, <Picture 2> is the woman. Socket order IS the
#: label, so swapping these swaps who speaks which lines.
#:
#: Chosen to be far apart -- different age, sex, dress, palette and lighting --
#: so a blended or swapped identity is visible in one frame instead of needing
#: a 100% crop on a face. `1-man.png` is already the repo's reference still.
DIALOGUE_REF_IMAGES = ("1-man.png", "5-woman.png")

#: The reference-view ablation of 2026-09-13 (`bench/refview2_arms.json`):
#: five scenes, each a ref2va bank prompt and the stills it carries, in
#: append order. Owner-chosen stills from the shared input directory. Every
#: scene graph is built at the node defaults (vendor parity: 2048 short
#: edge, upscale on, one copy for both towers) and the manifest's patches
#: are the arms. The old three-arm Gate 6 family
#: (`h3_probe_refview_{a_source,b_qwen2048,c_parity}`) was priced on
#: 2026-08-25, never rendered, and replaced by this.
REFVIEW2_SCENES = (
    # (graph stem suffix, prompt id, stills in <Picture N> order)
    ("stairwell_backstage", "ref2va_stairwell_dialogue_backstage",
     ("20260315_193704.jpeg",)),
    ("stairwell_circus", "ref2va_stairwell_dialogue_circus",
     ("Digital_Circus_Jax-12.jpg", "Digital_Circus_Pomni-108.jpg")),
    ("diner", "ref2va_diner_breakup_refs",
     ("20260315_193704.jpeg", "20260511_123213_37d2ec75.jpeg",
      "20260505_112742_563ba791.jpeg")),
    ("porter", "ref2va_night_porter_refs", ("20260310_153551.png",)),
    ("dancer", "ref2va_studio_dancer_close_refs",
     ("20260504_152156_5b0e8151.jpeg",)),
)

CAPTURE_REF_IMAGES = (
    "h3_refs/subject_performer_stage_662x1177.png",
    "h3_refs/product_soccer_jersey_1600x1600.png",
    "h3_refs/scene_loft_couch_duo_2752x1536.png",
)

#: Pika H3 Flex `motion-transfer` showcase inputs (`assets/showcases/motion-transfer*`,
#: copied into `$H3_INPUT_DIR`; `docs/research/2026-11-04_pika_h3_flex_plan.md` Step 1):
#: <Picture 1> (`motion-transfer-input-2.png`, 2816x1584 Desmond character sheet),
#: <Picture 2> (`motion-transfer-input-3.png`, 2816x1584 vintage record shop), and
#: <Video 1> (`motion-transfer-input-1.mp4`, 241 frames at 24 fps, 854x480,
#: wired with `ref_video_audio=False` so its embedded dance soundtrack does not
#: emit an unused `<Audio 1>` block).
PIKA_MOTION_TRANSFER_IMAGES = (
    "motion-transfer-input-2.png",
    "motion-transfer-input-3.png",
)
PIKA_MOTION_TRANSFER_VIDEO = "motion-transfer-input-1.mp4"


# ---------------------------------------------------------------------------
# Where generated graphs live
# ---------------------------------------------------------------------------

# Graphs are foldered by USE CASE, relative to `workflows/`. Video is the
# primary case and stays at the root; the single-frame image gen/edit path is
# experimental and gets its own folder, so "what does this repo ship for
# video" is answerable by listing a directory.
#
# **This tuple is the discovery list, and it is shared on purpose.** Every
# check in `bench/` that walks the shipped graphs used a bare
# `workflows/*.json`, which is non-recursive -- so the moment the image graphs
# moved down a level, six checks would have gone on passing over a set that no
# longer contained them. That is the failure mode this repo keeps naming:
# correctly-absent and broken look identical from a green run. Adding a
# directory here is what makes every walker see it at once.
#
# `bench/` and `archive/` are deliberately NOT here. The stamped bench graphs
# read another pack's closure internals and are expected to break; the archive
# is history. Neither should be graded against the live SCHEMA.
#: **`image` was removed 2026-08-27 when the single-frame path was parked.**
#: The graphs are `archive/workflows/image/` and are no longer generated,
#: discovered, or graded. Anything deriving a single-frame class from this
#: tuple now derives an EMPTY one -- that is the correct answer, and
#: `bench/check_attention_defaults.py` was checked against it rather than
#: left to pass vacuously.
#: **`distill_experiments` added 2026-09-27** (owner: "you and fastdude's
#: modified/new workflows can go into a new subfolder called
#: distill_experiments"). The generator routes a graph there by
#: `build_workflows._is_distill_experiment`: every `_savelat` or `_x0` twin,
#: every `h3_probe_*` graph that runs a distill, and entries marked
#: `distill_experiment=True`. The shipped distill graphs stay at the root.
#: **`daily` added 2026-10-03** (owner, of the ref2va finish graph: "if we're
#: using something regularly ... why keep that in distill experiments?").
#: `DAILY_GRAPHS` says which graphs those are and which probe or shipped graph
#: each was promoted from; a fact about use, so it is declared here and nowhere else. The rest
#: of the by-purpose layout the owner chose the same day is prepared on the
#: branch `workflows-by-purpose` and has not landed.
DAILY_DIR = "daily"
#: The one folder that holds single-frame graphs (`build_workflows._graph_dir`).
#: Named so a reader of `GRAPH_DIRS` can tell that class from every other
#: folder: `bench/check_attention_defaults.py` used to treat any folder but
#: the root and `distill_experiments` as single-frame, and `daily` tripped it.
SINGLE_FRAME_DIR = "image"
DAILY_GRAPHS: dict[str, str] = {
    # The three PDD8-to-FlashGen finishes (t2v, i2v, ref2va), daily from
    # 2026-10-03, were retired on 2026-11-04 with the FlashGen lane.
    # The masked lane (owner, 2026-10-05: "make sure we have a daily section
    # for mask"): the default graph of the day (`h3_mask_pdd8`, retired
    # 2026-11-04, below), and the ref2va motion graph for a shot that needs
    # the original's movement (`MASKED_MOTION_STEPS`). Promoted from shipped
    # root graphs, not probes; each stays at the root as well.
    "h3_mask_ref2va_motion": "h3_video_to_video_masked_song_ref2va_motion.json",
    # 2026-10-06: the look before a render (tiles, shot table, the region and
    # the prompt, no sampling), on the lane's ref2va base since 2026-11-04.
    # The PDD8 masked render graphs (`h3_mask_pdd8`, daily from 2026-10-05,
    # and `h3_mask_parts_pdd8`, from 2026-10-06) were retired that day with
    # PDD's primary use.
    "h3_mask_review": "h3_video_to_video_masked_review.json",
    # 2026-10-07: the head and upper body on the ref2va motion graph, the
    # recipe the owner's playback verdicts of 2026-10-06 picked.
    "h3_mask_upper_ref2va_motion": "h3_video_to_video_masked_upper_song_ref2va_motion.json",
}
GRAPH_DIRS: tuple[str, ...] = ("", "distill_experiments", DAILY_DIR, SINGLE_FRAME_DIR)

# What `bench/` is exempt from is schema grading, and only that. A bench graph
# naming a model file that no longer exists is not schema drift -- it is the
# same broken graph a shipped one would be, and on 2026-08-21 the three stamped
# graphs carried the deleted video VAE exactly as the shipped ones did. So the
# directory is reachable through `graph_paths(include_bench=True)` rather than
# through a second glob somewhere: `bench/check_graph_discovery.py` forbids a
# check from enumerating graphs itself, and the way to widen coverage is to
# widen this function, never to work around it.
BENCH_GRAPH_DIRS: tuple[str, ...] = ("bench",)

# ---------------------------------------------------------------------------
# Which nodes carry prompt text into the encoder
# ---------------------------------------------------------------------------

#: Every node class that carries prompt text to the encoder, mapped to the input
#: that holds it. **The one copy.** Preflight, the prompt catalogue, the camera
#: check, the guide-conformance and label checks and `workflows/prompts.py`
#: each kept their own list until 2026-10-01, and the lists disagreed: the
#: song node was in only two of them, so its prompts were never graded, catalogued
#: or tied to a bank id, and preflight said "nothing to grade" over a graph
#: that renders a prompt. (The same escape had happened once before, in
#: preflight, when `MiniMaxH3Conditioning` was missing from its list.)
#: `bench/check_prompt_guide_conformance.py` fails when a shipped graph carries
#: a `prompt` string on a class that is not here. Core's two H3 nodes are
#: listed because hand-built and HF-style graphs use them.
PROMPT_INPUTS: dict[str, str] = {
    "MiniMaxH3Conditioning": "prompt",
    "MiniMaxH3ReferenceConditioning": "prompt",
    # The prompt half of the two-node reference path (`reference_encode.py`,
    # 2026-10-03). No shipped graph wires it yet; listed so one that does is
    # graded. Its references are on `MiniMaxH3EncodeReferences`, one link up.
    "MiniMaxH3PromptOnReferences": "prompt",
    "MiniMaxH3ImageToVideo": "prompt",
    "MiniMaxH3ReferenceToVideo": "prompt",
    "MiniMaxH3AudioFreezeSong": "prompt",
}

#: The carriers whose stored text is a template, not what the encoder reads:
#: `__name__` placeholders filled from the Prompt List nodes chained into the
#: node's `lists` input, and optionally one block per timeline label, each
#: opened by a `--- label` line (`prompt_lists.py` and `loop_plan.py` own that
#: grammar). `workflows/prompts.py::carriers` expands them so a grader sees the
#: text the model reads.
PROMPT_TEMPLATE_CARRIERS: tuple[str, ...] = ("MiniMaxH3AudioFreezeSong",)

#: The carriers that take the six-section reference format. A carrier in
#: `REF_FORMAT_WHEN_WIRED` takes it only when its `references` input is wired.
REF_FORMAT_CARRIERS: tuple[str, ...] = ("MiniMaxH3ReferenceToVideo",
                                        "MiniMaxH3ReferenceConditioning",
                                        # The prompt half of the two-node reference path: its
                                        # references are one link up, and it takes the same format.
                                        "MiniMaxH3PromptOnReferences")
REF_FORMAT_WHEN_WIRED: tuple[str, ...] = ("MiniMaxH3AudioFreezeSong",)

#: The carriers that decode their own audio, so a graph with one has an audio track
#: for the audio sections to describe even though it carries no `VAEDecodeAudio`.
#: A grader that read only the decoder node would call those two sections
#: optional on every song graph and pass a prompt that has neither.
AUDIO_DECODING_CARRIERS: tuple[str, ...] = ("MiniMaxH3AudioFreezeSong",)


# ---------------------------------------------------------------------------
# Reading a value out of a graph
# ---------------------------------------------------------------------------

# A node input is EITHER a literal (`"steps": 4`) OR a link to another node's
# output (`"steps": ["50", 0]`). Every static reader in `bench/` reads the
# first form and nothing reads the second, so **linking a widget that a check
# reads turns that check red on a graph that is completely fine.**
#
# That is not a hypothetical failure mode, it is a repeat of one. When
# `MiniMaxH3PDDLoRA` started emitting SIGMAS the PDD graphs stopped carrying a
# `BasicScheduler`, three checks' local step readers each returned `None`, and
# all three treat "could not read" as a failure --
# `bench/check_attention_defaults.py::_steps_of` records that it "reported
# eleven correctly-wired graphs as wrong". `graph_schedule` below exists
# because of it. The link form is the same defect one level down: the value is
# present and unambiguous, the reader cannot see where it comes from, and the
# check reports the graph rather than itself.
# `bench/check_distill_settings.py::_literal` had that written down as
# deliberate behaviour until it was pointed here.
#
# So the walk lives here, once, beside the discovery rule it rhymes with.
#
# **What this deliberately does not do.**
#
#   It never executes and never guesses. A slot whose value is computed at run
#   time is reported as computed. `MiniMaxH3Resolution.width` parses a
#   DynamicCombo label ("1344x768  7/4  1008 tok/frame  1.00x") inside
#   `execute`; a static reader that parsed the same string would be a second
#   copy of `resolution._parse` living in a file that cannot import it.
#
#   It never reads a UI graph. It walks API form only, which is the only form
#   shipped; an editor-saved graph is read by `bench/preflight_graph.py`'s own
#   reader.
#
#   It never decides whether an unresolvable value is a failure. It reports a
#   state and a reason; the caller owns the policy, because "no step count" is
#   fatal to `check_distill_settings.py` and merely uninteresting to a reader
#   that was only curious.

#: How many nodes one chain may walk through before it is called malformed.
#: A widget fed by a constant node is one hop and a fan-out through two or
#: three is plausible; this is not a policy about graph style, it is the bound
#: that keeps the walk terminating if the cycle set is ever wrong.
MAX_LINK_HOPS = 16

#: The four outcomes, and they are four rather than three on purpose.
#:
#:   RESOLVED   the value is `GraphValue.value`.
#:   COMPUTED   a node produces it at run time and no static reader will ever
#:              know it. **The graph is fine.** Skip the value, not the graph.
#:   OPAQUE     this resolver cannot see it: a class with no row in
#:              `OUTPUT_SOURCES`. **The graph is probably fine and the
#:              RESOLVER is incomplete**, so the fix is a table row, not a
#:              graph edit.
#:   MALFORMED  the link does not describe a reachable value -- absent node,
#:              slot out of range, cycle, over-deep chain, or an input name the
#:              node does not have. **The graph is broken** and a caller
#:              should go red.
#:
#: COMPUTED and OPAQUE are not merged, because their fixes are opposite and
#: because merging them means answering "no static reader can know this" about
#: a node nobody has described yet. That is the shape of the confident wrong
#: answer a deleted encoder registry once gave: a known key returning the wrong
#: contract reads as authoritative, where "no contract" sends you to look.
RESOLVED = "resolved"
COMPUTED = "computed"
OPAQUE = "opaque"
MALFORMED = "malformed"


@_dataclass(frozen=True)
class GraphValue:
    """One resolved input. `state` is one of the four constants above.

    `value` is meaningful only when `state == RESOLVED`; `ok` is that test.
    `reason` is prose for a check's failure line and is populated for every
    other state. `via` is the node keys walked, source last, so a report can
    name the chain rather than only its ends.
    """
    state: str
    value: object = None
    reason: str = ""
    via: tuple = ()

    @property
    def ok(self) -> bool:
        return self.state == RESOLVED


@_dataclass(frozen=True)
class Passthrough:
    """An output slot that hands one of the node's own inputs straight through.

    `input_name` is the key the slot's value sits under in the node's `inputs`.
    """
    input_name: str


#: `class_type -> one entry per OUTPUT SLOT, in slot order`. `None` means the
#: slot is computed at run time (state COMPUTED); a `Passthrough` means the
#: slot is one of the node's own literals (state RESOLVED, once read). A class
#: absent from this table resolves to OPAQUE, never to a guess.
#:
#: **This is a claim about `execute`, not about a schema, which is why it is a
#: table rather than a derivation.** A schema gives slot names and types; that
#: output 0 of `PrimitiveInt` IS its `value` input is a fact about the body of
#: `execute`, and nothing declares it. What a schema CAN settle is the slot
#: count and the input name, and `bench/check_graph_values.py` grades both --
#: against `bench/node_id_manifest.json` for this pack's nodes and against the
#: class's own `define_schema()` for core's. Add a row only after reading the
#: node's `execute`, and expect that check to disagree with you if you do not.
OUTPUT_SOURCES: dict = {
    # comfy_extras/nodes_primitive.py: each of the five is
    # `def execute(cls, value): return io.NodeOutput(value)` over a single
    # `value` input, so slot 0 is that input and there is no second slot.
    "PrimitiveInt": (Passthrough("value"),),
    "PrimitiveFloat": (Passthrough("value"),),
    "PrimitiveString": (Passthrough("value"),),
    "PrimitiveStringMultiline": (Passthrough("value"),),
    "PrimitiveBoolean": (Passthrough("value"),),
    # `resolution.MiniMaxH3Resolution`: all seven outputs come out of
    # `execute`, which parses the selected DynamicCombo label and then runs the
    # token arithmetic. Not one is a literal sitting on an input, so every slot
    # is COMPUTED -- and the three that shipped graphs actually wire (width,
    # height, length) are why that state has to exist. A reader that returned
    # MALFORMED here would report every reference graph in the tree.
    "MiniMaxH3Resolution": (None,) * 7,
    # `h3_image_nodes.MiniMaxH3ImageSize`: all four outputs (width, height,
    # target_width, target_height) are computed in `execute` from megapixels
    # and the chosen or expander-supplied aspect ratio.
    "MiniMaxH3ImageSize": (None,) * 4,
    "MiniMaxH3FreezeAudioChannel": (None,) * 3,
    "MiniMaxH3UnfreezeAudioChannel": (None,) * 3,
}


def _is_link(value) -> bool:
    """Whether an API-form input value is a link rather than a literal.

    Mirrors `comfy_execution.graph_utils.is_link`, which is the rule the
    executor itself applies: list, length two, `str` id, numeric slot. It is
    mirrored rather than imported because this module must stay importable with
    no ComfyUI on `sys.path` -- `bench/check_graph_discovery.py` imports it that
    way on purpose, so a check with a broken import is still audited. Mirroring
    a rule is a second copy, so it gets what a second copy needs:
    `bench/check_graph_values.py::case_link_rule_matches_core` runs both
    predicates over one battery and goes red the day they disagree.
    """
    return (isinstance(value, list) and len(value) == 2
            and isinstance(value[0], str)
            and isinstance(value[1], (int, float)))


def _graph_nodes(graph):
    """`{key: node}` for an API graph, keys as strings, non-node values dropped."""
    return {str(k): v for k, v in graph.items() if isinstance(v, dict)}


def _next_hop(node, source, via):
    """Follow one `Passthrough` off `node`.

    Returns `("value", literal)`, `("link", (key, slot))`, or a `GraphValue` to
    hand straight back to the caller.
    """
    inputs = node.get("inputs")
    if not isinstance(inputs, dict) or source.input_name not in inputs:
        return GraphValue(
            MALFORMED,
            reason=f"{node.get('class_type')} has no input "
                   f"{source.input_name!r} to pass through, which is what "
                   f"OUTPUT_SOURCES says it does",
            via=tuple(via))
    raw = inputs[source.input_name]
    if _is_link(raw):
        return ("link", (str(raw[0]), int(raw[1])))
    return ("value", raw)


def _walk(nodes, node_key, slot, max_hops) -> GraphValue:
    """Follow a chain of links to the literal at its head."""
    via: list = []
    seen = set()
    while True:
        if len(via) >= max_hops:
            return GraphValue(
                MALFORMED,
                reason=f"link chain is longer than {max_hops} nodes",
                via=tuple(via))
        if (node_key, slot) in seen:
            return GraphValue(
                MALFORMED,
                reason=f"link cycle: node {node_key} slot {slot} feeds itself",
                via=tuple(via))
        seen.add((node_key, slot))
        node = nodes.get(node_key)
        if not isinstance(node, dict):
            return GraphValue(
                MALFORMED,
                reason=f"link points at node {node_key}, which is not in the "
                       f"graph",
                via=tuple(via))
        via.append(node_key)
        cls = node.get("class_type")
        spec = OUTPUT_SOURCES.get(cls)
        if spec is None:
            return GraphValue(
                OPAQUE,
                reason=f"no OUTPUT_SOURCES row for {cls!r}, so its slot {slot} "
                       f"cannot be read statically",
                via=tuple(via))
        if not isinstance(slot, int) or isinstance(slot, bool) or not 0 <= slot < len(spec):
            return GraphValue(
                MALFORMED,
                reason=f"{cls} declares {len(spec)} output(s); the link wants "
                       f"slot {slot!r}",
                via=tuple(via))
        source = spec[slot]
        if source is None:
            return GraphValue(
                COMPUTED,
                reason=f"{cls} output {slot} is computed at run time",
                via=tuple(via))
        hop = _next_hop(node, source, via)
        if isinstance(hop, GraphValue):
            return hop
        kind, payload = hop
        if kind == "value":
            return GraphValue(RESOLVED, payload, via=tuple(via))
        node_key, slot = payload


def resolve_link(graph, value, *, max_hops: int = MAX_LINK_HOPS) -> GraphValue:
    """Resolve one API-form input value: a literal, or a `[node_id, slot]` link.

    A literal comes straight back as RESOLVED. A link is followed to the node
    it names, its slot looked up in `OUTPUT_SOURCES`, and the walk repeated if
    that slot is itself fed by a link -- so a widget behind two constant nodes
    resolves, and a chain that closes on itself is MALFORMED rather than a
    hang. The four states are documented above `RESOLVED`.

    `resolve_widget` is what a caller usually wants; this is the entry point
    for a value already pulled out of `node["inputs"]`.
    """
    if not _is_link(value):
        return GraphValue(RESOLVED, value)
    return _walk(_graph_nodes(graph), str(value[0]), int(value[1]), max_hops)


def resolve_widget(graph, node, name, *,
                   max_hops: int = MAX_LINK_HOPS) -> GraphValue:
    """The concrete value of `node`'s input `name`: `node["inputs"][name]`,
    literal or link.

    A node with no such input is MALFORMED, not OPAQUE: either the class
    changed under the caller or the caller asked for the wrong name, and both
    are worth a red.
    """
    inputs = node.get("inputs")
    if not isinstance(inputs, dict) or name not in inputs:
        return GraphValue(
            MALFORMED,
            reason=f"{node.get('class_type')} has no input {name!r}")
    return resolve_link(graph, inputs[name], max_hops=max_hops)


#: The node that marks a sampler's latent as an audio-only refinement pass.
AUDIO_REFINE_MASK_NODE = "MiniMaxH3AudioRefineMask"


def refine_scheduler_ids(graph) -> set:
    """Ids of the `BasicScheduler` nodes that schedule an audio-only refine pass.

    A refine pass is a `SamplerCustomAdvanced` whose `latent_image` comes from
    `AUDIO_REFINE_MASK_NODE`, and its schedule is the node on its `sigmas`
    input. Those steps are extra evaluations on the audio after the graph's own
    pass, so every reader of "the graph's step count" must leave them out.
    """
    ids = set()
    for n in graph.values():
        if not isinstance(n, dict) or n.get("class_type") != "SamplerCustomAdvanced":
            continue
        inp = n.get("inputs", {})
        lat, sig = inp.get("latent_image"), inp.get("sigmas")
        if (isinstance(lat, list) and isinstance(sig, list)
                and graph.get(str(lat[0]), {}).get("class_type") == AUDIO_REFINE_MASK_NODE
                and graph.get(str(sig[0]), {}).get("class_type") == "BasicScheduler"):
            ids.add(str(sig[0]))
    return ids


def graph_schedule(graph) -> tuple:
    """`(steps, scheduler)` for one graph, from whichever node owns the schedule.

    **There are two owners now, and which one it is is not a style choice.**
    Until 0.83.0 every graph took its schedule from `BasicScheduler`, so three
    checks each grew their own two-line reader for it. Then the PDD graphs
    stopped carrying one: `MiniMaxH3PDDLoRA` emits `SIGMAS` and the sampler
    reads it, precisely so that a scheduler and a step count are no longer
    settable independently of the grid the heads were fused for. A reader that
    knows only about `BasicScheduler` returns `None` on those graphs, and every
    one of the three treats "could not read" as a failure -- which is what
    happened, in all three at once.

    So the rule lives here rather than three times:

      * `BasicScheduler` present -> its `steps` and its `scheduler`.
      * a `ManualSigmas` node -> the step count is `len(vector) - 1`, and the
        scheduler is **`manual`**. Added 2026-08-28 with the tail-weighted PDD
        partition, the first graph whose schedule is neither a
        `BasicScheduler` curve nor -- at the time -- a count the PDD node could
        emit. Reading it off the vector is not a convenience: it is the only
        place the count exists on that graph, and three checks went red at
        once when it did not.
        **Corrected 2026-08-31.** This said the node's SIGMAS output "only
        expresses counts that DIVIDE the 32-point grid". True when written on
        2026-08-28 and false since 2026-08-29, when `resolve_emit_steps` gained
        the envelope route -- six IS emittable now, as `[8,8,4,4,4,4]`. The
        graph still wires `ManualSigmas`, which remains correct and is graded
        against `partition_bounds` by `bench/check_distill_grid.py`. This was
        the fourth place carrying that withdrawn claim; the others were the
        node's `steps` tooltip, `docs/archive/h3_pdd.md`'s sweep table, and
        `check_distill_grid` itself, which was RED on a correct graph because
        of it.
      * neither -> `(None, None)`, and the caller decides whether that is a
        failure. It still is for every current caller.

    Reads an API graph (`{id: {"class_type", "inputs"}}`).

    **Every value goes through `resolve_widget`, so a LINKED widget reads as
    the value behind it.** The first version of this read `inputs.get("steps")`
    and accepted only an `int` or a `float`, which is the same blind spot the
    PDD rewiring exposed one level up: wire `steps` from a constant node and
    this returned `None` on a graph that is completely fine, and all three
    callers would have gone red. Nothing in the tree links a `steps` widget
    today; that is exactly when the reader is cheap to fix and free to verify,
    and `bench/check_graph_values.py` holds a synthetic graph that does.

    **The four resolver states collapse to `None` here, deliberately.** A
    caller of this function wants a number or a failure, and the states that
    are not RESOLVED all mean "no number": a computed step count is as
    unusable to `bench/check_distill_grid.py` as a broken link is. A caller
    that needs to tell those apart -- to report "this graph computes its step
    count" rather than "this graph is wrong" -- should call `resolve_widget`
    itself and read `GraphValue.reason`.
    """
    steps = scheduler = None
    manual_steps = None
    # A refine pass's scheduler is the refine pass's, not the graph's (added
    # 2026-09-25 with `audio_refine.py`): its steps are extra audio-only
    # evaluations, and read as the graph's they made a distilled arm look untiled.
    skip = refine_scheduler_ids(graph)
    for nid, n in list(graph.items()):
        if not isinstance(n, dict) or nid in skip:
            continue
        kind = n.get("class_type")
        if kind == "BasicScheduler":
            got = resolve_widget(graph, n, "scheduler")
            if got.ok and isinstance(got.value, str):
                scheduler = got.value
            got = resolve_widget(graph, n, "steps")
            if got.ok and isinstance(got.value, (int, float)):
                steps = int(got.value)
        elif kind == "ManualSigmas":
            got = resolve_widget(graph, n, "sigmas")
            if got.ok and isinstance(got.value, str):
                pts = [x for x in got.value.split(",") if x.strip()]
                if len(pts) >= 2:
                    manual_steps = len(pts) - 1
    if steps is None and manual_steps is not None:
        # `manual` rather than `simple`: the vector is an explicit non-uniform
        # partition, so calling it `simple` would assert an equality with
        # `calculate_sigmas` that is FALSE here by construction.
        return manual_steps, "manual"
    return steps, scheduler


def manual_sigmas(graph):
    """The explicit sigma vector a `ManualSigmas` node states, or None.

    The companion to the `manual` branch above, which returns only the COUNT.
    A caller grading whether that vector is on the LoRA's grid needs the values
    -- `bench/check_distill_grid.py` compares them against
    `pdd_math.partition_bounds`, which is the only honest grading for a
    schedule no scheduler produces.

    Goes through `resolve_widget` for the same reason everything else here
    does: a linked widget must read as the value behind it.
    """
    for n in list(graph.values()):
        if not isinstance(n, dict):
            continue
        if n.get("class_type") != "ManualSigmas":
            continue
        got = resolve_widget(graph, n, "sigmas")
        if got.ok and isinstance(got.value, str):
            try:
                vals = [float(x) for x in got.value.split(",") if x.strip()]
            except ValueError:
                return None
            if len(vals) >= 2:
                return vals
    return None


def graph_paths(workflows, pattern: str = "*.json", include_bench: bool = False) -> list:
    """Every shipped graph under `workflows`, in a stable order.

    `workflows` is the repo's `workflows/` directory as a `pathlib.Path`.
    Returns paths, sorted within each directory, root first.

    `include_bench=True` adds `workflows/bench/`. Pass it when the property
    being checked is true of ANY graph -- a model file that exists, a node id
    that resolves -- and leave it off when the property is about the shipped
    set, which is what schema grading is.
    """
    dirs = GRAPH_DIRS + (BENCH_GRAPH_DIRS if include_bench else ())
    out = []
    for sub in dirs:
        out += sorted((workflows / sub if sub else workflows).glob(pattern))
    return out
