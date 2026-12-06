# Paired Video Evaluation & Stacking Guide

Tool: [`bench/stack_eval_clips.py`](../../bench/stack_eval_clips.py)

Utility for building side-by-side or top-to-bottom comparison videos with synchronized playback and metadata overlays for blind and qualitative evaluations.

---


## Motion regime is part of a perceptual claim, not context for it

Added 2026-08-28, from an owner observation that turned out to be measurable and
to bear on judgements already made.

**Artifact severity in distilled arms tracks MOTION.** Comparing a coarse
partition against a fine one frame by frame with shot cuts masked, the effect
correlates with per-frame motion at **+0.676**, and the high-motion quartile
carries 1.18x the low-motion one.

**And this repo's scenes differ enormously in motion.** Measured on shipped
renders:

| scene | median motion | frames above 0.02 |
|---|---|---|
| market (t2v, wide, crowd) | 0.0142 | **47.6%** |
| dialogue, PDD 4-step | 0.0082 | 6.4% |
| dialogue, base 16-step | 0.0047 | **0.0%** |

**So a scene can be incapable of showing the defect being judged.** A dialogue
scene with zero high-motion frames cannot discriminate a motion-dependent
artifact, however carefully it is scored, however blind the process, and however
many seeds it gets. Blinding controls who knows which arm; it does nothing about
whether the content can express the difference.

**The rule.** A perceptual claim about a distilled arm states the motion regime
it was judged in. "Looks fine at 4 steps" on the dialogue corpus is a claim about
that corpus. If the question is whether a distillation holds up, the scene has to
contain the thing that breaks.

### Correction, same day: DELTA is the wrong axis for choosing a scene

The measurement above is real and unretracted. **Its label is wrong twice, and
the second one changes what you should do with it.**

**First, "motion" was a gloss.** What is computed is mean |frame[n] -
frame[n-1]| — frame-to-frame CHANGE, whatever causes it. No flow, no tracking.
A cut, a light switching on and a camera whip all score high with nothing
moving in the scene's own terms. Read every "motion" above as **delta**.
`bench/measure_clip_delta.py` is the instrument.

**Second, and worse: across shots, severity runs OPPOSITE to delta.** The owner
identifies shot 3 of the market scene — wide, crowd, crates of small coloured
fruit — as where ghosting and melting appear, and shot 2, a crate lift, as
"just ghosts a bit". Measured per shot on `text_to_video_pdd_4step_00007`, cuts
located by delta peak rather than assumed:

| shot | mean delta | spatial detail | change concentration |
|---|---|---|---|
| 1 | 0.0253 | 0.0632 | 32.4% |
| 2 — crate lift | 0.0252 | 0.0507 | 38.2% |
| **3 — crowd and fruit** | **0.0058** | **0.0666** | 64.6% |

The worst shot has **0.23x the delta and 1.32x the spatial detail** of the one
called nearly clean. The camera is locked and the stalls are static, so
frame-differencing reads a quiet shot where the eye reads a busy one.

**Both numbers survive because they measure different things.** The +0.676 is
WITHIN a clip, frame to frame, cuts masked — busier frames may well be worse
inside a shot. The table above is ACROSS shots. What does not survive is using
delta to choose a scene, which is what the rule above was for.

**The hypothesis, in the owner's correction of it.** First stated here as
"detail at the latent resolution limit" measured on the render. He corrected
the quantity the same evening: *"what i meant by ghosted fruit was.... theres
too much detail in whats being asked of the scene / frames being generated."*

**Demand, not result.** What matters is the fine structure the PROMPT asks to
be resolved, which is readable from the text before anything renders. Detail
measured on the output is the wrong quantity twice over: it is downstream of
the cause, and it is ambiguous between a plain scene and a destroyed one, since
ghosted fruit reads as low detail. A wide market shot demands each orange be
resolved in one or two latent cells where a stairwell closeup gives a face
hundreds, and fewer steps means less refinement at exactly that scale.

The arms, their outcomes and the duration control that confounded one of them
are written up in
[`research/pdd/2026-08-28_scene_complexity.md`](../research/pdd/2026-08-28_scene_complexity.md).

**Pre-registered predictions, written before the arms rendered.**

| arms | demand predicts | the account it beats |
|---|---|---|
| `h3_text_to_video_{aisle,sortline}_{short,long}` | long worse than short in **both** scenes, damage on the elaborated surfaces | length-of-conditioning: no consistent direction |
| market shot-count ablation | `shots12` best (lowest total demand), `shots13` worst | delta: `shots12` worst, being the all-high-delta arm |

The two rows oppose each other on `shots12`, which is what makes it worth
scoring first. And the demand pairs hold subjects, actions, camera moves,
dialogue and cut phrasing exactly, so they manipulate demand more cleanly than any
shot swap can — a shot swap necessarily changes content.

### Scored the same evening, then corrected within the hour

**Read the correction, not the first pass.** The first scoring here said
"delta won, demand was refuted", on the owner reading `shots13` as way better
than `shots12`. He then scored `shots12` too — *"great too. the box didnt
ghost... video and audio great"* — and **both** two-shot arms are good. The
comparison was never `shots13` against `shots12`; it is both of them against
the three-shot original.

| arm | prompted shots | delta | detail (output) | verdict |
|---|---|---|---|---|
| `00007` original | 3 | 0.0149 | 0.0635 | **bad** — ghosting, melting |
| `shots13` | 2 | 0.0122 | 0.0640 | great |
| `shots12` | 2 | **0.0209** | 0.0580 | great, the box did not ghost |

**Delta is refuted, and by the arm I had just called its confirmation.**
`shots12` carries the HIGHEST delta of the three and is fine. A delta account
has to call it the worst.

**Output detail gives no story either.** `shots12` is lowest and good,
`shots13` highest and good, the bad clip sits between them.

**Prompted shot count is the only clean split**, and it is the owner's own
reading: *"too much shit in one scene? so you make the stuff gigantic and it
loses its shit."* Three setups in fifteen seconds breaks; two does not.

**One measured complication, kept because it constrains the mechanism.**
`shots12` rendered an UNPROMPTED extra cut — peaks at frames 182 and 219,
where only 180 was asked for — so it delivered three visual segments and was
still fine. Whatever breaks the original is therefore not the number of
segments on screen. Total content DEMANDED across the clip survives that;
"how many shots got rendered" does not.

**What this costs the earlier entries on this page.** The "+0.676 severity
tracks delta" measurement is not retracted — it is within-clip and frame-level
— but delta has now failed twice as an across-clip account: once on the market
shots, once here. Do not choose or judge a scene by it.

**Status: one observer, three clips, one seed.** The split is clean and the
delta refutation is solid because it needs no scoring finesse — the
highest-delta arm is good. Everything else here is a candidate.

**The demand pairs are now the experiment, not a side one.**
`h3_text_to_video_{aisle,sortline}_{short,long}` vary exactly "how much is
being asked of one scene" at fixed shot count, holding subjects, actions,
camera moves, dialogue and cut times. They are the direct test of the owner's
reading, and unlike the shot ablation they cannot move delta and content
together by construction.

**This does not retire the dialogue scenes.** They remain the sharpest AUDIO
instrument available -- eight lines, seven speaker changes, two registers -- and
that is a different axis from the one above. The error is calling such a scene a
quality probe rather than an audio probe.

`docs/research/pdd/audio_under_pdd.md` has the measurements and the one thing
they cannot settle: the distilled dialogue arm shows MORE frame-to-frame change
than the undistilled one on the same prompt, which is either motion the base did
not generate or the artifact registering as motion.

## A stress scene is not a typical scene, and neither carries a default alone

> **Corrected 2026-09-18 (the owner): the fault below was ours, not the
> prompt's.** The bank declares the length each prompt was written for, and
> the noodle bar is a 107-frame prompt; every arm discussed here rendered it at
> 345. "It scripts a few seconds of action for a clip several times that long"
> describes what WE did to it. Rendered past its script, the model improvises,
> and the morph starts where the script ends. So this was not a stress scene
> in the sense this section means (a hard moment inside the prompt's own
> length); it was an out-of-distribution render, and it is retired at that
> length. What stands and what does not:
> `bench/results/2026-09-18_off_length_prompts.md`. The runner now refuses a
> bank prompt at a length its entry does not declare. The rest of the section,
> on what a stress scene may and may not decide, stands as written; read "the
> noodle bar" in it as "an over-length render".

Written 2026-09-17, after an evening in which the owner scored every noodle bar
stack and then asked whether the prompt just sucks. The answer was "partly",
and the parts are worth keeping because they say what a scene can and cannot
tell us while new defaults are being evaluated. The clips and verdicts are in
`bench/results/2026-09-17_sol_options_noodlebar_batch.md`.

**What makes a scene fragile, on any attention stack.** Two things, both
visible in `prompt_bank/t2va_noodle_bar.txt`:

- *It scripts a few seconds of action for a clip several times that long.* One
  customer steps up, gestures, says one line and lowers a hand; one cook nods
  and lifts a ladle. Nothing injects the duration into the model
  (`docs/prompting/prompting.md` section 15.2, and 3.3 for the frame grid), so the rest of the clip is the
  model's to fill, and what it fills with is undeclared people and motion.
- *Its hardest moment is structural.* A slow zoom-out keeps opening the bottom
  of the frame while a person has to arrive from off frame. Someone entering
  newly revealed space is the case a diffusion model fades in rather than walks
  in, and the artifact the owner saw sits exactly there: a figure morphing in
  at the bottom of the frame, duplicating, and dissolving a second or two later.

A tighter prompt would reduce both: say where the entering person starts, say
the rest of the street is empty, and either fill the timeline with beats or
shorten the clip.

**Why the scene is still worth keeping.** Same prompt, same seed: every arm
with plain token order morphed (both dense chains, both rotations, all three
token-routing presets, and the default rendered two days earlier), and the two
arms with Sol's `3d` token reorder did not. A scene that one candidate passes
and the others fail is a discriminating scene. That is what a stress scene is
for.

**What it must not be used for.** Choosing a default. One scene at one seed
says a candidate CAN matter; it does not say it matters in general, and this
pack has made that mistake once already: the market scene at seed 730451892
carried the kitchen-versus-sage question for two days on a missing hand that
did not reproduce on five other scenes, and whose prompt sentence named no one
doing the action (`bench/results/2026-09-15_block49_repro_batch.md`). A result
from a stress scene earns a panel, not a flip.

**The panel.** Four or five prompts from the bank chosen for DIFFERENT hard
moments (a person entering frame, hands with objects, on-screen text, fast
motion, a static shot), each at one seed, plain order against the candidate,
scored on one question at a time (for the reorder: does anything morph, yes or
no). A default moves when the panel agrees, and the record says which scenes
and what was asked.

**Two instrument lessons from the same evening.**

- *One character in a prompt is a different sample.* The runner scripts of
  2026-09-17 passed a bank prompt with its trailing newline; an earlier batch
  had passed it stripped; the two defaults of "the same scene and seed" were as
  far apart as two unrelated arms, and several stacks had been built with the
  older clip on top as the reference. Rows of a stack must share the prompt
  byte for byte, and the `prompt` in each clip's first-frame PNG is how to
  check (`bench/diff_clip_graphs.py` reads it; clips from before 2026-09-23
  also carry it in the mp4's own tags).
  Renders on this stack repeat bit for bit, so a PSNR of infinity between two
  clips is a usable identity test, and anything less is a different input.
- *An option that improves a capture metric does not thereby fix what the eye
  sees.* Rotation and balancing lower the INT8 error and are worth having; none
  of them touched this artifact. It comes from which tokens share a block, and
  the reorder is the only lever that changes that.

## Never test steering on `noir` (or one concept) alone

Added 2026-12-06 (owner rule). Repeatedly using `noir` as the default steering
or erasure test case is an anti-pattern:

- **`noir` is an unrepresentative proxy.** It collapses largely onto a chroma
  drop (`hsv_sat`) and shadow crush, so a change that looks fine on `noir` can
  still break material synthesis, melt geometry, cause visual bleed from audio
  or motion vectors, or over-correct already-clean scenes.
- **Required panel for steering / erasure / control-vector tests.** Pick a
  diverse multi-bus concept panel spanning unrelated mechanisms and scenes:
  1. **Material / medium transfer** (e.g. `claymation_stopmotion`,
     `crystallize_ice`, `watercolor_wash`, `knitted_wool_world`,
     `rubber_hose_1930s`).
  2. **Lighting / optics / film stock** (e.g. `cyberpunk_neon_rain`,
     `thermal_infrared`, `film_16mm_1974_neutral`, `look_amber_candlelight`,
     `golden_hour_glow`, `cursed_cctv`).
  3. **Physics / motion / environment** (e.g. `wind_tunnel_gale`,
     `env_torrential_rain_drench`, `heavy_blizzard`, `zero_gravity`).
  4. **Audio / acoustics** (e.g. `reverb_cathedral`, `whisper_asmr`,
     `operatic_bellow`, `pyro_klaxon_audio`) — verifying both audible shift and
     visual non-interference.
  5. **Already-clean negative control** when testing cleanup or Regime-B vectors
     (e.g. `de_llm_slop` on a naturally lit organic scene, not just an
     over-processed target scene).

## 1. Automatic Layout Optimization

The tool automatically detects canvas aspect ratio ($W/H$) to pick the optimal stacking layout:

| Canvas Geometry | Aspect Ratio ($W/H$) | Default Layout | Resolution Example | Display Rationale |
| :--- | :--- | :--- | :--- | :--- |
| **Widescreen / Landscape** | $\ge 1.2$ (16:9, 4:3, 3:2, 21:9) | **Vertical (Top / Bottom)** | $1344\times768 \to 1344\times1536$ | Side-by-side on wide clips creates unwieldy $2688\text{px}+$ ultrawide videos. Vertical stacking fits standard 1440p/4K displays cleanly. |
| **Portrait / Vertical** | $\le 0.9$ (9:16, 3:4) | **Horizontal (Side-by-Side)** | $768\times1344 \to 1536\times1344$ | Side-by-side combines two tall portrait videos into a balanced landscape 16:9/4:3 viewing frame. |
| **Square** | $0.9 < W/H < 1.2$ (1:1) | **Horizontal (Side-by-Side)** | $768\times768 \to 1536\times768$ | Side-by-side fits standard 16:9 desktop monitors. |

---

## 2. Common Usage Commands

### Standard Comparison (Auto-Layout):
```bash
python bench/stack_eval_clips.py clip1.mp4 clip2.mp4 -o comparison.mp4
```

### Labeled Comparison (e.g. Arm A vs. Arm B):
```bash
python bench/stack_eval_clips.py \
    clip1.mp4 clip2.mp4 \
    --label1 "Sol (tau 1.0)" \
    --label2 "sage dense" \
    -o comparison_labeled.mp4
```

### Force Layout Override:
```bash
# Force side-by-side regardless of aspect:
python bench/stack_eval_clips.py clip1.mp4 clip2.mp4 --layout horizontal

# Force top-to-bottom regardless of aspect:
python bench/stack_eval_clips.py clip1.mp4 clip2.mp4 --layout vertical
```

### Blind Evaluation Workflow:
Randomizes the assignment of Clip 1 and Clip 2, stamps anonymous overlays, and writes a sealed keyfile:
```bash
python bench/stack_eval_clips.py \
    arm_a.mp4 arm_b.mp4 \
    --blind \
    --keyfile internal/blind_key_test.json \
    -o eval_blind_comparison.mp4
```

---

## 3. The standard A/B process (since 2026-08-20)

`stack_eval_clips.py` is the presentation layer. The process around it, for
any comparison that is meant to be quoted:

1. **Render with `bench/run_graph_arms.py`**, arms alternating, `--runs N
   --seed S` so every arm sees the same seed per run index, `--warmup` on the
   first arm. Every row records its graph sha, patches, seed, `prompt_id` and
   substrate (including the power limit). One render per arm is two samples,
   not a comparison -- CLAUDE.md's different-sample rule -- so N is the number
   of seeds the claim needs, and for a perceptual claim that is many.
   **A manifest names a graph, not a render.** The graph is whatever the
   generator last built, so re-running an old manifest renders today's
   defaults; the row's graph sha is what actually ran. *Since 2026-09-15
   (`28d8ee5`)* every manifest that points at a default graph renders the
   kitchen-backend chain, and re-running one written before then is a
   different experiment from its record, not a repeat of it.
2. **Blind with `bench/blind_batch.py`**: neutral `clip_NN.mp4` copies under
   `Video/blind/<session>/`, a MANIFEST with row indices only, and a sealed
   key in `internal/blind_keys/<session>.json` (gitignored). For a two-arm
   session add `--pairs A,B`: the i-th clip of each arm, matched by run index,
   stacked by this tool's layout rule as `pair_NN.mp4` with "Clip 1" / "Clip 2"
   in a per-pair random order, which the key also records. The stack file
   carries no audio, but the scoring page plays the audio of the half the
   judge selects from that half's own single, in sync, and exports which
   halves were heard per pair (`pair_audio_heard`; since 2026-09-05, before
   which every pair was judged deaf). The singles carry the audio, copied
   from the muxed `-audio.mp4` the combine node wrote, and a single that
   would be silent refuses the batch unless `--silent-ok` says the graph
   saves no audio. Rows flagged
   `suspect_cache_hit` or `error`, or whose clip cannot be found, refuse the
   whole batch. The output root is `--output-root`, else `H3_COMFY_OUTPUT`,
   else the `--output-directory` the live server was launched with, read
   from its command line by `bench/_paths.py::comfy_output`; with none of
   the three it refuses rather than resolving against the local directory.
3. **Score before unblinding**, into a sheet written in advance (rubric first,
   then rows), one pass in the shuffled order. Only then open the key and
   write the per-arm aggregates to `bench/results/<date>_<session>_verdict.json`.
   A preference is a preference over distributions, stated that way.

For a single pair outside a session -- two clips that already exist -- the
`--blind --keyfile` form in section 2 is still right, with `-o` set to a
neutral name, since the default output name carries both input stems.

### What a matched seed does not match

Two riders on the different-sample rule, both established 2026-08-28. Neither
weakens step 1; both change what "matched" is allowed to mean.

**A matched seed does not match the audio stream when the arms differ in canvas
or length.** Noise for the video and audio streams is drawn from one seeded
generator consumed in order (`comfy/sample.py`), so the audio noise depends on
the video latent's element count. Two arms at one seed that differ in
resolution or frame count therefore differ in their audio noise as well as in
the knob under test. *Read from source, not measured.* Consequence for this
process: an arm pair that varies canvas or length is not a controlled
comparison of anything audible, and a session mixing canvases cannot pool its
audio judgements.

**The first run after a state change is not the arm's settled behaviour.** A
render has a warm-up transient; the first run after a configuration change
differs from what that configuration settles on, and it hits both arms of a
pair equally -- so a single matched pair reads exactly like a regression. This
is what `--warmup` on the first arm in step 1 is for, and it is the reason the
flag is not optional for a quoted comparison. *Reported by a peer session from
eight settled runs on the card, four per arm; not verified here.*

A corollary worth stating because it has caught people: **compare decoded
pixels, never file bytes.** The containers embed metadata -- the mp4 case was
already recorded here, and `SaveImage` embeds the prompt JSON the same way, so
two byte-different files can be pixel-identical.


### Scoring: the page and the joiner

Step 3's "sheet written in advance" is now a page written into the batch. The
rule it encoded is unchanged -- questions fixed before the first clip plays,
one pass in the shuffled order, key opened only afterwards -- but a markdown
table loses a row the moment the judge scrolls, so `bench/blind_batch.py`
writes `score.html` beside the clips instead.

`bench/blind_score_app.py` generates that page. It is self-contained -- inline
CSS and JS, no external request, relative video sources -- so it works opened
as a local file from the share. It reads the batch's MANIFEST, the rubric file
and the brief file, and **nothing else**: not the sealed key, and not the
JSONL, whose rows carry the arm label in a field.

- **Pairs are the primary view** and the page opens on them. A pair asks what
  differs between the two halves and which way it goes, as free text, plus
  quick tags clicked per half and one coarse verdict. There is no numeric
  scale on a pair: a stack shows two different samples, and the thing a judge
  can report about them is the difference, not a rating of each.
- Singles are secondary. They carry the audio, which the stacks do not, and
  anything wrong with one clip on its own.
- The rubric is a JSON file -- `bench/rubrics/default.json`, or
  `bench/rubrics/scales.json` for the 1-5 form. `--brief-file` puts the
  session's brief at the top of the page, collapsed.
- Answers are held in the browser per session, so a reload loses nothing.
  "Export scores" writes `scores_<session>.json` and prints the same JSON into
  a textarea, because a page opened as a local file cannot always start a
  download.

### What the judge records, and what to ignore (written with the owner, 2026-09-05)

The owner asked, across three sessions, what actually matters on the page.
This is the answer, and the brief of every future session should point here
rather than restate it.

**The two halves of a pair are two samples, not one clip rendered two
ways.** The trajectory diverges at frame zero under any change to the
sampler's inputs (`CLAUDE.md`, "A rendered clip cannot A/B a numerical
change"), so two arms at one seed differ in composition, blocking, faces and
line delivery before either arm's quality is in play. **Composition
differences count, framed as prompt adherence** (owner's decision,
2026-09-05 evening, after scoring three sessions): a half whose scene makes
less sense for the prompt (the orchestra behind the singer, the suspect
behind the chaser, a menu across a wall) has adhered less, and that is a
loss for its arm, recorded in the text so the join can separate adherence
from rendering quality. Until that evening this section said to ignore
composition as sample divergence; the three 2026-09-05 verdict records were
first read that way and their notes say so. Rendering quality is judged
beside adherence: texture and skin, text legibility, motion coherence,
flicker, brightness, audio clarity and level, sync. The question to answer
is "which of these two would I rather have received for this prompt, and
why", and the text says which kind of loss it was. One pair per scene is one sample; the read is across
the session's scenes, and a rung that loses on four scenes for the same
defect is a finding where a rung that loses one pair on composition is
noise. The text field is how the join tells the two apart.

**Pairs, in order of importance.**

1. **Hear.** Under each stack a row reads "Hear: Clip 1 / Clip 2 / neither"
   and starts on neither; the stack itself is silent. Click a half and its
   own single's audio plays in sync. Hear both before a verdict. Which
   halves were heard is exported and the join carries it per pair.
2. **What differs, and which way.** The field the verdict record is built
   from. One or two plain sentences naming the defect and the half it is
   on: "Clip 2's sign text melts by the end, Clip 1 holds it; skin on 2
   looks waxy; otherwise the same." Not a description of the scene, which
   both halves share by construction.
3. **Verdict**, one of four. *Same* means the judge looked and would not
   care which half they got; a pixel difference is assumed and is not what
   the word means. *Can't tell* means no judgement could be formed: the
   halves differ but neither is better, or the pair gave nothing to hold on
   to. The tally counts them apart because they say opposite things: a run
   of *same* says the arm is free, a run of *can't tell* says the test was
   uninformative and points at the scene or the arm design.
4. **Per-half quick tags** are optional shorthand. *good*, *not good* and
   *off* mean something on a half. *same* and *can't tell* on a half mean
   nothing: the pair tab reuses the singles' option list, which is a rubric
   defect recorded in `docs/next_steps.md`; the join ignores those two
   tags on a half, and a judge should put them in the verdict only.

**Singles.** Anything wrong with one clip on its own, and **always the
audio**, because the stacks cannot carry it: quieter, muffled, desynced,
missing. Also whatever would be noticed without a comparison: melted text, a
collapsing face, a hard cut, a frozen figure, flicker. *Reject outright* is
for garbage only.

**What to watch for, per lane.** A session's brief names its own list; the
standing ones are the defects the owner named blind on the shipped PDD8 rung
on 2026-09-03 (brightness, compressed skin texture, melted on-screen text,
shaky framing) for any PDD session, and for any Sol session the things a
routing policy can break: motion smearing, background figures going static,
texture in the dark, on-screen text.

**Then export**, save into the session's folder as `scores_<session>.json`
(paste the textarea into a file if the download is refused), and say it is
there; `bench/score_session.py` does the rest.

### The lean pairs-only session (2026-09-29, owner)

The page above asks for a free-text difference, per-half tags and a verdict on
every pair, then asks again about each single. The owner found that slow and
unclear, and the two per-half `same` and `can't tell` tags meaningless on their
own (they are, as item 4 above says). For a comparison whose question is "does
this arm change what I would rather watch", use the lean form:

- `bench/blind_score_app.py --pairs-only --pair-rubric bench/rubrics/pair_preference.json`
  scores the pairs only. The singles stay in the batch as each half's audio and
  are not shown to the judge; the export carries `pairs_only`, and
  `bench/score_session.py` then does not ask for them.
- One required question per pair: **which would you rather have received for
  this prompt**, `Clip 1 better`, `Clip 2 better` or `same` (you would not care
  which you got). It is the standard forced-choice preference with a tie option,
  over picture and sound together. `can't tell` is gone: it separated "looked and
  did not care" from "no judgement possible" and the judge could not tell them
  apart either. A run of `same` is the arm being free.
- Optional: an audio preference (`didn't listen` is an answer), one line on why,
  and a flag for something broken in either clip. No per-half tags, no scales.
- The joiner tallies only the `verdict` question; `audio` is kept per pair and
  per contest (`other_choices`), `broken` per pair.
- Build it with one `--pairs` per contest, then regenerate the page with the flags
  above (`blind_batch.py` writes the default page). When the arms have one row per
  scene, the labels are per scene and so are the contests: read the aggregate over
  scenes by arm from `by_pair`. The blinding, the sealed key and the
  score-before-unblinding rule are unchanged, and so is the different-sample rule:
  a preference over distributions, one pair per scene is one sample.
- Not built: an identical-clip control pair (the same clip on both sides, which
  should come back `same`), the usual way to see how often a judge picks a side
  by position alone. It needs a duplicate of an arm's output on the share.

### Predictions before the verdict: the PDD bake pair as the worked example

A session's brief should say, before anyone scores, what the arm changes,
what should therefore move, what should not, and how the result reads either
way. The judge can then be wrong in a named way. The bake pair
(`pdd_bake_2026-09-05`, manifest `bench/pdd_bake_arms.json`) is the first
session written this way, with the bake lane's predictions folded in on
2026-09-05:

- **What the arm changes, once.** Every int8 backbone linear in all fifty
  blocks is quantised once from the release weights plus the PDD delta,
  instead of dequantised, patched and requantised with stochastic rounding
  on every cast. Nothing else moved: adaln patch, head bank, refiner patch,
  schedule, seed, prompt, sage alone. So the merged half equals the baked
  half plus a small random weight perturbation on every backbone linear,
  about the size of the checkpoint's own quantisation error
  (`research/merge_requantisation.md`;
  `data/results/2026-08-31_merge_realisation_pdd.json`), spread uniformly.
- **Should move if the hypothesis holds**: the defects that look like added
  quantisation noise. Compressed or waxy skin, melted or ringing on-screen
  text, a brightness or contrast shift, lost fine detail in hair, fabric and
  grain, banding in smooth gradients. Improved on the baked half and the
  hypothesis holds; identical and the merge noise is below what one sample
  shows.
- **Should NOT move**: anything the eight-step partition owns, which the
  bake does not touch. Motion smear on fast action, flicker at block
  boundaries, shaky framing, temporal coherence (`CLAUDE.md`, "PDD quality
  is governed by the sigma schedule's coarseness"). If those clear on the
  baked half, suspect a sample difference, not the bake.
- **Audio is in the pair.** The audio tokens run through the same backbone
  linears, so merge noise perturbs the audio stream exactly as the video.
  Listen for high-frequency dullness or hiss, smeared transients, sibilance;
  speech content and sync should not change. Level is a measurement, not a
  judgement: `bench/measure_clip_loudness.py` on the outputs record, beside
  the verdict. If the ladder's "a bit quieter" on PDD8 was merge noise, the
  baked clip's level moves toward the sage floor's; if not, the level
  belongs to the heads or the schedule (`research/pdd/audio_under_pdd.md`).
- **How "same" reads.** Merged-versus-baked judged *same* at one seed is a
  success on hygiene regardless (exact weights, no stochastic dependence,
  one artifact, no per-cast requantise), a small success on cost, and a
  null on the hypothesis only in the weak sense: the merge noise's visible
  effect is not larger than one sample's variation. The stronger reading is
  the triangle: baked against the sage floor at the same seed, beside
  merged against sage, which the 2026-09-03 ladder already judged (merged
  lost every scene). Baked reading same-as-sage where merged read worse is
  the positive result even when the direct pair reads *can't tell*; baked
  also losing to sage on the same defects says the defects are the
  schedule's, and the next lever is the partition, not the weights.
- **Priming, a caution for the next brief.** Do not name the expected
  defects to the judge before the pair verdict; put them in the singles'
  questions. A judge primed to look for melted text finds it in one half.
  The three briefs built on 2026-09-04 and 2026-09-05 do name the four
  PDD8 defects up front; their verdict records should say so.

**`--pairs` repeats.** A session with more than two arms is judged as one
reference arm against each of the others at matched seeds, one `--pairs` per
contest. `pair_NN` numbering runs continuously across contests so the judge
cannot read the contest off a filename, and the same two arms twice is refused
in either order.

`bench/score_session.py` is the only place the key is opened, and it opens it
only once the scores exist. It joins the export with
`internal/blind_keys/<session>.json` into
`bench/results/<date>_<session>_verdict.json`: per contest, the verdict tally
resolved through the key, so "Clip 1 better" becomes whichever arm actually sat
in slot 1, with `same` and `can't tell` counted apart; per arm, the tag counts,
the notes and the flags; per clip, its row, seed and graph. It refuses a scores
file that does not cover the batch, naming what is missing, unless `--partial`;
refuses a key whose session name is not the scores' session; and refuses to
write an absolute path into the record.

**That file is the only place grades live, and the mistake is worth naming
because someone made it on 2026-09-08.** A peer session looking for the
sage-versus-dense result opened `bench/results/<date>_<session>_arms_judged.jsonl`
instead, which is the RENDER record: arms, timings and the judge's free-text
notes, with no scores in it. Its clips tab reads `n_scored 0`, and they came
within one step of reporting that the comparison had been staged and never
graded, when it existed and answered the question being asked. Grades are in
the verdict json; the judged jsonl is what was rendered and what the judge
said, not what the judge decided. An empty result from the wrong artifact
looks exactly like a real absence.

A contest tally is a preference over distributions, not a per-pair verdict, and
the record carries that reading in its own field. Blinding controls who knows
which arm; it does not make two samples comparable.

```bash
H3_COMFY_OUTPUT=<share> python bench/blind_batch.py \
    --jsonl bench/results/<date>_<session>.jsonl \
    --session <session> --shuffle-seed <n> \
    --pairs ref,other --pairs ref,another \
    --brief-file <brief.txt>

# open <share>/Video/blind/<session>/score.html, score every item, Export scores

python bench/score_session.py --scores scores_<session>.json
```
