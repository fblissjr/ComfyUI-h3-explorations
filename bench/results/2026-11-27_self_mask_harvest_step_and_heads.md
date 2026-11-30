# Self-Mask Sensor: Controls, Harvest Step, One Head, a Second Reading, and Two People (`2026-11-27`)

Six read-only probe passes and thirteen routed renders asking why the `text_phrase` self-mask lags a moving
subject, and what fixes it. Plain-English summary and what to build next:
[`docs/wiki/self_attention.md`](../../docs/wiki/self_attention.md).

**Short version.** On a small figure crossing a locked-off wide shot, the shipped reading (all heads, blocks
`35 + 40`, first sampler step) does not follow the figure. Subtracting a control map and judging frames against
the whole clip do not fix it. Reading two or three steps later does, but routing that starts that late no longer
changes the figure. One head at block `45` (head `43` of `56`) already marks the figure at the first step, and it
was the best head probed on three clips it was not chosen on. Reading the mask once more on the first routed
pass keeps it on her for the whole walk (section 8). With two people in frame that head marks both, and the
region prompt, not the target words, decides which one changes (section 9).

## 1. Conditions

- **Card and code:** `RTX 4090` (`24 GB`); pack working tree between `19a47212` and `cf53cb9c` (the
  `text_phrase` harvest path in [`steering/live_policy.py`](../../steering/live_policy.py) is identical at both);
  ComfyUI core `7c78b5641`. Run in-process after `POST /free` on an idle `:8188`.
- **Recipe (all runs):** `minimax_h3_fl2va_pruned_int8_convrot` + Pika H3 Flex LoRA (`MiniMaxH3LoRABranch`,
  strength `1.0`) + `MiniMaxH3SigmaShift(12.0, 3.0)` + `comfy kitchen attention` + `MiniMaxH3Sol`; `lcm`, six
  steps on `ManualSigmas "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"`; text-to-video (no frame
  wired), `1344x768`, `141f`. Prompt, seed `730451892`, and router settings copied from the Gemini session's
  scratch runner for the `2026-11-26` Track 2 arms `c0_walk_base` / `c2_walk_woman_coat_replay_e024`
  ([`2026-11-26_h3_4sensor_calibration.md`](2026-11-26_h3_4sensor_calibration.md) section 6).
- **Reading:** [`bench/probe_h3_sensors.py`](../probe_h3_sensors.py) attached last, unmodified. Per-head and
  single-head variants replace one method on the recorder or the harvester in the probe process only; no repo
  file was changed.
- **Builds for sections 8 and 9:** the arms there need `harvest_heads` and `reharvest` on
  `attach_self_mask_router`, so they ran from a worktree build of the pack: `f1`, `f2` and the two-person probe on
  `488e3a8b`; `h1..h3` and `i1..i3` on `66605ac8` (the same plus a `harvest_contrast` option that `h3` uses and
  that was not landed; kept on branch `claude-self-mask-contrast`); `j1` on the rebased build that landed as `1368f40d`.
- **Scripts, prompts, arrays, metrics (untracked):** `data/self_mask_probe_2026-11-27/` (`run_control_probe.py`,
  `run_late_harvest.py`, `run_head43.py`, `run_reharvest_two_subjects.py`, the `analyze_*.py` files,
  `two_people.py`, `prompts/`, `*.npz`, `*.json`).
- **Clips, sheets, reports:** `$H3_OUTPUT_DIR/Video/self_mask_late_harvest_2026-11-27/`
  (`compare_harvest_step_and_head_grid.mp4` stacks every walk arm with its mask;
  `compare_harvest_step_and_head_sheet.png`, `control_words_sheet.png` and `two_people_sheet.png` are the stills).

### How each number is measured

- **Where the subject is.** The camera is locked off, so the per-pixel median over time is the empty scene; pixels
  that differ from it are the subject and its cast shadow (`data/self_mask_probe_2026-11-27/analyze_control_probe.py::coat_patch_truth`, largest
  connected blob per latent step). Each routed arm is scored against the subject in its own clip.
- **`covered`**: share of the subject's patches under the mask. **`on subject`**: share of the mask's mass on the
  subject's patches grown by one patch. The subject is about `4%` of the frame in every clip here, so `0.04` on
  subject is chance.
- **`band AUC`**: inside the rows the subject ever occupies, how well the raw map separates subject patches from
  the rest, per latent frame (`0.5` is chance). A map that is merely high near the ground earns nothing.
- **`peak hit`**: share of latent frames where the map's strongest column inside that band is within a tenth of
  the frame width of the subject.
- **`coat-colored`**: share of the walker's pixels with the coat's red; the base clip is the reference, lower
  means transformed.
- **early / late**: latent steps starting before frame `72` / from frame `72` on. Masks use the shipped
  `synthesize_4d_attention_mask` at `threshold_z = 1.80` unless a row says otherwise.

## 2. This probe reproduces the masks the walk arms harvested

Rebuilding the mask from the probe's own maps gives the same `coverage_mean`, `hard_coverage_mean`, `peak_xy`,
`centroid_xy` and `bbox_xyxy` as both run reports, to every printed digit, for `c1` (`"woman"`, `1.35`) and `c2`
(`"woman, crimson, coat"`, `1.80`): `data/self_mask_probe_2026-11-27/metrics.json::reproduction`.

## 3. First step, shipped blocks: two fixes that did not work

Three target words, step `0`, blocks `35 + 40`, scored on `c0_walk_base`.

| Map | Whole-frame AUC early / late | On subject early / late | Covered early / late |
| :--- | :-: | :-: | :-: |
| As shipped | `0.621` / `0.526` | `0.129` / `0.052` | `0.344` / `0.054` |
| Minus the mean of all text rows | `0.541` / `0.441` | `0.091` / `0.016` | `0.139` / `0.009` |
| Minus eight function words | `0.490` / `0.435` | `0.058` / `0.007` | `0.033` / `0.001` |
| Minus nine scene words | `0.611` / `0.524` | `0.141` / `0.064` | `0.425` / `0.097` |
| As shipped, frames judged against the whole clip | not applicable | `0.132` / `0.054` | `0.304` / `0.060` |

- **Control subtraction makes the first-step mask worse.** The all-text map does not light the arch openings the
  target map lights (`control_words_sheet.png`, rows 1 and 2), so there is nothing generic to take out.
- **Judging against the whole clip changes nothing.**
- **The mask is offset as well as late:** its centroid sits at `y = 0.654` while the walker is centered near
  `0.83`.

## 4. The same words follow her two steps later

Three target words, blocks `35 + 40`, inside her band, on `c0_walk_base`.

| Sampler step | Band AUC early / late | Peak hit | Minus all text: band AUC early / late | Minus all text: peak hit |
| :-: | :-: | :-: | :-: | :-: |
| `0` | `0.594` / `0.491` | `0.375` | `0.597` / `0.493` | `0.400` |
| `1` | `0.733` / `0.626` | `0.750` | `0.757` / `0.647` | `0.700` |
| `2` | `0.742` / `0.794` | `0.850` | `0.827` / `0.799` | `0.925` |
| `3` | `0.809` / `0.754` | `1.000` | `0.859` / `0.790` | `1.000` |
| `4` | `0.774` / `0.715` | `0.950` | `0.839` / `0.768` | `1.000` |
| `5` | `0.789` / `0.711` | `0.950` | `0.852` / `0.749` | `1.000` |

- The all-text map alone never follows her at any step (band AUC `0.46..0.60`, peak hit `0.15..0.40`), so it is a
  fair control, and from step `2` on subtracting it helps a little.
- **By word.** At step `0` no word follows her (band AUC `0.39..0.68` for all `31` words read). By step `2` the
  words about the subject and what she does all do (`woman` `0.706 / 0.786`, `walks` `0.806 / 0.795`, `footsteps`
  `0.813 / 0.765`, `lone` `0.796 / 0.756`), and the scene words point away from her (`arches` `0.213 / 0.193`,
  `limestone` `0.133 / 0.131`, `stones` `0.158 / 0.135`). The subject noun is not the best locator among them.
  (`data/self_mask_probe_2026-11-27/tracking.json`.)

## 5. A later harvest gives a better mask and a weaker edit

Router settings as `c2` (`"woman, crimson, coat"`, `1.80`, `early_0_24_shield`, `replay_step0 = True`, chrome
region prompt). Only `start_percent` changes, which moves the step the router harvests and first routes on.
Each arm scored in its own clip.

| Arm | Covered early / late | On subject early / late | Mask `y` | Coat-colored at `f24 f48 f72 f96 f120` |
| :--- | :-: | :-: | :-: | :--- |
| `c0_walk_base` (no routing) | not applicable | not applicable | not applicable | `0.488 0.580 0.667 0.571 0.603` |
| `c2` harvest at step `0`, as shipped | `0.471` / `0.069` | `0.275` / `0.085` | `0.654` | `0.331 0.393 0.461 0.669 0.690` |
| `e1` harvest at step `0`, block `45` head `43` only | `0.705` / `0.500` | `0.438` / `0.447` | `0.872` | `0.395 0.009 0.015 0.483 0.617` |
| `d1` harvest at step `1` (`start_percent = 0.15`) | `0.745` / `0.462` | `0.407` / `0.460` | `0.799` | `0.036 0.235 0.274 0.351 0.484` |
| `d2` harvest at step `2` (`start_percent = 0.30`) | `0.785` / `0.908` | `0.339` / `0.498` | `0.825` | `0.456 0.619 0.660 0.583 0.580` |
| `d3` harvest at step `3` (`start_percent = 0.45`) | `0.864` / `0.649` | `0.448` / `0.464` | `0.802` | `0.347 0.473 0.570 0.530 0.519` |

- **`d2` and `d3`: the mask is on her and she stays a woman in a crimson coat.** Routing that begins at step `2`
  or later does not change her look with this isolation mode.
- **`d1` is the only late-harvest arm that keeps a partial effect across the walk.**
- **`e1` gives the strongest effect of any arm through `f72`** (whole figure, not only head and shoulders), then
  she reverts. In `c2` and `e1` she ends farther right than in the base clip (`x = 0.88` at `f120` against
  `0.79`): routing changes how fast she walks, and the mask was read from an unrouted pass, so it trails her.
- Read from stills (`compare_harvest_step_and_head_sheet.png`); not judged on playback.

## 6. One head at block `45` marks the subject at the first step

On `c0_walk_base`, step `0`, masks from different head choices (`data/self_mask_probe_2026-11-27/analyze_blocks.py`, `data/self_mask_probe_2026-11-27/analyze_heads.py`).

| Mask from | Covered early / late | On subject early / late | Mask `y` |
| :--- | :-: | :-: | :-: |
| Blocks `35 + 40`, all heads (shipped) | `0.344` / `0.054` | `0.129` / `0.052` | `0.654` |
| Block `40`, all heads | `0.425` / `0.092` | `0.181` / `0.101` | `0.691` |
| Block `45`, all heads | `0.009` / `0.002` | `0.072` / `0.026` | `0.663` |
| Block `45`, head `43` only | `0.952` / `0.925` | `0.437` / `0.491` | `0.871` |

- **The all-head average at block `45` yields almost no mask**, which agrees with the earlier record's "periodic
  horizontal RoPE stripes" at `S0 B45` ([`2026-11-26_h3_4sensor_calibration.md`](2026-11-26_h3_4sensor_calibration.md)
  section 2). The clean signal is inside that block, in one head.
- **At blocks `30` and `35` no head follows her at step `0`.** Heads that score well on the early half score badly
  on the late half (correlation `-0.88` and `-0.60` across the `56` heads): they prefer a side of the frame.
- **Picking heads beats random sets only where heads agree across the two halves.** Eight heads picked on one half
  and scored on the other, against `200` random sets of eight: no gain at step `0` at any block read; a gain
  beyond the random sets' 95th percentile at, for example, block `45` from step `2` and block `30` at step `3`
  (`data/self_mask_probe_2026-11-27/heads.json`).

### Held out: three clips the head was not chosen on

Head `43` was chosen on `c0_walk_base`. Step `0`, per-head readings at blocks `35, 40, 43..48`.

| Clip | Mask from | Covered first / second half | On subject first / second half | Band AUC |
| :--- | :--- | :-: | :-: | :-: |
| `g0` walk prompt, seed `20261127` | shipped `35 + 40` | `0.513` / `0.132` | `0.205` / `0.116` | `0.607` |
| | block `45` head `43` | `0.994` / `0.946` | `0.369` / `0.376` | `0.839` |
| | block `45` heads `43, 40, 34` | `0.963` / `0.858` | `0.485` / `0.601` | `0.860` |
| `g1` man, yellow raincoat, right to left | shipped `35 + 40` | `0.328` / `0.190` | `0.300` / `0.192` | `0.580` |
| | block `45` head `43` | `0.889` / `0.869` | `0.647` / `0.592` | `0.813` |
| | block `45` heads `43, 40, 34` | `0.926` / `0.796` | `0.535` / `0.591` | `0.831` |
| `g2` child, green jacket, gallery, right to left | shipped `35 + 40` | `0.148` / `0.045` | `0.229` / `0.072` | `0.566` |
| | block `45` head `43` | `0.721` / `0.991` | `0.461` / `0.418` | `0.842` |
| | block `45` heads `43, 40, 34` | `0.739` / `0.990` | `0.609` / `0.595` | `0.872` |

- On all three, head `43` at block `45` ranks first of `56` at its block and is the best single head across all
  eight blocks read (`data/self_mask_probe_2026-11-27/generalize.json`).
- Two of the three subjects move right to left, so it is not a left-to-right habit.

### It follows the subject more than the words

Block `45`, head `43`, on `c0_walk_base` (`data/self_mask_probe_2026-11-27/analyze_h43_words.py`).

| Step | Rows scored against | Band AUC | Covered | On subject |
| :-: | :--- | :-: | :-: | :-: |
| `0` | the three target rows | `0.818` | `0.936` | `0.467` |
| `0` | the mean of all text rows | `0.789` | `0.920` | `0.415` |
| `0` | the target rows' share among all text rows | `0.753` | `0.861` | `0.464` |
| `2` | the three target rows | `0.892` | `0.976` | `0.512` |
| `2` | the mean of all text rows | `0.845` | `0.911` | `0.569` |

The head marks her almost as well against text in general as against her own words. On a clip with one subject
that is a good mask. Whether it can tell two subjects apart by word is not tested here.

## 8. Reading the mask again on the routed pass

Walk prompt and seed, router settings as `c2`, harvest from block `45` head `43`. `reharvest` reads the same head
again while the first routed pass runs (peek only) and uses that mask from the next step. Each arm scored in its
own clip; the mask columns describe the last mask the run held.

| Arm | `reharvest` | Covered early / late | On subject early / late | Mask `y` | Coat-colored at `f24 f48 f72 f96 f120` |
| :--- | :--- | :-: | :-: | :-: | :--- |
| `e1` | `off` | `0.705` / `0.500` | `0.438` / `0.447` | `0.872` | `0.395 0.009 0.015 0.483 0.617` |
| `f1` | `first_routed_step` | `0.907` / `0.878` | `0.441` / `0.478` | `0.863` | `0.015 0.016 0.010 0.003 0.005` |
| `f2` | `every_step` | `1.000` / `0.983` | `0.416` / `0.472` | `0.651` | `0.000 0.000 0.000 0.000 0.004` |

- **One extra reading is enough.** In `f1` she is changed on every frame measured, where `e1` reverts from `f84`.
- **Reading on every pass also holds her, with a larger mask that sits higher** (coverage `0.137` / `0.156`
  against `0.104` / `0.124` for `f1`). `first_routed_step` is the tighter of the two.
- **The second reading is free at this scale:** sampling took `75.4 s` (`e1`), `79.6 s` (`f1`) and `74.0 s` (`f2`).
- **`j1` repeats `f1` on the build that landed** (rebased onto `eb02b2c6`): every figure in the `f1` row came out the same to the printed digit
  (`data/self_mask_probe_2026-11-27/late_harvest_metrics.json`).

## 9. Two people in frame

Prompt `data/self_mask_probe_2026-11-27/prompts/p3_courtyard_woman_and_man_crossing.txt`: a woman in a crimson
coat walks left to right while a man in a yellow raincoat walks right to left; they pass mid-frame. Each walker is
tracked from the side they enter on (`data/self_mask_probe_2026-11-27/two_people.py`), so the reading does not
depend on how they look after an edit. Steps where they overlap are left out.

### The head finds people; other heads tell them apart

Unrouted base clip, step `0` (`data/self_mask_probe_2026-11-27/two_people_heads.json`). `her vs him` asks whether
the map for her words minus the map for his words ranks her patches above his (`0.5` is chance).

| Mask from | Woman covered | Man covered |
| :--- | :-: | :-: |
| Shipped `35 + 40`, all heads, her words | `0.211` | `0.020` |
| Block `45` head `43`, her words | `0.827` | `0.744` |
| Block `45` head `43`, his words | `0.833` | `0.855` |
| Block `45` head `43`, her words minus all text | `0.615` | `0.145` |
| Both must agree: block `45` head `43` (her words) and block `46` head `13` (her minus his) | `0.549` | `0.000` |

- **Head `43` marks both people whichever words it is read against** (people-vs-background AUC `0.765`, first at
  its block; her-vs-him `0.719`).
- **Heads that tell them apart by word exist and are different heads:** block `46` head `13` (`0.914`), block `48`
  head `3` (`0.897`), block `48` head `29` (`0.885`), block `47` head `17` (`0.873`). They are poor at finding
  people at all (`0.58..0.62`). **They were picked on this clip and are not validated on another.**

### In the renders, the region prompt picks who changes

All arms: block `45` head `43`, `reharvest = "first_routed_step"`, unless the row says otherwise. The region
prompt is the chrome figure "striding briskly from left to right" (her direction) or the same text with "from
right to left" (his). `still red` / `still yellow` are means over the clean steps; the base clip is the reference.

| Arm | Target words | Region prompt says | Woman still red | Man still yellow | Last mask covers woman / man |
| :--- | :--- | :--- | :-: | :-: | :-: |
| base clip | not applicable | not applicable | `0.672` | `0.542` | not applicable |
| `h1` shipped reading, no second reading | hers | left to right | `0.520` | `0.540` | `0.195` / `0.025` |
| `h2` | hers | left to right | `0.010` | `0.486` | `0.842` / `0.644` |
| `i1` | his | left to right | `0.123` | `0.497` | `0.877` / `0.705` |
| `i2` | his | right to left | `0.429` | `0.040` | `0.707` / `0.833` |
| `i3` | hers | right to left | `0.356` | `0.067` | `0.727` / `0.775` |
| `h3` her words minus all text | hers | left to right | `0.175` | `0.420` | `0.646` / `0.327` |

- **The mask covers both people in every single-head arm, and one person changes.** Which one follows the
  direction named in the region prompt (`h2` and `i1` change her; `i2` and `i3` change him) and not the target
  words (`i1` used his words and changed her; `i3` used hers and changed him).
- **`h2` is the cleanest:** she is changed for the whole clip and he is close to the base clip.
- **With the region prompt pointing his way, her coat reads less red than in the base clip** though on the stills
  she is still the woman in the crimson coat (`two_people_sheet.png`); the mask is on her too, so some spill is
  likely.
- **The contrast against all text (`h3`) narrowed the mask and weakened the edit on her without sparing him
  more,** so that option was not landed.

## 10. What these runs cannot say

- **One kind of shot:** one or two small figures crossing a locked-off wide frame, one checkpoint and LoRA, one
  canvas and length. No still subjects, no close-ups, no `MiniMax-H3-Image`, no `ref2va`.
- **The two-person finding rests on one prompt and one seed,** and the two region prompts differ only in the
  direction they name. Whether another cue in the region prompt (a color, a size) picks a person the same way is
  not tested.
- **One seed per clip**, and one routed render per arm.
- **Every routed arm used `1×` routing on a subject below the size that route is meant for.** The subject is about
  `4%` of the frame, and [`self_steering.md`](../../docs/wiki/self_steering.md) section 3 sends a target that small
  through `MiniMaxH3EditGuider` with the harvested mask and no region prompt (`edit_guidance.py::_effective_raw_mask`).
  That route was not tried with block `45` head `43`. The Gemini lead pointed this out on reading this record; the
  new take in section 11 and the late-harvest arms that changed nothing in section 5 may both follow from it.
- **The subject finder includes her cast shadow** and cannot be used on a moving camera or a still subject.
- **Raw scores, not attention weights:** no softmax over all keys was computed.
- **`coat-colored` measures red pixels**, which is a proxy for "still looks like the base walker"; the edit was
  read on stills and not on playback.

## 11. Read later on close-up stills

Three sheets cut from the clips at full size, in `$H3_OUTPUT_DIR/Video/self_mask_late_harvest_2026-11-27/`:
`walk_closeup_sheet.png` (lower part of the frame at `f36 f72 f96 f120`), `two_people_closeup_sheet.png` (the same
at `f48 f76 f84 f110`) and `walk_upper_right_zoom.png` (base, `f1` and `f2` at `f72 f96 f120`). Stills, not
playback.

- **A routed render is a different take of the scene, not the base clip with the subject changed.** In every
  routed walk arm the walker is larger in frame than in `c0_walk_base`. The courtyard differs in detail too: `f1`
  and `f2` have hanging lamps in arches where the base clip has none (the base has one, in the arch left of the center
  door; corrected in section 13) and a downpipe on the wall that the base clip does not have, and `f2`
  has a bar across the right-hand arches that neither of the other two has. Section 5's "routing changes how fast
  she walks" is too narrow a reading: where she is differs because the whole shot differs.
- **The arms that changed her least are the ones nearest the base shot.** `d2` and `d3` (section 5) leave her as
  filmed. Whether the edit can take without the shot changing was not tested.
- **The target words do not pick who changes, but they show in how complete the change is.** `i1` (his words, her
  direction) carries a red patch behind the chrome figure on all four frames. `i3` (her words, his direction)
  keeps a yellow collar on all four and a human head on the earlier ones. `h2` and `i2`, whose words name the
  person the region prompt describes, show neither. This agrees in direction with the `still red` and
  `still yellow` columns in section 9. One seed, four frames per arm.
- **The person who is not changed is not the person in the base clip either:** in `i2` and `i3` the woman's coat
  is darker and longer than in `p3_two_people_base`, and `i2` is framed closer.

## 12. Phase 0: `B45 H43` SelfMask → `2× MiniMaxH3EditGuider` (`k1`, `k2`) — Holding the Base Take Still

Tests the size rule noted in section 10 (`~4%` subject routed through `MiniMaxH3EditGuider` instead of `1×`
`SpatialVisualQRRuntime`), on the same walk prompt, `WALK_PURE_CHROME_PROMPT`, seed `730451892`, `1344×768`, `141f`,
6-step Pika recipe, with **zero pack code changes** (`attach_self_mask_router(..., region_conditioning=None,
harvest_blocks=[45], harvest_heads=[43], replay_step0=False, reharvest="off")` → `MiniMaxH3EditGuider(scale=1.95,
first_step=1, last_step=3, streams="video_only", mask=None)`). Runner & JSON:
`data/head_atlas_2026-11-27/run_phase0_edit_guider.py`, `phase0_edit_guider_metrics.json`. Clips & close-up sheets:
`$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/` (`phase0_walk_closeup_sheet.png`, `phase0_courtyard_zoom_sheet.png`,
`phase0_full_and_mask_sheet.png`).

Note on red-coat threshold: this section uses the pixel HSV/RGB dominance check (`r > 65`, `r - max(g,b) > 22`,
`r > 1.35 * max(g,b)`) inside the walker's own `coat_patch_truth` blob on `672×384` frames across all four rows
(including `c0_walk_base` and `f1` re-scored identically for direct comparison); `upper_courtyard_mae` measures pixel
MAE vs. `c0_walk_base` on the top `55%` of the frame (arches, chimneys, roof, shadow line), and `ground_ring_mae`
measures pixel MAE in a 2-patch ring around the base walker blob.

| Arm | Time | `upper_courtyard_mae` | `in_subject / far_bg MAE` | `ground_ring_mae` | `walker_x` at `f24 f48 f72 f96 f120` | `coat_red` at `f24 f48 f72 f96 f120` |
| :--- | :-: | :-: | :-: | :-: | :--- | :--- |
| `c0_walk_base` (plain) | — | `0.00` | `0.00 / 0.00` | `0.00` | `0.096 0.250 0.405 0.604 0.787` | `0.028 0.033 0.046 0.073 0.137` |
| `f1` (`1×` B45 H43 reharvest) | `79.6 s` | `22.05` | `29.01 / 19.01` (`1.53×`) | `19.52` | `0.046 0.248 0.443 0.675 0.887` | `0.017 0.013 0.023 0.008 0.027` |
| `k1` (`2× EditGuider`, `d0`) | `96.2 s` | `6.32` | `39.26 / 7.04` (`5.58×`) | `8.59` | `0.113 0.258 0.399 0.588 0.771` | `0.012 0.011 0.012 0.021 0.017` |
| `k2` (`2× EditGuider`, `d1`) | `87.5 s` | `6.98` | `42.61 / 8.32` (`5.12×`) | `12.42` | `0.111 0.251 0.403 0.586 0.765` | `0.001 0.000 0.000 0.000 0.001` |

- **The base courtyard take holds (`phase0_courtyard_zoom_sheet.png`):** Both `k1` and `k2` keep the exact base
  framing, terracotta roof tiles, uncropped chimneys, clouds, and shadow diagonal, with none of `f1`'s added
  hanging lamps or corner downpipe (`upper_courtyard_mae`: `6.32 / 6.98` vs. `22.05` for `f1`).
- **The walker stays locked to the base scale and stride (`phase0_walk_closeup_sheet.png`):** Where `f1` grew ~`1.5×`
  taller and drifted ahead (`x = 0.887` at `f120`), `k1` and `k2` stay at the same height and horizontal pace as
  `c0_walk_base` (`x = 0.771 / 0.765` vs. `0.787`), so Step-0 `B45 H43` stays aligned across all `141f` with
  `reharvest="off"`.
- **`k1` (`dilation_passes=0`) vs. `k2` (`dilation_passes=1`):**
  - `k1` (`cov = 0.0648`, `covered = 0.739 / 0.770`, `on_subject = 0.469 / 0.524`) gives the cleanest ground ring
    (`8.59`) and tightest `in/bg` contrast (`5.58×`), **but leaves her head/hair partly brown/human** across
    `f36..f120` because the undilated Step-0 mask stops just below her head on several frames.
  - `k2` (`cov = 0.1253`, `covered = 0.922 / 0.921`, `on_subject = 0.345 / 0.363`) produces a **complete head-to-toe
    chrome android** on every sampled frame (`coat_red <= 0.001`). Even though the dilated green mask extends onto
    surrounding cobblestones (`phase0_full_and_mask_sheet.png`), the stones themselves stay clean (only a mild cyan
    glow at boot contact; `ground_ring_mae = 12.42`).
- **Caveat:** Verified on full-res close-up stills and quantitative metrics; motion smoothness and audio still need
  playback inspection (`k2_walk_b45_h43_edit_guider_d1_00001-audio.mp4`). One prompt, one seed.

## 13. Phase 0, a second reading

`data/self_mask_probe_2026-11-27/analyze_phase0_second_reading.py` on `k1`, `k2` and `c0_walk_base`, and the sheet
`phase0_second_reading_diff_sheet.png` in `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/`. Arrays and stills, not
playback. Neither clip has been listened to.

| Reading | `c0_walk_base` | `k1` | `k2` |
| :--- | :-: | :-: | :-: |
| Coat-colored, median over every frame (the measure of sections 5 and 8) | `0.570` | `0.021` | `0.000` |
| Frames above `0.15`, of `141` | `127` | `0` | `0` |
| Mask cells exactly zero | not applicable | `0.876` | `0.756` |
| Mask cells above `0.5` | not applicable | `0.065` | `0.125` |
| Pixels that differ from the base for the whole clip by more than `10` / `20` / `40` | not applicable | `0.206` / `0.083` / `0.024` | `0.262` / `0.115` / `0.032` |
| Sound, rms | `0.0094` | `0.0116` | `0.0149` |
| Sound, loudness envelope against the base: at zero shift / best within `0.3 s` | not applicable | `0.215` / `0.235` | `0.064` / `0.350` |

- **The change holds on every frame** by the earlier sections' measure, in both clips.
- **The shot holds in layout, not in detail.** Arcade, roof, framing and her path match the base clip. Fixtures do
  not: at `f72` the base clip has a hanging lantern in the arch left of the center door, and `k1` and `k2` have a
  small barred window there and no lantern. Fine texture differs across the frame.
- **Those differences do not come from the mask,** which is exactly zero on most cells. Outside the mask each step
  follows the plain prompt's prediction, and that prediction is made on a picture whose masked part has changed.
- **The sound did not hold the way the picture did.** With `streams="video_only"` the soundtrack is a different
  take from the base clip's, and louder. Whether the footsteps still land on her steps cannot be told from an
  envelope; it has to be listened to.
- **`coat_red` in section 12 is not the `coat-colored` of sections 5 and 8.** The rule and the area it is taken
  over differ (the base clip reads low in section 12 and high in section 5), so those columns do not compare
  across sections.
- **Correction to section 11:** the base clip does have one hanging lamp. The routed `1×` arms have lamps in
  arches where the base has none.

## 14. Phase 0 on playback: the figure's size, its stride, and the footsteps

The owner watched and listened to `k1` and `k2` on `2026-11-27` and accepted `k2`: the figure is meant to be chrome
all over, and nothing sounded off. This section checks a playback description of the two clips against the files
and answers the question section 13 left open. The two arms differ in `dilation_passes` only
(`data/head_atlas_2026-11-27/run_phase0_edit_guider.py`, `ARMS`); each pass grows the mask by one patch in every
direction within a latent step, before the threshold (`steering/live_policy.py::synthesize_4d_attention_mask`).

Script: `data/self_mask_probe_2026-11-27/analyze_phase0_playback_claims.py` (figures in
`phase0_playback_claims.json` beside it); sheets from `make_phase0_size_and_gait_sheets.py`. Sheets, under
`$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/`: `phase0_size_same_box_sheet.png` (the same crop box on all three
clips, with the base figure's head and feet rows drawn in green), `phase0_gait_strip_f30_f68.png` and
`phase0_gait_strip_f70_f108.png` (her legs, every second frame).

| Reading | `c0_walk_base` | `k1` | `k2` |
| :--- | :--- | :--- | :--- |
| Sideways position minus the base's, median over `141` frames (share of width) | n/a | `0.001` | `-0.002` |
| Top of the figure above the top of the base figure, median (px of `768`) | n/a | `44` | `64` |
| Mask value where the new figure's head is, median | n/a | `0.121` | `0.559` |
| Mask value on the new figure's torso / legs, median | n/a | `1.000 / 0.819` | `1.000 / 0.994` |
| Cyan share of the figure's pixels, median | `0.000` | `0.172` | `0.154` |
| Footstep sounds found in the clip | `12` | `10` | `10` |
| Frames between footstep sounds, median | `11.0` | `13.7` | `13.7` |
| Frames per step read from the picture | readings disagree | `14` | `14` |
| How tightly the sounds bunch at one point of the step (`0` scattered, `1` locked) | cannot tell | `0.598` | `0.692` |

- **Her path holds.** The figure is at the base walker's sideways position on every frame, in both arms.
- **Her size does not.** The chrome figure is a taller body than the woman it replaces: its head sits above the
  base head row on every frame of the sheet, and its legs are long and bare where hers were under a coat. Section
  12's line that `k1` and `k2` stay at the base figure's height does not hold; its line about horizontal pace does.
- **That is why `k1` kept a human head.** The mask was read for the shorter woman. Without the extra ring it is
  nearly off where the taller figure's head ends up, so there the plain prompt still decides and draws a woman's
  head. With one ring the mask is about half on at the head. A replacement taller than its target needs the
  headroom.
- **The footsteps follow the new figure, in both arms.** The sounds come at the rate of the chrome figure's own
  steps (three readings of the picture agree: leg spread, motion in the lower body, silhouette area) and bunch at
  one point of each step. This matches what the owner heard. It also explains section 13's low envelope match
  with the base: the new figure takes fewer, longer steps, so its footsteps are fewer and further apart.
- **The sound follows the picture even with `streams="video_only"`.** That setting keeps the edit prompt's sound
  prediction out; it does not keep the sound from following a changed picture.
- **The base clip's own footsteps:** cannot tell from these readings. With a long coat and dark boots the stride
  readings on the base disagree with each other. The gait strips are there for the eye.
- **Cyan is there, on both arms,** and none on the base. `k2` has more of it low on the figure than `k1`, which
  fits the wider mask reaching the ground at her feet.

What this cannot say: one clip, one seed, one edit prompt that swaps the whole body. An edit that should keep her
body (a different coat) has not been tried through this route. The stride readings are proxies; the point of the
step where the sounds bunch is not shown to be the instant a foot lands.

## 15. Two people through the edit guider, a second reading

The Gemini lead ran the two-person prompt through the `k2` recipe with two edit prompts
(`data/head_atlas_2026-11-27/run_phase0b_two_people_edit_guider.py`, figures in `phase0b_two_people_metrics.json`
beside it): `p3_k2_paired_woman`, the base prompt with her noun phrase swapped and his sentence untouched, and
`p3_k2_single_chrome`, the single-walker chrome prompt, which does not mention him. The runner's settings match
`k2`'s, the seed is the base clip's, and both arms get the same mask (the harvest is on the first pass, before the
edit prompt is used).

Script: `data/self_mask_probe_2026-11-27/analyze_phase0b_second_reading.py` (figures in
`phase0b_second_reading.json` beside it). Sheets, under `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/`:
`phase0b_man_same_box_sheet.png` (the man in the same box on every arm, green lines at the base coat's top and
hem), `phase0b_crossing_sheet.png` (`f72` to `f96`), `phase0b_back_wall_zoom.png` (`f20`).

| Reading | `h2` (`1×`) | `p3_k2_paired_woman` | `p3_k2_single_chrome` |
| :--- | :--- | :--- | :--- |
| Frames with his coat, of the base's `127` | `131` | `129` | `0` at his position |
| His coat's sideways position minus the base's, median / largest (share of width) | `0.0005 / 0.160` | `-0.005 / 0.017` | n/a |
| His coat's area against the base's, median | `1.02` | `1.31` | n/a |
| His coat's hem below the base's, median (px of `768`) | `4` | `17` | n/a |
| Top of the changed figure above the base woman's, median (px) | `70` | `41` | `65` |
| Mean difference from the base inside the base man's patches | `37.18` | `30.92` | `28.98` |
| Mean difference from the base outside both walkers' patches | `19.49` | `7.81` | `8.57` |
| Pixels differing from the base for the whole clip by more than `10` / `20` / `40` | `0.436 / 0.238 / 0.120` | `0.192 / 0.070 / 0.023` | `0.236 / 0.092 / 0.024` |
| Mask cells exactly zero / above `0.5` | n/a | `0.733 / 0.143` | `0.733 / 0.143` |

- **The words of the edit prompt decide who changes, keeps, or goes.** The mask covers both people in both arms.
  With his sentence kept he stays; with a prompt that leaves him out he is gone on every frame and the stones
  where he walked are empty. This is section 9's finding again, through the other route.
- **In the paired arm he is in the base man's place, at the base man's height, on the base man's timing.** His
  coat's position follows the base's on every frame.
- **He is not the base man.** The base coat ends at the thigh; in the paired arm it is a fuller coat that reaches
  the knee, and the face differs (`phase0b_man_same_box_sheet.png`). Inside his patches the paired arm differs
  from the base about as much as the arm where he is erased. The mask covers him, so the edit acts on him too; a
  sentence left untouched keeps what he is, not how he was drawn.
- **Outside the two walkers the frame holds the way it did on the walk clip,** and far closer to the base than the
  `1×` arm. Small fixtures still move: at `f20` the paired arm has a hanging lantern in an arch of the back wall
  where the base and the single-prompt arm have none (`phase0b_back_wall_zoom.png`).
- **The changed figure is taller than the base woman in every arm,** the `1×` arm included.
- **Not shown by these arms:** that the head's mask is what holds the frame. Neither arm has a mask-off twin, so
  the edit guider alone might do the same. The single-prompt arm shows that the mask does not protect a person it
  covers; it does not show what happens to him with no mask at all.

For playback: the crossing from `f84` to `f96` in the paired arm (how the two overlap, and a patch of yellow beside
her legs at `f88`), and the right edge of the single-prompt arm around `f32` to `f48`, where a little foreground
flickers on the empty stones.

## 16. Mask-Off Control Twins (`walk_mask_off` and `p3_paired_mask_off`) — What the `B45 H43` Mask Actually Buys

Tests the missing control flagged in section 15: runs the exact same `2× MiniMaxH3EditGuider` settings (`scale=1.95`,
`first_step=1`, `last_step=3`, `streams="video_only"`, `mask=None`, seed `730451892`, `1344×768`, `141f`, 6-step Pika)
with **no `MiniMaxH3SelfMaskRouter` and no mask** on both the single-walker prompt (`WALK_PURE_CHROME_PROMPT`, twin of
`k2`) and the paired two-person prompt (`p3_paired_chrome_prompt`, twin of `p3_k2_paired_woman`).

Runner & metrics: `data/head_atlas_2026-11-27/run_mask_off_twins.py`, `mask_off_twins_metrics.json`. Clips &
comparison sheets under `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/`: `walk_mask_off_00001-audio.mp4`,
`p3_paired_mask_off_00001-audio.mp4`, `mask_off_walk_compare_sheet.png`, `mask_off_p3_full_sheet.png`,
`mask_off_p3_closeup_sheet.png`. All arms inspected directly on both comparison sheets and MP4 playback.

| Pair | Arm | Time | `upper_courtyard_mae` | `full_mae` | Pixels differing `> 10` / `> 20` / `> 40` | Subject color reading | Sound `rms` (env corr `0 / best`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :--- | :--- |
| Walk | `c0_walk_base` | — | `0.00` | `0.00` | `0.000 / 0.000 / 0.000` | `0.081` med (`33f > 0.15`) | `0.0094` (`1.000 / 1.000`) |
| Walk | `k2` (`B45 H43` `d1` masked) | `87.5 s` | **`6.98`** | **`9.89`** | **`0.261 / 0.115 / 0.035`** | `0.001` med (`0f > 0.15`) | `0.0149` (`0.064 / 0.350`) |
| Walk | `walk_mask_off` (no mask) | `96.4 s` | **`28.65`** | `25.45` | **`0.610 / 0.383 / 0.176`** | `0.000` med (`0f > 0.15`) | `0.0169` (`0.078 / 0.359`) |
| Two people | `p3_two_people_base` | — | `0.00` | `0.00` | `0.000 / 0.000 / 0.000` | woman `0.672` / man `0.542` | `0.0134` (`1.000 / 1.000`) |
| Two people | `p3_k2_paired` (`B45 H43` `d1` masked) | `98.1 s` | **`6.24`** | **`9.25`** | **`0.192 / 0.083 / 0.040`** | woman `0.000` / man `0.568` | `0.0117` (`0.185 / 0.380`) |
| Two people | `p3_paired_mask_off` (no mask) | `88.1 s` | **`18.36`** | `18.13` | **`0.480 / 0.250 / 0.109`** | woman `0.000` / man `0.530` | `0.0117` (`0.305 / 0.543`) |

*(Note: the walk rows' `coat_colored_med` uses the runner's `r > 55 & r > 1.45*g & r > 1.45*b` check on `672×384` frames across all three walk rows consistently; the `p3` rows use `two_people.py`'s exact tracker and red/yellow rules.)*

- **`EditGuider` alone does not hold the courtyard — even on a verbatim paired prompt.**
  - On the unpaired walk prompt (`mask_off_walk_compare_sheet.png`), dropping the mask collapses the `11` narrow
    upper balcony arches into `5` giant wide arches, deletes both chimneys, and rewrites the pale sky into deep blue
    with clouds (`upper_courtyard_mae`: `28.65` vs. `6.98`, **`4.1×`** worse; `> 40` pixels `17.6%` vs. `3.5%`, **`5×`** worse).
  - Even on the verbatim paired two-person prompt (`mask_off_p3_full_sheet.png`), dropping the mask still collapses
    the `11` narrow upper arches into `6` wide arches and hallucinates a new arched center wall niche
    (`upper_courtyard_mae`: `18.36` vs. `6.24`, **`2.94×`** worse; `> 20` pixels `25.0%` vs. `8.3%`, **`3×`** worse).
- **The `B45 H43` Step-0 mask is what locks the building architecture** in both arms, preserving all `11` upper
  arches, chimneys, sky, and framing with zero SAM and zero boxes.
- **Exact division of labor on `p3`:** The `B45 H43` mask protects the **courtyard**; the **paired prompt** keeps the
  **man** yellow (though as section 15 notes, because `B45 H43` masks both walkers, the man's coat length and face
  still re-draw under the paired edit). Separating the two walkers inside the mask itself remains the direct reason
  to test whether layers `46–48` (`B46 H13`, `B48 H3`, `B48 H29`) generalize on held-out scenes.
- **Caveat:** One courtyard setting, one seed, and one high-contrast chrome edit at `scale=1.95`; a lower `scale`
  or gentler wardrobe-only edit has not been tested mask-off.

## 17. The mask-off twins, scored with the readings of sections 14 and 15

Same scripts as those sections, run on the twins of section 16
(`data/self_mask_probe_2026-11-27/analyze_phase0b_second_reading.py`, figures in `mask_off_p3_second_reading.json`
beside it; `analyze_phase0_playback_claims.py`, figures in `mask_off_walk_playback_claims.json`).

| Reading, paired two-person prompt | `p3_k2_paired_woman` (masked) | `p3_paired_mask_off` |
| :--- | :--- | :--- |
| His coat's sideways position minus the base's, median / largest (share of width) | `-0.005 / 0.017` | `-0.005 / 0.020` |
| His coat's area against the base's, median | `1.31` | `1.25` |
| His coat's hem below the base's, median (px of `768`) | `17` | `16` |
| Top of the changed figure above the base woman's, median (px) | `41` | `46` |
| Mean difference from the base inside the base man's patches | `30.92` | `35.80` |
| Mean difference from the base outside both walkers' patches | `7.81` | `17.12` |
| Pixels differing from the base for the whole clip by more than `10` / `20` / `40` | `0.192 / 0.070 / 0.023` | `0.481 / 0.237 / 0.092` |

- **All of the mask's benefit is outside the walkers.** The rest of the frame is what separates the two columns.
- **Inside the mask nothing is protected.** The man is redrawn the same way with the mask and without it: the same
  place, the same longer coat. The same goes for her size.
- **A target for the next sweep that can be read off this table:** a mask that covers her and not him should bring
  his coat back to the base's, with the area reading near one and the hem at the base row. Such a mask can be tried
  from a script through the edit guider's own `mask` input (`edit_guidance.py`), with no change to a node.
- **The footsteps do not depend on the mask.** The walk twin has the same count of footstep sounds as `k2`, at the
  same frames. The change in the sound comes with the edit, not with the mask.
- **What the twins compare is a mask against no mask.** They show a mask is needed. That this head's reading is the
  one to use, over the shipped reading, rests on sections 5 and 8, where the shipped reading loses her late in the
  clip, and on one kind of shot.

## 18. Sweep 1A (`2026-11-30`): Held-Out `"Who Is Who"` Head Rotation + Zero-Man Two-Stage `EditGuider` on `p3`

Runs `data/head_atlas_2026-11-27/run_sweep1a_who_is_who.py` (`1344×768`, `141f`, 6-step Pika, seed `730451892`,
total GPU run ~`7.5 min`).

- **Part 1 (read-only Step-0 probes across blocks `43..49` × `56` heads = `392` heads, zero routing)** on three
  brand-new two-subject prompts (`data/head_atlas_2026-11-27/prompts/`):
  - `s1_courtyard_swapped`: blue parka man (`L→R`, 1st named) vs. orange dress woman (`R→L`, 2nd named).
  - `s2_gallery_child_elder`: emerald green jacket child (**`R→L`, 1st named**) vs. charcoal suit elderly man
    (**`L→R`, 2nd named**) — flips entry side relative to prompt order to break the `first-named == left` confound.
  - `s3_plaza_cyclist_dog`: crimson jersey cyclist (`L→R`, 1st named) vs. golden retriever dog (`R→L`, 2nd named).
- **Part 2 (value of a her-only zero-man mask on `p3`, zero node changes):** intersects `B45 H43` with `p3`'s
  top-4 word-splitting heads (`B46 H13`, `B48 H3`, `B48 H29`, `B47 H17`; `thr=1.35`, `dilation_passes=1`) strictly
  limited to `k2`'s support `(k2_mask > 0)`, and passes the mask into `MiniMaxH3EditGuider(..., mask=...)` on both
  the paired prompt (`p3_twostage_paired`, `88.8 s`) and the unpaired `WALK_PURE_CHROME_PROMPT` that omits the man
  (`p3_twostage_single_chrome`, `88.1 s`).

**Tracker audit catch on `s2`:** On `s2_gallery_child_elder`, `data/self_mask_probe_2026-11-27/two_people.py::track`
failed on the polished gallery floor: at `k=9` (`f032`), the child entered alone from the right beside a floor
reflection, so the tracker assigned the child to `woman` (leftmost of two right-side blobs) and swapped tracks again
after crossing (`merged=0`), inverting `s2`'s initial raw print (`0.379`). Re-scoring `s2` with an explicit
green-jacket / dark-suit truth tracker (`data/head_atlas_2026-11-27/analyze_sweep1a_verified.py`, `19` strictly
monotonic clean steps `k=11..22, 30..37`, visually verified on
`$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/s2_verified_tracker_overlay.png`, alongside zero-swap overlays for
`s1` `34` clean steps and `s3` `31` clean steps) writes `data/head_atlas_2026-11-27/sweep1a_heldout_heads_verified.json`.

### Part 1 — Held-Out Head Generalization (`392` Heads Across `B43..49`, `1,000`-Draw Random Controls)

| Head (`p3` rank) | `p3` (orig) | `s1` (blue man L / orange woman R) | `s2` (**flipped**: child R / elder L) | `s3` (cyclist L / dog R) | Held-out mean (`raw A-B`) | Held-out `sm_A / sm_B` (no contrast phrase) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`B45 H43` (Stage 1 movers)** | `#1` | `0.755` (`#1/56`) | `0.830` (`#1/56`) | `0.824` (`#1/56`) | `0.803` (`#1/392` movers) | n/a |
| **`B46 H13` (`p3 #1`)** | `0.914` | **`0.894`** | **`0.924`** | **`0.900`** | **`0.906`** *(rand `p99=0.866`)* | **`0.752`** *(`#1/392`, `p99=0.726`)* |
| **`B48 H3` (`p3 #2`)** | `0.897` | **`0.878`** | **`0.914`** | **`0.895`** | **`0.896`** | `0.694` |
| **`B48 H29` (`p3 #3`)** | `0.885` | **`0.881`** | **`0.878`** | **`0.902`** | **`0.887`** | `0.713` |
| **`B47 H17` (`p3 #4`)** | `0.873` | `0.826` | `0.888` | `0.830` | `0.848` *(top-4 `0.884` vs `p99=0.786`)* | `0.660` |

- **Exact 1-2-3 head replication out of `392` heads:** The same three heads selected on `p3` (`B46 H13`, `B48 H3`,
  `B48 H29`) ranked **#1, #2, #3 out of `392` heads** across `s1..s3`, including standalone on flipped **`s2`**
  (`0.924 / 0.914 / 0.878`), ruling out a left-vs-right spatial shortcut. `B45 H43` ranked `#1` for generic movers on
  all three clips (**7 for 7 clips** across sections 6 and 18).
- **Zero-shot held-out two-stage mask coverage (`analyze_sweep1a_verified.py`, fixed `p3` top-4 heads, `thr=1.35`,
  `d1`, `k2`-gated, zero tuning on `s1..s3`):**
  - `B45 H43` alone (`k2`): covers both subjects (`A_cov / B_cov`: `s1 0.891/0.807`, `s2 0.936/0.841`, `s3 0.989/0.984`).
  - Contrastive **`raw(A - B)`**: isolates Subject A cleanly (`s1 0.870/0.102`, **`s2 0.961/0.095`**, **`s3 0.889/0.002`**)
    and **`raw(B - A)`** flips onto Subject B (`s1 0.228/0.905`, **`s2 0.019/0.932`**, `s3 0.356/0.997`).
  - **Single-phrase text-only softmax (`sm_A` / `sm_B`, no contrast phrase):** even when z-scored strictly inside
    `k2 > 0` (`B46 H13`), bystander leakage remains high (`A_cov / B_cov`: `s1 0.658/0.402`, `s2 0.694/0.457`,
    `s3 0.773/0.527`). Explicit `contrast_phrase` (`A - B`) cuts bystander coverage by `5×–400×` without needing a
    full-vocab softmax.

### Part 2 — Real-Silicon Zero-Man Mask on `p3` (`2× EditGuider`)

Scored with `data/self_mask_probe_2026-11-27/analyze_phase0b_second_reading.py`
(`data/head_atlas_2026-11-27/sweep1a_part2_second_reading.json`, `sweep1a_part2_metrics.json`) and inspected on full
MP4 playback plus `$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/sweep1a_second_reading/`
(`phase0b_man_same_box_sheet.png`, `phase0b_crossing_sheet.png`, `phase0b_back_wall_zoom.png`) and
`sweep1a_p3_twostage_closeup_sheet.png`.

| Reading (Section 15/17 script) | `p3_k2_paired` (`B45 H43` both) | **`p3_twostage_paired` (her-only)** | `p3_k2_single_chrome` (`B45 H43` both) | **`p3_twostage_single_chrome` (her-only, omits man)** |
| :--- | :-: | :-: | :-: | :-: |
| Frames with his coat (of base `127`) | `129` | **`128`** | `6` *(erased)* | **`127`** *(100% saved)* |
| His coat `cx` minus base median | `-0.0049` | **`-0.0003`** | n/a | **`+0.0018`** |
| His coat area ratio vs. base (median) | `1.31` | **`1.11`** | n/a | **`1.12`** |
| His coat hem below base (median px) | `+17.0` | **`0.0`** | n/a | **`+3.0`** |
| Mean diff inside `man` patches | `30.92` | **`15.13`** | `28.98` | **`17.24`** |
| Mean diff outside both walkers (`rest`) | `7.81` | **`6.98`** | `8.57` | **`8.01`** |
| Whole-clip pixels differing `>10 / >20 / >40` | `0.192 / 0.070 / 0.023` | **`0.174 / 0.060 / 0.015`** | `0.236 / 0.092 / 0.024` | **`0.206 / 0.073 / 0.020`** |
| `woman_still_red` (`two_people.py`) | `0.000` | **`0.000`** | `0.000` | **`0.000`** |
| Audio `rms` / env corr (`0 / best` vs. base) | `0.0117` (`0.185 / 0.380`) | `0.0133` (`0.251 / 0.550`) | `0.0160` (`0.324 / 0.324`) | `0.0091` (`0.446 / 0.446`) |

- **Meets the section 17 target on both arms:** In `phase0b_man_same_box_sheet.png`, both two-stage arms keep the
  base man's own face, mustache, thigh-length yellow coat (`0.0 px` / `+3.0 px` hem offset vs. `+17.0 px`), and
  stride phase across `f024..f132` — **including `p3_twostage_single_chrome`, whose edit prompt omits him
  entirely** (`127/127` frames saved vs. erased under `k2`), with zero unchanged red patches on the woman.
- **Observed visual limitations:**
  - Right at crossing overlap (`f092` on `phase0b_crossing_sheet.png`), `p3_twostage_paired`'s chrome torso briefly
    turns translucent over the man's yellow coat before separating cleanly by `f096`. `p3_twostage_single_chrome`
    did not ghost at `f092`, though its chrome figure grew taller (`-72.5 px` vs. `-43.0 px`).
  - At `f020` (`phase0b_back_wall_zoom.png`), both two-stage arms drew a hanging lantern in the center arch above
    the door where `p3_two_people_base` had none; small fixtures outside an `85.9%` exact-zero mask can still shift
    through global self-attention context.
  - Still tested on moving subjects on locked-off wide shots only; static objects, close-ups, moving cameras, and
    real-silicon renders on `s1..s3` remain untested.

## 19. Track A (`2026-11-30`): Live Single-Pass `contrast_phrase` Harvesting (`steering/live_policy.py`) — Held-Out `s2`/`s3` + Wardrobe Swap

Landed optional `contrast_phrase` / `contrast_indices` / `contrast_heads` (`DEFAULT_CONTRAST_HEADS = ((46, 13), (48, 3), (48, 29), (47, 17))`) /
`contrast_threshold_z` on `steering/live_policy.py::attach_self_mask_router` and `synthesize_contrastive_4d_mask`
(`78b0b0a5`, verified offline via test #16 in `bench/check_live_policy.py`; zero node UI schema changes).

Validated end-to-end on real silicon with **zero pre-saved masks** (`data/head_atlas_2026-11-27/run_option_a_live_twostage.py`,
`option_a_live_metrics.json`, `option_a_p3_wardrobe_second_reading.json`; clips & sheets under
`$H3_OUTPUT_DIR/Video/head_atlas_2026-11-27/`): `attach_self_mask_router(..., region_conditioning=None,
harvest_blocks=[45], harvest_heads=[43], threshold_z=1.80, contrast_threshold_z=1.35, dilation_passes=1,
contrast_phrase=...)` → `MiniMaxH3EditGuider(..., scale=1.95, first_step=1, last_step=3, streams="video_only", mask=None)`
(`1344×768`, `141f`, 6-step Pika, seed `730451892`).

| Live Arm | Time | Live mask `target / bystander` cov (`exact_zero`) | `target / bystander / rest / upper` MAE vs. base | Audio `rms` (`base -> edit`), env corr | Visual & Crossing Check (MP4 + close-up sheets) |
| :--- | :-: | :-: | :-: | :-: | :--- |
| **`s2_live_child_to_chrome`** (flipped: child `R→L` vs. elder `L→R`) | `91.0 s` | **`0.961 / 0.095`** (`0.844`) | `31.93 / 8.42 / 4.72 / 3.88` | `0.0118 -> 0.0112` (`0.748`) | Child turns child-sized chrome/cyan android cleanly; elder in charcoal suit, statue, paintings, and oak reflections hold pixel-tight; clean `f084` crossing (`option_a_s2_live_child_to_chrome_sheet.png`) |
| **`s3_live_cyclist_to_chrome`** (cyclist `L→R` vs. golden retriever `R→L`) | `88.5 s` | **`0.889 / 0.002`** (`0.905`) | `42.94 / 13.28 / 8.68 / 9.38` | `0.0012 -> 0.0011` (`0.634`) | Cyclist + bike turn chrome + glowing cyan; golden retriever untouched (`bystander_cov = 0.002`) across full clip including `f052` crossing; small wall lamp appeared on right-hand facade (`option_a_s3_live_cyclist_to_chrome_sheet.png`) |
| **`p3_live_wardrobe_blue_coat`** (crimson → royal-blue wool coat vs. yellow man) | `88.3 s` | **`0.779 / 0.001`** (`0.860`) | `16.26 / 12.62 / 5.03 / 5.13` | `0.0134 -> 0.0109` (`0.745`) | Woman's coat turns royal blue (`red 0.672 -> 0.022`, `blue = 0.519`) with **zero ghosting at `f088..f092`**, exact base man, and **zero hallucinated center lantern at `f020`** (`option_a_p3_wardrobe_second_reading/`) |

- **Wardrobe-only swap resolves the figure-height question (Sections 14 & 16):** Running
  `data/self_mask_probe_2026-11-27/analyze_phase0b_second_reading.py` on `p3_live_wardrobe_blue_coat` shows:
  - **`woman_figure.top_row_minus_base_median_px = +3.0 px`** (vs. `-41..-72 px` on the chrome-android swaps) —
    confirming the taller figure height in `k1`/`k2`/`p3` came from the chrome-android body prior, not from the
    self-mask or `EditGuider`.
  - **`his_coat`:** `127/127` frames, area ratio **`0.98`** (`[0.93, 0.98, 1.09]`), hem offset **`0.0 px`**,
    `man_figure.top_row_minus_base_median_px = -1.1 px`, `man` MAE `13.67`, `rest` MAE `6.01`, whole-clip pixels
    differing `> 10 / > 20 / > 40` = **`0.118 / 0.037 / 0.009`** (`< 1%` of pixels differ by `> 40` across all `141f`).
  - Minor details observed on close-ups: the woman dropped the small brown purse she held in `p3_two_people_base`,
    the man's coat front opened slightly wider on `f024..f036` while holding exact thigh length, and horizontal bars
    appeared inside the small left back-wall slit window at `f020`.
- **Shared-token stripping exercised live:** `p3_live_wardrobe_blue_coat` matched `coat` in both `target_phrase`
  (`"woman, crimson, coat"`) and `contrast_phrase` (`"man, yellow, raincoat"` -> `'Ġrain', 'coat'`); stripping the
  shared token kept Stage-2 `bystander_cov = 0.001`.
- **What remains open (Track B):** Still locked-off wide shots with moving subjects; static `MiniMax-H3-Image`
  (`t = 1`), close-ups, moving cameras, and `ref2va` are queued in
  [`docs/wiki/research/2026-11-30_self_attention_head_surgery_plan.md`](../../docs/wiki/research/2026-11-30_self_attention_head_surgery_plan.md).
