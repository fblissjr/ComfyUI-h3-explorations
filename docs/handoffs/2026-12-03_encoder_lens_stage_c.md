# Encoder lens: Stages C, D and E and the norm scan are built and not drawn

Written 2026-12-03 by the session that owns the pack side of the interpret lab (Phases 0 to 2 of the gitignored `internal/2026-12-03_interpret_lab_plan.md`). The owner stopped the day before Stage C ran. Updated 2026-12-04: Stages D and E and the norm scan were added on the CPU, and nothing has run on the card since Stage B.

The joint handoff [`2026-12-03_interpret_lab_and_encoder_lens.md`](2026-12-03_interpret_lab_and_encoder_lens.md), written by the session that owns `app/`, covers the app side and the whole day. This one is the builder's note on Stage C, and where the two differ on it this one holds: Stage C runs the `raw` arm only, so it does not test the norm arm or settle gate G2.

## Where it stands

- **Drawn and read:** the pre-flight, Stage A (a depth sweep under one tail at one seed) and Stage B (four tails, named against described objects, two seeds). All under `data/h3_lens_2026-12-03/`, pictures and sheets under `$H3_OUTPUT_DIR/Image/h3_lens_2026-12-03/`.
- **What they show** is in the untracked record `data/results/records/2026-12-03_h3_lens_depth_sweep.md`. Read its Stage B section first. It is the agent's read of the sheets; the owner's eye has not judged it.
- **Built, checked on the CPU, not drawn:** Stage C ([`bench/encoder_lens.py`](../../bench/encoder_lens.py) `::STAGE_C`, `::GRIDS`). It runs under the one tail that drew in Stage B and asks why a description draws where a name does not.
- **Also built and not drawn:** Stage D (`::STAGE_D`, `::EDITS_D`), which asks which kept row a picture comes from, and `norms`, which measures every row of the shipped graphs' prompts. Both are below. Stage E (`::STAGE_E`) runs the three norm arms on the thoughts Stage B left on the edge.
- **Nothing is running.** No card job was left behind.

## Next step

Stage C needs the card: the planning and the checks run on the CPU, the pictures do not. The owner starts it, or says to. From the pack root with `h3.env` loaded:

```sh
"$PY" bench/encoder_lens.py render --stage c --run h3_lens_2026-12-03 --dry-run   # count and time, CPU
"$PY" bench/encoder_lens.py render --stage c --run h3_lens_2026-12-03             # the card
"$PY" bench/encoder_lens.py sheet  --stage c --run h3_lens_2026-12-03             # CPU
```

`--run` keeps Stage C beside the earlier stages whatever the date. The render stops by itself when `:8188` takes a prompt, and the same command resumes it.

Read `sheets/c_arm_plain_raw.jpg`: each object's five rows sit together. What to look for, per object:

- the row with one visual attribute: does the attribute arrive with its object, or on a handbag;
- the row reached by a fact with no visual word: does anything draw, and at which layer;
- the padded row: does length alone change anything.

Then add a Stage C section to the record and update the gates in the plan.

## Stage D, Stage E and the norm scan

Same session, same folder; each needs the card and the owner's go. Stage E takes the same three commands as Stage D with `--stage e`.

```sh
"$PY" bench/encoder_lens.py render --stage d --run h3_lens_2026-12-03 --dry-run   # count and time, CPU
"$PY" bench/encoder_lens.py render --stage d --run h3_lens_2026-12-03             # the card
"$PY" bench/encoder_lens.py sheet  --stage d --run h3_lens_2026-12-03             # CPU
"$PY" bench/encoder_lens.py norms --run h3_lens_2026-12-03 --dry-run              # the prompts, CPU
"$PY" bench/encoder_lens.py norms --run h3_lens_2026-12-03                        # the card, no picture
```

**Stage D** draws three thoughts Stage B drew under `photo_of_it` (two described objects and the named bicycle) at the trained layer and the one where the named bicycle drew, with the kept rows edited (`h3_lens.py::parse_edit`). Read `sheets/d_edits_plain_raw_s<seed>.jpg`, one per seed:

- `no_row0` and `row0_donor`: does the object still draw without row 0, or behind the row 0 of a prompt that opens with another word? The run prints, and its record keeps under `donor`, how close the lent row 0 is to the grid's own; if they are the same vector the swap can show nothing.
- `give_t<i>`: the neutral row's rows with one tail row from the thought. An object here means that row alone carries it.
- `take_t<i>`: the thought's rows with one tail row from the neutral row. An object gone here means that row is needed.
- If no single trade draws or removes the object, the thought is spread over several tail rows, and the next grid trades pairs.

**Stage E** settles the node's norm default without doubling Stage C. It draws the named objects and the riddle, which drew below the trained layer or not at all in Stage B, and one described object that drew everywhere, at the two layers where a named object or the riddle drew, under `raw`, `body` and `body_keep_first`. Read `sheets/e_thought_<key>.jpg`: the three arms sit one above the other, each over the same arm with nothing to read. How far the arms differ at a layer is the trained layer's `body_median_norm` over that layer's in `data/h3_lens_2026-12-03/census.json`.

**`norms`** encodes every distinct prompt of the shipped graphs as text and writes `data/<run>/row_norms.json`. Its table answers whether a fixed header or tag of H3's prompt format has a row of unusual size, and its last lines whether the rows of a shared opening are one vector across prompts. It reads the encoder's output only: the size of a row after the DiT's `TokenRefiner` needs a second tool. A reference prompt is encoded without the labels and pictures that precede it in use.

## After Stage C

1. **`chat`** (gate G6 in the plan) is untested under the new tail. Its closing turn ends in "OK.", the word Stage A lettered, so it needs its own design. The norm arm (gate G2) is Stage E above.
2. **A second, small card session,** from the 2026-12-04 audit of the older records against Stages A and B:
   - The first video-model run (`data/head_atlas_2026-11-27/run_av_lens_32b.py`) has a neutral arm at the trained layer only, one seed, and the stock audio decoder, which rescales a loud clip to a fixed level (`comfy_extras/nodes_audio.py::vae_decode_audio`). Rerun it with a neutral at each layer, a second seed, both tails, and `MiniMaxH3DecodeAudio`.
   - The earlier picture-lens arm (`run_sauers_joy_encoder_probe.py`, `j1a`/`j1b`) used a tail ending "Just reply OK." at the trained layer on the video model, and its `tail_cos` is a cosine of row means that include row 0, so it does not show the tail rows were alike. Retry with `photo_of_it` before deciding the picture lens is not worth building.
   - `bench/probe_h3_sensors.py` Sensor 1 takes row indices (`noun_spans`) and runs on the image model: aim it at the tail row Stage D points to. It reads where the picture looks; Stage D's trades are the causal half.
3. **Phase 2, the lens node and its workflow.** It needs `comfy restart`, on the owner's go. Stage B already decided one thing for it: the tail is an input, and the shipped example does not use vlens's tail. The Gemini agent's Encoder Lens tab in `app/` waits on the node's schema in `GET /object_info`.
4. **The shared job lock on the vector-build commands.** [`bench/control_vector/build_cmd.py`](../../bench/control_vector/build_cmd.py) does not take `bench/_lib/gpu_gate.py::hold_job_lock`; `bench/control_vector/talisman.py` and `bench/encoder_lens.py` do.

## Not decided

- The plan's proposed decisions (its section 2) and its questions for the owner (section 8) are unratified.
- Whether the tail that draws counts as a hidden thought in vlens's sense. The record's "What Stage B does not show" says why it may not.
