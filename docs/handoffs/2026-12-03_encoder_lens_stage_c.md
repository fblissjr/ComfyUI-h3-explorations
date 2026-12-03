# Encoder lens: Stage C is built and not drawn

Written 2026-12-03 by the session that owns the pack side of the interpret lab (Phases 0 to 2 of the gitignored `internal/2026-12-03_interpret_lab_plan.md`). The owner stopped the day before Stage C ran.

The joint handoff [`2026-12-03_interpret_lab_and_encoder_lens.md`](2026-12-03_interpret_lab_and_encoder_lens.md), written by the session that owns `app/`, covers the app side and the whole day. This one is the builder's note on Stage C, and where the two differ on it this one holds: Stage C runs the `raw` arm only, so it does not test the norm arm or settle gate G2.

## Where it stands

- **Drawn and read:** the pre-flight, Stage A (a depth sweep under one tail at one seed) and Stage B (four tails, named against described objects, two seeds). All under `data/h3_lens_2026-12-03/`, pictures and sheets under `$H3_OUTPUT_DIR/Image/h3_lens_2026-12-03/`.
- **What they show** is in the untracked record `data/results/records/2026-12-03_h3_lens_depth_sweep.md`. Read its Stage B section first. It is the agent's read of the sheets; the owner's eye has not judged it.
- **Built, checked on the CPU, not drawn:** Stage C ([`bench/encoder_lens.py`](../../bench/encoder_lens.py) `::STAGE_C`, `::GRIDS`). It runs under the one tail that drew in Stage B and asks why a description draws where a name does not.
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

## After Stage C

1. **Norm arm and `chat`** (gates G2 and G6 in the plan) are untested under the new tail. A small stage on the rows that sit on the edge of drawing settles them.
2. **Phase 2, the lens node and its workflow.** It needs `comfy restart`, on the owner's go. Stage B already decided one thing for it: the tail is an input, and the shipped example does not use vlens's tail. The Gemini agent's Encoder Lens tab in `app/` waits on the node's schema in `GET /object_info`.
3. **The shared job lock on the vector-build commands.** [`bench/control_vector/build_cmd.py`](../../bench/control_vector/build_cmd.py) does not take `bench/_lib/gpu_gate.py::hold_job_lock`; `bench/control_vector/talisman.py` and `bench/encoder_lens.py` do.

## Not decided

- The plan's proposed decisions (its section 2) and its questions for the owner (section 8) are unratified.
- Whether the tail that draws counts as a hidden thought in vlens's sense. The record's "What Stage B does not show" says why it may not.
