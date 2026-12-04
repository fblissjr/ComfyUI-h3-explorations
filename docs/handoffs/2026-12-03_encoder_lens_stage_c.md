# Encoder lens: Stages A to E and the norm scan are drawn; structured video prompts with references are next

Written 2026-12-03 by the session that owns the pack side of the interpret lab (Phases 0 to 2 of the gitignored `internal/2026-12-03_interpret_lab_plan.md`). Rewritten 2026-12-04 after Stages C, D and E and the norm scan ran on the card in one session.

The joint handoff [`2026-12-03_interpret_lab_and_encoder_lens.md`](2026-12-03_interpret_lab_and_encoder_lens.md), written by the session that owns `app/`, covers the app side.

## Where it stands

- **Drawn and read:** the pre-flight and Stages A to E of [`bench/encoder_lens.py`](../../bench/encoder_lens.py) (`::GRIDS`), and its `norms` scan. Run data is under `data/h3_lens_2026-12-03/`; pictures and sheets under `$H3_OUTPUT_DIR/Image/h3_lens_2026-12-03/`.
- **What they show** is in two untracked records: `data/results/records/2026-12-03_h3_lens_depth_sweep.md` (Stages A and B) and `data/results/records/2026-12-04_h3_lens_stage_c_d_e_and_row_norms.md` (Stages C, D, E, the scan and a probe of its outsized rows). Both are the agent's read of the sheets; the owner's eye has not judged them.
- **Everything drawn so far is the image model on short prose prompts.** No stage used H3's structured prompt format, a video model, a first frame or a reference. The norm scan read the shipped graphs' structured prompts as text, with no label or picture in front of them.
- **Nothing is running.**

## What the 2026-12-04 record settles for the node (Phase 2)

Each line names the record's item.

- **Tail:** an input, defaulting to a tail that points back at the thought (Stage B).
- **Which rows:** the thought is in the one row that points back (`' it'`), record items D1 to D4. The node should let the kept tail rows be chosen; row 0 and that one row are the smallest lens that drew.
- **Norm arm:** `body_keep_first` (E1 to E4). At the trained layer the arms are one.
- **Layer:** the trained layer by default. No layer below it is better in general (C6, C7, E2).
- **Row 0:** kept. The object survives without it and the picture changes (D5); which opening token made it hardly matters (D6).

## Next step: the structured format, on the video models, with references

The owner's direction on 2026-12-04: test H3's real prompt structure ([`vendor_guides/base_en.md`](../../vendor_guides/base_en.md), [`vendor_guides/ref_en.md`](../../vendor_guides/ref_en.md), the prompt bank), on video and multimodal work, with a first frame (`fl2va`) and with reference pictures, video and audio (`ref2va`).

1. **The norm scan with the inputs wired, as queued.** Encoder only, no render. The 2026-12-04 scan found row 0 outsized whatever its token, the fixed headers ordinary, and in six shipped prompts one more row that is a copy of row 0, on a piece of a repeated tag (record items N1 to N8). With a first frame or a reference wired the label and the vision rows come first, so row 0 and every later row differ from what the scan read. Build the conditioning through the shipped nodes with each graph's own inputs, then repeat the scan and the probe.
2. **Stage D's row trades on a structured prompt, on a video model.** Which rows of a real prompt carry what: the rows of a `<Picture N>` or `<Subject N>` mention, the rows of `overall_soundscape:`, the vision rows against the text rows after them. Every render prompt is hand-written against the vendor guides and graded (`bench/grade_prompt_text.py`), and every input is looked at or listened to first.
3. **The picture lens.** `bench/picture_lens.py` is untracked and unfinished: it calls `h3_lens.slice_after_picture` and `encoder_lens.draw_jobs`, which do not exist yet. It keeps row 0 and the tail rows after a picture and drops the picture's own rows. The earlier try (`data/head_atlas_2026-11-27/run_sauers_joy_encoder_probe.py`, `j1a`/`j1b`) used a tail ending "Just reply OK." and a cosine that included row 0, so it does not show the tail rows were alike.

## Also open

- **`chat`** (gate G6) is untested under the new tail. Its closing turn ends in "OK.", the word Stage A lettered.
- **The first video-model lens run** (`data/head_atlas_2026-11-27/run_av_lens_32b.py`) has a neutral arm at the trained layer only, one seed, and the stock audio decoder, which rescales a loud clip to a fixed level (`comfy_extras/nodes_audio.py::vae_decode_audio`). Rerun it with a neutral at each layer, a second seed, both tails, and `MiniMaxH3DecodeAudio`.
- **`bench/probe_h3_sensors.py` Sensor 1** takes row indices (`noun_spans`) and runs on the image model: aim it at the `' it'` row. It reads where the picture looks; Stage D's trades are the causal half.
- **Stage C left one confound:** the padded rows mention the object a second time, so length and a second mention are not separated (record item C4).
- **The shared job lock on the vector-build commands.** [`bench/control_vector/build_cmd.py`](../../bench/control_vector/build_cmd.py) does not take `bench/_lib/gpu_gate.py::hold_job_lock`; `bench/control_vector/talisman.py` and `bench/encoder_lens.py` do.
- **The lens node and its workflow** need `comfy restart`, on the owner's go. The Encoder Lens tab in `app/` waits on the node's schema in `GET /object_info`.

## Not decided

- The plan's proposed decisions (its section 2) and its questions for the owner (section 8) are unratified.
- Whether the tail that draws counts as a hidden thought in vlens's sense. The 2026-12-03 record's "What Stage B does not show" says why it may not.
- What the DiT does with a second copy of row 0 in the middle of a prompt. Nothing has been drawn from a prompt that holds one.
