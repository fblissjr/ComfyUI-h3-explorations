# Encoder lens: node live, copy-row & video-lens blind audit closed (`2026-12-05`), pivot to applied H3 uses

Written 2026-12-03 by the session that owns the pack side of the interpret lab (Phases 0 to 2 of the gitignored `internal/2026-12-03_interpret_lab_plan.md`). Updated 2026-12-04 after Stages C–E, norm scans, picture lens, node merge, and video-lens gate ran; updated 2026-12-05 after owner eye/ear review closed `copy_row/` and retired the `bench/video_lens.py` 25-clip blind-audit marathon (see [`docs/research/postmortems/2026-12-05_encoder_lens_drift_postmortem.md`](../research/postmortems/2026-12-05_encoder_lens_drift_postmortem.md)).

The Studio (`app/`) side of Interpret Lab (`/interpret#lens`, Talisman Foundry, 50×56 Head Atlas) is complete and live on `workflows/image/h3_image_lens_api.json` (`app/` `0d1a6d5`; CLI `ERROR:` surfacing at `74e4733`, live on next Studio restart); the earlier `2026-12-03_interpret_lab_and_encoder_lens.md` handoff was absorbed and deleted.

## Where it stands

- **Drawn and read:** the pre-flight and Stages A to E of [`bench/encoder_lens.py`](../../bench/encoder_lens.py) (`::GRIDS`), its `norms` scan, and the picture lens [`bench/picture_lens.py`](../../bench/picture_lens.py). Run data is under `data/h3_lens_2026-12-03/`; pictures and sheets under `$H3_OUTPUT_DIR/Image/h3_lens_2026-12-03/`.
- **What they show** is in two untracked records: `data/results/records/2026-12-03_h3_lens_depth_sweep.md` (Stages A and B) and `data/results/records/2026-12-04_h3_lens_stage_c_d_e_and_row_norms.md` (everything since). Both are the agent's read of the sheets; the owner's eye has not judged them.
- **Every lens picture read so far is the image model on short prose prompts.** No stage drew from H3's structured prompt format. On a video model the lens has five clips, the first run sampled again (Next step item 2); its arms are not drawn. Three encoder-only measurements did read the structured format: the norm scan of the shipped graphs' prompts as text, the same scan with first frames and references wired (`data/h3_lens_2026-12-03/run_wired_norms.py`), and a scan of the prompt bank's text-to-video prompts (`data/h3_lens_2026-12-03/run_pointer_rows.py`).
- **The node is live.** `h3_lens_nodes.py::MiniMaxH3EncoderLens` is merged (`5cafa827`) and registered on `:8188` (`GET /object_info/MiniMaxH3EncoderLens`); the shipped graph is [`workflows/image/h3_image_lens_api.json`](../../workflows/image/h3_image_lens_api.json) (`workflows/build_workflows.py::build_h3_image_api`, `encoder_lens=`). Read the server's state from `comfy status`, not from this note.

## What the 2026-12-04 record settles for the node (Phase 2)

Each line names the record's item.

- **Tail:** an input, defaulting to a tail that points back at the thought (Stage B).
- **Which rows:** the thought is in the one row that points back (`' it'`), record items D1 to D4. The node should let the kept tail rows be chosen; row 0 and that one row are the smallest lens that drew.
- **Norm arm:** `body_keep_first` (E1 to E4). At the trained layer the arms are one.
- **Layer:** the trained layer by default. No layer below it is better in general (C6, C7, E2).
- **Row 0:** kept. The object survives without it and the picture changes (D5); which opening token made it hardly matters (D6).

## What the encoder-only measurements settle (record items in brackets)

- **Row 0 with a picture wired** is the first piece of the first label, and it is the same row 0 as a text-only prompt's (W1). A prompt's own first token is then an ordinary row (W2).
- **Copies of row 0** are rows as large as row 0 that point the same way, switched on between layer 40 and layer 44. With a picture wired they sit among the vision rows of every input scanned, and no prompt row is one (W4 to W7). In a text-only prompt they sit on a piece of a repeated tag, in six shipped prompts (N5 to N8) and in four of the prompt bank's text-to-video prompts as queued (K2).
- **The picture lens drew no object** from the rows after a picture, on three pictures, three tails, two layers and two seeds (P1), though those rows had read the picture (P2).
- **The pointing row after a picture** is moved less than after a sentence and not the same way, under the image model's label and the video models' (R1 to R5). The encoder is shared, so a video model's picture lens would be handed rows like these.

## The copy of row 0, rendered (record items F, V and M)

- **After each checkpoint's text refiner** the copy is an ordinary-sized row, and so is row 0; its direction stays row 0's, in a prompt and among a picture's rows alike (F1, F2, V2, V3). `docs/steering.md` gives row 0 a larger share after the refiner; that figure is not reconciled with this one.
- **Rendered at a matched seed** on two bank prompts through the shipped text-to-video graph, in process (`data/h3_lens_2026-12-03/run_copy_row_render.py`): swapping the copy for an ordinary row changes the render about as much as the same swap on an ordinary row; every arm has the same number of cuts, within a few frames, and a voice where each line is written (M2 to M4). The one line that moved by about a second is in a control arm. A repeat of one arm is identical (M1). Clips are under `$H3_OUTPUT_DIR/Video/h3_lens_2026-12-03/copy_row/`. **The owner has not looked or listened.**
- **With the rendered graph's LoRA attached** the refiner result above is unchanged (F6), so the LoRA is not what separates it from `docs/steering.md`'s figure (F7).
- **Gemini has read the clips blind** (record items G1 to G7; the split files are named there). Two of its sessions wrote into one file by accident, one stopped part-way, and neither wrote its own comparison, so the comparison with the key is this session's, checked by the reviewer session. Their cut frames equal the measured ones, found another way; neither reported a difference inside an identical pair; every line is spoken in every arm. Per observable the copy swap and the control swap moved the render by like amounts, neither consistently more, on one control row per prompt. The reads rest on less looking and listening than they say (G7), and the clean session's read of the freight copy arm was overwritten.

## Next step

**Owner `2026-12-05` eye/ear verdicts (closed tracks — do NOT reopen):**
- **`copy_row/` closed permanently:** Owner watched and listened to `t2va_freight_elevator` and `t2va_look_muted` across `as_written`, `copy_swapped`, and `control_swapped` — all arms look and sound the same (the deep male voice on Shot 2 of `t2va_freight_elevator` is the scripted off-screen `(S2)` line bleeding onto `(S1)`'s close-up). Mid-prompt row-0 copies are a non-issue for rendering, and `pair_scan.json` confirmed `0` copies across all `1,136` control-vector pair sides (`S1–S4`).
- **`bench/video_lens.py` blind-audit marathon retired/parked:** Owner watched the 5 gate clips directly (`neutral_ok_trained` = woman speaking the `"ok"` tail; `hendrix_ok_trained` at `L50` and `hendrix_ok_L44` = man playing guitar saying `"ok"`; `hendrix_ok_L36` = unintelligible singing; `shipped` = identical). Video carry-over works directly at `L50` — do **not** patch `with_controls`, build cross-muxed `control_guitar.txt` traps, or render 25 toy riddle clips for a blind audit.
- **Picture lens closed:** `P1–P5` and `R1–R8` drew zero objects across 3 pictures × 3 tails × 2 layers × 2 seeds.

**Next — applied H3 visual/video tests on real prompts (2–5 min GPU each, judged directly by owner eye/ear, zero blind harnesses; pick 1 concrete test at a time):**
1. **Hidden Preamble / Invisible Art Direction (Image & Video):** Prepend a rich design brief / metaphor / factual referent before a real full prompt, encode through `Qwen3-VL-32B`, drop the preamble rows, and compare matched-seed against the full prompt (checks lettering/prop-bleed reduction).
2. **Single-Token `' it'` SLERP Hybrids & Concept Grafting:** SLERP two concepts' `' it'` rows (`α = 0, 0.25, 0.5, 0.75, 1.0`) on `MiniMax-H3-Image` (~30 s) and test grafting that 1 vector in-place into a real scene prompt (plus zero-length-shift `MiniMaxH3EditGuider` swaps keeping identical `PackedLayout` RoPE).
3. **Lower-Layer `body_keep_first` Framing Dial (`L40..L50`):** Sweep 1 real unsliced `MiniMax-H3-Image` prompt across `L40, 44, 46, 48, 50` with `body_keep_first` to see if lower layers act as a clean framing/abstraction knob.
4. **Lens + Existing Stack:** Wire `MiniMaxH3EncoderLens` → `MiniMaxH3Steer` for blank-pointer vector X-ray & conceptual erasure checks in Studio; run `bench/probe_h3_sensors.py` Sensor 1 on `' it'` (pronoun/concept grounding for `MiniMaxH3SelfMaskRouter`); and run a 2-clip matched-seed check of `MiniMaxH3QueryRouter` `sections_by_modality` in-context vs. standalone `overall_soundscape:` encoding.

*(Stages C/D/E/P image contact sheets under `$H3_OUTPUT_DIR/Image/h3_lens_2026-12-03/sheets/` remain available for owner visual review whenever convenient.)*

## Also open

- **`chat`** (gate G6) is untested under the new tail. Its closing turn ends in "OK.", the word Stage A lettered.
- **The first video-model lens run** (`data/head_atlas_2026-11-27/run_av_lens_32b.py`) has a neutral arm at the trained layer only, one seed, and the stock audio decoder, which rescales a loud clip to a fixed level (`comfy_extras/nodes_audio.py::vae_decode_audio`). The rerun (Next step, item 2) is built to close each of those.
- **`bench/probe_h3_sensors.py` Sensor 1** takes row indices (`noun_spans`) and runs on the image model: aim it at the `' it'` row. It reads where the picture looks; Stage D's trades are the causal half.
- **Stage C left one confound:** the padded rows mention the object a second time, so length and a second mention are not separated (record item C4).
- **The vector commands now take the shared job lock.** Every build, rebuild, make, grade and readout loads its encoder through [`bench/control_vector/helpers.py`](../../bench/control_vector/helpers.py)`::_load_clip`, which takes `bench/_lib/gpu_gate.py::hold_job_lock` when it is about to use the card and keeps it until the process exits. While another GPU job holds the lock, the command prints one `ERROR:` line and exits 2 (`bench/control_vector/cli.py::main`). The app starts a vector build as its own process and promotes that `ERROR:` line into `job["error"]` (`app/` commit `74e4733`, `app/cv_lab.py::_extract_cli_error`, live on the next Studio restart).
- **What the lens node lacks.** It has no prompt-format input (`chat` is untested, above), no switch for dropping row 0 and no choice of tail rows; each can be appended. On the real encoder its conditioning, token tags and empty latent equal `bench/encoder_lens.py::job_conditioning`'s for three stage e jobs; drawn, the pictures are close to the stored tiles and not byte-equal (`data/h3_lens_2026-12-03/node_check_report.json`, written by `run_node_against_tiles.py` beside it). Two draws of one job by one path have not been compared, so that difference has no measured floor. The shipped graph's defaults (tail, layer, norm, the small size) are the image model's; nothing says they hold on a video model. The Encoder Lens tab in `app/` reads the node's schema and the shipped graph.
- **The picture lens read one pointer.** Its tails point with "it". H3's reference prompts point with `<Picture 1>` and then describe the subject in words; a description draws by itself (Stage C), so that format would not test the picture.

## Not decided

- The plan's proposed decisions (its section 2) and its questions for the owner (section 8) are unratified.
- Whether the tail that draws counts as a hidden thought in vlens's sense. The 2026-12-03 record's "What Stage B does not show" says why it may not.
- What the DiT does with a copy of row 0 among a picture's rows. In a prompt it has been drawn with that row changed (the copy-row render, record items M2 to M4, and Next step item 1); among a picture's rows nothing has.
