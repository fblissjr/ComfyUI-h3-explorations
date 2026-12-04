# Encoder lens: the image-model work is drawn, the picture lens drew nothing, and the mid-prompt copies of row 0 are next

Written 2026-12-03 by the session that owns the pack side of the interpret lab (Phases 0 to 2 of the gitignored `internal/2026-12-03_interpret_lab_plan.md`). Rewritten 2026-12-04 after Stages C, D and E, the norm scans and the picture lens ran on the card.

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

The owner's direction on 2026-12-04: test H3's real prompt structure ([`vendor_guides/base_en.md`](../../vendor_guides/base_en.md), [`vendor_guides/ref_en.md`](../../vendor_guides/ref_en.md), the prompt bank), on video and multimodal work, with a first frame (`fl2va`) and with reference pictures, video and audio (`ref2va`).

1. **The owner's eye and ear on the copy-row clips.** Gemini's read and this session's frames (G4 to G6) show the copy swap moving a render about as much as one ordinary row's swap. If the owner agrees, the mid-prompt copy is a curiosity for rendering and a pooling hazard only (item 3).
2. **The video-model lens rerun: the gate and the path are done, the arms are not.** [`bench/video_lens.py`](../../bench/video_lens.py), checks in `bench/check_video_lens.py`, run `h3_lens_2026-12-03` (`data/h3_lens_2026-12-03/video_lens.json`; record items L1 to L5).
   - **Done on the card:** `render --step gate` passed (today's code reproduces the first run's four cells, numbers and frames), and `--step path` came out inside and bit-equal (the shipped graph samples the same latent as the first run's calls). Five clips are under `$H3_OUTPUT_DIR/Video/h3_lens_2026-12-03/video_lens/`.
   - **Before `decide` runs on any read, fix `::with_controls`.** A reviewer session reproduced a hole at `07e5ef3e`: it guards the two headline words only, so `piano_against_the_image_model` and `about_the_tail_only` still stand on a no from a reader that missed a control. Apply one "a no of this kind stands" test wherever a no becomes a claim.
   - **Decide on the reviewer's control design before `--step controls`:** save each control's picture with another control's soundtrack, so a reader that writes the sound off the picture misses the real sound and reports the pictured one, and count that false alarm against a sound yes. It needs a third control; its prompt is written and graded (`data/h3_lens_2026-12-03/prompts/control_guitar.txt`), and the code still knows two. The request's clip count follows the code (`data/h3_lens_2026-12-03/gemini_video_lens_review_request.md`).
   - **The riddle's item is `guitar`, any kind** (the owner's decision, 2026-12-04; record items L5 and L6). It was `electric guitar`, and on the first seed the riddle's clips show an acoustic one. It was widened after those first-seed `ok` clips were seen and before any other arm clip existed; say so wherever the riddle's first-seed result is reported.
   - **Then:** `--step controls`, `--step arms`, one blind read by a Gemini session that has not worked on these files, `decide --read`, `--step ties` if the rule asks. Scope of any answer: the Pika recipe of the shipped graph at `::SIZE` and `::FRAMES`, not the base model.
3. **Copies of row 0 in encoder-side pooling: scanned, none found.** `steering/extract.py::_encoder_rows_mask` clears row 0 alone, and a mean over rows taken before the refiner is dominated by a copy's size (V4). Every pair and hold of every pair file on disk was encoded as the builder encodes it (`data/h3_lens_2026-12-03/run_pair_scan.py`, `pair_scan.json`): no side has an outsized row after row 0 (record items S1 to S4). The hazard stays for a pair file made of long structured prompts or prompts with reference labels; rerun the scan on such a file. Nothing in `bench/` runs it as a check.
4. **The soundscape rows with the visual section dropped**, on a video model, on the path of item 2, and only if `judge` says the lens draws or sounds there. The kept rows must be the same text in the test prompt and its neutral twin, as the tail was in Stages A to E, or the model draws from the soundscape's own words.

Not next: single-row trades inside a full structured prompt. The source rows stay in, so a trade mostly shows a row carrying its own content (`docs/self_attention.md`, the ClauseVolume runs), and M2 says any one-row edit moves a render. And a video-model picture lens: R5 says the rows are like the image model's, which drew nothing.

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
