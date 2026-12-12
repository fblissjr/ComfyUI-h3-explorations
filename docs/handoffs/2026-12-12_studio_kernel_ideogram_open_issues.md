# Open issues after the 2026-12-12 Studio / kernel / Ideogram session

Written by the mrh3 session. Every item points at the file or commit that holds it. The work was done by four parties:
- mrh3: the pack commits below.
- mrideo: `app/` and `../shrugtools`.
- An unidentified session: the kitchen merge, plus `841f25df` and the commits after it that are not listed below.
- Three independent review agents.

Not pushed anywhere: the pack, `app/`, `../shrugtools`, and the kitchen fork (`h3-frontier` is ahead of `origin`).

mrh3's pack commits: `c6875d14` `63632038` `42ae4198` `abbd5c07` `921ffe84` `0be1fe1d` `66b44ea1`.

## 1. shrugtools Ideogram 4.6 expand (highest)

The full review is at `custom_nodes/shrugtools/data/results/2026-12-12_dit_and_caption_ab/review_2026-12-12_ideogram46_commits.md`. It is untracked, and the probe scripts it names lived in a session scratchpad. Findings 1 and 2 were verified against the files.

1. **The default edit path dropped the official dual-entry rule (22efbd3).**
   - The rule: a colour, material, tone or lighting change goes in both `content_change_instructions` and `style_change_instructions`, with both ends named. Source: `custom_nodes/shrugtools/coderef/ideogram4.6/src/ideogram4/magic_prompt_system_prompts/image_to_image_v1.txt:298-306`, kept as "Mandatory dual entry" in `custom_nodes/shrugtools/system_prompts/ideogram46/edit_v1.md:87`.
   - `custom_nodes/shrugtools/system_prompts/ideogram46/edit_prose_v1.md` and `custom_nodes/shrugtools/system_prompts/ideogram46/edit_to_json_v1.md:18` don't have it.
   - `custom_nodes/shrugtools/tests/test_heylook_client.py:305-315` pins the gap.
   - The saved run shows it: `edit_ours.json` `rw_edit_01` has an empty style list. This is the owner's chosen default path.
2. **The description step has no repair and never checks `stop_reason` (`custom_nodes/shrugtools/ideogram46/expander.py:80`, `:620-640`).**
   - Under `auto`, an empty reply hard-fails.
   - A `max_tokens`-truncated description is converted silently.
3. **Smaller issues:**
   - `repair_invalid_json=False` is ignored in prose modes (`custom_nodes/shrugtools/ideogram46/expander.py:658`).
   - A saved old autofill in `custom_system_prompt` runs as the prose prompt (`custom_nodes/shrugtools/ideogram46/expander.py:526-537`).
   - The uniform reference shrink breaks the 256 floor (`custom_nodes/shrugtools/ideogram46/rules.py:165-172`).
   - `custom_nodes/shrugtools/system_prompts/ideogram46/edit_to_json_v1.md` lost the "exact type values" wording (`rw_edit_09` emitted `character_reference:character_add`).
   - The caption step drops an explicit `max_tokens` (`custom_nodes/shrugtools/ideogram46/expander.py:655-656`).
   - A requested reshape is dropped silently under auto sizing.
4. **After fixing 1 and 2,** re-run the three edit cases (`custom_nodes/shrugtools/bench/run_ideogram46_live_suite.py --mode auto`). The owner's "ours as default" decision was made on captions that had finding 1.

## 2. H3 Studio (`app/`, mrideo's repo)

- **Branch `phase-b1` is not merged.**
  - mrh3 reviewed f4dbe04..a46dc81 against the six privacy rules in `app/AGENTS.md`: no blockers.
  - Follow-ups `cecfefe`, `ecba647`, `172f61a` and `073590b` are not yet reviewed. An independent review was still running when this was written.
  - Still to land: the Privacy settings commit (idle window and ComfyUI-down grace in `studio_state`). Check that it clamps both values, that the values survive End Session, that a change applies live, that each value is shown with its source, and that the defaults stay in code.
  - Deploy: restart ComfyUI and the Studio together.
- **Still open on B1:**
  - Saved-take actions (stitch, extract last frame, camera, score) read temp files.
  - `stitch_beats` and `extract_last_frame` accept a client-supplied `type: output` plus `subfolder`, which breaks privacy rule 6.
- **Phase C (planned): the app stops keeping its own copies of pack values.**
  - Read the `c6875d14` and `921ffe84` names from `workflows/h3_config.py`.
  - Re-dub:
    - Delete both default blocks at `app/graph_builder.py:3601-3609`.
    - In `app/web/src/components/TakeInspector.tsx`, start the panel on fresh (`:104`, `:117`) and stop sending `audio_mask` (`:705`).
    - Update `app/tests/test_pocket_console.py:834-849`.
    - The compiler default with no mode is fresh at 1.0. With polish and no mask it is 0.25 (`director/compiler.py::REDUB_POLISH_AUDIO_MASK`).
  - Accept any node input that `/object_info` lists (audit row 38).
  - `app/web/src/components/CameraTrajectorySheet.tsx::parseEndPoseFromKeyframes` has an app-authored fallback pose.
- **Phases D (heylook), E (sync and errors) and F (iPhone)** are not started. The plan is `app/docs/2026-12-12_studio_audit.md`.
- **Test noise:**
  - With CUDA hidden, `app/tests/test_browser_controls.py::test_controls_are_the_workflows_own_and_reach_the_graph` fails: the page lists `comfy kitchen attention`, and `/api/options` lists only `pytorch attention`.
  - One run with the GPU visible had 11 tests fail validation with `VHS_VideoCombine` not found. A CPU rerun passed them.
  - Two baseline tests need `data/edit_concepts/look_crimson_darkroom.toml`, which exists only in the main checkout, so they fail in worktrees.
- **Rules conflict:** `app/AGENTS.md` says never restart ComfyUI, and `.agents/rules/comfy_notes.md` says to run `comfy restart`. The owner should pick one.

## 3. Sol kernel (`coderef/comfy-kitchen`, branch `h3-frontier`)

- **Live:** `0.2.43+sol.3d0a8fb.up.88e7d9d`.
  - The 97 graphs using quantizer `rotated` work again: `bench/smoke_h3.py --length 49` logs `sparse ... cuda-int8 rotate`.
  - The four pack Sol checks pass.
  - The rotate and qk_balance kitchen tests pass.
- **Two upstream top-k tests fail:** `test_topk_kernel_budget_excludes_sinks` and `test_topk_ties_over_select`. They fail identically on the stock 0.2.43 wheel. H3 never uses top-k (`sol_attn_h3.py:22`). Worth reporting upstream.
- **The merge author is unknown.** It wasn't mrsand, and mrmodel didn't answer.
- **Fork cleanup (no functional issue):**
  - The eager docstring says `ceil(T/64)` where it should say `ceil(Tk/64)`.
  - Stale "require head_dim 128" text.
  - `test_blk_cnt_eager_at_a_head_dim_the_fused_backends_refuse` should use d=80.
  - There are no tests for the new refusals: qk_balance or rotate at head_dim other than 128, and tau_map or blk_cnt with a row order.
- **`h3-frontier` head is `bd5255c`, a test-only change, so there's no need to rebuild.**
- **Not done:** a matched-seed visual check of a `rotated` render against a render made before 2026-12-10.
- **Rollback copy of the stock kernel:** `<comfy>/h3_worktrees/kitchen-venv-backup-2026-12-12`. It can be deleted.

## 4. Pack (this repo)

- **`841f25df`:**
  - `docs/image/h3_image_editing.md:53` still says the Pika guide-edit graphs use P-H3-Image's VAE.
  - The reason at `docs/ops/checks/doc_link_absent.md:433` is stale.
  - `bench/control_vector/eval_multivector_erasure.py:906` prints the wrong VAE name.
  - Six dated bench runners now decode with the release VAE, so they no longer reproduce their dated records. They are listed in the review: `bench/run_wave2_director_storyboard_redub.py:1193`, `bench/run_multishot_film_2026_11_23.py:105`, `bench/run_zero_code_gpu_trio_2026_11_23.py:91`, and three under `bench/control_vector/`.
- **`d64be45e`:** `bench/preflight_transform.py:221-223` audits the whole graph as one frame if any node is `single_frame`, so an off-grid video length in a mixed graph passes silently. No current graph triggers it.
- **`63632038`:** the message overstates the keyframes change. `keyframes` is read only under `preset="custom_keyframes"` (`camera_trajectory.py:874-878`), so shipped graphs are unaffected either way.
- **Red repo checks, from `bench/run_checks.py` at 12:20 with CUDA hidden.** None was caused by mrh3's commits; all five were red at 10:33 too.
  - `check_heylook_prompts`: `provenance_and_llm_pairs_contracts`.
  - `check_override_routing`: no module `comfy_api`.
  - `check_prompt_bank`: `docs/prompting/prompt_bank.md` is stale; rerun `bench/build_prompt_bank.py`.
  - `check_prompt_docs_sync`: 1 drift.
  - `check_reference_encode`: `Llama2_.forward` copy source.
- **Not graded on CPU:** `check_clone_v_wiring`, `check_correctness`, `check_distill_grid`, `check_sam31_corrections_on_card`, `check_vsa_core_patch`, and the three Sol checks. The Sol checks were run separately on the card and passed.
- **Uncommitted edits from another session were in the tree** at the time of writing: `bench/check_audio_rules.py`, `bench/preflight_transform.py`, `docs/ops/checks/index_15.md`, `h3_image_nodes.py`, `workflows/h3_config.py`. Leave them to their owner.
