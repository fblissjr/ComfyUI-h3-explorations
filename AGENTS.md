# ComfyUI-h3-explorations

Custom ComfyUI nodes ([`nodes.py`](nodes.py)), generated API workflows ([`workflows/build_workflows.py`](workflows/build_workflows.py)), research docs ([`docs/README.md`](docs/README.md)) and verification tools ([`bench/README.md`](bench/README.md)) for MiniMax H3 joint audio-video and single-frame image generation.

This file keeps only rules that have prevented a real mistake, and points at the file that owns everything else. Do not trust prose; cite the observable. Where a doc and the code disagree, the code is right and the doc gets fixed ([`docs/ops/evidence.md`](docs/ops/evidence.md)). Prose carries no measurement: name the command or constant that holds it ([`docs/ops/prose_measurements.md`](docs/ops/prose_measurements.md)).

## Rules

1. **Never run `uv` here** (`uv run`, `uv sync`, `uv add`). With ComfyUI's `.venv` active it has emptied `.venv` and dirtied `uv.lock`. Use the venv's python: `COMFY="$(cd ../.. && pwd)"; "$COMFY/.venv/bin/python" <script.py>`. A standalone script calls `bench/_lib/__init__.py::bootstrap` before `import comfy`, so ComfyUI's `nodes.py` is found before ours.
2. **No owner paths or names in tracked files** (`bench/check_no_owner_paths.py`). Use `$H3_INPUT_DIR`, `$H3_OUTPUT_DIR`, `$H3_MODEL_STORE` and `$H3_CAPTURE_ROOT` from the gitignored `h3.env` ([`h3.env.example`](h3.env.example)); a shell loads it with `set -a; . ./h3.env; set +a`. The `:8188` server finds its inputs and outputs from its own CLI flags, not from `h3.env`.
3. **Git.** Check `git status` first. Commit with `git commit -F <msg> -- <paths>` after `bench/check_commit_ready.py <paths>`; `git add -- <file>` only for a new file. Never bare `git add`, `git commit -a`, bare `git commit`, `--amend` or `git push`. Leave a peer's uncommitted hunk for them. Worktrees go in `../../h3_worktrees/<branch>`, never inside `custom_nodes/`. A normal commit does not touch `CHANGELOG.md` ([`changelog.d/README.md`](changelog.d/README.md)).
4. **Never hand-edit a generated file or patch ComfyUI core.** `workflows/**/*.json` come from `workflows/build_workflows.py` and `workflows/h3_config.py`; the index blocks in `README.md`, `bench/README.md`, `workflows/README.md` and `docs/image/workflows_matrix.md` from `bench/build_index.py`; `docs/prompting/prompt_bank.md` from `bench/build_prompt_bank.py`. `vendor_config/` and `vendor_guides/` stay verbatim, `vendor/` keeps its licenses, and `archive/` and `docs/archive/` are read-only history.
5. **A node schema only grows at the end** (`bench/check_node_ids.py`, `bench/check_literal_widgets.py`). Never rename a `node_id`, never insert or reorder a node's inputs or outputs except by appending, and never use `0` as a mode sentinel on a numeric widget.
6. **Changed node code needs a reload.** `comfy restart` reloads `:8188` and refuses while the queue is busy. Check a changed schema in `GET /object_info` before regenerating workflows. `POST /free` unloads models without a restart. Machine notes are in the gitignored `.agents/rules/comfy_notes.md`.
7. **Never wire stock `SetLatentNoiseMask` onto an H3 audio-video latent.** It flattens the `NestedTensor` and corrupts the audio. Use `MiniMaxH3MaskedSource` ([`video_mask.py`](video_mask.py)) or `MiniMaxH3FreezeAudio` ([`audio_freeze.py`](audio_freeze.py)).
8. **Lengths, canvases and audio come from the rule modules, not from memory:** [`docs/core/h3_fundamentals.md`](docs/core/h3_fundamentals.md) is the generalized always-on H3 architectural & generation contract, backed by [`h3_rules.py`](h3_rules.py) (`snap_length`, `on_both_clocks`, `trained_video_canvas`) and [`h3_audio_rules.py`](h3_audio_rules.py) ([`docs/core/h3_frame_rules.md`](docs/core/h3_frame_rules.md), [`docs/core/h3_audio_rules.md`](docs/core/h3_audio_rules.md)). Run `bench/preflight_transform.py` on a graph before queuing it. The single-frame image models have their own contracts: [`docs/image/h3_image.md`](docs/image/h3_image.md), [`docs/image/p_h3_image.md`](docs/image/p_h3_image.md).

## Inputs and judging

- **Know what every input is before you queue it.** Look at every reference still and video and listen to every audio slice; never wire a `<Picture N>`, `<Audio N>`, `<Video N>`, frozen latent or per-window prompt by its filename. Prompt text must not contradict what the references show or sound like ([`docs/cross_modal_reinterpretation.md`](docs/cross_modal_reinterpretation.md)).
- **Hand-craft every render prompt from scratch — zero hardcoded CLI prompt templates.** Write prompts against [`vendor_guides/ref_en.md`](vendor_guides/ref_en.md) / [`vendor_guides/base_en.md`](vendor_guides/base_en.md) via `h3-prompt` ([`docs/prompting/prompting.md`](docs/prompting/prompting.md)), pass them via `--prompt-file` / `--pass1-prompt-file` / `--pass2-prompt-file`, and grade with `bench/grade_prompt_text.py` before queueing. Never re-add prompt-template builders to CLI runners, and never bind `(S1)` to two competing `<Audio N>` references.
- **Audio and video steer each other in H3.** Frozen audio steers the video, and the video's cadence steers the audio. Never freeze video whose tempo or lyrics do not match the target audio, and keep audio and video aligned in any training data.
- **The owner's ear and eye judge a render.** Compare renders side by side at the matched seed, by file name and frame number, with no invented scores ([`docs/ops/eval_comparison.md`](docs/ops/eval_comparison.md)).
- **Debug a failed render from the whole prompt as queued** (`bench/what_h3_got.py`), never from a paraphrase.
- **Experiment records and run data go in untracked `data/results/`**, never in tracked `bench/results/` (gitignored). **No media in `data/`**: videos, stills, strips and grids go under `$H3_OUTPUT_DIR`. **Nothing local goes to a hosted API without asking first** and naming what leaves the machine.

## Working together

- **Handoffs** are `docs/handoffs/<YYYY-MM-DD>_<slug>.md`, one file each. List the folder at session start; the session that absorbs one deletes it in that commit ([`docs/handoffs/README.md`](docs/handoffs/README.md)). Keep the open-research rows on the root [`README.md`](README.md) current.
- **Time is US Central.** Read timestamps from the clock or the file, never estimate them.
- **Keep it simple.** Simplest fix first, no bookkeeping inputs on nodes, and on an open decision a recommendation with one line of why. Delete a rule that adds friction without preventing a real bug.
- **Applied-first & anti-drift stop rules** ([`docs/research/postmortems/2026-12-05_encoder_lens_drift_postmortem.md`](docs/research/postmortems/2026-12-05_encoder_lens_drift_postmortem.md)):
  1. **Utility gate before rigor gate:** Never gate an applied test behind a toy-prompt proof — run 1–2 real H3 prompts/scenes first, and add multi-seed or control grids only after the owner sees something worth shipping.
  2. **First-null stop for unplanned anomalies:** Cap side curiosities at 1 impact check; on the first null signal, log 2 lines and return to the active goal (no peer audits or extra renders to prove a null).
  3. **No blind-review harnesses for exploratory checks:** Hand the owner 2–3 clickable matched-seed clips/sheets for a 20-second eye/ear call; reserve blind protocols strictly for close ship-or-not default A/Bs.
  4. **Price decision value & promote 1 spec:** Before a reviewer flags a loophole or extra control, name which ship/kill decision it changes (drop if none); brainstorm lists stay notes until 1 concrete *"test X on real scene Y vs. baseline, ship or kill"* step is promoted into the active handoff.
- **`agy` (Gemini):** each shell call is a fresh subshell, so set `PY` and source `h3.env` in every call. Inspect media per [`.gemini/skills/video-understanding/SKILL.md`](.gemini/skills/video-understanding/SKILL.md).

## Where to start

- [`docs/README.md`](docs/README.md) routes the docs; [`docs/what_works.md`](docs/what_works.md) is what has been shown to work.
- [`docs/ops/checks.md`](docs/ops/checks.md) lists the checks and what each defends; `bench/run_checks.py` runs them.
- Prompts: [`docs/prompting/prompting.md`](docs/prompting/prompting.md) and the `h3-prompt` skill. Covers: [`docs/cross_modal_reinterpretation.md`](docs/cross_modal_reinterpretation.md) and the `h3-cover` skill. Steering: [`docs/steering.md`](docs/steering.md), [`docs/query_routing.md`](docs/query_routing.md).
- Folder guides: [`bench/AGENTS.md`](bench/AGENTS.md), [`docs/AGENTS.md`](docs/AGENTS.md), [`docs/projects/AGENTS.md`](docs/projects/AGENTS.md), [`director/AGENTS.md`](director/AGENTS.md), [`contact_sheets/AGENTS.md`](contact_sheets/AGENTS.md), [`data/AGENTS.md`](data/AGENTS.md). `app/` is its own repo with its own guide.
- The masked video-to-video lane is parked. Its rules: [`docs/masked_v2v/lane_rules.md`](docs/masked_v2v/lane_rules.md); its projects and state: [`docs/masked_v2v/data_and_projects.md`](docs/masked_v2v/data_and_projects.md).
