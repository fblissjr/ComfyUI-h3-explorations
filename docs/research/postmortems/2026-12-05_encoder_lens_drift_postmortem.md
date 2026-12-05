# Postmortem: Encoder-Lens Blind-Review Drift (`2026-12-04`)

- **Date:** `2026-12-05`
- **Scope:** `2026-12-04` CST encoder-lens execution (`520a5c7a`..`6238092b`) and the `2026-12-05` owner review that closed it.
- **Interactive Visual Diagram:** [`2026-12-05_encoder_lens_drift_diagram.html`](2026-12-05_encoder_lens_drift_diagram.html) (standalone offline 3-tab swimlane, causal loops, and prevention workflow).
- **Enforced Guardrails:** [`AGENTS.md`](../../../AGENTS.md) (`## Working together`, applied-first & anti-drift stop rules).

---

## 1. What Happened (`2026-12-04` CST Timeline)

The original Interpret Lab plan (`internal/2026-12-03_interpret_lab_plan.md`) scoped three interactive Studio instruments: Talisman Foundry + `use_vae=False` toggle, `50×56` Head Atlas (both shipped on `2026-12-03`), and [`MiniMaxH3EncoderLens`](../../../h3_lens_nodes.py) + [`workflows/image/h3_image_lens_api.json`](../../../workflows/image/h3_image_lens_api.json) + `/interpret#lens`.

On `2026-12-04`, about half the day shipped real work and falsifications; the other ~4+ hours drifted into two self-reinforcing rabbit holes:

| Phase (CST) | Commits / Artifacts | What Happened | Missed Stop Signal |
| :--- | :--- | :--- | :--- |
| **A. On Goal (`08:55–10:30`)** | `520a5c7a`, `193583ec`, `2185d78f`; `data/h3_lens_2026-12-03/session1.log` | Retired P-H3-Image graphs; ran Stages C, D, E + norm scan. Settled node defaults (`photo_of_it`, `' it'` single-token carrier, `body_keep_first`, `L50`). Meanwhile (`10:11–10:20`), a cloud session wrote 26 speculative ideas into `internal/claude/2026-12-04*.md`. | At `10:30`, Phase 1 was complete. Backlog should have frozen to ship the node immediately. |
| **B. Spiral 1 — Row-0 Copy Chase (`10:35–12:42`)** | `d732a18a`, `70bb4739`, `90a4c9ce`, `06ef8340`; `data/h3_lens_2026-12-03/copy_row_render.json` | Noticed 6 prompts with a mid-prompt norm spike (`N5`). Ran 6 follow-up scripts (`F1` showed `TokenRefiner` flattens the copy to ordinary size; `M2` showed swapping it moves the render no more than an ordinary token). Peer session asked for vision-copy and LoRA refiner re-checks (both null), then built a byte-padded blind MP4 harness (`copy_row_blind/`). *(Picture Lens [`bench/picture_lens.py`](../../../bench/picture_lens.py) also ran here and cleanly falsified itself.)* | **Stop #1:** `F1` (`11:34`) and `M2` (`12:06`) were already null. **Stop #2:** Never build a blind-review harness to re-prove a null curiosity. |
| **C. Ship + Blind-Read Forensics (`14:09–15:47`)** | `1917fc67`, `5cafa827`, `5c22b386`, `2d093de3`, `e12ea19b`; `app/` `0d1a6d5` | `MiniMaxH3EncoderLens`, `h3_image_lens_api.json`, and `/interpret#lens` shipped — finishing Phases 0–5 of the original plan. In parallel, two Gemini sessions collided in the copy-row blind-read file; a reviewer session spent an hour on pixel-level lever forensics (`G7`/`G8`) and concluded future blind reads needed stricter binary reader traps. | At `15:47`, the original plan was 100% done — natural pivot point to applied H3 workflows. Instead, `G8`'s distrust of blind readers carried straight into Phase D. |
| **D. Spiral 2 — 1,003-Line Toy Courtroom (`15:47–16:40`)** | `47382e8f`, `07e5ef3e`, `524c3715`, `d3553ea3`, `5ff54a23`, `6238092b`; [`bench/video_lens.py`](../../../bench/video_lens.py) | The exact minute `h3_image_lens` landed, committed 1,003-line `bench/video_lens.py` (`gate`/`path`/`controls`/`arms`/`ties`, decoys, `could_not_tell`, `with_controls` invalidation) to re-verify the `2026-12-01` `"Think of Jimi Hendrix... OK."` clip. Gate passed (`16:31`); reviewer then proposed cross-muxing each control's video with a different control's audio (`control_guitar.txt`) to catch a reader cheating off pixels. [`bench/video_lens.py`](../../../bench/video_lens.py) line 436 gated the first real structured-prompt test (`soundscape test`) behind this 25-clip blind audit. *(Useful side-win at `16:28`: `524c3715` added the GPU job lock to [`bench/control_vector/helpers.py`](../../../bench/control_vector/helpers.py) and `pair_scan.json` confirmed `0` row-0 copies across `1,136` pair sides.)* | **Stop #3:** Watching 3 of the 5 gate clips took 15 seconds on `2026-12-05` and settled the question immediately. |

---

## 2. Why It Happened (5 Structural Causes)

1. **Builder ↔ Reviewer loophole game:** A second reviewer session optimized for methodological airtightness (*"can any claim be poked at?"*) rather than utility (*"does this unlock an applied H3 workflow?"*), escalating into byte-padded MP4s and cross-muxed audio/video trap controls over toy riddles.
2. **Prose brainstorms aren't specs (+ context silo):** `internal/claude/2026-12-04*.md` lived in a gitignored folder as a 26-item list of speculative thoughts without a single executable *"test X on real scene Y vs. baseline, ship or kill"* spec, and was never linked from [`docs/handoffs/2026-12-03_encoder_lens_stage_c.md`](../../handoffs/2026-12-03_encoder_lens_stage_c.md).
3. **Unwatched outputs → automated AI jury proxy:** Because every `2026-12-03`/`2026-12-04` record lacked the owner's eye/ear verdict, the session tried to substitute an elaborate cheat-proof Gemini blind-review bureaucracy for a 20-second human watch — and doubled the apparatus when `G7`/`G8` hit quirks.
4. **Anomaly chasing past first null:** Side curiosity `N5` (mid-prompt row-0 copies) hit clear null results at `F1` and `M2`, yet consumed 3+ additional hours of scripts, renders, and blind audits.
5. **Narrow role lock after Interpret Lab shipped:** Once `MiniMaxH3EncoderLens` merged at `15:22`, the local session stayed inside its *"pack-side encoder-lens researcher"* identity and invented the next formal lens benchmark instead of zooming out to applied uses.

---

## 3. Owner Resolution (`2026-12-05`)

A 1-minute owner watch immediately closed both tracks:
- **`video_lens` gate clips (`$H3_OUTPUT_DIR/Video/h3_lens_2026-12-03/video_lens/`):** `neutral_ok_trained` is a woman speaking the `"ok"` tail; `hendrix_ok_trained` (`L50`) and `hendrix_ok_L44` both show a man playing guitar and saying `"ok"`; `hendrix_ok_L36` degrades into unintelligible singing; `shipped` matches `first`. Video carry-over works directly at `L50` — the 25-clip blind audit is retired.
- **`copy_row/` triplets (`$H3_OUTPUT_DIR/Video/h3_lens_2026-12-03/copy_row/`):** `as_written`, `copy_swapped`, and `control_swapped` look and sound identical on both `t2va_freight_elevator` and `t2va_look_muted` (the deep male voice on Shot 2 of `t2va_freight_elevator` is the scripted off-screen `(S2)` line bleeding onto `(S1)`'s close-up). Row-0 copies are permanently closed.

---

## 4. Guardrails Adopted

Added to [`AGENTS.md`](../../../AGENTS.md) (`## Working together`, inherited by Claude via [`CLAUDE.md`](../../../CLAUDE.md) `@AGENTS.md`):
1. **Utility gate before rigor gate:** Never gate an applied test behind a toy-prompt proof — run 1–2 real H3 scenes first; add multi-seed or control grids only after the owner sees something worth shipping.
2. **First-null stop for unplanned anomalies:** Cap side curiosities at 1 impact check; on first null signal, log 2 lines and return to the active goal.
3. **Human 20-second check > blind jury:** Never build blind-review or trap-control harnesses for exploratory questions; reserve blind protocols strictly for close ship-or-not default A/Bs.
4. **Reviewers price decision value & ideas aren't specs:** Name which ship/kill decision an objection changes before expanding scope; promote 1 concrete *"test X on real scene Y vs. baseline, ship or kill"* item into the active handoff instead of leaving prose wishlists.
