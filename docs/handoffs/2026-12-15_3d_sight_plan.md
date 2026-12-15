# 3D Sight: from a text brief to tools that write plain words

Written 2026-12-15 on the Mac, from the code and the docs, then revised the same day after the session on the render machine reported its runs. No model was run and no render was seen on the Mac. What 3D Sight does today is on [`../3d_sight.md`](../3d_sight.md); read that first.

## State

- 3D Sight adds a text brief to the prompt expander's input. It reaches the render only through the expander's words.
- Today's fixes (pack `ea2eff0a`, `881e2423`; app `8e5b8ce`, `8532f21`, `d00dd97`) made the brief honest: no assumed field of view, wording per slot, a notice when the measurement is skipped.
- The render machine's session ran four comparisons at one seed each: a first-frame video, a `ref2va` video, an image edit of a room, and an image edit of a person with four arms and six hand-written probes. Its records are in that machine's untracked `data/results/2026-12-15_3d_sight_ab/`, and the media under `$H3_OUTPUT_DIR` in `Video/sight_ab_20261215/` and `Image/sight_ab_20261215/`. What follows is that session's report, not something seen here:
  - In none of the four did a figure from the brief reach the expanded prompt.
  - The lens line the fix removed, pasted back as part of the old brief, did not reach the prompt either.
  - One plain photography sentence in the idea did reach the prompt, and gave the only still with a visibly soft background.
  - Hand-written focus, light-direction and placement words each changed a still the way they asked. The two light probes also changed the sky.
- The owner sees photoreal subjects come out better in image edits with the toggle on, and says so of image edits in general, not of one case. That session does not see the difference at sheet size on its one test. Its one lead: with either brief the expander moved the setting into its keep-list, so less of the picture was re-rendered.
- A caution on every off and on pair: the request differs between arms, so the expander samples a different prompt either way, and one Expand per arm cannot separate the brief from that variance. The hand-written probes skip Expand and do not have this problem.
- The runs are written up in the "What has been shown" section of [`../3d_sight.md`](../3d_sight.md), by the session that ran them (`f456e240`). That section is the record; this file is the plan.

So the brief does not carry specifics into the prompt, and plain words in the idea do. The plan moves from improving the brief to tools that write plain words.

## The one step to run next

The owner has noticed over many image edits that the toggle makes them better. That outweighs one still at one seed, so the brief stays in Expand until this test is judged.

The 2026-12-15 person edit was not a fair case: it asked to move the camera, and the brief's closing sentence says not to contradict placement (`video_geometry.py::format_spatial_3d_brief`). The session's own lead, that the brief made the expander keep more of the source, would read as a better edit whenever the framing is meant to stay.

On two image edits of the kind the owner normally makes, with the framing kept, at one render seed each:

- A: toggle off.
- B: toggle on.
- C: toggle off, with only the brief's closing sentence added to the idea. No measurement.

Expand each arm at a few expander seeds and read where the setting lands in each prompt before rendering anything; one Expand per arm cannot separate the brief from the expander's variance. Then render one still per arm and hand the owner the sheets.

- If C matches B to the owner's eye, replace the brief with that sentence. The benefit then reaches every slot, and the measurement leaves Expand.
- If only B does it, the numbers matter. Keep the brief and rename its depth classes.
- If neither differs from A, retire the brief.

Rules for this test:

- Do not reword the brief until it is judged. Reading the camera preview's cache and skipping `ref2va` do not change what a single-picture edit sends, so they can go in first. Renaming the classes does, so it waits.
- Photography words stay out of arm C. They add a look the brief never had, and would decide the comparison on their own.
- Sheets by file name at the matched seed, not a blind protocol. Go blind only if B and C are close.
- More edits only if the first two are worth it.

## Paths after that, in order

Each one needs its own real scene against a baseline before it is kept.

1. **A photography add-on.** One sentence of photography wording as an add-on or a lens. It is the only arm that produced the photographed look, and it uses no measurement. No lens concept with a photography name turned up in the lens files; that search was not exhaustive.
2. **Stay silent unless right.** Skip `ref2va`, multi-picture edits, a flat depth class, and an idea that asks for a new framing. The slot cannot see the last case; the idea text can. One rule at the call site in `app/heylook_bridge.py`. Rename the depth classes to speak of depth only, after the test above is judged: a beach portrait was called a full room.
3. **Tap to focus, the first toy.** Relative depth, a live blur preview, a tapped focus plane, and plain focus words written into the idea. No f-stops and no metres: whether H3 follows a number is untested. It needs only that 3D Sight read the camera preview's cache (`CameraSplatCache` in `app/camera_preview.py`) and give depth at a point. The preview can also be saved as a refocused still with no diffusion pass. Eye snap and the hair matte come later; try upsampling the depth with the photo as guide before adding a matte model.
4. **Relight, as words.** Direction words landed on the first try and need no normals. The thing to solve is the sky changing with the light. A shading preview is later; a surface-normal checkpoint is in the model store, loaded by nothing ([`../masked_v2v/meta_perception_models.md`](../masked_v2v/meta_perception_models.md), the 2026-12-15 note).
5. **Drop here, as words first.** Placement and occlusion came out right from words alone on two pictures. Add a scale reticle once the field of view can be trusted. Paste the insert's pixels and blend with an ordinary edit pass only if words fail. Not through the edit guider: see below.
6. **A wider scan** only when a second toy needs one. Then: measure on attach under the existing memory rule (the card if free memory clears `MOGE_MIN_FREE_VRAM_GB`, else the CPU), key on the picture's content hash plus `max_edge`, the field-of-view mode and the checkpoint, and keep the record in memory so it is wiped with the upload.
7. **Drag the camera** on the splat preview, and **check the output** against the source. The check has to know the edit's intent, since a reframing edit is meant to change the layout.

Dropped: "tap anything" as its own step, and lens words taken from the measurement. Both need a field of view that can be trusted.

## What the measurement can and cannot be trusted for

- The assumed field of view and the measured one give depths several times apart on the same picture, and can flip its depth class. The readings are in `measured_fov.txt` in the results folder above.
- Framing does not predict a bad reading: the wide room read wrongly and steadily, the tight selfies read steadily. A guard has to be on the reading itself: a plausible range, or agreement with a second reader. The first version of this plan said "a fallback on close framing"; that was wrong.
- Until such a guard exists, show order and never size. Which thing is in front does not depend on the field of view; how many metres away it is does.

## Known wires and unknowns

- `h3_image_nodes.py` has no mask input: the MiniMax-H3-Image path takes no pixel mask.
- The `mask` input of `MiniMaxH3EditGuider` is an edit weight between two prompts' predictions (`edit_guidance.py`, the input's tooltip), not an inpaint mask, and it carries no pixels. No graph under `workflows/image/` wires the guider. MiniMax-H3-Image samples with no guidance ([`../image/h3_image.md`](../image/h3_image.md)), and whether a two-pass guider is valid on it is not known. A masked edit also raises unless the latent is 5D; whether the H3-Image latent is, is not checked.
- Tier 2 of a scan (a mask for a tapped thing, a matte, pose) has no route yet. The nodes are graph nodes built for video batches, so a tap would wait behind renders in the queue, or the models would sit beside a loaded H3 in the Studio process. Their memory cost is not checked.
- Expand's keep-list drops what the idea does not name: a table lamp vanished from both room edits and a cap from both stairwell clips, per that session. Every tool that writes through Expand inherits this.
- If the expander is ever shown marks, draw them on the copy that goes to Heylook only, replacing picture 1's copy, so numbering holds and H3 never sees them. No test has been run.
- A raw depth map sent to the expander as a picture is a risk, not a plan.
- The 2026-10-11 ruling for the masked lane, show the model layers and hand it no figure as a number ([`../masked_v2v/meta_perception_models.md`](../masked_v2v/meta_perception_models.md), "Depth and geometry"), is about what H3 is shown, not the expander. The brief's failure to carry figures points the same way.

## Not in this plan

A scene, person or object probe, and thresholds fitted from labelled photos. If a probe comes back, the embeddings to fit it on are already served by Heylook (`POST /v1/embeddings`, on its non-evicting worker).
