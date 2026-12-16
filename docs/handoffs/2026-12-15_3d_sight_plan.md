# 3D Sight: from a text brief to tools that write plain words

Written 2026-12-15 on the Mac, from the code and the docs, then revised the same day after the session on the render machine reported its runs, and again that evening by that session once the blind test was judged. No model was run and no render was seen on the Mac. What 3D Sight does today is on [`../3d_sight.md`](../3d_sight.md); read that first.

## State

- 3D Sight adds a text brief to the prompt expander's input. It reaches the render only through the expander's words.
- Today's fixes (pack `ea2eff0a`, `881e2423`; app `8e5b8ce`, `8532f21`, `d00dd97`) made the brief honest: no assumed field of view, wording per slot, a notice when the measurement is skipped.
- The render machine's session ran four comparisons at one seed each: a first-frame video, a `ref2va` video, an image edit of a room, and an image edit of a person with four arms and six hand-written probes. Its records are in that machine's untracked `data/results/2026-12-15_3d_sight_ab/`, and the media under `$H3_OUTPUT_DIR` in `Video/sight_ab_20261215/` and `Image/sight_ab_20261215/`. What follows is that session's report, not something seen here:
  - In none of the four did a figure from the brief reach the expanded prompt.
  - The lens line the fix removed, pasted back as part of the old brief, did not reach the prompt either.
  - One plain photography sentence in the idea did reach the prompt, and gave the only still with a visibly soft background.
  - Hand-written focus, light-direction and placement words each changed a still the way they asked. The two light probes also changed the sky.
- The owner sees photoreal subjects come out better in image edits with the toggle on, and says so of image edits in general, not of one case. That session does not see the difference at sheet size on its one test. Its first lead, that the brief moved the setting into the expander's keep-list, did not stand: the toggle-off photography arm kept the setting too, and a hand-written probe with no brief also missed the step-back.
- A caution on every off and on pair: the request differs between arms, so the expander samples a different prompt either way, and one Expand per arm cannot separate the brief from that variance. The hand-written probes skip Expand and do not have this problem.
- The runs are written up in the "What has been shown" section of [`../3d_sight.md`](../3d_sight.md), by the session that ran them (`f456e240`). That section is the record; this file is the plan.

So the brief does not carry specifics into the prompt, and plain words in the idea do. The plan moves from improving the brief to tools that write plain words.

## The owner's first verdict: likeness

Said of the edits of the two pictures of the owner and their wife, with the key still closed: the stills barely look like the originals. That holds across the arms, so the brief is not what decides likeness, and likeness matters more than any difference the blind test was built to find.

What is already on record:

- An edit is not a change to the picture's pixels. The picture rides ahead of the one being made as a reference, and the whole frame is drawn again ([`../image/h3_image.md`](../image/h3_image.md), "it is ref2va's design").
- Words in the prompt outrank the picture where they disagree, and a person described against their picture lost their face while one described in agreement kept it (the same doc, "Prompts written for H3 video", 2026-11-11). The man's cap was dropped in that run too.
- The edit expander is told to list face and identity among what stays, and never to call an expression or pose unchanged when the edit moves it (`docs/system_prompts/h3_image/edit_system_prompt.md`, beat 1). Both edits that lost likeness asked for a new expression.

What the ten prompts for those two pictures say, as the session that ran them reported after reading them:

- All ten say to keep the identity of `<Picture 1>`, and none describes a face, an age or a build in words. So a description competing with the picture is not the cause here.
- The cap was removed by the prompt. All five prompts for the man tell H3 to remove it and show hair. His idea was written as a description of what he wears, and the expander took it as his whole outfit. An idea has to be written as a change, or the expander removes what it leaves out.
- Both ideas asked the face to change: a smile and glasses, a laugh and a head turn. The system prompt's rule was followed, and H3 was told to redraw both faces. On the workshop picture, whose idea left the face alone, all five prompts keep his face and expression.
- The render path is sound: that session re-rendered an earlier graph at its seed and got the same still.

So the fault was in the test's ideas, as the owner guessed, and two questions are left:

1. Does likeness hold when the idea leaves the face alone? Answered by the owner on 2026-12-15, with the key closed: "those all look like me and her". Read here as said of the second blind run (the same two pictures, one added garment each, the same five arms, in that session's `face_kept/` folder); the owner did not name the sheets. So every arm keeps the person when the face is left alone, and no arm is what decides likeness.
2. Can an edit change an expression and keep the person? Hand-written, without Expand, one seed: the same small edit with the expression changed and identity stated apart from it (the same person and features as the picture, only the expression changes), against the expression changed with no such sentence. If the first holds, the fix is one sentence in the edit system prompt, which today stops the expander from saying anything about the face stays once the expression moves. Run only if the owner asks.

The fix this points at is in the edit system prompt (`docs/system_prompts/h3_image/edit_system_prompt.md`, the file the expander loads; `bench/check_prompt_docs_sync.py` pins phrases in it). It forbids inventing an accessory the request did not ask for and says nothing about removing one. The aspect-ratio variant beside it (`edit_aspect_ratio_system_prompt.md`) carries the same lines, is checked against the same pins, and is the one behind the `h3-image-edit-ar` preset (`heylook_client.py`, `docs/system_prompts/presets.toml`), so the change goes into both files and the preset is synced to Heylook after. Two rules to try, after the blind runs are judged, since they change what Expand writes:

- Everything the request does not mention stays. A request that says what someone wears adds or replaces those items and removes nothing else.
- When the request changes an expression or a pose, still say the person is the one in `<Picture N>` with the same features, and name only the expression or pose as changed. Refer to the features by the picture; do not describe them, since words outrank the picture.

The test for both is the pair of ideas that failed, unchanged: the man's ("He's wearing ... and he's smiling") and the woman's (the laugh and the head turn), expanded with the amended prompt at the same seeds. Kept if the cap stays and the owner recognises both people.

The first rule is written and live as of 2026-12-15: pack `4b42b982` and `c323ddc1` in both files, and both presets synced with the paragraph the owner keeps on the server left in place. The wording as first written still lost the cap in the Studio's Expand; the second, with a worked example of a wearing request, kept it. What each wording did per expander model is in the render machine's `no_removal_rule/NOTES.md`. The man's idea still has his t-shirt replaced by the jacket, and no still was rendered from it. The second rule, on expressions, is not written.

## The blind test is judged, and the step after it

The test this section used to describe has been read by the owner. The record is "What has been shown" on [`../3d_sight.md`](../3d_sight.md) and the render machine's `face_kept/NOTES.md`; the design is in this file's history.

- On the two pictures the owner judged, toggle on and toggle off at one expander seed are the pair the owner ranked together, and a second Expand with the toggle off moved the still further than the brief did. Of the outcomes this plan listed, that is "no arm differs from off", with one exception: on one picture the old brief gave the still the owner liked most, and it did not repeat on the other.
- This plan's answer to that outcome was to retire the brief. The owner has not said so. Recommendation: retire it from still edits once the control below exists, because a second Expand changed more than the brief did.
- The first set's other three pictures were never judged; the owner set them aside as made before the prompt fix.

The one step promoted from here is now shipped in Studio (`app/` `a0be6df`, backed by `scene_geometry.py::nearness_to_grayscale_rgb` `85220adc` and the Stage B `RGB -> Heylook, depth -> H3` Expand check in `data/results/2026-12-15_3d_sight_ab/depth_fill/expand_ab.json`): marking a picture `Layout only` sends H3 a grayscale depth picture in place of the photo while keeping its layout and taking identity and surfaces from the prompt and other pictures. The `+3D Sight` toggle remains untouched pending the owner's decision. The matched pair through the live Studio is written up in [`../3d_sight.md`](../3d_sight.md): the mark is kept, with a head-size fault logged.

## Paths after that, in order

Each one needs its own real scene against a baseline before it is kept.

1. **A photography add-on.** One sentence of photography wording as an add-on or a lens. It is the only arm that produced the photographed look, and it uses no measurement. No lens concept with a photography name turned up in the lens files; that search was not exhaustive.
2. **Word it by the role the measured picture plays.** The owner's point: the toggle suits an edit in place and not a reference, so one wrapper for every slot is the fault. Today the wording differs only between a still and a video (`is_video` in `video_geometry.py::format_spatial_3d_brief`), and "do not invent contradictory placement" goes out on every slot.
   - The picture is the canvas and stays (an edit in place): say to keep its layout, with or without the figures, as the test above decides.
   - The picture is the canvas and the camera leaves it (a first frame, an edit that asks for a new framing): say nothing about placement. H3 is given the frame itself, and a camera move from depth already has its own route as a proxy clip (`MiniMaxH3AppendCameraTrajectory`).
   - The picture is a reference (`ref2va`, several pictures): say nothing.
   - The slot tells the first from the third. It cannot see an edit that asks for a new framing, so put that condition in the sentence and let the expander resolve it from the idea: keep the layout unless the idea asks for a different framing or camera position. That wording is a new arm, after the test above is judged.
   - Also skip a flat depth class, and rename the classes to speak of depth only: a beach portrait was called a full room.
   - Notes, not steps: a brief about parallax for video, and a badge that marks which of several pictures is the location so that one is measured. Neither has a render behind it.
3. **Tap to focus, the first toy.** Relative depth, a live blur preview, a tapped focus plane, and plain focus words written into the idea. No f-stops and no metres: whether H3 follows a number is untested. Built on 2026-12-15 by its own session on the render machine (app commits `9db5d11` and `2f79904`, not on origin when this was written): a route that gives the depth band at a tapped point, a blur preview drawn in the browser, and one sentence by band appended to the idea. It could not reuse the camera preview's cached entries, which hold a centre crop and not the whole still, so a still gets its own entry in the same cache object (`CameraSplatCache` in `app/camera_preview.py`), dropped with the upload. Open on it, per that session: the sentence names a band and not the thing tapped, and in its one check a far tap left the foreground figure sharp; nothing is tested on a phone, with the toggle on, or at a second seed. The preview can also be saved as a refocused still with no diffusion pass. Eye snap and the hair matte come later; try upsampling the depth with the photo as guide before adding a matte model.
   - Focus words can move the camera. Two reports, neither seen here: in the hand probes the near-focus still stepped back where the deep-focus one did not, and in the marked-tap hand test a near focus target was reported to recompose the shot around it. So a tap's sentence needs the same keep-the-framing clause as an edit in place. Test it on one still before adopting it: the near target with and without that clause, same seed.
   - A ring on a copy names an existing thing well and does not pin a spot on an empty surface, per the same hand test. Placement stays with words read off the depth.
4. **Relight, as words.** Direction words landed on the first try and need no normals. The thing to solve is the sky changing with the light. A shading preview is later; a surface-normal checkpoint is in the model store, loaded by nothing ([`../masked_v2v/meta_perception_models.md`](../masked_v2v/meta_perception_models.md), the 2026-12-15 note). One clay-shaded picture sent to H3 as its only reference held the layout and, as the session that ran it read the still, did not put its light where the shading's light was; the prompt named no direction, so it is one still and no test of relighting.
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
- A depth picture sent to the expander as a labelled helper was tried once on 2026-12-15 (the render machine's `heylook_depth/`). The expander kept it out of the prompt as told, and its prompt and reasoning matched the ones written without it.
- The 2026-10-11 ruling for the masked lane, show the model layers and hand it no figure as a number ([`../masked_v2v/meta_perception_models.md`](../masked_v2v/meta_perception_models.md), "Depth and geometry"), is about what H3 is shown, not the expander. The brief's failure to carry figures points the same way.

## Showing the expander more than text

The owner's question: why send Heylook only text when it reads pictures, video and sound. Checked on 2026-12-15 against the app and the Heylook source on the Mac: Expand sends pictures and text and nothing else; Heylook accepts a video block made of frames, and has an audio input type; a camera move reaches the expander as a text brief (`describe_camera_trajectory_brief`, called in `app/heylook_bridge.py`), while H3 is given the proxy clip.

What the selected expander can take decides which of these can run. Per the render machine, the Gemma 4 model used for the test lists vision only in the Studio's catalog: no video and no system media. So every item below is gated on the selected model's capabilities (`GET /v1/models`), with today's text as the fallback.

One step is promoted, for after the test above is judged: a marked tap. Draw a ring on a copy of the picture where the owner tapped, send Heylook the marked copy in place of the clean one, and give H3 the clean one. One Expand and one still against the same request without the mark. It runs on a vision-only model, and it answers the weak point of tap to focus, which is that a tap gives a place and not a name.

Next, once a video-capable expander is selected: on one first-frame video with a camera move, Expand with the text brief against Expand with the proxy clip's frames sent as a video block, both arms on that model. The frames already exist and the expander would see what H3 sees under the same `<Video N>`.

The rest are notes until one of them has a prompt that is wrong without it:

- Frames of a reference video, for video edits and extensions. What Expand sends for those slots today was not traced.
- A tighter crop of a subject, for details the expander drops. Not shown to be needed: the cap was missed in the two-picture stairwell run, and was named in every arm when the same picture was sent alone to another model.
- The depth map or the top-down map as a picture. If no arm of the test above beats off, there is no wrong prompt for it to fix. The depth picture was tried once and changed nothing ("Known wires and unknowns"); the top-down map was not tried.
- Sound from a reference clip. No model in the Studio's catalog advertised audio, per the render machine.

Sizing pictures for whichever expander is selected, with no rule per model family in the pack or the app. This also waits for the test above, since it changes the pixels the expander gets:

- Model loaded: ask Heylook what size that model wants (`heylook_client.py::plan_heylook_images`, which calls `POST /v1/models/{id}/image-plan` and today has no caller outside a bench check), and resize once to that.
- Model not loaded: fall back to the advertised geometry. `heylook_client.py::prepare_heylook_image` reads three of its fields; add `max_soft_tokens`, following Heylook's own solver (`solve_aligned_size_for_budget` in its `vision_resize.py`).
- The same call, without a budget, shows what size the selected model saw a picture at.

A helper picture must not shift `<Picture N>` numbering. Replace a picture's copy, or use the system-media route where the model has one; a caption telling the expander to ignore a picture is not a guard. The Studio's prompt lint is: per the render machine it rejects a prompt that cites a picture H3 will not receive.

## Not in this plan

A scene, person or object probe, and thresholds fitted from labelled photos. If a probe comes back, the embeddings to fit it on are already served by Heylook (`POST /v1/embeddings`, on its non-evicting worker).
