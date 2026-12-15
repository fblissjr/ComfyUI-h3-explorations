# 3D Sight: from a text brief to a scene scan

Written 2026-12-15 on the Mac, from the code and the docs. No model was run and no render was seen here. What 3D Sight does today is on [`../3d_sight.md`](../3d_sight.md); read that first.

## State

- 3D Sight adds a text brief to the prompt expander's input. It reaches the render only through the expander's words.
- Today's fixes (pack `ea2eff0a`, `881e2423`; app `8e5b8ce`, `8532f21`, `d00dd97`) made the brief honest: no assumed field of view, wording per slot, a notice when the measurement is skipped.
- The owner sees photoreal subjects come out better in image edits with the toggle on. The old brief carried a lens line and the words "ground-truth" and "real"; the fix removed them. Whether that line was doing the work is not known.
- No render record for 3D Sight is in this repo. The session on the render machine ran two video pairs on 2026-12-15 and has not written them down here.

## The one step to run next

Four stills at one seed, on an image edit of a real photo with a person in it, where the photographed look matters. No code is needed: the extra text is pasted into the idea by hand.

1. Toggle off.
2. Toggle on, as it is now.
3. Toggle off, with one generic photography sentence pasted in and no figures from the picture.
4. Toggle on, with the lens line the fix removed pasted in by hand (`git show ea2eff0a^:video_geometry.py` has its wording).

Read the four expanded prompts before rendering. The owner's eye judges the stills. Arm 2 against arm 1 says whether the effect is real today. Arm 3 against arm 2 says whether the measurement beats photography words. Arm 4 against arm 2 says whether the fix cost something; pasted into the idea, the lens line sits earlier and weighs more than it did at the end of the brief, so read arm 4 as an upper bound. Add the set to the "What has been shown" section of [`../3d_sight.md`](../3d_sight.md) by file name and seed.

## Paths after that, in order

Each one needs its own real scene against a baseline before it is kept.

1. **Stay silent unless right.** Measure only when the first picture is the scene: first-frame video and single-picture edits. Skip `ref2va`, multi-picture edits and a flat depth class. One rule at the call site in `app/heylook_bridge.py`.
2. **Scene scan.** Perception writes one cached record per picture, keyed by the picture's hash. Every toy and the expander read the record; nothing measures again on Expand.
   - Tier 1, run when the queue is idle: MoGe-2 points, mask and field of view, with a fallback on close framing ([`../masked_v2v/meta_perception_models.md`](../masked_v2v/meta_perception_models.md) records the estimate swinging on a tight close-up).
   - Tier 2, run on a tap and stored on the same record: a SAM 3.1 mask for the tapped thing; Sapiens2 matte and pose for a person; Sapiens2 parts on request.
   - Models unload after use. The larger Sapiens2 pointmap stays out.
3. **Tap anything.** Tap a thing on the photo and see its mask, distance and real size. SAM 3.1 and MoGe-2, both already nodes (`subject_track.py`, `video_geometry.py`).
4. **Tap to focus.** A live blur preview from the depth, snapping to the nearest eye, with the matte for hair edges. The focus distance and aperture go into the prompt as photographer's words. The preview can also be saved as a refocused still, which needs no diffusion pass.
5. **Drop here.** Tap a spot, get a reticle at true scale, and place an insert behind a tapped thing.
6. **Drag the camera** on the splat preview to author a move for `MiniMaxH3AppendCameraTrajectory`.
7. **Relight.** Only if a hand-written light direction changes a still. Needs a normals model, which is not in the store, or normals derived from the points.

## Known wires and unknowns

- `h3_image_nodes.py` has no mask input: the MiniMax-H3-Image path takes no pixel mask today. A pixel mask enters through `MiniMaxH3EditGuider` (the `mask` input in `edit_guidance.py`). Whether that places an insert on a single frame is untested. Check this before building any Drop Here interface.
- A raw depth map sent to the expander as a picture is a risk, not a plan: it can shift picture numbering and be described as art. Marks drawn on the real photo are the safer way to show the expander geometry.
- Camera height and pitch need a floor plane, or a person's upright axis from `MiniMaxH3BodyPose`. Neither is built or tried.
- The 2026-10-11 ruling for the masked lane, show the model layers and hand it no figure as a number ([`../masked_v2v/meta_perception_models.md`](../masked_v2v/meta_perception_models.md), "Depth and geometry"), points the same way as paths 3 to 6.

## Not in this plan

A scene, person or object probe, and thresholds fitted from labelled photos. The slot rule in path 1 covers most wrong-picture cases; revisit if it does not. If it comes back, the first use is telling a tight portrait from a wide scene for the field-of-view fallback, and the embeddings to fit it on are already served by Heylook (`POST /v1/embeddings`, on its non-evicting worker).
