# Surround & MapAnything Assessment for Our 2D-Gaussian Splat Stack (`2026-12-15`)

> **Status:** Gate 1 + Gate 2 (`A/B/C/D`) complete on RTX 4090 (`2026-12-15`) and verified by watching all four `.mp4` renders directly. Multi-view `MapAnything` surfel fusion is **parked** for standard camera pans (`Arm D` unassisted stock `cinema_50` `MoGe-2` + `<Picture 1..3>` rendered cleanly with zero hallucinated doors and crisp furniture; `Arm B` ≈ `Arm C` once `<Picture 1..3>` and aligned camera motion are provided; records in `data/results/2026-12-15_mapanything_splat_ab/`, renders under `$H3_OUTPUT_DIR/Video/mapanything_splat_ab_20261215/`). Highest-ROI next win (`0 GB` new weights): allow `<Picture 1..K>` alongside existing `MiniMaxH3AppendCameraTrajectory`. `MapAnything` stays parked unless targeting (1) exact multi-photo FoV/pose matching (`106.4°` vs. `50°`), (2) `Steal Camera Move` joint pose solve, or (3) `>90°` turns where Frame `0` leaves the frame `100%`.
>
> **Inspected sources:**
> - *Surround: Camera-Controllable 360° Video Generation from Sparse Views via Persistent 3D Conditioning* (Vuong et al., 2026; [Surround paper PDF](https://facebookresearch.github.io/surround/assets/surround.pdf)) and [`coderef/surround/README.md`](../../coderef/surround/README.md) at commit `accf4f4`.
> - *MapAnything: Universal Feed-Forward Metric 3D Reconstruction* (Keetha et al., 3DV 2026; `facebookresearch/map-anything` `v1.1.4`) and [`coderef/map-anything/README.md`](../../coderef/map-anything/README.md) at commit `b9e220c`.
> - Our 2D-Gaussian splat and scene-geometry stack: [`scene_geometry.py`](../../scene_geometry.py), [`camera_trajectory.py`](../../camera_trajectory.py), [`video_geometry.py`](../../video_geometry.py), [`app/camera_preview.py`](../../app/camera_preview.py), [`app/graph_builder.py`](../../app/graph_builder.py), [`steering/nodes.py`](../../steering/nodes.py), and [`docs/3d_sight.md`](../3d_sight.md).

---

## 1. Core Convergence & Frozen-vs-Fine-Tuned Divide

Both Surround and our [`camera_trajectory.py::MiniMaxH3AppendCameraTrajectory`](../../camera_trajectory.py) stack split camera control from appearance the same way: **explicit 3D renders** carry camera trajectory and coarse layout, while **clean input image(s)** in the transformer prefix carry appearance and fine detail.

Surround's controlled ablations directly validate that design choice:
- **Explicit 3D renders beat learned camera embeddings (Surround Table 3):** Conditioning on point-cloud renders gives `0.88°` `RotErr` and `0.35%` `ATE` (`Matrix-3D`: `0.95°` / `0.47%`), compared with `9.41°–15.18°` `RotErr` and `4.26%–7.39%` `ATE` for learned camera/Plücker embeddings (`PanoWorld`, `OmniRoam`).
- **View prefix is essential for appearance (Surround Table 6):** Dropping the clean input views and feeding only point-cloud renders costs `−2.29 dB` PSNR on Replica (`21.87 -> 19.58`) and `−4.10 dB` on Sekai2 (`20.92 -> 16.82`).
- **Matches our own [`docs/3d_sight.md`](../3d_sight.md) finding:** 3D geometry sent directly to H3 as pixels (camera splat `<Video 1>` or grayscale inverse-depth layout `<Picture N>`) reliably steers framing and layout, whereas depth handed to the VLM prompt expander as text or a helper image has not changed prompts meaningfully.

**The key architectural divide:** Surround fine-tunes `7.3B` parameters of Cosmos 3 Nano (`16B`) on `6,704` curated 360° videos plus `600` synthetic scenes (`1,800` clips) with a dedicated per-token render adapter (`coderef/surround/surround/point_cloud_conditioning/model.py::PointCloudAdapter`, `coderef/surround/surround/datasets/point_cloud_sample.py::render_coverage`). Our pipeline runs **frozen** `MiniMax-H3-Ref2VA` with `<Picture 1>` and the splat proxy `<Video 1>` (`reference_conditioning.py::RuntimeVideoReference`) released mid-sample at `video_end_percent=0.33` (`steering/nodes.py::MiniMaxH3ReleaseReferences`) so H3 follows the proxy trajectory early and paints clean detail and audio natively.

---

## 2. Renderer Comparison: Keep Oriented 2D Surfels for Frozen H3

Do **not** swap our EWA 2D-Gaussian surfel rasterizer for Surround's point renderer on frozen H3:

- **Surround's renderer (`coderef/surround/surround/tools/render_point_cloud.py::EquirectangularRenderer`):** Draws raw `7 px` unoriented OpenGL point sprites (`POINT_SIZE = 7.0`) onto six `960`-px cube faces and resamples to `3840×1920` equirectangular frames with black (`0`) voids (`coderef/surround/docs/custom_scenes.md` notes points turn into coarse blocks near walls). That works in Surround only because the model was fine-tuned on those exact renders with an explicit per-token `coverage` scalar (`render_coverage`, threshold `COVERED_PIXEL_THRESHOLD = 16`), allowing accurate tracking down to `10–20%` point density (Surround Table 8).
- **Our renderer (`camera_trajectory.py::build_oriented_2d_surfels`, `camera_trajectory.py::splat_2d_gaussian_frame`, `camera_trajectory.py::fill_disocclusion_voids`):** Computes local tangent vectors `(tu, tv)` pruned across `mixed_edge` discontinuities, projects distant sky pixels onto `sky_dome_z`, forward-splats soft-z anisotropic 2D Gaussians, and fills disocclusion holes with Telea inpaint + Gaussian feather (`blur_inpaint`). Because frozen Qwen3-VL and H3-VideoVAE have never been trained on black-void point sprites or a coverage mask, continuous natural-looking proxy frames remain strictly better for frozen H3.

---

## 3. Concrete Upgrades for Our 2D Splat Stack

### Upgrade 1 — Multi-View `MapAnything` Feeding Our Existing Surfel Rasterizer (Parked for `<=60°` Turns; FoV/Pose & `>90°` Value Remains)

> **Gate 2 update (`2026-12-15`):** Passing `<Picture 1..3>` already lets frozen H3 ignore `~53%` single-view `blur_inpaint` voids as long as Frame `0` still occupies `~47%` of the frame (`Arm B` ≈ `Arm C`). Multi-view surfel fusion only becomes necessary past `~80–90°` / room-to-room turns where Frame `0` exits `100%`; for normal turns, `MapAnything`'s main candidate value is FoV/pose calibration.

Single-view MoGe-2 (`scene_geometry.py::MoGeSession`) forces conservative presets (`±12°` yaw in `camera_trajectory.py::_PRESET_TARGETS`, clamped at `±30°` in `video_geometry.py::decompose_w2c_to_h3_pose`) because turning further away from `<Picture 1>` immediately exposes large disocclusion voids.

`coderef/map-anything/mapanything/models/mapanything/model.py::MapAnything` (`v1.1.4`, `dinov2_giant_24_layers` + `aat_ifr_16_layers_vitg_dim` in `coderef/map-anything/configs/model/mapanything.yaml`; checkpoints `facebook/map-anything` CC-BY-NC 4.0 and `facebook/map-anything-apache` Apache 2.0) plugs straight into our geometry contract:
- **Exact coordinate & output parity:** `MapAnything.infer()` returns OpenCV (`+X right, +Y down, +Z forward`) metric `pts3d`, `pts3d_cam`, `depth_z`, `intrinsics`, `camera_poses` (cam2world), `mask`, and `conf` — identical to `scene_geometry.py::SceneDepthLift` and `camera_trajectory.py::_look_at_w2c` (also see `coderef/surround/surround/tools/point_cloud_from_images.py::reconstruct`).
- **Resolution & footprint:** Uses `518`-long-edge aspect buckets (`518×294` for 16:9 in `coderef/map-anything/mapanything/utils/image.py::RESOLUTION_MAPPINGS`), matching our `512×288` CUDA preview grid (`app/camera_preview.py::render_camera_splat_preview`). Per `coderef/map-anything/assets/profiling_memory.png` and `coderef/map-anything/assets/profiling_speed.png`, `memory_efficient_inference=True` peaks around `~7–8 GB` VRAM across `2–8` views (`*-v1` checkpoints around `~4 GB`) at `~25 / 15 / 7 Hz` (`2 / 4 / 8` views).
- **Edge-pruned multi-view masks (with an important confidence trap):** Pass `apply_mask=True, mask_edges=True` matching `coderef/surround/surround/tools/point_cloud_from_images.py` rather than combining `use_multiview_confidence=True` with `apply_confidence_mask=True`. In `coderef/map-anything/mapanything/utils/multiview_confidence.py::compute_multiview_depth_confidence`, pixels visible in only one view lack cross-view frustum overlap and receive `0.0` confidence, so percentile thresholding in `coderef/map-anything/mapanything/utils/inference.py` wipes out single-view regions (dropping `view_4.png` valid coverage to `0.3543` in our test vs. `0.9178` with `apply_mask=True, mask_edges=True`). If cross-view depth disagreement pruning is ever added later, gate percentile checks strictly on pixels with `>= 2` observing frusta rather than single-view pixels.
- **Zero rasterizer rewrite:** Run `camera_trajectory.py::build_oriented_2d_surfels` per view, transform `(pos, tu, tv)` into View 0's frame via `inv(camera_poses[0]) @ camera_poses[v]`, concatenate into flat `[N, 3]` buffers, and call `camera_trajectory.py::splat_2d_gaussian_frame` unchanged while passing `<Picture 1..K>` as H3 `ref2va` appearance prefixes.
- **FoV cross-check & conditioning:** Resolves the single-view `auto_moge` FoV trust gap noted in [`docs/3d_sight.md`](../3d_sight.md) — `MapAnything.infer()` both predicts `intrinsics` as a second reader and accepts known `intrinsics` (e.g., pinning `cinema_50`). Surround Table 7 confirms more accurate reconstruction geometry (`MapAnything -> VGGT-Omega -> GT depth`) improves generation monotonically (`19.19 -> 19.74 -> 20.98` PSNR on ScanNet++).
- **Requirement:** Multi-view registration assumes overlapping views (`~15–40%` covisibility in Surround Appendix A).

### Upgrade 2 — One-Shot `Steal Camera Move` & `Sim(3)` Adherence in `Check 3D`

- **Joint pose solve (`video_geometry.py::extract_camera_trajectory_from_video`):** Instead of running MoGe-2 plus sequential pairwise LK/ORB `solvePnPRansac` and up to `4` adaptive re-anchors across `7` sampled frames, passing those `7` frames into one `MapAnything.infer()` call solves all `7` metric `camera_poses` jointly without drift accumulation on wide pans or low-texture walls, while providing `use_multiview_confidence` in the same pass.
- **Camera-adherence scoring (`video_geometry.py::score_video_3d_consistency`):** Today `Check 3D` scores internal self-consistency via trimmed RGB L1, which penalizes natural grain or lighting shifts (note Surround Table S3 evaluates multi-view consistency with `MEt3R` DINO feature cosine rather than pixel L1). Adding Surround §4.3's `Sim(3)` Umeyama alignment between requested `camera_trajectory.py` poses and recovered render poses gives objective `RotErr` and `ATE%` metrics for tuning `video_end_percent`, `void_fill`, and Base vs. Pika.

### Upgrade 3 — Optional Surround Pre-Pass for Wide Static-Set Moves (`60°–180°` Turns)

Surround (`surround-bidir-960` / `surround-ar-960` / `1440`, FAIR Noncommercial license; `bidir-1440` needs `~96 GB` VRAM for `81` frames per `coderef/surround/README.md`) is complementary to H3: it generates silent, `15 fps`, static-geometry 360° panoramas (`coderef/surround/surround/datasets/point_cloud_sample.py::ERP_VIDEO_PROMPT`), whereas H3 generates living actors, motion, and synchronized audio on a perspective canvas.

Two zero-training handoffs when single-view MoGe-2 breaks under large camera turns:
1. **Zero-void `<Video 1>` proxy:** Run Surround along `path.json`, crop perspective frames along the camera frustum, and feed them as `<Video 1>` into H3 `ref2va` + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)` so H3 populates the walk-through with live motion and soundscape.
2. **Consistent multi-angle still anchors:** Extract perspective crops at start/mid/end poses from a Surround rollout to supply geometrically consistent `fl2va` endpoints or `<Picture 1..N>` references from sparse photos.

### Upgrade 4 — Off-Path Starts on H3 `ref2va`

Surround Table 2 demonstrates that view-prefix conditioning holds even when the camera path never passes through an input image (`20.34 dB` off-path vs. `17.67 dB` for `Matrix-3D`). Today `camera_trajectory.py::parse_camera_keyframes:177-178` inserts Frame `0` as identity whenever omitted, and `app/graph_builder.py::_wire_camera_trajectory` pins Frame `0` via `MiniMaxH3GuideLatent` when `pin_first_frame=True`. Allowing non-identity Frame `0` poses with `pin_first_frame=False` unlocks off-path camera starts in H3 `ref2va`, particularly when backed by multi-view `MapAnything` surfels.

---

## 4. What Does Not Transfer & Fine-Tuning Blueprint

- **Do not attempt 360° equirectangular generation or black-void point sprites in frozen H3.** Surround's `360° > perspective` gain (Table 5 / Table S1–S2: `+0.82 dB` on Replica, `+1.26 dB` on Sekai2, widening at `135°` turns) requires fine-tuning on curated 360° clips plus circular VAE wrapping (`coderef/surround/surround/point_cloud_conditioning/erp_circular_vae.py::encode_circular`).
- **If we ever fine-tune an H3 camera adapter**, two Surround mechanisms transfer cleanly:
  1. **Token-aligned render conditioning with coverage:** Encode `[render_latent_patch | coverage_frac]` via a compact `256`-d adapter (`coderef/surround/surround/point_cloud_conditioning/model.py::POINT_CLOUD_ADAPTER_DIM`, `coderef/surround/surround/point_cloud_conditioning/features.py::render_patch_features`) into zero-initialized AdaLN `(γ, β)` — or Surround's 14B channel-concat alternative (`[noisy_latents, zero_mask, render_latents]`, Table S4) — adding zero extra self-attention tokens.
  2. **Fixed target temporal RoPE offset:** `coderef/surround/surround/point_cloud_conditioning/model.py::place_last_vision_items` places the target clip at a fixed `target_rope_start` offset from the first input view so varying counts of prefix `<Picture N>` refs never shift target RoPE coordinates.

---

## 5. Environment & Hygiene Guardrails Before Installing `MapAnything`

**Never `pip install -e coderef/map-anything` into ComfyUI's `.venv`.** `coderef/map-anything/pyproject.toml:12-28` pulls **`orjson`** (prohibited by `AGENTS.md` Rule 9), pins `opencv-python-headless==4.10.0.84`, and installs `rerun-sdk`, `trimesh`, `plyfile`, `pillow-heif`, and `tensorboard`.

Checking the package imports shows `MapAnything` inference is cleanly separable:
- `orjson` is an optional `try/except` in `coderef/map-anything/mapanything/utils/wai/io.py:40-44` (WAI dataset I/O only).
- `pillow_heif` is an optional `try/except` in `coderef/map-anything/mapanything/utils/image.py:27-33`.
- `rerun` and `trimesh` are used only in `coderef/map-anything/mapanything/utils/viz.py` and `coderef/map-anything/mapanything/utils/hf_utils/viz.py`.
- Verified minimal isolated runtime dependencies for `MapAnything.from_pretrained(...).infer(...)` beyond ComfyUI's existing packages (`torch`, `huggingface_hub`, `einops`, `safetensors`, `opencv`, `PIL`): **`uniception==0.1.7`**, `hydra-core`, `omegaconf`, `antlr4-python3-runtime==4.9.3` (note `4.13.2` fails Hydra's ATN version check), `jaxtyping`, and `timm`, installed cleanly via `pip install --no-deps --target` (`importlib.util.find_spec("orjson") is None`). Load via a small repo wrapper (mirroring `vendor/meta_moge2/hyden_moge2.py`) or direct `sys.path` import rather than installing `mapanything` as an editable package with all dependencies.

---

## 6. Promoted First Test (Applied-First Gate) — Completed (`2026-12-15`)

Isolated Part 1 verification ran against `coderef/surround/demo/nyc_living/images` (`view_4.png` -> `view_1.png` -> `view_5.png`) with `facebook/map-anything-apache` loaded outside ComfyUI's `.venv` (`--no-deps --target` side-install of `uniception==0.1.7` + Hydra/OmegaConf/`timm`; `importlib.util.find_spec('orjson') is None`):

1. **Gate 1 — Geometry & Multi-View Splat Proxy (`data/results/2026-12-15_mapanything_splat_ab/gate1_metrics.json`, `$H3_OUTPUT_DIR/Video/mapanything_splat_ab_20261215/gate1_proxies_sheet.png`):**
   - `MapAnything.infer()` solved all 3 views in `9.37 s` at `5.525 GB` peak VRAM (`518×294` grid), predicting stable wide-angle intrinsics (`106.44°`, `106.41°`, `106.69°` horizontal FoV vs. single-view `auto_moge`'s `145.81°` and `cinema_50`'s `50.0°`, depth scale `1.1814` to View 0) and relative poses (`44.9°` to `view_1.png`, `67.89°` to `view_5.png`).
   - Surfacing and fixing the `use_multiview_confidence=True` + `apply_confidence_mask=True` single-view deletion trap raised valid per-view pixel fractions from `0.3543` (`view_4.png`) to `[0.9178, 0.9194, 0.9344]` (`400,753` merged surfels across 3 views vs. `454,863` on single-view MoGe-2).
   - Along a `141`-frame `51.78°` left sweep (`yaw -45.86°`, `pitch -23.24°`, `trans 0.327 m`), single-view MoGe-2 void fraction climbed to `0.5286` at frame `140` (single-view MapAnything: `0.5812`), while 3-view MapAnything capped disocclusion voids at `0.0709` max (`0.0571` at frame `140`) and cleanly exposed the gray chair, ottoman, and striped sofa without double-furniture z-fighting.
2. **Gate 2 — Matched-Seed H3 `ref2va` 3-Arm A/B/C (`seed = 730451892`, `1344×768`, `141f`, `video_end_percent=0.33`, `data/results/2026-12-15_mapanything_splat_ab/arms.json`, `$H3_OUTPUT_DIR/Video/mapanything_splat_ab_20261215/gate2_h3_ab_sheet.png`):**
   - **Methodological confound (important for next-session reads):** The single-view `MoGe-2` proxy (`proxy_moge_1view_448x256.mp4`) did **not** run stock `cinema_50` (`50°`). It ran `fov_mode="custom", fov_x_deg=106.44` (matching `MapAnything` View `0`'s predicted FoV), scaled depth by `1.1814` to `MapAnything` View `0`, and splatted along `MapAnything`'s `K0_norm` and `w2c_list`. Consequently, **Arm B vs. Arm C isolated strictly left-side void fill** (`52.9%` `blur_inpaint` smear vs. `7.1%` 3-view surfels), not FoV or pose estimation.
   - **Arm A (`armA_moge1view_1pic`, `104.17 s` wall / `103.83 s` GPU):** `<Picture 1>` + single-view `MoGe-2` (`106.44°`-matched) proxy cannot infer unseen geometry past Frame `0`'s left edge and hallucinates closed white hallway doors and wall sconces across frames `105–140` (`A` vs. `B` overall MAE `48.61 / 255`, max frame MAE `62.14 / 255`).
   - **Arm B (`armB_moge1view_3pic`, `98.12 s` wall / `96.32 s` GPU):** Watching `armB_moge1view_3pic_00001-audio.mp4` directly shows a clean, sharp, coherent pan revealing the real doorway, gray lounge chair + ottoman, and striped sofa with zero blur smear, zero broken furniture, and no frame-140 snap (`<Picture 1..3>` supplied `~95%` of the missing visual structure even over the `52.9%` left void smear).
    - **Arm C (`armC_mapanything3view_3pic`, `98.11 s` wall / `96.62 s` GPU):** Watching `armC_mapanything3view_3pic_00001-audio.mp4` beside Arm B shows practically the exact same pan and room reconstruction once accounting for a `~5–7` frame (`~0.25 s`) pacing offset where `B` leads `C` slightly: raw same-frame `B` vs. `C` MAE is `24.72 / 255` (max `29.62`), while time-shifted best-match `C` vs. `B` (`dt = -3..-11f`) drops to `9.71–16.68 / 255` (`C f060` vs. `B f054` = `9.71`; `C f140` vs. `B f134` = `13.23`).
   - **Arm D — Unassisted Stock `cinema_50` Control (`armD_stock_cinema50_3pic`, `118.21 s` wall / `117.56 s` GPU, `data/results/2026-12-15_mapanything_splat_ab/armD.json`, `$H3_OUTPUT_DIR/Video/mapanything_splat_ab_20261215/gate2_armBCD_sheet.png`):** Stock `camera_trajectory.py::MiniMaxH3AppendCameraTrajectory` (`fov_mode="cinema_50"`, `fov=50d`, `pivot=5.79m`, `ratio=1.21x`, `surfels=458,718`, `max_void=32.3%`, `custom_keyframes` `0 -> -1: yaw=35.0, dolly=0.10, truck=-0.25`, **zero** `MapAnything` inputs) + `<Picture 1..3>` produced a clean, distortion-free left pan through `armD_stock_cinema50_3pic_00001-audio.mp4` that reveals the real doorway, gray lounge chair + ottoman, and striped sofa corner cleanly with zero invented doors. The difference vs. `Arm B/C` (`D` vs. `B` overall MAE `42.19 / 255` max `61.77`; `D` vs. `C` `44.17 / 255` max `60.72`; best shifted `D f070`/`f105` `45.58–53.88 / 255`) comes purely from camera optics/framing: `cinema_50`'s `50°` FoV keeps a tighter, level-horizon crop (`gray office chair` stays larger on the right while `striped sofa` just enters at `f140`), whereas `MapAnything` automatically inferred `view_4.png`'s true `106.44°` wide lens and `view_5`'s downward-pitched framing (`pitch -23.24°`).
3. **Next-Session Decision Guide:**
   - **Highest immediate zero-dep ROI (`0 GB` new weights):** Wire multi-`<Picture>` (`<Picture 1..K>`) support alongside existing single-view `MoGe-2` camera splats (`Arm D` proves stock `MiniMaxH3AppendCameraTrajectory` + `<Picture 1..3>` already works cleanly without `MapAnything`).
   - **Conditional `MapAnything` (`facebook/map-anything-apache`, `4.6 GB`) payoffs (parked until hit):**
     - **A. `Steal Camera Move` (`video_geometry.py::extract_camera_trajectory_from_video`) & exact multi-view FoV/pose matching:** One `MapAnything.infer()` call gives true lens FoV (`106.44°` vs. guessed `50°`) and drift-free joint poses across sparse views or sampled video frames.
     - **B. `>90°` / room-to-room multi-photo turns:** Where Frame `0` exits `100%` so single-view `MoGe-2` turns `100%` solid blur and loses all motion cues (`<=60°` pans still keep visible Frame `0` geometry as a motion guide).
     - **C. `Check 3D` (`video_geometry.py::score_video_3d_consistency`):** `Sim(3)` `RotErr` / `ATE%` adherence grading if running systematic tuning sweeps.
