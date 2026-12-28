# 4D Moving-Subject Camera Orbits (`ActionMeshV2` Mesh-Only)

Lift a single video of a moving full-body subject, dancer, prop, or creature into a drift-free 4D clay mesh once (`~58 s`, `7.4 GB` VRAM), re-render it from any virtual camera orbit on CPU (`~8–15 s` per angle, zero GPU), and feed it to frozen `MiniMax-H3-Ref2VA` as `<Video 1>` released at `video_end_percent = 0.33`.

**Code:** [`bench/actionmesh_4d.py`](../bench/actionmesh_4d.py) · [`bench/_lib/actionmesh_4d.py`](../bench/_lib/actionmesh_4d.py) · [`bench/_lib/actionmesh_4d_worker.py`](../bench/_lib/actionmesh_4d_worker.py) · [`bench/check_actionmesh_4d.py`](../bench/check_actionmesh_4d.py) · **Workflows:** [`workflows/h3_ref_video_4d_orbit_pika_api.json`](../workflows/h3_ref_video_4d_orbit_pika_api.json) (6-step Pika SVD995, used by H3 Studio) · [`workflows/h3_ref_video_4d_orbit_api.json`](../workflows/h3_ref_video_4d_orbit_api.json) (16-step Base) · **Prompt bank:** [`prompt_bank/ref2va_4d_orbit_dancer.txt`](../prompt_bank/ref2va_4d_orbit_dancer.txt)

---

## 1. Where This Fits (Tool Boundaries)

| Job | Use | Why |
| :--- | :--- | :--- |
| **Orbit around a *moving* full-body subject / prop / creature** | **`ActionMeshV2` (`bench/actionmesh_4d.py`)** | Only tool that produces full 360° moving geometry with camera parallax across arbitrary spins and turns. |
| **Orbit / dolly around a *static* photo scene** | [`camera_trajectory.py`](../camera_trajectory.py) (`MoGe-2` surfels) | Zero extra model/lift wait; preserves background depth directly from `<Picture 1>`. |
| **Close-up human acting, lip-sync, gaze, blinks, winks, dubbing** | `GNM Head` / Studio **Performance** (`app/performance_face.py`) | ActionMeshV2's 128-node budget produces featureless mannequin heads and cannot drive fine facial expressions. |

---

## 2. Architecture & Environment Contract (Zero DINOv3 / Zero `orjson`)

- **Mesh representation only (`representation="mesh"`):** `third_party/TripoSG` only. Never initialize `TripoSplat`, never pass `gaussians`, and never load DINOv3.
- **Single isolated Python env (`H3_ACTIONMESH_PYTHON`):** Holds `torch==2.11.0+cu130`, `torchvision==0.26.0+cu130`, `diso==0.1.4` (compiled against CUDA 13.0 `sm_89`), `actionmeshv2`, `mitsuba==3.10.0`, and `mediapy==1.2.7`. `orjson` is uninstalled (`find_spec("orjson") is None`); `actionmeshv2.pipeline` imports cleanly without it.
- **`h3.env` keys** ([`h3.env.example`](../h3.env.example)):
  - `H3_ACTIONMESH_PYTHON` — Python executable for the isolated ActionMeshV2 + Mitsuba environment.
  - `H3_ACTIONMESH_REPO` — Local checkout of `facebookresearch/ActionMeshV2` (with `third_party/TripoSG` initialized).
  - `H3_MODEL_STORE` — Must contain `facebook_ActionMeshV2`, `facebook_dinov2-large`, `VAST-AI_TripoSG` (`Dinov2Model` only), and `briaai_RMBG-1.4`.
- **GPU sharing:** The worker acquires `bench/_lib/gpu_gate.py` (`hold_job_lock("actionmesh_4d")`, `refuse_if_peers()`, `free_server()` when idle) and exits with `BUSY_EXIT_CODE = 75` if the card is taken — matching `app/performance_face.py::BUSY`.
- **Noise-free clay rendering:** Uses Mitsuba `aov nn:sh_normal` with analytical camera-relative half-Lambert + rim shading on CPU (`llvm_ad_rgb`), eliminating Monte Carlo speckle at `spp = 4`. All camera presets start at `az_start = 0.0` with a world-fixed radial stage plinth (`--floor`) below the feet so Frame 0 aligns cleanly with a straight-on `<Picture 2>` and camera parallax is unmistakable.

---

## 3. CLI Usage (Coded Process)

```bash
# List built-in camera presets and base_en 4.3 prompt cues
<comfy venv python> bench/actionmesh_4d.py presets

# 1. Video -> 4D lift + default orbit_right_60 clay guide (prep strips metadata, snaps to 39+51m)
<comfy venv python> bench/actionmesh_4d.py lift clip.mp4 \
  --out-dir "$H3_OUTPUT_DIR/Video/my_orbit" \
  --start-s 0.5 --frames 141 --preset orbit_right_60

# 2. Cluttered/handheld clip using an external mask video or RGBA PNG folder (e.g. SAM 3.1)
<comfy venv python> bench/actionmesh_4d.py lift clip.mp4 \
  --out-dir "$H3_OUTPUT_DIR/Video/my_orbit" \
  --mask-video sam31_mask.mp4 --preset crane_orbit

# 3. Animate an existing Y-up GLB/OBJ posed as frame 0 ({Video + 3D} -> 4D)
<comfy venv python> bench/actionmesh_4d.py lift frames_dir/ \
  --asset character.glb --out-dir "$H3_OUTPUT_DIR/Video/my_asset_orbit"

# 4. Re-render an existing anim_verts.npz from any new angle on CPU (~8-15 s, zero GPU)
<comfy venv python> bench/actionmesh_4d.py render \
  --verts "$H3_OUTPUT_DIR/Video/my_orbit/anim_verts.npz" \
  --out "$H3_OUTPUT_DIR/Video/my_orbit/orbit_left_60.mp4" \
  --preset orbit_left_60 --sheet "$H3_OUTPUT_DIR/Video/my_orbit/orbit_left_60_sheet.jpg"

# 5. Shared-camera Z-composite inside a MoGe-2 3D room surfel cloud (+ free zero-SAM 4D occlusion mask)
<comfy venv python> bench/actionmesh_4d.py composite "$H3_INPUT_DIR/portal_tear_sunny_study_room.png" \
  --verts "$H3_OUTPUT_DIR/Video/my_orbit/anim_verts.npz" \
  --out "$H3_OUTPUT_DIR/Video/my_orbit/room_zcomp_clay.mp4" \
  --mask-out "$H3_OUTPUT_DIR/Video/my_orbit/actor_vis_mask.mp4" \
  --sheet "$H3_OUTPUT_DIR/Video/my_orbit/room_zcomp_sheet.jpg" \
  --actor-x -0.04 --actor-y 1.08 --actor-z 4.18 --scale 0.78 \
  --yaw-end 14 --dolly-end 0.12 --rise-end 0.07
```

Outputs in `--out-dir`: `mask_sheet.jpg`, `animated.glb`, `nodes.npz`, `anim_verts.npz` (`vertices`, `vertices_raw`, `faces`, `fps`), `meta.json` (timings, peak VRAM, foreground coverage warning), and the requested clay `.mp4` + 8-frame contact sheet.

### Built-In Camera Presets (`bench/_lib/actionmesh_4d.py::CAMERA_PRESETS`)

| Preset | Azimuth | Elevation | Best For |
| :--- | :---: | :---: | :--- |
| `static` | `0° → 0°` | `10° → 10°` | Control arm / locked-off full-body motion transfer |
| `orbit_right_60` | `0° → +60°` | `10° → +18°` | Default smooth hero orbit aligned with straight-on `<Picture 2>` |
| `orbit_left_60` | `0° → -60°` | `10° → +18°` | Opposite-side smooth hero orbit |
| `orbit_right_90` | `0° → +90°` | `8° → +20°` | Wide dramatic sweep revealing side/back room architecture |
| `crane_orbit` | `0° → +45°` | `6° → +28°` | Rising crane arc finishing high three-quarter |
| `low_heroic` | `0° → +35°` | `-8° → +4°` | Low-angle sweeping rise |

---

## 4. Measured Proof (`2026-12-24`, Single Seed)

**4D lifting (RTX 4090, `low_vram=True`):**

| Run | Mode | Frames | Verts / Faces | Mask | Load | Anim | Total | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `kangaroo` | `{Video + 3D} → 4D` | `46 → 46` | `4,010 / 6,500` | `0.04 s` | `10.86 s` | `26.07 s` | `37.35 s` | `7.397 GB` |
| `fern_spin` | `Video → 4D` (`TripoSG` + lift) | `71 → 141` | `48,099 / 96,384` | `2.15 s` | `4.89 s` | `46.19 s` | `57.67 s` | `7.424 GB` |

**Matched-seed H3 `ref2va` pair (`seed=730451892`, `1024×768`, `141f`, 16-step sparse Base, `MiniMaxH3ReleaseReferences(video_end_percent=0.33)`, `<Picture 1>` dancer + `<Picture 2>` sunlit study room):**
- **`fern_front` (`251.01 s`):** Room walls, furniture, door, and sunbeams stay pixel-locked straight-on across all `5.875 s` while the dancer spins cleanly in place.
- **`fern_orbit90` (`240.60 s`):** Smooth continuous right-and-upward arcing orbit (~`45–55°` effective room sweep; walnut door exits right around `00:04.0–00:04.5`, chair/table/rug/credence shift in clean 3D parallax) with realistic pleated orange coat, wispy green fern fronds, and zero clay bleed or wall warping.

---

## 5. Rules & Honest Failure Modes

1. **Always preview the clay before queueing H3:** H3 faithfully copies bad 4D poses too. On `fern_spin` at `0.9–1.3 s` (`f024`), the clay folded its arms in and pulled the fern pot across its face — and `fern_orbit90` reproduced that exact pass-across-face beat.
2. **Start orbits at `az = 0°` with a straight-on `<Picture 2>`:** Starting `fern_orbit90` at `az = -30°` caused H3 to snap Frame 0 straight-on to match `<Picture 2>`, consuming the first `~30°` of the arc.
3. **Keep `--floor` on for orbits:** Spinning subjects on pure black risk camera-vs-body rotation ambiguity; the world-fixed radial stage disc anchors perspective cleanly.
4. **Release at `video_end_percent = 0.33`:** Lets early steps lock 3D silhouette/spin/orbit trajectory while free steps paint real faces, fabric pleats, wispy leaves, and sunlit room surfaces.
5. **Known limits:** Featureless clay mannequin head (use `GNM Head` / **Performance** for close-ups); thin billowing cloth shows dark self-intersection seams on clay (painted over by H3 at `0.33`); fast spins can look slightly bowed/bent at knees; `RMBG-1.4` assumes a simple flat backdrop (pass `--mask-video` from SAM 3.1 for cluttered/handheld footage); spin pacing can drift slightly faster after `0.33` release.

---

## 6. Composability & Compounding Recipes Across This Repo

Because 4D Orbit enters H3 strictly as `<Video 1>` + `MiniMaxH3ReleaseReferences(video_end_percent=0.33)`, it stacks cleanly at `1.0×` sampling cost with the existing toolkit:

- **Wide Orbiting Body (`ActionMeshV2`) + Close-Up Acting (`GNM Head` / Performance):** Share the same `39 + 51m` dual-clock grid (`141f`, `192f`, `345f`), `<Picture 1>` cast, and frozen WAV (`MiniMaxH3FreezeAudio`). Cut between orbiting full-body shots and tight expressive close-ups with matched lighting and sound.
- **Single Lift → Multi-Angle Beat Cuts (`MiniMaxH3SpatialQueryRouter`):** Lift once (`~58 s`), render `static`, `low_heroic`, and `orbit_right_60` on CPU (`~8–15 s` each), and cut between them on `17*m` beats.
- **Cluttered / Real-World Clips (`SAM 3.1` → `--mask-video`):** Feed existing SAM 3.1 mask videos or RGBA PNG folders straight into `bench/actionmesh_4d.py lift` to bypass `RMBG-1.4` (unlocks outdoor/crowd/dance clips where GNM Head breaks).
- **1.0× Style & Audio Layering:** Stack **Steering v3** (`MiniMaxH3SteerEncoder` for claymation, 16mm film, ink wash, anime), **Query Routing / Re-Dub** (`MiniMaxH3QueryRouter` to swap soundscapes without disturbing body motion), and **multi-window `Continue`** (`39 + 51m`).
- **H3-to-H3 Recycling & `{Video + 3D} → 4D`:** Lift a lucky full-body H3 take into `anim_verts.npz` to re-shoot it from new camera angles on CPU, or animate any Y-up `.glb` asset directly via `--asset` (`37.4 s` on `kangaroo`).
- **Shared-Camera 3D Room Surfels + 4D Mesh Z-Composite (`bench/actionmesh_4d.py composite`, verified `2026-12-28`):** Lifts `<Picture 2>` into a metric `MoGe-2` surfel cloud (`surfel_stage.py`, `cinema_50`) and renders `anim_verts.npz` in Mitsuba under the **exact OpenCV camera rig** (`opencv_to_mitsuba_c2w_matrix`, verified `< 0.09 px` reprojection error on `f000` and `f140`), compositing `actor_z < room_z` with matching half-Lambert clay shading and emitting a **free zero-SAM visible-actor 4D mask** (`--mask-out`). On matched-seed Pika SVD995 (`seed=730451892`, `1024×768`, `141f`, `video_end_percent=0.33`), `composite` held the study room layout and foreground walnut coffee-table occlusion locked across all `141` frames (whereas the standalone `fern_spin_floor_orbit90` plinth drifted the coffee table left on `f105–f138` to accommodate its wider `90°` sweep). **Trade-off:** use `composite` when exact room geometry, foreground furniture occlusion, or a free occlusion mask matters (`yaw` kept modest `~14–20°` so single-photo surfel voids stay low); use the standalone `--floor` plinth when you want a wide `60–90°` orbit where H3 invents the off-screen room.
