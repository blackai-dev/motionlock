# GEM-X / SOMA-X single-person path (experimental)

Code: `smpl_3d/gemx/`. Multi-person and the 3-click Colab notebook stay on ANNY v4 (GVHMR).
The Colab notebook also has MiniMax H3 presets (neutral matte gray, 736x1280 @ 24 fps, 17k+5 frames; default preset). They render the **ANNY v4** mesh, not GEM-X. See [`GRAYBOX_EVAL_PROCEDURE.md`](GRAYBOX_EVAL_PROCEDURE.md) for how H3 inputs were evaluated.
Licence status: **commercial use not cleared**, see [`GEMX_LICENSE_AUDIT.md`](GEMX_LICENSE_AUDIT.md).

## Pipeline (CLI only, no Colab notebook yet)
```bash
python smpl_3d/gemx/gemx_single_runner.py --video clip.mp4 --gemx-root GEM-X \
    --detector-onnx yolox_x_coco.onnx --out geom.npz
python smpl_3d/gemx/gemx_to_blender_npz.py --geom geom.npz --out blender.npz
blender --background --python smpl_3d/gemx/blender_studio_gemx_single.py   # env: SMPL_NPZ, OUT_DIR
```
- T4: about 2.5-5 min per 12-15 s clip (measured: 146-149 s for 360 f, 297-306 s for 465 f).
- Detector must be Megvii `yolox_x` COCO (Apache-2.0). `yolox_humanart.onnx` is banned (Human-Art is non-commercial).
- No SMPL / SMPL-X / MANO is loaded. The runner raises if any such module is imported.

## Defaults
- GEM-X internal clock locked at 30 Hz (Contact/IK needs a continuous 30 Hz sequence). 24 fps and the 17k+5 frame grid apply only at export.
- Export view: yaw +35 deg (allowed range [-45, +45]; `--allow-any-yaw` for orbit shots), focal 50 mm (35 mm for wide).
- FP16 for 2D keypoints and pose features (batch 16), Motion / Contact-IK / SOMA FK in FP32. A guard falls back to FP32 with a WARNING on NaN, OOM or interface mismatch.
- Background-camera mode can fail on moving-camera clips. The runner then falls back to a static camera and writes `qa_flags` + `path_used["camera"]="static_fallback"`; world translation is unreliable in that case.

## QA gate and measured results (T4, 3 clips)
Gate: body d2 mean <= 11.5 mm, p95 <= 35, p99 <= 55, max <= 110; right-ankle d2 mean <= 12, p95 <= 35, p99 <= 55, max <= 95; NaN = 0; spine lean abs mean <= 3.5 deg.

| Clip | Result | body d2 mean / p95 / p99 / max (mm) | lean |
|---|---|---|---|
| kara (465 f, ordinary motion) | PASS | 9.8 / 24.4 / 38.3 / 88.7 | 3.3 deg |
| chiquita (360 f, fast full-body spins) | FAIL | 13.4 / 39.2 / 60.2 / 130.3 | 14.98 deg (up to 73 deg in frames ~180-270) |
| ateez (360 f, moving camera, static fallback) | FAIL | 13.3 / 32.7 / 54.2 / 153.8 | 4.38 deg |

Merge rule agreed with the maintainer: at least 1 passing clip. Thresholds were not relaxed.
FP16 and FP32 agree (chiquita body mean 13.3 vs 13.4 mm, NaN 0).

## Downstream check with MiniMax H3 (controlled 4-way, 2026-12-23)
Same video engine for all four runs (MiniMax H3 FastH3 OmniRef 8-step), same seed (`202612197`), same 5 reference images, same prompt, same 736x1280 @ 24 fps / 209 f white-model input. Only the 3D source changed: ANNY v4, GEM-X Faced, GEM-X Egg-head, ComfyUI-JointedDoll. Total cost $1.28 on one RTX PRO 6000 Blackwell pod.
- GEM-X Faced > ANNY v4 >> JointedDoll on occlusion, 90 deg turns and hand placement (checked at t = 1.5 / 2.0 / 2.5 / 3.0 / 4.0 / 5.0 / 6.0 / 7.5 s). JointedDoll's single-frame occlusion errors (arms floating at t = 2.5 s, hands dropped at t = 6.0 s) carried into the H3 result.
- GEM-X Faced and Egg-head gave about 95% the same H3 output; Faced kept the KR/JP reference faces with no SOMA face leakage, so the egg-head step was dropped for the H3 pipeline.
- Scope: one two-person clip (each dancer run separately), one seed, visual comparison by the maintainers. It is not a statistical benchmark, and the Step 3 defaults (yaw +35 deg, 50 mm) have not been run through H3 yet.

## Not verified
- Colab H3 presets (ANNY v4, 30 fps to 24 fps + 17k+5 resample): unit-tested only. Their output has not been run through H3 by the maintainers, so it is not yet shown to match the 4-way test inputs.
- Full-length Blender render (only 4 frames were rendered as a smoke test, about 2.7 s per frame at 24 spp).
- Same clip through the Stage 1 and the Step 3 pipeline: mean vertex error 15.2 mm after yaw alignment; translation and scale not compared.
