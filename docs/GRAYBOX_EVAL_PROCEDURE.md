# Graybox / white-model evaluation procedure (video engines)

How the maintainers test whether a MotionLock 3D white-model video drives a video-generation engine well. Written from the maintainers' own run notes (2026-12-15 to 2026-12-23, several work machines). It documents what was done, not a standard.

> **Scope.** Mostly one two-person dance clip, mostly one seed, judged by eye by the maintainers. Not a statistical benchmark. Rows marked *uncontrolled* changed more than one variable between runs.

## 1. Platforms and engines tried

| Engine / platform | White model fed | Result (maintainer runs) | Controlled? |
|---|---|---|---|
| Google Flow (v3) | ANNY blue/red model | Passed first try only after switching to adult-trousers costumes. Short skirt + cat-ear costumes were rejected 3 times at ~80% render (post-render visual filter). Good quality, but monthly credits were tight. | No |
| Wan 2.1 14B VACE FP16 (A100 80 GB) | ANNY blue/red model | About 51 min, about $1.86 for 5 s at 720x1280 / 16 fps. Depth conditioning flattened a pleated skirt into shorts; 16 fps looked choppy. Dropped. | No |
| Viggle-Remake | none | Not run by us. Community reports: keeps the original background, single person only, face drift. | n/a |
| Seedance 2.5 480p, then RelayVSR x2 | ANNY blue/red model | About $2.11 for 9 s. Matched every 90-degree turn and hand gesture frame by frame, no timing lag. | Reference arm |
| MiniMax H3 (Ref2VA, later FastH3 OmniRef) | ANNY colour model, then neutral gray model | See section 2. Best self-hosted recipe: FastH3 OmniRef 8-step + VSA + stock Qwen3VL + gray model. | Partly (section 2) |
| AnyFlow 2.0 4-step (on Base Ref2VA FP8) | neutral gray model | About $0.19 / 4.3 min. Dance and faces fine, but the scene background was pulled from the character reference sheets and ignored the beach reference. Usable as a draft only. | Yes vs FastH3 (same encoder, prompt, seed, gray model; model and steps differ) |
| MiniMax H3 with GEM-X / ANNY v4 / JointedDoll sources | gray model per source | GEM-X Faced > ANNY v4 >> JointedDoll. See [`GEMX_SINGLE_PERSON.md`](GEMX_SINGLE_PERSON.md). | Yes (3D source is the only variable) |

Costs are pod time or API fees as recorded at run time; prices change.

## 2. MiniMax H3 ablation chain (same clip, `seed=202612197`)

Fixed: 736x1280 @ 24.00 fps, 209 frames (8.709 s), same 5 reference images (two characters, front and 75-degree side views, one empty beach scene).

| Run | Change | Cost | First turn | Notes |
|---|---|---|---|---|
| v1 | Ref2VA + Sulphur-3 LoRA + uncensored text encoder + colour model + timeline in prompt | $1.38 | 3.5 s (Seedance: 2.0 s) | Upright, stiff pose |
| v2 | v1 minus prompt timeline | $1.18 | 3.5 s | Same lag, so the prompt timeline was not the cause. Missed a turn at 6.0 s. |
| v3 | v2 minus Sulphur-3 | $0.92 | 3.5 s | Mid-clip turn recovered, wider stance, livelier |
| v4 | FastH3 OmniRef 8-step + VSA 10% + stock Qwen3VL encoder + gray model + structured prompt | $0.82 | 3.0 s | Clean beach background, thumbs-up gesture reproduced. **Several variables changed at once**, so the gain cannot be assigned to one of them. |
| v5a | v4 on RTX PRO 6000 Blackwell, NVFP4 text encoder | $0.34 / 7.5 min | 3.0 s | Same visual quality as v4 by eye, 52 GiB peak VRAM |

Observations (single clip, single seed):
- The late first turn persisted with no prompt timeline and no LoRA, so it looks like an engine trait: H3 treats the input video as a soft condition and early frames lean on the front-facing face references. Seedance does hard frame-by-frame motion transfer.
- Colour backgrounds on the character reference sheets leaked into the scene. Use plain white or gray backgrounds on reference images.
- A community report said the uncensored text-encoder variant shifts token space and hurts prompt/reference adherence. v4 used the stock encoder and followed the references better, but v4 is *uncontrolled* (see table), so treat the encoder claim as unproven.
- RelayVSR only sharpens. It does not fix wrong faces or limbs, so confirm motion at low resolution first.

## 3. General procedure

1. **Fix everything except the variable under test.** Same engine and settings, resolution, fps, frame count, seed, prompt and reference images. Change one thing per run.
2. **Prepare the input video.**
   - Resample to the engine's native fps before upload. For H3: 24.00 fps, 209 frames (17k+5 frame grid), 736x1280. Resampling 30 fps to 24 fps avoids slow motion and audio drift.
   - Cut so that t = 0 is the same source frame in every arm.
   - Render the 3D source as a neutral matte gray model. Do not compare brightness across arms without grading; GEM-X meshes render lighter than the ANNY graybox.
3. **Prepare reference images.** Plain white or gray backgrounds, front and side views (75 degrees helps 90-degree turns), one clean empty scene image for the background.
4. **Run all arms in one session** (same machine, same seed). Keep per-run wall time and cost.
5. **Review by eye, frame by frame**, at t = 1.5 / 2.0 / 2.5 / 3.0 / 4.0 / 5.0 / 6.0 / 7.5 s. Check: turn timing vs the source, hand placement and gestures, face identity vs references, body occlusion (arms in front or behind), background fidelity, mirror flips. Also build an input QA sheet (raw video vs each 3D source).
6. **Decide Go / No-Go** before looking at results where possible. For example, pivot if the new source is not visibly better than the baseline.
7. **Write down scope.** Clip count, seed count, who judged, what was not tested.

## 4. RunPod session checklist (self-hosted H3)

- Hardware used for the 4-way test: one `NVIDIA RTX PRO 6000 Blackwell Server Edition`, Secure Cloud, $2.69/hr, CUDA 13.0 or newer. Earlier runs used A100 80 GB at $2.09/hr (slower: 20.4 min vs 7.5 min per clip, so Blackwell was cheaper per clip).
- Ask the owner to approve the hourly rate before creating a pod.
- Wrap the whole job so the pod is always deleted, even on failure. Use `try ... finally` that calls the delete API, then confirm the pod list is empty. `stop` still bills disk; delete.
- Download all outputs before deleting.
- Install any extra ComfyUI custom nodes inside the pod (not on your machine) and pull model weights there.
- Run the H3 batches sequentially in one pod.
- Delete unused network volumes. Check `list-pods` and `list-network-volumes` are empty at the end.
- The 4-way test (4 clips plus JointedDoll setup) took 28 min 47 s and cost $1.28.
- Keep API keys, volume IDs, pod IDs and private storage paths out of the repo.

## 5. Licence notes for the compared sources

- ComfyUI-JointedDoll is AGPL-3.0. We used it as a black box (run it, compare the output). No code was copied into this repo.
- No SMPL / SMPL-X / MANO is loaded in the GEM-X path, and `yolox_humanart.onnx` is excluded (non-commercial data). See [`GEMX_LICENSE_AUDIT.md`](GEMX_LICENSE_AUDIT.md).
- Commercial use of the overall pipeline is not cleared.

## 6. Not verified

- Anything beyond one two-person clip and one seed.
- GEM-X Step 3 defaults (yaw +35 degrees, 50 mm) through H3.
- A fair re-run of Flow, Wan and Seedance with graybox inputs and identical references. Those rows come from earlier runs with colour models and different prompts.
