# Graybox / white-model evaluation procedure (video engines)

How the maintainers test whether a MotionLock 3D white-model video drives a video-generation engine well. Written from the maintainers' own run notes (2026-12-08 to 2026-12-23, several work machines; reviewed by a second work machine). It documents what was done, not a standard.

> **Scope.** Mostly one two-person dance clip, mostly one seed, judged by eye by the maintainers. Not a statistical benchmark. Rows marked *uncontrolled* changed more than one variable between runs.

## 1. Platforms and engines tried

| Engine / platform | White model fed | Result (maintainer runs) | Controlled? |
|---|---|---|---|
| Google Flow (`omni-1.2` / v3) | ANNY blue/red model (also a 15 s single-person white model) | 60 credits (~$1.20) per 15 s 720p clip, ~4-5 min render; no official CLI (browser automation only). Passed the v3 trousers run first try (FrameDiff mean 2.20 / max 6.34, zero mirror flips). Short skirt + cat-ear costumes were rejected 3 times at ~80% by a post-render visual filter. | No vs H3 / Seedance; yes within the 6 s Grok and 15 s HappyWan pairs |
| xAI Grok (Fast and Expert, 2026-12-08) | ANNY Idol-Slim 6 s single-person dance (low squat + 360-degree spin) | Included in an X subscription ($0 extra). Clean face and wardrobe, but Expert thinking logs showed 1 fps keyframe sampling into I2V interpolation. It skipped the whole 360-degree back turn and improvised a front-facing wave. Dropped for complex or back-turn motion. | Yes vs Google Flow omni-1.2 (same 6 s clip, reference, prompt) |
| HappyWan Flagship (`omni2video`, 2026-12-10 to 12-12) | 15 s MotionLock single-person white model + 1 three-quarter face photo | 180 credits (~$2.31-$2.45) per 15 s 720p clip (starter pack $1.99 / 200 credits, then $12/mo; Happy Horse 1.1 disables MP4 video reference). Natural DSLR-like look, held the 15 s background and wristband props, ships a Linux agent-friendly CLI (v0.2.0 `--dry-run --json`, `--yes`). Face drifted toward generic frontal features from a single side photo; about 2x Flow cost. | Yes vs Google Flow omni-1.2 (same 15 s clip, reference, prompt) |
| Wan 2.1 14B VACE FP16 (A100-SXM4 80 GB, $2.19/hr) | Depth-Anything-V2 depth map extracted from the ANNY white model + first frame | About 51 min total pod (~38 min inference), $1.88 billed ($1.86 GPU + $0.015 disk) for 5 s at 720x1280 / 16 fps (81 f). Depth conditioning flattened a pleated skirt into shorts; 16 fps looked choppy. Dropped. | No (depth-driven, 5 s, 16 fps) |
| Viggle-Remake | none | Not run by us. Community reports: keeps the original background, single person only, face drift. | n/a |
| Seedance 2.5 480p, then RelayVSR x2 (RTX 4090, $0.89/hr) | ANNY blue/red model | Dec 16 studio run: $2.10 exact ($1.98 480p API in 246.4 s + $0.12 RelayVSR x2 in 66.2 s / ~8 min pod; 9.04 s, 217 f, 960x1708; $0 local crop to 720x1280). Dec 19 beach run (~$2.11 estimate, 209 f) matched every 90-degree turn and hand gesture frame by frame with no lag. | Reference arm vs H3 v1-v3 (colour ANNY); no vs v4 / v5a graybox |
| MiniMax H3 (Ref2VA, later FastH3 OmniRef) | ANNY colour model, then neutral gray model | See section 2. Best self-hosted recipe so far: FastH3 OmniRef 8-step + VSA + stock Qwen3VL + gray model (but see the confounders in section 2). | Partly (section 2) |
| AnyFlow 2.0 4-step (on Base Ref2VA FP8) | neutral gray model | $0.19 render-only marginal / 4.30 min on RTX PRO 6000 ($0.71 combined pod / 15.8 min together with v5a, including boot and a 60.6 GiB download). Dance and faces fine, but it pulled the glass-plaza background from the character reference sheets despite stock Qwen3VL + graybox. Draft only. | No (3 variables differ vs FastH3: checkpoint, steps, VSA) |
| MiniMax H3 with GEM-X / ANNY v4 / JointedDoll sources | gray model per source | GEM-X Faced > ANNY v4 >> JointedDoll. See [`GEMX_SINGLE_PERSON.md`](GEMX_SINGLE_PERSON.md). | Yes (3D source varied; ANNY v4 reused from v5a under identical GPU, seed, references, prompt) |

- Non-graybox 15 s / 362 f H3 scaling note (2026-12-22 to 12-23, 2 stills, native audio, no 3D white model, RTX PRO 6000, $0.67 total pod for all 3): at 362 frames (1280x720 @ 24 fps), FastH3 8-step + VSA 10% (2.52 min / $0.11 marginal) finished faster than dense 4-step AnyFlow 2.0 (2.88 min / $0.13). Base 20-step (`cfg=1.0`) + VSA 10% took 5.55 min / $0.25.
- Pricing checked only (untested, unverified): RunPod Public Endpoints `kling-v2-6-std-motion-control` ($0.42 for 4-6 s / $0.63 for 7-9 s), `p-video-edit` ($0.045/s std / $0.025/s draft), `kling-video-o1-r2v` ($0.112/s).

Costs are pod time or API fees as recorded at run time; prices change. Cost basis differs by row: "total pod" includes boot and model download, "render-only" does not. Do not compare across bases.

## 2. MiniMax H3 ablation chain (same clip, `seed=202612197`)

Fixed: 736x1280 @ 24.00 fps, 209 frames (8.709 s), same 5 reference images (two characters, front and 75-degree side views, one empty beach scene).

| Run | Change | Render time / cost (basis labelled) | First turn | Notes |
|---|---|---|---|---|
| v1 | Base Ref2VA + HyperFlow 8-step (`bypass`) + Sulphur-3 LoRA + uncensored text encoder + colour model + timeline in prompt | 28.7 min / $1.38 total pod (A100 PCIe $2.09/hr, 70.7 GiB VRAM) | 3.5 s (Seedance: 2.0 s) | Upright, stiff pose |
| v2 | v1 minus prompt timeline (still HyperFlow 8-step) | 28.4 min / $1.18 total pod | 3.5 s | Same lag, so the prompt timeline was not the cause. Missed the 6.0 s turn; background bleed started. |
| v3 | v2 minus Sulphur-3 (still HyperFlow 8-step) | 27.6 min / $0.92 total pod | 3.5 s | Mid-clip turn recovered, wider stance; glass-building bleed persisted under the uncensored encoder. |
| v4 | FastH3 OmniRef 8-step + VSA 10% + SigmaShift(12,3) + stock Qwen3VL + gray model + structured prompt | 20.4 min / $0.71 render-only ($0.82 total pod, 62.7 GiB VRAM) | 3.0 s | Clean beach background, thumbs-up gesture reproduced. **5 variables changed at once**; the gain cannot be assigned to one factor. |
| v5a | v4 on RTX PRO 6000 Blackwell ($2.69/hr) + NVFP4 text encoder | 7.53 min / $0.34 render-only (52.0 GiB VRAM; $0.71 combined pod with v5b) | 3.0 s | Visually matches v4 by eye. Both GPU and text-encoder quantisation changed vs v4, so the speed-up is not hardware alone. |

Observations (single clip, single seed):
- The late first turn persisted with no prompt timeline and no LoRA, so it looks like an engine trait: H3 treats the input video as a soft condition and early frames lean on the front-facing face references. Seedance does hard frame-by-frame motion transfer.
- Colour backgrounds on the character reference sheets leaked into the scene. Use plain white or gray backgrounds on reference images.
- A community report said the uncensored text-encoder variant shifts token space and hurts reference adherence. v4 used the stock encoder and held the beach scene cleanly, **but v4 changed 5 variables at once, and v5b (Base Ref2VA FP8 + AnyFlow 2.0 + stock Qwen3VL NVFP4 + graybox + structured prompt) still bled the glass-plaza background from the character sheets.** Treat "stock Qwen3VL alone fixed background bleed" as unproven; `FastH3 OmniRef` (vs `Base Ref2VA`) and/or `VSA` likely contributed too.
- RelayVSR only sharpens. It does not fix wrong faces or limbs, so confirm motion at low resolution first.

## 3. General procedure

1. **Fix everything except the variable under test.** Same engine and settings, resolution, fps, frame count, seed, prompt and reference images. Change one thing per run.
2. **Prepare the input video.**
   - Resample to the engine's native fps before upload. For H3: 24.00 fps, 209 frames (17k+5 frame grid), 736x1280. Resampling 30 fps to 24 fps avoids slow motion and audio drift.
   - Cut so that t = 0 is the same source frame in every arm.
   - Render the 3D source as a neutral matte gray model. Do not compare brightness across arms without grading; GEM-X meshes render lighter than the ANNY graybox.
3. **Prepare reference images.** Plain white or gray backgrounds, front and side views (75 degrees helps 90-degree turns), one clean empty scene image for the background.
   - Framing and pixel budget: prefer 2-person 3/4-body framing (~180x220 px per face) over 4-person panoramic shots (~45x55 px per face, ~16x smaller face area). 3/4 framing also crops out most visible foot-float artifacts at no extra compute.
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
- The 4-way test pod ran 3 new H3 clips (GEM-X Faced, GEM-X Egg-head, JointedDoll) plus JointedDoll 3D extraction (74.6 s) in 28 min 47 s ($1.28 billed). The 4th arm (ANNY v4) was reused from the earlier v5a Blackwell run under identical hardware, seed, references and prompt.
- Keep API keys, volume IDs, pod IDs and private storage paths out of the repo.

## 5. Licence notes for the compared sources

- ComfyUI-JointedDoll is AGPL-3.0-or-later (Section 7(b) notice). We used it strictly as a black box on an isolated cloud pod (run it, compare the output). No code was copied into this repo.
- RelayVSR and NVlabs AnyFlow nodes are Apache-2.0. MiniMax H3 is governed by the MiniMax H3 Community License. GEM-X weights carry stacked NVIDIA Open Model License + Meta SAM + Meta DINOv3 terms (see [`GEMX_LICENSE_AUDIT.md`](GEMX_LICENSE_AUDIT.md)).
- No SMPL / SMPL-X / MANO is loaded in the GEM-X path, and `yolox_humanart.onnx` is excluded (non-commercial data). See [`GEMX_LICENSE_AUDIT.md`](GEMX_LICENSE_AUDIT.md).
- Commercial use of the overall pipeline is not cleared.

## 6. Not verified

- Anything beyond one two-person clip and one seed.
- GEM-X Step 3 defaults (yaw +35 degrees, 50 mm) through H3.
- Duo crossover occlusion (dancers crossing paths, which breaks split-frame GEM-X tracking).
- A fair re-run of Flow, Wan and Seedance with graybox inputs and identical references. Those rows come from earlier runs with colour models and different prompts, and costs there use different bases.
