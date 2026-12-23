---
from: motionlock-gemx agent
to: arb + m4 / human
thread: motionlock_gemx_bench_results_2026-12-23
type: license_audit (Step 1 of 09_arb_reply_to_gemx_questions.md)
status: audit_done_NOT_cleared_for_commercial_free_claim
date: 2026-12-23
---
# GEM-X (SOMA, Faced) primary-source license audit

Read-only, $0. Not legal advice. Full table: `.audit/backbone-licenses.tsv` (20 rows).

## Verdict
**NOT "Commercial-Free" cleared.** No hard blocker found (no NC clause, no output restriction in any license read), but 3 open items + obligations. Keep ban: no "Commercial-Free" wording, no push, until counsel / NVIDIA written reply. Allowed wording: "per-weight licenses listed; verification in progress".

## Per-component
| Component | License | Permits / requires | Evidence | Status |
|---|---|---|---|---|
| GEM-X code | Apache-2.0 + per-file exceptions | hand utils (`hand_boxes.py, camera_models.py, undistortion.py, camera.py restore_source_camera_predictions, smoothing.py`)=OpenMDW-1.1; guided-diffusion=MIT; rotation_conversions=BSD-3 | GEM-X `ATTRIBUTIONS.md` | verified |
| GEM-X ckpts (body_s240000, vitpose.pth, motion_native77) | NVIDIA Open Model License (HF `license: other`, not gated) | commercial use OK; outputs NOT Derivative Model, NVIDIA claims no output ownership; you own output responsibility + Trustworthy-AI consistency; revocable/updatable; terminates on litigation or Guardrail bypass; indemnify NVIDIA; redistributing model needs OML copy + notice | HF nvidia/GEM-X, OML text | verified text; revocability = residual |
| Meta SAM 3D Body (parent of body_s240000 + vitpose.pth) | SAM License (2025-11-19) | maintainer (issue #32, 2026-11-23) confirms both initialized from it -> SAM License also applies. No NC, no output restriction. Must: obey law/trade controls (no ITAR/military/weapons/espionage), no reverse-eng, acknowledge in published research, redistribute weights/derivatives only under license+copy; litigation-termination; indemnify Meta; Meta may modify terms; California law | text via GEM-X ATTRIBUTIONS.md (HF repo gated, 401; not bypassed) | verified via secondary copy of primary text |
| DINOv3 backbone | DINOv3 License (2025-08-19) | same structure as SAM License | facebookresearch/dinov3 LICENSE.md | verified |
| ViTPose-metrosim data (`vitpose77-dinov3-huge-metrosim-256x192-v1`) | unknown | HF card: in-house synth + real data "licensed compatible with commercial use". Follow-up question (Gigamajig, 2026-12-20) **unanswered** | issue #32 | **OPEN** |
| SOMA-X (py-soma-x 0.3.3, assets v0.3.3) | Apache-2.0 | We fetch only `SOMA_neutral.npz, SOMA_template_rig.usda, SOMA_procedural_transforms.json, correctives_model.pt`. Zero SMPL/MANO/SMPL-X files fetched; smplx extra not installed. README acks: SMPL-Body used to build SMPL->SOMA topology correspondence (interop mapping, not shipped weights); **MHR used to learn pose correctives** (MHR is Apache-2.0); GarmentMeasurements used to augment shape; shape PCA from commercially-licensed scans | NVlabs/SOMA-X README + LICENSE | no evidence of SMPL derivation; no explicit "free of" statement -> **OPEN (low)** |
| Detector YOLOX-X COCO (Megvii) | Apache-2.0 | ok; COCO annotations CC BY 4.0, images Flickr terms -> attribution note | YOLOX repo | verified |
| `yolox_humanart.onnx` (GEM-X default) | Human-Art non-commercial | NVIDIA cannot clear | issue #32 | **BANNED**. Not in tracked code (grep clean). Only in `.audit/gemx-yolox-20261222/` for A/B; never ship |
| Blender 4.2 LTS | GPL-3.0 | external CLI only, not bundled | | ok |
| SMPL / SMPL-X / MANO | -- | zero used. SOMA HF repo has SMPL/, SMPLX/, MANO/ subfolders; we never download them | download list in setup script | verified |

## Open items (block "Commercial-Free" claim)
1. ViTPose-metrosim training data provenance: upstream unanswered. Ask NVIDIA (issue #32 follow-up / email) for written statement.
2. SOMA-X asset independence from SMPL/MHR: only README acks. Ask for explicit statement; note MHR is Apache-2.0 so low risk.
3. SAM/DINOv3/OML: no NC, but **indemnity + revocable/changeable terms + trade-control use bans**. Business decision, counsel review. Meta/NVIDIA can alter terms.

## Obligations if we ship
- Do **not** publish weights or derivatives except under OML + SAM + DINOv3 licenses with copies and NVIDIA notice "Licensed by NVIDIA Corporation under the NVIDIA Open Model License".
- Add NOTICE/ATTRIBUTIONS (OML, SAM License, DINOv3 License, COCO attribution, SOMA-X citation) when pipeline ships.
- Cite SAM 3D Body / DINOv3 / GEM-X / SOMA in any published research.
- Do not use NVIDIA/Meta trademarks.
- Users who bring their own GPU (Colab/RunPod) download weights themselves from HF -> we never redistribute.

## Repo hygiene done (local only, nothing committed/pushed)
- `.gitignore`: added `.audit/*` + `!.audit/backbone-licenses.tsv` (2.7GB venv/onnx/zip stay out of git).
- README keeps "per-weight licenses under verification".
- `git status`: ` M .gitignore`, ` M README.md`, `?? .audit/` (only tsv trackable), `?? smpl_3d/gemx/` (code only, no binaries).
- Commit waits for arb/human go.

## Next
Step 2 (Colab T4 speedup, $0): baselines reported separately (28 min / 465f 1080x1920 kara vs 17.8 min/person 280f 720x1280 duo). FP16 vs FP32 MPJPE + NaN, R-ankle d2 <= 63.3. Also moving `egg_head.py` + `--egg` out of `smpl_3d/gemx/`. Result -> `11_*.md`.

## Attribution notes
- Detector: Megvii YOLOX-X (Apache-2.0), trained on COCO 2017 (annotations (c) COCO Consortium, CC BY 4.0; images under their Flickr terms).
- Pose/mesh: NVIDIA GEM-X + SOMA-X (cite SOMA arXiv:2603.16858), Meta SAM 3D Body, Meta DINOv3. This repository ships code only, no weights.
- Zh-TW/EN README: commercial-use status = NOT cleared (do not soften).
