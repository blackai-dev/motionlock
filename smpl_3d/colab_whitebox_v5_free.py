#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
MotionLock v0.7 (v5-free) — 100% Permissive (MIT + Apache-2.0) Zero-SMPL / Zero-GVHMR
Monocular Whole-Body + 42-Keypoint Two-Hand 3D Whitebox Pipeline.

100% Commercial-Friendly & Zero-Registration Stack (Code AND Weights):
  - 3D Parametric Body & 104-Bone Rig : NAVER ANNY v0.6+ (`rig="anny", topology="anny"`, Apache-2.0)
                                        (NEVER calls `topology="smplx"`, NEVER loads SMPL-X or MANO files)
  - 2D 133-Keypoint WholeBody Anchor  : Tau-J/rtmlib + OpenMMLab RTMPose-WholeBody & YOLOX (Apache-2.0)
  - 3D Metric Limb Prior (33 Joints)  : Google MediaPipe Pose Landmarker Heavy `.task` (Apache-2.0)
  - Metric Camera PnP & Gravity Pitch : Closed-form weighted perspective PnP + auto-FOV + Theil-Sen floor leveling (MIT)
  - Studio Renderer                   : External headless Blender 4.2 CLI (`blender_studio_anny.py`, MIT script)
"""

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
if os.path.isdir("/content") and "/content" not in sys.path:
    sys.path.insert(0, "/content")
from colab_convert_anny import (  # noqa: E402
    PHENOTYPE_KEYS,
    PRESETS,
    resolve_phenotypes,
    triangulate_faces,
)
from colab_whitebox_v4_anny import (  # noqa: E402
    calibrate_and_clean_keypoints_2d,
    detect_camera_cuts,
    extrinsics_to_blender_camera,
    medfilt_1d_np,
    resolve_render_resolution,
    run_cmd,
    savgol_1d_np,
    sigmoid_np,
    smooth_camera_extrinsics,
    validate_apache2_anny_export_payload,
)

MEDIAPIPE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)

# ---------------------------------------------------------------------------
# Verified Native ANNY (rig="anny", topology="anny", 104-bone) Index Tables
# ---------------------------------------------------------------------------
# Primary 3-DOF ball/hinge joints optimized in continuous 6D rotation (21 bones):
ANNY_3DOF_BONES = [
    0,           # root (pelvis)
    2, 4, 6,     # upperleg01.L (hip), lowerleg01.L (knee), foot.L (ankle)
    22, 24, 26,  # upperleg01.R (hip), lowerleg01.R (knee), foot.R (ankle)
    41, 43, 45,  # spine05 (lumbar), spine03 (mid-thoracic), spine01 (upper chest)
    46, 48, 50, 52,  # clavicle.L, upperarm01.L (shoulder), lowerarm01.L (elbow), wrist.L
    72, 74, 76, 78,  # clavicle.R, upperarm01.R (shoulder), lowerarm01.R (elbow), wrist.R
    98, 101,     # neck01, head
]

# Dedicated 1-DOF axial roll segments (`rotvec = [0, roll_y, 0]` along bone local +Y axis -> zero mid-limb bending!):
# Note: lowerleg02.L/R (5, 25) stay strictly identity so shins remain rigid straight bones.
ANNY_ROLL_BONES = [
    3,   # upperleg02.L (thigh roll)
    23,  # upperleg02.R (thigh roll)
    49,  # upperarm02.L (humerus roll)
    75,  # upperarm02.R (humerus roll)
    51,  # lowerarm02.L (forearm pronation-supination twist!)
    77,  # lowerarm02.R (forearm pronation-supination twist!)
]

# Ball-of-foot toe flexion bones coupled per foot around local +X (`toe1..5-1`):
ANNY_TOE_BASE_L = [7, 9, 12, 15, 18]
ANNY_TOE_BASE_R = [27, 29, 32, 35, 38]

# Native ANNY Hand Bones -> COCO-WholeBody 133-kpt Mapping (finger1..5 = Thumb..Pinky):
ANNY_HAND_J_BONES = [
    52,          # 91 L_wrist
    53, 54, 55,  # 92,93,94 L_thumb (finger1-1..3.L)
    57, 58, 59,  # 96,97,98 L_index (finger2-1..3.L)
    61, 62, 63,  # 100,101,102 L_middle (finger3-1..3.L)
    65, 66, 67,  # 104,105,106 L_ring (finger4-1..3.L)
    69, 70, 71,  # 108,109,110 L_pinky (finger5-1..3.L)
    78,          # 112 R_wrist
    79, 80, 81,  # 113,114,115 R_thumb (finger1-1..3.R)
    83, 84, 85,  # 117,118,119 R_index (finger2-1..3.R)
    87, 88, 89,  # 121,122,123 R_middle (finger3-1..3.R)
    91, 92, 93,  # 125,126,127 R_ring (finger4-1..3.R)
    95, 96, 97,  # 129,130,131 R_pinky (finger5-1..3.R)
]
ANNY_HAND_J_COCO = [
    91, 92, 93, 94, 96, 97, 98, 100, 101, 102, 104, 105, 106, 108, 109, 110,
    112, 113, 114, 115, 117, 118, 119, 121, 122, 123, 125, 126, 127, 129, 130, 131,
]
ANNY_TIP_BONES = [55, 59, 63, 67, 71, 81, 85, 89, 93, 97]
ANNY_TIP_COCO = [95, 99, 103, 107, 111, 116, 120, 124, 128, 132]

# Finger anatomical groups for curl/splay parameterization:
ANNY_4FINGER_MCP_L = [57, 61, 65, 69]
ANNY_4FINGER_PIP_L = [58, 62, 66, 70]
ANNY_4FINGER_DIP_L = [59, 63, 67, 71]
ANNY_4FINGER_MCP_R = [83, 87, 91, 95]
ANNY_4FINGER_PIP_R = [84, 88, 92, 96]
ANNY_4FINGER_DIP_R = [85, 89, 93, 97]

# Body 2D Reprojection pairs: (ANNY bone index, COCO-133 index, weight)
ANNY_BODY_2D_MAP = [
    (48, 5, 1.2),   # L_shoulder
    (74, 6, 1.2),   # R_shoulder
    (50, 7, 1.6),   # L_elbow
    (76, 8, 1.6),   # R_elbow
    (52, 9, 2.2),   # L_wrist
    (78, 10, 2.2),  # R_wrist
    (2, 11, 1.0),   # L_hip
    (22, 12, 1.0),  # R_hip
    (4, 13, 1.3),   # L_knee
    (24, 14, 1.3),  # R_knee
]


# ---------------------------------------------------------------------------
# Pure-NumPy Metric PnP, Focal-Length Search & Camera-Pitch Floor Leveling
# ---------------------------------------------------------------------------
def clean_and_scale_mediapipe_3d(
    mp_world_33: np.ndarray,
    mp_valid: np.ndarray,
    target_torso_thigh_m: float = 0.88,
) -> np.ndarray:
    """Interpolate missing MediaPipe frames, smooth 3D trajectories, and scale to exact ANNY metric bone length."""
    T_len = mp_world_33.shape[0]
    out = mp_world_33.astype(np.float64, copy=True)
    idx_valid = np.where(mp_valid)[0]
    if 0 < len(idx_valid) < T_len:
        t_all = np.arange(T_len)
        for j in range(33):
            for c in range(3):
                out[:, j, c] = np.interp(t_all, idx_valid, out[idx_valid, j, c])

    if T_len >= 7:
        for j in range(33):
            for c in range(3):
                m = medfilt_1d_np(out[:, j, c], kernel_size=5)
                out[:, j, c] = savgol_1d_np(m, window_length=min(9, T_len if T_len % 2 == 1 else T_len - 1), polyorder=2)

    # Re-center hip midpoint strictly to (0, 0, 0)
    hip_mid = 0.5 * (out[:, 23, :] + out[:, 24, :])
    out -= hip_mid[:, None, :]

    sh_mid = 0.5 * (out[:, 11, :] + out[:, 12, :])
    torso_len = np.linalg.norm(sh_mid, axis=-1)
    thigh_len = 0.5 * (
        np.linalg.norm(out[:, 25, :] - out[:, 23, :], axis=-1) + np.linalg.norm(out[:, 26, :] - out[:, 24, :], axis=-1)
    )
    mp_scale_ref = max(0.35, float(np.median(torso_len + thigh_len)))
    scale = float(target_torso_thigh_m) / mp_scale_ref
    return (out * scale).astype(np.float32)


def solve_metric_pnp_and_world_init(
    mp_metric_cam: np.ndarray,
    kpts_2d_clean: np.ndarray,
    kpts_w: np.ndarray,
    w_vid: int,
    h_vid: int,
    allow_airborne: bool = True,
    camera_cut_env: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Pure-NumPy closed-form metric camera solver (Zero GVHMR):
      1. Auto-selects optimal pinhole focal length `f_px` across [0.85..1.65]*max(W,H) via weighted linear PnP.
      2. Estimates camera pitch `theta_pitch` relative to the horizontal ground plane via robust Theil-Sen slope
         on visible grounded foot points (preventing depth-induced foot floating or spine hunching).
      3. Transforms 3D landmarks into Gravity-Aligned Blender Z-up World Space W (`Z_W = 0` floor) with exact
         per-frame camera extrinsics `(R_cw, t_cw)` (including optional `ALLOW_AIRBORNE=0` pre-grounding sync).
    Returns:
      mp_world_W : (T, 33, 3) 3D joint targets in Gravity World W (floor at Z_W = 0)
      root_W     : (T, 3) hip-center trajectory in Gravity World W
      R_cw_sm    : (T, 3, 3) smoothed zero-roll world->OpenCV-camera rotation
      t_cw_sm    : (T, 3) smoothed world->OpenCV-camera translation
      K_mat      : (3, 3) calibrated pinhole intrinsics
      f_best     : float focal length in pixels
      pitch_deg  : float estimated camera downward pitch in degrees
    """
    T_len = mp_metric_cam.shape[0]
    cx, cy = 0.5 * float(w_vid), 0.5 * float(h_vid)
    max_dim = float(max(w_vid, h_vid))

    # 13 paired (MP_idx, COCO_idx) landmarks for linear PnP
    pnp_pairs = [
        (0, 0),    # nose
        (11, 5), (12, 6),    # shoulders
        (13, 7), (14, 8),    # elbows
        (15, 9), (16, 10),   # wrists
        (23, 11), (24, 12),  # hips
        (25, 13), (26, 14),  # knees
        (27, 15), (28, 16),  # ankles (automatically w=0 when off-screen!)
    ]
    mp_idx = [p[0] for p in pnp_pairs]
    co_idx = [p[1] for p in pnp_pairs]

    X_rel = mp_metric_cam[:, mp_idx, :].astype(np.float64)  # (T, 13, 3)
    uv_obs = kpts_2d_clean[:, co_idx, :].astype(np.float64)  # (T, 13, 2)
    w_obs = kpts_w[:, co_idx].astype(np.float64).copy()      # (T, 13)
    # Emphasize stable torso triangle (shoulders & hips) in PnP depth solve
    torso_boost = np.array([0.8, 1.5, 1.5, 0.9, 0.9, 0.6, 0.6, 1.5, 1.5, 1.1, 1.1, 1.1, 1.1], dtype=np.float64)
    w_pnp = w_obs * torso_boost[None, :]

    def _solve_t_for_focal(f_px: float) -> Tuple[np.ndarray, float]:
        t_seq = np.zeros((T_len, 3), dtype=np.float64)
        total_err = 0.0
        total_w = 0.0
        prev_t = np.array([0.0, 0.0, 2.5], dtype=np.float64)
        for t in range(T_len):
            wt = w_pnp[t]
            valid = wt > 0.08
            if valid.sum() < 3:
                t_seq[t] = prev_t
                continue
            Xv = X_rel[t, valid]
            uv = uv_obs[t, valid]
            wv = np.sqrt(wt[valid])
            u_n = (uv[:, 0] - cx) / f_px
            v_n = (uv[:, 1] - cy) / f_px
            n_v = len(Xv)

            A = np.zeros((2 * n_v, 3), dtype=np.float64)
            b = np.zeros((2 * n_v,), dtype=np.float64)
            A[:n_v, 0] = wv
            A[:n_v, 2] = -wv * u_n
            b[:n_v] = wv * (u_n * Xv[:, 2] - Xv[:, 0])

            A[n_v:, 1] = wv
            A[n_v:, 2] = -wv * v_n
            b[n_v:] = wv * (v_n * Xv[:, 2] - Xv[:, 1])

            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
            sol[2] = np.clip(sol[2], 0.85, 12.0)
            t_seq[t] = sol
            prev_t = sol

            # Pixel reprojection residual
            Xc = Xv + sol[None, :]
            u_hat = f_px * (Xc[:, 0] / np.maximum(Xc[:, 2], 0.2)) + cx
            v_hat = f_px * (Xc[:, 1] / np.maximum(Xc[:, 2], 0.2)) + cy
            px_err = np.sqrt((u_hat - uv[:, 0]) ** 2 + (v_hat - uv[:, 1]) ** 2)
            total_err += float(np.sum(wt[valid] * px_err))
            total_w += float(np.sum(wt[valid]))
        mean_err = total_err / max(1e-6, total_w)
        return t_seq, mean_err

    f_default = 1.15 * max_dim
    best_f = f_default
    best_score = 1e18
    best_t_cam = None
    for mult in (0.85, 0.98, 1.12, 1.25, 1.42, 1.62):
        f_cand = mult * max_dim
        t_cand, err_px = _solve_t_for_focal(f_cand)
        # Gentle prior toward standard 1.15*max_dim when perspective depth cues are weak
        reg = 0.35 * ((math.log(f_cand / f_default)) ** 2) * 10.0
        score = err_px + reg
        if score < best_score:
            best_score = score
            best_f = f_cand
            best_t_cam = t_cand

    assert best_t_cam is not None
    t_cam_total = best_t_cam.copy()

    # Separate continuous subject walk-in motion from abrupt camera shot-cut / zoom jumps:
    cuts = detect_camera_cuts(t_cam_total, camera_cut_env)
    t_cam_cut_offset = np.zeros_like(t_cam_total)
    for ca, cb in cuts:
        jump = t_cam_total[cb] - t_cam_total[ca]
        for k in range(ca + 1, cb):
            u = float(k - ca) / float(max(1, cb - ca))
            t_cam_cut_offset[k] += u * jump
        t_cam_cut_offset[cb:] += jump
    t_subject_cam = t_cam_total - t_cam_cut_offset

    # Smooth subject camera-space trajectory gently to remove per-frame PnP depth micro-noise
    if T_len >= 11:
        for c in range(3):
            t_subject_cam[:, c] = savgol_1d_np(medfilt_1d_np(t_subject_cam[:, c], 5), window_length=11, polyorder=2)

    # Estimate camera downward pitch `theta` from visible grounded foot camera coordinates:
    # Y_foot_cam = -tan(theta) * Z_foot_cam + H_cam / cos(theta)  =>  theta = -atan(slope)
    P_cam_subject = mp_metric_cam.astype(np.float64) + t_subject_cam[:, None, :]  # (T, 33, 3)
    P_cam_all = P_cam_subject + t_cam_cut_offset[:, None, :]
    foot_cam_y = np.max(P_cam_all[:, [27, 28, 29, 30, 31, 32], 1], axis=1)  # max Y in OpenCV Y-down = lowest foot!
    foot_cam_z = np.mean(P_cam_all[:, [27, 28, 29, 30, 31, 32], 2], axis=1)
    vis_foot_mask = kpts_w[:, 15:23].max(axis=1) > 0.35

    theta_pitch = 0.0
    if vis_foot_mask.sum() >= 15:
        zf = foot_cam_z[vis_foot_mask]
        yf = foot_cam_y[vis_foot_mask]
        if float(np.std(zf)) > 0.18:
            slopes = []
            step_s = max(1, len(zf) // 80)
            zf_s, yf_s = zf[::step_s], yf[::step_s]
            for i in range(len(zf_s)):
                dz = zf_s[i + 1 :] - zf_s[i]
                valid_dz = np.abs(dz) > 0.25
                if np.any(valid_dz):
                    slopes.extend(((yf_s[i + 1 :][valid_dz] - yf_s[i]) / dz[valid_dz]).tolist())
            if len(slopes) >= 5:
                med_slope = float(np.median(slopes))
                theta_pitch = float(np.clip(-math.atan(med_slope), math.radians(-10.0), math.radians(10.0)))

    # R_cw_base(theta_pitch) maps Gravity-World W (+X right, +Y forward, +Z up) -> OpenCV Camera (+X right, +Y down, +Z forward)
    ct, st = math.cos(theta_pitch), math.sin(theta_pitch)
    R_cw_const = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, -st, -ct],
            [0.0, ct, -st],
        ],
        dtype=np.float64,
    )

    # Transform continuous subject 3D trajectory into Gravity-World W (zero world teleport across camera cuts!):
    P_W0 = np.einsum("ba,tnb->tna", R_cw_const, P_cam_subject)  # (T, 33, 3)
    sole_min_W0 = np.min(P_W0[:, [27, 28, 29, 30, 31, 32], 2], axis=1)

    z0_pool = sole_min_W0[vis_foot_mask] if vis_foot_mask.sum() >= 10 else sole_min_W0
    z0 = float(np.percentile(z0_pool, 8.0))

    excess_z_sm = np.zeros((T_len,), dtype=np.float64)
    if not allow_airborne:
        excess_z = np.maximum(0.0, (sole_min_W0 - z0) - 0.015)
        if excess_z.max() > 0.02:
            excess_z_sm = np.maximum(0.0, savgol_1d_np(excess_z, window_length=21, polyorder=2))

    z_total_t = z0 + excess_z_sm
    mp_world_W = P_W0.copy()
    mp_world_W[:, :, 2] -= z_total_t[:, None]
    root_W = 0.5 * (mp_world_W[:, 23, :] + mp_world_W[:, 24, :])

    # Exact camera extrinsics: P_cam = R_cw @ P_W + (R_cw @ [0, 0, z_total_t] + t_cam_cut_offset)
    R_cw_arr = np.broadcast_to(R_cw_const[None, :, :], (T_len, 3, 3)).copy()
    z_vec = np.stack([np.zeros(T_len), np.zeros(T_len), z_total_t], axis=-1)
    t_cw0 = np.einsum("tab,tb->ta", R_cw_arr, z_vec) + t_cam_cut_offset

    cuts = detect_camera_cuts(t_cam_total, camera_cut_env)
    R_cw_sm, t_cw_sm = smooth_camera_extrinsics(R_cw_arr, t_cw0, cut_windows=cuts)
    K_mat = np.array([[best_f, 0.0, cx], [0.0, best_f, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (
        mp_world_W.astype(np.float32),
        root_W.astype(np.float32),
        R_cw_sm.astype(np.float32),
        t_cw_sm.astype(np.float32),
        K_mat,
        float(best_f),
        math.degrees(theta_pitch),
        cuts,
    )


def locate_anny_sole_and_tip_vertices(rest_verts_w: np.ndarray, rest_bone_pos_w: np.ndarray) -> Tuple[List[int], List[int]]:
    """
    Dynamically locate the 6 exact sole contact vertices (L/R heel, big_toe, small_toe)
    and 10 exact fingertip vertices on native ANNY topology (`13,718` verts) for any phenotype.
    """
    z_min = float(rest_verts_w[:, 2].min())
    sole_band = rest_verts_w[:, 2] < (z_min + 0.040)

    def _pick_lowest_near(xy_target: np.ndarray, side_sign: float, radius_xy: float = 0.045) -> int:
        mask = sole_band & ((rest_verts_w[:, 0] * side_sign) > 0.01)
        cand = np.where(mask)[0]
        d_xy = np.linalg.norm(rest_verts_w[cand, :2] - xy_target[None, :2], axis=-1)
        near = cand[d_xy < radius_xy]
        pool = near if len(near) > 0 else cand[np.argsort(d_xy)[:12]]
        return int(pool[np.argmin(rest_verts_w[pool, 2])])

    # Foot ankle=6/26 (heel is slightly +Y behind ankle), big_toe=8/28, small_toe=20/40
    l_heel = _pick_lowest_near(rest_bone_pos_w[6] + np.array([0.0, 0.025, 0.0]), +1.0, 0.055)
    l_big = _pick_lowest_near(rest_bone_pos_w[8], +1.0, 0.045)
    l_small = _pick_lowest_near(rest_bone_pos_w[20], +1.0, 0.045)

    r_heel = _pick_lowest_near(rest_bone_pos_w[26] + np.array([0.0, 0.025, 0.0]), -1.0, 0.055)
    r_big = _pick_lowest_near(rest_bone_pos_w[28], -1.0, 0.045)
    r_small = _pick_lowest_near(rest_bone_pos_w[40], -1.0, 0.045)
    sole_ids = [l_heel, l_big, l_small, r_heel, r_big, r_small]

    # 10 fingertips: extremal vertex along each finger's own distal ray with strict lateral cylinder radius (< 1.1cm)
    # so adjacent longer fingers ( ~2cm away laterally) are never cross-selected!
    tip_parents = [54, 58, 62, 66, 70, 80, 84, 88, 92, 96]
    tip_ids = []
    for b_tip, b_par in zip(ANNY_TIP_BONES, tip_parents):
        p_tip = rest_bone_pos_w[b_tip]
        ray = p_tip - rest_bone_pos_w[b_par]
        ray = ray / max(float(np.linalg.norm(ray)), 1e-8)
        rel = rest_verts_w - p_tip[None, :]
        proj_all = rel @ ray
        perp_vec = rel - proj_all[:, None] * ray[None, :]
        d_perp = np.linalg.norm(perp_vec, axis=-1)
        in_tube = np.where((d_perp < 0.011) & (proj_all > -0.005) & (proj_all < 0.042))[0]
        if len(in_tube) == 0:
            d_all = np.linalg.norm(rel, axis=-1)
            in_tube = np.argsort(d_all)[:8]
        score = proj_all[in_tube] - 1.5 * d_perp[in_tube]
        tip_ids.append(int(in_tube[np.argmax(score)]))

    return sole_ids, tip_ids


# ---------------------------------------------------------------------------
# Runtime Dependency & CLI Setup
# ---------------------------------------------------------------------------
def ensure_v5_free_deps() -> None:
    missing = []
    for mod, pkg in [
        ("anny", "anny>=0.6.0"),
        ("mediapipe", "mediapipe"),
        ("rtmlib", "rtmlib"),
        ("onnxruntime", "onnxruntime-gpu"),
        ("roma", "roma"),
        ("cv2", "opencv-python-headless"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        quoted = " ".join(f'"{p}"' for p in missing)
        run_cmd(f"{sys.executable} -m pip install -q {quoted}", "install-v5-free-deps")

    # Upgrade CPU-only onnxruntime to onnxruntime-gpu on CUDA hosts so Stage 1A RTMPose runs 20x faster.
    try:
        import torch
        import onnxruntime as ort

        if torch.cuda.is_available() and "CUDAExecutionProvider" not in ort.get_available_providers():
            run_cmd(
                f"{sys.executable} -m pip uninstall -y -q onnxruntime && "
                f"{sys.executable} -m pip install -q --force-reinstall --no-deps onnxruntime-gpu",
                "upgrade-onnxruntime-gpu",
                check=False,
            )
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MotionLock v5-free: 100% Apache-2.0/MIT Monocular 3D Whitebox (Zero SMPL-X, Zero GVHMR)."
    )
    p.add_argument("--input", default=os.environ.get("INPUT_VIDEO", "/content/input_30fps.mp4"))
    p.add_argument("--rtmpose-cache", default=os.environ.get("RTMPOSE_CACHE", "/content/v5_rtmpose_2d.npz"))
    p.add_argument("--mediapipe-cache", default=os.environ.get("MEDIAPIPE_CACHE", "/content/v5_mediapipe_3d.npz"))
    p.add_argument("--mediapipe-task", default=os.environ.get("MEDIAPIPE_TASK", "/content/pose_landmarker_heavy.task"))
    p.add_argument("--output-npz", default=os.environ.get("OUT_NPZ", "/content/motionlock_v5_free_anny.npz"))
    p.add_argument("--output-mp4", default=os.environ.get("OUT_MP4", "/content/motionlock_v5_free_anny.mp4"))
    p.add_argument("--output-qa", default=os.environ.get("OUT_QA_JSON", "/content/v5_free_qa_summary.json"))
    p.add_argument("--output-overlay", default=os.environ.get("OUT_OVERLAY_PNG", "/content/diag_v5_free_overlay.png"))
    p.add_argument("--fps", type=float, default=float(os.environ.get("TARGET_FPS", "30")))
    p.add_argument(
        "--preset",
        default=os.environ.get("ANNY_PRESET", "fitted"),
        choices=sorted(PRESETS.keys()),
        help="Semantic ANNY body preset (fitted | idol_slim | athletic_female | athletic_male | stylized_teen)",
    )
    for k in PHENOTYPE_KEYS:
        env_v = os.environ.get(f"ANNY_{k.upper()}", "").strip()
        default_v = float(env_v) if env_v else None
        p.add_argument(f"--{k}", type=float, default=default_v, help=f"Optional ANNY {k} override in [0.0, 1.0]")
    p.add_argument("--res-w", default=os.environ.get("RES_W", "auto"))
    p.add_argument("--res-h", default=os.environ.get("RES_H", "auto"))
    p.add_argument("--render-samples", type=int, default=int(os.environ.get("RENDER_SAMPLES", "16")))
    p.add_argument("--subsurf-levels", type=int, default=int(os.environ.get("SUBSURF_LEVELS", "0")))
    p.add_argument(
        "--cam-mode",
        default=os.environ.get("CAM_MODE", "full_body_studio"),
        choices=["full_body_studio", "match_source_anim"],
    )
    p.add_argument("--foot-start-frame", default=os.environ.get("FOOT_START_FRAME", "auto"))
    p.add_argument("--camera-cut-window", default=os.environ.get("CAMERA_CUT_WINDOW", "auto"))
    p.add_argument("--allow-airborne", default=os.environ.get("ALLOW_AIRBORNE", "1"))
    p.add_argument("--chunk-opt", type=int, default=int(os.environ.get("CHUNK_OPT", "160")))
    p.add_argument("--skip-blender", action="store_true", default=os.environ.get("SKIP_BLENDER", "0") == "1")
    p.add_argument("--no-install", action="store_true")
    if "ipykernel" in sys.modules:
        return p.parse_known_args()[0]
    return p.parse_args()


def main() -> None:
    t0_all = time.time()
    args = parse_args()
    allow_airborne = str(args.allow_airborne).strip().lower() in ("1", "true", "yes")
    fps = float(args.fps)

    run_cmd("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", "gpu-check", check=False)
    if not os.path.isfile(args.input):
        print(f"[FATAL] Missing input video: {args.input}", flush=True)
        sys.exit(2)

    if not args.no_install:
        ensure_v5_free_deps()

    import cv2
    import torch
    import torch.nn.functional as F
    import roma
    import anny

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    gpu_lbl = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Env] 100% Free Stack (Zero-SMPL / Zero-GVHMR) | torch={torch.__version__} device={device} ({gpu_lbl})", flush=True)

    cap = cv2.VideoCapture(args.input)
    frames_bgr = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames_bgr.append(bgr)
    cap.release()
    if not frames_bgr:
        raise RuntimeError(f"Decoded 0 frames from {args.input}")
    T = len(frames_bgr)
    H_vid, W_vid = frames_bgr[0].shape[:2]
    res_w, res_h = resolve_render_resolution(str(args.res_w), str(args.res_h), W_vid, H_vid)
    print(f"[Video] Loaded {T} frames @ {W_vid}x{H_vid} (render={res_w}x{res_h}@{fps:g}fps)", flush=True)

    # -----------------------------------------------------------------------
    # Stage 1A: RTMPose-WholeBody 133-kpt 2D Anchor (Apache-2.0)
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 1A] RTMPose-WholeBody 133-kpt 2D Anchor (Apache-2.0) =================", flush=True)
    use_rtm_cache = False
    if args.rtmpose_cache and os.path.isfile(args.rtmpose_cache):
        cached = np.load(args.rtmpose_cache)
        if cached["kpts_2d"].shape[0] == T:
            kpts_2d_raw = cached["kpts_2d"].astype(np.float32)
            kpts_sc_raw = cached["kpts_sc"].astype(np.float32)
            use_rtm_cache = True
            print(f"[RTMPose] Loaded {T}-frame cache from {args.rtmpose_cache}", flush=True)

    if not use_rtm_cache:
        from rtmlib import Wholebody

        t_rtm = time.time()
        try:
            wholebody = Wholebody(
                to_openpose=False,
                mode="performance",
                backend="onnxruntime",
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
        except Exception as e:
            print(f"[RTMPose] CUDA fallback to CPU ({e})", flush=True)
            wholebody = Wholebody(to_openpose=False, mode="performance", backend="onnxruntime", device="cpu")

        kpts_2d_raw = np.zeros((T, 133, 2), dtype=np.float32)
        kpts_sc_raw = np.zeros((T, 133), dtype=np.float32)
        prev_center = np.array([W_vid * 0.5, H_vid * 0.5], dtype=np.float32)
        for t, bgr in enumerate(frames_bgr):
            pts, scs = wholebody(bgr)
            if pts is not None and len(pts) > 0:
                best_i, best_m = 0, -1e9
                for i in range(len(pts)):
                    body_sc = float(np.mean(scs[i, :17]))
                    vis = scs[i, :17] > 1.0
                    c = np.mean(pts[i, :17][vis], axis=0) if vis.any() else np.mean(pts[i, :17], axis=0)
                    dist = float(np.linalg.norm(c - prev_center)) / max(W_vid, H_vid)
                    m = body_sc - 1.5 * dist
                    if m > best_m:
                        best_m, best_i = m, i
                kpts_2d_raw[t] = pts[best_i]
                kpts_sc_raw[t] = scs[best_i]
                vis = scs[best_i, :17] > 1.2
                if vis.any():
                    prev_center = 0.7 * prev_center + 0.3 * np.mean(pts[best_i, :17][vis], axis=0)
            if (t + 1) % 90 == 0 or (t + 1) == T:
                print(f"[RTMPose] {t + 1}/{T} ({(t + 1) / max(1e-3, time.time() - t_rtm):.1f} fps)", flush=True)
        if args.rtmpose_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.rtmpose_cache)), exist_ok=True)
            np.savez_compressed(args.rtmpose_cache, kpts_2d=kpts_2d_raw, kpts_sc=kpts_sc_raw)
        del wholebody
        gc.collect()

    kpts_2d_clean, kpts_w, gated_counts, S90_body, S85_hand = calibrate_and_clean_keypoints_2d(
        kpts_2d_raw, kpts_sc_raw, h_vid=H_vid, fps=fps, foot_start_frame_env=str(args.foot_start_frame)
    )
    print(f"[Stage 1A] SimCC S90_body={S90_body:.2f}, S85_hand={S85_hand:.2f} | Hampel gated={gated_counts}", flush=True)

    # -----------------------------------------------------------------------
    # Stage 1B: MediaPipe Pose Landmarker Heavy 3D World Skeleton (Apache-2.0)
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 1B] MediaPipe Pose Landmarker 3D World Prior (Apache-2.0) =================", flush=True)
    use_mp_cache = False
    if args.mediapipe_cache and os.path.isfile(args.mediapipe_cache):
        mp_c = np.load(args.mediapipe_cache)
        if mp_c["world_33"].shape[0] == T:
            mp_world_raw = mp_c["world_33"].astype(np.float32)
            mp_valid = mp_c["valid_f"].astype(bool)
            use_mp_cache = True
            print(f"[MediaPipe] Loaded {T}-frame 3D cache from {args.mediapipe_cache}", flush=True)

    if not use_mp_cache:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not os.path.isfile(args.mediapipe_task):
            os.makedirs(os.path.dirname(os.path.abspath(args.mediapipe_task)), exist_ok=True)
            print(f"[MediaPipe] Downloading Apache-2.0 pose_landmarker_heavy.task...", flush=True)
            urllib.request.urlretrieve(MEDIAPIPE_TASK_URL, args.mediapipe_task)

        t_mp = time.time()
        mp_world_raw = np.zeros((T, 33, 3), dtype=np.float32)
        mp_valid = np.zeros((T,), dtype=bool)
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=args.mediapipe_task),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.30,
            min_pose_presence_confidence=0.30,
            min_tracking_confidence=0.30,
        )
        with mp_vision.PoseLandmarker.create_from_options(opts) as landmarker:
            for t, bgr in enumerate(frames_bgr):
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round(t * 1000.0 / max(1.0, fps)))
                res = landmarker.detect_for_video(mp_img, ts_ms)
                if res.pose_world_landmarks and len(res.pose_world_landmarks) > 0:
                    wl = res.pose_world_landmarks[0]
                    mp_valid[t] = True
                    for j in range(33):
                        mp_world_raw[t, j] = [wl[j].x, wl[j].y, wl[j].z]
        print(f"[MediaPipe] Extracted {mp_valid.sum()}/{T} 3D frames in {time.time() - t_mp:.1f}s", flush=True)
        if args.mediapipe_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.mediapipe_cache)), exist_ok=True)
            np.savez_compressed(args.mediapipe_cache, world_33=mp_world_raw, valid_f=mp_valid)

    # -----------------------------------------------------------------------
    # Stage 1C: Instantiate Pure Native ANNY (100% Apache-2.0) & Metric PnP
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 1C] Pure Native ANNY Rig (Apache-2.0) + Metric PnP & Floor Leveling =================", flush=True)
    anny_native = anny.Anny(
        rig="anny",
        topology="anny",
        local_changes="default",
        facial_actions="none",
        pose_parameterization="local-bone",
    ).to(device=device, dtype=dtype)

    overrides = {k: getattr(args, k) for k in PHENOTYPE_KEYS}
    # Estimate mild proportion hints from 3D skeleton when preset == 'fitted' (zero SMPL-X needed!)
    sh_3d_w = float(np.median(np.linalg.norm(mp_world_raw[mp_valid, 11] - mp_world_raw[mp_valid, 12], axis=-1))) if mp_valid.any() else 0.33
    hip_3d_w = float(np.median(np.linalg.norm(mp_world_raw[mp_valid, 23] - mp_world_raw[mp_valid, 24], axis=-1))) if mp_valid.any() else 0.21
    auto_fitted = dict(PRESETS["fitted"])
    # Narrower shoulder-to-hip ratio biases slightly feminine; wider biases athletic/masculine
    sh_hip_ratio = sh_3d_w / max(0.12, hip_3d_w)
    auto_fitted["gender"] = float(np.clip(1.65 - 0.65 * sh_hip_ratio, 0.15, 0.92))
    render_pheno = resolve_phenotypes(args.preset, fitted_pheno=auto_fitted, overrides=overrides)
    print(f"[ANNY-Native] preset={args.preset} -> render_pheno={ {k: round(v, 3) for k, v in render_pheno.items()} }", flush=True)

    with torch.no_grad():
        p_rend_1 = {k: torch.tensor([v], device=device, dtype=dtype) for k, v in render_pheno.items()}
        out_rest = anny_native(phenotype_kwargs=p_rend_1)
        rest_verts = out_rest["vertices"][0].cpu().numpy().astype(np.float32)       # (13718, 3)
        rest_bposes = out_rest["bone_poses"][0].cpu().numpy().astype(np.float32)    # (104, 4, 4)
        rest_bpos = rest_bposes[:, :3, 3]
        rest_span = rest_verts.max(axis=0) - rest_verts.min(axis=0)
        anny_is_z_up = bool(rest_span[2] > rest_span[1])
        assert anny_is_z_up, "Expected native ANNY v0.6+ rest pose to be Z-up"

        # Exact metric torso + thigh length of target ANNY character for 1:1 metric PnP scaling
        anny_torso_len = float(np.linalg.norm(0.5 * (rest_bpos[48] + rest_bpos[74]) - 0.5 * (rest_bpos[2] + rest_bpos[22])))
        anny_thigh_len = float(np.linalg.norm(rest_bpos[4] - rest_bpos[2]))
        target_tt_m = anny_torso_len + anny_thigh_len

    sole_vids, tip_vids = locate_anny_sole_and_tip_vertices(rest_verts, rest_bpos)
    print(f"[ANNY-Native] torso+thigh={target_tt_m:.3f}m | sole_vids={sole_vids} | tip_vids={tip_vids}", flush=True)

    mp_metric_cam = clean_and_scale_mediapipe_3d(mp_world_raw, mp_valid, target_torso_thigh_m=target_tt_m)
    mp_world_W, root_W_init, R_cw_sm_np, t_cw_sm_np, K_np, f_px, pitch_deg, cut_windows = solve_metric_pnp_and_world_init(
        mp_metric_cam=mp_metric_cam,
        kpts_2d_clean=kpts_2d_clean,
        kpts_w=kpts_w,
        w_vid=W_vid,
        h_vid=H_vid,
        allow_airborne=allow_airborne,
        camera_cut_env=str(args.camera_cut_window),
    )
    print(
        f"[MetricPnP] Auto-calibrated f={f_px:.1f}px, camera_pitch={pitch_deg:+.2f} deg, "
        f"cuts={cut_windows}, root_Z_median={np.median(root_W_init[:,2]):.3f}m",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 2: Direct Native ANNY 104-Bone Full-Sequence Joint Optimizer
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 2/3] Direct Native ANNY 104-Bone Whole-Body + 42-kpt Hand Optimizer =================", flush=True)
    t_opt = time.time()

    s_fps = 30.0 / max(12.0, fps)
    s_fps2 = s_fps * s_fps

    K_t = torch.from_numpy(K_np).to(device=device, dtype=dtype)
    R_cw_t = torch.from_numpy(R_cw_sm_np).to(device=device, dtype=dtype)
    t_cw_base_t = torch.from_numpy(t_cw_sm_np).to(device=device, dtype=dtype)
    kpts_2d_t = torch.from_numpy(kpts_2d_clean).to(device=device, dtype=dtype)
    kpts_w_t = torch.from_numpy(kpts_w).to(device=device, dtype=dtype)
    mp_W_t = torch.from_numpy(mp_world_W).to(device=device, dtype=dtype)

    # Soft foot contact probabilities from metric world foot trajectories (MP 29=L_heel, 31=L_toe, 30=R_heel, 32=R_toe)
    mp_feet_6 = np.stack(
        [
            mp_world_W[:, 29],
            mp_world_W[:, 31],
            0.5 * (mp_world_W[:, 27] + mp_world_W[:, 31]),
            mp_world_W[:, 30],
            mp_world_W[:, 32],
            0.5 * (mp_world_W[:, 28] + mp_world_W[:, 32]),
        ],
        axis=1,
    )
    sole_z0 = np.maximum(0.0, mp_feet_6[:, :, 2])
    sole_v0 = np.linalg.norm(np.diff(mp_feet_6, axis=0, prepend=mp_feet_6[:1]), axis=-1)
    c_tk_raw = sigmoid_np((0.045 - sole_z0) / 0.012) * sigmoid_np((0.018 - sole_v0) / 0.005)
    c_tk_np = np.stack([medfilt_1d_np(c_tk_raw[:, k], kernel_size=5) for k in range(6)], axis=1).astype(np.float32)
    c_tk_t = torch.from_numpy(c_tk_np).to(device=device, dtype=dtype)
    c_pair_t = torch.sqrt((c_tk_t[:-1] * c_tk_t[1:]).clamp_min(1e-8))

    min_sole_z0 = sole_z0.min(axis=1)
    stance_w_np = (
        sigmoid_np((0.085 - min_sole_z0) / 0.015).astype(np.float32)
        if allow_airborne
        else np.ones((T,), dtype=np.float32)
    )
    stance_w_t = torch.from_numpy(stance_w_np).to(device=device, dtype=dtype)

    # Two-hand interaction gate
    u_L_palm = 0.5 * (kpts_2d_clean[:, 91] + kpts_2d_clean[:, 100])
    u_R_palm = 0.5 * (kpts_2d_clean[:, 112] + kpts_2d_clean[:, 121])
    sh_w_2d = np.maximum(np.linalg.norm(kpts_2d_clean[:, 5] - kpts_2d_clean[:, 6], axis=-1), 20.0)
    d2d_norm_sm = savgol_1d_np(np.linalg.norm(u_L_palm - u_R_palm, axis=-1) / sh_w_2d, window_length=11, polyorder=3)
    g_inter_np = sigmoid_np((0.44 - d2d_norm_sm) / 0.06).astype(np.float32)
    g_inter_t = torch.from_numpy(g_inter_np).to(device=device, dtype=dtype)

    # Biomechanical Native ANNY Parameterization (104 bones, zero null-space mid-shin bending or alien finger claws!)
    n_3dof = len(ANNY_3DOF_BONES)
    n_roll = len(ANNY_ROLL_BONES)
    eye_6d = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], device=device, dtype=dtype)
    rot6d_3dof = eye_6d.view(1, 1, 6).expand(T, n_3dof, 6).clone().requires_grad_(True)
    roll_y_var = torch.zeros((T, n_roll), device=device, dtype=dtype, requires_grad=True)
    toe_pitch_var = torch.zeros((T, 2), device=device, dtype=dtype, requires_grad=True)  # L, R metatarsal pitch

    # Anatomical hand DOFs:
    # 4 fingers (Index..Pinky) per hand: mcp_curl(4), mcp_splay(4), pip_curl(4), dip_delta(4)
    # Thumb per hand: cmc_3dof(3), mcp_curl(1), ip_curl(1)
    hand_curl_mcp = torch.zeros((T, 2, 4), device=device, dtype=dtype, requires_grad=True)
    hand_splay_mcp = torch.zeros((T, 2, 4), device=device, dtype=dtype, requires_grad=True)
    hand_curl_pip = torch.zeros((T, 2, 4), device=device, dtype=dtype, requires_grad=True)
    hand_delta_dip = torch.zeros((T, 2, 4), device=device, dtype=dtype, requires_grad=True)
    thumb_cmc_rv = torch.zeros((T, 2, 3), device=device, dtype=dtype, requires_grad=True)
    thumb_flex = torch.zeros((T, 2, 2), device=device, dtype=dtype, requires_grad=True)

    root_t_var = torch.from_numpy(root_W_init).to(device=device, dtype=dtype).clone().requires_grad_(True)
    cam_t_delta = torch.zeros((T, 3), device=device, dtype=dtype, requires_grad=True)

    ids_3dof_t = torch.tensor(ANNY_3DOF_BONES, dtype=torch.long, device=device)
    ids_roll_t = torch.tensor(ANNY_ROLL_BONES, dtype=torch.long, device=device)
    ids_toeL_t = torch.tensor(ANNY_TOE_BASE_L, dtype=torch.long, device=device)
    ids_toeR_t = torch.tensor(ANNY_TOE_BASE_R, dtype=torch.long, device=device)
    ids_mcpL_t = torch.tensor(ANNY_4FINGER_MCP_L, dtype=torch.long, device=device)
    ids_pipL_t = torch.tensor(ANNY_4FINGER_PIP_L, dtype=torch.long, device=device)
    ids_dipL_t = torch.tensor(ANNY_4FINGER_DIP_L, dtype=torch.long, device=device)
    ids_mcpR_t = torch.tensor(ANNY_4FINGER_MCP_R, dtype=torch.long, device=device)
    ids_pipR_t = torch.tensor(ANNY_4FINGER_PIP_R, dtype=torch.long, device=device)
    ids_dipR_t = torch.tensor(ANNY_4FINGER_DIP_R, dtype=torch.long, device=device)

    sole_vids_t = torch.tensor(sole_vids, dtype=torch.long, device=device)
    tip_vids_t = torch.tensor(tip_vids, dtype=torch.long, device=device)
    surf_sub_t = torch.arange(0, rest_verts.shape[0], 12, dtype=torch.long, device=device)  # ~1,143 surface samples for d2 smoothness
    pose_eye_template = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4).expand(T, 104, 4, 4)

    def build_pose_104() -> Tuple[torch.Tensor, torch.Tensor]:
        pose = pose_eye_template.clone()
        R_3d = roma.special_gramschmidt(rot6d_3dof.reshape(T, n_3dof, 3, 2))
        pose[:, ids_3dof_t, :3, :3] = R_3d

        # Smooth elastic spine sharing: spine04(42) & spine02(44) take half-angle of spine03(43, idx 8 in ANNY_3DOF_BONES)
        rv_sp3 = roma.rotmat_to_rotvec(R_3d[:, 8]) * 0.45
        R_sp_half = roma.rotvec_to_rotmat(rv_sp3)
        pose[:, 42, :3, :3] = R_sp_half
        pose[:, 44, :3, :3] = R_sp_half

        # 1-DOF axial roll segments around local +Y
        roll_clamped = torch.tanh(roll_y_var) * 1.45
        rv_roll = torch.stack([torch.zeros_like(roll_clamped), roll_clamped, torch.zeros_like(roll_clamped)], dim=-1)
        pose[:, ids_roll_t, :3, :3] = roma.rotvec_to_rotmat(rv_roll)

        # Coupled metatarsal toe pitch around local +X
        tp = torch.tanh(toe_pitch_var) * 0.75
        rv_toeL = torch.stack([tp[:, 0], torch.zeros_like(tp[:, 0]), torch.zeros_like(tp[:, 0])], dim=-1)
        rv_toeR = torch.stack([tp[:, 1], torch.zeros_like(tp[:, 1]), torch.zeros_like(tp[:, 1])], dim=-1)
        pose[:, ids_toeL_t, :3, :3] = roma.rotvec_to_rotmat(rv_toeL)[:, None, :, :].expand(T, 5, 3, 3)
        pose[:, ids_toeR_t, :3, :3] = roma.rotvec_to_rotmat(rv_toeR)[:, None, :, :].expand(T, 5, 3, 3)

        # Anatomical fingers (bounded human range, zero axial twist!)
        c_mcp = -0.25 + 1.65 * torch.sigmoid(hand_curl_mcp - 1.2)
        s_mcp = 0.28 * torch.tanh(hand_splay_mcp)
        c_pip = -0.08 + 1.55 * torch.sigmoid(hand_curl_pip - 1.4)
        c_dip = (0.68 * c_pip + 0.25 * torch.tanh(hand_delta_dip)).clamp(-0.10, 1.45)

        z4 = torch.zeros_like(c_mcp[:, 0])
        pose[:, ids_mcpL_t, :3, :3] = roma.rotvec_to_rotmat(torch.stack([c_mcp[:, 0], z4, s_mcp[:, 0]], dim=-1))
        pose[:, ids_pipL_t, :3, :3] = roma.rotvec_to_rotmat(torch.stack([c_pip[:, 0], z4, z4], dim=-1))
        pose[:, ids_dipL_t, :3, :3] = roma.rotvec_to_rotmat(torch.stack([c_dip[:, 0], z4, z4], dim=-1))

        pose[:, ids_mcpR_t, :3, :3] = roma.rotvec_to_rotmat(torch.stack([c_mcp[:, 1], z4, s_mcp[:, 1]], dim=-1))
        pose[:, ids_pipR_t, :3, :3] = roma.rotvec_to_rotmat(torch.stack([c_pip[:, 1], z4, z4], dim=-1))
        pose[:, ids_dipR_t, :3, :3] = roma.rotvec_to_rotmat(torch.stack([c_dip[:, 1], z4, z4], dim=-1))

        th_cmc = 0.70 * torch.tanh(thumb_cmc_rv)
        th_flx = -0.20 + 1.40 * torch.sigmoid(thumb_flex - 1.2)
        zt = torch.zeros_like(th_flx[:, 0, 0])
        pose[:, 53, :3, :3] = roma.rotvec_to_rotmat(th_cmc[:, 0])
        pose[:, 54, :3, :3] = roma.rotvec_to_rotmat(torch.stack([th_flx[:, 0, 0], zt, zt], dim=-1))
        pose[:, 55, :3, :3] = roma.rotvec_to_rotmat(torch.stack([th_flx[:, 0, 1], zt, zt], dim=-1))
        pose[:, 79, :3, :3] = roma.rotvec_to_rotmat(th_cmc[:, 1])
        pose[:, 80, :3, :3] = roma.rotvec_to_rotmat(torch.stack([th_flx[:, 1, 0], zt, zt], dim=-1))
        pose[:, 81, :3, :3] = roma.rotvec_to_rotmat(torch.stack([th_flx[:, 1, 1], zt, zt], dim=-1))

        pose[:, 0, :3, 3] = root_t_var
        return pose, R_3d

    chunk_opt = max(32, int(args.chunk_opt))

    def forward_anny_compact(pose_104: torch.Tensor):
        """Memory-safe chunked forward returning all 104 bone positions + sole(6), tip(10), and subsampled surface."""
        j_chunks, sole_chunks, tip_chunks, surf_chunks = [], [], [], []
        for s in range(0, T, chunk_opt):
            e = min(s + chunk_opt, T)
            b = e - s
            pb = {k: torch.full((b,), v, device=device, dtype=dtype) for k, v in render_pheno.items()}
            out_c = anny_native(pose_parameters=pose_104[s:e], phenotype_kwargs=pb, pose_parameterization="local-bone")
            v_c = out_c["vertices"]
            j_c = out_c["bone_poses"][:, :, :3, 3]
            j_chunks.append(j_c)
            sole_chunks.append(v_c[:, sole_vids_t, :])
            tip_chunks.append(v_c[:, tip_vids_t, :])
            surf_chunks.append(v_c[:, surf_sub_t, :])
        return (
            torch.cat(j_chunks, dim=0),
            torch.cat(sole_chunks, dim=0),
            torch.cat(tip_chunks, dim=0),
            torch.cat(surf_chunks, dim=0),
        )

    # Precompute 3D MediaPipe unit bone vectors for Stage 2A warm-start & Stage 2B occluded-limb depth prior
    def unit_vec(v: torch.Tensor) -> torch.Tensor:
        return v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-6)

    with torch.no_grad():
        mp_sh_mid = 0.5 * (mp_W_t[:, 11] + mp_W_t[:, 12])
        mp_hip_mid = 0.5 * (mp_W_t[:, 23] + mp_W_t[:, 24])
        mp_head_c = 0.5 * (mp_W_t[:, 7] + mp_W_t[:, 8])  # ear midpoint
        U_mp = torch.stack(
            [
                unit_vec(mp_sh_mid - mp_hip_mid),          # 0 torso up
                unit_vec(mp_W_t[:, 11] - mp_W_t[:, 12]),   # 1 shoulder line (L - R)
                unit_vec(mp_W_t[:, 23] - mp_W_t[:, 24]),   # 2 hip line (L - R)
                unit_vec(mp_head_c - mp_sh_mid),           # 3 neck/head up
                unit_vec(mp_W_t[:, 25] - mp_W_t[:, 23]),   # 4 L_thigh
                unit_vec(mp_W_t[:, 26] - mp_W_t[:, 24]),   # 5 R_thigh
                unit_vec(mp_W_t[:, 27] - mp_W_t[:, 25]),   # 6 L_shin
                unit_vec(mp_W_t[:, 28] - mp_W_t[:, 26]),   # 7 R_shin
                unit_vec(mp_W_t[:, 31] - mp_W_t[:, 29]),   # 8 L_foot
                unit_vec(mp_W_t[:, 32] - mp_W_t[:, 30]),   # 9 R_foot
                unit_vec(mp_W_t[:, 13] - mp_W_t[:, 11]),   # 10 L_upperarm
                unit_vec(mp_W_t[:, 14] - mp_W_t[:, 12]),   # 11 R_upperarm
                unit_vec(mp_W_t[:, 15] - mp_W_t[:, 13]),   # 12 L_forearm
                unit_vec(mp_W_t[:, 16] - mp_W_t[:, 14]),   # 13 R_forearm
            ],
            dim=1,
        )  # (T, 14, 3)

    def anny_bone_dirs(J104: torch.Tensor) -> torch.Tensor:
        sh_m = 0.5 * (J104[:, 48] + J104[:, 74])
        hp_m = 0.5 * (J104[:, 2] + J104[:, 22])
        hd_m = 0.5 * (J104[:, 102] + J104[:, 103])
        return torch.stack(
            [
                unit_vec(sh_m - hp_m),
                unit_vec(J104[:, 48] - J104[:, 74]),
                unit_vec(J104[:, 2] - J104[:, 22]),
                unit_vec(hd_m - sh_m),
                unit_vec(J104[:, 4] - J104[:, 2]),
                unit_vec(J104[:, 24] - J104[:, 22]),
                unit_vec(J104[:, 6] - J104[:, 4]),
                unit_vec(J104[:, 26] - J104[:, 24]),
                unit_vec(J104[:, 9] - J104[:, 6]),
                unit_vec(J104[:, 29] - J104[:, 26]),
                unit_vec(J104[:, 50] - J104[:, 48]),
                unit_vec(J104[:, 76] - J104[:, 74]),
                unit_vec(J104[:, 52] - J104[:, 50]),
                unit_vec(J104[:, 78] - J104[:, 76]),
            ],
            dim=1,
        )

    # Stage 2A: Fast 80-step 3D Skeleton Alignment Warm-Start (snaps A-pose -> 3D dance motion in ~3s!)
    warm_opt = torch.optim.Adam(
        [
            {"params": [rot6d_3dof], "lr": 0.055},
            {"params": [roll_y_var], "lr": 0.035},
            {"params": [root_t_var], "lr": 0.015},
        ]
    )
    for step in range(80):
        warm_opt.zero_grad(set_to_none=True)
        pose_w, R_3d_w = build_pose_104()
        J104_w, sole_w, _, _ = forward_anny_compact(pose_w)
        U_anny = anny_bone_dirs(J104_w)
        loss_dir = (1.0 - (U_anny * U_mp).sum(dim=-1)).mean()
        hp_mid = 0.5 * (J104_w[:, 2] + J104_w[:, 22])
        mp_hp = 0.5 * (mp_W_t[:, 23] + mp_W_t[:, 24])
        loss_root = ((hp_mid - mp_hp) ** 2).mean()
        # Knee hinge guard during warm-start (indices 2 and 5 in ANNY_3DOF_BONES are lowerleg01.L=4, lowerleg01.R=24)
        Rk_w = R_3d_w[:, [2, 5]]
        loss_kn = (F.relu(-0.04 - Rk_w[:, :, 2, 1]) ** 2).mean() + (F.relu(0.94 - Rk_w[:, :, 0, 0]) ** 2).mean()
        R_rel_w = torch.einsum("tjba,tjbc->tjac", R_3d_w[:-1], R_3d_w[1:])
        om_w = roma.rotmat_to_rotvec(R_rel_w)
        loss_sm = (om_w**2).mean() * 0.04 + (F.relu(-sole_w[:, :, 2]) ** 2).mean() * 20.0
        (2.0 * loss_dir + 4.0 * loss_root + 15.0 * loss_kn + loss_sm).backward()
        warm_opt.step()

    print(f"[Stage 2A] 3D warm-start aligned (dir_cos={(U_anny * U_mp).sum(dim=-1).mean().item():.3f})", flush=True)

    # Precompute 2D target tensors for Stage 2B full physical + 133-kpt refinement
    body_b_idx = [m[0] for m in ANNY_BODY_2D_MAP]
    body_c_idx = [m[1] for m in ANNY_BODY_2D_MAP]
    body_w_vec = torch.tensor([m[2] for m in ANNY_BODY_2D_MAP], device=device, dtype=dtype)
    obs_body_xy = kpts_2d_t[:, body_c_idx, :]
    obs_body_w = kpts_w_t[:, body_c_idx] * body_w_vec[None, :]

    head_w_raw = kpts_w_t[:, [0, 1, 2, 3, 4]]
    head_xy_obs = (kpts_2d_t[:, [0, 1, 2, 3, 4], :] * head_w_raw[:, :, None]).sum(dim=1) / head_w_raw.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-4)
    head_w_obs = (head_w_raw.sum(dim=1) > 0.8).float() * 0.9

    obs_ank_xy = kpts_2d_t[:, [15, 16], :]
    obs_ank_w = kpts_w_t[:, [15, 16]] * 1.4
    obs_sole_xy = kpts_2d_t[:, [19, 17, 18, 22, 20, 21], :]
    obs_sole_w = kpts_w_t[:, [19, 17, 18, 22, 20, 21]] * 1.1

    hand_distal_mask = torch.tensor(
        [0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1],
        device=device,
        dtype=dtype,
    )
    obs_hj_xy = kpts_2d_t[:, ANNY_HAND_J_COCO, :]
    obs_hj_w = kpts_w_t[:, ANNY_HAND_J_COCO] * (1.0 - 0.55 * g_inter_t[:, None] * hand_distal_mask[None, :])
    obs_tip_xy = kpts_2d_t[:, ANNY_TIP_COCO, :]
    obs_tip_w = kpts_w_t[:, ANNY_TIP_COCO] * (1.0 - 0.55 * g_inter_t[:, None])

    # Per-frame adaptive 3D bone-direction prior weights (stronger 0.14 on legs when feet are cropped off-screen!)
    foot_vis_t = kpts_w_t[:, 15:23].max(dim=-1).values.clamp(0.0, 1.0)
    dir_w_14 = torch.full((T, 14), 0.04, device=device, dtype=dtype)
    leg_dir_w = 0.16 - 0.13 * foot_vis_t  # 0.16 when off-screen -> 0.03 when visible
    for li in (4, 5, 6, 7, 8, 9):
        dir_w_14[:, li] = leg_dir_w
    for ai in (10, 11, 12, 13):
        dir_w_14[:, ai] = 0.018

    # Collision sphere indices on native ANNY 104 bones (11 per hand + 4 torso/head)
    B_L_ANNY = [52, 57, 61, 65, 69, 58, 62, 66, 70, 53, 54]
    B_R_ANNY = [78, 83, 87, 91, 95, 84, 88, 92, 96, 79, 80]
    R_H_SPH = torch.tensor(
        [0.015, 0.014, 0.014, 0.013, 0.012, 0.012, 0.012, 0.011, 0.011, 0.013, 0.011], device=device, dtype=dtype
    )
    R_PAIR_HH = R_H_SPH[:, None] + R_H_SPH[None, :]
    B_BODY_ANNY = [43, 45, 99, 101]  # mid-chest, upper-chest, neck, head
    R_B_SPH = torch.tensor([0.105, 0.115, 0.062, 0.095], device=device, dtype=dtype)
    R_PAIR_HB = torch.cat([R_H_SPH, R_H_SPH], dim=0)[:, None] + R_B_SPH[None, :]

    # Joint-split anti-teleport thresholds on the 20 3-DOF bones
    # Indices in ANNY_3DOF_BONES: elbows=12,16; wrists=13,17; hips/knees=1,2,4,5; ankles=3,6; shoulders=11,15
    om_th = torch.full((1, n_3dof), 0.34 * s_fps, device=device, dtype=dtype)
    om_th[:, [12, 13, 16, 17]] = 0.56 * s_fps
    al_th = torch.full((1, n_3dof), 0.28 * s_fps2, device=device, dtype=dtype)
    al_th[:, [12, 13, 16, 17]] = 0.48 * s_fps2
    jd2_th = torch.full((1, n_3dof), 0.058 * s_fps2, device=device, dtype=dtype)
    jd2_th[:, [12, 13, 16, 17]] = 0.088 * s_fps2
    j_rot_lam = torch.ones((1, n_3dof), device=device, dtype=dtype)
    j_rot_lam[:, [1, 2, 4, 5]] = 1.8
    j_rot_lam[:, [11, 12, 13, 15, 16, 17]] = 1.6
    j_rot_lam[:, [3, 6]] = 1.5

    img_scale = float(H_vid)

    def gm_loss(err_2d: torch.Tensor, sigma: float) -> torch.Tensor:
        r2 = (err_2d**2).sum(dim=-1) / (sigma * sigma)
        return r2 / (1.0 + r2)

    def project_w(pts_w: torch.Tensor, t_cw_cur: torch.Tensor):
        pts_cam = torch.einsum("tab,tnb->tna", R_cw_t, pts_w) + t_cw_cur[:, None, :]
        proj = torch.einsum("ab,tnb->tna", K_t, pts_cam)
        uv = proj[:, :, :2] / proj[:, :, 2:3].clamp_min(0.25)
        return uv, pts_cam[:, :, 2]

    def charb(x: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.sqrt((x**2).sum(dim=-1) + eps * eps) - eps

    def softmin_z(z: torch.Tensor, tau: float = 0.005) -> torch.Tensor:
        return -tau * torch.logsumexp(-z / tau, dim=-1)

    opt = torch.optim.Adam(
        [
            {"params": [rot6d_3dof], "lr": 0.020},
            {"params": [roll_y_var, toe_pitch_var], "lr": 0.020},
            {"params": [hand_curl_mcp, hand_splay_mcp, hand_curl_pip, hand_delta_dip, thumb_cmc_rv, thumb_flex], "lr": 0.045},
            {"params": [root_t_var], "lr": 0.008},
            {"params": [cam_t_delta], "lr": 0.004},
        ]
    )
    N_STEPS = 360
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_STEPS, eta_min=0.0008)

    for step in range(N_STEPS):
        opt.zero_grad(set_to_none=True)
        pose_cur, R_3d = build_pose_104()
        t_cw_cur = t_cw_base_t + cam_t_delta
        J104, sole_6, tips_10, surf_sub = forward_anny_compact(pose_cur)

        # 1. 133-Keypoint Redescending Geman-McClure 2D Reprojection
        uv_body, _ = project_w(J104[:, body_b_idx, :], t_cw_cur)
        loss_2d_body = (gm_loss((uv_body - obs_body_xy) / img_scale, 0.022) * obs_body_w).mean()

        head_pt = 0.5 * (J104[:, 102:103, :] + J104[:, 103:104, :])
        uv_head, _ = project_w(head_pt, t_cw_cur)
        loss_2d_head = (gm_loss((uv_head[:, 0] - head_xy_obs) / img_scale, 0.025) * head_w_obs).mean()

        uv_ank, _ = project_w(J104[:, [6, 26], :], t_cw_cur)
        uv_sole, _ = project_w(sole_6, t_cw_cur)
        loss_2d_foot = (gm_loss((uv_ank - obs_ank_xy) / img_scale, 0.018) * obs_ank_w).mean() + (
            gm_loss((uv_sole - obs_sole_xy) / img_scale, 0.018) * obs_sole_w
        ).mean()

        uv_hj, _ = project_w(J104[:, ANNY_HAND_J_BONES, :], t_cw_cur)
        uv_tips, _ = project_w(tips_10, t_cw_cur)
        loss_2d_hand = (gm_loss((uv_hj - obs_hj_xy) / img_scale, 0.016) * obs_hj_w).mean() + (
            gm_loss((uv_tips - obs_tip_xy) / img_scale, 0.016) * obs_tip_w
        ).mean()

        # 2. World-Floor Physical Contact & Zero-Skate
        sole_z = sole_6[:, :, 2]
        loss_pen = (F.relu(-sole_z) ** 2).mean()
        loss_contact = (c_tk_t * (sole_z**2)).mean()
        loss_stance = (stance_w_t * (softmin_z(sole_z, tau=0.005) ** 2)).mean()
        loss_skate = (c_pair_t * ((sole_6[1:] - sole_6[:-1]) ** 2).sum(dim=-1)).mean()

        # 3. Two-Hand Interaction Physics (Touch, Parallel Palm, Multi-Sphere SDF)
        palm_L = 0.5 * (J104[:, 52] + J104[:, 61])
        palm_R = 0.5 * (J104[:, 78] + J104[:, 87])
        _, z_palms = project_w(torch.stack([palm_L, palm_R], dim=1), t_cw_cur)
        d_palm_3d = torch.linalg.norm(palm_L - palm_R, dim=-1)
        dz_palm_cam = torch.abs(z_palms[:, 0] - z_palms[:, 1])
        loss_touch = (g_inter_t * (F.relu(d_palm_3d - 0.042) ** 2 + 0.8 * (F.relu(dz_palm_cam - 0.028) ** 2))).mean()

        n_L = unit_vec(torch.cross(J104[:, 69] - J104[:, 52], J104[:, 57] - J104[:, 52], dim=-1))
        n_R = unit_vec(torch.cross(J104[:, 83] - J104[:, 78], J104[:, 95] - J104[:, 78], dim=-1))
        dot_n = (n_L * n_R).sum(dim=-1).clamp(-1.0, 1.0)
        fa_L_u = unit_vec(J104[:, 52] - J104[:, 50])
        fa_R_u = unit_vec(J104[:, 78] - J104[:, 76])
        upright_gate = ((fa_L_u[:, 2] > 0.25) & (fa_R_u[:, 2] > 0.25)).float()
        loss_palm = (g_inter_t * (1.0 - dot_n**2)).mean() + (
            0.5 * g_inter_t * upright_gate * (F.relu(dot_n + 0.65) ** 2)
        ).mean()

        c_L = J104[:, B_L_ANNY, :]
        c_R = J104[:, B_R_ANNY, :]
        dist_hh = torch.linalg.norm(c_L[:, :, None, :] - c_R[:, None, :, :], dim=-1)
        pen_hh = F.relu(R_PAIR_HH[None, :, :] - dist_hh) ** 2
        c_H = torch.cat([c_L, c_R], dim=1)
        c_B = J104[:, B_BODY_ANNY, :]
        dist_hb = torch.linalg.norm(c_H[:, :, None, :] - c_B[:, None, :, :], dim=-1)
        pen_hb = F.relu(R_PAIR_HB[None, :, :] - dist_hb) ** 2
        loss_sdf = pen_hh.sum(dim=(1, 2)).mean() + pen_hb.sum(dim=(1, 2)).mean()

        # 4. Adaptive 3D MediaPipe Bone-Vector Depth Prior
        U_cur = anny_bone_dirs(J104)
        loss_3d_dir = (dir_w_14 * (1.0 - (U_cur * U_mp).sum(dim=-1))).mean()

        # 5. Pop-Preserving SO(3) Geodesic Charbonnier + Joint/Surface Anti-Teleport Walls
        R_rel = torch.einsum("tjba,tjbc->tjac", R_3d[:-1], R_3d[1:])
        omega = roma.rotmat_to_rotvec(R_rel)
        alpha = omega[1:] - omega[:-1]
        loss_rot_pop = (j_rot_lam * charb(alpha, eps=0.014 * s_fps2)).mean()
        loss_rot_hinge = (F.relu(torch.linalg.norm(omega, dim=-1) - om_th) ** 2).mean() + (
            F.relu(torch.linalg.norm(alpha, dim=-1) - al_th) ** 2
        ).mean()

        J_core = J104[:, ids_3dof_t, :]
        J_core_d2 = J_core[2:] - 2.0 * J_core[1:-1] + J_core[:-2]
        loss_j_pop = charb(J_core_d2, eps=0.004 * s_fps2).mean()
        loss_j_hinge = (F.relu(torch.linalg.norm(J_core_d2, dim=-1) - jd2_th) ** 2).mean()

        root_d2 = root_t_var[2:] - 2.0 * root_t_var[1:-1] + root_t_var[:-2]
        loss_root_sm = charb(root_d2, eps=0.003 * s_fps2).mean()

        surf_d2 = surf_sub[2:] - 2.0 * surf_sub[1:-1] + surf_sub[:-2]
        loss_surf = charb(surf_d2, eps=0.004 * s_fps2).mean()
        loss_surf_hinge = (F.relu(torch.linalg.norm(surf_d2, dim=-1) - 0.055 * s_fps2) ** 2).mean()

        roll_d2 = roll_y_var[2:] - 2.0 * roll_y_var[1:-1] + roll_y_var[:-2]
        hand_all = torch.cat(
            [
                hand_curl_mcp.reshape(T, -1),
                hand_splay_mcp.reshape(T, -1),
                hand_curl_pip.reshape(T, -1),
                hand_delta_dip.reshape(T, -1),
                thumb_cmc_rv.reshape(T, -1),
                thumb_flex.reshape(T, -1),
            ],
            dim=-1,
        )
        hand_d2 = hand_all[2:] - 2.0 * hand_all[1:-1] + hand_all[:-2]
        loss_aux_sm = (roll_d2**2).mean() + 0.15 * charb(hand_d2, eps=0.04 * s_fps2).mean()

        cam_d2_gate = torch.ones((T - 2, 1), device=device, dtype=dtype)
        for ca, cb in cut_windows:
            cam_d2_gate[max(0, ca - 2) : min(T - 2, cb + 2), :] = 0.02
        cam_d2 = t_cw_cur[2:] - 2.0 * t_cw_cur[1:-1] + t_cw_cur[:-2]
        loss_cam = (cam_d2_gate * (cam_d2**2)).mean() + 0.12 * (cam_t_delta**2).mean()

        # 6. Biomechanical Joint Guards:
        #    - Flexion-decoupled knee hinge on lowerleg01.L/R (indices 2, 5 in ANNY_3DOF_BONES)
        #    - Elbow off-hinge guard on lowerarm01.L/R (indices 12, 16) + wrist Y-twist guard (indices 13, 17)
        #      so forearm pronation flows naturally into lowerarm02.L/R!
        #    - Clavicle & spine mild rest-regularization
        Rk = R_3d[:, [2, 5]]
        loss_knee = (F.relu(-0.04 - Rk[:, :, 2, 1]) ** 2).mean() + (F.relu(0.94 - Rk[:, :, 0, 0]) ** 2).mean()
        Re = R_3d[:, [12, 16]]
        loss_elb = (F.relu(0.92 - Re[:, :, 0, 0]) ** 2).mean()
        Rw = R_3d[:, [13, 17]]
        wri_rv = roma.rotmat_to_rotvec(Rw)
        loss_wri_twist = (wri_rv[:, :, 1] ** 2).mean()  # pushes axial Y-twist onto forearm roll bone lowerarm02!
        R_clav = R_3d[:, [10, 14]]
        eye3 = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
        loss_clav = ((R_clav - eye3) ** 2).mean()
        loss_hand_reg = ((1.0 + 2.5 * g_inter_t[:, None]) * ((hand_splay_mcp.reshape(T, -1) ** 2) + 0.2 * (hand_delta_dip.reshape(T, -1) ** 2))).mean()

        loss = (
            12.0 * (loss_2d_body + 0.5 * loss_2d_head)
            + 8.0 * loss_2d_foot
            + 9.0 * loss_2d_hand
            + 400.0 * loss_pen
            + 120.0 * loss_contact
            + 160.0 * loss_stance
            + 150.0 * loss_skate
            + 90.0 * loss_touch
            + 6.0 * loss_palm
            + 200.0 * loss_sdf
            + 3.0 * loss_3d_dir
            + 0.55 * loss_rot_pop
            + 30.0 * loss_rot_hinge
            + 18.0 * loss_j_pop
            + 1200.0 * loss_j_hinge
            + 25.0 * loss_root_sm
            + 20.0 * loss_surf
            + 900.0 * loss_surf_hinge
            + 0.50 * loss_aux_sm
            + 25.0 * loss_cam
            + 35.0 * loss_knee
            + 12.0 * loss_elb
            + 0.25 * loss_wri_twist
            + 0.08 * loss_clav
            + 0.02 * loss_hand_reg
        )
        loss.backward()
        opt.step()
        sched.step()

        if step % 75 == 0 or step == N_STEPS - 1:
            with torch.no_grad():
                min_z_cm = float(sole_z.min(dim=1).values.min().item() * 100.0)
                fl3 = int((sole_z.min(dim=1).values > 0.03).sum().item())
                sd2_mm = float(torch.linalg.norm(surf_d2, dim=-1).mean().item() * 1000.0)
            print(
                f"[ANNY-Free step {step:3d}] loss={loss.item():.4f} | sole_min={min_z_cm:+.2f}cm float>3cm={fl3} | surf_d2={sd2_mm:.2f}mm/f^2",
                flush=True,
            )

    print(f"[Stage 2] Finished direct 104-bone optimization in {time.time() - t_opt:.1f}s", flush=True)

    # -----------------------------------------------------------------------
    # Export 100% Apache-2.0 Native ANNY Mesh & QA Summary
    # -----------------------------------------------------------------------
    with torch.no_grad():
        pose_final, R_3d_final = build_pose_104()
        t_cw_opt_np = (t_cw_base_t + cam_t_delta).detach().cpu().numpy().astype(np.float32)
        out_verts_list, out_j_list = [], []
        for s in range(0, T, 60):
            e = min(s + 60, T)
            b = e - s
            pb = {k: torch.full((b,), v, device=device, dtype=dtype) for k, v in render_pheno.items()}
            oc = anny_native(pose_parameters=pose_final[s:e], phenotype_kwargs=pb, pose_parameterization="local-bone")
            out_verts_list.append(oc["vertices"].detach().cpu().numpy())
            out_j_list.append(oc["bone_poses"][:, :, :3, 3].detach().cpu().numpy())

        anny_verts = np.concatenate(out_verts_list, axis=0).astype(np.float32)
        J104_np = np.concatenate(out_j_list, axis=0).astype(np.float32)
        R_root_np = R_3d_final[:, 0].detach().cpu().numpy().astype(np.float32)

    # Final millimeter floor micro-grounding + camera sync
    native_min_z = anny_verts[:, :, 2].min(axis=1)
    floor_off = float(np.percentile(native_min_z, 10.0))
    anny_verts[:, :, 2] -= floor_off
    J104_np[:, :, 2] -= floor_off
    dip = np.minimum(0.0, anny_verts[:, :, 2].min(axis=1))
    lift = np.zeros((T,), dtype=np.float32)
    if dip.min() < -0.002:
        lift = (-dip).astype(np.float32)
        anny_verts[:, :, 2] += lift[:, None]
        J104_np[:, :, 2] += lift[:, None]

    z_sync = np.stack([np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32), floor_off - lift], axis=-1)
    t_cw_final_np = t_cw_opt_np + np.einsum("tab,tb->ta", R_cw_sm_np, z_sync)
    C_bl_anim, R_bl_anim = extrinsics_to_blender_camera(R_cw_sm_np, t_cw_final_np)

    raw_faces = (
        anny_native.faces.detach().cpu().numpy()
        if hasattr(anny_native.faces, "detach")
        else np.asarray(anny_native.faces)
    )
    tri_faces = triangulate_faces(raw_faces)

    if args.output_overlay:
        anny_bones_draw = [
            (0, 2), (2, 4), (4, 6), (6, 9),
            (0, 22), (22, 24), (24, 26), (26, 29),
            (0, 43), (43, 45), (45, 98), (98, 101),
            (45, 48), (48, 50), (50, 52),
            (45, 74), (74, 76), (76, 78),
        ]
        diag_frames = [int(x) for x in np.linspace(0, T - 1, 12)]
        tiles = []
        for fi in diag_frames:
            img = frames_bgr[fi].copy()
            for _, ci, _ in ANNY_BODY_2D_MAP:
                if kpts_w[fi, ci] > 0.2:
                    cv2.circle(img, (int(round(kpts_2d_clean[fi, ci, 0])), int(round(kpts_2d_clean[fi, ci, 1]))), 5, (255, 255, 0), 2)
            j_cam = (J104_np[fi] @ R_cw_sm_np[fi].T) + t_cw_final_np[fi][None, :]
            uv = j_cam @ K_np.T
            uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)
            for a, b in anny_bones_draw:
                pa = (int(round(uv[a, 0])), int(round(uv[a, 1])))
                pb = (int(round(uv[b, 0])), int(round(uv[b, 1])))
                col = (0, 0, 255) if a in (74, 76, 78) or b in (74, 76, 78) else (0, 255, 0)
                cv2.line(img, pa, pb, col, 3, cv2.LINE_AA)
            tips_cam = (anny_verts[fi, tip_vids] @ R_cw_sm_np[fi].T) + t_cw_final_np[fi][None, :]
            uv_tp = tips_cam @ K_np.T
            uv_tp = uv_tp[:, :2] / np.maximum(uv_tp[:, 2:3], 1e-4)
            for pt in uv_tp:
                cv2.circle(img, (int(round(pt[0])), int(round(pt[1]))), 4, (255, 0, 255), -1)
            cv2.putText(img, f"f={fi:03d} v5-free", (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (320, int(320 * H_vid / W_vid))))
        os.makedirs(os.path.dirname(os.path.abspath(args.output_overlay)), exist_ok=True)
        cv2.imwrite(args.output_overlay, np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:12])]))

    min_z_f = anny_verts[:, :, 2].min(axis=1)
    float_gt_3cm = int((min_z_f > 0.03).sum())
    pen_lt_m05cm = int((min_z_f < -0.005).sum())
    v_d2_anny = np.linalg.norm(np.diff(anny_verts, n=2, axis=0), axis=-1) * 1000.0
    j_d2_w = np.linalg.norm(np.diff(J104_np, n=2, axis=0), axis=-1) * 1000.0

    spine_vec = J104_np[:, 98] - J104_np[:, 0]
    # In native ANNY rest pose, character faces -Y; root local -Y in world is -R_root_np[:, :2, 1]
    pelvis_fwd_xy = -R_root_np[:, :2, 1].copy()
    pelvis_fwd_xy /= np.maximum(np.linalg.norm(pelvis_fwd_xy, axis=-1, keepdims=True), 1e-6)
    sagittal_proj = np.sum(spine_vec[:, :2] * pelvis_fwd_xy, axis=-1)
    lean_deg = np.degrees(np.arctan2(sagittal_proj, np.maximum(spine_vec[:, 2], 1e-4)))

    palm_L_f = 0.5 * (J104_np[:, 52] + J104_np[:, 61])
    palm_R_f = 0.5 * (J104_np[:, 78] + J104_np[:, 87])
    g_inter_active = g_inter_np > 0.5
    hand_contact_frames = int(g_inter_active.sum())
    hand_contact_dist_cm: Optional[float] = (
        float(np.linalg.norm(palm_L_f[g_inter_active] - palm_R_f[g_inter_active], axis=-1).mean() * 100.0)
        if hand_contact_frames > 0
        else None
    )

    qa_summary = {
        "backend": "v5-free (100% MIT/Apache-2.0, Zero-SMPL, Zero-GVHMR)",
        "n_frames": int(T),
        "fps": float(fps),
        "preset": args.preset,
        "focal_px": round(f_px, 1),
        "camera_pitch_deg": round(pitch_deg, 2),
        "float_gt_3cm_frames": float_gt_3cm,
        "min_z_max_cm": float(min_z_f.max() * 100.0),
        "min_z_min_cm": float(min_z_f.min() * 100.0),
        "pen_lt_m05cm_frames": pen_lt_m05cm,
        "l_wri_d2_max_mm": float(j_d2_w[:, 52].max()),
        "r_wri_d2_max_mm": float(j_d2_w[:, 78].max()),
        "l_ank_d2_max_mm": float(j_d2_w[:, 6].max()),
        "r_ank_d2_max_mm": float(j_d2_w[:, 26].max()),
        "anny_v_d2_mean_mm": float(v_d2_anny.mean()),
        "anny_v_d2_max_mm": float(v_d2_anny.max()),
        "spine_lean_mean_deg": float(lean_deg.mean()),
        "spine_lean_abs_mean_deg": float(np.abs(lean_deg).mean()),
        "hand_contact_frames": hand_contact_frames,
        "hand_contact_palm_dist_cm": hand_contact_dist_cm,
    }

    print("\n================ [QA ACCEPTANCE GATES v5-FREE (100% Apache-2.0/MIT)] ================", flush=True)
    print(f"  1. Foot float >3cm frames : {float_gt_3cm:3d} / {T}  (max={min_z_f.max()*100:+.2f}cm)", flush=True)
    print(f"  2. Foot pen <-0.5cm frames: {pen_lt_m05cm:3d} / {T}  (min={min_z_f.min()*100:+.2f}cm)", flush=True)
    print(f"  3. Wrist d2 max           : L={j_d2_w[:,52].max():.1f}, R={j_d2_w[:,78].max():.1f} mm/f^2", flush=True)
    print(f"  4. ANNY verts d2 mean     : {v_d2_anny.mean():.2f} mm/f^2 (max={v_d2_anny.max():.1f})", flush=True)
    print(f"  5. Sagittal spine lean    : mean={lean_deg.mean():+.2f} deg (|mean|={np.abs(lean_deg).mean():.2f} deg)", flush=True)
    if hand_contact_dist_cm is not None:
        print(f"  6. Hand contact palm dist : {hand_contact_dist_cm:.2f} cm ({hand_contact_frames} active frames)", flush=True)

    if args.output_qa:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_qa)), exist_ok=True)
        with open(args.output_qa, "w") as jf:
            json.dump(qa_summary, jf, indent=2)

    meta = {
        "model": "NAVER ANNY v0.6+ (100% Apache-2.0 Native Rig, Zero-SMPL / Zero-GVHMR)",
        "commercial_free": True,
        "licenses": {
            "motionlock_code": "MIT",
            "anny_body_mesh": "Apache-2.0 (NAVER Corp.)",
            "rtmpose_2d": "Apache-2.0 (OpenMMLab / rtmlib)",
            "mediapipe_3d": "Apache-2.0 (Google MediaPipe)",
        },
        "preset": args.preset,
        "phenotype": render_pheno,
        "fps": fps,
        "fx_px": f_px,
        "fy_px": f_px,
        "src_w": W_vid,
        "src_h": H_vid,
        "qa": qa_summary,
    }
    export_payload = {
        "verts": anny_verts,
        "faces": tri_faces,
        "root_traj": J104_np[:, 0, :].astype(np.float32),
        "cam_loc_anim": C_bl_anim,
        "cam_rot_anim": R_bl_anim,
        "fps": np.array([fps], dtype=np.float32),
        "cam_intrinsics": np.array([f_px, f_px, W_vid, H_vid], dtype=np.float32),
        "meta_json": np.array([json.dumps(meta)]),
    }
    validate_apache2_anny_export_payload(export_payload)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_npz)), exist_ok=True)
    np.savez_compressed(args.output_npz, **export_payload)
    print(f"[ANNY-Free] Saved 100% commercial-free {args.output_npz}: verts={anny_verts.shape}, faces={tri_faces.shape}", flush=True)

    del anny_native, pose_final
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.skip_blender:
        print(f"\n[DONE v5-free (--skip-blender)] Elapsed = {time.time() - t0_all:.1f}s -> {args.output_npz}", flush=True)
        return

    # -----------------------------------------------------------------------
    # Stage 3: Headless Blender 4.2.10 Cycles GPU Studio Render
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 3/3] Blender 4.2 Cycles GPU Sculptural Studio Render =================", flush=True)
    blender_bin = os.environ.get("BLENDER_BIN", "/content/blender-4.2.10-linux-x64/blender")
    if not os.path.isfile(blender_bin):
        run_cmd(
            "curl -fSL --retry 3 https://download.blender.org/release/Blender4.2/blender-4.2.10-linux-x64.tar.xz -o /content/blender.tar.xz "
            "&& tar -xf /content/blender.tar.xz -C /content && rm -f /content/blender.tar.xz",
            "install-blender-4.2",
        )

    script_dir = _SCRIPT_DIR
    blender_py = next(
        (
            p
            for p in [
                os.path.join(script_dir, "blender_studio_anny.py"),
                "/content/blender_studio_anny.py",
            ]
            if os.path.isfile(p)
        ),
        "",
    )
    if not blender_py:
        raise FileNotFoundError("Could not locate blender_studio_anny.py")

    out_frames = "/content/frames_v5_free"
    shutil.rmtree(out_frames, ignore_errors=True)
    os.makedirs(out_frames, exist_ok=True)
    b_env = os.environ.copy()
    b_env.update(
        {
            "SMPL_NPZ": args.output_npz,
            "OUT_DIR": out_frames,
            "RES_W": str(res_w),
            "RES_H": str(res_h),
            "FPS": str(int(round(fps))),
            "RENDER_SAMPLES": str(args.render_samples),
            "SUBSURF_LEVELS": str(args.subsurf_levels),
            "CAM_MODE": args.cam_mode,
            "USE_MOTION_BLUR": "0",
            "CYCLES_BACKEND": "CUDA",
        }
    )
    run_cmd(f"{blender_bin} --background --python-exit-code 1 --python {blender_py}", "blender-cycles-render-v5-free", env=b_env)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_mp4)), exist_ok=True)
    run_cmd(
        f"ffmpeg -y -v error -framerate {int(round(fps))} -i {out_frames}/frame_%04d.png "
        f"-c:v libx264 -pix_fmt yuv420p -crf 17 -preset medium -movflags +faststart {args.output_mp4}",
        "encode-v5-free-mp4",
    )
    print(f"\n[ALL DONE v5-free] Total elapsed = {time.time() - t0_all:.1f}s -> {args.output_mp4}", flush=True)


if __name__ == "__main__":
    main()
