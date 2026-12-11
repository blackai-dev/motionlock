#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
MotionLock v0.6 (v4) — Monocular Whole-Body + 42-Keypoint Hand 3D Whitebox Pipeline
(100% Apache-2.0 NAVER ANNY Native Mesh Output).

Implements docs/WHITEBOX_V4_MATH.md:
  - Stage 1: RTMPose-WholeBody 133-kpt 2D anchor + adaptive SimCC quantile sigmoid calibration
             + sliding-window off-screen foot gating + 5-frame Hampel MAD outlier rejection
             + zero-phase One-Euro filter.
  - Stage 2: Gravity-aligned world-space full-sequence joint optimization (55 joints + 10 fingertips
             + 6 sole contact points) decoupled from multi-cut zero-roll camera extrinsics, with:
               * Redescending Geman-McClure 2D reprojection kernel
               * SO(3) geodesic Charbonnier angular acceleration prior + FPS-scaled anti-teleport barrier
               * Soft foot contact probability, z>=0 inequality, softmin stance, zero-velocity foot lock
               * Scale-invariant 2D two-hand interaction gate, 3D palm proximity, parallel-palm alignment,
                 11+11+4 sphere SDF anti-penetration, and flexion-decoupled rotation-matrix knee limits.
  - Stage 3: Joint-position- and palm-orientation-invariant 65/35 forearm Swing-Twist split.
  - Stage 4: NAVER ANNY v0.6+ (Apache-2.0, rig='anny', topology='anny', 104 bones, 13,718 verts)
             with projectively invariant height scaling s_h across all 5 semantic presets & custom sliders
             and direct target-phenotype ground-contact optimization.
  - Stage 5: Optional headless Blender 4.2 Cycles GPU studio render (full_body_studio or match_source_anim).

License Note:
  This source file is MIT-licensed. Final exported .npz meshes contain 100% Apache-2.0 NAVER ANNY
  geometry and camera trajectories (zero SMPL-X/MANO topology, vertices, or parameters).
  Runtime stages that load user-supplied GVHMR / MPI SMPL-X weights remain subject to their
  respective upstream non-commercial research licenses unless commercial upstream licenses are held.
"""

import argparse
import gc
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colab_convert_anny import (  # noqa: E402
    PHENOTYPE_KEYS,
    PRESETS,
    resolve_phenotypes,
    triangulate_faces,
)

# Verified SMPL-X -> COCO-WholeBody (133-kpt) index tables (docs/WHITEBOX_V4_MATH.md §2)
SOLE_VERTS = [8915, 5805, 5831, 8703, 8499, 8525]  # L_heel, L_big_toe, L_small_toe, R_heel, R_big_toe, R_small_toe
SOLE_PARENTS = [7, 10, 10, 8, 11, 11]
SOLE_COCO = [19, 17, 18, 22, 20, 21]

TIP_VERTS = [5361, 4933, 5058, 5169, 5286, 8095, 7669, 7794, 7905, 8022]
TIP_DIPS = [39, 27, 30, 36, 33, 54, 42, 45, 51, 48]
TIP_COCO = [95, 99, 103, 107, 111, 116, 120, 124, 128, 132]

HAND_J_SMPLX = [
    20,          # 91 L_wrist
    37, 38, 39,  # 92,93,94 L_thumb
    25, 26, 27,  # 96,97,98 L_index
    28, 29, 30,  # 100,101,102 L_middle
    34, 35, 36,  # 104,105,106 L_ring
    31, 32, 33,  # 108,109,110 L_pinky
    21,          # 112 R_wrist
    52, 53, 54,  # 113,114,115 R_thumb
    40, 41, 42,  # 117,118,119 R_index
    43, 44, 45,  # 121,122,123 R_middle
    49, 50, 51,  # 125,126,127 R_ring
    46, 47, 48,  # 129,130,131 R_pinky
]
HAND_J_COCO = [
    91, 92, 93, 94, 96, 97, 98, 100, 101, 102, 104, 105, 106, 108, 109, 110,
    112, 113, 114, 115, 117, 118, 119, 121, 122, 123, 125, 126, 127, 129, 130, 131,
]
HAND_J_IS_DISTAL_LIST = [
    0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1,
    0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1,
]

FORBIDDEN_EXPORT_KEYS = {
    "betas",
    "body_pose",
    "global_orient",
    "hand_pose",
    "left_hand_pose",
    "right_hand_pose",
    "smpl_verts",
    "smplx_verts",
    "mano_pose",
}


# ---------------------------------------------------------------------------
# Pure-NumPy Mathematical & Signal-Processing Core (Zero GPU/Torch/SciPy Deps)
# ---------------------------------------------------------------------------
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def medfilt_1d_np(x: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Pure-NumPy 1D sliding median filter with edge-value padding (odd kernel_size)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    if n == 0 or kernel_size <= 1:
        return arr.copy()
    k = int(kernel_size) if int(kernel_size) % 2 == 1 else int(kernel_size) + 1
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=-1)


def savgol_1d_np(x: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
    """Pure-NumPy 1D Savitzky-Golay polynomial least-squares smoother (zero SciPy dependency)."""
    arr = np.asarray(x, dtype=np.float64)
    n = arr.shape[0]
    if n <= 3:
        return arr.copy()
    w = min(int(window_length), n if n % 2 == 1 else n - 1)
    if w % 2 == 0:
        w -= 1
    if w <= polyorder or w < 3:
        return arr.copy()
    half = w // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    vander = np.vander(grid, N=polyorder + 1, increasing=True)  # (w, p+1)
    pinv = np.linalg.pinv(vander)  # (p+1, w)
    # Interior convolution kernel = row 0 (evaluation at grid=0)
    coeffs_mid = pinv[0]
    padded = np.pad(arr, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, w)
    out = windows @ coeffs_mid
    # Exact polynomial boundary fits on first & last `half` samples
    y_left = vander @ (pinv @ arr[:w])
    y_right = vander @ (pinv @ arr[-w:])
    out[:half] = y_left[:half]
    out[-half:] = y_right[-half:]
    return out


def rotvec_to_rotmat_np(rv: np.ndarray) -> np.ndarray:
    """Pure-NumPy vectorized Rodrigues rotation vector (..., 3) -> matrix (..., 3, 3)."""
    arr = np.asarray(rv, dtype=np.float64)
    orig_shape = arr.shape[:-1]
    flat = arr.reshape(-1, 3)
    theta = np.linalg.norm(flat, axis=-1, keepdims=True)
    small = theta < 1e-8
    axis = flat / np.where(small, 1.0, theta)
    kx, ky, kz = axis[:, 0], axis[:, 1], axis[:, 2]
    z = np.zeros_like(kx)
    K = np.stack([z, -kz, ky, kz, z, -kx, -ky, kx, z], axis=-1).reshape(-1, 3, 3)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (flat.shape[0], 3, 3)).copy()
    s = np.sin(theta)[:, :, None]
    c = np.cos(theta)[:, :, None]
    R = eye + s * K + (1.0 - c) * (K @ K)
    R[small[:, 0]] = np.eye(3, dtype=np.float64)
    return R.reshape(*orig_shape, 3, 3)


def rotmat_to_unitquat_xyzw_np(R: np.ndarray) -> np.ndarray:
    """Pure-NumPy rotation matrix (..., 3, 3) -> unit quaternion [x, y, z, w] with w >= 0."""
    M = np.asarray(R, dtype=np.float64)
    orig_shape = M.shape[:-2]
    m = M.reshape(-1, 3, 3)
    n = m.shape[0]
    q = np.zeros((n, 4), dtype=np.float64)
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]

    c0 = tr > 0.0
    if np.any(c0):
        s = np.sqrt(tr[c0] + 1.0) * 2.0
        q[c0, 3] = 0.25 * s
        q[c0, 0] = (m[c0, 2, 1] - m[c0, 1, 2]) / s
        q[c0, 1] = (m[c0, 0, 2] - m[c0, 2, 0]) / s
        q[c0, 2] = (m[c0, 1, 0] - m[c0, 0, 1]) / s

    c1 = (~c0) & (m[:, 0, 0] > m[:, 1, 1]) & (m[:, 0, 0] > m[:, 2, 2])
    if np.any(c1):
        s = np.sqrt(1.0 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2]) * 2.0
        q[c1, 3] = (m[c1, 2, 1] - m[c1, 1, 2]) / s
        q[c1, 0] = 0.25 * s
        q[c1, 1] = (m[c1, 0, 1] + m[c1, 1, 0]) / s
        q[c1, 2] = (m[c1, 0, 2] + m[c1, 2, 0]) / s

    c2 = (~c0) & (~c1) & (m[:, 1, 1] > m[:, 2, 2])
    if np.any(c2):
        s = np.sqrt(1.0 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2]) * 2.0
        q[c2, 3] = (m[c2, 0, 2] - m[c2, 2, 0]) / s
        q[c2, 0] = (m[c2, 0, 1] + m[c2, 1, 0]) / s
        q[c2, 1] = 0.25 * s
        q[c2, 2] = (m[c2, 1, 2] + m[c2, 2, 1]) / s

    c3 = (~c0) & (~c1) & (~c2)
    if np.any(c3):
        s = np.sqrt(1.0 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1]) * 2.0
        q[c3, 3] = (m[c3, 1, 0] - m[c3, 0, 1]) / s
        q[c3, 0] = (m[c3, 0, 2] + m[c3, 2, 0]) / s
        q[c3, 1] = (m[c3, 1, 2] + m[c3, 2, 1]) / s
        q[c3, 2] = 0.25 * s

    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    sign = np.where(q[:, 3:4] < 0.0, -1.0, 1.0)
    q *= sign
    return q.reshape(*orig_shape, 4)


def decompose_forearm_swing_twist_np(
    R_elb: np.ndarray,
    R_wri: np.ndarray,
    u_axis: np.ndarray,
    alpha: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure-NumPy 65/35 forearm pronation/supination Swing-Twist split (§5.1):
      R_elb_new = R_elb @ R_part,  R_wri_new = R_part^T @ R_wri
    Leaves wrist 3D position and global palm/finger orientations 100% invariant.
    """
    u = np.asarray(u_axis, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    q = rotmat_to_unitquat_xyzw_np(R_wri)  # (..., 4) xyzw with w >= 0
    q_xyz = q[..., :3]
    q_w = q[..., 3:4]
    proj = np.sum(q_xyz * u, axis=-1, keepdims=True) * u
    q_twist = np.concatenate([proj, q_w], axis=-1)
    q_twist /= np.maximum(np.linalg.norm(q_twist, axis=-1, keepdims=True), 1e-12)
    sin_half = np.sum(q_twist[..., :3] * u, axis=-1)
    cos_half = np.clip(q_twist[..., 3], -1.0, 1.0)
    theta_twist = 2.0 * np.arctan2(sin_half, cos_half)
    rv_part = (alpha * theta_twist)[..., None] * u
    R_part = rotvec_to_rotmat_np(rv_part)
    R_elb_new = np.einsum("...ab,...bc->...ac", R_elb, R_part)
    R_wri_new = np.einsum("...ba,...bc->...ac", R_part, R_wri)
    return R_elb_new.astype(R_elb.dtype), R_wri_new.astype(R_wri.dtype)


def cervical_anatomy_barrier_loss(R_neck, R_head):
    """
    Anatomical cervical-spine (neck + head) ROM barrier in SMPL-X local bone frame
    (+X = left, +Y = up, +Z = forward). Works on PyTorch tensors of shape (..., 3, 3).

    Prevents:
      - Chin buried into chest (excessive forward pitch > ~22 deg relative to upper chest)
      - Head flung backward past physiological extension (> ~32 deg)
      - Exorcist axial yaw (> ~58 deg total relative to upper chest)
      - Extreme lateral roll (> ~27 deg) or split-joint twisting where neck and head
        oppose or stack past human limits.
    """
    import torch
    import torch.nn.functional as F

    R_nh = torch.matmul(R_neck, R_head)
    # 1. Total neck+head forward pitch (chin down: R_nh[..., 2, 1] > +sin(22°)=0.375, R_nh[..., 1, 2] < -0.375)
    #    and backward extension (look up: R_nh[..., 2, 1] < -sin(32°)=-0.530, R_nh[..., 1, 2] > +0.530)
    p_fwd = F.relu(R_nh[..., 2, 1] - 0.37) ** 2 + F.relu(-0.37 - R_nh[..., 1, 2]) ** 2
    p_bwd = F.relu(-0.53 - R_nh[..., 2, 1]) ** 2 + F.relu(R_nh[..., 1, 2] - 0.53) ** 2
    # 2. Lateral roll (ear-to-shoulder: |R_nh[..., 0, 1]| <= sin(27°)=0.454)
    p_roll = F.relu(torch.abs(R_nh[..., 0, 1]) - 0.45) ** 2
    # 3. Head uprightness (prevents combined pitch+roll folding head into torso: R_nh[..., 1, 1] >= cos(34°)=0.83)
    p_up = F.relu(0.83 - R_nh[..., 1, 1]) ** 2
    # 4. Axial yaw bound (total face-forward component R_nh[..., 2, 2] >= cos(58°)=0.53; blocks >58° unnatural turns)
    p_yaw = F.relu(0.52 - R_nh[..., 2, 2]) ** 2
    # 5. Per-joint neck & head individual cone limits (each joint <= ~32° total angle => cos(theta) >= 0.85)
    tr_n = 0.5 * (R_neck[..., 0, 0] + R_neck[..., 1, 1] + R_neck[..., 2, 2] - 1.0)
    tr_h = 0.5 * (R_head[..., 0, 0] + R_head[..., 1, 1] + R_head[..., 2, 2] - 1.0)
    p_each = F.relu(0.85 - tr_n) ** 2 + F.relu(0.85 - tr_h) ** 2
    return (p_fwd + p_bwd + p_roll + p_up + p_yaw + p_each).mean()


def decompose_gvhmr_world_and_extrinsics(
    R_go_gl: np.ndarray,
    tr_gl: np.ndarray,
    R_go_in: np.ndarray,
    tr_in: np.ndarray,
    J0_rest: np.ndarray,
    z_shift_t: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Exact closed-form GVHMR global <-> incam extrinsic decomposition (§1.1-1.2).
    Supports per-frame vertical pre-grounding shift `z_shift_t` (scalar or shape (T,))
    while preserving 100% exact 2D/3D camera projection identity on every frame.
    """
    R_gl = np.asarray(R_go_gl, dtype=np.float64)
    R_in = np.asarray(R_go_in, dtype=np.float64)
    t_gl = np.asarray(tr_gl, dtype=np.float64)
    t_in = np.asarray(tr_in, dtype=np.float64)
    j0 = np.asarray(J0_rest, dtype=np.float64).reshape(3)
    T_len = R_gl.shape[0]

    R_w2c = np.einsum("tab,tcb->tac", R_in, R_gl)
    t_w2c = (j0[None, :] + t_in) - np.einsum("tab,tb->ta", R_w2c, j0[None, :] + t_gl)

    M0 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    cam_look_m0 = np.einsum("ab,tcb,c->ta", M0, R_w2c, np.array([0.0, 0.0, 1.0]))
    v_look = np.median(cam_look_m0[: min(120, T_len)], axis=0)
    psi0 = float(math.atan2(v_look[0], v_look[1]))
    c_psi, s_psi = math.cos(psi0), math.sin(psi0)
    Rz_psi0 = np.array([[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    M_g2w = Rz_psi0 @ M0

    R_go_W = np.einsum("ab,tbc->tac", M_g2w, R_gl)
    tr_W = np.einsum("ab,tb->ta", M_g2w, j0[None, :] + t_gl) - j0[None, :]

    if z_shift_t is None:
        z_arr = np.zeros((T_len,), dtype=np.float64)
    else:
        z_arr = np.broadcast_to(np.asarray(z_shift_t, dtype=np.float64), (T_len,)).copy()

    tr_W[:, 2] -= z_arr
    R_c_from_W = np.einsum("tab,cb->tac", R_w2c, M_g2w)
    z_vec = np.stack([np.zeros(T_len), np.zeros(T_len), z_arr], axis=-1)
    t_c_from_W = t_w2c + np.einsum("tab,tb->ta", R_c_from_W, z_vec)
    return R_go_W, tr_W, R_c_from_W, t_c_from_W, M_g2w, psi0


def extrinsics_to_blender_camera(R_cw: np.ndarray, t_cw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert OpenCV world->camera extrinsics (R_cw, t_cw) to Blender world camera (C_W, R_cam_bl) (§1.3)."""
    C_bl = -np.einsum("tba,tb->ta", R_cw, t_cw).astype(np.float32)
    flip_cv_bl = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    R_bl = np.einsum("tba,bc->tac", R_cw.astype(np.float64), flip_cv_bl).astype(np.float32)
    return C_bl, R_bl


def apply_projective_height_scale(
    verts_w: np.ndarray,
    t_cw: np.ndarray,
    s_h: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale world vertices and camera translation identically by s_h (exact 2D pixel invariance, §6.1)."""
    return (np.asarray(verts_w) * float(s_h)).astype(np.float32), (np.asarray(t_cw) * float(s_h)).astype(np.float32)


def one_euro_1d_forward(
    x: np.ndarray,
    freq: float = 30.0,
    min_cutoff: float = 1.8,
    beta: float = 0.04,
    d_cutoff: float = 1.0,
) -> np.ndarray:
    """Standard One-Euro filter forward pass."""
    T_len = len(x)
    out = np.empty_like(x, dtype=np.float64)
    out[0] = float(x[0])
    dx_prev = 0.0
    te = 1.0 / freq

    def alpha_fn(cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    a_d = alpha_fn(d_cutoff)
    for i in range(1, T_len):
        dx = (float(x[i]) - out[i - 1]) * freq
        dx_hat = a_d * dx + (1.0 - a_d) * dx_prev
        cutoff = min_cutoff + beta * abs(dx_hat)
        a = alpha_fn(cutoff)
        out[i] = a * float(x[i]) + (1.0 - a) * out[i - 1]
        dx_prev = dx_hat
    return out.astype(np.float32)


def zero_phase_one_euro(
    arr_2d: np.ndarray,
    freq: float = 30.0,
    min_cutoff: float = 1.8,
    beta: float = 0.04,
) -> np.ndarray:
    """Zero-phase (forward + backward average) One-Euro filter on (T, D)."""
    res = np.empty_like(arr_2d, dtype=np.float32)
    for d in range(arr_2d.shape[1]):
        fwd = one_euro_1d_forward(arr_2d[:, d], freq=freq, min_cutoff=min_cutoff, beta=beta)
        bwd = one_euro_1d_forward(arr_2d[::-1, d], freq=freq, min_cutoff=min_cutoff, beta=beta)[::-1]
        res[:, d] = 0.5 * (fwd + bwd)
    return res


def interp_invalid_2d(pts: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate invalid frames along time for a (T, 2) trajectory."""
    out = pts.copy()
    T_len = len(pts)
    idx_valid = np.where(valid_mask)[0]
    if len(idx_valid) == 0 or len(idx_valid) == T_len:
        return out
    t_all = np.arange(T_len)
    for c in range(2):
        out[:, c] = np.interp(t_all, idx_valid, pts[idx_valid, c])
    return out


def calibrate_and_clean_keypoints_2d(
    kpts_2d_raw: np.ndarray,
    kpts_sc_raw: np.ndarray,
    h_vid: int,
    fps: float = 30.0,
    foot_start_frame_env: str = "auto",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int], float, float]:
    """
    §3.1-3.2 Adaptive SimCC quantile sigmoid calibration + sliding-window off-screen foot gate
    + 5-frame Hampel MAD jump rejection + zero-phase One-Euro filter.
    """
    T_vid = kpts_2d_raw.shape[0]
    S90_body = max(0.5, float(np.percentile(kpts_sc_raw[:, :15], 90.0)))
    S85_hand = max(0.5, float(np.percentile(kpts_sc_raw[:, 91:133], 85.0)))

    kpts_w = np.zeros((T_vid, 133), dtype=np.float32)

    # 1. Body keypoints (0..14)
    sc_b = kpts_sc_raw[:, :15]
    kpts_w[:, :15] = (sc_b > 0.30 * S90_body).astype(np.float32) * sigmoid_np(
        (sc_b - 0.42 * S90_body) / max(1e-4, 0.10 * S90_body)
    )

    # 2. Ankles & Feet (15..22) — sliding-window off-screen guard + high-SimCC foreground occlusion guard
    sc_f = kpts_sc_raw[:, 15:23]
    v_f = kpts_2d_raw[:, 15:23, 1]
    vis_foot_raw = (sc_f > 0.55 * S90_body) & (v_f < 0.96 * float(h_vid))
    if foot_start_frame_env.lower() == "auto":
        # Per-frame 5-frame sliding-window visibility gate: handles half->full, full->half->full, or pure half/full
        frame_has_feet = (vis_foot_raw.sum(axis=1) >= 3).astype(np.float64)
        t_mask_foot = (medfilt_1d_np(frame_has_feet, kernel_size=5) > 0.5).astype(np.float32)[:, None]
    else:
        foot_start = max(0, int(foot_start_frame_env))
        t_mask_foot = (np.arange(T_vid)[:, None] >= foot_start).astype(np.float32)

    kpts_w[:, 15:23] = (
        t_mask_foot
        * vis_foot_raw.astype(np.float32)
        * sigmoid_np((sc_f - 0.62 * S90_body) / max(1e-4, 0.08 * S90_body))
    )

    # 3. Hands 42 keypoints (91..132)
    sc_h = kpts_sc_raw[:, 91:133]
    kpts_w[:, 91:133] = (sc_h > 0.28 * S85_hand).astype(np.float32) * sigmoid_np(
        (sc_h - 0.42 * S85_hand) / max(1e-4, 0.12 * S85_hand)
    )

    # 4. Hampel 5-frame median outlier rejection + zero-phase One-Euro
    kpts_2d_clean = kpts_2d_raw.astype(np.float32, copy=True)
    gated_counts = {"body": 0, "foot": 0, "hand": 0}

    def _hampel_group(j_indices: Sequence[int], tau_min: float, group_name: str, local_ref_idx: Optional[int] = None):
        for j in j_indices:
            pts_j = kpts_2d_clean[:, j, :].copy()
            sig = pts_j - kpts_2d_clean[:, local_ref_idx, :] if local_ref_idx is not None else pts_j
            med_x = medfilt_1d_np(sig[:, 0], kernel_size=5)
            med_y = medfilt_1d_np(sig[:, 1], kernel_size=5)
            res = np.sqrt((sig[:, 0] - med_x) ** 2 + (sig[:, 1] - med_y) ** 2)
            valid_cur = kpts_w[:, j] > 0.05
            mad_src = res[valid_cur] if valid_cur.sum() >= 5 else res
            mad = 1.4826 * float(np.median(mad_src))
            thresh = max(tau_min, 3.5 * mad)
            outliers = (res > thresh) & valid_cur
            n_out = int(outliers.sum())
            gated_counts[group_name] += n_out
            if n_out > 0:
                kpts_w[outliers, j] = 0.0
            valid_after = kpts_w[:, j] > 0.05
            pts_interp = interp_invalid_2d(kpts_2d_clean[:, j, :], valid_after)
            kpts_2d_clean[:, j, :] = zero_phase_one_euro(pts_interp, freq=fps, min_cutoff=1.8, beta=0.04)

    _hampel_group(range(0, 15), tau_min=38.0, group_name="body")
    _hampel_group(range(15, 23), tau_min=38.0, group_name="foot")
    _hampel_group([91, 112], tau_min=38.0, group_name="hand")
    _hampel_group(range(92, 112), tau_min=24.0, group_name="hand", local_ref_idx=91)
    _hampel_group(range(113, 133), tau_min=24.0, group_name="hand", local_ref_idx=112)

    return kpts_2d_clean, kpts_w, gated_counts, S90_body, S85_hand


def detect_camera_cuts(t_cw: np.ndarray, cut_env: str = "auto", min_gap: int = 15) -> List[Tuple[int, int]]:
    """Detect zero, one, or multiple shot-cut / zoom-jump windows in camera translation."""
    T_len = len(t_cw)
    if cut_env.lower() == "none" or T_len < 25:
        return []
    if ":" in cut_env:
        wins = []
        for tok in cut_env.split(","):
            a, b = tok.strip().split(":", 1)
            ca, cb = max(0, int(a)), min(T_len - 1, int(b))
            if cb > ca:
                wins.append((ca, cb))
        return sorted(wins)

    dt = np.linalg.norm(np.diff(t_cw, axis=0), axis=-1)
    candidates = np.where(dt > 0.30)[0]
    cuts: List[Tuple[int, int]] = []
    last_peak = -999
    for idx in sorted(candidates, key=lambda i: float(dt[i]), reverse=True):
        if idx < 8 or idx > T_len - 9:
            continue
        if all(abs(int(idx) - prev_p) >= min_gap for prev_p in ([last_peak] + [c[0] + 2 for c in cuts])):
            cuts.append((max(0, int(idx) - 2), min(T_len - 1, int(idx) + 3)))
            last_peak = int(idx)
    return sorted(cuts)


def smooth_camera_extrinsics(
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    cut_windows: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Piecewise Savitzky-Golay camera smoothing + Hermite cut bridges + zero-roll horizon lock."""
    T_len = len(t_cw)
    cuts = sorted(cut_windows) if cut_windows else []
    t_sm = t_cw.astype(np.float64, copy=True)

    segs: List[Tuple[int, int]] = []
    cur_s = 0
    for ca, cb in cuts:
        if ca + 1 > cur_s:
            segs.append((cur_s, ca + 1))
        cur_s = cb
    if cur_s < T_len:
        segs.append((cur_s, T_len))

    for s, e in segs:
        if e - s >= 11:
            for c in range(3):
                m = medfilt_1d_np(t_cw[s:e, c], kernel_size=5)
                t_sm[s:e, c] = savgol_1d_np(m, window_length=11, polyorder=3)

    for ca, cb in cuts:
        if cb > ca:
            p0 = t_sm[ca]
            p1 = t_sm[cb]
            v0 = (t_sm[ca] - t_sm[max(0, ca - 1)]) * (cb - ca)
            v1 = (t_sm[min(T_len - 1, cb + 1)] - t_sm[cb]) * (cb - ca)
            for k in range(ca + 1, cb):
                u = float(k - ca) / float(cb - ca)
                h00 = 2 * u**3 - 3 * u**2 + 1
                h10 = u**3 - 2 * u**2 + u
                h01 = -2 * u**3 + 3 * u**2
                h11 = u**3 - u**2
                t_sm[k] = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1

    fwd = np.einsum("tba,b->ta", R_cw.astype(np.float64), np.array([0.0, 0.0, 1.0]))
    fwd_sm = fwd.copy()
    for s, e in segs:
        if e - s >= 21:
            for c in range(3):
                fwd_sm[s:e, c] = savgol_1d_np(medfilt_1d_np(fwd[s:e, c], 5), window_length=21, polyorder=2)
    for ca, cb in cuts:
        if cb > ca:
            for k in range(ca + 1, cb):
                u = float(k - ca) / float(cb - ca)
                fwd_sm[k] = (1.0 - u) * fwd_sm[ca] + u * fwd_sm[cb]
    fwd_sm /= np.maximum(np.linalg.norm(fwd_sm, axis=1, keepdims=True), 1e-8)

    w_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)[None, :]
    right = np.cross(fwd_sm, w_up)
    right /= np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-8)
    down = np.cross(fwd_sm, right)
    down /= np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-8)
    R_sm = np.stack([right, down, fwd_sm], axis=1)
    return R_sm.astype(np.float32), t_sm.astype(np.float32)


def resolve_render_resolution(res_w_env: str, res_h_env: str, w_vid: int, h_vid: int, max_dim: int = 1280) -> Tuple[int, int]:
    """Auto-match input video aspect ratio when RES_W/RES_H are 'auto', capped cleanly to max_dim (even pixels)."""
    if res_w_env.lower() != "auto" and res_h_env.lower() != "auto":
        return int(res_w_env), int(res_h_env)
    scale = min(1.0, float(max_dim) / float(max(w_vid, h_vid, 1)))
    rw = max(2, int(round(w_vid * scale / 2.0)) * 2)
    rh = max(2, int(round(h_vid * scale / 2.0)) * 2)
    return rw, rh


def validate_apache2_anny_export_payload(payload: Dict[str, np.ndarray]) -> None:
    """Fail-closed contract guard guaranteeing 100% Apache-2.0 ANNY geometry and zero SMPL-X/MANO leakage."""
    leaked = FORBIDDEN_EXPORT_KEYS.intersection(payload.keys())
    if leaked:
        raise ValueError(f"Export license guard failed: forbidden SMPL/MANO keys present: {sorted(leaked)}")
    verts = payload.get("verts")
    faces = payload.get("faces")
    if verts is None or faces is None:
        raise ValueError("Export payload missing required 'verts' or 'faces'")
    if verts.ndim != 3 or verts.shape[1] != 13718 or verts.shape[2] != 3:
        raise ValueError(f"Expected native ANNY (T, 13718, 3) vertices, got {verts.shape}")
    if faces.ndim != 2 or faces.shape != (27420, 3):
        raise ValueError(f"Expected native ANNY (27420, 3) triangle faces, got {faces.shape}")


# ---------------------------------------------------------------------------
# Runtime Helpers (Colab / GPU Execution)
# ---------------------------------------------------------------------------
def run_cmd(cmd: str, tag: str, env=None, check: bool = True) -> int:
    print(f"\n>>> [{tag}] {cmd}", flush=True)
    ts = time.time()
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print(f"<<< [{tag}] exit={p.returncode} elapsed={time.time() - ts:.1f}s", flush=True)
    if check and p.returncode != 0:
        sys.exit(p.returncode)
    return p.returncode


def reassemble_chunks(pattern: str, dst: str) -> None:
    if os.path.exists(dst):
        return
    parts = sorted(glob.glob(pattern))
    if parts:
        print(f"[Setup] Reassembling {len(parts)} parts -> {dst}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        with open(dst, "wb") as out_f:
            for pt in parts:
                with open(pt, "rb") as in_f:
                    out_f.write(in_f.read())


def locate_smplx_bridge_model(explicit_path: str = "") -> str:
    """Locate user-supplied SMPL-X bridge .npz (prefers SMPLX_NEUTRAL.npz for gender neutrality)."""
    reassemble_chunks("/content/smplx_neutral.part.*", "/content/SMPLX_NEUTRAL.npz")
    reassemble_chunks("/content/smplx_female.part.*", "/content/SMPLX_FEMALE.npz")
    candidates = [
        explicit_path,
        os.environ.get("SMPLX_MODEL", ""),
        os.environ.get("SMPLX_NEUTRAL", ""),
        "/content/SMPLX_NEUTRAL.npz",
        "/content/drive/MyDrive/motionlock/SMPLX_NEUTRAL.npz",
        "/content/SMPLX_FEMALE.npz",
        "/content/drive/MyDrive/motionlock/SMPLX_FEMALE.npz",
        "/content/SMPLX_MALE.npz",
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError(
        "Missing user-supplied SMPL-X model (.npz). Upload SMPLX_NEUTRAL.npz to /content/ or "
        "/content/drive/MyDrive/motionlock/SMPLX_NEUTRAL.npz (register free at https://smpl-x.is.tue.mpg.de/)."
    )


def ensure_v4_runtime_deps() -> None:
    missing = []
    for mod, pkg in [
        ("anny", "anny>=0.6.0"),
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
        run_cmd(f"{sys.executable} -m pip install -q {quoted}", "install-v4-deps")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MotionLock v0.6 (v4) Monocular Whole-Body + 42-kpt Hand 3D Whitebox Pipeline (Apache-2.0 ANNY)."
    )
    p.add_argument("--input", default=os.environ.get("INPUT_VIDEO", "/content/input_30fps.mp4"))
    p.add_argument("--gvhmr-pt", default=os.environ.get("GVHMR_PT", "/content/hmr4d_results.pt"))
    p.add_argument("--smplx-model", default=os.environ.get("SMPLX_MODEL", ""))
    p.add_argument("--rtmpose-cache", default=os.environ.get("RTMPOSE_CACHE", "/content/v4_rtmpose_2d.npz"))
    p.add_argument("--output-npz", default=os.environ.get("OUT_NPZ", "/content/motionlock_v4_anny.npz"))
    p.add_argument("--output-mp4", default=os.environ.get("OUT_MP4", "/content/motionlock_v4_anny.mp4"))
    p.add_argument("--output-qa", default=os.environ.get("OUT_QA_JSON", "/content/v4_qa_summary.json"))
    p.add_argument("--output-overlay", default=os.environ.get("OUT_OVERLAY_PNG", "/content/diag_v4_opt_overlay.png"))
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
        choices=["full_body_studio", "three_quarter_studio", "match_source_anim"],
        help="full_body_studio = full-body Z=0 floor view; three_quarter_studio = native 3/4 portrait; match_source_anim = 1:1 animated source camera match",
    )
    p.add_argument("--foot-start-frame", default=os.environ.get("FOOT_START_FRAME", "auto"))
    p.add_argument("--camera-cut-window", default=os.environ.get("CAMERA_CUT_WINDOW", "auto"))
    p.add_argument("--allow-airborne", default=os.environ.get("ALLOW_AIRBORNE", "1"))
    p.add_argument("--static-cam", default=os.environ.get("STATIC_CAM", "1"))
    p.add_argument("--skip-blender", action="store_true", default=os.environ.get("SKIP_BLENDER", "0") == "1")
    p.add_argument("--no-install", action="store_true", help="Skip automatic pip dependency check")
    return p.parse_args()


def main() -> None:
    t0_all = time.time()
    args = parse_args()
    allow_airborne = str(args.allow_airborne).strip().lower() in ("1", "true", "yes")
    fps = float(args.fps)

    run_cmd("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", "gpu-check", check=False)
    smplx_path = locate_smplx_bridge_model(args.smplx_model)

    if not os.path.isfile(args.input):
        print(f"[FATAL] Missing input video: {args.input}", flush=True)
        sys.exit(2)

    # Optional Stage 0b: Auto-run GVHMR if cached .pt is absent
    gvhmr_pt = args.gvhmr_pt
    if not os.path.isfile(gvhmr_pt):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        ext_candidates = [
            os.path.join(script_dir, "colab_extract_gvhmr.py"),
            "/content/motionlock/smpl_3d/colab_extract_gvhmr.py",
            "/content/colab_extract_gvhmr.py",
        ]
        gvhmr_script = next((p for p in ext_candidates if os.path.isfile(p)), "")
        if not gvhmr_script:
            print(f"[FATAL] Missing GVHMR results ({gvhmr_pt}) and colab_extract_gvhmr.py not found.", flush=True)
            sys.exit(2)
        print(f"\n================ [STAGE 0b] Running GVHMR Extraction -> {gvhmr_pt} =================", flush=True)
        g_env = os.environ.copy()
        g_env["INPUT_VIDEO"] = args.input
        g_env["SMPLX_NEUTRAL"] = smplx_path
        g_env["OUT_NPZ"] = "/content/v4_gvhmr_raw_bridge.npz"
        g_env["STATIC_CAM"] = str(args.static_cam)
        g_env["FPS"] = str(int(round(fps)))
        rc_g = run_cmd(f"{sys.executable} {gvhmr_script}", "gvhmr-auto-extract", env=g_env, check=False)
        if os.path.isfile("/content/hmr4d_results.pt"):
            if os.path.abspath("/content/hmr4d_results.pt") != os.path.abspath(gvhmr_pt):
                os.makedirs(os.path.dirname(os.path.abspath(gvhmr_pt)), exist_ok=True)
                shutil.copy2("/content/hmr4d_results.pt", gvhmr_pt)
            print(f"[STAGE 0b] GVHMR ready: {gvhmr_pt} ({os.path.getsize(gvhmr_pt):,} B)", flush=True)
        else:
            print(f"[FATAL] GVHMR failed (rc={rc_g}) and /content/hmr4d_results.pt was not produced.", flush=True)
            sys.exit(rc_g if rc_g != 0 else 2)

    if not args.no_install:
        ensure_v4_runtime_deps()

    import cv2
    import torch
    import torch.nn.functional as F
    import roma
    import anny

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    gpu_lbl = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Env] torch={torch.__version__} device={device} ({gpu_lbl}) smplx_bridge={os.path.basename(smplx_path)}", flush=True)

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
    T_vid = len(frames_bgr)
    H_vid, W_vid = frames_bgr[0].shape[:2]
    res_w, res_h = resolve_render_resolution(str(args.res_w), str(args.res_h), W_vid, H_vid)
    print(f"[Video] Loaded {T_vid} frames @ {W_vid}x{H_vid} (render target={res_w}x{res_h}@{fps:g}fps)", flush=True)

    # -----------------------------------------------------------------------
    # Stage 1: RTMPose-WholeBody 133-kpt + SimCC Calibration + Hampel + 1-Euro
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 1/5] RTMPose-WholeBody + SimCC Calibration & Hampel/One-Euro =================", flush=True)
    t_rtm = time.time()
    if args.rtmpose_cache and os.path.isfile(args.rtmpose_cache):
        print(f"[RTMPose] Loading cached 2D keypoints from {args.rtmpose_cache}", flush=True)
        cached = np.load(args.rtmpose_cache)
        kpts_2d_raw = cached["kpts_2d"].astype(np.float32)
        kpts_sc_raw = cached["kpts_sc"].astype(np.float32)
    else:
        from rtmlib import Wholebody

        try:
            wholebody = Wholebody(
                to_openpose=False,
                mode="performance",
                backend="onnxruntime",
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
        except Exception as e:
            print(f"[RTMPose] CUDA init fallback to CPU ({e})", flush=True)
            wholebody = Wholebody(to_openpose=False, mode="performance", backend="onnxruntime", device="cpu")

        kpts_2d_raw = np.zeros((T_vid, 133, 2), dtype=np.float32)
        kpts_sc_raw = np.zeros((T_vid, 133), dtype=np.float32)
        prev_center = np.array([W_vid * 0.5, H_vid * 0.5], dtype=np.float32)
        for t, bgr in enumerate(frames_bgr):
            pts, scs = wholebody(bgr)
            if pts is not None and len(pts) > 0:
                best_i = 0
                best_metric = -1e9
                for i in range(len(pts)):
                    body_sc = float(np.mean(scs[i, :17]))
                    vis = scs[i, :17] > 1.0
                    c = np.mean(pts[i, :17][vis], axis=0) if vis.any() else np.mean(pts[i, :17], axis=0)
                    dist = float(np.linalg.norm(c - prev_center)) / max(W_vid, H_vid)
                    metric = body_sc - 1.5 * dist
                    if metric > best_metric:
                        best_metric = metric
                        best_i = i
                kpts_2d_raw[t] = pts[best_i]
                kpts_sc_raw[t] = scs[best_i]
                vis = scs[best_i, :17] > 1.2
                if vis.any():
                    prev_center = 0.7 * prev_center + 0.3 * np.mean(pts[best_i, :17][vis], axis=0)
            if (t + 1) % 60 == 0 or (t + 1) == T_vid:
                print(
                    f"[RTMPose] {t + 1}/{T_vid} ({(t + 1) / max(1e-3, time.time() - t_rtm):.1f} fps) | "
                    f"body_sc={kpts_sc_raw[:t + 1, :15].mean():.2f} hand_sc={kpts_sc_raw[:t + 1, 91:133].mean():.2f}",
                    flush=True,
                )
        if args.rtmpose_cache:
            os.makedirs(os.path.dirname(os.path.abspath(args.rtmpose_cache)), exist_ok=True)
            np.savez_compressed(args.rtmpose_cache, kpts_2d=kpts_2d_raw, kpts_sc=kpts_sc_raw)
        del wholebody
        gc.collect()

    kpts_2d_clean, kpts_w, gated_counts, S90_body, S85_hand = calibrate_and_clean_keypoints_2d(
        kpts_2d_raw=kpts_2d_raw,
        kpts_sc_raw=kpts_sc_raw,
        h_vid=H_vid,
        fps=fps,
        foot_start_frame_env=str(args.foot_start_frame),
    )
    print(
        f"[Stage 1] SimCC S90_body={S90_body:.2f}, S85_hand={S85_hand:.2f} | "
        f"Hampel gated={gated_counts} | foot_vis_frames={(kpts_w[:, 15:23].max(axis=1) > 0.1).sum()}/{T_vid}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Stage 2: Gravity-Aligned World-Space Full-Sequence Joint Optimization
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 2/5] Gravity-Aligned World-Space Joint Optimization (Body+Feet+42-kpt Hands) =================", flush=True)
    t_opt = time.time()

    raw_pt = torch.load(gvhmr_pt, map_location="cpu", weights_only=False)
    incam = raw_pt["smpl_params_incam"]
    globp = raw_pt["smpl_params_global"]
    K_full = raw_pt["K_fullimg"].float()

    T = min(T_vid, int(globp["global_orient"].shape[0]))
    K_np = K_full[:T].numpy().astype(np.float32)
    K_t = torch.from_numpy(K_np).to(device=device, dtype=dtype)
    kpts_2d_t = torch.from_numpy(kpts_2d_clean[:T]).to(device=device, dtype=dtype)
    kpts_w_t = torch.from_numpy(kpts_w[:T]).to(device=device, dtype=dtype)

    # Temporary differentiable kinematics bridge ONLY (never exported!)
    smplx_raw = np.load(smplx_path, allow_pickle=True)
    v_template = torch.from_numpy(np.asarray(smplx_raw["v_template"], dtype=np.float32)).to(device)
    shapedirs = torch.from_numpy(np.asarray(smplx_raw["shapedirs"][:, :, :10], dtype=np.float32)).to(device)
    posedirs = torch.from_numpy(np.asarray(smplx_raw["posedirs"], dtype=np.float32).reshape(-1, 486)).to(device)
    J_reg = torch.from_numpy(np.asarray(smplx_raw["J_regressor"], dtype=np.float32)).to(device)
    weights_s = torch.from_numpy(np.asarray(smplx_raw["weights"], dtype=np.float32)).to(device)
    parents = np.asarray(smplx_raw["kintree_table"][0], dtype=np.int64)
    hands_meanl = torch.from_numpy(np.asarray(smplx_raw["hands_meanl"], dtype=np.float32).reshape(45)).to(device)
    hands_meanr = torch.from_numpy(np.asarray(smplx_raw["hands_meanr"], dtype=np.float32).reshape(45)).to(device)
    hands_compl_10 = torch.from_numpy(np.asarray(smplx_raw["hands_componentsl"][:10, :], dtype=np.float32)).to(device)
    hands_compr_10 = torch.from_numpy(np.asarray(smplx_raw["hands_componentsr"][:10, :], dtype=np.float32)).to(device)

    betas_init_np = globp["betas"][:T, :10].float().numpy().mean(axis=0).astype(np.float32)
    betas_scaled = torch.from_numpy(betas_init_np * 0.45).to(device=device, dtype=dtype)
    v_shaped_opt = v_template + torch.einsum("vck,k->vc", shapedirs, betas_scaled)
    J_rest_opt = J_reg @ v_shaped_opt
    J0_rest_np = J_rest_opt[0].detach().cpu().numpy().astype(np.float64)

    dJ_55 = [None] * 55
    for j in range(1, 55):
        p = int(parents[j])
        dJ_55[j] = (J_rest_opt[j] - J_rest_opt[p]).view(1, 3, 1)

    sole_offsets = torch.stack([v_shaped_opt[vid] - J_rest_opt[jp] for vid, jp in zip(SOLE_VERTS, SOLE_PARENTS)], dim=0)
    tip_offsets = torch.stack([v_shaped_opt[vid] - J_rest_opt[jp] for vid, jp in zip(TIP_VERTS, TIP_DIPS)], dim=0)
    # 5-point SMPL-X face landmarks in J15 (head) local frame matching COCO indices [0:nose, 1:L_eye, 2:R_eye, 3:L_ear, 4:R_ear]
    # (SMPL-X neutral template: v9008=nose tip, J23=L_eye, J24=R_eye, v243=L_ear, v989=R_ear)
    face_offsets_5 = torch.stack(
        [
            v_shaped_opt[9008] - J_rest_opt[15],
            J_rest_opt[23] - J_rest_opt[15],
            J_rest_opt[24] - J_rest_opt[15],
            v_shaped_opt[243] - J_rest_opt[15],
            v_shaped_opt[989] - J_rest_opt[15],
        ],
        dim=0,
    )  # (5, 3)

    def fk_world_55(Rg_w, Rb_21, z_L, z_R, tr_w):
        hand_l_rv = (0.22 * hands_meanl[None, :] + z_L @ hands_compl_10).reshape(T, 15, 3)
        hand_r_rv = (0.22 * hands_meanr[None, :] + z_R @ hands_compr_10).reshape(T, 15, 3)
        R_hl = roma.rotvec_to_rotmat(hand_l_rv)
        R_hr = roma.rotvec_to_rotmat(hand_r_rv)
        eye_j = torch.eye(3, device=device, dtype=dtype).view(1, 3, 3).expand(T, 3, 3)

        G_rot = [None] * 55
        G_pos = [None] * 55
        G_rot[0] = Rg_w
        G_pos[0] = J_rest_opt[0].view(1, 3).expand(T, 3)
        for j in range(1, 55):
            p = int(parents[j])
            if 1 <= j <= 21:
                Rj = Rb_21[:, j - 1]
            elif 22 <= j <= 24:
                Rj = eye_j
            elif 25 <= j <= 39:
                Rj = R_hl[:, j - 25]
            else:
                Rj = R_hr[:, j - 40]
            G_rot[j] = G_rot[p] @ Rj
            G_pos[j] = G_pos[p] + (G_rot[p] @ dJ_55[j]).squeeze(-1)

        J55 = torch.stack(G_pos, dim=1) + tr_w[:, None, :]
        sole_6 = torch.stack(
            [G_pos[jp] + (G_rot[jp] @ sole_offsets[i].view(1, 3, 1)).squeeze(-1) + tr_w for i, jp in enumerate(SOLE_PARENTS)],
            dim=1,
        )
        tips_10 = torch.stack(
            [G_pos[jp] + (G_rot[jp] @ tip_offsets[i].view(1, 3, 1)).squeeze(-1) + tr_w for i, jp in enumerate(TIP_DIPS)],
            dim=1,
        )
        face_5 = J55[:, 15:16, :] + torch.einsum("tab,kb->tka", G_rot[15], face_offsets_5)
        return J55, sole_6, tips_10, face_5, R_hl, R_hr

    go_gl_rv = globp["global_orient"][:T].float()
    go_in_rv = incam["global_orient"][:T].float()
    bp_gl_rv = globp["body_pose"][:T, :63].float().reshape(T, 21, 3)
    tr_gl_np = globp["transl"][:T].float().numpy().astype(np.float64)
    tr_in_np = incam["transl"][:T].float().numpy().astype(np.float64)

    R_go_gl = roma.rotvec_to_rotmat(go_gl_rv).numpy().astype(np.float64)
    R_go_in = roma.rotvec_to_rotmat(go_in_rv).numpy().astype(np.float64)

    # First pass (z_shift=0) to evaluate initial world sole height z0 & optional non-airborne drift
    R_go_W_raw, tr_W_raw, _, _, M_g2w, psi0 = decompose_gvhmr_world_and_extrinsics(
        R_go_gl, tr_gl_np, R_go_in, tr_in_np, J0_rest_np, z_shift_t=None
    )
    R_bp_0_t = roma.rotvec_to_rotmat(bp_gl_rv.to(device=device, dtype=dtype))
    z_zero = torch.zeros((T, 10), device=device, dtype=dtype)
    with torch.no_grad():
        J55_0, sole_0, _, _, _, _ = fk_world_55(
            torch.from_numpy(R_go_W_raw.astype(np.float32)).to(device),
            R_bp_0_t,
            z_zero,
            z_zero,
            torch.from_numpy(tr_W_raw.astype(np.float32)).to(device),
        )
        sole_0_np = sole_0.cpu().numpy()

    z0 = float(np.percentile(sole_0_np[:, :, 2].min(axis=1), 5.0))
    excess_z_sm = np.zeros((T,), dtype=np.float64)
    if not allow_airborne:
        excess_z = np.maximum(0.0, (sole_0_np[:, :, 2].min(axis=1) - z0) - 0.015)
        if excess_z.max() > 0.02:
            excess_z_sm = np.maximum(0.0, savgol_1d_np(excess_z, window_length=21, polyorder=2))
            print(f"[FloorInit] Pre-grounded GVHMR Z-drift (max={excess_z_sm.max()*100:.1f}cm) with exact camera sync", flush=True)

    # Second pass with total per-frame z_shift_t = z0 + excess_z_sm so camera extrinsics stay 100% consistent!
    z_total_t = z0 + excess_z_sm
    R_go_W0, tr_W_init_np, R_c_from_W0, t_c_from_W0, _, _ = decompose_gvhmr_world_and_extrinsics(
        R_go_gl, tr_gl_np, R_go_in, tr_in_np, J0_rest_np, z_shift_t=z_total_t
    )
    sole_init_np = sole_0_np.copy()
    sole_init_np[:, :, 2] -= z_total_t[:, None]

    # Verify projection identity across ALL frames (including pre-grounded frames!)
    p_check_cam = np.einsum("tab,tb->ta", R_c_from_W0, sole_init_np[:, 0]) + t_c_from_W0
    R_w2c_chk = np.einsum("tab,tcb->tac", R_go_in, R_go_gl)
    t_w2c_chk = (J0_rest_np[None, :] + tr_in_np) - np.einsum("tab,tb->ta", R_w2c_chk, J0_rest_np[None, :] + tr_gl_np)
    p_check_orig = np.einsum("tab,tb->ta", R_w2c_chk, np.einsum("ba,tb->ta", M_g2w, sole_0_np[:, 0])) + t_w2c_chk
    id_err = float(np.linalg.norm(p_check_cam - p_check_orig, axis=-1).max())
    print(f"[WorldFrame] psi0={math.degrees(psi0):.2f} deg, z0={z0:.4f}m, max_all_frame_identity_err={id_err:.2e}m", flush=True)

    cut_windows = detect_camera_cuts(t_c_from_W0, str(args.camera_cut_window))
    print(f"[CameraSmooth] Detected cut_windows={cut_windows} (env={args.camera_cut_window})", flush=True)
    R_cw_sm_np, t_cw_sm_np = smooth_camera_extrinsics(R_c_from_W0, t_c_from_W0, cut_windows=cut_windows)
    R_cw_t = torch.from_numpy(R_cw_sm_np).to(device=device, dtype=dtype)
    t_cw_base_t = torch.from_numpy(t_cw_sm_np).to(device=device, dtype=dtype)

    # Soft foot contact probabilities (§4.1)
    sole_z0 = sole_init_np[:, :, 2]
    sole_v0 = np.linalg.norm(np.diff(sole_init_np, axis=0, prepend=sole_init_np[:1]), axis=-1)
    c_tk_raw = sigmoid_np((0.035 - sole_z0) / 0.010) * sigmoid_np((0.014 - sole_v0) / 0.004)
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

    # Scale-invariant 2D hand interaction gate (§4.2)
    u_L_palm = 0.5 * (kpts_2d_clean[:T, 91] + kpts_2d_clean[:T, 100])
    u_R_palm = 0.5 * (kpts_2d_clean[:T, 112] + kpts_2d_clean[:T, 121])
    sh_w_2d = np.maximum(np.linalg.norm(kpts_2d_clean[:T, 5] - kpts_2d_clean[:T, 6], axis=-1), 20.0)
    d2d_norm_sm = savgol_1d_np(np.linalg.norm(u_L_palm - u_R_palm, axis=-1) / sh_w_2d, window_length=11, polyorder=3)
    g_inter_np = sigmoid_np((0.44 - d2d_norm_sm) / 0.06).astype(np.float32)
    g_inter_t = torch.from_numpy(g_inter_np).to(device=device, dtype=dtype)
    print(
        f"[Gates] foot_contact_frames={(c_tk_np.max(axis=1) > 0.5).sum()}/{T} | "
        f"airborne_frames={(stance_w_np < 0.5).sum()}/{T} | hand_inter_frames={(g_inter_np > 0.5).sum()}/{T}",
        flush=True,
    )

    # FPS-scaled thresholds so 24fps, 30fps, and 60fps clips share identical physical limits
    s_fps = 30.0 / max(12.0, fps)
    s_fps2 = s_fps * s_fps

    with torch.no_grad():
        J_raw_d2 = torch.linalg.norm(J55_0[2:, :22] - 2.0 * J55_0[1:-1, :22] + J55_0[:-2, :22], dim=-1) * 1000.0
        arm_bad = torch.zeros(T, device=device, dtype=dtype)
        arm_bad[1:-1] = (J_raw_d2[:, [18, 19, 20, 21]].max(dim=-1).values > 45.0 * s_fps2).float()
        arm_bad = F.max_pool1d(arm_bad.view(1, 1, T), kernel_size=7, stride=1, padding=3).view(T)

    R_go_W_init = torch.from_numpy(R_go_W0.astype(np.float32)).to(device)
    go_w_6d = R_go_W_init[:, :, :2].reshape(T, 6).clone().requires_grad_(True)
    bp_6d = R_bp_0_t[:, :, :, :2].reshape(T, 21, 6).clone().requires_grad_(True)
    tr_w_var = torch.from_numpy(tr_W_init_np.astype(np.float32)).to(device).clone().requires_grad_(True)
    z_L_var = torch.zeros((T, 10), device=device, dtype=dtype, requires_grad=True)
    z_R_var = torch.zeros((T, 10), device=device, dtype=dtype, requires_grad=True)
    cam_t_delta = torch.zeros((T, 3), device=device, dtype=dtype, requires_grad=True)

    R_go_ref = R_go_W_init.detach()
    R_bp_ref = R_bp_0_t.detach()

    # Per-frame adaptive leg prior: 0.08 when feet are off-screen/occluded, relaxing to 0.025 when visible
    prior_w_bp = torch.full((T, 21), 0.025, device=device, dtype=dtype)
    foot_vis_t = kpts_w_t[:, 15:23].max(dim=-1).values.clamp(0.0, 1.0)
    leg_prior_t = 0.08 - 0.055 * foot_vis_t
    for leg_j in [0, 1, 3, 4, 6, 7]:
        prior_w_bp[:, leg_j] = leg_prior_t
    for arm_j in [15, 16, 17, 18, 19, 20]:
        prior_w_bp[:, arm_j] = 0.004 * (1.0 - arm_bad)
    # Keep cervical (neck j=12 -> idx 11, head j=15 -> idx 14) and collar (j=13,14 -> idx 12,13)
    # anchored to GVHMR's stable upper-body prior so 2D noise never shrugs shoulders into the jaw or folds the neck.
    prior_w_bp[:, [11, 14]] = 0.045
    prior_w_bp[:, [12, 13]] = 0.055

    cam_d2_gate = torch.ones((T - 2, 1), device=device, dtype=dtype)
    for ca, cb in cut_windows:
        cam_d2_gate[max(0, ca - 2) : min(T - 2, cb + 2), :] = 0.02

    BODY_COCO = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    BODY_SMPL = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5]
    BODY_J_W = torch.tensor([1.2, 1.2, 1.6, 1.6, 2.2, 2.2, 1.0, 1.0, 1.3, 1.3], device=device, dtype=dtype)
    ANK_COCO = [15, 16]
    ANK_SMPL = [7, 8]

    FACE_5_W = torch.tensor([1.0, 1.0, 1.0, 0.8, 0.8], device=device, dtype=dtype)
    obs_face5_xy = kpts_2d_t[:, :5, :]
    obs_face5_w = kpts_w_t[:, :5] * FACE_5_W[None, :]
    # Relative 5-point face supervision activates only when >= 3 facial landmarks are confidently visible
    face5_rel_gate = ((kpts_w_t[:, :5] > 0.35).sum(dim=1) >= 3).float()

    obs_body_xy = kpts_2d_t[:, BODY_COCO, :]
    obs_body_w = kpts_w_t[:, BODY_COCO] * BODY_J_W[None, :]
    obs_ank_xy = kpts_2d_t[:, ANK_COCO, :]
    obs_ank_w = kpts_w_t[:, ANK_COCO] * 1.4
    obs_sole_xy = kpts_2d_t[:, SOLE_COCO, :]
    obs_sole_w = kpts_w_t[:, SOLE_COCO] * 1.1

    obs_hand_j_xy = kpts_2d_t[:, HAND_J_COCO, :]
    hand_is_distal_t = torch.tensor(HAND_J_IS_DISTAL_LIST, device=device, dtype=dtype)
    obs_hand_j_w_eff = kpts_w_t[:, HAND_J_COCO] * (1.0 - 0.55 * g_inter_t[:, None] * hand_is_distal_t[None, :])
    obs_tip_xy = kpts_2d_t[:, TIP_COCO, :]
    obs_tip_w_eff = kpts_w_t[:, TIP_COCO] * (1.0 - 0.55 * g_inter_t[:, None])

    # Full-body + forearm/elbow anti-penetration SDF colliders (zero blind spots on waist/hips/thighs/forearms)
    B_L_IDX = [18, 20, 25, 28, 34, 31, 26, 29, 35, 32, 37, 38]
    B_R_IDX = [19, 21, 40, 43, 49, 46, 41, 44, 50, 47, 52, 53]
    # Note: 3 interpolated points along each forearm (t=0.25, 0.50, 0.75 from elbow->wrist) and 1 mid-upper-arm (t=0.65)
    # are appended below so forearms/elbows cannot slice through chest/waist/hips.
    R_ARM_HAND_ONE = torch.tensor(
        [
            0.036,  # elbow
            0.024,  # wrist
            0.016, 0.016, 0.015, 0.014, 0.014, 0.014, 0.013, 0.013, 0.015, 0.013,  # fingers
            0.034, 0.030, 0.026,  # forearm samples (25%, 50%, 75%)
            0.038,  # distal upper-arm (65% shoulder->elbow)
        ],
        device=device,
        dtype=dtype,
    )
    # Pairwise hand-vs-hand uses wrist+fingers only (indices 1..12) so elbows don't repel each other during close folds
    R_HAND_ONLY = R_ARM_HAND_ONE[1:12]
    R_PAIR_HH = R_HAND_ONLY[:, None] + R_HAND_ONLY[None, :]

    # Torso + pelvis + thigh capsule-equivalent sphere chain (in SMPL-X 55-joint space).
    # Note: human torso is an anteroposteriorly flatter ellipsoid (~14-16cm half-width X, ~9-11cm half-depth Y)
    # whose surface sits ~3-4cm anterior to the spine centerline. We evaluate an anisotropic torso-frame ellipsoid
    # SDF on the 9 centerline spine/pelvis nodes AND standard spherical SDF on neck/head/lateral chest/hips/thighs.
    #   [0:pelvis, 1:spine1, 2:spine2, 3:spine3, 4:mid_p_s1, 5:mid_s1_s2, 6:mid_s2_s3] -> anisotropic torso ellipsoids
    #   [7:neck, 8:head, 9:chest_L, 10:chest_R, 11:hip_L, 12:hip_R, 13:thigh_L_hi, 14:thigh_R_hi, 15:thigh_L_mid, 16:thigh_R_mid]
    R_TORSO_LAT = torch.tensor([0.145, 0.132, 0.142, 0.150, 0.138, 0.136, 0.146], device=device, dtype=dtype)
    R_TORSO_AP = torch.tensor([0.105, 0.095, 0.108, 0.118, 0.100, 0.102, 0.114], device=device, dtype=dtype)
    R_TORSO_UP = torch.tensor([0.095, 0.090, 0.095, 0.100, 0.088, 0.090, 0.095], device=device, dtype=dtype)
    TORSO_ANT_OFF = torch.tensor([0.010, 0.025, 0.032, 0.030, 0.018, 0.028, 0.032], device=device, dtype=dtype)
    R_OTHER_CAPS = torch.tensor(
        [
            0.068,  # neck (12)
            0.098,  # head (15)
            0.090,  # chest_L
            0.090,  # chest_R
            0.095,  # hip_L (1)
            0.095,  # hip_R (2)
            0.086,  # thigh_L_hi
            0.086,  # thigh_R_hi
            0.074,  # thigh_L_mid
            0.074,  # thigh_R_mid
        ],
        device=device,
        dtype=dtype,
    )
    R_ARM_BOTH = torch.cat([R_ARM_HAND_ONE, R_ARM_HAND_ONE], dim=0)
    R_PAIR_OTHER = R_ARM_BOTH[:, None] + R_OTHER_CAPS[None, :]
    n_arm_1 = R_ARM_HAND_ONE.shape[0]
    other_pair_mask = torch.ones((2 * n_arm_1, R_OTHER_CAPS.shape[0]), device=device, dtype=dtype)
    # Distal upper-arm (index 15 in each arm) should not be pushed by neck(0)/head(1)/same-side chest(2/3)
    other_pair_mask[15, [0, 1, 2]] = 0.0
    other_pair_mask[n_arm_1 + 15, [0, 1, 3]] = 0.0
    # Same-side elbow (index 0) relaxed against same-side upper chest so arm-down poses rest naturally
    other_pair_mask[0, 2] = 0.40
    other_pair_mask[n_arm_1 + 0, 3] = 0.40
    torso_pair_mask = torch.ones((2 * n_arm_1, R_TORSO_LAT.shape[0]), device=device, dtype=dtype)
    # Distal upper-arm does not collide with upper spine centerline directly
    torso_pair_mask[15, [3, 6]] = 0.25
    torso_pair_mask[n_arm_1 + 15, [3, 6]] = 0.25

    # Joint-split anti-teleport wall: tight on torso/legs/neck/head (kills depth flips & head whip), generous on elbows/wrists
    om_thresh_22 = torch.full((1, 22), 0.38 * s_fps, device=device, dtype=dtype)
    om_thresh_22[:, [18, 19, 20, 21]] = 0.62 * s_fps
    om_thresh_22[:, [12, 15]] = 0.16 * s_fps
    al_thresh_22 = torch.full((1, 22), 0.32 * s_fps2, device=device, dtype=dtype)
    al_thresh_22[:, [18, 19, 20, 21]] = 0.55 * s_fps2
    al_thresh_22[:, [12, 15]] = 0.12 * s_fps2
    jd2_thresh_22 = torch.full((1, 22), 0.040 * s_fps2, device=device, dtype=dtype)
    jd2_thresh_22[:, [18, 19, 20, 21]] = 0.105 * s_fps2
    jd2_thresh_22[:, [12, 15]] = 0.025 * s_fps2

    img_scale = float(H_vid)

    def gm_loss(err_2d: torch.Tensor, sigma: float) -> torch.Tensor:
        r2 = (err_2d**2).sum(dim=-1) / (sigma * sigma)
        return r2 / (1.0 + r2)

    def project_world(pts_w: torch.Tensor, t_cw_cur: torch.Tensor):
        pts_cam = torch.einsum("tab,tnb->tna", R_cw_t, pts_w) + t_cw_cur[:, None, :]
        proj = torch.einsum("tab,tnb->tna", K_t, pts_cam)
        uv = proj[:, :, :2] / proj[:, :, 2:3].clamp_min(0.25)
        return uv, pts_cam[:, :, 2]

    def charbonnier_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.sqrt((x**2).sum(dim=-1) + eps * eps) - eps

    def softmin_z(z: torch.Tensor, tau: float = 0.005) -> torch.Tensor:
        return -tau * torch.logsumexp(-z / tau, dim=-1)

    optimizer = torch.optim.Adam(
        [
            {"params": [go_w_6d, bp_6d], "lr": 0.022},
            {"params": [tr_w_var], "lr": 0.008},
            {"params": [z_L_var, z_R_var], "lr": 0.035},
            {"params": [cam_t_delta], "lr": 0.004},
        ]
    )
    N_STEPS_S2 = 420
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_STEPS_S2, eta_min=0.0008)

    for step in range(N_STEPS_S2):
        optimizer.zero_grad(set_to_none=True)
        Rg_w = roma.special_gramschmidt(go_w_6d.reshape(T, 3, 2))
        Rb_21 = roma.special_gramschmidt(bp_6d.reshape(T, 21, 3, 2))
        t_cw_cur = t_cw_base_t + cam_t_delta

        J55, sole_6, tips_10, face_5, _, _ = fk_world_55(Rg_w, Rb_21, z_L_var, z_R_var, tr_w_var)

        uv_body, _ = project_world(J55[:, BODY_SMPL, :], t_cw_cur)
        loss_2d_body = (gm_loss((uv_body - obs_body_xy) / img_scale, 0.022) * obs_body_w).mean()

        # 5-point SMPL-X face landmarks (nose, L/R eye, L/R ear):
        #   - Gentle absolute loss anchors head translation without pulling J15 downward into the chest
        #   - Centroid-subtracted relative 5-pt shape loss directly supervises 3D head pitch/yaw/roll (mini-PnP!)
        uv_face5, _ = project_world(face_5, t_cw_cur)
        loss_2d_face_abs = (gm_loss((uv_face5 - obs_face5_xy) / img_scale, 0.028) * obs_face5_w).mean()
        w5_sum = obs_face5_w.sum(dim=1, keepdim=True).clamp_min(1e-4)
        pred_f5_c = (uv_face5 * obs_face5_w[:, :, None]).sum(dim=1, keepdim=True) / w5_sum[:, :, None]
        obs_f5_c = (obs_face5_xy * obs_face5_w[:, :, None]).sum(dim=1, keepdim=True) / w5_sum[:, :, None]
        loss_2d_face_rel = (
            gm_loss(((uv_face5 - pred_f5_c) - (obs_face5_xy - obs_f5_c)) / img_scale, 0.015)
            * obs_face5_w
            * face5_rel_gate[:, None]
        ).mean()

        uv_ank, _ = project_world(J55[:, ANK_SMPL, :], t_cw_cur)
        uv_sole, _ = project_world(sole_6, t_cw_cur)
        loss_2d_foot = (gm_loss((uv_ank - obs_ank_xy) / img_scale, 0.018) * obs_ank_w).mean() + (
            gm_loss((uv_sole - obs_sole_xy) / img_scale, 0.018) * obs_sole_w
        ).mean()

        uv_hj, _ = project_world(J55[:, HAND_J_SMPLX, :], t_cw_cur)
        uv_tips, _ = project_world(tips_10, t_cw_cur)
        loss_2d_hand = (gm_loss((uv_hj - obs_hand_j_xy) / img_scale, 0.016) * obs_hand_j_w_eff).mean() + (
            gm_loss((uv_tips - obs_tip_xy) / img_scale, 0.016) * obs_tip_w_eff
        ).mean()

        sole_z = sole_6[:, :, 2]
        loss_pen = (F.relu(-sole_z) ** 2).mean()
        loss_contact = (c_tk_t * (sole_z**2)).mean()
        loss_stance = (stance_w_t * (softmin_z(sole_z, tau=0.005) ** 2)).mean()
        loss_skate = (c_pair_t * ((sole_6[1:] - sole_6[:-1]) ** 2).sum(dim=-1)).mean()

        palm_L = 0.5 * (J55[:, 20] + J55[:, 28])
        palm_R = 0.5 * (J55[:, 21] + J55[:, 43])
        _, z_palms = project_world(torch.stack([palm_L, palm_R], dim=1), t_cw_cur)
        d_palm_3d = torch.linalg.norm(palm_L - palm_R, dim=-1)
        dz_palm_cam = torch.abs(z_palms[:, 0] - z_palms[:, 1])
        loss_touch = (g_inter_t * (F.relu(d_palm_3d - 0.042) ** 2 + 0.8 * (F.relu(dz_palm_cam - 0.028) ** 2))).mean()

        n_L = torch.cross(J55[:, 31] - J55[:, 20], J55[:, 25] - J55[:, 20], dim=-1)
        n_L = n_L / torch.linalg.norm(n_L, dim=-1, keepdim=True).clamp_min(1e-6)
        n_R = torch.cross(J55[:, 40] - J55[:, 21], J55[:, 46] - J55[:, 21], dim=-1)
        n_R = n_R / torch.linalg.norm(n_R, dim=-1, keepdim=True).clamp_min(1e-6)
        dot_n = (n_L * n_R).sum(dim=-1).clamp(-1.0, 1.0)
        loss_palm_par = (g_inter_t * (1.0 - dot_n**2)).mean()

        fa_L_u = (J55[:, 20] - J55[:, 18]) / torch.linalg.norm(J55[:, 20] - J55[:, 18], dim=-1, keepdim=True).clamp_min(1e-6)
        fa_R_u = (J55[:, 21] - J55[:, 19]) / torch.linalg.norm(J55[:, 21] - J55[:, 19], dim=-1, keepdim=True).clamp_min(1e-6)
        upright_gate = ((fa_L_u[:, 2] > 0.25) & (fa_R_u[:, 2] > 0.25)).float()
        loss_palm = loss_palm_par + (0.5 * g_inter_t * upright_gate * (F.relu(dot_n + 0.65) ** 2)).mean()

        pca_w = 1.0 + 3.0 * g_inter_t
        loss_hand_pca = (pca_w * ((z_L_var**2).mean(dim=-1) + (z_R_var**2).mean(dim=-1))).mean()
        zL_d2 = z_L_var[2:] - 2.0 * z_L_var[1:-1] + z_L_var[:-2]
        zR_d2 = z_R_var[2:] - 2.0 * z_R_var[1:-1] + z_R_var[:-2]
        loss_hand_pca_sm = charbonnier_norm(zL_d2, 0.05 * s_fps2).mean() + charbonnier_norm(zR_d2, 0.05 * s_fps2).mean()

        c_L_j = J55[:, B_L_IDX, :]
        c_R_j = J55[:, B_R_IDX, :]
        fa_L_pts = torch.stack(
            [
                0.75 * J55[:, 18] + 0.25 * J55[:, 20],
                0.50 * J55[:, 18] + 0.50 * J55[:, 20],
                0.25 * J55[:, 18] + 0.75 * J55[:, 20],
                0.35 * J55[:, 16] + 0.65 * J55[:, 18],
            ],
            dim=1,
        )
        fa_R_pts = torch.stack(
            [
                0.75 * J55[:, 19] + 0.25 * J55[:, 21],
                0.50 * J55[:, 19] + 0.50 * J55[:, 21],
                0.25 * J55[:, 19] + 0.75 * J55[:, 21],
                0.35 * J55[:, 17] + 0.65 * J55[:, 19],
            ],
            dim=1,
        )
        c_L = torch.cat([c_L_j, fa_L_pts], dim=1)
        c_R = torch.cat([c_R_j, fa_R_pts], dim=1)

        # Hand-vs-hand collision (wrist + fingers: indices 1..12)
        c_L_hand = c_L_j[:, 1:12, :]
        c_R_hand = c_R_j[:, 1:12, :]
        dist_hh = torch.linalg.norm(c_L_hand[:, :, None, :] - c_R_hand[:, None, :, :], dim=-1)
        d_pen_hh = F.relu(R_PAIR_HH[None, :, :] - dist_hh)
        pen_hh = d_pen_hh**2 + 0.03 * d_pen_hh

        # Full arm+hand vs anisotropic torso ellipsoids + spherical neck/head/chest/hips/thighs
        c_H = torch.cat([c_L, c_R], dim=1)
        # Orthonormal torso frame per frame t: lat (R->L shoulder), up (pelvis->spine3), ant (front chest normal)
        t_up = J55[:, 9] - J55[:, 0]
        t_up = t_up / torch.linalg.norm(t_up, dim=-1, keepdim=True).clamp_min(1e-6)
        t_lat = J55[:, 16] - J55[:, 17]
        t_lat = t_lat - (t_lat * t_up).sum(dim=-1, keepdim=True) * t_up
        t_lat = t_lat / torch.linalg.norm(t_lat, dim=-1, keepdim=True).clamp_min(1e-6)
        # Right-handed cross(lat, up) points forward (+anterior) when lat = L_sh - R_sh and up = +Z
        t_ant = torch.cross(t_lat, t_up, dim=-1)
        t_ant = t_ant / torch.linalg.norm(t_ant, dim=-1, keepdim=True).clamp_min(1e-6)

        # IMPORTANT: detach torso/neck/head/leg collider centers & frame axes in loss_sdf so arm-vs-body
        # anti-penetration ONLY pushes the offending arm/hand outward and NEVER shoves the head into the chest!
        t_up_d = t_up.detach()
        t_lat_d = t_lat.detach()
        t_ant_d = t_ant.detach()
        c_torso_raw = torch.stack(
            [
                J55[:, 0],
                J55[:, 3],
                J55[:, 6],
                J55[:, 9],
                0.5 * (J55[:, 0] + J55[:, 3]),
                0.5 * (J55[:, 3] + J55[:, 6]),
                0.5 * (J55[:, 6] + J55[:, 9]),
            ],
            dim=1,
        ).detach()
        # Shift ellipsoid centers anteriorly from the spine centerline toward the true ribcage/abdomen center
        c_torso = c_torso_raw + TORSO_ANT_OFF[None, :, None] * t_ant_d[:, None, :]
        rel_ht = c_H[:, :, None, :] - c_torso[:, None, :, :]
        d_lat = (rel_ht * t_lat_d[:, None, None, :]).sum(dim=-1)
        d_ap = (rel_ht * t_ant_d[:, None, None, :]).sum(dim=-1)
        d_up = (rel_ht * t_up_d[:, None, None, :]).sum(dim=-1)
        rx_ht = R_ARM_BOTH[None, :, None] + R_TORSO_LAT[None, None, :]
        ry_ht = R_ARM_BOTH[None, :, None] + R_TORSO_AP[None, None, :]
        rz_ht = R_ARM_BOTH[None, :, None] + R_TORSO_UP[None, None, :]
        ell_ht = torch.sqrt((d_lat / rx_ht) ** 2 + (d_ap / ry_ht) ** 2 + (d_up / rz_ht) ** 2 + 1e-8)
        # Approximate penetration depth in meters along the thin anteroposterior axis
        d_pen_torso = F.relu(1.0 - ell_ht) * ry_ht
        pen_torso = torso_pair_mask[None, :, :] * (d_pen_torso**2 + 0.04 * d_pen_torso)

        c_other = torch.stack(
            [
                J55[:, 12],
                J55[:, 15],
                0.55 * J55[:, 9] + 0.45 * J55[:, 16] + 0.025 * t_ant,
                0.55 * J55[:, 9] + 0.45 * J55[:, 17] + 0.025 * t_ant,
                J55[:, 1],
                J55[:, 2],
                0.75 * J55[:, 1] + 0.25 * J55[:, 4],
                0.75 * J55[:, 2] + 0.25 * J55[:, 5],
                0.45 * J55[:, 1] + 0.55 * J55[:, 4],
                0.45 * J55[:, 2] + 0.55 * J55[:, 5],
            ],
            dim=1,
        ).detach()
        dist_other = torch.linalg.norm(c_H[:, :, None, :] - c_other[:, None, :, :], dim=-1)
        d_pen_other = F.relu(R_PAIR_OTHER[None, :, :] - dist_other)
        pen_other = other_pair_mask[None, :, :] * (d_pen_other**2 + 0.035 * d_pen_other)
        loss_sdf = pen_hh.sum(dim=(1, 2)).mean() + pen_torso.sum(dim=(1, 2)).mean() + pen_other.sum(dim=(1, 2)).mean()

        R_all_22 = torch.cat([Rg_w[:, None, :, :], Rb_21], dim=1)
        R_rel = torch.einsum("tjba,tjbc->tjac", R_all_22[:-1], R_all_22[1:])
        omega = roma.rotmat_to_rotvec(R_rel)
        alpha = omega[1:] - omega[:-1]
        j_rot_lam = torch.ones((1, 22), device=device, dtype=dtype)
        j_rot_lam[:, [1, 2, 4, 5]] = 1.8
        j_rot_lam[:, [12, 15]] = 2.6
        j_rot_lam[:, [18, 19, 20, 21]] = 1.6
        j_rot_lam[:, [7, 8, 10, 11]] = 1.5
        loss_rot_pop = (j_rot_lam * charbonnier_norm(alpha, eps=0.015 * s_fps2)).mean()
        loss_rot_hinge = (F.relu(torch.linalg.norm(omega, dim=-1) - om_thresh_22) ** 2).mean() + (
            F.relu(torch.linalg.norm(alpha, dim=-1) - al_thresh_22) ** 2
        ).mean()

        J22_d2 = J55[2:, :22] - 2.0 * J55[1:-1, :22] + J55[:-2, :22]
        loss_j_pop = charbonnier_norm(J22_d2, eps=0.004 * s_fps2).mean()
        loss_j_hinge = (F.relu(torch.linalg.norm(J22_d2, dim=-1) - jd2_thresh_22) ** 2).mean()

        cam_d2 = t_cw_cur[2:] - 2.0 * t_cw_cur[1:-1] + t_cw_cur[:-2]
        loss_cam_tr = (cam_d2_gate * (cam_d2**2)).mean() + 0.12 * (cam_t_delta**2).mean()

        loss_prior = (prior_w_bp[:, :, None, None] * ((Rb_21 - R_bp_ref) ** 2)).mean() + 0.015 * (
            (Rg_w - R_go_ref) ** 2
        ).mean()

        # Flexion-decoupled rotation-matrix knee anatomy barrier (R_00 = cos(twist)*cos(valgus), R_21 = +sin(flexion))
        Rb_trace = Rb_21[:, :, 0, 0] + Rb_21[:, :, 1, 1] + Rb_21[:, :, 2, 2]
        loss_ang_limit = (F.relu(-0.55 - 0.5 * (Rb_trace - 1.0)) ** 2).mean()
        Rb_k = Rb_21[:, [3, 4]]
        loss_knee_anat = (F.relu(-0.04 - Rb_k[:, :, 2, 1]) ** 2).mean() + (F.relu(0.94 - Rb_k[:, :, 0, 0]) ** 2).mean()
        # Cervical spine (neck j=12 -> idx 11, head j=15 -> idx 14) anatomical ROM barrier + chin-above-chest clearance
        loss_neck_anat = cervical_anatomy_barrier_loss(Rb_21[:, 11], Rb_21[:, 14])
        # Direct 3D head-to-shoulder & head-to-neck-base clearance (rest SMPL-X: J15-sh_mid = +18.5cm up, +1.5cm ant;
        # J15-J12 = +16.2cm up, +2.1cm ant). Detach reference origins so clearance lifts the head, not the shoulders.
        sh_mid_s2 = (0.5 * (J55[:, 16] + J55[:, 17])).detach()
        head_up_s2 = ((J55[:, 15] - sh_mid_s2) * t_up_d).sum(dim=-1)
        head_ant_s2 = ((J55[:, 15] - sh_mid_s2) * t_ant_d).sum(dim=-1)
        head_up_n2 = ((J55[:, 15] - J55[:, 12].detach()) * t_up_d).sum(dim=-1)
        head_ant_n2 = ((J55[:, 15] - J55[:, 12].detach()) * t_ant_d).sum(dim=-1)
        loss_chin_clear = (
            (F.relu(0.155 - head_up_s2) ** 2).mean()
            + (F.relu(head_ant_s2 - 0.055) ** 2).mean()
            + (F.relu(0.145 - head_up_n2) ** 2).mean()
            + (F.relu(head_ant_n2 - 0.060) ** 2).mean()
        )
        # Mild upright regularizer on neck & head so missing/occluded face cues settle near natural posture
        eye_nh = torch.eye(3, device=device, dtype=dtype).view(1, 3, 3)
        loss_neck_neutral = ((Rb_21[:, 11] - eye_nh) ** 2).mean() + ((Rb_21[:, 14] - eye_nh) ** 2).mean()

        loss = (
            12.0 * loss_2d_body
            + 2.5 * loss_2d_face_abs
            + 14.0 * loss_2d_face_rel
            + 8.0 * loss_2d_foot
            + 10.0 * loss_2d_hand
            + 400.0 * loss_pen
            + 120.0 * loss_contact
            + 160.0 * loss_stance
            + 150.0 * loss_skate
            + 90.0 * loss_touch
            + 6.0 * loss_palm
            + 420.0 * loss_sdf
            + 0.18 * loss_rot_pop
            + 12.0 * loss_rot_hinge
            + 12.0 * loss_j_pop
            + 900.0 * loss_j_hinge
            + 25.0 * loss_cam_tr
            + 1.0 * loss_prior
            + 0.018 * loss_hand_pca
            + 0.06 * loss_hand_pca_sm
            + 2.0 * loss_ang_limit
            + 35.0 * loss_knee_anat
            + 65.0 * loss_neck_anat
            + 180.0 * loss_chin_clear
            + 0.05 * loss_neck_neutral
        )
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % 105 == 0 or step == N_STEPS_S2 - 1:
            with torch.no_grad():
                min_z_cm = float(sole_z.min(dim=1).values.min().item() * 100.0)
                float3 = int((sole_z.min(dim=1).values > 0.03).sum().item())
                lw_d2 = float(torch.linalg.norm(J22_d2[:, 20], dim=-1).max().item() * 1000.0)
                rw_d2 = float(torch.linalg.norm(J22_d2[:, 21], dim=-1).max().item() * 1000.0)
            print(
                f"[S2 step {step:3d}] loss={loss.item():.4f} | sole_min={min_z_cm:+.2f}cm float>3cm={float3} | "
                f"L_wri_max={lw_d2:.1f} R_wri_max={rw_d2:.1f} mm/f^2",
                flush=True,
            )

    print(f"[S2] Finished in {time.time() - t_opt:.2f}s", flush=True)

    # -----------------------------------------------------------------------
    # Stage 3: Position- & Palm-Invariant 65/35 Forearm Swing-Twist + World LBS
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 3/5] 65/35 Forearm Swing-Twist Decomposition + Temporary Bridge Mesh =================", flush=True)
    with torch.no_grad():
        Rg_opt = roma.special_gramschmidt(go_w_6d.reshape(T, 3, 2))
        Rb_opt = roma.special_gramschmidt(bp_6d.reshape(T, 21, 3, 2))
        t_cw_opt = (t_cw_base_t + cam_t_delta).detach()
        tr_w_opt = tr_w_var.detach()

        J55_pre, _, _, _, R_hl_opt, R_hr_opt = fk_world_55(Rg_opt, Rb_opt, z_L_var.detach(), z_R_var.detach(), tr_w_opt)

        u_L_np = (J_rest_opt[20] - J_rest_opt[18]).cpu().numpy()
        u_R_np = (J_rest_opt[21] - J_rest_opt[19]).cpu().numpy()
        Rb_opt_np = Rb_opt.cpu().numpy()
        Rb_split_np = Rb_opt_np.copy()
        Rb_split_np[:, 17], Rb_split_np[:, 19] = decompose_forearm_swing_twist_np(
            Rb_opt_np[:, 17], Rb_opt_np[:, 19], u_L_np, alpha=0.65
        )
        Rb_split_np[:, 18], Rb_split_np[:, 20] = decompose_forearm_swing_twist_np(
            Rb_opt_np[:, 18], Rb_opt_np[:, 20], u_R_np, alpha=0.65
        )
        Rb_split = torch.from_numpy(Rb_split_np).to(device=device, dtype=dtype)

        J55_post, _, tips_post, _, _, _ = fk_world_55(Rg_opt, Rb_split, z_L_var.detach(), z_R_var.detach(), tr_w_opt)
        st_err_mm = float(torch.linalg.norm(J55_post - J55_pre, dim=-1).max().item() * 1000.0)
        print(f"[SwingTwist] 65/35 forearm split max 55-joint delta = {st_err_mm:.6f} mm", flush=True)

        eye3 = torch.eye(3, device=device, dtype=dtype)
        eye_face = eye3.view(1, 1, 3, 3).expand(T, 3, 3, 3)
        R_all_55 = torch.cat([Rg_opt[:, None], Rb_split, eye_face, R_hl_opt, R_hr_opt], dim=1)
        pose_feat = (R_all_55[:, 1:] - eye3[None, None]).reshape(T, 486)
        V_s = v_template.shape[0]
        v_posed = v_shaped_opt[None] + (pose_feat @ posedirs.T).reshape(T, V_s, 3)

        G_rot = [None] * 55
        G_pos = [None] * 55
        G_rot[0] = R_all_55[:, 0]
        G_pos[0] = J_rest_opt[0][None].expand(T, 3)
        for j in range(1, 55):
            p = int(parents[j])
            G_rot[j] = G_rot[p] @ R_all_55[:, j]
            G_pos[j] = G_pos[p] + (G_rot[p] @ dJ_55[j]).squeeze(-1)
        G_rot_stack = torch.stack(G_rot, dim=1)
        G_pos_stack = torch.stack(G_pos, dim=1)
        G_rel_pos = G_pos_stack - torch.einsum("tjab,jb->tja", G_rot_stack, J_rest_opt)
        T_rot = torch.einsum("vj,tjab->tvab", weights_s, G_rot_stack)
        T_pos = torch.einsum("vj,tja->tva", weights_s, G_rel_pos)
        verts_w = (torch.einsum("tvab,tvb->tva", T_rot, v_posed) + T_pos + tr_w_opt[:, None, :]).cpu().numpy().astype(np.float32)
        joints_w = (G_pos_stack[:, :24] + tr_w_opt[:, None, :]).cpu().numpy().astype(np.float32)
        J55_w_np = J55_post.cpu().numpy().astype(np.float32)
        Rg_opt_np = Rg_opt.cpu().numpy().astype(np.float32)
        t_cw_opt_np = t_cw_opt.cpu().numpy().astype(np.float32)

    if args.output_overlay:
        bones_22 = [
            (0, 1), (1, 4), (4, 7), (7, 10),
            (0, 2), (2, 5), (5, 8), (8, 11),
            (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
            (9, 13), (13, 16), (16, 18), (18, 20),
            (9, 14), (14, 17), (17, 19), (19, 21),
        ]
        BODY_COCO = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        diag_frames = [int(x) for x in np.linspace(0, T - 1, 12)]
        tiles = []
        for fi in diag_frames:
            img = frames_bgr[min(fi, T - 1)].copy()
            for ci in BODY_COCO:
                if kpts_w[fi, ci] > 0.2:
                    cv2.circle(img, (int(round(kpts_2d_clean[fi, ci, 0])), int(round(kpts_2d_clean[fi, ci, 1]))), 5, (255, 255, 0), 2)
            j_cam = (J55_w_np[fi, :22] @ R_cw_sm_np[fi].T) + t_cw_opt_np[fi][None, :]
            uv = j_cam @ K_np[fi].T
            uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)
            for a, b in bones_22:
                pa = (int(round(uv[a, 0])), int(round(uv[a, 1])))
                pb = (int(round(uv[b, 0])), int(round(uv[b, 1])))
                col = (0, 0, 255) if (a in (17, 19, 21) or b in (17, 19, 21)) else (0, 255, 0)
                cv2.line(img, pa, pb, col, 3, cv2.LINE_AA)
            tips_cam = (tips_post[fi].cpu().numpy() @ R_cw_sm_np[fi].T) + t_cw_opt_np[fi][None, :]
            uv_tp = tips_cam @ K_np[fi].T
            uv_tp = uv_tp[:, :2] / np.maximum(uv_tp[:, 2:3], 1e-4)
            for pt in uv_tp:
                cv2.circle(img, (int(round(pt[0])), int(round(pt[1]))), 4, (255, 0, 255), -1)
            cv2.putText(img, f"f={fi:03d} v4 g={g_inter_np[fi]:.2f}", (14, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 255), 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (320, int(320 * H_vid / W_vid))))
        os.makedirs(os.path.dirname(os.path.abspath(args.output_overlay)), exist_ok=True)
        cv2.imwrite(args.output_overlay, np.vstack([np.hstack(tiles[:6]), np.hstack(tiles[6:12])]))

    # -----------------------------------------------------------------------
    # Stage 4: NAVER ANNY v0.6+ (Apache-2.0) Projective Scale + Direct Contact Opt
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 4/5] NAVER ANNY v0.6+ (Apache-2.0) Projective Scale & Direct Contact Opt =================", flush=True)
    t_anny = time.time()

    anny_smplx = anny.Anny(
        rig="anny",
        topology="smplx",
        local_changes="default",
        facial_actions="none",
        pose_parameterization="local-bone",
    ).to(device=device, dtype=dtype)
    fitter = anny.AnnyInverter(anny_smplx, verbose=False, max_n_iters=4)

    with torch.no_grad():
        rest_v = anny_smplx()["vertices"][0].cpu().numpy()
        rest_span = rest_v.max(axis=0) - rest_v.min(axis=0)
        anny_is_z_up = bool(rest_span[2] > rest_span[1])

    def w_to_anny_np(arr: np.ndarray) -> np.ndarray:
        if anny_is_z_up:
            return arr.copy()
        return np.stack([arr[..., 0], arr[..., 2], -arr[..., 1]], axis=-1).astype(np.float32)

    def anny_to_w_np(arr: np.ndarray) -> np.ndarray:
        if anny_is_z_up:
            return arr.copy()
        return np.stack([arr[..., 0], -arr[..., 2], arr[..., 1]], axis=-1).astype(np.float32)

    def anny_to_w_t(arr: torch.Tensor) -> torch.Tensor:
        if anny_is_z_up:
            return arr
        return torch.stack([arr[..., 0], -arr[..., 2], arr[..., 1]], dim=-1)

    init_pheno = dict(PRESETS["fitted"])
    if args.preset in ("idol_slim", "athletic_female"):
        init_pheno["gender"] = 0.95
    elif args.preset == "athletic_male":
        init_pheno["gender"] = 0.05

    verts_anny_init = w_to_anny_np(verts_w)
    chunk = 60
    init_poses_list = []
    locked_pheno: Optional[Dict[str, float]] = None
    for start in range(0, T, chunk):
        end = min(start + chunk, T)
        vt = torch.from_numpy(verts_anny_init[start:end]).to(device=device, dtype=dtype)
        opt_pheno = locked_pheno is None
        pose_c, shape_c, v_hat_c = fitter(
            vertices_target=vt,
            initial_phenotype_kwargs=init_pheno if locked_pheno is None else locked_pheno,
            shared_phenotypes=True,
            optimize_phenotypes=opt_pheno,
            excluded_phenotypes=["age"],
            post_gd=False,
        )
        pve_c = (1000.0 * torch.norm(v_hat_c - vt, dim=-1).mean(dim=1)).detach().cpu().numpy()
        init_poses_list.append(pose_c.detach().cpu())
        if locked_pheno is None:
            pheno_dict = shape_c[0] if isinstance(shape_c, tuple) else shape_c
            locked_pheno = {k: float(v[0].detach().cpu().item()) for k, v in pheno_dict.items()}
        print(f"[ANNY-Init] {start:03d}-{end - 1:03d}: analytical PVE = {pve_c.mean():.1f} mm", flush=True)

    assert locked_pheno is not None
    poses_init = torch.cat(init_poses_list, dim=0).to(device=device, dtype=dtype)

    overrides = {k: getattr(args, k) for k in PHENOTYPE_KEYS}
    render_pheno = resolve_phenotypes(args.preset, fitted_pheno=locked_pheno, overrides=overrides)
    print(f"[ANNY-Pheno] preset={args.preset} -> render_pheno={ {k: round(v, 3) for k, v in render_pheno.items()} }", flush=True)

    with torch.no_grad():
        p_lock_1 = {k: torch.tensor([v], device=device, dtype=dtype) for k, v in locked_pheno.items()}
        p_rend_1 = {k: torch.tensor([v], device=device, dtype=dtype) for k, v in render_pheno.items()}
        v_lock_rest = anny_to_w_t(anny_smplx(phenotype_kwargs=p_lock_1)["vertices"][0])
        v_rend_rest = anny_to_w_t(anny_smplx(phenotype_kwargs=p_rend_1)["vertices"][0])
        h_lock = float((v_lock_rest[:, 2].max() - v_lock_rest[:, 2].min()).item())
        h_rend = float((v_rend_rest[:, 2].max() - v_rend_rest[:, 2].min()).item())
        s_h = h_rend / max(1e-4, h_lock)

    print(f"[ANNY-Scale] h_locked={h_lock:.4f}m -> h_render={h_rend:.4f}m => s_h={s_h:.4f}", flush=True)

    verts_w_scaled, t_cw_scaled_np = apply_projective_height_scale(verts_w, t_cw_opt_np, s_h)
    joints_w_scaled = (joints_w * s_h).astype(np.float32)

    poses_init_scaled = poses_init.clone()
    poses_init_scaled[:, 0, :3, 3] = poses_init[:, 0, :3, 3] * s_h

    estimated_joint_ids = [
        jid
        for jid, jverts in enumerate(fitter.partitioning["joint_vertex_sets"])
        if len(jverts) > 0 and jid not in fitter.indices_identity
    ]
    if 0 not in estimated_joint_ids:
        estimated_joint_ids.insert(0, 0)
    est_ids_t = torch.tensor(estimated_joint_ids, dtype=torch.long, device=device)

    bone_labels = list(anny_smplx.bone_labels)
    aux_mask_list = []
    for jid in estimated_joint_ids:
        lbl = bone_labels[jid].lower()
        is_aux = any(tok in lbl for tok in ("spine", "clavicle", "twist", "breast", "rib", "pelvis_aux"))
        is_primary = any(tok in lbl for tok in ("upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "shoulder"))
        aux_mask_list.append(1.0 if (is_aux and not is_primary) else 0.0)
    aux_mask_t = torch.tensor(aux_mask_list, device=device, dtype=dtype)

    R0_est = poses_init_scaled[:, est_ids_t, :3, :3].detach()
    rot6d_var = R0_est[:, :, :, :2].reshape(T, len(estimated_joint_ids), 6).clone().requires_grad_(True)
    root_t_var = poses_init_scaled[:, 0, :3, 3].detach().clone().requires_grad_(True)

    vt_all_anny = torch.from_numpy(w_to_anny_np(verts_w_scaled)).to(device=device, dtype=dtype)
    unique_ids = fitter.unique_ids
    vt_unique = vt_all_anny[:, unique_ids, :]
    pheno_render_batch = {k: torch.full((T,), v, device=device, dtype=dtype) for k, v in render_pheno.items()}
    pose_base = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4).expand(T, poses_init.shape[1], 4, 4).clone()
    eye_est = torch.eye(3, device=device, dtype=dtype).view(1, 1, 3, 3)
    sole_idx_t = torch.tensor(SOLE_VERTS, dtype=torch.long, device=device)

    anny_opt = torch.optim.Adam(
        [
            {"params": [rot6d_var], "lr": 0.022},
            {"params": [root_t_var], "lr": 0.008},
        ]
    )
    N_STEPS_S4 = 180
    anny_sched = torch.optim.lr_scheduler.CosineAnnealingLR(anny_opt, T_max=N_STEPS_S4, eta_min=0.0015)

    def charb_t(x: torch.Tensor, eps: float) -> torch.Tensor:
        return torch.sqrt((x**2).sum(dim=-1) + eps * eps) - eps

    def softmin_t(z: torch.Tensor, tau: float = 0.005) -> torch.Tensor:
        return -tau * torch.logsumexp(-z / tau, dim=-1)

    # Stage 4 ANNY-native anisotropic torso ellipsoid + hip/thigh anti-penetration using ANNY bone_poses
    # (prevents arm/hand re-penetration when retargeting to idol_slim or other phenotypes without distorting PVE).
    bone_idx_map = {lbl: idx for idx, lbl in enumerate(bone_labels)}

    def _find_bone(*candidates: str) -> Optional[int]:
        for c in candidates:
            if c in bone_idx_map:
                return bone_idx_map[c]
        return None

    s4_b_l_elb = _find_bone("lowerarm01.L")
    s4_b_l_wri = _find_bone("wrist.L", "lowerarm02.L")
    s4_b_r_elb = _find_bone("lowerarm01.R")
    s4_b_r_wri = _find_bone("wrist.R", "lowerarm02.R")
    s4_b_l_sh = _find_bone("upperarm01.L", "shoulder01.L")
    s4_b_r_sh = _find_bone("upperarm01.R", "shoulder01.R")
    s4_b_sp1 = _find_bone("spine01")
    s4_b_sp2 = _find_bone("spine02")
    s4_b_sp3 = _find_bone("spine03")
    s4_b_sp4 = _find_bone("spine04")
    s4_b_sp5 = _find_bone("spine05")
    # IMPORTANT: pelvis.L/R bone head sits on the spine centerline (joint-pelvis), whereas upperleg01.L/R
    # sits at the actual anatomical hip joint (~10cm lateral)! Always prefer upperleg01.L/R first.
    s4_b_hip_l = _find_bone("upperleg01.L", "pelvis.L")
    s4_b_hip_r = _find_bone("upperleg01.R", "pelvis.R")
    s4_b_kn_l = _find_bone("lowerleg01.L", "upperleg02.L")
    s4_b_kn_r = _find_bone("lowerleg01.R", "upperleg02.R")
    s4_b_l_mid = _find_bone("finger3-1.L", "finger2-1.L")
    s4_b_r_mid = _find_bone("finger3-1.R", "finger2-1.R")
    s4_b_head = _find_bone("head")
    s4_neck_est_indices = [
        i for i, jid in enumerate(estimated_joint_ids) if any(tok in bone_labels[jid].lower() for tok in ("neck", "head"))
    ]
    s4_neck_est_t = torch.tensor(s4_neck_est_indices, dtype=torch.long, device=device) if s4_neck_est_indices else None

    use_s4_sdf = all(
        b is not None
        for b in (
            s4_b_l_elb,
            s4_b_l_wri,
            s4_b_r_elb,
            s4_b_r_wri,
            s4_b_l_sh,
            s4_b_r_sh,
            s4_b_sp1,
            s4_b_sp2,
            s4_b_sp3,
            s4_b_sp5,
            s4_b_hip_l,
            s4_b_hip_r,
            s4_b_kn_l,
            s4_b_kn_r,
        )
    )
    if use_s4_sdf:
        # Forearm/wrist/palm collider radii (exclude elbow from upper-chest/shoulder to keep natural resting arms)
        s4_r_arm = torch.tensor(
            [0.026, 0.025, 0.022, 0.020, 0.018],  # fa25, fa50, fa75, wri, palm
            device=device,
            dtype=dtype,
        )
        s4_r_arm_both = torch.cat([s4_r_arm, s4_r_arm], dim=0)
        # Scale torso/limb radii mildly by s_h and preset weight (slim phenotypes have thinner torso)
        w_pheno = float(render_pheno.get("weight", 0.5))
        slim_fac = float(np.clip(0.84 + 0.32 * w_pheno, 0.82, 1.15)) * float(np.clip(s_h, 0.88, 1.12))
        # Anisotropic torso ellipsoids: [spine01(upper chest), spine02(mid chest), spine03(waist), mid(spine04,spine05)(pelvis)]
        s4_torso_lat = torch.tensor([0.145, 0.140, 0.122, 0.140], device=device, dtype=dtype) * slim_fac
        s4_torso_ap = torch.tensor([0.110, 0.105, 0.088, 0.098], device=device, dtype=dtype) * slim_fac
        s4_torso_up = torch.tensor([0.095, 0.095, 0.085, 0.095], device=device, dtype=dtype) * float(np.clip(s_h, 0.88, 1.12))
        s4_torso_ant = torch.tensor([0.032, 0.035, 0.038, 0.016], device=device, dtype=dtype) * slim_fac
        # Hip + thigh spheres: [hip_L, hip_R, thigh_L, thigh_R]
        s4_r_leg = torch.tensor([0.082, 0.082, 0.070, 0.070], device=device, dtype=dtype) * slim_fac
        s4_r_pair_leg = s4_r_arm_both[:, None] + s4_r_leg[None, :]
        print(
            f"[ANNY-S4] Enabled ANNY-native anisotropic torso+thigh anti-penetration barrier (slim_fac={slim_fac:.3f})",
            flush=True,
        )

    t_jopt = time.time()
    for step in range(N_STEPS_S4):
        anny_opt.zero_grad(set_to_none=True)
        R_est = roma.special_gramschmidt(rot6d_var.reshape(T, len(estimated_joint_ids), 3, 2))
        pose_cur = pose_base.clone()
        pose_cur[:, est_ids_t, :3, :3] = R_est
        pose_cur[:, 0, :3, 3] = root_t_var

        out = anny_smplx(
            pose_parameters=pose_cur,
            phenotype_kwargs=pheno_render_batch,
            pose_parameterization="local-bone",
        )
        v_full_anny = out["vertices"]
        v_hat_u = v_full_anny[:, unique_ids, :]
        v_full_w = anny_to_w_t(v_full_anny)
        sole_anny_w = v_full_w[:, sole_idx_t, :]
        sole_anny_z = sole_anny_w[:, :, 2]

        loss_v = ((v_hat_u - vt_unique) ** 2).mean()
        loss_a_pen = (F.relu(-sole_anny_z) ** 2).mean()
        loss_a_contact = (c_tk_t * (sole_anny_z**2)).mean()
        loss_a_stance = (stance_w_t * (softmin_t(sole_anny_z, tau=0.005) ** 2)).mean()
        loss_a_skate = (c_pair_t * ((sole_anny_w[1:] - sole_anny_w[:-1]) ** 2).sum(dim=-1)).mean()

        R_rel_a = torch.einsum("tjba,tjbc->tjac", R_est[:-1], R_est[1:])
        om_a = roma.rotmat_to_rotvec(R_rel_a)
        al_a = om_a[1:] - om_a[:-1]
        loss_a_rot = charb_t(al_a, eps=0.015 * s_fps2).mean()
        loss_a_rot_hinge = (F.relu(torch.linalg.norm(om_a, dim=-1) - 0.50 * s_fps) ** 2).mean() + (
            F.relu(torch.linalg.norm(al_a, dim=-1) - 0.42 * s_fps2) ** 2
        ).mean()

        v_d2 = v_hat_u[2:] - 2.0 * v_hat_u[1:-1] + v_hat_u[:-2]
        loss_a_surf = charb_t(v_d2, eps=0.004 * s_fps2).mean()
        loss_a_surf_hinge = (F.relu(torch.linalg.norm(v_d2, dim=-1) - 0.075 * s_fps2) ** 2).mean()

        rt_d2 = root_t_var[2:] - 2.0 * root_t_var[1:-1] + root_t_var[:-2]
        loss_a_rt = charb_t(rt_d2, eps=0.003 * s_fps2).mean()
        loss_null_reg = (aux_mask_t[None, :, None, None] * ((R_est - eye_est) ** 2)).mean()

        if use_s4_sdf and "bone_poses" in out:
            bp_w = anny_to_w_t(out["bone_poses"][:, :, :3, 3])
            p_le, p_lw = bp_w[:, s4_b_l_elb], bp_w[:, s4_b_l_wri]
            p_re, p_rw = bp_w[:, s4_b_r_elb], bp_w[:, s4_b_r_wri]
            p_lp = bp_w[:, s4_b_l_mid] if s4_b_l_mid is not None else (p_lw + 0.30 * (p_lw - p_le))
            p_rp = bp_w[:, s4_b_r_mid] if s4_b_r_mid is not None else (p_rw + 0.30 * (p_rw - p_re))
            s4_c_arm = torch.stack(
                [
                    0.75 * p_le + 0.25 * p_lw,
                    0.50 * p_le + 0.50 * p_lw,
                    0.25 * p_le + 0.75 * p_lw,
                    p_lw,
                    p_lp,
                    0.75 * p_re + 0.25 * p_rw,
                    0.50 * p_re + 0.50 * p_rw,
                    0.25 * p_re + 0.75 * p_rw,
                    p_rw,
                    p_rp,
                ],
                dim=1,
            )
            p_s1, p_s2, p_s3, p_s5 = bp_w[:, s4_b_sp1], bp_w[:, s4_b_sp2], bp_w[:, s4_b_sp3], bp_w[:, s4_b_sp5]
            p_s4 = bp_w[:, s4_b_sp4] if s4_b_sp4 is not None else 0.5 * (p_s3 + p_s5)
            p_hl, p_hr = bp_w[:, s4_b_hip_l], bp_w[:, s4_b_hip_r]
            p_kl, p_kr = bp_w[:, s4_b_kn_l], bp_w[:, s4_b_kn_r]

            # Orthonormal torso frame in world coords (detached so SDF pushes arms, not torso posture!)
            s4_up = (p_s1 - p_s5).detach()
            s4_up = s4_up / torch.linalg.norm(s4_up, dim=-1, keepdim=True).clamp_min(1e-6)
            s4_lat = (bp_w[:, s4_b_l_sh] - bp_w[:, s4_b_r_sh]).detach()
            s4_lat = s4_lat - (s4_lat * s4_up).sum(dim=-1, keepdim=True) * s4_up
            s4_lat = s4_lat / torch.linalg.norm(s4_lat, dim=-1, keepdim=True).clamp_min(1e-6)
            s4_ant = torch.cross(s4_lat, s4_up, dim=-1)
            s4_ant = s4_ant / torch.linalg.norm(s4_ant, dim=-1, keepdim=True).clamp_min(1e-6)

            # Detach torso/leg collider centers so penetration gradient moves the offending forearm/hand out
            # instead of bending the whole torso away from vt_unique (which previously spiked Stage 4 PVE!).
            s4_c_torso = (
                torch.stack([p_s1, p_s2, p_s3, 0.5 * (p_s4 + p_s5)], dim=1).detach()
                + s4_torso_ant[None, :, None] * s4_ant[:, None, :]
            )
            rel_s4 = s4_c_arm[:, :, None, :] - s4_c_torso[:, None, :, :]
            d4_lat = (rel_s4 * s4_lat[:, None, None, :]).sum(dim=-1)
            d4_ap = (rel_s4 * s4_ant[:, None, None, :]).sum(dim=-1)
            d4_up = (rel_s4 * s4_up[:, None, None, :]).sum(dim=-1)
            rx4 = s4_r_arm_both[None, :, None] + s4_torso_lat[None, None, :]
            ry4 = s4_r_arm_both[None, :, None] + s4_torso_ap[None, None, :]
            rz4 = s4_r_arm_both[None, :, None] + s4_torso_up[None, None, :]
            ell4 = torch.sqrt((d4_lat / rx4) ** 2 + (d4_ap / ry4) ** 2 + (d4_up / rz4) ** 2 + 1e-8)
            dpen4_t = F.relu(1.0 - ell4) * ry4

            s4_c_leg = torch.stack(
                [p_hl, p_hr, 0.65 * p_hl + 0.35 * p_kl, 0.65 * p_hr + 0.35 * p_kr], dim=1
            ).detach()
            dist4_l = torch.linalg.norm(s4_c_arm[:, :, None, :] - s4_c_leg[:, None, :, :], dim=-1)
            dpen4_l = F.relu(s4_r_pair_leg[None, :, :] - dist4_l)

            # Pure quadratic (C1-smooth, zero linear distortion at boundary) scaled to match loss_v (~1e-3)
            loss_a_sdf = (dpen4_t**2).sum(dim=(1, 2)).mean() + (dpen4_l**2).sum(dim=(1, 2)).mean()
            # Stage 4 chin/head clearance guard in ANNY world frame (head bone sits ~16-18cm above shoulder_mid in neutral)
            if s4_b_head is not None:
                p_head_s4 = bp_w[:, s4_b_head]
                sh_mid_s4 = (0.5 * (bp_w[:, s4_b_l_sh] + bp_w[:, s4_b_r_sh])).detach()
                h_up_s4 = ((p_head_s4 - sh_mid_s4) * s4_up).sum(dim=-1)
                h_ant_s4 = ((p_head_s4 - sh_mid_s4) * s4_ant).sum(dim=-1)
                sc_h = float(np.clip(s_h, 0.88, 1.12))
                loss_a_head_clear = (
                    (F.relu(0.145 * sc_h - h_up_s4) ** 2).mean()
                    + (F.relu(h_ant_s4 - 0.055 * sc_h) ** 2).mean()
                )
            else:
                loss_a_head_clear = torch.zeros((), device=device, dtype=dtype)
        else:
            loss_a_sdf = torch.zeros((), device=device, dtype=dtype)
            loss_a_head_clear = torch.zeros((), device=device, dtype=dtype)

        if s4_neck_est_t is not None and s4_neck_est_t.numel() > 0:
            R_nh_s4 = R_est[:, s4_neck_est_t]
            tr_nh_s4 = 0.5 * (R_nh_s4[..., 0, 0] + R_nh_s4[..., 1, 1] + R_nh_s4[..., 2, 2] - 1.0)
            # Keep each ANNY neck/head segment within <= ~30 deg local bend + smooth angular velocity
            loss_a_neck_rom = (F.relu(0.86 - tr_nh_s4) ** 2).mean()
            loss_a_neck_sm = (F.relu(torch.linalg.norm(om_a[:, s4_neck_est_t], dim=-1) - 0.14 * s_fps) ** 2).mean()
        else:
            loss_a_neck_rom = torch.zeros((), device=device, dtype=dtype)
            loss_a_neck_sm = torch.zeros((), device=device, dtype=dtype)

        loss = (
            1.0 * loss_v
            + 250.0 * loss_a_pen
            + 80.0 * loss_a_contact
            + 100.0 * loss_a_stance
            + 90.0 * loss_a_skate
            + 2.4 * loss_a_sdf
            + 6.0 * loss_a_head_clear
            + 0.12 * loss_a_neck_rom
            + 0.6 * loss_a_neck_sm
            + 0.012 * loss_a_rot
            + 0.8 * loss_a_rot_hinge
            + 0.30 * loss_a_surf
            + 30.0 * loss_a_surf_hinge
            + 0.25 * loss_a_rt
            + 1e-5 * loss_null_reg
        )
        loss.backward()
        anny_opt.step()
        anny_sched.step()

        if step % 45 == 0 or step == N_STEPS_S4 - 1:
            with torch.no_grad():
                pve_mm = float(1000.0 * torch.norm(v_hat_u - vt_unique, dim=-1).mean().item())
                vd2_mm = float(1000.0 * torch.norm(v_d2, dim=-1).mean().item())
                sz_fl3 = int((sole_anny_z.min(dim=1).values > 0.03).sum().item())
            print(f"[ANNY-S4 step {step:3d}] PVE={pve_mm:.2f}mm | surf_d2={vd2_mm:.2f}mm/f^2 | float>3cm={sz_fl3}", flush=True)

    with torch.no_grad():
        R_est_final = roma.special_gramschmidt(rot6d_var.reshape(T, len(estimated_joint_ids), 3, 2))
        poses_final = pose_base.clone()
        poses_final[:, est_ids_t, :3, :3] = R_est_final
        poses_final[:, 0, :3, 3] = root_t_var

    print(f"[ANNY-S4] Done in {time.time() - t_jopt:.1f}s (total ANNY {time.time() - t_anny:.1f}s)", flush=True)

    # §6.3 Evaluate 100% Apache-2.0 Native ANNY Mesh (13,718 verts, 27,420 tris)
    anny_native = anny.Anny(
        rig="anny",
        topology="anny",
        local_changes="default",
        facial_actions="none",
        pose_parameterization="local-bone",
    ).to(device=device, dtype=dtype)

    out_verts = []
    out_bodykun_joints = []
    native_bone_map = {lbl: idx for idx, lbl in enumerate(anny_native.bone_labels)}
    # 13 semantic Body-kun articulation joints in strict Apache-2.0 ANNY native rig space:
    #   [L_shoulder, R_shoulder, L_elbow, R_elbow, L_wrist, R_wrist,
    #    L_hip, R_hip, L_knee, R_knee, L_ankle, R_ankle, waist]
    BODYKUN_BONE_SPEC = [
        ("shoulder_L", ("upperarm01.L", "shoulder01.L")),
        ("shoulder_R", ("upperarm01.R", "shoulder01.R")),
        ("elbow_L", ("lowerarm01.L",)),
        ("elbow_R", ("lowerarm01.R",)),
        ("wrist_L", ("wrist.L", "lowerarm02.L")),
        ("wrist_R", ("wrist.R", "lowerarm02.R")),
        ("hip_L", ("upperleg01.L", "pelvis.L")),
        ("hip_R", ("upperleg01.R", "pelvis.R")),
        ("knee_L", ("lowerleg01.L", "upperleg02.L")),
        ("knee_R", ("lowerleg01.R", "upperleg02.R")),
        ("ankle_L", ("foot.L", "lowerleg02.L")),
        ("ankle_R", ("foot.R", "lowerleg02.R")),
        ("waist", ("spine03", "spine04")),
    ]
    bodykun_bone_ids = [
        next((native_bone_map[c] for c in cands if c in native_bone_map), -1) for _, cands in BODYKUN_BONE_SPEC
    ]
    can_export_bodykun = all(bid >= 0 for bid in bodykun_bone_ids)
    with torch.no_grad():
        for start in range(0, T, chunk):
            end = min(start + chunk, T)
            b = end - start
            p_batch = poses_final[start:end]
            pheno_batch = {k: torch.full((b,), v, device=device, dtype=dtype) for k, v in render_pheno.items()}
            out = anny_native(
                pose_parameters=p_batch,
                phenotype_kwargs=pheno_batch,
                pose_parameterization="local-bone",
            )
            out_verts.append(out["vertices"].detach().cpu().numpy())
            if can_export_bodykun and "bone_poses" in out:
                bp_sel = out["bone_poses"][:, bodykun_bone_ids, :3, 3].detach().cpu().numpy()
                out_bodykun_joints.append(bp_sel)

    anny_verts = anny_to_w_np(np.concatenate(out_verts, axis=0).astype(np.float32))
    bodykun_joints_w = (
        anny_to_w_np(np.concatenate(out_bodykun_joints, axis=0).astype(np.float32))
        if (can_export_bodykun and out_bodykun_joints)
        else None
    )
    native_min_z_per_f = anny_verts[:, :, 2].min(axis=1)
    native_floor_off = float(np.percentile(native_min_z_per_f, 10.0))
    anny_verts[:, :, 2] -= native_floor_off
    joints_w_scaled[:, :, 2] -= native_floor_off
    if bodykun_joints_w is not None:
        bodykun_joints_w[:, :, 2] -= native_floor_off

    dip = np.minimum(0.0, anny_verts[:, :, 2].min(axis=1))
    lift_applied = np.zeros((T,), dtype=np.float32)
    if dip.min() < -0.002:
        lift_applied = (-dip).astype(np.float32)
        anny_verts[:, :, 2] += lift_applied[:, None]
        joints_w_scaled[:, :, 2] += lift_applied[:, None]
        if bodykun_joints_w is not None:
            bodykun_joints_w[:, :, 2] += lift_applied[:, None]

    total_native_z = (native_floor_off - lift_applied).astype(np.float32)
    z_vec_native = np.stack([np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32), total_native_z], axis=-1)
    t_cw_final_np = t_cw_scaled_np + np.einsum("tab,tb->ta", R_cw_sm_np, z_vec_native)

    C_bl_anim, R_bl_anim = extrinsics_to_blender_camera(R_cw_sm_np, t_cw_final_np)

    raw_faces = (
        anny_native.faces.detach().cpu().numpy()
        if hasattr(anny_native.faces, "detach")
        else np.asarray(anny_native.faces)
    )
    tri_faces = triangulate_faces(raw_faces)

    # Quantitative QA Telemetry (turn-invariant sagittal spine lean & generic hand-contact metrics)
    min_z_f = anny_verts[:, :, 2].min(axis=1)
    float_gt_3cm = int((min_z_f > 0.03).sum())
    pen_lt_m05cm = int((min_z_f < -0.005).sum())
    v_d2_anny = np.linalg.norm(np.diff(anny_verts, n=2, axis=0), axis=-1) * 1000.0
    j_d2_w = np.linalg.norm(np.diff(joints_w_scaled, n=2, axis=0), axis=-1) * 1000.0

    spine_vec = joints_w_scaled[:, 12] - joints_w_scaled[:, 0]
    pelvis_fwd_xy = Rg_opt_np[:, :2, 2].copy()
    pelvis_fwd_xy /= np.maximum(np.linalg.norm(pelvis_fwd_xy, axis=-1, keepdims=True), 1e-6)
    sagittal_proj = np.sum(spine_vec[:, :2] * pelvis_fwd_xy, axis=-1)
    lean_deg = np.degrees(np.arctan2(sagittal_proj, np.maximum(spine_vec[:, 2], 1e-4)))

    palm_L_f = 0.5 * (J55_w_np[:, 20] + J55_w_np[:, 28]) * s_h
    palm_R_f = 0.5 * (J55_w_np[:, 21] + J55_w_np[:, 43]) * s_h
    g_inter_active = g_inter_np > 0.5
    hand_contact_frames = int(g_inter_active.sum())
    hand_contact_dist_cm: Optional[float] = (
        float(np.linalg.norm(palm_L_f[g_inter_active] - palm_R_f[g_inter_active], axis=-1).mean() * 100.0)
        if hand_contact_frames > 0
        else None
    )

    fx_med = float(np.median(K_np[:, 0, 0]))
    fy_med = float(np.median(K_np[:, 1, 1]))

    qa_summary = {
        "n_frames": int(T),
        "fps": float(fps),
        "preset": args.preset,
        "float_gt_3cm_frames": float_gt_3cm,
        "min_z_max_cm": float(min_z_f.max() * 100.0),
        "min_z_min_cm": float(min_z_f.min() * 100.0),
        "pen_lt_m05cm_frames": pen_lt_m05cm,
        "l_wri_d2_max_mm": float(j_d2_w[:, 20].max()),
        "r_wri_d2_max_mm": float(j_d2_w[:, 21].max()),
        "l_ank_d2_max_mm": float(j_d2_w[:, 7].max()),
        "r_ank_d2_max_mm": float(j_d2_w[:, 8].max()),
        "anny_v_d2_mean_mm": float(v_d2_anny.mean()),
        "anny_v_d2_max_mm": float(v_d2_anny.max()),
        "spine_lean_mean_deg": float(lean_deg.mean()),
        "spine_lean_abs_mean_deg": float(np.abs(lean_deg).mean()),
        "hand_contact_frames": hand_contact_frames,
        "hand_contact_palm_dist_cm": hand_contact_dist_cm,
        "s_h": float(s_h),
    }

    print("\n================ [QA ACCEPTANCE GATES v4] ================", flush=True)
    print(f"  1. Foot float >3cm frames : {float_gt_3cm:3d} / {T}  (max={min_z_f.max()*100:+.2f}cm)", flush=True)
    print(f"  2. Foot pen <-0.5cm frames: {pen_lt_m05cm:3d} / {T}  (min={min_z_f.min()*100:+.2f}cm)", flush=True)
    print(f"  3. Wrist d2 max           : L={j_d2_w[:,20].max():.1f}, R={j_d2_w[:,21].max():.1f} mm/f^2", flush=True)
    print(f"  4. ANNY verts d2 mean     : {v_d2_anny.mean():.2f} mm/f^2 (max={v_d2_anny.max():.1f})", flush=True)
    print(f"  5. Sagittal spine lean    : mean={lean_deg.mean():+.2f} deg (|mean|={np.abs(lean_deg).mean():.2f} deg)", flush=True)
    if hand_contact_dist_cm is not None:
        print(f"  6. Hand contact palm dist : {hand_contact_dist_cm:.2f} cm ({hand_contact_frames} active frames)", flush=True)
    else:
        print("  6. Hand contact palm dist : N/A (0 active two-hand contact frames)", flush=True)

    if args.output_qa:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_qa)), exist_ok=True)
        with open(args.output_qa, "w") as jf:
            json.dump(qa_summary, jf, indent=2)

    meta = {
        "model": "NAVER ANNY v0.6+ (Apache-2.0, MotionLock v4 World-Grounded + FootContact + 42-kpt Hand + SwingTwist)",
        "mesh_license": "Apache-2.0 (NAVER Corp. ANNY)",
        "code_license": "MIT (blackai-dev/motionlock)",
        "preset": args.preset,
        "phenotype": render_pheno,
        "fps": fps,
        "fx_px": fx_med,
        "fy_px": fy_med,
        "src_w": W_vid,
        "src_h": H_vid,
        "qa": qa_summary,
    }
    head_vertices_np = None
    try:
        from anny.face_segmentation import get_face_segmentation_mask

        _head_labels = [
            "head",
            "eye_cavity.R",
            "eye_cavity.L",
            "mouth_cavity",
            "eye_front.L",
            "eye_back.L",
            "eye_front.R",
            "eye_back.R",
            "tongue",
        ]
        _head_fmask = get_face_segmentation_mask(anny_native, _head_labels).cpu().numpy()
        head_vertices_np = np.unique(tri_faces[_head_fmask]).astype(np.int32)
    except Exception as _e:
        print(f"[ANNY] Optional head_vertices segmentation export skipped: {_e}", flush=True)

    export_payload = {
        "verts": anny_verts,
        "faces": tri_faces,
        "root_traj": joints_w_scaled[:, 0, :].astype(np.float32),
        "cam_loc_anim": C_bl_anim,
        "cam_rot_anim": R_bl_anim,
        "fps": np.array([fps], dtype=np.float32),
        "cam_intrinsics": np.array([fx_med, fy_med, W_vid, H_vid], dtype=np.float32),
        "meta_json": np.array([json.dumps(meta)]),
    }
    if head_vertices_np is not None and head_vertices_np.size >= 24:
        export_payload["head_vertices"] = head_vertices_np
    if bodykun_joints_w is not None:
        export_payload["bodykun_joints"] = bodykun_joints_w.astype(np.float32)
        export_payload["bodykun_joint_names"] = np.array([name for name, _ in BODYKUN_BONE_SPEC])
    validate_apache2_anny_export_payload(export_payload)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_npz)), exist_ok=True)
    np.savez_compressed(args.output_npz, **export_payload)
    print(f"[ANNY] Saved 100% Apache-2.0 {args.output_npz}: verts={anny_verts.shape}, faces={tri_faces.shape}", flush=True)

    del anny_smplx, anny_native, fitter, poses_final, vt_all_anny, vt_unique
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.skip_blender:
        print(f"\n[DONE v4 (--skip-blender)] Elapsed = {time.time() - t0_all:.1f}s -> {args.output_npz}", flush=True)
        return

    # -----------------------------------------------------------------------
    # Stage 5: Headless Blender 4.2.10 Cycles GPU Studio Render
    # -----------------------------------------------------------------------
    print("\n================ [STAGE 5/5] Blender 4.2 Cycles GPU Sculptural Studio Render =================", flush=True)
    blender_bin = os.environ.get("BLENDER_BIN", "/content/blender-4.2.10-linux-x64/blender")
    if not os.path.isfile(blender_bin):
        run_cmd(
            "curl -fSL --retry 3 https://download.blender.org/release/Blender4.2/blender-4.2.10-linux-x64.tar.xz -o /content/blender.tar.xz "
            "&& tar -xf /content/blender.tar.xz -C /content && rm -f /content/blender.tar.xz",
            "install-blender-4.2",
        )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    blender_py_candidates = [
        os.path.join(script_dir, "blender_studio_anny.py"),
        os.path.join(script_dir, "blender_studio_whitemodel_v4.py"),
        "/content/blender_studio_anny.py",
        "/content/blender_studio_whitemodel_v4.py",
    ]
    blender_py = next((p for p in blender_py_candidates if os.path.isfile(p)), "")
    if not blender_py:
        raise FileNotFoundError("Could not locate blender_studio_anny.py for Stage 5 rendering")

    out_frames = "/content/frames_v4_anny"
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
    run_cmd(f"{blender_bin} --background --python-exit-code 1 --python {blender_py}", "blender-cycles-render-v4", env=b_env)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_mp4)), exist_ok=True)
    run_cmd(
        f"ffmpeg -y -v error -framerate {int(round(fps))} -i {out_frames}/frame_%04d.png "
        f"-c:v libx264 -pix_fmt yuv420p -crf 17 -preset medium -movflags +faststart {args.output_mp4}",
        "encode-v4-mp4",
    )
    print(f"\n[ALL DONE v4] Total elapsed = {time.time() - t0_all:.1f}s -> {args.output_mp4}", flush=True)


if __name__ == "__main__":
    main()
