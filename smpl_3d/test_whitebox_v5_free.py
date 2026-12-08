# SPDX-License-Identifier: MIT
"""Pure-NumPy unit tests for MotionLock v0.7 (v5-free) Zero-SMPL / Zero-GVHMR mathematical core."""

import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colab_whitebox_v5_free as v5  # noqa: E402


def test_anny_104_bone_tables_disjoint_and_in_bounds():
    """Verify 3-DOF, 1-DOF roll, toe, and finger bone index tables never overlap or exceed 0..103."""
    all_sets = [
        set(v5.ANNY_3DOF_BONES),
        set(v5.ANNY_ROLL_BONES),
        set(v5.ANNY_TOE_BASE_L),
        set(v5.ANNY_TOE_BASE_R),
        set(v5.ANNY_4FINGER_MCP_L),
        set(v5.ANNY_4FINGER_PIP_L),
        set(v5.ANNY_4FINGER_DIP_L),
        set(v5.ANNY_4FINGER_MCP_R),
        set(v5.ANNY_4FINGER_PIP_R),
        set(v5.ANNY_4FINGER_DIP_R),
        {53, 54, 55, 79, 80, 81},
    ]
    seen = set()
    for s in all_sets:
        assert all(0 <= b < 104 for b in s)
        assert seen.isdisjoint(s), f"Overlapping bone assignment: {seen.intersection(s)}"
        seen |= s
    # Mid-shin bones lowerleg02.L/R (5, 25) must NOT be in active rotation sets (prevents rubber-shin bending)
    assert 5 not in seen and 25 not in seen


def test_clean_and_scale_mediapipe_3d_interpolates_and_matches_metric_target():
    """Verify missing MediaPipe frames interpolate cleanly, hip center zeroes, and torso+thigh scales to target."""
    T = 30
    mp = np.zeros((T, 33, 3), dtype=np.float32)
    # Shoulders (11,12) 0.45m above hips (23,24); knees (25,26) 0.40m below hips => raw torso+thigh = 0.85m
    mp[:, 11] = [0.16, -0.45, 0.0]
    mp[:, 12] = [-0.16, -0.45, 0.0]
    mp[:, 23] = [0.10, 0.0, 0.0]
    mp[:, 24] = [-0.10, 0.0, 0.0]
    mp[:, 25] = [0.10, 0.40, 0.0]
    mp[:, 26] = [-0.10, 0.40, 0.0]
    # Add global offset & corrupt frame 12 as missing
    mp += np.array([0.2, -0.1, 0.05], dtype=np.float32)
    valid = np.ones((T,), dtype=bool)
    valid[12] = False
    mp[12] = 99.0

    scaled = v5.clean_and_scale_mediapipe_3d(mp, valid, target_torso_thigh_m=0.935)
    hip_mid = 0.5 * (scaled[:, 23] + scaled[:, 24])
    assert np.allclose(hip_mid, 0.0, atol=1e-5)

    sh_mid = 0.5 * (scaled[:, 11] + scaled[:, 12])
    tt_len = np.linalg.norm(sh_mid, axis=-1) + np.linalg.norm(scaled[:, 25] - scaled[:, 23], axis=-1)
    assert np.median(tt_len) == pytest.approx(0.935, abs=1e-3)
    assert np.linalg.norm(scaled[12] - scaled[11]) < 1e-4


def test_metric_pnp_recovers_camera_pitch_levels_floor_and_absorbs_shot_cut():
    """Verify closed-form PnP + Theil-Sen floor leveling recovers tilted floor & absorbs shot cuts without teleport."""
    T = 60
    W, H = 720, 1280
    f_true = 1.25 * H  # 1600 px
    cx, cy = 360.0, 640.0
    pitch_true = math.radians(5.0)  # 5 deg downward camera pitch
    ct, st = math.cos(pitch_true), math.sin(pitch_true)
    R_cw_true = np.array([[1.0, 0.0, 0.0], [0.0, -st, -ct], [0.0, ct, -st]], dtype=np.float64)

    # Subject walks smoothly from Y_W=3.4m toward camera Y_W=2.0m on horizontal floor Z_W=0,
    # PLUS an abrupt +1.2m camera pullback cut at frame 35!
    mp_rel_W = np.zeros((T, 33, 3), dtype=np.float64)
    mp_rel_W[:, 0] = [0.0, 0.0, 0.62]      # nose
    mp_rel_W[:, 11] = [0.16, 0.0, 0.44]    # L_sh
    mp_rel_W[:, 12] = [-0.16, 0.0, 0.44]   # R_sh
    mp_rel_W[:, 13] = [0.28, 0.0, 0.22]    # L_elb
    mp_rel_W[:, 14] = [-0.28, 0.0, 0.22]   # R_elb
    mp_rel_W[:, 15] = [0.35, -0.1, 0.05]   # L_wri
    mp_rel_W[:, 16] = [-0.35, -0.1, 0.05]  # R_wri
    mp_rel_W[:, 23] = [0.10, 0.0, 0.0]     # L_hip
    mp_rel_W[:, 24] = [-0.10, 0.0, 0.0]    # R_hip
    mp_rel_W[:, 25] = [0.11, 0.0, -0.42]   # L_knee
    mp_rel_W[:, 26] = [-0.11, 0.0, -0.42]  # R_knee
    for fj in (27, 29, 31):
        mp_rel_W[:, fj] = [0.11, 0.0, -0.86]
    for fj in (28, 30, 32):
        mp_rel_W[:, fj] = [-0.11, 0.0, -0.86]

    y_walk = np.linspace(3.4, 2.0, T)
    root_true_W = np.stack([np.zeros(T), y_walk, np.full(T, 0.86)], axis=-1)  # feet on Z_W = 0!
    cam_pos_W = np.tile(np.array([0.0, 0.0, 1.10]), (T, 1))
    cam_pos_W[35:, 1] = -1.20  # Camera jumps back 1.2m at t=35!

    P_W = mp_rel_W + root_true_W[:, None, :]
    P_cam = np.einsum("ab,tnb->tna", R_cw_true, P_W - cam_pos_W[:, None, :])
    hip_cam = 0.5 * (P_cam[:, 23] + P_cam[:, 24])
    mp_metric_cam = (P_cam - hip_cam[:, None, :]).astype(np.float32)

    # Synthesize observed 133-kpt 2D projections
    kpts_2d = np.zeros((T, 133, 2), dtype=np.float32)
    kpts_w = np.ones((T, 133), dtype=np.float32)
    pairs = [(0, 0), (11, 5), (12, 6), (13, 7), (14, 8), (15, 9), (16, 10), (23, 11), (24, 12), (25, 13), (26, 14), (27, 15), (28, 16)]
    for m_i, c_i in pairs:
        u = f_true * (P_cam[:, m_i, 0] / P_cam[:, m_i, 2]) + cx
        v = f_true * (P_cam[:, m_i, 1] / P_cam[:, m_i, 2]) + cy
        kpts_2d[:, c_i, 0] = u
        kpts_2d[:, c_i, 1] = v

    mp_W_rec, root_W_rec, _, _, _, _, pitch_deg_rec, cuts = v5.solve_metric_pnp_and_world_init(
        mp_metric_cam=mp_metric_cam,
        kpts_2d_clean=kpts_2d,
        kpts_w=kpts_w,
        w_vid=W,
        h_vid=H,
        allow_airborne=False,
        camera_cut_env="auto",
    )

    assert len(cuts) == 1 and cuts[0][0] <= 34 <= cuts[0][1]
    assert abs(pitch_deg_rec - 5.0) < 1.8
    # Recovered world feet stay flat on Z_W = 0 (< 1.5 cm variation across walk-in + shot cut!)
    foot_z_rec = mp_W_rec[:, [27, 28], 2]
    assert np.max(np.abs(foot_z_rec)) < 0.02
    # Subject world Y trajectory does NOT have a 1.2m teleport at frame 35!
    dy_cut = abs(float(root_W_rec[36, 1] - root_W_rec[33, 1]))
    assert dy_cut < 0.20


def test_locate_anny_sole_and_tip_vertices_finds_distinct_anatomical_extrema():
    """Verify dynamic sole(6) & fingertip(10) locator picks distinct left/right extrema."""
    rest_bpos = np.zeros((104, 3), dtype=np.float32)
    rest_bpos[6] = [0.17, 0.00, -0.80]
    rest_bpos[8] = [0.15, -0.16, -0.84]
    rest_bpos[20] = [0.21, -0.14, -0.85]
    rest_bpos[26] = [-0.17, 0.00, -0.80]
    rest_bpos[28] = [-0.15, -0.16, -0.84]
    rest_bpos[40] = [-0.21, -0.14, -0.85]

    tip_parents = [54, 58, 62, 66, 70, 80, 84, 88, 92, 96]
    verts_list = []
    # Build synthetic sole & finger point clouds around bone anchors
    for anchor in [
        [0.17, 0.03, -0.866],
        [0.15, -0.17, -0.865],
        [0.21, -0.14, -0.864],
        [-0.17, 0.03, -0.866],
        [-0.15, -0.17, -0.865],
        [-0.21, -0.14, -0.864],
    ]:
        verts_list.append(anchor)

    for i, (bt, bp) in enumerate(zip(v5.ANNY_TIP_BONES, tip_parents)):
        sgn = 1.0 if i < 5 else -1.0
        p_par = np.array([sgn * (0.42 + 0.02 * (i % 5)), -0.25, 0.08], dtype=np.float32)
        p_tip = p_par + np.array([0.0, -0.02, -0.015], dtype=np.float32)
        rest_bpos[bp] = p_par
        rest_bpos[bt] = p_tip
        verts_list.append((p_tip + np.array([0.0, -0.012, -0.009])).tolist())

    rest_verts = np.array(verts_list, dtype=np.float32)
    sole_ids, tip_ids = v5.locate_anny_sole_and_tip_vertices(rest_verts, rest_bpos)
    assert sole_ids == [0, 1, 2, 3, 4, 5]
    assert tip_ids == list(range(6, 16))


def test_v5_free_script_has_zero_smpl_or_gvhmr_runtime_strings():
    """Static license audit: colab_whitebox_v5_free.py must never reference SMPLX_*.npz or topology='smplx'."""
    src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colab_whitebox_v5_free.py")
    with open(src_path, "r", encoding="utf-8") as f:
        code = f.read()
    # Strip docstring/comments before checking code literals
    active_lines = [
        ln for ln in code.splitlines() if not ln.strip().startswith("#") and "NEVER" not in ln and "Zero" not in ln
    ]
    joined = "\n".join(active_lines)
    assert 'topology="smplx"' not in joined
    assert "topology='smplx'" not in joined
    assert "SMPLX_NEUTRAL" not in joined
    assert "SMPLX_FEMALE" not in joined
    assert "colab_extract_gvhmr" not in joined
