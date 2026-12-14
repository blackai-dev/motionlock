# SPDX-License-Identifier: MIT
"""Pure-NumPy unit tests for MotionLock v0.6 (v4) whitebox mathematical invariants & license guards."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import colab_whitebox_v4_anny as v4  # noqa: E402


def test_gvhmr_global_incam_extrinsic_identity_with_time_varying_pregrounding():
    """Verify §1.1-1.2 closed-form extrinsics preserve exact 3D camera coordinates even under time-varying Z drift."""
    rng = np.random.default_rng(2026)
    T = 60
    R_go_gl = v4.rotvec_to_rotmat_np(rng.normal(scale=0.4, size=(T, 3)))
    R_cam_true = v4.rotvec_to_rotmat_np(rng.normal(scale=0.15, size=(T, 3)))
    R_go_in = np.einsum("tab,tbc->tac", R_cam_true, R_go_gl)

    J0_rest = np.array([0.001, -0.338, 0.014], dtype=np.float64)
    tr_gl = rng.normal(scale=0.3, size=(T, 3))
    t_cam_true = np.stack([rng.normal(0.0, 0.05, T), rng.normal(0.1, 0.05, T), np.linspace(1.6, 3.4, T)], axis=-1)
    tr_in = np.einsum("tab,tb->ta", R_cam_true, J0_rest[None, :] + tr_gl) + t_cam_true - J0_rest[None, :]

    # Simulate walk-in +30cm time-varying pre-grounding shift (Bug A regression test)
    z_shift_t = 0.04 + 0.30 * np.exp(-np.arange(T) / 15.0)
    R_go_W, tr_W, R_cw, t_cw, _, _ = v4.decompose_gvhmr_world_and_extrinsics(
        R_go_gl, tr_gl, R_go_in, tr_in, J0_rest, z_shift_t=z_shift_t
    )

    # Check any arbitrary body vertex v_local relative to pelvis J0_rest across all T frames
    v_local = rng.normal(scale=0.5, size=(T, 3))
    X_incam_direct = J0_rest[None, :] + tr_in + np.einsum("tab,tb->ta", R_go_in, v_local)
    X_world = J0_rest[None, :] + tr_W + np.einsum("tab,tb->ta", R_go_W, v_local)
    X_incam_via_W = np.einsum("tab,tb->ta", R_cw, X_world) + t_cw

    assert np.max(np.linalg.norm(X_incam_via_W - X_incam_direct, axis=-1)) < 1e-6


def test_blender_camera_matrix_det_and_axes():
    """Verify §1.3 OpenCV -> Blender camera matrix is proper SO(3) and -Z_bl aligns with +Z_cv."""
    rng = np.random.default_rng(7)
    R_cw = v4.rotvec_to_rotmat_np(rng.normal(scale=0.3, size=(12, 3))).astype(np.float32)
    t_cw = rng.normal(size=(12, 3)).astype(np.float32)

    C_bl, R_bl = v4.extrinsics_to_blender_camera(R_cw, t_cw)
    assert C_bl.shape == (12, 3)
    assert R_bl.shape == (12, 3, 3)

    dets = np.linalg.det(R_bl)
    assert np.allclose(dets, 1.0, atol=1e-5)

    # Blender camera optical look direction is local -Z = -R_bl[:, :, 2]; must match OpenCV +Z in world = R_cw^T @ [0,0,1]
    look_bl = -R_bl[:, :, 2]
    look_cv = R_cw[:, 2, :]
    assert np.allclose(look_bl, look_cv, atol=1e-5)

    # Camera center C_bl projected back into OpenCV camera frame must equal (0, 0, 0)
    origin_cv = np.einsum("tab,tb->ta", R_cw, C_bl) + t_cw
    assert np.allclose(origin_cv, 0.0, atol=1e-5)


def test_forearm_swing_twist_joint_and_palm_invariance():
    """Verify §5.1 65/35 forearm Swing-Twist split leaves wrist position and global hand rotation 100% invariant."""
    rng = np.random.default_rng(99)
    T = 40
    R_sh = v4.rotvec_to_rotmat_np(rng.normal(scale=0.6, size=(T, 3)))
    R_elb = v4.rotvec_to_rotmat_np(rng.normal(scale=0.7, size=(T, 3)))
    # Include extreme +/- 160 deg forearm pronation-supination twists
    twist_angles = np.linspace(-2.8, 2.8, T)
    u_forearm = np.array([0.2274, 0.0075, 0.0041], dtype=np.float64)
    u_unit = u_forearm / np.linalg.norm(u_forearm)
    R_wri = v4.rotvec_to_rotmat_np(twist_angles[:, None] * u_unit[None, :] + rng.normal(scale=0.25, size=(T, 3)))

    p_elb = rng.normal(size=(T, 3))
    p_wri_before = p_elb + np.einsum("tab,b->ta", R_sh @ R_elb, u_forearm)
    G_hand_before = R_sh @ R_elb @ R_wri

    R_elb_new, R_wri_new = v4.decompose_forearm_swing_twist_np(R_elb, R_wri, u_forearm, alpha=0.65)
    p_wri_after = p_elb + np.einsum("tab,b->ta", R_sh @ R_elb_new, u_forearm)
    G_hand_after = R_sh @ R_elb_new @ R_wri_new

    assert np.max(np.linalg.norm(p_wri_after - p_wri_before, axis=-1)) < 1e-10
    assert np.max(np.abs(G_hand_after - G_hand_before)) < 1e-10


def test_simcc_quantile_sliding_foot_gate_and_hampel_spike_rejection():
    """Verify §3.1-3.2 handles full->half->full foot visibility and zeroes 200px 2-frame blur spikes."""
    T = 90
    h_vid = 1280
    kpts_2d = np.zeros((T, 133, 2), dtype=np.float32)
    kpts_sc = np.full((T, 133), 5.0, dtype=np.float32)  # SimCC ~5.0 clean scale

    # Smooth sinusoidal wrist motion on joint 9 (L_wrist) + 220px 2-frame outlier at t=30..31
    t_ax = np.arange(T, dtype=np.float32)
    kpts_2d[:, 9, 0] = 360.0 + 40.0 * np.sin(t_ax * 0.1)
    kpts_2d[:, 9, 1] = 600.0 + 30.0 * np.cos(t_ax * 0.1)
    true_f30 = kpts_2d[30, 9].copy()
    kpts_2d[30, 9] += np.array([180.0, -160.0], dtype=np.float32)

    # Feet (15..22): visible in [0..25] and [60..89], cropped/low-SimCC in middle closeup [26..59]
    kpts_2d[:, 15:23, 0] = 350.0
    kpts_2d[:, 15:23, 1] = 1100.0
    kpts_sc[26:60, 15:23] = 1.4  # foreground/crop hallucination score (< 0.55 * S90_body)

    clean_2d, w_out, gated, s90, _ = v4.calibrate_and_clean_keypoints_2d(
        kpts_2d, kpts_sc, h_vid=h_vid, fps=30.0, foot_start_frame_env="auto"
    )

    assert s90 == pytest.approx(5.0, abs=0.1)
    assert gated["body"] >= 1
    assert w_out[30, 9] == 0.0
    assert np.linalg.norm(clean_2d[30, 9] - true_f30) < 12.0

    # Full-body start & end keep high foot weight; middle half-body closeup is strictly gated to 0
    assert w_out[10, 15:23].mean() > 0.85
    assert np.all(w_out[30:56, 15:23] == 0.0)
    assert w_out[75, 15:23].mean() > 0.85


def test_multi_cut_camera_detection_and_zero_roll_smoothing():
    """Verify multi-cut camera detector finds multiple shot cuts and enforces zero horizon roll."""
    T = 120
    t_cw = np.zeros((T, 3), dtype=np.float64)
    t_cw[:, 2] = 1.6
    t_cw[40:80, 2] = 3.2  # Cut #1 at f=39->40 (+1.6m)
    t_cw[80:, 2] = 2.0    # Cut #2 at f=79->80 (-1.2m)

    cuts = v4.detect_camera_cuts(t_cw, "auto")
    assert len(cuts) == 2
    assert cuts[0][0] <= 39 <= cuts[0][1]
    assert cuts[1][0] <= 79 <= cuts[1][1]

    # Tilted camera with 8 deg Dutch roll -> smoothed extrinsics must have zero world-Z component on camera +X axis
    R_cw = v4.rotvec_to_rotmat_np(np.tile([0.08, -0.05, 0.14], (T, 1)))
    # Rotate so OpenCV +Z looks roughly along +Y_W (standard studio orientation)
    M_base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    R_cw_studio = np.einsum("tab,bc->tac", R_cw, M_base)
    R_sm, _ = v4.smooth_camera_extrinsics(R_cw_studio, t_cw, cut_windows=cuts)
    # Row 0 of R_sm is camera +X (right) vector in world space; zero roll => Z_W component == 0
    assert np.allclose(R_sm[:, 0, 2], 0.0, atol=1e-6)


def test_projective_height_scaling_2d_pixel_invariance():
    """Verify §6.1 scaling world vertices and t_cw identically by s_h keeps 2D pixel projections identical."""
    rng = np.random.default_rng(123)
    T, N = 15, 30
    verts_w = rng.uniform(-0.8, 0.8, size=(T, N, 3)).astype(np.float32)
    verts_w[..., 2] += 1.0
    R_cw = v4.rotvec_to_rotmat_np(rng.normal(scale=0.1, size=(T, 3))).astype(np.float32)
    M_base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    R_cw = np.einsum("tab,bc->tac", R_cw, M_base)
    t_cw = np.tile(np.array([0.05, 0.9, 2.5], dtype=np.float32), (T, 1))
    K = np.array([[1400.0, 0.0, 360.0], [0.0, 1400.0, 640.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    def proj(vw, tcw):
        xc = np.einsum("tab,tnb->tna", R_cw, vw) + tcw[:, None, :]
        p = np.einsum("ab,tnb->tna", K, xc)
        return p[..., :2] / p[..., 2:3]

    uv_orig = proj(verts_w, t_cw)
    for s_h in (0.84, 1.03, 1.22):
        vw_s, tcw_s = v4.apply_projective_height_scale(verts_w, t_cw, s_h)
        uv_scaled = proj(vw_s, tcw_s)
        assert np.max(np.abs(uv_scaled - uv_orig)) < 1e-3


def test_all_presets_including_male_and_resolution_auto():
    """Verify Bug B fix: athletic_male and all presets resolve properly, and RES_W/RES_H auto-matches aspect."""
    fitted = {"gender": 0.92, "age": 0.52, "muscle": 0.30, "weight": 0.35, "height": 0.55, "proportions": 0.55}
    male = v4.resolve_phenotypes("athletic_male", fitted_pheno=fitted)
    assert male["gender"] == pytest.approx(0.0)
    assert male["muscle"] > 0.65

    idol = v4.resolve_phenotypes("idol_slim", fitted_pheno=fitted, overrides={"height": 0.80})
    assert idol["gender"] == pytest.approx(1.0)
    assert idol["height"] == pytest.approx(0.80)

    # Landscape 1920x1080 -> 1280x720; Portrait 1080x1920 -> 720x1280
    assert v4.resolve_render_resolution("auto", "auto", 1920, 1080) == (1280, 720)
    assert v4.resolve_render_resolution("auto", "auto", 1080, 1920) == (720, 1280)


def test_apache2_export_license_guard_blocks_smplx_leak():
    """Verify §6.3 export contract accepts 13,718-vert ANNY payload and blocks SMPL-X/MANO keys or topology."""
    valid_payload = {
        "verts": np.zeros((4, 13718, 3), dtype=np.float32),
        "faces": np.zeros((27420, 3), dtype=np.int32),
    }
    v4.validate_apache2_anny_export_payload(valid_payload)

    with pytest.raises(ValueError, match="forbidden SMPL/MANO keys"):
        bad_keys = dict(valid_payload, betas=np.zeros((10,), dtype=np.float32))
        v4.validate_apache2_anny_export_payload(bad_keys)

    with pytest.raises(ValueError, match="13718"):
        smplx_mesh = {
            "verts": np.zeros((4, 10475, 3), dtype=np.float32),
            "faces": np.zeros((20908, 3), dtype=np.int32),
        }
        v4.validate_apache2_anny_export_payload(smplx_mesh)


def test_cervical_anatomy_barrier_allows_natural_pose_and_blocks_chin_burial_or_exorcist_yaw():
    """Verify cervical ROM barrier is zero for natural dance head turns and strongly penalizes impossible angles."""
    torch = pytest.importorskip("torch")

    def _rot(axis, deg):
        rv = np.zeros((1, 3), dtype=np.float32)
        rv[0, axis] = np.radians(deg)
        return torch.from_numpy(v4.rotvec_to_rotmat_np(rv).astype(np.float32))

    eye = _rot(0, 0.0)
    # 1. Neutral and natural dance poses (18 deg chin-down, 45 deg yaw, 20 deg roll) -> zero penalty
    assert float(v4.cervical_anatomy_barrier_loss(eye, eye)) == pytest.approx(0.0, abs=1e-7)
    assert float(v4.cervical_anatomy_barrier_loss(_rot(0, 10.0), _rot(0, 8.0))) == pytest.approx(0.0, abs=1e-6)
    assert float(v4.cervical_anatomy_barrier_loss(_rot(1, 22.0), _rot(1, 23.0))) == pytest.approx(0.0, abs=1e-6)
    assert float(v4.cervical_anatomy_barrier_loss(_rot(2, 10.0), _rot(2, 10.0))) == pytest.approx(0.0, abs=1e-6)

    # 2. Chin buried into chest (+45 deg and +75 deg combined forward pitch) -> strong penalty
    assert float(v4.cervical_anatomy_barrier_loss(_rot(0, 25.0), _rot(0, 20.0))) > 0.2
    loss_chin = float(v4.cervical_anatomy_barrier_loss(_rot(0, 40.0), _rot(0, 35.0)))
    assert loss_chin > 0.8

    # 3. Head flung backward (-75 deg combined extension) -> strong penalty
    loss_back = float(v4.cervical_anatomy_barrier_loss(_rot(0, -40.0), _rot(0, -35.0)))
    assert loss_back > 0.4

    # 4. Exorcist yaw (150 deg turn relative to upper chest) -> strong penalty
    loss_yaw = float(v4.cervical_anatomy_barrier_loss(_rot(1, 75.0), _rot(1, 75.0)))
    assert loss_yaw > 1.5

    # 5. Extreme ear-to-shoulder roll (60 deg) -> nonzero penalty
    loss_roll = float(v4.cervical_anatomy_barrier_loss(_rot(2, 30.0), _rot(2, 30.0)))
    assert loss_roll > 0.15


def test_decompose_gvhmr_static_cam_locks_camera_and_preserves_projection_identity():
    """Verify static_cam=True locks zero-roll tripod extrinsics and preserves exact 3D incam identity despite global drift."""
    rng = np.random.default_rng(2027)
    T = 50
    J0_rest = np.array([0.002, -0.31, 0.018], dtype=np.float64)

    # True static camera looking slightly down along +Y_W (OpenCV +Z) with zero roll
    M_base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    R_pitch = v4.rotvec_to_rotmat_np(np.array([[np.radians(-7.0), 0.0, 0.0]]))[0]
    R_cam_true = R_pitch @ M_base
    t_cam_true = np.array([0.04, 0.95, 3.10], dtype=np.float64)

    # Smooth true actor motion in world space
    t_ax = np.linspace(0.0, 1.0, T)
    R_actor_true = v4.rotvec_to_rotmat_np(np.column_stack([0.08 * np.sin(6 * t_ax), 0.05 * np.cos(4 * t_ax), 1.8 * t_ax]))
    tr_actor_true = np.column_stack([0.12 * np.sin(4 * t_ax), 0.18 * np.cos(3 * t_ax), np.full(T, 0.92)])

    # Exact incam observations through the true static camera
    R_go_in = np.einsum("ab,tbc->tac", R_cam_true, R_actor_true)
    tr_in = np.einsum("ab,tb->ta", R_cam_true, J0_rest[None, :] + tr_actor_true) + t_cam_true[None, :] - J0_rest[None, :]

    # Corrupt GVHMR global head with 10 deg pitch/roll drift + 40cm lateral SLAM snap at t=25
    drift_rv = np.column_stack([np.linspace(0.0, 0.16, T), np.linspace(-0.08, 0.08, T), np.linspace(-0.05, 0.10, T)])
    R_drift = v4.rotvec_to_rotmat_np(drift_rv)
    R_go_gl = np.einsum("tab,tbc->tac", R_drift, R_actor_true)
    tr_gl = tr_actor_true.copy()
    tr_gl[25:, 0] += 0.40
    tr_gl[:, 2] += np.linspace(0.0, 0.35, T)

    # Constant floor offset z_shift -> camera must stay 100% constant, zero-roll, and exact in 3D incam space
    z_const = np.full((T,), 0.12, dtype=np.float64)
    R_go_W, tr_W, R_cw, t_cw, _, _ = v4.decompose_gvhmr_world_and_extrinsics(
        R_go_gl, tr_gl, R_go_in, tr_in, J0_rest, z_shift_t=z_const, static_cam=True
    )

    assert float(np.max(np.abs(R_cw - R_cw[0:1]))) < 1e-12
    assert float(np.max(np.abs(t_cw - t_cw[0:1]))) < 1e-12
    # Zero horizon roll: camera +X (row 0) has zero world-Z component
    assert np.allclose(R_cw[:, 0, 2], 0.0, atol=1e-12)

    # Exact 3D camera-space identity for arbitrary body vertices on every frame
    v_local = rng.normal(scale=0.5, size=(T, 3))
    X_incam_direct = J0_rest[None, :] + tr_in + np.einsum("tab,tb->ta", R_go_in, v_local)
    X_world = J0_rest[None, :] + tr_W + np.einsum("tab,tb->ta", R_go_W, v_local)
    X_incam_via_W = np.einsum("tab,tb->ta", R_cw, X_world) + t_cw
    assert float(np.max(np.linalg.norm(X_incam_via_W - X_incam_direct, axis=-1))) < 1e-6

    # No 40cm phantom jump leaked into world root trajectory at t=24->25
    max_step = float(np.max(np.linalg.norm(np.diff(tr_W, axis=0), axis=-1)))
    assert max_step < 0.04


def test_spine_anatomy_barrier_allows_bow_bend_natural_twist_and_blocks_excess_yaw():
    """Verify lumbar+thoracic spine ROM barrier ignores pure pitch/roll bow/bend and blocks >38 deg axial counter-twist."""

    def _rot_np(axis, deg):
        rv = np.zeros((1, 3), dtype=np.float64)
        rv[0, axis] = np.radians(deg)
        return v4.rotvec_to_rotmat_np(rv)

    eye = _rot_np(0, 0.0)
    # 1. Neutral, 45 deg forward bow (15 deg x 3), 36 deg side bend (12 deg x 3), 33 deg distributed yaw (11 deg x 3) -> zero penalty
    assert v4.spine_anatomy_barrier_loss(eye, eye, eye) == pytest.approx(0.0, abs=1e-12)
    assert v4.spine_anatomy_barrier_loss(_rot_np(0, 15.0), _rot_np(0, 15.0), _rot_np(0, 15.0)) == pytest.approx(0.0, abs=1e-10)
    assert v4.spine_anatomy_barrier_loss(_rot_np(2, 12.0), _rot_np(2, 12.0), _rot_np(2, 12.0)) == pytest.approx(0.0, abs=1e-10)
    assert v4.spine_anatomy_barrier_loss(_rot_np(1, 11.0), _rot_np(1, 11.0), _rot_np(1, 11.0)) == pytest.approx(0.0, abs=1e-10)

    # 2. Combined pitch + roll + moderate 30 deg yaw (swing-twist decoupled) -> still zero
    R_combo = _rot_np(0, 12.0) @ _rot_np(2, 8.0) @ _rot_np(1, 10.0)
    assert v4.spine_anatomy_barrier_loss(R_combo, R_combo, R_combo) == pytest.approx(0.0, abs=1e-10)

    # 3. Excessive axial counter-twist (66 deg total = 22 deg x 3, and 105 deg snap = 35 deg x 3) -> strong penalty
    loss_66 = v4.spine_anatomy_barrier_loss(_rot_np(1, 22.0), _rot_np(1, 22.0), _rot_np(1, 22.0))
    loss_105 = v4.spine_anatomy_barrier_loss(_rot_np(1, 35.0), _rot_np(1, 35.0), _rot_np(1, 35.0))
    assert loss_66 > 0.20
    assert loss_105 > 1.50

    # 4. Single-joint 30 deg twist snap (even with total < 38 deg) -> caught by per-joint twist + cone gate
    loss_single = v4.spine_anatomy_barrier_loss(_rot_np(1, 30.0), eye, eye)
    assert loss_single > 0.04

    # 5. PyTorch parity check when torch is available
    try:
        import torch
    except ImportError:
        return
    t_35 = torch.from_numpy(_rot_np(1, 35.0).astype(np.float32))
    loss_105_t = float(v4.spine_anatomy_barrier_loss(t_35, t_35, t_35).item())
    assert loss_105_t == pytest.approx(loss_105, rel=1e-4)


