# SPDX-License-Identifier: MIT
"""Unit tests for general N-person MotionLock whitebox extraction, shared-world alignment,
track-locked RTMPose matching, Apache-2.0 ANNY export guard, and Blender studio group framing.
Pure-NumPy: requires no Blender, PyTorch, or CUDA.
"""

import numpy as np
import pytest

from smpl_3d.blender_studio_anny import (
    MANNEQUIN_PALETTE,
    compute_actor_visibility_mask,
    compute_group_framing_inputs,
    compute_studio_cam_trajectory,
    resolve_actor_color_names,
    resolve_actor_colors,
)
from smpl_3d.colab_extract_gvhmr import select_multi_person_tracks
from smpl_3d.colab_whitebox_v4_anny import (
    STAGE4_LOSS_WEIGHTS,
    _parse_gvhmr_actors,
    align_actor_incam_to_shared_world,
    build_anny_stage4_vertex_weights,
    compute_actor_ground_anchor_z,
    compute_shared_floor_dip_lift,
    compute_stage2_foot_contact_gates,
    decompose_gvhmr_world_and_extrinsics,
    extrinsics_to_blender_camera,
    match_rtmpose_detections_to_tracks,
    reanchor_npz_static_camera,
    rotvec_to_rotmat_np,
    sanitize_actor_world_trajectory,
    validate_apache2_anny_export_payload,
)


def _make_det_keypoints(cx: float, cy: float, w: float = 120.0, h: float = 340.0, score: float = 4.0):
    """Build synthetic 133-keypoint RTMPose detection centered at (cx, cy)."""
    pts = np.zeros((133, 2), dtype=np.float32)
    scs = np.full((133,), score, dtype=np.float32)
    offsets = np.linspace(-0.4, 0.4, 17, dtype=np.float32)
    for k in range(17):
        pts[k, 0] = cx + (0.25 * w if k % 2 else -0.25 * w)
        pts[k, 1] = cy + offsets[k] * h
    return pts, scs


def test_select_multi_person_tracks_orders_left_to_right_and_filters_noise():
    T, W, H = 30, 1280, 720
    history = []
    for f in range(T):
        frame_dets = [
            # Track 10 (right, largest)
            {"id": 10, "bbx_xyxy": np.array([820.0, 140.0, 1060.0, 640.0], dtype=np.float32)},
            # Track 20 (left, medium, missing frames 12..15 to test interpolation + valid_mask)
            # Track 30 (center, medium)
            {"id": 30, "bbx_xyxy": np.array([500.0, 160.0, 700.0, 620.0], dtype=np.float32)},
            # Track 99 (duplicate overlapping track 10 -> must be IoU-suppressed)
            {"id": 99, "bbx_xyxy": np.array([825.0, 145.0, 1055.0, 635.0], dtype=np.float32)},
            # Track 77 (tiny distant bystander < min_area_ratio -> must be filtered)
            {"id": 77, "bbx_xyxy": np.array([1150.0, 200.0, 1185.0, 270.0], dtype=np.float32)},
        ]
        if not (12 <= f <= 15):
            frame_dets.append(
                {"id": 20, "bbx_xyxy": np.array([160.0 + 2.0 * f, 150.0, 360.0 + 2.0 * f, 630.0], dtype=np.float32)}
            )
        # Track 88 (short 3-frame flicker < min_track_ratio -> must be filtered)
        if f in (5, 6, 7):
            frame_dets.append({"id": 88, "bbx_xyxy": np.array([30.0, 140.0, 210.0, 620.0], dtype=np.float32)})
        history.append(frame_dets)

    tracks_3 = select_multi_person_tracks(history, T, W, H, max_persons=3, min_track_ratio=0.25)
    assert [t["track_id"] for t in tracks_3] == [20, 30, 10], "Selected tracks must be ordered left-to-right"
    assert tracks_3[0]["bbx_xyxy"].shape == (T, 4)
    # Missing frames 12..15 must be marked invalid while remaining finite and interpolated
    vm0 = tracks_3[0]["valid_mask"]
    assert not vm0[12:16].any()
    assert vm0[:12].all() and vm0[16:].all()
    assert np.isfinite(tracks_3[0]["bbx_xyxy"]).all()
    assert tracks_3[0]["bbx_xyxy"][13, 0] > tracks_3[0]["bbx_xyxy"][10, 0]

    # Single-person mode must return only top-1 track (track 10, largest area)
    tracks_1 = select_multi_person_tracks(history, T, W, H, max_persons=1)
    assert len(tracks_1) == 1
    assert tracks_1[0]["track_id"] == 10


def test_align_actor_incam_to_shared_world_exact_projection_identity():
    rng = np.random.default_rng(42)
    T = 20
    J0_primary = np.array([0.0, -0.22, 0.03], dtype=np.float64)
    J0_second = np.array([0.02, -0.24, -0.01], dtype=np.float64)

    # Primary actor defines shared world + camera extrinsics (with non-zero Z shift)
    R_gl_p = rotvec_to_rotmat_np(rng.normal(0.0, 0.4, size=(T, 3)))
    tr_gl_p = rng.normal(0.0, 0.5, size=(T, 3))
    R_in_p = rotvec_to_rotmat_np(rng.normal(0.0, 0.4, size=(T, 3)))
    tr_in_p = np.column_stack([rng.normal(0.0, 0.3, T), rng.normal(0.0, 0.2, T), rng.uniform(3.2, 4.5, T)])
    z_shift = np.linspace(0.05, 0.25, T)

    _, _, R_cw, t_cw, _, _ = decompose_gvhmr_world_and_extrinsics(
        R_gl_p, tr_gl_p, R_in_p, tr_in_p, J0_primary, z_shift_t=z_shift
    )

    # Secondary actor observed in the SAME camera frame, standing ~1.4m to the right & 0.5m deeper
    R_in_s = rotvec_to_rotmat_np(rng.normal(0.0, 0.5, size=(T, 3)))
    tr_in_s = tr_in_p + np.array([1.4, -0.1, 0.5], dtype=np.float64)[None, :]

    R_W_s, tr_W_s = align_actor_incam_to_shared_world(R_in_s, tr_in_s, J0_second, R_cw, t_cw)

    # Verify SO(3) validity
    dets = np.linalg.det(R_W_s)
    np.testing.assert_allclose(dets, np.ones(T), atol=1e-6)
    RtR = np.einsum("tba,tbc->tac", R_W_s, R_W_s)
    np.testing.assert_allclose(RtR, np.broadcast_to(np.eye(3), (T, 3, 3)), atol=1e-6)

    # Verify EXACT 3D camera-space identity for arbitrary posed local vertices
    X_local = rng.normal(0.0, 0.45, size=(T, 16, 3))
    X_incam = np.einsum("tab,tvb->tva", R_in_s, X_local - J0_second[None, None, :]) + J0_second[None, None, :] + tr_in_s[:, None, :]
    X_world = np.einsum("tab,tvb->tva", R_W_s, X_local - J0_second[None, None, :]) + J0_second[None, None, :] + tr_W_s[:, None, :]
    X_reproj = np.einsum("tab,tvb->tva", R_cw, X_world) + t_cw[:, None, :]
    np.testing.assert_allclose(X_reproj, X_incam, atol=1e-5)


def test_match_rtmpose_detections_to_tracks_prevents_id_swap_and_handles_missing():
    W, H = 1280, 720
    # Track 0 on left, Track 1 on right
    bboxes = np.array(
        [
            [200.0, 140.0, 360.0, 580.0],
            [780.0, 150.0, 940.0, 590.0],
        ],
        dtype=np.float32,
    )
    p_left, s_left = _make_det_keypoints(280.0, 360.0)
    p_right, s_right = _make_det_keypoints(860.0, 370.0)

    # Frame where RTMPose outputs detections in REVERSED order [right, left]
    assigned = match_rtmpose_detections_to_tracks(
        np.stack([p_right, p_left], axis=0),
        np.stack([s_right, s_left], axis=0),
        bboxes,
        W,
        H,
    )
    assert assigned == [1, 0], "Flipped detection order must still lock onto matching tracks without ID swap"

    # Missing actor: only left detection present -> right track must receive None (not steal det 0)
    assigned_missing = match_rtmpose_detections_to_tracks(
        p_left[None, ...],
        s_left[None, ...],
        bboxes,
        W,
        H,
    )
    assert assigned_missing == [0, None]

    # Invalid track mask must stay None even if a detection sits inside its bbox
    assigned_masked = match_rtmpose_detections_to_tracks(
        np.stack([p_left, p_right], axis=0),
        np.stack([s_left, s_right], axis=0),
        bboxes,
        W,
        H,
        valid_mask=np.array([True, False], dtype=bool),
    )
    assert assigned_masked == [0, None]


def test_parse_gvhmr_actors_single_and_multi_bundle():
    T = 10
    K = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()

    def _dummy_params(n):
        return {
            "global_orient": np.zeros((n, 3), dtype=np.float32),
            "body_pose": np.zeros((n, 63), dtype=np.float32),
            "betas": np.zeros((n, 10), dtype=np.float32),
            "transl": np.zeros((n, 3), dtype=np.float32),
        }

    # Legacy single-actor .pt
    single_pt = {
        "smpl_params_incam": _dummy_params(T),
        "smpl_params_global": _dummy_params(T),
        "K_fullimg": K,
    }
    actors_s, primary_s, K_s, t_s = _parse_gvhmr_actors(single_pt, T)
    assert len(actors_s) == 1 and primary_s == 0 and t_s == T and K_s.shape == (T, 3, 3)
    assert actors_s[0]["valid_mask"].all()

    # Multi-actor bundle .pt
    vm1 = np.ones((T,), dtype=bool)
    vm1[:2] = False
    multi_pt = {
        "multi_person": True,
        "n_actors": 2,
        "primary_actor_idx": 1,
        "K_fullimg": K,
        "actors": [
            {
                "track_id": 11,
                "smpl_params_incam": _dummy_params(T),
                "smpl_params_global": _dummy_params(T),
                "bbx_xyxy": np.zeros((T, 4), dtype=np.float32),
                "valid_mask": np.ones((T,), dtype=bool),
            },
            {
                "track_id": 22,
                "smpl_params_incam": _dummy_params(T),
                "smpl_params_global": _dummy_params(T),
                "bbx_xyxy": np.ones((T, 4), dtype=np.float32),
                "valid_mask": vm1,
            },
        ],
    }
    actors_m, primary_m, K_m, t_m = _parse_gvhmr_actors(multi_pt, T + 5)
    assert len(actors_m) == 2 and primary_m == 1 and t_m == T and K_m.shape == (T, 3, 3)
    assert [a["track_id"] for a in actors_m] == [11, 22]
    assert not actors_m[1]["valid_mask"][:2].any() and actors_m[1]["valid_mask"][2:].all()


def test_validate_apache2_anny_export_payload_multi_actor_and_leak_guard():
    T = 4
    good_payload = {
        "verts": np.zeros((T, 13718, 3), dtype=np.float32),
        "faces": np.zeros((27420, 3), dtype=np.int32),
        "n_actors": np.array([2], dtype=np.int32),
        "actors_verts": np.zeros((2, T, 13718, 3), dtype=np.float32),
        "actors_root_traj": np.zeros((2, T, 3), dtype=np.float32),
        "actors_valid_mask": np.ones((2, T), dtype=bool),
    }
    validate_apache2_anny_export_payload(good_payload)

    # Wrong vertex count (SMPL-X 10475) in actors_verts must fail closed
    bad_verts = dict(good_payload)
    bad_verts["actors_verts"] = np.zeros((2, T, 10475, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="actors_verts"):
        validate_apache2_anny_export_payload(bad_verts)

    # Suffixed SMPL-X/MANO keys must fail closed
    for leak_key in ("actor0_betas", "secondary_body_pose", "p1_left_hand_pose"):
        leaked = dict(good_payload)
        leaked[leak_key] = np.zeros((1,), dtype=np.float32)
        with pytest.raises(ValueError, match="forbidden"):
            validate_apache2_anny_export_payload(leaked)


def test_resolve_actor_colors_and_visibility_mask():
    # Single actor keeps legacy single-color behavior
    assert resolve_actor_color_names("clay", 1) == ["clay"]
    assert resolve_actor_color_names("cobalt", 1) == ["cobalt"]
    assert resolve_actor_color_names("auto", 1) == ["clay"]

    # Multi-actor neutral/auto gets contrasting distinct palette
    assert resolve_actor_color_names("auto", 3) == ["cobalt", "crimson", "emerald"]
    assert resolve_actor_color_names("clay", 4) == ["cobalt", "crimson", "emerald", "amber"]
    assert resolve_actor_color_names("cobalt", 2) == ["cobalt", "crimson"]

    # Explicit CSV overrides + auto-fill without duplicating already-used colors
    assert resolve_actor_color_names("emerald,amber", 4) == ["emerald", "amber", "cobalt", "crimson"]
    assert resolve_actor_color_names("clay,clay", 2) == ["clay", "clay"]

    # Single numeric RGB triple must NOT be split into 3 actor names
    rgb_names = resolve_actor_color_names("0.2,0.4,0.8", 2)
    assert rgb_names[0] == "0.2,0.4,0.8"
    assert rgb_names[1] == "cobalt"
    rgb_vals = resolve_actor_colors("0.2,0.4,0.8", 2)
    assert rgb_vals[0] == pytest.approx((0.2, 0.4, 0.8, 1.0))
    assert rgb_vals[1] == MANNEQUIN_PALETTE["cobalt"]

    # Visibility mask: hides long leading/trailing out-of-range frames, bridges short mid-clip gaps
    vm = np.array(
        [
            [True, True, False, True, True, True],
            [False, False, True, False, True, False],
        ],
        dtype=bool,
    )
    vis = compute_actor_visibility_mask(vm, max_gap_frames=3, boundary_pad_frames=0)
    np.testing.assert_array_equal(vis[0], [True, True, True, True, True, True])
    np.testing.assert_array_equal(vis[1], [False, False, True, True, True, False])


def test_group_framing_widens_studio_camera_for_multi_actor_spread():
    T, V = 30, 24
    # Create a simple 1.7m tall humanoid point cloud around each actor's root
    base_body = np.zeros((V, 3), dtype=np.float32)
    base_body[:, 0] = np.linspace(-0.22, 0.22, V)
    base_body[:, 2] = np.linspace(0.0, 1.70, V)

    # Single centered actor at X=0
    roots_1 = np.zeros((1, T, 3), dtype=np.float32)
    roots_1[0, :, 2] = 0.90
    verts_1 = base_body[None, None, :, :] + np.zeros((1, T, 1, 3), dtype=np.float32)

    # 3 actors standing side-by-side at X = -1.2m, 0.0m, +1.2m
    roots_3 = np.zeros((3, T, 3), dtype=np.float32)
    roots_3[0, :, 0] = -1.2
    roots_3[1, :, 0] = 0.0
    roots_3[2, :, 0] = 1.2
    roots_3[:, :, 2] = 0.90
    verts_3 = base_body[None, None, :, :] + np.stack(
        [roots_3[:, :, 0], roots_3[:, :, 1], np.zeros((3, T), dtype=np.float32)], axis=-1
    )[:, :, None, :]

    gr1, gv1 = compute_group_framing_inputs(verts_1, roots_1)
    gr3, gv3 = compute_group_framing_inputs(verts_3, roots_3)

    _, _, _, info_1 = compute_studio_cam_trajectory(gr1, verts=gv1, cam_mode="full_body_studio", res_w=720, res_h=1280)
    locs_3, tgts_3, _, info_3 = compute_studio_cam_trajectory(
        gr3, verts=gv3, cam_mode="full_body_studio", res_w=720, res_h=1280
    )

    assert info_3["x_span"] > info_1["x_span"] + 2.0
    assert info_3["dist"] > info_1["dist"] + 1.5
    # Group camera remains centered around X=0
    assert abs(float(np.median(tgts_3[:, 0]))) < 0.05
    assert locs_3.shape == (T, 3) and np.isfinite(locs_3).all()


def test_shared_floor_dip_lift_ignores_hidden_out_of_range_actor():
    T, V = 12, 8
    # Actor 0 visible all frames, standing cleanly on Z=0 except frame 8 dipping -5cm
    verts = np.zeros((2, T, V, 3), dtype=np.float32)
    verts[0, :, :, 2] = 0.0
    verts[0, 8, 0, 2] = -0.05

    # Actor 1 only enters at frame 6..11; before entry (frames 0..5) its interpolated mesh dips -30cm
    verts[1, :6, :, 2] = -0.30
    verts[1, 6:, :, 2] = 0.02
    valid_mask = np.ones((2, T), dtype=bool)
    valid_mask[1, :6] = False

    lift = compute_shared_floor_dip_lift(verts, valid_mask)
    # Hidden actor dip on frames 0..5 must NOT lift visible actor 0 off the floor
    np.testing.assert_allclose(lift[:6], 0.0, atol=1e-6)
    # Visible actor 0 dip on frame 8 must be lifted by +5cm
    assert lift[8] == pytest.approx(0.05, abs=1e-6)
    np.testing.assert_allclose(lift[9:], 0.0, atol=1e-6)


def test_group_framing_ignores_hidden_out_of_range_actor_vertices():
    T, V = 20, 16
    base_body = np.zeros((V, 3), dtype=np.float32)
    base_body[:, 0] = np.linspace(-0.20, 0.20, V)
    base_body[:, 2] = np.linspace(0.0, 1.70, V)

    # Actor 0 visible all frames at X=0; Actor 1 only enters on frames 18..19 at X=0.3,
    # but sits parked far away at X=+4.0 on hidden frames 0..17
    roots_2 = np.zeros((2, T, 3), dtype=np.float32)
    roots_2[:, :, 2] = 0.90
    roots_2[1, :18, 0] = 4.0
    roots_2[1, 18:, 0] = 0.3

    verts_2 = base_body[None, None, :, :] + np.stack(
        [roots_2[:, :, 0], roots_2[:, :, 1], np.zeros((2, T), dtype=np.float32)], axis=-1
    )[:, :, None, :]
    valid_mask = np.ones((2, T), dtype=bool)
    valid_mask[1, :18] = False

    gr_masked, gv_masked = compute_group_framing_inputs(verts_2, roots_2, actors_valid_mask=valid_mask)
    gr_unmasked, gv_unmasked = compute_group_framing_inputs(verts_2, roots_2, actors_valid_mask=None)

    _, _, _, info_masked = compute_studio_cam_trajectory(
        gr_masked, verts=gv_masked, cam_mode="full_body_studio", res_w=720, res_h=1280
    )
    _, _, _, info_unmasked = compute_studio_cam_trajectory(
        gr_unmasked, verts=gv_unmasked, cam_mode="full_body_studio", res_w=720, res_h=1280
    )

    # Masked framing must stay tight around visible actor (< 1.0m span) instead of blowing up to ~4m
    assert info_masked["x_span"] < 1.0
    assert info_unmasked["x_span"] > 3.5
    assert info_masked["dist"] < info_unmasked["dist"] - 2.0


def test_visibility_mask_hides_long_mid_clip_occlusion_and_avoids_empty_frame0():
    T = 40
    vm = np.ones((2, T), dtype=bool)
    # Actor 0 misses only frame 0 (tiny boundary miss -> must stay visible on frame 0)
    vm[0, 0] = False
    # Actor 1 misses frames 0..15 (long entry), has a short 4-frame blink (18..21),
    # and a long 14-frame full occlusion (24..37)
    vm[1, :16] = False
    vm[1, 18:22] = False
    vm[1, 24:38] = False

    vis = compute_actor_visibility_mask(vm, max_gap_frames=10, boundary_pad_frames=5, ensure_non_empty=True)
    # Frame 0 must NOT be empty; actor 0 is visible via boundary_pad_frames while actor 1 stays hidden
    assert bool(vis[0, 0]) is True
    assert bool(vis[1, 0]) is False
    # Short 4-frame blink is bridged smoothly
    assert vis[1, 18:22].all()
    # Long 14-frame mid-clip occlusion is hidden (prevents flying/shrunk ghost pose)
    assert not vis[1, 24:38].any()
    assert bool(vis[1, 38]) is True

    # Even if BOTH actors miss frames 0..8 (> boundary_pad_frames), ensure_non_empty keeps nearest actor visible
    vm_both = np.ones((2, 20), dtype=bool)
    vm_both[0, :8] = False
    vm_both[1, :12] = False
    vis_both = compute_actor_visibility_mask(vm_both, max_gap_frames=10, boundary_pad_frames=3, ensure_non_empty=True)
    assert vis_both.any(axis=0).all(), "No frame should ever render an empty studio"
    assert vis_both[0, :8].all() and not vis_both[1, :8].any()


def test_sanitize_actor_world_trajectory_removes_single_frame_cut_spikes():
    T = 30
    t = np.linspace(0.0, 1.0, T)
    clean = np.stack([0.8 * t, 0.2 * np.sin(2.0 * np.pi * t), np.full(T, 0.92)], axis=1)
    noisy = clean.copy()
    # Inject a 0.75m single-frame cut/depth spike on frame 14 and an invalid outlier on frame 22
    noisy[14] += np.array([0.0, 0.75, 0.0])
    noisy[22] += np.array([-0.60, 0.50, 0.20])
    vm = np.ones(T, dtype=bool)
    vm[22] = False

    fixed = sanitize_actor_world_trajectory(noisy, valid_mask=vm, max_step_m=0.25, smooth_win=5)
    assert float(np.linalg.norm(fixed[14] - clean[14])) < 0.04
    assert float(np.linalg.norm(fixed[22] - clean[22])) < 0.04
    # Clean inlier frames must remain untouched
    np.testing.assert_allclose(fixed[5], clean[5], atol=1e-6)
    np.testing.assert_allclose(fixed[27], clean[27], atol=1e-6)


def test_actor_ground_anchor_z_grounds_closeup_float_and_preserves_visible_jump():
    T, V = 60, 8
    verts = np.zeros((2, T, V, 3), dtype=np.float32)
    # Actor 0: feet NOT visible (waist-up close-up) and floating +45cm -> must be pulled down to ~0
    verts[0, :, :, 2] = 0.45
    # Actor 1: feet ARE visible and does a brief 8-frame jump (+25cm) on frames 25..32 -> must be preserved
    verts[1, :, :, 2] = 0.0
    verts[1, 25:33, :, 2] = 0.25

    valid_mask = np.ones((2, T), dtype=bool)
    foot_vis = np.zeros((2, T), dtype=bool)
    foot_vis[1, :] = True

    dz = compute_actor_ground_anchor_z(
        verts, valid_mask, foot_vis_mask=foot_vis, allow_airborne=True, max_float_m=0.08, smooth_sigma=2.0
    )
    z0_after = verts[0, :, 0, 2] + dz[0]
    z1_after = verts[1, :, 0, 2] + dz[1]

    # Close-up actor 0 grounded cleanly near Z=0 (no wire-fu floating, no clipping below 0)
    assert float(z0_after.max()) < 0.03
    assert float(z0_after.min()) >= -1e-5
    # Full-body actor 1 brief 8-frame jump preserved near +25cm
    assert float(z1_after[28]) > 0.20
    assert float(z1_after.min()) >= -1e-5


def test_reanchor_npz_static_camera_eliminates_camera_drift_and_preserves_2d_projection():
    """Verify reanchor_npz_static_camera locks zero-roll tripod extrinsics and keeps exact 2D pixel projection."""
    rng = np.random.default_rng(314)
    N, T, V = 2, 24, 13718
    W_vid, H_vid, fx, fy = 720.0, 1280.0, 1150.0, 1150.0
    K = np.array([[fx, 0.0, W_vid * 0.5], [0.0, fy, H_vid * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Synthetic drifting/snapping camera (8 deg pitch+roll drift + 22cm snap at t=12)
    M_base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    cam_drift = np.column_stack([np.linspace(-0.08, 0.06, T), np.linspace(-0.03, 0.04, T), np.linspace(0.05, -0.05, T)])
    R_cw_drift = np.einsum("tab,bc->tac", rotvec_to_rotmat_np(cam_drift), M_base)
    t_cw_drift = np.tile(np.array([0.02, 0.85, 3.20], dtype=np.float64), (T, 1))
    t_cw_drift[12:, 0] += 0.22
    t_cw_drift[:, 2] += np.linspace(-0.18, 0.18, T)
    C_bl_drift, R_bl_drift = extrinsics_to_blender_camera(R_cw_drift, t_cw_drift)

    # Build 2 actors smoothly standing in camera space so world-space verts carry the inverse camera snap
    actors_verts = np.zeros((N, T, V, 3), dtype=np.float32)
    actors_root = np.zeros((N, T, 3), dtype=np.float32)
    actors_bk = np.zeros((N, T, 13, 3), dtype=np.float32)
    base_cloud = rng.uniform(-0.20, 0.20, size=(V, 3)).astype(np.float64)
    base_cloud[:, 2] = np.linspace(0.0, 1.68, V)
    bk_base = rng.uniform(-0.18, 0.18, size=(13, 3)).astype(np.float64)
    bk_base[:, 2] = np.linspace(0.10, 1.45, 13)

    R_cam_ref = M_base
    t_cam_ref = np.array([0.02, 0.85, 3.20], dtype=np.float64)
    for ai, x_off in enumerate((-0.45, 0.45)):
        root_true = np.column_stack([np.full(T, x_off), np.zeros(T), np.full(T, 0.90)])
        v_true = base_cloud[None, :, :] + np.array([x_off, 0.0, 0.0])[None, None, :]
        bk_true = bk_base[None, :, :] + np.array([x_off, 0.0, 0.0])[None, None, :]
        # Map true world -> true camera -> drifting world
        pc_v = np.einsum("ab,tvb->tva", R_cam_ref, v_true) + t_cam_ref[None, None, :]
        pc_r = np.einsum("ab,tb->ta", R_cam_ref, root_true) + t_cam_ref[None, :]
        pc_bk = np.einsum("ab,tvb->tva", R_cam_ref, bk_true) + t_cam_ref[None, None, :]
        actors_verts[ai] = np.einsum("tba,tvb->tva", R_cw_drift, pc_v - t_cw_drift[:, None, :]).astype(np.float32)
        actors_root[ai] = np.einsum("tba,tb->ta", R_cw_drift, pc_r - t_cw_drift).astype(np.float32)
        actors_bk[ai] = np.einsum("tba,tvb->tva", R_cw_drift, pc_bk - t_cw_drift[:, None, :]).astype(np.float32)

    payload = {
        "verts": actors_verts[0].copy(),
        "faces": np.zeros((27420, 3), dtype=np.int32),
        "root_traj": actors_root[0].copy(),
        "bodykun_joints": actors_bk[0].copy(),
        "n_actors": np.array([N], dtype=np.int32),
        "actors_verts": actors_verts,
        "actors_root_traj": actors_root,
        "actors_bodykun_joints": actors_bk,
        "actors_valid_mask": np.ones((N, T), dtype=bool),
        "cam_loc_anim": C_bl_drift,
        "cam_rot_anim": R_bl_drift,
        "cam_intrinsics": np.array([fx, fy, W_vid, H_vid], dtype=np.float32),
        "fps": np.array([30.0], dtype=np.float32),
    }

    def _proj_2d(pay, pts_w):
        flip = np.diag([1.0, -1.0, -1.0])
        R_cw = np.einsum("ab,tcb->tac", flip, pay["cam_rot_anim"].astype(np.float64))
        t_cw = -np.einsum("tab,tb->ta", R_cw, pay["cam_loc_anim"].astype(np.float64))
        pc = np.einsum("tab,tvb->tva", R_cw, pts_w.astype(np.float64)) + t_cw[:, None, :]
        uv = np.einsum("ab,tvb->tva", K, pc)
        return uv[..., :2] / uv[..., 2:3]

    uv_before = [_proj_2d(payload, payload["actors_bodykun_joints"][ai]) for ai in range(N)]
    fixed = reanchor_npz_static_camera(payload, ground_shared_floor=True)
    validate_apache2_anny_export_payload(fixed)

    # Camera location and rotation must be 100% constant across all frames with zero horizon roll
    assert float(np.max(np.abs(fixed["cam_loc_anim"] - fixed["cam_loc_anim"][0:1]))) < 1e-6
    assert float(np.max(np.abs(fixed["cam_rot_anim"] - fixed["cam_rot_anim"][0:1]))) < 1e-6
    # Blender camera +X (col 0) is OpenCV +X; zero roll => world-Z component == 0
    assert abs(float(fixed["cam_rot_anim"][0, 2, 0])) < 1e-6

    # Shared floor grounded near Z=0 and 22cm snap at t=11->12 completely eliminated
    min_z_all = fixed["actors_verts"][:, :, :, 2].min(axis=(0, 2))
    assert abs(float(np.percentile(min_z_all, 5.0))) < 1e-4
    for ai in range(N):
        step_after = float(np.max(np.linalg.norm(np.diff(fixed["actors_root_traj"][ai], axis=0), axis=-1)))
        assert step_after < 1e-4
        # Exact 2D pixel projection invariance (shared constant floor shift + constant camera keeps exact 2D pixels!)
        uv_after = _proj_2d(fixed, fixed["actors_bodykun_joints"][ai])
        assert float(np.max(np.abs(uv_after - uv_before[ai]))) < 1e-2


def test_compute_stage2_foot_contact_gates_removes_positive_actor_floor_bias():
    """Back-row dancer starting +3.5cm above shared floor still gets active contact gates while true jump releases."""
    T, K = 60, 6
    sole = np.zeros((T, K, 3), dtype=np.float32)
    # Standing stationary with +3.5cm monocular depth/pitch hover bias
    sole[:, :, 2] = 0.035
    # Brief 8-frame +25cm jump on frames 25..32
    sole[25:33, :, 2] = 0.285
    fvis = np.ones((T,), dtype=bool)
    valid = np.ones((T,), dtype=bool)

    c_tk, stance_w, bias = compute_stage2_foot_contact_gates(
        sole, foot_vis_mask=fvis, allow_airborne=True, valid_mask=valid, fps=30.0
    )
    assert abs(bias - 0.035) < 1e-4
    # Grounded stance frames (away from jump) must engage contact & stance strongly
    assert float(c_tk[10].mean()) > 0.75
    assert float(stance_w[10]) > 0.90
    # True +25cm airborne jump must still release stance & contact gates
    assert float(stance_w[28]) < 0.05
    assert float(c_tk[28].max()) < 0.05


def test_build_anny_stage4_vertex_weights_upweights_hands_and_preserves_mean():
    """Stage 4 vertex weights emphasize hands (6x) & forearms (2x) while normalizing mean to 1.0."""
    unique_ids = list(range(100))
    bone_labels = ["spine01", "lowerarm02.L", "wrist.L", "finger2-1.R"]
    joint_vertex_sets = [
        list(range(0, 80)),    # torso/body -> 1x
        list(range(80, 90)),   # forearm -> 2x
        list(range(90, 95)),   # wrist -> 6x
        list(range(95, 100)),  # finger -> 6x
    ]
    w = build_anny_stage4_vertex_weights(
        unique_ids, joint_vertex_sets, bone_labels, hand_weight=6.0, arm_weight=2.0
    )
    assert w.shape == (100,)
    assert abs(float(w.mean()) - 1.0) < 1e-5
    np.testing.assert_allclose(w[90:100] / w[0:10], 6.0, rtol=1e-5)
    np.testing.assert_allclose(w[80:90] / w[0:10], 2.0, rtol=1e-5)

    # Also verify CUDA-like tensor inputs (cannot call __array__ without .detach().cpu())
    class _FakeCudaTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr, dtype=np.int64)
        def __len__(self):
            return len(self._arr)
        def __array__(self, dtype=None):
            raise TypeError("can't convert cuda:0 device type tensor to numpy")
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._arr

    w_cuda = build_anny_stage4_vertex_weights(
        _FakeCudaTensor(unique_ids),
        [_FakeCudaTensor(jv) for jv in joint_vertex_sets],
        bone_labels,
        hand_weight=6.0,
        arm_weight=2.0,
    )
    np.testing.assert_allclose(w_cuda, w, rtol=1e-6)


def test_actor_ground_anchor_z_removes_static_backrow_hover_without_flattening_jump():
    """Secondary actor hovering +2.5cm baseline gets grounded to Z=0 while a brief +20cm jump is preserved."""
    T, V = 80, 8
    verts = np.zeros((2, T, V, 3), dtype=np.float32)
    # Actor 0: front row already grounded at Z=0
    verts[0, :, :, 2] = 0.0
    # Actor 1: back row hovering +2.5cm baseline with +20cm 8-frame jump on frames 35..42
    verts[1, :, :, 2] = 0.025
    verts[1, 35:43, :, 2] = 0.225

    valid_mask = np.ones((2, T), dtype=bool)
    foot_vis = np.ones((2, T), dtype=bool)
    dz = compute_actor_ground_anchor_z(
        verts,
        valid_mask,
        foot_vis_mask=foot_vis,
        allow_airborne=True,
        max_float_m=0.025,
        baseline_float_m=0.008,
        smooth_sigma=2.0,
    )
    z1_after = verts[1, :, 0, 2] + dz[1]
    # Static +2.5cm hover eliminated cleanly (grounded within <2mm) and no clipping below Z=0
    assert float(np.median(z1_after[:30])) < 0.002
    assert float(z1_after.min()) >= -1e-5
    # Brief +20cm dynamic jump preserved
    assert float(z1_after[38]) > 0.17


def test_actor_ground_anchor_z_removes_slow_midclip_drift_when_late_frames_touch_zero():
    """Back-row actor drifting +2.5cm over 80% of clip while late frames touch Z=0 still grounds without flattening a jump."""
    T, V = 160, 8
    verts = np.zeros((2, T, V, 3), dtype=np.float32)
    verts[0, :, :, 2] = 0.0
    # Actor 1 hovers +2.5cm for frames 0..139, touches Z=0 only on 140..159 (defeats global p5!),
    # plus a genuine 14-frame +20cm jump on frames 60..73.
    verts[1, :140, :, 2] = 0.025
    verts[1, 140:, :, 2] = 0.0
    verts[1, 60:74, :, 2] = 0.025 + 0.20 * np.sin(np.linspace(0.0, np.pi, 14))[:, None]

    valid_mask = np.ones((2, T), dtype=bool)
    foot_vis = np.ones((2, T), dtype=bool)
    dz = compute_actor_ground_anchor_z(
        verts,
        valid_mask,
        foot_vis_mask=foot_vis,
        allow_airborne=True,
        max_float_m=0.025,
        baseline_float_m=0.008,
        rolling_window_frames=35,
        rolling_percentile=15.0,
        smooth_sigma=5.0,
    )
    z1_after = verts[1, :, 0, 2] + dz[1]
    # Mid-clip +2.5cm hover eliminated cleanly (<3mm median) and zero floor clipping
    assert float(np.median(z1_after[:50])) < 0.003
    assert float(np.median(z1_after[85:130])) < 0.003
    assert float(z1_after.min()) >= -1e-5
    # Genuine +20cm jump apex preserved (>18cm)
    assert float(z1_after[66:68].max()) > 0.18


def test_stage4_loss_weights_prioritize_vertex_fidelity_over_temporal_damping():
    """Prevent Stage 4 linear Charbonnier smoothers from overwhelming quadratic loss_v (~3e-4)."""
    assert STAGE4_LOSS_WEIGHTS["v"] == 1.0
    assert STAGE4_LOSS_WEIGHTS["surf"] <= 0.02
    assert STAGE4_LOSS_WEIGHTS["rot"] <= 0.002
    assert STAGE4_LOSS_WEIGHTS["rt"] <= 0.03
    assert STAGE4_LOSS_WEIGHTS["surf_hinge"] <= 8.0


