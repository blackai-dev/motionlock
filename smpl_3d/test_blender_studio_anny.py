# SPDX-License-Identifier: MIT
"""Unit tests for MotionLock pro mannequin helpers in blender_studio_anny.py (no Blender required)."""

import numpy as np
import pytest

from smpl_3d.blender_studio_anny import (
    BODYKUN_JOINT_STYLE,
    DEFAULT_BODYKUN_JOINT_NAMES,
    MANNEQUIN_PALETTE,
    compute_bodykun_joint_radii,
    compute_studio_cam_trajectory,
    normalize_follow_mode,
    resolve_mannequin_rgb,
    smooth_head_to_faceless_egg,
)


def _make_uv_sphere(cx=0.0, cy=0.0, cz=1.6, r=0.11, n_lat=18, n_lon=24, nose_bump=0.025):
    """Create a closed sphere mesh with a protruding nose bump on -Y front face."""
    verts = []
    for i in range(n_lat + 1):
        theta = np.pi * i / n_lat
        for j in range(n_lon):
            phi = 2.0 * np.pi * j / n_lon
            x = r * np.sin(theta) * np.cos(phi)
            y = r * np.sin(theta) * np.sin(phi)
            z = r * np.cos(theta)
            # Add sharp local "nose" feature near front (-Y) equator
            if y < -0.75 * r and abs(x) < 0.25 * r and abs(z) < 0.25 * r:
                y -= nose_bump
            verts.append([cx + x, cy + y, cz + z])
    verts = np.asarray(verts, dtype=np.float32)

    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    return verts, np.asarray(faces, dtype=np.int32)


def test_resolve_mannequin_rgb_presets_and_custom():
    assert resolve_mannequin_rgb("clay") == MANNEQUIN_PALETTE["clay"]
    assert resolve_mannequin_rgb("COBALT") == MANNEQUIN_PALETTE["cobalt"]
    assert resolve_mannequin_rgb("crimson") == MANNEQUIN_PALETTE["crimson"]
    assert resolve_mannequin_rgb("white") == MANNEQUIN_PALETTE["white"]
    # Custom CSV RGB triple with clamping
    assert resolve_mannequin_rgb("0.2, 0.5, 1.5") == pytest.approx((0.2, 0.5, 1.0, 1.0))
    # Invalid fallback -> clay
    assert resolve_mannequin_rgb("not-a-color") == MANNEQUIN_PALETTE["clay"]


def test_smooth_head_to_faceless_egg_flattens_nose_and_preserves_body():
    head_v, head_f = _make_uv_sphere(cz=1.60, r=0.11, nose_bump=0.03)
    # Add a rigid lower-body box at z in [0.0, 1.2]
    body_v = np.array(
        [
            [-0.2, -0.1, 0.0],
            [0.2, -0.1, 0.0],
            [0.2, 0.1, 0.0],
            [-0.2, 0.1, 0.0],
            [-0.2, -0.1, 1.2],
            [0.2, -0.1, 1.2],
            [0.2, 0.1, 1.2],
            [-0.2, 0.1, 1.2],
        ],
        dtype=np.float32,
    )
    offset = len(head_v)
    body_f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32) + offset
    v0 = np.vstack([head_v, body_v])
    faces = np.vstack([head_f, body_f])
    verts_seq = np.stack([v0, v0 + np.array([0.05, 0.0, 0.0], dtype=np.float32)], axis=0)

    out = smooth_head_to_faceless_egg(verts_seq, faces, head_z_frac=0.875, blend_frac=0.025, iters=32)
    assert out.shape == verts_seq.shape
    assert np.isfinite(out).all()

    # Body below neck must remain 100% bitwise identical
    np.testing.assert_allclose(out[:, offset:, :], verts_seq[:, offset:, :], atol=0.0)

    # Head nose protrusion (-Y extremity) must be significantly smoothed down
    nose_before = float(verts_seq[0, :offset, 1].min())
    nose_after = float(out[0, :offset, 1].min())
    assert nose_after > nose_before + 0.012, f"Expected nose bump smoothed: before={nose_before}, after={nose_after}"

    # Taubin smoothing must preserve overall head diameter within 8% (no collapse!)
    span_before = float(verts_seq[0, :offset, 0].max() - verts_seq[0, :offset, 0].min())
    span_after = float(out[0, :offset, 0].max() - out[0, :offset, 0].min())
    assert span_after / span_before > 0.92, f"Head shrank excessively: {span_after}/{span_before}"


def test_smooth_head_ignores_hands_behind_head_with_explicit_mask_and_fallback():
    """Regression: hands placed behind/above the head on frame 0 must NEVER be pulled into the egg."""
    head_v, head_f = _make_uv_sphere(cz=1.65, r=0.11, nose_bump=0.03)
    # Create a smaller raised-hand sphere RIGHT behind the head (+Y = +0.13m, same Z height, r_xy < 0.22m!)
    hand_v, hand_f = _make_uv_sphere(cx=0.05, cy=0.13, cz=1.68, r=0.05, n_lat=8, n_lon=10, nose_bump=0.0)
    # Add ground-level feet vertices so body height spans [0.0, 1.76]
    feet_v = np.array(
        [[-0.15, -0.05, 0.0], [0.15, -0.05, 0.0], [0.15, 0.05, 0.0], [-0.15, 0.05, 0.0]],
        dtype=np.float32,
    )
    n_head = len(head_v)
    n_hand = len(hand_v)
    feet_f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32) + (n_head + n_hand)
    faces = np.vstack([head_f, hand_f + n_head, feet_f])

    # Frame 0..2: hand is right behind/above head; Frame 3..5: hand drops to waist (z - 0.55m)
    frames = []
    for t in range(6):
        hv_t = hand_v.copy()
        if t >= 3:
            hv_t[:, 2] -= 0.55
        frames.append(np.vstack([head_v, hv_t, feet_v]))
    verts_seq = np.stack(frames, axis=0)

    # 1) Explicit topology-locked head_vertices mask: hand MUST stay 100% untouched even if never lowered
    always_up = np.repeat(verts_seq[:1], 4, axis=0)
    out_explicit = smooth_head_to_faceless_egg(
        always_up, faces, head_vertices=np.arange(n_head, dtype=np.int32)
    )
    np.testing.assert_allclose(
        out_explicit[:, n_head:, :], always_up[:, n_head:, :], atol=0.0
    )
    assert float(out_explicit[0, :n_head, 1].min()) > float(always_up[0, :n_head, 1].min()) + 0.01

    # 2) Generic fallback (no head_vertices): temporal + largest-component filter also spares the hand
    out_fallback = smooth_head_to_faceless_egg(verts_seq, faces)
    np.testing.assert_allclose(
        out_fallback[:, n_head:, :], verts_seq[:, n_head:, :], atol=0.0
    )
    assert float(out_fallback[0, :n_head, 1].min()) > float(verts_seq[0, :n_head, 1].min()) + 0.01


def test_normalize_follow_mode():
    assert normalize_follow_mode("smooth") == "smooth"
    assert normalize_follow_mode("1") == "smooth"
    assert normalize_follow_mode("pan") == "pan"
    assert normalize_follow_mode("lock") == "lock"
    assert normalize_follow_mode("0") == "lock"
    assert normalize_follow_mode("false") == "lock"


def test_studio_cam_smooth_follow_eliminates_drift_and_preserves_sway():
    # Simulate 15s @ 30fps dancer drifting -0.65m left + 0.05m fast hip sway (1.5 Hz)
    T = 450
    t = np.arange(T, dtype=np.float32) / 30.0
    drift_x = -0.65 * (t / 15.0)
    sway_x = 0.05 * np.sin(2.0 * np.pi * 1.5 * t)
    root_traj = np.stack([drift_x + sway_x, -0.30 * (t / 15.0), np.full(T, 0.95, dtype=np.float32)], axis=1)

    locs_s, tgts_s, lens_s, info_s = compute_studio_cam_trajectory(
        root_traj, fps=30.0, cam_mode="full_body_studio", follow_mode="smooth", smooth_sec=0.6
    )
    locs_l, tgts_l, _, info_l = compute_studio_cam_trajectory(
        root_traj, fps=30.0, cam_mode="full_body_studio", follow_mode="lock"
    )
    assert locs_s.shape == (T, 3) and tgts_s.shape == (T, 3)
    assert lens_s == pytest.approx(42.0)
    # Smooth follow keeps end-of-clip centered within ~5cm vs locked tripod >30cm drift
    assert abs(float(root_traj[-1, 0] - tgts_s[-1, 0])) < 0.06
    assert info_s["max_abs_x_err"] < 0.08
    assert info_l["max_abs_x_err"] > 0.30
    # Smooth camera stays parallel (dolly): cam_x == target_x every frame
    np.testing.assert_allclose(locs_s[:, 0], tgts_s[:, 0], atol=1e-6)
    # Fast hip sway is damped on camera trajectory (camera does not jitter with every hip shake)
    assert float(np.std(np.diff(locs_s[:, 0]))) < 0.2 * float(np.std(np.diff(root_traj[:, 0])))


def test_studio_cam_pan_and_three_quarter_and_single_frame():
    T = 120
    t = np.arange(T, dtype=np.float32) / 30.0
    root_traj = np.stack([-0.5 * (t / 4.0), np.zeros(T, dtype=np.float32), np.full(T, 0.95, dtype=np.float32)], axis=1)

    # Pan mode: tripod location stays constant while target tracks X
    locs_p, tgts_p, _, _ = compute_studio_cam_trajectory(root_traj, follow_mode="pan")
    np.testing.assert_allclose(locs_p, locs_p[0:1].repeat(T, axis=0), atol=1e-6)
    assert float(tgts_p[-1, 0]) < float(tgts_p[0, 0]) - 0.35

    # Three-quarter portrait framing: tighter 50mm lens, higher chest-level target, closer distance
    locs_3q, tgts_3q, lens_3q, info_3q = compute_studio_cam_trajectory(
        root_traj, cam_mode="three_quarter_studio", follow_mode="smooth"
    )
    locs_fb, tgts_fb, _, info_fb = compute_studio_cam_trajectory(
        root_traj, cam_mode="full_body_studio", follow_mode="smooth"
    )
    assert lens_3q == pytest.approx(50.0)
    assert float(tgts_3q[0, 2]) > float(tgts_fb[0, 2]) + 0.25
    assert info_3q["dist"] < info_fb["dist"]

    # Single-frame edge case must not crash
    locs_1, tgts_1, _, _ = compute_studio_cam_trajectory(root_traj[:1], follow_mode="smooth")
    assert locs_1.shape == (1, 3) and np.isfinite(locs_1).all() and np.isfinite(tgts_1).all()


def test_compute_bodykun_joint_radii_clamps_to_anatomical_bounds():
    T = 12
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    z_vals = np.linspace(0.0, 1.7, 20)
    pts = []
    for z in z_vals:
        r = 0.12 if 0.8 <= z <= 1.3 else 0.05
        for th in theta:
            pts.append([r * np.cos(th), r * np.sin(th), z])
    verts = np.tile(np.asarray(pts, dtype=np.float32)[None, :, :], (T, 1, 1))

    joints = np.zeros((T, len(DEFAULT_BODYKUN_JOINT_NAMES), 3), dtype=np.float32)
    joints[:, -1, :] = [0.0, 0.0, 1.05]  # waist inside 12cm torso band
    joints[:, 2, :] = [0.25, 0.0, 1.10]  # elbow_L
    specs = compute_bodykun_joint_radii(verts, joints, joint_names=DEFAULT_BODYKUN_JOINT_NAMES)
    assert len(specs) == len(DEFAULT_BODYKUN_JOINT_NAMES)
    for name, cfg in specs.items():
        kind, base_r, _ = BODYKUN_JOINT_STYLE[name]
        assert cfg["kind"] == kind
        assert base_r * 0.65 - 1e-6 <= cfg["radius"] <= base_r * 1.35 + 1e-6
    assert 0.11 <= specs["waist"]["radius"] <= 0.135


def test_compute_bodykun_waist_ring_tracks_elliptical_anterior_offset():
    T = 6
    theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    z_vals = np.linspace(0.95, 1.15, 9)
    pts = []
    # Elliptical torso: half_X=14cm, half_Y=9cm, shifted anterior (-Y) by 4cm from spine centerline
    for z in z_vals:
        for th in theta:
            pts.append([0.14 * np.cos(th), -0.04 + 0.09 * np.sin(th), z])
    verts = np.tile(np.asarray(pts, dtype=np.float32)[None, :, :], (T, 1, 1))

    joints = np.zeros((T, len(DEFAULT_BODYKUN_JOINT_NAMES), 3), dtype=np.float32)
    joints[:, 0, :] = [0.18, 0.0, 1.50]   # shoulder_L (+X)
    joints[:, 1, :] = [-0.18, 0.0, 1.50]  # shoulder_R (-X)
    joints[:, 6, :] = [0.10, 0.0, 0.95]   # hip_L
    joints[:, 7, :] = [-0.10, 0.0, 0.95]  # hip_R
    joints[:, 12, :] = [0.0, 0.0, 1.05]   # waist at spine (Y=0)

    specs = compute_bodykun_joint_radii(verts, joints, joint_names=DEFAULT_BODYKUN_JOINT_NAMES)
    w = specs["waist"]
    assert w["radius_lat"] > w["radius_ap"] + 0.03
    assert 0.03 <= w["ant_offset"] <= 0.05


