# SPDX-License-Identifier: MIT
"""Unit tests for MotionLock pro mannequin helpers in blender_studio_anny.py (no Blender required)."""

import numpy as np
import pytest

from smpl_3d.blender_studio_anny import (
    MANNEQUIN_PALETTE,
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
