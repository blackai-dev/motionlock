"""Unit tests for MotionLock v0.6 NAVER ANNY (Apache 2.0) backend helpers."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(__file__))
import colab_convert_anny as anny_mod


def test_resolve_phenotypes_fitted_and_overrides():
    fitted = {
        "gender": 0.96,
        "age": 0.55,
        "muscle": 0.12,
        "weight": 0.68,
        "height": 0.48,
        "proportions": 0.42,
    }
    res = anny_mod.resolve_phenotypes("fitted", fitted_pheno=fitted, overrides={"weight": 0.22, "height": 1.5})
    assert res["gender"] == pytest.approx(0.96)
    assert res["weight"] == pytest.approx(0.22)
    assert res["height"] == pytest.approx(1.0)  # clamped to [0, 1]


def test_resolve_phenotypes_preset_ignores_fitted_identity():
    fitted = {k: 0.9 for k in anny_mod.PHENOTYPE_KEYS}
    res = anny_mod.resolve_phenotypes("idol_slim", fitted_pheno=fitted)
    assert res == anny_mod.PRESETS["idol_slim"]


def test_resolve_phenotypes_rejects_unknown_preset_or_key():
    with pytest.raises(ValueError, match="Unknown preset"):
        anny_mod.resolve_phenotypes("nonexistent")
    with pytest.raises(ValueError, match="Unknown phenotype key"):
        anny_mod.resolve_phenotypes("fitted", overrides={"wingspan": 0.5})


def test_triangulate_faces_quad_and_tri():
    quads = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    tris = anny_mod.triangulate_faces(quads)
    assert tris.shape == (4, 3)
    assert np.array_equal(tris[0], [0, 1, 2])
    assert np.array_equal(tris[2], [0, 2, 3])

    already_tri = np.array([[0, 1, 2]], dtype=np.int32)
    assert np.array_equal(anny_mod.triangulate_faces(already_tri), already_tri)


def test_up_axis_roundtrip_is_exact():
    rng = np.random.default_rng(42)
    v = rng.normal(size=(4, 100, 3)).astype(np.float32)
    v[..., 2] *= 3.0  # make Z-up
    assert anny_mod.is_z_up_vertices(v[0]) is True

    y_up = anny_mod.convert_up_axis(v, src_z_up=True, dst_z_up=False)
    assert anny_mod.is_z_up_vertices(y_up[0]) is False

    back = anny_mod.convert_up_axis(y_up, src_z_up=False, dst_z_up=True)
    assert np.allclose(back, v, atol=1e-6)


def test_align_to_reference_floor_and_xy_preserves_contact():
    # Reference dancer standing on z=0.05 centered at (1.2, -0.4)
    rng = np.random.default_rng(7)
    ref = rng.uniform(-0.2, 0.2, size=(5, 200, 3)).astype(np.float32)
    ref[..., 0] += 1.2
    ref[..., 1] += -0.4
    ref[..., 2] = np.linspace(0.05, 1.65, 200, dtype=np.float32)[None, :]

    # Taller ANNY dancer floating at z=0.30 and offset in XY
    anny_v = rng.uniform(-0.2, 0.2, size=(5, 300, 3)).astype(np.float32)
    anny_v[..., 0] -= 0.8
    anny_v[..., 1] += 2.1
    anny_v[..., 2] = np.linspace(0.30, 2.05, 300, dtype=np.float32)[None, :]

    aligned = anny_mod.align_to_reference_floor_and_xy(anny_v, ref, z_up=True)
    for f in range(5):
        assert np.percentile(aligned[f, :, 2], 0.5) == pytest.approx(np.percentile(ref[f, :, 2], 0.5), abs=1e-4)
        assert aligned[f, :, 0].mean() == pytest.approx(ref[f, :, 0].mean(), abs=1e-4)
        assert aligned[f, :, 1].mean() == pytest.approx(ref[f, :, 1].mean(), abs=1e-4)
