#!/usr/bin/env python3
"""
MotionLock v0.3 verification tests:
1. Foot-contact lock cuts horizontal stance foot sliding while preserving true airborne jumps.
2. GVHMR/RGB MoCap SMPL LBS bridge produces the exact (verts, faces, joints, rw_rot) contract
   expected by smpl_3d/blender_smpl_fpv.py.
3. Optional real-asset smoke test against Ep11 SMPL_NEUTRAL.pkl & wuxia_13forms_guajian_5s.npz if present.
"""

import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from foot_contact_lock import (
    SMPL_L_ANKLE,
    SMPL_R_ANKLE,
    SMPL_L_FOOT,
    SMPL_R_FOOT,
    apply_foot_contact_lock,
    measure_foot_slide_mps,
)
from import_rgbmocap_gvhmr import (
    convert_smpl_params_to_motionlock,
    load_smpl_model_pkl,
    load_smpl_params_file,
    rodrigues_batch,
)


def test_foot_contact_lock_reduces_slide_and_preserves_jump():
    T = 60
    # Synthetic standing + drifting character (frames 0..24 stance with XY slip, 25..39 jump +0.45m, 40..59 stance)
    base_joints = np.zeros((24, 3), dtype=np.float32)
    base_joints[0] = [0.0, 0.0, 0.95]
    base_joints[SMPL_L_ANKLE] = [-0.12, 0.0, 0.06]
    base_joints[SMPL_R_ANKLE] = [0.12, 0.0, 0.06]
    base_joints[SMPL_L_FOOT] = [-0.12, 0.12, 0.02]
    base_joints[SMPL_R_FOOT] = [0.12, 0.12, 0.02]

    # Simple 200-vertex mesh spanning feet (z=0.0) to head (z=1.7)
    rng = np.random.default_rng(42)
    base_verts = rng.uniform([-0.2, -0.15, 0.0], [0.2, 0.15, 1.7], size=(200, 3)).astype(np.float32)
    base_verts[0, 2] = 0.0

    joints = np.repeat(base_joints[None, :, :], T, axis=0)
    verts = np.repeat(base_verts[None, :, :], T, axis=0)

    # Inject slow foot sliding drift (~0.18 m/s) on X across grounded frames + real 0.45m parabolic jump in middle
    for t in range(T):
        dx = 0.007 * t  # ~0.168 m/s @ 24fps (< 0.28 m/s stance threshold)
        dz = 0.0
        if 25 <= t <= 39:
            u = (t - 25) / 14.0
            dz = 0.45 * np.sin(np.pi * u)
        joints[t, :, 0] += dx
        verts[t, :, 0] += dx
        joints[t, :, 2] += dz
        verts[t, :, 2] += dz

    verts_fixed, joints_fixed, stats = apply_foot_contact_lock(verts, joints, fps=24.0)
    assert stats["slide_before_mps"] > 0.10, f"Expected initial slide, got {stats}"
    assert stats["slide_reduction_pct"] > 75.0, f"Expected >75% slide reduction, got {stats}"
    assert stats["airborne_frames"] >= 8, f"Expected airborne frames preserved, got {stats}"

    peak_jump_z = float(np.max(np.min(verts_fixed[:, :, 2], axis=1)))
    assert peak_jump_z > 0.35, f"Jump height should be preserved (>0.35m), got {peak_jump_z:.3f}m"
    print(f"✅ Foot-contact lock: slide {stats['slide_before_mps']} -> {stats['slide_after_mps']} m/s (-{stats['slide_reduction_pct']}%), peak jump={peak_jump_z:.2f}m")


def test_gvhmr_bridge_contract():
    # Build lightweight synthetic SMPL model to test full LBS + coord transform + npz IO
    V = 64
    smpl = {
        "v_template": np.zeros((V, 3), dtype=np.float32),
        "shapedirs": np.zeros((V, 3, 10), dtype=np.float32),
        "posedirs": np.zeros((V, 3, 207), dtype=np.float32),
        "J_regressor": np.zeros((24, V), dtype=np.float32),
        "weights": np.zeros((V, 24), dtype=np.float32),
        "kintree_table": np.array([[-1] + list(range(23)), list(range(24))], dtype=np.int32),
        "faces": np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32),
    }
    smpl["v_template"][:, 1] = np.linspace(0.0, 1.7, V)  # Y-up standing character
    smpl["weights"][:, 0] = 1.0
    smpl["J_regressor"][0, 32] = 1.0
    smpl["J_regressor"][SMPL_L_ANKLE, 2] = 1.0
    smpl["J_regressor"][SMPL_R_ANKLE, 2] = 1.0
    smpl["J_regressor"][SMPL_L_FOOT, 0] = 1.0
    smpl["J_regressor"][SMPL_R_FOOT, 0] = 1.0

    T = 16
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
        tmp_path = tf.name
    try:
        # Test 63-dim GVHMR / SMPL-X body_pose auto-padding -> 69-dim SMPL
        np.savez(
            tmp_path,
            global_orient=np.zeros((T, 3), dtype=np.float32),
            body_pose=np.zeros((T, 63), dtype=np.float32),
            transl=np.zeros((T, 3), dtype=np.float32),
            betas=np.zeros((10,), dtype=np.float32),
        )
        params = load_smpl_params_file(tmp_path)
    finally:
        os.remove(tmp_path)
    assert params["body_pose"].shape == (T, 69), f"Expected 63->69 pad, got {params['body_pose'].shape}"

    out, stats = convert_smpl_params_to_motionlock(params, smpl, coord="y_up", fps=24.0)
    assert out["verts"].shape == (T, V, 3)
    assert out["joints"].shape == (T, 24, 3)
    assert out["rw_rot"].shape == (T, 3, 3)
    # After Y-up -> Blender Z-up conversion, head should be at Z ~ 1.7m
    height_z = float(np.max(out["verts"][0, :, 2]) - np.min(out["verts"][0, :, 2]))
    assert 1.65 < height_z < 1.75, f"Expected ~1.7m height in Z-up, got {height_z:.3f}m"
    # Rotation matrices must be orthonormal (det ~ +1)
    dets = np.linalg.det(out["rw_rot"])
    assert np.allclose(dets, 1.0, atol=1e-4), f"Invalid rw_rot dets: {dets}"
    print(f"✅ GVHMR/RGB MoCap bridge contract OK (Z-height={height_z:.2f}m, frames={stats['frames']})")


def test_real_ep11_assets_if_available():
    smpl_pkl = "/home/vincent/workspace/colab-fpv-studio/assets/ep11_wuxia/SMPL_NEUTRAL.pkl"
    ep11_npz = "/home/vincent/workspace/colab-fpv-studio/assets/ep11_wuxia/yt_ref/wuxia_13forms_guajian_5s.npz"

    if os.path.exists(smpl_pkl):
        smpl = load_smpl_model_pkl(smpl_pkl)
        T = 10
        params = {
            "global_orient": np.zeros((T, 3), dtype=np.float32),
            "body_pose": np.zeros((T, 69), dtype=np.float32),
            "transl": np.zeros((T, 3), dtype=np.float32),
            "betas": np.zeros((10,), dtype=np.float32),
        }
        out, _ = convert_smpl_params_to_motionlock(params, smpl, coord="y_up", fps=24.0)
        assert out["verts"].shape == (T, 6890, 3)
        assert out["faces"].shape == (13776, 3)
        assert out["joints"].shape == (T, 24, 3)
        assert out["rw_rot"].shape == (T, 3, 3)
        print(f"✅ Real SMPL_NEUTRAL.pkl LBS verified: verts={out['verts'].shape}, faces={out['faces'].shape}")

    if os.path.exists(ep11_npz):
        d = np.load(ep11_npz)
        _, _, stats = apply_foot_contact_lock(d["verts"], d["joints"], fps=24.0)
        print(f"✅ Real Ep11 NPZ foot-lock smoke test: {stats}")


if __name__ == "__main__":
    assert np.allclose(rodrigues_batch(np.zeros((2, 3))), np.eye(3))
    test_foot_contact_lock_reduces_slide_and_preserves_jump()
    test_gvhmr_bridge_contract()
    test_real_ep11_assets_if_available()
    print("\n🎉 All MotionLock v0.3 tests PASSED!")
