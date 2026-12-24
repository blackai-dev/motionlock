#!/usr/bin/env python3
"""
MotionLock v0.3 verification tests:
1. Foot-contact lock cuts horizontal stance foot sliding while preserving true airborne jumps.
2. GVHMR/RGB MoCap SMPL LBS bridge produces the exact (verts, faces, joints, rw_rot) contract
   expected by smpl_3d/blender_smpl_fpv.py.
3. Optional real-asset smoke test against Ep11 SMPL_NEUTRAL.pkl & wuxia_13forms_guajian_5s.npz if present.
"""

import ast
import json
import os
import sys
import tempfile
import types
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blender_smpl_fpv import configure_cycles_gpu_and_denoiser, resolve_render_config
from colab_extract_gvhmr import check_pycolmap_simplevo_compat, resolve_camera_rotations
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
    smpl_pkl = os.environ.get("MOTIONLOCK_TEST_SMPL_PKL", "")
    ep11_npz = os.environ.get("MOTIONLOCK_TEST_EP11_NPZ", "")

    if smpl_pkl and os.path.exists(smpl_pkl):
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

    if ep11_npz and os.path.exists(ep11_npz):
        d = np.load(ep11_npz)
        _, _, stats = apply_foot_contact_lock(d["verts"], d["joints"], fps=24.0)
        print(f"✅ Real Ep11 NPZ foot-lock smoke test: {stats}")


def test_colab_static_cam_pycolmap_guard_and_fallback():
    class _StubPycolmap(types.ModuleType):
        __motionlock_stub__ = True

        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return object

    stub = _StubPycolmap("pycolmap")
    ok, reason = check_pycolmap_simplevo_compat(stub)
    assert not ok and "not installed" in reason

    # Fallback enabled -> returns identity rotations + effective_static_cam=True
    R, eff_static, note = resolve_camera_rotations(
        "clip.mp4", 12, static_cam=False, fallback_static_cam=True, pycolmap_mod=stub
    )
    assert R.shape == (12, 3, 3)
    assert np.allclose(R, np.eye(3))
    assert eff_static is True
    assert "fallback_static_cam" in note

    # Fallback disabled -> raises actionable RuntimeError
    try:
        resolve_camera_rotations(
            "clip.mp4", 12, static_cam=False, fallback_static_cam=False, pycolmap_mod=stub
        )
        raise AssertionError("Expected RuntimeError when fallback_static_cam=False")
    except RuntimeError as exc:
        assert "STATIC_CAM=1" in str(exc)

    # Incompatible real pycolmap (Camera rejects kwargs -> TypeError)
    bad_mod = types.ModuleType("pycolmap")
    bad_mod.__version__ = "3.11.0"
    bad_mod.Camera = object
    ok_bad, reason_bad = check_pycolmap_simplevo_compat(bad_mod)
    assert not ok_bad and "unavailable" in reason_bad

    # Compatible pycolmap but SimpleVO fails at runtime -> graceful fallback
    good_mod = types.ModuleType("pycolmap")
    good_mod.__version__ = "0.6.1"

    class _GoodCamera:
        def __init__(self, *, model, width, height, params):
            self.model = model

    good_mod.Camera = _GoodCamera
    assert check_pycolmap_simplevo_compat(good_mod)[0] is True

    def _failing_vo(_vp):
        raise TypeError("object() takes no arguments")

    R2, eff2, note2 = resolve_camera_rotations(
        "clip.mp4",
        5,
        static_cam=False,
        fallback_static_cam=True,
        pycolmap_mod=good_mod,
        simple_vo_runner=_failing_vo,
    )
    assert R2.shape == (5, 3, 3) and eff2 is True and "TypeError" in note2

    # Compatible pycolmap + working SimpleVO -> preserves VO rotations and static_cam=False
    fake_vo = np.broadcast_to(np.eye(4, dtype=np.float32), (5, 4, 4)).copy()
    fake_vo[:, :3, :3] *= 1.0
    R3, eff3, note3 = resolve_camera_rotations(
        "clip.mp4",
        5,
        static_cam=False,
        fallback_static_cam=False,
        pycolmap_mod=good_mod,
        simple_vo_runner=lambda _vp: fake_vo,
    )
    assert R3.shape == (5, 3, 3) and eff3 is False and note3 == "simple_vo"


def test_blender_t4_render_config_and_gpu_denoiser():
    cfg_fast = resolve_render_config({})
    assert cfg_fast["fast_t4"] is True
    assert cfg_fast["render_samples"] == 12
    assert cfg_fast["max_bounces"] == 3
    assert cfg_fast["subsurf_levels"] == 0
    assert cfg_fast["use_motion_blur"] is False
    assert cfg_fast["use_adaptive_sampling"] is True

    cfg_legacy = resolve_render_config({"FAST_T4": "0"})
    assert cfg_legacy["fast_t4"] is False
    assert cfg_legacy["render_samples"] == 24
    assert cfg_legacy["max_bounces"] == 6
    assert cfg_legacy["subsurf_levels"] == 1
    assert cfg_legacy["use_motion_blur"] is True
    assert cfg_legacy["use_adaptive_sampling"] is False

    class _Dev:
        def __init__(self, dtype):
            self.type = dtype
            self.use = False

    class _Prefs:
        def __init__(self, available):
            self.compute_device_type = "NONE"
            self._available = available
            self.devices = []

        def get_devices(self):
            self.devices = [_Dev(d) for d in self._available.get(self.compute_device_type, [])]

    class _Cycles:
        device = "CPU"
        use_denoising = False
        denoiser = "OPENIMAGEDENOISE"
        denoising_use_gpu = False
        denoising_prefilter = "ACCURATE"

    class _Scene:
        def __init__(self):
            self.cycles = _Cycles()

    # T4 with OptiX available -> picks OPTIX + OPTIX denoiser
    sc_optix = _Scene()
    prefs_optix = _Prefs({"OPTIX": ["OPTIX", "CPU"], "CUDA": ["CUDA", "CPU"]})
    dev, backend, denoiser = configure_cycles_gpu_and_denoiser(sc_optix, prefs_optix, "AUTO")
    assert (dev, backend, denoiser) == ("GPU", "OPTIX", "OPTIX")

    # CUDA-only GPU -> picks CUDA + GPU OpenImageDenoise (not silent CPU OIDN)
    sc_cuda = _Scene()
    prefs_cuda = _Prefs({"OPTIX": ["CPU"], "CUDA": ["CUDA", "CPU"]})
    dev2, backend2, denoiser2 = configure_cycles_gpu_and_denoiser(sc_cuda, prefs_cuda, "AUTO")
    assert (dev2, backend2, denoiser2) == ("GPU", "CUDA", "OPENIMAGEDENOISE(GPU)")
    assert sc_cuda.cycles.denoising_use_gpu is True

    # CPU-only host -> falls back cleanly to CPU + CPU OIDN
    sc_cpu = _Scene()
    prefs_cpu = _Prefs({"OPTIX": ["CPU"], "CUDA": ["CPU"]})
    dev3, backend3, denoiser3 = configure_cycles_gpu_and_denoiser(sc_cpu, prefs_cpu, "AUTO")
    assert (dev3, backend3, denoiser3) == ("CPU", "CPU", "OPENIMAGEDENOISE(CPU)")
    assert sc_cpu.cycles.denoising_use_gpu is False


def test_colab_notebook_valid_nbformat_ast_and_early_npz_persist():
    repo_root = Path(__file__).resolve().parent.parent
    nb_path = repo_root / "colab" / "MotionLock_Whitebox_Agy.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3
    for cell in code_cells:
        src = "".join(cell["source"])
        ast.parse(src)
        assert cell.get("metadata", {}).get("cellView") == "form"

    cell3_src = "".join(code_cells[-1]["source"])
    # Stage 1 (.npz) -> early Drive persist -> Stage 2 (Blender) must execute strictly in order
    idx_extract = cell3_src.index("colab_whitebox_v4_anny.py")
    idx_npz_copy = cell3_src.index("shutil.copy2(cached_npz, drive_out / cached_npz.name)")
    idx_blender = cell3_src.index("blender_studio_anny.py")
    assert idx_extract < idx_npz_copy < idx_blender
    assert "STYLE_PRESET" in cell3_src
    assert "three_quarter_studio" in cell3_src
    assert "FACELESS_EGG_HEAD" in cell3_src
    assert "STUDIO_CAM_FOLLOW" in cell3_src
    assert "BODYKUN_JOINTS" in cell3_src
    # MiniMax H3 24fps + 17k+5 + neutral matte-gray preset contract
    assert "MiniMax H3 / Seedance 2.5 (3/4 Neutral Gray" in cell3_src
    assert "_resample_anny_npz" in cell3_src
    assert "_grid_17k5" in cell3_src
    assert "NEUTRAL_ALL_ACTORS" in cell3_src
    assert '"minimax_h3"' in cell3_src
    assert "736" in cell3_src

    # Verify _resample_anny_npz produces exact 24fps 17k+5 output without mutating cached 30fps shape
    ns = {"_np": np, "Path": Path}
    mod = ast.parse(cell3_src)
    for node in mod.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("_grid_17k5", "_resample_anny_npz"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<colab>", "exec"), ns)
    assert ns["_grid_17k5"](210) == 209
    assert ns["_grid_17k5"](362) == 362

    from blender_studio_anny import resolve_actor_color_names

    with tempfile.TemporaryDirectory() as td:
        src_npz = Path(td) / "cached_30fps.npz"
        dst_npz = Path(td) / "render_24fps_17k5.npz"
        np.savez(
            src_npz,
            actors_verts=np.zeros((2, 270, 8, 3), dtype=np.float32),
            actors_root_traj=np.zeros((2, 270, 3), dtype=np.float32),
            actors_valid_mask=np.ones((2, 270), dtype=bool),
            faces=np.zeros((4, 3), dtype=np.int32),
            n_actors=np.array([2], dtype=np.int32),
        )
        n_out = ns["_resample_anny_npz"](src_npz, dst_npz, src_fps=30.0, out_fps=24.0, snap_17k5=True)
        assert n_out == 209
        with np.load(dst_npz) as out_z:
            assert out_z["actors_verts"].shape == (2, 209, 8, 3)
            assert out_z["actors_root_traj"].shape == (2, 209, 3)
            assert out_z["actors_valid_mask"].shape == (2, 209)
            assert float(out_z["fps"][0]) == 24.0
    assert resolve_actor_color_names("clay,clay", 2) == ["clay", "clay"]

    skill_path = repo_root / "skills" / "motionlock-colab-whitebox" / "SKILL.md"
    skill_md = skill_path.read_text(encoding="utf-8")
    assert skill_md.index("cp -f /content/smpl_motion_gvhmr.npz") < skill_md.index("### Step 4:")


if __name__ == "__main__":
    assert np.allclose(rodrigues_batch(np.zeros((2, 3))), np.eye(3))
    test_foot_contact_lock_reduces_slide_and_preserves_jump()
    test_gvhmr_bridge_contract()
    test_real_ep11_assets_if_available()
    test_colab_static_cam_pycolmap_guard_and_fallback()
    test_blender_t4_render_config_and_gpu_denoiser()
    test_colab_notebook_valid_nbformat_ast_and_early_npz_persist()
    print("\n🎉 All MotionLock v0.3 tests PASSED!")
