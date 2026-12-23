"""Unit tests (no GPU / weights): Step-3 export defaults, FP16 guard fallback, runner defaults, zero SMPL-family imports."""
import ast
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gemx_fp16_guard as g  # noqa: E402
import gemx_to_blender_npz as ad  # noqa: E402


# ---- Step 3 defaults
def test_default_yaw_focal_fps():
    assert ad.DEFAULT_VIEW_YAW_DEG == 35.0
    assert ad.DEFAULT_FOCAL_MM == 50.0
    assert ad.DEFAULT_OUT_FPS == 24.0
    assert ad.SRC_FPS == 30.0
    assert ad.scene_yaw() == 215.0           # front(180) + 35


@pytest.mark.parametrize("yaw", [-45, -35, 0, 35, 45])
def test_yaw_in_range_ok(yaw):
    assert ad.scene_yaw(yaw) == 180.0 + yaw


def test_yaw_out_of_range_rejected_unless_allowed():
    with pytest.raises(ValueError):
        ad.scene_yaw(90)
    assert ad.scene_yaw(90, allow_any=True) == 270.0


def test_cli_defaults():
    src = (HERE / "gemx_to_blender_npz.py").read_text()
    assert 'default=DEFAULT_VIEW_YAW_DEG' in src and 'default=DEFAULT_FOCAL_MM' in src and 'default=DEFAULT_OUT_FPS' in src


# ---- 17k+5 grid / 24 fps resample
@pytest.mark.parametrize("n,exp", [(4, 0), (5, 5), (21, 5), (22, 22), (209, 209), (210, 209), (288, 277)])
def test_grid_17k5(n, exp):
    assert ad.grid_17k5(n) == exp
    if exp:
        assert (exp - 5) % 17 == 0


def test_resample_30_to_24_grid():
    T = 360                                   # 12 s @ 30 fps
    arr = np.arange(T, dtype=np.float32)[:, None] * np.ones((1, 3), np.float32)
    out = ad.resample_time(arr)
    assert (len(out) - 5) % 17 == 0 and len(out) == 277
    assert out[0, 0] == 0.0
    np.testing.assert_allclose(out[:, 0], np.arange(len(out)) * 1.25, atol=1e-4)   # linear ramp stays exact


def test_resample_no_grid_keeps_30hz():
    arr = np.zeros((100, 2, 3), np.float32)
    assert ad.resample_time(arr, 30.0, 30.0, snap_17k5=False) is arr


# ---- FP16 guard
def test_guard_falls_back_on_exception(caplog):
    def fast():
        raise RuntimeError("boom")
    with caplog.at_level(logging.WARNING, logger="gemx.fp16_guard"):
        out, used = g.guarded("t", fast, lambda: 42)
    assert (out, used) == (42, "fp32")
    assert any("FP32 fallback" in r.message and r.levelno == logging.WARNING for r in caplog.records)


def test_guard_falls_back_on_interface_change(caplog):
    def upstream(a, b):  # lost `device`
        pass
    with caplog.at_level(logging.WARNING, logger="gemx.fp16_guard"):
        out, used = g.guarded("t", lambda: 1, lambda: 2, validate=lambda: g.validate_interface(upstream, ("a", "device")))
    assert (out, used) == (2, "fp32")


def test_guard_falls_back_on_nonfinite_and_probe():
    assert g.guarded("t", lambda: float("nan"), lambda: 0.0, finite_check=lambda r: r == r)[1] == "fp32"
    assert g.guarded("t", lambda: 1, lambda: 0, probe=lambda r: "too far")[1] == "fp32"


def test_guard_passes_when_healthy():
    out, used = g.guarded("t", lambda: 7, lambda: 0, finite_check=lambda r: True, probe=lambda r: None,
                          validate=lambda: g.validate_interface(lambda a, b: 0, ("a", "b")))
    assert (out, used) == (7, "fp16")


def test_validate_interface_var_kw_strict_by_default():
    with pytest.raises(g.InterfaceChanged):
        g.validate_interface(lambda **kw: 0, ("a", "b"))
    assert g.validate_interface(lambda **kw: 0, ("a", "b"), allow_var_kw=True)


def test_probe_slices():
    assert g.probe_slices(360) == [(0, 4), (178, 182), (356, 360)]
    assert g.probe_slices(3) == [(0, 3)]
    sl = g.probe_slices(9)
    assert all(a < b for a, b in sl) and all(sl[i][1] <= sl[i + 1][0] for i in range(len(sl) - 1))


# ---- runner defaults + isolation
def test_runner_defaults():
    import gemx_single_runner as r
    assert r.DEFAULTS["detector_device"] == "cuda"
    assert r.DEFAULTS["fp16"] is True and r.DEFAULTS["batch_size"] == 16
    assert r.DEFAULTS["det_top_pad"] == 0.08
    assert r.DEFAULTS["internal_fps"] == 30.0


def test_pad_top_detector():
    import gemx_single_runner as r

    class D:
        def detect(self, img):
            return np.array([[10, 100, 50, 200]], np.float32), np.array([0.9])
    b, _ = r.PadTopDetector(D(), 0.08).detect(None)
    assert b[0, 1] == pytest.approx(92.0) and b[0, 3] == 200
    assert r.PadTopDetector(D(), 0.0).detect(None)[0][0, 1] == 100
    assert r.PadTopDetector(D(), 5.0).detect(None)[0][0, 1] == 0      # clamped at image top


def test_no_smpl_family_imports_ast():
    """AST-level: no module under smpl_3d/gemx imports the SMPL-family loader (cannot be dodged by formatting)."""
    for p in HERE.glob("*.py"):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in ("smplx", "smpl"), f"{p.name} imports {n}"


def test_runner_asserts_no_smpl_loaded():
    src = (HERE / "gemx_single_runner.py").read_text()
    assert "smplx_loaded" in src and "BANNED_MODULES" in src and "raise RuntimeError(\"SMPL-family" in src


def test_no_internal_fps_override_in_runner():
    src = (HERE / "gemx_single_runner.py").read_text()
    assert "--fps" not in src and "24.0" not in src      # 24 fps lives only in the export adapter
