#!/usr/bin/env python3
"""
MotionLock v0.3 — Colab GPU GVHMR World-Grounded Extractor (MIT Wrapper)

Runs zju3dv/GVHMR (SIGGRAPH Asia 2024) on Google Colab GPU without needing Windows,
without compiling pytorch3d from source, and converts the world-grounded SMPL-X
output straight into MotionLock's Blender-ready `smpl_motion.npz` with foot-contact lock.

Required uploaded files on Colab:
  INPUT_VIDEO : /content/input_clip.mp4
  SMPLX_NPZ   : /content/SMPLX_NEUTRAL.npz (official registration download from https://smpl-x.is.tue.mpg.de/)
  SMPL_PKL    : /content/SMPL_NEUTRAL.pkl  (auto-downloaded if absent, or upload locally)
  MOTIONLOCK_DIR : /content/motionlock_smpl_3d (containing foot_contact_lock.py & import_rgbmocap_gvhmr.py)

Optional env vars:
  OUT_NPZ             : /content/smpl_motion_gvhmr.npz
  STATIC_CAM          : "1" for fixed tripod camera (default "1"); "0" enables moving camera via SimpleVO
  FALLBACK_STATIC_CAM : "1" (default) to automatically fall back to STATIC_CAM=1 if pycolmap/SimpleVO fails;
                        set "0" to fail hard when STATIC_CAM=0 cannot run SimpleVO
  FPS                 : output frame rate metadata for foot-contact lock (default "24")
"""

import os
import subprocess
import sys
import time


def is_stub_module(mod) -> bool:
    """Return True if *mod* is missing or a MotionLock dummy import stub."""
    return mod is None or bool(getattr(mod, "__motionlock_stub__", False))


def check_pycolmap_simplevo_compat(pycolmap_mod) -> tuple[bool, str]:
    """Verify that *pycolmap_mod* is a real package compatible with GVHMR SimpleVO.

    GVHMR's SimpleVO constructs ``pycolmap.Camera(model=..., width=..., height=..., params=...)``.
    When ``pycolmap`` is absent (replaced by ``_StubMod`` whose ``__getattr__`` returns ``object``)
    or when an API-incompatible version is installed, calling ``Camera(...)`` raises ``TypeError``.
    """
    if is_stub_module(pycolmap_mod):
        return False, "pycolmap is not installed (stubbed out for static-camera inference)"
    camera_cls = getattr(pycolmap_mod, "Camera", None)
    if camera_cls is None or camera_cls is object:
        return False, "pycolmap.Camera is unavailable"
    try:
        camera_cls(
            model="SIMPLE_PINHOLE",
            width=640,
            height=480,
            params=[500.0, 320.0, 240.0],
        )
    except Exception as exc:
        ver = getattr(pycolmap_mod, "__version__", "unknown")
        return False, f"pycolmap {ver} Camera API incompatible with GVHMR SimpleVO ({type(exc).__name__}: {exc})"
    return True, "ok"


def resolve_camera_rotations(
    video_path: str,
    length: int,
    *,
    static_cam: bool,
    fallback_static_cam: bool = True,
    pycolmap_mod=None,
    simple_vo_runner=None,
):
    """Return ``(R_w2c, effective_static_cam, note)`` for GVHMR inference.

    - When ``static_cam=True``, returns identity rotations immediately.
    - When ``static_cam=False``, validates ``pycolmap`` compatibility and runs ``simple_vo_runner``.
      If ``pycolmap`` is missing/incompatible or ``SimpleVO`` fails:
      - with ``fallback_static_cam=True``: logs a clear warning and falls back to ``static_cam=True``.
      - with ``fallback_static_cam=False``: raises ``RuntimeError`` with actionable guidance.
    """
    import numpy as np

    def _identity_rotations():
        return np.broadcast_to(np.eye(3, dtype=np.float32), (length, 3, 3)).copy()

    if static_cam:
        return _identity_rotations(), True, "static_cam=True"

    ok, reason = check_pycolmap_simplevo_compat(pycolmap_mod)
    if not ok:
        guidance = (
            f"STATIC_CAM=0 requires a GVHMR-compatible pycolmap wheel, but {reason}. "
            "Use STATIC_CAM=1 (recommended on Colab T4) or set FALLBACK_STATIC_CAM=1 to fall back automatically."
        )
        if fallback_static_cam:
            print(f"[WARN][GVHMR] {guidance}", flush=True)
            print("[WARN][GVHMR] Falling back to STATIC_CAM=1 (identity camera rotation).", flush=True)
            return _identity_rotations(), True, f"fallback_static_cam ({reason})"
        raise RuntimeError(guidance)

    if simple_vo_runner is None:
        raise RuntimeError("simple_vo_runner must be provided when static_cam=False")

    try:
        vo_results = simple_vo_runner(str(video_path))
        R_w2c = np.asarray(vo_results[:, :3, :3], dtype=np.float32)
        if R_w2c.shape != (length, 3, 3):
            raise ValueError(f"SimpleVO returned rotation shape {R_w2c.shape}, expected ({length}, 3, 3)")
        return R_w2c, False, "simple_vo"
    except Exception as exc:
        guidance = (
            f"GVHMR SimpleVO failed under STATIC_CAM=0 ({type(exc).__name__}: {exc}). "
            "Current Colab pycolmap wheels often diverge from GVHMR's 2024 SimpleVO API. "
            "Re-run with STATIC_CAM=1 or set FALLBACK_STATIC_CAM=1 to fall back automatically."
        )
        if fallback_static_cam:
            print(f"[WARN][GVHMR] {guidance}", flush=True)
            print("[WARN][GVHMR] Falling back to STATIC_CAM=1 (identity camera rotation).", flush=True)
            return _identity_rotations(), True, f"fallback_static_cam ({type(exc).__name__}: {exc})"
        raise RuntimeError(guidance) from exc


def run(cmd: str, tag: str):
    print(f"\n>>> [{tag}] {cmd}", flush=True)
    ts = time.time()
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print(f"<<< [{tag}] exit={p.returncode} elapsed={time.time() - ts:.1f}s", flush=True)
    if p.returncode != 0:
        sys.exit(p.returncode)


def main():
    t0 = time.time()
    INPUT_VIDEO = os.environ.get("INPUT_VIDEO", "/content/input_clip.mp4")
    SMPLX_NPZ = os.environ.get("SMPLX_NEUTRAL", "/content/SMPLX_NEUTRAL.npz")
    SMPL_PKL = os.environ.get("SMPL_NEUTRAL", "/content/SMPL_NEUTRAL.pkl")
    OUT_NPZ = os.environ.get("OUT_NPZ", "/content/smpl_motion_gvhmr.npz")
    STATIC_CAM = os.environ.get("STATIC_CAM", "1") == "1"
    FALLBACK_STATIC_CAM = os.environ.get("FALLBACK_STATIC_CAM", "1") == "1"
    FPS = float(os.environ.get("FPS", "24"))
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

    # 0. Reassemble chunked SMPLX_NEUTRAL.npz if uploaded in <=25MB chunks (bypasses Jupyter 50MB PUT cap)
    if not os.path.exists(SMPLX_NPZ):
        import glob
        parts = sorted(glob.glob("/content/smplx.part.*"))
        if parts:
            print(f"[Setup] Reassembling {len(parts)} chunks -> {SMPLX_NPZ}", flush=True)
            with open(SMPLX_NPZ, "wb") as out_f:
                for pt in parts:
                    with open(pt, "rb") as in_f:
                        out_f.write(in_f.read())

    # Fail fast before spending GPU time on downloads/installs
    for label, path in [("INPUT_VIDEO", INPUT_VIDEO), ("SMPLX_NEUTRAL.npz", SMPLX_NPZ)]:
        if not os.path.exists(path):
            print(
                f"[ERROR] Missing required file {label}: {path}\n"
                f"  - Upload your clip to {INPUT_VIDEO}\n"
                f"  - Register & download SMPLX_NEUTRAL.npz from https://smpl-x.is.tue.mpg.de/ and upload to {SMPLX_NPZ}",
                flush=True,
            )
            sys.exit(2)

    run("nvidia-smi", "gpu-check")

    # 1. Clone GVHMR at runtime (external tool, never vendored in MIT repo)
    GVHMR_DIR = "/content/GVHMR"
    if not os.path.exists(GVHMR_DIR):
        run(f"git clone --depth 1 https://github.com/zju3dv/GVHMR.git {GVHMR_DIR}", "clone-gvhmr")

    # 2. Install lightweight inference dependencies (prebuilt wheels, skips slow C++ compiles)
    run(
        "pip install -q lightning hydra-core hydra-zen hydra_colorlog rich "
        "timm einops smplx trimesh ultralytics lap av imageio ffmpeg-python yacs termcolor",
        "pip-deps",
    )
    run(f"pip install -q --no-deps -e {GVHMR_DIR}", "install-gvhmr-editable")

    # 3. Install pure-PyTorch pytorch3d.transforms shim ONLY if pytorch3d is not already installed
    shim_code = r'''
import os, sys, site
try:
    import pytorch3d.transforms  # noqa: F401
    print("[Shim] Native pytorch3d already available.")
    sys.exit(0)
except Exception:
    pass

sp = site.getsitepackages()[0]
pkg_dir = os.path.join(sp, "pytorch3d")
os.makedirs(pkg_dir, exist_ok=True)
with open(os.path.join(pkg_dir, "__init__.py"), "w") as f:
    f.write("from . import transforms\n")

transforms_py = """
import torch
import torch.nn.functional as F

def _copysign(a, b):
    signs_differ = (a < 0) != (b < 0)
    return torch.where(signs_differ, -a, a)

def _sqrt_positive_part(x):
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret

def quaternion_to_matrix(quaternions):
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1).clamp(min=1e-12)
    o = torch.stack((
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
    ), -1)
    return o.reshape(quaternions.shape[:-1] + (3, 3))

def axis_angle_to_quaternion(axis_angle):
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half_angles = angles * 0.5
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48.0
    return torch.cat([torch.cos(half_angles), axis_angle * sin_half_angles_over_angles], dim=-1)

def axis_angle_to_matrix(axis_angle):
    return quaternion_to_matrix(axis_angle_to_quaternion(axis_angle))

def matrix_to_quaternion(matrix):
    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(matrix.reshape(batch_dim + (9,)), dim=-1)
    q_abs = _sqrt_positive_part(torch.stack([
        1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22,
        1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22,
    ], dim=-1))
    quat_by_rijk = torch.stack([
        torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
        torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
        torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
        torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
    ], dim=-2)
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    out = quat_candidates[F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :].reshape(batch_dim + (4,))
    return out

def quaternion_to_axis_angle(quaternions):
    norms = torch.norm(quaternions[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quaternions[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48.0
    return quaternions[..., 1:] / sin_half_angles_over_angles

def matrix_to_axis_angle(matrix):
    return quaternion_to_axis_angle(matrix_to_quaternion(matrix))

def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)

def matrix_to_rotation_6d(matrix):
    batch_dim = matrix.size()[:-2]
    return matrix[..., :2, :].clone().reshape(batch_dim + (6,))

def so3_exp_map(log_rot, eps=0.0001):
    return axis_angle_to_matrix(log_rot)

def so3_log_map(R, eps=0.0001, cos_bound=1e-4):
    return matrix_to_axis_angle(R)

def _axis_angle_rotation(axis, angle):
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)
    if axis == "X":
        R_flat = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        R_flat = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    else:
        R_flat = (cos, -sin, zero, sin, cos, zero, zero, zero, one)
    return torch.stack(R_flat, -1).reshape(angle.shape + (3, 3))

def euler_angles_to_matrix(euler_angles, convention):
    matrices = [_axis_angle_rotation(c, e) for c, e in zip(convention, torch.unbind(euler_angles, -1))]
    return torch.matmul(torch.matmul(matrices[0], matrices[1]), matrices[2])
"""
with open(os.path.join(pkg_dir, "transforms.py"), "w") as f:
    f.write(transforms_py)
ops_dir = os.path.join(pkg_dir, "ops")
os.makedirs(ops_dir, exist_ok=True)
with open(os.path.join(ops_dir, "__init__.py"), "w") as f:
    f.write("from . import knn\n")
with open(os.path.join(ops_dir, "knn.py"), "w") as f:
    f.write("def knn_points(*a, **k): raise NotImplementedError('knn not needed for GVHMR inference')\n")
print("[Shim] Installed pure-PyTorch pytorch3d.transforms + ops.knn shim at", pkg_dir)
'''
    with open("/content/install_p3d_shim.py", "w") as f:
        f.write(shim_code)
    run("python3 /content/install_p3d_shim.py", "pytorch3d-transforms-shim")

    # 4. Stage pretrained checkpoints from camenduru/GVHMR HuggingFace mirror + body models
    ckpt_root = os.path.join(GVHMR_DIR, "inputs", "checkpoints")
    hf_base = "https://huggingface.co/camenduru/GVHMR/resolve/main"
    downloads = [
        ("gvhmr/gvhmr_siga24_release.ckpt", f"{hf_base}/gvhmr/gvhmr_siga24_release.ckpt"),
        ("hmr2/epoch=10-step=25000.ckpt", f"{hf_base}/hmr2/epoch=10-step=25000.ckpt"),
        ("vitpose/vitpose-h-multi-coco.pth", f"{hf_base}/vitpose/vitpose-h-multi-coco.pth"),
        ("yolo/yolov8x.pt", f"{hf_base}/yolo/yolov8x.pt"),
    ]
    for rel, url in downloads:
        dst = os.path.join(ckpt_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            run(f"curl -fSL --retry 3 -o '{dst}' '{url}'", f"dl-{os.path.basename(rel)}")

    smplx_dst = os.path.join(ckpt_root, "body_models", "smplx", "SMPLX_NEUTRAL.npz")
    os.makedirs(os.path.dirname(smplx_dst), exist_ok=True)
    if not os.path.exists(smplx_dst):
        os.symlink(os.path.abspath(SMPLX_NPZ), smplx_dst)

    if not os.path.exists(SMPL_PKL):
        run(
            f"curl -fSL --retry 3 -o '{SMPL_PKL}' "
            "https://huggingface.co/vsadhu1/MotionGPT-smpl-models/resolve/main/smpl/SMPL_NEUTRAL.pkl",
            "dl-smpl-neutral",
        )
    smpl_dst = os.path.join(ckpt_root, "body_models", "smpl", "SMPL_NEUTRAL.pkl")
    os.makedirs(os.path.dirname(smpl_dst), exist_ok=True)
    if not os.path.exists(smpl_dst):
        os.symlink(os.path.abspath(SMPL_PKL), smpl_dst)

    # 5. Run GVHMR inference ONLY (directly calls hmr4d.utils.preproc — zero dependency on pytorch3d.renderer!)
    infer_py = rf'''
import os, shutil, sys, types
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
from pathlib import Path
import torch
from hydra import initialize_config_module, compose
from hydra.utils import instantiate

sys.path.insert(0, {SCRIPT_DIR!r})
from colab_extract_gvhmr import resolve_camera_rotations

video_path = Path({INPUT_VIDEO!r})
static_cam = {STATIC_CAM!r}
fallback_static_cam = {FALLBACK_STATIC_CAM!r}

# Stub unused viz/training-only imports eagerly pulled by register_store_gvhmr()
class _StubMod(types.ModuleType):
    __path__ = []
    __motionlock_stub__ = True
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return object

for _mod in [
    "pycolmap",
    "wis3d",
    "open3d",
    "tensorboardX",
    "ipdb",
    "pytorch3d.renderer",
    "pytorch3d.renderer.cameras",
    "pytorch3d.structures",
    "pytorch3d.structures.meshes",
]:
    if _mod not in sys.modules:
        try:
            __import__(_mod)
        except Exception:
            sys.modules[_mod] = _StubMod(_mod)

os.chdir({GVHMR_DIR!r})
sys.path.insert(0, {GVHMR_DIR!r})

from hmr4d.configs import register_store_gvhmr
from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL  # noqa: F401 - registers model/gvhmr/gvhmr_pl_demo
from hmr4d.utils.net_utils import detach_to_cpu
from hmr4d.utils.video_io_utils import get_video_lwh
from hmr4d.utils.preproc import Tracker, Extractor, VitPoseExtractor, SimpleVO
from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy, estimate_K
from hmr4d.utils.geo_transform import compute_cam_angvel

with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
    register_store_gvhmr()
    cfg = compose(
        config_name="demo",
        overrides=[
            f"video_name={{video_path.stem}}",
            f"static_cam={{static_cam}}",
            "use_dpvo=False",
            "verbose=False",
            "output_root=/content/gvhmr_out",
        ],
    )

Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
Path(cfg.preprocess_dir).mkdir(parents=True, exist_ok=True)

dst_vid = Path(cfg.video_path)
if dst_vid.resolve() != video_path.resolve():
    shutil.copy2(str(video_path), str(dst_vid))

length, width, height = get_video_lwh(dst_vid)
print(
    f"[GVHMR] Video={{dst_vid}} L={{length}} W={{width}} H={{height}} "
    f"static_cam={{static_cam}} fallback_static_cam={{fallback_static_cam}}",
    flush=True,
)

# Preprocess: YOLO Tracker -> ViTPose -> HMR2 ViT Features -> guarded SimpleVO
tracker = Tracker()
bbx_xyxy = tracker.get_one_track(str(dst_vid)).float()
bbx_xys = get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float()
del tracker
torch.cuda.empty_cache()

vitpose = VitPoseExtractor().extract(str(dst_vid), bbx_xys)
torch.cuda.empty_cache()

vit_features = Extractor().extract_video_features(str(dst_vid), bbx_xys)
torch.cuda.empty_cache()

R_w2c_np, effective_static_cam, cam_note = resolve_camera_rotations(
    str(dst_vid),
    length,
    static_cam=static_cam,
    fallback_static_cam=fallback_static_cam,
    pycolmap_mod=sys.modules.get("pycolmap"),
    simple_vo_runner=lambda vp: SimpleVO(vp, scale=0.5, step=8, method="sift", f_mm=None).compute(),
)
print(f"[GVHMR] Camera mode={{cam_note}} effective_static_cam={{effective_static_cam}}", flush=True)
R_w2c = torch.from_numpy(R_w2c_np)

K_fullimg = estimate_K(width, height).repeat(length, 1, 1)
data = {{
    "length": torch.tensor(length),
    "bbx_xys": bbx_xys,
    "kp2d": vitpose,
    "K_fullimg": K_fullimg,
    "cam_angvel": compute_cam_angvel(R_w2c),
    "f_imgseq": vit_features,
}}

model = instantiate(cfg.model, _recursive_=False)
model.load_pretrained_model(cfg.ckpt_path)
model = model.eval().cuda()
pred = detach_to_cpu(model.predict(data, static_cam=effective_static_cam))

out_pt = Path("/content/hmr4d_results.pt")
torch.save(pred, out_pt)
print("[GVHMR] Saved", out_pt, "keys:", list(pred["smpl_params_global"].keys()), flush=True)
'''
    with open("/content/run_gvhmr_infer.py", "w", encoding="utf-8") as f:
        f.write(infer_py)

    run("python3 /content/run_gvhmr_infer.py", "gvhmr-infer")

    # 6. Bridge hmr4d_results.pt -> MotionLock Blender Z-up smpl_motion.npz + Foot-Contact Lock
    bridge_script = "/content/import_rgbmocap_gvhmr.py"
    if not os.path.exists(bridge_script):
        bridge_script = os.path.join(SCRIPT_DIR, "import_rgbmocap_gvhmr.py")

    run(
        f"python3 '{bridge_script}' "
        f"--input /content/hmr4d_results.pt "
        f"--smpl-pkl '{SMPL_PKL}' "
        f"--output '{OUT_NPZ}' "
        f"--coord gvhmr --fps {FPS}",
        "bridge-to-motionlock",
    )

    print(f"\n[MotionLock GVHMR] DONE in {time.time() - t0:.1f}s -> {OUT_NPZ}", flush=True)


if __name__ == "__main__":
    main()
