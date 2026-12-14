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
  MAX_PERSONS         : max tracked actors to extract (default "1"; set "2".."4" for multi-person whitebox)
  MIN_TRACK_RATIO     : minimum visible frame ratio [0..1] for secondary tracks (default "0.25")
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


def _bbox_iou_xyxy(a, b) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def _moving_average_1d_edge(arr, window: int = 5):
    import numpy as np

    out = np.asarray(arr, dtype=np.float32)
    T = out.shape[0]
    if T <= 1 or window <= 1:
        return out.copy()
    w = min(int(window), T)
    if w % 2 == 0:
        w = max(1, w - 1)
    pad = w // 2
    padded = np.pad(out, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones((w,), dtype=np.float32) / float(w)
    res = np.empty_like(out)
    for c in range(out.shape[1]):
        res[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    return res


def select_multi_person_tracks(
    track_history,
    length: int,
    width: int,
    height: int,
    *,
    max_persons: int = 1,
    min_track_ratio: float = 0.25,
    min_area_ratio: float = 0.08,
    max_dup_iou: float = 0.70,
    smooth_window: int = 5,
) -> list[dict]:
    """Select up to *max_persons* stable actor tracks from YOLO/ByteTrack history.

    - Ranks tracks by normalized bbox area sum (matching GVHMR Tracker.sort_track_length).
    - Always keeps the top-1 track if any detection exists.
    - Filters secondary tracks by visibility ratio, relative bbox area, and duplicate IoU.
    - Linearly interpolates missing/occluded frames (clamping edges) and applies 2-pass
      moving-average smoothing so GVHMR receives continuous ``bbx_xyxy (T, 4)``, while
      preserving exact ``valid_mask (T,)`` for downstream occlusion-aware optimization/render.
    - Orders selected tracks deterministically left-to-right by median bbox center X so
      color assignment (e.g. Actor 0 = cobalt blue, Actor 1 = crimson red) is stable.
    """
    from collections import defaultdict
    import numpy as np

    T = max(1, int(length))
    max_p = max(1, int(max_persons))
    denom_wh = max(1.0, float(width) * float(height))

    id_to_frames = defaultdict(list)
    id_to_boxes = defaultdict(list)
    for fi, frame_dets in enumerate(track_history):
        if fi >= T:
            break
        seen_in_frame = set()
        for det in frame_dets:
            tid = int(det["id"])
            if tid in seen_in_frame:
                continue
            seen_in_frame.add(tid)
            id_to_frames[tid].append(fi)
            id_to_boxes[tid].append(np.asarray(det["bbx_xyxy"], dtype=np.float32)[:4])

    if not id_to_frames:
        return []

    candidates = []
    for tid, fids in id_to_frames.items():
        fids_arr = np.asarray(fids, dtype=np.int64)
        boxes_arr = np.stack(id_to_boxes[tid], axis=0).astype(np.float32)
        wh = np.maximum(0.0, boxes_arr[:, 2:4] - boxes_arr[:, 0:2])
        area_sum = float((wh[:, 0] * wh[:, 1] / denom_wh).sum())
        coverage = float(len(fids_arr)) / float(T)
        median_cx = float(np.median(0.5 * (boxes_arr[:, 0] + boxes_arr[:, 2])))
        candidates.append(
            {
                "track_id": tid,
                "frame_ids": fids_arr,
                "boxes_raw": boxes_arr,
                "frame_map": {int(f): boxes_arr[i] for i, f in enumerate(fids_arr)},
                "area_sum": area_sum,
                "coverage": coverage,
                "median_cx": median_cx,
            }
        )

    candidates.sort(key=lambda c: (c["area_sum"], c["coverage"]), reverse=True)
    top_area = max(candidates[0]["area_sum"], 1e-8)

    selected = []
    for cand in candidates:
        if len(selected) >= max_p:
            break
        if len(selected) > 0:
            if cand["coverage"] < float(min_track_ratio):
                continue
            if cand["area_sum"] < top_area * float(min_area_ratio):
                continue
            is_dup = False
            for prev in selected:
                shared = set(cand["frame_map"].keys()) & set(prev["frame_map"].keys())
                if shared:
                    ious = [_bbox_iou_xyxy(cand["frame_map"][f], prev["frame_map"][f]) for f in shared]
                    if float(np.median(ious)) >= float(max_dup_iou):
                        is_dup = True
                        break
            if is_dup:
                continue
        selected.append(cand)

    # Deterministic left-to-right ordering for multi-actor color stability
    if len(selected) > 1:
        selected.sort(key=lambda c: c["median_cx"])

    all_t = np.arange(T, dtype=np.float64)
    out_tracks = []
    for c in selected:
        fids_arr = c["frame_ids"]
        boxes_arr = c["boxes_raw"]
        valid_mask = np.zeros((T,), dtype=bool)
        valid_mask[fids_arr] = True

        bbx_interp = np.empty((T, 4), dtype=np.float32)
        fids_f = fids_arr.astype(np.float64)
        for col in range(4):
            bbx_interp[:, col] = np.interp(all_t, fids_f, boxes_arr[:, col].astype(np.float64)).astype(np.float32)
        bbx_smooth = _moving_average_1d_edge(bbx_interp, window=smooth_window)
        bbx_smooth = _moving_average_1d_edge(bbx_smooth, window=smooth_window)

        out_tracks.append(
            {
                "track_id": int(c["track_id"]),
                "bbx_xyxy": bbx_smooth,
                "valid_mask": valid_mask,
                "coverage": float(c["coverage"]),
                "area_sum": float(c["area_sum"]),
                "median_cx": float(c["median_cx"]),
            }
        )
    return out_tracks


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
    MAX_PERSONS = max(1, int(os.environ.get("MAX_PERSONS", "1")))
    MIN_TRACK_RATIO = float(os.environ.get("MIN_TRACK_RATIO", "0.25"))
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
import numpy as np
import torch
from hydra import initialize_config_module, compose
from hydra.utils import instantiate

sys.path.insert(0, {SCRIPT_DIR!r})
from colab_extract_gvhmr import resolve_camera_rotations, select_multi_person_tracks

video_path = Path({INPUT_VIDEO!r})
static_cam = {STATIC_CAM!r}
fallback_static_cam = {FALLBACK_STATIC_CAM!r}
max_persons = {MAX_PERSONS!r}
min_track_ratio = {MIN_TRACK_RATIO!r}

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
    f"static_cam={{static_cam}} fallback_static_cam={{fallback_static_cam}} max_persons={{max_persons}}",
    flush=True,
)

# Preprocess: YOLO Tracker -> (Single or Multi-Person Tracks) -> ViTPose -> HMR2 ViT Features -> shared SimpleVO
tracker = Tracker()
if max_persons <= 1:
    bbx_xyxy = tracker.get_one_track(str(dst_vid)).float()
    selected_tracks = [
        {{
            "track_id": 0,
            "bbx_xyxy": bbx_xyxy.cpu().numpy(),
            "valid_mask": np.ones((length,), dtype=bool),
            "coverage": 1.0,
            "area_sum": 1.0,
            "median_cx": float(np.median(0.5 * (bbx_xyxy[:, 0].cpu().numpy() + bbx_xyxy[:, 2].cpu().numpy()))),
        }}
    ]
else:
    track_history = tracker.track(str(dst_vid))
    selected_tracks = select_multi_person_tracks(
        track_history,
        length,
        width,
        height,
        max_persons=max_persons,
        min_track_ratio=min_track_ratio,
    )
    if not selected_tracks:
        raise RuntimeError("[GVHMR] No human tracks detected in video.")
    print(
        f"[GVHMR] Selected {{len(selected_tracks)}}/{{max_persons}} tracks (left->right): "
        + ", ".join(
            f"a{{i}}(id={{tr['track_id']}}, cov={{tr['coverage']*100:.0f}}%, cx={{tr['median_cx']:.0f}}px)"
            for i, tr in enumerate(selected_tracks)
        ),
        flush=True,
    )
del tracker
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
cam_angvel = compute_cam_angvel(R_w2c)
K_fullimg = estimate_K(width, height).repeat(length, 1, 1)

bbx_xys_list = [
    get_bbx_xys_from_xyxy(
        torch.from_numpy(np.asarray(tr["bbx_xyxy"], dtype=np.float32)),
        base_enlarge=1.2,
    ).float()
    for tr in selected_tracks
]

# Run VitPose and ViT feature extractors sequentially to keep T4 VRAM peak equal to 1-person mode
vitpose_extractor = VitPoseExtractor()
kp2d_list = []
for bbx_xys_t in bbx_xys_list:
    kp2d_list.append(vitpose_extractor.extract(str(dst_vid), bbx_xys_t))
    torch.cuda.empty_cache()
del vitpose_extractor
torch.cuda.empty_cache()

vit_feature_extractor = Extractor()
per_actor_inputs = []
for bbx_xys_t, kp2d_t in zip(bbx_xys_list, kp2d_list):
    f_imgseq_t = vit_feature_extractor.extract_video_features(str(dst_vid), bbx_xys_t)
    torch.cuda.empty_cache()
    per_actor_inputs.append(
        {{
            "length": torch.tensor(length),
            "bbx_xys": bbx_xys_t,
            "kp2d": kp2d_t,
            "K_fullimg": K_fullimg,
            "cam_angvel": cam_angvel,
            "f_imgseq": f_imgseq_t,
        }}
    )
del vit_feature_extractor
torch.cuda.empty_cache()

model = instantiate(cfg.model, _recursive_=False)
model.load_pretrained_model(cfg.ckpt_path)
model = model.eval().cuda()

actor_preds = []
for ai, data_k in enumerate(per_actor_inputs):
    pred_k = detach_to_cpu(model.predict(data_k, static_cam=effective_static_cam))
    actor_preds.append(pred_k)
    print(f"[GVHMR] Actor {{ai}} inference complete.", flush=True)

out_pt = Path("/content/hmr4d_results.pt")
if len(actor_preds) == 1:
    out_payload = actor_preds[0]
    out_payload["motionlock_track"] = {{
        "track_id": int(selected_tracks[0]["track_id"]),
        "bbx_xyxy": selected_tracks[0]["bbx_xyxy"],
        "valid_mask": selected_tracks[0]["valid_mask"],
        "coverage": float(selected_tracks[0]["coverage"]),
        "area_sum": float(selected_tracks[0]["area_sum"]),
    }}
    torch.save(out_payload, out_pt)
    print("[GVHMR] Saved single-actor", out_pt, "keys:", list(out_payload["smpl_params_global"].keys()), flush=True)
else:
    actor_records = []
    for ai, (tr, pred_k) in enumerate(zip(selected_tracks, actor_preds)):
        actor_records.append(
            {{
                "actor_idx": ai,
                "track_id": int(tr["track_id"]),
                "bbx_xyxy": tr["bbx_xyxy"],
                "valid_mask": tr["valid_mask"],
                "coverage": float(tr["coverage"]),
                "area_sum": float(tr["area_sum"]),
                "median_cx": float(tr["median_cx"]),
                "smpl_params_global": pred_k["smpl_params_global"],
                "smpl_params_incam": pred_k["smpl_params_incam"],
                "K_fullimg": pred_k.get("K_fullimg", K_fullimg.cpu()),
            }}
        )
    primary_idx = max(range(len(actor_records)), key=lambda i: (actor_records[i]["coverage"], actor_records[i]["area_sum"]))
    bundle = {{
        "multi_person": True,
        "n_actors": len(actor_records),
        "primary_actor_idx": int(primary_idx),
        "K_fullimg": K_fullimg.cpu(),
        "actors": actor_records,
        # Top-level legacy aliases (primary actor) so single-person tools never break
        "smpl_params_global": actor_records[primary_idx]["smpl_params_global"],
        "smpl_params_incam": actor_records[primary_idx]["smpl_params_incam"],
    }}
    torch.save(bundle, out_pt)
    print(f"[GVHMR] Saved multi-actor ({{len(actor_records)}} actors, primary=a{{primary_idx}})", out_pt, flush=True)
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
