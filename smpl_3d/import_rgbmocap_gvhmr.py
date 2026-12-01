#!/usr/bin/env python3
"""
MotionLock v0.3 — GVHMR / FlowHMR / RGB MoCap SMPL Bridge (100% Pure-NumPy MIT)

Converts world-grounded SMPL pose exports from GVHMR (hmr4d_results.pt), FlowHMR,
or RGB MoCap (.npz / .pt containing body_pose, global_orient, transl, betas) directly
into MotionLock's exact Blender-ready contract:
  smpl_motion.npz -> verts (T, 6890, 3), faces (13776, 3), joints (T, 24, 3), rw_rot (T, 3, 3)

No non-MIT code vendored. Runs locally or on Colab using only NumPy + SMPL_NEUTRAL.pkl.

Usage:
  python3 smpl_3d/import_rgbmocap_gvhmr.py \
      --input hmr4d_results.pt \
      --smpl-pkl /path/to/SMPL_NEUTRAL.pkl \
      --output smpl_motion.npz \
      --coord y_up --fps 24
"""

import argparse
import os
import pickle
import sys
import types
import numpy as np

from foot_contact_lock import apply_foot_contact_lock, gaussian_smooth_1d


SMPL_RW_CHAIN = [0, 3, 6, 9, 14, 17, 19, 21]

# Coordinate basis matrices into Blender Z-up (X right, Y forward, Z up, front camera at -Y)
COORD_TO_BLENDER_Z = {
    # GVHMR smpl_params_global (Y-up, camera looks along +Z so subject facing camera looks -Z):
    # X -> -X, Y (up) -> +Z, Z -> +Y  (det=+1, subject faces -Y front Blender camera)
    "gvhmr": np.array([
        [-1.0, 0.0, 0.0],
        [ 0.0, 0.0, 1.0],
        [ 0.0, 1.0, 0.0],
    ], dtype=np.float32),
    # Generic OpenGL / Three.js Y-up (subject faces +Z toward viewer):
    # X -> X, Y (up) -> Z, Z (toward viewer) -> -Y
    "y_up": np.array([
        [1.0, 0.0,  0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0,  0.0],
    ], dtype=np.float32),
    # OpenCV camera space (X right, Y down, Z forward)
    "opencv": np.array([
        [1.0,  0.0, 0.0],
        [0.0,  0.0, 1.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float32),
    # Already Blender Z-up
    "z_up": np.eye(3, dtype=np.float32),
}


def rodrigues_batch(aa: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues axis-angle (..., 3) -> rotation matrix (..., 3, 3)."""
    orig_shape = aa.shape[:-1]
    flat = aa.reshape(-1, 3).astype(np.float64)
    theta = np.linalg.norm(flat, axis=1, keepdims=True)
    small = theta < 1e-8
    safe_theta = np.where(small, 1.0, theta)
    k = flat / safe_theta
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]

    zero = np.zeros_like(kx)
    K = np.stack([
        zero, -kz, ky,
        kz, zero, -kx,
        -ky, kx, zero,
    ], axis=1).reshape(-1, 3, 3)

    sin_t = np.sin(theta)[:, :, None]
    cos_t = np.cos(theta)[:, :, None]
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), (flat.shape[0], 3, 3)).copy()
    R = eye + sin_t * K + (1.0 - cos_t) * (K @ K)
    R[small[:, 0]] = np.eye(3, dtype=np.float64)
    return R.reshape(*orig_shape, 3, 3).astype(np.float32)


def load_smpl_model_pkl(smpl_pkl_path: str) -> dict:
    """Load SMPL_NEUTRAL.pkl cleanly without requiring chumpy installed."""
    class _FakeCh:
        def __setstate__(self, state):
            self.__dict__.update(state)

    for modname in ["chumpy", "chumpy.ch", "chumpy.reordering", "chumpy.utils", "chumpy.logic"]:
        if modname not in sys.modules:
            m = types.ModuleType(modname)
            m.Ch = _FakeCh
            sys.modules[modname] = m

    with open(smpl_pkl_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")

    def _to_dense(x):
        if hasattr(x, "toarray"):
            return np.asarray(x.toarray(), dtype=np.float32)
        if hasattr(x, "x"):
            return _to_dense(x.x)
        if hasattr(x, "r"):
            return _to_dense(x.r)
        return np.asarray(x, dtype=np.float32)

    return {
        "v_template": _to_dense(raw["v_template"]),      # (6890, 3)
        "shapedirs": _to_dense(raw["shapedirs"]),        # (6890, 3, 10)
        "posedirs": _to_dense(raw["posedirs"]),          # (6890, 3, 207)
        "J_regressor": _to_dense(raw["J_regressor"]),    # (24, 6890)
        "weights": _to_dense(raw["weights"]),            # (6890, 24)
        "kintree_table": np.asarray(raw["kintree_table"], dtype=np.int32),  # (2, 24)
        "faces": np.asarray(raw["f"], dtype=np.int32),   # (13776, 3)
    }


def smpl_lbs_forward(
    smpl: dict,
    global_orient: np.ndarray,
    body_pose: np.ndarray,
    transl: np.ndarray,
    betas: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure-NumPy SMPL Linear Blend Skinning (LBS).
    Args:
      global_orient : (T, 3) axis-angle root orientation
      body_pose     : (T, 69) or (T, 23, 3) axis-angle body joints
      transl        : (T, 3) root translation in meters
      betas         : optional (10,) or (T, 10) shape parameters
    Returns:
      verts  : (T, V, 3)
      joints : (T, 24, 3)
      rw_rot : (T, 3, 3) right-wrist global rotation matrix
    """
    T = global_orient.shape[0]
    bp = body_pose.reshape(T, 23, 3).astype(np.float32)
    full_pose = np.concatenate([global_orient.reshape(T, 1, 3).astype(np.float32), bp], axis=1)  # (T, 24, 3)
    rot_mats = rodrigues_batch(full_pose)  # (T, 24, 3, 3)

    v_template = smpl["v_template"]
    shapedirs = smpl["shapedirs"]
    posedirs = smpl["posedirs"]
    J_reg = smpl["J_regressor"]
    weights = smpl["weights"]
    parents = smpl["kintree_table"][0]
    n_betas = shapedirs.shape[2]

    if betas is None:
        beta_vec = np.zeros((n_betas,), dtype=np.float32)
    else:
        b = np.asarray(betas, dtype=np.float32)
        if b.ndim == 2:
            b = np.mean(b, axis=0)
        beta_vec = np.zeros((n_betas,), dtype=np.float32)
        k = min(n_betas, b.shape[0])
        beta_vec[:k] = b[:k]

    v_shaped = v_template + np.einsum("vck,k->vc", shapedirs, beta_vec)  # (V, 3)
    J = J_reg @ v_shaped  # (24, 3)
    eye3 = np.eye(3, dtype=np.float32)

    V = v_template.shape[0]
    verts_out = np.empty((T, V, 3), dtype=np.float32)
    joints_out = np.empty((T, 24, 3), dtype=np.float32)
    rw_rot_out = np.empty((T, 3, 3), dtype=np.float32)

    # Pre-reshape posedirs for fast pose-blend-shape matmul: (V*3, 207)
    posedirs_flat = posedirs.reshape(-1, posedirs.shape[2])

    for t in range(T):
        # Pose blend shapes
        pose_feat = (rot_mats[t, 1:] - eye3[None, :, :]).reshape(-1)  # (207,)
        v_posed = v_shaped + (posedirs_flat @ pose_feat).reshape(V, 3)

        # Forward kinematics along SMPL kinematic tree
        G = np.zeros((24, 4, 4), dtype=np.float32)
        G[0, :3, :3] = rot_mats[t, 0]
        G[0, :3, 3] = J[0]
        G[0, 3, 3] = 1.0

        for j in range(1, 24):
            p = int(parents[j])
            local_T = np.eye(4, dtype=np.float32)
            local_T[:3, :3] = rot_mats[t, j]
            local_T[:3, 3] = J[j] - J[p]
            G[j] = G[p] @ local_T

        joints_t = G[:, :3, 3].copy()
        rw_rot_out[t] = G[SMPL_RW_CHAIN[-1], :3, :3]

        # Remove rest-pose joint offset for skinning matrices
        G_rel = G.copy()
        for j in range(24):
            G_rel[j, :3, 3] -= G[j, :3, :3] @ J[j]

        # Blend skinning transform per vertex: (V, 4, 4)
        T_v = np.tensordot(weights, G_rel, axes=([1], [0]))  # (V, 4, 4)
        v_h = np.concatenate([v_posed, np.ones((V, 1), dtype=np.float32)], axis=1)
        v_skinned = np.einsum("vij,vj->vi", T_v, v_h)[:, :3]

        verts_out[t] = v_skinned + transl[t][None, :]
        joints_out[t] = joints_t + transl[t][None, :]

    return verts_out, joints_out, rw_rot_out


def load_smpl_params_file(input_path: str) -> dict:
    """
    Load SMPL pose parameters from either:
      - GVHMR hmr4d_results.pt (PyTorch dict with 'smpl_params_global' or top-level keys)
      - Standard .npz (RGB MoCap / FlowHMR / MotionLock SMPL export)
    """
    ext = os.path.splitext(input_path)[1].lower()
    if ext in (".pt", ".pth"):
        import torch
        raw = torch.load(input_path, map_location="cpu", weights_only=False)
    elif ext == ".npz":
        raw = dict(np.load(input_path, allow_pickle=True))
    else:
        raise ValueError(f"Unsupported input format: {ext} (expected .pt, .pth, or .npz)")

    # Support GVHMR nested structure: raw['smpl_params_global'] or raw['smpl_params_incam']
    params = raw.get("smpl_params_global") or raw.get("smpl_params_incam") or raw

    def _as_np(val):
        if val is None:
            return None
        if hasattr(val, "detach"):
            return val.detach().cpu().numpy().astype(np.float32)
        return np.asarray(val, dtype=np.float32)

    global_orient = _as_np(params.get("global_orient"))
    body_pose = _as_np(params.get("body_pose"))
    transl = _as_np(params.get("transl"))
    betas = _as_np(params.get("betas"))

    # Support full 72-dim 'poses' / 'pose' format
    if (global_orient is None or body_pose is None) and ("poses" in params or "pose" in params):
        full = _as_np(params.get("poses") if "poses" in params else params.get("pose"))
        T = full.shape[0]
        full = full.reshape(T, -1)
        global_orient = full[:, :3]
        body_pose = full[:, 3:72]

    if global_orient is None or body_pose is None:
        raise KeyError("Input file must contain (global_orient, body_pose) or full 72-dim poses.")

    T = global_orient.shape[0]
    if transl is None:
        transl = np.zeros((T, 3), dtype=np.float32)

    bp = body_pose.reshape(T, -1)
    if bp.shape[1] == 63:
        # GVHMR / SMPL-X predicts 21 body joints (63 dims); pad 2 SMPL dummy hand joints -> 69 dims
        bp = np.concatenate([bp, np.zeros((T, 6), dtype=np.float32)], axis=1)
    elif bp.shape[1] > 69:
        bp = bp[:, :69]
    elif bp.shape[1] != 69:
        raise ValueError(f"Expected body_pose width 63 (SMPL-X/GVHMR) or 69 (SMPL), got {bp.shape[1]}")

    return {
        "global_orient": global_orient.reshape(T, 3),
        "body_pose": bp.astype(np.float32),
        "transl": transl.reshape(T, 3),
        "betas": betas,
    }


def convert_smpl_params_to_motionlock(
    params: dict,
    smpl: dict,
    coord: str = "y_up",
    fps: float = 24.0,
    smooth_sigma: float = 0.7,
    enable_foot_lock: bool = True,
) -> tuple[dict, dict]:
    """Convert raw SMPL params into MotionLock Blender Z-up dict + diagnostic stats."""
    if coord not in COORD_TO_BLENDER_Z:
        raise ValueError(f"Unknown coord '{coord}'. Choose from: {list(COORD_TO_BLENDER_Z)}")

    verts_src, joints_src, rw_rot_src = smpl_lbs_forward(
        smpl,
        global_orient=params["global_orient"],
        body_pose=params["body_pose"],
        transl=params["transl"],
        betas=params.get("betas"),
    )

    M = COORD_TO_BLENDER_Z[coord]
    verts_z = np.einsum("ij,tnj->tni", M, verts_src).astype(np.float32)
    joints_z = np.einsum("ij,tnj->tni", M, joints_src).astype(np.float32)
    rw_rot_z = np.einsum("ij,tjk->tik", M, rw_rot_src).astype(np.float32)

    if smooth_sigma > 0:
        verts_z = gaussian_smooth_1d(verts_z, sigma=smooth_sigma, radius=3)
        joints_z = gaussian_smooth_1d(joints_z, sigma=smooth_sigma, radius=3)

    stats = {"frames": int(verts_z.shape[0]), "foot_lock": False}
    if enable_foot_lock:
        verts_z, joints_z, fl_stats = apply_foot_contact_lock(verts_z, joints_z, fps=fps, rw_rot=rw_rot_z)
        stats.update({"foot_lock": True, **fl_stats})

    out = {
        "verts": verts_z,
        "faces": smpl["faces"],
        "joints": joints_z,
        "rw_rot": rw_rot_z,
    }
    return out, stats


def main():
    ap = argparse.ArgumentParser(description="Convert GVHMR / FlowHMR / RGB MoCap SMPL output to MotionLock .npz")
    ap.add_argument("--input", required=True, help="Path to GVHMR hmr4d_results.pt or SMPL .npz")
    ap.add_argument("--smpl-pkl", required=True, help="Path to SMPL_NEUTRAL.pkl")
    ap.add_argument("--output", required=True, help="Output MotionLock smpl_motion.npz")
    ap.add_argument("--coord", default="gvhmr", choices=list(COORD_TO_BLENDER_Z), help="Input coordinate system (default: gvhmr)")
    ap.add_argument("--fps", type=float, default=24.0, help="Frame rate (default: 24)")
    ap.add_argument("--no-foot-lock", action="store_true", help="Disable foot-sliding contact lock")
    args = ap.parse_args()

    smpl = load_smpl_model_pkl(args.smpl_pkl)
    params = load_smpl_params_file(args.input)
    out, stats = convert_smpl_params_to_motionlock(
        params, smpl, coord=args.coord, fps=args.fps, enable_foot_lock=not args.no_foot_lock
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez_compressed(args.output, **out)
    print(f"[MotionLock Bridge] Saved {args.output} | verts={out['verts'].shape} | {stats}")


if __name__ == "__main__":
    main()
