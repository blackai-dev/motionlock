#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GEM-X (SOMA77) geometry -> MotionLock Blender npz adapter.

Input : npz with `<prefix>_global_verts` (T,V,3, Y-up metres), `<prefix>_global_joints`
        (T,J,3) and `faces`; optional `static_conf` (T,6) = sigmoid contact
        [L_ankle, L_foot, R_ankle, R_foot, L_wrist, R_wrist].
Output: npz consumed by `smpl_3d/blender_studio_anny.py` (Z-up; keys verts, faces,
        root_traj, fps, meta_json). Studio camera mode only.

Conversion: Y-up (x,y,z) -> Z-up (x,-z,y); floor leveled so the median per-frame
lowest vertex during foot contact sits at Z=0.

Step-3 export defaults (GEM-X itself always runs at its native 30 Hz clock; resampling is done HERE only):
  * view yaw   +35 deg   (3/4 view; `--yaw-deg`, allowed [-45, +45] unless `--allow-any-yaw`)
  * focal      50 mm     (`--focal-mm`, written to the npz as `focal_mm`, read by the renderer)
  * output     24.00 fps, frame count snapped DOWN to 17k+5 (MiniMax H3 grid); `--out-fps 30 --no-grid` keeps 30 Hz
Yaw sign: positive yaw turns the subject counter-clockwise seen from above (camera orbits clockwise);
0 = dead-on front view.
"""
import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d


FRONT_YAW_DEG = 180.0        # scene rotation so the studio camera (-Y) sees the subject's front
DEFAULT_VIEW_YAW_DEG = 35.0  # default 3/4 view
DEFAULT_FOCAL_MM = 50.0
YAW_LIMIT_DEG = 45.0
SRC_FPS = 30.0               # GEM-X internal clock (locked)
DEFAULT_OUT_FPS = 24.0


def scene_yaw(view_yaw_deg=DEFAULT_VIEW_YAW_DEG, allow_any=False):
    """View yaw (0 = front) -> scene rotation about Z. Validates the allowed range."""
    if not allow_any and abs(view_yaw_deg) > YAW_LIMIT_DEG + 1e-9:
        raise ValueError(f"--yaw-deg {view_yaw_deg} outside [-{YAW_LIMIT_DEG:g}, +{YAW_LIMIT_DEG:g}]; pass --allow-any-yaw to override")
    return FRONT_YAW_DEG + float(view_yaw_deg)


def grid_17k5(n_frames):
    """Largest 17k+5 <= n_frames (k >= 0). Returns 0 if n_frames < 5."""
    return 0 if n_frames < 5 else 17 * ((n_frames - 5) // 17) + 5


def resample_time(arr, src_fps=SRC_FPS, out_fps=DEFAULT_OUT_FPS, snap_17k5=True):
    """Linear resample (T,...) from src_fps to out_fps starting at t=0; optionally snap length to 17k+5."""
    T = len(arr)
    n = int(np.floor((T - 1) * out_fps / src_fps + 1e-6)) + 1
    if snap_17k5:
        n = grid_17k5(n) or n
    if abs(out_fps - src_fps) < 1e-9 and n == T:
        return arr
    t = np.arange(n) * (src_fps / out_fps)
    i0 = np.minimum(np.floor(t).astype(int), T - 1)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (t - i0).astype(np.float32).reshape((-1,) + (1,) * (arr.ndim - 1))
    return (arr[i0] * (1 - w) + arr[i1] * w).astype(arr.dtype)


def convert(verts_y, joints_y, conf=None, fps=30.0, floor_sigma=3.0, yaw_deg=FRONT_YAW_DEG):
    v = np.stack([verts_y[..., 0], -verts_y[..., 2], verts_y[..., 1]], -1).astype(np.float32)
    j = np.stack([joints_y[..., 0], -joints_y[..., 2], joints_y[..., 1]], -1).astype(np.float32)
    if yaw_deg:
        c, s_ = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
        R = np.array([[c, -s_], [s_, c]], np.float32)
        v[..., :2] = v[..., :2] @ R.T
        j[..., :2] = j[..., :2] @ R.T
    min_z = v[:, :, 2].min(1)
    if conf is not None and (conf[:, :4].max(1) > 0.5).sum() >= 10:
        contact = conf[:, :4].max(1) > 0.5
    else:
        contact = np.ones(len(v), bool)
    floor = float(np.median(min_z[contact]))
    # smooth residual so the floor anchor does not pop
    resid = np.where(contact, min_z - floor, np.nan)
    idx = np.arange(len(v))
    ok = ~np.isnan(resid)
    resid = np.interp(idx, idx[ok], resid[ok])
    dz = gaussian_filter1d(np.clip(resid, -0.15, 0.15), floor_sigma, mode="nearest")
    off = (floor + dz).astype(np.float32)
    v[:, :, 2] -= off[:, None]
    j[:, :, 2] -= off[:, None]
    return v, j, float(floor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--prefix", default="postprocessed", choices=["postprocessed", "raw"])
    ap.add_argument("--yaw-deg", type=float, default=DEFAULT_VIEW_YAW_DEG,
                    help="view yaw in deg, 0 = front, default +35 (3/4); allowed [-45, +45]")
    ap.add_argument("--allow-any-yaw", action="store_true", help="skip the [-45,+45] range check (orbit / bullet-time shots)")
    ap.add_argument("--focal-mm", type=float, default=DEFAULT_FOCAL_MM, help="render focal length in mm, default 50 (35 for wide)")
    ap.add_argument("--out-fps", type=float, default=DEFAULT_OUT_FPS)
    ap.add_argument("--no-grid", action="store_true", help="do not snap frame count to 17k+5")
    ap.add_argument("--src-fps", type=float, default=SRC_FPS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    yaw = scene_yaw(a.yaw_deg, a.allow_any_yaw)
    d = np.load(a.geom)
    conf = d["static_conf"] if "static_conf" in d.files else None
    v, j, floor = convert(d[f"{a.prefix}_global_verts"], d[f"{a.prefix}_global_joints"], conf, a.src_fps, yaw_deg=yaw)
    n_src = len(v)
    v = resample_time(v, a.src_fps, a.out_fps, not a.no_grid)
    j = resample_time(j, a.src_fps, a.out_fps, not a.no_grid)
    meta = {"model": "GEM-X SOMA77 (18056 verts)", "prefix": a.prefix, "floor_y": floor,
            "view_yaw_deg": a.yaw_deg, "focal_mm": a.focal_mm, "src_fps": a.src_fps, "out_fps": a.out_fps,
            "src_frames": n_src, "out_frames": len(v), "grid_17k5": (not a.no_grid),
            "note": "weight licenses under verification (NVIDIA Open Model License + SAM License)"}
    np.savez_compressed(
        a.out,
        verts=v,
        faces=d["faces"].astype(np.int32),
        root_traj=j[:, 0, :].astype(np.float32),
        fps=np.array([a.out_fps], np.float32),
        focal_mm=np.array([a.focal_mm], np.float32),
        meta_json=np.array([json.dumps(meta)]),
    )
    print(f"saved {a.out}: verts={v.shape} src_frames={n_src} out_fps={a.out_fps:g} yaw={a.yaw_deg:+g} focal={a.focal_mm:g}mm "
          f"floor={floor:.3f} zmax={v[:,:,2].max():.2f}")


if __name__ == "__main__":
    main()
