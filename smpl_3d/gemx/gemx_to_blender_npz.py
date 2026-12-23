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
"""
import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d


def convert(verts_y, joints_y, conf=None, fps=30.0, floor_sigma=3.0, yaw_deg=180.0):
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
    ap.add_argument("--yaw-deg", type=float, default=180.0, help="rotate about Z so studio cam (-Y) sees the front")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.geom)
    conf = d["static_conf"] if "static_conf" in d.files else None
    v, j, floor = convert(d[f"{a.prefix}_global_verts"], d[f"{a.prefix}_global_joints"], conf, a.fps, yaw_deg=a.yaw_deg)
    meta = {"model": "GEM-X SOMA77 (18056 verts)", "prefix": a.prefix, "floor_y": floor,
            "note": "weight licenses under verification (NVIDIA Open Model License + SAM License)"}
    np.savez_compressed(
        a.out,
        verts=v,
        faces=d["faces"].astype(np.int32),
        root_traj=j[:, 0, :].astype(np.float32),
        fps=np.array([a.fps], np.float32),
        meta_json=np.array([json.dumps(meta)]),
    )
    print(f"saved {a.out}: verts={v.shape} floor={floor:.3f} zmax={v[:,:,2].max():.2f}")


if __name__ == "__main__":
    main()
