#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Two independent GEM-X (SOMA77) single-person runs -> one shared-world duo npz.

GEM-X `motion-video` tracks ONE primary person, so a two-dancer clip is run twice
(each dancer isolated, camera `static`). Each run integrates its own world frame
from its own origin, so the two global frames do not agree. With a static camera the
in-cam -> global map is the same rotation for both people and differs only by a
translation. This script estimates that translation per person (Kabsch on joints)
and shifts person B into person A's world, restoring the real dancer spacing.

Input : two npz from the GEM-X geometry export, each with `global_verts`,
        `global_joints`, `incam_joints`, `faces`, `static_conf`.
Output: npz with `verts_a`, `verts_b`, `faces`, `root_traj`, `fps` (Z-up, floor Z=0),
        consumed by `blender_studio_gemx_duo.py`.
"""
import argparse
import json

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.ndimage import gaussian_filter1d


def kabsch(A, B):
    """Rigid fit B ~= A @ R.T + t."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - ca @ R.T


def mean_translation(incam_j, global_j, step=10):
    ts = [kabsch(incam_j[t], global_j[t])[1] for t in range(0, len(incam_j), step)]
    return np.mean(ts, axis=0)


def to_zup(v, yaw_deg):
    z = np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1).astype(np.float32)
    c, s = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    z[..., :2] = z[..., :2] @ np.array([[c, -s], [s, c]], np.float32).T
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="geom npz of dancer A (world reference)")
    ap.add_argument("--b", required=True, help="geom npz of dancer B (shifted into A's world)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--yaw-deg", type=float, default=180.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--floor-sigma", type=float, default=3.0)
    ap.add_argument("--out-fps", type=float, default=0.0, help="linear-resample mesh sequence to this fps (0 = keep)")
    ap.add_argument("--out-frames", type=int, default=0, help="number of output frames when resampling (t=0 aligned)")
    a = ap.parse_args()
    A, B = np.load(a.a), np.load(a.b)
    shift = mean_translation(A["incam_joints"], A["global_joints"]) - mean_translation(
        B["incam_joints"], B["global_joints"]
    )
    gva, gvb = A["global_verts"], B["global_verts"]
    va = gva.copy()
    vb = gvb + shift.astype(np.float32)
    ja = A["global_joints"]
    jb = B["global_joints"] + shift.astype(np.float32)

    za, zb = to_zup(va, a.yaw_deg), to_zup(vb, a.yaw_deg)
    ra, rb = to_zup(ja[:, 0], a.yaw_deg), to_zup(jb[:, 0], a.yaw_deg)

    # shared floor: lowest vertex of either dancer during (either) foot contact
    conf = np.maximum(A["static_conf"], B["static_conf"])
    contact = conf[:, :4].max(1) > 0.5
    if contact.sum() < 10:
        contact = np.ones(len(za), bool)
    min_z = np.minimum(za[:, :, 2].min(1), zb[:, :, 2].min(1))
    floor = float(np.median(min_z[contact]))
    resid = np.where(contact, min_z - floor, np.nan)
    idx = np.arange(len(za))
    ok = ~np.isnan(resid)
    resid = np.interp(idx, idx[ok], resid[ok])
    off = (floor + gaussian_filter1d(np.clip(resid, -0.15, 0.15), a.floor_sigma, mode="nearest")).astype(np.float32)
    za[:, :, 2] -= off[:, None]
    zb[:, :, 2] -= off[:, None]
    ra[:, 2] -= off
    rb[:, 2] -= off

    out_fps = a.fps
    if a.out_fps > 0:
        n_out = a.out_frames or int(np.floor((len(za) - 1) / a.fps * a.out_fps)) + 1
        pos = np.minimum(np.arange(n_out) * a.fps / a.out_fps, len(za) - 1)
        i0 = np.floor(pos).astype(int)
        i1 = np.minimum(i0 + 1, len(za) - 1)
        w = (pos - i0).astype(np.float32)

        def rs(x):
            ww = w.reshape((-1,) + (1,) * (x.ndim - 1))
            return (x[i0] * (1 - ww) + x[i1] * ww).astype(np.float32)

        za, zb, ra, rb = rs(za), rs(zb), rs(ra), rs(rb)
        out_fps = a.out_fps
        print(f"resampled {a.fps}fps -> {out_fps}fps, {n_out} frames, src idx 0..{pos[-1]:.2f}")

    d = np.linalg.norm((ra - rb)[:, :2], axis=1)
    print(f"shift B->A world (m): {shift.round(3)}")
    print(f"root spacing m: min {d.min():.2f} mean {d.mean():.2f} max {d.max():.2f}")
    print(f"floor={floor:.3f}  zmax A {za[:,:,2].max():.2f} B {zb[:,:,2].max():.2f}")
    meta = {"model": "GEM-X SOMA77 duo (2 independent runs, translation-aligned)",
            "shift_b_to_a_m": shift.tolist(),
            "note": "weight licenses under verification (NVIDIA Open Model License + SAM License)"}
    np.savez_compressed(
        a.out, verts_a=za, verts_b=zb, faces=A["faces"].astype(np.int32),
        root_traj=((ra + rb) / 2).astype(np.float32), fps=np.array([out_fps], np.float32),
        meta_json=np.array([json.dumps(meta)]),
    )
    print("saved", a.out)


if __name__ == "__main__":
    main()
