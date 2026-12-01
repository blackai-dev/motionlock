#!/usr/bin/env python3
"""
MotionLock v0.3 — Pure-NumPy Foot-Sliding Contact Lock & Jump-Preserving Ground Alignment (MIT)

Eliminates monocular AI mocap foot-sliding (both NLF and GVHMR/RGB MoCap imports)
while preserving true airborne jumps instead of blindly flattening every frame to Z=0.

Usage (CLI):
  python3 smpl_3d/foot_contact_lock.py input.npz output.npz [--fps 24]
"""

import argparse
import numpy as np


# Standard SMPL 24-joint indices for lower extremities
SMPL_L_ANKLE = 7
SMPL_R_ANKLE = 8
SMPL_L_FOOT = 10
SMPL_R_FOOT = 11


def gaussian_smooth_1d(arr: np.ndarray, sigma: float = 1.2, radius: int = 4) -> np.ndarray:
    """Edge-padded 1D Gaussian smoothing along axis 0."""
    T = arr.shape[0]
    if T <= 2 or sigma <= 0:
        return arr.copy()
    r = min(radius, max(1, T - 1))
    xs = np.arange(-r, r + 1, dtype=np.float32)
    ker = np.exp(-0.5 * (xs / sigma) ** 2)
    ker /= ker.sum()

    flat = arr.reshape(T, -1).astype(np.float32)
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        pad = np.pad(flat[:, c], r, mode="edge")
        out[:, c] = np.convolve(pad, ker, mode="valid")
    return out.reshape(arr.shape)


def _rotation_align_to_z(normal: np.ndarray) -> np.ndarray:
    """Compute minimal right-handed 3x3 rotation matrix aligning unit vector `normal` to [0, 0, 1]."""
    n = np.asarray(normal, dtype=np.float64)
    n /= np.linalg.norm(n) + 1e-12
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(n, target)
    c = float(np.dot(n, target))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        return np.eye(3, dtype=np.float32)
    vx = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
    return R.astype(np.float32)


def level_ground_plane(
    verts_z: np.ndarray,
    joints_z: np.ndarray,
    rw_rot: np.ndarray | None = None,
    fps: float = 24.0,
    max_tilt_deg: float = 15.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """
    Remove small global ground-plane tilt (e.g. from downward-pitched tripod cameras)
    by fitting a robust IRLS plane z = a*x + b*y + c to low-vertical-speed stance feet.
    Leaves stationary-XY sequences and true jumps untouched.
    """
    T = verts_z.shape[0]
    if T < 12:
        return verts_z, joints_z, rw_rot, 0.0

    dt = 1.0 / max(1.0, float(fps))
    l_pos = 0.5 * (joints_z[:, SMPL_L_ANKLE] + joints_z[:, SMPL_L_FOOT])
    r_pos = 0.5 * (joints_z[:, SMPL_R_ANKLE] + joints_z[:, SMPL_R_FOOT])
    use_left = joints_z[:, SMPL_L_FOOT, 2] <= joints_z[:, SMPL_R_FOOT, 2]
    low_xy = np.where(use_left[:, None], l_pos[:, :2], r_pos[:, :2])
    min_vz = np.percentile(verts_z[:, :, 2], 0.3, axis=1).astype(np.float32)

    if max(float(np.ptp(low_xy[:, 0])), float(np.ptp(low_xy[:, 1]))) < 0.25:
        return verts_z, joints_z, rw_rot, 0.0

    vz = np.abs(np.diff(min_vz, prepend=min_vz[0])) / dt
    inliers = vz < 0.35
    if int(np.sum(inliers)) < 12:
        return verts_z, joints_z, rw_rot, 0.0

    A = np.column_stack([low_xy[inliers, 0], low_xy[inliers, 1], np.ones(int(np.sum(inliers)))])
    y = min_vz[inliers]
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    for _ in range(3):
        resid = y - (A @ coef)
        mad = float(np.median(np.abs(resid))) + 1e-4
        keep = np.abs(resid) < 2.5 * mad
        if int(np.sum(keep)) >= 10:
            coef, _, _, _ = np.linalg.lstsq(A[keep], y[keep], rcond=None)

    tilt_deg = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    if tilt_deg < 0.3 or tilt_deg > max_tilt_deg:
        return verts_z, joints_z, rw_rot, 0.0

    normal = np.array([-coef[0], -coef[1], 1.0], dtype=np.float64)
    R = _rotation_align_to_z(normal)
    verts_out = np.einsum("ij,tnj->tni", R, verts_z).astype(np.float32)
    joints_out = np.einsum("ij,tnj->tni", R, joints_z).astype(np.float32)
    rw_out = np.einsum("ij,tjk->tik", R, rw_rot).astype(np.float32) if rw_rot is not None else None
    return verts_out, joints_out, rw_out, round(tilt_deg, 2)


def _detect_foot_contacts(
    joints_z: np.ndarray,
    fps: float = 24.0,
    vel_thresh_mps: float = 0.45,
    vz_thresh_mps: float = 0.35,
    height_thresh_m: float = 0.09,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detect grounded stance frames for left & right feet using XY speed, vertical speed, and height above floor.
    Returns boolean masks (left_contact, right_contact) of shape (T,).
    """
    T = joints_z.shape[0]
    dt = 1.0 / max(1.0, float(fps))

    # Representative foot point = average of ankle & toe/foot joint
    l_pos = 0.5 * (joints_z[:, SMPL_L_ANKLE] + joints_z[:, SMPL_L_FOOT])
    r_pos = 0.5 * (joints_z[:, SMPL_R_ANKLE] + joints_z[:, SMPL_R_FOOT])

    # Estimate floor reference from the 5th percentile of foot heights
    floor_ref = float(np.percentile(np.concatenate([l_pos[:, 2], r_pos[:, 2]]), 5.0))

    def _speed_xy(pos: np.ndarray) -> np.ndarray:
        if T <= 1:
            return np.zeros((T,), dtype=np.float32)
        diff = np.diff(pos[:, :2], axis=0, prepend=pos[:1, :2])
        return np.linalg.norm(diff, axis=1) / dt

    def _speed_z(pos: np.ndarray) -> np.ndarray:
        if T <= 1:
            return np.zeros((T,), dtype=np.float32)
        return np.abs(np.diff(pos[:, 2], axis=0, prepend=pos[:1, 2])) / dt

    l_contact = (_speed_xy(l_pos) < vel_thresh_mps) & (_speed_z(l_pos) < vz_thresh_mps) & ((l_pos[:, 2] - floor_ref) < height_thresh_m)
    r_contact = (_speed_xy(r_pos) < vel_thresh_mps) & (_speed_z(r_pos) < vz_thresh_mps) & ((r_pos[:, 2] - floor_ref) < height_thresh_m)

    # Morphological cleanup: drop isolated 1-frame contact spikes
    for mask in (l_contact, r_contact):
        if T >= 3:
            for t in range(1, T - 1):
                if mask[t] and not mask[t - 1] and not mask[t + 1]:
                    mask[t] = False
                elif not mask[t] and mask[t - 1] and mask[t + 1]:
                    mask[t] = True

    return l_contact, r_contact


def measure_foot_slide_mps(joints_z: np.ndarray, fps: float = 24.0) -> float:
    """Measure average horizontal foot sliding speed (m/s) during grounded stance frames."""
    l_c, r_c = _detect_foot_contacts(joints_z, fps=fps)
    dt = 1.0 / max(1.0, float(fps))
    l_pos = 0.5 * (joints_z[:, SMPL_L_ANKLE] + joints_z[:, SMPL_L_FOOT])
    r_pos = 0.5 * (joints_z[:, SMPL_R_ANKLE] + joints_z[:, SMPL_R_FOOT])

    speeds = []
    for pos, mask in ((l_pos, l_c), (r_pos, r_c)):
        for t in range(1, joints_z.shape[0]):
            if mask[t] and mask[t - 1]:
                speeds.append(float(np.linalg.norm(pos[t, :2] - pos[t - 1, :2])) / dt)
    return float(np.mean(speeds)) if speeds else 0.0


def apply_foot_contact_lock(
    verts_z: np.ndarray,
    joints_z: np.ndarray,
    fps: float = 24.0,
    vel_thresh_mps: float = 0.45,
    height_thresh_m: float = 0.09,
    smooth_sigma: float = 1.6,
    level_ground: bool = True,
    rw_rot: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Lock planted feet in XY and ground Z=0 during stance segments while preserving true jumps.
    Operates cleanly on MotionLock Z-up (T, 6890, 3) verts & (T, 24, 3) joints.
    If `rw_rot` is passed, it is updated in-place when ground-plane leveling rotates the scene.
    """
    verts = verts_z.astype(np.float32).copy()
    joints = joints_z.astype(np.float32).copy()
    T = verts.shape[0]
    if T <= 2:
        return verts, joints, {"frames": T, "slide_before_mps": 0.0, "slide_after_mps": 0.0}

    tilt_deg = 0.0
    if level_ground:
        verts, joints, rw_leveled, tilt_deg = level_ground_plane(verts, joints, rw_rot=rw_rot, fps=fps)
        if rw_rot is not None and rw_leveled is not None:
            rw_rot[...] = rw_leveled

    slide_before = measure_foot_slide_mps(joints, fps=fps)
    l_c, r_c = _detect_foot_contacts(
        joints, fps=fps, vel_thresh_mps=vel_thresh_mps, height_thresh_m=height_thresh_m
    )

    l_pos = 0.5 * (joints[:, SMPL_L_ANKLE] + joints[:, SMPL_L_FOOT])
    r_pos = 0.5 * (joints[:, SMPL_R_ANKLE] + joints[:, SMPL_R_FOOT])

    # 1. Accumulate XY root drift correction across grounded stance steps
    root_shift_xy = np.zeros((T, 2), dtype=np.float32)
    cum_dx = np.zeros((2,), dtype=np.float32)

    for t in range(1, T):
        drifts = []
        if l_c[t] and l_c[t - 1]:
            drifts.append(l_pos[t, :2] - l_pos[t - 1, :2])
        if r_c[t] and r_c[t - 1]:
            drifts.append(r_pos[t, :2] - r_pos[t - 1, :2])
        if drifts:
            # Cancel mean planted-foot XY slip on this step
            cum_dx -= np.mean(drifts, axis=0)
        root_shift_xy[t] = cum_dx

    # Smooth the XY correction curve slightly so transitions into/out of stance never pop
    if smooth_sigma > 0:
        root_shift_xy = gaussian_smooth_1d(root_shift_xy, sigma=smooth_sigma, radius=3)

    verts[:, :, :2] += root_shift_xy[:, None, :]
    joints[:, :, :2] += root_shift_xy[:, None, :]

    # Re-center XY around origin
    mean_xy = np.mean(joints[:, 0, :2], axis=0)
    verts[:, :, :2] -= mean_xy[None, None, :]
    joints[:, :, :2] -= mean_xy[None, None, :]

    # 2. Jump-preserving Z floor lock:
    #    - On frames where >=1 foot is in contact, snap lowest mesh vertex gently to Z=0.
    #    - On airborne frames (both feet off ground), interpolate the floor baseline smoothly
    #      instead of pulling the airborne character down to Z=0!
    any_contact = l_c | r_c
    min_z = np.percentile(verts[:, :, 2], 0.3, axis=1).astype(np.float32)

    if np.any(any_contact):
        contact_idx = np.where(any_contact)[0]
        contact_floor = min_z[contact_idx]
        # Linearly interpolate floor baseline across airborne frames
        all_idx = np.arange(T, dtype=np.float32)
        floor_baseline = np.interp(all_idx, contact_idx.astype(np.float32), contact_floor).astype(np.float32)
        floor_baseline = gaussian_smooth_1d(floor_baseline[:, None], sigma=max(1.5, smooth_sigma), radius=4)[:, 0]
    else:
        floor_baseline = np.full((T,), float(np.median(min_z)), dtype=np.float32)

    verts[:, :, 2] -= floor_baseline[:, None]
    joints[:, :, 2] -= floor_baseline[:, None]

    # Clamp any residual tiny sub-floor penetration during stance only
    final_min_z = np.percentile(verts[:, :, 2], 0.3, axis=1)
    penetration = np.where(any_contact & (final_min_z < 0.0), -final_min_z, 0.0).astype(np.float32)
    verts[:, :, 2] += penetration[:, None]
    joints[:, :, 2] += penetration[:, None]

    slide_after = measure_foot_slide_mps(joints, fps=fps)
    stats = {
        "frames": int(T),
        "ground_tilt_deg": tilt_deg,
        "grounded_frames": int(np.sum(any_contact)),
        "airborne_frames": int(T - np.sum(any_contact)),
        "slide_before_mps": round(slide_before, 4),
        "slide_after_mps": round(slide_after, 4),
        "slide_reduction_pct": round((1.0 - (slide_after / slide_before)) * 100.0, 1) if slide_before > 1e-6 else 0.0,
    }
    return verts, joints, stats


def main():
    ap = argparse.ArgumentParser(description="Apply foot-contact lock to a MotionLock smpl_motion.npz file.")
    ap.add_argument("input_npz", help="Input .npz with verts, faces, joints, rw_rot")
    ap.add_argument("output_npz", help="Output .npz path")
    ap.add_argument("--fps", type=float, default=24.0, help="Sequence frame rate (default: 24)")
    args = ap.parse_args()

    data = dict(np.load(args.input_npz))
    rw_rot = data["rw_rot"].astype(np.float32).copy() if "rw_rot" in data else None
    verts_fixed, joints_fixed, stats = apply_foot_contact_lock(
        data["verts"], data["joints"], fps=args.fps, rw_rot=rw_rot
    )
    data["verts"] = verts_fixed
    data["joints"] = joints_fixed
    if rw_rot is not None:
        data["rw_rot"] = rw_rot
    np.savez_compressed(args.output_npz, **data)
    print(f"[MotionLock FootLock] Saved {args.output_npz} | {stats}")


if __name__ == "__main__":
    main()
