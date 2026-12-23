# SPDX-License-Identifier: MIT
"""Post-fix for a GEM-X --postprocess result: whole-hand SO(3) finger smoothing + smooth floor anchor dy(t).
No single-bone clamps. Runs after GEM-X Contact/IK; needs torch + scipy."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

FINGER_POSE_IDX = list(range(14, 38)) + list(range(42, 66))  # body_pose index = SOMA77 index - 1


def smooth_rotvec_track(aa, sigma):
    """Geodesic Gaussian smoothing of a (T,3) axis-angle track: R_t * exp(sum_k w_k log(R_t^-1 R_t+k))."""
    if sigma <= 0:
        return aa
    T = len(aa); W = int(np.ceil(3 * sigma)); rot = R.from_rotvec(aa)
    ks = np.arange(-W, W + 1); w = np.exp(-0.5 * (ks / sigma) ** 2)
    out = np.empty_like(aa)
    for t in range(T):
        idx = np.clip(t + ks, 0, T - 1)
        valid = (t + ks >= 0) & (t + ks < T)
        rel = (rot[t].inv() * rot[idx[valid]]).as_rotvec()
        ww = w[valid] / w[valid].sum()
        out[t] = (rot[t] * R.from_rotvec((rel * ww[:, None]).sum(0))).as_rotvec()
    return out


def smooth_fingers(body_pose, sigma):
    """body_pose: (T,228) -> same, whole-hand chains (all 48 finger joints) smoothed identically."""
    bp = body_pose.reshape(len(body_pose), 76, 3).copy()
    for j in FINGER_POSE_IDX:
        bp[:, j] = smooth_rotvec_track(bp[:, j], sigma)
    return bp.reshape(len(body_pose), 228)


def floor_dy(min_y, contact, sigma=3.0, clamp=0.2, band=0.25):
    """Smooth vertical offset dy(t): anchors min_y -> floor y0 on contact frames, interpolated elsewhere."""
    y0 = np.median(min_y[contact]) if contact.any() else np.percentile(min_y, 10)
    anchors = contact & (np.abs(min_y - y0) < band)
    if anchors.sum() < 2:
        return np.zeros_like(min_y)
    t = np.arange(len(min_y))
    dy = np.interp(t, t[anchors], (y0 - min_y)[anchors])
    return gaussian_filter1d(np.clip(dy, -clamp, clamp), sigma, mode='nearest')
