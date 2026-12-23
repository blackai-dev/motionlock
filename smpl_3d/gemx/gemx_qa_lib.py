# SPDX-License-Identifier: MIT
"""QA metrics for GEM-X SOMA77 / 18056-vert output (Y-up metres). Mirrors colab_whitebox_v5_free.py definitions.
Head tilt is a proxy (Head->HeadEnd vs Chest->Neck1), not identical to the ANNY tilt-bone definition."""
import numpy as np

H, NK, HD, HE, CH = 0, 4, 6, 7, 3
LL, RL, LK, RK, LA, RA, LW, RW = 67, 72, 68, 73, 69, 74, 14, 42
FINGERS = list(range(15, 39)) + list(range(43, 67))
HAND_JOINTS = [LW, RW] + FINGERS


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def hand_vertex_mask(verts0, joints0):
    """Proxy hand group: vertices whose nearest SOMA77 joint (frame 0) is a wrist/finger joint."""
    d = np.linalg.norm(verts0[:, None, :] - joints0[None, :, :], axis=-1)
    return np.isin(d.argmin(1), HAND_JOINTS)


def qa_metrics(V, J, Ji, K, hand_mask, width=1080, height=1920):
    V = V.copy(); J = J.copy()
    off = np.percentile(V[:, :, 1].min(1), 10.0)
    V[:, :, 1] -= off; J[:, :, 1] -= off
    vd2 = np.linalg.norm(np.diff(V, n=2, axis=0), axis=-1) * 1000
    jd2 = np.linalg.norm(np.diff(J, n=2, axis=0), axis=-1) * 1000
    body_v = vd2[:, ~hand_mask]; hand_v = vd2[:, hand_mask]
    left = J[:, LL] - J[:, RL]; left[:, 1] = 0
    fwd = _unit(np.cross(_unit(left), np.array([0, 1.0, 0])))
    sv = J[:, NK] - J[:, H]
    lean = np.degrees(np.arctan2((sv * fwd).sum(-1), np.maximum(sv[:, 1], 1e-4)))
    tilt = np.degrees(np.arccos(np.clip((_unit(J[:, HE] - J[:, HD]) * _unit(J[:, NK] - J[:, CH])).sum(-1), -1, 1)))
    mz = V[:, :, 1].min(1)
    off_k = []
    for j in (LK, RK):
        uv = np.einsum('tij,tj->ti', K, Ji[:, j]); uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-4)
        off_k.append((uv[:, 1] > height) | (uv[:, 1] < 0) | (uv[:, 0] < 0) | (uv[:, 0] > width))
    both = off_k[0] & off_k[1]
    root_d2 = np.linalg.norm(np.diff(J[:, 0], n=2, axis=0), axis=-1) * 1000
    return {
        'mesh_d2_max_mm': float(vd2.max()), 'mesh_d2_mean_mm': float(vd2.mean()),
        'body_v_d2_max_mm': float(body_v.max()), 'body_v_d2_mean_mm': float(body_v.mean()),
        'hand_v_d2_max_mm': float(hand_v.max()), 'hand_v_d2_mean_mm': float(hand_v.mean()),
        'r_ankle_d2_max_mm': float(jd2[:, RA].max()), 'l_ankle_d2_max_mm': float(jd2[:, LA].max()),
        'root_d2_max_mm': float(root_d2.max()), 'root_d2_mean_mm': float(root_d2.mean()),
        'spine_lean_abs_mean_deg': float(np.abs(lean).mean()),
        'head_tilt_proxy_max_deg': float(tilt.max()), 'head_tilt_proxy_gt40_frames': int((tilt > 40).sum()),
        'float_gt_3cm_frames': int((mz > 0.03).sum()), 'pen_lt_m05cm_frames': int((mz < -0.005).sum()),
        'both_knees_offscreen_frames': int(both.sum()),
    }


GATE = {  # 30 fps gate, >=2 clips (A2A msg 14). mm unless noted.
    'body_v_d2': {'mean': 11.5, 'p95': 35.0, 'p99': 55.0, 'max': 110.0},
    'r_ank_d2': {'mean': 12.0, 'p95': 35.0, 'p99': 55.0, 'max': 95.0},
    'nan': 0, 'spine_lean_abs_mean_deg': 3.5,
}


def _stats(x):
    x = np.asarray(x).ravel()
    return {'mean': float(x.mean()), 'p95': float(np.percentile(x, 95)), 'p99': float(np.percentile(x, 99)),
            'max': float(x.max())}


def gate_metrics(V, J, Ji, K, hand_mask, width=1080, height=1920):
    """Mean/p95/p99/max of body-vertex d2 (fingers excluded) and right-ankle d2 + NaN + spine lean, with pass flags."""
    q = qa_metrics(V, J, Ji, K, hand_mask, width, height)
    Vc = V.copy(); Jc = J.copy()
    off = np.percentile(Vc[:, :, 1].min(1), 10.0)
    Vc[:, :, 1] -= off; Jc[:, :, 1] -= off
    body = np.linalg.norm(np.diff(Vc, n=2, axis=0), axis=-1)[:, ~hand_mask] * 1000
    out = {'body_v_d2': _stats(body), 'r_ank_d2': _stats(np.linalg.norm(np.diff(Jc[:, RA], n=2, axis=0), axis=-1) * 1000),
           'l_ank_d2': _stats(np.linalg.norm(np.diff(Jc[:, LA], n=2, axis=0), axis=-1) * 1000),
           'nan': int((~np.isfinite(V)).sum() + (~np.isfinite(J)).sum()),
           'spine_lean_abs_mean_deg': q['spine_lean_abs_mean_deg'], 'qa': q}
    ok = {}
    for k in ('body_v_d2', 'r_ank_d2'):
        for s, lim in GATE[k].items():
            ok[f'{k}.{s}'] = out[k][s] <= lim
    ok['nan'] = out['nan'] == 0
    ok['spine_lean'] = out['spine_lean_abs_mean_deg'] <= GATE['spine_lean_abs_mean_deg']
    out['pass'] = ok
    out['gate_pass'] = all(ok.values())
    return out
