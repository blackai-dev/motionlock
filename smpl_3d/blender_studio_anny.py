#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
MotionLock v0.6 (v4) — Sculptural Studio Blender 4.2 Cycles GPU Renderer for NAVER ANNY (.npz).

License Note:
  This standalone Python script is MIT-licensed and is executed externally via the Blender CLI
  (`blender --background --python blender_studio_anny.py`). No Blender/GPL binaries or derived
  Blender source code are distributed in this repository.

Camera Modes (`CAM_MODE`):
  - `full_body_studio` (default): Clean full-body studio camera centered on the dancer so both Z=0
    floor contact shadows and overhead gestures stay inside frame. Uses `STUDIO_CAM_FOLLOW=smooth`
    by default (smooth Gaussian dolly follow along world XY) to eliminate multi-second horizontal
    drift while preserving natural quick dance sway; set `STUDIO_CAM_FOLLOW=lock` for a fixed tripod
    or `pan` for a fixed tripod that smoothly pans horizontally.
  - `three_quarter_studio`: Native thigh-up 3/4 portrait studio framing (50mm lens + smooth follow)
    ideal for close-up AI video restyle without post-crop blur or edge clipping.
  - `match_source_anim`: Drives the camera per-frame from exported world-space animated extrinsics
    `(cam_loc_anim, cam_rot_anim)` matching the source video's exact perspective and shot cuts.
"""

import math
import os
import time
from collections import deque
import numpy as np

try:
    import bpy
    from mathutils import Matrix, Vector
except ImportError:  # Allows pure-NumPy unit tests & CI without Blender installed
    bpy = None
    Matrix = None
    Vector = None

SMPL_NPZ = os.environ.get("SMPL_NPZ", "/content/motionlock_v4_anny.npz")
OUT_DIR = os.environ.get("OUT_DIR", "/content/frames_v4_anny")
RES_W = int(os.environ.get("RES_W", "720"))
RES_H = int(os.environ.get("RES_H", "1280"))
FPS = int(os.environ.get("FPS", "30"))
RENDER_SAMPLES = int(os.environ.get("RENDER_SAMPLES", "16"))
SUBSURF_LEVELS = int(os.environ.get("SUBSURF_LEVELS", "0"))
CAM_MODE = os.environ.get("CAM_MODE", "full_body_studio").strip().lower()  # full_body_studio | three_quarter_studio | match_source_anim
STUDIO_CAM_FOLLOW = os.environ.get("STUDIO_CAM_FOLLOW", "smooth").strip().lower()  # smooth | pan | lock
STUDIO_CAM_SMOOTH_SEC = float(os.environ.get("STUDIO_CAM_SMOOTH_SEC", "0.6"))
ONLY_FRAMES = os.environ.get("ONLY_FRAMES", "").strip()
USE_MOTION_BLUR = os.environ.get("USE_MOTION_BLUR", "0") in ("1", "true", "yes")
# Commercial Pro Mannequin Controls (100% opt-in; defaults keep v0.6 behavior unchanged):
# - MANNEQUIN_COLOR: clay (default) | cobalt (hero blue) | crimson (multi-char red) | emerald | amber | white
#   For multi-person .npz (N > 1), accepts "auto" or comma-separated list (e.g. "cobalt,crimson,emerald").
# - FLOOR_MODE: grid (default) | cyclorama (seamless studio sweep, zero floor grid lines)
# - FACELESS_EGG_HEAD: 0 (default) | 1 (Taubin volume-preserving smooth faceless egg head for zero ID drift)
# - BODYKUN_JOINTS: 0 (default) | 1 (Body-kun matte dark articulation spheres & waist ring for crisp limb depth/twist cues)
MANNEQUIN_COLOR = os.environ.get("MANNEQUIN_COLOR", "clay").strip().lower()
FLOOR_MODE = os.environ.get("FLOOR_MODE", "grid").strip().lower()
FACELESS_EGG_HEAD = os.environ.get("FACELESS_EGG_HEAD", "0").strip().lower() in ("1", "true", "yes")
BODYKUN_JOINTS = os.environ.get("BODYKUN_JOINTS", "0").strip().lower() in ("1", "true", "yes")
HIDE_OUT_OF_RANGE_ACTORS = os.environ.get("HIDE_OUT_OF_RANGE_ACTORS", "1").strip().lower() in ("1", "true", "yes")
MAX_OCCLUSION_BRIDGE_FRAMES = int(os.environ.get("MAX_OCCLUSION_BRIDGE_FRAMES", "10"))
BOUNDARY_PAD_FRAMES = int(os.environ.get("BOUNDARY_PAD_FRAMES", "5"))

DEFAULT_BODYKUN_JOINT_NAMES = (
    "shoulder_L",
    "shoulder_R",
    "elbow_L",
    "elbow_R",
    "wrist_L",
    "wrist_R",
    "hip_L",
    "hip_R",
    "knee_L",
    "knee_R",
    "ankle_L",
    "ankle_R",
    "waist",
)

# Relative radius multiplier against estimated local limb/joint surface distance so joints sit cleanly
# at Body-kun mannequin seams (neither buried invisibly inside nor bulging like cartoon bubbles).
BODYKUN_JOINT_STYLE = {
    "shoulder_L": ("sphere", 0.044, 0.96),
    "shoulder_R": ("sphere", 0.044, 0.96),
    "elbow_L": ("sphere", 0.033, 1.08),
    "elbow_R": ("sphere", 0.033, 1.08),
    "wrist_L": ("sphere", 0.022, 1.06),
    "wrist_R": ("sphere", 0.022, 1.06),
    "hip_L": ("sphere", 0.056, 0.90),
    "hip_R": ("sphere", 0.056, 0.90),
    "knee_L": ("sphere", 0.043, 1.07),
    "knee_R": ("sphere", 0.043, 1.07),
    "ankle_L": ("sphere", 0.029, 1.06),
    "ankle_R": ("sphere", 0.029, 1.06),
    "waist": ("ring", 0.115, 0.98),
}

MANNEQUIN_PALETTE = {
    "clay": (0.72, 0.73, 0.75, 1.0),
    "white": (0.84, 0.85, 0.87, 1.0),
    "cobalt": (0.045, 0.145, 0.56, 1.0),
    "blue": (0.045, 0.145, 0.56, 1.0),
    "crimson": (0.56, 0.055, 0.075, 1.0),
    "red": (0.56, 0.055, 0.075, 1.0),
    "emerald": (0.045, 0.40, 0.20, 1.0),
    "green": (0.045, 0.40, 0.20, 1.0),
    "amber": (0.64, 0.36, 0.05, 1.0),
    "gold": (0.64, 0.36, 0.05, 1.0),
}

DEFAULT_MULTI_ACTOR_COLORS = ("cobalt", "crimson", "emerald", "amber", "clay", "white")

_COLOR_CANONICAL = {
    "blue": "cobalt",
    "red": "crimson",
    "green": "emerald",
    "gold": "amber",
}


def _is_rgb_triple(spec: str) -> bool:
    parts = [p.strip() for p in (spec or "").split(",")]
    if len(parts) != 3:
        return False
    try:
        for p in parts:
            float(p)
        return True
    except ValueError:
        return False


def resolve_mannequin_rgb(color_name: str = "clay"):
    """Resolve MANNEQUIN_COLOR preset name (or 'r,g,b' float triple) to an RGBA tuple."""
    key = (color_name or "clay").strip().lower()
    if key in MANNEQUIN_PALETTE:
        return MANNEQUIN_PALETTE[key]
    parts = [p.strip() for p in key.split(",")]
    if len(parts) == 3:
        try:
            rgb = tuple(float(np.clip(float(p), 0.0, 1.0)) for p in parts)
            return (rgb[0], rgb[1], rgb[2], 1.0)
        except ValueError:
            pass
    return MANNEQUIN_PALETTE["clay"]


def resolve_actor_color_names(color_spec: str, n_actors: int) -> list:
    """Resolve per-actor color names for 1..N actors.

    - Single actor (n_actors <= 1): preserves legacy single-color behavior ('auto' -> 'clay').
    - Multi-actor (n_actors > 1):
      - Comma-separated preset list (e.g. 'cobalt,crimson,emerald'): uses given names and fills
        any remaining actors with unused contrasting defaults.
      - Neutral/default ('', 'auto', 'clay', 'white'): assigns contrasting DEFAULT_MULTI_ACTOR_COLORS.
      - Single tinted color or 'r,g,b' triple: uses it for actor 0 and contrasting defaults for 1..N-1.
    """
    n = max(1, int(n_actors))
    spec = (color_spec or "").strip().lower()
    if n == 1:
        return ["clay" if spec in ("", "auto") else spec]

    if "," in spec and not _is_rgb_triple(spec):
        chosen = [p.strip() for p in spec.split(",") if p.strip()]
        if not chosen:
            chosen = []
    elif spec in ("", "auto", "clay", "white"):
        chosen = []
    else:
        chosen = [spec]

    result = list(chosen[:n])
    used_canon = {_COLOR_CANONICAL.get(c, c) for c in result}
    idx = 0
    while len(result) < n:
        cand = DEFAULT_MULTI_ACTOR_COLORS[idx % len(DEFAULT_MULTI_ACTOR_COLORS)]
        idx += 1
        if idx <= len(DEFAULT_MULTI_ACTOR_COLORS) and cand in used_canon:
            continue
        result.append(cand)
        used_canon.add(cand)
    return result


def resolve_actor_colors(color_spec: str, n_actors: int) -> list:
    """Resolve per-actor RGBA tuples for 1..N actors."""
    return [resolve_mannequin_rgb(c) for c in resolve_actor_color_names(color_spec, n_actors)]


def compute_actor_visibility_mask(
    valid_mask: np.ndarray,
    *,
    max_gap_frames: int = 10,
    boundary_pad_frames: int = 5,
    ensure_non_empty: bool = True,
) -> np.ndarray:
    """Convert per-frame detection valid_mask (N, T) to a clean render visibility mask.

    - Keeps short mid-clip occlusions (<= max_gap_frames consecutive invalid frames) visible
      since GVHMR/ANNY interpolates short blinks smoothly.
    - Hides long mid-clip occlusions (> max_gap_frames) so linearly interpolated ghost/flying
      poses during full occlusions or shot cuts are never rendered.
    - Keeps tiny leading/trailing boundary misses (<= boundary_pad_frames at clip start/end)
      visible to avoid dropping an actor on Frame 0 or the final frame.
    - When ensure_non_empty=True, guarantees no frame renders an empty studio by showing the
      actor with the nearest valid frame on any otherwise all-hidden frame.
    """
    vm = np.asarray(valid_mask, dtype=bool)
    if vm.ndim == 1:
        vm = vm[None, :]
    n_actors, t_len = vm.shape
    if n_actors == 0 or t_len == 0:
        return np.zeros((n_actors, t_len), dtype=bool)

    max_gap = max(0, int(max_gap_frames))
    b_pad = max(0, int(boundary_pad_frames))
    vis = vm.copy()
    valid_indices_per_actor = []
    for ai in range(n_actors):
        nz = np.flatnonzero(vm[ai])
        valid_indices_per_actor.append(nz)
        if nz.size == 0:
            continue
        first_v = int(nz[0])
        last_v = int(nz[-1])
        # Keep short boundary misses at clip start/end visible
        if first_v > 0 and first_v <= b_pad:
            vis[ai, :first_v] = True
        if last_v < t_len - 1 and (t_len - 1 - last_v) <= b_pad:
            vis[ai, last_v + 1 :] = True
        # Bridge only short internal invalid runs (<= max_gap consecutive frames)
        if nz.size >= 2 and max_gap > 0:
            for k in range(nz.size - 1):
                a_idx = int(nz[k])
                b_idx = int(nz[k + 1])
                gap_len = b_idx - a_idx - 1
                if 0 < gap_len <= max_gap:
                    vis[ai, a_idx + 1 : b_idx] = True

    if ensure_non_empty:
        empty_frames = np.flatnonzero(~vis.any(axis=0))
        if empty_frames.size > 0:
            for f in empty_frames:
                best_ai = 0
                best_dist = t_len + 1
                for ai, nz in enumerate(valid_indices_per_actor):
                    if nz.size == 0:
                        continue
                    pos = int(np.searchsorted(nz, f))
                    dists = []
                    if pos < nz.size:
                        dists.append(abs(int(nz[pos]) - int(f)))
                    if pos > 0:
                        dists.append(abs(int(nz[pos - 1]) - int(f)))
                    d = min(dists) if dists else (t_len + 1)
                    if d < best_dist:
                        best_dist = d
                        best_ai = ai
                vis[best_ai, int(f)] = True
    return vis


def compute_group_framing_inputs(
    actors_verts: np.ndarray,
    actors_root_traj: np.ndarray,
    actors_valid_mask: np.ndarray = None,
):
    """Build combined (group_root_traj, group_verts) for studio framing across N actors.

    For N == 1, returns (actors_root_traj[0], actors_verts[0]) unchanged.
    For N > 1, computes visibility-weighted group centroid trajectory and concatenates all actor
    vertices per frame (T, N*V, 3) so compute_studio_cam_trajectory automatically fits all actors.
    """
    av = np.asarray(actors_verts, dtype=np.float32)
    ar = np.asarray(actors_root_traj, dtype=np.float32)
    if av.ndim != 4 or ar.ndim != 3:
        raise ValueError(f"Expected actors_verts (N,T,V,3) and actors_root_traj (N,T,3), got {av.shape} & {ar.shape}")
    n_actors, t_len, n_verts, _ = av.shape
    if n_actors == 1:
        return ar[0], av[0]

    if actors_valid_mask is not None:
        vis = compute_actor_visibility_mask(actors_valid_mask)
        w = vis.astype(np.float32)  # (N, T)
        w_sum = w.sum(axis=0)  # (T,)
        group_root = np.empty((t_len, 3), dtype=np.float32)
        av_framed = av.copy()
        for f in range(t_len):
            if w_sum[f] > 0.0:
                group_root[f] = (ar[:, f, :] * w[:, f : f + 1]).sum(axis=0) / w_sum[f]
                if w_sum[f] < n_actors:
                    first_vis = int(np.flatnonzero(vis[:, f])[0])
                    av_framed[~vis[:, f], f] = av[first_vis, f]
            else:
                group_root[f] = ar[:, f, :].mean(axis=0)
    else:
        group_root = ar.mean(axis=0).astype(np.float32)
        av_framed = av

    group_verts = av_framed.transpose(1, 0, 2, 3).reshape(t_len, n_actors * n_verts, 3)
    return group_root, group_verts


def normalize_follow_mode(mode: str = "smooth") -> str:
    """Normalize STUDIO_CAM_FOLLOW env value to 'smooth', 'pan', or 'lock'."""
    key = (mode or "smooth").strip().lower()
    if key in ("lock", "0", "false", "no", "static", "tripod"):
        return "lock"
    if key in ("pan", "swivel"):
        return "pan"
    return "smooth"


def _gaussian_smooth_1d(signal: np.ndarray, sigma_frames: float) -> np.ndarray:
    """Pure-NumPy edge-padded 1D Gaussian low-pass filter (no scipy required in Blender Python)."""
    arr = np.asarray(signal, dtype=np.float64).ravel()
    n = len(arr)
    if n <= 1 or sigma_frames <= 0.0:
        return arr.astype(np.float32)
    rad = max(1, int(math.ceil(3.0 * float(sigma_frames))))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / float(sigma_frames)) ** 2)
    kernel /= float(kernel.sum())
    padded = np.pad(arr, rad, mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def compute_studio_cam_trajectory(
    root_traj: np.ndarray,
    verts: np.ndarray = None,
    fps: float = 30.0,
    cam_mode: str = "full_body_studio",
    follow_mode: str = "smooth",
    smooth_sec: float = 0.6,
    res_w: int = 720,
    res_h: int = 1280,
):
    """Compute per-frame studio camera locations, aim targets, and focal length.

    Eliminates horizontal/depth drift when a dancer walks across world coordinates while the
    original handheld camera tracked them, preserving natural short-window hip/step sway.

    Returns:
        (cam_locs, cam_targets, lens_mm, info) where cam_locs and cam_targets have shape (T, 3).
    """
    rt = np.asarray(root_traj, dtype=np.float32)
    if rt.ndim != 2 or rt.shape[1] != 3 or len(rt) == 0:
        raise ValueError(f"root_traj must have shape (T, 3), got {rt.shape}")
    T = len(rt)
    mode_c = (cam_mode or "full_body_studio").strip().lower()
    mode_f = normalize_follow_mode(follow_mode)
    aspect = float(res_w) / max(1.0, float(res_h))

    cx = float(np.median(rt[:, 0]))
    cy = float(np.median(rt[:, 1]))
    sigma_frames = max(0.0, float(smooth_sec) * max(1.0, float(fps)))
    track_x = _gaussian_smooth_1d(rt[:, 0], sigma_frames) if mode_f != "lock" else np.full(T, cx, dtype=np.float32)
    track_y = _gaussian_smooth_1d(rt[:, 1], sigma_frames) if mode_f == "smooth" else np.full(T, cy, dtype=np.float32)

    if verts is not None:
        v = np.asarray(verts, dtype=np.float32)
        h_p95 = float(np.percentile(np.max(v[:, :, 2], axis=1), 95.0))
        if mode_f == "lock":
            x_hi = float(np.percentile(v[:, :, 0].max(axis=1), 98.0))
            x_lo = float(np.percentile(v[:, :, 0].min(axis=1), 2.0))
            x_span = x_hi - x_lo
            x_span_90 = float(np.percentile(v[:, :, 0].max(axis=1), 95.0) - np.percentile(v[:, :, 0].min(axis=1), 5.0))
            y_min_rel = float(np.percentile(v[:, :, 1].min(axis=1), 5.0)) - cy
        else:
            rel_x = v[:, :, 0] - track_x[:, None]
            x_span = float(np.percentile(rel_x.max(axis=1), 98.0) - np.percentile(rel_x.min(axis=1), 2.0))
            x_span_90 = float(np.percentile(rel_x.max(axis=1), 95.0) - np.percentile(rel_x.min(axis=1), 5.0))
            rel_y = v[:, :, 1] - track_y[:, None]
            y_min_rel = float(np.percentile(rel_y.min(axis=1), 5.0))
    else:
        h_p95 = 1.72
        x_span = 0.85
        x_span_90 = 0.78
        y_min_rel = -0.25

    if mode_c == "three_quarter_studio":
        lens_mm = 50.0
        z_bot = 0.35 * h_p95
        z_top = h_p95 + 0.22
        h_vis = max(1.32, z_top - z_bot)
        target_z = z_bot + 0.50 * h_vis
        cam_z = target_z + 0.06
        dist_v = h_vis * (lens_mm / 36.0)
        dist_h = (x_span_90 + 0.18) * (lens_mm / (36.0 * aspect))
        dist = max(dist_v, dist_h, 1.85)
        min_clearance = 1.55
    else:
        lens_mm = 42.0
        target_z = 0.88
        cam_z = 1.08
        dist_v = max(2.15, h_p95 + 0.32) * (lens_mm / 36.0)
        dist_h = (x_span + 0.35) * (lens_mm / (36.0 * aspect))
        dist = max(dist_v, dist_h, 2.75)
        min_clearance = 2.35

    dist_eff = max(dist, -y_min_rel + min_clearance)

    cam_locs = np.empty((T, 3), dtype=np.float32)
    cam_targets = np.empty((T, 3), dtype=np.float32)
    if mode_f == "smooth":
        cam_locs[:, 0] = track_x
        cam_locs[:, 1] = track_y - dist_eff
        cam_locs[:, 2] = cam_z
        cam_targets[:, 0] = track_x
        cam_targets[:, 1] = track_y
        cam_targets[:, 2] = target_z
    elif mode_f == "pan":
        cam_locs[:, 0] = cx
        cam_locs[:, 1] = cy - dist_eff
        cam_locs[:, 2] = cam_z
        cam_targets[:, 0] = track_x
        cam_targets[:, 1] = cy
        cam_targets[:, 2] = target_z
    else:  # lock
        cam_locs[:, 0] = cx
        cam_locs[:, 1] = cy - dist_eff
        cam_locs[:, 2] = cam_z
        cam_targets[:, 0] = cx
        cam_targets[:, 1] = cy
        cam_targets[:, 2] = target_z

    info = {
        "cam_mode": mode_c,
        "follow_mode": mode_f,
        "smooth_sec": float(smooth_sec),
        "lens_mm": float(lens_mm),
        "dist": float(dist_eff),
        "h_p95": float(h_p95),
        "x_span": float(x_span),
        "max_abs_x_err": float(np.max(np.abs(rt[:, 0] - cam_targets[:, 0]))),
    }
    return cam_locs, cam_targets, lens_mm, info


# Exact NAVER ANNY v0.6+ native topology (13,718 verts, 27,420 tris) head vertex index ranges
# derived from Apache-2.0 `anny.face_segmentation.get_face_segmentation_mask`
# (head + eye/mouth cavities + eyes + tongue). Zero spatial height guessing -> raised hands,
# hands behind the head, or crouching poses can NEVER contaminate the egg-head mask.
ANNY_NATIVE_VERT_COUNT = 13718
ANNY_NATIVE_FACE_COUNT = 27420
ANNY_NATIVE_HEAD_RANGES = (
    (0, 754), (761, 768), (775, 776), (780, 795), (797, 798), (814, 814), (817, 819), (823, 825),
    (829, 831), (835, 837), (841, 843), (847, 849), (853, 855), (859, 928), (932, 1016), (1018, 1029),
    (1031, 1031), (1033, 1039), (1041, 1044), (1046, 1050), (1052, 1354), (3675, 3734), (4831, 4882),
    (5033, 5754), (6740, 7457), (7464, 7471), (7478, 7479), (7483, 7494), (7496, 7496), (7510, 7510),
    (7512, 7514), (7518, 7520), (7524, 7526), (7530, 7532), (7536, 7538), (7542, 7544), (7548, 7614),
    (7618, 7692), (7694, 7705), (7707, 7707), (7709, 7715), (7717, 7720), (7722, 7726), (7728, 8030),
    (10327, 10385), (11433, 11484), (11635, 12335), (13320, 13717),
)


def _expand_index_ranges(ranges) -> np.ndarray:
    return np.concatenate([np.arange(a, b + 1, dtype=np.int64) for a, b in ranges])


def smooth_head_to_faceless_egg(
    verts: np.ndarray,
    faces: np.ndarray,
    head_z_frac: float = 0.875,
    blend_frac: float = 0.028,
    iters: int = 4,
    lam: float = 0.45,
    mu: float = -0.46,
    head_vertices: np.ndarray = None,
) -> np.ndarray:
    """
    Transform sculpted facial anatomy (eyes, nose, lips, ears) into a glass-smooth,
    faceless artist-mannequin egg head while preserving exact cranium proportions,
    neck continuity, and temporal smoothness across all T frames.

    Algorithm (pure NumPy, ~0.2s for 300–465 frames):
      1. Isolate true head vertices using topology-locked masks:
         - Priority A: explicit `head_vertices` array (e.g., exported from ANNY face segmentation).
         - Priority B: exact ANNY v0.6+ native topology head vertex ranges (13,718 verts / 27,420 tris),
           with graph-geodesic hop feathering at the neck seam and detached interior cavity tagging
           (eyes/mouth/tongue) — 100% immune to raised hands or hands behind the head on ANY frame.
         - Priority C (generic/non-ANNY fallback): temporal 10th-percentile height mask + largest
           connected mesh component so transient raised hands are never merged into the head.
      2. Fit a closed-form 10-parameter degree-2 spherical surface `r(dir)` via least squares
         to the outer head shell on the reference frame -> preserves exact human cranium/jaw
         silhouette while erasing all high-frequency facial cavities/protrusions (eyes, nose, lips, ears).
      3. Project the connected outer head shell continuously onto `r(dir)` (avoiding discontinuous
         edge spikes around eyelids/lips), tuck detached interior eyeballs/tongue inside (`0.72 * r_egg`),
         and transfer `delta_ref` to every frame `t` via exact upper-cranium Kabsch rigid rotation `R_t`.
    """
    out = np.asarray(verts, dtype=np.float32).copy()
    if out.ndim != 3 or out.shape[0] == 0 or len(faces) == 0:
        return out

    T_len, V_cnt, _ = out.shape
    f_arr = np.asarray(faces, dtype=np.int64)

    explicit_ids = None
    if head_vertices is not None:
        hv = np.unique(np.asarray(head_vertices, dtype=np.int64))
        hv = hv[(hv >= 0) & (hv < V_cnt)]
        if hv.size >= 24:
            explicit_ids = hv
    elif V_cnt == ANNY_NATIVE_VERT_COUNT and f_arr.shape[0] == ANNY_NATIVE_FACE_COUNT:
        explicit_ids = _expand_index_ranges(ANNY_NATIVE_HEAD_RANGES)

    detached_mask_global = np.zeros(V_cnt, dtype=bool)
    if explicit_ids is not None:
        # Graph-geodesic hop distance from the neck seam (vertices in explicit_ids bordering non-head)
        in_h = np.zeros(V_cnt, dtype=bool)
        in_h[explicit_ids] = True
        adj = [[] for _ in range(V_cnt)]
        boundary = set()
        for a, b, c in f_arr:
            for u, v in ((a, b), (b, c), (c, a)):
                hu, hv_b = in_h[u], in_h[v]
                if hu and hv_b:
                    adj[u].append(v)
                    adj[v].append(u)
                elif hu and not hv_b:
                    boundary.add(u)
                elif hv_b and not hu:
                    boundary.add(v)

        hop = np.full(V_cnt, -1, dtype=np.int32)
        q = deque()
        for b in boundary:
            hop[b] = 0
            q.append(b)
        while q:
            u = q.popleft()
            next_h = hop[u] + 1
            for nb in adj[u]:
                if hop[nb] == -1:
                    hop[nb] = next_h
                    q.append(nb)

        w_head = np.zeros(V_cnt, dtype=np.float64)
        feather_hops = 4.0
        if len(boundary) == 0:
            # Closed standalone head mesh (e.g., isolated sphere test)
            w_head[explicit_ids] = 1.0
            core_ids = explicit_ids
        else:
            for vid in explicit_ids:
                h = hop[vid]
                if h < 0:
                    # Detached interior components (eyeballs / teeth / tongue) -> tuck inside egg
                    w_head[vid] = 1.0
                    detached_mask_global[vid] = True
                else:
                    t_f = np.clip(h / feather_hops, 0.0, 1.0)
                    w_head[vid] = t_f * t_f * (3.0 - 2.0 * t_f)
            core_ids = explicit_ids[hop[explicit_ids] >= 4]
            if core_ids.size < 16:
                core_ids = explicit_ids[hop[explicit_ids] >= 0]
        V_ref = out[0].astype(np.float64)
    else:
        # Generic fallback (non-ANNY meshes): temporal height consistency + largest connected component
        z_min_t = out[:, :, 2].min(axis=1, keepdims=True)
        z_max_t = out[:, :, 2].max(axis=1, keepdims=True)
        # Prefer p98 when mesh has enough vertices so raised hands don't distort body height
        z_top_t = (
            np.percentile(out[:, :, 2], 98.0, axis=1, keepdims=True)
            if V_cnt >= 1000
            else z_max_t
        )
        h_norm_all = (out[:, :, 2] - z_min_t) / np.maximum(z_top_t - z_min_t, 1e-5)
        h_temp = np.percentile(h_norm_all, 10.0, axis=0) if T_len >= 5 else h_norm_all.min(axis=0)

        V_ref = out[0].astype(np.float64)
        z_start = head_z_frac - blend_frac
        cand_mask = h_temp > z_start
        cand_ids = np.where(cand_mask)[0]
        if cand_ids.size >= 24:
            adj = [[] for _ in range(V_cnt)]
            for a, b, c in f_arr:
                if cand_mask[a] and cand_mask[b]:
                    adj[a].append(b)
                    adj[b].append(a)
                if cand_mask[b] and cand_mask[c]:
                    adj[b].append(c)
                    adj[c].append(b)
                if cand_mask[c] and cand_mask[a]:
                    adj[c].append(a)
                    adj[a].append(c)
            visited = set()
            best_comp = np.array([], dtype=np.int64)
            for v in cand_ids:
                if v in visited:
                    continue
                stack = [v]
                visited.add(v)
                comp = []
                while stack:
                    u = stack.pop()
                    comp.append(u)
                    for nb in adj[u]:
                        if nb not in visited:
                            visited.add(nb)
                            stack.append(nb)
                if len(comp) > len(best_comp):
                    best_comp = np.asarray(comp, dtype=np.int64)
            keep_mask = np.zeros(V_cnt, dtype=bool)
            keep_mask[best_comp] = True
        else:
            keep_mask = cand_mask

        w_raw = np.clip((h_temp - z_start) / max(1e-5, blend_frac), 0.0, 1.0)
        w_head = (w_raw * w_raw * (3.0 - 2.0 * w_raw)) * keep_mask.astype(np.float64)
        core_ids = np.where(w_head >= 0.85)[0]

    head_ids = np.where(w_head > 0.0)[0]
    if head_ids.size < 24 or core_ids.size < 16:
        return out

    # 1. Fit closed-form degree-2 smooth spherical radius function r_hat(u) on outer head shell
    P_core = V_ref[core_ids]
    # Center near geometric center of head bounding box (robust against dense face triangulation bias!)
    c_ref = 0.5 * (np.percentile(P_core, 2.0, axis=0) + np.percentile(P_core, 98.0, axis=0))
    # Shift slightly up into cranium center so ray directions never fold at chin
    c_ref[2] += 0.06 * (float(P_core[:, 2].max()) - float(P_core[:, 2].min()))

    rel_core = P_core - c_ref
    r_core = np.linalg.norm(rel_core, axis=1)
    u_core = rel_core / np.maximum(r_core[:, None], 1e-6)

    # Exclude deep interior cavities (eyeball sockets / inner mouth) when fitting outer egg shell
    outer_mask = r_core >= np.percentile(r_core, 18.0)
    u_fit = u_core[outer_mask]
    r_fit = r_core[outer_mask]

    def _basis_deg2(u: np.ndarray) -> np.ndarray:
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        return np.stack([np.ones_like(x), x, y, z, x * x, y * y, z * z, x * y, x * z, y * z], axis=1)

    A_fit = _basis_deg2(u_fit)
    # Mild Tikhonov regularization for numerical stability on sparse test meshes
    reg = 1e-4 * np.eye(10, dtype=np.float64)
    reg[0, 0] = 0.0
    coef = np.linalg.solve(A_fit.T @ A_fit + reg, A_fit.T @ r_fit)

    # Compute per-vertex normals on reference frame to identify inward-facing interior cavities
    fv0, fv1, fv2 = V_ref[f_arr[:, 0]], V_ref[f_arr[:, 1]], V_ref[f_arr[:, 2]]
    fnrm = np.cross(fv1 - fv0, fv2 - fv0)
    vnrm = np.zeros_like(V_ref)
    for col in range(3):
        np.add.at(vnrm, f_arr[:, col], fnrm)
    vnrm /= np.maximum(np.linalg.norm(vnrm, axis=1, keepdims=True), 1e-8)

    # Project connected outer head shell continuously onto smooth degree-2 egg shell
    # (continuous inward ramp avoids discontinuous 60x edge spikes at eyelid/lip borders),
    # while tucking detached interior eyeballs/tongue cleanly inside at 0.72 * r_egg.
    P_head_ref = V_ref[head_ids]
    rel_h = P_head_ref - c_ref
    r_h = np.linalg.norm(rel_h, axis=1)
    u_h = rel_h / np.maximum(r_h[:, None], 1e-6)
    r_egg = np.clip(_basis_deg2(u_h) @ coef, 0.04, 0.28)
    n_dot_u = np.sum(vnrm[head_ids] * u_h, axis=1)
    is_detached = detached_mask_global[head_ids]
    t_inward = np.clip((-0.15 - n_dot_u) / 0.35, 0.0, 1.0)
    r_target = np.where(is_detached, 0.72 * r_egg, r_egg * (1.0 - 0.03 * t_inward))
    is_interior = is_detached | (n_dot_u < -0.15)
    P_egg_ref = c_ref + u_h * r_target[:, None]

    w_h = w_head[head_ids][:, None]
    V_ref_smooth = V_ref.copy()
    V_ref_smooth[head_ids] = (1.0 - w_h) * P_head_ref + w_h * P_egg_ref

    # Light Taubin feathering strictly on outer shell transition boundary (never pulling tucked interior back out)
    if iters > 0:
        w_outer = w_head.copy()
        w_outer[head_ids[is_interior]] = 0.0
        e01, e12, e20 = f_arr[:, [0, 1]], f_arr[:, [1, 2]], f_arr[:, [2, 0]]
        edges = np.concatenate([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]], axis=0)
        is_active = w_outer > 0.0
        edges = edges[is_active[edges[:, 0]] & is_active[edges[:, 1]]]
        if edges.shape[0] > 0:
            sub_v = np.unique(edges)
            v2l = np.full(V_cnt, -1, dtype=np.int64)
            v2l[sub_v] = np.arange(sub_v.size, dtype=np.int64)
            s_l, d_l = v2l[edges[:, 0]], v2l[edges[:, 1]]
            _, ui = np.unique(s_l * np.int64(sub_v.size) + d_l, return_index=True)
            s_l, d_l = s_l[ui], d_l[ui]
            deg = np.maximum(np.bincount(s_l, minlength=sub_v.size).astype(np.float64), 1.0)
            w_s = w_outer[sub_v][:, None]
            V_s = V_ref_smooth[sub_v].copy()
            avg = np.empty_like(V_s)
            for _ in range(iters):
                for step_k in (lam, mu):
                    avg.fill(0.0)
                    np.add.at(avg, s_l, V_s[d_l])
                    avg /= deg[:, None]
                    V_s = V_s + (step_k * w_s) * (avg - V_s)
            V_ref_smooth[sub_v] = V_s

    # 2. Transfer canonical egg-head displacement to every frame t via rigid upper-cranium Kabsch R_t
    delta_ref = (V_ref_smooth[head_ids] - V_ref[head_ids]).astype(np.float64)
    cranium_ids = core_ids[V_ref[core_ids, 2] >= c_ref[2]]
    if cranium_ids.size < 12:
        cranium_ids = core_ids
    A_k = V_ref[cranium_ids] - V_ref[cranium_ids].mean(axis=0, keepdims=True)
    for t in range(T_len):
        B_pts = out[t, cranium_ids].astype(np.float64)
        B_k = B_pts - B_pts.mean(axis=0, keepdims=True)
        H_mat = A_k.T @ B_k
        U_s, _, Vt_s = np.linalg.svd(H_mat)
        R_t = Vt_s.T @ U_s.T
        if np.linalg.det(R_t) < 0:
            Vt_s[-1, :] *= -1.0
            R_t = Vt_s.T @ U_s.T
        out[t, head_ids] = (out[t, head_ids].astype(np.float64) + delta_ref @ R_t.T).astype(np.float32)

    return out


def compute_bodykun_joint_radii(
    verts: np.ndarray,
    bodykun_joints: np.ndarray,
    joint_names=None,
) -> dict:
    """Estimate per-joint Body-kun articulation sphere/ring radii from the mesh surface.

    Measures median local radial distance around each joint across sampled frames so the
    joint spheres sit cleanly flush with the mannequin's silhouette (zero arbitrary
    scale mismatch across tall/slim/athletic phenotypes).
    """
    v_arr = np.asarray(verts, dtype=np.float32)
    j_arr = np.asarray(bodykun_joints, dtype=np.float32)
    if v_arr.ndim != 3 or j_arr.ndim != 3 or v_arr.shape[0] != j_arr.shape[0]:
        raise ValueError(f"Expected verts (T,V,3) and bodykun_joints (T,J,3), got {v_arr.shape} vs {j_arr.shape}")
    T, J, _ = j_arr.shape
    names = list(joint_names) if joint_names is not None else list(DEFAULT_BODYKUN_JOINT_NAMES[:J])
    sample_idx = np.linspace(0, max(T - 1, 0), min(T, 9), dtype=np.int32)

    specs = {}
    name_to_idx = {str(n): i for i, n in enumerate(names[:J])}
    has_torso_frame = all(k in name_to_idx for k in ("shoulder_L", "shoulder_R", "hip_L", "hip_R"))
    for ji, name in enumerate(names[:J]):
        kind, base_r, mult = BODYKUN_JOINT_STYLE.get(str(name), ("sphere", 0.032, 1.02))
        local_r_samples = []
        lat_r_samples = []
        ap_r_samples = []
        ant_off_samples = []
        for f in sample_idx:
            c = j_arr[f, ji]
            d = np.linalg.norm(v_arr[f] - c[None, :], axis=-1)
            if kind == "ring":
                # Waist ring: fit exact elliptical cross-section + anterior center offset in torso local frame
                # (ANNY spine03 sits near the posterior back, so a circular ring centered on spine03 floats off!)
                if has_torso_frame:
                    sh_l = j_arr[f, name_to_idx["shoulder_L"]]
                    sh_r = j_arr[f, name_to_idx["shoulder_R"]]
                    hp_l = j_arr[f, name_to_idx["hip_L"]]
                    hp_r = j_arr[f, name_to_idx["hip_R"]]
                    up = 0.5 * (sh_l + sh_r) - 0.5 * (hp_l + hp_r)
                    n_up = float(np.linalg.norm(up))
                    lat = sh_l - sh_r
                    if n_up > 1e-4 and float(np.linalg.norm(lat)) > 1e-4:
                        up = up / n_up
                        lat = lat - float(np.dot(lat, up)) * up
                        lat = lat / max(float(np.linalg.norm(lat)), 1e-6)
                        ant = np.cross(lat, up)
                        ant = ant / max(float(np.linalg.norm(ant)), 1e-6)
                        rel = v_arr[f] - c[None, :]
                        u_up = rel @ up
                        u_lat = rel @ lat
                        u_ant = rel @ ant
                        band_mask = (np.abs(u_up) < 0.028) & (np.abs(u_lat) < 0.175) & (np.abs(u_ant) < 0.175)
                        if int(band_mask.sum()) >= 20:
                            bl = u_lat[band_mask]
                            ba = u_ant[band_mask]
                            rx = 0.5 * float(np.percentile(bl, 97) - np.percentile(bl, 3))
                            ry = 0.5 * float(np.percentile(ba, 97) - np.percentile(ba, 3))
                            cy = 0.5 * float(np.percentile(ba, 97) + np.percentile(ba, 3))
                            lat_r_samples.append(rx)
                            ap_r_samples.append(ry)
                            ant_off_samples.append(cy)
                            local_r_samples.append(0.5 * (rx + ry))
                            continue
                dz = np.abs(v_arr[f, :, 2] - c[2])
                band = v_arr[f, dz < 0.025]
                if band.shape[0] >= 16:
                    r_xy = np.linalg.norm(band[:, :2] - c[None, :2], axis=-1)
                    core = r_xy[r_xy < 0.18]
                    if core.size >= 12:
                        local_r_samples.append(float(np.percentile(core, 75)))
            else:
                # Local limb radius near joint = 35th percentile of nearest 36 surface vertices
                k_near = min(36, d.size)
                nearest = np.partition(d, k_near - 1)[:k_near]
                local_r_samples.append(float(np.percentile(nearest, 35)))

        if local_r_samples:
            r_est = float(np.median(local_r_samples)) * mult
            # Clamp within +/-35% of anatomical base radius to prevent outliers
            r_final = float(np.clip(r_est, base_r * 0.65, base_r * 1.35))
        else:
            r_final = float(base_r)
        spec_entry = {
            "index": int(ji),
            "kind": kind,
            "radius": r_final,
        }
        if kind == "ring":
            rx_f = float(np.clip(np.median(lat_r_samples) * mult, 0.085, 0.165)) if lat_r_samples else r_final
            ry_f = float(np.clip(np.median(ap_r_samples) * mult, 0.065, 0.135)) if ap_r_samples else r_final * 0.72
            ant_f = float(np.clip(np.median(ant_off_samples), -0.02, 0.075)) if ant_off_samples else 0.032
            spec_entry["radius_lat"] = rx_f
            spec_entry["radius_ap"] = ry_f
            spec_entry["ant_offset"] = ant_f
        specs[str(name)] = spec_entry
    return specs


def make_bodykun_joint_mat(color_name: str = None, mat_name: str = "BodykunJointMatV4"):
    """Dark contrasting matte articulation material for Body-kun joints & waist seam."""
    key = (MANNEQUIN_COLOR if color_name is None else color_name).strip().lower()
    if key in ("cobalt", "blue"):
        rgba = (0.045, 0.085, 0.20, 1.0)
    elif key in ("crimson", "red"):
        rgba = (0.20, 0.045, 0.055, 1.0)
    elif key in ("emerald", "green"):
        rgba = (0.04, 0.18, 0.11, 1.0)
    elif key in ("amber", "gold"):
        rgba = (0.24, 0.15, 0.04, 1.0)
    else:
        rgba = (0.14, 0.15, 0.17, 1.0)
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = 0.58
    bsdf.inputs["Metallic"].default_value = 0.08
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35
    return mat


def build_bodykun_joint_objects(
    verts: np.ndarray,
    bodykun_joints: np.ndarray,
    joint_names=None,
    color_name: str = None,
    name_prefix: str = "",
):
    """Create Blender sphere/ring meshes for Body-kun articulation seams."""
    specs = compute_bodykun_joint_radii(verts, bodykun_joints, joint_names=joint_names)
    mat_name = f"BodykunJointMatV4_{name_prefix}" if name_prefix else "BodykunJointMatV4"
    mat = make_bodykun_joint_mat(color_name=color_name, mat_name=mat_name)
    objs = {}
    for name, cfg in specs.items():
        ji = cfg["index"]
        r = cfg["radius"]
        loc0 = tuple(float(x) for x in bodykun_joints[0, ji])
        obj_name = f"BodykunJoint_{name_prefix}_{name}" if name_prefix else f"BodykunJoint_{name}"
        if cfg["kind"] == "ring":
            # Build unit-radius torus in local (X=lat, Y=ant, Z=up) and scale X/Y to exact waist ellipse
            bpy.ops.mesh.primitive_torus_add(
                major_segments=36,
                minor_segments=12,
                major_radius=1.0,
                minor_radius=0.045,
                location=loc0,
            )
            jobj = bpy.context.active_object
            jobj.name = obj_name
            rx = float(cfg.get("radius_lat", r))
            ry = float(cfg.get("radius_ap", r * 0.72))
            # Keep vertical ring thickness ~0.55cm so it reads as a crisp Body-kun seam groove, never a hula hoop
            jobj.scale = (rx, ry, 0.11)
        else:
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=20,
                ring_count=12,
                radius=r,
                location=loc0,
            )
            jobj = bpy.context.active_object
            jobj.name = obj_name
        jobj.data.polygons.foreach_set("use_smooth", [True] * len(jobj.data.polygons))
        jobj.data.materials.append(mat)
        objs[name] = (jobj, ji, cfg["kind"], cfg)
    return objs, specs


def update_bodykun_joint_objects(joint_objs: dict, bodykun_joints_frame: np.ndarray):
    """Update Body-kun joint object locations (and elliptical waist orientation + anterior offset) for frame f."""
    j_f = np.asarray(bodykun_joints_frame, dtype=np.float32)
    idx_by_name = {name: item[1] for name, item in joint_objs.items()}
    for name, item in joint_objs.items():
        jobj, ji, kind = item[0], item[1], item[2]
        cfg = item[3] if len(item) > 3 else {}
        pos = j_f[ji].astype(np.float64)
        if (
            kind == "ring"
            and "shoulder_L" in idx_by_name
            and "shoulder_R" in idx_by_name
            and "hip_L" in idx_by_name
            and "hip_R" in idx_by_name
        ):
            sh_l = j_f[idx_by_name["shoulder_L"]].astype(np.float64)
            sh_r = j_f[idx_by_name["shoulder_R"]].astype(np.float64)
            hp_l = j_f[idx_by_name["hip_L"]].astype(np.float64)
            hp_r = j_f[idx_by_name["hip_R"]].astype(np.float64)
            up = 0.5 * (sh_l + sh_r) - 0.5 * (hp_l + hp_r)
            lat = sh_l - sh_r
            n_up = float(np.linalg.norm(up))
            n_lat = float(np.linalg.norm(lat))
            if n_up > 1e-4 and n_lat > 1e-4:
                up = up / n_up
                lat = lat - float(np.dot(lat, up)) * up
                lat = lat / max(float(np.linalg.norm(lat)), 1e-6)
                ant = np.cross(lat, up)
                ant = ant / max(float(np.linalg.norm(ant)), 1e-6)
                ant_off = float(cfg.get("ant_offset", 0.032))
                pos = pos + ant_off * ant
                # Local axes: X=lat, Y=ant, Z=up (right-handed since cross(lat, up) = +ant -> det = -1, so use Y=-ant? Check!)
                # Wait: cross(X, Y) = Z => cross(lat, ant) = -up, whereas cross(lat, -ant) = +up.
                # Torus is symmetric in +/-Y, so using Y = -ant gives exact det=+1 right-handed rotation matrix!
                rot_mat = Matrix(
                    (
                        (float(lat[0]), float(-ant[0]), float(up[0])),
                        (float(lat[1]), float(-ant[1]), float(up[1])),
                        (float(lat[2]), float(-ant[2]), float(up[2])),
                    )
                )
                jobj.rotation_euler = rot_mat.to_euler()
        jobj.location = Vector(pos.tolist())


def configure_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    req_backend = os.environ.get("CYCLES_BACKEND", "AUTO").strip().upper()
    candidates = ["CUDA", "OPTIX", "METAL"] if req_backend == "AUTO" else [req_backend, "CUDA", "METAL"]
    active = "CPU"
    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except Exception:
            continue
        found = False
        for d in prefs.devices:
            if d.type == backend:
                d.use = True
                found = True
            else:
                d.use = False
        if found:
            active = backend
            break

    if active == "CPU":
        scene.cycles.device = "CPU"
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    else:
        scene.cycles.device = "GPU"
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = True
        if hasattr(scene.cycles, "denoising_prefilter"):
            try:
                scene.cycles.denoising_prefilter = "FAST"
            except Exception:
                pass
    return active


def make_sculptural_clay_mat(color_name: str = None, mat_name: str = "StudioSculpturalClayV4"):
    """Sculptural studio clay/mannequin material (supports clay | white | cobalt | crimson | emerald | amber) with crisp AO creases."""
    key = (MANNEQUIN_COLOR if color_name is None else color_name).strip().lower()
    base_rgba = resolve_mannequin_rgb(key)
    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    is_tinted = key in ("cobalt", "blue", "crimson", "red", "emerald", "green", "amber", "gold") or _is_rgb_triple(key)
    bsdf.inputs["Roughness"].default_value = 0.42 if is_tinted else 0.48
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45 if is_tinted else 0.40
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.16 if is_tinted else 0.12
        bsdf.inputs["Coat Roughness"].default_value = 0.30 if is_tinted else 0.34

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.20
    ao.inputs["Color"].default_value = base_rgba

    ao_pow = nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 1.60
    links.new(ao.outputs["AO"], ao_pow.inputs[0])

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.50
    mix.inputs["A"].default_value = base_rgba
    links.new(ao_pow.outputs["Value"], mix.inputs["B"])
    links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def make_studio_floor_mat():
    """Mid-grey matte studio floor with crisp perspective grid lines for clear foot contact shadows."""
    mat = bpy.data.materials.new("StudioGridFloorV4")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.74
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.10

    tex_coord = nodes.new("ShaderNodeTexCoord")
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0
    brick.inputs["Scale"].default_value = 2.0
    brick.inputs["Mortar Size"].default_value = 0.015
    brick.inputs["Mortar Smooth"].default_value = 0.08
    brick.inputs["Brick Width"].default_value = 1.0
    brick.inputs["Row Height"].default_value = 1.0
    brick.inputs["Color1"].default_value = (0.32, 0.33, 0.35, 1.0)
    brick.inputs["Color2"].default_value = (0.32, 0.33, 0.35, 1.0)
    brick.inputs["Mortar"].default_value = (0.16, 0.17, 0.19, 1.0)
    links.new(tex_coord.outputs["Object"], brick.inputs["Vector"])
    links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_studio_wall_mat():
    """Darker neutral matte studio wall separating the bright sculptural figure cleanly."""
    mat = bpy.data.materials.new("StudioWallMatV4")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.18, 0.19, 0.21, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.92
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.04
    return mat


def make_cyclorama_mat():
    """Seamless matte neutral studio cyclorama (zero floor grid lines, soft grounded contact shadows)."""
    mat = bpy.data.materials.new("StudioCycloramaV4")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.46, 0.47, 0.49, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.04
    return mat


def build_studio_room(cx: float, cy: float, floor_mode: str = None, x_extent: float = 0.0, y_back_max: float = None):
    mode = (FLOOR_MODE if floor_mode is None else floor_mode).strip().lower()
    if mode == "cyclorama":
        cyc_mat = make_cyclorama_mat()
        # Seamless curved studio L-sweep (floor -> 1.8m bevel curve -> vertical wall)
        verts_c = []
        faces_c = []
        w_half = max(14.0, float(x_extent) + 10.0)
        n_arc = 14
        r_arc = 1.8
        y_wall = max(cy + 3.6, (float(y_back_max) + 2.6) if y_back_max is not None else (cy + 3.6))
        # Profile points (y, z) from front floor -> curved cove -> top wall
        prof = [(cy - 10.0, 0.0), (y_wall - r_arc, 0.0)]
        for k in range(1, n_arc):
            ang = (math.pi * 0.5) * (k / n_arc)
            prof.append((y_wall - r_arc + r_arc * math.sin(ang), r_arc - r_arc * math.cos(ang)))
        prof.extend([(y_wall, r_arc), (y_wall, 10.0)])
        for py, pz in prof:
            verts_c.append((cx - w_half, py, pz))
            verts_c.append((cx + w_half, py, pz))
        for k in range(len(prof) - 1):
            i0 = 2 * k
            faces_c.append((i0, i0 + 1, i0 + 3, i0 + 2))
        cmesh = bpy.data.meshes.new("StudioCycloramaMesh")
        cmesh.from_pydata(verts_c, [], faces_c)
        cmesh.update()
        cmesh.polygons.foreach_set("use_smooth", [True] * len(cmesh.polygons))
        cobj = bpy.data.objects.new("StudioCyclorama", cmesh)
        bpy.context.collection.objects.link(cobj)
        cobj.data.materials.append(cyc_mat)
        return

    bpy.ops.mesh.primitive_plane_add(size=28.0, location=(cx, cy, 0.0))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"
    floor.data.materials.append(make_studio_floor_mat())

    wall_mat = make_studio_wall_mat()
    bpy.ops.mesh.primitive_plane_add(
        size=28.0,
        location=(cx, cy + 3.2, 5.5),
        rotation=(math.radians(90.0), 0.0, 0.0),
    )
    back_wall = bpy.context.active_object
    back_wall.name = "StudioBackWall"
    back_wall.data.materials.append(wall_mat)


def build_sculptural_lights(cx: float, cy: float):
    """Calibrated 3-point sculptural studio rig."""
    world = bpy.data.worlds.new("StudioWorldV4")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.13, 0.14, 0.16, 1.0)
    bg.inputs["Strength"].default_value = 0.24

    def _add_aimed_area(name, loc, target, energy, size, color=(1.0, 1.0, 1.0), spread_deg=80.0):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        if hasattr(ld, "spread"):
            ld.spread = math.radians(spread_deg)
        lo = bpy.data.objects.new(name=name, object_data=ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lo

    aim = (cx, cy, 0.92)
    _add_aimed_area(
        "KeyLight",
        loc=(cx - 2.3, cy - 2.4, 3.1),
        target=aim,
        energy=350.0,
        size=1.40,
        color=(1.0, 0.985, 0.96),
        spread_deg=70.0,
    )
    _add_aimed_area(
        "FillLight",
        loc=(cx + 2.8, cy - 1.4, 1.6),
        target=aim,
        energy=68.0,
        size=2.6,
        color=(0.88, 0.93, 1.0),
        spread_deg=110.0,
    )
    _add_aimed_area(
        "RimLight",
        loc=(cx + 1.5, cy + 2.2, 2.7),
        target=(cx, cy, 1.02),
        energy=220.0,
        size=1.3,
        color=(0.98, 0.99, 1.0),
        spread_deg=65.0,
    )


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    data = np.load(SMPL_NPZ, allow_pickle=True)
    faces = data["faces"].astype(np.int32)
    if "actors_verts" in data:
        actors_verts = data["actors_verts"].astype(np.float32)
        if actors_verts.ndim == 3:
            actors_verts = actors_verts[None, ...]
    else:
        actors_verts = data["verts"].astype(np.float32)[None, ...]
    N_ACTORS, T, V, _ = actors_verts.shape

    if "actors_root_traj" in data:
        actors_root_traj = data["actors_root_traj"].astype(np.float32)
        if actors_root_traj.ndim == 2:
            actors_root_traj = actors_root_traj[None, ...]
    elif "root_traj" in data and N_ACTORS == 1:
        actors_root_traj = data["root_traj"].astype(np.float32)[None, ...]
    else:
        actors_root_traj = actors_verts.mean(axis=2)

    if "actors_valid_mask" in data:
        actors_valid_mask = data["actors_valid_mask"].astype(bool)
        if actors_valid_mask.ndim == 1:
            actors_valid_mask = actors_valid_mask[None, ...]
    else:
        actors_valid_mask = np.ones((N_ACTORS, T), dtype=bool)

    actors_vis_mask = (
        compute_actor_visibility_mask(
            actors_valid_mask,
            max_gap_frames=MAX_OCCLUSION_BRIDGE_FRAMES,
            boundary_pad_frames=BOUNDARY_PAD_FRAMES,
        )
        if (N_ACTORS > 1 and HIDE_OUT_OF_RANGE_ACTORS)
        else np.ones((N_ACTORS, T), dtype=bool)
    )

    cam_loc_anim = data["cam_loc_anim"].astype(np.float32) if "cam_loc_anim" in data else None
    cam_rot_anim = data["cam_rot_anim"].astype(np.float32) if "cam_rot_anim" in data else None
    cam_intr = data["cam_intrinsics"].astype(np.float32) if "cam_intrinsics" in data else None
    head_vertices = data["head_vertices"].astype(np.int32) if "head_vertices" in data else None

    if "actors_bodykun_joints" in data:
        actors_bodykun_joints = data["actors_bodykun_joints"].astype(np.float32)
        if actors_bodykun_joints.ndim == 3:
            actors_bodykun_joints = actors_bodykun_joints[None, ...]
    elif "bodykun_joints" in data and N_ACTORS == 1:
        actors_bodykun_joints = data["bodykun_joints"].astype(np.float32)[None, ...]
    else:
        actors_bodykun_joints = None

    bodykun_joint_names = (
        [str(x) for x in data["bodykun_joint_names"].tolist()] if "bodykun_joint_names" in data else None
    )

    actor_color_names = resolve_actor_color_names(MANNEQUIN_COLOR, N_ACTORS)

    if FACELESS_EGG_HEAD:
        t_egg = time.time()
        for ai in range(N_ACTORS):
            actors_verts[ai] = smooth_head_to_faceless_egg(actors_verts[ai], faces, head_vertices=head_vertices)
        print(
            f"[BlenderV4] Applied FACELESS_EGG_HEAD topology-locked smoothing to {N_ACTORS} actor(s) "
            f"in {time.time() - t_egg:.2f}s",
            flush=True,
        )
    print(
        f"[BlenderV4] Loaded {SMPL_NPZ}: actors={N_ACTORS} T={T} verts={V} faces={len(faces)} {RES_W}x{RES_H}@{FPS}fps "
        f"mode={CAM_MODE} colors={','.join(actor_color_names)} floor={FLOOR_MODE} egg_head={int(FACELESS_EGG_HEAD)} "
        f"bodykun={int(BODYKUN_JOINTS and actors_bodykun_joints is not None)}",
        flush=True,
    )

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    backend = configure_gpu(scene)

    scene.render.resolution_x = RES_W
    scene.render.resolution_y = RES_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.fps = FPS
    scene.cycles.samples = RENDER_SAMPLES
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transparent_max_bounces = 2
    scene.render.use_motion_blur = USE_MOTION_BLUR

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
        scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = -0.32

    group_root_traj, group_verts = compute_group_framing_inputs(
        actors_verts=actors_verts,
        actors_root_traj=actors_root_traj,
        actors_valid_mask=actors_valid_mask if N_ACTORS > 1 else None,
    )
    cx = float(np.median(group_root_traj[:, 0]))
    cy = float(np.median(group_root_traj[:, 1]))
    x_travel = float(np.max(actors_root_traj[:, :, 0]) - np.min(actors_root_traj[:, :, 0]))
    y_back_max = float(np.max(actors_root_traj[:, :, 1]))

    build_studio_room(cx=cx, cy=cy, x_extent=x_travel, y_back_max=y_back_max)
    build_sculptural_lights(cx=cx, cy=cy)

    actor_meshes = []
    actor_objs = []
    actor_bodykun_objs = []
    for ai in range(N_ACTORS):
        mesh_name = "ANNYWhiteModelMesh" if N_ACTORS == 1 else f"ANNYWhiteModelMesh_{ai}"
        obj_name = "ANNYWhiteModel" if N_ACTORS == 1 else f"ANNYWhiteModel_{ai}"
        mat_name = "StudioSculpturalClayV4" if N_ACTORS == 1 else f"StudioSculpturalClayV4_{ai}"
        mesh_i = bpy.data.meshes.new(mesh_name)
        mesh_i.from_pydata(actors_verts[ai, 0].tolist(), [], faces.tolist())
        mesh_i.update()
        mesh_i.polygons.foreach_set("use_smooth", [True] * len(mesh_i.polygons))
        obj_i = bpy.data.objects.new(obj_name, mesh_i)
        bpy.context.collection.objects.link(obj_i)
        obj_i.data.materials.append(make_sculptural_clay_mat(color_name=actor_color_names[ai], mat_name=mat_name))

        if SUBSURF_LEVELS > 0:
            sub = obj_i.modifiers.new(name="Subsurf", type="SUBSURF")
            sub.levels = SUBSURF_LEVELS
            sub.render_levels = SUBSURF_LEVELS

        actor_meshes.append(mesh_i)
        actor_objs.append(obj_i)

        bk_objs_i = None
        if BODYKUN_JOINTS:
            if (
                actors_bodykun_joints is not None
                and ai < actors_bodykun_joints.shape[0]
                and actors_bodykun_joints.shape[1] == T
            ):
                bk_objs_i, bk_specs = build_bodykun_joint_objects(
                    verts=actors_verts[ai],
                    bodykun_joints=actors_bodykun_joints[ai],
                    joint_names=bodykun_joint_names,
                    color_name=actor_color_names[ai],
                    name_prefix="" if N_ACTORS == 1 else f"a{ai}",
                )
                bk_summary = ", ".join(f"{k}={v['radius'] * 100:.1f}cm" for k, v in bk_specs.items())
                print(
                    f"[BlenderV4] Enabled BODYKUN_JOINTS actor={ai} ({len(bk_objs_i)} joints: {bk_summary})",
                    flush=True,
                )
            elif ai == 0:
                print("[BlenderV4] WARNING: BODYKUN_JOINTS=1 requested but NPZ lacks 'bodykun_joints'; skipping", flush=True)
        actor_bodykun_objs.append(bk_objs_i)

    cam_data = bpy.data.cameras.new("StudioCam")
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 36.0

    use_anim_cam = CAM_MODE == "match_source_anim" and cam_loc_anim is not None and cam_rot_anim is not None
    studio_cam_locs = None
    studio_cam_targets = None
    if use_anim_cam:
        if cam_intr is not None:
            _, fy_px, _, src_h = [float(x) for x in cam_intr[:4]]
            cam_data.lens = fy_px * (36.0 / src_h)
        else:
            cam_data.lens = 41.3
        print(f"[BlenderV4] MATCH_SOURCE_ANIM camera: lens={cam_data.lens:.1f}mm, backend={backend}, samples={RENDER_SAMPLES}", flush=True)
    else:
        studio_cam_locs, studio_cam_targets, lens_mm, cam_info = compute_studio_cam_trajectory(
            root_traj=group_root_traj,
            verts=group_verts,
            fps=float(FPS),
            cam_mode=CAM_MODE,
            follow_mode=STUDIO_CAM_FOLLOW,
            smooth_sec=STUDIO_CAM_SMOOTH_SEC,
            res_w=RES_W,
            res_h=RES_H,
        )
        cam_data.lens = lens_mm
        loc0 = Vector(studio_cam_locs[0].tolist())
        tgt0 = Vector(studio_cam_targets[0].tolist())
        cam_obj.location = loc0
        cam_obj.rotation_euler = (tgt0 - loc0).to_track_quat("-Z", "Y").to_euler()
        print(
            f"[BlenderV4] {cam_info['cam_mode'].upper()} camera (follow={cam_info['follow_mode']}, "
            f"smooth={cam_info['smooth_sec']:.2f}s): loc0=({loc0.x:.2f}, {loc0.y:.2f}, {loc0.z:.2f}), "
            f"target0=({tgt0.x:.2f}, {tgt0.y:.2f}, {tgt0.z:.2f}), lens={lens_mm:.1f}mm, "
            f"h_p95={cam_info['h_p95']:.2f}m, x_span={cam_info['x_span']:.2f}m, "
            f"max_x_err={cam_info['max_abs_x_err']:.3f}m, backend={backend}, samples={RENDER_SAMPLES}",
            flush=True,
        )

    if ONLY_FRAMES:
        frame_indices = [int(x.strip()) for x in ONLY_FRAMES.split(",") if x.strip()]
    else:
        frame_indices = list(range(T))

    t_render = time.time()
    for idx_i, f in enumerate(frame_indices):
        if f < 0 or f >= T:
            continue
        for ai in range(N_ACTORS):
            hide = not bool(actors_vis_mask[ai, f])
            actor_objs[ai].hide_render = hide
            actor_objs[ai].hide_viewport = hide
            if not hide:
                actor_meshes[ai].vertices.foreach_set("co", actors_verts[ai, f].ravel().tolist())
                actor_meshes[ai].update()
            if actor_bodykun_objs[ai] is not None:
                for item in actor_bodykun_objs[ai].values():
                    item[0].hide_render = hide
                    item[0].hide_viewport = hide
                if not hide:
                    update_bodykun_joint_objects(actor_bodykun_objs[ai], actors_bodykun_joints[ai, f])
        if use_anim_cam:
            cam_obj.location = Vector(cam_loc_anim[f].tolist())
            rot_m = Matrix(cam_rot_anim[f].tolist())
            cam_obj.rotation_euler = rot_m.to_euler()
        elif studio_cam_locs is not None:
            loc_f = Vector(studio_cam_locs[f].tolist())
            tgt_f = Vector(studio_cam_targets[f].tolist())
            cam_obj.location = loc_f
            cam_obj.rotation_euler = (tgt_f - loc_f).to_track_quat("-Z", "Y").to_euler()
        scene.frame_set(f)
        scene.render.filepath = os.path.join(OUT_DIR, f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        if (idx_i + 1) % 30 == 0 or (idx_i + 1) == len(frame_indices):
            el = time.time() - t_render
            fps_eff = (idx_i + 1) / max(1e-3, el)
            eta = (len(frame_indices) - (idx_i + 1)) / max(1e-3, fps_eff)
            print(
                f"[BlenderV4] Rendered {idx_i + 1}/{len(frame_indices)} frames "
                f"({fps_eff:.2f} fps, elapsed {el:.1f}s, ETA {eta:.1f}s)",
                flush=True,
            )

    print(f"[BlenderV4] Done {len(frame_indices)} frames in {time.time() - t0:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
