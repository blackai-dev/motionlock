#!/usr/bin/env python3
"""
MotionLock v0.2 — Blender 4.2 Cycles SMPL White-Model + Silver Jian + 330°–360° Heroic FPV Orbit
Turns any extracted SMPL .npz sequence into a crisp, high-contrast 3D motion-reference MP4
with invented 360° low-angle camera choreography that never existed in the source footage.

Usage:
  SMPL_NPZ=/content/smpl_motion.npz OUT_DIR=/content/frames_hd \
    blender -b --python smpl_3d/blender_smpl_fpv.py

Env vars:
  SMPL_NPZ           : path to exported SMPL mesh/joints .npz (default: /content/smpl_motion.npz)
  OUT_DIR            : output PNG frames directory (default: /content/frames_smpl_fpv)
  RES_W, RES_H       : resolution (default: 1280x720)
  RENDER_SAMPLES     : Cycles samples (default: 12 when FAST_T4=1, else 24)
  FAST_T4            : "1" (default) for T4-optimized Cycles settings (OptiX/GPU denoiser, adaptive sampling,
                       3 bounces, subsurf=0, motion blur off); "0" for legacy high-cost settings
  USE_EEVEE          : "1" for fast EEVEE_NEXT preview, "0" for Cycles GPU (default: "0")
  CYCLES_BACKEND     : "AUTO" (default: tries OPTIX -> CUDA -> CPU), or explicit "OPTIX" / "CUDA" / "CPU"
  MAX_BOUNCES        : override Cycles max_bounces (default: 3 in FAST_T4, else 6)
  SUBSURF_LEVELS     : SMPL mesh subdivision render levels (default: 0 in FAST_T4, else 1)
  USE_MOTION_BLUR    : "1" or "0" (default: "0" in FAST_T4, else "1")
  ADAPTIVE_THRESHOLD : Cycles adaptive sampling noise threshold (default: 0.04 in FAST_T4, 0 disables)
  FRAME_STEP         : render every Nth frame (default: 1)
  ONLY_FRAMES        : optional comma-separated 1-based frames for quick spot-checks (e.g. "30,126")
"""

import math
import os
import time
import numpy as np

try:
    import bpy
    from mathutils import Vector, Matrix, Euler
except ImportError:  # Allows importing pure-Python config helpers in pytest outside Blender
    bpy = None
    Vector = Matrix = Euler = None


def _env_bool(name: str, default: bool, env=None) -> bool:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int, env=None) -> int:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float, env=None) -> float:
    src = os.environ if env is None else env
    raw = src.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def resolve_render_config(env=None) -> dict:
    """Resolve Cycles/EEVEE render settings from environment variables.

    T4 optimization notes:
    - Enabling ``OPTIX`` first (falling back to ``CUDA``) activates Turing RT cores & GPU OptiX denoising.
    - When ``OPENIMAGEDENOISE`` is used, explicitly requesting GPU denoising avoids silent CPU OIDN stalls
      on Colab's 2-vCPU Xeon (~24s/frame -> a few seconds/frame on T4).
    - ``FAST_T4=1`` trims redundant bounces (3/1/2), enables adaptive sampling (0.04), skips per-frame
      Catmull-Clark subsurf (SMPL's 6890 smooth-shaded verts already render cleanly at 720p), and disables
      non-keyframed motion blur overhead.
    """
    src = os.environ if env is None else env
    fast_t4 = _env_bool("FAST_T4", True, src)
    max_bounces = _env_int("MAX_BOUNCES", 3 if fast_t4 else 6, src)
    diffuse_bounces = min(max_bounces, 1 if fast_t4 else 3)
    glossy_bounces = min(max_bounces, 2 if fast_t4 else 3)
    backend = src.get("CYCLES_BACKEND", "AUTO").strip().upper() or "AUTO"
    if backend not in ("AUTO", "OPTIX", "CUDA", "CPU"):
        raise ValueError(f"Unsupported CYCLES_BACKEND={backend!r}; expected AUTO, OPTIX, CUDA, or CPU")
    adaptive_threshold = _env_float("ADAPTIVE_THRESHOLD", 0.04 if fast_t4 else 0.0, src)
    return {
        "smpl_npz": src.get("SMPL_NPZ", "/content/smpl_motion.npz"),
        "out_dir": src.get("OUT_DIR", "/content/frames_smpl_fpv"),
        "res_w": _env_int("RES_W", 1280, src),
        "res_h": _env_int("RES_H", 720, src),
        "fast_t4": fast_t4,
        "render_samples": _env_int("RENDER_SAMPLES", 12 if fast_t4 else 24, src),
        "use_eevee": _env_bool("USE_EEVEE", False, src),
        "cycles_backend": backend,
        "max_bounces": max_bounces,
        "diffuse_bounces": diffuse_bounces,
        "glossy_bounces": glossy_bounces,
        "subsurf_levels": max(0, _env_int("SUBSURF_LEVELS", 0 if fast_t4 else 1, src)),
        "use_motion_blur": _env_bool("USE_MOTION_BLUR", not fast_t4, src),
        "use_adaptive_sampling": adaptive_threshold > 0.0,
        "adaptive_threshold": adaptive_threshold,
        "frame_step": max(1, _env_int("FRAME_STEP", 1, src)),
        "only_frames": src.get("ONLY_FRAMES", "").strip(),
        "fps": 24,
    }


def configure_cycles_gpu_and_denoiser(scene, prefs, requested_backend: str = "AUTO") -> tuple[str, str, str]:
    """Select the fastest available Cycles compute backend & GPU denoiser.

    Tries ``OPTIX`` before ``CUDA`` in ``AUTO`` mode so NVIDIA T4/L4/A100 GPUs use RT cores and GPU
    denoising instead of silently falling back to slow CPU OpenImageDenoise.

    Returns ``(cycles_device, active_backend, active_denoiser)``.
    """
    candidates = ["OPTIX", "CUDA"] if requested_backend == "AUTO" else (
        [] if requested_backend == "CPU" else [requested_backend]
    )

    active_backend = "CPU"
    gpu_found = False
    for backend in candidates:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
        except Exception:
            continue
        matched = False
        for d in prefs.devices:
            if d.type == backend:
                d.use = True
                matched = True
            else:
                d.use = False
        if matched:
            active_backend = backend
            gpu_found = True
            break

    if not gpu_found:
        try:
            prefs.compute_device_type = "NONE"
        except Exception:
            pass
        scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "GPU"

    scene.cycles.use_denoising = True
    active_denoiser = "OPENIMAGEDENOISE"
    if active_backend == "OPTIX":
        try:
            scene.cycles.denoiser = "OPTIX"
            active_denoiser = "OPTIX"
        except Exception:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
    else:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"

    if active_denoiser == "OPENIMAGEDENOISE":
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = bool(gpu_found)
        if hasattr(scene.cycles, "denoising_prefilter"):
            try:
                scene.cycles.denoising_prefilter = "FAST"
            except Exception:
                pass
        if gpu_found and getattr(scene.cycles, "denoising_use_gpu", False):
            active_denoiser = "OPENIMAGEDENOISE(GPU)"
        else:
            active_denoiser = "OPENIMAGEDENOISE(CPU)"

    return scene.cycles.device, active_backend, active_denoiser


_CFG = resolve_render_config()
SMPL_NPZ = _CFG["smpl_npz"]
OUT_DIR = _CFG["out_dir"]
RES_W = _CFG["res_w"]
RES_H = _CFG["res_h"]
RENDER_SAMPLES = _CFG["render_samples"]
USE_EEVEE = _CFG["use_eevee"]
FRAME_STEP = _CFG["frame_step"]
ONLY_FRAMES_ENV = _CFG["only_frames"]
FPS = _CFG["fps"]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_mat(name, base_color, roughness=0.45, metallic=0.0, specular=0.4, coat=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def create_straight_sword(mat_blade, mat_guard, mat_grip):
    """Build a diamond-section double-edged straight Jian along +Y from grip (y=0) to tip (y=0.99m)."""
    root = bpy.data.objects.new("StraightJian_Root", None)
    bpy.context.collection.objects.link(root)

    verts, faces = [], []
    sections = [
        (0.06, 0.029, 0.0085),
        (0.28, 0.025, 0.0075),
        (0.55, 0.020, 0.0062),
        (0.80, 0.014, 0.0048),
        (0.92, 0.008, 0.0032),
    ]
    for y, hw, ht in sections:
        verts.extend([
            ( hw, y,  0.0),
            ( 0.0, y,  ht),
            (-hw, y,  0.0),
            ( 0.0, y, -ht),
        ])
    tip_idx = len(verts)
    verts.append((0.0, 0.99, 0.0))

    n_sec = len(sections)
    for s in range(n_sec - 1):
        b0, b1 = s * 4, (s + 1) * 4
        for k in range(4):
            kn = (k + 1) % 4
            faces.append((b0 + k, b0 + kn, b1 + kn, b1 + k))
    faces.append((0, 3, 2, 1))
    bt = (n_sec - 1) * 4
    for k in range(4):
        kn = (k + 1) % 4
        faces.append((bt + k, bt + kn, tip_idx))

    mesh = bpy.data.meshes.new("JianBladeMesh")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    blade = bpy.data.objects.new("JianBlade", mesh)
    bpy.context.collection.objects.link(blade)
    blade.data.materials.append(mat_blade)
    blade.parent = root

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.072, 0.0))
    guard = bpy.context.active_object
    guard.name = "JianGuard"
    guard.scale = (0.115, 0.026, 0.032)
    bpy.ops.object.transform_apply(scale=True)
    guard.data.materials.append(mat_guard)
    guard.parent = root

    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.017, depth=0.190, location=(0.0, -0.030, 0.0))
    grip = bpy.context.active_object
    grip.name = "JianGrip"
    grip.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    bpy.ops.object.transform_apply(rotation=True)
    grip.data.materials.append(mat_grip)
    grip.parent = root

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.026, location=(0.0, -0.140, 0.0))
    pommel = bpy.context.active_object
    pommel.name = "JianPommel"
    pommel.scale = (1.0, 0.75, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    pommel.data.materials.append(mat_guard)
    pommel.parent = root

    return root


def build_stage_and_lights(center_xy):
    cx, cy = center_xy
    mat_floor = make_mat("StageFloor", (0.24, 0.26, 0.30), roughness=0.72, metallic=0.05)
    mat_ring = make_mat("StageRing", (0.38, 0.41, 0.46), roughness=0.55, metallic=0.1)
    mat_pillar = make_mat("StagePillar", (0.19, 0.21, 0.25), roughness=0.80, metallic=0.0)

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=18.0, depth=0.10, location=(cx, cy, -0.05))
    ground = bpy.context.active_object
    ground.name = "StudioGround"
    ground.data.materials.append(mat_floor)

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=2.8, depth=0.06, location=(cx, cy, -0.03))
    dais = bpy.context.active_object
    dais.name = "CircularDais"
    dais.data.materials.append(mat_ring)

    # Outer spatial parallax pillars (8 pillars at radius 6.2m so video AI locks 360° orbit cleanly)
    for i in range(8):
        ang = i * (2.0 * math.pi / 8.0) + math.pi / 8.0
        px = cx + 6.2 * math.cos(ang)
        py = cy + 6.2 * math.sin(ang)
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.18, depth=3.8, location=(px, py, 1.9))
        p = bpy.context.active_object
        p.name = f"Pillar_{i:02d}"
        p.data.materials.append(mat_pillar)

    world = bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.062, 0.070, 0.088, 1.0)
    bg.inputs["Strength"].default_value = 0.75

    def add_area(name, loc, target, energy, size, color):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        obj = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(obj)
        obj.location = Vector(loc)
        obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
        return obj

    t = (cx, cy, 1.0)
    add_area("KeyLight", (cx + 3.8, cy - 3.2, 3.6), t, energy=900.0, size=2.2, color=(1.0, 0.97, 0.92))
    add_area("RimLight_A", (cx - 3.6, cy + 3.4, 2.8), t, energy=780.0, size=1.8, color=(0.82, 0.90, 1.0))
    add_area("RimLight_B", (cx + 2.8, cy + 3.8, 2.4), t, energy=520.0, size=1.8, color=(0.95, 0.96, 1.0))
    add_area("TopFill", (cx, cy, 5.2), t, energy=220.0, size=3.5, color=(0.90, 0.93, 1.0))


def setup_render(scene, cfg=None):
    cfg = _CFG if cfg is None else cfg
    scene.render.resolution_x = cfg["res_w"]
    scene.render.resolution_y = cfg["res_h"]
    scene.render.resolution_percentage = 100
    scene.render.fps = cfg["fps"]
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    scene.view_settings.exposure = 0.15

    if cfg["use_eevee"]:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = max(cfg["render_samples"], 8)
        print(
            f"[MotionLock 3D] Engine=BLENDER_EEVEE_NEXT, res={cfg['res_w']}x{cfg['res_h']}, "
            f"samples={scene.eevee.taa_render_samples}",
            flush=True,
        )
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = cfg["render_samples"]
        scene.cycles.max_bounces = cfg["max_bounces"]
        scene.cycles.diffuse_bounces = cfg["diffuse_bounces"]
        scene.cycles.glossy_bounces = cfg["glossy_bounces"]
        if hasattr(scene.cycles, "use_adaptive_sampling"):
            scene.cycles.use_adaptive_sampling = cfg["use_adaptive_sampling"]
            if cfg["use_adaptive_sampling"]:
                scene.cycles.adaptive_threshold = cfg["adaptive_threshold"]
        if hasattr(scene.render, "use_persistent_data"):
            scene.render.use_persistent_data = True
        scene.render.use_motion_blur = cfg["use_motion_blur"]
        if cfg["use_motion_blur"]:
            scene.render.motion_blur_shutter = 0.06
        prefs = bpy.context.preferences.addons["cycles"].preferences
        device, backend, denoiser = configure_cycles_gpu_and_denoiser(
            scene, prefs, requested_backend=cfg["cycles_backend"]
        )
        print(
            f"[MotionLock 3D] Cycles device={device} backend={backend} denoiser={denoiser} "
            f"res={cfg['res_w']}x{cfg['res_h']} samples={cfg['render_samples']} "
            f"bounces={cfg['max_bounces']}/{cfg['diffuse_bounces']}/{cfg['glossy_bounces']} "
            f"adaptive={cfg['adaptive_threshold']} subsurf={cfg['subsurf_levels']} "
            f"motion_blur={cfg['use_motion_blur']} fast_t4={cfg['fast_t4']}",
            flush=True,
        )


def main():
    cfg = resolve_render_config()
    os.makedirs(cfg["out_dir"], exist_ok=True)
    data = np.load(cfg["smpl_npz"])
    verts_seq = data["verts"]
    faces = data["faces"]
    joints_seq = data["joints"]
    rw_rot_seq = data["rw_rot"]
    n_frames = verts_seq.shape[0]
    print(f"[MotionLock 3D] Loaded SMPL sequence: {n_frames} frames, {verts_seq.shape[1]} verts", flush=True)

    pelvis_xy = joints_seq[:, 0, :2]
    center_xy = (float(np.mean(pelvis_xy[:, 0])), float(np.mean(pelvis_xy[:, 1])))

    clear_scene()
    scene = bpy.context.scene
    setup_render(scene, cfg)
    build_stage_and_lights(center_xy)

    mat_mannequin = make_mat("SMPL_IvoryMannequin", (0.84, 0.82, 0.78), roughness=0.46, metallic=0.0, specular=0.35, coat=0.05)
    mat_blade = make_mat("JianSilverSteel", (0.78, 0.80, 0.84), roughness=0.22, metallic=0.88, specular=0.6)
    mat_guard = make_mat("JianBronzeGold", (0.62, 0.45, 0.20), roughness=0.30, metallic=0.85, specular=0.5)
    mat_grip = make_mat("JianDarkGrip", (0.12, 0.08, 0.06), roughness=0.70, metallic=0.05)

    mesh = bpy.data.meshes.new("SMPL_Mesh")
    mesh.from_pydata(verts_seq[0].tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    smpl_obj = bpy.data.objects.new("SMPL_Mannequin", mesh)
    bpy.context.collection.objects.link(smpl_obj)
    smpl_obj.data.materials.append(mat_mannequin)
    if cfg["subsurf_levels"] > 0:
        subsurf = smpl_obj.modifiers.new(name="Subsurf", type="SUBSURF")
        subsurf.levels = cfg["subsurf_levels"]
        subsurf.render_levels = cfg["subsurf_levels"]
        subsurf.subdivision_type = "CATMULL_CLARK"

    jian_obj = create_straight_sword(mat_blade, mat_guard, mat_grip)

    cam_data = bpy.data.cameras.new("FPV_Camera")
    cam_data.lens = 24.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam_obj = bpy.data.objects.new("FPV_Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    has_fist_axes = ("grip_center" in data.files) and ("fist_w" in data.files)
    raw_dirs = np.zeros((n_frames, 3), dtype=np.float32)
    hand_positions = np.zeros((n_frames, 3), dtype=np.float32)
    fist_v_seq = data["fist_v"] if has_fist_axes else None

    for idx in range(n_frames):
        if has_fist_axes:
            hand_pos = data["grip_center"][idx].astype(np.float32)
            fu = data["fist_u"][idx].astype(np.float32)
            fw = data["fist_w"][idx].astype(np.float32)
            bdir = 0.35 * fu + 0.9367 * fw
            bdir = bdir / (np.linalg.norm(bdir) + 1e-8)
        else:
            r_elbow, r_wrist, r_hand = joints_seq[idx, 19], joints_seq[idx, 21], joints_seq[idx, 23]
            hand_dir = r_hand - r_wrist
            if np.linalg.norm(hand_dir) < 1e-4:
                hand_dir = r_wrist - r_elbow
            hand_dir = hand_dir / (np.linalg.norm(hand_dir) + 1e-8)
            hand_pos = r_hand + 0.022 * hand_dir
            bdir = hand_dir
        hand_positions[idx] = hand_pos

        # Body-clearance guard (>= 14cm from torso/thighs during turns)
        bv = verts_seq[idx]
        bv_body = bv[np.linalg.norm(bv - hand_pos[None, :], axis=1) > 0.24]
        for _ in range(8):
            pts = hand_pos[None, :] + np.linspace(0.16, 0.95, 10)[:, None] * bdir[None, :]
            dmat = np.linalg.norm(pts[:, None, :] - bv_body[None, :, :], axis=2)
            mi = np.unravel_index(np.argmin(dmat), dmat.shape)
            if float(dmat[mi]) >= 0.14:
                break
            push = pts[mi[0]] - bv_body[mi[1]]
            if np.linalg.norm(push) < 1e-4:
                push = hand_pos - joints_seq[idx, 0]
            push = push / (np.linalg.norm(push) + 1e-8)
            bdir = bdir + 0.12 * push
            bdir = bdir / (np.linalg.norm(bdir) + 1e-8)
        raw_dirs[idx] = bdir

    rad = 2
    xs = np.arange(-rad, rad + 1, dtype=np.float32)
    ker = np.exp(-0.5 * (xs / 0.8) ** 2)
    ker /= ker.sum()
    blade_dirs = np.empty_like(raw_dirs)
    for c in range(3):
        blade_dirs[:, c] = np.convolve(np.pad(raw_dirs[:, c], rad, mode="edge"), ker, mode="valid")
    blade_dirs /= np.linalg.norm(blade_dirs, axis=1, keepdims=True) + 1e-8

    for idx in range(n_frames):
        tip_z = hand_positions[idx, 2] + 0.99 * blade_dirs[idx, 2]
        if tip_z < 0.06:
            blade_dirs[idx, 2] = (0.06 - hand_positions[idx, 2]) / 0.99
            blade_dirs[idx] /= np.linalg.norm(blade_dirs[idx]) + 1e-8

    pelvis = joints_seq[:, 0, :].copy()
    k = 7
    pelvis_smooth = np.copy(pelvis)
    for ax in range(3):
        pad = np.pad(pelvis[:, ax], k // 2, mode="edge")
        pelvis_smooth[:, ax] = np.convolve(pad, np.ones(k) / k, mode="valid")

    if cfg["only_frames"]:
        target_indices = [int(x.strip()) - 1 for x in cfg["only_frames"].split(",") if x.strip()]
        target_indices = [idx for idx in target_indices if 0 <= idx < n_frames]
    else:
        target_indices = list(range(0, n_frames, cfg["frame_step"]))

    end_azim_deg = -98.0
    sweep_deg = 330.0
    start_azim_deg = end_azim_deg - sweep_deg
    t_render_start = time.time()

    for idx_pos, f in enumerate(target_indices, start=1):
        t_frame = time.time()
        scene.frame_set(f + 1)
        mesh.vertices.foreach_set("co", verts_seq[f].ravel())
        mesh.update()

        hand_pos = Vector(hand_positions[f].tolist())
        blade_dir = Vector(blade_dirs[f].tolist()).normalized()
        if fist_v_seq is not None:
            up_hint = Vector(fist_v_seq[f].tolist()).normalized()
        else:
            rot_m = Matrix(rw_rot_seq[f].tolist())
            up_hint = rot_m @ Vector((0.0, 0.0, 1.0))
        side_dir = blade_dir.cross(up_hint)
        if side_dir.length < 1e-4:
            side_dir = blade_dir.cross(Vector((0.0, 0.0, 1.0)))
        side_dir.normalize()
        ridge_dir = side_dir.cross(blade_dir).normalized()

        jian_obj.matrix_world = Matrix((
            (side_dir.x, blade_dir.x, ridge_dir.x, hand_pos.x),
            (side_dir.y, blade_dir.y, ridge_dir.y, hand_pos.y),
            (side_dir.z, blade_dir.z, ridge_dir.z, hand_pos.z),
            (0.0,        0.0,         0.0,         1.0),
        ))

        u = f / max(n_frames - 1, 1)
        azim = math.radians(start_azim_deg + u * sweep_deg)
        radius = 4.55 - 0.15 * math.sin(math.pi * u)
        cam_z = 0.88 + 0.18 * math.sin(2.0 * math.pi * u)
        look_target = Vector((pelvis_smooth[f, 0], pelvis_smooth[f, 1], max(1.22, pelvis_smooth[f, 2] + 0.34)))

        cam_pos = Vector((
            look_target.x + radius * math.cos(azim),
            look_target.y + radius * math.sin(azim),
            cam_z,
        ))
        cam_obj.location = cam_pos
        q = (look_target - cam_pos).to_track_quat("-Z", "Y")
        roll = math.radians(3.8 * math.sin(2.0 * math.pi * u))
        cam_obj.rotation_euler = (q @ Euler((0.0, 0.0, roll), "XYZ").to_quaternion()).to_euler()

        scene.render.filepath = os.path.join(cfg["out_dir"], f"frame_{f+1:04d}.png")
        bpy.ops.render.render(write_still=True)
        frame_sec = time.time() - t_frame
        if idx_pos == 1 or (f + 1) % 24 == 0 or len(target_indices) <= 6 or idx_pos == len(target_indices):
            avg_sec = (time.time() - t_render_start) / idx_pos
            print(
                f"[MotionLock 3D] Rendered frame {f+1:04d}/{n_frames} "
                f"({idx_pos}/{len(target_indices)}, last={frame_sec:.2f}s, avg={avg_sec:.2f}s/f)",
                flush=True,
            )

    total_sec = time.time() - t_render_start
    print(f"[MotionLock 3D] Blender render complete in {total_sec:.1f}s ({len(target_indices)} frames)!", flush=True)


if __name__ == "__main__":
    main()
