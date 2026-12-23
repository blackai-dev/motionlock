#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
MotionLock GEM-X single-person studio Blender 4.2 Cycles GPU renderer (.npz from gemx_to_blender_npz.py).

Defaults for the experimental GEM-X path: neutral matte grey mannequin (`NEUTRAL=1`), `CAM_MODE=3q_half`, lens read from
the npz `focal_mm` (default 50 mm; `LENS_MM` env overrides). The stable ANNY v4 renderer keeps its own defaults.

License Note:
  This standalone Python script is MIT-licensed and is executed externally via the Blender CLI
  (`blender --background --python blender_studio_gemx_single.py`). No Blender/GPL binaries or derived
  Blender source code are distributed in this repository.

Camera Modes (`CAM_MODE`):
  - `full_body_studio` (default): Clean full-body studio tripod camera centered on the dancer's
    world XY footprint so both Z=0 floor contact shadows and overhead gestures stay inside frame.
  - `match_source_anim`: Drives the camera per-frame from exported world-space animated extrinsics
    `(cam_loc_anim, cam_rot_anim)` matching the source video's exact perspective and shot cuts.
"""

import math
import os
import time
import numpy as np

import bpy
from mathutils import Matrix, Vector

SMPL_NPZ = os.environ.get("SMPL_NPZ", "/content/motionlock_v4_anny.npz")
OUT_DIR = os.environ.get("OUT_DIR", "/content/frames_v4_anny")
RES_W = int(os.environ.get("RES_W", "720"))
RES_H = int(os.environ.get("RES_H", "1280"))
FPS = int(os.environ.get("FPS", "24"))
RENDER_SAMPLES = int(os.environ.get("RENDER_SAMPLES", "16"))
SUBSURF_LEVELS = int(os.environ.get("SUBSURF_LEVELS", "0"))
CAM_MODE = os.environ.get("CAM_MODE", "3q_half")  # 3q_half | full_body_studio | match_source_anim
ONLY_FRAMES = os.environ.get("ONLY_FRAMES", "").strip()
NEUTRAL = os.environ.get("NEUTRAL", "1") in ("1", "true", "yes")  # neutral matte grey clay, no tint/coat
HEAD_FRAC = float(os.environ.get("HEAD_FRAC", "0.34"))  # head top position from image top (3q_half)
BOTTOM_Z = float(os.environ.get("BOTTOM_Z", "0.30"))    # world z at image bottom edge (3q_half)
LENS_MM_ENV = os.environ.get("LENS_MM", "").strip()  # empty -> npz focal_mm -> 50
HEAD_Z = float(os.environ.get("HEAD_Z", "0"))           # override standing head-top height (0 = auto)
USE_MOTION_BLUR = os.environ.get("USE_MOTION_BLUR", "0") in ("1", "true", "yes")


def configure_gpu(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    req_backend = os.environ.get("CYCLES_BACKEND", "CUDA").strip().upper()
    candidates = ["CUDA", "OPTIX"] if req_backend == "AUTO" else [req_backend, "CUDA"]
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


def make_sculptural_clay_mat():
    """Sculptural neutral studio clay with balanced midtones and crisp AO creases."""
    mat = bpy.data.materials.new("StudioSculpturalClayV4")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.48
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.40
    if NEUTRAL:
        bsdf.inputs["Roughness"].default_value = 0.62
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.25
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0 if NEUTRAL else 0.12
        bsdf.inputs["Coat Roughness"].default_value = 0.34

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.20
    ao.inputs["Color"].default_value = (0.72, 0.73, 0.75, 1.0)

    ao_pow = nodes.new("ShaderNodeMath")
    ao_pow.operation = "POWER"
    ao_pow.inputs[1].default_value = 1.60
    links.new(ao.outputs["AO"], ao_pow.inputs[0])

    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 0.50
    mix.inputs["A"].default_value = (0.72, 0.73, 0.75, 1.0)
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


def build_studio_room(cx: float, cy: float):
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
    verts_a = data["verts"].astype(np.float32)
    verts = verts_a
    LENS_MM = float(LENS_MM_ENV) if LENS_MM_ENV else (float(data["focal_mm"][0]) if "focal_mm" in data.files else 50.0)
    faces = data["faces"].astype(np.int32)
    root_traj = data["root_traj"].astype(np.float32) if "root_traj" in data else verts.mean(axis=1)
    cam_loc_anim = data["cam_loc_anim"].astype(np.float32) if "cam_loc_anim" in data else None
    cam_rot_anim = data["cam_rot_anim"].astype(np.float32) if "cam_rot_anim" in data else None
    cam_intr = data["cam_intrinsics"].astype(np.float32) if "cam_intrinsics" in data else None
    T, V, _ = verts_a.shape
    print(f"[BlenderV4] Loaded {SMPL_NPZ}: T={T} verts={V} faces={len(faces)} {RES_W}x{RES_H}@{FPS}fps mode={CAM_MODE}", flush=True)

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

    cx = float(np.median(root_traj[:, 0]))
    cy = float(np.median(root_traj[:, 1]))
    h_p95 = float(np.percentile(np.max(verts[:, :, 2], axis=1), 95.0))
    x_span = float(np.percentile(verts[:, :, 0].max(axis=1), 98.0) - np.percentile(verts[:, :, 0].min(axis=1), 2.0))
    y_min_d = float(np.percentile(verts[:, :, 1].min(axis=1), 5.0))

    build_studio_room(cx=cx, cy=cy)
    build_sculptural_lights(cx=cx, cy=cy)

    meshes = []
    for tag, v0, tint in (("A", verts_a[0], (0.45, 0.62, 0.95, 1.0)),):
        m = bpy.data.meshes.new(f"SOMA_{tag}")
        m.from_pydata(v0.tolist(), [], faces.tolist())
        m.update()
        m.polygons.foreach_set("use_smooth", [True] * len(m.polygons))
        o = bpy.data.objects.new(f"SOMA_{tag}", m)
        bpy.context.collection.objects.link(o)
        mat = make_sculptural_clay_mat()
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        mix = [n for n in mat.node_tree.nodes if n.type == "MIX"][0]
        mix.inputs["A"].default_value = (0.52, 0.52, 0.52, 1.0) if NEUTRAL else tint
        o.data.materials.append(mat)
        if SUBSURF_LEVELS > 0:
            sub = o.modifiers.new(name="Subsurf", type="SUBSURF")
            sub.levels = SUBSURF_LEVELS
            sub.render_levels = SUBSURF_LEVELS
        meshes.append(m)
    mesh_a = meshes[0]

    cam_data = bpy.data.cameras.new("StudioCam")
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 36.0

    use_anim_cam = CAM_MODE == "match_source_anim" and cam_loc_anim is not None and cam_rot_anim is not None
    if use_anim_cam:
        if cam_intr is not None:
            _, fy_px, _, src_h = [float(x) for x in cam_intr[:4]]
            cam_data.lens = fy_px * (36.0 / src_h)
        else:
            cam_data.lens = 41.3
        print(f"[BlenderV4] MATCH_SOURCE_ANIM camera: lens={cam_data.lens:.1f}mm, backend={backend}, samples={RENDER_SAMPLES}", flush=True)
    elif CAM_MODE == "3q_half":
        # ANNY-graybox-style 3/4 half-body framing: head top at HEAD_FRAC of image height, bottom edge at BOTTOM_Z
        head_z = HEAD_Z or float(np.percentile(np.max(verts[:, :, 2], axis=1), 35.0))
        vis_h = (head_z - BOTTOM_Z) / (1.0 - HEAD_FRAC)
        top_z = head_z + HEAD_FRAC * vis_h
        mid_z = top_z - vis_h / 2.0
        cam_data.lens = LENS_MM
        dist = vis_h * LENS_MM / 36.0
        cam_x = float(np.median(verts_a[:, :, 0].mean(axis=1)))
        cam_obj.location = Vector((cam_x, cy - dist, mid_z))
        cam_obj.rotation_euler = Vector((0.0, 1.0, 0.0)).to_track_quat("-Z", "Y").to_euler()
        print(f"[BlenderV4] 3Q_HALF camera: loc=({cam_x:.2f}, {cy - dist:.2f}, {mid_z:.2f}) lens={LENS_MM}mm head_z={head_z:.2f} vis_h={vis_h:.2f}m", flush=True)
    else:
        lens_mm = 42.0
        cam_data.lens = lens_mm
        aspect = float(RES_W) / float(RES_H)
        dist_v = (max(2.15, h_p95 + 0.32)) * (lens_mm / 36.0)
        dist_h = (x_span + 0.35) * (lens_mm / (36.0 * aspect))
        dist = max(dist_v, dist_h, 2.75)
        cam_y = min(cy - dist, y_min_d - 2.35)
        cam_obj.location = Vector((cx, cam_y, 1.08))
        target = Vector((cx, cy, 0.88))
        direction = target - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        print(
            f"[BlenderV4] FULL_BODY_STUDIO camera: loc=({cx:.2f}, {cam_y:.2f}, 1.08), target=({cx:.2f}, {cy:.2f}, 0.88), "
            f"lens={lens_mm:.1f}mm, h_p95={h_p95:.2f}m, x_span={x_span:.2f}m, backend={backend}, samples={RENDER_SAMPLES}",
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
        mesh_a.vertices.foreach_set("co", verts_a[f].ravel().tolist())
        mesh_a.update()
        if use_anim_cam:
            cam_obj.location = Vector(cam_loc_anim[f].tolist())
            rot_m = Matrix(cam_rot_anim[f].tolist())
            cam_obj.rotation_euler = rot_m.to_euler()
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
